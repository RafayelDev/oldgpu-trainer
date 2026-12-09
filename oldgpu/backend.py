"""Вычислительные бэкенды: OpenCL (видеокарта) и NumPy (процессор).

Оба бэкенда реализуют одинаковый набор операций, поэтому слои
и обучение не зависят от того, где идут вычисления.
"""
from pathlib import Path

import numpy as np

try:
    import pyopencl as cl
    import pyopencl.array as cla
    import pyopencl.tools as clt
except ImportError:  # pyopencl не установлен: работаем только на CPU
    cl = cla = clt = None

F32 = np.float32
I32 = np.int32

KERNELS = [
    "matmul", "add_bias", "colsum_partial", "colsum_final", "relu",
    "relu_bwd", "im2col", "col2im", "maxpool", "maxpool_bwd",
    "softmax_xent", "adam", "sgd",
]


def out_size(size, k, s, p):
    return (size + 2 * p - k) // s + 1


def _mm_dims(A, B, tA, tB):
    M, K = (A.shape[1], A.shape[0]) if tA else A.shape
    K2, N = (B.shape[1], B.shape[0]) if tB else B.shape
    if K != K2:
        raise ValueError(f"matmul: размеры не совпадают {A.shape} x {B.shape}")
    return M, N, K


class NumpyBackend:
    """Вычисления на процессоре через NumPy."""

    is_gpu = False

    def __init__(self):
        self.name = "Процессор (NumPy)"

    def to_device(self, a, dtype=F32):
        return np.ascontiguousarray(a, dtype=dtype)

    def to_host(self, a):
        return np.asarray(a)

    def zeros(self, shape):
        return np.zeros(shape, F32)

    def fill0_(self, x):
        x.fill(0)

    def set_(self, dst, host):
        dst[...] = host

    def finish(self):
        pass

    def free_cache(self):
        pass

    def matmul(self, A, B, tA=False, tB=False, out=None, accumulate=False):
        _mm_dims(A, B, tA, tB)
        r = (A.T if tA else A) @ (B.T if tB else B)
        if out is None:
            return r
        if accumulate:
            out += r
        else:
            out[...] = r
        return out

    def add_bias_(self, X, b):
        X += b

    def colsum_acc_(self, X, out):
        out += X.sum(axis=0)

    def relu(self, x):
        return np.maximum(x, F32(0))

    def relu_backward(self, dy, y):
        return np.where(y > 0, dy, F32(0))

    def im2col(self, x, k, s, p):
        N, H, W, C = x.shape
        OH, OW = out_size(H, k, s, p), out_size(W, k, s, p)
        xp = np.pad(x, ((0, 0), (p, p), (p, p), (0, 0))) if p else x
        cols = np.empty((N, OH, OW, k, k, C), F32)
        for i in range(k):
            for j in range(k):
                cols[:, :, :, i, j, :] = xp[:, i:i + s * (OH - 1) + 1:s,
                                            j:j + s * (OW - 1) + 1:s, :]
        return cols.reshape(N * OH * OW, k * k * C), OH, OW

    def col2im(self, dcols, xshape, k, s, p, OH, OW):
        N, H, W, C = xshape
        d = dcols.reshape(N, OH, OW, k, k, C)
        dxp = np.zeros((N, H + 2 * p, W + 2 * p, C), F32)
        for i in range(k):
            for j in range(k):
                dxp[:, i:i + s * (OH - 1) + 1:s,
                    j:j + s * (OW - 1) + 1:s, :] += d[:, :, :, i, j, :]
        return np.ascontiguousarray(dxp[:, p:p + H, p:p + W, :])

    def maxpool(self, x, P):
        N, H, W, C = x.shape
        OH, OW = H // P, W // P
        xr = (x[:, :OH * P, :OW * P, :]
              .reshape(N, OH, P, OW, P, C)
              .transpose(0, 1, 3, 5, 2, 4)
              .reshape(N, OH, OW, C, P * P))
        arg = xr.argmax(axis=-1)
        y = np.take_along_axis(xr, arg[..., None], -1)[..., 0]
        return np.ascontiguousarray(y), arg

    def maxpool_backward(self, dy, arg, xshape, P):
        N, H, W, C = xshape
        OH, OW = dy.shape[1:3]
        g = np.zeros((N, OH, OW, C, P * P), F32)
        np.put_along_axis(g, arg[..., None], dy[..., None], -1)
        g = (g.reshape(N, OH, OW, C, P, P)
             .transpose(0, 1, 4, 2, 5, 3)
             .reshape(N, OH * P, OW * P, C))
        dx = np.zeros(xshape, F32)
        dx[:, :OH * P, :OW * P, :] = g
        return dx

    def softmax_xent(self, z, labels, scale):
        m = z.max(axis=1, keepdims=True)
        e = np.exp(z - m)
        s = e.sum(axis=1, keepdims=True)
        rows = np.arange(len(labels))
        loss = np.log(s[:, 0]) - (z[rows, labels] - m[:, 0])
        correct = int((z.argmax(axis=1) == labels).sum())
        g = e / s
        g[rows, labels] -= 1
        g *= F32(scale)
        return float(loss.sum(dtype=np.float64)), correct, g.astype(F32, copy=False)

    def adam_(self, p, g, m, v, lr_t, b1, b2, eps, wd_lr):
        m *= F32(b1)
        m += F32(1 - b1) * g
        v *= F32(b2)
        v += F32(1 - b2) * g * g
        p -= F32(wd_lr) * p + F32(lr_t) * m / (np.sqrt(v) + F32(eps))

    def sgd_(self, p, g, buf, lr, mu, wd):
        buf *= F32(mu)
        buf += g + F32(wd) * p
        p -= F32(lr) * buf


def _is_array(a):
    return cla is not None and isinstance(a, cla.Array)


class OpenCLBackend:
    """Вычисления на видеокарте через OpenCL (работает и на старых картах)."""

    is_gpu = True

    def __init__(self, device):
        self.device = device
        self.name = f"{device.name.strip()} (OpenCL)"
        self.ctx = cl.Context([device])
        self.queue = cl.CommandQueue(self.ctx)
        self.pool = clt.MemoryPool(clt.ImmediateAllocator(self.queue))
        src = Path(__file__).with_name("kernels.cl").read_text(encoding="utf-8")
        prg = cl.Program(self.ctx, src).build()
        self.k = {name: cl.Kernel(prg, name) for name in KERNELS}

    # --- служебное ---
    def _run(self, name, gsize, lsize, *args):
        conv = []
        for a in args:
            if _is_array(a):
                conv.append(a.data)
            elif isinstance(a, (bool, int, np.integer)):
                conv.append(I32(a))
            elif isinstance(a, float):
                conv.append(F32(a))
            else:
                conv.append(a)
        self.k[name](self.queue, gsize, lsize, *conv)

    def _empty(self, shape, dtype=F32):
        return cla.empty(self.queue, shape, dtype, allocator=self.pool)

    def to_device(self, a, dtype=F32):
        return cla.to_device(self.queue, np.ascontiguousarray(a, dtype=dtype),
                             allocator=self.pool)

    def to_host(self, a):
        return a.get()

    def zeros(self, shape):
        return cla.zeros(self.queue, shape, F32, allocator=self.pool)

    def fill0_(self, x):
        x.fill(0)

    def set_(self, dst, host):
        dst.set(np.ascontiguousarray(host, dtype=dst.dtype))

    def finish(self):
        self.queue.finish()

    def free_cache(self):
        self.queue.finish()
        self.pool.free_held()

    # --- операции ---
    def matmul(self, A, B, tA=False, tB=False, out=None, accumulate=False):
        M, N, K = _mm_dims(A, B, tA, tB)
        if out is None:
            out = self._empty((M, N))
            accumulate = False
        gs = ((N + 15) // 16 * 16, (M + 15) // 16 * 16)
        self._run("matmul", gs, (16, 16), M, N, K, A, B, out,
                  int(tA), int(tB), 1.0 if accumulate else 0.0)
        return out

    def add_bias_(self, X, b):
        self._run("add_bias", (X.size,), None, X, b, b.size, X.size)

    def colsum_acc_(self, X, out):
        M, N = X.shape
        R = 256
        nch = (M + R - 1) // R
        part = self._empty((nch, N))
        self._run("colsum_partial", (N, nch), None, X, part, M, N, R)
        self._run("colsum_final", (N,), None, part, out, N, nch)

    def relu(self, x):
        y = self._empty(x.shape)
        self._run("relu", (x.size,), None, x, y, x.size)
        return y

    def relu_backward(self, dy, y):
        dx = self._empty(y.shape)
        self._run("relu_bwd", (y.size,), None, dy, y, dx, y.size)
        return dx

    def im2col(self, x, k, s, p):
        N, H, W, C = x.shape
        OH, OW = out_size(H, k, s, p), out_size(W, k, s, p)
        cols = self._empty((N * OH * OW, k * k * C))
        self._run("im2col", (cols.size,), None, x, cols,
                  N, H, W, C, k, s, p, OH, OW)
        return cols, OH, OW

    def col2im(self, dcols, xshape, k, s, p, OH, OW):
        N, H, W, C = xshape
        dx = self._empty(xshape)
        self._run("col2im", (dx.size,), None, dcols, dx,
                  N, H, W, C, k, s, p, OH, OW)
        return dx

    def maxpool(self, x, P):
        N, H, W, C = x.shape
        OH, OW = H // P, W // P
        y = self._empty((N, OH, OW, C))
        idx = self._empty((N, OH, OW, C), I32)
        self._run("maxpool", (y.size,), None, x, y, idx, N, H, W, C, P, OH, OW)
        return y, idx

    def maxpool_backward(self, dy, idx, xshape, P):
        dx = self.zeros(xshape)
        self._run("maxpool_bwd", (dy.size,), None, dy, idx, dx, dy.size)
        return dx

    def softmax_xent(self, z, labels, scale):
        B, C = z.shape
        lab = self.to_device(labels, I32)
        g = self._empty((B, C))
        loss = self._empty((B,))
        pred = self._empty((B,), I32)
        self._run("softmax_xent", (B,), None, z, lab, g, loss, pred,
                  B, C, F32(scale))
        correct = int((pred.get() == labels).sum())
        return float(loss.get().sum(dtype=np.float64)), correct, g

    def adam_(self, p, g, m, v, lr_t, b1, b2, eps, wd_lr):
        self._run("adam", (p.size,), None, p, g, m, v, F32(lr_t), F32(b1),
                  F32(b2), F32(eps), F32(wd_lr), p.size)

    def sgd_(self, p, g, buf, lr, mu, wd):
        self._run("sgd", (p.size,), None, p, g, buf, F32(lr), F32(mu),
                  F32(wd), p.size)


# --- выбор устройства ---

def list_opencl_devices():
    """Все устройства OpenCL в системе (видеокарты и процессоры)."""
    if cl is None:
        return []
    devices = []
    try:
        platforms = cl.get_platforms()
    except Exception:
        return []
    for plat in platforms:
        try:
            devices.extend(plat.get_devices())
        except Exception:
            continue
    return devices


def describe_device(d):
    kind = "видеокарта" if d.type & cl.device_type.GPU else (
        "процессор" if d.type & cl.device_type.CPU else "другое")
    return (f"{d.name.strip()} [{kind}] | память {d.global_mem_size // 2**20} МБ"
            f" | вычислительных блоков {d.max_compute_units}"
            f" | {d.version.strip()} | драйвер {d.driver_version.strip()}")


def _discrete_first(d):
    try:
        unified = bool(d.host_unified_memory)
    except Exception:
        unified = False
    return (not unified, d.global_mem_size)


def get_backend(choice="auto", log=print):
    """choice: 'auto', 'cpu' или номер устройства из списка `devices`."""
    choice = str(choice).lower()
    if choice == "cpu":
        return NumpyBackend()
    if cl is None:
        log("[!] pyopencl не установлен — считаю на процессоре. "
            "Установите: pip install pyopencl")
        return NumpyBackend()
    devices = list_opencl_devices()
    if choice == "auto":
        gpus = [d for d in devices if d.type & cl.device_type.GPU]
        if not gpus:
            log("[!] Видеокарта с OpenCL не найдена — считаю на процессоре. "
                "Обновите драйвер видеокарты.")
            return NumpyBackend()
        device = max(gpus, key=_discrete_first)
    else:
        try:
            device = devices[int(choice)]
        except (ValueError, IndexError):
            raise SystemExit(f"Нет устройства с номером {choice}. "
                             "Список: python trainer_app.py devices")
    try:
        return OpenCLBackend(device)
    except Exception as e:
        log(f"[!] Не удалось запустить OpenCL на {device.name.strip()}: {e}")
        log("[!] Считаю на процессоре.")
        return NumpyBackend()


def get_backends(choice="auto", log=print):
    """Список бэкендов для обучения.

    'all'   — все видеокарты сразу;
    '0,2,3' — перечисленные устройства;
    иначе   — одно устройство, как в get_backend.
    """
    choice = str(choice).lower().replace(" ", "")
    if choice == "all":
        if cl is None:
            return [get_backend("auto", log)]
        backends = []
        for d in list_opencl_devices():
            if not d.type & cl.device_type.GPU:
                continue
            try:
                backends.append(OpenCLBackend(d))
            except Exception as e:
                log(f"[!] Пропускаю {d.name.strip()}: {e}")
        if not backends:
            log("[!] Видеокарты с OpenCL не найдены — считаю на процессоре.")
            backends = [NumpyBackend()]
        return backends
    if "," in choice:
        return [get_backend(c, log) for c in choice.split(",") if c]
    return [get_backend(choice, log)]
