"""Обучение по локальной сети: один главный компьютер (сервер) и рабочие.

Схема та же, что и для нескольких карт в одном компьютере:
  1. сервер один раз отправляет рабочим обучающие данные;
  2. на каждом шаге сервер рассылает текущие веса и номера примеров,
     причём каждый получает часть батча по своей скорости;
  3. рабочие считают градиенты на своих видеокартах и присылают их обратно;
  4. сервер складывает градиенты, делает шаг оптимизатора и всё повторяется.

Если рабочий отключается, сервер повторяет шаг без него и продолжает.
Новые рабочие могут подключиться в любой момент.

Формат сообщений: 4 байта длины + JSON-заголовок + массивы NumPy
в «сыром» виде. Pickle не используется, поэтому из сети нельзя
получить исполняемый код.
"""
import json
import socket
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .backend import NumpyBackend
from .nn import build_model, save_model
from .optim import make_optimizer
from .trainer import LocalGroup, progress_line, split_counts, update_speed

PROTOCOL = 1
DEFAULT_PORT = 5555
STEP_TIMEOUT = 600          # сек: столько сервер ждёт ответа рабочего
ALLOWED_DTYPES = {"<f4", "<i4", "|u1"}
MAX_HEADER = 1 << 20
MAX_PAYLOAD = 4 << 30


# --- сообщения ---

def _recv_exact(sock, n):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(view[got:], min(n - got, 1 << 20))
        if r == 0:
            raise ConnectionError("соединение закрыто")
        got += r
    return buf


def send_msg(sock, header, arrays=()):
    arrays = [np.ascontiguousarray(a) for a in arrays]
    header = dict(header, _arrays=[{"dtype": a.dtype.str, "shape": list(a.shape)}
                                   for a in arrays])
    hb = json.dumps(header, ensure_ascii=False).encode("utf-8")
    sock.sendall(struct.pack("<I", len(hb)) + hb)
    for a in arrays:
        if a.nbytes:
            sock.sendall(memoryview(a).cast("B"))


def recv_msg(sock):
    (hlen,) = struct.unpack("<I", _recv_exact(sock, 4))
    if hlen > MAX_HEADER:
        raise ConnectionError("слишком большой заголовок")
    header = json.loads(_recv_exact(sock, hlen).decode("utf-8"))
    metas = header.pop("_arrays", [])
    sizes = []
    for m in metas:
        if m["dtype"] not in ALLOWED_DTYPES:
            raise ConnectionError(f"недопустимый тип данных {m['dtype']}")
        dt = np.dtype(m["dtype"])
        sizes.append((dt, tuple(int(s) for s in m["shape"])))
    total = sum(int(np.prod(s)) * dt.itemsize for dt, s in sizes)
    if total > MAX_PAYLOAD:
        raise ConnectionError("слишком большое сообщение")
    arrays = []
    for dt, shape in sizes:
        nbytes = int(np.prod(shape)) * dt.itemsize
        raw = _recv_exact(sock, nbytes) if nbytes else bytearray()
        arrays.append(np.frombuffer(raw, dt).reshape(shape))
    return header, arrays


def _tune(sock):
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


def _primary_address():
    """Адрес сетевой карты, через которую идёт основной трафик.
    UDP-«подключение» ничего не отправляет в сеть, только выбирает маршрут."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.254.254.254", 1))
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


def local_addresses():
    """Сначала основной адрес, затем остальные (VirtualBox, VPN и т. п.)."""
    try:
        ips = socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        ips = []
    primary = _primary_address()
    if primary and not primary.startswith("127."):
        ips = [primary] + [ip for ip in ips if ip != primary]
    return [ip for ip in ips if not ip.startswith("127.")] or ["(не удалось определить)"]


def _pack_images(X):
    """Картинки, полученные из 8-битных файлов, передаются как uint8 (в 4 раза меньше)."""
    u8 = np.clip(np.round(X * 255.0), 0, 255).astype(np.uint8)
    if np.abs(u8.astype(np.float32) / 255.0 - X).max() < 1e-6:
        return u8, "u8"
    return X.astype(np.float32), "f4"


# --- участники обучения на стороне сервера ---

class LocalParticipant:
    def __init__(self, group):
        self.group = group
        self.name = f"этот ПК ({group.name})"
        self.remote = False
        self.speed, self.measured = 1.0, False

    def step(self, weights, X, y, idx, scale):
        self.group.set_weights(weights)
        loss, correct, grads, dt = self.group.compute(X[idx], y[idx], scale)
        return loss, correct, grads, dt, self.group.messages()

    def close(self):
        self.group.close()


class RemoteParticipant:
    def __init__(self, sock, addr, hello):
        self.sock = sock
        self.addr = addr[0]
        devices = ", ".join(d.replace(" (OpenCL)", "") for d in hello.get("devices", []))
        self.name = f"{hello.get('name', '?')} {self.addr} ({devices})"
        self.remote = True
        self.speed, self.measured = 1.0, False

    def step(self, weights, X, y, idx, scale):
        send_msg(self.sock, {"cmd": "step", "scale": scale},
                 [*weights, idx.astype(np.int32)])
        h, arrays = recv_msg(self.sock)
        if h.get("cmd") == "error":
            raise ConnectionError(h.get("message", "ошибка на рабочем компьютере"))
        if h.get("cmd") != "grads" or len(arrays) != len(weights) or any(
                a.shape != w.shape for a, w in zip(arrays, weights)):
            raise ConnectionError("неверный ответ")
        msgs = [f"{self.name}: {m}" for m in h.get("msgs", [])]
        return float(h["loss"]), int(h["correct"]), arrays, float(h["time"]), msgs

    def close(self, farewell=True):
        try:
            if farewell:
                send_msg(self.sock, {"cmd": "done"})
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


class _Lobby:
    """Принимает подключения в фоне, пока идёт обучение."""

    def __init__(self, port, key, init_header, init_arrays, log, bind="0.0.0.0"):
        self.key = key
        self.init_header = init_header
        self.init_arrays = init_arrays
        self.log = log
        self.lock = threading.Lock()
        self.ready = []
        self.stop = False
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind((bind, port))
        self.srv.listen(16)
        self.srv.settimeout(1.0)
        threading.Thread(target=self._accept_loop, daemon=True).start()

    def _accept_loop(self):
        while not self.stop:
            try:
                sock, addr = self.srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handshake, args=(sock, addr), daemon=True).start()

    def _handshake(self, sock, addr):
        try:
            _tune(sock)
            sock.settimeout(30)
            hello, _ = recv_msg(sock)
            if hello.get("cmd") != "hello":
                raise ConnectionError("это не OldGPU Trainer")
            if hello.get("version") != PROTOCOL:
                send_msg(sock, {"cmd": "reject", "reason": "другая версия программы, обновите её"})
                raise ConnectionError("другая версия программы")
            if self.key and hello.get("key") != self.key:
                send_msg(sock, {"cmd": "reject", "reason": "неверный пароль (--key)"})
                raise ConnectionError("неверный пароль")
            self.log(f"\n[сеть] {addr[0]} подключается, отправляю данные ...")
            sock.settimeout(None)
            send_msg(sock, self.init_header, self.init_arrays)
            ack, _ = recv_msg(sock)
            if ack.get("cmd") != "ready":
                raise ConnectionError(ack.get("message", "рабочий не готов"))
            sock.settimeout(STEP_TIMEOUT)
            p = RemoteParticipant(sock, addr, hello)
            with self.lock:
                self.ready.append(p)
            self.log(f"[сеть] подключён: {p.name}")
        except Exception as e:
            self.log(f"\n[сеть] {addr[0]}: подключение отклонено: {e}")
            try:
                sock.close()
            except OSError:
                pass

    def take(self):
        with self.lock:
            out, self.ready = self.ready, []
        return out

    def count(self):
        with self.lock:
            return len(self.ready)

    def close(self):
        self.stop = True
        try:
            self.srv.close()
        except OSError:
            pass
        for p in self.take():
            p.close()


# --- сервер ---

def serve(cfg, data, local_backends, epochs=5, batch=256, micro=64, opt_name="adam",
          lr=None, out_path="model.npz", seed=0, port=DEFAULT_PORT, key="",
          wait_for=1, bind="0.0.0.0", log=print):
    Xtr, ytr = data["train"]
    Xte, yte = data["test"]
    n = len(Xtr)
    batch = max(1, min(batch, n))
    micro = max(1, min(micro or batch, batch))

    master_be = NumpyBackend()
    master = build_model(cfg, master_be, seed)
    opt = make_optimizer(opt_name, master_be, master.params(), lr)
    params = master.params()

    X_send, x_kind = _pack_images(Xtr)
    init_header = {"cmd": "init", "cfg": cfg, "seed": seed, "micro": micro, "x_kind": x_kind}
    lobby = _Lobby(port, key, init_header, [X_send, ytr.astype(np.int32)], log, bind)

    active = []
    local = None
    if local_backends:
        local = LocalParticipant(LocalGroup(local_backends, cfg, seed, micro))
        active.append(local)

    nparams = f"{master.num_params():,}".replace(",", " ")
    log(f"Модель: {cfg['arch'].upper()}, параметров: {nparams}")
    log(f"Данные: {n} для обучения, {len(Xte)} для проверки, классов: {cfg['classes']}")
    log(f"Батч: {batch}, микро-батч: {micro}, оптимизатор: {opt_name}")
    log(f"Этот компьютер считает на: {local.group.name if local else 'не считает (только раздаёт работу)'}")
    log("")
    log("Сервер запущен. На рабочих компьютерах выполните:")
    keypart = f" --key {key}" if key else ""
    ips = local_addresses()
    log(f"    python trainer_app.py worker --server {ips[0]} --port {port}{keypart}")
    if len(ips) > 1:
        log(f"(если не подключается, попробуйте другие адреса этого ПК: {', '.join(ips[1:])})")

    pool = ThreadPoolExecutor(max_workers=64)
    try:
        need = max(wait_for, 0 if local else 1)
        shown = -1
        while lobby.count() < need:
            if lobby.count() != shown:
                shown = lobby.count()
                log(f"Жду рабочие компьютеры: {shown} из {need} подключено (Ctrl+C — отмена)")
            time.sleep(0.5)
        active += lobby.take()
        log("Начинаю обучение. Участники: " + "; ".join(p.name for p in active))

        rng = np.random.default_rng(seed)
        history = []
        for ep in range(1, epochs + 1):
            perm = rng.permutation(n)
            t0 = time.time()
            last_print = 0.0
            tot_loss, tot_correct, seen = 0.0, 0, 0
            for s in range(0, n, batch):
                idx = perm[s:s + batch].astype(np.int32)
                scale = 1.0 / len(idx)
                while True:
                    for p in lobby.take():
                        active.append(p)
                        log(f"\n[сеть] в обучение добавлен: {p.name}")
                    if not active:
                        log("\n[сеть] не осталось ни одного участника, жду подключения ...")
                        while lobby.count() == 0:
                            time.sleep(0.5)
                        continue
                    weights = [p.value for p in params]
                    counts = split_counts(len(idx), [p.speed for p in active])
                    jobs, off = [], 0
                    for p, c in zip(active, counts):
                        if c:
                            jobs.append((p, c, pool.submit(
                                p.step, weights, Xtr, ytr, idx[off:off + c], scale)))
                        off += c
                    results, failed = [], []
                    for p, c, fut in jobs:
                        try:
                            results.append((p, c, fut.result()))
                        except Exception as e:
                            if not p.remote:
                                raise
                            failed.append((p, e))
                    if failed:
                        for p, e in failed:
                            log(f"\n[сеть] отключён {p.name}: {e}. Повторяю шаг без него.")
                            p.close(farewell=False)
                            active.remove(p)
                        continue
                    break

                for pm in params:
                    pm.grad[...] = 0
                step_loss, step_correct = 0.0, 0
                for p, c, (l, cc, grads, dt, msgs) in results:
                    step_loss += l
                    step_correct += cc
                    for pm, g in zip(params, grads):
                        pm.grad += g
                    update_speed(p, c, dt)
                    for m in msgs:
                        log("\n" + m)
                opt.step()
                tot_loss += step_loss
                tot_correct += step_correct
                seen += len(idx)
                now = time.time()
                if now - last_print > 0.25 or seen == n:
                    last_print = now
                    print(progress_line(ep, epochs, seen, n, tot_loss / seen,
                                        tot_correct / seen, seen / max(now - t0, 1e-6)),
                          end="", flush=True)
            print()
            train_time = time.time() - t0
            if local:
                local.group.set_weights([p.value for p in params])
                _, test_acc = local.group.evaluate(Xte, yte)
            else:
                test_acc = _evaluate_cpu(master, master_be, Xte, yte, micro)
            total = sum(p.speed for p in active) or 1.0
            log(f"  итог эпохи {ep}: потери {tot_loss / n:.4f}, "
                f"точность на обучении {100 * tot_correct / n:.1f}%, "
                f"на проверке {100 * test_acc:.1f}%, время {train_time:.1f} с")
            log("  доля работы: " + "; ".join(
                f"{p.name} {100 * p.speed / total:.0f}%" for p in active))
            history.append({"epoch": ep, "loss": tot_loss / n,
                            "train_acc": tot_correct / n, "test_acc": test_acc})
            if out_path:
                save_model(out_path, master, master_be,
                           extra={"class_names": data["classes"], "prep": data["prep"]})
        if out_path:
            log(f"Модель сохранена: {out_path}")
        return history
    finally:
        for p in active:
            p.close()
        lobby.close()
        pool.shutdown(wait=False)


def _evaluate_cpu(model, be, X, y, micro):
    correct = 0
    for i in range(0, len(X), micro):
        _, c, _ = be.softmax_xent(model.forward(X[i:i + micro], train=False), y[i:i + micro], 0.0)
        correct += c
    return correct / len(X)


# --- рабочий компьютер ---

def run_worker(server, backends, port=DEFAULT_PORT, key="", log=print):
    names = [be.name for be in backends]
    log(f"Видеокарты этого компьютера: {', '.join(names)}")
    log(f"Подключаюсь к {server}:{port} ...")
    try:
        sock = socket.create_connection((server, port), timeout=15)
    except OSError as e:
        raise SystemExit(f"Не удалось подключиться к {server}:{port}: {e}\n"
                         "Проверьте, что сервер запущен, адрес верный и брандмауэр "
                         "на сервере разрешает подключения.")
    _tune(sock)
    sock.settimeout(None)
    group = None
    try:
        send_msg(sock, {"cmd": "hello", "version": PROTOCOL, "key": key,
                        "name": socket.gethostname(), "devices": names})
        log("Подключено. Получаю данные ...")
        h, arrays = recv_msg(sock)
        if h.get("cmd") == "reject":
            raise SystemExit(f"Сервер отказал: {h.get('reason')}")
        if h.get("cmd") != "init" or len(arrays) != 2:
            raise SystemExit("Сервер прислал неожиданный ответ.")
        X, y = arrays
        X = X.astype(np.float32) / 255.0 if h["x_kind"] == "u8" else X.astype(np.float32)
        try:
            group = LocalGroup(backends, h["cfg"], h["seed"], h["micro"])
        except Exception as e:
            send_msg(sock, {"cmd": "error", "message": f"не удалось создать модель: {e}"})
            raise
        send_msg(sock, {"cmd": "ready"})
        log(f"Получено {len(X)} картинок. Жду задания от сервера ...")

        steps, samples, t_last = 0, 0, time.time()
        while True:
            h, arrays = recv_msg(sock)
            cmd = h.get("cmd")
            if cmd == "done":
                log("Сервер завершил обучение. Готово.")
                return
            if cmd != "step":
                continue
            weights, idx = arrays[:-1], arrays[-1]
            if len(idx) == 0 or idx.min() < 0 or idx.max() >= len(X):
                send_msg(sock, {"cmd": "error", "message": "неверные номера примеров"})
                continue
            try:
                group.set_weights(weights)
                loss, correct, grads, dt = group.compute(X[idx], y[idx], float(h["scale"]))
            except Exception as e:
                send_msg(sock, {"cmd": "error", "message": str(e)})
                raise
            send_msg(sock, {"cmd": "grads", "loss": loss, "correct": correct,
                            "time": dt, "msgs": group.messages()}, grads)
            steps += 1
            samples += len(idx)
            if time.time() - t_last > 10:
                t_last = time.time()
                log(f"  выполнено шагов: {steps}, обработано картинок: {samples}")
    except (ConnectionError, OSError) as e:
        log(f"Связь с сервером потеряна: {e}")
    finally:
        if group:
            group.close()
        sock.close()
