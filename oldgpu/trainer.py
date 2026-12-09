"""Цикл обучения: одна или несколько видеокарт.

Несколько карт работают по схеме «параллелизм по данным»:
  * у каждой карты своя копия модели;
  * батч делится между картами пропорционально их скорости
    (скорость измеряется на ходу, поэтому GT 1030 получает больше работы,
    чем GT 730);
  * градиенты собираются в оперативной памяти и суммируются;
  * шаг оптимизатора выполняется один раз на процессоре,
    новые веса рассылаются на все карты.
"""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .backend import NumpyBackend
from .nn import build_model, save_model
from .optim import make_optimizer

OOM_MARKERS = ("MEM_OBJECT_ALLOCATION_FAILURE", "OUT_OF_RESOURCES",
               "OUT_OF_HOST_MEMORY", "MEMORYERROR")


def is_oom(e):
    if isinstance(e, MemoryError):
        return True
    text = f"{type(e).__name__} {e}".upper()
    return any(m in text for m in OOM_MARKERS)


class Worker:
    """Копия модели на одном устройстве."""

    def __init__(self, be, cfg, seed, micro):
        self.be = be
        self.model = build_model(cfg, be, seed)
        self.params = self.model.params()
        self.micro = micro
        self.speed = 1.0  # до первого замера все устройства считаются равными
        self.measured = False
        self.messages = []

    def zero_grad(self):
        for p in self.params:
            self.be.fill0_(p.grad)

    def _shrink(self):
        self.model.clear()
        self.be.free_cache()
        self.micro = max(1, self.micro // 2)
        self.messages.append(f"[!] {self.be.name}: не хватило видеопамяти, "
                             f"микро-батч уменьшен до {self.micro}")

    def run(self, X, y, scale):
        """Прямой и обратный проход по своей части батча.
        Градиенты накапливаются в p.grad. При нехватке памяти
        микро-батч уменьшается, и часть батча считается заново."""
        while True:
            try:
                loss, correct = 0.0, 0
                for i in range(0, len(X), self.micro):
                    xb = self.be.to_device(X[i:i + self.micro])
                    logits = self.model.forward(xb, train=True)
                    l, c, g = self.be.softmax_xent(logits, y[i:i + self.micro], scale)
                    self.model.backward(g)
                    loss += l
                    correct += c
                self.be.finish()
                return loss, correct
            except Exception as e:
                if not is_oom(e) or self.micro == 1:
                    raise
                self.zero_grad()
                self._shrink()

    def timed_run(self, X, y, scale):
        t = time.perf_counter()
        loss, correct = self.run(X, y, scale)
        return loss, correct, time.perf_counter() - t

    def evaluate(self, X, y):
        while True:
            try:
                loss, correct = 0.0, 0
                for i in range(0, len(X), self.micro):
                    logits = self.model.forward(self.be.to_device(X[i:i + self.micro]),
                                                train=False)
                    l, c, _ = self.be.softmax_xent(logits, y[i:i + self.micro], 0.0)
                    loss += l
                    correct += c
                return loss / len(X), correct / len(X)
            except Exception as e:
                if not is_oom(e) or self.micro == 1:
                    raise
                self._shrink()


def split_counts(n, speeds):
    """Делит n примеров пропорционально скоростям.
    Каждое устройство получает минимум 1 пример (если их хватает),
    чтобы его скорость продолжала измеряться."""
    k = len(speeds)
    base = 1 if n >= k else 0
    w = np.asarray(speeds, np.float64)
    raw = w / w.sum() * (n - base * k)
    counts = np.floor(raw).astype(int)
    rest = n - base * k - counts.sum()
    counts[np.argsort(-(raw - counts))[:rest]] += 1
    return counts + base


def update_speed(obj, n, seconds):
    """Скользящее среднее скорости (примеров в секунду)."""
    sp = n / max(seconds, 1e-6)
    obj.speed = 0.8 * obj.speed + 0.2 * sp if obj.measured else sp
    obj.measured = True


def short_name(be_name):
    return be_name.replace(" (OpenCL)", "")


class LocalGroup:
    """Все выбранные устройства этого компьютера.

    Получает веса, считает градиенты по своей части данных
    и возвращает их суммой в оперативной памяти. Используется
    при обучении на нескольких картах и при обучении по сети.
    """

    def __init__(self, backends, cfg, seed, micro):
        self.workers = [Worker(be, cfg, seed, micro) for be in backends]
        self.pool = (ThreadPoolExecutor(max_workers=len(self.workers))
                     if len(self.workers) > 1 else None)
        self.name = ", ".join(short_name(w.be.name) for w in self.workers)

    def set_weights(self, arrays):
        for w in self.workers:
            for p, a in zip(w.params, arrays):
                w.be.set_(p.value, a)

    def compute(self, X, y, scale):
        """Возвращает (сумма потерь, верных ответов, градиенты, секунды)."""
        t0 = time.perf_counter()
        loss, correct = 0.0, 0
        if self.pool is None:
            w = self.workers[0]
            l, c, dt = w.timed_run(X, y, scale)
            update_speed(w, len(X), dt)
            loss, correct = l, c
        else:
            counts = split_counts(len(X), [w.speed for w in self.workers])
            jobs, off = [], 0
            for w, c in zip(self.workers, counts):
                if c:
                    jobs.append((w, c, self.pool.submit(
                        w.timed_run, X[off:off + c], y[off:off + c], scale)))
                off += c
            for w, c, fut in jobs:
                l, cc, dt = fut.result()
                loss += l
                correct += cc
                update_speed(w, c, dt)
        grads = None
        for w in self.workers:
            host = [np.array(w.be.to_host(p.grad), np.float32) for p in w.params]
            if grads is None:
                grads = host
            else:
                for g, h in zip(grads, host):
                    g += h
            w.zero_grad()
        return loss, correct, grads, time.perf_counter() - t0

    def evaluate(self, X, y):
        return max(self.workers, key=lambda w: w.speed).evaluate(X, y)

    def messages(self):
        out = []
        for w in self.workers:
            out.extend(w.messages)
            w.messages.clear()
        return out

    def share_line(self):
        total = sum(w.speed for w in self.workers)
        return ", ".join(f"{short_name(w.be.name)} {100 * w.speed / total:.0f}%"
                         for w in self.workers)

    def close(self):
        if self.pool:
            self.pool.shutdown()


def progress_line(ep, epochs, seen, n, loss, acc, speed, width=24):
    done = int(width * seen / n)
    bar = "#" * done + "." * (width - done)
    return (f"\rЭпоха {ep}/{epochs} [{bar}] {100 * seen / n:5.1f}% | "
            f"потери {loss:.4f} | точность {100 * acc:5.1f}% | {speed:6.0f} картинок/с ")


def train(cfg, data, backends, epochs=5, batch=64, micro=None, opt_name="adam",
          lr=None, out_path="model.npz", seed=0, log=print):
    Xtr, ytr = data["train"]
    Xte, yte = data["test"]
    n = len(Xtr)
    batch = max(1, min(batch, n))
    micro = max(1, min(micro or batch, batch))

    multi = len(backends) > 1
    if multi:
        group = LocalGroup(backends, cfg, seed, micro)
        master_be = NumpyBackend()
        master = build_model(cfg, master_be, seed)
    else:
        single = Worker(backends[0], cfg, seed, micro)
        master_be, master = single.be, single.model
    opt = make_optimizer(opt_name, master_be, master.params(), lr)

    nparams = f"{master.num_params():,}".replace(",", " ")
    log(f"Модель: {cfg['arch'].upper()}, параметров: {nparams}")
    log(f"Данные: {n} для обучения, {len(Xte)} для проверки, классов: {cfg['classes']}")
    log("Устройства: " + ", ".join(be.name for be in backends))
    log(f"Батч: {batch}, микро-батч: {micro}, оптимизатор: {opt_name}")
    if multi:
        log("Режим: несколько устройств, батч делится по скорости карт.")

    rng = np.random.default_rng(seed)
    history = []
    try:
        for ep in range(1, epochs + 1):
            perm = rng.permutation(n)
            t0 = time.time()
            last_print = 0.0
            tot_loss, tot_correct, seen = 0.0, 0, 0
            for s in range(0, n, batch):
                idx = perm[s:s + batch]
                Xc, yc = Xtr[idx], ytr[idx]
                scale = 1.0 / len(idx)
                if multi:
                    group.set_weights([p.value for p in master.params()])
                    l, cc, grads, _ = group.compute(Xc, yc, scale)
                    for p, g in zip(master.params(), grads):
                        p.grad[...] = g
                    msgs = group.messages()
                else:
                    l, cc = single.run(Xc, yc, scale)
                    msgs = single.messages[:]
                    single.messages.clear()
                opt.step()
                opt.zero_grad()
                tot_loss += l
                tot_correct += cc
                seen += len(idx)
                for m in msgs:
                    log("\n" + m)
                now = time.time()
                if now - last_print > 0.25 or seen == n:
                    last_print = now
                    print(progress_line(ep, epochs, seen, n, tot_loss / seen,
                                        tot_correct / seen, seen / max(now - t0, 1e-6)),
                          end="", flush=True)
            print()
            train_time = time.time() - t0
            if multi:
                group.set_weights([p.value for p in master.params()])
                test_loss, test_acc = group.evaluate(Xte, yte)
            else:
                test_loss, test_acc = single.evaluate(Xte, yte)
            line = (f"  итог эпохи {ep}: потери {tot_loss / n:.4f}, "
                    f"точность на обучении {100 * tot_correct / n:.1f}%, "
                    f"на проверке {100 * test_acc:.1f}%, время {train_time:.1f} с")
            if multi:
                line += "\n  доля работы: " + group.share_line()
            log(line)
            history.append({"epoch": ep, "loss": tot_loss / n,
                            "train_acc": tot_correct / n, "test_acc": test_acc})
            if out_path:
                save_model(out_path, master, master_be,
                           extra={"class_names": data["classes"], "prep": data["prep"]})
        if out_path:
            log(f"Модель сохранена: {out_path}")
    finally:
        if multi:
            group.close()
    return history
