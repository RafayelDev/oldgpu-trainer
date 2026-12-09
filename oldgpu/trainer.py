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


def _push(master, worker):
    for pm, pw in zip(master.params(), worker.params):
        worker.be.set_(pw.value, pm.value)


def _reduce(master, workers):
    for i, pm in enumerate(master.params()):
        for w in workers:
            pm.grad += w.be.to_host(w.params[i].grad)


def _progress(ep, epochs, seen, n, loss, acc, speed, width=24):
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

    workers = [Worker(be, cfg, seed, micro) for be in backends]
    multi = len(workers) > 1
    if multi:
        master_be = NumpyBackend()
        master = build_model(cfg, master_be, seed)
        for w in workers:
            _push(master, w)
        pool = ThreadPoolExecutor(max_workers=len(workers))
    else:
        master_be, master = workers[0].be, workers[0].model
        pool = None
    opt = make_optimizer(opt_name, master_be, master.params(), lr)

    nparams = f"{master.num_params():,}".replace(",", " ")
    log(f"Модель: {cfg['arch'].upper()}, параметров: {nparams}")
    log(f"Данные: {n} для обучения, {len(Xte)} для проверки, классов: {cfg['classes']}")
    log("Устройства: " + ", ".join(w.be.name for w in workers))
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
                    counts = split_counts(len(idx), [w.speed for w in workers])
                    jobs, off = [], 0
                    for w, c in zip(workers, counts):
                        if c:
                            jobs.append((w, c, pool.submit(
                                w.timed_run, Xc[off:off + c], yc[off:off + c], scale)))
                        off += c
                    for w, c, fut in jobs:
                        l, cc, dt = fut.result()
                        tot_loss += l
                        tot_correct += cc
                        sp = c / max(dt, 1e-6)
                        w.speed = 0.8 * w.speed + 0.2 * sp if w.measured else sp
                        w.measured = True
                    _reduce(master, workers)
                    opt.step()
                    opt.zero_grad()
                    for w in workers:
                        w.zero_grad()
                        _push(master, w)
                else:
                    l, cc = workers[0].run(Xc, yc, scale)
                    tot_loss += l
                    tot_correct += cc
                    opt.step()
                    opt.zero_grad()

                seen += len(idx)
                for w in workers:
                    for m in w.messages:
                        log("\n" + m)
                    w.messages.clear()
                now = time.time()
                if now - last_print > 0.25 or seen == n:
                    last_print = now
                    print(_progress(ep, epochs, seen, n, tot_loss / seen,
                                    tot_correct / seen, seen / max(now - t0, 1e-6)),
                          end="", flush=True)
            print()
            train_time = time.time() - t0
            best = max(workers, key=lambda w: w.speed)
            test_loss, test_acc = best.evaluate(Xte, yte)
            line = (f"  итог эпохи {ep}: потери {tot_loss / n:.4f}, "
                    f"точность на обучении {100 * tot_correct / n:.1f}%, "
                    f"на проверке {100 * test_acc:.1f}%, время {train_time:.1f} с")
            if multi:
                total = sum(w.speed for w in workers)
                line += "\n  доля работы: " + ", ".join(
                    f"{w.be.name.replace(' (OpenCL)', '')} {100 * w.speed / total:.0f}%"
                    for w in workers)
            log(line)
            history.append({"epoch": ep, "loss": tot_loss / n,
                            "train_acc": tot_correct / n, "test_acc": test_acc})
            if out_path:
                save_model(out_path, master, master_be,
                           extra={"class_names": data["classes"], "prep": data["prep"]})
        if out_path:
            log(f"Модель сохранена: {out_path}")
    finally:
        if pool:
            pool.shutdown()
    return history
