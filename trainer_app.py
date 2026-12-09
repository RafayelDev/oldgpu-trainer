#!/usr/bin/env python
"""OldGPU Trainer — обучение нейросетей на старых видеокартах.

Запуск без параметров открывает меню. Команды:
  python trainer_app.py devices                    список устройств
  python trainer_app.py selftest [--device all]    проверка, что карта считает верно
  python trainer_app.py bench [--device all]       тест скорости
  python trainer_app.py train --dataset mnist --model cnn --epochs 5 [--device all]
  python trainer_app.py train --dataset C:/мои_картинки --size 32 --model cnn
  python trainer_app.py predict models/mnist_cnn.npz картинка.png

Обучение по сети (несколько компьютеров):
  python trainer_app.py server --dataset mnist --workers 5      на главном ПК
  python trainer_app.py worker --server 192.168.1.10            на остальных ПК
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from oldgpu import backend as B  # noqa: E402
from oldgpu import net  # noqa: E402
from oldgpu.data import BUILTIN, load_builtin, load_folder, load_for_predict  # noqa: E402
from oldgpu.nn import build_model, load_model  # noqa: E402
from oldgpu.selftest import check_backend  # noqa: E402
from oldgpu.trainer import train  # noqa: E402

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"


def cmd_devices(args):
    if B.cl is None:
        print("pyopencl не установлен: доступен только процессор.")
        print("Установите: pip install pyopencl")
        return
    devices = B.list_opencl_devices()
    if not devices:
        print("Устройства OpenCL не найдены. Установите или обновите драйвер видеокарты.")
        return
    print("Устройства OpenCL (номер используется в --device):")
    for i, d in enumerate(devices):
        print(f"  {i}: {B.describe_device(d)}")
    print("  cpu: процессор через NumPy")
    print("  all: все видеокарты сразу")


def cmd_selftest(args):
    backends = [be for be in B.get_backends(args.device) if be.is_gpu]
    if not backends:
        print("Нет видеокарт для проверки.")
        return
    all_ok = True
    for be in backends:
        print(f"Проверяю {be.name} ...")
        ok = check_backend(be)
        all_ok &= ok
        print("  => всё верно" if ok else "  => ЕСТЬ ОШИБКИ: эту карту лучше не использовать")
    print("Самопроверка пройдена." if all_ok else "Самопроверка НЕ пройдена.")


def _bench_one(be, steps=10):
    n = 1024
    a = be.to_device(np.random.rand(n, n))
    be.matmul(a, a)
    be.finish()
    t = time.perf_counter()
    for _ in range(5):
        be.matmul(a, a)
    be.finish()
    gflops = 5 * 2 * n ** 3 / (time.perf_counter() - t) / 1e9

    cfg = {"arch": "cnn", "input": [28, 28, 1], "classes": 10}
    model = build_model(cfg, be)
    xb = np.random.rand(64, 28, 28, 1).astype(np.float32)
    yb = np.random.randint(0, 10, 64).astype(np.int32)

    def step():
        _, _, g = be.softmax_xent(model.forward(be.to_device(xb)), yb, 1 / 64)
        model.backward(g)

    step()
    be.finish()
    t = time.perf_counter()
    for _ in range(steps):
        step()
    be.finish()
    ips = steps * 64 / (time.perf_counter() - t)
    return gflops, ips


def cmd_bench(args):
    backends = [B.NumpyBackend()] + [be for be in B.get_backends(args.device) if be.is_gpu]
    print("Тест скорости: умножение матриц 1024x1024 и обучение маленькой CNN (28x28, батч 64)")
    for be in backends:
        try:
            gflops, ips = _bench_one(be)
            print(f"  {be.name:<45} {gflops:7.1f} GFLOPS | {ips:7.0f} картинок/с при обучении")
        except Exception as e:
            print(f"  {be.name:<45} ошибка: {e}")


def _load_data(name, size, gray):
    if name in BUILTIN:
        print(f"Набор данных: {BUILTIN[name]['title']}")
        return load_builtin(name, DATA_DIR), name
    print(f"Загружаю картинки из папки {name}")
    data = load_folder(name, size=size, gray=gray)
    return data, Path(name).name or "custom"


def _prepare_training(args):
    data, tag = _load_data(args.dataset, args.size, args.gray)
    cfg = {"arch": args.model, "input": data["input"], "classes": len(data["classes"])}
    MODELS_DIR.mkdir(exist_ok=True)
    out = args.out or str(MODELS_DIR / f"{tag}_{args.model}.npz")
    return data, cfg, out


def cmd_train(args):
    data, cfg, out = _prepare_training(args)
    backends = B.get_backends(args.device)
    train(cfg, data, backends, epochs=args.epochs, batch=args.batch or 64,
          micro=args.micro, opt_name=args.opt, lr=args.lr, out_path=out, seed=args.seed)


def cmd_server(args):
    data, cfg, out = _prepare_training(args)
    backends = [] if args.device.lower() == "none" else B.get_backends(args.device)
    net.serve(cfg, data, backends, epochs=args.epochs, batch=args.batch or 256,
              micro=args.micro or 64, opt_name=args.opt, lr=args.lr, out_path=out,
              seed=args.seed, port=args.port, key=args.key, wait_for=args.workers,
              bind=args.bind)


def cmd_worker(args):
    net.run_worker(args.server, B.get_backends(args.device), port=args.port, key=args.key)


def cmd_predict(args):
    be = B.get_backend(args.device)
    model = load_model(args.model, be)
    cfg = model.cfg
    names = cfg.get("class_names") or [str(i) for i in range(cfg["classes"])]
    x = load_for_predict(args.image, cfg["prep"])
    z = be.to_host(model.forward(be.to_device(x), train=False))[0].astype(np.float64)
    prob = np.exp(z - z.max())
    prob /= prob.sum()
    print(f"Картинка: {args.image}")
    for i in np.argsort(-prob)[:3]:
        print(f"  {names[i]:<15} {100 * prob[i]:5.1f}%")


def build_parser():
    p = argparse.ArgumentParser(description="OldGPU Trainer — обучение ИИ на старых видеокартах")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("devices", help="список устройств")
    for name, h in (("selftest", "проверка правильности вычислений на видеокарте"),
                    ("bench", "тест скорости")):
        s = sub.add_parser(name, help=h)
        s.add_argument("--device", default="all")
    t = sub.add_parser("train", help="обучение на этом компьютере")
    sv = sub.add_parser("server", help="обучение по сети: главный компьютер")
    for q, batch_help in ((t, "размер батча (по умолчанию 64)"),
                          (sv, "размер батча (по умолчанию 256: реже обмен по сети)")):
        q.add_argument("--dataset", default="mnist",
                       help="mnist, fashion или путь к папке с подпапками-классами")
        q.add_argument("--model", choices=["mlp", "cnn"], default="cnn")
        q.add_argument("--epochs", type=int, default=5)
        q.add_argument("--batch", type=int, default=None, help=batch_help)
        q.add_argument("--micro", type=int, default=None,
                       help="микро-батч (меньше = меньше видеопамяти); подбирается сам при нехватке")
        q.add_argument("--opt", choices=["adam", "sgd"], default="adam")
        q.add_argument("--lr", type=float, default=None, help="скорость обучения")
        q.add_argument("--size", type=int, default=32, help="размер своих картинок")
        q.add_argument("--gray", action="store_true", help="свои картинки в оттенках серого")
        q.add_argument("--out", default=None, help="куда сохранить модель")
        q.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="auto", help="auto, cpu, all или номера через запятую: 0,1,2")
    sv.add_argument("--device", default="all",
                    help="видеокарты главного ПК: all, auto, cpu, номера или none (не считать)")
    sv.add_argument("--workers", type=int, default=1,
                    help="сколько рабочих компьютеров дождаться перед стартом")
    sv.add_argument("--port", type=int, default=net.DEFAULT_PORT)
    sv.add_argument("--key", default="", help="пароль, который должны указать рабочие")
    sv.add_argument("--bind", default="0.0.0.0", help="сетевой адрес для приёма подключений")
    w = sub.add_parser("worker", help="обучение по сети: рабочий компьютер")
    w.add_argument("--server", required=True, help="IP-адрес главного компьютера")
    w.add_argument("--port", type=int, default=net.DEFAULT_PORT)
    w.add_argument("--key", default="", help="пароль, если он задан на сервере")
    w.add_argument("--device", default="all", help="all, auto, cpu или номера через запятую")
    pr = sub.add_parser("predict", help="распознать картинку")
    pr.add_argument("model")
    pr.add_argument("image")
    pr.add_argument("--device", default="cpu")
    return p


# --- меню ---

def _ask(prompt, default=None):
    tail = f" [{default}]" if default is not None else ""
    ans = input(f"{prompt}{tail}: ").strip().strip('"')
    return ans or (str(default) if default is not None else "")


def _ask_int(prompt, default):
    while True:
        a = _ask(prompt, default)
        if a.isdigit() and int(a) > 0:
            return int(a)
        print("Введите целое число больше нуля.")


def _menu_train(parser, dataset, extra=()):
    arch = "cnn" if _ask("Модель: 1 — простая (MLP), 2 — свёрточная (CNN)", 2) != "1" else "mlp"
    epochs = _ask_int("Сколько эпох", 5)
    device = _ask("Устройство: auto, cpu, all (все видеокарты) или номера 0,1,2", "auto")
    cmd_train(parser.parse_args(["train", "--dataset", dataset, "--model", arch,
                                 "--epochs", str(epochs), "--device", device, *extra]))


def _menu_dataset():
    a = _ask("Данные: 1 — MNIST (цифры), 2 — Fashion-MNIST (одежда), 3 — своя папка", 1)
    if a == "2":
        return ["--dataset", "fashion"]
    if a == "3":
        return ["--dataset", _ask("Путь к папке (внутри по подпапке на класс)"),
                "--size", str(_ask_int("Размер картинок", 32))]
    return ["--dataset", "mnist"]


def _menu_server(parser):
    ds = _menu_dataset()
    arch = "cnn" if _ask("Модель: 1 — простая (MLP), 2 — свёрточная (CNN)", 2) != "1" else "mlp"
    epochs = _ask_int("Сколько эпох", 5)
    workers = _ask_int("Сколько рабочих компьютеров дождаться", 1)
    key = _ask("Пароль для подключения (Enter — без пароля)", "")
    cmd_server(parser.parse_args(["server", *ds, "--model", arch, "--epochs", str(epochs),
                                  "--workers", str(workers), "--key", key]))


def _menu_worker(parser):
    ip = _ask("IP-адрес главного компьютера (его показывает сервер)")
    key = _ask("Пароль (Enter — без пароля)", "")
    cmd_worker(parser.parse_args(["worker", "--server", ip, "--key", key]))


def menu(parser):
    actions = {
        "1": ("Показать устройства", lambda: cmd_devices(None)),
        "2": ("Самопроверка видеокарт", lambda: cmd_selftest(parser.parse_args(["selftest"]))),
        "3": ("Тест скорости (процессор против видеокарт)",
              lambda: cmd_bench(parser.parse_args(["bench"]))),
        "4": ("Обучить на MNIST (рукописные цифры)", lambda: _menu_train(parser, "mnist")),
        "5": ("Обучить на Fashion-MNIST (одежда)", lambda: _menu_train(parser, "fashion")),
        "6": ("Обучить на своих картинках", lambda: _menu_train(
            parser, _ask("Путь к папке (внутри по подпапке на класс)"),
            ["--size", str(_ask_int("Размер картинок", 32))])),
        "7": ("Распознать картинку", lambda: cmd_predict(parser.parse_args([
            "predict", _ask("Файл модели", str(MODELS_DIR / "mnist_cnn.npz")),
            _ask("Файл картинки")]))),
        "8": ("Обучение по сети: этот компьютер ГЛАВНЫЙ", lambda: _menu_server(parser)),
        "9": ("Обучение по сети: этот компьютер РАБОЧИЙ", lambda: _menu_worker(parser)),
    }
    while True:
        print("\n=== OldGPU Trainer: обучение ИИ на старых видеокартах ===")
        for k, (title, _) in actions.items():
            print(f"  {k}) {title}")
        print("  0) Выход")
        try:
            choice = input("Выберите пункт: ").strip()
        except EOFError:
            return
        if choice == "0":
            return
        if choice in actions:
            try:
                actions[choice][1]()
            except KeyboardInterrupt:
                print("\nОстановлено.")
            except SystemExit as e:
                if e.code not in (None, 0):
                    print(e)
            except Exception as e:
                print(f"Ошибка: {e}")


def main():
    # Не падать на консолях, которые не умеют выводить какие-то символы.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd is None:
        menu(parser)
        return
    {"devices": cmd_devices, "selftest": cmd_selftest, "bench": cmd_bench,
     "train": cmd_train, "predict": cmd_predict, "server": cmd_server,
     "worker": cmd_worker}[args.cmd](args)


if __name__ == "__main__":
    main()
