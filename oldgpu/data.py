"""Загрузка данных: MNIST, Fashion-MNIST и папка со своими картинками."""
import gzip
import struct
import urllib.request
from pathlib import Path

import numpy as np

BUILTIN = {
    "mnist": {
        "url": "https://ossci-datasets.s3.amazonaws.com/mnist/",
        "classes": [str(i) for i in range(10)],
        "title": "MNIST (рукописные цифры)",
    },
    "fashion": {
        "url": "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/",
        "classes": ["Футболка", "Брюки", "Свитер", "Платье", "Пальто",
                    "Сандалии", "Рубашка", "Кроссовки", "Сумка", "Ботинки"],
        "title": "Fashion-MNIST (одежда)",
    },
}
FILES = {
    "train_x": "train-images-idx3-ubyte.gz",
    "train_y": "train-labels-idx1-ubyte.gz",
    "test_x": "t10k-images-idx3-ubyte.gz",
    "test_y": "t10k-labels-idx1-ubyte.gz",
}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}


def _read_idx(path):
    with gzip.open(path, "rb") as f:
        data = f.read()
    ndim = data[3]
    dims = struct.unpack(">" + "I" * ndim, data[4:4 + 4 * ndim])
    return np.frombuffer(data, np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_builtin(name, root, log=print):
    info = BUILTIN[name]
    folder = Path(root) / name
    folder.mkdir(parents=True, exist_ok=True)
    for fname in FILES.values():
        target = folder / fname
        if not target.exists():
            log(f"Скачиваю {fname} ...")
            tmp = target.with_suffix(".part")
            urllib.request.urlretrieve(info["url"] + fname, tmp)
            tmp.replace(target)
    arr = {k: _read_idx(folder / f) for k, f in FILES.items()}
    to_x = lambda a: (a.astype(np.float32) / 255.0)[..., None]  # NHWC, 1 канал
    return {
        "train": (to_x(arr["train_x"]), arr["train_y"].astype(np.int32)),
        "test": (to_x(arr["test_x"]), arr["test_y"].astype(np.int32)),
        "classes": info["classes"],
        "input": [28, 28, 1],
        # В MNIST белый рисунок на чёрном фоне; обычную картинку
        # (тёмное на светлом) при распознавании переворачиваем автоматически.
        "prep": {"size": 28, "gray": True, "invert": "auto"},
    }


def _load_image(path, size, gray):
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("L" if gray else "RGB").resize((size, size))
        a = np.asarray(im, np.float32) / 255.0
    return a[..., None] if gray else a


def load_folder(path, size=32, gray=False, test_frac=0.1, seed=0, log=print):
    """Папка, в которой каждая подпапка — отдельный класс:
    data/кошки/*.jpg, data/собаки/*.jpg ..."""
    try:
        import PIL  # noqa: F401
    except ImportError:
        raise SystemExit("Для своих картинок нужен Pillow: pip install pillow")
    root = Path(path)
    if not root.is_dir():
        raise SystemExit(f"Папка не найдена: {root}")
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    if len(classes) < 2:
        raise SystemExit("Нужно минимум 2 подпапки (по одной на класс).")
    xs, ys = [], []
    for ci, cname in enumerate(classes):
        files = [f for f in sorted((root / cname).rglob("*"))
                 if f.suffix.lower() in IMAGE_EXT]
        log(f"  {cname}: {len(files)} картинок")
        for f in files:
            try:
                xs.append(_load_image(f, size, gray))
                ys.append(ci)
            except Exception as e:
                log(f"  [!] пропускаю {f.name}: {e}")
    if not xs:
        raise SystemExit("Картинки не найдены.")
    X = np.stack(xs).astype(np.float32)
    y = np.array(ys, np.int32)
    perm = np.random.default_rng(seed).permutation(len(X))
    X, y = X[perm], y[perm]
    nt = max(1, int(len(X) * test_frac))
    return {
        "train": (X[nt:], y[nt:]),
        "test": (X[:nt], y[:nt]),
        "classes": classes,
        "input": [size, size, 1 if gray else 3],
        "prep": {"size": size, "gray": gray, "invert": False},
    }


def load_for_predict(path, prep):
    a = _load_image(path, prep["size"], prep["gray"])
    inv = prep.get("invert")
    if inv is True or (inv == "auto" and a.mean() > 0.5):
        a = 1.0 - a
    return a[None].astype(np.float32)
