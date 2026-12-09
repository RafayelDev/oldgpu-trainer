"""Слои нейросети, сборка модели, сохранение и загрузка."""
import json

import numpy as np


class Param:
    def __init__(self, be, value):
        self.shape = value.shape
        self.value = be.to_device(value)
        self.grad = be.zeros(value.shape)


class Layer:
    params_list = ()

    def __init__(self, be):
        self.be = be
        self.cache = {}

    def params(self):
        return list(self.params_list)


class Linear(Layer):
    def __init__(self, be, fin, fout, rng):
        super().__init__(be)
        self.W = Param(be, rng.normal(0, np.sqrt(2.0 / fin), (fout, fin)))
        self.b = Param(be, np.zeros(fout))
        self.params_list = (self.W, self.b)

    def forward(self, x, train):
        y = self.be.matmul(x, self.W.value, tB=True)
        self.be.add_bias_(y, self.b.value)
        if train:
            self.cache["x"] = x
        return y

    def backward(self, dy, need_dx):
        be, x = self.be, self.cache.pop("x")
        be.matmul(dy, x, tA=True, out=self.W.grad, accumulate=True)
        be.colsum_acc_(dy, self.b.grad)
        return be.matmul(dy, self.W.value) if need_dx else None


class Conv2d(Layer):
    """Свёртка через im2col + умножение матриц.

    Ради экономии видеопамяти развёрнутые окна (im2col) не хранятся
    между прямым и обратным проходом, а пересчитываются заново.
    """

    def __init__(self, be, cin, cout, k, rng, stride=1, pad=None):
        super().__init__(be)
        self.k, self.s = k, stride
        self.p = k // 2 if pad is None else pad
        self.cout = cout
        fan_in = k * k * cin
        self.W = Param(be, rng.normal(0, np.sqrt(2.0 / fan_in), (cout, fan_in)))
        self.b = Param(be, np.zeros(cout))
        self.params_list = (self.W, self.b)

    def forward(self, x, train):
        be = self.be
        cols, OH, OW = be.im2col(x, self.k, self.s, self.p)
        y = be.matmul(cols, self.W.value, tB=True)
        be.add_bias_(y, self.b.value)
        if train:
            self.cache["x"] = x
        return y.reshape((x.shape[0], OH, OW, self.cout))

    def backward(self, dy, need_dx):
        be, x = self.be, self.cache.pop("x")
        N, OH, OW, O = dy.shape
        d2 = dy.reshape((N * OH * OW, O))
        cols, _, _ = be.im2col(x, self.k, self.s, self.p)
        be.matmul(d2, cols, tA=True, out=self.W.grad, accumulate=True)
        be.colsum_acc_(d2, self.b.grad)
        del cols
        if not need_dx:
            return None
        dcols = be.matmul(d2, self.W.value)
        return be.col2im(dcols, x.shape, self.k, self.s, self.p, OH, OW)


class ReLU(Layer):
    def forward(self, x, train):
        y = self.be.relu(x)
        if train:
            self.cache["y"] = y
        return y

    def backward(self, dy, need_dx):
        return self.be.relu_backward(dy, self.cache.pop("y"))


class MaxPool2d(Layer):
    def __init__(self, be, size=2):
        super().__init__(be)
        self.size = size

    def forward(self, x, train):
        y, idx = self.be.maxpool(x, self.size)
        if train:
            self.cache["idx"], self.cache["shape"] = idx, x.shape
        return y

    def backward(self, dy, need_dx):
        idx, shape = self.cache.pop("idx"), self.cache.pop("shape")
        return self.be.maxpool_backward(dy, idx, shape, self.size)


class Flatten(Layer):
    def forward(self, x, train):
        if train:
            self.cache["shape"] = x.shape
        return x.reshape((x.shape[0], int(np.prod(x.shape[1:]))))

    def backward(self, dy, need_dx):
        return dy.reshape(self.cache.pop("shape"))


class Model:
    def __init__(self, layers, cfg):
        self.layers = layers
        self.cfg = cfg
        self.first_param = next(i for i, l in enumerate(layers) if l.params())

    def forward(self, x, train=True):
        for layer in self.layers:
            x = layer.forward(x, train)
        return x

    def backward(self, dy):
        # Слои до первого слоя с весами градиент не нужен.
        for i in range(len(self.layers) - 1, self.first_param - 1, -1):
            dy = self.layers[i].backward(dy, need_dx=i > self.first_param)

    def params(self):
        return [p for layer in self.layers for p in layer.params()]

    def clear(self):
        for layer in self.layers:
            layer.cache = {}

    def num_params(self):
        return sum(int(np.prod(p.shape)) for p in self.params())


def build_model(cfg, be, seed=0):
    """cfg: {'arch': 'mlp'|'cnn', 'input': [H, W, C], 'classes': n, ...}"""
    rng = np.random.default_rng(seed)
    H, W, C = cfg["input"]
    ncls = cfg["classes"]
    layers = []
    if cfg["arch"] == "mlp":
        layers.append(Flatten(be))
        fin = H * W * C
        for h in cfg.get("hidden", [256, 128]):
            layers += [Linear(be, fin, h, rng), ReLU(be)]
            fin = h
        layers.append(Linear(be, fin, ncls, rng))
    elif cfg["arch"] == "cnn":
        for ch in cfg.get("channels", [16, 32]):
            layers += [Conv2d(be, C, ch, 3, rng), ReLU(be), MaxPool2d(be, 2)]
            C, H, W = ch, H // 2, W // 2
        fc = cfg.get("fc", 128)
        layers += [Flatten(be), Linear(be, H * W * C, fc, rng), ReLU(be),
                   Linear(be, fc, ncls, rng)]
    else:
        raise ValueError(f"Неизвестная архитектура: {cfg['arch']}")
    return Model(layers, cfg)


def save_model(path, model, be, extra=None):
    cfg = dict(model.cfg, **(extra or {}))
    arrays = {f"p{i}": be.to_host(p.value) for i, p in enumerate(model.params())}
    np.savez_compressed(path, config=np.array(json.dumps(cfg, ensure_ascii=False)),
                        **arrays)


def load_model(path, be):
    z = np.load(path, allow_pickle=False)
    cfg = json.loads(str(z["config"]))
    model = build_model(cfg, be)
    for i, p in enumerate(model.params()):
        p.value = be.to_device(z[f"p{i}"])
    return model
