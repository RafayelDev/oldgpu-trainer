"""Оптимизаторы. Работают на том бэкенде, где лежат веса."""
import math


class Adam:
    def __init__(self, be, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
        self.be, self.params = be, params
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, b1, b2, eps, wd
        self.m = [be.zeros(p.shape) for p in params]
        self.v = [be.zeros(p.shape) for p in params]
        self.t = 0

    def step(self):
        self.t += 1
        lr_t = self.lr * math.sqrt(1 - self.b2 ** self.t) / (1 - self.b1 ** self.t)
        for p, m, v in zip(self.params, self.m, self.v):
            self.be.adam_(p.value, p.grad, m, v, lr_t, self.b1, self.b2,
                          self.eps, self.lr * self.wd)

    def zero_grad(self):
        for p in self.params:
            self.be.fill0_(p.grad)


class SGD:
    def __init__(self, be, params, lr=0.01, momentum=0.9, wd=0.0):
        self.be, self.params = be, params
        self.lr, self.mu, self.wd = lr, momentum, wd
        self.buf = [be.zeros(p.shape) for p in params]

    def step(self):
        for p, b in zip(self.params, self.buf):
            self.be.sgd_(p.value, p.grad, b, self.lr, self.mu, self.wd)

    def zero_grad(self):
        for p in self.params:
            self.be.fill0_(p.grad)


def make_optimizer(name, be, params, lr):
    if name == "sgd":
        return SGD(be, params, lr=lr or 0.01)
    return Adam(be, params, lr=lr or 1e-3)
