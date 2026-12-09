"""Самопроверка: сравнивает вычисления на видеокарте с эталоном на процессоре.

На старых картах и драйверах бывают ошибки, поэтому перед обучением
полезно убедиться, что карта считает правильно.
"""
import numpy as np

from .backend import NumpyBackend
from .nn import build_model


def _err(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-6))


def check_backend(be, log=print, tol=1e-4):
    ref = NumpyBackend()
    rng = np.random.default_rng(1)
    rnd = lambda *s: rng.standard_normal(s).astype(np.float32)
    H = be.to_host
    D = be.to_device
    results = []

    def check(name, got, want, t=tol):
        e = _err(got, want)
        results.append((name, e, e < t))

    # Умножение матриц во всех вариантах транспонирования.
    M, N, K = 37, 29, 53
    for tA in (False, True):
        for tB in (False, True):
            A = rnd(K, M) if tA else rnd(M, K)
            Bm = rnd(N, K) if tB else rnd(K, N)
            check(f"matmul tA={int(tA)} tB={int(tB)}",
                  H(be.matmul(D(A), D(Bm), tA, tB)), ref.matmul(A, Bm, tA, tB))
    A, Bm, C = rnd(M, K), rnd(K, N), rnd(M, N)
    out = D(C)
    be.matmul(D(A), D(Bm), out=out, accumulate=True)
    check("matmul с накоплением", H(out), C + A @ Bm)

    X, b = rnd(700, 33), rnd(33)
    Xd = D(X)
    be.add_bias_(Xd, D(b))
    check("add_bias", H(Xd), X + b)
    acc = D(b)
    be.colsum_acc_(D(X), acc)
    check("сумма по столбцам", H(acc), b + X.sum(0))

    x, dy = rnd(5, 7, 3), rnd(5, 7, 3)
    y = be.relu(D(x))
    check("relu", H(y), ref.relu(x))
    check("relu назад", H(be.relu_backward(D(dy), y)), ref.relu_backward(dy, ref.relu(x)))

    for (k, s, p) in [(3, 1, 1), (3, 2, 0), (5, 1, 2)]:
        x = rnd(2, 9, 9, 3)
        cg, OH, OW = be.im2col(D(x), k, s, p)
        cr, _, _ = ref.im2col(x, k, s, p)
        check(f"im2col k={k} s={s} p={p}", H(cg), cr)
        dc = rnd(*cr.shape)
        check(f"col2im k={k} s={s} p={p}",
              H(be.col2im(D(dc), x.shape, k, s, p, OH, OW)),
              ref.col2im(dc, x.shape, k, s, p, OH, OW))

    x = rnd(2, 9, 8, 4)
    yg, ig = be.maxpool(D(x), 2)
    yr, ir = ref.maxpool(x, 2)
    check("maxpool", H(yg), yr)
    dy = rnd(*yr.shape)
    check("maxpool назад", H(be.maxpool_backward(D(dy), ig, x.shape, 2)),
          ref.maxpool_backward(dy, ir, x.shape, 2))

    z = rnd(13, 10) * 3
    lab = rng.integers(0, 10, 13).astype(np.int32)
    lg, cg_, gg = be.softmax_xent(D(z), lab, 0.5)
    lr_, cr_, gr = ref.softmax_xent(z, lab, 0.5)
    check("softmax: потери", lg, lr_)
    check("softmax: точность", cg_, cr_, 1e-9)
    check("softmax: градиент", H(gg), gr)

    p, g, m, v = rnd(100), rnd(100), rnd(100), np.abs(rnd(100))
    pd, md, vd = D(p), D(m), D(v)
    be.adam_(pd, D(g), md, vd, 1e-2, 0.9, 0.999, 1e-8, 1e-4)
    pr, mr, vr = p.copy(), m.copy(), v.copy()
    ref.adam_(pr, g, mr, vr, 1e-2, 0.9, 0.999, 1e-8, 1e-4)
    check("adam", H(pd), pr)
    bd = D(m)
    pd = D(p)
    be.sgd_(pd, D(g), bd, 0.1, 0.9, 1e-4)
    pr, br = p.copy(), m.copy()
    ref.sgd_(pr, g, br, 0.1, 0.9, 1e-4)
    check("sgd", H(pd), pr)

    # Вся сеть целиком: прямой и обратный проход.
    for arch in ("mlp", "cnn"):
        cfg = {"arch": arch, "input": [12, 12, 3], "classes": 5}
        mg, mr = build_model(cfg, be, 7), build_model(cfg, ref, 7)
        xb = rnd(6, 12, 12, 3)
        yb = rng.integers(0, 5, 6).astype(np.int32)
        _, _, g1 = be.softmax_xent(mg.forward(D(xb)), yb, 1 / 6)
        _, _, g2 = ref.softmax_xent(mr.forward(xb), yb, 1 / 6)
        mg.backward(g1)
        mr.backward(g2)
        worst = max(_err(H(a.grad), b.grad) for a, b in zip(mg.params(), mr.params()))
        results.append((f"сеть {arch.upper()}: градиенты", worst, worst < 1e-3))

    be.finish()
    ok = all(r[2] for r in results)
    for name, e, good in results:
        log(f"  {'OK ' if good else 'ОШИБКА'} {name:<28} отклонение {e:.1e}")
    return ok
