// OldGPU Trainer: ядра OpenCL.
// Написаны под OpenCL 1.1, чтобы работать на старых картах
// (Fermi, Kepler, Maxwell, Pascal и AMD/Intel того же времени).
// Формат картинок везде NHWC: [батч, высота, ширина, каналы].

#define TS 16

// C[M,N] = op(A)[M,K] * op(B)[K,N] + beta * C
// tA = 1: A хранится как [K,M]; tB = 1: B хранится как [N,K].
__kernel void matmul(const int M, const int N, const int K,
                     __global const float* A, __global const float* B,
                     __global float* C, const int tA, const int tB,
                     const float beta)
{
    const int lc = get_local_id(0);
    const int lr = get_local_id(1);
    const int col = get_group_id(0) * TS + lc;
    const int row = get_group_id(1) * TS + lr;

    __local float As[TS][TS];
    __local float Bs[TS][TS];

    float acc = 0.0f;
    const int ntiles = (K + TS - 1) / TS;
    for (int t = 0; t < ntiles; ++t) {
        const int ak = t * TS + lc;
        const int bk = t * TS + lr;
        float a = 0.0f, b = 0.0f;
        if (row < M && ak < K) a = tA ? A[ak * M + row] : A[row * K + ak];
        if (bk < K && col < N) b = tB ? B[col * K + bk] : B[bk * N + col];
        As[lr][lc] = a;
        Bs[lr][lc] = b;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = 0; k < TS; ++k) acc += As[lr][k] * Bs[k][lc];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < M && col < N) {
        const int i = row * N + col;
        C[i] = (beta != 0.0f) ? acc + beta * C[i] : acc;
    }
}

// X[r, c] += b[c]
__kernel void add_bias(__global float* X, __global const float* b,
                       const int N, const int total)
{
    const int i = get_global_id(0);
    if (i < total) X[i] += b[i % N];
}

// Суммы по столбцам, шаг 1: частичные суммы по кускам из R строк.
__kernel void colsum_partial(__global const float* X, __global float* part,
                             const int M, const int N, const int R)
{
    const int c = get_global_id(0);
    const int ch = get_global_id(1);
    if (c >= N) return;
    const int r0 = ch * R;
    const int r1 = min(r0 + R, M);
    float s = 0.0f;
    for (int r = r0; r < r1; ++r) s += X[r * N + c];
    part[ch * N + c] = s;
}

// Суммы по столбцам, шаг 2: out[c] += сумма частичных сумм.
__kernel void colsum_final(__global const float* part, __global float* out,
                           const int N, const int nch)
{
    const int c = get_global_id(0);
    if (c >= N) return;
    float s = 0.0f;
    for (int k = 0; k < nch; ++k) s += part[k * N + c];
    out[c] += s;
}

__kernel void relu(__global const float* x, __global float* y, const int n)
{
    const int i = get_global_id(0);
    if (i < n) y[i] = x[i] > 0.0f ? x[i] : 0.0f;
}

__kernel void relu_bwd(__global const float* dy, __global const float* y,
                       __global float* dx, const int n)
{
    const int i = get_global_id(0);
    if (i < n) dx[i] = y[i] > 0.0f ? dy[i] : 0.0f;
}

// Разворачивает окна свёртки в строки: cols[(n,oh,ow), (kh,kw,c)].
__kernel void im2col(__global const float* x, __global float* cols,
                     const int N, const int H, const int W, const int C,
                     const int K, const int S, const int P,
                     const int OH, const int OW)
{
    const int g = get_global_id(0);
    if (g >= N * OH * OW * K * K * C) return;
    const int c = g % C;  int t = g / C;
    const int kw = t % K; t /= K;
    const int kh = t % K; t /= K;
    const int ow = t % OW; t /= OW;
    const int oh = t % OH;
    const int n = t / OH;
    const int ih = oh * S - P + kh;
    const int iw = ow * S - P + kw;
    float v = 0.0f;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W)
        v = x[((n * H + ih) * W + iw) * C + c];
    cols[g] = v;
}

// Обратная операция: каждый поток собирает градиент одного входного пикселя
// (без атомарных операций, которых нет для float в OpenCL 1.1).
__kernel void col2im(__global const float* cols, __global float* dx,
                     const int N, const int H, const int W, const int C,
                     const int K, const int S, const int P,
                     const int OH, const int OW)
{
    const int g = get_global_id(0);
    if (g >= N * H * W * C) return;
    const int c = g % C;  int t = g / C;
    const int iw = t % W; t /= W;
    const int ih = t % H;
    const int n = t / H;
    const int KKC = K * K * C;
    float s = 0.0f;
    for (int kh = 0; kh < K; ++kh) {
        const int ohs = ih + P - kh;
        if (ohs < 0 || ohs % S != 0) continue;
        const int oh = ohs / S;
        if (oh >= OH) continue;
        for (int kw = 0; kw < K; ++kw) {
            const int ows = iw + P - kw;
            if (ows < 0 || ows % S != 0) continue;
            const int ow = ows / S;
            if (ow >= OW) continue;
            const int row = (n * OH + oh) * OW + ow;
            s += cols[row * KKC + (kh * K + kw) * C + c];
        }
    }
    dx[g] = s;
}

// Max pooling без перекрытия (окно = шаг = P).
__kernel void maxpool(__global const float* x, __global float* y,
                      __global int* idx,
                      const int N, const int H, const int W, const int C,
                      const int P, const int OH, const int OW)
{
    const int g = get_global_id(0);
    if (g >= N * OH * OW * C) return;
    const int c = g % C;  int t = g / C;
    const int ow = t % OW; t /= OW;
    const int oh = t % OH;
    const int n = t / OH;
    int bi = ((n * H + oh * P) * W + ow * P) * C + c;
    float best = x[bi];
    for (int i = 0; i < P; ++i) {
        for (int j = 0; j < P; ++j) {
            const int k = ((n * H + oh * P + i) * W + ow * P + j) * C + c;
            const float v = x[k];
            if (v > best) { best = v; bi = k; }
        }
    }
    y[g] = best;
    idx[g] = bi;
}

__kernel void maxpool_bwd(__global const float* dy, __global const int* idx,
                          __global float* dx, const int total)
{
    const int g = get_global_id(0);
    if (g < total) dx[idx[g]] = dy[g];
}

// Softmax + перекрёстная энтропия: потери, предсказания и градиент за один проход.
__kernel void softmax_xent(__global const float* z, __global const int* lab,
                           __global float* grad, __global float* loss,
                           __global int* pred,
                           const int B, const int C, const float scale)
{
    const int r = get_global_id(0);
    if (r >= B) return;
    __global const float* zr = z + r * C;
    __global float* gr = grad + r * C;
    float m = zr[0];
    int am = 0;
    for (int j = 1; j < C; ++j) if (zr[j] > m) { m = zr[j]; am = j; }
    float s = 0.0f;
    for (int j = 0; j < C; ++j) s += exp(zr[j] - m);
    const int y = lab[r];
    loss[r] = log(s) - (zr[y] - m);
    pred[r] = am;
    const float inv = 1.0f / s;
    for (int j = 0; j < C; ++j)
        gr[j] = (exp(zr[j] - m) * inv - (j == y ? 1.0f : 0.0f)) * scale;
}

__kernel void adam(__global float* p, __global const float* g,
                   __global float* m, __global float* v,
                   const float lr_t, const float b1, const float b2,
                   const float eps, const float wd_lr, const int n)
{
    const int i = get_global_id(0);
    if (i >= n) return;
    const float gi = g[i];
    const float mi = b1 * m[i] + (1.0f - b1) * gi;
    const float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    p[i] = p[i] - wd_lr * p[i] - lr_t * mi / (sqrt(vi) + eps);
}

__kernel void sgd(__global float* p, __global const float* g,
                  __global float* buf, const float lr, const float mu,
                  const float wd, const int n)
{
    const int i = get_global_id(0);
    if (i >= n) return;
    const float b = mu * buf[i] + g[i] + wd * p[i];
    buf[i] = b;
    p[i] -= lr * b;
}
