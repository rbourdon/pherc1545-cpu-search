// Filtered backprojection straight onto chosen points (the layers of a sheet) from raw helical frames. See sheetfbp.py.
// gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC sheetfbp.c -o sheetfbp.so -lfftw3f -lm
#include <fftw3.h>
#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define BL 512
typedef struct {
    double row, rpc, axis, cpr, rs, ang, apr;
} Pose;
typedef struct {
    int nr, nc, H, W, L, nset, nh;
    fftwf_plan f2, b2, f1, b1;
    float *kern, *ramp;
} Ctx; // H x W: the 2D filter's size, L: the ramp's length

// sets: per recipe delta_beta-term coefficient (a: 1/(1+a f^2), f in cycles per pixel), unsharp coeff, sigma
Ctx *ctx_new(int rows, int cols, int H, int W, int L, int nset, const double *sets, int nh) {
    Ctx *c = calloc(1, sizeof *c);
    c->nh = nh;
    c->nr = rows;
    c->nc = cols;
    c->H = H;
    c->W = W;
    c->L = L;
    c->nset = nset;
    int hw = W / 2 + 1, hl = L / 2 + 1;
    float *r = fftwf_malloc(4UL * H * W);
    fftwf_complex *q = fftwf_malloc(8UL * H * hw);
    c->f2 = fftwf_plan_dft_r2c_2d(H, W, r, q, FFTW_MEASURE);
    c->b2 = fftwf_plan_dft_c2r_2d(H, W, q, r, FFTW_MEASURE);
    fftwf_free(r);
    fftwf_free(q);
    r = fftwf_malloc(4UL * L);
    q = fftwf_malloc(8UL * hl);
    c->f1 = fftwf_plan_dft_r2c_1d(L, r, q, FFTW_MEASURE);
    c->b1 = fftwf_plan_dft_c2r_1d(L, q, r, FFTW_MEASURE);
    c->kern = malloc(4UL * nset * H * hw);
    for (int s = 0; s < nset; s++)
        for (int i = 0; i < H; i++)
            for (int j = 0; j < hw; j++) {
                double fy = (i <= H / 2 ? i : i - H) / (double)H, fx = j / (double)W, f = fx * fx + fy * fy, a = sets[3 * s],
                       k = sets[3 * s + 1], g = sets[3 * s + 2];
                c->kern[((size_t)s * H + i) * hw + j] =
                    (float)((1 + k - k * exp(-2 * M_PI * M_PI * g * g * f)) / (1 + a * f) / ((double)H * W));
            }
    // band-limited ramp (Ram-Lak) times the cubic B-spline prefilter along the columns
    memset(r, 0, 4UL * L);
    r[0] = .25f;
    for (int n = 1; n < L / 2; n += 2) r[n] = r[L - n] = (float)(-1. / (M_PI * M_PI * n * (double)n));
    fftwf_execute_dft_r2c(c->f1, r, q);
    c->ramp = malloc(4UL * hl);
    for (int j = 0; j < hl; j++) c->ramp[j] = (float)(q[j][0] / L / (2. / 3 + cos(2 * M_PI * j / L) / 3));
    fftwf_free(r);
    fftwf_free(q);
    return c;
}

// raw: n frames, frame i holds rows r0[i] .. r0[i]+nr[i] (packed at off[i]); out: [threads][nset * nh groups of views][N]
void run(Ctx *c, int n, const uint16_t *raw, const int64_t *off, const int *r0, const int *nr, const Pose *ps, const int *half,
         const float *ff /*[n] flat fraction*/, const float *gain, const float *dark, const float *flat0, const float *flat1,
         const float *colw, const double *map /*c0 cs v0 vs then 10 eu, 10 ev by (i,j) i+j<=3*/, long N, const float *px,
         const float *py, const float *ph, float vlo, float vhi, float vramp, float scale, float *out) {
    const int H = c->H, W = c->W, L = c->L, hw = W / 2 + 1, hl = L / 2 + 1, C = c->nc, S = c->nset, pad = (W - C) / 2;
    // a circle and a height range round every block of points, to pass over blocks a view does not see
    const long nb = (N + BL - 1) / BL;
    float *bb = malloc(20UL * nb), umax = -1e9f;
    for (int x = 0; x < C; x++)
        if (colw[x] > 0) umax = x > umax ? x : umax;
    float umin = 0;
    while (umin < C - 1 && colw[(int)umin] <= 0) umin++;
    for (long k = 0; k < nb; k++) {
        long b = k * BL, e = b + BL < N ? b + BL : N;
        float x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9, h0 = 1e9, h1 = -1e9;
        for (long j = b; j < e; j++) {
            x0 = fminf(x0, px[j]);
            x1 = fmaxf(x1, px[j]);
            y0 = fminf(y0, py[j]);
            y1 = fmaxf(y1, py[j]);
            h0 = fminf(h0, ph[j]);
            h1 = fmaxf(h1, ph[j]);
        }
        bb[5 * k] = (x0 + x1) / 2;
        bb[5 * k + 1] = (y0 + y1) / 2;
        bb[5 * k + 2] = hypotf(x1 - x0, y1 - y0) / 2 + 4;
        bb[5 * k + 3] = h0 - 4;
        bb[5 * k + 4] = h1 + 4;
    }
#pragma omp parallel
    {
        float *im = fftwf_malloc(4UL * H * W), *wk = fftwf_malloc(4UL * H * W), *ln = fftwf_malloc(4UL * L),
              *fl = malloc(4UL * S * H * (C + 8));
        fftwf_complex *q = fftwf_malloc(8UL * H * hw), *q2 = fftwf_malloc(8UL * H * hw), *ql = fftwf_malloc(8UL * hl);
        float *acc = out + (size_t)omp_get_thread_num() * S * c->nh * N;
        float cc[BL], vv[BL], ww[BL];
        int id[BL + 1];
        float xs[BL + 32], ys[BL + 32], ws[BL + 32], val[BL + 32], wy[4][BL + 32];
        int at[BL + 32];
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < n; i++) {
            const int R = nr[i], a = r0[i];
            const uint16_t *src = raw + off[i];
            const Pose p = ps[i];
            int top = (H - R) / 2;
            for (int r = 0; r < R; r++) { // transmission, edges repeated
                const float *d = dark + (size_t)(a + r) * C, *f0 = flat0 + (size_t)(a + r) * C, *f1 = flat1 + (size_t)(a + r) * C;
                const uint16_t *s = src + (size_t)r * C;
                float *o = im + (size_t)(top + r) * W + pad, g = gain[i], e = ff[i];
                for (int x = 0; x < C; x++) o[x] = (s[x] - d[x]) * g / ((f0[x] * (1 - e) + f1[x] * e) - d[x]);
                for (int x = 0; x < pad; x++) {
                    float t = (x + 1.f) / (2 * pad + 1), l = o[0], rr = o[C - 1];
                    o[-1 - x] = l * (1 - t) + rr * t;
                    if (C + x < W - pad) o[C + x] = rr * (1 - t) + l * t;
                }
            }
            for (int r = 0; r < top; r++) memcpy(im + (size_t)r * W, im + (size_t)top * W, 4UL * W);
            for (int r = top + R; r < H; r++) memcpy(im + (size_t)r * W, im + (size_t)(top + R - 1) * W, 4UL * W);
            fftwf_execute_dft_r2c(c->f2, im, q);
            for (int s = 0; s < S; s++) {
                const float *k = c->kern + (size_t)s * H * hw;
                float *F = fl + (size_t)s * H * (C + 8);
                for (size_t t = 0; t < (size_t)H * hw; t++) {
                    q2[t][0] = q[t][0] * k[t];
                    q2[t][1] = q[t][1] * k[t];
                }
                fftwf_execute_dft_c2r(c->b2, q2, wk);
                for (int r = 0; r < R; r++) {
                    const float *w = wk + (size_t)(top + r) * W + pad;
                    for (int x = 0; x < C; x++) {
                        float v = w[x] < 1e-4f ? 1e-4f : w[x];
                        ln[x] = -logf(v) * colw[x];
                    }
                    memset(ln + C, 0, 4UL * (L - C));
                    fftwf_execute_dft_r2c(c->f1, ln, ql);
                    for (int x = 0; x < hl; x++) {
                        ql[x][0] *= c->ramp[x];
                        ql[x][1] *= c->ramp[x];
                    }
                    fftwf_execute_dft_c2r(c->b1, ql, ln);
                    memcpy(F + (size_t)r * (C + 8), ln, 4UL * C);
                    memset(F + (size_t)r * (C + 8) + C, 0, 32);
                }
                // B-spline prefilter along the rows
                const float z = -0.26794919f;
                const int T = C + 8;
                {
                    float *f0 = F;
                    for (int x = 0; x < T; x++) wk[x] = f0[x];
                    float zk = z;
                    for (int r = 1; r < R && r < 12; r++, zk *= z)
                        for (int x = 0; x < T; x++) wk[x] += zk * F[(size_t)r * T + x];
                    memcpy(f0, wk, 4UL * T);
                }
                for (int r = 1; r < R; r++) {
                    float *b = F + (size_t)r * T, *u = b - T;
                    for (int x = 0; x < T; x++) b[x] += z * u[x];
                }
                {
                    float *b = F + (size_t)(R - 1) * T, *u = b - T;
                    for (int x = 0; x < T; x++) b[x] = (z / (z * z - 1)) * (b[x] + z * u[x]);
                }
                for (int r = R - 2; r >= 0; r--) {
                    float *b = F + (size_t)r * T, *u = b + T;
                    for (int x = 0; x < T; x++) b[x] = z * (u[x] - b[x]);
                }
                for (size_t t = 0; t < (size_t)R * T; t++) F[t] *= 6;
            }
            const float th = p.ang * M_PI / 180, cs = cosf(th), sn = sinf(th), da = p.apr * M_PI / 180, mid = (c->nr - 1) / 2.f,
                        rowk = p.row, rpc = p.rpc, ax = p.axis, cpr = p.cpr, rs = 1 / (1 + p.rs);
            const float c0 = map[0], ics = 1 / map[1], v0 = map[2], ivs = 1 / map[3];
            float eu[10], ev[10];
            for (int t = 0; t < 10; t++) {
                eu[t] = map[4 + t];
                ev[t] = map[14 + t];
            }
            const float iv = 1 / vramp;
            const int T = C + 8;
            for (long b = 0; b < N; b += BL) {
                const float *B = bb + b / BL * 5, uc = ax + B[0] * cs + B[1] * sn;
                if (uc + B[2] < umin || uc - B[2] > umax || B[4] + rowk < vlo || B[3] + rowk > vhi) continue;
                const int m = N - b < BL ? N - b : BL;
                const float *X = px + b, *Yy = py + b, *Hh = ph + b;
                int any = 0;
#pragma omp simd reduction(+ : any)
                for (int j = 0; j < m; j++) {
                    float yy = Hh[j] + rowk, dth = da * (yy - mid), u = X[j] * cs + Yy[j] * sn;
                    u += dth * (Yy[j] * cs - X[j] * sn);
                    float Y = yy + rpc * u, Xc = ax + u + cpr * (Y - mid), g = (Xc - c0) * ics, h = (Y - v0) * ivs;
                    float E = eu[0] + g * (eu[1] + g * (eu[2] + g * eu[3]) + h * (eu[4] + g * eu[5] + h * eu[6])) +
                              h * (eu[7] + h * (eu[8] + h * eu[9])),
                          G = ev[0] + g * (ev[1] + g * (ev[2] + g * ev[3]) + h * (ev[4] + g * ev[5] + h * ev[6])) +
                              h * (ev[7] + h * (ev[8] + h * ev[9]));
                    cc[j] = Xc - E;
                    vv[j] = (Y - G) * rs;
                    float w1 = (vv[j] - vlo) * iv, w2 = (vhi - vv[j]) * iv;
                    w1 = w1 < 0 ? 0 : w1 > 1 ? 1 : w1;
                    w2 = w2 < 0 ? 0 : w2 > 1 ? 1 : w2;
                    ww[j] = w1 * w2 * scale;
                    any += ww[j] > 0;
                }
                if (!any) continue;
#ifdef __AVX512F__
                // the points this view really sees, packed; then 4 x 4 spline samples, four points at a time
                int nv = 0;
                const __m512 va = _mm512_set1_ps(a), one = _mm512_set1_ps(1), xc = _mm512_set1_ps(C - 3),
                             yc = _mm512_set1_ps(R - 3);
                __mmask16 mk[BL / 16 + 1];
                for (int j = 0; j < m; j += 16) {
                    __mmask16 k = m - j >= 16 ? 0xFFFF : (__mmask16)((1u << (m - j)) - 1);
                    __m512 x = _mm512_maskz_loadu_ps(k, cc + j), y = _mm512_sub_ps(_mm512_maskz_loadu_ps(k, vv + j), va),
                           w = _mm512_maskz_loadu_ps(k, ww + j);
                    k = _mm512_mask_cmp_ps_mask(k, w, _mm512_setzero_ps(), _CMP_GT_OQ);
                    k = _mm512_mask_cmp_ps_mask(k, x, one, _CMP_GE_OQ);
                    k = _mm512_mask_cmp_ps_mask(k, x, xc, _CMP_LT_OQ);
                    k = _mm512_mask_cmp_ps_mask(k, y, one, _CMP_GE_OQ);
                    k = _mm512_mask_cmp_ps_mask(k, y, yc, _CMP_LT_OQ);
                    mk[j / 16] = k;
                    _mm512_storeu_ps(xs + nv, _mm512_maskz_compress_ps(k, x));
                    _mm512_storeu_ps(ys + nv, _mm512_maskz_compress_ps(k, y));
                    _mm512_storeu_ps(ws + nv, _mm512_maskz_compress_ps(k, w));
                    nv += __builtin_popcount(k);
                }
                if (!nv) continue;
                for (int j = nv; j < nv + 4; j++) xs[j] = ys[j] = 1, ws[j] = 0;
#pragma omp simd
                for (int j = 0; j < nv + 4; j++) {
                    int ix = (int)xs[j], iy = (int)ys[j];
                    float t = ys[j] - iy, u = 1 - t;
                    at[j] = (iy - 1) * T + ix - 1;
                    xs[j] -= ix;
                    wy[0][j] = u * u * u * (1.f / 6);
                    wy[3][j] = t * t * t * (1.f / 6);
                    wy[1][j] = (4 - 6 * t * t + 3 * t * t * t) * (1.f / 6);
                    wy[2][j] = (4 - 6 * u * u + 3 * u * u * u) * (1.f / 6);
                }
                const __m512i rep = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3),
                              pick = _mm512_setr_epi32(0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
                const __m512 A3 = _mm512_broadcast_f32x4(_mm_setr_ps(-1.f / 6, .5f, -.5f, 1.f / 6)),
                             A2 = _mm512_broadcast_f32x4(_mm_setr_ps(.5f, -1.f, .5f, 0)),
                             A1 = _mm512_broadcast_f32x4(_mm_setr_ps(-.5f, 0, .5f, 0)),
                             A0 = _mm512_broadcast_f32x4(_mm_setr_ps(1.f / 6, 4.f / 6, 1.f / 6, 0));
#define LANES(q) _mm512_permutexvar_ps(rep, _mm512_castps128_ps512(_mm_loadu_ps(q)))
#define ROW(o)                                                                                                                   \
    _mm512_insertf32x4(_mm512_insertf32x4(_mm512_castps256_ps512(_mm256_insertf128_ps(                                           \
                                              _mm256_castps128_ps256(_mm_loadu_ps(f0 + (o))), _mm_loadu_ps(f1 + (o)), 1)),       \
                                          _mm_loadu_ps(f2 + (o)), 2),                                                            \
                       _mm_loadu_ps(f3 + (o)), 3)
                for (int s = 0; s < S; s++) {
                    const float *base = fl + (size_t)s * H * T;
                    float *dst = acc + ((size_t)s * c->nh + half[i]) * N + b;
                    for (int j = 0; j < nv; j += 4) {
                        const float *f0 = base + at[j], *f1 = base + at[j + 1], *f2 = base + at[j + 2], *f3 = base + at[j + 3];
                        const __m512 t = LANES(xs + j),
                                     wx = _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_fmadd_ps(A3, t, A2), t, A1), t, A0);
                        __m512 v = _mm512_mul_ps(ROW(0), LANES(wy[0] + j));
                        v = _mm512_fmadd_ps(ROW(T), LANES(wy[1] + j), v);
                        v = _mm512_fmadd_ps(ROW(2 * T), LANES(wy[2] + j), v);
                        v = _mm512_fmadd_ps(ROW(3 * T), LANES(wy[3] + j), v);
                        v = _mm512_mul_ps(v, wx);
                        v = _mm512_add_ps(v, _mm512_permute_ps(v, 0xB1));
                        v = _mm512_add_ps(v, _mm512_permute_ps(v, 0x4E));
                        _mm_storeu_ps(val + j,
                                      _mm_mul_ps(_mm512_castps512_ps128(_mm512_permutexvar_ps(pick, v)), _mm_loadu_ps(ws + j)));
                    }
                    int p_ = 0;
                    for (int j = 0; j < m; j += 16) {
                        __mmask16 k = mk[j / 16];
                        if (!k) continue;
                        _mm512_mask_storeu_ps(
                            dst + j, k,
                            _mm512_add_ps(_mm512_maskz_loadu_ps(k, dst + j), _mm512_maskz_expandloadu_ps(k, val + p_)));
                        p_ += __builtin_popcount(k);
                    }
                }
#else
                // the points this view really sees, then one 4 x 4 spline sample each (both directions' weights in one Horner
                // step)
                int nv = 0;
                for (int j = 0; j < m; j++) {
                    id[nv] = j;
                    nv += (ww[j] > 0) & (cc[j] >= 1) & (cc[j] < C - 3) & (vv[j] - a >= 1) & (vv[j] - a < R - 3);
                }
                const __m256 A3 = _mm256_setr_ps(-1.f / 6, .5f, -.5f, 1.f / 6, -1.f / 6, .5f, -.5f, 1.f / 6),
                             A2 = _mm256_setr_ps(.5f, -1.f, .5f, 0, .5f, -1.f, .5f, 0),
                             A1 = _mm256_setr_ps(-.5f, 0, .5f, 0, -.5f, 0, .5f, 0),
                             A0 = _mm256_setr_ps(1.f / 6, 4.f / 6, 1.f / 6, 0, 1.f / 6, 4.f / 6, 1.f / 6, 0);
                for (int s = 0; s < S; s++) {
                    const float *base = fl + (size_t)s * H * T;
                    float *dst = acc + ((size_t)s * c->nh + half[i]) * N + b;
                    for (int q_ = 0; q_ < nv; q_++) {
                        const int j = id[q_];
                        const float x = cc[j], y = vv[j] - a;
                        const int ix = (int)x, iy = (int)y;
                        const __m256 t =
                            _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(x - ix)), _mm_set1_ps(y - iy), 1);
                        const __m256 w = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(A3, t, A2), t, A1), t, A0);
                        const __m128 wx = _mm256_castps256_ps128(w), wy = _mm256_extractf128_ps(w, 1);
                        const float *f = base + (size_t)(iy - 1) * T + ix - 1;
                        __m128 v = _mm_mul_ps(_mm_loadu_ps(f), _mm_shuffle_ps(wy, wy, 0x00));
                        v = _mm_fmadd_ps(_mm_loadu_ps(f + T), _mm_shuffle_ps(wy, wy, 0x55), v);
                        v = _mm_fmadd_ps(_mm_loadu_ps(f + 2 * T), _mm_shuffle_ps(wy, wy, 0xAA), v);
                        v = _mm_fmadd_ps(_mm_loadu_ps(f + 3 * T), _mm_shuffle_ps(wy, wy, 0xFF), v);
                        v = _mm_mul_ps(v, wx);
                        v = _mm_add_ps(v, _mm_movehl_ps(v, v));
                        v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
                        dst[j] += _mm_cvtss_f32(v) * ww[j];
                    }
                }
#endif
            }
        }
        fftwf_free(im);
        fftwf_free(wk);
        fftwf_free(ln);
        free(fl);
        fftwf_free(q);
        fftwf_free(q2);
        fftwf_free(ql);
    }
    free(bb);
}

// What the ramp filter leaves beyond the detector's edges. A filtered row doesn't end where its columns end: without these tails
// the picture has a sharp step on every circle an edge of the detector draws round the axis (1545: 215, 1546 and 1983 voxels).
// The tails are smooth, so every few views are enough (see `run` in sheetfbp.py), binned columns too. out: [threads][N]; every
// set and half gets the same tails.
void tails(Ctx *c, int n, const uint16_t *raw, const int64_t *off, const int *r0, const int *nr, const Pose *ps, const float *ff,
           const float *dark, const float *flat0, const float *flat1, const float *colw, const double *map, long N,
           const float *px, const float *py, const float *ph, float rmax, float vlo, float vhi, float vramp, float scale,
           float *out) {
    const int C = c->nc, Q = 4, M = C / Q;
    const float D = 4; // Q columns to a bin, a node every D columns
    const float right = C - 3, left = 1;
    float axis = 0;
    for (int i = 0; i < n; i++) axis += (float)ps[i].axis / n;
    const int K = (int)((rmax + 60 + fabsf(axis - C / 2.f)) / D) + 4; // nodes on each side
    float *ker = malloc(4UL * 2 * K * M);
    for (int k = 0; k < K; k++)
        for (int m = 0; m < M; m++) {
            double a = 0, b = 0;
            for (int q = 0; q < Q; q++) {
                double u = m * Q + q, d = right + k * D - u, e = u - (left - k * D);
                d = d < 1 ? 1 : d;
                e = e < 1 ? 1 : e;
                a -= 1 / (2 * M_PI * M_PI * d * d);
                b -= 1 / (2 * M_PI * M_PI * e * e);
            }
            ker[(size_t)k * M + m] = (float)a;
            ker[(size_t)(K + k) * M + m] = (float)b;
        }
#pragma omp parallel
    {
        float *bin = malloc(4UL * M * c->H), *t = malloc(4UL * 2 * K * c->H), *acc = out + (size_t)omp_get_thread_num() * N;
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < n; i++) {
            const int R = nr[i], a = r0[i];
            const uint16_t *src = raw + off[i];
            const Pose p = ps[i];
            for (int r = 0; r < R; r++) {
                const float *d = dark + (size_t)(a + r) * C, *f0 = flat0 + (size_t)(a + r) * C, *f1 = flat1 + (size_t)(a + r) * C;
                const uint16_t *s = src + (size_t)r * C;
                const float e = ff[i];
                for (int m = 0; m < M; m++) {
                    float v = 0, w = 0;
                    for (int x = m * Q; x < m * Q + Q; x++) {
                        v += (s[x] - d[x]) / ((f0[x] * (1 - e) + f1[x] * e) - d[x]);
                        w += colw[x];
                    }
                    v /= Q;
                    bin[r * M + m] = -logf(v < 1e-4f ? 1e-4f : v) * w / Q;
                }
                for (int k = 0; k < 2 * K; k++) {
                    const float *g = ker + (size_t)k * M, *b = bin + r * M;
                    float v = 0;
                    for (int m = 0; m < M; m++) v += g[m] * b[m];
                    t[(size_t)r * 2 * K + k] = v;
                }
            }
            const float th = p.ang * M_PI / 180, cs = cosf(th), sn = sinf(th), da = p.apr * M_PI / 180, mid = (c->nr - 1) / 2.f,
                        rowk = p.row, rpc = p.rpc, ax = p.axis, cpr = p.cpr, rs = 1 / (1 + p.rs);
            const float c0 = map[0], ics = 1 / map[1], v0 = map[2], ivs = 1 / map[3];
            float eu[10], ev[10];
            for (int j = 0; j < 10; j++) {
                eu[j] = map[4 + j];
                ev[j] = map[14 + j];
            }
            const float iv = 1 / vramp, iD = 1 / D, top = R - 1.001f, end = K - 1.001f;
            const int T = 2 * K;
#pragma omp simd
            for (long j = 0; j < N; j++) {
                float yy = ph[j] + rowk, dth = da * (yy - mid), u = px[j] * cs + py[j] * sn;
                u += dth * (py[j] * cs - px[j] * sn);
                float Y = yy + rpc * u, X = ax + u + cpr * (Y - mid),
                      Xk = X < 0   ? 0
                           : X > C ? C
                                   : X,
                      g = (Xk - c0) * ics, h = (Y - v0) * ivs; // the lens map isn't known beyond the edge: take the edge's
                float E = eu[0] + g * (eu[1] + g * (eu[2] + g * eu[3]) + h * (eu[4] + g * eu[5] + h * eu[6])) +
                          h * (eu[7] + h * (eu[8] + h * eu[9])),
                      G = ev[0] + g * (ev[1] + g * (ev[2] + g * ev[3]) + h * (ev[4] + g * ev[5] + h * ev[6])) +
                          h * (ev[7] + h * (ev[8] + h * ev[9]));
                float x = X - E, v = (Y - G) * rs, w1 = (v - vlo) * iv, w2 = (vhi - v) * iv;
                w1 = w1 < 0 ? 0 : w1 > 1 ? 1 : w1;
                w2 = w2 < 0 ? 0 : w2 > 1 ? 1 : w2;
                int beyond = x >= right, before = x < left;
                float w = beyond | before ? w1 * w2 * scale : 0, q = beyond ? (x - right) * iD : (left - x) * iD, r = v - a;
                q = q < 0 ? 0 : q > end ? end : q;
                r = r < 0 ? 0 : r > top ? top : r;
                int iq = (int)q, ir = (int)r;
                float fq = q - iq, fr = r - ir;
                long at = (long)ir * T + (beyond ? 0 : K) + iq;
                acc[j] += w * ((t[at] * (1 - fq) + t[at + 1] * fq) * (1 - fr) + (t[at + T] * (1 - fq) + t[at + T + 1] * fq) * fr);
            }
        }
        free(bin);
        free(t);
    }
    free(ker);
}
