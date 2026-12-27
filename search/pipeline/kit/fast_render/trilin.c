/* Trilinear sampling of a sheet and its neighbours from 128^3 chunks. Used by fast_render.py. */
#include <math.h>
#include <stdint.h>
#include <omp.h>
#define C 128
/* mark every chunk that any layer of any valid pixel touches (corners included) */
void mark(const float *P, const float *N, const uint8_t *m, long npx, int half, uint8_t *tab, long cz, long cy, long cx, int nt) {
#pragma omp parallel for num_threads(nt) schedule(static)
  for (long i = 0; i < npx; i++) if (m[i]) for (int o = -half; o <= half; o++) {
    long x = (long)floorf(P[3*i] + o*N[3*i]), y = (long)floorf(P[3*i+1] + o*N[3*i+1]), z = (long)floorf(P[3*i+2] + o*N[3*i+2]);
    if (x < 0 || y < 0 || z < 0) continue;
    for (int c = 0; c < 8; c++) { long a = (z + (c>>2)) / C, b = (y + ((c>>1)&1)) / C, d = (x + (c&1)) / C;
      if (a < cz && b < cy && d < cx && !tab[(a*cy + b)*cx + d]) tab[(a*cy + b)*cx + d] = 1; } }
}
static inline float vox(const int32_t *idx, const uint8_t *data, long cz, long cy, long cx, long z, long y, long x) {
  long a = z / C, b = y / C, d = x / C; if (a >= cz || b >= cy || d >= cx) return 0; int32_t k = idx[(a*cy + b)*cx + d];
  return k < 0 ? 0 : data[(((long)k*C + z%C)*C + y%C)*C + x%C];
}
/* out[layer][pixel], layer 0 at -half along the normal; rounded half up like scipy.ndimage.map_coordinates */
void sample(const float *P, const float *N, const uint8_t *m, long H, long W, int half, const int32_t *idx, const uint8_t *data, long cz, long cy, long cx, uint8_t *out, int nt) {
  long npx = H * W;
#pragma omp parallel for num_threads(nt) schedule(dynamic, 8)
  for (long r = 0; r < H; r++) for (int o = -half; o <= half; o++) { uint8_t *q = out + (long)(o + half)*npx + r*W;
    for (long c = 0; c < W; c++) { long i = r*W + c; if (!m[i]) continue;
      float x = P[3*i] + o*N[3*i], y = P[3*i+1] + o*N[3*i+1], z = P[3*i+2] + o*N[3*i+2]; if (!(x >= 0 && y >= 0 && z >= 0)) continue;
      long X = (long)x, Y = (long)y, Z = (long)z; float fx = x - X, fy = y - Y, fz = z - Z, v[8];
      if (X%C < C-1 && Y%C < C-1 && Z%C < C-1) {
        if (Z/C >= cz || Y/C >= cy || X/C >= cx) continue; int32_t k = idx[((Z/C)*cy + Y/C)*cx + X/C]; if (k < 0) continue;
        const uint8_t *d = data + (((long)k*C + Z%C)*C + Y%C)*C + X%C;
        v[0]=d[0]; v[1]=d[1]; v[2]=d[C]; v[3]=d[C+1]; v[4]=d[C*C]; v[5]=d[C*C+1]; v[6]=d[C*C+C]; v[7]=d[C*C+C+1];
      } else for (int j = 0; j < 8; j++) v[j] = vox(idx, data, cz, cy, cx, Z + (j>>2), Y + ((j>>1)&1), X + (j&1));
      float a = v[0] + fx*(v[1]-v[0]), b = v[2] + fx*(v[3]-v[2]), e = v[4] + fx*(v[5]-v[4]), f = v[6] + fx*(v[7]-v[6]);
      a += fy*(b - a); e += fy*(f - e); q[c] = (uint8_t)(a + fz*(e - a) + .5f); } }
}
