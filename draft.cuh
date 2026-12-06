namespace spark {
using F8 = __nv_fp8_e4m3;

__device__ float maxwarp(float v) {
  for (int d = 16; d; d /= 2)
    v = fmaxf(v, __shfl_xor_sync(~0u, v, d));
  return v;
}
__global__ void quant(const B *x, F8 *y, float *s, int k) {
  int r = blockIdx.x, j = threadIdx.x;
  float m = 0;
  for (int i = j; i < k; i += 256)
    m = fmaxf(m, fabsf(float(x[r * k + i])));
  __shared__ float a[8];
  m = maxwarp(m);
  if (!(j % 32))
    a[j / 32] = m;
  __syncthreads();
  m = maxwarp(a[j % 8]);
  float d = fmaxf(m / 448.f, 1.e-20f);
  if (!j)
    s[r] = d;
  for (int i = j; i < k; i += 256)
    y[r * k + i] = F8(float(x[r * k + i]) / d);
}
__global__ void arrange8(const unsigned *x, unsigned *y, int k) {
  int i = blockIdx.x * 256 + threadIdx.x, r = i / (k / 4), j = i % (k / 4);
  y[(r / 16) * (4 * k) + (j / 8) * 128 + ((j % 8) / 4) * 64 + (r % 16) * 4 +
    j % 4] = x[i];
}
extern "C" int spark_pack(const B *x, U *w, U *tmp, int rows, int k) {
  quant<<<rows, 256, 0, stream>>>(x, (F8 *)tmp, (float *)(w + rows * k), k);
  arrange8<<<rows * k / 1024, 256, 0, stream>>>((unsigned *)tmp, (unsigned *)w,
                                                k);
  return cudaStreamSynchronize(stream);
}
__global__ void gemm(const unsigned *w, const unsigned *x, const float *s, B *y,
                     int rows, int k, int n) {
  int warp = blockIdx.x * 4 + threadIdx.x / 32, l = threadIdx.x % 32, r = l / 4,
      j = l % 4;
  const float *ws = (const float *)(w + rows * k / 4);
  float c[4] = {};
  w += warp * k * 4 + l;
  int base = blockIdx.y * 8;
  x += ((base + r) % n) * k / 4 + j;
#pragma unroll 4
  for (int i = 0; i < k / 32; i++, w += 128, x += 8) {
#if __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(w[0]), "r"(w[32]), "r"(w[64]), "r"(w[96]), "r"(x[0]),
                   "r"(x[4]));
#endif
  }
  for (int a = 0; a < 2; a++)
    for (int b = 0; b < 2; b++) {
      int row = warp * 16 + r + 8 * a, tok = base + 2 * j + b;
      if (tok < n)
        y[tok * rows + row] = B(c[2 * a + b] * ws[row] * s[tok]);
    }
}
__global__ void splitmm(const unsigned *w, const unsigned *x, const float *s,
                        float *y, int rows, int k, int n) {
  int warp = blockIdx.x * 4 + threadIdx.x / 32, l = threadIdx.x % 32, r = l / 4,
      j = l % 4;
  float c[4] = {};
  int part = blockIdx.y, sz = k / 32 / gridDim.y;
  w += warp * k * 4 + l + part * sz * 128;
  x += (r % n) * k / 4 + j + part * sz * 8;
#pragma unroll 4
  for (int i = 0; i < sz; i++, w += 128, x += 8) {
#if __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(w[0]), "r"(w[32]), "r"(w[64]), "r"(w[96]), "r"(x[0]),
                   "r"(x[4]));
#endif
  }
  for (int a = 0; a < 2; a++)
    for (int b = 0; b < 2; b++) {
      int row = warp * 16 + r + 8 * a, tok = 2 * j + b;
      if (tok < n)
        y[(part * n + tok) * rows + row] = c[2 * a + b];
    }
}

__global__ void merge_mm(const float *z, const float *ws, const float *xs, B *y,
                         int rows, int n, int parts) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= rows * n)
    return;
  float v = 0;
  for (int j = 0; j < parts; j++)
    v += z[j * n * rows + i];
  y[i] = B(v * ws[i % rows] * xs[i / rows]);
}
__global__ void gather(const B *taps, B *x, int offset, int stride) {
  int j = blockIdx.x * 256 + threadIdx.x;
  x[j] = taps[((j / 2048) % 4 * stride + offset + j / 8192) * 2048 + j % 2048];
}
__global__ void norm(const B *x, const B *w, B *y, int k) {
  int r = blockIdx.x, j = threadIdx.x;
  float v = 0;
  for (int i = j; i < k; i += 256) {
    float a = x[r * k + i];
    v += a * a;
  }
  float d = rsqrtf(sum(v) / k + 1e-5f);
  for (int i = j; i < k; i += 256)
    y[r * k + i] = B(float(x[r * k + i]) * d) * w[i];
}
__global__ void add(B *x, const B *y) {
  int i = blockIdx.x * 256 + threadIdx.x;
  x[i] += y[i];
}
__global__ void rot(B *x, const B *w, B *dst, const int *pos, int heads) {
  int h = blockIdx.x, t = blockIdx.y, j = threadIdx.x, p = *pos + t;
  B *z = x + (t * heads + h) * 128;
  float a = z[j], b = z[j + 64], d = rsqrtf(sum(a * a + b * b) / 128 + 1e-5f);
  a = float(B(a * d) * w[j]);
  b = float(B(b * d) * w[j + 64]);
  float sn, cs;
  sincosf(p * powf(10000.f, -j / 64.f), &sn, &cs);
  B *out = dst ? dst + (p * heads + h) * 128 : z;
  out[j] = B(a * cs - b * sn);
  out[j + 64] = B(b * cs + a * sn);
}
__global__ void store(const B *v, B *dst, const int *p) {
  int j = blockIdx.x * 256 + threadIdx.x;
  dst[*p * 512 + j] = v[j];
}
__global__ void att(const B *q, const B *kv, float *parts, const int *pos,
                    bool local, int splits, int cap) {
  int r = blockIdx.x * 4 + threadIdx.x / 32, j = threadIdx.x % 32, t = r / 16,
      h = r % 16;
  float x[4], a[4] = {}, m = -INFINITY, z = 0;
  for (int b = 0; b < 4; b++)
    x[b] = q[r * 128 + j + b * 32];
  int end = *pos + (local ? t + 1 : 7), begin = local ? max(0, end - 256) : 0;
  for (int p = begin + blockIdx.y; p < end; p += splits) {
    auto k = kv + p * 512 + h / 4 * 128 + j;
    float v = 0;
    for (int b = 0; b < 4; b++)
      v += x[b] * float(k[b * 32]);
    v = warp_sum(v) * 0.08838834765f;
    float next = fmaxf(m, v), old = __expf(m - next), f = __expf(v - next);
    m = next;
    z = z * old + f;
    for (int b = 0; b < 4; b++)
      a[b] = a[b] * old + f * float(k[cap * 512 + b * 32]);
  }
  auto o = parts + (r * splits + blockIdx.y) * 130;
  for (int b = 0; b < 4; b++)
    o[j + b * 32] = a[b];
  if (!j) {
    o[128] = m;
    o[129] = z;
  }
}
__global__ void combine(const float *p, B *y, int n) {
  int r = blockIdx.x, j = threadIdx.x;
  p += r * n * 130;
  float m = -INFINITY, z = 0, v = 0;
  for (int i = 0; i < n; i++)
    m = fmaxf(m, p[i * 130 + 128]);
  for (int i = 0; i < n; i++) {
    float f = __expf(p[i * 130 + 128] - m);
    z += f * p[i * 130 + 129];
    v += f * p[i * 130 + j];
  }
  y[r * 128 + j] = B(v / z);
}
__global__ void init_ids(int *id) {
  if (threadIdx.x < 6)
    id[3 + threadIdx.x] = 125033;
}
__global__ void bias(const B *a, const B *b, const B *logits, const int *id,
                     float *s) {
  int r = blockIdx.x * 4 + threadIdx.x / 32, j = threadIdx.x % 32;
  float v = 0;
  a += (*id) * 256;
  auto q = (const F8 *)b + r * 256;
  float scale = ((const float *)((const U *)b + 32000 * 256))[r];
  for (int k = j; k < 256; k += 32)
    v += float(a[k]) * float(q[k]);
  v = warp_sum(v);
  if (!j)
    s[r] = float(B(v * scale) + logits[r]);
}
__global__ void choose(const float *s, const long long *map, int *id) {
  int j = threadIdx.x;
  float best = -INFINITY;
  int idx = 0;
  for (int i = j; i < 32000; i += 256)
    if (s[i] > best) {
      best = s[i];
      idx = i;
    }
  __shared__ float v[256];
  __shared__ int ix[256];
  v[j] = best;
  ix[j] = idx;
  for (int d = 128; d; d /= 2) {
    __syncthreads();
    if (j < d && (v[j + d] > v[j] || (v[j + d] == v[j] && ix[j + d] < ix[j]))) {
      v[j] = v[j + d];
      ix[j] = ix[j + d];
    }
  }
  if (!j)
    *id = ix[0] + map[ix[0]];
}
__global__ void confidence(const B *x, const B *mark, const B *w, const B *b,
                           int *id) {
  int j = threadIdx.x;
  float p = 1, e = 1, best = 0;
  int n = 2;
  for (int r = 0; r < 7; r++) {
    float a = float(mark[id[2 + r] * 256 + j]) * float(w[2048 + j]);
    for (int k = j; k < 2048; k += 256)
      a += float(x[r * 2048 + k]) * float(w[k]);
    p /= 1 + expf(-sum(a) - float(*b));
    e += p;
    // Measured draft plus verification times in milliseconds, RTX PRO 2000.
    float c[] = {5.85f, 6.4f, 7.02f, 7.61f, 8.43f, 9.43f, 10.02f};
    float speed = e / c[r];
    if (speed > best) {
      best = speed;
      n = r + 2;
    }
  }
  if (!j)
    id[10] = n;
}

struct Layer {
  B *in, *post, *qn, *kn, *q, *k, *v, *o, *gate, *up, *down;
};
struct Model {
  B *fc, *hidden, *norm, *head, *m1, *m2, *cw, *cb;
  long long *map;
  Layer layers[4];
};
struct Work {
  B joined[128 * 8192], ctx[128 * 2048], x[7 * 2048], u[8 * 2048], q[7 * 2048],
      k[128 * 512], v[128 * 512], a[7 * 6144], b[7 * 6144], logits[7 * 32000];
  float parts[128 * 32 * 130], scores[32000], sc[128];
  unsigned tmp[128 * 8192 / 4];
};
extern "C" size_t spark_bytes() { return sizeof(Work); }
extern "C" int spark_run(const Model *m, Work *d, const U *vocab, const B *taps,
                         int *id, int offset, int n, int only, B *const *states,
                         int cap) {
  auto mm = [&](B *w, B *x, B *y, int n, int k, int rows) {
    quant<<<n, 256, 0, stream>>>(x, (F8 *)d->tmp, d->sc, k);
    if (rows <= 6144 && n <= 8) {
      int p = rows <= 512 ? 16 : rows <= 2048 ? 4 : 2;
      splitmm<<<dim3(rows / 64, p), 128, 0, stream>>>(
          (unsigned *)w, d->tmp, d->sc, d->parts, rows, k, n);
      merge_mm<<<(rows * n + 255) / 256, 256, 0, stream>>>(
          d->parts, (float *)((U *)w + rows * k), d->sc, y, rows, n, p);
      return;
    }
    gemm<<<dim3(rows / 64, (n + 7) / 8), 128, 0, stream>>>(
        (unsigned *)w, d->tmp, d->sc, y, rows, k, n);
  };
  gather<<<n * 32, 256, 0, stream>>>(taps, d->joined, offset, 1024);
  mm(m->fc, d->joined, d->ctx, n, 8192, 2048);
  norm<<<n, 256, 0, stream>>>(d->ctx, m->hidden, d->ctx, 2048);
  if (!only) {
    init_ids<<<1, 32, 0, stream>>>(id);
    embed(vocab, id + 2, d->x, 7);
  }
  for (int i = 0; i < 4; i++) {
    auto l = m->layers[i];
    B *cache = states[i];
    auto kv = [&](B *x, int rows, int *pos) {
      mm(l.k, x, d->k, rows, 2048, 512);
      mm(l.v, x, d->v, rows, 2048, 512);
      rot<<<dim3(4, rows), 64, 0, stream>>>(d->k, l.kn, cache, pos, 4);
      store<<<rows * 2, 256, 0, stream>>>(d->v, cache + cap * 512, pos);
    };
    kv(d->ctx, n, id);
    if (only)
      continue;
    norm<<<7, 256, 0, stream>>>(d->x, l.in, d->u, 2048);
    mm(l.q, d->u, d->q, 7, 2048, 2048);
    rot<<<dim3(16, 7), 64, 0, stream>>>(d->q, l.qn, nullptr, id + 1, 16);
    kv(d->u, 7, id + 1);
    int splits = i == 3 ? 32 : 8;
    att<<<dim3(28, splits), 128, 0, stream>>>(d->q, cache, d->parts, id + 1,
                                              i < 3, splits, cap);
    combine<<<112, 128, 0, stream>>>(d->parts, d->u, splits);
    mm(l.o, d->u, d->a, 7, 2048, 2048);
    add<<<56, 256, 0, stream>>>(d->x, d->a);
    norm<<<7, 256, 0, stream>>>(d->x, l.post, d->u, 2048);
    mm(l.gate, d->u, d->a, 7, 2048, 6144);
    mm(l.up, d->u, d->b, 7, 2048, 6144);
    silu(d->a, d->b, 7 * 6144);
    mm(l.down, d->a, d->u, 7, 6144, 2048);
    add<<<56, 256, 0, stream>>>(d->x, d->u);
  }
  if (!only) {
    norm<<<7, 256, 0, stream>>>(d->x, m->norm, d->u, 2048);
    mm(m->head, d->u, d->logits, 7, 2048, 32000);
    for (int j = 0; j < 7; j++) {
      bias<<<8000, 128, 0, stream>>>(m->m1, m->m2, d->logits + j * 32000,
                                     id + 2 + j, d->scores);
      choose<<<1, 256, 0, stream>>>(d->scores, m->map, id + 3 + j);
    }
    confidence<<<1, 256, 0, stream>>>(d->u, m->m1, m->cw, m->cb, id);
  }
  return cudaPeekAtLastError();
}
} // namespace spark

extern "C" int pack_bias(const B *x, U *y) {
  using namespace spark;
  quant<<<32000, 256, 0, stream>>>(x, (F8 *)y, (float *)(y + 32000 * 256), 256);
  return cudaStreamSynchronize(stream);
}

extern "C" int spark_supported() {
  cudaFuncAttributes attr{};
  return cudaFuncGetAttributes(&attr, spark::gemm) == cudaSuccess &&
         attr.binaryVersion >= 89 && attr.ptxVersion >= 89;
}
extern "C" int download(void *d, void *s, size_t n) {
  CHECK(cudaMemcpyAsync(d, s, n, cudaMemcpyDeviceToHost, stream));
  return cudaStreamSynchronize(stream);
}
