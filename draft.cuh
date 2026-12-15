namespace spark {
using F8 = __nv_fp8_e4m3;

__device__ float maxwarp(float v) {
  for (int d = 16; d; d /= 2)
    v = fmaxf(v, __shfl_xor_sync(~0u, v, d));
  return v;
}
template <bool Markov = false>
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
  for (int i = j; i < k; i += 256) {
    // Store each lane's eight Markov weights together in dot-product order.
    int col = Markov ? (i % 32) * 8 + i / 32 : i;
    y[r * k + col] = F8(float(x[r * k + i]) / d);
  }
}
__global__ void arrange8(const unsigned *x, unsigned *y, int k) {
  int i = blockIdx.x * 256 + threadIdx.x, r = i / (k / 4), j = i % (k / 4);
  y[(r / 16) * (4 * k) + (j / 8) * 128 + ((j % 8) / 4) * 64 + (r % 16) * 4 +
    j % 4] = x[i];
}
// NVFP4 uses one E4M3 scale per 16 values. Only weights need the MMA layout.
template <bool W>
__global__ void pack4(const B *x, unsigned *y, int rows, int k) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * k / 16)
    return;
  int row = i / (k / 16), j = i % (k / 16), u = j % 4;
  float vmax = 0, v[16];
  uint4 block[2] = {((const uint4 *)x)[2 * i], ((const uint4 *)x)[2 * i + 1]};
#pragma unroll
  for (int z = 0; z < 16; z++) {
    v[z] = float(((const B *)block)[z]);
    vmax = fmaxf(vmax, fabsf(v[z]));
  }
  // Power-of-two gains keep the block scales in E4M3 range.
  float gain = W ? 512.f : 8.f;
  F8 s = F8(fmaxf(vmax * (gain / 6.f), .001953125f));
  float inv = gain / float(s);
  // Store four scales per 64 values after the packed nibbles.
  int p = (row / 16) * (k / 64) + j / 4;
  ((U *)(y + rows * k / 8))[W ? p * 64 + (row % 16) * 4 + u : i] = s.__x;
  for (int h = 0; h < 2; h++) {
    unsigned z = 0;
    for (int t = 0; t < 4; t++) {
      int b = h * 8 + t * 2;
      z |=
          unsigned(__nv_fp4x2_e2m1(make_float2(v[b] * inv, v[b + 1] * inv)).__x)
          << (8 * t);
    }
    int a = u * 2 + h;
    y[W ? p * 128 + (a / 4) * 64 + ((row % 16) / 8) * 32 + (row % 8) * 4 + a % 4
        : i * 2 + h] = z;
  }
#endif
}

// Nanbeige's verifier stores four adjacent scales in 20 bits. Unpack
// directly into the four bytes expected by the NVFP4 MMA instruction.
__device__ __forceinline__ unsigned tile_scales(const unsigned *s, int tiles, int p, int row) {
  const unsigned *a = s + 11 * p;
  unsigned base = a[10];
  if (base >= 128) return s[11 * tiles + 16 * (base - 128) + row];
  int bit = row * 20, i = bit / 32;
  unsigned v = __funnelshift_r(a[i], a[i + 1], bit % 32);
  return base * 0x01010101u + ((v & 31u) | ((v << 3) & 0x1f00u) |
                               ((v << 6) & 0x1f0000u) | ((v << 9) & 0x1f000000u));
}

template <bool compact = false, typename T>
__device__ __forceinline__ void mul4_tile(int warp, const unsigned *w, const unsigned *x,
                                            T *y, int rows, int k, int n) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4, part = threadIdx.x / 32;
  int tok = (blockIdx.y * 8 + g) % n;
  float c[4] = {};
  for (int i = part; i < k / 64; i += blockDim.x / 32) {
    int p = warp * (k / 64) + i;
    auto a = w + p * 128 + lane, b = x + tok * k / 8 + i * 8 + t;
    int row = g + 8 * (t % 2);
    const unsigned *scales = w + rows * k / 8;
    unsigned sa = compact ? tile_scales(scales, rows * k / 1024, p, row) : scales[p * 16 + row];
    unsigned sb = x[n * k / 8 + tok * k / 64 + i];
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_"
        "vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[32]), "r"(a[64]), "r"(a[96]), "r"(b[0]), "r"(b[4]),
          "r"(sa), "r"(sb));
  }
  __shared__ float z[8][4][32];
  for (int i = 0; i < 4; i++)
    z[part][i][lane] = c[i];
  __syncthreads();
  if (!part)
    for (int i = 0; i < 4; i++) {
      float v = z[0][i][lane];
      for (int h = 1; h < blockDim.x / 32; h++)
        v += z[h][i][lane];
      int r = blockIdx.y * 8 + 2 * t + i % 2;
      if (r < n)
        y[r * rows + warp * 16 + g + i / 2 * 8] = T(v / 4096.f);
    }
#endif
}

template <bool compact = false, typename T>
__global__ void mul4(const unsigned *w, const unsigned *x, T *y, int rows,
                     int k, int n) {
  mul4_tile<compact>(blockIdx.x, w, x, y, rows, k, n);
}

// Projections sharing the same input can use one pack and one grid.
template <int Rows>
__global__ void paired4(const unsigned *x, int n, const B *w0, const B *w1,
                        B *y0, B *y1, const B *q = nullptr, B *out = nullptr) {
  int tile = blockIdx.x;
  if (q && tile >= Rows / 8) {
    mul4_tile<false>(tile - Rows / 8, (const unsigned *)q, x, out, 2048, 2048, n);
    return;
  }
  bool second = tile >= Rows / 16;
  mul4_tile<false>(tile % (Rows / 16), (const unsigned *)(second ? w1 : w0),
                   x, second ? y1 : y0, Rows, 2048, n);
}

extern "C" int spark_pack(const B *x, U *w, U *tmp, int rows, int k) {
  if (nvfp4) {
    pack4<true><<<rows * k / 4096, 256, 0, stream>>>(x, (unsigned *)w, rows, k);
    return cudaStreamSynchronize(stream);
  }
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
__global__ void rot(B *x, const B *w, B *dst, const int *pos, int heads, int cap) {
  int h = blockIdx.x, t = blockIdx.y, j = threadIdx.x, p = *pos + t;
  B *z = x + (t * heads + h) * 128;
  float a = z[j], b = z[j + 64], d = rsqrtf(sum(a * a + b * b) / 128 + 1e-5f);
  a = float(B(a * d) * w[j]);
  b = float(B(b * d) * w[j + 64]);
  float sn, cs;
  sincosf(p * powf(10000.f, -j / 64.f), &sn, &cs);
  B *out = dst ? dst + ((p % cap) * heads + h) * 128 : z;
  out[j] = B(a * cs - b * sn);
  out[j + 64] = B(b * cs + a * sn);
}
__global__ void store(const B *v, B *dst, const int *p, int cap) {
  int j = blockIdx.x * 256 + threadIdx.x;
  dst[((*p + j / 512) % cap) * 512 + j % 512] = v[j];
}
__global__ void combine(const float *p, B *y, int n, const int *flash_pos) {
  int r = blockIdx.x, j = threadIdx.x;
  p += r * n * 130;
  if (flash_pos)
    n = live_splits(*flash_pos + 7, n);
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
__global__ void init_ids(int *id, int start, int pos, int anchor) {
  if (!threadIdx.x) {
    id[0] = start;
    id[1] = pos;
    id[2] = anchor;
    id[11] = -1;
  }
  if (threadIdx.x < 6)
    id[3 + threadIdx.x] = 125033;
}
extern "C" void spark_start(int *id, int start, int pos, int anchor) {
  init_ids<<<1, 32, 0, stream>>>(id, start, pos, anchor);
}
// The Markov projection depends only on the preceding token. Store the
// rounded correction before adding the context-dependent draft logits.
struct MarkovCache {
  int tag[256];
  B rows[256][32000];

  __device__ int slot(int token) const {
    return (unsigned(token) * 2654435769u) >> 24;
  }
};

__global__ void bias(const B *a, const B *b, const B *logits, const int *id,
                     float *s, const int *stop, MarkovCache *cache) {
  if (stop && *stop)
    return;
  int r = (blockIdx.x * 4 + threadIdx.x / 32) * 4, j = threadIdx.x % 32;
  int slot = cache->slot(*id);
  if (cache->tag[slot] == *id + 1) {
    int i = blockIdx.x * 128 + threadIdx.x;
    if (i < 32000)
      s[i] = float(cache->rows[slot][i] + logits[i]);
    return;
  }
  a += (*id) * 256;
  const float *scales = (const float *)((const U *)b + 32000 * 256);
  float x[8];
#pragma unroll
  for (int k = 0; k < 8; ++k)
    x[k] = float(a[j + k * 32]);
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    uint2 q = ((const uint2 *)b)[(r + h) * 32 + j];
    float v = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      unsigned pair = (k < 2 ? q.x : q.y) >> (16 * (k % 2));
      half2 w = __nv_cvt_fp8x2_to_halfraw2(pair, __NV_E4M3);
      v += x[2 * k] * float(w.x);
      v += x[2 * k + 1] * float(w.y);
    }
    v = warp_sum(v);
    if (!j) {
      B value = B(v * scales[r + h]);
      cache->rows[slot][r + h] = value;
      s[r + h] = float(value + logits[r + h]);
    }
  }
}
struct Schedule {
  float probability, expected, best;
  int width;
};

__device__ float cost(int r, bool fast) {
  const float c[] = {5.85f, 6.4f, 7.02f, 7.61f, 8.43f, 9.43f, 10.02f};
  return fast && r ? 6.f + .15f * r : c[r];
}

template <bool fork>
__global__ void choose(const float *s, const long long *map, int *id, int r,
                       const B *x, const B *mark, const B *w, const B *b,
                       Schedule *state, bool fast, MarkovCache *cache) {
  if (r && id[10])
    return;
  __shared__ float part[8];
  int j = threadIdx.x;
  float best = -INFINITY, runner = -INFINITY;
  int idx = 0, second = 0;
  for (int i = j; i < 32000; i += 1024)
    if (s[i] > best) {
      runner = best;
      second = idx;
      best = s[i];
      idx = i;
    } else if (fork && s[i] > runner) {
      runner = s[i];
      second = i;
    }
  // Evaluate this position's confidence alongside the argmax.
  if (j < 256) {
    float a = float(mark[id[2 + r] * 256 + j]) * float(w[2048 + j]);
    for (int k = j; k < 2048; k += 256)
      a += float(x[r * 2048 + k]) * float(w[k]);
    a = warp_sum(a);
    if (!(j % 32))
      part[j / 32] = a;
  }
  __shared__ float v[32];
  __shared__ int ix[32];
  float m = maxwarp(best);
  int first = __reduce_min_sync(~0u, best == m ? idx : 32000);
  if (!(j % 32)) {
    v[j / 32] = m;
    ix[j / 32] = first;
  }
  // Only the lane holding the warp winner needs its second choice.
  __shared__ float v2[32];
  __shared__ int ix2[32];
  if constexpr (fork) {
    float x2 = idx == first ? runner : best;
    float m2 = maxwarp(x2);
    int other = __reduce_min_sync(~0u, x2 == m2 ? (idx == first ? second : idx) : 32000);
    if (!(j % 32)) {
      v2[j / 32] = m2;
      ix2[j / 32] = other;
    }
  }
  __syncthreads();
  if (j < 32) {
    float top = maxwarp(v[j]);
    int i = __reduce_min_sync(~0u, v[j] == top ? ix[j] : 32000);
    if constexpr (fork) {
      float x2 = ix[j] == i ? v2[j] : v[j];
      float next = maxwarp(x2);
      int other = __reduce_min_sync(~0u, x2 == next ? (ix[j] == i ? ix2[j] : ix[j]) : 32000);
      if (!j && top - next <= 2.f && other < 32000)
        id[11] = other + map[other];
    }
    float z = warp_sum(j < 8 ? part[j] : 0.f);
    if (!j) {
      // Publish only after all blocks in the preceding bias kernel finish.
      int token = id[2 + r];
      cache->tag[cache->slot(token)] = token + 1;
      id[3 + r] = i + map[i];
      Schedule a = r ? *state : Schedule{1, 1, 0, 2};
      a.probability /= 1 + expf(-z - float(*b));
      a.expected += a.probability;
      float speed = a.expected / cost(r, fast);
      if (speed > a.best) {
        a.best = speed;
        a.width = r + 2;
      }
      *state = a;
      // Even if all future conditional probabilities are one, each
      // extra position adds at most the current prefix probability.
      float bound = a.expected;
      for (int k = r + 1; k < 7; ++k) {
        bound += a.probability;
        if (bound / cost(k, fast) > a.best) {
          id[10] = 0;
          return;
        }
      }
      id[10] = a.width;
    }
  }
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
  float parts[112 * 128 * 130], scores[32000], sc[128];
  unsigned tmp[128 * 8192 / 4];
  Schedule schedule;
  MarkovCache cache;
};
extern "C" size_t spark_bytes() { return sizeof(Work); }
enum class Pass : int { Draft, Prefill, GlobalOnly };
extern "C" int spark_run(const Model *m, Work *d, const U *vocab, const B *taps,
                         int *id, int offset, int n, Pass mode,
                         B *const *states, int global_cap, int ring) {
  auto mm = [&](B *w, B *x, B *y, int n, int k, int rows) {
    if (nvfp4) {
      pack4<false><<<(n * k + 2047) / 2048, 128, 0, stream>>>(x, d->tmp, n, k);
      int threads = n > 8 ? 32 : rows <= 2048 ? 256 : rows <= 6144 ? 128 : 32;
      mul4<<<dim3(rows / 16, (n + 7) / 8), threads, 0, stream>>>(
          (unsigned *)w, d->tmp, y, rows, k, n);
      return;
    }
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
  if (mode == Pass::Draft) {
    embed(vocab, id + 2, d->x, 7);
  }
  for (int i = mode == Pass::GlobalOnly ? 3 : 0; i < 4; i++) {
    int cap = i == 3 ? global_cap : ring;
    auto l = m->layers[i];
    B *cache = states[i];
    auto kv = [&](B *x, int rows, int *pos, bool query) {
      if (nvfp4 && mode == Pass::Draft) {
        pack4<false><<<rows, 128, 0, stream>>>(x, d->tmp, rows, 2048);
        paired4<512><<<query ? 192 : 64, 256, 0, stream>>>(
            d->tmp, rows, l.k, l.v, d->k, d->v, query ? l.q : nullptr, d->q);
      } else {
        if (query)
          mm(l.q, x, d->q, rows, 2048, 2048);
        mm(l.k, x, d->k, rows, 2048, 512);
        mm(l.v, x, d->v, rows, 2048, 512);
      }
      rot<<<dim3(4, rows), 64, 0, stream>>>(d->k, l.kn, cache, pos, 4, cap);
      store<<<rows * 2, 256, 0, stream>>>(d->v, cache + cap * 512, pos, cap);
    };
    kv(d->ctx, n, id, false);
    if (mode != Pass::Draft)
      continue;
    norm<<<7, 256, 0, stream>>>(d->x, l.in, d->u, 2048);
    kv(d->u, 7, id + 1, true);
    rot<<<dim3(16, 7), 64, 0, stream>>>(d->q, l.qn, nullptr, id + 1, 16, cap);
    bool tiled = fast_draft && i == 3 && cap >= 8192;
    int splits = tiled ? 128 : i == 3 ? 32 : 8;
    if (tiled)
      text_flash<32, true><<<dim3(4, 2, splits), 32, 0, stream>>>(
          d->q, cache, nullptr, id + 1, false, nullptr, 7, cap, d->parts);
    else if (i == 3)
      attend<4, true><<<dim3(1, 7, splits), 128, 0, stream>>>(
          d->q, cache, d->parts, id + 1, cap, false, splits);
    else
      attend<1><<<dim3(4, 7, splits), 128, 0, stream>>>(
          d->q, cache, d->parts, id + 1, cap, true, splits);
    combine<<<112, 128, 0, stream>>>(d->parts, d->u, splits,
                                       tiled ? id + 1 : nullptr);
    mm(l.o, d->u, d->a, 7, 2048, 2048);
    add<<<56, 256, 0, stream>>>(d->x, d->a);
    norm<<<7, 256, 0, stream>>>(d->x, l.post, d->u, 2048);
    if (nvfp4) {
      pack4<false><<<7, 128, 0, stream>>>(d->u, d->tmp, 7, 2048);
      paired4<6144><<<768, 128, 0, stream>>>(d->tmp, 7, l.gate, l.up, d->a, d->b);
    } else {
      mm(l.gate, d->u, d->a, 7, 2048, 6144);
      mm(l.up, d->u, d->b, 7, 2048, 6144);
    }
    silu(d->a, d->b, 7 * 6144);
    mm(l.down, d->a, d->u, 7, 6144, 2048);
    add<<<56, 256, 0, stream>>>(d->x, d->u);
  }
  if (mode == Pass::Draft) {
    norm<<<7, 256, 0, stream>>>(d->x, m->norm, d->u, 2048);
    mm(m->head, d->u, d->logits, 7, 2048, 32000);
    for (int j = 0; j < 7; j++) {
      bias<<<2000, 128, 0, stream>>>(m->m1, m->m2, d->logits + j * 32000,
                                     id + 2 + j, d->scores, j ? id + 10 : nullptr,
                                     &d->cache);
      auto select = tree_verify && j == 0 ? choose<true> : choose<false>;
      select<<<1, 1024, 0, stream>>>(d->scores, m->map, id, j, d->u, m->m1,
                                     m->cw, m->cb, &d->schedule, fast_verify, &d->cache);
    }
  }
  return cudaPeekAtLastError();
}
} // namespace spark

extern "C" int pack_bias(const B *x, U *y) {
  using namespace spark;
  quant<true><<<32000, 256, 0, stream>>>(x, (F8 *)y, (float *)(y + 32000 * 256), 256);
  return cudaStreamSynchronize(stream);
}

// Query the selected CUDA image, including when a portable build uses PTX.
__device__ const int native_fp4 =
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    1;
#else
    0;
#endif

static int draft_caps() {
  cudaFuncAttributes attr{};
  int fp4 = 0;
  if (cudaFuncGetAttributes(&attr, spark::gemm) != cudaSuccess ||
      attr.binaryVersion < 89 || attr.ptxVersion < 89 ||
      cudaMemcpyFromSymbol(&fp4, native_fp4, sizeof(fp4)) != cudaSuccess)
    return -1;
  return fp4;
}
extern "C" int spark_config(const char *mode) {
  int fp4 = draft_caps();
  if (fp4 < 0) return -1;
  if (!strcmp(mode, "auto"))
    mode = fp4 ? "fast" : "reference";
  tree_verify = !strcmp(mode, "tree");
  if (!tree_verify && strcmp(mode, "fast") && strcmp(mode, "draft") &&
      strcmp(mode, "reference"))
    return -2;
  fast_verify = tree_verify || !strcmp(mode, "fast");
  fast_draft = strcmp(mode, "reference") != 0;
  nvfp4 = fast_draft && fp4;
  fprintf(stderr, "DSpark mode %s, %s draft\n", mode, nvfp4 ? "NVFP4" : "FP8");
  return nvfp4;
}
extern "C" int download(void *d, void *s, size_t n) {
  CHECK(cudaMemcpyAsync(d, s, n, cudaMemcpyDeviceToHost, stream));
  return cudaStreamSynchronize(stream);
}
