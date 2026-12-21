// Eight positions per target verification. Reorder the original GGUF codes
// once so a warp reads a complete 16x32 tile with coalesced loads.
namespace dflash {
using namespace nanbeige;

template <bool six>
__global__ void pack(const U *src, unsigned *packed, int k) {
  int i = blockIdx.x * 256 + threadIdx.x, lane = i % 32;
  int row = i / 32 / (k / 32) * 16 + lane / 4;
  int col = i / 32 % (k / 32) * 32;
  unsigned v[4] = {};
  int count = gridDim.x * 256;
  for (int z = 0; z < 4; z++) {
    int r = row + z % 2 * 8, j = col + z / 2 * 16;
    int first = r * k + j;
    if constexpr (six) {
      const U *b = src + first / 256 * 210;
      int h = j / 128 % 2, g = j / 32 % 4;
      // Keep one FP16 scale per 256 weights and one signed factor per 16.
      if (lane % 4 == z && z < 2) {
        auto *factors = reinterpret_cast<unsigned short *>(packed + 3 * count);
        factors[i / 4 * 2 + z] = *reinterpret_cast<const unsigned short *>(b + 192 + j / 16 % 16);
        if (col % 256 == 0)
          factors[count / 2 + i / 256 * 16 + lane / 4 * 2 + z] =
              *reinterpret_cast<const unsigned short *>(b + 208);
      }
      for (int u = 0; u < 4; u++) {
        int l = j % 32 + lane % 4 * 2 + u / 2 * 8 + u % 2;
        unsigned lo = b[h * 64 + (g % 2) * 32 + l] >> (g / 2 * 4);
        unsigned hi = b[128 + h * 32 + l] >> (2 * g);
        v[z / 2] |= (lo & 15) << ((z % 2) * 16 + u * 4);
        v[2] |= (hi & 3) << (z * 8 + u * 2);
      }
    } else {
      const U *b = src + first / 32 * 34;
      if (lane % 4 == z && z < 2)
        reinterpret_cast<half *>(packed + 4 * count)[i / 4 * 2 + z] =
            *reinterpret_cast<const half *>(b);
      for (int u = 0; u < 4; u++)
        v[z] |= unsigned(b[2 + j % 32 + lane % 4 * 2 + u / 2 * 8 + u % 2]) << (8 * u);
    }
  }
  if constexpr (six) {
    for (int j = 0; j < 3; j++) packed[i / 32 * 96 + j * 32 + lane] = v[j];
  } else {
    reinterpret_cast<uint4 *>(packed)[i] = make_uint4(v[0], v[1], v[2], v[3]);
  }
}

// Fit one E4M3 scale per 16 weights at load time. Test adjacent scales
// around max/6 through max/4, keeping the lowest reconstruction error.
__global__ void fit4(const U *src, unsigned *out, unsigned *scales, int type, int rows, int k) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  int i = blockIdx.x * 256 + threadIdx.x;
  float v[16], peak = 0;
  for (int j = 0; j < 16; ++j) {
    int idx = i * 16 + j;
    v[j] = float(type == 14 ? q6(src, idx) : q8(src, idx));
    peak = fmaxf(peak, fabsf(v[j]));
  }
  // Match the weight gain and tile layout used by spark::mul4.
  spark::F8 base = spark::F8(fmaxf(peak * (512.f / 6.f), .001953125f));
  float best = INFINITY;
  unsigned bits[2] = {};
  U scale = 0;
#pragma unroll 1
  for (int offset = -2; offset <= 6; ++offset) {
    spark::F8 s;
    s.__x = max(1, min(126, int(base.__x) + offset));
    float inv = 512.f / float(s), error = 0;
    unsigned codes[2] = {};
    for (int j = 0; j < 8; ++j) {
      __nv_fp4x2_e2m1 q(make_float2(v[2 * j] * inv, v[2 * j + 1] * inv));
      float2 f = static_cast<float2>(q);
      float a = f.x * (float(s) / 512.f) - v[2 * j];
      float b = f.y * (float(s) / 512.f) - v[2 * j + 1];
      error += a * a + b * b;
      codes[j / 4] |= unsigned(q.__x) << (8 * (j % 4));
    }
    if (error < best) {
      best = error;
      scale = s.__x;
      bits[0] = codes[0];
      bits[1] = codes[1];
    }
  }
  int row = i / (k / 16), col = i % (k / 16);
  int tile = (row / 16) * (k / 64) + col / 4;
  reinterpret_cast<U *>(scales)[tile * 64 + row % 16 * 4 + col % 4] = scale;
  int addr = tile * 128 + col % 4 / 2 * 64 + row % 16 / 8 * 32 + row % 8 * 4 + col % 2 * 2;
  out[addr] = bits[0];
  out[addr + 1] = bits[1];
#endif
}

// One tile has 64 positive E4M3 scales. Store the minimum and 64 five-bit
// differences. A tag >= 128 points to the original bytes for a wide range.
__global__ void pack_scales(const unsigned *src, unsigned *out, int tiles, int *count) {
  int tile = blockIdx.x * blockDim.x + threadIdx.x;
  if (tile >= tiles) return;
  const U *raw = reinterpret_cast<const U *>(src + 16 * tile);
  int lo = 127, hi = 0;
  for (int i = 0; i < 64; ++i) {
    lo = min(lo, int(raw[i]));
    hi = max(hi, int(raw[i]));
  }
  unsigned *dst = out + 11 * tile;
  if (hi - lo > 31) {
    int index = atomicAdd(count, 1);
    dst[10] = 128 + index;
    dst = out + 11 * tiles + 16 * index;
    for (int i = 0; i < 16; ++i) dst[i] = src[16 * tile + i];
    return;
  }
  dst[10] = lo;
  // Each group of 32 scales fills exactly five words.
  for (int group = 0; group < 2; ++group) {
    unsigned long long bits = 0;
    for (int i = 0; i < 32; ++i) {
      int shift = 5 * i % 32;
      bits |= (unsigned long long)(raw[group * 32 + i] - lo) << shift;
      if (shift >= 27) {
        dst[group * 5 + i * 5 / 32] = unsigned(bits);
        bits >>= 32;
      }
    }
  }
}

// Reuse the Q6/Q8 destination during conversion. Even with all raw scales
// this needs 171 words per 1024 weights plus one counter. Q6_K holds 210.
extern "C" int df_prepare4(const U *src, unsigned *tmp, int type, int rows, int k, size_t *bytes) {
  int tiles = rows * k / 1024;
  unsigned *raw = tmp + tiles * 155;
  int *count = reinterpret_cast<int *>(raw + tiles * 16);
  CHECK(cudaMemsetAsync(count, 0, sizeof(int), stream));
  fit4<<<tiles / 4, 256, 0, stream>>>(src, tmp, raw, type, rows, k);
  pack_scales<<<(tiles + 127) / 128, 128, 0, stream>>>(raw, tmp + 128 * tiles, tiles, count);
  int extra;
  CHECK(cudaMemcpyAsync(&extra, count, sizeof(int), cudaMemcpyDeviceToHost, stream));
  CHECK(cudaStreamSynchronize(stream));
  *bytes = (139 * tiles + 16 * extra) * sizeof(unsigned);
  return 0;
}

extern "C" int df_pack(const U *src, unsigned *packed, int type, int rows, int k) {
  if (type == 14)
    pack<true><<<rows * k / 4096, 256, 0, stream>>>(src, packed, k);
  else
    pack<false><<<rows * k / 4096, 256, 0, stream>>>(src, packed, k);
  return cudaStreamSynchronize(stream);
}

// Four lanes pack a 16-value NVFP4 group. Each lane reads four adjacent
// BF16 values and writes two bytes, including the optional SwiGLU product.
template<bool gated = false>
__global__ void pack_input(const B *x, unsigned *out, int k, const B *up = nullptr) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  uint2 raw = reinterpret_cast<const uint2 *>(x)[i], other;
  if constexpr (gated) other = reinterpret_cast<const uint2 *>(up)[i];
  float v[4], peak = 0;
  for (int j = 0; j < 4; ++j) {
    float a = reinterpret_cast<const B *>(&raw)[j];
    if constexpr (gated) a = float(B(a / (1 + expf(-a))) * reinterpret_cast<const B *>(&other)[j]);
    v[j] = a;
    peak = fmaxf(peak, fabsf(a));
  }
  for (int d = 1; d <= 2; d *= 2)
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
  spark::F8 scale = spark::F8(fmaxf(peak * (8.f / 6.f), .001953125f));
  if (i % 4 == 0) reinterpret_cast<U *>(out + k)[i / 4] = scale.__x;
  float inv = 8.f / float(scale);
  __nv_fp4x2_e2m1 lo(make_float2(v[0] * inv, v[1] * inv));
  __nv_fp4x2_e2m1 hi(make_float2(v[2] * inv, v[3] * inv));
  reinterpret_cast<unsigned short *>(out)[i] = lo.__x | (hi.__x << 8);
#endif
}

template <bool compact>
static int project4(const unsigned *w, const B *x, B *y, unsigned *tmp, int rows, int k) {
  pack_input<<<k / 64, 128, 0, stream>>>(x, tmp, k);
  spark::mul4<compact><<<rows / 16, 256, 0, stream>>>(w, tmp, y, rows, k, 8);
  return cudaPeekAtLastError();
}

extern "C" int df_verify4(const unsigned *w, const B *x, B *y, unsigned *tmp, int rows, int k) {
  return project4<true>(w, x, y, tmp, rows, k);
}

extern "C" int df_down4(const unsigned *w, const B *gate, const B *up, B *out, unsigned *tmp) {
  pack_input<true><<<10752 / 64, 128, 0, stream>>>(gate, tmp, 10752, up);
  spark::mul4<true><<<hidden / 16, 256, 0, stream>>>(w, tmp, out, hidden, 10752, 8);
  return cudaPeekAtLastError();
}

// Q/K/V and gate/up each share a packed input. Each block still writes
// the same 16 rows to its projection's original output buffer.
template <bool qkv>
__global__ void group4(const unsigned *x, const unsigned *a, const unsigned *b,
                       const unsigned *c, B *y, B *z, B *v) {
  constexpr int rows = qkv ? 6144 : 10752, more = qkv ? 1024 : 10752;
  int i = blockIdx.x;
  bool first = i < rows / 16, last = qkv && i >= (rows + more) / 16;
  int tile = first ? i : (i - rows / 16) % (more / 16);
  spark::mul4_tile<true>(tile, first ? a : (last ? c : b), x, first ? y : (last ? v : z),
                   first ? rows : more, hidden, 8);
}

extern "C" int df_group4(const B *x, unsigned *tmp, const unsigned *a, const unsigned *b,
                         const unsigned *c, B *y, B *z, B *v) {
  pack_input<<<hidden / 64, 128, 0, stream>>>(x, tmp, hidden);
  if (c)
    group4<true><<<(6144 + 2 * 1024) / 16, 256, 0, stream>>>(tmp, a, b, c, y, z, v);
  else
    group4<false><<<2 * 10752 / 16, 256, 0, stream>>>(tmp, a, b, c, y, z, v);
  return cudaPeekAtLastError();
}

// Reconstruct the original BF16 operands without requantizing the target.
template <bool six>
__device__ __forceinline__ void fragment(const uint4 *packed, int count,
                                         int i, unsigned (&a)[2][4]) {
  const unsigned *words = (const unsigned *)packed;
  uint4 v;
  if constexpr (six) {
    const unsigned *u = words + i / 32 * 96 + i % 32;
    v.x = u[0]; v.y = u[32]; v.z = u[64];
  } else {
    v = packed[i];
  }
#pragma unroll
  for (int z = 0; z < 4; z++) {
    int off = i / 4 * 2 + z % 2;
    float d;
    if constexpr (six) {
      const unsigned *meta = words + 3 * count;
      unsigned factors = meta[i / 4], scales = meta[count / 4 + i / 256 * 8 + i % 32 / 4];
      int shift = 16 * (z % 2);
      d = __half2float(__ushort_as_half((scales >> shift) & 65535)) *
          (signed char)(factors >> (shift + 8 * (z / 2)));
    } else {
      d = __half2float(((const half *)(packed + count))[off]);
    }
    unsigned b = six ? ((z < 2 ? v.x : v.y) >> (16 * (z % 2))) : (&v.x)[z];
#pragma unroll
    for (int u = 0; u < 2; u++) {
      int q0, q1;
      if constexpr (six) {
        unsigned p = (b >> (u * 8)) & 255;
        unsigned r = (v.z >> (8 * z + u * 4)) & 15;
        q0 = int((p & 15) | ((r & 3) << 4)) - 32;
        q1 = int((p >> 4) | ((r & 12) << 2)) - 32;
      } else {
        q0 = (signed char)(b >> (u * 16));
        q1 = (signed char)(b >> (u * 16 + 8));
      }
      a[z / 2][z % 2 + 2 * u] = bf16x2(d * q0, d * q1);
    }
  }
}

template <bool six>
__global__ void expand(const uint4 *packed, unsigned *out, int k) {
  int i = blockIdx.x * 256 + threadIdx.x;
  int row = i / 32 / (k / 32) * 16 + i % 32 / 4;
  int col = i / 32 % (k / 32) * 32 + (i % 4) * 2;
  unsigned a[2][4];
  fragment<six>(packed, gridDim.x * 256, i, a);
  for (int j = 0; j < 2; j++)
    for (int b = 0; b < 4; b++)
      out[((row + b % 2 * 8) * k + col + j * 16 + b / 2 * 8) / 2] = a[j][b];
}

struct ActiveTiles {
  int until[vocab / 16], step;
};

// Use the same split-K order for a full projection and individual Q8 candidates.
template <bool six>
__device__ __forceinline__ void partial(const uint4 *packed, const B *x, float *c,
                                         int tiles, int row, int k) {
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int base = row / 16 * k + row % 8 * 4 + lane % 4;
  const unsigned *in = (const unsigned *)(x + lane % 4 * 2);
#pragma unroll 1
  for (int j = warp; j < k / 32; j += 8) {
    unsigned a[2][4];
    fragment<six>(packed, tiles * k, base + j * 32, a);
    mma16816(c, a[0], in[j * 16], in[j * 16 + 4]);
    mma16816(c, a[1], in[j * 16 + 8], in[j * 16 + 12]);
  }
}

// Keep common pieces and the tokenizer tail, plus recent target candidates.
template <typename T>
__device__ bool skip_draft_tile(const ActiveTiles *active, T *y) {
  constexpr int keep = 16384 / 16;
  if (blockIdx.x < keep || blockIdx.x >= vocab / 16 - keep ||
      active->until[blockIdx.x] > active->step)
    return false;
  if (threadIdx.x < 128)
    y[threadIdx.x / 16 * vocab + blockIdx.x * 16 + threadIdx.x % 16] = T(-INFINITY);
  return true;
}

template <bool six, bool draft = false, typename T>
__global__ void tile(const uint4 *packed, const B *x, T *y, int k, int n,
                     const ActiveTiles *active = nullptr) {
  if constexpr (draft)
    if (skip_draft_tile(active, y)) return;
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int g = lane / 4, t = lane % 4, row = blockIdx.x * 16 + g;
  float c[4] = {};
  partial<six>(packed, x + (g % n) * k, c, gridDim.x, row, k);
  __shared__ float4 sums[8][32];
  sums[warp][lane] = make_float4(c[0], c[1], c[2], c[3]);
  __syncthreads();
  if (!warp) {
    float4 r = sums[0][lane];
#pragma unroll
    for (int i = 1; i < 8; i++) {
      float4 s = sums[i][lane];
      r.x += s.x; r.y += s.y; r.z += s.z; r.w += s.w;
    }
    int rows = gridDim.x * 16;
    if (2 * t < n) {
      y[2 * t * rows + row] = T(r.x);
      y[2 * t * rows + row + 8] = T(r.z);
    }
    if (2 * t + 1 < n) {
      y[(2 * t + 1) * rows + row] = T(r.y);
      y[(2 * t + 1) * rows + row + 8] = T(r.w);
    }
  }
}

// Read each packed fragment once for several groups of eight prompt tokens.
// One warp accumulates the whole K dimension in order, without a split-K sum.
template <bool six, int groups>
__global__ void short_prefill(const uint4 *packed, const B *x, B *y, int k, int n) {
  int lane = threadIdx.x, g = lane / 4, t = lane % 4;
  int rows = gridDim.x * 16;
  float c[groups][4] = {};
  const unsigned *in = (const unsigned *)(x + t * 2);
#pragma unroll 2
  for (int j = 0; j < k / 32; ++j) {
    unsigned a[2][4];
    fragment<six>(packed, gridDim.x * k, blockIdx.x * k + j * 32 + lane, a);
#pragma unroll
    for (int r = 0; r < groups; ++r) {
      const unsigned *b = in + min(n - 1, g + r * 8) * (k / 2) + j * 16;
      mma16816(c[r], a[0], b[0], b[4]);
      mma16816(c[r], a[1], b[8], b[12]);
    }
  }
#pragma unroll
  for (int r = 0; r < groups; ++r) {
    int pos = 8 * r + 2 * t;
    B *dst = y + pos * rows + blockIdx.x * 16 + g;
    if (pos < n) { dst[0] = B(c[r][0]); dst[8] = B(c[r][2]); }
    if (pos + 1 < n) { dst[rows] = B(c[r][1]); dst[rows + 8] = B(c[r][3]); }
  }
}
template <int groups>
static void prefill_mm(const uint4 *w, int type, const B *x, B *y, int rows, int k, int n) {
  if (type == 14)
    short_prefill<true, groups><<<rows / 16, 32, 0, stream>>>(w, x, y, k, n);
  else
    short_prefill<false, groups><<<rows / 16, 32, 0, stream>>>(w, x, y, k, n);
}

extern "C" int df_linear(const uint4 *w, int type, const B *x, B *y, B *tmp,
                         int rows, int k, int n) {
  if (n <= 8) {
    if (type == 14)
      tile<true><<<rows / 16, 256, 0, stream>>>(w, x, y, k, n);
    else
      tile<false><<<rows / 16, 256, 0, stream>>>(w, x, y, k, n);
  } else if (n <= 16) {
    prefill_mm<2>(w, type, x, y, rows, k, n);
  } else if (n <= 32) {
    prefill_mm<4>(w, type, x, y, rows, k, n);
  } else if (n <= 80) {
    prefill_mm<10>(w, type, x, y, rows, k, n);
  } else {
    if (type == 14)
      expand<true><<<rows * k / 4096, 256, 0, stream>>>(w, (unsigned *)tmp, k);
    else
      expand<false><<<rows * k / 4096, 256, 0, stream>>>(w, (unsigned *)tmp, k);
    return audio_mm(tmp, x, y, rows, k, n);
  }
  return 0;
}

struct Work {
  B ctx[8 * 10752];
  B x[8 * hidden], u[8 * hidden], q[8 * 6144], delta[8 * 768];
  B a[8 * 10752], b[8 * 10752];
  float parts[8 * 48 * 16 * 130];
  ActiveTiles active;
};
struct Choice { int token; float value; };
struct Predictions {
  Choice target[8][128], draft[7][16];
  int proposal[7];
};
struct Request {
  int anchor;
  float temperature, draws[7];
};

__global__ void collect(Predictions *p, const float *scores, const int *indices, ActiveTiles *active) {
  int r = blockIdx.x, t = threadIdx.x;
  int id = indices[r * 32000 + shortlist_offset + t];
  p->target[r][t] = {id, scores[r * vocab + id]};
  // Keep this group for the next draft and 32 more steps. Only NVFP4 advances the clock.
  if (t < 64) atomicExch(active->until + id / 16, active->step + 33);
}

// Each four-lane group gathers a different candidate. A single warp now
// scores eight rows while keeping the same Q8 dot products and reduction order.
__global__ void rescore(const uint4 *head, const B *x, float *s, const int *ids) {
  int tok = blockIdx.y, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int g = lane / 4, id = ids[tok * 32000 + blockIdx.x * 8 + g];
  float c[4] = {};
  partial<false>(head, x + tok * hidden, c, vocab / 16, id, hidden);
  __shared__ float sums[8][8];
  if (lane % 4 == 0) sums[warp][g] = id % 16 < 8 ? c[0] : c[2];
  __syncthreads();
  if (!warp && lane % 4 == 0) {
    float value = sums[0][g];
    for (int i = 1; i < 8; i++) value += sums[i][g];
    s[tok * vocab + id] = value;
  }
}

__global__ void screen4(const unsigned *w, const unsigned *x, float *s, const ActiveTiles *active) {
  if (active && skip_draft_tile(active, s)) return;
  spark::mul4_tile<true>(blockIdx.x, w, x, s, vocab, hidden, 8);
}

// Both heads rescore the 128 shortlisted tokens in Q8. Only the draft
// restricts screening to active tiles. The target scans the full vocabulary.
static void score_vocab(const uint4 *head, const unsigned *head4, const B *x, float *s, int *tmp,
                        int n, Work *d, const ActiveTiles *active) {
  if (head4) {
    auto buf = (unsigned *)d->ctx;
    pack_input<<<hidden / 64, 128, 0, stream>>>(x, buf, hidden);
    screen4<<<vocab / 16, 128, 0, stream>>>(head4, buf, s, active);
    shortlist(s, tmp, n);
    int *ids = tmp + shortlist_offset;
    rescore<<<dim3(16, n), 256, 0, stream>>>(head, x, s, ids);
    select_rows<<<dim3(1, n), 128, 0, stream>>>(s, ids, ids, 128, vocab);
  } else {
    if (active)
      tile<false, true><<<vocab / 16, 256, 0, stream>>>(head, x, s, hidden, n, active);
    else
      tile<false><<<vocab / 16, 256, 0, stream>>>(head, x, s, hidden, n);
    shortlist(s, tmp, n);
  }
}

extern "C" void df_head(const uint4 *head, const unsigned *head4, const B *x, float *s, int *tmp,
                        Predictions *p, int n, Work *d) {
  score_vocab(head, head4, x, s, tmp, n, d, nullptr);
  if (n == 1) cudaMemsetAsync(&d->active, 0, sizeof(d->active), stream);
  collect<<<n, 128, 0, stream>>>(p, s, tmp, &d->active);
}

__global__ void prepare(const Request *r, int *ids) {
  ids[threadIdx.x] = threadIdx.x ? 166143 : r->anchor;
}

// The selector conditions each of the 16 candidates on the preceding choice.
__global__ void walk(const Request *r, const B *pred, const B *succ, const B *projection,
                     const float *scores, const int *indices, int *ids, Predictions *p, int *step) {
  int t = threadIdx.x, c = t / 32, lane = t % 32;
  if (!t && step) ++*step;
  __shared__ float logits[16];
  for (int j = 0; j < 7; j++) {
    int id = indices[(j + 1) * 32000 + shortlist_offset + c];
    const B *a = pred + ids[j] * 256, *b = succ + id * 256;
    float s = 0;
    for (int k = lane; k < 256; k += 32)
      s += float(a[k] * projection[(j + 1) * 256 + k]) * float(b[k]);
    s = warp_sum(s);
    if (!lane) {
      logits[c] = scores[(j + 1) * vocab + id] + s;
      p->draft[j][c].token = id;
    }
    __syncthreads();
    if (!t) {
      int best = 0;
      for (int i = 1; i < 16; i++)
        if (logits[i] > logits[best]) best = i;
      float peak = logits[best], total = 0;
      for (int i = 0; i < 16; i++) {
        logits[i] = r->temperature > 0 ? expf((logits[i] - peak) / r->temperature) : float(best == i);
        total += logits[i];
      }
      float u = r->draws[j];
      int pick = 0;
      for (int i = 0; i < 16; i++) {
        float prob = logits[i] / total;
        p->draft[j][i].value = prob;
        u -= prob;
        if (u >= 0 && i < 15) pick++;
      }
      ids[j + 1] = p->proposal[j] = p->draft[j][pick].token;
    }
    __syncthreads();
  }
}

__global__ void tap(const B *x, B *dst, int slot) {
  int i = blockIdx.x * 256 + threadIdx.x;
  dst[(i / hidden * 5 + slot) * hidden + i % hidden] = x[i];
}
extern "C" void df_tap(const B *x, B *dst, int slot, int n) {
  tap<<<n * hidden / 256, 256, 0, stream>>>(x, dst, slot);
}

// Two causal taps across the eight draft positions. Each group of 16 channels
// shares a dynamic adjustment to its per-channel base kernel.
__global__ void convolve(const B *x, const B *delta, const B *base, B *out, int side) {
  int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x, i = t * hidden + j;
  delta += t * 768 + side * 384 + j / 16;
  base += side * 2 * hidden + j;
  B v = (base[0] + delta[0]) * x[i];
  if (t) v += (base[hidden] + delta[192]) * x[i - hidden];
  out[i] = v;
}

__global__ void rotate(B *x, const B *w, B *cache, const B *value, const int *pos, int cap) {
  int h = blockIdx.x, t = blockIdx.y, j = threadIdx.x, p = *pos + t;
  int i = (t * gridDim.x + h) * 128 + j;
  float a = x[i], b = x[i + 64];
  float d = rsqrtf(sum(a * a + b * b) / 128 + 1e-5f);
  a = float(B(a * d) * w[j]);
  b = float(B(b * d) * w[j + 64]);
  float sn, cs;
  sincosf(p * powf(120000000.f, -j / 64.f), &sn, &cs);
  B *out = cache ? cache + (p * 8 + h) * 128 + j : x + i;
  out[0] = B(a * cs - b * sn);
  out[64] = B(b * cs + a * sn);
  if (cache) {
    out[cap * 1024] = value[i];
    out[cap * 1024 + 64] = value[i + 64];
  }
}

struct Layer {
  B *in, *post, *qn, *kn, *q, *k, *v, *o, *gate, *up, *down;
  B *attn_base, *attn_proj, *mlp_base, *mlp_proj;
};
struct Model {
  B *fc, *ctx_norm, *norm, *project, *pred, *succ;
  Layer layers[5];
};
extern "C" size_t df_bytes() { return sizeof(Work); }

static bool packed_draft;
extern "C" int df_config() {
  int mode = draft_caps();
  packed_draft = mode >= 0;
  nvfp4 = mode == 1;
  return mode;
}
static int draft_mm(const B *w, B *x, B *y, int rows, int k, Work *d) {
  if (!packed_draft) return audio_mm(w, x, y, rows, k, 8);
  unsigned *tmp = (unsigned *)d->ctx;
  if (nvfp4) {
    pack_input<<<k / 64, 128, 0, stream>>>(x, tmp, k);
    spark::mul4<<<rows / 16, rows <= 3072 ? 128 : 64, 0, stream>>>(
        (const unsigned *)w, tmp, y, rows, k, 8);
  } else {
    float *sc = (float *)(tmp + 8 * k / 4);
    spark::quant<<<8, 256, 0, stream>>>(x, (spark::F8 *)tmp, sc, k);
    int parts = rows <= 3072 ? 4 : 2;
    spark::splitmm<<<dim3(rows / 64, parts), 128, 0, stream>>>(
        (const unsigned *)w, tmp, sc, d->parts, rows, k, 8);
    spark::merge_mm<<<rows * 8 / 256, 256, 0, stream>>>(
        d->parts, (const float *)((const U *)w + rows * k), sc, y, rows, 8, parts);
  }
  return cudaPeekAtLastError();
}

static int context_mm(bool fast, const B *w, const B *x, B *y, B *tmp, int rows, int k, int n) {
  if (!fast) return audio_mm(w, x, y, rows, k, n);
  return project4<false>((const unsigned *)(w + rows * k), x, y, (unsigned *)tmp, rows, k);
}

static int conv_mm(bool fast, const B *w, Work *d) {
  if (!fast) return audio_mm(w, d->u, d->delta, 768, hidden, 8);
  return project4<false>((const unsigned *)w, d->u, d->delta, (unsigned *)d->ctx, 768, hidden);
}

// Only verified target features persist in the draft cache. The temporary
// bidirectional block is overwritten by the next target projection.
extern "C" int df_run(const Model *m, Work *d, const B *taps, B *const *cache,
                       const int *pos, int cap, int n, const U *emb, const uint4 *head,
                       int *ids, float *s, int *tmp, const Request *r, Predictions *p, const unsigned *head4,
                       B *context) {
  // The target's unpack buffer is idle while the drafter updates its cache.
  B *k = context + n * hidden, *v = k + n * 1024;
  bool draft = !taps;
  bool fast = head4 != nullptr;
  if (draft) {
    prepare<<<1, 8, 0, stream>>>(r, ids);
    nb_embed(emb, ids, d->x, 8);
  } else {
    CHECK(context_mm(fast, m->fc, taps, context, d->a, hidden, 5 * hidden, n));
    spark::norm<<<n, 256, 0, stream>>>(context, m->ctx_norm, context, hidden);
  }
  for (int i = 0; i < 5; i++) {
    auto l = m->layers[i];
    B *input = context;
    if (draft) {
      spark::norm<<<8, 256, 0, stream>>>(d->x, l.in, d->u, hidden);
      CHECK(conv_mm(fast, l.attn_proj, d));
      convolve<<<dim3(12, 8), 256, 0, stream>>>(d->u, d->delta, l.attn_base, d->a, 0);
      input = d->a;
      CHECK(draft_mm(l.q, input, d->q, 6144, hidden, d));
      rotate<<<dim3(48, 8), 64, 0, stream>>>(d->q, l.qn, nullptr, nullptr, pos, cap);
    }
    B *scratch = draft ? d->ctx : d->a;
    CHECK(context_mm(fast, l.k, input, k, scratch, 1024, hidden, n));
    CHECK(context_mm(fast, l.v, input, v, scratch, 1024, hidden, n));
    rotate<<<dim3(8, n), 64, 0, stream>>>(k, l.kn, cache[i], v, pos, cap);
    if (!draft) continue;
    block_attention<true>(d->q, cache[i], d->b, d->parts, pos, cap);
    CHECK(draft_mm(l.o, d->b, d->u, hidden, 6144, d));
    convolve<<<dim3(12, 8), 256, 0, stream>>>(d->u, d->delta, l.attn_base, d->a, 1);
    spark::add<<<96, 256, 0, stream>>>(d->x, d->a);
    spark::norm<<<8, 256, 0, stream>>>(d->x, l.post, d->u, hidden);
    CHECK(conv_mm(fast, l.mlp_proj, d));
    convolve<<<dim3(12, 8), 256, 0, stream>>>(d->u, d->delta, l.mlp_base, d->q, 0);
    CHECK(draft_mm(l.gate, d->q, d->a, 10752, hidden, d));
    CHECK(draft_mm(l.up, d->q, d->b, 10752, hidden, d));
    silu(d->a, d->b, 8 * 10752);
    CHECK(draft_mm(l.down, d->a, d->u, hidden, 10752, d));
    convolve<<<dim3(12, 8), 256, 0, stream>>>(d->u, d->delta, l.mlp_base, d->a, 1);
    spark::add<<<96, 256, 0, stream>>>(d->x, d->a);
  }
  if (draft) {
    spark::norm<<<8, 256, 0, stream>>>(d->x, m->norm, d->u, hidden);
    CHECK(audio_mm(m->project, d->u, d->a, 256, hidden, 8));
    score_vocab(head, head4, d->u, s, tmp, 8, d, &d->active);
    walk<<<1, 512, 0, stream>>>(r, m->pred, m->succ, d->a, s, tmp, ids, p,
                               fast ? &d->active.step : nullptr);
  }
  return cudaPeekAtLastError();
}
} // namespace dflash

namespace lfm_dflash {
constexpr int vocab = 49152;

// Each draft row retains the original softmax mass of its top 16 tokens.
// The selector redistributes only that mass, conditional on the parent.
struct Selection {
  int candidates[15][32000];
  float mass[15], edge[15][16][16];
};

__global__ void coverage(const float *scores, Selection *sel) {
  int r = blockIdx.x, t = threadIdx.x;
  scores += r * vocab;
  const int *ids = sel->candidates[r] + shortlist_offset;
  float peak = scores[ids[0]], total = 0;
  for (int j = t; j < vocab; j += 256)
    total += expf(scores[j] - peak);
  total = sum(total);
  float kept = warp_sum(t < 16 ? expf(scores[ids[t]] - peak) : 0.f);
  if (!t) sel->mass[r] = logf(kept) - logf(total);
}

// Predecessors use target IDs. Successors and logits use compact draft IDs.
__global__ void transitions(const B *pred, const B *succ, const B *proj,
                            const float *scores, const int *map, const int *tokens,
                            Selection *sel) {
  int r = blockIdx.y, p = blockIdx.x, c = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (!r && p) return;
  int prev = r ? map[sel->candidates[r - 1][shortlist_offset + p]] : tokens[0];
  int next = sel->candidates[r][shortlist_offset + c];
  float dot = 0;
  for (int j = lane; j < 256; j += 32)
    dot += float(pred[prev * 256 + j]) * float(proj[r * 256 + j]) *
           float(succ[next * 256 + j]);
  dot = warp_sum(dot);
  __shared__ float logits[16];
  if (!lane) logits[c] = scores[r * vocab + next] + dot;
  __syncthreads();
  if (c) return;
  float a = logits[lane % 16], peak = a;
  for (int d = 8; d; d /= 2)
    peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
  float z = expf(a - peak);
  for (int d = 8; d; d /= 2)
    z += __shfl_xor_sync(~0u, z, d);
  if (lane < 16) sel->edge[r][p][lane] = a - peak - logf(z) + sel->mass[r];
}

// Lane c owns child c of every open parent. A path includes the node itself.
__global__ void expand(const Selection *sel, const int *map, int *tokens,
                       unsigned short *paths) {
  constexpr unsigned mask = 0xffff;
  int c = threadIdx.x;
  float frontier[15];
  frontier[0] = sel->edge[0][0][c];
  unsigned path = 1;
  for (int node = 1; node < 16; node++) {
    float best = frontier[0];
    int slot = c;
#pragma unroll
    for (int p = 1; p < 15; p++) {
      if (p < node && frontier[p] > best) {
        best = frontier[p];
        slot = p * 16 + c;
      }
    }
    for (int d = 8; d; d /= 2) {
      float other = __shfl_xor_sync(mask, best, d);
      int idx = __shfl_xor_sync(mask, slot, d);
      if (other > best || (other == best && idx < slot)) {
        best = other;
        slot = idx;
      }
    }
    int parent = slot / 16, child = slot % 16;
    unsigned ancestors = __shfl_sync(mask, path, parent);
    int depth = __popc(ancestors);
    if (c == node) {
      path = ancestors | (1u << node);
      tokens[node] = map[sel->candidates[depth - 1][shortlist_offset + child]];
    }
#pragma unroll
    for (int p = 0; p < 15; p++) {
      if (slot == p * 16 + c) frontier[p] = -INFINITY;
      if (p == node) frontier[p] = best + sel->edge[depth][child][c];
    }
  }
  paths[c] = path;
}

// Scores and selector projections start at the first prediction, after the anchor.
extern "C" int lfm_df_select(const float *scores, const B *proj, const B *pred,
                             const B *succ, const int *map, int *tokens,
                             unsigned short *paths, Selection *sel) {
  int *a = sel->candidates[0], *b = a + shortlist_offset;
  select_rows<<<dim3(48, 15), 128, 0, stream>>>(scores, nullptr, b, vocab, vocab);
  select_rows<<<dim3(6, 15), 128, 0, stream>>>(scores, b, a, 6144, vocab);
  select_rows<<<dim3(1, 15), 128, 0, stream>>>(scores, a, b, 768, vocab);
  coverage<<<15, 256, 0, stream>>>(scores, sel);
  transitions<<<dim3(16, 15), 512, 0, stream>>>(pred, succ, proj, scores, map, tokens, sel);
  expand<<<1, 16, 0, stream>>>(sel, map, tokens, paths);
  return cudaPeekAtLastError();
}
} // namespace lfm_dflash
