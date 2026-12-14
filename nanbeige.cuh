// Nanbeige4.3-3B uses mixed Q6_K/Q8_0 weights and ungated 48:8 attention.
namespace nanbeige {
constexpr int hidden = 3072, vocab = 166144;

__device__ B q8(const U *w, int i) {
  const U *b = w + (i / 32) * 34;
  return B(__half2float(*reinterpret_cast<const half *>(b)) *
           int(reinterpret_cast<const signed char *>(b + 2)[i % 32]));
}

__global__ void embeddings(const U *w, const int *ids, B *x) {
  int j = blockIdx.x * 256 + threadIdx.x;
  x[blockIdx.y * hidden + j] = q8(w, ids[blockIdx.y] * hidden + j);
}

template <bool six>
__global__ void unpack(const U *w, B *dst) {
  int i = blockIdx.x * 256 + threadIdx.x;
  dst[i] = six ? q6(w, i) : q8(w, i);
}

// Decode from the packed weights directly. One warp shares a Q6 half-block.
template <bool six, typename Out>
__global__ void matvec(const U *w, const B *x, Out *y, int k) {
  int row = blockIdx.x, t = threadIdx.x;
  float acc = 0;
  if constexpr (six) {
    w += row * (k / 256 * 210);
    int l = t % 32;
    for (int h = t / 32; h < k / 128; h += 4) {
      const U *b = w + (h / 2) * 210;
      const U *lo = b + (h % 2) * 64 + l;
      int low[2] = {lo[0], lo[32]}, high = b[128 + (h % 2) * 32 + l];
      const auto *scales = reinterpret_cast<const signed char *>(b + 192) + (h % 2) * 8;
      float d = __half2float(*reinterpret_cast<const half *>(b + 208));
#pragma unroll
      for (int g = 0; g < 4; g++) {
        int q = ((low[g % 2] >> (4 * (g / 2))) & 15) | (((high >> (2 * g)) & 3) << 4);
        B weight = B(d * scales[2 * g + l / 16] * (q - 32));
        acc += float(x[h * 128 + g * 32 + l]) * float(weight);
      }
    }
  } else {
    w += row * (k / 32 * 34);
    for (int j = t; j < k; j += 128)
      acc += float(x[j]) * float(q8(w, j));
  }
  acc = sum(acc);
  if (!t) y[row] = Out(acc);
}

__global__ void norm(B *x, const B *__restrict__ add, const float *__restrict__ w, B *out) {
  int base = blockIdx.x * hidden;
  // Keep the residual in registers. The final norm writes back into x.
  B values[hidden / 256];
  float a = 0;
  for (int i = 0; i < hidden / 256; i++) {
    int j = base + threadIdx.x + 256 * i;
    B v = x[j];
    if (add) {
      v += add[j];
      x[j] = v;
    }
    values[i] = v;
    a += float(v) * float(v);
  }
  float scale = rsqrtf(sum(a) / hidden + 1e-5f);
  for (int i = 0; i < hidden / 256; i++) {
    int j = threadIdx.x + 256 * i;
    out[base + j] = B(float(values[i]) * scale) * B(w[j]);
  }
}

// In the official GGUF the two halves of each rotary pair are interleaved.
__global__ void rope(B *q, const B *k, const B *v, B *kv, const int *pos, int cap) {
  int t = blockIdx.y, h = blockIdx.x, j = threadIdx.x, p = *pos + t;
  B *query = q + t * 6144;
  const B *src = h < 48 ? query + h * 128 : k + t * 1024 + (h - 48) * 128;
  B *dst = h < 48 ? query + h * 128 : kv + p * 1024 + (h - 48) * 128;
  float theta = p * powf(120000000.f, -j / 64.f);
  B c = B(cosf(theta)), s = B(sinf(theta));
  B a = src[2 * j], b = src[2 * j + 1];
  dst[2 * j] = a * c - b * s;
  dst[2 * j + 1] = b * c + a * s;
  if (h >= 48) {
    int col = t * 1024 + (h - 48) * 128 + 2 * j;
    dst[cap * 1024 + 2 * j] = v[col];
    dst[cap * 1024 + 2 * j + 1] = v[col + 1];
  }
}

__global__ void gather(const float *scores, const int *ids, float *out) {
  out[threadIdx.x] = scores[ids[threadIdx.x]];
}

extern "C" void nb_embed(const U *w, const int *ids, B *x, int n) {
  embeddings<<<dim3(hidden / 256, n), 256, 0, stream>>>(w, ids, x);
}
extern "C" void nb_norm(B *x, const B *add, const float *w, B *y, int n) {
  norm<<<n, 256, 0, stream>>>(x, add, w, y);
}
extern "C" int nb_linear(const U *w, int type, const B *x, B *y, B *tmp,
                         int rows, int k, int n) {
  if (n == 1) {
    if (type == 14)
      matvec<true><<<rows, 128, 0, stream>>>(w, x, y, k);
    else
      matvec<false><<<rows, 128, 0, stream>>>(w, x, y, k);
    return 0;
  }
  if (type == 14)
    unpack<true><<<rows * k / 256, 256, 0, stream>>>(w, tmp);
  else
    unpack<false><<<rows * k / 256, 256, 0, stream>>>(w, tmp);
  return audio_mm(tmp, x, y, rows, k, n);
}
// One warp merges the 16 partials for a single position and query head.
__global__ void merge16(const float *parts, B *out) {
  int head = blockIdx.x, lane = threadIdx.x;
  const float *base = parts + head * 16 * 130;
  float m = lane < 16 ? base[lane * 130 + 128] : -INFINITY;
  float peak = m;
#pragma unroll
  for (int d = 8; d; d /= 2)
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
  float weight = lane < 16 ? __expf(m - peak) : 0.f;
  float z = warp_sum(lane < 16 ? weight * base[lane * 130 + 129] : 0.f);
  float acc[4] = {};
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    float w = __shfl_sync(0xffffffff, weight, i);
    for (int j = 0; j < 4; ++j)
      acc[j] += w * base[i * 130 + lane + 32 * j];
  }
  for (int j = 0; j < 4; ++j)
    out[head * 128 + lane + 32 * j] = B(acc[j] / z);
}

template <bool full>
static void block_attention(const B *q, const B *kv, B *out, float *parts,
                            const int *pos, int cap) {
  // Three warps share the same KV tile across all six query heads.
  constexpr int splits = 16;
  text_flash<32, full, 48, 8, false><<<dim3(8, 1, splits), 96, 0, stream>>>(
      q, kv, nullptr, pos, false, nullptr, 8, cap, parts);
  merge16<<<48 * 8, 32, 0, stream>>>(parts, out);
}
extern "C" void nb_attention(B *q, const B *k, const B *v, B *kv, B *y,
                             float *parts, const int *pos, int cap, int n) {
  rope<<<dim3(56, n), 64, 0, stream>>>(q, k, v, kv, pos, cap);
  if (n == 8) {
    block_attention<false>(q, kv, y, parts, pos, cap);
  } else if (n > 1) {
    text_flash<64, false, 48, 8, false><<<dim3((n + 63) / 64, 48), 128, 0, stream>>>(
        q, kv, nullptr, pos, false, y, n, cap);
  } else {
    constexpr int splits = 64;
    attend<6, false, 48, 8><<<dim3(2, 1, splits), 128, 0, stream>>>(
        q, kv, parts, pos, cap, false, splits);
    merge<48, false><<<48, 256, 0, stream>>>(parts, nullptr, y, splits);
  }
}
static void shortlist(float *s, int *tmp, int n) {
  constexpr int tiles = (vocab + 1023) / 1024;
  int *b = tmp + tiles * 128;
  select_rows<<<dim3(tiles, n), 128, 0, stream>>>(s, nullptr, tmp, vocab, vocab);
  select_rows<<<dim3(21, n), 128, 0, stream>>>(s, tmp, b, tiles * 128, vocab);
  select_rows<<<dim3(3, n), 128, 0, stream>>>(s, b, tmp, 21 * 128, vocab);
  select_rows<<<dim3(1, n), 128, 0, stream>>>(s, tmp, tmp + shortlist_offset, 3 * 128, vocab);
}
extern "C" void nb_head(const U *w, const B *x, float *s, int *tmp) {
  matvec<false><<<vocab, 128, 0, stream>>>(w, x, s, hidden);
  shortlist(s, tmp, 1);
  gather<<<1, 128, 0, stream>>>(s, tmp + shortlist_offset, s + vocab);
}
} // namespace nanbeige
