// Each group covers eight positions. Both groups reuse the unpacked Q4 tile.
template <int K, int W, bool Fused, int Groups>
__device__ __forceinline__ void narrow_tile(const U *gate, const U *up,
                                            const B *x, B *y, int rows, int n) {
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4,
      t = lane % 4;
  // Pair the same eight channels of gate and up in one MMA tile.
  int row = blockIdx.x * (Fused ? 8 : 16) + g;
  float c[Groups][4] = {};
#pragma unroll (K == 7680 ? 4 : 2)
  for (int j = warp; j < K / 32; j += W) {
    unsigned a[2][4];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const U *w = Fused && h ? up : gate;
      const half *scale = (const half *)(w + rows * K / 2);
      int i = (row + (Fused ? 0 : h * 8)) * K / 32 + j;
      unsigned z = ((const unsigned *)w)[4 * i + t];
      float d = scale[i];
      if constexpr (K == 7680) {
        // Form 128 + nibble as FP32. The FP16 scale times 136 is exact in FP32.
        float bias = -136.f * d;
#pragma unroll
        for (int b = 0; b < 2; b++) {
          unsigned z0 = (z >> (4 * b)) & 0x0f0f0f0fu;
          float a0 = __uint_as_float(__byte_perm(z0, 0x43000000u, 0x7054));
          float a1 = __uint_as_float(__byte_perm(z0, 0x43000000u, 0x7154));
          float a2 = __uint_as_float(__byte_perm(z0, 0x43000000u, 0x7254));
          float a3 = __uint_as_float(__byte_perm(z0, 0x43000000u, 0x7354));
          a[b][h] = bf16x2(__fmaf_rn(d, a0, bias), __fmaf_rn(d, a1, bias));
          a[b][h + 2] = bf16x2(__fmaf_rn(d, a2, bias), __fmaf_rn(d, a3, bias));
        }
      } else {
#pragma unroll
        for (int b = 0; b < 2; b++)
          for (int u = 0; u < 2; u++) {
            unsigned v = z >> (4 * b + 16 * u);
            a[b][2 * u + h] =
                bf16x2(d * (int(v & 15) - 8), d * (int((v >> 8) & 15) - 8));
          }
      }
    }
#pragma unroll
    for (int p = 0; p < Groups; p++) {
      int pos = Groups == 1 ? g % n : g + 8 * p;
      const unsigned *f = (const unsigned *)(x + pos * K + j * 32 + t * 4);
      mma16816(c[p], a[0], f[0], f[1]);
      mma16816(c[p], a[1], f[8], f[9]);
    }
  }
  __shared__ float4 sums[Groups][W][32];
#pragma unroll
  for (int p = 0; p < Groups; p++)
    sums[p][warp][lane] = make_float4(c[p][0], c[p][1], c[p][2], c[p][3]);
  __syncthreads();
  if (warp < Groups) {
    float4 s = sums[warp][0][lane];
    for (int i = 1; i < W; i++) {
      auto v = sums[warp][i][lane];
      s.x += v.x;
      s.y += v.y;
      s.z += v.z;
      s.w += v.w;
    }
    y += 8 * warp * rows;
    if constexpr (Fused) {
      // Preserve the BF16 rounding of both projections and SiLU.
      if (2 * t < n) {
        float v = float(B(s.x));
        y[2 * t * rows + row] = B(v / (1 + expf(-v))) * B(s.z);
      }
      if (2 * t + 1 < n) {
        float v = float(B(s.y));
        y[(2 * t + 1) * rows + row] = B(v / (1 + expf(-v))) * B(s.w);
      }
    } else {
      if (2 * t < n) {
        y[2 * t * rows + row] = B(s.x);
        y[2 * t * rows + row + 8] = B(s.z);
      }
      if (2 * t + 1 < n) {
        y[(2 * t + 1) * rows + row] = B(s.y);
        y[(2 * t + 1) * rows + row + 8] = B(s.w);
      }
    }
  }
}

template <int K, int Groups>
__global__ void narrow(const U *w, const B *x, B *y, int rows, int n) {
  narrow_tile<K, 8, false, Groups>(w, nullptr, x, y, rows, n);
}

template <int Groups>
__global__ void gate_up(const U *gate, const U *up, const B *x, B *y, int rows,
                        int n) {
  narrow_tile<2048, 8, true, Groups>(gate, up, x, y, rows, n);
}

extern "C" bool fused_ff(const U *gate, const U *up, const B *x, B *out, int n) {
  if (!narrow_verify(n))
    return false;
  auto kernel = n == 16 ? gate_up<2> : gate_up<1>;
  kernel<<<7680 / 8, 256, 0, stream>>>(gate, up, x, out, 7680, n);
  return true;
}

// Reuse each activation across two output rows while preserving the
// single-token reduction order.
template <int N, int K> __global__ void prep_f(const B *x, float4 *y) {
  int j = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
  if (j >= K / 8)
    return;
  int i = j / 4 * 32 + j % 4 * 4;
  for (int b = 0; b < 2; b++) {
    const B *z = x + t * K + i + 16 * b;
    y[(t * 2 + b) * (K / 8) + j] =
        make_float4(float(z[0]), float(z[1]), float(z[2]), float(z[3]));
  }
}
template <int N, int K, int R = 2>
__global__ void fastq(const U *w, const float4 *fx, B *y, int rows) {
  int lane = threadIdx.x % 32, row = (blockIdx.x * 4 + threadIdx.x / 32) * R;
  const half *scales = (const half *)(w + rows * (K / 2));
  float acc[R][N] = {};
#pragma unroll 1
  for (int j = lane; j < K / 8; j += 32) {
    float a[R][4], b[R][4];
#pragma unroll
    for (int h = 0; h < R; h++) {
      int off = (row + h) * (K / 8) + j;
      float d = __half2float(scales[off / 4]);
      unsigned q = ((const unsigned *)w)[off];
#pragma unroll
      for (int t = 0; t < 4; t++) {
        float u =
            __uint_as_float(0x4b000000u | ((q >> (8 * t)) & 15)) - 8388616.f;
        float v = __uint_as_float(0x4b000000u | ((q >> (8 * t + 4)) & 15)) -
                  8388616.f;
        a[h][t] = float(B(__fmul_rn(d, u)));
        b[h][t] = float(B(__fmul_rn(d, v)));
      }
    }
#pragma unroll
    for (int r = 0; r < N; r++) {
      float u[4], v[4];
      {
        *(float4 *)u = fx[2 * r * (K / 8) + j];
        *(float4 *)v = fx[(2 * r + 1) * (K / 8) + j];
      }
#pragma unroll
      for (int h = 0; h < R; h++)
#pragma unroll
        for (int t = 0; t < 4; t++)
          acc[h][r] += a[h][t] * u[t] + b[h][t] * v[t];
    }
  }
  for (int h = 0; h < R; h++)
    for (int r = 0; r < N; r++) {
      float v = warp_sum(acc[h][r]);
      if (!lane)
        y[r * rows + row + h] = B(v);
    }
}

template <int N, int K>
void launchq(const U *w, const B *x, B *y, int rows, B *tmp) {
  auto f = (float4 *)tmp;
  prep_f<N, K><<<dim3((K / 8 + 255) / 256, N), 256, 0, stream>>>(x, f);
  fastq<N, K><<<rows / 8, 128, 0, stream>>>(w, f, y, rows);
}

template <int N>
__global__ void rank_block(const U *w, const float *scale, const B *x,
                           float *out) {
  int row = (blockIdx.x * 4 + threadIdx.x / 32) * 4;
  float v[4][N] = {};
#pragma unroll 2
  for (int j = threadIdx.x % 32; j < 512; j += 32) {
    unsigned q[4];
#pragma unroll
    for (int h = 0; h < 4; h++)
      q[h] = w[(row + h) * 512 + j];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float f[N];
#pragma unroll
      for (int t = 0; t < N; t++)
        f[t] = x[t * 2048 + j + 512 * i];
#pragma unroll
      for (int h = 0; h < 4; h++) {
        unsigned code = (q[h] >> (2 * i)) & 3;
        float level = __uint_as_float(0x4b000000u | (code << 1)) - 8388611.f;
#pragma unroll
        for (int t = 0; t < N; t++)
          v[h][t] += f[t] * level;
      }
    }
  }
  for (int h = 0; h < 4; h++)
    for (int t = 0; t < N; t++) {
      float r = warp_sum(v[h][t]);
      if (!(threadIdx.x % 32))
        out[t * 128000 + row + h] = r * scale[row + h];
    }
}

__global__ void pickbest(const float *s, const int *ids, int *id, int *pos,
                         int n) {
  int r = blockIdx.x, j = threadIdx.x;
  s += r * 128000;
  ids += r * 32000;
  __shared__ int ix[128];
  ix[j] = j;
  for (int d = 64; d; d /= 2) {
    __syncthreads();
    if (j < d) {
      int a = ix[j], b = ix[j + d];
      if (s[b] > s[a] || (s[b] == s[a] && ids[b] < ids[a]))
        ix[j] = b;
    }
  }
  if (!j) {
    id[r] = ids[ix[0]];
    if (!r)
      *pos += n;
  }
}
// Share the decoded vocabulary tile across groups of eight positions.
template <int Groups>
__global__ void rank_mma(const U *codes, const float *scale, const B *x,
                         float *s, int n) {
  constexpr int W = 4;
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4,
      t = lane % 4, row = blockIdx.x * 16 + g;
  float c[Groups][4] = {};
  for (int j = warp * 16; j < 512; j += 16 * W) {
    unsigned short q[4];
    for (int h = 0; h < 2; h++)
      for (int u = 0; u < 2; u++)
        q[h + 2 * u] = *(const unsigned short *)(codes + (row + h * 8) * 512 +
                                                 j + 2 * t + 8 * u);
#pragma unroll
    for (int p = 0; p < 4; p++) {
      unsigned a[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        unsigned z = q[i] >> (2 * p);
        // Each two-bit code selects the BF16 bytes of -3, -1, 1 or 3.
        a[i] =
            __byte_perm(0xbf80c040u, 0x40403f80u, 0x1010 + (z & 0x303) * 0x22);
      }
#pragma unroll
      for (int i = 0; i < Groups; i++) {
        int pos = Groups == 1 ? g % n : g + 8 * i;
        auto f = (const unsigned *)(x + pos * 2048 + p * 512 + j + 2 * t);
        mma16816(c[i], a, f[0], f[4]);
      }
    }
  }
  __shared__ float4 sums[Groups][W][32];
#pragma unroll
  for (int i = 0; i < Groups; i++)
    sums[i][warp][lane] = make_float4(c[i][0], c[i][1], c[i][2], c[i][3]);
  __syncthreads();
  if (warp < Groups) {
    s += 8 * warp * 128000;
    float4 v = sums[warp][0][lane];
    for (int i = 1; i < W; i++) {
      auto u = sums[warp][i][lane];
      v.x += u.x;
      v.y += u.y;
      v.z += u.z;
      v.w += u.w;
    }
    if (2 * t < n) {
      s[2 * t * 128000 + row] = v.x * scale[row];
      s[2 * t * 128000 + row + 8] = v.z * scale[row + 8];
    }
    if (2 * t + 1 < n) {
      s[(2 * t + 1) * 128000 + row] = v.y * scale[row];
      s[(2 * t + 1) * 128000 + row + 8] = v.w * scale[row + 8];
    }
  }
}

// Use a coarse histogram only to discard scores below the winning bin.
// Stable compaction keeps the original order of ties for the exact sort.
__global__ void top_rows(const float *score, const int *in, int *out, int n) {
  using Small = cub::BlockRadixSort<float, 128, 2, int>;
  using Large = cub::BlockRadixSort<float, 128, 8, int>;
  using Scan = cub::BlockScan<int, 128, cub::BLOCK_SCAN_WARP_SCANS>;
  __shared__ union {
    Small::TempStorage small;
    Large::TempStorage large;
    Scan::TempStorage scan;
  } tmp;
  __shared__ int hist[128], last, count, ids[256];
  __shared__ float vals[256];
  int t = threadIdx.x;
  score += blockIdx.y * 128000;
  if (in)
    in += blockIdx.y * 32000;
  out += blockIdx.y * 32000 + blockIdx.x * 128;
  hist[t] = 0;
  __syncthreads();
  float key[8];
  int id[8], bin[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int r = blockIdx.x * 1024 + t * 8 + j;
    id[j] = r < n ? (in ? in[r] : r) : 0;
    key[j] = r < n ? score[id[j]] : -INFINITY;
    // Sixteen bins per power of two, with outliers in the edge bins.
    bin[j] = max(0, min(127, (__float_as_int(key[j]) >> 19) - 124 * 16));
    atomicAdd(&hist[bin[j]], 1);
  }
  __syncthreads();
  int h = hist[127 - t], before;
  Scan(tmp.scan).ExclusiveSum(h, before);
  if (before < 128 && before + h >= 128) {
    last = 127 - t;
    count = before + h;
  }
  __syncthreads();
  if (count > 256) {
    Large(tmp.large).SortDescendingBlockedToStriped(key, id);
    out[t] = id[0];
    return;
  }
  int keep = 0, base;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    keep += bin[j] >= last;
  Scan(tmp.scan).ExclusiveSum(keep, base);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (bin[j] >= last) {
      ids[base] = id[j];
      vals[base++] = key[j];
    }
  }
  __syncthreads();
  float x[2];
  int ix[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int i = t * 2 + j;
    x[j] = i < count ? vals[i] : -INFINITY;
    ix[j] = i < count ? ids[i] : 0;
  }
  Small(tmp.small).SortDescendingBlockedToStriped(x, ix);
  out[t] = ix[0];
}

extern "C" void multihead(const U *w, const U *codes, const float *scale,
                          const B *x, float *s, int *tmp, int *id, int *pos,
                          int n) {
  if (fast_verify) {
    auto kernel = n == 16 ? rank_mma<2> : rank_mma<1>;
    kernel<<<8000, 128, 0, stream>>>(codes, scale, x, s, n);
  } else {
    switch (n) {
    case 2:
      rank_block<2><<<8000, 128, 0, stream>>>(codes, scale, x, s);
      break;
    case 3:
      rank_block<3><<<8000, 128, 0, stream>>>(codes, scale, x, s);
      break;
    case 4:
      rank_block<4><<<8000, 128, 0, stream>>>(codes, scale, x, s);
      break;
    case 5:
      rank_block<5><<<8000, 128, 0, stream>>>(codes, scale, x, s);
      break;
    case 6:
      rank_block<6><<<8000, 128, 0, stream>>>(codes, scale, x, s);
      break;
    case 7:
      rank_block<7><<<8000, 128, 0, stream>>>(codes, scale, x, s);
      break;
    case 8:
      rank_block<8><<<8000, 128, 0, stream>>>(codes, scale, x, s);
      break;
    }
  }

  int *a = tmp, *b = tmp + 16000;
  top_rows<<<dim3(125, n), 128, 0, stream>>>(s, nullptr, a, 128000);
  top_rows<<<dim3(16, n), 128, 0, stream>>>(s, a, b, 16000);
  top_rows<<<dim3(2, n), 128, 0, stream>>>(s, b, a, 2048);
  top_rows<<<dim3(1, n), 128, 0, stream>>>(s, a, b, 256);
  rescore<<<dim3(128, n), 256, 0, stream>>>(w, x, b, s);
  pickbest<<<n, 128, 0, stream>>>(s, b, id, pos, n);
}
