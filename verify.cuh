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
extern "C" void multihead(const U *w, const U *codes, const float *scale,
                          const B *x, float *s, int *tmp, int *id, int *pos,
                          int n) {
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

  int *a = tmp, *b = tmp + 16000;
  select_rows<<<dim3(125, n), 128, 0, stream>>>(s, nullptr, a, 128000);
  select_rows<<<dim3(16, n), 128, 0, stream>>>(s, a, b, 16000);
  select_rows<<<dim3(2, n), 128, 0, stream>>>(s, b, a, 2048);
  select_rows<<<dim3(1, n), 128, 0, stream>>>(s, a, b, 256);
  rescore<<<dim3(128, n), 256, 0, stream>>>(w, x, b, s);
  pickbest<<<n, 128, 0, stream>>>(s, b, id, pos, n);
}
