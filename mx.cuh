// cuBLASLt stores 32-value scales in swizzled 128 x 4 tiles.
__device__ int sfidx(int r, int b, int k) {
  return (r / 128 * (k / 128) + b / 4) * 512 + r % 32 * 16 +
         (r % 128) / 32 * 4 + b % 4;
}
__device__ int exponent(float x) {
  return x > 0 ? max(-126, __float2int_ru(log2f(x / 448.f))) : 0;
}
template <bool weight>
__global__ void packmx(const U *w, const B *x, U *y, U *s, int n, int k) {
  int j = (blockIdx.x * blockDim.x + threadIdx.x) * 8, r = j / k,
      b = j % k / 32, l = j % 32 / 8;
  if (r >= n)
    return;
  float v[8];
  if (weight) {
    float d = __half2float(((half *)(w + n * k / 2))[j / 32]);
    unsigned z = ((unsigned *)w)[j / 8];
#pragma unroll
    for (int h = 0; h < 8; h++)
      v[h] = float(B(d * (int((z >> (8 * (h % 4) + 4 * (h / 4))) & 15) - 8)));
  } else {
    uint4 z = ((uint4 *)x)[j / 8];
#pragma unroll
    for (int h = 0; h < 8; h++)
      v[h] = float(((B *)&z)[h]);
  }
  float a = 0;
#pragma unroll
  for (int h = 0; h < 8; h++)
    a = fmaxf(a, fabsf(v[h]));
  a = fmaxf(a, __shfl_xor_sync(~0u, a, 2));
  a = fmaxf(a, __shfl_xor_sync(~0u, a, 1));
  int e = exponent(a);
  float inv = exp2f(-e);
  if (!l)
    s[sfidx(r, b, k)] = e + 127;
  unsigned z[2] = {};
#pragma unroll
  for (int h = 0; h < 8; h += 2)
    z[h / 4] |=
        unsigned(__nv_cvt_float2_to_fp8x2(
            make_float2(v[h] * inv, v[h + 1] * inv), __NV_SATFINITE, __NV_E4M3))
        << (8 * (h % 4));
  if (weight) {
    ((unsigned *)y)[j / 32 * 8 + l] = z[0];
    ((unsigned *)y)[j / 32 * 8 + l + 4] = z[1];
  } else
    ((uint2 *)y)[j / 8] = make_uint2(z[0], z[1]);
}
// Reuse the BF16 expansion workspace. Even the largest pair of packed
// matrices (2048 weights and 1024 activations, K=7680) fits with scales.
static int mx(const U *w, const B *x, B *y, B *scratch, int n, int k, int m) {
  size_t bytes = size_t(m) * k * 33 / 32;
  U *weights = reinterpret_cast<U *>(scratch);
  U *input = weights + bytes;
  auto it = packed_weights.find(w);
  if (it == packed_weights.end()) {
    if (cache_mxfp8)
      CHECK(cudaMalloc(&weights, bytes));
    packmx<true><<<m * k / 2048, 256, 0, stream>>>(w, nullptr, weights,
                                                   weights + m * k, m, k);
    if (cache_mxfp8)
      packed_weights.emplace(w, weights);
  } else {
    weights = it->second;
  }
  U *ws = weights + m * k, *xs = input + n * k;
  packmx<false>
      <<<(n * k + 2047) / 2048, 256, 0, stream>>>(nullptr, x, input, xs, n, k);

  cublasLtMatmulDescOpaque_t desc = op;
  cublasLtMatrixLayoutOpaque_t a, b, c;
  auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
  float one = 1, zero = 0;
  if (cublasLtMatmulDescSetAttribute(&desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                                     &mode, sizeof(mode)) ||
      cublasLtMatmulDescSetAttribute(&desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                                     &mode, sizeof(mode)) ||
      cublasLtMatmulDescSetAttribute(
          &desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ws, sizeof(ws)) ||
      cublasLtMatmulDescSetAttribute(
          &desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &xs, sizeof(xs)) ||
      cublasLtMatrixLayoutInit(&a, CUDA_R_8F_E4M3, k, m, k) ||
      cublasLtMatrixLayoutInit(&b, CUDA_R_8F_E4M3, k, n, k) ||
      cublasLtMatrixLayoutInit(&c, CUDA_R_16BF, m, n, m) ||
      cublasLtMatmul(blas, &desc, &one, weights, &a, input, &b, &zero, y, &c, y,
                     &c, nullptr, nullptr, 0, stream))
    return -1;
  return cudaPeekAtLastError();
}
