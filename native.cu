// LFM3-1.7B QAD. Rust owns weights, buffers, graph lifetime and scheduling.
#include <cstdio>
#include <cuda_fp8.h>
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
#include <cuda_fp4.h>
#endif
#include <cstdlib>
#include <cstring>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <map>
#include <optional>
using B = __nv_bfloat16;
using U = unsigned char;
// Set once when the optional draft model loads.
static bool fast_verify = false, fast_draft = false, nvfp4 = false;
static bool tree_verify = false;
static bool narrow_verify(int n) {
  // Keep the same rounding when a fork changes the next verification width.
  return fast_verify && (n == 16 || (n <= 8 && n >= (tree_verify ? 2 : 3)));
}
static cudaStream_t stream;
static cublasLtHandle_t blas;
static cublasLtMatmulDescOpaque_t op;
static cudaGraph_t graph;
static bool mxfp8 = false, cache_mxfp8 = false;
static std::map<const void *, U *> packed_weights;
#define CHECK(x)                                                               \
  do {                                                                         \
    auto e = (x);                                                              \
    if (e != cudaSuccess)                                                      \
      return int(e);                                                           \
  } while (0)
extern "C" int init() {
  int device;
  cudaDeviceProp gpu;
  CHECK(cudaGetDevice(&device));
  CHECK(cudaGetDeviceProperties(&gpu, device));
  fprintf(stderr, "LFM3 GPU %s, SM %d%d, %d SMs\n", gpu.name, gpu.major,
          gpu.minor, gpu.multiProcessorCount);
  if (gpu.major < 8)
    return cudaErrorNotSupported;
  const char *mode = std::getenv("LFM3_PREFILL");
  if (!mode)
    mode = "bf16";
  cache_mxfp8 = !strcmp(mode, "mxfp8-cached");
  mxfp8 = cache_mxfp8 || !strcmp(mode, "mxfp8");
  if (!mxfp8 && strcmp(mode, "bf16")) {
    fprintf(stderr, "LFM3_PREFILL expects bf16, mxfp8 or mxfp8-cached\n");
    return cudaErrorInvalidValue;
  }
  if (mxfp8 && (CUDART_VERSION < 12080 || (gpu.major != 10 && gpu.major != 12))) {
    fprintf(stderr, "MXFP8 requires Blackwell and a CUDA 12.8+ build\n");
    return cudaErrorNotSupported;
  }
  fprintf(stderr, "LFM3 prefill %s\n", mode);
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  auto transpose = CUBLAS_OP_T;
  if (cublasLtCreate(&blas) ||
      cublasLtMatmulDescInit(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) ||
      cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_TRANSA,
                                     &transpose, sizeof(transpose)))
    return -1;
  return 0;
}
// Map equal prefixes of the K and V planes. Each page is independently
// releasable and the virtual addresses captured by the graph never move.
static CUmemAllocationProp device_prop() {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  cudaGetDevice(&prop.location.id);
  return prop;
}
extern "C" int reserve_kv(void **ptr, size_t bytes, size_t page) {
  auto prop = device_prop();
  size_t granularity;
  if (cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM)
      || page % granularity)
    return cudaErrorNotSupported;
  CUdeviceptr p;
  if (cuMemAddressReserve(&p, bytes, 0, 0, 0)) return cudaErrorMemoryAllocation;
  *ptr = reinterpret_cast<void *>(p);
  return 0;
}
extern "C" int map_kv(void *addr, size_t bytes) {
  auto p = reinterpret_cast<CUdeviceptr>(addr);
  auto prop = device_prop();
  CUmemGenericAllocationHandle handle;
  if (cuMemCreate(&handle, bytes, &prop, 0)) return cudaErrorMemoryAllocation;
  auto err = cuMemMap(p, bytes, 0, handle, 0);
  cuMemRelease(handle);
  if (err) return cudaErrorMemoryAllocation;
  CUmemAccessDesc access{prop.location, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
  if (cuMemSetAccess(p, bytes, &access, 1)) {
    cuMemUnmap(p, bytes);
    return cudaErrorMemoryAllocation;
  }
  return 0;
}
extern "C" int unmap_kv(void *addr, size_t bytes) {
  return cuMemUnmap(reinterpret_cast<CUdeviceptr>(addr), bytes) ? cudaErrorInvalidValue : 0;
}
extern "C" void free_kv(void *addr, size_t bytes) {
  cuMemAddressFree(reinterpret_cast<CUdeviceptr>(addr), bytes);
}
extern "C" int alloc(void **p, size_t n) {
  CHECK(cudaMalloc(p, n));
  return 0;
}
extern "C" void release(void *p) {
  auto it = packed_weights.find(p);
  if (it != packed_weights.end()) {
    cudaFree(it->second);
    packed_weights.erase(it);
  }
  cudaFree(p);
}
extern "C" int upload(void *p, const void *src, size_t n) {
  CHECK(cudaMemcpyAsync(p, src, n, cudaMemcpyHostToDevice, stream));
  return cudaStreamSynchronize(stream);
}
extern "C" int copy_state(void *dst, const void *src, size_t n) {
  return cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, stream);
}
extern "C" int clear(void *p, size_t n) {
  return cudaMemsetAsync(p, 0, n, stream);
}
extern "C" int read_id(int *src, int *out) {
  CHECK(cudaMemcpyAsync(out, src, 4, cudaMemcpyDeviceToHost, stream));
  return cudaStreamSynchronize(stream);
}
extern "C" int begin_graph() {
  return cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
}
extern "C" int end_graph(cudaGraphExec_t *out) {
  CHECK(cudaStreamEndCapture(stream, &graph));
  auto e = cudaGraphInstantiate(out, graph, 0);
  cudaGraphDestroy(graph);
  return e;
}
extern "C" int replay(cudaGraphExec_t g) { return cudaGraphLaunch(g, stream); }
extern "C" void drop_graph(cudaGraphExec_t g) { cudaGraphExecDestroy(g); }
extern "C" const char *error_text(int e) {
  return e < 0 ? "cuBLAS failure" : cudaGetErrorString(cudaError_t(e));
}

__device__ float warp_sum(float x) {
  for (int d = 16; d; d /= 2)
    x += __shfl_xor_sync(~0u, x, d);
  return x;
}
__device__ float sum(float x) {
  __shared__ float s[32];
  int t = threadIdx.x;
  x = warp_sum(x);
  if (!(t % 32))
    s[t / 32] = x;
  __syncthreads();
  x = warp_sum(t % 32 < blockDim.x / 32 ? s[t % 32] : 0.f);
  __syncthreads();
  return x;
}
// Keep the same reduction order and BF16 rounding across both normalizations.
__device__ void normalize(B (&v)[8], const float *w) {
  float a = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    a += float(v[j]) * float(v[j]);
  float inv = rsqrtf(sum(a) / 2048 + 1e-5f);
#pragma unroll
  for (int j = 0; j < 8; ++j)
    v[j] = B(float(v[j]) * inv) * B(w[threadIdx.x + 256 * j]);
}
template <bool Add, bool Next>
__global__ void norm_kernel(B *x, const float *w, B *y, const float *next) {
  int i = blockIdx.x * 2048 + threadIdx.x;
  B v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    v[j] = x[i + 256 * j];
  normalize(v, w);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int k = i + 256 * j;
    if (Add)
      v[j] = y[k] + v[j];
    y[k] = v[j];
  }
  if (Next) {
    normalize(v, next);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      x[i + 256 * j] = v[j];
  }
}
extern "C" void rms_norm(B *x, const float *w, B *y, int n, int add) {
  if (add)
    norm_kernel<true, false><<<n, 256, 0, stream>>>(x, w, y, nullptr);
  else
    norm_kernel<false, false><<<n, 256, 0, stream>>>(x, w, y, nullptr);
}
extern "C" void residual_norm(B *x, const float *w, B *residual,
                              const float *next, int n) {
  norm_kernel<true, true><<<n, 256, 0, stream>>>(x, w, residual, next);
}
__device__ B q6(const U *row, int j) {
  const U *b = row + 210 * (j / 256);
  int k = j % 256, h = k / 128, g = k / 32 % 4, l = k % 32;
  int lo = (b[h * 64 + (g % 2) * 32 + l] >> (g / 2 * 4)) & 15;
  int hi = (b[128 + h * 32 + l] >> (2 * g)) & 3;
  float d = __half2float(*reinterpret_cast<const half *>(b + 208));
  return B(d * int(reinterpret_cast<const signed char *>(b)[192 + k / 16]) *
           ((lo + 16 * hi) - 32));
}
__global__ void get_rows(const U *w, const int *ids, B *y) {
  int i = blockIdx.x, j = threadIdx.x + 256 * blockIdx.y;
  y[i * 2048 + j] = q6(w + ids[i] * 1680, j);
}
extern "C" void embed(const U *w, const int *ids, B *y, int n) {
  get_rows<<<dim3(n, 8), 256, 0, stream>>>(w, ids, y);
}
struct SpeechCodes { int id[12]; };
__global__ void sum_speech(const B *table, SpeechCodes codes, B *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float sum = 0;
  for (int b = 0; b < 12; ++b)
    sum += float(table[(b * 2017 + codes.id[b]) * 2048 + i]);
  out[i] = B(sum);
}
extern "C" void embed_speech(const B *table, const long long *ids, B *out) {
  SpeechCodes codes;
  for (int b = 0; b < 12; ++b) codes.id[b] = int(ids[b]);
  sum_speech<<<8, 256, 0, stream>>>(table, codes, out);
}
// Fit the same four-level INT2 ranking table as the original QAD server.
// Only 128 selected rows are read from the GPU Q6_K vocabulary per token.
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
__global__ void pack(const U *w, U *codes, float *scale) {
  int t = threadIdx.x, r = blockIdx.x;
  float v[8], ss = 0;
  for (int i = 0; i < 8; i++) {
    v[i] = float(q6(w + r * 1680, t + 256 * i));
    ss += v[i] * v[i];
  }
  float d = fmaxf(sqrtf(sum(ss) / 2048), 1e-12f) * .5f;
  int q[8];
  for (int iter = 0; iter < 3; iter++) {
    float a = 0, b = 0;
    for (int i = 0; i < 8; i++) {
      q[i] = max(0, min(3, __float2int_rn((v[i] / d + 3) * .5f)));
      float l = 2 * q[i] - 3;
      a += v[i] * l;
      b += l * l;
    }
    float sa = sum(a), sb = sum(b);
    d = fmaxf(sa / sb, 1e-12f);
  }
  if (!t)
    scale[r] = d;
  for (int i = 0; i < 2; i++)
    codes[r * 512 + t + i * 256] =
        q[i] | q[i + 2] << 2 | q[i + 4] << 4 | q[i + 6] << 6;
}
extern "C" int pack_vocabulary(const U *vocab, U *codes, float *scale) {
  pack<<<128000, 256, 0, stream>>>(vocab, codes, scale);
  return cudaStreamSynchronize(stream);
}
__global__ void rank_rows(const U *w, const float *scale, const B *x,
                          float *out) {
  // Share each activation across four vocabulary rows in the same warp.
  int row = (blockIdx.x * 4 + threadIdx.x / 32) * 4;
  float v[4] = {};
#pragma unroll 4
  for (int j = threadIdx.x % 32; j < 512; j += 32) {
    unsigned q[4];
#pragma unroll
    for (int h = 0; h < 4; ++h)
      q[h] = w[(row + h) * 512 + j];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float f = x[j + 512 * i];
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        // At 2^23 the FP32 spacing is one. Insert twice the code and
        // subtract 2^23 + 3 to recover exactly -3, -1, 1 or 3.
        unsigned code = (q[h] >> (2 * i)) & 3;
        float level = __uint_as_float(0x4b000000u | (code << 1)) - 8388611.f;
        v[h] += f * level;
      }
    }
  }
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    float score = warp_sum(v[h]);
    if (!(threadIdx.x % 32))
      out[row + h] = score * scale[row + h];
  }
}
// Each group contributes its best 128. No global winner can be discarded.
__global__ void select_rows(const float *score, const int *in, int *out,
                            int n, int stride = 128000) {
  score += blockIdx.y * stride;
  if (in)
    in += blockIdx.y * 32000;
  out += blockIdx.y * 32000;
  using Sort = cub::BlockRadixSort<float, 128, 8, int>;
  __shared__ typename Sort::TempStorage temp;
  float keys[8];
  int ids[8];
  for (int i = 0; i < 8; i++) {
    int j = blockIdx.x * 1024 + threadIdx.x * 8 + i;
    ids[i] = j < n ? (in ? in[j] : j) : 0;
    keys[i] = j < n ? score[ids[i]] : -INFINITY;
  }
  Sort(temp).SortDescendingBlockedToStriped(keys, ids);
  out[blockIdx.x * 128 + threadIdx.x] = ids[0];
}
__global__ void rescore(const U *w, const B *x, const int *ids, float *out) {
  ids += blockIdx.y * 32000;
  x += blockIdx.y * 2048;
  out += blockIdx.y * 128000;
  int r = blockIdx.x;
  // Load each selected row once before unpacking its Q6 blocks.
  __shared__ uint4 row[105];
  if (threadIdx.x < 105)
    row[threadIdx.x] =
        reinterpret_cast<const uint4 *>(w)[ids[r] * 105 + threadIdx.x];
  __syncthreads();
  float v = 0;
  for (int j = threadIdx.x; j < 2048; j += 256)
    v += float(x[j]) * float(q6(reinterpret_cast<const U *>(row), j));
  v = sum(v);
  if (!threadIdx.x)
    out[r] = float(B(v));
}
__global__ void best(const float *s, const int *ids, int *id, int *pos, int n) {
  int k = 0;
  for (int i = 1; i < 128; i++)
    if (s[i] > s[k] || (s[i] == s[k] && ids[i] < ids[k]))
      k = i;
  *id = ids[k];
  *pos += n;
}
constexpr int shortlist_offset = 16000;
__global__ void remember_tokens(const int *ids, int n, int *seen) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) atomicExch(seen + ids[i], 1);
}
extern "C" void remember(const int *ids, int n, int *seen) {
  remember_tokens<<<(n+255)/256,256,0,stream>>>(ids,n,seen);
}
// Sample from the same Q6-rescored shortlist as greedy decoding.
struct TextDraws { float values[8]; };
__global__ void sample_text_kernel(const float *scores, const int *ids, int *out,
                                   const int *seen, float penalty, float temp,
                                   int k, float p, float min_p, TextDraws draws, const int *proposals,
                                   bool branch) {
  int row = blockIdx.x;
  bool sibling = branch && row + 1 == gridDim.x;
  scores += row * 128000;
  ids += row * 32000;
  out += row;
  using Sort = cub::BlockRadixSort<float,128,1,int>;
  __shared__ Sort::TempStorage tmp;
  __shared__ float best;
  __shared__ float prob[128];
  __shared__ int tokens[128];
  int t = threadIdx.x, id[1] = {ids[t]};
  float x = scores[t];
  if (seen) {
    // Row zero consumes the committed anchor. Later rows also see the
    // proposed prefix, which is valid only while all earlier tokens match.
    bool repeated = seen[id[0]];
    for (int j = sibling ? row : 1; j <= row; ++j) repeated |= proposals[j] == id[0];
    if (repeated) x = x < 0 ? x * penalty : x / penalty;
  }
  float key[1] = {x};
  Sort(tmp).SortDescending(key,id);
  if (temp == 0) {
    if (!t) *out = id[0];
    return;
  }
  if (!t) best = key[0];
  __syncthreads();
  // Compute relative masses across the block before the ordered top-p scan.
  tokens[t] = id[0];
  prob[t] = t < k ? expf((key[0]-best)/temp) : 0.f;
  __syncthreads();
  if (t) return;
  float total = 0;
  int keep = 1;
  for (int i=0;i<k;i++) {
    if (prob[i] >= min_p) keep = i+1;
    total += prob[i];
    prob[i] = total;
  }
  int last = 0;
  while (last+1 < keep && prob[last] < p*total) ++last;
  float target = draws.values[sibling ? 1 : row]*prob[last];
  int i = 0;
  while (i < last && prob[i] <= target) ++i;
  *out = tokens[i];
}
extern "C" void sample_text(const float *scores, const int *ids, int *out,
                            const int *seen, float penalty, float temp, int k, float p, float min_p,
                            const TextDraws *draws, const int *proposals, int rows, bool branch) {
  sample_text_kernel<<<rows,128,0,stream>>>(scores,ids+shortlist_offset,out,seen,
                                           penalty,temp,k,p,min_p,*draws,proposals,branch);
}
struct AudioTokens { unsigned ids[8]; };
__global__ void mask_audio(float *s, AudioTokens tokens, int count) {
  if (threadIdx.x < count) s[tokens.ids[threadIdx.x]] = -INFINITY;
}
extern "C" void head(const U *w, const U *codes, const float *scale, const B *x,
                     float *s, int *tmp, int *id, int *pos, int n, const AudioTokens *tokens, int masked) {
  rank_rows<<<8000, 128, 0, stream>>>(codes, scale, x, s);
  if (masked) mask_audio<<<1, 8, 0, stream>>>(s, *tokens, masked);
  int *a = tmp, *b = tmp + shortlist_offset;
  select_rows<<<125, 128, 0, stream>>>(s, nullptr, a, 128000);
  select_rows<<<16, 128, 0, stream>>>(s, a, b, 16000);
  select_rows<<<2, 128, 0, stream>>>(s, b, a, 2048);
  select_rows<<<1, 128, 0, stream>>>(s, a, b, 256);
  rescore<<<128, 256, 0, stream>>>(w, x, b, s);
  best<<<1, 1, 0, stream>>>(s, b, id, pos, n);
}
__global__ void advance_kernel(int *p, int n) { *p += n; }
extern "C" void advance(int *p, int n) {
  advance_kernel<<<1, 1, 0, stream>>>(p, n);
}

// Separate the scale plane at load time. Each warp reads contiguous 128-byte
// runs, with one FP16 scale shared by four adjacent lanes.
struct alignas(8) Four {
  B v[4];
};
template <bool dense, int k>
__device__ __forceinline__ void project_row(const U *__restrict__ w,
                                            const B *__restrict__ x,
                                            B *__restrict__ y, int rows, int row) {
  int l = threadIdx.x % 32;
  const half *scales = reinterpret_cast<const half *>(w + rows * (k / 2));
  float acc = 0;
#pragma unroll 2
  for (int j = l; j < k / 8; j += 32) {
    int offset = row * (k / 8) + j;
    float d = __half2float(scales[offset / 4]);
    unsigned q = reinterpret_cast<const unsigned *>(w)[offset];
    int i = j / 4 * 8 + j % 4;
    Four a, b;
#pragma unroll
    for (int t = 0; t < 4; t++) {
      a.v[t] = B(d * (int((q >> (8 * t)) & 15) - 8));
      b.v[t] = B(d * (int((q >> (8 * t + 4)) & 15) - 8));
    }
    if (dense) {
      Four *dst = reinterpret_cast<Four *>(y + row * k);
      dst[i] = a;
      dst[i + 4] = b;
    } else {
      Four u = reinterpret_cast<const Four *>(x)[i],
           v = reinterpret_cast<const Four *>(x)[i + 4];
#pragma unroll
      for (int t = 0; t < 4; t++)
        acc += float(a.v[t]) * float(u.v[t]) + float(b.v[t]) * float(v.v[t]);
    }
  }
  if (!dense) {
    acc = warp_sum(acc);
    if (!l)
      y[row] = B(acc);
  }
}
template <bool dense, int k>
__global__ void project(const U *w, const B *x, B *y, int rows) {
  project_row<dense, k>(w, x, y, rows,
                        (blockIdx.x * blockDim.x + threadIdx.x) / 32);
}

// Time only before graph capture. Sweep real layers so the same small
// matrix cannot stay hot in L2 across every launch.
struct Timer {
  cudaEvent_t start = nullptr, end = nullptr;
  Timer() {
    cudaEventCreate(&start);
    cudaEventCreate(&end);
  }
  ~Timer() {
    if (start)
      cudaEventDestroy(start);
    if (end)
      cudaEventDestroy(end);
  }
  template <class F> float measure(F run) {
    float ms;
    if (!start || !end || cudaEventRecord(start, stream) || !run() ||
        cudaEventRecord(end, stream) || cudaEventSynchronize(end) ||
        cudaEventElapsedTime(&ms, start, end))
      return INFINITY;
    return ms;
  }
};
static int gate_threads = 128, down_threads = 128;

template <int k, int rows>
static int tune_rows(const U *const *weights, int count, const B *x, B *y) {
  Timer timer;
  float best = INFINITY;
  int selected = 128;
  for (int threads : {128, 64, 256}) {
    auto run = [&]() {
      for (int i = 0; i < count; ++i)
        project<false, k><<<rows * 32 / threads, threads, 0, stream>>>(
            weights[i], x, y, rows);
      return cudaPeekAtLastError() == cudaSuccess;
    };
    run();
    float ms = timer.measure(run);
    if (ms < best * 0.99f) {
      best = ms;
      selected = threads;
    }
  }
  return selected;
}
extern "C" int tune_decode(const U *const *gate, const U *const *down,
                           int count, const B *x, B *y) {
  gate_threads = tune_rows<2048, 7680>(gate, count, x, y);
  down_threads = tune_rows<7680, 2048>(down, count, x, y);
  fprintf(stderr, "Q4 threads gate/up=%d down=%d\n", gate_threads,
          down_threads);
  return cudaStreamSynchronize(stream);
}

// All four decode projections read the same token. Assign whole blocks to
// each matrix and keep the original per-row reduction order.
__global__ void qkvg(const U *q, const U *k, const U *v, const U *g,
                     const B *x, B *a, B *b, B *value, B *gate) {
  int row = blockIdx.x * 4 + threadIdx.x / 32;
  const U *w = q;
  B *y = a;
  int rows = 2048;
  if (row >= 3072) {
    w = g;
    y = gate;
    rows = 16;
    row -= 3072;
  } else if (row >= 2560) {
    w = v;
    y = value;
    rows = 512;
    row -= 2560;
  } else if (row >= 2048) {
    w = k;
    y = b;
    rows = 512;
    row -= 2048;
  }
  project_row<false, 2048>(w, x, y, rows, row);
}
extern "C" void project_attention(const U *q, const U *k, const U *v, const U *g,
                                  const B *x, B *a, B *b, B *value, B *gate) {
  qkvg<<<3088 / 4, 128, 0, stream>>>(q, k, v, g, x, a, b, value, gate);
}
#include "prefill.cuh"
template <int k, int tiles = 4, bool split = false>
__global__ void short_prompt(const U *__restrict__ w, const B *__restrict__ x,
                             B *y, int n, int rows) {
  // Each warp projects 16 rows for tiles * 8 tokens. Keep the extra
  // address arithmetic out of the single-tile launch for short prompts.
  if constexpr (split) {
    int start = blockIdx.y * tiles * 8;
    x += start * k;
    y += start * rows;
    n -= start;
  }
  int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
  int row = blockIdx.x * 16 + g;
  const half *scales = reinterpret_cast<const half *>(w + rows * k / 2);
  float acc[tiles][4] = {};
#pragma unroll 4
  for (int base = 0; base < k; base += 32) {
    unsigned low[4], high[4];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      int block = ((row + 8 * r) * k + base) / 32;
      float d = __half2float(scales[block]);
#pragma unroll
      for (int j = 0; j < 2; j++) {
        unsigned v =
            reinterpret_cast<const unsigned short *>(w)[block * 8 + t + 4 * j];
        low[r + 2 * j] =
            bf16x2(d * (int(v & 15) - 8), d * (int((v >> 8) & 15) - 8));
        high[r + 2 * j] =
            bf16x2(d * (int((v >> 4) & 15) - 8), d * (int(v >> 12) - 8));
      }
    }
#pragma unroll
    for (int j = 0; j < tiles; j++) {
      const unsigned *p = reinterpret_cast<const unsigned *>(
                              x + min(g + 8 * j, n - 1) * k + base) +
                          t;
      mma16816(acc[j], low, p[0], p[4]);
      mma16816(acc[j], high, p[8], p[12]);
    }
  }
  for (int j = 0; j < tiles; j++)
    for (int i = 0; i < 4; i++) {
      int token = j * 8 + 2 * t + i % 2;
      if (token < n)
        y[token * rows + row + 8 * (i / 2)] = B(acc[j][i]);
    }
}
template <int tiles>
static void down_prompt(const U *w, const B *x, B *y, int n, int rows) {
  constexpr int tokens = tiles * 8;
  dim3 grid(rows / 16, (n + tokens - 1) / tokens);
  short_prompt<7680, tiles, true><<<grid, 32, 0, stream>>>(w, x, y, n, rows);
}
constexpr int short_limit = 32, direct_limit = 96;
extern "C" size_t scratch_bytes(int n) {
  if (n <= short_limit)
    return 16 * 256 * 130 * sizeof(float);
  // Only the smaller projections expand to BF16 for medium prompts.
  return 2048 * (n <= direct_limit ? 2048 : 7680) * sizeof(B);
}
// Benchmark the installed cuBLASLt kernels once per full-chunk shape.
// beta is zero, so each trial overwrites the same output buffer.
static const cublasLtMatmulAlgo_t *
prompt_algo(int rows, int k, cublasLtMatrixLayout_t a, cublasLtMatrixLayout_t b,
            cublasLtMatrixLayout_t c, const B *w, const B *x, B *y) {
  static std::map<std::pair<int, int>, std::optional<cublasLtMatmulAlgo_t>>
      cache;
  auto [it, fresh] = cache.try_emplace({rows, k});
  auto &choice = it->second;
  if (fresh) {
    cublasLtMatmulPreferenceOpaque_t pref;
    cublasLtMatmulHeuristicResult_t options[8];
    int count = 0;
    if (cublasLtMatmulPreferenceInit(&pref) ||
        cublasLtMatmulAlgoGetHeuristic(blas, &op, a, b, c, c, &pref, 8, options,
                                       &count))
      return nullptr;
    Timer timer;
    float best = INFINITY, alpha = 1, beta = 0;
    for (int i = 0; i < count; ++i) {
      auto &candidate = options[i];
      if (candidate.state || candidate.workspaceSize)
        continue;
      auto run = [&]() {
        return cublasLtMatmul(blas, &op, &alpha, w, a, x, b, &beta, y, c, y, c,
                              &candidate.algo, nullptr, 0,
                              stream) == CUBLAS_STATUS_SUCCESS;
      };
      if (!run())
        continue;
      float ms = timer.measure(run);
      if (ms < best) {
        best = ms;
        choice = candidate.algo;
      }
    }
  }
  return choice ? &*choice : nullptr;
}
#include "verify.cuh"
#if CUDART_VERSION >= 12080
#include "mx.cuh"
#endif
extern "C" int linear(const U *w, const B *x, B *y, B *scratch, int n, int k,
                      int rows, bool verifying) {
  if (verifying && narrow_verify(n) && rows % 16 == 0) {
    auto kernel = k == 2048 ? (n == 16 ? narrow<2048, 2> : narrow<2048, 1>)
                            : (n == 16 ? narrow<7680, 2> : narrow<7680, 1>);
    kernel<<<rows / 16, 256, 0, stream>>>(w, x, y, rows, n);
    return cudaPeekAtLastError();
  }
  if (verifying) {
    switch (n) {
    case 2:
      if (k == 2048)
        launchq<2, 2048>(w, x, y, rows, scratch);
      else
        launchq<2, 7680>(w, x, y, rows, scratch);
      break;
    case 3:
      if (k == 2048)
        launchq<3, 2048>(w, x, y, rows, scratch);
      else
        launchq<3, 7680>(w, x, y, rows, scratch);
      break;
    case 4:
      if (k == 2048)
        launchq<4, 2048>(w, x, y, rows, scratch);
      else
        launchq<4, 7680>(w, x, y, rows, scratch);
      break;
    case 5:
      if (k == 2048)
        launchq<5, 2048>(w, x, y, rows, scratch);
      else
        launchq<5, 7680>(w, x, y, rows, scratch);
      break;
    case 6:
      if (k == 2048)
        launchq<6, 2048>(w, x, y, rows, scratch);
      else
        launchq<6, 7680>(w, x, y, rows, scratch);
      break;
    case 7:
      if (k == 2048)
        launchq<7, 2048>(w, x, y, rows, scratch);
      else
        launchq<7, 7680>(w, x, y, rows, scratch);
      break;
    case 8:
      if (k == 2048)
        launchq<8, 2048>(w, x, y, rows, scratch);
      else
        launchq<8, 7680>(w, x, y, rows, scratch);
      break;
    }
    return cudaPeekAtLastError();
  }
  if (n == 1) {
    int threads =
        k == 7680 ? down_threads : (rows == 7680 ? gate_threads : 128);
    if (k == 2048)
      project<false, 2048>
          <<<rows * 32 / threads, threads, 0, stream>>>(w, x, y, rows);
    else
      project<false, 7680>
          <<<rows * 32 / threads, threads, 0, stream>>>(w, x, y, rows);
  } else if (n <= direct_limit && k == 7680) {
    // The down projection has only 128 row tiles. Split tokens across
    // more warps while keeping each dot product in its original order.
    if (n <= 16)
      down_prompt<1>(w, x, y, n, rows);
    else if (n <= short_limit)
      down_prompt<2>(w, x, y, n, rows);
    else
      down_prompt<3>(w, x, y, n, rows);
  } else if (n <= short_limit) {
    short_prompt<2048><<<rows / 16, 32, 0, stream>>>(w, x, y, n, rows);
  } else if (n <= direct_limit && rows > 2048) {
    if (n <= 64)
      short_prompt<2048, 8><<<rows / 16, 32, 0, stream>>>(w, x, y, n, rows);
    else
      short_prompt<2048, 12><<<rows / 16, 32, 0, stream>>>(w, x, y, n, rows);
  } else {
#if CUDART_VERSION >= 12080
    // Keep the 16-row attention gate in BF16. MX scales use 128-row tiles.
    if (mxfp8 && n >= 128 && rows % 128 == 0)
      return mx(w, x, y, scratch, n, k, rows);
#endif
    if (k == 2048)
      project<true, 2048><<<rows / 4, 128, 0, stream>>>(w, x, scratch, rows);
    else
      project<true, 7680><<<rows / 4, 128, 0, stream>>>(w, x, scratch, rows);
    cublasLtMatrixLayoutOpaque_t a, b, c;
    if (cublasLtMatrixLayoutInit(&a, CUDA_R_16BF, k, rows, k) ||
        cublasLtMatrixLayoutInit(&b, CUDA_R_16BF, k, n, k) ||
        cublasLtMatrixLayoutInit(&c, CUDA_R_16BF, rows, n, rows))
      return -1;
    const auto *algo =
        n == 1024 ? prompt_algo(rows, k, &a, &b, &c, scratch, x, y) : nullptr;
    float alpha = 1, beta = 0;
    if (cublasLtMatmul(blas, &op, &alpha, scratch, &a, x, &b, &beta, y, &c, y,
                       &c, algo, nullptr, 0, stream))
      return -1;
  }
  return cudaPeekAtLastError();
}
__global__ void silu_kernel(B *g, const B *u) {
  int i = blockIdx.x * 256 + threadIdx.x;
  float v = g[i];
  g[i] = B(v / (1 + expf(-v))) * u[i];
}
extern "C" void silu(B *g, const B *u, int elements) {
  // All feed-forward widths are multiples of 256.
  silu_kernel<<<elements / 256, 256, 0, stream>>>(g, u);
}
// Only the first tile reads the previous chunk. It also owns the state
// update, so later tiles can run independently using six rows of overlap.
template <bool verify, bool tree = false>
__global__ void conv_kernel(const B *x, const float *w, B *state, B *y, int n,
                            const int *pos, int skip) {
  int j = blockIdx.x * 128 + threadIdx.x, start = verify ? 0 : blockIdx.y * 16;
  // DSpark keeps seven history rows plus up to eight proposals. Rewinding
  // the position selects the accepted prefix without copying any state.
  int first = pos ? *pos + skip : 0;
  B h[7], f[7];
  for (int i = 0; i < 7; i++) {
    if (!start)
      h[i] = state[((first + i) & 15) * 2048 + j];
    else {
      const B *p = x + (start - 7 + i) * 6144 + j;
      h[i] = p[0] * p[4096];
    }
    f[i] = B(w[j * 7 + i]);
  }
  for (int t = start; t < min(start + 16, n); t++) {
    const B *p = x + t * 6144 + j;
    // The last row of a fork follows the anchor, just like row one.
    for (int i = 0; i < 6; i++)
      h[i] = tree && t == n - 1 ? state[((first + 2 + i) & 15) * 2048 + j]
                                : h[i + 1];
    h[6] = p[0] * p[4096];
    if (verify)
      state[((first + 7 + t) & 15) * 2048 + j] = h[6];
    float a = 0;
    for (int i = 0; i < 7; i++)
      a += (n == 1 || verify) ? float(h[i] * f[i]) : float(h[i]) * float(f[i]);
    y[t * 2048 + j] = p[2048] * B(a);
  }
  if (!start && !verify)
    for (int i = 0; i < 7; i++) {
      if (n > 16) {
        const B *p = x + (n - 7 + i) * 6144 + j;
        h[i] = p[0] * p[4096];
      }
      int row = pos ? (first + n + i) & 15 : i;
      state[row * 2048 + j] = h[i];
    }
}
extern "C" void conv(const B *x, const float *w, B *state, B *y, int n,
                     bool verifying, const int *pos, int skip, bool branch) {
  if (branch)
    conv_kernel<true, true><<<16, 128, 0, stream>>>(x, w, state, y, n, pos, skip);
  else if (verifying)
    conv_kernel<true><<<16, 128, 0, stream>>>(x, w, state, y, n, pos, skip);
  else
    conv_kernel<false><<<dim3(16, (n + 15) / 16), 128, 0, stream>>>(
        x, w, state, y, n, pos, skip);
}

__global__ void rotary(B *q, const B *k, const B *v, const float *qw,
                       const float *kw, B *kv, const int *pos, int cap,
                       bool local, bool branch) {
  int t = blockIdx.y, h = blockIdx.x, j = threadIdx.x, p = *pos + t;
  int phase = branch && t + 1 == gridDim.y ? *pos + 1 : p;
  const B *x = h < 16 ? q + (t * 16 + h) * 128 : k + (t * 4 + h - 16) * 128;
  const float *w = h < 16 ? qw : kw;
  B *dest =
      h < 16 ? q + (t * 16 + h) * 128 : kv + (p % cap) * 512 + (h - 16) * 128;
  float a = x[j], b = x[j + 64], inv = rsqrtf(sum(a * a + b * b) / 128 + 1e-5f);
  a = float(B(a * inv) * B(w[j]));
  b = float(B(b * inv) * B(w[j + 64]));
  float theta = (!local && j >= 32)
                    ? 0.f
                    : phase * powf(local ? 10000.f : 1000000.f, -j / 64.f);
  float c = float(B(cosf(theta))), s = float(B(sinf(theta)));
  dest[j] = B(a * c - b * s);
  dest[j + 64] = B(b * c + a * s);
  if (h >= 16) {
    const B *src = v + (t * 4 + h - 16) * 128;
    dest[cap * 512 + j] = src[j];
    dest[cap * 512 + j + 64] = src[j + 64];
  }
}
// Schedule neighboring tokens on the same KV partition for L2 reuse.
// A long-context warp loads each KV row once for four query heads.
// Group query heads sharing a KV head in the same warp.
template <int heads, bool full_block = false, int nq = 16, int nk = 4, bool tree = false>
__global__ void attend(const B *q, const B *kv, float *parts, const int *pos,
                       int cap, bool local, int splits) {
  int h = (blockIdx.x * 4 + threadIdx.x / 32) * heads, l = threadIdx.x % 32,
      p = *pos + (full_block ? gridDim.y - 1 : blockIdx.y);
  bool sibling = tree && blockIdx.y + 1 == gridDim.y;
  int physical = p;
  if (sibling) p = *pos + 1;
  q += blockIdx.y * nq * 128;
  parts += blockIdx.y * nq * splits * 130;
  float x[heads][4], a[heads][4] = {}, m[heads], z[heads] = {};
  for (int t = 0; t < heads; t++) {
    m[t] = -INFINITY;
    for (int j = 0; j < 4; j++)
      x[t][j] = q[(h + t) * 128 + l + 32 * j];
  }
  int first = local ? max(0, p - 255) : 0;
  for (int i = first + int(blockIdx.z); i <= p; i += splits) {
    int row = sibling && i == p ? physical : i;
    const B *k = kv + (local ? row % cap : row) * (nk * 128) + h / (nq / nk) * 128 + l;
    float key[4], value[4];
    for (int j = 0; j < 4; j++) {
      key[j] = float(k[32 * j]);
      value[j] = float(k[cap * (nk * 128) + 32 * j]);
    }
#pragma unroll
    for (int t = 0; t < heads; t++) {
      float s = 0;
      for (int j = 0; j < 4; j++)
        s += x[t][j] * key[j];
      s = warp_sum(s) * 0.08838834764831845f;
      float next = fmaxf(m[t], s), old = __expf(m[t] - next),
            w = __expf(s - next);
      z[t] = z[t] * old + w;
      m[t] = next;
      for (int j = 0; j < 4; j++)
        a[t][j] = a[t][j] * old + w * value[j];
    }
  }
  for (int t = 0; t < heads; t++) {
    float *r = parts + ((h + t) * splits + blockIdx.z) * 130;
    if (!l) {
      r[128] = m[t];
      r[129] = z[t];
    }
    for (int j = 0; j < 4; j++)
      r[l + 32 * j] = a[t][j];
  }
}
// The graph keeps a fixed split stride. Skip partitions beyond the live KV rows.
__device__ int live_splits(int end, int splits) {
  int tiles = (end + 31) / 32;
  int per_split = (tiles + splits - 1) / splits;
  return (tiles + per_split - 1) / per_split;
}

template <int nq = 16, bool gated = true>
__global__ void merge(const float *parts, const B *gate, B *y, int splits,
                      const int *flash_pos = nullptr) {
  // Compute each partition weight once and reuse it for all 128 channels.
  __shared__ float weights[256], peak[256];
  int h = blockIdx.x, j = threadIdx.x;
  parts += blockIdx.y * nq * splits * 130;
  y += blockIdx.y * nq * 128;
  const float *base = parts + h * splits * 130;
  if (flash_pos)
    splits = live_splits(*flash_pos + gridDim.y, splits);
  float m = j < splits ? base[j * 130 + 128] : -INFINITY;
  peak[j] = m;
  for (int d = 128; d; d /= 2) {
    __syncthreads();
    if (j < d)
      peak[j] = fmaxf(peak[j], peak[j + d]);
  }
  __syncthreads();
  float w = __expf(m - peak[0]);
  weights[j] = w;
  float z = sum(j < splits ? w * base[j * 130 + 129] : 0.f);
  if (j < 128) {
    float a = 0;
    for (int i = 0; i < splits; i++)
      a += weights[i] * base[i * 130 + j];
    B value = B(a / z);
    if constexpr (gated)
      value = value * B(1.f / (1.f + expf(-float(gate[blockIdx.y * nq + h]))));
    y[h * 128 + j] = value;
  }
}

extern "C" void attention(B *q, const B *k, const B *v, const B *g,
                          const float *qw, const float *kw, B *kv, B *y,
                          float *parts, const int *pos, int cap, int local,
                          int n, bool verifying, bool branch) {
  rotary<<<dim3(20, n), 64, 0, stream>>>(q, k, v, qw, kw, kv, pos, cap, local, branch);
  if (n > 1 && !verifying) {
    text_flash<64><<<dim3((n + 63) / 64, 16), 128, 0, stream>>>(
        q, kv, g, pos, local, y, n, cap);
    return;
  }
  int splits = local ? 16 : min(256, max(32, cap / 64));
  bool tiled = fast_verify && verifying && !local && cap >= 8192 && n >= 2;
  if (tiled && branch)
    text_flash<32, false, 16, 4, true, true><<<dim3(4, (n + 2) / 4 + 1, splits), 32, 0, stream>>>(
        q, kv, nullptr, pos, false, nullptr, n, cap, parts);
  else if (tiled)
    text_flash<32><<<dim3(4, (n + 3) / 4, splits), 32, 0, stream>>>(
        q, kv, nullptr, pos, false, nullptr, n, cap, parts);
  else if (branch)
    attend<2, false, 16, 4, true><<<dim3(2, n, splits), 128, 0, stream>>>(
        q, kv, parts, pos, cap, local, splits);
  else if (local)
    attend<2><<<dim3(2, n, splits), 128, 0, stream>>>(q, kv, parts, pos, cap,
                                                      true, splits);
  else if (cap >= 4096)
    attend<4><<<dim3(1, n, splits), 128, 0, stream>>>(q, kv, parts, pos, cap,
                                                      false, splits);
  else
    attend<1><<<dim3(4, n, splits), 128, 0, stream>>>(q, kv, parts, pos, cap,
                                                   local, splits);
  merge<><<<dim3(16, n), 256, 0, stream>>>(parts, g, y, splits,
                                                     tiled ? pos : nullptr);
}

// Only the bridge uses a difference as input.
template <int Rank>
__global__ void adapter_down(const B *x, const B *sub, const B *a, B *tmp, int k) {
  int row = blockIdx.x / Rank, r = blockIdx.x % Rank;
  float acc = 0;
  for (int j = threadIdx.x; j < k; j += blockDim.x) {
    int i = row * k + j;
    B v = sub ? x[i] - sub[i] : x[i];
    acc += float(v) * float(a[r * k + j]);
  }
  acc = sum(acc);
  if (!threadIdx.x) tmp[blockIdx.x] = B(acc);
}
template <int Rank>
__global__ void adapter_up(const B *tmp, const B *b, B *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float acc = 0;
#pragma unroll
  for (int j = 0; j < Rank; ++j)
    acc += float(tmp[i / 2048 * Rank + j]) * float(b[i % 2048 * Rank + j]);
  out[i] = out[i] + B(acc);
}
extern "C" void adapt(const B *x, const B *sub, B *out, const B *a,
                      const B *b, B *tmp, int n, int k, int rank) {
  if (rank == 64) {
    adapter_down<64><<<n * 64, 256, 0, stream>>>(x, sub, a, tmp, k);
    adapter_up<64><<<n * 8, 256, 0, stream>>>(tmp, b, out);
  } else {
    adapter_down<16><<<n * 16, 256, 0, stream>>>(x, sub, a, tmp, k);
    adapter_up<16><<<n * 8, 256, 0, stream>>>(tmp, b, out);
  }
}

__global__ void mix_kernel(B *x, const B *anchor, float weight) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float v = float(x[i]);
  x[i] = B(fmaf(weight, float(anchor[i]) - v, v));
}
extern "C" void mix_input(B *x, const B *anchor, float weight, int n) {
  mix_kernel<<<n * 8, 256, 0, stream>>>(x, anchor, weight);
}

// One block samples one of the four codebooks unmasked in this pass.
struct Books { int id[4]; };
struct Draws { float u[4]; };
__global__ void select_books(int *ids, Books books, bool first) {
  int i = threadIdx.x;
  if (first && i < 12) ids[i] = -1;
  if (i < 4) ids[12+i] = books.id[i];
}
extern "C" void speech_group(int *ids, const int *books, int first) {
  Books group;
  for (int i = 0; i < 4; ++i) group.id[i] = books[i];
  select_books<<<1,16,0,stream>>>(ids,group,first);
}
__global__ void draw_codes(const float *logits, int *last, int frame,
                           Draws draws, int *out) {
  using Sort = cub::BlockRadixSort<float, 256, 8, int>;
  __shared__ Sort::TempStorage temp;
  __shared__ float top[128];
  __shared__ int ids[128];
  int b = out[12+blockIdx.x], t = threadIdx.x;
  float score[8];
  int id[8];
  for (int j = 0; j < 8; ++j) {
    int i = t + j * 256;
    id[j] = i;
    score[j] = -INFINITY;
    if (i < 2017) {
      int k = b * 2017 + i;
      float x = logits[k];
      if (frame == 0) last[k] = 0;
      if (last[k] > max(0, frame - 4096)) x = x < 0 ? x * 1.1f : x / 1.1f;
      score[j] = x;
    }
  }
  Sort(temp).SortDescendingBlockedToStriped(score, id);
  __shared__ float best;
  if (!t) best = score[0];
  __syncthreads();
  if (t < 128) {
    top[t] = expf(score[0] - best);
    ids[t] = id[0];
  }
  __syncthreads();
  if (!t) {
    float total = 0;
    for (float p : top) total += p;
    float r = draws.u[blockIdx.x] * total;
    int i = 0;
    while (i < 127 && (r -= top[i]) >= 0) ++i;
    out[b] = ids[i];
    last[b * 2017 + ids[i]] = frame + 1;
  }
}
extern "C" void sample_speech(const float *logits, int *last, int frame,
                              const float *u, int *ids) {
  Draws draws;
  for (int i = 0; i < 4; ++i) draws.u[i] = u[i];
  draw_codes<<<4, 256, 0, stream>>>(logits, last, frame, draws, ids);
}
extern "C" int read_speech(const int *ids, int *out) {
  CHECK(cudaMemcpyAsync(out, ids, 12*sizeof(int), cudaMemcpyDeviceToHost, stream));
  return cudaStreamSynchronize(stream);
}
// LFM3-Audio depth decoder. Each row is one codebook of the same frame.
extern "C" int audio_mm(const B *w, const B *x, B *y, int rows, int k, int n) {
  cublasLtMatrixLayoutOpaque_t a, b, c;
  if (cublasLtMatrixLayoutInit(&a, CUDA_R_16BF, k, rows, k) ||
      cublasLtMatrixLayoutInit(&b, CUDA_R_16BF, k, n, k) ||
      cublasLtMatrixLayoutInit(&c, CUDA_R_16BF, rows, n, rows))
    return -1;
  float alpha = 1, beta = 0;
  return cublasLtMatmul(blas, &op, &alpha, w, &a, x, &b, &beta, y, &c, y,
                        &c, nullptr, nullptr, 0, stream) ? -1 : 0;
}

__global__ void depth_input_kernel(const B *projected, const B *bias, const B *mask,
                                   const B *books, const int *ids, B *x) {
  int i = blockIdx.x * 256 + threadIdx.x, b = i / 1024, id = ids[b];
  B e = id < 0 ? mask[i % 1024] : books[(b * 2017 + id) * 1024 + i % 1024];
  x[i] = (projected[i] + bias[i]) + e;
}
extern "C" void depth_input(const B *p, const B *bias, const B *mask,
                            const B *books, const int *ids, B *x) {
  depth_input_kernel<<<48, 256, 0, stream>>>(p, bias, mask, books, ids, x);
}

__global__ void depth_norm_kernel(B *x, const B *add, const B *w, B *y, int stride) {
  int offset = blockIdx.x * 1024;
  float ss = 0;
  for (int j = threadIdx.x; j < 1024; j += 256) {
    int i = offset + j;
    if (add) x[i] += add[i];
    float v = x[i];
    ss += v * v;
  }
  float inv = rsqrtf(sum(ss) / 1024 + 1e-5f);
  for (int j = threadIdx.x; j < 1024; j += 256)
    y[offset+j] = B(float(x[offset+j]) * inv) * w[blockIdx.x * stride + j];
}
extern "C" void depth_norm(B *x, const B *add, const B *w, B *y, int stride) {
  depth_norm_kernel<<<12, 256, 0, stream>>>(x, add, w, y, stride);
}

__global__ void depth_rope(B *x, const B *w, int heads) {
  int lane = threadIdx.x, i = blockIdx.x * 32 + lane;
  float v = x[i];
  B z = B(v * rsqrtf(warp_sum(v*v) / 32 + 1e-5f)) * w[lane];
  float other = __shfl_xor_sync(~0u, float(z), 16);
  float angle = (blockIdx.x / heads) * powf(1e6f, -(lane % 16) / 16.f);
  x[i] = z * B(cosf(angle)) + B(lane < 16 ? -other : other) * B(sinf(angle));
}

__global__ void depth_attend(const B *q, const B *k, const B *v, const B *gate, B *y) {
  int h = blockIdx.x, i = h * 32 + threadIdx.x;
  int j = (h % 32 / 4) * 32 + threadIdx.x;
  float hi = -INFINITY, score[12];
  for (int t = 0; t < 12; ++t) {
    score[t] = warp_sum(float(q[i]) * float(k[t*256+j])) * 0.1767766953f;
    hi = fmaxf(hi, score[t]);
  }
  float den = 0, acc = 0;
  for (int t = 0; t < 12; ++t) den += (score[t] = expf(score[t]-hi));
  for (int t = 0; t < 12; ++t)
    acc += float(B(score[t]/den)) * float(v[t*256+j]);
  y[i] = B(acc) * B(1.f / (1.f + expf(-float(gate[h]))));
}
extern "C" void depth_attention(B *q, B *k, const B *v, const B *gate,
                                const B *qw, const B *kw, B *y) {
  depth_rope<<<384, 32, 0, stream>>>(q, qw, 32);
  depth_rope<<<96, 32, 0, stream>>>(k, kw, 8);
  depth_attend<<<384, 32, 0, stream>>>(q, k, v, gate, y);
}
__global__ void depth_scores(const B *x, const B *books, const int *ids, float *out) {
  int b = ids[12 + blockIdx.y], row = b * 2017 + blockIdx.x;
  float acc = 0;
  for (int j = threadIdx.x; j < 1024; j += 256)
    acc += float(x[b*1024+j]) * float(books[row*1024+j]);
  acc = sum(acc);
  if (!threadIdx.x) out[row] = acc;
}
extern "C" void depth_logits(const B *x, const B *books, const int *ids, float *out) {
  depth_scores<<<dim3(2017,4), 256, 0, stream>>>(x, books, ids, out);
}

#include <cufft.h>
__device__ float hann(int i, int n) {
  return .5f - .5f * cosf(6.28318530718f * i / n);
}
__global__ void windows(const float *x, int count, float *out) {
  int t = blockIdx.x, i = threadIdx.x, j = t * 160 + i;
  out[t * 400 + i] = j < count ? x[j] * hann(i, 400) : 0;
}
__device__ float mel_edge(int i) {
  double m = i * (15. + log(8.) * 27. / log(6.4)) / 129.;
  return m < 15. ? m * 200. / 3. : 1000. * pow(6.4, (m - 15.) / 27.);
}
__global__ void mel_power(const float2 *bins, float *out) {
  int t = blockIdx.x, b = threadIdx.x;
  float l = mel_edge(b), c = mel_edge(b+1), h = mel_edge(b+2), sum = 0;
  for (int k = int(l / 40) + 1; k <= 200 && k * 40 < h; ++k) {
    float f = k * 40;
    float w = fminf((f-l)/(c-l), (h-f)/(h-c)) * 2 / (h-l);
    float2 z = bins[t * 201 + k];
    sum += (z.x*z.x + z.y*z.y) * w;
  }
  out[b * gridDim.x + t] = (log10f(fmaxf(sum, 1e-12f)) + 4) * .25f;
}
// LiquidCodec expands one frame into six spectral rows.
__global__ void unpack_fsq(const long long *codes, B *out) {
  int i = threadIdx.x, d = i % 4;
  const int base[] = {1,8,56,336}, levels[] = {8,7,6,6};
  int x = codes[blockIdx.x*12+i/4] / base[d] % levels[d], half = levels[d]/2;
  out[blockIdx.x*48+i] = B(float(x-half)/half);
}
__global__ void biased_linear(const B *x,const B *w,const B *bias,B *out,int k,int repeat) {
  int row = blockIdx.x, t = blockIdx.y;
  float v = 0;
  for (int i=threadIdx.x;i<k;i+=32) v += float(x[t*k+i])*float(w[row*k+i]);
  v = warp_sum(v);
  if (!threadIdx.x)
    for (int j=0;j<repeat;j++) out[(t*repeat+j)*gridDim.x+row] = B(v+float(bias[row]));
}
extern "C" void codec_input(const long long *codes,B *a,B *b,B *x,const B *w,const B *bias,
                            const B *p,const B *pb,int n) {
  unpack_fsq<<<n,48,0,stream>>>(codes,a);
  biased_linear<<<dim3(256,n),32,0,stream>>>(a,w,bias,b,48,1);
  biased_linear<<<dim3(512,n),32,0,stream>>>(b,p,pb,x,256,6);
}
__global__ void codec_rms(const B *x,const B *w,B *y,bool add) {
  int j=threadIdx.x, i=blockIdx.x*512+j;
  float a=x[i], b=x[i+256], inv=rsqrtf(sum(a*a+b*b)/512+1e-5f);
  B u=B(a*inv)*w[j], v=B(b*inv)*w[j+256];
  y[i]=add ? y[i]+u : u;
  y[i+256]=add ? y[i+256]+v : v;
}
extern "C" void codec_norm(const B *x,const B *w,B *y,int add,int n) {
  codec_rms<<<n,256,0,stream>>>(x,w,y,add);
}
// Keep the last rows in front of the next chunk. Copy forwards for overlapping ranges.
__global__ void keep_rows(B *x,int width,int history,int n) {
  int j=threadIdx.x+blockIdx.x*256;
  if (j<width) for(int t=0;t<history;t++) x[t*width+j]=x[(n+t)*width+j];
}
__global__ void codec_conv_kernel(const B *p,const B *w,B *out) {
  int t=blockIdx.x,j=threadIdx.x;
  float v=0;
  for(int k=0;k<7;k++){
    const B *r=p+(t+k)*1536+j;
    v+=float(r[0]*r[1024])*float(w[j*7+k]);
  }
  out[t*512+j]=B(v)*p[(t+6)*1536+512+j];
}
extern "C" void codec_conv(B *p,const B *w,B *out,int n) {
  codec_conv_kernel<<<n,512,0,stream>>>(p,w,out);
  keep_rows<<<6,256,0,stream>>>(p,1536,6,n);
}
__global__ void codec_rope(B *x,const B *w,int heads,int pos) {
  int j=threadIdx.x,i=blockIdx.x*64+j;
  float a=x[i],b=x[i+32],inv=rsqrtf(warp_sum(a*a+b*b)/64+1e-5f);
  a=float(B(a*inv)*w[j]); b=float(B(b*inv)*w[j+32]);
  float s,c;
  sincosf((pos+blockIdx.x/heads)*powf(1e6f,-j/32.f),&s,&c);
  x[i]=B(a*c-b*s); x[i+32]=B(b*c+a*s);
}
__global__ void codec_attend(const B *q,const B *k,const B *v,const B *gate,B *out,int pos) {
  int h=blockIdx.x,t=h/8,j=threadIdx.x,i=h*64+j,key=(h%8/4)*64+j;
  int count=min(30,pos+t+1);
  float score[30],hi=-INFINITY,den=0,a=0,b=0;
  for(int d=0;d<count;d++){
    int p=(29+t-d)*128+key;
    float z=float(q[i])*float(k[p])+float(q[i+32])*float(k[p+32]);
    score[d]=warp_sum(z)*.125f;
    hi=fmaxf(hi,score[d]);
  }
  for(int d=0;d<count;d++) den+=(score[d]=expf(score[d]-hi));
  for(int d=0;d<count;d++){
    int p=(29+t-d)*128+key;
    float prob=float(B(score[d]/den));
    a+=prob*float(v[p]); b+=prob*float(v[p+32]);
  }
  B g=B(1.f/(1.f+expf(-float(gate[h]))));
  out[i]=B(a)*g; out[i+32]=B(b)*g;
}
extern "C" void codec_attention(B *q,B *k,B *v,const B *gate,const B *qw,const B *kw,B *out,int pos,int n) {
  codec_rope<<<8*n,32,0,stream>>>(q,qw,8,pos);
  codec_rope<<<2*n,32,0,stream>>>(k+29*128,kw,2,pos);
  codec_attend<<<8*n,32,0,stream>>>(q,k,v,gate,out,pos);
  keep_rows<<<1,256,0,stream>>>(k,128,29,n);
  keep_rows<<<1,256,0,stream>>>(v,128,29,n);
}

__global__ void polar_bins(const B *x, float2 *bins) {
  int t = blockIdx.x, i = threadIdx.x;
  x += 1282 * t;
  float s, c;
  sincosf(x[641+i], &s, &c);
  float a = expf(x[i]);
  bins[t*641+i] = make_float2(a*c, i == 0 || i == 640 ? 0.f : a*s);
}
__global__ void overlap_pcm(const float *x, int frames, int offset, int n, short *out) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n) return;
  int i = j + offset;
  float sum = 0, norm = 0;
  for (int t = max(0,i/320-3); t <= min(frames-1,i/320); ++t) {
    int k = i - t*320;
    float w = hann(k,1280);
    sum += x[t*1280+k]*w;
    norm += w*w;
  }
  out[j] = short(fminf(32767.f, fmaxf(-32768.f, roundf(sum * 25.6f / norm))));
}
// Reuse the FFT plan across equal-sized chunks.
struct AudioFFT {
  cufftHandle plan = 0;
  int batch = 0;
  ~AudioFFT() { if (plan) cufftDestroy(plan); }
  bool prepare(int n, cufftType type, int count) {
    if (batch == count) return true;
    if (plan) cufftDestroy(plan);
    plan = 0;
    batch = 0;
    if (cufftPlan1d(&plan,n,type,count) || cufftSetStream(plan,stream)) return false;
    batch = count;
    return true;
  }
};
extern "C" int mel_gpu(const float *samples, int count, int frames, float *x,
                       float2 *bins, float *out) {
  static thread_local AudioFFT fft;
  if (!fft.prepare(400,CUFFT_R2C,frames)) return -1;
  windows<<<frames,400,0,stream>>>(samples,count,x);
  if (cufftExecR2C(fft.plan,x,bins)) return -1;
  mel_power<<<frames,128,0,stream>>>(bins,out);
  return cudaStreamSynchronize(stream);
}
extern "C" int synth_gpu(const B *hidden,const B *w,const B *bias,B *features,int frames,
                         float2 *bins,float *x,int history,int n,short *pcm,short *host) {
  static thread_local AudioFFT fft;
  if (frames) {
    if (!fft.prepare(1280,CUFFT_C2R,frames)) return -1;
    biased_linear<<<dim3(1282,frames),32,0,stream>>>(hidden,w,bias,features,512,1);
    polar_bins<<<frames,641,0,stream>>>(features,bins);
    if (cufftExecC2R(fft.plan,bins,x+history*1280)) return -1;
  }
  overlap_pcm<<<(n+255)/256,256,0,stream>>>(x,frames+history,history ? 960 : 480,n,pcm);
  if (frames) CHECK(cudaMemcpyAsync(x,x+(frames+history-3)*1280,3*1280*sizeof(float),cudaMemcpyDeviceToDevice,stream));
  CHECK(cudaMemcpyAsync(host,pcm,n*sizeof(short),cudaMemcpyDeviceToHost,stream));
  return cudaStreamSynchronize(stream);
}

// The downsampler keeps channels contiguous for the two pointwise GEMMs.
template<bool first>
__global__ void enc_stride(const void *src, const B *w, const B *bias, B *dst,
                           int frames, int bins) {
  int t = blockIdx.x, f = blockIdx.y, c = threadIdx.x;
  float v = bias[c];
  for (int i = 0; i < 3; ++i) {
    int b = 2*f+i-1;
    if (b < 0 || b >= bins) continue;
    for (int j = 0; j < 3; ++j) {
      int s = 2*t+j-1;
      if (s < 0 || s >= frames) continue;
      B x = first ? B(static_cast<const float *>(src)[b*frames+s])
                  : static_cast<const B *>(src)[(s*bins+b)*256+c];
      v += float(x)*float(w[c*9+i*3+j]);
    }
  }
  if (first) { v = float(B(v)); v /= 1.f+expf(-v); }
  dst[(t*(bins/2)+f)*256+c] = B(v);
}
extern "C" void enc_stride2(const void *src, const B *w, const B *bias, B *dst,
                            int frames, int bins) {
  dim3 grid((frames+1)/2,bins/2);
  if (bins == 128) enc_stride<true><<<grid,256,0,stream>>>(src,w,bias,dst,frames,bins);
  else enc_stride<false><<<grid,256,0,stream>>>(src,w,bias,dst,frames,bins);
}
__global__ void enc_point(const B *x, const B *bias, B *out, int bins) {
  int row = blockIdx.x, c = threadIdx.x;
  float v = float(x[row*256+c]+bias[c]);
  // The last projection flattens channel before frequency.
  int i = bins == 16 ? (row/16*256+c)*16+row%16 : row*256+c;
  out[i] = B(v/(1.f+expf(-v)));
}
extern "C" void enc_pointwise(const B *x,const B *bias,B *out,int bins,int n) {
  enc_point<<<n*bins,256,0,stream>>>(x,bias,out,bins);
}
__global__ void enc_bias_kernel(B *x,const B *bias,int width,bool gelu) {
  int i = blockIdx.x*256+threadIdx.x;
  float v = float(x[i]+bias[i%width]);
  x[i] = B(gelu ? .5f*v*(1.f+erff(v*.7071067812f)) : v);
}
extern "C" void enc_bias(B *x,const B *bias,int width,int n,int gelu) {
  enc_bias_kernel<<<n*width/256,256,0,stream>>>(x,bias,width,gelu);
}
__global__ void enc_rms(B *x,const B *add,const B *w,B *out) {
  int t = threadIdx.x, i = blockIdx.x*768+t;
  float ss = 0;
  for (int j=0;j<768;j+=256) {
    if (add) x[i+j] += add[i+j];
    float v = x[i+j];
    ss += v*v;
  }
  float inv = rsqrtf(sum(ss)/768+1e-5f);
  for (int j=0;j<768;j+=256) out[i+j] = B(float(x[i+j])*inv)*w[t+j];
}
extern "C" void enc_norm(B *x,const B *add,const B *w,B *out,int n) {
  enc_rms<<<n,256,0,stream>>>(x,add,w,out);
}
__global__ void enc_ln(B *x,const B *w,const B *bias) {
  int t = threadIdx.x;
  x += blockIdx.x*768;
  float mean = sum(float(x[t])+float(x[t+256])+float(x[t+512]))/768;
  float ss = 0;
  for (int j=t;j<768;j+=256) {
    float v = float(x[j])-mean;
    ss += v*v;
  }
  float inv = rsqrtf(sum(ss)/768+1e-5f);
  for (int j=t;j<768;j+=256) x[j] = B((float(x[j])-mean)*inv*float(w[j])+float(bias[j]));
}
extern "C" void enc_layer_norm(B *x,const B *w,const B *bias,int n) {
  enc_ln<<<n,256,0,stream>>>(x,w,bias);
}
__global__ void enc_filter(const B *p,const B *w,B *out) {
  int t = blockIdx.x, j = threadIdx.x+blockIdx.y*256;
  float v = 0;
  for (int k=0;k<3;k++) {
    const B *r = p+(t+k)*2304+j;
    v += float(r[0]*r[1536])*float(w[j*3+k]);
  }
  out[t*768+j] = B(v)*p[(t+2)*2304+768+j];
}
extern "C" void enc_conv(B *p,const B *w,B *out,int n) {
  enc_filter<<<dim3(n,3),256,0,stream>>>(p,w,out);
  keep_rows<<<9,256,0,stream>>>(p,2304,2,n);
}
__global__ void enc_rotate(B *x,const B *w,int heads,int pos) {
  int j = threadIdx.x;
  x += blockIdx.x*96;
  float a = j<48 ? float(x[j]) : 0, b = j<48 ? float(x[j+48]) : 0;
  float inv = rsqrtf(sum(a*a+b*b)/96+1e-5f);
  if (j>=48) return;
  B u = B(a*inv)*w[j], v = B(b*inv)*w[j+48];
  float s,c;
  sincosf((pos+blockIdx.x/heads)*powf(1e6f,-j/48.f),&s,&c);
  x[j] = u*B(c)-v*B(s);
  x[j+48] = v*B(c)+u*B(s);
}
// One warp handles one 96-wide query over the last 32 rows.
__global__ void enc_attend(const B *q,const B *k,const B *v,B *out,int pos) {
  int h=blockIdx.x,t=h/8,i=h*96+threadIdx.x,j=(h%8/2)*96+threadIdx.x;
  int count=min(32,pos+t+1);
  float hi=-INFINITY,den=0,a[3]={};
  for (int d=0;d<count;d++) {
    int p=(31+t-d)*384+j;
    float dot=0;
    for (int z=0;z<3;z++) dot+=float(q[i+32*z])*float(k[p+32*z]);
    float score=warp_sum(dot)*.1020620726f, next=fmaxf(hi,score);
    float old=expf(hi-next), prob=expf(score-next);
    den=den*old+prob;
    for (int z=0;z<3;z++) a[z]=a[z]*old+prob*float(v[p+32*z]);
    hi=next;
  }
  for (int z=0;z<3;z++) out[i+32*z]=B(a[z]/den);
}
extern "C" void enc_attention(B *q,B *k,B *v,const B *qw,const B *kw,B *out,int pos,int n) {
  enc_rotate<<<8*n,64,0,stream>>>(q,qw,8,pos);
  enc_rotate<<<4*n,64,0,stream>>>(k+31*384,kw,4,pos);
  enc_attend<<<8*n,32,0,stream>>>(q,k,v,out,pos);
  keep_rows<<<2,256,0,stream>>>(k,384,31,n);
  keep_rows<<<2,256,0,stream>>>(v,384,31,n);
}

#include "draft.cuh"
#include "voltron.cuh"
#include "nanbeige.cuh"
#include "dflash.cuh"
#include "m85.cuh"
