// Position-indexed rings let the verifier overwrite rejected proposals.
namespace voltron {
constexpr int ring = 2048;
__global__ void remember(const int *ids, const int *pos, int *history, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) history[(*pos + i) % ring] = ids[i];
}

__global__ void lookup(const int *history, const int *pos, const long long *hash,
                       const B *table, B *out, int width) {
  int t = blockIdx.x, p = *pos + t;
  int h = blockIdx.y * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  long long row = 0;
  if (!lane) {
    long long key = history[p % ring] * hash[0];
    bool boundary = false;
    for (int i = 1; i < 2 + h / 8; ++i) {
      int id = p >= i && !boundary ? history[(p - i) % ring] : 124900;
      boundary = id == 124900 || id == 124893;
      key ^= (boundary ? 124900 : id) * hash[i];
    }
    long long size = hash[4 + h];
    row = ((key % size) + size) % size + hash[28 + h];
  }
  row = __shfl_sync(~0u, row, 0);
  for (int i = lane; i < width; i += 32)
    out[(t * 24 + h) * width + i] = table[row * width + i];
}

__global__ void gate(const B *x, const B *kv, const B *w, B *state,
                     const int *ids, const int *pos) {
  int t = blockIdx.x, j = threadIdx.x;
  x += t * 2048;
  kv += t * 4096;
  float xx = 0, kk = 0;
  for (int i = j; i < 2048; i += 256) {
    xx += float(x[i]) * float(x[i]);
    kk += float(kv[i]) * float(kv[i]);
  }
  float sx = rsqrtf(sum(xx) / 2048 + 1e-5f);
  float sk = rsqrtf(sum(kk) / 2048 + 1e-5f);
  float match = 0, domain = 0;
  for (int i = j; i < 2048; i += 256) {
    B q = B(float(x[i]) * sx), k = B(float(kv[i]) * sk);
    match += float((k * w[i]) * (q * w[2048+i]));
    domain += float(q * w[4096+i]) * float(w[6144+i]);
  }
  float m = float(B(float(B(sum(match))) * 0.0220970869f));
  float d = float(B(sum(domain) + float(w[8192])));
  float g = copysignf(sqrtf(fmaxf(fabsf(m), 1e-6f)), m);
  B a = B(1.f / (1.f + expf(-g))) * B(1.f / (1.f + expf(-d)));
  if (ids[t] == 124893) a = B(0.f);
  state += ((*pos + t) % ring) * 2048;
  for (int i = j; i < 2048; i += 256) state[i] = a * kv[2048+i];
}

__global__ void inject(B *x, const B *state, const B *w, const int *pos) {
  int t = blockIdx.y, p = *pos + t, i = blockIdx.x * 256 + threadIdx.x;
  float v = 0;
  for (int j = 0; j < 4; ++j) {
    int k = p - 6 + 2*j;
    if (k >= 0) v += float(state[(k % ring)*2048+i]) * float(w[4*i+j]);
  }
  v = float(B(v));
  x[t*2048+i] += B(v / (1.f + expf(-v)));
}
}
extern "C" int host_table(void **p, const void *data, size_t bytes) {
  CHECK(cudaHostAlloc(p, bytes, cudaHostAllocMapped));
  memcpy(*p, data, bytes);
  return 0;
}
extern "C" void free_table(void *p) { cudaFreeHost(p); }
extern "C" void remember_ids(const int *ids, const int *pos, int *history, int n) {
  voltron::remember<<<(n+255)/256,256,0,stream>>>(ids,pos,history,n);
}
extern "C" int ngram(B *x, B *emb, B *kv, const int *ids, const int *pos,
                     const int *history, const long long *hash, const B *table,
                     const B *proj, const B *weights, B *state, int dim, int n) {
  voltron::lookup<<<dim3(n,3),256,0,stream>>>(history,pos,hash,table,emb,dim/24);
  int err = audio_mm(proj,emb,kv,4096,dim,n);
  if (err) return err;
  voltron::gate<<<n,256,0,stream>>>(x,kv,weights,state,ids,pos);
  voltron::inject<<<dim3(8,n),256,0,stream>>>(x,state,weights+8193,pos);
  return cudaPeekAtLastError();
}
