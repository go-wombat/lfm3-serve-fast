// Voltron 1.4 Transmute M8.5, adapted to the same 128 Q6_K candidates
// used by the engine's sampler. No extra dense vocabulary projection.
namespace m85 {
struct Weights {
  const float *router;
  const float *rb;
  const signed char *classes;
  const half *cent;
  const float *conf;
  const signed char *u;
  const half *us;
  const signed char *v;
  const half *vs;
  const half *bias;
  const B *morph;
  const B *anchor;
  const B *gate;
  const B *down;
  const B *lat;
  const B *hid;
  const float *emb;
  const float *rms;
  const float *step;
  const float *ms;
  const float *boost;
  const float *view;
  const float *stalk;
  const float *omega;
  const float *ob;
  const float *rho;
  const float *eta;
  const float *out;
  const float *w0;
  const float *b0;
  const float *a0;
  const float *z0;
  const float *w1;
  const float *b1;
  const float *a1;
  const float *z1;
  const int *count;
  const half *scale;
  const signed char *value;
  const int *tokens;
  const half *prior;
};
static_assert(sizeof(Weights) == 41 * sizeof(void *));

struct Row {
  bool active, alive;
  int slot[6], chart[2], top;
  float entropy, margin, strength, safety, trust, remain, h1, weight[2], conf[8];
  float h[2048], views[8][256], scores[4096], z[2][16], morph[2048];
  float xn[2048], gu[2048], act[1024], stalk[7*32], glued[256], lat[512], delta[2048];
};
struct State {
  int past[6], count, zone;
  float acc[2048];
  Row row[8];
  B blend[8*2048];
};

__device__ float sig(float x) { return 1.f / (1.f + expf(-x)); }
__device__ float swish(float x) { return x * sig(x); }

// Only emitted tokens enter persistent history, including a promoted sibling.
__global__ void push(State *s, const int *ids, int n) {
  for (int j = 0; j < n; ++j) {
    for (int i = 5; i; --i) s->past[i] = s->past[i - 1];
    s->past[0] = ids[j];
  }
}

// Only the first row in a verification pass is guaranteed to be committed.
__global__ void route(Weights w, State *s, const B *x) {
  if (s->count >= 16) return;
  int t = threadIdx.x;
  float sq = 0, d[4] = {};
  for (int i = t; i < 2048; i += 256) {
    float a = s->acc[i] += float(x[i]);
    sq += a * a;
    for (int j = 0; j < 4; ++j) d[j] += a * w.router[2048*j+i];
  }
  float scale = rsqrtf(fmaxf(sum(sq), 1e-24f)), mx = -INFINITY;
  for (int j = 0; j < 4; ++j) {
    d[j] = sum(d[j]) * scale + w.rb[j];
    mx = fmaxf(mx, d[j]);
  }
  if (!t && ++s->count == 16) {
    float z = 0;
    for (float &v : d) z += (v = expf(v - mx));
    s->zone = d[0] > .5f*z ? 0 : d[1] > .5f*z ? 1 : 2;
  }
}

struct Top2 {
  float a, b;
  int i, j;
  __device__ void add(float x, int k) {
    if (x > a) { b = a; j = i; a = x; i = k; }
    else if (x > b) { b = x; j = k; }
  }
};
__device__ Top2 top2(const float *values, int n) {
  __shared__ Top2 buf[128];
  int t = threadIdx.x;
  Top2 pair{-INFINITY, -INFINITY, -1, -1};
  for (int i = t; i < n; i += 128) pair.add(values[i], i);
  buf[t] = pair;
  for (int d = 64; d; d >>= 1) {
    __syncthreads();
    if (t < d) {
      Top2 p = buf[t+d];
      buf[t].add(p.a, p.i);
      buf[t].add(p.b, p.j);
    }
  }
  __syncthreads();
  return buf[0];
}

__device__ void lookup(Weights w, State *s, Row &r, const int *ids, int row, bool sibling) {
  int c[6], mapped[6], next[2] = {1000000, 1000016};
  for (int i = 0; i < 6; ++i) {
    int pos = sibling ? 1 - i : row - i;
    c[i] = pos > 0 ? ids[sibling ? row : pos] : s->past[-pos];
    mapped[i] = c[i];
    int cls = w.classes[c[i]];
    if (cls == 1 || cls == 2) {
      int j = 0;
      while (j < i && c[j] != c[i]) ++j;
      mapped[i] = j == i ? next[cls-1]++ : mapped[j];
    }
  }
  int id = c[0];
  bool boundary = id == 207 || id == 8 || id == 124901 || id == 124902 || id == 318;
  float safe = sig((r.entropy-.38f)*4.5f) * (.2f + .8f*sig((2.4f-r.margin)*1.5f));
  r.safety = fminf(1.5f, safe * (boundary ? 1.f + *w.boost : 1.f));
  constexpr int order[] = {2,3,4,6,3,5}, offset[] = {0,17,37,73,131,257};
  for (int v = 0; v < 6; ++v) {
    unsigned long long h = 1469598103934665603ull;
    for (int k = 0; k < order[v]; ++k)
      h = (h ^ ((v < 4 ? c[k] : mapped[k]) + offset[k])) * 1099511628211ull;
    int slot = (v << 20) + ((h ^ (h >> 33)) & 0xfffff);
    r.slot[v] = slot;
    float logc = log1pf(w.count[slot]);
    r.conf[v] = logc / (logc + 2);
  }
  r.conf[7] = 1.f;
}

__global__ void gather(Weights w, State *s, const B *x, const float *scores,
                       const int *proposals, bool branch) {
  int row = blockIdx.x, t = threadIdx.x;
  Row &r = s->row[row];
  if (!t) r.active = r.alive = false;
  if (!s->zone) return;
  scores += row * 128000;
  Top2 pair = top2(scores, 128);
  float margin = pair.a - pair.b;
  bool math = s->zone == 1;
  if (margin >= (math ? 2.f : 2.8f)) return;
  float z = scores[t] - pair.a, p = expf(z), total = sum(p);
  float ent = logf(total) - sum(z * p) / total;
  if (ent <= (math ? .75f : .4f)) return;
  if (!t) {
    r.active = r.alive = true;
    r.entropy = ent;
    r.margin = margin;
    r.top = pair.i;
    r.remain = 1.f;
    r.strength = math ? .2f*sig((ent-1.25f)/.28f)*sig((1.65f-margin)/.5f)
                      : .05f+.14f*sig((ent-1.f)/.28f)*sig((1.9f-margin)/.5f);
    lookup(w, s, r, proposals, row, branch && row+1 == gridDim.x);
  }
  __syncthreads();
  for (int i = t; i < 2048; i += 128) r.h[i] = float(x[row*2048+i]);
  for (int v = 0; v < 6; ++v) {
    int slot = r.slot[v];
    float scale = r.conf[v] > 0 ? float(w.scale[slot]) : 0;
    for (int j = t; j < 256; j += 128)
      r.views[v][j] = scale * w.value[slot*256+j];
  }
}

// One warp per output for the adapter's small batched matrix products.
template<int K, class T>
__device__ float dot(const T *weight, const float *input, int out) {
  float v = 0;
  for (int i = threadIdx.x % 32; i < K; i += 32)
    v += float(weight[out*K+i]) * input[i];
  return warp_sum(v);
}

__global__ void centroids(Weights w, State *s) {
  Row &r = s->row[blockIdx.y];
  if (!r.alive) return;
  int i = blockIdx.x*8 + threadIdx.x/32;
  float a = dot<2048>(w.cent, r.h, i);
  if (!(threadIdx.x%32)) r.scores[i] = a;
}

__global__ void select_charts(Weights w, State *s, int k) {
  Row &r = s->row[blockIdx.x];
  if (!r.alive) return;
  int t = threadIdx.x;
  Top2 pair = top2(r.scores, 4096);
  float sq = 0, emb = 0;
  for (int i = t; i < 2048; i += 128) {
    float x = r.h[i], y = x + w.emb[k*2048+i];
    sq += x*x;
    emb += y*y;
    r.xn[i] = y;
  }
  float inv = rsqrtf(sum(sq) + 1e-12f), rms = rsqrtf(sum(emb)/2048 + 1e-5f);
  for (int i = t; i < 2048; i += 128) r.xn[i] *= rms * w.rms[i];
  if (!t) {
    float a = sig((pair.a - pair.b) * inv / .05f);
    r.chart[0] = pair.i; r.chart[1] = pair.j;
    r.weight[0] = a; r.weight[1] = 1.f-a;
    r.conf[6] = a * w.conf[pair.i] + (1.f-a) * w.conf[pair.j];
  }
}

__global__ void project(Weights w, State *s) {
  Row &r = s->row[blockIdx.y];
  if (!r.alive) return;
  int t = threadIdx.x, c = blockIdx.x / 16, j = blockIdx.x % 16;
  int chart = r.chart[c];
  float z = 0;
  for (int i = t; i < 2048; i += 256)
    z += r.h[i] * float(w.u[(chart*2048+i)*16+j]);
  z = sum(z);
  if (!t) r.z[c][j] = z * float(w.us[chart]);
}
__global__ void expand(Weights w, State *s) {
  Row &r = s->row[blockIdx.y];
  if (!r.alive) return;
  int i = blockIdx.x*256 + threadIdx.x;
  float out = 0;
  for (int c = 0; c < 2; ++c) {
    int chart = r.chart[c];
    float a = 0;
    for (int j = 0; j < 16; ++j)
      a += r.z[c][j] * float(w.v[(chart*16+j)*2048+i]);
    out += r.weight[c] * (a * float(w.vs[chart]) + float(w.bias[chart*2048+i]));
  }
  r.morph[i] = out;
}

__global__ void encode(Weights w, State *s) {
  Row &r = s->row[blockIdx.y];
  if (!r.alive) return;
  int i = blockIdx.x*8 + threadIdx.x/32;
  if (i < 512) {
    float a = i < 256 ? dot<2048>(w.morph, r.morph, i) : dot<2048>(w.anchor, r.h, i-256);
    if (!(threadIdx.x%32)) r.views[6+i/256][i%256] = a;
  } else {
    i -= 512;
    float a = dot<2048>(w.gate, r.xn, i);
    if (!(threadIdx.x%32)) r.gu[i] = a;
  }
}


// One warp evaluates a 32-wide, two-layer scalar head.
template<int N>
__device__ float mlp(const float (&x)[N], const float *w, const float *b,
                     const float *a, const float *z) {
  int i = threadIdx.x % 32;
  float v = b[i];
  for (int j = 0; j < N; ++j) v += w[i*N+j] * x[j];
  return sig(warp_sum(swish(v)*a[i]) + *z);
}
__device__ float unit(float x) { return x * rsqrtf(fmaxf(warp_sum(x*x), 1e-24f)); }

// The release imports moonshot_m7 without shipping it. Reconstruct the
// anchored variant from topos_morphism.py: keep the student fixed, add
// normalized margin and student agreement to the five published features.
__global__ void glue(Weights w, State *s) {
  Row &r = s->row[blockIdx.x];
  if (!r.alive) return;
  int t = threadIdx.x, i = t/32, d = t%32;
  __shared__ float st[8][32], chi[8][8], sync_w[8][8], p[8][8][32];
  float a = 0;
  for (int l = 0; l < 256; ++l) a += r.views[i][l] * w.stalk[d*256+l];
  st[i][d] = unit(a);
  __syncthreads();
  if (d < 8) {
    float z = w.ob[d];
    for (int l = 0; l < 32; ++l) z += w.omega[d*32+l] * st[i][l];
    chi[i][d] = sig(z);
  }
  __syncthreads();
  if (d < 8) {
    float v = 0;
    for (int l = 0; l < 8; ++l) {
      float gate = sig(6.f*(chi[d][l]-chi[i][l]));
      v += gate + (1.f-gate)*chi[d][l];
    }
    sync_w[i][d] = i == d ? 0.f : r.conf[i]*r.conf[d]*v/8;
  }
  __syncthreads();
  float error = 0, den = 0;
  for (int pass = 0; pass < 2; ++pass) {
    for (int j = 0; j < 8; ++j) {
      float v = 0;
      const float *mat = w.rho + (i*8+j)*1024;
      for (int l = 0; l < 32; ++l) v += st[i][l] * mat[l*32+d];
      p[i][j][d] = v;
    }
    __syncthreads();
    float pull = 0;
    for (int j = 0; j < 8; ++j) {
      const float *mat = w.rho + (i*8+j)*1024;
      float v = 0;
      for (int l = 0; l < 32; ++l) v += (p[i][j][l]-p[j][i][l]) * mat[d*32+l];
      pull += sync_w[i][j]*v;
      if (pass) {
        float e = p[i][j][d]-p[j][i][d];
        error += sync_w[i][j]*e*e;
        if (!d) den += sync_w[i][j];
      }
    }
    __syncthreads();
    if (i < 7) st[i][d] = unit(st[i][d] - (*w.eta/8)*pull);
    __syncthreads();
  }
  if (i < 7) r.stalk[t] = st[i][d];
  float agree = 0, total = 0;
  if (i < 7) {
    for (int j = 0; j < 7; ++j) {
      float weight = i == j ? 0.f : r.conf[i]*r.conf[j];
      agree += weight*st[i][d]*st[j][d];
      if (!d) total += weight;
    }
  }
  float h1 = sum(error), norm = sum(den);
  h1 /= fmaxf(norm, .0001f);
  float avg = sum(agree), denom = sum(total);
  float anc = sum(i < 7 ? r.conf[i]*st[i][d]*st[7][d] : 0.f);
  if (!i) {
    float c = 0, hi = 0;
    for (int j = 0; j < 7; ++j) {
      c += r.conf[j];
      hi = fmaxf(hi, r.conf[j]);
    }
    float features[] = {h1, c/7, hi, r.entropy/10, avg/fmaxf(denom,.0001f),
                        r.margin/10, anc/fmaxf(c,.0001f)};
    float trust = mlp(features, w.w0, w.b0, w.a0, w.z0);
    if (!d) {
      r.h1 = h1;
      r.trust = hi > .01f ? fminf(1.f, trust*r.safety) : 0.f;
    }
  }
  for (int j = t; j < 1024; j += 256) r.act[j] = swish(r.gu[j]) * r.gu[j+1024];
}

__global__ void output(Weights w, State *s) {
  Row &r = s->row[blockIdx.y];
  if (!r.alive) return;
  int j = blockIdx.x*8 + threadIdx.x/32;
  float a = dot<224>(w.out, r.stalk, j);
  if (!(threadIdx.x%32)) r.glued[j] = a;
}
__global__ void latent(Weights w, State *s) {
  Row &r = s->row[blockIdx.y];
  if (!r.alive) return;
  int j = blockIdx.x*8 + threadIdx.x/32;
  float a = dot<256>(w.lat, r.glued, j);
  if (!(threadIdx.x%32)) r.lat[j] = swish(a);
}
__global__ void refine(Weights w, State *s) {
  Row &r = s->row[blockIdx.y];
  if (!r.alive) return;
  int j = blockIdx.x*8 + threadIdx.x/32;
  float a = dot<1024>(w.down, r.act, j) + dot<512>(w.hid, r.lat, j);
  if (!(threadIdx.x%32)) r.delta[j] = a + *w.ms * r.morph[j];
}
__global__ void step(Weights w, State *s, int k) {
  Row &r = s->row[blockIdx.x];
  if (!r.alive) return;
  int t = threadIdx.x;
  float a = 0, b = 0;
  for (int i = t; i < 2048; i += 256) {
    a += r.h[i]*r.h[i];
    b += r.delta[i]*r.delta[i];
  }
  float in = sqrtf(sum(a)/2048 + 1e-6f);
  float change = sum(b)/2048;
  float scale = r.trust * w.step[k] * (.16f*in) / (sqrtf(change+1e-6f) + .16f*in);
  for (int i = t; i < 2048; i += 256) r.h[i] += scale*r.delta[i];
  if (t < 32) {
    float ratio = sqrtf(scale*scale*change + 1e-8f) / in;
    float f[] = {fminf(4.f,r.h1), r.entropy/10, r.margin/10, fminf(1.f,ratio), (k+1)*.25f};
    float halt = mlp(f, w.w1, w.b1, w.a1, w.z1);
    if (!t) {
      r.remain *= 1.f-halt;
      r.alive = r.remain > .2f && r.entropy >= .75f;
    }
  }
}

__global__ void blend(State *s, const B *x) {
  int row = blockIdx.x;
  Row &r = s->row[row];
  for (int i = threadIdx.x; i < 2048; i += 256) {
    float a = float(x[row*2048+i]);
    s->blend[row*2048+i] = B(r.active ? a + r.strength*(r.h[i]-a) : a);
  }
}
__global__ void correct(Weights w, State *s, const int *candidates, float *scores) {
  int row = blockIdx.x, t = threadIdx.x;
  Row &r = s->row[row];
  if (!r.active) return;
  scores += row * 128000;
  int id = candidates[row*32000+t];
  float v = scores[128+t], hi = 0;
  for (int j = 0; j < 6; ++j) {
    hi = fmaxf(hi, r.conf[j]);
    if (r.conf[j] <= .42f) continue;
    int start = r.slot[j]*8;
    for (int i = start; i < start+8; ++i)
      if (w.tokens[i] == id)
        v += r.strength * r.trust * r.conf[j] * w.view[j] * float(w.prior[i]);
  }
  __shared__ float updated, gamma[128];
  if (t == r.top) updated = v;
  __syncthreads();
  float base = scores[t], margin = scores[r.top] - base;
  float delta = v-base, p = expf(-margin), z = sum(p);
  float mean = sum(p*delta)/z, var = fmaxf(0.f, sum(p*delta*delta)/z - mean*mean);
  float cap = .015f + .18f*sig((r.entropy-1.05f)/.3f);
  bool protect = r.margin > 1.6f && (r.h1 > .35f || hi < .45f);
  gamma[t] = protect && v > updated ? .85f*margin/(margin+v-updated+1e-6f) : 1.f;
  for (int d = 64; d; d >>= 1) {
    __syncthreads();
    if (t < d) gamma[t] = fminf(gamma[t], gamma[t+d]);
  }
  __syncthreads();
  scores[t] = base + fminf(gamma[0], sqrtf(2*cap/(var+1e-8f)))*delta;
}
} // namespace m85

extern "C" size_t m85_bytes() { return sizeof(m85::State); }
extern "C" void m85_push(m85::State *s, const int *ids, int n) {
  m85::push<<<1,1,0,stream>>>(s, ids, n);
}
extern "C" void m85_apply(const void *const *ptr, m85::State *s, const U *head,
                           const B *x, float *scores, int *tmp, const int *proposals,
                           int *ids, int *pos, int n, bool branch) {
  m85::Weights w;
  std::memcpy(&w, ptr, sizeof(w));
  m85::route<<<1,256,0,stream>>>(w,s,x);
  m85::gather<<<n,128,0,stream>>>(w,s,x,scores,proposals,branch);
  // Fixed launches for CUDA Graph replay. Halted rows skip the computation.
  for (int k = 0; k < 4; ++k) {
    m85::centroids<<<dim3(512,n),256,0,stream>>>(w,s);
    m85::select_charts<<<n,128,0,stream>>>(w,s,k);
    m85::project<<<dim3(32,n),256,0,stream>>>(w,s);
    m85::expand<<<dim3(8,n),256,0,stream>>>(w,s);
    m85::encode<<<dim3(320,n),256,0,stream>>>(w,s);
    m85::glue<<<n,256,0,stream>>>(w,s);
    m85::output<<<dim3(32,n),256,0,stream>>>(w,s);
    m85::latent<<<dim3(64,n),256,0,stream>>>(w,s);
    m85::refine<<<dim3(256,n),256,0,stream>>>(w,s);
    m85::step<<<n,256,0,stream>>>(w,s,k);
  }
  int *candidates = tmp + shortlist_offset;
  m85::blend<<<n,256,0,stream>>>(s,x);
  rescore<<<dim3(128,n),256,0,stream>>>(head, s->blend, candidates, scores+128);
  m85::correct<<<n,128,0,stream>>>(w,s,candidates,scores);
  // The original head has already advanced the cache position.
  pickbest<<<n,128,0,stream>>>(scores, candidates, ids, pos, 0);
}
