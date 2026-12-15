// Adapted from go-wombat/d1-serve-fast, rust/text.cu. Copyright 2026 Go Wombat.
// Apache-2.0. Modified for causal LFM3 attention and a sliding KV ring.
// One m16n8k16 BF16 tensor-core product with FP32 sums, and a BF16 pair packed
// for its operands.
__device__ __forceinline__ void mma16816(float *c, const unsigned *a,
                                         unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned bf16x2(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<unsigned *>(&v);
}

// ldmatrix: four 8x8 BF16 matrices from shared memory into m16n8k16 fragments,
// as stored or transposed; and an asynchronous 16-byte copy from global to
// shared memory, zero-filled when invalid.
__device__ __forceinline__ void ldsm4(unsigned *r, const B *p) {
  unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}
__device__ __forceinline__ void ldsm4t(unsigned *r, const B *p) {
  unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(a));
}
__device__ __forceinline__ void copy16(B *dst, const B *src, bool valid) {
  unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a),
               "l"(src), "r"(valid ? 16 : 0));
}

// XOR the 16-byte column with the low row bits so ldmatrix reads distinct
// banks.
__device__ __forceinline__ int kv_index(int row, int col) {
  return row * 128 + (col ^ ((row & 7) * 8));
}

// Prefill uses 64 positions for one head. Split verification shares each
// KV tile across 16 position/head pairs. The draft sees its full block.
template <int T, bool full = false, int nq = 16, int nk = 4, bool gated = true,
          bool tree = false>
__global__ void __launch_bounds__(128)
    text_flash(const B *x, const B *cache, const B *gates, const int *pos,
               bool sliding, B *out, int m, int cap, float *parts = nullptr) {
  constexpr bool split = T == 32;
  __shared__ __align__(16) B ks[T * 128], vs[T * 128];
  int h = blockIdx.y, kv = h / (nq / nk), warp = threadIdx.x / 32,
      lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
  int start = *pos;
  if constexpr (split && nq == 16) {
    if (blockIdx.z * T >= start + m)
      return;
  }
  int base = blockIdx.x * 64,
      row[2] = {base + warp * 16 + g, base + warp * 16 + g + 8};
  if constexpr (split) {
    constexpr int group = nq / nk == 6 ? 2 : 4;
    h = (blockIdx.x * (blockDim.x / 32) + warp) * group + g % group;
    kv = h / (nq / nk);
    base = blockIdx.y * (16 / group);
    row[0] = base + g / group;
    row[1] = row[0] + 8 / group;
  }
  // A separate tile lets the sibling read its own KV at logical position one.
  bool sibling = tree && blockIdx.y + 1 == gridDim.y;
  if constexpr (tree) {
    if (sibling) base = 0;
    for (int i = 0; i < 2; ++i) {
      if (sibling)
        row[i] = g / 4 + 2 * i == 1 ? m - 1 : m;
      else if (row[i] == m - 1)
        row[i] = m;
    }
  }
  const unsigned *words = reinterpret_cast<const unsigned *>(x);
  unsigned q[8][4]; // the warp's 16 queries as the A operand, one register set
                    // per 16 of the 128 dimensions
  for (int j = 0; j < 8; ++j) {
    int col = h * 128 + 16 * j + 2 * t;
    for (int i = 0; i < 2; ++i) {
      q[j][i] = row[i] < m ? words[(row[i] * nq * 128 + col) / 2] : 0;
      q[j][i + 2] = row[i] < m ? words[(row[i] * nq * 128 + col + 8) / 2] : 0;
    }
  }
  int from = sliding ? max(0, start + base - 255) : 0,
      to = start + min(base + 64, m);
  if constexpr (split) {
    int span = ((start + m + T * gridDim.z - 1) / (T * gridDim.z)) * T;
    from = blockIdx.z * span;
    to = min(start + m, from + span);
  }
  float o[16][4] = {}, peak[2] = {-INFINITY, -INFINITY}, sum[2] = {};
  const float scale =
      0.08838834764831845f * 1.4426950408889634f; // 1 / sqrt(128), for exp2
  // Stage V while computing QK, then stage the next K during softmax and PV.
  auto load = [&](B *tile, int key0, int col) {
    for (int i = threadIdx.x; i < T * 16; i += blockDim.x) {
      int r = i / 16, c = i % 16 * 8, key = key0 + r;
      int source = sibling && key == start + 1 ? start + m - 1 : min(key, to - 1);
      copy16(tile + kv_index(r, c),
             cache + (split ? source : source % cap) * (nk * 128) +
                 col + kv * 128 + c,
             key < to);
    }
    asm volatile("cp.async.commit_group;");
  };
  if (from < to)
    load(ks, from, 0);
  for (int key0 = from; key0 < to; key0 += T) {
    // Finish reading the previous V before replacing it.
    __syncthreads();
    load(vs, key0, cap * (nk * 128));
    asm volatile("cp.async.wait_group 1;");
    __syncthreads();
    float s[T / 8][4] = {}; // scores for keys 8b..8b+7: rows g (0, 1) and g + 8
                            // (2, 3), keys 2t and 2t + 1
    for (int b = 0; b < T / 8; ++b)
      for (int j = 0; j < 8; j += 2) {
        unsigned k[4]; // keys 8b..8b+7: dimensions 16j.., 16j+8.., 16(j+1)..,
                       // 16(j+1)+8..
        ldsm4(k, ks + kv_index(8 * b + lane % 8,
                               16 * (j + lane / 16) + 8 * (lane / 8 % 2)));
        mma16816(s[b], q[j], k[0], k[1]);
        mma16816(s[b], q[j + 1], k[2], k[3]);
      }
    __syncthreads();
    if (key0 + T < to)
      load(ks, key0 + T, 0);
    else
      asm volatile("cp.async.commit_group;");
    float high[2] = {peak[0], peak[1]};
    bool dense = !sliding && key0 + T <= start + base;
    if (!dense) {
      for (int b = 0; b < T / 8; ++b)
        for (int e = 0; e < 4; ++e) {
          int i = e / 2, r = sibling ? 1 : row[i], local = 8 * b + 2 * t + (e & 1),
              key = key0 + local;
          if (key >= to || (!full && key > start + r) ||
              (sliding && key <= start + r - 256))
            s[b][e] = -INFINITY;
        }
    }
    for (int b = 0; b < T / 8; ++b)
      for (int e = 0; e < 4; ++e) {
        s[b][e] *= scale;
        high[e / 2] = fmaxf(high[e / 2], s[b][e]);
      }
    float factor[2];
    for (int r = 0; r < 2; ++r) {
      high[r] = fmaxf(high[r], __shfl_xor_sync(0xffffffff, high[r], 1));
      high[r] = fmaxf(high[r], __shfl_xor_sync(0xffffffff, high[r], 2));
      if (high[r] == -INFINITY)
        high[r] = 0; // nothing visible yet: zero weights, not NaN
      factor[r] = exp2f(peak[r] - high[r]);
      peak[r] = high[r];
      sum[r] *= factor[r];
    }
    unsigned p[T / 16][4];
    for (int b = 0; b < T / 8; ++b) {
      float v0 = exp2f(s[b][0] - high[0]), v1 = exp2f(s[b][1] - high[0]);
      float v2 = exp2f(s[b][2] - high[1]), v3 = exp2f(s[b][3] - high[1]);
      sum[0] += v0 + v1;
      sum[1] += v2 + v3;
      p[b / 2][b % 2 * 2] = bf16x2(v0, v1);
      p[b / 2][b % 2 * 2 + 1] = bf16x2(v2, v3);
    }
    for (int d = 0; d < 16; ++d) {
      o[d][0] *= factor[0];
      o[d][1] *= factor[0];
      o[d][2] *= factor[1];
      o[d][3] *= factor[1];
    }
    asm volatile("cp.async.wait_group 1;");
    __syncthreads();
    for (int d = 0; d < 16; d += 2)
      for (int j = 0; j < T / 16; ++j) {
        unsigned
            v[4]; // keys 16j.. and 16j+8.. for dimensions 8d.. and 8(d+1)..
        ldsm4t(v, vs + kv_index(16 * j + 8 * (lane / 8 % 2) + lane % 8,
                                8 * (d + lane / 16)));
        mma16816(o[d], p[j], v[0], v[1]);
        mma16816(o[d + 1], p[j], v[2], v[3]);
      }
  }
  for (int i = 0; i < 2; ++i) {
    sum[i] += __shfl_xor_sync(0xffffffff, sum[i], 1);
    sum[i] += __shfl_xor_sync(0xffffffff, sum[i], 2);
    if (row[i] >= m)
      continue;
    if constexpr (split) {
      float *r = parts + ((row[i] * nq + h) * gridDim.z + blockIdx.z) * 130;
      if (!t) {
        r[128] = sum[i] > 0 ? peak[i] * 0.69314718056f : -INFINITY;
        r[129] = sum[i];
      }
      for (int d = 0; d < 16; d++) {
        r[d * 8 + t * 2] = o[d][2 * i];
        r[d * 8 + t * 2 + 1] = o[d][2 * i + 1];
      }
      continue;
    }
    float gate = 1.f;
    if constexpr (gated)
      gate = float(B(1.f / (1.f + expf(-float(gates[row[i] * nq + h])))));
    float total = sum[i] > 0 ? sum[i] : 1.f; // rows that see no key stay zero
    for (int d = 0; d < 16; ++d) {
      int col = h * 128 + 8 * d + 2 * t;
      *reinterpret_cast<__nv_bfloat162 *>(out + row[i] * nq * 128 + col) =
          __floats2bfloat162_rn(float(B(o[d][2 * i] / total)) * gate,
                                float(B(o[d][2 * i + 1] / total)) * gate);
    }
  }
}
