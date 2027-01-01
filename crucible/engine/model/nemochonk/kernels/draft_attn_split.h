// SPDX-License-Identifier: Apache-2.0
// Split-K cooperative FlashAttention kernels for NemoChonk DFlash 2 drafters (included by dflash2_kernels.hip).
// Supports q_rows < block_size (L4 16->8 truncation while preserving 16-row self-KV), adaptive 5/10/15 split-KV
// occupancy on long windows (adapted from SGLang #58863), zero-array 2-pass stage-2 merge (0 spills), and FP32/BF16.
#pragma once

template <typename ActT>
__device__ __forceinline__ void LoadQkvSelfTile(const ActT* __restrict__ qkv, size_t base, int kvd, int head_dim,
                                                int t_tok, int t_seg, int seg, uint16_t (&k_lds)[16][128],
                                                uint16_t (&v_lds)[16][128]) {
  if constexpr (std::is_same_v<ActT, uint16_t>) {
    if (head_dim == 128) {
      *reinterpret_cast<U32x4*>(&k_lds[t_tok][t_seg * 8]) = *reinterpret_cast<const U32x4*>(qkv + base);
      *reinterpret_cast<U32x4*>(&v_lds[t_tok][t_seg * 8]) = *reinterpret_cast<const U32x4*>(qkv + base + kvd);
    } else {
      for (int j = 0; j < seg; ++j) {
        k_lds[t_tok][t_seg * seg + j] = qkv[base + j];
        v_lds[t_tok][t_seg * seg + j] = qkv[base + kvd + j];
      }
    }
  } else {
    if (head_dim == 128) {
      const float4 ka = *reinterpret_cast<const float4*>(qkv + base);
      const float4 kb = *reinterpret_cast<const float4*>(qkv + base + 4);
      const float4 va = *reinterpret_cast<const float4*>(qkv + base + kvd);
      const float4 vb = *reinterpret_cast<const float4*>(qkv + base + kvd + 4);
      *reinterpret_cast<U32x4*>(&k_lds[t_tok][t_seg * 8]) = {
          (__float_as_uint(ka.x) >> 16) | (__float_as_uint(ka.y) & 0xFFFF0000u),
          (__float_as_uint(ka.z) >> 16) | (__float_as_uint(ka.w) & 0xFFFF0000u),
          (__float_as_uint(kb.x) >> 16) | (__float_as_uint(kb.y) & 0xFFFF0000u),
          (__float_as_uint(kb.z) >> 16) | (__float_as_uint(kb.w) & 0xFFFF0000u)};
      *reinterpret_cast<U32x4*>(&v_lds[t_tok][t_seg * 8]) = {
          (__float_as_uint(va.x) >> 16) | (__float_as_uint(va.y) & 0xFFFF0000u),
          (__float_as_uint(va.z) >> 16) | (__float_as_uint(va.w) & 0xFFFF0000u),
          (__float_as_uint(vb.x) >> 16) | (__float_as_uint(vb.y) & 0xFFFF0000u),
          (__float_as_uint(vb.z) >> 16) | (__float_as_uint(vb.w) & 0xFFFF0000u)};
    } else {
      for (int j = 0; j < seg; ++j) {
        k_lds[t_tok][t_seg * seg + j] = NemoDFlashF32ToBf16(qkv[base + j]);
        v_lds[t_tok][t_seg * seg + j] = NemoDFlashF32ToBf16(qkv[base + kvd + j]);
      }
    }
  }
}

template <typename ActT>
__device__ __forceinline__ void BlockAttnSplitImpl(const ActT* __restrict__ qkv, int qkv_stride,
                                                   const BatchSlotDesc* __restrict__ descs, int layer, int q_heads,
                                                   int kv_heads, int head_dim, int block_size, int q_rows, int window,
                                                   bool is_causal, int n_splits, float* __restrict__ partial_out,
                                                   float* __restrict__ partial_ml) {
  __shared__ uint16_t k_lds[16][128];
  __shared__ uint16_t v_lds[16][128];

  const int tid = int(threadIdx.x), wave = tid >> 5, lane = tid & 31;
  const int t_tok = tid >> 4, t_seg = tid & 15;
  const int qh = int(blockIdx.x), r_base = int(blockIdx.y) * 8;
  const int slot = int(blockIdx.z) / n_splits;
  const int sp = int(blockIdx.z) % n_splits;
  const int r = r_base + wave;
  const bool row_live = (r < q_rows);
  const int kvh = qh / (q_heads / kv_heads), kvd = kv_heads * head_dim, q_dim = q_heads * head_dim;
  const int per = head_dim >> 5;
  const float scale = rsqrtf(float(head_dim));
  const int row0 = slot * block_size, row = row0 + r;

  const auto& desc = descs[slot];
  const uint16_t* k_ring = desc.k_ring[layer];
  const uint16_t* v_ring = desc.v_ring[layer];
  const int pos = desc.pos, ctx_rows = desc.ctx_rows[layer];
  const int wg_first = max(pos - ctx_rows, pos + r_base - window + 1);
  const int wg_ctx = max(0, pos - wg_first);
  // HIP-Graph-safe dynamic gating: keep short contexts at 1 or kAttnSplits (5), full n_splits (10/15) for >= 1024.
  const int active_splits = (wg_ctx < 256) ? 1 : ((wg_ctx < 1024) ? min(n_splits, kAttnSplits) : n_splits);

  if (sp >= active_splits) {
    if (row_live && lane == 0) {
      const size_t ml_idx = ((size_t(row) * size_t(q_heads) + size_t(qh)) * size_t(n_splits) + size_t(sp)) * 2u;
      partial_ml[ml_idx + 0] = -INFINITY;
      partial_ml[ml_idx + 1] = 0.0f;
    }
    return;
  }

  float qv[4] = {}, acc[4] = {};
  if (row_live) {
    const ActT* qp = qkv + size_t(row) * size_t(qkv_stride) + size_t(qh) * head_dim + size_t(lane) * per;
    if constexpr (std::is_same_v<ActT, uint16_t>) {
      if (per == 4) {
        const uint2 qw = *reinterpret_cast<const uint2*>(qp);
        qv[0] = __uint_as_float(qw.x << 16);
        qv[1] = __uint_as_float(qw.x & 0xFFFF0000u);
        qv[2] = __uint_as_float(qw.y << 16);
        qv[3] = __uint_as_float(qw.y & 0xFFFF0000u);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (j < per) qv[j] = NemoDFlashBf16ToF32(qp[j]);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (j < per) qv[j] = qp[j];
    }
  }

  float m = -INFINITY, l = 0.0f;
  auto step_lds = [&](int tk) {
    float d = 0.0f, vv[4] = {};
    if (per == 4) {
      const uint2 kw = *reinterpret_cast<const uint2*>(&k_lds[tk][lane * 4]);
      const uint2 vw = *reinterpret_cast<const uint2*>(&v_lds[tk][lane * 4]);
      d = fmaf(qv[0], __uint_as_float(kw.x << 16),
               fmaf(qv[1], __uint_as_float(kw.x & 0xFFFF0000u),
                    fmaf(qv[2], __uint_as_float(kw.y << 16), qv[3] * __uint_as_float(kw.y & 0xFFFF0000u))));
      vv[0] = __uint_as_float(vw.x << 16);
      vv[1] = __uint_as_float(vw.x & 0xFFFF0000u);
      vv[2] = __uint_as_float(vw.y << 16);
      vv[3] = __uint_as_float(vw.y & 0xFFFF0000u);
    } else {
      const int off = lane * per;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (j < per) {
          d += qv[j] * NemoDFlashBf16ToF32(k_lds[tk][off + j]);
          vv[j] = NemoDFlashBf16ToF32(v_lds[tk][off + j]);
        }
      }
    }
    const float s = crucible::WaveSum(d) * scale;
    const float m_new = fmaxf(m, s);
    const float alpha = l > 0.0f ? __expf(m - m_new) : 0.0f;
    const float beta = __expf(s - m_new);
    l = fmaf(l, alpha, beta);
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = fmaf(acc[j], alpha, beta * vv[j]);
    m = m_new;
  };

  const int r_first = max(pos - ctx_rows, pos + r - window + 1);
  const int seg = head_dim >> 4;
  int p_lo = wg_first, p_hi = pos;
  if (active_splits > 1) {
    const int n_tiles = (wg_ctx + 15) >> 4;
    p_lo = wg_first + (((sp * n_tiles) / active_splits) << 4);
    p_hi = min(pos, wg_first + ((((sp + 1) * n_tiles) / active_splits) << 4));
  }
  for (int p0 = p_lo; p0 < p_hi; p0 += 16) {
    const int tile_n = min(16, p_hi - p0);
    if (t_tok < tile_n) {
      const size_t row_off =
          size_t((p0 + t_tok) % window) * size_t(kvd) + size_t(kvh) * size_t(head_dim) + size_t(t_seg) * seg;
      if (head_dim == 128) {
        *reinterpret_cast<U32x4*>(&k_lds[t_tok][t_seg * 8]) = *reinterpret_cast<const U32x4*>(k_ring + row_off);
        *reinterpret_cast<U32x4*>(&v_lds[t_tok][t_seg * 8]) = *reinterpret_cast<const U32x4*>(v_ring + row_off);
      } else {
        for (int j = 0; j < seg; ++j) {
          k_lds[t_tok][t_seg * seg + j] = k_ring[row_off + j];
          v_lds[t_tok][t_seg * seg + j] = v_ring[row_off + j];
        }
      }
    }
    __syncthreads();
    if (row_live) {
      for (int tk = 0; tk < tile_n; ++tk)
        if (p0 + tk >= r_first) step_lds(tk);
    }
    __syncthreads();
  }

  if (sp == active_splits - 1) {
    if (t_tok < block_size) {
      const size_t base = size_t(row0 + t_tok) * size_t(qkv_stride) + size_t(q_dim) + size_t(kvh) * size_t(head_dim) +
                          size_t(t_seg) * seg;
      LoadQkvSelfTile(qkv, base, kvd, head_dim, t_tok, t_seg, seg, k_lds, v_lds);
    }
    __syncthreads();
    if (row_live) {
      const int blk_end = is_causal ? (r + 1) : block_size;
      for (int jrow = 0; jrow < blk_end; ++jrow) step_lds(jrow);
    }
  }

  if (row_live) {
    const size_t p_idx = (size_t(row) * size_t(q_heads) + size_t(qh)) * size_t(n_splits) + size_t(sp);
    if (lane == 0) {
      partial_ml[p_idx * 2u + 0] = m;
      partial_ml[p_idx * 2u + 1] = l;
    }
    float* dst = partial_out + p_idx * size_t(head_dim) + size_t(lane) * per;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (j < per) dst[j] = acc[j];
  }
}

template <typename ActT>
__device__ __forceinline__ void BlockAttnMergeImpl(const float* __restrict__ partial_out,
                                                   const float* __restrict__ partial_ml, int q_heads, int head_dim,
                                                   int block_size, int q_rows, int n_splits, ActT* __restrict__ out) {
  const int qh = int(blockIdx.x), r = int(blockIdx.y), slot = int(blockIdx.z), lane = int(threadIdx.x);
  if (r >= q_rows) return;
  const int row = slot * block_size + r;
  const int per = head_dim >> 5;
  const size_t base = (size_t(row) * size_t(q_heads) + size_t(qh)) * size_t(n_splits);

  // Zero-array 2-pass combine (adapted from SGLang #58863): 0 spills / 0 scratch up to kAttnMaxSplits=15, 0-ULP exact.
  float m_max = -INFINITY;
  for (int sp = 0; sp < n_splits; ++sp) {
    const float ls = partial_ml[(base + size_t(sp)) * 2u + 1];
    if (ls > 0.0f) m_max = fmaxf(m_max, partial_ml[(base + size_t(sp)) * 2u + 0]);
  }
  float l_tot = 0.0f;
  float acc[4] = {};
  for (int sp = 0; sp < n_splits; ++sp) {
    const float ls = partial_ml[(base + size_t(sp)) * 2u + 1];
    if (ls > 0.0f) {
      const float w = __expf(partial_ml[(base + size_t(sp)) * 2u + 0] - m_max);
      l_tot = fmaf(ls, w, l_tot);
      if (w > 0.0f) {
        const float* src = partial_out + (base + size_t(sp)) * size_t(head_dim) + size_t(lane) * per;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (j < per) acc[j] = fmaf(w, src[j], acc[j]);
      }
    }
  }
  const float inv_l = l_tot > 0.0f ? (1.0f / l_tot) : 0.0f;
  ActT* dst = out + (size_t(row) * size_t(q_heads) + size_t(qh)) * size_t(head_dim) + size_t(lane) * per;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j < per) {
      if constexpr (std::is_same_v<ActT, uint16_t>) dst[j] = NemoDFlashF32ToBf16(acc[j] * inv_l);
      else dst[j] = NemoDFlashRoundBf16(acc[j] * inv_l);
    }
  }
}

__global__ void __launch_bounds__(256) BlockAttnBatchKernel(const float* __restrict__ qkv, int qkv_stride,
                                                            const BatchSlotDesc* __restrict__ descs, int layer,
                                                            int q_heads, int kv_heads, int head_dim, int block_size,
                                                            int q_rows, int window, bool is_causal,
                                                            float* __restrict__ out) {
  __shared__ uint16_t k_lds[16][128];
  __shared__ uint16_t v_lds[16][128];
  const int tid = int(threadIdx.x), wave = tid >> 5, lane = tid & 31;
  const int t_tok = tid >> 4, t_seg = tid & 15;
  const int qh = int(blockIdx.x), r_base = int(blockIdx.y) * 8, slot = int(blockIdx.z);
  const int r = r_base + wave;
  const bool row_live = (r < q_rows);
  const int kvh = qh / (q_heads / kv_heads), kvd = kv_heads * head_dim, q_dim = q_heads * head_dim;
  const int per = head_dim >> 5;
  const float scale = rsqrtf(float(head_dim));
  const int row0 = slot * block_size, row = row0 + r;
  const auto& desc = descs[slot];
  const uint16_t *k_ring = desc.k_ring[layer], *v_ring = desc.v_ring[layer];
  const int pos = desc.pos, ctx_rows = desc.ctx_rows[layer];

  float qv[4] = {}, acc[4] = {};
  if (row_live) {
    const float* qp = qkv + size_t(row) * size_t(qkv_stride) + size_t(qh) * head_dim + size_t(lane) * per;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (j < per) qv[j] = qp[j];
  }

  float m = -INFINITY, l = 0.0f;
  auto step_lds = [&](int tk) {
    float d = 0.0f, vv[4] = {};
    if (per == 4) {
      const uint2 kw = *reinterpret_cast<const uint2*>(&k_lds[tk][lane * 4]);
      const uint2 vw = *reinterpret_cast<const uint2*>(&v_lds[tk][lane * 4]);
      d = fmaf(qv[0], __uint_as_float(kw.x << 16),
               fmaf(qv[1], __uint_as_float(kw.x & 0xFFFF0000u),
                    fmaf(qv[2], __uint_as_float(kw.y << 16), qv[3] * __uint_as_float(kw.y & 0xFFFF0000u))));
      vv[0] = __uint_as_float(vw.x << 16);
      vv[1] = __uint_as_float(vw.x & 0xFFFF0000u);
      vv[2] = __uint_as_float(vw.y << 16);
      vv[3] = __uint_as_float(vw.y & 0xFFFF0000u);
    } else {
      const int off = lane * per;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (j < per) {
          d += qv[j] * NemoDFlashBf16ToF32(k_lds[tk][off + j]);
          vv[j] = NemoDFlashBf16ToF32(v_lds[tk][off + j]);
        }
      }
    }
    const float s = crucible::WaveSum(d) * scale;
    const float m_new = fmaxf(m, s);
    const float alpha = l > 0.0f ? __expf(m - m_new) : 0.0f;
    const float beta = __expf(s - m_new);
    l = fmaf(l, alpha, beta);
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = fmaf(acc[j], alpha, beta * vv[j]);
    m = m_new;
  };

  const int wg_first = max(pos - ctx_rows, pos + r_base - window + 1);
  const int r_first = max(pos - ctx_rows, pos + r - window + 1);
  const int seg = head_dim >> 4;
  for (int p0 = wg_first; p0 < pos; p0 += 16) {
    const int tile_n = min(16, pos - p0);
    if (t_tok < tile_n) {
      const size_t row_off =
          size_t((p0 + t_tok) % window) * size_t(kvd) + size_t(kvh) * size_t(head_dim) + size_t(t_seg) * seg;
      if (head_dim == 128) {
        *reinterpret_cast<U32x4*>(&k_lds[t_tok][t_seg * 8]) = *reinterpret_cast<const U32x4*>(k_ring + row_off);
        *reinterpret_cast<U32x4*>(&v_lds[t_tok][t_seg * 8]) = *reinterpret_cast<const U32x4*>(v_ring + row_off);
      } else {
        for (int j = 0; j < seg; ++j) {
          k_lds[t_tok][t_seg * seg + j] = k_ring[row_off + j];
          v_lds[t_tok][t_seg * seg + j] = v_ring[row_off + j];
        }
      }
    }
    __syncthreads();
    if (row_live) {
      for (int tk = 0; tk < tile_n; ++tk)
        if (p0 + tk >= r_first) step_lds(tk);
    }
    __syncthreads();
  }
  if (t_tok < block_size) {
    const size_t base = size_t(row0 + t_tok) * size_t(qkv_stride) + size_t(q_dim) + size_t(kvh) * size_t(head_dim) +
                        size_t(t_seg) * seg;
    LoadQkvSelfTile(qkv, base, kvd, head_dim, t_tok, t_seg, seg, k_lds, v_lds);
  }
  __syncthreads();
  if (row_live) {
    const int blk_end = is_causal ? (r + 1) : block_size;
    for (int jrow = 0; jrow < blk_end; ++jrow) step_lds(jrow);
    const float inv_l = 1.0f / l;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (j < per) out[(size_t(row) * q_heads + qh) * head_dim + lane * per + j] = NemoDFlashRoundBf16(acc[j] * inv_l);
  }
}

__global__ void __launch_bounds__(256) BlockAttnSplitKernel(const float* __restrict__ qkv, int qkv_stride,
                                                            const BatchSlotDesc* __restrict__ descs, int layer,
                                                            int q_heads, int kv_heads, int head_dim, int block_size,
                                                            int q_rows, int window, bool is_causal, int n_splits,
                                                            float* __restrict__ partial_out,
                                                            float* __restrict__ partial_ml) {
  BlockAttnSplitImpl<float>(qkv, qkv_stride, descs, layer, q_heads, kv_heads, head_dim, block_size, q_rows, window,
                            is_causal, n_splits, partial_out, partial_ml);
}

__global__ void __launch_bounds__(32) BlockAttnMergeKernel(const float* __restrict__ partial_out,
                                                           const float* __restrict__ partial_ml, int q_heads,
                                                           int head_dim, int block_size, int q_rows, int n_splits,
                                                           float* __restrict__ out) {
  BlockAttnMergeImpl<float>(partial_out, partial_ml, q_heads, head_dim, block_size, q_rows, n_splits, out);
}

__global__ void __launch_bounds__(256) BlockAttnSplitBf16Kernel(const uint16_t* __restrict__ qkv, int qkv_stride,
                                                                const BatchSlotDesc* __restrict__ descs, int layer,
                                                                int q_heads, int kv_heads, int head_dim, int block_size,
                                                                int q_rows, int window, bool is_causal, int n_splits,
                                                                float* __restrict__ partial_out,
                                                                float* __restrict__ partial_ml) {
  BlockAttnSplitImpl<uint16_t>(qkv, qkv_stride, descs, layer, q_heads, kv_heads, head_dim, block_size, q_rows, window,
                               is_causal, n_splits, partial_out, partial_ml);
}

__global__ void __launch_bounds__(32) BlockAttnMergeBf16Kernel(const float* __restrict__ partial_out,
                                                               const float* __restrict__ partial_ml, int q_heads,
                                                               int head_dim, int block_size, int q_rows, int n_splits,
                                                               uint16_t* __restrict__ out) {
  BlockAttnMergeImpl<uint16_t>(partial_out, partial_ml, q_heads, head_dim, block_size, q_rows, n_splits, out);
}
