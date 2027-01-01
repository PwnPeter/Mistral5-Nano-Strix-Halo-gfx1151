// SPDX-License-Identifier: Apache-2.0
// Wave 16 packed BF16 proposer activation kernels for NemoChonk DFlash-2 (included by dflash2_kernels.hip).
// Halves intra-proposer activation UMA traffic (bit-identical to BF16-rounded FP32), supports L4 16->8 truncation,
// dmtp-inject row-1 substitution, and zero-copy BF16 context commit.
#pragma once

__global__ void __launch_bounds__(256) EmbedInitNormBatchBf16Kernel(
    const uint16_t* __restrict__ emb_table, const BatchSlotDesc* __restrict__ descs, int mask_token,
    const uint16_t* __restrict__ norm_w, int d, int block_size, float eps, uint16_t* __restrict__ residual,
    uint16_t* __restrict__ h_out) {
  __shared__ float smem[8];
  const int r = int(blockIdx.x), slot = int(blockIdx.y), row_idx = slot * block_size + r;
  const auto& desc = descs[slot];
  const int tok = (r == 0) ? desc.anchor_token
                           : ((r == 1 && desc.dmtp_mode == 3 && desc.t1_mtp_dev != nullptr) ? *desc.t1_mtp_dev
                                                                                           : mask_token);
  const uint16_t* row = emb_table + size_t(tok) * size_t(d);
  float vals[kNormPer];
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < kNormPer; ++k) {
    const int c = k * 256 + int(threadIdx.x);
    vals[k] = 0.0f;
    if (c < d) {
      const uint16_t raw = row[c];
      residual[size_t(row_idx) * d + c] = raw;
      const float v = NemoDFlashBf16ToF32(raw);
      vals[k] = v;
      ss += v * v;
    }
  }
  const float inv = rsqrtf(BlockSum256(ss, smem) / float(d) + eps);
#pragma unroll
  for (int k = 0; k < kNormPer; ++k) {
    const int c = k * 256 + int(threadIdx.x);
    if (c < d) h_out[size_t(row_idx) * d + c] = NemoDFlashF32ToBf16(vals[k] * inv * NemoDFlashBf16ToF32(norm_w[c]));
  }
}

__global__ void __launch_bounds__(256) RmsNormBf16Kernel(const uint16_t* __restrict__ x,
                                                         const uint16_t* __restrict__ w, int d, float eps,
                                                         uint16_t* __restrict__ y) {
  __shared__ float smem[8];
  const uint16_t* xr = x + size_t(blockIdx.x) * d;
  float vals[kNormPer];
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < kNormPer; ++k) {
    const int c = k * 256 + int(threadIdx.x);
    vals[k] = (c < d) ? NemoDFlashBf16ToF32(xr[c]) : 0.0f;
    ss += vals[k] * vals[k];
  }
  const float inv = rsqrtf(BlockSum256(ss, smem) / float(d) + eps);
#pragma unroll
  for (int k = 0; k < kNormPer; ++k) {
    const int c = k * 256 + int(threadIdx.x);
    if (c < d) y[size_t(blockIdx.x) * d + c] = NemoDFlashF32ToBf16(vals[k] * inv * NemoDFlashBf16ToF32(w[c]));
  }
}

__global__ void __launch_bounds__(64) CtxKvWriteBf16Kernel(const uint16_t* __restrict__ kv_in, int kv_stride,
                                                           const uint16_t* __restrict__ kn, int kv_heads, int head_dim,
                                                           float eps, float theta, int window, int pos0,
                                                           bool apply_rope, uint16_t* __restrict__ k_ring,
                                                           uint16_t* __restrict__ v_ring) {
  __shared__ float smem[2];
  if (int(blockIdx.y) < int(gridDim.y) - window) return;
  const int h = int(blockIdx.x), r = int(blockIdx.y), i = int(threadIdx.x), half = head_dim / 2;
  const int kvd = kv_heads * head_dim;
  const bool live = i < half;
  const uint16_t* kr = kv_in + size_t(r) * size_t(kv_stride) + size_t(h) * head_dim;
  const uint16_t* vr = kv_in + size_t(r) * size_t(kv_stride) + size_t(kvd) + size_t(h) * head_dim;
  float a = live ? NemoDFlashBf16ToF32(kr[i]) : 0.0f, b = live ? NemoDFlashBf16ToF32(kr[i + half]) : 0.0f;
  const int pos = pos0 + r;
  HeadNormOptionalRopeDev(a, b, live, kn, i, half, head_dim, eps, theta, pos, apply_rope, smem);
  if (!live) return;
  const size_t off = size_t(pos % window) * kvd + size_t(h) * head_dim;
  k_ring[off + i] = NemoDFlashF32ToBf16(a);
  k_ring[off + i + half] = NemoDFlashF32ToBf16(b);
  v_ring[off + i] = vr[i];
  v_ring[off + i + half] = vr[i + half];
}

__global__ void __launch_bounds__(256) ConvBatchBf16Kernel(const uint16_t* __restrict__ x,
                                                           const uint16_t* __restrict__ proj,
                                                           const uint16_t* __restrict__ base, int side, int d,
                                                           int block_size, int taps, int group_size,
                                                           uint16_t* __restrict__ y) {
  const int t = int(blockIdx.y), slot = int(blockIdx.z);
  const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
  if (c >= d) return;
  const int row = slot * block_size + t;
  const int groups = d / group_size, nc = 2 * taps * groups, grp = c / group_size;
  float acc = 0.0f;
  for (int tap = 0; tap < taps && tap <= t; ++tap) {
    const float delta = NemoDFlashBf16ToF32(proj[size_t(row) * nc + size_t(side * taps * groups + tap * groups + grp)]);
    acc += (NemoDFlashBf16ToF32(base[size_t(side * taps + tap) * d + c]) + delta) *
           NemoDFlashBf16ToF32(x[size_t(row - tap) * d + c]);
  }
  y[size_t(row) * d + c] = NemoDFlashF32ToBf16(acc);
}

__global__ void __launch_bounds__(256) ConvFinishAddNormBatchBf16Kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ proj, const uint16_t* __restrict__ base,
    uint16_t* __restrict__ residual, const uint16_t* __restrict__ norm_w, int d, int block_size,
    int out_rows_per_slot, int taps, int group_size, float eps, int row_begin, uint16_t* __restrict__ y_norm_bf16,
    float* __restrict__ y_norm_fp32) {
  __shared__ float smem[8];
  const int local_out = int(blockIdx.x), slot = int(blockIdx.y);
  const int t = local_out + row_begin;
  const int row = slot * block_size + t;
  const int out_row = slot * out_rows_per_slot + local_out;
  const int groups = d / group_size, nc = 2 * taps * groups;
  float vals[kNormPer];
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < kNormPer; ++k) {
    const int c = k * 256 + int(threadIdx.x);
    vals[k] = 0.0f;
    if (c < d) {
      const int grp = c / group_size;
      float acc = 0.0f;
      for (int tap = 0; tap < taps && tap <= t; ++tap) {
        const float delta = NemoDFlashBf16ToF32(proj[size_t(row) * nc + size_t(taps * groups + tap * groups + grp)]);
        acc += (NemoDFlashBf16ToF32(base[size_t(taps + tap) * d + c]) + delta) *
               NemoDFlashBf16ToF32(x[size_t(row - tap) * d + c]);
      }
      const uint16_t sb =
          NemoDFlashF32ToBf16(NemoDFlashRoundBf16(acc) + NemoDFlashBf16ToF32(residual[size_t(row) * d + c]));
      residual[size_t(row) * d + c] = sb;
      const float s = NemoDFlashBf16ToF32(sb);
      vals[k] = s;
      ss += s * s;
    }
  }
  const float inv = rsqrtf(BlockSum256(ss, smem) / float(d) + eps);
#pragma unroll
  for (int k = 0; k < kNormPer; ++k) {
    const int c = k * 256 + int(threadIdx.x);
    if (c < d) {
      const uint16_t yb = NemoDFlashF32ToBf16(vals[k] * inv * NemoDFlashBf16ToF32(norm_w[c]));
      if (y_norm_bf16) y_norm_bf16[size_t(out_row) * d + c] = yb;
      if (y_norm_fp32) y_norm_fp32[size_t(out_row) * d + c] = NemoDFlashBf16ToF32(yb);
    }
  }
}

__global__ void __launch_bounds__(64) BlockQkNormRopeBatchBf16Kernel(
    uint16_t* __restrict__ qkv, int qkv_stride, const uint16_t* __restrict__ qn, const uint16_t* __restrict__ kn,
    int q_heads, int kv_heads, int head_dim, int block_size, float eps, float theta,
    const BatchSlotDesc* __restrict__ descs, bool apply_rope) {
  __shared__ float smem[2];
  const int bh = int(blockIdx.x), r = int(blockIdx.y), slot = int(blockIdx.z);
  const int i = int(threadIdx.x), half = head_dim / 2;
  const int row = slot * block_size + r;
  const bool is_k = bh >= q_heads;
  const int h = is_k ? bh - q_heads : bh;
  const int q_dim = q_heads * head_dim;
  uint16_t* p = qkv + size_t(row) * size_t(qkv_stride) + size_t(is_k ? (q_dim + h * head_dim) : (h * head_dim));
  const bool live = i < half;
  float a = live ? NemoDFlashBf16ToF32(p[i]) : 0.0f, b = live ? NemoDFlashBf16ToF32(p[i + half]) : 0.0f;
  const int pos = descs[slot].pos + r;
  HeadNormOptionalRopeDev(a, b, live, is_k ? kn : qn, i, half, head_dim, eps, theta, pos, apply_rope, smem);
  if (live) {
    p[i] = NemoDFlashF32ToBf16(a);
    p[i + half] = NemoDFlashF32ToBf16(b);
  }
}

__global__ void __launch_bounds__(256) SiluMulStridedBf16Kernel(const uint16_t* __restrict__ gate_up, int inter,
                                                                int rows, uint16_t* __restrict__ dst_gate) {
  const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
  if (idx >= rows * inter) return;
  const int r = idx / inter;
  const int c = idx - r * inter;
  const float x = NemoDFlashBf16ToF32(gate_up[size_t(r) * size_t(2 * inter) + size_t(c)]);
  const float u = NemoDFlashBf16ToF32(gate_up[size_t(r) * size_t(2 * inter) + size_t(inter + c)]);
  dst_gate[idx] = NemoDFlashF32ToBf16(x / (1.0f + __expf(-x)) * u);
}

inline bool CanUseBf16Proposer(const GpuWeightsRef& w, const GpuWorkspaceRef& ws, bool force_exact) {
  if (!wave16::bf16_draft_act || force_exact || !ws.attn_partial_out || !ws.attn_partial_ml) return false;
  for (int l = 0; l < w.geom.layers; ++l) {
    const auto& L = w.layers[size_t(l)];
    if (!L.fused_qkv || !L.fused_gate_up) return false;
    if (L.attn_conv_proj.storage != LinearStorage::kQ4G64 || L.mlp_conv_proj.storage != LinearStorage::kQ4G64 ||
        L.qkv_proj.storage != LinearStorage::kQ4G64 || L.o_proj.storage != LinearStorage::kQ4G64 ||
        L.gate_up_proj.storage != LinearStorage::kQ4G64 || L.down_proj.storage != LinearStorage::kQ4G64) {
      return false;
    }
  }
  return true;
}

inline bool CanUseBf16Commit(const GpuWeightsRef& w, bool force_exact) {
  if (!wave16::bf16_draft_act || force_exact || w.fc.storage != LinearStorage::kQ4G64) return false;
  for (int l = 0; l < w.geom.layers; ++l) {
    const auto& L = w.layers[size_t(l)];
    if (!L.fused_qkv || L.kv_proj.storage != LinearStorage::kQ4G64) return false;
  }
  return true;
}

inline void LaunchCommitContextBf16(const GpuWeightsRef& w, const uint16_t* taps_bf16, int first_row, int count,
                                    int pos0, GpuKvSlotRef& slot, const GpuWorkspaceRef& ws, hipStream_t s) {
  const auto& g = w.geom;
  const int KV = g.KvDim(), fw = g.FeatureWidth(), chunk_max = ws.commit_chunk;
  uint16_t* ctx_b = reinterpret_cast<uint16_t*>(ws.commit_ctx);
  uint16_t* kv_b = reinterpret_cast<uint16_t*>(ws.commit_kv);
  for (int off = 0; off < count; off += chunk_max) {
    const int n = std::min(chunk_max, count - off);
    const uint16_t* fx = taps_bf16 + size_t(first_row + off) * size_t(fw);
    kernels::draft_q4::LaunchBf16(fx, n, reinterpret_cast<const uint32_t*>(w.fc.data), w.fc.scales, w.fc.out_dim,
                                  w.fc.in_dim, ctx_b, g.hidden, s);
    RmsNormBf16Kernel<<<n, 256, 0, s>>>(ctx_b, w.hidden_norm, g.hidden, g.rms_norm_eps, ctx_b);
    for (int l = 0; l < g.layers; ++l) {
      const auto& L = w.layers[size_t(l)];
      kernels::draft_q4::LaunchBf16(ctx_b, n, reinterpret_cast<const uint32_t*>(L.kv_proj.data), L.kv_proj.scales,
                                    L.kv_proj.out_dim, L.kv_proj.in_dim, kv_b, 2 * KV, s);
      CtxKvWriteBf16Kernel<<<dim3(g.kv_heads, n), 64, 0, s>>>(kv_b, 2 * KV, L.k_norm, g.kv_heads, g.head_dim,
                                                              g.rms_norm_eps, g.rope_theta, g.LayerWindow(l),
                                                              pos0 + off, !g.layer_no_rope[size_t(l)],
                                                              slot.k_ring[size_t(l)], slot.v_ring[size_t(l)]);
    }
  }
  CheckHip(hipGetLastError(), "LaunchCommitContextBf16");
  int max_v = 0;
  for (int l = 0; l < g.layers; ++l) {
    const int prev = (slot.end == pos0) ? slot.layer_valid[size_t(l)] : 0;
    const int nv = std::min(g.LayerWindow(l), prev + count);
    slot.layer_valid[size_t(l)] = nv;
    if (nv > max_v) max_v = nv;
  }
  slot.valid = max_v;
  slot.end = pos0 + count;
}

inline void LaunchDraftBlockBatchBf16(const GpuWeightsRef& w, const BatchSlotDesc* descs_dev, int num_slots,
                                      const uint16_t* target_embedding, const GpuWorkspaceRef& ws, hipStream_t s,
                                      int active_q_rows) {
  const auto& g = w.geom;
  const int Bk = g.block_size, D = g.hidden, Q = g.QDim(), KV = g.KvDim(), I = g.intermediate;
  const int NC = g.ConvProjOut(), qkv_stride = Q + 2 * KV, total_rows = num_slots * Bk;
  const int l4_rows = (num_slots == 1 && active_q_rows > 0 && active_q_rows < Bk) ? active_q_rows : Bk;
  uint16_t* res_b = reinterpret_cast<uint16_t*>(ws.residual);
  uint16_t* h_b = reinterpret_cast<uint16_t*>(ws.h);
  uint16_t* y_b = reinterpret_cast<uint16_t*>(ws.y);
  uint16_t* m_b = reinterpret_cast<uint16_t*>(ws.m);
  uint16_t* cp_b = reinterpret_cast<uint16_t*>(ws.conv_proj);
  uint16_t* mcp_b = reinterpret_cast<uint16_t*>(ws.mlp_conv_proj);
  uint16_t* qkv_b = reinterpret_cast<uint16_t*>(ws.qkv);
  uint16_t* att_b = reinterpret_cast<uint16_t*>(ws.att);
  uint16_t* gate_b = reinterpret_cast<uint16_t*>(ws.gate);
  uint16_t* gate_up_b = reinterpret_cast<uint16_t*>(ws.gate_up);

  auto run_q4 = [&](const GpuLinearRef& lin, const uint16_t* x, int rows, uint16_t* out, int out_stride) {
    kernels::draft_q4::LaunchExactWave<uint16_t>(x, rows, reinterpret_cast<const uint32_t*>(lin.data), lin.scales,
                                                 lin.out_dim, lin.in_dim, out, out_stride, ws.q4_split_buf,
                                                 ws.q4_split_buf_elems, s);
  };

  EmbedInitNormBatchBf16Kernel<<<dim3(Bk, num_slots), 256, 0, s>>>(
      target_embedding, descs_dev, g.mask_token_id, w.layers[0].input_norm, D, Bk, g.rms_norm_eps, res_b, h_b);

  const uint16_t* prev_mlp_base = nullptr;
  for (int l = 0; l < g.layers; ++l) {
    const auto& L = w.layers[size_t(l)];
    const bool last = (l == g.layers - 1);
    const int q_r = last ? l4_rows : Bk;
    const int post_total = last ? (num_slots * l4_rows) : total_rows;
    if (l > 0) {
      ConvFinishAddNormBatchBf16Kernel<<<dim3(Bk, num_slots), 256, 0, s>>>(
          m_b, mcp_b, prev_mlp_base, res_b, L.input_norm, D, Bk, Bk, g.conv_taps, g.conv_group_size, g.rms_norm_eps, 0,
          h_b, nullptr);
    }
    run_q4(L.attn_conv_proj, h_b, total_rows, cp_b, NC);
    ConvBatchBf16Kernel<<<dim3((D + 255) / 256, Bk, num_slots), 256, 0, s>>>(
        h_b, cp_b, L.attn_conv_base, 0, D, Bk, g.conv_taps, g.conv_group_size, y_b);
    run_q4(L.qkv_proj, y_b, total_rows, qkv_b, qkv_stride);
    BlockQkNormRopeBatchBf16Kernel<<<dim3(g.q_heads + g.kv_heads, Bk, num_slots), 64, 0, s>>>(
        qkv_b, qkv_stride, L.q_norm, L.k_norm, g.q_heads, g.kv_heads, g.head_dim, Bk, g.rms_norm_eps, g.rope_theta,
        descs_dev, !g.layer_no_rope[size_t(l)]);
    const int n_splits = ResolveDraftAttnSplits(num_slots, g.q_heads, q_r, g.LayerWindow(l));
    BlockAttnSplitBf16Kernel<<<dim3(g.q_heads, (q_r + 7) / 8, num_slots * n_splits), 256, 0, s>>>(
        qkv_b, qkv_stride, descs_dev, l, g.q_heads, g.kv_heads, g.head_dim, Bk, q_r, g.LayerWindow(l), g.is_causal,
        n_splits, ws.attn_partial_out, ws.attn_partial_ml);
    BlockAttnMergeBf16Kernel<<<dim3(g.q_heads, q_r, num_slots), 32, 0, s>>>(
        ws.attn_partial_out, ws.attn_partial_ml, g.q_heads, g.head_dim, Bk, q_r, n_splits, att_b);
    run_q4(L.o_proj, att_b, post_total, m_b, D);
    ConvFinishAddNormBatchBf16Kernel<<<dim3(q_r, num_slots), 256, 0, s>>>(
        m_b, cp_b, L.attn_conv_base, res_b, L.post_attn_norm, D, Bk, Bk, g.conv_taps, g.conv_group_size, g.rms_norm_eps,
        0, h_b, nullptr);
    run_q4(L.mlp_conv_proj, h_b, post_total, mcp_b, NC);
    ConvBatchBf16Kernel<<<dim3((D + 255) / 256, q_r, num_slots), 256, 0, s>>>(
        h_b, mcp_b, L.mlp_conv_base, 0, D, Bk, g.conv_taps, g.conv_group_size, y_b);
    if (L.gate_up_interleaved) {
      kernels::draft_q4::LaunchSwiGLU<uint16_t>(y_b, post_total, reinterpret_cast<const uint32_t*>(L.gate_up_proj.data),
                                                L.gate_up_proj.scales, I, D, gate_b, I, s);
    } else {
      run_q4(L.gate_up_proj, y_b, post_total, gate_up_b, 2 * I);
      SiluMulStridedBf16Kernel<<<(post_total * I + 255) / 256, 256, 0, s>>>(gate_up_b, I, post_total, gate_b);
    }
    run_q4(L.down_proj, gate_b, post_total, m_b, D);
    prev_mlp_base = L.mlp_conv_base;
  }

  const int out_per_slot = l4_rows - 1;
  ConvFinishAddNormBatchBf16Kernel<<<dim3(out_per_slot, num_slots), 256, 0, s>>>(
      m_b, mcp_b, prev_mlp_base, res_b, w.norm, D, Bk, out_per_slot, g.conv_taps, g.conv_group_size, g.rms_norm_eps, 1,
      ws.draft_out_bf16, ws.draft_out);
  CheckHip(hipGetLastError(), "LaunchDraftBlockBatchBf16");
}

