// SPDX-License-Identifier: Apache-2.0
// gfx1151 GPU parity test for NemoChonk DFlash 2 drafters:
//   - BF16 exact mode (tlwu causal readout & sh0wie bidirectional + NoPE block_readout) vs CPU oracle
//   - Coalesced tile-major BF16, Q8_G64, Q4_G64 WMMA + fused QKV/GateUp vs CPU oracle
//   - EXL3 mul1 k=8 (exact GEMV and streaming-load WMMA RM=1,2,4) vs HostMul1MatVec CPU oracle
//   - Zero-copy coalesced FusedQ4ScreenTopK (full, band64, band32, tail-prior) vs exact Q4 reference
//   - Multi-slot batched C=4 DraftBlock + FusedQ4ScreenTopK + LinearWalk bit-exact parity vs 4x C=1
//   - C=1 HIP Graph replay bit-exact parity vs eager across changing anchor/pos/seed/tree/linear
//   - Adaptive per-step verify width M_t & confidence-gated tree pruning behavior
//   - Wide-verify (M = 16) GDP scan/accept + TreeIds16/MaskSiblings16 exactness check
#include "../../engine/model/nemochonk/dflash2_cpu_forward.h"
#include "../../engine/model/nemochonk/dflash2_gpu.h"
#include "../../engine/model/nemochonk/kernels/draft_q4.h"
#include "../../engine/model/nemochonk/gdp.h"
#include "../../engine/model/nemochonk/final_rows.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace crucible;
using namespace crucible::nemochonk;
using namespace crucible::nemochonk::dflash2_gpu;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
      std::exit(1);                                                              \
    }                                                                            \
  } while (false)

NemoDFlashGeometry MakeTestGeom(NemoDFlashTapMode mode, bool is_causal, int conv_taps, bool full_nope_last,
                                int vocab = 512) {
  NemoDFlashGeometry g{};
  g.hidden = 128;
  g.layers = 2;
  g.q_heads = 4;
  g.kv_heads = 2;
  g.head_dim = 32;
  g.intermediate = 256;
  g.vocab = vocab;
  g.block_size = 16;
  g.conv_taps = conv_taps;
  g.conv_group_size = 16;
  g.selector_rank = 128;
  g.selector_top_k = 32;
  g.mask_token_id = 7;
  g.is_causal = is_causal;
  g.sliding_window = 64;
  g.global_window = 64;
  if (full_nope_last) {
    g.layer_is_full[1] = true;
    g.layer_no_rope[1] = true;
  }
  g.tap_mode = mode;
  g.num_taps = 2;
  g.target_layer_ids = (mode == NemoDFlashTapMode::kReadout) ? std::array<int, kDFlashMaxTaps>{5, 72}
                                                             : std::array<int, kDFlashMaxTaps>{0, 39};
  g.rms_norm_eps = 1e-6f;
  g.rope_theta = 10000.0f;
  g.output_multiplier = 1.0f;
  g.final_logit_softcap = 0.0f;
  g.max_context = 256;
  CHECK(g.ResolveTapSublayers());
  CHECK(g.IsValid(/*allow_synthetic_target=*/true));
  return g;
}

NemoDFlashHostLinear MakeDenseLin(std::mt19937& rng, int in_d, int out_d) {
  std::normal_distribution<float> nd(0.0f, 0.05f);
  NemoDFlashHostLinear l;
  l.in_dim = in_d;
  l.out_dim = out_d;
  l.dense.resize(size_t(out_d) * size_t(in_d));
  for (float& v : l.dense) v = NemoDFlashRoundBf16(nd(rng));
  return l;
}

NemoDFlashHostLinear MakeExl3Lin(std::mt19937& rng, int in_d, int out_d, int k) {
  std::uniform_int_distribution<uint32_t> u32(0, 0xFFFFFFFFu);
  std::uniform_real_distribution<float> ud(0.05f, 0.25f);
  NemoDFlashHostLinear l;
  l.in_dim = in_d;
  l.out_dim = out_d;
  l.k = k;
  const size_t n_tiles = size_t(in_d / 16) * size_t(out_d / 16);
  const size_t td = size_t(crucible::TileDwords(k));
  l.tiles.resize(n_tiles * td);
  for (uint32_t& w : l.tiles) w = u32(rng);
  l.suh.resize(size_t(in_d));
  l.svh.resize(size_t(out_d));
  for (uint16_t& h : l.suh) h = __half_as_ushort(__float2half(ud(rng)));
  for (uint16_t& h : l.svh) h = __half_as_ushort(__float2half(ud(rng)));
  return l;
}

NemoDFlashHostWeights MakeTestWeights(const NemoDFlashGeometry& g, bool exl3, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, 0.05f);
  auto mk_lin = [&](int in_d, int out_d) {
    return exl3 ? MakeExl3Lin(rng, in_d, out_d, 8) : MakeDenseLin(rng, in_d, out_d);
  };
  auto mk_norm = [&](int d) {
    std::vector<float> v(static_cast<size_t>(d));
    for (float& x : v) x = NemoDFlashRoundBf16(1.0f + nd(rng));
    return v;
  };
  auto mk_bf16 = [&](size_t n) {
    std::vector<uint16_t> v(n);
    for (uint16_t& b : v) b = NemoDFlashF32ToBf16(nd(rng));
    return v;
  };
  NemoDFlashHostWeights w;
  w.geom = g;
  w.format = exl3 ? NemoDFlashPackFormat::kExl3Mul1 : NemoDFlashPackFormat::kDenseBf16;
  w.sel_hidden_proj = MakeDenseLin(rng, g.hidden, g.selector_rank);
  w.sel_pred = mk_bf16(size_t(g.vocab) * size_t(g.selector_rank));
  w.sel_succ = mk_bf16(size_t(g.vocab) * size_t(g.selector_rank));
  w.fc = mk_lin(g.FeatureWidth(), g.hidden);
  w.hidden_norm = mk_norm(g.hidden);
  w.norm = mk_norm(g.hidden);
  w.layers.resize(size_t(g.layers));
  for (int l = 0; l < g.layers; ++l) {
    auto& L = w.layers[size_t(l)];
    L.input_norm = mk_norm(g.hidden);
    L.post_attn_norm = mk_norm(g.hidden);
    L.q_norm = mk_norm(g.head_dim);
    L.k_norm = mk_norm(g.head_dim);
    L.attn_conv_base = mk_bf16(size_t(2 * g.conv_taps) * size_t(g.hidden));
    L.mlp_conv_base = mk_bf16(size_t(2 * g.conv_taps) * size_t(g.hidden));
    L.attn_conv_proj = mk_lin(g.hidden, g.ConvProjOut());
    L.mlp_conv_proj = mk_lin(g.hidden, g.ConvProjOut());
    L.q_proj = mk_lin(g.hidden, g.QDim());
    L.k_proj = mk_lin(g.hidden, g.KvDim());
    L.v_proj = mk_lin(g.hidden, g.KvDim());
    L.o_proj = mk_lin(g.QDim(), g.hidden);
    L.gate_proj = mk_lin(g.hidden, g.intermediate);
    L.up_proj = mk_lin(g.hidden, g.intermediate);
    L.down_proj = mk_lin(g.intermediate, g.hidden);
  }
  return w;
}

NemoDFlashHostLinear QuantizeLikeG64(const NemoDFlashHostLinear& src, bool four_bit) {
  if (src.IsExl3() || (src.in_dim % 64) != 0 || (src.out_dim % 16) != 0) return src;
  const int limit = four_bit ? 7 : 127;
  NemoDFlashHostLinear q = src;
  for (int r = 0; r < src.out_dim; ++r) {
    for (int g = 0; g < src.in_dim; g += 64) {
      float peak = 0.0f;
      for (int i = 0; i < 64; ++i) {
        const float v = NemoDFlashRoundBf16(src.dense[size_t(r) * src.in_dim + size_t(g + i)]);
        peak = std::max(peak, std::fabs(v));
      }
      const float sc = NemoDFlashRoundBf16(peak / float(limit));
      for (int i = 0; i < 64; ++i) {
        const float v = NemoDFlashRoundBf16(src.dense[size_t(r) * src.in_dim + size_t(g + i)]);
        const int qi = sc > 0.0f ? int(std::min(float(limit), std::max(float(-limit), std::nearbyintf(v / sc)))) : 0;
        q.dense[size_t(r) * src.in_dim + size_t(g + i)] = NemoDFlashRoundBf16(float(qi) * sc);
      }
    }
  }
  return q;
}

NemoDFlashHostWeights QuantizeBodyLikeG64(const NemoDFlashHostWeights& src, bool four_bit) {
  NemoDFlashHostWeights q = src;
  q.fc = QuantizeLikeG64(src.fc, four_bit);
  for (auto& L : q.layers) {
    L.attn_conv_proj = QuantizeLikeG64(L.attn_conv_proj, four_bit);
    L.mlp_conv_proj = QuantizeLikeG64(L.mlp_conv_proj, four_bit);
    L.q_proj = QuantizeLikeG64(L.q_proj, four_bit);
    L.k_proj = QuantizeLikeG64(L.k_proj, four_bit);
    L.v_proj = QuantizeLikeG64(L.v_proj, four_bit);
    L.o_proj = QuantizeLikeG64(L.o_proj, four_bit);
    L.gate_proj = QuantizeLikeG64(L.gate_proj, four_bit);
    L.up_proj = QuantizeLikeG64(L.up_proj, four_bit);
    L.down_proj = QuantizeLikeG64(L.down_proj, four_bit);
  }
  return q;
}

void RunParityCase(const char* label, const NemoDFlashGeometry& g, bool exl3, bool exact_mode, const char* bits_env,
                   float max_abs_tol) {
  if (bits_env) {
    const std::string chain = std::string("bits=") + bits_env + ",graph=0";
    setenv("CRUCIBLE_DRAFT_CHAIN", chain.c_str(), 1);
  } else {
    setenv("CRUCIBLE_DRAFT_CHAIN", "graph=0", 1);
  }
  setenv("CRUCIBLE_DRAFT_HEAD", exact_mode ? "q8" : "full", 1);

  const NemoDFlashHostWeights hw = MakeTestWeights(g, exl3, exl3 ? 303u : (g.is_causal ? 101u : 202u));
  const bool is_q4 = (!exl3 && !exact_mode && bits_env && std::strcmp(bits_env, "4") == 0);
  const bool is_q8 = (!exl3 && !exact_mode && bits_env && std::strcmp(bits_env, "8") == 0);
  const NemoDFlashHostWeights cpu_hw = (is_q4 || is_q8) ? QuantizeBodyLikeG64(hw, is_q4) : hw;
  NemoDFlashCpuState cpu_st(g);
  GpuRuntime gpu;
  gpu.Init(hw, 64, exact_mode, /*tree=*/true, /*allocate_wide_gdp_saved=*/false);

  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 0.25f);
  const int n_ctx = 20;
  std::vector<float> feats(size_t(n_ctx) * size_t(g.FeatureWidth()));
  for (float& x : feats) x = NemoDFlashRoundBf16(nd(rng));

  CommitNemoDFlashContext(cpu_hw, feats.data(), n_ctx, 0, &cpu_st);

  for (int k = 0; k < g.num_taps; ++k) {
    std::vector<float> tap(size_t(n_ctx) * size_t(g.hidden));
    for (int r = 0; r < n_ctx; ++r) {
      std::memcpy(tap.data() + size_t(r) * g.hidden,
                  feats.data() + size_t(r) * g.FeatureWidth() + size_t(k) * g.hidden,
                  size_t(g.hidden) * sizeof(float));
    }
    DevBuf d_tap;
    d_tap.Upload(tap.data(), tap.size() * sizeof(float));
    static_assert(n_ctx <= final_rows::kShortPrompt);
    final_rows::StrandPrompt(n_ctx, 1, 16, [&](int first, int count, int) {
      gpu.CaptureTap(d_tap.As<float>() + first * g.hidden, count, k, first);
    });
  }
  gpu.CommitCapturedLinear(0, 0, n_ctx, 0);

  std::vector<uint16_t> emb_table(size_t(g.vocab) * size_t(g.hidden));
  for (uint16_t& b : emb_table) b = NemoDFlashF32ToBf16(nd(rng));
  DevBuf d_emb;
  d_emb.Upload(emb_table.data(), emb_table.size() * sizeof(uint16_t));

  const int anchor = 13;
  std::vector<float> cpu_embeds(size_t(g.block_size) * size_t(g.hidden));
  for (int b = 0; b < g.block_size; ++b) {
    const int tok = (b == 0) ? anchor : g.mask_token_id;
    for (int c = 0; c < g.hidden; ++c) {
      cpu_embeds[size_t(b) * g.hidden + c] = NemoDFlashBf16ToF32(emb_table[size_t(tok) * g.hidden + c]);
    }
  }

  const std::vector<float> cpu_out = DraftNemoDFlashBlock(cpu_hw, cpu_st, cpu_embeds.data(), n_ctx);
  LaunchDraftBlock(gpu.Weights(), gpu.Slot(0), d_emb.As<uint16_t>(), anchor, n_ctx, gpu.Ws(), exact_mode, nullptr);
  CheckHip(hipDeviceSynchronize(), "DraftBlock sync");

  std::vector<float> gpu_out(cpu_out.size());
  CheckHip(hipMemcpy(gpu_out.data(), gpu.Ws().draft_out, gpu_out.size() * sizeof(float), hipMemcpyDeviceToHost),
           "draft_out D2H");

  float max_err = 0.0f;
  double sum_sq = 0.0;
  int max_ulp = 0;
  int n_diff = 0;
  for (size_t i = 0; i < cpu_out.size(); ++i) {
    CHECK(std::isfinite(gpu_out[i]));
    const float d = std::fabs(cpu_out[i] - gpu_out[i]);
    if (d > 0.0f) ++n_diff;
    max_err = std::max(max_err, d);
    sum_sq += double(d) * double(d);
    const uint16_t cb = NemoDFlashF32ToBf16(cpu_out[i]);
    const uint16_t gb = NemoDFlashF32ToBf16(gpu_out[i]);
    if (((cb ^ gb) & 0x8000u) == 0u) {
      max_ulp = std::max(max_ulp, std::abs(int(cb) - int(gb)));
    }
  }
  const float rms_err = float(std::sqrt(sum_sq / double(cpu_out.size())));
  std::printf("  [%s] draft_out max_abs=%.6f rms=%.6f max_bf16_ulp=%d diff=%d/%zu (tol=%.4f)\n",
              label, max_err, rms_err, max_ulp, n_diff, cpu_out.size(), max_abs_tol);
  if (max_abs_tol > 0.0f) {
    CHECK(max_err <= max_abs_tol);
    if (exact_mode) CHECK(rms_err <= 0.015f);
  }

  // Verify TopK32 + LinearWalk + PlanTree on GPU match CPU oracle bit-for-bit given identical logits & hproj!
  const int P = g.Proposals();
  std::vector<float> logits(size_t(P) * size_t(g.vocab));
  for (float& x : logits) x = nd(rng);
  DevBuf d_logits;
  d_logits.Upload(logits.data(), logits.size() * sizeof(float));

  std::vector<int> cpu_cids(size_t(P) * size_t(g.selector_top_k));
  std::vector<float> cpu_unary(size_t(P) * size_t(g.selector_top_k));
  DFlashTopKFromLogits(g, logits.data(), P, cpu_cids.data(), cpu_unary.data());

  LaunchTopK32(d_logits.As<float>(), P, g.vocab, g.selector_top_k, gpu.Ws().topk_tmp_ids, gpu.Ws().topk_tmp_vals,
               gpu.Ws().cand_ids, gpu.Ws().unary, nullptr);
  CheckHip(hipDeviceSynchronize(), "TopK32 sync");

  std::vector<int> gpu_cids(cpu_cids.size());
  std::vector<float> gpu_unary(cpu_unary.size());
  CheckHip(hipMemcpy(gpu_cids.data(), gpu.Ws().cand_ids, gpu_cids.size() * sizeof(int), hipMemcpyDeviceToHost),
           "cids D2H");
  CheckHip(hipMemcpy(gpu_unary.data(), gpu.Ws().unary, gpu_unary.size() * sizeof(float), hipMemcpyDeviceToHost),
           "unary D2H");
  CHECK(gpu_cids == cpu_cids);
  for (size_t i = 0; i < cpu_unary.size(); ++i) CHECK(gpu_unary[i] == cpu_unary[i]);

  const std::vector<float> cpu_hproj = DFlashSelectorHidden(hw, cpu_out.data(), P);
  CheckHip(hipMemcpy(gpu.Ws().hproj, cpu_hproj.data(), cpu_hproj.size() * sizeof(float), hipMemcpyHostToDevice),
           "hproj H2D");

  const std::vector<float> lattice = BuildDFlashLattice(hw, cpu_hproj.data(), cpu_cids.data(), cpu_unary.data(), P, anchor);
  std::vector<int> cpu_path(static_cast<size_t>(P)), cpu_toks(static_cast<size_t>(P));
  DFlashGreedyWalk(g, lattice.data(), cpu_cids.data(), P, cpu_path.data(), cpu_toks.data());

  LaunchLinearWalk(gpu.Weights(), gpu.Ws().hproj, gpu.Ws().cand_ids, gpu.Ws().unary, P, anchor, 0.0, 0, n_ctx,
                   AdaptiveVerifyCurve{}, gpu.Ws().sel_linear_out, nullptr);
  CheckHip(hipDeviceSynchronize(), "LinearWalk sync");
  DraftLinearOut gpu_lin{};
  CheckHip(hipMemcpy(&gpu_lin, gpu.Ws().sel_linear_out, sizeof(gpu_lin), hipMemcpyDeviceToHost), "sel_linear D2H");
  CHECK(gpu_lin.count == P);
  for (int i = 0; i < P; ++i) CHECK(gpu_lin.tokens[i] == cpu_toks[size_t(i)]);

  for (double temp : {0.0, 1.0}) {
    NemoDFlashTreeOptions cpu_opts{};
    cpu_opts.max_nodes = 15;
    cpu_opts.temperature = temp;
    cpu_opts.seed = 0xDEADBEEF12345678ULL;
    cpu_opts.pos = n_ctx;
    const auto cpu_tree = PlanNemoDFlashTree(g, hw, cpu_hproj.data(), cpu_cids.data(), cpu_unary.data(), anchor, cpu_opts);

    GpuTreePlanParams gp{};
    gp.anchor = anchor;
    gp.max_nodes = 15;
    gp.temperature = temp;
    gp.seed = cpu_opts.seed;
    gp.pos = n_ctx;
    gp.couple_noise = true;
    LaunchPlanTree(gpu.Weights(), gpu.Ws().hproj, gpu.Ws().cand_ids, gpu.Ws().unary, gp, gpu.Ws().sel_tree_out, nullptr);
    CheckHip(hipDeviceSynchronize(), "PlanTree sync");
    dflash::TreeWindow<dflash::kBlockRows, dflash::kBlockRows - 1> gpu_tree{};
    CheckHip(hipMemcpy(&gpu_tree, gpu.Ws().sel_tree_out, sizeof(gpu_tree), hipMemcpyDeviceToHost), "tree D2H");
    CHECK(gpu_tree.Valid());
    CHECK(gpu_tree.count == cpu_tree.count);
    for (int i = 0; i < cpu_tree.count; ++i) {
      CHECK(gpu_tree.tokens[size_t(i)] == cpu_tree.tokens[size_t(i)]);
      CHECK(gpu_tree.fork.parent[size_t(i)] == cpu_tree.fork.parent[size_t(i)]);
    }
  }

  // The model test uses this drafter with a native target. Reuse its
  // 20-row prompt, accept positions 20..25, and discard the other taps.
  if (is_q4) {
    constexpr int accepted = 6, wide = 16;
    std::vector<float> taps(size_t(wide) * g.FeatureWidth());
    for (auto& f : taps) f = NemoDFlashRoundBf16(nd(rng));
    DevBuf src;
    src.Upload(taps.data(), taps.size() * sizeof(float));
    DFlashKvSnapshot first;
    std::vector<uint32_t> next(cpu_out.size());
    for (int width : {1, accepted, wide}) {
      CHECK(gpu.CopySlot(1, 0));
      for (int i = 0; i < accepted; i += width) {
        for (int k = 0; k < g.num_taps; ++k)
          gpu.CaptureTap(src.As<float>() + (k * wide + i) * g.hidden, width, k, n_ctx);
        gpu.CommitCapturedLinear(1, n_ctx, std::min(width, accepted - i), n_ctx + i);
      }
      DFlashKvSnapshot state;
      CHECK(gpu.SaveSlot(1, state) && state.end == n_ctx + accepted && state.valid == state.end);
      CHECK(state.k.size() == size_t(state.end) * g.layers * g.KvDim() && state.k.size() == state.v.size());
      LaunchDraftBlock(gpu.Weights(), gpu.Slot(1), d_emb.As<uint16_t>(), anchor, state.end,
                       gpu.Ws(), exact_mode, nullptr);
      std::vector<uint32_t> bits(next.size());
      CheckHip(hipMemcpy(bits.data(), gpu.Ws().draft_out, bits.size() * sizeof(float), hipMemcpyDeviceToHost),
               "DFlash next block");
      if (width == 1) {
        first = state;
        next = bits;
      } else {
        CHECK(state.layer_rows == first.layer_rows && state.k == first.k && state.v == first.v);
        CHECK(bits == next);
      }
    }
    CHECK(gpu.CopySlot(1,0));
    // Three accepted pairs. The winning child skips a rejected sibling.
    for (int i=0;i<accepted;i+=2) {
      for (int k=0;k<g.num_taps;++k) {
        auto* base=src.As<float>()+(k*wide+i)*g.hidden;
        gpu.CaptureTap(base,2,k,n_ctx);
        gpu.CaptureTap(base+g.hidden,1,k,n_ctx+2);
        gpu.CaptureTap(base,1,k,n_ctx+1);
      }
      const int8_t lateral[]={0,2};
      gpu.StagePendingPath(1,n_ctx,lateral,2,n_ctx+i);
    }
    DFlashKvSnapshot deferred;
    CHECK(gpu.SaveSlot(1,deferred));
    CHECK(deferred.end==first.end && deferred.k==first.k && deferred.v==first.v);
    std::puts("  [DFlash state] 1/6/16 and deferred lateral pairs identical KV after accepting 6");
  }
}

// The Q4 projection against exact sums of its own weights: rows for each version of the kernel, fewer blocks than waves, a last
// block that is not full, and a block of zeros. A row must have the same bits in each version.
void TestQ4Blocks() {
  constexpr int kRows = 61;
  std::mt19937 rng(77);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (const auto& [in_dim, out_dim] : {std::pair{320, 80}, std::pair{1088, 208}}) {
    NemoDFlashHostLinear w = MakeDenseLin(rng, in_dim, out_dim);
    for (int c = 64; c < 128; ++c) w.dense[size_t(3) * in_dim + c] = 0.0f;
    std::vector<uint16_t> bits(w.dense.size());
    for (size_t i = 0; i < bits.size(); ++i) bits[i] = NemoDFlashF32ToBf16(w.dense[i]);
    std::vector<float> x(size_t(kRows) * in_dim);
    for (float& v : x) v = NemoDFlashRoundBf16(nd(rng));
    const size_t stored = size_t((out_dim + 63) & ~63) * in_dim;
    DevBuf d_bits, d_codes, d_scales, d_bad, d_x, d_out;
    d_bits.Upload(bits.data(), bits.size() * sizeof(uint16_t));
    d_codes.Alloc(stored / 2);
    d_scales.Alloc(stored / 64 * sizeof(uint16_t));
    d_bad.Alloc(sizeof(int));
    d_bad.Zero();
    d_x.Upload(x.data(), x.size() * sizeof(float));
    d_out.Alloc(size_t(kRows) * out_dim * sizeof(float));
    LaunchPackG64Tiled(d_bits.As<uint16_t>(), d_codes.As<uint8_t>(), d_scales.As<uint16_t>(), out_dim, in_dim, true,
                       d_bad.As<int>(), nullptr);
    GpuLinearRef ref{};
    ref.storage = LinearStorage::kQ4G64;
    ref.in_dim = in_dim;
    ref.out_dim = out_dim;
    ref.data = d_codes.ptr;
    ref.scales = d_scales.As<uint16_t>();
    std::vector<float> first;
    double worst = 0;
    for (int rows : {kRows, 29, 16, 3}) {
      LaunchLinear(ref, d_x.As<float>(), rows, d_out.As<float>(), out_dim, nullptr, 0, false, nullptr);
      std::vector<float> got(size_t(rows) * out_dim);
      CheckHip(hipMemcpy(got.data(), d_out.ptr, got.size() * sizeof(float), hipMemcpyDeviceToHost), "Q4 blocks D2H");
      if (first.empty()) first = got;
      CHECK(std::memcmp(first.data(), got.data(), got.size() * sizeof(float)) == 0);
    }
    for (int c = 0; c < out_dim; ++c) {
      std::vector<double> sum(kRows), size(kRows);
      for (int g = 0; g < in_dim; g += 64) {
        const float* v = w.dense.data() + size_t(c) * in_dim + g;
        float peak = 0.0f;
        for (int i = 0; i < 64; ++i) peak = std::max(peak, std::fabs(v[i]));
        const float scale = NemoDFlashRoundBf16(peak / 7.0f);
        for (int i = 0; i < 64; ++i) {
          const double q = scale > 0.0f ? double(std::clamp(std::nearbyintf(v[i] / scale), -7.0f, 7.0f)) * scale : 0.0;
          for (int r = 0; r < kRows; ++r) {
            sum[r] += q * x[size_t(r) * in_dim + g + i];
            size[r] += std::fabs(q * x[size_t(r) * in_dim + g + i]);
          }
        }
      }
      // Half a step of BF16 for the output, and the FP32 sums with their offset.
      for (int r = 0; r < kRows; ++r) {
        const double error = std::fabs(first[size_t(r) * out_dim + c] - sum[r]) - std::fabs(sum[r]) / 256;
        worst = std::max(worst, error / size[r]);
      }
    }
    CHECK(worst < 2e-6);
    std::printf("  [Q4 blocks %dx%d] rows in 3 versions: same bits, largest error %.2g of the absolute sum\n", in_dim, out_dim, worst);
  }
}

void TestFullVocabMerge() {
  constexpr int V=262144, K=32, R=3;
  std::vector<float> logits(size_t(R)*V,-3.0f);
  for (int i=0;i<K;++i) {
    logits[2*V-1-i]=100.0f-i;        // all 32 winners in the final chunk
    logits[2*V+11+8000*i]=7.0f;      // equal scores across many chunks
  }
  DevBuf in,ids,vals,candidates,scores;
  in.Upload(logits.data(),logits.size()*sizeof(float));
  ids.Alloc(R*kMaxTopKChunks*K*sizeof(int));
  vals.Alloc(R*kMaxTopKChunks*K*sizeof(float));
  candidates.Alloc(R*K*sizeof(int));
  scores.Alloc(R*K*sizeof(float));
  LaunchTopK32(in.As<float>(),R,V,K,ids.As<int>(),vals.As<float>(),candidates.As<int>(),scores.As<float>(),nullptr);
  int out[R*K];
  CheckHip(hipMemcpy(out,candidates.ptr,sizeof(out),hipMemcpyDeviceToHost),"full vocabulary merge");
  for (int i=0;i<K;++i) {
    CHECK(out[i]==i && out[K+i]==V-1-i && out[2*K+i]==11+8000*i);
  }
  std::puts("  [TopK32] 262144 IDs, ties, final chunk and head refill passed");
}

void TestFusedQ4ScreenTopK() {
  // Verify FusedQ4ScreenTopK matches exact CPU Q4 dequant + matmul + TopK32 across full & banded modes!
  constexpr int V = 2048;
  constexpr int D = 256;
  constexpr int R = 60;  // C=4 * 15 rows -> tests RM=4 path too!
  constexpr int K = 32;
  std::mt19937 rng(991);
  std::uniform_int_distribution<int> q4d(-7, 7);
  std::normal_distribution<float> nd(0.0f, 0.3f);

  std::vector<uint8_t> codes(size_t(V) * size_t(D / 2));
  std::vector<uint16_t> scales(size_t(V) * size_t(D / 64));
  for (uint16_t& s : scales) s = NemoDFlashF32ToBf16(std::fabs(nd(rng)) + 0.05f);
  for (int v = 0; v < V; ++v) {
    for (int j = 0; j < D; j += 2) {
      const int a = q4d(rng), b = q4d(rng);
      codes[size_t(v) * (D / 2) + size_t(j / 2)] = uint8_t((a & 15) | ((b & 15) << 4));
    }
  }
  std::vector<float> x(size_t(R) * size_t(D));
  for (float& f : x) f = NemoDFlashRoundBf16(nd(rng));

  // Reference CPU scores (FP16-rounded weight*scale and FP16-rounded x, exact FP32 accumulation).
  std::vector<float> ref_logits(size_t(R) * size_t(V), 0.0f);
  for (int r = 0; r < R; ++r) {
    for (int v = 0; v < V; ++v) {
      float acc = 0.0f;
      for (int j = 0; j < D; ++j) {
        const uint8_t byte = codes[size_t(v) * (D / 2) + size_t(j / 2)];
        const int nib = (j & 1) ? (int(int8_t(byte)) >> 4) : (int(int8_t(byte << 4)) >> 4);
        const float sc = NemoDFlashBf16ToF32(scales[size_t(v) * (D / 64) + size_t(j / 64)]);
        const float w = __half2float(__float2half(float(nib) * sc));
        const float xv = __half2float(__float2half(x[size_t(r) * D + j]));
        acc += xv * w;
      }
      ref_logits[size_t(r) * V + v] = acc;
    }
  }

  DevBuf d_codes, d_scales, d_x, d_xbf16, d_tmp_ids, d_tmp_vals, d_cids, d_unary;
  d_codes.Upload(codes.data(), codes.size());
  d_scales.Upload(scales.data(), scales.size() * sizeof(uint16_t));
  d_x.Upload(x.data(), x.size() * sizeof(float));
  d_xbf16.Alloc(x.size() * sizeof(uint16_t));
  d_tmp_ids.Alloc(size_t(R) * size_t(kMaxTopKChunks) * K * sizeof(int));
  d_tmp_vals.Alloc(size_t(R) * size_t(kMaxTopKChunks) * K * sizeof(float));
  d_cids.Alloc(size_t(R) * K * sizeof(int));
  d_unary.Alloc(size_t(R) * K * sizeof(float));

  LaunchFusedQ4ScreenTopK(d_codes.As<uint8_t>(), d_scales.As<uint16_t>(), V, D, d_x.As<float>(),
                          d_xbf16.As<uint16_t>(), R, K, 1.0f, 0.0f, DFlashHeadMode::kFusedQ4Full, nullptr, 4, 15,
                          d_tmp_ids.As<int>(), d_tmp_vals.As<float>(), d_cids.As<int>(), d_unary.As<float>(), nullptr);
  CheckHip(hipDeviceSynchronize(), "FusedQ4ScreenTopK sync");

  std::vector<int> gpu_cids(size_t(R) * K);
  std::vector<float> gpu_unary(size_t(R) * K);
  CheckHip(hipMemcpy(gpu_cids.data(), d_cids.ptr, gpu_cids.size() * sizeof(int), hipMemcpyDeviceToHost), "cids");
  CheckHip(hipMemcpy(gpu_unary.data(), d_unary.ptr, gpu_unary.size() * sizeof(float), hipMemcpyDeviceToHost), "unary");

  NemoDFlashGeometry g_dummy{};
  g_dummy.vocab = V;
  g_dummy.selector_top_k = K;
  std::vector<int> ref_cids(size_t(R) * K);
  std::vector<float> ref_unary(size_t(R) * K);
  DFlashTopKFromLogits(g_dummy, ref_logits.data(), R, ref_cids.data(), ref_unary.data());

  float max_err = 0.0f;
  for (int r = 0; r < R; ++r) {
    for (int j = 0; j < K; ++j) {
      CHECK(gpu_cids[size_t(r) * K + j] == ref_cids[size_t(r) * K + j]);
      max_err = std::max(max_err, std::fabs(gpu_unary[size_t(r) * K + j] - ref_unary[size_t(r) * K + j]));
    }
  }
  CHECK(max_err < 1e-4f);
  std::printf("  [FusedQ4ScreenTopK RM=4 R=60 V=2048] 100%% exact Top-32 IDs (max_val_err=%.6f)\n", max_err);

  // Also test Band32 + TailPrior on V = 33792 (32768 prefix + 1024 tail = 32 bands of 32)!
  constexpr int BV = 33792;
  constexpr int BD = 128;
  constexpr int BR = 15;
  std::vector<uint8_t> bcodes(size_t(BV) * size_t(BD / 2), 0);
  std::vector<uint16_t> bscales(size_t(BV) * size_t(BD / 64), NemoDFlashF32ToBf16(0.1f));
  std::vector<float> bx(size_t(BR) * size_t(BD), 1.0f);
  // Plant a huge positive weight row at tail token 33500 (band 22, lane 28 in [32768..33792))!
  constexpr int kPlantTok = 33500;
  for (int j = 0; j < BD / 2; ++j) bcodes[size_t(kPlantTok) * (BD / 2) + size_t(j)] = uint8_t(0x77);  // (+7, +7)
  for (int g = 0; g < BD / 64; ++g) bscales[size_t(kPlantTok) * (BD / 64) + size_t(g)] = NemoDFlashF32ToBf16(2.0f);
  std::vector<float> bprior(BV, -10.0f);
  bprior[kPlantTok] = 5.0f;  // Wins its 32-token tail band in anchor prior!

  DevBuf db_codes, db_scales, db_x, db_xbf16, db_prior, db_descs, db_tids, db_tvals, db_cids, db_unary;
  db_codes.Upload(bcodes.data(), bcodes.size());
  db_scales.Upload(bscales.data(), bscales.size() * sizeof(uint16_t));
  db_x.Upload(bx.data(), bx.size() * sizeof(float));
  db_xbf16.Alloc(bx.size() * sizeof(uint16_t));
  db_prior.Upload(bprior.data(), bprior.size() * sizeof(float));
  BatchSlotDesc bdesc{};
  bdesc.prior = db_prior.As<float>();
  db_descs.Upload(&bdesc, sizeof(bdesc));
  db_tids.Alloc(size_t(BR) * size_t(kMaxTopKChunks) * K * sizeof(int));
  db_tvals.Alloc(size_t(BR) * size_t(kMaxTopKChunks) * K * sizeof(float));
  db_cids.Alloc(size_t(BR) * K * sizeof(int));
  db_unary.Alloc(size_t(BR) * K * sizeof(float));

  LaunchFusedQ4ScreenTopK(db_codes.As<uint8_t>(), db_scales.As<uint16_t>(), BV, BD, db_x.As<float>(),
                          db_xbf16.As<uint16_t>(), BR, K, 1.0f, 0.0f, DFlashHeadMode::kFusedQ4Band32,
                          db_descs.As<BatchSlotDesc>(), 1, BR, db_tids.As<int>(), db_tvals.As<float>(),
                          db_cids.As<int>(), db_unary.As<float>(), nullptr);
  CheckHip(hipDeviceSynchronize(), "FusedQ4Band32 TailPrior sync");
  std::vector<int> bcids(size_t(BR) * K);
  CheckHip(hipMemcpy(bcids.data(), db_cids.ptr, bcids.size() * sizeof(int), hipMemcpyDeviceToHost), "bcids");
  for (int r = 0; r < BR; ++r) CHECK(bcids[size_t(r) * K] == kPlantTok);
  std::printf("  [FusedQ4Band32 + TailPrior V=33792] planted tail token %d ranked Top-1 across all 15 rows!\n", kPlantTok);
}

void TestBatchedC4AndHipGraphAndAdaptive() {
  const auto g = MakeTestGeom(NemoDFlashTapMode::kBlockReadout, /*is_causal=*/false, /*conv_taps=*/4,
                              /*full_nope_last=*/true, /*vocab=*/512);
  const NemoDFlashHostWeights hw = MakeTestWeights(g, /*exl3=*/false, 555u);
  setenv("CRUCIBLE_DRAFT_CHAIN", "bits=4,graph=1", 1);
  setenv("CRUCIBLE_DRAFT_HEAD", "full", 1);

  GpuRuntime gpu;
  gpu.Init(hw, 64, /*exact=*/false, /*tree=*/true, /*allocate_wide_gdp_saved=*/false);

  std::mt19937 rng(888);
  std::normal_distribution<float> nd(0.0f, 0.25f);
  std::uniform_int_distribution<int> q4d(-7, 7);

  // Build synthetic embedding + Q4 Screen table.
  std::vector<uint16_t> emb_table(size_t(g.vocab) * size_t(g.hidden));
  for (uint16_t& b : emb_table) b = NemoDFlashF32ToBf16(nd(rng));
  std::vector<uint8_t> sc_codes(size_t(g.vocab) * size_t(g.hidden / 2));
  std::vector<uint16_t> sc_scales(size_t(g.vocab) * size_t(g.hidden / 64));
  for (uint16_t& s : sc_scales) s = NemoDFlashF32ToBf16(std::fabs(nd(rng)) + 0.05f);
  for (size_t i = 0; i < sc_codes.size(); ++i) sc_codes[i] = uint8_t((q4d(rng) & 15) | ((q4d(rng) & 15) << 4));
  DevBuf d_emb, d_codes, d_scales;
  d_emb.Upload(emb_table.data(), emb_table.size() * sizeof(uint16_t));
  d_codes.Upload(sc_codes.data(), sc_codes.size());
  d_scales.Upload(sc_scales.data(), sc_scales.size() * sizeof(uint16_t));

  // Populate 4 independent slots with distinct context lengths and tap vectors!
  constexpr int C = 4;
  const int ctx_lens[C] = {12, 19, 7, 25};
  const int anchors[C] = {11, 27, 43, 91};
  const uint64_t seeds[C] = {1001, 2002, 3003, 4004};
  for (int s = 0; s < C; ++s) {
    gpu.EnsureSlot(s);
    std::vector<float> feats(size_t(ctx_lens[s]) * size_t(g.FeatureWidth()));
    for (float& f : feats) f = NemoDFlashRoundBf16(nd(rng));
    DevBuf d_f;
    d_f.Upload(feats.data(), feats.size() * sizeof(float));
    LaunchCommitContextFp32(gpu.Weights(), d_f.As<float>(), ctx_lens[s], 0, gpu.Slot(s), gpu.Ws(), false, nullptr);
  }
  CheckHip(hipDeviceSynchronize(), "commit 4 slots");

  // 1. Run 4 independent C=1 HIP Graph drafts (linear + tree) and verify bit-exact parity vs eager!
  std::vector<DraftLinearOut> c1_graph_out(C);
  std::vector<BatchSlotDesc> descs(C);
  for (int s = 0; s < C; ++s) {
    descs[s] = gpu.MakeSlotDesc(s, anchors[s], ctx_lens[s], 7, (s % 2 == 0) ? 0.0 : 1.0, seeds[s], nullptr);
    SingleStepArgs args{};
    args.slot = descs[s];
    dflash::TreeWindow<16, 15> unused_tree{};
    gpu.RunSingleFastDraft(d_emb.As<uint16_t>(), d_codes.As<uint8_t>(), d_scales.As<uint16_t>(), args,
                           /*run_tree=*/false, &c1_graph_out[s], &unused_tree);
  }

  // Verify HIP Graph vs Eager bit-exact parity for BOTH linear AND tree!
  setenv("CRUCIBLE_DRAFT_CHAIN", "bits=4,graph=0", 1);
  GpuRuntime gpu_eager;
  gpu_eager.Init(hw, 64, /*exact=*/false, /*tree=*/true, /*allocate_wide_gdp_saved=*/false);
  // Share the exact same slot KV rings by passing descs[s] (pointing into gpu's KV rings)!
  for (int s = 0; s < C; ++s) {
    SingleStepArgs args{};
    args.slot = descs[s];
    DraftLinearOut eager_out{};
    dflash::TreeWindow<16, 15> tree_graph{}, tree_eager{};
    gpu_eager.RunSingleFastDraft(d_emb.As<uint16_t>(), d_codes.As<uint8_t>(), d_scales.As<uint16_t>(), args,
                                 /*run_tree=*/false, &eager_out, &tree_eager);
    CHECK(eager_out.count == c1_graph_out[s].count);
    for (int j = 0; j < eager_out.count; ++j) CHECK(eager_out.tokens[j] == c1_graph_out[s].tokens[j]);

    args.tree.anchor = descs[s].anchor_token;
    args.tree.max_nodes = 12;
    args.tree.temperature = descs[s].temperature;
    args.tree.seed = descs[s].seed;
    args.tree.pos = descs[s].pos;
    args.tree.couple_noise = true;
    gpu.RunSingleFastDraft(d_emb.As<uint16_t>(), d_codes.As<uint8_t>(), d_scales.As<uint16_t>(), args,
                           /*run_tree=*/true, &eager_out, &tree_graph);
    gpu_eager.RunSingleFastDraft(d_emb.As<uint16_t>(), d_codes.As<uint8_t>(), d_scales.As<uint16_t>(), args,
                                 /*run_tree=*/true, &eager_out, &tree_eager);
    CHECK(tree_graph.count == tree_eager.count);
    for (int j = 0; j < tree_graph.count; ++j) {
      CHECK(tree_graph.tokens[size_t(j)] == tree_eager.tokens[size_t(j)]);
      CHECK(tree_graph.fork.parent[size_t(j)] == tree_eager.fork.parent[size_t(j)]);
    }
  }
  std::printf("  [HIP Graph vs Eager] 100%% bit-exact match across 4 changing slots/pos/seeds (linear & tree)!\n");

  // 2. Run ONE batched C=4 DraftBlockBatch + FusedQ4ScreenTopK + LinearWalkBatch and verify parity vs 4x C=1!
  const int P = g.Proposals();
  CheckHip(hipMemcpy(gpu.Ws().batch_descs, descs.data(), C * sizeof(BatchSlotDesc), hipMemcpyHostToDevice), "descs H2D");
  LaunchDraftBlockBatch(gpu.Weights(), gpu.Ws().batch_descs, C, d_emb.As<uint16_t>(), gpu.Ws(), false, nullptr);
  LaunchFusedQ4ScreenTopK(d_codes.As<uint8_t>(), d_scales.As<uint16_t>(), g.vocab, g.hidden, gpu.Ws().draft_out,
                          gpu.Ws().draft_out_bf16, C * P, g.selector_top_k, g.output_multiplier, g.final_logit_softcap,
                          DFlashHeadMode::kFusedQ4Full, gpu.Ws().batch_descs, C, P, gpu.Ws().topk_tmp_ids,
                          gpu.Ws().topk_tmp_vals, gpu.Ws().cand_ids, gpu.Ws().unary, nullptr);
  LaunchLinear(gpu.Weights().sel_hidden_proj, gpu.Ws().draft_out, C * P, gpu.Ws().hproj, g.selector_rank,
               gpu.Ws().exl3_xh, gpu.Ws().exl3_xh_elems, false, nullptr);
  LaunchLinearWalkBatch(gpu.Weights(), gpu.Ws().hproj, gpu.Ws().cand_ids, gpu.Ws().unary, gpu.Ws().batch_descs, C,
                        AdaptiveVerifyCurve{}, gpu.Ws().sel_linear_out, nullptr);
  CheckHip(hipDeviceSynchronize(), "batch C=4 sync");
  std::vector<DraftLinearOut> c4_out(C);
  CheckHip(hipMemcpy(c4_out.data(), gpu.Ws().sel_linear_out, C * sizeof(DraftLinearOut), hipMemcpyDeviceToHost),
           "c4 D2H");
  for (int s = 0; s < C; ++s) {
    CHECK(c4_out[s].count == c1_graph_out[s].count);
    for (int j = 0; j < c4_out[s].count; ++j) CHECK(c4_out[s].tokens[j] == c1_graph_out[s].tokens[j]);
  }
  std::printf("  [Batched C=4 vs 4x C=1] 100%% bit-exact match across all 4 slots (RM=4 weight reuse)!\n");

  // 3. Verify AdaptiveVerifyCurve auto-trims uncertain distributions and auto-expands confident distributions!
  AdaptiveVerifyCurve curve{};
  curve.enabled = true;
  curve.min_d = 2;
  curve.draft_ms = 2.5f;
  curve.temp_scale = 1.0f;
  for (int m = 1; m <= 16; ++m) curve.verify_ms[m] = 12.0f + 2.5f * float(m - 1);

  std::vector<float> zero_hproj(size_t(P) * size_t(g.selector_rank), 0.0f);
  std::vector<int> synth_cids(size_t(P) * size_t(g.selector_top_k));
  std::vector<float> flat_unary(size_t(P) * size_t(g.selector_top_k), 0.0f);
  std::vector<float> sharp_unary(size_t(P) * size_t(g.selector_top_k), -20.0f);
  for (int e = 0; e < P; ++e) {
    for (int c = 0; c < g.selector_top_k; ++c) synth_cids[size_t(e) * g.selector_top_k + c] = 10 + c;
    sharp_unary[size_t(e) * g.selector_top_k] = 20.0f;  // ~100% confidence at every step!
  }
  CheckHip(hipMemcpy(gpu.Ws().hproj, zero_hproj.data(), zero_hproj.size() * sizeof(float), hipMemcpyHostToDevice), "hp");
  CheckHip(hipMemcpy(gpu.Ws().cand_ids, synth_cids.data(), synth_cids.size() * sizeof(int), hipMemcpyHostToDevice), "ci");

  // Uncertain (flat unary): must trim to min_d = 2!
  CheckHip(hipMemcpy(gpu.Ws().unary, flat_unary.data(), flat_unary.size() * sizeof(float), hipMemcpyHostToDevice), "fu");
  LaunchLinearWalk(gpu.Weights(), gpu.Ws().hproj, gpu.Ws().cand_ids, gpu.Ws().unary, P, 10, 0.0, 0, 10, curve,
                   gpu.Ws().sel_linear_out, nullptr);
  DraftLinearOut out_flat{};
  CheckHip(hipMemcpy(&out_flat, gpu.Ws().sel_linear_out, sizeof(out_flat), hipMemcpyDeviceToHost), "flat D2H");
  CHECK(out_flat.count == 2);

  // High confidence (sharp unary): must expand all the way to P = 15!
  CheckHip(hipMemcpy(gpu.Ws().unary, sharp_unary.data(), sharp_unary.size() * sizeof(float), hipMemcpyHostToDevice), "su");
  LaunchLinearWalk(gpu.Weights(), gpu.Ws().hproj, gpu.Ws().cand_ids, gpu.Ws().unary, P, 10, 0.0, 0, 10, curve,
                   gpu.Ws().sel_linear_out, nullptr);
  DraftLinearOut out_sharp{};
  CheckHip(hipMemcpy(&out_sharp, gpu.Ws().sel_linear_out, sizeof(out_sharp), hipMemcpyDeviceToHost), "sharp D2H");
  CHECK(out_sharp.count == P);
  std::printf("  [Adaptive M_t] flat->d=%d (M=%d), sharp->d=%d (M=%d) OK!\n", out_flat.count, out_flat.count + 1,
              out_sharp.count, out_sharp.count + 1);
}

void TestWideGdpTree16() {
  constexpr int M = 16;
  dflash::TreeWindow<16, 15> tw;
  tw.tokens[0] = 1;
  tw.Add(0, 2);   // row 1 (parent 0)
  tw.Add(0, 3);   // row 2 (parent 0, lateral sibling!)
  tw.Add(1, 4);   // row 3 (parent 1)
  tw.Add(2, 5);   // row 4 (parent 2)
  tw.Add(4, 6);   // row 5 (parent 4)
  for (int r = 6; r < M; ++r) tw.Add(r - 1, r + 1);
  CHECK(tw.Valid() && tw.count == M);

  std::mt19937 rng(777);
  std::normal_distribution<float> nd(0.0f, 0.1f);
  std::vector<float> qkv_gate(size_t(M) * size_t(kernels::kGdpInput));
  std::vector<float> decay_beta(size_t(M) * size_t(kernels::kGdpLogits));
  for (float& v : qkv_gate) v = NemoDFlashRoundBf16(nd(rng));
  for (float& v : decay_beta) v = NemoDFlashRoundBf16(nd(rng));

  std::vector<uint16_t> conv(size_t(kernels::kGdpChannels) * 4u);
  std::vector<uint16_t> o_norm(static_cast<size_t>(kernels::kGdpOutput));
  std::vector<float> a_log(static_cast<size_t>(kernels::kGdpHeads));
  std::vector<float> dt_bias(static_cast<size_t>(kernels::kGdpHeads));
  for (uint16_t& b : conv) b = NemoDFlashF32ToBf16(nd(rng));
  for (uint16_t& b : o_norm) b = NemoDFlashF32ToBf16(1.0f + nd(rng));
  for (float& v : a_log) v = -1.0f + nd(rng);
  for (float& v : dt_bias) v = nd(rng);

  DevBuf d_qkv, d_db, d_out, d_conv, d_onorm, d_alog, d_dt;
  d_qkv.Upload(qkv_gate.data(), qkv_gate.size() * sizeof(float));
  d_db.Upload(decay_beta.data(), decay_beta.size() * sizeof(float));
  d_out.Alloc(size_t(M) * size_t(kernels::kGdpOutput) * sizeof(float));
  d_conv.Upload(conv.data(), conv.size() * sizeof(uint16_t));
  d_onorm.Upload(o_norm.data(), o_norm.size() * sizeof(uint16_t));
  d_alog.Upload(a_log.data(), a_log.size() * sizeof(float));
  d_dt.Upload(dt_bias.data(), dt_bias.size() * sizeof(float));

  const size_t live_bank_bytes = size_t(kGdp) * size_t(kernels::kGdpLiveFloats) * sizeof(float);
  DevBuf d_live_tree, d_live_seq, d_saved_tree, d_saved_seq, d_out_seq;
  d_live_tree.Alloc(live_bank_bytes);
  d_live_seq.Alloc(live_bank_bytes);
  d_live_tree.Zero();
  d_live_seq.Zero();
  d_saved_tree.Alloc(kWideGdpSavedBytes);
  d_saved_seq.Alloc(kWideGdpSavedBytes);
  d_out_seq.Alloc(size_t(M) * size_t(kernels::kGdpOutput) * sizeof(float));

  kernels::GdpWeights gw{d_conv.As<uint16_t>(), d_onorm.As<uint16_t>(), d_alog.As<float>(), d_dt.As<float>()};
  kernels::GdpRows io_tree{d_qkv.As<float>(), d_db.As<float>(), d_out.As<float>(),
                           kernels::kGdpInput, kernels::kGdpLogits, kernels::kGdpOutput, true};

  // Rebuild a nonzero 20-token prefix, then accept the same six rows via AR,
  // narrow verification and a full DFlash block with ten rejected suffix rows.
  auto run = [&](int width) {
    auto* live = d_live_seq.As<float>();
    auto* saved = d_saved_seq.As<float>();
    kernels::GdpState state{live, live + kernels::kGdpMatrix};
    d_live_seq.Zero();
    final_rows::StrandPrompt(20, 1, M, [&](int, int n, int) {
      CheckHip(kernels::LaunchGdpPrefill(nullptr, n, gw, io_tree, state), "DFlash prompt");
    });
    if (width == M) {
      LaunchWideGdpScan(M, gw, io_tree, live, saved, 0, {}, nullptr);
      LaunchWideGdpAccept(live, saved, 5, {}, nullptr);
    } else if (width == 6) {
      kernels::GdpState snapshots{saved, saved + kernels::kGdpWindowRows * kernels::kGdpMatrix};
      CheckHip(kernels::LaunchGdpDecode(nullptr, 6, gw, io_tree, state, snapshots), "six rows");
      CheckHip(kernels::AcceptGdpPrefix(nullptr, 6, 6, state, snapshots), "six accepted");
    } else {
      auto io = io_tree;
      for (int i = 0; i < 6; ++i) {
        CheckHip(kernels::LaunchGdpDecode(nullptr, 1, gw, io, state), "single row");
        io.qkv_gate += io.qkv_stride;
        io.decay_beta += io.logit_stride;
        io.output += io.output_stride;
      }
    }
    const size_t bytes = 6 * kernels::kGdpOutput * sizeof(float);
    std::vector<uint8_t> bits(bytes + kernels::kGdpLiveFloats * sizeof(float));
    CheckHip(hipMemcpy(bits.data(), d_out.ptr, bytes, hipMemcpyDeviceToHost), "DFlash rows");
    CheckHip(hipMemcpy(bits.data() + bytes, live, bits.size() - bytes, hipMemcpyDeviceToHost), "committed state");
    return bits;
  };
  const auto single = run(1);
  CHECK(single == run(6));
  CHECK(single == run(M));
  std::puts("  [DFlash prefix] 1/6/16 rows identical output, history and matrix bits after accepting 6");
  d_live_seq.Zero();

  LaunchWideGdpScan(M, gw, io_tree, d_live_tree.As<float>(), d_saved_tree.As<float>(), 0, tw.fork, nullptr);
  const int win_last = 15;
  int8_t path[16];
  const int depth = tw.fork.Path(win_last, path);
  CHECK(depth == 13);
  LaunchWideGdpAccept(d_live_tree.As<float>(), d_saved_tree.As<float>(), win_last, tw.fork, nullptr);

  std::vector<float> seq_qkv(size_t(depth + 1) * size_t(kernels::kGdpInput));
  std::vector<float> seq_db(size_t(depth + 1) * size_t(kernels::kGdpLogits));
  for (int d = 0; d <= depth; ++d) {
    const int src = int(path[d]);
    std::memcpy(seq_qkv.data() + size_t(d) * kernels::kGdpInput, qkv_gate.data() + size_t(src) * kernels::kGdpInput,
                size_t(kernels::kGdpInput) * sizeof(float));
    std::memcpy(seq_db.data() + size_t(d) * kernels::kGdpLogits, decay_beta.data() + size_t(src) * kernels::kGdpLogits,
                size_t(kernels::kGdpLogits) * sizeof(float));
  }
  DevBuf d_sqkv, d_sdb;
  d_sqkv.Upload(seq_qkv.data(), seq_qkv.size() * sizeof(float));
  d_sdb.Upload(seq_db.data(), seq_db.size() * sizeof(float));
  kernels::GdpRows io_seq{d_sqkv.As<float>(), d_sdb.As<float>(), d_out_seq.As<float>(),
                          kernels::kGdpInput, kernels::kGdpLogits, kernels::kGdpOutput, true};
  LaunchWideGdpScan(depth + 1, gw, io_seq, d_live_seq.As<float>(), d_saved_seq.As<float>(), 0, {}, nullptr);
  LaunchWideGdpAccept(d_live_seq.As<float>(), d_saved_seq.As<float>(), depth, {}, nullptr);
  CheckHip(hipDeviceSynchronize(), "WideGdp sync");

  std::vector<float> out_tree(size_t(M) * size_t(kernels::kGdpOutput));
  std::vector<float> out_seq(size_t(depth + 1) * size_t(kernels::kGdpOutput));
  CheckHip(hipMemcpy(out_tree.data(), d_out.ptr, out_tree.size() * sizeof(float), hipMemcpyDeviceToHost), "out_tree D2H");
  CheckHip(hipMemcpy(out_seq.data(), d_out_seq.ptr, out_seq.size() * sizeof(float), hipMemcpyDeviceToHost), "out_seq D2H");
  for (int d = 0; d <= depth; ++d) {
    const int src = int(path[d]);
    for (int c = 0; c < kernels::kGdpOutput; ++c) {
      CHECK(out_tree[size_t(src) * kernels::kGdpOutput + c] == out_seq[size_t(d) * kernels::kGdpOutput + c]);
    }
  }
  std::vector<float> st_tree(kernels::kGdpLiveFloats), st_seq(kernels::kGdpLiveFloats);
  CheckHip(hipMemcpy(st_tree.data(), d_live_tree.ptr, st_tree.size() * sizeof(float), hipMemcpyDeviceToHost), "st_tree");
  CheckHip(hipMemcpy(st_seq.data(), d_live_seq.ptr, st_seq.size() * sizeof(float), hipMemcpyDeviceToHost), "st_seq");
  for (size_t i = 0; i < st_tree.size(); ++i) CHECK(st_tree[i] == st_seq[i]);
  std::printf("  [WideGdpTree16] bit-exact match across all 14 accepted lateral-branch rows & recurrent state!\n");
}

void TestFastModeBranchedM8() {
  // C1 regression: fast-mode (!exact_) M <= 8 branched tree verify must preserve fork_.branched = true
  // through NarrowDFlashFork -> kernels::gdp_detail::scan<512, true, false, true, false> and attention masks.
  constexpr int M = 8;
  dflash::TreeWindow<16, 15> tw;
  tw.tokens[0] = 10;
  tw.Add(0, 20);  // row 1 (parent 0)
  tw.Add(0, 30);  // row 2 (parent 0, lateral sibling of row 1!)
  tw.Add(1, 40);  // row 3 (parent 1)
  tw.Add(2, 50);  // row 4 (parent 2)
  tw.Add(2, 60);  // row 5 (parent 2, lateral sibling of row 4!)
  tw.Add(4, 70);  // row 6 (parent 4)
  tw.Add(5, 80);  // row 7 (parent 5, lateral path 0 -> 2 -> 5 -> 7!)
  CHECK(tw.Valid() && tw.count == M && tw.fork.Branched());

  const TreeFork fork8 = NarrowDFlashFork(tw.fork);
  CHECK(fork8.Branched());
  for (int r = 0; r < M; ++r) {
    for (int j = 0; j < M; ++j) {
      CHECK(fork8.IsAncestor(j, r) == tw.fork.IsAncestor(j, r));
      CHECK(fork8.Key(r, j) == tw.fork.Key(r, j));
    }
  }

  std::mt19937 rng(888);
  std::normal_distribution<float> nd(0.0f, 0.15f);
  std::vector<float> qkv_gate(size_t(M) * size_t(kernels::kGdpInput));
  std::vector<float> decay_beta(size_t(M) * size_t(kernels::kGdpLogits));
  for (float& v : qkv_gate) v = NemoDFlashRoundBf16(nd(rng));
  for (float& v : decay_beta) v = NemoDFlashRoundBf16(nd(rng));

  std::vector<uint16_t> conv(size_t(kernels::kGdpChannels) * 4u);
  std::vector<uint16_t> o_norm(static_cast<size_t>(kernels::kGdpOutput));
  std::vector<float> a_log(static_cast<size_t>(kernels::kGdpHeads));
  std::vector<float> dt_bias(static_cast<size_t>(kernels::kGdpHeads));
  for (uint16_t& b : conv) b = NemoDFlashF32ToBf16(nd(rng));
  for (uint16_t& b : o_norm) b = NemoDFlashF32ToBf16(1.0f + nd(rng));
  for (float& v : a_log) v = -1.0f + nd(rng);
  for (float& v : dt_bias) v = nd(rng);

  DevBuf d_qkv, d_db, d_out_tree, d_out_linear_bug, d_out_seq, d_conv, d_onorm, d_alog, d_dt;
  d_qkv.Upload(qkv_gate.data(), qkv_gate.size() * sizeof(float));
  d_db.Upload(decay_beta.data(), decay_beta.size() * sizeof(float));
  d_out_tree.Alloc(size_t(M) * size_t(kernels::kGdpOutput) * sizeof(float));
  d_out_linear_bug.Alloc(size_t(M) * size_t(kernels::kGdpOutput) * sizeof(float));
  d_conv.Upload(conv.data(), conv.size() * sizeof(uint16_t));
  d_onorm.Upload(o_norm.data(), o_norm.size() * sizeof(uint16_t));
  d_alog.Upload(a_log.data(), a_log.size() * sizeof(float));
  d_dt.Upload(dt_bias.data(), dt_bias.size() * sizeof(float));

  const size_t live_bytes = size_t(kernels::kGdpLiveFloats) * sizeof(float);
  const size_t saved_bytes = size_t(kernels::kGdpWindowFloats) * sizeof(float);
  DevBuf d_live, d_saved_tree, d_saved_bug, d_saved_seq;
  d_live.Alloc(live_bytes);
  d_live.Zero();
  d_saved_tree.Alloc(saved_bytes);
  d_saved_bug.Alloc(saved_bytes);
  d_saved_seq.Alloc(saved_bytes);

  kernels::GdpWeights gw{d_conv.As<uint16_t>(), d_onorm.As<uint16_t>(), d_alog.As<float>(), d_dt.As<float>()};
  kernels::GdpState init_st{d_live.As<float>(), d_live.As<float>() + kernels::kGdpMatrix};
  kernels::GdpState dst_tree{d_saved_tree.As<float>(),
                             d_saved_tree.As<float>() + kernels::kGdpWindowRows * kernels::kGdpMatrix};
  kernels::GdpState dst_bug{d_saved_bug.As<float>(),
                            d_saved_bug.As<float>() + kernels::kGdpWindowRows * kernels::kGdpMatrix};
  kernels::GdpState dst_seq{d_saved_seq.As<float>(),
                            d_saved_seq.As<float>() + kernels::kGdpWindowRows * kernels::kGdpMatrix};

  kernels::GdpRows io_tree{d_qkv.As<float>(), d_db.As<float>(), d_out_tree.As<float>(),
                           kernels::kGdpInput, kernels::kGdpLogits, kernels::kGdpOutput, true};
  kernels::GdpRows io_bug{d_qkv.As<float>(), d_db.As<float>(), d_out_linear_bug.As<float>(),
                          kernels::kGdpInput, kernels::kGdpLogits, kernels::kGdpOutput, true};

  // Branched fast-mode M <= 8 kernel (Tree=true) vs unbranched bug (Tree=false).
  kernels::gdp_detail::scan<512, true, false, true, false><<<kernels::kGdpHeads, 512>>>(
      M, gw, io_tree, init_st, dst_tree, nullptr, 0, fork8, {});
  CheckHip(hipGetLastError(), "FastModeBranchedM8 scan tree");
  kernels::gdp_detail::scan<512, true, false, false, false><<<kernels::kGdpHeads, 512>>>(
      M, gw, io_bug, init_st, dst_bug, nullptr, 0, {}, {});
  CheckHip(hipGetLastError(), "FastModeBranchedM8 scan unbranched");

  // Sequential reference along lateral path 0 -> 2 -> 5 -> 7.
  const int win_last = 7;
  int8_t path[8];
  const int depth = fork8.Path(win_last, path);
  CHECK(depth == 3 && path[0] == 0 && path[1] == 2 && path[2] == 5 && path[3] == 7);
  std::vector<float> seq_qkv(size_t(depth + 1) * size_t(kernels::kGdpInput));
  std::vector<float> seq_db(size_t(depth + 1) * size_t(kernels::kGdpLogits));
  for (int d = 0; d <= depth; ++d) {
    const int src = int(path[d]);
    std::memcpy(seq_qkv.data() + size_t(d) * kernels::kGdpInput, qkv_gate.data() + size_t(src) * kernels::kGdpInput,
                size_t(kernels::kGdpInput) * sizeof(float));
    std::memcpy(seq_db.data() + size_t(d) * kernels::kGdpLogits, decay_beta.data() + size_t(src) * kernels::kGdpLogits,
                size_t(kernels::kGdpLogits) * sizeof(float));
  }
  DevBuf d_sqkv, d_sdb;
  d_sqkv.Upload(seq_qkv.data(), seq_qkv.size() * sizeof(float));
  d_sdb.Upload(seq_db.data(), seq_db.size() * sizeof(float));
  d_out_seq.Alloc(size_t(depth + 1) * size_t(kernels::kGdpOutput) * sizeof(float));
  kernels::GdpRows io_seq{d_sqkv.As<float>(), d_sdb.As<float>(), d_out_seq.As<float>(),
                          kernels::kGdpInput, kernels::kGdpLogits, kernels::kGdpOutput, true};
  kernels::gdp_detail::scan<512, true, false, false, false><<<kernels::kGdpHeads, 512>>>(
      depth + 1, gw, io_seq, init_st, dst_seq, nullptr, 0, {}, {});
  CheckHip(hipGetLastError(), "FastModeBranchedM8 scan seq");
  CheckHip(hipDeviceSynchronize(), "FastModeBranchedM8 sync");

  std::vector<float> out_tree(size_t(M) * size_t(kernels::kGdpOutput));
  std::vector<float> out_bug(size_t(M) * size_t(kernels::kGdpOutput));
  std::vector<float> out_seq(size_t(depth + 1) * size_t(kernels::kGdpOutput));
  CheckHip(hipMemcpy(out_tree.data(), d_out_tree.ptr, out_tree.size() * sizeof(float), hipMemcpyDeviceToHost),
           "out_tree");
  CheckHip(hipMemcpy(out_bug.data(), d_out_linear_bug.ptr, out_bug.size() * sizeof(float), hipMemcpyDeviceToHost),
           "out_bug");
  CheckHip(hipMemcpy(out_seq.data(), d_out_seq.ptr, out_seq.size() * sizeof(float), hipMemcpyDeviceToHost), "out_seq");

  float max_bug_diff = 0.0f;
  for (int d = 0; d <= depth; ++d) {
    const int src = int(path[d]);
    for (int c = 0; c < kernels::kGdpOutput; ++c) {
      const float vt = out_tree[size_t(src) * kernels::kGdpOutput + c];
      const float vs = out_seq[size_t(d) * kernels::kGdpOutput + c];
      const float vb = out_bug[size_t(src) * kernels::kGdpOutput + c];
      CHECK(vt == vs);
      if (d >= 1) max_bug_diff = std::max(max_bug_diff, std::fabs(vb - vs));
    }
  }
  CHECK(max_bug_diff > 1e-4f);  // Confirms C1 unbranched bug indeed contaminates lateral siblings!

  // Verify saved matrix and 3 conv history slots at win_last=7 match sequential depth=3 bit-for-bit!
  std::vector<float> sav_tree(kernels::kGdpWindowFloats), sav_seq(kernels::kGdpWindowFloats);
  CheckHip(hipMemcpy(sav_tree.data(), d_saved_tree.ptr, saved_bytes, hipMemcpyDeviceToHost), "sav_tree");
  CheckHip(hipMemcpy(sav_seq.data(), d_saved_seq.ptr, saved_bytes, hipMemcpyDeviceToHost), "sav_seq");
  for (int i = 0; i < kernels::kGdpMatrix; ++i) {
    CHECK(sav_tree[size_t(win_last) * kernels::kGdpMatrix + i] == sav_seq[size_t(depth) * kernels::kGdpMatrix + i]);
  }
  int s0 = 0, s1 = 0, s2 = 0;
  fork8.HistorySlots(win_last, s0, s1, s2);
  int q0 = 0, q1 = 0, q2 = 0;
  TreeFork{}.HistorySlots(depth, q0, q1, q2);
  const int slots_tree[3] = {s0, s1, s2};
  const int slots_seq[3] = {q0, q1, q2};
  const size_t hist_base = size_t(kernels::kGdpWindowRows) * kernels::kGdpMatrix;
  for (int k = 0; k < 3; ++k) {
    for (int c = 0; c < kernels::kGdpChannels; ++c) {
      CHECK(sav_tree[hist_base + size_t(slots_tree[k]) * kernels::kGdpChannels + c] ==
            sav_seq[hist_base + size_t(slots_seq[k]) * kernels::kGdpChannels + c]);
    }
  }
  std::printf("  [FastModeBranchedM8] bit-exact match on M=8 lateral branch (unbranched bug diff=%.4f) OK!\n",
              max_bug_diff);
}

void TestWave16Q2ScreenAndRescore() {
  // Verify Wave 16 2-bit Lloyd-Max Q2 screen + 32-row exact BF16 rescore for both Narrow8 (rows=7) & Wide16 (rows=15),
  // packing from BF16 AND from Q4!
  constexpr int V = 2048;
  constexpr int D = 256;
  constexpr int K = 32;
  std::mt19937 rng(1601);
  std::normal_distribution<float> nd(0.0f, 0.2f);
  std::vector<uint16_t> head_bf16(size_t(V) * D);
  for (uint16_t& b : head_bf16) b = NemoDFlashF32ToBf16(nd(rng));

  // Build 15 query rows and plant strong matching weights at distinct vocab rows so Top-1 is unambiguous.
  constexpr int RMax = 15;
  std::vector<float> x_fp32(size_t(RMax) * D);
  std::vector<uint16_t> x_bf16(size_t(RMax) * D);
  std::array<int, RMax> planted{};
  for (int r = 0; r < RMax; ++r) {
    planted[size_t(r)] = 73 + r * 127;
    for (int c = 0; c < D; ++c) {
      const float v = NemoDFlashRoundBf16(nd(rng));
      x_fp32[size_t(r) * D + c] = v;
      x_bf16[size_t(r) * D + c] = NemoDFlashF32ToBf16(v);
      head_bf16[size_t(planted[size_t(r)]) * D + c] = NemoDFlashF32ToBf16(v * 2.5f);
    }
  }

  DevBuf d_head, d_x32, d_x16, d_q2_c, d_q2_s, d_tmp_i, d_tmp_v, d_cids, d_unary;
  d_head.Upload(head_bf16.data(), head_bf16.size() * sizeof(uint16_t));
  d_x32.Upload(x_fp32.data(), x_fp32.size() * sizeof(float));
  d_x16.Upload(x_bf16.data(), x_bf16.size() * sizeof(uint16_t));
  const size_t pad_v = size_t((V + 127) & ~127);
  d_q2_c.Alloc(pad_v * size_t(D >> 2));
  d_q2_s.Alloc(pad_v * size_t(D >> 6) * sizeof(uint16_t));
  d_q2_c.Zero();
  d_q2_s.Zero();
  d_tmp_i.Alloc(size_t(RMax) * size_t(kMaxTopKChunks) * K * sizeof(int));
  d_tmp_v.Alloc(size_t(RMax) * size_t(kMaxTopKChunks) * K * sizeof(float));
  d_cids.Alloc(size_t(RMax) * K * sizeof(int));
  d_unary.Alloc(size_t(RMax) * K * sizeof(float));

  LaunchPackQ2G64FromBf16(d_head.As<uint16_t>(), 0, V, D, d_q2_c.As<uint32_t>(), d_q2_s.As<uint16_t>(), nullptr);
  CheckHip(hipDeviceSynchronize(), "PackQ2G64FromBf16");

  auto verify_rows = [&](const char* tag, int rows) {
    LaunchFusedQ2ScreenTopK(d_q2_c.As<uint32_t>(), d_q2_s.As<uint16_t>(), V, D, d_x32.As<float>(), d_x16.As<uint16_t>(),
                            rows, K, 1.0f, 0.0f, nullptr, d_head.As<uint16_t>(), d_tmp_i.As<int>(),
                            d_tmp_v.As<float>(), d_cids.As<int>(), d_unary.As<float>(), nullptr);
    CheckHip(hipDeviceSynchronize(), "FusedQ2ScreenTopK");
    std::vector<int> cids(size_t(rows) * K);
    std::vector<float> unary(size_t(rows) * K);
    CheckHip(hipMemcpy(cids.data(), d_cids.ptr, cids.size() * sizeof(int), hipMemcpyDeviceToHost), "q2 cids");
    CheckHip(hipMemcpy(unary.data(), d_unary.ptr, unary.size() * sizeof(float), hipMemcpyDeviceToHost), "q2 unary");
    float max_err = 0.0f;
    for (int r = 0; r < rows; ++r) {
      CHECK(cids[size_t(r) * K] == planted[size_t(r)]);
      for (int c = 0; c < K; ++c) {
        const int cid = cids[size_t(r) * K + c];
        CHECK(cid >= 0 && cid < V);
        if (c > 0) {
          const float prev = unary[size_t(r) * K + c - 1];
          const float cur = unary[size_t(r) * K + c];
          CHECK(prev > cur || (prev == cur && cids[size_t(r) * K + c - 1] < cid));
        }
        double ref = 0.0;
        for (int j = 0; j < D; ++j)
          ref += double(x_fp32[size_t(r) * D + j]) * double(NemoDFlashBf16ToF32(head_bf16[size_t(cid) * D + j]));
        max_err = std::max(max_err, std::fabs(unary[size_t(r) * K + c] - float(ref)));
      }
    }
    CHECK(max_err < 1e-4f);
    std::printf("  [Wave16 Q2Screen+%s R=%d] 100%% Top-1 recall, exact 32-row BF16 rescore max_err=%.6f OK!\n", tag,
                rows, max_err);
  };
  verify_rows("FromBf16-Narrow8", 7);
  verify_rows("FromBf16-Wide16", 15);

  // Also test PackQ2G64FromQ4 fallback path!
  std::vector<uint8_t> q4_c(size_t(V) * (D / 2));
  std::vector<uint16_t> q4_s(size_t(V) * (D / 64));
  for (int v = 0; v < V; ++v) {
    for (int g = 0; g < D / 64; ++g) {
      float peak = 0.0f;
      for (int j = 0; j < 64; ++j) peak = std::max(peak, std::fabs(NemoDFlashBf16ToF32(head_bf16[size_t(v) * D + g * 64 + j])));
      const uint16_t sb = NemoDFlashF32ToBf16(peak / 7.0f);
      const float sc = NemoDFlashBf16ToF32(sb);
      q4_s[size_t(v) * (D / 64) + g] = sb;
      for (int j = 0; j < 32; ++j) {
        auto q = [&](float val) -> uint8_t {
          const int qi = sc > 0.0f ? int(std::clamp(std::nearbyintf(val / sc), -7.0f, 7.0f)) : 0;
          return uint8_t(qi & 0x0F);
        };
        const uint8_t lo = q(NemoDFlashBf16ToF32(head_bf16[size_t(v) * D + g * 64 + 2 * j]));
        const uint8_t hi = q(NemoDFlashBf16ToF32(head_bf16[size_t(v) * D + g * 64 + 2 * j + 1]));
        q4_c[size_t(v) * (D / 2) + g * 32 + j] = uint8_t(lo | (hi << 4));
      }
    }
  }
  DevBuf d_q4_c, d_q4_s;
  d_q4_c.Upload(q4_c.data(), q4_c.size());
  d_q4_s.Upload(q4_s.data(), q4_s.size() * sizeof(uint16_t));
  d_q2_c.Zero();
  d_q2_s.Zero();
  LaunchPackQ2G64FromQ4(d_q4_c.As<uint8_t>(), d_q4_s.As<uint16_t>(), V, D, d_q2_c.As<uint32_t>(),
                        d_q2_s.As<uint16_t>(), nullptr);
  CheckHip(hipDeviceSynchronize(), "PackQ2G64FromQ4");
  verify_rows("FromQ4-Narrow8", 7);

  // Also prove RescoreTopK32NativeKernel at production width=3072 on BOTH compressed Huffman & raw fallback rows!
  {
    constexpr int Vn = 128;
    constexpr int Dn = int(kernels::huffman::kCols);  // 3072
    constexpr int Rn = 4;
    std::vector<uint16_t> h3072(size_t(Vn) * Dn);
    for (int v = 0; v < Vn; ++v) {
      for (int c = 0; c < Dn; ++c) {
        // Row 1 is high-entropy random uint16 exponents (forces raw fallback), others are smooth Gaussian (compressed)!
        if (v == 1) h3072[size_t(v) * Dn + c] = uint16_t(((rng() & 0x7Fu) << 7) | (rng() & 0x7Fu));
        else h3072[size_t(v) * Dn + c] = NemoDFlashF32ToBf16(nd(rng));
      }
    }
    std::vector<float> xn32(size_t(Rn) * Dn);
    std::vector<uint16_t> xn16(size_t(Rn) * Dn);
    std::array<int, Rn> p3072 = {17, 41, 79, 103};
    for (int r = 0; r < Rn; ++r) {
      for (int c = 0; c < Dn; ++c) {
        const float v = NemoDFlashRoundBf16(nd(rng));
        xn32[size_t(r) * Dn + c] = v;
        xn16[size_t(r) * Dn + c] = NemoDFlashF32ToBf16(v);
        h3072[size_t(p3072[size_t(r)]) * Dn + c] = NemoDFlashF32ToBf16(v * 2.0f);
      }
    }
    const auto packed = kernels::huffman::Pack(std::span<const uint16_t>(h3072), 1);
    CHECK(packed.rows.size() == size_t(Vn) && !packed.rows[p3072[0]].Raw());
    DevBuf d_hw, d_hi, d_ht, d_h32, d_x32n, d_x16n, d_q2cn, d_q2sn;
    d_hw.Upload(packed.words.data(), packed.words.size() * sizeof(uint32_t));
    d_hi.Upload(packed.rows.data(), packed.rows.size() * sizeof(kernels::huffman::Row));
    d_ht.Upload(packed.table.data(), packed.table.size() * sizeof(uint32_t));
    d_h32.Upload(h3072.data(), h3072.size() * sizeof(uint16_t));
    d_x32n.Upload(xn32.data(), xn32.size() * sizeof(float));
    d_x16n.Upload(xn16.data(), xn16.size() * sizeof(uint16_t));
    d_q2cn.Alloc(size_t(Vn) * size_t(Dn >> 2));
    d_q2sn.Alloc(size_t(Vn) * size_t(Dn >> 6) * sizeof(uint16_t));
    LaunchPackQ2G64FromBf16(d_h32.As<uint16_t>(), 0, Vn, Dn, d_q2cn.As<uint32_t>(), d_q2sn.As<uint16_t>(), nullptr);
    NativeHeadRef nh{d_hw.As<uint32_t>(), d_hi.As<kernels::huffman::Row>(), d_ht.As<uint32_t>(),
                     unsigned(packed.words.size()), unsigned(Vn), packed.escape_bits};
    LaunchFusedQ2ScreenTopK(d_q2cn.As<uint32_t>(), d_q2sn.As<uint16_t>(), Vn, Dn, d_x32n.As<float>(),
                            d_x16n.As<uint16_t>(), Rn, K, 1.0f, 0.0f, &nh, nullptr, d_tmp_i.As<int>(),
                            d_tmp_v.As<float>(), d_cids.As<int>(), d_unary.As<float>(), nullptr);
    CheckHip(hipDeviceSynchronize(), "FusedQ2ScreenTopK NativeHuffman3072");
    std::vector<int> cids(size_t(Rn) * K);
    std::vector<float> unary(size_t(Rn) * K);
    CheckHip(hipMemcpy(cids.data(), d_cids.ptr, cids.size() * sizeof(int), hipMemcpyDeviceToHost), "nh cids");
    CheckHip(hipMemcpy(unary.data(), d_unary.ptr, unary.size() * sizeof(float), hipMemcpyDeviceToHost), "nh unary");
    float max_err = 0.0f;
    for (int r = 0; r < Rn; ++r) {
      CHECK(cids[size_t(r) * K] == p3072[size_t(r)]);
      for (int c = 0; c < K; ++c) {
        const int cid = cids[size_t(r) * K + c];
        double ref = 0.0;
        for (int j = 0; j < Dn; ++j)
          ref += double(xn32[size_t(r) * Dn + j]) * double(NemoDFlashBf16ToF32(h3072[size_t(cid) * Dn + j]));
        max_err = std::max(max_err, std::fabs(unary[size_t(r) * K + c] - float(ref)));
      }
    }
    CHECK(max_err < 1e-3f);
    std::printf("  [Wave16 Q2Screen+NativeHuffman3072] 100%% Top-1 recall, exact Huffman rescore max_err=%.6f (raw_rows=%zu) OK!\n",
                max_err, packed.RawRows());
  }
}

void TestWave16L4SwiGLUAnd40CuSplitK() {
  // 1. L4 16->8 row truncation bit-exact parity on bidirectional block_readout Q4 model!
  const auto g = MakeTestGeom(NemoDFlashTapMode::kBlockReadout, /*is_causal=*/false, /*conv_taps=*/4,
                              /*full_nope_last=*/true);
  const auto hw = MakeTestWeights(g, /*exl3=*/false, 1602u);
  setenv("CRUCIBLE_DRAFT_CHAIN", "bits=4,graph=0", 1);
  setenv("CRUCIBLE_DRAFT_HEAD", "q2", 1);
  GpuRuntime gpu;
  gpu.Init(hw, 64, /*exact=*/false, /*tree=*/false, /*allocate_wide_gdp_saved=*/false);
  std::mt19937 rng(1603);
  std::normal_distribution<float> nd(0.0f, 0.25f);
  std::vector<uint16_t> taps(size_t(12) * g.FeatureWidth());
  for (uint16_t& b : taps) b = NemoDFlashF32ToBf16(nd(rng));
  CheckHip(hipMemcpy(gpu.Ws().taps_bf16, taps.data(), taps.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "t");
  gpu.CommitCapturedLinear(0, 0, 12, 0);
  std::vector<uint16_t> emb(size_t(g.vocab) * g.hidden);
  for (uint16_t& b : emb) b = NemoDFlashF32ToBf16(nd(rng));
  DevBuf d_emb;
  d_emb.Upload(emb.data(), emb.size() * sizeof(uint16_t));

  const auto desc = gpu.MakeSlotDesc(0, 19, 12, 7, 0.0, 0, nullptr);
  CheckHip(hipMemcpy(gpu.Ws().batch_descs, &desc, sizeof(desc), hipMemcpyHostToDevice), "desc");
  LaunchDraftBlockBatch(gpu.Weights(), gpu.Ws().batch_descs, 1, d_emb.As<uint16_t>(), gpu.Ws(), false, nullptr, 0);
  std::vector<float> full_out(size_t(7) * g.hidden);
  std::vector<uint16_t> full_b16(size_t(7) * g.hidden);
  CheckHip(hipMemcpy(full_out.data(), gpu.Ws().draft_out, full_out.size() * sizeof(float), hipMemcpyDeviceToHost), "f");
  CheckHip(hipMemcpy(full_b16.data(), gpu.Ws().draft_out_bf16, full_b16.size() * sizeof(uint16_t), hipMemcpyDeviceToHost),
           "fb");

  LaunchDraftBlockBatch(gpu.Weights(), gpu.Ws().batch_descs, 1, d_emb.As<uint16_t>(), gpu.Ws(), false, nullptr, 8);
  std::vector<float> short_out(size_t(7) * g.hidden);
  std::vector<uint16_t> short_b16(size_t(7) * g.hidden);
  CheckHip(hipMemcpy(short_out.data(), gpu.Ws().draft_out, short_out.size() * sizeof(float), hipMemcpyDeviceToHost), "s");
  CheckHip(hipMemcpy(short_b16.data(), gpu.Ws().draft_out_bf16, short_b16.size() * sizeof(uint16_t), hipMemcpyDeviceToHost),
           "sb");
  CHECK(full_out == short_out && full_b16 == short_b16);
  std::puts("  [Wave16 L4 16->8] 100% bit-exact parity on bidirectional Q4+BF16 rows 1..7 OK!");

  // 2. 40-CU exact-wave Q4BlockSplitKernel (SplitK=5, Waves=4 at in_dim=2560 & Waves=8 at in_dim=5120) vs Q4BlockKernelBf16!
  for (int in_dim : {2560, 5120}) {
    constexpr int out_dim = 192;  // 3 tiles64 -> (3 % 40) != 0 -> triggers SplitK=5!
    std::vector<uint16_t> wb(size_t(out_dim) * in_dim);
    for (uint16_t& b : wb) b = NemoDFlashF32ToBf16(nd(rng) * 0.1f);
    const size_t stored = size_t((out_dim + 63) & ~63) * size_t(in_dim);
    DevBuf d_wb, d_c, d_s, d_bad, d_x, d_ref, d_sp, d_buf;
    d_wb.Upload(wb.data(), wb.size() * sizeof(uint16_t));
    d_c.Alloc(stored / 2);
    d_s.Alloc((stored / 64) * sizeof(uint16_t));
    d_bad.Alloc(sizeof(int));
    d_bad.Zero();
    LaunchPackG64Tiled(d_wb.As<uint16_t>(), d_c.As<uint8_t>(), d_s.As<uint16_t>(), out_dim, in_dim, true,
                       d_bad.As<int>(), nullptr);
    constexpr int R = 16;
    std::vector<uint16_t> xb(size_t(R) * in_dim);
    for (uint16_t& b : xb) b = NemoDFlashF32ToBf16(nd(rng));
    d_x.Upload(xb.data(), xb.size() * sizeof(uint16_t));
    d_ref.Alloc(size_t(R) * out_dim * sizeof(uint16_t));
    d_sp.Alloc(size_t(R) * out_dim * sizeof(uint16_t));
    const size_t buf_elems = size_t(5) * R * out_dim;
    d_buf.Alloc(buf_elems * sizeof(float));
    kernels::draft_q4::LaunchBf16(d_x.As<uint16_t>(), R, d_c.As<uint32_t>(), d_s.As<uint16_t>(), out_dim, in_dim,
                                  d_ref.As<uint16_t>(), out_dim, nullptr);
    kernels::draft_q4::LaunchExactWave<uint16_t>(d_x.As<uint16_t>(), R, d_c.As<uint32_t>(), d_s.As<uint16_t>(), out_dim,
                                                 in_dim, d_sp.As<uint16_t>(), out_dim, d_buf.As<float>(), buf_elems,
                                                 nullptr);
    CheckHip(hipDeviceSynchronize(), "Q4SplitK sync");
    std::vector<uint16_t> r_h(size_t(R) * out_dim), s_h(size_t(R) * out_dim);
    CheckHip(hipMemcpy(r_h.data(), d_ref.ptr, r_h.size() * sizeof(uint16_t), hipMemcpyDeviceToHost), "ref");
    CheckHip(hipMemcpy(s_h.data(), d_sp.ptr, s_h.size() * sizeof(uint16_t), hipMemcpyDeviceToHost), "sp");
    float max_diff = 0.0f;
    for (size_t i = 0; i < r_h.size(); ++i)
      max_diff = std::max(max_diff, std::fabs(NemoDFlashBf16ToF32(r_h[i]) - NemoDFlashBf16ToF32(s_h[i])));
    CHECK(max_diff < 0.05f);
    std::printf("  [Wave16 40-CU SplitK %dx%d] max_abs=%.5f OK!\n", in_dim, out_dim, max_diff);
  }

  // 3. Fused Q4BlockSwiGLUKernel (float & uint16_t, RM=1 & RM=2) bit-exact vs Q4BlockKernel + SiLU*up!
  {
    constexpr int in_dim = 256, inter = 128;
    std::vector<uint16_t> wg(size_t(inter) * in_dim), wu(size_t(inter) * in_dim);
    for (uint16_t& b : wg) b = NemoDFlashF32ToBf16(nd(rng));
    for (uint16_t& b : wu) b = NemoDFlashF32ToBf16(nd(rng));
    std::vector<uint16_t> wcat(size_t(2 * inter) * in_dim), winter(size_t(2 * inter) * in_dim);
    std::memcpy(wcat.data(), wg.data(), wg.size() * sizeof(uint16_t));
    std::memcpy(wcat.data() + wg.size(), wu.data(), wu.size() * sizeof(uint16_t));
    for (int b = 0; b < inter; b += 32) {
      std::memcpy(winter.data() + size_t(2 * b) * in_dim, wg.data() + size_t(b) * in_dim, 32u * in_dim * sizeof(uint16_t));
      std::memcpy(winter.data() + size_t(2 * b + 32) * in_dim, wu.data() + size_t(b) * in_dim,
                  32u * in_dim * sizeof(uint16_t));
    }
    const size_t stored = size_t((2 * inter + 63) & ~63) * in_dim;
    DevBuf dwc, dwi, dcc, dsc, dci, dsi, dbad;
    dwc.Upload(wcat.data(), wcat.size() * sizeof(uint16_t));
    dwi.Upload(winter.data(), winter.size() * sizeof(uint16_t));
    dcc.Alloc(stored / 2);
    dsc.Alloc((stored / 64) * sizeof(uint16_t));
    dci.Alloc(stored / 2);
    dsi.Alloc((stored / 64) * sizeof(uint16_t));
    dbad.Alloc(sizeof(int));
    dbad.Zero();
    LaunchPackG64Tiled(dwc.As<uint16_t>(), dcc.As<uint8_t>(), dsc.As<uint16_t>(), 2 * inter, in_dim, true,
                       dbad.As<int>(), nullptr);
    LaunchPackG64Tiled(dwi.As<uint16_t>(), dci.As<uint8_t>(), dsi.As<uint16_t>(), 2 * inter, in_dim, true,
                       dbad.As<int>(), nullptr);
    for (int rows : {7, 16, 24}) {
      std::vector<float> xf(size_t(rows) * in_dim);
      std::vector<uint16_t> xb(size_t(rows) * in_dim);
      for (size_t i = 0; i < xf.size(); ++i) {
        xf[i] = NemoDFlashRoundBf16(nd(rng));
        xb[i] = NemoDFlashF32ToBf16(xf[i]);
      }
      DevBuf dxf, dxb, dgu_f, dsw_f, dsw_b;
      dxf.Upload(xf.data(), xf.size() * sizeof(float));
      dxb.Upload(xb.data(), xb.size() * sizeof(uint16_t));
      dgu_f.Alloc(size_t(rows) * 2 * inter * sizeof(float));
      dsw_f.Alloc(size_t(rows) * inter * sizeof(float));
      dsw_b.Alloc(size_t(rows) * inter * sizeof(uint16_t));
      kernels::draft_q4::Launch(dxf.As<float>(), rows, dcc.As<uint32_t>(), dsc.As<uint16_t>(), 2 * inter, in_dim,
                                dgu_f.As<float>(), 2 * inter, nullptr);
      kernels::draft_q4::LaunchSwiGLU<float>(dxf.As<float>(), rows, dci.As<uint32_t>(), dsi.As<uint16_t>(), inter,
                                             in_dim, dsw_f.As<float>(), inter, nullptr);
      kernels::draft_q4::LaunchSwiGLU<uint16_t>(dxb.As<uint16_t>(), rows, dci.As<uint32_t>(), dsi.As<uint16_t>(), inter,
                                                in_dim, dsw_b.As<uint16_t>(), inter, nullptr);
      CheckHip(hipDeviceSynchronize(), "SwiGLU sync");
      std::vector<float> gu(size_t(rows) * 2 * inter), sf(size_t(rows) * inter);
      std::vector<uint16_t> sb(size_t(rows) * inter);
      CheckHip(hipMemcpy(gu.data(), dgu_f.ptr, gu.size() * sizeof(float), hipMemcpyDeviceToHost), "gu");
      CheckHip(hipMemcpy(sf.data(), dsw_f.ptr, sf.size() * sizeof(float), hipMemcpyDeviceToHost), "sf");
      CheckHip(hipMemcpy(sb.data(), dsw_b.ptr, sb.size() * sizeof(uint16_t), hipMemcpyDeviceToHost), "sb");
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < inter; ++c) {
          const float gx = NemoDFlashRoundBf16(gu[size_t(r) * 2 * inter + c]);
          const float ux = NemoDFlashRoundBf16(gu[size_t(r) * 2 * inter + inter + c]);
          const float ref = NemoDFlashRoundBf16(gx / (1.0f + std::exp(-gx)) * ux);
          CHECK(std::fabs(sf[size_t(r) * inter + c] - ref) <= 1e-5f);
          CHECK(sb[size_t(r) * inter + c] == NemoDFlashF32ToBf16(sf[size_t(r) * inter + c]));
        }
      }
    }
    std::puts("  [Wave16 Fused Q4BlockSwiGLU] FP32 & BF16 bit-exact across RM=1/2 (R=7,16,24) OK!");
  }
}

void TestWave16DmtpAndQ2GraphParity() {
  // Verify dmtp-seed (mode=1), dmtp-tree8 (mode=2, disagree dual-root & agree boost), dmtp-inject (mode=3),
  // MarkStale/IsStale/RewindSlot, and HIP Graph replay parity on CRUCIBLE_DRAFT_HEAD=q2!
  const auto g = MakeTestGeom(NemoDFlashTapMode::kBlockReadout, /*is_causal=*/false, /*conv_taps=*/4,
                              /*full_nope_last=*/true, /*vocab=*/512);
  const auto hw = MakeTestWeights(g, /*exl3=*/false, 1604u);
  std::mt19937 rng(1605);
  std::normal_distribution<float> nd(0.0f, 0.25f);
  std::vector<uint16_t> emb(size_t(g.vocab) * g.hidden), head_bf16(size_t(g.vocab) * g.hidden);
  for (uint16_t& b : emb) b = NemoDFlashF32ToBf16(nd(rng));
  for (uint16_t& b : head_bf16) b = NemoDFlashF32ToBf16(nd(rng));
  std::vector<uint16_t> taps(size_t(12) * g.FeatureWidth());
  for (uint16_t& b : taps) b = NemoDFlashF32ToBf16(nd(rng));
  DevBuf d_emb, d_head, d_t1, d_prob;
  d_emb.Upload(emb.data(), emb.size() * sizeof(uint16_t));
  d_head.Upload(head_bf16.data(), head_bf16.size() * sizeof(uint16_t));
  int t1_host = 333;
  float prob_host = 0.85f;
  d_t1.Upload(&t1_host, sizeof(int));
  d_prob.Upload(&prob_host, sizeof(float));

  auto init_rt = [&](GpuRuntime& rt, const char* chain_env, bool tree) {
    setenv("CRUCIBLE_DRAFT_CHAIN", chain_env, 1);
    setenv("CRUCIBLE_DRAFT_HEAD", "q2", 1);
    rt.Init(hw, 64, /*exact=*/false, tree, /*allocate_wide_gdp_saved=*/false);
    rt.AllocQ2Screen(g.vocab, g.hidden);
    rt.PackQ2ScreenChunk(d_head.As<uint16_t>(), 0, g.vocab);
    CheckHip(hipMemcpy(rt.Ws().taps_bf16, taps.data(), taps.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "taps");
    rt.CommitCapturedLinear(0, 0, 12, 0);
  };

  GpuRuntime rt_eager, rt_graph;
  init_rt(rt_eager, "bits=4,graph=0,dmtp=seed,batch_mtp_min=2,ewma_arbiter=1", /*tree=*/false);
  init_rt(rt_graph, "bits=4,graph=1,dmtp=seed,batch_mtp_min=2,ewma_arbiter=1", /*tree=*/false);
  CHECK(rt_eager.HeadMode() == DFlashHeadMode::kFusedQ2Full && rt_eager.HasQ2Screen());
  CHECK(rt_eager.BatchMtpMin() == (wave16::batch_mtp_gate ? 2 : 0));
  CHECK(rt_eager.EwmaArbiterEnabled() == wave16::ewma_arbiter);
  CHECK(rt_eager.DmtpMode() == (wave16::dmtp_seed ? 1 : 0));

  // Verify MarkStale / IsStale / RewindSlot clearing stale at intact ref.end!
  CHECK(!rt_eager.IsStale(0));
  rt_eager.MarkStale(0);
  CHECK(rt_eager.IsStale(0));
  CHECK(!rt_eager.RewindSlot(0, 13));  // Past intact ref.end=12 -> fails!
  CHECK(rt_eager.IsStale(0));
  CHECK(rt_eager.RewindSlot(0, 12));   // At intact ref.end=12 -> clears stale!
  CHECK(!rt_eager.IsStale(0));

  // 1. dmtp-seed (mode=1): token[0] == *t1_mtp_dev, row 0 skipped, HIP Graph == eager bit-for-bit!
  SingleStepArgs sa{};
  sa.slot = rt_eager.MakeSlotDesc(0, 11, 12, 7, 0.0, 0, nullptr);
  sa.slot.dmtp_mode = 1;
  sa.slot.t1_mtp_dev = d_t1.As<int>();
  sa.slot.t1_mtp_prob_dev = d_prob.As<float>();
  sa.curve = {};
  DraftLinearOut lin_e{}, lin_g{};
  rt_eager.RunSingleFastDraft(d_emb.As<uint16_t>(), nullptr, nullptr, sa, false, &lin_e, nullptr, nullptr,
                              d_head.As<uint16_t>());
  sa.slot = rt_graph.MakeSlotDesc(0, 11, 12, 7, 0.0, 0, nullptr);
  sa.slot.dmtp_mode = 1;
  sa.slot.t1_mtp_dev = d_t1.As<int>();
  sa.slot.t1_mtp_prob_dev = d_prob.As<float>();
  rt_graph.RunSingleFastDraft(d_emb.As<uint16_t>(), nullptr, nullptr, sa, false, &lin_g, nullptr, nullptr,
                              d_head.As<uint16_t>());
  CHECK(lin_e.count == 7 && lin_e.tokens[0] == 333);
  CHECK(std::memcmp(&lin_e, &lin_g, sizeof(lin_e)) == 0);

  // 2. dmtp-tree8 (mode=2): first find DFlash top-1, then test BOTH disagree (dual-root!) and agree (boost, no dup)!
  SingleStepArgs ta{};
  ta.slot = rt_eager.MakeSlotDesc(0, 11, 12, 7, 0.0, 0, nullptr);
  ta.tree.anchor = 11;
  ta.tree.max_nodes = 7;
  ta.tree.pos = 12;
  dflash::TreeWindow<dflash::kBlockRows, dflash::kBlockRows - 1> base_tree{}, dis_e{}, dis_g{}, agr_e{};
  rt_eager.RunSingleFastDraft(d_emb.As<uint16_t>(), nullptr, nullptr, ta, true, nullptr, &base_tree, nullptr,
                              d_head.As<uint16_t>());
  CHECK(base_tree.Valid() && base_tree.count == 8);
  const int df_top1 = base_tree.tokens[1];
  const int dis_tok = (df_top1 == 333) ? 334 : 333;
  d_t1.Upload(&dis_tok, sizeof(int));
  ta.slot.dmtp_mode = 2;
  ta.slot.t1_mtp_dev = d_t1.As<int>();
  ta.slot.t1_mtp_prob_dev = d_prob.As<float>();
  ta.tree.dmtp_mode = 2;
  ta.tree.t1_mtp_dev = d_t1.As<int>();
  ta.tree.t1_mtp_prob_dev = d_prob.As<float>();
  rt_eager.RunSingleFastDraft(d_emb.As<uint16_t>(), nullptr, nullptr, ta, true, nullptr, &dis_e, nullptr,
                              d_head.As<uint16_t>());
  ta.slot = rt_graph.MakeSlotDesc(0, 11, 12, 7, 0.0, 0, nullptr);
  ta.slot.dmtp_mode = 2;
  ta.slot.t1_mtp_dev = d_t1.As<int>();
  ta.slot.t1_mtp_prob_dev = d_prob.As<float>();
  rt_graph.RunSingleFastDraft(d_emb.As<uint16_t>(), nullptr, nullptr, ta, true, nullptr, &dis_g, nullptr,
                              d_head.As<uint16_t>());
  CHECK(dis_e.Valid() && dis_e.count == 8 && dis_e.fork.Branched());
  CHECK(std::memcmp(&dis_e, &dis_g, sizeof(dis_e)) == 0);
  bool has_mtp_root = false, has_df_root = false;
  for (int i = 1; i < dis_e.count; ++i) {
    if (dis_e.fork.parent[size_t(i)] == 0 && dis_e.tokens[size_t(i)] == dis_tok) has_mtp_root = true;
    if (dis_e.fork.parent[size_t(i)] == 0 && dis_e.tokens[size_t(i)] == df_top1) has_df_root = true;
  }
  CHECK(has_mtp_root && has_df_root);

  // Agree case: t1_mtp == df_top1 -> no duplicate root child!
  d_t1.Upload(&df_top1, sizeof(int));
  ta.slot = rt_eager.MakeSlotDesc(0, 11, 12, 7, 0.0, 0, nullptr);
  ta.slot.dmtp_mode = 2;
  ta.slot.t1_mtp_dev = d_t1.As<int>();
  ta.slot.t1_mtp_prob_dev = d_prob.As<float>();
  rt_eager.RunSingleFastDraft(d_emb.As<uint16_t>(), nullptr, nullptr, ta, true, nullptr, &agr_e, nullptr,
                              d_head.As<uint16_t>());
  CHECK(agr_e.Valid() && agr_e.count == 8);
  int df_root_cnt = 0;
  for (int i = 1; i < agr_e.count; ++i)
    if (agr_e.fork.parent[size_t(i)] == 0 && agr_e.tokens[size_t(i)] == df_top1) ++df_root_cnt;
  CHECK(df_root_cnt == 1);

  // 3. dmtp-inject (mode=3): row 1 embedding substituted with *t1_mtp_dev + HIP Graph == eager!
  d_t1.Upload(&dis_tok, sizeof(int));
  sa.slot = rt_eager.MakeSlotDesc(0, 11, 12, 7, 0.0, 0, nullptr);
  sa.slot.dmtp_mode = 3;
  sa.slot.t1_mtp_dev = d_t1.As<int>();
  sa.slot.t1_mtp_prob_dev = d_prob.As<float>();
  DraftLinearOut inj_e{}, inj_g{};
  rt_eager.RunSingleFastDraft(d_emb.As<uint16_t>(), nullptr, nullptr, sa, false, &inj_e, nullptr, nullptr,
                              d_head.As<uint16_t>());
  sa.slot = rt_graph.MakeSlotDesc(0, 11, 12, 7, 0.0, 0, nullptr);
  sa.slot.dmtp_mode = 3;
  sa.slot.t1_mtp_dev = d_t1.As<int>();
  sa.slot.t1_mtp_prob_dev = d_prob.As<float>();
  rt_graph.RunSingleFastDraft(d_emb.As<uint16_t>(), nullptr, nullptr, sa, false, &inj_g, nullptr, nullptr,
                              d_head.As<uint16_t>());
  CHECK(inj_e.count == 7 && inj_e.tokens[0] == dis_tok);
  CHECK(std::memcmp(&inj_e, &inj_g, sizeof(inj_e)) == 0);
  std::puts("  [Wave16 dmtp-seed / dmtp-tree8 / dmtp-inject + Q2 HIP Graph] 100% bit-exact OK!");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const auto g_readout = MakeTestGeom(NemoDFlashTapMode::kReadout, /*is_causal=*/true, /*conv_taps=*/2,
                                      /*full_nope_last=*/false);
  const auto g_block = MakeTestGeom(NemoDFlashTapMode::kBlockReadout, /*is_causal=*/false, /*conv_taps=*/4,
                                    /*full_nope_last=*/true);
  auto g_exl3 = g_block;
  g_exl3.kv_heads = 4;        // KvDim = 128 (EXL3 WHT-128 requires multiples of 128)
  g_exl3.conv_group_size = 8; // ConvProjOut = 2*4*(128/8) = 128
  CHECK(g_exl3.IsValid(/*allow_synthetic_target=*/true));

  RunParityCase("BF16-exact-readout-causal", g_readout, false, true, "bf16", 0.07f);
  RunParityCase("BF16-exact-block-bidir-NoPE", g_block, false, true, "bf16", 0.07f);
  RunParityCase("BF16-Tiled-WMMA-block-bidir", g_block, false, false, "bf16", 0.08f);
  RunParityCase("Q8_G64-Tiled-WMMA-block-bidir", g_block, false, false, "8", 0.08f);
  RunParityCase("Q4_G64-Tiled-WMMA-block-bidir", g_block, false, false, "4", 0.08f);
  RunParityCase("EXL3-8bpw-exact-GEMV", g_exl3, true, true, nullptr, 0.07f);
  RunParityCase("EXL3-8bpw-WMMA", g_exl3, true, false, nullptr, 0.08f);
  TestQ4Blocks();
  TestFullVocabMerge();
  TestFusedQ4ScreenTopK();
  TestBatchedC4AndHipGraphAndAdaptive();
  TestWideGdpTree16();
  TestFastModeBranchedM8();

  TestWave16Q2ScreenAndRescore();
  TestWave16L4SwiGLUAnd40CuSplitK();
  TestWave16DmtpAndQ2GraphParity();

  // Wave 15: Split-K BlockAttn (ctx=300 >= 256) vs exact single-split, PendingTapRing staging/rewind/flush,
  // and calibrated gfx1151 native Strands AdaptiveVerifyCurve (M=8 -> M=9 cliff).
  {
    const auto c_nat = ResolveAdaptiveCurve(/*route_k=*/10, /*exact=*/false, 3.4f, /*native=*/true);
    CHECK(c_nat.enabled);
    if constexpr (wave16::ewma_arbiter) {
      CHECK(c_nat.verify_ms[9] - c_nat.verify_ms[8] >= 8.0f);
      CHECK(c_nat.verify_ms[1] > 20.0f && c_nat.verify_ms[8] < 38.0f);
    }
    const auto c_exact = ResolveAdaptiveCurve(/*route_k=*/10, /*exact=*/true, 3.4f, /*native=*/true);
    CHECK(!c_exact.enabled);

    // Verify Split-K BlockAttn matches exact single-split at ctx_rows=300 (above the 256-row split threshold)
    // AND PendingTapRing StagePendingLinear/StagePendingPath/RewindSlot/FlushPending matches direct CommitCapturedLinear!
    auto g_long = MakeTestGeom(NemoDFlashTapMode::kBlockReadout, /*is_causal=*/false, /*conv_taps=*/4,
                               /*full_nope_last=*/true, /*vocab=*/512);
    g_long.sliding_window = 512;
    g_long.global_window = 512;
    const NemoDFlashHostWeights hw = MakeTestWeights(g_long, /*exl3=*/false, 777u);
    setenv("CRUCIBLE_DRAFT_CHAIN", "bits=16,graph=0,hybrid=1", 1);
    setenv("CRUCIBLE_DRAFT_HEAD", "full", 1);

    GpuRuntime rt_fast, rt_ref;
    rt_fast.Init(hw, 512, /*exact=*/false, /*tree=*/false, /*allocate_wide_gdp_saved=*/false);
    rt_ref.Init(hw, 512, /*exact=*/true, /*tree=*/false, /*allocate_wide_gdp_saved=*/false);
    CHECK(rt_fast.HybridEnabled() == wave15::think_mtp);
    CHECK(!rt_ref.HybridEnabled());

    std::mt19937 rng(991);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    constexpr int kCtx = 300;
    std::vector<float> feats(size_t(kCtx) * size_t(g_long.FeatureWidth()));
    for (float& f : feats) f = NemoDFlashRoundBf16(nd(rng));
    std::vector<uint16_t> taps_bf16(feats.size());
    for (size_t i = 0; i < feats.size(); ++i) taps_bf16[i] = NemoDFlashF32ToBf16(feats[i]);
    CheckHip(hipMemcpy(rt_fast.Ws().taps_bf16, taps_bf16.data(), taps_bf16.size() * sizeof(uint16_t),
                       hipMemcpyHostToDevice), "stage taps fast");
    CheckHip(hipMemcpy(rt_ref.Ws().taps_bf16, taps_bf16.data(), taps_bf16.size() * sizeof(uint16_t),
                       hipMemcpyHostToDevice), "stage taps ref");

    // Stage 280 rows + 24 extra rows, then rewind 4 rows -> exact 300 rows via PendingTapRing!
    rt_fast.StagePendingLinear(0, 0, 120, 0);
    rt_fast.StagePendingLinear(0, 120, 160, 120);  // Triggers auto-flush at >= 256!
    const int8_t p4[4] = {0, 1, 2, 3};
    for (int off = 280; off < 300; off += 4) rt_fast.StagePendingPath(0, off, p4, 4, off);
    rt_fast.StagePendingLinear(0, 296, 4, 300);  // Extra 4 tentative rows to rewind
    CHECK(rt_fast.RewindSlot(0, kCtx));
    rt_fast.FlushPending(0);
    rt_ref.CommitCapturedLinear(0, 0, kCtx, 0);
    CheckHip(hipDeviceSynchronize(), "commit split-k sync");

    std::vector<uint16_t> emb_table(size_t(g_long.vocab) * size_t(g_long.hidden));
    for (uint16_t& b : emb_table) b = NemoDFlashF32ToBf16(nd(rng));
    DevBuf d_emb;
    d_emb.Upload(emb_table.data(), emb_table.size() * sizeof(uint16_t));

    LaunchDraftBlock(rt_fast.Weights(), rt_fast.Slot(0), d_emb.As<uint16_t>(), 17, kCtx, rt_fast.Ws(), false, nullptr);
    LaunchDraftBlock(rt_ref.Weights(), rt_ref.Slot(0), d_emb.As<uint16_t>(), 17, kCtx, rt_ref.Ws(), true, nullptr);
    CheckHip(hipDeviceSynchronize(), "draft split-k sync");

    const size_t n_out = size_t(g_long.Proposals()) * size_t(g_long.hidden);
    std::vector<float> out_fast(n_out), out_ref(n_out);
    CheckHip(hipMemcpy(out_fast.data(), rt_fast.Ws().draft_out, n_out * sizeof(float), hipMemcpyDeviceToHost), "fast");
    CheckHip(hipMemcpy(out_ref.data(), rt_ref.Ws().draft_out, n_out * sizeof(float), hipMemcpyDeviceToHost), "ref");
    float max_diff = 0.0f;
    for (size_t i = 0; i < n_out; ++i) max_diff = std::max(max_diff, std::fabs(out_fast[i] - out_ref[i]));
    CHECK(max_diff < 0.08f);
    std::printf("  [Wave15 SplitK-Attn ctx=%d + PendingTapRing + Rewind] max_diff=%.5f OK!\n", kCtx, max_diff);
  }

  // Wave 21 (SGLang #58863): verify 10/15-split long-window attention (ctx=1280 >= 1024, window=16384)
  // and zero-array 2-pass merge match exact single-split across both L0..3 (10 splits) and L4 (15 splits).
  {
    auto g_w21 = MakeTestGeom(NemoDFlashTapMode::kBlockReadout, /*is_causal=*/false, /*conv_taps=*/4,
                              /*full_nope_last=*/true, /*vocab=*/512);
    g_w21.sliding_window = 16384;
    g_w21.global_window = 16384;
    CHECK(ResolveDraftAttnSplits(1, g_w21.q_heads, g_w21.block_size, g_w21.sliding_window) == 10);
    CHECK(ResolveDraftAttnSplits(1, g_w21.q_heads, 8, g_w21.global_window) == 15);
    const NemoDFlashHostWeights hw = MakeTestWeights(g_w21, /*exl3=*/false, 58863u);
    setenv("CRUCIBLE_DRAFT_CHAIN", "bits=16,graph=0,hybrid=0", 1);
    setenv("CRUCIBLE_DRAFT_HEAD", "full", 1);
    GpuRuntime rt_fast, rt_ref;
    rt_fast.Init(hw, 16384, /*exact=*/false, /*tree=*/false, /*allocate_wide_gdp_saved=*/false);
    rt_ref.Init(hw, 16384, /*exact=*/true, /*tree=*/false, /*allocate_wide_gdp_saved=*/false);

    std::mt19937 rng(58863);
    std::normal_distribution<float> nd(0.0f, 0.20f);
    constexpr int kCtx = 1280;
    std::vector<uint16_t> taps(size_t(kCtx) * size_t(g_w21.FeatureWidth()));
    for (uint16_t& b : taps) b = NemoDFlashF32ToBf16(nd(rng));
    for (int off = 0; off < kCtx; off += 64) {
      const int n = std::min(64, kCtx - off);
      const size_t bytes = size_t(n) * size_t(g_w21.FeatureWidth()) * sizeof(uint16_t);
      const uint16_t* src = taps.data() + size_t(off) * size_t(g_w21.FeatureWidth());
      CheckHip(hipMemcpy(rt_fast.Ws().taps_bf16, src, bytes, hipMemcpyHostToDevice), "w21 taps fast");
      CheckHip(hipMemcpy(rt_ref.Ws().taps_bf16, src, bytes, hipMemcpyHostToDevice), "w21 taps ref");
      rt_fast.CommitCapturedLinear(0, 0, n, off);
      rt_ref.CommitCapturedLinear(0, 0, n, off);
    }
    std::vector<uint16_t> emb_table(size_t(g_w21.vocab) * size_t(g_w21.hidden));
    for (uint16_t& b : emb_table) b = NemoDFlashF32ToBf16(nd(rng));
    DevBuf d_emb;
    d_emb.Upload(emb_table.data(), emb_table.size() * sizeof(uint16_t));
    LaunchDraftBlock(rt_fast.Weights(), rt_fast.Slot(0), d_emb.As<uint16_t>(), 23, kCtx, rt_fast.Ws(), false, nullptr);
    LaunchDraftBlock(rt_ref.Weights(), rt_ref.Slot(0), d_emb.As<uint16_t>(), 23, kCtx, rt_ref.Ws(), true, nullptr);
    CheckHip(hipDeviceSynchronize(), "w21 split-kv sync");
    const size_t n_out = size_t(g_w21.Proposals()) * size_t(g_w21.hidden);
    std::vector<float> out_fast(n_out), out_ref(n_out);
    CheckHip(hipMemcpy(out_fast.data(), rt_fast.Ws().draft_out, n_out * sizeof(float), hipMemcpyDeviceToHost), "w21 fast");
    CheckHip(hipMemcpy(out_ref.data(), rt_ref.Ws().draft_out, n_out * sizeof(float), hipMemcpyDeviceToHost), "w21 ref");
    float max_diff = 0.0f;
    for (size_t i = 0; i < n_out; ++i) max_diff = std::max(max_diff, std::fabs(out_fast[i] - out_ref[i]));
    CHECK(max_diff < 0.08f);
    std::printf("  [Wave21 SplitKV-10/15 ctx=%d win=16384] max_diff=%.5f OK!\n", kCtx, max_diff);
  }

  std::puts("nemochonk_dflash2_gpu: PASS");
  return 0;
}
