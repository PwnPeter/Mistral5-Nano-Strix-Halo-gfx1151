// SPDX-License-Identifier: Apache-2.0
// Native lossless BF16 Huffman and MXFP8 TileProduct prefill schedule and stream overlap.
#pragma once
#include "../../switches.h"
#include "kernels/native_expert_sparse.h"
#include "kernels/native_route.h"
#include "kernels/native_scan_ring.h"

#include <chrono>
#include <cstdio>

namespace crucible::nemochonk {
namespace native_prefill_detail {
struct EventTimer {
  double* bucket = nullptr;
  hipEvent_t start = nullptr, stop = nullptr;
  explicit EventTimer(double* dst) : bucket(dst) {
    if (!bucket) return;
    HIP_OK(hipEventCreate(&start));
    HIP_OK(hipEventCreate(&stop));
    HIP_OK(hipEventRecord(start, nullptr));
  }
  EventTimer(const EventTimer&) = delete;
  EventTimer& operator=(const EventTimer&) = delete;
  ~EventTimer() {
    if (!bucket) return;
    HIP_OK_CLEANUP(hipEventRecord(stop, nullptr));
    HIP_OK_CLEANUP(hipEventSynchronize(stop));
    float ms = 0.f;
    HIP_OK_CLEANUP(hipEventElapsedTime(&ms, start, stop));
    *bucket += double(ms);
    HIP_OK_CLEANUP(hipEventDestroy(start));
    HIP_OK_CLEANUP(hipEventDestroy(stop));
  }
};

// A diagnostic pass owns its buckets, including when a layer pause re-enters the model.
// Existing benchmark collectors keep ownership of their timers. No HIP events or fences when disabled.
struct PassTimer {
  using Clock = std::chrono::steady_clock;
  trunk::NativePrefillState& state;
  trunk::NativePrefillProfile buckets{};
  Clock::time_point begin{};
  int rows, pos;
  bool strands;
  PassTimer(trunk::NativePrefillState& state, int rows, int pos, bool strands)
      : state(state), rows(rows), pos(pos), strands(strands) {
    static const bool enabled = [] {
      const auto* value = SwitchText("CRUCIBLE_PROFILE");
      return value && value[0] == '1' && !value[1];
    }();
    if (!enabled || state.profile) return;
    HIP_OK(hipDeviceSynchronize());
    state.profile = &buckets;
    begin = Clock::now();
  }
  ~PassTimer() {
    if (state.profile != &buckets) return;
    state.profile = nullptr;
    HIP_OK_CLEANUP(hipDeviceSynchronize());
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    const auto& p = buckets;
    std::fprintf(stderr,
                 "nemochonk: prompt pass rows=%d pos=%d wall_ms=%.1f tok_s=%.0f | wide %.1f pack_input %.1f "
                 "expand_mx8 %.1f expand_huff %.1f tile_gdp %.1f tile_dsa %.1f tile_dense %.1f tile_moe_wrap %.1f "
                 "fused_scan %.1f dsa_attend %.1f experts %.1f other %.1f rest %.1f strands=%d gdp_inputs_ms=%.3f\n",
                 rows, pos, ms, ms > 0 ? rows * 1000.0 / ms : 0.0, p.wide_ms, p.pack_input_ms, p.expand_mx8_ms,
                 p.expand_huff_ms, p.tile_gdp_ms, p.tile_dsa_ms, p.tile_dense_ms, p.tile_moe_wrap_ms, p.fused_scan_ms,
                 p.dsa_attend_ms, p.experts_ms, p.other_ms, ms - p.Total(), int(strands), p.gdp_inputs_ms);
  }
};

// The BF16 update of a GDP or DSA layer. It stays while the next layer writes its own to the front of the buffer.
inline uint16_t* MixerUpdate(float* update, int m) { return reinterpret_cast<uint16_t*>(update) + size_t(m) * kWidth; }

constexpr size_t kTilesU16 = size_t(kernels::kGdpInput) * kWidth;
constexpr size_t kGdpWoTileOffset = size_t(kernels::kGdpLogits) * kWidth;
static_assert(kGdpWoTileOffset % 256 == 0);
static_assert(kGdpWoTileOffset + size_t(kWidth) * 1536 <= kTilesU16);

// Place DSA w.out (3072 x 4096 = 24 MiB) at the tail of Tiles() (108 MiB),
// leaving 84 MiB at the front strictly disjoint from every Attend scratch path.
constexpr size_t kDsaWoTileOffset = kTilesU16 - size_t(kWidth) * 4096;
constexpr size_t kDsaFrontBytes = kDsaWoTileOffset * sizeof(uint16_t);
static_assert(kDsaWoTileOffset % 256 == 0);
static_assert(kernels::dsa_detail::dsa_stream_select_bytes(
                  kernels::dsa_detail::kStreamMaxQueriesFast, kernels::kDsaTopK,
                  kernels::dsa_detail::kStreamWindowF16) <= kDsaFrontBytes);
static_assert(kernels::dsa_detail::dsa_mwg_select_bytes(
                  kernels::dsa_detail::kMwgMaxQueries, kNemoContext, kernels::kDsaTopK) <= kDsaFrontBytes);
static_assert(kernels::dsa_panel_scratch_panels(kernels::dsa_detail::kPanelLimit, kChunk) *
                  sizeof(kernels::dsa_detail::IndexPanelF16) <= kDsaFrontBytes);

// Place MoE up (4.5 MiB), shared w1 (24 MiB), and shared w2 (24 MiB) disjointly in Tiles()
// so sidecar_ stream can expand them concurrently with PanelExperts.
constexpr size_t kMoeUpTileOffset = 0;
constexpr size_t kMoeW1TileOffset = size_t(kWidth) * kLatent;
constexpr size_t kMoeW2TileOffset = kMoeW1TileOffset + size_t(kInner) * kWidth;
static_assert(kMoeW1TileOffset % 256 == 0 && kMoeW2TileOffset % 256 == 0);
static_assert(kMoeW2TileOffset + size_t(kWidth) * kInner <= kTilesU16);
}  // namespace native_prefill_detail

// The last rows of a prompt pass whose final hidden state has a reader: the anchor of the next pass, the
// logits and the context window of a loaded drafter. Zero means all rows: MTP feedback reads each of them.
inline int Network::FinalRows(int logits, bool mtp) const {
  if (mtp) return 0;
  const int window = dflash_gpu_ && !dflash_suppress_commit_ ? dflash_geom_.MaxLayerWindow() : 1;
  return std::max({1, logits, window});
}

// The leading rows of an m-row pass that need no output of the last recurrent layer and no last dense layer.
inline int Network::UnreadFinalRows(int m) const {
  if (!prefill_ || !final_rows_ || exact_ || pass_ || verifying_ || fork_.Branched()) return 0;
  if (!UseNativeMx8(m) || !UseNativeBf16(m)) return 0;
  return final_rows::Skipped(m, final_rows_, native_prefill_.mx8_tile_min);
}

inline void Network::Prefill(std::span<const int> ids, int pos, int logits, bool mtp) {
  // DFlash taps observe the same short prompt as a snapshot made before the drafter was loaded.
  // A different projection order here changes the recurrent state even for identical verification tokens.
  static_assert(kLookupRows <= gpu::kFusedRows && dflash::kBlockRows <= gpu::kFusedRows);
  const bool strands = native_ && !exact_ && reuse_reply_ && !prefill_ && !native_prefill_.decode &&
                       !pass_ && !verifying_ && !fork_.Branched() && !RouteDumpActive() &&
                       override_rows_.empty() && ActiveRoutes().size() <= 1 && !Pause().run &&
                       !ids.empty() && ids.size() <= final_rows::kShortPrompt;
  native_prefill_detail::PassTimer timer(native_prefill_, int(ids.size()), pos, strands);
  struct PrefillScope {
    bool& flag;
    bool prev;
    bool& cap_flag;
    bool prev_cap;
    int& tap_off;
    int prev_off;
    int& final_rows;
    int prev_final;
    PrefillScope(bool& f, bool& cf, int& to, bool enable_cap, int& final_ref, int final_value)
        : flag(f), prev(f), cap_flag(cf), prev_cap(cf), tap_off(to), prev_off(to),
          final_rows(final_ref), prev_final(final_ref) {
      flag = true;
      final_rows = final_value;
      if (enable_cap) {
        cap_flag = true;
        tap_off = 0;
      }
    }
    ~PrefillScope() {
      flag = prev;
      cap_flag = prev_cap;
      tap_off = prev_off;
      final_rows = prev_final;
    }
  } scope(prefill_, dflash_capture_taps_, dflash_tap_row_offset_, dflash_gpu_ && !dflash_suppress_commit_,
          final_rows_, FinalRows(logits, mtp));
  if (strands) {
    prefill_ = false;  // Fused target grids, with the capture scope still active.
    const int m = int(ids.size());
    const int limit = dflash_gpu_ ? dflash::kBlockRows : kLookupRows;
    Require(pos >= 0 && pos <= cap_ - m && logits >= 0 && logits <= std::min(m, limit),
            "invalid short prompt span");
    final_rows::StrandPrompt(m, logits, gpu::kFusedRows, [&](int first, int count, int read) {
      dflash_tap_row_offset_ = first;
      Model::Prefill(ids.subspan(first, count), pos + first, read, mtp);
    });
  } else Model::Prefill(ids,pos,logits,mtp);
  if (dflash_gpu_ && !dflash_suppress_commit_ && !ids.empty()) {
    dflash_gpu_->CommitCapturedLinear(selected_slot_, 0, int(ids.size()), pos);
  }
}

inline bool Network::NativeScopeActive() const noexcept {
  if (exact_ || native_prefill_.mode == trunk::NativePrefill::kOff) return false;
  if (pass_ || verifying_ || dflash_wide_verify_ || fork_.Branched()) return false;
  return prefill_ || native_prefill_.decode || native_;
}

inline bool Network::UseNativeMx8(int m) const noexcept {
  (void)m;
  return NativeScopeActive() && trunk::NativePrefillNeedsMx8(native_prefill_.mode);
}

inline bool Network::UseNativeBf16(int m) const noexcept {
  (void)m;
  return NativeScopeActive() && trunk::NativePrefillNeedsBf16(native_prefill_.mode);
}

inline void Network::RunNativeGdpScan(const RecurrentWeights& w, kernels::GdpRows io, int m, int layer, bool compact) {
  native_prefill_detail::EventTimer tm(native_prefill_.profile ? &native_prefill_.profile->fused_scan_ms : nullptr);
  const auto state = gpu::State(slot_->live.Data(), layer, false);
  if (!io.key && (compact || m % 128 == 0)) {
    auto* panel = reinterpret_cast<uint16_t*>(a_->gpu.prepared);
    if (compact) {
      // The panel path does not use the heads buffer, so the units of a head share their keys there.
      static_assert(sizeof(Workspace::heads) >= kernels::native_scan::ScanRing::kFloats * sizeof(float));
      static_assert(offsetof(Workspace, heads) % 128 == 0);
      HIP_OK(kernels::native_scan::LaunchScanRing<true>(nullptr, m, w.params, io, panel, state, a_->heads));
    } else {
      HIP_OK(kernels::native_scan::LaunchScanPanel<false>(nullptr, m, w.params, io, panel, state));
    }
    return;
  }
  if (compact) HIP_OK(kernels::LaunchGdpParallel<true>(nullptr, m, w.params, io, state));
  else if (m >= kernels::gdp_detail::kScanTile) HIP_OK(kernels::LaunchGdpParallel<false>(nullptr, m, w.params, io, state));
  else HIP_OK(kernels::LaunchGdpPrefill(nullptr, m, w.params, io, state));
}

inline kernels::native_wide::WideOutLayout Network::NativeWide(
    float* y, WideWeights r, WideWeights shortcut, int m, size_t i, bool allow_panel,
    kernels::native_wide::BufFormat update_fmt, int pos, kernels::native_wide::HeldUpdate* held) {
  namespace nw = kernels::native_wide;
  native_prefill_detail::EventTimer tm(native_prefill_.profile ? &native_prefill_.profile->wide_ms : nullptr);
  static_assert(sizeof(Workspace::x) >= 2 * size_t(kChunk) * kWidth * sizeof(uint16_t));
  static_assert(sizeof(Workspace::shortcut) >= size_t(kChunk) * kWidth * sizeof(uint16_t));
  static_assert(sizeof(gpu::Scratch::prepared) >= size_t(kChunk) * kWidth * sizeof(uint16_t));
  kernels::WideWrite write{};
  if (i) {
    const auto& previous = plan_.layers[i - 1];
    write = {a_->update, kPattern[i - 1] == 'E' ? a_->routed : nullptr, previous.write, previous.retention,
             LayerAblate(i - 1)};
  }
  kernels::WideRead second{};
  if (shortcut.read) second = {shortcut.read, shortcut.norm, a_->shortcut};
  if (FuseDecode(m) && i && i < kPattern.size() && kPattern[i] != 'M') {
    float* mx = kPattern[i] == '*' ? a_->gpu.prepared : y;
    float* mid = kPattern[i] == 'E' ? a_->expert_mid : nullptr;
    const int mid_slots = kPattern[i] == 'E' && DynamicRouted(m) ? MakeFusedPlan(m).Slots() : 0;
    if (native_) {
      if (mid && !mid_slots && expert_queue_.Enabled()) mid = expert_queue_.Mid(m, a_->v);
      // The attention layer also needs the row before the MX rounding, for its index projections.
      auto* packed = reinterpret_cast<uint16_t*>(mx);
      gpu::NativeWideDecode(a_->streams, {r.read, r.norm, y}, second, write, wide_[i - 1], packed,
                            kPattern[i] == '*' ? packed + size_t(m) * kWidth : nullptr, mid, m, mid_slots);
      return {};
    }
    gpu::WideDecode(a_->streams, {r.read, r.norm, y}, second, write, wide_[i - 1], mx, mid, m, mid_slots);
    return {};
  }
  if (!exact_ && i) {
    const bool bf16_ok = (update_fmt == nw::BufFormat::kBf16) && !pass_ && m > gpu::kMaxVerify &&
                         write.ablate.rank == 0;
    const bool gdp_panel = allow_panel && m > 8 && (bf16_ok || m % 128 == 0) && i < kPattern.size() && kPattern[i] == 'M' &&
                           (!plan_.layers[i].recurrent.sidecar.q || TrunkPanels(m) || UseNativeBf16(m));
    const bool prep_panel = bf16_ok && allow_panel && i < kPattern.size() &&
                            (kPattern[i] == 'E' || kPattern[i] == '-') && !shortcut.read &&
                            UseNativeMx8(m) && m >= native_prefill_.mx8_tile_min;
    const bool dsa_panel = bf16_ok && allow_panel && i < kPattern.size() &&
                           kPattern[i] == '*' && shortcut.read != nullptr &&
                           UseNativeMx8(m) && UseNativeBf16(m) && m >= native_prefill_.mx8_tile_min &&
                           plan_.layers[i].attention.ik.lossless.words != nullptr &&
                           plan_.layers[i].attention.iw.lossless.words != nullptr;
    const nw::HeldUpdate before = held ? std::exchange(*held, {}) : nw::HeldUpdate{};
    const bool mixer = kPattern[i - 1] == 'M' || kPattern[i - 1] == '*';
    const uint16_t* u_bf16 = mixer ? native_prefill_detail::MixerUpdate(a_->update, m)
                                   : reinterpret_cast<const uint16_t*>(write.update);
    const auto* e_bf16 = reinterpret_cast<const uint16_t*>(write.extra);
    Require(!before.update || bf16_ok, "an FP32 update replaced the held wide update");
    if (before.update && !gdp_panel) HIP_OK(nw::ApplyHeld(nullptr, m, a_->packed_streams, before));
    if (dsa_panel) {
      const auto& aw = plan_.layers[i].attention;
      const bool do_q_norm = (pos + m > dsa_detail::topk);
      auto* x_prep = reinterpret_cast<uint16_t*>(y);
      auto* x_raw = x_prep + size_t(kernels::g64::PanelRows(m)) * kWidth;
      auto* sc_raw = reinterpret_cast<uint16_t*>(a_->shortcut);
      auto* qn_prep = do_q_norm ? reinterpret_cast<uint16_t*>(a_->gpu.prepared) : nullptr;
      nw::DsaPanelOutputs out{x_prep, x_raw, sc_raw, qn_prep,
                              do_q_norm ? aw.q_norm : nullptr, do_q_norm ? aw.q_bias : nullptr};
      HIP_OK((nw::ApplyWideDsaPanels<true, 2>(
          nullptr, m, a_->packed_streams, {r.read, r.norm, nullptr}, second,
          u_bf16, e_bf16, wide_[i - 1], out, do_q_norm)));
      return {nw::BufFormat::kPanelPrepared, nw::BufFormat::kPanelRaw, true, do_q_norm};
    }
    if (prep_panel) {
      // The next GDP pass reads and writes the streams again. It can apply this update with its own, so that this pass
      // does not write them. The update must stay in place until then: layer i writes to the other half if its update
      // is BF16, and over both halves if it is FP32.
      const bool hold = held && mixer && !e_bf16 && i + 1 < kPattern.size() && kPattern[i + 1] == 'M' &&
                        UseNativeBf16(m) && LayerAblate(i).rank == 0;
      if (hold) {
        HIP_OK(nw::ApplyWideHoldPanel(nullptr, m, a_->packed_streams, {r.read, r.norm, y}, u_bf16, wide_[i - 1]));
        *held = {u_bf16, wide_[i - 1]};
      } else {
        HIP_OK((nw::ApplyWideSinglePanel<true, true, 2, 2>(
            nullptr, m, a_->packed_streams, {r.read, r.norm, y}, u_bf16, e_bf16, wide_[i - 1])));
      }
      return {nw::BufFormat::kPanelPrepared, nw::BufFormat::kFp32};
    }
    if (bf16_ok) {
      if (gdp_panel) {
        if (before.update) {
          HIP_OK(nw::ApplyWideTwoUpdates(nullptr, m, a_->packed_streams, {r.read, r.norm, y}, second, u_bf16, e_bf16,
                                         wide_[i - 1], before));
        } else {
          HIP_OK((nw::ApplyWideBf16<true, 2>(nullptr, m, a_->packed_streams, {r.read, r.norm, y}, second, u_bf16,
                                             e_bf16, wide_[i - 1])));
        }
        return {nw::BufFormat::kPanelRaw, shortcut.read ? nw::BufFormat::kPanelRaw : nw::BufFormat::kFp32};
      }
      HIP_OK(nw::ApplyWideBf16<false>(nullptr, m, a_->packed_streams, {r.read, r.norm, y}, second,
                                      u_bf16, e_bf16, wide_[i - 1]));
      return {};
    }
    if (gdp_panel) {
      HIP_OK(kernels::ApplyWide<true>(nullptr, m, a_->packed_streams, {r.read, r.norm, y}, second, write,
                                      wide_[i - 1]));
      return {nw::BufFormat::kPanelRaw, shortcut.read ? nw::BufFormat::kPanelRaw : nw::BufFormat::kFp32};
    }
    if (!pass_ && m > gpu::kMaxVerify)
      HIP_OK(kernels::ApplyWide(nullptr, m, a_->packed_streams, {r.read, r.norm, y}, second, write, wide_[i - 1]));
    else
      HIP_OK(kernels::ApplyWide(nullptr, m, a_->streams, {r.read, r.norm, y}, second, write, wide_[i - 1]));
    return {};
  }
  if (write.ablate.rank > 0) {
    HIP_OK(kernels::LaunchNemoAblateInplace(nullptr, m, a_->update,
                                            kPattern[i - 1] == 'E' ? a_->routed : nullptr, write.ablate));
    write.extra = nullptr;
    write.ablate = {};
  }
  if (!exact_ && !pass_ && m > gpu::kMaxVerify)
    HIP_OK(kernels::LaunchWideResidual(nullptr, m, a_->packed_streams, {r.read, r.norm, y}, second, write, true));
  else
    HIP_OK(kernels::LaunchWideResidual(nullptr, m, a_->streams, {r.read, r.norm, y}, second, write, true));
  return {};
}

// A layer pause may borrow the entire arena. Never carry a view across it.
// The explicit overlap and timed schedules retain their original streams.
inline const uint16_t* Network::PrefillFfn(size_t i, int m, bool shortcut_panel, bool prep_panel,
                                             kernels::native_wide::BufFormat* fmt_out) {
  using namespace native_prefill_detail;
  static_assert(kMoeW2TileOffset + size_t(kWidth)*kInner <= kFfnWords);
  static_assert(!kPrefetchGdp || kFfnWords + kTilesU16 <= kTileWords);
  auto ffn = [&] {
    const auto& l = plan_.layers[i];
    if (kPattern[i]=='-') Dense(l.dense,m,prep_panel,fmt_out);
    else Mixture(l.experts,m,false,shortcut_panel,prep_panel,fmt_out);
  };
  const bool overlap = kPrefetchGdp && i+1 < kPattern.size() && kPattern[i+1]=='M' && native_ && prefill_ &&
         !native_prefill_.profile && !native_prefill_.overlap_mask && m >= 128 &&
         m >= native_prefill_.mx8_tile_min && UseNativeBf16(m) && UseNativeMx8(m) &&
         !plan_.layers[i+1].recurrent.q.words && !(Pause().run && NemoInterleaveAfterLayer(int(i),Pause().every));
  if (wave16::prefill_overlap && kPattern[i]=='E' && !native_prefill_.profile &&
      UseNativeBf16(m) && UseNativeMx8(m)) {
    auto* stack = overlap ? Tiles() + kFfnWords : nullptr;
    NativeMixture(plan_.layers[i].experts, m, shortcut_panel, prep_panel, fmt_out,
                  overlap ? &plan_.layers[i+1].recurrent : nullptr, stack);
    return stack;
  }
  if (!overlap) {
    ffn();
    return nullptr;
  }
  auto* stack = Tiles()+kFfnWords;
  sidecar_.Run([&](hipStream_t s) { RestoreStack(plan_.layers[i+1].recurrent,stack,s); },ffn);
  return stack;
}

inline void Network::RestoreStack(const RecurrentWeights& w, uint16_t* dst, hipStream_t stream) {
  namespace np = kernels::native_prefill;
  const kernels::native_decode::GdpStack src{w.q.strands,w.k.strands,w.v.strands,w.gate.strands};
  Require(src.q.n==np::kGdpQRows && src.k.n==np::kGdpKRows && src.v.n==np::kGdpVRows &&
          src.gate.n==np::kGdpGateRows,"invalid GDP strand stack");
  HIP_OK(kernels::native_decode::RestoreGdpPanels(src,dst,stream));
}

inline void Network::NativeRecurrent(const RecurrentWeights& w, int m, int layer, bool input_panel,
                                     kernels::native_wide::BufFormat* out_fmt, int skipped, const uint16_t* restored) {
  namespace np = kernels::native_prefill;
  namespace nw = kernels::native_wide;
  if (out_fmt) *out_fmt = nw::BufFormat::kFp32;
  auto* prof = native_prefill_.profile;
  const auto present=[](const Lossless& v) { return v.words || v.strands.words; };
  Require(present(w.q) && present(w.k) && present(w.v) && present(w.gate) && w.decay.words && w.beta.words &&
          w.out.lossless.words, "native GDP BF16 weights not loaded");
  if (m <= 8) {
    gpu::ProjectLossless(&a_->gpu, w.q, a_->x, a_->q, m, kWidth);
    gpu::ProjectLossless(&a_->gpu, w.k, a_->x, a_->k, m, 9216);
    gpu::ProjectLossless(&a_->gpu, w.v, a_->x, a_->v, m, 4608);
    gpu::ProjectLossless(&a_->gpu, w.gate, a_->x, a_->gate, m, 1536);
    gpu::ProjectLossless(&a_->gpu, w.decay, a_->x, a_->decay, m, 24);
    gpu::ProjectLossless(&a_->gpu, w.beta, a_->x, a_->beta, m, 72);
    const kernels::GdpRows io{a_->q, a_->decay, a_->heads, kWidth, 24, 1536, true, a_->k, a_->v, a_->gate, a_->beta};
    RunNativeGdpScan(w, io, m, layer, false);
    gpu::ProjectLossless(&a_->gpu, w.out.lossless, a_->heads, a_->update, m, kWidth, 1536);
    Ops::Round(a_->update, m * kWidth);
    return;
  }

  const bool compact = native_prefill_.mode != trunk::NativePrefill::kAllFp32Gdp;
  Require(compact || size_t(m)*kernels::kGdpInput<=std::size(a_->expert_mid),"FP32 GDP capacity exceeded");
  auto* packed = reinterpret_cast<uint16_t*>(input_panel ? a_->x : a_->gpu.prepared);
  if (!input_panel) {
    native_prefill_detail::EventTimer tm(prof ? &prof->pack_input_ms : nullptr);
    HIP_OK(kernels::g64::PackInput<kWidth>(a_->x, packed, m));
  }

  if (!restored) {
    native_prefill_detail::EventTimer tm(prof ? &prof->gdp_inputs_ms : nullptr);
    if (!w.q.words) {
      RestoreStack(w,Tiles(),nullptr);
    } else {
      HIP_OK(np::ExpandHuffman<3072>(w.q, Tiles()));
      HIP_OK(np::ExpandHuffman<3072>(w.k, Tiles() + np::kGdpQRows * 3072));
      HIP_OK(np::ExpandHuffman<3072>(w.v, Tiles() + np::kGdpVRowOffset * 3072));
      HIP_OK(np::ExpandHuffman<3072>(w.gate, Tiles() + np::kGdpGateRowOffset * 3072));
    }
  }
  {
    native_prefill_detail::EventTimer tm(prof ? &prof->tile_gdp_ms : nullptr);
    const auto* panels = restored ? restored : Tiles();
    if (compact)
      HIP_OK((kernels::native_tile::Launch<kernels::native_tile::Out::kBf16>(
          packed, panels, reinterpret_cast<uint16_t*>(a_->expert_mid), 18432, 3072, m)));
    else
      HIP_OK((kernels::native_tile::Launch<kernels::native_tile::Out::kRounded>(
          packed, panels, a_->expert_mid, 18432, 3072, m)));
  }

  const kernels::GdpRows io{a_->expert_mid, a_->routing, a_->heads, kernels::kGdpInput,
                            kernels::kGdpLogits, kernels::kGdpOutput, true};
  const bool overlap_wo = ((wave16::prefill_overlap && prefill_ && m >= 128) ||
                           ((native_prefill_.overlap_mask & 1u) != 0)) && !prof;
  uint16_t* wo_tile = Tiles() + native_prefill_detail::kGdpWoTileOffset;
  if (overlap_wo) {
    sidecar_.Run(
        [&](hipStream_t s) { HIP_OK(np::ExpandHuffman<1536>(w.out.lossless, wo_tile, s)); },
        [&] {
          HIP_OK(np::ProjectHuffmanLogits(w.decay, w.beta, packed, a_->routing, m, Tiles()));
          RunNativeGdpScan(w, io, m, layer, compact);
        });
  } else {
    if (prof) {
      {
        native_prefill_detail::EventTimer tm(&prof->expand_huff_ms);
        HIP_OK(kernels::huffman::ExpandRows(w.decay, 0, 24, Tiles(), nullptr));
        HIP_OK(kernels::huffman::ExpandRows(w.beta, 0, 72, Tiles() + size_t(24) * 3072, nullptr));
      }
      {
        native_prefill_detail::EventTimer tm(&prof->tile_gdp_ms);
        const dim3 grid(3, (m + 63) / 64);
        if (m % 64 == 0) np::LogitPanelBf16<true><<<grid, 64>>>(Tiles(), packed, a_->routing, m);
        else np::LogitPanelBf16<false><<<grid, 64>>>(Tiles(), packed, a_->routing, m);
        HIP_OK(hipGetLastError());
      }
    } else {
      HIP_OK(np::ProjectHuffmanLogits(w.decay, w.beta, packed, a_->routing, m, Tiles()));
    }
    RunNativeGdpScan(w, io, m, layer, compact);
    {
      native_prefill_detail::EventTimer tm(prof ? &prof->expand_huff_ms : nullptr);
      HIP_OK(np::ExpandHuffman<1536>(w.out.lossless, wo_tile));
    }
  }

  // The state covers all rows. The first `skipped` rows (whole panels) need no output.
  auto* out_packed = reinterpret_cast<uint16_t*>(a_->gpu.prepared);
  const bool packed_heads = compact || m % 128 == 0;
  m -= skipped;
  if (packed_heads) {
    out_packed += size_t(skipped) * 1536;
  } else {
    native_prefill_detail::EventTimer tm(prof ? &prof->pack_input_ms : nullptr);
    HIP_OK(kernels::g64::PackInput<1536>(a_->heads + size_t(skipped) * 1536, out_packed, m));
  }
  {
    native_prefill_detail::EventTimer tm(prof ? &prof->tile_gdp_ms : nullptr);
    if (out_fmt) {
      HIP_OK((nw::ProjectHuffmanTilesBf16<1536>(
          w.out.lossless, out_packed, native_prefill_detail::MixerUpdate(a_->update, m), m, kWidth, wo_tile, true)));
      *out_fmt = nw::BufFormat::kBf16;
    } else {
      HIP_OK((np::ProjectHuffmanTiles<1536, true>(w.out.lossless, out_packed, a_->update, m, kWidth, wo_tile, true)));
    }
  }
}

inline void Network::NativeAttention(const AttentionWeights& w, int m, int pos, int layer,
                                     kernels::native_wide::WideOutLayout wide_out,
                                     kernels::native_wide::BufFormat* out_fmt) {
  namespace np = kernels::native_prefill;
  namespace nw = kernels::native_wide;
  if (out_fmt) *out_fmt = nw::BufFormat::kFp32;
  auto* prof = native_prefill_.profile;
  const bool use_mx8 = UseNativeMx8(m);
  const bool use_bf16 = UseNativeBf16(m);
  auto* packed = reinterpret_cast<uint16_t*>(a_->gpu.prepared);
  const uint16_t* dsa_x_prep = wide_out.dsa_fused ? reinterpret_cast<const uint16_t*>(a_->x) : nullptr;
  const uint16_t* dsa_x_raw = wide_out.dsa_fused ? (dsa_x_prep + size_t(kernels::g64::PanelRows(m)) * kWidth) : nullptr;
  const uint16_t* dsa_qn_prep = (wide_out.dsa_fused && wide_out.dsa_q_norm) ? packed : nullptr;

  if (use_mx8) {
    Require(w.q.mx.values && w.k.mx.values && w.v.mx.values && w.iq.mx.values && w.out.mx.values,
            "native DSA MXFP8 weights not loaded");
    if (m >= native_prefill_.mx8_tile_min) {
      if (prof) {
        constexpr size_t query = size_t(4096) * kWidth, narrow = size_t(256) * kWidth;
        const uint16_t* qkv_in = dsa_x_prep ? dsa_x_prep : packed;
        if (!dsa_x_prep) {
          native_prefill_detail::EventTimer tm(&prof->pack_input_ms);
          HIP_OK((kernels::g64::PackInput<kWidth, true>(a_->x, packed, m)));
        }
        {
          native_prefill_detail::EventTimer tm(&prof->expand_mx8_ms);
          HIP_OK(np::ExpandMx8(w.q.mx, Tiles()));
          HIP_OK(np::ExpandMx8(w.k.mx, Tiles() + query));
          HIP_OK(np::ExpandMx8(w.v.mx, Tiles() + query + narrow));
        }
        {
          native_prefill_detail::EventTimer tm(&prof->tile_dsa_ms);
          HIP_OK(kernels::native_tile::MultiplyAttention(qkv_in, Tiles(), a_->q, a_->k, a_->v, m));
        }
      } else if (dsa_x_prep) {
        HIP_OK(nw::ProjectMx8AttentionPrepared(w.q.mx, w.k.mx, w.v.mx, dsa_x_prep, a_->q, a_->k, a_->v, m, Tiles()));
      } else {
        HIP_OK(np::ProjectMx8Attention(w.q.mx, w.k.mx, w.v.mx, a_->x, a_->q, a_->k, a_->v, m, packed, Tiles()));
      }
    } else if (m > 8 && kernels::brief::DenseFits(m, kWidth)) {
      const auto* prepared = Prepare(a_->x, m * kWidth);
      HIP_OK(np::ProjectMx8Short(w.q.mx, prepared, a_->q, m));
      HIP_OK(np::ProjectMx8Short(w.k.mx, prepared, a_->k, m));
      HIP_OK(np::ProjectMx8Short(w.v.mx, prepared, a_->v, m));
    } else {
      const auto* prepared = Prepare(a_->x, m * kWidth);
      HIP_OK(kernels::Mx8Project<true>(w.q.mx, prepared, a_->q, m, 4096, true, nullptr));
      HIP_OK(kernels::Mx8Project<true>(w.k.mx, prepared, a_->k, m, 256, true, nullptr));
      HIP_OK(kernels::Mx8Project<true>(w.v.mx, prepared, a_->v, m, 256, true, nullptr));
    }
  } else {
    const auto* prepared = Prepare(a_->x, m * kWidth);
    if (!w.q.sidecar && UsePanels(m) && w.q.q8.bits == 6 && w.k.q8.bits == 6 && w.v.q8.bits == 6) {
      constexpr size_t query = size_t(4096) * kWidth, narrow = size_t(256) * kWidth;
      auto* tile = Tiles();
      auto* p = tile + query + 2 * narrow;
      HIP_OK(kernels::g64::PackInput<kWidth>(prepared, p, m));
      HIP_OK(kernels::g64::Expand(w.q.q8, tile));
      HIP_OK(kernels::g64::Expand(w.k.q8, tile + query));
      HIP_OK(kernels::g64::Expand(w.v.q8, tile + query + narrow));
      HIP_OK(kernels::g64::MultiplyAttention(p, tile, a_->q, a_->k, a_->v, m));
    } else if (w.q.sidecar && TrunkPanels(m)) {
      auto* p = Tiles() + size_t(4608) * kWidth;
      HIP_OK(kernels::g64::ProjectTrunk(*w.q.sidecar, prepared, a_->q, m, p, Tiles(), 4096, a_->k, a_->v));
    } else if (w.q.sidecar) {
      sidecar_.Run([&](hipStream_t s) {
        trunk::Project(*w.q.sidecar, prepared, a_->q, m, 4096, a_->k, a_->v, DecodeProjection(m), s);
      });
    } else {
      Mx(a_->q, prepared, w.q, m);
      Mx(a_->k, prepared, w.k, m);
      Mx(a_->v, prepared, w.v, m);
    }
  }

  if (use_bf16 && w.ik.lossless.words) {
    if (m > 8) {
      const uint16_t* ik_in = dsa_x_raw ? dsa_x_raw : packed;
      if (!dsa_x_raw) {
        native_prefill_detail::EventTimer tm(prof ? &prof->pack_input_ms : nullptr);
        HIP_OK(kernels::g64::PackInput<kWidth>(a_->x, packed, m));
      }
      {
        native_prefill_detail::EventTimer tm(prof ? &prof->expand_huff_ms : nullptr);
        HIP_OK(np::ExpandHuffman<3072>(w.ik.lossless, Tiles()));
      }
      {
        native_prefill_detail::EventTimer tm(prof ? &prof->tile_dsa_ms : nullptr);
        if (wave16::prefill_no_128_fallback && m >= 8192)
          HIP_OK((kernels::native_tile::Launch<kernels::native_tile::Out::kRounded>(ik_in, Tiles(), a_->ik, 128, 3072, m)));
        else
          HIP_OK((np::ProjectHuffmanTiles<3072, true>(w.ik.lossless, ik_in, a_->ik, m, 128, Tiles(), true)));
      }
    } else {
      gpu::ProjectLossless(&a_->gpu, w.ik.lossless, a_->x, a_->ik, m, 128, kWidth);
      Ops::Round(a_->ik, m * 128);
    }
  } else {
    Bf(a_->ik, a_->x, w.ik, m, 128);
  }
  {
    native_prefill_detail::EventTimer tm(prof ? &prof->other_ms : nullptr);
    Norm(a_->ik, a_->ik, w.k_norm, m, 128, w.k_bias);
  }

  const int context = pos + m;
  if (context > dsa_detail::topk) {
    if (!dsa_qn_prep) {
      native_prefill_detail::EventTimer tm(prof ? &prof->other_ms : nullptr);
      Norm(a_->temp, a_->x, w.q_norm, m, kWidth, w.q_bias);
    }
    if (use_mx8) {
      if (m >= native_prefill_.mx8_tile_min) {
        const uint16_t* iq_in = dsa_qn_prep ? dsa_qn_prep : packed;
        if (!dsa_qn_prep) {
          native_prefill_detail::EventTimer tm(prof ? &prof->pack_input_ms : nullptr);
          HIP_OK((kernels::g64::PackInput<kWidth, true>(a_->temp, packed, m)));
        }
        {
          native_prefill_detail::EventTimer tm(prof ? &prof->expand_mx8_ms : nullptr);
          HIP_OK(np::ExpandMx8(w.iq.mx, Tiles()));
        }
        {
          native_prefill_detail::EventTimer tm(prof ? &prof->tile_dsa_ms : nullptr);
          if (wave16::prefill_no_128_fallback && m >= 2048)
            HIP_OK((kernels::native_tile::Launch<kernels::native_tile::Out::kRounded>(iq_in, Tiles(), a_->iq, 512, 3072, m)));
          else
            HIP_OK(np::ProjectMx8Tiles(w.iq.mx, iq_in, a_->iq, m, Tiles(), true));
        }
      } else if (m > 8 && kernels::brief::DenseFits(m, kWidth)) {
        HIP_OK(np::ProjectMx8Short(w.iq.mx, Prepare(a_->temp, m * kWidth), a_->iq, m));
      } else {
        HIP_OK(kernels::Mx8Project<true>(w.iq.mx, Prepare(a_->temp, m * kWidth), a_->iq, m, 512, true, nullptr));
      }
    } else {
      Mx(a_->iq, Prepare(a_->temp, m * kWidth), w.iq, m);
    }
    if (use_bf16 && w.iw.lossless.words) {
      if (m > 8) {
        native_prefill_detail::EventTimer tm(prof ? &prof->tile_dsa_ms : nullptr);
        if (dsa_x_raw) {
          HIP_OK(nw::ProjectHuffmanNarrowPanel(w.iw.lossless, dsa_x_raw, a_->iw, m, 4, Tiles()));
        } else {
          HIP_OK(np::ProjectHuffmanNarrow(w.iw.lossless, a_->x, a_->iw, m, 4, Tiles()));
        }
      } else {
        gpu::ProjectLossless(&a_->gpu, w.iw.lossless, a_->x, a_->iw, m, 4, kWidth);
        Ops::Round(a_->iw, m * 4);
      }
    } else {
      Bf(a_->iw, a_->x, w.iw, m, 4);
    }
  }

  const bool native_attend = !exact_ && prefill_ && layer != kDsa && !fork_.Branched();
  const bool dsa_panel = native_attend && use_mx8 && m >= native_prefill_.mx8_tile_min;
  const bool overlap_native_wo = dsa_panel && !prof &&
                                 ((wave16::prefill_overlap && m >= 128) || ((native_prefill_.overlap_mask & 2u) != 0));
  const bool overlap_wo = !overlap_native_wo && use_mx8 && m >= native_prefill_.mx8_tile_min &&
                          ((native_prefill_.overlap_mask & 2u) != 0) && !prof;
  uint16_t* wo_tile = Tiles() + native_prefill_detail::kDsaWoTileOffset;
  if (overlap_native_wo) {
    sidecar_.Run(
        [&](hipStream_t s) { HIP_OK(np::ExpandMx8(w.out.mx, wo_tile, s)); },
        [&] {
          slot_->kv[layer].AttendNative(&a_->gpu.attention, a_->q, a_->k, a_->v, a_->iq, a_->ik, a_->iw,
                                        a_->heads, reinterpret_cast<uint16_t*>(a_->heads),
                                        pos, m, Tiles(), 512, native_prefill_detail::kDsaFrontBytes);
        });
    auto* heads_packed = reinterpret_cast<uint16_t*>(a_->heads);
    if (out_fmt) {
      HIP_OK((kernels::native_tile::Launch<kernels::native_tile::Out::kBf16>(
          heads_packed, wo_tile, native_prefill_detail::MixerUpdate(a_->update, m), w.out.mx.n, w.out.mx.k, m)));
      *out_fmt = nw::BufFormat::kBf16;
    } else {
      HIP_OK((kernels::native_tile::Launch<kernels::native_tile::Out::kRounded>(
          heads_packed, wo_tile, a_->update, w.out.mx.n, w.out.mx.k, m)));
    }
    return;
  }
  if (overlap_wo) {
    sidecar_.Run(
        [&](hipStream_t s) { HIP_OK(np::ExpandMx8(w.out.mx, wo_tile, s)); },
        [&] {
          slot_->kv[layer].Attend(&a_->gpu.attention, a_->q, a_->k, a_->v, a_->iq, a_->ik, a_->iw, a_->heads,
                                  pos, m, layer == kDsa, exact_, prefill_, Tiles(),
                                  layer == kDsa ? draft_fork_ : fork_);
        });
    HIP_OK((kernels::g64::PackInput<4096, true>(a_->heads, packed, m)));
    if (out_fmt) {
      HIP_OK(nw::ProjectMx8TilesBf16(w.out.mx, packed, native_prefill_detail::MixerUpdate(a_->update, m), m,
                                     wo_tile, true));
      *out_fmt = nw::BufFormat::kBf16;
    } else {
      HIP_OK(np::ProjectMx8Tiles(w.out.mx, packed, a_->update, m, wo_tile, true));
    }
    return;
  }
  {
    native_prefill_detail::EventTimer tm(prof ? &prof->dsa_attend_ms : nullptr);
    if (native_attend) {
      slot_->kv[layer].AttendNative(&a_->gpu.attention, a_->q, a_->k, a_->v, a_->iq, a_->ik, a_->iw,
                                    a_->heads, dsa_panel ? reinterpret_cast<uint16_t*>(a_->heads) : nullptr,
                                    pos, m, Tiles(), 512);
    } else {
      slot_->kv[layer].Attend(&a_->gpu.attention, a_->q, a_->k, a_->v, a_->iq, a_->ik, a_->iw, a_->heads,
                              pos, m, layer == kDsa, exact_, prefill_, Tiles(),
                              layer == kDsa ? draft_fork_ : fork_);
    }
  }
  if (use_mx8) {
    if (m >= native_prefill_.mx8_tile_min) {
      auto* heads_packed = dsa_panel ? reinterpret_cast<uint16_t*>(a_->heads) : packed;
      if (!dsa_panel) {
        native_prefill_detail::EventTimer tm(prof ? &prof->pack_input_ms : nullptr);
        HIP_OK((kernels::g64::PackInput<4096, true>(a_->heads, packed, m)));
      }
      {
        native_prefill_detail::EventTimer tm(prof ? &prof->expand_mx8_ms : nullptr);
        HIP_OK(np::ExpandMx8(w.out.mx, Tiles()));
      }
      {
        native_prefill_detail::EventTimer tm(prof ? &prof->tile_dsa_ms : nullptr);
        if (out_fmt) {
          HIP_OK((kernels::native_tile::Launch<kernels::native_tile::Out::kBf16>(
              heads_packed, Tiles(), native_prefill_detail::MixerUpdate(a_->update, m), w.out.mx.n, w.out.mx.k, m)));
          *out_fmt = nw::BufFormat::kBf16;
        } else {
          HIP_OK((kernels::native_tile::Launch<kernels::native_tile::Out::kRounded>(
              heads_packed, Tiles(), a_->update, w.out.mx.n, w.out.mx.k, m)));
        }
      }
    } else if (m > 8 && kernels::brief::DenseFits(m, 4096)) {
      HIP_OK(np::ProjectMx8Short(w.out.mx, Prepare(a_->heads, m * 4096), a_->update, m));
    } else {
      HIP_OK(kernels::Mx8Project<true>(w.out.mx, Prepare(a_->heads, m * 4096), a_->update, m, kWidth, true, nullptr));
    }
    return;
  }
  if (w.out.sidecar && TrunkPanels(m)) {
    HIP_OK(kernels::g64::ProjectTrunk<true>(*w.out.sidecar, a_->heads, a_->update, m, packed, Tiles(), kWidth));
    return;
  }
  Mx(a_->update, Prepare(a_->heads, m * 4096), w.out, m);
}

inline void Network::NativeDense(const DenseWeights& w, int m, bool w1_pre, uint16_t* tw1,
                                 bool w2_pre, uint16_t* tw2, bool input_panel,
                                 kernels::native_wide::BufFormat* out_fmt) {
  namespace np = kernels::native_prefill;
  namespace nw = kernels::native_wide;
  if (out_fmt) *out_fmt = nw::BufFormat::kFp32;
  auto* prof = native_prefill_.profile;
  Require(w.w1.mx.values && w.w2.mx.values, "native dense/shared MXFP8 weights not loaded");
  if (m >= native_prefill_.mx8_tile_min) {
    auto* packed = reinterpret_cast<uint16_t*>(a_->gpu.prepared);
    const uint16_t* x_panel = input_panel ? reinterpret_cast<const uint16_t*>(a_->x) : packed;
    auto* mid = reinterpret_cast<uint16_t*>(a_->mid);
    uint16_t* tile1 = tw1 ? tw1 : Tiles();
    uint16_t* tile2 = tw2 ? tw2 : Tiles();
    if (prof) {
      if (!input_panel) {
        native_prefill_detail::EventTimer tm(&prof->pack_input_ms);
        HIP_OK((kernels::g64::PackInput<kWidth, true>(a_->x, packed, m)));
      }
      if (!w1_pre) {
        native_prefill_detail::EventTimer tm(&prof->expand_mx8_ms);
        HIP_OK(np::ExpandMx8(w.w1.mx, tile1));
      }
      {
        native_prefill_detail::EventTimer tm(&prof->tile_dense_ms);
        HIP_OK((kernels::native_tile::MultiplyActivated(x_panel, tile1, mid, w.w1.mx.n, w.w1.mx.k, m,
                                                       a_->gpu.dense_activation)));
      }
      if (!w2_pre) {
        native_prefill_detail::EventTimer tm(&prof->expand_mx8_ms);
        HIP_OK(np::ExpandMx8(w.w2.mx, tile2));
      }
      {
        native_prefill_detail::EventTimer tm(&prof->tile_dense_ms);
        if (out_fmt) {
          HIP_OK(kernels::native_tile::MultiplyBf16(mid, tile2, reinterpret_cast<uint16_t*>(a_->update), w.w2.mx.n, w.w2.mx.k, m));
          *out_fmt = nw::BufFormat::kBf16;
        } else {
          HIP_OK(kernels::g64::MultiplyPanel<true>(mid, tile2, a_->update, w.w2.mx.n, w.w2.mx.k, m));
        }
      }
    } else if (input_panel) {
      HIP_OK(nw::ProjectMx8DensePairPrepared(w.w1.mx, w.w2.mx, x_panel, a_->update, out_fmt != nullptr, m,
                                             mid, tile1, tile2, a_->gpu.dense_activation, w1_pre, w2_pre));
      if (out_fmt) *out_fmt = nw::BufFormat::kBf16;
    } else if (out_fmt) {
      HIP_OK(nw::ProjectMx8DensePairBf16(w.w1.mx, w.w2.mx, a_->x, reinterpret_cast<uint16_t*>(a_->update), m, packed,
                                         mid, tile1, tile2, a_->gpu.dense_activation, w1_pre, w2_pre));
      *out_fmt = nw::BufFormat::kBf16;
    } else {
      HIP_OK(np::ProjectMx8DensePair(w.w1.mx, w.w2.mx, a_->x, a_->update, m, packed, mid, tile1, tile2,
                                     a_->gpu.dense_activation, w1_pre, w2_pre));
    }
    return;
  }
  const auto* prepared = Prepare(a_->x, m * kWidth);
  if (m > 8 && kernels::brief::DenseFits(m, kWidth)) {
    HIP_OK(np::ProjectMx8Short(w.w1.mx, prepared, a_->mid, m));
    const int count = m * w.w1.n;
    kernels::linear::InputKernel<true><<<count / 256, 256>>>(a_->mid, a_->mid, count, true);
    HIP_OK(hipGetLastError());
    HIP_OK(np::ProjectMx8Short(w.w2.mx, a_->mid, a_->update, m));
    return;
  }
  HIP_OK(kernels::Mx8Project<true>(w.w1.mx, prepared, a_->mid, m, w.w1.n, true, nullptr));
  const int count = m * w.w1.n;
  kernels::linear::InputKernel<true><<<count / 256, 256>>>(a_->mid, a_->mid, count, true);
  HIP_OK(hipGetLastError());
  HIP_OK(kernels::Mx8Project<true>(w.w2.mx, a_->mid, a_->update, m, kWidth, true, nullptr));
}

inline void Network::NativeMixture(const ExpertWeights& w, int m, bool shortcut_panel, bool input_panel,
                                   kernels::native_wide::BufFormat* out_fmt,
                                   const RecurrentWeights* prefetch_next, uint16_t* prefetch_dst) {
  namespace np = kernels::native_prefill;
  namespace nw = kernels::native_wide;
  if (out_fmt) *out_fmt = nw::BufFormat::kFp32;
  auto* prof = native_prefill_.profile;
  const bool use_bf16 = UseNativeBf16(m);
  const bool use_mx8 = UseNativeMx8(m);
  const bool both_bf16 = (out_fmt != nullptr) && use_bf16 && m > 8 && use_mx8 && m >= native_prefill_.mx8_tile_min;
  const bool dyn = DynamicRouted(m);
  const bool fast_bf16_experts = prefill_ && !exact_ && !dyn && use_bf16 && m > 8;
  const bool bf16_down = wave16::prefill_no_128_fallback && fast_bf16_experts &&
                         m > kernels::linear::kShortPass && m >= 1024;

  if (use_bf16) {
    Require(w.gate.lossless.words && w.down.lossless.words && w.up.lossless.words,
            "native MoE wrapper BF16 Huffman weights not loaded");
    if (m > 8) {
      auto* packed = reinterpret_cast<uint16_t*>(shortcut_panel ? a_->shortcut : a_->gpu.prepared);
      if (!shortcut_panel) {
        native_prefill_detail::EventTimer tm(prof ? &prof->pack_input_ms : nullptr);
        HIP_OK(kernels::g64::PackInput<kWidth>(a_->shortcut, packed, m));
      }
      {
        native_prefill_detail::EventTimer tm(prof ? &prof->expand_huff_ms : nullptr);
        static_assert(size_t(kLatent + kExperts) * kWidth <= kTileWords);
        if (wave12::expand_pair) HIP_OK(np::ExpandWrapper(w.down.lossless, w.gate.lossless, Tiles()));
        else HIP_OK(np::ExpandHuffman<3072>(w.down.lossless, Tiles()));
      }
      {
        native_prefill_detail::EventTimer tm(prof ? &prof->tile_moe_wrap_ms : nullptr);
        if (bf16_down)
          HIP_OK((kernels::native_tile::Launch<kernels::native_tile::Out::kBf16>(
              packed, Tiles(), reinterpret_cast<uint16_t*>(a_->down), kLatent, 3072, m)));
        else
          HIP_OK((np::ProjectHuffmanTiles<3072, false>(w.down.lossless, packed, a_->down, m, kLatent, Tiles(), true)));
      }
      if (!wave12::expand_pair) {
        native_prefill_detail::EventTimer tm(prof ? &prof->expand_huff_ms : nullptr);
        HIP_OK(np::ExpandHuffman<3072>(w.gate.lossless, Tiles()));
      }
      {
        native_prefill_detail::EventTimer tm(prof ? &prof->tile_moe_wrap_ms : nullptr);
        auto* gate = Tiles() + (wave12::expand_pair ? size_t(kLatent) * kWidth : 0);
        HIP_OK((np::ProjectHuffmanTiles<3072, false>(w.gate.lossless, packed, a_->routing, m, kExperts, gate, true)));
      }
    } else {
      gpu::ProjectLossless(&a_->gpu, w.gate.lossless, a_->shortcut, a_->routing, m, kExperts, kWidth);
      gpu::ProjectLossless(&a_->gpu, w.down.lossless, a_->shortcut, a_->down, m, kLatent, kWidth);
    }
  } else if (UsePanels(m)) {
    auto* packed = reinterpret_cast<uint16_t*>(shortcut_panel ? a_->shortcut : a_->gpu.prepared);
    if (!shortcut_panel) HIP_OK(kernels::g64::PackInput<kWidth>(a_->shortcut, packed, m));
    HIP_OK(kernels::g64::ProjectGate<false>(w.down.q8, packed, a_->down, m));
    HIP_OK(kernels::g64::ProjectGate<false>(w.gate.q8, packed, a_->routing, m));
  } else {
    Bf(a_->routing, a_->shortcut, w.gate, m, kExperts, kWidth, false);
    Bf(a_->down, a_->shortcut, w.down, m, kLatent, kWidth, false);
  }

  const bool ov_up = use_bf16 && m > 8 &&
                     ((wave16::prefill_overlap && prefill_ && m >= 128) || ((native_prefill_.overlap_mask & 4u) != 0)) &&
                     !prof && !dyn;
  const bool ov_sh = use_mx8 && m >= native_prefill_.mx8_tile_min &&
                     ((wave16::prefill_overlap && prefill_ && m >= 128) || ((native_prefill_.overlap_mask & 8u) != 0)) &&
                     !prof && !dyn;
  uint16_t* up_tile = Tiles() + native_prefill_detail::kMoeUpTileOffset;
  uint16_t* w1_tile = Tiles() + native_prefill_detail::kMoeW1TileOffset;
  uint16_t* w2_tile = Tiles() + native_prefill_detail::kMoeW2TileOffset;

  auto run_experts = [&] {
    native_prefill_detail::EventTimer tm(prof ? &prof->experts_ms : nullptr);
    if (dyn) {
      RoutedMixture(w, m);
      return;
    }
    const float* bptr = UniformBiasPtr(w, m, false);
    auto* const expert_out = reinterpret_cast<uint16_t*>(a_->gpu.expert_out);
    if (fast_bf16_experts && m > kernels::linear::kShortPass) {
      if (bf16_down)
        HIP_OK(kernels::native_route::LaunchBf16(a_->routing, bptr, reinterpret_cast<const uint16_t*>(a_->down),
                                                 a_->indices, a_->weights, expert_out, m));
      else
        HIP_OK(kernels::native_route::Launch(a_->routing, bptr, a_->down, a_->indices, a_->weights, expert_out, m));
    } else {
      gpu::RouteAndPrepare(a_->indices, a_->weights, a_->routing, bptr, a_->down, m);
    }
    if (RouteDumpActive()) DumpGpuIndices(w.moe_index, m, false);
    if (fast_bf16_experts) {
      HIP_OK(kernels::native_experts::PrefillExpertsAndMixPanel(
          w.table, a_->indices, a_->weights, w.norm, a_->down,
          reinterpret_cast<uint16_t*>(a_->expert_mid), expert_out,
          reinterpret_cast<uint16_t*>(a_->mixture),
          a_->gpu.activation, a_->gpu.tiles, a_->gpu.perm, a_->gpu.ordinal, m));
    } else {
      ProjectAndMix(w, m);
    }
  };

  if (ov_up || ov_sh) {
    sidecar_.Run(
        [&](hipStream_t s) {
          if (ov_up) HIP_OK(np::ExpandHuffman<768>(w.up.lossless, up_tile, s));
          if (ov_sh) {
            HIP_OK(np::ExpandMx8(w.shared.w1.mx, w1_tile, s));
            HIP_OK(np::ExpandMx8(w.shared.w2.mx, w2_tile, s));
          }
        },
        run_experts);
  } else {
    run_experts();
  }

  auto finish_moe = [&] {
    if (use_bf16) {
      if (m > 8) {
        auto* packed = reinterpret_cast<uint16_t*>(fast_bf16_experts ? a_->mixture : a_->gpu.prepared);
        if (!fast_bf16_experts) {
          native_prefill_detail::EventTimer tm(prof ? &prof->pack_input_ms : nullptr);
          HIP_OK(kernels::g64::PackInput<kLatent>(a_->mixture, packed, m));
        }
        if (!ov_up) {
          native_prefill_detail::EventTimer tm(prof ? &prof->expand_huff_ms : nullptr);
          HIP_OK(np::ExpandHuffman<768>(w.up.lossless, up_tile));
        }
        {
          native_prefill_detail::EventTimer tm(prof ? &prof->tile_moe_wrap_ms : nullptr);
          if (both_bf16) {
            HIP_OK((nw::ProjectHuffmanTilesBf16<768>(
                w.up.lossless, packed, reinterpret_cast<uint16_t*>(a_->routed), m, kWidth, up_tile, true)));
          } else {
            HIP_OK((np::ProjectHuffmanTiles<768, true>(w.up.lossless, packed, a_->routed, m, kWidth, up_tile, true)));
          }
        }
      } else {
        gpu::ProjectLossless(&a_->gpu, w.up.lossless, a_->mixture, a_->routed, m, kWidth, kLatent);
        Ops::Round(a_->routed, m * kWidth);
      }
    } else {
      Bf(a_->routed, a_->mixture, w.up, m, kWidth, kLatent);
    }

    if (use_mx8) {
      NativeDense(w.shared, m, ov_sh, ov_sh ? w1_tile : nullptr, ov_sh, ov_sh ? w2_tile : nullptr,
                  input_panel, both_bf16 ? out_fmt : nullptr);
    } else {
      Dense(w.shared, m);
    }
  };

  if (prefetch_next && prefetch_dst) {
    sidecar_.Run([&](hipStream_t s) { RestoreStack(*prefetch_next, prefetch_dst, s); }, finish_moe);
  } else {
    finish_moe();
  }
}

inline void Network::NativeHead(const float* h, int m, bool fetch) {
  dflash_wide_logits_ = false;
  screened_ = false;
  HIP_OK(kernels::huffman::Project(plan_.head, h, a_->logits, m, nullptr));
  if (!fetch) return;
  host_.resize(size_t(m) * kVocab);
  Buffer::Fetch(host_.data(), a_->logits, host_.size() * sizeof(float));
  logit_rows_ = m;
}
}  // namespace crucible::nemochonk
