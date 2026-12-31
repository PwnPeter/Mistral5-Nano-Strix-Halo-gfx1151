// SPDX-License-Identifier: Apache-2.0
// SideStream and bounded stream handshake adapted from strigid-ai/strigid and gufo-org/gufo
// (MIT, copyright 2026 Strigid contributors and gufo contributors, see NOTICE).
#pragma once
#include "schema.h"
#ifdef __HIPCC__
#include "weights.h"
#include <optional>
#endif

namespace crucible::nemochonk::gpu {
inline constexpr int kFusedRows = 16;

// On gfx1151 (Strix Halo, Radeon 8060S), HIP reports multiProcessorCount == 20
// (WGPs, 2 CUs per WGP; see docs/CALIBRATION.md). 0xFFFFu reserves 16 of 20 WGPs
// for routed experts, leaving 4 WGPs free for short main-stream kernels.
inline constexpr uint32_t ExpertMask(int wgps) {
  return wgps == 20 ? 0xFFFFu : 0u;
}

// Ten 4096-float routes take 160 KiB per row. Above three rows, use the
// untouched tail beyond all live DSA values. GDP uses the separate QKV stack.
inline constexpr size_t kRoutedBytes = 512 * 1024;
inline constexpr size_t kRoutedRow = kTop * kInner;
inline constexpr size_t kValuePrefix = kFusedRows * 256;
template<size_t N>
inline float* RoutedMid(int rows, float* small, float (&values)[N]) {
  static_assert(kValuePrefix + kFusedRows * kRoutedRow <= N);
  static_assert(kValuePrefix * sizeof(float) % 256 == 0);
  return size_t(rows) * kRoutedRow * sizeof(float) <= kRoutedBytes ? small : values + kValuePrefix;
}

#ifdef __HIPCC__
// Both kernels must see the other start before returning. The iteration cap
// bounds a single-queue run even on devices with a non-advancing clock.
static __global__ void __launch_bounds__(32) ExpertProbe(unsigned* words, int id) {
  if (!words || threadIdx.x) return;
  const uint64_t start = clock64();
  __hip_atomic_store(words + id, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  for (int i = 0; i < (1 << 15) && uint64_t(clock64()) - start < 10000000; ++i) {
    if (__hip_atomic_load(words + (id ^ 1), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)) {
      __hip_atomic_store(words + id, 2u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      return;
    }
    __builtin_amdgcn_s_sleep(2);
  }
}

class ExpertQueue {
  Buffer routed_mid_;
  // Overlap owns the stream and pools timing-disabled ready/done pairs until
  // their waits retire. It also drains both streams if a launch throws.
  std::optional<trunk::Overlap> streams_;
  bool concurrent_ = false;

  bool StreamsConcurrent(hipStream_t main, hipStream_t side) {
    if (main == side) return false;
    auto* words = reinterpret_cast<unsigned*>(routed_mid_.Data());
    unsigned result[2]{};
    for (auto stream : {main, side}) {
      ExpertProbe<<<1, 32, 0, stream>>>(nullptr, 0);
      HIP_OK(hipGetLastError());
      HIP_OK(hipStreamSynchronize(stream));
    }
    HIP_OK(hipMemsetAsync(words, 0, sizeof(result), main));
    HIP_OK(hipStreamSynchronize(main));
    auto probe = [&](hipStream_t stream, int id) {
      ExpertProbe<<<1, 32, 0, stream>>>(words, id);
      HIP_OK(hipGetLastError());
      // Force submission on runtimes that otherwise batch a shared queue.
      const auto status = hipStreamQuery(stream);
      if (status == hipErrorNotReady) {
        const auto last = hipGetLastError();
        if (last != hipErrorNotReady) HIP_OK(last);
      } else HIP_OK(status);
    };
    probe(side, 0);
    probe(main, 1);
    HIP_OK(hipStreamSynchronize(side));
    HIP_OK(hipStreamSynchronize(main));
    Buffer::Fetch(result, words, sizeof(result));
    return result[0] == 2 && result[1] == 2;
  }

 public:
  explicit ExpertQueue(bool enable) {
    if (!enable || !routed_mid_.TryAllocate(kRoutedBytes)) return;
    int device;
    hipDeviceProp_t prop{};
    HIP_OK(hipGetDevice(&device));
    HIP_OK(hipGetDeviceProperties(&prop, device));
    const uint32_t kMask = ExpertMask(prop.multiProcessorCount);
    hipStream_t side_ = nullptr;
    auto try_stream = [&](hipError_t status) {
      if (status != hipSuccess) {
        (void)hipGetLastError();
        return false;
      }
      streams_.emplace(side_);
      concurrent_ = StreamsConcurrent(nullptr, side_);
      if (!concurrent_) streams_.reset();
      return concurrent_;
    };
    // A masked stream may implicitly serialize with the default stream.
    if (kMask && try_stream(hipExtStreamCreateWithCUMask(&side_, 1, &kMask))) return;
    if (!try_stream(hipStreamCreateWithFlags(&side_, hipStreamNonBlocking))) routed_mid_.Reset();
  }

  bool Enabled() const { return concurrent_; }
  template<size_t N> float* Mid(int rows, float (&values)[N]) const {
    return RoutedMid(rows, reinterpret_cast<float*>(routed_mid_.Data()), values);
  }
  template<class Side, class Main> void Run(Side side, Main main) {
    streams_->Run(side, main);
  }
};
#endif
}  // namespace crucible::nemochonk::gpu
