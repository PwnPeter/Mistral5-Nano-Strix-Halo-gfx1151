// SPDX-License-Identifier: Apache-2.0
//
// 2 MiB huge-page alignment guard for session/dynamic GPU allocations on gfx1151 UMA,
// adapted from gufo-org/gufo (#2725, MIT License, Copyright (c) gufo contributors,
// src/runtime/hip/managed_alloc.hpp).
//
// On AMD Strix Halo (gfx1151) unified memory, freeing a session buffer that shares a
// 2 MiB huge page with another live buffer causes KFD to split the page and temporarily
// evict all process GPU queues. Aligning dynamic/session GPU allocations >= 64 KiB to
// whole 2 MiB huge pages prevents cross-buffer page sharing and BARRIER_AND queue stalls.
#pragma once

#include <cstddef>
#include <limits>

namespace crucible {

inline constexpr size_t kDeviceHugePageBytes = size_t(2) << 20;  // 2 MiB
inline constexpr size_t kDeviceAlignMinBytes = size_t(64) << 10; // 64 KiB

// Round dynamic/session device allocations >= 64 KiB up to whole 2 MiB huge pages.
// Tiny scratch/control allocations (< 64 KiB) keep their exact byte size to avoid waste.
[[nodiscard]] constexpr size_t DeviceHeapBytes(size_t bytes) noexcept {
  if (bytes < kDeviceAlignMinBytes) return bytes;
  constexpr size_t mask = kDeviceHugePageBytes - 1u;
  if (bytes > std::numeric_limits<size_t>::max() - mask) return bytes;
  return (bytes + mask) & ~mask;
}

}  // namespace crucible
