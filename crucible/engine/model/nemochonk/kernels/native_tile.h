// SPDX-License-Identifier: Apache-2.0
// Bank-aware 256-row BF16 tile product for every native prompt projection (gfx1151).
//
// A WMMA that reads two operands from one VGPR bank and depends on the WMMA before it takes 34 clocks,
// not 32. g64::TileProduct has that conflict on all 32 products of a K step. Here the four accumulators,
// the input and the weights start in three different banks: 212 to 216 VGPRs, so a SIMD still holds seven
// waves. The arithmetic and its order are those of g64::TileProduct. That kernel stays unchanged.
#pragma once

#include "g64.h"

namespace crucible::nemochonk::kernels::native_tile {

enum class Out {
  kFloat,      // Row-major FP32.
  kRounded,    // Row-major FP32 that holds BF16 values.
  kBf16,       // Row-major BF16.
  kActivated,  // Two fragments per MX group, directly into the W2 input panel.
  kAttention,  // Q, K and V rows of a stacked projection, as FP32 that holds BF16 values.
};

// The order of the workgroups decides what they share in the L2 cache. About 60 run at a time, and they
// step through K together. In a cluster of 8 row tiles and 8 column tiles, eight of them read each strip of
// the input and eight read each strip of the weights. The order of g64::ProductTile shares a strip of the
// input between 144 workgroups that do not run together, and a strip of the weights between two.
struct Cluster {
  int rows = 8, columns = 8;

  __host__ __device__ __forceinline__ constexpr g64::ProductCoord At(int block, int n, int m) const {
    if (rows == 8 && columns == 8 && !(n & 7) && !(m & 7)) {
      const int band = block / (8 * n);
      return {((block - band * (8 * n)) >> 6) * 8 + (block & 7), band * 8 + ((block >> 3) & 7)};
    }
    const int band = block / (rows * n), height = rows < m - band * rows ? rows : m - band * rows;
    block -= band * rows * n;
    const int group = block / (height * columns), left = n - group * columns, width = columns < left ? columns : left;
    block -= group * height * columns;
    return {group * columns + block % width, band * rows + block / width};
  }
};

namespace detail {
using U32x9 = unsigned __attribute__((ext_vector_type(9)));

// Nine consecutive registers with one that is not used. The eight that hold the operand then start one
// register later (Lead) or stay in place, so rows i and i + 1 start in different banks.
template <bool Lead>
__device__ __forceinline__ linear::Short16 JoinShift(const U32x4 (&plane)[4][128], int row, int p) {
  const U32x4 lo = plane[p][row], hi = plane[p + 1][row];
  U32x9 wide = Lead ? U32x9{0u, lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]}
                    : U32x9{lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3], 0u};
  asm volatile("" : "+v"(wide));
  constexpr int at = Lead ? 1 : 0;
  unsigned words[8] = {wide[at], wide[at + 1], wide[at + 2], wide[at + 3],
                       wide[at + 4], wide[at + 5], wide[at + 6], wide[at + 7]};
  return __builtin_bit_cast(linear::Short16, words);
}
}  // namespace detail

template <Out Kind, bool Partial, class Output>
static __global__ void __launch_bounds__(256)
    TileProduct(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, Output* __restrict__ y, int n,
                int k, int rows, float* key, float* value, Cluster order, const uint16_t* activation = nullptr) {
  using namespace linear;
  constexpr int Rows = 256;
  __shared__ U32x4 a[2][4][128], b[4][128];
  const auto [cx, ry] = order.At(blockIdx.x, n / 128, gridDim.x / (n / 128));
  const int t = threadIdx.x, lane = t & 31;
  // For linear destinations give a lane four consecutive columns. An XOR
  // on the weight plane keeps both the consecutive writers and the stride-4
  // readers on distinct b128 banks. W1 retains its half-wave MX grouping.
  constexpr bool linear_out = Kind != Out::kActivated;
  const auto bank = [](int col) { return linear_out ? col ^ ((col >> 3) & 3) : col; };
  const int r0 = (t / 64) * 64, c0 = ((t / 32) & 1) * 64 + (lane & 15) * (linear_out ? 4 : 1);
  const auto* in = reinterpret_cast<const uint32_t*>(x + size_t(ry) * Rows * k);
  const auto x0 = StreamRsrc(in, 128 * k * 2);
  // A missing upper panel must not fetch past the packed allocation.
  const auto x1 = StreamRsrc(in + 128 * k / 2, Partial && ry * Rows + 128 >= rows ? 0 : 128 * k * 2);
  const auto wt = StreamRsrc(reinterpret_cast<const uint32_t*>(w + size_t(cx) * 128 * k), 128 * k * 2);
  // Two 16-column stages fit in the original 24 KiB. Each stage has a lower and upper
  // input panel and one weight panel. The buffer descriptors mask the final unused reads.
  struct Strip { U32x4 lower, upper, weights; };
  const auto read = [&](int strip) {
    const unsigned at = (strip * Rows + t) * 16;
    return Strip{LoadB128<0>(x0, at, 0), LoadB128<0>(x1, at, 0), LoadB128<0>(wt, at, 0)};
  };
  const auto stage = [&](int p, const Strip& v) {
    a[0][p + t / 128][t % 128] = v.lower;
    a[1][p + t / 128][t % 128] = v.upper;
    b[p + t / 128][bank(t % 128)] = v.weights;
  };
  Float8 acc[4][4] = {};
  const auto multiply = [&](int p) {
    Short16 bb[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) bb[h] = Join(b, bank(c0 + (linear_out ? 1 : 16) * h), p);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = r0 % 128 + 16 * i + (lane & 15);
      const auto aa = (i & 1) ? detail::JoinShift<false>(a[r0 / 128], row, p)
                              : detail::JoinShift<true>(a[r0 / 128], row, p);
#pragma unroll
      for (int h = 0; h < 4; ++h)
        acc[i][h] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aa, bb[h], acc[i][h]);
    }
  };
  // Each fence publishes one half and releases the other. The next store and global
  // prefetch can issue while the current half supplies sixteen independent WMMAs.
  const Strip first_strip = read(0);
  Strip odd = read(1), even = read(2);
  stage(0, first_strip);
#pragma unroll 1
  for (int j = 0; j < k / 32; ++j) {
    PanelSync();
    stage(2, odd);
    odd = read(2 * j + 3);
    multiply(0);
    PanelSync();
    stage(0, even);
    even = read(2 * j + 4);
    multiply(2);
  }
  const int first = ry * Rows + r0;  // The first of the 64 rows of this wave.
  if constexpr (Kind == Out::kActivated) {
    // All 32 outputs of a scale group stay in one half-wave. The two 128-row
    // panels are adjacent in memory. Use the same lookup and rounding as g64.
    static_assert(!Partial);
    uint16_t* panel = y + size_t(first / 128) * 128 * n;
#pragma unroll
    for (int h = 0; h < 4; h += 2) {
      const int col = cx * 128 + c0 + h * 16;
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        const int row = first % 128 + 2 * i + (lane >> 4);
        uint16_t* out = panel + (col / 8 * 128 + row) * 8 + col % 8;
        StoreActivated<16 * 128>(out, acc[i / 8][h][i % 8], acc[i / 8][h + 1][i % 8], activation);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    return;
  }
  Output* dst = y + cx * 128;
  int pitch = n;
  if constexpr (Kind == Out::kAttention) {
    constexpr int query = 4096 / 128, narrow = 256 / 128;
    pitch = cx < query ? 4096 : 256;
    if (cx >= query) dst = (cx < query + narrow ? key : value) + (cx - query) % narrow * 128;
  }
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int r = first + 2 * i + (lane >> 4);
    if (Partial && r >= rows) continue;
    Output group[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const float v = acc[i / 8][h][i % 8];
      if constexpr (Kind == Out::kBf16) group[h] = format::Bfloat(v);
      else group[h] = Kind == Out::kFloat ? v : format::Expand(format::Bfloat(v));
    }
    __builtin_memcpy(dst + size_t(r) * pitch + c0, group, sizeof(group));
  }
}

template <Out Kind, class Output>
inline hipError_t Launch(const uint16_t* x, const uint16_t* w, Output* y, int n, int k, int rows,
                         float* key = nullptr, float* value = nullptr,
                         Cluster order = {}) {
  if (rows <= 0 || n <= 0 || n % 128 || k <= 0 || k % 32 || !x || !w || !y) return hipErrorInvalidValue;
  const int blocks = (rows + 255) / 256 * (n / 128);
  if (rows % 256 == 0)
    TileProduct<Kind, false><<<blocks, 256>>>(x, w, y, n, k, 0, key, value, order);
  else
    TileProduct<Kind, true><<<blocks, 256>>>(x, w, y, n, k, rows, key, value, order);
  return hipGetLastError();
}

// A short final panel must not force all preceding W1 tiles onto the
// 128-row path. Both layouts advance by k/n elements per padded row.
inline hipError_t MultiplyActivated(const uint16_t* x, const uint16_t* w, uint16_t* y, int n, int k, int rows,
                                    const uint16_t* activation) {
  if (rows <= 0 || n <= 0 || n % 128 || k <= 0 || k % 32 || !x || !w || !y || !activation)
    return hipErrorInvalidValue;
  if constexpr (wave16::prefill_no_128_fallback) {
    const int padded = g64::PanelRows(rows);
    if (padded % 256 == 0) {
      const int blocks = (padded / 256) * (n / 128);
      TileProduct<Out::kActivated, false><<<blocks, 256>>>(x, w, y, n, k, 0, nullptr, nullptr, Cluster{}, activation);
      return hipGetLastError();
    }
  }
  const int bulk = rows / 256 * 256, tail = rows - bulk;
  if (bulk) {
    const int blocks = bulk / 256 * (n / 128);
    TileProduct<Out::kActivated, false><<<blocks, 256>>>(x, w, y, n, k, 0, nullptr, nullptr, Cluster{}, activation);
    if (auto status = hipGetLastError(); status != hipSuccess || !tail) return status;
  }
  return g64::MultiplyTiles<128, true>(x + size_t(bulk) * k, w, y + size_t(bulk) * n, n, k, tail, activation);
}

// A 256-row launch needs enough workgroups to keep 20 WGPs busy to the end. Narrow or short products
// stay on the 128-row kernel. Both give the same bits.
inline bool Wide(int n, int rows) {
  return n >= 3072 && rows >= (wave16::prefill_no_128_fallback ? 1024 : 4096);
}

inline hipError_t MultiplyBf16(const uint16_t* packed, const uint16_t* tile, uint16_t* y, int n, int k, int rows) {
  if (rows <= 0 || n <= 0 || n % 128 || k <= 0 || k % 32 || !packed || !tile || !y) return hipErrorInvalidValue;
  if (n <= 4096 && k <= 3072 && !Wide(n, rows))
    return g64::MultiplyTiles<128, true, true>(packed, tile, y, n, k, rows);
  return Launch<Out::kBf16>(packed, tile, y, n, k, rows);
}

// Q, K and V share the packed input: one grid of 36 column tiles.
inline hipError_t MultiplyAttention(const uint16_t* packed, const uint16_t* tile, float* q, float* key,
                                    float* value, int rows) {
  if (!key || !value) return hipErrorInvalidValue;
  return Launch<Out::kAttention>(packed, tile, q, 4608, 3072, rows, key, value);
}

}  // namespace crucible::nemochonk::kernels::native_tile
