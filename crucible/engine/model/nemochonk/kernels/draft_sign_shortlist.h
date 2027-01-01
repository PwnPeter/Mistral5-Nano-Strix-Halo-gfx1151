// Adapted from gufo #2704 and Strigid v0.8.0, nemochonk_draft_head.hip and nemochonk_sign_keep.hpp.
// MIT License
//
// Copyright (c) 2026 gufo contributors
// Copyright (c) 2026 Strigid contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once
#include "../../../gfx1151/cache_hints.h"
#include "formats.h"
#include "wave7.h"
#include <algorithm>
#include <numeric>
#include <vector>
#ifdef __HIPCC__
#include "../../../gfx1151/common.h"
#include "g64.h"
#define NEMO_SIGN_HD __host__ __device__ __forceinline__
#else
#define NEMO_SIGN_HD inline
#endif

namespace crucible::nemochonk::kernels::draft_sign {
// Gufo #2704 / Strigid v0.8.0 geometry: 1,536 top-energy columns split into a
// 512-dim (16-word, 16 MiB) MALL-resident lead and a 1,024-dim (32-word = 8x uint4
// non-temporal LoadOnce) rest read only for rows passing SignThreshold (~19%).
// Recovers 99.6%+ of full-vocab argmax on real Mistral 5 Nano chat hidden states.
constexpr int kSignDims = 1536, kSignLeadWords = 16, kSignRestWords = kSignDims / 32 - kSignLeadWords;
constexpr int kSignChunk = 2048, kThreads = kSignChunk / 2, kListed = 4, kPerChunk = 16;
constexpr int kWidth = 3072, kRows = 262144, kChunks = kRows / kSignChunk;
constexpr float kSignKeep = 0.75f;

struct Column { int dim; float spread; };
struct Moments { double sum, square; };
struct ShortlistTable {
  Column cols[kSignDims];
  alignas(16) uint32_t bits[kRows * (kSignDims / 32)];
  float scale[kRows];
  int ids[8][kChunks * kPerChunk];
};

// Interleave vocabulary ranks so nearby tokens compete in different chunks.
NEMO_SIGN_HD int SignRow(int slot) { return slot % kSignChunk * kChunks + slot / kSignChunk; }
NEMO_SIGN_HD int Offset(int slot, int w) {
  return w < kSignLeadWords ? w * kRows + slot
      : kSignLeadWords * kRows + slot * kSignRestWords + w - kSignLeadWords;
}

NEMO_SIGN_HD float Q4(const uint8_t* codes, const uint16_t* scales, int j) {
  const int nibble = (codes[j / 2] >> (4 * (j & 1))) & 15;
  return float((nibble ^ 8) - 8) * format::Expand(scales[j / 64]);
}

inline void SelectColumns(const Moments* stats, int n, Column* cols) {
  int ids[kWidth];
  std::iota(ids, ids + kWidth, 0);
  std::partial_sort(ids, ids + kSignDims, ids + kWidth, [=](int a, int b) {
    const double x = stats[a].square, y = stats[b].square;
    return x == y ? a < b : x > y;
  });
  for (int i = 0; i < kSignDims; ++i) {
    const auto m = stats[ids[i]];
    const double mean = m.sum / n, energy = m.square / n;
    const double variance = std::max(energy - mean * mean, energy / 1024);
    cols[i] = {ids[i], variance > 0 ? float(std::sqrt(variance)) : 1.f};
  }
}

NEMO_SIGN_HD uint32_t PackWord(const uint8_t* codes, const uint16_t* scales, const Column* cols, float& scale) {
  uint32_t word = 0;
  for (int i = 0; i < 32; ++i) {
    const float v = Q4(codes, scales, cols[i].dim);
    word |= unsigned(v >= 0) << i;
    scale += __builtin_fabsf(v) / cols[i].spread;
  }
  return word;
}

NEMO_SIGN_HD float SignEntry(const float* x, const Column* cols, unsigned mask) {
  float sum = 0;
  for (int i = 0; i < 4; ++i) {
    const float v = x[cols[i].dim] * cols[i].spread;
    sum += mask & (1u << i) ? v : -v;
  }
  return sum;
}

NEMO_SIGN_HD float AddWord(float sum, uint32_t word, const float* lut) {
#pragma unroll
  for (int i = 0; i < 8; ++i) sum += lut[16 * i + ((word >> (4 * i)) & 15)];
  return sum;
}

NEMO_SIGN_HD float SignThreshold(float sum, float square) {
  const float mean = sum / kSignChunk;
  return mean + kSignKeep * __builtin_sqrtf(__builtin_fmaxf(0.f, square / kSignChunk - mean * mean));
}

struct Pick { float score; int id; };
constexpr Pick kEmpty{-INFINITY, INT32_MAX};
NEMO_SIGN_HD Pick Candidate(float score, int id) {
  return {__builtin_isnan(score) ? -INFINITY : score, id};
}
NEMO_SIGN_HD Pick Best(Pick a, Pick b) {
  return b.score > a.score || (b.score == a.score && b.id < a.id) ? b : a;
}

NEMO_SIGN_HD Pick Retire(Pick p, Pick last) {
  return Best(p, last).id == p.id ? kEmpty : p;
}

#ifdef __HIPCC__
// Accumulate all rows, with neighboring threads reading neighboring nibbles.
constexpr int kSlices = 256;
static __global__ void SignMomentsKernel(g64::Matrix a, Moments* partial) {
  const int j = blockIdx.x * 256 + threadIdx.x;
  Moments m{};
  for (int r = blockIdx.y; r < kRows; r += kSlices) {
    const double v = Q4(a.values, a.scales, r * kWidth + j);
    m.sum += v;
    m.square += v * v;
  }
  partial[blockIdx.y * kWidth + j] = m;
}

static __global__ void BuildSignKernel(g64::Matrix a, ShortlistTable* table) {
  const int slot = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  const int base = SignRow(slot) * kWidth;
  float scale = 0;
  for (int w = lane; w < kSignDims / 32; w += 32)
    table->bits[Offset(slot, w)] = PackWord(a.values + base / 2, a.scales + base / 64,
                                            table->cols + w * 32, scale);
  scale = linear::Sum(scale);
  if (!lane) table->scale[slot] = scale / kSignDims;
}

inline hipError_t Build(g64::Matrix a, ShortlistTable* table) {
  if (!table || !a.values || !a.scales || a.panel || a.bits != 4 || a.n != kRows || a.k != kWidth)
    return hipErrorInvalidValue;
  // Reuse the not-yet-built index for the column reduction.
  static_assert(sizeof(Moments) * kSlices * kWidth <= sizeof(table->bits));
  auto* partial = reinterpret_cast<Moments*>(table->bits);
  SignMomentsKernel<<<dim3(kWidth / 256, kSlices), 256>>>(a, partial);
  auto err = hipGetLastError();
  if (err != hipSuccess) return err;
  std::vector<Moments> stats(kSlices * kWidth);
  err = hipMemcpy(stats.data(), partial, stats.size() * sizeof(Moments), hipMemcpyDeviceToHost);
  if (err != hipSuccess) return err;
  for (int i = kWidth; i < kSlices * kWidth; ++i) {
    stats[i % kWidth].sum += stats[i].sum;
    stats[i % kWidth].square += stats[i].square;
  }
  Column cols[kSignDims];
  SelectColumns(stats.data(), kRows, cols);
  err = hipMemcpy(table->cols, cols, sizeof(cols), hipMemcpyHostToDevice);
  if (err != hipSuccess) return err;
  BuildSignKernel<<<kRows / 8, 256>>>(a, table);
  return hipGetLastError();
}

__device__ __forceinline__ float WaveSum(float v) { return crucible::WaveSumDesc(v); }

__device__ __forceinline__ Pick WaveBest(Pick p) {
  p = Best(p, {crucible::LaneXor<16>(p.score), crucible::LaneXor<16>(p.id)});
  p = Best(p, {crucible::LaneXor<8>(p.score), crucible::LaneXor<8>(p.id)});
  p = Best(p, {crucible::LaneXor<4>(p.score), crucible::LaneXor<4>(p.id)});
  p = Best(p, {crucible::LaneXor<2>(p.score), crucible::LaneXor<2>(p.id)});
  return Best(p, {crucible::LaneXor<1>(p.score), crucible::LaneXor<1>(p.id)});
}

__device__ __forceinline__ void MergeSignLists(Pick a, Pick b, int* out) {
  __shared__ Pick list[kListed][32];
  __shared__ Pick cutoff[32];
  __shared__ int count;
  const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  for (int taken = 0;;) {
    Pick left = a, right = b;
#pragma unroll 1
    for (int i = 0; i < kListed; ++i) {
      const Pick p = WaveBest(Best(left, right));
      if (!lane) list[i][wave] = p;
      if (left.id == p.id) left = kEmpty;
      if (right.id == p.id) right = kEmpty;
    }
    __syncthreads();
    if (!wave) {
      int pos = 0;
      Pick head = list[0][lane];
      while (taken < kPerChunk) {
        const Pick p = WaveBest(head);
        if (!lane) out[taken] = p.id;
        ++taken;
        if (head.id == p.id && ++pos < kListed) head = list[pos][lane];
        if (__ballot(pos == kListed)) break;
      }
      cutoff[lane] = pos ? list[pos - 1][lane] : Pick{INFINITY, -1};
      if (!lane) count = taken;
    }
    __syncthreads();
    taken = count;
    if (taken == kPerChunk) break;
    // On refill only retire winners. Wave zero rewrites cutoff after the next listing barrier.
    const Pick last = cutoff[wave];
    a = Retire(a, last);
    b = Retire(b, last);
  }
}

static __global__ void __launch_bounds__(kThreads, 1)
SignScoresChunkTopKernel(ShortlistTable* table, const float* x, float* logits) {
  __shared__ float lut[kSignDims / 4 * 16], sums[2][32];
  const int t = threadIdx.x, lane = t % 32, wave = t / 32;
  x += blockIdx.y * kWidth;
  logits += blockIdx.y * kRows + blockIdx.x * kSignChunk;
  logits[t] = logits[t + kThreads] = -INFINITY;
  for (int e = t; e < kSignDims * 4; e += kThreads)
    lut[e] = SignEntry(x, table->cols + (e / 16) * 4, e % 16);
  __syncthreads();

  const int first = blockIdx.x * kSignChunk + t;
  float acc[2]{}, scale[2], lead[2];
#pragma unroll 3
  for (int w = 0; w < kSignLeadWords; ++w) {
#pragma unroll
    for (int i = 0; i < 2; ++i)
      acc[i] = AddWord(acc[i], table->bits[Offset(first + i * kThreads, w)], lut + w * 128);
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    scale[i] = table->scale[first + i * kThreads];
    lead[i] = acc[i] * scale[i];
    if (!__builtin_isfinite(lead[i])) lead[i] = 0;
  }
  const float sum = WaveSum(lead[0] + lead[1]);
  const float square = WaveSum(lead[0] * lead[0] + lead[1] * lead[1]);
  if (!lane) {
    sums[0][wave] = sum;
    sums[1][wave] = square;
  }
  __syncthreads();
  const float least = SignThreshold(WaveSum(sums[0][lane]), WaveSum(sums[1][lane]));
  Pick p[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int slot = first + i * kThreads;
    float v = -INFINITY;
    if (lead[i] >= least) {
      static_assert(kSignRestWords % 4 == 0);
      const auto* rest_ptr = reinterpret_cast<const U32x4*>(table->bits + Offset(slot, kSignLeadWords));
#pragma unroll 1
      for (int q = 0; q < kSignRestWords / 4; ++q) {
        const U32x4 quad = crucible::LoadOnce(rest_ptr + q);
        const float* base_lut = lut + (kSignLeadWords + 4 * q) * 128;
        acc[i] = AddWord(acc[i], quad[0], base_lut);
        acc[i] = AddWord(acc[i], quad[1], base_lut + 128);
        acc[i] = AddWord(acc[i], quad[2], base_lut + 256);
        acc[i] = AddWord(acc[i], quad[3], base_lut + 384);
      }
      v = scale[i] * acc[i];
    }
    p[i] = Candidate(v, SignRow(slot));
  }
  MergeSignLists(p[0], p[1], table->ids[blockIdx.y] + blockIdx.x * kPerChunk);
}

static __global__ void GatherDraftQ4Kernel(g64::Matrix a, const ShortlistTable* table,
                                           const float* x, float* logits) {
  const int i = blockIdx.x * linear::kWaves + threadIdx.x / 32;
  g64::Dot<1, true, false, kWidth, false, true>(a, x + blockIdx.y * kWidth,
      logits + blockIdx.y * kRows, table->ids[blockIdx.y][i]);
}

inline hipError_t Score(ShortlistTable* table, g64::Matrix a, const float* x, float* logits, int rows) {
  if (rows < 1 || rows > 8 || !x || !logits || !table || a.n != kRows || a.k != kWidth ||
      a.panel || a.bits != 4 || !a.values || !a.scales) return hipErrorInvalidValue;
  SignScoresChunkTopKernel<<<dim3(kChunks, rows), kThreads>>>(table, x, logits);
  const auto err = hipGetLastError();
  if (err != hipSuccess) return err;
  GatherDraftQ4Kernel<<<dim3(kChunks * kPerChunk / linear::kWaves, rows), linear::kNemoThreads>>>(
      a, table, x, logits);
  return hipGetLastError();
}
#endif
}  // namespace crucible::nemochonk::kernels::draft_sign
#undef NEMO_SIGN_HD
