// Adapted from gufo #2704, nemochonk_kernels.hip and nemochonk_load_once.hpp.
// MIT License
//
// Copyright (c) 2026 gufo contributors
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
#include "formats.h"
#include "wave7.h"
#ifdef __HIPCC__
#include "huffman_device.h"
#define NEMO_D12_HD __host__ __device__ __forceinline__
#else
#define NEMO_D12_HD inline
#endif

namespace crucible::nemochonk::kernels::dense12 {
constexpr int kDense12Far = 128, kWidth = 3072;
struct Triplet { uint32_t w[3]; };
struct Row {
  Triplet data[kWidth / 8];
  uint16_t far[kDense12Far];
  unsigned top;
};
static_assert(sizeof(Triplet) == 12);

NEMO_D12_HD unsigned Exponent(uint16_t raw) { return (raw >> 7) & 255; }

// The escape table holds original bits, including signed zeros and subnormals.
NEMO_D12_HD bool PackDense12(Triplet& dst, int i, uint16_t raw, unsigned top, uint16_t* far, unsigned& taken) {
  const unsigned exp = Exponent(raw);
  if (top == 255 || exp > top) return false;
  unsigned code;
  if (!exp || exp + 15 <= top) {
#ifdef __HIP_DEVICE_COMPILE__
    code = atomicAdd(&taken, 1u);
#else
    code = taken++;
#endif
    if (code >= kDense12Far) return false;
    far[code] = raw;
  } else {
    code = ((raw >> 4) & 0x800) | ((exp + 15 - top) << 7) | (raw & 127);
  }
  const int word = i * 12 / 32, shift = i * 12 % 32;
  dst.w[word] |= code << shift;
  if (shift > 20) dst.w[word + 1] |= code >> (32 - shift);
  return true;
}

NEMO_D12_HD uint16_t UnpackDense12(Triplet src, int i, unsigned top, const uint16_t* far) {
  const int word = i * 12 / 32, shift = i * 12 % 32;
  unsigned code = src.w[word] >> shift;
  if (shift > 20) code |= src.w[word + 1] << (32 - shift);
  const unsigned e = (code >> 7) & 15;
  if (!e) return far[code & 127];
  return ((code & 0x800) << 4) | ((top + e - 15) << 7) | (code & 127);
}

NEMO_D12_HD float Dense12Gemv(float acc, Triplet src, const Row& row, const float* x) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const auto raw = UnpackDense12(src, i, row.top, row.far);
    acc = __builtin_fmaf(format::Expand(raw), x[i], acc);
  }
  return acc;
}

#ifdef __HIPCC__
static __global__ void __launch_bounds__(256) PackDense12Kernel(const uint16_t* src, Row* out, int* misses) {
  __shared__ unsigned taken[8];
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int row = blockIdx.x * 8 + wave;
  src += row * kWidth;
  if (!lane) taken[wave] = 0;
  unsigned top = 0;
  for (int j = lane; j < kWidth; j += 32) top = max(top, Exponent(src[j]));
#pragma unroll
  for (int i = 16; i; i /= 2) top = max(top, __shfl_xor(top, i));
  __syncthreads();
  if (!lane) out[row].top = top;
  bool bad = false;
#pragma unroll 1
  for (int j = lane; j < kWidth / 8; j += 32) {
    Triplet t{};
#pragma unroll
    for (int i = 0; i < 8; ++i)
      bad |= !PackDense12(t, i, src[8 * j + i], top, out[row].far, taken[wave]);
    out[row].data[j] = t;
  }
  const unsigned invalid = __ballot(bad);
  if (!lane && invalid) atomicAdd(misses, 1);
}

__device__ __forceinline__ Triplet LoadOnce(const Triplet* p) {
  // A three-lane vector has four-lane storage. Read exactly 12 bytes at the row boundary.
  return {{__builtin_nontemporal_load(p->w), __builtin_nontemporal_load(p->w + 1),
           __builtin_nontemporal_load(p->w + 2)}};
}

static __global__ void __launch_bounds__(128) Dense12GemvKernel(const Row* weights, const float* x, float* y) {
  const int lane = threadIdx.x % 32, r = blockIdx.x * 4 + threadIdx.x / 32;
  const Row& row = weights[r];
  // Match NativeRow's four ascending-K FMA chains and Wave32 reduction exactly.
  float sums[huffman::kStreams]{};
#pragma unroll 1
  for (int t = 0; t < huffman::kSlices; ++t) {
#pragma unroll
    for (int g = 0; g < huffman::kStreams; ++g) {
      const int j = (g * huffman::kSlices + t) * 32 + lane;
      sums[g] = Dense12Gemv(sums[g], LoadOnce(row.data + j), row, x + 8 * j);
    }
  }
  const float v = huffman::Reduce(sums);
  if (!lane) y[r] = v;
}

inline hipError_t PackDense12(const uint16_t* src, Row* dst, int n, int* misses) {
  if (!src || !dst || !misses || n <= 0 || n % 8) return hipErrorInvalidValue;
  PackDense12Kernel<<<n / 8, 256>>>(src, dst, misses);
  return hipGetLastError();
}

inline hipError_t LaunchDense12Gemv(const Row* w, const float* x, float* y, int n, hipStream_t stream) {
  if (!w || !x || !y || n <= 0 || n % 4) return hipErrorInvalidValue;
  Dense12GemvKernel<<<n / 4, 128, 0, stream>>>(w, x, y);
  return hipGetLastError();
}
#endif
}  // namespace crucible::nemochonk::kernels::dense12
#undef NEMO_D12_HD
