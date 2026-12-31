// SPDX-License-Identifier: Apache-2.0
// The part of HIP that the NemoChonk sources use, on top of the CPU emulator. Test builds only.
#pragma once
#include "../../emu.h"

#include <ctime>
#include <functional>
#include <utility>
#include <cmath>

using std::isfinite;
using std::isnan;

// HIP exposes this intrinsic directly. glibc's internal alias is not
// exported when the complete vision translation unit survives linking.
namespace hipemu {
inline void SinCos(float angle, float* s, float* c) {
  *s = std::sin(angle);
  *c = std::cos(angle);
}
}  // namespace hipemu
#define __sincosf ::hipemu::SinCos

#if !defined(__HIPCC__) || !defined(__HIP_DEVICE_COMPILE__)
#error "build with -D__HIPCC__ -D__HIP_DEVICE_COMPILE__: the sources test them before they include HIP"
#endif

#define __global__ inline
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static
#define __constant__ static
#define __launch_bounds__(...)
#define __align__(n) __attribute__((aligned(n)))
#define amdgpu_waves_per_eu(...)

#define threadIdx (::hipemu::thread_index)
#define blockIdx (::hipemu::block_index)
#define gridDim (::hipemu::grid_size)
#define blockDim (::hipemu::block_size)

// ---- Vector types ----
template <class T, int N> struct HipVector;
template <class T> struct HipVector<T, 1> { T x; };
template <class T> struct alignas(2 * sizeof(T)) HipVector<T, 2> { T x, y; };
template <class T> struct HipVector<T, 3> { T x, y, z; };
template <class T> struct alignas(4 * sizeof(T)) HipVector<T, 4> { T x, y, z, w; };
template <class T, int N>
bool operator==(HipVector<T, N> a, HipVector<T, N> b) { return !std::memcmp(&a, &b, sizeof(a)); }
#define HIPEMU_TYPES(name, T)                                                        \
  using name##2 = HipVector<T, 2>;                                                   \
  using name##3 = HipVector<T, 3>;                                                   \
  using name##4 = HipVector<T, 4>;                                                   \
  constexpr name##2 make_##name##2(T x, T y) { return {x, y}; }                      \
  constexpr name##3 make_##name##3(T x, T y, T z) { return {x, y, z}; }              \
  constexpr name##4 make_##name##4(T x, T y, T z, T w) { return {x, y, z, w}; }
HIPEMU_TYPES(uint, unsigned)
HIPEMU_TYPES(int, int)
HIPEMU_TYPES(float, float)
HIPEMU_TYPES(ushort, unsigned short)
HIPEMU_TYPES(uchar, unsigned char)
#undef HIPEMU_TYPES

struct __half {
  _Float16 value;
  __half() = default;
  template <class T, class = std::enable_if_t<std::is_arithmetic_v<T> || std::is_same_v<T, _Float16>>>
  constexpr __half(T v) : value(_Float16(v)) {}
  constexpr operator float() const { return float(value); }
};
struct alignas(4) __half2 { __half x, y; };
inline float __half2float(__half v) { return float(v.value); }
inline __half __float2half(float v) { return __half(v); }
inline __half __float2half_rn(float v) { return __half(v); }
inline float2 __half22float2(__half2 v) { return {float(v.x), float(v.y)}; }
inline __half2 __float22half2_rn(float2 v) { return {__half(v.x), __half(v.y)}; }
inline __half2 __floats2half2_rn(float x, float y) { return {__half(x), __half(y)}; }
inline __half2 __halves2half2(__half x, __half y) { return {x, y}; }
inline unsigned short __half_as_ushort(__half v) { return __builtin_bit_cast(unsigned short, v); }
inline __half __ushort_as_half(unsigned short v) { return __builtin_bit_cast(__half, v); }

inline float __uint_as_float(unsigned v) { return __builtin_bit_cast(float, v); }
inline float __int_as_float(int v) { return __builtin_bit_cast(float, v); }
inline unsigned __float_as_uint(float v) { return __builtin_bit_cast(unsigned, v); }
inline int __float_as_int(float v) { return __builtin_bit_cast(int, v); }
// The exponential of the device library. Some kernels use parts of this sequence and need the same bits.
inline float __expf(float x) {
  const float p = x * 0x1.715476p+0f, n = rintf(p);
  const float q = fmaf(x, 0x1.4ae0bep-26f, fmaf(x, 0x1.715476p+0f, -p));
  const float y = ldexpf(exp2f((p - n) + q), int(std::clamp(n, -1000.f, 1000.f)));
  return x < -0x1.9d1da0p+6f ? 0.f : x > 0x1.62e430p+6f ? INFINITY : x != x ? x : y;
}
#define expf(...) __expf(__VA_ARGS__)
inline unsigned __umul24(unsigned a, unsigned b) { return (a & 0xffffff) * (b & 0xffffff); }
inline float rsqrtf(float x) { return 1.f / sqrtf(x); }
inline float __fadd_rn(float a, float b) { return a + b; }
inline int __ffs(unsigned v) { return __builtin_ffs(int(v)); }
inline int __popc(unsigned v) { return __builtin_popcount(v); }
inline int __popcll(unsigned long long v) { return __builtin_popcountll(v); }
inline int __clz(int v) { return v ? __builtin_clz(unsigned(v)) : 32; }
inline __half2 __hadd2(__half2 a, __half2 b) { return {_Float16(a.x.value + b.x.value), _Float16(a.y.value + b.y.value)}; }
inline __half2 __hsub2(__half2 a, __half2 b) { return {_Float16(a.x.value - b.x.value), _Float16(a.y.value - b.y.value)}; }
inline __half2 __hmul2(__half2 a, __half2 b) { return {_Float16(a.x.value * b.x.value), _Float16(a.y.value * b.y.value)}; }
inline __half2 __hfma2(__half2 a, __half2 b, __half2 c) {
  return {_Float16(__builtin_fmaf16(a.x.value, b.x.value, c.x.value)),
          _Float16(__builtin_fmaf16(a.y.value, b.y.value, c.y.value))};
}

template <class A, class B, class = std::enable_if_t<std::is_arithmetic_v<A> && std::is_arithmetic_v<B>>>
constexpr auto min(A a, B b) { using T = std::common_type_t<A, B>; return T(a) < T(b) ? T(a) : T(b); }
template <class A, class B, class = std::enable_if_t<std::is_arithmetic_v<A> && std::is_arithmetic_v<B>>>
constexpr auto max(A a, B b) { using T = std::common_type_t<A, B>; return T(a) < T(b) ? T(b) : T(a); }

// ---- Cross-lane operations. Macros keep the line of the call, which orders divergent lanes. ----
#define __shfl_xor(...) ::hipemu::ShuffleXor(__VA_ARGS__)
#define __shfl_down(...) ::hipemu::ShuffleDown(__VA_ARGS__)
#define __shfl_up(...) ::hipemu::ShuffleUp(__VA_ARGS__)
#define __shfl(...) ::hipemu::ShuffleTo(__VA_ARGS__)
#define __ballot(...) ::hipemu::Ballot(bool(__VA_ARGS__))
#define __any(...) (::hipemu::Ballot(bool(__VA_ARGS__)) != 0)
#define __syncthreads() ::hipemu::Sync()
#define __threadfence() ((void)0)
#define atomicExch(...) ::hipemu::AtomicExchange(__VA_ARGS__)
#define atomicAdd(...) ::hipemu::AtomicAdd(__VA_ARGS__)
#define atomicMax(...) ::hipemu::AtomicMax(__VA_ARGS__)
#define atomicOr(p, v) __atomic_fetch_or((p), (v), __ATOMIC_RELAXED)
#define __HIP_MEMORY_SCOPE_AGENT 4
#define __HIP_MEMORY_SCOPE_WORKGROUP 3
#define __hip_atomic_load(p, order, scope) __atomic_load_n(p, order)
#define __hip_atomic_store(p, v, order, scope) __atomic_store_n(p, v, order)

#define __amdgpu_buffer_rsrc_t ::hipemu::Rsrc
#define __builtin_amdgcn_make_buffer_rsrc(p, stride, records, flags) ::hipemu::MakeRsrc(p, stride, records)
#define __builtin_amdgcn_raw_buffer_load_b8(...) ::hipemu::BufferLoad<uint8_t>(__VA_ARGS__)
#define __builtin_amdgcn_raw_buffer_load_b16(...) ::hipemu::BufferLoad<uint16_t>(__VA_ARGS__)
#define __builtin_amdgcn_raw_buffer_load_b32(...) ::hipemu::BufferLoad<uint32_t>(__VA_ARGS__)
#define __builtin_amdgcn_raw_buffer_load_b64(...) ::hipemu::BufferLoad<::hipemu::U2>(__VA_ARGS__)
#define __builtin_amdgcn_raw_buffer_load_b128(...) ::hipemu::BufferLoad<::hipemu::U4>(__VA_ARGS__)
#define __builtin_amdgcn_raw_buffer_store_b16(v, ...) ::hipemu::BufferStore<uint16_t>(v, __VA_ARGS__)
#define __builtin_amdgcn_raw_buffer_store_b32(v, ...) ::hipemu::BufferStore<uint32_t>(v, __VA_ARGS__)
#define __builtin_nontemporal_load(p) (*(p))

#define __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(...) ::hipemu::WmmaBf16(__VA_ARGS__)
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(...) ::hipemu::WmmaF16(__VA_ARGS__)
#define __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(...) ::hipemu::WmmaI8(__VA_ARGS__)
#define __builtin_amdgcn_fdot2_f32_bf16(...) ::hipemu::Dot2<::hipemu::FromBf16>(__VA_ARGS__)
#define __builtin_amdgcn_fdot2(...) ::hipemu::Dot2<::hipemu::FromHalf>(__VA_ARGS__)

#define __builtin_amdgcn_readfirstlane(...) ::hipemu::ReadFirstLane(__VA_ARGS__)
#define __builtin_amdgcn_readlane(...) ::hipemu::ReadLane(__VA_ARGS__)
#define __builtin_amdgcn_mov_dpp(...) ::hipemu::MoveDpp(__VA_ARGS__)
#define __builtin_amdgcn_update_dpp(old, ...) ::hipemu::MoveDpp(__VA_ARGS__)
#define __builtin_amdgcn_permlanex16(...) ::hipemu::PermLaneX16(__VA_ARGS__)
#define __builtin_amdgcn_s_barrier() ::hipemu::Sync()
#define __builtin_amdgcn_wave_barrier() ((void)::hipemu::Ballot(true))
// The lanes of a wave run in lockstep on the device. A fence is where a kernel relies on it.
#define __builtin_amdgcn_fence(...) ((void)::hipemu::Ballot(true))
#define __builtin_amdgcn_sched_barrier(...) ((void)0)
#define __builtin_amdgcn_s_sleep(...) ((void)usleep(10))

#define __builtin_amdgcn_perm(...) ::hipemu::Perm(__VA_ARGS__)
#define __builtin_amdgcn_alignbit(...) ::hipemu::AlignBit(__VA_ARGS__)
#define __builtin_amdgcn_mbcnt_lo(mask, base) \
  ((base) + unsigned(__builtin_popcount((mask) & ((1u << ::hipemu::Lane()) - 1))))
#define __builtin_amdgcn_sad_u8(...) ::hipemu::Sad(__VA_ARGS__, 0)
#define __builtin_amdgcn_sad_hi_u8(...) ::hipemu::Sad(__VA_ARGS__, 16)
#define __builtin_amdgcn_lerp(...) ::hipemu::Lerp(__VA_ARGS__)
#define __builtin_amdgcn_ldexpf(...) ldexpf(__VA_ARGS__)
#define __builtin_amdgcn_exp2f(...) exp2f(__VA_ARGS__)
// v_rcp_f32 flushes denormal inputs and results to zero.
inline float __emu_rcp(float x) {
  const float r = 1.f / (fabsf(x) < 0x1p-126f ? copysignf(0.f, x) : x);
  return fabsf(r) < 0x1p-126f ? copysignf(0.f, r) : r;
}
#define __builtin_amdgcn_rcpf(x) __emu_rcp(x)
#define __builtin_amdgcn_fmed3f(x, lo, hi) fminf(fmaxf(x, lo), hi)
#define __builtin_amdgcn_sbfe(v, at, width) (int(uint32_t(v) << (32 - (at) - (width))) >> (32 - (width)))

// ---- Host API. One device and one queue: each call completes before it returns. ----
enum hipError_t {
  hipSuccess = 0, hipErrorInvalidValue = 1, hipErrorOutOfMemory = 2, hipErrorNotReady = 600, hipErrorUnknown = 999
};
enum hipMemcpyKind {
  hipMemcpyHostToHost, hipMemcpyHostToDevice, hipMemcpyDeviceToHost, hipMemcpyDeviceToDevice, hipMemcpyDefault
};
struct ihipEvent_t { double at; };
using hipEvent_t = ihipEvent_t*;
struct hipDeviceProp_t { char name[256]; char gcnArchName[256]; size_t totalGlobalMem; int integrated, multiProcessorCount; };
constexpr unsigned hipEventDefault = 0, hipEventDisableTiming = 2, hipStreamDefault = 0, hipStreamNonBlocking = 1,
                   hipHostMallocMapped = 2, hipHostMallocCoherent = 0x40000000, hipDeviceScheduleAuto = 0;

inline const char* hipGetErrorString(hipError_t e) { return e == hipSuccess ? "no error" : "emulated HIP error"; }
inline hipError_t hipGetLastError() { return hipSuccess; }
template <class T> hipError_t hipMalloc(T** p, size_t bytes) {
  if (!bytes) { *p = nullptr; return hipSuccess; }
  *p = static_cast<T*>(hipemu::Allocate(bytes));
  return *p ? hipSuccess : hipErrorOutOfMemory;
}
inline hipError_t hipFree(void* p) { return hipemu::Free(p) ? hipSuccess : hipErrorInvalidValue; }
// Scoped to the calling thread so a vision fixture can exercise HIP's
// allocation-failure branches without exhausting physical memory.
namespace hipemu { inline thread_local size_t host_allocation_limit = size_t(-1); }
template <class T> hipError_t hipHostMalloc(T** p, size_t bytes, unsigned = 0) {
  if (bytes > hipemu::host_allocation_limit) { *p = nullptr; return hipErrorOutOfMemory; }
  return hipMalloc(p, bytes);
}
inline hipError_t hipHostFree(void* p) { return hipFree(p); }
template <class T> hipError_t hipHostGetDevicePointer(T** device, void* host, unsigned) {
  *device = static_cast<T*>(host);
  return hipSuccess;
}
inline hipError_t hipMemcpy(void* to, const void* from, size_t n, hipMemcpyKind) {
  std::memmove(to, from, n);
  return hipSuccess;
}
inline hipError_t hipMemcpyAsync(void* to, const void* from, size_t n, hipMemcpyKind k, hipStream_t = nullptr) {
  return hipMemcpy(to, from, n, k);
}
inline hipError_t hipMemset(void* p, int v, size_t n) { std::memset(p, v, n); return hipSuccess; }
inline hipError_t hipMemsetAsync(void* p, int v, size_t n, hipStream_t = nullptr) { return hipMemset(p, v, n); }
inline hipError_t hipMemGetInfo(size_t* free, size_t* total) {
  *free = *total = size_t(124) << 30;
  return hipSuccess;
}
inline hipError_t hipDeviceSynchronize() { return hipSuccess; }
inline uint64_t clock64() { return __builtin_readcyclecounter(); }
inline hipError_t hipGetDevice(int* id) { *id = 0; return hipSuccess; }
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* prop, int) { prop->multiProcessorCount = 20; return hipSuccess; }
inline hipError_t hipExtStreamCreateWithCUMask(hipStream_t*, unsigned, const uint32_t*) { return hipErrorInvalidValue; }
inline hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
inline hipError_t hipStreamQuery(hipStream_t) { return hipSuccess; }
inline hipError_t hipStreamCreate(hipStream_t* s) { *s = nullptr; return hipSuccess; }
inline hipError_t hipStreamCreateWithFlags(hipStream_t* s, unsigned) { return hipStreamCreate(s); }
inline hipError_t hipStreamDestroy(hipStream_t) { return hipSuccess; }
inline hipError_t hipEventCreateWithFlags(hipEvent_t* e, unsigned) { *e = new ihipEvent_t{}; return hipSuccess; }
inline hipError_t hipEventCreate(hipEvent_t* e) { return hipEventCreateWithFlags(e, 0); }
inline hipError_t hipEventDestroy(hipEvent_t e) { delete e; return hipSuccess; }
inline hipError_t hipEventRecord(hipEvent_t e, hipStream_t = nullptr) {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  e->at = double(t.tv_sec) * 1e3 + double(t.tv_nsec) * 1e-6;
  return hipSuccess;
}
inline hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
inline hipError_t hipEventQuery(hipEvent_t) { return hipSuccess; }
inline hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned = 0) { return hipSuccess; }
inline hipError_t hipEventElapsedTime(float* ms, hipEvent_t a, hipEvent_t b) {
  *ms = float(b->at - a->at);
  return hipSuccess;
}

// A graph holds the captured launches with the arguments of the capture.
using hipGraph_t = std::vector<std::function<void()>>*;
using hipGraphExec_t = hipGraph_t;
enum hipStreamCaptureMode { hipStreamCaptureModeThreadLocal };
namespace hipemu { inline hipGraph_t capture = nullptr; }
inline hipError_t hipStreamBeginCapture(hipStream_t, hipStreamCaptureMode) {
  hipemu::capture = new std::vector<std::function<void()>>;
  return hipSuccess;
}
inline hipError_t hipStreamEndCapture(hipStream_t, hipGraph_t* g) {
  *g = std::exchange(hipemu::capture, nullptr);
  return hipSuccess;
}
inline hipError_t hipGraphInstantiate(hipGraphExec_t* exec, hipGraph_t g, void*, void*, size_t) {
  *exec = new std::vector<std::function<void()>>(*g);
  return hipSuccess;
}
inline hipError_t hipGraphLaunch(hipGraphExec_t g, hipStream_t) { for (auto& f : *g) f(); return hipSuccess; }
inline hipError_t hipGraphExecDestroy(hipGraphExec_t g) { delete g; return hipSuccess; }
inline hipError_t hipGraphDestroy(hipGraph_t g) { delete g; return hipSuccess; }

// kernel<<<config>>>(args): the arguments are evaluated one time, by value.
#define HIPEMU_CONFIG(...) ::hipemu::Config(__VA_ARGS__)
#define HIPEMU_KERNEL(...) [=](auto... hipemu_args) { __VA_ARGS__(hipemu_args...); }
namespace hipemu {
template <class F, class... A>
void Launch(Config config, F kernel, A... args) {
  auto run = [=] { Run(config, [&] { kernel(args...); }); };
  if (capture) capture->push_back(run);
  else run();
}
}  // namespace hipemu
#define hipLaunchKernelGGL(kernel, grid, block, shared, stream, ...) \
  ::hipemu::Launch(HIPEMU_CONFIG(grid, block, shared, stream), HIPEMU_KERNEL(kernel), __VA_ARGS__)
