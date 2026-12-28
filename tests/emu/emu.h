// SPDX-License-Identifier: Apache-2.0
// Run Wave32 HIP kernels on a CPU. Each lane is a fiber. A cross-lane operation blocks its lane until every live
// lane of the wave has arrived, so the kernels keep their real lane order, barriers and LDS sharing. This checks
// arithmetic, indexing and synchronization. It says nothing about speed.
#pragma once
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

struct dim3 {
  unsigned x, y, z;
  constexpr dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
struct ihipStream_t;
using hipStream_t = ihipStream_t*;

extern "C" void hipemu_switch(void** save, void* next);
#if defined(__APPLE__)
#define HIPEMU_SYMBOL ".globl _hipemu_switch\n.weak_definition _hipemu_switch\n_hipemu_switch:\n"
#else
#define HIPEMU_SYMBOL ".weak hipemu_switch\nhipemu_switch:\n"
#endif
asm(".text\n.p2align 4\n" HIPEMU_SYMBOL
#if defined(__aarch64__)
    R"(
  sub sp, sp, #160
  stp x19, x20, [sp, #0]
  stp x21, x22, [sp, #16]
  stp x23, x24, [sp, #32]
  stp x25, x26, [sp, #48]
  stp x27, x28, [sp, #64]
  stp x29, x30, [sp, #80]
  stp d8, d9, [sp, #96]
  stp d10, d11, [sp, #112]
  stp d12, d13, [sp, #128]
  stp d14, d15, [sp, #144]
  mov x9, sp
  str x9, [x0]
  mov sp, x1
  ldp x19, x20, [sp, #0]
  ldp x21, x22, [sp, #16]
  ldp x23, x24, [sp, #32]
  ldp x25, x26, [sp, #48]
  ldp x27, x28, [sp, #64]
  ldp x29, x30, [sp, #80]
  ldp d8, d9, [sp, #96]
  ldp d10, d11, [sp, #112]
  ldp d12, d13, [sp, #128]
  ldp d14, d15, [sp, #144]
  add sp, sp, #160
  ret
)"
#elif defined(__x86_64__)
    R"(
  pushq %rbp
  pushq %rbx
  pushq %r12
  pushq %r13
  pushq %r14
  pushq %r15
  movq %rsp, (%rdi)
  movq %rsi, %rsp
  popq %r15
  popq %r14
  popq %r13
  popq %r12
  popq %rbx
  popq %rbp
  ret
)"
#else
#error "no fiber switch for this CPU"
#endif
    ".text\n");

namespace hipemu {
struct Index { unsigned x = 0, y = 0, z = 0; };
inline Index thread_index, block_index;
inline dim3 grid_size, block_size;

[[noreturn]] inline void Fail(const char* what) {
  std::fprintf(stderr, "hipemu: %s (block %u,%u,%u thread %u)\n", what, block_index.x, block_index.y, block_index.z,
               thread_index.x);
  std::fflush(nullptr);
  std::_Exit(99);
}

constexpr int kLanes = 32, kMaxThreads = 1024;
constexpr size_t kStack = size_t(512) << 10;

// One cross-lane operation of one lane. The last lane to arrive runs `resolve` for the whole wave.
struct Op {
  const char* file;
  int line;
  void (*resolve)(Op* const* ops, uint32_t mask);
};

struct Wave {
  Op* ops[kLanes];
  int live, at_op, at_barrier;
};

struct Group {
  void* main = nullptr;
  void* sp[kMaxThreads];
  int ready[kMaxThreads];
  int head, tail, threads, live, at_barrier, current;
  Wave waves[kMaxThreads / kLanes];
  void (*body)(void*);
  void* body_arg;
  uint8_t* stacks = nullptr;

  void Push(int lane) { ready[tail++ % kMaxThreads] = lane; }

  // Leave the current lane for the next one that can run.
  void Next(void** save) {
    if (head == tail) {
      if (live) Fail("deadlock: lanes wait at different synchronization points");
      hipemu_switch(save, main);
      return;
    }
    const int lane = ready[head++ % kMaxThreads];
    if (save == &sp[lane]) {  // This lane released itself.
      current = lane;
      return;
    }
    current = lane;
    // HIP linearizes workgroups with x varying fastest. Residual panel kernels use y for the row.
    const auto i = unsigned(lane);
    if (block_size.y == 1 && block_size.z == 1) thread_index.x = i;
    else thread_index = {i % block_size.x, i / block_size.x % block_size.y, i / block_size.x / block_size.y};
    hipemu_switch(save, sp[lane]);
  }

  void Settle(int w) {
    Wave& wave = waves[w];
    if (wave.at_op && wave.at_op + wave.at_barrier == wave.live) {
      // Divergent lanes can wait at different operations. The hardware runs the earlier branch first.
      const Op* first = nullptr;
      if (wave.at_op == kLanes) {
        first = wave.ops[0];
        bool same = true;
        for (auto* op : wave.ops) same &= op->line == first->line && op->resolve == first->resolve;
        if (same) {
          Op* ops[kLanes];
          std::memcpy(ops, wave.ops, sizeof(ops));
          std::memset(wave.ops, 0, sizeof(wave.ops));
          wave.at_op = 0;
          for (int l = 0; l < kLanes; ++l) Push(w * kLanes + l);
          first->resolve(ops, 0xffffffffu);
          return;
        }
        first = nullptr;
      }
      for (auto* op : wave.ops) {
        if (!op) continue;
        if (first && op->line != first->line && std::strcmp(op->file, first->file)) Fail("divergent wave operations");
        if (!first || op->line < first->line) first = op;
      }
      uint32_t mask = 0;
      Op* ops[kLanes] = {};
      for (int l = 0; l < kLanes; ++l) {
        if (!wave.ops[l] || wave.ops[l]->line != first->line) continue;
        if (wave.ops[l]->resolve != first->resolve) Fail("two wave operations on one line");
        mask |= 1u << l;
        ops[l] = wave.ops[l];
        wave.ops[l] = nullptr;
        --wave.at_op;
        Push(w * kLanes + l);
      }
      first->resolve(ops, mask);
    }
    if (at_barrier && at_barrier == live) {
      at_barrier = 0;
      for (int i = 0; i < threads; ++i) {
        if (!waiting[i]) continue;
        waiting[i] = false;
        --waves[i / kLanes].at_barrier;
        Push(i);
      }
    }
  }
  bool waiting[kMaxThreads];

  void Wait(Op* op) {
    const int lane = current, w = lane / kLanes;
    waves[w].ops[lane % kLanes] = op;
    ++waves[w].at_op;
    Settle(w);
    Next(&sp[lane]);
  }
  void Barrier() {
    const int lane = current, w = lane / kLanes;
    waiting[lane] = true;
    ++waves[w].at_barrier;
    ++at_barrier;
    Settle(w);
    Next(&sp[lane]);
  }

  static void Entry();
  void Run(int n) {
    if (!stacks) {
      stacks = static_cast<uint8_t*>(mmap(nullptr, kMaxThreads * kStack, PROT_READ | PROT_WRITE,
                                          MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0));
      if (stacks == MAP_FAILED) Fail("no fiber stacks");
    }
    threads = live = n;
    head = tail = at_barrier = 0;
    for (int i = 0; i < n; ++i) {
      // Zero registers, then a return address into Entry.
      auto* top = reinterpret_cast<uintptr_t*>(stacks + (i + 1) * kStack - 64);
#if defined(__aarch64__)
      top -= 20;
      std::memset(top, 0, 160);
      top[11] = reinterpret_cast<uintptr_t>(&Entry);
#else
      *--top = 0;  // Keep the ABI alignment at the first call.
      *--top = reinterpret_cast<uintptr_t>(&Entry);
      top -= 6;
      std::memset(top, 0, 48);
#endif
      sp[i] = top;
      waiting[i] = false;
      Push(i);
    }
    for (int w = 0; w * kLanes < n; ++w) waves[w] = {{}, std::min(kLanes, n - w * kLanes), 0, 0};
    Next(&main);
  }
};
inline Group group;

inline void Group::Entry() {
  group.body(group.body_arg);
  const int lane = group.current, w = lane / kLanes;
  --group.live;
  --group.waves[w].live;
  group.Settle(w);
  void* unused;
  group.Next(&unused);
  Fail("a finished lane ran again");
}

inline void* dynamic_shared = nullptr;
inline void* DynamicShared() { return dynamic_shared; }

struct Config {
  dim3 grid, block;
  size_t shared;
  int peers = 1;
  Config(dim3 g, dim3 b, size_t dynamic = 0, hipStream_t = nullptr) : grid(g), block(b), shared(dynamic) {}
  Config WithPeers(int n) const {
    auto copy = *this;
    copy.peers = n;
    return copy;
  }
};

inline int Workers() {
  static const int n = [] {
    const char* text = std::getenv("HIPEMU_WORKERS");
    return text ? std::max(1, std::atoi(text)) : int(std::clamp(sysconf(_SC_NPROCESSORS_ONLN) / 2, 1L, 8L));
  }();
  return n;
}
inline uint64_t launches = 0;

// Device memory is a shared mapping, so forked workers can split one grid. They cannot change host memory, which is
// also true for a real kernel.
template <class F>
void Run(const Config& c, F&& body) {
  ++launches;
  const uint64_t blocks = uint64_t(c.grid.x) * c.grid.y * c.grid.z;
  const int threads = int(c.block.x * c.block.y * c.block.z);
  if (!blocks) return;
  if (threads < 1 || threads > kMaxThreads) Fail("unsupported workgroup");
  if (thread_index.x || group.live) Fail("nested launch");
  grid_size = c.grid;
  block_size = c.block;
  group.body_arg = const_cast<void*>(static_cast<const void*>(&body));
  group.body = [](void* f) { (*static_cast<std::remove_reference_t<F>*>(f))(); };
  std::vector<uint8_t> lds(c.shared + 16);
  dynamic_shared = reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(lds.data()) + 15) & ~uintptr_t(15));
  auto run = [&](uint64_t b) {
    block_index = {unsigned(b % c.grid.x), unsigned(b / c.grid.x % c.grid.y), unsigned(b / c.grid.x / c.grid.y)};
    group.Run(threads);
  };
  // A group of cooperating blocks can wait on one another through global memory.
  // Give each peer a process and issue one block at a time in grid order, even on a small grid.
  if (c.peers < 1 || blocks % c.peers) Fail("incomplete cooperative group");
  const int workers = c.peers > 1 ? c.peers : int(std::min<uint64_t>(Workers(), blocks * threads / 8192));
  if (workers < 2) {
    for (uint64_t b = 0; b < blocks; ++b) run(b);
  } else {
    static auto* next = static_cast<uint64_t*>(
        mmap(nullptr, sizeof(uint64_t), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0));
    *next = 0;
    const uint64_t step = c.peers > 1 ? 1 : std::max<uint64_t>(1, blocks / (workers * 16));
    std::fflush(nullptr);
    std::vector<pid_t> pids(workers);
    for (auto& pid : pids) {
      if ((pid = fork()) < 0) Fail("fork");
      if (pid) continue;
      for (uint64_t b; (b = __atomic_fetch_add(next, step, __ATOMIC_RELAXED)) < blocks;) {
        if (c.peers > 1) alarm(120);  // A failed peer must not leave the others spinning forever.
        for (uint64_t i = b; i < std::min(blocks, b + step); ++i) run(i);
      }
      std::fflush(nullptr);
      std::_Exit(0);
    }
    bool ok = true;
    for (auto pid : pids) {
      int status = 0;
      ok = waitpid(pid, &status, 0) == pid && WIFEXITED(status) && !WEXITSTATUS(status) && ok;
    }
    if (!ok) Fail("a worker failed");
  }
  block_index = thread_index = {};
}

// Device allocations end at an unmapped page. Any access past the last 256 bytes faults.
struct Allocation { void* map; size_t mapped; };
inline std::vector<std::pair<void*, Allocation>> allocations;
inline void* Allocate(size_t bytes) {
  const size_t page = size_t(sysconf(_SC_PAGESIZE)), used = (bytes + 255) & ~size_t(255);
  const size_t body = (used + page - 1) / page * page;
  auto* map = static_cast<uint8_t*>(mmap(nullptr, body + page, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0));
  if (map == MAP_FAILED) return nullptr;
  mprotect(map + body, page, PROT_NONE);
  auto* p = map + body - used;
  std::memset(p, 0xa5, used);  // Fresh device memory holds garbage.
  allocations.push_back({p, {map, body + page}});
  return p;
}
inline bool Free(void* p) {
  for (auto& a : allocations) {
    if (a.first != p) continue;
    munmap(a.second.map, a.second.mapped);
    a = allocations.back();
    allocations.pop_back();
    return true;
  }
  return !p;
}

// ---- Cross-lane operations ----
#define HIPEMU_SITE const char *file = __builtin_FILE(), int line = __builtin_LINE()

template <class T>
struct Shuffle : Op {
  T value, result;
  int from;  // Source lane, or -1 for zero.
  static void Resolve(Op* const* ops, uint32_t mask) {
    for (int l = 0; l < kLanes; ++l) {
      if (!(mask >> l & 1)) continue;
      auto* self = static_cast<Shuffle*>(ops[l]);
      const bool ok = self->from >= 0 && (mask >> self->from & 1);
      self->result = ok ? static_cast<Shuffle*>(ops[self->from])->value : T{};
    }
  }
};
template <class T>
T Permute(T value, int from, const char* file, int line) {
  Shuffle<T> op{{file, line, &Shuffle<T>::Resolve}, value, T{}, from};
  group.Wait(&op);
  return op.result;
}
inline int Lane() { return group.current % kLanes; }

template <class T>
T ShuffleXor(T v, int d, int = 32, HIPEMU_SITE) { return Permute(v, Lane() ^ d, file, line); }
template <class T>
T ShuffleDown(T v, int d, int width = 32, HIPEMU_SITE) {
  const int l = Lane();
  return Permute(v, l % width + d < width ? l + d : l, file, line);
}
template <class T>
T ShuffleUp(T v, int d, int width = 32, HIPEMU_SITE) {
  const int l = Lane();
  return Permute(v, l % width - d >= 0 ? l - d : l, file, line);
}
template <class T>
T ShuffleTo(T v, int from, int width = 32, HIPEMU_SITE) {
  return Permute(v, Lane() / width * width + (from & (width - 1)), file, line);
}
template <class T>
T ReadLane(T v, int from, HIPEMU_SITE) { return Permute(v, from & 31, file, line); }

struct Vote : Op {
  bool value;
  uint32_t result;
  static void Resolve(Op* const* ops, uint32_t mask) {
    uint32_t bits = 0;
    for (int l = 0; l < kLanes; ++l) if (mask >> l & 1) bits |= uint32_t(static_cast<Vote*>(ops[l])->value) << l;
    for (int l = 0; l < kLanes; ++l) if (mask >> l & 1) static_cast<Vote*>(ops[l])->result = bits;
  }
};
inline uint32_t Ballot(bool value, HIPEMU_SITE) {
  Vote op{{file, line, &Vote::Resolve}, value, 0};
  group.Wait(&op);
  return op.result;
}

template <class T>
struct First : Op {
  T value;
  static void Resolve(Op* const* ops, uint32_t mask) {
    const T v = static_cast<First*>(ops[__builtin_ctz(mask)])->value;
    for (int l = 0; l < kLanes; ++l) if (mask >> l & 1) static_cast<First*>(ops[l])->value = v;
  }
};
template <class T>
T ReadFirstLane(T v, HIPEMU_SITE) {
  First<T> op{{file, line, &First<T>::Resolve}, v};
  group.Wait(&op);
  return op.value;
}

// DPP16 controls of gfx11. A source outside the row or an inactive one reads zero (bound_ctrl).
inline int MoveDpp(int v, int control, int, int, bool, HIPEMU_SITE) {
  const int l = Lane(), row = l & ~15, i = l & 15, n = control & 15;
  int from = -1;
  if (control < 0x100) from = (l & ~3) | (control >> (2 * (l & 3)) & 3);
  else switch (control & 0x1f0) {
    case 0x100: from = i + n < 16 ? l + n : -1; break;
    case 0x110: from = i - n >= 0 ? l - n : -1; break;
    case 0x120: from = row | ((i - n) & 15); break;
    case 0x140: from = n ? (l & ~7) | (7 - (l & 7)) : row | (15 - i); break;
    case 0x150: from = row | n; break;
    case 0x160: from = l ^ n; break;
    default: Fail("unknown DPP control");
  }
  return Permute(v, from, file, line);
}
inline int PermLaneX16(int, int v, unsigned low, unsigned high, bool, bool, HIPEMU_SITE) {
  const int l = Lane(), i = l & 15;
  const int pick = int((i < 8 ? low >> (4 * i) : high >> (4 * (i - 8))) & 15);
  return Permute(v, ((l & 16) ^ 16) | pick, file, line);
}

inline void Sync() { group.Barrier(); }

// ---- WMMA: lane l of the lower half holds row l of A and B. Register j of lane l holds C[2j + l/16][l%16]. ----
using Float8 = float __attribute__((ext_vector_type(8)));
template <class Raw, float (*Convert)(uint16_t)>
struct Wmma : Op {
  Raw a, b;
  Float8 c;
  static void Resolve(Op* const* ops, uint32_t mask) {
    if (mask != 0xffffffffu) Fail("WMMA with inactive lanes");
    using Row = float __attribute__((ext_vector_type(16)));
    float fa[16][16];
    Row column[16];  // column[k][l] = B[l][k].
    for (int l = 0; l < 16; ++l) {
      uint16_t ra[16], rb[16];
      std::memcpy(ra, &static_cast<Wmma*>(ops[l])->a, 32);
      std::memcpy(rb, &static_cast<Wmma*>(ops[l])->b, 32);
      for (int k = 0; k < 16; ++k) fa[l][k] = Convert(ra[k]), column[k][l] = Convert(rb[k]);
    }
    for (int r = 0; r < 16; ++r) {
      Row sum;
      for (int l = 0; l < 16; ++l) sum[l] = static_cast<Wmma*>(ops[(r & 1) * 16 + l])->c[r / 2];
      for (int k = 0; k < 16; ++k) sum = __builtin_elementwise_fma(Row(fa[r][k]), column[k], sum);
      for (int l = 0; l < 16; ++l) static_cast<Wmma*>(ops[(r & 1) * 16 + l])->c[r / 2] = sum[l];
    }
  }
};
inline float FromBf16(uint16_t v) { return __builtin_bit_cast(float, uint32_t(v) << 16); }
inline float FromHalf(uint16_t v) { return float(__builtin_bit_cast(_Float16, v)); }
template <class Raw, float (*Convert)(uint16_t), class C>
C Multiply(Raw a, Raw b, C c, const char* file, int line) {
  using Operation = Wmma<Raw, Convert>;
  Operation op{{file, line, &Operation::Resolve}, a, b, __builtin_bit_cast(Float8, c)};
  group.Wait(&op);
  return __builtin_bit_cast(C, op.c);
}
template <class A, class C>
C WmmaBf16(A a, A b, C c, HIPEMU_SITE) { return Multiply<A, FromBf16>(a, b, c, file, line); }
template <class A, class C>
C WmmaF16(A a, A b, C c, HIPEMU_SITE) { return Multiply<A, FromHalf>(a, b, c, file, line); }

using Int8 = int __attribute__((ext_vector_type(8)));
struct WmmaInt : Op {
  uint8_t a[16], b[16];
  bool sign_a, sign_b;
  Int8 c;
  static void Resolve(Op* const* ops, uint32_t mask) {
    if (mask != 0xffffffffu) Fail("WMMA with inactive lanes");
    for (int l = 0; l < kLanes; ++l) {
      auto* self = static_cast<WmmaInt*>(ops[l]);
      const auto* b = static_cast<WmmaInt*>(ops[l % 16]);
      for (int j = 0; j < 8; ++j) {
        const auto* a = static_cast<WmmaInt*>(ops[2 * j + l / 16]);
        for (int k = 0; k < 16; ++k)
          self->c[j] += (a->sign_a ? int8_t(a->a[k]) : a->a[k]) * (b->sign_b ? int8_t(b->b[k]) : b->b[k]);
      }
    }
  }
};
template <class A, class C>
C WmmaI8(bool sign_a, A a, bool sign_b, A b, C c, bool, HIPEMU_SITE) {
  WmmaInt op{{file, line, &WmmaInt::Resolve}, {}, {}, sign_a, sign_b, __builtin_bit_cast(Int8, c)};
  std::memcpy(op.a, &a, 16);
  std::memcpy(op.b, &b, 16);
  group.Wait(&op);
  return __builtin_bit_cast(C, op.c);
}

// ---- Memory and single-lane instructions ----
struct Rsrc { const uint8_t* base; uint32_t stride, records; };
inline Rsrc MakeRsrc(const void* p, int stride, int records) {
  return {static_cast<const uint8_t*>(p), uint32_t(stride), uint32_t(records)};
}
inline short LoadIndexed(Rsrc r, int i) {
  short v = 0;
  if (uint32_t(i) < r.records) std::memcpy(&v, r.base + size_t(i) * r.stride, sizeof(v));
  return v;
}
using U2 = unsigned __attribute__((ext_vector_type(2)));
using U4 = unsigned __attribute__((ext_vector_type(4)));
template <class T>
T BufferLoad(Rsrc r, uint32_t voffset, uint32_t soffset, int) {
  // Raw buffers check each component. An address past the end reads zero.
  constexpr size_t part = std::min(sizeof(T), size_t(4));
  T out{};
  for (size_t i = 0; i < sizeof(T); i += part) {
    const uint64_t at = uint64_t(voffset) + soffset + i;
    if (at + part <= r.records) std::memcpy(reinterpret_cast<uint8_t*>(&out) + i, r.base + at, part);
  }
  return out;
}
template <class T>
void BufferStore(T v, Rsrc r, uint32_t voffset, uint32_t soffset, int) {
  const uint64_t at = uint64_t(voffset) + soffset;
  if (at + sizeof(T) <= r.records) std::memcpy(const_cast<uint8_t*>(r.base) + at, &v, sizeof(T));
}
inline uint32_t Perm(uint32_t high, uint32_t low, uint32_t select) {
  const uint64_t data = uint64_t(high) << 32 | low;
  uint32_t out = 0;
  for (int i = 0; i < 4; ++i) {
    const unsigned s = select >> (8 * i) & 255;
    unsigned byte = 255;
    if (s < 8) byte = unsigned(data >> (8 * s)) & 255;
    else if (s < 12) byte = (data >> (16 * (s - 8) + 15) & 1) ? 255 : 0;
    else if (s == 12) byte = 0;
    out |= byte << (8 * i);
  }
  return out;
}
inline uint32_t AlignBit(uint32_t high, uint32_t low, uint32_t n) {
  return uint32_t((uint64_t(high) << 32 | low) >> (n & 31));
}
inline uint32_t Lerp(uint32_t a, uint32_t b, uint32_t round) {
  uint32_t out = 0;
  for (int j = 0; j < 32; j += 8) out |= ((a >> j & 255) + (b >> j & 255) + (round >> j & 1)) / 2 << j;
  return out;
}
inline uint32_t Sad(uint32_t a, uint32_t b, uint32_t sum, int shift) {
  uint32_t total = 0;
  for (int j = 0; j < 32; j += 8) total += uint32_t(std::abs(int(a >> j & 255) - int(b >> j & 255)));
  return sum + (total << shift);
}
// RDNA3 adds the two products to the accumulator one after the other.
template <float (*Convert)(uint16_t), class P>
float Dot2(P a, P b, float c, bool) {
  uint16_t x[2], y[2];
  std::memcpy(x, &a, 4);
  std::memcpy(y, &b, 4);
  return std::fmaf(Convert(x[1]), Convert(y[1]), std::fmaf(Convert(x[0]), Convert(y[0]), c));
}
template <class T, class V>
T AtomicExchange(T* p, V v) { return __atomic_exchange_n(p, T(v), __ATOMIC_RELAXED); }
template <class T, class V>
T AtomicAdd(T* p, V v) { return __atomic_fetch_add(p, T(v), __ATOMIC_RELAXED); }
template <class T, class V>
T AtomicMax(T* p, V v) { return __atomic_fetch_max(p, T(v), __ATOMIC_RELAXED); }
}  // namespace hipemu
