#pragma once
#include "draft_loader.h"
#include "../../runtime/meminfo.h"
#include "../../switches.h"
#include "loader.h"
#include "vision.h"
#include "kernels/wave7.h"
#include "kernels/expert_scales.h"
#include <array>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <cmath>
#include <cstdio>
#include <deque>
#include <future>
#include <memory>
#include <new>
#include <optional>
#include <thread>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#ifdef __HIPCC__
#include "../../gfx1151/common.h"
#include "../../gfx1151/pinned_allocator.h"
#include "kernels/gdp.h"
#include "kernels/huffman_device.h"
#include "kernels/strand.h"
#include "kernels/g64.h"
#include "kernels/dense12.h"
#include "kernels/draft_sign_shortlist.h"
#include "kernels/native_prefill.h"
#include "kernels/sparse_decode.h"
#include "trunk_device.h"
#else
#include "trunk_pack.h"
#endif

namespace crucible::nemochonk {
class Buffer {
 public:
  Buffer() = default;
  explicit Buffer(size_t bytes) { Allocate(bytes); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void Allocate(size_t n) {
    Require(!ptr_ && n, "bad allocation request");
#ifdef __HIPCC__
    HIP_OK(hipMalloc(reinterpret_cast<void**>(&ptr_), n));
#else
    ptr_ = static_cast<uint8_t*>(::operator new(n, std::align_val_t{256}));
#endif
  }
  bool TryAllocate(size_t n) noexcept {
    if (ptr_ || !n) return false;
#ifdef __HIPCC__
    const hipError_t err = hipMalloc(reinterpret_cast<void**>(&ptr_), n);
    if (err != hipSuccess) {
      ptr_ = nullptr;
      (void)hipGetLastError();
      return false;
    }
    return ptr_ != nullptr;
#else
    ptr_ = static_cast<uint8_t*>(::operator new(n, std::align_val_t{256}, std::nothrow));
    return ptr_ != nullptr;
#endif
  }
  void Reset() {
    if (!ptr_) return;
#ifdef __HIPCC__
    HIP_OK(hipFree(ptr_));
#else
    ::operator delete(ptr_, std::align_val_t{256});
#endif
    ptr_ = nullptr;
  }
  ~Buffer() {
    if (!ptr_) return;
#ifdef __HIPCC__
    HIP_OK_CLEANUP(hipFree(ptr_));
#else
    ::operator delete(ptr_,std::align_val_t{256});
#endif
  }
  uint8_t* Data() const { return ptr_; }
  static void Upload(void* dst, const void* src, size_t bytes) {
#ifdef __HIPCC__
    HIP_OK(hipMemcpy(dst,src,bytes,hipMemcpyHostToDevice));
#else
    std::memcpy(dst,src,bytes);
#endif
  }
  static void UploadAsync(void* dst, const void* src, size_t bytes) {
#ifdef __HIPCC__
    HIP_OK(hipMemcpyAsync(dst,src,bytes,hipMemcpyHostToDevice,nullptr));
#else
    std::memcpy(dst,src,bytes);
#endif
  }
  static void Fetch(void* dst, const void* src, size_t bytes) {
#ifdef __HIPCC__
    HIP_OK(hipMemcpy(dst,src,bytes,hipMemcpyDeviceToHost));
#else
    std::memcpy(dst,src,bytes);
#endif
  }
  static void Copy(void* dst, const void* src, size_t bytes) {
#ifdef __HIPCC__
    HIP_OK(hipMemcpyAsync(dst,src,bytes,hipMemcpyDeviceToDevice,0));
#else
    std::memcpy(dst,src,bytes);
#endif
  }
  void Zero(size_t n) {
#ifdef __HIPCC__
    HIP_OK(hipMemsetAsync(ptr_,0,n,0));
#else
    std::memset(ptr_,0,n);
#endif
  }
 private:
  uint8_t* ptr_ = nullptr;
};

// Resolve both resident and streamed layers in exactly the same order.
template<class Lookup>
VisionLayerWeights VisionLayer(int layer, Lookup lookup) {
  const auto prefix = "vision_encoder.transformer.layers." + std::to_string(layer) + ".";
  return {lookup(prefix+"attention_norm.weight"), lookup(prefix+"ffn_norm.weight"),
          lookup(prefix+"attention.wq.weight"), lookup(prefix+"attention.wk.weight"),
          lookup(prefix+"attention.wv.weight"), lookup(prefix+"attention.wo.weight"),
          lookup(prefix+"feed_forward.w1.weight"), lookup(prefix+"feed_forward.w2.weight"),
          lookup(prefix+"feed_forward.w3.weight")};
}

// One producer owns each batch. Helpers persist for the image, including
// across the alternating four-matrix attention and three-matrix FFN reads.
class VisionIoPool {
 public:
  struct Read {
    const File* file;
    uint64_t offset;
    uint8_t* dst;
    size_t bytes;
    void operator()() const { file->Read(offset,dst,bytes); }
  };
  VisionIoPool() {
    try {
      for (size_t i=0;i<workers_.size();++i)
        workers_[i]=std::thread([this,i] { Worker(i); });
    } catch (...) {
      Stop();
      throw;
    }
  }
  ~VisionIoPool() { Stop(); }
  void Run(std::span<const Read> jobs) {
    if (jobs.empty()) return;
    Require(jobs.size()<=workers_.size()+1,"too many vision matrices");
    std::lock_guard run_lock(run_mu_);
    {
      std::lock_guard lock(mu_);
      batch_=jobs.subspan(1);
      remaining_=batch_.size();
      error_=nullptr;
      ++generation_;
    }
    start_.notify_all();
    std::exception_ptr error;
    try { jobs.front()(); } catch (...) { error=std::current_exception(); }
    // Even a failed foreground read must drain the other destinations.
    std::unique_lock lock(mu_);
    done_.wait(lock,[&] { return !remaining_; });
    batch_={};
    if (error) std::rethrow_exception(error);
    if (error_) std::rethrow_exception(error_);
  }
 private:
  static constexpr size_t kWorkers = wave16::fast_vision_pool ? 5 : 3;
  std::array<std::thread,kWorkers> workers_;
  std::mutex run_mu_, mu_;
  std::condition_variable start_,done_;
  std::span<const Read> batch_;
  size_t generation_=0, remaining_=0;
  bool stop_=false;
  std::exception_ptr error_;
  void Stop() {
    { std::lock_guard lock(mu_); stop_=true; }
    start_.notify_all();
    for (auto& worker:workers_) if (worker.joinable()) worker.join();
  }
  void Worker(size_t i) {
    size_t seen=0;
    std::unique_lock lock(mu_);
    for (;;) {
      start_.wait(lock,[&] { return stop_ || generation_!=seen; });
      if (stop_) return;
      seen=generation_;
      if (i>=batch_.size()) continue;
      const auto read=batch_[i];
      lock.unlock();
      std::exception_ptr error;
      try { read(); } catch (...) { error=std::current_exception(); }
      lock.lock();
      if (error && !error_) error_=error;
      if (!--remaining_) done_.notify_one();
    }
  }
};

// A text request never reads the image transformer. Retain the validated descriptors so a rename of
// the checkpoint cannot mix two models. Only the image encoder needs these bytes, one layer at a time.
class VisionStream {
  struct Slice { std::shared_ptr<const File> file; uint64_t offset, bytes; };
  std::unordered_map<std::string,Slice> slices_;
 public:
  static constexpr size_t kLayerBytes = sizeof(uint16_t) * size_t(kVisionHidden) *
      (2 + 4*kVisionHidden + 3*kVisionInner);
  // Only spend part of the removed GDP copy. Non-native builds continue
  // to resolve all layers from resident weights.
  static constexpr int kPrefix = wave7::shared_gdp && wave7::resident_vision ? 14 : 0;
  static bool Streamed(const std::string& key) {
    constexpr std::string_view prefix="vision_encoder.transformer.layers.";
    return key.starts_with(prefix) && std::stoi(key.substr(prefix.size()))>=kPrefix;
  }
  bool Active() const { return !slices_.empty(); }
  void Bind(const std::string& key, Tensor& t, const std::shared_ptr<File>& file, uint64_t offset) {
    if (!key.starts_with("vision_encoder.transformer.layers.")) return;
    Require(t.resident && t.dtype == "BF16" && offset <= file->size && t.Bytes() <= file->size-offset,
            "invalid vision layer slice");
    Require(slices_.emplace(key, Slice{file,offset,t.Bytes()}).second, "duplicate vision layer slice");
    t.resident = false;
  }
  // One request-scoped reader walks the exact validated slices, in layer
  // order and then file order. It never writes a slot or calls HIP. The
  // owner joins the future before releasing the VisionStream.
  std::future<uint64_t> ReadAhead(int first, int end) const {
    if (!wave13::vision_ahead || first>=end || !Active()) return {};
    return std::async(std::launch::async | std::launch::deferred,[this,first,end] {
      uint64_t bytes=0;
      for (int l=first;l<end;++l) {
        std::array<const Slice*,9> order{};
        size_t count=0;
        VisionLayer(l,[&](const std::string& name) -> const uint16_t* {
          order.at(count++)=&slices_.at(name);
          return nullptr;
        });
        std::sort(order.begin(),order.end(),[](auto* a,auto* b) { return a->offset<b->offset; });
        for (auto* s:order) {
          s->file->Advise(s->offset,s->bytes);
          bytes+=s->bytes;
        }
      }
      return bytes;
    });
  }
  // The mapped path reads directly into disjoint destinations. Up to six
  // striped matrix reads run concurrently. Norms are small and stay on this thread.
  VisionLayerWeights ReadPhase(int layer, bool ffn, std::span<uint8_t> host, uint8_t* device,
                               VisionIoPool* pool=nullptr) const {
    std::array<VisionIoPool::Read,6> jobs;
    std::array<std::future<void>,4> tasks;
    size_t count = 0;
    auto weights = VisionLayer(layer, [&](const std::string& name) -> const uint16_t* {
      const bool mlp = name.ends_with(".ffn_norm.weight") || name.find(".feed_forward.") != std::string::npos;
      if (mlp != ffn) return nullptr;
      const auto& s = slices_.at(name);
      Require(s.bytes <= host.size(), "vision phase workspace overflow");
      if (wave16::fast_vision_pool && pool && s.bytes >= (16u << 20) && count + 2 <= jobs.size()) {
        const size_t half = (s.bytes / 2u) & ~size_t(4095u);
        jobs[count++] = {s.file.get(), s.offset, host.data(), half};
        jobs[count++] = {s.file.get(), s.offset + half, host.data() + half, s.bytes - half};
      } else {
        const VisionIoPool::Read read{s.file.get(),s.offset,host.data(),s.bytes};
        if (s.bytes >= 1048576 && (pool ? count < jobs.size() : count < tasks.size())) {
          if (pool) jobs[count++]=read;
          else tasks[count++]=std::async(std::launch::async,read);
        } else read();
      }
      const auto* p = reinterpret_cast<const uint16_t*>(device);
      host = host.subspan(s.bytes);
      device += s.bytes;
      return p;
    });
    if (pool) pool->Run({jobs.data(),count});
    else for (size_t i = 0; i < count; ++i) tasks[i].get();
    return weights;
  }
  VisionLayerWeights Load(int layer, std::span<uint8_t> device, std::vector<uint8_t>& staging) const {
    // All producers and consumers use stream zero. The blocking upload orders the preceding layer's
    // last read before its storage is reused, and releases the host buffer for the next pread.
    return VisionLayer(layer, [&](const std::string& name) {
      const auto& s = slices_.at(name);
      Require(s.bytes <= device.size(), "vision layer workspace overflow");
      if (staging.size() < s.bytes) staging.resize(s.bytes);
      s.file->Read(s.offset,staging.data(),s.bytes);
      Buffer::Upload(device.data(),staging.data(),s.bytes);
      const auto* p = reinterpret_cast<const uint16_t*>(device.data());
      device = device.subspan(s.bytes);
      return p;
    });
  }
};

inline uint64_t Reservation(int context, bool exact = true, bool vision = false,
                            std::optional<trunk::NativePrefill> native_override = std::nullopt) {
  Require(context > 0 && context <= kNemoContext, "context outside 1..1048576");
  // Covers sizeof(Workspace) + kBank + gpu::kSnapshots, checked in forward.h.
  const uint64_t base = (exact ? kResident : kPackedResident) + kTables + kWorkspaceBudget + (256ULL<<20) + 262144 + 6440ULL*context;
  uint64_t total = vision ? base + kVisionResident + kVisionWorkspaceBytes : base;
#ifdef __HIPCC__
  const auto opt = trunk::ParseOption(SwitchText("CRUCIBLE_NEMO_TRUNK"), exact);
  const auto mode = native_override ? *native_override : opt.native_prefill;
  Require(!exact || mode == trunk::NativePrefill::kOff, "native prefill requires non-exact inference");
  if (!opt.dir.empty()) total = trunk::Reservation(total, trunk::Pack{});
  total += trunk::NativePrefillReservation(mode);
#else
  (void)native_override;
#endif
  return total;
}
// Admission at session creation covers only allocations after engine load.
// Unified dynamic paged KV pool shares physical pages across all 1..16 slots.
// Each additional slot holds O(1) GDP bank, eight verification states, draft
// anchor, prior logits, and a 64 KiB device page table (no static per-slot KV).
inline uint64_t AdditionalReservation(int context, int slots, bool resume, int cache_mib) {
  Require(context>0 && context<=kNemoContext && slots>=1 && slots<=kMaxSlots && cache_mib>=0,
          "invalid session memory plan");
  constexpr uint64_t mib=1ULL<<20;
  // Single-slot lookup also uses the packed pass. Each peer needs
  // 104.25 MiB beyond the previous four-row rollback bank.
  const uint64_t shared=(64 + (resume && slots>1 ? slots*32 : 0))*mib;
  // LookupIndex uses up to two 14-byte chains plus a four-byte token per
  // ring entry. Round up to a power of two and allow two bucket arrays.
  const uint64_t lookup=slots*(64ULL*context + mib);
  return cache_mib*mib + shared + lookup + uint64_t(slots-1)*(272*mib);
}
inline void CheckScales(const std::string& name, const uint8_t* src, size_t bytes) {
  if (name.ends_with(".qscale_weight")) {
    Require(bytes%4 == 0, "partial scale");
    for (size_t i = 0; i < bytes; i += 4) {
      uint32_t bits;
      std::memcpy(&bits,src+i,4);
      Require(bits && bits < 0x7f800000u && !(bits & 0x7fffffu), "expected positive power-of-two qscale");
    }
  } else if (name.ends_with(".weight_scale")) {
    Require(!std::memchr(src,255,bytes), "invalid UE8M0 scale");
  }
}

// Only unscaled, non-vision matrices reach this check. Embeddings need
// random access, and the four-tap filters feed the recurrent kernel.
inline bool LosslessProjection(std::string_view key, int width) {
  return key!="tok_embeddings" && (width==kWidth || width==1536 || width==kLatent);
}

#ifdef __HIPCC__
// Uninitialized pinned host staging buffer: avoids 256 MiB zero-fill on Stream() startup.
class NoFillPinnedBuffer {
 public:
  NoFillPinnedBuffer() = default;
  NoFillPinnedBuffer(const NoFillPinnedBuffer&) = delete;
  NoFillPinnedBuffer& operator=(const NoFillPinnedBuffer&) = delete;
  ~NoFillPinnedBuffer() {
    if (ptr_) HIP_OK_CLEANUP(hipHostFree(ptr_));
  }
  void resize(size_t n) {
    if (n <= cap_) return;
    if (ptr_) {
      HIP_OK(hipHostFree(ptr_));
      ptr_ = nullptr;
      cap_ = 0;
    }
    if (!n) return;
    if (hipHostMalloc(&ptr_, n) != hipSuccess) throw std::bad_alloc();
    cap_ = n;
  }
  uint8_t* data() const noexcept { return ptr_; }
 private:
  uint8_t* ptr_ = nullptr;
  size_t cap_ = 0;
};

// Pipelined event ring for kReadAhead staging slots: allows NVMe pread, CPU scale packing,
// and async SDMA uploads to overlap without overwriting in-flight pinned slots.
struct StreamSlotSync {
  std::array<hipEvent_t, kReadAhead> events{};
  std::array<bool, kReadAhead> pending{};
  StreamSlotSync() {
    for (auto& e : events) HIP_OK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
  }
  StreamSlotSync(const StreamSlotSync&) = delete;
  StreamSlotSync& operator=(const StreamSlotSync&) = delete;
  ~StreamSlotSync() {
    HIP_OK_CLEANUP(hipStreamSynchronize(nullptr));
    for (auto& e : events) if (e) HIP_OK_CLEANUP(hipEventDestroy(e));
  }
  void Wait(size_t slot) {
    if (pending[slot]) {
      HIP_OK(hipEventSynchronize(events[slot]));
      pending[slot] = false;
    }
  }
  void Record(size_t slot) {
    HIP_OK(hipEventRecord(events[slot], nullptr));
    pending[slot] = true;
  }
  void Drain() {
    HIP_OK(hipStreamSynchronize(nullptr));
    pending.fill(false);
  }
};

// Build these before allocating the expert arenas. The largest transient pair
// (the BF16 head and its host encoding) never overlaps the full resident model.
struct LosslessMatrix {
  Buffer words, rows, table, dense12;
  kernels::huffman::View view{};

  // Reuse the MXFP8 upload buffer for the exact BF16 router and the rejection counter.
  size_t PackRouter(Buffer& source) {
    using Row = kernels::dense12::Row;
    static_assert(kExperts < kDenseWidth && kWidth == kernels::dense12::kWidth);
    constexpr size_t bytes = sizeof(Row) * kExperts;
    if (!source.Data() || view.rows != kExperts || !dense12.TryAllocate(bytes)) return 0;
    auto* raw = reinterpret_cast<uint16_t*>(source.Data());
    auto* misses = reinterpret_cast<int*>(raw + kExperts * kWidth);
    HIP_OK(kernels::huffman::ExpandRows(view, 0, kExperts, raw, nullptr));
    HIP_OK(hipMemsetAsync(misses, 0, sizeof(int), nullptr));
    HIP_OK(kernels::dense12::PackDense12(raw, reinterpret_cast<Row*>(dense12.Data()), kExperts, misses));
    int bad;
    Buffer::Fetch(&bad, misses, sizeof(bad));
    if (bad) dense12.Reset();
    return bad ? 0 : bytes;
  }

  void Load(std::span<const uint16_t> raw) { Load(kernels::huffman::Pack(raw)); }
  void Load(const kernels::huffman::Packed& packed) {
    words.Allocate(packed.words.size()*sizeof(uint32_t));
    rows.Allocate(packed.rows.size()*sizeof(kernels::huffman::Row));
    table.Allocate(sizeof(packed.table));
    if constexpr (wave16::fast_boot_stream) {
      Buffer::UploadAsync(words.Data(),packed.words.data(),packed.words.size()*sizeof(uint32_t));
      Buffer::UploadAsync(rows.Data(),packed.rows.data(),packed.rows.size()*sizeof(kernels::huffman::Row));
      Buffer::UploadAsync(table.Data(),packed.table.data(),sizeof(packed.table));
      HIP_OK(hipStreamSynchronize(nullptr));
    } else {
      Buffer::Upload(words.Data(),packed.words.data(),packed.words.size()*sizeof(uint32_t));
      Buffer::Upload(rows.Data(),packed.rows.data(),packed.rows.size()*sizeof(kernels::huffman::Row));
      Buffer::Upload(table.Data(),packed.table.data(),sizeof(packed.table));
    }
    view = {reinterpret_cast<const uint32_t*>(words.Data()),
            reinterpret_cast<const kernels::huffman::Row*>(rows.Data()),
            reinterpret_cast<const uint32_t*>(table.Data()),unsigned(packed.words.size()),
            unsigned(packed.rows.size()),packed.escape_bits};
  }
};

// The copy of a target projection that decode passes read.
struct StrandMatrix {
  Buffer words, starts, table;
  kernels::strand::View view{};

  void Load(const kernels::strand::Packed& p) {
    const auto upload=[](Buffer& to,const auto& from) {
      to.Allocate(from.size()*sizeof(uint32_t));
      if constexpr (wave16::fast_boot_stream)
        Buffer::UploadAsync(to.Data(),from.data(),from.size()*sizeof(uint32_t));
      else
        Buffer::Upload(to.Data(),from.data(),from.size()*sizeof(uint32_t));
      return reinterpret_cast<const uint32_t*>(to.Data());
    };
    view={upload(words,p.words),upload(starts,p.starts),upload(table,p.table),p.n,p.k,p.mx};
    if constexpr (wave16::fast_boot_stream) HIP_OK(hipStreamSynchronize(nullptr));
  }
};

struct GroupedMatrix {
  Buffer packed;
  kernels::g64::Matrix view{};

  kernels::g64::Matrix Allocate(int n, int k, int bits=8) {
    const size_t count=size_t(n)*k, bytes=count*bits/8;
    packed.Allocate(bytes+count/(bits==8 ? 32 : 16));
    view={packed.Data(),reinterpret_cast<uint16_t*>(packed.Data()+bytes),n,k,
          bits==8 && k==kWidth && n!=kVocab && n%128==0,bits};
    return view;
  }
};

struct ScaledMatrix {
  Buffer packed;
  kernels::Mx8Matrix view{};

  void Load(const uint16_t* w, const float* scales, int n, int k, int* bad) {
    const size_t count = size_t(n)*k;
    packed.Allocate(count+count/32);
    const bool striped = k==kInner;
    HIP_OK(kernels::PackMx8(w,scales,packed.Data(),packed.Data()+count,n,k,bad,nullptr,striped));
    view = {packed.Data(),packed.Data()+count,n,k,striped};
  }
};
#endif

struct NativeOverlayBytes {
  uint64_t mx8_dsa = 0;
  uint64_t mx8_dense = 0;
  uint64_t mx8_shared = 0;
  uint64_t mx8_indexer = 0;
  uint64_t bf16_gdp = 0;
  uint64_t bf16_gdp_logits = 0;
  uint64_t bf16_routed = 0;
  uint64_t bf16_indexer = 0;
  uint64_t bf16_head = 0;
  uint64_t strands = 0;  // The second copy of all projections, for decode
  uint64_t Total() const noexcept {
    return mx8_dsa + mx8_dense + mx8_shared + mx8_indexer + bf16_gdp + bf16_gdp_logits +
           bf16_routed + bf16_indexer + bf16_head + strands;
  }
};

struct NemoCapacityError : std::runtime_error { using std::runtime_error::runtime_error; };
class Weights {
 public:
  explicit Weights(const std::string& root, int context, bool exact=true, bool vision=false,
                   const std::string& draft_overlay={},
                   const std::string& draft_overlay_sha256={}, bool raw_bf16=false,
                   std::optional<trunk::NativePrefill> native_prefill_override = std::nullopt,
                   bool load_native_head = false)
      : exact_(exact), vision_(vision), raw_bf16_(raw_bf16) {
    Require(!raw_bf16 || exact, "raw BF16 projections require exact mode");
    const char* trunk_spec = SwitchText("CRUCIBLE_NEMO_TRUNK");
#ifdef __HIPCC__
    const auto trunk_opt = trunk::ParseOption(trunk_spec, exact_);
    native_prefill_ = native_prefill_override ? *native_prefill_override : trunk_opt.native_prefill;
    Require(trunk_opt.dir.empty() && (exact_ || (trunk_opt.native_prefill == trunk::NativePrefill::kNative &&
                                                native_prefill_ == trunk::NativePrefill::kNative)),
            "Wave 4 requires native target weights");
    Require(!exact_ || (native_prefill_ == trunk::NativePrefill::kOff && !load_native_head),
            "native prefill overlay requires non-exact inference");
#else
    Require(!trunk_spec, "CRUCIBLE_NEMO_TRUNK requires a HIP build");
    Require(!native_prefill_override || *native_prefill_override == trunk::NativePrefill::kOff,
            "native prefill requires a HIP build");
    (void)load_native_head;
#endif
    ValidateParams(ReadText(root + "/params.json"));
    auto schema = Schema(vision_,raw_bf16_);
    auto index = ParseIndex(ReadText(root + "/consolidated.safetensors.index.json"),schema);
    // Reject incomplete downloads before reserving tens of GiB. Stream rechecks each header.
#ifdef __HIPCC__
    std::unordered_map<std::string,uint64_t> offsets;
#endif
    ShardFiles shards;
    std::array<uint64_t,4> sizes{};
    for (const auto& [key,t] : schema) sizes[index.at(key)] += t.Bytes();
    for (int i=0;i<4;++i) {
      auto file = std::make_shared<File>(root + "/" + Shard(i));
      auto header = file->Header();
      shards[i]=file;
      Require(file->size-8-header.size() == sizes[i], "incomplete shard");
      for (const auto& e : ParseNemoHeader(header,schema,sizes[i])) {
        Require(index.at(e.name) == i, "wrong shard");
#ifdef __HIPCC__
        auto& tensor = schema.at(e.name);
        const uint64_t offset = 8+header.size()+e.start;
        if (tensor.dtype != "U8") offsets.emplace(e.name,offset);
        if (vision_ && Native() && kChunk == 16384 && VisionStream::Streamed(e.name))
          vision_stream_.Bind(e.name,tensor,file,offset);
#endif
      }
    }
    // kResident already counts full BF16 weights plus .qscale_weight, so raw_bf16
    // (which keeps BF16 weights and drops .qscale_weight) is strictly bounded by it.
    const auto need = Reservation(context, exact_, vision_, native_prefill_override);
    DraftOverlay draft(exact_,schema,draft_overlay,draft_overlay_sha256);
    draft_overlay_sha256_ = draft.Sha256Hex();
#ifdef __HIPCC__
    size_t available = 0, total = 0;
    HIP_OK(hipMemGetInfo(&available,&total));
    if (available < need) throw NemoCapacityError("insufficient GPU memory for this context");
    // Optional Dense12 router views accelerate ProjectExact (exact/raw-BF16 paths) without
    // consuming extra UMA in fused-Strand native decode mode where routers already use Strands.
    pack_routers_ = wave18::dense12_lossless && (exact_ || raw_bf16_) &&
        available - need >= (kMoe + int(exact_)) * kExperts * sizeof(kernels::dense12::Row);
    if (!exact_ && (native_prefill_ != trunk::NativePrefill::kOff || load_native_head)) {
      PackNativePrefill(shards, schema, index, offsets, native_prefill_, load_native_head || Native());
    }
    if (exact_) PackProjections(root,schema,index,offsets);
    else PackDraft(shards,schema,index,offsets,draft);
#else
    Require(!draft.Loaded(), "draft overlay requires a HIP build");
    // Free pages do not count the page cache, which holds the checkpoint after a first run. Only Linux has meminfo.
    std::ifstream meminfo("/proc/meminfo");
    auto available = MemAvailableLessCmaFromMeminfo({std::istreambuf_iterator<char>(meminfo), {}});
    const long pages = sysconf(_SC_AVPHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    if (!available && pages > 0 && page > 0) available = uint64_t(pages)*uint64_t(page);
    Require(available.value_or(0) >= need, "insufficient host memory");
#endif
    Reserve(schema,index);
#ifdef __HIPCC__
    using Staging = std::conditional_t<wave16::fast_boot_stream, NoFillPinnedBuffer, PinnedVector<uint8_t>>;
    std::optional<StreamSlotSync> slot_sync;
    if constexpr (wave16::fast_boot_stream) slot_sync.emplace();
    auto* sync_ptr = slot_sync ? &*slot_sync : nullptr;
#else
    using Staging = std::vector<uint8_t>;
    NoSlotSync* sync_ptr = nullptr;
#endif
    // Keep the sequential draft overlay cursor and every HIP call on the
    // upload thread. The four readers can order and encode target scales.
    auto prepare=[this](const std::string& key,uint64_t offset,uint8_t* src,size_t size) -> size_t {
      if (wave8::load && !offset && CompactScales(key) && !key.starts_with("mtp_"))
        return kernels::expert_scales::StageMatrix(key.ends_with(".w2.weight_scale"),{src,size});
      return 0;
    };
    Stream<Staging>(root,schema,index,[&](const std::string& key, uint64_t offset, const uint8_t* src,
                                          size_t size, [[maybe_unused]] size_t ready) {
#ifdef __HIPCC__
      if (ready) return StoreScales(key,src,ready,wave16::fast_boot_stream);
      const uint8_t* trained = draft.Find(key,offset,size);
      if (trained) src = trained;
      if (CompactScales(key)) {
        Require(offset==0,"partial expert scale matrix");
        const auto words=kernels::expert_scales::PackMatrix(key.ends_with(".w2.weight_scale"),{src,size});
        StoreScales(key,words.data(),words.size()*sizeof(uint32_t),false);
        return;
      }
#endif
      CheckScales(key,src,size);
#ifdef __HIPCC__
      // The 256-byte arena alignment leaves room for these expanded scalars.
      if (key.ends_with(".A_log") || key.ends_with(".dt_bias") || key.ends_with("_logit")) {
        std::array<float,kernels::kGdpHeads> expanded;
        for (size_t j=0;j<size/sizeof(uint16_t);++j)
          expanded[j] = kernels::format::Expand(reinterpret_cast<const uint16_t*>(src)[j]);
        Buffer::Upload(address_.at(key),expanded.data(),size*2);
        return;
      }
      if constexpr (wave16::fast_boot_stream) {
        if (!trained) {
          Buffer::UploadAsync(address_.at(key) + offset,src,size);
          return;
        }
      }
#endif
      Buffer::Upload(address_.at(key) + offset,src,size);
    },kStage,prepare,&shards,sync_ptr);
    MakeTables();
#ifdef __HIPCC__
    draft.Finish();
    if (exact_) {
      kernels::linear::StripeW2<><<<dim3(kLatent/16,kExperts,kMoe+1),256>>>(
          reinterpret_cast<uint8_t* const*>(tables_.Data()));
      HIP_OK(hipGetLastError());
    } else ReorderW2();
    StackFilters();
#ifdef __GLIBC__
    // All packers and upload readers have retired. Release unused arena
    // pages once, outside the per-request path, including draft staging.
    if (wave14::trim_heap && Native()) (void)malloc_trim(0);
#endif
#endif
  }
  const uint16_t* Bf(const std::string& key) const {
    return reinterpret_cast<const uint16_t*>(address_.at(key));
  }
  const float* Float(const std::string& key) const {
    return reinterpret_cast<const float*>(address_.at(key));
  }
  const uint8_t* const* Experts(int group) const {
    return reinterpret_cast<const uint8_t* const*>(tables_.Data()) + group*4*kExperts;
  }
  bool HasVision() const noexcept { return vision_; }
  const VisionStream& ImageLayers() const { return vision_stream_; }
  bool RawBf16() const noexcept { return raw_bf16_; }
  const std::string& DraftOverlaySha256() const noexcept { return draft_overlay_sha256_; }
#ifdef __HIPCC__
  const LinJob* Trunk(const std::string& key) const { return trunk_.Find(key); }
  const std::string& TrunkDigest() const { return trunk_.Digest(); }
  trunk::NativePrefill NativePrefill() const noexcept { return native_prefill_; }
  bool Native() const noexcept { return native_prefill_ == trunk::NativePrefill::kNative; }
  const NativeOverlayBytes& NativeBytes() const noexcept { return native_bytes_; }
  bool HasMx8(const std::string& key) const { return scaled_.contains(key); }
  bool HasLossless(const std::string& key) const { return lossless_.contains(key); }
  kernels::Mx8Matrix Mx8(const std::string& key) const { return scaled_.at(key).view; }
  kernels::huffman::View Lossless(const std::string& key) const { return lossless_.at(key).view; }
  const kernels::dense12::Row* DenseRouter(const std::string& key) const {
    return reinterpret_cast<const kernels::dense12::Row*>(lossless_.at(key).dense12.Data());
  }
  // Only the native mode decodes from strands.
  kernels::strand::View Strands(const std::string& key) const {
    return Native() ? strands_.at(key).view : kernels::strand::View{};
  }
  kernels::GdpWeights Gdp(int layer) const { return gdp_[layer]; }
  bool Exact() const { return exact_; }
  kernels::g64::Matrix Q8(const std::string& key) const { return grouped_.at(key).view; }
#endif
 private:
  const bool exact_;
  const bool vision_;
  VisionStream vision_stream_;
  const bool raw_bf16_;
  std::string draft_overlay_sha256_;
#ifdef __HIPCC__
  trunk::Sidecar<Buffer> trunk_;
  using Offsets = std::unordered_map<std::string,uint64_t>;
  // Every target projection, including the readout, must already have a lossless representation.
  void PackDraft(const ShardFiles& shards, Layout& schema, const Index& index, const Offsets& offsets, DraftOverlay& draft) {
    Buffer source(kStage), scales(kStage/16), error(sizeof(int));
    std::vector<uint16_t> raw(kStage/2);
    std::vector<float> qs(kStage/64);
    error.Zero(sizeof(int));
    auto* bad=reinterpret_cast<int*>(error.Data());
    auto* w=reinterpret_cast<uint16_t*>(source.Data());
    auto read=[&](const std::string& name, size_t start, size_t bytes, void* dst) {
      shards.at(index.at(name))->Read(offsets.at(name)+start,dst,bytes);
      schema.at(name).resident=false;
    };
    for (const auto& [name,t]:schema) {
      if (!t.resident || t.dtype!="BF16" || t.shape.size()!=2 || t.shape[1]%64 ||
          !name.ends_with(".weight") || name=="tok_embeddings.weight" || schema::IsVisionTensor(name)) continue;
      const auto key=name.substr(0,name.size()-7);
      Require(key=="mtp_linear" || key.starts_with("mtp_layers."),"a target weight reached the draft packer");
      const auto scale=key+".qscale_weight";
      const int n=t.shape[0], k=t.shape[1];
      const int bits=n%32==0 && k%512==0 && !key.ends_with(".gate") ? 4 : 8;
      const auto dst=grouped_[key].Allocate(n,k,bits);
      const int step=int(raw.size()/k/64)*64;
      for (int i=0;i<n;i+=step) {
        const int rows=std::min(n-i,step);
        const size_t start=size_t(i)*k, count=size_t(rows)*k;
        auto* trained=draft.Find(name,start*2,count*2);
        if (trained) {
          schema.at(name).resident=false;
          if (schema.contains(scale)) schema.at(scale).resident=false;
          Buffer::Upload(w,trained,count*2);
        } else {
          read(name,start*2,count*2,raw.data());
          Buffer::Upload(w,raw.data(),count*2);
        }
        // The drafter file already supplies the learned BF16 values.
        if (!trained && schema.contains(scale)) {
          // Match the official projection before requantizing. The BF16
          // source already carries the exponent, not an unscaled FP8 code.
          read(scale,start/8,count/8,qs.data());
          Buffer::Upload(scales.Data(),qs.data(),count/8);
          HIP_OK(kernels::PrepareDense(w,reinterpret_cast<float*>(scales.Data()),count,bad,nullptr));
        }
        const size_t offset=start;
        if (dst.bits==8) {
          HIP_OK(kernels::g64::Pack<false>(w,{dst.values+offset,dst.scales+offset/64,rows,k,dst.panel},bad));
        } else {
          // Each slice starts at a panel boundary in both bit planes.
          auto* extra=dst.values+size_t(dst.n)*k/2+offset*(dst.bits-4)/8;
          HIP_OK(kernels::g64::PackLow(w,{dst.values+offset/2,dst.scales+offset/32,rows,k,false,dst.bits,0,dst.row_major},bad,extra));
        }
      }
    }
    int invalid;
    Buffer::Fetch(&invalid,bad,sizeof(invalid));
    Require(!invalid,"invalid projection weight or scale");
  }
  void LoadNativeBf16(const std::string& key, const kernels::huffman::Packed& rows, Buffer& source) {
    lossless_[key].Load(rows);
    if (pack_routers_ && key.ends_with(".gate"))
      native_bytes_.bf16_routed += lossless_[key].PackRouter(source);
    const uint64_t bytes = rows.words.size() * sizeof(uint32_t) +
                           rows.rows.size() * sizeof(kernels::huffman::Row) + sizeof(rows.table);
    if (key == "output") native_bytes_.bf16_head += bytes;
    else if (key.find(".indexer.") != std::string::npos) native_bytes_.bf16_indexer += bytes;
    else if (key.ends_with(".w_decay") || key.ends_with(".w_beta")) native_bytes_.bf16_gdp_logits += bytes;
    else if (key.find(".attention.") != std::string::npos) native_bytes_.bf16_gdp += bytes;
    else native_bytes_.bf16_routed += bytes;
  }
  void PackNativePrefill(const ShardFiles& shards, Layout& schema, const Index& index,
                         const Offsets& offsets, trunk::NativePrefill mode, bool load_head) {
    const auto start = std::chrono::steady_clock::now();
    const bool want_mx8 = trunk::NativePrefillNeedsMx8(mode);
    const bool want_bf16 = trunk::NativePrefillNeedsBf16(mode);
    const size_t max_count = size_t(kDenseWidth) * kWidth;
    Buffer source, scales, error;
    if (want_mx8) {
      source.Allocate(max_count * 2);
      scales.Allocate(max_count / 8);
      error.Allocate(sizeof(int));
      error.Zero(sizeof(int));
    }
    auto read = [&](const std::string& name, void* dst) {
      const auto& t = schema.at(name);
      const auto& file=*shards.at(index.at(name));
      if (wave11::ready_first && t.Bytes()>=kReadAhead*kStage)
        ReadStripes(file,offsets.at(name),dst,t.Bytes());
      else file.Read(offsets.at(name),dst,t.Bytes());
    };
    // The encoders take most of this time. Read and encode on all cores, and upload from this thread. Prompt passes read
    // MXFP8 or Huffman rows, decode passes read strands. The head has no strands.
    struct Encoded {
      std::unique_ptr<uint16_t[]> raw;
      std::unique_ptr<float[]> scales;
      size_t count=0;
      kernels::huffman::Packed rows;
      kernels::strand::Packed strands;
    };
    std::deque<std::pair<std::string, std::future<Encoded>>> encoding;
    const auto store = [&] {
      const auto it=wave11::ready_first ? NextEncoding(encoding) : encoding.begin();
      const auto key=std::move(it->first);
      const auto e=it->second.get();
      encoding.erase(it);
      const auto& shape = schema.at(key + ".weight").shape;
      if (e.scales) {
        const size_t count = e.count;
        if constexpr (wave16::fast_boot_stream) {
          Buffer::UploadAsync(source.Data(), e.raw.get(), count * sizeof(uint16_t));
          Buffer::UploadAsync(scales.Data(), e.scales.get(), count / 32 * sizeof(float));
          scaled_[key].Load(reinterpret_cast<uint16_t*>(source.Data()), reinterpret_cast<float*>(scales.Data()),
                            int(shape[0]), int(shape[1]), reinterpret_cast<int*>(error.Data()));
          HIP_OK(hipStreamSynchronize(nullptr));
        } else {
          Buffer::Upload(source.Data(), e.raw.get(), count * sizeof(uint16_t));
          Buffer::Upload(scales.Data(), e.scales.get(), count / 32 * sizeof(float));
          scaled_[key].Load(reinterpret_cast<uint16_t*>(source.Data()), reinterpret_cast<float*>(scales.Data()),
                            int(shape[0]), int(shape[1]), reinterpret_cast<int*>(error.Data()));
        }
        const uint64_t bytes = count + count / 32;
        if (key.find(".indexer.") != std::string::npos) native_bytes_.mx8_indexer += bytes;
        else if (key.find(".attention.") != std::string::npos) native_bytes_.mx8_dsa += bytes;
        else if (key.find(".shared_experts.") != std::string::npos) native_bytes_.mx8_shared += bytes;
        else native_bytes_.mx8_dense += bytes;
      } else if (!e.rows.rows.empty()) {
        LoadNativeBf16(key, e.rows, source);
      }
      if (e.strands.n) {
        strands_[key].Load(e.strands);
        native_bytes_.strands += e.strands.Bytes();
      }
    };
    const size_t cores = std::clamp(std::thread::hardware_concurrency(), 1u, 16u);
    // Give the head a full queue of slack, then issue adjacent payloads
    // together. Only the uploader retires futures and updates HIP state.
    std::vector<const std::string*> order;
    for (const auto& [name,t]:schema)
      if (t.dtype=="BF16" && t.shape.size()==2 && name.ends_with(".weight") && !schema::IsVisionTensor(name))
        order.push_back(&name);
    if constexpr (wave12::shard_order) {
      std::sort(order.begin(),order.end(),[&](const auto* a,const auto* b) {
        return std::pair(index.at(*a),offsets.at(*a)) < std::pair(index.at(*b),offsets.at(*b));
      });
    }
    if constexpr (wave11::ready_first) {
      auto head=std::find_if(order.begin(),order.end(),[](auto* name){ return *name=="output.weight"; });
      if (head!=order.end()) std::rotate(order.begin(),head,head+1);
    }
    for (const auto* item:order) {
      const auto& name=*item;
      auto& t=schema.at(name);
      const auto key = name.substr(0, name.size() - 7);
      const bool is_head = (key == "output");
      if (!key.starts_with("layers.") && !(load_head && is_head)) continue;
      const auto scale = key + ".qscale_weight";
      const bool mx = schema.contains(scale);
      const unsigned k = unsigned(t.shape[1]);
      if (mx ? !want_mx8 : !(want_bf16 && LosslessProjection(key, int(k))) && !(load_head && is_head)) continue;
      const size_t count = size_t(t.shape[0]) * k;
      const bool strands = Native() && !is_head;
      // Only unscaled GDP Q/K/V and gate have both a 3072-wide input and
      // the matching full-panel expansion. DSA Q/K/V are scaled MXFP8.
      const bool single = wave7::shared_gdp && strands && !mx && k==3072 && t.shape[0]%128==0 &&
          (key.ends_with(".attention.wq") || key.ends_with(".attention.wk") ||
           key.ends_with(".attention.wv") || key.ends_with(".attention.wo_gate"));
      encoding.emplace_back(key, std::async(std::launch::async, [&read, name, scale, count, k, mx, strands, single] {
        Encoded e;
        const unsigned jobs = unsigned(std::clamp<size_t>(count >> 23, 1, 16));  // The head has 96 times 8M weights.
        if (mx) {
          // A checked read fills each allocation completely. The raw BF16
          // and scales survive the const encoder until the uploader retires it.
          e.count=count;
          e.raw=wave13::overwrite_mx8 ? std::make_unique_for_overwrite<uint16_t[]>(count)
                                      : std::make_unique<uint16_t[]>(count);
          e.scales=wave13::overwrite_mx8 ? std::make_unique_for_overwrite<float[]>(count/32)
                                         : std::make_unique<float[]>(count/32);
          read(name,e.raw.get());
          read(scale,e.scales.get());
          if (!strands) return e;
          const std::span<const uint16_t> raw(e.raw.get(),count);
          const std::span<const float> qs(e.scales.get(),count/32);
          if constexpr (wave12::pack_mx8) e.strands=kernels::strand::PackMx8(raw,qs,k,jobs);
          else {
            std::vector<uint16_t> values(raw.begin(),raw.end());
            kernels::strand::RoundMx8(values,qs);
            e.strands=kernels::strand::Pack(values,k,true,jobs);
          }
        } else {
          // A complete, checked pread initializes every byte before packing.
          auto raw=std::make_unique_for_overwrite<uint16_t[]>(count);
          read(name,raw.get());
          const std::span<const uint16_t> input(raw.get(),count);
          if (!single) e.rows = kernels::huffman::Pack(input, jobs);
          if (strands) e.strands = kernels::strand::Pack(input, k, false, jobs);
        }
        return e;
      }));
      if (Native()) {
        t.resident = false;
        if (mx) schema.at(scale).resident = false;
      }
      if (encoding.size() >= cores) store();
    }
    while (!encoding.empty()) store();
#ifdef __GLIBC__
    // Return the worker arenas before streaming the routed expert shards.
    if (wave15::compact_codes && wave14::trim_heap && Native()) (void)malloc_trim(0);
#endif
    if (want_mx8) {
      int bad = 0;
      Buffer::Fetch(&bad, error.Data(), sizeof(bad));
      Require(!bad, "invalid native prefill MXFP8 weight or scale");
    }
    if (Native()) std::fprintf(stderr, "nemochonk: native target weights, %.1f MB encoded without loss in %.1f s\n",
                               native_bytes_.Total() / 1e6,
                               std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  }
  void PackProjections(const std::string& root, Layout& schema, const Index& index,
                       const std::unordered_map<std::string,uint64_t>& offsets) {
    const size_t max_count = size_t(kDenseWidth)*kWidth;
    Buffer source(max_count*2), scales(max_count/8), error(sizeof(int));
    error.Zero(sizeof(int));
    auto read = [&](const std::string& name, void* dst) {
      auto& t = schema.at(name);
      File file(root+"/"+Shard(index.at(name)));
      file.Read(offsets.at(name),dst,t.Bytes());
      t.resident = false;  // Stream still checks the header, but skips this payload.
    };
    for (const auto& [name,t] : schema) {
      if (!t.resident || t.dtype!="BF16" || t.shape.size()!=2 || !name.ends_with(".weight") ||
          schema::IsVisionTensor(name)) continue;
      const auto key = name.substr(0,name.size()-7);
      const auto scale = key+".qscale_weight";
      const int n = t.shape[0], k = t.shape[1];
      if (schema.contains(scale)) {
        // The BF16 oracle streams the original matrix into the regular arena.
        if (raw_bf16_) continue;
        std::vector<uint16_t> raw(size_t(n)*k);
        std::vector<float> qs(raw.size()/32);
        read(name,raw.data());
        read(scale,qs.data());
        Buffer::Upload(source.Data(),raw.data(),t.Bytes());
        Buffer::Upload(scales.Data(),qs.data(),qs.size()*sizeof(float));
        scaled_[key].Load(reinterpret_cast<uint16_t*>(source.Data()),reinterpret_cast<float*>(scales.Data()),
                          n,k,reinterpret_cast<int*>(error.Data()));
      } else if (LosslessProjection(key,k)) {
        std::vector<uint16_t> raw(size_t(n)*k);
        read(name,raw.data());
        lossless_[key].Load(raw);
        if (pack_routers_ && key.ends_with(".gate")) lossless_[key].PackRouter(source);
      }
    }
    int bad;
    Buffer::Fetch(&bad,error.Data(),sizeof(bad));
    Require(!bad,"invalid MXFP8 weight or scale");
  }
  void StackFilters() {
    filters_.Allocate(kGdp*kernels::kGdpChannels*4*sizeof(uint16_t));
    auto* dst = reinterpret_cast<uint16_t*>(filters_.Data());
    int layer = 0;
    for (size_t i=0;i<kPattern.size();++i) if (kPattern[i]=='M') {
      auto p = "layers."+std::to_string(i)+".attention.";
      gdp_[layer++] = {dst,Bf(p+"o_norm.weight"),Float(p+"decay.A_log"),Float(p+"decay.dt_bias")};
      for (auto [part,count] : {std::pair{"q",3072},{"k",9216},{"v",4608}}) {
        Buffer::Copy(dst,Bf(p+part+"_conv1d.weight"),count*4*sizeof(uint16_t));
        dst += count*4;
      }
    }
  }
  // Decode skips zero inputs, which needs W2 by columns. Reorder it in place.
  // The scratch copy holds a few experts and is free again after the load.
  void ReorderW2() {
    constexpr int batch=32;
    static_assert(kExperts%batch==0);
    Buffer work(size_t(batch)*kernels::w2::kBytes);
    auto* planes=reinterpret_cast<uint8_t* const*>(tables_.Data());
    for (int group=0;group<=kMoe;++group)
      for (int i=0;i<kExperts;i+=batch)
        HIP_OK(kernels::sparse::Reorder(planes,(group*4+2)*kExperts+i,batch,work.Data(),nullptr));
    HIP_OK(hipDeviceSynchronize());
  }

  // The number of escape words depends on the matrix. Grow the scale
  // storage in slabs instead of scanning the checkpoint twice or making
  // one device allocation per expert. No matrix crosses a slab boundary.
  void StoreScales(const std::string& key, const void* words, size_t size, bool async = false) {
    constexpr size_t slab=8<<20;
    const auto bytes=Aligned(size);
    Require(bytes<=slab,"oversized scale matrix");
    if (bytes>scale_free_) {
      scale_slabs_.emplace_back(slab);
      scale_free_=slab;
    }
    scale_free_-=bytes;
    auto* dest=scale_slabs_.back().Data()+scale_free_;
    if (async) Buffer::UploadAsync(dest,words,size);
    else Buffer::Upload(dest,words,size);
    address_.emplace(key,dest);
  }
  std::deque<Buffer> scale_slabs_;
  size_t scale_free_=0;
  std::unordered_map<std::string,GroupedMatrix> grouped_;
  Buffer filters_;
  std::array<kernels::GdpWeights,kGdp> gdp_;
  std::unordered_map<std::string,ScaledMatrix> scaled_;
  bool pack_routers_ = false;
  std::unordered_map<std::string,LosslessMatrix> lossless_;
  std::unordered_map<std::string,StrandMatrix> strands_;
  trunk::NativePrefill native_prefill_ = trunk::NativePrefill::kOff;
  NativeOverlayBytes native_bytes_{};
#endif
  bool CompactScales([[maybe_unused]] const std::string& key) const {
#ifdef __HIPCC__
    return !exact_ && key.ends_with(".weight_scale");
#else
    return false;
#endif
  }
  void Reserve(const Layout& schema, const Index& index) {
    std::array<uint64_t,4> sizes{};
    for (const auto& [key,t] : schema)
      if (t.resident && !CompactScales(key)) sizes[index.at(key)] += Aligned(t.Bytes());
    for (int i=0; i<4; ++i) arenas_[i].Allocate(sizes[i]);
    for (const auto& [key,t] : schema) {
      if (!t.resident || CompactScales(key)) continue;
      auto i = index.at(key);
      sizes[i] -= Aligned(t.Bytes());
      address_.emplace(key,arenas_[i].Data()+sizes[i]);
    }
  }
  void MakeTables() {
    std::vector<const uint8_t*> pointers;
    auto group = [&](const std::string& prefix) {
      for (const auto* name : {".w1.weight",".w1.weight_scale",".w2.weight",".w2.weight_scale"})
        for (int i=0;i<kExperts;++i)
          pointers.push_back(address_.at(prefix + ".experts." + std::to_string(i) + name));
    };
    for (size_t i=1;i<kPattern.size();++i)
      if (kPattern[i]=='E') group("layers." + std::to_string(i-1));
    group("mtp_layers.0");
    Require(pointers.size()*sizeof(void*) == kTables,"incorrect expert layout");
    tables_.Allocate(kTables);
    Buffer::Upload(tables_.Data(),pointers.data(),kTables);
  }
  std::array<Buffer,4> arenas_;
  std::unordered_map<std::string,uint8_t*> address_;
  Buffer tables_;
};

// Resolve names only while loading. The forward pass uses the same typed
// schedule on CPU and GPU, with device views for the packed projections.
using BfWeight = const uint16_t*;
#ifdef __HIPCC__
using WideLogits = const float*;
using Quantized = kernels::g64::Matrix;
struct Scaled {
  kernels::Mx8Matrix mx;
  Quantized q8;
  int n;
  BfWeight raw=nullptr;
  int k=0;
  const LinJob* sidecar=nullptr;
  kernels::strand::View strands{};
};
struct Lossless : kernels::huffman::View {
  kernels::strand::View strands{};
  const kernels::dense12::Row* router = nullptr;
};

namespace kernels::huffman {
// ProjectLossless passes the derived view. Preserve Huffman for larger batches and rejected rows.
inline hipError_t ProjectExact(Lossless view, const float* x, float* y, int rows, int n, int k,
                               uint16_t* scratch, size_t capacity, hipStream_t stream) {
  if (wave18::dense12_lossless && view.router && rows == 1 && n == kExperts && k == kWidth)
    return dense12::LaunchDense12Gemv(view.router, x, y, n, stream);
  return ProjectExact(static_cast<View>(view), x, y, rows, n, k, scratch, capacity, stream);
}
}  // namespace kernels::huffman
struct Plain { Lossless lossless; Quantized q8; const LinJob* sidecar=nullptr; };
#else
using WideLogits = BfWeight;
using Plain = BfWeight;
struct Scaled { BfWeight weight; const float* scales; int n,k; };
using Lossless = BfWeight;
#endif
struct WideWeights { WideLogits read; BfWeight norm; };
struct DenseWeights { Scaled w1,w2; };
struct ExpertWeights {
  Plain gate,down;
  BfWeight norm;
  Plain up;
  const float* bias;
  const uint8_t* const* table;
  DenseWeights shared;
  int moe_index = -1;
};
struct RecurrentWeights {
  Lossless q,k,v,gate,decay,beta;
  Plain out;
#ifdef __HIPCC__
  kernels::GdpWeights params;
  Quantized input,logits;
  trunk::GdpInput sidecar{};
#else
  BfWeight qc,kc,vc,log,bias,norm;
#endif
};
struct AttentionWeights {
  Scaled q,k,v,iq,out;
  Plain ik,iw;
  BfWeight q_norm,q_bias,k_norm,k_bias;
};
struct LayerWeights {
  WideWeights first,shortcut;
  WideLogits write,retention;
  RecurrentWeights recurrent;
  AttentionWeights attention;
  ExpertWeights experts;
  DenseWeights dense;
  int index;
};

struct WeightPlan {
  explicit WeightPlan(const Weights& w) : w_(w) {
    int gdp=0, dsa=0, moe=0;
    for (size_t i=0;i<layers.size();++i) {
      auto& l = layers[i];
      const char kind = kPattern[i];
      const auto p = "layers."+std::to_string(kind=='E' ? i-1 : i)+".";
      const auto branch = p+(kind=='E' || kind=='-' ? "ffn" : "attention");
      const auto conn = branch+"_connection.";
      l.first = {Logits(conn+"reader.read_logit"),w.Bf(branch+"_norm.weight")};
      if (i+1<layers.size() && kPattern[i+1]=='E')
        l.shortcut = {Logits(p+"shortcut_moe_reader.read_logit"),w.Bf(p+"shortcut_moe_pre_norm.weight")};
      l.write = Logits(conn+"writer.write_logit");
      l.retention = Logits(conn+"writer.discount.retention_logit");
      switch (kind) {
        case 'M': l.index=gdp++; l.recurrent=GdpLayer(p+"attention.",l.index); break;
        case '*': l.index=dsa++; l.attention=Attention(p+"attention."); break;
        case '-': l.dense=Dense(p+"ffn.ffn.",kDenseWidth); break;
        case 'E': l.experts=Experts(p,moe++); break;
      }
    }
    readout = {Logits("wide_residual_readout.read_logit"),w.Bf("norm.weight")};
    embedding = w.Bf("tok_embeddings.weight");
#ifdef __HIPCC__
    if (!w.Exact()) {
      target_head=Packed("output");
      target_tail=Packed("output_tail");
      if (w.HasLossless("output")) head=View("output");
    } else head=View("output");
#else
    head=View("output");
#endif
    input = Mx("mtp_linear",kWidth,2*kWidth);
    embed_norm = w.Bf("mtp_norm_e.weight");
    hidden_norm = w.Bf("mtp_norm_h.weight");
    final_norm = w.Bf("mtp_norm.weight");
    const std::string p = "mtp_layers.0.";
    shortcut_norm = w.Bf(p+"shortcut_moe_pre_norm.weight");
    attention_norm = w.Bf(p+"attention_norm.weight");
    ffn_norm = w.Bf(p+"ffn_norm.weight");
    draft_attention = Attention(p+"attention.");
    draft_experts = Experts(p,kMoe);
    if (w.HasVision()) {
      vision.loaded = true;
      vision.patch_conv = w.Bf("vision_encoder.patch_conv.weight");
      vision.ln_pre = w.Bf("vision_encoder.ln_pre.weight");
      vision.pre_mm_projector_norm = w.Bf("pre_mm_projector_norm.weight");
      vision.patch_merger = w.Bf("patch_merger.merging_layer.weight");
      vision.adapter_w_in = w.Bf("vision_language_adapter.w_in.weight");
      vision.adapter_w_out = w.Bf("vision_language_adapter.w_out.weight");
      const int resident = w.ImageLayers().Active() ? VisionStream::kPrefix : kVisionLayers;
      for (int i = 0; i < resident; ++i)
        vision.layers[i] = VisionLayer(i, [&](const std::string& key) { return w.Bf(key); });
    }
  }
  std::array<LayerWeights,kPattern.size()> layers{};
  WideWeights readout;
  BfWeight embedding,embed_norm,hidden_norm,final_norm,shortcut_norm,attention_norm,ffn_norm;
  Lossless head{};
#ifdef __HIPCC__
  Quantized target_head{},target_tail{};
  mutable Buffer draft_sign;
  mutable bool draft_sign_ready = false;
#endif
  Scaled input;
  AttentionWeights draft_attention;
  ExpertWeights draft_experts;
  VisionWeightsPlan vision;
 private:
  WideLogits Logits(const std::string& key) const {
#ifdef __HIPCC__
    return w_.Float(key);
#else
    return w_.Bf(key);
#endif
  }
  Lossless View(const std::string& key, [[maybe_unused]] bool gdp_input=false) const {
#ifdef __HIPCC__
    if (gdp_input && w_.Native() && !w_.HasLossless(key)) {
      const auto v=w_.Strands(key);
      Require(wave7::shared_gdp && v.words && v.k==3072 && !v.mx && !(v.n%128),"missing native GDP projection");
      return Lossless{{},v};
    }
    return Lossless{w_.Lossless(key),key=="output" ? kernels::strand::View{} : w_.Strands(key),
                    wave18::dense12_lossless && key.ends_with(".gate") ? w_.DenseRouter(key) : nullptr};
#else
    return w_.Bf(key+".weight");
#endif
  }
#ifdef __HIPCC__
  // The native mode reads each target projection from its checkpoint values. A missing one is an error, not a fallback.
  bool NativeOnly(const std::string& key) const { return w_.Native() && !key.starts_with("mtp"); }
  Quantized Packed(const std::string& key) const { return NativeOnly(key) ? Quantized{} : w_.Q8(key); }
#endif
  Scaled Mx(const std::string& key, int n, int k=kWidth) const {
#ifdef __HIPCC__
    if (w_.RawBf16()) return {{},{},n,w_.Bf(key+".weight"),k};
    const auto mx = NativeOnly(key) || w_.HasMx8(key) ? w_.Mx8(key) : kernels::Mx8Matrix{};
    if (auto* job=w_.Trunk(key)) return {mx,{},n,nullptr,0,job};
    if (w_.Exact()) return {w_.Mx8(key),{},n};
    return {mx,Packed(key),n,nullptr,0,nullptr,NativeOnly(key) ? w_.Strands(key) : kernels::strand::View{}};
#else
    return {w_.Bf(key+".weight"),w_.RawBf16() ? nullptr : w_.Float(key+".qscale_weight"),n,k};
#endif
  }
  Plain Projection(const std::string& key) const {
#ifdef __HIPCC__
    const auto ll = NativeOnly(key) || w_.HasLossless(key) ? View(key) : Lossless{};
    if (auto* job=w_.Trunk(key)) return {ll,{},job};
    if (!w_.Exact()) return {ll,Packed(key)};
    return {View(key),{}};
#else
    return w_.Bf(key+".weight");
#endif
  }
  DenseWeights Dense(const std::string& p, int inner) const {
    return {Mx(p+"w1",inner),Mx(p+"w2",kWidth,inner)};
  }
  ExpertWeights Experts(const std::string& p, int index) const {
    return {Projection(p+"gate"),Projection(p+"routed_expert_down_proj"),
            w_.Bf(p+"routed_expert_norm.weight"),Projection(p+"routed_expert_up_proj"),
            w_.Float(p+"router_biases"),w_.Experts(index),Dense(p+"shared_experts.",kInner),
            index};
  }
  RecurrentWeights GdpLayer(const std::string& p, int index) const {
#ifdef __HIPCC__
    const bool has_ll = w_.Native() || w_.HasLossless(p+"wq");
    const Lossless lq = has_ll ? View(p+"wq",true) : Lossless{};
    const Lossless lk = has_ll ? View(p+"wk",true) : Lossless{};
    const Lossless lv = has_ll ? View(p+"wv",true) : Lossless{};
    const Lossless lg = has_ll ? View(p+"wo_gate",true) : Lossless{};
    const Lossless ld = has_ll ? View(p+"w_decay") : Lossless{};
    const Lossless lb = has_ll ? View(p+"w_beta") : Lossless{};
    if (auto* q=w_.Trunk(p+"wq")) {
      trunk::GdpInput input{q,w_.Trunk(p+"wk"),w_.Trunk(p+"wv"),w_.Trunk(p+"wo_gate")};
      Require(input.k && input.v && input.gate,"incomplete GDP input");
      return {lq,lk,lv,lg,ld,lb,Projection(p+"wo"),w_.Gdp(index),{},w_.Q8(p+"logits"),input};
    }
    if (!w_.Exact()) return {lq,lk,lv,lg,ld,lb,Projection(p+"wo"),w_.Gdp(index),
                              Packed(p+"input"),Packed(p+"logits")};
#endif
    return {View(p+"wq"),View(p+"wk"),View(p+"wv"),View(p+"wo_gate"),
            View(p+"w_decay"),View(p+"w_beta"),Projection(p+"wo"),
#ifdef __HIPCC__
            w_.Gdp(index),{},{}};
#else
            w_.Bf(p+"q_conv1d.weight"),w_.Bf(p+"k_conv1d.weight"),w_.Bf(p+"v_conv1d.weight"),
            w_.Bf(p+"decay.A_log"),w_.Bf(p+"decay.dt_bias"),w_.Bf(p+"o_norm.weight")};
#endif
  }
  AttentionWeights Attention(const std::string& p) const {
    const auto i=p+"indexer.";
#ifdef __HIPCC__
    const bool stacked=w_.Trunk(p+"qkv")!=nullptr;
    Scaled sq = stacked ? Mx(p+"qkv",4608) : Mx(p+"wq",4096);
    Scaled sk = stacked ? Scaled{} : Mx(p+"wk",256);
    Scaled sv = stacked ? Scaled{} : Mx(p+"wv",256);
    if (stacked && w_.HasMx8(p+"wq")) {
      sq.mx = w_.Mx8(p+"wq");
      sk.mx = w_.Mx8(p+"wk"); sk.n = 256;
      sv.mx = w_.Mx8(p+"wv"); sv.n = 256;
    }
    return {sq,sk,sv,Mx(i+"wq_b",512),Mx(p+"wo",kWidth,4096),
            Projection(i+"wk"),Projection(i+"weights_proj"),w_.Bf(i+"q_input_norm.weight"),
            w_.Bf(i+"q_input_norm.bias"),w_.Bf(i+"k_norm.weight"),w_.Bf(i+"k_norm.bias")};
#else
    return {Mx(p+"wq",4096),Mx(p+"wk",256),Mx(p+"wv",256),Mx(i+"wq_b",512),Mx(p+"wo",kWidth,4096),
            Projection(i+"wk"),Projection(i+"weights_proj"),w_.Bf(i+"q_input_norm.weight"),
            w_.Bf(i+"q_input_norm.bias"),w_.Bf(i+"k_norm.weight"),w_.Bf(i+"k_norm.bias")};
#endif
  }
  const Weights& w_;
};
}  // namespace crucible::nemochonk
