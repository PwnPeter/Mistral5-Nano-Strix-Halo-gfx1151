// SPDX-License-Identifier: Apache-2.0
// Row selection of the native prefill DSA path: the causal score panel and the register-resident
// select must give the same ID lists as the kernels of dsa.h, bit for bit.
#include "kernel_fixture.h"
#include "../../engine/model/nemochonk/kernels/native_select.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

namespace k = crucible::nemochonk::kernels;
namespace ns = crucible::nemochonk::kernels::native_select;
using fixture::Buffer;

namespace {

constexpr int kPad = 64;
constexpr uint8_t kCanary = 0xa5;

template <class Fn>
double MedianMs(Fn&& fn, int samples = 9) {
  std::vector<double> t;
  fn();
  for (int i = 0; i < samples; ++i) {
    NK_CHECK(hipDeviceSynchronize());
    const auto start = std::chrono::steady_clock::now();
    for (int j = 0; j < 4; ++j) fn();
    NK_CHECK(hipDeviceSynchronize());
    t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 4);
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

// The load of the select must stay inside its row. Each row ends at a page without read access, so a load
// past the row stops the test here on the host. The ID checks cannot see such a load.
bool CheckLoadBounds() {
  constexpr int kMaxRow = 1030;
  const size_t page = size_t(sysconf(_SC_PAGESIZE)), room = (kMaxRow * sizeof(float) / page + 1) * page;
  void* map = mmap(nullptr, room + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (map == MAP_FAILED) return false;
  char* end = static_cast<char*>(map) + room;
  bool ok = mprotect(end, page, PROT_NONE) == 0;
  volatile unsigned sink = 0;  // Keeps the load of all four lanes.
  for (int n = 1; n <= kMaxRow && ok; ++n) {
    float* row = reinterpret_cast<float*>(end) - n;
    for (int i = 0; i < n; ++i) row[i] = float(i + 1);
    for (int p = 0; p < kMaxRow + 8; p += 4) {
      const auto raw = ns::detail::LoadScores(row, p, n);
      sink = raw[0] ^ raw[1] ^ raw[2] ^ raw[3];
      for (int z = 0; z < 4 && p + z < n; ++z) {
        const unsigned bits = raw[z];
        float got;
        __builtin_memcpy(&got, &bits, 4);
        ok &= got == float(p + z + 1);
      }
    }
  }
  munmap(map, room + page);
  std::printf("CASE load_bounds rows=1..%d %s\n", kMaxRow, ok ? "inside the row" : "WRONG  <-- over limit");
  return ok;
}

enum class Scores { kPlain, kTies, kSomeInvalid, kFewValid };

bool CheckSelect(int queries, int context, int first, Scores kind, bool bench = false) {
  std::mt19937 rng(100 + int(kind));
  std::normal_distribution<float> normal;
  std::vector<float> host(size_t(queries) * context);
  for (float& x : host) {
    x = normal(rng);
    if (kind == Scores::kTies) x = std::round(x * 2.f) / 2.f;
    if (kind == Scores::kSomeInvalid && rng() % 4 == 0) x = rng() % 2 ? NAN : -INFINITY;
    if (kind == Scores::kFewValid && rng() % 8) x = NAN;
  }
  Buffer<float> scores(host);
  Buffer<int> want(size_t(queries) * k::kDsaTopK), got(size_t(queries) * k::kDsaTopK + kPad);
  NK_CHECK(hipMemset(got.ptr, kCanary, got.n * sizeof(int)));
  const k::DsaBatch batch{queries, context, first};
  NK_CHECK(k::launch_dsa_select(scores.ptr, want.ptr, batch, k::kDsaTopK, nullptr));
  NK_CHECK(ns::LaunchSelect(scores.ptr, got.ptr, batch, k::kDsaTopK, nullptr));
  NK_CHECK(hipDeviceSynchronize());
  const auto a = want.Get(), b = got.Get();
  bool ok = std::equal(a.begin(), a.end(), b.begin());
  const auto bytes=k::dsa_detail::dsa_mwg_select_bytes(queries,context);
  if (bytes) {
    Buffer<uint8_t> scratch(bytes);
    Buffer<int> ids(want.n);
    NK_CHECK(k::launch_dsa_select_fast(scores.ptr,ids.ptr,batch,queries,k::kDsaTopK,scratch.ptr,bytes,nullptr));
    ok &= ids.Get()==a;
  }
  if (queries==9 || queries==3) {
    // Exercise both the overflow rescan and the compact merge, including a partial final quad.
    Buffer<int> ids(2*want.n);
    Buffer<uint32_t> keys(2*want.n);
    Buffer<k::dsa_detail::StreamSelectMeta> meta(queries);
    constexpr int width=4101;
    for (int start=0;start<context;start+=width) {
      const int end=std::min(start+width,context);
      k::dsa_detail::select_window_merge<<<queries,256>>>(scores.ptr+start,context,start,end,end==context,
          batch,k::kDsaTopK,keys.ptr,ids.ptr,meta.ptr);
      NK_CHECK(hipGetLastError());
    }
    const auto streamed=ids.Get();
    ok &= std::equal(a.begin(),a.end(),streamed.begin());
  }
  for (size_t i = a.size(); i < b.size(); ++i) ok &= unsigned(b[i]) == 0xa5a5a5a5u;
  std::printf("CASE select queries=%d context=%d first=%d kind=%d IDs %s\n", queries, context, first, int(kind),
              ok ? "identical" : "DIFFER  <-- over limit");
  if (bench) {
    const double old_ms = MedianMs([&] { NK_CHECK(k::launch_dsa_select(scores.ptr, want.ptr, batch, k::kDsaTopK, nullptr)); });
    const double new_ms = MedianMs([&] { NK_CHECK(ns::LaunchSelect(scores.ptr, got.ptr, batch, k::kDsaTopK, nullptr)); });
    std::printf("  BENCH select_ids=%.3f ms SelectRow=%.3f ms (%+.1f%%)\n", old_ms, new_ms, 100 * (new_ms / old_ms - 1));
  }
  return ok;
}

// Independent scalar ranking for the split decoder. Include a misaligned
// score base, non-vector ID strides, and an odd final slice. Protect both
// sides of the output and the minimum-size scratch allocation.
bool CheckSplit(int context, int first, int top, int shift, int rows=5, bool unique=false) {
  const k::DsaBatch batch{rows,context,first};
  const auto bytes=k::dsa_detail::dsa_mwg_select_bytes(rows,context,top);
  if (!bytes) return false;
  std::vector<float> host(size_t(rows)*context+shift);
  std::vector<int> expected(size_t(rows)*top+2*kPad,-77);
  for (int r=0;r<rows;++r) {
    auto* row=host.data()+shift+size_t(r)*context;
    std::vector<int> order;
    for (int i=0;i<context;++i) {
      // Rows cover an all-tie cutoff, signed zeros, sparse survivors,
      // last-bit differences and a tie split by strict winners.
      switch (r) {
        case 0: row[i]=-3.f; break;
        case 1: row[i]=(i&1) ? -0.f : 0.f; break;
        case 2: row[i]=i%997==0 ? float(i) : (i%2 ? NAN : -INFINITY); break;
        case 3: row[i]=1.f+float((i*37)%509)*0x1p-23f; break;
        default: row[i]=i%137==0 ? 2.f : (i%7==0 ? INFINITY : -1.f); break;
      }
      // Permutation at power-of-two lengths. Full-width ranks spread
      // survivors across the entire set of split owners.
      if (unique) row[i]=float((i*65537u+12345u)%unsigned(context));
      if (i<batch.visible(r) && std::isfinite(row[i])) order.push_back(i);
    }
    std::stable_sort(order.begin(),order.end(),[&](int a,int b) { return row[a]>row[b]; });
    if (order.size()>size_t(top)) order.resize(top);
    std::sort(order.begin(),order.end());
    order.resize(top,-1);
    std::copy(order.begin(),order.end(),expected.begin()+kPad+shift+size_t(r)*top);
  }
  Buffer<float> scores(host);
  Buffer<int> ids(std::vector<int>(expected.size(),-77));
  Buffer<uint8_t> scratch(bytes+2*kPad);
  NK_CHECK(hipMemset(scratch.ptr,kCanary,scratch.n));
  NK_CHECK(k::launch_dsa_select_fast(scores.ptr+shift,ids.ptr+kPad+shift,batch,rows,top,
                                     scratch.ptr+kPad,bytes,nullptr));
  const auto guard=scratch.Get();
  bool ok=ids.Get()==expected;
  for (int i=0;i<kPad;++i) ok &= guard[i]==kCanary && guard[kPad+bytes+i]==kCanary;
  std::printf("CASE split context=%d first=%d k=%d shift=%d stable ranks and guards %s\n",
              context,first,top,shift,ok ? "identical" : "DIFFER");
  return ok;
}

// Alternate both carry buffers through a partial last window. Some queries
// see none of that window. Exercise ties across the boundary and short carries.
bool CheckStream(int context, Scores kind) {
  constexpr int rows=7, width=k::dsa_detail::kStreamWindowF16;
  const k::DsaBatch batch{rows,context,context-rows};
  std::mt19937 rng(context+int(kind));
  std::vector<float> host(size_t(rows)*context);
  for (size_t i=0;i<host.size();++i) {
    float x=float(int(rng()%2049)-1024);
    if (kind==Scores::kTies) x=float(rng()%3);
    if (kind==Scores::kSomeInvalid && rng()%3) x=NAN;
    if (kind==Scores::kFewValid && rng()%101) x=-INFINITY;
    host[i]=x;
  }
  Buffer<float> scores(host);
  Buffer<int> want(rows*k::kDsaTopK), ids(2*want.n+kPad);
  Buffer<uint32_t> keys(2*want.n);
  Buffer<k::dsa_detail::StreamSelectMeta> meta(rows);
  NK_CHECK(hipMemset(ids.ptr,kCanary,ids.n*sizeof(int)));
  NK_CHECK(k::launch_dsa_select(scores.ptr,want.ptr,batch,k::kDsaTopK,nullptr));
  for (int start=0;start<context;start+=width) {
    k::dsa_detail::RegisterMerge<<<rows,256>>>(scores.ptr+start,context,start,std::min(context,start+width),
                                               batch,keys.ptr,ids.ptr,meta.ptr);
    NK_CHECK(hipGetLastError());
  }
  const auto a=want.Get(), b=ids.Get();
  bool ok=std::equal(a.begin(),a.end(),b.begin());
  for (size_t i=2*want.n;i<b.size();++i) ok &= unsigned(b[i])==0xa5a5a5a5u;
  std::printf("CASE streaming context=%d kind=%d %s\n",context,int(kind),ok ? "identical" : "DIFFER");
  return ok;
}

// The causal score panel must select the same rows as the full panel, for each batch of a pass.
bool CheckCausalScores(int context, int kPass=1536, int kBatch=512, bool landmarks=false) {
  const int first = context - kPass;
  std::mt19937 rng(11);
  const auto finite = [&] {
    const auto b = uint8_t(rng());
    return (b & 0x7f) == 0x7f ? uint8_t(b ^ 1) : b;
  };
  std::vector<k::DsaIndexPage> pages((context + 63) / 64);
  for (auto& page : pages) {
    for (auto& row : page.k)
      for (auto& b : row) b = finite();
    for (float& s : page.scale) s = std::ldexp(1.f, -8 + int(rng() % 3));
  }
  std::vector<k::DsaIndexQuery> queries(kPass);
  for (auto& query : queries) {
    for (auto& row : query.q)
      for (auto& b : row) b = finite();
    for (float& w : query.weight) w = std::ldexp(float(int(rng() % 2001) - 1000), -20);
  }
  // An independent answer for four rows. Each query matches one key
  // across a panel boundary and an even stronger key one token in the
  // future. All other scores tie at zero. The second batch sees both.
  constexpr int site[]={16383,32768,65535,98304};
  if (landmarks) {
    if (context!=100003 || kPass!=8 || kBatch!=4) return false;
    std::fill(pages.begin(),pages.end(),k::DsaIndexPage{});
    std::fill(queries.begin(),queries.end(),k::DsaIndexQuery{});
    for (auto& page:pages) for (float& s:page.scale) s=1.f;
    for (int i=0;i<4;++i) {
      queries[i].q[0][i]=0x38;  // +1 in E4M3FN
      queries[i].weight[0]=1.f;
      queries[i+4]=queries[i];
      pages[site[i]/64].k[site[i]%64][i]=0x38;
      const int future=first+i+1;
      pages[future/64].k[future%64][i]=0x40;  // +2
    }
  }
  Buffer<k::DsaIndexPage> d_pages(pages);
  Buffer<k::DsaIndexQuery> d_queries(queries);
  Buffer<float> scores(size_t(kBatch) * context);
  Buffer<int> ids(size_t(kBatch) * k::kDsaTopK);
  Buffer<k::dsa_detail::IndexPanelF16> panels(k::dsa_panel_scratch_panels(context, kBatch));
  bool ok = true;
  std::vector<std::vector<int>> want;
  std::vector<std::vector<float>> reference;
  for (const bool causal : {false, true})
    for (int r = 0; r < kPass; r += kBatch) {
      k::DsaBatch batch{kBatch, context, first + r};
      if (causal) {
        NK_CHECK(ns::LaunchCausalScores(d_queries.ptr + r, d_pages.ptr, scores.ptr, batch, panels.ptr, r == 0, nullptr));
        batch = ns::CausalBatch(batch);
        // The register selector accepts <=32K. Test every bit of the
        // cached scores at 100K as well as the production streaming IDs.
        if (context>ns::kSelectContext || context==1027) {
          const auto got=scores.Get();
          const auto& full=reference.at(r/kBatch);
          for (int i=0;i<kBatch;++i)
            ok &= !std::memcmp(got.data()+size_t(i)*batch.context,full.data()+size_t(i)*context,
                               size_t(batch.context)*sizeof(float));
          NK_CHECK(k::launch_dsa_select(scores.ptr, ids.ptr, batch, k::kDsaTopK, nullptr));
        } else NK_CHECK(ns::LaunchSelect(scores.ptr, ids.ptr, batch, k::kDsaTopK, nullptr));
      } else {
        NK_CHECK(k::launch_dsa_panel_scores_f16(d_queries.ptr + r, d_pages.ptr, scores.ptr, batch, panels.ptr, r == 0, nullptr));
        NK_CHECK(k::launch_dsa_select(scores.ptr, ids.ptr, batch, k::kDsaTopK, nullptr));
      }
      NK_CHECK(hipDeviceSynchronize());
      if (causal) ok &= ids.Get() == want[size_t(r / kBatch)];
      else {
        want.push_back(ids.Get());
        if (landmarks) for (int i=0;i<4;++i) {
          auto start=want.back().begin()+i*k::kDsaTopK;
          std::vector<int> ranked(start,start+k::kDsaTopK);
          std::sort(ranked.begin(),ranked.end());
          const int ties=k::kDsaTopK-(r ? 2 : 1);
          for (int j=0;j<ties;++j) ok &= ranked[j]==j;
          ok &= ranked[ties]==site[i];
          if (r) ok &= ranked.back()==first+i+1;
        }
        if (context>ns::kSelectContext || context==1027) reference.push_back(scores.Get());
      }
    }
  // Cross a real packed-window boundary, then reuse the retained keys for
  // a second query batch. The last query and key panels are both partial.
  constexpr int window=k::dsa_detail::kStreamWindowF16;
  if (context>window) {
    Buffer<k::dsa_detail::IndexPanelF16> retained((context+15)/16);
    Buffer<uint8_t> scratch(k::dsa_detail::dsa_stream_select_bytes(kBatch,k::kDsaTopK,window));
    for (int r=0;r<kPass;r+=kBatch) {
      int* selected=nullptr;
      k::DsaBatch batch{kBatch,context,first+r};
      NK_CHECK(k::launch_dsa_panel_select_f16(d_queries.ptr+r,d_pages.ptr,batch,k::kDsaTopK,panels.ptr,
          r==0,scratch.ptr,scratch.n,&selected,nullptr,window,retained.ptr));
      std::vector<int> got(ids.n);
      NK_CHECK(hipMemcpy(got.data(),selected,got.size()*sizeof(int),hipMemcpyDeviceToHost));
      ok &= got==want[size_t(r/kBatch)];
    }
  }
  std::printf("CASE %s context=%d passes=%d IDs %s\n",landmarks ? "causal_landmarks" : "causal_scores",
              context,kPass/kBatch,ok ? "identical" : "DIFFER  <-- over limit");
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
  bool ok = CheckLoadBounds();
  ok &= CheckSplit(100003,99998,2048,0);
  ok &= CheckSplit(100003,99998,257,1);
  ok &= CheckSplit(16385,2045,2048,1);
  ok &= CheckSplit(16384,-1,1,1);
  // A 32-split wave, a 33-split fallback, a sparse ragged tail and
  // a 25-split all-tie cutoff that must discard duplicates in order.
  ok &= CheckSplit(131072,131071,2048,0,1,true);
  ok &= CheckSplit(131073,131072,2048,1,1,true);
  ok &= CheckSplit(100003,100002,2048,1,1);
  ok &= CheckSplit(100003,2102,257,1,4,true);
  ok &= CheckCausalScores(32767,38,19);
  ok &= CheckCausalScores(100003,8,4);
  ok &= CheckCausalScores(100003,8,4,true);
  ok &= CheckCausalScores(1027,1026,513);  // Fully masked 256-key blocks and partial edge.
  for (int context : {8192, 5001, 3000}) ok &= CheckCausalScores(context);
  for (const auto kind : {Scores::kPlain, Scores::kTies, Scores::kSomeInvalid, Scores::kFewValid}) {
    for (int n : {16385, 32771, 100003}) ok &= CheckStream(n, kind);
    ok &= CheckSelect(40, 4100, 4060, kind);
    ok &= CheckSelect(33, 16381, 16300, kind);
    // The last query sees the last score of a row whose length is not a multiple of 4.
    ok &= CheckSelect(33, 16381, 16348, kind);
    ok &= CheckSelect(3, 1365, 1362, kind);
    ok &= CheckSelect(9, 32768, 32760, kind);
    ok &= CheckSelect(16, 16387, 16371, kind);
    ok &= CheckSelect(70, 5000, 0, kind);
  }
  // Exercise Wave 16 RegisterMerge zero-survivor windows (both even and odd window counts).
  for (int context : {32773, 49159, 65543}) {
    constexpr int rows = 5, width = k::dsa_detail::kStreamWindowF16;
    const k::DsaBatch batch{rows, context, context - rows};
    std::vector<float> host(size_t(rows) * context, -10.f);
    for (int r = 0; r < rows; ++r) {
      for (int p = 0; p < k::kDsaTopK; ++p) host[size_t(r) * context + p] = 100.f + float(p);
      // Query 2 gets one late needle in the final window; other queries have zero survivors after window 0.
      if (r == 2) host[size_t(r) * context + context - 3] = 5000.f;
    }
    Buffer<float> scores(host);
    Buffer<int> want(rows * k::kDsaTopK), ids(2 * want.n + kPad);
    Buffer<uint32_t> keys(2 * want.n);
    Buffer<k::dsa_detail::StreamSelectMeta> meta(rows);
    NK_CHECK(hipMemset(ids.ptr, kCanary, ids.n * sizeof(int)));
    NK_CHECK(k::launch_dsa_select(scores.ptr, want.ptr, batch, k::kDsaTopK, nullptr));
    for (int start = 0; start < context; start += width) {
      k::dsa_detail::RegisterMerge<<<rows, 256>>>(scores.ptr + start, context, start, std::min(context, start + width),
                                                 batch, keys.ptr, ids.ptr, meta.ptr);
      NK_CHECK(hipGetLastError());
    }
    const auto a = want.Get(), b = ids.Get();
    bool zok = std::equal(a.begin(), a.end(), b.begin());
    for (size_t i = 2 * want.n; i < b.size(); ++i) zok &= unsigned(b[i]) == 0xa5a5a5a5u;
    std::printf("CASE streaming_zero_survivor context=%d %s\n", context, zok ? "identical" : "DIFFER");
    ok &= zok;
  }
  ok &= CheckSelect(512, 8192, 7680, Scores::kPlain, bench);
  ok &= CheckSelect(512, 16384, 15872, Scores::kPlain, bench);
  std::printf(ok ? "ALL SELECT CHECKS PASSED\n" : "SELECT CHECKS FAILED\n");
  return ok ? 0 : 1;
}
