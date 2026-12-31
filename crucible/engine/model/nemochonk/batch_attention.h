#pragma once

namespace crucible::nemochonk::gpu {
struct AttentionMap {
  CacheRow rows[kBatchRows];
  int count=0, context=0;
  void Add(const Cache& cache, int pos) {
    Require(count<kBatchRows && pos>=0 && pos<kNemoContext,"invalid attention row");
    rows[count++]=cache.Row(pos);
    context=std::max(context,pos+1);
  }
};
struct AttentionView {
  const CacheRow* rows;
  int context;
  __device__ int visible(int r) const { return rows[r].pos+1; }
};

// Pack the post-router permutation into an independent 512-thread
// block of native MQA. Its LDS is otherwise unused by this block.
struct AttentionQueue {
  const int* ids=nullptr;
  k::Tile* tiles=nullptr;
  int *perm=nullptr, *ordinal=nullptr;
  int slots=0;
  explicit operator bool() const { return slots!=0; }
  using State=k::linear::GroupState;
  __device__ __forceinline__ void operator()(State& state) const {
    k::linear::GroupBody<true,16>(ids,slots,slots,tiles,perm,ordinal,state);
  }
};

template<class Batch>
inline void TargetAttention(const float* query,const k::DsaKvRow* cache,const int* ids,float* out,
                            Batch batch,int count,int splits,int n,k::dsa_detail::Partial* partials,
                            AttentionQueue queue) {
  using namespace k::dsa_detail;
  if (wave11::attention_queue && queue) {
    Require(queue.slots>0 && queue.slots<=320 &&
            k::ValidRouteStorage(queue.ids,queue.slots,queue.tiles,queue.perm,queue.ordinal,queue.slots),
            "invalid attention route queue");
    constexpr int kFlatSplits = wave16::fast_mqa_100k ? 32 : 64;
    const dim3 grid=wave12::compact_queue && std::is_same_v<Batch,k::DsaBatch> && splits==kFlatSplits
        ? dim3(kFlatSplits*n+1) : dim3(splits+1,n);
    mqa<k::DsaKvRow,false><<<grid,512>>>(query,cache,ids,out,nullptr,batch,count,splits,partials,queue);
  } else {
    mqa<k::DsaKvRow,false><<<dim3(splits,n),512>>>(query,cache,ids,out,nullptr,batch,count,splits,partials);
  }
  HIP_OK(hipGetLastError());
}

// A run is local to this score slice. Equal positions or a shared
// physical segment pool alone do not prove that the page tables agree.
struct IndexRuns : AttentionView {
  static constexpr int kMaxWidth = 4;
  uint8_t runs[kBatchRows];
  int Group(const CacheRow* host,int n) {
    static_assert(kBatchRows<=32 && kMaxWidth<=8);
    int count=0;
    for (int r=0;r<n;) {
      const auto& a=host[r];
      int len=1;
      while (len<(wave12::multi_index ? kMaxWidth : 2) && r+len<n &&
             host[r+len].pos==a.pos+len && host[r+len].pages==a.pages &&
             host[r+len].page_ids==a.page_ids && host[r+len].idx_segs==a.idx_segs) ++len;
      runs[count++]=uint8_t(r | ((len-1)<<(wave12::multi_index ? 5 : 7)));
      r+=len;
    }
    return count;
  }
};

template<bool Draft>
inline void ScoreBatch(const k::DsaIndexQuery* query,float* scores,AttentionView view,const CacheRow* host,int n) {
  const int pages=(view.context+63)/64;
  if constexpr (wave8::decode && !Draft) {
    if (n>=2 && view.context>=k::dsa_detail::kMwgMinContext) {
      IndexRuns plan{view,{}};
      const int groups=plan.Group(host,n);
      if (groups<n) {
        if constexpr (wave16::fast_index_100k)
          k::dsa_detail::index_scores_f16<6,IndexRuns><<<dim3(pages,groups),128>>>(query,nullptr,scores,plan);
        else
          k::dsa_detail::index_scores<6,IndexRuns><<<dim3(pages,groups),128>>>(query,nullptr,scores,plan);
        return;
      }
    }
  }
  if constexpr (wave16::fast_index_100k)
    k::dsa_detail::index_scores_f16<6,AttentionView,Draft><<<dim3(pages,n),128>>>(query,nullptr,scores,view);
  else
    k::dsa_detail::index_scores<6,AttentionView,Draft><<<dim3(pages,n),128>>>(query,nullptr,scores,view);
}

// Write every KV and index key before any query can use it. Each block
// owns one absolute position, including the provisional verification tail.
template<bool Draft>
__device__ __forceinline__ void PackRow(CacheRow row, const float* key, const float* value,
                                       const float* iq, const float* index, const float* iw,
                                       k::DsaIndexQuery* queries) {
  const int r=blockIdx.x, t=threadIdx.x, wave=t/32;
  using k::dsa_detail::pack_group;
  const int sp = row.pos + (Draft && row.page_ids ? 1 : 0);
  const int lp = sp >> 6, sl = sp & 63;
  const int phys_page = row.page_ids ? row.page_ids[lp] : lp;
  if (wave<4) {
    if constexpr (Draft) {
      auto& dest = *k::dsa_detail::resolve_seg_row(
          static_cast<k::DsaDraftRow*>(row.kv), row.page_ids ? row.kv_segs : nullptr, phys_page, sl);
      for (int i=t;i<256;i+=128) {
        dest.kv[0][i]=k::format::Bfloat(key[r*256+i]);
        dest.kv[1][i]=k::format::Bfloat(value[r*256+i]);
      }
    } else {
      auto& dest = *k::dsa_detail::resolve_seg_row(
          static_cast<k::DsaKvRow*>(row.kv), row.page_ids ? row.kv_segs : nullptr, phys_page, sl);
      const int offset=(wave&1)*128;
      float scale=pack_group((wave<2 ? key : value)+r*256+offset,(wave<2 ? dest.k : dest.v)+offset);
      if (!(t&31)) dest.scale[wave]=scale;
    }
  } else if (wave==4) {
    auto& page = *k::dsa_detail::resolve_seg_page(row.pages, row.page_ids ? row.idx_segs : nullptr, phys_page);
    float scale=pack_group(index,page.k[sl]);
    if (!(t&31)) page.scale[sl]=scale;
  } else {
    const int h=wave-5;
    float scale=pack_group(iq+(r*4+h)*128,queries[r].q[h]);
    if (!(t&31)) queries[r].weight[h]=(iw[r*4+h]*scale)*0.04419417382415922f;
  }
}

template<bool Draft>
__global__ void PackRows(const CacheRow* rows, const float* key, const float* value,
                         const float* iq, const float* ik, const float* iw, k::DsaIndexQuery* queries) {
  PackRow<Draft>(rows[blockIdx.x],key,value,iq,ik+blockIdx.x*128,iw,queries);
}

// A transformed merge is reserved for native sparse target verification.
// The caller has already packed the cache and queries beside routing.
template<class MergeTransform=void>
inline void AttendBatch(const AttentionMap& map, AttentionScratch* a, const float* q,
                        const float* key, const float* value, const float* iq, const float* ik,
                        const float* iw, float* out, bool draft, const CacheRow* rows=nullptr,
                        AttentionQueue queue={}) {
  using namespace k::dsa_detail;
  constexpr bool indexed=!std::is_void_v<MergeTransform>;
  if constexpr (indexed)
    Require(rows && !draft && map.context>k::kDsaTopK,"invalid prepacked attention pass");
  if (!rows) {
    Buffer::Upload(a->batch,map.rows,map.count*sizeof(CacheRow));
    rows=a->batch;
  }
  const bool sparse=map.context>k::kDsaTopK;
  auto launch=[&]<class Row>() {
    constexpr bool kDraft = std::is_same_v<Row, k::DsaDraftRow>;
    if constexpr (!indexed) {
      PackRows<kDraft><<<map.count,sparse ? 288 : 160>>>(
          rows,key,value,iq,ik,iw,a->queries);
      HIP_OK(hipGetLastError());
    }
    const int count=std::min(map.context,k::kDsaTopK);
    // The full partials arena holds 16 score rows even at 1M context.
    const int limit=std::max(kMwgMaxQueries,AttentionScratch::kScoreCount/map.context);
    // Omit only empty splits. The order within a nonempty split and the
    // lane of every term in the final sum stay identical to scalar decode.
    const int splits=std::min(AttentionScratch::kDecodeSplits,(count+7)/8);
    auto* partials=reinterpret_cast<Partial*>(a->partials);
    for (int i=0;i<map.count;i+=limit) {
      const int n=std::min(limit,map.count-i);
      AttentionView view{rows+i,map.context};
      if (sparse) {
        ScoreBatch<kDraft>(a->queries+i,a->scores,view,map.rows+i,n);
        HIP_OK(k::launch_dsa_select_fast(a->scores,a->ids,view,n,count,a->retained,sizeof(a->retained),nullptr));
      }
      if constexpr (kDraft)
        mqa<Row,false><<<dim3(splits,n),512>>>(q+i*4096,nullptr,sparse ? a->ids : nullptr,
            out+i*4096,nullptr,view,count,splits,partials);
      else
        TargetAttention(q+i*4096,nullptr,sparse ? a->ids : nullptr,out+i*4096,view,count,splits,n,partials,
                        i ? AttentionQueue{} : queue);
      if (splits>1) merge<MergeTransform><<<n*16,256>>>(partials,out+i*4096,nullptr,splits);
      HIP_OK(hipGetLastError());
    }
  };
  if (draft) launch.template operator()<k::DsaDraftRow>();
  else launch.template operator()<k::DsaKvRow>();
}
}  // namespace crucible::nemochonk::gpu
