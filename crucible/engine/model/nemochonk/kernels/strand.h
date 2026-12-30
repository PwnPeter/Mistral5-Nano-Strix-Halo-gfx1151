// SPDX-License-Identifier: Apache-2.0
// A strand holds four or eight output rows across all K columns. The outer step advances by 256 columns.
// At each step a wave reuses its inputs across independent dots. No other wave owns part of a dot.
// The final strand repeats its first real weight row in unused slots, which never produce an output.
//
// Each weight is a BF16 value. Its sign and mantissa stay raw. They take 8 bits, or 4 bits for MXFP8, which has three
// mantissa bits. The exponents of two neighbours get one prefix code of up to 10 bits, or an escape code and the pair as
// a literal. A literal also has the mantissa bits that MXFP8 lacks: with a tiny scale, its values are BF16 subnormals.
// The 32 lanes of the wave share one stream of 32-bit words. Before each group of three pairs, every lane with at most
// 32 bits left takes the next word, in lane order. So no lane needs a start offset.
#pragma once
#include <memory>
#include "wave7.h"
#include "formats.h"
#include "huffman.h"

namespace crucible::nemochonk::kernels::strand {
constexpr unsigned kLanes=32, kGroup=3, kLine=32;  // kLine: the words of a cache line.
constexpr unsigned kTableBits=huffman::kTableBits, kTableSize=huffman::kTableSize;
// A table entry has the two exponents in place, an escape flag, and the code length in the bits that a shift reads.
constexpr uint32_t kExponents=0x7f807f80, kEscape=64, kLength=63;
constexpr uint32_t kMxBits=0x80708070;  // The raw bits of two MXFP8 values.

constexpr unsigned kStep=kLanes*8;
// Short matrices need more outputs per stream to amortize its 32 final code words and cache-line alignment.
constexpr unsigned Outputs(unsigned k) { return k==768 ? 8 : 4; }

// One aligned vector per lane carries two BF16 or four MXFP8 sign/mantissa
// strips. A wave reads a contiguous 512-byte run for each such group.
// Prefix words and the lane order of literals are independent of this layout.
constexpr unsigned RawOffset(unsigned row,unsigned lane,unsigned width) {
  if constexpr (!wave7::vectors) return (row*kLanes+lane)*width;
  const unsigned group=4/width;
  return (row/group*kLanes+lane)*4+row%group*width;
}

struct Packed {
  unsigned n=0, k=0;
  bool mx=false;
  std::vector<uint32_t> starts;  // The first line of each strand, then the end. One start per wave.
  std::vector<uint32_t> words;
  std::array<uint32_t,kTableSize> table{};
  bool operator==(const Packed&) const=default;
  size_t Bytes() const { return (words.size()+starts.size()+table.size())*4; }
};

namespace detail {
// Direct prefixes have at most ten bits. Keep two adjacent codewords
// in the footprint of one old entry during the lane-major pass.
using CodeBits = std::conditional_t<wave15::compact_codes, uint16_t, uint32_t>;
struct Code { CodeBits bits; uint8_t length; bool escape; };
static_assert(kTableBits <= 16 && (!wave15::compact_codes || sizeof(Code) == 4));
constexpr unsigned kLiteral=65536;  // The symbol of the escape code.

inline unsigned Symbol(const uint16_t* w,bool mx) {
  return mx && (w[0]|w[1])&15 ? kLiteral : (w[0]>>7&255)|(w[1]<<1&0xff00);
}
constexpr uint32_t InPlace(unsigned symbol) { return (symbol&255)<<7|(symbol>>8)<<23; }

// Pick the number of direct codes with the smallest output. Write the canonical codes in the bit order of the reader.
inline std::vector<Code> Train(std::vector<uint32_t> counts,std::array<uint32_t,kTableSize>& table) {
  std::vector<unsigned> order;
  uint64_t total=counts[kLiteral];
  for (unsigned s=0;s<kLiteral;++s) if (counts[s]) order.push_back(s), total+=counts[s];
  if (order.empty()) order.push_back(0);  // A code has at least two symbols.
  std::sort(order.begin(),order.end(),[&](unsigned a,unsigned b) {
    return counts[a]!=counts[b] ? counts[a]>counts[b] : a<b;
  });
  std::vector<unsigned> symbols, lengths;
  uint64_t best=UINT64_MAX;
  const size_t most=std::min<size_t>(order.size(),kTableSize-1);
  for (size_t keep=std::min<size_t>(most,64);;keep=std::min(most,keep+keep/4)) {
    std::vector<unsigned> direct(order.begin(),order.begin()+keep);
    uint64_t rest=total;
    for (unsigned s : direct) rest-=counts[s];
    counts[kLiteral]=uint32_t(std::max<uint64_t>(rest,1));
    direct.push_back(kLiteral);
    auto bits=huffman::detail::CodeLengths(counts,direct);
    uint64_t cost=rest*32;
    for (size_t i=0;i<direct.size();++i) cost+=uint64_t(counts[direct[i]])*bits[i];
    if (cost<best) best=cost, symbols=std::move(direct), lengths=std::move(bits);
    if (keep==most) break;
  }
  std::vector<Code> codes(kLiteral+1);
  unsigned prefix=0;
  for (unsigned length=1;length<=kTableBits;++length,prefix<<=1) {
    for (size_t i=0;i<symbols.size();++i) {
      if (lengths[i]!=length) continue;
      uint32_t bits=0;
      for (unsigned j=0;j<length;++j) bits=bits<<1|(prefix>>j&1);
      const bool escape=symbols[i]==kLiteral;
      codes[symbols[i]]={CodeBits(bits),uint8_t(length),escape};
      for (unsigned j=bits;j<kTableSize;j+=1u<<length) table[j]=length|(escape ? kEscape : InPlace(symbols[i]));
      ++prefix;
    }
  }
  if (prefix!=2*kTableSize) throw std::logic_error("incomplete strand code");
  for (unsigned s=0;s<kLiteral;++s) if (!codes[s].length) codes[s]=codes[kLiteral];
  return codes;
}

template<bool Grouped=wave10::encode>
inline void Encode(const uint16_t* w,unsigned k,unsigned rows,bool mx,const std::vector<Code>& codes,
                   std::vector<uint32_t>& out) {
  const unsigned steps=k/kStep, width=mx ? 1 : 2, rows_per=Outputs(k), pairs=4*rows_per;
  const size_t base=out.size();
  out.resize(base+size_t(rows_per)*steps*kLanes*width);
  const uint16_t* row[8];
  for (unsigned r=0;r<rows_per;++r) row[r]=w+size_t(r<rows ? r : 0)*k;
  for (unsigned t=0;t<steps;++t) for (unsigned r=0;r<rows_per;++r) for (unsigned i=0;i<kLanes;++i) {
    const size_t at=base+t*rows_per*kLanes*width+RawOffset(r,i,width);
    const uint16_t* v=row[r]+t*kStep+i*8;
    if (mx) {
      for (unsigned j=0;j<4;++j) out[at]|=std::rotl((v[2*j]|uint32_t(v[2*j+1])<<16)&kMxBits,int(4*j));
    } else {
      uint8_t bytes[8];
      for (unsigned j=0;j<8;++j) bytes[j]=uint8_t((v[j]>>8&128)|(v[j]&127));
      std::memcpy(&out[at],bytes,8);
    }
  }
  // Follow the reader. A lane takes a word before its content is known, so keep the places of its open words.
  struct Lane { uint64_t bits=0; unsigned filled=0, held=0, open=0, done=0; size_t words[4]{}; } lanes[kLanes];
  const auto close=[&](Lane& l) { out[l.words[l.done++%4]]=uint32_t(l.bits), l.bits>>=32; };
  for (unsigned t=0;t<steps;++t) for (unsigned first=0;first<pairs;first+=kGroup) {
    const unsigned last=std::min(pairs,first+kGroup);
    const auto pair=[&](unsigned j,unsigned lane) { return row[j/4]+t*kStep+lane*8+j%4*2; };
    for (auto& l : lanes) {
      if (l.held>32) continue;
      l.words[l.open++%4]=out.size();
      out.push_back(0);
      l.held+=32;
    }
    bool literal=false;
    if constexpr (Grouped) {
      // The decoder refills once per group. Append up to 30 bits at
      // once. A lane can close at most one word. Collect escapes
      // while the codes are hot, then emit in pair-major order.
      static_assert(kGroup==3 && kGroup*kTableBits<=32);
      auto append=[&]<unsigned N>() {
        const uint16_t* p[N];
        uint32_t escapes[N]{};
        for (unsigned j=0;j<N;++j) p[j]=pair(first+j,0);
        for (unsigned lane=0;lane<kLanes;++lane) {
          uint32_t bits=0, length=0;
          for (unsigned j=0;j<N;++j) {
            const auto c=codes[Symbol(p[j]+lane*8,mx)];
            bits|=uint32_t(c.bits)<<length;
            length+=c.length;
            escapes[j]|=uint32_t(c.escape)<<lane;
          }
          auto& l=lanes[lane];
          l.bits|=uint64_t(bits)<<l.filled;
          l.filled+=length;
          l.held-=length;
          // A provisional store goes only to this lane's reserved
          // word. Its next append replaces all 32 bits if still open.
          out[l.words[l.done%4]]=uint32_t(l.bits);
          const unsigned crossed=l.filled>>5;
          l.done+=crossed;
          l.bits>>=32*crossed;
          l.filled&=31;
        }
        for (unsigned j=0;j<N;++j) for (auto mask=escapes[j];mask;mask&=mask-1) {
          const auto* v=p[j]+__builtin_ctz(mask)*8;
          out.push_back(v[0]|uint32_t(v[1])<<16);
        }
      };
      if (last-first==3) append.template operator()<3>();
      else if (last-first==2) append.template operator()<2>();
      else append.template operator()<1>();
    } else for (unsigned j=first;j<last;++j) for (unsigned lane=0;lane<kLanes;++lane) {
      const Code c=codes[Symbol(pair(j,lane),mx)];
      auto& l=lanes[lane];
      l.bits|=uint64_t(c.bits)<<l.filled;
      l.filled+=c.length;
      l.held-=c.length;
      if (l.filled>=32) close(l), l.filled-=32;
      literal|=c.escape;
    }
    if (literal) for (unsigned j=first;j<last;++j) for (unsigned lane=0;lane<kLanes;++lane) {
      const uint16_t* v=pair(j,lane);
      if (codes[Symbol(v,mx)].escape) out.push_back(v[0]|uint32_t(v[1])<<16);
    }
  }
  for (auto& l : lanes) if (l.filled) close(l);
  out.resize((out.size()+kLine-1)/kLine*kLine);
}
}  // namespace detail

// Replace the sources of an MXFP8 matrix by the values of the format, one power of two per 32 weights.
template<bool Fast, bool Count=false, bool Fixed=false>
inline void RoundGroups(std::span<const uint16_t> w,std::span<const float> scales,
                        uint16_t* dst,uint32_t* counts=nullptr) {
  // Only PackRows supplies whole, disjoint groups. The standalone
  // in-place converter also accepts a partial last group.
  static_assert(!Fixed || Count);
  static const auto values=[] {
    std::array<float,256> v;
    for (int c=0;c<256;++c) {
      const int e=c>>3&15, m=c&7;
      v[c]=std::ldexp(float(e ? 8+m : m),std::max(e,1)-10)*(c&128 ? -1.f : 1.f);
    }
    return v;
  }();
  for (size_t base=0;base<w.size();base+=32) {
    const float s=scales[base/32];
    const unsigned e=__builtin_bit_cast(uint32_t,s)>>23;
    // A validated power of two changes only the exponent. If both
    // 2^-6*s and 448*s are normal BF16, round the normal range to
    // three mantissa bits directly. Preserve the scalar path for
    // subnormals, extreme scales and malformed input (validated later).
    const bool direct=Fast && format::ValidQScale(s) && e>=7 && e<=246;
    const unsigned lower=(e-6)<<7, upper=((e+8)<<7)+96;
    const size_t count=Fixed ? 32 : std::min<size_t>(32,w.size()-base);
    const auto* src=w.data()+base;
    auto* out=dst+base;
    // A group shares its scale. Split the fixed-size path at the
    // group boundary so its inner loop need only handle value outliers.
    const auto scalar=[&](uint16_t v) {
      return format::Bfloat(values[format::EncodeE4(format::Expand(v)/s)]*s);
    };
    const auto normal=[&](uint16_t v) {
      const unsigned mag=v&0x7fffu;
      if (mag<lower || mag>=0x7f80u) return scalar(v);
      const unsigned rounded=(mag+7u+((mag>>4)&1u))&~15u;
      return uint16_t((v&0x8000u)|std::min(rounded,upper));
    };
    if constexpr (wave14::fast_boot_pack && Fixed) {
      if (direct) for (size_t i=0;i<32;++i) out[i]=normal(src[i]);
      else for (size_t i=0;i<32;++i) out[i]=scalar(src[i]);
    } else for (size_t i=0;i<count;++i) out[i]=direct ? normal(src[i]) : scalar(src[i]);
    // Count before this 64-byte line leaves the producer's cache.
    if constexpr (Count)
      for (size_t i=0;i<count;i+=2) ++counts[detail::Symbol(out+i,true)];
  }
}

template<bool Fast=wave10::encode>
inline void RoundMx8(std::span<uint16_t> w,std::span<const float> scales) {
  RoundGroups<Fast>(w,scales,w.data());
}

// w holds rows of k BF16 values. The output does not depend on jobs, the number of threads.
template<bool Grouped,bool Round,bool Fixed=false>
inline Packed PackRows(std::span<const uint16_t> w,unsigned k,bool mx,unsigned jobs,std::span<const float> scales) {
  if (!k || k%kStep || w.empty() || w.size()%k || w.size()/k>huffman::kMaxRows)
    throw std::invalid_argument("invalid strand shape");
  Packed out{unsigned(w.size()/k),k,mx,{},{},{}};
  const unsigned rows_per=Outputs(k), sets=(out.n+rows_per-1)/rows_per;
  jobs=std::clamp(jobs,1u,sets);
  const auto set_of=[&](unsigned j) { return unsigned(uint64_t(sets)*j/jobs); };
  const auto row_of=[&](unsigned j) { return size_t(std::min(set_of(j)*rows_per,out.n)); };

  std::unique_ptr<uint16_t[]> rounded;
  if constexpr (Round) {
    static_assert(kStep%32==0);
    if (scales.size()!=w.size()/32) throw std::invalid_argument("invalid MXFP8 strand scales");
    rounded=std::make_unique_for_overwrite<uint16_t[]>(w.size());
  }
  std::vector<std::vector<uint32_t>> counts(jobs);
  huffman::RunJobs(jobs,[&](unsigned j) {
    std::vector<uint32_t> c(detail::kLiteral+1);
    const size_t first=row_of(j)*k, end=row_of(j+1)*k;
    if constexpr (Round)
      RoundGroups<Grouped,true,Fixed>(w.subspan(first,end-first),scales.subspan(first/32,(end-first)/32),
                                rounded.get()+first,c.data());
    else for (size_t i=first;i<end;i+=2) ++c[detail::Symbol(&w[i],mx)];
    counts[j]=std::move(c);
  });
  if constexpr (Round) w={rounded.get(),w.size()};
  for (unsigned j=1;j<jobs;++j)
    for (size_t s=0;s<counts[0].size();++s) counts[0][s]+=counts[j][s];
  const auto codes=detail::Train(std::move(counts[0]),out.table);

  out.starts.resize(size_t(sets)+1);
  std::vector<std::vector<uint32_t>> parts(jobs);
  huffman::RunJobs(jobs,[&](unsigned j) {
    auto& words=parts[j];
    words.reserve((row_of(j+1)-row_of(j))*k*(mx ? 7 : 11)/32+4096);
    for (unsigned set=set_of(j);set<set_of(j+1);++set) {
      out.starts[set]=uint32_t(words.size()/kLine);
      detail::Encode<Grouped>(w.data()+size_t(set)*rows_per*k,k,std::min(rows_per,out.n-set*rows_per),mx,codes,words);
    }
  });
  if (jobs==1) {
    out.words=std::move(parts[0]);
    out.starts.back()=uint32_t(out.words.size()/kLine);
    return out;
  }
  std::vector<size_t> base(jobs+1);
  for (unsigned j=0;j<jobs;++j) base[j+1]=base[j]+parts[j].size();
  out.words.resize(base[jobs]);
  huffman::RunJobs(jobs,[&](unsigned j) {
    std::copy(parts[j].begin(),parts[j].end(),out.words.begin()+base[j]);
    for (size_t s=set_of(j);s<set_of(j+1);++s) out.starts[s]+=uint32_t(base[j]/kLine);
  });
  out.starts.back()=uint32_t(base[jobs]/kLine);
  return out;
}

template<bool Grouped=wave10::encode>
inline Packed Pack(std::span<const uint16_t> w,unsigned k,bool mx,unsigned jobs=1) {
  return PackRows<Grouped,false>(w,k,mx,jobs,{});
}

// Leave the BF16 upload source intact. Training and strip encoding share
// exactly the same partitioning and merge order as ordinary Pack.
template<bool Grouped=wave10::encode,bool Fixed=wave13::fixed_mx8>
inline Packed PackMx8(std::span<const uint16_t> w,std::span<const float> scales,unsigned k,unsigned jobs=1) {
  return PackRows<Grouped,true,Fixed>(w,k,true,jobs,scales);
}

// The reference reader. The decode kernels follow the same steps, one wave per strand.
inline std::vector<uint16_t> Unpack(const Packed& p) {
  std::vector<uint16_t> out(size_t(p.n)*p.k);
  const unsigned steps=p.k/kStep, width=p.mx ? 1 : 2, rows_per=Outputs(p.k), pairs=4*rows_per;
  for (size_t s=0;s+1<p.starts.size();++s) {
    const unsigned first=unsigned(s)*rows_per;
    const uint32_t* raw=p.words.data()+size_t(p.starts[s])*kLine;
    const uint32_t* next=raw+size_t(steps)*rows_per*kLanes*width;
    struct Lane { uint64_t bits=0; unsigned held=0; } lanes[kLanes];
    for (unsigned t=0;t<steps;++t) for (unsigned a=0;a<pairs;a+=kGroup) {
      uint32_t e[kGroup][kLanes]{};
      const unsigned count=std::min(kGroup,pairs-a);
      for (auto& l : lanes) if (l.held<=32) l.bits|=uint64_t(*next++)<<l.held, l.held+=32;
      for (unsigned j=0;j<count;++j) for (unsigned i=0;i<kLanes;++i) {
        e[j][i]=p.table[lanes[i].bits%kTableSize];
        lanes[i].bits>>=e[j][i]&kLength;
        lanes[i].held-=e[j][i]&kLength;
      }
      for (unsigned j=0;j<count;++j) for (auto& v : e[j]) v=v&kEscape ? *next++ : v&kExponents;
      for (unsigned j=0;j<count;++j) for (unsigned i=0;i<kLanes;++i) {
        const unsigned r=(a+j)/4, pair=(a+j)%4;
        if (first+r>=p.n) continue;
        const uint32_t* at=raw+size_t(t)*rows_per*kLanes*width+RawOffset(r,i,width);
        uint32_t v;
        if (p.mx) v=std::rotr(*at,int(4*pair))&kMxBits;
        else {
          const uint32_t two=at[pair/2]>>(pair%2*16);
          v=((two&127)|(two&128)<<8)|((two>>8&127)|(two>>8&128)<<8)<<16;
        }
        v|=e[j][i];
        std::memcpy(&out[size_t(first+r)*p.k+t*kStep+i*8+pair*2],&v,4);
      }
    }
  }
  return out;
}

#ifdef __HIPCC__
struct View {
  const uint32_t *words, *starts, *table;
  unsigned n, k;
  bool mx;
};
#endif
}  // namespace crucible::nemochonk::kernels::strand
