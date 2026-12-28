// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifdef __HIP__
#define NEMO_TILE __attribute__((host,device))
#else
#define NEMO_TILE
#endif

namespace crucible::nemochonk::kernels {
// span coalesces up to four consecutive tiles of the same expert. Only
// the first descriptor of a coalesced group carries a nonzero span.
struct Tile { int expert, first, count, span; };

// Each active expert can leave at most Rows-1 entries unused in its last tile.
template<int Rows=16>
NEMO_TILE constexpr int TileBound(int slots) {
  static_assert(Rows==16 || Rows==128 || Rows==256);
#if defined(NEMOCHONK_PREFILL_16K)
  if (slots<1 || slots>163840) return 0;
#elif defined(NEMOCHONK_WIDE_PREFILL)
  if (slots<1 || slots>81920) return 0;
#else
  if (slots<1 || slots>40960) return 0;
#endif
  // The extra bucket holds padding, including IDs that changed during replay.
  return (slots + (Rows-1)*(slots<513 ? slots : 513))/Rows;
}

// The plan of a long native prompt pass. Each pair pays for at least 129 routes. Each
// expert (including padding) contributes at most one single-tile tail.
NEMO_TILE constexpr int Pairs(int size) { return (size+127)/256; }

template<bool Pair>
NEMO_TILE constexpr int PanelBlocks(int slots) {
  const int bound=TileBound<256>(slots);
  if constexpr (!Pair) return bound<513 ? bound : 513;
  // An expert with p pairs consumes at least 256*p-127 slots. Only an expert with at
  // least 129 slots can claim that 127-slot discount, once, including the padding bucket.
  const int active=slots/129<513 ? slots/129 : 513;
  return bound ? (slots+127*active)/256 : 0;
}

template<bool Pair>
NEMO_TILE inline Tile PanelTile(const Tile* tiles,int slots,int block) {
  const Tile t=tiles[Pair ? TileBound<256>(slots)-1-block : block];
  return (t.span>128)==Pair ? t : Tile{};
}

// Both halves load the weights together and rendezvous after each K step.
// Split the live 16-row WMMA groups evenly to bound the wait to one group.
NEMO_TILE constexpr Tile PanelHalf(Tile t,int part) {
  const int left=((t.span+31)/32)*16;
  const int n=part ? t.span-left : left;
  return {t.expert,t.first+(part ? left : 0),n,n};
}

NEMO_TILE inline void PlanPanels(Tile* tiles,int bound,int head,int back,int expert,int first,int size) {
  const int pairs=Pairs(size);
  for (int j=0;j<pairs;++j) {
    const int n=size-j*256<256 ? size-j*256 : 256;
    tiles[bound-1-back-j]={expert,first+j*256,n,n};
  }
  const int n=size-pairs*256;
  if (n>0) tiles[head]={expert,first+pairs*256,n,n};
}
}  // namespace crucible::nemochonk::kernels
#undef NEMO_TILE
