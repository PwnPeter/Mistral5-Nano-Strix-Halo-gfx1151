// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "model.h"
#include "schema.h"
#ifdef __HIPCC__
#include "gpu_forward.h"
#endif

namespace crucible::nemochonk {
struct Workspace {
#ifdef __HIPCC__
  // Each sidecar pair joins before the next use of an alias. Readout
  // replaces the last shortcut. Teacher forcing keeps that hidden row live
  // until it copies the next anchor, but does not use the target streams.
  union {
    // FP32 streams only exist during exact passes and short verification.
    float streams[std::max(kExactChunk,gpu::kBatchRows)*3*kWidth];
    uint16_t packed_streams[kChunk*3*kWidth];
    float residual[kChunk*kWidth];
  };
  union { float shortcut[kChunk*kWidth]; float hidden[kChunk*kWidth]; };
  float x[kChunk*kWidth], update[kChunk*kWidth], anchor[kWidth], feedback[kWidth];
  union { float heads[kChunk*4096]; float routed[kChunk*kWidth]; float temp[kChunk*kWidth]; };
  // The long native W1 stores one byte per activation plus a scale
  // per 32. The 16K dense FP32 view also covers the layer-pause stash.
  // BF16 fallback panels use at most kExpertPanelRows at a time.
  union {
    float expert_mid[gpu::kCompactWork ? kChunk*kDenseWidth : kChunk*kTop*kInner/2];
    float mid[kChunk*kDenseWidth];
    float q[kChunk*4096];
    float concat[kChunk*2*kWidth];
  };
  // Exact GDP and panel attention reuse K/V at different row widths.
  float k[std::max(kExactChunk*9216,kChunk*256)], v[std::max(kExactChunk*4608,kChunk*256)];
  static_assert(kExactChunk<=kChunk/2);
  float gate[kExactChunk*1536], decay[kExactChunk*24], beta[kExactChunk*72];
  // Index queries are dead before any W2 mixture, including fused decode.
#if NEMOCHONK_WAVE12 & 16
  union { float iq[kChunk*512]; float mixture[kChunk*kLatent]; };
#else
  float iq[kChunk*512], mixture[kChunk*kLatent];
#endif
  float ik[kChunk*128], iw[kChunk*4];
  float routing[kChunk*kExperts], down[kChunk*kLatent];
  gpu::Scratch gpu;
#else
  // The target hidden rows survive draft teacher forcing. Proposal rows never replace the anchor.
  float streams[kChunk*3*kWidth], hidden[kChunk*kWidth], anchor[kWidth], feedback[kWidth];
  float concat[kChunk*2*kWidth], residual[kChunk*kWidth];
  float x[kChunk*kWidth], shortcut[kChunk*kWidth], update[kChunk*kWidth];
  float q[kChunk*4096], k[kChunk*9216], v[kChunk*4608], heads[kChunk*4096];
  float gate[kChunk*1536], decay[kChunk*24], beta[kChunk*72];
  float temp[kChunk*kWidth], iq[kChunk*512], ik[kChunk*128], iw[kChunk*4];
  float mid[kChunk*kDenseWidth], routing[kChunk*kExperts], down[kChunk*kLatent];
  float mixture[kChunk*kLatent], routed[kChunk*kWidth];
  float expert_mid[kMaxRouteK*kInner], expert_out[kMaxRouteK*kLatent];
#endif
  float weights[kChunk*kTop];
  int indices[kChunk*kTop];
  static constexpr int kTargetLogitRows=kLookupRows;
  float logits[kTargetLogitRows*kVocab];
};
}  // namespace crucible::nemochonk
