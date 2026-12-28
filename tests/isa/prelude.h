#pragma once
// Clang 23 declares the BF16 operands of this builtin as shorts. ROCm 10.2 has Clang 24, which takes __bf16.
#if __clang_major__ < 24
typedef short IsaShort2 __attribute__((ext_vector_type(2)));
#define __builtin_amdgcn_fdot2_f32_bf16(a, b, sum, clamp) \
  __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(IsaShort2, a), __builtin_bit_cast(IsaShort2, b), sum, clamp)
#endif
