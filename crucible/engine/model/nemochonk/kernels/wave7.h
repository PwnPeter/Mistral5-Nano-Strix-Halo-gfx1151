// SPDX-License-Identifier: Apache-2.0
#pragma once

// Compile-time ablations. The loader and every consumer of its layouts
// must see the same mask. No extra branches in the hot device loops.
#ifndef NEMOCHONK_WAVE7
#define NEMOCHONK_WAVE7 239
#endif
namespace crucible::nemochonk::wave7 {
inline constexpr bool budget = NEMOCHONK_WAVE7 & 1;
inline constexpr bool vectors = NEMOCHONK_WAVE7 & 2;
inline constexpr bool dispatch = NEMOCHONK_WAVE7 & 4;
inline constexpr bool shared_gdp = NEMOCHONK_WAVE7 & 8;
// Bit 4 retired. The 16-wave tile regressed prefill on gfx1151.
inline constexpr bool experts = NEMOCHONK_WAVE7 & 32;
inline constexpr bool attention = NEMOCHONK_WAVE7 & 64;
inline constexpr bool resident_vision = NEMOCHONK_WAVE7 & 128;
}  // namespace crucible::nemochonk::wave7

#ifndef NEMOCHONK_WAVE8
#define NEMOCHONK_WAVE8 255
#endif
namespace crucible::nemochonk::wave8 {
inline constexpr bool redistribute = NEMOCHONK_WAVE8 & 1;
inline constexpr bool lazy_tree = NEMOCHONK_WAVE8 & 2;
inline constexpr bool gdp = NEMOCHONK_WAVE8 & 4;
inline constexpr bool gather = NEMOCHONK_WAVE8 & 8;
inline constexpr bool experts = NEMOCHONK_WAVE8 & 16;
inline constexpr bool decode = NEMOCHONK_WAVE8 & 32;
inline constexpr bool load = NEMOCHONK_WAVE8 & 64;
inline constexpr bool dispatch = NEMOCHONK_WAVE8 & 128;
}  // namespace crucible::nemochonk::wave8

#ifndef NEMOCHONK_WAVE9
#define NEMOCHONK_WAVE9 255
#endif
namespace crucible::nemochonk::wave9 {
inline constexpr bool lead = NEMOCHONK_WAVE9 & 1;
inline constexpr bool ten = NEMOCHONK_WAVE9 & 2;
inline constexpr bool ahead = NEMOCHONK_WAVE9 & 4;
inline constexpr bool gdp = NEMOCHONK_WAVE9 & 8;
inline constexpr bool experts = NEMOCHONK_WAVE9 & 16;
inline constexpr bool gather = NEMOCHONK_WAVE9 & 32;
inline constexpr bool route = NEMOCHONK_WAVE9 & 64;
inline constexpr bool vision_pipeline = NEMOCHONK_WAVE9 & 128;
}  // namespace crucible::nemochonk::wave9

#ifndef NEMOCHONK_WAVE10
#define NEMOCHONK_WAVE10 255
#endif
namespace crucible::nemochonk::wave10 {
inline constexpr bool lead = NEMOCHONK_WAVE10 & 1;
inline constexpr bool compact_eight = NEMOCHONK_WAVE10 & 2;
inline constexpr bool routes = NEMOCHONK_WAVE10 & 4;
inline constexpr bool indexed = NEMOCHONK_WAVE10 & 8;
inline constexpr bool restore = NEMOCHONK_WAVE10 & 16;
inline constexpr bool scales = NEMOCHONK_WAVE10 & 32;
inline constexpr bool reuse_vision = NEMOCHONK_WAVE10 & 64;
inline constexpr bool encode = NEMOCHONK_WAVE10 & 128;
}  // namespace crucible::nemochonk::wave10
