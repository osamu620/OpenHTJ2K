// Copyright (c) 2026, Osamu Watanabe
// All rights reserved.
//
// Licensed under the same BSD 3-Clause terms as the rest of OpenHTJ2K.

#pragma once

// Display scaling of components of 1 to 16 bits.
//
// The receiver writes a component of 8 bits or fewer to an 8-bit plane as is, a deeper
// component either to a 16-bit plane as is or to an 8-bit plane shifted down to its top
// 8 bits.  The renderers' shaders then bring each texture sample back to the component's
// own [0, 1] range, and the CPU color path, whose conversions take 8 to 16 bits, scales a
// component of fewer than 8 bits up to 8 bits first.

#include <cstdint>

namespace open_htj2k::rtp_recv {

// The right shift that brings a component of `bit_depth` bits to an 8-bit plane: the depth
// minus 8, and 0 for 8 bits or fewer, whose samples the plane keeps as they are.
inline int32_t plane_u8_shift(int bit_depth) { return bit_depth > 8 ? bit_depth - 8 : 0; }

// The factor the shaders multiply a texture sample by to bring it to the component's own
// [0, 1] range.  An R8 or R16 texture reads as sample / 255 or sample / 65535: a 16-bit
// plane holds samples of up to 2^depth - 1, an 8-bit plane of a deeper component its top
// 8 bits (already the full range), one of fewer than 8 bits samples of up to 2^depth - 1.
inline float plane_norm_scale(int bytes_per_sample, int bit_depth) {
  if (bit_depth < 1 || bit_depth > 16) return 1.0f;
  if (bytes_per_sample == 2) return 65535.0f / static_cast<float>((1 << bit_depth) - 1);
  return bit_depth >= 8 ? 1.0f : 255.0f / static_cast<float>((1 << bit_depth) - 1);
}

// A row of a component of `bit_depth` bits (1 to 16), clamped to 0 .. 2^depth - 1 and
// scaled to 0 .. 255, rounded to nearest: 2^depth - 1 becomes 255.
inline void scale_row_to_8bit(const int32_t* in, int32_t* out, uint32_t width, int bit_depth) {
  const int32_t maxval = (1 << bit_depth) - 1;
  for (uint32_t x = 0; x < width; ++x) {
    const int32_t v = in[x] < 0 ? 0 : (in[x] > maxval ? maxval : in[x]);
    out[x]          = (v * 255 + maxval / 2) / maxval;
  }
}

}  // namespace open_htj2k::rtp_recv
