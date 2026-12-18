// Copyright (c) 2026, Osamu Watanabe
// All rights reserved.
//
// Licensed under the same BSD 3-Clause terms as the rest of OpenHTJ2K.

// Display scaling of the RFC 9828 RTP receiver for components of 1 to 16 bits
// (source/apps/rtp_recv/sample_scale.hpp, planar_shift.hpp).  The receiver itself needs a
// window system, so this checks the helpers on their own:
//   - plane_u8_shift(): the depth minus 8, and 0 for 8 bits or fewer;
//   - plane_norm_scale(): an 8-bit plane of a component of fewer than 8 bits is scaled by
//     255 / (2^depth - 1), one of 8 bits or more is not, a 16-bit plane by
//     65535 / (2^depth - 1): every component's largest sample shows as 1.0;
//   - scale_row_to_8bit() (the CPU color path): 2^depth - 1 becomes 255, rounded to
//     nearest, within half a step of the shaders' value;
//   - shift_i32_plane_to_u8(): the vector form of this build equals the scalar form for
//     shifts of -7 to 8 that bring the component to 8 bits or fewer (a shift of 0 or less
//     is none; the AVX2 form wrote zeros and the NEON form shifted left for a negative one).
// Exits 0 when every case holds.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "planar_shift.hpp"
#include "sample_scale.hpp"

using namespace open_htj2k::rtp_recv;

namespace {

int failures = 0;

void check(bool ok, const char *what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what);
    ++failures;
  }
}

}  // namespace

int main() {
  check(plane_u8_shift(1) == 0 && plane_u8_shift(7) == 0 && plane_u8_shift(8) == 0,
        "plane_u8_shift: no shift for 8 bits or fewer");
  check(plane_u8_shift(10) == 2 && plane_u8_shift(16) == 8,
        "plane_u8_shift: the depth minus 8 above 8 bits");

  for (int bd = 1; bd <= 16; ++bd) {
    const double maxval = static_cast<double>((1 << bd) - 1);
    // What the shader computes for the largest sample of the component.
    const double top8   = bd > 8 ? 255.0 : maxval;  // an 8-bit plane: top 8 bits, or the samples
    const double shown8 = top8 / 255.0 * plane_norm_scale(1, bd);
    check(std::fabs(shown8 - 1.0) < 1e-6,
          "plane_norm_scale: the largest sample of an 8-bit plane shows as 1.0");
    const double shown16 = maxval / 65535.0 * plane_norm_scale(2, bd);
    check(std::fabs(shown16 - 1.0) < 1e-6,
          "plane_norm_scale: the largest sample of a 16-bit plane shows as 1.0");
  }
  check(plane_norm_scale(1, 8) == 1.0f && plane_norm_scale(1, 12) == 1.0f,
        "plane_norm_scale: 8-bit planes of 8 bits or more are not scaled");

  {
    // scale_row_to_8bit: every sample of every depth, and values out of range.
    for (int bd = 1; bd <= 16; ++bd) {
      const int32_t maxval = (1 << bd) - 1;
      std::vector<int32_t> in, out;
      for (int32_t v = -3; v <= maxval + 3; ++v) in.push_back(v);
      out.resize(in.size());
      scale_row_to_8bit(in.data(), out.data(), static_cast<uint32_t>(in.size()), bd);
      bool ok = true;
      for (size_t i = 0; i < in.size(); ++i) {
        const int32_t v    = in[i] < 0 ? 0 : (in[i] > maxval ? maxval : in[i]);
        const double exact = static_cast<double>(v) * 255.0 / maxval;  // the shaders' value, in 8-bit steps
        if (out[i] < 0 || out[i] > 255 || std::fabs(out[i] - exact) > 0.5 + 1e-9) ok = false;
      }
      ok = ok && out[3] == 0 && out[3 + static_cast<size_t>(maxval)] == 255;
      check(ok, "scale_row_to_8bit: 0 .. 2^depth - 1 to 0 .. 255, within half a step");
    }
    const int32_t in7[] = {0, 1, 64, 126, 127};
    int32_t out7[5];
    scale_row_to_8bit(in7, out7, 5, 7);
    check(out7[0] == 0 && out7[1] == 2 && out7[2] == 129 && out7[3] == 253 && out7[4] == 255,
          "scale_row_to_8bit: 7-bit 0, 1, 64, 126, 127 -> 0, 2, 129, 253, 255");
  }

  {
    // shift_i32_plane_to_u8: the vector form against the scalar form.
    bool ok = true;
    for (int bd = 1; bd <= 16; ++bd) {
      const int32_t maxval = (1 << bd) - 1;
      for (int32_t shift = -7; shift <= 8; ++shift) {
        // Only shifts that bring the component to 8 bits or fewer, as the receiver passes:
        // above 255 the vector forms saturate where the scalar form keeps the low 8 bits.
        if ((maxval >> (shift > 0 ? shift : 0)) > 255) continue;
        for (uint32_t width = 0; width <= 40; ++width) {
          std::vector<int32_t> in(width);
          for (uint32_t x = 0; x < width; ++x)
            in[x] =
                static_cast<int32_t>((x * 2654435761u + static_cast<uint32_t>(bd * 977 + shift)) % 70000u)
                - 2000;
          std::vector<uint8_t> a(width + 1, 0xA5), b(width + 1, 0xA5);
          shift_i32_plane_to_u8(in.data(), a.data(), width, shift, maxval);
          shift_i32_plane_to_u8_scalar(in.data(), b.data(), width, shift, maxval);
          if (a != b) ok = false;
        }
      }
    }
    check(ok, "shift_i32_plane_to_u8: the vector form equals the scalar form");
    const int32_t in7[16] = {0, 4, 8, 127, 64, 1, 2, 3, 100, 120, 126, 127, 0, 50, 60, 70};
    uint8_t out7[16];
    shift_i32_plane_to_u8(in7, out7, 16, -1, 127);
    check(out7[3] == 127 && out7[1] == 4, "shift_i32_plane_to_u8: a shift of -1 keeps 7-bit samples");
  }

  if (failures == 0) std::printf("PASS\n");
  return failures == 0 ? 0 : 1;
}
