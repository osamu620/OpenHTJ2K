// Copyright (c) 2026, Osamu Watanabe
// All rights reserved.
//
// Licensed under the same BSD 3-Clause terms as the rest of OpenHTJ2K.

// finalize_narrow_check: the vector forms of finalize_f32_to_u8() and finalize_f32_to_u16()
// (source/core/transform/finalize_narrow.hpp, the last step of invoke_line_based_direct())
// of this build against the scalar forms, sample for sample.  The inputs are the ones the
// decoder's callers pass: unsigned components of 1 to 16 bits, clamped to their range, and
// for 8-bit planes a shift of depth - 8, which is 0 or less (no shift) for fewer than 8 bits.
// The samples include NaN, infinities, out-of-range values and halves; the rows are 0 to 70
// samples wide, so the scalar tail after every vector width is reached.
// Prints PASS and exits 0, or prints the first differences and exits 1.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include "finalize_narrow.hpp"

int main() {
  const float specials[] = {std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity(),
                            3.0e9f,
                            -3.0e9f,
                            0.5f,
                            -0.5f,
                            1.5f,
                            -1.5f};
  std::mt19937 rng(20261218);
  std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
  long checked = 0, differ = 0;
  for (int bd = 1; bd <= 16; ++bd) {
    const float scale    = std::ldexp(1.0f, bd - 13);  // FRACBITS 13, as finalize_scale()
    const int32_t dc     = 1 << (bd - 1);
    const int32_t maxval = (1 << bd) - 1;
    const int32_t shift  = bd - 8;  // as open_htj2k_rtp_recv passes it
    for (uint32_t width = 0; width <= 70; ++width) {
      for (int rep = 0; rep < 20; ++rep) {
        // Samples spread over twice the component's range, so that both clamps are reached.
        std::vector<float> src(width);
        for (uint32_t i = 0; i < width; ++i) {
          const uint32_t k = static_cast<uint32_t>(rng() % 10);
          src[i]           = (k < 8) ? uni(rng) * static_cast<float>(maxval + 1) / scale
                                     : specials[rng() % (sizeof(specials) / sizeof(specials[0]))] / scale;
        }
        std::vector<uint8_t> a8(width + 1, 0xA5), b8(width + 1, 0xA5);
        open_htj2k::finalize_f32_to_u8(src.data(), a8.data(), width, scale, dc, maxval, 0, shift);
        open_htj2k::finalize_f32_to_u8_scalar(src.data(), b8.data(), width, scale, dc, maxval, 0, shift);
        std::vector<uint16_t> a16(width + 1, 0xA5A5), b16(width + 1, 0xA5A5);
        open_htj2k::finalize_f32_to_u16(src.data(), a16.data(), width, scale, dc, maxval, 0);
        open_htj2k::finalize_f32_to_u16_scalar(src.data(), b16.data(), width, scale, dc, maxval, 0);
        for (uint32_t i = 0; i <= width; ++i) {
          checked += 2;
          if (a8[i] != b8[i] && differ++ < 8)
            std::printf("u8:  %2d bits, width %2u, sample %2u (%g): vector %u, scalar %u\n", bd, width, i,
                        i < width ? static_cast<double>(src[i]) : 0.0, a8[i], b8[i]);
          if (a16[i] != b16[i] && differ++ < 8)
            std::printf("u16: %2d bits, width %2u, sample %2u (%g): vector %u, scalar %u\n", bd, width, i,
                        i < width ? static_cast<double>(src[i]) : 0.0, a16[i], b16[i]);
        }
      }
    }
  }
  std::printf("%ld samples checked, %ld differ\n", checked, differ);
  if (differ == 0) std::printf("PASS\n");
  return differ == 0 ? 0 : 1;
}
