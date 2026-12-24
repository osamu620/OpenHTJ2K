// Copyright (c) 2019 - 2026, Osamu Watanabe
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
//    modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
// list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
// contributors may be used to endorse or promote products derived from
// this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
//    IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
//    FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
//    DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
//    SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
//    CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#if !defined(OPENHTJ2K_ENABLE_ARM_NEON) && (!defined(__AVX2__) || !defined(OPENHTJ2K_TRY_AVX2))

  #include "block_dequant.hpp"
  #include <cassert>

namespace open_htj2k {

template <bool StoreI32>
static void j2k_dequant_rev_scalar(const int32_t *sample_buf, size_t blksampl_stride, sprec_t *band_buf,
                                   uint32_t band_stride, uint32_t width, uint32_t height, int32_t M_b,
                                   uint8_t ROIshift) {
  const int32_t pLSB  = 31 - M_b;
  const uint32_t mask = static_cast<uint32_t>(INT32_MAX) >> M_b;
  assert(pLSB >= 0);

  for (uint32_t y = 0; y < height; y++) {
    const int32_t *val_row = sample_buf + y * blksampl_stride;
    sprec_t *dst_row       = band_buf + y * band_stride;
    for (uint32_t x = 0; x < width; x++) {
      const int32_t smask = val_row[x] >> 31;
      int32_t mag         = val_row[x] & INT32_MAX;
      int32_t QF32;
      if (ROIshift) {
        // All bit-planes count as decoded, so no mid-point is added.
        if (((uint32_t)mag & ~mask) == 0) mag = roi_upshift(mag, ROIshift);
        QF32 = wrap_sub(mag ^ smask, smask) >> pLSB;
      } else {
        // A marker at or above pLSB is the mid-point; one below pLSB is shifted out.
        QF32 = ((mag >> pLSB) ^ smask) - smask;
      }
      OPENHTJ2K_IF_CONSTEXPR (StoreI32)
        reinterpret_cast<int32_t *>(dst_row)[x] = QF32;
      else
        dst_row[x] = static_cast<float>(QF32);
    }
  }
}

static void j2k_dequant_irrev_scalar(const int32_t *sample_buf, size_t blksampl_stride, sprec_t *band_buf,
                                     uint32_t band_stride, uint32_t width, uint32_t height,
                                     float fscale_direct) {
  for (uint32_t y = 0; y < height; y++) {
    const int32_t *val_row = sample_buf + y * blksampl_stride;
    sprec_t *dst_row       = band_buf + y * band_stride;
    for (uint32_t x = 0; x < width; x++) {
      const int32_t v = val_row[x];
      const float f   = static_cast<float>(v & INT32_MAX) * fscale_direct;
      dst_row[x]      = (v < 0) ? -f : f;
    }
  }
}

void j2k_dequant(const int32_t *sample_buf, size_t blksampl_stride, sprec_t *band_buf, uint32_t band_stride,
                 uint32_t width, uint32_t height, int32_t M_b, uint8_t ROIshift, uint8_t transformation,
                 float stepsize, bool dequant_i32) {
  const int32_t pLSB  = 31 - M_b;
  const uint32_t mask = static_cast<uint32_t>(INT32_MAX) >> M_b;

  // Direct float scale factor: the decoded magnitude is in Q(31-M_b) fixed-point
  // and the subband sample must be in Q(FRACBITS).
  float fscale_direct = stepsize;
  fscale_direct *= static_cast<float>(1 << FRACBITS);
  if (M_b <= 31) {
    fscale_direct /= (static_cast<float>(1 << (31 - M_b)));
  } else {
    fscale_direct *= (static_cast<float>(1 << (M_b - 31)));
  }
  // Integer scale for the ROI path below.
  constexpr int32_t downshift = 15;
  float fscale                = fscale_direct;
  fscale *= (float)(1 << 16) * (float)(1 << downshift);
  const int32_t scale = roi_scale_to_i32(fscale + 0.5);

  if (transformation == 1) {
    if (dequant_i32)
      j2k_dequant_rev_scalar<true>(sample_buf, blksampl_stride, band_buf, band_stride, width, height, M_b,
                                   ROIshift);
    else
      j2k_dequant_rev_scalar<false>(sample_buf, blksampl_stride, band_buf, band_stride, width, height, M_b,
                                    ROIshift);
  } else if (ROIshift == 0) {
    // Lossy, no ROI (the common case): one float multiply per sample, the same
    // arithmetic as the HT decoder's dequantize, so Part 1 and HT code-blocks that
    // hold the same quantization indices reconstruct to the same values.  The
    // integer pipeline of the ROI path rounds every sample to the Q(FRACBITS) grid
    // and drops the index bits below bit 16 when M_b > 15, which cost up to 1 LSB
    // at 8-bit and tens of LSBs at 16-bit depth against the HT path.
    j2k_dequant_irrev_scalar(sample_buf, blksampl_stride, band_buf, band_stride, width, height,
                             fscale_direct);
  } else {
    // Irreversible path with an ROI shift: all bit-planes count as decoded and the
    // mid-point is half the LSB.
    for (uint32_t y = 0; y < height; y++) {
      const int32_t *val_row = sample_buf + y * blksampl_stride;
      sprec_t *dst_row       = band_buf + y * band_stride;
      for (uint32_t x = 0; x < width; x++) {
        const int32_t smask = val_row[x] >> 31;
        int32_t val         = val_row[x] & INT32_MAX;
        if (ROIshift) {
          if (((uint32_t)val & ~mask) == 0) {
            val = roi_upshift(val, ROIshift);
          }
          // All bit-planes count as decoded: the mid-point is half the LSB.
          if (val != 0) {
            val |= 1 << (pLSB - 1);
          }
        }  // otherwise the reconstruction marker is the mid-point already
        val          = wrap_add(val, 1 << 15) >> 16;
        val          = wrap_mul(val, scale);
        int32_t QF32 = wrap_add(val, 1 << (downshift - 1)) >> downshift;
        QF32         = wrap_sub(QF32 ^ smask, smask);
        dst_row[x]   = static_cast<float>(QF32);
      }
    }
  }
}

}  // namespace open_htj2k
#endif
