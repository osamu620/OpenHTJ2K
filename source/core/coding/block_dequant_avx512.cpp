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

#if defined(OPENHTJ2K_TRY_AVX2) && defined(__AVX512F__)

  #if defined(_MSC_VER) || defined(__MINGW64__)
    #include <intrin.h>
  #else
    #include <x86intrin.h>
  #endif
  #include "block_dequant.hpp"
  #include <cassert>

namespace open_htj2k {

template <bool StoreI32>
static void j2k_dequant_rev_avx512(const int32_t *sample_buf, size_t blksampl_stride, sprec_t *band_buf,
                                   uint32_t band_stride, uint32_t width, uint32_t height, int32_t M_b,
                                   uint8_t ROIshift) {
  const int32_t pLSB  = 31 - M_b;
  const uint32_t mask = static_cast<uint32_t>(INT32_MAX) >> M_b;
  assert(pLSB >= 0);

  const __m512i v_int32max = _mm512_set1_epi32(INT32_MAX);
  const __m512i v_notmask  = _mm512_set1_epi32((int32_t)~mask);
  const __m512i v_zero     = _mm512_setzero_si512();

  for (uint32_t y = 0; y < height; y++) {
    const int32_t *val_row = sample_buf + y * blksampl_stride;
    sprec_t *dst_row       = band_buf + y * band_stride;
    uint32_t x             = 0;

    for (; x + 16 <= width; x += 16) {
      __m512i v_val  = _mm512_loadu_si512(val_row + x);
      __m512i v_sign = _mm512_srai_epi32(v_val, 31);
      v_val          = _mm512_and_si512(v_val, v_int32max);
      __m512i v_qf32;
      if (ROIshift) {
        // All bit-planes count as decoded, so no mid-point is added.
        const __mmask16 k_roi = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_val, v_notmask), v_zero);
        v_val                 = _mm512_mask_slli_epi32(v_val, k_roi, v_val, ROIshift);
        v_val                 = _mm512_sub_epi32(_mm512_xor_si512(v_val, v_sign), v_sign);
        v_qf32                = _mm512_srai_epi32(v_val, static_cast<unsigned int>(pLSB));
      } else {
        // A marker at or above pLSB is the mid-point; one below pLSB is shifted out.
        v_qf32 = _mm512_srli_epi32(v_val, static_cast<unsigned int>(pLSB));
        v_qf32 = _mm512_sub_epi32(_mm512_xor_si512(v_qf32, v_sign), v_sign);
      }
      OPENHTJ2K_IF_CONSTEXPR (StoreI32)
        _mm512_storeu_si512(dst_row + x, v_qf32);
      else
        _mm512_storeu_ps(dst_row + x, _mm512_cvtepi32_ps(v_qf32));
    }

    for (; x < width; x++) {
      const int32_t smask = val_row[x] >> 31;
      int32_t mag         = val_row[x] & INT32_MAX;
      int32_t QF32;
      if (ROIshift) {
        if (((uint32_t)mag & ~mask) == 0) mag = roi_upshift(mag, ROIshift);
        QF32 = wrap_sub(mag ^ smask, smask) >> pLSB;
      } else {
        QF32 = ((mag >> pLSB) ^ smask) - smask;
      }
      OPENHTJ2K_IF_CONSTEXPR (StoreI32)
        reinterpret_cast<int32_t *>(dst_row)[x] = QF32;
      else
        dst_row[x] = static_cast<float>(QF32);
    }
  }
}

// Lossy, no ROI: magnitude -> float -> scale, sign applied by XOR (the HT decoder's
// dequant_store_256 does the same).  Integer XOR keeps this to AVX-512F.
static void j2k_dequant_irrev_avx512(const int32_t *sample_buf, size_t blksampl_stride, sprec_t *band_buf,
                                     uint32_t band_stride, uint32_t width, uint32_t height,
                                     float fscale_direct) {
  const __m512 v_fscale    = _mm512_set1_ps(fscale_direct);
  const __m512i v_magmask  = _mm512_set1_epi32(INT32_MAX);
  const __m512i v_signmask = _mm512_set1_epi32(INT32_MIN);
  for (uint32_t y = 0; y < height; y++) {
    const int32_t *val_row = sample_buf + y * blksampl_stride;
    sprec_t *dst_row       = band_buf + y * band_stride;
    uint32_t x             = 0;
    for (; x + 16 <= width; x += 16) {
      const __m512i v = _mm512_loadu_si512(val_row + x);
      const __m512 f  = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_and_si512(v, v_magmask)), v_fscale);
      const __m512i r = _mm512_xor_si512(_mm512_castps_si512(f), _mm512_and_si512(v, v_signmask));
      _mm512_storeu_ps(dst_row + x, _mm512_castsi512_ps(r));
    }
    for (; x < width; x++) {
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
      j2k_dequant_rev_avx512<true>(sample_buf, blksampl_stride, band_buf, band_stride, width, height, M_b,
                                   ROIshift);
    else
      j2k_dequant_rev_avx512<false>(sample_buf, blksampl_stride, band_buf, band_stride, width, height, M_b,
                                    ROIshift);
  } else if (ROIshift == 0) {
    // Lossy, no ROI (the common case): one float multiply per sample, the same
    // arithmetic as the HT decoder's dequantize, so Part 1 and HT code-blocks that
    // hold the same quantization indices reconstruct to the same values.  The
    // integer pipeline of the ROI path rounds every sample to the Q(FRACBITS) grid
    // and drops the index bits below bit 16 when M_b > 15, which cost up to 1 LSB
    // at 8-bit and tens of LSBs at 16-bit depth against the HT path.
    j2k_dequant_irrev_avx512(sample_buf, blksampl_stride, band_buf, band_stride, width, height,
                             fscale_direct);
  } else {
    // Irreversible path with an ROI shift: all bit-planes count as decoded and the
    // mid-point is half the LSB.
    const __m512i v_scale    = _mm512_set1_epi32(scale);
    const __m512i v_round16  = _mm512_set1_epi32(1 << 15);
    const __m512i v_roundds  = _mm512_set1_epi32(1 << (downshift - 1));
    const __m512i v_int32max = _mm512_set1_epi32(INT32_MAX);
    const __m512i v_notmask  = _mm512_set1_epi32((int32_t)~mask);
    const __m512i v_zero     = _mm512_setzero_si512();
    const __m512i v_roi_half = _mm512_set1_epi32(ROIshift ? 1 << (pLSB - 1) : 0);

    for (uint32_t y = 0; y < height; y++) {
      const int32_t *val_row = sample_buf + y * blksampl_stride;
      sprec_t *dst_row       = band_buf + y * band_stride;
      uint32_t x             = 0;

      for (; x + 16 <= width; x += 16) {
        __m512i v_val = _mm512_loadu_si512(val_row + x);

        // Extract sign (bit 31) as mask: 0 or -1
        __m512i v_sign = _mm512_srai_epi32(v_val, 31);

        // Clear sign bit
        v_val = _mm512_and_si512(v_val, v_int32max);

        if (ROIshift) {
          // Upshift lanes where (val & ~mask) == 0. Pure vector via AVX-512 mask ops;
          // avoids the scalar store-loop-reload round-trip that MSVC miscompiles on
          // its AVX2 counterpart (see block_dequant_avx2.cpp).
          const __mmask16 k_roi     = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_val, v_notmask), v_zero);
          v_val                     = _mm512_mask_slli_epi32(v_val, k_roi, v_val, ROIshift);
          const __mmask16 k_nonzero = _mm512_cmpgt_epi32_mask(v_val, v_zero);
          v_val                     = _mm512_mask_or_epi32(v_val, k_nonzero, v_val, v_roi_half);
        }

        // Truncate: val = (val + (1<<15)) >> 16
        v_val = _mm512_srai_epi32(_mm512_add_epi32(v_val, v_round16), 16);

        // Dequantize: val *= scale
        v_val = _mm512_mullo_epi32(v_val, v_scale);

        // Downshift with rounding
        __m512i v_qf32 = _mm512_srai_epi32(_mm512_add_epi32(v_val, v_roundds), downshift);

        // Apply sign (branchless)
        v_qf32 = _mm512_sub_epi32(_mm512_xor_si512(v_qf32, v_sign), v_sign);

        // Convert to float and store
        _mm512_storeu_ps(dst_row + x, _mm512_cvtepi32_ps(v_qf32));
      }

      // Scalar tail
      for (; x < width; x++) {
        const int32_t smask = val_row[x] >> 31;
        int32_t val         = val_row[x] & INT32_MAX;
        if (ROIshift) {
          if (((uint32_t)val & ~mask) == 0) {
            val = roi_upshift(val, ROIshift);
          }
          if (val != 0) {
            val |= 1 << (pLSB - 1);
          }
        }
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
#endif  // OPENHTJ2K_TRY_AVX2 && __AVX512F__
