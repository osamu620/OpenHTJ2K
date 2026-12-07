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

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>
#include "coding_units.hpp"
#include "coding_local.hpp"
#include "mq_encoder.hpp"
#include "EBCOTtables.hpp"
#include "ebcot_context.hpp"
#include "ebcot_sig_lut9.hpp"
#include "message_internal.hpp"

namespace open_htj2k {

// Part 1 (EBCOT) block encoder: the significance propagation, magnitude
// refinement and cleanup passes of ISO/IEC 15444-1 Annex D on the packed
// stripe-column state of ebcot_context.hpp, mirroring block_decoding.cpp pass
// for pass.  All six code-block mode switches of Table A.19 are supported:
// BYPASS (raw significance propagation and magnitude refinement passes from the
// fifth bit-plane, D.6), RESET (context states reset at every pass, D.4),
// RESTART (every pass terminated, D.4), CAUSAL (vertically causal contexts,
// D.7), ERTERM (predictable termination, D.4.2 and D.6) and SEGMARK (a
// segmentation symbol after every cleanup pass, D.5).
//
// Input: block->sample_buf in the HT encoder's sample format produced by
// j2k_codeblock::quantize() (bit 31 set for a non-zero sample, whose quantised
// magnitude m is stored as ((m - 1) << 1) | sign).  It is rewritten in place as
// m | sign << 31 before coding.
#if defined(_MSC_VER)
  #define EBCOT_ENC_NOINLINE __declspec(noinline)
  #define EBCOT_ENC_INLINE __forceinline
#else
  #define EBCOT_ENC_NOINLINE __attribute__((noinline))
  #define EBCOT_ENC_INLINE inline __attribute__((always_inline))
#endif

namespace {

constexpr uint8_t LABEL_RUN = 17;
constexpr uint8_t LABEL_UNI = 18;
// Most bytes a code-block's codeword segments may total: set_compressed_data()
// takes a 16-bit length.  A 4096-sample block with 31 magnitude bit-planes
// codes about 17 KB; this leaves ample room for the MQ coder's worst case and
// the extra bytes of per-pass terminations.
constexpr uint32_t MAX_SEGMENT_BYTES = 65535;
// With BYPASS, passes from this index on (the fifth bit-plane's significance
// propagation pass) code their significance propagation and magnitude
// refinement passes raw.
constexpr uint32_t BYPASS_FIRST_RAW_PASS = 10;

struct enc_setup {
  uint32_t *ctx;
  size_t ctx_stride;
  const int32_t *samples;
  size_t sample_stride;
  uint32_t width;
  uint32_t height;
  const uint8_t *sig_lut;
};

// Causal selects vertically causal context formation (the CAUSAL mode switch).
// It is a template parameter so that the context lookups of the other modes
// carry no run-time test for it.
//
// The coded symbols of the significance propagation and magnitude refinement
// passes, through the MQ coder or, in the raw passes of BYPASS, straight into
// the bit stream (the sign is coded as is, D-2).
EBCOT_ENC_INLINE void code_significance(mq_encoder &mq, const enc_setup &st, uint32_t nb, uint32_t bit) {
  mq.encode(st.sig_lut[nb], bit);
}
EBCOT_ENC_INLINE void code_significance(raw_encoder &raw, const enc_setup &, uint32_t, uint32_t bit) {
  raw.put(bit);
}
template <bool Causal>
EBCOT_ENC_INLINE void code_sign(mq_encoder &mq, const uint32_t *wp, uint32_t w, uint32_t i, uint32_t sign) {
  const uint32_t idx = ebcot::sign_context_index(w, wp[-1], wp[1], i, Causal);
  mq.encode(sign_LUT[0][idx], sign ^ sign_LUT[1][idx]);
}
template <bool Causal>
EBCOT_ENC_INLINE void code_sign(raw_encoder &raw, const uint32_t *, uint32_t, uint32_t, uint32_t sign) {
  raw.put(sign);
}
template <bool Causal>
EBCOT_ENC_INLINE void code_refinement(mq_encoder &mq, uint32_t w, uint32_t i, uint32_t bit) {
  uint8_t label = 16;  // later refinements
  if ((w & ebcot::sigma_bar_bit(i)) == 0) {
    label = (ebcot::sigma_neighbourhood(w, i, Causal) & ~0x10u) ? 15 : 14;
  }
  mq.encode(label, bit);
}
template <bool Causal>
EBCOT_ENC_INLINE void code_refinement(raw_encoder &raw, uint32_t, uint32_t, uint32_t bit) {
  raw.put(bit);
}

// Stripe row i of the column at wp becomes significant in this bit-plane: codes
// its sign, sets σ and χ in the column's register word w and updates the
// neighbouring words.
template <bool Causal, class Coder>
EBCOT_ENC_INLINE void encode_new_significance(Coder &coder, const enc_setup &st, uint32_t *wp, uint32_t &w,
                                              uint32_t i, uint32_t sign) {
  code_sign<Causal>(coder, wp, w, i, sign);
  w |= ebcot::sigma_bit(i) | (sign << (3 * i + 19));
  ebcot::broadcast_significance(wp, st.ctx_stride, i, sign);
}

// One sample of the significance propagation pass: coded if insignificant with a
// significant neighbour.
template <bool Causal, class Coder>
EBCOT_ENC_INLINE void sigprop_sample(Coder &coder, const enc_setup &st, uint32_t *wp, uint32_t &w,
                                     const int32_t *col, uint32_t i, uint32_t p) {
  if (w & ebcot::sigma_bit(i)) return;
  const uint32_t nb = ebcot::sigma_neighbourhood(w, i, Causal);
  if (nb == 0) return;
  w |= ebcot::pi_bit(i);
  const uint32_t s   = static_cast<uint32_t>(col[i * st.sample_stride]);
  const uint32_t bit = (s >> p) & 1u;
  code_significance(coder, st, nb, bit);
  if (bit) encode_new_significance<Causal>(coder, st, wp, w, i, s >> 31);
}

// One sample of the magnitude refinement pass: coded if it was significant before
// this bit-plane (σ = 1, π = 0).
template <bool Causal, class Coder>
EBCOT_ENC_INLINE void magref_sample(Coder &coder, const enc_setup &st, uint32_t &w, uint32_t todo,
                                    const int32_t *col, uint32_t i, uint32_t p) {
  if ((todo & ebcot::sigma_bit(i)) == 0) return;
  code_refinement<Causal>(coder, w, i, (static_cast<uint32_t>(col[i * st.sample_stride]) >> p) & 1u);
  w |= ebcot::sigma_bar_bit(i);
}

// One sample of the cleanup pass: coded if neither significant nor coded by this
// bit-plane's significance propagation pass.
template <bool Causal>
EBCOT_ENC_INLINE void cleanup_sample(mq_encoder &mq, const enc_setup &st, uint32_t *wp, uint32_t &w,
                                     const int32_t *col, uint32_t i, uint32_t p) {
  if (w & (ebcot::sigma_bit(i) | ebcot::pi_bit(i))) return;
  const uint32_t s   = static_cast<uint32_t>(col[i * st.sample_stride]);
  const uint32_t bit = (s >> p) & 1u;
  mq.encode(st.sig_lut[ebcot::sigma_neighbourhood(w, i, Causal)], bit);
  if (bit) encode_new_significance<Causal>(mq, st, wp, w, i, s >> 31);
}

// Each pass walks the stripes; a full stripe (4 rows) is unrolled so that every
// row's bit positions are constants, and a final partial stripe takes a loop.
template <bool Causal, class Coder, bool Full>
EBCOT_ENC_INLINE void sigprop_stripe(Coder &coder, const enc_setup &st, uint32_t *wp, const int32_t *sp,
                                     uint32_t rows, uint32_t p) {
  for (uint32_t x = 0; x < st.width; ++x, ++wp) {
    uint32_t w = *wp;
    if ((w & ebcot::SIGMA_WINDOW) == 0) continue;  // no significant neighbour: nothing to code
    const int32_t *col = sp + x;
    if (Full) {
      sigprop_sample<Causal>(coder, st, wp, w, col, 0, p);
      sigprop_sample<Causal>(coder, st, wp, w, col, 1, p);
      sigprop_sample<Causal>(coder, st, wp, w, col, 2, p);
      sigprop_sample<Causal>(coder, st, wp, w, col, 3, p);
    } else {
      for (uint32_t i = 0; i < rows; ++i) sigprop_sample<Causal>(coder, st, wp, w, col, i, p);
    }
    *wp = w;
  }
}

template <bool Causal, class Coder>
EBCOT_ENC_NOINLINE void encode_sigprop(const enc_setup &st, uint32_t p, Coder &coder_io) {
  Coder coder = coder_io;  // the coder state stays in registers for the whole pass
  for (uint32_t y0 = 0, s = 0; y0 < st.height; y0 += 4, ++s) {
    uint32_t *wp      = st.ctx + (s + 1) * st.ctx_stride + 1;
    const int32_t *sp = st.samples + y0 * st.sample_stride;
    if (st.height - y0 >= 4)
      sigprop_stripe<Causal, Coder, true>(coder, st, wp, sp, 4, p);
    else
      sigprop_stripe<Causal, Coder, false>(coder, st, wp, sp, st.height - y0, p);
  }
  coder_io = coder;
}

template <bool Causal, class Coder, bool Full>
EBCOT_ENC_INLINE void magref_stripe(Coder &coder, const enc_setup &st, uint32_t *wp, const int32_t *sp,
                                    uint32_t rows, uint32_t p) {
  for (uint32_t x = 0; x < st.width; ++x, ++wp) {
    uint32_t w = *wp;
    // Samples that were significant before this bit-plane: σ = 1 and π = 0.
    const uint32_t todo = w & ebcot::SIGMA_SELF_ALL & ~(w >> ebcot::PI_TO_SIGMA_SHIFT);
    if (todo == 0) continue;
    const int32_t *col = sp + x;
    if (Full) {
      magref_sample<Causal>(coder, st, w, todo, col, 0, p);
      magref_sample<Causal>(coder, st, w, todo, col, 1, p);
      magref_sample<Causal>(coder, st, w, todo, col, 2, p);
      magref_sample<Causal>(coder, st, w, todo, col, 3, p);
    } else {
      for (uint32_t i = 0; i < rows; ++i) magref_sample<Causal>(coder, st, w, todo, col, i, p);
    }
    *wp = w;
  }
}

template <bool Causal, class Coder>
EBCOT_ENC_NOINLINE void encode_magref(const enc_setup &st, uint32_t p, Coder &coder_io) {
  Coder coder = coder_io;
  for (uint32_t y0 = 0, s = 0; y0 < st.height; y0 += 4, ++s) {
    uint32_t *wp      = st.ctx + (s + 1) * st.ctx_stride + 1;
    const int32_t *sp = st.samples + y0 * st.sample_stride;
    if (st.height - y0 >= 4)
      magref_stripe<Causal, Coder, true>(coder, st, wp, sp, 4, p);
    else
      magref_stripe<Causal, Coder, false>(coder, st, wp, sp, st.height - y0, p);
  }
  coder_io = coder;
}

template <bool Causal>
EBCOT_ENC_NOINLINE void encode_cleanup(const enc_setup &st, uint32_t p, mq_encoder &mq_io) {
  // Run mode needs all four samples' neighbourhoods insignificant; a vertically
  // causal neighbourhood does not see the row below the stripe.
  constexpr uint32_t run_mask = Causal ? ebcot::SIGMA_RUN_CAUSAL : ebcot::SIGMA_WINDOW;
  mq_encoder mq               = mq_io;
  for (uint32_t y0 = 0, s = 0; y0 < st.height; y0 += 4, ++s) {
    uint32_t *wp      = st.ctx + (s + 1) * st.ctx_stride + 1;
    const int32_t *sp = st.samples + y0 * st.sample_stride;
    if (st.height - y0 >= 4) {
      for (uint32_t x = 0; x < st.width; ++x, ++wp) {
        uint32_t w         = *wp;
        const int32_t *col = sp + x;
        uint32_t r         = 0;  // first row still to code
        if ((w & run_mask) == 0) {
          // Run mode: all four samples are insignificant with insignificant
          // neighbours.  Code whether any of them becomes significant and, if so,
          // the index of the first one (two UNIFORM bits, MSB first).
          uint32_t first = 4;
          for (uint32_t i = 0; i < 4; ++i) {
            if ((static_cast<uint32_t>(col[i * st.sample_stride]) >> p) & 1u) {
              first = i;
              break;
            }
          }
          if (first == 4) {
            mq.encode(LABEL_RUN, 0);
            continue;  // all four stay insignificant; the word is unchanged
          }
          mq.encode(LABEL_RUN, 1);
          mq.encode(LABEL_UNI, first >> 1);
          mq.encode(LABEL_UNI, first & 1u);
          encode_new_significance<Causal>(mq, st, wp, w, first,
                                          static_cast<uint32_t>(col[first * st.sample_stride]) >> 31);
          r = first + 1;
        }
        if (r == 0) cleanup_sample<Causal>(mq, st, wp, w, col, 0, p);
        if (r <= 1) cleanup_sample<Causal>(mq, st, wp, w, col, 1, p);
        if (r <= 2) cleanup_sample<Causal>(mq, st, wp, w, col, 2, p);
        if (r <= 3) cleanup_sample<Causal>(mq, st, wp, w, col, 3, p);
        *wp = w & ~ebcot::PI_ALL;
      }
    } else {
      const uint32_t rows = st.height - y0;
      for (uint32_t x = 0; x < st.width; ++x, ++wp) {
        uint32_t w         = *wp;
        const int32_t *col = sp + x;
        for (uint32_t i = 0; i < rows; ++i) cleanup_sample<Causal>(mq, st, wp, w, col, i, p);
        *wp = w & ~ebcot::PI_ALL;
      }
    }
  }
  mq_io = mq;
}

// Codes pass k (0 SPP, 1 MRP, 2 cleanup) of bit-plane p.
template <bool Causal>
void encode_pass(const enc_setup &st, uint32_t k, uint32_t p, bool is_raw, mq_encoder &mq,
                 raw_encoder &raw) {
  if (k == 0) {
    if (is_raw)
      encode_sigprop<Causal>(st, p, raw);
    else
      encode_sigprop<Causal>(st, p, mq);
  } else if (k == 1) {
    if (is_raw)
      encode_magref<Causal>(st, p, raw);
    else
      encode_magref<Causal>(st, p, mq);
  } else {
    encode_cleanup<Causal>(st, p, mq);
  }
}

// Prefixes for quality layers (a code-block with a p1_cut_record that asks for them): a cut
// that a later layer continues keeps the shortest prefix of the coded data that decodes it,
// p1_cut_point::pre.  At the end of every pass that does not end its codeword segment, the
// encoder takes a probe of its coder; once the code-block's data are final, the probes give
// the prefixes.
struct p1_prefix_probe {
  enum : uint8_t { MQ, MQ_ANY, RAW } kind = MQ;
  uint8_t n                               = 0;   // MQ: bytes of the interval's upper end, from `at`
  uint8_t b[8]                            = {};  // MQ: those bytes
  uint32_t seg_start                      = 0;   // where the pass's segment starts
  uint32_t at = 0;  // MQ: first byte the upper end can differ in; RAW: bytes needed
};

// Scratch (per thread) for the probes of n passes.
p1_prefix_probe *p1_probe_buffer(uint32_t n) {
  static thread_local std::vector<p1_prefix_probe> probes;
  if (probes.size() < n) probes.resize(n);
  return probes.data();
}

// Takes the probe of a pass that does not end its segment, which starts at seg_start in the
// code-block's data and at seg in the coder's buffer, from the coder of the pass (raw:
// BYPASS).  False if the probe does not fit.
bool p1_take_probe(p1_prefix_probe &pr, uint32_t seg_start, uint8_t *seg, bool raw_pass,
                   const mq_encoder &mq, const raw_encoder &raw) {
  pr.seg_start = seg_start;
  if (raw_pass) {
    pr.kind = p1_prefix_probe::RAW;
    pr.at   = seg_start + raw.needed_bytes();
    return true;
  }
  mq_encoder t        = mq;  // writes where the coder has yet to
  const uint32_t from = t.settled_bytes();
  const uint32_t to   = t.upper_end();
  if (to == 0) {
    pr.kind = p1_prefix_probe::MQ_ANY;
    return true;
  }
  if (to - from > sizeof(pr.b)) {
    open_htj2k::detail::warn("Part 1 code-block: a %u-byte interval end.", to - from);
    return false;
  }
  pr.kind = p1_prefix_probe::MQ;
  pr.at   = seg_start + from;
  pr.n    = static_cast<uint8_t>(to - from);
  std::memcpy(pr.b, seg + from, pr.n);
  return true;
}

// Sets pre of every pass from the probes, once the code-block's data (len bytes) are final.
// A segment cut after L bytes decodes as if 0xFF bytes followed (D.4.1); see
// mq_encoder::upper_end().
void p1_find_prefixes(p1_cut_point *passes, const p1_prefix_probe *probes, uint32_t num_passes,
                      const uint8_t *data, uint32_t len) {
  uint32_t seg_end = len;  // end of the segment of the passes below
  for (uint32_t q = num_passes; q-- > 0;) {
    p1_cut_point &pt = passes[q];
    if (pt.ends_segment) {
      seg_end = pt.pre = pt.keep;
      continue;
    }
    const p1_prefix_probe &pr = probes[q];
    uint32_t pre              = seg_end;
    if (pr.kind == p1_prefix_probe::MQ_ANY) {
      pre = std::min(pr.seg_start + 1, seg_end);  // any cut decodes; keep one byte
    } else if (pr.kind == p1_prefix_probe::RAW) {
      // The bytes that hold the pass's bits, less a final 0xFF, which reads as the fill.
      pre = std::min(pr.at, seg_end);
      if (pre > pr.seg_start && data[pre - 1] == 0xFFu) --pre;
    } else {
      for (uint32_t j = 0; j < pr.n; ++j) {
        const uint32_t i = pr.at + j;
        const uint8_t v  = (i < seg_end) ? data[i] : 0xFFu;
        if (v != pr.b[j]) {
          pre = std::min(i + 1, seg_end);
          break;
        }
      }
    }
    pt.pre = pre;
  }
}

}  // namespace

int32_t ebcot_encode(j2k_codeblock *const block, const uint8_t ROIshift) noexcept {
  if (ROIshift) {
    open_htj2k::detail::warn("Encoding with ROI is not supported.");
  }
  uint32_t or_val = 0;
  if (!block->pre_quantized)
    block->quantize(or_val);
  else
    or_val = block->pre_or_val;

  if (!or_val) {
    // Empty code-block: no passes, not included in any layer.
    block->length          = 0;
    block->pass_length[0]  = 0;
    block->num_passes      = 0;
    block->layer_passes[0] = 0;
    block->layer_start[0]  = 0;
    block->num_ZBP         = static_cast<uint8_t>(block->get_Mb() - 1);
    return 0;
  }

  // Rewrite the HT sample format as magnitude | sign << 31 and find the number of
  // magnitude bit-planes actually used.
  const uint32_t width  = block->size.x;
  const uint32_t height = block->size.y;
  const size_t stride   = block->blksampl_stride;
  p1_cut_record *const rec = block->cuts;  // the transcoder's: a truncation point per pass
  uint32_t or_mag          = 0;
  for (uint32_t y = 0; y < height; ++y) {
    int32_t *sp = block->sample_buf + y * stride;
    for (uint32_t x = 0; x < width; ++x) {
      const uint32_t s = static_cast<uint32_t>(sp[x]);
      uint32_t out     = 0;
      if (s & 0x80000000u) {
        const uint32_t v = s & 0x7FFFFFFFu;
        const uint32_t m = (v >> 1) + 1;
        out              = m | ((v & 1u) << 31);
        or_mag |= m;
      }
      sp[x] = static_cast<int32_t>(out);
    }
  }
  uint32_t msb_len  = 32 - count_leading_zeros(or_mag);
  const uint32_t Mb = block->get_Mb();
  if (msb_len > Mb) {
    // Not enough guard bits for this block's magnitudes; the stream would be
    // undecodable.  Saturate them to the M_b bit-planes the subband has: coding only the
    // lowest M_b planes would wrap them around, and with M_b = 0 there is no plane at all.
    open_htj2k::detail::warn("code-block magnitudes need %u bit-planes but M_b is %u; increase Qguard.",
                             msb_len, Mb);
    const uint32_t cap = (Mb >= 31) ? 0x7FFFFFFFu : (1u << Mb) - 1u;
    or_mag             = 0;
    for (uint32_t y = 0; y < height; ++y) {
      int32_t *sp = block->sample_buf + y * stride;
      for (uint32_t x = 0; x < width; ++x) {
        const uint32_t v = static_cast<uint32_t>(sp[x]);
        const uint32_t m = std::min(v & 0x7FFFFFFFu, cap);
        sp[x]            = static_cast<int32_t>(m ? (m | (v & 0x80000000u)) : 0u);
        or_mag |= m;
      }
    }
    if (or_mag == 0) {
      // M_b = 0: an empty code-block, as above.
      block->length          = 0;
      block->pass_length[0]  = 0;
      block->num_passes      = 0;
      block->layer_passes[0] = 0;
      block->layer_start[0]  = 0;
      block->num_ZBP         = 0;
      return 0;
    }
    msb_len = 32 - count_leading_zeros(or_mag);
  }

  // Packed stripe-column state: one word per column with a one-word border left
  // and right and a one-stripe border above and below, all zero.
  const size_t ctx_stride = block->block_contexts_stride;
  const size_t nwords     = (static_cast<size_t>((height + 3) / 4) + 2) * ctx_stride;
  static thread_local std::vector<uint32_t> ctx_words;
  if (ctx_words.size() < nwords) ctx_words.resize(nwords);
  std::memset(ctx_words.data(), 0, nwords * sizeof(uint32_t));
  static thread_local uint8_t out_buf[MAX_SEGMENT_BYTES + 16];

  const enc_setup st   = {ctx_words.data(),
                          ctx_stride,
                          block->sample_buf,
                          stride,
                          width,
                          height,
                          sig_LUT9_table.data[block->get_orientation()]};
  const uint32_t modes = block->Cmodes;
  const bool causal    = (modes & CAUSAL) != 0;
  const bool bypass    = (modes & BYPASS) != 0;
  const bool reset     = (modes & RESET) != 0;
  const bool restart   = (modes & RESTART) != 0;
  const bool erterm    = (modes & ERTERM) != 0;
  const bool segmark   = (modes & SEGMARK) != 0;

  // The most significant bit-plane has a cleanup pass only.  With a record the passes stop
  // at the cleanup pass of bit-plane rec->p_coded: no cut reaches below.
  const uint32_t p_low      = (rec != nullptr) ? std::min<uint32_t>(rec->p_coded, msb_len - 1) : 0;
  const uint32_t num_passes = 3 * (msb_len - p_low) - 2;
  block->ensure_pass_capacity(static_cast<uint8_t>(num_passes));
  if (rec != nullptr) {
    rec->points     = MAKE_UNIQUE<p1_cut_point[]>(num_passes);
    rec->num_points = static_cast<uint8_t>(num_passes);
  }
  p1_prefix_probe *const probes = (rec != nullptr && rec->prefixes) ? p1_probe_buffer(num_passes) : nullptr;
  mq_encoder mq(out_buf);
  mq.init_states_for_all_contexts();
  raw_encoder raw;
  uint32_t len      = 0;     // bytes of the segments terminated so far
  bool segment_open = true;  // the MQ coder above has started the first segment
  uint32_t z        = 0;     // pass index
  for (uint32_t p = msb_len; p-- > p_low;) {
    for (uint32_t k = (p == msb_len - 1) ? 2 : 0; k < 3; ++k, ++z) {  // 0 SPP, 1 MRP, 2 cleanup
      const bool is_raw = bypass && k < 2 && z >= BYPASS_FIRST_RAW_PASS;
      if (!segment_open) {
        if (is_raw)
          raw.init(out_buf + len);
        else
          mq.init(out_buf + len);
        segment_open = true;
      }
      if (reset && z > 0) mq.init_states_for_all_contexts();
      if (causal)
        encode_pass<true>(st, k, p, is_raw, mq, raw);
      else
        encode_pass<false>(st, k, p, is_raw, mq, raw);
      if (k == 2 && segmark) {  // the segmentation symbol 1010 (D.5)
        mq.encode(LABEL_UNI, 1);
        mq.encode(LABEL_UNI, 0);
        mq.encode(LABEL_UNI, 1);
        mq.encode(LABEL_UNI, 0);
      }

      // Codeword segment boundaries (Tables D.8 and D.9): every pass with
      // RESTART; with BYPASS, the fourth cleanup pass, each raw magnitude
      // refinement pass and each later cleanup pass; and always the last pass.
      const bool terminate =
          restart || z == num_passes - 1
          || (bypass && (z == BYPASS_FIRST_RAW_PASS - 1 || (z >= BYPASS_FIRST_RAW_PASS && k != 0)));
      uint32_t seg_len = 0;
      if (terminate) {
        if (is_raw)
          seg_len = raw.terminate(erterm);
        else
          seg_len = erterm ? mq.erterm() : mq.flush();
        len += seg_len;
        segment_open = false;
        if (len > MAX_SEGMENT_BYTES) {
          open_htj2k::detail::warn("Part 1 code-block of %u bytes exceeds the 16-bit limit.", len);
          return -1;
        }
      }
      // A segment's length sits on its last pass; the packet header signals the
      // sum over each segment's passes.
      block->pass_length[z] = seg_len;

      // With a record: where a cut after this pass ends.  A terminated pass ends its
      // segment; otherwise a copy of the coder terminates the segment here, into the
      // bytes the real coder has yet to write, and the bytes it changes are kept.
      if (rec != nullptr) {
        p1_cut_point &pt = rec->points[z];
        pt.ends_segment  = terminate;
        if (terminate) {
          pt.keep     = len;
          pt.tail_len = 0;
        } else {
          uint8_t *seg     = out_buf + len;
          uint32_t settled = 0, end = 0;
          if (is_raw) {
            raw_encoder t = raw;
            settled       = raw.settled_bytes();
            end           = t.terminate(erterm);
          } else {
            mq_encoder t = mq;
            settled      = mq.settled_bytes();
            end          = erterm ? t.erterm() : t.flush();
          }
          settled     = std::min(settled, end);
          pt.keep     = len + settled;
          pt.tail_len = static_cast<uint8_t>(end - settled);
          if (pt.tail_len > sizeof(pt.tail)) {
            open_htj2k::detail::warn("Part 1 code-block: a %u-byte termination.", pt.tail_len);
            return -1;
          }
          std::memcpy(pt.tail, seg + settled, pt.tail_len);
          if (probes != nullptr && !p1_take_probe(probes[z], len, seg, is_raw, mq, raw)) return -1;
        }
      }
    }
  }

  if (probes != nullptr) p1_find_prefixes(rec->points.get(), probes, num_passes, out_buf, len);

  block->pass_length_count = static_cast<uint8_t>(num_passes);
  block->set_compressed_data(out_buf, static_cast<uint16_t>(len), 0);
  block->length          = len;
  block->num_passes      = static_cast<uint8_t>(num_passes);
  block->layer_passes[0] = static_cast<uint8_t>(num_passes);
  block->layer_start[0]  = 0;
  block->num_ZBP         = static_cast<uint8_t>(Mb - msb_len);
  return static_cast<int32_t>(len);
}
}  // namespace open_htj2k
