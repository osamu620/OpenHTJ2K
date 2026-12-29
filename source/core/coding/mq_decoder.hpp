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

#pragma once

#include <cstdint>
#if defined(_MSC_VER)
  #include <intrin.h>
#endif
#include "open_htj2k_typedef.hpp"
#include "utils.hpp"

// Keeps a symbol out of the shared library's interface so that calls to it inside the
// library are direct rather than through the PLT.
#if defined(__GNUC__) && !defined(_WIN32)
  #define OPENHTJ2K_INTERNAL __attribute__((visibility("hidden")))
#else
  #define OPENHTJ2K_INTERNAL
#endif

namespace open_htj2k {

// #define MQNAIVE
// #define CDP

class mq_decoder {
 public:
  int32_t A;  // was uint16_t
  int32_t t;  // was uint8_t
  // Lower-bound interval
#if defined(CDP)
  int32_t C;  // the CDP implementation relies on its sign
  int32_t D;  // only for CDP implementation
#else
  // Unsigned: a valid codeword keeps C below A (< 2^24), but the bytes of a corrupt one
  // can push it past 2^31 as the renormalization shifts it up, which int32_t cannot hold.
  uint32_t C;
#endif
  // Temporary byte register
  int32_t T;  // was uint8_t
  // position in byte-stream
  uint32_t L;
  // start position in byte-stream
  OPENHTJ2K_MAYBE_UNUSED uint32_t L_start;
  // position of current codeword segment boundary
  uint32_t Lmax;
  // dynamic table for context
  uint16_t dynamic_table[2][19];
  // Byte-stream buffer
  uint8_t const *byte_buffer;
#if !defined(CDP) && !defined(MQNAIVE)
  // Branch-free MQ decoder: C and A are scaled so that their 16 active bits are bits 48..63
  // of a 64-bit word.  Up to 47 bits read ahead sit under C, with a 1-bit sentinel below
  // them that tracks how many there are.  A context holds its state index (state << 1 |
  // MPS) in the low byte and that state's Qe in bits 48..63, so that a decision starts from
  // the context alone and the lookup of the next state runs beside it.
  uint64_t a64, c64;
  uint64_t cx[19];
  // The read position, kept outside the decoder (decode_passes() owns it) so that refill()
  // takes no address within the decoder and a pass's copy of a64/c64/cx can live in registers.
  struct input {
    const uint8_t *seg;
    uint32_t pos, len, marker;
  };
  input *in;
  OPENHTJ2K_INTERNAL static uint64_t refill(uint64_t c, input &in);
  // Whether the next two decisions in context `label` are certain to be the MPS 0 with no
  // renormalisation, the least for which skip_zeros() saves work.
  inline bool can_skip_two(uint8_t label) const {
    const uint64_t was = cx[label];
    const uint64_t p2  = (was & (uint64_t{0xFFFF} << 48)) << 1;  // 2 Qe: no Qe reaches 0x8000
    // A is at least 0x8000 between decisions, so A - 0x8000 does not wrap.
    return (was & 1) == 0 && c64 >= p2 && a64 - (uint64_t{1} << 63) >= p2;
  }
  // Takes up to n decisions in context `label` at once where each is certain to be the
  // MPS (0) with no renormalisation: C >= k*Qe and A - k*Qe >= 0x8000.
  // Returns how many it took.
  inline uint32_t skip_zeros(uint8_t label, uint32_t n) {
    const uint64_t was = cx[label];
    if (was & 1) return 0;
    const uint32_t qe    = static_cast<uint32_t>(was >> 48);
    const uint32_t ah    = static_cast<uint32_t>(a64 >> 48);
    const uint32_t above = ah > 0x8000 ? ah - 0x8000 : 0;
    const uint32_t ch    = static_cast<uint32_t>(c64 >> 48);
    const uint32_t room  = ch < above ? ch : above;
    uint32_t k           = room / qe;
    if (k > n) k = n;
    const uint64_t taken = static_cast<uint64_t>(k * qe) << 48;
    a64 -= taken;
    c64 -= taken;
    return k;
  }
#endif
  explicit mq_decoder(const uint8_t *buf);
  void fill_LSBs();
  void init(uint32_t buf_pos, uint32_t segment_length, bool is_bypass);
  void init_states_for_all_contexts();
  void renormalize_once();
  void renormalize();
  uint8_t decode(uint8_t label);
  uint8_t get_raw_symbol();
  void finish();
};

// The per-symbol routines are defined here so that the coding-pass loops in
// block_decoding.cpp can inline them and keep the coder state in registers.
#if defined(MQNAIVE)
  #define MQMINOFF 0
#else
  #define MQMINOFF 8
#endif
static constexpr int32_t Areg_min = 1 << (15 + MQMINOFF);

// static table for state transition (32bits)
// Xs (1bit), Sigma_mps (6bit in 7bit),Sigma_lps (6bit in 8bit), Qe (16bit)
static constexpr uint32_t static_table[47] = {
    0x81015601, 0x02063401, 0x03091801, 0x040c0ac1, 0x051d0521, 0x26210221, 0x87065601, 0x080e5401,
    0x090e4801, 0x0a0e3801, 0x0b113001, 0x0c122401, 0x0d141c01, 0x1d151601, 0x8f0e5601, 0x100e5401,
    0x110f5101, 0x12104801, 0x13113801, 0x14123401, 0x15133001, 0x16132801, 0x17142401, 0x18152201,
    0x19161c01, 0x1a171801, 0x1b181601, 0x1c191401, 0x1d1a1201, 0x1e1b1101, 0x1f1c0ac1, 0x201d09c1,
    0x211e08a1, 0x221f0521, 0x23200441, 0x242102a1, 0x25220221, 0x26230141, 0x27240111, 0x28250085,
    0x29260049, 0x2a270025, 0x2b280015, 0x2c290009, 0x2d2a0005, 0x2d2b0001, 0x2e2e5601};

inline void mq_decoder::renormalize() {
  int32_t n = static_cast<int32_t>(count_leading_zeros(static_cast<uint32_t>(A))) - 8;
  if (t == 0) {
    fill_LSBs();
  }
  if (n <= t) {
    A <<= n;
    C <<= n;
    t -= n;
  } else {
    A <<= t;
    C <<= t;
    n -= t;
    t = 0;
    do {
      fill_LSBs();
      int32_t shift = (n <= t) ? n : t;
      A <<= shift;
      C <<= shift;
      t -= shift;
      n -= shift;
    } while (n > 0);
  }
}

inline void mq_decoder::fill_LSBs() {
  t = 8;
  if (L == Lmax || (T == 0xFF && byte_buffer[L] > 0x8F)) {
    // Codeword exhausted; fill C with 1's from now on
    C += 0xFF;
  } else {
    if (T == 0xFF) {
      t = 7;
    }
    T = byte_buffer[L];
    L++;
    C += static_cast<uint32_t>(T) << (8 - t);
  }
}

#if !defined(CDP) && !defined(MQNAIVE)
namespace mq_fast {
static constexpr uint64_t QE = 0xFFFFull << 48;
// a is never 0 here (it holds at least Qe << 48)
static inline int clz64(uint64_t a) {
  #if defined(_MSC_VER)
  unsigned long i;
    #if defined(_M_IX86) || defined(_M_ARM)  // no 64-bit scan on 32-bit targets
  if (_BitScanReverse(&i, static_cast<unsigned long>(a >> 32))) return 31 - static_cast<int>(i);
  _BitScanReverse(&i, static_cast<unsigned long>(a));
  return 63 - static_cast<int>(i);
    #else
  _BitScanReverse64(&i, a);
  return 63 - static_cast<int>(i);
    #endif
  #else
  return __builtin_clzll(a);
  #endif
}
static inline int ctz64(uint64_t c) {
  #if defined(_MSC_VER)
  unsigned long i;
    #if defined(_M_IX86) || defined(_M_ARM)
  if (_BitScanForward(&i, static_cast<unsigned long>(c))) return static_cast<int>(i);
  _BitScanForward(&i, static_cast<unsigned long>(c >> 32));
  return 32 + static_cast<int>(i);
    #else
  _BitScanForward64(&i, c);
  return static_cast<int>(i);
    #endif
  #else
  return __builtin_ctzll(c);
  #endif
}
constexpr uint64_t cx_of(uint32_t idx) {
  return (static_cast<uint64_t>(static_table[idx >> 1] & 0xFFFF) << 48) | idx;
}
// What a context becomes after an MPS (NMPS) or an LPS (NLPS, with the MPS switched if Xs
// is set) that renormalises.
constexpr uint64_t after_mps(uint32_t idx) {
  return cx_of(((static_table[idx >> 1] >> 24) & 0x3F) << 1 | (idx & 1));
}
constexpr uint64_t after_lps(uint32_t idx) {
  return cx_of(((static_table[idx >> 1] >> 16) & 0x3F) << 1 | ((idx & 1) ^ (static_table[idx >> 1] >> 31)));
}
  // By state index, what the context becomes: itself, NMPS or NLPS.  Macros list the rows,
  // because a C++11 constexpr function cannot loop.
  #define MQ_NEXT_1(i) \
    { cx_of(i), after_mps(i), after_lps(i), 0 }
  #define MQ_NEXT_2(i) MQ_NEXT_1(i), MQ_NEXT_1((i) + 1)
  #define MQ_NEXT_10(i) \
    MQ_NEXT_2(i), MQ_NEXT_2((i) + 2), MQ_NEXT_2((i) + 4), MQ_NEXT_2((i) + 6), MQ_NEXT_2((i) + 8)
static constexpr uint64_t NEXT[94][4] = {MQ_NEXT_10(0),  MQ_NEXT_10(10), MQ_NEXT_10(20), MQ_NEXT_10(30),
                                         MQ_NEXT_10(40), MQ_NEXT_10(50), MQ_NEXT_10(60), MQ_NEXT_10(70),
                                         MQ_NEXT_10(80), MQ_NEXT_2(90),  MQ_NEXT_2(92)};
  #undef MQ_NEXT_10
  #undef MQ_NEXT_2
  #undef MQ_NEXT_1
}  // namespace mq_fast

inline uint8_t mq_decoder::decode(uint8_t label) {
  using namespace mq_fast;
  const uint64_t was = cx[label];
  const uint64_t qe  = was & QE;
  const uint64_t *nx = NEXT[was & 0x7F];
  const uint64_t a0  = a64 - qe;
  const bool lower   = c64 < qe;
  // The choices below are made with masks and an index: in busy blocks they are hard to
  // predict, and GCC compiles conditional expressions here to branches.
  const uint64_t low = uint64_t{0} - static_cast<uint64_t>(lower);
  const uint64_t c   = c64 - (qe & ~low);
  const uint64_t a   = a0 ^ ((a0 ^ qe) & low);
  const bool lps     = lower == (a0 >= qe);
  const int n        = mq_fast::clz64(a);
  // An LPS always renormalises, so the two conditions add up to an index: 0 for an MPS that
  // does not renormalise, 1 for one that does, 2 for an LPS.
  cx[label] = nx[((a >> 63) ^ 1) + static_cast<uint64_t>(lps)];
  a64       = a << n;
  c64       = c << n;
  if (static_cast<uint32_t>(c64) == 0) c64 = refill(c64, *in);
  return static_cast<uint8_t>((was & 1) ^ static_cast<uint64_t>(lps));
}
#endif

inline uint8_t mq_decoder::get_raw_symbol() {
  if (t == 0) {
    t = 8;
    if (L == Lmax) {
      T = 0xFF;
    } else {
      if (T == 0xFF) {
        t = 7;
      }
      T = byte_buffer[L];
      L++;
    }
  }
  t--;
  return ((T >> t) & 1);
}
}  // namespace open_htj2k
