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

#include "j2kmarkers.hpp"
#include "planar_output_desc.hpp"

#include <atomic>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <new>

namespace open_htj2k {

// HT encoder sample form of a quantized coefficient t: 0 when t == 0,
// otherwise ((|t| - 1) << 1) + sign with bit 31 set as the significance flag.
// ORs |t| into or_acc.  Branchless, so the scalar loops calling it vectorize.
// INT32_MIN (what an out-of-range float converts to) becomes 0, as in the
// SIMD versions.
static inline int32_t htj2k_magsgn(int32_t t, uint32_t &or_acc) {
  const uint32_t neg = static_cast<uint32_t>(t) >> 31;
  const uint32_t mag = (neg ? 0U - static_cast<uint32_t>(t) : static_cast<uint32_t>(t)) & 0x7FFFFFFFU;
  or_acc |= mag;
  const uint32_t nz = (mag != 0) ? 0xFFFFFFFFU : 0U;
  return static_cast<int32_t>(((((mag - 1U) << 1) + neg) | 0x80000000U) & nz);
}
#if defined(OPENHTJ2K_ENABLE_SSE2)
// htj2k_magsgn() in the four lanes of an SSE2 register (utils.hpp); ORs the magnitudes
// into vor.
static inline __m128i htj2k_magsgn_sse2(__m128i t, __m128i &vor) {
  const __m128i s = _mm_srai_epi32(t, 31);
  const __m128i m = _mm_and_si128(_mm_sub_epi32(_mm_xor_si128(t, s), s), _mm_set1_epi32(0x7FFFFFFF));
  vor             = _mm_or_si128(vor, m);
  const __m128i v =
      _mm_add_epi32(_mm_slli_epi32(_mm_sub_epi32(m, _mm_set1_epi32(1)), 1), _mm_srli_epi32(t, 31));
  return _mm_andnot_si128(_mm_cmpeq_epi32(m, _mm_setzero_si128()),
                          _mm_or_si128(v, _mm_set1_epi32(INT32_MIN)));
}
// Whether a lane of v is not zero.
static inline bool any_nonzero_sse2(__m128i v) {
  return _mm_movemask_epi8(_mm_cmpeq_epi32(v, _mm_setzero_si128())) != 0xFFFF;
}
#endif

/********************************************************************************
 * cblk_data_pool — monotonic bump allocator for HTJ2K codeblock bitstreams
 *
 * Single-threaded bump allocator for HTJ2K encoder compressed bitstreams.
 * Each encoder thread owns its own instance via a per-thread slot (g_tl_pool_slot),
 * so no synchronisation is needed — bump() and trim() are plain arithmetic.
 * Replaces ~11,520 individual malloc() calls per 4K tile with a handful of 2 MB slabs.
 *******************************************************************************/
class cblk_data_pool {
  // Slabs start small and double up to 2 MB.  A tile keeps its pools (one per thread that
  // codes its code-blocks) until the codestream is written, so a fixed 2 MB first slab
  // reserved up to (threads + 1) x 2 MB per tile: about 88 GB for 11008 tiles with 4
  // threads, which exhausted the commit limit on Windows.
  static constexpr size_t SLAB_BYTES     = 2u << 20;   // largest slab
  static constexpr size_t MIN_SLAB_BYTES = 16u << 10;  // first slab
  struct Slab {
    uint8_t *ptr;
    size_t used;
    size_t cap;
  };
  std::vector<Slab> slabs;
  size_t next_cap = MIN_SLAB_BYTES;

 public:
  cblk_data_pool() { slabs.reserve(16); }
  cblk_data_pool(const cblk_data_pool &)            = delete;
  cblk_data_pool &operator=(const cblk_data_pool &) = delete;

  ~cblk_data_pool() {
    for (auto &s : slabs) free(s.ptr);
  }

  // Allocate n bytes (rounded to 8-byte alignment).  NOT thread-safe.
  uint8_t *bump(size_t n) {
    n = (n + 7u) & ~7u;
    if (slabs.empty() || slabs.back().used + n > slabs.back().cap) {
      const size_t cap = (n > next_cap) ? n : next_cap;
      auto *ptr        = static_cast<uint8_t *>(malloc(cap));
      if (ptr == nullptr) throw std::bad_alloc();
      slabs.push_back({ptr, 0u, cap});
      if (next_cap < SLAB_BYTES) next_cap *= 2;
    }
    uint8_t *p = slabs.back().ptr + slabs.back().used;
    slabs.back().used += n;
    return p;
  }

  // Release the last n bytes of the most-recent bump() (must still be in the same slab).
  void trim(size_t n) noexcept {
    if (!slabs.empty() && slabs.back().used >= n) slabs.back().used -= n;
  }

  // Reset all slabs to empty, keeping the allocated pages so they are already
  // faulted-in for the next tile encode (avoids repeated mmap/munmap overhead).
  void reset() noexcept {
    // Collapse to one slab, the largest, to bound long-term memory footprint.
    if (slabs.size() > 1) {
      size_t keep = 0;
      for (size_t i = 1; i < slabs.size(); ++i)
        if (slabs[i].cap > slabs[keep].cap) keep = i;
      for (size_t i = 0; i < slabs.size(); ++i)
        if (i != keep) free(slabs[i].ptr);
      slabs[0] = slabs[keep];
      slabs.resize(1);
    }
    for (auto &s : slabs) s.used = 0;
  }
};

/********************************************************************************
 * j2k_region
 *******************************************************************************/
class j2k_region {
 public:
  // top-left coordinate (inclusive) of a region in the reference grid
  element_siz pos0;
  // bottom-right coordinate (exclusive) of a region in the reference grid
  element_siz pos1;
  // width for line buffer
  uint32_t stride;

  // return top-left coordinate (inclusive)
  OPENHTJ2K_NODISCARD element_siz get_pos0() const { return pos0; }
  // return bottom-right coordinate (exclusive)
  OPENHTJ2K_NODISCARD element_siz get_pos1() const { return pos1; }
  // get size of a region
  void get_size(element_siz &out) const {
    out.x = pos1.x - pos0.x;
    out.y = pos1.y - pos0.y;
  }
  // set top-left coordinate (inclusive)
  void set_pos0(element_siz in) { pos0 = in; }
  // set bottom-right coordinate (exclusive)
  void set_pos1(element_siz in) { pos1 = in; }
  j2k_region() = default;
  j2k_region(element_siz p0, element_siz p1) : pos0(p0), pos1(p1), stride(round_up(pos1.x - pos0.x, 32U)) {}
};

class ht_rc_state;

/********************************************************************************
 * Rate control (EXPERIMENTAL): measurements and coded set of an HT code-block
 *******************************************************************************/
// One bit-plane j of an HT code-block, over the magnitudes m of its samples (in steps of
// the code-block's base step): C counts the samples with m >= 2^j and CQ the quads (2 x 2)
// holding one; E2 sums (2m + 1)^2 over the samples with 0 < m < 2^j (twice their error when
// left out); R2 sums the square of 2(m mod 2^j) + 1 - 2^j (twice the error after a cleanup
// pass at plane j) over the samples with m >= 2^j, and R2up the same over m >= 2^(j + 1).
// For the HT set at cleanup plane j (j >= 1), Nsp counts the samples its SigProp pass codes
// a bit for and Nnew the samples it makes significant.
struct ht_rd_plane {
  uint32_t C, CQ;
  uint32_t Nsp, Nnew;
  double E2, R2, R2up;
};

// An HT set coded at cleanup plane p has three truncation points: the cleanup pass alone,
// with the SigProp pass of plane p - 1, and with SigProp and MagRef.  The rate control
// keeps their exact lengths and distortions, and the measurements that model the sets at
// the planes above (ht_rate_control.cpp).  Distortions are sums of squared errors in steps.
// A truncation point of a Part 1 (EBCOT) code-block: the end of one coding pass.  Cut
// there, the code-block keeps the first `keep` bytes of its codeword segments and ends
// the last one with the tail_len bytes in tail, which terminate it at that pass;
// ends_segment tells whether the encoder terminated a segment there (keep is then the
// segment's end).  D is the squared error left after the pass, in the units of
// ht_rd_plane (doubled errors).  With quality layers, a cut that later layers continue
// cannot be terminated: `pre` is the length of the shortest prefix of the coded data that
// decodes every pass up to this one (keep when the pass ends a segment).
struct p1_rd_pass {
  uint32_t keep     = 0;
  uint32_t pre      = 0;
  double D          = 0;
  uint8_t tail_len  = 0;
  bool ends_segment = false;
  uint8_t tail[6]   = {};
};

struct ht_rd_info {
  // Set when the code-blocks are registered.
  double w     = 0;  // weight of a squared error in the image
  uint16_t cls = 0;  // subband class of the threshold estimate
  // A Part 1 code-block: its truncation points, one per coding pass (ebcot_encode), and
  // D2zero holds the squared error left with none.  Its passes are coded down to the
  // cleanup pass of bit-plane p_coded; p1_zbp is its number of missing bit-planes.
  std::unique_ptr<p1_rd_pass[]> p1;
  uint8_t p1_passes = 0;
  uint8_t p1_zbp    = 0;
  bool p1_prefix    = false;  // record the prefix lengths (quality layers)
  // Measurement (ht_rd_stats).
  uint8_t msb     = 0;  // magnitude bit-planes (0: nothing significant)
  uint8_t j0      = 0;  // first plane measured; planes[j - j0] for j0 <= j < msb
  uint32_t nquads = 0;
  double D2zero   = 0;  // sum of (2m + 1)^2 over the samples with m > 0
  std::unique_ptr<ht_rd_plane[]> planes;
  // The model's convex hull for the threshold estimate: (slope bin, rate) of each step.
  std::unique_ptr<std::pair<uint16_t, double>[]> steps;
  uint8_t nsteps = 0;
  // The coded set (ht_rd_code; replaced when the set is transcoded).
  double lambda   = 0;  // threshold the set is coded for
  uint8_t p_coded = 0;
  uint8_t sp_tail = 0;      // last byte of the refinement segment cut after SigProp
  bool refined    = false;  // the coded set has its SigProp and MagRef passes
  bool skipped    = false;  // not coded at all: left out at any threshold near the estimate
  uint32_t Lcup = 0, Lsp = 0, Lref = 0;
  double Dcup = 0, Dsp = 0, Dmr = 0;
  // Scheduling: counters the coding of the code-block decrements (nullptr: none), and
  // whether its measuring is done.
  std::atomic<int> *slot_cnt = nullptr, *done_cnt = nullptr;
  std::atomic<bool> measured{false};
};

// Lengths an HT set's refinement passes report to the rate control.
struct ht_refinement_info {
  uint32_t Lsp    = 0;        // refinement segment cut after SigProp
  uint8_t sp_tail = 0;        // its last byte, which differs from the full segment's
  uint64_t *newly = nullptr;  // optional: per stripe word, the samples SigProp made significant
};

/********************************************************************************
 * j2k_codeblock
 *******************************************************************************/
class j2k_codeblock : public j2k_region {
 public:
  const element_siz size;

 private:
  uint8_t *compressed_data;
  uint8_t *current_address;
  const uint8_t band;
  uint8_t M_b;
  OPENHTJ2K_MAYBE_UNUSED const uint32_t index;
  // When true, compressed_data was bump-allocated by a cblk_data_pool owned by
  // j2k_tile. The destructor must NOT free it; the pool manages the lifetime.
  bool compressed_is_pooled = false;

 public:
  int32_t *sample_buf;
  size_t blksampl_stride;
  // Per-sample state of the HT block decoder and encoder.  Part 1 (EBCOT) decoding
  // does not use it; its state lives in block_contexts.
  uint8_t *block_states;
  size_t blkstate_stride;
  // Part 1 EBCOT: packed 32-bit context word per stripe column (book §17.1.2).
  // One uint32_t per stripe column (4 rows × 1 col) of σ/χ̂/μ/π state, with a
  // 1-stripe border above/below and a 1-column border left/right; see
  // ebcot_context.hpp. Used only by j2k_decode (HT decode leaves it nullptr).
  uint32_t *block_contexts;
  size_t block_contexts_stride;
  sprec_t *band_buf;
  const uint32_t band_stride;
  OPENHTJ2K_MAYBE_UNUSED const uint8_t R_b;
  const uint8_t transformation;
  bool dequant_i32 = false;
  const float stepsize;

  const uint16_t num_layers;

  uint32_t length;
  uint16_t Cmodes;
  uint8_t num_passes;
  uint8_t num_ZBP;
  uint8_t fast_skip_passes;
  uint8_t Lblock;
  static constexpr uint8_t PASS_LEN_INLINE = 4;
  uint32_t pass_length_store[PASS_LEN_INLINE];
  uint32_t *pass_length = pass_length_store;
  uint8_t pass_length_count;
  // Decoder: the coding passes the packet being read adds (parse_packet_header), until
  // create_compressed_buffer() or skip_compressed_buffer() takes them.  The decoder keeps
  // no per-layer state: a layer's passes start at num_passes minus these.
  uint8_t dec_layer_passes = 0;
  // Decoder: the passes whose data the codestream holds, when a packet's data for this
  // code-block was cut short (create_compressed_buffer() returned true); otherwise
  // ALL_PASSES_HAVE_DATA.  The passes after them are dropped once the tile's packets are
  // read (drop_passes_without_data()); until then num_passes keeps counting them, as the
  // packet headers that follow are read with it.
  static constexpr uint8_t ALL_PASSES_HAVE_DATA = 0xFF;  // above any pass count (at most 164)
  uint8_t dec_passes_with_data                  = ALL_PASSES_HAVE_DATA;
  // Encoder: the passes of each quality layer and the pass each starts at.  Non-owning:
  // pooled by the owning j2k_precinct_subband.  nullptr in the decoder.
  uint8_t *layer_start;
  uint8_t *layer_passes;
  bool already_included;
  bool refsegment;
  bool pre_quantized = false;
  // HT only: code the cleanup pass this many bit-planes above the LSB and refine
  // the plane below it with the HT SigProp and MagRef passes (0 = cleanup only).
  // Clamped per block so that the cleanup pass keeps a significant sample.
  uint8_t ht_refine_planes = 0;
  // HT only, when writing packet headers: the placeholder passes in front of the HT cleanup
  // pass (3 P0 of ISO/IEC 15444-15, B.3), which is then pass ht_phld_passes.  They count in
  // num_passes, layer_passes[] and pass_length[] (with no bytes).  The encoder codes none; the
  // transcoder uses them to keep the quality layers of a Part 1 codestream.
  uint8_t ht_phld_passes = 0;
  uint32_t pre_or_val    = 0;
  // Rate control (EXPERIMENTAL): the truncation points of this HT code-block, or nullptr
  // when the encoder does not truncate to a target size.
  ht_rd_info *rd = nullptr;

  j2k_codeblock(const uint32_t &idx, uint8_t orientation, uint8_t M_b, uint8_t R_b, uint8_t transformation,
                float stepsize, uint32_t band_stride, sprec_t *ibuf, uint32_t offset,
                const uint16_t &numlayers, const uint8_t &codeblock_style, const element_siz &p0,
                const element_siz &p1, const element_siz &s);
  ~j2k_codeblock() {
    if (compressed_data != nullptr && !compressed_is_pooled) {
      free(compressed_data);
    }
    if (pass_length != pass_length_store) delete[] pass_length;
  }

  // Encoder: the bytes of the compressed data that quality layer l carries, from the
  // passes of each layer (layer_passes[]) and the lengths in pass_length[].
  void layer_bytes(uint16_t l, uint32_t &start, uint32_t &len) const;

  void ensure_pass_capacity(uint8_t n) {
    if (n <= PASS_LEN_INLINE || pass_length != pass_length_store) return;
    auto *heap = new uint32_t[128]();
    std::memcpy(heap, pass_length_store, PASS_LEN_INLINE * sizeof(uint32_t));
    pass_length = heap;
  }
  //  void modify_state(const std::function<void(uint8_t &, uint8_t)> &callback, uint8_t val, int16_t j1,
  //                    int16_t j2) {
  //    callback(
  //        block_states[static_cast<uint32_t>(j1 + 1) * (blkstate_stride) + static_cast<uint32_t>(j2 + 1)],
  //        val);
  //  }
  //  uint8_t get_state(const std::function<uint8_t(uint8_t &)> &callback, int16_t j1, int16_t j2) const {
  //    return (uint8_t)callback(
  //        block_states[static_cast<uint32_t>(j1 + 1) * (blkstate_stride) + static_cast<uint32_t>(j2 +
  //        1)]);
  //  }
  OPENHTJ2K_NODISCARD uint8_t get_orientation() const { return band; }

  //  OPENHTJ2K_NODISCARD uint8_t get_context_label_sig(const uint32_t &j1, const uint32_t &j2) const;
  //  OPENHTJ2K_NODISCARD uint8_t get_signLUT_index(const uint32_t &j1, const uint32_t &j2) const;
  OPENHTJ2K_NODISCARD uint8_t get_Mb() const;
  // A region-of-interest shift adds this many magnitude bit-planes to the block (the transcoder
  // codes the shifted indices, so the HT block coder counts them in M_b).
  void add_ROIshift(uint8_t s) { M_b = static_cast<uint8_t>(M_b + s); }
  uint8_t *get_compressed_data();
  // Rate control: take the compressed data out of the code-block (pooled: owned by a
  // cblk_data_pool, otherwise malloc'ed and now the caller's), or put data in.
  uint8_t *detach_compressed_data(bool &pooled) {
    uint8_t *p           = compressed_data;
    pooled               = compressed_is_pooled;
    compressed_data      = nullptr;
    current_address      = nullptr;
    compressed_is_pooled = false;
    return p;
  }
  void attach_compressed_data(uint8_t *buf, bool pooled) {
    compressed_data      = buf;
    current_address      = buf;
    compressed_is_pooled = pooled;
  }
  void set_compressed_data(uint8_t *buf, uint16_t size, uint16_t Lref = 0);
  // Copies an HT refinement segment of Lref bytes after the cleanup segment of
  // `length` bytes, into the space set_compressed_data() reserved for it, and
  // returns the unused part of that reservation to the code-block data pool.
  void append_refinement_segment(const uint8_t *buf, uint32_t Lref, uint32_t reserved);
  // Attaches the data of the passes the packet just read added.  Returns true when that
  // data runs past the bytes left (a truncated codestream, or a malformed length): the
  // code-block then keeps only the passes before them, those of the earlier packets, and
  // the caller has drop_passes_without_data() called once the tile's packets are read.
  bool create_compressed_buffer(buf_chain *tile_buf, const uint16_t &layer);
  // Lowers num_passes to the passes whose data create_compressed_buffer() attached.
  void drop_passes_without_data();
  // JPIP precinct-mask path: consume the packet body bytes belonging to this
  // layer from tile_buf (keeping the byte stream in sync with the next
  // packet) without attaching them to the codeblock.  Leaves compressed_data
  // untouched — when it is nullptr (first layer of a masked precinct) the
  // codeblock stays in "no passes decoded" state and the HT block decoder
  // skips it; when it is non-null (masked later layer after an unmasked
  // first layer) the already-attached layers decode normally while the
  // masked layer's passes are dropped.
  void skip_compressed_buffer(buf_chain *tile_buf, const uint16_t &layer);
  // Single-tile reuse: clear every field touched by parse_packet_header /
  // create_compressed_buffer so the codeblock returns to its post-ctor
  // "ready to parse" state, without deallocating structural resources.
  // Frees compressed_data if it is a non-pooled owned buffer (matching
  // the destructor's ownership convention).
  void reset_for_next_frame();
  //  void update_sample(const uint8_t &symbol, const uint8_t &p, const int16_t &j1, const int16_t &j2)
  //  const; void update_sign(const int8_t &val, const uint32_t &j1, const uint32_t &j2) const;
  //  OPENHTJ2K_NODISCARD uint8_t get_sign(const uint32_t &j1, const uint32_t &j2) const;
  void quantize(uint32_t &or_val);
  uint8_t calc_mbr(uint32_t i, uint32_t j, uint8_t causal_cond) const;
  void dequantize(uint8_t ROIshift) const;
};

/********************************************************************************
 * j2k_subband
 *******************************************************************************/
class j2k_subband : public j2k_region {
 public:
  uint8_t orientation;
  uint8_t transformation;
  uint8_t R_b;
  OPENHTJ2K_MAYBE_UNUSED uint8_t epsilon_b;
  OPENHTJ2K_MAYBE_UNUSED uint16_t mantissa_b;
  uint8_t M_b;
  float delta;
  OPENHTJ2K_MAYBE_UNUSED float nominal_range;
  sprec_t *i_samples;

  // j2k_subband();
  j2k_subband(element_siz p0, element_siz p1, uint8_t orientation, uint8_t transformation, uint8_t R_b,
              uint8_t epsilon_b, uint16_t mantissa_b, uint8_t M_b, float delta, float nominal_range,
              sprec_t *ibuf, bool no_alloc = false);
  ~j2k_subband();
  void destroy() {
    if (orientation != BAND_LL) {
      if (i_samples != nullptr) aligned_mem_free(i_samples - DWT_LEFT_SLACK);
      i_samples = nullptr;
    }
  }
};

/********************************************************************************
 * j2k_precinct_subband
 *******************************************************************************/
class j2k_precinct_subband : public j2k_region {
 private:
  OPENHTJ2K_MAYBE_UNUSED const uint8_t orientation;
  // Whether the code-blocks and tag trees exist (build_codeblocks()).
  bool built;
  // Embedded directly (was previously raw `tagtree *` with `new`/`delete`).
  // Default-constructed when num_codeblocks==0 (stays empty); otherwise move-assigned by
  // build_codeblocks().
  tagtree inclusion_info;
  tagtree ZBP_info;
  // Flat array of codeblock objects (placement-new'd into a single allocation)
  j2k_codeblock *codeblocks;
  // Encoder: single slab backing layer_start[] and layer_passes[] for all codeblocks
  std::unique_ptr<uint8_t[]> cb_layer_pool;

 public:
  uint32_t num_codeblock_x;
  uint32_t num_codeblock_y;
  // Encoder: the first and the last layer with passes of any of the code-blocks
  // (generate_packet_header() sets them at layer 0); the packets of other layers carry none
  // of their bytes.  first > last when no code-block has passes.
  uint16_t contrib_first = 1;
  uint16_t contrib_last  = 0;
  bool contributes(uint16_t layer) const { return layer >= contrib_first && layer <= contrib_last; }
  // The precinct-subband [p0, p1) of subband sb.  The encoder builds its code-blocks here;
  // the decoder (decoder = true) leaves that to build_codeblocks(), when the first packet
  // of the precinct that is not empty arrives, so precincts without coded data cost no
  // code-block state.
  j2k_precinct_subband(const j2k_subband &sb, const element_siz &p0, const element_siz &p1,
                       uint16_t num_layers, const element_siz &codeblock_size, uint8_t Cmodes,
                       bool decoder);
  ~j2k_precinct_subband() {
    const uint32_t N = (codeblocks != nullptr) ? num_codeblock_x * num_codeblock_y : 0;
    for (uint32_t i = 0; i < N; ++i) {
      codeblocks[i].~j2k_codeblock();
    }
    operator delete[](codeblocks);
    // tagtree members and cb_layer_pool unique_ptr destruct automatically.
  }
  // Disable copy/move — owns raw pointer with manual destruction.
  j2k_precinct_subband(const j2k_precinct_subband &)            = delete;
  j2k_precinct_subband &operator=(const j2k_precinct_subband &) = delete;
  OPENHTJ2K_NODISCARD bool is_built() const { return built; }
  // Creates the code-blocks and the tag trees, with per-layer pass arrays when
  // layer_state is set (the encoder's).  Idempotent.
  void build_codeblocks(const j2k_subband &sb, uint16_t num_layers, const element_siz &codeblock_size,
                        uint8_t Cmodes, bool layer_state);
  // Bytes build_codeblocks() allocates, for the decoder's memory budget.
  OPENHTJ2K_NODISCARD uint64_t codeblock_state_bytes(uint16_t num_layers, bool layer_state) const;
  //  void destroy_codeblocks() {
  //    for (uint32_t i = 0; i < num_codeblock_x * num_codeblock_y; ++i) {
  //      delete codeblocks[i];
  //    }
  //    delete[] codeblocks;
  //  }
  tagtree_node *get_inclusion_node(uint32_t i);
  tagtree_node *get_ZBP_node(uint32_t i);
  j2k_codeblock *access_codeblock(uint32_t i);
  // Parses this precinct-subband's part of a packet header.  The indices of the code-blocks
  // the packet gives coding passes to are appended to `included`, in increasing order: the
  // packet's body holds their bytes in that order.
  void parse_packet_header(buf_chain *packet_header, uint16_t layer_idx, uint16_t Ccap15,
                           std::vector<uint32_t> &included);
  void generate_packet_header(packet_header_writer &header, uint16_t layer_idx);
  // Single-tile reuse: reset both tagtrees and every codeblock's per-frame
  // state so parse_packet_header can be called again.  Keeps all structural
  // allocations alive (codeblocks[], cb_layer_pool, tagtree_node arrays).
  void reset_for_next_frame();
};

/********************************************************************************
 * j2k_precinct
 *******************************************************************************/
class j2k_precinct : public j2k_region {
 private:
  // index of this precinct
  OPENHTJ2K_MAYBE_UNUSED const uint32_t index;
  // index of resolution level to which this precinct belongs
  const uint8_t resolution;
  // number of subbands in this precinct (DFS-dependent)
  uint8_t num_bands;
  // length which includes packet header and body, used only for encoder
  uint32_t length;
  // Flat array of precinct-subbands (placement-new'd into a single allocation).
  // Replaces the old `unique_ptr<unique_ptr<T>[]>` double-indirection — one heap
  // allocation per precinct instead of (1 + num_bands).
  j2k_precinct_subband *pband;

 public:
  // buffer for generated packet header: only for encoding
  std::unique_ptr<uint8_t[]> packet_header;
  // length of packet header
  uint32_t packet_header_length;
  // With more than one quality layer, packet_header holds the headers of all the layers'
  // packets, in order; layer_header_end[l] is where layer l's ends.
  std::vector<uint32_t> layer_header_end;

 public:
  // decoder: leave building the code-blocks of the precinct-subbands to the decoder
  // (j2k_precinct_subband::build_codeblocks()).
  j2k_precinct(const uint8_t &r, const uint32_t &idx, const element_siz &p0, const element_siz &p1,
               const j2k_subband *subband, const uint16_t &num_layers, const element_siz &codeblock_size,
               const uint8_t &Cmodes, uint8_t nb = 0, dwt_type dfs_dir = DWT_BIDIR, bool decoder = false);
  ~j2k_precinct() {
    for (uint8_t i = 0; i < num_bands; ++i) {
      pband[i].~j2k_precinct_subband();
    }
    operator delete[](pband);
  }
  // Disable copy/move — owns raw pointer with manual destruction.
  j2k_precinct(const j2k_precinct &)            = delete;
  j2k_precinct &operator=(const j2k_precinct &) = delete;
  j2k_precinct(j2k_precinct &&)                 = delete;
  j2k_precinct &operator=(j2k_precinct &&)      = delete;

  j2k_precinct_subband *access_pband(uint8_t b);
  void set_length(uint32_t len) { length = len; }
  OPENHTJ2K_NODISCARD uint32_t get_length() const { return length; }
  OPENHTJ2K_NODISCARD uint8_t get_num_bands() const { return num_bands; }
};

/********************************************************************************
 * j2c_packet
 *******************************************************************************/
class j2c_packet {
 public:
  OPENHTJ2K_MAYBE_UNUSED uint16_t layer;
  OPENHTJ2K_MAYBE_UNUSED uint8_t resolution;
  OPENHTJ2K_MAYBE_UNUSED uint16_t component;
  OPENHTJ2K_MAYBE_UNUSED uint32_t precinct;
  OPENHTJ2K_MAYBE_UNUSED buf_chain *header;
  OPENHTJ2K_MAYBE_UNUSED buf_chain *body;
  // only for encoder
  std::unique_ptr<uint8_t[]> buf;
  uint32_t length;

  j2c_packet()
      : layer(0), resolution(0), component(0), precinct(0), header(nullptr), body(nullptr), length(0){};
  // constructor for decoding
  j2c_packet(const uint16_t l, const uint8_t r, const uint16_t c, const uint32_t p,
             buf_chain *const h = nullptr, buf_chain *const bo = nullptr)
      : layer(l), resolution(r), component(c), precinct(p), header(h), body(bo), length(0) {}
  // constructor for encoding
  j2c_packet(uint16_t l, uint8_t r, uint16_t c, uint32_t p, j2k_precinct *cp, uint8_t num_bands);
};

/********************************************************************************
 * j2k_resolution
 *******************************************************************************/
class j2k_resolution : public j2k_region {
 private:
  // resolution level
  const uint8_t index;
  // Flat array of precincts (placement-new'd, single allocation per resolution).
  j2k_precinct *precincts;
  uint32_t num_precincts;  // == npw * nph for non-empty resolutions, else 0
  // Flat array of subbands (placement-new'd, single allocation per resolution).
  j2k_subband *subbands;
  // nominal ranges of subbands
  float child_ranges[4]{};

 public:
  // number of subbands (DFS-dependent; 1 for LL and HORZ/VERT levels, 3 for BIDIR)
  uint8_t num_bands;
  // DWT type for this resolution (DWT_BIDIR for standard, DWT_HORZ/VERT when DFS active)
  dwt_type transform_direction;
  // number of precincts wide
  const uint32_t npw;
  // number of precincts height
  const uint32_t nph;
  // a resolution is empty if it has no precincts
  const bool is_empty;
  // post-shift value for inverse DWT
  uint8_t normalizing_upshift;
  // pre-shift value for forward DWT
  uint8_t normalizing_downshift;
  sprec_t *i_samples;
  j2k_resolution(const uint8_t &r, const element_siz &p0, const element_siz &p1, const uint32_t &npw,
                 const uint32_t &nph, bool no_alloc = false, uint8_t nb = 0, dwt_type dir = DWT_BIDIR);
  ~j2k_resolution();
  OPENHTJ2K_MAYBE_UNUSED uint8_t get_index() const { return index; }
  void create_subbands(element_siz &p0, element_siz &p1, uint8_t NL, uint8_t transformation,
                       std::vector<uint8_t> &exponents, std::vector<uint16_t> &mantissas,
                       uint8_t num_guard_bits, uint8_t qstyle, uint8_t bitdepth, bool line_based = false,
                       const DFS_marker *dfs = nullptr);
  void create_precincts(element_siz PP, uint16_t num_layers, element_siz codeblock_size, uint8_t Cmodes,
                        bool decoder = false);

  j2k_precinct *access_precinct(uint32_t p);
  j2k_subband *access_subband(uint8_t b);
  void set_nominal_ranges(const float *ranges) {
    child_ranges[0] = ranges[0];
    child_ranges[1] = ranges[1];
    child_ranges[2] = ranges[2];
    child_ranges[3] = ranges[3];
  }
  void destroy() {
    if (i_samples != nullptr) aligned_mem_free(i_samples - DWT_LEFT_SLACK);
    i_samples = nullptr;
    if (subbands != nullptr) {
      for (uint8_t b = 0; b < num_bands; ++b) {
        subbands[b].destroy();
      }
    }
  }
  // Disable copy/move — owns raw arrays with manual destruction.
  j2k_resolution(const j2k_resolution &)            = delete;
  j2k_resolution &operator=(const j2k_resolution &) = delete;
  j2k_resolution(j2k_resolution &&)                 = delete;
  j2k_resolution &operator=(j2k_resolution &&)      = delete;
};

/********************************************************************************
 * j2k_tile_part
 *******************************************************************************/
class j2k_tile_part {
 private:
  // tile index to which this tile-part belongs
  uint16_t tile_index;
  // tile-part index
  uint8_t tile_part_index;
  // pointer to tile-part buffer
  uint8_t *body;
  // length of tile-part
  uint32_t length;
  // The codestream ends inside this tile-part's body (read()).
  bool cut_short = false;

 public:
  // pointer to tile-part header
  std::unique_ptr<j2k_tilepart_header> header;
  // position of this tile-part among all tile-parts of the codestream (0 for the first),
  // which is also the index of its packet-header record in the PPM markers
  uint32_t codestream_index = 0;
  explicit j2k_tile_part(uint16_t num_components);
  void set_SOT(SOT_marker &tmpSOT);
  int read(j2c_src_memory &);
  OPENHTJ2K_MAYBE_UNUSED OPENHTJ2K_NODISCARD uint16_t get_tile_index() const;
  OPENHTJ2K_MAYBE_UNUSED OPENHTJ2K_NODISCARD uint8_t get_tile_part_index() const;
  OPENHTJ2K_NODISCARD uint32_t get_length() const;
  // True when the codestream ends before this tile-part's body does (Psot reaches past
  // the end of the data, or Psot is 0 and no EOC marker follows): the body holds the
  // bytes there are.
  OPENHTJ2K_NODISCARD bool is_cut_short() const { return cut_short; }
  uint8_t *get_buf();
  void set_tile_index(uint16_t t);
  void set_tile_part_index(uint8_t tp);
};

/********************************************************************************
 * j2k_tile_base
 *******************************************************************************/
class j2k_tile_base : public j2k_region {
 public:
  // number of DWT decomposition levels
  uint8_t NL;
  // resolution reduction
  uint8_t reduce_NL;
  // code-block width and height
  element_siz codeblock_size;
  // codeblock style (Table A.19)
  uint8_t Cmodes;
  // DWT type (Table A.20), 0:9x7, 1:5x3
  uint8_t transformation;
  // precinct width and height as exponents of the power of 2
  std::vector<element_siz> precinct_size;
  // quantization style (Table A.28)
  uint8_t quantization_style;
  // exponents of step sizes
  std::vector<uint8_t> exponents;
  // mantissas of step sizes
  std::vector<uint16_t> mantissas;
  // number of guard bits
  uint8_t num_guard_bits;
  j2k_tile_base() : reduce_NL(0) {}
};

/********************************************************************************
 * j2k_tile_component
 *******************************************************************************/
class j2k_tile_component : public j2k_tile_base {
 private:
  // component index
  uint16_t index;
  // pointer to sample buffer (integer)
  int32_t *samples;
  // shift value for ROI
  uint8_t ROIshift;
  // DFS index for this component (0 = DFS not active)
  uint8_t dfs_index = 0;
  // Flat array of j2k_resolution objects (placement-new'd, single allocation per tile component).
  j2k_resolution *resolution;
  uint8_t num_resolutions;  // == NL + 1 when allocated, else 0
  // The code-block size and style create_resolutions() laid the code-blocks out with.  The
  // decoder builds code-blocks as packets arrive, with these rather than the current
  // codeblock_size and Cmodes, which on the single-tile reuse path a later frame's
  // tile-part header could change.
  element_siz built_cb_size{};
  uint8_t built_Cmodes = 0;
  // opaque line-decode state (allocated by init_line_decode, freed by finalize_line_decode)
  std::unique_ptr<struct j2k_tcomp_line_dec> line_dec;
  // opaque line-encode state (allocated by init_line_encode, freed by finalize_line_encode)
  std::unique_ptr<struct j2k_tcomp_line_enc> line_enc;
  // Single-tile reuse: when true, init_line_decode() short-circuits to a
  // cursor-only reset if line_dec is already allocated, and
  // finalize_line_decode() leaves line_dec alive.  The destructor clears the
  // flag before calling finalize_line_decode() so full teardown still runs
  // when the j2k_tile_component itself is destroyed.
  bool line_dec_persistent_ = false;
  // set members related to COC marker
  void setCOCparams(COC_marker *COC);
  // set members related to QCC marker
  void setQCCparams(QCC_marker *QCC);
  // set ROIshift from RGN marker
  void setRGNparams(RGN_marker *RGN);

 public:
  // component bit-depth
  uint8_t bitdepth;
  // LB encode: raw input pointer + dc-offset parameters (avoids allocating tcomp->samples)
  const int32_t *lb_src_ptr = nullptr;
  uint32_t lb_src_stride    = 0;
  int32_t lb_dc_offset      = 0;
  int32_t lb_dc_shiftup     = 0;
  bool lb_enc_mode          = false;  // true in any LB encode path (streaming or buffered)
  // Streaming encode: the subbands above the lowest resolution have no sample buffers,
  // because the strip pipeline quantises the wavelet output straight into the
  // code-blocks.  Set by create_resolutions() only where that pipeline applies.
  bool enc_no_subband_buffers = false;
  // default constructor
  j2k_tile_component();
  // destructor
  ~j2k_tile_component();
  // Disable copy/move — owns raw pointer arrays (resolution[]) with manual destruction.
  j2k_tile_component(const j2k_tile_component &)            = delete;
  j2k_tile_component &operator=(const j2k_tile_component &) = delete;
  j2k_tile_component(j2k_tile_component &&)                 = delete;
  j2k_tile_component &operator=(j2k_tile_component &&)      = delete;
  // initialization of coordinates and parameters defined in tile-part markers
  void init(j2k_main_header *hdr, j2k_tilepart_header *tphdr, j2k_tile_base *tile, uint16_t c,
            std::vector<int32_t *> img = {}, bool lb_enc = false);
  int32_t *get_sample_address(uint32_t x, uint32_t y);
  uint8_t get_dwt_levels();
  uint8_t get_transformation();
  OPENHTJ2K_MAYBE_UNUSED OPENHTJ2K_NODISCARD uint8_t get_Cmodes() const;
  OPENHTJ2K_MAYBE_UNUSED OPENHTJ2K_NODISCARD uint8_t get_bitdepth() const;
  element_siz get_precinct_size(uint8_t r);
  OPENHTJ2K_MAYBE_UNUSED element_siz get_codeblock_size();
  OPENHTJ2K_MAYBE_UNUSED OPENHTJ2K_NODISCARD uint8_t get_ROIshift() const;
  j2k_resolution *access_resolution(uint8_t r);
  OPENHTJ2K_NODISCARD uint8_t get_num_resolutions() const { return num_resolutions; }
  OPENHTJ2K_NODISCARD const element_siz &get_built_cb_size() const { return built_cb_size; }
  OPENHTJ2K_NODISCARD uint8_t get_built_Cmodes() const { return built_Cmodes; }
  // decoder: the precincts leave building their code-blocks to the packet reader
  // (j2k_tile::read_packet()).
  void create_resolutions(uint16_t numlayers, bool line_based = false, bool enc_lb = false,
                          bool decoder = false);
  // DFS/ATK pointers resolved during init; nullptr = not active for this component.
  const DFS_marker *dfs_info = nullptr;
  const ATK_marker *atk_info = nullptr;

  void perform_dc_offset(uint8_t transformation, bool is_signed);

  // ── Line-based decode API ─────────────────────────────────────────────────
  // init_line_decode(): must be called after all packets are parsed.
  // pull_line():        returns the next decoded row (float) into out[0..width-1].
  //                     Returns false when all rows are exhausted.
  // pull_line_ref():    zero-copy variant — returns a pointer into the internal ring
  //                     buffer (valid until the next pull call).  Returns nullptr
  //                     when exhausted.  The caller may modify the row in-place.
  // finalize_line_decode(): frees state allocated by init_line_decode().
  void init_line_decode(bool ring_mode = false);
  bool pull_line(sprec_t *out);
  sprec_t *pull_line_ref();
  // Pull `count` consecutive rows via pull_line_ref() + memcpy into a
  // per-component aligned strip scratch buffer held by line_dec.  Returns a
  // pointer to the first row (stride = stride_floats), or nullptr if
  // line_dec is not initialised.  Grows the scratch buffer on demand.
  // Intended for the strip-granular decode_line_based_stream driver — the
  // copy is necessary because idwt_2d_state's ring is too shallow to keep a
  // whole outer strip pinned.
  sprec_t *pull_strip_into_buf(uint32_t count, uint32_t stride_floats);
  // Overload that writes into a caller-owned destination instead of the
  // per-component line_dec->strip_buf.  Used by the pipelined strip driver in
  // decode_line_based_stream_planar to hold two strips in flight
  // simultaneously (one being read by Phase 2, one being written by Phase 1's
  // pool tasks).  Caller guarantees dst has capacity >= count * stride_floats
  // sprec_t elements and 32-byte alignment.
  sprec_t *pull_strip_into_buf(uint32_t count, uint32_t stride_floats, sprec_t *dst);
  // Advance the IDWT cascade by `count` rows without writing any output.
  // Used by decode_line_based_stream's row_lo fast-forward: when the caller
  // narrows the viewport with set_row_range, strips entirely below row_lo
  // are pumped through pull_line_ref() solely to keep cursors in lockstep.
  // Saves the per-row strip_buf memcpy and the per-strip pool dispatch +
  // grow-on-demand alloc check that pull_strip_into_buf would otherwise pay.
  // No-op when line_dec is null or count is 0.
  void pull_strip_advance(uint32_t count);
  void finalize_line_decode();
  // Single-tile reuse: reset line-decode cursor state (next_row, strip_y0,
  // prefetch_y0, etc. on every subband_row_buf) without freeing ring buffers
  // or idwt states.  A subsequent init_line_decode() must detect that
  // line_dec is already allocated and short-circuit the allocation path.
  void reset_line_decode_cursors();
  // Single-tile reuse opt-in.  When true, init_line_decode reuses an existing
  // line_dec (cursor reset only) and finalize_line_decode is a no-op.  When
  // false, both functions behave as before.  The destructor forces false
  // before calling finalize_line_decode to guarantee cleanup.
  void set_line_decode_persistent(bool on) { line_dec_persistent_ = on; }
  // Apply a column range to this component's IDWT level chain.  col_lo / col_hi
  // are finest-active-level columns of this tile-component, relative to its
  // origin (0 = first column; values past the width clamp to it).  Each
  // coarser level's range is derived by halving + widening for the 9/7 filter
  // support.  Must be called after init_line_decode() (states must exist; it
  // resets the window to full width).  Defaults (col_lo == 0, col_hi ==
  // UINT32_MAX) select the full width.  On both line-decode paths only the
  // code-blocks that meet the window (widened by the synthesis filter's reach
  // at each level) are decoded, unless a DFS level does not split the columns.
  // Only the persistent (single-tile reuse) line decoder also narrows the IDWT
  // itself; the per-frame path keeps the full-width kernels: MSVC rounds the
  // sub-range IDWT kernels 1 LSB differently from the full-width ones, so its
  // windowed output would no longer match a full decode
  // (tests/col_range_validation.cmake).  Columns outside the window hold
  // indeterminate values.
  void set_line_decode_col_range(uint32_t col_lo, uint32_t col_hi);

  // Apply a row range to this component's IDWT level chain.  row_lo / row_hi
  // are finest-active-level rows of this tile-component, relative to its
  // origin.  Each coarser level's range is derived by halving + widening for
  // the 9/7 filter support, symmetric to set_line_decode_col_range.  Must be
  // called after init_line_decode() and before the first pull_line on the
  // frame.
  void set_line_decode_row_range(uint32_t row_lo, uint32_t row_hi);

  // ── Line-based encode API ─────────────────────────────────────────────────
  // init_line_encode():        allocates FDWT state chain; call after enc_init().
  // push_line_enc(in):         feeds one float input row into the FDWT chain.
  // push_line_enc_i32(in):     feeds one int32 input row.  Required path when
  //                            the finest state's use_i32 is set (overlap +
  //                            reversible) — bypasses the cvttps in the float
  //                            entry.  Safe to call regardless: when use_i32
  //                            is false, this overload promotes the int32 row
  //                            back to float before pushing.
  // finalize_line_encode():    flushes states, fills subband buffers, frees state.
  // release_line_encode():     frees state without flushing (destructor, errors).
  void init_line_encode();
  void push_line_enc(const sprec_t *in);
  void push_line_enc_i32(const int32_t *in);
  void finalize_line_encode();
  void release_line_encode();
  struct j2k_tcomp_line_enc *get_line_enc() { return line_enc.get(); }

  void destroy() {
    if (resolution != nullptr) {
      for (uint8_t r = 0; r < this->NL; ++r) {
        resolution[r].destroy();
      }
    }
  }
};

// The decoder's memory budget for the codestream of mh, in bytes (see charge_structure()).
uint64_t decoder_memory_budget(j2k_main_header &mh);

/********************************************************************************
 * j2k_tile
 *******************************************************************************/
class j2k_tile : public j2k_tile_base {
 private:
  std::vector<uint8_t> tph_bytes;
  // vector array of tile-parts
  std::vector<std::unique_ptr<j2k_tile_part>> tile_part;
  // index of this tile
  uint16_t index;
  // number of components
  uint16_t num_components;
  // SOP is used or not (Table A.13)
  bool use_SOP;
  // EPH is used or not (Table A.13)
  bool use_EPH;
  // progression order (Table A.16)
  uint8_t progression_order;
  // number of layers (Table A.14)
  uint16_t numlayers;
  // Encoder: bytes of each quality layer's packets (build_packet_headers()).
  std::vector<uint32_t> layer_length;
  // multiple component transform (Table A.17)
  uint8_t MCT;

  // length of tile (in bytes)
  uint32_t length;
  // pointer to tile buffer
  std::unique_ptr<buf_chain> tile_buf;
  // pointer to packet header
  buf_chain *packet_header;
  // buffer for PPM marker segments
  buf_chain sbst_packet_header;
  // number of tile-parts; wider than the 255 the spec allows, so that a malformed
  // codestream with more cannot wrap it
  uint32_t num_tile_part;
  // position of current tile-part
  int current_tile_part_pos;
  // unique pointer to tile-components
  std::unique_ptr<j2k_tile_component[]> tcomp;
  // pointer to packet header in PPT marker segments
  std::unique_ptr<buf_chain> ppt_header;
  // number_of_packets
  uint32_t num_packets;
  // unique pointer to packets (for encoder only)
  std::unique_ptr<j2c_packet[]> packet;
  // value of Ccap15 parameter in CAP marker segment
  uint16_t Ccap15;
  // progression order information for both COD and POC
  POC_marker porder_info;
  // Set to true after create_tile_buf has allocated the resolution/precinct/
  // codeblock tree.  When openhtj2k_decoder_impl is driving this tile through
  // the single-tile reuse path, prepare_for_next_frame() clears per-frame
  // mutable state but leaves structure_built_ set, and create_tile_buf
  // short-circuits its allocation steps on the next call.
  bool structure_built_ = false;
  // Cached packet traversal order: after the first create_tile_buf call,
  // records which (component, resolution, precinct) tuples were visited
  // and in what order.  On subsequent frames the progression-order switch
  // and is_packet_read 4D vector are skipped entirely — the cached_crp_
  // vector is replayed with a flat loop calling read_packet() directly.
  struct CRP {
    uint32_t p;  // precinct index (a resolution can have more than 65535)
    uint16_t c;  // component index (up to 16384)
    uint16_t l;  // quality layer (packets of the same precinct differ by layer)
    uint8_t r;   // resolution level
  };
  std::vector<CRP> cached_crp_;
  bool crp_cached_ = false;

  // Decoder: the first tile-part's header has no COD, COC or POC, so the tile takes its
  // decomposition levels and progression order changes from the main header
  // (check_progression_steps()).
  bool main_header_progressions_ = false;
  // Decoder: the codestream lacks data of this tile (is_data_missing()), and the
  // code-blocks whose data a packet cut short, trimmed once the packets are read.
  bool data_missing_ = false;
  // Whether create_tile_buf() warns when the tile has no tile-part (report_no_tile_part()).
  bool report_no_tile_part_ = true;
  std::vector<j2k_codeblock *> cut_blocks_;
  // In a tile the codestream lacks data of, an HT code-block can hold placeholder passes
  // alone, without data (its HT cleanup pass was to come in a packet that is missing): it
  // has nothing to decode, and its pass count is set to 0 once the packets are read.
  void drop_ht_placeholder_blocks();

  // JPIP precinct filter: when set, read_packet() still parses the packet
  // header (so tagtrees and the header bit stream stay in sync), but drops
  // the packet body bytes for precincts the filter rejects.  The callback
  // is invoked with this tile's (component, resolution, precinct-index).
  // Empty filter (the default) = keep every precinct.
  std::function<bool(uint16_t c, uint8_t r, uint32_t p_rc)> precinct_filter_;

  // JPIP packet observer: when set, invoked once per read_packet() call
  // with (component, resolution, precinct-index, layer, tile_buf offset,
  // byte length).  Offsets are relative to this tile's concatenated
  // tile-part bodies (0 == first byte after the first tile-part's SOD).
  // Used by the JPIP packet locator to record per-precinct byte ranges
  // without re-implementing parse_packet_header.  Empty observer (default)
  // means "do not observe" — no extra work per packet.
  std::function<void(uint16_t c, uint8_t r, uint32_t p_rc, uint16_t layer, uint64_t offset,
                     uint64_t length)>
      packet_observer_;

 public:
  // Bump-allocator pool for HTJ2K encode compressed bitstreams (one pool per thread).
  struct EncodePoolCtx {
    std::vector<std::unique_ptr<cblk_data_pool>> pools;
    uint64_t gen = 0;  // process-wide unique per tile encode (see claim_cblk_pool)
    std::atomic<int> slot_cnt{0};
    // Per-encode tile-wide in-flight cblk counter; set by encode_line_based_stream
    // at the start of an encode and consulted by its end-of-encode barrier wait.
    // Stored here so the per-cblk pool->push lambda in enc_overlap_dispatch
    // can find it via epc->tile_remaining instead of capturing it directly —
    // every byte counts because InlineTask only holds 32 bytes of captures
    // and we also need to capture the per-strip slot_remaining pointer.
    std::atomic<int> *tile_remaining = nullptr;
    // Rate control (EXPERIMENTAL): the threshold estimate and the code-blocks measured but
    // not coded yet, in the order measured (rc_flush()).
    struct RcPending {
      j2k_codeblock *block;
      const void *strip;  // the strip pipeline level that measured it (nullptr: a precinct)
      int32_t br;         // and the strip
      uint8_t ROIshift;
    };
    ht_rc_state *rc = nullptr;
    std::vector<RcPending> rc_pending;
    // Grow-only scratch buffer for codeblock sample data during HT block encoding.
    // Allocated once per tile (sized to the largest resolution's codeblock count) and
    // reused across all resolution levels and precincts.
    int32_t *gbuf   = nullptr;
    size_t gbuf_cap = 0;  // capacity in int32_t elements

    ~EncodePoolCtx() { std::free(gbuf); }

    void reserve_scratch(size_t need_g) {
      if (need_g > gbuf_cap) {
        std::free(gbuf);
        gbuf     = static_cast<int32_t *>(std::malloc(need_g * sizeof(int32_t)));
        gbuf_cap = need_g;
      }
    }
  };

 private:
  std::unique_ptr<EncodePoolCtx> encode_pool_ctx;
  template <typename Sink>
  void write_packets_direct_impl(j2k_main_header &main_header, Sink &sink);
  // return SOP is used or not
  OPENHTJ2K_NODISCARD bool is_use_SOP() const { return this->use_SOP; }
  // return EPH is used or not
  OPENHTJ2K_MAYBE_UNUSED OPENHTJ2K_NODISCARD bool is_use_EPH() const { return this->use_EPH; }
  // set members related to COD marker
  void setCODparams(COD_marker *COD);
  // set members related to QCD marker
  void setQCDparams(QCD_marker *QCD);
  // Sets the tile's geometry, coding parameters and tile-components from the header of its
  // first tile-part, or from the main header alone when that tile-part is missing.
  void init_from_first_tile_part(j2k_main_header &main_header, j2k_tilepart_header *tphdr);
  // read packets; when skip_body is true the packet header is still parsed
  // (advancing tagtrees and the header bit stream) but the body bytes are
  // dropped without attaching to any codeblock — see §M.4.1.  The JPIP
  // precinct filter decides this per-precinct; callers that don't use the
  // mask path can leave skip_body at its default.
  // The precinct belongs to resolution cr of component c; its code-blocks are built when
  // its first packet that is not empty arrives.
  void read_packet(j2k_precinct *current_precint, j2k_resolution *cr, uint16_t c, uint16_t layer,
                   bool skip_body = false);
  // The code-blocks the packet read last gave coding passes to: their indices in their
  // precinct-subband, those of subband b being packet_blocks_[packet_band_end_[b - 1]] (from
  // 0 for b = 0) up to packet_band_end_[b].  One buffer for the tile, so that a precinct
  // costs no list of its own.
  std::vector<uint32_t> packet_blocks_;
  std::vector<uint32_t> packet_band_end_;
  // Decoder memory budget: charges bytes of tile, precinct or code-block state (what) to
  // be allocated against the budget of the codestream (j2k_main_header::structure_budget),
  // or rejects the codestream as not supported.  persistent: the state lives as long as
  // the tile's structure (structure_bytes_), which the single-tile reuse path keeps from
  // frame to frame.  destroy() gives the tile's charges back.
  void charge_structure(uint64_t bytes, const char *what, bool persistent = true);
  // The main header the decoder charges this tile's state to (set by dec_init()).
  j2k_main_header *budget_header_ = nullptr;
  // Bytes of persistent state charged for this tile, and of all its state.
  uint64_t structure_bytes_ = 0;
  uint64_t charged_bytes_   = 0;
  // function to retrieve greatest common divisor of precinct size among resolution levels
  void find_gcd_of_precinct_size(element_siz &out);
  // Whether the tile is small enough to set up and decode without the thread pool.
  OPENHTJ2K_NODISCARD bool decode_inline() const;

 public:
  // When true, j2k_subband constructors skip large non-LL buffer allocation.
  // Set this before calling create_tile_buf() to enable ring-mode decoder RSS savings.
  bool line_based_decode = false;
  j2k_tile();
  // Decoder: frees the tile's state once it is decoded (or failed to decode), so that a
  // codestream of many tiles holds the resolutions, precincts and code-blocks of one tile
  // at a time.  The tile cannot be decoded again afterwards.
  void destroy();
  // Decoding
  // Initialization with tile-index
  void dec_init(uint16_t idx, j2k_main_header &main_header, uint8_t reduce_levels);
  // read and add a tile_part into a tile
  void add_tile_part(SOT_marker &tmpSOT, j2c_src_memory &in, j2k_main_header &main_header);
  // create buffer to store compressed data for decoding
  void create_tile_buf(j2k_main_header &main_header);
  // Decoder, after the tile-parts of tiles are read and before any of them is set up:
  // refuses a codestream whose packet progressions would take more steps than
  // create_tile_buf() allows, the way it would refuse it after setting up tiles.
  static void check_progression_steps(j2k_main_header &main_header, const std::vector<j2k_tile> &tiles);
  // After create_tile_buf(): the codestream lacks data of this tile.  It has no tile-part,
  // ends inside one, or a packet header or a code-block's data runs past the bytes there
  // are; the tile decodes from the data it has.
  OPENHTJ2K_NODISCARD bool is_data_missing() const { return data_missing_; }
  // A tile without a tile-part decodes as empty, and create_tile_buf() warns about it.  A
  // codestream cut short lacks every tile after the cut, and one of a few bytes can declare
  // 65535 tiles: the caller that sets up the tiles of a codestream lets the first such tile
  // warn and turns the warning off for the others (has_no_tile_part() tells which they are).
  void report_no_tile_part(bool on) { report_no_tile_part_ = on; }
  OPENHTJ2K_NODISCARD bool has_no_tile_part() const { return num_tile_part == 0; }
  // Decoder memory budget: the bytes of state the tile holds against it (until destroy()),
  // and, after create_tile_buf(), those of the line buffers decoding it allocates.
  OPENHTJ2K_NODISCARD uint64_t charged_bytes() const { return charged_bytes_; }
  // In a packet observer: the code-blocks of subband b (of the packet's precinct) that the
  // packet gave coding passes to, as indices in the precinct-subband in increasing order.
  // Returns their number; `first` points at them.  None for an empty packet.
  size_t packet_blocks(uint8_t b, const uint32_t *&first) const {
    first = nullptr;
    if (b >= packet_band_end_.size()) return 0;
    const uint32_t from = (b == 0) ? 0 : packet_band_end_[b - 1U];
    first               = packet_blocks_.data() + from;
    return packet_band_end_[b] - from;
  }
  OPENHTJ2K_NODISCARD uint64_t line_decode_bytes();
  // Transcoder, after create_tile_buf(): charges to the budget the state of the output tile, an
  // encoder tile of this tile's structure with num_layers quality layers.  Unlike this tile, it
  // builds every code-block, with its passes per layer, whether a packet has data for it or not.
  // Rejects the codestream as not supported if that passes the budget; destroy() gives it back.
  void charge_output_tile(uint16_t num_layers);
  // Single-tile reuse: clear every piece of mutable per-frame state while
  // keeping the tile/component/resolution/precinct/codeblock allocations
  // (and their sub-allocations — ring buffers, compressed buffers, tagtrees,
  // line_dec) alive.  After this returns, the caller may re-populate the
  // tile via the normal add_tile_part() loop and then re-call
  // create_tile_buf() — which will short-circuit its structural allocations
  // because structure_built_ stays true — and then decode_line_based_stream().
  void prepare_for_next_frame();
  // Read-only accessor used by openhtj2k_decoder_impl to decide whether a
  // cached tile is in "tree is allocated" state (= reuse path) or not (=
  // still a fresh j2k_tile that has never seen a codestream).
  OPENHTJ2K_NODISCARD bool is_structure_built() const { return structure_built_; }
  // Single-tile reuse: a hash of the structure-shaping marker segments of the tile-part
  // headers read so far (j2k_tilepart_header::structure_fingerprint, of those that have
  // any, in order); kFnv1aBasis when none has.
  OPENHTJ2K_NODISCARD uint64_t header_fingerprint() const;
  // Install (or clear, via an empty std::function) a JPIP precinct filter.
  // The filter is consulted once per packet in read_packet(); a false
  // return causes the body bytes to be dropped via skip_compressed_buffer
  // rather than attached.  Must be set before decode() / decode_line_based_*.
  void set_precinct_filter(std::function<bool(uint16_t c, uint8_t r, uint32_t p_rc)> f) {
    precinct_filter_ = std::move(f);
  }
  // Install (or clear) a JPIP packet observer — see packet_observer_.
  // Called with the byte range each read_packet() consumes in this tile's
  // tile_buf.  Must be set before decode() / decode_line_based_*.
  void set_packet_observer(std::function<void(uint16_t c, uint8_t r, uint32_t p_rc, uint16_t layer,
                                              uint64_t offset, uint64_t length)>
                               f) {
    packet_observer_ = std::move(f);
  }
  // Flip persistence on all tile_components of this tile.  Called by the
  // reuse entry point on the first frame, just before decode_line_based_stream,
  // so finalize_line_decode() skips teardown and keeps line_dec alive for
  // the next call.  Calling it is idempotent.
  void set_line_decode_persistent_all(bool on);
  // inverse color transform
  void ycbcr_to_rgb();
  // inverse DC offset and clipping
  void finalize(j2k_main_header &main_header, uint8_t reduce_NL, std::vector<int32_t *> &dst);
  // After create_tile_buf(): whether a component has a sample in this tile at the
  // resolution reduced by reduce_NL.  A tile can have none: every component can be
  // subsampled past its width or height, or lose its last sample to the reduction.
  // The decode functions below return at once for such a tile; its rows hold nothing.
  bool has_samples(uint8_t reduce_NL);
  // Line-based decode: parses packets first (via create_tile_buf), then lazily
  // pulls float rows component-by-component, applies per-row YCbCr→RGB and
  // float→int32 conversion.  Does NOT call decode() / ycbcr_to_rgb() / finalize().
  void decode_line_based(j2k_main_header &main_header, uint8_t reduce_NL, std::vector<int32_t *> &dst);
  // Streaming variant: same as decode_line_based() but outputs one row at a time via
  // a callback instead of writing to a pre-allocated full-image buffer.
  // The callback receives (y, row_ptrs[NC], NC): y is an output row of the whole image
  // (stream_row_map.hpp) that starts in this tile, and row_ptrs[c] points to the
  // decoded int32_t row of component c covering it (this tile's columns).  Only
  // output rows in [row_lo, row_limit) are delivered; with emit_all_rows, also the
  // ones above row_lo that this tile decodes because a component row covering row_lo
  // or later starts in them (the rows of the other components are then indeterminate).
  // rows: optional per-component row buffers that keep the last row of each component
  // from one tile row to the next (for a tile spanning the image width); a component
  // row that started in an earlier tile is then left in place.  Without it, such rows
  // and the rows above a component's first one are zeros.  Allocates only per-row
  // scratch buffers.
  void decode_line_based_stream(j2k_main_header &main_header, uint8_t reduce_NL,
                                const std::function<void(uint32_t y, int32_t *const *, uint16_t nc)> &cb,
                                uint32_t row_limit = UINT32_MAX, uint32_t row_lo = 0, uint32_t col_lo = 0,
                                uint32_t col_hi = UINT32_MAX, bool skip_mct = false,
                                std::vector<std::vector<int32_t>> *rows = nullptr,
                                bool emit_all_rows                      = false);
  // Direct-to-planar streaming decode.  Reads float from IDWT ring buffers and
  // writes uint8/uint16 directly to caller-provided plane buffers, bypassing
  // the strip scratch, out_rows int32 intermediate, and callback overhead.
  // Only for single-tile, non-MCT codestreams; falls back to decode_line_based_stream()
  // with a synthesized callback when MCT is active.
  void decode_line_based_stream_planar(j2k_main_header &main_header, uint8_t reduce_NL,
                                       open_htj2k::PlanarOutputDesc *descs, uint16_t nc);

  // Encoding
  // HT code-blocks of this tile code their cleanup pass this many bit-planes above
  // the LSB, followed by HT SigProp and MagRef passes (j2k_codeblock::
  // ht_refine_planes).  Set before enc_init(); 0 = cleanup pass only.
  uint8_t enc_ht_refine = 0;
  // Streaming encode: the image origin in each component's coordinates (enc_img_x0) and
  // in component 0's rows (enc_img_y0), which the row source counts from.
  std::vector<uint32_t> enc_img_x0;
  uint32_t enc_img_y0 = 0;
  // Streaming encode: YRsiz of each component over component 0's.  A component takes a row
  // where component 0's row (counted from the reference grid's top) is a multiple of it.
  std::vector<uint32_t> enc_row_ratio;
  // Whether component c has a sample row at component 0's row a0 (reference-grid count).
  bool enc_takes_row(uint16_t c, uint32_t a0) const { return a0 % enc_row_ratio[c] == 0; }
  // Rate control (EXPERIMENTAL): when enc_rate_control is set before enc_init(), every HT
  // code-block keeps its measurements and coded set in enc_rd, the encode codes them for
  // the threshold estimate in enc_rc (set before the encode), and leaves the packet headers
  // to the rate control, which truncates the code-blocks first (ht_rate_control.hpp).
  bool enc_rate_control = false;
  std::vector<ht_rd_info> enc_rd;
  ht_rc_state *enc_rc = nullptr;
  // Initialization with tile-index
  // tile_override, if any, holds the COD, COC, QCD and QCC marker segments of this tile's tile-part
  // header (the transcoder keeps them from its input); they apply to the tile as they do in a decoder.
  // structure_only: no sample buffers (the transcoder's output tile, whose code-blocks are coded from
  // those of the input tile).
  void enc_init(uint16_t idx, j2k_main_header &main_header, std::vector<int32_t *> img,
                bool line_based = false, bool streaming = false,
                const j2k_tilepart_header *tile_override = nullptr, bool structure_only = false);
  // The first tile-part header of the tile, as read from a codestream (null before one was read).
  const j2k_tilepart_header *first_tile_part_header() const {
    return tile_part.empty() ? nullptr : tile_part[0]->header.get();
  }
  // The length in bytes of each packet write_packets_direct() writes, in the order it writes them
  // (SOP and EPH marker segments included, as the PLT and PLM marker segments count them).
  std::vector<uint32_t> get_packet_lengths(j2k_main_header &main_header);
  // Bytes (marker segments) written between the SOT and SOD markers of the tile-part that
  // write_packets_direct() writes; get_tile_part_size() counts them.
  void set_tile_part_header_bytes(std::vector<uint8_t> bytes) { tph_bytes = std::move(bytes); }
  // DC offsetting
  int perform_dc_offset(j2k_main_header &main_header);
  // forward color transform
  void rgb_to_ycbcr();
  // line-based encoding: uses stateful FDWT
  uint8_t *encode_line_based();
  // streaming line-based encoding: pulls rows via callback instead of pre-allocated buffer
  uint8_t *encode_line_based_stream(std::function<void(uint32_t y, int32_t **rows, uint16_t nc)> src_fn,
                                    const std::vector<uint32_t> &img_comp_widths);
  // Builds the packet headers of every precinct, one per quality layer, from its
  // code-blocks' passes and lengths, and sets the tile length and the length of each
  // layer's packets.  Can be called again after the code-blocks change.
  void build_packet_headers();
  // Tile-part bytes (SOT and SOD markers, SOP markers and packets) of quality layers 0 to
  // last; the tile-part size for the last layer.  After build_packet_headers().
  OPENHTJ2K_NODISCARD uint64_t get_layers_size(uint16_t last) const;
  // create packets in encoding
  void construct_packets(j2k_main_header &main_header);
  // write packets into destination
  void write_packets(j2c_dst_memory &outbuf);
  // write SOT + packet data directly from precinct headers and cblk pool,
  // bypassing the j2c_packet[] intermediate.  Requires that packet headers
  // have been built (build_packet_headers / t1_encode_packet) so that
  // cp->packet_header and block->compressed_data are valid.
  void write_packets_direct(j2k_main_header &main_header, j2c_dst_memory &outbuf);
  void write_packets_direct(j2k_main_header &main_header, std::ofstream &outbuf);
  size_t write_packets_direct(j2k_main_header &main_header, uint8_t *dst);
  // Counts the steps of the packet progression that write_packets_direct() and
  // get_packet_lengths() take for this tile, as create_tile_buf() counts a decoded tile's, adds
  // them to main_header.progression_steps, and throws once the count passes the same budget.  The
  // transcoder writes tiles whose sizes come from its input, in an order (-order) that may be
  // another than the input's, whose steps the decoder counted.
  void check_write_progression_steps(j2k_main_header &main_header);

  // getters
  OPENHTJ2K_MAYBE_UNUSED OPENHTJ2K_NODISCARD uint16_t get_numlayers() const { return this->numlayers; }
  j2k_tile_component *get_tile_component(uint16_t c);
  OPENHTJ2K_NODISCARD uint16_t get_num_components() const { return this->num_components; }
  OPENHTJ2K_NODISCARD bool uses_MCT() const { return this->MCT != 0; }

  OPENHTJ2K_MAYBE_UNUSED OPENHTJ2K_MAYBE_UNUSED uint8_t get_byte_from_tile_buf();
  OPENHTJ2K_MAYBE_UNUSED uint8_t get_bit_from_tile_buf();
  OPENHTJ2K_NODISCARD uint32_t get_length() const;
  OPENHTJ2K_NODISCARD uint32_t get_tile_part_size() const;
  OPENHTJ2K_MAYBE_UNUSED uint32_t get_buf_length();
};

// Largest HT refinement segment (ISO/IEC 15444-15 B.2: Lref < 2047).  The HT
// cleanup coders reserve this much after the cleanup segment when refsegment is set.
constexpr uint32_t HT_MAX_LREF = 2046;

// Sets the code-block data pool of the calling thread (nullptr: code-block data is
// malloc'ed) and returns the previous one.
cblk_data_pool *swap_thread_cblk_pool(cblk_data_pool *pool);

int32_t htj2k_cleanup_encode(j2k_codeblock *block, uint8_t ROIshift) noexcept;
int32_t htj2k_encode(j2k_codeblock *block, uint8_t ROIshift) noexcept;
// info, when given, receives the lengths needed to cut the refinement segment after SigProp.
int32_t htj2k_encode_refined(j2k_codeblock *block, uint8_t ROIshift,
                             ht_refinement_info *info = nullptr) noexcept;
int32_t ebcot_encode(j2k_codeblock *block, uint8_t ROIshift) noexcept;
// Block-coder dispatch on the code-block style: HT (Part 15) or EBCOT (Part 1).
inline int32_t encode_codeblock(j2k_codeblock *block, uint8_t ROIshift) noexcept {
  if (block->Cmodes & HT)
    return block->ht_refine_planes ? htj2k_encode_refined(block, ROIshift) : htj2k_encode(block, ROIshift);
  return ebcot_encode(block, ROIshift);
}
}  // namespace open_htj2k
