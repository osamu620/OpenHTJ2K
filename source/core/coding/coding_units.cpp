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
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cassert>
#include <exception>
#include <stdexcept>
#ifdef OPENHTJ2K_THREAD
  #include <thread>
#endif
#include "coding_units.hpp"
#include "block_decoding.hpp"
#include "ht_rate_control.hpp"
#include "dwt.hpp"
#include "color.hpp"
#include "finalize_narrow.hpp"
#include "subband_row_buf.hpp"
#include "stream_row_map.hpp"
#include "message_internal.hpp"
#if defined(OPENHTJ2K_ENABLE_WASM_SIMD)
  #include <wasm_simd128.h>
#endif

namespace open_htj2k {

namespace {

// Maximum number of coding passes for j2k_codeblock::pass_length[] array
constexpr uint8_t kMaxCodingPasses = 128;
// Upper bound on Lblock, the number of bits used to signal a code-block
// segment length.  A segment length never needs more than 32 bits.
constexpr uint8_t kMaxLblock = 32;

// A code-block segment length is signalled in Lblock plus a few more bits (B.10.7.1);
// as a length has at most 32 bits, more come from a malformed packet header (an
// Lblock grown far past any real length) and would not fit the 32-bit length.
void check_segment_length_bits(uint32_t bits) {
  if (bits > 32) {
    open_htj2k::detail::fail("Code-block segment length of %u bits — malformed packet header.", bits);
  }
}

uint32_t read_segment_length(buf_chain *packet_header, uint32_t bits) {
  check_segment_length_bits(bits);
  return packet_header->get_N_bits(static_cast<uint8_t>(bits));
}

// Reported once per tile: parse_packet_header stops at the first code-block
// whose signalling is missing, and every later call returns before reading.
void warn_truncated_packet_header() {
  open_htj2k::detail::warn("codestream ends inside a packet header — decoding the partial data.");
}

// RAII guard for placement-new array construction loops.
//
// Pattern:
//   T *arr = static_cast<T *>(operator new[](sizeof(T) * n));
//   placement_new_array_guard<T> guard(arr);
//   for (uint32_t i = 0; i < n; ++i) {
//     new (&arr[i]) T(...);
//     guard.commit_one();
//   }
//   guard.release();          // success — leave the array intact for the owner
//
// If any T(...) throws, ~placement_new_array_guard destroys the elements
// already constructed (0..constructed-1), frees the raw storage, and the
// exception propagates to the caller.  This keeps the placement-new pattern
// (used for non-default-constructible types like j2k_subband, j2k_precinct,
// j2k_codeblock) exception-safe without requiring extra member fields on the
// owning class.
template <typename T>
struct placement_new_array_guard {
  T *base;
  uint32_t constructed = 0;
  explicit placement_new_array_guard(T *b) : base(b) {}
  ~placement_new_array_guard() {
    if (base) {
      for (uint32_t i = 0; i < constructed; ++i) base[i].~T();
      operator delete[](base);
    }
  }
  placement_new_array_guard(const placement_new_array_guard &)            = delete;
  placement_new_array_guard &operator=(const placement_new_array_guard &) = delete;
  void commit_one() noexcept { ++constructed; }
  void release() noexcept { base = nullptr; }
};
}  // namespace

// ─────────────────────────────────────────────────────────────────────────────
// Line-decode supporting types (file-scope, internal to this TU)
// ─────────────────────────────────────────────────────────────────────────────

// Source context for one idwt_2d_state level.
struct idwt_level_src_ctx {
  int32_t v0;      // first row of this resolution in full-tile space
  int32_t u0, u1;  // horizontal extent of this resolution
  uint8_t transformation;
  dwt_type dir;  // DWT type for this level (BIDIR, HORZ, NO)

  // LL row source: either pull from child idwt_2d_state (levels > 1) or from ll0_buf (level 1).
  bool has_child;
  idwt_2d_state *child_state;    // non-null when has_child
  j2k_subband_row_buf *ll0_buf;  // non-null when !has_child

  // HL / LH / HH subband row buffers for this resolution level.
  j2k_subband_row_buf *hl_buf;
  j2k_subband_row_buf *lh_buf;  // null for HORZ and NO levels
  j2k_subband_row_buf *hh_buf;  // null for HORZ and NO levels

  // Scratch rows for interleaving (allocated per level).
  // lp_tmp: used when has_child=true to receive output of idwt_2d_state_pull_row.
  //         nullptr (not allocated) when has_child=false (direct pointer to ll0_buf used).
  // hp_tmp: no longer allocated — HP data is read directly from subband row buffers.
  sprec_t *lp_tmp;  // LL row scratch (non-null only when has_child=true)
  // ext_buf removed: ring buffer slots now include PSE prefix/suffix (IDWT_RING_PSE_LEFT),
  // so in-place horizontal PSE fill + filter is applied directly on the slot data area.

  // Subband dimensions (set once at init).
  int32_t lp_width;    // width of LL / LH subband
  int32_t hp_width;    // width of HL / HH subband
  int32_t ll_y0;       // pos0.y of LL (used only when !has_child)
  int32_t ll0_height;  // row count of LL0 subband; PSE needed when sub_idx >= ll0_height
  int32_t hl_y0, lh_y0, hh_y0;
  // PSE counts for in-place horizontal filter (precomputed at init).
  int32_t h_pse_left;   // left PSE samples for this level (function of u0%2, transformation)
  int32_t h_pse_right;  // right PSE samples for this level (function of u1%2, transformation)

  // Horizontal IDWT output range (Phase 4B spatial-region decode).  Default
  // = [u0, u1] → full-width horizontal lifting, byte-identical to pre-patch
  // behaviour.  set_line_decode_col_range() can narrow this to the viewport
  // range widened by per-level filter support, which routes the callback
  // into a sub-range horizontal lifter that skips columns whose subband
  // values are zero.
  int32_t col_lo;
  int32_t col_hi;

  // Vertical viewport clip (set_row_range).  Default = [v0, v1] → no change
  // from pre-patch behaviour.  When the caller narrows the range, the
  // halving-with-widen cascade in set_line_decode_row_range shifts these
  // to include the 9/7 filter-support margin.  idwt_level_src_fn can short-
  // circuit rows below row_lo with a zero-filled output.
  int32_t row_lo;
  int32_t row_hi;
  bool use_i32;
  // Zero rows this level has written above row_lo since the window was last reset.  Those
  // rows come first and are all zero, and lifting keeps a zero row between zero rows at zero,
  // so once every ring slot (or the HORZ / NO output buffer) has had one, the later ones need
  // no memset.
  int32_t zero_rows;
};

// Whole-sample symmetric extension: reflect idx into [0, len).
// Handles len==1 (single element) and len==0 (empty → returns 0 safely).
static inline int32_t pse_row_idx(int32_t idx, int32_t len) {
  if (len <= 1) return 0;
  const int32_t period = 2 * (len - 1);
  idx                  = ((idx % period) + period) % period;
  return (idx < len) ? idx : period - idx;
}

// Early-exit check for LP+HP both-zero.  Scans 16 uint32 words at a time and
// returns false the moment any non-zero bit pattern (including -0.0f) is seen.
// For dense data the first block fails the test, so cost is O(64 B) per row.
// For JPIP sparse frames the scan runs to completion and the caller skips the
// full interleave + horizontal-IDWT path for this row.
static inline bool lp_hp_both_zero(const sprec_t *lp, int32_t lp_w, const sprec_t *hp, int32_t hp_w) {
  auto scan = [](const sprec_t *row, int32_t w) -> bool {
    const uint32_t *p = reinterpret_cast<const uint32_t *>(row);
    int32_t i         = 0;
    for (; i + 16 <= w; i += 16) {
      uint32_t acc = 0;
      for (int32_t j = 0; j < 16; ++j) acc |= p[i + j];
      if (acc) return false;
    }
    uint32_t acc = 0;
    for (; i < w; ++i) acc |= p[i];
    return acc == 0;
  };
  return scan(lp, lp_w) && scan(hp, hp_w);
}

// Callback invoked by idwt_2d_state::fetch_one() for each source row.
static void idwt_level_src_fn(void *ctx, int32_t abs_row, sprec_t *out) {
  auto *c = static_cast<idwt_level_src_ctx *>(ctx);

  // Row-range skip (set_row_range).  When this source row is below the
  // filter-widened row_lo for this level, emit zero and skip the subband
  // fetches that would otherwise trigger HT codeblock decoding.  The child
  // state's cursor must still advance in lockstep — each LP row (or every
  // row in NO/HORZ levels) consumes exactly one child output — so we
  // recurse into pull_row_ref and discard the result.  The recursion
  // bottoms out at has_child == false; at that leaf the subband row-buffer
  // fetches simply don't happen, which is the intended saving.
  //
  // Upper bound: the outer strip loop caps at effective_H = min(H, row_limit)
  // so rows above row_hi are never emitted; the cascade may fetch a few
  // rows beyond row_hi for lookahead but that's bounded by bottom_pse (<5),
  // not worth a second compare in the hot path.
  //
  // For the full-range case (row_lo == v0) the branch is always false
  // (abs_row is always ≥ v0 by fetch_one's invariant), predicted
  // not-taken, and costs one load + one compare per fetch.
  if (abs_row < c->row_lo) {
    if (c->zero_rows < IDWT_STATE_RING_DEPTH) {
      const int32_t width_z = c->u1 - c->u0;
      if (width_z > 0) memset(out, 0, sizeof(sprec_t) * static_cast<size_t>(width_z));
      ++c->zero_rows;
    }
    bool pulls_child = false;
    if (c->has_child) {
      if (c->dir == DWT_NO || c->dir == DWT_HORZ) {
        pulls_child = true;
      } else {
        // BIDIR: LP rows (even abs_row) consume one child output row.
        pulls_child = ((abs_row & 1) == 0);
      }
    }
    if (pulls_child) {
      (void)idwt_2d_state_pull_row_ref(c->child_state);
    }
    return;
  }

  // ── DWT_NO: passthrough — copy LL row directly ────────────────────────────
  if (c->dir == DWT_NO) {
    const int32_t sub_idx = abs_row - c->v0;
    const sprec_t *lp_ptr;
    if (c->has_child) {
      lp_ptr = idwt_2d_state_pull_row_ref(c->child_state);
      if (lp_ptr == nullptr) {
        memset(out, 0, sizeof(sprec_t) * static_cast<size_t>(c->lp_width));
        return;
      }
    } else {
      const int32_t clamped = pse_row_idx(sub_idx, c->ll0_height);
      lp_ptr                = c->ll0_buf->row_ptr(c->ll_y0 + clamped);
    }
    memcpy(out, lp_ptr, sizeof(sprec_t) * static_cast<size_t>(c->lp_width));
    return;
  }

  // ── DWT_HORZ: all rows are LP-style — horizontal IDWT from LL+H planes ────
  // For HORZ levels, there is no vertical split: abs_row maps 1:1 to subband rows.
  if (c->dir == DWT_HORZ) {
    const int32_t sub_idx = abs_row - c->v0;  // direct row index (no /2)
    const sprec_t *lp_ptr;
    if (c->has_child) {
      lp_ptr = idwt_2d_state_pull_row_ref(c->child_state);
      if (lp_ptr == nullptr) {
        memset(c->lp_tmp, 0, sizeof(sprec_t) * static_cast<size_t>(c->lp_width));
        lp_ptr = c->lp_tmp;
      }
    } else {
      const int32_t clamped = pse_row_idx(sub_idx, c->ll0_height);
      lp_ptr                = c->ll0_buf->row_ptr(c->ll_y0 + clamped);
    }
    const sprec_t *hp_ptr = c->hl_buf->row_ptr(c->hl_y0 + sub_idx);
    const int32_t width   = c->u1 - c->u0;
    if (width <= 0) return;
    // Fast path: both subbands all-zero → horizontal IDWT output is all-zero.
    if (lp_hp_both_zero(lp_ptr, c->lp_width, hp_ptr, c->hp_width)) {
      memset(out, 0, sizeof(sprec_t) * static_cast<size_t>(width));
      return;
    }
    // Horizontal synthesis straight from the planar subband rows (planar
    // kernel where available, interleave + in-place kernels otherwise).
    idwt_1d_row_from_planar(out, lp_ptr, hp_ptr, c->lp_width, c->hp_width, c->u0, c->u1,
                            c->transformation, c->use_i32, c->h_pse_left, c->h_pse_right, c->col_lo,
                            c->col_hi);
    return;
  }

  // ── DWT_BIDIR: LP rows (even) carry LL+HL, HP rows (odd) carry LH+HH ─────
  // LP rows are at even absolute positions; HP at odd.
  const bool lp = (abs_row & 1) == 0;
  // LP sub_idx = floor(abs_row/2) - ll_y0,  where ll_y0 = ceil(v0/2) = (v0+1)>>1
  // HP sub_idx = floor(abs_row/2) - lh_y0,  where lh_y0 = floor(v0/2) = v0>>1
  const int32_t sub_idx = lp ? (abs_row >> 1) - ((c->v0 + 1) >> 1) : (abs_row >> 1) - (c->v0 >> 1);

  // Obtain direct const-pointers to the LP and HP subband data, avoiding
  // unnecessary memcpy to scratch buffers. lp_tmp is only needed when
  // has_child=true (the child state writes its output into lp_tmp).
  const sprec_t *lp_ptr;
  const sprec_t *hp_ptr;

  if (lp) {
    if (c->has_child) {
      // Zero-copy: use pointer directly into child state's ring buffer.
      lp_ptr = idwt_2d_state_pull_row_ref(c->child_state);
      if (lp_ptr == nullptr) {
        memset(c->lp_tmp, 0, sizeof(sprec_t) * static_cast<size_t>(c->lp_width));
        lp_ptr = c->lp_tmp;
      }
    } else {
      const int32_t clamped = pse_row_idx(sub_idx, c->ll0_height);
      lp_ptr                = c->ll0_buf->row_ptr(c->ll_y0 + clamped);  // no copy
    }
    hp_ptr = c->hl_buf->row_ptr(c->hl_y0 + sub_idx);  // no copy
  } else {
    lp_ptr = c->lh_buf->row_ptr(c->lh_y0 + sub_idx);  // no copy
    hp_ptr = c->hh_buf->row_ptr(c->hh_y0 + sub_idx);  // no copy
  }

  // Fast path: both subbands all-zero → horizontal IDWT output is all-zero.
  // For dense codestreams the early-exit scan returns false after ~1 cache
  // line; for sparse JPIP frames this eliminates the per-row interleave +
  // 1D-IDWT cost for absent precincts.
  {
    const int32_t width_z = c->u1 - c->u0;
    if (width_z > 0 && lp_hp_both_zero(lp_ptr, c->lp_width, hp_ptr, c->hp_width)) {
      memset(out, 0, sizeof(sprec_t) * static_cast<size_t>(width_z));
      return;
    }
  }

  // Horizontal synthesis straight from the planar subband rows (planar
  // kernel where available, interleave + in-place kernels otherwise).
  idwt_1d_row_from_planar(out, lp_ptr, hp_ptr, c->lp_width, c->hp_width, c->u0, c->u1,
                          c->transformation, c->use_i32, c->h_pse_left, c->h_pse_right, c->col_lo,
                          c->col_hi);
}

// ─────────────────────────────────────────────────────────────────────────────
// Line-encode supporting types
// ─────────────────────────────────────────────────────────────────────────────

// Forward declaration so fdwt_level_sink_ctx can hold a pointer without the
// full ThreadPool class being visible here (included later under OPENHTJ2K_THREAD).
#ifdef OPENHTJ2K_THREAD
class ThreadPool;
#endif

// Sink context for one fdwt_2d_state level.
struct fdwt_level_sink_ctx {
  int32_t u0;
  // Row of a band = (absolute row of the level's input) >> row_shift: 1 for a level that
  // splits vertically, 0 for one that transforms horizontally only (its rows all go to the
  // HL slot below, which then holds that level's single band, and to the low-pass output).
  int32_t row_shift = 1;
  int32_t lp_width;  // width of LP (LL/LH) output coefficients
  int32_t hp_width;  // width of HP (HL/HH) output coefficients
  sprec_t *lp_tmp;   // scratch for LP deinterleave
  sprec_t *hp_tmp;   // scratch for HP deinterleave

  // HL subband (LP-vert, HP-horiz)
  sprec_t *hl_samples;
  uint32_t hl_stride;
  int32_t hl_y0;
  int32_t hl_h;  // HL band height in rows

  // LH subband (HP-vert, LP-horiz)
  sprec_t *lh_samples;
  uint32_t lh_stride;
  int32_t lh_y0;
  int32_t lh_h;  // LH band height in rows (same as HH band height)

  // HH subband (HP-vert, HP-horiz)
  sprec_t *hh_samples;
  uint32_t hh_stride;
  int32_t hh_y0;

  // LP rows are forwarded to the coarser FDWT state (has_child) or the LL0 buffer.
  bool has_child;
  fdwt_2d_state *child_state;  // non-null when has_child

  // LL0 destination (coarsest level only, when !has_child)
  sprec_t *ll0_samples;
  uint32_t ll0_stride;
  int32_t ll0_y0;

  // Sink-quantize: DWT sink writes directly to codeblock sample_buf,
  // bypassing i_samples. Per-band flat array of codeblock pointers in
  // raster (cy, cx) order with parallel x_start array.
  std::vector<j2k_codeblock *> sink_cblks[3];  // HL=0, LH=1, HH=2
  std::vector<int32_t> sink_x_start[3];
  int32_t sink_num_cblk_x[3] = {};
  int32_t sink_num_cblk_y[3] = {};
  float fscale               = 1.0f;
  bool sink_quantize         = false;
  // When true, lp_tmp/hp_tmp and interleaved_row are read as int32_t bytes
  // (reinterpret_cast on the existing sprec_t* buffers — both types are 4-byte
  // and ring/PSE allocations are sized identically).  Mirrors the state's
  // use_i32 and is set alongside it (encode_line_based_stream overlap setup
  // only — never in the non-overlap fallback because t1_encode reads subband
  // i_samples as float).
  bool use_i32 = false;

  // --- Overlap HT block encoding (populated by encode_line_based_stream) ---
  // cb_h == 0 means overlap is disabled for this level.
  int32_t cb_h          = 0;
  int32_t num_cblk_rows = 0;
  // Per-codeblock-row completion flags: bit0 = HL done, bit1 = LH+HH done.
  // Dispatch fires when both bits are set (flags == 3).
  std::unique_ptr<std::atomic<uint8_t>[]> cblk_row_done;

  // Per-strip scratch ring.  PR1 used N=1; PR2 extends to N = 1 + pool_size
  // (capped at 8) so the FDWT main thread can stamp strip K+N while workers
  // are still cleanup-encoding strip K..K+N-1.  Slot index for strip br is
  // (br % strip_N).  block->sample_buf is (re)stamped into the chosen slot
  // at the start of each new cblk-row strip by stamp_strip_pointers().
  // last_stamped_br tracks the most recent strip stamped so the sink-fn can
  // detect a strip transition.
  //
  // MAX_STRIP_N = 8 matches the cap chosen in encode_line_based_stream.
  // strip_gbufs[i] = gbuf for slot i (copied from
  // StreamingPerCompScratch::LevelRing.slots[i] at setup time so the
  // sink-fn hot path needs no indirection).  strip_remaining points at
  // LevelRing's atomic[N] array; stamp_strip_pointers waits on it before
  // reassigning the slot, and worker lambdas in enc_overlap_dispatch
  // fetch_sub when done.
  enum { MAX_STRIP_N = 8 };
  int32_t strip_N                    = 1;
  int32_t *strip_gbufs[MAX_STRIP_N]  = {};
  std::atomic<int> *strip_remaining  = nullptr;
  int32_t last_stamped_br            = -1;

  j2k_resolution *enc_cr           = nullptr;
  uint8_t enc_ROIshift             = 0;
  j2k_tile::EncodePoolCtx *enc_epc = nullptr;
#ifdef OPENHTJ2K_THREAD
  ThreadPool *enc_pool            = nullptr;
  std::atomic<int> *enc_remaining = nullptr;
#endif
};

// Dispatch HT block encoding for all codeblocks in logical codeblock row `br`
// (0-indexed relative to each band's subband-row origin) at the resolution
// Forward declaration; full definition is after the ThreadPool include below.
static void enc_overlap_dispatch(fdwt_level_sink_ctx *c, int32_t br);
// Rate control (EXPERIMENTAL): codes the code-blocks measured so far (definitions below).
static void rc_flush(j2k_tile::EncodePoolCtx *epc, size_t upto = SIZE_MAX);
static size_t rc_strip_prefix(const j2k_tile::EncodePoolCtx *epc, const void *strip, int32_t br);

// Forward-declared: drain-via-pool spin wait until counter hits zero.  Used
// by stamp_strip_pointers below to back-pressure when a ring slot we want to
// reuse is still being processed by cleanup-encode workers.  Full definition
// after ThreadPool is included.  Only meaningful under OPENHTJ2K_THREAD;
// non-threaded builds run cleanup inline so the counter never lingers > 0.
#ifdef OPENHTJ2K_THREAD
namespace {
inline void dec_strip_barrier_wait(std::atomic<int> &cnt);
}
#endif

// Re-stamp block->sample_buf for every codeblock in cblk-row strip `br`
// into this level's per-strip scratch ring slot.  Called by
// fdwt_level_sink_fn on the first emitted row of each new strip — both legs
// (HL and LH+HH) of the same strip share the slot, so the first leg to fire
// does the stamp and the second short-circuits via cx->last_stamped_br == br.
//
// Slot index for strip br is `br % strip_N`.  In single-threaded mode N=1
// effectively (and the wait is a no-op because enc_overlap_dispatch already
// ran cleanup synchronously).  In multi-threaded mode N = 1 + pool_size so
// workers running strip K..K+N-1 do not collide with the main thread's
// stamp for strip K+N; if the FDWT outpaces cleanup the main thread joins
// the worker pool via dec_strip_barrier_wait until the wrap-around slot
// drains to remaining == 0.
//
// remaining[slot] is set to the strip's cblk count AT STAMP TIME, BEFORE
// enc_overlap_dispatch pushes the workers — safe because dispatch fires
// only on the strip's LAST row (after stamp has already run on its first
// row).  Workers fetch_sub(1, release) per htj2k_encode; main thread
// fetch_load(acquire) gives happens-before on the prior block writes.
static inline void stamp_strip_pointers(fdwt_level_sink_ctx *c, int32_t br) {
  const int32_t slot_idx = (c->strip_N <= 1) ? 0 : (br % c->strip_N);
  // Rate control: a new strip br of a level codes the code-blocks measured up to the
  // level's strip br - 2, whose slot it may reuse (the rate control has at least two
  // slots); strip br - 1 waits a strip, so that its measuring is done by then.  The rule
  // does not depend on the number of slots, so neither does the output.
  if (c->enc_epc != nullptr && c->enc_epc->rc != nullptr) {
    const size_t upto = rc_strip_prefix(c->enc_epc, c, br - 2);
    if (upto) rc_flush(c->enc_epc, upto);
  }
  // Back-pressure: wait until the prior occupant of this slot has fully
  // drained.  In single-threaded mode the load returns 0 immediately
  // (cleanup ran inline before the previous stamp returned).  In MT mode
  // we drain by running pool tasks on the main thread until done.
#ifdef OPENHTJ2K_THREAD
  if (c->strip_remaining != nullptr && c->strip_remaining[slot_idx].load(std::memory_order_acquire) > 0) {
    dec_strip_barrier_wait(c->strip_remaining[slot_idx]);
  }
#endif

  int32_t *pbuf      = c->strip_gbufs[slot_idx];
  int32_t cblk_count = 0;
  for (uint8_t b = 0; b < 3; ++b) {
    const int32_t ncx = c->sink_num_cblk_x[b];
    if (ncx == 0) continue;
    const int32_t ncy = c->sink_num_cblk_y[b];
    if (br < 0 || br >= ncy) continue;
    for (int32_t xi = 0; xi < ncx; ++xi) {
      j2k_codeblock *block = c->sink_cblks[b][static_cast<size_t>(br * ncx + xi)];
      const uint32_t QWx2  = round_up(block->size.x, 8U);
      const uint32_t QHx2  = round_up(block->size.y, 8U);
      block->sample_buf    = pbuf;
      block->pre_quantized = true;
      pbuf += QWx2 * QHx2;
      ++cblk_count;
    }
  }

  // Publish the dispatch count BEFORE enc_overlap_dispatch fires (which
  // happens later, on the strip's last row).  Workers will fetch_sub(1)
  // each as they complete; when remaining hits 0 the slot is reusable.
  // memory_order_release pairs with the worker's acquire-side ordering
  // on cleanup completion writes.
  if (c->strip_remaining != nullptr) {
    c->strip_remaining[slot_idx].store(cblk_count, std::memory_order_release);
  }
}

// Quantize one DWT row and scatter into codeblock sample_buf.
static inline void sink_quantize_row(const sprec_t *src, int32_t sub_row, int32_t band_idx,
                                     fdwt_level_sink_ctx *c) {
  const int32_t ncx         = c->sink_num_cblk_x[band_idx];
  const int32_t cb_h        = c->cb_h;
  const int32_t cy          = sub_row / cb_h;
  const int32_t row_in_cblk = sub_row - cy * cb_h;
  const auto &cblks         = c->sink_cblks[band_idx];
  const auto &xstarts       = c->sink_x_start[band_idx];

  for (int32_t xi = 0; xi < ncx; ++xi) {
    j2k_codeblock *block = cblks[static_cast<size_t>(cy * ncx + xi)];
    if (row_in_cblk >= static_cast<int32_t>(block->size.y)) continue;
    // Use per-block stepsize for correct per-band quantization
    // Only the reversible 5/3 (1) is lossless: 0 is the 9/7, 2 or more an ATK kernel.
    const bool reversible = block->transformation == 1;
    float fs              = 1.0f / block->stepsize;
    fs /= (1 << FRACBITS);
    if (reversible) fs = 1.0f;
    int32_t *dp      = block->sample_buf + row_in_cblk * static_cast<int32_t>(block->blksampl_stride);
    const sprec_t *s = src + xstarts[static_cast<size_t>(xi)];
    const int32_t w  = static_cast<int32_t>(block->size.x);
    // Locals, not block members: dp stores may alias them, which would stop
    // the scalar loop from vectorizing.
    uint32_t or_acc = 0;
    {
#if defined(__AVX2__)
      const __m256i vone      = _mm256_set1_epi32(1);
      const __m256 vscale     = _mm256_set1_ps(fs);
      const __m256i vsentinel = _mm256_set1_epi32(INT32_MIN);
      __m256i vor             = _mm256_setzero_si256();
      int32_t col             = 0;
      for (; col + 15 < w; col += 16) {
        __m256i v0, v1;
        if (reversible) {
          v0 = _mm256_cvttps_epi32(_mm256_loadu_ps(s + col));
          v1 = _mm256_cvttps_epi32(_mm256_loadu_ps(s + col + 8));
        } else {
          v0 = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_loadu_ps(s + col), vscale));
          v1 = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_loadu_ps(s + col + 8), vscale));
        }
        __m256i s0    = _mm256_srli_epi32(v0, 31);
        __m256i s1    = _mm256_srli_epi32(v1, 31);
        v0            = _mm256_abs_epi32(v0);
        v1            = _mm256_abs_epi32(v1);
        __m256i mask0 = _mm256_cmpgt_epi32(v0, _mm256_setzero_si256());
        __m256i mask1 = _mm256_cmpgt_epi32(v1, _mm256_setzero_si256());
        vor           = _mm256_or_si256(vor, _mm256_or_si256(mask0, mask1));
        __m256i vone0 = _mm256_and_si256(mask0, vone);
        __m256i vone1 = _mm256_and_si256(mask1, vone);
        v0            = _mm256_add_epi32(_mm256_slli_epi32(_mm256_sub_epi32(v0, vone0), 1),
                                         _mm256_and_si256(s0, mask0));
        v1            = _mm256_add_epi32(_mm256_slli_epi32(_mm256_sub_epi32(v1, vone1), 1),
                                         _mm256_and_si256(s1, mask1));
        // Set sentinel bit 31 for significant samples
        v0 = _mm256_or_si256(v0, _mm256_and_si256(mask0, vsentinel));
        v1 = _mm256_or_si256(v1, _mm256_and_si256(mask1, vsentinel));
        _mm256_storeu_si256((__m256i *)(dp + col), v0);
        _mm256_storeu_si256((__m256i *)(dp + col + 8), v1);
      }
      if (!_mm256_testz_si256(vor, vor)) block->pre_or_val |= 1;
      for (; col < w; ++col) {
#elif defined(OPENHTJ2K_ENABLE_ARM_NEON)
      const float32x4_t vscale  = vdupq_n_f32(fs);
      const int32x4_t vone      = vdupq_n_s32(1);
      const int32x4_t vsentinel = vdupq_n_s32(INT32_MIN);
      uint32x4_t vor            = vdupq_n_u32(0);
      int32_t col               = 0;
      for (; col + 7 < w; col += 8) {
        int32x4_t v0, v1;
        if (reversible) {
          v0 = vcvtq_s32_f32(vld1q_f32(s + col));
          v1 = vcvtq_s32_f32(vld1q_f32(s + col + 4));
        } else {
          v0 = vcvtq_s32_f32(vmulq_f32(vld1q_f32(s + col), vscale));
          v1 = vcvtq_s32_f32(vmulq_f32(vld1q_f32(s + col + 4), vscale));
        }
        int32x4_t s0     = vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32(v0), 31));
        int32x4_t s1     = vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32(v1), 31));
        v0               = vabsq_s32(v0);
        v1               = vabsq_s32(v1);
        uint32x4_t mask0 = vcgtq_s32(v0, vdupq_n_s32(0));
        uint32x4_t mask1 = vcgtq_s32(v1, vdupq_n_s32(0));
        vor              = vorrq_u32(vor, vorrq_u32(mask0, mask1));
        int32x4_t vone0  = vandq_s32(vreinterpretq_s32_u32(mask0), vone);
        int32x4_t vone1  = vandq_s32(vreinterpretq_s32_u32(mask1), vone);
        v0               = vaddq_s32(vshlq_n_s32(vsubq_s32(v0, vone0), 1),
                                     vandq_s32(s0, vreinterpretq_s32_u32(mask0)));
        v1               = vaddq_s32(vshlq_n_s32(vsubq_s32(v1, vone1), 1),
                                     vandq_s32(s1, vreinterpretq_s32_u32(mask1)));
        v0               = vorrq_s32(v0, vandq_s32(vreinterpretq_s32_u32(mask0), vsentinel));
        v1               = vorrq_s32(v1, vandq_s32(vreinterpretq_s32_u32(mask1), vsentinel));
        vst1q_s32(dp + col, v0);
        vst1q_s32(dp + col + 4, v1);
      }
      if (vmaxvq_u32(vor) != 0) block->pre_or_val |= 1;
      for (; col < w; ++col) {
#elif defined(OPENHTJ2K_ENABLE_SSE2)
      const __m128 vscale = _mm_set1_ps(fs);
      __m128i vor         = _mm_setzero_si128();
      int32_t col         = 0;
      for (; col + 7 < w; col += 8) {
        __m128 f0 = _mm_loadu_ps(s + col), f1 = _mm_loadu_ps(s + col + 4);
        if (!reversible) {
          f0 = _mm_mul_ps(f0, vscale);
          f1 = _mm_mul_ps(f1, vscale);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dp + col),
                         htj2k_magsgn_sse2(_mm_cvttps_epi32(f0), vor));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dp + col + 4),
                         htj2k_magsgn_sse2(_mm_cvttps_epi32(f1), vor));
      }
      if (any_nonzero_sse2(vor)) block->pre_or_val |= 1;
      for (; col < w; ++col) {
#else
      int32_t col = 0;
      for (; col < w; ++col) {
#endif
        const int32_t temp = reversible ? static_cast<int32_t>(s[col])
                                        : static_cast<int32_t>(static_cast<float>(s[col]) * fs);
        dp[col]            = htj2k_magsgn(temp, or_acc);
      }
      if (or_acc) block->pre_or_val |= 1;
    }
    if (static_cast<int32_t>(block->blksampl_stride) > w)
      memset(dp + w, 0,
             static_cast<size_t>(block->blksampl_stride - static_cast<size_t>(w)) * sizeof(int32_t));
    // Zero ALL trailing rows from size.y to QHx2 when this is the last row.
    // With sentinel-in-sample, there is no separate sigma buffer; make_storage
    // derives sigma from bit 31, so trailing rows must be zero to avoid
    // garbage significance.
    if (row_in_cblk == static_cast<int32_t>(block->size.y) - 1) {
      const uint32_t QHx2 = (block->size.y + 7U) & ~7U;
      const int32_t trail_rows = static_cast<int32_t>(QHx2) - static_cast<int32_t>(block->size.y);
      if (trail_rows > 0) {
        memset(dp + static_cast<ptrdiff_t>(block->blksampl_stride), 0,
               static_cast<size_t>(trail_rows) * static_cast<size_t>(block->blksampl_stride) * sizeof(int32_t));
      }
    }
  }
}

// int32 variant of sink_quantize_row: same scatter+sign-pack logic, but src is
// already int32 (no cvttps/mul_ps).  Only reachable for reversible 5/3
// codeblocks (transformation == 1) — the lossy stepsize branch is dropped.
static inline void sink_quantize_row_i32(const int32_t *src, int32_t sub_row, int32_t band_idx,
                                         fdwt_level_sink_ctx *c) {
  const int32_t ncx         = c->sink_num_cblk_x[band_idx];
  const int32_t cb_h        = c->cb_h;
  const int32_t cy          = sub_row / cb_h;
  const int32_t row_in_cblk = sub_row - cy * cb_h;
  const auto &cblks         = c->sink_cblks[band_idx];
  const auto &xstarts       = c->sink_x_start[band_idx];

  for (int32_t xi = 0; xi < ncx; ++xi) {
    j2k_codeblock *block = cblks[static_cast<size_t>(cy * ncx + xi)];
    if (row_in_cblk >= static_cast<int32_t>(block->size.y)) continue;
    int32_t *dp      = block->sample_buf + row_in_cblk * static_cast<int32_t>(block->blksampl_stride);
    const int32_t *s = src + xstarts[static_cast<size_t>(xi)];
    const int32_t w  = static_cast<int32_t>(block->size.x);
    uint32_t or_acc  = 0;  // a local: dp stores may alias block members
    {
#if defined(__AVX2__)
      const __m256i vone      = _mm256_set1_epi32(1);
      const __m256i vsentinel = _mm256_set1_epi32(INT32_MIN);
      __m256i vor             = _mm256_setzero_si256();
      int32_t col             = 0;
      for (; col + 15 < w; col += 16) {
        __m256i v0    = _mm256_loadu_si256((const __m256i *)(s + col));
        __m256i v1    = _mm256_loadu_si256((const __m256i *)(s + col + 8));
        __m256i s0    = _mm256_srli_epi32(v0, 31);
        __m256i s1    = _mm256_srli_epi32(v1, 31);
        v0            = _mm256_abs_epi32(v0);
        v1            = _mm256_abs_epi32(v1);
        __m256i mask0 = _mm256_cmpgt_epi32(v0, _mm256_setzero_si256());
        __m256i mask1 = _mm256_cmpgt_epi32(v1, _mm256_setzero_si256());
        vor           = _mm256_or_si256(vor, _mm256_or_si256(mask0, mask1));
        __m256i vone0 = _mm256_and_si256(mask0, vone);
        __m256i vone1 = _mm256_and_si256(mask1, vone);
        v0            = _mm256_add_epi32(_mm256_slli_epi32(_mm256_sub_epi32(v0, vone0), 1),
                                         _mm256_and_si256(s0, mask0));
        v1            = _mm256_add_epi32(_mm256_slli_epi32(_mm256_sub_epi32(v1, vone1), 1),
                                         _mm256_and_si256(s1, mask1));
        v0 = _mm256_or_si256(v0, _mm256_and_si256(mask0, vsentinel));
        v1 = _mm256_or_si256(v1, _mm256_and_si256(mask1, vsentinel));
        _mm256_storeu_si256((__m256i *)(dp + col), v0);
        _mm256_storeu_si256((__m256i *)(dp + col + 8), v1);
      }
      if (!_mm256_testz_si256(vor, vor)) block->pre_or_val |= 1;
      for (; col < w; ++col) {
#elif defined(OPENHTJ2K_ENABLE_ARM_NEON)
      const int32x4_t vone      = vdupq_n_s32(1);
      const int32x4_t vsentinel = vdupq_n_s32(INT32_MIN);
      uint32x4_t vor            = vdupq_n_u32(0);
      int32_t col               = 0;
      for (; col + 7 < w; col += 8) {
        int32x4_t v0     = vld1q_s32(s + col);
        int32x4_t v1     = vld1q_s32(s + col + 4);
        int32x4_t s0     = vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32(v0), 31));
        int32x4_t s1     = vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32(v1), 31));
        v0               = vabsq_s32(v0);
        v1               = vabsq_s32(v1);
        uint32x4_t mask0 = vcgtq_s32(v0, vdupq_n_s32(0));
        uint32x4_t mask1 = vcgtq_s32(v1, vdupq_n_s32(0));
        vor              = vorrq_u32(vor, vorrq_u32(mask0, mask1));
        int32x4_t vone0  = vandq_s32(vreinterpretq_s32_u32(mask0), vone);
        int32x4_t vone1  = vandq_s32(vreinterpretq_s32_u32(mask1), vone);
        v0               = vaddq_s32(vshlq_n_s32(vsubq_s32(v0, vone0), 1),
                                     vandq_s32(s0, vreinterpretq_s32_u32(mask0)));
        v1               = vaddq_s32(vshlq_n_s32(vsubq_s32(v1, vone1), 1),
                                     vandq_s32(s1, vreinterpretq_s32_u32(mask1)));
        v0               = vorrq_s32(v0, vandq_s32(vreinterpretq_s32_u32(mask0), vsentinel));
        v1               = vorrq_s32(v1, vandq_s32(vreinterpretq_s32_u32(mask1), vsentinel));
        vst1q_s32(dp + col, v0);
        vst1q_s32(dp + col + 4, v1);
      }
      if (vmaxvq_u32(vor) != 0) block->pre_or_val |= 1;
      for (; col < w; ++col) {
#elif defined(OPENHTJ2K_ENABLE_SSE2)
      __m128i vor = _mm_setzero_si128();
      int32_t col = 0;
      for (; col + 7 < w; col += 8) {
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(s + col));
        const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(s + col + 4));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dp + col), htj2k_magsgn_sse2(v0, vor));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dp + col + 4), htj2k_magsgn_sse2(v1, vor));
      }
      if (any_nonzero_sse2(vor)) block->pre_or_val |= 1;
      for (; col < w; ++col) {
#else
      int32_t col = 0;
      for (; col < w; ++col) {
#endif
        dp[col] = htj2k_magsgn(s[col], or_acc);
      }
      if (or_acc) block->pre_or_val |= 1;
    }
    if (static_cast<int32_t>(block->blksampl_stride) > w)
      memset(dp + w, 0,
             static_cast<size_t>(block->blksampl_stride - static_cast<size_t>(w)) * sizeof(int32_t));
    if (row_in_cblk == static_cast<int32_t>(block->size.y) - 1) {
      const uint32_t QHx2 = (block->size.y + 7U) & ~7U;
      const int32_t trail_rows = static_cast<int32_t>(QHx2) - static_cast<int32_t>(block->size.y);
      if (trail_rows > 0) {
        memset(dp + static_cast<ptrdiff_t>(block->blksampl_stride), 0,
               static_cast<size_t>(trail_rows) * static_cast<size_t>(block->blksampl_stride) * sizeof(int32_t));
      }
    }
  }
}

// Sink callback invoked by fdwt_2d_state after each row has been through H-DWT.
// The interleaved_row has u1-u0 samples: LP at u0%2 offsets, HP at (1-u0%2) offsets.
//
// When c->use_i32 is true, interleaved_row's bytes are int32_t (storage type
// switched at the state level for reversible 5/3); we reinterpret_cast and
// deinterleave as int32, write int32 into lp_tmp/hp_tmp, and call the int32
// sink/memcpy/push paths.
// Planar sink: same routing as fdwt_level_sink_fn below, but receives the
// horizontal output as LP/HP planes straight from the planar FDWT kernel —
// the interleave→deinterleave round trip is skipped entirely.
// When c->use_i32 is true the plane bytes are int32_t (reversible 5/3 pipe).
// sizeof(int32_t) == sizeof(sprec_t), so the memcpy and child-push legs are
// shared; only the quantize calls and the LL0 conversion branch on use_i32.
static void fdwt_level_sink_planes_fn(void *ctx, bool is_hp, int32_t abs_row, const sprec_t *lp_row,
                                      const sprec_t *hp_row) {
  auto *c = static_cast<fdwt_level_sink_ctx *>(ctx);

  // Strip-ring stamp: re-stamp block->sample_buf at the first emitted row of
  // each new cblk-row strip.  In the overlap path, hl_y0 == lh_y0 (asserted
  // at setup), so both legs compute the same strip index for the same
  // vertical position.  Whichever leg fires first for strip br does the
  // stamp; the other leg short-circuits via the equality check.
  // sink_quantize_row* reads block->sample_buf, so this must run BEFORE the
  // sink_quantize_row* calls below.
  if (c->cb_h > 0 && c->sink_quantize) {
    const int32_t band_y0 = is_hp ? c->lh_y0 : c->hl_y0;
    const int32_t sub_row = (abs_row >> c->row_shift) - band_y0;
    const int32_t br_curr = sub_row / c->cb_h;
    if (br_curr != c->last_stamped_br) {
      stamp_strip_pointers(c, br_curr);
      c->last_stamped_br = br_curr;
    }
  }

  if (!is_hp) {
    // LP vertical row: HP-horiz → HL, LP-horiz → child/LL0
    const int32_t hl_sub = (abs_row >> c->row_shift) - c->hl_y0;
    if (c->sink_quantize) {
      if (c->use_i32)
        sink_quantize_row_i32(reinterpret_cast<const int32_t *>(hp_row), hl_sub, 0, c);
      else
        sink_quantize_row(hp_row, hl_sub, 0, c);
    } else if (c->hp_width > 0) {  // an empty subband may have no buffer
      memcpy(c->hl_samples + static_cast<ptrdiff_t>(hl_sub) * static_cast<ptrdiff_t>(c->hl_stride), hp_row,
             static_cast<size_t>(c->hp_width) * sizeof(sprec_t));
    }
    if (c->has_child) {
      fdwt_2d_state_push_row(c->child_state, lp_row);  // i32: bytes stay int32; child reads accordingly
    } else if (c->use_i32) {
      // Coarsest level: LL0 is sequentially t1_encoded after finalize and
      // expects float in i_samples.  Convert int32 → float on this small row
      // (subsampled by 2^NL, runs ≪ once per pushed input row).
      const int32_t *lp_i  = reinterpret_cast<const int32_t *>(lp_row);
      const int32_t ll_sub = (abs_row >> c->row_shift) - c->ll0_y0;
      sprec_t *ll_dst =
          c->ll0_samples + static_cast<ptrdiff_t>(ll_sub) * static_cast<ptrdiff_t>(c->ll0_stride);
      int32_t k = 0;
#if defined(__AVX2__)
      for (; k + 7 < c->lp_width; k += 8) {
        __m256 v = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *)(lp_i + k)));
        _mm256_storeu_ps(ll_dst + k, v);
      }
#elif defined(OPENHTJ2K_ENABLE_ARM_NEON)
      for (; k + 3 < c->lp_width; k += 4) {
        vst1q_f32(ll_dst + k, vcvtq_f32_s32(vld1q_s32(lp_i + k)));
      }
#endif
      for (; k < c->lp_width; ++k) ll_dst[k] = static_cast<sprec_t>(lp_i[k]);
    } else if (c->lp_width > 0) {  // an empty LL band may have no buffer
      const int32_t ll_sub = (abs_row >> c->row_shift) - c->ll0_y0;
      memcpy(c->ll0_samples + static_cast<ptrdiff_t>(ll_sub) * static_cast<ptrdiff_t>(c->ll0_stride),
             lp_row, static_cast<size_t>(c->lp_width) * sizeof(sprec_t));
    }
    if (c->cb_h > 0) {
      const int32_t br   = hl_sub / c->cb_h;
      const int32_t last = std::min((br + 1) * c->cb_h, c->hl_h) - 1;
      if (hl_sub == last) {
        const uint8_t old =
            c->cblk_row_done[static_cast<size_t>(br)].fetch_or(1, std::memory_order_acq_rel);
        if ((old | 1) == 3) enc_overlap_dispatch(c, br);
      }
    }
  } else {
    // HP vertical row: LP-horiz → LH, HP-horiz → HH
    const int32_t hp_sub = (abs_row >> c->row_shift) - c->lh_y0;
    if (c->sink_quantize) {
      if (c->use_i32) {
        sink_quantize_row_i32(reinterpret_cast<const int32_t *>(lp_row), hp_sub, 1, c);
        sink_quantize_row_i32(reinterpret_cast<const int32_t *>(hp_row), hp_sub, 2, c);
      } else {
        sink_quantize_row(lp_row, hp_sub, 1, c);
        sink_quantize_row(hp_row, hp_sub, 2, c);
      }
    } else {  // an empty subband may have no buffer
      if (c->lp_width > 0)
        memcpy(c->lh_samples + static_cast<ptrdiff_t>(hp_sub) * static_cast<ptrdiff_t>(c->lh_stride),
               lp_row, static_cast<size_t>(c->lp_width) * sizeof(sprec_t));
      if (c->hp_width > 0)
        memcpy(c->hh_samples + static_cast<ptrdiff_t>(hp_sub) * static_cast<ptrdiff_t>(c->hh_stride),
               hp_row, static_cast<size_t>(c->hp_width) * sizeof(sprec_t));
    }
    if (c->cb_h > 0) {
      const int32_t br   = hp_sub / c->cb_h;
      const int32_t last = std::min((br + 1) * c->cb_h, c->lh_h) - 1;
      if (hp_sub == last) {
        const uint8_t old =
            c->cblk_row_done[static_cast<size_t>(br)].fetch_or(2, std::memory_order_acq_rel);
        if ((old | 2) == 3) enc_overlap_dispatch(c, br);
      }
    }
  }
}

// Interleaved sink: deinterleaves the row into lp_tmp/hp_tmp (int32 or float
// per c->use_i32), then routes through fdwt_level_sink_planes_fn above —
// which also does the strip-ring stamp before any sink_quantize_row* call.
static void fdwt_level_sink_fn(void *ctx, bool is_hp, int32_t abs_row, const sprec_t *interleaved_row) {
  auto *c = static_cast<fdwt_level_sink_ctx *>(ctx);

  const int32_t u_off = c->u0 & 1;

  if (c->use_i32) {
    const int32_t *intr_i = reinterpret_cast<const int32_t *>(interleaved_row);
    int32_t *lp_i         = reinterpret_cast<int32_t *>(c->lp_tmp);
    int32_t *hp_i         = reinterpret_cast<int32_t *>(c->hp_tmp);
    const int32_t *lp_src = intr_i + u_off;
    const int32_t *hp_src = intr_i + (1 - u_off);
#if defined(__AVX2__)
    {
      int32_t i = 0;
      for (; i + 7 < c->lp_width; i += 8) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(lp_src + i * 2));
        __m256i b = _mm256_loadu_si256((const __m256i *)(lp_src + i * 2 + 8));
        __m256i lo =
            _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), 0x88));
        lo = _mm256_permutevar8x32_epi32(lo, _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7));
        _mm256_storeu_si256((__m256i *)(lp_i + i), lo);
      }
      for (; i < c->lp_width; ++i) lp_i[i] = lp_src[2 * i];
      i = 0;
      for (; i + 7 < c->hp_width; i += 8) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(hp_src + i * 2));
        __m256i b = _mm256_loadu_si256((const __m256i *)(hp_src + i * 2 + 8));
        __m256i lo =
            _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), 0x88));
        lo = _mm256_permutevar8x32_epi32(lo, _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7));
        _mm256_storeu_si256((__m256i *)(hp_i + i), lo);
      }
      for (; i < c->hp_width; ++i) hp_i[i] = hp_src[2 * i];
    }
#elif defined(OPENHTJ2K_ENABLE_ARM_NEON)
    {
      // vld2q deinterleaves natively: one pass fills both LP and HP rows.
      const int32_t min_w = std::min(c->lp_width, c->hp_width);
      int32_t i           = 0;
      for (; i + 3 < min_w; i += 4) {
        int32x4x2_t t = vld2q_s32(intr_i + 2 * i);
        vst1q_s32(lp_i + i, t.val[u_off]);
        vst1q_s32(hp_i + i, t.val[1 - u_off]);
      }
      for (int32_t j = i; j < c->lp_width; ++j) lp_i[j] = lp_src[2 * j];
      for (int32_t j = i; j < c->hp_width; ++j) hp_i[j] = hp_src[2 * j];
    }
#else
    for (int32_t i = 0; i < c->lp_width; ++i) lp_i[i] = lp_src[2 * i];
    for (int32_t i = 0; i < c->hp_width; ++i) hp_i[i] = hp_src[2 * i];
#endif

    fdwt_level_sink_planes_fn(ctx, is_hp, abs_row, c->lp_tmp, c->hp_tmp);
    return;
  }

#if defined(__AVX2__)
  {
    const sprec_t *lp_src = interleaved_row + u_off;
    const sprec_t *hp_src = interleaved_row + (1 - u_off);
    int32_t i             = 0;
    for (; i + 7 < c->lp_width; i += 8) {
      __m256 a  = _mm256_loadu_ps(lp_src + i * 2);
      __m256 b  = _mm256_loadu_ps(lp_src + i * 2 + 8);
      __m256 lo = _mm256_shuffle_ps(a, b, 0x88);
      lo        = _mm256_permutevar8x32_ps(lo, _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7));
      _mm256_storeu_ps(c->lp_tmp + i, lo);
    }
    for (; i < c->lp_width; ++i) c->lp_tmp[i] = lp_src[2 * i];
    i = 0;
    for (; i + 7 < c->hp_width; i += 8) {
      __m256 a  = _mm256_loadu_ps(hp_src + i * 2);
      __m256 b  = _mm256_loadu_ps(hp_src + i * 2 + 8);
      __m256 lo = _mm256_shuffle_ps(a, b, 0x88);
      lo        = _mm256_permutevar8x32_ps(lo, _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7));
      _mm256_storeu_ps(c->hp_tmp + i, lo);
    }
    for (; i < c->hp_width; ++i) c->hp_tmp[i] = hp_src[2 * i];
  }
#elif defined(OPENHTJ2K_ENABLE_ARM_NEON)
  {
    // vld2q deinterleaves natively: one pass fills both LP and HP rows.
    const int32_t min_w = std::min(c->lp_width, c->hp_width);
    int32_t i           = 0;
    for (; i + 3 < min_w; i += 4) {
      float32x4x2_t t = vld2q_f32(interleaved_row + 2 * i);
      vst1q_f32(c->lp_tmp + i, t.val[u_off]);
      vst1q_f32(c->hp_tmp + i, t.val[1 - u_off]);
    }
    for (int32_t j = i; j < c->lp_width; ++j) c->lp_tmp[j] = interleaved_row[2 * j + u_off];
    for (int32_t j = i; j < c->hp_width; ++j) c->hp_tmp[j] = interleaved_row[2 * j + (1 - u_off)];
  }
#else
  for (int32_t i = 0; i < c->lp_width; ++i) c->lp_tmp[i] = interleaved_row[2 * i + u_off];
  for (int32_t i = 0; i < c->hp_width; ++i) c->hp_tmp[i] = interleaved_row[2 * i + (1 - u_off)];
#endif

  // Route through the planes sink (identical logic; lp_tmp/hp_tmp now hold
  // the deinterleaved planes).
  fdwt_level_sink_planes_fn(ctx, is_hp, abs_row, c->lp_tmp, c->hp_tmp);
}

// Per-component line-encode state.
struct j2k_tcomp_line_enc {
  int32_t NL_active;                            // number of FDWT levels (== component NL for encoder)
  std::unique_ptr<fdwt_2d_state[]> states;      // [NL_active]; states[NL_active-1] = finest
  std::unique_ptr<fdwt_level_sink_ctx[]> ctxs;  // [NL_active]

  // Lazily-allocated int32 scratch for push_line_enc when the finest state's
  // use_i32 is true: caller passes a float row, we cvtt into this buffer and
  // hand its int32 bytes (reinterpret_cast to sprec_t*) to fdwt_2d_state_push_row.
  // Sized for the finest level's row width; freed in finalize_line_encode.
  int32_t *push_scratch_i32 = nullptr;
  int32_t push_scratch_cap  = 0;  // capacity in int32_t elements
};

// Per-component line-decode state (definition; forward-declared in coding_units.hpp as opaque ptr).
struct j2k_tcomp_line_dec {
  int32_t NL_active;  // NL - reduce_NL
  int32_t next_row;   // abs row cursor (used only when NL_active==0)

  j2k_subband_row_buf ll0_buf;  // LL0 at the coarsest active resolution

  // Per active IDWT level arrays (length NL_active each, heap-allocated).
  std::unique_ptr<idwt_2d_state[]> states;
  std::unique_ptr<idwt_level_src_ctx[]> ctxs;
  std::unique_ptr<j2k_subband_row_buf[]> hl_bufs;
  std::unique_ptr<j2k_subband_row_buf[]> lh_bufs;
  std::unique_ptr<j2k_subband_row_buf[]> hh_bufs;

  // Grow-only scratch buffer holding one outer strip worth of finalized IDWT
  // rows for this component.  Filled by pull_strip_into_buf() via
  // pull_line_ref() + memcpy, consumed by the finalize + callback inner loop
  // in j2k_tile::decode_line_based_stream.  The memcpy is necessary because
  // idwt_2d_state's internal ring is only IDWT_STATE_RING_DEPTH (8) slots
  // deep — too shallow to keep a whole strip of rows pinned.
  //
  // 32-byte aligned so the AVX2/AVX-512 finalize inner loops can use
  // unaligned loads without penalty.  Persistent across frames under
  // single-tile reuse; freed in finalize_line_decode() on teardown.
  sprec_t *strip_buf      = nullptr;
  size_t strip_buf_floats = 0;  // current capacity, in sprec_t elements
};

// Thread-local pointer to the active cblk_data_pool for HTJ2K encode.
// Set on each thread (main or worker) before calling htj2k_encode(),
// cleared after. When null, set_compressed_data falls back to malloc().
static thread_local cblk_data_pool *g_cblk_pool = nullptr;

cblk_data_pool *swap_thread_cblk_pool(cblk_data_pool *pool) {
  cblk_data_pool *old = g_cblk_pool;
  g_cblk_pool         = pool;
  return old;
}

// Per-thread pool slot for encoder pool assignment.
// gen tracks the tile-encode generation; when it differs from EncodePoolCtx::gen,
// the thread claims a new slot (one atomic fetch_add per thread per tile encode).
#ifdef OPENHTJ2K_THREAD
namespace {
struct TlPoolSlot {
  int slot     = -1;
  uint64_t gen = 0;  // 0 = no slot claimed yet; generations start at 1
};
// Source of tile-encode generations.  A generation has to be unique across
// the whole process, not just within one EncodePoolCtx: the pool workers are
// shared by every encoder (and by every tile of one encoder), so a slot a
// worker cached is only valid for the exact tile encode that handed it out.
std::atomic<uint64_t> g_enc_gen{0};
}  // namespace
static thread_local TlPoolSlot g_tl_pool_slot;

// This thread's bump allocator for the current tile encode of `epc`, claiming
// a slot on first use.  A thread that runs tasks for several concurrent
// encodes can claim more slots than an encode has; it then gets nullptr and
// the codeblock falls back to malloc() instead of sharing another thread's
// allocator (cblk_data_pool is not thread-safe).
static inline cblk_data_pool *claim_cblk_pool(j2k_tile::EncodePoolCtx *epc) {
  TlPoolSlot &ts = g_tl_pool_slot;
  if (ts.gen != epc->gen) {
    ts.slot = epc->slot_cnt.fetch_add(1, std::memory_order_relaxed);
    ts.gen  = epc->gen;
  }
  return (ts.slot < static_cast<int>(epc->pools.size())) ? epc->pools[static_cast<size_t>(ts.slot)].get()
                                                         : nullptr;
}
#endif

// Per-component scratch buffers for the streaming (overlap) encode path.
// Each slot holds one strip's worth of sample data (gbuf); block_states was
// eliminated by the bit-31 sentinel (PR #398), so only gbuf remains.
//
// Thread_local grow-only: pages stay mapped across encodes on the same thread.
// Per-(component, level) slots, each sized for the LARGEST cblk-row strip at
// that level.  sample_buf is re-stamped per strip by stamp_strip_pointers().
//
// N = 1 + pool_size (capped at 8) ring slots per level so the FDWT main
// thread can stamp strip K+N while workers are still cleanup-encoding
// strip K..K+N-1.  Slot reuse synchronizes via a per-slot atomic counter.
namespace {
struct StreamingPerCompScratch {
  struct LevelSlot {
    int32_t *gbuf   = nullptr;
    size_t gbuf_cap = 0;  // in int32_t elements; sized for the largest strip
  };

  // LevelRing: per-(component, level) collection of N slots plus the matching
  // atomic remaining-counters.  remaining is held in unique_ptr (atomic is
  // non-movable; storing it as a separate heap allocation lets LevelRing
  // itself remain movable so vector<LevelRing> can grow transactionally).
  struct LevelRing {
    std::vector<LevelSlot> slots;                   // size N (>= 1)
    std::unique_ptr<std::atomic<int>[]> remaining;  // size N, zero-initialized
    int32_t N = 0;
  };

  // comp_levels[c][lv] = per-strip ring for level lv of component c.
  std::vector<std::vector<LevelRing>> comp_levels;

  ~StreamingPerCompScratch() {
    for (auto &lvs : comp_levels) {
      for (auto &ring : lvs) {
        for (auto &s : ring.slots) {
          std::free(s.gbuf);
        }
      }
    }
  }

  // Allocate-then-swap per slot: prior buffer is kept and std::bad_alloc is
  // thrown if malloc fails.  Cap is updated only on success.  N may grow
  // across calls (e.g. user changes -num_threads between encodes); existing
  // slots keep their backing storage, newly added slots start with null.
  void reserve(size_t comp_idx, size_t level_idx, size_t N, size_t need_g) {
    if (comp_levels.size() <= comp_idx) comp_levels.resize(comp_idx + 1);
    auto &lvs = comp_levels[comp_idx];
    if (lvs.size() <= level_idx) lvs.resize(level_idx + 1);
    LevelRing &ring = lvs[level_idx];
    if (static_cast<size_t>(ring.N) < N) {
      ring.slots.resize(N);
      std::unique_ptr<std::atomic<int>[]> new_remaining(new std::atomic<int>[N]);
      for (size_t i = 0; i < N; ++i) new_remaining[i].store(0, std::memory_order_relaxed);
      ring.remaining = std::move(new_remaining);
      ring.N         = static_cast<int32_t>(N);
    }
    for (size_t i = 0; i < N; ++i) {
      LevelSlot &s = ring.slots[i];
      if (need_g > s.gbuf_cap) {
        auto *p = static_cast<int32_t *>(std::malloc(need_g * sizeof(int32_t)));
        if (p == nullptr) throw std::bad_alloc{};
        std::free(s.gbuf);
        s.gbuf     = p;
        s.gbuf_cap = need_g;
      }
    }
  }

  LevelRing &ring(size_t comp_idx, size_t level_idx) { return comp_levels[comp_idx][level_idx]; }
};
}  // namespace
static StreamingPerCompScratch &get_thread_streaming_scratch() {
  static thread_local StreamingPerCompScratch s;
  return s;
}

// Per-thread grow-only row scratch for j2k_tile::encode_line_based_stream's
// src_fn input (int_rows, full image-width) and the float RCT output buffer
// (float_rows, tile-width). Previously aligned_mem_alloc'd per encode at the
// top of the function and free'd at the bottom; for ED4K 4K that's three
// pairs of ~16-65 KB allocations per encode, each backed by a fresh mmap that
// the kernel zero-fills on first write inside src_fn / the DC-offset loop.
// Hoisting them mirrors the StreamingPerCompScratch fix in PR #385 — same
// allocate-then-swap + transactional grow + per-component vector-of-slots.
namespace {
struct EncoderRowScratch {
  struct Slot {
    int32_t *int_row   = nullptr;  // full image width, aligned 32
    int32_t int_cap    = 0;        // in int32_t elements
    sprec_t *float_row = nullptr;  // tile width, aligned 32
    int32_t float_cap  = 0;        // in sprec_t (4-byte) elements
  };
  std::vector<Slot> slots;
  ~EncoderRowScratch() {
    for (auto &s : slots) {
      aligned_mem_free(s.int_row);
      aligned_mem_free(s.float_row);
    }
  }
  void reserve(size_t comp_idx, int32_t need_int, int32_t need_float) {
    if (slots.size() <= comp_idx) slots.resize(comp_idx + 1);
    Slot &s = slots[comp_idx];
    if (need_int > s.int_cap) {
      auto *p =
          static_cast<int32_t *>(aligned_mem_alloc(sizeof(int32_t) * static_cast<size_t>(need_int), 32));
      if (p == nullptr) throw std::bad_alloc{};
      aligned_mem_free(s.int_row);
      s.int_row = p;
      s.int_cap = need_int;
    }
    if (need_float > s.float_cap) {
      auto *p =
          static_cast<sprec_t *>(aligned_mem_alloc(sizeof(sprec_t) * static_cast<size_t>(need_float), 32));
      if (p == nullptr) throw std::bad_alloc{};
      aligned_mem_free(s.float_row);
      s.float_row = p;
      s.float_cap = need_float;
    }
  }
};
}  // namespace
static EncoderRowScratch &get_thread_enc_row_scratch() {
  static thread_local EncoderRowScratch s;
  return s;
}

#if defined(OPENHTJ2K_TRY_AVX2) && defined(__AVX512F__)
OPENHTJ2K_MAYBE_UNUSED static cvt_color_func cvt_rgb_to_ycbcr[2] = {cvt_rgb_to_ycbcr_irrev_avx512,
                                                                    cvt_rgb_to_ycbcr_rev_avx512};
static cvt_color_float_func cvt_ycbcr_to_rgb_float[2]            = {cvt_ycbcr_to_rgb_irrev_float_avx512,
                                                                    cvt_ycbcr_to_rgb_rev_float_avx512};
static cvt_color_i32_to_f_func cvt_rgb_to_ycbcr_float[2]         = {cvt_rgb_to_ycbcr_irrev_float_avx512,
                                                                    cvt_rgb_to_ycbcr_rev_float_avx512};
static fused_mct_finalize_func fused_mct_finalize[2]             = {fused_ycbcr_irrev_to_rgb_i32_avx512,
                                                                    fused_ycbcr_rev_to_rgb_i32_avx512};
#elif defined(OPENHTJ2K_TRY_AVX2) && defined(__AVX2__)
OPENHTJ2K_MAYBE_UNUSED static cvt_color_func cvt_rgb_to_ycbcr[2] = {cvt_rgb_to_ycbcr_irrev_avx2,
                                                                    cvt_rgb_to_ycbcr_rev_avx2};
static cvt_color_float_func cvt_ycbcr_to_rgb_float[2]            = {cvt_ycbcr_to_rgb_irrev_float_avx2,
                                                                    cvt_ycbcr_to_rgb_rev_float_avx2};
static cvt_color_i32_to_f_func cvt_rgb_to_ycbcr_float[2]         = {cvt_rgb_to_ycbcr_irrev_float_avx2,
                                                                    cvt_rgb_to_ycbcr_rev_float_avx2};
// Fused inverse MCT + float→int32 finalize dispatch table.
// Index 0: irrev (ICT, lossy 9/7); Index 1: rev (RCT, lossless 5/3).
static fused_mct_finalize_func fused_mct_finalize[2] = {fused_ycbcr_irrev_to_rgb_i32_avx2,
                                                        fused_ycbcr_rev_to_rgb_i32_avx2};
#elif defined(OPENHTJ2K_ENABLE_WASM_SIMD)
OPENHTJ2K_MAYBE_UNUSED static cvt_color_func cvt_rgb_to_ycbcr[2] = {cvt_rgb_to_ycbcr_irrev_wasm,
                                                                    cvt_rgb_to_ycbcr_rev_wasm};
static cvt_color_float_func cvt_ycbcr_to_rgb_float[2]            = {cvt_ycbcr_to_rgb_irrev_float_wasm,
                                                                    cvt_ycbcr_to_rgb_rev_float_wasm};
static cvt_color_i32_to_f_func cvt_rgb_to_ycbcr_float[2]         = {cvt_rgb_to_ycbcr_irrev_float_wasm,
                                                                    cvt_rgb_to_ycbcr_rev_float_wasm};
static fused_mct_finalize_func fused_mct_finalize[2]             = {fused_ycbcr_irrev_to_rgb_i32_wasm,
                                                                    fused_ycbcr_rev_to_rgb_i32_wasm};
#elif defined(OPENHTJ2K_ENABLE_ARM_NEON)
OPENHTJ2K_MAYBE_UNUSED static cvt_color_func cvt_rgb_to_ycbcr[2] = {cvt_rgb_to_ycbcr_irrev_neon,
                                                                    cvt_rgb_to_ycbcr_rev_neon};
static cvt_color_float_func cvt_ycbcr_to_rgb_float[2]            = {cvt_ycbcr_to_rgb_irrev_float_neon,
                                                                    cvt_ycbcr_to_rgb_rev_float_neon};
static cvt_color_i32_to_f_func cvt_rgb_to_ycbcr_float[2]         = {cvt_rgb_to_ycbcr_irrev_float_neon,
                                                                    cvt_rgb_to_ycbcr_rev_float_neon};
static fused_mct_finalize_func fused_mct_finalize[2]             = {fused_ycbcr_irrev_to_rgb_i32_neon,
                                                                    fused_ycbcr_rev_to_rgb_i32_neon};
#elif defined(OPENHTJ2K_ENABLE_SSE2)
OPENHTJ2K_MAYBE_UNUSED static cvt_color_func cvt_rgb_to_ycbcr[2] = {cvt_rgb_to_ycbcr_irrev,
                                                                    cvt_rgb_to_ycbcr_rev};
static cvt_color_float_func cvt_ycbcr_to_rgb_float[2]            = {cvt_ycbcr_to_rgb_irrev_float,
                                                                    cvt_ycbcr_to_rgb_rev_float};
static cvt_color_i32_to_f_func cvt_rgb_to_ycbcr_float[2]         = {cvt_rgb_to_ycbcr_irrev_float,
                                                                    cvt_rgb_to_ycbcr_rev_float};
static fused_mct_finalize_func fused_mct_finalize[2]             = {fused_ycbcr_irrev_to_rgb_i32_sse2,
                                                                    fused_ycbcr_rev_to_rgb_i32};
#else
OPENHTJ2K_MAYBE_UNUSED static cvt_color_func cvt_rgb_to_ycbcr[2] = {cvt_rgb_to_ycbcr_irrev,
                                                                    cvt_rgb_to_ycbcr_rev};
static cvt_color_float_func cvt_ycbcr_to_rgb_float[2]            = {cvt_ycbcr_to_rgb_irrev_float,
                                                                    cvt_ycbcr_to_rgb_rev_float};
static cvt_color_i32_to_f_func cvt_rgb_to_ycbcr_float[2]         = {cvt_rgb_to_ycbcr_irrev_float,
                                                                    cvt_rgb_to_ycbcr_rev_float};
static fused_mct_finalize_func fused_mct_finalize[2]             = {fused_ycbcr_irrev_to_rgb_i32,
                                                                    fused_ycbcr_rev_to_rgb_i32};
#endif

#ifdef OPENHTJ2K_THREAD
}  // namespace open_htj2k (headers are included at global scope)
  #include "ThreadPool.hpp"
namespace open_htj2k {
std::atomic<ThreadPool *> ThreadPool::singleton_{nullptr};
std::mutex ThreadPool::singleton_mutex;
size_t ThreadPool::users_ = 0;

// Local "wait for N outstanding worker tasks" helper used by
// j2k_tile::decode_line_based_stream to barrier the per-component
// strip-pull tasks.  Mirrors subband_row_buf.cpp's spin_wait but is
// private to this translation unit.  The calling thread drains work
// from the shared pool queue via try_run_one() while blocked, so it
// contributes to draining its own tasks' nested HT subtasks.
namespace {
inline void dec_strip_barrier_wait(std::atomic<int> &cnt) {
  auto *p = ThreadPool::get();
  while (cnt.load(std::memory_order_acquire) > 0) {
    if (p && p->try_run_one()) continue;
    std::this_thread::yield();
  }
}
}  // namespace
#endif
// #include <hwy/highway.h>

// Rate control (EXPERIMENTAL).  A code-block is measured as soon as its samples are ready
// (rc_measure, on the pool) and coded by a later rc_flush(), which first folds the
// measurements of the code-blocks it codes into the threshold estimate, in the order the
// code-blocks were measured.  The encoding thread calls it at fixed points (a new strip of
// a level, the end of a precinct or of the strips), so the output does not depend on the
// number of threads.  slot and done are counters the coding decrements (and done is
// incremented when the coding is queued); either may be nullptr.
// Queues the measuring of the code-blocks added since `from` (rc_add), in one batch.
static void rc_measure(j2k_tile::EncodePoolCtx *epc, size_t from) {
  const double lam = epc->rc->lambda();
#ifdef OPENHTJ2K_THREAD
  ThreadPool *pool = ThreadPool::get();
  if (pool && pool->num_threads() > 1) {
    static thread_local std::vector<j2k_codeblock *> batch;
    batch.clear();
    for (size_t i = from; i < epc->rc_pending.size(); ++i) batch.push_back(epc->rc_pending[i].block);
    for (size_t i = 0; i < batch.size(); i += 1024) {
      const std::vector<j2k_codeblock *> part(
          batch.begin() + static_cast<std::ptrdiff_t>(i),
          batch.begin() + static_cast<std::ptrdiff_t>(std::min(batch.size(), i + 1024)));
      pool->push_batch(part, [lam](j2k_codeblock *block) {
        return [block, lam]() {
          ht_rd_stats(block, lam);
          block->rd->measured.store(true, std::memory_order_release);
        };
      });
    }
    return;
  }
#endif
  for (size_t i = from; i < epc->rc_pending.size(); ++i) {
    ht_rd_stats(epc->rc_pending[i].block, lam);
    epc->rc_pending[i].block->rd->measured.store(true, std::memory_order_relaxed);
  }
}

// Adds a code-block to measure (by the next rc_measure) and code (by a later rc_flush).
static void rc_add(j2k_tile::EncodePoolCtx *epc, j2k_codeblock *block, uint8_t ROIshift, const void *strip,
                   int32_t br, std::atomic<int> *slot, std::atomic<int> *done) {
  block->rd->slot_cnt = slot;
  block->rd->done_cnt = done;
  block->rd->measured.store(false, std::memory_order_relaxed);
  epc->rc_pending.push_back({block, strip, br, ROIshift});
}

// The pending code-blocks up to and including the last one a level measured in strips up to
// br (0: none).
static size_t rc_strip_prefix(const j2k_tile::EncodePoolCtx *epc, const void *strip, int32_t br) {
  for (size_t i = epc->rc_pending.size(); i > 0; --i) {
    const auto &e = epc->rc_pending[i - 1];
    if (e.strip == strip && e.br <= br) return i;
  }
  return 0;
}

// Codes the first `upto` pending code-blocks (all by default).
static void rc_flush(j2k_tile::EncodePoolCtx *epc, size_t upto) {
  upto = std::min(upto, epc->rc_pending.size());
  if (upto == 0) return;
#ifdef OPENHTJ2K_THREAD
  // Measuring tasks finish in any order: wait for each code-block's own.
  ThreadPool *pool = ThreadPool::get();
  for (size_t i = 0; i < upto; ++i) {
    while (!epc->rc_pending[i].block->rd->measured.load(std::memory_order_acquire)) {
      if (pool == nullptr || !pool->try_run_one()) std::this_thread::yield();
    }
  }
#endif
  for (size_t i = 0; i < upto; ++i) epc->rc->fold(epc->rc_pending[i].block);
  epc->rc->solve();
  const double lam    = epc->rc->lambda();
  const double lam_ht = epc->rc->ht_lambda();  // finer while few samples are measured
  for (size_t i = 0; i < upto; ++i) {
    j2k_codeblock *block = epc->rc_pending[i].block;
    block->rd->lambda    = (block->Cmodes & HT) ? lam_ht : lam;
  }
#ifdef OPENHTJ2K_THREAD
  if (pool && pool->num_threads() > 1) {
    for (size_t i = 0; i < upto; ++i) {
      std::atomic<int> *done = epc->rc_pending[i].block->rd->done_cnt;
      if (done) done->fetch_add(1, std::memory_order_relaxed);
    }
    for (size_t i = 0; i < upto; i += 1024) {
      const std::vector<j2k_tile::EncodePoolCtx::RcPending> part(
          epc->rc_pending.begin() + static_cast<std::ptrdiff_t>(i),
          epc->rc_pending.begin() + static_cast<std::ptrdiff_t>(std::min(upto, i + 1024)));
      pool->push_batch(part, [epc](const j2k_tile::EncodePoolCtx::RcPending &e) {
        j2k_codeblock *block   = e.block;
        const uint8_t ROIshift = e.ROIshift;
        return [epc, block, ROIshift]() {
          g_cblk_pool = claim_cblk_pool(epc);
          (block->Cmodes & HT) ? ht_rd_code(block, ROIshift) : p1_rd_code(block, ROIshift);
          g_cblk_pool = nullptr;
          if (block->rd->slot_cnt) block->rd->slot_cnt->fetch_sub(1, std::memory_order_release);
          if (block->rd->done_cnt) block->rd->done_cnt->fetch_sub(1, std::memory_order_release);
        };
      });
    }
  } else
#endif
  {
    for (size_t i = 0; i < upto; ++i) {
      j2k_codeblock *block = epc->rc_pending[i].block;
      g_cblk_pool          = epc->pools[0].get();
      (block->Cmodes & HT) ? ht_rd_code(block, epc->rc_pending[i].ROIshift)
                           : p1_rd_code(block, epc->rc_pending[i].ROIshift);
      g_cblk_pool = nullptr;
      if (block->rd->slot_cnt) block->rd->slot_cnt->fetch_sub(1, std::memory_order_release);
    }
  }
  epc->rc_pending.erase(epc->rc_pending.begin(),
                        epc->rc_pending.begin() + static_cast<std::ptrdiff_t>(upto));
}

// Rate control: measures, then codes, the code-blocks of one precinct, and waits for them.
static void rc_code_precinct(j2k_tile::EncodePoolCtx *epc, j2k_precinct *cp, uint8_t num_bands,
                             uint8_t ROIshift) {
  std::atomic<int> done{0};
  const size_t from = epc->rc_pending.size();
  for (uint8_t b = 0; b < num_bands; ++b) {
    j2k_precinct_subband *cpb = cp->access_pband(b);
    const uint32_t num_cblks  = cpb->num_codeblock_x * cpb->num_codeblock_y;
    for (uint32_t i = 0; i < num_cblks; ++i)
      rc_add(epc, cpb->access_codeblock(i), ROIshift, nullptr, 0, nullptr, &done);
  }
  rc_measure(epc, from);
  rc_flush(epc);
#ifdef OPENHTJ2K_THREAD
  ThreadPool *pool = ThreadPool::get();
  while (done.load(std::memory_order_acquire) > 0) {
    if (pool == nullptr || !pool->try_run_one()) std::this_thread::yield();
  }
#endif
}

// Full definition of enc_overlap_dispatch (declared earlier).
// Placed here so ThreadPool, g_cblk_pool, TlPoolSlot, and htj2k_encode are
// visible.  PR2 restores the pool->push fast path; each pushed lambda also
// decrements c->strip_remaining[slot_idx] when its cblk completes, so
// stamp_strip_pointers's wait barrier observes a true zero before reusing
// the slot.  slot_idx is computed once per dispatch from (br % strip_N) and
// shared across all cblks in this strip.
static void enc_overlap_dispatch(fdwt_level_sink_ctx *c, int32_t br) {
  j2k_resolution *cr     = c->enc_cr;
  const int32_t cb_h     = c->cb_h;
  const int32_t slot_idx = (c->strip_N <= 1) ? 0 : (br % c->strip_N);
  std::atomic<int> *slot_remaining =
      (c->strip_remaining != nullptr) ? &c->strip_remaining[slot_idx] : nullptr;
  const size_t rc_from = (c->enc_epc->rc != nullptr) ? c->enc_epc->rc_pending.size() : 0;
  for (uint32_t p = 0; p < cr->npw * cr->nph; ++p) {
    j2k_precinct *cp = cr->access_precinct(p);
    for (uint8_t b = 0; b < cr->num_bands; ++b) {
      j2k_precinct_subband *cpb = cp->access_pband(b);
      if (!cpb->num_codeblock_x || !cpb->num_codeblock_y) continue;
      // LH and HH share the HP-vert origin (lh_y0); HL uses hl_y0.
      const int32_t band_y0    = (b == 0) ? c->hl_y0 : c->lh_y0;
      const int32_t abs_cblk_y = (band_y0 + br * cb_h) / cb_h;
      const int32_t base_y     = static_cast<int32_t>(cpb->pos0.y) / cb_h;
      const int32_t cy_local   = abs_cblk_y - base_y;
      if (cy_local < 0 || cy_local >= static_cast<int32_t>(cpb->num_codeblock_y)) continue;
      for (uint32_t cx = 0; cx < cpb->num_codeblock_x; ++cx) {
        j2k_codeblock *block =
            cpb->access_codeblock(cx + static_cast<uint32_t>(cy_local) * cpb->num_codeblock_x);
        if (c->enc_epc->rc != nullptr) {
          rc_add(c->enc_epc, block, c->enc_ROIshift, c, br, slot_remaining, c->enc_epc->tile_remaining);
          continue;
        }
#ifdef OPENHTJ2K_THREAD
        if (c->enc_pool && c->enc_pool->num_threads() > 1) {
          using EPC = j2k_tile::EncodePoolCtx;
          c->enc_remaining->fetch_add(1, std::memory_order_relaxed);
          EPC *epc         = c->enc_epc;
          uint8_t ROIshift = c->enc_ROIshift;
          // Lambda holds 4 captures = 32 bytes (InlineTask's hard cap):
          // epc, block, ROIshift, slot_remaining.  The tile-wide remaining
          // counter is reached via epc->tile_remaining instead of being
          // captured directly — see EncodePoolCtx::tile_remaining.
          c->enc_pool->push([epc, block, ROIshift, slot_remaining]() {
            g_cblk_pool = claim_cblk_pool(epc);
            encode_codeblock(block, ROIshift);
            g_cblk_pool = nullptr;
            // Per-slot decrement: pairs with stamp_strip_pointers's
            // release-store of cblk_count.  When this hits 0 the slot is
            // available for the next stamp.
            if (slot_remaining) slot_remaining->fetch_sub(1, std::memory_order_release);
            epc->tile_remaining->fetch_sub(1, std::memory_order_release);
          });
        } else {
          g_cblk_pool = c->enc_epc->pools[0].get();
          encode_codeblock(block, c->enc_ROIshift);
          g_cblk_pool = nullptr;
          if (slot_remaining) slot_remaining->fetch_sub(1, std::memory_order_release);
        }
#else
        g_cblk_pool = c->enc_epc->pools[0].get();
        encode_codeblock(block, c->enc_ROIshift);
        g_cblk_pool = nullptr;
        if (slot_remaining) slot_remaining->fetch_sub(1, std::memory_order_release);
#endif
      }
    }
  }
  if (c->enc_epc->rc != nullptr) rc_measure(c->enc_epc, rc_from);
}

// ceil_div_pow2(a, n), ceil(a / 2^n) for any n, is in utils.hpp.

// Whether the position-driven progressions (RPCL, PCRL, CPRL, PRCL) visit a precinct of a
// resolution at reference-grid coordinate p (B.12.1.3 to B.12.1.5): p is a multiple of
// sub * 2^(log2PP + depth), with sub the component's sub-sampling factor, log2PP the
// resolution's precinct size and depth its number of decomposition levels below the
// image, or p is the tile's first coordinate p0 and the resolution's first coordinate r0
// is not on a precinct boundary.  log2PP + depth reaches 47 with 32 DWT levels, and with
// maximal precincts (log2PP = 15) the multiple passes 32 bits from 16 levels on, so it is
// formed in 64 bits.
static inline bool is_precinct_start(uint32_t p, uint32_t p0, uint32_t sub, uint32_t log2PP, uint32_t depth,
                                     uint32_t r0) {
  if (p % (uint64_t{sub} << (log2PP + depth)) == 0) return true;
  return p == p0 && (r0 & ((1U << log2PP) - 1U)) != 0;
}

// Appends the coordinates those progressions examine along one axis of the tile [p0, p1):
// p0, then each multiple of 2^log2step after it, with log2step the smallest precinct size.
// The multiples are counted from p0, not from 0: a tile far from the origin of the
// reference grid (an image origin near 2^31 with 1 x 1 precincts) took 2^31 steps per tile.
static void precinct_positions(std::vector<uint32_t> &out, uint32_t p0, uint32_t p1, uint32_t log2step) {
  out.push_back(p0);
  const uint64_t step = uint64_t{1} << log2step;
  for (uint64_t p = (p0 / step + 1) * step; p < p1; p += step) out.push_back(static_cast<uint32_t>(p));
}

// How many coordinates precinct_positions() appends.
static uint64_t precinct_position_count(uint32_t p0, uint32_t p1, uint32_t log2step) {
  const uint64_t step  = uint64_t{1} << log2step;
  const uint64_t first = (p0 / step + 1) * step;
  return 1 + ((first < p1) ? (p1 - 1 - first) / step + 1 : 0);
}

// ceil((p - o * 2^(nb - 1)) / 2^nb), a coordinate of a subband at level nb >= 1 with
// orientation offset o (B-15).  As above, nb reaches 32.
static inline uint32_t subband_coord(uint32_t p, uint8_t nb, uint8_t o) {
  if (nb >= 32) {
    return static_cast<uint32_t>((uint64_t{p} + 0xFFFFFFFFu - (uint64_t{o} << 31)) >> 32);
  }
  const uint32_t nb_1 = (nb > 0) ? nb - 1U : 0U;
  return ceil_int(p - (1U << nb_1) * o, 1U << nb);
}

float bibo_step_gains[32][5] = {{1.00000000F, 4.17226868F, 1.44209458F, 2.10966980F, 1.69807026F},
                                {1.38034954F, 4.58473765F, 1.83866981F, 2.13405021F, 1.63956779F},
                                {1.33279329F, 4.58985327F, 1.75793599F, 2.07403081F, 1.60751898F},
                                {1.30674103F, 4.48819441F, 1.74087517F, 2.00811395F, 1.60270904F},
                                {1.30283106F, 4.44564235F, 1.72542071F, 2.00171155F, 1.59940161F},
                                {1.30014247F, 4.43925026F, 1.72264700F, 1.99727052F, 1.59832420F},
                                {1.29926666F, 4.43776733F, 1.72157554F, 1.99642626F, 1.59828968F},
                                {1.29923860F, 4.43704105F, 1.72132351F, 1.99619334F, 1.59826880F},
                                {1.29922163F, 4.43682858F, 1.72125886F, 1.99616484F, 1.59826245F},
                                {1.29921646F, 4.43680359F, 1.72124892F, 1.99615185F, 1.59826037F},
                                {1.29921477F, 4.43679132F, 1.72124493F, 1.99614775F, 1.59825980F},
                                {1.29921431F, 4.43678921F, 1.72124414F, 1.99614684F, 1.59825953F},
                                {1.29921409F, 4.43678858F, 1.72124384F, 1.99614656F, 1.59825948F},
                                {1.29921405F, 4.43678831F, 1.72124381F, 1.99614653F, 1.59825947F},
                                {1.29921404F, 4.43678829F, 1.72124381F, 1.99614652F, 1.59825947F},
                                {1.29921404F, 4.43678829F, 1.72124381F, 1.99614652F, 1.59825947F},
                                {1.29921404F, 4.43678829F, 1.72124381F, 1.99614652F, 1.59825947F},
                                {1.29921404F, 4.43678829F, 1.72124381F, 1.99614652F, 1.59825947F},
                                {1.29921404F, 4.43678829F, 1.72124381F, 1.99614652F, 1.59825947F},
                                {1.29921404F, 4.43678829F, 1.72124381F, 1.99614652F, 1.59825947F},
                                {1.29921404F, 4.43678829F, 1.72124381F, 1.99614652F, 1.59825947F},
                                {1.29921404F, 4.43678829F, 1.72124381F, 1.99614652F, 1.59825947F},
                                {1.29921404F, 4.43678829F, 1.72124381F, 1.99614652F, 1.59825947F},
                                {1.29921404F, 4.43678829F, 1.72124381F, 1.99614652F, 1.59825947F},
                                {1.29921404F, 4.43678829F, 1.72124381F, 1.99614652F, 1.59825947F},
                                {1.29921404F, 4.43678829F, 1.72124381F, 1.99614652F, 1.59825947F},
                                {1.29921404F, 4.43678829F, 1.72124381F, 1.99614652F, 1.59825947F},
                                {1.29921404F, 4.43678829F, 1.72124381F, 1.99614652F, 1.59825947F},
                                {1.29921404F, 4.43678829F, 1.72124381F, 1.99614652F, 1.59825947F},
                                {1.29921404F, 4.43678829F, 1.72124381F, 1.99614652F, 1.59825947F},
                                {1.29921404F, 4.43678829F, 1.72124381F, 1.99614652F, 1.59825947F},
                                {1.29921404F, 4.43678829F, 1.72124381F, 1.99614652F, 1.59825947F}};

static void find_child_ranges(float *child_ranges, uint8_t &normalizing_upshift, float &normalization,
                              uint8_t lev, uint32_t u0, uint32_t u1, uint32_t v0, uint32_t v1,
                              dwt_type dir = DWT_BIDIR, float K = 1.230174104914001F) {
  if (u0 == u1 || v0 == v1) {
    return;
  }
  const float low_gain  = 1.0f / K;
  const float high_gain = K / 2.0f;
  // lev reaches 32 with the maximum of 32 DWT levels, one past the last row of
  // bibo_step_gains.  The gains only feed bibo_max, which nothing uses (see the disabled
  // normalization below), so any row of the table will do.
  lev = std::min(lev, static_cast<uint8_t>(31));

  // initialization
  const bool unit_width  = (u0 == u1 - 1);
  const bool unit_height = (v0 == v1 - 1);
  float bibo_max         = normalization;
  normalizing_upshift    = 0;
  for (uint8_t b = 0; b < 4; ++b) {
    child_ranges[b] = normalization;
  }

  // DFS direction selects which axes are transformed
  const bool do_vert = (dir == DWT_BIDIR || dir == DWT_VERT) && !unit_height;
  const bool do_horz = (dir == DWT_BIDIR || dir == DWT_HORZ) && !unit_width;

  // vertical analysis gain, if any
  if (do_vert) {
    child_ranges[BAND_LL] /= low_gain;
    child_ranges[BAND_HL] /= low_gain;
    child_ranges[BAND_LH] /= high_gain;
    child_ranges[BAND_HH] /= high_gain;
    float bibo_prev, bibo_in, bibo_out;
    bibo_prev = bibo_step_gains[lev][0] * normalization;
    bibo_in   = bibo_prev * bibo_step_gains[lev][0];
    for (uint8_t n = 0; n < 4; ++n) {
      bibo_out = bibo_prev * bibo_step_gains[lev][n + 1];
      bibo_max = std::max(bibo_max, bibo_out);
      bibo_max = std::max(bibo_max, bibo_in);
      bibo_in  = bibo_out;
    }
  }
  // horizontal analysis gain, if any
  if (do_horz) {
    child_ranges[BAND_LL] /= low_gain;
    child_ranges[BAND_HL] /= high_gain;
    child_ranges[BAND_LH] /= low_gain;
    child_ranges[BAND_HH] /= high_gain;
    float bibo_prev, bibo_in, bibo_out;
    bibo_prev = std::max(bibo_step_gains[lev][4], bibo_step_gains[lev][3]);
    bibo_prev *= normalization;
    bibo_in = bibo_prev * bibo_step_gains[lev][0];
    for (uint8_t n = 0; n < 4; ++n) {
      bibo_out = bibo_prev * bibo_step_gains[lev][n + 1];
      bibo_max = std::max(bibo_max, bibo_out);
      bibo_max = std::max(bibo_max, bibo_in);
      bibo_in  = bibo_out;
    }
  }

  // float overflow_limit = 1.0f * (1 << (16 - FRACBITS));
  // while (bibo_max > 0.95f * overflow_limit) {
  //   normalizing_upshift++;
  //   for (uint8_t b = 0; b < 4; ++b) {
  //     child_ranges[b] *= 0.5f;
  //   }
  //   bibo_max *= 0.5f;
  // }
  normalization = child_ranges[BAND_LL];
}

/********************************************************************************
 * j2k_codeblock
 *******************************************************************************/

j2k_codeblock::j2k_codeblock(const uint32_t &idx, uint8_t orientation, uint8_t M_b, uint8_t R_b,
                             uint8_t transformation, float stepsize, uint32_t band_stride, sprec_t *ibuf,
                             uint32_t offset, const uint16_t &numlayers, const uint8_t &codeblock_style,
                             const element_siz &p0, const element_siz &p1, const element_siz &s)
    : j2k_region(p0, p1),
      // public
      size(s),
      // private
      compressed_data(nullptr),
      current_address(nullptr),
      band(orientation),
      M_b(M_b),
      index(idx),
      //  public
      band_buf(ibuf ? ibuf + offset : nullptr),
      band_stride(band_stride),
      R_b(R_b),
      transformation(transformation),
      stepsize(stepsize),
      num_layers(numlayers),
      length(0),
      Cmodes(codeblock_style),
      num_passes(0),
      num_ZBP(0),
      fast_skip_passes(0),
      Lblock(0),
      already_included(false),
      refsegment(false) {
  const uint32_t QWx2   = round_up(size.x, 8U);
  blksampl_stride       = QWx2;
  blkstate_stride       = QWx2 + 2;
  block_contexts        = nullptr;
  block_contexts_stride = static_cast<size_t>(QWx2) + 2;  // 1-column left/right border
  std::memset(this->pass_length_store, 0, sizeof(this->pass_length_store));
  this->pass_length_count = 0;
  // layer_start and layer_passes are set by j2k_precinct_subband after construction
}

uint8_t j2k_codeblock::get_Mb() const { return this->M_b; }

uint8_t *j2k_codeblock::get_compressed_data() { return this->compressed_data; }

void j2k_codeblock::layer_bytes(uint16_t l, uint32_t &start, uint32_t &len) const {
  if (num_layers == 1) {
    start = 0;
    len   = length;
    return;
  }
  // A layer without passes of the code-block has no bytes of it.  Otherwise its passes start
  // after those of the layers before, which generate_packet_header() has counted into
  // layer_start[]: summing layer_passes[] here for every layer of every code-block took
  // layers x layers steps per code-block.
  if (layer_passes[l] == 0) {
    start = 0;
    len   = 0;
    return;
  }
  const uint32_t z0 = layer_start[l];
  const uint32_t z1 = z0 + layer_passes[l];
  uint32_t s        = 0;
  for (uint32_t z = 0; z < z0; ++z) s += pass_length[z];
  uint32_t e = s;
  for (uint32_t z = z0; z < z1; ++z) e += pass_length[z];
  start = s;
  len   = e - s;
}

void j2k_codeblock::append_refinement_segment(const uint8_t *buf, const uint32_t Lref,
                                              const uint32_t reserved) {
  memcpy(this->compressed_data + this->length, buf, Lref);
  // set_compressed_data() bump-allocated length + reserved bytes, rounded up to 8,
  // and nothing has been allocated from this thread's pool since.
  if (this->compressed_is_pooled && g_cblk_pool != nullptr) {
    const size_t used   = (static_cast<size_t>(this->length) + reserved + 7u) & ~static_cast<size_t>(7);
    const size_t needed = (static_cast<size_t>(this->length) + Lref + 7u) & ~static_cast<size_t>(7);
    g_cblk_pool->trim(used - needed);
  }
}

void j2k_codeblock::set_compressed_data(uint8_t *const buf, const uint16_t bufsize, const uint16_t Lref) {
  if (this->compressed_data != nullptr) {
    if (!refsegment) {
      open_htj2k::detail::fail(
          "illegal attempt to allocate codeblock's compressed data but the data is not "
          "null.");
    } else {
      // if we are here, this function has been called to copy Dref[]
      memcpy(this->current_address + this->pass_length[0], buf, bufsize);
      return;
    }
  }
  const size_t n = static_cast<size_t>(bufsize) + static_cast<size_t>(Lref) * refsegment;
  if (g_cblk_pool != nullptr) {
    this->compressed_data      = g_cblk_pool->bump(n);
    this->compressed_is_pooled = true;
  } else {
    this->compressed_data = static_cast<uint8_t *>(malloc(n));
    if (this->compressed_data == nullptr) throw std::bad_alloc();
  }
  memcpy(this->compressed_data, buf, bufsize);
  this->current_address = this->compressed_data;
}

// Capacity of a code-block's own buffer of compressed data holding len bytes (layers that
// are not contiguous in the codestream): the bytes, the 16 bytes past them the SIMD block
// decoders may read, rounded up to a power of two so that appending layer after layer
// reallocates a logarithmic number of times.  At least 64 bytes.
static size_t owned_compressed_capacity(uint32_t len) {
  const size_t need = static_cast<size_t>(len) + 16;
  size_t cap        = 64;
  while (cap < need) cap <<= 1;
  return cap;
}

bool j2k_codeblock::create_compressed_buffer(buf_chain *tile_buf,
                                             OPENHTJ2K_MAYBE_UNUSED const uint16_t &layer) {
  // The passes the packet just parsed added (taken, so that a later packet whose header
  // does not reach this code-block finds none).
  const uint8_t new_passes = this->dec_layer_passes;
  this->dec_layer_passes   = 0;
  if (new_passes == 0) {
    return false;
  }

  // Compute total bytes contributed by this layer's passes.
  int32_t l0            = this->num_passes - new_passes;
  int32_t l1            = this->num_passes;
  uint32_t layer_length = 0;
  for (int32_t i = l0; i < l1; i++) {
    layer_length += this->pass_length[static_cast<size_t>(i)];
  }

  // The data of an earlier packet was cut short: these passes follow passes without data
  // and cannot be decoded.  Step over their bytes (within the current tile-part node, as
  // below) so that the next packet is read where it starts.
  if (this->dec_passes_with_data != ALL_PASSES_HAVE_DATA) {
    const uint32_t step = std::min(layer_length, tile_buf->get_current_node_remaining_bytes());
    if (step != 0) (void)tile_buf->borrow_N_bytes(step);
    return false;
  }

  // Bound layer_length by the bytes remaining in the CURRENT tile-part node.
  // The packet-header-decoded pass_length[] is attacker-controllable on
  // malformed inputs, and borrow_N_bytes / copy_N_bytes return a contiguous
  // span from the current buf_chain node only (one node == one tile-part):
  //   - Single tile-part: the node spans the whole tile body, so an unbounded
  //     length reads past the codestream buffer (UB on Linux release where the
  //     borrow/copy asserts are compiled out, or a CRT abort on Windows MSVC).
  //   - Multiple tile-parts: the node is one tile-part's body, so an unbounded
  //     length reads the following SOT/SOD + next tile-part bytes (in-bounds of
  //     the codestream buffer but wrong).
  // Bounding by the current node's remainder — not the cross-node total —
  // covers both.  On a conformant stream that is not truncated, a code-block's
  // body lies wholly within one tile-part, so this never fires.
  //
  // The passes whose data is cut short are not decoded: an HT cleanup segment cannot be
  // decoded from part of its bytes, and a Part 1 segment does not say how many of its
  // passes the bytes there are hold.  The code-block keeps the passes of the earlier
  // packets (none, if this is its first), as if this packet had not included it.  The
  // pass count is lowered once the tile's packets are read (drop_passes_without_data()),
  // because the packet headers still to be read count this packet's passes.
  {
    const uint32_t avail = tile_buf->get_current_node_remaining_bytes();
    if (layer_length > avail) {
      // A codestream cut short is reported once by the decoder; a length that runs over
      // a tile-part boundary is malformed.
      if (!tile_buf->data_ends_in_current_node()) {
        open_htj2k::detail::warn(
            "codeblock layer length %u exceeds %u byte(s) left in tile-part — malformed input; the "
            "code-block's data in this packet is dropped.",
            (unsigned)layer_length, (unsigned)avail);
      }
      if (avail != 0) (void)tile_buf->borrow_N_bytes(avail);
      this->dec_passes_with_data = static_cast<uint8_t>(l0);
      return true;
    }
  }

  if (this->compressed_data == nullptr) {
    // First contributing layer for this codeblock.
    if (layer_length == 0) {
      // Passes exist but contribute zero bytes (valid in J2K spec).
      // Allocate a minimal placeholder so later layers can append.
      this->compressed_data = static_cast<uint8_t *>(malloc(owned_compressed_capacity(0)));
      if (this->compressed_data == nullptr) throw std::bad_alloc();
      this->current_address = this->compressed_data;
    } else {
      // Zero-copy: borrow a direct pointer into the codestream buffer.
      // The codestream buffer outlives all codeblocks, and all decoders
      // (HT fwd/rev/MEL, and MQ) treat compressed_data as read-only.
      // compressed_is_pooled = true suppresses free() in the destructor.
      this->compressed_data      = tile_buf->borrow_N_bytes(layer_length);
      this->current_address      = this->compressed_data + layer_length;
      this->length               = layer_length;
      this->compressed_is_pooled = true;
    }
    return false;
  }

  // Second or later layer: nothing to append if this layer is empty.
  if (layer_length == 0) {
    return false;
  }

  // If compressed_data is a borrowed (zero-copy) pointer we must convert it
  // to an owned buffer before appending, since the layers are not contiguous
  // in the codestream.
  // Owned buffers hold owned_compressed_capacity(length) bytes, so they grow with the data
  // rather than by a fixed amount per code-block.
  if (this->compressed_is_pooled) {
    uint8_t *owned = static_cast<uint8_t *>(malloc(owned_compressed_capacity(this->length + layer_length)));
    if (owned == nullptr) throw std::bad_alloc();
    memcpy(owned, this->compressed_data, this->length);
    this->compressed_data      = owned;
    this->current_address      = owned + this->length;
    this->compressed_is_pooled = false;
  } else {
    // Already an owned buffer — extend if needed.
    const size_t cap = owned_compressed_capacity(this->length + layer_length);
    if (cap > owned_compressed_capacity(this->length)) {
      uint8_t *newbuf = static_cast<uint8_t *>(realloc(this->compressed_data, cap));
      if (newbuf == nullptr) {
        // realloc failed: original buffer is still valid; abort to avoid leaking it.
        throw std::bad_alloc();
      }
      this->compressed_data = newbuf;
      this->current_address = this->compressed_data + this->length;
    }
  }

  // we assume that the size of the compressed data is less than or equal to that of buf_chain node.
  tile_buf->copy_N_bytes(this->current_address, layer_length);
  this->length += layer_length;
  return false;
}

void j2k_codeblock::drop_passes_without_data() {
  const uint8_t keep         = this->dec_passes_with_data;
  this->dec_passes_with_data = ALL_PASSES_HAVE_DATA;
  if (keep >= this->num_passes) return;
  for (uint8_t i = keep; i < this->pass_length_count; ++i) {
    this->pass_length[i] = 0;
  }
  this->num_passes = keep;
}

void j2k_codeblock::skip_compressed_buffer(buf_chain *tile_buf,
                                           OPENHTJ2K_MAYBE_UNUSED const uint16_t &layer) {
  const uint8_t new_passes = this->dec_layer_passes;
  this->dec_layer_passes   = 0;
  if (new_passes == 0) {
    return;
  }
  // Mirror create_compressed_buffer's layer_length computation so the byte
  // stream advances by exactly the same amount as the attach path.
  int32_t l0            = this->num_passes - new_passes;
  int32_t l1            = this->num_passes;
  uint32_t layer_length = 0;
  for (int32_t i = l0; i < l1; i++) {
    layer_length += this->pass_length[static_cast<size_t>(i)];
  }
  if (layer_length == 0) return;

  // Same current-node clamp as create_compressed_buffer (see the note there):
  // borrow_N_bytes advances within the current tile-part node only, so the skip
  // amount must mirror the attach amount or the read cursor desyncs.
  const uint32_t avail = tile_buf->get_current_node_remaining_bytes();
  if (layer_length > avail) layer_length = avail;
  if (layer_length == 0) return;

  // Advance tile_buf's read cursor without attaching the borrowed pointer
  // anywhere — borrow_N_bytes just moves `pos` forward by N within the
  // current node.
  (void)tile_buf->borrow_N_bytes(layer_length);
}

void j2k_codeblock::reset_for_next_frame() {
  // Release an owned compressed buffer before nulling the pointer.  Pooled
  // buffers are freed by their owning cblk_data_pool (decoder-side pools
  // are per-tile and are reset by the surrounding code; encoder-side pools
  // live in EncodePoolCtx and are not relevant here).
  if (compressed_data != nullptr && !compressed_is_pooled) {
    free(compressed_data);
  }
  compressed_data      = nullptr;
  current_address      = nullptr;
  compressed_is_pooled = false;
  length               = 0;
  num_passes           = 0;
  num_ZBP              = 0;
  fast_skip_passes     = 0;
  Lblock               = 0;
  already_included     = false;
  refsegment           = false;
  pass_length_count    = 0;
  if (pass_length == pass_length_store)
    std::memset(pass_length_store, 0, sizeof(pass_length_store));
  else
    std::memset(pass_length, 0, 128 * sizeof(uint32_t));
  // parse_packet_header ORs HT_PHLD onto Cmodes during parse, and clears HT for a
  // Part 1 code-block of a mixed tile-component (HT_MIXED, from SPcod/SPcoc);
  // restore the COD-declared base codeblock style.
  Cmodes &= static_cast<uint16_t>(~HT_PHLD);
  if (Cmodes & HT_MIXED) Cmodes |= HT;
  dec_layer_passes     = 0;
  dec_passes_with_data = ALL_PASSES_HAVE_DATA;
}

/********************************************************************************
 * j2k_precinct_subband
 *******************************************************************************/
j2k_precinct_subband::j2k_precinct_subband(const j2k_subband &sb, const element_siz &p0,
                                           const element_siz &p1, uint16_t num_layers,
                                           const element_siz &codeblock_size, uint8_t Cmodes, bool decoder)
    : j2k_region(p0, p1), orientation(sb.orientation), built(false), codeblocks(nullptr) {
  if (this->pos1.x > this->pos0.x) {
    this->num_codeblock_x =
        ceil_int(this->pos1.x - 0, codeblock_size.x) - (this->pos0.x - 0) / codeblock_size.x;
  } else {
    this->num_codeblock_x = 0;
  }
  if (this->pos1.y > this->pos0.y) {
    this->num_codeblock_y =
        ceil_int(this->pos1.y - 0, codeblock_size.y) - (this->pos0.y - 0) / codeblock_size.y;
  } else {
    this->num_codeblock_y = 0;
  }
  if (!decoder) {
    build_codeblocks(sb, num_layers, codeblock_size, Cmodes, true);
  }
}

// Nodes of a tag tree over nx x ny leaves (the tagtree constructor's count).
static uint64_t tagtree_num_nodes(uint32_t nx, uint32_t ny) {
  uint64_t n = 0;
  uint64_t w = nx, h = ny;
  while (true) {
    n += w * h;
    if (w * h <= 1) break;
    w = (w + 1) / 2;
    h = (h + 1) / 2;
  }
  return n;
}

uint64_t j2k_precinct_subband::codeblock_state_bytes(uint16_t num_layers, bool layer_state) const {
  const uint64_t n = static_cast<uint64_t>(num_codeblock_x) * num_codeblock_y;
  if (n == 0) return 0;
  // The code-blocks, the two tag trees and the layer arrays, each a heap block with
  // (about) 16 bytes of bookkeeping.
  return n * sizeof(j2k_codeblock)
         + 2 * tagtree_num_nodes(num_codeblock_x, num_codeblock_y) * sizeof(tagtree_node)
         + (layer_state ? n * 2 * num_layers : 0) + 4 * 16;
}

void j2k_precinct_subband::build_codeblocks(const j2k_subband &sb, uint16_t num_layers,
                                            const element_siz &codeblock_size, uint8_t Cmodes,
                                            bool layer_state) {
  if (built) return;
  const uint32_t num_codeblocks = this->num_codeblock_x * this->num_codeblock_y;
  if (num_codeblocks != 0) {
    inclusion_info = tagtree(this->num_codeblock_x, this->num_codeblock_y);
    ZBP_info       = tagtree(this->num_codeblock_x, this->num_codeblock_y);

    // Encoder: single flat buffer for all layer_start + layer_passes arrays.  The decoder
    // keeps no per-layer state (j2k_codeblock::dec_layer_passes).
    if (layer_state) {
      cb_layer_pool = MAKE_UNIQUE<uint8_t[]>(static_cast<size_t>(num_codeblocks) * 2 * num_layers);
      memset(cb_layer_pool.get(), 0, static_cast<size_t>(num_codeblocks) * 2 * num_layers);
    }

    // Single allocation for all codeblock objects (placement new).  The guard
    // unwinds partial construction if any j2k_codeblock(...) throws.
    auto *raw = static_cast<j2k_codeblock *>(operator new[](sizeof(j2k_codeblock) * num_codeblocks));
    placement_new_array_guard<j2k_codeblock> guard(raw);
    uint8_t *layer_pool_ptr = cb_layer_pool.get();
    const element_siz bp0   = sb.pos0;
    for (uint32_t cb = 0; cb < num_codeblocks; cb++) {
      const uint32_t x = cb % this->num_codeblock_x;
      const uint32_t y = cb / this->num_codeblock_x;

      const element_siz cblkpos0(std::max(pos0.x, codeblock_size.x * (x + pos0.x / codeblock_size.x)),
                                 std::max(pos0.y, codeblock_size.y * (y + pos0.y / codeblock_size.y)));
      const element_siz cblkpos1(std::min(pos1.x, codeblock_size.x * (x + 1 + pos0.x / codeblock_size.x)),
                                 std::min(pos1.y, codeblock_size.y * (y + 1 + pos0.y / codeblock_size.y)));
      const element_siz cblksize(cblkpos1.x - cblkpos0.x, cblkpos1.y - cblkpos0.y);
      const uint32_t offset = cblkpos0.x - bp0.x + (cblkpos0.y - bp0.y) * sb.stride;
      j2k_codeblock *blk    = new (&raw[cb])
          j2k_codeblock(cb, sb.orientation, sb.M_b, sb.R_b, sb.transformation, sb.delta, sb.stride,
                        sb.i_samples, offset, num_layers, Cmodes, cblkpos0, cblkpos1, cblksize);
      guard.commit_one();
      // Hand out slices of the layer pool (layer_start then layer_passes)
      if (layer_pool_ptr != nullptr) {
        blk->layer_start  = layer_pool_ptr;
        blk->layer_passes = layer_pool_ptr + num_layers;
        layer_pool_ptr += 2 * num_layers;
      } else {
        blk->layer_start  = nullptr;
        blk->layer_passes = nullptr;
      }
    }
    guard.release();
    this->codeblocks = raw;
  }
  built = true;
}

tagtree_node *j2k_precinct_subband::get_inclusion_node(uint32_t i) { return &this->inclusion_info.node[i]; }
tagtree_node *j2k_precinct_subband::get_ZBP_node(uint32_t i) { return &this->ZBP_info.node[i]; }

j2k_codeblock *j2k_precinct_subband::access_codeblock(uint32_t i) { return &this->codeblocks[i]; }

void j2k_precinct_subband::reset_for_next_frame() {
  // Reset the two tagtrees node-by-node.  tagtree::build() is not used here
  // because it skips nodes whose set_flag is true (a ctor-time encoder path
  // we don't want to trigger), and it recomputes value from children —
  // which for the decoder means propagating stale values from the previous
  // frame.  reset_for_next_frame() on the node clears all four state fields.
  for (uint32_t i = 0; i < inclusion_info.num_nodes; ++i) {
    inclusion_info.node[i].reset_for_next_frame();
  }
  for (uint32_t i = 0; i < ZBP_info.num_nodes; ++i) {
    ZBP_info.node[i].reset_for_next_frame();
  }
  // Code-blocks the decoder has not built yet (no packet of the precinct had any) have
  // nothing to reset.
  const uint32_t N = (codeblocks != nullptr) ? num_codeblock_x * num_codeblock_y : 0;
  for (uint32_t i = 0; i < N; ++i) {
    codeblocks[i].reset_for_next_frame();
  }
}

void j2k_precinct_subband::parse_packet_header(buf_chain *packet_header, uint16_t layer_idx,
                                               uint16_t Ccap15, std::vector<uint32_t> &included) {
  // if no codeblock exists, nothing to do is left
  if (this->num_codeblock_x * this->num_codeblock_y == 0) {
    return;
  }
  uint8_t bit;
  bool is_included = false;
  std::vector<uint32_t> tree_path;

  for (uint32_t idx = 0; idx < this->num_codeblock_x * this->num_codeblock_y; ++idx) {
    // The codestream ended inside this packet header: everything from here on
    // would be read from buf_chain's zero padding, not from data.  Stop.  The
    // remaining code-blocks keep dec_layer_passes at 0 and so contribute
    // nothing to this layer -- the same state a packet that is missing
    // altogether leaves behind, which the partial-decode path already handles.
    if (packet_header->is_past_end()) {
      return;
    }
    j2k_codeblock *block = this->access_codeblock(idx);
    // Saved so a header that ends part-way through this code-block's signalling
    // can put it back the way it was.
    const bool was_already_included = block->already_included;
    const uint8_t passes_before     = block->num_passes;
    const uint16_t Cmodes_before    = block->Cmodes;
    const uint8_t Lblock_before     = block->Lblock;
    const uint8_t fast_skip_before  = block->fast_skip_passes;
    // The passes this packet adds; block->num_passes counts those of the earlier layers.
    block->dec_layer_passes = 0;
    // The code-block after this one that the packet header may have bits for, when it is
    // not the next one (see below); 0 for the next one.
    uint64_t next_idx = 0;

    tagtree_node *current_node, *parent_node;

    if (!block->already_included) {
      // Flags for placeholder passes and mixed mode
      if (block->Cmodes & HT) {
        // adding HT_PHLD flag because an HT codeblock may include placeholder passes
        block->Cmodes |= HT_PHLD;
        // A tile-component may mix HT and Part 1 code-blocks only if its SPcod/SPcoc has
        // bits 7 and 6 set (HT_MIXED | HT) and bits 15 and 14 of Ccap15 are both 1 (ISO/IEC
        // 15444-15, A.3.2 and A.4).  Otherwise all of its code-blocks are HT code-blocks,
        // whose segment lengths are not bound by the rules that tell the two kinds apart.
        if ((Ccap15 & 0xC000) != 0xC000) {
          block->Cmodes &= static_cast<uint16_t>(~HT_MIXED);
        }
      }
      // Retrieve codeblock inclusion
      assert(block->fast_skip_passes == 0);

      // build tagtree search path
      tree_path.clear();
      current_node           = this->get_inclusion_node(idx);
      uint8_t max_tree_level = current_node->get_level();
      if (max_tree_level != 0xFF) {
        max_tree_level++;
      }
      tree_path.reserve(max_tree_level);

      tree_path.push_back(static_cast<uint32_t>(current_node->get_index()));
      while (current_node->get_parent_index() >= 0) {
        current_node = this->get_inclusion_node(static_cast<uint32_t>(current_node->get_parent_index()));
        tree_path.push_back(static_cast<uint32_t>(current_node->get_index()));
      }

      // Inclusion (ISO/IEC 15444-1, B.10.2 and B.10.4): the value of the code-block's leaf
      // is the layer that first includes it.  From the root down, a node whose value is not
      // known yet takes one bit for each layer up to this one that its lower bound has not
      // passed: 0 raises the bound by one, 1 says that the value is the bound.  That is one
      // bit when the precinct's packet of the layer before was parsed, and more when the
      // packets before this one were empty, which leave the tree as it was.  A node still
      // unknown after its bits has its value beyond this layer, and so have the nodes below
      // it: this code-block is not included, and the walk ends there.  The code-block is
      // included when the walk reaches its leaf with a 1 bit.
      is_included      = false;
      size_t pruned_at = 0;  // the place in tree_path, plus one, of the node the walk ended at
      for (size_t i = tree_path.size(); i > 0; --i) {
        current_node = this->get_inclusion_node(tree_path[i - 1]);
        if (current_node->get_state() != 0) continue;
        uint16_t bound = current_node->get_current_value();
        if (current_node->get_parent_index() >= 0) {
          parent_node = this->get_inclusion_node(static_cast<uint32_t>(current_node->get_parent_index()));
          if (bound < parent_node->get_current_value()) bound = parent_node->get_current_value();
        }
        // layer_idx is at most 65534, so the bound stays within 16 bits.
        while (bound <= layer_idx) {
          if (packet_header->get_bit() == 1) {
            current_node->set_value(bound);
            current_node->set_state(1);
            is_included = true;
            break;
          }
          ++bound;
        }
        current_node->set_current_value(bound);
        if (current_node->get_state() == 0) {
          is_included = false;
          pruned_at   = i;
          break;
        }
      }
      if (pruned_at > 1) {
        // The node the walk ended at is above the leaves: it spans 2^k x 2^k code-blocks,
        // none of which has been included (a node above an included code-block is known)
        // or is included here, and none of which has bits in this packet header.  The
        // loop steps over those in this row, and over those in the rows below as well when
        // the node spans the whole width, so that a packet costs what its header holds
        // rather than a walk for each of its precinct's code-blocks: a codestream of
        // thousands of layers over thousands of code-blocks, a byte per packet, would
        // otherwise take minutes to parse.
        const uint32_t k     = static_cast<uint32_t>(pruned_at - 1);
        const uint32_t x     = idx % this->num_codeblock_x;
        const uint32_t y     = idx / this->num_codeblock_x;
        const uint64_t x_end = std::min<uint64_t>(this->num_codeblock_x, ((uint64_t{x} >> k) + 1) << k);
        next_idx             = uint64_t{y} * this->num_codeblock_x + x_end;
        if ((x >> k) == 0 && x_end == this->num_codeblock_x) {
          const uint64_t y_end = std::min<uint64_t>(this->num_codeblock_y, ((uint64_t{y} >> k) + 1) << k);
          next_idx             = y_end * this->num_codeblock_x;
        }
      }

      // Retrieve number of zero bit planes
      if (is_included) {
        block->already_included = true;
        for (size_t i = tree_path.size(); i > 0; --i) {
          current_node = this->get_ZBP_node(tree_path[i - 1]);
          if (current_node->get_state() == 0) {
            if (current_node->get_parent_index() < 0) {
              parent_node = nullptr;
            } else {
              parent_node = this->get_ZBP_node(static_cast<uint32_t>(current_node->get_parent_index()));
            }
            if (current_node->get_level() > 0) {
              if (current_node->get_current_value() < parent_node->get_current_value()) {
                current_node->set_current_value(parent_node->get_current_value());
              }
            }
            while (current_node->get_state() == 0) {
              // This loop leaves only on a 1 bit, so the zero padding of a
              // truncated codestream would spin it forever (issue #462).
              if (packet_header->is_past_end()) {
                warn_truncated_packet_header();
                block->already_included = was_already_included;
                return;
              }
              bit = packet_header->get_bit();
              if (bit == 0) {
                current_node->set_current_value(
                    static_cast<uint16_t>(current_node->get_current_value() + 1));
              } else {
                current_node->set_value(current_node->get_current_value());
                current_node->set_state(1);
              }
            }
          }
        }
        block->num_ZBP = static_cast<uint8_t>(current_node->get_value());
        block->Lblock  = 3;
      }
    } else {
      // this codeblock has been already included in previous packets
      bit = packet_header->get_bit();
      if (bit) {
        is_included = true;
      } else {
        is_included = false;
      }
    }

    if (is_included) {
      // Retrieve number of coding passes in this layer
      int32_t new_passes = 1;
      bit                = packet_header->get_bit();
      new_passes += bit;
      if (new_passes >= 2) {
        bit = packet_header->get_bit();
        new_passes += bit;
        if (new_passes >= 3) {
          new_passes += static_cast<uint8_t>(packet_header->get_N_bits(2));
          if (new_passes >= 6) {
            new_passes += static_cast<uint8_t>(packet_header->get_N_bits(5));
            if (new_passes >= 37) {
              new_passes += static_cast<uint8_t>(packet_header->get_N_bits(7));
            }
          }
        }
      }
      // The pass count above came out of the padding rather than the
      // codestream: drop the contribution instead of registering a pass whose
      // body bytes do not exist.  num_passes is only updated further below, so
      // leaving dec_layer_passes at 0 is enough to undo the parse.
      if (packet_header->is_past_end()) {
        warn_truncated_packet_header();
        block->already_included = was_already_included;
        return;
      }
      block->dec_layer_passes = static_cast<uint8_t>(new_passes);
      // Retrieve Lblock
      while ((bit = packet_header->get_bit()) == 1) {
        // Lblock counts the bits used to signal a segment length; a segment
        // length is at most 32 bits, so a longer run of 1s is malformed (and
        // would wrap this uint8_t counter).
        if (block->Lblock >= kMaxLblock) {
          open_htj2k::detail::fail("Lblock exceeds %u bits — malformed packet header.",
                                   (unsigned)kMaxLblock);
        }
        block->Lblock++;
      }
      uint8_t bypass_term_threshold = 0;
      uint8_t bits_to_read          = 0;
      uint8_t pass_index            = block->num_passes;
      uint32_t segment_bytes        = 0;
      int32_t segment_passes        = 0;
      uint8_t next_segment_passes   = 0;
      int32_t href_passes, pass_bound;
      if (block->Cmodes & HT_PHLD) {
        href_passes    = (pass_index + new_passes - 1) % 3;
        segment_passes = new_passes - href_passes;
        pass_bound     = 2;
        bits_to_read   = static_cast<uint8_t>(block->Lblock);
        if (segment_passes < 1) {
          // No possible HT Cleanup pass here; may have placeholder passes
          // or an original J2K block bit-stream (in MIXED mode).
          segment_passes = new_passes;
          while (pass_bound <= segment_passes) {
            bits_to_read++;
            pass_bound += pass_bound;
          }
          segment_bytes = read_segment_length(packet_header, bits_to_read);
          if (segment_bytes) {
            if (block->Cmodes & HT_MIXED) {
              block->Cmodes &= static_cast<uint16_t>(~(HT_PHLD | HT));
            } else {
              open_htj2k::detail::fail("Length information for a HT-codeblock is invalid");
            }
          }
        } else {
          while (pass_bound <= segment_passes) {
            bits_to_read++;
            pass_bound += pass_bound;
          }
          segment_bytes = read_segment_length(packet_header, bits_to_read);
          if (segment_bytes) {
            // No more placeholder passes
            if (!(block->Cmodes & HT_MIXED)) {
              // Must be the first HT Cleanup pass
              if (segment_bytes < 2) {
                open_htj2k::detail::fail("Length information for a HT-codeblock is invalid");
              }
              next_segment_passes = 2;
              block->Cmodes &= static_cast<uint16_t>(~(HT_PHLD));
            } else if (block->Lblock > 3 && segment_bytes > 1
                       && (segment_bytes >> (bits_to_read - 1)) == 0) {
              // Must be the first HT Cleanup pass, since length MSB is 0
              next_segment_passes = 2;
              block->Cmodes &= static_cast<uint16_t>(~(HT_PHLD));
            } else {
              // Must have an original (non-HT) block coding pass
              block->Cmodes &= static_cast<uint16_t>(~(HT_PHLD | HT));
              segment_passes = new_passes;
              while (pass_bound <= segment_passes) {
                bits_to_read++;
                pass_bound += pass_bound;
                segment_bytes <<= 1;
                segment_bytes += packet_header->get_bit();
              }
              check_segment_length_bits(bits_to_read);
            }
          } else {
            // Probably parsing placeholder passes, but we need to read an
            // extra length bit to verify this, since prior to the first
            // HT Cleanup pass, the number of length bits read for a
            // contributing code-block is dependent on the number of passes
            // being included, as if it were a non-HT code-block.
            segment_passes = new_passes;
            if (pass_bound <= segment_passes) {
              while (true) {
                bits_to_read++;
                pass_bound += pass_bound;
                segment_bytes <<= 1;
                segment_bytes += packet_header->get_bit();
                if (pass_bound > segment_passes) {
                  break;
                }
              }
              check_segment_length_bits(bits_to_read);
              if (segment_bytes) {
                if (block->Cmodes & HT_MIXED) {
                  block->Cmodes &= static_cast<uint16_t>(~(HT_PHLD | HT));
                } else {
                  open_htj2k::detail::fail("Length information for a HT-codeblock is invalid");
                }
              }
            }
          }
        }
      } else if (block->Cmodes & HT) {
        // Quality layer commences with a non-initial HT coding pass
        assert(bits_to_read == 0);
        segment_passes = block->num_passes % 3;
        if (segment_passes == 0) {
          // num_passes is a HT Cleanup pass; next segment has refinement passes
          segment_passes      = 1;
          next_segment_passes = 2;
          if (segment_bytes == 1) {
            open_htj2k::detail::fail("something wrong 943.");
          }
        } else {
          // new pass = 1 means num_passes is HT SigProp; 2 means num_passes is
          // HT MagRef pass
          if (new_passes > 1) {
            segment_passes = 3 - segment_passes;
          } else {
            segment_passes = 1;
          }
          next_segment_passes = 1;
          bits_to_read        = static_cast<uint8_t>(segment_passes - 1);
        }
        bits_to_read  = static_cast<uint8_t>(bits_to_read + block->Lblock);
        segment_bytes = read_segment_length(packet_header, bits_to_read);
      } else if (!(block->Cmodes & (RESTART | BYPASS))) {
        // Common case for non-HT code-blocks; we have only one segment
        bits_to_read   = static_cast<uint8_t>(block->Lblock + int_log2(static_cast<uint8_t>(new_passes)));
        segment_bytes  = read_segment_length(packet_header, bits_to_read);
        segment_passes = new_passes;
      } else if (block->Cmodes & RESTART) {
        // RESTART MODE
        bits_to_read        = static_cast<uint8_t>(block->Lblock);
        segment_bytes       = read_segment_length(packet_header, bits_to_read);
        segment_passes      = 1;
        next_segment_passes = 1;
      } else {
        // BYPASS MODE
        bypass_term_threshold = 10;
        assert(bits_to_read == 0);
        if (block->num_passes < bypass_term_threshold) {
          // May have from 1 to 10 uninterrupted passes before 1st RAW SigProp
          segment_passes = bypass_term_threshold - block->num_passes;
          if (segment_passes > new_passes) {
            segment_passes = new_passes;
          }
          while ((2 << bits_to_read) <= segment_passes) {
            bits_to_read++;
          }
          next_segment_passes = 2;
        } else if ((block->num_passes - bypass_term_threshold) % 3 < 2) {
          // new_passes = 0 means `num_passes' is a RAW SigProp; 1 means
          // `num_passes' is a RAW MagRef pass
          if (new_passes > 1) {
            segment_passes = 2 - (block->num_passes - bypass_term_threshold) % 3;
          } else {
            segment_passes = 1;
          }
          bits_to_read        = static_cast<uint8_t>(segment_passes - 1);
          next_segment_passes = 1;
        } else {
          // `num_passes' is an isolated Cleanup pass that precedes a RAW
          // SigProp pass
          segment_passes      = 1;
          next_segment_passes = 2;
        }
        bits_to_read  = static_cast<uint8_t>(bits_to_read + block->Lblock);
        segment_bytes = read_segment_length(packet_header, bits_to_read);
      }

      // Security fix: Prevent heap buffer overflow in pass_length[128] array
      if (segment_passes > kMaxCodingPasses) {
        throw std::exception();
      }
      uint16_t next_num_passes =
          static_cast<uint16_t>(block->num_passes) + static_cast<uint16_t>(segment_passes);
      if (next_num_passes > kMaxCodingPasses) {
        throw std::exception();
      }

      block->ensure_pass_capacity(static_cast<uint8_t>(next_num_passes));
      block->num_passes = static_cast<uint8_t>(next_num_passes);
      while (block->pass_length_count < block->num_passes) {
        block->pass_length[block->pass_length_count++] = 0;
      }
      block->pass_length[static_cast<size_t>(block->num_passes - 1)] = segment_bytes;
      // number_of_bytes += segment_bytes;

      uint8_t primary_passes, secondary_passes;
      uint32_t primary_bytes, secondary_bytes;
      OPENHTJ2K_MAYBE_UNUSED uint32_t fast_skip_bytes = 0;
      bool empty_set;
      if ((block->Cmodes & (HT | HT_PHLD)) == HT) {
        new_passes -= static_cast<uint8_t>(segment_passes);
        primary_passes          = static_cast<uint8_t>(segment_passes + block->fast_skip_passes);
        block->fast_skip_passes = 0;
        primary_bytes           = segment_bytes;
        secondary_passes        = 0;
        secondary_bytes         = 0;
        empty_set               = false;
        if (next_segment_passes == 2 && segment_bytes == 0) {
          empty_set = true;
        }
        while (new_passes > 0) {
          if (new_passes > 1) {
            segment_passes = next_segment_passes;
          } else {
            segment_passes = 1;
          }
          next_segment_passes = static_cast<uint8_t>(3 - next_segment_passes);
          bits_to_read =
              static_cast<uint8_t>(block->Lblock + static_cast<unsigned int>(segment_passes) - 1);
          segment_bytes = read_segment_length(packet_header, bits_to_read);
          new_passes -= static_cast<uint8_t>(segment_passes);
          if (next_segment_passes == 2) {
            // This is a FAST Cleanup pass
            assert(segment_passes == 1);
            if (segment_bytes != 0) {
              // This will have to be the new primary
              if (segment_bytes < 2) {
                open_htj2k::detail::fail("Something wrong 1037");
              }
              fast_skip_bytes += primary_bytes + secondary_bytes;
              primary_passes++;
              primary_passes          = static_cast<uint8_t>(primary_passes + secondary_passes);
              primary_bytes           = segment_bytes;
              secondary_bytes         = 0;
              secondary_passes        = 0;
              primary_passes          = static_cast<uint8_t>(primary_passes + block->fast_skip_passes);
              block->fast_skip_passes = 0;
              empty_set               = false;
            } else {
              // Starting a new empty set
              block->fast_skip_passes++;
              empty_set = true;
            }
          } else {
            // This is a FAST Refinement pass
            if (empty_set) {
              if (segment_bytes != 0) {
                open_htj2k::detail::fail("Something wrong 1225");
              }
              block->fast_skip_passes = static_cast<uint8_t>(block->fast_skip_passes + segment_passes);
            } else {
              secondary_passes = static_cast<uint8_t>(segment_passes);
              secondary_bytes  = segment_bytes;
            }
          }

          // Security fix: Prevent heap buffer overflow in pass_length[128] array
          if (segment_passes > kMaxCodingPasses) {
            throw std::exception();
          }
          uint16_t next_num_passes =
              static_cast<uint16_t>(block->num_passes) + static_cast<uint16_t>(segment_passes);
          if (next_num_passes > kMaxCodingPasses) {
            throw std::exception();
          }

          block->ensure_pass_capacity(static_cast<uint8_t>(next_num_passes));
          block->num_passes = static_cast<uint8_t>(next_num_passes);
          while (block->pass_length_count < block->num_passes) {
            block->pass_length[block->pass_length_count++] = 0;
          }
          block->pass_length[static_cast<size_t>(block->num_passes - 1)] = segment_bytes;
          // number_of_bytes += segment_bytes;
        }
      } else {
        new_passes -= static_cast<uint8_t>(segment_passes);
        while (new_passes > 0) {
          if (bypass_term_threshold != 0) {
            if (new_passes > 1) {
              segment_passes = next_segment_passes;
            } else {
              segment_passes = 1;
            }
            next_segment_passes = static_cast<uint8_t>(3 - next_segment_passes);
            bits_to_read =
                static_cast<uint8_t>(block->Lblock + static_cast<unsigned int>(segment_passes) - 1);
          } else {
            assert((block->Cmodes & RESTART) != 0);
            segment_passes = 1;
            bits_to_read   = static_cast<uint8_t>(block->Lblock);
          }
          segment_bytes = read_segment_length(packet_header, bits_to_read);
          new_passes -= static_cast<uint8_t>(segment_passes);

          // Security fix: Prevent heap buffer overflow in pass_length[128] array
          if (segment_passes > kMaxCodingPasses) {
            throw std::exception();
          }
          uint16_t next_num_passes =
              static_cast<uint16_t>(block->num_passes) + static_cast<uint16_t>(segment_passes);
          if (next_num_passes > kMaxCodingPasses) {
            throw std::exception();
          }

          block->ensure_pass_capacity(static_cast<uint8_t>(next_num_passes));
          block->num_passes = static_cast<uint8_t>(next_num_passes);
          while (block->pass_length_count < block->num_passes) {
            block->pass_length[block->pass_length_count++] = 0;
          }
          block->pass_length[static_cast<size_t>(block->num_passes - 1)] = segment_bytes;
          // number_of_bytes += segment_bytes;
        }
      }
    }
    // else: this layer has no contribution from this codeblock (dec_layer_passes is 0)

    // The codestream ended inside this code-block's signalling after its pass count: its
    // segment lengths came (in part) out of the padding, and its data is not there either.
    // Put the code-block back as it was before this packet, as above, and stop.
    if (packet_header->is_past_end()) {
      warn_truncated_packet_header();
      for (uint8_t i = passes_before; i < block->pass_length_count; ++i) {
        block->pass_length[i] = 0;
      }
      block->num_passes       = passes_before;
      block->dec_layer_passes = 0;
      block->Cmodes           = Cmodes_before;
      block->Lblock           = Lblock_before;
      block->fast_skip_passes = fast_skip_before;
      block->already_included = was_already_included;
      return;
    }
    if (block->dec_layer_passes != 0) included.push_back(idx);
    if (next_idx != 0) idx = static_cast<uint32_t>(next_idx - 1);  // the loop steps to next_idx
  }
}

// Number of coding passes in the codeword segment that starts at pass_idx, out of
// the new_passes still to signal (B.10.7.1).  HT: the segments end at the passes
// z, z + 2, z + 3, z + 5, ... (ISO/IEC 15444-15, B.3, the set T), z being the
// cleanup pass after the ht_phld_passes placeholder passes: the placeholder passes
// and the cleanup pass are one segment, the SigProp and MagRef passes a second one.
// Part 1: one pass per segment with RESTART; with BYPASS, the first ten passes share
// a segment, then each raw SigProp/MagRef pair and each cleanup pass is its own
// (Table D.9); with neither, all passes share one segment.
static uint8_t codeword_segment_passes(const j2k_codeblock *blk, uint8_t pass_idx, uint8_t new_passes) {
  if (blk->Cmodes & HT) {
    const uint32_t z = blk->ht_phld_passes;
    uint32_t n;
    if (pass_idx <= z)
      n = z + 1 - pass_idx;
    else
      n = ((pass_idx - z) % 3 == 1) ? 2 : 1;  // SigProp and MagRef, or a pass alone
    return static_cast<uint8_t>(std::min<uint32_t>(n, new_passes));
  }
  if (blk->Cmodes & RESTART) return 1;
  if (blk->Cmodes & BYPASS) {
    constexpr uint8_t first_raw_pass = 10;
    uint8_t n;
    if (pass_idx < first_raw_pass)
      n = static_cast<uint8_t>(first_raw_pass - pass_idx);
    else if ((pass_idx - first_raw_pass) % 3 == 0)
      n = 2;  // a raw SigProp pass and the MagRef pass that ends its segment
    else
      n = 1;  // a MagRef pass whose segment began in an earlier layer, or a cleanup pass
    return (n < new_passes) ? n : new_passes;
  }
  return new_passes;
}

void j2k_precinct_subband::generate_packet_header(packet_header_writer &header, uint16_t layer_idx) {
  // if no codeblock exists, nothing to do is left
  if (this->num_codeblock_x * this->num_codeblock_y == 0) {
    return;
  }

  uint16_t threshold;
  j2k_codeblock *blk;
  std::vector<int32_t> tree_path;

  // The first layer starts from fresh tag trees, so that the headers can be built again
  // after the code-blocks change (rate control); the later layers continue their state.
  // A leaf's inclusion value is the first layer with passes of the code-block (the
  // number of layers if none).
  if (layer_idx == 0) {
    for (uint32_t i = 0; i < this->inclusion_info.num_nodes; ++i)
      this->inclusion_info.node[i].reset_for_next_frame();
    for (uint32_t i = 0; i < this->ZBP_info.num_nodes; ++i) this->ZBP_info.node[i].reset_for_next_frame();
    this->contrib_first = UINT16_MAX;
    this->contrib_last  = 0;
    for (uint32_t idx = 0; idx < this->num_codeblock_x * this->num_codeblock_y; ++idx) {
      blk            = this->access_codeblock(idx);
      uint16_t first = 0;
      if (blk->num_layers == 1) {
        first = blk->length ? 0 : 1;
      } else {
        while (first < blk->num_layers && blk->layer_passes[first] == 0) ++first;
      }
      // The passes before each layer, for the packets below and for layer_bytes().
      uint8_t before = 0;
      uint16_t last  = 0;
      for (uint16_t l = 0; l < blk->num_layers; ++l) {
        blk->layer_start[l] = before;
        before              = static_cast<uint8_t>(before + blk->layer_passes[l]);
        if (blk->num_layers > 1 && blk->layer_passes[l] != 0) last = l;
      }
      if (first < blk->num_layers) {
        this->contrib_first = std::min(this->contrib_first, first);
        this->contrib_last  = std::max(this->contrib_last, last);
      }
      this->inclusion_info.node[idx].set_value(first);
      this->ZBP_info.node[idx].set_value(blk->num_ZBP);
    }
    this->inclusion_info.build();
    this->ZBP_info.build();
  }

  tagtree_node *current_node, *parent_node;

  for (uint32_t idx = 0; idx < this->num_codeblock_x * this->num_codeblock_y; ++idx) {
    blk                                  = this->access_codeblock(idx);
    const uint8_t preceding_layer_passes = blk->layer_start[layer_idx];
    // The code-block after this one that has bits in this packet header, when it is not the
    // next one (see below); 0 for the next one.
    uint64_t next_idx = 0;

    if (preceding_layer_passes == 0) {
      // this is the first contribution
      current_node = this->get_inclusion_node(idx);

      // build tagtree search path
      tree_path.clear();
      uint8_t max_tree_level = current_node->get_level();
      if (max_tree_level != 0xFF) {
        max_tree_level++;
      }
      tree_path.reserve(max_tree_level);
      tree_path.push_back(current_node->get_index());
      while (current_node->get_parent_index() >= 0) {
        current_node = this->get_inclusion_node(static_cast<uint32_t>(current_node->get_parent_index()));
        tree_path.push_back(current_node->get_index());
      }

      // inclusion tagtree coding
      threshold        = layer_idx;
      size_t pruned_at = 0;  // the place in tree_path, plus one, of a node beyond this layer
      for (size_t i = tree_path.size(); i > 0; --i) {
        current_node = this->get_inclusion_node(static_cast<uint32_t>(tree_path[i - 1]));
        if (current_node->get_state() == 0) {
          if (current_node->get_parent_index() < 0) {
            parent_node = nullptr;
          } else {
            parent_node = this->get_inclusion_node(static_cast<uint32_t>(current_node->get_parent_index()));
          }
          if (current_node->get_level() > 0 && parent_node != nullptr) {
            if (current_node->get_current_value() < parent_node->get_current_value()) {
              current_node->set_current_value(parent_node->get_current_value());
            }
          }
          if (current_node->get_current_value() <= threshold) {
            if (current_node->get_value() <= threshold) {
              header.put_bit(1);
              current_node->set_state(1);
            } else {
              header.put_bit(0);
              current_node->set_current_value(static_cast<uint16_t>(current_node->get_current_value() + 1));
            }
          }
          if (current_node->get_state() == 0) {
            // The node's value is beyond this layer, and so are those of the nodes below it:
            // they have no bits here.
            pruned_at = i;
            break;
          }
        }
      }
      if (pruned_at > 1) {
        // A node above the leaves: it spans 2^k x 2^k code-blocks, none of them included up
        // to this layer, none with bits in this packet header (as in parse_packet_header()).
        // The loop steps over those in this row, and in the rows below when the node spans
        // the whole width: with many layers (those of a transcoder's input, say) the walk
        // of every code-block's path for every layer took most of the time.
        const uint32_t k     = static_cast<uint32_t>(pruned_at - 1);
        const uint32_t x     = idx % this->num_codeblock_x;
        const uint32_t y     = idx / this->num_codeblock_x;
        const uint64_t x_end = std::min<uint64_t>(this->num_codeblock_x, ((uint64_t{x} >> k) + 1) << k);
        next_idx             = uint64_t{y} * this->num_codeblock_x + x_end;
        if ((x >> k) == 0 && x_end == this->num_codeblock_x) {
          const uint64_t y_end = std::min<uint64_t>(this->num_codeblock_y, ((uint64_t{y} >> k) + 1) << k);
          next_idx             = y_end * this->num_codeblock_x;
        }
      }

      // number of zero bit plane tagtree coding
      if (blk->layer_passes[layer_idx] > 0) {
        blk->already_included = true;
        blk->Lblock           = 3;

        for (size_t i = tree_path.size(); i > 0; --i) {
          current_node = this->get_ZBP_node(static_cast<uint32_t>(tree_path[i - 1]));
          if (current_node->get_parent_index() < 0) {
            threshold = 0;
          } else {
            threshold =
                this->get_ZBP_node(static_cast<uint32_t>(current_node->get_parent_index()))->get_value();
          }
          while (current_node->get_state() == 0) {
            while (threshold < current_node->get_value()) {
              header.put_bit(0);
              threshold++;
            }
            current_node->set_state(1);
            header.put_bit(1);
          }
        }
      }
    } else {
      // if we get here, this codeblock has been included in at least one of preceding layers
      header.put_bit(std::min((uint8_t)1, blk->layer_passes[layer_idx]));
    }

    const uint8_t num_passes = blk->layer_passes[layer_idx];
    if (num_passes) {
      // number of coding passes encoding
      if (blk->layer_passes[layer_idx] > 0) {
        assert(num_passes < 165);
        if (num_passes == 1) {
          header.put_bit(0);
        } else if (num_passes == 2) {
          header.put_Nbits(0x2, 2);
        } else if (num_passes < 6) {
          header.put_Nbits(0x3, 2);
          header.put_Nbits(num_passes - 3U, 2U);
        } else if (num_passes < 37) {
          header.put_Nbits(0xF, 4);
          header.put_Nbits(num_passes - 6U, 5U);
        } else {
          header.put_Nbits(0x1FF, 9);
          header.put_Nbits(num_passes - 37U, 7U);
        }
      }

      // compute number of coded bytes in this layer_idx
      uint8_t l0 = blk->layer_start[layer_idx];
      uint8_t l1 = blk->layer_passes[layer_idx];

      OPENHTJ2K_MAYBE_UNUSED uint32_t buf_start = 0, buf_end = 0;
      // NOTE: the following code to derive number_of_bytes shall be improved
      if (l0) {
        for (size_t i = 0; i < l0; ++i) {
          buf_start += blk->pass_length[i];
        }
      }
      for (size_t i = 0; i < l0 + l1; ++i) {
        buf_end += blk->pass_length[i];
      }
      // uint32_t number_of_bytes = buf_end - buf_start;

      // length coding: currently only for HT Cleanup pass
      int new_passes = static_cast<int32_t>(num_passes);
      // uint8_t bits_to_write  = 0;
      uint8_t pass_idx                            = l0;
      uint32_t segment_bytes                      = 0;
      uint8_t segment_passes                      = 0;
      OPENHTJ2K_MAYBE_UNUSED uint32_t total_bytes = 0;
      uint8_t length_bits                         = 0;

      while (new_passes > 0) {
        segment_passes = codeword_segment_passes(blk, pass_idx, static_cast<uint8_t>(new_passes));

        length_bits = 0;
        // length_bits = floor(log2(segment_passes))
        while ((2 << length_bits) <= segment_passes) {
          length_bits++;
        }
        length_bits = static_cast<uint8_t>(length_bits + blk->Lblock);

        segment_bytes = 0;
        auto val      = static_cast<uint32_t>(segment_passes);
        while (val > 0) {
          segment_bytes += blk->pass_length[pass_idx + val - 1];
          val--;
        }

        while (segment_bytes >= static_cast<uint32_t>(1 << length_bits)) {
          header.put_bit(1);
          length_bits++;
          blk->Lblock++;
        }
        new_passes -= segment_passes;
        pass_idx = static_cast<uint8_t>(pass_idx + segment_passes);
        total_bytes += segment_bytes;
      }
      header.put_bit(0);

      // bits_to_write  = 0;
      pass_idx       = l0;
      segment_bytes  = 0;
      segment_passes = 0;
      new_passes     = num_passes;
      total_bytes    = 0;

      while (new_passes > 0) {
        segment_passes = codeword_segment_passes(blk, pass_idx, static_cast<uint8_t>(new_passes));

        length_bits = 0;
        // length_bits = floor(log2(segment_passes))
        while ((2 << length_bits) <= segment_passes) {
          length_bits++;
        }
        length_bits = static_cast<uint8_t>(length_bits + blk->Lblock);

        segment_bytes = 0;
        auto val      = static_cast<uint32_t>(segment_passes);
        while (val > 0) {
          segment_bytes += blk->pass_length[pass_idx + val - 1];
          val--;
        }

        for (int i = length_bits - 1; i >= 0; --i) {
          header.put_bit(static_cast<uint8_t>((segment_bytes & static_cast<uint32_t>(1 << i)) >> i));
        }
        new_passes -= segment_passes;
        pass_idx = static_cast<uint8_t>(pass_idx + segment_passes);
        total_bytes += segment_bytes;
      }
    }
    if (next_idx != 0) idx = static_cast<uint32_t>(next_idx - 1);  // the loop steps to next_idx
  }  // end of outer for loop
}

/********************************************************************************
 * j2k_precinct
 *******************************************************************************/
j2k_precinct::j2k_precinct(const uint8_t &r, const uint32_t &idx, const element_siz &p0,
                           const element_siz &p1, const j2k_subband *subband, const uint16_t &num_layers,
                           const element_siz &codeblock_size, const uint8_t &Cmodes, uint8_t nb,
                           dwt_type dfs_dir, bool decoder)
    : j2k_region(p0, p1),
      index(idx),
      resolution(r),
      // A DFS level without a transform (DWT_NO) has no subbands.
      num_bands((nb != 0)             ? nb
                : (resolution == 0)   ? 1
                : (dfs_dir == DWT_NO) ? 0
                                      : 3),
      length(0),
      pband(nullptr),
      packet_header(nullptr),
      packet_header_length(0) {
  length = 0;  // for encoder only

  // Single allocation for all precinct-subbands (placement new) — replaces the
  // double-indirection unique_ptr<unique_ptr<T>[]> pattern.  The guard unwinds
  // partial construction if any j2k_precinct_subband(...) throws.
  auto *raw = static_cast<j2k_precinct_subband *>(operator new[](sizeof(j2k_precinct_subband) * num_bands));
  placement_new_array_guard<j2k_precinct_subband> guard(raw);
  const uint8_t xob[4] = {0, 1, 0, 1};
  const uint8_t yob[4] = {0, 0, 1, 1};
  for (unsigned long i = 0; i < num_bands; ++i) {
    const j2k_subband &sb = subband[i];
    const uint8_t ori     = sb.orientation;
    uint32_t sr_x         = (ori == BAND_LL) ? 1U : 2U;
    uint32_t sr_y         = (ori == BAND_LL) ? 1U : 2U;
    // DFS HORZ: H band splits only horizontally — no vertical halving in precinct subband
    if (dfs_dir == DWT_HORZ) sr_y = 1U;
    // DFS VERT: H band splits only vertically — no horizontal halving
    if (dfs_dir == DWT_VERT) sr_x = 1U;
    const element_siz pbpos0(ceil_int(pos0.x - xob[ori], sr_x), ceil_int(pos0.y - yob[ori], sr_y));
    const element_siz pbpos1(ceil_int(pos1.x - xob[ori], sr_x), ceil_int(pos1.y - yob[ori], sr_y));
    new (&raw[i]) j2k_precinct_subband(sb, pbpos0, pbpos1, num_layers, codeblock_size, Cmodes, decoder);
    guard.commit_one();
  }
  guard.release();
  this->pband = raw;
}

j2k_precinct_subband *j2k_precinct::access_pband(uint8_t b) {
  assert(b < num_bands);
  return &this->pband[b];
}

/********************************************************************************
 * j2k_subband
 *******************************************************************************/
j2k_subband::j2k_subband(element_siz p0, element_siz p1, uint8_t orientation, uint8_t transformation,
                         uint8_t R_b, uint8_t epsilon_b, uint16_t mantissa_b, uint8_t M_b, float delta,
                         float nominal_range, sprec_t *ibuf, bool no_alloc)
    : j2k_region(p0, p1),
      orientation(orientation),
      transformation(transformation),
      R_b(R_b),
      epsilon_b(epsilon_b),
      mantissa_b(mantissa_b),
      M_b(M_b),
      delta(delta),
      nominal_range(nominal_range),
      i_samples(nullptr) {
  // TODO: consider reduce_NL value
  const uint32_t num_samples = (pos1.x - pos0.x) * (pos1.y - pos0.y);
  if (num_samples) {
    if (orientation != BAND_LL) {
      if (!no_alloc) {
        // Batch decode path: allocate and zero the full subband sample buffer.
        // One extra stride of padding allows the fused dequantize path to write
        // mp1 (the second row of a pair) safely even for the last row of a subband.
        // Additional DWT_LEFT_SLACK + DWT_RIGHT_SLACK floats are allocated as
        // border slack so that the in-place horizontal DWT can safely process
        // the first row's in[-LEFT..-1] and the last row's in[width..width+RIGHT-1]
        // without falling outside the allocation. The user-visible i_samples
        // pointer is offset by DWT_LEFT_SLACK from the allocator base.
        const size_t alloc_samples = sizeof(sprec_t) * this->stride * (pos1.y - pos0.y + 1)
                                     + sizeof(sprec_t) * (DWT_LEFT_SLACK + DWT_RIGHT_SLACK);
        sprec_t *base = static_cast<sprec_t *>(aligned_mem_alloc(alloc_samples, 32));
        i_samples     = base + DWT_LEFT_SLACK;
      }
      // When no_alloc=true (ring-mode line-based decode), i_samples stays nullptr.
      // decode_strip() will redirect block->band_buf to the ring buffer before decoding.
      // When no_alloc=true (ring-mode line-based decode), i_samples stays nullptr.
      // decode_strip() will redirect block->band_buf to the ring buffer before decoding.
    } else {
      i_samples = ibuf;
    }
  }
}

j2k_subband::~j2k_subband() {
  // printf("INFO: destructor of j2k_subband %d is called\n", orientation);
  if (orientation != BAND_LL) {
    if (i_samples != nullptr) aligned_mem_free(i_samples - DWT_LEFT_SLACK);
  }
}

/********************************************************************************
 * j2k_resolution
 *******************************************************************************/
j2k_resolution::j2k_resolution(const uint8_t &r, const element_siz &p0, const element_siz &p1,
                               const uint32_t &w, const uint32_t &h, bool no_alloc, uint8_t nb,
                               dwt_type dir)
    : j2k_region(p0, p1),
      index(r),
      precincts(nullptr),
      num_precincts(0),
      subbands(nullptr),
      // public
      // A DFS level without a transform (DWT_NO) has no subbands.
      num_bands((nb != 0)         ? nb
                : (index == 0)    ? 1
                : (dir == DWT_NO) ? 0
                                  : 3),
      transform_direction(dir),
      npw(w),
      nph(h),
      is_empty((npw * nph == 0)),
      normalizing_upshift(0),
      normalizing_downshift(0),
      i_samples(nullptr) {
  // create buffer of LL band
  i_samples = nullptr;
  // In line-based decode mode (no_alloc=true), skip the large i_samples buffer.
  // init_line_decode() uses ring buffers instead; it would free these pages anyway,
  // but on macOS free() does not return pages to the OS. Skipping the allocation
  // avoids the malloc+memset entirely, keeping these pages out of RSS.
  if (!is_empty && !no_alloc) {
    // For resolution 0 (LL band), add one extra stride row of padding so the
    // fused dequantize path can safely write mp1 for the last line-pair of a
    // codeblock with odd height (same padding that j2k_subband already adds).
    // Additional DWT_LEFT_SLACK + DWT_RIGHT_SLACK floats are allocated as
    // border slack so that the in-place horizontal DWT can safely process
    // the first row's in[-LEFT..-1] and the last row's in[width..width+RIGHT-1]
    // without falling outside the allocation. The user-visible i_samples
    // pointer is offset by DWT_LEFT_SLACK from the allocator base.
    const uint32_t pad         = (index == 0) ? 1U : 0U;
    const size_t alloc_samples = sizeof(sprec_t) * this->stride * (pos1.y - pos0.y + pad)
                                 + sizeof(sprec_t) * (DWT_LEFT_SLACK + DWT_RIGHT_SLACK);
    sprec_t *base = static_cast<sprec_t *>(aligned_mem_alloc(alloc_samples, 32));
    if (index == 0) {
      memset(base, 0, alloc_samples);
    }
    i_samples = base + DWT_LEFT_SLACK;
  }
}

j2k_resolution::~j2k_resolution() {
  // Destroy precincts (placement-new'd flat array).
  if (precincts != nullptr) {
    for (uint32_t i = 0; i < num_precincts; ++i) {
      precincts[i].~j2k_precinct();
    }
    operator delete[](precincts);
  }
  // Destroy subbands (placement-new'd flat array).
  if (subbands != nullptr) {
    for (uint8_t b = 0; b < num_bands; ++b) {
      subbands[b].~j2k_subband();
    }
    operator delete[](subbands);
  }
  if (i_samples != nullptr) aligned_mem_free(i_samples - DWT_LEFT_SLACK);
}

void j2k_resolution::create_subbands(element_siz &p0, element_siz &p1, uint8_t NL, uint8_t transformation,
                                     std::vector<uint8_t> &exponents, std::vector<uint16_t> &mantissas,
                                     uint8_t num_guard_bits, uint8_t qstyle, uint8_t bitdepth,
                                     bool line_based, const DFS_marker *dfs) {
  // Flat array of j2k_subband objects (single allocation, placement-new'd).
  // Build into a local pointer under a guard so partial construction unwinds
  // cleanly if any j2k_subband(...) throws; subbands stays nullptr on failure.
  auto *raw = static_cast<j2k_subband *>(operator new[](sizeof(j2k_subband) * num_bands));
  placement_new_array_guard<j2k_subband> sb_guard(raw);
  uint8_t i;
  uint8_t b;
  uint8_t xob[4]    = {0, 1, 0, 1};
  uint8_t yob[4]    = {0, 0, 1, 1};
  uint8_t gain_b[4] = {0, 1, 1, 2};
  uint8_t bstart    = (index == 0) ? 0 : 1;
  uint8_t bstop     = (index == 0) ? 0 : 3;

  // Determine DFS type and QCD offset for this resolution.
  dwt_type dfs_type = transform_direction;  // already set by create_resolutions
  uint8_t qcd_base  = 0;                    // base index into exponents/mantissas for this resolution
  if (dfs != nullptr && index > 0) {
    qcd_base = dfs->qcd_offset[index];
    // Adjust bstart/bstop based on DFS type.
    if (dfs_type == DWT_HORZ) {
      bstart = bstop = BAND_HL;  // only horizontal high-freq band
    } else if (dfs_type == DWT_VERT) {
      bstart = bstop = BAND_LH;  // only vertical high-freq band
    } else if (dfs_type == DWT_NO) {
      // NO_DWT: no high-freq bands; subbands array is empty (num_bands was set to 0).
      return;
    }
    // BIDIR: bstart=1, bstop=3 as normal.
  }

  uint8_t nb = static_cast<uint8_t>(NL - index);
  if (index != 0) {
    nb++;
  }
  uint8_t epsilon_b, R_b = 0, M_b = 0;
  uint16_t mantissa_b = 0;
  float delta, nominal_range;

  for (i = 0, b = bstart; b <= bstop; b++, i++) {
    // For DFS HORZ or VERT, the subband divides only one axis.
    // xob/yob control which origin offset to subtract before halving.
    element_siz spos0, spos1;
    if (dfs != nullptr && index > 0 && dfs_type != DWT_BIDIR) {
      if (dfs_type == DWT_HORZ) {
        // Split only horizontally: x is halved, y spans full resolution extent.
        spos0 = element_siz(subband_coord(p0.x, nb, xob[BAND_HL]), pos0.y);
        spos1 = element_siz(subband_coord(p1.x, nb, xob[BAND_HL]), pos1.y);
      } else {
        // VERT: split only vertically: y is halved, x spans full resolution extent.
        spos0 = element_siz(pos0.x, subband_coord(p0.y, nb, yob[BAND_LH]));
        spos1 = element_siz(pos1.x, subband_coord(p1.y, nb, yob[BAND_LH]));
      }
    } else if (b == BAND_LL) {
      // LL0 (index==0): use the resolution's own pos0/pos1.
      // create_resolutions already accounts for DFS (only BIDIR/VERT levels split vertically),
      // so pos0/pos1 are correct for both standard and DFS codestreams.
      spos0 = pos0;
      spos1 = pos1;
    } else {
      spos0 = element_siz(subband_coord(p0.x, nb, xob[b]), subband_coord(p0.y, nb, yob[b]));
      spos1 = element_siz(subband_coord(p1.x, nb, xob[b]), subband_coord(p1.y, nb, yob[b]));
    }

    // nominal range does not have any effect to lossless path
    nominal_range = this->child_ranges[b];

    // Compute QCD flat index for this subband.
    uint8_t qcd_idx;
    if (dfs != nullptr && index > 0) {
      // DFS: use precomputed qcd_offset[r] + local band index within this resolution.
      qcd_idx = static_cast<uint8_t>(qcd_base + i);
    } else {
      // Standard: 3*(NL-nb)+b, equivalent to 3*(r-1)+b for r > 0 (b 1-indexed).
      qcd_idx = static_cast<uint8_t>(3 * (NL - nb) + b);
    }

    if (transformation == 1) {
      // lossless
      epsilon_b = exponents[qcd_idx];
      delta     = 1.0;
    } else {
      // lossy compression (irrev97 or ATK irrev)
      assert(transformation == 0 || transformation >= 2);
      if (qstyle == 1) {
        // derived (E-5); the exponent of a finer level is smaller and must stay >= 0
        const int32_t eps = static_cast<int32_t>(exponents[0]) - NL + nb;
        if (eps < 0) {
          open_htj2k::detail::fail(
              "Derived quantization gives a subband of resolution %u the exponent %d — malformed "
              "QCD/QCC marker.",
              static_cast<unsigned>(index), static_cast<int>(eps));
        }
        epsilon_b  = static_cast<uint8_t>(eps);
        mantissa_b = mantissas[0];
      } else {
        // expounded
        assert(qstyle == 2);
        epsilon_b  = exponents[qcd_idx];
        mantissa_b = mantissas[qcd_idx];
      }
      R_b   = static_cast<uint8_t>(bitdepth + gain_b[b]);
      delta = (1.0f / (static_cast<float>(1U << epsilon_b)))
              * (1.0f + (static_cast<float>(mantissa_b)) / (static_cast<float>(1 << 11)));
      // delta, which is quantization step-size, is scaled by nominal-range of this band
      delta *= nominal_range;
    }
    // Number of magnitude bit-planes (E-2).  A decoded sample holds them below its sign
    // bit with at least one bit to spare under the lowest (the reconstruction point), and
    // the block decoders and dequantization shift by these counts: at most 30 fit.
    const int32_t num_mag_bitplanes = static_cast<int32_t>(epsilon_b) + num_guard_bits - 1;
    if (num_mag_bitplanes < 0 || num_mag_bitplanes > 30) {
      open_htj2k::detail::fail(
          "A subband of resolution %u has %d magnitude bit-planes (exponent %u, %u guard bits); "
          "0 to 30 are supported.",
          static_cast<unsigned>(index), static_cast<int>(num_mag_bitplanes),
          static_cast<unsigned>(epsilon_b), static_cast<unsigned>(num_guard_bits));
    }
    M_b = static_cast<uint8_t>(num_mag_bitplanes);
    new (&raw[i]) j2k_subband(spos0, spos1, b, transformation, R_b, epsilon_b, mantissa_b, M_b, delta,
                              nominal_range, i_samples, line_based);
    sb_guard.commit_one();
  }
  sb_guard.release();
  subbands = raw;
}

void j2k_resolution::create_precincts(element_siz log2PP, uint16_t numlayers, element_siz codeblock_size,
                                      uint8_t Cmodes, bool decoder) {
  // precinct size signalled in header
  const element_siz PP(1U << log2PP.x, 1U << log2PP.y);
  // offset of horizontal precinct index
  const uint32_t idxoff_x = (pos0.x - 0) / PP.x;
  // offset of vertical precinct index
  const uint32_t idxoff_y = (pos0.y - 0) / PP.y;

  if (!is_empty) {
    const uint32_t total = npw * nph;
    // Single allocation for all precincts (placement new) — replaces double-indirection.
    // Build into a local pointer under a guard so partial construction unwinds
    // cleanly if any j2k_precinct(...) throws; precincts stays nullptr on failure
    // and num_precincts only commits to the constructed count.
    auto *raw = static_cast<j2k_precinct *>(operator new[](sizeof(j2k_precinct) * total));
    placement_new_array_guard<j2k_precinct> guard(raw);
    for (uint32_t i = 0; i < total; i++) {
      uint32_t x, y;
      x = i % npw;
      y = i / npw;
      const element_siz prcpos0(std::max(pos0.x, 0 + PP.x * (x + idxoff_x)),
                                std::max(pos0.y, 0 + PP.y * (y + idxoff_y)));
      const element_siz prcpos1(std::min(pos1.x, 0 + PP.x * (x + 1 + idxoff_x)),
                                std::min(pos1.y, 0 + PP.y * (y + 1 + idxoff_y)));
      new (&raw[i]) j2k_precinct(index, i, prcpos0, prcpos1, subbands, numlayers, codeblock_size, Cmodes,
                                 num_bands, transform_direction, decoder);
      guard.commit_one();
    }
    guard.release();
    precincts     = raw;
    num_precincts = total;
  }
}

j2k_precinct *j2k_resolution::access_precinct(uint32_t p) {
  if (p >= npw * nph) {
    open_htj2k::detail::fail("attempt to access precinct whose index is out of the valid range.");
  }
  return &this->precincts[p];
}

j2c_packet::j2c_packet(const uint16_t l, const uint8_t r, const uint16_t c, const uint32_t p,
                       j2k_precinct *const cp, uint8_t num_bands)
    : layer(l), resolution(r), component(c), precinct(p), header(nullptr), body(nullptr) {
  // get length of the corresponding precinct
  length = cp->get_length();
  // create buffer to accommodate packet header and body
  buf        = MAKE_UNIQUE<uint8_t[]>(static_cast<size_t>(length));
  size_t pos = cp->packet_header_length;
  // copy packet header to packet buffer
  for (size_t i = 0; i < pos; ++i) {
    buf[i] = cp->packet_header[i];
  }
  // copy packet body to packet buffer
  for (uint8_t b = 0; b < num_bands; ++b) {
    j2k_precinct_subband *cpb = cp->access_pband(b);
    const uint32_t num_cblks  = cpb->num_codeblock_x * cpb->num_codeblock_y;
    for (uint32_t block_index = 0; block_index < num_cblks; ++block_index) {
      j2k_codeblock *block = cpb->access_codeblock(block_index);
      memcpy(&buf[pos], block->get_compressed_data(), sizeof(uint8_t) * block->length);
      pos += block->length;
    }
  }
}

j2k_subband *j2k_resolution::access_subband(uint8_t b) { return &this->subbands[b]; }

/********************************************************************************
 * j2k_tile_part
 *******************************************************************************/
j2k_tile_part::j2k_tile_part(uint16_t num_components) {
  tile_index      = 0;
  tile_part_index = 0;
  body            = nullptr;
  length          = 0;
  header          = MAKE_UNIQUE<j2k_tilepart_header>(num_components);
}

void j2k_tile_part::set_SOT(SOT_marker &tmpSOT) {
  this->tile_index      = tmpSOT.get_tile_index();
  this->tile_part_index = tmpSOT.get_tile_part_index();
  // this->header->SOT     = SOT_marker;
  this->header->SOT = tmpSOT;
}

int j2k_tile_part::read(j2c_src_memory &in) {
  uint32_t length_of_tilepart_markers = this->header->read(in);
  const uint32_t Psot                 = this->header->SOT.get_tile_part_length();
  const uint32_t remaining            = in.get_remaining();
  if (Psot == 0) {
    // Psot=0: tile-part extends to EOC. Scan backward to find the last
    // 0xFF 0xD9 marker; some encoders append padding bytes after EOC, so
    // don't assume it is the final 2 bytes. The scan steps by 1 byte
    // because EOC can land at any byte offset within the tile-part body
    // (e.g., when the body length is odd) — stepping by 2 misses every
    // EOC at an odd offset.  Without an EOC the codestream is cut short, and
    // the body is all the bytes there are.
    const uint8_t *p    = in.get_buf_pos();
    uint32_t eoc_offset = remaining;
    for (uint32_t i = remaining; i >= 2; --i) {
      if (p[i - 2] == 0xFF && p[i - 1] == 0xD9) {
        eoc_offset = i - 2;
        break;
      }
    }
    this->length    = eoc_offset;
    this->cut_short = (eoc_offset == remaining);
  } else {
    this->length += Psot - length_of_tilepart_markers;
    // Clamp to available data: handles truncated codestreams where the encoder
    // pre-declared a Psot larger than the bytes actually written to file.
    if (this->length > remaining) {
      this->length    = remaining;
      this->cut_short = true;
    }
  }
  this->body = in.get_buf_pos();

  try {
    in.forward_Nbytes(this->length);
  } catch (std::exception &) {
    open_htj2k::detail::fail("forward_Nbytes exceeds the size of buffer.");
  }
  return EXIT_SUCCESS;
}

uint16_t j2k_tile_part::get_tile_index() const { return tile_index; }

uint8_t j2k_tile_part::get_tile_part_index() const { return tile_part_index; }

uint32_t j2k_tile_part::get_length() const { return this->length; }

uint8_t *j2k_tile_part::get_buf() { return body; }

void j2k_tile_part::set_tile_index(uint16_t t) { tile_index = t; }
void j2k_tile_part::set_tile_part_index(uint8_t tp) { tile_part_index = tp; }

/********************************************************************************
 * j2k_tile_component
 *******************************************************************************/
j2k_tile_component::j2k_tile_component() {
  index              = 0;
  bitdepth           = 0;
  NL                 = 0;
  Cmodes             = 0;
  codeblock_size.x   = 0;
  codeblock_size.y   = 0;
  precinct_size      = {};
  transformation     = 0;
  quantization_style = 0;
  exponents          = {};
  mantissas          = {};
  num_guard_bits     = 0;
  ROIshift           = 0;
  samples            = nullptr;
  resolution         = nullptr;
  num_resolutions    = 0;
  line_dec           = nullptr;
  line_enc           = nullptr;
}

j2k_tile_component::~j2k_tile_component() {
  // Ensure aligned_mem_alloc'd sub-resources inside line_dec/line_enc (lp_tmp, hp_tmp,
  // ring buffers, row buffers) are freed even if finalize_*() was never called
  // explicitly (e.g. due to an exception during decode/encode).  Clear the
  // single-tile reuse flag so finalize_line_decode does a real teardown.
  line_dec_persistent_ = false;
  finalize_line_decode();
  // Free the encoder state without flushing it: after an exception the DWT state can
  // be half-built, and a flush there is unsafe (it divided by zero at NL = 32).
  release_line_encode();
  // Destroy resolutions (placement-new'd flat array).
  if (resolution != nullptr) {
    for (uint8_t r = 0; r < num_resolutions; ++r) {
      resolution[r].~j2k_resolution();
    }
    operator delete[](resolution);
  }
  aligned_mem_free(samples);
}

// ─────────────────────────────────────────────────────────────────────────────
// Line-based decode: init / pull / finalize
// ─────────────────────────────────────────────────────────────────────────────

void j2k_tile_component::init_line_decode(bool ring_mode) {
  // Single-tile reuse fast path: the line_dec tree built on the first frame
  // already has the right geometry — the underlying j2k_subband_row_buf
  // ring allocations, idwt_2d_state, and level contexts are all reusable.
  // All we need is to return each cursor to its pristine position.
  if (line_dec != nullptr && line_dec_persistent_) {
    reset_line_decode_cursors();
    return;
  }

  const int32_t NL_act   = static_cast<int32_t>(NL) - static_cast<int32_t>(reduce_NL);
  const int32_t cb_h_val = static_cast<int32_t>(codeblock_size.y);

  line_dec     = MAKE_UNIQUE<j2k_tcomp_line_dec>();
  auto *ld     = line_dec.get();
  ld->next_row = 0;
  // NL_active is published only after the per-level state arrays are allocated
  // (further below).  init_line_decode() can throw before then — on the DWT_VERT
  // rejection or a std::bad_alloc — and LineDecodeFinalizeGuard runs
  // finalize_line_decode() while unwinding; that drains/frees hl/lh/hh/states/ctxs
  // for every index < NL_active, so a non-zero count here would dereference the
  // still-null arrays.  make_unique value-initialised NL_active to 0.

  // Coarsest active resolution: resolution[0] (always LL0 regardless of reduce_NL).
  j2k_resolution *r0 = access_resolution(0);
  const bool use_i32_pipe = (transformation == 1);
  ld->ll0_buf.init(r0, 0, cb_h_val, ROIshift, ring_mode);
  ld->ll0_buf.dequant_i32 = use_i32_pipe;
  ld->next_row = static_cast<int32_t>(r0->get_pos0().y);

  if (NL_act == 0) {
    // Free full-tile sample buffers when ring mode is active (no IDWT needed).
    if (ring_mode) {
      if (r0->i_samples != nullptr) aligned_mem_free(r0->i_samples - DWT_LEFT_SLACK);
      r0->i_samples = nullptr;
    }
    return;  // no IDWT needed; pull directly from LL0
  }

  // Validate DWT directions before allocating any state — fail fast so partial
  // resources don't need to be unwound on error.
  for (int32_t i = 0; i < NL_act; ++i) {
    const dwt_type level_dir = access_resolution(static_cast<uint8_t>(i + 1))->transform_direction;
    if (level_dir == DWT_VERT) {
      throw std::runtime_error("Line-based streaming decode does not support DWT_VERT DFS levels.");
    }
  }

  ld->states  = MAKE_UNIQUE<idwt_2d_state[]>(static_cast<size_t>(NL_act));
  ld->ctxs    = MAKE_UNIQUE<idwt_level_src_ctx[]>(static_cast<size_t>(NL_act));
  ld->hl_bufs = MAKE_UNIQUE<j2k_subband_row_buf[]>(static_cast<size_t>(NL_act));
  ld->lh_bufs = MAKE_UNIQUE<j2k_subband_row_buf[]>(static_cast<size_t>(NL_act));
  ld->hh_bufs = MAKE_UNIQUE<j2k_subband_row_buf[]>(static_cast<size_t>(NL_act));

  // Per-level arrays now exist — safe to publish the active level count to
  // finalize_line_decode() (see the note where line_dec is created above).
  ld->NL_active = NL_act;

  // Cache raw pointers for index-by-int loops below (avoids size_t conversion warnings).
  idwt_2d_state *states        = ld->states.get();
  idwt_level_src_ctx *ctxs     = ld->ctxs.get();
  j2k_subband_row_buf *hl_bufs = ld->hl_bufs.get();
  j2k_subband_row_buf *lh_bufs = ld->lh_bufs.get();
  j2k_subband_row_buf *hh_bufs = ld->hh_bufs.get();

  // Initialise states from coarsest (i=0) to finest (i=NL_act-1).
  // resolution[i+1] corresponds to IDWT level i+1 (resolution index 1-based).
  for (int32_t i = 0; i < NL_act; ++i) {
    j2k_resolution *cr       = access_resolution(static_cast<uint8_t>(i + 1));
    const dwt_type level_dir = cr->transform_direction;

    // Initialise subband row buffers based on DWT type.
    // BIDIR: HL (0), LH (1), HH (2).  HORZ: H band in slot 0 only.  NO: no high-freq bands.
    j2k_subband *sb_HL = nullptr;
    j2k_subband *sb_LH = nullptr;
    j2k_subband *sb_HH = nullptr;

    if (level_dir == DWT_BIDIR) {
      sb_HL = cr->access_subband(0);
      sb_LH = cr->access_subband(1);
      sb_HH = cr->access_subband(2);
      hl_bufs[i].init(cr, 0, cb_h_val, ROIshift, ring_mode);
      lh_bufs[i].init(cr, 1, cb_h_val, ROIshift, ring_mode);
      hh_bufs[i].init(cr, 2, cb_h_val, ROIshift, ring_mode);
      hl_bufs[i].dequant_i32 = use_i32_pipe;
      lh_bufs[i].dequant_i32 = use_i32_pipe;
      hh_bufs[i].dequant_i32 = use_i32_pipe;
    } else if (level_dir == DWT_HORZ) {
      sb_HL = cr->access_subband(0);  // H band (horizontal high-pass)
      hl_bufs[i].init(cr, 0, cb_h_val, ROIshift, ring_mode);
      hl_bufs[i].dequant_i32 = use_i32_pipe;
      // lh_bufs[i] and hh_bufs[i] left default-constructed (no high-freq vertical bands).
    }
    // DWT_NO: no high-freq subbands at all.

    // Resolution geometry (output space of IDWT at this level).
    const int32_t u0 = static_cast<int32_t>(cr->get_pos0().x);
    const int32_t u1 = static_cast<int32_t>(cr->get_pos1().x);
    const int32_t v0 = static_cast<int32_t>(cr->get_pos0().y);
    const int32_t v1 = static_cast<int32_t>(cr->get_pos1().y);

    // LL-subband geometry for this level = resolution[i] (the child LL).
    // For i==0: child LL lives in ld->ll0_buf (resolution[0]).
    // For i>0:  child is the idwt_2d_state at level i-1.
    j2k_resolution *cr_ll = access_resolution(static_cast<uint8_t>(i));

    // lp_width = width of the child LL output = full width of resolution[i].
    const int32_t lp_width = static_cast<int32_t>(cr_ll->get_pos1().x - cr_ll->get_pos0().x);
    const int32_t hp_width =
        (sb_HL != nullptr) ? static_cast<int32_t>(sb_HL->get_pos1().x - sb_HL->get_pos0().x) : 0;
    // PSE counts for in-place horizontal filter (precomputed; indexed [u%2][eff]).
    // ATK (transformation>=2) uses same PSE lengths as rev53 (2-step filter).
    static constexpr int32_t kHPseLeft[2][2]  = {{3, 1}, {4, 2}};  // [u0%2][eff]
    static constexpr int32_t kHPseRight[2][2] = {{4, 2}, {3, 1}};  // [u1%2][eff]
    const uint8_t eff                         = (transformation < 2) ? transformation : 1;

    idwt_level_src_ctx &c = ctxs[i];
    c.v0                  = v0;
    c.u0                  = u0;
    c.u1                  = u1;
    c.transformation      = transformation;
    c.dir                 = level_dir;
    c.has_child           = (i > 0);
    c.child_state         = (i > 0) ? &states[i - 1] : nullptr;
    c.ll0_buf             = (i == 0) ? &ld->ll0_buf : nullptr;
    c.hl_buf              = (sb_HL != nullptr) ? &hl_bufs[i] : nullptr;
    c.lh_buf              = (sb_LH != nullptr) ? &lh_bufs[i] : nullptr;
    c.hh_buf              = (sb_HH != nullptr) ? &hh_bufs[i] : nullptr;
    c.lp_width            = lp_width;
    c.hp_width            = hp_width;
    c.ll_y0               = static_cast<int32_t>(cr_ll->get_pos0().y);
    c.ll0_height          = (i == 0) ? static_cast<int32_t>(cr_ll->get_pos1().y - cr_ll->get_pos0().y) : 0;
    c.hl_y0               = (sb_HL != nullptr) ? static_cast<int32_t>(sb_HL->get_pos0().y) : 0;
    c.lh_y0               = (sb_LH != nullptr) ? static_cast<int32_t>(sb_LH->get_pos0().y) : 0;
    c.hh_y0               = (sb_HH != nullptr) ? static_cast<int32_t>(sb_HH->get_pos0().y) : 0;
    c.h_pse_left          = (u1 - u0 > 1) ? kHPseLeft[u0 % 2][eff] : 0;
    c.h_pse_right         = (u1 - u0 > 1) ? kHPseRight[u1 % 2][eff] : 0;
    c.col_lo              = u0;
    c.col_hi              = u1;
    c.row_lo              = v0;
    c.row_hi              = v1;
    c.zero_rows           = 0;
    c.use_i32             = use_i32_pipe;

    // lp_tmp only needed when has_child (child state writes output into it as fallback).
    // hp_tmp eliminated: HP data is read directly from subband row buffers.
    // ext_buf eliminated: in-place horizontal IDWT uses ring buffer PSE prefix.
    c.lp_tmp = (i > 0) ? static_cast<sprec_t *>(aligned_mem_alloc(
                             sizeof(sprec_t) * static_cast<size_t>(lp_width + SIMD_PADDING), 32))
                       : nullptr;

    idwt_2d_state_init(&states[i], u0, u1, v0, v1, transformation, level_dir, idwt_level_src_fn, &ctxs[i],
                       c.use_i32);
  }

  // In ring mode: free full-tile sample buffers — ring bufs are used instead.
  // The destructors of j2k_resolution/j2k_subband call aligned_mem_free(i_samples - DWT_LEFT_SLACK);
  // with nullptr set here that becomes free(nullptr) which is a safe no-op.
  if (ring_mode) {
    const int32_t NL_all = static_cast<int32_t>(NL);
    for (int32_t lv = 0; lv <= NL_all; ++lv) {
      j2k_resolution *cr = access_resolution(static_cast<uint8_t>(lv));
      if (cr->i_samples != nullptr) aligned_mem_free(cr->i_samples - DWT_LEFT_SLACK);
      cr->i_samples = nullptr;
      for (uint8_t b = 0; b < cr->num_bands; ++b) {
        j2k_subband *sb = cr->access_subband(b);
        if (sb->orientation != BAND_LL) {
          if (sb->i_samples != nullptr) aligned_mem_free(sb->i_samples - DWT_LEFT_SLACK);
          sb->i_samples = nullptr;
        }
      }
    }
  }
}

void j2k_tile_component::set_line_decode_col_range(uint32_t col_lo, uint32_t col_hi) {
  if (line_dec == nullptr) return;
  j2k_tcomp_line_dec *ld = line_dec.get();
  // floor(n / 2) for negative n too (a window widened past the canvas origin).
  auto half_floor = [](int32_t n) { return (n >= 0) ? n / 2 : -((1 - n) / 2); };
  if (ld->NL_active <= 0) {
    // No IDWT: the rows are those of the LL subband itself.
    j2k_subband *sb    = ld->ll0_buf.sb;
    const auto x0      = static_cast<int32_t>(sb->get_pos0().x);
    const auto w       = static_cast<uint32_t>(sb->get_pos1().x - sb->get_pos0().x);
    ld->ll0_buf.set_col_window(x0 + static_cast<int32_t>(std::min(col_lo, w)),
                               x0 + static_cast<int32_t>(std::min(col_hi, w)));
    return;
  }
  idwt_2d_state *states    = ld->states.get();
  idwt_level_src_ctx *ctxs = ld->ctxs.get();
  const int32_t NL_act     = ld->NL_active;
  // Two things narrow to the window:
  //  - the code-blocks decoded: those of each subband that meet the columns the level's
  //    synthesis reads for its window.  Every in-window sample is then the same as in a
  //    full decode, whichever IDWT kernels run, so this applies on both line-decode paths.
  //    Only when every level splits the columns in two (BIDIR); a DFS decomposition with
  //    other levels decodes every code-block.
  //  - the IDWT itself (the sub-range kernels), on the persistent (single-tile reuse) line
  //    decoder only; see the declaration for why the per-frame path keeps the full-width
  //    kernels.
  bool all_bidir = true;
  for (int32_t i = 0; i < NL_act; ++i) all_bidir = all_bidir && (ctxs[i].dir == DWT_BIDIR);
  // The caller's range is relative to the tile-component origin; the IDWT
  // states work in absolute reference-grid coordinates (u0 is the origin, odd
  // or even).  Clamp to the width first so the UINT32_MAX "to the end"
  // sentinel cannot wrap negative.  Coarser levels are derived by halving and
  // widening by the 9/7 filter support (4 samples each side, a conservative
  // over-estimate that also covers 5/3 where the support is 2).
  const idwt_2d_state &fine = states[NL_act - 1];
  const uint32_t fine_w     = static_cast<uint32_t>(fine.u1 - fine.u0);
  int32_t a                 = fine.u0 + static_cast<int32_t>(std::min(col_lo, fine_w));
  int32_t b                 = fine.u0 + static_cast<int32_t>(std::min(col_hi, fine_w));
  for (int32_t i = NL_act - 1; i >= 0; --i) {
    if (all_bidir) {
      // Output column x of this level reads low-pass sample k with |x - 2k| <= 4 and
      // high-pass sample k with |x - (2k + 1)| <= 4 (9/7; 5/3 reads fewer).  The subband
      // columns [lo, hi) cover both for x in [a, b), with room to spare.
      const int32_t lo = half_floor(a - 8);
      const int32_t hi = half_floor(b + 8) + 1;
      if (ctxs[i].hl_buf != nullptr) ctxs[i].hl_buf->set_col_window(lo, hi);
      if (ctxs[i].lh_buf != nullptr) ctxs[i].lh_buf->set_col_window(lo, hi);
      if (ctxs[i].hh_buf != nullptr) ctxs[i].hh_buf->set_col_window(lo, hi);
      if (ctxs[i].ll0_buf != nullptr) ctxs[i].ll0_buf->set_col_window(lo, hi);
    }
    if (!line_dec_persistent_) {
      a = half_floor(a) - 4;
      b = half_floor(b + 1) + 4;
      continue;
    }
    idwt_2d_state_set_col_range(&states[i], a, b);
    // Mirror the same range onto the level's source ctx so the horizontal
    // IDWT producer narrows its processing window to match.  Clamp to the
    // level's [u0, u1].
    int32_t ca = a, cb = b;
    if (ca < ctxs[i].u0) ca = ctxs[i].u0;
    if (cb > ctxs[i].u1) cb = ctxs[i].u1;
    if (ca > cb) ca = cb;
    ctxs[i].col_lo = ca;
    ctxs[i].col_hi = cb;
    // Next coarser level's output feeds this level's horizontal IDWT, which
    // reads up to 4 samples beyond each output column.  In subband coords
    // (half-width) that maps to ±2 samples; we round up to 4 for safety.
    const int32_t halved_lo = (a >> 1) - 4;
    const int32_t halved_hi = ((b + 1) >> 1) + 4;
    a                       = halved_lo;
    b                       = halved_hi;
  }
}

void j2k_tile_component::set_line_decode_row_range(uint32_t row_lo, uint32_t row_hi) {
  if (line_dec == nullptr) return;
  j2k_tcomp_line_dec *ld = line_dec.get();
  if (ld->NL_active <= 0) return;
  idwt_2d_state *states    = ld->states.get();
  idwt_level_src_ctx *ctxs = ld->ctxs.get();
  const int32_t NL_act     = ld->NL_active;
  // The caller's range is relative to the tile-component origin; the IDWT
  // states work in absolute reference-grid coordinates (v0 is the origin).
  // Clamp to the height first so UINT32_MAX (the "no limit" sentinel) doesn't
  // sign-flip when widened below.
  const idwt_2d_state &fine = states[NL_act - 1];
  const uint32_t fine_h     = static_cast<uint32_t>(fine.v1 - fine.v0);
  int32_t a                 = fine.v0 + static_cast<int32_t>(std::min(row_lo, fine_h));
  int32_t b                 = fine.v0 + static_cast<int32_t>(std::min(row_hi, fine_h));
  // Initial margin for the finest level's vertical 9/7 filter support.
  // The cascade is 4 lift steps (max_dl=2 × 2 LP/HP phases) and damage from
  // a zero row propagates ±4 rows per step in the worst case, compounded by
  // the top_pse reflection range.  Vertical lifting has no row-direction
  // counterpart to idwt_1d_row_inplace_range, so the cascade needs real
  // (non-zero) source rows above and below the viewport.  Coarser levels
  // halve + re-widen.  A generous 16-row margin covers 9/7 comfortably and
  // reduces to a few per cent overhead on 4K-ish fixtures.
  a -= 16;
  b += 16;
  for (int32_t i = NL_act - 1; i >= 0; --i) {
    idwt_2d_state_set_row_range(&states[i], a, b);
    int32_t ra = a, rb = b;
    if (ra < states[i].v0) ra = states[i].v0;
    if (rb > states[i].v1) rb = states[i].v1;
    if (ra > rb) ra = rb;
    ctxs[i].row_lo          = ra;
    ctxs[i].row_hi          = rb;
    const int32_t halved_lo = (a >> 1) - 4;
    const int32_t halved_hi = ((b + 1) >> 1) + 4;
    a                       = halved_lo;
    b                       = halved_hi;
  }
}

bool j2k_tile_component::pull_line(sprec_t *out) {
  if (line_dec == nullptr) return false;
  j2k_tcomp_line_dec *ld = line_dec.get();

  if (ld->NL_active == 0) {
    // No IDWT: output directly from LL0 subband row buffer.
    j2k_subband *sb = ld->ll0_buf.sb;
    if (ld->next_row >= static_cast<int32_t>(sb->get_pos1().y)) return false;
    const sprec_t *src = ld->ll0_buf.row_ptr(ld->next_row++);
    const int32_t w    = static_cast<int32_t>(sb->get_pos1().x - sb->get_pos0().x);
    memcpy(out, src, sizeof(sprec_t) * static_cast<size_t>(w));
    return true;
  }

  return idwt_2d_state_pull_row(&ld->states.get()[ld->NL_active - 1], out);
}

sprec_t *j2k_tile_component::pull_line_ref() {
  if (line_dec == nullptr) return nullptr;
  j2k_tcomp_line_dec *ld = line_dec.get();

  if (ld->NL_active == 0) {
    j2k_subband *sb = ld->ll0_buf.sb;
    if (ld->next_row >= static_cast<int32_t>(sb->get_pos1().y)) return nullptr;
    return const_cast<sprec_t *>(ld->ll0_buf.row_ptr(ld->next_row++));
  }

  idwt_2d_state *fs = &ld->states.get()[ld->NL_active - 1];
  sprec_t *row      = idwt_2d_state_pull_row_ref(fs);
  // Windowed (sub-range) decode: the finest level's IDWT writes only the
  // [col_lo, col_hi) columns of this row (vertical lifting into the ring slot
  // for BIDIR levels, the horizontal kernel for HORZ/NO levels).  Its consumers
  // — pull_strip_into_buf and the finalize/colour loop — process the FULL row
  // width, so zero the out-of-window columns instead of leaving the recycled
  // ring slot's stale/uninitialised memory there: reading it is UB, and once
  // the reuse pool hands back a slot holding garbage the finalize float->int
  // conversion turns it into out-of-range values (and can fault) — the
  // non-deterministic crash seen only in windowed decodes.  A full-width decode
  // (col_lo == u0 && col_hi == u1) writes every column and skips this, so it
  // stays byte-identical.
  if (row != nullptr && (fs->col_lo > fs->u0 || fs->col_hi < fs->u1)) {
    const int32_t w  = fs->u1 - fs->u0;
    const int32_t lo = fs->col_lo - fs->u0;
    const int32_t hi = fs->col_hi - fs->u0;
    if (lo > 0) memset(row, 0, sizeof(sprec_t) * static_cast<size_t>(lo));
    if (hi < w) memset(row + hi, 0, sizeof(sprec_t) * static_cast<size_t>(w - hi));
  }
  return row;
}

sprec_t *j2k_tile_component::pull_strip_into_buf(uint32_t count, uint32_t stride_floats) {
  if (line_dec == nullptr) return nullptr;
  j2k_tcomp_line_dec *ld = line_dec.get();

  // Grow-on-demand: the largest strip seen over the component's lifetime
  // sets the capacity, so steady-state decode allocates once and reuses.
  const size_t needed = static_cast<size_t>(count) * static_cast<size_t>(stride_floats);
  if (needed > ld->strip_buf_floats) {
    aligned_mem_free(ld->strip_buf);
    ld->strip_buf        = static_cast<sprec_t *>(aligned_mem_alloc(needed * sizeof(sprec_t), 32));
    ld->strip_buf_floats = needed;
  }

  return pull_strip_into_buf(count, stride_floats, ld->strip_buf);
}

sprec_t *j2k_tile_component::pull_strip_into_buf(uint32_t count, uint32_t stride_floats, sprec_t *dst) {
  if (line_dec == nullptr || dst == nullptr) return nullptr;
  if (count == 0) return dst;

  for (uint32_t r = 0; r < count; ++r) {
    const sprec_t *src = pull_line_ref();
    if (src == nullptr) {
      // Component exhausted earlier than the caller expected — zero the
      // tail so the finalize inner loop does not read uninitialised memory.
      const size_t tail_rows = count - r;
      std::memset(dst + static_cast<size_t>(r) * stride_floats, 0,
                  sizeof(sprec_t) * stride_floats * tail_rows);
      break;
    }
    sprec_t *row_dst = dst + static_cast<size_t>(r) * stride_floats;
    if (transformation == 1) {
      const int32_t *ip = reinterpret_cast<const int32_t *>(src);
      for (uint32_t n = 0; n < stride_floats; ++n) row_dst[n] = static_cast<sprec_t>(ip[n]);
    } else {
      std::memcpy(row_dst, src, sizeof(sprec_t) * stride_floats);
    }
  }
  return dst;
}

void j2k_tile_component::pull_strip_advance(uint32_t count) {
  if (line_dec == nullptr || count == 0) return;
  // Skipping rows: the cascade still needs to consume one source row per call
  // to keep child-state cursors in lockstep.  pull_line_ref does that and
  // returns a (discarded) row pointer; the per-row work is dominated by
  // idwt_level_src_fn's row_lo zero-fill (cheap memset + child recurse) plus
  // the row_zero-aware vertical lifting in cascade(), both already cheap
  // for sub-row_lo rows.  We just want to skip the strip_buf memcpy that
  // pull_strip_into_buf would have done.
  for (uint32_t r = 0; r < count; ++r) (void)pull_line_ref();
}

void j2k_tile_component::finalize_line_decode() {
  if (line_dec == nullptr) return;
  j2k_tcomp_line_dec *ld = line_dec.get();

#ifdef OPENHTJ2K_THREAD
  // Drain all in-flight strip-prefetch tasks at the frame boundary.  Their
  // htj2k_decode workers read bytes borrowed directly from the codestream
  // buffer (subband_row_buf borrow path); the next reuse frame's init()
  // overwrites that same buffer, so a straggler left running across the
  // boundary would read the next frame's bytes (it once showed as corrupt
  // tiles and "cleanup pass suffix length 4095 is invalid" warnings at
  // threads >= 3, when the decoder also wrote into the buffer).  The non-reuse
  // path drains via free_resources() below, but the reuse path early-returns
  // before that, so this must run for both.  Only ll0_buf and hl_bufs are
  // initialised at every active level; lh/hh exist only for BIDIR levels
  // (mirrors the free loop below) and draining an uninitialised buf would
  // touch an indeterminate par_cnt.
  {
    j2k_subband_row_buf *hl = ld->hl_bufs.get();
    j2k_subband_row_buf *lh = ld->lh_bufs.get();
    j2k_subband_row_buf *hh = ld->hh_bufs.get();
    ld->ll0_buf.drain_prefetch();
    for (int32_t i = 0; i < ld->NL_active; ++i) {
      hl[i].drain_prefetch();
      if (access_resolution(static_cast<uint8_t>(i + 1))->transform_direction == DWT_BIDIR) {
        lh[i].drain_prefetch();
        hh[i].drain_prefetch();
      }
    }
  }
#endif

  // Single-tile reuse: skip teardown so init_line_decode on the next frame
  // can reuse every allocation.  The j2k_tile_component destructor clears
  // line_dec_persistent_ before calling us, so final cleanup still happens
  // when the tile_component itself is destroyed.
  if (line_dec_persistent_) return;

  idwt_2d_state *states        = ld->states.get();
  idwt_level_src_ctx *ctxs     = ld->ctxs.get();
  j2k_subband_row_buf *hl_bufs = ld->hl_bufs.get();
  j2k_subband_row_buf *lh_bufs = ld->lh_bufs.get();
  j2k_subband_row_buf *hh_bufs = ld->hh_bufs.get();

  const int32_t n = ld->NL_active;
  for (int32_t i = 0; i < n; ++i) {
    idwt_2d_state_free(&states[i]);
    aligned_mem_free(ctxs[i].lp_tmp);
    hl_bufs[i].free_resources();
    // lh_bufs and hh_bufs are only initialised for BIDIR levels.
    const dwt_type dir = access_resolution(static_cast<uint8_t>(i + 1))->transform_direction;
    if (dir == DWT_BIDIR) {
      lh_bufs[i].free_resources();
      hh_bufs[i].free_resources();
    }
  }
  ld->ll0_buf.free_resources();
  aligned_mem_free(ld->strip_buf);
  ld->strip_buf        = nullptr;
  ld->strip_buf_floats = 0;
  line_dec.reset();
}

// Reset every cursor in the persistent line_dec so the next decode starts
// from a clean state.  Ring buffers, prefetch buffers, scratch allocations,
// idwt_2d_state contents, and all idwt_level_src_ctx fields stay alive —
// this function only walks the subband_row_buf objects and rewinds their
// strip_y0/strip_y1/ring_y0/prefetch_y0 cursors plus par_cnt.
//
// Must be kept in sync with j2k_subband_row_buf::init — any cursor field
// init sets to a "nothing decoded yet" value must be reset here too.
void j2k_tile_component::reset_line_decode_cursors() {
  if (line_dec == nullptr) return;
  j2k_tcomp_line_dec *ld = line_dec.get();

  auto rewind = [](j2k_subband_row_buf &rb) {
    rb.strip_y0 = -1;
    rb.strip_y1 = -1;
    rb.ring_y0  = -1;
#ifdef OPENHTJ2K_THREAD
    rb.prefetch_y0 = -1;
    rb.prefetch_y1 = -1;
    // After free_resources has NOT been called, the combined allocation is
    // still live, but ring_buf may have been swapped with prefetch_buf on a
    // prefetch hit — restore the canonical layout (ring_buf = low half,
    // prefetch_buf = high half) so decode_strip writes to the expected
    // location.  combined_buf is the stable base pointer.
    if (rb.combined_buf != nullptr && rb.ring_mode) {
      const int32_t sb_w = rb.sb ? static_cast<int32_t>(rb.sb->get_pos1().x - rb.sb->get_pos0().x) : 0;
      const int32_t sb_h = rb.sb ? static_cast<int32_t>(rb.sb->get_pos1().y - rb.sb->get_pos0().y) : 0;
      if (sb_w > 0 && sb_h > 0) {
        const size_t ring_rows  = static_cast<size_t>(rb.cb_h) + 1;
        const size_t buf_floats = ring_rows * static_cast<size_t>(rb.sb->stride);
        rb.ring_buf             = rb.combined_buf;
        rb.prefetch_buf         = rb.combined_buf + buf_floats;
      }
    }
    rb.par_cnt.store(0, std::memory_order_relaxed);
    rb.par_tasks.clear();
#endif
  };

  // LL0 is always present.
  rewind(ld->ll0_buf);

  // Per active IDWT level: HL is always populated for BIDIR/HORZ; LH and HH
  // only for BIDIR levels.  Mirror the init loop's selective path so we
  // don't touch default-constructed slots for HORZ/VERT/NO levels.
  const int32_t n = ld->NL_active;
  if (n > 0) {
    j2k_subband_row_buf *hl_bufs = ld->hl_bufs.get();
    j2k_subband_row_buf *lh_bufs = ld->lh_bufs.get();
    j2k_subband_row_buf *hh_bufs = ld->hh_bufs.get();
    for (int32_t i = 0; i < n; ++i) {
      const dwt_type dir = access_resolution(static_cast<uint8_t>(i + 1))->transform_direction;
      if (dir == DWT_BIDIR) {
        rewind(hl_bufs[i]);
        rewind(lh_bufs[i]);
        rewind(hh_bufs[i]);
      } else if (dir == DWT_HORZ) {
        rewind(hl_bufs[i]);
      }
      // DWT_VERT is rejected by init_line_decode; DWT_NO has no HP bufs.
    }
    // Rewind idwt_2d_state cursors so the pull loop restarts at the top.
    idwt_2d_state *states = ld->states.get();
    for (int32_t i = 0; i < n; ++i) {
      idwt_2d_state_rewind(&states[i]);
    }
    // Restore the row and column windows to the full per-level extent so a
    // narrow window left by a prior frame doesn't persist into a wider frame
    // (or into a decode path that never sets a window, such as the direct
    // planar decode sharing this cached tile).  The caller applies this
    // frame's window after init_line_decode().
    idwt_level_src_ctx *ctxs = ld->ctxs.get();
    for (int32_t i = 0; i < n; ++i) {
      ctxs[i].row_lo    = states[i].v0;
      ctxs[i].row_hi    = states[i].v1;
      ctxs[i].zero_rows = 0;
      ctxs[i].col_lo    = ctxs[i].u0;
      ctxs[i].col_hi = ctxs[i].u1;
      idwt_2d_state_set_col_range(&states[i], states[i].u0, states[i].u1);
      hl_bufs[i].clear_col_window();
      lh_bufs[i].clear_col_window();
      hh_bufs[i].clear_col_window();
    }
  }
  ld->ll0_buf.clear_col_window();

  // next_row cursor: tied to LL0 geometry when NL_active == 0, else unused.
  j2k_resolution *r0 = access_resolution(0);
  ld->next_row       = static_cast<int32_t>(r0->get_pos0().y);
}

// ─────────────────────────────────────────────────────────────────────────────
// Line-based encode: init / push / finalize
// ─────────────────────────────────────────────────────────────────────────────

void j2k_tile_component::init_line_encode() {
  const uint8_t NL_enc = get_dwt_levels();
  if (NL_enc == 0) {
    line_enc = nullptr;
    return;
  }
  const uint8_t xform = get_transformation();

  line_enc      = MAKE_UNIQUE<j2k_tcomp_line_enc>();
  auto *le      = line_enc.get();
  le->NL_active = static_cast<int32_t>(NL_enc);
  le->states    = MAKE_UNIQUE<fdwt_2d_state[]>(NL_enc);
  le->ctxs      = MAKE_UNIQUE<fdwt_level_sink_ctx[]>(NL_enc);

  // Cache raw pointers for index-by-int loops below.
  fdwt_2d_state *states     = le->states.get();
  fdwt_level_sink_ctx *ctxs = le->ctxs.get();

  // state[i] corresponds to batch-encoder level r = i+1:
  //   input:  access_resolution(i+1)  (dimensions of cr)
  //   output: HL/LH/HH at access_resolution(i+1)
  //   LP out: access_resolution(i)    (LL0 or child state)
  for (int32_t i = 0; i < static_cast<int32_t>(NL_enc); ++i) {
    j2k_resolution *cr  = access_resolution(static_cast<uint8_t>(i + 1));
    j2k_resolution *ncr = access_resolution(static_cast<uint8_t>(i));

    const int32_t u0 = static_cast<int32_t>(cr->get_pos0().x);
    const int32_t u1 = static_cast<int32_t>(cr->get_pos1().x);
    const int32_t v0 = static_cast<int32_t>(cr->get_pos0().y);
    const int32_t v1 = static_cast<int32_t>(cr->get_pos1().y);

    // A level of an arbitrary decomposition (ISO/IEC 15444-2, Annex F) that transforms
    // horizontally only has one band, HX, in place of HL, LH and HH.  The encoder writes such
    // levels and two-dimensional ones; DWT_VERT and DWT_NO levels are refused before this.
    const dwt_type dir = cr->transform_direction;
    if (dir != DWT_BIDIR && dir != DWT_HORZ) {
      open_htj2k::detail::fail(
          "the encoder transforms decomposition levels in both directions or "
          "horizontally only.");
    }
    const bool horz = (dir == DWT_HORZ);
    j2k_subband *HL = cr->access_subband(0);
    j2k_subband *LH = horz ? nullptr : cr->access_subband(1);
    j2k_subband *HH = horz ? nullptr : cr->access_subband(2);

    auto *cx      = &ctxs[i];
    cx->u0        = u0;
    cx->row_shift = horz ? 0 : 1;
    cx->lp_width = static_cast<int32_t>(ncr->get_pos1().x - ncr->get_pos0().x);
    cx->hp_width = static_cast<int32_t>(HL->get_pos1().x - HL->get_pos0().x);

    // A band of a small image can have no columns (lp_width or hp_width 0): keep
    // the scratch rows non-empty, as zero-size allocations are
    // implementation-defined.
    cx->lp_tmp = static_cast<sprec_t *>(aligned_mem_alloc(
        sizeof(sprec_t) * round_up(static_cast<uint32_t>(std::max(cx->lp_width, 1)), 32U), 32));
    cx->hp_tmp = static_cast<sprec_t *>(aligned_mem_alloc(
        sizeof(sprec_t) * round_up(static_cast<uint32_t>(std::max(cx->hp_width, 1)), 32U), 32));

    cx->hl_samples = HL->i_samples;
    cx->hl_stride  = HL->stride;
    cx->hl_y0      = static_cast<int32_t>(HL->get_pos0().y);
    cx->hl_h       = static_cast<int32_t>(HL->get_pos1().y - HL->get_pos0().y);

    if (!horz) {
      cx->lh_samples = LH->i_samples;
      cx->lh_stride  = LH->stride;
      cx->lh_y0      = static_cast<int32_t>(LH->get_pos0().y);
      cx->lh_h       = static_cast<int32_t>(LH->get_pos1().y - LH->get_pos0().y);

      cx->hh_samples = HH->i_samples;
      cx->hh_stride  = HH->stride;
      cx->hh_y0      = static_cast<int32_t>(HH->get_pos0().y);
    } else {
      cx->lh_samples = cx->hh_samples = nullptr;
      cx->lh_stride = cx->hh_stride = 0;
      cx->lh_y0 = cx->lh_h = cx->hh_y0 = 0;
    }

    cx->has_child   = (i > 0);
    cx->child_state = (i > 0) ? &states[i - 1] : nullptr;

    cx->ll0_samples = ncr->i_samples;
    cx->ll0_stride  = ncr->stride;
    cx->ll0_y0      = static_cast<int32_t>(ncr->get_pos0().y);

    // use_i32 stays false at init.  The overlap setup in
    // encode_line_based_stream flips it to true (per state + ctx) for
    // reversible 5/3 components, which is the only place where i_samples-as-
    // float consumers (t1_encode on subbands) are bypassed via sink_quantize.
    fdwt_2d_state_init(&states[i], u0, u1, v0, v1, xform, /*use_i32=*/false, fdwt_level_sink_fn, cx);
    states[i].horz_only = horz;
    // Opt in to the planar horizontal fast path (taken only where the state
    // allocated plane scratch: 9/7 float or rev53 int32, even u0,
    // full-warmup width).
    states[i].put_planes = fdwt_level_sink_planes_fn;
  }
}

void j2k_tile_component::push_line_enc(const sprec_t *in) {
  if (!line_enc) return;
  auto *le              = line_enc.get();
  fdwt_2d_state *finest = &le->states.get()[le->NL_active - 1];

  if (finest->use_i32) {
    // Convert float row → int32 once; downstream FDWT (vertical lifting + horiz
    // filter + sink deinterleave + sink_quantize) all stays in int32, skipping
    // the per-sample cvttps/mul_ps that the float path requires.
    const int32_t w = finest->u1 - finest->u0;
    if (le->push_scratch_cap < w) {
      aligned_mem_free(le->push_scratch_i32);
      le->push_scratch_i32 = static_cast<int32_t *>(aligned_mem_alloc(
          sizeof(int32_t) * static_cast<size_t>(round_up(static_cast<uint32_t>(w), 32U)), 32));
      le->push_scratch_cap = w;
    }
    int32_t *dst = le->push_scratch_i32;
    int32_t i    = 0;
#if defined(__AVX2__)
    for (; i + 7 < w; i += 8) {
      __m256i v = _mm256_cvttps_epi32(_mm256_loadu_ps(in + i));
      _mm256_storeu_si256((__m256i *)(dst + i), v);
    }
#endif
    for (; i < w; ++i) dst[i] = static_cast<int32_t>(in[i]);
    fdwt_2d_state_push_row(finest, reinterpret_cast<const sprec_t *>(dst));
    return;
  }

  fdwt_2d_state_push_row(finest, in);
}

void j2k_tile_component::push_line_enc_i32(const int32_t *in) {
  if (!line_enc) return;
  auto *le              = line_enc.get();
  fdwt_2d_state *finest = &le->states.get()[le->NL_active - 1];

  if (finest->use_i32) {
    // FDWT ring expects int32 bytes; push_row's memcpy is byte-agnostic so we
    // hand the int32 source through reinterpret_cast (avoids the float↔int
    // round-trip the float entry would otherwise do).
    fdwt_2d_state_push_row(finest, reinterpret_cast<const sprec_t *>(in));
    return;
  }

  // Float pipeline still active for this component (irreversible / non-overlap):
  // promote int32 row to float once into push_scratch, then push.
  const int32_t w = finest->u1 - finest->u0;
  if (le->push_scratch_cap < w) {
    aligned_mem_free(le->push_scratch_i32);
    le->push_scratch_i32 = static_cast<int32_t *>(aligned_mem_alloc(
        sizeof(int32_t) * static_cast<size_t>(round_up(static_cast<uint32_t>(w), 32U)), 32));
    le->push_scratch_cap = w;
  }
  sprec_t *dst = reinterpret_cast<sprec_t *>(le->push_scratch_i32);  // same buffer, used as float scratch
  int32_t i    = 0;
#if defined(__AVX2__)
  for (; i + 7 < w; i += 8) {
    __m256 v = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *)(in + i)));
    _mm256_storeu_ps(dst + i, v);
  }
#endif
  for (; i < w; ++i) dst[i] = static_cast<sprec_t>(in[i]);
  fdwt_2d_state_push_row(finest, dst);
}

void j2k_tile_component::finalize_line_encode() {
  if (!line_enc) return;
  auto *le = line_enc.get();

  fdwt_2d_state *states = le->states.get();

  // Flush from finest to coarsest: each flush may push LP rows into the next
  // coarser state, which in turn needs its own flush to drain remaining rows.
  for (int32_t i = le->NL_active - 1; i >= 0; --i) {
    fdwt_2d_state_flush(&states[i]);
  }
  release_line_encode();
}

void j2k_tile_component::release_line_encode() {
  if (!line_enc) return;
  auto *le = line_enc.get();

  fdwt_2d_state *states     = le->states.get();
  fdwt_level_sink_ctx *ctxs = le->ctxs.get();
  for (int32_t i = 0; i < le->NL_active; ++i) {
    if (states != nullptr) fdwt_2d_state_free(&states[i]);
    if (ctxs != nullptr) {
      aligned_mem_free(ctxs[i].lp_tmp);
      aligned_mem_free(ctxs[i].hp_tmp);
    }
  }
  aligned_mem_free(le->push_scratch_i32);
  line_enc.reset();
}

// Most quantization step sizes a component can use: one for the LL subband and three for
// each of at most 32 decomposition levels (a DFS level uses three or fewer).
constexpr uint16_t kMaxStepSizes = 3 * 32 + 1;

// Checks the quantization and region-of-interest parameters that apply to tile-component
// `c` (from QCD/QCC, RGN and, for the level count, COD/COC, in the main and tile-part
// headers) against what j2k_resolution::create_subbands() and the code-block decoders
// read, so that a marker which is malformed for this component is rejected instead of
// being read past its end.
static void validate_component_quantization(uint16_t c, uint8_t NL, uint8_t transformation, uint8_t qstyle,
                                            const std::vector<uint8_t> &exponents, uint8_t num_guard_bits,
                                            uint8_t ROIshift, const DFS_marker *dfs) {
  // create_subbands() reads entry 0 for the LL subband and, for resolution r > 0, entry
  // 3 (r - 1) + b for subband b = 1..3, or with DFS qcd_offset[r] + i for the i-th of
  // the subbands that level has.
  size_t needed = 1;
  for (uint8_t r = 1; r <= NL; ++r) {
    size_t end;
    if (dfs != nullptr) {
      const dwt_type dir  = dfs->get_dwt_type(static_cast<uint8_t>(NL - r + 1));
      const size_t nbands = (dir == DWT_BIDIR) ? 3 : (dir == DWT_NO) ? 0 : 1;
      end                 = dfs->qcd_offset[r] + nbands;
    } else {
      end = 3U * r + 1U;
    }
    needed = std::max(needed, end);
  }
  // With the derived style an irreversible transform reads only entry 0; a reversible
  // one reads an exponent per subband whatever the style.
  if (transformation != 1 && qstyle == 1) needed = 1;
  if (exponents.size() < needed) {
    open_htj2k::detail::fail(
        "component %u needs %zu quantization step sizes for %u decomposition levels, but its QCD/QCC "
        "marker has %zu.",
        static_cast<unsigned>(c), needed, static_cast<unsigned>(NL), exponents.size());
  }
  // Every transform other than the reversible 5/3 (including an ATK kernel) is
  // dequantized with a step size, whose mantissa style 0 (no quantization) does not carry.
  if (transformation != 1 && qstyle == 0) {
    open_htj2k::detail::fail(
        "component %u: quantization style 0 (no quantization) with a wavelet transform other than "
        "the reversible 5/3 is not supported.",
        static_cast<unsigned>(c));
  }
  // A code-block sample holds M_b = exponent + guard bits - 1 magnitude bit-planes (Eq.
  // E-2) below bit 31; a region-of-interest shift adds ROIshift more, which must fit too.
  if (ROIshift != 0) {
    uint8_t max_exponent = 0;
    for (size_t i = 0; i < needed; ++i) max_exponent = std::max(max_exponent, exponents[i]);
    const int32_t max_Mb = static_cast<int32_t>(max_exponent) + num_guard_bits - 1;
    if (max_Mb + ROIshift > 31) {
      open_htj2k::detail::fail(
          "component %u: region-of-interest shift %u on top of %d magnitude bit-planes exceeds the 31 "
          "bits of a sample: not supported.",
          static_cast<unsigned>(c), static_cast<unsigned>(ROIshift), max_Mb);
    }
  }
}

// The COC, QCC or RGN marker of a header that applies to component c: the last one, should
// there be several.
template <class M>
static M *marker_for_component(const std::vector<std::unique_ptr<M>> &markers, uint16_t c) {
  M *found = nullptr;
  for (const auto &m : markers)
    if (m->get_component_index() == c) found = m.get();
  return found;
}

void j2k_tile_component::init(j2k_main_header *hdr, j2k_tilepart_header *tphdr, j2k_tile_base *tile,
                              uint16_t c, std::vector<int32_t *> img, bool lb_enc) {
  index = c;
  // copy both coding and quantization styles from COD or tile-part COD
  NL                 = tile->NL;
  reduce_NL          = tile->reduce_NL;
  codeblock_size     = tile->codeblock_size;
  Cmodes             = tile->Cmodes;
  transformation     = tile->transformation;
  precinct_size      = tile->precinct_size;
  quantization_style = tile->quantization_style;
  exponents          = tile->exponents;
  mantissas          = tile->mantissas;
  num_guard_bits     = tile->num_guard_bits;

  // set bitdepth from main header
  bitdepth = hdr->SIZ->get_bitdepth(c);
  element_siz subsampling;
  hdr->SIZ->get_subsampling_factor(subsampling, c);

  pos0.x = ceil_int(tile->pos0.x, subsampling.x);
  pos0.y = ceil_int(tile->pos0.y, subsampling.y);
  pos1.x = ceil_int(tile->pos1.x, subsampling.x);
  pos1.y = ceil_int(tile->pos1.y, subsampling.y);

  // Parameters a marker of this component overrides; init() may run again on a reused tile.
  dfs_index = 0;
  dfs_info  = nullptr;
  atk_info  = nullptr;
  ROIshift  = 0;

  // The tile's values, copied above, come from the tile-part COD if there is one and from
  // the main COD otherwise.  The order of precedence is tile-part COC > tile-part COD >
  // main COC > main COD (ISO/IEC 15444-1, A.6.1 and A.6.2): a main-header COC does not
  // apply to a tile whose header has a COD.
  COC_marker *coc = marker_for_component(tphdr->COC, c);
  if (coc == nullptr && tphdr->COD == nullptr) coc = marker_for_component(hdr->COC, c);
  if (coc != nullptr) setCOCparams(coc);

  // Likewise tile-part QCC > tile-part QCD > main QCC > main QCD (A.6.4 and A.6.5).
  QCC_marker *qcc = marker_for_component(tphdr->QCC, c);
  if (qcc == nullptr && tphdr->QCD == nullptr) qcc = marker_for_component(hdr->QCC, c);
  if (qcc != nullptr) setQCCparams(qcc);

  // A tile-part RGN for this component overrides the main-header one (A.6.3).
  RGN_marker *rgn = marker_for_component(tphdr->RGN, c);
  if (rgn == nullptr) rgn = marker_for_component(hdr->RGN, c);
  if (rgn != nullptr) setRGNparams(rgn);

  // We consider "-reduce" parameter value to determine necessary buffer size.
  const uint32_t aligned_stride =
      round_up((ceil_int(pos1.x, 1U << tile->reduce_NL) - ceil_int(pos0.x, 1U << tile->reduce_NL)), 32U);
  const auto height = static_cast<uint32_t>(ceil_int(pos1.y, 1U << tile->reduce_NL)
                                            - ceil_int(pos0.y, 1U << tile->reduce_NL));

  element_siz Osiz;
  hdr->SIZ->get_image_origin(Osiz);
  // The input planes start at the component's own image origin, ceil(XOsiz / XRsiz) and
  // ceil(YOsiz / YRsiz).
  Osiz.x = ceil_int(Osiz.x, subsampling.x);
  Osiz.y = ceil_int(Osiz.y, subsampling.y);
  // create tile samples, only for encoding;
  if (!img.empty()) {
    // A subsampled component can have no samples in a tile (or at all): nothing to copy.
    const auto width = static_cast<uint32_t>(pos1.x - pos0.x);
    // stride may differ from width with non-zero origin
    const uint32_t stride = hdr->SIZ->get_component_stride(this->index);
    if (lb_enc) {
      // In line-based encode mode, skip the full W×H int32 copy.
      // Store the raw input pointer; DC offset is applied row-by-row during encode.
      lb_src_ptr    = img[this->index] + static_cast<size_t>(pos0.y - Osiz.y) * stride + (pos0.x - Osiz.x);
      lb_src_stride = stride;
    } else {
      const uint32_t num_bufsamples = aligned_stride * height;
      samples = static_cast<int32_t *>(aligned_mem_alloc(sizeof(int32_t) * num_bufsamples, 32));
      if (width > 0 && height > 0) {
        int32_t *src = img[this->index] + static_cast<size_t>(pos0.y - Osiz.y) * stride + (pos0.x - Osiz.x);
        int32_t *dst = samples;
        for (uint32_t i = 0; i < height; ++i) {
          memcpy(dst, src, sizeof(int32_t) * width);
          src += stride;
          dst += aligned_stride;
        }
      }
    }
  }
  lb_enc_mode = lb_enc;

  // Resolve DFS and ATK marker pointers for this component.
  if (dfs_index != 0) {
    dfs_info = hdr->get_dfs_marker(dfs_index);
  }
  if (transformation >= 2) {
    atk_info = hdr->get_atk_marker(transformation);
  }
  validate_component_quantization(c, NL, transformation, quantization_style, exponents, num_guard_bits,
                                  ROIshift, dfs_info);
}

void j2k_tile_component::setCOCparams(COC_marker *COC) {
  // coding style related properties
  // When DFS is active, SPcoc[0] encodes the DFS index, not the level count.
  // Keep NL from COD in that case.
  if (!COC->is_dfs_defined()) {
    NL = COC->get_dwt_levels();
  } else {
    dfs_index = COC->get_dfs_index();
  }
  COC->get_codeblock_size(codeblock_size);
  Cmodes         = COC->get_Cmodes();
  transformation = COC->get_transformation();
  precinct_size.clear();
  precinct_size.reserve(NL + 1U);
  element_siz tmp;
  for (uint8_t r = 0; r <= NL; r++) {
    COC->get_precinct_size(tmp, r);
    precinct_size.emplace_back(tmp);
  }
}

void j2k_tile_component::setQCCparams(QCC_marker *QCC) {
  quantization_style = QCC->get_quantization_style();
  exponents.clear();
  mantissas.clear();
  if (quantization_style != 1) {
    // lossless or lossy expounded.  Keep every step size the marker carries, up to the
    // most any component can use; validate_component_quantization() checks that this
    // component has as many as its decomposition levels need.
    const uint8_t actual = static_cast<uint8_t>(std::min<uint16_t>(kMaxStepSizes, QCC->get_num_entries()));
    for (uint8_t nb = 0; nb < actual; nb++) {
      exponents.push_back(QCC->get_exponents(nb));
      if (quantization_style == 2) {
        // lossy expounded
        mantissas.push_back(QCC->get_mantissas(nb));
      }
    }
  } else {
    // lossy derived
    exponents.push_back(QCC->get_exponents(0));
    mantissas.push_back(QCC->get_mantissas(0));
  }
  num_guard_bits = QCC->get_number_of_guardbits();
}

void j2k_tile_component::setRGNparams(RGN_marker *RGN) { this->ROIshift = RGN->get_ROIshift(); }

int32_t *j2k_tile_component::get_sample_address(uint32_t x, uint32_t y) {
  return this->samples + x + y * (this->pos1.x - this->pos0.x);
}

uint8_t j2k_tile_component::get_dwt_levels() { return this->NL; }

uint8_t j2k_tile_component::get_transformation() { return this->transformation; }

uint8_t j2k_tile_component::get_Cmodes() const { return this->Cmodes; }

uint8_t j2k_tile_component::get_bitdepth() const { return this->bitdepth; }

element_siz j2k_tile_component::get_precinct_size(uint8_t r) { return this->precinct_size[r]; }

element_siz j2k_tile_component::get_codeblock_size() { return this->codeblock_size; }

uint8_t j2k_tile_component::get_ROIshift() const { return this->ROIshift; }

j2k_resolution *j2k_tile_component::access_resolution(uint8_t r) { return &this->resolution[r]; }

void j2k_tile_component::create_resolutions(uint16_t numlayers, bool line_based, bool enc_lb,
                                            bool decoder) {
  const uint8_t total_res = static_cast<uint8_t>(NL + 1U);
  // Single allocation for all j2k_resolution objects (placement new) — replaces double-indirection.
  // Build into a local pointer under a guard so that if any j2k_resolution(...)
  // placement-new throws partway through the loop, the previously-constructed
  // resolutions are destroyed and the raw storage is freed.  num_resolutions
  // commits to the full count only on success.
  //
  // NOTE: methods called after each placement-new (set_nominal_ranges,
  // create_subbands, create_precincts) are individually exception-safe via their
  // own guards, so if one of them throws the resolution at index r is left
  // in a partially-initialized state and its destructor (run during this
  // function's unwind via the guard) will correctly clean up whatever
  // sub-resources WERE constructed.  On an exception the thread-pool dispatch
  // path below waits for the create_precincts tasks already queued before the
  // guard frees the resolutions they work on.
  auto *raw = static_cast<j2k_resolution *>(operator new[](sizeof(j2k_resolution) * total_res));
  placement_new_array_guard<j2k_resolution> res_guard(raw);

  // Indexed by resolution 0..NL, NL <= 32; nshift is also read at r + 1 for r = NL.
  float tmp_ranges[4]       = {1.0, 1.0, 1.0, 1.0};
  float child_ranges[33][4] = {{0}};
  float normalization       = 1.0;
  uint8_t normalizing_shift = 0;
  uint8_t nb, r, b;
  uint8_t nshift[34] = {0};
  uint32_t dx, dy;
  element_siz log2PP, PP, respos0, respos1;
  for (r = static_cast<uint8_t>(NL - reduce_NL); r > 0; --r) {
    if (dfs_info != nullptr) {
      dx = dfs_info->hor_depth[NL - r];
      dy = dfs_info->ver_depth[NL - r];
    } else {
      dx = dy = static_cast<uint32_t>(NL - r);
    }
    respos0.x          = ceil_div_pow2(pos0.x, dx);
    respos0.y          = ceil_div_pow2(pos0.y, dy);
    respos1.x          = ceil_div_pow2(pos1.x, dx);
    respos1.y          = ceil_div_pow2(pos1.y, dy);
    nb                 = static_cast<uint8_t>(NL - r + 1);
    const dwt_type dir = (dfs_info != nullptr) ? dfs_info->get_dwt_type(nb) : DWT_BIDIR;
    const float K =
        (transformation >= 2 && atk_info != nullptr) ? atk_info->get_Katk() : 1.230174104914001F;
    find_child_ranges(tmp_ranges, normalizing_shift, normalization, nb, respos0.x, respos1.x, respos0.y,
                      respos1.y, dir, K);
    nshift[r] = normalizing_shift;
    for (b = 0; b < 4; ++b) {
      child_ranges[r][b] = tmp_ranges[b];
    }
  }
  nshift[0]          = 0;
  child_ranges[0][0] = tmp_ranges[0];

  // The streaming encoder's strip pipeline (encode_line_based_stream) codes the HL, LH
  // and HH bands of each resolution above the lowest in strips of one code-block row,
  // counted from the bands' first row.  That needs the resolution to be non-empty and to
  // start on an even row (HL and LH then start on the same row), and the code-block rows
  // to start at the bands' first row, unless the bands lie within one code-block row.
  // Otherwise the encoder writes the subbands to their sample buffers, which must then
  // exist.
  bool strips_fit = (dfs_info == nullptr);
  for (r = 1; r <= NL && strips_fit; ++r) {
    const uint32_t y0 = ceil_div_pow2(pos0.y, static_cast<uint32_t>(NL - r));
    const uint32_t y1 = ceil_div_pow2(pos1.y, static_cast<uint32_t>(NL - r));
    log2PP            = get_precinct_size(r);
    // Code-blocks do not cross precincts: their height is at most half a precinct's.
    const uint32_t cb_h =
        (log2PP.y >= 1) ? std::min(codeblock_size.y, 1U << (log2PP.y - 1)) : codeblock_size.y;
    const uint32_t b0 = y0 / 2;        // first row of HL, LH and HH
    const uint32_t b1 = (y1 + 1) / 2;  // end of HL; LH and HH end no later
    if ((y0 & 1) != 0 || y1 <= y0 || (b0 % cb_h != 0 && b0 / cb_h != (b1 - 1) / cb_h)) strips_fit = false;
  }
  enc_no_subband_buffers = enc_lb && strips_fit && NL > 0;

#ifdef OPENHTJ2K_THREAD
  auto pool = ThreadPool::get();
  std::vector<std::future<int>> results;
  // Declared after res_guard, so on an exception it runs first: the create_precincts
  // tasks already queued must finish before the guard frees the resolutions they build.
  struct wait_for_tasks {
    std::vector<std::future<int>> &tasks;
    ~wait_for_tasks() {
      for (auto &task : tasks) {
        if (task.valid()) task.wait();
      }
    }
  } drain_on_unwind{results};
#endif
  for (r = 0; r <= NL; r++) {
    if (dfs_info != nullptr) {
      dx = dfs_info->hor_depth[NL - r];
      dy = dfs_info->ver_depth[NL - r];
    } else {
      dx = dy = static_cast<uint32_t>(NL - r);
    }
    respos0.x          = ceil_div_pow2(pos0.x, dx);
    respos0.y          = ceil_div_pow2(pos0.y, dy);
    respos1.x          = ceil_div_pow2(pos1.x, dx);
    respos1.y          = ceil_div_pow2(pos1.y, dy);
    log2PP             = get_precinct_size(r);
    PP.x               = 1U << log2PP.x;
    PP.y               = 1U << log2PP.y;
    const uint32_t npw = (respos1.x > respos0.x) ? ceil_int(respos1.x, PP.x) - respos0.x / PP.x : 0;
    const uint32_t nph = (respos1.y > respos0.y) ? ceil_int(respos1.y, PP.y) - respos0.y / PP.y : 0;

    // Determine DFS type and band count for this resolution.
    dwt_type dir   = DWT_BIDIR;
    uint8_t dfs_nb = 0;  // 0 = use default (1 for r=0, 3 otherwise)
    if (dfs_info != nullptr && r > 0) {
      const uint8_t dfs_lev = static_cast<uint8_t>(NL - r + 1);  // 1=finest, NL=coarsest
      dir                   = dfs_info->get_dwt_type(dfs_lev);
      dfs_nb                = dfs_info->get_num_bands(r, NL);
    } else if (r == 0) {
      dfs_nb = 1;
    }

    const bool skip_alloc = line_based || (enc_no_subband_buffers && r > 0);
    new (&raw[r]) j2k_resolution(r, respos0, respos1, npw, nph, skip_alloc, dfs_nb, dir);
    res_guard.commit_one();
    raw[r].set_nominal_ranges(child_ranges[r]);
    raw[r].normalizing_downshift = nshift[r];
    raw[r].normalizing_upshift   = nshift[r + 1];
    raw[r].create_subbands(this->pos0, this->pos1, this->NL, this->transformation, this->exponents,
                           this->mantissas, this->num_guard_bits, this->quantization_style, this->bitdepth,
                           skip_alloc, this->dfs_info);
#ifdef OPENHTJ2K_THREAD
    if (pool && pool->num_threads() > 1) {
      results.emplace_back(pool->enqueue([r, raw, numlayers, decoder, this] {
        raw[r].create_precincts(precinct_size[r], numlayers, codeblock_size, Cmodes, decoder);
        return 0;
      }));
    } else {
      raw[r].create_precincts(precinct_size[r], numlayers, codeblock_size, Cmodes, decoder);
    }
#else
    raw[r].create_precincts(precinct_size[r], numlayers, codeblock_size, Cmodes, decoder);
#endif
  }
#ifdef OPENHTJ2K_THREAD
  for (auto &result : results) {
    (void)result.get();
  }
#endif
  res_guard.release();
  resolution      = raw;
  num_resolutions = total_res;
  built_cb_size   = codeblock_size;
  built_Cmodes    = Cmodes;
}

// Input samples to Q(FRACBITS) for an irreversible transform: (x - DC) * 2^shiftup with
// shiftup = FRACBITS - bit depth.  Up to 13 bits that is an exact int32 left shift with
// dco already scaled by 2^shiftup; above 13 bits (shiftup < 0) the scale is applied in
// float so that no input bits are lost, and dco is in the input domain
// (j2k_tile_component::perform_dc_offset).  A reversible transform has shiftup 0.
static inline float dc_shift_scale(int32_t shiftup) { return std::ldexp(1.0f, std::min(shiftup, 0)); }

static inline void dc_shift_row_f(const int32_t *sp, sprec_t *dp, uint32_t w, int32_t shiftup,
                                  int32_t dco) {
  if (shiftup >= 0) {
    for (uint32_t x = 0; x < w; ++x) dp[x] = static_cast<sprec_t>(shl_i32(sp[x], shiftup) - dco);
  } else {
    const float scale = dc_shift_scale(shiftup);
    for (uint32_t x = 0; x < w; ++x) dp[x] = static_cast<sprec_t>(sp[x] - dco) * scale;
  }
}

static inline void scale_row_f(sprec_t *p, uint32_t w, float scale) {
  for (uint32_t x = 0; x < w; ++x) p[x] *= scale;
}

void j2k_tile_component::perform_dc_offset(const uint8_t transformation, const bool is_signed) {
  const int32_t shiftup = (transformation == 1) ? 0 : FRACBITS - this->bitdepth;
  // DC offset for signed input shall be 0.  It is subtracted in the domain where the
  // integer arithmetic happens: after the left shift up to FRACBITS bits; in the input
  // domain above (shiftup < 0), where the 2^shiftup scale is applied in float when the
  // rows are converted (dc_shift_row_f, dc_shift_scale) so that no input bits are lost.
  const int32_t DC_OFFSET = (is_signed) ? 0 : 1 << (this->bitdepth - 1 + std::max(shiftup, 0));
  lb_dc_offset            = DC_OFFSET;
  lb_dc_shiftup           = shiftup;

  // In LB encode mode (lb_enc_mode), samples was not allocated: the parameters above
  // are applied row-by-row during encode_line_based_stream().
  if (lb_enc_mode) return;

  const int32_t stride = round_up(static_cast<int32_t>(this->pos1.x - this->pos0.x), 32);
  const int32_t width  = static_cast<int32_t>(this->pos1.x - this->pos0.x);
  const int32_t height = static_cast<int32_t>(this->pos1.y - this->pos0.y);
  int32_t *src         = this->samples;
  if (shiftup < 0) {
    // Above FRACBITS bits: DC offset only.  rgb_to_ycbcr() and encode_line_based()
    // scale the float conversion by 2^shiftup.
    for (int32_t y = 0; y < height; ++y) {
      int32_t *sp = src + y * stride;
      for (int32_t i = 0; i < width; ++i) sp[i] -= DC_OFFSET;
    }
    return;
  }
#if defined(OPENHTJ2K_ENABLE_WASM_SIMD)
  {
    const v128_t vdoff = wasm_i32x4_splat(DC_OFFSET);
    for (int32_t y = 0; y < height; ++y) {
      int32_t *sp = src + y * stride;
      int32_t len = width;
      for (int32_t i = 0; i < round_down(len, 8); i += 8) {
        v128_t v0 = wasm_v128_load(sp + i);
        v128_t v1 = wasm_v128_load(sp + i + 4);
        wasm_v128_store(sp + i, wasm_i32x4_sub(wasm_i32x4_shl(v0, shiftup), vdoff));
        wasm_v128_store(sp + i + 4, wasm_i32x4_sub(wasm_i32x4_shl(v1, shiftup), vdoff));
      }
      for (int32_t i = round_down(len, 8); i < len; ++i) {
        sp[i] = shl_i32(sp[i], shiftup);
        sp[i] -= DC_OFFSET;
      }
    }
  }
#elif defined(OPENHTJ2K_ENABLE_ARM_NEON)
  const int32x4_t doff     = vdupq_n_s32(DC_OFFSET);
  const int32x4_t vshiftup = vdupq_n_s32(shiftup);
  for (int32_t y = 0; y < height; ++y) {
    int32_t *sp = src + y * stride;
    int32_t len = width;
    for (int32_t i = 0; i < round_down(len, 8); i += 8) {
      int32x4_t v0 = vld1q_s32(sp + i);
      int32x4_t v1 = vld1q_s32(sp + i + 4);
      vst1q_s32(sp + i, vsubq_s32(vshlq_s32(v0, vshiftup), doff));
      vst1q_s32(sp + i + 4, vsubq_s32(vshlq_s32(v1, vshiftup), doff));
    }
    for (int32_t i = round_down(len, 8); i < len; ++i) {
      sp[i] = shl_i32(sp[i], shiftup);
      sp[i] -= DC_OFFSET;
    }
  }
#elif defined(OPENHTJ2K_TRY_AVX2) && defined(__AVX2__)
  const __m256i doff = _mm256_set1_epi32(DC_OFFSET);
  for (int32_t y = 0; y < height; ++y) {
    int32_t *sp = src + y * stride;
    int32_t len = width;
    for (int32_t i = 0; i < round_down(len, 8); i += 8) {
      __m256i v            = *(__m256i *)(sp + i);
      *(__m256i *)(sp + i) = _mm256_sub_epi32(_mm256_slli_epi32(v, shiftup), doff);
    }
    for (int32_t i = round_down(len, 8); i < len; ++i) {
      sp[i] = shl_i32(sp[i], shiftup);
      sp[i] -= DC_OFFSET;
    }
  }
#else
  for (int32_t y = 0; y < height; ++y) {
    int32_t *sp = src + y * stride;
    for (int32_t i = 0; i < width; ++i) {
      sp[i] = shl_i32(sp[i], shiftup);
      sp[i] -= DC_OFFSET;
    }
  }
#endif
}

/********************************************************************************
 * j2k_tile
 *******************************************************************************/
// -- Decoder memory budget ---------------------------------------------------------
// The decoder sizes its tile, precinct and code-block state by header values, which a
// codestream of a few bytes can set to describe a huge or finely divided image: one
// precinct per 2 x 2 samples, 4 x 4 code-blocks, thousands of components or tiles.  It
// keeps the state it holds at a time (the tile-components of every tile the tile-part
// headers set up, and the resolutions, precincts and code-blocks of the tile being
// decoded), and separately the line buffers of that tile, under the largest of
//  - kBudgetFloor bytes, so that any image of moderate size decodes;
//  - kBudgetPerByte bytes per codestream byte, which a codestream whose packets carry
//    data stays under (each packet takes at least a byte, and a code-block with data
//    several); and
//  - kBudgetPerSample bytes per image sample (all components at full resolution), the
//    size of an 8- or 16-bit copy of the image, for large images with sparse data.
// Precinct-subbands whose packets carry nothing build no code-blocks
// (j2k_precinct_subband::build_codeblocks()), so codestreams of empty precincts stay far
// below it.  What exceeds it is rejected as not supported: in practice, code-blocks
// smaller than 16 x 16 (about 300 bytes of state each) at low bit rates in large images,
// and degenerate headers (millions of precincts, or tiles times components in the
// millions, from a small codestream).
constexpr uint64_t kBudgetFloor     = uint64_t{256} << 20;
constexpr uint64_t kBudgetPerByte   = 512;
constexpr uint64_t kBudgetPerSample = 2;
// What a heap block costs beyond its bytes, roughly.
constexpr uint64_t kHeapBlockBytes = 16;

static uint64_t sat_add(uint64_t a, uint64_t b) { return (a > UINT64_MAX - b) ? UINT64_MAX : a + b; }
static uint64_t sat_mul(uint64_t a, uint64_t b) {
  return (b != 0 && a > UINT64_MAX / b) ? UINT64_MAX : a * b;
}

static uint64_t decoder_structure_budget(j2k_main_header &mh) {
  if (mh.structure_budget != 0) return mh.structure_budget;
  element_siz siz, osiz, rsiz;
  mh.SIZ->get_image_size(siz);
  mh.SIZ->get_image_origin(osiz);
  uint64_t samples = 0;
  for (uint16_t c = 0; c < mh.SIZ->get_num_components(); ++c) {
    mh.SIZ->get_subsampling_factor(rsiz, c);
    const uint64_t w = ceil_int(siz.x, rsiz.x) - ceil_int(osiz.x, rsiz.x);
    const uint64_t h = ceil_int(siz.y, rsiz.y) - ceil_int(osiz.y, rsiz.y);
    samples          = sat_add(samples, w * h);  // w, h < 2^32
  }
  mh.structure_budget = std::max(kBudgetFloor, std::max(sat_mul(kBudgetPerByte, mh.codestream_bytes),
                                                        sat_mul(kBudgetPerSample, samples)));
  return mh.structure_budget;
}

uint64_t decoder_memory_budget(j2k_main_header &mh) { return decoder_structure_budget(mh); }

void j2k_tile::charge_structure(uint64_t bytes, const char *what, bool persistent) {
  if (budget_header_ == nullptr) return;
  j2k_main_header &mh   = *budget_header_;
  const uint64_t budget = decoder_structure_budget(mh);
  if (bytes > budget || mh.structure_bytes > budget - bytes) {
    open_htj2k::detail::fail(
        "tile %u: %s would take the decoder's tile, precinct and code-block state past %llu bytes, the "
        "most it allows for this codestream (the larger of 256 MiB, 512 bytes per codestream byte and 2 "
        "bytes per image sample) — not supported. Very large images with code-blocks smaller than "
        "about 16 x 16 at very low bit rates, and headers declaring huge precinct or tile x component "
        "counts with little data, exceed it.",
        static_cast<unsigned>(this->index), what, static_cast<unsigned long long>(budget));
  }
  mh.structure_bytes += bytes;
  charged_bytes_ += bytes;
  if (persistent) structure_bytes_ += bytes;
}

// Tile-components a codestream may set up at least (see init_from_first_tile_part()).
constexpr uint64_t kMaxTileComponents = uint64_t{1} << 20;
// Steps of the packet progressions a codestream may take at least (create_tile_buf()).
constexpr uint64_t kMinProgressionSteps = uint64_t{1} << 28;
// and per codestream byte
constexpr uint64_t kProgressionStepsPerByte = 64;

// The steps of the packet progressions a codestream may take: the larger of
// kMinProgressionSteps and kProgressionStepsPerByte per codestream byte.
static uint64_t max_progression_steps(const j2k_main_header &mh) {
  return std::max(kMinProgressionSteps, sat_mul(kProgressionStepsPerByte, mh.codestream_bytes));
}

// Heap bytes of a j2k_tile_component beyond the object: its step sizes and precinct sizes.
constexpr uint64_t kTileComponentHeapBytes = 3 * 97 + 8 * 33 + 3 * kHeapBlockBytes;
// Bytes of one progression order change in porder_info (its six vectors, which may hold up
// to twice what they need).
constexpr uint64_t kPocEntryBytes = 2 * 9;

j2k_tile::j2k_tile()
    : tile_part(),
      index(0),
      num_components(0),
      use_SOP(false),
      use_EPH(false),
      progression_order(0),
      numlayers(0),
      MCT(0),
      length(0),
      tile_buf(nullptr),
      packet_header(nullptr),
      num_tile_part(0),
      current_tile_part_pos(-1),
      tcomp(nullptr),
      ppt_header(nullptr),
      num_packets(0),
      packet(nullptr),
      // reduce_NL(0),
      Ccap15(0) {}

void j2k_tile::setCODparams(COD_marker *COD) {
  // coding style related properties
  use_SOP           = COD->is_use_SOP();
  use_EPH           = COD->is_use_EPH();
  progression_order = COD->get_progression_order();
  numlayers         = COD->get_number_of_layers();
  MCT               = COD->use_color_trafo();
  NL                = COD->get_dwt_levels();
  COD->get_codeblock_size(codeblock_size);
  Cmodes         = COD->get_Cmodes();
  transformation = COD->get_transformation();
  precinct_size.clear();
  precinct_size.reserve(NL + 1U);
  element_siz tmp;
  for (uint8_t r = 0; r <= NL; r++) {
    COD->get_precinct_size(tmp, r);
    precinct_size.emplace_back(tmp);
  }
}

void j2k_tile::setQCDparams(QCD_marker *QCD) {
  quantization_style = QCD->get_quantization_style();
  exponents.clear();
  mantissas.clear();
  if (quantization_style != 1) {
    // lossless or lossy expounded.  Keep every step size the marker carries, up to the
    // most any component can use: a component without a QCC marker takes these, and a
    // COC marker may give it more decomposition levels than this tile's COD.
    // validate_component_quantization() checks the count per component.
    const uint8_t actual = static_cast<uint8_t>(std::min<uint16_t>(kMaxStepSizes, QCD->get_num_entries()));
    for (uint8_t nb = 0; nb < actual; nb++) {
      exponents.push_back(QCD->get_exponents(nb));
      if (quantization_style == 2) {
        // lossy expounded
        mantissas.push_back(QCD->get_mantissas(nb));
      }
    }
  } else {
    // lossy derived
    exponents.push_back(QCD->get_exponents(0));
    mantissas.push_back(QCD->get_mantissas(0));
  }
  num_guard_bits = QCD->get_number_of_guardbits();
}

void j2k_tile::destroy() {
  if (budget_header_ != nullptr) {
    uint64_t &used = budget_header_->structure_bytes;
    used           = (used > charged_bytes_) ? used - charged_bytes_ : 0;
  }
  charged_bytes_   = 0;
  structure_bytes_ = 0;
  tcomp.reset();
  tile_buf.reset();
  ppt_header.reset();
  packet_header = nullptr;
  packet.reset();
  std::vector<std::unique_ptr<j2k_tile_part>>().swap(tile_part);
  std::vector<CRP>().swap(cached_crp_);
  crp_cached_      = false;
  structure_built_ = false;
  porder_info.nPOC = 0;
  std::vector<uint8_t>().swap(porder_info.RSpoc);
  std::vector<uint16_t>().swap(porder_info.CSpoc);
  std::vector<uint16_t>().swap(porder_info.LYEpoc);
  std::vector<uint8_t>().swap(porder_info.REpoc);
  std::vector<uint16_t>().swap(porder_info.CEpoc);
  std::vector<uint8_t>().swap(porder_info.Ppoc);
}

void j2k_tile::dec_init(uint16_t idx, j2k_main_header &main_header, uint8_t reduce_levels) {
  index          = idx;
  num_components = main_header.SIZ->get_num_components();
  // set coding style related properties from main header
  setCODparams(main_header.COD.get());
  // set quantization style related properties from main header
  setQCDparams(main_header.QCD.get());
  // set Ccap15(HTJ2K only or mixed)
  Ccap15 = (main_header.CAP != nullptr) ? main_header.CAP->get_Ccap(15) : 0;
  // set resolution reduction, if any
  reduce_NL = reduce_levels;
  // the tile's state counts against the codestream's memory budget
  budget_header_ = &main_header;
}

void j2k_tile::add_tile_part(SOT_marker &tmpSOT, j2c_src_memory &in, j2k_main_header &main_header) {
  this->length += tmpSOT.get_tile_part_length();
  // this->tile_part.push_back(move(make_unique<j2k_tile_part>(num_components)));
  this->tile_part.push_back(MAKE_UNIQUE<j2k_tile_part>(num_components));
  this->num_tile_part++;
  this->current_tile_part_pos++;
  this->tile_part[static_cast<size_t>(current_tile_part_pos)]->set_SOT(tmpSOT);
  this->tile_part[static_cast<size_t>(current_tile_part_pos)]->codestream_index =
      main_header.num_tile_parts_read++;
  this->tile_part[static_cast<size_t>(current_tile_part_pos)]->read(in);
  if (this->tile_part[static_cast<size_t>(current_tile_part_pos)]->is_cut_short()) data_missing_ = true;
  j2k_tilepart_header *tphdr = this->tile_part[static_cast<size_t>(current_tile_part_pos)]->header.get();

  uint8_t tile_part_index = tmpSOT.get_tile_part_index();
  if (tile_part_index == 0) {
    init_from_first_tile_part(main_header, tphdr);
  } else if (tphdr->POC != nullptr && this->tcomp != nullptr) {
    // A later tile-part header may describe further progressions of the tile, for the
    // packets that follow it (ISO/IEC 15444-1, A.6.6); they continue those of the first.
    for (unsigned long i = 0; i < tphdr->POC->nPOC; ++i) {
      porder_info.add(tphdr->POC->RSpoc[i], tphdr->POC->CSpoc[i], tphdr->POC->LYEpoc[i],
                      tphdr->POC->REpoc[i], tphdr->POC->CEpoc[i], tphdr->POC->Ppoc[i]);
    }
  }
}

void j2k_tile::init_from_first_tile_part(j2k_main_header &main_header, j2k_tilepart_header *tphdr) {
  element_siz numTiles;
  element_siz Siz, Osiz, Tsiz, TOsiz;
  main_header.get_number_of_tiles(numTiles.x, numTiles.y);
  uint16_t p = static_cast<uint16_t>(this->index % numTiles.x);
  uint16_t q = static_cast<uint16_t>(this->index / numTiles.x);
  main_header.SIZ->get_image_size(Siz);
  main_header.SIZ->get_image_origin(Osiz);
  main_header.SIZ->get_tile_size(Tsiz);
  main_header.SIZ->get_tile_origin(TOsiz);

  this->pos0.x = std::max(TOsiz.x + p * Tsiz.x, Osiz.x);
  this->pos0.y = std::max(TOsiz.y + q * Tsiz.y, Osiz.y);
  this->pos1.x = std::min(TOsiz.x + (p + 1U) * Tsiz.x, Siz.x);
  this->pos1.y = std::min(TOsiz.y + (q + 1U) * Tsiz.y, Siz.y);

  // set coding style related properties from tile-part header
  if (tphdr->COD != nullptr) {
    setCODparams(tphdr->COD.get());
  }
  // set quantization style related properties from tile-part header
  if (tphdr->QCD != nullptr) {
    setQCDparams(tphdr->QCD.get());
  }

  // create tile components — skipped on the single-tile reuse path, where
  // prepare_for_next_frame() has cleared mutable state but left the
  // tile_component array (and all of its line_dec / resolution / precinct
  // / codeblock sub-allocations) alive.  tcomp[c].init() is still called
  // unconditionally because it only writes scalar fields and vectors that
  // are idempotent under identical main-header bytes.
  if (!structure_built_) {
    // Setting up a tile-component takes time, also for one without samples, and tiles
    // times components reach 2^30 in a header of 50 KB.  A codestream may set up at most
    // the larger of kMaxTileComponents and one per codestream byte (each tile-component
    // with samples takes at least a packet byte).
    main_header.tile_components_set_up += num_components;
    if (main_header.tile_components_set_up > std::max(kMaxTileComponents, main_header.codestream_bytes)) {
      open_htj2k::detail::fail(
          "tile %u: the codestream sets up more than %llu tile-components (tiles times components), "
          "the larger of 2^20 and one per codestream byte — not supported.",
          static_cast<unsigned>(this->index),
          static_cast<unsigned long long>(std::max(kMaxTileComponents, main_header.codestream_bytes)));
    }
    // The tile-components, with their per-level step sizes and precinct sizes.
    charge_structure(num_components * (sizeof(j2k_tile_component) + kTileComponentHeapBytes),
                     "its tile-components");
    this->tcomp = MAKE_UNIQUE<j2k_tile_component[]>(num_components);
  }
  for (uint16_t c = 0; c < num_components; c++) {
    this->tcomp[c].init(&main_header, tphdr, this, c);
  }

  main_header_progressions_ = tphdr->COD == nullptr && tphdr->COC.empty() && tphdr->POC == nullptr;

  // apply POC, if any.  Each tile keeps its own copy of the progression changes.
  const POC_marker *poc = (tphdr->POC != nullptr) ? tphdr->POC.get() : main_header.POC.get();
  if (poc != nullptr) charge_structure(poc->nPOC * kPocEntryBytes, "its progression order changes", false);
  if (tphdr->POC != nullptr) {
    for (unsigned long i = 0; i < tphdr->POC->nPOC; ++i) {
      porder_info.add(tphdr->POC->RSpoc[i], tphdr->POC->CSpoc[i], tphdr->POC->LYEpoc[i],
                      tphdr->POC->REpoc[i], tphdr->POC->CEpoc[i], tphdr->POC->Ppoc[i]);
    }
  } else if (main_header.POC != nullptr) {
    for (unsigned long i = 0; i < main_header.POC->nPOC; ++i) {
      porder_info.add(main_header.POC->RSpoc[i], main_header.POC->CSpoc[i], main_header.POC->LYEpoc[i],
                      main_header.POC->REpoc[i], main_header.POC->CEpoc[i], main_header.POC->Ppoc[i]);
    }
  }
}

// Bytes the line decoder of a tile-component allocates while its tile is decoded, a little
// over: per subband its row buffer, with two strip-high rings and the strip cache
// (j2k_subband_row_buf::init()); per IDWT level the state's eight-row ring and
// extension rows (idwt_2d_state_init()) and the row of its child; and up to 1275 rows of
// strip scratch (decode_line_based_stream()).
static uint64_t line_decode_state_bytes(j2k_tile_component &tc) {
  const uint64_t cb_h = std::max<uint32_t>(tc.codeblock_size.y, 1);
  auto band_bytes     = [cb_h](const j2k_subband &sb) {
    const uint64_t w = sb.pos1.x - sb.pos0.x, h = sb.pos1.y - sb.pos0.y;
    uint64_t b = sizeof(j2k_subband_row_buf);
    if (w != 0 && h != 0) {
      b += 2 * (std::min(cb_h, h) + 1) * (w + 32) * sizeof(sprec_t) + (h / cb_h + 2) * 32;
    }
    return b;
  };
  const uint8_t NL_act = static_cast<uint8_t>(tc.NL - tc.reduce_NL);
  uint64_t bytes       = band_bytes(*tc.access_resolution(0)->access_subband(0));
  for (uint8_t r = 1; r <= NL_act; ++r) {
    j2k_resolution *cr = tc.access_resolution(r);
    const uint64_t w   = cr->get_pos1().x - cr->get_pos0().x;
    bytes += sizeof(idwt_2d_state) + sizeof(idwt_level_src_ctx) + 64 * (w + 64);
    if (cr->transform_direction == DWT_NO) continue;
    for (uint8_t b = 0; b < cr->num_bands; ++b) bytes += band_bytes(*cr->access_subband(b));
  }
  j2k_resolution *ca = tc.access_resolution(NL_act);
  const uint64_t w = ca->get_pos1().x - ca->get_pos0().x, h = ca->get_pos1().y - ca->get_pos0().y;
  return bytes + std::min<uint64_t>(h, 1275) * (w + 32) * sizeof(sprec_t);
}

uint64_t j2k_tile::line_decode_bytes() {
  uint64_t bytes = 0;
  if (tcomp == nullptr) return bytes;
  for (uint16_t c = 0; c < num_components; c++)
    bytes = sat_add(bytes, line_decode_state_bytes(this->tcomp[c]));
  return bytes;
}

// Precincts of a tile-component over all its resolutions, counted as
// j2k_tile_component::create_resolutions() lays them out (B-16) without building them.
// shell_bytes, when given, receives the bytes of the resolution, subband, precinct and
// precinct-subband objects create_resolutions() allocates for them (the code-blocks are
// built later, as packets arrive).
static uint64_t count_tile_component_precincts(j2k_tile_component &tc, uint64_t *shell_bytes = nullptr) {
  const element_siz p0 = tc.get_pos0(), p1 = tc.get_pos1();
  uint64_t n = 0;
  if (shell_bytes != nullptr) *shell_bytes += (tc.NL + 1U) * (sizeof(j2k_resolution) + kHeapBlockBytes);
  for (uint8_t r = 0; r <= tc.NL; ++r) {
    // log2 of the resolution's downsampling; 64 bits, since it reaches 32
    const uint32_t lx        = (tc.dfs_info != nullptr) ? tc.dfs_info->hor_depth[tc.NL - r] : tc.NL - r;
    const uint32_t ly        = (tc.dfs_info != nullptr) ? tc.dfs_info->ver_depth[tc.NL - r] : tc.NL - r;
    const uint64_t x0        = (static_cast<uint64_t>(p0.x) + (uint64_t{1} << lx) - 1) >> lx;
    const uint64_t x1        = (static_cast<uint64_t>(p1.x) + (uint64_t{1} << lx) - 1) >> lx;
    const uint64_t y0        = (static_cast<uint64_t>(p0.y) + (uint64_t{1} << ly) - 1) >> ly;
    const uint64_t y1        = (static_cast<uint64_t>(p1.y) + (uint64_t{1} << ly) - 1) >> ly;
    const element_siz log2PP = tc.get_precinct_size(r);
    const uint64_t PPx       = uint64_t{1} << log2PP.x;
    const uint64_t PPy       = uint64_t{1} << log2PP.y;
    const uint64_t npw       = (x1 > x0) ? (x1 + PPx - 1) / PPx - x0 / PPx : 0;
    const uint64_t nph       = (y1 > y0) ? (y1 + PPy - 1) / PPy - y0 / PPy : 0;
    n += npw * nph;
    if (shell_bytes != nullptr) {
      // Subbands of the resolution, as j2k_resolution's constructor counts them.
      uint64_t nb = (r == 0) ? 1 : 3;
      if (tc.dfs_info != nullptr && r > 0) nb = tc.dfs_info->get_num_bands(r, tc.NL);
      *shell_bytes +=
          nb * sizeof(j2k_subband) + kHeapBlockBytes
          + npw * nph * (sizeof(j2k_precinct) + nb * sizeof(j2k_precinct_subband) + kHeapBlockBytes);
    }
  }
  return n;
}

void j2k_tile::charge_output_tile(uint16_t num_layers) {
  if (tcomp == nullptr) return;
  // The resolution, subband, precinct and precinct-subband objects again, then every
  // code-block with its tag trees and its passes per layer, and per packet the end of its
  // header and its place in the progression (build_packet_headers(), write_packets_direct()).
  uint64_t bytes = 0, precincts = 0;
  for (uint16_t c = 0; c < num_components; c++) {
    j2k_tile_component &tc = this->tcomp[c];
    precincts += count_tile_component_precincts(tc, &bytes);
    for (uint8_t r = 0; r <= tc.NL; ++r) {
      j2k_resolution *cr = tc.access_resolution(r);
      for (uint32_t p = 0; p < cr->npw * cr->nph; ++p) {
        j2k_precinct *cp = cr->access_precinct(p);
        for (uint8_t b = 0; b < cr->num_bands; ++b)
          bytes = sat_add(bytes, cp->access_pband(b)->codeblock_state_bytes(num_layers, true));
      }
    }
  }
  bytes = sat_add(bytes, sat_mul(sat_mul(precincts, num_layers), sizeof(uint32_t) + 1));
  charge_structure(bytes, "the output tile of the transcoder", false);
}

// Samples (all components) below which a tile is set up and decoded on the calling thread:
// the thread pool's dispatches cost more than such a tile's work, so that many small tiles
// (16 x 16 or 32 x 32, in colour) decoded 2 to 4 times slower with 4 threads than with 1.
constexpr uint64_t kInlineTileSamples = 4096;

bool j2k_tile::decode_inline() const {
  if (tcomp == nullptr) return true;
  uint64_t samples = 0;
  for (uint16_t c = 0; c < num_components; ++c) {
    const element_siz p0 = tcomp[c].get_pos0(), p1 = tcomp[c].get_pos1();
    samples += static_cast<uint64_t>(p1.x - p0.x) * (p1.y - p0.y);
    if (samples >= kInlineTileSamples) return false;
  }
  return true;
}

#ifdef OPENHTJ2K_THREAD
  #define OPENHTJ2K_TILE_INLINE_SCOPE() \
    ThreadPool::SingleThreadScope tile_inline_scope(this->decode_inline())
#else
  #define OPENHTJ2K_TILE_INLINE_SCOPE() (void)0
#endif

// create_tile_buf() counts the steps of each tile's packet progressions as it sets the tile
// up, and refuses the codestream once the count passes max_progression_steps().  A codestream
// over the budget was thus refused only after its tiles had taken the steps the budget allows:
// one with 9361 progression order changes in its main header and 65535 tiles took 1.6 s, and
// 21-27 s on slower CI runners.  This check refuses it before any tile is set up, with a lower
// bound of that count.  A tile without tile-parts, and one whose first tile-part header has no
// COD, COC or POC, take their decomposition levels and progression order changes from the
// main header; the changes of later tile-parts follow those (add_tile_part()).
// create_tile_buf() counts a change as one step if it covers no component or resolution,
// and otherwise at least its components times its resolutions (plus one), with the
// resolutions limited to those of the component that has the most: that many once, and once
// more for each layer (LRCP, RLCP) or each precinct position (at least one).  Every such tile
// takes at least those steps of the main-header changes.  A tile with its own coding style
// or changes is not counted.
void j2k_tile::check_progression_steps(j2k_main_header &main_header, const std::vector<j2k_tile> &tiles) {
  const POC_marker *poc = main_header.POC.get();
  if (poc == nullptr || poc->nPOC == 0 || main_header.COD == nullptr) return;
  uint64_t num_tiles = 0;
  for (const j2k_tile &t : tiles) {
    if (t.num_tile_part == 0 || (t.tcomp != nullptr && t.main_header_progressions_)) ++num_tiles;
  }
  if (num_tiles == 0) return;
  // The resolutions of the component that has the most: a main-header COC overrides the COD,
  // except one that gives a DFS index instead of a level count (j2k_tile_component::init()).
  const uint16_t num_components = main_header.SIZ->get_num_components();
  uint8_t max_NL                = 0;
  for (uint16_t c = 0; c < num_components; ++c) {
    COC_marker *coc  = marker_for_component(main_header.COC, c);
    const uint8_t NL = (coc != nullptr && !coc->is_dfs_defined()) ? coc->get_dwt_levels()
                                                                  : main_header.COD->get_dwt_levels();
    max_NL           = std::max(max_NL, NL);
  }
  const uint16_t numlayers = main_header.COD->get_number_of_layers();
  const uint64_t max_steps = max_progression_steps(main_header);
  uint64_t tile_steps      = 0;
  for (unsigned long i = 0; i < poc->nPOC; ++i) {
    const uint8_t RS   = poc->RSpoc[i];
    const uint8_t RE   = std::min<uint8_t>(poc->REpoc[i], static_cast<uint8_t>(max_NL + 1));
    const uint16_t CS  = poc->CSpoc[i];
    const uint16_t CE  = std::min(poc->CEpoc[i], num_components);
    const uint16_t LYE = std::min(poc->LYEpoc[i], numlayers);
    if (RE <= RS || CE <= CS) {
      tile_steps = sat_add(tile_steps, 1);
    } else {
      const uint64_t grid = static_cast<uint64_t>(CE - CS) * (RE - RS + 1U);
      tile_steps = sat_add(tile_steps, sat_mul(grid, uint64_t{1} + ((poc->Ppoc[i] < 2) ? LYE : 1U)));
    }
    if (sat_mul(tile_steps, num_tiles) > max_steps) {
      open_htj2k::detail::fail(
          "codestream: the packet progressions of its %llu tiles would take more than %llu steps, the "
          "larger of 2^28 and 64 per codestream byte (each tile takes at least %llu) — not supported.",
          static_cast<unsigned long long>(num_tiles), static_cast<unsigned long long>(max_steps),
          static_cast<unsigned long long>(tile_steps));
    }
  }
}

// The writers (write_packets_direct_impl(), get_packet_lengths()) go through one progression
// change over every layer, resolution and component of the tile, in progression_order: its steps,
// counted as create_tile_buf() counts a change's, are those loops (the precinct positions of the
// position-driven orders included) and the packets they write.
void j2k_tile::check_write_progression_steps(j2k_main_header &main_header) {
  uint8_t max_c_NL       = 0;
  uint64_t box_precincts = 0;
  for (uint16_t c = 0; c < num_components; c++) {
    max_c_NL = std::max(max_c_NL, this->tcomp[c].NL);
    for (uint8_t r = 0; r <= this->tcomp[c].NL; r++) {
      const j2k_resolution *res = this->tcomp[c].access_resolution(r);
      box_precincts += static_cast<uint64_t>(res->npw) * res->nph;
    }
  }
  element_siz gPP;
  this->find_gcd_of_precinct_size(gPP);
  const uint64_t positions      = sat_mul(precinct_position_count(this->pos0.x, this->pos1.x, gPP.x),
                                          precinct_position_count(this->pos0.y, this->pos1.y, gPP.y));
  const uint64_t grid           = static_cast<uint64_t>(num_components) * (max_c_NL + 2U);
  const uint64_t steps          = sat_add(sat_add(grid, sat_mul(numlayers, box_precincts)),
                                          sat_mul((progression_order < 2) ? numlayers : positions, grid));
  main_header.progression_steps = sat_add(main_header.progression_steps, steps);
  const uint64_t max_steps      = max_progression_steps(main_header);
  if (main_header.progression_steps > max_steps) {
    static const char *const names[] = {"LRCP", "RLCP", "RPCL", "PCRL", "CPRL", "PRCL"};
    open_htj2k::detail::fail(
        "tile %u: its packets in %s would take more than %llu steps to write, the larger of 2^28 and 64 "
        "per codestream byte — not supported.",
        static_cast<unsigned>(this->index), (progression_order < 6) ? names[progression_order] : "?",
        static_cast<unsigned long long>(max_steps));
  }
}

void j2k_tile::create_tile_buf(j2k_main_header &main_header) {
  // First of all: the rest of this function needs the tile set up.
  if (num_tile_part == 0) {
    // No tile-part at all: the codestream ends before this tile, as a truncated
    // download does.  Like the packets missing from a tile cut short, the missing
    // tile decodes as one without coded data, set up from the main header alone.
    if (report_no_tile_part_) {
      open_htj2k::detail::warn(
          "codestream has no data for tile %u — decoding it as empty (the first such tile; the others "
          "are not reported).",
          static_cast<unsigned>(this->index));
    }
    data_missing_ = true;
    j2k_tilepart_header main_only(num_components);
    init_from_first_tile_part(main_header, &main_only);
  } else if (this->tcomp == nullptr) {
    // The first tile-part (TPsot 0), which carries the tile header, never arrived.
    open_htj2k::detail::fail("Tile %u has tile-parts but not its first (TPsot 0) — malformed codestream.",
                             static_cast<unsigned>(this->index));
  }

  OPENHTJ2K_TILE_INLINE_SCOPE();

  // The inverse colour transform (Annex G) combines the first three components sample by
  // sample, and the decoders size it, and pick its rows, by component 0: the three must
  // share their subsampling factors, as ISO/IEC 15444-1 requires.
  if (MCT != 0 && num_components >= 3) {
    element_siz sub0, sub;
    main_header.SIZ->get_subsampling_factor(sub0, 0);
    for (uint16_t c = 1; c < 3; ++c) {
      main_header.SIZ->get_subsampling_factor(sub, c);
      if (sub.x != sub0.x || sub.y != sub0.y) {
        open_htj2k::detail::fail(
            "tile %u uses the colour transform, but component %u is subsampled differently from "
            "component 0 — malformed input.",
            static_cast<unsigned>(this->index), static_cast<unsigned>(c));
      }
    }
  }
  // On the single-tile reuse path, num_packets and porder_info accumulate
  // across calls (see lines that `+=` and `.add`) unless we reset them
  // here.  The packet[] array is allocated below from num_packets, so it
  // must start from zero on every call — the reuse-path guard further
  // down skips the actual allocation when the shape is unchanged.
  if (structure_built_) {
    num_packets      = 0;
    porder_info.nPOC = 0;
    porder_info.RSpoc.clear();
    porder_info.CSpoc.clear();
    porder_info.LYEpoc.clear();
    porder_info.REpoc.clear();
    porder_info.CEpoc.clear();
    porder_info.Ppoc.clear();
  }

  // Concatenate tile-parts into a tile.  On the reuse path, reset the
  // existing buf_chain instead of heap-allocating a new one.  A tile without
  // tile-parts gets one empty node, from which every read is past the end.
  const uint32_t num_nodes = std::max(num_tile_part, 1U);
  uint32_t t               = 0;
  if (structure_built_ && tile_buf) {
    tile_buf->reset(num_nodes);
  } else {
    this->tile_buf = MAKE_UNIQUE<buf_chain>(num_nodes);
  }
  for (unsigned long i = 0; i < num_tile_part; i++) {
    // If a length of a tile-part is 0, buf number 't' should not be
    // incremented!!
    if (this->tile_part[i]->get_length() != 0) {
      this->tile_buf->set_buf_node(t, this->tile_part[i]->get_buf(), this->tile_part[i]->get_length());
      t++;
    }
  }
  // Only the last tile-part of the codestream can be cut short, and so only the tile's last.
  this->tile_buf->set_cut_short(num_tile_part > 0 && this->tile_part[num_tile_part - 1]->is_cut_short());
  this->tile_buf->activate();
  // Packet headers moved out of the tile-part bodies (ISO/IEC 15444-1, A.7.4 and A.7.5) are
  // gathered into ppt_header, in the order of the tile-parts: from the PPM record of each
  // tile-part (one per tile-part, in codestream order, not one per tile), or from the PPT
  // markers of each tile-part header in increasing Zppt.  A tile-part may carry no packets
  // and so no PPT marker, the first one included.
  ppt_header.reset();
  buf_chain *ppm = main_header.get_ppm_header();
  if (ppm != nullptr) {
    ppt_header = MAKE_UNIQUE<buf_chain>();
    for (unsigned long i = 0; i < num_tile_part; i++) {
      const uint32_t k = this->tile_part[i]->codestream_index;
      if (k >= ppm->get_num_nodes()) {
        open_htj2k::detail::fail("PPM markers hold %zu packet-header records, none for tile-part %u.",
                                 ppm->get_num_nodes(), static_cast<unsigned>(k));
      }
      ppt_header->add_buf_node(ppm->get_node_buf(k), ppm->get_node_length(k));
    }
    ppt_header->activate();
  } else {
    bool has_ppt = false;
    for (unsigned long i = 0; i < num_tile_part; i++) has_ppt |= !this->tile_part[i]->header->PPT.empty();
    if (has_ppt) {
      ppt_header = MAKE_UNIQUE<buf_chain>();
      for (unsigned long i = 0; i < num_tile_part; i++) {
        std::vector<PPT_marker *> ppts;
        for (auto &ppt : this->tile_part[i]->header->PPT) ppts.push_back(ppt.get());
        std::stable_sort(ppts.begin(), ppts.end(), [](const PPT_marker *a, const PPT_marker *b) {
          return a->get_index() < b->get_index();
        });
        for (PPT_marker *ppt : ppts) ppt_header->add_buf_node(ppt->pptbuf, ppt->pptlen);
      }
      ppt_header->activate();
    }
  }

  // Each packet takes at least one byte of the codestream (see j2k_main_header::read()),
  // so a tile declaring more packets than the codestream has bytes left for is
  // malformed.  Rejecting it bounds the per-packet state allocated below and the
  // packet-parsing loop.  The packets are counted once before the resolutions are built,
  // because building them allocates state per code-block and layer, and once exactly
  // after, for the allocation.
  auto check_packet_budget = [&](uint64_t packets) {
    if (packets > main_header.packet_budget || packets > UINT32_MAX) {
      open_htj2k::detail::fail(
          "tile %u declares %llu packets (%u layers), more than the codestream can hold — malformed "
          "input.",
          static_cast<unsigned>(this->index), static_cast<unsigned long long>(packets),
          static_cast<unsigned>(numlayers));
    }
  };
  if (!structure_built_) {
    uint64_t precincts = 0, shell_bytes = 0;
    for (uint16_t c = 0; c < num_components; c++)
      precincts += count_tile_component_precincts(this->tcomp[c], &shell_bytes);
    check_packet_budget(precincts * numlayers);
    // The resolution, subband, precinct and precinct-subband objects, and per packet its
    // place in cached_crp_ and its is_packet_read flag.
    charge_structure(shell_bytes + precincts * numlayers * (sizeof(CRP) + 1), "its precincts");
  } else if (budget_header_ != nullptr) {
    // Single-tile reuse: main_header was read afresh for this frame; the structure the
    // earlier frames built counts against this frame's budget.
    budget_header_->structure_bytes += structure_bytes_;
  }

  // determine the location of the packet header
  this->packet_header = (ppt_header != nullptr) ? ppt_header.get() : this->tile_buf.get();

  // create resolution levels, subbands, precincts, precinct subbands and codeblocks
  uint64_t tile_packets = 0;  // 64 bits: precinct counts times layers can pass 2^32
  uint8_t c_NL;
  uint8_t max_c_NL = 0;
  for (uint16_t c = 0; c < num_components; c++) {
    c_NL = this->tcomp[c].NL;
    if (c_NL < this->reduce_NL) {
      throw std::runtime_error("Resolution level reduction exceeds the DWT level");
    }
    // Single-tile reuse: the decoder rebuilds the structure when a frame's headers differ
    // from the frame it was built for (header_fingerprint()); should a frame with another
    // number of decomposition levels still get here, the loops below would index past its
    // resolutions.
    if (structure_built_ && c_NL + 1U != this->tcomp[c].get_num_resolutions()) {
      open_htj2k::detail::fail(
          "tile %u: component %u has %u decomposition levels in this frame but %u in the frame its "
          "structure was built for — the frames must share their coding style.",
          static_cast<unsigned>(this->index), static_cast<unsigned>(c), static_cast<unsigned>(c_NL),
          static_cast<unsigned>(this->tcomp[c].get_num_resolutions() - 1U));
    }
    // Single-tile reuse: skip create_resolutions (structural allocations),
    // but keep the counting loop — it warms resolution/precinct objects
    // into L1/L2 cache before the progression-order packet-parse loop.
    if (!structure_built_) {
      this->tcomp[c].create_resolutions(numlayers, this->line_based_decode, false, /*decoder=*/true);
    }
    max_c_NL = std::max(c_NL, max_c_NL);
    j2k_resolution *cr;
    for (uint8_t r = 0; r <= c_NL; r++) {
      cr = this->tcomp[c].access_resolution(r);
      tile_packets += static_cast<uint64_t>(cr->npw) * cr->nph;
    }
  }
  tile_packets *= numlayers;
  check_packet_budget(tile_packets);
  main_header.packet_budget -= tile_packets;
  num_packets = static_cast<uint32_t>(tile_packets);
  // ── Packet parsing ─────────────────────────────────────────────────────
  // After the first frame, the progression order never changes, so we
  // cache the (component, resolution, precinct) traversal order and replay
  // it directly — skipping the progression-order switch, the 4D
  // is_packet_read vector, and all per-frame p_x/p_y/x_examin/y_examin
  // heap allocations.
  if (crp_cached_) {
    // Fast path: replay the cached traversal order.
    for (const auto &e : cached_crp_) {
      j2k_resolution *cr           = this->tcomp[e.c].access_resolution(e.r);
      j2k_precinct *cp             = cr->access_precinct(e.p);
      const bool skip              = precinct_filter_ && !precinct_filter_(e.c, e.r, e.p);
      const uint64_t _pk_off       = packet_observer_ ? tile_buf->get_total_position() : 0u;
      this->read_packet(cp, cr, e.c, e.l, skip);
      if (packet_observer_) {
        packet_observer_(static_cast<uint16_t>(e.c), e.r, e.p, /*layer=*/e.l, _pk_off,
                         tile_buf->get_total_position() - _pk_off);
      }
    }
  } else {
    // First frame: run the full progression-order traversal and record
    // every (c, r, p) tuple into cached_crp_.
    porder_info.add(0, 0, this->numlayers, static_cast<uint8_t>(max_c_NL + 1), this->num_components,
                    this->progression_order);
    // Resolution reduction: in a single progression (no POC) that runs through the
    // resolutions outermost — RLCP, RPCL, or LRCP of one layer — every packet of a
    // resolution comes before any of the next, so the traversal stops after the last
    // resolution a component decodes.  The tile's other packets are neither read nor given
    // code-blocks (a 1/32 thumbnail of a large image parsed all of them).
    if (this->reduce_NL > 0 && porder_info.nPOC == 1) {
      const uint8_t po = porder_info.Ppoc[0];
      if (po == 1 || po == 2 || (po == 0 && this->numlayers == 1)) {
        uint8_t needed = 0;  // one past the highest resolution any component decodes
        for (uint16_t cc = 0; cc < num_components; ++cc) {
          needed = std::max(needed, static_cast<uint8_t>(this->tcomp[cc].NL - this->reduce_NL + 1));
        }
        porder_info.REpoc[0] = std::min(porder_info.REpoc[0], needed);
      }
    }
    uint8_t PO, RS, RE, r, local_RE;
    uint16_t LYE, CS, CE, c, l;
    uint32_t p;
    bool x_cond, y_cond;
    // One "read" flag per packet of the tile: packet (l, r, c, p) has flag
    // l * tile_precincts + prc_base[c * (max_c_NL + 1) + r] + p.  Sized by the packet
    // count, which the budget check above bounds (a 4-D array with every resolution
    // of every component sized for the largest one is not).
    const size_t res_stride = static_cast<size_t>(max_c_NL) + 1U;
    std::vector<size_t> prc_base(static_cast<size_t>(num_components) * res_stride, 0);
    size_t tile_precincts = 0;
    for (uint16_t cc = 0; cc < num_components; cc++) {
      for (uint8_t rr = 0; rr <= this->tcomp[cc].NL; rr++) {
        const j2k_resolution *res      = this->tcomp[cc].access_resolution(rr);
        prc_base[cc * res_stride + rr] = tile_precincts;
        tile_precincts += static_cast<size_t>(res->npw) * res->nph;
      }
    }
    std::vector<bool> is_packet_read(tile_precincts * numlayers, false);
    auto packet_read_flag = [&](uint16_t pl, uint8_t pr, uint16_t pc, uint32_t pp) {
      return is_packet_read[pl * tile_precincts + prc_base[pc * res_stride + pr] + pp];
    };
    j2k_resolution *cr = nullptr;
    j2k_precinct *cp   = nullptr;
    cached_crp_.clear();
    cached_crp_.reserve(num_packets);
    // Precinct counters of the position-driven progressions, per component and resolution;
    // each progression change resets the ones it uses.
    std::vector<std::vector<uint32_t>> p_x(static_cast<uint32_t>(num_components),
                                           std::vector<uint32_t>(static_cast<uint32_t>(max_c_NL + 1), 0));
    std::vector<std::vector<uint32_t>> p_y(static_cast<uint32_t>(num_components),
                                           std::vector<uint32_t>(static_cast<uint32_t>(max_c_NL + 1), 0));
    // The steps of the progressions below, which header values alone can make huge (thousands
    // of progression changes, each over every packet of every tile, or positions on a grid of
    // 2 x 2 precincts): a codestream may take at most the larger of kMinProgressionSteps and
    // kProgressionStepsPerByte per codestream byte, which the steps of a codestream's own
    // packets stay far below.  The loops go over the layers, resolutions and components of a
    // change, and in the position-driven orders over the precinct positions, whether or not a
    // component has the resolution and the resolution has precincts: the steps are those
    // loops, and the packets they read.
    const uint64_t max_steps = max_progression_steps(main_header);
    // The precinct positions of the position-driven orders, the same for every change.
    element_siz gPP;
    this->find_gcd_of_precinct_size(gPP);
    const uint64_t positions = sat_mul(precinct_position_count(pos0.x, this->pos1.x, gPP.x),
                                       precinct_position_count(pos0.y, this->pos1.y, gPP.y));
    for (unsigned long i = 0; i < porder_info.nPOC; ++i) {
      RS  = porder_info.RSpoc[i];
      CS  = porder_info.CSpoc[i];
      LYE = std::min(porder_info.LYEpoc[i], numlayers);
      // No component has a resolution past max_c_NL.
      RE = std::min<uint8_t>(porder_info.REpoc[i], static_cast<uint8_t>(max_c_NL + 1));
      CE = std::min(porder_info.CEpoc[i], num_components);
      PO = porder_info.Ppoc[i];
      // A change without a resolution or a component reads no packet, and is skipped below.
      const bool empty_change = RE <= RS || CE <= CS;
      {
        uint64_t steps = 1;
        if (!empty_change) {
          uint64_t box_precincts = 0;
          for (c = CS; c < CE; c++) {
            const uint8_t re = std::min<uint8_t>(RE, static_cast<uint8_t>(this->tcomp[c].NL + 1));
            for (r = RS; r < re; r++) {
              const j2k_resolution *res = this->tcomp[c].access_resolution(r);
              box_precincts += static_cast<uint64_t>(res->npw) * res->nph;
              p_x[c][r] = p_y[c][r] = 0;
            }
          }
          // Components times resolutions (and one more, for the component loops of their own),
          // which the loops go over for each layer (LRCP, RLCP) or each precinct position, and
          // the layers of each precinct.
          const uint64_t grid = static_cast<uint64_t>(CE - CS) * (RE - RS + 1U);
          steps               = sat_add(sat_add(grid, sat_mul(LYE, box_precincts)),
                                        sat_mul((PO < 2) ? LYE : positions, grid));
        }
        main_header.progression_steps = sat_add(main_header.progression_steps, steps);
        if (main_header.progression_steps > max_steps) {
          open_htj2k::detail::fail(
              "tile %u: its packet progressions would take more than %llu steps, the larger of 2^28 and 64 "
              "per codestream byte — not supported.",
              static_cast<unsigned>(this->index), static_cast<unsigned long long>(max_steps));
        }
      }
      // (An order number past 5 is refused below even so.)
      if (empty_change && PO <= 5) continue;

      element_siz PP, cPP, csub;
      std::vector<uint32_t> x_examin;
      std::vector<uint32_t> y_examin;

      switch (PO) {
        case 0:  // LRCP
          for (l = 0; l < LYE; l++) {
            for (r = RS; r < RE; r++) {
              for (c = CS; c < CE; c++) {
                c_NL = this->tcomp[c].NL;
                if (r <= c_NL) {
                  cr = this->tcomp[c].access_resolution(r);
                  if (!cr->is_empty) {
                    for (p = 0; p < cr->npw * cr->nph; p++) {
                      cp = cr->access_precinct(p);
                      if (!packet_read_flag(l, r, c, p)) {
                        cached_crp_.push_back({p, c, l, r});
                        {
                          const uint64_t _pk_off = packet_observer_ ? tile_buf->get_total_position() : 0u;
                          this->read_packet(
                              cp, cr, c, l,
                              precinct_filter_ && !precinct_filter_(static_cast<uint16_t>(c), r, p));
                          if (packet_observer_) {
                            packet_observer_(static_cast<uint16_t>(c), r, p, l, _pk_off,
                                             tile_buf->get_total_position() - _pk_off);
                          }
                        }
                        packet_read_flag(l, r, c, p) = true;
                      }
                    }
                  }
                }
              }
            }
          }
          break;
        case 1:  // RLCP
          for (r = RS; r < RE; r++) {
            for (l = 0; l < LYE; l++) {
              for (c = CS; c < CE; c++) {
                c_NL = this->tcomp[c].NL;
                if (r <= c_NL) {
                  cr = this->tcomp[c].access_resolution(r);
                  if (!cr->is_empty) {
                    for (p = 0; p < cr->npw * cr->nph; p++) {
                      cp = cr->access_precinct(p);
                      if (!packet_read_flag(l, r, c, p)) {
                        cached_crp_.push_back({p, c, l, r});
                        {
                          const uint64_t _pk_off = packet_observer_ ? tile_buf->get_total_position() : 0u;
                          this->read_packet(
                              cp, cr, c, l,
                              precinct_filter_ && !precinct_filter_(static_cast<uint16_t>(c), r, p));
                          if (packet_observer_) {
                            packet_observer_(static_cast<uint16_t>(c), r, p, l, _pk_off,
                                             tile_buf->get_total_position() - _pk_off);
                          }
                        }
                        packet_read_flag(l, r, c, p) = true;
                      }
                    }
                  }
                }
              }
            }
          }
          break;
        case 2:  // RPCL
          PP = gPP;
          precinct_positions(x_examin, pos0.x, this->pos1.x, PP.x);
          precinct_positions(y_examin, pos0.y, this->pos1.y, PP.y);
          for (r = RS; r < RE; r++) {
            for (uint32_t y : y_examin) {
              for (uint32_t x : x_examin) {
                for (c = CS; c < CE; c++) {
                  c_NL = this->tcomp[c].NL;
                  if (r <= c_NL) {
                    cPP = this->tcomp[c].get_precinct_size(r);
                    cr  = this->tcomp[c].access_resolution(r);
                    if (!cr->is_empty) {
                      element_siz tr0 = cr->get_pos0();
                      x_cond          = false;
                      y_cond          = false;
                      main_header.SIZ->get_subsampling_factor(csub, c);
                      {
                        const DFS_marker *cdfs = this->tcomp[c].dfs_info;
                        const uint8_t hd =
                            cdfs ? cdfs->hor_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                        const uint8_t vd =
                            cdfs ? cdfs->ver_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                        x_cond = is_precinct_start(x, pos0.x, csub.x, cPP.x, hd, tr0.x);
                        y_cond = is_precinct_start(y, pos0.y, csub.y, cPP.y, vd, tr0.y);
                      }
                      if (x_cond && y_cond) {
                        p  = p_x[c][r] + p_y[c][r] * cr->npw;
                        cp = cr->access_precinct(p);
                        for (l = 0; l < LYE; l++) {
                          if (!packet_read_flag(l, r, c, p)) {
                            cached_crp_.push_back({p, c, l, r});
                            {
                              const uint64_t _pk_off =
                                  packet_observer_ ? tile_buf->get_total_position() : 0u;
                              this->read_packet(
                                  cp, cr, c, l,
                                  precinct_filter_ && !precinct_filter_(static_cast<uint16_t>(c), r, p));
                              if (packet_observer_) {
                                packet_observer_(static_cast<uint16_t>(c), r, p, l, _pk_off,
                                                 tile_buf->get_total_position() - _pk_off);
                              }
                            }
                            packet_read_flag(l, r, c, p) = true;
                          }
                        }
                        p_x[c][r] += 1;
                        if (p_x[c][r] == cr->npw) {
                          p_x[c][r] = 0;
                          p_y[c][r] += 1;
                        }
                      }
                    }
                  }
                }
              }
            }
          }
          break;
        case 3:  // PCRL
          PP = gPP;
          precinct_positions(x_examin, pos0.x, this->pos1.x, PP.x);
          precinct_positions(y_examin, pos0.y, this->pos1.y, PP.y);
          for (uint32_t y : y_examin) {
            for (uint32_t x : x_examin) {
              for (c = CS; c < CE; c++) {
                c_NL     = this->tcomp[c].NL;
                local_RE = ((c_NL + 1) < RE) ? static_cast<uint8_t>(c_NL + 1U) : RE;
                for (r = RS; r < local_RE; r++) {
                  cPP = this->tcomp[c].get_precinct_size(r);
                  cr  = this->tcomp[c].access_resolution(r);
                  if (!cr->is_empty) {
                    element_siz tr0 = cr->get_pos0();
                    x_cond          = false;
                    y_cond          = false;
                    main_header.SIZ->get_subsampling_factor(csub, c);
                    {
                      const DFS_marker *cdfs = this->tcomp[c].dfs_info;
                      const uint8_t hd = cdfs ? cdfs->hor_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                      const uint8_t vd = cdfs ? cdfs->ver_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                      x_cond                 = is_precinct_start(x, pos0.x, csub.x, cPP.x, hd, tr0.x);
                      y_cond                 = is_precinct_start(y, pos0.y, csub.y, cPP.y, vd, tr0.y);
                    }
                    if (x_cond && y_cond) {
                      p  = p_x[c][r] + p_y[c][r] * cr->npw;
                      cp = cr->access_precinct(p);
                      for (l = 0; l < LYE; l++) {
                        if (!packet_read_flag(l, r, c, p)) {
                          cached_crp_.push_back({p, c, l, r});
                          {
                            const uint64_t _pk_off = packet_observer_ ? tile_buf->get_total_position() : 0u;
                            this->read_packet(
                                cp, cr, c, l,
                                precinct_filter_ && !precinct_filter_(static_cast<uint16_t>(c), r, p));
                            if (packet_observer_) {
                              packet_observer_(static_cast<uint16_t>(c), r, p, l, _pk_off,
                                               tile_buf->get_total_position() - _pk_off);
                            }
                          }
                          packet_read_flag(l, r, c, p) = true;
                        }
                      }
                      p_x[c][r] += 1;
                      if (p_x[c][r] == cr->npw) {
                        p_x[c][r] = 0;
                        p_y[c][r] += 1;
                      }
                    }
                  }
                }
              }
            }
          }
          break;
        case 4:  // CPRL
          PP = gPP;
          precinct_positions(x_examin, pos0.x, this->pos1.x, PP.x);
          precinct_positions(y_examin, pos0.y, this->pos1.y, PP.y);
          for (c = CS; c < CE; c++) {
            c_NL     = this->tcomp[c].NL;
            local_RE = ((c_NL + 1) < RE) ? static_cast<uint8_t>(c_NL + 1U) : RE;
            for (uint32_t y : y_examin) {
              for (uint32_t x : x_examin) {
                for (r = RS; r < local_RE; r++) {
                  cPP = this->tcomp[c].get_precinct_size(r);
                  cr  = this->tcomp[c].access_resolution(r);
                  if (!cr->is_empty) {
                    element_siz tr0 = cr->get_pos0();
                    x_cond          = false;
                    y_cond          = false;
                    main_header.SIZ->get_subsampling_factor(csub, c);
                    {
                      const DFS_marker *cdfs = this->tcomp[c].dfs_info;
                      const uint8_t hd = cdfs ? cdfs->hor_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                      const uint8_t vd = cdfs ? cdfs->ver_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                      x_cond                 = is_precinct_start(x, pos0.x, csub.x, cPP.x, hd, tr0.x);
                      y_cond                 = is_precinct_start(y, pos0.y, csub.y, cPP.y, vd, tr0.y);
                    }
                    if (x_cond && y_cond) {
                      p  = p_x[c][r] + p_y[c][r] * cr->npw;
                      cp = cr->access_precinct(p);
                      for (l = 0; l < LYE; l++) {
                        if (!packet_read_flag(l, r, c, p)) {
                          cached_crp_.push_back({p, c, l, r});
                          {
                            const uint64_t _pk_off = packet_observer_ ? tile_buf->get_total_position() : 0u;
                            this->read_packet(
                                cp, cr, c, l,
                                precinct_filter_ && !precinct_filter_(static_cast<uint16_t>(c), r, p));
                            if (packet_observer_) {
                              packet_observer_(static_cast<uint16_t>(c), r, p, l, _pk_off,
                                               tile_buf->get_total_position() - _pk_off);
                            }
                          }
                          packet_read_flag(l, r, c, p) = true;
                        }
                      }
                      p_x[c][r] += 1;
                      if (p_x[c][r] == cr->npw) {
                        p_x[c][r] = 0;
                        p_y[c][r] += 1;
                      }
                    }
                  }
                }
              }
            }
          }
          break;
        case 5:  // PRCL (ISO/IEC 15444-2, I.2.6): position-resolution level-component-layer.
                 // Identical body to RPCL (case 2), but the resolution loop is nested inside
                 // the spatial (y, x) loops instead of outermost.
          PP = gPP;
          precinct_positions(x_examin, pos0.x, this->pos1.x, PP.x);
          precinct_positions(y_examin, pos0.y, this->pos1.y, PP.y);
          for (uint32_t y : y_examin) {
            for (uint32_t x : x_examin) {
              for (r = RS; r < RE; r++) {
                for (c = CS; c < CE; c++) {
                  c_NL = this->tcomp[c].NL;
                  if (r <= c_NL) {
                    cPP = this->tcomp[c].get_precinct_size(r);
                    cr  = this->tcomp[c].access_resolution(r);
                    if (!cr->is_empty) {
                      element_siz tr0 = cr->get_pos0();
                      x_cond          = false;
                      y_cond          = false;
                      main_header.SIZ->get_subsampling_factor(csub, c);
                      {
                        const DFS_marker *cdfs = this->tcomp[c].dfs_info;
                        const uint8_t hd =
                            cdfs ? cdfs->hor_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                        const uint8_t vd =
                            cdfs ? cdfs->ver_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                        x_cond = is_precinct_start(x, pos0.x, csub.x, cPP.x, hd, tr0.x);
                        y_cond = is_precinct_start(y, pos0.y, csub.y, cPP.y, vd, tr0.y);
                      }
                      if (x_cond && y_cond) {
                        p  = p_x[c][r] + p_y[c][r] * cr->npw;
                        cp = cr->access_precinct(p);
                        for (l = 0; l < LYE; l++) {
                          if (!packet_read_flag(l, r, c, p)) {
                            cached_crp_.push_back({p, c, l, r});
                            {
                              const uint64_t _pk_off =
                                  packet_observer_ ? tile_buf->get_total_position() : 0u;
                              this->read_packet(
                                  cp, cr, c, l,
                                  precinct_filter_ && !precinct_filter_(static_cast<uint16_t>(c), r, p));
                              if (packet_observer_) {
                                packet_observer_(static_cast<uint16_t>(c), r, p, l, _pk_off,
                                                 tile_buf->get_total_position() - _pk_off);
                              }
                            }
                            packet_read_flag(l, r, c, p) = true;
                          }
                        }
                        p_x[c][r] += 1;
                        if (p_x[c][r] == cr->npw) {
                          p_x[c][r] = 0;
                          p_y[c][r] += 1;
                        }
                      }
                    }
                  }
                }
              }
            }
          }
          break;

        default:
          open_htj2k::detail::fail(
              "Progression order number shall be in the range from 0 "
              "to 5");
          // break;
      }
    }
    crp_cached_ = true;
  }
  // Code-blocks whose data a packet cut short keep the passes before it.
  for (j2k_codeblock *block : cut_blocks_) block->drop_passes_without_data();
  cut_blocks_.clear();
  if (data_missing_) drop_ht_placeholder_blocks();
  // The line decoder allocates its buffers for all the tile's components at once, and
  // frees them when the tile is decoded: they too stay under the budget (the codestream's,
  // for this tile alone).
  {
    uint64_t line_bytes = 0;
    for (uint16_t c = 0; c < num_components; c++)
      line_bytes = sat_add(line_bytes, line_decode_state_bytes(this->tcomp[c]));
    if (budget_header_ != nullptr && line_bytes > decoder_structure_budget(*budget_header_)) {
      open_htj2k::detail::fail(
          "tile %u: its line-decoding buffers would take %llu bytes, more than the %llu bytes the decoder "
          "allows for this codestream (the larger of 256 MiB, 512 bytes per codestream byte and 2 bytes "
          "per image sample) — not supported. Images only a few rows high and about a million or more "
          "columns wide exceed it: their buffers grow with the width, not with the height.",
          static_cast<unsigned>(this->index), static_cast<unsigned long long>(line_bytes),
          static_cast<unsigned long long>(decoder_structure_budget(*budget_header_)));
    }
  }
  // Mark the tree as built so the next create_tile_buf call on this tile
  // skips structural allocations.  The decoder_impl cache path reads this
  // flag via the public accessor before deciding whether to call
  // prepare_for_next_frame() (reuse) or dec_init() (fresh build).
  structure_built_ = true;
}

uint64_t j2k_tile::header_fingerprint() const {
  uint64_t h = kFnv1aBasis;
  for (const auto &tp : tile_part) {
    const uint64_t f = tp->header->structure_fingerprint;
    if (f != kFnv1aBasis) h = fnv1a_bytes(h, reinterpret_cast<const uint8_t *>(&f), sizeof(f));
  }
  return h;
}

void j2k_tile::prepare_for_next_frame() {
  // Reset per-frame packet-parsing state across every codeblock and
  // tagtree, reset per-frame tile-level accumulators, and drop the
  // last frame's tile_buf / ppt_header / tile_part owning pointers so
  // the next add_tile_part loop repopulates from scratch.  Does NOT
  // touch tcomp[] (resolution/precinct/codeblock tree) or line_dec —
  // those are what we're trying to keep alive.
  if (!structure_built_) return;
  // Tile-level mutable fields.
  tile_part.clear();
  length                = 0;
  num_tile_part         = 0;
  current_tile_part_pos = -1;
  tile_buf.reset();
  ppt_header.reset();
  packet_header = nullptr;
  data_missing_ = false;
  cut_blocks_.clear();
  // POC accumulator: cleared inside create_tile_buf via the same branch,
  // but do it here as well for robustness if a caller skips create_tile_buf.
  porder_info.nPOC = 0;
  porder_info.RSpoc.clear();
  porder_info.CSpoc.clear();
  porder_info.LYEpoc.clear();
  porder_info.REpoc.clear();
  porder_info.CEpoc.clear();
  porder_info.Ppoc.clear();
  num_packets = 0;

  // Walk every precinct_subband to reset its tagtrees + codeblocks.
  for (uint16_t c = 0; c < num_components; ++c) {
    const uint8_t c_NL = tcomp[c].NL;
    for (uint8_t r = 0; r <= c_NL; ++r) {
      j2k_resolution *cr = tcomp[c].access_resolution(r);
      if (cr == nullptr) continue;
      const uint32_t np = cr->npw * cr->nph;
      for (uint32_t p = 0; p < np; ++p) {
        j2k_precinct *cp = cr->access_precinct(p);
        if (cp == nullptr) continue;
        const uint8_t nb = cp->get_num_bands();
        for (uint8_t b = 0; b < nb; ++b) {
          j2k_precinct_subband *cpb = cp->access_pband(b);
          if (cpb != nullptr) cpb->reset_for_next_frame();
        }
      }
    }
    // Keep line_dec alive and let init_line_decode on the next frame see
    // the persistence flag so it short-circuits to a cursor reset.
    tcomp[c].set_line_decode_persistent(true);
  }
}

void j2k_tile::drop_ht_placeholder_blocks() {
  for (uint16_t c = 0; c < num_components; ++c) {
    for (uint8_t r = 0; r <= tcomp[c].NL; ++r) {
      j2k_resolution *cr = tcomp[c].access_resolution(r);
      if (cr == nullptr) continue;
      const uint32_t np = cr->npw * cr->nph;
      for (uint32_t p = 0; p < np; ++p) {
        j2k_precinct *cp = cr->access_precinct(p);
        if (cp == nullptr) continue;
        for (uint8_t b = 0; b < cp->get_num_bands(); ++b) {
          j2k_precinct_subband *cpb = cp->access_pband(b);
          if (cpb == nullptr || !cpb->is_built()) continue;
          const uint32_t num_cblks = cpb->num_codeblock_x * cpb->num_codeblock_y;
          for (uint32_t i = 0; i < num_cblks; ++i) {
            j2k_codeblock *block = cpb->access_codeblock(i);
            if ((block->Cmodes & HT) && block->length == 0 && block->num_passes != 0) block->num_passes = 0;
          }
        }
      }
    }
  }
}

void j2k_tile::set_line_decode_persistent_all(bool on) {
  if (tcomp == nullptr) return;
  for (uint16_t c = 0; c < num_components; ++c) {
    tcomp[c].set_line_decode_persistent(on);
  }
}

void j2k_tile::construct_packets(j2k_main_header &main_header) {
  // derive number of packets needed to be created
  num_packets                = 0;
  uint32_t max_res_precincts = 0;
  uint8_t c_NL;
  uint8_t max_c_NL = 0;

  for (uint16_t c = 0; c < num_components; c++) {
    c_NL     = this->tcomp[c].NL;
    max_c_NL = std::max(c_NL, max_c_NL);
    j2k_resolution *cr;
    for (uint8_t r = 0; r <= c_NL; r++) {
      cr = this->tcomp[c].access_resolution(r);
      num_packets += cr->npw * cr->nph;
      max_res_precincts = std::max(cr->npw * cr->nph, max_res_precincts);
    }
  }
  num_packets *= this->numlayers;
  this->packet = MAKE_UNIQUE<j2c_packet[]>(static_cast<size_t>(num_packets));

  // need to construct a POC marker from progression order value in COD marker
  porder_info.add(0, 0, this->numlayers, static_cast<uint8_t>(max_c_NL + 1), this->num_components,
                  this->progression_order);
  uint8_t PO, RS, RE, r, local_RE;
  uint16_t LYE, CS, CE, c, l;
  uint32_t p;
  bool x_cond, y_cond;
  std::vector<std::vector<std::vector<std::vector<bool>>>> is_packet_created(
      numlayers, std::vector<std::vector<std::vector<bool>>>(
                     max_c_NL + 1U, std::vector<std::vector<bool>>(
                                        num_components, std::vector<bool>(max_res_precincts, false))));

  j2k_resolution *cr  = nullptr;
  j2k_precinct *cp    = nullptr;
  size_t packet_count = 0;
  for (unsigned long i = 0; i < porder_info.nPOC; ++i) {
    RS  = porder_info.RSpoc[i];
    CS  = porder_info.CSpoc[i];
    LYE = std::min(porder_info.LYEpoc[i], numlayers);
    RE  = porder_info.REpoc[i];
    CE  = std::min(porder_info.CEpoc[i], num_components);
    PO  = porder_info.Ppoc[i];
    std::vector<std::vector<uint32_t>> p_x(static_cast<uint32_t>(num_components),
                                           std::vector<uint32_t>(static_cast<uint32_t>(max_c_NL + 1), 0));
    std::vector<std::vector<uint32_t>> p_y(static_cast<uint32_t>(num_components),
                                           std::vector<uint32_t>(static_cast<uint32_t>(max_c_NL + 1), 0));

    element_siz PP, cPP, csub;
    std::vector<uint32_t> x_examin;
    std::vector<uint32_t> y_examin;

    switch (PO) {
      case 0:  // LRCP
        for (l = 0; l < LYE; l++) {
          for (r = RS; r < RE; r++) {
            for (c = CS; c < CE; c++) {
              c_NL = this->tcomp[c].NL;
              if (r <= c_NL) {
                cr = this->tcomp[c].access_resolution(r);
                if (!cr->is_empty) {
                  for (p = 0; p < cr->npw * cr->nph; p++) {
                    cp = cr->access_precinct(p);
                    if (!is_packet_created[l][r][c][p]) {
                      this->packet[packet_count++]  = j2c_packet(l, r, c, p, cp, cr->num_bands);
                      is_packet_created[l][r][c][p] = true;
                    }
                  }
                }
              }
            }
          }
        }
        break;
      case 1:  // RLCP
        for (r = RS; r < RE; r++) {
          for (l = 0; l < LYE; l++) {
            for (c = CS; c < CE; c++) {
              c_NL = this->tcomp[c].NL;
              if (r <= c_NL) {
                cr = this->tcomp[c].access_resolution(r);
                if (!cr->is_empty) {
                  for (p = 0; p < cr->npw * cr->nph; p++) {
                    cp = cr->access_precinct(p);
                    if (!is_packet_created[l][r][c][p]) {
                      this->packet[packet_count++]  = j2c_packet(l, r, c, p, cp, cr->num_bands);
                      is_packet_created[l][r][c][p] = true;
                    }
                  }
                }
              }
            }
          }
        }
        break;
      case 2:  // RPCL
        this->find_gcd_of_precinct_size(PP);
        precinct_positions(x_examin, pos0.x, this->pos1.x, PP.x);
        precinct_positions(y_examin, pos0.y, this->pos1.y, PP.y);
        for (r = RS; r < RE; r++) {
          for (uint32_t y : y_examin) {
            for (uint32_t x : x_examin) {
              for (c = CS; c < CE; c++) {
                c_NL = this->tcomp[c].NL;
                if (r <= c_NL) {
                  cPP = this->tcomp[c].get_precinct_size(r);
                  cr  = this->tcomp[c].access_resolution(r);
                  if (!cr->is_empty) {
                    element_siz tr0 = cr->get_pos0();
                    x_cond          = false;
                    y_cond          = false;
                    main_header.SIZ->get_subsampling_factor(csub, c);
                    {
                      const DFS_marker *cdfs = this->tcomp[c].dfs_info;
                      const uint8_t hd = cdfs ? cdfs->hor_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                      const uint8_t vd = cdfs ? cdfs->ver_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                      x_cond                 = is_precinct_start(x, pos0.x, csub.x, cPP.x, hd, tr0.x);
                      y_cond                 = is_precinct_start(y, pos0.y, csub.y, cPP.y, vd, tr0.y);
                    }
                    if (x_cond && y_cond) {
                      p  = p_x[c][r] + p_y[c][r] * cr->npw;
                      cp = cr->access_precinct(p);
                      for (l = 0; l < LYE; l++) {
                        if (!is_packet_created[l][r][c][p]) {
                          this->packet[packet_count++]  = j2c_packet(l, r, c, p, cp, cr->num_bands);
                          is_packet_created[l][r][c][p] = true;
                        }
                      }
                      p_x[c][r] += 1;
                      if (p_x[c][r] == cr->npw) {
                        p_x[c][r] = 0;
                        p_y[c][r] += 1;
                      }
                    }
                  }
                }
              }
            }
          }
        }
        break;
      case 3:  // PCRL
        this->find_gcd_of_precinct_size(PP);
        precinct_positions(x_examin, pos0.x, this->pos1.x, PP.x);
        precinct_positions(y_examin, pos0.y, this->pos1.y, PP.y);
        for (uint32_t y : y_examin) {
          for (uint32_t x : x_examin) {
            for (c = CS; c < CE; c++) {
              c_NL     = this->tcomp[c].NL;
              local_RE = ((c_NL + 1) < RE) ? static_cast<uint8_t>(c_NL + 1U) : RE;
              for (r = RS; r < local_RE; r++) {
                cPP = this->tcomp[c].get_precinct_size(r);
                cr  = this->tcomp[c].access_resolution(r);
                if (!cr->is_empty) {
                  element_siz tr0 = cr->get_pos0();
                  x_cond          = false;
                  y_cond          = false;
                  main_header.SIZ->get_subsampling_factor(csub, c);
                  {
                    const DFS_marker *cdfs = this->tcomp[c].dfs_info;
                    const uint8_t hd = cdfs ? cdfs->hor_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                    const uint8_t vd = cdfs ? cdfs->ver_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                    x_cond                 = is_precinct_start(x, pos0.x, csub.x, cPP.x, hd, tr0.x);
                    y_cond                 = is_precinct_start(y, pos0.y, csub.y, cPP.y, vd, tr0.y);
                  }
                  if (x_cond && y_cond) {
                    p  = p_x[c][r] + p_y[c][r] * cr->npw;
                    cp = cr->access_precinct(p);
                    for (l = 0; l < LYE; l++) {
                      if (!is_packet_created[l][r][c][p]) {
                        this->packet[packet_count++]  = j2c_packet(l, r, c, p, cp, cr->num_bands);
                        is_packet_created[l][r][c][p] = true;
                      }
                    }
                    p_x[c][r] += 1;
                    if (p_x[c][r] == cr->npw) {
                      p_x[c][r] = 0;
                      p_y[c][r] += 1;
                    }
                  }
                }
              }
            }
          }
        }
        break;
      case 4:  // CPRL
        this->find_gcd_of_precinct_size(PP);
        precinct_positions(x_examin, pos0.x, this->pos1.x, PP.x);
        precinct_positions(y_examin, pos0.y, this->pos1.y, PP.y);
        for (c = CS; c < CE; c++) {
          c_NL     = this->tcomp[c].NL;
          local_RE = ((c_NL + 1) < RE) ? static_cast<uint8_t>(c_NL + 1U) : RE;
          for (uint32_t y : y_examin) {
            for (uint32_t x : x_examin) {
              for (r = RS; r < local_RE; r++) {
                cPP = this->tcomp[c].get_precinct_size(r);
                cr  = this->tcomp[c].access_resolution(r);
                if (!cr->is_empty) {
                  element_siz tr0 = cr->get_pos0();
                  x_cond          = false;
                  y_cond          = false;
                  main_header.SIZ->get_subsampling_factor(csub, c);
                  {
                    const DFS_marker *cdfs = this->tcomp[c].dfs_info;
                    const uint8_t hd = cdfs ? cdfs->hor_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                    const uint8_t vd = cdfs ? cdfs->ver_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                    x_cond                 = is_precinct_start(x, pos0.x, csub.x, cPP.x, hd, tr0.x);
                    y_cond                 = is_precinct_start(y, pos0.y, csub.y, cPP.y, vd, tr0.y);
                  }
                  if (x_cond && y_cond) {
                    p  = p_x[c][r] + p_y[c][r] * cr->npw;
                    cp = cr->access_precinct(p);
                    for (l = 0; l < LYE; l++) {
                      if (!is_packet_created[l][r][c][p]) {
                        this->packet[packet_count++]  = j2c_packet(l, r, c, p, cp, cr->num_bands);
                        is_packet_created[l][r][c][p] = true;
                      }
                    }
                    p_x[c][r] += 1;
                    if (p_x[c][r] == cr->npw) {
                      p_x[c][r] = 0;
                      p_y[c][r] += 1;
                    }
                  }
                }
              }
            }
          }
        }
        break;
      case 5:  // PRCL (ISO/IEC 15444-2, I.2.6): position-resolution level-component-layer.
               // RPCL body with the resolution loop nested inside the spatial (y, x) loops.
        this->find_gcd_of_precinct_size(PP);
        precinct_positions(x_examin, pos0.x, this->pos1.x, PP.x);
        precinct_positions(y_examin, pos0.y, this->pos1.y, PP.y);
        for (uint32_t y : y_examin) {
          for (uint32_t x : x_examin) {
            for (r = RS; r < RE; r++) {
              for (c = CS; c < CE; c++) {
                c_NL = this->tcomp[c].NL;
                if (r <= c_NL) {
                  cPP = this->tcomp[c].get_precinct_size(r);
                  cr  = this->tcomp[c].access_resolution(r);
                  if (!cr->is_empty) {
                    element_siz tr0 = cr->get_pos0();
                    x_cond          = false;
                    y_cond          = false;
                    main_header.SIZ->get_subsampling_factor(csub, c);
                    {
                      const DFS_marker *cdfs = this->tcomp[c].dfs_info;
                      const uint8_t hd = cdfs ? cdfs->hor_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                      const uint8_t vd = cdfs ? cdfs->ver_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                      x_cond                 = is_precinct_start(x, pos0.x, csub.x, cPP.x, hd, tr0.x);
                      y_cond                 = is_precinct_start(y, pos0.y, csub.y, cPP.y, vd, tr0.y);
                    }
                    if (x_cond && y_cond) {
                      p  = p_x[c][r] + p_y[c][r] * cr->npw;
                      cp = cr->access_precinct(p);
                      for (l = 0; l < LYE; l++) {
                        if (!is_packet_created[l][r][c][p]) {
                          this->packet[packet_count++]  = j2c_packet(l, r, c, p, cp, cr->num_bands);
                          is_packet_created[l][r][c][p] = true;
                        }
                      }
                      p_x[c][r] += 1;
                      if (p_x[c][r] == cr->npw) {
                        p_x[c][r] = 0;
                        p_y[c][r] += 1;
                      }
                    }
                  }
                }
              }
            }
          }
        }
        break;
      default:
        open_htj2k::detail::fail(
            "Progression order number shall be in the range from 0 "
            "to 5");
    }
  }
}

void j2k_tile::write_packets(j2c_dst_memory &outbuf) {
  for (size_t i = 0; i < this->num_tile_part; ++i) {
    j2k_tile_part *tp = this->tile_part[i].get();
    // set tile-part length
    this->tile_part[0]->header->SOT.set_tile_part_length(
        this->length + static_cast<uint32_t>(6 * this->num_packets * this->is_use_SOP()));
    tp->header->SOT.write(outbuf);
    // write packets
    for (size_t n = 0; n < static_cast<size_t>(this->num_packets); ++n) {
      if (this->is_use_SOP()) {
        outbuf.put_word(_SOP);
        outbuf.put_word(0x0004);
        outbuf.put_word(static_cast<uint16_t>(n % 65536));
      }
      outbuf.put_N_bytes(this->packet[n].buf.get(), static_cast<uint32_t>(this->packet[n].length));
    }
  }
}

namespace {
struct file_sink {
  std::ofstream &out;
  explicit file_sink(std::ofstream &o) : out(o) {}
  void put_byte(uint8_t b) { out.put(static_cast<char>(b)); }
  void put_word(uint16_t w) {
    put_byte(static_cast<uint8_t>(w >> 8));
    put_byte(static_cast<uint8_t>(w & 0xFF));
  }
  void put_dword(uint32_t d) {
    put_word(static_cast<uint16_t>(d >> 16));
    put_word(static_cast<uint16_t>(d & 0xFFFF));
  }
  void put_N_bytes(const uint8_t *src, uint32_t length) {
    out.write(reinterpret_cast<const char *>(src), static_cast<std::streamsize>(length));
  }
  void mark() {}
};
struct mem_sink {
  uint8_t *ptr;
  explicit mem_sink(uint8_t *p) : ptr(p) {}
  void put_byte(uint8_t b) { *ptr++ = b; }
  void put_word(uint16_t w) {
    *ptr++ = static_cast<uint8_t>(w >> 8);
    *ptr++ = static_cast<uint8_t>(w & 0xFF);
  }
  void put_dword(uint32_t d) {
    put_word(static_cast<uint16_t>(d >> 16));
    put_word(static_cast<uint16_t>(d & 0xFFFF));
  }
  void put_N_bytes(const uint8_t *src, uint32_t length) {
    std::memcpy(ptr, src, length);
    ptr += length;
  }
  void mark() {}
};
// Counts the bytes written and notes where each packet starts (for the PLT marker segments).
struct counting_sink {
  size_t n = 0;
  std::vector<size_t> starts;
  void put_byte(uint8_t) { ++n; }
  void put_word(uint16_t) { n += 2; }
  void put_dword(uint32_t) { n += 4; }
  void put_N_bytes(const uint8_t *, uint32_t length) { n += length; }
  void mark() { starts.push_back(n); }
};
}  // namespace

// Sinks that can note where a packet starts (the counting one) do; the others need not.
template <typename Sink>
static auto mark_packet(Sink &s, int) -> decltype(s.mark(), void()) {
  s.mark();
}
template <typename Sink>
static void mark_packet(Sink &, long) {}

template <typename Sink>
static void write_precinct_data(Sink &sink, j2k_precinct *cp, uint8_t num_bands, uint16_t layer,
                                uint16_t num_layers) {
  if (num_layers == 1) {
    sink.put_N_bytes(cp->packet_header.get(), cp->packet_header_length);
    for (uint8_t b = 0; b < num_bands; ++b) {
      j2k_precinct_subband *cpb = cp->access_pband(b);
      const uint32_t num_cblks  = cpb->num_codeblock_x * cpb->num_codeblock_y;
      for (uint32_t block_index = 0; block_index < num_cblks; ++block_index) {
        j2k_codeblock *block = cpb->access_codeblock(block_index);
        if (block->length > 0) sink.put_N_bytes(block->get_compressed_data(), block->length);
      }
    }
    return;
  }
  const uint32_t h0 = layer ? cp->layer_header_end[layer - 1U] : 0;
  sink.put_N_bytes(cp->packet_header.get() + h0, cp->layer_header_end[layer] - h0);
  for (uint8_t b = 0; b < num_bands; ++b) {
    j2k_precinct_subband *cpb = cp->access_pband(b);
    if (!cpb->contributes(layer)) continue;  // no code-block has bytes in this layer
    const uint32_t num_cblks = cpb->num_codeblock_x * cpb->num_codeblock_y;
    for (uint32_t block_index = 0; block_index < num_cblks; ++block_index) {
      j2k_codeblock *block = cpb->access_codeblock(block_index);
      uint32_t start = 0, len = 0;
      block->layer_bytes(layer, start, len);
      if (len > 0) sink.put_N_bytes(block->get_compressed_data() + start, len);
    }
  }
}

template <typename Sink>
void j2k_tile::write_packets_direct_impl(j2k_main_header &main_header, Sink &sink) {
  uint8_t c_NL;
  uint8_t max_c_NL  = 0;
  this->num_packets = 0;
  for (uint16_t c = 0; c < num_components; c++) {
    c_NL     = this->tcomp[c].NL;
    max_c_NL = std::max(c_NL, max_c_NL);
    for (uint8_t r = 0; r <= c_NL; r++) {
      j2k_resolution *cr = this->tcomp[c].access_resolution(r);
      this->num_packets += cr->npw * cr->nph;
    }
  }
  this->num_packets *= this->numlayers;

  j2k_tile_part *tp           = this->tile_part[0].get();
  const uint32_t sop_overhead = static_cast<uint32_t>(6 * this->num_packets * this->is_use_SOP());
  tp->header->SOT.set_tile_part_length(this->length + sop_overhead
                                       + static_cast<uint32_t>(tph_bytes.size()));

  sink.put_word(_SOT);
  sink.put_word(0x000A);  // Lsot = 10
  sink.put_word(static_cast<uint16_t>(this->index));
  sink.put_dword(tp->header->SOT.get_tile_part_length());
  sink.put_byte(0);  // TPsot
  sink.put_byte(1);  // TNsot
  for (uint8_t b : tph_bytes) sink.put_byte(b);
  sink.put_word(_SOD);

  porder_info.add(0, 0, this->numlayers, static_cast<uint8_t>(max_c_NL + 1), this->num_components,
                  this->progression_order);

  uint32_t packet_seq = 0;
  auto emit_sop       = [&](Sink &s) {
    mark_packet(s, 0);
    if (this->is_use_SOP()) {
      s.put_word(_SOP);
      s.put_word(0x0004);
      s.put_word(static_cast<uint16_t>(packet_seq % 65536));
    }
    ++packet_seq;
  };

  // One "done" flag per packet of the tile, as in create_tile_buf(): packet (l, r, c, p) has
  // flag l * tile_precincts + prc_base[c * (max_c_NL + 1) + r] + p.  (A 4-D array with every
  // resolution of every component sized for the largest one takes layers x resolutions x
  // components vectors, whatever the number of packets: the transcoder writes tiles whose
  // counts come from its input.)
  const size_t res_stride = static_cast<size_t>(max_c_NL) + 1U;
  std::vector<size_t> prc_base(static_cast<size_t>(num_components) * res_stride, 0);
  size_t tile_precincts = 0;
  for (uint16_t cc = 0; cc < num_components; cc++) {
    for (uint8_t rr = 0; rr <= this->tcomp[cc].NL; rr++) {
      const j2k_resolution *res      = this->tcomp[cc].access_resolution(rr);
      prc_base[cc * res_stride + rr] = tile_precincts;
      tile_precincts += static_cast<size_t>(res->npw) * res->nph;
    }
  }
  std::vector<bool> packet_done(tile_precincts * numlayers, false);
  struct packet_done_flags {
    std::vector<bool> &flags;
    const std::vector<size_t> &base;
    size_t tile_precincts, res_stride;
    // is_packet_done[l][r][c][p]
    struct at_l {
      const packet_done_flags &f;
      size_t l;
      struct at_r {
        const packet_done_flags &f;
        size_t l, r;
        struct at_c {
          const packet_done_flags &f;
          size_t l, r, c;
          std::vector<bool>::reference operator[](size_t p) const {
            return f.flags[l * f.tile_precincts + f.base[c * f.res_stride + r] + p];
          }
        };
        at_c operator[](size_t c) const { return at_c{f, l, r, c}; }
      };
      at_r operator[](size_t r) const { return at_r{f, l, r}; }
    };
    at_l operator[](size_t l) const { return at_l{*this, l}; }
  } is_packet_done{packet_done, prc_base, tile_precincts, res_stride};

  uint8_t PO, RS, RE, r, local_RE;
  uint16_t LYE, CS, CE, c, l;
  uint32_t p;
  bool x_cond, y_cond;
  j2k_resolution *cr;
  j2k_precinct *cp;

  for (unsigned long i = 0; i < porder_info.nPOC; ++i) {
    RS  = porder_info.RSpoc[i];
    CS  = porder_info.CSpoc[i];
    LYE = std::min(porder_info.LYEpoc[i], numlayers);
    RE  = porder_info.REpoc[i];
    CE  = std::min(porder_info.CEpoc[i], num_components);
    PO  = porder_info.Ppoc[i];
    std::vector<std::vector<uint32_t>> p_x(num_components, std::vector<uint32_t>(max_c_NL + 1U, 0));
    std::vector<std::vector<uint32_t>> p_y(num_components, std::vector<uint32_t>(max_c_NL + 1U, 0));
    element_siz PP, cPP, csub;
    std::vector<uint32_t> x_examin;
    std::vector<uint32_t> y_examin;

    switch (PO) {
      case 0:  // LRCP
        for (l = 0; l < LYE; l++) {
          for (r = RS; r < RE; r++) {
            for (c = CS; c < CE; c++) {
              c_NL = this->tcomp[c].NL;
              if (r <= c_NL) {
                cr = this->tcomp[c].access_resolution(r);
                if (!cr->is_empty) {
                  for (p = 0; p < cr->npw * cr->nph; p++) {
                    if (!is_packet_done[l][r][c][p]) {
                      cp = cr->access_precinct(p);
                      emit_sop(sink);
                      write_precinct_data(sink, cp, cr->num_bands, l, numlayers);
                      is_packet_done[l][r][c][p] = true;
                    }
                  }
                }
              }
            }
          }
        }
        break;
      case 1:  // RLCP
        for (r = RS; r < RE; r++) {
          for (l = 0; l < LYE; l++) {
            for (c = CS; c < CE; c++) {
              c_NL = this->tcomp[c].NL;
              if (r <= c_NL) {
                cr = this->tcomp[c].access_resolution(r);
                if (!cr->is_empty) {
                  for (p = 0; p < cr->npw * cr->nph; p++) {
                    if (!is_packet_done[l][r][c][p]) {
                      cp = cr->access_precinct(p);
                      emit_sop(sink);
                      write_precinct_data(sink, cp, cr->num_bands, l, numlayers);
                      is_packet_done[l][r][c][p] = true;
                    }
                  }
                }
              }
            }
          }
        }
        break;
      case 2: {  // RPCL
        this->find_gcd_of_precinct_size(PP);
        precinct_positions(x_examin, pos0.x, this->pos1.x, PP.x);
        precinct_positions(y_examin, pos0.y, this->pos1.y, PP.y);
        for (r = RS; r < RE; r++) {
          for (uint32_t y : y_examin) {
            for (uint32_t x : x_examin) {
              for (c = CS; c < CE; c++) {
                c_NL = this->tcomp[c].NL;
                if (r <= c_NL) {
                  cPP = this->tcomp[c].get_precinct_size(r);
                  cr  = this->tcomp[c].access_resolution(r);
                  if (!cr->is_empty) {
                    element_siz tr0 = cr->get_pos0();
                    x_cond          = false;
                    y_cond          = false;
                    main_header.SIZ->get_subsampling_factor(csub, c);
                    {
                      const DFS_marker *cdfs = this->tcomp[c].dfs_info;
                      const uint8_t hd = cdfs ? cdfs->hor_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                      const uint8_t vd = cdfs ? cdfs->ver_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                      x_cond                 = is_precinct_start(x, pos0.x, csub.x, cPP.x, hd, tr0.x);
                      y_cond                 = is_precinct_start(y, pos0.y, csub.y, cPP.y, vd, tr0.y);
                    }
                    if (x_cond && y_cond) {
                      p  = p_x[c][r] + p_y[c][r] * cr->npw;
                      cp = cr->access_precinct(p);
                      for (l = 0; l < LYE; l++) {
                        if (!is_packet_done[l][r][c][p]) {
                          emit_sop(sink);
                          write_precinct_data(sink, cp, cr->num_bands, l, numlayers);
                          is_packet_done[l][r][c][p] = true;
                        }
                      }
                      p_x[c][r] += 1;
                      if (p_x[c][r] == cr->npw) {
                        p_x[c][r] = 0;
                        p_y[c][r] += 1;
                      }
                    }
                  }
                }
              }
            }
          }
        }
        break;
      }
      case 3: {  // PCRL
        this->find_gcd_of_precinct_size(PP);
        precinct_positions(x_examin, pos0.x, this->pos1.x, PP.x);
        precinct_positions(y_examin, pos0.y, this->pos1.y, PP.y);
        for (uint32_t y : y_examin) {
          for (uint32_t x : x_examin) {
            for (c = CS; c < CE; c++) {
              c_NL     = this->tcomp[c].NL;
              local_RE = ((c_NL + 1) < RE) ? static_cast<uint8_t>(c_NL + 1U) : RE;
              for (r = RS; r < local_RE; r++) {
                cPP = this->tcomp[c].get_precinct_size(r);
                cr  = this->tcomp[c].access_resolution(r);
                if (!cr->is_empty) {
                  element_siz tr0 = cr->get_pos0();
                  x_cond          = false;
                  y_cond          = false;
                  main_header.SIZ->get_subsampling_factor(csub, c);
                  {
                    const DFS_marker *cdfs = this->tcomp[c].dfs_info;
                    const uint8_t hd = cdfs ? cdfs->hor_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                    const uint8_t vd = cdfs ? cdfs->ver_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                    x_cond                 = is_precinct_start(x, pos0.x, csub.x, cPP.x, hd, tr0.x);
                    y_cond                 = is_precinct_start(y, pos0.y, csub.y, cPP.y, vd, tr0.y);
                  }
                  if (x_cond && y_cond) {
                    p  = p_x[c][r] + p_y[c][r] * cr->npw;
                    cp = cr->access_precinct(p);
                    for (l = 0; l < LYE; l++) {
                      if (!is_packet_done[l][r][c][p]) {
                        emit_sop(sink);
                        write_precinct_data(sink, cp, cr->num_bands, l, numlayers);
                        is_packet_done[l][r][c][p] = true;
                      }
                    }
                    p_x[c][r] += 1;
                    if (p_x[c][r] == cr->npw) {
                      p_x[c][r] = 0;
                      p_y[c][r] += 1;
                    }
                  }
                }
              }
            }
          }
        }
        break;
      }
      case 4: {  // CPRL
        this->find_gcd_of_precinct_size(PP);
        precinct_positions(x_examin, pos0.x, this->pos1.x, PP.x);
        precinct_positions(y_examin, pos0.y, this->pos1.y, PP.y);
        for (c = CS; c < CE; c++) {
          c_NL     = this->tcomp[c].NL;
          local_RE = ((c_NL + 1) < RE) ? static_cast<uint8_t>(c_NL + 1U) : RE;
          for (uint32_t y : y_examin) {
            for (uint32_t x : x_examin) {
              for (r = RS; r < local_RE; r++) {
                cPP = this->tcomp[c].get_precinct_size(r);
                cr  = this->tcomp[c].access_resolution(r);
                if (!cr->is_empty) {
                  element_siz tr0 = cr->get_pos0();
                  x_cond          = false;
                  y_cond          = false;
                  main_header.SIZ->get_subsampling_factor(csub, c);
                  {
                    const DFS_marker *cdfs = this->tcomp[c].dfs_info;
                    const uint8_t hd = cdfs ? cdfs->hor_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                    const uint8_t vd = cdfs ? cdfs->ver_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                    x_cond                 = is_precinct_start(x, pos0.x, csub.x, cPP.x, hd, tr0.x);
                    y_cond                 = is_precinct_start(y, pos0.y, csub.y, cPP.y, vd, tr0.y);
                  }
                  if (x_cond && y_cond) {
                    p  = p_x[c][r] + p_y[c][r] * cr->npw;
                    cp = cr->access_precinct(p);
                    for (l = 0; l < LYE; l++) {
                      if (!is_packet_done[l][r][c][p]) {
                        emit_sop(sink);
                        write_precinct_data(sink, cp, cr->num_bands, l, numlayers);
                        is_packet_done[l][r][c][p] = true;
                      }
                    }
                    p_x[c][r] += 1;
                    if (p_x[c][r] == cr->npw) {
                      p_x[c][r] = 0;
                      p_y[c][r] += 1;
                    }
                  }
                }
              }
            }
          }
        }
        break;
      }
      case 5: {  // PRCL (ISO/IEC 15444-2, I.2.6): position-resolution level-component-layer.
                 // RPCL body with the resolution loop nested inside the spatial (y, x) loops.
        this->find_gcd_of_precinct_size(PP);
        precinct_positions(x_examin, pos0.x, this->pos1.x, PP.x);
        precinct_positions(y_examin, pos0.y, this->pos1.y, PP.y);
        for (uint32_t y : y_examin) {
          for (uint32_t x : x_examin) {
            for (r = RS; r < RE; r++) {
              for (c = CS; c < CE; c++) {
                c_NL = this->tcomp[c].NL;
                if (r <= c_NL) {
                  cPP = this->tcomp[c].get_precinct_size(r);
                  cr  = this->tcomp[c].access_resolution(r);
                  if (!cr->is_empty) {
                    element_siz tr0 = cr->get_pos0();
                    x_cond          = false;
                    y_cond          = false;
                    main_header.SIZ->get_subsampling_factor(csub, c);
                    {
                      const DFS_marker *cdfs = this->tcomp[c].dfs_info;
                      const uint8_t hd = cdfs ? cdfs->hor_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                      const uint8_t vd = cdfs ? cdfs->ver_depth[c_NL - r] : static_cast<uint8_t>(c_NL - r);
                      x_cond                 = is_precinct_start(x, pos0.x, csub.x, cPP.x, hd, tr0.x);
                      y_cond                 = is_precinct_start(y, pos0.y, csub.y, cPP.y, vd, tr0.y);
                    }
                    if (x_cond && y_cond) {
                      p  = p_x[c][r] + p_y[c][r] * cr->npw;
                      cp = cr->access_precinct(p);
                      for (l = 0; l < LYE; l++) {
                        if (!is_packet_done[l][r][c][p]) {
                          emit_sop(sink);
                          write_precinct_data(sink, cp, cr->num_bands, l, numlayers);
                          is_packet_done[l][r][c][p] = true;
                        }
                      }
                      p_x[c][r] += 1;
                      if (p_x[c][r] == cr->npw) {
                        p_x[c][r] = 0;
                        p_y[c][r] += 1;
                      }
                    }
                  }
                }
              }
            }
          }
        }
        break;
      }
      default:
        open_htj2k::detail::fail(
            "Progression order number shall be in the range from 0 "
            "to 5");
    }
  }
}

void j2k_tile::write_packets_direct(j2k_main_header &main_header, j2c_dst_memory &outbuf) {
  write_packets_direct_impl(main_header, outbuf);
}

void j2k_tile::write_packets_direct(j2k_main_header &main_header, std::ofstream &outfile) {
  file_sink sink(outfile);
  write_packets_direct_impl(main_header, sink);
}

std::vector<uint32_t> j2k_tile::get_packet_lengths(j2k_main_header &main_header) {
  counting_sink sink;
  write_packets_direct_impl(main_header, sink);
  std::vector<uint32_t> lengths;
  for (size_t i = 0; i < sink.starts.size(); ++i) {
    const size_t end = (i + 1 < sink.starts.size()) ? sink.starts[i + 1] : sink.n;
    lengths.push_back(static_cast<uint32_t>(end - sink.starts[i]));
  }
  return lengths;
}

size_t j2k_tile::write_packets_direct(j2k_main_header &main_header, uint8_t *dst) {
  mem_sink sink(dst);
  write_packets_direct_impl(main_header, sink);
  return static_cast<size_t>(sink.ptr - dst);
}

void j2k_tile::read_packet(j2k_precinct *current_precint, j2k_resolution *cr, uint16_t c, uint16_t layer,
                           bool skip_body) {
  const uint8_t num_band               = cr->num_bands;
  OPENHTJ2K_MAYBE_UNUSED uint16_t Nsop = 0;
  uint16_t Lsop;
  // On a truncated codestream the reader hands out zero padding, so the
  // delimiters below are absent rather than wrong: reporting them as corrupt
  // markers would turn a partial decode into a hard failure.
  // SOP marker segments are allowed, not required: each packet may or may not have one
  // (ISO/IEC 15444-1, A.8.1).  With the packet headers in PPM or PPT markers, it sits
  // before the packet body.
  if (use_SOP && !this->tile_buf->is_past_end() && this->tile_buf->peek_word() == _SOP) {
    this->tile_buf->get_word();
    Lsop = this->tile_buf->get_word();
    Nsop = this->tile_buf->get_word();
    if (this->tile_buf->is_past_end()) {
      data_missing_ = true;  // the codestream ends inside the SOP marker segment
    } else if (Lsop != 4) {
      open_htj2k::detail::fail("illegal Lsop value %d is found", Lsop);
    }
  }

  // The code-blocks this packet gives passes to; none until its header says so.
  packet_blocks_.clear();
  packet_band_end_.assign(num_band, 0);

  uint8_t bit = this->packet_header->get_bit();
  if (bit == 0) {                       // if 0, empty packet
    // or no packet at all: the codestream ended before it.
    if (this->packet_header->is_past_end()) data_missing_ = true;
    this->packet_header->flush_bits();  // flushing remaining bits of packet header
    if (use_EPH && !this->packet_header->is_past_end()) {
      uint16_t word = this->packet_header->get_word();
      if (this->packet_header->is_past_end()) {
        data_missing_ = true;  // the codestream ends inside the EPH marker
      } else if (word != _EPH) {
        open_htj2k::detail::fail("Expected EPH marker but %04X is found", word);
      }
    }
    return;
  }
  j2k_precinct_subband *cpb;
  // uint32_t num_bytes;
  for (uint8_t b = 0; b < num_band; b++) {
    cpb = current_precint->access_pband(b);  //&current_precint->pband[b];
    if (!cpb->is_built()) {
      // The first packet of this precinct that is not empty: build its code-blocks.
      const j2k_tile_component &tc = this->tcomp[c];
      charge_structure(cpb->codeblock_state_bytes(numlayers, false), "the code-blocks of a precinct");
      cpb->build_codeblocks(*cr->access_subband(b), numlayers, tc.get_built_cb_size(),
                            tc.get_built_Cmodes(), false);
    }
    cpb->parse_packet_header(this->packet_header, layer, this->Ccap15, packet_blocks_);
    packet_band_end_[b] = static_cast<uint32_t>(packet_blocks_.size());
  }
  // if the last byte of a packet header is 0xFF, one bit shall be read.
  this->packet_header->check_last_FF();
  this->packet_header->flush_bits();
  // check EPH
  if (use_EPH && !this->packet_header->is_past_end()) {
    uint16_t word = this->packet_header->get_word();
    if (!this->packet_header->is_past_end() && word != _EPH) {
      open_htj2k::detail::fail("Expected EPH marker but %04X is found", word);
    }
  }
  // The header ran past the end of the data (the codestream ends inside it, or inside the
  // EPH marker after it).
  if (this->packet_header->is_past_end()) data_missing_ = true;

  // With the packet headers in PPM or PPT markers, the body is the first thing this packet
  // reads from the tile-part bodies: one that begins the next tile-part starts in the next
  // node of tile_buf, which the code-block readers below do not move to by themselves.
  if (this->packet_header != this->tile_buf.get()) this->tile_buf->skip_exhausted_node();

  // The packet body holds the bytes of the code-blocks the header gave passes to, in the
  // order of the header; the other code-blocks of the precinct have nothing in it.
  j2k_codeblock *block;
  uint32_t at = 0;
  for (uint8_t b = 0; b < num_band; b++) {
    cpb = current_precint->access_pband(b);  //&current_precint->pband[b];
    for (; at < packet_band_end_[b]; ++at) {
      block = cpb->access_codeblock(packet_blocks_[at]);
      if (skip_body) {
        block->skip_compressed_buffer(this->tile_buf.get(), layer);
      } else if (block->create_compressed_buffer(this->tile_buf.get(), layer)) {
        data_missing_ = true;
        cut_blocks_.push_back(block);
      }
    }
  }
}

void j2k_tile::find_gcd_of_precinct_size(element_siz &out) {
  element_siz PP;
  uint8_t PPx = 16, PPy = 16;
  for (uint16_t c = 0; c < num_components; c++) {
    for (uint8_t r = 0; r <= this->tcomp[c].get_dwt_levels(); r++) {
      PP  = this->tcomp[c].get_precinct_size(r);
      PPx = (PPx > PP.x) ? static_cast<uint8_t>(PP.x) : PPx;
      PPy = (PPy > PP.y) ? static_cast<uint8_t>(PP.y) : PPy;
    }
  }
  out.x = PPx;
  out.y = PPy;
}

void j2k_tile::ycbcr_to_rgb() {
  if (num_components < 3 || !MCT) {
    return;
  }
  uint8_t transformation;
  transformation = this->tcomp[0].get_transformation();
  assert(transformation == this->tcomp[1].get_transformation());
  assert(transformation == this->tcomp[2].get_transformation());

  element_siz tc0       = this->tcomp[0].get_pos0();
  element_siz tc1       = this->tcomp[0].get_pos1();
  const uint32_t width  = tc1.x - tc0.x;
  const uint32_t height = tc1.y - tc0.y;
  const uint32_t stride = round_up(width, 32U);

  // Access the float resolution buffers directly (avoiding the int32 intermediate copy)
  const uint8_t NL0 = tcomp[0].get_dwt_levels();
  const uint8_t NL1 = tcomp[1].get_dwt_levels();
  const uint8_t NL2 = tcomp[2].get_dwt_levels();
  sprec_t *sp0      = tcomp[0].access_resolution(static_cast<uint8_t>(NL0 - reduce_NL))->i_samples;
  sprec_t *sp1      = tcomp[1].access_resolution(static_cast<uint8_t>(NL1 - reduce_NL))->i_samples;
  sprec_t *sp2      = tcomp[2].access_resolution(static_cast<uint8_t>(NL2 - reduce_NL))->i_samples;

  // ATK (transformation>=2) is irreversible → use ICT (index 0), same as irrev97.
  // Dispatch table has only 2 entries (0=irrev, 1=rev); never index with raw transformation.
  const uint8_t ct_idx = (transformation == 1) ? 1 : 0;
  cvt_ycbcr_to_rgb_float[ct_idx](sp0, sp1, sp2, width, height, stride);
}

namespace {
// DC offset and clamping range of a component's int32_t output samples, computed in 64
// bits so that no bit depth makes a 32-bit shift overflow (openhtj2k_decoder_impl
// refuses samples deeper than 30 bits unsigned and 31 bits signed).
struct sample_range {
  int32_t dc, maxval, minval;
};
sample_range output_range(uint8_t bitdepth, bool is_signed) {
  const int64_t half = int64_t{1} << (bitdepth - 1);
  sample_range r;
  r.dc     = is_signed ? 0 : static_cast<int32_t>(half);
  r.maxval = static_cast<int32_t>(is_signed ? half - 1 : 2 * half - 1);
  r.minval = is_signed ? static_cast<int32_t>(-half) : 0;
  return r;
}
}  // namespace

void j2k_tile::finalize(j2k_main_header &hdr, uint8_t reduce_NL, std::vector<int32_t *> &dst) {
  for (uint16_t c = 0; c < this->num_components; ++c) {
    const sample_range range = output_range(tcomp[c].bitdepth, hdr.SIZ->is_signed(c));
    const int32_t DC_OFFSET  = range.dc;
    const int32_t MAXVAL     = range.maxval;
    const int32_t MINVAL     = range.minval;

    element_siz siz, Osiz, Rsiz, csize;
    hdr.SIZ->get_image_size(siz);
    hdr.SIZ->get_image_origin(Osiz);
    hdr.SIZ->get_subsampling_factor(Rsiz, c);
    const uint32_t x0     = ceil_int(Osiz.x, Rsiz.x);
    const uint32_t y0     = ceil_int(Osiz.y, Rsiz.y);
    const uint32_t x1     = ceil_int(siz.x, Rsiz.x);
    const element_siz tc0 = tcomp[c].get_pos0();
    tcomp[c].get_size(csize);
    const uint32_t in_stride = round_up(csize.x, 32U);
    const uint32_t in_height = csize.y;
    const uint32_t x_offset  = tc0.x - ceil_int(x0, (1U << reduce_NL));
    const uint32_t y_offset  = tc0.y - ceil_int(y0, (1U << reduce_NL));

    const uint32_t out_stride = reduced_extent(x0, x1, reduce_NL);

    // Lossy samples are in Q(FRACBITS) units; finalize_f32_to_i32 rounds them to the
    // nearest output LSB (finalize_round, color.hpp).  A reversible transform leaves
    // integer-valued floats, which the same formula with scale 1 reproduces exactly.
    const int16_t downshift =
        (tcomp[c].transformation == 1) ? 0 : static_cast<int16_t>(FRACBITS - tcomp[c].bitdepth);
    const float scale = finalize_scale(downshift);
    // Read directly from the float resolution buffer (avoiding the int32 intermediate copy)
    const uint8_t NL_c  = tcomp[c].get_dwt_levels();
    j2k_resolution *cr  = tcomp[c].access_resolution(static_cast<uint8_t>(NL_c - reduce_NL));
    sprec_t *const src  = cr->i_samples;
    int32_t *const cdst = dst[c];
    for (uint32_t y = 0; y < in_height; ++y) {
      open_htj2k::finalize_f32_to_i32(src + y * in_stride, cdst + x_offset + (y + y_offset) * out_stride,
                                      csize.x, scale, DC_OFFSET, MAXVAL, MINVAL);
    }
  }
}

bool j2k_tile::has_samples(uint8_t reduce_NL_val) {
  for (uint16_t c = 0; c < num_components; ++c) {
    const uint8_t NL_c   = tcomp[c].get_dwt_levels();
    j2k_resolution *cr   = tcomp[c].access_resolution(static_cast<uint8_t>(NL_c - reduce_NL_val));
    const element_siz p0 = cr->get_pos0();
    const element_siz p1 = cr->get_pos1();
    if (p1.x > p0.x && p1.y > p0.y) return true;
  }
  return false;
}

// ─────────────────────────────────────────────────────────────────────────────
// Line-based decode: lazy IDWT + per-row YCbCr→RGB + float→int32 conversion.
// Must be called after create_tile_buf() (packets already parsed).
// Does NOT call decode() / ycbcr_to_rgb() / finalize().
// ─────────────────────────────────────────────────────────────────────────────
void j2k_tile::decode_line_based(j2k_main_header &hdr, uint8_t reduce_NL_val, std::vector<int32_t *> &dst) {
  OPENHTJ2K_TILE_INLINE_SCOPE();
  // Without samples the rows below would still be gone through, one by one, for nothing:
  // tiles one sample wide of components subsampled by 255 are mostly such tiles.
  if (!has_samples(reduce_NL_val)) return;
  const uint16_t NC = num_components;

  // Pre-compute per-component output mapping parameters (same logic as finalize()).
  struct CInfo {
    int32_t DC_OFFSET, MAXVAL, MINVAL;
    int16_t downshift;
    float scale;
    uint32_t csize_x, csize_y;
    uint32_t x_offset, y_offset, out_stride;
    int32_t *cdst;
  };
  std::vector<CInfo> ci(NC);
  for (uint16_t c = 0; c < NC; ++c) {
    CInfo &I         = ci[c];
    const uint8_t bd = tcomp[c].bitdepth;
    const sample_range range = output_range(bd, hdr.SIZ->is_signed(c));
    I.DC_OFFSET              = range.dc;
    I.MAXVAL                 = range.maxval;
    I.MINVAL                 = range.minval;

    element_siz siz, Osiz, Rsiz;
    hdr.SIZ->get_image_size(siz);
    hdr.SIZ->get_image_origin(Osiz);
    hdr.SIZ->get_subsampling_factor(Rsiz, c);
    const uint32_t x0 = ceil_int(Osiz.x, Rsiz.x);
    const uint32_t y0 = ceil_int(Osiz.y, Rsiz.y);
    const uint32_t x1 = ceil_int(siz.x, Rsiz.x);
    // Use the active (reduced) resolution geometry, matching what decode() does when
    // it updates tcomp[c].pos0/pos1 to the active resolution after IDWT.
    const uint8_t NL_c     = tcomp[c].get_dwt_levels();
    j2k_resolution *cr_act = tcomp[c].access_resolution(static_cast<uint8_t>(NL_c - reduce_NL_val));
    const element_siz tc0  = cr_act->get_pos0();
    const element_siz tc1  = cr_act->get_pos1();
    I.csize_x              = tc1.x - tc0.x;
    I.csize_y              = tc1.y - tc0.y;
    I.x_offset             = tc0.x - ceil_int(x0, (1U << reduce_NL_val));
    I.y_offset             = tc0.y - ceil_int(y0, (1U << reduce_NL_val));
    I.out_stride           = reduced_extent(x0, x1, reduce_NL_val);
    I.downshift            = (tcomp[c].transformation == 1) ? 0 : static_cast<int16_t>(FRACBITS - bd);
    I.scale                = finalize_scale(I.downshift);
    I.cdst                 = dst[c];
  }

  // Per-component float row scratch buffers (each sized with SIMD headroom).
  // Only allocated when needed (non-MCT extra components or fallback path).
  std::vector<std::vector<sprec_t>> rows;

  const bool do_mct   = (NC >= 3 && MCT != 0);
  const uint8_t xform = tcomp[0].get_transformation();
  // ATK (xform>=2) is irreversible; dispatch table has only 2 entries (0=irrev, 1=rev).
  const uint8_t xform_ct = (xform == 1) ? 1 : 0;
  const uint32_t mct_w   = ci[0].csize_x;
  sprec_t *mct_scratch0 = nullptr, *mct_scratch1 = nullptr, *mct_scratch2 = nullptr;
  // Released on every way out: a code-block that fails to decode throws from the row loop
  // below (the three rows were lost with each such decode).
  struct free_on_exit {
    sprec_t *&a, *&b, *&c;
    ~free_on_exit() {
      aligned_mem_free(a);
      aligned_mem_free(b);
      aligned_mem_free(c);
    }
  } mct_scratch_guard{mct_scratch0, mct_scratch1, mct_scratch2};
  if (do_mct && xform == 1) {
    const size_t nb = sizeof(sprec_t) * static_cast<size_t>(mct_w + SIMD_PADDING);
    mct_scratch0 = static_cast<sprec_t *>(aligned_mem_alloc(nb, 32));
    mct_scratch1 = static_cast<sprec_t *>(aligned_mem_alloc(nb, 32));
    mct_scratch2 = static_cast<sprec_t *>(aligned_mem_alloc(nb, 32));
  }

  // Pre-build FinalizeParams for the fused MCT+finalize path.
  FinalizeParams fp[3] = {};
  for (uint16_t c = 0; c < std::min(NC, static_cast<uint16_t>(3)); ++c) {
    fp[c].ds     = ci[c].downshift;
    fp[c].scale  = ci[c].scale;
    fp[c].dc     = ci[c].DC_OFFSET;
    fp[c].maxval = ci[c].MAXVAL;
    fp[c].minval = ci[c].MINVAL;
  }

  // Allocate scratch rows only for components not covered by the fused MCT path.
  const uint16_t first_non_mct = do_mct ? 3 : 0;
  rows.resize(NC);
  for (uint16_t c = first_non_mct; c < NC; ++c) {
    const size_t sz =
        static_cast<size_t>(round_up(static_cast<int32_t>(ci[c].csize_x) + SIMD_PADDING, SIMD_PADDING));
    rows[c].assign(sz, 0.0f);
  }

  // Init line-based decoder state on all components (ring mode: use per-strip ring buffers).
  for (uint16_t c = 0; c < NC; ++c) tcomp[c].init_line_decode(/*ring_mode=*/true);

  // Pull rows from the stateful IDWT, apply per-row color transform and
  // float→int32 conversion, then write to the output buffer.  Each component
  // writes its own rows; one subsampled less than component 0 has more of them.
  uint32_t H = 0;
  for (uint16_t c = 0; c < NC; ++c) H = std::max(H, ci[c].csize_y);
  for (uint32_t y = 0; y < H; ++y) {
    if (do_mct && y < ci[0].csize_y) {
      // Fused: get read-only ring buffer pointers for the 3 MCT components, apply inverse
      // MCT + float→int32 finalize in a single pass (no scratch buffer, no memcpy).
      sprec_t *p0 = tcomp[0].pull_line_ref();
      sprec_t *p1 = tcomp[1].pull_line_ref();
      sprec_t *p2 = tcomp[2].pull_line_ref();
      if (xform == 1) {
        auto cvt_i32_to_f = [](sprec_t *dst, const sprec_t *src, uint32_t w) {
          const int32_t *ip = reinterpret_cast<const int32_t *>(src);
          for (uint32_t i = 0; i < w; ++i) dst[i] = static_cast<sprec_t>(ip[i]);
        };
        cvt_i32_to_f(mct_scratch0, p0, mct_w);
        cvt_i32_to_f(mct_scratch1, p1, mct_w);
        cvt_i32_to_f(mct_scratch2, p2, mct_w);
        p0 = mct_scratch0;
        p1 = mct_scratch1;
        p2 = mct_scratch2;
      }
      int32_t *dp0      = ci[0].cdst + ci[0].x_offset + (y + ci[0].y_offset) * ci[0].out_stride;
      int32_t *dp1      = ci[1].cdst + ci[1].x_offset + (y + ci[1].y_offset) * ci[1].out_stride;
      int32_t *dp2      = ci[2].cdst + ci[2].x_offset + (y + ci[2].y_offset) * ci[2].out_stride;
      fused_mct_finalize[xform_ct](p0, p1, p2, dp0, dp1, dp2, mct_w, fp);
      // Extra components beyond 3 (no MCT applied); finalize individually.
      for (uint16_t c = 3; c < NC; ++c) {
        if (y >= ci[c].csize_y) continue;
        tcomp[c].pull_line(rows[c].data());
        const CInfo &I     = ci[c];
        const bool is_i32  = (tcomp[c].get_transformation() == 1);
        int32_t *dp        = I.cdst + I.x_offset + (y + I.y_offset) * I.out_stride;
        for (uint32_t n = 0; n < I.csize_x; ++n) {
          int32_t v = is_i32 ? reinterpret_cast<const int32_t *>(rows[c].data())[n]
                             : finalize_round(rows[c][n], I.scale);
          v         = finalize_add_dc(v, I.DC_OFFSET);
          if (v > I.MAXVAL) v = I.MAXVAL;
          if (v < I.MINVAL) v = I.MINVAL;
          dp[n] = v;
        }
      }
    } else {
      // No MCT: each component is independent. Use pull_line_ref + per-component finalize.
      for (uint16_t c = 0; c < NC; ++c) {
        if (y >= ci[c].csize_y) continue;
        sprec_t *spf_mut = tcomp[c].pull_line_ref();
        const bool is_i32  = (tcomp[c].get_transformation() == 1);
        const sprec_t *spf = spf_mut;
        const CInfo &I     = ci[c];
        int32_t *dp        = I.cdst + I.x_offset + (y + I.y_offset) * I.out_stride;
        if (is_i32) {
          // Reversible: the row holds int32 samples; DC offset and clamp only.
          const int32_t *ip = reinterpret_cast<const int32_t *>(spf);
          uint32_t n        = 0;
#if defined(OPENHTJ2K_TRY_AVX2) && defined(__AVX2__)
          const __m256i vdco = _mm256_set1_epi32(I.DC_OFFSET);
          const __m256i vmx  = _mm256_set1_epi32(I.MAXVAL);
          const __m256i vmn  = _mm256_set1_epi32(I.MINVAL);
          for (; n + 8 <= I.csize_x; n += 8) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ip + n));
            _mm256_storeu_si256((__m256i *)(dp + n),
                                _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(v, vdco), vmn), vmx));
          }
#endif
          for (; n < I.csize_x; ++n) {
            int32_t v = ip[n] + I.DC_OFFSET;
            if (v > I.MAXVAL) v = I.MAXVAL;
            if (v < I.MINVAL) v = I.MINVAL;
            dp[n] = v;
          }
        } else {
          open_htj2k::finalize_f32_to_i32(spf, dp, I.csize_x, I.scale, I.DC_OFFSET, I.MAXVAL, I.MINVAL);
        }
      }
    }
  }

  for (uint16_t c = 0; c < NC; ++c) tcomp[c].finalize_line_decode();
}

namespace {
// RAII guard: drains every component's in-flight strip/prefetch decode tasks
// (finalize_line_decode, a no-op once par_cnt is 0 / line_dec is gone) on scope
// exit, so a decode error unwinding out of a streaming driver cannot leave a
// straggler racing the next single-tile reuse frame's buffer init().
struct LineDecodeFinalizeGuard {
  j2k_tile_component *tc;
  uint16_t            nc;
  ~LineDecodeFinalizeGuard() {
    for (uint16_t c = 0; c < nc; ++c) tc[c].finalize_line_decode();
  }
};
}  // namespace

void j2k_tile::decode_line_based_stream(j2k_main_header &hdr, uint8_t reduce_NL_val,
                                        const std::function<void(uint32_t, int32_t *const *, uint16_t)> &cb,
                                        uint32_t row_limit, uint32_t row_lo, uint32_t col_lo_in,
                                        uint32_t col_hi_in, bool skip_mct,
                                        std::vector<std::vector<int32_t>> *keep_rows, bool emit_all_rows) {
  OPENHTJ2K_TILE_INLINE_SCOPE();
  if (!has_samples(reduce_NL_val)) return;  // nothing to decode, no row to deliver (see decode_line_based)
  const uint16_t NC = num_components;

  // Drain every component's in-flight strip/prefetch decode tasks on both normal
  // return and exception unwind (e.g. a code-block decode error surfaced by the
  // streaming barrier), so a straggler cannot race the next reuse frame's init().
  LineDecodeFinalizeGuard finalize_guard{tcomp.get(), NC};

  struct CInfo {
    int32_t DC_OFFSET, MAXVAL, MINVAL;
    int16_t downshift;
    float scale;
    uint32_t csize_x, csize_y;
    uint32_t xr;  // SIZ XRsiz: horizontal subsampling factor (1 = no subsampling)
    uint32_t yr;  // SIZ YRsiz: vertical subsampling factor (1 = no subsampling)
    uint32_t t0;  // absolute index of the tile-component's first row (active resolution)
  };
  std::vector<CInfo> ci(NC);
  std::vector<uint32_t> yrs(NC);
  for (uint16_t c = 0; c < NC; ++c) {
    CInfo &I         = ci[c];
    const uint8_t bd = tcomp[c].bitdepth;
    const sample_range range = output_range(bd, hdr.SIZ->is_signed(c));
    I.DC_OFFSET              = range.dc;
    I.MAXVAL                 = range.maxval;
    I.MINVAL                 = range.minval;

    element_siz Rsiz;
    hdr.SIZ->get_subsampling_factor(Rsiz, c);
    I.xr                   = Rsiz.x;
    I.yr                   = Rsiz.y;
    yrs[c]                 = Rsiz.y;
    const uint8_t NL_c     = tcomp[c].get_dwt_levels();
    j2k_resolution *cr_act = tcomp[c].access_resolution(static_cast<uint8_t>(NL_c - reduce_NL_val));
    const element_siz tc1  = cr_act->get_pos1();
    const element_siz tc0  = cr_act->get_pos0();
    I.csize_x              = tc1.x - tc0.x;
    I.csize_y              = tc1.y - tc0.y;
    I.t0                   = tc0.y;
    I.downshift            = (tcomp[c].transformation == 1) ? 0 : static_cast<int16_t>(FRACBITS - bd);
    I.scale                = finalize_scale(I.downshift);
  }

  // Output rows (stream_row_map.hpp): the rows of the whole image that the callback
  // receives; this tile delivers the ones starting in it, [y_begin, y_end).  Rows of a
  // component are counted in absolute indices k here (tile row j = k - t0).
  stream_row_map map;
  {
    element_siz siz, Osiz;
    hdr.SIZ->get_image_size(siz);
    hdr.SIZ->get_image_origin(Osiz);
    map.init(Osiz.y, siz.y, yrs, reduce_NL_val);
  }
  const uint32_t y_begin = map.first_out_at(stream_row_map::ceil_shift(pos0.y, reduce_NL_val));
  const uint32_t y_end   = map.first_out_at(stream_row_map::ceil_shift(pos1.y, reduce_NL_val));
  const uint32_t p1      = std::min(y_end, row_limit);  // output rows decoded: [q0, p1)

  // Window [row_lo, row_limit): a component needs its rows from the one covering
  // row_lo (or its first row, when row_lo lies above it), and the tile rows above that
  // are skipped (skip[c]).  q0 is the first output row where a needed row starts.
  std::vector<uint32_t> skip(NC, 0);
  uint32_t q0 = y_begin;
  if (row_lo > y_begin) {
    q0 = p1;
    if (row_lo < map.n) {
      for (uint16_t c = 0; c < NC; ++c) {
        const uint32_t k_need = std::max(map.abs_row(c, row_lo), map.first[c]);
        const uint64_t j      = (k_need > ci[c].t0) ? k_need - ci[c].t0 : 0;
        skip[c]               = static_cast<uint32_t>(std::min<uint64_t>(j, ci[c].csize_y));
        if (skip[c] < ci[c].csize_y) {
          const uint64_t k = static_cast<uint64_t>(ci[c].t0) + skip[c];
          q0               = std::min(q0, std::max(y_begin, map.first_out_at(k * ci[c].yr)));
        }
      }
    }
  }
  if (q0 >= p1) return;  // no row of this tile is needed

  // Per-component int32 output row scratch: the row of the component covering the
  // current output row; it changes only when a new row of the component starts.
  std::vector<std::vector<int32_t>> local_rows;
  std::vector<std::vector<int32_t>> &out_rows = (keep_rows != nullptr) ? *keep_rows : local_rows;
  out_rows.resize(NC);
  for (uint16_t c = 0; c < NC; ++c) {
    const size_t w = std::max<size_t>(ci[c].csize_x, 1);
    if (keep_rows == nullptr) {
      out_rows[c].assign(w, 0);
    } else if (out_rows[c].size() < w) {
      out_rows[c].resize(w, 0);
    }
  }

  // Pointers passed to the callback.
  std::vector<int32_t *> out_ptrs(NC);
  for (uint16_t c = 0; c < NC; ++c) out_ptrs[c] = out_rows[c].data();

  const bool do_mct   = (NC >= 3 && MCT != 0 && !skip_mct);
  const uint8_t xform = tcomp[0].get_transformation();
  // ATK (xform>=2) is irreversible; dispatch table has only 2 entries (0=irrev, 1=rev).
  const uint8_t xform_ct = (xform == 1) ? 1 : 0;
  const uint32_t mct_w   = ci[0].csize_x;

  // Pre-build FinalizeParams for the fused MCT+finalize path.
  FinalizeParams fp[3] = {};
  if (do_mct) {
    for (uint16_t c = 0; c < std::min(NC, static_cast<uint16_t>(3)); ++c) {
      fp[c].ds     = ci[c].downshift;
      fp[c].scale  = ci[c].scale;
      fp[c].dc     = ci[c].DC_OFFSET;
      fp[c].maxval = ci[c].MAXVAL;
      fp[c].minval = ci[c].MINVAL;
    }
  }

  for (uint16_t c = 0; c < NC; ++c) tcomp[c].init_line_decode(/*ring_mode=*/true);

  // Apply per-level row range only when the window cuts rows off the top of the
  // tile, and only AFTER init_line_decode — on the reuse path init_line_decode calls
  // reset_line_decode_cursors which clears ctx.row_lo/row_hi back to [v0, v1],
  // so any narrowing applied earlier would be clobbered.  row_limit (row_hi)
  // on its own does NOT need set_line_decode_row_range because the outer
  // strip loop already stops at p1 and the cascade's lookahead never exceeds
  // that cap + bottom_pse.  The ranges are in each tile-component's own rows.
  if (row_lo > y_begin) {
    for (uint16_t c = 0; c < NC; ++c) {
      uint32_t row_hi_c = UINT32_MAX;
      if (row_limit != UINT32_MAX) {
        const uint32_t k_hi = map.abs_row(c, p1 - 1);
        row_hi_c            = (k_hi >= ci[c].t0) ? std::min(k_hi - ci[c].t0 + 1, ci[c].csize_y) : 0;
        row_hi_c            = std::max(row_hi_c, skip[c]);
      }
      tcomp[c].set_line_decode_row_range(skip[c], row_hi_c);
    }
  }

  // Column window (set_col_range), applied after init_line_decode for the
  // same reason as the row range: reset_line_decode_cursors restores the full
  // width at the start of every frame.  col_lo_in / col_hi_in are
  // finest-active-level output columns (0 = first output column) of a
  // component without horizontal subsampling; scale them by XRsiz like the
  // row range so every component gets the same spatial window.
  // set_line_decode_col_range adds the tile-component origin.
  // The defaults [0, UINT32_MAX) leave every level at the full [u0, u1].
  if (col_lo_in != 0 || col_hi_in != UINT32_MAX) {
    for (uint16_t c = 0; c < NC; ++c) {
      const uint32_t xr_c     = ci[c].xr;
      const uint32_t col_lo_c = col_lo_in / xr_c;
      const uint32_t col_hi_c = static_cast<uint32_t>((static_cast<uint64_t>(col_hi_in) + xr_c - 1) / xr_c);
      tcomp[c].set_line_decode_col_range(col_lo_c, col_hi_c);
    }
  }

  // ── Strip-granular pull driver ────────────────────────────────────────────
  // Batch row pulls for one outer strip of output rows per component at a
  // time, then run the finalize + callback inner loop against the strip
  // scratch.  Per-component pulls for the same strip are mutually independent
  // (each tcomp's line_dec state is disjoint), so they dispatch as worker tasks
  // while the main thread pitches in via try_run_one.
  //
  // A strip pulls, for each component, the rows that start in it: up to the
  // row covering the strip's last output row.  A row that starts in an
  // earlier strip (or tile) stays in out_rows[c] until the next one starts.
  // The MCT components share their subsampling (create_tile_buf checks it),
  // so their rows start at the same output rows.
  //
  // Pick an outer strip height large enough to amortise the per-strip pull
  // dispatch + barrier, but not so large that the strip scratch outgrows L3.
  // Broadcast HTJ2K fixtures use cb_h as small as 8 rows for sub-codestream
  // latency; dispatching 3 tasks every 8 luma rows would spend more time on
  // mutex + spin than on actual IDWT.  Bump the strip up to at least 64 rows.
  uint32_t strip_h_luma = static_cast<uint32_t>(tcomp[0].codeblock_size.y);
  if (strip_h_luma == 0) strip_h_luma = 64;
  if (strip_h_luma < 64) strip_h_luma = 64;

  // Per-component base pointers into the strip scratch buffers; refreshed
  // at the top of every strip.  Row stride is ci[c].csize_x floats.
  std::vector<sprec_t *> strip_ptrs(NC, nullptr);
  // Per-component pull counts for the current strip, recomputed at the top
  // of every strip.  Sized by the component count (Csiz may be up to 16384).
  std::vector<uint32_t> counts(NC, 0);
  // Tile rows of each component pulled so far, the tile row at strip_ptrs[c][0], and the
  // tile row held in out_rows[c] (UINT32_MAX: none of this tile yet).
  std::vector<uint32_t> pulled(skip), base(NC, 0), cur(NC, UINT32_MAX);
  // Absolute row of each component covering the current output row, and the grid row
  // where its next row starts.
  std::vector<uint32_t> krow(NC);
  std::vector<uint64_t> knext(NC);

#ifdef OPENHTJ2K_THREAD
  // Scratch records for the per-component worker tasks.  The array lives
  // across the whole decode; spin-wait at the end of each strip guarantees
  // no task from strip N can still be reading these after strip N+1 begins
  // populating them.
  struct StripPullCtx {
    j2k_tile_component *tc;
    sprec_t **slot;
    std::atomic<int> *cnt;
    std::atomic<bool> *err;
    uint32_t count;
    uint32_t stride;
  };
  std::vector<StripPullCtx> strip_tasks(NC);
  std::atomic<int> pull_cnt(0);
  // Sticky error flag for the strip-pull tasks (mirrors j2k_subband_row_buf's
  // par_error one level up): a pull task records a code-block decode throw here
  // instead of letting it escape the pool worker.  Reset before each batch push.
  std::atomic<bool> pull_error(false);
  auto *pool                   = ThreadPool::get();
  const bool can_parallel_pull = (pool != nullptr) && (pool->num_threads() > 1) && (NC > 1);
  // In builds whose fused inverse MCT + finalize is the narrow SSE2, WebAssembly SIMD or
  // scalar kernel, a strip's rows of it run as pool tasks into a strip-sized output; the
  // callback still runs on this thread, in row order.  On this thread alone it was a
  // serial tail (about a quarter of its time at 8 threads in a portable x86-64 build; in
  // WebAssembly, moving it to the pool made 4K 16-bit RGB at Qfactor 90 decode 17 to 20%
  // faster on 4 and 8 threads, and no slower on 2).  The AVX2/AVX-512 kernel converts a
  // strip in less time than the dispatch takes (slower at 2 and 16 threads), and so does
  // the NEON one (on an Apple M1 Max, 2 to 4% slower for 4K 8-bit RGB, within 2% for
  // 16-bit), so those builds keep it on this thread.  Only when every output row starts
  // a new row of the MCT components (their factor is the output-row pitch), so that no
  // row of them is needed after its strip.
  struct ColorRowsCtx {
    const sprec_t *src[3];
    int32_t *dst[3];
    uint32_t src_stride[3];
    uint32_t rows;
    std::atomic<int> *cnt;
  };
  #if !(defined(OPENHTJ2K_TRY_AVX2) && defined(__AVX2__)) && !defined(OPENHTJ2K_ENABLE_ARM_NEON)
  const bool par_color = can_parallel_pull && do_mct && ci[0].yr == map.g;
  #else
  const bool par_color = false;
  #endif
  // A strip pulls at most strip_h_luma rows of component 0, and no more than the tile has.
  const size_t color_plane = static_cast<size_t>(std::min(strip_h_luma, ci[0].csize_y)) * mct_w;
  std::vector<int32_t> color_strip;
  std::vector<ColorRowsCtx> color_tasks;
  std::atomic<int> color_cnt(0);
  if (par_color) {
    color_strip.resize(3 * color_plane);
    color_tasks.reserve(pool->num_threads());
  }
#endif

  // When the strip rows are pulled on this thread, a component whose IDWT rows are floats
  // is read in place: Phase 2 pulls each of its rows (pull_line_ref()) just before it is
  // finalized, instead of Phase 1 copying the whole strip into scratch.  A pulled row stays
  // valid until the next pull of its component, and each component's rows of a strip are
  // used in order, at most once; the rows of the strip Phase 2 does not use are pulled at
  // its end, so the components advance exactly as before.  Rows of the reversible 5/3
  // transform are int32 and still go through pull_strip_into_buf(), which converts them.
#ifdef OPENHTJ2K_THREAD
  const bool serial_pull = !can_parallel_pull;
#else
  const bool serial_pull = true;
#endif
  std::vector<uint8_t> in_place(NC, 0);
  for (uint16_t c = 0; c < NC; ++c) in_place[c] = serial_pull && tcomp[c].transformation != 1;
  std::vector<uint32_t> in_place_next(NC, 0);              // rows of the strip pulled so far
  std::vector<const sprec_t *> in_place_row(NC, nullptr);  // the last of them
  std::vector<sprec_t> zero_row;  // stands in for the rows of an exhausted component
  // Row j (tile row of component c) of the current strip.
  auto strip_row = [&](uint16_t c, uint32_t j) -> const sprec_t * {
    const uint32_t r = j - base[c];
    if (!in_place[c]) return strip_ptrs[c] + static_cast<size_t>(r) * ci[c].csize_x;
    while (in_place_next[c] <= r) {
      const sprec_t *row = tcomp[c].pull_line_ref();
      if (row == nullptr) {
        // As pull_strip_into_buf(): a component exhausted early reads as zeros.
        if (zero_row.size() < ci[c].csize_x) zero_row.assign(ci[c].csize_x, 0.0f);
        row = zero_row.data();
      }
      in_place_row[c] = row;
      ++in_place_next[c];
    }
    return in_place_row[c];
  };

  // ── Row-range fast-forward (set_row_range with row_lo > 0) ────────────────
  // When the caller narrows the viewport's lower bound, the tile rows above
  // the window carry no emit work — but the IDWT cascade still needs to consume
  // their source rows so cursors stay in lockstep.  Instead of running them
  // through pull_strip_into_buf (per-row strip_buf memcpy + per-strip pool
  // dispatch + barrier + grow-on-demand alloc check), pump them through
  // pull_strip_advance which iterates pull_line_ref alone.  The cascade's
  // row_lo zero-fill (idwt_level_src_fn) and row_zero-aware vertical lifting
  // handle the rest.  set_line_decode_row_range widens the per-level row_lo by
  // 16 rows for 9/7 filter support, so the rows just above the window still
  // decode normally.
  //
  // GATING: skip[] is all zero when row_lo is at or above the tile.  This is
  // the path every CLI/RTP/encoder caller takes (they never call set_row_range),
  // so full-canvas decode pays one compare per component here.
  for (uint16_t c = 0; c < NC; ++c) {
    if (skip[c] > 0) tcomp[c].pull_strip_advance(skip[c]);
  }

  // Strips are aligned to the tile's first output row; the first one holds q0.
  const uint32_t first_strip = y_begin + ((q0 - y_begin) / strip_h_luma) * strip_h_luma;
  for (uint16_t c = 0; c < NC; ++c) {
    krow[c]  = map.abs_row(c, first_strip);
    knext[c] = (static_cast<uint64_t>(krow[c]) + 1) * ci[c].yr;
  }

  for (uint32_t strip_y0 = first_strip; strip_y0 < p1; strip_y0 += strip_h_luma) {
    const uint32_t strip_y1 = std::min(strip_y0 + strip_h_luma, p1);

    // Pre-compute per-component pull counts: the rows up to the one covering the
    // strip's last output row.
    for (uint16_t c = 0; c < NC; ++c) {
      const uint32_t k_last = map.abs_row(c, strip_y1 - 1);
      const uint32_t need   = (k_last >= ci[c].t0) ? std::min(k_last - ci[c].t0 + 1, ci[c].csize_y) : 0u;
      counts[c]             = (need > pulled[c]) ? need - pulled[c] : 0u;
      base[c]               = pulled[c];
      pulled[c] += counts[c];
    }

    // Phase 1: pull per-component strip rows into scratch.  Parallel when
    // a pool is available, serial otherwise.
#ifdef OPENHTJ2K_THREAD
    if (can_parallel_pull) {
      for (uint16_t c = 0; c < NC; ++c) {
        strip_tasks[c] = {&tcomp[c], &strip_ptrs[c], &pull_cnt, &pull_error, counts[c], ci[c].csize_x};
      }
      pull_error.store(false, std::memory_order_relaxed);
      pull_cnt.store(static_cast<int>(NC), std::memory_order_relaxed);
      // Batch-push all NC pull tasks in one mutex acquire to minimise
      // contention with the nested codeblock dispatch running inside
      // the tasks themselves.
      pool->push_batch(strip_tasks, [](const StripPullCtx &ctx) {
        const StripPullCtx *t = &ctx;
        return [t]() {
          // A code-block decode error surfaces here as a throw out of
          // pull_strip_into_buf (the nested strip/prefetch barrier re-throws on
          // malformed input).  This task runs on a pool worker — and on the
          // calling thread via try_run_one — so an escaping throw would reach
          // std::terminate().  Record it and ALWAYS decrement; the driver
          // re-throws after the barrier, on a thread inside the decoder's catch.
          try {
            *t->slot = t->tc->pull_strip_into_buf(t->count, t->stride);
          } catch (...) {
            t->err->store(true, std::memory_order_relaxed);
          }
          t->cnt->fetch_sub(1, std::memory_order_release);
        };
      });
      dec_strip_barrier_wait(pull_cnt);
      // All pull tasks have completed (counter drained), so no straggler is
      // running when we re-throw and the LineDecodeFinalizeGuard drains.
      if (pull_error.load(std::memory_order_relaxed)) {
        open_htj2k::detail::fail("a strip-pull decode task failed — malformed input.");
      }
    } else
#endif
    {
      for (uint16_t c = 0; c < NC; ++c) {
        if (in_place[c]) {
          in_place_next[c] = 0;  // pulled by strip_row() in Phase 2
        } else {
          strip_ptrs[c] = tcomp[c].pull_strip_into_buf(counts[c], ci[c].csize_x);
        }
      }
    }

#ifdef OPENHTJ2K_THREAD
    if (par_color && counts[0] > 0) {
      // One chunk of rows per pool thread.  The three MCT components share the strip
      // geometry (row stride mct_w).
      const uint32_t nrows  = counts[0];
      const uint32_t nchunk = std::min(nrows, static_cast<uint32_t>(pool->num_threads()));
      const size_t plane    = color_plane;
      color_tasks.resize(nchunk);  // within the reserved capacity: no reallocation
      uint32_t r0 = 0;
      for (uint32_t k = 0; k < nchunk; ++k) {
        const uint32_t r1 = static_cast<uint32_t>((static_cast<uint64_t>(nrows) * (k + 1)) / nchunk);
        const size_t row  = r0;
        ColorRowsCtx &t   = color_tasks[k];
        for (uint16_t c = 0; c < 3; ++c) {
          t.src_stride[c] = ci[c].csize_x;
          t.src[c]        = strip_ptrs[c] + row * ci[c].csize_x;
          t.dst[c]        = color_strip.data() + static_cast<size_t>(c) * plane + row * mct_w;
        }
        t.rows = r1 - r0;
        t.cnt  = &color_cnt;
        r0     = r1;
      }
      color_cnt.store(static_cast<int>(nchunk), std::memory_order_relaxed);
      const fused_mct_finalize_func fn = fused_mct_finalize[xform_ct];
      const FinalizeParams *fpp        = fp;
      const uint32_t w                 = mct_w;
      pool->push_batch(color_tasks, [fn, fpp, w](const ColorRowsCtx &ctx) {
        const ColorRowsCtx *t = &ctx;
        return [t, fn, fpp, w]() {
          for (uint32_t r = 0; r < t->rows; ++r) {
            const size_t o = static_cast<size_t>(r) * w;
            fn(t->src[0] + r * t->src_stride[0], t->src[1] + r * t->src_stride[1],
               t->src[2] + r * t->src_stride[2], t->dst[0] + o, t->dst[1] + o, t->dst[2] + o, w, fpp);
          }
          t->cnt->fetch_sub(1, std::memory_order_release);
        };
      });
      dec_strip_barrier_wait(color_cnt);
    }
#endif

    // Phase 2: finalize + callback inner loop.  Each component row is finalized
    // once, at the first output row it covers, from strip_ptrs[c] at its offset
    // in the strip.  Rows below the caller's row_lo are walked (a row covering
    // row_lo may start there) but not emitted unless emit_all_rows.
    for (uint32_t y = strip_y0; y < strip_y1; ++y) {
      const uint64_t gy = map.start(y);
      for (uint16_t c = 0; c < NC; ++c) {
        if (gy >= knext[c]) {
          ++krow[c];
          knext[c] += ci[c].yr;
        }
      }
      uint16_t c_first = 0;
      if (do_mct) {
        // Fused path: the 3 MCT component rows from strip scratch, inverse MCT +
        // float→int32 finalize in a single pass.
        c_first = 3;
        if (krow[0] >= ci[0].t0) {
          const uint32_t j = krow[0] - ci[0].t0;
          if (j != cur[0] && j >= skip[0]) {
            for (uint16_t c = 0; c < 3; ++c) cur[c] = j;
            const size_t rs = static_cast<size_t>(j - base[0]);
#ifdef OPENHTJ2K_THREAD
            if (par_color) {
              // converted by the pool tasks above
              const size_t plane = color_plane;
              for (uint16_t c = 0; c < 3; ++c) out_ptrs[c] = color_strip.data() + c * plane + rs * mct_w;
            } else
#endif
            {
              const sprec_t *p0  = strip_row(0, base[0] + static_cast<uint32_t>(rs));
              const sprec_t *p1r = strip_row(1, base[1] + static_cast<uint32_t>(rs));
              const sprec_t *p2r = strip_row(2, base[2] + static_cast<uint32_t>(rs));
              fused_mct_finalize[xform_ct](p0, p1r, p2r, out_rows[0].data(), out_rows[1].data(),
                                           out_rows[2].data(), mct_w, fp);
            }
          }
        }
      }
      // Each remaining component independently (the extra components beyond the 3
      // MCT ones, or all of them without MCT).
      for (uint16_t c = c_first; c < NC; ++c) {
        if (krow[c] < ci[c].t0) continue;  // above its first row, or a row of an earlier tile
        const uint32_t j = krow[c] - ci[c].t0;
        if (j == cur[c] || j < skip[c]) continue;
        cur[c]             = j;
        const sprec_t *spf = strip_row(c, j);
        const CInfo &I     = ci[c];
        open_htj2k::finalize_f32_to_i32(spf, out_rows[c].data(), I.csize_x, I.scale, I.DC_OFFSET, I.MAXVAL,
                                        I.MINVAL);
      }

      if (y >= row_lo || emit_all_rows) cb(y, out_ptrs.data(), NC);
    }  // end of inner y-loop
    // Pull the rows of the strip that Phase 2 did not use, as Phase 1 would have.
    for (uint16_t c = 0; c < NC; ++c) {
      if (!in_place[c]) continue;
      for (; in_place_next[c] < counts[c]; ++in_place_next[c]) (void)tcomp[c].pull_line_ref();
    }
  }  // end of outer strip loop
  // finalize_line_decode() for every component runs via finalize_guard's
  // destructor (covers both normal return and exception unwind).
}

// ── Direct-to-planar streaming decode ─────────────────────────────────────
// Row-by-row pull from IDWT ring → fused finalize+narrow → direct write to
// caller-provided uint8/uint16 plane buffers.  No strip scratch, no int32
// intermediate, no callback overhead.  Single-tile codestreams only: row j of
// component c goes to row j of its plane.
void j2k_tile::decode_line_based_stream_planar(j2k_main_header &hdr, uint8_t reduce_NL_val,
                                               open_htj2k::PlanarOutputDesc *descs, uint16_t nc) {
  OPENHTJ2K_TILE_INLINE_SCOPE();
  const uint16_t NC = num_components;
  const uint8_t MCT = hdr.COD->use_color_trafo();
  // Drain in-flight decode tasks on normal return and exception unwind
  // (see decode_line_based_stream).
  LineDecodeFinalizeGuard finalize_guard{tcomp.get(), NC};

  // Output rows of the image (stream_row_map.hpp).
  stream_row_map map;
  {
    element_siz siz, Osiz, Rsiz;
    hdr.SIZ->get_image_size(siz);
    hdr.SIZ->get_image_origin(Osiz);
    std::vector<uint32_t> yrs(NC);
    for (uint16_t c = 0; c < NC; ++c) {
      hdr.SIZ->get_subsampling_factor(Rsiz, c);
      yrs[c] = Rsiz.y;
    }
    map.init(Osiz.y, siz.y, yrs, reduce_NL_val);
  }

  // MCT fallback: synthesize a callback that does the two-stage path.  This
  // keeps the initial implementation simple; a fused MCT+narrow NEON kernel
  // can be added later for 4:4:4 content.  Each component row is written once,
  // at the first output row it covers.
  if (NC >= 3 && MCT != 0) {
    std::vector<uint32_t> next(nc, 0);  // next row of each plane
    std::vector<uint32_t> cw(nc, 0);    // samples in a row of each component
    for (uint16_t c = 0; c < nc && c < NC; ++c) {
      const uint8_t r_c  = static_cast<uint8_t>(tcomp[c].get_dwt_levels() - reduce_NL_val);
      j2k_resolution *cr = tcomp[c].access_resolution(r_c);
      cw[c]              = cr->get_pos1().x - cr->get_pos0().x;
    }
    decode_line_based_stream(hdr, reduce_NL_val, [&](uint32_t y, int32_t *const *rows, uint16_t nc_cb) {
      for (uint16_t c = 0; c < nc_cb && c < nc; ++c) {
        const open_htj2k::PlanarOutputDesc &d = descs[c];
        const uint32_t cy                     = map.row(c, y);
        if (cy == UINT32_MAX || cy < next[c] || cy >= d.height) continue;
        next[c]          = cy + 1;
        const uint32_t w = std::min(d.width, cw[c]);  // a wider plane gets the component's samples
        if (d.is_16bit) {
          auto *dst = static_cast<uint16_t *>(d.base) + static_cast<size_t>(cy) * d.stride;
          for (uint32_t x = 0; x < w; ++x) {
            int32_t v = rows[c][x];
            if (v < d.minval) v = d.minval;
            if (v > d.maxval) v = d.maxval;
            dst[x] = static_cast<uint16_t>(v);
          }
        } else {
          auto *dst        = static_cast<uint8_t *>(d.base) + static_cast<size_t>(cy) * d.stride;
          const int32_t ds = d.depth_shift;
          for (uint32_t x = 0; x < w; ++x) {
            int32_t v = rows[c][x];
            if (v < d.minval) v = d.minval;
            if (v > d.maxval) v = d.maxval;
            dst[x] = static_cast<uint8_t>(ds > 0 ? (v >> ds) : v);
          }
        }
      }
    });
    return;
  }

  // Non-MCT path: use the same strip-granular pull driver as
  // decode_line_based_stream (parallel per-component IDWT batch) but
  // replace Phase 2 with fused finalize+narrow → direct plane write.
  // This keeps the parallel IDWT throughput while eliminating the
  // out_rows int32 intermediate and callback overhead.

  // Compute CInfo (same as decode_line_based_stream).
  struct CInfo {
    uint32_t csize_x, csize_y, yr, t0;
    int16_t downshift;
    float scale;
  };
  std::vector<CInfo> ci(NC);
  for (uint16_t c = 0; c < NC; ++c) {
    ci[c].yr               = map.yr[c];
    const uint8_t NL_c     = tcomp[c].get_dwt_levels();
    j2k_resolution *cr_act = tcomp[c].access_resolution(static_cast<uint8_t>(NL_c - reduce_NL_val));
    ci[c].csize_x          = cr_act->get_pos1().x - cr_act->get_pos0().x;
    ci[c].csize_y          = cr_act->get_pos1().y - cr_act->get_pos0().y;
    ci[c].t0               = cr_act->get_pos0().y;
    ci[c].downshift =
        (tcomp[c].transformation == 1) ? 0 : static_cast<int16_t>(FRACBITS - tcomp[c].bitdepth);
    ci[c].scale = finalize_scale(ci[c].downshift);
  }

  for (uint16_t c = 0; c < NC; ++c) tcomp[c].init_line_decode(/*ring_mode=*/true);

  const uint32_t H = map.n;

  // Strip height — same logic as decode_line_based_stream.
  uint32_t strip_h_luma = static_cast<uint32_t>(tcomp[0].codeblock_size.y);
  if (strip_h_luma == 0) strip_h_luma = 64;
  if (strip_h_luma < 64) strip_h_luma = 64;

  std::vector<sprec_t *> strip_ptrs(NC, nullptr);
  // Per-component pull counts for the current strip, recomputed at the top
  // of every strip.  Sized by the component count (Csiz may be up to 16384).
  std::vector<uint32_t> counts(NC, 0);
  // Rows pulled so far, the row at strip_ptrs[c][0], the next row to write, and the
  // absolute row covering the current output row with the grid row where the next starts.
  std::vector<uint32_t> pulled(NC, 0), base(NC, 0), next(NC, 0), krow(NC);
  std::vector<uint64_t> knext(NC);
  for (uint16_t c = 0; c < NC; ++c) {
    krow[c]  = (H > 0) ? map.abs_row(c, 0) : 0;
    knext[c] = (static_cast<uint64_t>(krow[c]) + 1) * ci[c].yr;
  }

#ifdef OPENHTJ2K_THREAD
  struct StripPullCtx {
    j2k_tile_component *tc;
    sprec_t **slot;
    std::atomic<int> *cnt;
    std::atomic<bool> *err;
    uint32_t count;
    uint32_t stride;
  };
  std::vector<StripPullCtx> strip_tasks(NC);
  std::atomic<int> pull_cnt(0);
  // Sticky error flag for the strip-pull tasks (mirrors j2k_subband_row_buf's
  // par_error one level up): a pull task records a code-block decode throw here
  // instead of letting it escape the pool worker.  Reset before each batch push.
  std::atomic<bool> pull_error(false);
  auto *pool                   = ThreadPool::get();
  const bool can_parallel_pull = (pool != nullptr) && (pool->num_threads() > 1) && (NC > 1);
#endif

  for (uint32_t strip_y0 = 0; strip_y0 < H; strip_y0 += strip_h_luma) {
    const uint32_t strip_y1 = std::min(strip_y0 + strip_h_luma, H);

    // Pre-compute per-component pull counts.
    for (uint16_t c = 0; c < NC; ++c) {
      const uint32_t k_last = map.abs_row(c, strip_y1 - 1);
      const uint32_t need   = (k_last >= ci[c].t0) ? std::min(k_last - ci[c].t0 + 1, ci[c].csize_y) : 0u;
      counts[c]             = (need > pulled[c]) ? need - pulled[c] : 0u;
      base[c]               = pulled[c];
      pulled[c] += counts[c];
    }

    // Phase 1: pull per-component strip rows into scratch (parallel).
#ifdef OPENHTJ2K_THREAD
    if (can_parallel_pull) {
      for (uint16_t c = 0; c < NC; ++c) {
        strip_tasks[c] = {&tcomp[c], &strip_ptrs[c], &pull_cnt, &pull_error, counts[c], ci[c].csize_x};
      }
      pull_error.store(false, std::memory_order_relaxed);
      pull_cnt.store(static_cast<int>(NC), std::memory_order_relaxed);
      pool->push_batch(strip_tasks, [](const StripPullCtx &ctx) {
        const StripPullCtx *t = &ctx;
        return [t]() {
          // A code-block decode error surfaces here as a throw out of
          // pull_strip_into_buf (the nested strip/prefetch barrier re-throws on
          // malformed input).  This task runs on a pool worker — and on the
          // calling thread via try_run_one — so an escaping throw would reach
          // std::terminate().  Record it and ALWAYS decrement; the driver
          // re-throws after the barrier, on a thread inside the decoder's catch.
          try {
            *t->slot = t->tc->pull_strip_into_buf(t->count, t->stride);
          } catch (...) {
            t->err->store(true, std::memory_order_relaxed);
          }
          t->cnt->fetch_sub(1, std::memory_order_release);
        };
      });
      dec_strip_barrier_wait(pull_cnt);
      // All pull tasks have completed (counter drained), so no straggler is
      // running when we re-throw and the LineDecodeFinalizeGuard drains.
      if (pull_error.load(std::memory_order_relaxed)) {
        open_htj2k::detail::fail("a strip-pull decode task failed — malformed input.");
      }
    } else
#endif
    {
      for (uint16_t c = 0; c < NC; ++c) {
        strip_ptrs[c] = tcomp[c].pull_strip_into_buf(counts[c], ci[c].csize_x);
      }
    }

    // Phase 2: fused finalize+narrow directly to caller's plane buffers, each
    // component row once, at the first output row it covers.
    // No out_rows int32 intermediate, no callback.
    for (uint32_t y = strip_y0; y < strip_y1; ++y) {
      const uint64_t gy = map.start(y);
      for (uint16_t c = 0; c < NC; ++c) {
        if (gy >= knext[c]) {
          ++krow[c];
          knext[c] += ci[c].yr;
        }
        if (c >= nc || krow[c] < ci[c].t0) continue;
        const uint32_t j = krow[c] - ci[c].t0;
        if (j != next[c]) continue;  // the row already written
        ++next[c];
        const open_htj2k::PlanarOutputDesc &d = descs[c];
        if (j >= d.height) continue;
        const sprec_t *spf = strip_ptrs[c] + static_cast<size_t>(j - base[c]) * ci[c].csize_x;
        const uint32_t w   = std::min(d.width, ci[c].csize_x);  // a wider plane gets the row's samples

        if (d.is_16bit) {
          auto *dst = static_cast<uint16_t *>(d.base) + static_cast<size_t>(j) * d.stride;
          open_htj2k::finalize_f32_to_u16(spf, dst, w, ci[c].scale, d.dc, d.maxval, d.minval);
        } else {
          auto *dst = static_cast<uint8_t *>(d.base) + static_cast<size_t>(j) * d.stride;
          open_htj2k::finalize_f32_to_u8(spf, dst, w, ci[c].scale, d.dc, d.maxval, d.minval, d.depth_shift);
        }
      }
    }
  }

  // finalize_line_decode() for every component runs via finalize_guard's
  // destructor (covers both normal return and exception unwind).
}

void j2k_tile::enc_init(uint16_t idx, j2k_main_header &main_header, std::vector<int32_t *> img,
                        bool line_based, bool streaming, const j2k_tilepart_header *tile_override,
                        bool structure_only) {
  if (img.empty() && !streaming) {
    open_htj2k::detail::fail("input image is empty.");
  }
  index          = idx;
  num_components = main_header.SIZ->get_num_components();
  // set coding style related properties from main header
  setCODparams(main_header.COD.get());
  // set quantization style related properties from main header
  setQCDparams(main_header.QCD.get());
  // set Ccap15(HTJ2K only or mixed)
  Ccap15 = (main_header.CAP != nullptr) ? main_header.CAP->get_Ccap(15) : 0;
  // create tile-part(s)
  this->tile_part.push_back(MAKE_UNIQUE<j2k_tile_part>(num_components));
  this->num_tile_part++;
  this->current_tile_part_pos++;
  SOT_marker tmpSOT;
  tmpSOT.set_SOT_marker(index, 0, 1);  // only one tile-part is supported
  this->tile_part[static_cast<size_t>(current_tile_part_pos)]->set_SOT(tmpSOT);
  j2k_tilepart_header *tphdr = this->tile_part[static_cast<size_t>(current_tile_part_pos)]->header.get();

  element_siz numTiles;
  element_siz Siz, Osiz, Tsiz, TOsiz;
  main_header.get_number_of_tiles(numTiles.x, numTiles.y);
  uint16_t p = static_cast<uint16_t>(this->index % numTiles.x);
  uint16_t q = static_cast<uint16_t>(this->index / numTiles.x);
  main_header.SIZ->get_image_size(Siz);
  main_header.SIZ->get_image_origin(Osiz);
  main_header.SIZ->get_tile_size(Tsiz);
  main_header.SIZ->get_tile_origin(TOsiz);

  this->pos0.x = std::max(TOsiz.x + p * Tsiz.x, Osiz.x);
  this->pos0.y = std::max(TOsiz.y + q * Tsiz.y, Osiz.y);
  this->pos1.x = std::min(TOsiz.x + (p + 1U) * Tsiz.x, Siz.x);
  this->pos1.y = std::min(TOsiz.y + (q + 1U) * Tsiz.y, Siz.y);

  if (tile_override != nullptr) {
    if (tile_override->COD != nullptr) tphdr->COD = MAKE_UNIQUE<COD_marker>(*tile_override->COD);
    if (tile_override->QCD != nullptr) tphdr->QCD = MAKE_UNIQUE<QCD_marker>(*tile_override->QCD);
    for (const auto &c : tile_override->COC) tphdr->COC.push_back(MAKE_UNIQUE<COC_marker>(*c));
    for (const auto &q : tile_override->QCC) tphdr->QCC.push_back(MAKE_UNIQUE<QCC_marker>(*q));
    for (const auto &g : tile_override->RGN) tphdr->RGN.push_back(MAKE_UNIQUE<RGN_marker>(*g));
  }
  // set coding style related properties from tile-part header
  if (tphdr->COD != nullptr) {
    setCODparams(tphdr->COD.get());
  }
  // set quantization style related properties from tile-part header
  if (tphdr->QCD != nullptr) {
    setQCDparams(tphdr->QCD.get());
  }

  // create tile components
  this->tcomp = MAKE_UNIQUE<j2k_tile_component[]>(num_components);
  enc_img_x0.assign(num_components, 0);
  enc_row_ratio.assign(num_components, 1);
  element_siz sub0;
  main_header.SIZ->get_subsampling_factor(sub0, 0);
  for (uint16_t c = 0; c < num_components; c++) {
    element_siz sub;
    main_header.SIZ->get_subsampling_factor(sub, c);
    enc_img_x0[c] = ceil_int(Osiz.x, sub.x);
    if (c == 0) enc_img_y0 = ceil_int(Osiz.y, sub.y);
    // invoke_line_based_stream() checks that the ratios are whole
    enc_row_ratio[c] = std::max(1U, sub.y / sub0.y);
  }

  // Line-based (LB) encode mode reads rows straight from the caller's input and
  // leaves every subband i_samples buffer above LL0 unallocated, so it is only
  // valid for the streaming encoder, whose sink_quantize path writes FDWT
  // output directly into the code-block buffers.  The buffered encoder
  // (encode_line_based) still writes HL/LH/HH rows into i_samples, so it keeps
  // the regular allocation for every component, with or without the MCT.
  const bool lb_enc = line_based && streaming;

  // structure_only: the resolutions and subbands get no sample buffers (as in a line-based
  // decode); their sizes come from the input's header, and nothing would read them.
  for (uint16_t c = 0; c < num_components; c++) {
    this->tcomp[c].init(&main_header, tphdr, this, c, img, lb_enc);
    this->tcomp[c].create_resolutions(numlayers, structure_only, lb_enc);
  }

  if (enc_ht_refine || enc_rate_control) {
    // Two rounds: count the code-blocks, then hand each its truncation-point record (rate
    // control, HT and Part 1 alike) and each HT one its refinement planes.
    for (int round = 0; round < 2; ++round) {
      size_t n_ht = 0;
      for (uint16_t c = 0; c < num_components; c++) {
        for (uint8_t r = 0; r <= this->tcomp[c].get_dwt_levels(); r++) {
          j2k_resolution *cr = this->tcomp[c].access_resolution(r);
          if (cr->is_empty) continue;
          for (uint32_t pi = 0; pi < cr->npw * cr->nph; pi++) {
            j2k_precinct *cp = cr->access_precinct(pi);
            for (uint8_t b = 0; b < cr->num_bands; b++) {
              j2k_precinct_subband *cpb = cp->access_pband(b);
              const uint32_t n          = cpb->num_codeblock_x * cpb->num_codeblock_y;
              for (uint32_t i = 0; i < n; i++) {
                j2k_codeblock *block = cpb->access_codeblock(i);
                const bool is_ht     = (block->Cmodes & HT) != 0;
                if (!is_ht && !enc_rate_control) continue;
                if (round == 1) {
                  if (is_ht) block->ht_refine_planes = enc_ht_refine;
                  if (enc_rate_control) block->rd = &enc_rd[n_ht];
                }
                ++n_ht;
              }
            }
          }
        }
      }
      if (round == 0) {
        if (enc_rate_control) enc_rd = std::vector<ht_rd_info>(n_ht);
      }
    }
  }

  // apply POC, if any
  if (tphdr->POC != nullptr) {
    for (unsigned long i = 0; i < tphdr->POC->nPOC; ++i) {
      porder_info.add(tphdr->POC->RSpoc[i], tphdr->POC->CSpoc[i], tphdr->POC->LYEpoc[i],
                      tphdr->POC->REpoc[i], tphdr->POC->CEpoc[i], tphdr->POC->Ppoc[i]);
    }
  } else if (main_header.POC != nullptr) {
    for (unsigned long i = 0; i < main_header.POC->nPOC; ++i) {
      porder_info.add(main_header.POC->RSpoc[i], main_header.POC->CSpoc[i], main_header.POC->LYEpoc[i],
                      main_header.POC->REpoc[i], main_header.POC->CEpoc[i], main_header.POC->Ppoc[i]);
    }
  }
}

int j2k_tile::perform_dc_offset(j2k_main_header &hdr) {
  int done = 0;
  for (uint16_t c = 0; c < this->num_components; ++c) {
    this->tcomp[c].perform_dc_offset(this->transformation, hdr.SIZ->is_signed(c));
    done += 1;
  }
  return done;
}

void j2k_tile::rgb_to_ycbcr() {
  if (num_components < 3) {
    return;
  }
  const uint8_t transformation = this->tcomp[0].get_transformation();
  assert(transformation == this->tcomp[1].get_transformation());
  assert(transformation == this->tcomp[2].get_transformation());

  const element_siz tc0 = this->tcomp[0].get_pos0();
  const element_siz tc1 = this->tcomp[0].get_pos1();
  const uint32_t width  = tc1.x - tc0.x;
  const uint32_t height = tc1.y - tc0.y;
  const uint32_t stride = round_up(width, 32U);

  int32_t *const sp0 = this->tcomp[0].get_sample_address(0, 0);  // assume that comp0 is red
  int32_t *const sp1 = this->tcomp[1].get_sample_address(0, 0);  // assume that comp1 is green
  int32_t *const sp2 = this->tcomp[2].get_sample_address(0, 0);  // assume that comp2 is blue
  // ATK (transformation>=2) is irreversible; dispatch table has only 2 entries (0=irrev, 1=rev).
  const uint8_t ct_idx = (transformation == 1) ? 1 : 0;
  if (MCT) {
    j2k_resolution *cr0 = this->tcomp[0].access_resolution(this->tcomp[0].get_dwt_levels());
    j2k_resolution *cr1 = this->tcomp[1].access_resolution(this->tcomp[1].get_dwt_levels());
    j2k_resolution *cr2 = this->tcomp[2].access_resolution(this->tcomp[2].get_dwt_levels());
    cvt_rgb_to_ycbcr_float[ct_idx](sp0, sp1, sp2, cr0->i_samples, cr1->i_samples, cr2->i_samples, width,
                                   height, stride);
    // Above FRACBITS bits the samples carry only the DC offset (perform_dc_offset); the
    // colour transform is linear, so its float output takes the 2^shiftup scale.
    const int32_t shiftup = this->tcomp[0].lb_dc_shiftup;
    if (shiftup < 0) {
      const float scale = dc_shift_scale(shiftup);
      for (uint32_t y = 0; y < height; ++y) {
        scale_row_f(cr0->i_samples + y * stride, width, scale);
        scale_row_f(cr1->i_samples + y * stride, width, scale);
        scale_row_f(cr2->i_samples + y * stride, width, scale);
      }
    }
  }
}

// Sample scratch for encoding the code-blocks of one precinct of cr, for the
// largest precinct: each code-block takes round_up(W, 8) x round_up(H, 8) samples,
// which is more than its W x H area when a side is not a multiple of 8 (a 4 x 1024
// code-block takes 8192).  max_cblks receives the largest code-block count.
static size_t precinct_sample_scratch(j2k_resolution *cr, uint32_t &max_cblks) {
  size_t max_samples = 0;
  max_cblks          = 0;
  for (uint32_t p = 0; p < cr->npw * cr->nph; ++p) {
    j2k_precinct *cp     = cr->access_precinct(p);
    uint32_t total_cblks = 0;
    size_t samples       = 0;
    for (uint8_t b = 0; b < cr->num_bands; b++) {
      j2k_precinct_subband *cpb = cp->access_pband(b);
      const uint32_t num_cblks  = cpb->num_codeblock_x * cpb->num_codeblock_y;
      for (uint32_t i = 0; i < num_cblks; ++i) {
        const j2k_codeblock *block = cpb->access_codeblock(i);
        samples += static_cast<size_t>(round_up(block->size.x, 8U)) * round_up(block->size.y, 8U);
      }
      total_cblks += num_cblks;
    }
    max_cblks   = std::max(max_cblks, total_cblks);
    max_samples = std::max(max_samples, samples);
  }
  return max_samples;
}

void j2k_tile::build_packet_headers() {
  const uint16_t L = numlayers;
  layer_length.assign(L, 0);
  std::vector<uint8_t> headers;  // with several layers: the precinct's headers, in order
  auto t1_encode_packet = [&](j2k_resolution *cr) {
    uint32_t length = 0;
    for (uint32_t p = 0; p < cr->npw * cr->nph; ++p) {
      uint32_t packet_length = 0;
      j2k_precinct *cp       = cr->access_precinct(p);
      if (L == 1) {
        packet_header_writer pckt_hdr;
        for (uint8_t b = 0; b < cr->num_bands; ++b) {
          j2k_precinct_subband *cpb = cp->access_pband(b);
          const uint32_t num_cblks  = cpb->num_codeblock_x * cpb->num_codeblock_y;
          for (uint32_t block_index = 0; block_index < num_cblks; ++block_index) {
            auto block = cpb->access_codeblock(block_index);
            packet_length += block->length;
          }
          cpb->generate_packet_header(pckt_hdr, 0);
        }
        pckt_hdr.flush(use_EPH);
        cp->packet_header_length = static_cast<uint32_t>(pckt_hdr.get_length());
        cp->packet_header        = MAKE_UNIQUE<uint8_t[]>(cp->packet_header_length);
        pckt_hdr.copy_buf(cp->packet_header.get());
        packet_length += pckt_hdr.get_length();
        layer_length[0] += packet_length;
      } else {
        // One packet per layer; the tag trees and each code-block's Lblock carry over
        // from layer to layer.
        headers.clear();
        cp->layer_header_end.resize(L);
        for (uint16_t l = 0; l < L; ++l) {
          packet_header_writer pckt_hdr;
          uint32_t body = 0;
          for (uint8_t b = 0; b < cr->num_bands; ++b) {
            j2k_precinct_subband *cpb = cp->access_pband(b);
            cpb->generate_packet_header(pckt_hdr, l);
            if (!cpb->contributes(l)) continue;  // no code-block has bytes in this layer
            const uint32_t num_cblks = cpb->num_codeblock_x * cpb->num_codeblock_y;
            for (uint32_t block_index = 0; block_index < num_cblks; ++block_index) {
              uint32_t start = 0, len = 0;
              cpb->access_codeblock(block_index)->layer_bytes(l, start, len);
              body += len;
            }
          }
          pckt_hdr.flush(use_EPH);
          const size_t at = headers.size();
          headers.resize(at + pckt_hdr.get_length());
          pckt_hdr.copy_buf(headers.data() + at);
          cp->layer_header_end[l] = static_cast<uint32_t>(headers.size());
          const uint32_t packet   = static_cast<uint32_t>(pckt_hdr.get_length()) + body;
          layer_length[l] += packet;
          packet_length += packet;
        }
        cp->packet_header_length = static_cast<uint32_t>(headers.size());
        cp->packet_header        = MAKE_UNIQUE<uint8_t[]>(headers.size());
        if (!headers.empty()) std::memcpy(cp->packet_header.get(), headers.data(), headers.size());
      }
      cp->set_length(packet_length);
      length += packet_length;
    }
    return length;
  };
  this->length = 0;
  for (uint16_t c = 0; c < num_components; ++c) {
    const uint8_t NL   = tcomp[c].get_dwt_levels();
    j2k_resolution *cr = tcomp[c].access_resolution(NL);
    for (uint8_t r = NL; r > 0; --r) {
      this->length += static_cast<uint32_t>(t1_encode_packet(cr));
      cr = tcomp[c].access_resolution(static_cast<uint8_t>(r - 1));
    }
    this->length += static_cast<uint32_t>(t1_encode_packet(cr));
  }
}

uint64_t j2k_tile::get_layers_size(uint16_t last) const {
  uint64_t np = 0;
  for (uint16_t c = 0; c < num_components; c++) {
    for (uint8_t r = 0; r <= tcomp[c].NL; r++) {
      j2k_resolution *cr = tcomp[c].access_resolution(r);
      np += static_cast<uint64_t>(cr->npw) * cr->nph;
    }
  }
  uint64_t size = 14;  // SOT (12) and SOD (2)
  for (uint16_t l = 0; l <= last && l < numlayers; ++l) {
    size += layer_length[l];
    if (use_SOP) size += 6 * np;
  }
  return size;
}

uint8_t *j2k_tile::encode_line_based() {
#ifdef OPENHTJ2K_THREAD
  auto pool = ThreadPool::get();
#endif
  if (!this->encode_pool_ctx) this->encode_pool_ctx = MAKE_UNIQUE<EncodePoolCtx>();
  {
    auto *epc = this->encode_pool_ctx.get();
#ifdef OPENHTJ2K_THREAD
    epc->gen = g_enc_gen.fetch_add(1, std::memory_order_relaxed) + 1;
#endif
    epc->slot_cnt.store(0, std::memory_order_relaxed);
#ifdef OPENHTJ2K_THREAD
    const int nslots = (pool ? static_cast<int>(pool->num_threads()) : 0) + 1;
#else
    const int nslots = 1;
#endif
    while (static_cast<int>(epc->pools.size()) < nslots)
      epc->pools.emplace_back(MAKE_UNIQUE<cblk_data_pool>());
    for (auto &ep : epc->pools) ep->reset();
  }
  auto *epc = this->encode_pool_ctx.get();
  epc->rc   = this->enc_rc;
  epc->rc_pending.clear();

#ifdef OPENHTJ2K_THREAD
  auto t1_encode = [epc, pool](j2k_resolution *cr, uint8_t ROIshift) {
    struct EncTaskArgs {
      EncodePoolCtx *epc;
      j2k_codeblock *block;
      uint8_t ROIshift;
      std::atomic<int> *remaining;
    };
    uint32_t max_total_cblks = 0;
    const size_t max_samples = precinct_sample_scratch(cr, max_total_cblks);
    if (max_total_cblks == 0) return;
    epc->reserve_scratch(max_samples);
    int32_t *gbuf      = epc->gbuf;
    auto enc_task_args = MAKE_UNIQUE<EncTaskArgs[]>(max_total_cblks);
    std::atomic<int> enc_remaining{0};
    for (uint32_t p = 0; p < cr->npw * cr->nph; ++p) {
      j2k_precinct *cp = cr->access_precinct(p);
      int32_t *pbuf    = gbuf;
      for (uint8_t b = 0; b < cr->num_bands; b++) {
        j2k_precinct_subband *cpb = cp->access_pband(b);
        const uint32_t num_cblks  = cpb->num_codeblock_x * cpb->num_codeblock_y;
        for (uint32_t block_index = 0; block_index < num_cblks; ++block_index) {
          auto block          = cpb->access_codeblock(block_index);
          const uint32_t QWx2 = round_up(block->size.x, 8U);
          const uint32_t QHx2 = round_up(block->size.y, 8U);
          block->sample_buf   = pbuf;
          pbuf += QWx2 * QHx2;
        }
      }
      if (epc->rc != nullptr) {
        rc_code_precinct(epc, cp, cr->num_bands, ROIshift);
        continue;
      }
      enc_remaining.store(0, std::memory_order_relaxed);
      uint32_t task_idx = 0;
      for (uint8_t b = 0; b < cr->num_bands; ++b) {
        j2k_precinct_subband *cpb = cp->access_pband(b);
        const uint32_t num_cblks  = cpb->num_codeblock_x * cpb->num_codeblock_y;
        for (uint32_t block_index = 0; block_index < num_cblks; ++block_index) {
          auto block = cpb->access_codeblock(block_index);
          if (pool && pool->num_threads() > 1) {
            auto *ea = &enc_task_args[task_idx++];
            *ea      = {epc, block, ROIshift, &enc_remaining};
            enc_remaining.fetch_add(1, std::memory_order_relaxed);
            pool->push([ea]() {
              g_cblk_pool = claim_cblk_pool(ea->epc);
              encode_codeblock(ea->block, ea->ROIshift);
              g_cblk_pool = nullptr;
              ea->remaining->fetch_sub(1, std::memory_order_release);
            });
          } else {
            g_cblk_pool = epc->pools[0].get();
            encode_codeblock(block, ROIshift);
            g_cblk_pool = nullptr;
          }
        }
      }
      while (enc_remaining.load(std::memory_order_acquire) > 0) std::this_thread::yield();
    }
  };
#else
  auto t1_encode = [epc](j2k_resolution *cr, uint8_t ROIshift) {
    uint32_t max_total_cblks = 0;
    const size_t max_samples = precinct_sample_scratch(cr, max_total_cblks);
    if (max_total_cblks == 0) return;
    epc->reserve_scratch(max_samples);
    int32_t *gbuf = epc->gbuf;
    for (uint32_t p = 0; p < cr->npw * cr->nph; ++p) {
      j2k_precinct *cp = cr->access_precinct(p);
      int32_t *pbuf    = gbuf;
      for (uint8_t b = 0; b < cr->num_bands; b++) {
        j2k_precinct_subband *cpb = cp->access_pband(b);
        const uint32_t num_cblks  = cpb->num_codeblock_x * cpb->num_codeblock_y;
        for (uint32_t block_index = 0; block_index < num_cblks; ++block_index) {
          auto block          = cpb->access_codeblock(block_index);
          const uint32_t QWx2 = round_up(block->size.x, 8U);
          const uint32_t QHx2 = round_up(block->size.y, 8U);
          block->sample_buf   = pbuf;
          pbuf += QWx2 * QHx2;
        }
      }
      if (epc->rc != nullptr) {
        rc_code_precinct(epc, cp, cr->num_bands, ROIshift);
        continue;
      }
      g_cblk_pool = epc->pools[0].get();
      for (uint8_t b = 0; b < cr->num_bands; ++b) {
        j2k_precinct_subband *cpb = cp->access_pband(b);
        const uint32_t num_cblks  = cpb->num_codeblock_x * cpb->num_codeblock_y;
        for (uint32_t block_index = 0; block_index < num_cblks; ++block_index) {
          auto block = cpb->access_codeblock(block_index);
          encode_codeblock(block, ROIshift);
        }
      }
      g_cblk_pool = nullptr;
    }
  };
#endif

  for (uint16_t c = 0; c < num_components; ++c) {
    const uint8_t ROIshift   = tcomp[c].get_ROIshift();
    const uint8_t NL         = tcomp[c].get_dwt_levels();
    element_siz top_left     = tcomp[c].get_pos0();
    element_siz bottom_right = tcomp[c].get_pos1();
    const uint32_t width     = bottom_right.x - top_left.x;
    const uint32_t height    = bottom_right.y - top_left.y;
    const uint32_t stride    = round_up(width, 32U);
    j2k_resolution *cr       = tcomp[c].access_resolution(NL);
    if (NL == 0) {
      // No FDWT: copy int32 → float to res[0]->i_samples (if not already done by MCT).
      if (!(MCT && num_components >= 3 && c < 3)) {
        int32_t *src      = tcomp[c].get_sample_address(0, 0);
        const float scale = dc_shift_scale(tcomp[c].lb_dc_shiftup);  // 1 up to FRACBITS bits
        for (uint32_t y = 0; y < height; ++y) {
          const int32_t *sp = src + y * stride;
          sprec_t *dp       = cr->i_samples + y * stride;
          for (uint32_t x = 0; x < width; ++x) dp[x] = static_cast<sprec_t>(sp[x]) * scale;
        }
      }
      t1_encode(cr, ROIshift);
      continue;
    }

    // Stateful FDWT path.
    tcomp[c].init_line_encode();

    if (MCT && num_components >= 3 && c < 3) {
      // rgb_to_ycbcr() already wrote float rows into res[NL]->i_samples.
      for (uint32_t y = 0; y < height; ++y) tcomp[c].push_line_enc(cr->i_samples + y * stride);
    } else {
      auto *scratch = static_cast<sprec_t *>(aligned_mem_alloc(sizeof(sprec_t) * stride, 32));
      if (tcomp[c].lb_src_ptr != nullptr) {
        // LB encode mode: read directly from raw input, applying DC offset on-the-fly.
        const int32_t *src    = tcomp[c].lb_src_ptr;
        const uint32_t isrc   = tcomp[c].lb_src_stride;
        const int32_t dco     = tcomp[c].lb_dc_offset;
        const int32_t shiftup = tcomp[c].lb_dc_shiftup;
        for (uint32_t y = 0; y < height; ++y) {
          dc_shift_row_f(src + y * isrc, scratch, width, shiftup, dco);
          tcomp[c].push_line_enc(scratch);
        }
      } else {
        int32_t *src      = tcomp[c].get_sample_address(0, 0);
        const float scale = dc_shift_scale(tcomp[c].lb_dc_shiftup);  // 1 up to FRACBITS bits
        for (uint32_t y = 0; y < height; ++y) {
          const int32_t *sp = src + y * stride;
          for (uint32_t x = 0; x < width; ++x) scratch[x] = static_cast<sprec_t>(sp[x]) * scale;
          tcomp[c].push_line_enc(scratch);
        }
      }
      aligned_mem_free(scratch);
    }

    // Flush FDWT states and free the line_enc structures.
    tcomp[c].finalize_line_encode();

    // Encode codeblocks for all resolution levels.
    cr = tcomp[c].access_resolution(NL);
    for (uint8_t r = NL; r > 0; --r) {
      t1_encode(cr, ROIshift);
      cr = tcomp[c].access_resolution(static_cast<uint8_t>(r - 1));
    }
    t1_encode(cr, ROIshift);  // LL subband
  }

  if (!enc_rate_control) build_packet_headers();

  tile_part[0]->set_tile_index(this->index);
  tile_part[0]->set_tile_part_index(0);

  return nullptr;  // fake
}

uint8_t *j2k_tile::encode_line_based_stream(
    std::function<void(uint32_t y, int32_t **rows, uint16_t nc)> src_fn,
    const std::vector<uint32_t> &img_comp_widths) {
#ifdef OPENHTJ2K_THREAD
  auto pool = ThreadPool::get();
#endif
  if (!this->encode_pool_ctx) this->encode_pool_ctx = MAKE_UNIQUE<EncodePoolCtx>();
  {
    auto *epc = this->encode_pool_ctx.get();
#ifdef OPENHTJ2K_THREAD
    epc->gen = g_enc_gen.fetch_add(1, std::memory_order_relaxed) + 1;
#endif
    epc->slot_cnt.store(0, std::memory_order_relaxed);
#ifdef OPENHTJ2K_THREAD
    const int nslots = (pool ? static_cast<int>(pool->num_threads()) : 0) + 1;
#else
    const int nslots = 1;
#endif
    while (static_cast<int>(epc->pools.size()) < nslots)
      epc->pools.emplace_back(MAKE_UNIQUE<cblk_data_pool>());
    for (auto &ep : epc->pools) ep->reset();
  }
  auto *epc = this->encode_pool_ctx.get();
  epc->rc   = this->enc_rc;
  epc->rc_pending.clear();

#ifdef OPENHTJ2K_THREAD
  auto t1_encode = [epc, pool](j2k_resolution *cr, uint8_t ROIshift) {
    struct EncTaskArgs {
      EncodePoolCtx *epc;
      j2k_codeblock *block;
      uint8_t ROIshift;
      std::atomic<int> *remaining;
    };
    uint32_t max_total_cblks = 0;
    const size_t max_samples = precinct_sample_scratch(cr, max_total_cblks);
    if (max_total_cblks == 0) return;
    epc->reserve_scratch(max_samples);
    int32_t *gbuf      = epc->gbuf;
    auto enc_task_args = MAKE_UNIQUE<EncTaskArgs[]>(max_total_cblks);
    std::atomic<int> enc_remaining{0};
    for (uint32_t p = 0; p < cr->npw * cr->nph; ++p) {
      j2k_precinct *cp = cr->access_precinct(p);
      int32_t *pbuf    = gbuf;
      for (uint8_t b = 0; b < cr->num_bands; b++) {
        j2k_precinct_subband *cpb = cp->access_pband(b);
        const uint32_t num_cblks  = cpb->num_codeblock_x * cpb->num_codeblock_y;
        for (uint32_t block_index = 0; block_index < num_cblks; ++block_index) {
          auto block          = cpb->access_codeblock(block_index);
          const uint32_t QWx2 = round_up(block->size.x, 8U);
          const uint32_t QHx2 = round_up(block->size.y, 8U);
          block->sample_buf   = pbuf;
          pbuf += QWx2 * QHx2;
        }
      }
      if (epc->rc != nullptr) {
        rc_code_precinct(epc, cp, cr->num_bands, ROIshift);
        continue;
      }
      enc_remaining.store(0, std::memory_order_relaxed);
      uint32_t task_idx = 0;
      for (uint8_t b = 0; b < cr->num_bands; ++b) {
        j2k_precinct_subband *cpb = cp->access_pband(b);
        const uint32_t num_cblks  = cpb->num_codeblock_x * cpb->num_codeblock_y;
        for (uint32_t block_index = 0; block_index < num_cblks; ++block_index) {
          auto block = cpb->access_codeblock(block_index);
          if (pool && pool->num_threads() > 1) {
            auto *ea = &enc_task_args[task_idx++];
            *ea      = {epc, block, ROIshift, &enc_remaining};
            enc_remaining.fetch_add(1, std::memory_order_relaxed);
            pool->push([ea]() {
              g_cblk_pool = claim_cblk_pool(ea->epc);
              encode_codeblock(ea->block, ea->ROIshift);
              g_cblk_pool = nullptr;
              ea->remaining->fetch_sub(1, std::memory_order_release);
            });
          } else {
            g_cblk_pool = epc->pools[0].get();
            encode_codeblock(block, ROIshift);
            g_cblk_pool = nullptr;
          }
        }
      }
      while (enc_remaining.load(std::memory_order_acquire) > 0) std::this_thread::yield();
    }
  };
#else
  auto t1_encode = [epc](j2k_resolution *cr, uint8_t ROIshift) {
    uint32_t max_total_cblks = 0;
    const size_t max_samples = precinct_sample_scratch(cr, max_total_cblks);
    if (max_total_cblks == 0) return;
    epc->reserve_scratch(max_samples);
    int32_t *gbuf = epc->gbuf;
    for (uint32_t p = 0; p < cr->npw * cr->nph; ++p) {
      j2k_precinct *cp = cr->access_precinct(p);
      int32_t *pbuf    = gbuf;
      for (uint8_t b = 0; b < cr->num_bands; b++) {
        j2k_precinct_subband *cpb = cp->access_pband(b);
        const uint32_t num_cblks  = cpb->num_codeblock_x * cpb->num_codeblock_y;
        for (uint32_t block_index = 0; block_index < num_cblks; ++block_index) {
          auto block          = cpb->access_codeblock(block_index);
          const uint32_t QWx2 = round_up(block->size.x, 8U);
          const uint32_t QHx2 = round_up(block->size.y, 8U);
          block->sample_buf   = pbuf;
          pbuf += QWx2 * QHx2;
        }
      }
      if (epc->rc != nullptr) {
        rc_code_precinct(epc, cp, cr->num_bands, ROIshift);
        continue;
      }
      g_cblk_pool = epc->pools[0].get();
      for (uint8_t b = 0; b < cr->num_bands; ++b) {
        j2k_precinct_subband *cpb = cp->access_pband(b);
        const uint32_t num_cblks  = cpb->num_codeblock_x * cpb->num_codeblock_y;
        for (uint32_t block_index = 0; block_index < num_cblks; ++block_index) {
          auto block = cpb->access_codeblock(block_index);
          encode_codeblock(block, ROIshift);
        }
      }
      g_cblk_pool = nullptr;
    }
  };
#endif

  // Geometry from component 0
  const uint8_t NL0            = tcomp[0].get_dwt_levels();
  const element_siz top0       = tcomp[0].get_pos0();
  const element_siz bot0       = tcomp[0].get_pos1();
  const uint32_t width         = bot0.x - top0.x;
  const uint32_t height        = bot0.y - top0.y;
  const uint32_t stride        = round_up(width, 32U);
  const uint8_t transformation = tcomp[0].get_transformation();
  // ATK (transformation>=2) is irreversible; dispatch table has only 2 entries (0=irrev, 1=rev).
  const uint8_t ct_idx = (transformation == 1) ? 1 : 0;

  // Per-component aligned row scratch buffers.
  // int_rows[c] must hold the full image row so that src_fn (which provides
  // the full-width image row) can write into it without overflow.
  // float_rows[c] only needs tile width.
  // Backed by a thread_local grow-only scratch so pages stay resident across
  // encodes — same pattern as StreamingPerCompScratch (PR #385).
  auto &row_scratch = get_thread_enc_row_scratch();
  std::vector<int32_t *> int_rows(num_components, nullptr);
  std::vector<sprec_t *> float_rows(num_components, nullptr);
  for (uint16_t c = 0; c < num_components; ++c) {
    // The colour transforms run in whole vectors from a tile's first column, so they
    // can reach past the image's last column: 32 samples of room.
    const int32_t alloc_w = static_cast<int32_t>(round_up(img_comp_widths[c], 32U) + 32U);
    // A component subsampled less than component 0 has wider rows than its stride.
    const uint32_t wc   = tcomp[c].get_pos1().x - tcomp[c].get_pos0().x;
    const int32_t flt_w = static_cast<int32_t>(std::max(stride, round_up(wc, 32U)));
    row_scratch.reserve(c, alloc_w, flt_w);
    int_rows[c]   = row_scratch.slots[c].int_row;
    float_rows[c] = row_scratch.slots[c].float_row;
  }

  // No-op kept for backward parity with the early-return paths below; rows are
  // owned by the thread_local scratch and freed only at thread teardown.
  auto cleanup_rows = []() {};

  if (NL0 == 0) {
    // No DWT: fill i_samples row by row then encode.
    for (uint32_t y = 0; y < height; ++y) {
      src_fn(top0.y + y - enc_img_y0, int_rows.data(), num_components);
      if (MCT && num_components >= 3) {
        // Apply DC offset in-place for tile-local portion of each MCT component.
        const uint32_t x_off0 = static_cast<uint32_t>(tcomp[0].get_pos0().x) - enc_img_x0[0];
        for (uint32_t c = 0; c < 3; ++c) {
          const int32_t dco = tcomp[c].lb_dc_offset;
          const int32_t shu = tcomp[c].lb_dc_shiftup;
          int32_t *row      = int_rows[c] + x_off0;
          if (shu >= 0)
            for (uint32_t x = 0; x < width; ++x) row[x] = shl_i32(row[x], shu) - dco;
          else  // above FRACBITS bits: DC only; the ICT output is scaled below
            for (uint32_t x = 0; x < width; ++x) row[x] -= dco;
        }
        // Convert RGB→YCbCr float directly into i_samples
        j2k_resolution *cr0 = tcomp[0].access_resolution(0);
        j2k_resolution *cr1 = tcomp[1].access_resolution(0);
        j2k_resolution *cr2 = tcomp[2].access_resolution(0);
        cvt_rgb_to_ycbcr_float[ct_idx](int_rows[0] + x_off0, int_rows[1] + x_off0, int_rows[2] + x_off0,
                                       cr0->i_samples + y * stride, cr1->i_samples + y * stride,
                                       cr2->i_samples + y * stride, width, 1, stride);
        if (tcomp[0].lb_dc_shiftup < 0) {
          const float scale = dc_shift_scale(tcomp[0].lb_dc_shiftup);
          scale_row_f(cr0->i_samples + y * stride, width, scale);
          scale_row_f(cr1->i_samples + y * stride, width, scale);
          scale_row_f(cr2->i_samples + y * stride, width, scale);
        }
        // Extra components (c >= 3): non-MCT
        for (uint16_t c = 3; c < num_components; ++c) {
          if (!enc_takes_row(c, top0.y + y)) continue;
          const uint32_t cy    = (top0.y + y) / enc_row_ratio[c] - tcomp[c].get_pos0().y;
          const int32_t dco    = tcomp[c].lb_dc_offset;
          const int32_t shu    = tcomp[c].lb_dc_shiftup;
          const uint32_t wc    = tcomp[c].get_pos1().x - tcomp[c].get_pos0().x;
          const uint32_t x_off = static_cast<uint32_t>(tcomp[c].get_pos0().x) - enc_img_x0[c];
          const int32_t *sp    = int_rows[c] + x_off;
          const uint32_t sc    = round_up(wc, 32U);
          sprec_t *dp          = tcomp[c].access_resolution(0)->i_samples + cy * sc;
          dc_shift_row_f(sp, dp, wc, shu, dco);
        }
      } else {
        for (uint16_t c = 0; c < num_components; ++c) {
          if (!enc_takes_row(c, top0.y + y)) continue;
          const uint32_t cy    = (top0.y + y) / enc_row_ratio[c] - tcomp[c].get_pos0().y;
          const int32_t dco    = tcomp[c].lb_dc_offset;
          const int32_t shu    = tcomp[c].lb_dc_shiftup;
          const uint32_t wc    = tcomp[c].get_pos1().x - tcomp[c].get_pos0().x;
          const uint32_t x_off = static_cast<uint32_t>(tcomp[c].get_pos0().x) - enc_img_x0[c];
          const int32_t *sp    = int_rows[c] + x_off;
          const uint32_t sc    = round_up(wc, 32U);
          sprec_t *dp          = tcomp[c].access_resolution(0)->i_samples + cy * sc;
          dc_shift_row_f(sp, dp, wc, shu, dco);
        }
      }
    }
    for (uint16_t c = 0; c < num_components; ++c)
      t1_encode(tcomp[c].access_resolution(0), tcomp[c].get_ROIshift());
    if (!enc_rate_control) build_packet_headers();
    cleanup_rows();
    tile_part[0]->set_tile_index(this->index);
    tile_part[0]->set_tile_part_index(0);
    return nullptr;
  }

  // NL > 0: stateful FDWT with streaming input.
  for (uint16_t c = 0; c < num_components; ++c) tcomp[c].init_line_encode();

    // Set up DWT–HT block encoder overlap.
    // For each component, if hl_y0 == lh_y0 for every FDWT level (true for tile
    // origins aligned to 2^NL), pre-allocate one flat sample/state slab for all
    // HL/LH/HH codeblocks and wire up the per-level dispatch contexts.
    // Otherwise the component falls back to sequential encode after finalize.
#ifdef OPENHTJ2K_THREAD
  std::atomic<int> enc_remaining{0};
  // Publish through epc so pool-pushed lambdas can find it without spending a
  // capture slot — see EncodePoolCtx::tile_remaining.  epc is guaranteed to
  // exist at this point (created by init_line_encode above).
  epc->tile_remaining = &enc_remaining;
#endif
  std::vector<bool> comp_overlap(num_components, false);
  // Per-component "is the int32 FDWT pipeline active?".  Set true alongside
  // comp_overlap when transformation == 1.  Read after the overlap-setup pass
  // to choose between int RCT + push_line_enc_i32 (fast) and float RCT +
  // push_line_enc (legacy).
  std::vector<bool> comp_use_i32(num_components, false);

  for (uint16_t c = 0; c < num_components; ++c) {
    const uint8_t NL = tcomp[c].get_dwt_levels();
    auto *le         = tcomp[c].get_line_enc();
    if (!le || le->NL_active == 0) continue;

    // create_resolutions() decided whether the strip pipeline applies (see there) and
    // left out the subband buffers only where it does; the fallback writes to them.
    fdwt_level_sink_ctx *le_ctxs = le->ctxs.get();
    if (!tcomp[c].enc_no_subband_buffers) continue;
    for (int32_t i = 0; i < le->NL_active; ++i) {
      if (le_ctxs[i].hl_y0 != le_ctxs[i].lh_y0 || le_ctxs[i].hl_h == 0) {
        open_htj2k::detail::fail("streaming encoder: tile-component %u does not fit the strip pipeline.",
                                 c);
      }
    }

    auto &streaming_scratch = get_thread_streaming_scratch();
    const int32_t cb_h_val  = static_cast<int32_t>(tcomp[c].get_codeblock_size().y);
    // Reversible 5/3 components in the overlap path use the int32 FDWT pipeline:
    // sink_quantize_row_i32 reads int32 directly (no cvttps/mul_ps per sample),
    // and adv_step_f / emit_ready_f dispatch through the int32 lifting primitives
    // already wired by PR #389.  Non-overlap fallback stays float because
    // t1_encode reads subband i_samples as float.
    const bool use_i32_pipe  = (tcomp[c].get_transformation() == 1);
    fdwt_2d_state *le_states = le->states.get();
    bool any_level_allocated = false;

    // PR2: choose N = 1 + pool_size (capped at MAX_STRIP_N = 8) for the
    // per-(component, level) strip ring.  Larger N lets the FDWT main thread
    // stamp ahead of cleanup workers without blocking; too-small N would
    // recreate the "Phase 2 attempt 1"-class regression where serial emit
    // ordering destroys the FDWT/cleanup overlap built in PR #389.  Single-
    // threaded mode (no pool, or num_threads()==1) collapses to N=1: the
    // wait barrier and per-slot decrement become no-ops in the hot path.
    int32_t strip_N = 1;
#ifdef OPENHTJ2K_THREAD
    if (pool != nullptr && pool->num_threads() > 1) {
      const int32_t cap = static_cast<int32_t>(fdwt_level_sink_ctx::MAX_STRIP_N);
      strip_N           = std::min<int32_t>(cap, 1 + static_cast<int32_t>(pool->num_threads()));
    }
#endif
    // Rate control codes a strip two strips later (stamp_strip_pointers): two slots at least.
    if (enc_rate_control) strip_N = std::max<int32_t>(strip_N, 2);

    for (int32_t i = 0; i < le->NL_active; ++i) {
      j2k_resolution *cr = tcomp[c].access_resolution(static_cast<uint8_t>(i + 1));
      auto &cx           = le_ctxs[i];

      // Effective code-block height = the code-block-row pitch this subband is
      // actually striped at.  When a precinct is smaller than the code-block,
      // Rec. ITU-T T.800 B.7 clamps the code-block to the precinct-subband
      // (ycb' = min(ycb, PPy-1)), shrinking that pitch.  Striping at the
      // effective pitch lets precincts that hold a single (clamped) code-block
      // per subband — e.g. the ISO/IEC 15444-18 profiles — encode correctly,
      // while default (max) precincts keep the nominal pitch unchanged.
      const element_siz log2PP = tcomp[c].get_precinct_size(static_cast<uint8_t>(i + 1));
      const int32_t cb_h_eff =
          (log2PP.y >= 1) ? std::min(cb_h_val, static_cast<int32_t>(1) << (log2PP.y - 1)) : cb_h_val;
      // cx.cb_h and cx.num_cblk_rows are set only once this level's overlap
      // state (cblk_row_done, strip ring) exists: the sink callback treats
      // cb_h > 0 as "overlap active".  A level skipped below keeps cb_h == 0.
      const int32_t num_cblk_rows = (std::max(cx.hl_h, cx.lh_h) + cb_h_eff - 1) / cb_h_eff;
      if (num_cblk_rows <= 0) continue;

      // Compute per-strip sample footprint; the scratch slot for this level
      // needs to fit the LARGEST strip, not the sum across all strips.
      std::vector<uint32_t> strip_g(static_cast<size_t>(num_cblk_rows), 0);
      for (uint32_t p = 0; p < cr->npw * cr->nph; ++p) {
        j2k_precinct *cp = cr->access_precinct(p);
        for (uint8_t b = 0; b < cr->num_bands; ++b) {
          j2k_precinct_subband *cpb = cp->access_pband(b);
          const int32_t band_y0     = (b == 0) ? cx.hl_y0 : cx.lh_y0;
          for (uint32_t cb = 0; cb < cpb->num_codeblock_x * cpb->num_codeblock_y; ++cb) {
            j2k_codeblock *block     = cpb->access_codeblock(cb);
            const uint32_t QWx2      = round_up(block->size.x, 8U);
            const uint32_t QHx2      = round_up(block->size.y, 8U);
            const int32_t cblk_y_abs = static_cast<int32_t>(block->pos0.y);
            const int32_t br_idx     = (cblk_y_abs - band_y0) / cb_h_eff;
            if (br_idx < 0 || br_idx >= num_cblk_rows) continue;
            strip_g[static_cast<size_t>(br_idx)] += QWx2 * QHx2;
          }
        }
      }
      uint32_t max_g = 0;
      for (int32_t br = 0; br < num_cblk_rows; ++br) {
        const uint32_t g = strip_g[static_cast<size_t>(br)];
        if (g > max_g) max_g = g;
      }
      // No code-blocks: the subbands of this level are empty (the image is
      // smaller than the DWT levels need; then so are all coarser levels).
      if (max_g == 0) continue;

      streaming_scratch.reserve(c, static_cast<size_t>(i), static_cast<size_t>(strip_N), max_g);
      any_level_allocated = true;

      cx.cb_h          = cb_h_eff;
      cx.num_cblk_rows = num_cblk_rows;
      cx.cblk_row_done = MAKE_UNIQUE<std::atomic<uint8_t>[]>(static_cast<size_t>(num_cblk_rows));
      for (int32_t br = 0; br < num_cblk_rows; ++br) {
        uint8_t init_flags = 0;
        if (br * cb_h_eff >= cx.hl_h) init_flags |= 1;  // no HL codeblocks in this row
        if (br * cb_h_eff >= cx.lh_h) init_flags |= 2;  // no LH/HH codeblocks in this row
        cx.cblk_row_done[static_cast<size_t>(br)].store(init_flags, std::memory_order_relaxed);
      }
      cx.enc_cr       = cr;
      cx.enc_ROIshift = tcomp[c].get_ROIshift();
      cx.enc_epc      = epc;
#ifdef OPENHTJ2K_THREAD
      cx.enc_pool      = pool;
      cx.enc_remaining = &enc_remaining;
#endif

      // Build per-band codeblock pointer tables for fused sink-quantize.
      // Codeblocks are stored in band-raster (cy, cx) order so the streaming
      // sink can address any codeblock as sink_cblks[b][cy * ncx + cx],
      // independent of the precinct partition.  Precincts tile the subband on
      // a regular grid (precinct dimensions are whole multiples of the
      // codeblock size), so each precinct's codeblocks are placed at their
      // global (row, column) offset within the subband.  x_start holds one
      // band-relative x offset per codeblock column (sink_quantize_row indexes
      // it by column only).
      const uint32_t npw = cr->npw, nph = cr->nph;
      for (uint8_t b = 0; b < cr->num_bands; ++b) {
        auto &vec  = cx.sink_cblks[b];
        auto &xvec = cx.sink_x_start[b];
        vec.clear();
        xvec.clear();

        // Codeblock width per precinct column and height per precinct row
        // (uniform within a column/row; empty precinct-subbands contribute 0),
        // plus the band's left coefficient origin for band-relative x offsets.
        std::vector<uint32_t> col_ncx(npw, 0), row_ncy(nph, 0);
        int32_t band_x0 = INT32_MAX;
        for (uint32_t ppy = 0; ppy < nph; ++ppy) {
          for (uint32_t ppx = 0; ppx < npw; ++ppx) {
            j2k_precinct_subband *cpb = cr->access_precinct(ppy * npw + ppx)->access_pband(b);
            if (!cpb->num_codeblock_x || !cpb->num_codeblock_y) continue;
            col_ncx[ppx] = std::max(col_ncx[ppx], cpb->num_codeblock_x);
            row_ncy[ppy] = std::max(row_ncy[ppy], cpb->num_codeblock_y);
            band_x0      = std::min(band_x0, static_cast<int32_t>(cpb->pos0.x));
          }
        }
        // Prefix offsets and totals over the precinct grid.
        std::vector<uint32_t> col_off(npw, 0), row_off(nph, 0);
        uint32_t ncx_total = 0, ncy_total = 0;
        for (uint32_t ppx = 0; ppx < npw; ++ppx) {
          col_off[ppx] = ncx_total;
          ncx_total += col_ncx[ppx];
        }
        for (uint32_t ppy = 0; ppy < nph; ++ppy) {
          row_off[ppy] = ncy_total;
          ncy_total += row_ncy[ppy];
        }
        if (ncx_total == 0 || ncy_total == 0) {
          cx.sink_num_cblk_x[b] = 0;
          cx.sink_num_cblk_y[b] = 0;
          continue;
        }

        vec.assign(static_cast<size_t>(ncx_total) * ncy_total, nullptr);
        xvec.assign(ncx_total, 0);
        for (uint32_t ppy = 0; ppy < nph; ++ppy) {
          for (uint32_t ppx = 0; ppx < npw; ++ppx) {
            j2k_precinct_subband *cpb = cr->access_precinct(ppy * npw + ppx)->access_pband(b);
            if (!cpb->num_codeblock_x || !cpb->num_codeblock_y) continue;
            for (uint32_t cy_cb = 0; cy_cb < cpb->num_codeblock_y; ++cy_cb) {
              for (uint32_t cx_cb = 0; cx_cb < cpb->num_codeblock_x; ++cx_cb) {
                j2k_codeblock *block = cpb->access_codeblock(cx_cb + cy_cb * cpb->num_codeblock_x);
                const uint32_t g_cx  = col_off[ppx] + cx_cb;
                const uint32_t g_cy  = row_off[ppy] + cy_cb;
                vec[static_cast<size_t>(g_cy) * ncx_total + g_cx] = block;
                xvec[g_cx] = static_cast<int32_t>(block->pos0.x) - band_x0;
              }
            }
          }
        }
        cx.sink_num_cblk_x[b] = static_cast<int32_t>(ncx_total);
        cx.sink_num_cblk_y[b] = static_cast<int32_t>(ncy_total);
      }
      cx.sink_quantize = true;

      // Wire per-strip scratch ring (N slots per level).  Done AFTER the
      // sink_cblks tables are built because stamp_strip_pointers walks
      // sink_cblks[b][br * ncx + xi] for each new strip.  Copy slot pointers
      // into cx for direct access in the sink-fn hot path; point
      // strip_remaining at the LevelRing's atomic[N] (which lives in the
      // thread_local StreamingPerCompScratch, stable across encodes).
      // last_stamped_br = -1 forces the first sink_fn call to trigger a
      // stamp before sink_quantize_row reads block->sample_buf.
      auto &ring = streaming_scratch.ring(c, static_cast<size_t>(i));
      cx.strip_N = strip_N;
      for (int32_t s = 0; s < strip_N; ++s) {
        cx.strip_gbufs[s] = ring.slots[static_cast<size_t>(s)].gbuf;
      }
      cx.strip_remaining = ring.remaining.get();
      cx.last_stamped_br = -1;

      for (uint8_t lv = 1; lv <= NL; ++lv) {
        j2k_resolution *cr_lv = tcomp[c].access_resolution(lv);
        for (uint8_t b = 0; b < cr_lv->num_bands; ++b) {
          j2k_subband *sb = cr_lv->access_subband(b);
          if (sb->orientation != BAND_LL && sb->i_samples != nullptr) {
            aligned_mem_free(sb->i_samples - DWT_LEFT_SLACK);
            sb->i_samples = nullptr;
          }
        }
      }
    }

    if (!any_level_allocated) continue;
    // Flip int32 dispatch (ctx + state) for *every* level in the chain,
    // including levels skipped above for having no code-blocks: each level
    // pushes its LP rows to the next coarser one via fdwt_2d_state_push_row,
    // so they must all agree on the sample type.
    for (int32_t i = 0; i < le->NL_active; ++i) {
      le_ctxs[i].use_i32   = use_i32_pipe;
      le_states[i].use_i32 = use_i32_pipe;
    }
    comp_overlap[c] = true;
    comp_use_i32[c] = use_i32_pipe;
  }

  // MCT (RCT) is applied as a single 3-component transform on the R/G/B
  // sources before per-component FDWT.  We can skip the float RCT entirely
  // (saving the int→float pass) only when all three MCT components are on
  // the int32 pipeline.  If any of the three falls back to float (e.g. mixed
  // overlap eligibility), we keep the float RCT for the whole MCT bundle —
  // splitting it would require a second per-component transform pass.
  const bool mct_all_use_i32 =
      MCT && num_components >= 3 && comp_use_i32[0] && comp_use_i32[1] && comp_use_i32[2];

  for (uint32_t y = 0; y < height; ++y) {
    src_fn(top0.y + y - enc_img_y0, int_rows.data(), num_components);
    if (MCT && num_components >= 3) {
      // Apply DC offset to tile-local portion of components 0,1,2 in-place.
      const uint32_t x_off0 = static_cast<uint32_t>(tcomp[0].get_pos0().x) - enc_img_x0[0];
      for (uint32_t c = 0; c < 3; ++c) {
        const int32_t dco = tcomp[c].lb_dc_offset;
        const int32_t shu = tcomp[c].lb_dc_shiftup;
        int32_t *row      = int_rows[c] + x_off0;
        if (shu >= 0)
          for (uint32_t x = 0; x < width; ++x) row[x] = shl_i32(row[x], shu) - dco;
        else  // above FRACBITS bits: DC only; the ICT output is scaled below
          for (uint32_t x = 0; x < width; ++x) row[x] -= dco;
      }
      if (mct_all_use_i32) {
        // Reversible MCT (RCT) is exact integer; do it in place on int_rows,
        // then hand the int32 rows directly to the FDWT pipeline.  Skips the
        // float RCT (int→ycbcr→float scale) and the cvttps inside the float
        // push_line_enc entry — two passes worth of work per sample.
        cvt_rgb_to_ycbcr[1](int_rows[0] + x_off0, int_rows[1] + x_off0, int_rows[2] + x_off0, width, 1);
        for (uint32_t c = 0; c < 3; ++c) tcomp[c].push_line_enc_i32(int_rows[c] + x_off0);
      } else {
        // Convert RGB→YCbCr float into scratch float rows
        cvt_rgb_to_ycbcr_float[ct_idx](int_rows[0] + x_off0, int_rows[1] + x_off0, int_rows[2] + x_off0,
                                       float_rows[0], float_rows[1], float_rows[2], width, 1, stride);
        if (tcomp[0].lb_dc_shiftup < 0) {
          const float scale = dc_shift_scale(tcomp[0].lb_dc_shiftup);
          for (uint32_t c = 0; c < 3; ++c) scale_row_f(float_rows[c], width, scale);
        }
        for (uint32_t c = 0; c < 3; ++c) tcomp[c].push_line_enc(float_rows[c]);
      }
      // Extra components without MCT
      for (uint16_t c = 3; c < num_components; ++c) {
        if (!enc_takes_row(c, top0.y + y)) continue;
        const int32_t dco    = tcomp[c].lb_dc_offset;
        const int32_t shu    = tcomp[c].lb_dc_shiftup;
        const uint32_t wc    = tcomp[c].get_pos1().x - tcomp[c].get_pos0().x;
        const uint32_t x_off = static_cast<uint32_t>(tcomp[c].get_pos0().x) - enc_img_x0[c];
        const int32_t *sp    = int_rows[c] + x_off;
        if (comp_use_i32[c]) {
          // Write DC-offset int row into float_rows reinterpreted as int32 scratch,
          // then push int32 directly — avoids the int→float pass per sample.
          int32_t *idst = reinterpret_cast<int32_t *>(float_rows[c]);
          assert(shu >= 0);  // the int32 pipeline is reversible only, so shu is 0
          for (uint32_t x = 0; x < wc; ++x) idst[x] = shl_i32(sp[x], shu) - dco;
          tcomp[c].push_line_enc_i32(idst);
        } else {
          dc_shift_row_f(sp, float_rows[c], wc, shu, dco);
          tcomp[c].push_line_enc(float_rows[c]);
        }
      }
    } else {
      for (uint16_t c = 0; c < num_components; ++c) {
        if (!enc_takes_row(c, top0.y + y)) continue;
        const int32_t dco    = tcomp[c].lb_dc_offset;
        const int32_t shu    = tcomp[c].lb_dc_shiftup;
        const uint32_t wc    = tcomp[c].get_pos1().x - tcomp[c].get_pos0().x;
        const uint32_t x_off = static_cast<uint32_t>(tcomp[c].get_pos0().x) - enc_img_x0[c];
        const int32_t *sp    = int_rows[c] + x_off;
        if (comp_use_i32[c]) {
          int32_t *idst = reinterpret_cast<int32_t *>(float_rows[c]);
          assert(shu >= 0);  // the int32 pipeline is reversible only, so shu is 0
          for (uint32_t x = 0; x < wc; ++x) idst[x] = shl_i32(sp[x], shu) - dco;
          tcomp[c].push_line_enc_i32(idst);
        } else {
          dc_shift_row_f(sp, float_rows[c], wc, shu, dco);
          tcomp[c].push_line_enc(float_rows[c]);
        }
      }
    }
  }

  for (uint16_t c = 0; c < num_components; ++c) tcomp[c].finalize_line_encode();
  if (epc->rc != nullptr) rc_flush(epc);  // rate control: code what the strips measured

    // Wait for all overlapped HT block encoder tasks dispatched from the DWT sink.
#ifdef OPENHTJ2K_THREAD
  while (enc_remaining.load(std::memory_order_acquire) > 0) std::this_thread::yield();
#endif

  // For components that used the overlap path, HL/LH/HH are already encoded.
  // For fallback components, encode HL/LH/HH sequentially now.
  // In both cases, encode LL0 (r=0) sequentially — it's complete only after
  // finalize_line_encode() flushes the coarsest DWT stage.
  for (uint16_t c = 0; c < num_components; ++c) {
    const uint8_t ROIshift = tcomp[c].get_ROIshift();
    const uint8_t NL       = tcomp[c].get_dwt_levels();
    if (!comp_overlap[c]) {
      j2k_resolution *cr = tcomp[c].access_resolution(NL);
      for (uint8_t r = NL; r > 0; --r) {
        t1_encode(cr, ROIshift);
        cr = tcomp[c].access_resolution(static_cast<uint8_t>(r - 1));
      }
      // cr is now access_resolution(0) — LL0 encoded below
    }
    t1_encode(tcomp[c].access_resolution(0), ROIshift);
  }

  // No per-encode free: streaming scratch is owned by the thread_local
  // StreamingPerCompScratch (see get_thread_streaming_scratch) and retained
  // across encodes so its pages remain mapped and resident.

  if (!enc_rate_control) build_packet_headers();
  cleanup_rows();

  tile_part[0]->set_tile_index(this->index);
  tile_part[0]->set_tile_part_index(0);
  return nullptr;
}

OPENHTJ2K_MAYBE_UNUSED uint8_t j2k_tile::get_byte_from_tile_buf() { return this->tile_buf->get_byte(); }

OPENHTJ2K_MAYBE_UNUSED uint8_t j2k_tile::get_bit_from_tile_buf() { return this->tile_buf->get_bit(); }

OPENHTJ2K_MAYBE_UNUSED uint32_t j2k_tile::get_length() const { return length; }

j2k_tile_component *j2k_tile::get_tile_component(uint16_t c) { return &this->tcomp[c]; }

uint32_t j2k_tile::get_tile_part_size() const {
  uint32_t np = 0;
  for (uint16_t c = 0; c < num_components; c++) {
    for (uint8_t r = 0; r <= tcomp[c].NL; r++) {
      j2k_resolution *cr = tcomp[c].access_resolution(r);
      np += cr->npw * cr->nph;
    }
  }
  np *= numlayers;
  const uint32_t sop_overhead = static_cast<uint32_t>(6 * np * (use_SOP ? 1 : 0));
  return length + sop_overhead + static_cast<uint32_t>(tph_bytes.size())
         + 14;  // +14 = SOT marker (12) + SOD marker (2)
}

OPENHTJ2K_MAYBE_UNUSED uint32_t j2k_tile::get_buf_length() { return tile_buf->get_total_length(); }
}  // namespace open_htj2k
