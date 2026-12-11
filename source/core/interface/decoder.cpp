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
#include <atomic>
#include <cstring>
#include <cstdio>
#include <functional>
#include <exception>
#include <memory>
#include <stdexcept>
#include <thread>
#include "decoder.hpp"
#include "jph.hpp"
// GCC 7.x claims C++17 (__cplusplus >= 201703L) but ships <filesystem>
// only as <experimental/filesystem>, so the language-version check alone
// is not sufficient.  Use __has_include when available (GCC 5+, Clang,
// MSVC 2017+) and fall back to the language-version test otherwise.
#if defined(__has_include)
  #if __has_include(<filesystem>) && ((defined(_MSVC_LANG) && _MSVC_LANG >= 201703L) || __cplusplus >= 201703L)
    #define OPENHTJ2K_HAS_FILESYSTEM 1
  #endif
#elif ((defined(_MSVC_LANG) && _MSVC_LANG >= 201703L) || __cplusplus >= 201703L)
  #define OPENHTJ2K_HAS_FILESYSTEM 1
#endif

#ifdef OPENHTJ2K_HAS_FILESYSTEM
  #include <filesystem>
#else
  #include <sys/stat.h>
#endif
#include "coding_units.hpp"
#include "stream_row_map.hpp"
#include "ThreadPool.hpp"
#include "thread_count.hpp"
#ifdef _OPENMP
  #include <omp.h>
  #include "message_internal.hpp"
#endif
namespace open_htj2k {
// An instance created with num_threads == 1 runs on the calling thread only, even when
// another instance has created the shared pool (see ThreadPool::SingleThreadScope).
#ifdef OPENHTJ2K_THREAD
  #define OPENHTJ2K_SINGLE_THREAD_SCOPE(single) ThreadPool::SingleThreadScope single_thread_scope(single)
#else
  #define OPENHTJ2K_SINGLE_THREAD_SCOPE(single) (void)(single)
#endif

// An empty input holds no codestream.  Rejecting it also keeps the memcpy() of the
// input below from being called with a null source pointer.
static void require_input(const uint8_t *buf, size_t length) {
  if (buf == nullptr || length == 0) {
    open_htj2k::detail::fail("no codestream data: the input is empty.");
  }
}

class openhtj2k_decoder_impl {
 private:
#ifdef OPENHTJ2K_THREAD
  // First member: keeps the shared pool alive until everything below is gone.
  ThreadPoolLease pool_lease_;
#endif
  j2c_src_memory in;
  uint8_t reduce_NL;
  bool single_thread_ = false;  // num_threads == 1: never use the shared pool
  // The thread count of the constructor or of the last init()/init_borrow() that took one;
  // the three-argument init() and init_borrow() reuse it.  1 until one is given.
  uint32_t num_threads_ = 1;
  uint32_t row_lo_    = 0;
  uint32_t row_limit_ = UINT32_MAX;
  uint32_t col_lo_    = 0;
  uint32_t col_hi_    = UINT32_MAX;
  bool skip_mct_      = false;
  bool is_codestream_set;
  bool is_parsed;
  // The last invoke*() found data of the image missing (is_truncated()).
  bool truncated_ = false;
  // A tile without a tile-part was reported in this decode: the others stay silent
  // (j2k_tile::report_no_tile_part()).
  bool no_tile_part_reported_ = false;
  j2k_main_header main_header;
  stream_row_map stream_map_;   // output rows of the streaming entry points (parse())
  uint32_t enum_cs;             // EnumCS from JPH colr box; 0 for raw codestreams
  std::vector<uint8_t> jph_file_buf;  // owns full file data when input is a JPH file

  // ── Single-tile cache (RFC 9828 streaming opt-in) ─────────────────────
  // When single_tile_reuse_enabled_ is set, invoke_line_based_stream_reuse()
  // keeps the decoded tile alive across calls so the next frame can reuse
  // every aligned allocation hanging off tcomp[] → resolution[] → precinct[]
  // → j2k_codeblock (compressed buffers, tagtrees, ring buffers, line_dec
  // sub-objects).  The structure is kept while the frames' headers describe the
  // same one (read_reuse_tile()): cached_main_fingerprint_ is the hash of the
  // structure-shaping main-header marker segments and the resolution reduction,
  // cached_tile_fingerprint_ that of the tile-part headers, of the last frame
  // decoded on it (0 when none was).
  bool single_tile_reuse_enabled_      = false;
  std::vector<j2k_tile> cached_tileSet_;
  uint64_t cached_main_fingerprint_ = 0;
  uint64_t cached_tile_fingerprint_ = 0;

  // JPIP partial-decode filter: invoked per-packet during every subsequent
  // invoke*() call, once per (t, c, r, p_rc).  An empty std::function means
  // "no filter" — the tile-level precinct_filter_ stays unset and all
  // precincts decode normally.
  std::function<bool(uint16_t, uint16_t, uint8_t, uint32_t)> precinct_filter_;

  // JPIP packet observer: called with per-packet byte ranges relative to
  // each tile's tile_buf.  Empty std::function means "do not observe".
  std::function<void(uint16_t, uint16_t, uint8_t, uint32_t, uint16_t, uint64_t, uint64_t)>
      packet_observer_;

 public:
  bool single_thread() const { return single_thread_; }
  openhtj2k_decoder_impl();
  openhtj2k_decoder_impl(const char *, uint8_t reduce_NL, uint32_t num_threads);
  openhtj2k_decoder_impl(const uint8_t *, size_t, uint8_t reduce_NL, uint32_t num_threads);
  ~openhtj2k_decoder_impl();
  void init(const uint8_t *, size_t, uint8_t reduce_NL, uint32_t num_threads);
  void init_borrow(uint8_t *, size_t, uint8_t reduce_NL, uint32_t num_threads);
  void init(const uint8_t *buf, size_t length, uint8_t r) { init(buf, length, r, num_threads_); }
  void init_borrow(uint8_t *buf, size_t length, uint8_t r) { init_borrow(buf, length, r, num_threads_); }
  void parse();
  OPENHTJ2K_NODISCARD uint16_t get_num_component() const;
  OPENHTJ2K_NODISCARD uint32_t get_component_width(uint16_t) const;
  OPENHTJ2K_NODISCARD uint32_t get_component_height(uint16_t) const;
  OPENHTJ2K_NODISCARD uint8_t get_component_depth(uint16_t) const;
  OPENHTJ2K_NODISCARD bool get_component_signedness(uint16_t) const;
  OPENHTJ2K_NODISCARD uint32_t get_colorspace() const { return enum_cs; }
  OPENHTJ2K_NODISCARD uint8_t get_mct() const {
    return main_header.COD ? main_header.COD->use_color_trafo() : 0;
  }
  uint8_t get_minimum_DWT_levels();
  uint8_t get_max_safe_reduce_NL();
  uint32_t get_stream_row_count() const;
  uint32_t get_stream_component_row(uint16_t c, uint32_t y) const;

  void invoke_line_based(std::vector<int32_t *> &, std::vector<uint32_t> &, std::vector<uint32_t> &,
                         std::vector<uint8_t> &, std::vector<bool> &);
  void invoke_line_based_stream(std::function<void(uint32_t, int32_t *const *, uint16_t)> cb,
                                std::vector<uint32_t> &, std::vector<uint32_t> &,
                                std::vector<uint8_t> &, std::vector<bool> &);
  void invoke_line_based_stream_reuse(std::function<void(uint32_t, int32_t *const *, uint16_t)> cb,
                                       std::vector<uint32_t> &, std::vector<uint32_t> &,
                                       std::vector<uint8_t> &, std::vector<bool> &);
  void invoke_line_based_direct(PlanarOutputDesc *descs, uint16_t nc,
                                std::vector<uint32_t> &, std::vector<uint32_t> &,
                                std::vector<uint8_t> &, std::vector<bool> &);
  void enable_single_tile_reuse(bool on);
  void set_row_limit(uint32_t limit) { row_limit_ = limit; }
  void set_row_range(uint32_t row_lo, uint32_t row_hi) {
    row_lo_    = row_lo;
    row_limit_ = row_hi;
  }
  void set_col_range(uint32_t col_lo, uint32_t col_hi) {
    col_lo_ = col_lo;
    col_hi_ = col_hi;
  }
  void set_skip_mct(bool skip) { skip_mct_ = skip; }
  bool is_truncated() const { return truncated_; }
  // Called at the start of every decode: the flag describes the last one.
  void reset_truncated() {
    truncated_             = false;
    no_tile_part_reported_ = false;
  }
  // Reads the tile-parts up to the EOC marker, handing each SOT marker segment to
  // add_tile_part, which reads the rest of the tile-part into its tile.  A codestream
  // that ends first is truncated: the tile-part it ends in keeps the bytes there are, or
  // is left out when the codestream ends inside its header, and the decode goes on with
  // the data read (reported once per decode, is_truncated()).
  void read_tile_parts(const std::function<void(SOT_marker &)> &add_tile_part);
  // After a tile's packets are read (create_tile_buf()): notes a tile that lacks data.
  void note_tile_data(const j2k_tile &tile) {
    if (tile.is_data_missing()) truncated_ = true;
    if (tile.has_no_tile_part()) no_tile_part_reported_ = true;
  }
  void set_precinct_filter(std::function<bool(uint16_t, uint16_t, uint8_t, uint32_t)> f);
  void set_packet_observer(
      std::function<void(uint16_t, uint16_t, uint8_t, uint32_t, uint16_t, uint64_t, uint64_t)> f);

  // Binds precinct_filter_'s (t, c, r, p_rc) signature into a (c, r, p_rc)
  // closure for the given tile and installs it on the tile (or clears it
  // when precinct_filter_ is empty).  Called just before each
  // create_tile_buf() so the packet-parsing loop sees the current filter.
  void install_precinct_filter(j2k_tile &tile, uint16_t tile_idx);

  // Analogous to install_precinct_filter but for the packet observer.
  void install_packet_observer(j2k_tile &tile, uint16_t tile_idx);

  // How many of num_tiles tiles decode_tiles() keeps set up at a time: 1 decodes them one
  // after another, each with the whole thread pool; more decodes that many side by side,
  // each on one thread of the pool.
  uint32_t tile_window(uint64_t num_tiles) const;
  // Decodes the tiles order[0], order[1], ... of tileSet: sets each one up on this thread,
  // in that order (prepare(slot, t), then its filters and create_tile_buf()), decodes it
  // with decode(slot, t) and destroys it, in that order too.  slot < window names the
  // caller's state for the tile while it is set up.  With a window of more than one tile,
  // decode() runs on the thread pool, for up to window tiles at a time, each on one thread;
  // an error is still the one the first failing tile raises.
  template <typename Prepare, typename Decode>
  void decode_tiles(std::vector<j2k_tile> &tileSet, const std::vector<uint32_t> &order, uint32_t window,
                    Prepare &prepare, Decode &decode);

  // Single-tile reuse: sets up cached_tileSet_[0] for this frame, reads its tile-parts and
  // creates its tile buffer, keeping the structure of the last frame decoded when this
  // frame's headers describe the same one and building it afresh otherwise.  The cache
  // counts as holding no decoded frame until the caller records the returned fingerprints
  // after decoding.
  struct reuse_fingerprints {
    uint64_t main_header, tile_parts;
  };
  reuse_fingerprints read_reuse_tile(const char *entry_point);
  void drop_reuse_cache() {
    cached_tileSet_.clear();
    cached_main_fingerprint_ = 0;
    cached_tile_fingerprint_ = 0;
  }

  // The decoders reconstruct samples, add the DC offset and clamp in 32-bit integers and
  // hand out int32_t samples (ISO/IEC 15444-1 allows up to 38 bits).  That leaves room
  // for the overshoot of lossy reconstruction above and below the sample range up to
  // 30-bit unsigned and 31-bit signed samples: refuse deeper ones.
  void require_int32_samples() {
    const uint16_t nc = main_header.SIZ->get_num_components();
    for (uint16_t c = 0; c < nc; ++c) {
      const uint8_t bd = main_header.SIZ->get_bitdepth(c);
      const bool sg    = main_header.SIZ->is_signed(c);
      if (bd > (sg ? 31 : 30)) {
        open_htj2k::detail::fail(
            "component %u has %u-bit %s samples: not supported, the decoder takes up to 30-bit unsigned "
            "and 31-bit signed samples.",
            static_cast<unsigned>(c), static_cast<unsigned>(bd), sg ? "signed" : "unsigned");
      }
    }
  }

  // A component without samples at the resolution being decoded (no columns, or no rows:
  // the image is narrower than the component's subsampling step, or the resolution
  // reduction left it nothing) still has as many empty rows as the image is high, and the
  // rows of the image follow from every component.  The decoder went through all of them:
  // a codestream of 94 bytes declaring 2^32 rows kept it busy for minutes.  Such an image
  // is refused.
  void require_samples() {
    if (reduce_NL > get_max_safe_reduce_NL()) return;  // refused by the caller, in its own words
    element_siz siz, Osiz, Rsiz;
    main_header.SIZ->get_image_size(siz);
    main_header.SIZ->get_image_origin(Osiz);
    const uint16_t nc = main_header.SIZ->get_num_components();
    for (uint16_t c = 0; c < nc; ++c) {
      main_header.SIZ->get_subsampling_factor(Rsiz, c);
      const uint32_t w = reduced_extent(ceil_int(Osiz.x, Rsiz.x), ceil_int(siz.x, Rsiz.x), reduce_NL);
      const uint32_t h = reduced_extent(ceil_int(Osiz.y, Rsiz.y), ceil_int(siz.y, Rsiz.y), reduce_NL);
      if (w == 0 || h == 0) {
        open_htj2k::detail::fail("component %u has no samples (%u x %u%s): not supported.",
                                 static_cast<unsigned>(c), w, h,
                                 reduce_NL != 0 ? " at the reduced resolution" : "");
      }
    }
  }

  void destroy();
};

openhtj2k_decoder_impl::openhtj2k_decoder_impl() {
  reduce_NL         = 0;
  is_codestream_set = false;
  is_parsed         = false;
  enum_cs           = 0;
}

openhtj2k_decoder_impl::openhtj2k_decoder_impl(const char *filename, const uint8_t r, uint32_t num_threads)
    : reduce_NL(r), is_codestream_set(false), is_parsed(false), enum_cs(0) {
  single_thread_ = (num_threads == 1);
  num_threads_   = num_threads;
  uintmax_t file_size;
#ifdef OPENHTJ2K_HAS_FILESYSTEM
  try {
    file_size = std::filesystem::file_size(filename);
  } catch (std::filesystem::filesystem_error &) {
    throw std::runtime_error(std::string("input file not found: ") + filename);
  }
#else
  struct stat st;
  if (stat(filename, &st) != 0) {
    throw std::runtime_error(std::string("input file not found: ") + filename);
  }
  file_size = static_cast<uintmax_t>(st.st_size);
#endif
  if (file_size == 0) {
    open_htj2k::detail::fail("%s is empty.", filename);
  }
#ifdef OPENHTJ2K_THREAD
  ThreadPool::instance(pool_thread_count(num_threads));
#endif
  // Read the entire file into a temporary buffer for JPH detection.
  FILE *fp = fopen(filename, "rb");
  if (fp == nullptr) {
    open_htj2k::detail::fail("%s cannot be opened.", filename);
  }
  jph_file_buf.resize(static_cast<size_t>(file_size));
  size_t bytes_read = fread(jph_file_buf.data(), sizeof(uint8_t), jph_file_buf.size(), fp);
  fclose(fp);
  if (bytes_read < static_cast<size_t>(file_size)) {
    open_htj2k::detail::fail("%s seems to have not enough data.", filename);
  }
  // Detect JPH/JP2 signature and extract embedded codestream if found.
  jph_info info;
  if (jph_parse_buffer(jph_file_buf.data(), jph_file_buf.size(), info)) {
    enum_cs = info.enum_cs;
    // alloc_memory bounds info.cs_size (size_t) against the 4 GiB limit and
    // throws on overflow, so the memcpy below cannot exceed the allocation.
    in.alloc_memory(info.cs_size);
    memcpy(in.get_buf_pos(), info.cs_data, info.cs_size);
    jph_file_buf.clear();  // no longer needed; codestream is copied into `in`
    jph_file_buf.shrink_to_fit();
  } else {
    // Raw codestream: transfer directly.
    in.alloc_memory(static_cast<size_t>(file_size));
    memcpy(in.get_buf_pos(), jph_file_buf.data(), static_cast<size_t>(file_size));
    jph_file_buf.clear();
    jph_file_buf.shrink_to_fit();
  }
  is_codestream_set = true;
}

openhtj2k_decoder_impl::openhtj2k_decoder_impl(const uint8_t *buf, const size_t length, const uint8_t r,
                                               uint32_t num_threads)
    : reduce_NL(r), is_codestream_set(false), is_parsed(false), enum_cs(0) {
  single_thread_ = (num_threads == 1);
  num_threads_   = num_threads;
  require_input(buf, length);
#ifdef OPENHTJ2K_THREAD
  ThreadPool::instance(pool_thread_count(num_threads));
#endif
  // Detect JPH/JP2 and extract the embedded codestream if present.
  jph_info info;
  if (jph_parse_buffer(buf, length, info)) {
    enum_cs = info.enum_cs;
    // alloc_memory bounds info.cs_size (size_t) against the 4 GiB limit and
    // throws on overflow, so the memcpy below cannot exceed the allocation.
    in.alloc_memory(info.cs_size);
    memcpy(in.get_buf_pos(), info.cs_data, info.cs_size);
  } else {
    in.alloc_memory(length);
    memcpy(in.get_buf_pos(), buf, length);
  }
  is_codestream_set = true;
}

void openhtj2k_decoder_impl::init(const uint8_t *buf, const size_t length, const uint8_t r,
                                  uint32_t num_threads) {
  single_thread_ = (num_threads == 1);
  num_threads_   = num_threads;
  reduce_NL = r;
  enum_cs   = 0;
  // Until this input is in place, parse() must not read the previous one.
  is_codestream_set = false;
  require_input(buf, length);
#ifdef OPENHTJ2K_THREAD
  ThreadPool::instance(pool_thread_count(num_threads));
#endif
  jph_info info;
  if (jph_parse_buffer(buf, length, info)) {
    enum_cs = info.enum_cs;
    // alloc_memory bounds info.cs_size (size_t) against the 4 GiB limit and
    // throws on overflow, so the memcpy below cannot exceed the allocation.
    in.alloc_memory(info.cs_size);
    memcpy(in.get_buf_pos(), info.cs_data, info.cs_size);
  } else {
    in.alloc_memory(length);
    memcpy(in.get_buf_pos(), buf, length);
  }
  is_codestream_set = true;
}

void openhtj2k_decoder_impl::init_borrow(uint8_t *buf, const size_t length, const uint8_t r,
                                          uint32_t num_threads) {
  single_thread_ = (num_threads == 1);
  num_threads_      = num_threads;
  reduce_NL = r;
  enum_cs   = 0;
  is_codestream_set = false;
  require_input(buf, length);
#ifdef OPENHTJ2K_THREAD
  ThreadPool::instance(pool_thread_count(num_threads));
#endif
  // Zero-copy: lend the caller's buffer to the decoder.  The caller must
  // keep the data alive through parse() + invoke*().  16 bytes of readable
  // padding past buf+length are required for SIMD over-reads.
  // JPH/JP2 wrapping is not expected on the RTP path; fall back to copy
  // if detected.
  jph_info info;
  if (jph_parse_buffer(buf, length, info)) {
    // JPH container detected — must copy the embedded codestream.
    enum_cs = info.enum_cs;
    // alloc_memory bounds info.cs_size (size_t) against the 4 GiB limit and
    // throws on overflow, so the memcpy below cannot exceed the allocation.
    in.alloc_memory(info.cs_size);
    memcpy(in.get_buf_pos(), info.cs_data, info.cs_size);
  } else {
    in.borrow_memory(buf, length);
  }
  is_codestream_set = true;
}

void openhtj2k_decoder_impl::parse() {
  if (is_codestream_set == false) {
    open_htj2k::detail::fail(
        "openhtj2k_decoder_impl::openhtj2k_decoder_impl() shall be called before calling "
        "openhtj2k_decoder_impl::parse().");
  }
  // Read main header
  main_header.read(in);
  in.rewind_2bytes();
  {
    element_siz siz, Osiz, Rsiz;
    main_header.SIZ->get_image_size(siz);
    main_header.SIZ->get_image_origin(Osiz);
    const uint16_t num_components = main_header.SIZ->get_num_components();
    std::vector<uint32_t> yr(num_components);
    for (uint16_t c = 0; c < num_components; ++c) {
      main_header.SIZ->get_subsampling_factor(Rsiz, c);
      yr[c] = Rsiz.y;
    }
    stream_map_.init(Osiz.y, siz.y, yr, reduce_NL);
  }
  is_parsed = true;
  truncated_ = false;
}

// For the tile-part whose SOT marker code was just read: whether the codestream holds its
// header, the SOT marker segment and the marker segments up to SOD.  Only a tile-part that
// reaches past the end of the codestream (by its Psot, or with Psot 0) can lack it; a
// header that the bytes there are hold is read as it is, and refused there when malformed.
static bool tile_part_header_present(j2c_src_memory &in) {
  const uint32_t remaining = in.get_remaining();
  const uint8_t *p         = in.get_buf_pos();
  if (remaining < 10) return false;  // Lsot, Isot, Psot, TPsot and TNsot
  const uint32_t Psot = (static_cast<uint32_t>(p[4]) << 24) | (static_cast<uint32_t>(p[5]) << 16)
                        | (static_cast<uint32_t>(p[6]) << 8) | p[7];
  // Psot counts from the SOT marker code, the 2 bytes before p.
  if (Psot >= 2 && Psot - 2 <= remaining) return true;
  uint32_t i = 10;
  for (;;) {
    if (remaining - i < 2) return false;
    const uint32_t marker = (static_cast<uint32_t>(p[i]) << 8) | p[i + 1];
    if (marker == _SOD) return true;
    if (marker >= 0xFF30 && marker <= 0xFF3F) {  // a marker without a segment (A.1.4)
      i += 2;
      continue;
    }
    if (remaining - i < 4) return false;
    const uint32_t Lmar = (static_cast<uint32_t>(p[i + 2]) << 8) | p[i + 3];
    if (Lmar < 2) return true;  // malformed: refused by the header reader
    if (Lmar > remaining - i - 2) return false;
    i += 2 + Lmar;
  }
}

void openhtj2k_decoder_impl::read_tile_parts(const std::function<void(SOT_marker &)> &add_tile_part) {
  while (in.get_remaining() >= 2) {
    const uint16_t word = in.get_word();
    if (word == _EOC) return;
    if (word != _SOT) {
      open_htj2k::detail::fail("SOT marker segment expected but %04X is found", word);
    }
    if (!tile_part_header_present(in)) break;
    SOT_marker sot(in);
    add_tile_part(sot);
  }
  if (!truncated_) {
    open_htj2k::detail::warn("codestream ends before its EOC marker — decoding the partial data.");
  }
  truncated_ = true;
}

uint32_t openhtj2k_decoder_impl::get_stream_row_count() const {
  if (!is_parsed) {
    open_htj2k::detail::fail("parse() shall be called before get_stream_row_count().");
  }
  return stream_map_.n;
}
uint32_t openhtj2k_decoder_impl::get_stream_component_row(uint16_t c, uint32_t y) const {
  if (!is_parsed) {
    open_htj2k::detail::fail("parse() shall be called before get_stream_component_row().");
  }
  return stream_map_.row(c, y);
}

uint16_t openhtj2k_decoder_impl::get_num_component() const { return main_header.SIZ->get_num_components(); }
uint32_t openhtj2k_decoder_impl::get_component_width(uint16_t c) const {
  element_siz size, origin, subsampling_factor;
  main_header.SIZ->get_image_size(size);
  main_header.SIZ->get_image_origin(origin);
  main_header.SIZ->get_subsampling_factor(subsampling_factor, c);

  return ceil_int(size.x, subsampling_factor.x) - ceil_int(origin.x, subsampling_factor.x);
}
uint32_t openhtj2k_decoder_impl::get_component_height(uint16_t c) const {
  element_siz size, origin, subsampling_factor;
  main_header.SIZ->get_image_size(size);
  main_header.SIZ->get_image_origin(origin);
  main_header.SIZ->get_subsampling_factor(subsampling_factor, c);

  return ceil_int(size.y, subsampling_factor.y) - ceil_int(origin.y, subsampling_factor.y);
}
uint8_t openhtj2k_decoder_impl::get_component_depth(uint16_t c) const {
  return main_header.SIZ->get_bitdepth(c);
}
bool openhtj2k_decoder_impl::get_component_signedness(uint16_t c) const {
  return main_header.SIZ->is_signed(c);
}

// Main-header COC markers may appear in any component order, so both functions
// below look at every COC marker rather than walking the components.  A COC for a
// component index the image does not have is ignored.
uint8_t openhtj2k_decoder_impl::get_minimum_DWT_levels() {
  uint8_t NL = main_header.COD->get_dwt_levels();
  for (const auto &coc : main_header.COC) {
    if (coc->get_component_index() >= this->get_num_component()) continue;
    // When DFS is active, SPcoc[0] encodes the DFS index, not level count.
    // Skip this COC for minimum level calculation; use COD's NL instead.
    if (!coc->is_dfs_defined() && NL > coc->get_dwt_levels()) {
      NL = coc->get_dwt_levels();
    }
  }
  return NL;
}

uint8_t openhtj2k_decoder_impl::get_max_safe_reduce_NL() {
  // Start with the non-DFS upper bound.  Reducing by all 32 levels of a 32-level
  // transform is not supported: the reduced coordinates divide by 2^32.
  uint8_t max_r = std::min<uint8_t>(get_minimum_DWT_levels(), 31);
  // For each DFS-active component, further limit to consecutive BIDIR levels from
  // the finest: reducing through a HONLY or VONLY level produces an image that
  // only has half the resolution in one spatial dimension, which is meaningless.
  for (const auto &coc : main_header.COC) {
    if (coc->get_component_index() >= this->get_num_component() || !coc->is_dfs_defined()) continue;
    const DFS_marker *dfs = main_header.get_dfs_marker(coc->get_dfs_index());
    if (dfs != nullptr) {
      uint8_t dfs_safe = dfs->get_max_safe_reduce();
      if (max_r > dfs_safe) max_r = dfs_safe;
    }
  }
  return max_r;
}

void openhtj2k_decoder_impl::destroy() {}

// The pool reference is dropped by pool_lease_, after the other members.
openhtj2k_decoder_impl::~openhtj2k_decoder_impl() {}

// public interface
openhtj2k_decoder::openhtj2k_decoder() { this->impl = MAKE_UNIQUE<openhtj2k_decoder_impl>(); }
openhtj2k_decoder::openhtj2k_decoder(const char *fname, const uint8_t reduce_NL, uint32_t num_threads) {
  this->impl = MAKE_UNIQUE<openhtj2k_decoder_impl>(fname, reduce_NL, num_threads);
}
// on memory decoding
openhtj2k_decoder::openhtj2k_decoder(const uint8_t *buf, size_t length, const uint8_t reduce_NL,
                                     uint32_t num_threads) {
  this->impl = MAKE_UNIQUE<openhtj2k_decoder_impl>(buf, length, reduce_NL, num_threads);
}
void openhtj2k_decoder::init(const uint8_t *buf, size_t length, const uint8_t reduce_NL,
                             uint32_t num_threads) {
  this->impl->init(buf, length, reduce_NL, num_threads);
}
void openhtj2k_decoder::init_borrow(uint8_t *buf, size_t length, const uint8_t reduce_NL,
                                    uint32_t num_threads) {
  this->impl->init_borrow(buf, length, reduce_NL, num_threads);
}
void openhtj2k_decoder::init(const uint8_t *buf, size_t length, const uint8_t reduce_NL) {
  this->impl->init(buf, length, reduce_NL);
}
void openhtj2k_decoder::init_borrow(uint8_t *buf, size_t length, const uint8_t reduce_NL) {
  this->impl->init_borrow(buf, length, reduce_NL);
}
void openhtj2k_decoder::parse() {
  OPENHTJ2K_SINGLE_THREAD_SCOPE(this->impl->single_thread());
  this->impl->parse();
}

uint16_t openhtj2k_decoder::get_num_component() { return this->impl->get_num_component(); }
uint32_t openhtj2k_decoder::get_component_width(uint16_t c) { return this->impl->get_component_width(c); }
uint32_t openhtj2k_decoder::get_component_height(uint16_t c) { return this->impl->get_component_height(c); }
uint8_t openhtj2k_decoder::get_component_depth(uint16_t c) { return this->impl->get_component_depth(c); }
bool openhtj2k_decoder::get_component_signedness(uint16_t c) {
  return this->impl->get_component_signedness(c);
}
uint8_t openhtj2k_decoder::get_minumum_DWT_levels() { return this->impl->get_minimum_DWT_levels(); }
uint8_t openhtj2k_decoder::get_max_safe_reduce_NL() { return this->impl->get_max_safe_reduce_NL(); }
uint32_t openhtj2k_decoder::get_stream_row_count() { return this->impl->get_stream_row_count(); }
uint32_t openhtj2k_decoder::get_stream_component_row(uint16_t c, uint32_t y) {
  return this->impl->get_stream_component_row(c, y);
}
uint32_t openhtj2k_decoder::get_colorspace() { return this->impl->get_colorspace(); }
uint8_t openhtj2k_decoder::get_mct() { return this->impl->get_mct(); }
bool openhtj2k_decoder::is_truncated() { return this->impl->is_truncated(); }

// ── Tiles side by side ──────────────────────────────────────────────────────────
// A tile's decode spreads its code-blocks and components over the thread pool, which pays
// when the tile is large.  The pool's dispatches and waits cost about the same for every
// tile, though, and a codestream of many small tiles spends more on them than on the
// tiles' samples: a 4K RGB image in 64 x 64 tiles decoded 1.5 times slower with 4 threads
// than with 1.  Several tiles decode side by side instead, each on one thread.
//
// The tiles are still set up (packet headers read, the memory budget charged, warnings
// given) and destroyed on the calling thread, in tile order; only their decoding runs side
// by side.  A JPIP precinct filter or packet observer keeps them one at a time, so that
// its callbacks see the tiles in order on one thread.
//
// Side by side, at most num_tiles tiles keep the threads busy; one tile with the whole pool
// can keep more of them busy when it is large.  So tiles decode side by side when there are
// at least as many as threads, or when they are small (kSmallTileSamples), and each with the
// whole pool otherwise: a 4K image in 1024 x 1024 tiles, four to a tile row, decodes faster
// that way with 8 threads.
//
// Not in WebAssembly, where the tiles side by side got slower with more threads: 4K RGB in
// 64 x 64 tiles took 470, 650 and 970 ms a decode on 2, 4 and 8 threads (Node.js 24),
// against 600, 780 and 860 ms one tile at a time.  The cause is not established; each thread
// then allocates a whole tile's buffers, and Emscripten's allocator takes one lock.
#if defined(OPENHTJ2K_THREAD) && !defined(__EMSCRIPTEN__)
  #define OPENHTJ2K_TILES_SIDE_BY_SIDE 1
constexpr uint64_t kSmallTileSamples = uint64_t{1} << 16;  // all components, at the output resolution
#endif

uint32_t openhtj2k_decoder_impl::tile_window(uint64_t num_tiles) const {
#ifdef OPENHTJ2K_TILES_SIDE_BY_SIDE
  ThreadPool *pool = ThreadPool::get();
  if (pool == nullptr || pool->num_threads() < 2 || num_tiles < 2 || precinct_filter_ || packet_observer_)
    return 1;
  if (num_tiles < pool->num_threads()) {
    // The samples of a whole tile, in every component, at the resolution decoded.
    element_siz siz, Osiz, Tsiz, Rsiz;
    main_header.SIZ->get_image_size(siz);
    main_header.SIZ->get_image_origin(Osiz);
    main_header.SIZ->get_tile_size(Tsiz);
    const uint64_t tw = std::min<uint64_t>(Tsiz.x, siz.x - Osiz.x);
    const uint64_t th = std::min<uint64_t>(Tsiz.y, siz.y - Osiz.y);
    uint64_t samples  = 0;
    for (uint16_t c = 0; c < main_header.SIZ->get_num_components(); ++c) {
      main_header.SIZ->get_subsampling_factor(Rsiz, c);
      const uint64_t w = ((tw + Rsiz.x - 1) / Rsiz.x + (uint64_t{1} << reduce_NL) - 1) >> reduce_NL;
      const uint64_t h = ((th + Rsiz.y - 1) / Rsiz.y + (uint64_t{1} << reduce_NL) - 1) >> reduce_NL;
      samples += w * h;
      if (samples > kSmallTileSamples) return 1;
    }
  }
  return static_cast<uint32_t>(std::min<uint64_t>(num_tiles, 2 * pool->num_threads()));
#else
  (void)num_tiles;
  return 1;
#endif
}

template <typename Prepare, typename Decode>
void openhtj2k_decoder_impl::decode_tiles(std::vector<j2k_tile> &tileSet,
                                          const std::vector<uint32_t> &order, uint32_t window,
                                          Prepare &prepare, Decode &decode) {
  // Sets up tile t: hands it the JPIP filter and observer, reads its packets and notes
  // missing data.
  auto set_up = [&](uint32_t t) {
    j2k_tile &tile = tileSet[t];
    try {
      tile.line_based_decode = true;
      install_precinct_filter(tile, static_cast<uint16_t>(t));
      install_packet_observer(tile, static_cast<uint16_t>(t));
      tile.report_no_tile_part(!no_tile_part_reported_);
      tile.create_tile_buf(main_header);
    } catch (std::exception &) {
      tile.destroy();
      throw;
    }
    note_tile_data(tile);
  };
#ifdef OPENHTJ2K_TILES_SIDE_BY_SIDE
  ThreadPool *pool = (window > 1) ? ThreadPool::get() : nullptr;
  if (pool == nullptr) {
#else
  (void)window;
#endif
    for (uint32_t t : order) {
      prepare(0, t);
      set_up(t);
      decode(0, t);
      tileSet[t].destroy();  // releases the tile's state right away
    }
#ifdef OPENHTJ2K_TILES_SIDE_BY_SIDE
    return;
  }

  // The window: the tiles set up and not yet destroyed, oldest first, in slots
  // head, head + 1, ... (mod window).
  struct Slot {
    uint32_t tile    = 0;
    uint64_t charged = 0;  // the tile's state charged against the memory budget
    uint64_t cost    = 0;  // that and the line buffers decoding it allocates
    std::exception_ptr error;
    std::atomic<int> busy{0};  // 1 while its decode() is queued or running
  };
  std::unique_ptr<Slot[]> slots(new Slot[window]);
  uint32_t head = 0, active = 0;
  uint64_t held_charged = 0, held_cost = 0, max_cost = 0;
  // A tile joins the window while what the window holds stays below an eighth of the
  // budget (by the largest tile so far, as a tile's size is known only once it is set up).
  // A decode one tile at a time holds one tile, which may take up to the whole budget.
  const uint64_t cap = decoder_memory_budget(main_header) / 8;

  // Destroys the oldest tile of the window once it is decoded (running pool tasks while
  // it waits) and returns its error.
  auto retire = [&]() -> std::exception_ptr {
    Slot &s = slots[head];
    while (s.busy.load(std::memory_order_acquire) != 0) {
      if (!pool->try_run_one()) std::this_thread::yield();
    }
    tileSet[s.tile].destroy();
    held_charged -= s.charged;
    held_cost -= s.cost;
    head = (head + 1) % window;
    --active;
    std::exception_ptr e = s.error;
    s.error              = nullptr;
    return e;
  };
  // Destroys every tile of the window, in order; returns the first error among them.
  auto drain = [&]() -> std::exception_ptr {
    std::exception_ptr first;
    while (active > 0) {
      std::exception_ptr e = retire();
      if (e && !first) first = e;
    }
    return first;
  };

  for (uint32_t t : order) {
    while (active > 0 && (active == window || held_cost + max_cost > cap)) {
      std::exception_ptr e = retire();
      if (e) {
        drain();
        std::rethrow_exception(e);
      }
    }
    const uint32_t k = (head + active) % window;
    Slot &s          = slots[k];
    s.tile           = t;
    try {
      prepare(k, t);
      // One tile at a time, the tiles before this one would be destroyed by now and their
      // charges given back: leave out those of the window while this one is set up, so
      // that the budget decides on it as it does then.
      main_header.structure_bytes -= held_charged;
      try {
        set_up(t);
      } catch (...) {
        main_header.structure_bytes += held_charged;
        throw;
      }
      main_header.structure_bytes += held_charged;
    } catch (...) {
      // A failing tile before this one fails the decode first, as one tile at a time.
      const std::exception_ptr e      = std::current_exception();
      const std::exception_ptr before = drain();
      std::rethrow_exception(before ? before : e);
    }
    s.charged = tileSet[t].charged_bytes();
    s.cost    = s.charged + tileSet[t].line_decode_bytes();
    max_cost  = std::max(max_cost, s.cost);
    held_charged += s.charged;
    held_cost += s.cost;
    ++active;
    s.busy.store(1, std::memory_order_relaxed);
    Slot *sp   = &s;
    Decode *dp = &decode;
    pool->push([sp, dp, k]() {
      ThreadPool::SingleThreadScope one_thread(true);  // the tile's decode stays on this thread
      try {
        (*dp)(k, sp->tile);
      } catch (...) {
        sp->error = std::current_exception();
      }
      sp->busy.store(0, std::memory_order_release);
    });
  }
  const std::exception_ptr e = drain();
  if (e) std::rethrow_exception(e);
#endif
}

// ─────────────────────────────────────────────────────────────────────────────
void openhtj2k_decoder_impl::invoke_line_based(std::vector<int32_t *> &buf,
                                               std::vector<uint32_t> &width,
                                               std::vector<uint32_t> &height,
                                               std::vector<uint8_t> &depth,
                                               std::vector<bool> &is_signed) {
  if (!is_parsed) {
    open_htj2k::detail::fail(
        "openhtj2k_decoder_impl::parse() shall be called before calling "
        "openhtj2k_decoder_impl::invoke_line_based().");
  }
  require_int32_samples();
  require_samples();
  if (reduce_NL > this->get_max_safe_reduce_NL()) {
    throw std::runtime_error(
        "Attempting to access a non-existent resolution level: -reduce exceeds the\n"
        "maximum safe value for this codestream.  For DFS streams this is the count\n"
        "of consecutive bidirectional DWT levels from the finest; for other streams\n"
        "it is the minimum DWT level count across all tile-components.");
  }

  element_siz numTiles;
  main_header.get_number_of_tiles(numTiles.x, numTiles.y);
  // Validate tile count BEFORE allocating output buffers — otherwise the raw `new int32_t[]`
  // pointers pushed into `buf` would leak on throw (caller owns `buf` but only after return).
  if (numTiles.x * numTiles.y > 65535) {
    open_htj2k::detail::fail("The number of tiles exceeds its allowable maximum (65535).");
  }

  // Allocate output buffers.
  uint16_t num_components = main_header.SIZ->get_num_components();
  element_siz siz, Osiz, Tsiz, TOsiz, Rsiz;
  main_header.SIZ->get_image_size(siz);
  main_header.SIZ->get_image_origin(Osiz);
  main_header.SIZ->get_tile_size(Tsiz);
  main_header.SIZ->get_tile_origin(TOsiz);
  // Check every buffer size before allocating any (see above): width * height can
  // exceed 32 bits, and on a 32-bit platform the byte count can exceed size_t.
  for (uint16_t c = 0; c < num_components; c++) {
    main_header.SIZ->get_subsampling_factor(Rsiz, c);
    const uint64_t w = reduced_extent(ceil_int(Osiz.x, Rsiz.x), ceil_int(siz.x, Rsiz.x), reduce_NL);
    const uint64_t h = reduced_extent(ceil_int(Osiz.y, Rsiz.y), ceil_int(siz.y, Rsiz.y), reduce_NL);
    if (w * h > SIZE_MAX / sizeof(int32_t)) {
      open_htj2k::detail::fail("component %u has %llu x %llu samples: too many for this platform.",
                               static_cast<unsigned>(c), static_cast<unsigned long long>(w),
                               static_cast<unsigned long long>(h));
    }
  }
  for (uint16_t c = 0; c < num_components; c++) {
    main_header.SIZ->get_subsampling_factor(Rsiz, c);
    const uint32_t x0 = ceil_int(Osiz.x, Rsiz.x);
    const uint32_t x1 = ceil_int(siz.x, Rsiz.x);
    const uint32_t y0 = ceil_int(Osiz.y, Rsiz.y);
    const uint32_t y1 = ceil_int(siz.y, Rsiz.y);
    width.push_back(reduced_extent(x0, x1, reduce_NL));
    height.push_back(reduced_extent(y0, y1, reduce_NL));
    buf.emplace_back(new int32_t[static_cast<size_t>(width[c]) * height[c]]);
    depth.push_back(main_header.SIZ->get_bitdepth(c));
    is_signed.push_back(main_header.SIZ->is_signed(c));
  }

  std::vector<j2k_tile> tileSet;
  tileSet.resize(static_cast<size_t>(numTiles.x) * numTiles.y);
  for (uint16_t i = 0; i < static_cast<uint16_t>(numTiles.x * numTiles.y); ++i) {
    tileSet[i].dec_init(i, main_header, reduce_NL);
  }

  read_tile_parts([&](SOT_marker &sot) {
    const uint16_t tile_index = sot.get_tile_index();
    if (tile_index >= tileSet.size()) {
      open_htj2k::detail::fail("SOT tile index %u is out of range (numTiles=%zu)", tile_index,
                               tileSet.size());
    }
    tileSet[tile_index].add_tile_part(sot, in, main_header);
  });
  j2k_tile::check_progression_steps(main_header, tileSet);

  // Each tile writes its own part of buf.
  std::vector<uint32_t> order(tileSet.size());
  for (uint32_t i = 0; i < order.size(); i++) order[i] = i;
  auto prepare = [](uint32_t, uint32_t) {};
  auto decode  = [&](uint32_t, uint32_t t) {
    // decode_line_based() replaces decode() + ycbcr_to_rgb() + finalize().
    tileSet[t].decode_line_based(main_header, reduce_NL, buf);
  };
  decode_tiles(tileSet, order, tile_window(order.size()), prepare, decode);
}

void openhtj2k_decoder::invoke_line_based(std::vector<int32_t *> &buf, std::vector<uint32_t> &width,
                                          std::vector<uint32_t> &height, std::vector<uint8_t> &depth,
                                          std::vector<bool> &is_signed) {
  OPENHTJ2K_SINGLE_THREAD_SCOPE(this->impl->single_thread());
  this->impl->reset_truncated();
  this->impl->invoke_line_based(buf, width, height, depth, is_signed);
}

void openhtj2k_decoder_impl::invoke_line_based_stream(
    std::function<void(uint32_t, int32_t *const *, uint16_t)> cb, std::vector<uint32_t> &width,
    std::vector<uint32_t> &height, std::vector<uint8_t> &depth, std::vector<bool> &is_signed) {
  if (!is_parsed) {
    open_htj2k::detail::fail(
        "openhtj2k_decoder_impl::parse() shall be called before calling "
        "openhtj2k_decoder_impl::invoke_line_based_stream().");
  }
  require_int32_samples();
  require_samples();
  if (reduce_NL > this->get_max_safe_reduce_NL()) {
    throw std::runtime_error(
        "Attempting to access a non-existent resolution level: -reduce exceeds the\n"
        "maximum safe value for this codestream.  For DFS streams this is the count\n"
        "of consecutive bidirectional DWT levels from the finest; for other streams\n"
        "it is the minimum DWT level count across all tile-components.");
  }

  element_siz numTiles;
  main_header.get_number_of_tiles(numTiles.x, numTiles.y);
  // Validate tile count BEFORE populating output metadata.
  if (numTiles.x * numTiles.y > 65535) {
    open_htj2k::detail::fail("The number of tiles exceeds its allowable maximum (65535).");
  }

  uint16_t num_components = main_header.SIZ->get_num_components();
  element_siz siz, Osiz, Tsiz, TOsiz, Rsiz;
  main_header.SIZ->get_image_size(siz);
  main_header.SIZ->get_image_origin(Osiz);
  main_header.SIZ->get_tile_size(Tsiz);
  main_header.SIZ->get_tile_origin(TOsiz);
  for (uint16_t c = 0; c < num_components; c++) {
    main_header.SIZ->get_subsampling_factor(Rsiz, c);
    const uint32_t x0 = ceil_int(Osiz.x, Rsiz.x);
    const uint32_t x1 = ceil_int(siz.x, Rsiz.x);
    const uint32_t y0 = ceil_int(Osiz.y, Rsiz.y);
    const uint32_t y1 = ceil_int(siz.y, Rsiz.y);
    width.push_back(reduced_extent(x0, x1, reduce_NL));
    height.push_back(reduced_extent(y0, y1, reduce_NL));
    depth.push_back(main_header.SIZ->get_bitdepth(c));
    is_signed.push_back(main_header.SIZ->is_signed(c));
  }

  std::vector<j2k_tile> tileSet;
  tileSet.resize(static_cast<size_t>(numTiles.x) * numTiles.y);
  for (uint16_t i = 0; i < static_cast<uint16_t>(numTiles.x * numTiles.y); ++i) {
    tileSet[i].dec_init(i, main_header, reduce_NL);
  }

  read_tile_parts([&](SOT_marker &sot) {
    const uint16_t tile_index = sot.get_tile_index();
    if (tile_index >= tileSet.size()) {
      open_htj2k::detail::fail("SOT tile index %u is out of range (numTiles=%zu)", tile_index,
                               tileSet.size());
    }
    tileSet[tile_index].add_tile_part(sot, in, main_header);
  });
  j2k_tile::check_progression_steps(main_header, tileSet);

  // Compute tile-component geometry (pixel offset + size at active resolution).
  auto get_tile_geom = [&](uint32_t tx, uint32_t ty, uint16_t c, uint32_t &x_off, uint32_t &y_off,
                           uint32_t &t_w, uint32_t &t_h) {
    element_siz Rsiz_c;
    main_header.SIZ->get_subsampling_factor(Rsiz_c, c);
    const uint32_t x0_c  = ceil_int(Osiz.x, Rsiz_c.x);
    const uint32_t y0_c  = ceil_int(Osiz.y, Rsiz_c.y);
    const uint32_t gtx0  = std::max(TOsiz.x + tx * Tsiz.x, Osiz.x);
    const uint32_t gtx1  = std::min(TOsiz.x + (tx + 1) * Tsiz.x, siz.x);
    const uint32_t gty0  = std::max(TOsiz.y + ty * Tsiz.y, Osiz.y);
    const uint32_t gty1  = std::min(TOsiz.y + (ty + 1) * Tsiz.y, siz.y);
    const uint32_t tcx0  = ceil_int(gtx0, Rsiz_c.x);
    const uint32_t tcx1  = ceil_int(gtx1, Rsiz_c.x);
    const uint32_t tcy0  = ceil_int(gty0, Rsiz_c.y);
    const uint32_t tcy1  = ceil_int(gty1, Rsiz_c.y);
    x_off                = static_cast<uint32_t>(stream_row_map::ceil_shift(tcx0, reduce_NL)
                                                 - stream_row_map::ceil_shift(x0_c, reduce_NL));
    y_off                = static_cast<uint32_t>(stream_row_map::ceil_shift(tcy0, reduce_NL)
                                                 - stream_row_map::ceil_shift(y0_c, reduce_NL));
    t_w                  = static_cast<uint32_t>(stream_row_map::ceil_shift(tcx1, reduce_NL)
                                                 - stream_row_map::ceil_shift(tcx0, reduce_NL));
    t_h                  = static_cast<uint32_t>(stream_row_map::ceil_shift(tcy1, reduce_NL)
                                                 - stream_row_map::ceil_shift(tcy0, reduce_NL));
  };
  // First and one-past-last reduced reference-grid rows of tile row ty.
  auto tile_row_span = [&](uint32_t ty, uint64_t &g0, uint64_t &g1) {
    const uint64_t t0 = static_cast<uint64_t>(TOsiz.y) + static_cast<uint64_t>(ty) * Tsiz.y;
    g0                = stream_row_map::ceil_shift(std::max<uint64_t>(t0, Osiz.y), reduce_NL);
    g1                = stream_row_map::ceil_shift(std::min<uint64_t>(t0 + Tsiz.y, siz.y), reduce_NL);
  };

  // Output rows (stream_row_map.hpp, documented with invoke_line_based_stream in
  // decoder.hpp).  Each tile delivers the output rows that start in it.
  const stream_row_map &map = stream_map_;
  // A tile row that ends above the row window (set_row_range) is not decoded: a component
  // row covers at most YRsiz output rows, so no output row from max(YRsiz) rows past the
  // tile row's end on takes a component row of it.
  uint32_t max_yr = 1;
  for (const uint32_t v : map.yr) max_yr = std::max(max_yr, v);
  auto above_window = [&](uint64_t g1) {
    return row_lo_ > 0 && static_cast<uint64_t>(map.first_out_at(g1)) + max_yr <= row_lo_;
  };

  if (numTiles.x == 1) {
    // Fast path: single tile column — deliver rows directly to user callback, no accumulator.
    // The row buffers persist from one tile to the next, so a component row that
    // started in an earlier tile (a tile height that is not a multiple of the
    // component's vertical factor) is still there.
    std::vector<std::vector<int32_t>> rows(num_components);
    for (uint16_t c = 0; c < num_components; ++c) rows[c].assign(std::max<size_t>(width[c], 1), 0);
    for (uint32_t ty = 0; ty < numTiles.y; ++ty) {
      uint64_t g0, g1;
      tile_row_span(ty, g0, g1);
      if (map.first_out_at(g0) >= row_limit_) break;  // past the window
      if (above_window(g1)) continue;
      // The tile's rows go to the callback as image rows, so the tile must span the
      // image width in every component (the SIZ checks guarantee it for one tile column).
      for (uint16_t c = 0; c < num_components; ++c) {
        uint32_t cx, cy, cw, ch;
        get_tile_geom(0, ty, c, cx, cy, cw, ch);
        if (cx != 0 || cw != width[c]) {
          open_htj2k::detail::fail("tile %u spans %u of the %u columns of component %u — malformed input.",
                                   static_cast<unsigned>(ty), cw, width[c], static_cast<unsigned>(c));
        }
      }
      const uint32_t tile_idx = ty;
      try {
        tileSet[tile_idx].line_based_decode = true;
        install_precinct_filter(tileSet[tile_idx], static_cast<uint16_t>(tile_idx));
        install_packet_observer(tileSet[tile_idx], static_cast<uint16_t>(tile_idx));
        tileSet[tile_idx].report_no_tile_part(!no_tile_part_reported_);
        tileSet[tile_idx].create_tile_buf(main_header);
      } catch (std::exception &) {
        tileSet[tile_idx].destroy();
        throw;
      }
      note_tile_data(tileSet[tile_idx]);
      tileSet[tile_idx].decode_line_based_stream(main_header, reduce_NL, cb, row_limit_, row_lo_, col_lo_,
                                                 col_hi_, skip_mct_, &rows);
      tileSet[tile_idx].destroy();
    }
    return;
  }

  // General path: multiple tile columns — scatter into per-tile-row accumulators.
  // accum[c] holds the rows of component c in the current tile row (absolute rows
  // [tr_first[c], tr_first[c] + tr_rows[c])); carry[c] the last row of component c
  // before it (zeros until there is one), for output rows whose component row began
  // in an earlier tile row.  set_row_range reaches the per-tile decode, which skips
  // the rows above the window, and the delivery below.
  // Hoist all per-iteration scratch vectors out of the loops so the heap allocations
  // happen once instead of (numTiles.y * (1 + numTiles.x + 1)) times.
  std::vector<uint32_t> tr_first(num_components);
  std::vector<uint32_t> tr_rows(num_components);
  std::vector<int32_t *> row_ptrs(num_components);
  // Allocated without zero-filling.  A decode without a column window zeroes each tile
  // row's rows (a tile without data decodes as zeros); with one, only the window's columns
  // are zeroed and written, so the rest of each full-width row is never touched (nor its
  // pages faulted in) and holds indeterminate values, as set_col_range() documents.
  std::vector<std::unique_ptr<int32_t[]>> accum(num_components);
  std::vector<size_t> accum_cap(num_components, 0);
  std::vector<std::vector<int32_t>> carry(num_components);
  for (uint16_t c = 0; c < num_components; ++c) carry[c].assign(std::max<size_t>(width[c], 1), 0);
  // The tiles of a tile row decode side by side (decode_tiles()), each into its own columns
  // of accum.  Per slot of decode_tiles()'s window: the column of each component the tile
  // starts at, its width there, and the last row of it the tile delivered.
  struct tile_columns {
    std::vector<uint32_t> x_off, w, last_k;
  };
  const uint32_t window = tile_window(numTiles.x);
  std::vector<tile_columns> columns(window);
  for (tile_columns &tc : columns) {
    tc.x_off.resize(num_components);
    tc.w.resize(num_components);
    tc.last_k.resize(num_components);
  }
  std::vector<uint32_t> order;
  order.reserve(numTiles.x);

  // Column window (set_col_range), in reduced reference-grid columns of the image (0 = its
  // first column).  A tile column that does not meet it is not decoded; its columns of the
  // output rows hold zeros.  The others get the window in their own columns.  A component
  // with XRsiz > 1 maps the window to [col_lo / XRsiz, ceil(col_hi / XRsiz)), which can
  // reach up to XRsiz - 1 reference columns further, so the test widens it by that much.
  const bool col_window = col_lo_ != 0 || col_hi_ != UINT32_MAX;
  uint32_t max_xr       = 1;
  std::vector<uint32_t> xrs(num_components);
  for (uint16_t c = 0; c < num_components; ++c) {
    element_siz r;
    main_header.SIZ->get_subsampling_factor(r, c);
    xrs[c] = r.x;
    max_xr = std::max(max_xr, r.x);
  }
  const uint64_t img_x0 = stream_row_map::ceil_shift(Osiz.x, reduce_NL);
  // Reduced reference-grid columns [x0, x1) of tile column tx, relative to the image.
  auto tile_col_span = [&](uint32_t tx, uint64_t &x0, uint64_t &x1) {
    const uint64_t t0 = static_cast<uint64_t>(TOsiz.x) + static_cast<uint64_t>(tx) * Tsiz.x;
    x0 = stream_row_map::ceil_shift(std::max<uint64_t>(t0, Osiz.x), reduce_NL) - img_x0;
    x1 = stream_row_map::ceil_shift(std::min<uint64_t>(t0 + Tsiz.x, siz.x), reduce_NL) - img_x0;
  };
  const uint64_t win_lo = (col_lo_ > max_xr) ? col_lo_ - max_xr : 0;
  const uint64_t win_hi = static_cast<uint64_t>(col_hi_) + max_xr;
  // The window's columns [x0, x1) in component c.
  auto window_cols = [&](uint16_t c, size_t &x0, size_t &x1) {
    x0 = static_cast<size_t>(std::min<uint64_t>(win_lo / xrs[c], width[c]));
    x1 = static_cast<size_t>(std::min<uint64_t>((win_hi + xrs[c] - 1) / xrs[c], width[c]));
    if (x1 < x0) x1 = x0;
  };

  for (uint32_t ty = 0; ty < numTiles.y; ++ty) {
    uint64_t g0, g1;
    tile_row_span(ty, g0, g1);
    const uint32_t yb = map.first_out_at(g0);
    const uint32_t ye = map.first_out_at(g1);
    if (yb >= row_limit_) break;  // past the window
    if (above_window(g1)) continue;

    // Full-width accumulator rows for this tile row (the buffers grow and are reused).
    // A subsampled component can have no rows in a tile row; keep one zero row so the
    // row pointers stay valid.
    for (uint16_t c = 0; c < num_components; ++c) {
      const uint64_t yr = map.yr[c];
      tr_first[c]       = static_cast<uint32_t>((g0 + yr - 1) / yr);
      tr_rows[c]        = static_cast<uint32_t>((g1 + yr - 1) / yr) - tr_first[c];
      const size_t nrows = std::max(tr_rows[c], 1U);
      const size_t need  = nrows * width[c];
      if (need > accum_cap[c]) {
        accum[c].reset(new int32_t[std::max<size_t>(need, 1)]);
        accum_cap[c] = need;
      }
      if (!col_window) {
        std::fill(accum[c].get(), accum[c].get() + need, 0);
      } else {
        size_t x0, x1;
        window_cols(c, x0, x1);
        for (size_t r = 0; r < nrows; ++r) {
          std::fill(accum[c].get() + r * width[c] + x0, accum[c].get() + r * width[c] + x1, 0);
        }
      }
    }

    order.clear();
    for (uint32_t tx = 0; tx < numTiles.x; ++tx) {
      if (col_window) {
        uint64_t x0, x1;
        tile_col_span(tx, x0, x1);
        if (x1 <= win_lo || x0 >= win_hi) continue;  // outside the column window
      }
      order.push_back(ty * numTiles.x + tx);
    }
    // The columns of each component the tile covers.
    auto prepare = [&](uint32_t slot, uint32_t tile_idx) {
      tile_columns &tc = columns[slot];
      uint32_t x_off, y_off, t_w, t_h;
      for (uint16_t c = 0; c < num_components; ++c) {
        get_tile_geom(tile_idx - ty * numTiles.x, ty, c, x_off, y_off, t_w, t_h);
        // The scatter below copies t_w samples to column x_off of an image row.
        if (static_cast<uint64_t>(x_off) + t_w > width[c]) {
          open_htj2k::detail::fail(
              "tile %u spans columns %u to %llu of component %u, past the image width %u — malformed "
              "input.",
              static_cast<unsigned>(tile_idx), x_off, static_cast<unsigned long long>(x_off) + t_w,
              static_cast<unsigned>(c), width[c]);
        }
        tc.x_off[c]  = x_off;
        tc.w[c]      = t_w;
        tc.last_k[c] = UINT32_MAX;
      }
    };
    auto decode = [&](uint32_t slot, uint32_t tile_idx) {
      tile_columns &tc = columns[slot];
      // Copies each component row of this tile row into its accumulator row, once.
      auto scatter = [&](uint32_t y, int32_t *const *rows, uint16_t nc) {
        for (uint16_t c = 0; c < nc; ++c) {
          const uint32_t k = map.abs_row(c, y);
          if (tc.w[c] == 0 || k == tc.last_k[c] || k < tr_first[c] || k - tr_first[c] >= tr_rows[c])
            continue;
          tc.last_k[c] = k;
          int32_t *dst = accum[c].get() + static_cast<size_t>(k - tr_first[c]) * width[c] + tc.x_off[c];
          std::memcpy(dst, rows[c], tc.w[c] * sizeof(int32_t));
        }
      };
      // The window in this tile's own columns (the tile decode takes it relative to the
      // tile), widened like the test above.
      uint32_t t_lo = 0, t_hi = UINT32_MAX;
      if (col_window) {
        uint64_t x0, x1;
        tile_col_span(tile_idx - ty * numTiles.x, x0, x1);
        t_lo = static_cast<uint32_t>(std::max(win_lo, x0) - x0);
        t_hi = static_cast<uint32_t>(std::min(win_hi, x1) - x0);
      }
      tileSet[tile_idx].decode_line_based_stream(main_header, reduce_NL, scatter, row_limit_, row_lo_, t_lo,
                                                 t_hi, skip_mct_, nullptr,
                                                 /*emit_all_rows=*/true);
    };
    decode_tiles(tileSet, order, window, prepare, decode);

    // Deliver the output rows of this tile row in the window to the user callback.
    const uint32_t e0 = std::max(yb, row_lo_);
    const uint32_t e1 = std::min(ye, row_limit_);
    for (uint32_t y = e0; y < e1; ++y) {
      for (uint16_t c = 0; c < num_components; ++c) {
        const uint32_t k = map.abs_row(c, y);
        row_ptrs[c] = (k >= tr_first[c]) ? accum[c].get() + static_cast<size_t>(k - tr_first[c]) * width[c]
                                         : carry[c].data();
      }
      cb(y, row_ptrs.data(), num_components);
    }
    for (uint16_t c = 0; c < num_components; ++c) {
      if (tr_rows[c] > 0 && width[c] > 0) {
        size_t x0 = 0, x1 = width[c];
        if (col_window) window_cols(c, x0, x1);
        const int32_t *last = accum[c].get() + static_cast<size_t>(tr_rows[c] - 1) * width[c];
        std::memcpy(carry[c].data() + x0, last + x0, (x1 - x0) * sizeof(int32_t));
      }
    }
  }
}

void openhtj2k_decoder::invoke_line_based_stream(
    std::function<void(uint32_t y, int32_t *const *, uint16_t nc)> cb, std::vector<uint32_t> &width,
    std::vector<uint32_t> &height, std::vector<uint8_t> &depth, std::vector<bool> &is_signed) {
  OPENHTJ2K_SINGLE_THREAD_SCOPE(this->impl->single_thread());
  this->impl->reset_truncated();
  this->impl->invoke_line_based_stream(std::move(cb), width, height, depth, is_signed);
}

void openhtj2k_decoder::invoke_line_based_stream_reuse(
    std::function<void(uint32_t y, int32_t *const *, uint16_t nc)> cb, std::vector<uint32_t> &width,
    std::vector<uint32_t> &height, std::vector<uint8_t> &depth, std::vector<bool> &is_signed) {
  OPENHTJ2K_SINGLE_THREAD_SCOPE(this->impl->single_thread());
  this->impl->reset_truncated();
  this->impl->invoke_line_based_stream_reuse(std::move(cb), width, height, depth, is_signed);
}

void openhtj2k_decoder::invoke_line_based_direct(
    PlanarOutputDesc *descs, uint16_t nc, std::vector<uint32_t> &width,
    std::vector<uint32_t> &height, std::vector<uint8_t> &depth, std::vector<bool> &is_signed) {
  OPENHTJ2K_SINGLE_THREAD_SCOPE(this->impl->single_thread());
  this->impl->reset_truncated();
  this->impl->invoke_line_based_direct(descs, nc, width, height, depth, is_signed);
}

void openhtj2k_decoder::enable_single_tile_reuse(bool on) {
  this->impl->enable_single_tile_reuse(on);
}

void openhtj2k_decoder_impl::enable_single_tile_reuse(bool on) {
  single_tile_reuse_enabled_ = on;
  if (!on) {
    // Drop the cache so the next call starts from a clean slate.
    drop_reuse_cache();
  }
}

void openhtj2k_decoder::set_row_limit(uint32_t limit) {
  this->impl->set_row_limit(limit);
}

void openhtj2k_decoder::set_row_range(uint32_t row_lo, uint32_t row_hi) {
  this->impl->set_row_range(row_lo, row_hi);
}

void openhtj2k_decoder::set_col_range(uint32_t col_lo, uint32_t col_hi) {
  this->impl->set_col_range(col_lo, col_hi);
}

void openhtj2k_decoder::set_skip_mct(bool skip) {
  this->impl->set_skip_mct(skip);
}

void openhtj2k_decoder::set_precinct_filter(
    std::function<bool(uint16_t, uint16_t, uint8_t, uint32_t)> f) {
  this->impl->set_precinct_filter(std::move(f));
}

void openhtj2k_decoder_impl::set_precinct_filter(
    std::function<bool(uint16_t, uint16_t, uint8_t, uint32_t)> f) {
  precinct_filter_ = std::move(f);
}

void openhtj2k_decoder_impl::install_precinct_filter(j2k_tile &tile, uint16_t tile_idx) {
  if (precinct_filter_) {
    auto pf = precinct_filter_;  // capture by value — filter may be replaced between invokes
    tile.set_precinct_filter([pf, tile_idx](uint16_t c, uint8_t r, uint32_t p_rc) {
      return pf(tile_idx, c, r, p_rc);
    });
  } else {
    tile.set_precinct_filter({});
  }
}

void openhtj2k_decoder::set_packet_observer(
    std::function<void(uint16_t, uint16_t, uint8_t, uint32_t, uint16_t, uint64_t, uint64_t)> f) {
  this->impl->set_packet_observer(std::move(f));
}

void openhtj2k_decoder_impl::set_packet_observer(
    std::function<void(uint16_t, uint16_t, uint8_t, uint32_t, uint16_t, uint64_t, uint64_t)> f) {
  packet_observer_ = std::move(f);
}

void openhtj2k_decoder_impl::install_packet_observer(j2k_tile &tile, uint16_t tile_idx) {
  if (packet_observer_) {
    auto obs = packet_observer_;
    tile.set_packet_observer([obs, tile_idx](uint16_t c, uint8_t r, uint32_t p_rc,
                                             uint16_t layer, uint64_t offset,
                                             uint64_t length) {
      obs(tile_idx, c, r, p_rc, layer, offset, length);
    });
  } else {
    tile.set_packet_observer({});
  }
}

// What a cached single-tile structure depends on: the main header's structure-shaping
// marker segments (j2k_main_header::structure_fingerprint), the resolution reduction, for
// which the line decoders are sized, and the tile-part headers' structure-shaping marker
// segments (j2k_tile::header_fingerprint()), which are known only once the tile-parts are
// read.  A frame that differs in any of them is decoded with a structure built for it.
openhtj2k_decoder_impl::reuse_fingerprints openhtj2k_decoder_impl::read_reuse_tile(
    const char *entry_point) {
  reuse_fingerprints fp;
  fp.main_header = fnv1a_bytes(main_header.structure_fingerprint, &reduce_NL, sizeof(reduce_NL));
  const bool main_header_hit = !cached_tileSet_.empty() && cached_tileSet_[0].is_structure_built()
                               && cached_main_fingerprint_ == fp.main_header;
  const uint64_t cached_tile_parts = cached_tile_fingerprint_;
  // Until this frame is decoded the cache holds no decoded frame: a frame that fails
  // part-way must not leave a structure built for it under the last frame's fingerprints.
  cached_main_fingerprint_ = 0;
  cached_tile_fingerprint_ = 0;

  auto start_afresh = [this]() {
    if (!cached_tileSet_.empty()) cached_tileSet_[0].destroy();  // gives its budget back
    cached_tileSet_.clear();
    cached_tileSet_.resize(1);
    cached_tileSet_[0].dec_init(0, main_header, reduce_NL);
  };
  const uint32_t first_tile_part = in.get_pos();
  const uint32_t tile_parts_read = main_header.num_tile_parts_read;
  auto read_tile_parts_of_tile_0 = [&]() {
    read_tile_parts([&](SOT_marker &sot) {
      if (sot.get_tile_index() != 0) {
        throw std::runtime_error(std::string("openhtj2k_decoder_impl::") + entry_point
                                 + " expected a single-tile codestream (tile_index != 0 found)");
      }
      cached_tileSet_[0].add_tile_part(sot, in, main_header);
    });
  };

  try {
    if (main_header_hit) {
      cached_tileSet_[0].prepare_for_next_frame();
      // dec_init is a scalar-only update that's safe to call repeatedly; calling it
      // ensures tile.index / num_components / CCap15 / reduce_NL track the new frame.
      cached_tileSet_[0].dec_init(0, main_header, reduce_NL);
    } else {
      start_afresh();
    }
    read_tile_parts_of_tile_0();
    fp.tile_parts = cached_tileSet_[0].header_fingerprint();
    if (main_header_hit && fp.tile_parts != cached_tile_parts) {
      // A tile-part header describes another structure: build it afresh, reading the
      // tile-parts again.
      start_afresh();
      in.set_pos(first_tile_part);
      main_header.num_tile_parts_read = tile_parts_read;
      read_tile_parts_of_tile_0();
    }

    // Flip persistence on tile_components BEFORE the decode call so
    // finalize_line_decode inside it skips teardown.
    cached_tileSet_[0].set_line_decode_persistent_all(true);
    cached_tileSet_[0].line_based_decode = true;
    install_precinct_filter(cached_tileSet_[0], 0);
    install_packet_observer(cached_tileSet_[0], 0);
    cached_tileSet_[0].create_tile_buf(main_header);
    note_tile_data(cached_tileSet_[0]);
  } catch (std::exception &) {
    // The cached tile is likely in a bad state: drop it and rethrow.
    drop_reuse_cache();
    throw;
  }
  return fp;
}

// Single-tile reuse entry point.  Mirrors the single-tile fast path of
// invoke_line_based_stream (numTiles.x == 1 branch) but keeps the j2k_tile
// parked on cached_tileSet_ so the next call skips create_resolutions,
// packet[] allocation, and the per-codeblock aligned_mem_alloc storm in
// subband_row_buf::init.  See reference_rtp_recv_v3_profile_2026_04_11.md
// in the user's memory for the measurements that motivated this.
//
// Multi-tile streams, multi-tile-column streams, and grayscale-only streams
// with numTiles.x != 1 are NOT supported — they fall through to the legacy
// invoke_line_based_stream which allocates per-call.  rtp_recv only emits
// single-tile codestreams for RFC 9828 (see project memory).
void openhtj2k_decoder_impl::invoke_line_based_stream_reuse(
    std::function<void(uint32_t, int32_t *const *, uint16_t)> cb, std::vector<uint32_t> &width,
    std::vector<uint32_t> &height, std::vector<uint8_t> &depth, std::vector<bool> &is_signed) {
  if (!is_parsed) {
    open_htj2k::detail::fail(
        "openhtj2k_decoder_impl::parse() shall be called before calling "
        "openhtj2k_decoder_impl::invoke_line_based_stream_reuse().");
  }
  require_int32_samples();
  require_samples();
  if (!single_tile_reuse_enabled_) {
    invoke_line_based_stream(std::move(cb), width, height, depth, is_signed);
    return;
  }
  if (reduce_NL > this->get_max_safe_reduce_NL()) {
    throw std::runtime_error(
        "Attempting to access a non-existent resolution level: -reduce exceeds the\n"
        "maximum safe value for this codestream.  For DFS streams this is the count\n"
        "of consecutive bidirectional DWT levels from the finest; for other streams\n"
        "it is the minimum DWT level count across all tile-components.");
  }

  element_siz numTiles;
  main_header.get_number_of_tiles(numTiles.x, numTiles.y);
  // Only single-tile codestreams are eligible for the cache path.  Anything
  // else — including the multi-tile-row single-column case used by some
  // JPEG 2000 encoders — falls through to the legacy path.  The cache is
  // dropped to prevent us from mixing shapes across calls.
  if (numTiles.x != 1 || numTiles.y != 1) {
    drop_reuse_cache();
    invoke_line_based_stream(std::move(cb), width, height, depth, is_signed);
    return;
  }

  // Populate the output metadata vectors the same way the legacy path does.
  uint16_t num_components = main_header.SIZ->get_num_components();
  element_siz siz, Osiz, Tsiz, TOsiz, Rsiz;
  main_header.SIZ->get_image_size(siz);
  main_header.SIZ->get_image_origin(Osiz);
  main_header.SIZ->get_tile_size(Tsiz);
  main_header.SIZ->get_tile_origin(TOsiz);
  for (uint16_t c = 0; c < num_components; ++c) {
    main_header.SIZ->get_subsampling_factor(Rsiz, c);
    const uint32_t x0 = ceil_int(Osiz.x, Rsiz.x);
    const uint32_t x1 = ceil_int(siz.x, Rsiz.x);
    const uint32_t y0 = ceil_int(Osiz.y, Rsiz.y);
    const uint32_t y1 = ceil_int(siz.y, Rsiz.y);
    width.push_back(reduced_extent(x0, x1, reduce_NL));
    height.push_back(reduced_extent(y0, y1, reduce_NL));
    depth.push_back(main_header.SIZ->get_bitdepth(c));
    is_signed.push_back(main_header.SIZ->is_signed(c));
  }

  const reuse_fingerprints fp = read_reuse_tile("invoke_line_based_stream_reuse");

  cached_tileSet_[0].decode_line_based_stream(main_header, reduce_NL, cb, row_limit_,
                                               row_lo_, col_lo_, col_hi_, skip_mct_);

  cached_main_fingerprint_ = fp.main_header;
  cached_tile_fingerprint_ = fp.tile_parts;
}

// ── Direct-to-planar decode ───────────────────────────────────────────────
// Reuses the exact same fingerprint / cache / tile-part machinery as
// invoke_line_based_stream_reuse, but calls decode_line_based_stream_planar
// instead of decode_line_based_stream.  Falls back to the callback path
// when the codestream is multi-tile or when reuse is disabled.
void openhtj2k_decoder_impl::invoke_line_based_direct(
    PlanarOutputDesc *descs, uint16_t nc, std::vector<uint32_t> &width,
    std::vector<uint32_t> &height, std::vector<uint8_t> &depth, std::vector<bool> &is_signed) {
  if (!is_parsed) {
    open_htj2k::detail::fail(
        "openhtj2k_decoder_impl::parse() shall be called before calling "
        "openhtj2k_decoder_impl::invoke_line_based_direct().");
  }
  require_int32_samples();
  require_samples();
  if (!single_tile_reuse_enabled_) {
    // No single-tile cache — fall back to the callback path with a
    // synthesized callback that writes to the planar descriptors, each
    // component row once, at the first output row it covers.
    std::vector<uint32_t> next(nc, 0);  // next row of each plane
    // With a column window the stream rows hold indeterminate samples outside it
    // (set_col_range()), so only the window's columns go to the planes: [x_lo, x_hi) of
    // component c, the columns decoder.hpp gives a subsampled component.
    std::vector<uint32_t> x_lo(nc, 0), x_hi(nc, UINT32_MAX);
    if (col_lo_ != 0 || col_hi_ != UINT32_MAX) {
      for (uint16_t c = 0; c < nc && c < main_header.SIZ->get_num_components(); ++c) {
        element_siz r;
        main_header.SIZ->get_subsampling_factor(r, c);
        x_lo[c] = col_lo_ / r.x;
        x_hi[c] = static_cast<uint32_t>(std::min<uint64_t>((static_cast<uint64_t>(col_hi_) + r.x - 1) / r.x,
                                                           UINT32_MAX));
      }
    }
    invoke_line_based_stream(
        [&](uint32_t y, int32_t *const *rows, uint16_t nc_cb) {
          for (uint16_t c = 0; c < nc_cb && c < nc; ++c) {
            const PlanarOutputDesc &d = descs[c];
            const uint32_t cy         = stream_map_.row(c, y);
            if (cy == UINT32_MAX || cy < next[c] || cy >= d.height) continue;
            next[c]          = cy + 1;
            const uint32_t w = std::min({d.width, width[c], x_hi[c]});  // a wider plane gets the
                                                                        // component's samples
            if (d.is_16bit) {
              auto *dst = static_cast<uint16_t *>(d.base) + static_cast<size_t>(cy) * d.stride;
              for (uint32_t x = x_lo[c]; x < w; ++x) {
                int32_t v = rows[c][x];
                if (v < d.minval) v = d.minval;
                if (v > d.maxval) v = d.maxval;
                dst[x] = static_cast<uint16_t>(v);
              }
            } else {
              auto *dst = static_cast<uint8_t *>(d.base) + static_cast<size_t>(cy) * d.stride;
              for (uint32_t x = x_lo[c]; x < w; ++x) {
                int32_t v = rows[c][x];
                if (v < d.minval) v = d.minval;
                if (v > d.maxval) v = d.maxval;
                dst[x] = static_cast<uint8_t>(d.depth_shift > 0 ? (v >> d.depth_shift) : v);
              }
            }
          }
        },
        width, height, depth, is_signed);
    return;
  }
  if (reduce_NL > this->get_max_safe_reduce_NL()) {
    throw std::runtime_error(
        "Attempting to access a non-existent resolution level: -reduce exceeds the\n"
        "maximum safe value for this codestream.  For DFS streams this is the count\n"
        "of consecutive bidirectional DWT levels from the finest; for other streams\n"
        "it is the minimum DWT level count across all tile-components.");
  }

  element_siz numTiles;
  main_header.get_number_of_tiles(numTiles.x, numTiles.y);
  if (numTiles.x != 1 || numTiles.y != 1) {
    drop_reuse_cache();
    // Multi-tile: fall back via recursive call with reuse disabled.
    bool was_enabled = single_tile_reuse_enabled_;
    single_tile_reuse_enabled_ = false;
    invoke_line_based_direct(descs, nc, width, height, depth, is_signed);
    single_tile_reuse_enabled_ = was_enabled;
    return;
  }

  // Populate output metadata.
  uint16_t num_components = main_header.SIZ->get_num_components();
  element_siz siz, Osiz, Tsiz, TOsiz, Rsiz;
  main_header.SIZ->get_image_size(siz);
  main_header.SIZ->get_image_origin(Osiz);
  main_header.SIZ->get_tile_size(Tsiz);
  main_header.SIZ->get_tile_origin(TOsiz);
  for (uint16_t c = 0; c < num_components; ++c) {
    main_header.SIZ->get_subsampling_factor(Rsiz, c);
    const uint32_t x0 = ceil_int(Osiz.x, Rsiz.x);
    const uint32_t x1 = ceil_int(siz.x, Rsiz.x);
    const uint32_t y0 = ceil_int(Osiz.y, Rsiz.y);
    const uint32_t y1 = ceil_int(siz.y, Rsiz.y);
    width.push_back(reduced_extent(x0, x1, reduce_NL));
    height.push_back(reduced_extent(y0, y1, reduce_NL));
    depth.push_back(main_header.SIZ->get_bitdepth(c));
    is_signed.push_back(main_header.SIZ->is_signed(c));
  }

  const reuse_fingerprints fp = read_reuse_tile("invoke_line_based_direct");

  cached_tileSet_[0].decode_line_based_stream_planar(main_header, reduce_NL, descs, nc);

  cached_main_fingerprint_ = fp.main_header;
  cached_tile_fingerprint_ = fp.tile_parts;
}


void openhtj2k_decoder::destroy() { this->impl->destroy(); }

openhtj2k_decoder::~openhtj2k_decoder() = default;
}  // namespace open_htj2k
