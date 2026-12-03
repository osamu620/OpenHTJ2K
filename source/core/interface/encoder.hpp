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
#include <cmath>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef OPENHTJ2K_NODISCARD
  #if ((defined(_MSVC_LANG) && _MSVC_LANG >= 201703L) || __cplusplus >= 201703L)
    #define OPENHTJ2K_NODISCARD [[nodiscard]]
    #define OPENHTJ2K_MAYBE_UNUSED [[maybe_unused]]
  #else
    #define OPENHTJ2K_NODISCARD
    #define OPENHTJ2K_MAYBE_UNUSED
  #endif
#endif

// Windows DLL linkage: export while building the library (CMake defines
// open_htj2k_EXPORTS for its sources), import in code that uses it, and
// nothing when linking the static library (OHTJ2K_STATIC).
#if defined(_MSC_VER) && !defined(OHTJ2K_STATIC)
  #if defined(open_htj2k_EXPORTS)
    #define OPENHTJ2K_EXPORT __declspec(dllexport)
  #else
    #define OPENHTJ2K_EXPORT __declspec(dllimport)
  #endif
#else
  #define OPENHTJ2K_EXPORT
#endif

#include "openhtj2k_message.hpp"
namespace open_htj2k {
class image {
 private:
  uint32_t width;
  uint32_t height;
  uint16_t num_components;
  std::vector<uint32_t> component_width;
  std::vector<uint32_t> component_height;
  std::unique_ptr<std::unique_ptr<int32_t[]>[]> buf;
  std::vector<uint8_t> bits_per_pixel;
  std::vector<bool> is_signed;

 public:
  OPENHTJ2K_EXPORT explicit image(const std::vector<std::string> &filenames);
  OPENHTJ2K_EXPORT int read_pnmpgx(const std::string &filename, uint16_t nc);
  // Fails (returns EXIT_FAILURE) when the library was built without libtiff.
  OPENHTJ2K_EXPORT int read_tiff(const std::string &filename);

  OPENHTJ2K_NODISCARD uint32_t get_width() const { return this->width; }
  OPENHTJ2K_NODISCARD uint32_t get_height() const { return this->height; }
  OPENHTJ2K_NODISCARD uint32_t get_component_width(uint16_t c) const {
    if (c >= num_components) {
      throw std::out_of_range("open_htj2k::image: component index out of range");
    }
    return this->component_width[c];
  }
  OPENHTJ2K_NODISCARD uint32_t get_component_height(uint16_t c) const {
    if (c >= num_components) {
      throw std::out_of_range("open_htj2k::image: component index out of range");
    }
    return this->component_height[c];
  }
  OPENHTJ2K_NODISCARD uint16_t get_num_components() const { return this->num_components; }
  uint8_t get_Ssiz_value(uint16_t c) {
    uint8_t val = static_cast<uint8_t>(this->bits_per_pixel[c] - 1);
    if (this->is_signed[c]) {
      val = static_cast<uint8_t>(val | 0x80);
    }
    return val;
  }
  uint8_t get_max_bpp() {
    uint8_t max = 0;
    for (auto &v : bits_per_pixel) {
      max = (max < v) ? v : max;
    }
    return max;
  }
  int32_t *get_buf(uint16_t c) { return this->buf[c].get(); }
};

struct siz_params {
  uint16_t Rsiz;
  uint32_t Xsiz;
  uint32_t Ysiz;
  uint32_t XOsiz;
  uint32_t YOsiz;
  uint32_t XTsiz;
  uint32_t YTsiz;
  uint32_t XTOsiz;
  uint32_t YTOsiz;
  uint16_t Csiz;
  std::vector<uint8_t> Ssiz;
  std::vector<uint8_t> XRsiz;
  std::vector<uint8_t> YRsiz;
  // uint8_t bpp;
};

struct cod_params {
  uint16_t blkwidth;
  uint16_t blkheight;
  bool is_max_precincts;
  bool use_SOP;
  bool use_EPH;
  uint8_t progression_order;
  uint16_t number_of_layers;
  uint8_t use_color_trafo;
  uint8_t dwt_levels;
  // SPcod code-block style.  0x40 selects the HT block coder (ISO/IEC 15444-15),
  // optionally with 0x08 (vertically causal contexts).  Without 0x40 the Part 1
  // block coder (ISO/IEC 15444-1) is used, with any of the mode switches of
  // Table A.19: 0x01 BYPASS, 0x02 RESET, 0x04 RESTART, 0x08 CAUSAL, 0x10 ERTERM,
  // 0x20 SEGMARK.  Other values are rejected.
  uint8_t codeblock_style;
  // The wavelet: 0 the irreversible 9/7, 1 the reversible 5/3 (ISO/IEC 15444-1), 2 the
  // irreversible 5/3 (ISO/IEC 15444-2, Table G.4), which the codestream defines in an ATK
  // marker of index 2.  2 makes a Part 2 codestream and takes no Qfactor, rate control or
  // JP2 file format.
  uint8_t transformation;
  std::vector<uint8_t> PPx, PPy;
};

struct qcd_params {
  uint8_t number_of_guardbits;
  bool is_derived;
  double base_step;
};

// What the encoder writes: the bare codestream, or a file with the codestream in
// a Contiguous Codestream box after the signature, file type and JP2 header boxes.
enum class file_format : uint8_t {
  codestream = 0,  // the bare codestream (.j2c, .j2k, .jhc)
  jph        = 1,  // JPH file (.jph, ISO/IEC 15444-15), for the HT block coder
  jp2        = 2,  // JP2 file (.jp2, ISO/IEC 15444-1 Annex I), for a Part 1 codestream only
};

class openhtj2k_encoder {
 private:
  std::unique_ptr<class openhtj2k_encoder_impl> impl;

 public:
  // num_threads: 1 encodes on the calling thread only.  Any other value uses the
  // worker pool that all decoders and encoders in the process share: 0 asks for
  // one thread per hardware thread, n for n threads; either way at most 1024
  // (a larger count gets 1024).  The pool is created by the
  // first instance that needs it, with that instance's count, and is kept until
  // the last instance using it is destroyed; while it exists, other instances
  // use it as it is.  Instances may be used from several threads at once, each
  // instance from one thread at a time.
  OPENHTJ2K_EXPORT openhtj2k_encoder(const char *, const std::vector<int32_t *> &input_buf, siz_params &siz,
                                     cod_params &cod, qcd_params &qcd, uint8_t qfactor, bool isJPH,
                                     uint8_t color_space, uint32_t num_threads);
  OPENHTJ2K_EXPORT void set_output_buffer(std::vector<uint8_t> &output_buf);
  // Selects the file format, replacing the constructor's isJPH (true is file_format::jph,
  // false file_format::codestream).  file_format::jp2 needs a Part 1 codestream: the Part 1
  // block coder (cod_params::codeblock_style without 0x40), no Part 2 progression order
  // (PRCL) and no Part 2 or CAP bits in siz_params::Rsiz; invoke_* throws otherwise.
  // color_space applies to JP2 as to JPH (the colour specification box).
  OPENHTJ2K_EXPORT void set_file_format(file_format format);
  // EXPERIMENTAL: enable analytic visual (CSF) weighting for the Qfactor path.
  // model: 0 = legacy table (default, output unchanged), 1 = Mannos-Sakrison, 2 = Daly.
  // ref_ppd: reference pixels-per-degree at zoom 1.0 (<= 0 keeps the default).
  // zoom: display magnification, > 1 = zoom-in (<= 0 keeps the default).
  // Call before invoke_*; only affects encodes that also use Qfactor.
  OPENHTJ2K_EXPORT void set_visual_weighting(uint8_t model, double ref_ppd, double zoom);
  // EXPERIMENTAL: per-component role hints for analytic weighting when no MCT is in
  // force (the sub-sampled YCbCr configuration, where the codestream cannot label
  // channels itself). c0..c2: 0 = generic (luminance CSF; default), 1 = Y, 2 = Cb,
  // 3 = Cr. Ignored by the legacy model and whenever the built-in ICT is applied.
  OPENHTJ2K_EXPORT void set_component_types(uint8_t c0, uint8_t c1, uint8_t c2);
  // EXPERIMENTAL: A/B switch -- evaluate the luminance CSF for Cb/Cr components
  // instead of the low-pass chroma CSF, keeping the sub-sampling frequency mapping.
  OPENHTJ2K_EXPORT void set_chroma_csf_reuse_luma(bool reuse_luma);
  // Visual weights of the Qfactor path. 0 = visual (default): the JPEG Qfactor
  // guideline's per-subband weights, which fade out from Qfactor 65 to 97. 1 = flat:
  // every subband weight is 1 at every Qfactor (MSE-optimal steps, for scientific or
  // other non-visual data); the CSF settings above are then unused. The Qfactor sets
  // the reference step either way. Call before invoke_*; only affects encodes with
  // Qfactor. Any other value throws std::runtime_error.
  OPENHTJ2K_EXPORT void set_qfactor_weights(uint8_t weights);
  // How the Qfactor scales with the sample precision. 0 = the JPEG Qfactor guideline
  // (default): a Qfactor keeps the same number of bits at every precision. 1 =
  // precision-scaled, an OpenHTJ2K extension: a Qfactor removes the same fraction of the
  // precision at every bit depth (identical to the guideline at 8 bits). Combine with
  // set_qfactor_weights(1) for steps without visual weights. Call before invoke_*; only
  // affects encodes with Qfactor. Any other value throws std::runtime_error.
  OPENHTJ2K_EXPORT void set_qfactor_scale(uint8_t scale);
  // EXPERIMENTAL: code each HT code-block as one HT set of three passes: the HT
  // cleanup pass `planes` bit-planes above the LSB, then the HT SigProp and HT
  // MagRef passes of the plane below it (ISO/IEC 15444-15).  0 (default) codes
  // the cleanup pass only.  SigProp only reaches samples next to a significant
  // one, so the refined plane is not coded completely and any planes below it are
  // dropped: the result is not lossless.  The value is clamped per code-block so
  // that the cleanup pass keeps a significant sample.  HT block coding only.
  OPENHTJ2K_EXPORT void set_ht_refinement(uint8_t planes);
  // EXPERIMENTAL: truncate the code-blocks so that the codestream (SOC to EOC, without
  // any JPH or JP2 file-format boxes) takes at most `bytes` bytes, at the least squared error
  // (PCRD optimisation over the HT SigProp/MagRef truncation points, or the coding passes
  // of the Part 1 block coder).  0 (default) disables it.  The base step size
  // (qcd_params) bounds the highest quality.  Requires the irreversible 9/7 wavelet, one
  // quality layer and no Qfactor.
  OPENHTJ2K_EXPORT void set_target_size(uint64_t bytes);
  // EXPERIMENTAL: the same with quality layers, Part 1 block coder only: one target per
  // layer (cod_params::number_of_layers of them, none decreasing), layer l and the layers
  // below it taking at most bytes[l] bytes of the codestream.  The last target bounds
  // the codestream.  An empty list disables it.
  OPENHTJ2K_EXPORT void set_target_sizes(const std::vector<uint64_t> &bytes);
  // EXPERIMENTAL: an arbitrary decomposition (ISO/IEC 15444-2, Annex F), written as a DFS
  // marker: the direction of each decomposition level, finest first, as the DFS marker codes
  // it: 1 both directions, 2 horizontally only.  Levels past the last entry take the last
  // one; an empty list (default), or one of 1s only, keeps the dyadic decomposition.  The
  // levels in both directions shall come before the horizontal ones, and there shall be at
  // most cod_params::dwt_levels entries and at least one level; vertical-only levels (3) are
  // not supported.  Makes a Part 2 codestream with expounded quantization step sizes, and
  // takes no Qfactor, derived quantization, rate control or JP2 file format.  invoke_* throws
  // otherwise.
  OPENHTJ2K_EXPORT void set_decomposition(const std::vector<uint8_t> &directions);
  OPENHTJ2K_EXPORT size_t invoke_line_based();
  OPENHTJ2K_EXPORT size_t
  invoke_line_based_stream(std::function<void(uint32_t, int32_t **, uint16_t)> src_fn);
  OPENHTJ2K_EXPORT ~openhtj2k_encoder();
};
}  // namespace open_htj2k
