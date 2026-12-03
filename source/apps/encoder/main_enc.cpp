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

// open_htj2k_enc: An encoder implementation of ITU-T Rec. 814 | ISO/IEC 15444-15
// (a.k.a HTJ2K)
//
// This software is currently compliant to limited part of the standard.
// Supported markers: SIZ, CAP, COD, QCD, QCC, COM. Other features are undone and future work.
// (c) 2021 Osamu Watanabe, Takushoku University
// (c) 2022 Osamu Watanabe, Takushoku University

#include <chrono>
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
#include <cctype>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include <exception>
#include "../print_library_messages.hpp"
#include "encoder.hpp"
#include "enc_utils.hpp"
#include "imgio.hpp"

// Stream readers (PNM / PGX / TIFF) live in the openhtj2k_imgio static lib;
// see source/apps/imgio/imgio.hpp.

// Codestream bytes for a rate in bits per pixel of a w x h image (0 for no rate).
static uint64_t target_bytes(double bpp, uint32_t w, uint32_t h) {
  if (bpp <= 0.0) return 0;
  const double bytes = bpp * static_cast<double>(w) * static_cast<double>(h) / 8.0;
  return (bytes < 1.0) ? 1 : static_cast<uint64_t>(bytes);
}

// The bytes of each quality layer's target rate.
static std::vector<uint64_t> target_bytes(const std::vector<double> &bpp, uint32_t w, uint32_t h) {
  std::vector<uint64_t> bytes;
  for (double r : bpp) bytes.push_back(target_bytes(r, w, h));
  return bytes;
}

// The image (Sorigin plus its size) has to end within 2^31 - 1, the largest extent supported.
static bool fits_reference_grid(const element_siz_local &origin, const element_siz_local &size) {
  if (uint64_t{origin.x} + size.x > INT32_MAX || uint64_t{origin.y} + size.y > INT32_MAX) {
    printf(
        "ERROR: Sorigin {%u,%u} plus the image size %ux%u exceeds the reference grid (2147483647 at "
        "most).\n",
        origin.y, origin.x, size.x, size.y);
    return false;
  }
  return true;
}

int main(int argc, char *argv[]) {
  open_htj2k_apps::install_library_message_printer();
  j2k_argset args(argc, argv);  // parsed command line
  std::vector<std::string> fnames = args.ifnames;
  for (const auto &fname : fnames) {
#ifdef OPENHTJ2K_HAS_FILESYSTEM
    try {
      if (!std::filesystem::exists(fname)) {
        throw std::exception();
      }
    }
#else
    try {
      struct stat st;
      if (stat(fname.c_str(), &st)) {
        throw std::exception();
      }
    }
#endif
    catch (std::exception &) {
      printf("ERROR: File %s is not found.\n", fname.c_str());
      return EXIT_FAILURE;
    }
  }
  // The extension of the output file selects what is written: .jph a JPH file, .jp2 a JP2
  // file, .j2c, .j2k, .jhc or .jphc the codestream alone.
  open_htj2k::file_format out_format = open_htj2k::file_format::codestream;
  std::string out_filename           = args.ofname;
  bool toFile                        = true;
  if (out_filename.empty()) {
    toFile = false;
  } else {
    std::string::size_type pos = out_filename.find_last_of('.');
    if (pos == std::string::npos) {
      toFile = false;  // no extension (e.g. /dev/null on Linux, NUL on Windows): discard output
    } else {
      std::string fext = out_filename.substr(pos);
      for (auto &ch : fext) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      if (fext == ".jph") {
        out_format = open_htj2k::file_format::jph;
        if ((args.get_cblk_modes() & 0x40) == 0) {
          printf(
              "ERROR: the JPH file format requires the HT block coder (Cmodes=HT); write a .j2c codestream "
              "instead.\n");
          return EXIT_FAILURE;
        }
      } else if (fext == ".jp2") {
        out_format = open_htj2k::file_format::jp2;
        if (args.get_cblk_modes() & 0x40) {
          printf(
              "ERROR: the JP2 file format requires the Part 1 block coder (Cmodes=0 or Part 1 mode "
              "switches); write a .jph file for the HT block coder instead.\n");
          return EXIT_FAILURE;
        }
      } else if (fext != ".j2c" && fext != ".j2k" && fext != ".jhc" && fext != ".jphc") {
        printf("ERROR: invalid extension for output file\n");
        exit(EXIT_FAILURE);
      }
    }
  }

  size_t total_size      = 0;
  int32_t num_iterations = args.num_iteration;
  uint32_t stat_width = 0, stat_height = 0;
  // memory buffer for output codestream/file
  std::vector<uint8_t> outbuf;
  auto start = std::chrono::high_resolution_clock::now();

  if (args.line_based) {
    // ── Streaming path: read rows on demand; never allocate the full image ──
    auto reader = imgio::open_stream_reader(fnames);
    if (!reader) return EXIT_FAILURE;
    element_siz_local image_origin_s = args.get_origin();
    element_siz_local image_size_s(reader->get_width(), reader->get_height());
    if (!fits_reference_grid(image_origin_s, image_size_s)) return EXIT_FAILURE;
    stat_width    = reader->get_width();
    stat_height   = reader->get_height();
    uint16_t nc_s = reader->get_num_components();
    uint8_t bd_s  = reader->get_bitdepth(0);

    element_siz_local tile_size_s   = args.get_tile_size();
    element_siz_local tile_origin_s = args.get_tile_origin();
    if (image_origin_s.x != 0 && tile_origin_s.x == 0) tile_origin_s.x = image_origin_s.x;
    if (image_origin_s.y != 0 && tile_origin_s.y == 0) tile_origin_s.y = image_origin_s.y;

    open_htj2k::siz_params siz_s;
    siz_s.Rsiz   = 0;
    siz_s.Xsiz   = image_size_s.x + image_origin_s.x;
    siz_s.Ysiz   = image_size_s.y + image_origin_s.y;
    siz_s.XOsiz  = image_origin_s.x;
    siz_s.YOsiz  = image_origin_s.y;
    siz_s.XTsiz  = tile_size_s.x;
    siz_s.YTsiz  = tile_size_s.y;
    siz_s.XTOsiz = tile_origin_s.x;
    siz_s.YTOsiz = tile_origin_s.y;
    siz_s.Csiz   = nc_s;
    for (uint16_t c = 0; c < nc_s; ++c) {
      siz_s.Ssiz.push_back(reader->get_Ssiz(c));
      siz_s.XRsiz.push_back(reader->get_XRsiz(c));
      siz_s.YRsiz.push_back(reader->get_YRsiz(c));
    }

    open_htj2k::cod_params cod_s;
    element_siz_local cblk_size_s       = args.get_cblk_size();
    cod_s.blkwidth                      = static_cast<uint16_t>(cblk_size_s.x);
    cod_s.blkheight                     = static_cast<uint16_t>(cblk_size_s.y);
    cod_s.is_max_precincts              = args.is_max_precincts();
    cod_s.use_SOP                       = args.is_use_sop();
    cod_s.use_EPH                       = args.is_use_eph();
    cod_s.progression_order             = args.get_progression();
    cod_s.number_of_layers =
        static_cast<uint16_t>(args.get_target_rates().empty() ? 1 : args.get_target_rates().size());
    cod_s.use_color_trafo               = args.get_ycc();
    cod_s.dwt_levels                    = args.get_dwt_levels();
    cod_s.codeblock_style               = args.get_cblk_modes();
    cod_s.transformation                = args.get_transformation();
    std::vector<element_siz_local> PP_s = args.get_prct_size();
    for (auto &i : PP_s) {
      cod_s.PPx.push_back(static_cast<unsigned char>(i.x));
      cod_s.PPy.push_back(static_cast<unsigned char>(i.y));
    }

    open_htj2k::qcd_params qcd_s{};
    qcd_s.is_derived          = args.is_derived();
    qcd_s.number_of_guardbits = args.get_num_guard();
    qcd_s.base_step           = args.get_basestep_size();
    if (qcd_s.base_step == 0.0) {
      // A target rate truncates from a finer step than the default.
      const int extra = (args.get_target_rate() > 0.0) ? 3 : 0;
      qcd_s.base_step = 1.0f / static_cast<float>(1u << (bd_s + extra));
    }
    const std::vector<uint64_t> target_s =
        target_bytes(args.get_target_rates(), image_size_s.x, image_size_s.y);

    std::vector<int32_t *> empty_input;
    uint8_t color_space_s = args.jph_color_space;
    for (int iter = 0; iter < num_iterations; ++iter) {
      open_htj2k::openhtj2k_encoder encoder(out_filename.c_str(), empty_input, siz_s, cod_s, qcd_s,
                                            args.get_qfactor(), false, color_space_s, args.num_threads);
      encoder.set_file_format(out_format);
      if (!toFile) encoder.set_output_buffer(outbuf);
      // EXPERIMENTAL: analytic visual weighting (Qcsf/Qppd/Qzoom); legacy default is a no-op.
      encoder.set_visual_weighting(args.get_csf_model(), args.get_csf_ppd(), args.get_csf_zoom());
      encoder.set_component_types(args.get_csf_ctype(0), args.get_csf_ctype(1), args.get_csf_ctype(2));
      encoder.set_ht_refinement(args.get_ht_refine());
      encoder.set_target_sizes(target_s);
      encoder.set_decomposition(args.get_dfs_levels());
      encoder.set_chroma_csf_reuse_luma(args.get_csf_chroma_reuse_luma());
      encoder.set_qfactor_weights(args.get_qweights());
      encoder.set_qfactor_scale(args.get_qscale());
      try {
        total_size = encoder.invoke_line_based_stream(
            [&reader](uint32_t y, int32_t **rows, uint16_t nc) { reader->get_row(y, rows, nc); });
      } catch (std::exception &exc) {
        printf("ERROR: encoder.invoke_line_based_stream failed: %s\n", exc.what());
        return EXIT_FAILURE;
      }
    }
  } else {
    // ── Buffered path: load the full image then encode ──
    auto fstart = std::chrono::high_resolution_clock::now();
    open_htj2k::image img(fnames);
    auto fduration = std::chrono::high_resolution_clock::now() - fstart;
    auto fcount    = std::chrono::duration_cast<std::chrono::microseconds>(fduration).count();
    double ftime   = static_cast<double>(fcount) / 1000.0;
    printf("elapsed time for reading inputs %-15.3lf[ms]\n", ftime);
    auto fbytes = img.get_width() * img.get_height() * img.get_num_components() * 2;
    printf("%f [MB/s]\n", (double)fbytes / ftime / 1000);

    stat_width  = img.get_width();
    stat_height = img.get_height();

    element_siz_local image_origin = args.get_origin();
    element_siz_local image_size(img.get_width(), img.get_height());
    if (!fits_reference_grid(image_origin, image_size)) return EXIT_FAILURE;
    uint16_t num_components = img.get_num_components();
    std::vector<int32_t *> input_buf;
    for (uint16_t c = 0; c < num_components; ++c) input_buf.push_back(img.get_buf(c));

    element_siz_local tile_size   = args.get_tile_size();
    element_siz_local tile_origin = args.get_tile_origin();
    if (image_origin.x != 0 && tile_origin.x == 0) tile_origin.x = image_origin.x;
    if (image_origin.y != 0 && tile_origin.y == 0) tile_origin.y = image_origin.y;

    open_htj2k::siz_params siz;
    siz.Rsiz   = 0;
    siz.Xsiz   = image_size.x + image_origin.x;
    siz.Ysiz   = image_size.y + image_origin.y;
    siz.XOsiz  = image_origin.x;
    siz.YOsiz  = image_origin.y;
    siz.XTsiz  = tile_size.x;
    siz.YTsiz  = tile_size.y;
    siz.XTOsiz = tile_origin.x;
    siz.YTOsiz = tile_origin.y;
    siz.Csiz   = num_components;
    for (uint16_t c = 0; c < siz.Csiz; ++c) {
      siz.Ssiz.push_back(img.get_Ssiz_value(c));
      auto compw = img.get_component_width(c);
      auto comph = img.get_component_height(c);
      siz.XRsiz.push_back(static_cast<unsigned char>(((siz.Xsiz - siz.XOsiz) + compw - 1) / compw));
      siz.YRsiz.push_back(static_cast<unsigned char>(((siz.Ysiz - siz.YOsiz) + comph - 1) / comph));
    }

    open_htj2k::cod_params cod;
    element_siz_local cblk_size       = args.get_cblk_size();
    cod.blkwidth                      = static_cast<uint16_t>(cblk_size.x);
    cod.blkheight                     = static_cast<uint16_t>(cblk_size.y);
    cod.is_max_precincts              = args.is_max_precincts();
    cod.use_SOP                       = args.is_use_sop();
    cod.use_EPH                       = args.is_use_eph();
    cod.progression_order             = args.get_progression();
    cod.number_of_layers =
        static_cast<uint16_t>(args.get_target_rates().empty() ? 1 : args.get_target_rates().size());
    cod.use_color_trafo               = args.get_ycc();
    cod.dwt_levels                    = args.get_dwt_levels();
    cod.codeblock_style               = args.get_cblk_modes();
    cod.transformation                = args.get_transformation();
    std::vector<element_siz_local> PP = args.get_prct_size();
    for (auto &i : PP) {
      cod.PPx.push_back(static_cast<unsigned char>(i.x));
      cod.PPy.push_back(static_cast<unsigned char>(i.y));
    }

    open_htj2k::qcd_params qcd{};
    qcd.is_derived          = args.is_derived();
    qcd.number_of_guardbits = args.get_num_guard();
    qcd.base_step           = args.get_basestep_size();
    if (qcd.base_step == 0.0) {
      const int extra = (args.get_target_rate() > 0.0) ? 3 : 0;
      qcd.base_step   = 1.0f / static_cast<float>(1u << (img.get_max_bpp() + extra));
    }
    const std::vector<uint64_t> target = target_bytes(args.get_target_rates(), image_size.x, image_size.y);
    uint8_t color_space   = args.jph_color_space;

    for (int i = 0; i < num_iterations; ++i) {
      open_htj2k::openhtj2k_encoder encoder(out_filename.c_str(), input_buf, siz, cod, qcd,
                                            args.get_qfactor(), false, color_space, args.num_threads);
      encoder.set_file_format(out_format);
      if (!toFile) encoder.set_output_buffer(outbuf);
      // EXPERIMENTAL: analytic visual weighting (Qcsf/Qppd/Qzoom); legacy default is a no-op.
      encoder.set_visual_weighting(args.get_csf_model(), args.get_csf_ppd(), args.get_csf_zoom());
      encoder.set_component_types(args.get_csf_ctype(0), args.get_csf_ctype(1), args.get_csf_ctype(2));
      encoder.set_ht_refinement(args.get_ht_refine());
      encoder.set_target_sizes(target);
      encoder.set_decomposition(args.get_dfs_levels());
      encoder.set_chroma_csf_reuse_luma(args.get_csf_chroma_reuse_luma());
      encoder.set_qfactor_weights(args.get_qweights());
      encoder.set_qfactor_scale(args.get_qscale());
      try {
        total_size = encoder.invoke_line_based();
      } catch (std::exception &exc) {
        printf("ERROR: encoder.invoke_line_based() failed: %s\n", exc.what());
        return EXIT_FAILURE;
      }
    }
  }

  auto duration = std::chrono::high_resolution_clock::now() - start;
  auto count    = std::chrono::duration_cast<std::chrono::microseconds>(duration).count();
  double time   = static_cast<double>(count) / 1000.0 / static_cast<double>(num_iterations);
  double bpp    = (double)total_size * 8 / (stat_width * stat_height);

  // show stats
  printf("Codestream bytes  = %zu = %f [bits/pixel]\n", total_size, bpp);
  printf("elapsed time %-15.3lf[ms]\n", time);
  return EXIT_SUCCESS;
}
