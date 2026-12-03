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
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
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

#define NO_QFACTOR 0xFF

void print_help(char *cmd) {
  printf("%s: JPEG 2000 Part 15 encoder\n", cmd);
  printf("USAGE: %s -i input-image(s) -o output-codestream [options...]\n\n", cmd);
  printf("-i: Input-image(s)\n  PGM, PPM, and TIFF (optional, 8 or 16 bpp only) are supported.\n");
  printf(
      "-o: Output codestream/file\n  To create a codestream, `.jhc` or `.j2c` are recommended as the "
      "extension.\n");
  printf("  Specifying `.jph` triggers a JPH file creation (HT block coder only).\n");
  printf(
      "  Specifying `.jp2` triggers a JP2 file creation (Part 1 block coder only, Cmodes without HT).\n");
  printf("  Note: If this option is unspecified, encoding result is placed on a memory buffer.\n\n");
  printf("OPTIONS:\n");
  printf(
      "Stiles=Size:\n  Size of tile. `Size` should be in the format "
      "{height, width}."
      "\n  Default is equal to the image size.\n");
  printf(
      "Sorigin=Size:\n  Offset from the origin of the reference grid to the image area.\n  Default is "
      "{0,0}\n");
  printf(
      "Stile_origin=Size\n  Offset from the origin of the reference grid to the first tile.\n  Default is "
      "{0,0}\n");
  printf(
      "Clevels=Int:\n  Number of DWT decomposition.\n  Valid range for number of DWT levels is from 0 to "
      "32 (Default is 5.)\n");
  printf("Creversible=yes or no:\n  yes for lossless mode, no for lossy mode. Default is no.\n");
  printf(
      "Ckernel=irrev97, rev53 or irrev53:\n  Wavelet kernel: irrev97 (as Creversible=no), rev53 (as "
      "Creversible=yes), or\n  irrev53, the irreversible 5/3 of ISO/IEC 15444-2 (Part 2), signalled in an "
      "ATK marker.\n  Default follows Creversible.\n");
  printf(
      "Cdfs=B,H,...  (EXPERIMENTAL)\n"
      "  ISO/IEC 15444-2 (Part 2) arbitrary decomposition (DFS marker): the direction of each DWT\n"
      "  level, finest first: B both directions, H horizontally only. Levels past the last entry\n"
      "  repeat it; B levels come before H levels. E.g. Cdfs=B,B,H,H,H. Default: B at every level.\n");
  printf("Cblk=Size:\n  Code-block size.\n  Default is {64,64}]\n");
  printf("Cprecincts=Size:\n  Precinct size. Shall be power of two.\n");
  printf("Cycc=yes or no:\n  yes to use RGB->YCbCr color space conversion.\n");
  printf(
      "Cht_refine=Int  (EXPERIMENTAL, HT only)\n"
      "  Code each HT code-block's cleanup pass this many bit-planes above the LSB, followed by\n"
      "  HT SigProp and MagRef passes for the plane below. Not lossless. Default is 0 (off).\n");
  printf(
      "Corder:\n  Progression order. Valid entry is one of LRCP, RLCP, RPCL, PCRL, CPRL, PRCL.\n"
      "  PRCL (position-resolution level-component-layer) is an ISO/IEC 15444-2 (Part 2) order.\n");
  printf("Cuse_sop=yes or no:\n  yes to use SOP (Start Of Packet) marker segment.\n  Default is no.\n");
  printf("Cuse_eph=yes or no:\n  yes to use EPH (End of Packet Header) marker.\n  Default is no.\n");
  printf(
      "Cmodes=HT or 0 or flags joined by '|':\n  Code-block coder and mode switches. HT (default) is the "
      "Part 15\n"
      "  block coder; without HT the Part 1 (ISO/IEC 15444-1) block coder is used, readable by any\n"
      "  JPEG 2000 decoder. 0 is Part 1 in its default mode. Part 1 mode switches: BYPASS, RESET,\n"
      "  RESTART, CAUSAL, ERTERM, SEGMARK (e.g. Cmodes=BYPASS|ERTERM). HT accepts only CAUSAL.\n");
  printf("Qstep=Float:\n  Base step size for quantization.\n  0.0 < base step size <= 2.0.\n");
  printf(
      "Qguard=Int:\n  Number of guard bits. Valid range is from 0 to 7, from 1 for Creversible=no (Default "
      "is 1.)\n");
  printf("Qfactor=Int:\n  Quality factor. Valid range is from 0 to 100 (100 is for the best quality)\n");
  printf(
      "  Note: If this option is present, Qstep is ignored. Cycc defaults to `yes`;\n"
      "  disabling it on 3-component input only warns (Qfactor assumes YCbCr input).\n");
  printf(
      "Qweights=visual|flat  (requires Qfactor)\n"
      "  visual (default): the Qfactor guideline's visual weights, faded out from Qfactor\n"
      "  65 to 97. flat: every subband weight 1 at every Qfactor (MSE-optimal steps, for\n"
      "  scientific or other non-visual data); Qcsf/Qppd/Qzoom/Qctype/Qchromacsf are then\n"
      "  unused. The Qfactor sets the reference step either way.\n");
  printf(
      "Qscale=guideline|bits  (requires Qfactor)\n"
      "  guideline (default): a Qfactor keeps the same number of bits at every precision.\n"
      "  bits: a Qfactor removes the same fraction of the precision at every bit depth, so\n"
      "  10- to 16-bit samples get finer steps; identical to guideline at 8 bits.\n");
  printf(
      "Qcsf=legacy|mannos|daly  (EXPERIMENTAL, requires Qfactor)\n"
      "  Visual-weighting model. legacy (default) keeps the historical tables and is\n"
      "  bit-identical; mannos/daly derive per-subband weights from an analytic CSF.\n");
  printf(
      "Qppd=Float  (EXPERIMENTAL)  reference pixels-per-degree at zoom 1.0 (default 72).\n"
      "Qzoom=Float (EXPERIMENTAL)  display magnification, >1 = zoom-in (default 1.0);\n"
      "  zoom-in flattens the weighting toward flat MSE-optimal quantization.\n");
  printf(
      "Qctype=T,T,T (EXPERIMENTAL)  per-component role hints (Y|Cb|Cr|generic) for the\n"
      "  analytic models when input is pre-decorrelated YCbCr (no MCT), e.g. sub-sampled\n"
      "  4:2:0/4:2:2: the codestream cannot label channels, so Qctype=Y,Cb,Cr selects the\n"
      "  chroma CSF for components 1 and 2. Default generic (luminance CSF).\n"
      "Qchromacsf=chroma|luma (EXPERIMENTAL)  CSF shape for Cb/Cr: low-pass chroma CSF\n"
      "  (default) or reuse the luminance CSF (A/B-tests shape vs sub-sampling mapping).\n");
  printf(
      "-jph_color_space\n"
      "  Color space of input components: Valid entry is one of RGB, YCC.\n  If inputs are represented in "
      "YCbCr, use YCC. Applies to .jph and .jp2 files.\n");
  printf(
      "-rate Float[,Float...]  (EXPERIMENTAL, irreversible)\n"
      "  Target bit rate of the codestream in bits per pixel. The code-blocks, HT or\n"
      "  Part 1 (Cmodes=0 and its mode switches), are cut to fit it at the least squared\n"
      "  error. Qstep is the finest step size it can reach; its default with -rate is\n"
      "  1/2^(bit depth + 3). Not with Qfactor. Several rates (Part 1 only) make one\n"
      "  quality layer each, in increasing order: layer l and the layers below it take\n"
      "  the l-th lowest rate.\n");
  printf(
      "-num_threads Int\n"
      "  number of threads to use in encode or decode\n"
      "  0, which is the default, indicates usage of all threads. At most 1024.\n");
}

class element_siz_local {
 public:
  uint32_t x;
  uint32_t y;
  element_siz_local() : x(0), y(0) {}
  element_siz_local(uint32_t x0, uint32_t y0) {
    x = x0;
    y = y0;
  }
};

// The whole of `s` as a decimal integer from minval to maxval; otherwise an error naming
// `what`, and exit.  (std::stoi and its relatives throw on such input, which ended the
// program with an uncaught exception.)
long long parse_integer(const std::string &s, long long minval, long long maxval, const std::string &what) {
  errno             = 0;
  char *end         = nullptr;
  const long long v = strtoll(s.c_str(), &end, 10);
  if (s.empty() || end == s.c_str() || *end != '\0' || errno == ERANGE || v < minval || v > maxval) {
    printf("ERROR: %s takes an integer from %lld to %lld, not '%s'.\n", what.c_str(), minval, maxval,
           s.c_str());
    exit(EXIT_FAILURE);
  }
  return v;
}

// The whole of `s` as a number in (minval, maxval]; otherwise an error naming `what`, and exit.
double parse_real(const std::string &s, double minval, double maxval, const std::string &what) {
  char *end      = nullptr;
  const double v = strtod(s.c_str(), &end);
  // The comparison is false for not-a-number as well.
  if (s.empty() || end == s.c_str() || *end != '\0' || !(v > minval && v <= maxval)) {
    printf("ERROR: %s shall be in the range of (%f, %f], not '%s'.\n", what.c_str(), minval, maxval,
           s.c_str());
    exit(EXIT_FAILURE);
  }
  return v;
}

size_t popcount_local(uintmax_t num) {
  size_t precision = 0;
  while (num != 0) {
    if (1 == (num & 1)) {
      precision++;
    }
    num >>= 1;
  }
  return precision;
}

int32_t log2i32(int32_t x) {
  if (x <= 0) {
    printf("ERROR: cannot compute log2 of negative value.\n");
    exit(EXIT_FAILURE);
  }
  int32_t y = 0;
  while (x > 1) {
    y++;
    x >>= 1;
  }
  return y;
}

class j2k_argset {
 private:
  std::vector<std::string> args;
  element_siz_local origin;
  element_siz_local tile_origin;
  uint8_t transformation;
  uint8_t use_ycc;
  uint8_t dwt_levels;
  element_siz_local cblksize;
  bool max_precincts;
  std::vector<element_siz_local> prctsize;
  element_siz_local tilesize;
  uint8_t Porder;
  bool use_sop;
  bool use_eph;
  uint8_t cblk_modes;  // SPcod code-block style: HT (0x40) or Part 1 (EBCOT), plus mode switches
  double base_step_size;
  uint8_t num_guard;
  bool qderived;
  uint8_t qfactor;
  // EXPERIMENTAL analytic visual (CSF) weighting for the Qfactor path.
  uint8_t ht_refine;           // EXPERIMENTAL: HT cleanup plane for SigProp/MagRef (0 = off)
  std::vector<double> target_rates;  // EXPERIMENTAL: bits per pixel per quality layer, increasing
  uint8_t csf_model;           // 0 = legacy table (default), 1 = Mannos-Sakrison, 2 = Daly
  double csf_ppd;              // reference pixels-per-degree at zoom 1.0
  double csf_zoom;             // display magnification (> 1 = zoom-in)
  uint8_t csf_ctype[3];        // per-component role hints: 0 generic, 1 Y, 2 Cb, 3 Cr
  bool csf_chroma_reuse_luma;  // A/B: luminance CSF shape for Cb/Cr components
  uint8_t qweights;            // Qfactor weights: 0 = visual (guideline), 1 = flat
  uint8_t qscale;              // Qfactor scale: 0 = guideline, 1 = precision-scaled
  // EXPERIMENTAL: ISO/IEC 15444-2 DFS levels (1 both directions, 2 horizontal, 3 vertical),
  // finest first; empty = dyadic.
  std::vector<uint8_t> dfs_levels{};
  int kernel            = -1;     // Ckernel: -1 unset, else the cod_params::transformation value
  bool reversible_given = false;  // Creversible appeared

  static void get_coordinate(const std::string &param_name, std::string &arg, element_siz_local &dims) {
    size_t pos0, pos1;
    std::string param, val;
    std::string subparam;

    pos0 = arg.find_first_of('=');

    if (pos0 == std::string::npos) {
      printf("ERROR: S%s needs a coordinate for the %s {y,x}\n", param_name.c_str(), param_name.c_str());
      exit(EXIT_FAILURE);
    }
    pos0 = arg.find_first_of('{');
    if (pos0 == std::string::npos) {
      printf("ERROR: S%s needs a coordinate for the %s {y,x}\n", param_name.c_str(), param_name.c_str());
      exit(EXIT_FAILURE);
    }
    pos1 = arg.find_first_of('}');
    if (pos1 == std::string::npos) {
      printf("ERROR: S%s needs a coordinate for the %s {y,x}\n", param_name.c_str(), param_name.c_str());
      exit(EXIT_FAILURE);
    }
    subparam = arg.substr(pos0 + 1, pos1 - pos0 - 1);
    pos0     = subparam.find_first_of(',');
    // {v} sets both coordinates to v.
    const std::string what = arg.substr(0, arg.find_first_of('='));
    dims.y = static_cast<uint32_t>(parse_integer(subparam.substr(0, pos0), 0, UINT32_MAX, what));
    dims.x = static_cast<uint32_t>(
        parse_integer(subparam.substr(pos0 == std::string::npos ? 0 : pos0 + 1), 0, UINT32_MAX, what));
  };

  template <class T>
  void get_yn(const std::string &param_name, std::string &arg, T &val) {
    size_t pos0;
    std::string param, subparam;
    pos0  = arg.find_first_of('=');
    param = arg.substr(1, pos0 - 1);
    if (param == param_name) {
      pos0 = arg.find_first_of('=');
      if (pos0 == std::string::npos) {
        printf("ERROR: C%s needs =yes or =no\n", param_name.c_str());
        exit(EXIT_FAILURE);
      }
      subparam = arg.substr(pos0 + 1);
      if (subparam == "yes") {
        val = 1;
      } else if (subparam == "no") {
        val = 0;
      } else {
        printf("ERROR: C%s needs =yes or =no\n", param_name.c_str());
        exit(EXIT_FAILURE);
      }
    }
  }

  static void get_bool(const std::string &param_name, std::string &arg, bool &val) {
    size_t pos0;
    std::string param, subparam;
    pos0  = arg.find_first_of('=');
    param = arg.substr(1, pos0 - 1);
    if (param == param_name) {
      pos0 = arg.find_first_of('=');
      if (pos0 == std::string::npos) {
        printf("ERROR: C%s needs =yes or =no\n", param_name.c_str());
        exit(EXIT_FAILURE);
      }
      subparam = arg.substr(pos0 + 1);
      if (subparam == "yes") {
        val = true;
      } else if (subparam == "no") {
        val = false;
      } else {
        printf("ERROR: C%s needs =yes or =no\n", param_name.c_str());
        exit(EXIT_FAILURE);
      }
    }
  }

  template <class T>
  T get_numerical_param(const char &c, const std::string &param_name, std::string &arg, T minval,
                        T maxval) {
    size_t pos0;
    std::string param, subparam;
    pos0 = arg.find_first_of('=');
    if (pos0 == std::string::npos) {
      printf("ERROR: %c%s needs =Int\n", c, param_name.c_str());
      exit(EXIT_FAILURE);
    }
    subparam = arg.substr(pos0 + 1);
    if (subparam.empty()) {
      printf("ERROR: %c%s needs =Int\n", c, param_name.c_str());
      exit(EXIT_FAILURE);
    }
    const long long tmp = parse_integer(subparam, minval, maxval, std::string(1, c) + param_name);
    return static_cast<T>(tmp);
  }

  static double get_numerical_param(const char &c, const std::string &param_name, std::string &arg,
                                    double minval, double maxval) {
    size_t pos0;
    std::string param, subparam;
    pos0 = arg.find_first_of('=');
    if (pos0 == std::string::npos) {
      printf("ERROR: %c%s needs =Int\n", c, param_name.c_str());
      exit(EXIT_FAILURE);
    }
    subparam = arg.substr(pos0 + 1);
    if (subparam.empty()) {
      printf("ERROR: %c%s needs =Int\n", c, param_name.c_str());
      exit(EXIT_FAILURE);
    }
    return parse_real(subparam, minval, maxval, std::string(1, c) + param_name);
  }

  std::vector<std::string> get_infile() {
    auto p = std::find(args.begin(), args.end(), "-i");
    if (p == args.end()) {
      printf("ERROR: input file (\"-i\") is missing!\n");
      exit(EXIT_FAILURE);
    }
    auto idx = static_cast<size_t>(std::distance(args.begin(), p));
    if (idx + 1 > args.size() - 1) {
      printf("ERROR: file name for input is missing!\n");
      exit(EXIT_FAILURE);
    }
    std::string buf = args[idx + 1];
    buf.erase(std::remove_if(buf.begin(), buf.end(), ::isspace), buf.end());
    const std::string comma(",");
    std::string::size_type pos = 0;
    std::string::size_type newpos;
    std::vector<std::string> fnames;

    while (true) {
      newpos   = buf.find(comma, pos + comma.length());
      auto tmp = buf.substr(pos, newpos - pos);
      fnames.push_back(tmp);
      pos = newpos;
      if (pos != std::string::npos) {
        pos += 1;
      } else {
        break;
      }
    }
    args.erase(args.begin() + static_cast<long>(idx) + 1);
    return fnames;
    // return args[idx + 1].c_str();
  }

  std::string get_outfile() {
    auto p = std::find(args.begin(), args.end(), "-o");
    if (p == args.end()) {
      printf("INFO: no output file is specified. Compressed output is placed on a memory buffer.\n");
      return "";
    }
    auto idx = static_cast<size_t>(std::distance(args.begin(), p));
    if (idx + 1 > args.size() - 1) {
      printf("ERROR: file name for output is missing!\n");
      exit(EXIT_FAILURE);
    }
    std::string out = args[idx + 1];
    args.erase(args.begin() + static_cast<long>(idx) + 1);
    return out;
  }

  int32_t get_num_iteration() {
    auto p = std::find(args.begin(), args.end(), "-iter");
    if (p == args.end()) {
      return 1;
    }
    auto idx = static_cast<size_t>(std::distance(args.begin(), p));
    if (idx + 1 > args.size() - 1) {
      printf("ERROR: -iter requires number of iteration\n");
      exit(EXIT_FAILURE);
    }
    return static_cast<int32_t>(parse_integer(args[idx + 1], 1, INT32_MAX, "-iter"));
  }

  static constexpr long long MAX_THREADS = 1024;
  uint32_t get_num_threads() {
    // zero implies all threads
    auto p = std::find(args.begin(), args.end(), "-num_threads");
    if (p == args.end()) {
      return 0;
    }
    auto idx = static_cast<size_t>(std::distance(args.begin(), p));
    if (idx + 1 > args.size() - 1) {
      printf("ERROR: -num_threads requires number of threads\n");
      exit(EXIT_FAILURE);
    }
    // Every thread is created up front: a huge count exhausts the memory.
    return static_cast<uint32_t>(parse_integer(args[idx + 1], 0, MAX_THREADS, "-num_threads"));
  }

  // EXPERIMENTAL: the target bit rates in bits per pixel, one per quality layer, in
  // increasing order (empty: none).
  std::vector<double> get_rate() {
    std::vector<double> rates;
    auto p = std::find(args.begin(), args.end(), "-rate");
    if (p == args.end()) {
      return rates;
    }
    auto idx = static_cast<size_t>(std::distance(args.begin(), p));
    if (idx + 1 > args.size() - 1) {
      printf("ERROR: -rate requires a bit rate in bits per pixel\n");
      exit(EXIT_FAILURE);
    }
    const std::string &val = args[idx + 1];
    size_t pos             = 0;
    for (;;) {
      const size_t comma = val.find(',', pos);
      const std::string item =
          val.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
      char *end      = nullptr;
      const double r = strtod(item.c_str(), &end);
      if (item.empty() || end == item.c_str() || *end != '\0' || !(r > 0.0) || r > 1000.0) {
        printf(
            "ERROR: -rate requires positive numbers of bits per pixel (at most 1000), comma-separated\n");
        exit(EXIT_FAILURE);
      }
      rates.push_back(r);
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
    if (rates.size() > 255) {
      printf("ERROR: -rate takes at most 255 rates (quality layers)\n");
      exit(EXIT_FAILURE);
    }
    std::sort(rates.begin(), rates.end());
    return rates;
  }

  uint8_t get_jph_color_space() {
    uint8_t val = 0;
    auto p      = std::find(args.begin(), args.end(), "-jph_color_space");
    if (p == args.end()) {
      return val;
    }
    auto idx = static_cast<size_t>(std::distance(args.begin(), p));
    if (idx + 1 > args.size() - 1) {
      printf("ERROR: -jph_color_space requires name of color-space\n");
      exit(EXIT_FAILURE);
    }
    if (args[idx + 1] != "YCC" && args[idx + 1] != "RGB") {
      printf("ERROR: invalid name for color-space\n");
      exit(EXIT_FAILURE);
    } else if (args[idx + 1] == "YCC") {
      val = 1;
    }
    return val;
  }

 public:
  std::vector<std::string> ifnames;
  std::string ofname;
  int32_t num_iteration;
  uint32_t num_threads;
  uint8_t jph_color_space;
  bool line_based;

  j2k_argset(int argc, char *argv[])
      : origin(0, 0),
        tile_origin(0, 0),
        transformation(0),
        use_ycc(1),
        dwt_levels(5),
        cblksize(4, 4),
        max_precincts(true),
        tilesize(0, 0),
        Porder(0),
        use_sop(false),
        use_eph(false),
        cblk_modes(0x40),
        base_step_size(0.0),
        num_guard(1),
        qderived(false),
        qfactor(NO_QFACTOR),
        ht_refine(0),
        target_rates(),
        csf_model(0),
        csf_ppd(72.0),
        csf_zoom(1.0),
        csf_ctype{0, 0, 0},
        csf_chroma_reuse_luma(false),
        qweights(0),
        qscale(0),
        ifnames{},
        num_iteration(1),
        num_threads(0),
        jph_color_space(0),
        line_based(true) {
    args.reserve(static_cast<unsigned long>(argc));
    // find position of comma separated file names
    int fname_start = 0, fname_stop = 0;
    bool is_i_found = false;
    for (int i = 1; i < argc; ++i) {
      std::string tmp = argv[i];
      if (tmp == "-i") {
        fname_start = i + 1;
        is_i_found  = true;
      } else if ((tmp.front() == '-' || tmp.front() == 'C' || tmp.front() == 'S' || tmp.front() == 'Q')
                 && is_i_found) {
        if (tmp[1] == ':') continue;  // for Windows
        fname_stop = i;
        is_i_found = false;
      }
    }
    // skip command itself
    for (int i = 1; i < fname_start; ++i) {
      args.emplace_back(argv[i]);
    }
    std::string fnames;
    for (int i = fname_start; i < fname_stop; ++i) {
      std::string tmp = argv[i];
      fnames += tmp;
    }
    args.emplace_back(fnames);
    for (int i = fname_stop; i < argc; ++i) {
      args.emplace_back(argv[i]);
    }

    get_help(argc, argv);
    ifnames         = get_infile();
    ofname          = get_outfile();
    num_threads     = get_num_threads();
    num_iteration   = get_num_iteration();
    jph_color_space = get_jph_color_space();
    target_rates    = get_rate();
    line_based      = true;

    for (auto &arg : args) {
      char &c = arg.front();
      if (c == '-') {
        std::string optname = arg.substr(1);
        if (optname != "i" && optname != "o" && optname != "num_threads" && optname != "jph_color_space"
            && optname != "iter" && optname != "rate") {
          printf("ERROR: unknown option %s\n", arg.c_str());
          exit(EXIT_FAILURE);
        }
      }
      size_t pos0, pos1;
      std::string param, val;
      std::string subparam;
      element_siz_local tmpsiz;
      if (c == 'S') {
        pos0  = arg.find_first_of('=');
        param = arg.substr(1, pos0 - 1);
        if (param == "tiles") {
          get_coordinate(param, arg, tilesize);
        } else if (param == "origin") {
          get_coordinate(param, arg, origin);
        } else if (param == "tile_origin") {
          get_coordinate(param, arg, tile_origin);
        } else {
          printf("ERROR: unknown parameter S%s\n", param.c_str());
          exit(EXIT_FAILURE);
        }
      } else if (c == 'C') {
        pos0  = arg.find_first_of('=');
        param = arg.substr(1, pos0 - 1);
        if (param == "reversible") {
          get_yn(param, arg, transformation);
          reversible_given = true;
        } else if (param == "kernel") {
          const std::string val = arg.substr(arg.find_first_of('=') + 1);
          if (val == "irrev97") {
            kernel = 0;
          } else if (val == "rev53") {
            kernel = 1;
          } else if (val == "irrev53") {
            kernel = 2;
          } else {
            printf("ERROR: unknown Ckernel '%s' (use irrev97|rev53|irrev53)\n", val.c_str());
            exit(EXIT_FAILURE);
          }
        } else if (param == "dfs") {
          // Comma-separated directions, finest level first.
          const std::string val = arg.substr(arg.find_first_of('=') + 1);
          dfs_levels.clear();
          size_t pos = 0;
          while (true) {
            const size_t comma      = val.find(',', pos);
            const std::string token = val.substr(pos, (comma == std::string::npos) ? comma : comma - pos);
            if (token == "B" || token == "b") {
              dfs_levels.push_back(1);
            } else if (token == "H" || token == "h") {
              dfs_levels.push_back(2);
            } else if (token == "V" || token == "v") {
              dfs_levels.push_back(3);
            } else {
              printf("ERROR: unknown Cdfs entry '%s' (use B or H, comma-separated)\n", token.c_str());
              exit(EXIT_FAILURE);
            }
            if (dfs_levels.size() > 32) {
              printf("ERROR: Cdfs takes at most 32 levels.\n");
              exit(EXIT_FAILURE);
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
          }
        } else if (param == "ycc") {
          get_yn(param, arg, use_ycc);
        } else if (param == "levels") {
          dwt_levels = static_cast<uint8_t>(get_numerical_param(c, param, arg, 0, 32));
        } else if (param == "blk") {
          get_coordinate(param, arg, cblksize);
          if ((popcount_local(cblksize.y) > 1) || (popcount_local(cblksize.x) > 1)) {
            printf("ERROR: code block size must be power of two.\n");
            exit(EXIT_FAILURE);
          }
          if (cblksize.x < 4 || cblksize.y < 4) {
            printf("ERROR: code block size must be greater than four\n");
            exit(EXIT_FAILURE);
          }
          if (cblksize.x * cblksize.y > 4096) {
            printf("ERROR: code block area must be less than or equal to 4096.\n");
            exit(EXIT_FAILURE);
          }
          cblksize.x = static_cast<uint32_t>(log2i32(static_cast<int32_t>(cblksize.x)) - 2);
          cblksize.y = static_cast<uint32_t>(log2i32(static_cast<int32_t>(cblksize.y)) - 2);
        } else if (param == "precincts") {
          max_precincts = false;
          pos0          = arg.find_first_of('=');
          if (pos0 == std::string::npos) {
            printf("ERROR: Cprecincts needs at least one precinct size {height,width}\n");
            exit(EXIT_FAILURE);
          }
          pos0 = arg.find_first_of('{');
          if (pos0 == std::string::npos) {
            printf("ERROR: Cprecincts needs at least one precinct size {height,width}\n");
            exit(EXIT_FAILURE);
          }
          while (pos0 != std::string::npos) {
            pos1 = arg.find(std::string("}"), pos0);
            if (pos1 == std::string::npos) {
              printf("ERROR: Cprecincts needs at least one precinct size {height,width}\n");
              exit(EXIT_FAILURE);
            }
            subparam = arg.substr(pos0 + 1, pos1 - pos0 - 1);
            pos0     = subparam.find_first_of(',');
            // 1 to 2^15 (a precinct size exponent has four bits)
            tmpsiz.y =
                static_cast<uint32_t>(parse_integer(subparam.substr(0, pos0), 1, 32768, "Cprecincts"));
            tmpsiz.x = static_cast<uint32_t>(parse_integer(
                subparam.substr(pos0 == std::string::npos ? 0 : pos0 + 1), 1, 32768, "Cprecincts"));
            if ((popcount_local(tmpsiz.y) > 1) || (popcount_local(tmpsiz.x) > 1)) {
              printf("ERROR: precinct size must be power of two.\n");
              exit(EXIT_FAILURE);
            }
            prctsize.emplace_back(log2i32(static_cast<int32_t>(tmpsiz.x)),
                                  log2i32(static_cast<int32_t>(tmpsiz.y)));
            pos0 = arg.find(std::string("{"), pos1);
          }
        } else if (param == "order") {
          pos0 = arg.find_first_of('=');
          if (pos0 == std::string::npos) {
            printf("ERROR: Corder needs progression order =(LRCP, RLCP, RPCL, PCRL, CPRL, PRCL)\n");
            exit(EXIT_FAILURE);
          }
          val = arg.substr(pos0 + 1);
          if (val == "LRCP") {
            Porder = 0;
          } else if (val == "RLCP") {
            Porder = 1;
          } else if (val == "RPCL") {
            Porder = 2;
          } else if (val == "PCRL") {
            Porder = 3;
          } else if (val == "CPRL") {
            Porder = 4;
          } else if (val == "PRCL") {
            // ISO/IEC 15444-2 (Part 2) position-resolution level-component-layer progression.
            Porder = 5;
          } else {
            printf("ERROR: unknown progression order %s\n", val.c_str());
            exit(EXIT_FAILURE);
          }
        } else if (param == "ht_refine") {
          const std::string val = arg.substr(arg.find_first_of('=') + 1);
          char *end             = nullptr;
          const long n          = strtol(val.c_str(), &end, 10);
          if (val.empty() || *end != '\0' || n < 0 || n > 30) {
            printf("ERROR: Cht_refine takes a number of bit-planes from 0 to 30.\n");
            exit(EXIT_FAILURE);
          }
          ht_refine = static_cast<uint8_t>(n);
        } else if (param == "use_sop") {
          get_bool(param, arg, use_sop);
        } else if (param == "use_eph") {
          get_bool(param, arg, use_eph);
        } else if (param == "modes") {
          // "0", or flags joined by '|': HT and the code-block mode switches.
          std::string val = arg.substr(arg.find_first_of('=') + 1);
          cblk_modes      = 0;
          if (val != "0") {
            size_t pos = 0;
            while (true) {
              const size_t bar = val.find('|', pos);
              const std::string token =
                  val.substr(pos, bar == std::string::npos ? std::string::npos : bar - pos);
              if (token == "HT") {
                cblk_modes |= 0x40;
              } else if (token == "BYPASS") {
                cblk_modes |= 0x01;
              } else if (token == "RESET") {
                cblk_modes |= 0x02;
              } else if (token == "RESTART") {
                cblk_modes |= 0x04;
              } else if (token == "CAUSAL") {
                cblk_modes |= 0x08;
              } else if (token == "ERTERM") {
                cblk_modes |= 0x10;
              } else if (token == "SEGMARK") {
                cblk_modes |= 0x20;
              } else {
                printf(
                    "ERROR: unknown Cmodes flag '%s'; use 0, or HT, BYPASS, RESET, RESTART, CAUSAL, "
                    "ERTERM, "
                    "SEGMARK joined by '|'.\n",
                    token.c_str());
                exit(EXIT_FAILURE);
              }
              if (bar == std::string::npos) break;
              pos = bar + 1;
            }
          }
          if ((cblk_modes & 0x40) && (cblk_modes & ~0x48)) {
            printf("ERROR: CAUSAL is the only Cmodes flag that can be combined with HT.\n");
            exit(EXIT_FAILURE);
          }
        } else {
          printf("ERROR: unknown parameter C%s\n", param.c_str());
          exit(EXIT_FAILURE);
        }
      } else if (c == 'Q') {
        pos0  = arg.find_first_of('=');
        param = arg.substr(1, pos0 - 1);
        if (param == "step") {
          base_step_size = get_numerical_param(c, param, arg, 0.0, 2.0);
        } else if (param == "guard") {
          num_guard = static_cast<uint8_t>(get_numerical_param(c, param, arg, 0, 7));
        } else if (param == "derived") {
          get_bool(param, arg, qderived);
        } else if (param == "factor") {
          qfactor = static_cast<uint8_t>(get_numerical_param(c, param, arg, 0, 100));
        } else if (param == "csf") {
          // EXPERIMENTAL: analytic visual weighting model for the Qfactor path.
          std::string val = arg.substr(arg.find_first_of('=') + 1);
          if (val == "legacy") {
            csf_model = 0;
          } else if (val == "mannos") {
            csf_model = 1;
          } else if (val == "daly") {
            csf_model = 2;
          } else {
            printf("ERROR: unknown Qcsf model '%s' (use legacy|mannos|daly)\n", val.c_str());
            exit(EXIT_FAILURE);
          }
        } else if (param == "ppd") {
          csf_ppd = get_numerical_param(c, param, arg, 1.0, 100000.0);
        } else if (param == "zoom") {
          csf_zoom = get_numerical_param(c, param, arg, 0.01, 1000.0);
        } else if (param == "ctype") {
          // EXPERIMENTAL: comma-separated per-component role hints for analytic
          // weighting of sub-sampled (no-MCT) input, e.g. Qctype=Y,Cb,Cr.
          std::string val = arg.substr(arg.find_first_of('=') + 1);
          size_t idx = 0, pos = 0;
          while (idx < 3 && pos <= val.size()) {
            size_t comma      = val.find(',', pos);
            std::string token = val.substr(pos, (comma == std::string::npos) ? comma : comma - pos);
            if (token == "Y" || token == "y") {
              csf_ctype[idx] = 1;
            } else if (token == "Cb" || token == "cb" || token == "CB") {
              csf_ctype[idx] = 2;
            } else if (token == "Cr" || token == "cr" || token == "CR") {
              csf_ctype[idx] = 3;
            } else if (token == "generic" || token == "-") {
              csf_ctype[idx] = 0;
            } else {
              printf("ERROR: unknown Qctype entry '%s' (use Y|Cb|Cr|generic)\n", token.c_str());
              exit(EXIT_FAILURE);
            }
            ++idx;
            if (comma == std::string::npos) break;
            pos = comma + 1;
          }
        } else if (param == "chromacsf") {
          // EXPERIMENTAL: chroma CSF shape selection (A/B vs the frequency mapping).
          std::string val = arg.substr(arg.find_first_of('=') + 1);
          if (val == "chroma") {
            csf_chroma_reuse_luma = false;
          } else if (val == "luma") {
            csf_chroma_reuse_luma = true;
          } else {
            printf("ERROR: unknown Qchromacsf value '%s' (use chroma|luma)\n", val.c_str());
            exit(EXIT_FAILURE);
          }
        } else if (param == "weights") {
          std::string val = arg.substr(arg.find_first_of('=') + 1);
          if (val == "visual") {
            qweights = 0;
          } else if (val == "flat") {
            qweights = 1;
          } else {
            printf("ERROR: unknown Qweights value '%s' (use visual|flat)\n", val.c_str());
            exit(EXIT_FAILURE);
          }
        } else if (param == "scale") {
          // Precision scaling of the Qfactor.
          std::string val = arg.substr(arg.find_first_of('=') + 1);
          if (val == "guideline") {
            qscale = 0;
          } else if (val == "bits") {
            qscale = 1;
          } else {
            printf("ERROR: unknown Qscale value '%s' (use guideline|bits)\n", val.c_str());
            exit(EXIT_FAILURE);
          }
        } else {
          printf("ERROR: unknown parameter Q%s\n", param.c_str());
          exit(EXIT_FAILURE);
        }
      } else {
      }
    }
    // Ckernel names the wavelet; with Creversible as well, the two shall agree.
    if (kernel >= 0) {
      if (reversible_given && (transformation == 1) != (kernel == 1)) {
        printf("ERROR: Ckernel=%s contradicts Creversible=%s.\n",
               kernel == 0 ? "irrev97" : (kernel == 1 ? "rev53" : "irrev53"),
               transformation ? "yes" : "no");
        exit(EXIT_FAILURE);
      }
      transformation = static_cast<uint8_t>(kernel);
    }
  }

  void get_help(int argc, char *argv[]) {
    auto p = std::find(args.begin(), args.end(), "-h");
    if (p == args.end() && argc > 1) {
      return;
    }
    print_help(argv[0]);
    exit(EXIT_SUCCESS);
  }

  OPENHTJ2K_NODISCARD element_siz_local get_origin() const { return origin; }
  OPENHTJ2K_NODISCARD element_siz_local get_tile_origin() const { return tile_origin; }
  OPENHTJ2K_NODISCARD uint8_t get_transformation() const { return transformation; }
  OPENHTJ2K_NODISCARD const std::vector<uint8_t> &get_dfs_levels() const { return dfs_levels; }
  OPENHTJ2K_NODISCARD uint8_t get_ycc() const { return use_ycc; }
  OPENHTJ2K_NODISCARD uint8_t get_dwt_levels() const { return dwt_levels; }
  element_siz_local get_cblk_size() { return cblksize; }
  OPENHTJ2K_NODISCARD bool is_max_precincts() const { return max_precincts; }
  std::vector<element_siz_local> get_prct_size() { return prctsize; }
  element_siz_local get_tile_size() { return tilesize; }
  OPENHTJ2K_NODISCARD uint8_t get_progression() const { return Porder; }
  OPENHTJ2K_NODISCARD bool is_use_sop() const { return use_sop; }
  OPENHTJ2K_NODISCARD bool is_use_eph() const { return use_eph; }
  OPENHTJ2K_NODISCARD uint8_t get_cblk_modes() const { return cblk_modes; }
  OPENHTJ2K_NODISCARD double get_basestep_size() const { return base_step_size; }
  OPENHTJ2K_NODISCARD uint8_t get_num_guard() const { return num_guard; }
  OPENHTJ2K_NODISCARD bool is_derived() const { return qderived; }
  OPENHTJ2K_NODISCARD uint8_t get_qfactor() const { return qfactor; }
  OPENHTJ2K_NODISCARD uint8_t get_ht_refine() const { return ht_refine; }
  // The codestream's target rate (the highest layer's), 0 for none.
  OPENHTJ2K_NODISCARD double get_target_rate() const {
    return target_rates.empty() ? 0.0 : target_rates.back();
  }
  // One target rate per quality layer, increasing (empty for none).
  OPENHTJ2K_NODISCARD const std::vector<double> &get_target_rates() const { return target_rates; }
  OPENHTJ2K_NODISCARD uint8_t get_csf_model() const { return csf_model; }
  OPENHTJ2K_NODISCARD double get_csf_ppd() const { return csf_ppd; }
  OPENHTJ2K_NODISCARD double get_csf_zoom() const { return csf_zoom; }
  OPENHTJ2K_NODISCARD uint8_t get_csf_ctype(size_t c) const { return (c < 3) ? csf_ctype[c] : 0; }
  OPENHTJ2K_NODISCARD bool get_csf_chroma_reuse_luma() const { return csf_chroma_reuse_luma; }
  OPENHTJ2K_NODISCARD uint8_t get_qweights() const { return qweights; }
  OPENHTJ2K_NODISCARD uint8_t get_qscale() const { return qscale; }
};
