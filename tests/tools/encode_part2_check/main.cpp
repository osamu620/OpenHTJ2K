// encode_part2_check: the encoder's ISO/IEC 15444-2 (Part 2) options, an arbitrary decomposition
// (openhtj2k_encoder::set_decomposition(), a DFS marker, Annex F) and the irreversible 5/3
// (cod_params::transformation 2, an ATK marker, Table G.4).
//
// For decomposition shapes of levels in both directions (B) followed by horizontal-only ones
// (H), every wavelet (reversible 5/3, 9/7, irreversible 5/3), both block coders, one and three
// components (4:4:4 with and without the colour transform, and 4:2:2), odd sizes, an image offset
// and tiles, the tool encodes through both entry points (invoke_line_based() and
// invoke_line_based_stream()), requires byte-identical codestreams, and decodes them:
// reversible encodes must reproduce the input exactly, irreversible ones within a few code
// values.  It reads the main header and checks the markers against values worked out here from
// the tables of ISO/IEC 15444-2, not from any encoder's output:
//   - Rsiz: bit 15 (Part 2), bit 5 (arbitrary decomposition styles) with a DFS marker, bit 7
//     (whole-sample symmetric kernels) with the ATK marker, bit 14 with the CAP marker of HT;
//   - DFS (Table A.25): Sdfs 1, Idfs = the number of levels, two bits a level, finest first,
//     from the most significant bit (1 both directions, 2 horizontal);
//   - ATK (Table A.28, Figure A.5): index 2, 32-bit float coefficients, whole-sample symmetric
//     filter category and extension, irreversible, minit 0, K = 1, two lifting steps of one
//     coefficient each, 1/4 then -1/2 (alpha_1 then alpha_0 of Table G.4);
//   - COD: the transformation byte (0, 1, or the ATK index 2);
//   - COC: with a DFS marker, one for each component, SPcoc[0] = 0x81 (DFS index 1, Table
//     A.9bis) and the same transformation byte; none without;
//   - QCD: one step size for each sub-band of the structure (1 for LL, 3 for a level in both
//     directions, 1 for a horizontal one);
//   - CAP (HT only): Ccap15 bit 5 set for an irreversible wavelet (HTIRV).
// Then: a decomposition of levels in both directions only, empty or not, writes the same bytes
// as none; and the encoder refuses vertical levels, levels in both directions after horizontal
// ones, more entries than levels, a decomposition without levels, unknown values, Qfactor,
// derived quantization, a target size and the JP2 file format with these options, and a
// transformation of 3.  Both entry points must throw.
//
// Usage: encode_part2_check [-v]
// Exits 0 when every case passes.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>
#include "decoder.hpp"
#include "encoder.hpp"

namespace {

constexpr uint8_t NO_QFACTOR = 0xFF;

struct Image {
  uint32_t width, height;
  uint32_t ox, oy;  // image offset on the reference grid
  uint32_t tw, th;  // tile size, 0 for one tile
  uint16_t nc;
  uint8_t sub_x;  // XRsiz of components 1 and 2 (2: 4:2:2)
  uint8_t mct;
  uint8_t depth;
};

struct Options {
  std::vector<uint8_t> dirs;  // set_decomposition(); empty: not called
  bool call_set = true;       // false: set_decomposition() is not called at all
  uint8_t levels;
  uint8_t transformation;
  bool part1;  // the Part 1 block coder instead of HT
  uint8_t qfactor   = NO_QFACTOR;
  bool derived      = false;
  uint64_t target   = 0;
  int format        = -1;  // set_file_format() argument, -1 for none
  uint8_t blkwidth  = 4;   // log2 - 2
  uint8_t blkheight = 4;
  double step       = 1.0;  // the base step size in units of 2^-depth
};

uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

uint32_t comp_width(const Image &im, uint16_t c) {
  const uint32_t s = (c == 0) ? 1 : im.sub_x;
  return ceil_div(im.width + im.ox, s) - ceil_div(im.ox, s);
}
uint32_t comp_height(const Image &im) { return im.height; }

// white: uniform white noise over the sample range instead of a ramp with a little noise.
std::vector<std::vector<int32_t>> make_planes(const Image &im, bool white = false) {
  std::vector<std::vector<int32_t>> planes(im.nc);
  const int32_t span = 1 << im.depth;
  uint32_t s         = 2463534242u;
  for (uint16_t c = 0; c < im.nc; ++c) {
    const uint32_t w = comp_width(im, c), h = comp_height(im);
    planes[c].resize(static_cast<size_t>(w) * h);
    for (uint32_t y = 0; y < h; ++y) {
      for (uint32_t x = 0; x < w; ++x) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        // a smooth ramp plus a little noise, inside the sample range
        int32_t v = static_cast<int32_t>(((3 * x + 2 * y + 37 * c) * 5u) % static_cast<uint32_t>(span))
                    + static_cast<int32_t>(s % 9u) - 4;
        if (white) v = static_cast<int32_t>((s >> 8) % static_cast<uint32_t>(span));
        if (v < 0) v = 0;
        if (v >= span) v = span - 1;
        planes[c][static_cast<size_t>(y) * w + x] = v;
      }
    }
  }
  return planes;
}

std::vector<uint8_t> encode(const Image &im, const Options &o, const std::vector<std::vector<int32_t>> &src,
                            bool streaming) {
  open_htj2k::siz_params siz;
  siz.Rsiz   = 0;
  siz.Xsiz   = im.width + im.ox;
  siz.Ysiz   = im.height + im.oy;
  siz.XOsiz  = im.ox;
  siz.YOsiz  = im.oy;
  siz.XTsiz  = im.tw ? im.tw : im.width + im.ox;
  siz.YTsiz  = im.th ? im.th : im.height + im.oy;
  siz.XTOsiz = 0;
  siz.YTOsiz = 0;
  siz.Csiz   = im.nc;
  for (uint16_t c = 0; c < im.nc; ++c) {
    siz.Ssiz.push_back(static_cast<uint8_t>(im.depth - 1));
    siz.XRsiz.push_back(c == 0 ? 1 : im.sub_x);
    siz.YRsiz.push_back(1);
  }
  open_htj2k::cod_params cod;
  cod.blkwidth          = o.blkwidth;
  cod.blkheight         = o.blkheight;
  cod.is_max_precincts  = true;
  cod.use_SOP           = false;
  cod.use_EPH           = false;
  cod.progression_order = 0;
  cod.number_of_layers  = 1;
  cod.use_color_trafo   = im.mct;
  cod.dwt_levels        = o.levels;
  cod.codeblock_style   = o.part1 ? 0x00 : 0x40;
  cod.transformation    = o.transformation;
  open_htj2k::qcd_params qcd;
  qcd.is_derived          = o.derived;
  qcd.number_of_guardbits = 1;
  qcd.base_step           = o.step / static_cast<double>(1 << im.depth);

  std::vector<std::vector<int32_t>> planes = src;
  std::vector<int32_t *> input;
  if (!streaming) {
    for (auto &p : planes) input.push_back(p.data());
  }
  std::vector<uint8_t> out;
  open_htj2k::openhtj2k_encoder enc("", input, siz, cod, qcd, o.qfactor, false, 0, 1);
  enc.set_output_buffer(out);
  if (o.call_set) enc.set_decomposition(o.dirs);
  if (o.target) enc.set_target_size(o.target);
  if (o.format >= 0) enc.set_file_format(static_cast<open_htj2k::file_format>(o.format));
  if (streaming) {
    enc.invoke_line_based_stream([&planes, &im](uint32_t y, int32_t **rows, uint16_t nc) {
      for (uint16_t c = 0; c < nc; ++c) {
        const uint32_t w = comp_width(im, c);
        memcpy(rows[c], planes[c].data() + static_cast<size_t>(y) * w, sizeof(int32_t) * w);
      }
    });
  } else {
    enc.invoke_line_based();
  }
  return out;
}

// Largest absolute sample error after decoding, or -1 on a shape mismatch.
long max_error(const Image &im, const std::vector<uint8_t> &j2c,
               const std::vector<std::vector<int32_t>> &ref) {
  open_htj2k::openhtj2k_decoder dec(j2c.data(), j2c.size(), 0, 1);
  std::vector<int32_t *> buf;
  std::vector<uint32_t> w, h;
  std::vector<uint8_t> depth;
  std::vector<bool> is_signed;
  dec.parse();
  dec.invoke_line_based(buf, w, h, depth, is_signed);
  long worst = (buf.size() == im.nc) ? 0 : -1;
  for (size_t c = 0; worst >= 0 && c < buf.size(); ++c) {
    if (w[c] != comp_width(im, static_cast<uint16_t>(c)) || h[c] != comp_height(im)) {
      worst = -1;
      break;
    }
    for (size_t i = 0; i < ref[c].size(); ++i) {
      const long d = std::labs(static_cast<long>(buf[c][i]) - static_cast<long>(ref[c][i]));
      if (d > worst) worst = d;
    }
  }
  for (auto p : buf) delete[] p;
  return worst;
}

// Mean squared error of the decoded component 0.
double mse0(const std::vector<uint8_t> &j2c, const std::vector<std::vector<int32_t>> &ref) {
  open_htj2k::openhtj2k_decoder dec(j2c.data(), j2c.size(), 0, 1);
  std::vector<int32_t *> buf;
  std::vector<uint32_t> w, h;
  std::vector<uint8_t> depth;
  std::vector<bool> is_signed;
  dec.parse();
  dec.invoke_line_based(buf, w, h, depth, is_signed);
  double sum = 0.0;
  for (size_t i = 0; i < ref[0].size(); ++i) {
    const double d = static_cast<double>(buf[0][i]) - static_cast<double>(ref[0][i]);
    sum += d * d;
  }
  for (auto p : buf) delete[] p;
  return sum / static_cast<double>(ref[0].size());
}

// The marker segments of the main header, from SIZ up to the first SOT: code and body (the
// bytes after the length field).
struct Segment {
  uint16_t code;
  std::vector<uint8_t> body;
};
bool main_header(const std::vector<uint8_t> &j2c, std::vector<Segment> &segs) {
  if (j2c.size() < 4 || j2c[0] != 0xFF || j2c[1] != 0x4F) return false;
  size_t p = 2;
  while (p + 4 <= j2c.size()) {
    const uint16_t code = static_cast<uint16_t>((j2c[p] << 8) | j2c[p + 1]);
    if (code == 0xFF90) return true;
    const uint16_t len = static_cast<uint16_t>((j2c[p + 2] << 8) | j2c[p + 3]);
    if (len < 2 || p + 2 + len > j2c.size()) return false;
    segs.push_back(
        Segment{code, std::vector<uint8_t>(j2c.begin() + static_cast<std::ptrdiff_t>(p + 4),
                                           j2c.begin() + static_cast<std::ptrdiff_t>(p + 2 + len))});
    p += 2 + len;
  }
  return false;
}

void put_float(std::vector<uint8_t> &v, float f) {
  uint32_t bits;
  memcpy(&bits, &f, sizeof(bits));
  for (int s = 24; s >= 0; s -= 8) v.push_back(static_cast<uint8_t>(bits >> s));
}

std::string hex(const std::vector<uint8_t> &v) {
  std::string s;
  char b[4];
  for (uint8_t x : v) {
    snprintf(b, sizeof(b), "%02X ", x);
    s += b;
  }
  return s;
}

// The direction of each level, finest first: the listed ones, the last repeated (F.2.5).
std::vector<uint8_t> expand(const Options &o) {
  std::vector<uint8_t> d;
  for (uint8_t l = 0; l < o.levels; ++l)
    d.push_back(o.dirs.empty() ? 1 : o.dirs[std::min<size_t>(l, o.dirs.size() - 1)]);
  return d;
}

// Checks the main-header markers; returns an error message, empty if none.
std::string check_markers(const Image &im, const Options &o, const std::vector<uint8_t> &j2c) {
  std::vector<Segment> segs;
  if (!main_header(j2c, segs)) return "malformed main header";
  const std::vector<uint8_t> dirs = expand(o);
  bool has_h                      = false;
  for (uint8_t d : dirs) has_h = has_h || d == 2;
  const bool atk = (o.transformation == 2);

  // Rsiz (ISO/IEC 15444-2, Table A.2)
  uint16_t rsiz = 0;
  if (has_h) rsiz |= 0x8000 | 0x0020;
  if (atk) rsiz |= 0x8000 | 0x0080;
  if (!o.part1) rsiz |= 0x4000;
  const uint16_t got_rsiz = static_cast<uint16_t>((segs[0].body[0] << 8) | segs[0].body[1]);
  if (segs[0].code != 0xFF51 || got_rsiz != rsiz) {
    char b[96];
    snprintf(b, sizeof(b), "Rsiz 0x%04X, expected 0x%04X", got_rsiz, rsiz);
    return b;
  }

  // DFS (Table A.25)
  std::vector<uint8_t> dfs = {0x00, 0x01, o.levels};
  for (size_t i = 0; i < dirs.size(); i += 4) {
    uint8_t byte = 0;
    for (size_t j = 0; j < 4 && i + j < dirs.size(); ++j)
      byte = static_cast<uint8_t>(byte | (dirs[i + j] << (6 - 2 * j)));
    dfs.push_back(byte);
  }
  // ATK (Table A.28, Figure A.5): Satk = index 2 | Coeff_Typ 2 << 8 | WS << 11 | Exten WS << 14
  std::vector<uint8_t> atk_body = {static_cast<uint8_t>((2u << 8 | 1u << 11 | 1u << 14) >> 8), 0x02};
  put_float(atk_body, 1.0f);  // Katk
  atk_body.push_back(2);      // Natk
  atk_body.push_back(1);      // LCatk
  put_float(atk_body, 0.25f);
  atk_body.push_back(1);
  put_float(atk_body, -0.5f);

  size_t n_dfs = 0, n_atk = 0, n_coc = 0, n_qcd = 0;
  for (const Segment &s : segs) {
    if (s.code == 0xFF72) {
      ++n_dfs;
      if (s.body != dfs) return "DFS body " + hex(s.body) + ", expected " + hex(dfs);
    } else if (s.code == 0xFF79) {
      ++n_atk;
      if (s.body != atk_body) return "ATK body " + hex(s.body) + ", expected " + hex(atk_body);
    } else if (s.code == 0xFF52) {
      // Scod, SGcod (4 bytes), then NL, xcb, ycb, style, transformation
      if (s.body.size() < 10 || s.body[5] != o.levels || s.body[9] != o.transformation)
        return "COD body " + hex(s.body);
    } else if (s.code == 0xFF53) {
      // Ccoc (one byte: fewer than 257 components), Scoc, then SPcoc[0] and the transformation
      if (s.body.size() < 7 || s.body[0] != n_coc || s.body[2] != 0x81 || s.body[6] != o.transformation)
        return "COC body " + hex(s.body);
      ++n_coc;
    } else if (s.code == 0xFF5C) {
      ++n_qcd;
      size_t entries = 1;
      for (uint8_t d : dirs) entries += (d == 1) ? 3 : 1;
      const size_t bytes = (o.transformation == 1) ? 1 : 2;
      if (s.body.size() != 1 + bytes * entries || (s.body[0] & 0x1F) != ((o.transformation == 1) ? 0 : 2))
        return "QCD body of " + std::to_string(s.body.size()) + " bytes, expected "
               + std::to_string(1 + bytes * entries);
    } else if (s.code == 0xFF50) {
      // Pcap (4 bytes) then Ccap15
      if (!o.part1 && s.body.size() >= 6) {
        const uint16_t ccap15 = static_cast<uint16_t>((s.body[4] << 8) | s.body[5]);
        if (((ccap15 >> 5) & 1) != (o.transformation != 1 ? 1 : 0)) return "Ccap15 bit 5 (HTIRV) wrong";
      }
    }
  }
  if (n_dfs != (has_h ? 1u : 0u)) return "DFS marker count " + std::to_string(n_dfs);
  if (n_atk != (atk ? 1u : 0u)) return "ATK marker count " + std::to_string(n_atk);
  if (n_coc != (has_h ? im.nc : 0u)) return "COC marker count " + std::to_string(n_coc);
  if (n_qcd != 1) return "QCD marker count " + std::to_string(n_qcd);
  return std::string();
}

}  // namespace

int main(int argc, char *argv[]) {
  const bool verbose = argc > 1 && strcmp(argv[1], "-v") == 0;
  int total = 0, failed = 0;
  auto report = [&](const std::string &what, const std::string &err) {
    ++total;
    if (!err.empty()) {
      ++failed;
      printf("FAIL %s: %s\n", what.c_str(), err.c_str());
    } else if (verbose) {
      printf("ok   %s\n", what.c_str());
    }
  };
  auto describe = [](const Image &im, const Options &o) {
    std::string d;
    for (uint8_t x : expand(o)) d += (x == 1) ? 'B' : (x == 2) ? 'H' : '?';
    char s[256];
    snprintf(s, sizeof(s), "%ux%u+%u,%u tiles %ux%u nc=%u%s%s %s %s %s", im.width, im.height, im.ox, im.oy,
             im.tw, im.th, im.nc, im.sub_x == 2 ? " 4:2:2" : "", im.mct ? " mct" : "", d.c_str(),
             o.transformation == 0   ? "irrev97"
             : o.transformation == 1 ? "rev53"
                                     : "irrev53",
             o.part1 ? "Part1" : "HT");
    return std::string(s);
  };

  // Round trips: both entry points, the markers, the decoded samples.
  const Image images[] = {
      {67, 45, 0, 0, 0, 0, 1, 1, 0, 8},    // odd size
      {64, 64, 0, 0, 0, 0, 3, 1, 1, 8},    // colour transform
      {61, 38, 0, 0, 0, 0, 3, 2, 0, 10},   // 4:2:2, odd luma width
      {91, 53, 5, 3, 0, 0, 3, 2, 0, 12},   // image offset
      {97, 70, 0, 0, 48, 40, 1, 1, 0, 8},  // tiles
      {130, 9, 0, 0, 0, 0, 1, 1, 0, 8},    // fewer rows than the code-block height
  };
  struct Shape {
    std::vector<uint8_t> dirs;
    uint8_t levels;
  };
  const Shape shapes[] = {
      {{1, 1, 2, 2, 2}, 5},    {{2}, 1}, {{2}, 3}, {{1, 2}, 2}, {{1, 2}, 4}, {{1, 1, 1, 2}, 4},
      {{1, 2, 2, 2, 2, 2}, 6},
  };
  for (const Image &im : images) {
    const auto planes = make_planes(im);
    for (const Shape &sh : shapes) {
      for (uint8_t xf = 0; xf < 3; ++xf) {
        for (int p1 = 0; p1 < 2; ++p1) {
          Options o;
          o.dirs           = sh.dirs;
          o.levels         = sh.levels;
          o.transformation = xf;
          o.part1          = p1 != 0;
          std::string err;
          try {
            const auto buffered = encode(im, o, planes, false);
            const auto stream   = encode(im, o, planes, true);
            const long e        = max_error(im, buffered, planes);
            const long tol      = (xf == 1) ? 0 : 8;
            if (buffered != stream)
              err = "buffered and streaming codestreams differ";
            else if (e < 0)
              err = "decoded shape does not match the input";
            else if (e > tol)
              err = "decoded samples off by " + std::to_string(e) + " (tolerance " + std::to_string(tol)
                    + ")";
            else
              err = check_markers(im, o, buffered);
          } catch (std::exception &ex) {
            err = std::string("exception: ") + ex.what();
          }
          report(describe(im, o), err);
        }
      }
    }
  }

  // The target use: 4:2:2, B,B,H,H,H, 512x8 code-blocks, the irreversible 5/3 and the 9/7.
  {
    const Image im    = {256, 64, 0, 0, 0, 0, 3, 2, 0, 10};
    const auto planes = make_planes(im);
    for (uint8_t xf = 0; xf < 3; xf += 2) {
      Options o;
      o.dirs           = {1, 1, 2, 2, 2};
      o.levels         = 5;
      o.transformation = xf;
      o.part1          = false;
      o.blkwidth       = 7;
      o.blkheight      = 1;
      std::string err;
      try {
        const auto buffered = encode(im, o, planes, false);
        const auto stream   = encode(im, o, planes, true);
        const long e        = max_error(im, buffered, planes);
        if (buffered != stream)
          err = "buffered and streaming codestreams differ";
        else if (e < 0 || e > 8)
          err = "decoded samples off by " + std::to_string(e);
        else
          err = check_markers(im, o, buffered);
      } catch (std::exception &ex) {
        err = std::string("exception: ") + ex.what();
      }
      report(describe(im, o) + " 512x8 blocks", err);
    }
  }

  // The step sizes: each sub-band's step is the base step over the square root of the energy
  // of its synthesis basis, so that every sub-band adds the same share of squared error per
  // sample.  On white noise at a step well below its spread, every coefficient is quantized
  // in the high-rate regime and the error is about step^2 / 12 whatever the decomposition and
  // wavelet: a DFS structure or the irreversible 5/3 must give the error of the dyadic 9/7
  // within 3%.  A wrong energy for a horizontal-only band moves it by more (a missing
  // vertical low-pass factor at B,B,H,H,H: about 14%).
  {
    const Image im    = {256, 256, 0, 0, 0, 0, 1, 1, 0, 8};
    const auto planes = make_planes(im, true);
    Options ref;
    ref.call_set       = false;
    ref.levels         = 5;
    ref.transformation = 0;
    ref.part1          = false;
    ref.step           = 4.0;
    double ref_mse     = 0.0;
    try {
      ref_mse = mse0(encode(im, ref, planes, true), planes);
    } catch (std::exception &ex) {
      report("white-noise reference", std::string("exception: ") + ex.what());
    }
    const Shape noise_shapes[] = {{{}, 5}, {{1, 1, 2, 2, 2}, 5}, {{2}, 5}, {{1, 2}, 5}, {{2}, 2}};
    for (uint8_t xf = 0; xf < 3; xf += 2) {
      for (const Shape &sh : noise_shapes) {
        if (xf == 0 && sh.dirs.empty()) continue;  // the reference itself
        Options o        = ref;
        o.call_set       = true;
        o.dirs           = sh.dirs;
        o.levels         = sh.levels;
        o.transformation = xf;
        std::string err;
        char b[128];
        try {
          const double m = mse0(encode(im, o, planes, true), planes);
          snprintf(b, sizeof(b), "MSE %.4f, %.2f%% off the dyadic 9/7's %.4f", m,
                   100.0 * (m / ref_mse - 1.0), ref_mse);
          if (!(ref_mse > 0.0) || std::fabs(m / ref_mse - 1.0) > 0.03) err = b;
        } catch (std::exception &ex) {
          err = std::string("exception: ") + ex.what();
        }
        report(std::string("step sizes on white noise ") + describe(im, o)
                   + (err.empty() ? ": " + std::string(b) : ""),
               err);
      }
    }
  }

  // Levels in both directions only, listed or not, are the dyadic decomposition: same bytes.
  {
    const Image im    = {67, 45, 0, 0, 0, 0, 3, 1, 1, 8};
    const auto planes = make_planes(im);
    for (uint8_t xf = 0; xf < 3; ++xf) {
      Options none;
      none.call_set       = false;
      none.levels         = 4;
      none.transformation = xf;
      none.part1          = false;
      Options empty = none, ones = none, short_ones = none;
      empty.call_set = ones.call_set = short_ones.call_set = true;
      ones.dirs                                            = {1, 1, 1, 1};
      short_ones.dirs                                      = {1};
      std::string err;
      try {
        const auto ref = encode(im, none, planes, true);
        if (encode(im, empty, planes, true) != ref || encode(im, ones, planes, true) != ref
            || encode(im, short_ones, planes, false) != ref)
          err = "a decomposition of levels in both directions changed the codestream";
        else
          err = check_markers(im, none, ref);
      } catch (std::exception &ex) {
        err = std::string("exception: ") + ex.what();
      }
      report(std::string("dyadic equivalence ") + describe(im, none), err);
    }
  }

  // Refusals: both entry points must throw.
  {
    const Image im    = {67, 45, 0, 0, 0, 0, 1, 1, 0, 8};
    const auto planes = make_planes(im);
    // expect: part of the message the refusal shall give.
    struct Refusal {
      const char *what;
      const char *expect;
      Options o;
    };
    std::vector<Refusal> refusals;
    auto add = [&refusals](const char *what, const char *expect, std::vector<uint8_t> dirs, uint8_t levels,
                           uint8_t xf) {
      Options o;
      o.dirs           = dirs;
      o.levels         = levels;
      o.transformation = xf;
      o.part1          = false;
      refusals.push_back(Refusal{what, expect, o});
      return &refusals.back().o;
    };
    add("a vertical level", "vertically only", {1, 3}, 2, 0);
    add("a level in both directions after a horizontal one", "after a horizontal-only level", {2, 1}, 2, 0);
    add("direction 0", "a DFS level is 1", {0}, 2, 0);
    add("direction 4", "a DFS level is 1", {4}, 2, 0);
    add("more entries than levels", "3 DFS levels were given for 2", {1, 2, 2}, 2, 1);
    add("a decomposition without levels", "1 DFS levels were given for 0", {2}, 0, 1);
    add("transformation 3", "transformation shall be", {}, 3, 3);
    add("DFS with Qfactor", "not Qfactor", {1, 2}, 2, 0)->qfactor                   = 90;
    add("the irreversible 5/3 with Qfactor", "not Qfactor", {}, 3, 2)->qfactor      = 90;
    add("DFS with derived quantization", "Qderived=no", {1, 2}, 2, 0)->derived      = true;
    add("DFS with a target size", "target size", {1, 2}, 2, 0)->target              = 2000;
    add("the irreversible 5/3 with a target size", "target size", {}, 3, 2)->target = 2000;
    {
      Options *o = add("DFS in a JP2 file", "JP2", {1, 2}, 2, 1);
      o->part1   = true;
      o->format  = 2;
      o          = add("the irreversible 5/3 in a JP2 file", "JP2", {}, 2, 2);
      o->part1   = true;
      o->format  = 2;
    }
    for (const Refusal &r : refusals) {
      for (int streaming = 0; streaming < 2; ++streaming) {
        std::string err;
        try {
          encode(im, r.o, planes, streaming != 0);
          err = "accepted";
        } catch (std::exception &ex) {
          if (std::string(ex.what()).find(r.expect) == std::string::npos)
            err = std::string("refused with \"") + ex.what() + "\", expected \"" + r.expect + "\"";
        }
        report(std::string("refuses ") + r.what + (streaming ? " (streaming)" : " (buffered)"), err);
      }
    }
  }

  printf("%d of %d cases passed\n", total - failed, total);
  return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
