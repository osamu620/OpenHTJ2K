// Copyright (c) 2026, Osamu Watanabe
// All rights reserved.
//
// Licensed under the same BSD 3-Clause terms as the rest of OpenHTJ2K.

#include "decode_helpers.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <exception>

#include "cli.hpp"
#include "color_pipeline.hpp"
#include "decoder.hpp"
#include "frame_handler.hpp"
#include "frame_pipeline.hpp"
#include "gl_renderer.hpp"
#include "planar_shift.hpp"
#include "sample_scale.hpp"
#include "ycbcr_rgb.hpp"

namespace open_htj2k::rtp_recv {

bool select_coefficients_for_frame(const AssembledFrame& frame, const CliOptions& opts,
                                   const ycbcr_coefficients*& coeffs,
                                   bool& components_are_rgb) {
  coeffs             = nullptr;
  components_are_rgb = false;
  if (frame.has_meta && frame.s) {
    if (frame.mat == 0) {
      // Table 1 "identity" / RGB components: no YCbCr conversion.
      components_are_rgb = true;
    } else {
      coeffs = select_coefficients_from_mat(frame.mat, frame.range);
      if (coeffs == nullptr) {
        std::fprintf(stderr, "frame: unsupported MAT=%u (S=1); dropping\n",
                     static_cast<unsigned>(frame.mat));
        return false;
      }
    }
  } else {
    // S=0: use CLI fallback.  If neither fallback nor rgb mode is set, fail.
    if (opts.s0_label == "rgb") {
      components_are_rgb = true;
    } else if (opts.s0_fallback != nullptr) {
      coeffs = opts.s0_fallback;
    } else {
      std::fprintf(stderr,
                   "frame: Main Packet has S=0 and --colorspace not set; refusing to guess\n");
      return false;
    }
  }
  return true;
}

void log_coefficients_choice_once(const CliOptions& opts, const ycbcr_coefficients* coeffs,
                                  bool components_are_rgb,
                                  const ColorPipelineParams& pipeline) {
  if (components_are_rgb) {
    std::fprintf(stderr, "info: rendering RGB components directly\n");
  } else {
    std::fprintf(stderr, "info: YCbCr -> RGB via %s coefficients\n",
                 coeffs == opts.s0_fallback
                     ? opts.s0_label.c_str()
                     : (coeffs == &YCBCR_BT709_FULL     ? "bt709-full"
                        : coeffs == &YCBCR_BT709_NARROW ? "bt709-narrow"
                        : coeffs == &YCBCR_BT601_FULL   ? "bt601-full"
                        : coeffs == &YCBCR_BT601_NARROW ? "bt601-narrow"
                        : coeffs == &YCBCR_BT2020_FULL  ? "bt2020-full"
                        : coeffs == &YCBCR_BT2020_NARROW? "bt2020-narrow"
                                                        : "?"));
  }
  std::fprintf(stderr,
               "info: colour pipeline transfer=%s gamut=%s tonemap=%s display_encoding=%s\n",
               transfer_label(pipeline.transfer),
               gamut_matrix_label(pipeline.gamut_matrix),
               tonemap_label(pipeline.tonemap),
               display_encoding_label(pipeline.display_encoding));
}

ColorPipelineParams select_color_pipeline_for_frame(const AssembledFrame& frame,
                                                    const CliOptions&     opts) {
  ColorPipelineParams p;

  // Transfer.  Auto reads the Main Packet TRANS field per H.273 Table 3.
  if (opts.transfer == CliOptions::TransferMode::Gamma) {
    p.transfer = TRANSFER_GAMMA22;
  } else if (opts.transfer == CliOptions::TransferMode::Pq) {
    p.transfer = TRANSFER_PQ;
  } else if (opts.transfer == CliOptions::TransferMode::Hlg) {
    p.transfer = TRANSFER_HLG;
  } else {
    // Auto: use TRANS when S=1, else the CLI fallback.
    p.transfer = opts.transfer_fallback;
    if (frame.has_meta && frame.s) {
      switch (frame.trans) {
        case 1:  // BT.709 gamma
        case 6:  // BT.601
        case 14: // BT.2020 10-bit non-constant-luminance
        case 15: // BT.2020 12-bit non-constant-luminance
          p.transfer = TRANSFER_GAMMA22;
          break;
        case 16:  // SMPTE ST 2084 PQ
          p.transfer = TRANSFER_PQ;
          break;
        case 18:  // ARIB STD-B67 HLG
          p.transfer = TRANSFER_HLG;
          break;
        default:
          // Unknown TRANS: leave on the CLI fallback (default gamma2.2).
          break;
      }
    }
  }

  // Gamut matrix.  The source primaries come from PRIMS (S=1) or from
  // the CLI colourspace fallback; BT.2020 sources targeting a BT.709
  // display need the BT.2020 -> BT.709 matrix, anything else is identity.
  bool source_is_bt2020 = false;
  if (frame.has_meta && frame.s) {
    // H.273 Table 2: PRIMS=9 is BT.2020.
    if (frame.prims == 9) source_is_bt2020 = true;
  } else if (opts.s0_fallback == &YCBCR_BT2020_FULL
             || opts.s0_fallback == &YCBCR_BT2020_NARROW) {
    source_is_bt2020 = true;
  }
  const bool display_is_bt2020 =
      (opts.display_primaries == CliOptions::DisplayPrimaries::Bt2020);
  if (source_is_bt2020 && !display_is_bt2020) {
    p.gamut_matrix = kBt2020ToBt709;
  } else {
    p.gamut_matrix = kIdentityMatrix3;
  }

  // Display encoding: pure CLI pick.
  switch (opts.display_encoding) {
    case CliOptions::DisplayEncoding::Gamma22: p.display_encoding = DISPLAY_ENCODING_GAMMA22; break;
    case CliOptions::DisplayEncoding::Linear:  p.display_encoding = DISPLAY_ENCODING_LINEAR;  break;
    case CliOptions::DisplayEncoding::Srgb:
    default:                                   p.display_encoding = DISPLAY_ENCODING_SRGB;    break;
  }

  // Tone mapping.  The BT.2390 EETF only has absolute-luminance semantics
  // for PQ, so it engages exactly when the resolved transfer is PQ and the
  // CLI does not force the pre-v2 hard clip.  Gamma and HLG sources are
  // display-referred and keep the hard clip regardless of the CLI value.
  if (p.transfer == TRANSFER_PQ && opts.tonemap != CliOptions::TonemapMode::Clip) {
    p.tonemap = TONEMAP_BT2390;
    compute_bt2390_params(opts.source_peak_nits, p);
  } else {
    p.tonemap = TONEMAP_CLIP;
  }

  return p;
}

bool decode_to_rgb_buffer(open_htj2k::openhtj2k_decoder& decoder,
                          const ycbcr_coefficients* coeffs, bool components_are_rgb,
                          std::vector<uint8_t>& out_rgb, uint32_t& out_w, uint32_t& out_h) {
  uint8_t  depth0          = 0;
  uint32_t cb_stride_ratio = 1;
  uint32_t cr_stride_ratio = 1;
  uint32_t next_y0         = 0;  // next row of component 0 to write
  bool     dims_ok         = true;
  out_w                    = 0;
  out_h                    = 0;

  try {
    static thread_local std::vector<uint32_t> widths;
    static thread_local std::vector<uint32_t> heights;
    static thread_local std::vector<uint8_t>  depths;
    static thread_local std::vector<bool>     signeds;
    static thread_local std::vector<int32_t>  scaled[3];
    decoder.invoke_line_based_stream_reuse(
        [&](uint32_t y, int32_t* const* rows, uint16_t nc) {
          if (y == 0) {
            if (nc < 1) {
              dims_ok = false;
              return;
            }
            out_w  = widths[0];
            out_h  = heights[0];
            depth0 = depths[0];
            if (nc >= 3) {
              cb_stride_ratio = widths[0] / widths[1];
              cr_stride_ratio = widths[0] / widths[2];
              if (cb_stride_ratio == 0) cb_stride_ratio = 1;
              if (cr_stride_ratio == 0) cr_stride_ratio = 1;
            }
            out_rgb.assign(static_cast<size_t>(out_w) * out_h * 3, 0);
          }
          if (!dims_ok) return;
          // One RGB row per row of component 0 (an output row repeats it when another
          // component is subsampled less, see invoke_line_based_stream in decoder.hpp).
          const uint32_t y0 = decoder.get_stream_component_row(0, y);
          if (y0 == UINT32_MAX || y0 < next_y0) return;
          next_y0          = y0 + 1;
          uint8_t* out_row = out_rgb.data() + static_cast<size_t>(y0) * out_w * 3;
          // The conversions below take samples of 8 to 16 bits: the components of a stream
          // of fewer than 8 bits are scaled to 8 bits first.
          const int32_t* r0 = rows[0];
          const int32_t* r1 = nc >= 3 ? rows[1] : nullptr;
          const int32_t* r2 = nc >= 3 ? rows[2] : nullptr;
          uint8_t depth     = depth0;
          if (depth0 < 8) {
            const uint16_t n = nc >= 3 ? 3 : 1;
            for (uint16_t c = 0; c < n; ++c) {
              scaled[c].resize(widths[c]);
              scale_row_to_8bit(rows[c], scaled[c].data(), widths[c], depths[c]);
            }
            r0 = scaled[0].data();
            if (nc >= 3) {
              r1 = scaled[1].data();
              r2 = scaled[2].data();
            }
            depth = 8;
          }
          if (nc >= 3 && !components_are_rgb && coeffs != nullptr) {
            ycbcr_row_to_rgb8(r0, r1, r2, out_row, out_w, cb_stride_ratio, cr_stride_ratio, *coeffs, depth,
                              /*is_signed=*/signeds[0]);
          } else if (nc >= 3 && components_are_rgb) {
            rgb_row_to_rgb8(r0, r1, r2, out_row, out_w, depth);
          } else if (nc == 1) {
            // Grayscale: replicate Y into R/G/B.
            const int32_t shift  = plane_u8_shift(depth);
            const int32_t maxval = (1 << depth) - 1;
            for (uint32_t x = 0; x < out_w; ++x) {
              int32_t v = r0[x];
              if (v < 0) v = 0;
              if (v > maxval) v = maxval;
              const uint8_t v8   = static_cast<uint8_t>(shift > 0 ? (v >> shift) : v);
              out_row[3 * x + 0] = v8;
              out_row[3 * x + 1] = v8;
              out_row[3 * x + 2] = v8;
            }
          }
        },
        widths, heights, depths, signeds);
  } catch (std::exception& e) {
    std::fprintf(stderr, "decoder.invoke_line_based_stream failed: %s\n", e.what());
    return false;
  }

  return dims_ok && out_w > 0 && out_h > 0;
}

bool decode_to_planar_buffers(open_htj2k::openhtj2k_decoder& decoder, bool components_are_rgb,
                              DecodedFrame& df) {
  // Do NOT clear() the plane buffers here — that would deallocate their
  // memory and force a full re-alloc+memset on the next frame.  The size
  // check in the y==0 callback (below) skips assign() when dimensions are
  // unchanged, reusing the existing allocation.  Clear only the RGB buffer
  // (unused on the shader/planar path) and the non-active bit-depth path.
  df.rgb.clear();
  if (df.kind != (components_are_rgb ? DecodedFrame::PLANAR_RGB : DecodedFrame::PLANAR_YCBCR)) {
    // Kind changed (e.g. RGB↔YCbCr) — force re-init on the first row.
    df.plane_y.clear();
    df.plane_cb.clear();
    df.plane_cr.clear();
    df.plane_y_16.clear();
    df.plane_cb_16.clear();
    df.plane_cr_16.clear();
  }
  df.width         = 0;
  df.height        = 0;
  df.chroma_width  = 0;
  df.chroma_height = 0;
  df.bit_depth     = 0;
  df.kind          = components_are_rgb ? DecodedFrame::PLANAR_RGB : DecodedFrame::PLANAR_YCBCR;

  bool     dims_ok    = true;
  uint32_t luma_w     = 0;
  uint32_t luma_h     = 0;
  uint32_t chroma_w_0 = 0;
  uint32_t chroma_h_0 = 0;
  uint8_t  depth_y    = 0;
  uint8_t  depth_c    = 0;
  bool     use_16     = false;  // true when depth_y > 8 -> take the GL_R16 path

  try {
    // Reuse across frames to avoid per-frame heap allocation.  The decoder
    // clears and repopulates these on each invoke.
    static thread_local std::vector<uint32_t> widths;
    static thread_local std::vector<uint32_t> heights;
    static thread_local std::vector<uint8_t>  depths;
    static thread_local std::vector<bool>     signeds;
    decoder.invoke_line_based_stream_reuse(
        [&](uint32_t y, int32_t* const* rows, uint16_t nc) {
          if (y == 0) {
            if (nc < 1) {
              dims_ok = false;
              return;
            }
            luma_w  = widths[0];
            luma_h  = heights[0];
            depth_y = depths[0];
            if (nc >= 3) {
              chroma_w_0 = widths[1];
              chroma_h_0 = heights[1];
              depth_c    = depths[1];
              // 3 planes assumed equal chroma dims (422 / 420 / 444).
              if (widths.size() >= 3 && heights.size() >= 3) {
                if (widths[2] != chroma_w_0 || heights[2] != chroma_h_0) {
                  // Mismatched chroma planes (asymmetric subsampling).
                  // v3 day one doesn't handle this; dims_ok stays true
                  // but we force single-plane width/height so the
                  // upload still produces something sane.
                  chroma_w_0 = std::min(chroma_w_0, widths[2]);
                  chroma_h_0 = std::min(chroma_h_0, heights[2]);
                }
              }
            } else {
              // Grayscale: replicate Y into Cb/Cr with neutral chroma.
              chroma_w_0 = luma_w;
              chroma_h_0 = luma_h;
              depth_c    = depth_y;
            }
            df.width         = luma_w;
            df.height        = luma_h;
            df.chroma_width  = chroma_w_0;
            df.chroma_height = chroma_h_0;
            df.bit_depth     = depth_y;
            use_16           = (depth_y > 8);
            // First frame: allocate + fill.  Subsequent frames with identical
            // dimensions: skip the ~1 ms memset — the callback overwrites
            // every byte.  Dimension changes (e.g. resolution switch) still
            // trigger a full re-init.
            const size_t y_sz  = static_cast<size_t>(luma_w) * luma_h;
            const size_t c_sz  = static_cast<size_t>(chroma_w_0) * chroma_h_0;
            if (use_16) {
              const uint16_t neutral_c = components_are_rgb
                                             ? 0
                                             : static_cast<uint16_t>(1u << (depth_c - 1));
              if (df.plane_y_16.size() != y_sz) {
                df.plane_y_16.assign(y_sz, 0);
                df.plane_cb_16.assign(c_sz, neutral_c);
                df.plane_cr_16.assign(c_sz, neutral_c);
              }
            } else {
              if (df.plane_y.size() != y_sz) {
                df.plane_y.assign(y_sz, 0);
                df.plane_cb.assign(c_sz, components_are_rgb ? 0 : 128);
                df.plane_cr.assign(c_sz, components_are_rgb ? 0 : 128);
              }
            }
          }
          if (!dims_ok) return;

          const int32_t maxval_y = (1 << depth_y) - 1;

          // Each plane takes the row of its component at this output row (see
          // invoke_line_based_stream in decoder.hpp): the luma row is row y in the
          // common case; a subsampled component repeats its row over several output
          // rows, which rewrites it with the same samples.
          const uint32_t yl = decoder.get_stream_component_row(0, y);
          if (yl < luma_h) {
            if (use_16) {
              clamp_i32_plane_to_u16(rows[0], df.plane_y_16.data() + static_cast<size_t>(yl) * luma_w,
                                     luma_w, maxval_y);
            } else {
              const int32_t shift_y = plane_u8_shift(depth_y);
              shift_i32_plane_to_u8(rows[0], df.plane_y.data() + static_cast<size_t>(yl) * luma_w, luma_w,
                                    shift_y, maxval_y);
            }
          }

          // Chroma (or G/B for PLANAR_RGB): rows of components 1 and 2.
          if (nc >= 3) {
            const int32_t maxval_c = (1 << depth_c) - 1;
            const uint32_t ycb     = decoder.get_stream_component_row(1, y);
            const uint32_t ycr     = decoder.get_stream_component_row(2, y);
            if (use_16) {
              if (ycb < chroma_h_0) {
                clamp_i32_plane_to_u16(rows[1],
                                       df.plane_cb_16.data() + static_cast<size_t>(ycb) * chroma_w_0,
                                       chroma_w_0, maxval_c);
              }
              if (ycr < chroma_h_0) {
                clamp_i32_plane_to_u16(rows[2],
                                       df.plane_cr_16.data() + static_cast<size_t>(ycr) * chroma_w_0,
                                       chroma_w_0, maxval_c);
              }
            } else {
              const int32_t shift_c = plane_u8_shift(depth_c);
              if (ycb < chroma_h_0) {
                shift_i32_plane_to_u8(rows[1], df.plane_cb.data() + static_cast<size_t>(ycb) * chroma_w_0,
                                      chroma_w_0, shift_c, maxval_c);
              }
              if (ycr < chroma_h_0) {
                shift_i32_plane_to_u8(rows[2], df.plane_cr.data() + static_cast<size_t>(ycr) * chroma_w_0,
                                      chroma_w_0, shift_c, maxval_c);
              }
            }
          }
        },
        widths, heights, depths, signeds);
  } catch (std::exception& e) {
    std::fprintf(stderr, "decoder.invoke_line_based_stream failed: %s\n", e.what());
    return false;
  }

  return dims_ok && df.width > 0 && df.height > 0;
}

bool decode_to_planar_buffers_direct(open_htj2k::openhtj2k_decoder& decoder,
                                     bool components_are_rgb, DecodedFrame& df) {
  df.rgb.clear();
  if (df.kind != (components_are_rgb ? DecodedFrame::PLANAR_RGB : DecodedFrame::PLANAR_YCBCR)) {
    df.plane_y.clear();
    df.plane_cb.clear();
    df.plane_cr.clear();
    df.plane_y_16.clear();
    df.plane_cb_16.clear();
    df.plane_cr_16.clear();
  }
  df.width         = 0;
  df.height        = 0;
  df.chroma_width  = 0;
  df.chroma_height = 0;
  df.bit_depth     = 0;
  df.kind          = components_are_rgb ? DecodedFrame::PLANAR_RGB : DecodedFrame::PLANAR_YCBCR;

  // Query component metadata via a lightweight pre-decode call.
  static thread_local std::vector<uint32_t> widths;
  static thread_local std::vector<uint32_t> heights;
  static thread_local std::vector<uint8_t>  depths;
  static thread_local std::vector<bool>     signeds;
  widths.clear();
  heights.clear();
  depths.clear();
  signeds.clear();

  // Peek at component info — invoke_line_based_direct populates these
  // before doing any decode work.
  const uint16_t nc = decoder.get_num_component();
  if (nc < 1) return false;
  for (uint16_t c = 0; c < nc; ++c) {
    widths.push_back(decoder.get_component_width(c));
    heights.push_back(decoder.get_component_height(c));
    depths.push_back(decoder.get_component_depth(c));
    signeds.push_back(decoder.get_component_signedness(c));
  }
  // The planes hold up to 16 bits; the shifts below are by the bit depth (up to 38).
  for (uint16_t c = 0; c < nc && c < 3; ++c) {
    if (depths[c] > 16) return false;
  }

  const uint32_t luma_w  = widths[0];
  const uint32_t luma_h  = heights[0];
  const uint8_t  depth_y = depths[0];
  const uint32_t chroma_w = (nc >= 3) ? widths[1]  : luma_w;
  const uint32_t chroma_h = (nc >= 3) ? heights[1] : luma_h;
  const uint8_t  depth_c  = (nc >= 3) ? depths[1]  : depth_y;
  const bool     use_16   = (depth_y > 8);

  df.width         = luma_w;
  df.height        = luma_h;
  df.chroma_width  = chroma_w;
  df.chroma_height = chroma_h;
  df.bit_depth     = depth_y;

  // Allocate / reuse plane buffers.
  const size_t y_sz = static_cast<size_t>(luma_w) * luma_h;
  const size_t c_sz = static_cast<size_t>(chroma_w) * chroma_h;
  if (use_16) {
    const uint16_t neutral_c = components_are_rgb ? 0 : static_cast<uint16_t>(1u << (depth_c - 1));
    if (df.plane_y_16.size() != y_sz) {
      df.plane_y_16.assign(y_sz, 0);
      df.plane_cb_16.assign(c_sz, neutral_c);
      df.plane_cr_16.assign(c_sz, neutral_c);
    }
  } else {
    if (df.plane_y.size() != y_sz) {
      df.plane_y.assign(y_sz, 0);
      df.plane_cb.assign(c_sz, components_are_rgb ? 0 : 128);
      df.plane_cr.assign(c_sz, components_are_rgb ? 0 : 128);
    }
  }

  // Build PlanarOutputDesc array.
  const uint16_t desc_nc = std::min(nc, static_cast<uint16_t>(3));
  open_htj2k::PlanarOutputDesc descs[3] = {};
  for (uint16_t c = 0; c < desc_nc; ++c) {
    // The planes have component 0's size (Y) and component 1's (Cb, Cr): a component 2
    // of another size writes only what fits.
    const uint32_t pw = (c == 0) ? luma_w : chroma_w;
    const uint32_t ph = (c == 0) ? luma_h : chroma_h;

    auto& d     = descs[c];
    const uint8_t  bd    = depths[c];
    const bool     is_s  = signeds[c];
    d.width      = std::min(widths[c], pw);
    d.height     = std::min(heights[c], ph);
    d.stride     = pw;  // planar, no padding
    d.yr         = 1;   // not used by the decoder
    d.dc         = is_s ? 0 : (1 << (bd - 1));
    d.maxval     = is_s ? (1 << (bd - 1)) - 1 : (1 << bd) - 1;
    d.minval     = is_s ? -(1 << (bd - 1)) : 0;
    d.is_16bit   = use_16;
    if (use_16) {
      d.depth_shift = 0;
      if (c == 0)
        d.base = df.plane_y_16.data();
      else if (c == 1)
        d.base = df.plane_cb_16.data();
      else
        d.base = df.plane_cr_16.data();
    } else {
      d.depth_shift = plane_u8_shift(bd);
      if (c == 0)
        d.base = df.plane_y.data();
      else if (c == 1)
        d.base = df.plane_cb.data();
      else
        d.base = df.plane_cr.data();
    }
  }

  try {
    // Clear the metadata vectors — invoke_line_based_direct repopulates them.
    widths.clear();
    heights.clear();
    depths.clear();
    signeds.clear();
    decoder.invoke_line_based_direct(descs, desc_nc, widths, heights, depths, signeds);
  } catch (std::exception& e) {
    std::fprintf(stderr, "decoder.invoke_line_based_direct failed: %s\n", e.what());
    return false;
  }

  return df.width > 0 && df.height > 0;
}

bool decode_and_present(const AssembledFrame& frame, const CliOptions& opts, bool is_first_frame,
                        Renderer* renderer, std::vector<uint8_t>& rgb_backbuffer,
                        DecodedFrame& planar_scratch) {
  using namespace open_htj2k;

  openhtj2k_decoder decoder(frame.bytes.data(), frame.bytes.size(), /*reduce_NL=*/0,
                            opts.num_decoder_threads);
  try {
    decoder.parse();
  } catch (std::exception& e) {
    std::fprintf(stderr, "decoder.parse() failed: %s\n", e.what());
    return false;
  }

  const ycbcr_coefficients* coeffs = nullptr;
  bool                      components_are_rgb = false;
  if (!select_coefficients_for_frame(frame, opts, coeffs, components_are_rgb)) return false;
  const ColorPipelineParams pipeline = select_color_pipeline_for_frame(frame, opts);
  if (is_first_frame)
    log_coefficients_choice_once(opts, coeffs, components_are_rgb, pipeline);

  if (opts.color_path == CliOptions::ColorPath::Shader) {
    if (!decode_to_planar_buffers(decoder, components_are_rgb, planar_scratch)) {
      std::fprintf(stderr, "frame: unable to determine dimensions; dropping\n");
      return false;
    }
    if (renderer != nullptr) {
      if (planar_scratch.bit_depth > 8) {
        renderer->upload_planar_16_and_draw(
            planar_scratch.plane_y_16.data(), planar_scratch.plane_cb_16.data(),
            planar_scratch.plane_cr_16.data(), static_cast<int>(planar_scratch.width),
            static_cast<int>(planar_scratch.height),
            static_cast<int>(planar_scratch.chroma_width),
            static_cast<int>(planar_scratch.chroma_height),
            static_cast<int>(planar_scratch.bit_depth), coeffs, components_are_rgb,
            pipeline);
      } else {
        renderer->upload_planar_and_draw(
            planar_scratch.plane_y.data(), planar_scratch.plane_cb.data(), planar_scratch.plane_cr.data(),
            static_cast<int>(planar_scratch.width), static_cast<int>(planar_scratch.height),
            static_cast<int>(planar_scratch.chroma_width), static_cast<int>(planar_scratch.chroma_height),
            static_cast<int>(planar_scratch.bit_depth), coeffs, components_are_rgb, pipeline);
      }
    }
  } else {
    uint32_t out_w = 0;
    uint32_t out_h = 0;
    if (!decode_to_rgb_buffer(decoder, coeffs, components_are_rgb, rgb_backbuffer, out_w, out_h)) {
      std::fprintf(stderr, "frame: unable to determine dimensions; dropping\n");
      return false;
    }
    if (renderer != nullptr) {
      renderer->upload_and_draw(rgb_backbuffer.data(), static_cast<int>(out_w),
                                static_cast<int>(out_h));
    }
  }
  return true;
}

void dump_frame_if_requested(const CliOptions& opts, const AssembledFrame& frame,
                             uint64_t frame_index) {
  if (opts.dump_pattern.empty()) return;
  char path[512];
  std::snprintf(path, sizeof(path), opts.dump_pattern.c_str(),
                static_cast<unsigned>(frame_index));
  FILE* fp = std::fopen(path, "wb");
  if (!fp) {
    std::fprintf(stderr, "dump: fopen('%s') failed: %s\n", path, std::strerror(errno));
    return;
  }
  std::fwrite(frame.bytes.data(), 1, frame.bytes.size(), fp);
  std::fclose(fp);
}

}  // namespace open_htj2k::rtp_recv
