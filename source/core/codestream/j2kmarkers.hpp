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
#include <cstring>
#include <vector>
#include "open_htj2k_typedef.hpp"
#include "codestream.hpp"
#include "marker_def.hpp"
#include "visual_weighting.hpp"

namespace open_htj2k {
// FNV-1a over bytes, continuing from h (start from kFnv1aBasis): the decoder's single-tile
// reuse fingerprint of the marker segments that shape a tile (see
// j2k_main_header::structure_fingerprint).
constexpr uint64_t kFnv1aBasis = 14695981039346656037ull;
inline uint64_t fnv1a_bytes(uint64_t h, const uint8_t *p, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

/********************************************************************************
 * j2k_marker_io_base
 *******************************************************************************/
class j2k_marker_io_base {
 protected:
  // marker code
  uint16_t code;
  // length of marker segment in bytes
  uint16_t Lmar{};
  // position in buffer
  uint16_t pos;
  // some markers require pointer to buffer
  uint8_t *buf;
  size_t buf_pos;
  bool is_set;

 public:
  explicit j2k_marker_io_base(uint16_t mar) : code(mar), pos(0), buf(nullptr), buf_pos(0), is_set(false) {}
  ~j2k_marker_io_base() = default;
  void set_buf(uint8_t *p);

  OPENHTJ2K_MAYBE_UNUSED uint16_t get_marker() const;
  uint16_t get_length() const;
  uint8_t *get_buf();
  uint8_t get_byte();
  uint16_t get_word();
  uint32_t get_dword();
};

/********************************************************************************
 * SIZ_marker
 *******************************************************************************/
class SIZ_marker : public j2k_marker_io_base {
 private:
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

 public:
  explicit SIZ_marker(j2c_src_memory &in);
  SIZ_marker(uint16_t R, uint32_t X, uint32_t Y, uint32_t XO, uint32_t YO, uint32_t XT, uint32_t YT,
             uint32_t XTO, uint32_t YTO, uint16_t C, std::vector<uint8_t> &S, std::vector<uint8_t> &XR,
             std::vector<uint8_t> &YR, bool needCAP);
  int write(j2c_dst_memory &dst);
  bool is_signed(uint16_t c);
  uint8_t get_bitdepth(uint16_t c);
  void get_image_size(element_siz &siz) const;
  uint32_t get_component_stride(uint16_t c) const;
  void get_image_origin(element_siz &siz) const;
  void get_tile_size(element_siz &siz) const;
  void get_tile_origin(element_siz &siz) const;
  void get_subsampling_factor(element_siz &siz, uint16_t c);
  uint16_t get_num_components() const;
  uint8_t get_chroma_format() const;
  // Rsiz bit 14: a CAP marker follows (the codestream uses Part 15 block coding).  Without the
  // Part 2 flag (bit 15) the 14 bits below it are then 0: the Part 1 profiles they name (Profile 0,
  // Profile 1, ...) are not those of such a codestream.  The HTJ2K conformance codestreams have Rsiz
  // 0x4000 whatever the profile of the Part 1 codestream they were made from.
  void set_cap_capability() { Rsiz = static_cast<uint16_t>((Rsiz & 0x8000) ? (Rsiz | 0x4000) : 0x4000); }
  uint16_t get_Rsiz() const { return Rsiz; }
  void set_Rsiz(uint16_t v) { Rsiz = v; }
};

/********************************************************************************
 * CAP_marker
 *******************************************************************************/
class CAP_marker : public j2k_marker_io_base {
 private:
  uint32_t Pcap;
  uint16_t Ccap[32];
  void set_Pcap(uint8_t part);

 public:
  CAP_marker();
  explicit CAP_marker(j2c_src_memory &in);
  void set_Ccap(uint16_t val, uint8_t Ccap);

  OPENHTJ2K_MAYBE_UNUSED uint32_t get_Pcap() const;
  uint16_t get_Ccap(uint8_t n);
  int write(j2c_dst_memory &dst);
};

/********************************************************************************
 * CPF_marker
 *******************************************************************************/
class CPF_marker : public j2k_marker_io_base {
 private:
  std::vector<uint16_t> Pcpf;

 public:
  CPF_marker();
  explicit CPF_marker(j2c_src_memory &in);
  int write(j2c_dst_memory &dst);
  const std::vector<uint16_t> &get_Pcpf() const { return Pcpf; }
  // CPFnum (ISO/IEC 15444-15, A.6): the profile of the corresponding Part 1 codestream, bits 0-11 of
  // its Rsiz, or its PRF number when those bits are 4095.  The Pcpf words hold CPFnum + 1, the low
  // word first.  get_CPFnum() reads all of them (0 for a CPF whose value is 0, which A.6 does not
  // allow; UINT64_MAX past 64 bits); set_CPFnum() writes as few as hold it.
  uint64_t get_CPFnum() const;
  void set_CPFnum(uint64_t n);
  // false for a CPF whose value is 0 (every Pcpf word 0), which A.6 does not allow.
  bool has_value() const;
};

/********************************************************************************
 * PRF_marker
 *******************************************************************************/
// Profile marker (Rec. ITU-T T.800 | ISO/IEC 15444-1, A.5.3).  Purely
// informational: it signals the profile number (PRFnum) the codestream claims
// to conform to and requires no codec processing.  Parsed here so the main
// header is consumed correctly (a 15444-2 / 15444-18 codestream may carry it
// after SIZ/CAP) instead of being skipped byte-by-byte as "unknown markers".
class PRF_marker : public j2k_marker_io_base {
 private:
  std::vector<uint16_t> Pprf;
  uint64_t PRFnum;

 public:
  PRF_marker();
  explicit PRF_marker(j2c_src_memory &in);
  // Signalled profile number (>= 4096; UINT64_MAX past 64 bits), or 0 if no PRF marker was present.
  uint64_t get_PRFnum() const { return PRFnum; }
  // Sets PRFnum (>= 4096): the Pprf words hold PRFnum - 4095, the low word first, as few as hold it.
  void set_PRFnum(uint64_t n);
  int write(j2c_dst_memory &dst);
};

/********************************************************************************
 * COD_marker
 *******************************************************************************/
class COD_marker : public j2k_marker_io_base {
  friend class COC_marker;  // COC_marker(Csiz, c, cod, decomposition) copies the coding style

 private:
  uint8_t Scod;
  uint32_t SGcod;
  std::vector<uint8_t> SPcod;

 public:
  explicit COD_marker(j2c_src_memory &in);
  COD_marker(bool is_max_precincts, bool use_SOP, bool use_EPH, uint8_t progression_order,
             uint16_t number_of_layers, uint8_t use_color_trafo, uint8_t dwt_levels, uint8_t log2cblksizex,
             uint8_t log2cblksizey, uint8_t codeblock_style, uint8_t reversible_flag,
             std::vector<uint8_t> log2PPx, std::vector<uint8_t> log2PPy);
  int write(j2c_dst_memory &dst);
  bool is_maximum_precincts() const;
  bool is_use_SOP() const;
  bool is_use_EPH() const;
  uint8_t get_progression_order() const;
  uint16_t get_number_of_layers() const;
  uint8_t use_color_trafo() const;
  uint8_t get_dwt_levels();
  void get_codeblock_size(element_siz &out);
  void get_precinct_size(element_siz &out, uint8_t resolution);
  uint8_t get_Cmodes();
  uint8_t get_transformation();
  // Transcoding: replace the code-block style, and the number of quality layers.
  void set_Cmodes(uint8_t style) { SPcod[3] = style; }
  void set_number_of_layers(uint16_t layers) {
    SGcod = (SGcod & 0xFF0000FFU) | (static_cast<uint32_t>(layers) << 8);
  }
  void set_progression_order(uint8_t po) {
    SGcod = (SGcod & 0x00FFFFFFU) | (static_cast<uint32_t>(po) << 24);
  }
};

/********************************************************************************
 * COC_marker
 *******************************************************************************/
class COC_marker : public j2k_marker_io_base {
 private:
  uint16_t Ccoc;
  uint8_t Scoc;
  std::vector<uint8_t> SPcoc;

 public:
  COC_marker();
  COC_marker(j2c_src_memory &in, uint16_t Csiz);
  // The coding style of cod for component c of Csiz, with `decomposition` in place of the
  // number of decomposition levels: 0x80 | i refers to the DFS marker of index i (ISO/IEC
  // 15444-2, Table A.9bis), whose component then takes its level count from the COD marker.
  COC_marker(uint16_t Csiz, uint16_t c, const COD_marker &cod, uint8_t decomposition);
  uint16_t get_component_index() const;
  bool is_maximum_precincts() const;
  bool is_dfs_defined() const;    // bit 7 of SPcoc[0] set → DFS active for this component
  uint8_t get_dfs_index() const;  // bits[3:0] of SPcoc[0] when DFS active
  uint8_t get_dwt_levels();
  void get_codeblock_size(element_siz &out);
  void get_precinct_size(element_siz &out, uint8_t resolution);
  uint8_t get_Cmodes();
  uint8_t get_transformation();
  void set_Cmodes(uint8_t style) { SPcoc[3] = style; }
  int write(j2c_dst_memory &dst);

 private:
  bool wide_ccoc_ = false;  // Ccoc is 16 bits (Csiz >= 257)
};

/********************************************************************************
 * RGN_marker
 *******************************************************************************/
class RGN_marker : public j2k_marker_io_base {
 private:
  uint16_t Crgn;
  uint8_t Srgn;
  uint8_t SPrgn;

 public:
  RGN_marker();
  RGN_marker(j2c_src_memory &in, uint16_t Csiz);
  uint16_t get_component_index() const;
  uint8_t get_ROIshift() const;
  int write(j2c_dst_memory &dst);

 private:
  bool wide_crgn_ = false;  // Crgn is 16 bits (Csiz >= 257)
};

/********************************************************************************
 * DFS_marker  (Part 2, marker code 0xFF72)
 * Defines per-level DWT directionality for one DFS index.
 *******************************************************************************/
enum dwt_type : uint8_t { DWT_NO = 0, DWT_BIDIR = 1, DWT_HORZ = 2, DWT_VERT = 3 };

class DFS_marker : public j2k_marker_io_base {
 private:
  uint16_t Sdfs;               // DFS descriptor word; bits[3:0] = DFS index (1-15)
  uint8_t Ids;                 // number of DWT levels described
  std::vector<dwt_type> Ddfs;  // per-level DWT type (index 0 = finest, i.e. Ddfs[0]=type of level 1)

 public:
  // Precomputed cumulative horizontal/vertical decomposition depths.
  // hor_depth[k] = number of BIDIR/HORZ levels among the k finest DWT levels (0..Ids).
  // ver_depth[k] = number of BIDIR/VERT levels among the k finest DWT levels (0..Ids).
  // These replace the uniform d=1<<(NL-r) formula for DFS-active components.
  uint8_t hor_depth[33]{};
  uint8_t ver_depth[33]{};
  // qcd_offset[r] = starting SPqcd flat index for resolution r (1..NL).
  // Accounts for the fact that HORZ/VERT levels contribute only 1 SPqcd entry instead of 3.
  uint8_t qcd_offset[33]{};

  explicit DFS_marker(j2c_src_memory &in);
  // A DFS marker of index `index` (1 to 127) with one entry for each decomposition level,
  // finest first (levels[0] is level 1).  DWT_NO is not an entry the standard defines.
  DFS_marker(uint8_t index, const std::vector<dwt_type> &levels);
  int write(j2c_dst_memory &dst);
  uint8_t get_index() const;
  uint8_t get_num_levels() const;
  dwt_type get_dwt_type(uint8_t level) const;          // level 1..Ids (1=finest); DWT_BIDIR if out of range
  uint8_t get_num_bands(uint8_t r, uint8_t NL) const;  // num subbands for resolution r (0=LL)
  // Returns count of consecutive DWT_BIDIR levels from the finest level onward.
  // This is the maximum -reduce value that produces a valid 2D reduced image for
  // components using this DFS marker; beyond this, a HONLY or VONLY level would
  // halve only one spatial dimension, which is meaningless as a resolution step.
  uint8_t get_max_safe_reduce() const;

 private:
  void compute_depths();
};

/********************************************************************************
 * ATK_marker  (Part 2, marker code 0xFF79)
 * Defines an arbitrary lifting kernel (irreversible only for our implementation).
 *******************************************************************************/
struct atk_step {
  uint8_t mk;  // step offset parameter
  float Aatk;  // lifting coefficient (irreversible)
};

class ATK_marker : public j2k_marker_io_base {
 private:
  uint16_t Satk;  // descriptor word; bits[3:0]=index, bit12=0→irrev
  float Katk;     // DC-level normalisation gain (present when irreversible)
  uint8_t Natk;   // number of lifting steps
  std::vector<atk_step> steps;

 public:
  explicit ATK_marker(j2c_src_memory &in);
  // An irreversible whole-sample symmetric kernel (ISO/IEC 15444-2, Annex G) of index `index`
  // (2 to 255): scaling factor K, minit 0, one lifting coefficient a step, alpha[s] for lifting
  // step s = 0 to NLS - 1 as Annex G numbers them, with 32-bit floating-point parameters and
  // whole-sample symmetric boundary extension.  write() signals the steps from s = NLS - 1 down
  // to s = 0 (see ATK_marker::write()).
  ATK_marker(uint8_t index, float K, const std::vector<float> &alpha);
  int write(j2c_dst_memory &dst);
  uint8_t get_index() const;
  bool is_reversible() const;
  float get_Katk() const;
  uint8_t get_num_steps() const;
  const atk_step &get_step(uint8_t k) const;
};

/********************************************************************************
 * QCD_marker
 *******************************************************************************/
class QCD_marker : public j2k_marker_io_base {
  friend class QCC_marker;  // QCC_marker(Csiz, c, qcd) copies the quantization parameters

 private:
  uint8_t Sqcd;
  std::vector<uint16_t> SPqcd;
  bool is_reversible{};
  // ceil(n_b) of each step size's sub-band when built for a DFS structure (n_b in halves at its
  // one-direction levels, ISO/IEC 15444-2 Table F.2); empty for the dyadic decomposition.
  std::vector<uint8_t> band_levels;

 public:
  explicit QCD_marker(j2c_src_memory &in);
  // transformation: 0 the 9/7, 1 the reversible 5/3, 2 or more an ATK index, which this encoder
  // uses for the irreversible 5/3 (ISO/IEC 15444-2, Table G.4).  dfs: the direction of each
  // decomposition level, finest first (ISO/IEC 15444-2, Annex F), or nullptr for the dyadic
  // decomposition; with it there is one step size for each sub-band of that structure.
  QCD_marker(uint8_t number_of_guardbits, uint8_t dwt_levels, uint8_t transformation, bool is_derived,
             uint8_t RI, uint8_t use_ycc, double basestep = 1.0 / 256.0, uint8_t qfactor = 0xFF,
             const open_htj2k::visual_weighting_params &vp = {},
             const std::vector<dwt_type> *dfs              = nullptr);
  int write(j2c_dst_memory &dst);
  uint8_t get_quantization_style() const;
  uint8_t get_exponents(uint8_t nb);
  uint16_t get_mantissas(uint8_t nb);
  uint8_t get_number_of_guardbits() const;
  // return the actual number of SPqcd entries as parsed from the marker body
  uint16_t get_num_entries() const { return static_cast<uint16_t>(SPqcd.size()); }
  // An upper bound on the HT cleanup magnitude parameter B (CAP marker, Ccap15) that the
  // quantization parameters allow, for NL decomposition levels.
  uint8_t get_MAGB(uint8_t NL) const;
};

/********************************************************************************
 * QCC_marker
 *******************************************************************************/
class QCC_marker : public j2k_marker_io_base {
 private:
  uint16_t max_components;
  uint16_t Cqcc;
  uint8_t Sqcc;
  std::vector<uint16_t> SPqcc;
  bool is_reversible;
  std::vector<uint8_t> band_levels;  // as QCD_marker::band_levels

 public:
  // (sub_x, sub_y) are this component's SIZ sub-sampling factors (XRsiz, YRsiz);
  // analytic CSF models fold them into the per-axis visual-frequency mapping.
  // 0 keeps the historical chroma_format-derived factors.
  QCC_marker(uint16_t Csiz, uint16_t c, uint8_t number_of_guardbits, uint8_t dwt_levels,
             uint8_t transformation, bool is_derived, uint8_t RI, uint8_t use_ycc, uint8_t qfactor,
             uint8_t chroma_format, const open_htj2k::visual_weighting_params &vp = {}, uint8_t sub_x = 0,
             uint8_t sub_y = 0);
  // The quantization parameters of qcd, for component c: used for a component whose bit depth
  // differs from component 0's, from which the QCD marker is derived.
  QCC_marker(uint16_t Csiz, uint16_t c, const QCD_marker &qcd);
  QCC_marker(j2c_src_memory &in, uint16_t Csiz);
  int write(j2c_dst_memory &dst);
  // MAGB for the CAP marker, as QCD_marker::get_MAGB()
  uint8_t get_MAGB(uint8_t NL) const;
  uint16_t get_component_index() const;
  uint8_t get_quantization_style() const;
  uint8_t get_exponents(uint8_t nb);
  uint16_t get_mantissas(uint8_t nb);
  uint8_t get_number_of_guardbits() const;
  // return the actual number of SPqcc entries as parsed from the marker body
  uint16_t get_num_entries() const { return static_cast<uint16_t>(SPqcc.size()); }
};

/********************************************************************************
 * POC_marker
 *******************************************************************************/
class POC_marker : public j2k_marker_io_base {
 private:
 public:
  std::vector<uint8_t> RSpoc;
  std::vector<uint16_t> CSpoc;
  std::vector<uint16_t> LYEpoc;
  std::vector<uint8_t> REpoc;
  std::vector<uint16_t> CEpoc;
  std::vector<uint8_t> Ppoc;
  unsigned long nPOC;
  POC_marker();
  POC_marker(uint8_t RS, uint16_t CS, uint16_t LYE, uint8_t RE, uint16_t CE, uint8_t P);
  POC_marker(j2c_src_memory &in, uint16_t Csiz);
  void add(uint8_t RS, uint16_t CS, uint16_t LYE, uint8_t RE, uint16_t CE, uint8_t P);

  OPENHTJ2K_MAYBE_UNUSED unsigned long get_num_poc() const;
};

/********************************************************************************
 * TLM_marker
 *******************************************************************************/
class TLM_marker : public j2k_marker_io_base {
 private:
  uint8_t Ztlm;
  uint8_t Stlm;
  std::vector<uint16_t> Ttlm;
  std::vector<uint32_t> Ptlm;

 public:
  TLM_marker();
  explicit TLM_marker(j2c_src_memory &in);
  TLM_marker(uint8_t ztlm, const std::vector<uint16_t> &tile_indices,
             const std::vector<uint32_t> &tile_part_lengths);
  // Writes the entries in one marker segment, or in several of consecutive Ztlm when they do
  // not fit the 16-bit Ltlm.
  void write(j2c_dst_memory &buf) const;
  // Most entries one marker segment holds.
  size_t entries_per_segment() const;

  uint8_t index() const { return Ztlm; }
  size_t num_entries() const { return Ptlm.size(); }
  bool has_tile_indices() const { return !Ttlm.empty() && ((Stlm >> 4) & 0x03) != 0; }
  const std::vector<uint16_t> &tile_indices() const { return Ttlm; }
  const std::vector<uint32_t> &tile_part_lengths() const { return Ptlm; }
};

/********************************************************************************
 * PLM_marker
 *******************************************************************************/
class PLM_marker : public j2k_marker_io_base {
 private:
  uint8_t Zplm;
  uint8_t *plmbuf;
  uint16_t plmlen;

 public:
  PLM_marker();
  explicit PLM_marker(j2c_src_memory &in);
};

/********************************************************************************
 * PPM_marker
 *******************************************************************************/
class PPM_marker : public j2k_marker_io_base {
 private:
  uint8_t Zppm;

 public:
  uint8_t *ppmbuf;
  uint16_t ppmlen;
  PPM_marker();
  explicit PPM_marker(j2c_src_memory &in);
  uint8_t get_index() const { return Zppm; }
};

/********************************************************************************
 * CRG_marker
 *******************************************************************************/
class CRG_marker : public j2k_marker_io_base {
 private:
  std::vector<uint16_t> Xcrg;
  std::vector<uint16_t> Ycrg;

 public:
  CRG_marker();
  explicit CRG_marker(j2c_src_memory &in);
  int write(j2c_dst_memory &dst);
};

/********************************************************************************
 * COM_marker
 *******************************************************************************/
class COM_marker : public j2k_marker_io_base {
 private:
  uint16_t Rcom;
  std::vector<uint8_t> Ccom;

 public:
  explicit COM_marker(j2c_src_memory &in);
  COM_marker(std::string com, bool is_text);
  int write(j2c_dst_memory &dst);
};

/********************************************************************************
 * SOT_marker
 *******************************************************************************/
class SOT_marker : public j2k_marker_io_base {
 private:
  uint16_t Isot;
  uint32_t Psot;
  uint8_t TPsot;
  uint8_t TNsot;

 public:
  SOT_marker();
  explicit SOT_marker(j2c_src_memory &in);
  int set_SOT_marker(uint16_t tile_index, uint8_t tile_part_index, uint8_t num_tile_parts);
  int set_tile_part_length(uint32_t length);
  int write(j2c_dst_memory &dst);
  uint16_t get_tile_index() const;
  uint32_t get_tile_part_length() const;
  uint8_t get_tile_part_index() const;

  OPENHTJ2K_MAYBE_UNUSED uint8_t get_number_of_tile_parts() const;
};

/********************************************************************************
 * PLT_marker
 *******************************************************************************/
class PLT_marker : public j2k_marker_io_base {
 private:
  uint8_t Zplt;
  uint8_t *pltbuf;
  uint16_t pltlen;

 public:
  PLT_marker();
  explicit PLT_marker(j2c_src_memory &in);
};

/********************************************************************************
 * PPT_marker
 *******************************************************************************/
class PPT_marker : public j2k_marker_io_base {
 private:
  uint8_t Zppt;

 public:
  uint8_t *pptbuf;
  uint16_t pptlen;
  PPT_marker();
  explicit PPT_marker(j2c_src_memory &in);
  uint8_t get_index() const { return Zppt; }
};

/********************************************************************************
 * j2k_main_header
 *******************************************************************************/
class j2k_main_header {
 public:
  std::unique_ptr<SIZ_marker> SIZ;
  std::unique_ptr<CAP_marker> CAP;
  std::unique_ptr<PRF_marker> PRF;
  std::unique_ptr<COD_marker> COD;
  std::vector<std::unique_ptr<COC_marker>> COC;
  std::unique_ptr<CPF_marker> CPF;
  std::unique_ptr<QCD_marker> QCD;
  std::vector<std::unique_ptr<QCC_marker>> QCC;
  std::vector<std::unique_ptr<RGN_marker>> RGN;
  std::unique_ptr<POC_marker> POC;
  std::vector<std::unique_ptr<PPM_marker>> PPM;
  std::vector<std::unique_ptr<TLM_marker>> TLM;
  std::vector<std::unique_ptr<PLM_marker>> PLM;
  std::unique_ptr<CRG_marker> CRG;
  std::vector<std::unique_ptr<COM_marker>> COM;
  // Part 2 extensions
  std::vector<std::unique_ptr<DFS_marker>> DFS;
  std::vector<std::unique_ptr<ATK_marker>> ATK;
  // The packet-header records of the PPM markers: node k holds the packet headers of the
  // k-th tile-part in the codestream (ISO/IEC 15444-1, A.7.4).
  std::unique_ptr<buf_chain> ppm_header;
  std::unique_ptr<uint8_t[]> ppm_buf;
  // Tile-parts read so far, in codestream order: j2k_tile::add_tile_part() takes the next
  // number for each, which is also the index of its PPM record.  Reset by read().
  uint32_t num_tile_parts_read = 0;
  // Packets the tiles of the codestream may still declare (see read()); each tile's
  // create_tile_buf() subtracts its packets.  Unlimited unless set by read().
  uint64_t packet_budget = UINT64_MAX;
  // Bytes of the codestream from its SOC marker on (set by read()), and the decoder's
  // budget for the tile, precinct and code-block state of this codestream (0 until the
  // first tile computes it) with the bytes of it the tiles have taken so far
  // (j2k_tile::charge_structure() in coding_units.cpp).
  uint64_t codestream_bytes = 0;
  uint64_t structure_budget = 0;
  uint64_t structure_bytes  = 0;
  // Work the decoder has done setting up the tiles of this codestream, which header
  // values alone can make huge: tile-components set up, and steps of the packet
  // progressions (j2k_tile::create_tile_buf() keeps both under a bound).
  uint64_t tile_components_set_up = 0;
  uint64_t progression_steps      = 0;
  // FNV-1a hash of the bytes of every marker segment read() parsed except TLM, PLM, PPM
  // and COM (lengths, packet headers and comments, which change from frame to frame
  // without changing the tiles' structure).  The single-tile reuse path keeps a tile's
  // structure only while this, and the tile-part headers' structure_fingerprint, match.
  uint64_t structure_fingerprint = kFnv1aBasis;

 public:
  j2k_main_header();
  j2k_main_header(SIZ_marker *siz, COD_marker *cod, QCD_marker *qcd, CAP_marker *cap = nullptr,
                  uint8_t qfactor = 0xFF, const open_htj2k::visual_weighting_params &vw = {},
                  CPF_marker *cpf = nullptr, POC_marker *poc = nullptr, CRG_marker *crg = nullptr);
  void add_COM_marker(const COM_marker &com);
  void flush(j2c_dst_memory &buf);
  int read(j2c_src_memory &);
  void get_number_of_tiles(uint32_t &x, uint32_t &y) const;
  buf_chain *get_ppm_header() const { return ppm_header.get(); }
  // Return the DFS marker for the given DFS index, or nullptr if not found.
  const DFS_marker *get_dfs_marker(uint8_t dfs_index) const;
  // Return the ATK marker for the given ATK index, or nullptr if not found.
  const ATK_marker *get_atk_marker(uint8_t atk_index) const;
};

/********************************************************************************
 * j2k_tilepart_header
 *******************************************************************************/
class j2k_tilepart_header {
 public:
  uint16_t num_components;
  SOT_marker SOT;
  std::unique_ptr<COD_marker> COD;
  std::vector<std::unique_ptr<COC_marker>> COC;
  std::unique_ptr<QCD_marker> QCD;
  std::vector<std::unique_ptr<QCC_marker>> QCC;
  std::vector<std::unique_ptr<RGN_marker>> RGN;
  std::unique_ptr<POC_marker> POC;
  std::vector<std::unique_ptr<PPT_marker>> PPT;
  std::vector<std::unique_ptr<PLT_marker>> PLT;
  std::vector<std::unique_ptr<COM_marker>> COM;
  // FNV-1a hash of the bytes of the COD, COC, QCD, QCC, RGN and POC segments read() parsed
  // (kFnv1aBasis when there are none); see j2k_main_header::structure_fingerprint.
  uint64_t structure_fingerprint = kFnv1aBasis;

 public:
  explicit j2k_tilepart_header(uint16_t nc);
  uint32_t read(j2c_src_memory &in);
};
}  // namespace open_htj2k
