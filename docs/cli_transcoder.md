# `open_htj2k_transcode` — transcoder CLI reference

Transcodes JPEG 2000 codestreams **without decoding the image**, in three ways:

- a Part 1 (EBCOT/MQ) codestream or JP2 file into an HTJ2K (Part 15)
  codestream or JPH file,
- an HTJ2K codestream into a Part 1 codestream,
- either format into itself in another progression order (`-keep_format`).

To change the format, the code-blocks are decoded to their quantisation indices
and the same indices are coded again with the other block coder. To keep it,
the coded data of the code-blocks is copied as it is, and only the packets are
written again. There is no inverse or forward wavelet transform, no
re-quantisation and no colour transform, so the transcoding is fast, adds no
loss, and a decoder reconstructs from the output the same image it
reconstructs from the input (exceptions below).

Without `-keep_format` the direction is that of the input: an HTJ2K input (a
CAP marker segment for Part 15, or a code-block style with the HT bit) becomes
Part 1, anything else becomes HTJ2K. See [HTJ2K to Part 1](#htj2k-to-part-1)
for the second direction and [Reordering without changing the
format](#reordering-without-changing-the-format) for the third.

Full runtime help: `open_htj2k_transcode -h`.

## Synopsis

```bash
open_htj2k_transcode -i <input> -o <output> [options...]
```

- `-i` input: a raw codestream (`.j2c` / `.j2k` / `.jhc`) or a JP2 or JPH file.
  The kind is found from the file's signature, not its extension.
- `-o` output: for a Part 1 input, a raw codestream (`.j2c` / `.jhc`) or a JPH
  file (`.jph`); a `.jp2` output is refused, since an HT codestream does not
  belong in a JP2 file. For an HTJ2K input, a raw Part 1 codestream (`.j2c` /
  `.j2k`); `.jph` and `.jp2` are refused. With `-keep_format`, a raw codestream
  for a raw input, and for a JP2 or JPH input either a raw codestream or a file
  of the input's type (`.jp2` for a JP2 file, `.jph` for a JPH file); `.jpx`
  and `.jpf` are refused, and so is a file output for an input whose brand is
  neither `jp2 ` nor `jph ` (a JPX file, for example).

## Options

- `-keep_format`
  - Keep the format of the input: a Part 1 codestream stays Part 1, an HTJ2K
    codestream stays HTJ2K. With `-order` the packets are written in another
    order; with `-layers merge` in one quality layer; without either the output
    is the input written again (POC and PPM/PPT gone, one tile-part per tile,
    PLT and TLM written again). See [Reordering without changing the
    format](#reordering-without-changing-the-format).
  - `-jph_color_space`, `-partial` and `-Cmodes`, which are about the format
    of the output, are refused with it.
- `-jph_color_space RGB|YCC` (Part 1 input)
  - The colour space a `.jph` file declares when the input is a raw codestream
    with three or four components: `RGB` is sRGB (the default), `YCC` is sYCC,
    for components that are Y, Cb, Cr (the same option as in `open_htj2k_enc`).
    It only sets the label; no sample is changed.
  - Refused for a codestream output, for a JP2 input (its own colour box is
    kept) and for images that do not have three or four components.
- `-partial refine|drop|keep` (Part 1 input)
  - What to do with a code-block that the Part 1 encoder cut part-way through a
    bit-plane (a lossy encode at a rate or with a limited pass count).
    `refine` (default) codes the block at its last complete cleanup plane and
    then the partial plane with HT SigProp and MagRef passes, which is exact.
    `drop` codes it at the last complete plane and drops the partial plane
    (smallest output, lossy). `keep` codes every decoded bit (the
    reconstruction is off by half a step, and the output is much larger).
    Blocks cut after a cleanup pass are exact in all modes.
- `-layers merge|keep`
  - Part 1 input: `merge` (default) writes one quality layer. `keep` keeps the
    layers of the input with placeholder passes, so that the output can be
    transcoded back into a Part 1 codestream with the same layers. See
    [Layers](#layers).
  - HTJ2K input: `keep` (default) keeps the layers of the input, the
    placeholder passes becoming the Part 1 passes they stand for; `merge` writes
    one quality layer. See [HTJ2K to Part 1](#htj2k-to-part-1).
  - With `-keep_format`: `keep` (default) keeps the layers of the input as they
    are; `merge` puts all the passes of each code-block in one quality layer.
    Neither changes the image.
- `-Cmodes 0|<switches joined by '|'>` (HTJ2K input)
  - The Part 1 code-block style switches of the output: `BYPASS`, `RESET`,
    `RESTART`, `CAUSAL`, `ERTERM`, `SEGMARK` (for example
    `-Cmodes "BYPASS|ERTERM"`), or `0` for none. By default those of the input's
    code-block style: CAUSAL for HT code-blocks, all six for the Part 1
    code-blocks of a mixed codestream.
- `-order LRCP|RLCP|RPCL|PCRL|CPRL` (all three ways)
  - The progression order of the output, in the COD of the main header and of
    any tile-part header. By default that of the input's COD. See
    [Progression order](#progression-order).
  - Refused for an input that declares a profile other than Profile 0 or 1
    (digital cinema, broadcast, IMF, a PRF marker segment, ...), unless
    `-drop_profile` is given.
  - Refused, whatever the profile, for a tile whose packets would take the
    writer more steps in the new order than the decoder allows a codestream
    (see [Progression order](#progression-order)).
- `-drop_profile` (with `-order`)
  - Change the order of an input that declares such a profile. The output
    then declares no profile, and may not meet the requirements of the
    input's. The transcoder prints a warning naming the profile when it drops
    one; it keeps the profile, and prints nothing, when the order does not
    change.
- `-num_threads N`
  - Worker threads for the code-block loop. `0` (default) uses all hardware
    threads, `1` none. The output is identical for every `N`. With
    `-keep_format` the transcoder uses no worker threads, whatever `N` is:
    copying the code-blocks costs less than handing them out.
- `-copy_input`
  - The library copies the input before it reads it, which takes memory the
    size of the input more. The output is the same. By default the input is
    read where it is.
- `-h` — help.

## Examples

```bash
# A Part 1 file to an HTJ2K codestream
open_htj2k_transcode -i in.j2k -o out.j2c

# A JP2 file to a JPH file; the colour, resolution and XML boxes are kept
open_htj2k_transcode -i in.jp2 -o out.jph

# A raw Part 1 codestream of Y, Cb, Cr components to a JPH file that says so
open_htj2k_transcode -i in.j2c -o out.jph -jph_color_space YCC

# Keep the layers and write them resolution first
open_htj2k_transcode -i in.j2k -o out.j2c -layers keep -order RPCL

# The same for a file that declares a digital cinema profile: it is dropped
open_htj2k_transcode -i dci.j2k -o out.j2c -layers keep -order RPCL -drop_profile

# Keep the layers, and go back to Part 1 with the original code-block switches
open_htj2k_transcode -i in.j2k -o ht.j2c -layers keep
open_htj2k_transcode -i ht.j2c -o back.j2k -Cmodes "RESTART|ERTERM"

# An HTJ2K file (codestream or JPH) to a Part 1 codestream with one layer
open_htj2k_transcode -i in.jph -o out.j2k -layers merge

# A Part 1 codestream in another order, still Part 1, with its layers
open_htj2k_transcode -i in.j2k -o out.j2k -keep_format -order RPCL

# A JPH file in another order, still a JPH file, in one quality layer
open_htj2k_transcode -i in.jph -o out.jph -keep_format -order PCRL -layers merge
```

The tool prints the sizes and the time, and for a Part 1 input how many
code-blocks were coded exactly or cut.

## What the output is (Part 1 to HTJ2K)

| | Input (Part 1) | Output (HTJ2K) |
|---|---|---|
| Block coder | EBCOT/MQ | HT (`Cmodes` HT, with the input's CAUSAL switch, in COD and every COC) |
| Quality layers | as coded | one; with `-layers keep` those of the input (see [Layers](#layers)) |
| Rsiz | as coded (a Part 1 profile, for example) | 0x4000: a CAP marker segment follows (bit 15 is kept) |
| CAP marker segment | none | added (HTREV when every component is reversible, else HTIRV, which includes mixed filters; RGN when an RGN marker segment is kept; HETEROGENEOUS when a tile-part header has COD, COC, QCD, QCC or RGN) |
| SIZ, QCD, QCC, RGN, COM, CRG, tiling, precincts, SOP/EPH | | kept |
| Progression order | | kept; with `-order`, the one given (see [Progression order](#progression-order)) |
| COD/COC/QCD/QCC/RGN/COM in tile-part headers | | kept |
| PLT | | written again for the output's packets |
| TLM | | written again (for more than one tile) |
| POC | read in its order | not written; packets are in the COD's progression order |
| PPM | packet headers read from it | not written; packet headers are inline |
| PRF | read | not written in an HTJ2K output, whose CPF holds the profile; written in a Part 1 output from the CPF of an HTJ2K input (CPFnum 4096 or more), not when `-drop_profile` changed the order (see [Progression order](#progression-order)) |
| CPF | | written, for a transcode back: the profile of the input plus one, as ISO/IEC 15444-15 A.6 defines it: Rsiz bits 0-11, or the number of the profile in its PRF marker segment; 1 (no profile) when `-drop_profile` changed the order. Not written for a Part 2 input without a PRF marker segment (its Rsiz holds no profile, and its Rsiz bits are kept in the output's own Rsiz), nor when `-drop_profile` changed the order of a Part 2 input |
| PLM | | not written |

The output decodes to the same image as the input in every case except these:

- A code-block cut part-way through a bit-plane with `-partial drop` or `keep`
  (see above).
- A *lossy* stream with a region of interest (RGN). The HT decoder places the
  reconstruction point differently for those coefficients, so the result is
  within about 3 levels of 4095 of the Part 1 decode on the conformance
  stream tested (p0_06), not identical. Reversible streams with RGN are exact.

## Size and speed

The output is of the same order as the input: from 63% to 150% of it on the
conformance and generated test streams, from 111% to 126% on the 4K frames
below. The HT block coder is less compact than the MQ coder it replaces, and
the difference shows most on small images and many small precincts. The gain
is in decoding: on one thread the HTJ2K output of those frames decodes 3 to 26
times as fast as the Part 1 input, the lossless ones most.

Measured on an AMD Ryzen 9 9950X (16 cores, 32 hardware threads; Linux, GCC 14,
Release build with AVX2), median of 5 runs. The inputs are two frames coded by
`open_htj2k_enc` with `Cmodes=0`, lossless (`Creversible=yes`) and lossy
(`Qfactor=90`): a 3840×2160 12-bit RGB frame (the image of
`conformance_data/4KuF_H0L1_arri_1bpp.j2c`) and a 4096×2160 16-bit RGB frame
of Elephants Dream. The transcode time is the one `open_htj2k_transcode`
prints (without reading and writing the files); the decode time is the one
`open_htj2k_dec -iter 4` prints, per frame (the image is written once).

| Part 1 input | Input | Output | Transcode | Decode, Part 1 | Decode, HTJ2K |
|---|---:|---:|---:|---:|---:|
| 3840×2160 12-bit, lossless | 6.51 MB | 8.22 MB (126%) | 763 / 261 / 63 ms | 722 / 259 / 70 ms | 66 / 33 / 33 ms |
| 3840×2160 12-bit, `Qfactor=90` | 1.01 MB | 1.14 MB (113%) | 134 / 48 / 16 ms | 131 / 56 / 30 ms | 31 / 20 / 22 ms |
| 4096×2160 16-bit, lossless | 18.4 MB | 20.5 MB (111%) | 1952 / 665 / 118 ms | 1916 / 666 / 136 ms | 73 / 35 / 32 ms |
| 4096×2160 16-bit, `Qfactor=90` | 0.68 MB | 0.76 MB (112%) | 100 / 36 / 13 ms | 100 / 44 / 27 ms | 29 / 20 / 17 ms |

Times are for `-num_threads` 1 / 2 / 32. A transcode takes about as long as a
Part 1 decode of the input: decoding the MQ-coded blocks dominates both. It
scales with the number of code-blocks and threads; the calling thread works
beside the N threads of the pool, so `-num_threads 2` is about three times as
fast as 1. Peak memory (the whole process, 32 threads) was 45 MB for the
lossless 3840×2160 frame and 74 MB for the 4096×2160 one.

## Layers

A Part 1 block is refined layer by layer: each layer adds coding passes. An HT
block is one HT set (a cleanup segment, with an optional refinement segment),
which is decoded whole.

`-layers merge` (the default) writes one quality layer.

`-layers keep` keeps the layers of the input, the way the WG1 guideline on
placeholder passes (*Guideline on Placeholder Passes and Multiple HT Sets in
HTJ2K codestreams*, WG1 N101237, section 6) recommends for a reversible
transcoder. Each packet adds to each code-block the number of coding passes it
added in the input:

- The passes before the block's last Part 1 cleanup pass become *placeholder
  passes* (ISO/IEC 15444-15, B.3). The packet headers count them, but they carry
  no bytes.
- The HT cleanup pass goes in the packet that held that last cleanup pass, and
  the HT SigProp and MagRef passes go in the packets of the Part 1 passes they
  stand for. When those two are in different layers, the refinement segment is
  split between them, and a decode without the MagRef layer reads the SigProp
  pass alone.
- In the first packet that includes a block, a multiple of three placeholder
  passes is replaced by as many more missing MSBs, which leaves at most two
  placeholder passes there, as the guideline recommends. When that would leave
  the packet with no pass of the block, the block keeps the number of missing
  MSBs of the input instead, which the guideline also allows.

The layer boundaries of the input are thus in the packet headers, and the
output can be transcoded back into a Part 1 codestream with its layers. There is
still one HT set per code-block (SINGLEHT). The output decodes to the same image
as with `merge`. It is 0.5% to 4% larger on the streams tested, for the packet
headers of the extra layers (10% with 64×64 tiles). A decode of only the first
layers is not the gradual refinement of the Part 1 file: a code-block appears
only from the layer that holds its last cleanup pass.

`keep` needs `-partial refine` (the default), and refuses a lossy stream with a
region of interest, whose blocks are coded below their last pass. A block whose
passes decode to zero has nothing to code and is left out, as with `merge`.

OpenJPEG (2.5.0 and 2.5.4 tried) does not read placeholder passes: it rejects
`keep` output that has them, as it rejects the guideline's own example files.
The guideline asks every HTJ2K decoder to handle placeholder passes (section 5);
until OpenJPEG does, use `merge` for files that OpenJPEG must read.

## Progression order

The transcoder writes every packet again, in the order of the output's COD.
`-order` sets that order: in the COD of the main header and in every COD of a
tile-part header. The packets are the same, in another order, so the output
decodes to the same image in every order, and to the same image at each
reduced resolution. PLT and the SOP sequence numbers follow the new order.
Writing the packets in another order takes other loops than reading them. So
the steps of each output tile's progression are counted, as the decoder counts
the input's, against the same budget (the larger of 2^26 and 64 per codestream
byte), and the transcode is refused before a packet is written once they pass
it.

As without `-order`, POC marker segments are not written, and each tile is
one tile-part. In a JP2 or JPH file only the codestream changes: the other
boxes (colour, resolution, XML, UUID, ...) are kept as they were, and a JPH
output has its own file type box (brand `jph `), so a profile brand of a JP2
input's file type box (`J2P0`, `J2P1`) is not carried over.

`-order` works with every `-partial` mode: the mode decides how each
code-block is coded, before any packet is written, and the order only where
its packets go. The code-blocks are coded the same in every order.

An order changes little with one quality layer (`-layers merge`, the default
for a Part 1 input): LRCP and RLCP are then the same order. It matters most
with `-layers keep`, or for an HTJ2K input, whose layers are kept by default.

**Profiles.** A codestream may declare a profile in Rsiz (bits 0-13; for an
HTJ2K codestream in the CPF marker segment): Profile 0 or 1, digital cinema,
broadcast, IMF. Some profiles require an order or tile-parts of their own
(digital cinema, for instance, CPRL and one tile-part per component). The
transcoder does not check the rules of each profile, so it refuses to change
the order of a codestream that declares a profile other than Profile 0 or 1.
With `-drop_profile` it changes the order and the output declares no profile
(Rsiz 0 for a Part 1 output; for an HTJ2K one a CPF of 1, or none for a Part 2
input). The output may then not meet the requirements of the input's profile.
Asking for the order the input already has is not a change: the profile is
kept.

In a Part 2 codestream (Rsiz bit 15), the other Rsiz bits are Part 2
capabilities, not a profile: its Rsiz holds no profile, and `-drop_profile`
keeps those bits. An HTJ2K output keeps them in its own Rsiz (with bit 14 set),
and has no CPF marker segment unless the input declares a profile in a PRF
marker segment (see below), which a Part 2 codestream may do.

For an HTJ2K input, the profile comes from its CPF marker segment (ISO/IEC
15444-15, A.6): CPFnum, read from all of its Pcpf words (the sum of
Pcpf_i × 2^(16(i−1)), less one), is bits 0-11 of the Part 1 Rsiz, or the number
of a PRF profile when those bits are 4095. So a CPFnum of 4095 or more is
refused as a PRF profile, and named so. The CPF of an HTJ2K input with a Part 2
Rsiz is read as a PRF profile only when its CPFnum is 4095 or more and is not
the input's Rsiz without bit 14 (the CPF that version 0.31.0 wrote, which
declares no profile). A CPF whose value is 0, which A.6 does not allow, is not
read.

The transcoder writes the profile of a PRF marker segment into the CPF of an
HTJ2K output (CPFnum = PRFnum), when the input's Rsiz allows a PRF (bits 0-11
4095, or bit 14 or 15 set, ISO/IEC 15444-1 A.5.3).

A PRF marker segment (ISO/IEC 15444-1:2019 and later) declares a profile
numbered 4096 or above, next to Rsiz. No such profile is Profile 0 or 1, so an
input with a PRF is refused, and with `-drop_profile` the warning names the PRF
profile. The profile is kept on a round trip, as an Rsiz profile is: an HTJ2K
output records it in its CPF and has no PRF (its Rsiz declares no profile
either), and a Part 1 output made from that CPF gets the PRF marker segment
again, with Rsiz 4095 (ISO/IEC 15444-1 A.5.3 allows a PRF in a Part 1
codestream only with that Rsiz) or with its Part 2 Rsiz. A PRF where A.5.3
allows none (a Part 1 Rsiz other than 4095) is not carried, and the PRF of an
HTJ2K input declares a profile of that codestream, not of its Part 1
codestream, so it is not kept either; both are still refused by `-order`.
With `-drop_profile` the output has no PRF. A PRF number past 64 bits, which
the transcoder cannot hold, is refused by `-order` as "a PRF profile past 64
bits"; its HTJ2K output gets the CPF of a value past 64 bits too, which goes
back to Part 1 as no profile.

Profile 0 and Profile 1 (Rsiz 1 and 2) are general-purpose restrictions from
ISO/IEC 15444-1 Amendment 1, now its Table A.45 (A.10; Rec. ITU-T T.800 has
the same text). Profile 0 is for maximum interchange, with tiles of 128x128 or
one tile, and Profile 1 for medium interchange; both need a resolution level of
at most 128x128. They are kept, with any order, because Table A.45 sets no
progression order. The rows of Profile 0 that concern what the transcoder
writes hold in every order:

- COD, COC, QCD and QCC in the main header only: `-order` sets the main
  header's COD, and a Profile 0 input has no other.
- No PPM or PPT: packet headers are written inline.
- A POC, if present, starts from resolution and component 0: no POC is
  written.
- The tile-parts with TPsot = 0 come first, in tile order: each tile is one
  tile-part, written in tile order.

Profile 1 restricts none of these. The rest (tile size and origin,
decomposition levels, code-block size and style, precincts, sub-sampling, RGN)
the order does not change. The Profile 0 and 1 conformance streams use all five
orders between them.

This was checked against Table A.45 of Rec. ITU-T T.800 (11/2015), which ITU
publishes free of charge with the text of ISO/IEC 15444-1:
<https://www.itu.int/rec/T-REC-T.800-201511-S>. The table is in A.10, "Codestream
restrictions conforming to this Recommendation | International Standard".

## HTJ2K to Part 1

For an HTJ2K input the tool writes a Part 1 codestream. Every code-block is
decoded to its quantisation indices, an HT block with its cleanup, SigProp and
MagRef passes and a Part 1 block of a mixed codestream with its own passes, and
coded again with the Part 1 block coder down to the same coding pass. A
decoder reconstructs the same image from the output as from the input.

- **Missing MSBs.** A Part 1 block's passes start at the cleanup pass of its
  top bit-plane, so the number of missing MSBs is that of the block's indices.
  An HT block may signal more (an HT encoder may turn placeholder passes into
  missing MSBs) or fewer; the passes are numbered from the indices' top
  bit-plane.
- **Layers** (`-layers keep`, the default). Each packet adds to each block the
  passes it added in the input. Placeholder passes become the Part 1 passes
  they stand for. The passes the input does not count (the bit-planes an HT
  encoder signalled as missing MSBs above the data) go into the block's first
  packet, and passes in all-zero bit-planes above the data are dropped. A cut
  inside a codeword segment keeps the shortest prefix of the coded data that
  decodes the passes before it; the last cut is terminated. Every layer
  therefore decodes, in a Part 1 decoder, to what the input's layers decode to.
  An HTJ2K file made from a Part 1 file with `-layers keep` goes back to the
  layers of that file: every code-block of the 22 Part 1 conformance streams
  that `keep` accepts comes back with the same passes in each layer and the
  same missing MSBs, and codestreams of `open_htj2k_enc` come back byte for byte
  when the transcode back is given their code-block switches with `-Cmodes`.
  `-layers merge` writes one layer.
- **Code-block switches.** The output takes those of the input's code-block
  style (bits 0-5), or those of `-Cmodes`. An HT code-block uses only CAUSAL,
  which is kept: it changes the samples a SigProp pass visits, so a layer cut
  after a SigProp pass decodes differently without it. The Part 1 switches an
  earlier Part 1 to HTJ2K transcode dropped can be given back with `-Cmodes`;
  they change the bytes, not the decoded image.
- **Header.** Rsiz is the input's without bit 14. Unless that is a Part 2
  Rsiz (bit 15), which holds no profile, its profile comes from the input's CPF
  marker segment, read from all of its words as ISO/IEC 15444-15 A.6 defines
  it: CPFnum, the value less one, is the profile of the corresponding Part 1
  codestream (Rsiz bits 0-11). A CPFnum of 4096 or more is a profile given in a
  PRF marker segment, which is written again: the output gets Rsiz 4095 and a
  PRF marker segment with that number, or, for a Part 2 Rsiz, the Rsiz as it is
  and the PRF (unless the CPF is that Rsiz, as the transcoder wrote it up to
  0.31.0). A CPFnum of 4095 declares no profile. A CPF whose value is 0 is not
  read: the Rsiz is kept. The CAP and CPF marker segments are not written. The
  other marker segments are handled as in the other direction (POC and PPM are
  not written, PLT and TLM are written again).

The output is smaller than the input: 61-96% of it on the HTJ2K conformance
streams, 92% for the median one (MQ coding is more compact than HT). The
frames of [Size and speed](#size-and-speed), coded with HT by
`open_htj2k_enc`, become byte for byte the Part 1 codestreams the encoder makes
with `Cmodes=0` (same machine and timing; peak memory 36 MB and 72 MB for the
lossless ones):

| HTJ2K input | Input | Output | Transcode, 1 / 2 / 32 threads |
|---|---:|---:|---:|
| 3840×2160 12-bit, lossless | 8.22 MB | 6.51 MB (79%) | 867 / 294 / 62 ms |
| 3840×2160 12-bit, `Qfactor=90` | 1.14 MB | 1.01 MB (88%) | 150 / 53 / 13 ms |
| 4096×2160 16-bit, lossless | 20.5 MB | 18.4 MB (90%) | 2033 / 691 / 112 ms |
| 4096×2160 16-bit, `Qfactor=90` | 0.76 MB | 0.68 MB (89%) | 113 / 40 / 14 ms |

All 40 HTJ2K conformance streams (`ds0_ht_*`, `ds1_ht_*` and the mixed
`ds0_hm_*`) transcode. 35 decode to the image of the input, pixel for pixel.
The other five have a region of interest whose code-blocks are coded above
their last bit-plane (lossy, or bounded by the magnitude bound B). This
library's HT and Part 1 decoders reconstruct those coefficients differently
from the same indices: by one level on ds0_ht_03_b11 and ds0_ht_15_b11, and by
up to 590 levels of 4095 in one component of ds0_ht_06, where both decodes are
within the conformance tolerance of p0_06, the Part 1 stream it was made from.

Refused, with a message: an HTJ2K input with more than one HT set per
code-block (MULTIHT), Part 2 DFS or ATK marker segments, a CAP marker segment
with capabilities besides Part 15, and a code-block that would take more than
65535 bytes with the Part 1 block coder.

## Reordering without changing the format

With `-keep_format` a Part 1 codestream stays a Part 1 codestream and an HTJ2K
codestream stays an HTJ2K codestream (the library's `transcode_reorder()`).
The code-blocks are not decoded: each keeps its coded data, coding passes and
missing MSBs as they are, and the packets are written again from them, in the
order of `-order`. The output therefore decodes to exactly the image of the
input, in every order, and layer by layer with `-layers keep`, the default:
each packet gives each code-block the passes it gave it in the input. With
`-layers merge` all the passes of a code-block go into the one quality layer,
which also changes nothing in the full image.

- **Header.** The code-block style, Rsiz, and the CAP, CPF and PRF marker
  segments are kept as they are; `-order` changes the COD of the main header
  and of any tile-part header, and `-layers merge` its number of layers.
- **Profiles.** `-order` is refused for a profile as without `-keep_format`
  (see [Progression order](#progression-order)); `-drop_profile` drops it from
  Rsiz, and from the CPF or the PRF marker segment.
- **What is written again.** As in the other two ways: POC marker segments are
  not written, the packet headers of PPM and PPT marker segments go into the
  packets, each tile is one tile-part, PLT and TLM are written again, and SOP
  and EPH markers are kept. So the output is not the input byte for byte even
  in the input's order; a digital cinema codestream, whose tile-parts follow
  its components, is refused with `-order` (or loses its profile with
  `-drop_profile`).
- **HTJ2K.** An HT code-block keeps its placeholder passes. A codestream that
  mixes HT and Part 1 code-blocks keeps them as they are, each with its own
  segments. A code-block of more than one HT set (MULTIHT) is refused, as in
  the other direction.
- **Files.** A JP2 or JPH input gives a file of the same type when the output
  is named so: the signature, the file type box and the other boxes are kept
  as they are, only the codestream changes. It gives the codestream alone
  for a `.j2c` or `.j2k` output. Two kinds of box are not kept as they should
  be, as for the JPH output of a Part 1 input: a second codestream box is left
  out, and a codestream index box (`cidx`) is copied unchanged although its
  offsets belong to the input's codestream. A JPX file (brand `jpx `), which
  can hold several codestreams, gives the codestream alone; `.jpx` and `.jpf`
  outputs are refused.

## Memory and limits

The input and the output are held whole in memory. The tiles are transcoded one
after the other and each is freed before the next, so a tiled image needs about
the input plus the output plus one tile. An image of one tile needs three to four
times the input.

| 6144×6144 RGB, lossless, 43 MB codestream | Peak memory |
|---|---|
| 36 tiles of 1024×1024 | 96 MB |
| one tile | 169 MB |

The input must

- have no Part 2 DFS or ATK marker segments (refused),
- be less than 4 GB (the codestream reader keeps 32-bit positions; refused with
  a message),
- describe tiles whose state stays within the decoder's memory budget: the
  larger of 256 MiB, 512 bytes per codestream byte and 2 bytes per image sample.
  The state of a tile is that of the input tile (its precincts, and the
  code-blocks its packets have data for) and of the output tile, which holds
  every code-block of the tile with two bytes per quality layer. A header that
  declares more (tens of thousands of layers over many small code-blocks, say)
  is refused as not supported.

A tile that has no tile-part in the input is left out of the output, as the
input leaves it out. A codestream with no tile-part at all is refused.

## Interoperability

The output was decoded in full with OpenJPEG 2.5.4 and compared with the Part 1
decode: 43 conformance, generated and JP2 streams are pixel-identical. OpenJPEG's
HT decoder does not support RGN, so the four RGN conformance streams it
cannot read (p0_03, p0_06, p0_13, p0_15) fail there, not in this library
(OpenJPEG 2.5.4: "We do not support ROI in decoding HT codeblocks"). OpenJPEG
does not read the placeholder passes of `-layers keep` either (see
[Layers](#layers)).

`-order` was checked with OpenJPEG 2.5.4 by
`tests/tools/transcoder_order_opj_check.py`, on the conformance streams and on
nine streams of `open_htj2k_enc` (Part 1 with 3 to 12 layers, precincts, tiles,
SOP/EPH and every code-block switch; HTJ2K), in both directions, both layer
modes and the five orders:

- Full and `-r 1` decodes: in all 670 cases that OpenJPEG reads, the output
  decodes as the output without `-order` does. It reads neither in the other
  115 (placeholder passes, or RGN in HT code-blocks).
- Layer by layer (`opj_decompress -l n` for every n), on Part 1 outputs: an
  HTJ2K input in each order, and a Part 1 input with layers taken to HTJ2K with
  `-layers keep` in each order and back. All 330 cases decode, layer by layer,
  as without `-order`; the 95 round trips also as the Part 1 input.
- The `-layers keep` HTJ2K output that OpenJPEG does not read, taken back to
  Part 1 in the input's order, is byte for byte the round trip without
  `-order` (Rsiz aside), in all 95 cases.

OpenJPEG 2.4 decodes the Part 1 output of every HTJ2K test input (the 40
conformance streams and the round trips). A Part 1 conformance stream taken to
HTJ2K with `-layers keep` and back decodes in OpenJPEG as the original does, on
all 22 that `keep` accepts.

## Library use

```cpp
#include "transcoder.hpp"

std::vector<uint8_t> in = /* a Part 1 codestream or JP2 file, plus 16 readable bytes after it */;
std::vector<uint8_t> out;

open_htj2k::transcode_options opt;
opt.input_padded = true;                       // in.data() + in.size() .. +16 are readable
opt.num_threads  = 0;                          // all hardware threads
opt.partial_plane = open_htj2k::transcode_partial_plane::refine;
opt.layers       = open_htj2k::transcode_layers::merge;  // keep: the input's layers
opt.jph_output   = false;                      // true: a JPH file
opt.progression  = open_htj2k::transcode_progression::input;  // or lrcp, rlcp, rpcl, pcrl, cprl
opt.drop_profile = false;                      // true: change the order of a profiled input anyway
uint64_t dropped = 0;
opt.dropped_profile = &dropped;                // optional: the profile dropped (PRF number, UINT64_MAX past 64 bits, else Rsiz), 0 if none
open_htj2k::transcode_stats stats;
opt.stats        = &stats;

open_htj2k::transcode_part1_to_htj2k(in.data(), in.size() - 16, out, opt);  // throws std::exception
```

Without `input_padded` the transcoder copies the input first. The
function throws, with a message, on input it does not transcode.

The other direction:

```cpp
open_htj2k::transcode_to_part1_options opt1;
opt1.input_padded     = true;
opt1.layers           = open_htj2k::transcode_layers::keep;  // default; merge: one layer
opt1.code_block_style = -1;  // the input's switches; or e.g. 0x01 | 0x10 (BYPASS | ERTERM)
if (open_htj2k::transcode_input_is_htj2k(in.data(), in.size() - 16))
  open_htj2k::transcode_htj2k_to_part1(in.data(), in.size() - 16, out, opt1);
```

The same format, in another order:

```cpp
open_htj2k::transcode_reorder_options ro;
ro.input_padded = true;
ro.progression  = open_htj2k::transcode_progression::rpcl;
ro.layers       = open_htj2k::transcode_layers::keep;  // default; merge: one layer
ro.file_output  = false;  // true: a JP2/JPH input gives the same file, its boxes kept
open_htj2k::transcode_reorder(in.data(), in.size() - 16, out, ro);  // Part 1 or HTJ2K, as the input
```

## Tests

`ctest -L transcoder` runs the transcoder tests (decode-compare round trips on
the Part 1 and HTJ2K conformance streams and on streams made with
`open_htj2k_enc`, in both layer modes and both directions; Part 1 to HTJ2K and
back, byte for byte for codestreams of the encoder; `-keep_format` in both
formats, the five orders and both layer modes, decoded as the input; marker and
colour-space checks, refused inputs, a fuzzer-found stream). They are built with
the rest of the tests.
