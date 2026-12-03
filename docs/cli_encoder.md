# `open_htj2k_enc` — encoder CLI reference

Part 15 (HTJ2K) and Part 1 (JPEG 2000) encoder; `Cmodes` selects the
block coder. Produces a raw codestream (`.j2c`, `.j2k`, `.jhc`, `.jphc`),
an HTJ2K JPH file (`.jph`, HT only) or a JPEG 2000 JP2 file (`.jp2`,
Part 1 only). Inputs:

- PGM (`P5`, one component) and PPM (`P6`, three components). The bit depth
  comes from `maxval`: 255 gives 8 bits, 4095 gives 12 and 65535 gives 16.
- PGX, one component per file. In a comma-separated list of PGX files, each
  component's subsampling (4:2:2, 4:2:0) follows from its file's dimensions.
- TIFF, if the build found libtiff: 8 or 16 bits per sample, RGB or
  grayscale, either planar configuration, single-strip or strip-compressed.
  Tiled TIFFs are not supported.

Full runtime help: `open_htj2k_enc -h`.

## Synopsis

```bash
open_htj2k_enc -i <input-image(s)> -o <output> [options...]
```

Multiple input files can be passed as a comma-separated list. For
example, to encode separate YCbCr component files:

```bash
open_htj2k_enc -i inputY.pgx,inputCb.pgx,inputCr.pgx -o output
```

`-o` takes the base name; the extension (in upper or lower case) decides
the container:

- `.j2c` / `.j2k` / `.jhc` / `.jphc` — the raw codestream, HTJ2K or Part 1
  (`Cmodes`).
- `.jph` — the JPH file format (ISO/IEC 15444-15), HT block coder only.
- `.jp2` — the JP2 file format (ISO/IEC 15444-1 Annex I), Part 1 block
  coder only (`Cmodes=0` or Part 1 mode switches), so any JPEG 2000 Part 1
  reader opens it.

## Options

### Tile and image structure

- `Stiles=Size`
  - Tile size in `{height,width}` format. Default is equal to the image size.
- `Sorigin=Size`
  - Offset from the reference grid origin to the image area. Default is `{0,0}`.
- `Stile_origin=Size`
  - Offset from the reference grid origin to the first tile. Default is `{0,0}`.

### DWT and codeblock structure

- `Clevels=Int`
  - Number of DWT decomposition levels. Valid range: 0–32. Default is **5**.
- `Creversible=yes|no`
  - `yes` for lossless mode, `no` for lossy mode. Default is **no**.
- `Ckernel=irrev97|rev53|irrev53`
  - The wavelet kernel. `irrev97` (the irreversible 9/7) and `rev53` (the reversible 5/3) are
    those of ISO/IEC 15444-1, the same as `Creversible=no` and `Creversible=yes`. `irrev53` is the
    irreversible 5/3 of ISO/IEC 15444-2 (Part 2, Table G.4), which the codestream defines in an ATK
    marker; Rsiz then carries the Part 2 bits 15 and 7 (whole-sample symmetric kernels). It is
    lossy and quantized with `Qstep`, not with `Qfactor` or `-rate`. Default follows
    `Creversible`; when both are given they must agree.
- `Cdfs=B|H[,B|H...]` (experimental)
  - An arbitrary decomposition (ISO/IEC 15444-2, Annex F): the direction of each DWT level,
    finest first. `B` transforms a level in both directions; `H` transforms it horizontally only,
    leaving one high band (HX) at that level and keeping the height for the next one. Levels past
    the last entry repeat it, so `Cdfs=B,H` with `Clevels=5` is B,H,H,H,H. The `B` levels must
    come before the `H` levels; vertical-only levels (`V`) are not supported yet.
  - The codestream gets a DFS marker, a COC marker for each component that refers to it, and
    Rsiz bits 15 and 5 (arbitrary decomposition styles). Each sub-band's step size is the base
    step over the square root of the energy of its synthesis basis, always expounded
    (`Qderived=yes` is refused). Not with `Qfactor`, `-rate` or `.jp2` output.
  - Works with every kernel, both block coders, tiles and image offsets. Memory: these
    decompositions are encoded from whole sub-band buffers instead of code-block rows, so a
    3840x2160 4:2:2 encode peaks at about 89 MB instead of 28 MB.
  - Example, 4:2:2 with code-blocks of 512x8: `Cdfs=B,B,H,H,H "Cblk={8,512}" Ckernel=irrev53`.
- `Cblk=Size`
  - Code-block size. Default is **{64,64}**.
- `Cprecincts=Size`
  - Precinct size. Must be a power of two.
- `Cycc=yes|no`
  - `yes` to apply RGB→YCbCr color space conversion. Default is **yes**.
- `Corder=<LRCP|RLCP|RPCL|PCRL|CPRL|PRCL>`
  - Progression order. Default is **LRCP**.
  - `PRCL` (position-resolution level-component-layer) is an ISO/IEC 15444-2 (Part 2) extension;
    selecting it sets bit-14 of `Ccap2` in the CAP marker (Table A.49). Not allowed in `.jp2`
    output, which carries a Part 1 codestream.
- `Cuse_sop=yes|no`
  - `yes` to insert SOP (Start Of Packet) marker segments. Default is **no**.
- `Cuse_eph=yes|no`
  - `yes` to insert EPH (End of Packet Header) markers. Default is **no**.
- `Cmodes=HT|0|<flags>`
  - Code-block coder and mode switches, as flags joined by `|` (quote the argument in a shell).
    `HT` (default) is the ISO/IEC 15444-15 (HTJ2K) block coder. Without `HT`, the ISO/IEC 15444-1
    (Part 1, EBCOT/MQ) block coder is used, so the codestream can be read by any JPEG 2000 decoder;
    Rsiz then carries no HT flag and no CAP marker is written. `0` is the Part 1 coder in its default
    mode. The Part 1 mode switches (ISO/IEC 15444-1 Table A.19) are:
    - `BYPASS` — the significance propagation and magnitude refinement passes from the fifth bit-plane
      on are written raw instead of through the MQ coder. Faster (about 20% at 12 bits and 50% at
      16 bits for lossless encoding) and a few percent larger.
    - `RESET` — the MQ context states are reset at the start of every coding pass.
    - `RESTART` — every coding pass is terminated, so each pass is its own codeword segment.
    - `CAUSAL` — vertically causal context formation: no context looks at the stripe below.
    - `ERTERM` — predictable termination, which lets a decoder detect corrupted segments.
    - `SEGMARK` — a segmentation symbol after every cleanup pass, for error detection.

    Example: `Cmodes="BYPASS|ERTERM"`. With `HT`, only `CAUSAL` may be added (`Cmodes="HT|CAUSAL"`).
    `.jph` output requires `HT`; `.jp2` output requires the Part 1 block coder (no `HT`).
- `Cht_refine=Int` (experimental, HT only)
  - Codes each HT code-block as one HT set of three passes: the HT cleanup pass `Int` bit-planes above
    the LSB, then the HT SigProp and HT MagRef passes of the plane below it (ISO/IEC 15444-15). Valid
    range: 0–30. Default is **0** (cleanup pass only). The planes below the refined one are not coded,
    and SigProp only reaches samples next to a significant one, so the result is not lossless, even with
    `Creversible=yes`. The value is lowered per code-block so that its cleanup pass keeps at least one
    significant sample; a code-block with no magnitude above 1 is coded with the cleanup pass alone.

### Quantization and quality

- `Qstep=Float`
  - Base step size for quantization. Valid range: `0.0 < Qstep <= 2.0`.
- `Qguard=Int`
  - Number of guard bits. Valid range: 0–7. Default is **1**.
- `Qderived=yes|no`
  - `yes` selects scalar-derived quantization: a single step size is
    signalled for the LL band and the other subband step sizes are
    derived from it. Default is **no** (scalar-expounded; each
    subband's step size is signalled explicitly).
- `Qfactor=Int`
  - Quality factor for lossy compression. Valid range: 0–100
    (100 = best quality).
  - When specified, `Qstep` is ignored. `Cycc` defaults to `yes`; disabling
    it on 3-component input only warns (Qfactor assumes YCbCr input).
  - Works with 1 to 4 components: gray, gray + alpha, colour, colour + alpha.
    The alpha channel is quantized like a gray-scale plane.
  - See [`qfactor.md`](qfactor.md) for how the factor maps to step sizes.
- `Qweights=visual|flat`
  - Visual weights of the `Qfactor` path. Default **visual**: the JPEG
    Qfactor guideline's per-subband weights, faded out from `Qfactor=65`
    to 97. `flat`: every subband weight is 1 at every Qfactor
    (MSE-optimal steps, for scientific or other non-visual data); without
    the MCT every component is independent. The Qfactor sets the reference
    step either way. With `flat`, `Qcsf`, `Qppd`, `Qzoom`, `Qctype` and
    `Qchromacsf` have no effect. Requires `Qfactor`.
- `Qcsf=legacy|mannos|daly` *(experimental)*
  - Visual-weighting model for the `Qfactor` path. Default **legacy**
    (the fixed tables of the JPEG Qfactor guideline, WG1N101553 v2). `mannos` /
    `daly` derive per-subband weights from an analytic contrast
    sensitivity function. Requires `Qfactor`.
- `Qppd=Float` *(experimental)*
  - Reference pixels-per-degree at zoom 1.0 for the analytic CSF.
    Default **72**.
- `Qzoom=Float` *(experimental)*
  - Display magnification; `> 1` is zoom-in, which flattens the
    weighting toward flat MSE-optimal quantization. Default **1.0**.
- `Qctype=T,T,T` *(experimental)*
  - Per-component role hints (`Y|Cb|Cr|generic`) for the analytic models
    when the input is pre-decorrelated YCbCr **without** an MCT — the
    sub-sampled 4:2:0 / 4:2:2 configuration, where the codestream cannot
    label channels itself. `Qctype=Y,Cb,Cr` selects the chroma CSF (with
    the component's sub-sampling frequency shift) for components 1 and 2.
    Default **generic** (luminance CSF).
- `Qchromacsf=chroma|luma` *(experimental)*
  - CSF shape used for `Cb`/`Cr` components: the low-pass chroma CSF
    (default) or the luminance CSF (`luma`), keeping the sub-sampling
    frequency mapping — an A/B switch separating shape from mapping.
  - See [`qfactor.md`](qfactor.md) for the analytic visual-weighting model.
- `Qscale=guideline|bits`
  - How the Qfactor scales with the sample precision. `guideline` (default):
    a Qfactor keeps about the same number of bits at every precision, as in the
    JPEG Qfactor guideline. `bits`: a Qfactor removes the same fraction of the
    precision at every bit depth, so 12- and 16-bit samples get finer steps
    (identical at 8 bits). With `Qweights=flat` as well, only the step changes.
    Requires `Qfactor`; `estimate_qfactor --scale bits` recovers the Qfactor of
    such files. An OpenHTJ2K extension, not part of the guideline.
  - See [`qfactor.md`](qfactor.md#precision-scaled-qfactor-qscalebits).

### Rate control

- `-rate Float[,Float...]` *(experimental)*
  - Target bit rate in bits per pixel of the image area: the codestream (without
    any JPH or JP2 boxes) takes at most `rate × width × height / 8` bytes, usually within
    a few bytes of it. Every code-block is cut at the truncation point that gives
    the least squared error over the whole image:
    - HT block coder (the default): after the cleanup pass of an HT set, its
      SigProp pass or its MagRef pass, at any bit-plane.
    - Part 1 block coder (`Cmodes=0` or its mode switches, all of which work):
      after any of its coding passes. The codeword is terminated there, so the
      codestream is one any JPEG 2000 decoder reads.
  - Quality layers (Part 1 block coder only): a comma-separated list of rates
    makes one quality layer per rate, in increasing order of rate whatever the
    order given. Layer `l` and the layers below it take at most the `l`-th lowest
    rate's bytes, so a decoder that stops after a layer (OpenJPEG `-l`, for
    example) gets an image at that rate. The layers are placed from the lowest,
    each at the least squared error given the layers below it. A code-block cut
    that a later layer continues ends at the shortest prefix of its codeword that
    decodes the passes so far; its last cut is terminated, as with one rate. On
    the images measured, each layer of a five-layer codestream is within 0.05 dB
    of a one-layer codestream at the same rate.
  - Requires `Creversible=no` (the default), the 9/7 and the dyadic
    decomposition (not `Ckernel=irrev53` or `Cdfs`); not with `Qfactor` or
    `Cht_refine`. `Qstep` is the finest step size it can reach; without it,
    `-rate` uses `1/2^(bit depth + 3)`.
  - The output does not depend on the number of threads. AVX2 and AVX-512 builds
    give the same codestream.
  - It works with tiles, with image offsets and in the streaming encoder. No
    wavelet samples are kept for the final cut. Each code-block is measured
    as soon as its wavelet coefficients are ready, and coded once at the
    passes that a running estimate of the threshold picks. Only the
    code-blocks that the final cut moves to a higher bit-plane are transcoded,
    from their coded passes.
  - While the estimate rests on few code-blocks, HT code-blocks are coded at a
    slope threshold up to √2 times lower than the estimate, which errs on the
    fine side: passes coded too fine can be moved to a higher bit-plane by the
    final cut, but passes coded too coarse cannot be refined.
  - Speed, on a 3840x2160 12-bit RGB image, against an encode at the fixed
    step size that gives the same size (whole-process time, Ryzen 9 9950X):
    - HT at 0.96 bpp takes about 1.2 times as long on all threads and 2.2
      times on one.
    - Part 1 at 1 bpp takes about 1.1 and 2.4 times as long.
  - Quality, measured as PSNR:
    - On the same 12-bit image, HT at 0.96 bpp gives 34.10 dB, against
      34.09 dB for the fixed step size of the same size. At 1 bpp, Part 1
      gives 35.23 dB and HT 34.32 dB.
    - The cut pays off most on content with large flat areas. On a 16-bit
      4096x2160 frame of *Elephants Dream* at 2 bpp, HT gives 87.0 dB, against
      74.1 dB for the fixed step size of the same size, and Part 1 gives
      92.1 dB.
    - Each layer of a five-layer Part 1 codestream is 0.02 to 0.05 dB above
      OpenJPEG's five-layer encode of the same image.

### JPH, JP2 and component layout

- `-jph_color_space RGB|YCC`
  - Declare the color space of the input components in the colour
    specification box of a `.jph` or `.jp2` file. Use `YCC` if the inputs
    are already in YCbCr.
- `.jph` and `.jp2` output take 1 to 4 components: gray, gray + alpha, RGB
  (or YCbCr) and RGB + alpha. The colour specification box declares
  greyscale for 1 and 2 components, and sRGB (sYCC with `YCC`) for 3 and 4.
  With 2 or 4 components the last one is written as an alpha channel
  (opacity), declared in a Channel Definition box. Components that differ
  in bit depth or signedness are listed in a Bits Per Component box.
- `.jp2` output carries a Part 1 codestream only: the HT block coder
  (`Cmodes=HT`, the default) and the Part 2 extensions (the progression order
  `PRCL`, `Ckernel=irrev53` and `Cdfs`) are refused; write HTJ2K into a `.jph`
  file instead.

### Runtime

- `-num_threads Int`
  - Number of threads. `0` (default) uses all available hardware threads.
- `-iter n`
  - Repeat encoding `n` times (benchmarking) and report the mean
    elapsed time. The input image is read only once and the output is
    written only once.

## Examples

```bash
# Lossless encode, default DWT / codeblock settings
open_htj2k_enc -i input.ppm -o out.j2c Creversible=yes

# Lossy encode at quality 90, write to JPH file format
open_htj2k_enc -i input.ppm -o out.jph Qfactor=90

# Lossy encode to 1 bit per pixel (experimental rate control)
open_htj2k_enc -i input.ppm -o out.j2c -rate 1

# Part 1 codestream in three quality layers: 0.25, 0.5 and 1 bit per pixel
open_htj2k_enc -i input.ppm -o out.j2c Cmodes=0 -rate 0.25,0.5,1

# Lossless Part 1 codestream in a JP2 file, readable by any JPEG 2000 decoder
open_htj2k_enc -i input.ppm -o out.jp2 Cmodes=0 Creversible=yes

# Encode YCbCr components into a JPH file with explicit color space
open_htj2k_enc -i Y.pgx,Cb.pgx,Cr.pgx -o out.jph -jph_color_space YCC

# Lossless encode with 6 DWT levels and RPCL progression
open_htj2k_enc -i input.ppm -o out.j2c Creversible=yes Clevels=6 Corder=RPCL

# Part 2: 4:2:2 components, two levels in both directions and three horizontal ones,
# 512x8 code-blocks and the irreversible 5/3
open_htj2k_enc -i y.pgx,cb.pgx,cr.pgx -o out.j2c Cdfs=B,B,H,H,H "Cblk={8,512}" Ckernel=irrev53 Qstep=0.001
```
