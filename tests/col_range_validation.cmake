# set_col_range correctness.  Decodes each fixture at full width as a reference,
# then with several narrow [col_lo, col_hi) column windows — asserts every
# in-window pixel is byte-identical to the reference.  The default mode validates
# the public set_col_range API on the line-based stream path.  The _reuse variant
# drives the single-tile reuse path, which is where the SIMD sub-range horizontal
# IDWT kernels (idwt_1d_filtr_irrev97_planar_sr_{avx2,avx512,neon,wasm}) actually
# run — that is the path the WASM JPIP viewer uses for zoomed regions.
# On the stream path a window skips the code-blocks (and, with several tile
# columns, the tiles) that do not meet it, widened by the synthesis filter's
# reach at each level; the IDWT keeps its full-width kernels there.

add_test(NAME cr_p0_04       COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/p0_04.j2k)
add_test(NAME cr_p0_05       COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/p0_05.j2k)
add_test(NAME cr_p0_06       COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/p0_06.j2k)
add_test(NAME cr_p0_ht_04_11 COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/ds0_ht_04_b11.j2k)
add_test(NAME cr_p0_ht_05_11 COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/ds0_ht_05_b11.j2k)
add_test(NAME cr_p0_ht_06_11 COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/ds0_ht_06_b11.j2k)
add_test(NAME cr_p0_ht_08_11 COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/ds0_ht_08_b11.j2k -reduce 1)
add_test(NAME cr_p1_ht_02_11 COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/ds1_ht_02_b11.j2k)
add_test(NAME cr_p1_ht_03_11 COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/ds1_ht_03_b11.j2k)

# Several tile columns: tiles outside the window are not decoded, the others get the window
# in their own columns.  16 x 16 tiles of 128 (HT and Part 1, three components), 8 x 8
# tiles, and 15 x 15 tiles of 37 x 37 (tiles that do not line up with the code-block grid
# of the next tile).  The narrow built-in window (37 columns) skips all but one or two tile
# columns.  These keep the full-width IDWT kernels.
add_test(NAME cr_tiles_ht_07     COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/ds0_ht_07_b11.j2k)
add_test(NAME cr_tiles_ht_07_r1  COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/ds0_ht_07_b11.j2k -reduce 1)
add_test(NAME cr_tiles_p0_07_r2  COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/p0_07.j2k -reduce 2)
add_test(NAME cr_tiles_ht_p1_04  COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/ds1_ht_04_b9.j2k)
add_test(NAME cr_tiles_ht_p1_05  COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/ds1_ht_05_b11.j2k)
add_test(NAME cr_tiles_p1_05_r1  COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/p1_05.j2k -reduce 1)

# Reuse-path variants — exercise the SIMD sub-range IDWT kernels on the
# single-tile reuse path (the path the WASM JPIP viewer uses).  This is the only
# path whose IDWT narrows to the window; the per-frame (non-reuse) path skips the
# code-blocks outside it but keeps the full-width kernels.  The reuse probe validates
# several strictly-interior windows per fixture, including one with an unaligned col_lo
# — that is what exercises the unaligned-load path in the vertical sub-range kernels (an
# aligned load faulted on AVX2 when col_lo - u0 was not a multiple of 8).
#
# The windowed (sub-range kernel) output is compared with the full-width (full kernel)
# reference byte-exactly, with every compiler.  A column window moves which columns of a
# row the vector kernels' scalar tails lift; where the vector kernels use fused
# multiply-add (AVX2, AVX-512, NEON), the tails round once through std::fmaf too, so a
# column gives the same result in a vector lane and in a tail.  With a plain scalar
# expression, which GCC and Clang contract to the fused form but MSVC does not, the
# windowed result drifted by 1 LSB in MSVC builds (x64 and ARM64; issue #627), and these
# tests were skipped there.
#
# History: cr_ht_06_reuse was briefly removed as flaky when the cached
# single-tile-reuse progression traversal dropped the quality layer (multi-layer
# streams re-parsed every packet as layer 0, non-deterministic across platforms);
# that was fixed.  The finest-level out-of-window columns were a second source of
# non-determinism (uninitialised ring memory), now zeroed in pull_line_ref.
add_test(NAME cr_p0_05_reuse    COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/p0_05.j2k -reuse)
add_test(NAME cr_ht_04_reuse    COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/ds0_ht_04_b11.j2k -reuse)
add_test(NAME cr_ht_05_reuse    COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/ds0_ht_05_b11.j2k -reuse)
add_test(NAME cr_ht_06_reuse    COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/ds0_ht_06_b11.j2k -reuse)
add_test(NAME cr_p1_ht_02_reuse COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/ds1_ht_02_b11.j2k -reuse)
add_test(NAME cr_p1_ht_03_reuse COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/ds1_ht_03_b11.j2k -reuse)

# Image origin and subsampling.  The window is given in output columns
# (0 = first output column) of a component without horizontal subsampling;
# the decoder has to move it onto each component's reference-grid position
# and scale it by XRsiz.  Before that was done, a nonzero origin left the last
# XOsiz columns of the window undecoded and a subsampled component was
# windowed over the wrong span (the p0_05 / ds0_ht_05 / ds0_ht_06 / ds1_ht_03
# cases above check the per-component span).  Fixtures: an odd origin with a
# subsampled component 0 (9/7, HT and Part 1), origin 4 with 4:1 and 1:1
# components (5/3), and a 4K stream with origin 128 (5/3).  The 4K case also
# runs the open-ended (col_hi = UINT32_MAX) window.
add_test(NAME cr_p1_ht_01_reuse COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/ds1_ht_01_b11.j2k -reuse -col 21 87)
add_test(NAME cr_p1_01_reuse    COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/p1_01.j2k -reuse -col 21 87)
add_test(NAME cr_p1_ht_07_reuse COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/ds1_ht_07_b11.j2k -reuse)
add_test(NAME cr_arri_origin_reuse COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/4KuF_H0L1_arri_1bpp.j2c -reuse)

# Windows that reach an edge of the component: from column 0, and to the right edge
# (col_hi past the width).  The kernels mirror the row there (PSE), in their scalar
# paths, which must round as the full-width kernels do.
add_test(NAME cr_ht_06_reuse_left   COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/ds0_ht_06_b11.j2k -reuse -col 0 37)
add_test(NAME cr_ht_06_reuse_right  COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/ds0_ht_06_b11.j2k -reuse -col 256 100000)
add_test(NAME cr_p0_04_reuse_left   COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/p0_04.j2k -reuse -col 0 200)
add_test(NAME cr_p0_04_reuse_right  COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/p0_04.j2k -reuse -col 100 100000)
add_test(NAME cr_p1_ht_02_reuse_left COMMAND col_range_compare ${CONFORMANCE_DATA_DIR}/ds1_ht_02_b11.j2k -reuse -col 0 37)
