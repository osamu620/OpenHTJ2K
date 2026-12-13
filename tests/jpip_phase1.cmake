# JPIP Phase 1, commit 1 — precinct-index ctests.
#
# Validates CodestreamIndex against two NASA Blue Marble derivatives that
# live in build/bin/ rather than conformance_data/, since the source PPM
# is too large to commit.  Both tests are skipped (status PASSED via
# WILL_FAIL FALSE + manual existence check) when the asset is absent.

set(_JPIP_BIN_DIR ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

# ── VBAS codec (ISO/IEC 15444-9 §A.2.1) ──
# Self-contained: round-trip / interop / reject cases live inside the exe.
add_test(NAME jpip_vbas_codec COMMAND jpip_vbas_check)

# ── JPIP HTTP request/response formatting (§C.1–C.4, §D.2) ──
add_test(NAME jpip_http_format COMMAND jpip_http_check)

# ── JPIP sessions/channels: per-cid cache model, transport negotiation,
#    type lists, qid echo, cclose, comps ranges (§B.2, §C.3, §C.9) ──
add_test(NAME jpip_session COMMAND jpip_session_check)

# ── TCP socket loopback (Phase 3 transport layer) ──
add_test(NAME jpip_tcp_loopback COMMAND jpip_tcp_check)

# ── Transfer-Encoding: chunked round-trip (issue #297) ──
# Spawns a hand-rolled chunked HTTP responder on a localhost port,
# drives JpipClient::fetch, and verifies the client's chunked decoder
# recovers the JPP-stream bit-for-bit.
add_test(NAME jpip_chunked_roundtrip COMMAND jpip_chunked_check)

# Both jpip_tcp_loopback and jpip_chunked_roundtrip bind a fixed TCP port
# on 127.0.0.1 (kTestPort=19283 / 19285 in tests/tools/jpip_*_check/main.cpp).
# RESOURCE_LOCK serializes them against each other under `ctest -j` so two
# concurrent runs can't EADDRINUSE; RUN_SERIAL TRUE additionally pauses the
# whole suite while these run, so a TIME_WAIT residue from a prior test in
# the same `ctest` invocation can't collide.  Without these properties
# `ctest -j` on a fast CI runner intermittently reports "bind: address
# already in use" on the second test to start.
set_tests_properties(jpip_tcp_loopback jpip_chunked_roundtrip
  PROPERTIES
    RESOURCE_LOCK jpip_loopback_ports
    RUN_SERIAL    TRUE)

# ── StreamingJppParser split-at-every-offset stress (issue #297) ──
# For every possible two-chunk split of a real JPP-stream, verifies that
# StreamingJppParser reconstructs the same DataBinSet the one-shot parser
# produces.  Covers byte-at-a-time feeding and reset() reuse too.
add_test(NAME jpip_streaming_parser_p0_04
         COMMAND jpip_streaming_parser_check ${CONFORMANCE_DATA_DIR}/p0_04.j2k)
add_test(NAME jpip_streaming_parser_ht_01
         COMMAND jpip_streaming_parser_check ${CONFORMANCE_DATA_DIR}/ds0_ht_01_b11.j2k)

# ── JPP-stream message header codec (§A.2 + Tables A.1, A.2) ──
# Self-contained: round-trip + spec §A.3.2.2 byte-identical interop +
# dependent-form behaviour + rejection cases.
add_test(NAME jpip_message_codec COMMAND jpip_message_check)

# ── Header data-bin emitters (§A.3.5 main-header / §A.3.3 tile-header /
# §A.3.6 metadata-bin 0).  Validates against any conformance asset.
add_test(NAME jpip_emitter_p0_04
         COMMAND jpip_emitter_check ${CONFORMANCE_DATA_DIR}/p0_04.j2k)
add_test(NAME jpip_emitter_ht_01
         COMMAND jpip_emitter_check ${CONFORMANCE_DATA_DIR}/ds0_ht_01_b11.j2k)

# ── JPP-stream parser → DataBinSet.  Emit the three header bins from
# an asset, parse the stream back, verify each bin's accumulated bytes.
add_test(NAME jpip_parser_p0_04
         COMMAND jpip_parser_check ${CONFORMANCE_DATA_DIR}/p0_04.j2k)
add_test(NAME jpip_parser_ht_01
         COMMAND jpip_parser_check ${CONFORMANCE_DATA_DIR}/ds0_ht_01_b11.j2k)

# ── Precinct data-bin emitter + packet locator.  Exercises the
# decoder's new packet-observer hook and proves every precinct's
# bytes round-trip through the full emit → parse pipeline.
add_test(NAME jpip_precinct_p0_04
         COMMAND jpip_precinct_check ${CONFORMANCE_DATA_DIR}/p0_04.j2k)
add_test(NAME jpip_precinct_ht_01
         COMMAND jpip_precinct_check ${CONFORMANCE_DATA_DIR}/ds0_ht_01_b11.j2k)

# ── Full JPP-stream round-trip: emit every data-bin, parse it back,
# reassemble a sparse codestream, decode both original and reassembled,
# and verify pixel-identical output across every component.  Conformance
# assets all use LRCP progression (v1 reassembler rejects that — the
# harness treats UnsupportedProgression as a pass and only exercises the
# emit+parse path).  The foveation asset is PCRL and exercises the full
# reassemble → decode path; it's auto-skipped when the asset is absent.
add_test(NAME jpip_assembler_p0_04
         COMMAND jpip_assembler_check ${CONFORMANCE_DATA_DIR}/p0_04.j2k)
add_test(NAME jpip_assembler_ht_01
         COMMAND jpip_assembler_check ${CONFORMANCE_DATA_DIR}/ds0_ht_01_b11.j2k)
if (EXISTS "${_JPIP_BIN_DIR}/land_shallow_topo_1920_fov.j2c")
    add_test(NAME jpip_assembler_land1920_fov
             COMMAND jpip_assembler_check ${_JPIP_BIN_DIR}/land_shallow_topo_1920_fov.j2c)
endif()

# ── Decoder precinct-filter sanity (§M.4.1 partial-decode plumbing) ──
# Exercises the public openhtj2k_decoder::set_precinct_filter hook against a
# Part-1 and a Part-15 conformance stream.  The assets live under
# conformance_data/ so these tests always run.
#
#   --identity : keep-every-precinct filter → byte-identical to no-filter.
#   --empty N  : drop-every-precinct filter → uniform field with peak-absolute
#                spread ≤ N per component.  9/7 lossy + ICT needs N=4 to
#                absorb inverse-colour-transform rounding of a (0,0,0) input.
add_test(NAME jpip_pd_identity_p0_04
         COMMAND jpip_partial_decode_check ${CONFORMANCE_DATA_DIR}/p0_04.j2k --identity)
add_test(NAME jpip_pd_empty_p0_04
         COMMAND jpip_partial_decode_check ${CONFORMANCE_DATA_DIR}/p0_04.j2k --empty 4)
add_test(NAME jpip_pd_identity_ht_01
         COMMAND jpip_partial_decode_check ${CONFORMANCE_DATA_DIR}/ds0_ht_01_b11.j2k --identity)
add_test(NAME jpip_pd_empty_ht_01
         COMMAND jpip_partial_decode_check ${CONFORMANCE_DATA_DIR}/ds0_ht_01_b11.j2k --empty 4)

# ── 31 and 32 DWT levels, the most the spec allows ──
# The precinct index and the view-window resolver divide coordinates by
# 2^(NL - r) and 2^r*, which reach 2^32, where a 32-bit shift is undefined (the
# UBSan CI job reports it; some builds divided by 1 instead).
# dwt31_levels.j2c / dwt32_levels.j2c (tests/data, 61 x 47, one component,
# maximal precincts) have one precinct per resolution: NL + 1 in all.
#   down 1x1  r* = 6 (61 x 47 -> 1 x 1): resolutions 0 .. NL - 6 remain.
#   up 1x1    r* = NL: only the LL resolution remains.
#   up 2x2    r* = 5 (2 x 2 is the smallest frame of at least 2 x 2).  An old
#             build that divided by 1 at r = 32 took r* = 32 here.
#   closest   r* = 6, the first discard level whose frame is 1 x 1.
#   offset    an offset beyond the canvas on the r* = 5 grid (2^27 + 1 times 32
#             overflowed 32 bits back into the image): no precinct.
set(_JPIP_LEVELS_DIR ${CMAKE_CURRENT_SOURCE_DIR}/tests/data)
foreach(_nl 31 32)
  set(_f ${_JPIP_LEVELS_DIR}/dwt${_nl}_levels.j2c)
  math(EXPR _all "${_nl} + 1")
  math(EXPR _down "${_nl} - 5")
  math(EXPR _up2 "${_nl} - 4")
  add_test(NAME jpip_idx_dwt${_nl}_total COMMAND jpip_index_check ${_f} --total ${_all})
  add_test(NAME jpip_vw_dwt${_nl}_full COMMAND jpip_index_check ${_f} --vw 61,47,0,0,61,47=${_all})
  add_test(NAME jpip_vw_dwt${_nl}_down COMMAND jpip_index_check ${_f} --vw 1,1,0,0,1,1,down=${_down})
  add_test(NAME jpip_vw_dwt${_nl}_up COMMAND jpip_index_check ${_f} --vw 1,1,0,0,1,1,up=1)
  add_test(NAME jpip_vw_dwt${_nl}_up2 COMMAND jpip_index_check ${_f} --vw 2,2,0,0,1,1,up=${_up2})
  add_test(NAME jpip_vw_dwt${_nl}_closest COMMAND jpip_index_check ${_f} --vw 1,1,0,0,1,1=${_down})
  add_test(NAME jpip_vw_dwt${_nl}_offset COMMAND jpip_index_check ${_f} --vw 2,2,134217729,0,1,1,up=0)
  add_test(NAME jpip_precinct_dwt${_nl} COMMAND jpip_precinct_check ${_f})
  add_test(NAME jpip_pd_identity_dwt${_nl} COMMAND jpip_partial_decode_check ${_f} --identity)
  add_test(NAME jpip_pd_empty_dwt${_nl} COMMAND jpip_partial_decode_check ${_f} --empty 0)
endforeach()

# The index holds every tile-component up front (about 450 bytes each).  A 144-byte
# main header with 65535 one-sample tiles and 17 components (1114095 tile-components)
# made it take 465 MB, and with a few thousand components a 6 KB header asked for
# tens of GB.  It is rejected above 2^20 tile-components (65535 tiles x 16).
add_test(NAME jpip_idx_too_many_tile_components
         COMMAND jpip_index_check ${_JPIP_LEVELS_DIR}/jpip_too_many_tile_components.j2c --total 0)
set_tests_properties(jpip_idx_too_many_tile_components PROPERTIES
    PASS_REGULAR_EXPRESSION "65535 tiles x 17 components exceed the 1048576 tile-components"
    TIMEOUT 60)

# A COC marker that refers to a DFS decomposition (ISO/IEC 15444-2) carries a DFS index
# where the level count would be.  The index read SPcoc[0] = 0xff as 255 levels and looped
# over the resolutions with an 8-bit counter that never passed 255: a 102-byte codestream
# (or a main-header data-bin a server sends to a client) hung it.  The index does not
# support DFS and refuses such a codestream.
add_test(NAME jpip_idx_coc_dfs
         COMMAND jpip_index_check ${_JPIP_LEVELS_DIR}/jpip_coc_dfs_index.j2c --total 0)
set_tests_properties(jpip_idx_coc_dfs PROPERTIES
    PASS_REGULAR_EXPRESSION "DFS decompositions \\(ISO/IEC 15444-2\\) are not supported"
    TIMEOUT 60)

# The client rebuilds a sparse codestream from the data-bins it holds, with one byte for
# every packet it has no data for: a count the main header alone decides, and the main
# header comes from the server.  An 82-byte header (16384 x 16384 in 2 x 2 precincts, two
# layers: 2^27 packets) asks for 128 MB, and with 65535 layers for terabytes; a response
# of 254 bytes found by fuzzing took 1.6 GB and 20 s.  Past 2^26 packets and resolutions
# the image is refused as not supported.  A conformance codestream's header alone is
# rebuilt (its packets all empty).
add_test(NAME jpip_client_reassembly_bound
         COMMAND jpip_index_check ${_JPIP_LEVELS_DIR}/jpip_client_reassembly_bound.j2c
                 --client-reassembly refused)
set_tests_properties(jpip_client_reassembly_bound PROPERTIES TIMEOUT 60)
add_test(NAME jpip_client_reassembly_header_only
         COMMAND jpip_index_check ${CONFORMANCE_DATA_DIR}/ds0_ht_01_b11.j2k --client-reassembly ok)
# A codestream of several layers, which v1 does not support, gets every delivered data-bin once
# for each layer: jpip_client_layer_repeats.j2c (81 bytes) declares 65535 layers over one 8 x 8
# tile, so a bin of 2 KB would be copied to 134 MB.  Past 64 MiB of copies the image is refused;
# a bin of one byte is rebuilt, and a single-layer codestream gets its bins once, however large.
add_test(NAME jpip_client_reassembly_layer_repeats
         COMMAND jpip_index_check ${_JPIP_LEVELS_DIR}/jpip_client_layer_repeats.j2c
                 --client-reassembly refused --client-bin 2048)
add_test(NAME jpip_client_reassembly_layer_repeats_small
         COMMAND jpip_index_check ${_JPIP_LEVELS_DIR}/jpip_client_layer_repeats.j2c
                 --client-reassembly ok --client-bin 1)
add_test(NAME jpip_client_reassembly_single_layer_bin
         COMMAND jpip_index_check ${CONFORMANCE_DATA_DIR}/ds0_ht_01_b11.j2k
                 --client-reassembly ok --client-bin 1000000)
set_tests_properties(jpip_client_reassembly_layer_repeats jpip_client_reassembly_layer_repeats_small
                     jpip_client_reassembly_single_layer_bin PROPERTIES TIMEOUT 60)


# ── Asset 1: full-resolution NASA Blue Marble (LRCP, default precincts) ──
# Each (t, c) → NL+1 = 6 resolutions, each holding exactly one precinct
# because PPx=PPy=15 (max) covers the whole resolution.  3 components ×
# 6 resolutions = 18 precincts total.
if (EXISTS "${_JPIP_BIN_DIR}/land_shallow_topo_21600.j2c")
    add_test(NAME jpip_idx_land21600_total
             COMMAND jpip_index_check ${_JPIP_BIN_DIR}/land_shallow_topo_21600.j2c
                     --total 18)
    add_test(NAME jpip_idx_land21600_per_res
             COMMAND jpip_index_check ${_JPIP_BIN_DIR}/land_shallow_topo_21600.j2c
                     --per-res 0,0=1,1,1,1,1,1
                     --per-res 0,1=1,1,1,1,1,1
                     --per-res 0,2=1,1,1,1,1,1)
endif()

# ── Asset 2: 1920×1920 foveation demo (PCRL, 64×64 precincts) ──
# Per-component breakdown for canvas 1920×1920, NL=5, PPx=PPy=64:
#   r=0 (LL,    60×60): npw=1  nph=1  →   1
#   r=1 (      120×120): npw=2  nph=2  →   4
#   r=2 (      240×240): npw=4  nph=4  →  16
#   r=3 (      480×480): npw=8  nph=8  →  64
#   r=4 (      960×960): npw=15 nph=15 → 225
#   r=5 (full 1920×1920): npw=30 nph=30 → 900
# Per component total = 1210; × 3 components = 3630.
if (EXISTS "${_JPIP_BIN_DIR}/land_shallow_topo_1920_fov.j2c")
    add_test(NAME jpip_idx_land1920_total
             COMMAND jpip_index_check ${_JPIP_BIN_DIR}/land_shallow_topo_1920_fov.j2c
                     --total 3630)
    add_test(NAME jpip_idx_land1920_per_res
             COMMAND jpip_index_check ${_JPIP_BIN_DIR}/land_shallow_topo_1920_fov.j2c
                     --per-res 0,0=1,4,16,64,225,900
                     --per-res 0,1=1,4,16,64,225,900
                     --per-res 0,2=1,4,16,64,225,900)

    # ── view-window resolver (§C.4 + §M.4.1) ──
    # Full-image at full resolution → every precinct.
    add_test(NAME jpip_vw_land1920_full_res
             COMMAND jpip_index_check ${_JPIP_BIN_DIR}/land_shallow_topo_1920_fov.j2c
                     --vw 1920,1920,0,0,1920,1920=3630)
    # Empty region (sx=sy=0) is treated as whole-image, per §C.4.4.
    add_test(NAME jpip_vw_land1920_empty_region
             COMMAND jpip_index_check ${_JPIP_BIN_DIR}/land_shallow_topo_1920_fov.j2c
                     --vw 1920,1920,0,0,0,0=3630)
    # Half-res whole image — r*=1 drops r=5 (900/component).  310·3 = 930.
    add_test(NAME jpip_vw_land1920_half_res
             COMMAND jpip_index_check ${_JPIP_BIN_DIR}/land_shallow_topo_1920_fov.j2c
                     --vw 960,960,0,0,960,960=930)
    # Round-down at fx=800 → r*=2 (480).  Kept r=0..3: 1+4+16+64=85, ×3 = 255.
    add_test(NAME jpip_vw_land1920_round_down
             COMMAND jpip_index_check ${_JPIP_BIN_DIR}/land_shallow_topo_1920_fov.j2c
                     --vw 800,800,0,0,800,800,down=255)
    # Round-up at fx=800 → r*=1 (960).  Region sx=800 on fx'=960 grid maps to
    # (0,0)..(1600,1600) on canvas — NOT the whole canvas.  717 precincts.
    add_test(NAME jpip_vw_land1920_round_up
             COMMAND jpip_index_check ${_JPIP_BIN_DIR}/land_shallow_topo_1920_fov.j2c
                     --vw 800,800,0,0,800,800,up=717)
    # 200×200 centred RoI at full res — foveation probe.  Per resolution at
    # r=0..5 with DWT over-fetch margin 8: 1, 4, 4, 4, 9, 16 per component
    # → 38·3 = 114.
    add_test(NAME jpip_vw_land1920_centre_roi
             COMMAND jpip_index_check ${_JPIP_BIN_DIR}/land_shallow_topo_1920_fov.j2c
                     --vw 1920,1920,860,860,200,200=114)
    # Same RoI, Y component only (comps=0).  Per-component total 38.
    add_test(NAME jpip_vw_land1920_centre_roi_yonly
             COMMAND jpip_index_check ${_JPIP_BIN_DIR}/land_shallow_topo_1920_fov.j2c
                     --vw "1920,1920,860,860,200,200,comps=0=38")
    # Corner 960×960 quadrant at full res — per component 225+64+16+4+4+1 = 314,
    # ×3 = 942 (includes DWT over-fetch at coarser resolutions).
    add_test(NAME jpip_vw_land1920_corner_quadrant
             COMMAND jpip_index_check ${_JPIP_BIN_DIR}/land_shallow_topo_1920_fov.j2c
                     --vw 1920,1920,0,0,960,960=942)

    # Partial-decode sanity on the 9/7 foveation asset (PAE ≤ 2 since Cycc=on).
    add_test(NAME jpip_pd_identity_land1920_fov
             COMMAND jpip_partial_decode_check
                     ${_JPIP_BIN_DIR}/land_shallow_topo_1920_fov.j2c --identity)
    add_test(NAME jpip_pd_empty_land1920_fov
             COMMAND jpip_partial_decode_check
                     ${_JPIP_BIN_DIR}/land_shallow_topo_1920_fov.j2c --empty 2)
endif()
