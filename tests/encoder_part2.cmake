# ISO/IEC 15444-2 (Part 2) encoder options: Cdfs, an arbitrary decomposition (DFS marker,
# Annex F), and Ckernel=irrev53, the irreversible 5/3 of Table G.4 (ATK marker).
#
# encode_part2_check covers the library: both entry points over decomposition shapes, wavelets,
# block coders, 4:4:4 and 4:2:2, offsets and tiles; the markers against values worked out from
# the standard's tables; and the refusals.
add_test(NAME enc_part2_check COMMAND encode_part2_check)

set(_P2_REF ${CMAKE_CURRENT_SOURCE_DIR}/conformance_data/references)
set(_P2_HEX ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_file_hex.cmake)
set(_P2_FAIL ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_enc_exit_failure.cmake)

# kodim23 (RGB, the colour transform on) through the command-line encoder: name, the imgcmp
# thresholds (largest error, MSE), then the encoder options.
function(_p2_kodim name pae mse)
  add_test(NAME enc_p2_${name} COMMAND open_htj2k_enc -i ${_P2_REF}/kodim23.ppm -o p2enc_${name}.j2c ${ARGN})
  add_test(NAME dec_p2_${name} COMMAND open_htj2k_dec -i p2enc_${name}.j2c -o p2enc_${name}.ppm)
  set_tests_properties(dec_p2_${name} PROPERTIES DEPENDS enc_p2_${name})
  add_test(NAME comp_p2_${name} COMMAND imgcmp p2enc_${name}.ppm ${_P2_REF}/kodim23.ppm ${pae} ${mse})
  set_tests_properties(comp_p2_${name} PROPERTIES DEPENDS dec_p2_${name})
endfunction()
# Lossless: levels in both directions then horizontal ones; horizontal only with the Part 1
# block coder.
_p2_kodim(dfs_rev 0 0 Creversible=yes Cdfs=B,B,H,H,H)
_p2_kodim(dfs_rev_h_part1 0 0 Creversible=yes Cdfs=H Cmodes=0)
# Lossy at Qstep=0.002: about 56 dB on this image, as the dyadic 9/7 (an error of 2 and an MSE
# of 0.16); the thresholds leave room for rounding differences between platforms.
_p2_kodim(dfs_irrev97 4 0.25 Cdfs=B,B,H,H,H Qstep=0.002)
_p2_kodim(irrev53 4 0.25 Ckernel=irrev53 Qstep=0.002)
_p2_kodim(dfs_irrev53 4 0.25 Ckernel=irrev53 Cdfs=B,B,H,H,H Qstep=0.002)
_p2_kodim(dfs_irrev53_part1 4 0.25 Ckernel=irrev53 Cdfs=B,B,H,H,H Qstep=0.002 Cmodes=0)

# Main-header markers of the irreversible 5/3 with B,B,H,H,H, as ISO/IEC 15444-2 defines them:
#  SIZ  FF51 002F, Rsiz C0A0: bit 15 (Part 2 capabilities), bit 14 (a CAP marker follows, for
#       HT), bit 7 (whole-sample symmetric kernels), bit 5 (arbitrary decomposition styles);
#  DFS  FF72 0007 (Ldfs = 5 + ceil(5 / 4)): Sdfs 0001, Idfs 05, then two bits a level, finest
#       first, from the MSB, 1 both directions and 2 horizontal: 01 01 10 10 | 10 00 00 00 =
#       5A 80 (Table A.25);
#  ATK  FF79 0013 (Latk = 5 + Natk + 4 (1 + 2) = 19): Satk 4A02 (index 2, Coeff_Typ 2 = float32
#       in bits 8-10, Filt_Cat WS bit 11, irreversible: bit 12 clear, minit 0: bit 13 clear,
#       Exten WS bit 14), Katk 1.0 = 3F800000, Natk 02, then LCatk 01 with 0.25 = 3E800000 and
#       LCatk 01 with -0.5 = BF000000 (Table G.4: alpha_1 = 1/4, alpha_0 = -1/2, signalled from
#       the last lifting step to the first);
#  COD  FF52 000C: Scod 00, SGcod 00000101 (LRCP, one layer, the colour transform), NL 05, 64x64
#       code-blocks 04 04, HT 40, transformation 02 (the ATK index);
#  COC  FF53 0009, one a component: Ccoc 00, Scoc 00, SPcoc 81 (DFS index 1, Table A.9bis),
#       04 04 40 02.
add_test(NAME check_p2_dfs_irrev53_markers
         COMMAND ${CMAKE_COMMAND} -DFILE=p2enc_dfs_irrev53.j2c
                 "-DHEX=ff51002fc0a0;ff7200070001055a80;ff7900134a023f80000002013e80000001bf000000;ff52000c00000001010504044002;ff53000900008104044002;ff53000901008104044002;ff53000902008104044002"
                 -P ${_P2_HEX})
set_tests_properties(check_p2_dfs_irrev53_markers PROPERTIES DEPENDS enc_p2_dfs_irrev53)
# The 9/7 with B,B,H,H,H: Rsiz C020 (no kernel bit); the COD and COC transformation byte 00.
add_test(NAME check_p2_dfs_irrev97_markers
         COMMAND ${CMAKE_COMMAND} -DFILE=p2enc_dfs_irrev97.j2c
                 "-DHEX=ff51002fc020;ff7200070001055a80;ff52000c00000001010504044000;ff53000900008104044000"
                 -P ${_P2_HEX})
set_tests_properties(check_p2_dfs_irrev97_markers PROPERTIES DEPENDS enc_p2_dfs_irrev97)

# The use these options serve: 4:2:2, three components, levels B,B,H,H,H, HT code-blocks of
# 512x8, a precinct size for each resolution, PRCL, one layer and Cht_refine, with the
# irreversible 5/3 and the 9/7.  The inputs are the 3840x2160 12-bit pictures of the Part 2
# decoder conformance tests.  Measured: 2.3 bpp and 72 to 74 dB (irrev53), 1.1 bpp and 82 to
# 84 dB (9/7); the thresholds are an MSE below 2 and an error of at most 16.
set(_P2_4K ${_P2_REF}/p2_dfs_irv-0.pgx,${_P2_REF}/p2_dfs_irv-1.pgx,${_P2_REF}/p2_dfs_irv-2.pgx)
foreach(_k irrev53 irrev97)
  add_test(NAME enc_p2_4k422_${_k}
           COMMAND open_htj2k_enc -i ${_P2_4K} -o p2enc_4k422_${_k}.j2c Cdfs=B,B,H,H,H "Cblk={8,512}"
                   Corder=PRCL "Cprecincts={16,256}{8,512}{4,512}{4,256}{4,128}{4,64}" Cht_refine=1
                   Ckernel=${_k} Qstep=0.0005 Cycc=no)
  add_test(NAME dec_p2_4k422_${_k} COMMAND open_htj2k_dec -i p2enc_4k422_${_k}.j2c -o p2enc_4k422_${_k}.pgx)
  set_tests_properties(dec_p2_4k422_${_k} PROPERTIES DEPENDS enc_p2_4k422_${_k})
  foreach(_c 0 1 2)
    add_test(NAME comp_p2_4k422_${_k}_c${_c}
             COMMAND imgcmp p2enc_4k422_${_k}_0${_c}.pgx ${_P2_REF}/p2_dfs_irv-${_c}.pgx 16 2)
    set_tests_properties(comp_p2_4k422_${_k}_c${_c} PROPERTIES DEPENDS dec_p2_4k422_${_k})
  endforeach()
endforeach()
# Rsiz C0A0, and a CAP marker for Parts 2 and 15: FF50 000A, Pcap 40020000 (bits 30 and 17 for
# Parts 2 and 15), Ccap2 4000 (PRCL, Table A.49), then Ccap15.
add_test(NAME check_p2_4k422_irrev53_markers
         COMMAND ${CMAKE_COMMAND} -DFILE=p2enc_4k422_irrev53.j2c
                 "-DHEX=ff51002fc0a0;ff50000a400200004000;ff7200070001055a80;ff7900134a023f80000002013e80000001bf000000"
                 -P ${_P2_HEX})
set_tests_properties(check_p2_4k422_irrev53_markers PROPERTIES DEPENDS enc_p2_4k422_irrev53)

# What the command line refuses, with the message it gives.
set(_P2_SRC ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/dwt_levels_src.pgm)
foreach(_case "dfs_vertical;Cdfs=B,V;vertically only"
              "dfs_both_after_horizontal;Cdfs=H,B;after a horizontal-only level"
              "dfs_unknown;Cdfs=B,X;unknown Cdfs entry"
              "dfs_too_many;Clevels=2;Cdfs=B,H,H;3 DFS levels were given for 2"
              "kernel_unknown;Ckernel=irrev95;unknown Ckernel"
              "kernel_contradicts_reversible;Creversible=yes;Ckernel=irrev53;contradicts Creversible"
              "dfs_qfactor;Cdfs=B,H;Qfactor=90;not Qfactor"
              "irrev53_qfactor;Ckernel=irrev53;Qfactor=90;not Qfactor"
              "dfs_derived;Cdfs=B,H;Qderived=yes;Qderived=no"
              "dfs_rate;Cdfs=B,H;-rate;2;target size"
              "irrev53_rate;Ckernel=irrev53;-rate;2;target size")
  list(GET _case 0 _t)
  list(REMOVE_AT _case 0)
  list(GET _case -1 _expect)
  list(REMOVE_AT _case -1)
  add_test(NAME enc_cli_p2_${_t} COMMAND ${CMAKE_COMMAND} -DENC=$<TARGET_FILE:open_htj2k_enc>
           "-DARGS=-i;${_P2_SRC};-o;cli_p2_${_t}.j2c;${_case}" "-DEXPECT=${_expect}" -P ${_P2_FAIL})
endforeach()
add_test(NAME enc_cli_p2_dfs_jp2 COMMAND ${CMAKE_COMMAND} -DENC=$<TARGET_FILE:open_htj2k_enc>
         "-DARGS=-i;${_P2_SRC};-o;cli_p2_dfs.jp2;Cmodes=0;Cdfs=B,H" "-DEXPECT=JP2" -P ${_P2_FAIL})
