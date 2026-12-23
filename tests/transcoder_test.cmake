# Tests of open_htj2k_transcode (Part 1 -> HTJ2K, and HTJ2K -> Part 1 for an HTJ2K input).  Included
# from the top-level CMakeLists.txt after decoder_conformance.cmake.  Most cases run
# tests/transcoder_roundtrip.cmake: decode the input, transcode it (1 and 2 threads, which must give the
# same bytes), decode the result and compare the images.
if(TARGET open_htj2k_transcode)
  set(_tc_driver ${CMAKE_CURRENT_SOURCE_DIR}/tests/transcoder_roundtrip.cmake)
  set(_tc_work   ${CMAKE_CURRENT_BINARY_DIR}/transcoder_tests)
  set(_tc_ref    ${CMAKE_CURRENT_SOURCE_DIR}/conformance_data/references)

  # tc_add(<name> [INPUT file | ENC_IN file ENC_ARGS a@@b [ENC_EXT jp2]] [OUT_EXT jph]
  #        [MODE identical|close|reject] [PAE n MSE x] [PATTERN regex])
  function(tc_add name)
    cmake_parse_arguments(A "" "INPUT;ENC_IN;ENC_ARGS;ENC_EXT;OUT_EXT;MODE;PAE;MSE;PATTERN;TRANS_ARGS" "" ${ARGN})
    set(_args -DDEC=$<TARGET_FILE:open_htj2k_dec> -DTRANS=$<TARGET_FILE:open_htj2k_transcode>
              -DWORK=${_tc_work}/${name})
    if(A_INPUT)
      list(APPEND _args -DINPUT=${A_INPUT})
    endif()
    if(A_ENC_ARGS)
      list(APPEND _args -DENC=$<TARGET_FILE:open_htj2k_enc> -DENC_IN=${A_ENC_IN} "-DENC_ARGS=${A_ENC_ARGS}")
      if(A_ENC_EXT)
        list(APPEND _args -DENC_EXT=${A_ENC_EXT})
      endif()
    endif()
    foreach(_k OUT_EXT MODE PAE MSE)
      if(A_${_k})
        list(APPEND _args -D${_k}=${A_${_k}})
      endif()
    endforeach()
    if(A_PATTERN)
      list(APPEND _args "-DPATTERN=${A_PATTERN}")
    endif()
    if(A_TRANS_ARGS)
      list(APPEND _args "-DTRANS_ARGS=${A_TRANS_ARGS}")
    endif()
    if(A_MODE STREQUAL "close")
      list(APPEND _args -DIMGCMP=$<TARGET_FILE:imgcmp>)
    endif()
    add_test(NAME tc_${name} COMMAND ${CMAKE_COMMAND} ${_args} -P ${_tc_driver})
    set_tests_properties(tc_${name} PROPERTIES LABELS transcoder)
  endfunction()

  # Part 1 conformance codestreams.  p0_03, p0_13 and p0_15 have RGN (region of interest), p0_06
  # a lossy one; p0_02 .. p1_03 have COC (some with another wavelet filter than the COD), p0_03,
  # p0_15 POC, p1_05 PPM and p1_04 tile-part header QCD segments.
  set(_tc_conf
      hifi_p1_02 p0_01 p0_02 p0_03 p0_04 p0_05 p0_07 p0_08 p0_09 p0_10 p0_11 p0_12 p0_13 p0_14
      p0_15 p0_16 p1_01 p1_02 p1_03 p1_04 p1_05 p1_06 p1_07)
  foreach(_c IN LISTS _tc_conf)
    tc_add(conf_${_c} INPUT ${CONFORMANCE_DATA_DIR}/${_c}.j2k)
  endforeach()
  # Lossy region of interest: the HT decoder places its mid-point differently for the region's
  # coefficients, so the result is close to the Part 1 decode, not identical (a few levels of 4095).
  tc_add(conf_p0_06 INPUT ${CONFORMANCE_DATA_DIR}/p0_06.j2k MODE close PAE 4 MSE 1)
  # A large lossless one.
  tc_add(conf_u10_part1_lossless INPUT ${CONFORMANCE_DATA_DIR}/u10_part1_lossless.j2c)
  # An output that cannot be written in full is an error (/dev/full: every write fails, no space left).
  if(EXISTS /dev/full)
    add_test(NAME tc_write_error COMMAND ${CMAKE_COMMAND} -DTRANS=$<TARGET_FILE:open_htj2k_transcode>
             -DINPUT=${CONFORMANCE_DATA_DIR}/p0_01.j2k -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/transcoder_write_error.cmake)
    set_tests_properties(tc_write_error PROPERTIES LABELS transcoder)
  endif()
  # The colour space of a JPH file made from a raw codestream: sRGB (EnumCS 16) by default, sYCC (18)
  # on request; the options that make no sense are refused.
  foreach(_v "default:" "ycc:-jph_color_space@@YCC" "rgb:-jph_color_space@@RGB")
    string(REPLACE ":" ";" _p "${_v}")
    list(GET _p 0 _n)
    list(GET _p 1 _a)
    if(_n STREQUAL "ycc")
      set(_enum 00000012)
    else()
      set(_enum 00000010)
    endif()
    add_test(NAME tc_colour_${_n} COMMAND ${CMAKE_COMMAND} -DTRANS=$<TARGET_FILE:open_htj2k_transcode>
             -DINPUT=${CONFORMANCE_DATA_DIR}/p0_04.j2k -DWORK=${_tc_work}/colour_${_n} -DOUT_EXT=jph
             "-DTRANS_ARGS=${_a}" "-DHEX=636f6c72010000${_enum}"
             -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/transcoder_markers.cmake)
    set_tests_properties(tc_colour_${_n} PROPERTIES LABELS transcoder)
  endforeach()
  tc_add(colour_ycc_j2c_refused INPUT ${CONFORMANCE_DATA_DIR}/p0_04.j2k MODE reject TRANS_ARGS "-jph_color_space@@YCC"
         PATTERN "JPH output only")
  tc_add(colour_ycc_grey_refused INPUT ${CONFORMANCE_DATA_DIR}/p0_01.j2k MODE reject OUT_EXT jph
         TRANS_ARGS "-jph_color_space@@YCC" PATTERN "three or four components")
  tc_add(colour_jp2_refused ENC_IN ${CMAKE_CURRENT_SOURCE_DIR}/conformance_data/references/kodim23.ppm
         ENC_ARGS "Cmodes=0" ENC_EXT jp2 MODE reject OUT_EXT jph TRANS_ARGS "-jph_color_space@@YCC"
         PATTERN "own colour specification")
  # Marker segments carried over: CRG (p0_03, main header), a COM in a tile-part header (p1_04, tile 29).
  add_test(NAME tc_keep_crg COMMAND ${CMAKE_COMMAND} -DTRANS=$<TARGET_FILE:open_htj2k_transcode>
           -DINPUT=${CONFORMANCE_DATA_DIR}/p0_03.j2k -DWORK=${_tc_work}/keep_crg "-DHEX=ff630006ff907f2e"
           -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/transcoder_markers.cmake)
  add_test(NAME tc_keep_tile_com COMMAND ${CMAKE_COMMAND} -DTRANS=$<TARGET_FILE:open_htj2k_transcode>
           -DINPUT=${CONFORMANCE_DATA_DIR}/p1_04.j2k -DWORK=${_tc_work}/keep_tile_com
           "-DHEX=ff64ffff0000ff4fff51;ff64001a0001437265617465642062792041776172652c20496e632e"
           -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/transcoder_markers.cmake)
  # p0_07 has PLT marker segments in its tile-part headers; the output has them again, for its own packets.
  add_test(NAME tc_plt COMMAND ${CMAKE_COMMAND} -DTRANS=$<TARGET_FILE:open_htj2k_transcode>
           -DINPUT=${CONFORMANCE_DATA_DIR}/p0_07.j2k -DWORK=${_tc_work}/plt "-DHEX=ff58"
           -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/transcoder_markers.cmake)
  set_tests_properties(tc_keep_crg tc_keep_tile_com tc_plt PROPERTIES LABELS transcoder)
  # The header of the output: Rsiz 0x4000 whatever the Part 1 profile of the input (p0_01 has
  # Profile 0, p1_04 Profile 1); the CAP flags RGN (bit 12) for an RGN marker segment, in the main
  # header (p0_13) or a tile-part header (p0_03), and HETEROGENEOUS (bit 11) for coding parameters in
  # a tile-part header (p0_03 RGN, p1_04 QCD); the input's CAUSAL switch in the code-block style
  # (p1_02: 0x48).
  function(tc_header name input hex)
    add_test(NAME tc_${name} COMMAND ${CMAKE_COMMAND} -DTRANS=$<TARGET_FILE:open_htj2k_transcode>
             -DINPUT=${CONFORMANCE_DATA_DIR}/${input}.j2k -DWORK=${_tc_work}/${name} "-DHEX=${hex}"
             -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/transcoder_markers.cmake)
    set_tests_properties(tc_${name} PROPERTIES LABELS transcoder)
  endfunction()
  tc_header(header_profile0 p0_01 "ff5100294000;ff5000080002000000")
  tc_header(header_rgn_main p0_13 "ff5000080002000010")
  tc_header(header_rgn_tile p0_03 "ff5000080002000018")
  tc_header(header_profile1_het p1_04 "ff5100294000;ff5000080002000008")
  # The profile of the input in a CPF marker segment (Pcpf = Rsiz + 1), for a transcode back: p1_04 has
  # Profile 1 (Rsiz 2).
  tc_header(header_cpf p1_04 "ff5900040003")
  tc_header(header_causal p1_02 "ff52001301000001010604044800")
  # A fuzzer's 610 byte stream whose SIZ declares about 28000 tiles, nearly all without a tile-part.
  # They are left out of the output; the transcoder once allocated 4 GB for them.
  tc_add(fuzz_many_empty_tiles INPUT ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/transcoder_many_empty_tiles.j2c)

  # 65,280 tiles of one sample each (a flat image, so the stream is small).  The input tile's state
  # counts against the decoder's memory budget; the transcoder once did not give it back after
  # each tile, so this valid stream was refused at about tile 58,000 as "not supported".
  file(MAKE_DIRECTORY ${_tc_work})
  file(WRITE ${_tc_work}/flat_255x256.ppm "P6\n255 256\n127\n")
  # (string(REPEAT) needs CMake 3.15; the project supports 3.13.)
  set(_tc_flat "@")
  while(1)
    string(LENGTH "${_tc_flat}" _tc_len)
    if(_tc_len GREATER_EQUAL 195840)
      break()
    endif()
    string(APPEND _tc_flat "${_tc_flat}")
  endwhile()
  string(SUBSTRING "${_tc_flat}" 0 195840 _tc_flat)
  file(APPEND ${_tc_work}/flat_255x256.ppm "${_tc_flat}")
  tc_add(many_tiles_budget ENC_IN ${_tc_work}/flat_255x256.ppm
         ENC_ARGS "Cmodes=0@@Creversible=yes@@Clevels=10@@Stiles={1,1}")
  set_tests_properties(tc_many_tiles_budget PROPERTIES TIMEOUT 600)

  # Part 1 streams of the OpenHTJ2K encoder: lossy ones of kodim23 (and of a 16-bit image) with
  # code-blocks cut inside a bit-plane, in tests/data/encoded (made by an earlier version), with
  # layers, every code-block style switch, block sizes, levels, tiles, SOP/EPH and a
  # precinct/progression change; and streams the encoder makes here: Qfactor and lossless.
  set(_K ${_tc_ref}/kodim23.ppm)
  set(_W ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/rgb16_full_range.ppm)
  set(_E ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/encoded)
  tc_add(gen_1bpp        INPUT ${_E}/p1_1bpp.j2c)
  tc_add(gen_025bpp      INPUT ${_E}/p1_025bpp.j2c)
  tc_add(gen_2bpp        INPUT ${_E}/p1_2bpp.j2c)
  tc_add(gen_layers3     INPUT ${_E}/p1_layers3.j2c)
  tc_add(gen_layers5     INPUT ${_E}/p1_layers5.j2c)
  tc_add(gen_bypass      INPUT ${_E}/p1_bypass.j2c)
  tc_add(gen_reset       INPUT ${_E}/p1_reset.j2c)
  tc_add(gen_restart     INPUT ${_E}/p1_restart.j2c)
  tc_add(gen_causal      INPUT ${_E}/p1_causal.j2c)
  tc_add(gen_erterm      INPUT ${_E}/p1_erterm.j2c)
  tc_add(gen_segmark     INPUT ${_E}/p1_segmark.j2c)
  tc_add(gen_all_modes   INPUT ${_E}/p1_all_modes.j2c)
  tc_add(gen_all_layers  INPUT ${_E}/p1_all_modes_layers3.j2c)
  tc_add(gen_qfactor     ENC_IN ${_K} ENC_ARGS "Cmodes=0@@Qfactor=50")
  tc_add(gen_lossless    ENC_IN ${_K} ENC_ARGS "Cmodes=0@@Creversible=yes")
  tc_add(gen_16bit       INPUT ${_E}/p1_16bit_2bpp.j2c)
  tc_add(gen_cblk32      INPUT ${_E}/p1_cblk32.j2c)
  tc_add(gen_levels2     INPUT ${_E}/p1_levels2.j2c)
  tc_add(gen_tiles       INPUT ${_E}/p1_tiles256.j2c)
  tc_add(gen_sop_eph     INPUT ${_E}/p1_sop_eph.j2c)
  tc_add(gen_rpcl_prec   INPUT ${_E}/p1_rpcl_prec256.j2c)

  # -layers keep: the layers of the input, kept with placeholder passes (WG1 N101237).  The decode must
  # be the Part 1 decode, and the output must not depend on the thread count.  The conformance streams
  # with more than one layer (p0_03 and p0_15 with RGN and POC, p0_07 with PLT, p0_08 with 30 layers,
  # p1_05 with PPM), and generated ones with layers and every code-block style switch.
  foreach(_c p0_02 p0_03 p0_05 p0_07 p0_08 p0_10 p0_15 p0_16 p1_01 p1_02 p1_03 p1_05)
    tc_add(layers_keep_${_c} INPUT ${CONFORMANCE_DATA_DIR}/${_c}.j2k TRANS_ARGS "-layers@@keep")
  endforeach()
  tc_add(layers_keep_gen3      INPUT ${_E}/p1_layers3.j2c TRANS_ARGS "-layers@@keep")
  tc_add(layers_keep_gen12     INPUT ${_E}/p1_layers12.j2c TRANS_ARGS "-layers@@keep")
  tc_add(layers_keep_all_modes INPUT ${_E}/p1_all_modes_layers12.j2c
         TRANS_ARGS "-layers@@keep")
  tc_add(layers_keep_tiles     INPUT ${_E}/p1_tiles64_layers4.j2c TRANS_ARGS "-layers@@keep")
  tc_add(layers_keep_rpcl_prec INPUT ${_E}/p1_rpcl_prec_layers4.j2c
         TRANS_ARGS "-layers@@keep")
  tc_add(layers_keep_sop_eph   INPUT ${_E}/p1_pcrl_sop_eph_layers4.j2c
         TRANS_ARGS "-layers@@keep")
  # The COD of the output keeps the 6 layers of p0_02, with the HT code-block style.
  add_test(NAME tc_layers_keep_cod COMMAND ${CMAKE_COMMAND} -DTRANS=$<TARGET_FILE:open_htj2k_transcode>
           -DINPUT=${CONFORMANCE_DATA_DIR}/p0_02.j2k -DWORK=${_tc_work}/layers_keep_cod "-DTRANS_ARGS=-layers@@keep"
           "-DHEX=ff52000c06000006000304044000" -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/transcoder_markers.cmake)
  set_tests_properties(tc_layers_keep_cod PROPERTIES LABELS transcoder)
  # What keep refuses: another -partial mode, a lossy stream with a region of interest; and a bad value.
  tc_add(layers_keep_partial_refused INPUT ${CONFORMANCE_DATA_DIR}/p0_02.j2k MODE reject
         TRANS_ARGS "-layers@@keep@@-partial@@drop" PATTERN "partial refine")
  tc_add(layers_keep_lossy_roi_refused INPUT ${CONFORMANCE_DATA_DIR}/p0_06.j2k MODE reject
         TRANS_ARGS "-layers@@keep" PATTERN "region of interest")
  tc_add(layers_bad_value_refused INPUT ${CONFORMANCE_DATA_DIR}/p0_02.j2k MODE reject
         TRANS_ARGS "-layers@@all" PATTERN "merge or keep")

  # -order: the progression order of the output.  The decode must be that of the input, in each order,
  # with the layers kept (a stream of the encoder, Rsiz 0, in LRCP with precincts), and from inputs with
  # POC (p0_15, Profile 0), PPM (p1_05, Profile 1) and an HTJ2K input (CPF: Profile 0), whose profiles
  # set no order, so they are kept; and from an input with a profile that may (2k digital cinema, Rsiz
  # 3: rsiz_cinema2k is p0_09 with Rsiz set to 3), with -drop_profile.
  foreach(_o RLCP RPCL PCRL CPRL)
    tc_add(order_${_o} INPUT ${_E}/p1_prec_layers4.j2c
           TRANS_ARGS "-layers@@keep@@-order@@${_o}")
  endforeach()
  set(_tc_data ${CMAKE_CURRENT_SOURCE_DIR}/tests/data)
  tc_add(order_poc_p0_15 INPUT ${CONFORMANCE_DATA_DIR}/p0_15.j2k TRANS_ARGS "-layers@@keep@@-order@@CPRL")
  tc_add(order_ppm_p1_05 INPUT ${CONFORMANCE_DATA_DIR}/p1_05.j2k TRANS_ARGS "-layers@@keep@@-order@@PCRL")
  tc_add(order_to_part1  INPUT ${CONFORMANCE_DATA_DIR}/ds0_ht_08_b16.j2k TRANS_ARGS "-order@@RPCL")
  tc_add(order_drop_profile INPUT ${_tc_data}/rsiz_cinema2k.j2k TRANS_ARGS "-order@@RPCL@@-drop_profile")
  # A profile other than Profile 0 or 1 may require an order of its own: refused without -drop_profile,
  # in both directions (rsiz_cinema2k_ht is the HTJ2K transcode of rsiz_cinema2k: CPF 4); and
  # -drop_profile alone is an error.
  tc_add(order_profile_refused INPUT ${_tc_data}/rsiz_cinema2k.j2k MODE reject
         TRANS_ARGS "-order@@RPCL" PATTERN "declares a profile.*-drop_profile")
  tc_add(order_profile_refused_ht INPUT ${_tc_data}/rsiz_cinema2k_ht.j2c MODE reject
         TRANS_ARGS "-order@@RPCL" PATTERN "declares a profile.*-drop_profile")
  tc_add(order_drop_profile_alone INPUT ${CONFORMANCE_DATA_DIR}/p0_01.j2k MODE reject
         TRANS_ARGS "-drop_profile" PATTERN "goes with -order")
  tc_add(order_bad_value INPUT ${CONFORMANCE_DATA_DIR}/p0_09.j2k MODE reject
         TRANS_ARGS "-order@@PRCL" PATTERN "LRCP, RLCP, RPCL, PCRL or CPRL")
  # The header.  p1_04 (Profile 1, LRCP) in RPCL: COD order 2, CPF 3 (Profile 1 kept); in its own
  # order: CPF 3.  ds0_ht_01 (CPF: Profile 0) in RPCL goes to Part 1 with Rsiz 1 (Profile 0 kept).
  # rsiz_cinema2k in RPCL with -drop_profile: CPF 1 (no profile); rsiz_cinema2k_ht to Part 1: Rsiz 0.
  # An optional fifth argument lists bytes the output must not contain.
  function(tc_order_header name input args hex)
    set(_nohex "")
    if(ARGC GREATER 4)
      set(_nohex "${ARGV4}")
    endif()
    add_test(NAME tc_${name} COMMAND ${CMAKE_COMMAND} -DTRANS=$<TARGET_FILE:open_htj2k_transcode>
             -DINPUT=${input} -DWORK=${_tc_work}/${name} "-DTRANS_ARGS=${args}"
             "-DHEX=${hex}" "-DNOHEX=${_nohex}" -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/transcoder_markers.cmake)
    set_tests_properties(tc_${name} PROPERTIES LABELS transcoder)
  endfunction()
  tc_order_header(order_header_profile1 ${CONFORMANCE_DATA_DIR}/p1_04.j2k "-order@@RPCL"
                  "ff52000c00020001000304044000;ff5900040003")
  tc_order_header(order_header_same ${CONFORMANCE_DATA_DIR}/p1_04.j2k "-order@@LRCP"
                  "ff52000c00000001000304044000;ff5900040003")
  tc_order_header(order_header_to_part1 ${CONFORMANCE_DATA_DIR}/ds0_ht_01_b11.j2k "-order@@RPCL"
                  "ff5100290001;ff52001001020001")
  tc_order_header(order_header_drop ${_tc_data}/rsiz_cinema2k.j2k "-order@@RPCL@@-drop_profile"
                  "ff52000c00020001000504044000;ff5900040001")
  tc_order_header(order_header_drop_to_part1 ${_tc_data}/rsiz_cinema2k_ht.j2c "-order@@RPCL@@-drop_profile"
                  "ff5100290000;ff52000c00020001000504040000")
  # The transcoder says when -drop_profile dropped a profile (rsiz_cinema2k in RPCL, either direction),
  # and not when it kept one (p1_04, Profile 1) or the order did not change (rsiz_cinema2k in LRCP).
  function(tc_order_warning name input args regex property)
    string(REPLACE "@@" ";" _args "${args}")
    add_test(NAME tc_${name} COMMAND $<TARGET_FILE:open_htj2k_transcode> -i ${input}
             -o ${CMAKE_CURRENT_BINARY_DIR}/tc_${name}.out ${_args})
    set_tests_properties(tc_${name} PROPERTIES LABELS transcoder ${property} "${regex}")
  endfunction()
  set(_tc_dropped "WARNING: the input's profile \\(Rsiz 0x0003\\) was dropped")
  tc_order_warning(order_drop_warning ${_tc_data}/rsiz_cinema2k.j2k "-order@@RPCL@@-drop_profile"
                   "${_tc_dropped}" PASS_REGULAR_EXPRESSION)
  tc_order_warning(order_drop_warning_ht ${_tc_data}/rsiz_cinema2k_ht.j2c "-order@@RPCL@@-drop_profile"
                   "${_tc_dropped}" PASS_REGULAR_EXPRESSION)
  tc_order_warning(order_no_warning_profile1 ${CONFORMANCE_DATA_DIR}/p1_04.j2k "-order@@RPCL@@-drop_profile"
                   "was dropped" FAIL_REGULAR_EXPRESSION)
  tc_order_warning(order_no_warning_same ${_tc_data}/rsiz_cinema2k.j2k "-order@@LRCP@@-drop_profile"
                   "was dropped" FAIL_REGULAR_EXPRESSION)
  # Files: -order in each file case (JP2 to JPH and to a codestream, a codestream to JPH, JPH to a Part 1
  # codestream); the decode is that of the input.  order_boxes.jp2 is p0_09 in a JP2 file with a colour,
  # a resolution and an XML box before the codestream and a UUID box after it: in RPCL its JPH output
  # keeps each of those boxes as it was, around a codestream in RPCL, under a 'jph ' file type box.
  tc_add(order_file_jp2_to_jph INPUT ${_E}/p1_prec_layers4.jp2 OUT_EXT jph
         TRANS_ARGS "-layers@@keep@@-order@@RPCL")
  tc_add(order_file_jp2_to_codestream INPUT ${_E}/p1_prec_layers4.jp2
         TRANS_ARGS "-layers@@keep@@-order@@PCRL")
  tc_add(order_file_raw_to_jph INPUT ${_E}/p1_prec_layers4.j2c OUT_EXT jph TRANS_ARGS "-order@@CPRL")
  tc_add(order_file_jph_to_part1 ENC_IN ${_K} ENC_ARGS "Qfactor=80@@Cprecincts={64,64},{32,32}" ENC_EXT jph
         TRANS_ARGS "-order@@RPCL")
  tc_add(order_file_boxes INPUT ${_tc_data}/order_boxes.jp2 OUT_EXT jph TRANS_ARGS "-order@@RPCL")
  add_test(NAME tc_order_file_boxes_header COMMAND ${CMAKE_COMMAND} -DTRANS=$<TARGET_FILE:open_htj2k_transcode>
           -DINPUT=${_tc_data}/order_boxes.jp2 -DWORK=${_tc_work}/order_file_boxes_header -DOUT_EXT=jph
           "-DTRANS_ARGS=-order@@RPCL"
           "-DHEX=00000014667479706a706820000000006a706820;0000000f636f6c720100000000001100;0000001a72657320;00000025786d6c203c6f726465722d746573743e6b6570743c2f6f726465722d746573743e;0000002c75756964000102030405060708090a0b0c0d0e0f;ff52000c00020001000504044000"
           -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/transcoder_markers.cmake)
  set_tests_properties(tc_order_file_boxes_header PROPERTIES LABELS transcoder)
  # -order with -partial drop and keep, whose output does not decode as the input: the output with
  # -order must decode as the output without it, and taken back to Part 1 in that output's order (LRCP,
  # the input's) be the same bytes (tests/transcoder_order_same.cmake).  The input is a lossy stream with
  # four layers, in which about half the code-blocks are cut part-way through a bit-plane; the default,
  # refine, is covered by the tests above.
  function(tc_order_same name trans_args order)
    add_test(NAME tc_${name} COMMAND ${CMAKE_COMMAND} -DDEC=$<TARGET_FILE:open_htj2k_dec>
             -DTRANS=$<TARGET_FILE:open_htj2k_transcode> -DINPUT=${_E}/p1_prec_layers4.j2c
             "-DTRANS_ARGS=${trans_args}" -DORDER=${order} -DBACK_ORDER=LRCP
             -DWORK=${_tc_work}/${name} -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/transcoder_order_same.cmake)
    set_tests_properties(tc_${name} PROPERTIES LABELS transcoder)
  endfunction()
  tc_order_same(order_partial_drop "-partial@@drop" RPCL)
  tc_order_same(order_partial_keep "-partial@@keep" PCRL)
  tc_order_same(order_partial_refine_layers "-partial@@refine@@-layers@@keep" CPRL)
  # A PRF marker segment declares a profile of 4096 or above, which may require an order of its own:
  # prf_part1.j2k is p0_09 with a PRF (profile 4096) after SIZ, prf_ht.j2c the HTJ2K transcode of p0_09
  # with one after CAP.  -order is refused without -drop_profile; with it the order changes, the
  # transcoder warns, and the output has no PRF, as without -order (the PRF of prf_part1.j2k, with Rsiz
  # 0, is not where 15444-1 A.5.3 allows one; that of prf_ht.j2c declares a profile of the HTJ2K
  # codestream, not of its Part 1 codestream), and no profile in CPF or Rsiz.  The input's own order (LRCP) is no change: no refusal, no warning.
  tc_add(order_prf_refused INPUT ${_tc_data}/prf_part1.j2k MODE reject TRANS_ARGS "-order@@RPCL"
         PATTERN "PRF profile 4096.*-drop_profile")
  tc_add(order_prf_refused_ht INPUT ${_tc_data}/prf_ht.j2c MODE reject TRANS_ARGS "-order@@RPCL"
         PATTERN "PRF profile 4096.*-drop_profile")
  tc_add(order_prf_drop INPUT ${_tc_data}/prf_part1.j2k TRANS_ARGS "-order@@RPCL@@-drop_profile")
  tc_add(order_prf_drop_ht INPUT ${_tc_data}/prf_ht.j2c TRANS_ARGS "-order@@RPCL@@-drop_profile")
  tc_order_warning(order_prf_warning ${_tc_data}/prf_part1.j2k "-order@@RPCL@@-drop_profile"
                   "WARNING: the input's profile \\(PRF profile 4096\\) was dropped" PASS_REGULAR_EXPRESSION)
  tc_order_warning(order_prf_same ${_tc_data}/prf_part1.j2k "-order@@LRCP" "was dropped|ERROR"
                   FAIL_REGULAR_EXPRESSION)
  tc_order_header(order_header_prf ${_tc_data}/prf_part1.j2k "-order@@RPCL@@-drop_profile"
                  "ff52000c00020001000504044000;ff5900040001" "ff5600040001")
  tc_order_header(order_header_prf_to_part1 ${_tc_data}/prf_ht.j2c "-order@@RPCL@@-drop_profile"
                  "ff5100290000;ff52000c00020001000504040000" "ff5600040001")
  tc_order_header(order_header_prf_default ${_tc_data}/prf_part1.j2k "" "ff5900040001" "ff5600040001")
  # The writer's steps.  order_steps.j2k (123 bytes, from a review of this feature) is one 8-bit
  # component, 65280 x 65280 with 255 x 255 sub-sampling, one tile, 8 levels, 1 x 1 precincts at
  # resolution 0 and empty packets, in LRCP.  order_steps_2c.j2k (2249 bytes) adds a second
  # component sub-sampled by 254 x 254, with 8 x 8 precincts at resolution 8 in both.  The
  # position-driven orders went over coordinates of the tile, every one at first (and refused
  # both files), then those a step apart that all precincts start at (8 for order_steps_2c,
  # 8160 x 8160 coordinates, still refused); they now go over the list of the precincts, and
  # both files transcode in each.  order_steps_layers.j2k (572 bytes) has 128 components
  # sub-sampled by 2 x 1 in tiles of one column from x = 1, so that its first tile has no sample,
  # with 32 levels and 65535 layers, in RPCL: its first tile is read in a pass over its
  # components and resolutions, which LRCP and RLCP with -layers keep made once for each layer,
  # and the writer refused it.  They now go over the resolutions that have precincts alone: the
  # first tile is written, and the second, with a sample of each component, is refused for its
  # 65535 layers of packets.
  foreach(_o RPCL PCRL CPRL)
    tc_add(order_steps_${_o} INPUT ${_tc_data}/order_steps.j2k TRANS_ARGS "-order@@${_o}")
    tc_add(order_steps_2c_${_o} INPUT ${_tc_data}/order_steps_2c.j2k TRANS_ARGS "-order@@${_o}")
    set_tests_properties(tc_order_steps_${_o} tc_order_steps_2c_${_o} PROPERTIES TIMEOUT 60)
  endforeach()
  foreach(_o LRCP RLCP)
    tc_add(order_steps_layers_${_o} INPUT ${_tc_data}/order_steps_layers.j2k MODE reject
           TRANS_ARGS "-order@@${_o}@@-layers@@keep"
           PATTERN "tile 1 declares [0-9]+ packets \\(65535 layers\\), more than the codestream can hold")
    set_tests_properties(tc_order_steps_layers_${_o} PROPERTIES TIMEOUT 60)
  endforeach()
  tc_add(order_steps_rlcp INPUT ${_tc_data}/order_steps.j2k TRANS_ARGS "-order@@RLCP")
  tc_add(order_steps_2c_rlcp INPUT ${_tc_data}/order_steps_2c.j2k TRANS_ARGS "-order@@RLCP")
  # A CPF marker segment declares the profile of an HTJ2K input's Part 1 codestream (15444-15, A.6):
  # CPFnum, from all its Pcpf words, less one, is a PRF profile from 4095 up.  The cpf_ files are
  # rsiz_cinema2k_ht.j2c with other Pcpf words: 1004 (CPFnum 4099), 4001 (16384), 8004 (32771) and
  # 0004 0001 (65539), each refused, with the profile named.  With -drop_profile, cpf_8004 goes to
  # Part 1 with Rsiz 0 and no PRF.  prf_part2.j2k is prf_part1.j2k with Rsiz
  # 0x8020 (Part 2): -drop_profile drops the PRF; the output keeps 0xC020 in its Rsiz, and has no
  # CPF, as a Part 2 input without a PRF.
  foreach(_c 1004:4099 4001:16384 8004:32771 0004_0001:65539)
    string(REPLACE ":" ";" _c "${_c}")
    list(GET _c 0 _w)
    list(GET _c 1 _n)
    tc_add(order_cpf_${_w}_refused INPUT ${_tc_data}/cpf_${_w}.j2c MODE reject TRANS_ARGS "-order@@RPCL"
           PATTERN "PRF profile ${_n}.*-drop_profile")
  endforeach()
  tc_order_header(order_header_cpf_part2 ${_tc_data}/cpf_8004.j2c "-order@@RPCL@@-drop_profile"
                  "ff5100290000;ff52000c00020001000504040000")
  tc_order_header(order_header_prf_part2 ${_tc_data}/prf_part2.j2k "-order@@RPCL@@-drop_profile"
                  "ff510029c020;ff52000c00020001000504044000" "ff5600040001;ff590004")
  # The CPF as 15444-15 A.6 defines it: CPFnum + 1 in Pcpf, CPFnum being the profile of the Part 1
  # codestream, Rsiz bits 0-11, or its PRF number (15444-1 A.5.3 allows a PRF when those bits are
  # 4095, or Rsiz bit 14 or 15 is set).  The Rsiz of a Part 2 codestream (bit 15) holds no profile:
  # its capability bits go into the HTJ2K output's Rsiz and back, and without a PRF it has no CPF.
  # rsiz_part2.j2k is p0_09 with Rsiz 0x8020; rsiz_part2_ht.j2c its HTJ2K transcode (Rsiz 0xC020, no
  # CPF); rsiz_part2_ht_old_cpf.j2c the same from 0.31.0, which wrote the whole Rsiz plus one (CPF
  # 0x8021): both go back to 0x8020, and take -order without -drop_profile.  rsiz_cinema2k_ht.j2c
  # (CPF 4) goes back to Rsiz 3; cpf_0004_0001.j2c (a PRF profile, 65539) to Rsiz 0x0FFF with a PRF
  # (Pprf 0xF004, 65539 - 4095); cpf_0000.j2c,
  # rsiz_cinema2k_ht.j2c with Rsiz 0x4003 and a CPF of 0 (not allowed), keeps its Rsiz, 0x0003, so
  # -order is refused, and -drop_profile gives Rsiz 0.
  # A PRF profile goes into the CPF: prf_rsiz_fff.j2k is prf_part1.j2k (PRF 4096) with Rsiz 0x0FFF,
  # and gets CPF 0x1001, or 1 with -drop_profile; prf_part2.j2k (Part 2, PRF 4096) gets CPF 0x1001
  # too, and prf_part2_ht.j2c, its HTJ2K transcode, is refused -order as PRF profile 4096.  An HTJ2K
  # output has no PRF: its Rsiz declares no profile, and the CPF holds it.  On the way back the PRF
  # is written again: prf_rsiz_fff_ht.j2c, the HTJ2K transcode of prf_rsiz_fff.j2k, goes back to Rsiz
  # 0x0FFF with PRF 4096, prf_part2_ht.j2c to 0x8020 with PRF 4096; -drop_profile removes the PRF
  # (and Rsiz 0x0FFF goes to 0).
  tc_order_header(cpf_part2_write ${_tc_data}/rsiz_part2.j2k "" "ff510029c020" "ff590004")
  tc_order_header(cpf_part2_restore ${_tc_data}/rsiz_part2_ht.j2c "" "ff5100298020")
  tc_order_header(cpf_part2_restore_old ${_tc_data}/rsiz_part2_ht_old_cpf.j2c "" "ff5100298020")
  tc_order_header(cpf_profile_restore ${_tc_data}/rsiz_cinema2k_ht.j2c "" "ff5100290003")
  tc_order_header(cpf_prf_restore_multiword ${_tc_data}/cpf_0004_0001.j2c "" "ff5100290fff;ff560004f004")
  tc_order_header(cpf_zero_not_read ${_tc_data}/cpf_0000.j2c "" "ff5100290003")
  tc_add(cpf_zero_order_refused INPUT ${_tc_data}/cpf_0000.j2c MODE reject TRANS_ARGS "-order@@RPCL"
         PATTERN "Rsiz 0x0003.*-drop_profile")
  tc_order_header(cpf_zero_order_drop ${_tc_data}/cpf_0000.j2c "-order@@RPCL@@-drop_profile"
                  "ff5100290000")
  tc_order_header(cpf_prf_write ${_tc_data}/prf_rsiz_fff.j2k "" "ff5100294000;ff5900041001" "ff560004")
  tc_order_header(cpf_prf_write_drop ${_tc_data}/prf_rsiz_fff.j2k "-order@@RPCL@@-drop_profile"
                  "ff5900040001;ff52000c00020001000504044000" "ff5600040001")
  tc_add(cpf_prf_refused INPUT ${_tc_data}/prf_rsiz_fff.j2k MODE reject TRANS_ARGS "-order@@RPCL"
         PATTERN "PRF profile 4096.*-drop_profile")
  tc_order_header(cpf_prf_part2_write ${_tc_data}/prf_part2.j2k "" "ff510029c020;ff5900041001")
  tc_add(cpf_prf_part2_refused INPUT ${_tc_data}/prf_part2_ht.j2c MODE reject TRANS_ARGS "-order@@RPCL"
         PATTERN "PRF profile 4096.*-drop_profile")
  tc_order_header(cpf_prf_part2_restore ${_tc_data}/prf_part2_ht.j2c "" "ff5100298020;ff5600040001")
  tc_order_header(cpf_prf_part2_restore_drop ${_tc_data}/prf_part2_ht.j2c "-order@@RPCL@@-drop_profile"
                  "ff5100298020" "ff560004")
  tc_order_header(prf_restore ${_tc_data}/prf_rsiz_fff_ht.j2c "" "ff5100290fff;ff5600040001")
  tc_order_header(prf_restore_drop ${_tc_data}/prf_rsiz_fff_ht.j2c "-order@@RPCL@@-drop_profile"
                  "ff5100290000;ff52000c00020001000504040000" "ff560004")
  tc_add(prf_restore_refused INPUT ${_tc_data}/prf_rsiz_fff_ht.j2c MODE reject TRANS_ARGS "-order@@RPCL"
         PATTERN "PRF profile 4096.*-drop_profile")
  tc_add(prf_roundtrip INPUT ${_tc_data}/prf_rsiz_fff.j2k)
  # Only the COD of the tile-part header changes its order (the main header's is RPCL already), so the
  # profile is dropped after the length of the main header was taken: prf_tile_cod_ht.j2c is
  # prf_rsiz_fff_ht.j2c, whose Part 1 output loses its PRF, and prf_part2_tile_cod.j2k is
  # prf_part2.j2k, whose HTJ2K output loses its CPF; in a JPH file the codestream box follows.
  tc_order_header(prf_tile_cod_drop ${_tc_data}/prf_tile_cod_ht.j2c "-order@@RPCL@@-drop_profile"
                  "ff5100290000;ff52000c00020001000504040000" "ff560004")
  tc_order_header(prf_part2_tile_cod_drop ${_tc_data}/prf_part2_tile_cod.j2k "-order@@RPCL@@-drop_profile"
                  "ff510029c020" "ff560004;ff590004")
  tc_add(prf_tile_cod INPUT ${_tc_data}/prf_tile_cod_ht.j2c TRANS_ARGS "-order@@RPCL@@-drop_profile")
  tc_add(prf_part2_tile_cod INPUT ${_tc_data}/prf_part2_tile_cod.j2k TRANS_ARGS "-order@@RPCL@@-drop_profile")
  tc_add(prf_part2_tile_cod_jph INPUT ${_tc_data}/prf_part2_tile_cod.j2k OUT_EXT jph
         TRANS_ARGS "-order@@RPCL@@-drop_profile")
  # A PRF number past 64 bits is read as UINT64_MAX, as a CPF past 64 bits is, so no other profile is
  # read in its place: prf_past64.j2k is prf_rsiz_fff.j2k with Pprf 0001 0000 0000 0000 0001
  # (4096 + 2^64), prf_wrap64.j2k with Pprf f006 ffff ffff ffff (2^64 + 5), which wrapped to 4096
  # and 5.  Both get the CPF of UINT64_MAX (0000 0000 0000 0000 0001), which goes back to Part 1 with
  # no profile (prf_past64_ht.j2c), and -order is refused, naming a PRF profile past 64 bits.
  tc_order_header(prf_past64_write ${_tc_data}/prf_past64.j2k "" "ff5100294000;ff59000c00000000000000000001"
                  "ff560004")
  tc_order_header(prf_wrap64_write ${_tc_data}/prf_wrap64.j2k "" "ff5100294000;ff59000c00000000000000000001"
                  "ff560004")
  tc_order_header(prf_past64_restore ${_tc_data}/prf_past64_ht.j2c "" "ff5100290000" "ff560004")
  tc_add(prf_past64_refused INPUT ${_tc_data}/prf_past64.j2k MODE reject TRANS_ARGS "-order@@RPCL"
         PATTERN "a PRF profile past 64 bits.*-drop_profile")
  tc_order_warning(prf_past64_warning ${_tc_data}/prf_past64.j2k "-order@@RPCL@@-drop_profile"
                   "WARNING: the input's profile \\(a PRF profile past 64 bits\\) was dropped"
                   PASS_REGULAR_EXPRESSION)
  tc_order_header(prf_past64_drop ${_tc_data}/prf_past64.j2k "-order@@RPCL@@-drop_profile" "ff5900040001"
                  "ff560004")
  tc_add(cpf_part2_order INPUT ${_tc_data}/rsiz_part2_ht_old_cpf.j2c TRANS_ARGS "-order@@RPCL")
  tc_add(cpf_part2_roundtrip INPUT ${_tc_data}/rsiz_part2.j2k)
  # A COD in a tile-part header takes the order too: marker_coc_tile_cod has a COD in the main header
  # and in tile 1's header, both LRCP and alike.  In RPCL the decode is that of the input, and no COD
  # is left in LRCP.
  tc_add(order_tile_cod INPUT ${_tc_data}/marker_coc_tile_cod.j2c TRANS_ARGS "-order@@RPCL")
  tc_order_header(order_header_tile_cod ${_tc_data}/marker_coc_tile_cod.j2c "-order@@RPCL"
                  "ff52000c06020001" "ff52000c06000001")

  # JP2 input, JPH output.
  tc_add(file_jp2_to_codestream INPUT ${_E}/p1_1bpp.jp2)
  tc_add(file_jp2_to_jph        INPUT ${_E}/p1_1bpp.jp2 OUT_EXT jph)
  tc_add(file_raw_to_jph        INPUT ${_E}/p1_1bpp.j2c OUT_EXT jph)

  # Inputs the transcoder must refuse, with an error and not a crash.
  tc_add(reject_part2      INPUT ${CONFORMANCE_DATA_DIR}/ATK_DFS_REV.j2c   MODE reject PATTERN "DFS/ATK")
  tc_add(reject_not_a_j2k  INPUT ${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt MODE reject PATTERN "neither a JP2")

  # The output tile is sized by the input's header.  It is an encoder tile, which builds every
  # code-block with its passes per layer (the decoder's tile builds the code-blocks its packets
  # have data for, without per-layer state), and it was not counted against the codestream's
  # memory budget:
  #  - 1024 x 1024 in 4 x 4 code-blocks with 65535 layers (112 bytes, HTJ2K): 11 GB of passes per
  #    layer; now refused as not supported, like a decode that would pass the budget;
  #  - 180 x 180 in 4 x 4 code-blocks with 32768 layers (97 bytes, HTJ2K), within the budget: the
  #    packet headers of the output took layers x layers steps per code-block (minutes).  Must
  #    transcode, to a codestream that decodes to the image of the input.
  tc_add(reject_output_tile_budget INPUT ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/security_layers_65535.j2c
         MODE reject PATTERN "output tile of the transcoder would take .* not supported")
  tc_add(many_layers_output INPUT ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/security_transcode_layers.j2c)
  set_tests_properties(tc_reject_output_tile_budget tc_many_layers_output PROPERTIES TIMEOUT 120)
  # An HT code-block of several layers that the block decoder refuses (113 bytes).  The
  # transcode ends with that error; the bytes the code-block owns used to be lost on the way
  # (64 bytes here, 4096 in larger blocks), which a build with LeakSanitizer reports.
  tc_add(reject_ht_block_error
         INPUT ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/security_transcode_ht_block_error.j2c
         MODE reject PATTERN "transcoding failed: Value of numbits = [0-9]+ is out of range")

  # HTJ2K -> Part 1.  The HTJ2K conformance codestreams, with one HT set per code-block (ds0_ht_*, ds1_ht_*)
  # and mixed HT and Part 1 code-blocks (ds0_hm_*): the Part 1 output must decode to the image of the
  # input.  Many have layers made with placeholder passes and more missing MSBs than the data have.
  set(_tc_ht_conf
      ds0_hm_06_b11 ds0_hm_06_b18 ds0_hm_15_b8 ds0_ht_01_b11 ds0_ht_02_b11 ds0_ht_02_b12 ds0_ht_03_b14
      ds0_ht_04_b11 ds0_ht_04_b12 ds0_ht_05_b11 ds0_ht_05_b12 ds0_ht_07_b11 ds0_ht_07_b15 ds0_ht_07_b16
      ds0_ht_08_b11 ds0_ht_08_b15 ds0_ht_08_b16 ds0_ht_09_b11 ds0_ht_10_b11 ds0_ht_11_b10 ds0_ht_12_b11
      ds0_ht_13_b11 ds0_ht_14_b11 ds0_ht_15_b14 ds0_ht_16_b11 ds1_ht_01_b11 ds1_ht_01_b12 ds1_ht_02_b11
      ds1_ht_02_b12 ds1_ht_03_b11 ds1_ht_03_b12 ds1_ht_04_b9 ds1_ht_05_b11 ds1_ht_06_b11 ds1_ht_07_b11)
  foreach(_c IN LISTS _tc_ht_conf)
    tc_add(to_part1_${_c} INPUT ${CONFORMANCE_DATA_DIR}/${_c}.j2k)
  endforeach()
  # Region of interest with code-blocks coded above their last bit-plane (lossy, or bounded by the
  # magnitude bound B): the HT and the Part 1 decoders of this library place the reconstruction of the
  # region's coefficients differently, so the decodes of the same indices are close, not identical.  For
  # ds0_ht_06 (from p0_06) both are within the conformance tolerance of p0_06.
  tc_add(to_part1_ds0_ht_03_b11 INPUT ${CONFORMANCE_DATA_DIR}/ds0_ht_03_b11.j2k MODE close PAE 1 MSE 0.01)
  tc_add(to_part1_ds0_ht_15_b11 INPUT ${CONFORMANCE_DATA_DIR}/ds0_ht_15_b11.j2k MODE close PAE 1 MSE 0.01)
  tc_add(to_part1_ds0_ht_06_b18 INPUT ${CONFORMANCE_DATA_DIR}/ds0_ht_06_b18.j2k MODE close PAE 635 MSE 11287)
  # HTJ2K made by the encoder: a JPH file, refinement passes (an HT stream cut after the SigProp or
  # MagRef passes, in tests/data/encoded), and one layer merged.
  tc_add(to_part1_file_jph  ENC_IN ${_K} ENC_ARGS "Qfactor=80" ENC_EXT jph)
  tc_add(to_part1_ht_1bpp   INPUT ${_E}/ht_1bpp.j2c)
  tc_add(to_part1_merge     INPUT ${CONFORMANCE_DATA_DIR}/ds0_ht_08_b16.j2k TRANS_ARGS "-layers@@merge")
  tc_add(to_part1_modes     INPUT ${CONFORMANCE_DATA_DIR}/ds0_ht_02_b12.j2k TRANS_ARGS "-Cmodes@@BYPASS|RESTART|ERTERM")
  # The header of the output: Rsiz from the CPF marker segment of the input (ds0_ht_01: Pcpf 2, so
  # Profile 0), and no CAP or CPF marker segment (SIZ is followed by COD); the input's CAUSAL switch and
  # 19 layers (ds1_ht_02); one layer with merge; the switches -Cmodes gives.
  tc_header(to_part1_header_rsiz ds0_ht_01_b11
            "ff4fff510029000100000080000000800000000000000000000000800000008000000000000000000001070101ff52")
  tc_header(to_part1_header_causal ds1_ht_02_b12 "ff52001301000013010604040800")
  add_test(NAME tc_to_part1_header_merge COMMAND ${CMAKE_COMMAND} -DTRANS=$<TARGET_FILE:open_htj2k_transcode>
           -DINPUT=${CONFORMANCE_DATA_DIR}/ds0_ht_02_b12.j2k -DWORK=${_tc_work}/to_part1_header_merge
           "-DTRANS_ARGS=-layers@@merge" "-DHEX=ff5200100700000100030404000077888888"
           -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/transcoder_markers.cmake)
  add_test(NAME tc_to_part1_header_modes COMMAND ${CMAKE_COMMAND} -DTRANS=$<TARGET_FILE:open_htj2k_transcode>
           -DINPUT=${CONFORMANCE_DATA_DIR}/ds0_ht_02_b12.j2k -DWORK=${_tc_work}/to_part1_header_modes
           "-DTRANS_ARGS=-Cmodes@@BYPASS|ERTERM" "-DHEX=ff5200100700000600030404110077888888"
           -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/transcoder_markers.cmake)
  set_tests_properties(tc_to_part1_header_merge tc_to_part1_header_modes PROPERTIES LABELS transcoder)
  # The options of the other direction, and outputs that cannot hold a Part 1 codestream, are refused.
  tc_add(to_part1_jph_refused INPUT ${CONFORMANCE_DATA_DIR}/ds0_ht_01_b11.j2k MODE reject OUT_EXT jph
         PATTERN "raw Part 1 codestream")
  tc_add(to_part1_partial_refused INPUT ${CONFORMANCE_DATA_DIR}/ds0_ht_01_b11.j2k MODE reject
         TRANS_ARGS "-partial@@drop" PATTERN "for a Part 1 input")
  tc_add(to_part1_bad_cmodes_refused INPUT ${CONFORMANCE_DATA_DIR}/ds0_ht_01_b11.j2k MODE reject
         TRANS_ARGS "-Cmodes@@BYPASS|FAST" PATTERN "unknown -Cmodes flag")
  tc_add(cmodes_part1_input_refused INPUT ${CONFORMANCE_DATA_DIR}/p0_01.j2k MODE reject
         TRANS_ARGS "-Cmodes@@BYPASS" PATTERN "for an HTJ2K input")

  # Part 1 -> HTJ2K (-layers keep) -> Part 1: every code-block must come back with its layers.  For
  # the codestreams in tests/data/encoded the result is the input, byte for byte (with the input's
  # code-block style); for the conformance ones, made by other encoders, the decode is that of the input.
  function(tc_back name)
    cmake_parse_arguments(A "BYTES" "INPUT;ENC_ARGS;BACK_ARGS" "" ${ARGN})
    set(_args -DDEC=$<TARGET_FILE:open_htj2k_dec> -DTRANS=$<TARGET_FILE:open_htj2k_transcode>
              -DWORK=${_tc_work}/back_${name})
    if(A_INPUT)
      list(APPEND _args -DINPUT=${A_INPUT})
    else()
      list(APPEND _args -DENC=$<TARGET_FILE:open_htj2k_enc> -DENC_IN=${_K} "-DENC_ARGS=${A_ENC_ARGS}")
    endif()
    if(A_BACK_ARGS)
      list(APPEND _args "-DBACK_ARGS=${A_BACK_ARGS}")
    endif()
    if(A_BYTES)
      list(APPEND _args -DBYTES=1)
    endif()
    add_test(NAME tc_back_${name} COMMAND ${CMAKE_COMMAND} ${_args}
             -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/transcoder_back.cmake)
    set_tests_properties(tc_back_${name} PROPERTIES LABELS transcoder)
  endfunction()
  set(_AM "BYPASS|RESET|RESTART|CAUSAL|ERTERM|SEGMARK")
  tc_back(gen_layers12   BYTES INPUT ${_E}/p1_layers12.j2c)
  tc_back(gen_all_modes  BYTES INPUT ${_E}/p1_all_modes_layers12.j2c BACK_ARGS "-Cmodes@@${_AM}")
  tc_back(gen_bypass_erterm BYTES INPUT ${_E}/p1_bypass_erterm_layers4.j2c BACK_ARGS "-Cmodes@@BYPASS|ERTERM")
  tc_back(gen_restart    BYTES INPUT ${_E}/p1_restart_layers5.j2c BACK_ARGS "-Cmodes@@RESTART")
  tc_back(gen_causal_pcrl BYTES INPUT ${_E}/p1_causal_pcrl_cblk16_layers4.j2c)
  tc_back(gen_tiles_rpcl BYTES INPUT ${_E}/p1_tiles_rpcl_layers3.j2c)
  tc_back(gen_sop_eph    BYTES INPUT ${_E}/p1_pcrl_sop_eph_layers4.j2c)
  foreach(_c p0_02 p0_03 p0_08 p1_01 p1_03 p1_05)
    tc_back(conf_${_c} INPUT ${CONFORMANCE_DATA_DIR}/${_c}.j2k)
  endforeach()
  tc_back(conf_p1_02 INPUT ${CONFORMANCE_DATA_DIR}/p1_02.j2k BACK_ARGS "-Cmodes@@RESET|CAUSAL")

  # -keep_format: the progression order changes and the format does not.  The coded passes are copied,
  # so the output decodes to the image of the input (identical: and with 1 and 2 threads the same
  # bytes).  Part 1: SOP/EPH and 6 layers (p0_02), RESTART and 20 layers (p0_04), 257 tile-parts
  # (p0_07), 30 layers (p0_08), PPM (p1_05), and the code-block switches with layers (the generated
  # p1_*).  HTJ2K: SOP/EPH (ds0_ht_02_b11), 257 tile-parts (ds0_ht_07_b11), 30 layers (ds0_ht_08_b11),
  # PPM (ds1_ht_03_b11, ds1_ht_05_b11), HT and Part 1 code-blocks mixed (ds0_hm_06_b11, ds0_hm_15_b8),
  # and placeholder passes (ht_phld_layers.j2c, p0_02 transcoded with -layers keep).  p0_03 (POC, 6
  # tile-parts, RGN) and ds0_ht_03_b11 (POC, 17 tile-parts) go into each order, and without -order
  # (the POC and the tile-parts are written again).  transcoder_many_empty_tiles.j2c has a block with
  # passes and no bytes in a codestream of one layer.
  foreach(_c p0_02 p0_04 p0_07 p0_08 p1_05 ds0_ht_02_b11 ds0_ht_07_b11 ds0_ht_08_b11 ds1_ht_03_b11
             ds1_ht_05_b11 ds0_hm_06_b11 ds0_hm_15_b8)
    tc_add(keep_${_c} INPUT ${CONFORMANCE_DATA_DIR}/${_c}.j2k TRANS_ARGS "-keep_format@@-order@@RPCL")
  endforeach()
  foreach(_c p1_all_modes_layers12 p1_bypass_erterm_layers4 p1_restart_layers5 p1_16bit_bypass_restart_layers3
             p1_causal_pcrl_cblk16_layers4 p1_pcrl_sop_eph_layers4 ht_1bpp)
    tc_add(keep_${_c} INPUT ${_E}/${_c}.j2c TRANS_ARGS "-keep_format@@-order@@RPCL")
  endforeach()
  foreach(_o LRCP RLCP RPCL PCRL CPRL)
    string(TOLOWER ${_o} _ol)
    tc_add(keep_p0_03_${_ol} INPUT ${CONFORMANCE_DATA_DIR}/p0_03.j2k TRANS_ARGS "-keep_format@@-order@@${_o}")
    tc_add(keep_ds0_ht_03_b11_${_ol} INPUT ${CONFORMANCE_DATA_DIR}/ds0_ht_03_b11.j2k
           TRANS_ARGS "-keep_format@@-order@@${_o}")
  endforeach()
  tc_add(keep_p0_03_same INPUT ${CONFORMANCE_DATA_DIR}/p0_03.j2k TRANS_ARGS "-keep_format")
  tc_add(keep_ds0_ht_03_b11_same INPUT ${CONFORMANCE_DATA_DIR}/ds0_ht_03_b11.j2k TRANS_ARGS "-keep_format")
  tc_add(keep_phld INPUT ${_tc_data}/ht_phld_layers.j2c TRANS_ARGS "-keep_format@@-order@@RPCL")
  tc_add(keep_empty_tiles INPUT ${_tc_data}/transcoder_many_empty_tiles.j2c TRANS_ARGS "-keep_format@@-order@@RPCL")
  # -layers merge: one quality layer, the same image.
  tc_add(keep_merge_p0_08 INPUT ${CONFORMANCE_DATA_DIR}/p0_08.j2k TRANS_ARGS "-keep_format@@-layers@@merge")
  tc_add(keep_merge_all_modes INPUT ${_E}/p1_all_modes_layers12.j2c
         TRANS_ARGS "-keep_format@@-layers@@merge@@-order@@RPCL")
  tc_add(keep_merge_ds0_ht_08_b11 INPUT ${CONFORMANCE_DATA_DIR}/ds0_ht_08_b11.j2k
         TRANS_ARGS "-keep_format@@-layers@@merge@@-order@@RPCL")
  tc_add(keep_merge_phld INPUT ${_tc_data}/ht_phld_layers.j2c TRANS_ARGS "-keep_format@@-layers@@merge")
  tc_add(keep_merge_mixed INPUT ${CONFORMANCE_DATA_DIR}/ds0_hm_15_b8.j2k TRANS_ARGS "-keep_format@@-layers@@merge")
  # The headers: the order in the COD, no POC or PPM, and the format's own marker segments kept (the
  # CAP of an HTJ2K codestream, its CPF, a PRF, Rsiz); one layer with merge.
  tc_order_header(keep_header_part1 ${CONFORMANCE_DATA_DIR}/p0_03.j2k "-keep_format@@-order@@RPCL"
                  "ff52000c02020008000104040001" "ff5f0009;ff500008")
  tc_order_header(keep_header_ht ${CONFORMANCE_DATA_DIR}/ds0_ht_03_b11.j2k "-keep_format@@-order@@RPCL"
                  "ff50000800020000;ff52000e03020008000104044001" "ff5f0009")
  tc_order_header(keep_header_ppm ${CONFORMANCE_DATA_DIR}/p1_05.j2k "-keep_format@@-order@@RPCL"
                  "ff52001407020002010701041900" "ff60013c")
  tc_order_header(keep_header_merge ${CONFORMANCE_DATA_DIR}/p1_05.j2k "-keep_format@@-layers@@merge"
                  "ff52001407030001010701041900")
  tc_order_header(keep_header_cpf ${_tc_data}/rsiz_cinema2k_ht.j2c "-keep_format" "ff5100294000;ff5900040004")
  tc_order_header(keep_header_prf ${_tc_data}/prf_rsiz_fff.j2k "-keep_format" "ff5100290fff;ff5600040001"
                  "ff500008;ff590004")
  # A profile: refused with -order, and dropped with -drop_profile (Rsiz, CPF and PRF).
  tc_add(keep_profile_refused INPUT ${_tc_data}/rsiz_cinema2k.j2k MODE reject TRANS_ARGS "-keep_format@@-order@@RPCL"
         PATTERN "Rsiz 0x0003.*-drop_profile")
  tc_add(keep_profile_refused_ht INPUT ${_tc_data}/rsiz_cinema2k_ht.j2c MODE reject
         TRANS_ARGS "-keep_format@@-order@@RPCL" PATTERN "Rsiz 0x0003.*-drop_profile")
  tc_order_header(keep_drop ${_tc_data}/rsiz_cinema2k.j2k "-keep_format@@-order@@RPCL@@-drop_profile" "ff5100290000")
  tc_order_header(keep_drop_ht ${_tc_data}/rsiz_cinema2k_ht.j2c "-keep_format@@-order@@RPCL@@-drop_profile"
                  "ff5100294000;ff5900040001")
  tc_order_header(keep_drop_prf ${_tc_data}/prf_rsiz_fff.j2k "-keep_format@@-order@@RPCL@@-drop_profile"
                  "ff5100290000" "ff560004")
  tc_order_header(keep_drop_part2 ${_tc_data}/prf_part2_ht.j2c "-keep_format@@-order@@RPCL@@-drop_profile"
                  "ff510029c020" "ff590004")
  # A JP2 file stays a JP2 file, its boxes kept (order_boxes.jp2: an XML box before the codestream, a
  # UUID box after it), or gives the codestream alone.
  tc_add(keep_jp2 INPUT ${_tc_data}/order_boxes.jp2 OUT_EXT jp2 TRANS_ARGS "-keep_format@@-order@@RPCL")
  tc_add(keep_jp2_raw INPUT ${_tc_data}/order_boxes.jp2 TRANS_ARGS "-keep_format@@-order@@RPCL")
  add_test(NAME tc_keep_jp2_boxes COMMAND ${CMAKE_COMMAND} -DTRANS=$<TARGET_FILE:open_htj2k_transcode>
           -DINPUT=${_tc_data}/order_boxes.jp2 -DWORK=${_tc_work}/keep_jp2_boxes -DOUT_EXT=jp2
           "-DTRANS_ARGS=-keep_format@@-order@@RPCL"
           "-DHEX=00000014667479706a703220000000006a703220;00000025786d6c203c6f726465722d746573743e;0000002c75756964000102030405060708090a0b0c0d0e0f"
           -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/transcoder_markers.cmake)
  set_tests_properties(tc_keep_jp2_boxes PROPERTIES LABELS transcoder)
  # A JPH file likewise (order_boxes.jph: order_boxes.jp2 transcoded to HTJ2K, its boxes kept).
  tc_add(keep_jph INPUT ${_tc_data}/order_boxes.jph OUT_EXT jph TRANS_ARGS "-keep_format@@-order@@RPCL")
  add_test(NAME tc_keep_jph_boxes COMMAND ${CMAKE_COMMAND} -DTRANS=$<TARGET_FILE:open_htj2k_transcode>
           -DINPUT=${_tc_data}/order_boxes.jph -DWORK=${_tc_work}/keep_jph_boxes -DOUT_EXT=jph
           "-DTRANS_ARGS=-keep_format@@-order@@RPCL"
           "-DHEX=00000014667479706a706820000000006a706820;00000025786d6c203c6f726465722d746573743e;0000002c75756964000102030405060708090a0b0c0d0e0f;ff50"
           -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/transcoder_markers.cmake)
  set_tests_properties(tc_keep_jph_boxes PROPERTIES LABELS transcoder)
  # A JPX file (order_boxes_jpx.jp2: order_boxes.jp2 with the brand 'jpx ') gives the codestream alone;
  # .jpx and .jpf outputs are refused.
  tc_add(keep_jpx_raw INPUT ${_tc_data}/order_boxes_jpx.jp2 TRANS_ARGS "-keep_format@@-order@@RPCL")
  tc_add(keep_jpx_file_refused INPUT ${_tc_data}/order_boxes_jpx.jp2 MODE reject OUT_EXT jp2
         TRANS_ARGS "-keep_format" PATTERN "keeps JP2 and JPH files")
  tc_add(keep_jpx_ext_refused INPUT ${_tc_data}/order_boxes.jp2 MODE reject OUT_EXT jpx
         TRANS_ARGS "-keep_format" PATTERN "writes a JP2 .*or a raw codestream")
  # An output that cannot be written (no space left on /dev/full) is an error.
  if(EXISTS /dev/full)
    add_test(NAME tc_keep_write_error COMMAND open_htj2k_transcode -i ${CONFORMANCE_DATA_DIR}/p0_01.j2k
             -o /dev/full -keep_format -order RPCL)
    set_tests_properties(tc_keep_write_error PROPERTIES LABELS transcoder WILL_FAIL TRUE)
  endif()
  # The options that change the format, and file types that do not fit.
  tc_add(keep_cmodes_refused INPUT ${CONFORMANCE_DATA_DIR}/ds0_ht_01_b11.j2k MODE reject
         TRANS_ARGS "-keep_format@@-Cmodes@@0" PATTERN "not with -keep_format")
  tc_add(keep_partial_refused INPUT ${CONFORMANCE_DATA_DIR}/p0_01.j2k MODE reject
         TRANS_ARGS "-keep_format@@-partial@@drop" PATTERN "not with -keep_format")
  tc_add(keep_raw_to_file_refused INPUT ${CONFORMANCE_DATA_DIR}/p0_01.j2k MODE reject OUT_EXT jph
         TRANS_ARGS "-keep_format" PATTERN "raw codestream for a raw one")
  tc_add(keep_file_type_refused INPUT ${_tc_data}/order_boxes.jp2 MODE reject OUT_EXT jph
         TRANS_ARGS "-keep_format" PATTERN "keeps the file type")
  tc_add(keep_drop_without_order INPUT ${CONFORMANCE_DATA_DIR}/p0_01.j2k MODE reject
         TRANS_ARGS "-keep_format@@-drop_profile" PATTERN "goes with -order")
endif()
