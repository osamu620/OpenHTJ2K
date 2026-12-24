# An output file that cannot be written in full is an error: open_htj2k_enc and open_htj2k_dec name
# it and exit with a non-zero code (they printed their statistics and exited with 0).  Both encoder
# entry points of the library are checked by encode_entry_points, and open_htj2k_transcode by
# tc_write_error.
set(_we_dir ${CMAKE_CURRENT_BINARY_DIR}/write_errors)
file(MAKE_DIRECTORY ${_we_dir})

# _we_add(<name> <tool> <input> <output> <file that fails> <link it to /dev/full> [<arg>...])
function(_we_add name tool input output named link)
  set(_link "")
  if(link)
    set(_link -DLINK=${_we_dir}/${named})
  endif()
  add_test(NAME write_error_${name}
           COMMAND ${CMAKE_COMMAND} -DTOOL=$<TARGET_FILE:${tool}> -DINPUT=${input}
                   -DOUTPUT=${_we_dir}/${output} -DNAMED=${_we_dir}/${named} ${_link} "-DARGS=${ARGN}"
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_write_error.cmake)
endfunction()

set(_we_src ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/dwt_levels_src.pgm)
_we_add(enc_no_directory open_htj2k_enc ${_we_src} no_such_directory/out.j2c no_such_directory/out.j2c OFF)

# /dev/full (Linux) opens, and every write to it fails.  The tools choose the format by the extension
# of the output name, so the files are links to it.
if(EXISTS /dev/full)
  _we_add(enc_j2c open_htj2k_enc ${_we_src} enc.j2c enc.j2c ON)
  _we_add(enc_jph open_htj2k_enc ${_we_src} enc.jph enc.jph ON)
  _we_add(enc_jp2 open_htj2k_enc ${_we_src} enc.jp2 enc.jp2 ON Cmodes=0)
  # Decoder: a picture larger than the buffer of its file (the writes fail), and 12 x 12 samples,
  # which are written only when the file is closed.  p1_07 has two components: one that fails is enough.
  _we_add(dec_ppm open_htj2k_dec ${CONFORMANCE_DATA_DIR}/p0_04.j2k dec.ppm dec.ppm ON)
  _we_add(dec_pgm open_htj2k_dec ${CONFORMANCE_DATA_DIR}/p0_01.j2k dec.pgm dec_00.pgm ON)
  _we_add(dec_raw open_htj2k_dec ${CONFORMANCE_DATA_DIR}/p1_07.j2k dec.raw dec_00.raw ON)
  _we_add(dec_second open_htj2k_dec ${CONFORMANCE_DATA_DIR}/p1_07.j2k dec_second.pgx dec_second_01.pgx ON)
endif()
