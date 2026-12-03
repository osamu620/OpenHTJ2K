# Check that -order changes only the order of the packets of a transcode, run as a CTest test:
#
#   cmake -DDEC=<open_htj2k_dec> -DTRANS=<open_htj2k_transcode> -DWORK=<scratch dir>
#         [-DENC=<open_htj2k_enc> -DENC_IN=<image> "-DENC_ARGS=a@@b@@c"] [-DINPUT=<Part 1 codestream>]
#         "-DTRANS_ARGS=a@@b" -DORDER=<order> -DBACK_ORDER=<order of the output without -order>
#         -P transcoder_order_same.cmake
#
# The input is either INPUT, or made by the encoder from ENC_IN and ENC_ARGS (separated by @@).  The input
# is transcoded with TRANS_ARGS (A), and with TRANS_ARGS and -order ORDER (B).  Then:
#   - B differs from A (the order changed);
#   - B decodes to the same image as A, component by component;
#   - A and B taken back to Part 1, B in BACK_ORDER (the order of A), are the same bytes: B holds the
#     same code-blocks, coded the same way, as A.
# This is for options whose output does not decode as the input does (-partial drop and keep), where
# transcoder_roundtrip.cmake cannot be used.
cmake_minimum_required(VERSION 3.13)

file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")

function(run_ok what)
  execute_process(COMMAND ${ARGN} RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "${what} failed (exit ${rc}):\n${out}\n${err}")
  endif()
endfunction()

function(same_file what a b)
  execute_process(COMMAND ${CMAKE_COMMAND} -E compare_files "${a}" "${b}" RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "${what}: ${a} and ${b} differ")
  endif()
endfunction()

if(DEFINED ENC_ARGS)
  string(REPLACE "@@" ";" _enc_args "${ENC_ARGS}")
  set(INPUT "${WORK}/input.j2c")
  run_ok("encoding the input" "${ENC}" -i "${ENC_IN}" -o "${INPUT}" ${_enc_args})
endif()
string(REPLACE "@@" ";" _targs "${TRANS_ARGS}")

run_ok("transcoding without -order" "${TRANS}" ${_targs} -i "${INPUT}" -o "${WORK}/a.j2c")
run_ok("transcoding with -order ${ORDER}" "${TRANS}" ${_targs} -order ${ORDER} -i "${INPUT}" -o "${WORK}/b.j2c")
execute_process(COMMAND ${CMAKE_COMMAND} -E compare_files "${WORK}/a.j2c" "${WORK}/b.j2c" RESULT_VARIABLE rc)
if(rc EQUAL 0)
  message(FATAL_ERROR "-order ${ORDER} left the output unchanged")
endif()

run_ok("decoding A" "${DEC}" -i "${WORK}/a.j2c" -o "${WORK}/a.pgx")
run_ok("decoding B" "${DEC}" -i "${WORK}/b.j2c" -o "${WORK}/b.pgx")
file(GLOB _as RELATIVE "${WORK}" "${WORK}/a*.pgx")
list(LENGTH _as _n)
if(_n EQUAL 0)
  message(FATAL_ERROR "the decoder wrote no image")
endif()
foreach(_a IN LISTS _as)
  string(REGEX REPLACE "^a" "b" _b "${_a}")
  same_file("the decodes" "${WORK}/${_a}" "${WORK}/${_b}")
endforeach()

run_ok("taking A back to Part 1" "${TRANS}" -i "${WORK}/a.j2c" -o "${WORK}/a_back.j2k")
run_ok("taking B back to Part 1" "${TRANS}" -order ${BACK_ORDER} -i "${WORK}/b.j2c" -o "${WORK}/b_back.j2k")
same_file("back in Part 1" "${WORK}/a_back.j2k" "${WORK}/b_back.j2k")

file(REMOVE_RECURSE "${WORK}")
