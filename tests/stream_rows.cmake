# Rows of the streaming decoders for subsampled components (decoder.hpp,
# invoke_line_based_stream).  The fixtures in tests/data/stream_rows were made with
# this library's encoder (buffered invoke_line_based) from synthetic images; the
# reference PGX files are the source images, which every fixture decodes to exactly
# (also with two other decoders).  They cover what the streaming path got wrong:
#   yr_mix                vertical factors 1, 3, 4, 2, 5 in one tile (strips of 64 rows
#                         that are not a multiple of 3 lost rows of the factor-3 components)
#   tiles_origin          factors 1, 2, 3; image origin y = 1; 31x15 tiles in three columns
#   tile_column           factors 1, 2, 3, 5; origin x = 1; one column of 7-row tiles, so
#                         component rows span tile boundaries
#   y0_coarse             factors 3 and 6, origin (1, 1): component 0 is subsampled too
#   not_multiples         factors 2, 3, 1 (not multiples of component 0's): more output rows
#                         than component 0 has; 23x11 tiles
#   not_multiples_column  factors 3, 2 in 7-row tiles, irreversible 9/7
#   mct_extra             colour transform on components 0-2 (factor 2) and a fourth
#                         component with factor 1, in 9-row tiles
# Each one is decoded with the command-line decoder (invoke_line_based_stream) with 1 and
# 4 threads and compared with imgcmp, and checked with stream_rows_check, which compares
# every streaming entry point (also with row and column windows, the single-tile reuse
# path and the direct-to-planar path) with the buffered invoke_line_based().
set(_SR_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/stream_rows")
set(_SR_CRASH_RE
    "AddressSanitizer|UndefinedBehaviorSanitizer|runtime error|Segmentation fault|SIGSEGV|SIGABRT|core dumped|terminate called")
foreach(_case "yr_mix;5" "tiles_origin;3" "tile_column;4" "y0_coarse;2" "not_multiples;3"
              "not_multiples_column;2" "mct_extra;4")
  list(GET _case 0 _name)
  list(GET _case 1 _nc)
  math(EXPR _last "${_nc} - 1")
  foreach(_t 1 4)
    add_test(NAME dec_stream_rows_${_name}_t${_t}
             COMMAND open_htj2k_dec -i ${_SR_DIR}/${_name}.j2c -o stream_rows_${_name}_t${_t}.pgx
                     -num_threads ${_t})
    foreach(_c RANGE ${_last})
      string(LENGTH "${_c}" _len)
      set(_cc "${_c}")
      if(_len EQUAL 1)
        set(_cc "0${_c}")
      endif()
      add_test(NAME comp_stream_rows_${_name}_t${_t}_c${_c}
               COMMAND imgcmp stream_rows_${_name}_t${_t}_${_cc}.pgx ${_SR_DIR}/${_name}_${_cc}.pgx 0 0)
      set_tests_properties(comp_stream_rows_${_name}_t${_t}_c${_c} PROPERTIES
                           DEPENDS dec_stream_rows_${_name}_t${_t})
    endforeach()
    add_test(NAME stream_rows_${_name}_t${_t} COMMAND stream_rows_check ${_SR_DIR}/${_name}.j2c -threads ${_t})
    set_tests_properties(stream_rows_${_name}_t${_t} PROPERTIES
                         PASS_REGULAR_EXPRESSION "PASS" FAIL_REGULAR_EXPRESSION "FAIL|${_SR_CRASH_RE}" TIMEOUT 60)
  endforeach()
  add_test(NAME stream_rows_${_name}_reduce1 COMMAND stream_rows_check ${_SR_DIR}/${_name}.j2c -reduce 1)
  set_tests_properties(stream_rows_${_name}_reduce1 PROPERTIES
                       PASS_REGULAR_EXPRESSION "PASS" FAIL_REGULAR_EXPRESSION "FAIL|${_SR_CRASH_RE}" TIMEOUT 60)
endforeach()

# Conformance codestreams with the irreversible 9/7 transform (rounded floats):
# - ds0_ht_06_b11: the direct-to-planar path's 16-bit and 8-bit planes for samples of
#   more than 8 bits, in rows wide enough for the vector kernels (single tile, 12 bits,
#   513 x 129, subsampled components).  The fixtures above are all 8-bit, and the
#   direct path decodes only the single-tile ones (yr_mix, y0_coarse).
# - all three, with the column windows of the reuse path: its narrowed IDWT must give
#   the samples of the full-width one.  Where the vector kernels use fused multiply-add,
#   their scalar tails must round once too; with a plain expression, which MSVC does not
#   contract, a few samples came out one off (issue #627).  p0_04 is Part 1, the other
#   two HTJ2K.
foreach(_conf ds0_ht_06_b11 p0_04 ds1_ht_02_b11)
  add_test(NAME stream_rows_conf_${_conf}
           COMMAND stream_rows_check ${CMAKE_CURRENT_SOURCE_DIR}/conformance_data/${_conf}.j2k -threads 4)
  set_tests_properties(stream_rows_conf_${_conf} PROPERTIES
                       PASS_REGULAR_EXPRESSION "PASS" FAIL_REGULAR_EXPRESSION "FAIL|${_SR_CRASH_RE}" TIMEOUT 60)
endforeach()

# Sample bit depths, through the library (the command-line decoder writes at most 16
# bits).  The decoder computes samples, their DC offset and the clamp in 32-bit
# integers: the DC offset and clamping range overflowed a 32-bit shift from 31 bits
# (undefined behaviour), so it now takes up to 30-bit unsigned and 31-bit signed
# samples and refuses deeper ones (ISO/IEC 15444-1 allows 38).  The fixtures are one
# codestream of this library's encoder with the bit depth of SIZ rewritten.
foreach(_d u30 s31)
  add_test(NAME security_depth_${_d} COMMAND stream_rows_check ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/security_depth_${_d}.j2c)
  set_tests_properties(security_depth_${_d} PROPERTIES
                       PASS_REGULAR_EXPRESSION "PASS" FAIL_REGULAR_EXPRESSION "FAIL|${_SR_CRASH_RE}" TIMEOUT 60)
endforeach()
foreach(_d u31 s32 u38)
  add_test(NAME security_depth_${_d} COMMAND stream_rows_check ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/security_depth_${_d}.j2c)
  set_tests_properties(security_depth_${_d} PROPERTIES
                       PASS_REGULAR_EXPRESSION "-bit (un)?signed samples: not supported"
                       FAIL_REGULAR_EXPRESSION "${_SR_CRASH_RE}" TIMEOUT 60)
endforeach()

# The vector forms of the plane output against the scalar forms (tests/tools/finalize_narrow_check):
# unsigned components of 1 to 16 bits, and for 8-bit planes a shift of depth - 8, no shift for
# fewer than 8 bits (the ARM NEON form shifted those left).
add_test(NAME finalize_narrow_vs_scalar COMMAND finalize_narrow_check)
set_tests_properties(finalize_narrow_vs_scalar PROPERTIES PASS_REGULAR_EXPRESSION "PASS"
                     FAIL_REGULAR_EXPRESSION "${_SR_CRASH_RE}" TIMEOUT 60)
