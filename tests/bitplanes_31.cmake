# Irreversible subbands with 31 magnitude bit-planes (exponent 31, one guard bit), Part 1
# code-blocks.  The decoder refused them; HT code-blocks and reversible subbands with 31 are
# still refused (security_mb_*_t* in security_regressions.cmake).
#
#   mb31_part1             48 x 48, 30 bits, no wavelet transform, step size 1/2, code-blocks
#                          coded down to bit-plane 0.  A wrong bit 0 changes the samples.  Made by
#                          the encoder with its limit of 30 bit-planes raised.
#                          mb31_part1_ref.pgx is what OpenJPEG 2.5.0 decodes it to.
#   mb31_part1_32_levels   tests/data/dwt_levels_src.pgm coded with 32 decomposition levels, the
#                          exponent of every subband raised to 31 afterwards.  The step size
#                          falls as the magnitudes grow, so that the image stays the same.
set(_MB31_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tests/data")

foreach(_t 1 4)
  add_test(NAME mb31_part1_t${_t}
           COMMAND deep_samples_check ${_MB31_DIR}/mb31_part1.j2k ${_MB31_DIR}/mb31_part1_ref.pgx ${_t})
  add_test(NAME dec_mb31_part1_32_levels_t${_t}
           COMMAND open_htj2k_dec -i ${_MB31_DIR}/mb31_part1_32_levels.j2c -o mb31_part1_32_levels_t${_t}.pgx
                   -num_threads ${_t})
  add_test(NAME comp_mb31_part1_32_levels_t${_t}
           COMMAND imgcmp mb31_part1_32_levels_t${_t}_00.pgx ${_MB31_DIR}/dwt_levels_src.pgm 1 0.01)
  set_tests_properties(comp_mb31_part1_32_levels_t${_t} PROPERTIES DEPENDS dec_mb31_part1_32_levels_t${_t})
endforeach()

# -keep_format copies the code-blocks of such a codestream.
add_test(NAME tc_mb31_part1_keep_format
         COMMAND open_htj2k_transcode -i ${_MB31_DIR}/mb31_part1.j2k -o mb31_part1_rpcl.j2c -keep_format
                 -order RPCL)
add_test(NAME mb31_part1_keep_format
         COMMAND deep_samples_check mb31_part1_rpcl.j2c ${_MB31_DIR}/mb31_part1_ref.pgx)
set_tests_properties(mb31_part1_keep_format PROPERTIES DEPENDS tc_mb31_part1_keep_format)
