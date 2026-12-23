# Transcode INPUT to /dev/full and fail unless the tool says so and exits with an error.  Invoked via:
#   cmake -DTRANS=<open_htj2k_transcode> -DINPUT=<file> -P transcoder_write_error.cmake
execute_process(COMMAND ${TRANS} -i ${INPUT} -o /dev/full RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
if(rc EQUAL 0)
  message(FATAL_ERROR "the tool exits with 0 although its output was not written:\n${out}")
endif()
if(NOT "${out}${err}" MATCHES "ERROR: cannot write /dev/full")
  message(FATAL_ERROR "no error message for an output that was not written (exit ${rc}):\n${out}\n${err}")
endif()
