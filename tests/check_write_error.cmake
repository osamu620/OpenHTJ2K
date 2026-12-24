# Fails unless TOOL reports an output file it cannot write: it must exit with a non-zero code (not a
# signal) and print an error that names the file NAMED.  With LINK, that file is first made a link to
# /dev/full, where every write fails with "no space left".
# Invoked via: cmake -DTOOL=<exe> -DINPUT=<file> -DOUTPUT=<file> -DNAMED=<file> [-DLINK=<file>]
#                    ["-DARGS=<arg>[;<arg>...]"] -P check_write_error.cmake
if(LINK)
  execute_process(COMMAND "${CMAKE_COMMAND}" -E create_symlink /dev/full "${LINK}" RESULT_VARIABLE _rc)
  if(NOT _rc EQUAL 0)
    message(FATAL_ERROR "cannot make the link ${LINK}")
  endif()
endif()
execute_process(COMMAND "${TOOL}" -i "${INPUT}" -o "${OUTPUT}" ${ARGS}
                RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _out)
message("${_out}")
if(NOT _rc MATCHES "^[0-9]+$")
  message(FATAL_ERROR "the tool terminated abnormally: ${_rc}")
endif()
if(_rc EQUAL 0)
  message(FATAL_ERROR "the tool exited 0 although its output was not written")
endif()
string(FIND "${_out}" "ERROR: " _error)
string(FIND "${_out}" "cannot write the output file ${NAMED}" _name)
if(_error EQUAL -1 OR _name EQUAL -1)
  message(FATAL_ERROR "the output lacks an error that names ${NAMED}")
endif()
message(STATUS "exit code ${_rc}")
