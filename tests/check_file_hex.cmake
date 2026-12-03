# Fails unless FILE contains each byte sequence of HEX, a semicolon-separated
# list of hexadecimal strings (two digits per byte), and, when NOHEX is given,
# none of the byte sequences of NOHEX.
# Invoked via: cmake -DFILE=<path> "-DHEX=<hex>[;<hex>...]" ["-DNOHEX=<hex>[;<hex>...]"] -P check_file_hex.cmake
if(NOT EXISTS "${FILE}")
  message(FATAL_ERROR "${FILE} does not exist")
endif()
file(READ "${FILE}" _hex HEX)

# Sets ${out} to TRUE if ${seq} occurs in _hex at a byte boundary.
function(_contains seq out)
  string(TOLOWER "${seq}" seq)
  set(_rest "${_hex}")
  set(_found FALSE)
  while(NOT _found)
    string(FIND "${_rest}" "${seq}" _pos)
    if(_pos EQUAL -1)
      break()
    endif()
    math(EXPR _odd "${_pos} % 2")
    if(_odd EQUAL 0)
      set(_found TRUE)
    else()
      # _pos is odd, so _pos + 1 is the next byte boundary.
      math(EXPR _next "${_pos} + 1")
      string(SUBSTRING "${_rest}" ${_next} -1 _rest)
    endif()
  endwhile()
  set(${out} ${_found} PARENT_SCOPE)
endfunction()

foreach(_seq IN LISTS HEX)
  _contains("${_seq}" _found)
  if(NOT _found)
    message(FATAL_ERROR "${FILE} does not contain the bytes ${_seq}")
  endif()
endforeach()
foreach(_seq IN LISTS NOHEX)
  _contains("${_seq}" _found)
  if(_found)
    message(FATAL_ERROR "${FILE} contains the bytes ${_seq}")
  endif()
endforeach()
message(STATUS "${FILE}: all byte sequences found")
