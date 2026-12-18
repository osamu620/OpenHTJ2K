cmake_policy(SET CMP0076 NEW)
# The helpers are the RTP receiver's own headers (they use C++17); the receiver itself is
# built only with -DOPENHTJ2K_RTP=ON, as it needs a window system.  The path is relative to
# this directory, as for rfc9828_parser_check.
set(_sample_scale_dir ${CMAKE_CURRENT_LIST_DIR}/../../../source/apps/rtp_recv)
target_sources(rtp_sample_scale_check PRIVATE main.cpp)
target_include_directories(rtp_sample_scale_check PRIVATE ${_sample_scale_dir})
set_target_properties(rtp_sample_scale_check PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
