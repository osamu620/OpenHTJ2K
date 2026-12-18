cmake_policy(SET CMP0076 NEW)
# The pacer is the RTP receiver's own header (it uses C++17); the receiver itself is built
# only with -DOPENHTJ2K_RTP=ON, as it needs a window system.  The path is relative to this
# directory, as for rfc9828_parser_check.
set(_frame_pacer_dir ${CMAKE_CURRENT_LIST_DIR}/../../../source/apps/rtp_recv)
target_sources(frame_pacer_check PRIVATE main.cpp)
target_include_directories(frame_pacer_check PRIVATE ${_frame_pacer_dir})
set_target_properties(frame_pacer_check PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
