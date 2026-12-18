# The receiver's display scaling of components of 1 to 16 bits (tests/tools/rtp_sample_scale_check):
# a component of fewer than 8 bits is scaled up, not shifted.
add_test(NAME rtp_recv_sample_scale COMMAND rtp_sample_scale_check)

# RFC 9828 payload headers as the RTP receiver parses them (tests/tools/rfc9828_parser_check):
# a Main Packet with XTRAC != 0 is accepted and its XTRAB skipped (§8.4).
add_test(NAME rfc9828_main_xtrab COMMAND rfc9828_parser_check)

# The receiver's frame pacer (tests/tools/frame_pacer_check): a first picture shown late does
# not hold every later one (only the newest decoded picture waits in the render slot), jitter
# smoothing, the late limit, the picture interval from RTP timestamps, the 2^32 wrap.
add_test(NAME rtp_recv_frame_pacer COMMAND frame_pacer_check)
