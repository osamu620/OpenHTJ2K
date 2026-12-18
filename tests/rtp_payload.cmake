# The receiver's display scaling of components of 1 to 16 bits (tests/tools/rtp_sample_scale_check):
# a component of fewer than 8 bits is scaled up, not shifted.
add_test(NAME rtp_recv_sample_scale COMMAND rtp_sample_scale_check)

# RFC 9828 payload headers as the RTP receiver parses them (tests/tools/rfc9828_parser_check):
# a Main Packet with XTRAC != 0 is accepted and its XTRAB skipped (§8.4).
add_test(NAME rfc9828_main_xtrab COMMAND rfc9828_parser_check)
