// Copyright (c) 2026, Osamu Watanabe
// All rights reserved.
//
// Licensed under the same BSD 3-Clause terms as the rest of OpenHTJ2K.

// deep_samples_check: decodes a one-component codestream of 17- to 30-bit unsigned samples,
// which open_htj2k_dec has no output format for, and compares every sample with a PGX file
// (32-bit big-endian).
//
// Usage: deep_samples_check <codestream> <reference.pgx> [threads]
// Exits 0 when they are identical.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include "decoder.hpp"

static std::vector<uint8_t> read_file(const char *name) {
  std::ifstream f(name, std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main(int argc, char *argv[]) {
  if (argc < 3) {
    std::printf("usage: deep_samples_check <codestream> <reference.pgx> [threads]\n");
    return 1;
  }
  const std::vector<uint8_t> j2k = read_file(argv[1]);
  const std::vector<uint8_t> ref = read_file(argv[2]);
  const uint32_t threads         = argc > 3 ? static_cast<uint32_t>(std::atoi(argv[3])) : 1;

  size_t pos = 0;
  while (pos < ref.size() && ref[pos] != '\n') ++pos;
  const std::string header(ref.begin(), ref.begin() + static_cast<std::ptrdiff_t>(pos));
  unsigned depth = 0, width = 0, height = 0;
  if (std::sscanf(header.c_str(), "PG ML + %u %u %u", &depth, &width, &height) != 3 || depth < 17
      || ref.size() != pos + 1 + static_cast<size_t>(width) * height * 4) {
    std::printf("%s is not a PGX file of 32-bit big-endian unsigned samples\n", argv[2]);
    return 1;
  }

  std::vector<int32_t *> buf;
  std::vector<uint32_t> w, h;
  std::vector<uint8_t> bits;
  std::vector<bool> is_signed;
  try {
    open_htj2k::openhtj2k_decoder dec(j2k.data(), j2k.size(), 0, threads);
    dec.parse();
    dec.invoke_line_based(buf, w, h, bits, is_signed);
  } catch (const std::exception &e) {
    std::printf("the decode failed: %s\n", e.what());
    return 1;
  }
  bool same = buf.size() == 1 && w[0] == width && h[0] == height && bits[0] == depth && !is_signed[0];
  if (!same) std::printf("the image has another shape than the reference\n");
  size_t differ = 0;
  for (size_t i = 0; same && i < static_cast<size_t>(width) * height; ++i) {
    const uint8_t *p = ref.data() + pos + 1 + 4 * i;
    const uint32_t v = static_cast<uint32_t>(p[0]) << 24 | static_cast<uint32_t>(p[1]) << 16
                       | static_cast<uint32_t>(p[2]) << 8 | p[3];
    if (static_cast<uint32_t>(buf[0][i]) != v) ++differ;
  }
  for (int32_t *p : buf) delete[] p;
  if (same) std::printf("%u x %u samples of %u bits, %zu differ\n", width, height, depth, differ);
  return same && differ == 0 ? 0 : 1;
}
