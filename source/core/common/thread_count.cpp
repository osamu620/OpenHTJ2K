// Copyright (c) 2026, Osamu Watanabe
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
//    modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
// list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
// contributors may be used to endorse or promote products derived from
// this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
//    IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
//    FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
//    DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
//    SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
//    CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#include "thread_count.hpp"

#include <algorithm>
#include <thread>

#if defined(_WIN32)
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #include <vector>
#elif defined(__APPLE__)
  #include <sys/types.h>
  #include <sys/sysctl.h>
#elif defined(__linux__) && !defined(__EMSCRIPTEN__)
  #include <sched.h>
  #include <cstdio>
  #include <set>
  #include <string>
#endif

namespace open_htj2k {
namespace {

size_t count_physical_cores() {
#if defined(_WIN32) && (!defined(_WIN32_WINNT) || _WIN32_WINNT >= 0x0601)
  // One RelationProcessorCore entry per core, across all processor groups.  Headers that target
  // Windows before 7 (old MinGW defaults) do not declare GetLogicalProcessorInformationEx().
  DWORD length = 0;
  if (GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &length)
      || GetLastError() != ERROR_INSUFFICIENT_BUFFER || length == 0)
    return 0;
  std::vector<char> buffer(length);
  auto *first = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(buffer.data());
  if (!GetLogicalProcessorInformationEx(RelationProcessorCore, first, &length)) return 0;
  size_t cores = 0;
  for (DWORD offset = 0; offset < length;) {
    const auto *info =
        reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(buffer.data() + offset);
    if (info->Size == 0) break;
    if (info->Relationship == RelationProcessorCore) ++cores;
    offset += info->Size;
  }
  return cores;
#elif defined(__APPLE__)
  int cores    = 0;
  size_t bytes = sizeof(cores);
  if (sysctlbyname("hw.physicalcpu", &cores, &bytes, nullptr, 0) != 0 || cores <= 0) return 0;
  return static_cast<size_t>(cores);
#elif defined(__linux__) && !defined(__EMSCRIPTEN__)
  // The CPUs this process may run on (taskset, cgroup cpusets), grouped by core: the CPUs of one
  // core list the same siblings.
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return 0;
  std::set<std::string> cores;
  for (size_t cpu = 0; cpu < static_cast<size_t>(CPU_SETSIZE); ++cpu) {
    if (!CPU_ISSET(cpu, &allowed)) continue;
    const std::string dir = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
    FILE *f               = std::fopen((dir + "core_cpus_list").c_str(), "r");
    if (f == nullptr) f = std::fopen((dir + "thread_siblings_list").c_str(), "r");  // before Linux 5.7
    if (f == nullptr) return 0;
    char siblings[256];
    const bool read = std::fgets(siblings, sizeof(siblings), f) != nullptr;
    std::fclose(f);
    if (!read) return 0;
    cores.insert(siblings);
  }
  return cores.size();
#else
  return 0;
#endif
}

}  // namespace

size_t physical_core_count() {
  static const size_t cores = count_physical_cores();
  return cores;
}

size_t pool_thread_count(uint32_t num_threads) {
  size_t n           = num_threads ? num_threads : std::thread::hardware_concurrency();
  const size_t cores = physical_core_count();
  if (cores != 0 && n > cores) n = std::max<size_t>(cores, 2);
  return n;
}

}  // namespace open_htj2k
