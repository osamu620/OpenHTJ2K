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

// Checks two properties of the shared worker pool that concurrent decoders and encoders rely on:
//   * a push never fails when many tasks are queued at once: the task ring grows past its
//     initial capacity (several instances encoding large images at the same time used to
//     overflow it, and the throw part-way through a batch crashed a worker);
//   * inside a SingleThreadScope, get() returns no pool, so an instance created with one thread
//     runs on the calling thread even when another instance has created the pool;
//   * an encode finishes while every worker is busy elsewhere: the encoding thread runs its own
//     code-block tasks while it waits for them, so it never depends on a worker waking up (glibc
//     before 2.41 can lose a condition-variable signal, sourceware bug 25847).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <thread>
#include <vector>

#include "ThreadPool.hpp"
#include "decoder.hpp"
#include "encoder.hpp"
#include "thread_count.hpp"

using open_htj2k::ThreadPool;

#if !defined(_WIN32) || defined(OHTJ2K_STATIC)
static int32_t test_sample(uint32_t x, uint32_t y, uint16_t c) {
  return static_cast<int32_t>((x * 7 + y * 13 + c * 61) & 255);
}

// A 1024x1024 three-component 8-bit image, encoded losslessly with `threads` threads, from rows
// (invoke_line_based_stream) or from whole planes (invoke_line_based).
static std::vector<uint8_t> encode_test_image(uint32_t threads = 1, bool from_rows = true) {
  const uint32_t W = 1024, H = 1024;
  open_htj2k::siz_params siz{};
  siz.Xsiz = siz.XTsiz = W;
  siz.Ysiz = siz.YTsiz = H;
  siz.Csiz             = 3;
  siz.Ssiz             = {7, 7, 7};
  siz.XRsiz = siz.YRsiz = {1, 1, 1};
  open_htj2k::cod_params cod{};
  cod.blkwidth = cod.blkheight = 4;
  cod.is_max_precincts         = true;
  cod.number_of_layers         = 1;
  cod.use_color_trafo          = 1;
  cod.dwt_levels               = 5;
  cod.codeblock_style          = 0x40;
  cod.transformation           = 1;
  open_htj2k::qcd_params qcd{};
  qcd.number_of_guardbits = 1;
  qcd.base_step           = 1.0 / 256;
  std::vector<std::vector<int32_t>> planes;
  std::vector<int32_t *> input;
  if (!from_rows) {
    planes.assign(3, std::vector<int32_t>(static_cast<size_t>(W) * H));
    for (uint16_t c = 0; c < 3; ++c) {
      for (uint32_t y = 0; y < H; ++y)
        for (uint32_t x = 0; x < W; ++x) planes[c][static_cast<size_t>(y) * W + x] = test_sample(x, y, c);
      input.push_back(planes[c].data());
    }
  }
  std::vector<uint8_t> out;
  open_htj2k::openhtj2k_encoder enc("", input, siz, cod, qcd, 0xFF, false, 0, threads);
  enc.set_output_buffer(out);
  if (from_rows) {
    enc.invoke_line_based_stream([](uint32_t y, int32_t **rows, uint16_t nc) {
      for (uint16_t c = 0; c < nc; ++c)
        for (uint32_t x = 0; x < W; ++x) rows[c][x] = test_sample(x, y, c);
    });
  } else {
    enc.invoke_line_based();
  }
  return out;
}

// Decodes the test image to rows (invoke_line_based_stream) or to whole planes
// (invoke_line_based) with `threads` threads; true if every sample matches the source.
static bool decode_matches(const std::vector<uint8_t> &j2c, uint32_t threads, bool to_rows) {
  open_htj2k::openhtj2k_decoder dec(j2c.data(), j2c.size(), 0, threads);
  dec.parse();
  std::vector<uint32_t> w, h;
  std::vector<uint8_t> d;
  std::vector<bool> s;
  bool ok    = true;
  size_t got = 0;
  if (to_rows) {
    dec.invoke_line_based_stream(
        [&ok, &got](uint32_t y, int32_t *const *rows, uint16_t nc) {
          for (uint16_t c = 0; c < nc; ++c)
            for (uint32_t x = 0; x < 1024; ++x) ok = ok && rows[c][x] == test_sample(x, y, c);
          got += nc;
        },
        w, h, d, s);
  } else {
    std::vector<int32_t *> planes;
    dec.invoke_line_based(planes, w, h, d, s);
    for (size_t c = 0; c < planes.size(); ++c) {
      const uint16_t comp = static_cast<uint16_t>(c);
      for (uint32_t y = 0; y < h[c]; ++y) {
        const int32_t *row = planes[c] + static_cast<size_t>(y) * w[c];
        for (uint32_t x = 0; x < w[c]; ++x) ok = ok && row[x] == test_sample(x, y, comp);
      }
      got += h[c];
      delete[] planes[c];
    }
  }
  return ok && got == 3 * 1024;
}

// Parses and decodes; returns the number of tasks the pool's worker threads ran meanwhile.
static uint64_t decode_tasks(open_htj2k::openhtj2k_decoder &dec) {
  const uint64_t before = ThreadPool::worker_tasks_run();
  dec.parse();
  std::vector<uint32_t> w, h;
  std::vector<uint8_t> d;
  std::vector<bool> s;
  dec.invoke_line_based_stream([](uint32_t, int32_t *const *, uint16_t) {}, w, h, d, s);
  return ThreadPool::worker_tasks_run() - before;
}
#endif

int main() {
  int failures = 0;

  // Ring growth: both workers block on the first tasks they take, so every other task stays
  // queued; 100000 of them exceed the initial capacity several times over.
  {
    ThreadPool pool(2);
    const int n = 100000;
    std::atomic<bool> go(false);
    std::atomic<int> done(0);
    std::vector<int> items(static_cast<size_t>(n), 0);
    pool.push_batch(items, [&go, &done](int) {
      return [&go, &done]() {
        while (!go.load()) std::this_thread::yield();
        done.fetch_add(1);
      };
    });
    for (int i = 0; i < 1000; ++i) {
      pool.push([&go, &done]() {
        while (!go.load()) std::this_thread::yield();
        done.fetch_add(1);
      });
    }
    go.store(true);
    while (done.load() < n + 1000) {
      if (!pool.try_run_one()) std::this_thread::yield();
    }
    std::printf("ring growth: %d tasks ran\n", done.load());
  }

  // SingleThreadScope hides the shared pool on this thread only.  The shared pool's state is in
  // static members that a Windows DLL does not export, so this part needs the static library there.
#if !defined(_WIN32) || defined(OHTJ2K_STATIC)
  ThreadPool::retain();
  ThreadPool *shared = ThreadPool::instance(4);
  if (shared == nullptr || ThreadPool::get() != shared) {
    std::printf("FAIL: no shared pool\n");
    ++failures;
  }
  {
    ThreadPool::SingleThreadScope scope(true);
    if (ThreadPool::get() != nullptr) {
      std::printf("FAIL: get() returned the pool inside a SingleThreadScope\n");
      ++failures;
    }
    ThreadPool *seen_elsewhere = nullptr;
    std::thread other([&seen_elsewhere]() { seen_elsewhere = ThreadPool::get(); });
    other.join();
    if (seen_elsewhere != shared) {
      std::printf("FAIL: the scope hid the pool from another thread\n");
      ++failures;
    }
  }
  {
    ThreadPool::SingleThreadScope scope(false);
    if (ThreadPool::get() != shared) {
      std::printf("FAIL: SingleThreadScope(false) hid the pool\n");
      ++failures;
    }
  }
  if (ThreadPool::get() != shared) {
    std::printf("FAIL: get() did not return the pool after the scope ended\n");
    ++failures;
  }
  ThreadPool::release();

  // A thread count beyond MAX_THREADS (here from a library caller's num_threads) is clamped.
  ThreadPool::retain();
  ThreadPool *big = ThreadPool::instance(100000);
  if (big == nullptr || big->num_threads() != ThreadPool::MAX_THREADS) {
    std::printf("FAIL: instance(100000) made %zu threads, want %zu\n", big ? big->num_threads() : 0,
                static_cast<size_t>(ThreadPool::MAX_THREADS));
    ++failures;
  }
  ThreadPool::release();

  // A decoder decoding one codestream after another: the three-argument init() and
  // init_borrow() keep its thread count, init() with num_threads == 1 decodes on the calling
  // thread only.  Counted with the tasks the pool's worker threads run, not timed.  (Up to
  // 0.28.0 the WASM wrapper re-initialised with 1, so every frame after the first ran on one
  // thread; tests/wasm/mt_reinit_threads_check.mjs checks the wrapper itself.)
  {
    const std::vector<uint8_t> j2c = encode_test_image();
    std::vector<uint8_t> padded(j2c);
    padded.resize(j2c.size() + 16);  // init_borrow() reads up to 16 bytes past the end
    open_htj2k::openhtj2k_decoder dec(j2c.data(), j2c.size(), 0, 4);
    struct Step {
      const char *what;
      bool uses_pool;
      uint64_t tasks;
    };
    std::vector<Step> steps;
    steps.push_back({"constructed with 4 threads", true, decode_tasks(dec)});
    dec.init(j2c.data(), j2c.size(), 0);
    steps.push_back({"then init() without a thread count", true, decode_tasks(dec)});
    dec.init_borrow(padded.data(), j2c.size(), 0);
    steps.push_back({"then init_borrow() without a thread count", true, decode_tasks(dec)});
    dec.init(j2c.data(), j2c.size(), 0, 1);
    steps.push_back({"then init() with 1 thread", false, decode_tasks(dec)});
    dec.init(j2c.data(), j2c.size(), 0);
    steps.push_back({"then init() without a thread count (keeps 1)", false, decode_tasks(dec)});
    dec.init(j2c.data(), j2c.size(), 0, 4);
    steps.push_back({"then init() with 4 threads", true, decode_tasks(dec)});
    for (const Step &st : steps) {
      const bool ok = st.uses_pool ? st.tasks > 0 : st.tasks == 0;
      std::printf("%s decoder %s: %llu pool tasks\n", ok ? "ok  " : "FAIL", st.what,
                  static_cast<unsigned long long>(st.tasks));
      if (!ok) ++failures;
    }
  }

  // A decoder that asks for more threads than there are physical cores gets one per physical core
  // (at least 2) where the number of cores is known, and MAX_THREADS where it is not.
  {
    const std::vector<uint8_t> j2c = encode_test_image();
    open_htj2k::openhtj2k_decoder dec(j2c.data(), j2c.size(), 0, 100000);
    const size_t cores = open_htj2k::physical_core_count();
    const size_t want  = cores ? std::max<size_t>(cores, 2) : static_cast<size_t>(ThreadPool::MAX_THREADS);
    const ThreadPool *pool = ThreadPool::get();
    const size_t got       = pool ? pool->num_threads() : 0;
    std::printf("%s decoder asking for 100000 threads: a pool of %zu (%zu physical cores)\n",
                got == want ? "ok  " : "FAIL", got, cores);
    if (got != want) ++failures;
  }

  // Every worker of the shared pool is held by a task that does not finish until released, as if
  // each had slept through its wake-up.  Encodes and decodes through every entry point must still
  // finish, running their tasks on the calling thread: encodes give the bytes of a one-thread
  // encode, decodes the source samples.  Up to 0.31.0 the encoder's last waits only yielded and
  // setting up a tile waited on futures, so both waited for the workers.
  {
    const std::vector<uint8_t> expected_rows   = encode_test_image(1, true);
    const std::vector<uint8_t> expected_planes = encode_test_image(1, false);
    struct Job {
      const char *what;
      std::function<bool()> run;
    };
    const std::vector<Job> jobs = {
        {"encode with invoke_line_based_stream()",
         [&expected_rows]() { return encode_test_image(4, true) == expected_rows; }},
        {"encode with invoke_line_based()",
         [&expected_planes]() { return encode_test_image(4, false) == expected_planes; }},
        {"decode with invoke_line_based_stream()",
         [&expected_rows]() { return decode_matches(expected_rows, 4, true); }},
        {"decode with invoke_line_based()",
         [&expected_rows]() { return decode_matches(expected_rows, 4, false); }},
    };
    ThreadPool::retain();
    ThreadPool *shared    = ThreadPool::instance(4);
    const size_t nworkers = shared->num_threads();
    std::atomic<bool> release(false);
    std::atomic<size_t> holding(0);
    for (size_t i = 0; i < nworkers; ++i) {
      shared->push([&release, &holding]() {
        holding.fetch_add(1);
        while (!release.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      });
    }
    const auto start = std::chrono::steady_clock::now();
    while (holding.load() < nworkers && std::chrono::steady_clock::now() - start < std::chrono::seconds(10))
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (holding.load() < nworkers) {
      std::printf("FAIL: only %zu of %zu workers took a holding task\n", holding.load(), nworkers);
      ++failures;
    } else {
      for (const Job &job : jobs) {
        std::atomic<bool> done(false);
        bool same = false;
        std::thread runner([&job, &same, &done]() {
          same = job.run();
          done.store(true);
        });
        const auto t0 = std::chrono::steady_clock::now();
        while (!done.load() && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(30))
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
        const bool finished = done.load();
        if (!finished) release.store(true);  // let the job finish, so its thread can be joined
        runner.join();
        if (!finished) {
          std::printf("FAIL: %s did not finish in 30 s with every worker busy\n", job.what);
          ++failures;
        } else if (!same) {
          std::printf("FAIL: %s with every worker busy gave a different result\n", job.what);
          ++failures;
        } else {
          std::printf("ok   %s finished with every worker busy\n", job.what);
        }
      }
    }
    release.store(true);
    ThreadPool::release();
  }
#else
  std::printf("single-thread scope and decoder thread count: not checked with the Windows DLL\n");
#endif

  if (failures == 0) std::printf("threadpool_check: all cases passed\n");
  return failures == 0 ? 0 : 1;
}
