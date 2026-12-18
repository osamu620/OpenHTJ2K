// Copyright (c) 2026, Osamu Watanabe
// All rights reserved.
//
// Licensed under the same BSD 3-Clause terms as the rest of OpenHTJ2K.

// The frame pacer of the RFC 9828 RTP receiver (source/apps/rtp_recv/frame_pacer.hpp), on
// simulated time.  The receiver itself needs a window system, so this checks the pacer on
// its own:
//   - a first picture shown late (here decoded 80 ms later, against its due time, than the
//     pictures after it, as when the decoder starts cold) does not delay every later
//     picture: with pictures decoded every 1/60 s into a render slot that keeps only the
//     newest, every picture decoded after the first is shown and none is held longer than
//     one picture interval;
//   - a picture decoded a little early is still held until its RTP time (jitter smoothing);
//   - a picture more than four --pace-fps periods late moves the reference to itself;
//   - the picture interval comes from the RTP timestamps, not from --pace-fps (a 59.94 fps
//     stream with the default --pace-fps 30);
//   - RTP timestamps wrap at 2^32.
// Exits 0 when every case holds.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "frame_pacer.hpp"

using open_htj2k::rtp_recv::FramePacer;
using Duration  = FramePacer::Duration;
using TimePoint = FramePacer::TimePoint;
using std::chrono::microseconds;
using std::chrono::milliseconds;

namespace {

int failures = 0;

void check(bool ok, const char *what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what);
    ++failures;
  }
}

double ms(Duration d) { return std::chrono::duration<double, std::milli>(d).count(); }

// |a - b| <= 1 us: the pacer converts 90 kHz ticks to nanoseconds.
bool near(TimePoint a, TimePoint b) { return (a > b ? a - b : b - a) <= microseconds(1); }

const TimePoint t0 = TimePoint{} + std::chrono::seconds(1000);

TimePoint at_ms(double m) { return t0 + Duration(static_cast<int64_t>(m * 1.0e6)); }

struct SimResult {
  int shown;
  Duration longest_hold;
};

// The receiver's main loop on simulated time.  Picture k (RTP timestamp k * step) is decoded
// at ready_ms[k] (never, when it is negative) into a render slot that keeps only the newest
// picture; the loop takes the newest one, sleeps until the pacer's time, and presents it,
// which takes 0.5 ms.  Returns the number of pictures shown and the longest hold.
SimResult simulate(FramePacer &pacer, const std::vector<double> &ready_ms, uint32_t step) {
  SimResult r{0, Duration(0)};
  TimePoint now = at_ms(ready_ms[0]);
  size_t next   = 0;  // the first picture not taken yet
  while (true) {
    // The newest picture decoded by now; the older ones not taken were overwritten.
    size_t newest = ready_ms.size();
    for (size_t k = next; k < ready_ms.size(); ++k) {
      if (ready_ms[k] >= 0 && at_ms(ready_ms[k]) <= now) newest = k;
    }
    if (newest == ready_ms.size()) {  // nothing decoded yet: wait for the next picture
      size_t k = next;
      while (k < ready_ms.size() && ready_ms[k] < 0) ++k;
      if (k == ready_ms.size()) break;
      now = at_ms(ready_ms[k]);
      continue;
    }
    next                 = newest + 1;
    const TimePoint when = pacer.schedule(static_cast<uint32_t>(newest) * step, now);
    if (when > now) {
      if (when - now > r.longest_hold) r.longest_hold = when - now;
      now = when;
    }
    pacer.presented(now);
    ++r.shown;
    now += microseconds(500);
  }
  return r;
}

}  // namespace

int main() {
  const Duration p60 = Duration(1000000000 / 60);  // --pace-fps 60
  const Duration p30 = Duration(1000000000 / 30);  // --pace-fps 30 (the default)

  {
    // A 60 fps stream, each picture decoded 8 ms after its due time, except the first one,
    // decoded 88 ms after it (a cold start).  The pictures that arrive meanwhile are not
    // decoded (the decoder takes the newest one when it is free); from picture 5 on, every
    // picture is decoded.
    const int n = 6 * 60;
    std::vector<double> ready;
    for (int k = 0; k < n; ++k) ready.push_back(k == 0 ? 88.0 : k >= 5 ? 8.0 + k * 1000.0 / 60 : -1.0);
    FramePacer pacer(p60);
    const SimResult r = simulate(pacer, ready, 1500);
    std::printf("late first picture: %d of %d decoded pictures shown, longest hold %.2f ms\n", r.shown,
                n - 4, ms(r.longest_hold));
    check(r.shown == n - 4, "a late first picture: every picture decoded after it is shown");
    check(r.longest_hold <= pacer.interval(), "a late first picture: no picture held over an interval");
  }
  {
    // Jitter smoothing: pictures decoded 5 ms before their RTP time are held until it.
    FramePacer pacer(p60);
    pacer.presented(pacer.schedule(0, t0));
    for (uint32_t k = 1; k <= 5; ++k) {
      const TimePoint due  = t0 + Duration(static_cast<int64_t>(k * 1.0e9 / 60));
      const TimePoint when = pacer.schedule(k * 1500, due - milliseconds(5));
      check(near(when, due), "a picture 5 ms early is held until its RTP time");
      pacer.presented(when);
    }
    const Duration T = Duration(1000000000 / 60);
    check(pacer.interval() <= T + microseconds(1) && pacer.interval() >= T - microseconds(1),
          "the interval of a 60 fps stream is 1/60 s");
  }
  {
    // More than four --pace-fps periods late: the picture becomes the reference.
    FramePacer pacer(p60);
    pacer.presented(pacer.schedule(0, t0));
    const TimePoint late = t0 + milliseconds(17 + 100);
    check(near(pacer.schedule(1500, late), late), "a picture 100 ms late is shown at once");
    pacer.presented(late);
    check(near(pacer.schedule(3000, late + milliseconds(2)), late + Duration(1000000000 / 60)),
          "after a late picture, the next one is due one interval after it");
  }
  {
    // A 59.94 fps stream (RTP steps of 1501 and 1502) with --pace-fps 30: once a step is
    // seen, a picture more than 1/59.94 s early becomes the reference.
    FramePacer pacer(p30);
    check(pacer.interval() == p30, "before any step, the interval is the --pace-fps period");
    pacer.presented(pacer.schedule(0, t0));
    const TimePoint second = pacer.schedule(1501, t0 + milliseconds(16));
    check(near(second, t0 + Duration(static_cast<int64_t>(1501 / 90000.0 * 1.0e9))),
          "a 59.94 fps picture 0.7 ms early is held until its RTP time");
    pacer.presented(second);
    check(pacer.interval() > milliseconds(16) && pacer.interval() < milliseconds(17),
          "the interval of a 59.94 fps stream comes from its RTP timestamps");
    // Picture 3 (two skipped): due at t0 + 4504 ticks (50.04 ms), taken at t0 + 30 ms, 20 ms
    // early: more than the stream's interval, less than a --pace-fps period.
    const TimePoint taken = t0 + milliseconds(30);
    check(near(pacer.schedule(4504, taken), taken),
          "a picture 20 ms early (over one interval) is shown at once");
  }
  {
    // RTP timestamps wrap at 2^32.
    FramePacer pacer(p60);
    const uint32_t ts0 = 0xFFFFFC00u;  // 1024 ticks before the wrap
    pacer.presented(pacer.schedule(ts0, t0));
    const TimePoint due = t0 + Duration(1000000000 / 60);
    check(near(pacer.schedule(ts0 + 1500u, due - milliseconds(3)), due),
          "a picture whose RTP timestamp wrapped is due one interval later");
  }

  if (failures == 0) std::printf("PASS\n");
  return failures == 0 ? 0 : 1;
}
