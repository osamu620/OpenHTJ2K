// Copyright (c) 2026, Osamu Watanabe
// All rights reserved.
//
// Licensed under the same BSD 3-Clause terms as the rest of OpenHTJ2K.

#pragma once

// Frame pacer of the threaded receiver (--no-vsync with --pace-fps > 0).
//
// With --no-vsync the main thread would present each decoded picture as soon as it
// lands in the render slot, which on a 60 Hz display produces 3:2 pulldown judder
// against a 30 fps source and also amplifies sender arrival jitter: a burst of two
// quick sender pictures overwrites the first in the render slot (eviction) and the
// overall motion stutters.
//
// The pacer schedules each present at
//   ref_tp + (rtp_ts - ref_ts) / 90 kHz
// where the reference (ref_ts, ref_tp) is a picture already presented: the first one,
// at first.  This follows the sender's intended cadence picture for picture
// regardless of physical arrival jitter or small sender/receiver clock differences.
//
// The reference is moved to the picture at hand, which is then presented at once:
//   - when the picture is more than one picture interval of the stream EARLY.  The
//     reference was then taken from a picture presented late (the first one, after
//     the window and the decoder were set up, or one held up later), and every later
//     picture would be held that long too: while one picture is held, the render slot
//     keeps only the newest of those decoded meanwhile, so holding each picture for
//     several intervals shows only one picture in several.  The interval is the
//     smallest RTP timestamp step seen between two pictures presented one after the
//     other (a picture evicted in between only makes a step longer); until one is
//     seen, the --pace-fps period.
//   - when the picture is more than four --pace-fps periods LATE (a decode stall, a
//     sender restart, a pause), so that the pacer does not chase past deadlines.
//
// --pace-fps thus enables the pacer (> 0), sets the late limit, and is the schedule
// for a picture carrying the reference's own RTP timestamp (one period after the
// previous present; defensive, the frame handler emits complete pictures only).

#include <chrono>
#include <cstdint>

namespace open_htj2k::rtp_recv {

class FramePacer {
 public:
  using Clock     = std::chrono::steady_clock;
  using TimePoint = Clock::time_point;
  using Duration  = std::chrono::nanoseconds;

  explicit FramePacer(Duration pace_period) : pace_period_(pace_period), interval_(pace_period) {}

  // When to present the picture with RTP timestamp `rtp_ts` (90 kHz), taken from the
  // render slot at `now`: the caller sleeps until the returned time when it is later
  // than `now`, and presents the picture at once otherwise.
  TimePoint schedule(uint32_t rtp_ts, TimePoint now) {
    if (prev_valid_) {
      const int32_t step = static_cast<int32_t>(rtp_ts - prev_ts_);  // wraps at 2^32
      if (step > 0 && ticks(step) < interval_) interval_ = ticks(step);
    }
    prev_valid_ = true;
    prev_ts_    = rtp_ts;

    if (!ref_valid_) {  // the first picture: present it now, the reference
      ref_valid_ = true;
      ref_ts_    = rtp_ts;
      ref_tp_    = now;
      return now;
    }
    TimePoint target = last_present_ + pace_period_;
    if (rtp_ts != ref_ts_) target = ref_tp_ + ticks(static_cast<int32_t>(rtp_ts - ref_ts_));
    if (target - now > interval_ || now - target > 4 * pace_period_) {
      ref_ts_ = rtp_ts;
      ref_tp_ = now;
      return now;
    }
    return target;
  }

  // The picture last scheduled was presented at `tp`.
  void presented(TimePoint tp) { last_present_ = tp; }

  // The picture interval the early limit uses (see above).
  Duration interval() const { return interval_; }

 private:
  static Duration ticks(int32_t n) {
    return Duration(static_cast<int64_t>(static_cast<double>(n) / 90000.0 * 1.0e9));
  }

  const Duration pace_period_;
  Duration interval_;
  bool ref_valid_   = false;
  bool prev_valid_  = false;
  uint32_t ref_ts_  = 0;
  uint32_t prev_ts_ = 0;
  TimePoint ref_tp_{};
  TimePoint last_present_{};
};

}  // namespace open_htj2k::rtp_recv
