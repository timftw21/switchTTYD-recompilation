#pragma once
// run --time-scale <x>: the guest's clock runs x times as fast as the host's (D1 item 5). A diagnostic for reaching a late present quickly with the timeline of a paced run: every time
// source the game sees (the system counter, svcGetSystemTick, every sleep and wait timeout, the 60 Hz vblank the display waits for, the audio renderer's quanta, the movie's
// audio-against-video sync) runs on the one scaled clock, so the game's own frame cadence, its audio and its movies keep their relations to each other and to the presents, and the
// scripted inputs (which are keyed by present) land on the same scenes. What gets faster is the real time the run takes: it is limited by what the machine can do per present (the
// translated code, the GPU, the movie decoder) and not by the vblank. A scale the machine cannot keep up with makes the frames late in guest time, as on a slow console; the report
// counts the late flips. 1 (the default) changes nothing: accuracy runs never set it.
//
// Scale is kept in thousandths so that the hot path (the system counter, read by the game's own code) is an integer multiply.

#include <atomic>
#include <limits>

#include "common/bytes.h"

namespace ttyd {

inline std::atomic<u32> g_time_scale_milli{1000};
inline std::atomic<u64> g_time_scale_anchor_ns{0};  // the host's steady clock (ns) when the scale was set: guest time continues from the unscaled clock there

inline u32 time_scale_milli() { return g_time_scale_milli.load(std::memory_order_acquire); }
inline bool time_scale_active() { return time_scale_milli() != 1000; }

// A duration the guest asked for (a sleep, a wait timeout), in the real time it takes on the host.
inline u64 guest_to_real_ns(u64 guest_ns) {
    const u32 scale = time_scale_milli();
    constexpr u64 limit = std::numeric_limits<s64>::max();  // host nanoseconds are signed
    if (scale == 1000 || guest_ns > limit) return guest_ns;  // preserve negative/infinite timeout encodings
    const u64 whole = guest_ns / scale;
    const u64 fraction = ((guest_ns % scale) * 1000 + scale - 1) / scale;
    if (whole > (limit - fraction) / 1000) return limit;
    return whole * 1000 + fraction;
}

// The host's steady clock (ns) as the guest's: unchanged at scale 1, else the anchor plus the time since it, scaled.
inline u64 real_to_guest_clock_ns(u64 real_ns) {
    const u32 scale = time_scale_milli();
    if (scale == 1000) return real_ns;
    const u64 anchor = g_time_scale_anchor_ns.load(std::memory_order_relaxed);
    if (real_ns <= anchor) return real_ns;
    const auto guest = anchor + static_cast<unsigned __int128>(real_ns - anchor) * scale / 1000;
    return guest > std::numeric_limits<u64>::max() ? std::numeric_limits<u64>::max() : static_cast<u64>(guest);
}

// Sets the scale (before the guest starts), anchored at `now_ns` (the host's steady clock).
inline void time_scale_set(u32 milli, u64 now_ns) {
    g_time_scale_anchor_ns.store(now_ns, std::memory_order_relaxed);
    g_time_scale_milli.store(std::clamp(milli, 100u, 64000u), std::memory_order_release);
}

}  // namespace ttyd
