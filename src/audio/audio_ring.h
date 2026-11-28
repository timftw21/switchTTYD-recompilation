#pragma once
// The play path of the audio (DESIGN.txt sections 5 and 8, step 5): the mixed output of the SDK's renderer (bind_audio.cpp: one quantum of 240 frames of 16-bit stereo at 48 kHz
// every 5 ms, produced on the renderer thread) goes into this ring, and the audio device's callback (src/ui/audio_output.cpp, SDL3) drains it.
//
// One producer thread and one consumer thread, no lock, no allocation after the constructor: the producer's push and the consumer's pop only read and write the two counters
// and the storage. An empty ring gives silence for the frames it lacks and counts the underrun (an event per pop that came up short, and the frames). A full ring drops the new
// frames and counts them. The consumer also bounds the latency: with more than `max_latency_frames` waiting it discards the oldest ones (counted), so a stalled device that
// wakes up again does not play seconds-old sound.
//
// Nothing here knows SDL: ttyd-tool's self-test checks the ring (bit for bit, across two threads).

#include <atomic>
#include <functional>
#include <memory>
#include <string_view>

#include "common/bytes.h"

namespace ttyd {

struct AudioRingStats {
    u64 frames_pushed = 0, frames_popped = 0;
    u64 underrun_events = 0, underrun_frames = 0;  // pops that found fewer frames than asked for, and the frames made up with silence
    u64 overrun_frames = 0;                        // frames the producer could not store
    u64 trimmed_frames = 0;                        // frames the consumer discarded to stay inside the latency bound
    u64 pops = 0;
    u64 occupancy_sum = 0, occupancy_max = 0;      // the frames waiting at each pop, before it took its own
};

class AudioRing {
public:
    // `capacity_frames` is rounded up to a power of two. The storage is allocated here, once.
    AudioRing(u32 capacity_frames, u32 channels);
    u32 channels() const { return channels_; }
    u32 capacity() const { return capacity_; }

    // The producer: stores up to `count` frames (interleaved), returns how many it stored.
    u32 push(const s16* frames, u32 count);
    // The consumer: fills `out` with `count` frames, silence where the ring has none; returns the frames that came from the ring. `gain` (0 to 1) scales the samples, exactly 1.0
    // copies them unchanged.
    // `peak_in`, when given, gets the largest absolute sample of what was taken before the gain (the play host's check that a volume does what it says).
    u32 pop(s16* out, u32 count, float gain = 1.0f, u32* peak_in = nullptr);

    // The most frames that may wait; more are discarded by the next pop (0: no bound). Set before the consumer starts.
    void set_max_latency_frames(u32 frames) { max_latency_ = frames; }
    u32 available() const;  // frames waiting now (either thread)
    AudioRingStats stats() const;

private:
    u32 channels_, capacity_, mask_;
    u32 max_latency_ = 0;
    std::unique_ptr<s16[]> data_;
    alignas(64) std::atomic<u64> write_{0};  // frames ever pushed
    alignas(64) std::atomic<u64> read_{0};   // frames ever popped or discarded
    // the producer's counters and the consumer's, apart so that neither writes the other's line
    alignas(64) std::atomic<u64> overrun_{0}, pushed_{0};
    alignas(64) std::atomic<u64> popped_{0}, underrun_events_{0}, underrun_frames_{0}, trimmed_{0}, pops_{0}, occupancy_sum_{0}, occupancy_max_{0};
};

// The self-test (ttyd-tool selftest): order and content across two threads, underruns, overruns, the latency bound, gain.
void audio_ring_selftest(const std::function<void(std::string_view, bool)>& check);

}  // namespace ttyd
