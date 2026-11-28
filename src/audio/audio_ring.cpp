#include "audio/audio_ring.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace ttyd {

AudioRing::AudioRing(u32 capacity_frames, u32 channels) : channels_(channels) {
    capacity_ = std::bit_ceil(std::max(capacity_frames, 2u));
    mask_ = capacity_ - 1;
    data_ = std::make_unique<s16[]>(static_cast<size_t>(capacity_) * channels);
}

u32 AudioRing::available() const {
    const u64 w = write_.load(std::memory_order_acquire), r = read_.load(std::memory_order_acquire);
    return static_cast<u32>(w - r);
}

u32 AudioRing::push(const s16* frames, u32 count) {
    const u64 w = write_.load(std::memory_order_relaxed), r = read_.load(std::memory_order_acquire);
    const u32 room = capacity_ - static_cast<u32>(w - r);
    const u32 take = std::min(count, room);
    if (take < count) overrun_.fetch_add(count - take, std::memory_order_relaxed);
    const u32 start = static_cast<u32>(w) & mask_;
    const u32 first = std::min(take, capacity_ - start);
    std::memcpy(data_.get() + static_cast<size_t>(start) * channels_, frames, static_cast<size_t>(first) * channels_ * sizeof(s16));
    if (take > first) std::memcpy(data_.get(), frames + static_cast<size_t>(first) * channels_, static_cast<size_t>(take - first) * channels_ * sizeof(s16));
    write_.store(w + take, std::memory_order_release);
    pushed_.fetch_add(take, std::memory_order_relaxed);
    return take;
}

u32 AudioRing::pop(s16* out, u32 count, float gain, u32* peak_in) {
    const u64 w = write_.load(std::memory_order_acquire);
    u64 r = read_.load(std::memory_order_relaxed);
    u32 waiting = static_cast<u32>(w - r);
    pops_.fetch_add(1, std::memory_order_relaxed);
    occupancy_sum_.fetch_add(waiting, std::memory_order_relaxed);
    if (waiting > occupancy_max_.load(std::memory_order_relaxed)) occupancy_max_.store(waiting, std::memory_order_relaxed);
    if (max_latency_ && waiting > max_latency_ + count) {  // too far behind: the oldest go
        const u32 drop = waiting - max_latency_ - count;
        r += drop;
        waiting -= drop;
        trimmed_.fetch_add(drop, std::memory_order_relaxed);
    }
    const u32 take = std::min(count, waiting);
    const u32 start = static_cast<u32>(r) & mask_;
    const u32 first = std::min(take, capacity_ - start);
    const size_t samples_first = static_cast<size_t>(first) * channels_, samples_all = static_cast<size_t>(take) * channels_;
    const s16* source = data_.get() + static_cast<size_t>(start) * channels_;
    if (peak_in) {
        u32 peak = *peak_in;
        for (size_t i = 0; i < samples_first; ++i) peak = std::max<u32>(peak, static_cast<u32>(std::abs(static_cast<int>(source[i]))));
        for (size_t i = samples_first; i < samples_all; ++i) peak = std::max<u32>(peak, static_cast<u32>(std::abs(static_cast<int>(data_[i - samples_first]))));
        *peak_in = peak;
    }
    if (gain >= 1.0f) {
        std::memcpy(out, source, samples_first * sizeof(s16));
        if (take > first) std::memcpy(out + samples_first, data_.get(), (samples_all - samples_first) * sizeof(s16));
    } else {
        const float g = std::max(gain, 0.0f);
        for (size_t i = 0; i < samples_first; ++i) out[i] = static_cast<s16>(std::lround(std::clamp(source[i] * g, -32768.0f, 32767.0f)));
        for (size_t i = samples_first; i < samples_all; ++i) out[i] = static_cast<s16>(std::lround(std::clamp(data_[i - samples_first] * g, -32768.0f, 32767.0f)));
    }
    if (take < count) {
        std::memset(out + samples_all, 0, static_cast<size_t>(count - take) * channels_ * sizeof(s16));
        underrun_events_.fetch_add(1, std::memory_order_relaxed);
        underrun_frames_.fetch_add(count - take, std::memory_order_relaxed);
    }
    popped_.fetch_add(take, std::memory_order_relaxed);
    read_.store(r + take, std::memory_order_release);
    return take;
}

AudioRingStats AudioRing::stats() const {
    AudioRingStats s;
    s.frames_pushed = pushed_.load(std::memory_order_relaxed);
    s.frames_popped = popped_.load(std::memory_order_relaxed);
    s.underrun_events = underrun_events_.load(std::memory_order_relaxed);
    s.underrun_frames = underrun_frames_.load(std::memory_order_relaxed);
    s.overrun_frames = overrun_.load(std::memory_order_relaxed);
    s.trimmed_frames = trimmed_.load(std::memory_order_relaxed);
    s.pops = pops_.load(std::memory_order_relaxed);
    s.occupancy_sum = occupancy_sum_.load(std::memory_order_relaxed);
    s.occupancy_max = occupancy_max_.load(std::memory_order_relaxed);
    return s;
}

// ---- the self-test ------------------------------------------------------------------------------------------------------------------------------------

void audio_ring_selftest(const std::function<void(std::string_view, bool)>& check) {
    {
        // a stream of numbered frames across two threads: nothing lost, repeated or reordered, however the pushes and the pops are sliced
        AudioRing ring(1024, 2);
        const u32 total = 200000;
        std::vector<s16> got;
        got.reserve(static_cast<size_t>(total) * 2);
        std::thread producer([&] {
            std::vector<s16> chunk(240 * 2);
            u32 next = 0;
            while (next < total) {
                const u32 n = std::min<u32>(1 + (next * 7) % 240, total - next);
                for (u32 i = 0; i < n; ++i) {
                    chunk[i * 2] = static_cast<s16>((next + i) & 0x7FFF);
                    chunk[i * 2 + 1] = static_cast<s16>(~((next + i) & 0x7FFF));
                }
                u32 done = 0;
                while (done < n) {
                    done += ring.push(chunk.data() + done * 2, n - done);
                    if (done < n) std::this_thread::yield();
                }
                next += n;
            }
        });
        std::vector<s16> out(512 * 2);
        u64 received = 0;
        u32 slice = 1;
        while (received < total) {
            slice = 1 + (slice * 13 + 5) % 511;
            const u32 want = static_cast<u32>(std::min<u64>(slice, total - received));
            const u32 took = ring.pop(out.data(), want);
            got.insert(got.end(), out.begin(), out.begin() + static_cast<size_t>(took) * 2);
            received += took;
            if (took == 0) std::this_thread::yield();
        }
        producer.join();
        bool exact = got.size() == static_cast<size_t>(total) * 2;
        for (u32 i = 0; exact && i < total; ++i) exact = got[i * 2] == static_cast<s16>(i & 0x7FFF) && got[i * 2 + 1] == static_cast<s16>(~(i & 0x7FFF));
        const AudioRingStats s = ring.stats();
        // (the producer here retries what a full ring refused, and a refusal is counted as an overrun: the number of overruns is not the thing under test, the stored frames are)
        check("audio ring: 200,000 frames across two threads arrive in order and unchanged, however the slices fall", exact && s.frames_pushed == total && s.frames_popped == total);
    }
    {
        AudioRing ring(8, 2);
        std::vector<s16> in(20), out(20, 77);
        for (size_t i = 0; i < in.size(); ++i) in[i] = static_cast<s16>(i + 1);
        const u32 stored = ring.push(in.data(), 10);  // 10 frames into 8: the last 2 are dropped
        const u32 took = ring.pop(out.data(), 5);
        const AudioRingStats s = ring.stats();
        check("audio ring: a full ring drops the new frames and counts them", stored == 8 && took == 5 && s.overrun_frames == 2 && out[0] == 1 && out[9] == 10);
        const u32 later = ring.pop(out.data(), 6);  // 3 frames left: 3 real, 3 of silence
        const AudioRingStats t = ring.stats();
        bool silent = true;
        for (size_t i = 6; i < 12; ++i) silent &= out[i] == 0;
        check("audio ring: an empty ring plays silence for the frames it lacks and counts the underrun", later == 3 && t.underrun_events == 1 && t.underrun_frames == 3 && silent && out[0] == 11 && out[5] == 16);
        // wrap-around: the write position crosses the end of the storage
        ring.push(in.data(), 6);
        ring.pop(out.data(), 4);
        ring.push(in.data() + 8, 6);  // frames 4 and 5 of the first push are still waiting; the new six start at storage frame 6 and wrap
        std::vector<s16> all(24, 0);
        const u32 n = ring.pop(all.data(), 8);
        check("audio ring: frames that wrap round the end of the storage keep their order", n == 8 && all[0] == 9 && all[3] == 12 && all[4] == 9 && all[5] == 10 && all[15] == 20);
    }
    {
        AudioRing ring(1024, 1);
        ring.set_max_latency_frames(100);
        std::vector<s16> in(600);
        for (size_t i = 0; i < in.size(); ++i) in[i] = static_cast<s16>(i);
        ring.push(in.data(), 600);
        std::vector<s16> out(50);
        ring.pop(out.data(), 50);
        const AudioRingStats s = ring.stats();
        check("audio ring: a consumer that fell behind drops the oldest frames to stay inside the latency bound", s.trimmed_frames == 600 - 100 - 50 && out[0] == 450 && out[49] == 499);
    }
    {
        AudioRing ring(16, 2);
        const s16 in[8] = {1000, -1000, 32767, -32768, 100, 0, -3, 3};
        ring.push(in, 4);
        s16 out[8];
        ring.pop(out, 4, 0.5f);
        check("audio ring: a gain below 1 scales and rounds the samples and saturates nothing it should not (1.0 copies them unchanged)", out[0] == 500 && out[1] == -500 && out[2] == 16384 && out[3] == -16384 && out[4] == 50 && out[5] == 0 && out[6] == -2 && out[7] == 2);
        ring.push(in, 4);
        ring.pop(out, 4, 1.0f);
        check("audio ring: a gain of 1 is bit-exact", std::memcmp(out, in, sizeof in) == 0);
    }
}

}  // namespace ttyd
