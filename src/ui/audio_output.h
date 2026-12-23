#pragma once
// The audio device of the played game (DESIGN.txt sections 5 and 8, step 5): an SDL3 audio stream whose callback drains the lock-free ring that the renderer thread fills
// (src/audio/audio_ring.h, bind_audio.cpp's output sink). Part of ttyd only.
//
// What the callback does: asks the ring for the frames the device wants, in chunks on its own stack, and puts them in the stream. No allocation, lock, logging or file access. An
// empty ring plays silence and counts the underrun. The volume and the mute switch are atomics the settings change; the device name is chosen at open.
//
// Latency. Two parts: the device's own buffer (SDL_HINT_AUDIO_DEVICE_SAMPLE_FRAMES, one period of 5 ms; the platform may give more, and `stats()` says what it gave) and what waits in the
// ring when the device asks. The device plays silence until the ring first holds a period and a half, so one late quantum is not a gap, and the consumer keeps the ring to `target_periods`
// periods by discarding the oldest frames beyond that (src/audio/audio_ring.h). In steady state that is a period and a half in the ring and one in the device: two and a half periods
// (12.5 ms), three at the most on average and four after a stall. `stats()` reports it as measured.
//
// A run that is headless never gets here: the headless path opens no device (bind_audio.cpp only calls a sink that was set).

#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include "audio/audio_ring.h"
#include "common/json.h"

struct SDL_AudioStream;

namespace ttyd {

struct AudioOutputConfig {
    u32 rate = 48000, channels = 2;
    u32 period_frames = 240;   // the renderer's quantum: 240 frames of 48 kHz = 5 ms
    u32 ring_periods = 32;     // the ring's capacity in periods (160 ms)
    u32 target_periods = 3;    // the most periods that may wait in the ring when the device asks (more are discarded)
    u32 prebuffer_frames = 360;  // the device plays silence (not counted as an underrun) until the ring first holds this many: a period and a half, so one late quantum is not a gap
    u32 device_frames = 0;     // the device's own buffer, in frames; 0: one period
    // The stream is always in the game's own format (16-bit, `channels` at `rate`: the stereo mix the SDK makes for a console's stereo output, bind_audio.cpp), and SDL converts it to what the
    // device takes: nothing to do for a stereo device, the front pair of a 5.1 one. `device_channels` (0: the device the stream opens with) makes the device a stereo or other layout of its own,
    // which is how the self-test puts the disk driver behind a stream of another layout.
    u32 device_channels = 0;
    float volume = 1.0f;       // 0 to 1
    bool mute = false;
    std::string device;        // a playback device's name; empty: the default one
};

struct AudioOutputStats {
    AudioRingStats ring;
    u64 callbacks = 0;
    u64 frames_requested = 0;
    u32 device_buffer_frames = 0;       // the device's own buffer (SDL_GetAudioDeviceFormat)
    u64 startup_silence_frames = 0;     // silence played before the ring first held the prebuffer
    u64 pending_sum_frames = 0;         // the sum over the callbacks of the frames waiting in the ring (the mean is this over `callbacks`)
    u32 device_rate = 0, device_channels = 0;
    bool device_float = false;          // the device takes 32-bit float (SDL converts from our 16-bit)
    // The latency the listener gets, in frames of the stream: what waited in the ring at each request (mean and largest) plus the device's buffer.
    double ring_mean_frames = 0;
    u64 ring_max_frames = 0;
    double latency_mean_frames = 0;
    u64 latency_max_frames = 0;
};

class AudioOutput {
public:
    AudioOutput();
    ~AudioOutput();
    // Opens the device and starts it. False with the reason when SDL or the device fails. `driver_only`: a driver name ("disk", "dummy") the open must end up with (the self-test's
    // way of never reaching a real device); empty: SDL's own choice.
    bool open(const AudioOutputConfig& config, std::string& error, const std::string& driver_only = {});
    void close();
    bool is_open() const { return stream_ != nullptr; }

    // What the sink function of bind_audio.cpp calls (the renderer thread): the ring's push, nothing else. A quantum of a format the output is not open for (it is not open yet, which
    // is before the game's first sound) is not pushed: its format is kept for `wanted_format`, which the main thread's loop reads to open the output for the game's own format.
    static void sink(void* self, const s16* frames, u32 frame_count, u32 channels, u32 rate);
    static constexpr u64 pack_format(u32 channels, u32 rate) { return (u64{channels} << 32) | rate; }
    u64 wanted_format() const { return wanted_format_.load(std::memory_order_relaxed); }  // the last format the sink was handed that the output was not open for (0: none)
    u64 open_format() const { return open_format_.load(std::memory_order_acquire); }      // the format the output is open for (0: closed)
    u64 quanta_before_open() const { return not_pushed_.load(std::memory_order_relaxed); }
    void set_volume(float volume) { volume_.store(volume, std::memory_order_relaxed); }
    void set_mute(bool mute) { mute_.store(mute, std::memory_order_relaxed); }
    // The largest absolute sample the callback took from the ring (before the volume) and handed to the device (after it) since the last call, and the gain it last applied: the scripted
    // session's numbers for "volume 0.5 halves what is played" and "mute plays nothing".
    struct Peaks {
        u32 in = 0, out = 0;
        float gain = 1.0f;
    };
    Peaks take_peaks();
    AudioOutputStats stats() const;
    u32 pending_frames() const { return ring_ ? ring_->available() : 0; }  // frames waiting in the ring (the self-test's producer follows it)
    void reset_latency_max() { pending_max_.store(0, std::memory_order_relaxed); }  // starts a new window for the largest ring occupancy seen
    void report(JsonWriter& json) const;
    const std::string& driver() const { return driver_; }
    // The names of the playback devices SDL sees (the settings list them).
    static std::vector<std::string> playback_devices();

private:
    static void callback(void* user, SDL_AudioStream* stream, int additional_amount, int total_amount);
    AudioOutputConfig config_;
    std::unique_ptr<AudioRing> ring_;
    std::atomic<AudioRing*> ring_ptr_{nullptr};   // `ring_` as the renderer thread sees it: set when the output is open, null while it is not
    std::atomic<u64> open_format_{0}, wanted_format_{0}, not_pushed_{0};
    std::atomic<u32> peak_in_{0}, peak_out_{0};
    std::atomic<float> last_gain_{1.0f};
    SDL_AudioStream* stream_ = nullptr;
    u32 owned_device_ = 0;                        // a device opened apart from the stream (config.device_channels): closed with it
    std::string driver_;
    std::atomic<float> volume_{1.0f};
    std::atomic<bool> mute_{false};
    std::atomic<u64> callbacks_{0}, requested_{0}, startup_silence_{0};
    std::atomic<u64> pending_sum_{0}, pending_max_{0};
    bool started_ = false;  // the audio thread's own: the ring has held the prebuffer once
    u32 device_frames_ = 0, device_rate_ = 0, device_channels_ = 0;
    bool device_float_ = false;
};

}  // namespace ttyd
