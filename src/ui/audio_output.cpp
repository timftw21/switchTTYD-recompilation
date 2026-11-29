#include "ui/audio_output.h"
#include "diagnostics/perf.h"

#include <SDL3/SDL.h>

#include <algorithm>
#include <cstring>
#include <format>

namespace ttyd {

namespace {
constexpr u32 kChunkFrames = 512;  // the callback's stack buffer: 512 frames of up to 8 channels
constexpr u32 kMaxChannels = 8;
}  // namespace

AudioOutput::AudioOutput() = default;
AudioOutput::~AudioOutput() { close(); }

std::vector<std::string> AudioOutput::playback_devices() {
    std::vector<std::string> names;
    if (!SDL_WasInit(SDL_INIT_AUDIO) && !SDL_InitSubSystem(SDL_INIT_AUDIO)) return names;
    int count = 0;
    if (SDL_AudioDeviceID* ids = SDL_GetAudioPlaybackDevices(&count)) {
        for (int i = 0; i < count; ++i)
            if (const char* name = SDL_GetAudioDeviceName(ids[i])) names.emplace_back(name);
        SDL_free(ids);
    }
    return names;
}

bool AudioOutput::open(const AudioOutputConfig& config, std::string& error, const std::string& driver_only) {
    close();
    if (config.channels == 0 || config.channels > kMaxChannels || config.rate == 0) {
        error = "the audio output needs 1 to 8 channels and a rate";
        return false;
    }
    config_ = config;
    ring_ = std::make_unique<AudioRing>(config.period_frames * config.ring_periods, config.channels);
    {  // the ring's bound counts the frames of the request too (a pop discards down to the bound plus what it takes): the ring holds `target_periods` periods when the device asks, at most
        const u32 bound = config.period_frames * config.target_periods, request = config.device_frames ? config.device_frames : config.period_frames;
        ring_->set_max_latency_frames(bound > request ? bound - request : request);
    }
    volume_.store(config.volume, std::memory_order_relaxed);
    mute_.store(config.mute, std::memory_order_relaxed);
    callbacks_ = requested_ = pending_sum_ = pending_max_ = startup_silence_ = 0;
    started_ = false;
    if (!driver_only.empty()) SDL_SetHint(SDL_HINT_AUDIO_DRIVER, driver_only.c_str());
    // the device's own buffer: one period of the renderer's quantum unless the configuration says otherwise
    SDL_SetHint(SDL_HINT_AUDIO_DEVICE_SAMPLE_FRAMES, std::to_string(config.device_frames ? config.device_frames : config.period_frames).c_str());
    if (!SDL_InitSubSystem(SDL_INIT_AUDIO)) {
        error = std::format("SDL_InitSubSystem(audio): {}", SDL_GetError());
        return false;
    }
    driver_ = SDL_GetCurrentAudioDriver() ? SDL_GetCurrentAudioDriver() : "";
    if (!driver_only.empty() && driver_ != driver_only) {
        error = std::format("the audio driver is \"{}\", not \"{}\": refusing to open a device", driver_, driver_only);
        SDL_QuitSubSystem(SDL_INIT_AUDIO);
        return false;
    }
    SDL_AudioDeviceID device = SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK;
    if (!config.device.empty()) {
        int count = 0;
        SDL_AudioDeviceID* ids = SDL_GetAudioPlaybackDevices(&count);
        bool found = false;
        for (int i = 0; ids && i < count && !found; ++i)
            if (const char* name = SDL_GetAudioDeviceName(ids[i]); name && config.device == name) {
                device = ids[i];
                found = true;
            }
        SDL_free(ids);
        if (!found) {
            error = std::format("no playback device is named \"{}\"", config.device);
            SDL_QuitSubSystem(SDL_INIT_AUDIO);
            return false;
        }
    }
    SDL_AudioSpec spec{};  // the game's own format: SDL converts it to the device's
    spec.format = SDL_AUDIO_S16;
    spec.channels = static_cast<int>(config.channels);
    spec.freq = static_cast<int>(config.rate);
    if (config.device_channels) {
        // a device of its own layout (the self-test's disk driver as a stereo device), the stream of the game's format bound to it
        SDL_AudioSpec device_spec{};
        device_spec.format = SDL_AUDIO_S16;
        device_spec.channels = static_cast<int>(config.device_channels);
        device_spec.freq = static_cast<int>(config.rate);
        const SDL_AudioDeviceID opened = SDL_OpenAudioDevice(device, &device_spec);
        if (!opened) {
            error = std::format("SDL_OpenAudioDevice: {}", SDL_GetError());
            SDL_QuitSubSystem(SDL_INIT_AUDIO);
            return false;
        }
        owned_device_ = opened;
        stream_ = SDL_CreateAudioStream(&spec, nullptr);
        if (stream_ && SDL_SetAudioStreamGetCallback(stream_, &AudioOutput::callback, this) && SDL_BindAudioStream(opened, stream_)) {
            // bound: the callback runs once the device does
        } else {
            error = std::format("the stream of the game's format on the device: {}", SDL_GetError());
            close();
            return false;
        }
    } else {
        stream_ = SDL_OpenAudioDeviceStream(device, &spec, &AudioOutput::callback, this);
        if (!stream_) {
            error = std::format("SDL_OpenAudioDeviceStream: {}", SDL_GetError());
            SDL_QuitSubSystem(SDL_INIT_AUDIO);
            return false;
        }
    }
    SDL_AudioSpec actual{};
    int frames = 0;
    if (SDL_GetAudioDeviceFormat(SDL_GetAudioStreamDevice(stream_), &actual, &frames)) {
        device_frames_ = static_cast<u32>(frames);
        device_rate_ = static_cast<u32>(actual.freq);
        device_channels_ = static_cast<u32>(actual.channels);
        device_float_ = actual.format == SDL_AUDIO_F32;
    }
    // the renderer thread may push from here on (before the device runs: the ring takes it)
    open_format_.store(pack_format(config.channels, config.rate), std::memory_order_relaxed);
    ring_ptr_.store(ring_.get(), std::memory_order_release);
    const bool resumed = owned_device_ ? SDL_ResumeAudioDevice(owned_device_) : SDL_ResumeAudioStreamDevice(stream_);
    if (!resumed) {
        error = std::format("resuming the audio device: {}", SDL_GetError());
        close();
        return false;
    }
    return true;
}

void AudioOutput::close() {
    ring_ptr_.store(nullptr, std::memory_order_release);  // no push from here on (the producer is stopped before the output is, see PlayHostImpl::stopping)
    open_format_.store(0, std::memory_order_relaxed);
    if (stream_) {
        SDL_DestroyAudioStream(stream_);  // a stream from SDL_OpenAudioDeviceStream also closes the device: the callback has returned by the time this does
        stream_ = nullptr;
        if (owned_device_) {
            SDL_CloseAudioDevice(owned_device_);
            owned_device_ = 0;
        }
        SDL_QuitSubSystem(SDL_INIT_AUDIO);
    } else if (owned_device_) {
        SDL_CloseAudioDevice(owned_device_);
        owned_device_ = 0;
        SDL_QuitSubSystem(SDL_INIT_AUDIO);
    }
}

void AudioOutput::sink(void* self, const s16* frames, u32 frame_count, u32 channels, u32 rate) {
    PerfScope zone(PerfZone::AudioMix);
    AudioOutput& o = *static_cast<AudioOutput*>(self);
    const u64 format = pack_format(channels, rate);
    if (AudioRing* ring = o.ring_ptr_.load(std::memory_order_acquire); ring && o.open_format_.load(std::memory_order_relaxed) == format) {
        ring->push(frames, frame_count);
        return;
    }
    // Not open (before the game's first sound) or open for another format: the quantum is not played; the main thread's loop opens the output for this format.
    o.wanted_format_.store(format, std::memory_order_relaxed);
    o.not_pushed_.fetch_add(1, std::memory_order_relaxed);
}

// The audio thread: nothing here allocates, locks, logs or touches a file.
void AudioOutput::callback(void* user, SDL_AudioStream* stream, int additional_amount, int total_amount) {
    (void)total_amount;
    AudioOutput& o = *static_cast<AudioOutput*>(user);
    const u32 channels = o.config_.channels;
    const int frame_bytes = static_cast<int>(channels * sizeof(s16));
    const float gain = o.mute_.load(std::memory_order_relaxed) ? 0.0f : o.volume_.load(std::memory_order_relaxed);
    const u64 available = o.ring_->available();
    // the latency the listener gets: frames beyond the ring's bound are discarded by the pop below, not played late
    const u64 bound = static_cast<u64>(o.config_.period_frames) * o.config_.target_periods;
    const u64 waiting = bound ? std::min(available, bound) : available;
    o.callbacks_.fetch_add(1, std::memory_order_relaxed);
    o.requested_.fetch_add(static_cast<u64>(std::max(additional_amount, 0) / frame_bytes), std::memory_order_relaxed);
    o.pending_sum_.fetch_add(waiting, std::memory_order_relaxed);
    if (waiting > o.pending_max_.load(std::memory_order_relaxed)) o.pending_max_.store(waiting, std::memory_order_relaxed);
    s16 chunk[kChunkFrames * kMaxChannels];
    if (!o.started_) {  // until the ring first holds the prebuffer the device plays silence, which is not an underrun
        if (available < o.config_.prebuffer_frames) {
            std::memset(chunk, 0, sizeof(chunk));
            while (additional_amount >= frame_bytes) {
                const u32 frames = std::min<u32>(kChunkFrames, static_cast<u32>(additional_amount / frame_bytes));
                if (!SDL_PutAudioStreamData(stream, chunk, static_cast<int>(frames) * frame_bytes)) return;
                o.startup_silence_.fetch_add(frames, std::memory_order_relaxed);
                additional_amount -= static_cast<int>(frames) * frame_bytes;
            }
            return;
        }
        o.started_ = true;
    }
    o.last_gain_.store(gain, std::memory_order_relaxed);
    while (additional_amount >= frame_bytes) {
        const u32 frames = std::min<u32>(kChunkFrames, static_cast<u32>(additional_amount / frame_bytes));
        u32 in = 0, out = 0;
        o.ring_->pop(chunk, frames, gain, &in);
        for (size_t i = 0; i < static_cast<size_t>(frames) * channels; ++i) out = std::max<u32>(out, static_cast<u32>(std::abs(static_cast<int>(chunk[i]))));
        if (in > o.peak_in_.load(std::memory_order_relaxed)) o.peak_in_.store(in, std::memory_order_relaxed);
        if (out > o.peak_out_.load(std::memory_order_relaxed)) o.peak_out_.store(out, std::memory_order_relaxed);
        if (!SDL_PutAudioStreamData(stream, chunk, static_cast<int>(frames) * frame_bytes)) return;
        additional_amount -= static_cast<int>(frames) * frame_bytes;
    }
}

AudioOutput::Peaks AudioOutput::take_peaks() {
    Peaks p;
    p.in = peak_in_.exchange(0, std::memory_order_relaxed);
    p.out = peak_out_.exchange(0, std::memory_order_relaxed);
    p.gain = last_gain_.load(std::memory_order_relaxed);
    return p;
}

AudioOutputStats AudioOutput::stats() const {
    AudioOutputStats s;
    if (!ring_) return s;
    s.ring = ring_->stats();
    s.callbacks = callbacks_.load(std::memory_order_relaxed);
    s.frames_requested = requested_.load(std::memory_order_relaxed);
    s.startup_silence_frames = startup_silence_.load(std::memory_order_relaxed);
    s.pending_sum_frames = pending_sum_.load(std::memory_order_relaxed);
    s.device_buffer_frames = device_frames_;
    s.device_rate = device_rate_;
    s.device_channels = device_channels_;
    s.device_float = device_float_;
    if (s.callbacks) s.ring_mean_frames = static_cast<double>(pending_sum_.load(std::memory_order_relaxed)) / static_cast<double>(s.callbacks);
    s.ring_max_frames = pending_max_.load(std::memory_order_relaxed);
    s.latency_mean_frames = s.ring_mean_frames + device_frames_;
    s.latency_max_frames = s.ring_max_frames + device_frames_;
    return s;
}

void AudioOutput::report(JsonWriter& json) const {
    const AudioOutputStats s = stats();
    const double period = static_cast<double>(config_.period_frames);
    json.key("audio_output").begin_object();
    json.field("game_channels", config_.channels).field("game_rate", config_.rate).field("quanta_not_pushed_before_the_output_opened", not_pushed_.load(std::memory_order_relaxed));
    json.field("driver", driver_).field("device_rate", s.device_rate).field("device_channels", s.device_channels).field("device_float", s.device_float).field("device_buffer_frames", s.device_buffer_frames);
    json.field("callbacks", s.callbacks).field("frames_requested", s.frames_requested).field("frames_pushed", s.ring.frames_pushed).field("frames_played_from_ring", s.ring.frames_popped);
    json.field("startup_silence_frames", s.startup_silence_frames);
    json.field("underrun_events", s.ring.underrun_events).field("underrun_frames", s.ring.underrun_frames).field("overrun_frames", s.ring.overrun_frames).field("trimmed_frames", s.ring.trimmed_frames);
    json.field("ring_mean_frames", s.ring_mean_frames).field("ring_max_frames", s.ring_max_frames);
    json.field("latency_mean_periods", period > 0 ? s.latency_mean_frames / period : 0.0).field("latency_max_periods", period > 0 ? static_cast<double>(s.latency_max_frames) / period : 0.0);
    json.field("latency_mean_ms", config_.rate ? s.latency_mean_frames * 1000.0 / config_.rate : 0.0).end_object();
}

}  // namespace ttyd
