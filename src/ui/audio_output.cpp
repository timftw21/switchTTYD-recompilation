#include "ui/audio_output.h"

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
    SDL_AudioSpec spec{};
    spec.format = SDL_AUDIO_S16;
    spec.channels = static_cast<int>(config.channels);
    spec.freq = static_cast<int>(config.rate);
    stream_ = SDL_OpenAudioDeviceStream(device, &spec, &AudioOutput::callback, this);
    if (!stream_) {
        error = std::format("SDL_OpenAudioDeviceStream: {}", SDL_GetError());
        SDL_QuitSubSystem(SDL_INIT_AUDIO);
        return false;
    }
    SDL_AudioSpec actual{};
    int frames = 0;
    if (SDL_GetAudioDeviceFormat(SDL_GetAudioStreamDevice(stream_), &actual, &frames)) {
        device_frames_ = static_cast<u32>(frames);
        device_rate_ = static_cast<u32>(actual.freq);
        device_channels_ = static_cast<u32>(actual.channels);
        device_float_ = actual.format == SDL_AUDIO_F32;
    }
    if (!SDL_ResumeAudioStreamDevice(stream_)) {
        error = std::format("SDL_ResumeAudioStreamDevice: {}", SDL_GetError());
        close();
        return false;
    }
    return true;
}

void AudioOutput::close() {
    if (stream_) {
        SDL_DestroyAudioStream(stream_);  // also closes the device: the callback has returned by the time this does
        stream_ = nullptr;
        SDL_QuitSubSystem(SDL_INIT_AUDIO);
    }
}

void AudioOutput::sink(void* self, const s16* frames, u32 frame_count, u32 channels, u32 rate) {
    AudioOutput& o = *static_cast<AudioOutput*>(self);
    if (channels != o.config_.channels || rate != o.config_.rate || !o.ring_) return;  // a format the device was not opened for is not played
    o.ring_->push(frames, frame_count);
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
    while (additional_amount >= frame_bytes) {
        const u32 frames = std::min<u32>(kChunkFrames, static_cast<u32>(additional_amount / frame_bytes));
        o.ring_->pop(chunk, frames, gain);
        if (!SDL_PutAudioStreamData(stream, chunk, static_cast<int>(frames) * frame_bytes)) return;
        additional_amount -= static_cast<int>(frames) * frame_bytes;
    }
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
    json.field("driver", driver_).field("device_rate", s.device_rate).field("device_channels", s.device_channels).field("device_float", s.device_float).field("device_buffer_frames", s.device_buffer_frames);
    json.field("callbacks", s.callbacks).field("frames_requested", s.frames_requested).field("frames_pushed", s.ring.frames_pushed).field("frames_played_from_ring", s.ring.frames_popped);
    json.field("startup_silence_frames", s.startup_silence_frames);
    json.field("underrun_events", s.ring.underrun_events).field("underrun_frames", s.ring.underrun_frames).field("overrun_frames", s.ring.overrun_frames).field("trimmed_frames", s.ring.trimmed_frames);
    json.field("ring_mean_frames", s.ring_mean_frames).field("ring_max_frames", s.ring_max_frames);
    json.field("latency_mean_periods", period > 0 ? s.latency_mean_frames / period : 0.0).field("latency_max_periods", period > 0 ? static_cast<double>(s.latency_max_frames) / period : 0.0);
    json.field("latency_mean_ms", config_.rate ? s.latency_mean_frames * 1000.0 / config_.rate : 0.0).end_object();
}

}  // namespace ttyd
