#include "ui/audio_game_test.h"

#include <SDL3/SDL.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <print>
#include <thread>
#include <vector>

#include "system/boot.h"
#include "system/platform_state.h"
#include "ui/audio_output.h"

namespace ttyd {

namespace {

// A copy of what the renderer's thread gave the sink, made without allocating on that thread (the storage is made before the guest starts).
struct Capture {
    std::vector<s16> samples;
    std::atomic<size_t> used{0};
    std::atomic<u64> quanta{0};
    u32 channels = 0, rate = 0;
    AudioOutput* output = nullptr;
};
Capture g_capture;

void capture_sink(void* user, const s16* frames, u32 frame_count, u32 channels, u32 rate) {
    Capture& c = *static_cast<Capture*>(user);
    const size_t at = c.used.load(std::memory_order_relaxed), count = static_cast<size_t>(frame_count) * channels;
    if (at + count <= c.samples.size()) {
        std::memcpy(&c.samples[at], frames, count * sizeof(s16));
        c.channels = channels;
        c.rate = rate;
        c.used.store(at + count, std::memory_order_release);
    }
    c.quanta.fetch_add(1, std::memory_order_relaxed);
    AudioOutput::sink(c.output, frames, frame_count, channels, rate);
}

class GameAudioHost final : public PlayHost {
public:
    explicit GameAudioHost(fs::path raw, fs::path result) : raw_(std::move(raw)), result_(std::move(result)) {}
    std::vector<std::string> instance_extensions() override { return {}; }
    void graphics_ready() override {}
    void game_starting() override {
        g_capture.samples.assign(static_cast<size_t>(48000) * 2 * 20, 0);  // twenty seconds of stereo: the self-test runs well under one
        SDL_SetHint(SDL_HINT_AUDIO_DISK_OUTPUT_FILE, display(raw_).c_str());
        AudioOutputConfig config;
        // The renderer's first quanta come faster than real time (it catches up to its clock), so a ring bounded at three periods discards the oldest of them, and the first sound can be among
        // them: harmless in play, but this test is about the content and the wiring, so its ring is bound far above the burst and nothing is discarded.
        config.ring_periods = 64;
        config.target_periods = 60;
        if (!output_.open(config, open_error_, "disk")) return;  // never a real device: the open refuses any driver but the disk one
        opened_ = true;
        g_capture.output = &output_;
        audio_set_output(&capture_sink, &g_capture);
    }
    bool pump() override { return true; }

    void stopping(JsonWriter& report) override {
        audio_set_output(nullptr, nullptr);
        std::this_thread::sleep_for(std::chrono::milliseconds(250));  // what is still in the ring plays out
        const AudioOutputStats stats = output_.stats();
        output_.close();
        JsonWriter json;
        json.begin_object().field("command", "ttyd --selftest-audio-game").key("tests").begin_array();
        int failures = 0;
        auto check = [&](std::string_view name, bool ok, const std::string& detail = {}) {
            json.begin_object().field("name", name).field("ok", ok);
            if (!detail.empty()) json.field("detail", detail);
            json.end_object();
            if (!ok) ++failures;
        };
        check("the disk audio driver opened the output (and no other driver is ever used)", opened_, opened_ ? "disk" : open_error_);
        const size_t used = g_capture.used.load(std::memory_order_acquire);
        const u32 channels = g_capture.channels;
        check("the renderer's thread gave the sink 16-bit stereo at 48 kHz", opened_ && used > 0 && channels == 2 && g_capture.rate == 48000,
              std::format("{} quanta, {} frames, {} channels, {} Hz", g_capture.quanta.load(), channels ? used / channels : 0, channels, g_capture.rate));
        if (opened_ && used > 0 && channels == 2 && !stats.device_float && stats.device_rate == 48000 && stats.device_channels == 2) {
            std::vector<s16> written;
            if (fs::exists(raw_)) {
                const std::vector<u8> bytes = read_file(raw_);
                written.resize(bytes.size() / 2);
                std::memcpy(written.data(), bytes.data(), written.size() * 2);
            }
            const size_t frames = used / 2;
            size_t first = 0;
            while (first < frames && g_capture.samples[first * 2] == 0 && g_capture.samples[first * 2 + 1] == 0) ++first;
            if (first == frames) {
                check("the renderer's output has sound in it", false, "every frame is silence");
            } else {
                const size_t signature = std::min<size_t>(32, frames - first);
                size_t at = std::string::npos;
                for (size_t f = 0; f + signature <= written.size() / 2; ++f)
                    if (std::memcmp(&written[f * 2], &g_capture.samples[first * 2], signature * 4) == 0) {
                        at = f;
                        break;
                    }
                size_t mismatches = 0, compared = 0;
                if (at != std::string::npos) {
                    compared = std::min(frames - first, written.size() / 2 - at);
                    for (size_t f = 0; f < compared; ++f)
                        if (std::memcmp(&written[(at + f) * 2], &g_capture.samples[(first + f) * 2], 4) != 0) ++mismatches;
                }
                const bool exact = at != std::string::npos && compared == frames - first && mismatches == 0;
                check("every frame from the first sound on is in the disk driver's file bit for bit", exact,
                      at == std::string::npos ? "the first sound was not found in the file"
                                              : std::format("{} frames from frame {} of the file; {} of {} differ; the renderer's first sound is frame {} of {}", compared, at, mismatches, frames - first, first, frames));
                // The underruns are the silence after the last quantum, up to the close; the start-up silence is the prebuffer's.
                check("the ring discarded and overran nothing", stats.ring.trimmed_frames == 0 && stats.ring.overrun_frames == 0,
                      std::format("underrun events {} ({} frames: the silence after the last quantum, up to the close), discarded {} frames, overrun {}, start-up silence {} frames", stats.ring.underrun_events,
                                  stats.ring.underrun_frames, stats.ring.trimmed_frames, stats.ring.overrun_frames, stats.startup_silence_frames));
            }
        } else if (opened_) {
            check("the device took the game's format (16-bit stereo at 48 kHz)", false, std::format("{} Hz, {} channels, {}", stats.device_rate, stats.device_channels, stats.device_float ? "float" : "16-bit"));
        }
        json.end_array().field("ok", failures == 0).end_object();
        try {
            write_text(result_, json.text());
        } catch (const std::exception&) {
        }
        std::print(stderr, "{}", json.text());
        report.field("result_file", display(result_)).field("ok", failures == 0);
        if (failures != 0) {
            std::fflush(stderr);
            std::_Exit(1);  // the run's own end is "expected" whatever this said: the failure ends the process here
        }
    }

private:
    fs::path raw_, result_;
    AudioOutput output_;
    std::string open_error_;
    bool opened_ = false;
};

}  // namespace

int audio_game_selftest(const InstallPaths& paths) {
    const fs::path reports = paths.local / "reports";
    std::error_code ec;
    fs::create_directories(reports, ec);
    GameAudioHost host(reports / "audio-game-selftest.raw", reports / "ttyd-selftest-audio-game.json");
    RunOptions options;
    options.headless = true;  // no window: this host has none
    options.host = &host;
    options.selftest = "audio";
    options.seconds = 30;
    JsonWriter unused;
    return command_run(paths, options, unused);
}

}  // namespace ttyd
