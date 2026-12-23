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

// How the driver's file differs from what the renderer gave the sink, both from the first sound on (`captured` from frame `first`, `written` from frame `at`).
struct Comparison {
    size_t compared = 0, differ = 0;
    size_t added = 0;       // frames of silence the file has more
    bool complete = false;  // every captured frame was looked for
    bool renderer_ended = false;
    bool exact(u64 underrun_frames) const { return complete && differ == 0 && added <= underrun_frames; }
};

// The guest test closes its renderer before it plays through an AudioOut. Nothing gives sound in between, and a ring that runs dry there makes the device play silence, as it must, which moves the rest
// of the file back. So silence may be longer in the file than in the capture. The AudioOut's frames then come by the clock with nothing waiting in the ring, so a producer that wakes late leaves a gap
// inside its sound too. Every frame must be there, in order, with no more silence between them than the ring counted, and with none inside the renderer's sound.
Comparison compare_played(const std::vector<s16>& captured, size_t first, size_t frames, const std::vector<s16>& written, size_t at) {
    Comparison result;
    const auto silent = [](const std::vector<s16>& samples, size_t frame) { return samples[frame * 2] == 0 && samples[frame * 2 + 1] == 0; };
    constexpr size_t kPause = 2400;  // the silence between the closed renderer and the AudioOut is longer than this; the renderer's sound has none
    size_t f = first, w = at, quiet = 0;
    while (f < frames && w < written.size() / 2) {
        if (std::memcmp(&written[w * 2], &captured[f * 2], 4) != 0) {
            if (silent(written, w) && (quiet > 0 || result.renderer_ended)) {
                ++result.added;
                ++w;
                continue;
            }
            ++result.differ;
        }
        ++result.compared;
        quiet = silent(captured, f) ? quiet + 1 : 0;
        if (quiet >= kPause) result.renderer_ended = true;
        ++f;
        ++w;
    }
    result.complete = f == frames;
    return result;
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
                Comparison played;
                if (at != std::string::npos) played = compare_played(g_capture.samples, first, frames, written, at);
                check("every frame from the first sound on is in the disk driver's file, in order, with nothing added but the silence of a ring that ran dry", at != std::string::npos && played.exact(stats.ring.underrun_frames),
                      at == std::string::npos ? "the first sound was not found in the file"
                                              : std::format("{} of {} frames compared from frame {} of the file; {} differ, {} frames of silence added; the renderer's first sound is frame {} of {}", played.compared, frames - first, at,
                                                            played.differ, played.added, first, frames));
                if (at != std::string::npos && at + 100 < written.size() / 2) {  // the comparison itself: a hole in the sound and a frame that is missing are found
                    size_t last = written.size() / 2 - 1;  // the last frame of the AudioOut's sound
                    while (last > at + 100 && written[last * 2] == 0 && written[last * 2 + 1] == 0) --last;
                    std::vector<s16> hole = written, missing = written, late_hole = written, late_missing = written;
                    late_hole[(last - 50) * 2] = late_hole[(last - 50) * 2 + 1] = 0;
                    late_missing.erase(late_missing.begin() + static_cast<std::ptrdiff_t>((last - 50) * 2), late_missing.begin() + static_cast<std::ptrdiff_t>((last - 49) * 2));
                    hole[(at + 50) * 2] = hole[(at + 50) * 2 + 1] = 0;
                    missing.erase(missing.begin() + static_cast<std::ptrdiff_t>((at + 50) * 2), missing.begin() + static_cast<std::ptrdiff_t>((at + 51) * 2));
                    const auto noticed = [&](const std::vector<s16>& damaged) { return !compare_played(g_capture.samples, first, frames, damaged, at).exact(stats.ring.underrun_frames); };
                    check("a silent frame inside the sound and a missing one would be noticed, in the renderer's part and in the AudioOut's", played.renderer_ended && noticed(hole) && noticed(missing) && noticed(late_hole) && noticed(late_missing));
                }
                // The underruns are the silence after the last quantum, up to the close, and between the closed renderer and the AudioOut; the start-up silence is the prebuffer's.
                check("the ring discarded and overran nothing", stats.ring.trimmed_frames == 0 && stats.ring.overrun_frames == 0,
                      std::format("underrun events {} ({} frames: the silence after the renderer and after the last quantum, up to the close), discarded {} frames, overrun {}, start-up silence {} frames", stats.ring.underrun_events,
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
