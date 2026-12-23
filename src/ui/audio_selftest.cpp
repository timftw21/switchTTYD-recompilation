#include "ui/audio_selftest.h"

#include <SDL3/SDL.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <functional>
#include <thread>
#include <vector>

#include "system/host.h"
#include "ui/audio_output.h"

namespace ttyd {

namespace {

constexpr u32 kPeriod = 240, kRate = 48000, kChannels = 2;
constexpr u32 kMarkerFrames = 32;

// Frames of the game's format: a marker the test can find, then tones, a click, a stretch of digital silence and a burst of full scale.
std::vector<s16> synthetic(u32 quanta, u32 seed) {
    std::vector<s16> out(static_cast<size_t>(quanta) * kPeriod * kChannels, 0);
    for (u32 f = 0; f < quanta * kPeriod; ++f) {
        const double t = static_cast<double>(f) / kRate;
        double l = 12000.0 * std::sin(2 * 3.14159265358979 * 440.0 * t) + 3000.0 * std::sin(2 * 3.14159265358979 * 3000.0 * t);
        double r = 10000.0 * std::sin(2 * 3.14159265358979 * 660.0 * t);
        const u32 q = f / kPeriod;
        if (q >= 200 && q < 210) l = r = 0;                    // digital silence
        if (q == 100 && f % kPeriod < 40) l = r = 32767;       // a click
        if (q >= 300 && q < 303) l = (f & 1) ? 32767 : -32768;  // full scale, both signs
        out[static_cast<size_t>(f) * 2] = static_cast<s16>(std::lround(std::clamp(l, -32768.0, 32767.0)));
        out[static_cast<size_t>(f) * 2 + 1] = static_cast<s16>(std::lround(std::clamp(r, -32768.0, 32767.0)));
    }
    // the marker: the first frames carry values no tone makes (0x4D54 'MT' and the seed)
    for (u32 f = 0; f < kMarkerFrames; ++f) {
        out[static_cast<size_t>(f) * 2] = static_cast<s16>(0x4D54 + f * 257 + seed);
        out[static_cast<size_t>(f) * 2 + 1] = static_cast<s16>(-0x2D54 - f * 131 - seed);
    }
    return out;
}

bool load_wav(const fs::path& path, std::vector<s16>& frames, std::string& error) {
    if (!fs::exists(path)) {
        error = "the file does not exist";
        return false;
    }
    const std::vector<u8> bytes = read_file(path);
    if (bytes.size() < 44 || std::memcmp(bytes.data(), "RIFF", 4) != 0 || std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
        error = "not a RIFF WAVE file";
        return false;
    }
    u16 format = 0, channels = 0, bits = 0;
    u32 rate = 0;
    size_t at = 12;
    while (at + 8 <= bytes.size()) {
        u32 size;
        std::memcpy(&size, &bytes[at + 4], 4);
        const char* id = reinterpret_cast<const char*>(&bytes[at]);
        if (std::memcmp(id, "fmt ", 4) == 0 && at + 8 + 16 <= bytes.size()) {
            std::memcpy(&format, &bytes[at + 8], 2);
            std::memcpy(&channels, &bytes[at + 10], 2);
            std::memcpy(&rate, &bytes[at + 12], 4);
            std::memcpy(&bits, &bytes[at + 22], 2);
        } else if (std::memcmp(id, "data", 4) == 0) {
            if (format != 1 || bits != 16 || channels != kChannels || rate != kRate) {
                error = std::format("the file is not 16-bit stereo PCM at 48 kHz (format {}, {} bits, {} channels, {} Hz)", format, bits, channels, rate);
                return false;
            }
            const size_t available = std::min<size_t>(size, bytes.size() - at - 8);
            frames.resize(available / 2);
            std::memcpy(frames.data(), &bytes[at + 8], frames.size() * 2);
            return true;
        }
        at += 8 + size + (size & 1);
    }
    error = "no data chunk";
    return false;
}

// What the disk driver wrote, as 16-bit frames of the format it was opened with.
bool read_device_file(const fs::path& path, bool is_float, std::vector<s16>& out) {
    if (!fs::exists(path)) return false;
    const std::vector<u8> bytes = read_file(path);
    if (is_float) {
        out.resize(bytes.size() / 4);
        for (size_t i = 0; i < out.size(); ++i) {
            float v;
            std::memcpy(&v, &bytes[i * 4], 4);
            out[i] = static_cast<s16>(std::lround(std::clamp(v * 32768.0f, -32768.0f, 32767.0f)));
        }
    } else {
        out.resize(bytes.size() / 2);
        std::memcpy(out.data(), bytes.data(), out.size() * 2);
    }
    return true;
}

// The frame index in `haystack` (frames of two samples) where `needle`'s first `length` frames start, or npos.
size_t find_marker(const std::vector<s16>& haystack, const std::vector<s16>& needle, size_t from_frame, u32 length) {
    const size_t frames = haystack.size() / 2;
    for (size_t f = from_frame; f + length <= frames; ++f)
        if (std::memcmp(&haystack[f * 2], needle.data(), static_cast<size_t>(length) * 4) == 0) return f;
    return std::string::npos;
}

// ---- other channel layouts ----------------------------------------------------------------------------------------------------------------------------
//
// The game gives stereo (bind_audio.cpp). The output opens its stream in the format it is given and SDL converts it to the device. Here the disk driver is the device, with a layout of its own:
//  - stereo to a six-channel device (FL, FR, FC, LFE, BL, BR: SDL's order), as on a 5.1 set: the front pair is the signal bit for bit and the other channels are silent;
//  - six channels to a six-channel device: SDL passes the frames through, so the file is the signal bit for bit;
//  - six channels to a stereo device: the file is stereo, and a DC level on one channel at a time gives SDL's own 5.1 to stereo matrix, which is compared with the ITU-R BS.775
//    downmix (L = FL + 0.7071 FC + 0.7071 BL, R = FR + 0.7071 FC + 0.7071 BR, the LFE left out), with the shape any downmix must have (FL only left, FR only right, ...).
// SDL's headers name the channel order and not the coefficients; the matrix is SDL 3.4.14's, as measured, and the report lists it.

constexpr u32 kSixChannels = 6, kLevelFrames = 4800, kGapFrames = 2400;
constexpr s16 kLevel = 10000;

// The marker (32 frames of values no level makes), then for each of the six channels a block of DC at kLevel on that channel alone and a gap of silence; whole quanta of 240 frames.
std::vector<s16> six_channel_signal() {
    std::vector<s16> out;
    auto frame = [&](const std::array<s16, kSixChannels>& v) { out.insert(out.end(), v.begin(), v.end()); };
    for (u32 f = 0; f < kMarkerFrames; ++f) frame({static_cast<s16>(0x4D54 + f * 257), static_cast<s16>(-0x2D54 - static_cast<s32>(f) * 131), static_cast<s16>(0x1111 + f * 29), static_cast<s16>(-0x2222 - static_cast<s32>(f) * 17),
                                                   static_cast<s16>(0x3333 + f * 7), static_cast<s16>(-0x1999 - static_cast<s32>(f) * 3)});
    while (out.size() / kSixChannels % kPeriod != 0) frame({0, 0, 0, 0, 0, 0});
    for (u32 c = 0; c < kSixChannels; ++c) {
        std::array<s16, kSixChannels> on{};
        on[c] = kLevel;
        for (u32 f = 0; f < kLevelFrames; ++f) frame(on);
        for (u32 f = 0; f < kGapFrames; ++f) frame({0, 0, 0, 0, 0, 0});
    }
    return out;
}

// Runs the signal through an output of `channels` on a disk device of `device_channels`; returns what the file holds (device frames of 16 bits).
bool play_layout(const fs::path& raw, u32 channels, u32 device_channels, const std::vector<s16>& signal, std::vector<s16>& written, std::string& note) {
    std::error_code ec;
    fs::remove(raw, ec);
    SDL_SetHint(SDL_HINT_AUDIO_DISK_OUTPUT_FILE, display(raw).c_str());
    AudioOutput output;
    AudioOutputConfig config;
    config.channels = channels;
    config.device_channels = device_channels;
    std::string error;
    if (!output.open(config, error, "disk")) {
        note = error;
        return false;
    }
    const AudioOutputStats device = output.stats();
    const u32 quanta = static_cast<u32>(signal.size() / (kPeriod * channels));
    for (u32 q = 0; q < quanta; ++q) {
        while (output.pending_frames() > kPeriod) std::this_thread::sleep_for(std::chrono::microseconds(500));
        AudioOutput::sink(&output, &signal[static_cast<size_t>(q) * kPeriod * channels], kPeriod, channels, kRate);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    output.close();
    note = std::format("device {} channels at {} Hz, {}", device.device_channels, device.device_rate, device.device_float ? "32-bit float" : "16-bit");
    if (device.device_channels != device_channels || device.device_rate != kRate || device.device_float) return false;
    const std::vector<u8> bytes = fs::exists(raw) ? read_file(raw) : std::vector<u8>{};
    written.resize(bytes.size() / 2);
    std::memcpy(written.data(), bytes.data(), written.size() * 2);
    return !written.empty();
}

void six_channel_tests(const fs::path& reports, const std::function<void(std::string_view, bool, const std::string&)>& check, JsonWriter& result) {
    // the game's stereo to a six-channel device: the front pair at full level, bit for bit, and nothing on the others
    {
        const std::vector<s16> stereo = synthetic(100, 3);
        const size_t frames = stereo.size() / 2;
        std::vector<s16> written;
        std::string note;
        const bool ok = play_layout(reports / "audio-selftest-2to6.raw", 2, kSixChannels, stereo, written, note);
        const auto front = [&](size_t f) { return written[f * kSixChannels] == stereo[0] && written[f * kSixChannels + 1] == stereo[1]; };
        size_t start = 0;
        while (ok && start + frames <= written.size() / kSixChannels && !front(start)) ++start;
        bool exact = ok && start + frames <= written.size() / kSixChannels;
        for (size_t f = 0; exact && f < frames; ++f) {
            const s16* v = &written[(start + f) * kSixChannels];
            exact = v[0] == stereo[f * 2] && v[1] == stereo[f * 2 + 1] && v[2] == 0 && v[3] == 0 && v[4] == 0 && v[5] == 0;
        }
        check("the game's stereo on a six-channel disk device: the front pair is the signal bit for bit and the other channels are silent", exact, note);
    }
    const std::vector<s16> signal = six_channel_signal();
    const size_t frames = signal.size() / kSixChannels;
    // six channels to a six-channel device: bit for bit, from the marker on
    {
        std::vector<s16> written;
        std::string note;
        const bool ok = play_layout(reports / "audio-selftest-6to6.raw", kSixChannels, 6, signal, written, note);
        bool exact = false;
        size_t start = std::string::npos;
        if (ok)
            for (size_t f = 0; f + frames <= written.size() / kSixChannels && start == std::string::npos; ++f)
                if (std::memcmp(&written[f * kSixChannels], signal.data(), static_cast<size_t>(kMarkerFrames) * kSixChannels * 2) == 0) start = f;
        if (start != std::string::npos && (start + frames) * kSixChannels <= written.size()) exact = std::memcmp(&written[start * kSixChannels], signal.data(), signal.size() * 2) == 0;
        check("six channels to a six-channel disk device: the file is the signal bit for bit", ok && exact, ok ? (exact ? std::format("{} frames from frame {}; {}", frames, start, note) : "the file differs from the signal or has no marker; " + note) : note);
    }
    // six channels to a stereo device: a stereo file, and SDL's matrix
    std::vector<s16> written;
    std::string note;
    const bool ok = play_layout(reports / "audio-selftest-6to2.raw", kSixChannels, 2, signal, written, note);
    check("six channels to a stereo disk device: SDL converts the stream and the file is stereo 16-bit at 48 kHz", ok && written.size() % 2 == 0, note);
    if (!ok) return;
    const size_t device_frames = written.size() / 2;
    // the block of channel c: its first frame with a sample above 100 in either output, after the previous block's end
    double matrix[kSixChannels][2] = {};
    bool found_all = true;
    size_t from = 0;
    while (from < device_frames && std::abs(written[from * 2]) < 50 && std::abs(written[from * 2 + 1]) < 50) ++from;  // the marker's first frame
    from += kPeriod;                                                                                                 // the marker fills a whole quantum: the first level follows it
    for (u32 c = 0; c < kSixChannels; ++c) {
        size_t start = from;
        while (start < device_frames && std::abs(written[start * 2]) < 100 && std::abs(written[start * 2 + 1]) < 100) ++start;  // (the silences are exact zeros; the smallest level, the LFE's, is about 900)
        if (start + kLevelFrames > device_frames) {
            found_all = false;
            break;
        }
        double sum[2] = {0, 0};
        const u32 first = kLevelFrames / 4, last = kLevelFrames * 3 / 4;  // the middle half of the block, clear of its edges
        for (u32 f = first; f < last; ++f)
            for (u32 s = 0; s < 2; ++s) sum[s] += written[(start + f) * 2 + s];
        for (u32 s = 0; s < 2; ++s) matrix[c][s] = sum[s] / (last - first) / kLevel;
        from = start + kLevelFrames + kGapFrames / 2;
    }
    check("the six levels are all in the stereo file", found_all, {});
    if (!found_all) return;
    static const char* names[kSixChannels] = {"FL", "FR", "FC", "LFE", "BL", "BR"};
    result.begin_object().field("name", "downmix matrix measured").field("ok", true).field("note", "rows: the channel carrying the level; left and right output per unit of input; SDL 3.4.14 disk device, 16-bit").key("rows").begin_array();
    for (u32 c = 0; c < kSixChannels; ++c) result.begin_object().field("channel", names[c]).field("to_left", matrix[c][0]).field("to_right", matrix[c][1]).end_object();
    result.end_array().end_object();
    const double near_zero = 0.01;
    check("the downmix has the shape of a downmix: FL only to the left, FR only to the right, FC and the LFE to both alike, each back channel to its own side more than to the other, left and right symmetric",
          matrix[0][0] > 0.2 && std::abs(matrix[0][1]) < near_zero && matrix[1][1] > 0.2 && std::abs(matrix[1][0]) < near_zero && matrix[2][0] > 0.1 && std::abs(matrix[2][0] - matrix[2][1]) < near_zero &&
              std::abs(matrix[3][0] - matrix[3][1]) < near_zero && matrix[4][0] > matrix[4][1] && matrix[4][1] > 0 && matrix[5][1] > matrix[5][0] && matrix[5][0] > 0 && std::abs(matrix[0][0] - matrix[1][1]) < near_zero &&
              std::abs(matrix[4][0] - matrix[5][1]) < near_zero && std::abs(matrix[4][1] - matrix[5][0]) < near_zero,
          std::format("FL {:.4f}/{:.4f}, FR {:.4f}/{:.4f}, FC {:.4f}/{:.4f}, LFE {:.4f}/{:.4f}, BL {:.4f}/{:.4f}, BR {:.4f}/{:.4f}", matrix[0][0], matrix[0][1], matrix[1][0], matrix[1][1], matrix[2][0], matrix[2][1], matrix[3][0],
                      matrix[3][1], matrix[4][0], matrix[4][1], matrix[5][0], matrix[5][1]));
    // SDL 3.4.14's matrix as it was measured (the headers document the channel order only): each output is FL 0.2945, FC 0.2082, LFE 0.0909, the back channel of its side 0.2518 and the other side's 0.1545.
    // Pinned, so that a change in SDL's conversion is noticed; a full-scale 5.1 mix sums to 1.1 on one side only when every channel is at full scale at once, which SDL clips as it must.
    static const double expected[kSixChannels][2] = {{0.2945, 0}, {0, 0.2945}, {0.2082, 0.2082}, {0.0909, 0.0909}, {0.2518, 0.1545}, {0.1545, 0.2518}};
    bool pinned = true;
    for (u32 c = 0; c < kSixChannels; ++c)
        for (u32 s = 0; s < 2; ++s) pinned &= std::abs(matrix[c][s] - expected[c][s]) < 0.002;
    check("the downmix is SDL 3.4.14's matrix (pinned: FL 0.2945, FC 0.2082, LFE 0.0909, back 0.2518 on its side and 0.1545 on the other, to 0.002)", pinned, "see downmix matrix measured");
    // against the ITU-R BS.775 downmix (L = FL + 0.7071 FC + 0.7071 BL, R likewise, the LFE left out), up to SDL's overall scale: the centre agrees (0.7071 of FL); SDL's back channels are 0.855 of
    // FL with a 0.525 cross-feed and its LFE 0.309: not ITU's. The report says so; it is SDL's conversion that the player hears.
    const double fl = matrix[0][0];
    const double ratio_fc = matrix[2][0] / fl, ratio_bl = matrix[4][0] / fl, ratio_cross = matrix[4][1] / fl, ratio_lfe = matrix[3][0] / fl;
    result.begin_object().field("name", "downmix against ITU-R BS.775").field("ok", true).field("fl_gain", fl).field("fc_over_fl", ratio_fc).field("bl_over_fl", ratio_bl).field("bl_into_the_other_side_over_fl", ratio_cross);
    result.field("lfe_over_fl", ratio_lfe).field("itu_fc_and_back_over_fl", 0.70710678).field("itu_cross_feed", 0.0).field("itu_lfe", 0.0).end_object();
    check("against ITU-R BS.775: the centre sits 3 dB under the front channels (0.7071 of FL, to within 2 %), as SDL's does", std::abs(ratio_fc - 0.70710678) < 0.02, std::format("FC/FL {:.4f}", ratio_fc));
}

}  // namespace

int audio_selftest(const fs::path& reports, const fs::path& wav, JsonWriter& result) {
    std::error_code ec;
    host_fine_timer();  // 1 ms timer resolution, as the game's run has: the producer's 5 ms sleeps are on time to about a millisecond
    fs::create_directories(reports, ec);
    const fs::path raw = reports / "audio-selftest.raw";
    fs::remove(raw, ec);
    int failures = 0;
    result.key("tests").begin_array();
    auto check = [&](std::string_view name, bool ok, const std::string& detail = {}) {
        result.begin_object().field("name", name).field("ok", ok);
        if (!detail.empty()) result.field("detail", detail);
        result.end_object();
        if (!ok) ++failures;
    };

    // the signals: phase one is the whole of the game's capture (up to 10 s) or 3 s of tones; phase two is a short synthetic one after the pause
    std::vector<s16> first;
    std::string source = "synthetic: tones, a click, digital silence and full scale";
    if (!wav.empty()) {
        std::string error;
        if (!load_wav(wav, first, error)) {
            check("the game's capture loads", false, display(wav) + ": " + error);
            result.end_array();
            return 1;
        }
        const size_t limit = static_cast<size_t>(kRate) * 10 * kChannels;
        if (first.size() > limit) first.resize(limit);
        first.resize(first.size() / (kPeriod * kChannels) * (kPeriod * kChannels));
        if (first.size() < kMarkerFrames * 2 * 4) {
            check("the game's capture is long enough", false);
            result.end_array();
            return 1;
        }
        source = "the game's own output: " + display(wav);
    } else {
        first = synthetic(600, 0);
    }
    // a capture has no marker of its own: make one by writing it over the first frames of the copy that is pushed and compared
    {
        const std::vector<s16> marker = synthetic(1, 0);
        std::memcpy(first.data(), marker.data(), static_cast<size_t>(kMarkerFrames) * 4);
    }
    const std::vector<s16> second = synthetic(150, 7);
    result.begin_object().field("name", "signals").field("ok", true).field("source", source).field("first_frames", static_cast<u64>(first.size() / 2)).field("second_frames", static_cast<u64>(second.size() / 2)).end_object();

    // SDL's disk driver, in real time, writing the raw device stream to data/local/reports
    SDL_SetHint(SDL_HINT_AUDIO_DISK_OUTPUT_FILE, display(raw).c_str());
    AudioOutput output;
    AudioOutputConfig config;
    std::string error;
    const bool opened = output.open(config, error, "disk");
    check("the disk audio driver opens the output (and no other driver is ever used)", opened && output.driver() == "disk", opened ? output.driver() : error);
    if (!opened) {
        result.end_array();
        return 1;
    }
    const AudioOutputStats device_stats = output.stats();
    // Phases one and two (bit for bit): the producer follows the device's clock, as a game paced by its audio does: a quantum goes in when the ring holds a period or less.
    // The disk driver plays in real time, but its pace is the time it sleeps plus the time it takes to write, a few percent slower than 48000 Hz, so a producer on its own clock would
    // fill the ring and the consumer would (rightly) discard the excess; that behaviour is phase three's to show.
    auto push_following = [&](const std::vector<s16>& signal) {
        const u32 quanta = static_cast<u32>(signal.size() / (kPeriod * kChannels));
        for (u32 q = 0; q < quanta; ++q) {
            while (output.pending_frames() > kPeriod) std::this_thread::sleep_for(std::chrono::microseconds(500));
            AudioOutput::sink(&output, &signal[static_cast<size_t>(q) * kPeriod * kChannels], kPeriod, kChannels, kRate);
        }
    };
    const AudioOutputStats before_first = output.stats();
    push_following(first);
    const AudioOutputStats after_first = output.stats();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));  // the producer stalls: the ring runs dry
    const AudioOutputStats after_pause = output.stats();
    push_following(second);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));  // what is queued plays out
    const AudioOutputStats after_second = output.stats();
    // Phase three (clock drift): the producer on the steady clock against absolute deadlines, as the renderer thread is, with the platform's fine timer (host_fine_timer, as the game's run
    // has), against a driver that plays a few percent slow. It runs for two seconds of a signal that is not compared; what it shows is that the ring stays inside its bound, the
    // excess is discarded and counted, and every frame is accounted for.
    const std::vector<s16> third = synthetic(400, 11);
    output.reset_latency_max();
    const AudioOutputStats before_third = output.stats();
    {
        auto next = std::chrono::steady_clock::now();
        for (u32 q = 0; q < 400; ++q) {
            AudioOutput::sink(&output, &third[static_cast<size_t>(q) * kPeriod * kChannels], kPeriod, kChannels, kRate);
            next += std::chrono::microseconds(5000);
            std::this_thread::sleep_until(next);
        }
    }
    const AudioOutputStats final_stats = output.stats();
    output.close();
    const AudioOutputStats closed = output.stats();  // no producer and no consumer any more: the counts below are from one instant

    // what the driver wrote
    std::vector<s16> written;
    const bool read = read_device_file(raw, device_stats.device_float, written);
    const bool native = device_stats.device_rate == kRate && device_stats.device_channels == kChannels;
    check("the driver wrote the device stream and it is the format of the game's (16-bit or float, stereo, 48 kHz)", read && native,
          std::format("{} samples written; device {} Hz, {} channels, {}", written.size(), device_stats.device_rate, device_stats.device_channels, device_stats.device_float ? "32-bit float" : "16-bit"));
    if (read && native) {
        const std::vector<s16> marker1(first.begin(), first.begin() + kMarkerFrames * 2), marker2(second.begin(), second.begin() + kMarkerFrames * 2);
        const size_t start1 = find_marker(written, marker1, 0, kMarkerFrames);
        const size_t frames1 = first.size() / 2, frames2 = second.size() / 2;
        bool exact1 = start1 != std::string::npos && (start1 + frames1) * 2 <= written.size();
        size_t first_difference = std::string::npos;
        if (exact1) {
            for (size_t i = 0; i < first.size(); ++i)
                if (written[start1 * 2 + i] != first[i]) {
                    exact1 = false;
                    first_difference = i / 2;
                    break;
                }
        }
        check("the first phase is in the file bit for bit, from its marker to its last frame", exact1,
              start1 == std::string::npos ? "the marker was not found" : exact1 ? std::format("{} frames from frame {}", frames1, start1) : std::format("the first difference is at frame {} of the phase", first_difference));
        const size_t start2 = start1 == std::string::npos ? std::string::npos : find_marker(written, marker2, start1 + frames1, kMarkerFrames);
        bool silent_gap = start2 != std::string::npos && start2 > start1 + frames1;
        const size_t gap = silent_gap ? start2 - (start1 + frames1) : 0;
        for (size_t i = (start1 + frames1) * 2; silent_gap && i < start2 * 2; ++i) silent_gap &= written[i] == 0;
        check("the stalled producer is silence in the file (at least 150 ms of it) and an underrun in the count", silent_gap && gap >= 48 * 150 && after_second.ring.underrun_events > after_first.ring.underrun_events,
              std::format("{} frames of silence between the phases; underrun events {} (before the pause {}), underrun frames {}", gap, after_second.ring.underrun_events, after_first.ring.underrun_events, after_second.ring.underrun_frames));
        bool exact2 = start2 != std::string::npos && (start2 + frames2) * 2 <= written.size();
        for (size_t i = 0; exact2 && i < second.size(); ++i) exact2 = written[start2 * 2 + i] == second[i];
        check("the second phase, after the pause, is bit-exact too", exact2);
        (void)after_pause;
    }
    // no loss while the producer follows the device (what plays before the prebuffer is full is silence, not an underrun)
    check("phases one and two had no underrun before the pause, no overrun and no discarded frames",
          after_first.ring.underrun_events == 0 && after_second.ring.overrun_frames == 0 && after_second.ring.trimmed_frames == 0,
          std::format("underrun events {} before the pause, overrun frames {}, trimmed frames {}, start-up silence {} frames", after_first.ring.underrun_events, after_second.ring.overrun_frames, after_second.ring.trimmed_frames, after_first.startup_silence_frames));
    // the latency of phase one: the device's buffer plus what waited in the ring when the device asked (frames beyond the ring's bound count as the bound: they are discarded, not played late)
    const double period = kPeriod;
    const u64 callbacks1 = after_first.callbacks - before_first.callbacks;
    const double ring_mean1 = callbacks1 ? static_cast<double>(after_first.pending_sum_frames - before_first.pending_sum_frames) / static_cast<double>(callbacks1) : 0.0;
    const double mean1 = ring_mean1 + after_first.device_buffer_frames, max1 = static_cast<double>(after_first.ring_max_frames) + after_first.device_buffer_frames;
    result.begin_object().field("name", "latency").field("ok", true).field("device_buffer_frames", device_stats.device_buffer_frames).field("prebuffer_frames", config.prebuffer_frames).field("ring_bound_periods", config.target_periods);
    result.field("ring_mean_periods", ring_mean1 / period).field("ring_max_periods", static_cast<double>(after_first.ring_max_frames) / period);
    result.field("total_mean_periods", mean1 / period).field("total_max_periods", max1 / period).field("total_mean_ms", mean1 * 1000.0 / kRate).field("callbacks", callbacks1).end_object();
    // (a producer that follows the device keeps two periods in the ring at each request, and the device's buffer is one: three, to within the rounding of the driver's cadence)
    check("phase one: the latency (the device's buffer plus what waited in the ring) is at most three periods of 5 ms on average (to a tenth) and four at worst", mean1 <= 3.1 * period && max1 <= 4.0 * period,
          std::format("mean {:.2f} periods ({:.1f} ms), largest {:.2f} periods", mean1 / period, mean1 * 1000.0 / kRate, max1 / period));
    // phase three: the drift. The consumer is slower, so the ring is held to its bound by discarding the oldest frames; every frame pushed is played, discarded or still waiting.
    const u64 callbacks3 = final_stats.callbacks - before_third.callbacks;
    const double ring_mean3 = callbacks3 ? static_cast<double>(final_stats.pending_sum_frames - before_third.pending_sum_frames) / static_cast<double>(callbacks3) : 0.0;
    const double max3 = static_cast<double>(final_stats.ring_max_frames) + final_stats.device_buffer_frames;
    result.begin_object().field("name", "drift").field("ok", true).field("ring_mean_periods", ring_mean3 / period).field("total_max_periods", max3 / period).field("callbacks", callbacks3);
    result.field("underrun_events", final_stats.ring.underrun_events - before_third.ring.underrun_events).field("underrun_frames", final_stats.ring.underrun_frames - before_third.ring.underrun_frames);
    result.field("trimmed_frames", final_stats.ring.trimmed_frames - before_third.ring.trimmed_frames).field("overrun_frames", final_stats.ring.overrun_frames - before_third.ring.overrun_frames).end_object();
    check("phase three: against a slow device the ring stays inside its bound (three periods and the device's buffer), the excess is discarded and counted, and the ring never overran",
          max3 <= (config.target_periods + 1.0) * period && final_stats.ring.overrun_frames == after_second.ring.overrun_frames,
          std::format("largest {:.2f} periods; {} frames discarded in phase three", max3 / period, final_stats.ring.trimmed_frames - before_third.ring.trimmed_frames));
    check("every frame pushed was played, discarded or is still waiting (the counts add up)",
          closed.ring.frames_pushed == closed.ring.frames_popped + closed.ring.trimmed_frames + output.pending_frames(),
          std::format("pushed {}, played {}, discarded {}, waiting {}", closed.ring.frames_pushed, closed.ring.frames_popped, closed.ring.trimmed_frames, output.pending_frames()));
    six_channel_tests(reports, check, result);
    result.end_array();
    result.key("output").begin_object().field("callbacks", final_stats.callbacks).field("frames_requested", final_stats.frames_requested).field("frames_pushed", final_stats.ring.frames_pushed);
    result.field("underrun_events", final_stats.ring.underrun_events).field("underrun_frames", final_stats.ring.underrun_frames).field("trimmed_frames", final_stats.ring.trimmed_frames);
    result.field("raw_file", display(raw)).end_object();
    return failures == 0 ? 0 : 1;
}

}  // namespace ttyd
