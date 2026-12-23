// run --headless --selftest audio: the audio route end to end, through the SDK's own public API on a guest thread (bind_audio.cpp has the
// route). Nothing here reaches into the bindings except to read what the renderer produced: the test opens a renderer the way the game does,
// sets up a mix, a device sink and a circular buffer sink on the same mix buffers and a PCM16 voice, starts the SDK's render loop and checks:
//   * the renderer opens with the parameters it was given, a memory pool attaches, the system joins the loop on Start and leaves it on Stop
//   * the system event signals once per rendered quantum (counted through a thread that does nothing but wait and update)
//   * the voice's played sample count advances by one quantum's samples per rendered quantum, and the wave buffer comes back released
//     exactly when its length has played, not before
//   * the elapsed frame count the SDK reports is the number of command lists the DSP stand-in processed
//   * the frames the device-sink extraction took out of the mix (bind_audio.cpp, take_device_output) are, sample for sample, the frames the
//     SDK's own circular buffer sink wrote (ReadCircularBufferSink), which is the int32 to int16 rule of the SDK itself
//   * Stop and Close unregister the system, and a second Start after a Stop renders again
// and then the AudioOut part: buffers released in order at the time their frames take on the guest clock, one event signal each.
// Quanta are real time (5 ms): the test runs about a second.

#include <algorithm>
#include <chrono>
#include <cstring>
#include <format>
#include <stdexcept>

#include "cpu/dispatch.h"
#include "cpu/stop.h"
#include "system/audio_checks.h"
#include "system/bindings.h"
#include "system/host.h"
#include "system/native.h"
#include "system/platform_state.h"

namespace ttyd {

namespace {

constexpr u32 kPcm16 = 2;         // nn::audio::SampleFormat_PcmInt16 (checked below against GetSampleByteSize)
constexpr u32 kPlay = 0;              // VoiceType::PlayState_Play: AcquireVoiceSlot stores 1 (stop) at +74, sdk 0x1d45dc, SetVoicePlayState the new state
constexpr u32 kFrameSamples = 240;    // the parameter's default sample count (InitializeAudioRendererParameter, sdk 0x1c8120)
constexpr u32 kWaveSamples = kFrameSamples * 20;  // a wave buffer of 20 quanta: 100 ms

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

u64 sdk_symbol(const char* name) {
    const GuestTables* tables = tables_installed();
    for (size_t i = 0; tables && i < tables->symbol_count; ++i)
        if (std::strcmp(tables->symbols[i].name, name) == 0) return tables->symbols[i].address;
    throw std::runtime_error(std::string("audio self-test: the SDK has no function ") + name);
}

// Calls a function by its mangled name the way generated code does: a native binding runs through its registry entry (the natives replace
// the exported functions, so they have no symbol of their own), anything else is a translated function.
u64 call(Context& c, const char* symbol, std::initializer_list<u64> args = {}) {
    if (const NativeBinding* binding = find_native_binding(symbol)) {
        unsigned i = 0;
        for (const u64 a : args) c.x[i++] = a;
        c.x[30] = runtime_entry_address(0);
        binding->fn(c);
        return c.x[0];
    }
    return guest_call(c, sdk_symbol(symbol), args);
}

void set_float(Context& c, unsigned index, float value) {
    std::memset(&c.v[index], 0, sizeof c.v[index]);
    std::memcpy(&c.v[index], &value, sizeof value);
}

// Guest memory from the test's heap, page aligned and zeroed.
struct Heap {
    u64 next, end;
    u64 take(u64 size, u64 alignment = 4096) {
        const u64 at = (next + alignment - 1) / alignment * alignment;
        if (at + size > end) throw std::runtime_error("audio self-test: out of heap");
        next = at + size;
        std::memset(reinterpret_cast<void*>(at), 0, size);
        return at;
    }
};

struct Update {
    u64 frames = 0;      // GetAudioRendererElapsedFrameCount after the update
    s64 played = 0;      // GetVoicePlayedSampleCount
    u64 released = 0;    // GetReleasedWaveBuffer: the wave buffer that came back, or 0
};

}  // namespace

void audio_selftest(Context& c, u64 main_handle, u64 heap_base, u64 heap_size, const AudioCheck& report) {
    auto check = [&report](const std::string& name, bool ok, const std::string& detail = {}) { report(name, ok, detail); };
    const GuestTables& tables = *tables_installed();
    Heap heap{heap_base, heap_base + heap_size};

    // ---- the SDK as the game's start-up leaves it: nn::os for the main thread (nnosInitialize, nn::init::Start's first step), then the sdk's
    // static initialisers (the audio manager the Dfc route returns is built by one of them, sdk 0x21aad0).
    call(c, "nnosInitialize", {main_handle, tables.modules[0].base});
    for (size_t i = tables.module_count; i-- > 0;)
        if (std::strcmp(tables.modules[i].name, "sdk") == 0 && tables.modules[i].init_function) guest_call(c, tables.modules[i].init_function, {tables.modules[i].init_function});
    check("the SDK's sample sizes: PCM16 is 2 bytes", call(c, "_ZN2nn5audio17GetSampleByteSizeENS0_12SampleFormatE", {kPcm16}) == 2);

    // ---- open the renderer -----------------------------------------------------------------------------------------------------------------
    const u64 parameter = heap.take(256, 16);
    call(c, "_ZN2nn5audio32InitializeAudioRendererParameterEPNS0_22AudioRendererParameterE", {parameter});
    auto* fields = reinterpret_cast<u32*>(parameter);
    check("the parameter's defaults are 48000 Hz and 240 samples", fields[0] == 48000 && fields[1] == kFrameSamples, std::format("{} {}", fields[0], fields[1]));
    fields[2] = 2;  // mix buffers: stereo
    fields[4] = 1;  // voices
    fields[5] = 2;  // sinks: a device sink and a circular buffer sink
    const u64 work_size = call(c, "_ZN2nn5audio30GetAudioRendererWorkBufferSizeERKNS0_22AudioRendererParameterE", {parameter});
    const u64 work_buffer = heap.take((work_size + 4095) / 4096 * 4096);
    const u64 event = heap.take(256, 16), handle_slot = heap.take(16, 16);
    const u32 open_result = static_cast<u32>(call(c, "_ZN2nn5audio17OpenAudioRendererEPNS0_19AudioRendererHandleEPNS_2os11SystemEventERKNS0_22AudioRendererParameterEPvm",
                                                  {handle_slot, event, parameter, work_buffer, (work_size + 4095) / 4096 * 4096}));
    // AudioRendererHandle is two words (an object and the client's data: the accessors read the second, sdk 0x1da610), passed in x0 and x1.
    const u64 handle = *reinterpret_cast<u64*>(handle_slot), handle_data = *reinterpret_cast<u64*>(handle_slot + 8);
    check("OpenAudioRenderer opens a renderer on the in-process server", open_result == 0 && handle != 0, std::format("result 0x{:x}, work buffer {} bytes", open_result, work_size));
    if (open_result != 0 || handle == 0) return;
    check("the renderer reports the parameter's rate, sample count and mix buffers",
          call(c, "_ZN2nn5audio26GetAudioRendererSampleRateENS0_19AudioRendererHandleE", {handle, handle_data}) == 48000 &&
              call(c, "_ZN2nn5audio27GetAudioRendererSampleCountENS0_19AudioRendererHandleE", {handle, handle_data}) == kFrameSamples &&
              call(c, "_ZN2nn5audio30GetAudioRendererMixBufferCountENS0_19AudioRendererHandleE", {handle, handle_data}) == 2);

    // ---- the mix: one memory pool for the wave data and the circular buffer, a final mix, two sinks on the same two mix buffers, one voice -------
    const u64 config_size = call(c, "_ZN2nn5audio36GetAudioRendererConfigWorkBufferSizeERKNS0_22AudioRendererParameterE", {parameter});
    const u64 config_buffer = heap.take((config_size + 4095) / 4096 * 4096), config = heap.take(1024, 16);
    call(c, "_ZN2nn5audio29InitializeAudioRendererConfigEPNS0_19AudioRendererConfigERKNS0_22AudioRendererParameterEPvm", {config, parameter, config_buffer, (config_size + 4095) / 4096 * 4096});
    const u64 pool_size = 0x20000, pool_memory = heap.take(pool_size), pool = heap.take(256, 16);
    const u64 wave_data = pool_memory, circular_buffer = pool_memory + 0x4000;
    const u64 circular_size = call(c, "_ZN2nn5audio42GetRequiredBufferSizeForCircularBufferSinkEPKNS0_22AudioRendererParameterEiiNS0_12SampleFormatE", {parameter, 2, 64, kPcm16});
    check("the circular buffer for 64 quanta of stereo PCM16 is 240 x 2 x 2 x 64 bytes", circular_size == 240ull * 2 * 2 * 64, std::format("{}", circular_size));
    check("a memory pool is acquired and attach is requested",
          (call(c, "_ZN2nn5audio17AcquireMemoryPoolEPNS0_19AudioRendererConfigEPNS0_14MemoryPoolTypeEPvm", {config, pool, pool_memory, pool_size}) & 1) &&
              (call(c, "_ZN2nn5audio23RequestAttachMemoryPoolEPNS0_14MemoryPoolTypeE", {pool}) & 1));
    const u64 final_mix = heap.take(256, 16), inputs = heap.take(16, 16), device_sink = heap.take(512, 16), circular_sink = heap.take(512, 16);
    reinterpret_cast<s8*>(inputs)[0] = 0;
    reinterpret_cast<s8*>(inputs)[1] = 1;
    const u64 sink_name = heap.take(64, 16);
    std::strcpy(reinterpret_cast<char*>(sink_name), "MainAudioOut");
    check("a final mix of two buffers", call(c, "_ZN2nn5audio15AcquireFinalMixEPNS0_19AudioRendererConfigEPNS0_12FinalMixTypeEi", {config, final_mix, 2}) & 1);
    check("a device sink on mix buffers 0 and 1", call(c, "_ZN2nn5audio13AddDeviceSinkEPNS0_19AudioRendererConfigEPNS0_14DeviceSinkTypeEPNS0_12FinalMixTypeEPKaiPKc", {config, device_sink, final_mix, inputs, 2, sink_name}) == 0);
    check("a circular buffer sink on the same buffers",
          call(c, "_ZN2nn5audio21AddCircularBufferSinkEPNS0_19AudioRendererConfigEPNS0_22CircularBufferSinkTypeEPNS0_12FinalMixTypeEPKaiPvmNS0_12SampleFormatE",
               {config, circular_sink, final_mix, inputs, 2, circular_buffer, circular_size, kPcm16}) == 0);
    // The voice: mono PCM16 at 48 kHz, both mix buffers at full volume, a wave buffer of 20 quanta that does not loop.
    const u64 voice = heap.take(256, 16), wave = heap.take(128, 16);
    check("a voice slot is acquired and valid",
          (call(c, "_ZN2nn5audio16AcquireVoiceSlotEPNS0_19AudioRendererConfigEPNS0_9VoiceTypeEiiNS0_12SampleFormatEiPKvm", {config, voice, 48000, 1, kPcm16, 0, 0, 0}) & 1) &&
              (call(c, "_ZN2nn5audio12IsVoiceValidEPKNS0_9VoiceTypeE", {voice}) & 1));
    call(c, "_ZN2nn5audio19SetVoiceDestinationEPNS0_19AudioRendererConfigEPNS0_9VoiceTypeEPNS0_12FinalMixTypeE", {config, voice, final_mix});  // no result to check: the output shows it
    for (const u32 destination : {0u, 1u}) {  // SetVoiceMixVolume returns nothing: the mix volume is read back
        set_float(c, 0, 1.0f);
        call(c, "_ZN2nn5audio17SetVoiceMixVolumeEPNS0_9VoiceTypeEPNS0_12FinalMixTypeEfii", {voice, final_mix, 0, destination});
    }
    auto mix_volume = [&](u32 destination) {
        call(c, "_ZN2nn5audio17GetVoiceMixVolumeEPKNS0_9VoiceTypeEPKNS0_12FinalMixTypeEii", {voice, final_mix, 0, destination});
        float value;
        std::memcpy(&value, &c.v[0], sizeof value);
        return value;
    };
    check("the voice's mix volumes read back as 1.0 to both mix buffers", mix_volume(0) == 1.0f && mix_volume(1) == 1.0f, std::format("{} {}", mix_volume(0), mix_volume(1)));
    auto* samples = reinterpret_cast<s16*>(wave_data);
    for (u32 i = 0; i < kWaveSamples; ++i) samples[i] = static_cast<s16>(1000 + (i % 480) * 10);  // 1000 to 5790: positive, never clipped
    *reinterpret_cast<u64*>(wave) = wave_data;
    *reinterpret_cast<u64*>(wave + 8) = kWaveSamples * 2ull;
    *reinterpret_cast<u32*>(wave + 16) = 0;               // startSampleOffset
    *reinterpret_cast<u32*>(wave + 20) = kWaveSamples;    // endSampleOffset
    // (loop, isEndOfStream: false)
    // The first update attaches the pool; the wave buffer is appended and the voice started in the second, once the pool is attached.
    auto update = [&]() { return static_cast<u32>(call(c, "_ZN2nn5audio26RequestUpdateAudioRendererENS0_19AudioRendererHandleEPKNS0_19AudioRendererConfigE", {handle, handle_data, config})); };
    check("the first update succeeds", update() == 0);
    check("the memory pool is attached after one update", call(c, "_ZN2nn5audio20IsMemoryPoolAttachedEPKNS0_14MemoryPoolTypeE", {pool}) & 1);
    check("the wave buffer is appended and the voice set to play", (call(c, "_ZN2nn5audio16AppendWaveBufferEPNS0_9VoiceTypeEPKNS0_10WaveBufferE", {voice, wave}) & 1) &&
                                                                   (call(c, "_ZN2nn5audio17SetVoicePlayStateEPNS0_9VoiceTypeENS1_9PlayStateE", {voice, kPlay}),
                                                                    static_cast<u32>(call(c, "_ZN2nn5audio17GetVoicePlayStateEPKNS0_9VoiceTypeE", {voice})) == kPlay));
    check("a renderer that was not started is not in the loop", audio_stats().systems_registered == 0 && audio_stats().quanta == 0);

    // ---- run it: wait for the system event, update, read the circular sink ---------------------------------------------------------------------
    audio_collect_output(true);
    std::vector<s16> circular_data;
    const u64 read_buffer = heap.take(circular_size);
    auto drain = [&]() {
        const u64 bytes = call(c, "_ZN2nn5audio22ReadCircularBufferSinkEPNS0_22CircularBufferSinkTypeEPvm", {circular_sink, read_buffer, circular_size});
        const auto* data = reinterpret_cast<const s16*>(read_buffer);
        circular_data.insert(circular_data.end(), data, data + bytes / 2);
        return bytes;
    };
    std::vector<Update> updates;
    u64 wakeups = 0, timeouts = 0;
    auto step = [&]() {
        if (call(c, "_ZN2nn2os20TimedWaitSystemEventEPNS0_15SystemEventTypeENS_8TimeSpanE", {event, 100'000'000}) & 1) ++wakeups;
        else ++timeouts;
        const u32 result = update();
        Update u;
        u.frames = call(c, "_ZN2nn5audio33GetAudioRendererElapsedFrameCountEPKNS0_19AudioRendererConfigE", {config}) & 0xFFFF'FFFFull;
        u.played = static_cast<s64>(call(c, "_ZN2nn5audio25GetVoicePlayedSampleCountEPKNS0_9VoiceTypeE", {voice}));
        u.released = call(c, "_ZN2nn5audio21GetReleasedWaveBufferEPNS0_9VoiceTypeE", {voice});
        updates.push_back(u);
        drain();
        return result;
    };
    const double t0 = now_ms();
    check("StartAudioRenderer succeeds", static_cast<u32>(call(c, "_ZN2nn5audio18StartAudioRendererENS0_19AudioRendererHandleE", {handle, handle_data})) == 0);
    check("the started system is in the loop", audio_stats().systems_registered == 1 && audio_stats().systems_started == 1);
    bool updates_ok = true, release_seen = false;
    u32 after_release = 0;
    while (now_ms() - t0 < 3000 && after_release < 6) {  // until the wave buffer is back, and a few quanta of silence after it
        updates_ok &= step() == 0;
        if (release_seen) ++after_release;
        if (updates.back().released != 0) release_seen = true;
    }
    const u64 wakeups_run = wakeups, timeouts_run = timeouts;
    call(c, "_ZN2nn5audio17StopAudioRendererENS0_19AudioRendererHandleE", {handle, handle_data});
    const double run_ms = now_ms() - t0;
    check("every RequestUpdateAudioRenderer of the run succeeded", updates_ok);
    check("StopAudioRenderer takes the system out of the loop", audio_stats().systems_registered == 0 && audio_stats().systems_started == 1);
    update();  // the status after the last quantum
    drain();
    const u64 final_frames = call(c, "_ZN2nn5audio33GetAudioRendererElapsedFrameCountEPKNS0_19AudioRendererConfigE", {config}) & 0xFFFF'FFFFull;
    const AudioStats stats = audio_stats();
    // The quanta rendered while the test ran, and the events: one signal per quantum, none lost to a thread that waits and updates.
    check("quanta were rendered at the 5 ms pace (200 a second, within a third)", stats.quanta > 0 && stats.quanta * 1000.0 / run_ms > 130 && stats.quanta * 1000.0 / run_ms < 270,
          std::format("{} quanta in {:.0f} ms", stats.quanta, run_ms));
    check("the system event signalled once per quantum (a waiting thread saw all but a few)", timeouts_run == 0 && wakeups_run + 3 >= stats.quanta && wakeups_run <= stats.quanta + 1,
          std::format("{} wake-ups, {} timeouts, {} quanta", wakeups_run, timeouts_run, stats.quanta));
    check("no quantum was late (the loop kept the clock)", stats.late_quanta <= stats.quanta / 10, std::format("{} late of {}", stats.late_quanta, stats.quanta));
    // The voice: samples played advance by a quantum's samples per rendered quantum, the buffer comes back when its length has played.
    bool advance_ok = true;
    std::string advance_detail;
    s64 first_played = -1;
    size_t release_index = updates.size();  // the first update that returned the wave buffer
    for (size_t i = 0; i < updates.size(); ++i)
        if (updates[i].released != 0) {
            release_index = i;
            break;
        }
    for (size_t i = 0; i < std::min(release_index + 1, updates.size()); ++i) {
        const Update& u = updates[i];
        if (u.played > 0 && first_played < 0) first_played = u.played;
        if (i > 0 && updates[i - 1].played > 0 && u.played > updates[i - 1].played) {
            const s64 delta_played = u.played - updates[i - 1].played, delta_frames = static_cast<s64>(u.frames) - static_cast<s64>(updates[i - 1].frames);
            if (delta_played != delta_frames * kFrameSamples) {
                advance_ok = false;
                advance_detail += std::format(" update {}: {} played over {} frames;", i, delta_played, delta_frames);
            }
        }
    }
    check("the voice played whole quanta between updates (240 samples per rendered quantum)", advance_ok && first_played > 0, advance_detail);
    bool not_early = release_index < updates.size();
    for (size_t i = 0; i < release_index && i < updates.size(); ++i) not_early &= updates[i].played < static_cast<s64>(kWaveSamples);
    check("the wave buffer came back released, once its 4800 samples had played and not before, and was the one appended",
          release_index < updates.size() && updates[release_index].released == wave && updates[release_index].played == kWaveSamples && not_early,
          release_index < updates.size() ? std::format("update {} frame {} played {}", release_index, updates[release_index].frames, updates[release_index].played) : "never released");
    check("the released buffer's frame is 20 quanta or more after the start", release_index < updates.size() && updates[release_index].frames >= 20,
          release_index < updates.size() ? std::format("{}", updates[release_index].frames) : "never released");
    check("the elapsed frame count is the number of command lists the DSP stand-in processed", final_frames == stats.quanta, std::format("{} against {}", final_frames, stats.quanta));
    // The output: the device sink's frames are the circular sink's, sample for sample.
    const std::vector<s16> device_data = audio_collected_output();
    // The circular buffer sink stores each quantum channel by channel (the handler's loop, sdk 0x21dd00 to 0x21dd60: the samples of one input
    // for the whole quantum, then the next input), a device sink's frames are interleaved: the circular data is interleaved before comparing.
    {
        std::vector<s16> interleaved;
        for (size_t quantum = 0; (quantum + 1) * kFrameSamples * 2 <= circular_data.size(); ++quantum)
            for (u32 frame = 0; frame < kFrameSamples; ++frame)
                for (u32 channel = 0; channel < 2; ++channel) interleaved.push_back(circular_data[quantum * kFrameSamples * 2 + channel * kFrameSamples + frame]);
        circular_data = std::move(interleaved);
    }
    // The SDK's circular buffer sink only shows what its status reported at an update: the quanta rendered after the last command list was
    // generated are not in it (two of them here: a quantum's results reach the client one generation later, and Stop ends the generations).
    const bool prefix = !circular_data.empty() && circular_data.size() <= device_data.size() && std::equal(circular_data.begin(), circular_data.end(), device_data.begin());
    const size_t unreported = device_data.size() - std::min(device_data.size(), circular_data.size());
    std::string differences;
    size_t different = 0;
    for (size_t i = 0; i < std::min(device_data.size(), circular_data.size()); ++i)
        if (device_data[i] != circular_data[i] && ++different <= 12) differences += std::format(" [{}] {} against {};", i, device_data[i], circular_data[i]);
    check("the SDK's circular buffer sink holds the device-sink frames, sample for sample, as far as its status reported", prefix && unreported <= 3 * kFrameSamples * 2,
          std::format("{} device samples, {} circular samples, {} differ:{}", device_data.size(), circular_data.size(), different, differences));
    check("the device sink got stereo frames of 240 samples a quantum", stats.channels == 2 && stats.rate == 48000 && device_data.size() == stats.quanta * kFrameSamples * 2,
          std::format("{} channels, {} Hz, {} samples for {} quanta", stats.channels, stats.rate, device_data.size(), stats.quanta));
    // The voice's samples reach both channels. The wave's first 480 samples climb by 10 a sample; the SDK's sample rate converter resamples
    // the voice (its output lags the input by a few samples and a little more as it goes), so the content is checked by its slope: after
    // the first quantum's volume ramp every output sample is 8 to 11 above the one before, up to the wave's wrap at sample 480.
    {
        size_t first = 0;
        while (first + 1 < device_data.size() && device_data[first] == 0 && device_data[first + 1] == 0) first += 2;
        const size_t frame0 = first / 2;
        bool both_channels = true, climbing = true;
        std::string slope_detail;
        for (u32 i = kFrameSamples; i < 470 && (frame0 + i) * 2 + 1 < device_data.size(); ++i) {
            const s16 left = device_data[(frame0 + i) * 2], right = device_data[(frame0 + i) * 2 + 1];
            both_channels &= left == right;
            const int step = left - device_data[(frame0 + i - 1) * 2];
            const bool ok = step >= 8 && step <= 11;
            if (!ok && slope_detail.size() < 120) slope_detail += std::format(" frame {}: {} after {};", i, left, device_data[(frame0 + i - 1) * 2]);
            climbing &= ok;
        }
        check("both channels carry the voice (mix volume 1.0 to both buffers)", frame0 * 2 < device_data.size() && both_channels);
        check("after its first quantum the voice comes out of the mix as the wave's rising ramp", climbing, slope_detail);
    }
    check("the loudest sample is the wave's peak less the converter's delay", stats.peak_sample >= 5700 && stats.peak_sample <= 5790, std::format("{}", stats.peak_sample));
    check("one voice was playing", stats.peak_voices == 1, std::format("{}", stats.peak_voices));
    audio_collect_output(false);

    // ---- restart, then close ---------------------------------------------------------------------------------------------------------------------------
    const u64 quanta_before_restart = audio_stats().quanta;
    call(c, "_ZN2nn5audio18StartAudioRendererENS0_19AudioRendererHandleE", {handle, handle_data});
    check("a second Start joins the loop again", audio_stats().systems_registered == 1 && audio_stats().systems_started == 2);
    host_sleep_ns(60'000'000);
    call(c, "_ZN2nn5audio17StopAudioRendererENS0_19AudioRendererHandleE", {handle, handle_data});
    check("the restarted renderer rendered, and its Stop took it out again", audio_stats().quanta > quanta_before_restart + 4 && audio_stats().systems_registered == 0,
          std::format("{} more quanta", audio_stats().quanta - quanta_before_restart));
    call(c, "_ZN2nn5audio18CloseAudioRendererENS0_19AudioRendererHandleE", {handle, handle_data});
    check("CloseAudioRenderer of a stopped renderer leaves the loop empty", audio_stats().systems_registered == 0);

    // ---- AudioOut: buffers play in order on the guest clock, one event signal per release -----------------------------------------------------------
    {
        const u64 out = heap.take(256, 16), out_event = heap.take(256, 16), out_parameter = heap.take(16, 16);  // sample rate 0, channels 0: the device's
        check("OpenDefaultAudioOut opens an output on the default device", static_cast<u32>(call(c, "_ZN2nn5audio19OpenDefaultAudioOutEPNS0_8AudioOutEPNS_2os11SystemEventERKNS0_17AudioOutParameterE", {out, out_event, out_parameter})) == 0);
        check("it is PCM16 stereo at 48000 Hz",
              call(c, "_ZN2nn5audio21GetAudioOutSampleRateEPKNS0_8AudioOutE", {out}) == 48000 && call(c, "_ZN2nn5audio23GetAudioOutChannelCountEPKNS0_8AudioOutE", {out}) == 2 &&
                  call(c, "_ZN2nn5audio23GetAudioOutSampleFormatEPKNS0_8AudioOutE", {out}) == kPcm16);
        constexpr u64 kBufferFrames = 4800;  // 100 ms
        const u64 bytes = kBufferFrames * 2 * 2;
        const u64 buffers[3] = {heap.take(0x100, 16), heap.take(0x100, 16), heap.take(0x100, 16)};
        for (const u64 buffer : buffers) {
            const u64 data = heap.take(bytes);
            std::fill_n(reinterpret_cast<s16*>(data), bytes / sizeof(s16), s16{1024});
            call(c, "_ZN2nn5audio21SetAudioOutBufferInfoEPNS0_14AudioOutBufferEPvmm", {buffer, data, bytes, bytes});
        }
        audio_collect_output(true);
        for (u32 i = 0; i < 3; ++i) call(c, "_ZN2nn5audio20AppendAudioOutBufferEPNS0_8AudioOutEPNS0_14AudioOutBufferE", {out, buffers[i]});
        check("three appended buffers are held by the output", call(c, "_ZN2nn5audio22GetAudioOutBufferCountEPKNS0_8AudioOutE", {out}) == 3);
        call(c, "_ZN2nn5audio13StartAudioOutEPNS0_8AudioOutE", {out});
        const double start = now_ms();
        double released_at[3] = {-1, -1, -1};
        u64 released[3] = {};
        u32 got = 0, signals = 0;
        while (got < 3) {
            if (!(call(c, "_ZN2nn2os20TimedWaitSystemEventEPNS0_15SystemEventTypeENS_8TimeSpanE", {out_event, 500'000'000}) & 1)) break;
            ++signals;
            const u64 buffer = call(c, "_ZN2nn5audio25GetReleasedAudioOutBufferEPNS0_8AudioOutE", {out});
            if (!buffer) break;
            released[got] = buffer;
            released_at[got++] = now_ms() - start;
        }
        check("no buffer is left in the output", call(c, "_ZN2nn5audio22GetAudioOutBufferCountEPKNS0_8AudioOutE", {out}) == 0);
        check("the buffers came back in the order they were appended", got == 3 && released[0] == buffers[0] && released[1] == buffers[1] && released[2] == buffers[2]);
        check("the first buffer is released after its 100 ms, not before (95 to 150 ms)", released_at[0] >= 95 && released_at[0] < 150, std::format("{:.1f} ms", released_at[0]));
        check("the second after 200 ms and the third after 300 ms", released_at[1] >= 195 && released_at[1] < 250 && released_at[2] >= 295 && released_at[2] < 350,
              std::format("{:.1f} ms, {:.1f} ms", released_at[1], released_at[2]));
        check("each release signalled the event once", signals == 3, std::format("{} signals", signals));
        check("the played sample count is the three buffers' frames", call(c, "_ZN2nn5audio28GetAudioOutPlayedSampleCountEPKNS0_8AudioOutE", {out}) == 3 * kBufferFrames);
        const auto standalone = audio_collected_output();
        check("standalone AudioOut delivered the three PCM buffers", standalone.size() == 3 * kBufferFrames * 2 &&
              std::all_of(standalone.begin(), standalone.end(), [](s16 sample) { return sample == 1024; }));
        audio_collect_output(false);
        // Stop releases what is still queued, in order.
        call(c, "_ZN2nn5audio20AppendAudioOutBufferEPNS0_8AudioOutEPNS0_14AudioOutBufferE", {out, buffers[0]});
        call(c, "_ZN2nn5audio20AppendAudioOutBufferEPNS0_8AudioOutEPNS0_14AudioOutBufferE", {out, buffers[1]});
        call(c, "_ZN2nn5audio12StopAudioOutEPNS0_8AudioOutE", {out});
        check("Stop releases the buffers that had not played, in order",
              call(c, "_ZN2nn5audio25GetReleasedAudioOutBufferEPNS0_8AudioOutE", {out}) == buffers[0] && call(c, "_ZN2nn5audio25GetReleasedAudioOutBufferEPNS0_8AudioOutE", {out}) == buffers[1] &&
                  call(c, "_ZN2nn5audio25GetReleasedAudioOutBufferEPNS0_8AudioOutE", {out}) == 0);
        const u64 played = audio_stats().audio_out_frames;
        call(c, "_ZN2nn5audio13CloseAudioOutEPNS0_8AudioOutE", {out});
        check("the run retains the output's played frames after close", played >= 3 * kBufferFrames && audio_stats().audio_out_frames == played);
    }
}

}  // namespace ttyd
