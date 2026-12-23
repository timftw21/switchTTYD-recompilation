// nn::audio: the audio renderer, the audio devices and AudioOut (DESIGN.txt section 5).
//
// The game's audio runs on the SDK's own renderer, translated. The SDK ships the whole renderer server (update parsing, command
// generation and the software DSP, nn::audio::server and nn::audio::dsp) with an in-process way to reach it (the Dfc manager,
// CreateAudioRendererManagerByDfc, sdk 0x21a930: a global the sdk's own static initialisers build, sdk 0x21aad0). On the console the
// game's renderer talks to the audio service through IPC and the service runs it on the DSP; here the client reaches the same server
// object directly and this file supplies what the console supplies around it. Nothing here emulates IPC.
//
// What is bound, and why (addresses are sdk module offsets):
//   CreateAudioRendererManagerByHipc (0x1dcc10): returns the Dfc manager, so the work-buffer size query (0x1d9f70), OpenAudioRenderer
//     (0x1da050) and the audio device service (CreateAudioRendererManager(false), 0x1e4490) reach the in-process server.
//   The driver. The SDK's own loop is AudioRenderSystemManager::ThreadFunction (0x2077ec): dsp::Wait, then SendCommandToDsp (0x206378)
//   for every registered system under the manager's lock, then dsp::Wait again. It is sound as it stands: Add, Remove, the per-system
//   mutex (+496) that Update, Stop and Close take, and the acknowledgement a stopped system gets from the loop (Stop waits for it) are
//   all the SDK's. Three pieces around it are missing or wrong for this process and are supplied here:
//     * nobody calls AudioRenderSystemManager::Add (0x207968): no direct call, PLT entry or data reference to it exists in sdk or main.
//       StartAudioRenderer is wrapped to call it (with the SDK's own "added" flag, AudioRendererImpl +73, which the destructor and
//       the failure path of Initialize test before calling Remove, sdk 0x2074c8, 0x206aac), and StopAudioRenderer to call Remove once
//       Stop has returned. A started system is therefore in the loop and a stopped one is not.
//     * InitializeUnsafe (0x2076d0) asks nn::os::CreateThread for nn priority -8 (kernel 20), which is outside the application's NPDM
//       range (kernel 28 to 59) and is refused. It is replaced by the same steps with nn priority 0 (kernel 28) and core 2: the
//       observer, dsp::Start, CreateThread, the SDK's own name string ("nn.audio.AudioRenderSystemManager", sdk 0xaa177d), core mask,
//       StartThread. The entry is a runtime entry (audio_thread_entry) that runs the SDK's ThreadFunction.
//     * dsp::Wait, dsp::Start and dsp::SendCommandBuffer are 4 to 8 byte stubs in this SDK (sdk 0x220510, 0x220470, 0x220500): the
//       DSP interface is the porting boundary. Wait paces the loop (below), SendCommandBuffer is the DSP.
//     * the server's system events are created as events inside the server's own process (SystemEventHolderPool, interProcess = false)
//       and a client that shares the process gets no handle to wait on: nn::os::CreateSystemEvent is wrapped to make the pool's events
//       kernel events (CreateSystemEvent below). The SDK's own StartAudioRenderer and StopAudioRenderer keep a second handle word in x1.
//   The DSP stand-in (dsp::SendCommandBuffer) runs the SDK's own CommandListProcessor (Setup 0x21cf34, Process 0x21cf78) on the
//   calling thread, as AudioRendererImpl::ExecuteAudioRendererRendering does for a manual renderer (sdk 0x2068c4: SetProcessTimeMax(~0),
//   Setup, Process), so the voice and effect state the next GenerateCommand reads back (UpdateStateByDspShared) is current. Process
//   skips the DeviceSink command (type 0x13: entry 18 of its jump table at sdk 0xae9252 is the skip), because on the console the DSP's
//   device stage plays it. That stage is here: after Process the sink's input mix buffers are read and converted to 16-bit.
//   The device layer (nn::audio::server::detail, sdk 0x21a840 to 0x21a900) is stubs that return empty lists and error results; the
//   in-process AudioDeviceImpl (0x21a24c) forwards to them. They are bound to a console with one active output device.
//   AudioOut has no in-process server (only CreateAudioOutManagerByHipc exists, sdk 0x1dc5f0), so its public API is bound: buffers
//   play in order on the guest clock and are released when played; nothing is heard.
//
// Timing. The quantum is the system's sample count over its sample rate (240 / 48000 = 5 ms for this game), kept in CNTPCT ticks
// (19.2 MHz): deadline n is the first deadline plus n quanta, never "now plus a quantum", so the pace has no drift. A quantum is late
// when the thread asks for the next one after its deadline; a thread more than 8 quanta behind skips ahead (counted). One clock serves
// every registered system, as the DSP's does.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <condition_variable>
#include <thread>
#include "common/time_scale.h"
#include <format>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "cpu/dispatch.h"
#include "cpu/guest.h"
#include "cpu/stop.h"
#include "system/bindings.h"
#include "system/kernel.h"
#include "system/native.h"
#include "system/platform_config.h"
#include "system/platform_state.h"

namespace ttyd {

u64 guest_cntpct();  // cpu/runtime.cpp: CNTPCT_EL0, 19.2 MHz from the host clock

namespace {

constexpr u32 kEntryAudioThread = 16;            // the runtime entry slot of the renderer thread (boot.cpp uses 0 to 4, selftest.cpp 5 to 14)
constexpr u64 kTicksPerSecond = 19'200'000;
constexpr u64 kDefaultQuantumTicks = kTicksPerSecond / 200;  // 5 ms: what the DSP's frame is when no renderer says otherwise
constexpr u64 kMaxCatchUpQuanta = 8;
constexpr size_t kQuantumSamples = 1 << 18;      // how many quanta's busy times are kept (22 minutes); the rest only count
constexpr size_t kWavLimitFrames = 48000 * 120;  // audio.wav stops growing after two minutes of 48 kHz audio
constexpr u32 kMaxVoices = 256;                  // voices counted per quantum (the renderer's own limit is lower: 96 in the game's parameter)
constexpr u32 kActiveChannels = 2;               // the channels of the active output device. ASSUMPTION: stereo (the console reports what the TV or the speaker offers; the game asks for it)
constexpr size_t kMaxOutputSamples = 24 * 1024;  // frames x channels of one quantum of a device sink: up to 24 inputs, up to 1024 frames

u64 ticks_to_ns(u64 ticks) { return ticks * 625 / 12; }  // 1e9 / 19.2e6

// Where the mixed output of every quantum goes in a played game (audio_set_output); null in a headless run, which never opens a device.
struct OutputSinkSlot {
    std::mutex lock;
    AudioOutputFunction function = nullptr;
    void* user = nullptr;
} g_output_sink;

// ---- the SDK functions the bindings call -------------------------------------------------------------------------------------------------
// By exported name, found once in the symbol table. Evidence for each is in the comments where it is called.
struct Sdk {
    u64 base = 0;
    u64 manager_by_dfc = 0;        // nn::audio::CreateAudioRendererManagerByDfc, sdk 0x21a930
    u64 manager_get_instance = 0;  // AudioRenderSystemManager::GetInstance, sdk 0x207958
    u64 manager_add = 0;           // AudioRenderSystemManager::Add(AudioRenderSystem&), sdk 0x207968
    u64 manager_remove = 0;        // AudioRenderSystemManager::Remove(AudioRenderSystem&), sdk 0x207a34
    u64 thread_function = 0;       // AudioRenderSystemManager::ThreadFunction(void*), sdk 0x2077ec
    u64 system_sample_count = 0, system_sample_rate = 0, system_execution_mode = 0;  // AudioRenderSystem getters, sdk 0x20651c, 0x206514, 0x206534
    u64 add_observer = 0;          // dsp::DspExceptionNotifier::AddObserver, sdk 0x22c3f0
    u64 dsp_start = 0;             // dsp::Start, sdk 0x220470 (the native below runs when it is called)
    u64 create_thread = 0, set_thread_name = 0, set_thread_core_mask = 0, start_thread = 0;  // nn::os, sdk 0x129150, 0x129410, 0x1295a0, 0x1291a0
    u64 setup = 0, process = 0, set_process_time_max = 0;  // dsp::CommandListProcessor, sdk 0x21cf34, 0x21cf78, 0x21cf70
    u64 event_handle = 0, create_system_event = 0;  // nn::os, sdk 0x125650, 0x125440
    u64 sample_byte_size = 0;      // nn::audio::GetSampleByteSize, sdk 0x1d2820
    u64 wait_site = 0;             // dsp::Wait: the "instruction" its sleep call reports
} g_sdk;

u64 symbol_address(const char* name) {
    const GuestTables* tables = tables_installed();
    for (size_t i = 0; tables && i < tables->symbol_count; ++i)
        if (std::strcmp(tables->symbols[i].name, name) == 0) return tables->symbols[i].address;
    return 0;
}

u64 required(const char* name) {
    const u64 address = symbol_address(name);
    if (!address) throw std::runtime_error(std::string("bind_audio: the SDK has no function ") + name);
    return address;
}

// ---- statistics ----------------------------------------------------------------------------------------------------------------------------

struct State {
    std::mutex lock;
    AudioOptions options;
    // The renderer.
    struct Registered {
        u64 system = 0;
        u64 quantum_ticks = 0;
    };
    std::vector<Registered> systems;
    u64 systems_started = 0;
    // Pacing (touched only by the renderer thread, and by Start).
    bool clock_started = false;
    u64 next_deadline = 0;
    u64 last_wake_steady_ns = 0;
    u64 resyncs = 0;
    // Results.
    AudioStats stats;
    std::vector<u32> busy_us;  // per quantum: what the thread spent between waking and asking for the next quantum
    u32 busy_max_us = 0;
    char device_name[64] = {};
    u64 downmix_lists = 0;
    std::vector<s16> scratch_output;  // the quantum being taken out of the mix (the renderer thread only); both buffers are reserved once by audio_start
    std::vector<s16> last_output;
    bool collect = false;          // the self-test: keep every first-sink frame
    std::vector<s16> collected;
    std::vector<s16> wav;
    u32 wav_channels = 0, wav_rate = 0;
    bool wav_truncated = false;
    // AudioOut.
    struct OutBuffer {
        u64 buffer = 0;       // the guest's AudioOutBuffer
        u64 data = 0;         // its samples (interleaved PCM16, the output's channels), as appended
        u64 frames = 0;       // its length
        u64 played = 0;       // frames of it already played
    };
    struct Out {
        std::shared_ptr<KEvent> event;
        u64 id = 0;
        u32 rate = 48000, channels = 2;
        bool started = false;
        float volume = 1.0f;
        std::deque<OutBuffer> queue;   // appended; the front is the one playing
        std::deque<u64> released;      // played, not yet returned by GetReleasedAudioOutBuffer
        u64 last_tick = 0;             // CNTPCT when the front last advanced
        u64 carry = 0;                 // CNTPCT ticks that did not make a whole frame yet, times the rate
        u64 played_frames = 0;
        // The frames the clock played and the next quantum of the renderer has not mixed yet (take_device_output): a ring sized when the output opens, so that the renderer
        // thread, which advances and mixes, never allocates.
        std::vector<s16> fifo;
        size_t fifo_head = 0, fifo_frames = 0;
    };
    std::map<u64, Out> outs;           // by the guest's AudioOut address
    u64 out_opened = 0, out_appended = 0, out_frames_mixed = 0, out_frames_dropped = 0, out_rate_mismatches = 0;
    std::map<std::string, float, std::less<>> device_volume;
    std::mutex output_lock;
    std::condition_variable_any changed;
    std::jthread playback;  // destroyed before the state it uses
} g;

u64 fnv1a(u64 hash, const void* data, size_t size) {
    const u8* bytes = static_cast<const u8*>(data);
    for (size_t i = 0; i < size; ++i) hash = (hash ^ bytes[i]) * 0x100000001b3ull;
    return hash;
}

[[noreturn]] void audio_stop(Context& c, const char* text) { guest_stop(c, StopReason::UnimplementedBinding, c.x[30], 0, text); }

// ---- the renderer's quantum ----------------------------------------------------------------------------------------------------------

// The quantum of the clock: the shortest of the registered systems', else the DSP's 5 ms. (Callers hold g.lock.)
u64 quantum_ticks_locked() {
    u64 quantum = 0;
    for (const State::Registered& r : g.systems)
        if (r.quantum_ticks != 0 && (quantum == 0 || r.quantum_ticks < quantum)) quantum = r.quantum_ticks;
    return quantum ? quantum : kDefaultQuantumTicks;
}

void sleep_ticks(Context& c, u64 ticks) {
    c.x[0] = ticks_to_ns(ticks);
    guest_svc(c, 0x0B, g_sdk.wait_site);  // svcSleepThread
}

// The thread entry the SDK's thread trampoline calls for the renderer thread: the SDK's own loop.
void audio_thread_entry(Context& c) {
    const u64 manager = arg(c, 0);
    guest_call(c, g_sdk.thread_function, {manager});
}

// ---- the DSP stand-in ----------------------------------------------------------------------------------------------------------------------

constexpr u32 kCommandPcm16 = 1, kCommandAdpcm = 2, kCommandPcmFloat = 3;  // data source commands (header byte +5, sdk 0x2089e8, 0x208ca8; ADPCM by order)
constexpr u32 kCommandDownMix = 0x11, kCommandDeviceSink = 0x13;            // sdk 0x20c254 (DownMix6chTo2ch) and 0x20c584 (DeviceSink) write these types

// Adds the AudioOut frames the clock has played (the movies' sound: the game's movie player plays its decoded PCM through an AudioOut, main 0x845d90) to a quantum of the
// renderer: up to `frames` of each output's ring, at the output's volume, its channels onto the quantum's first ones (a mono output onto both of a stereo pair), clamped
// to 16 bits. Before this, AudioOut only kept time: its buffers were released on schedule and never heard, and every movie was silent (2026-11-28). An output at another
// rate than the quantum's is not mixed (counted). Nothing here allocates. (Callers hold g.lock.)
void mix_audio_out_locked(std::vector<s16>& out, u32 frames, u32 channels, u32 rate, bool standalone = false) {
    for (auto& [address, o] : g.outs) {
        if (o.fifo_frames == 0 || o.channels == 0) continue;
        const size_t capacity = o.fifo.size() / o.channels;
        if (o.rate != rate) {
            if (standalone) continue;
            ++g.out_rate_mismatches;
            o.fifo_head = 0;
            o.fifo_frames = 0;
            continue;
        }
        const u32 take = static_cast<u32>(std::min<size_t>(frames, o.fifo_frames));
        for (u32 f = 0; f < take; ++f) {
            const s16* in = &o.fifo[((o.fifo_head + f) % capacity) * o.channels];
            s16* to = &out[static_cast<size_t>(f) * channels];
            for (u32 ch = 0; ch < channels; ++ch) {
                const u32 from = o.channels == 1 ? (ch < 2 ? 0u : ~0u) : ch;
                if (from >= o.channels) continue;
                const s32 value = static_cast<s32>(to[ch]) + static_cast<s32>(static_cast<float>(in[from]) * o.volume);
                to[ch] = static_cast<s16>(std::clamp(value, -32768, 32767));
            }
        }
        o.fifo_head = (o.fifo_head + take) % capacity;
        o.fifo_frames -= take;
        g.out_frames_mixed += take;
    }
}

// Takes the device sinks' output out of a processed command list: for each enabled DeviceSink command, its input mix buffers
// (count at +304, 16-bit indexes from +308, in the list's mix buffer array), as many as the device has channels, as interleaved 16-bit frames. The game's sink has six inputs. For a device of two
// channels the SDK puts its own DownMix6chTo2ch before the sink (sdk 0x20c214, with the game's coefficients, main 0x18eeb0), which leaves the finished stereo mix in the first two and clears the rest. The int32 to int16 rule is
// the circular buffer sink's (sdk 0x21dd38 to 0x21dd50, in Process's handler for command type 0x14): clamp to -32768..32767, no shift.
//
// This runs on the renderer thread every quantum, where nothing may allocate (DESIGN.txt): the voice list is a fixed array and the frames go
// through buffers (State::scratch_output, State::last_output) that audio_start sizes for the largest sink once and every quantum reuses.
// Only one thread runs the DSP, so the scratch buffer needs no lock. What does grow is kept for measuring and never runs in a played game: the
// self-test's collection of every frame and the WAV of --capture full (both appended to below, under the lock).
const char* active_device() { return platform_config().docked ? "AudioTvOutput" : "AudioBuiltInSpeakerOutput"; }

void capture_pcm(std::vector<s16>& out, u32 frames, u32 channels, u32 rate) {  // g.lock held
    const auto it = g.device_volume.find(active_device());
    if (it != g.device_volume.end() && it->second != 1.0f)
        for (s16& sample : out) sample = static_cast<s16>(std::lround(static_cast<float>(sample) * std::clamp(it->second, 0.0f, 1.0f)));
    g.stats.output_hash = fnv1a(g.stats.output_hash, out.data(), out.size() * sizeof(s16));
    for (s16 sample : out) g.stats.peak_sample = std::max(g.stats.peak_sample, static_cast<u32>(std::abs(static_cast<int>(sample))));
    g.stats.output_frames += frames;
    g.stats.channels = channels;
    g.stats.rate = rate;
    g.last_output.assign(out.begin(), out.end());
    if (g.collect) g.collected.insert(g.collected.end(), out.begin(), out.end());
    if (g.options.capture_full && !g.wav_truncated) {
        if (!g.wav_channels) { g.wav_channels = channels; g.wav_rate = rate; }
        if (channels != g.wav_channels || rate != g.wav_rate) g.wav_truncated = true;
        else {
            const size_t take = std::min(out.size(), kWavLimitFrames * channels - g.wav.size());
            g.wav.insert(g.wav.end(), out.begin(), out.begin() + take);
            g.wav_truncated = take < out.size();
        }
    }
}

void send_pcm(const std::vector<s16>& out, u32 frames, u32 channels, u32 rate) {
    std::lock_guard lock(g_output_sink.lock);
    if (g_output_sink.function) g_output_sink.function(g_output_sink.user, out.data(), frames, channels, rate);
}

void take_device_output(const u8* list) {
    std::lock_guard output(g.output_lock);
    const u32 command_count = *reinterpret_cast<const u32*>(list + 4);
    const s32* mix = *reinterpret_cast<const s32* const*>(list + 8);
    const u32 buffer_count = *reinterpret_cast<const u32*>(list + 16);
    const u32 frames = *reinterpret_cast<const u32*>(list + 20);
    const u32 rate = *reinterpret_cast<const u32*>(list + 24);
    std::array<u32, kMaxVoices> voices;  // distinct node ids of the data sources playing (the renderer has at most 96 voices; more would not be counted)
    u32 voice_count = 0;
    bool first_sink = true, downmix = false;
    std::vector<s16>& out = g.scratch_output;
    const u8* command = list + 32;
    u32 channels_seen = 0;
    for (u32 i = 0; i < command_count; ++i, command += *reinterpret_cast<const s16*>(command + 6)) {
        const bool enabled = command[4] != 0;
        const s32 type = static_cast<s8>(command[5]);
        if (!enabled) continue;
        if (type == static_cast<s32>(kCommandPcm16) || type == static_cast<s32>(kCommandAdpcm) || type == static_cast<s32>(kCommandPcmFloat)) {
            const u32 node = *reinterpret_cast<const u32*>(command + 12);
            if (std::find(voices.begin(), voices.begin() + voice_count, node) == voices.begin() + voice_count && voice_count < kMaxVoices) voices[voice_count++] = node;
        } else if (type == static_cast<s32>(kCommandDownMix)) {
            downmix = true;
        } else if (type == static_cast<s32>(kCommandDeviceSink)) {
            const u32 inputs = std::min(*reinterpret_cast<const u32*>(command + 304), kActiveChannels);
            const s16* index = reinterpret_cast<const s16*>(command + 308);
            if (first_sink) {
                channels_seen = inputs;
                out.assign(static_cast<size_t>(frames) * inputs, 0);
            }
            for (u32 channel = 0; channel < inputs; ++channel) {
                const s32 buffer = index[channel];
                if (buffer < 0 || static_cast<u32>(buffer) >= buffer_count) continue;
                const s32* samples = mix + static_cast<size_t>(buffer) * frames;
                for (u32 frame = 0; frame < frames; ++frame) {
                    const s32 sample = std::clamp(samples[frame], -32768, 32767);
                    const s16 value = static_cast<s16>(sample);
                    if (first_sink) out[static_cast<size_t>(frame) * inputs + channel] = value;
                }
            }
            if (first_sink) {
                std::lock_guard lock(g.lock);
                std::snprintf(g.device_name, sizeof g.device_name, "%.63s", reinterpret_cast<const char*>(command + 32));
            }
            first_sink = false;
        }
    }
    u32 push_channels = channels_seen, push_rate = rate;
    {
        std::lock_guard lock(g.lock);
        g.stats.peak_voices = std::max<u32>(g.stats.peak_voices, voice_count);
        g.downmix_lists += downmix;
        // AudioOut, the movies' sound: what its clock played since the last quantum is mixed into this one. A list without a device sink still carries it, in the format the
        // output last had.
        bool audio_out = false;
        for (const auto& [address, o] : g.outs) audio_out |= o.fifo_frames != 0;
        if (audio_out) {
            if (push_channels == 0) {
                push_channels = g.stats.channels ? g.stats.channels : 2;
                push_rate = g.stats.rate ? g.stats.rate : rate;
                out.assign(static_cast<size_t>(frames) * push_channels, 0);
            }
            mix_audio_out_locked(out, frames, push_channels, push_rate);
        }
        if (push_channels) capture_pcm(out, frames, push_channels, push_rate);
    }
    if (push_channels) send_pcm(out, frames, push_channels, push_rate);
}

// ---- AudioOut ---------------------------------------------------------------------------------------------------------------------------

// Plays what the clock allows: the front buffer's frames advance with CNTPCT while the AudioOut is started; a buffer whose frames are all
// played moves to the released list and counts one event signal. (Callers hold g.lock.)
void advance_locked(State::Out& out, u64 now) {
    if (!out.started) {
        out.last_tick = now;
        return;
    }
    const u64 elapsed = now - out.last_tick;
    out.last_tick = now;
    u64 frames = (out.carry + elapsed * out.rate) / kTicksPerSecond;
    out.carry = (out.carry + elapsed * out.rate) % kTicksPerSecond;
    while (frames > 0 && !out.queue.empty()) {
        State::OutBuffer& front = out.queue.front();
        const u64 take = std::min(frames, front.frames - front.played);
        // what was played goes to the ring the renderer's next quantum mixes (the oldest frames make room when the renderer has not taken them)
        const size_t capacity = out.channels ? out.fifo.size() / out.channels : 0;
        if (capacity != 0 && front.data != 0) {
            const s16* samples = reinterpret_cast<const s16*>(front.data) + front.played * out.channels;
            for (u64 f = 0; f < take; ++f) {
                if (out.fifo_frames == capacity) {
                    out.fifo_head = (out.fifo_head + 1) % capacity;
                    --out.fifo_frames;
                    ++g.out_frames_dropped;
                }
                const size_t at = (out.fifo_head + out.fifo_frames) % capacity;
                std::memcpy(&out.fifo[at * out.channels], samples + f * out.channels, out.channels * sizeof(s16));
                ++out.fifo_frames;
            }
        }
        front.played += take;
        out.played_frames += take;
        frames -= take;
        if (front.played >= front.frames) {
            out.released.push_back(front.buffer);
            out.queue.pop_front();
            if (out.event) event_signal(*out.event);
        }
    }
    if (out.queue.empty()) out.carry = 0;  // nothing was playing: the leftover is not a frame of anything
}

bool has_queued_audio() {
    return std::any_of(g.outs.begin(), g.outs.end(), [](const auto& entry) {
        const auto& out = entry.second;
        return (out.started && !out.queue.empty()) || out.fifo_frames;
    });
}

void play_audio_out(std::stop_token stop) {
    std::vector<s16> pcm;
    pcm.reserve(48000 / 5 * 6);  // largest supported AudioOut FIFO
    while (!stop.stop_requested()) {
        {
            std::unique_lock lock(g.lock);
            if (!g.changed.wait(lock, stop, [] { return has_queued_audio(); })) return;
            g.changed.wait_for(lock, stop, std::chrono::nanoseconds(guest_to_real_ns(5'000'000)), [] { return false; });
        }
        if (stop.stop_requested()) break;
        std::lock_guard output(g.output_lock);
        bool advanced = false;
        for (;;) {
            u32 frames = 0, channels = 0, rate = 0;
            {
                std::lock_guard lock(g.lock);
                if (!advanced) {
                    const u64 now = guest_cntpct();
                    for (auto& [address, out] : g.outs) advance_locked(out, now);
                    advanced = true;
                }
                if (!g.systems.empty()) break;
                for (const auto& [address, out] : g.outs) {
                    if (!out.fifo_frames || (rate && rate != out.rate)) continue;
                    rate = out.rate;
                    channels = std::max(channels, out.channels);
                    frames = std::max(frames, static_cast<u32>(out.fifo_frames));
                }
                if (!frames) break;
                pcm.assign(static_cast<size_t>(frames) * channels, 0);
                mix_audio_out_locked(pcm, frames, channels, rate, true);
                capture_pcm(pcm, frames, channels, rate);
            }
            send_pcm(pcm, frames, channels, rate);
        }
    }
}

void audio_out_pump() {
    std::lock_guard lock(g.lock);
    const u64 now = guest_cntpct();
    for (auto& [address, out] : g.outs) advance_locked(out, now);
}

// ---- the manager and the driver -----------------------------------------------------------------------------------------------------

constexpr u64 kHolderImpl = 16;       // AudioRendererImpl inside the Dfc holder object (sdk 0x206c54 stores the manager there, 0x206cf0 initialises it)
constexpr u64 kHolderSystem = 112;    // the AudioRenderSystem inside the holder (sdk 0x206cd0 constructs it)
constexpr u64 kImplAddedFlag = 73;    // AudioRendererImpl +73: the system is in the manager's list (sdk 0x2074c8, 0x206aac)

u64 system_of(u64 holder) { return holder + kHolderSystem; }
u8* added_flag(u64 holder) { return reinterpret_cast<u8*>(holder + kHolderImpl + kImplAddedFlag); }

void register_started_system(Context& c, u64 holder) {
    const u64 system = system_of(holder);
    if (static_cast<u32>(guest_call(c, g_sdk.system_execution_mode, {system})) != 0) return;  // a manual renderer: the game runs it (ExecuteAudioRendererRendering)
    u8* added = added_flag(holder);
    if (*added) return;
    const u64 sample_count = static_cast<u32>(guest_call(c, g_sdk.system_sample_count, {system}));
    const u64 sample_rate = static_cast<u32>(guest_call(c, g_sdk.system_sample_rate, {system}));
    if (sample_rate == 0) audio_stop(c, "an audio renderer with a sample rate of 0 was started");
    {
        std::lock_guard lock(g.lock);
        g.systems.push_back({system, sample_count * kTicksPerSecond / sample_rate});
        ++g.systems_started;
    }
    const u64 manager = guest_call(c, g_sdk.manager_get_instance);
    guest_call(c, g_sdk.manager_add, {manager, system});
    *added = 1;
}

void unregister_system(Context& c, u64 holder) {
    u8* added = added_flag(holder);
    if (!*added) return;
    const u64 manager = guest_call(c, g_sdk.manager_get_instance);
    guest_call(c, g_sdk.manager_remove, {manager, system_of(holder)});
    *added = 0;
    std::lock_guard lock(g.lock);
    std::erase_if(g.systems, [&](const State::Registered& r) { return r.system == system_of(holder); });
}

}  // namespace
}  // namespace ttyd

using namespace ttyd;

// CreateAudioRendererManagerByHipc (sdk 0x1dcc10, the client's choice for an automatic-mode renderer and for the device service): the
// same manager ByDfc returns. The result is the SharedPointer written through x8.
TTYD_NATIVE(_ZN2nn5audio32CreateAudioRendererManagerByHipcEv) { guest_call(c, g_sdk.manager_by_dfc); }

// StartAudioRenderer: the system joins the manager's list before the SDK starts it (the loop acknowledges a registered system that is not
// started, which Stop waits for; a started one is rendered).
TTYD_NATIVE(_ZN2nn5audio18StartAudioRendererENS0_19AudioRendererHandleE) {
    // The handle is two words (x0 the renderer object, x1 the client's data); the original keeps x1 for after its call (sdk 0x1da5a0, 0x1da5bc).
    const u64 holder = arg(c, 0), client_data = arg(c, 1);
    register_started_system(c, holder);
    c.x[0] = holder;
    c.x[1] = client_data;
    TTYD_CALL_ORIGINAL(c, _ZN2nn5audio18StartAudioRendererENS0_19AudioRendererHandleE);
}

// StopAudioRenderer: the SDK's Stop returns once the loop has acknowledged it (an automatic-mode system waits on its stop event,
// AudioRenderSystem::Stop sdk 0x205c14); only then does the system leave the list.
TTYD_NATIVE(_ZN2nn5audio17StopAudioRendererENS0_19AudioRendererHandleE) {
    const u64 holder = arg(c, 0);
    TTYD_CALL_ORIGINAL(c, _ZN2nn5audio17StopAudioRendererENS0_19AudioRendererHandleE);
    unregister_system(c, holder);
}

// ~AudioRendererImpl (sdk 0x207468): the SDK removes a system that is still in the list (the flag at +73); this only forgets its quantum.
TTYD_NATIVE(_ZN2nn5audio6server24AudioRendererManagerImpl17AudioRendererImplD2Ev) {
    const u64 impl = arg(c, 0);
    {
        std::lock_guard lock(g.lock);
        std::erase_if(g.systems, [&](const State::Registered& r) { return r.system == impl + 96; });  // the system is at +96 of the impl (sdk 0x207478)
    }
    TTYD_CALL_ORIGINAL(c, _ZN2nn5audio6server24AudioRendererManagerImpl17AudioRendererImplD2Ev);
}

// AudioRenderSystemManager::InitializeUnsafe (sdk 0x2076d0), the thread's creation, with the priority and core this process may have.
// The SDK's steps, in its order (sdk 0x2076e4 to 0x207764): return if the running flag (+456) is set; add the DSP exception observer
// (0x207790, the call at 0x2076fc); set the flag (stlrb at 0x207704); dsp::Start (the call at 0x207708, its Result checked: non-zero aborts);
// nn::os::CreateThread(thread at +8, ThreadFunction, the manager, the static stack at sdk 0xd55000, 12288 bytes, nn priority -8); SetThreadNamePointer;
// StartThread. dsp::Start is called through its translated entry, which is the native below, so the clock restarts as the SDK's order says.
// The SDK's -8 is a system thread priority (kernel 20); the application's NPDM allows kernel 28 to 59, so this asks for nn priority 0
// (kernel 28), the highest an application has, on core 2.
TTYD_NATIVE(_ZN2nn5audio6server24AudioRenderSystemManager16InitializeUnsafeEv) {
    const u64 manager = arg(c, 0);
    u8* running = reinterpret_cast<u8*>(manager + 456);
    if (__atomic_load_n(running, __ATOMIC_ACQUIRE)) return;
    guest_call(c, g_sdk.add_observer, {g_sdk.base + 0x207790, 0});
    st_rel<u8>(reinterpret_cast<u64>(running), 1);
    if (static_cast<u32>(guest_call(c, g_sdk.dsp_start)) != 0) audio_stop(c, "dsp::Start failed for the audio renderer");
    const u64 thread = manager + 8;
    const u64 created = static_cast<u32>(guest_call(c, g_sdk.create_thread, {thread, runtime_entry_address(kEntryAudioThread), manager, g_sdk.base + 0xd55000, 12288, 0}));
    if (created != 0) audio_stop(c, "nn::os::CreateThread failed for the audio renderer thread");
    guest_call(c, g_sdk.set_thread_name, {thread, g_sdk.base + 0xaa177d});
    guest_call(c, g_sdk.set_thread_core_mask, {thread, 2, 1u << 2});
    guest_call(c, g_sdk.start_thread, {thread});
}

// nn::os::CreateSystemEvent(SystemEventType*, EventClearMode, bool interProcess) (sdk 0x125440). The SDK's audio server keeps the events its
// renderers signal in SystemEventHolderPool<2>, whose constructor (sdk 0x2065b8) creates them with interProcess = false (w2 = 0 at 0x2065e4 and
// 0x206604): events inside the server's own process, without a kernel handle. The client reaches one through AudioRendererImpl::QuerySystemEvent
// (0x206810), which hands out GetReadableHandleOfSystemEvent of it, and attaches that handle to the SystemEvent the game gave OpenAudioRenderer
// (sdk 0x1da4a0 to 0x1da500). Over the console's IPC the handle belongs to a kernel event; for a server that is not a process of its own it is
// not a handle at all, and the client's wait on it fails with InvalidHandle for ever (found by the audio self-test). The pool's events are made
// inter-process events here (the kernel's CreateEvent, 0x45): the same event signalled through its writable handle by SignalSystemEvent and
// waited on through its readable handle by the client. Every other caller gets what it asked for.
TTYD_NATIVE(_ZN2nn2os17CreateSystemEventEPNS0_15SystemEventTypeENS0_14EventClearModeEb) {
    const u64 caller = c.x[30];
    if (caller > g_sdk.base + 0x2065b8 && caller <= g_sdk.base + 0x206668) c.x[2] = 1;  // returning into SystemEventHolderPool<2>::SystemEventHolderPool()
    TTYD_CALL_ORIGINAL(c, _ZN2nn2os17CreateSystemEventEPNS0_15SystemEventTypeENS0_14EventClearModeEb);
}

// dsp::Start (sdk 0x220470, returns 0): a fresh clock for the next run of the loop.
TTYD_NATIVE(_ZN2nn5audio3dsp5StartEv) {
    std::lock_guard lock(g.lock);
    g.clock_started = false;
    set_result(c, 0);
}

// dsp::Wait (sdk 0x220510, `ret`): the loop's pace. Blocks until the next quantum's deadline; the first call starts the clock.
TTYD_NATIVE(_ZN2nn5audio3dsp4WaitEv) {
    const u64 steady_now = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
    u64 deadline, quantum, now = guest_cntpct();
    {
        std::lock_guard lock(g.lock);
        quantum = quantum_ticks_locked();
        if (g.last_wake_steady_ns != 0 && g.clock_started) {  // the time since the thread woke: this quantum's work
            const u32 busy_us = static_cast<u32>(std::min<u64>((steady_now - g.last_wake_steady_ns) / 1000, 0xFFFF'FFFF));
            if (g.busy_us.size() < kQuantumSamples) g.busy_us.push_back(busy_us);
            g.busy_max_us = std::max(g.busy_max_us, busy_us);
        }
        if (!g.clock_started) {
            g.clock_started = true;
            g.next_deadline = now + quantum;
        } else {
            g.next_deadline += quantum;
            if (now > g.next_deadline) {
                ++g.stats.late_quanta;
                if (now - g.next_deadline > kMaxCatchUpQuanta * quantum) {  // far behind (the process was stopped, say): skip ahead
                    g.next_deadline = now;
                    ++g.resyncs;
                }
            }
        }
        deadline = g.next_deadline;
    }
    audio_out_pump();  // AudioOut ticks on the same clock
    now = guest_cntpct();
    if (deadline > now) sleep_ticks(c, deadline - now);
    {
        std::lock_guard lock(g.lock);
        g.last_wake_steady_ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
    }
}

// dsp::SendCommandBuffer(session, command list, size, time budget, first frame, ptr) (sdk 0x220500, `ret`): the DSP. The list is processed
// at once, on this thread, by the SDK's own processor; the call returns when the quantum is rendered. The time budget is not used: the
// processor runs unbounded (ExecuteAudioRendererRendering does the same, sdk 0x206954), so a slow host never drops a command.
TTYD_NATIVE(_ZN2nn5audio3dsp17SendCommandBufferEimmibm) {
    const u64 list = arg(c, 1), size = arg(c, 2);
    alignas(16) u8 processor[128] = {};  // CommandListProcessor: 88 bytes (ExecuteAudioRendererRendering zeroes sp+8 to sp+96, sdk 0x206904 to 0x20691c)
    const u64 object = reinterpret_cast<u64>(processor);
    guest_call(c, g_sdk.set_process_time_max, {object, 0xFFFF'FFFFull});
    guest_call(c, g_sdk.setup, {object, list, size});
    guest_call(c, g_sdk.process, {object});
    take_device_output(reinterpret_cast<const u8*>(list));
    std::lock_guard lock(g.lock);
    ++g.stats.quanta;
}

// ---- the audio devices ---------------------------------------------------------------------------------------------------------------------

namespace {

// The console has one active output: the TV when docked, the built-in speaker in handheld mode. ASSUMPTION: headphones and USB audio
// are not attached, so no other device is listed (the game compares the listed names with AudioBuiltInSpeakerOutput, AudioStereoJackOutput,
// AudioTvOutput and AudioUsbDeviceOutput, main 0x68780 to 0x687f8, strings main 0xc5b95a, 0xc7a8d0 and others).


constexpr size_t kDeviceNameSize = 256;  // sizeof(AudioDeviceName): the sf buffer element size (AudioDeviceImpl::ListAudioDeviceName divides by 256, sdk 0x21a354)

void write_device_name(u64 destination) {
    std::memset(reinterpret_cast<void*>(destination), 0, kDeviceNameSize);
    std::strcpy(reinterpret_cast<char*>(destination), active_device());
}

float volume_of(const char* name) {
    std::lock_guard lock(g.lock);
    const auto it = g.device_volume.find(name);
    return it == g.device_volume.end() ? 1.0f : it->second;
}

void set_float_result(Context& c, float value) {
    std::memset(&c.v[0], 0, sizeof c.v[0]);
    std::memcpy(&c.v[0], &value, sizeof value);
}

// A kernel event that never signals: the console signals these when a device is plugged in or the output changes, and nothing changes
// during a run. The client closes the handle it is given.
u32 never_signalled_event(u64 out_handle) {
    const u32 handle = handle_create(std::make_shared<KEvent>());
    if (handle == 0) return result::kOutOfHandles;
    *reinterpret_cast<u32*>(out_handle) = handle;
    return result::kSuccess;
}

}  // namespace

// nn::audio::server::detail: the device layer under AudioDeviceImpl (sdk 0x21a24c): stubs in the SDK (sdk 0x21a840 to 0x21a900), here a
// console with one active output. List: (names, capacity, session) -> count; the others as their names say.
TTYD_NATIVE(_ZN2nn5audio6server6detail19ListAudioDeviceNameEPNS0_15AudioDeviceNameEij) {
    if (static_cast<s32>(arg32(c, 1)) < 1) return set_result(c, 0);
    write_device_name(arg(c, 0));
    set_result(c, 1);
}

TTYD_NATIVE(_ZN2nn5audio6server6detail25ListAudioOutputDeviceNameEPNS0_15AudioDeviceNameEij) {
    if (static_cast<s32>(arg32(c, 1)) < 1) return set_result(c, 0);
    write_device_name(arg(c, 0));
    set_result(c, 1);
}

TTYD_NATIVE(_ZN2nn5audio6server6detail24GetActiveAudioDeviceNameEPNS0_15AudioDeviceNameEj) { write_device_name(arg(c, 0)); }
TTYD_NATIVE(_ZN2nn5audio6server6detail30GetActiveAudioOutputDeviceNameEPNS0_15AudioDeviceNameEj) { write_device_name(arg(c, 0)); }

// SetAudioDeviceOutputVolume(name, volume, aruid, session) and GetAudioDeviceOutputVolume(name, aruid, session): a volume per device, 1.0 to start.
TTYD_NATIVE(_ZN2nn5audio6server6detail26SetAudioDeviceOutputVolumeEPKNS0_15AudioDeviceNameEfRKNS_6applet20AppletResourceUserIdEj) {
    const float volume = arg_f32(c, 0);
    std::lock_guard lock(g.lock);
    g.device_volume[reinterpret_cast<const char*>(arg(c, 0))] = volume;
}

TTYD_NATIVE(_ZN2nn5audio6server6detail26GetAudioDeviceOutputVolumeEPKNS0_15AudioDeviceNameERKNS_6applet20AppletResourceUserIdEj) {
    set_float_result(c, volume_of(reinterpret_cast<const char*>(arg(c, 0))));
}

// The master volume of the system's setting for a device: full.
TTYD_NATIVE(_ZN2nn5audio6server6detail33GetAudioSystemMasterVolumeSettingEPKNS0_15AudioDeviceNameE) { set_float_result(c, 1.0f); }

// The active channel count of the output. The SDK folds the game's six channels down to it (take_device_output).
TTYD_NATIVE(_ZN2nn5audio6server6detail21GetActiveChannelCountEv) { set_result(c, kActiveChannels); }

TTYD_NATIVE(_ZN2nn5audio6server6detail27QueryAudioDeviceSystemEventEPjRKNS_6applet20AppletResourceUserIdE) { set_result(c, never_signalled_event(arg(c, 0))); }
TTYD_NATIVE(_ZN2nn5audio6server6detail38QueryAudioDeviceInputNotificationEventEPjRKNS_6applet20AppletResourceUserIdE) { set_result(c, never_signalled_event(arg(c, 0))); }
TTYD_NATIVE(_ZN2nn5audio6server6detail39QueryAudioDeviceOutputNotificationEventEPjRKNS_6applet20AppletResourceUserIdE) { set_result(c, never_signalled_event(arg(c, 0))); }

// ---- AudioOut ---------------------------------------------------------------------------------------------------------------------------------

namespace ttyd {
namespace {

// The SDK's AudioOut object (the layout its accessors read, sdk 0x1e1610 to 0x1e1630, 0x1e1580, 0x1e1600): +0 sample rate, +4 channel
// count, +8 sample format, +12 state (0 started, 1 stopped), +16 the device name. AudioOutBuffer: +8 data, +16 buffer size, +24 data size
// (sdk 0x1c7f40 to 0x1c7f70); the SDK's own pure accessors read them and stay translated. AudioOutParameter: +0 sample rate,
// +4 channel count (u16), both 0 for "the device's".
constexpr u32 kDefaultRate = 48000, kDefaultChannels = 2, kSampleFormatPcm16 = 2;
constexpr u32 kStateStarted = 0, kStateStopped = 1;

State::Out* out_of(u64 address) {
    const auto it = g.outs.find(address);
    return it == g.outs.end() ? nullptr : &it->second;
}

u32 open_audio_out(Context& c, u64 audio_out, u64 event, u64 parameter) {
    u32 rate = *reinterpret_cast<const u32*>(parameter);
    u32 channels = *reinterpret_cast<const u16*>(parameter + 4);
    if (rate == 0) rate = kDefaultRate;
    if (channels == 0) channels = kDefaultChannels;
    u8* object = reinterpret_cast<u8*>(audio_out);
    std::memset(object, 0, 16 + 1);
    *reinterpret_cast<u32*>(object) = rate;
    *reinterpret_cast<u32*>(object + 4) = channels;
    *reinterpret_cast<u32*>(object + 8) = kSampleFormatPcm16;
    *reinterpret_cast<u32*>(object + 12) = kStateStopped;
    object[16] = 0;  // the default device's name is the empty string (OpenDefaultAudioOut passes the string at sdk 0xab0757, which is empty)
    State::Out out;
    if (event) {
        const u32 result = static_cast<u32>(guest_call(c, g_sdk.create_system_event, {event, 1 /* AutoClear */, 1 /* interprocess */}));
        if (result) return result;
        const auto handle = static_cast<u32>(guest_call(c, g_sdk.event_handle, {event}));
        const auto object = handle_get(handle);
        if (!object || object->type != KObject::Type::Event) return result::kInvalidHandle;
        out.event = std::static_pointer_cast<KEvent>(object);
    }
    std::lock_guard lock(g.lock);
    if (!g.playback.joinable()) g.playback = std::jthread(play_audio_out);
    out.rate = rate;
    out.channels = channels;
    out.fifo.assign(static_cast<size_t>(rate / 5) * channels, 0);  // 200 ms: forty quanta of the renderer
    out.last_tick = guest_cntpct();
    out.id = g.out_opened + 1;
    g.outs[audio_out] = std::move(out);
    ++g.out_opened;
    return 0;
}

}  // namespace
}  // namespace ttyd

// OpenDefaultAudioOut with and without the event (sdk 0x1e10c0, 0x1e0e80): the default device, PCM16, stereo at 48 kHz unless the
// parameter says otherwise (ASSUMPTION: the console's audout offers 48 kHz and 1, 2 or 6 channels; the game asks for what it plays).
TTYD_NATIVE(_ZN2nn5audio19OpenDefaultAudioOutEPNS0_8AudioOutEPNS_2os11SystemEventERKNS0_17AudioOutParameterE) {
    set_result(c, open_audio_out(c, arg(c, 0), arg(c, 1), arg(c, 2)));
}

TTYD_NATIVE(_ZN2nn5audio19OpenDefaultAudioOutEPNS0_8AudioOutERKNS0_17AudioOutParameterE) {
    set_result(c, open_audio_out(c, arg(c, 0), 0, arg(c, 1)));
}

TTYD_NATIVE(_ZN2nn5audio13CloseAudioOutEPNS0_8AudioOutE) {
    std::lock_guard lock(g.lock);
    const auto it = g.outs.find(arg(c, 0));
    if (it != g.outs.end()) {
        g.stats.audio_out_frames += it->second.played_frames;
        g.outs.erase(it);
    }
}

TTYD_NATIVE(_ZN2nn5audio13StartAudioOutEPNS0_8AudioOutE) {
    const u64 audio_out = arg(c, 0);
    audio_out_pump();
    std::lock_guard lock(g.lock);
    if (State::Out* out = out_of(audio_out)) {
        out->started = true;
        g.changed.notify_all();
        out->last_tick = guest_cntpct();
        *reinterpret_cast<u32*>(audio_out + 12) = kStateStarted;
    }
    set_result(c, 0);
}

// StopAudioOut: what was not played comes back released, in order (ASSUMPTION: the console's audout releases the appended buffers when
// the output stops, as the SDK describes).
TTYD_NATIVE(_ZN2nn5audio12StopAudioOutEPNS0_8AudioOutE) {
    const u64 audio_out = arg(c, 0);
    audio_out_pump();
    std::shared_ptr<KEvent> event;
    u32 releases = 0;
    {
        std::lock_guard lock(g.lock);
        if (State::Out* out = out_of(audio_out)) {
            out->started = false;
            while (!out->queue.empty()) {
                out->released.push_back(out->queue.front().buffer);
                out->queue.pop_front();
                ++releases;
            }
            event = out->event;
            *reinterpret_cast<u32*>(audio_out + 12) = kStateStopped;
        }
    }
    if (event && releases) event_signal(*event);
    set_result(c, 0);
}

TTYD_NATIVE(_ZN2nn5audio20AppendAudioOutBufferEPNS0_8AudioOutEPNS0_14AudioOutBufferE) {
    const u64 audio_out = arg(c, 0), buffer = arg(c, 1);
    audio_out_pump();
    std::lock_guard lock(g.lock);
    State::Out* out = out_of(audio_out);
    if (!out || buffer == 0) return;
    const u64 data_size = *reinterpret_cast<const u64*>(buffer + 24);
    const u32 sample_bytes = 2;  // PCM16, the only format an AudioOut here has
    State::OutBuffer entry;
    entry.buffer = buffer;
    entry.data = *reinterpret_cast<const u64*>(buffer + 8);
    entry.frames = data_size / (static_cast<u64>(out->channels) * sample_bytes);
    if (out->queue.empty()) out->last_tick = guest_cntpct();  // a buffer appended to an idle output starts playing now
    out->queue.push_back(entry);
    ++g.out_appended;
    g.changed.notify_all();
}

TTYD_NATIVE(_ZN2nn5audio25GetReleasedAudioOutBufferEPNS0_8AudioOutE) {
    audio_out_pump();
    std::lock_guard lock(g.lock);
    State::Out* out = out_of(arg(c, 0));
    if (!out || out->released.empty()) return set_result(c, 0);
    const u64 buffer = out->released.front();
    out->released.pop_front();
    ++g.stats.audio_out_released;
    set_result(c, buffer);
}

TTYD_NATIVE(_ZN2nn5audio16GetAudioOutStateEPKNS0_8AudioOutE) {
    std::lock_guard lock(g.lock);
    const State::Out* out = out_of(arg(c, 0));
    set_result(c, out && out->started ? kStateStarted : kStateStopped);
}

// The buffers the device still has to play. Released ones that were not fetched yet do not count: with none left the game takes a released buffer and appends silence (main 0x62f34 to 0x62fa8).
TTYD_NATIVE(_ZN2nn5audio22GetAudioOutBufferCountEPKNS0_8AudioOutE) {
    audio_out_pump();
    std::lock_guard lock(g.lock);
    const State::Out* out = out_of(arg(c, 0));
    set_result(c, out ? out->queue.size() : 0);
}

TTYD_NATIVE(_ZN2nn5audio28GetAudioOutPlayedSampleCountEPKNS0_8AudioOutE) {
    audio_out_pump();
    std::lock_guard lock(g.lock);
    const State::Out* out = out_of(arg(c, 0));
    set_result(c, out ? out->played_frames : 0);
}

TTYD_NATIVE(_ZN2nn5audio17SetAudioOutVolumeEPNS0_8AudioOutEf) {
    const float volume = arg_f32(c, 0);
    std::lock_guard lock(g.lock);
    if (State::Out* out = out_of(arg(c, 0))) out->volume = volume;
}

TTYD_NATIVE(_ZN2nn5audio17GetAudioOutVolumeEPKNS0_8AudioOutE) {
    std::lock_guard lock(g.lock);
    const State::Out* out = out_of(arg(c, 0));
    set_float_result(c, out ? out->volume : 1.0f);
}

// ---- start and report --------------------------------------------------------------------------------------------------------------------

namespace ttyd {

void audio_start(const AudioOptions& options) {
    g.options = options;
    g.busy_us.reserve(kQuantumSamples);
    g.scratch_output.reserve(kMaxOutputSamples);
    g.last_output.reserve(std::max<size_t>(kMaxOutputSamples, 48000 / 5 * 6));
    g.stats = AudioStats{};
    g.stats.output_hash = 0xcbf29ce484222325ull;
    const GuestTables* tables = tables_installed();
    for (size_t i = 0; tables && i < tables->module_count; ++i)
        if (std::strcmp(tables->modules[i].name, "sdk") == 0) g_sdk.base = tables->modules[i].base;
    g_sdk.manager_by_dfc = required("_ZN2nn5audio31CreateAudioRendererManagerByDfcEv");
    g_sdk.manager_get_instance = required("_ZN2nn5audio6server24AudioRenderSystemManager11GetInstanceEv");
    g_sdk.manager_add = required("_ZN2nn5audio6server24AudioRenderSystemManager3AddERNS1_17AudioRenderSystemE");
    g_sdk.manager_remove = required("_ZN2nn5audio6server24AudioRenderSystemManager6RemoveERNS1_17AudioRenderSystemE");
    g_sdk.thread_function = required("_ZN2nn5audio6server24AudioRenderSystemManager14ThreadFunctionEPv");
    g_sdk.system_sample_count = required("_ZNK2nn5audio6server17AudioRenderSystem14GetSampleCountEv");
    g_sdk.system_sample_rate = required("_ZNK2nn5audio6server17AudioRenderSystem13GetSampleRateEv");
    g_sdk.system_execution_mode = required("_ZNK2nn5audio6server17AudioRenderSystem16GetExecutionModeEv");
    g_sdk.add_observer = required("_ZN2nn5audio3dsp20DspExceptionNotifier11AddObserverEPFvPvES3_");
    g_sdk.dsp_start = required("_ZN2nn5audio3dsp5StartEv");
    g_sdk.create_thread = required("_ZN2nn2os12CreateThreadEPNS0_10ThreadTypeEPFvPvES3_S3_mi");
    g_sdk.set_thread_name = required("_ZN2nn2os20SetThreadNamePointerEPNS0_10ThreadTypeEPKc");
    g_sdk.set_thread_core_mask = required("_ZN2nn2os17SetThreadCoreMaskEPNS0_10ThreadTypeEim");
    g_sdk.start_thread = required("_ZN2nn2os11StartThreadEPNS0_10ThreadTypeE");
    g_sdk.setup = required("_ZN2nn5audio3dsp20CommandListProcessor5SetupEPKvm");
    g_sdk.process = required("_ZN2nn5audio3dsp20CommandListProcessor7ProcessEv");
    g_sdk.set_process_time_max = required("_ZN2nn5audio3dsp20CommandListProcessor17SetProcessTimeMaxEj");
    g_sdk.event_handle = required("_ZN2nn2os30GetReadableHandleOfSystemEventEPKNS0_15SystemEventTypeE");
    g_sdk.create_system_event = required("_ZN2nn2os17CreateSystemEventEPNS0_15SystemEventTypeENS0_14EventClearModeEb");
    g_sdk.sample_byte_size = required("_ZN2nn5audio17GetSampleByteSizeENS0_12SampleFormatE");
    g_sdk.wait_site = required("_ZN2nn5audio3dsp4WaitEv");
    runtime_entry_set(kEntryAudioThread, audio_thread_entry, "audio: renderer thread entry");
}

void audio_set_output(AudioOutputFunction function, void* user) {
    std::lock_guard lock(g_output_sink.lock);
    g_output_sink.user = user;
    g_output_sink.function = function;
}

AudioStats audio_stats() {
    std::lock_guard lock(g.lock);
    AudioStats copy = g.stats;
    copy.systems_started = g.systems_started;
    copy.systems_registered = g.systems.size();
    for (const auto& [address, out] : g.outs) copy.audio_out_frames += out.played_frames;
    return copy;
}

AudioOutPosition audio_out_position(u64 address) {
    std::lock_guard lock(g.lock);
    const State::Out* out = out_of(address);
    if (!out) return {};
    return {out->id, out->played_frames, out->rate, out->started, !out->queue.empty()};
}

std::vector<s16> audio_last_output() {
    std::lock_guard lock(g.lock);
    return g.last_output;
}

void audio_collect_output(bool on) {
    std::lock_guard lock(g.lock);
    g.collect = on;
    if (!on) g.collected.clear();
}

std::vector<s16> audio_collected_output() {
    std::lock_guard lock(g.lock);
    return g.collected;
}

void audio_report(JsonWriter& json) {
    std::vector<u32> busy;
    AudioStats stats;
    std::string wav_path;
    u64 out_opened, out_appended, out_mixed, out_dropped, out_mismatches, downmix_lists, resyncs, systems_started;
    u32 busy_max;
    u64 quantum;
    bool truncated;
    char device[64];
    {
        std::lock_guard lock(g.lock);
        busy = g.busy_us;
        stats = g.stats;
        out_opened = g.out_opened;
        out_appended = g.out_appended;
        out_mixed = g.out_frames_mixed;
        out_dropped = g.out_frames_dropped;
        out_mismatches = g.out_rate_mismatches;
        downmix_lists = g.downmix_lists;
        resyncs = g.resyncs;
        systems_started = g.systems_started;
        busy_max = g.busy_max_us;
        quantum = quantum_ticks_locked();
        truncated = g.wav_truncated;
        std::memcpy(device, g.device_name, sizeof device);
        for (const auto& [address, out] : g.outs) stats.audio_out_frames += out.played_frames;
        if (g.options.capture_full && !g.wav.empty() && g.wav_channels != 0) {
            wav_path = display(g.options.capture_dir / "audio.wav");
            try {
                std::vector<u8> file(44 + g.wav.size() * 2);
                auto put32 = [&](size_t at, u32 v) { std::memcpy(&file[at], &v, 4); };
                auto put16 = [&](size_t at, u16 v) { std::memcpy(&file[at], &v, 2); };
                std::memcpy(&file[0], "RIFF", 4);
                put32(4, static_cast<u32>(36 + g.wav.size() * 2));
                std::memcpy(&file[8], "WAVEfmt ", 8);
                put32(16, 16);
                put16(20, 1);  // PCM
                put16(22, static_cast<u16>(g.wav_channels));
                put32(24, g.wav_rate);
                put32(28, g.wav_rate * g.wav_channels * 2);
                put16(32, static_cast<u16>(g.wav_channels * 2));
                put16(34, 16);
                std::memcpy(&file[36], "data", 4);
                put32(40, static_cast<u32>(g.wav.size() * 2));
                std::memcpy(&file[44], g.wav.data(), g.wav.size() * 2);
                write_file(g.options.capture_dir / "audio.wav", file);
            } catch (const std::exception&) {
                wav_path.clear();
            }
        }
    }
    std::sort(busy.begin(), busy.end());
    const auto percentile = [&](double p) -> u32 { return busy.empty() ? 0 : busy[std::min(busy.size() - 1, static_cast<size_t>(p * static_cast<double>(busy.size())))]; };
    json.key("audio").begin_object();
    json.field("driver", "the SDK's AudioRenderSystemManager loop (ThreadFunction, sdk 0x2077ec) on an nn::os thread, paced by dsp::Wait; dsp::SendCommandBuffer runs the SDK's CommandListProcessor");
    json.field("systems_started", systems_started).field("quantum_ms", static_cast<double>(quantum) * 1000.0 / static_cast<double>(kTicksPerSecond));
    json.field("quanta_rendered", stats.quanta).field("late_quanta", stats.late_quanta).field("clock_resyncs", resyncs);
    json.key("busy_us_per_quantum").begin_object().field("median", percentile(0.5)).field("p99", percentile(0.99)).field("max", busy_max).field("samples", busy.size()).end_object();
    json.field("peak_voices_playing", stats.peak_voices).field("peak_sample", stats.peak_sample);
    json.field("output_hash", std::format("{:016x}", stats.output_hash)).field("output_frames", stats.output_frames);
    json.field("output_channels", stats.channels).field("output_rate", stats.rate).field("device_sink_name", std::string(device));
    json.field("command_lists_with_downmix", downmix_lists);
    if (wav_path.empty()) json.key("wav").null();
    else json.field("wav", wav_path).field("wav_truncated", truncated);
    json.key("audio_out").begin_object().field("opened", out_opened).field("buffers_appended", out_appended).field("buffers_released", stats.audio_out_released).field("frames_played", stats.audio_out_frames).field("frames_mixed", out_mixed).field("frames_dropped", out_dropped).field("rate_mismatches", out_mismatches).end_object();
    json.end_object();
}

}  // namespace ttyd
