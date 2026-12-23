// nn::hid: controllers (npad) and vibration. One controller is connected, matching the platform mode (platform_config.h):
// a Pro Controller as npad No1 when docked, the Joy-Cons attached to the console as npad Handheld in handheld mode. No button is
// pressed and the sticks are centred; step 5 sets the values (NpadValues, platform_state.h) from SDL3 and an input script.
//
// Native because the SDK reads the controller state from a shared-memory page the hid service maps for the application
// (nn::hid::detail::SharedMemoryAccessor::Activate, sdk 0x497d94, after InitializeNpad's IPC) and configures the service through
// IHidServer proxies (sdk 0x4b0bf0): InitializeNpad, SetSupportedNpadIdType, SetSupportedNpadStyleSet, SetNpadJoyHoldType,
// InitializeVibrationDevice, GetVibrationDeviceInfo and detail::SendVibrationValues reach the service; GetNpadStyleSet and
// GetNpadState read the page. Everything else (VibrationNode, VibrationPlayer and the rest, and GetVibrationDeviceHandles with its
// handle encoding, sdk 0x4a6e20) is pure SDK code and stays translated. Play polls the requested vibration alongside controller input.
//
// Layouts (evidence: the game's polling function main 0x3119ec reads them, the SDK checks the ids at sdk 0x49ee80):
//   NpadIdType        u32: No1..No8 = 0..7, Other = 0x10, Handheld = 0x20
//   NpadStyleSet      u32 flags: FullKey bit 0, Handheld bit 1, JoyDual bit 2, JoyLeft bit 3, JoyRight bit 4
//   NpadFullKeyState / NpadHandheldState / NpadJoyDualState   (one layout, 40 bytes)
//       s64 samplingNumber; u64 buttons; s32 stickL.x, stickL.y; s32 stickR.x, stickR.y; u32 attributes; 4 bytes padding
//   attributes        IsConnected bit 0, IsWired 1, IsLeftConnected 2, IsLeftWired 3, IsRightConnected 4, IsRightWired 5
//   VibrationDeviceInfo { s32 deviceType (LinearResonantActuator 1); s32 position (Left 1, Right 2) }
//   VibrationDeviceHandle u32: the right device has bit 16 set (sdk 0x4a6e20 builds both)
//   VibrationValue    { f32 amplitudeLow, frequencyLow, amplitudeHigh, frequencyHigh }

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>
#include <utility>

#include "system/bindings.h"
#include "system/native.h"
#include "system/platform_config.h"
#include "system/platform_state.h"

namespace ttyd {

u64 guest_cntpct();  // cpu/runtime.cpp: CNTPCT_EL0, 19.2 MHz from the host clock

namespace {

// The sampling number. On the console the HID service takes a new sample of every controller once per sampling period, and a state's
// number is the count of samples taken so far, so two reads inside one period see the same number and a read after n periods sees
// n more. Here the clock is the guest's own (CNTPCT_EL0, 19.2 MHz) and counting starts when the application calls InitializeNpad.
// ASSUMPTION: the period is 5 ms. No input sampling period is in the binary: the only period the SDK's hid code carries is the
// vibration sample interval, nn::hid::VibrationNode::DefaultVibrationSampleInterval = 5,000,000 ns (sdk 0xb3a7a8, a TimeSpan), and the
// vibration and input paths share the HID service's tick. The game never reads the number (its polling function, main 0x3119ec, takes
// the buttons and sticks and ignores the first field), so nothing depends on this value; it only has to move with time.
constexpr u64 kSamplePeriodTicks = 19'200'000ull * 5 / 1000;  // 5 ms of CNTPCT ticks = 96000

constexpr u32 kIdNo1 = 0, kIdHandheld = 0x20;
constexpr u32 kStyleFullKey = 1u << 0, kStyleHandheld = 1u << 1, kStyleJoyDual = 1u << 2;
constexpr u32 kAttrConnected = 1u << 0, kAttrHandheld = 0x3F;  // a handheld's Joy-Cons are attached to the console: connected and wired

struct VibrationValue {
    float amplitude_low, frequency_low, amplitude_high, frequency_high;
};

u16 motor_strength(float amplitude) {
    if (!(amplitude > 0.0f)) return 0;
    return static_cast<u16>(std::min(amplitude, 1.0f) * 65535.0f + 0.5f);
}

// A rotating motor cannot set pitch independently of strength. Approximate the loss of vibration away from each
// Joy-Con resonance (160 and 320 Hz) with a factor of two per octave, then accumulate squared amplitudes.
float band_power(float amplitude, float frequency, float resonance) {
    if (!(amplitude > 0.0f && frequency > 0.0f)) return 0.0f;
    const float weight = std::min(frequency, resonance) / std::max(frequency, resonance);
    const float level = std::min(amplitude, 1.0f) * weight;
    return level * level;
}

struct MotorLevels {
    float low = 0, high = 0;
    NpadRumble::Motors motors() const { return {motor_strength(low), motor_strength(high)}; }
};

struct RumbleWindow {
    NpadRumble::Motors peak;
    float low_power = 0, high_power = 0;
    u32 samples = 0;

    void add(const VibrationValue& value) {
        peak.low = std::max(peak.low, motor_strength(value.amplitude_low));
        peak.high = std::max(peak.high, motor_strength(value.amplitude_high));
        low_power += band_power(value.amplitude_low, value.frequency_low, 160.0f);
        high_power += band_power(value.amplitude_high, value.frequency_high, 320.0f);
        ++samples;
    }
    void add(const RumbleWindow& other) {
        low_power += other.low_power;
        high_power += other.high_power;
        samples += other.samples;
    }

    // The drive for conventional motors: the RMS over both sides and all samples of the window. A shared gain
    // softens strong hits and keeps the balance. It starts at a combined level of 0.4: a gain that also lowers
    // moderate levels takes a held rumble below what a motor needs to keep turning, and the rumble dies away.
    MotorLevels levels() const {
        const float low = std::sqrt(low_power / samples);
        const float high = std::sqrt(high_power / samples);
        constexpr float kSoftFrom = 0.4f;
        const float level = low + high, over = level - kSoftFrom;
        const float gain = over > 0.0f ? (kSoftFrom + over / (1.0f + 3.0f * over)) / level : 1.0f;
        return {low * gain, high * gain};
    }
};

// What the conventional motors were last told. The game changes its values every 5 ms for as long as a rumble
// lasts. A motor cannot follow that, and pads take far fewer commands (SDL's own drivers leave 10 ms between two
// to an Xbox pad over USB and 50 ms over Bluetooth). So a clear rise goes out at once, and everything else is
// averaged for 50 ms, which also carries the motor over the short gaps inside an effect.
struct MotorDrive {
    using Clock = std::chrono::steady_clock;
    static constexpr std::chrono::milliseconds kRiseGap{10}, kHold{50};
    RumbleWindow held;  // since held_at
    MotorLevels sent;
    Clock::time_point held_at{}, sent_at{};

    static bool rises(float now, float before) { return now > before * 1.25f + 0.02f; }

    NpadRumble::Motors take(const RumbleWindow& fresh, Clock::time_point now) {
        held.add(fresh);
        const MotorLevels latest = fresh.levels();
        const bool rise = now - sent_at >= kRiseGap && (rises(latest.low, sent.low) || rises(latest.high, sent.high));
        if (rise || now - held_at >= kHold) {
            const MotorLevels next = rise ? latest : held.levels();
            if (next.motors() != sent.motors()) sent_at = now;
            sent = next;
            held = {};
            held_at = now;
        }
        return sent.motors();
    }
};

struct Hid {
    std::mutex lock;
    bool npad_initialized = false;
    u32 supported_style_set = 0;
    u32 supported_ids[16] = {};
    u32 supported_id_count = 0;
    u32 joy_hold_type = 0;
    NpadValues pending, sample;
    u64 sample_number = 0;
    u64 start_tick = 0;  // CNTPCT when InitializeNpad ran
    std::atomic<u64> state_reads{0}, vibration_devices_initialized{0}, vibration_sends{0}, vibration_values{0};
    VibrationValue vibration[2]{};
    RumbleWindow rumble;  // since the last poll
    MotorDrive drive;
} g_hid;

void sample_rumble() {
    for (const auto& value : g_hid.vibration) g_hid.rumble.add(value);
}

// The style of the controller connected as `id`, 0 when none is.
u32 connected_style(u32 id) {
    if (platform_config().docked) return id == kIdNo1 ? kStyleFullKey : 0;
    return id == kIdHandheld ? kStyleHandheld : 0;
}

bool id_supported(u32 id) {
    for (u32 i = 0; i < g_hid.supported_id_count; ++i)
        if (g_hid.supported_ids[i] == id) return true;
    return false;
}

// The style set the application sees for `id`: what is connected, limited to what it said it supports.
u32 visible_style(u32 id) {
    if (!g_hid.npad_initialized || !id_supported(id)) return 0;
    return connected_style(id) & g_hid.supported_style_set;
}

// Fills one state structure (all three styles share the layout) for the style the caller asked for.
void latch_sample() {
    const u64 number = (guest_cntpct() - g_hid.start_tick) / kSamplePeriodTicks + 1;
    if (number != g_hid.sample_number) {
        g_hid.sample = g_hid.pending;
        g_hid.sample_number = number;
    }
}

void fill_state(u8* out, u32 id, u32 style) {
    std::memset(out, 0, 40);
    std::lock_guard lock(g_hid.lock);
    if (!(visible_style(id) & style)) return;
    latch_sample();
    const u32 attributes = style == kStyleHandheld ? kAttrHandheld : kAttrConnected;
    std::memcpy(out + 0, &g_hid.sample_number, 8);
    std::memcpy(out + 8, &g_hid.sample.buttons, 8);
    std::memcpy(out + 16, g_hid.sample.stick_l, 8);
    std::memcpy(out + 24, g_hid.sample.stick_r, 8);
    std::memcpy(out + 32, &attributes, 4);
    ++g_hid.state_reads;
}

}  // namespace

void hid_set_npad_values(const NpadValues& values) {
    std::lock_guard lock(g_hid.lock);
    if (g_hid.npad_initialized) latch_sample();
    g_hid.pending = values;
}

NpadRumble hid_take_rumble(std::chrono::steady_clock::time_point now) {
    std::lock_guard lock(g_hid.lock);
    if (!g_hid.rumble.samples) sample_rumble();  // the last request stays in effect until the SDK changes it
    const RumbleWindow fresh = std::exchange(g_hid.rumble, {});
    return {fresh.peak, g_hid.drive.take(fresh, now)};  // Switch pads get the original peaks
}

void hid_report(JsonWriter& json) {
    std::lock_guard lock(g_hid.lock);
    json.key("hid").begin_object().field("controller", platform_config().docked ? "Pro Controller as npad No1 (docked)" : "Joy-Cons attached, npad Handheld (handheld)");
    json.field("npad_initialized", g_hid.npad_initialized).field("supported_style_set", g_hid.supported_style_set).field("joy_hold_type", g_hid.joy_hold_type);
    json.key("supported_npad_ids").begin_array();
    for (u32 i = 0; i < g_hid.supported_id_count; ++i) json.value(g_hid.supported_ids[i]);
    json.end_array();
    json.field("state_reads", g_hid.state_reads.load()).field("vibration_devices_initialized", g_hid.vibration_devices_initialized.load());
    json.field("vibration_sends", g_hid.vibration_sends.load()).field("vibration_values_sent", g_hid.vibration_values.load()).end_object();
}

}  // namespace ttyd

using namespace ttyd;

TTYD_NATIVE(_ZN2nn3hid14InitializeNpadEv) {
    (void)c;
    std::lock_guard lock(g_hid.lock);
    if (!g_hid.npad_initialized) g_hid.start_tick = guest_cntpct();
    g_hid.npad_initialized = true;
}

TTYD_NATIVE(_ZN2nn3hid22SetSupportedNpadIdTypeEPKjm) {
    const u32* ids = arg_ptr<const u32>(c, 0);
    const u64 count = std::min<u64>(arg(c, 1), 16);
    std::lock_guard lock(g_hid.lock);
    for (u64 i = 0; i < count; ++i) g_hid.supported_ids[i] = ids[i];
    g_hid.supported_id_count = static_cast<u32>(count);
}

TTYD_NATIVE(_ZN2nn3hid24SetSupportedNpadStyleSetENS_4util10BitFlagSetILi32ENS0_12NpadStyleTagEEE) {
    std::lock_guard lock(g_hid.lock);
    g_hid.supported_style_set = arg32(c, 0);
}

TTYD_NATIVE(_ZN2nn3hid18SetNpadJoyHoldTypeENS0_15NpadJoyHoldTypeE) {
    std::lock_guard lock(g_hid.lock);
    g_hid.joy_hold_type = arg32(c, 0);
}

TTYD_NATIVE(_ZN2nn3hid15GetNpadStyleSetERKj) {
    const u32 id = *arg_ptr<const u32>(c, 0);
    std::lock_guard lock(g_hid.lock);
    set_result(c, visible_style(id));
}

TTYD_NATIVE(_ZN2nn3hid12GetNpadStateEPNS0_16NpadFullKeyStateERKj) { fill_state(arg_ptr<u8>(c, 0), *arg_ptr<const u32>(c, 1), kStyleFullKey); }
TTYD_NATIVE(_ZN2nn3hid12GetNpadStateEPNS0_17NpadHandheldStateERKj) { fill_state(arg_ptr<u8>(c, 0), *arg_ptr<const u32>(c, 1), kStyleHandheld); }
// A JoyDual state would need two Joy-Cons detached; none is connected here, so it is always the empty state.
TTYD_NATIVE(_ZN2nn3hid12GetNpadStateEPNS0_16NpadJoyDualStateERKj) { fill_state(arg_ptr<u8>(c, 0), *arg_ptr<const u32>(c, 1), kStyleJoyDual); }

TTYD_NATIVE(_ZN2nn3hid25InitializeVibrationDeviceERKNS0_21VibrationDeviceHandleE) {
    (void)c;
    ++g_hid.vibration_devices_initialized;
}

TTYD_NATIVE(_ZN2nn3hid22GetVibrationDeviceInfoEPNS0_19VibrationDeviceInfoERKNS0_21VibrationDeviceHandleE) {
    s32* info = arg_ptr<s32>(c, 0);
    const u32 handle = *arg_ptr<const u32>(c, 1);
    info[0] = 1;                            // LinearResonantActuator
    info[1] = (handle & 0x10000) ? 2 : 1;  // the right device carries bit 16
    set_result(c, 0);
}

// nn::hid::detail::SendVibrationValues(const VibrationDeviceHandle*, const VibrationValue*, int count): the SDK's vibration nodes
// flush both frequency bands of each actuator. Apply the whole batch before sampling the pair.
TTYD_NATIVE(_ZN2nn3hid6detail19SendVibrationValuesEPKNS0_21VibrationDeviceHandleEPKNS0_14VibrationValueEi) {
    const auto* handles = arg_ptr<const u32>(c, 0);
    const auto* values = arg_ptr<const VibrationValue>(c, 1);
    const s32 count = static_cast<s32>(arg32(c, 2));
    ++g_hid.vibration_sends;
    if (count > 0) {
        g_hid.vibration_values += static_cast<u64>(count);
        std::lock_guard lock(g_hid.lock);
        // GetVibrationDeviceHandles (sdk 0x4a6e20) packs the device type, npad id and side in successive bytes.
        const u32 left = platform_config().docked ? 3u | (kIdNo1 << 8) : 4u | (kIdHandheld << 8);
        bool updated = false;
        for (s32 i = 0; i < count; ++i) {
            if ((handles[i] & ~0x10000u) != left) continue;
            g_hid.vibration[handles[i] >> 16] = values[i];
            updated = true;
        }
        if (updated) sample_rumble();
    }
    set_result(c, 0);
}
