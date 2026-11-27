// The NVN device: nvnDeviceInitialize and Finalize, the device queries (nvnDeviceGetInteger) and the GPU clock.
//
// Storage (the game's NVNdevice, 0x3000 bytes, nn::gfx puts it at +8 of its own device object, main 0x2072dc): +0 the window origin
// mode and +4 the depth mode, which the driver's own pure functions read and write (DeviceGetDepthMode and the others in
// nvn_state.cpp's list), and our pointer at +8.

#include <chrono>

#include "graphics/nvn_internal.h"
#include "graphics/nvn_objects.h"

namespace ttyd {

namespace {

NvnDevice* g_device = nullptr;

// The answers of nvnDeviceGetInteger that the driver reads from its device record, which it fills from the GPU service when the device
// starts (sdk 0x463718 copies two of them from the GPU's description). The binary holds the way each answer is used, not its value, so
// a value here is the Switch's GM20B as established for the reason in `why`. The report lists the ones the game asked for.
struct HardwareProperty {
    u32 which;
    s32 value;
    const char* why;
};
constexpr HardwareProperty kHardwareProperties[] = {
    {59, 1, "assumed: the driver answers byte[device+6941] ^ 1 and the game only tests it for non-zero (bit 4 of its feature mask, main 0x203f54)"},
};
struct InfoRecord {
    std::atomic<u64> calls{0};
    s32 value = 0;
    const char* source = "";
};
constexpr u32 kInfoCases = 100;
InfoRecord g_info[kInfoCases];  // what nvnDeviceGetInteger answered, by case: the report lists them

// The static answers: the helper at sdk 0x442660 maps a case to a limit of the driver (14 uniform buffers per stage, 256-byte alignments, and so
// on). `which` 2 to 104 index a byte table (sdk 0xb33de8, 103 bytes): the byte times 4 is the offset of one of 23 blocks of code, each loading one
// constant (sdk 0x442690 to 0x442740, 8 bytes a block); byte 45 is the 14 loaded before the jump, byte 47 the `ret` that answers "none".
constexpr u8 kStaticIndex[103] = {
    45, 14, 6,  12, 0,  2,  0,  4,  0,  2,  2,  2,  0,  4,  4,  6,  6,  2,  12, 28, 6,  47, 47, 8,  30, 0,  18, 20, 32, 18, 10, 10, 10, 12, 34, 8,  0,  8,  47, 47, 47, 22, 36, 38, 47, 47, 47,
    47, 47, 12, 12, 2,  4,  47, 4,  24, 47, 47, 2,  47, 47, 47, 47, 47, 47, 47, 47, 16, 40, 16, 47, 47, 47, 47, 47, 0,  20, 4,  8,  14, 14, 6,  26, 22, 8,  47, 2,  42, 47, 8,  26, 8,  24, 4,
    10, 16, 4,  6,  0,  10, 10, 6,  44};
constexpr s32 kStaticBlocks[23] = {16, 4, 32, 256, 4096, 65535, 8, 65536, 1, 1536, 1024, 262144, 128, 16384, 512, 131072, 64, 1048576, 15, 2048, 5, 2, 16383};

// The value the helper gives `which`, or none.
bool static_info(u32 which, s32& value) {
    if (which < 2 || which > 104) return false;
    const u32 index = kStaticIndex[which - 2];
    if (index == 47) return false;
    value = index == 45 ? 14 : kStaticBlocks[index / 2];
    return true;
}

// The cases of DeviceGetInteger's jump table that answer with the helper's value (jump table byte 50, sdk 0x454664).
bool answers_from_static_table(u32 which) {
    return (which >= 2 && which <= 22) || (which >= 25 && which <= 39) || which == 44 || (which >= 51 && which <= 54) || which == 57 || which == 60 ||
           (which >= 69 && which <= 71) || (which >= 77 && which <= 79) || (which >= 80 && which <= 86) || which == 88 || which == 89 || (which >= 91 && which <= 97);
}


}  // namespace

NvnDevice* nvn_device() { return g_device; }

}  // namespace ttyd

using namespace ttyd;

// bool nvnDeviceInitialize(NVNdevice* device, const NVNdeviceBuilder* builder)
// The driver's own start (sdk 0x454500) takes the builder's flags, brings up the GPU through nvgpu and returns whether that worked. Here
// there is no GPU to bring up: the device records the builder's flags and the first words of the storage start at their defaults, as the
// driver leaves them (sdk 0x454474 clears the first 8 bytes).
NVN_FN(DeviceInitialize) {
    const u64 storage = arg(c, 0), builder = arg(c, 1);
    if (g_device) nvn_unsupported(c, __func__, "a second device: the game makes one");
    const u32 flags = static_cast<u32>(nvn_driver_value(c, "DeviceBuilderGetFlags", {builder}));
    auto* device = new NvnDevice();
    device->flags = flags;
    nvn_register_object(*device, storage);
    std::memset(reinterpret_cast<void*>(storage), 0, 8);
    nvn_set_object(storage, device, 8);
    nvn_fill_gpu_record(storage);
    g_device = device;
    set_result(c, 1);
}

// void nvnDeviceGetInteger(const NVNdevice* device, NVNdeviceInfo which, int* out)
// The driver's answer (sdk 0x454550, a jump table of 99 cases at sdk 0xb34310, reached through the thunk at 0x44f4e0): the value for
// `which` is a constant, 0, 1, or a field the driver filled in from the GPU service at start-up. Every case is listed below with its
// source; `which` above 98 is 0 (the table's default, and the driver's debug override, which is 0 on a retail console). A case that
// is a hardware field takes its value from kHardwareProperties (see there for how each was established), or from the GPU record.
NVN_FN(DeviceGetInteger) {
    const NvnDevice* device = nvn_object_at<NvnDevice>(arg(c, 0), 8);
    const u32 which = arg32(c, 1);
    s32* out = arg_ptr<s32>(c, 2);
    s32 value = 0;
    const char* source = "table default: 0";
    switch (which) {
        case 0: value = 55; source = "driver constant (movz w0, #55)"; break;  // API major version, loaded before the jump
        case 1: value = 15; source = "driver constant (movz w0, #15)"; break;  // API minor version
        case 23: value = static_cast<s32>(device->warps_per_sm); source = "GPU record +180 (assumed: warps per multiprocessor)"; break;
        case 24: value = static_cast<s32>(device->sm_count * device->warps_per_sm); source = "GPU record +172 * +180 (assumed)"; break;
        case 40: case 41: case 42: case 46: case 47: case 50: case 66: case 67: case 68:
        case 72: case 73: case 74: case 75: case 76: case 87:
            value = 1;  // constant 1 (movz w0, #1): capabilities every Switch driver has
            source = "driver constant 1";
            break;
        case 48: value = 16; source = "driver constant (movz w0, #16)"; break;
        case 49: value = 5; source = "driver constant (movz w0, #5)"; break;
        case 55: value = static_cast<s32>(device->sm_count); source = "GPU record +172 (assumed: multiprocessors)"; break;
        default:
            if (which > 98) break;
            if (answers_from_static_table(which)) {
                if (static_info(which, value)) source = "driver static table (sdk 0xb33de8)";
                else source = "driver static table: none, 0";
                break;
            }
            bool known = false;
            for (const HardwareProperty& property : kHardwareProperties)
                if (property.which == which) {
                    value = property.value;
                    source = property.why;
                    known = true;
                }
            if (!known && (which == 43 || which == 45 || which == 56 || which == 58 || (which >= 61 && which <= 65) || which == 98)) {
                static thread_local char text[96];
                std::snprintf(text, sizeof text, "DeviceGetInteger(which=%u): a hardware property with no value yet", which);
                nvn_unsupported(c, __func__, text);
            }
            break;  // the remaining cases (90, and anything above 98) answer 0
    }
    if (which < kInfoCases) {
        g_info[which].calls.fetch_add(1, std::memory_order_relaxed);
        g_info[which].value = value;
        g_info[which].source = source;
    }
    *out = value;
}

// uint64_t nvnDeviceGetCurrentTimestampInNanoseconds(const NVNdevice*): the GPU's clock now. The driver reads the GPU's timer and converts
// it with the ratio at +120/+124 of the device (sdk 0x44f470); here the timer is the virtual GPU clock, already in nanoseconds.
NVN_FN(DeviceGetCurrentTimestampInNanoseconds) { set_result(c, nvn_gpu_time_ns()); }


// void nvnDeviceRegisterFastClearColor(NVNdevice*, const float* color, NVNformat), the Colori and Colorui forms (integer colours), and
// RegisterFastClearDepth(NVNdevice*, float depth): the driver tells the GPU's compression hardware which clear values to keep fast
// (sdk 0x477240 turns the colour into the hardware's own words per format). That only tunes compression, which has no effect on a
// capture; the registrations are kept for step 4 (the report counts them).
NVN_FN(DeviceRegisterFastClearColor) { ++nvn_device()->fast_clears; }
NVN_FN(DeviceRegisterFastClearColori) { ++nvn_device()->fast_clears; }
NVN_FN(DeviceRegisterFastClearColorui) { ++nvn_device()->fast_clears; }
NVN_FN(DeviceRegisterFastClearDepth) { ++nvn_device()->fast_clears; }
// void nvnDeviceFinalize(NVNdevice*)
NVN_FN(DeviceFinalize) {
    const u64 storage = arg(c, 0);
    NvnDevice* device = nvn_object_at<NvnDevice>(storage, 8);
    if (device != g_device) nvn_unsupported(c, __func__, "a device the game never initialized");
    nvn_unregister_object(*device);
    g_device = nullptr;
    nvn_set_object<NvnDevice>(storage, nullptr, 8);
    delete device;
}

namespace ttyd {
void nvn_link_device() {}
}  // namespace ttyd

namespace ttyd {

void nvn_device_report(JsonWriter& json) {
    json.key("device").begin_object();
    if (const NvnDevice* device = g_device) json.field("flags", device->flags).field("fast_clear_registrations", device->fast_clears.load());
    json.key("api_version").begin_object().field("major", 55).field("minor", 15).field("evidence", "nvnDeviceGetInteger cases 0 and 1: the driver loads 55 (movz w0, #55, sdk 0x454594) before its jump table and answers 15 in case 1 (sdk 0x4545b0)").end_object();
    json.key("queries_answered").begin_array();
    for (u32 which = 0; which < kInfoCases; ++which) {
        const u64 calls = g_info[which].calls.load(std::memory_order_relaxed);
        if (calls == 0) continue;
        json.begin_object().field("which", which).field("calls", calls).field("value", g_info[which].value).field("source", g_info[which].source).end_object();
    }
    json.end_array();
    nvn_gpu_record_report(json);
    json.end_object();
}

}  // namespace ttyd
