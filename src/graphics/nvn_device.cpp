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
// starts (sdk 0x463718 copies two of them from the GPU's description). The binary holds the way each answer is used, not its value. The values
// here, and those of cases 23, 24 and 55 below, are what a console answered to every case (Super Mario Odyssey's NVN on a Switch):
// https://github.com/open-ead/nnheaders/blob/master/include/nvn/nvn_DeviceConstantsNX.h. The report lists the ones the game asked for.
struct HardwareProperty {
    u32 which;
    s32 value;
    const char* why;
};
constexpr HardwareProperty kHardwareProperties[] = {
    {43, 262144, "measured on a console: the GPU's level 2 cache (device +32, in KiB, sdk 0x4545d0)"},
    {45, 2048, "measured on a console: texture array layers (device +60)"},
    {56, 32, "measured on a console: linear texture stride alignment (device +68)"},
    {58, 65536, "measured on a console: memory pool page size (device +200, which the texture sizes use as the big page)"},
    {59, 1, "measured on a console: reads of unmapped virtual pool pages give zero (byte[device+6941] ^ 1)"},
    {61, 16384, "measured on a console: texture size (device +40)"},
    {62, 134217728, "measured on a console: buffer texture size (device +64)"},
    {63, 2048, "measured on a console: 3D texture size (device +44)"},
    {64, 16384, "measured on a console: cube map size (device +48)"},
    {65, 16384, "measured on a console: rectangle texture size (device +52)"},
};
struct InfoRecord {
    std::atomic<u64> calls{0};
    s32 value = 0;
    const char* source = "";
};
constexpr u32 kInfoCases = 100;
InfoRecord g_info[kInfoCases];  // what nvnDeviceGetInteger answered, by case: the report lists them

// The static answers come from the driver's own helper at sdk 0x442660, bool helper(u32 which, s32* out): it maps a case (w0, 2 to 104) to a
// limit of the driver (14 uniform buffers per stage, 256-byte alignments, and so on), stores it through x1 and returns 1 (0x442744 to 0x44274c),
// or returns 0 and stores nothing for a case it has no limit for (0x442664). It reads only its arguments and its own tables (sdk 0xb33de8), so
// the translated function is called as it is (nvn_driver_call).
constexpr u64 kStaticLimitsHelper = 0x442660;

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
        // The scratch memory scale factors: the minimum, the recommended one and, in case 55, the compute minimum.
        case 23: value = static_cast<s32>(device->sm_count); source = "GPU record +180 (measured on a console: multiprocessors)"; break;
        case 24: value = static_cast<s32>(device->sm_count * device->warps_per_sm); source = "GPU record +172 * +180 (measured on a console)"; break;
        case 40: case 41: case 42: case 46: case 47: case 50: case 66: case 67: case 68:
        case 72: case 73: case 74: case 75: case 76: case 87:
            value = 1;  // constant 1 (movz w0, #1): capabilities every Switch driver has
            source = "driver constant 1";
            break;
        case 48: value = 16; source = "driver constant (movz w0, #16)"; break;
        case 49: value = 5; source = "driver constant (movz w0, #5)"; break;
        case 55: value = static_cast<s32>(device->warps_per_sm); source = "GPU record +172 (measured on a console: warps per multiprocessor)"; break;
        default:
            if (which > 98) break;
            if (answers_from_static_table(which)) {
                s32 limit = 0;
                const bool has_limit = (nvn_driver_call(c, kStaticLimitsHelper, {which, reinterpret_cast<u64>(&limit)}) & 0xff) != 0;
                value = has_limit ? limit : 0;
                source = has_limit ? "the driver's limits helper (sdk 0x442660)" : "the driver's limits helper (sdk 0x442660): no limit for the case, 0";
                break;
            }
            bool known = false;
            for (const HardwareProperty& property : kHardwareProperties)
                if (property.which == which) {
                    value = property.value;
                    source = property.why;
                    known = true;
                }
            if (!known && which == 98) {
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
