#pragma once
// What the native bindings keep, for the run report and for step 5's input and settings (DESIGN.txt sections 3 and 11).
// Each family has its own state in its own bind_<family>.cpp; this header names the few entry points other code uses.

#include "common/json.h"
#include "system/platform_config.h"

namespace ttyd {

// nn::oe (bind_oe.cpp): the applet messages. The console sends them when the user or the system changes something; the
// values are AM's AppletMessage numbers (the game's message loop, main 0x3299b0, handles 4 to 31).
enum class OeMessage : u32 { None = 0, ExitRequest = 4, FocusStateChanged = 15, Resume = 16, OperationModeChanged = 30, PerformanceModeChanged = 31 };
void oe_post_message(OeMessage message);  // queues it and wakes a thread waiting in nn::oe::PopNotificationMessage

// nn::hid (bind_hid.cpp): what the one connected controller does. All zero is "nothing pressed, sticks centred" (the run's state).
// buttons are nn::hid::NpadButton bits (A 0, B 1, X 2, Y 3, StickL 4, StickR 5, L 6, R 7, ZL 8, ZR 9, Plus 10, Minus 11, Left 12, Up 13,
// Right 14, Down 15: the game's own mapping, main 0x311b8c); sticks are s32 in -32767..32767.
struct NpadValues {
    u64 buttons = 0;
    s32 stick_l[2] = {0, 0};
    s32 stick_r[2] = {0, 0};
};
void hid_set_npad_values(const NpadValues& values);

// nv:: (bind_nv.cpp): the allocator and the memory the game gave the graphics driver (recorded, never used: NVN is native).
struct GraphicsAllocation {
    bool allocator_set = false;
    u64 allocate = 0, release = 0, reallocate = 0, user_data = 0;  // guest function pointers and the user data
    bool initialized = false;
    u64 memory = 0, memory_size = 0;  // the transfer memory given to nv::InitializeGraphics
};
const GraphicsAllocation& graphics_allocation();

// nn::vi (bind_vi.cpp): the display the game opened, its layer and the native window handle NVN builds its window on.
struct ViState {
    bool initialized = false;
    u64 display = 0, layer = 0, native_window = 0;  // the opaque handles the game holds (0: not yet)
    u32 width = 0, height = 0;                       // the display's size: 1920x1080 docked, 1280x720 handheld
};
const ViState& vi_state();

// The report sections, one per family; platform_report writes all of them under "platform".
void oe_report(JsonWriter& json);
void time_report(JsonWriter& json);
void csrng_report(JsonWriter& json);
void hid_report(JsonWriter& json);
void fs_report(JsonWriter& json);
void account_report(JsonWriter& json);
void nv_report(JsonWriter& json);
void vi_report(JsonWriter& json);
void platform_report(JsonWriter& json);

// Called once before the guest starts (run --headless): opens what the fs binding serves (the RomFS index, the save directory).
void fs_start(const PlatformConfig& config);
// Loads the host time zone data (bind_time.cpp), likewise.
void time_start();

}  // namespace ttyd
