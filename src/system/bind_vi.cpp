// nn::vi: the display, its layer and the native window NVN draws into.
//
// The console's nn::vi talks to the display service (IPC, never emulated). The game makes four calls (main imports exactly these,
// knowledge/symbols.tsv): Initialize, OpenDefaultDisplay, CreateLayer(layer, display) and GetNativeWindow(window, layer), in that
// order, from its platform set-up (main 0x30a0bc), and passes the results on to NVN (the window builder takes the native window).
// It never looks inside a Display, a Layer or the window handle, so each is a distinct object here with an address of its own.
// All four functions return nn::Result in w0 in the SDK (0 is success). Initialize only notes that it ran (for the report), so its row is
// IntentionallyEmpty (knowledge/platform-bindings.tsv); the other three return objects the game passes on, so they are Implemented.
//
// The display is what the console's display would be: 1920x1080 docked, 1280x720 handheld (platform_config.h); the game's own
// 1600x900 for the layer it asks for is only its default before it reads the mode (main 0x30a154).

#include <atomic>

#include "cpu/stop.h"
#include "system/bindings.h"
#include "system/native.h"
#include "system/platform_config.h"
#include "system/platform_state.h"

namespace ttyd {

namespace {

// Opaque objects the game holds pointers to. Each is a block of its own so the pointers differ and can be told apart in reports.
alignas(16) u8 g_display_object[32];
alignas(16) u8 g_layer_object[32];
alignas(16) u8 g_window_object[32];

ViState g_vi;

}  // namespace

const ViState& vi_state() { return g_vi; }

void vi_report(JsonWriter& json) {
    json.key("vi").begin_object().field("initialized", g_vi.initialized).field("display_opened", g_vi.display != 0).field("layer_created", g_vi.layer != 0);
    json.field("native_window_requested", g_vi.native_window != 0);
    json.field("display_width", g_vi.width).field("display_height", g_vi.height).end_object();
}

}  // namespace ttyd

using namespace ttyd;

TTYD_NATIVE(_ZN2nn2vi10InitializeEv) {
    g_vi.initialized = true;
    set_result(c, 0);
}

// nn::vi::OpenDefaultDisplay(nn::vi::Display** display)
TTYD_NATIVE(_ZN2nn2vi18OpenDefaultDisplayEPPNS0_7DisplayE) {
    g_vi.display = reinterpret_cast<u64>(g_display_object);
    g_vi.width = platform_config().docked ? 1920 : 1280;
    g_vi.height = platform_config().docked ? 1080 : 720;
    *arg_ptr<u64>(c, 0) = g_vi.display;
    set_result(c, 0);
}

// nn::vi::CreateLayer(nn::vi::Layer** layer, nn::vi::Display* display)
TTYD_NATIVE(_ZN2nn2vi11CreateLayerEPPNS0_5LayerEPNS0_7DisplayE) {
    // Not the display the game opened: nothing in the game does this, so the SDK's error result is not guessed at.
    if (arg(c, 1) != g_vi.display) guest_stop(c, StopReason::UnimplementedBinding, c.x[30], arg(c, 1), "nn::vi::CreateLayer on a display the game never opened");
    g_vi.layer = reinterpret_cast<u64>(g_layer_object);
    *arg_ptr<u64>(c, 0) = g_vi.layer;
    set_result(c, 0);
}

// nn::vi::GetNativeWindow(void** window, nn::vi::Layer* layer)
TTYD_NATIVE(_ZN2nn2vi15GetNativeWindowEPPvPNS0_5LayerE) {
    if (arg(c, 1) != g_vi.layer || g_vi.layer == 0) guest_stop(c, StopReason::UnimplementedBinding, c.x[30], arg(c, 1), "nn::vi::GetNativeWindow on a layer the game never created");
    g_vi.native_window = reinterpret_cast<u64>(g_window_object);
    *arg_ptr<u64>(c, 0) = g_vi.native_window;
    set_result(c, 0);
}
