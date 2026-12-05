// nn::oe, the application's view of the applet manager (AM) and performance manager (apm): operation and performance mode, focus,
// notification messages, language, volume balance, CPU boost, exit-request sections and the user-inactivity setting.
//
// Every function here is native because the SDK's own code is a thin layer of virtual calls to AM's sf proxies
// (nn::am::GetCommonStateGetter()->..., sdk 0x39bef0 and the rest of 0x39b500..0x39d770), which IPC reaches. The answers come from
// the platform configuration (platform_config.h). The state below is what the console's AM would hold for this application.
//
// The launch messages. nn::oe::InitializeApplet (sdk 0x39b7e0, called by nn::oe::Initialize) waits for AM's FocusStateChanged
// message (15), throwing away any other message that comes first, until GetCurrentFocusState reports InFocus (1); then it acquires
// the foreground rights and calls SetFocusHandlingMode(0). So a console sends exactly this at launch: FocusStateChanged, then the
// application is in focus. Initialize below does the same and consumes it, so the queue is empty when the game's own code starts.
// The game then enables the operation-mode and performance-mode notifications (main 0x3277f0 after GetDesiredLanguage); those
// messages report a change, so none is queued at launch. The game's SYS_Notification thread (main 0x3299b0) blocks in
// PopNotificationMessage until one arrives; the SDK's PopNotificationMessage waits on AM's message event (sdk 0x39bc30), and so
// does the native one.

#include <atomic>
#include <chrono>
#include <deque>
#include <memory>
#include <mutex>

#include "system/bindings.h"
#include "system/kernel.h"
#include "system/native.h"
#include "system/platform_state.h"

namespace ttyd {

u64 guest_cntpct();  // cpu/runtime.cpp: CNTPCT_EL0, 19.2 MHz

namespace {

constexpr u32 kFocusInFocus = 1;  // nn::oe::FocusState: InFocus 1, OutOfFocus 2, Background 3 (the SDK returns AM's byte as it is)
constexpr u32 kOperationHandheld = 0, kOperationConsole = 1;  // AM's operation mode (sdk 0x39bef0 returns the byte)
constexpr u32 kPerformanceNormal = 0, kPerformanceBoost = 1;  // docked runs the GPU and CPU in Boost, handheld in Normal

struct Oe {
    std::mutex lock;
    bool initialized = false;
    std::deque<u32> queue;
    std::shared_ptr<KEvent> event = std::make_shared<KEvent>();  // AM's message event: signalled while the queue is not empty
    u32 focus_state = 0;
    u32 focus_handling_mode = 0;
    bool operation_notification = false, performance_notification = false, resume_notification = false;
    bool user_inactivity_extended = false;
    s32 exit_section_depth = 0;
    float volume_main = 1.0f, volume_sub = 1.0f;  // the expected volume balance an application starts with
    u32 cpu_boost_mode = 0;
    s32 performance_configuration[2] = {-1, -1};  // the last SetPerformanceConfiguration per performance mode
    u64 start_tick = 0;
    u64 messages_popped = 0;
} g_oe;

std::atomic<int> g_mode_override{-1};  // run --operation-mode-at: the console's mode after a live change (-1: the platform's)
bool docked_now() { const int o = g_mode_override.load(); return o >= 0 ? o == static_cast<int>(kOperationConsole) : platform_config().docked; }
u32 operation_mode() { return docked_now() ? kOperationConsole : kOperationHandheld; }
u32 performance_mode() { return docked_now() ? kPerformanceBoost : kPerformanceNormal; }

// AM's queue: operation, performance and resume messages exist only while the application asked for them.
void post_locked(OeMessage message) {
    const u32 value = static_cast<u32>(message);
    if (message == OeMessage::OperationModeChanged && !g_oe.operation_notification) return;
    if (message == OeMessage::PerformanceModeChanged && !g_oe.performance_notification) return;
    if (message == OeMessage::Resume && !g_oe.resume_notification) return;
    g_oe.queue.push_back(value);
    event_signal(*g_oe.event);
}

// The next message, or 0. (Under the oe lock.)
u32 pop_locked() {
    if (g_oe.queue.empty()) return 0;
    const u32 value = g_oe.queue.front();
    g_oe.queue.pop_front();
    if (g_oe.queue.empty()) event_clear(*g_oe.event);
    ++g_oe.messages_popped;
    return value;
}

}  // namespace

void oe_post_message(OeMessage message) {
    std::lock_guard lock(g_oe.lock);
    post_locked(message);
}

void oe_set_operation_mode(bool docked) {
    g_mode_override = static_cast<int>(docked ? kOperationConsole : kOperationHandheld);
    std::lock_guard lock(g_oe.lock);
    post_locked(OeMessage::OperationModeChanged);
}

void oe_report(JsonWriter& json) {
    std::lock_guard lock(g_oe.lock);
    json.key("oe").begin_object().field("initialized", g_oe.initialized);
    json.field("operation_mode", operation_mode() == kOperationConsole ? "console (docked)" : "handheld");
    json.field("performance_mode", performance_mode() == kPerformanceBoost ? "boost" : "normal");
    json.field("focus_state", g_oe.focus_state).field("focus_handling_mode", g_oe.focus_handling_mode);
    json.field("operation_mode_notification", g_oe.operation_notification).field("performance_mode_notification", g_oe.performance_notification);
    json.field("resume_notification", g_oe.resume_notification).field("exit_request_section_depth", g_oe.exit_section_depth);
    json.field("user_inactivity_extended", g_oe.user_inactivity_extended).field("cpu_boost_mode", g_oe.cpu_boost_mode);
    json.field("performance_configuration_normal", g_oe.performance_configuration[0]).field("performance_configuration_boost", g_oe.performance_configuration[1]);
    json.field("expected_volume_main", g_oe.volume_main).field("expected_volume_sub", g_oe.volume_sub);
    json.field("queued_messages", g_oe.queue.size()).field("messages_popped", g_oe.messages_popped).end_object();
}

}  // namespace ttyd

// ---------------------------------------------------------------------------------------------------------------------------

using namespace ttyd;

// nn::oe::Initialize: nn::apm::Initialize, then InitializeApplet as described at the top of this file.
TTYD_NATIVE(_ZN2nn2oe10InitializeEv) {
    (void)c;
    std::lock_guard lock(g_oe.lock);
    if (g_oe.initialized) return;  // the game calls it again after the SDK did (main 0x327810)
    g_oe.initialized = true;
    g_oe.start_tick = guest_cntpct();
    post_locked(OeMessage::FocusStateChanged);  // AM tells the application it is in focus
    while (pop_locked() != static_cast<u32>(OeMessage::FocusStateChanged)) {}  // InitializeApplet's loop
    g_oe.focus_state = kFocusInFocus;
    g_oe.focus_handling_mode = 0;  // SetFocusHandlingMode(0) at the end of InitializeApplet
}

TTYD_NATIVE(_ZN2nn2oe15SetCpuBoostModeENS0_12CpuBoostModeE) {
    std::lock_guard lock(g_oe.lock);
    g_oe.cpu_boost_mode = arg32(c, 0);  // apm raises the CPU clock for fast loading: a PC has no such switch, the request is only recorded
}

TTYD_NATIVE(_ZN2nn2oe16GetOperationModeEv) { set_result(c, operation_mode()); }

TTYD_NATIVE(_ZN2nn2oe18GetDesiredLanguageEv) {
    // A nn::settings::LanguageCode is 8 bytes of text, returned in x0 (sdk 0x39c2d0).
    const char* code = desired_language_code(platform_config().language_index(), platform_config().control.supported_languages);
    u64 packed = 0;
    std::memcpy(&packed, code, std::min<size_t>(std::strlen(code), 8));
    set_result(c, packed);
}

TTYD_NATIVE(_ZN2nn2oe18GetPerformanceModeEv) { set_result(c, performance_mode()); }

TTYD_NATIVE(_ZN2nn2oe20GetCurrentFocusStateEv) {
    std::lock_guard lock(g_oe.lock);
    set_result(c, g_oe.focus_state);
}

TTYD_NATIVE(_ZN2nn2oe20SetFocusHandlingModeENS0_17FocusHandlingModeE) {
    std::lock_guard lock(g_oe.lock);
    g_oe.focus_handling_mode = arg32(c, 0);  // what AM does when focus is lost: no HOME menu here, so nothing ever loses it
}

// Blocks until AM has a message, like the SDK (sdk 0x39bc30: wait on the message event, receive, repeat while there is none).
TTYD_NATIVE(_ZN2nn2oe22PopNotificationMessageEv) {
    for (;;) {
        {
            std::lock_guard lock(g_oe.lock);
            if (const u32 value = pop_locked()) {
                set_result(c, value);
                return;
            }
        }
        event_wait(*g_oe.event, -1, false);
    }
}

TTYD_NATIVE(_ZN2nn2oe24GetExpectedVolumeBalanceEPfS1_) {
    std::lock_guard lock(g_oe.lock);
    *arg_ptr<float>(c, 0) = g_oe.volume_main;
    *arg_ptr<float>(c, 1) = g_oe.volume_sub;
}

TTYD_NATIVE(_ZN2nn2oe24SetExpectedVolumeBalanceEff) {
    std::lock_guard lock(g_oe.lock);
    g_oe.volume_main = arg_f32(c, 0);
    g_oe.volume_sub = arg_f32(c, 1);
}

// The time the application has been active (AM's total minus the time it was suspended): nothing suspends it here.
TTYD_NATIVE(_ZN2nn2oe25GetProgramTotalActiveTimeEv) {
    std::lock_guard lock(g_oe.lock);
    const u64 ticks = guest_cntpct() - g_oe.start_tick;
    set_result(c, ticks / 12 * 625 + ticks % 12 * 625 / 12);  // 19.2 MHz ticks to nanoseconds (nn::TimeSpan)
}

TTYD_NATIVE(_ZN2nn2oe27SetPerformanceConfigurationENS0_15PerformanceModeEi) {
    std::lock_guard lock(g_oe.lock);
    const u32 mode = arg32(c, 0);
    if (mode < 2) g_oe.performance_configuration[mode] = static_cast<s32>(arg32(c, 1));  // clock presets: recorded, a PC has none
}

TTYD_NATIVE(_ZN2nn2oe28SetResumeNotificationEnabledEb) {
    std::lock_guard lock(g_oe.lock);
    g_oe.resume_notification = arg(c, 0) & 1;
}

// The SDK counts nested sections itself and asks AM only for the outermost one (sdk 0x39c020).
TTYD_NATIVE(_ZN2nn2oe31EnterExitRequestHandlingSectionEv) {
    (void)c;
    std::lock_guard lock(g_oe.lock);
    ++g_oe.exit_section_depth;
}

TTYD_NATIVE(_ZN2nn2oe31LeaveExitRequestHandlingSectionEv) {
    (void)c;
    std::lock_guard lock(g_oe.lock);
    --g_oe.exit_section_depth;
}

TTYD_NATIVE(_ZN2nn2oe37IsUserInactivityDetectionTimeExtendedEv) {
    std::lock_guard lock(g_oe.lock);
    set_result(c, g_oe.user_inactivity_extended ? 1 : 0);
}

TTYD_NATIVE(_ZN2nn2oe38SetUserInactivityDetectionTimeExtendedEb) {
    std::lock_guard lock(g_oe.lock);
    g_oe.user_inactivity_extended = arg(c, 0) & 1;
}

TTYD_NATIVE(_ZN2nn2oe42SetOperationModeChangedNotificationEnabledEb) {
    std::lock_guard lock(g_oe.lock);
    g_oe.operation_notification = arg(c, 0) & 1;
}

TTYD_NATIVE(_ZN2nn2oe44SetPerformanceModeChangedNotificationEnabledEb) {
    std::lock_guard lock(g_oe.lock);
    g_oe.performance_notification = arg(c, 0) & 1;
}
