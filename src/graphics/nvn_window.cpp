// NVN windows: the swap chain a game draws into and presents, and the display's 60 Hz virtual vblank.
//
// The window's storage and builder are the game's (the builder is plain state, nvn_state.cpp). Facts from the driver (sdk, translated):
//   nvnWindowInitialize (0x460ff0) fails (returns false) without a native window; keeps at most 4 textures (the builder's count, capped
//   at 4: `subs w9, #4; csel`), points each texture back at the window, and starts with no texture on screen (index -1)
//   the builder stores the present interval minus one (WindowBuilderSetPresentInterval, 0x460dd0), the getter adds it back
//   nvnWindowAcquireTexture (0x4614e0) returns 0 for success and writes the texture index; the index goes round the swap chain
//   nvnWindowSetCrop (0x461370) with a zero width or height crops to the whole texture
//
// Pacing (DESIGN.txt section 3, last paragraph): frames follow the game's own present interval against a 60 Hz virtual vblank. The
// vblank clock is the host's steady clock, independent of any monitor. nvnQueuePresentTexture never blocks: the flip happens at the first
// vblank that is at least `interval` vblanks after the previous flip, and nvnWindowAcquireTexture waits for a texture to be free (not on
// screen, not waiting for its flip, not already handed out), which is what holds the game's frame rate.

#include <algorithm>
#include <chrono>
#include <map>
#include <thread>

#include <set>

#include "common/time_scale.h"
#include "cpu/dispatch_hook.h"
#include "diagnostics/perf.h"
#include "graphics/nvn_internal.h"
#include "graphics/nvn_objects.h"
#include "graphics/nvn_window.h"
#include "graphics/vk_display.h"
#include "graphics/vk_draw.h"
#include "graphics/vk_queue.h"
#include "graphics/vk_texture.h"

namespace ttyd {

namespace {

constexpr double kVblankSeconds = 1.0 / 60.0;
// The vblank in real time: the 60 Hz of the guest's clock (run --time-scale makes the guest's clock faster than the host's, common/time_scale.h)
inline double vblank_real_seconds() { return kVblankSeconds * 1000.0 / time_scale_milli(); }

struct Display {
    std::mutex lock;
    std::chrono::steady_clock::time_point epoch;
    bool paced = true;
    bool started = false;
    u64 flips = 0, late_flips = 0;
} g_display;

// ttyd's display hook (vk_display.h): null in every headless run.
std::atomic<DisplayHook> g_hook{nullptr};
std::atomic<void*> g_hook_user{nullptr};
// Windows with a texture on its way to the screen. Added to under g_display.lock and g_held_lock together (the flip, the window's finalize); vk_display_release_all takes g_held_lock
// alone. Every other holder of g_held_lock already holds g_display.lock and keeps it for a set insert or erase only, so a thread that holds g_display.lock (a stop that comes from inside
// a flip) can take g_held_lock without ever waiting on anything.
std::mutex g_held_lock;
std::set<NvnWindow*> g_held_windows;

}  // namespace

// The interval the window flips at: the game's, unless run --present-interval overrides it (the game still reads back its own: nvnWindowGetPresentInterval).
u32 nvn_window_interval(const NvnWindow& window) {
    const u32 forced = nvn_options().present_interval;
    return std::max<u32>(forced ? forced : window.present_interval, 1);
}

namespace {

u64 vblank_at(std::chrono::steady_clock::time_point t) {
    return static_cast<u64>(std::chrono::duration<double>(t - g_display.epoch).count() / vblank_real_seconds());
}

// One window's queue of presents, oldest first: the texture index and the vblank it flips at. Held in the window's own spare words so a
// window is still one structure; at most one entry per texture, so four.
struct PendingFlips {
    u32 index[4];
    u64 vblank[4];
    u32 count = 0;
    u64 last_flip = 0;
};
std::map<const NvnWindow*, PendingFlips> g_pending;  // under g_display.lock

void process_flips(NvnWindow& window, u64 now) {
    PendingFlips& pending = g_pending[&window];
    while (pending.count > 0 && pending.vblank[0] <= now) {
        window.front = static_cast<s32>(pending.index[0]);
        window.queued_mask &= ~(1u << pending.index[0]);
        pending.last_flip = pending.vblank[0];
        ++g_display.flips;
        if (g_hook.load(std::memory_order_acquire)) vk_display_flip(window, pending.index[0]);
        for (u32 i = 1; i < pending.count; ++i) {
            pending.index[i - 1] = pending.index[i];
            pending.vblank[i - 1] = pending.vblank[i];
        }
        --pending.count;
    }
}

}  // namespace

// ---- the display hook (vk_display.h) ---------------------------------------------------------------------------------------------------------------

void vk_display_set_hook(DisplayHook hook, void* user) {
    g_hook_user.store(user, std::memory_order_relaxed);
    g_hook.store(hook, std::memory_order_release);
}

bool vk_display_active() { return g_hook.load(std::memory_order_acquire) != nullptr; }

// Under g_display.lock, from process_flips: texture `index` of the window came on screen.
void vk_display_flip(NvnWindow& window, u32 index) {
    const DisplayHook hook = g_hook.load(std::memory_order_acquire);
    NvnTexture* texture = window.textures[index];
    if (!hook || !texture) return;
    VkImageRec& image = vk_texture_image(*texture);
    PresentedFrame frame;
    frame.number = g_display.flips;
    frame.timeline = window.ready_queue[index] ? window.ready_queue[index]->timeline : VK_NULL_HANDLE;
    frame.value = window.ready_value[index];
    frame.image = image.image;
    frame.format = image.format;
    frame.width = image.width;
    frame.height = image.height;
    std::copy(std::begin(window.crop), std::end(window.crop), std::begin(frame.crop));
    frame.flip_y = vk_origin_lower_left();
    frame.interval = nvn_window_interval(window);
    frame.window = &window;
    frame.index = index;
    window.display_hold.fetch_or(1u << index);
    {
        std::lock_guard held(g_held_lock);
        g_held_windows.insert(&window);
    }
    hook(g_hook_user.load(std::memory_order_relaxed), frame);
}

// No g_display.lock here, on purpose. A run can end from any thread, including one that holds g_display.lock (a stop inside a flip), and ending joins the display thread, which is
// releasing textures at the same moment: if releasing took g_display.lock the two would wait for each other. The hold is an atomic, so a release is one atomic AND and the game's
// acquire (which reads it under g_display.lock) sees it at its next look.
void vk_display_release(NvnWindow& window, u32 index) { window.display_hold.fetch_and(~(1u << index)); }

// Also safe from a thread that holds g_display.lock (see g_held_lock): it never takes that lock and never waits for one that a thread holding it could be the owner of.
void vk_display_release_all() {
    std::lock_guard held(g_held_lock);
    for (NvnWindow* window : g_held_windows) window->display_hold.store(0);
}

void nvn_display_start(bool paced) {
    std::lock_guard lock(g_display.lock);
    g_display.paced = paced;
    g_display.started = false;
    g_display.flips = 0;
    g_pending.clear();
}

u64 nvn_display_flips() {
    std::lock_guard lock(g_display.lock);
    return g_display.flips;
}

u64 nvn_display_late_flips() {
    std::lock_guard lock(g_display.lock);
    return g_display.late_flips;
}

void nvn_window_present(NvnWindow& window, u32 index) {
    std::lock_guard lock(g_display.lock);
    if (!g_display.started) {
        g_display.started = true;
        g_display.epoch = std::chrono::steady_clock::now();
    }
    const u64 now = vblank_at(std::chrono::steady_clock::now());
    PendingFlips& pending = g_pending[&window];
    const u32 interval = nvn_window_interval(window);
    const u64 previous = pending.count ? pending.vblank[pending.count - 1] : pending.last_flip;
    const u64 target = g_display.paced ? std::max(now + 1, previous + interval) : now;
    if (g_display.paced && now + 1 > previous + interval && previous != 0) ++g_display.late_flips;  // the vblank this flip was due at is past
    if (pending.count < 4) {
        pending.index[pending.count] = index;
        pending.vblank[pending.count] = target;
        ++pending.count;
    }
    window.queued_mask |= 1u << index;
    window.acquired_mask &= ~(1u << index);
    ++window.presents;
    nvn_render_twice_note_present();
    process_flips(window, now);
}

// The index of the next texture the game may draw into; waits (sleeping until the next vblank) while every texture is busy.
u32 nvn_window_acquire(NvnWindow& window) {
    const u32 count = std::max<u32>(window.active_count ? window.active_count : window.texture_count, 1);
    for (;;) {
        std::chrono::steady_clock::time_point wake;
        {
            std::lock_guard lock(g_display.lock);
            if (!g_display.started) {
                g_display.started = true;
                g_display.epoch = std::chrono::steady_clock::now();
            }
            const auto now = std::chrono::steady_clock::now();
            process_flips(window, vblank_at(now));
            const u32 next = static_cast<u32>((window.last_acquired + 1)) % count;
            const bool held = (window.display_hold.load() & (1u << next)) != 0;  // the display thread still reads it (never set in a headless run)
            const bool free = ((window.queued_mask | window.acquired_mask) & (1u << next)) == 0 && window.front != static_cast<s32>(next) && !held;
            if ((free || !g_display.paced) && !held) {
                window.last_acquired = static_cast<s32>(next);
                window.acquired_mask |= 1u << next;
                return next;
            }
            // Busy: the front texture is released by the next flip, due at the vblank of the oldest queued present. A texture only the display holds is released within a frame of the
            // display's: look again in a millisecond.
            const PendingFlips& pending = g_pending[&window];
            const u64 due = pending.count ? pending.vblank[0] : vblank_at(now) + 1;
            wake = g_display.epoch + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(static_cast<double>(due) * vblank_real_seconds()));
            if (held && wake > now + std::chrono::milliseconds(1)) wake = now + std::chrono::milliseconds(1);
        }
        PerfScope zone(PerfZone::NvnAcquireWait);
        std::this_thread::sleep_until(wake);
    }
}

}  // namespace ttyd

using namespace ttyd;

// bool nvnWindowInitialize(NVNwindow*, const NVNwindowBuilder*)
NVN_FN(WindowInitialize) {
    const u64 storage = arg(c, 0), builder = arg(c, 1);
    const u64 native_window = nvn_driver_value(c, "WindowBuilderGetNativeWindow", {builder});
    if (native_window == 0) return set_result(c, 0);
    auto* window = new NvnWindow();
    window->device = nvn_driver_value(c, "WindowBuilderGetDevice", {builder});
    window->native_window = native_window;
    window->texture_count = std::min<u32>(static_cast<u32>(nvn_driver_value(c, "WindowBuilderGetNumTextures", {builder})), 4);
    for (u32 i = 0; i < window->texture_count; ++i) {
        window->texture_storage[i] = nvn_driver_value(c, "WindowBuilderGetTexture", {builder, i});
        window->textures[i] = window->texture_storage[i] ? nvn_object_at<NvnTexture>(window->texture_storage[i]) : nullptr;
    }
    const u32 active = static_cast<u32>(nvn_driver_value(c, "WindowBuilderGetNumActiveTextures", {builder}));
    window->active_count = active ? active : window->texture_count;
    window->present_interval = static_cast<u32>(nvn_driver_value(c, "WindowBuilderGetPresentInterval", {builder}));
    if (!window->textures[0]) {
        delete window;
        return set_result(c, 0);
    }
    window->crop[2] = window->textures[0]->width;
    window->crop[3] = window->textures[0]->height;
    nvn_register_object(*window, storage);
    std::memset(reinterpret_cast<void*>(storage), 0, 16);
    nvn_set_object(storage, window);
    set_result(c, 1);
}

NVN_FN(WindowFinalize) {
    const u64 storage = arg(c, 0);
    NvnWindow* window = nvn_object_at<NvnWindow>(storage);
    {
        std::lock_guard lock(g_display.lock);
        std::lock_guard held(g_held_lock);
        g_held_windows.erase(window);
        g_pending.erase(window);
    }
    nvn_unregister_object(*window);
    nvn_set_object<NvnWindow>(storage, nullptr);
    if (!vk_display_active()) delete window;  // with a display thread the structure stays (a few hundred bytes): its release list may still name this window, and a release is a store into it
}

// NVNwindowAcquireTextureResult nvnWindowAcquireTexture(NVNwindow*, NVNsync* textureAvailableSync, int* textureIndex): 0 is success.
// The index is chosen by the swap chain's own pacing (nvn_window_acquire); the sync signals when the GPU work that drew into that texture last has completed
// (at once for a texture nothing was drawn into).
NVN_FN(WindowAcquireTexture) {
    NvnWindow* window = nvn_object_at<NvnWindow>(arg(c, 0));
    const u64 sync_storage = arg(c, 1);
    const u32 index = nvn_window_acquire(*window);
    *arg_ptr<s32>(c, 2) = static_cast<s32>(index);
    if (sync_storage) vk_window_acquire(*window, index, nvn_object_at<NvnSync>(sync_storage));
    set_result(c, 0);
}

NVN_FN(WindowGetNativeWindow) { set_result(c, nvn_object_at<NvnWindow>(arg(c, 0))->native_window); }
NVN_FN(WindowGetNumTextures) { set_result(c, nvn_object_at<NvnWindow>(arg(c, 0))->texture_count); }
NVN_FN(WindowGetNumActiveTextures) { set_result(c, nvn_object_at<NvnWindow>(arg(c, 0))->active_count); }
NVN_FN(WindowSetNumActiveTextures) {
    NvnWindow* window = nvn_object_at<NvnWindow>(arg(c, 0));
    window->active_count = std::min<u32>(arg32(c, 1), window->texture_count);
}
namespace ttyd {

// ---- run --render-twice: the experiment of a render task run more often than the game's update -----------------------------------------------------------
//
// The game's main loop (main 0x2e6d5c, once per frame) runs its tasks (about 30) in priority order through their run method (vtable slot 2, the call at main 0x2e6e54). Most are
// wrappers (run method main 0x2e7428) of a delegate whose thunk tail-calls the work; the render task's work is main 0x30dcac (it acquires the window texture, builds and submits the
// frame's commands and presents). The render task is found as the one during whose run a present happens. With the hook, every other pass of the loop runs the render task alone:
// the rest run once per two passes, as at the game's own 30 Hz when the window flips at 60 (run --present-interval 1). What it shows: whether the render task only draws the state
// the update left (a pure second frame) or advances something itself.
namespace {

u64 g_main_base = 0;
u64 g_render_task = 0;            // the task whose run presented last (the guest's main thread only, as the rest)
bool g_render_only_pass = false;
std::atomic<u64> g_presents_seen{0}, g_tasks_skipped{0}, g_render_only_passes{0};

void scheduler_task(Context& c, u64 target, GuestFn fn) {
    (void)target;
    const u64 task = c.x[0];
    if (g_render_only_pass && task != g_render_task) {
        c.x[0] = 1;  // the task stays (a run method that returns false is removed by the loop)
        g_tasks_skipped.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const u64 before = g_presents_seen.load(std::memory_order_relaxed);
    fn(c);
    if (g_presents_seen.load(std::memory_order_relaxed) != before) {  // this task presented: it is the render task, and the pass after it is the other kind
        g_render_task = task;
        if (g_render_only_pass) g_render_only_passes.fetch_add(1, std::memory_order_relaxed);
        g_render_only_pass = !g_render_only_pass;
    }
}

}  // namespace

void nvn_render_twice_install() {
    g_main_base = guest_module_base("main");
    if (g_main_base) dispatch_set_site_hook(g_main_base + 0x2e6e54, &scheduler_task);
}

void nvn_render_twice_note_present() { g_presents_seen.fetch_add(1, std::memory_order_relaxed); }

u64 nvn_render_twice_passes() { return g_render_only_passes.load(std::memory_order_relaxed); }
u64 nvn_render_twice_skipped() { return g_tasks_skipped.load(std::memory_order_relaxed); }

}  // namespace ttyd

// The game asks once per present (main 0x204750, its present wrapper 0x204714) and sets the interval only when it differs from the one its graphics manager holds (+0x7448: 2).
NVN_FN(WindowGetPresentInterval) { set_result(c, nvn_object_at<NvnWindow>(arg(c, 0))->present_interval); }
NVN_FN(WindowSetPresentInterval) { nvn_object_at<NvnWindow>(arg(c, 0))->present_interval = arg32(c, 1); }

// void nvnWindowSetCrop(NVNwindow*, int x, int y, int w, int h): a zero width or height crops to the whole first texture (sdk 0x461370)
NVN_FN(WindowSetCrop) {
    NvnWindow* window = nvn_object_at<NvnWindow>(arg(c, 0));
    const u32 w = arg32(c, 3), h = arg32(c, 4);
    if (w != 0 && h != 0) {
        window->crop[0] = arg32(c, 1);
        window->crop[1] = arg32(c, 2);
        window->crop[2] = w;
        window->crop[3] = h;
    } else {
        window->crop[0] = window->crop[1] = 0;
        window->crop[2] = window->textures[0]->width;
        window->crop[3] = window->textures[0]->height;
    }
}

// void nvnWindowGetCrop(const NVNwindow*, NVNrectangle* crop): x, y, width, height as four ints
NVN_FN(WindowGetCrop) { std::memcpy(arg_ptr<u32>(c, 1), nvn_object_at<NvnWindow>(arg(c, 0))->crop, 16); }

namespace ttyd {
void nvn_link_window() {}
}  // namespace ttyd
