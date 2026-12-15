#pragma once
// The window's picture (DESIGN.txt sections 4 and 8, step 5; ttyd only): the swap chain, the display thread, the scaling of the game's frame into the window and the Dear ImGui overlay on
// top of it. Written for the first GPU session and never run: src/graphics/vk_display.h is the other half (the hook that hands over each frame the game flips to the screen).
//
// Threads. The game's own threads never touch the swap chain: a flip puts the window texture into a one-frame mailbox (Display::hook, under the display lock, no more than a copy) and the
// display thread does the rest. It owns the surface, the swap chain, the second Vulkan queue (or shares the game's with queue_lock when the family has only one) and the whole of Dear
// ImGui (the SDL3 and Vulkan backends are not thread-safe against each other, so one thread has both: the main thread, which owns the window and its events, forwards each SDL event
// through push_event). A present that waits for the vertical blank therefore holds up nothing but this thread.
//
// What one pass of the display thread does: take the newest game frame if one came (the older, never drawn, is dropped and released), build the overlay's frame, acquire a swap chain
// image, and submit one command buffer on the GPU that waits for the game's drawing of that frame on the game queue's timeline semaphore (a GPU wait; the CPU never waits for the
// game's GPU work), runs display_blit.comp (scaling, letterboxing, the flip of a lower-left origin, raw bytes: no colour conversion), draws the overlay with dynamic rendering and
// leaves the image ready to present. The texture of the frame is released to the game once the submit after it has completed (the display's own timeline semaphore).
//
// Pacing. The game paces itself: nvn_window.cpp flips at the game's present interval against a 60 Hz virtual clock (30 fps for interval 2); with the frame-rate enhancement the clock is H Hz
// (any rate from 31 to 360, frame_rate.h) and every pass flips at its interval 1, one new picture per slot, and the hook fires at each flip, so the display draws a new picture exactly when the game shows one. Between game frames it redraws only while the overlay is up (at the refresh rate, so menus are smooth) or something
// changed (a resize, a setting).

#include <SDL3/SDL.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "common/json.h"
#include "graphics/vk_display.h"

namespace ttyd {

struct DisplayConfig {
    std::string scaling = "fit";    // fit, integer or stretch
    std::string filter = "linear";  // linear or nearest
    bool vsync = true;
};

struct DisplayStats {
    u64 frames_received = 0;     // flips the hook reported
    u64 frames_dropped = 0;      // replaced in the mailbox before they were drawn
    u64 images_presented = 0;    // swap chain images presented
    u64 swapchains_created = 0;
    u64 out_of_date = 0;         // presents or acquires that said the swap chain no longer fits the window
    u64 minimised_skips = 0;     // passes skipped because the window had no area
    u64 redraws_skipped = 0;     // overlay redraws (no new game frame) skipped because the swap chain was busy: they never wait
    double pass_ms_mean = 0, pass_ms_max = 0;  // CPU time of a pass of the display thread (not counting its waits)
    double game_fps = 0;         // flips per second over the last second (the game's frame rate: 30, or the display clock's H Hz with the frame-rate enhancement when the machine keeps up)
    double shown_fps = 0;        // game frames the display thread drew per second (fewer than game_fps when the monitor is slower than the game: the newest frame replaces one it never drew)
    u32 width = 0, height = 0;   // the swap chain
    std::string present_mode;
};

// Where the game's picture goes in a window of `window_width` by `window_height`, by the scaling setting (Display::rectangle's rule): `fit` and `stretch` work from the frame's crop (already the
// scaled image's), `integer` from the game's original crop size, so a 3840 by 2160 frame (2x) in a 2560 by 1440 window shows at 1920 by 1080.
void picture_rectangle(const PresentedFrame& frame, const DisplayConfig& config, u32 window_width, u32 window_height, s32 position[2], s32 size[2]);

class Display {
public:
    using Overlay = std::function<void()>;  // runs on the display thread between ImGui's NewFrame and Render
    // The overlay's frame, likewise; true while it is moving (the settings window sliding): the display then draws a frame at every refresh, paced by the swap chain, rather than
    // every 8 ms, which beats against the refresh (a skipped refresh every few frames, and each frame drawn at a different moment before it is shown).
    using OverlayFrame = std::function<bool()>;

    explicit Display(SDL_Window* window);
    ~Display();
    Display(const Display&) = delete;
    Display& operator=(const Display&) = delete;

    // From the main thread, once the Vulkan device exists: the surface, the swap chain and the pipeline of display_blit.comp. False with the reason.
    bool create(const DisplayConfig& config, std::string& error);
    void set_overlay(OverlayFrame overlay) { overlay_ = std::move(overlay); }  // before start
    void set_overlay_setup(Overlay setup) { overlay_setup_ = std::move(setup); }  // before start: runs once on the overlay's new ImGui context (its fonts)
    // Sets the hook and starts the thread (which sets up the overlay's ImGui context). stop() ends the thread, clears the hook and releases every texture the game was kept from.
    void start();
    // Callable from any thread, whatever locks it holds, and never waits more than three seconds. False when the thread did not end in time (or the caller is the thread itself).
    bool stop();

    void set_config(const DisplayConfig& config);  // any thread: the next pass uses it
    void push_event(const SDL_Event& event);        // the main thread: the thread's ImGui sees it
    void set_overlay_active(bool active) { overlay_active_.store(active, std::memory_order_relaxed); }
    DisplayStats stats() const;
    // Where the game's picture was drawn in the swap chain by the last pass (x, y, width, height in pixels); false before the first.
    bool picture_rect(s32 out[4]) const;
    void report(JsonWriter& json) const;

private:
    struct Slot {
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkSemaphore acquire = VK_NULL_HANDLE;
        VkDescriptorSet set = VK_NULL_HANDLE;
        u64 value = 0;  // the display timeline value of the slot's last submit
    };
    struct Release {
        NvnWindow* window;
        u32 index;
        u64 after;  // the display timeline value at which the texture is no longer read
    };

    static void hook(void* self, const PresentedFrame& frame);
    static bool reset_sources(void* self);
    void run();
    void init_imgui();
    void shutdown_imgui();
    bool create_swapchain(std::string& error);
    void destroy_swapchain();
    void pass(bool new_frame, bool may_skip);
    void adopt(const PresentedFrame& frame);
    void process_releases();
    VkImageView source_view(const PresentedFrame& frame);
    void lock_queue_if_shared(std::unique_lock<std::mutex>& lock);
    void rectangle(const PresentedFrame& frame, s32 out_position[2], s32 out_size[2]) const;

    SDL_Window* window_;
    OverlayFrame overlay_;
    Overlay overlay_setup_;
    bool overlay_moving_ = false;  // the display thread's: what the overlay's last frame answered
    DisplayConfig config_;
    mutable std::mutex config_lock_;
    std::atomic<bool> config_dirty_{true};

    // Vulkan objects of the display thread
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat swap_format_ = VK_FORMAT_UNDEFINED;
    VkExtent2D extent_{};
    VkPresentModeKHR present_mode_ = VK_PRESENT_MODE_FIFO_KHR;
    std::vector<VkImage> images_;
    std::vector<VkImageView> image_views_;
    std::vector<VkSemaphore> render_done_;  // one per swap chain image
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkSampler samplers_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};  // linear, nearest
    VkSemaphore timeline_ = VK_NULL_HANDLE;                     // the display's own: one value per submit
    u64 timeline_value_ = 0;
    Slot slots_[2];
    u32 slot_next_ = 0;
    std::map<VkImage, VkImageView> source_views_;
    std::atomic<bool> swapchain_stale_{true};  // the window changed size or the present mode changed: the next pass makes a new swap chain
    bool imgui_ready_ = false;

    // the mailbox and the events (under mail_lock_)
    std::mutex mail_lock_;
    std::condition_variable mail_cv_;
    std::optional<PresentedFrame> mail_;
    bool reset_sources_ = false;
    struct QueuedEvent {
        SDL_Event event;
        std::string text;
    };
    std::vector<QueuedEvent> events_;
    int pixel_width_ = 0, pixel_height_ = 0;  // sampled on the SDL thread under mail_lock_
    bool redraw_ = true;  // something changed that wants a pass without a new frame

    // the frame on screen, the textures waiting to be released (display thread only)
    std::optional<PresentedFrame> current_;
    std::vector<Release> releases_;

    std::thread thread_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> running_{false};
    std::atomic<bool> finished_{true};  // the thread has left run()
    std::atomic<bool> overlay_active_{false};

    mutable std::mutex stats_lock_;
    DisplayStats stats_;
    s32 picture_[4] = {};  // under stats_lock_
    u64 pass_count_ = 0;
    double pass_ms_sum_ = 0;
    u64 fps_frames_ = 0, fps_received_ = 0;
    std::chrono::steady_clock::time_point fps_since_{};
};

}  // namespace ttyd
