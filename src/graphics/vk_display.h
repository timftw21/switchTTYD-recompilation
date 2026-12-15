#pragma once
// The play path of the display (ttyd, DESIGN.txt sections 4 and 8): what the graphics layer hands to the window code and takes back. Headless runs never set the hook, so for them
// nothing here does anything.
//
// The game's swap chain is virtual (nvn_window.cpp): its textures are ordinary images, a present queues one for the flip its interval allows, and the flip happens at a vblank of the
// 60 Hz virtual clock, which is what holds the game to its own frame rate (30 fps with interval 2). With a hook set, each flip is also reported here: the window texture that came
// on screen, as the image to read, the timeline value after which its drawing is complete (a wait on it is a GPU wait, never a CPU one), the crop and the orientation. The display
// thread of ttyd keeps the newest frame, waits for it on the GPU, blits it into the swap chain image with the overlay on top and presents it. Until it calls vk_display_release the
// game is not given that texture again to draw into.
//
// With the frame-rate enhancement (frame_rate.h) the image a flip reports is not the game's window texture but an image of the window's flip ring (vk_queue.h): the GPU copy of the
// finished texture that vk_flip_copy records on the game's queue right behind the frame's work, and the timeline value is the copy's. The game's textures are then free for its next
// frame at once; what the display thread holds, and vk_display_release gives back, is a ring image (`index` is the ring's, and bit `index` of the window's display_hold). The rules
// for the display thread are the same: the image is in VK_IMAGE_LAYOUT_GENERAL once the timeline reaches the value, and nothing writes to it before it is released.
//
// The hook runs under the display's lock on the thread that processes the flip (the flip timer or a game thread): it must do no more than copy the
// frame into a mailbox.

#include "graphics/nvn_objects.h"
#include "graphics/render_scale.h"
#include "graphics/vk_device.h"

namespace ttyd {

struct PresentedFrame {
    u64 number = 0;                      // the window's present count: the game's own frame number
    VkSemaphore timeline = VK_NULL_HANDLE;  // the game queue's timeline semaphore (null when nothing was drawn: the texture is ready)
    u64 value = 0;                       // the drawing is complete when the timeline reaches this value
    VkImage image = VK_NULL_HANDLE;      // the window texture (a flip ring image with the frame-rate enhancement), in VK_IMAGE_LAYOUT_GENERAL
    VkFormat format = VK_FORMAT_UNDEFINED;
    u32 width = 0, height = 0;           // the image
    u32 crop[4] = {};                    // x, y, width, height of the picture inside it, in the image's texels (the game's crop times `scale`)
    u32 guest_width = 0, guest_height = 0; // original crop size used for integer presentation
    void set_crop(u32 x, u32 y, u32 w, u32 h, RenderScale scale) {
        guest_width = w;
        guest_height = h;
        crop[0] = scale.pixels(x);
        crop[1] = scale.pixels(y);
        crop[2] = scale.span(x, w);
        crop[3] = scale.span(y, h);
    }
    bool flip_y = false;                 // the window's origin is the lower left: row 0 of the image is the bottom of the picture
    u32 interval = 1;                    // the present interval, in vblanks of the virtual clock (the game's own on the 60 Hz clock; 1 on the H Hz clock of the frame-rate enhancement, frame_rate.h)
    NvnWindow* window = nullptr;
    u32 index = 0;                       // the texture's (the ring image's) place in the window: what vk_display_release takes
};

using DisplayHook = void (*)(void* user, const PresentedFrame& frame);
// Between frames, with delivery suspended. Wait for outstanding reads and discard cached views before the producer replaces images.
using DisplayResetHook = bool (*)(void* user);

// Sets (or, with null, clears) the hook, before the guest starts (or after the display thread has stopped).
void vk_display_set_hook(DisplayHook hook, void* user, DisplayResetHook reset = nullptr);
bool vk_display_active();
// The display thread has finished with the texture (its blit has completed on the GPU, or the frame was dropped): the game may draw into it again.
void vk_display_release(NvnWindow& window, u32 index);
// Releases every texture of every window (the display thread is going away).
void vk_display_release_all();

}  // namespace ttyd
