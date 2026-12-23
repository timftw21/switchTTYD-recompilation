// The aspect-ratio enhancement (system/aspect_ratio.h).

#include "system/aspect_ratio.h"

#include <atomic>
#include <bit>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <format>
#include <iterator>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "common/memory.h"
#include "cpu/dispatch_hook.h"
#include "cpu/patch_points.h"
#include "graphics/nvn.h"
#include "system/native.h"
#include "system/opening_skip.h"

namespace ttyd {

namespace {

// The ratio the game draws at (`applied`, which every handler follows) and the one asked for (`requested`, which only the apply task reads): the game changes `applied` at one place,
// the start of its apply task on the game thread, where the targets and the lenses change together.
std::atomic<u32> g_requested{static_cast<u32>(AspectRatio::Ratio16x9)};
std::atomic<u32> g_applied{static_cast<u32>(AspectRatio::Ratio16x9)};
std::atomic<u64> g_live_changes{0};

bool wide() { return g_applied.load(std::memory_order_relaxed) == static_cast<u32>(AspectRatio::Ratio21x9); }

// The patch points of this file (cpu/patch_points.h has their addresses and what each instruction does).
enum Point : u32 { kDockedSize, kHandheldSize, kModeSize, kOutputSize, kWindowCrop, kOutputViewport, kSceneWidth, kCaptureWidth, kBlurSize,
             kLens, kViewFrustum, kOrthoFirst, kOrthoSecond, kOrthoFrustum, kLensMade, kCameraDestroyed, kCameraDeleted, kMainCameraDestroyed, kCameraManagerDestroyed, kApply,
             kNdcView, kNdcClipA, kNdcClipB, kBalloonLimit, kDamageLimit, kJudgementLimit, kMessageVisibleLeft, kMessageVisibleRight, kMessageLimit, kMessageLimitLeft, kMessageLimitRight, kUiNode, kUiLocator, kOutputClear, kScissorNodes, kFadeModel, kIrisLeftStart, kIrisRightStart, kIrisLeftPlace, kIrisRightPlace, kPointCount };
constexpr u32 kIndex[kPointCount] = {
    patch_point_index("aspect_ratio_docked_size"),   patch_point_index("aspect_ratio_handheld_size"), patch_point_index("aspect_ratio_mode_size"), patch_point_index("aspect_ratio_output_size"), patch_point_index("aspect_ratio_window_crop"), patch_point_index("aspect_ratio_output_viewport"), patch_point_index("aspect_ratio_scene_width"),
    patch_point_index("aspect_ratio_capture_width"), patch_point_index("aspect_ratio_blur_size"),
    patch_point_index("aspect_ratio_lens"),          patch_point_index("aspect_ratio_view_frustum"),
    patch_point_index("aspect_ratio_ortho_first"),   patch_point_index("aspect_ratio_ortho_second"), patch_point_index("aspect_ratio_ortho_frustum"),
    patch_point_index("aspect_ratio_lens_made"),
    patch_point_index("aspect_ratio_camera_destroyed"), patch_point_index("aspect_ratio_camera_deleted"), patch_point_index("aspect_ratio_main_camera_destroyed"), patch_point_index("aspect_ratio_camera_manager_destroyed"),
    patch_point_index("aspect_ratio_apply"),
    patch_point_index("aspect_ratio_ndc_view"),      patch_point_index("aspect_ratio_ndc_clip_a"),       patch_point_index("aspect_ratio_ndc_clip_b"),   patch_point_index("aspect_ratio_balloon_limit"), patch_point_index("aspect_ratio_damage_limit"),
    patch_point_index("aspect_ratio_judgement_limit"), patch_point_index("aspect_ratio_message_visible_left"), patch_point_index("aspect_ratio_message_visible_right"), patch_point_index("aspect_ratio_message_limit"),
    patch_point_index("aspect_ratio_message_limit_left"), patch_point_index("aspect_ratio_message_limit_right"), patch_point_index("aspect_ratio_ui_node"), patch_point_index("aspect_ratio_ui_locator"), patch_point_index("aspect_ratio_output_clear"), patch_point_index("aspect_ratio_scissor_nodes"),
    patch_point_index("aspect_ratio_fade_model"), patch_point_index("aspect_ratio_iris_left_start"), patch_point_index("aspect_ratio_iris_right_start"), patch_point_index("aspect_ratio_iris_left_place"), patch_point_index("aspect_ratio_iris_right_place")};
std::atomic<u64> g_changed[kPointCount];  // how often the point's handler changed a register or the game's memory

bool is_16_9(u32 width, u32 height) { return u64{width} * 9 == u64{height} * 16; }
float float_of(u64 lane) { return std::bit_cast<float>(static_cast<u32>(lane)); }
void set_float(V128& reg, float value) { reg[0] = (reg[0] & 0xFFFFFFFF00000000ull) | std::bit_cast<u32>(value); }  // a scalar register: the upper bits stay as the game left them

// ---- sizes: the setters of the render size, the output set and the window crop -------------------------------------------------------------------------------------------------

// A (width, height) pair in two registers: at 21:9 a 16:9 width becomes the wide one of its height. Anything else (another shape, or 16:9 in effect) is left as the game made it.
void widen_size(Context& c, Point point, unsigned width_register, unsigned height_register) {
    if (!wide()) return;
    const u32 width = static_cast<u32>(c.x[width_register]), height = static_cast<u32>(c.x[height_register]);
    if (!is_16_9(width, height)) return;
    c.x[width_register] = aspect_ratio_wide_width(height);
    g_changed[point].fetch_add(1, std::memory_order_relaxed);
}

// At main 0x30eed4, 0x30ede8 and 0x30f088, before `str w8, [x19, #12432]`: the wanted render size the docked setter (0x30ee08: 1600x900, or 1536x864), the handheld setter (0x30ed1c: 1152x648, or
// 1024x576) and the one that picks between them by the manager's docked flag (0x30eef8, which the game runs again a few frames after the start) store in the graphics manager. w8 is the
// width, w9 the height.
void docked_size(Context& c) { widen_size(c, kDockedSize, 8, 9); }
void handheld_size(Context& c) { widen_size(c, kHandheldSize, 8, 9); }
void mode_size(Context& c) { widen_size(c, kModeSize, 8, 9); }
// At main 0x30e4c0, the `bl 0x916510` that resizes the output set (the picture the UI draws into and the window shows): w1 is the width (1920, 1280 or 3840), w2 the height.
void output_size(Context& c) { widen_size(c, kOutputSize, 1, 2); }
// At main 0x30e78c, the `blr x8` that is nvnWindowSetCrop(window, 0, 0, w, h), made every frame: w3 is the width, w4 the height of the picture inside the window's texture.
void window_crop(Context& c) { widen_size(c, kWindowCrop, 3, 4); }

// At main 0x30fc48, in the function that fills in a pass's viewport and scissor record (0x30fb68; the pass into the output set and the copy into the window): the game stored the viewport's
// float width in the record two or three instructions before, w9 is the scissor's width and w10 the height. At 21:9 both are the output's wide width: the register for the scissor, and
// the record's float (the game's own store, at manager x20 + 0x50 * the pass x8 + 22920) for the viewport.
void output_viewport(Context& c) {
    if (!wide()) return;
    const u32 width = static_cast<u32>(c.x[9]), height = static_cast<u32>(c.x[10]);
    if (!is_16_9(width, height)) return;
    const u32 wide_width = aspect_ratio_wide_width(height);
    const float viewport_width = static_cast<float>(wide_width);
    std::memcpy(reinterpret_cast<void*>(c.x[20] + c.x[8] * 0x50 + 22920), &viewport_width, sizeof viewport_width);
    c.x[9] = wide_width;
    g_changed[kOutputViewport].fetch_add(1, std::memory_order_relaxed);
}

// Both paths select a 16:9 output width in w8 before the height is available.
void widen_output_width(Context& c, Point point) {
    if (!wide()) return;
    const u32 width = static_cast<u32>(c.x[8]);
    if (width % 16 != 0) return;
    c.x[8] = aspect_ratio_wide_width(width / 16 * 9);
    g_changed[point].fetch_add(1, std::memory_order_relaxed);
}
// The scene getter at 0x33159c has already returned for scenes with a custom size.
void scene_width(Context& c) { widen_output_width(c, kSceneWidth); }

// The screen capture (0x3866d4) and the two blur passes (0x386844) use
// the output viewport. Size their textures to match before storage is
// allocated, or the first pass clips the right side of the picture.
void capture_width(Context& c) { widen_output_width(c, kCaptureWidth); }
void blur_size(Context& c) { widen_size(c, kBlurSize, 21, 22); }

// ---- the lenses ---------------------------------------------------------------------------------------------------------------------------------------------------------------

constexpr u32 kAspect16x9 = 0x3fe38e39;  // 16/9 as a float, which the perspective lens objects of the game's cameras hold at +32 (the 3D camera's, among others)
constexpr float kAspect21x9 = 64.0f / 27.0f;

// The perspective builder (0x23c488) uses s2 for both the projection and its initial frustum. Camera pose updates then rebuild just the frustum at 0x1f2d0c,
// reloading the original aspect from lens + 32 into s1. Use the same aspect in both paths and keep the stored lens intact for a switch back to 16:9.
void widen_aspect(Context& c, Point point, unsigned reg) {
    if (!wide()) return;
    // The camera blend at 0x240e84 computes a*t + b*(1-t) in single precision.
    // Even with two 16:9 lenses, the result can round to either adjacent float.
    const u32 bits = static_cast<u32>(c.v[reg][0]);
    if (bits < kAspect16x9 - 1 || bits > kAspect16x9 + 1) return;
    set_float(c.v[reg], kAspect21x9);
    g_changed[point].fetch_add(1, std::memory_order_relaxed);
}
void lens(Context& c) { widen_aspect(c, kLens, 2); }
void view_frustum(Context& c) { widen_aspect(c, kViewFrustum, 1); }

// The orthographic lens builder (0x23bf84) reads a lens's left, right, bottom and top (lens+8 to +20) three times: for the projection (0x23bfc0 to 0x23bfd8), for the matrix products
// (0x23c05c to 0x23c070) and for the culling extents it hands to 0x1f33f4 (0x23c14c to 0x23c158). The two UI cameras have -960, 960, -540 and 540, the 1920x1080 canvas; at 21:9 their left
// and right are -1280 and 1280, so the canvas keeps its size, centred in a wider picture, and nothing in it is stretched. Any other lens is left as it is.
constexpr float kCanvasHalfWidth = 960.0f, kCanvasHalfHeight = 540.0f, kWideCanvasHalfWidth = 1280.0f;
bool is_canvas(float left, float right, float bottom, float top) { return left == -kCanvasHalfWidth && right == kCanvasHalfWidth && bottom == -kCanvasHalfHeight && top == kCanvasHalfHeight; }
void widen_canvas(Context& c, Point point, unsigned left_register, unsigned right_register, float bottom, float top) {
    if (!is_canvas(float_of(c.v[left_register][0]), float_of(c.v[right_register][0]), bottom, top)) return;
    set_float(c.v[left_register], -kWideCanvasHalfWidth);
    set_float(c.v[right_register], kWideCanvasHalfWidth);
    g_changed[point].fetch_add(1, std::memory_order_relaxed);
}
float guest_float(u64 address) {
    float value;
    std::memcpy(&value, reinterpret_cast<const void*>(address), sizeof value);
    return value;
}
// At main 0x23bfcc (before `fsub s6, s1, s0`): s0 and s1 are left and right just loaded, bottom and top are still in the lens object (x0).
void ortho_first(Context& c) {
    if (wide()) widen_canvas(c, kOrthoFirst, 0, 1, guest_float(c.x[0] + 16), guest_float(c.x[0] + 20));
}
// At main 0x23c064 (before `fsub s6, s1, s0`): s0 and s1 are left and right, x22 and x23 point at bottom and top.
void ortho_second(Context& c) {
    if (wide()) widen_canvas(c, kOrthoSecond, 0, 1, guest_float(c.x[22]), guest_float(c.x[23]));
}
// At main 0x23c15c (before `ldp s4, s5, [x19]`): s0 top, s1 bottom, s2 left and s3 right, which the tail call to 0x1f33f4 takes as the culling extents.
void ortho_frustum(Context& c) {
    if (wide()) widen_canvas(c, kOrthoFrustum, 2, 3, float_of(c.v[1][0]), float_of(c.v[0][0]));
}

// ---- the camera lenses the game has, and the apply task --------------------------------------------------------------------------------------------------------------------------

// The lens objects of the game's cameras (gfx::cam::Viewproj, +512), which the builders only run for when a camera is made or its field of view changes: recorded when the camera's
// constructor (0x23fef8) stores its lens (with the present it was made at) and forgotten when the destructors of the classes made from it (each frees it) run. A change of ratio builds
// each of them again.
std::mutex g_lens_lock;
std::map<u64, u64> g_lenses;  // lens -> the present it was recorded at
std::atomic<u64> g_lenses_rebuilt{0}, g_lenses_dropped{0}, g_lenses_spanning{0};  // (spanning: lenses whose camera lies in two host regions, which the check accepted)

// A lens the registry held that is not a camera's lens (lens_check): the first few are kept for the run report (aspect_ratio.dropped_lenses_detail), which says what the memory held.
enum class LensCheck : u32 { Valid, LensUnreadable, CameraUnreadable, CameraDoesNotHoldLens, MatricesNotTheCameras, UnknownVtable };
constexpr std::string_view kLensCheckNames[] = {"valid", "lens_unreadable", "camera_unreadable", "camera_does_not_hold_lens", "matrices_not_the_cameras", "unknown_vtable"};
struct DroppedLens {
    u64 lens = 0, camera = 0;
    LensCheck check = LensCheck::Valid;
    u64 camera_lens = 0, lens_matrix = 0, vtable = 0;  // what the memory held: [camera + 512], [lens + 64], [camera]
    HostRegion camera_region;                          // the host region (base, size, readable) of the camera's first byte
    u64 made_present = 0, present = 0;                 // when the lens was recorded and when it was dropped
};
std::vector<DroppedLens> g_dropped;
constexpr size_t kDroppedKept = 8;

constexpr u64 kPerspectiveBuilder = 0x23c304, kOrthoBuilder = 0x23bf84;  // main; the lens' type byte (+40) says which one built it last: 1 perspective, 0 orthographic

// At main 0x240018, `str x20, [x19, #512]` in the constructor: x20 is the lens.
void lens_made(Context& c) {
    const u64 present = nvn_present_count();
    std::lock_guard lock(g_lens_lock);
    g_lenses[c.x[20]] = present;
}
// At the entry of the destructors of gfx::Camera, wld::cam::MainCamera and wld::cam::Manager (cpu/patch_points.h): x0 is the camera, whose lens they free. The lock is held through a
// rebuild, so a lens is never freed under one.
void lens_freed(Context& c) {
    const u64 lens = *reinterpret_cast<const u64*>(c.x[0] + 512);
    std::lock_guard lock(g_lens_lock);
    g_lenses.erase(lens);
}

// The vtables (main offsets) a gfx::cam::Viewproj has: its own (0xebb1f0, which its constructor stores first) and those of the three classes made from it, gfx::Camera (0xebb220),
// wld::cam::MainCamera (0xecb240) and wld::cam::Manager (0xecb390): the only callers of the constructor are theirs (0x247c4c, 0x3ca8fc, 0x3cce30).
constexpr u64 kCameraVtables[] = {0xebb1f0, 0xebb220, 0xecb240, 0xecb390};
constexpr u64 kCameraSize = 520;  // up to and including the lens pointer (+512)

// How many host regions the range [address, address + size) lies in when every byte of it can be read, 0 when any cannot. A region is what VirtualQuery reports, and it ends where a mapping
// does: the guest's heap is mapped in pieces (the lens the registry dropped, in 3 of 22 runs of the live-switch command, was a camera's each of the two times its detail was recorded: 520 bytes that began in the last page of one
// view and ended in the next, both readable), and an object that crosses from one into the next is as readable as any, so each region it touches is checked.
u32 readable_regions(u64 address, u64 size) {
    if (address < 0x10000) return 0;
    u32 regions = 0;
    for (const u64 end = address + size; address < end; ++regions) {
        HostRegion region;
        if (!host_region(address, region) || !region.readable) return 0;
        address = region.base + region.size;
    }
    return regions;
}
bool readable(u64 address, u64 size) { return readable_regions(address, size) != 0; }

// Whether a recorded lens is still a camera's: the lens keeps pointers to the matrices inside its camera (the constructor 0x23fef8 stores camera + 16 and + 80 at +48 and +56, + 144 and + 208
// at +64 and +72), the camera points back at the lens (+512), and its vtable is one of the camera classes'. A lens whose camera was freed through a path the destructors' patch points do not see
// fails this, as the camera's first bytes (the vtable) are the allocator's once freed. The first check that fails is returned, with what the memory held (detail).
LensCheck lens_check(u64 lens, u64 main_base, DroppedLens& detail) {
    detail.lens = lens;
    if (!readable(lens, 80)) return LensCheck::LensUnreadable;
    detail.camera = *reinterpret_cast<const u64*>(lens + 48) - 16;
    detail.lens_matrix = *reinterpret_cast<const u64*>(lens + 64);
    const u32 regions = readable_regions(detail.camera, kCameraSize);
    if (!regions) {
        host_region(detail.camera, detail.camera_region);
        return LensCheck::CameraUnreadable;
    }
    if (regions > 1) g_lenses_spanning.fetch_add(1, std::memory_order_relaxed);
    detail.camera_lens = *reinterpret_cast<const u64*>(detail.camera + 512);
    detail.vtable = *reinterpret_cast<const u64*>(detail.camera);
    if (detail.camera_lens != lens) return LensCheck::CameraDoesNotHoldLens;
    if (detail.lens_matrix != detail.camera + 144) return LensCheck::MatricesNotTheCameras;
    for (const u64 known : kCameraVtables)
        if (detail.vtable == main_base + known) return LensCheck::Valid;
    return LensCheck::UnknownVtable;
}

// A guest address for the report: a main offset (main+0x...) when it is in the module's image, else the address as it is.
std::string address_text(u64 address, u64 main_base) {
    if (main_base && address >= main_base && address - main_base < 0x4000000) return std::format("main+0x{:x}", address - main_base);
    return std::format("0x{:x}", address);
}

// Runs the builder that last built each lens again, from the native code at a patch point: the builders are translated functions that take the lens in x0 and change the caller-saved
// registers, so every register the game holds there (the context as it is) is put back after. A lens that is not a camera's any more (lens_check) is dropped instead.
void rebuild_lenses(Context& c) {
    const Context game = c;
    const u64 main_base = guest_module_base("main");
    std::lock_guard lock(g_lens_lock);
    for (auto it = g_lenses.begin(); it != g_lenses.end();) {
        const u64 lens = it->first;
        DroppedLens detail;
        const LensCheck check = lens_check(lens, main_base, detail);
        if (check != LensCheck::Valid) {
            detail.check = check;
            detail.made_present = it->second;
            detail.present = nvn_present_count();
            if (g_dropped.size() < kDroppedKept) g_dropped.push_back(detail);
            it = g_lenses.erase(it);
            g_lenses_dropped.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        ++it;
        const bool perspective = *reinterpret_cast<const u8*>(lens + 40) == 1;
        guest_call(c, main_base + (perspective ? kPerspectiveBuilder : kOrthoBuilder), {lens});
        g_lenses_rebuilt.fetch_add(1, std::memory_order_relaxed);
    }
    c = game;
}

// At the entry of main 0x30e3a0, the per-frame apply task (x0 is the graphics manager): where a requested ratio is taken. The task compares the wanted render size (+12432 width, +12436
// height) with the current one and, when they differ, re-creates the screen targets, the output set and the post-effect chain at it, so putting the wanted width of the new ratio there is all
// the targets need (the wanted height is the game's: 900, 864, 648 or 576). The lenses follow in the same call, so the next frame's lens and targets match.
void apply(Context& c) {
    const u32 requested = g_requested.load(std::memory_order_acquire);
    if (requested == g_applied.load(std::memory_order_relaxed)) return;
    g_applied.store(requested, std::memory_order_relaxed);
    u32* wanted = reinterpret_cast<u32*>(c.x[0] + 12432);
    const u32 width = wanted[0], height = wanted[1];
    if (wide() && is_16_9(width, height)) {
        wanted[0] = aspect_ratio_wide_width(height);
        g_changed[kApply].fetch_add(1, std::memory_order_relaxed);
    } else if (!wide() && width == aspect_ratio_wide_width(height) && height * 16 % 9 == 0) {  // the width this ratio made: back to the game's own (1600 for 900)
        wanted[0] = height * 16 / 9;
        g_changed[kApply].fetch_add(1, std::memory_order_relaxed);
    }
    rebuild_lenses(c);
    g_live_changes.fetch_add(1, std::memory_order_relaxed);
}

// ---- world to screen ------------------------------------------------------------------------------------------------------------------------------------------------------------

// gfx::cam::Viewproj projects a world position to NDC (x, y, z at x1; ±1 across the picture) with main 0x2403bc and, clipping the position to the near plane first, 0x24061c. (0x2404ec is a copy
// of the first that wrappers and a camera test call.) Most callers turn the NDC into canvas units at once, x = ndc.x * 960 (centre origin, or + 960 from the left edge) as `1920 * 0.5 * ndc.x`
// or `960 * ndc.x`, and place something there: speech balloons and message windows, the battle UI (damage numbers, enemy HP, command ring, targets, icons, action commands), the party
// selector. At 21:9 the picture is 2560 canvas units wide, so a world point at ndc.x is at 1280 * ndc.x: for those callers (the table, found by reading each one: knowledge/README.md) the
// stored x is scaled by 4/3, and everything they do with the result is right unchanged. The callers that only test or use the NDC are left alone, since ±1 is the wide picture's edge too:
// on-screen tests (in NDC or in canvas units), the sound pan, the effect emitters' render-size pixel positions, the callers that use y only or throw the result away.
constexpr float kWideNdcScale = kWideCanvasHalfWidth / kCanvasHalfWidth;
// The addresses after the calls (main offsets, sorted) of those callers: 0x2403bc's (0x2312dc and 0x231f5c place the iris fade's centre on Mario), then 0x24061c's (0x29c00c and 0x29c250 are
// msg::Message's, 0x29d754, 0x29f0e4 and 0x2a3e74 its neighbours').
constexpr u32 kConverters[] = {
    0x2312dc, 0x231f5c, 0x29c00c, 0x29c250, 0x29d754, 0x29f0e4, 0x2a3e74, 0x6a1ebc, 0x762d4c, 0x78c1fc, 0x7cd42c, 0x7cd498, 0x7cd698, 0x7cd9e4, 0x7d0800, 0x7d087c, 0x7d8b70, 0x7d8e64, 0x7dbffc, 0x7e583c,
    0x7e8b70, 0x7e8d4c, 0x7f177c, 0x80036c, 0x80050c, 0x8007b0, 0x80093c, 0x800b9c, 0x80dabc, 0x80db4c, 0x81ff58, 0x832bd0, 0x833710, 0x833f18, 0x83dcc4, 0x83ddac, 0x83de08, 0x86c808,
    0x86d39c, 0x86dc78, 0x9b1054, 0xabe22c,
};

// At main 0x2404dc (0x2403bc), 0x24085c and 0x2408e4 (0x24061c), before the `str q2, [x1]` (q3 at the last) that stores the NDC: v2 (v3) holds it, and x30 is still the caller's return address
// (none of the functions has a frame).
void scale_ndc(Context& c, Point point, unsigned vector_register) {
    if (!wide()) return;
    static const u64 main_base = guest_module_base("main");
    const u64 offset = c.x[30] - main_base;
    if (offset > 0xFFFFFFFFull || !std::binary_search(std::begin(kConverters), std::end(kConverters), static_cast<u32>(offset))) return;
    set_float(c.v[vector_register], float_of(c.v[vector_register][0]) * kWideNdcScale);
    g_changed[point].fetch_add(1, std::memory_order_relaxed);
}
void ndc_view(Context& c) { scale_ndc(c, kNdcView, 2); }
void ndc_clip_a(Context& c) { scale_ndc(c, kNdcClipA, 2); }
void ndc_clip_b(Context& c) { scale_ndc(c, kNdcClipB, 3); }

// ---- screen limits --------------------------------------------------------------------------------------------------------------------------------------------------------------

// The code that keeps a placed element on the screen clamps its canvas x to the canvas edges (±960) less a margin. At 21:9 the screen is the wide canvas: each of those edges (a float or the
// bits of one in a register) becomes ±1280; the margin is the game's. A register that holds anything else is left alone.
bool widen_edge(float& value, bool right) {
    if (value != (right ? kCanvasHalfWidth : -kCanvasHalfWidth)) return false;
    value = right ? kWideCanvasHalfWidth : -kWideCanvasHalfWidth;
    return true;
}
void widen_edge_register(Context& c, Point point, unsigned vector_register, bool right) {
    if (!wide()) return;
    float value = float_of(c.v[vector_register][0]);
    if (!widen_edge(value, right)) return;
    set_float(c.v[vector_register], value);
    g_changed[point].fetch_add(1, std::memory_order_relaxed);
}
void widen_edge_bits(Context& c, Point point, unsigned general_register, bool right) {
    if (!wide()) return;
    float value = std::bit_cast<float>(static_cast<u32>(c.x[general_register]));
    if (!widen_edge(value, right)) return;
    c.x[general_register] = std::bit_cast<u32>(value);
    g_changed[point].fetch_add(1, std::memory_order_relaxed);
}
// Both edges are in registers: the left in the first, the right in the second.
void widen_edges(Context& c, Point point, unsigned left_register, unsigned right_register) {
    if (!wide()) return;
    float left = float_of(c.v[left_register][0]), right = float_of(c.v[right_register][0]);
    if (!widen_edge(left, false) || !widen_edge(right, true)) return;
    set_float(c.v[left_register], left);
    set_float(c.v[right_register], right);
    g_changed[point].fetch_add(1, std::memory_order_relaxed);
}

// At main 0x6a1f3c, before the `fmax s0, s1, s0` of the balloon update (0x6a1d00): s1 is its canvas x, s0 the lower limit, -850 (960 less 110); the upper limit, 850, is in w8 for the `fmov s1, w8`
// that follows. The limits become ±1170, 110 inside the wide canvas.
void balloon_limit(Context& c) {
    if (!wide() || float_of(c.v[0][0]) != -850.0f || static_cast<u32>(c.x[8]) != std::bit_cast<u32>(850.0f)) return;
    set_float(c.v[0], -1170.0f);
    c.x[8] = std::bit_cast<u32>(1170.0f);
    g_changed[kBalloonLimit].fetch_add(1, std::memory_order_relaxed);
}
// At main 0x83dc10 (UIDamage's update) and 0x7ff910 (UIAC's, the judgement texts), before `fadd s10, s0, s1` / `fadd s8, s0, s1`: s1 is -960 and s2 960; the limits are these less the game's
// margins (DAMAGE_UI_LIMIT_SCREEN_LEFT_RIGHT, NICE_LIMIT_SCREEN_LEFT_RIGHT).
void damage_limit(Context& c) { widen_edges(c, kDamageLimit, 1, 2); }
void judgement_limit(Context& c) { widen_edges(c, kJudgementLimit, 1, 2); }
// msg::Message's update (0x29bbd4) tests whether its window's anchor is on the screen: before the two `fmov s0, w9` at 0x29c130 and 0x29c140, w9 is -960 and 960 as bits.
void message_visible_left(Context& c) { widen_edge_bits(c, kMessageVisibleLeft, 9, false); }
void message_visible_right(Context& c) { widen_edge_bits(c, kMessageVisibleRight, 9, true); }
// Two message window functions clamp the window's x: 0x29d484 before `fadd s2, s8, s2` (s2 -960, s3 960, s8 the margin) and 0x2a3ce4 before `fmaxnm s0, s0, s2` (s2 -960) and before
// `fminnm s0, s0, s2` (s2 960).
void message_limit(Context& c) { widen_edges(c, kMessageLimit, 2, 3); }
void message_limit_left(Context& c) { widen_edge_register(c, kMessageLimitLeft, 2, false); }
void message_limit_right(Context& c) { widen_edge_register(c, kMessageLimitRight, 2, true); }

// ---- UI models -------------------------------------------------------------------------------------------------------------------------------------------------------------------

// ui::UI::Update (main 0x2eafe8) writes each UI model's node matrix every frame: four vectors, the images of the x, y and z axes and the translation, which the model's bones and panes (their c10)
// are placed by. A ui::UI is named (the registry name, a char* at +48: "Fade", "Info_Status"). At 0x2eb770 (the root model: x19 the UI, v6, v17, v4 the axes, v0 the translation, before they are
// stored at x9 + 64) and at 0x2eba54 (a model bound to a locator of the root: x22 the map node, whose key object has the locator's name at +160; v16, v17, v4, v0) this is the place to move or widen
// a whole model: x of all four vectors times s widens it about the canvas centre, and adding to x of the translation moves it.
const char* ui_name(const Context& c) { return reinterpret_cast<const char*>(*reinterpret_cast<const u64*>(c.x[19] + 48)); }
bool name_is(const char* name, std::string_view expected) { return name && std::strncmp(name, expected.data(), expected.size()) == 0 && name[expected.size()] == 0; }
void scale_x(V128& reg, float scale) { set_float(reg, float_of(reg[0]) * scale); }

// Flat plates that cover the 16:9 canvas (±970 by ±550 vertices, an 8x8 texture): the menu dim and the screen flash, which are a model of nothing else. At 21:9 they cover the wide canvas.
bool is_flat_plate(const char* name) { return name_is(name, "Fade") || name_is(name, "Screen_Flash"); }

// HUD that the game anchors to the left or the right edge of its 16:9 canvas, one side only (a layout with both sides in one model, the status bar, is left centred, as are the menus and the
// battle HUD): at 21:9 the whole model moves to the same edge of the wider picture, so its distance from the screen edge is the game's. The shift is added to the x of the translation row,
// which the game rebuilds from scratch each frame, so it is never accumulated, and the children bound to the model's locators (whose matrices come from this one) move with it. Each model is
// named by its registry name: the map-name banner (ui::hud::Caption), the key sheet at the bottom right (Skip, Status), the new-mail popup (Incoming), the timer (Timer), the D-pad hint at the
// bottom left (KpaUI's Info_Status_Key, when it is a root model of its own: in the field it is bound to the status bar's locator, below) and the puni counter (PuniCounter).
constexpr float kEdgeShift = kWideCanvasHalfWidth - kCanvasHalfWidth;  // the wide canvas reaches 320 units further than the game's
struct EdgeShift {
    std::string_view name;
    float shift;
};
constexpr EdgeShift kEdgeShifts[] = {{"Info_Place_Sub", kEdgeShift}, {"Info_System_Key", kEdgeShift}, {"Info_NewMail", kEdgeShift}, {"Info_Timer", kEdgeShift}, {"Info_Status_Key", -kEdgeShift}, {"Info_Puni", -kEdgeShift}};
// ui::hud::Telop (the script's OpenTelop banner, layout "Info_Place": the ui::UI is embedded at +112 of the object, the vtable main 0xef3480) slides in from the right unless its posIndex
// (+508: 1 is the left, anything else, 3 by default, the right: main 0x9936fc and 0x9938e8) says the left.
constexpr u64 kTelopVtable = 0xef3480;
float telop_shift(const Context& c) {
    static const u64 main_base = guest_module_base("main");
    const u64 owner = c.x[19] - 112;
    if (!readable(owner, 512) || *reinterpret_cast<const u64*>(owner) != main_base + kTelopVtable) return 0.0f;
    return *reinterpret_cast<const u32*>(owner + 508) == 1 ? -kEdgeShift : kEdgeShift;
}

// The pause menu's pages are root models too (MainMenu_Mario, _Party, _Item, _Badge, _Log, _Setting and their units MainMenu_Item_Unit and the like; not the Journal's sub-pages, whose x is
// the scroll of a map or a list): the game's code slides the page being shown in from 1920 to the side to 0 and the page it replaces from 0 to -+1920, where it stays. The pages are 1780 wide, so a page parked there is outside the 16:9 canvas (from 1030) and, at
// 21:9, 250 units of it show at the edge. The x of such a model is pushed out beyond 900 from the centre, by up to 320 at 1920 (a place 1920 away is 2240 away, 1350 from its page's near
// edge), and is the game's inside: the page at rest, and the units at their own offsets from it, are where the game puts them.
constexpr float kPageInner = 900.0f, kPageOuter = 1920.0f;
bool is_menu_page(const char* name) {
    if (!name || std::strncmp(name, "MainMenu_", 9) != 0) return false;
    const std::string_view rest(name + 9);
    for (const std::string_view page : {"Mario", "Party", "Item", "Badge", "Log", "Setting"})
        if (rest == page) return true;
    return rest.ends_with("_Unit");
}
float page_push(float x) {
    const float distance = std::abs(x);
    if (distance <= kPageInner) return x;
    const float push = (std::min(distance, kPageOuter) - kPageInner) / (kPageOuter - kPageInner) * kEdgeShift;
    return x < 0 ? x - push : x + push;
}

void ui_node(Context& c) {
    if (!wide()) return;
    const char* name = ui_name(c);
    if (is_menu_page(name)) {
        const float x = float_of(c.v[0][0]), pushed = page_push(x);
        if (pushed == x) return;
        set_float(c.v[0], pushed);
        g_changed[kUiNode].fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (is_flat_plate(name)) {
        for (const unsigned reg : {6u, 17u, 4u, 0u}) scale_x(c.v[reg], kWideNdcScale);
        g_changed[kUiNode].fetch_add(1, std::memory_order_relaxed);
        return;
    }
    float shift = 0.0f;
    if (name_is(name, "Info_Place"))
        shift = telop_shift(c);
    else
        for (const EdgeShift& edge : kEdgeShifts)
            if (name_is(name, edge.name)) {
                shift = edge.shift;
                break;
            }
    if (shift == 0.0f) return;
    // Keep the movie's skip prompt on the original picture, inside the soft side fill.
    if (name_is(name, "Info_System_Key") && opening_skip_prompt_showing()) return;
    set_float(c.v[0], float_of(c.v[0][0]) + shift);
    g_changed[kUiNode].fetch_add(1, std::memory_order_relaxed);
}

// Model bound to a locator of another. The two key strips of Unit_Status_Key on the status layout's Lct_KeyAssign_1 and _2 are parked at x -1235 (550 wide, so right edge -960, just outside the
// 16:9 canvas) while hidden and slide in from there. They are anchored to the left edge: at 21:9 they move 320 with it, so they stay hidden, and slide in to the wide picture's edge. The D-pad
// hint at the bottom left of the field (Info_Status_Key: the four page names around a D-pad, IO at (-732, -410)) is the model on Lct_Key; it too is anchored to the left edge. The status bar
// itself (Info_Status), whose locators these are, stays centred: its HP, FP, SP and coin units are spread over the whole 1920.
constexpr float kLeftEdge = -(kWideCanvasHalfWidth - kCanvasHalfWidth);
struct LocatorShift {
    std::string_view ui, locator;
    float shift;
};
constexpr LocatorShift kLocatorShifts[] = {{"Info_Status", "Lct_KeyAssign_1", kLeftEdge}, {"Info_Status", "Lct_KeyAssign_2", kLeftEdge}, {"Info_Status", "Lct_Key", kLeftEdge}};
void ui_locator(Context& c) {
    if (!wide()) return;
    const u64 key = *reinterpret_cast<const u64*>(c.x[22] + 32);
    if (!key) return;
    const char* locator = reinterpret_cast<const char*>(*reinterpret_cast<const u64*>(key + 160));
    const char* name = ui_name(c);
    for (const LocatorShift& shift : kLocatorShifts)
        if (name_is(name, shift.ui) && name_is(locator, shift.locator)) {
            set_float(c.v[0], float_of(c.v[0][0]) + shift.shift);
            g_changed[kUiLocator].fetch_add(1, std::memory_order_relaxed);
            return;
        }
}

// ---- scroll lists ---------------------------------------------------------------------------------------------------------------------------------------------------------------

// A scrolling list is clipped by a gfx::models::ScissorObj (vtable main 0xef1fb0), whose rectangle the game keeps in a 1920 by 1080 reference space (ints at +1576 to +1588) and maps onto
// its scene's target by the target's width over 1920 and height over 1080 (0x9618a0, in its update). ui::UI::Update's tail (main 0x2ebd70 to 0x2ebe30) makes the rectangle from the
// world positions of the list's two corner nodes (the locators Lct_ScissorTop and Lct_ScissorBottom, in canvas units, centre origin) by adding 960 and 540 and clamping it to 0 .. 1920 and
// 0 .. 1080. At 21:9 the target is 2560 by 1080 for a canvas of 2560 by 1080 units: the mapping stretches the reference space 4/3 across it, but the canvas is not stretched, so a canvas x is
// at 0.75 * x + 960 in the reference space (x + 1280 pixels), not at x + 960 (1.33 * x + 1280). Before the first use of the corners' x (main 0x2ebd70, v0 and v2 hold the two corner nodes'
// translation rows, lane 0 the x) both are scaled by 0.75; the clamps then are the target's edges, and the handheld target (1706 by 720) maps the same way. Everything else that has a
// ScissorObj (message windows and the like) keeps adding 960 to a canvas x and is left alone: their rectangle is 4/3 as wide as the window, about its centre.
void scissor_nodes(Context& c) {
    if (!wide()) return;
    scale_x(c.v[0], 1.0f / kWideNdcScale);
    scale_x(c.v[2], 1.0f / kWideNdcScale);
    g_changed[kScissorNodes].fetch_add(1, std::memory_order_relaxed);
}

// ---- fades -------------------------------------------------------------------------------------------------------------------------------------------------------------------------

// fade::FadeSubModel (vtable main 0xeb9f88) is every fade the game makes from a model of its own, named in data/param/data_param_fade.elf: the cutscene's black bars (cinema_out, cinema_in
// and the _2d pair: ui/cmn/Trans_Cinema), the red curtain of a scene change and of the file select (OFF_d_maku_down and _up, OFF_d_maku_center_*: ui/cmn/OFF_d_maku_*), the iris (mario_out,
// spot_out and so on), the battle start (btl_start_*), the pipe (OFF_dokan_*). Its model is not a ui::UI of the registry: the fade (x19; the fade's name is the char* at +88 and its model, a
// 2368-byte object like a UI's root model, the pointer at +168) places it by three properties of the model's, the translation (+1720, "SetTranslateVec3": 0x231e7c sets it every tick),
// the rotation (+1712) and the node matrix (+1704, "SetMtx43", which a ui::UI writes every frame and nothing writes for a fade: the model's own default). The bars and the curtain are drawn
// for the 16:9 canvas, +-960 wide, from the centre: at 21:9 the world shows beside them. Both are flat, so the node matrix's x axis is made 4/3 as long (the same as the menu dim) and
// they cover the wide canvas. The pipe's animated vertices need the original model transform (aspect_ratio_shape_fit below). The circular iris stays at its original scale.
std::atomic<bool> g_fade_widened{false};  // a fade model's matrix was widened (a switch back to 16:9 puts the ones still alive back)
// The names of the fades that ran at 21:9 (the report's fade_names_seen: which of the game's fades a run met, the iris among them), kept without allocating on the game thread.
constexpr u32 kFadeNamesKept = 24, kFadeNameLength = 32;
char g_fade_names[kFadeNamesKept][kFadeNameLength];
std::atomic<u32> g_fade_name_count{0};
void note_fade(const char* name) {
    const u32 count = g_fade_name_count.load(std::memory_order_relaxed);
    for (u32 i = 0; i < count; ++i)
        if (std::strncmp(g_fade_names[i], name, kFadeNameLength - 1) == 0) return;
    if (count >= kFadeNamesKept) return;
    std::strncpy(g_fade_names[count], name, kFadeNameLength - 1);
    g_fade_name_count.store(count + 1, std::memory_order_release);
}
bool fade_covers_screen(const char* name) {
    if (!name) return false;
    const std::string_view text(name);
    return text.starts_with("cinema_") || text.starts_with("OFF_d_maku");
}
// At main 0x2321d0, in 0x231e7c (FadeSubModel's placement, run when the fade starts and on each tick): x19 the fade, the end of the function, whichever way the translation was set.
void fade_model(Context& c) {
    if (!wide() && !g_fade_widened.load(std::memory_order_relaxed)) return;
    const u64 fade = c.x[19];
    const char* name = *reinterpret_cast<const char* const*>(fade + 88);
    if (name && wide()) note_fade(name);
    if (!fade_covers_screen(name)) return;
    const u64 model = *reinterpret_cast<const u64*>(fade + 168);
    if (!model) return;
    const u64 node = *reinterpret_cast<const u64*>(model + 1704);
    if (!node) return;
    float* axis_x = reinterpret_cast<float*>(node + 64);  // the node matrix's first row (the x axis's image), x
    const float want = wide() ? kWideNdcScale : 1.0f;
    if (*axis_x == want || (*axis_x != 1.0f && *axis_x != kWideNdcScale)) return;
    *axis_x = want;
    **reinterpret_cast<u8**>(node + 40) = 1;  // the model's dirty flag, as every write of a property sets it
    if (wide()) g_fade_widened.store(true, std::memory_order_relaxed);
    g_changed[kFadeModel].fetch_add(1, std::memory_order_relaxed);
}

// The iris fade (fade::FadeSubModel again: 0x231164 when it starts, 0x231e7c on each tick) puts its centre on Mario's screen position, which it makes from the NDC like the converters above
// (the two call sites are in that table) and clamps to 100 .. 1820 across the 0 .. 1920 canvas, 100 inside each edge. At 21:9 the canvas reaches 320 further each way: before the fmaxnm
// (0x2313c0, 0x2320f4: s1 is 100) and the fminnm (0x2313c8, 0x2320fc: s3 is 1820) the limits become -220 and 2140. The instruction after the fminnm clamps the centre's y with the same s1
// (100 .. 980 of 1080), so the right limit's point, where x is done with it, puts the game's 100 back.
void iris_limit(Context& c, Point point, unsigned vector_register, float game, float wide_limit) {
    if (!wide() || float_of(c.v[vector_register][0]) != game) return;
    set_float(c.v[vector_register], wide_limit);
    g_changed[point].fetch_add(1, std::memory_order_relaxed);
}
constexpr float kIrisLeft = 100.0f, kIrisRight = 1820.0f;
void iris_right(Context& c, Point point) {
    iris_limit(c, point, 3, kIrisRight, kIrisRight + kEdgeShift);
    if (wide() && float_of(c.v[1][0]) == kIrisLeft - kEdgeShift) set_float(c.v[1], kIrisLeft);  // (only the left point makes that value)
}
void iris_left_start(Context& c) { iris_limit(c, kIrisLeftStart, 1, kIrisLeft, kIrisLeft - kEdgeShift); }
void iris_right_start(Context& c) { iris_right(c, kIrisRightStart); }
void iris_left_place(Context& c) { iris_limit(c, kIrisLeftPlace, 1, kIrisLeft, kIrisLeft - kEdgeShift); }
void iris_right_place(Context& c) { iris_right(c, kIrisRightPlace); }

// ---- the sides of a 16:9 picture -------------------------------------------------------------------------------------------------------------------------------------------

// At main 0x30e1c0, the `bl 0x1ff320` of the render task (0x30dcac) that clears the output set (the picture the UI draws into and the window shows) to the colour the set holds, which is gray
// (0.5, 0.5, 0.5, 1) in s0 to s3. The game draws a whole 16:9 picture over it, so it is never seen; at 21:9 the sides of what the game draws only in a 16:9 picture (the file select's
// stage, a scene change in flight) show it, so it is black there: the sides the game never draws (DESIGN.txt section 12).
void output_clear(Context& c) {
    if (!wide() || float_of(c.v[0][0]) != 0.5f || float_of(c.v[1][0]) != 0.5f || float_of(c.v[2][0]) != 0.5f) return;
    for (const unsigned reg : {0u, 1u, 2u}) set_float(c.v[reg], 0.0f);
    g_changed[kOutputClear].fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

AspectFit aspect_ratio_shape_fit(const Context& c) {
    if (!wide()) return AspectFit::Original;
    // At the shape bind in 0x2665c8, x23 holds the model and w19 the part.
    // Both BFRES resources (FMDL and FSHP) point at a length-prefixed name at +8.
    static const u64 main_base = guest_module_base("main");
    if (c.x[30] - main_base != 0x26672c) return AspectFit::Original;
    const auto resource_name = [](u64 resource) -> std::string_view {
        if (!resource) return {};
        const auto* name = *reinterpret_cast<const u16* const*>(resource + 8);
        return name ? std::string_view(reinterpret_cast<const char*>(name + 1), *name) : std::string_view{};
    };
    const auto model = resource_name(*reinterpret_cast<const u64*>(c.x[23] + 0x600));
    // The sky, ground and five hills share a stage. The cast, curtains, logo and lettering are separate models.
    if (model == "Mobj_TitleBG") return AspectFit::Cover;
    // The pipe draws the captured room and its black backing from the first frame, before the fade's node update takes effect.
    // Scaling the node moves the paper's base vertices without scaling their baked displacements.
    if (model == "Capt_DokanMove") return AspectFit::Capture;
    // The wind interaction first displays a full-screen copy of the room.
    // Only part zero covers the canvas. The peeled paper uses the projected
    // outline of the original wall and must keep its position and width.
    if (model == "Capt_CLDA" && static_cast<u32>(c.x[19]) == 0) return AspectFit::Capture;
    if (model == "Movie") return AspectFit::ExtendSides;
    if (model != "Nin_Logo" && model != "IS_Logo") return AspectFit::Original;
    // The logo itself is a separate shape drawn over this solid plate.
    const u64 shapes = *reinterpret_cast<const u64*>(c.x[23] + 0x640);
    const auto part = resource_name(*reinterpret_cast<const u64*>(shapes + 0x70 * u64{static_cast<u32>(c.x[19])}));
    return part == "BG__Mt_BG" ? AspectFit::ExtendSides : AspectFit::Original;
}

std::string_view aspect_ratio_name(AspectRatio ratio) { return ratio == AspectRatio::Ratio21x9 ? "21:9" : "16:9"; }

bool aspect_ratio_parse(std::string_view name, AspectRatio& out) {
    for (const AspectRatio r : {AspectRatio::Ratio16x9, AspectRatio::Ratio21x9})
        if (name == aspect_ratio_name(r)) {
            out = r;
            return true;
        }
    return false;
}

u32 aspect_ratio_wide_width(u32 height) { return static_cast<u32>((u64{height} * 64 + 27) / 54 * 2); }  // 2 * round(height * 32 / 27)

void aspect_ratio_install(AspectRatio initial) {
    g_requested.store(static_cast<u32>(initial));
    g_applied.store(static_cast<u32>(initial));
    patch_point_set(kIndex[kDockedSize], &docked_size);
    patch_point_set(kIndex[kHandheldSize], &handheld_size);
    patch_point_set(kIndex[kModeSize], &mode_size);
    patch_point_set(kIndex[kOutputSize], &output_size);
    patch_point_set(kIndex[kWindowCrop], &window_crop);
    patch_point_set(kIndex[kOutputViewport], &output_viewport);
    patch_point_set(kIndex[kSceneWidth], &scene_width);
    patch_point_set(kIndex[kCaptureWidth], &capture_width);
    patch_point_set(kIndex[kBlurSize], &blur_size);
    patch_point_set(kIndex[kLens], &lens);
    patch_point_set(kIndex[kViewFrustum], &view_frustum);
    patch_point_set(kIndex[kOrthoFirst], &ortho_first);
    patch_point_set(kIndex[kOrthoSecond], &ortho_second);
    patch_point_set(kIndex[kOrthoFrustum], &ortho_frustum);
    patch_point_set(kIndex[kLensMade], &lens_made);
    for (const Point point : {kCameraDestroyed, kCameraDeleted, kMainCameraDestroyed, kCameraManagerDestroyed}) patch_point_set(kIndex[point], &lens_freed);
    patch_point_set(kIndex[kApply], &apply);
    patch_point_set(kIndex[kNdcView], &ndc_view);
    patch_point_set(kIndex[kNdcClipA], &ndc_clip_a);
    patch_point_set(kIndex[kNdcClipB], &ndc_clip_b);
    patch_point_set(kIndex[kBalloonLimit], &balloon_limit);
    patch_point_set(kIndex[kDamageLimit], &damage_limit);
    patch_point_set(kIndex[kJudgementLimit], &judgement_limit);
    patch_point_set(kIndex[kMessageVisibleLeft], &message_visible_left);
    patch_point_set(kIndex[kMessageVisibleRight], &message_visible_right);
    patch_point_set(kIndex[kMessageLimit], &message_limit);
    patch_point_set(kIndex[kMessageLimitLeft], &message_limit_left);
    patch_point_set(kIndex[kMessageLimitRight], &message_limit_right);
    patch_point_set(kIndex[kUiNode], &ui_node);
    patch_point_set(kIndex[kUiLocator], &ui_locator);
    patch_point_set(kIndex[kOutputClear], &output_clear);
    patch_point_set(kIndex[kScissorNodes], &scissor_nodes);
    patch_point_set(kIndex[kFadeModel], &fade_model);
    patch_point_set(kIndex[kIrisLeftStart], &iris_left_start);
    patch_point_set(kIndex[kIrisRightStart], &iris_right_start);
    patch_point_set(kIndex[kIrisLeftPlace], &iris_left_place);
    patch_point_set(kIndex[kIrisRightPlace], &iris_right_place);
}

void aspect_ratio_set(AspectRatio ratio) { g_requested.store(static_cast<u32>(ratio), std::memory_order_release); }

AspectRatio aspect_ratio_get() { return static_cast<AspectRatio>(g_applied.load(std::memory_order_relaxed)); }

void aspect_ratio_report(JsonWriter& json) {
    json.key("aspect_ratio").begin_object();
    json.field("ratio", aspect_ratio_name(aspect_ratio_get())).field("requested", aspect_ratio_name(static_cast<AspectRatio>(g_requested.load()))).field("live_changes_applied", g_live_changes.load());
    {
        std::lock_guard lock(g_lens_lock);
        json.field("lenses_known", g_lenses.size());
    }
    {
        json.key("fade_names_seen").begin_array();
        const u32 count = g_fade_name_count.load(std::memory_order_acquire);
        for (u32 i = 0; i < count; ++i) json.value(std::string_view(g_fade_names[i]));
        json.end_array();
    }
    json.field("lens_rebuilds", g_lenses_rebuilt.load()).field("lenses_dropped", g_lenses_dropped.load()).field("lens_checks_spanning_regions", g_lenses_spanning.load());
    {
        // The first eight lenses the registry dropped: each lens and its camera (main+0x... in the module's image, else the address), the check that failed, what [camera + 512], [lens + 64]
        // and the camera's first word (the vtable) held, the host region the camera's first byte lies in, and the presents the lens was recorded and dropped at.
        std::lock_guard lock(g_lens_lock);
        const u64 main_base = guest_module_base("main");
        json.key("dropped_lenses_detail").begin_array();
        for (const DroppedLens& d : g_dropped)
            json.begin_object()
                .field("lens", address_text(d.lens, main_base))
                .field("camera", address_text(d.camera, main_base))
                .field("check", kLensCheckNames[static_cast<u32>(d.check)])
                .field("camera_lens", address_text(d.camera_lens, main_base))
                .field("lens_matrix", address_text(d.lens_matrix, main_base))
                .field("vtable", address_text(d.vtable, main_base))
                .field("made_present", d.made_present)
                .field("present", d.present)
                .field("camera_region", std::format("0x{:x}+0x{:x} readable {}", d.camera_region.base, d.camera_region.size, d.camera_region.readable))
                .end_object();
        json.end_array();
    }
    json.key("patch_points").begin_array();
    for (u32 i = 0; i < kPointCount; ++i) {
        json.begin_object().field("name", kPatchPoints[kIndex[i]].name).field("hits", patch_point_hits(kIndex[i]));
        if (i != kLensMade && (i < kCameraDestroyed || i > kCameraManagerDestroyed)) json.field("values_changed", g_changed[i].load());  // (those two only keep the list of lenses)
        json.end_object();
    }
    json.end_array().end_object();
}

}  // namespace ttyd
