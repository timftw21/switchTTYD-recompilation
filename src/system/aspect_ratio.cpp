// The aspect-ratio enhancement (system/aspect_ratio.h).

#include "system/aspect_ratio.h"

#include <atomic>
#include <bit>
#include <cstring>
#include <mutex>
#include <set>

#include "cpu/dispatch_hook.h"
#include "cpu/patch_points.h"
#include "system/native.h"

namespace ttyd {

namespace {

// The ratio the game draws at (`applied`, which every handler follows) and the one asked for (`requested`, which only the apply task reads): the game changes `applied` at one place,
// the start of its apply task on the game thread, where the targets and the lenses change together.
std::atomic<u32> g_requested{static_cast<u32>(AspectRatio::Ratio16x9)};
std::atomic<u32> g_applied{static_cast<u32>(AspectRatio::Ratio16x9)};
std::atomic<u64> g_live_changes{0};

bool wide() { return g_applied.load(std::memory_order_relaxed) == static_cast<u32>(AspectRatio::Ratio21x9); }

// The patch points of this file (cpu/patch_points.h has their addresses and what each instruction does).
enum Point : u32 { kDockedSize, kHandheldSize, kModeSize, kOutputSize, kWindowCrop, kOutputViewport, kSceneWidth, kLens, kOrthoFirst, kOrthoSecond, kOrthoFrustum, kLensMade, kCameraDestroyed, kCameraDeleted, kMainCameraDestroyed, kCameraManagerDestroyed, kApply, kPointCount };
constexpr u32 kIndex[kPointCount] = {
    patch_point_index("aspect_ratio_docked_size"),   patch_point_index("aspect_ratio_handheld_size"), patch_point_index("aspect_ratio_mode_size"), patch_point_index("aspect_ratio_output_size"), patch_point_index("aspect_ratio_window_crop"), patch_point_index("aspect_ratio_output_viewport"), patch_point_index("aspect_ratio_scene_width"),
    patch_point_index("aspect_ratio_lens"),          patch_point_index("aspect_ratio_ortho_first"),   patch_point_index("aspect_ratio_ortho_second"), patch_point_index("aspect_ratio_ortho_frustum"),
    patch_point_index("aspect_ratio_lens_made"),
    patch_point_index("aspect_ratio_camera_destroyed"), patch_point_index("aspect_ratio_camera_deleted"), patch_point_index("aspect_ratio_main_camera_destroyed"), patch_point_index("aspect_ratio_camera_manager_destroyed"),
    patch_point_index("aspect_ratio_apply")};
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

// At main 0x33159c, before `scvtf s0, w8` in the width getter (0x331554) of the scenes that draw into the output set: w8 is their width, 3840, 1920 or 1280, which they make their viewport
// from together with the height getter's. The height is the width's 16:9 (a scene with a size of its own, which the getter returns before this, is not touched).
void scene_width(Context& c) {
    if (!wide()) return;
    const u32 width = static_cast<u32>(c.x[8]);
    if (width % 16 != 0) return;
    c.x[8] = aspect_ratio_wide_width(width / 16 * 9);
    g_changed[kSceneWidth].fetch_add(1, std::memory_order_relaxed);
}

// ---- the lenses ---------------------------------------------------------------------------------------------------------------------------------------------------------------

constexpr u32 kAspect16x9 = 0x3fe38e39;  // 16/9 as a float, which the perspective lens objects of the game's cameras hold at +32 (the 3D camera's, among others)
constexpr float kAspect21x9 = 64.0f / 27.0f;

// At main 0x23c488, after `ldr s2, [x19, #32]` in the perspective lens builder (0x23c304): s2 is the aspect it forms the projection and the culling frustum from. The vertical field of view
// is the lens's own, so a wider aspect shows more to the sides. The lens object's memory is not written (it keeps 16/9, so a switch back is a rebuild of the same lens).
void lens(Context& c) {
    if (!wide() || static_cast<u32>(c.v[2][0]) != kAspect16x9) return;
    set_float(c.v[2], kAspect21x9);
    g_changed[kLens].fetch_add(1, std::memory_order_relaxed);
}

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
// constructor (0x23fef8) stores its lens and forgotten when the destructors of the classes made from it (each frees it) run. A change of ratio builds each of them again.
std::mutex g_lens_lock;
std::set<u64> g_lenses;
std::atomic<u64> g_lenses_rebuilt{0};

constexpr u64 kPerspectiveBuilder = 0x23c304, kOrthoBuilder = 0x23bf84;  // main; the lens' type byte (+40) says which one built it last: 1 perspective, 0 orthographic

// At main 0x240018, `str x20, [x19, #512]` in the constructor: x20 is the lens.
void lens_made(Context& c) {
    std::lock_guard lock(g_lens_lock);
    g_lenses.insert(c.x[20]);
}
// At the entry of the destructors of gfx::Camera, wld::cam::MainCamera and wld::cam::Manager (cpu/patch_points.h): x0 is the camera, whose lens they free. The lock is held through a
// rebuild, so a lens is never freed under one.
void lens_freed(Context& c) {
    const u64 lens = *reinterpret_cast<const u64*>(c.x[0] + 512);
    std::lock_guard lock(g_lens_lock);
    g_lenses.erase(lens);
}

// Runs the builder that last built each lens again, from the native code at a patch point: the builders are translated functions that take the lens in x0 and change the caller-saved
// registers, so every register the game holds there (the context as it is) is put back after.
void rebuild_lenses(Context& c) {
    const Context game = c;
    const u64 main_base = guest_module_base("main");
    std::lock_guard lock(g_lens_lock);
    for (const u64 lens : g_lenses) {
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

}  // namespace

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
    patch_point_set(kIndex[kLens], &lens);
    patch_point_set(kIndex[kOrthoFirst], &ortho_first);
    patch_point_set(kIndex[kOrthoSecond], &ortho_second);
    patch_point_set(kIndex[kOrthoFrustum], &ortho_frustum);
    patch_point_set(kIndex[kLensMade], &lens_made);
    for (const Point point : {kCameraDestroyed, kCameraDeleted, kMainCameraDestroyed, kCameraManagerDestroyed}) patch_point_set(kIndex[point], &lens_freed);
    patch_point_set(kIndex[kApply], &apply);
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
    json.field("lens_rebuilds", g_lenses_rebuilt.load());
    json.key("patch_points").begin_array();
    for (u32 i = 0; i < kPointCount; ++i) {
        json.begin_object().field("name", kPatchPoints[kIndex[i]].name).field("hits", patch_point_hits(kIndex[i]));
        if (i != kLensMade && (i < kCameraDestroyed || i > kCameraManagerDestroyed)) json.field("values_changed", g_changed[i].load());  // (those two only keep the list of lenses)
        json.end_object();
    }
    json.end_array().end_object();
}

}  // namespace ttyd
