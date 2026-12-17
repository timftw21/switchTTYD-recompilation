#pragma once
// Patch points run just before a chosen guest instruction. Ordinary handlers can read and change registers through Context.
// Branch predicates see only host state and can skip to a fixed block within the same function. Without a handler execution
// continues at the original instruction. `recompile --stage all` changes only the affected shards and rejects unknown sites.
//
// Not included by cpu/guest.h (the precompiled header of every shard): changing this file does not rebuild the guest code by itself.

#include <cstddef>
#include <string_view>

#include "cpu/context.h"

namespace ttyd {

struct PatchPoint {
    const char* module;  // the module's name ("main")
    u64 offset;          // the instruction's offset in the module
    const char* name;    // what patch_point_index finds it by
    bool replace_function = false;  // at a function entry: return if the native handler ran
    u64 branch_target = 0;         // optional forward edge to another block in this function
};

// The list (a point's index is its place in it). Each entry names its user and what the registers hold there.
inline constexpr PatchPoint kPatchPoints[] = {
    // system/text_speed.cpp. msg::Message's text update (main 0x296604) reveals characters while an accumulator stays at 1 or more, and each character costs -2 / max(X, 1), X a global
    // time factor: 0x296cc0 `fdiv s0, s13, s0` makes the cost, 0x296cc4 `fadd s0, s1, s0` adds it to the accumulator (s1). Here s0 is the cost.
    {"main", 0x296cc4, "text_speed_character_cost"},
    // graphics/frame_rate.cpp. The movie renderer can reuse its current decoded picture. Its two
    // tests (cbz w8 and cbnz w8) precede the dequeue, texture rotation and end-of-stream handling.
    {"main", 0x9530ac, "movie_check_reuse"},
    {"main", 0x9530b4, "movie_draw_current"},
    // At 0x3a3f70 x22 points to a visible decal slot, just before its c10
    // buffer is selected. The decal writer records the source on that buffer.
    {"main", 0x3a3f70, "render_item_uniform"},
    // Unpaced movie playback: the video queue lock is held. The first branch
    // routes an early picture to the empty-queue path. Its EOF test then
    // releases the lock and reuses the current picture without counting a miss.
    {"main", 0x9530c8, "movie_unpaced_next_picture"},
    {"main", 0x953594, "movie_unpaced_empty_queue"},
    // system/aspect_ratio.cpp. The graphics manager (x0 of the apply task) keeps the wanted render size at +12432 (width) and +12436 (height); the docked setter (main 0x30ee08), the handheld
    // one (0x30ed1c) and the one that picks by the manager's docked flag (+0x7458, 0x30eef8) store it, and the apply task re-creates the screen targets when it differs from the current one
    // (+12424, +12428). Before `str w8, [x19, #12432]` w8 is the width and w9 the height.
    {"main", 0x30eed4, "aspect_ratio_docked_size"},
    {"main", 0x30ede8, "aspect_ratio_handheld_size"},
    {"main", 0x30f088, "aspect_ratio_mode_size"},
    // The apply task (main 0x30e3a0). At its entry (x0 the manager), where a requested ratio is taken. At its `bl 0x916510` that resizes the output set, w1 is the width and w2 the height;
    // at its `blr x8` that is nvnWindowSetCrop(window, 0, 0, w, h), w3 is the width and w4 the height.
    {"main", 0x30e3a0, "aspect_ratio_apply"},
    {"main", 0x30e4c0, "aspect_ratio_output_size"},
    {"main", 0x30e78c, "aspect_ratio_window_crop"},
    // The function (main 0x30fb68) that fills in the viewport and the scissor of a pass into the output set and of the final copy into the window: 3840x2160, docked 1920x1080 or handheld
    // 1280x720, the record at manager + 22896 + 0x50 * the pass (float width +22920, float height +22924, int width +22952, int height +22956). Before its `fmov s0, w11` the float width is
    // stored, w9 is the int width and w10 the int height.
    {"main", 0x30fc48, "aspect_ratio_output_viewport"},
    // The scenes that draw into the output set (the UI among them) take their viewport from their width and height getters (virtual slots, main 0x331554 and 0x3315a4: 3840x2160, docked
    // 1920x1080, handheld 1280x720, or a size the scene was given). Before the width's `scvtf s0, w8` at 0x33159c, w8 is the width.
    {"main", 0x33159c, "aspect_ratio_scene_width"},
    // The lens builders. The perspective one (main 0x23c304) loads the aspect with `ldr s2, [x19, #32]` at 0x23c484: s2 after it. The orthographic one (0x23bf84) reads left, right, bottom and
    // top three times: at the `fsub s6, s1, s0` that follows the first two loads (s0 left, s1 right, x0 the lens), at the same instruction after the second (x22 and x23 point at bottom and
    // top), and before the `ldp s4, s5, [x19]` of the third (s0 top, s1 bottom, s2 left, s3 right).
    {"main", 0x23c488, "aspect_ratio_lens"},
    {"main", 0x23bfcc, "aspect_ratio_ortho_first"},
    {"main", 0x23c064, "aspect_ratio_ortho_second"},
    {"main", 0x23c15c, "aspect_ratio_ortho_frustum"},
    // The lenses of the cameras (gfx::cam::Viewproj, the base of gfx::Camera, wld::cam::MainCamera and wld::cam::Manager): the constructor (0x23fef8) stores x20, the lens, at +512 with
    // `str x20, [x19, #512]`. The destructors of the three classes free it (each has the base's destructor inlined): at their entries x0 is the object. gfx::Camera's (0x24832c, and
    // 0x248488 which deletes the object too), wld::cam::MainCamera's (0x3cadac) and wld::cam::Manager's (0x3ccf70); the deleting ones of the other two call these.
    {"main", 0x240018, "aspect_ratio_lens_made"},
    {"main", 0x24832c, "aspect_ratio_camera_destroyed"},
    {"main", 0x248488, "aspect_ratio_camera_deleted"},
    {"main", 0x3cadac, "aspect_ratio_main_camera_destroyed"},
    {"main", 0x3ccf70, "aspect_ratio_camera_manager_destroyed"},
    // World to screen. gfx::cam::Viewproj's functions that project a world position to NDC store the vec3 at x1 with `str q2, [x1]`: 0x2403bc at 0x2404dc and 0x24061c (near-plane clipped) at 0x24085c,
    // and with `str q3, [x1]` at 0x2408e4. Before them the NDC is in v2 (v3) and x30 is still the caller's return address: the callers that turn the NDC into canvas units with 960 get its x
    // scaled by 4/3 at 21:9 (system/aspect_ratio.cpp has the table of those callers).
    {"main", 0x2404dc, "aspect_ratio_ndc_view"},
    {"main", 0x24085c, "aspect_ratio_ndc_clip_a"},
    {"main", 0x2408e4, "aspect_ratio_ndc_clip_b"},
    // Screen limits (the canvas edges less margins) of what those callers place. The balloon update (main 0x6a1d00) clamps its x with `fmax s0, s1, s0` at 0x6a1f3c (s1 the x, s0 the lower limit
    // -850; the upper limit 850 is in w8). UIDamage's update (0x83da9c) and UIAC's (0x7ff7a0) form `fadd s10, s0, s1` (0x83dc10) and `fadd s8, s0, s1` (0x7ff910) from s1 -960 and s2 960. msg::Message's
    // update (0x29bbd4) tests its anchor against -960 and 960 held in w9 before `fmov s0, w9` at 0x29c130 and 0x29c140; 0x29d484 forms its window limits `fadd s2, s8, s2` at 0x29d7a8 (s2 -960,
    // s3 960); 0x2a3ce4 clamps with `fmaxnm s0, s0, s2` (0x2a3ec0, s2 -960) and `fminnm s0, s0, s2` (0x2a3ecc, s2 960).
    {"main", 0x6a1f3c, "aspect_ratio_balloon_limit"},
    {"main", 0x83dc10, "aspect_ratio_damage_limit"},
    {"main", 0x7ff910, "aspect_ratio_judgement_limit"},
    {"main", 0x29c130, "aspect_ratio_message_visible_left"},
    {"main", 0x29c140, "aspect_ratio_message_visible_right"},
    {"main", 0x29d7a8, "aspect_ratio_message_limit"},
    {"main", 0x2a3ec0, "aspect_ratio_message_limit_left"},
    {"main", 0x2a3ecc, "aspect_ratio_message_limit_right"},
    // UI models. ui::UI::Update (main 0x2eafe8) writes a model's node matrix (four vectors: the axes' images and the translation) at x9 + 64 every frame: at 0x2eb770 for the root model
    // (`stp q6, q17, [x9, #64]`: x19 the ui::UI, whose registry name is a char* at +48; v6, v17, v4 the axes, v0 the translation) and at 0x2eba54 for a model bound to a locator of the root
    // (`stp q16, q17, [x9, #64]`: x22 the locator map's node, v16, v17, v4, v0).
    {"main", 0x2eb770, "aspect_ratio_ui_node"},
    {"main", 0x2eba54, "aspect_ratio_ui_locator"},
    // The render task (main 0x30dcac) clears the output set with `bl 0x1ff320` at 0x30e1c0 (the first target of the set at manager + 12384), its clear colour, gray, in s0 to s3.
    {"main", 0x30e1c0, "aspect_ratio_output_clear"},
    // The scroll lists' scissor: ui::UI::Update's tail (0x2ebd70..0x2ebe30) turns the two corner nodes' world positions (v0 and v2 after `ldr q2, [x9, #208]` and `ldr q0, [x8, #208]`, lane 0 the x)
    // into a rectangle of a 1920 by 1080 reference space; the point is at 0x2ebd70, before the first use of them.
    {"main", 0x2ebd70, "aspect_ratio_scissor_nodes"},
    // fade::FadeSubModel (the fades made from a model of their own: the cutscene bars, the curtains, the iris). Its placement function 0x231e7c (run when the fade starts, and each tick of 0x230ed4)
    // ends at 0x2321d0 (`ldrb w9, [x8, #1728]`) whichever way it set the translation: x19 is the fade (name char* at +88, model at +168), whose model's node matrix (+1704) gets a wider x axis.
    // The iris centre's clamps to 100 .. 1820 of the 0 .. 1920 canvas are `fmaxnm s2, s0, s1` (s1 100) and `fminnm s2, s2, s3` (s3 1820) at 0x2313c0 and 0x2313c8 (0x231164, the start) and at
    // 0x2320f4 and 0x2320fc (0x231e7c).
    {"main", 0x2321d0, "aspect_ratio_fade_model"},
    {"main", 0x2313c0, "aspect_ratio_iris_left_start"},
    {"main", 0x2313c8, "aspect_ratio_iris_right_start"},
    {"main", 0x2320f4, "aspect_ratio_iris_left_place"},
    {"main", 0x2320fc, "aspect_ratio_iris_right_place"},
    // system/opening_skip.cpp. The opening movie after a new file is played by the title script with mov::Playback(webm, disable_audio) (a script native, entry main 0x869ec0: x0 the movie's name as
    // a std::string) and polled every frame with mov::IsPlaying() (0x86a140, no arguments; at 0x86a1a0 w19 holds its result, 1 while a movie plays); the script ends it with mov::Stop() (0x86a240,
    // which unbinds and destroys every movie: the manager's 0x953bc8 and 0x953910 for each). ui::hud::Skip's update (slot 2, entry 0x9b71cc, x0 the object) runs every frame while the
    // game's skip prompt exists, hidden or shown; 0x953910 (x0 a movie) is the destruction of one.
    {"main", 0x869ec0, "opening_skip_playback"},
    {"main", 0x86a140, "opening_skip_is_playing"},
    {"main", 0x86a1a0, "opening_skip_is_playing_result"},
    {"main", 0x86a240, "opening_skip_stop"},
    {"main", 0x9b71cc, "opening_skip_skip_update"},
    {"main", 0x953910, "opening_skip_movie_destroy"},
    // msg::Message rebuilds its main and secondary glyph lists from a parsed
    // prefix. x0 is the writer immediately before it clears the glyph count.
    {"main", 0x297768, "message_primary_glyphs"},
    {"main", 0x297860, "message_secondary_glyphs"},
    // Both 48-byte instance records have been written. The output slot at
    // batch+0x628 advances here, while x26 still identifies the source item.
    {"main", 0x3897e0, "visible_instance_written"},
    // The text renderer advances effect state and then emits four 72-byte
    // vertices per glyph into x23. At the last point all quad positions are final.
    {"main", 0x275610, "text_effect_decay"},
    {"main", 0x275638, "text_effect_tick"},
    {"main", 0x276274, "text_vertices_ready"},
    // The asset loader uses ZSTD_decompress for cached files (call at 0x93e518).
    // Its streaming path creates and initializes a decoder at 0x302630/0x302638,
    // passes it to the worker at 0x305fc4 and frees it at 0x3029c4 after the completion event.
    {"main", 0xe8b0, "load_zstd_frame", true},
    {"main", 0xf1e0, "load_zstd_create", true},
    {"main", 0xf380, "load_zstd_init", true},
    {"main", 0xf3d0, "load_zstd_chunk", true},
    {"main", 0xf2d0, "load_zstd_free", true},
    // ui::UI's primary file request has appended the handle and reset the load phase (x19 = UI).
    {"main", 0x2e9b4c, "load_ui_model_requested"},
    // Its load poll checks the primary handle before looking up dependent models in s_uiModelData.
    // w8 holds the primary file flags at the branch, then the next load phase at the final store.
    {"main", 0x2e9c74, "load_ui_discover_dependencies"},
    {"main", 0x2ea1cc, "load_ui_commit_phase"},
    // StateEnterField::update. Phase 0 begins the room load. Phase 12 polls the UI
    // models and, once ready, seeds a fade watchdog. Phase 14 decrements that
    // watchdog (s0 = ticks left), then seeds a two-tick hold (w8) for phase 15.
    {"main", 0x54dacc, "load_field_begin"},
    {"main", 0x54e4e0, "load_field_poll_models"},
    {"main", 0x54e510, "load_field_models_ready"},
    {"main", 0x54e08c, "load_field_fade_wait"},
    {"main", 0x54e15c, "load_field_hold"},
    {"main", 0x54e248, "load_field_ready"},
    // Opaque and translucent source lists before the sprite batch writer
    // packs both into one array of 64-byte instance records.
    {"main", 0x942074, "sprite_instance_lists"},
    // Extra renders reuse the displacement texture. Keep the barrier, texture
    // binding and optional debug draw between the simulation and its cleanup.
    {"main", 0x3796d4, "foliage_update", false, 0x379c70},
    {"main", 0x379da4, "foliage_age_contacts", false, 0x379e90},
    // Camera pose updates rebuild the perspective frustum from the lens's stored aspect in s1.
    {"main", 0x1f2d0c, "aspect_ratio_view_frustum"},
    // Full-screen capture and blur targets. Before the width stores, w8 is the
    // selected capture width and w21/w22 are the size of both blur targets.
    {"main", 0x364a60, "aspect_ratio_capture_width"},
    {"main", 0x386f74, "aspect_ratio_blur_size"},
};
inline constexpr u32 kPatchPointCount = static_cast<u32>(sizeof(kPatchPoints) / sizeof(kPatchPoints[0]));

using PatchHandler = void (*)(Context& c);
// Sets (or clears, with null) the handler of point `index`; any thread, at any time (an atomic store).
void patch_point_set(u32 index, PatchHandler handler);
// Conditional branches only test host state. Both destinations are compiled.
using PatchCondition = bool (*)();
void patch_branch_set(u32 index, PatchCondition condition);
// The index of the named point, at compile time: a name the list does not have does not compile.
consteval u32 patch_point_index(std::string_view name) {
    for (u32 i = 0; i < kPatchPointCount; ++i)
        if (std::string_view(kPatchPoints[i].name) == name) return i;
    throw "no patch point has this name";  // (a throw in a consteval function is a compile error)
}
// How often the point was reached with a handler set (the report).
u64 patch_point_hits(u32 index);

}  // namespace ttyd

// What the generated code calls (declared in the shards that have a patch point): the handler of point `index`, under the host's floating-point mode.
void guest_patch_point(::ttyd::Context& c, ::ttyd::u32 index);
bool guest_try_patch_point(::ttyd::Context& c, ::ttyd::u32 index);
