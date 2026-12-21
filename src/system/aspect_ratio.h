#pragma once
// The aspect-ratio enhancement (an enhancement: off by default, and 16:9 while the Original switch is on, system/settings.h). 16:9 is the game as shipped; 21:9 is ultrawide, exactly
// 64:27 at the output (docked 2560x1080, handheld 1706x720), and shows more of the world to the sides (the vertical field of view is the game's: Hor+) with the game's 1920x1080 canvas
// of menus, text and the status bar centred in it (knowledge/README.md, "Aspect ratio"). Native patch points (cpu/patch_points.h) widen the render sizes, the output set and the window crop,
// and the 3D and the UI cameras' lenses; what the game places by a world position (balloons, message windows, the battle display) follows the wide canvas, and the UI models that cover the 16:9
// canvas or hide just outside it are widened or moved (the menu dim, the cutscene bars and the curtain wipes, the pause menu's parked pages), the HUD the game anchors to a screen edge (the map name, the button hints) moves to the same edge of the wider picture, and a scroll list's clip follows the canvas.
// The back end keeps the window's textures wide enough for either picture, fits the title scenery and extends the sides of splash backgrounds and movies. The ratio changes at once, both ways:
// the game's per-frame apply task (main 0x30e3a0) takes a requested ratio, makes the game re-create its screen targets at the new size, and has every camera lens built again.

#include <string_view>

#include "common/bytes.h"
#include "common/json.h"

namespace ttyd {

enum class AspectRatio : u32 { Ratio16x9 = 0, Ratio21x9 };

// The names the settings file and `run --aspect-ratio` use: 16:9 and 21:9.
std::string_view aspect_ratio_name(AspectRatio ratio);
bool aspect_ratio_parse(std::string_view name, AspectRatio& out);

// The width of a 21:9 picture (64:27) that is `height` tall, rounded to the nearest even number: 576 gives 1366, 648 1536, 720 1706, 864 2048, 900 2134, 1080 2560, 2160 5120.
u32 aspect_ratio_wide_width(u32 height);

// Installs the patch points' handlers (cpu/patch_points.h) with the ratio the game starts in: once, before guest code runs. At 16:9 the handlers change nothing.
void aspect_ratio_install(AspectRatio initial);
// Asks for a ratio (any thread, any time): the game applies it at its next apply task, a few presents later.
void aspect_ratio_set(AspectRatio ratio);
// The ratio the game is drawing at (the last one it applied).
AspectRatio aspect_ratio_get();
// Choose the treatment of a screen-sized model at the vertex c10 bind, while the model is still available.
enum class AspectFit : u32 { Original, ExtendSides, Cover, Capture };
AspectFit aspect_ratio_shape_fit(const struct Context& c);
// The run report's aspect_ratio object: the ratio in effect, the live changes applied, the camera lenses known and built again, and each patch point's hits and changes.
void aspect_ratio_report(JsonWriter& json);

}  // namespace ttyd
