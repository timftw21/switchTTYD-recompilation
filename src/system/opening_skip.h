#pragma once
// The skippable opening (not an enhancement: on in ttyd always, and in `ttyd-tool run` unless `--skippable-opening off`, which gives the game as it shipped for accuracy runs).
//
// What the game does: after a new file on a console that has no save yet, the opening is a movie (opening.webm, 108 s: the storybook with its narration) that the title script (evt_title,
// run in the demo map dmo_00) plays with mov::Playback("opening", false) and polls with mov::IsPlaying() every frame, followed by the Peach scene. Nothing reads the controller meanwhile: it
// cannot be skipped. (The same movie also plays at boot when a save exists, as the short opening; the game's own loop for that one takes A, and it is left as it is.) The game has a skip
// prompt, ui::hud::Skip (layout Info_System_Key, the bottom right: the Plus button's glyph and "Skip"), and its cutscenes take Plus (hid::IsTrigPlus) to end an event; this gives the opening
// movie the same prompt and the same button, and ends the movie the way the game's own script does when it is done with one: mov::Stop(), which unbinds and destroys the movie (decoders,
// extractor and event threads, audio, textures), after which mov::IsPlaying() is false and the script goes on as it does at the movie's end (knowledge/README.md, "Opening skip").
// Native patch points (cpu/patch_points.h, "opening_skip_*") do it; with the feature off none has a handler.

#include "common/bytes.h"
#include "common/json.h"

namespace ttyd {

// Installs the handlers (once, before guest code runs); with `enabled` false none is installed and the game runs as shipped.
void opening_skip_install(bool enabled);
// Whether the opening movie's skip prompt is up (the game thread only). The 21:9 layout of the HUD (system/aspect_ratio.cpp) keeps the prompt inside the 16:9 picture then: the movie is drawn
// with black bars beyond it, which would cover the prompt at the wide picture's edge.
bool opening_skip_prompt_showing();
// The run report's opening_skip object: whether it was on, and what each opening movie of the run got (the prompt, a skip, the natural end).
void opening_skip_report(JsonWriter& json);

}  // namespace ttyd
