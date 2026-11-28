#pragma once
// `ttyd --selftest-ui`: the settings window drawn with Dear ImGui's core and no renderer, no window and no GPU (a context with a fixed display size and a null font upload). It cannot see
// what the window looks like; it proves that every page of the overlay runs through ImGui's frame calls without a crash, that a closed window draws nothing but the statistics, that an
// open one draws, that nothing changes the settings unless the player edits them, and that a page that is asked for is the one drawn.

#include "common/json.h"

namespace ttyd {

// Writes the checks into `result` (an open object); returns 0 when they all passed.
int ui_selftest(JsonWriter& result);

}  // namespace ttyd
