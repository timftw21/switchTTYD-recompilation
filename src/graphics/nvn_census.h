#pragma once
// The NVN call census (nvn_proc_table.cpp): how often the game calls each NVN entry point, per present, in the performance capture's window (diagnostics/perf.h; F10 in ttyd,
// `run --perf-capture` headless). Each thread counts calls in its own row. While recording, the presenting thread takes differences of the totals at each present.
// The capture also reports the difference for each guest thread between the start and the end of the window.
// The run report's nvn.call_census and the capture's perf.json (call_census) hold the last window's numbers.

#include "common/bytes.h"
#include "common/json.h"

namespace ttyd {

void nvn_census_begin(u64 first_present, u32 frames);  // the window starts (before the first of its presents, which is `first_present`); room for `frames` presents
void nvn_census_game_present(u64 present);              // with the recording thread: the game's thread at its own present, whose calls are counted up to here (nvn_census_present runs later, on the other thread)
void nvn_census_present(u64 present, u32 pass_index);  // a present of the window: the calls since the one before are its (pass_index: 0 for a game step's update pass, 1 and up render-only)
void nvn_census_end();                                 // the window ended
bool nvn_census_report(JsonWriter& json);              // member "call_census" for the last window (false, and nothing written, when there was none)

}  // namespace ttyd
