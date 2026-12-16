#pragma once
// The NVN call census (nvn_proc_table.cpp): how often the game calls each NVN entry point, per present, in the performance capture's window (diagnostics/perf.h; F10 in ttyd,
// `run --perf-capture` headless). The table counts every call of every entry point all the time (nvn_function_calls); the census adds, while a window records, the calls of each
// entry point between one present and the next (the presenting thread reads the table's counters at each present) and which guest thread made them (one array of counters per thread,
// written by its own thread only, and only while the window records). Nothing runs outside a window beyond one relaxed load per call.
// The run report's nvn.call_census and the capture's perf.json (call_census) hold the last window's numbers.

#include "common/bytes.h"
#include "common/json.h"

namespace ttyd {

void nvn_census_begin(u64 first_present, u32 frames);  // the window starts (before the first of its presents, which is `first_present`); room for `frames` presents
void nvn_census_present(u64 present, u32 pass_index);  // a present of the window: the calls since the one before are its (pass_index: 0 for a game step's update pass, 1 and up render-only)
void nvn_census_end();                                 // the window ended
bool nvn_census_report(JsonWriter& json);              // member "call_census" for the last window (false, and nothing written, when there was none)

}  // namespace ttyd
