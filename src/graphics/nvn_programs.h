#pragma once
// Programs and the shader identities they record (nvn_program.cpp), for the frame summary and the report.

#include "common/json.h"

namespace ttyd {

// The live programs created after the first `after_id` ones (ids count from 1 in creation order), the first few hundred of them, one JSON object each
// (the frame summary writes them inside an array; a game makes tens of thousands).
void nvn_programs_report(JsonWriter& json, u64 after_id);
u64 nvn_programs_live();
// The run's shader matches against step 1's BNSH files: written into the final report (it reads and unpacks the shader files, so it runs
// once, at the end), with the full list in shader-matches.json beside the frame summaries.
void nvn_shader_matches_report(JsonWriter& json);

}  // namespace ttyd
