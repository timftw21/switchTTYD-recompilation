#pragma once
// Writers for the analysis results: the TSV tables under data/local/recompiler/analysis/ and the JSON
// result that `ttyd-tool recompile --stage analysis` prints.

#include "recompiler/analysis.h"

namespace ttyd {

// functions.tsv, jump_tables.tsv, indirect_sites.tsv, plt_stubs.tsv, data_in_text.tsv, address_taken.tsv
void write_analysis_files(const ProgramAnalysis& analysis, const fs::path& dir);

// Totals per module, the ranked queues, the LSE selection check and the hint rows used.
void describe_analysis(const ProgramAnalysis& analysis, const Hints& hints, JsonWriter& json);

}  // namespace ttyd
