#pragma once
// The guest's debug output (svcOutputDebugString and, later, the SDK's log service): guest threads copy a line into a ring
// and go on; a background thread writes data/local/reports/guest-log.txt. The report reads the last lines.

#include <string>
#include <vector>

#include "common/file.h"

namespace ttyd {

// Opens the file and starts the writer thread. Idempotent.
void log_start(const fs::path& path);
// Writes everything still in the ring, now (the report, and the end of a run).
void log_flush();
std::vector<std::string> log_last_lines(size_t count);
u64 log_bytes_written();
u64 log_bytes_dropped();  // output lost because the ring was full

}  // namespace ttyd
