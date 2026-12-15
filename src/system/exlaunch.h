#pragma once

namespace ttyd {
struct ModPackage;
struct GuestTables;
// All hook sites, relocations and constructors are resolved in ttyd-tool.
void start_exlaunch(const ModPackage& mod, const GuestTables& tables);
}  // namespace ttyd
