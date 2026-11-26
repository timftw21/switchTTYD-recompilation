#pragma once
// Asset census of the extracted RomFS: file types, sizes, magic numbers and
// top-level layout; plus a search for GPU shader containers.

#include "common/file.h"
#include "common/json.h"

namespace ttyd {

void write_asset_census(const fs::path& romfs, const fs::path& knowledge, JsonWriter& summary);

}  // namespace ttyd
