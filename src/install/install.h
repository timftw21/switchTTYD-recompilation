#pragma once
// ttyd-tool verify / extract: check the player's NSPs and keys, then unpack the
// supported build into data/local/ and record what was found in knowledge/.

#include "common/file.h"
#include "common/json.h"

namespace ttyd {

struct InstallPaths {
    fs::path game;       // folder holding the NSPs (searched recursively)
    fs::path keys;       // folder holding prod.keys and title.keys
    fs::path local;      // data/local
    fs::path knowledge;  // knowledge
};

// Both write a structured result into `result` and return the process exit code.
int command_verify(const InstallPaths& paths, JsonWriter& result);
int command_extract(const InstallPaths& paths, JsonWriter& result);

}  // namespace ttyd
