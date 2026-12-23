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

// `extract` writes this file in data/local before it removes the files of the extraction before, and deletes it as its last step: while it is there, what data/local
// holds is part of a game (the disk filled up, the window was closed). Fails then, for the commands that read the extracted files and for the game itself.
void require_whole_extraction(const InstallPaths& paths);

// Both write a structured result into `result` and return the process exit code.
int command_verify(const InstallPaths& paths, JsonWriter& result);
int command_extract(const InstallPaths& paths, JsonWriter& result);

}  // namespace ttyd
