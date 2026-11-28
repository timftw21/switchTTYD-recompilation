#pragma once
// `ttyd --selftest-audio-game`: the game's own audio renderer through the play path, in one process. It starts `run --selftest audio` (the SDK's AudioRenderer on the translated code, the
// same self-test `ttyd-tool run --headless --selftest audio` runs) with a host that, instead of a window, installs the audio sink: every quantum the renderer's thread mixes goes
// through the sink into the ring and out of SDL's disk audio driver (never a real device: the open refuses any other driver). When the run ends the file the driver wrote is compared
// with a copy of what the sink was given: bit for bit from the first non-silent frame, with the underruns and discarded frames counted. Headless, silent, no GPU.

#include "common/file.h"
#include "install/install.h"

namespace ttyd {

// Runs the self-test; the run's own report (data/local/reports/run.json) carries the result in its "play" section, and this writes data/local/reports/ttyd-selftest-audio-game.json.
// Returns only when the run could not start; a started run ends the process (0 when everything passed).
int audio_game_selftest(const InstallPaths& paths);

}  // namespace ttyd
