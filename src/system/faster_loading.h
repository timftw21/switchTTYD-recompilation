#pragma once

namespace ttyd {

// Select the asset decoder before the game starts. A stream stays with one decoder
// from allocation on the file-loading thread through its final chunk on the worker.
void faster_loading_install(bool enabled);

}  // namespace ttyd
