#pragma once
// Host CPU feature checks for the crypto paths.

namespace ttyd {

bool cpu_has_aes();  // AES-NI
bool cpu_has_sha();  // SHA extensions

}  // namespace ttyd
