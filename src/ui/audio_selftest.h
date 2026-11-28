#pragma once
// `ttyd --selftest-audio [--wav <file>]`: the play path of the audio, headless, through SDL3's disk audio driver (never a real device: the open refuses any other driver, so nothing
// is ever played on the speakers). A signal in the game's own format (240-frame quanta of 16-bit stereo at 48 kHz, one every 5 ms) goes through the same sink, ring and callback the game
// uses, and what the driver wrote to the file is compared with what was pushed:
//   - phase one: the stream from its marker to its end is bit-exact (the producer follows the device's clock, so nothing is discarded), and its latency, the device's buffer plus what
//     waited in the ring at each request of the device, is at most three periods of 5 ms on average and four at worst;
//   - a pause of the producer is an underrun: silence in the file and the underrun counted;
//   - phase two, after the pause, is bit-exact again;
//   - phase three: a producer on its own steady clock against a driver that plays a few percent slow: the ring stays inside its bound, the excess is discarded and counted, nothing
//     overruns, and every frame pushed is played, discarded or still waiting.
// `--wav` takes a capture of the game's own output (`ttyd-tool run --headless --selftest audio --capture full` writes audio.wav) instead of the synthetic signal for phase one.
// `ttyd --selftest-audio-game` (audio_game_test.h) runs the game's own renderer through the same path.

#include "common/file.h"
#include "common/json.h"

namespace ttyd {

// Runs the test with its files under `reports` and writes the result into `result`; 0 when everything passed.
int audio_selftest(const fs::path& reports, const fs::path& wav, JsonWriter& result);

}  // namespace ttyd
