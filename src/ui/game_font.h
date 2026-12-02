#pragma once
// The game's own typeface for the settings window (ttyd only): RomFS font/YoshiFont_EN.bfotf.zst, the text of the game's pause menus. A .bfotf (or .bfttf) file is an sfnt font (here
// OpenType with CFF outlines) behind an 8-byte header (a magic word and the font's size), every 32-bit big-endian word of the file XORed with one key. The key is found from the sfnt's
// own first word (0x00010000, 'OTTO' or 'true') and confirmed by the size word. Dear ImGui's stb_truetype draws the result. Read on the main thread before the overlay starts
// (play_host.cpp); without it the window keeps ImGui's own font.

#include <span>
#include <string>
#include <vector>

#include "common/bytes.h"
#include "common/file.h"

namespace ttyd {

// The sfnt bytes of a decompressed .bfotf or .bfttf file; empty when the header does not say one (bad magic or size).
std::vector<u8> decode_nintendo_font(std::span<const u8> file);
// The inverse, for the self-test: wraps sfnt bytes (a multiple of four long) in the header with `key`.
std::vector<u8> encode_nintendo_font(std::span<const u8> sfnt, u32 key);
// font/YoshiFont_EN.bfotf.zst under `romfs`: read, decompressed and decoded. Empty, with the reason in `error`, when it is missing or not a font.
std::vector<u8> load_game_ui_font(const fs::path& romfs, std::string& error);

}  // namespace ttyd
