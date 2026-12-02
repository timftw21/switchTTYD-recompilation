#pragma once
// The text-speed enhancement (an enhancement: off by default, and off while the Original switch is on, system/settings.h). The game reveals a message's characters one by one: msg::Message's
// text update (main 0x296604) adds to an accumulator every frame and spends a cost per character while it stays at 1 or more (knowledge/README.md, "Text speed"). Fast halves the
// cost (twice the characters a frame), Faster quarters it, and Instant makes it 0 (everything up to the next stop appears in one frame). Stops written into the text keep their length:
// its timed waits, and the tags that hand the text to the event script until it resumes it (the beat after many sentences, while the speaker gestures). Changes apply at once.

#include <string_view>

#include "common/bytes.h"

namespace ttyd {

enum class TextSpeed : u32 { Default = 0, Fast, Faster, Instant };

// The names the settings file and `run --text-speed` use: default, fast, faster, instant.
std::string_view text_speed_name(TextSpeed speed);
bool text_speed_parse(std::string_view name, TextSpeed& out);

// Installs the patch point's handler (cpu/patch_points.h): once, before guest code runs. With Default the handler changes nothing.
void text_speed_install();
// The speed in effect (any thread, any time).
void text_speed_set(TextSpeed speed);
TextSpeed text_speed_get();

}  // namespace ttyd
