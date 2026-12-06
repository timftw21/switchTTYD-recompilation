// The skippable opening (system/opening_skip.h).

#include "system/opening_skip.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <format>
#include <mutex>
#include <string>
#include <vector>

#include "cpu/dispatch_hook.h"
#include "cpu/patch_points.h"
#include "graphics/nvn.h"
#include "system/native.h"
#include "system/platform_state.h"

namespace ttyd {

namespace {

// The patch points of this file (cpu/patch_points.h has their addresses and what each instruction does).
enum Point : u32 { kPlayback, kIsPlaying, kIsPlayingResult, kStop, kSkipUpdate, kMovieDestroy, kPointCount };
constexpr u32 kIndex[kPointCount] = {patch_point_index("opening_skip_playback"), patch_point_index("opening_skip_is_playing"), patch_point_index("opening_skip_is_playing_result"),
                                     patch_point_index("opening_skip_stop"),     patch_point_index("opening_skip_skip_update"), patch_point_index("opening_skip_movie_destroy")};
constexpr const char* kPointNames[kPointCount] = {"playback", "is_playing", "is_playing_result", "stop", "skip_update", "movie_destroy"};

// Game addresses (offsets in the main module's image). The globals are reached as the game reaches them: a slot at main + 0xf0c000 + offset holds the address of a pointer variable.
constexpr u64 kHudManagerSlot = 0xf0c000 + 984;  // the ui::hud manager (the object that owns the HUD elements: the Skip object is the pointer at +176)
constexpr u64 kPadSlot = 0xf0c000 + 992;         // the controller state the hid natives (IsTrigPlus and the rest) read
constexpr u64 kGameGlobalSlot = 0xf0c000 + 240;  // the game's global data; the title sequence (GetTitleSeq / SetTitleSeq, natives 0x656650 and 0x656710) is the int at +18856
constexpr u64 kSkipShow = 0x9b704c;              // ui::hud::Skip's method that shows the prompt (what the script native SkipOn, 0x984510, calls)
constexpr u64 kMovieStop = 0x86a240;             // the script native mov::Stop()
constexpr u64 kHudSkipOffset = 176;              // [hud manager + 176]: the Skip object
constexpr u64 kPadHeld = 1008, kPadTrig = 1016;  // the bytes IsButtonPlus() and IsTrigPlus() return the top bit of (+1012 is IsRepeatPlus, +1020 IsReleasePlus)
constexpr s32 kOpeningTitleSeq = 0;              // the title sequence the opening event of a new file runs with (the boot's short opening runs with 1, and has its own skip on A)
// The script polls mov::IsPlaying() every frame while it waits for the movie, with gaps (the longest seen between two polls of the movie is 22 frames, a message window's turn), and stops when its
// own timeline ends the movie, about 150 frames before it calls mov::Stop(): a movie that has gone unpolled for this many frames is over as far as the player is concerned, and the prompt goes
// with it (and comes back if the polling does).
constexpr u32 kPollGapSteps = 36;

// What the run did with each opening movie (the report).
struct MovieRecord {
    u64 playback_present = 0;
    s32 title_seq = 0;
    bool armed = false;  // the prompt and the skip were set up for it
    u64 prompt_present = 0, prompt_hidden_present = 0, skip_present = 0, last_poll_present = 0, script_stop_present = 0, destroy_present = 0;
    u64 polls = 0;
    u32 longest_poll_gap_steps = 0;
    u32 prompt_shows = 0;
    u64 audio_frames_at_skip = 0, audio_frames_at_script_stop = 0;  // the frames the game's AudioOuts have played (the movie's sound among them) at those moments: a skip ends the sound with the movie
    const char* ended = "running";
};
std::mutex g_lock;
std::vector<MovieRecord> g_records;  // guarded by g_lock; the handlers (the game thread) and the report (the thread that ends the run) are the only users
std::atomic<u64> g_skips{0};
bool g_enabled = false;

// The state of the opening movie in play (the game thread only: the natives, the HUD's update and the movie manager all run on it).
struct Active {
    bool armed = false;      // an opening movie of the new-file kind is playing
    bool shown = false;      // the prompt is up
    bool requested = false;  // Plus was pressed while it was up
    bool prev_held = false;  // Plus was held at the last frame (an edge of the hold also counts as a press: IsTrigPlus() is true for one frame only, and a frame in which the script does not poll
                             // the movie would miss it)
    u32 steps_since_poll = 0;
    u64 polls = 0, last_poll_present = 0;
    u32 longest_poll_gap_steps = 0;
} g_active;

u64 main_base() {
    static const u64 base = guest_module_base("main");
    return base;
}
// A global the game keeps as a pointer variable: the slot holds the variable's address.
u64 global_value(u64 slot) {
    const u64 variable = *reinterpret_cast<const u64*>(main_base() + slot);
    return variable ? *reinterpret_cast<const u64*>(variable) : 0;
}
bool plus_bit(u64 pad, u64 offset) { return (*reinterpret_cast<const u8*>(pad + offset) & 0x80) != 0; }

// A libc++ std::string as a script native receives it (the movie's name): short (byte 0 is the size << 1, the text at +1) or long (byte 0 bit 0, size at +8, data at +16).
std::string read_string(u64 address) {
    if (address < 0x100000) return {};
    const u8* p = reinterpret_cast<const u8*>(address);
    if (p[0] & 1) {
        const u64 size = *reinterpret_cast<const u64*>(address + 8);
        const char* data = *reinterpret_cast<const char* const*>(address + 16);
        return size > 64 || !data ? std::string() : std::string(data, size);
    }
    return std::string(reinterpret_cast<const char*>(p + 1), p[0] >> 1);
}

// Copies what the poll bookkeeping knows into the movie's record, and (under the lock) lets `change` set the rest.
template <class F>
void update_record(F change) {
    std::lock_guard lock(g_lock);
    if (g_records.empty()) return;
    MovieRecord& record = g_records.back();
    record.polls = g_active.polls;
    record.last_poll_present = g_active.last_poll_present;
    record.longest_poll_gap_steps = g_active.longest_poll_gap_steps;
    change(record);
}

// Hides the prompt as the script native SkipOff (main 0x9845e0) does: the Skip object keeps its UI models in a vector at +216 (each element's second word is a model, whose flags at +104 get
// bit 2) and two more at +400 and +408 (bit 1); the same stores that ui::hud::Skip's slot 3 makes when its layout has loaded, which is how it starts out hidden.
void hide_prompt() {
    if (!g_active.shown) return;
    g_active.shown = false;
    const u64 hud = global_value(kHudManagerSlot);
    const u64 skip = hud ? *reinterpret_cast<const u64*>(hud + kHudSkipOffset) : 0;
    if (!skip) return;
    const u64* begin = *reinterpret_cast<const u64* const*>(skip + 216);
    const u64* end = *reinterpret_cast<const u64* const*>(skip + 224);
    for (const u64* p = begin; p && p != end; ++p) {
        const u64 model = *reinterpret_cast<const u64*>(*p + 8);
        *reinterpret_cast<u32*>(model + 104) |= 4;
    }
    for (const u64 offset : {400ull, 408ull})
        if (const u64 model = *reinterpret_cast<const u64*>(skip + offset)) *reinterpret_cast<u32*>(model + 104) |= 1;
}

// At main 0x869ec0, the entry of mov::Playback(const string& webm, bool disable_audio): x0 is the movie's name. The opening of a new file is "opening" with the title sequence at 0 (the title
// script, evt_title, plays it from the demo map's event); at boot with a save the game plays the same movie as its short opening, with the sequence at 1, and its own loop takes A to leave it.
void playback(Context& c) {
    const std::string name = read_string(c.x[0]);
    if (name != "opening") return;
    const u64 global = global_value(kGameGlobalSlot);
    MovieRecord record;
    record.playback_present = nvn_present_count();
    record.title_seq = global ? *reinterpret_cast<const s32*>(global + 18856) : -1;
    record.armed = record.title_seq == kOpeningTitleSeq;
    g_active = {};
    if (record.armed) {
        const u64 pad = global_value(kPadSlot);
        g_active.armed = true;
        g_active.prev_held = pad && plus_bit(pad, kPadHeld);  // a button held from before the movie is not a press
    }
    std::lock_guard lock(g_lock);
    g_records.push_back(record);
}

// At main 0x9b71cc, the entry of ui::hud::Skip's update (slot 2; x0 is the Skip object), which the game runs every frame once the HUD is made, hidden or not. While the opening plays and the
// script is polling it: when the object's layout has loaded (+64 is set by slot 3 then) the prompt is shown, by the method the game's SkipOn native calls; and Plus, read from the controller
// state as IsTrigPlus() reads it, asks for the skip, which the script's next poll of the movie carries out (a native that runs inside the script, where the game's own mov::Stop() belongs).
// The prompt goes down when the script stops polling (its timeline ended the movie), and comes back if the polling does.
void skip_update(Context& c) {
    if (!g_active.armed) return;
    const u64 skip = c.x[0];
    const bool polling = ++g_active.steps_since_poll <= kPollGapSteps;
    if (g_active.shown && !polling) {
        hide_prompt();
        update_record([](MovieRecord& r) {
            r.prompt_hidden_present = nvn_present_count();
            r.ended = "movie left by the script";
        });
    }
    if (!g_active.shown) {
        if (!polling || *reinterpret_cast<const u8*>(skip + 64) == 0) return;
        const Context game = c;
        guest_call(c, main_base() + kSkipShow, {skip});
        c = game;
        g_active.shown = true;
        update_record([](MovieRecord& r) {
            if (r.prompt_present == 0) r.prompt_present = nvn_present_count();
            ++r.prompt_shows;
            r.ended = "running";
        });
    }
    const u64 pad = global_value(kPadSlot);
    if (!pad) return;
    const bool held = plus_bit(pad, kPadHeld);
    if (plus_bit(pad, kPadTrig) || (held && !g_active.prev_held)) g_active.requested = true;
    g_active.prev_held = held;
}

// At main 0x86a140, the entry of mov::IsPlaying(), which the script polls every frame while the movie plays. When the skip was asked for, the movie is stopped here as the script stops one when it
// is done with it (mov::Stop(): every movie is unbound from its textures and destroyed, which ends its decoder, extractor and event threads and its sound), so the poll finds no movie playing and
// the script goes on as it does when it finds the movie gone. The prompt is hidden first, as the game's skippable events hide it when they end.
void is_playing(Context& c) {
    if (!g_active.armed) return;
    g_active.longest_poll_gap_steps = std::max(g_active.longest_poll_gap_steps, g_active.steps_since_poll);
    g_active.steps_since_poll = 0;
    ++g_active.polls;
    g_active.last_poll_present = nvn_present_count();
    if (!g_active.requested) return;
    g_active.armed = false;
    g_active.requested = false;
    hide_prompt();
    g_skips.fetch_add(1, std::memory_order_relaxed);
    update_record([](MovieRecord& r) {
        r.skip_present = nvn_present_count();
        r.audio_frames_at_skip = audio_stats().audio_out_frames;
        r.ended = "skipped";
    });
    const Context game = c;
    guest_call(c, main_base() + kMovieStop);
    c = game;
}

// At main 0x86a1a0, in mov::IsPlaying() after it decided (w19: 1 while a movie plays). A movie that is over by itself takes the prompt with it.
void is_playing_result(Context& c) {
    if (!g_active.armed || static_cast<u32>(c.x[19]) != 0) return;
    g_active.armed = false;
    hide_prompt();
    update_record([](MovieRecord& r) { r.ended = "movie ended"; });
}

// At main 0x86a240, the entry of mov::Stop(): the script's own call, about 150 frames after it left the movie (and so after a skip, whose own call is the first).
void stop(Context&) {
    update_record([](MovieRecord& r) {
        if (r.script_stop_present != 0) return;
        if (r.skip_present == 0) {
            r.script_stop_present = nvn_present_count();
        } else if (nvn_present_count() > r.skip_present) {
            r.script_stop_present = nvn_present_count();
            r.audio_frames_at_script_stop = audio_stats().audio_out_frames;
        }
    });
}

// At main 0x953910, the entry of the movie manager's destruction of one movie (x0): when it comes with the movie still armed (the script's mov::Stop(), the scene going away under it), the prompt
// goes with it.
void movie_destroy(Context&) {
    if (!g_active.armed) return;
    g_active.armed = false;
    hide_prompt();
    update_record([](MovieRecord& r) {
        r.destroy_present = nvn_present_count();
        if (std::strcmp(r.ended, "running") == 0) r.ended = "destroyed";
    });
}

}  // namespace

void opening_skip_install(bool enabled) {
    g_enabled = enabled;
    if (!enabled) return;
    patch_point_set(kIndex[kPlayback], &playback);
    patch_point_set(kIndex[kIsPlaying], &is_playing);
    patch_point_set(kIndex[kIsPlayingResult], &is_playing_result);
    patch_point_set(kIndex[kStop], &stop);
    patch_point_set(kIndex[kSkipUpdate], &skip_update);
    patch_point_set(kIndex[kMovieDestroy], &movie_destroy);
}

bool opening_skip_prompt_showing() { return g_active.shown; }

void opening_skip_report(JsonWriter& json) {
    json.key("opening_skip").begin_object();
    json.field("enabled", g_enabled).field("skips", g_skips.load());
    json.key("patch_point_hits").begin_object();
    for (u32 i = 0; i < kPointCount; ++i) json.field(kPointNames[i], patch_point_hits(kIndex[i]));
    json.end_object();
    json.key("openings").begin_array();
    {
        std::lock_guard lock(g_lock);
        for (const MovieRecord& r : g_records)
            json.begin_object()
                .field("playback_present", r.playback_present)
                .field("title_sequence", static_cast<s64>(r.title_seq))
                .field("kind", r.armed ? "new file" : "boot (the game's own skip on A)")
                .field("prompt_present", r.prompt_present)
                .field("prompt_shows", static_cast<u64>(r.prompt_shows))
                .field("prompt_hidden_present", r.prompt_hidden_present)
                .field("skip_present", r.skip_present)
                .field("polls", r.polls)
                .field("last_poll_present", r.last_poll_present)
                .field("longest_poll_gap_steps", static_cast<u64>(r.longest_poll_gap_steps))
                .field("script_stop_present", r.script_stop_present)
                .field("destroy_present", r.destroy_present)
                .field("audio_frames_at_skip", r.audio_frames_at_skip)
                .field("audio_frames_at_script_stop", r.audio_frames_at_script_stop)
                .field("ended", r.ended)
                .end_object();
    }
    json.end_array().end_object();
}

}  // namespace ttyd
