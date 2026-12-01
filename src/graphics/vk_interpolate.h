#pragma once
// Frame interpolation in the Vulkan back end (the frame-rate enhancement, graphics/frame_rate.h): every pass of a game step is drawn with the uniform data between the game's last
// two states, so that the camera, the characters and the effects move at every present, not once per step.
//
// How: a render-only pass rebuilds and resubmits the whole frame (the same state), and the game's draws read their per-draw data (camera banks, object matrices, texture transforms)
// from uniform buffers in CPU-visible pools. For a draw that is bound to a graphics stage, each such buffer (banks c3 and up) is compared with what the same draw's buffer held in the
// earlier passes: a word that changed starts to move from the value shown in the pass before to the new one, over one step period (a step's worth of display time: frame_rate.h, which
// also says when each pass is planned to flip; the fraction of the way is (t[pass] - t[change] + d) / T for display times t, display period d and step period T). The shown words go into the command buffer's
// ring and the draw binds that range; a buffer that shows the game's content as it is keeps the zero-copy binding of its pool. Nothing in the game's memory is touched.
//
// A draw is recognised across passes by its key (its programs, index buffer, counts and textures: not its vertex buffers, which a game that allocates them per frame moves; knowledge/
// README.md has the match rates) and the place of the draw among the draws of that key in the pass. Only the recording thread calls this (the submit lock holds it), and only while
// frame_rate_interpolating().

#include "common/json.h"

namespace ttyd {

// A 64-bit hash that a draw's key is made of: add the facts, take the value.
struct InterpHash {
    u64 value = 0x84222325cbf29ce4ull;
    void add(u64 v) {
        value = (value ^ v) * 0x9E3779B97F4A7C15ull;
        value ^= value >> 29;
    }
};

// True while the layer is on (frame_rate_interpolating(), one atomic load).
bool vk_interp_on();
// The processor's time stamp counter (the layer measures its own cost with it: a clock read is 7 ns, the steady clock's 25; the report converts with the two clocks' rates).
u64 vk_interp_ticks();

// A draw begins: its key and the ticks it took to make. The layer counts the draw's place among the draws of the same key in this pass. The first call of a new pass number
// starts the pass (the per-pass state is reset, the pass's display slot is noted and old history evicted).
void vk_interp_draw_begin(u64 key, u64 key_ticks);

// The command buffer's ring the blended copies go into (SlotData's): `used` advances; `generation` changes whenever the slot is opened again.
struct InterpRing {
    u8* mapped = nullptr;
    u64* used = nullptr;
    u64 capacity = 0;     // bytes of the ring the layer may fill (the driver's banks' reserve is left out)
    u64 alignment = 256;
    void* allocation = nullptr;  // VmaAllocation
    const void* slot = nullptr;
    u64 generation = 0;
};
struct InterpBank {
    bool blended = false;  // bind the ring at `offset` instead of the pool
    u64 offset = 0;
};
// A graphics stage's uniform buffer (bank 3 and up) of the draw begun last: `host` is its guest memory (CPU-visible pool), `bytes` the size the draw binds. A blended copy is
// written at an offset aligned to the ring's alignment and the ring's use advances past it, aligned again.
InterpBank vk_interp_bank(u32 nvn_stage, u32 bank, u64 gpu_address, const u32* host, u64 bytes, InterpRing& ring);
// What the draw begun last binds for a bank instead of the guest's memory (the words in the ring), or null: for --trace-commands.
const u32* vk_interp_shown(u32 nvn_stage, u32 bank);
// The display slot the layer timed the pass being recorded by (for --trace-commands).
double vk_interp_pass_slot();

void vk_interp_report(JsonWriter& json);

}  // namespace ttyd
