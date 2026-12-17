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
// A draw is recognised across passes by its key (queue, targets and their subresources, programs, vertex layout, index buffer, counts and resolved texture views). A key is often
// drawn several times in a pass with different data (the cells of a menu list, the emitters of an effect, identical props): each of its draws has a history of its own, an
// instance, found by the order the draws come in and checked against their words (a render-only pass repeats its update pass exactly; at a step a sort or an added or removed draw
// moves the others, and a nearby instance whose words moved much less takes the draw). A buffer that several draws bind is shown as the first made it. The CPU-visible vertex
// streams a draw reads (16 KiB or less: an effect's ribbon, the instance data of an emitter) are blended the same way, vertices the game rewrites in a render-only pass excepted.
// Only the recording thread calls this (the submit lock holds it), and only while frame_rate_interpolating().

#include <span>
#include <vector>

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
void vk_interp_reset_clock();  // discard histories timed against the previous display epoch
// View and inverse-view matrices at the front of the camera block shared by graphics and lighting.
inline constexpr u32 kInterpCameraBank = 5, kInterpCameraBytes = 0x1f0;
inline constexpr u32 kInterpViewProjectionOffset = 0x110, kInterpMatrixBytes = 0x40;
inline constexpr u32 kInterpCameraRingBank = 8, kInterpCameraRingBytes = 0x140;
// The processor's time stamp counter (the layer measures its own cost with it: a clock read is 7 ns, the steady clock's 25; the report converts with the two clocks' rates).
u64 vk_interp_ticks();

// A draw begins with its key, source binding identities within this pass and the ticks spent computing them.
void vk_interp_draw_begin(u64 key, u64 geometry, u64 sources, u64 key_ticks);

struct ParticleRewind {
    float position = 0;
    float clock = 0;
    float previous_weight = 0;
    u64 previous_address = 0;
    u32 previous_count = 0;
    u64 key = 0;  // the emitter's history (its identity and its place among the pass's draws of that emitter): the particle streams kept for the next step go by it
};
struct VertexAnimationBlend {
    float previous_phase = 0;
    float previous_weight = 0;
    ParticleRewind particle;
};
VertexAnimationBlend vk_interp_vertex_animation(u32 count_bits, u32 frame_bits);
// A particle draw's rewind: `emitter_key` names the emitter for as long as its effect is loaded (the program and the address of its static uniform block, which the effect's resource
// holds; the streams and the dynamic block are allocated anew each step and name nothing), and the draws of one emitter in a pass are told apart by their order. The clock and its step
// are the dynamic block's words (kParticleTimeWord, kParticleStepWord); the rewind needs the emitter's clock at the step before to have advanced by exactly the step before's length.
ParticleRewind vk_interp_particle_rewind(u64 emitter_key, u32 clock_bits, u32 step_bits);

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
struct InterpBankLayout {
    std::span<const u32> words;  // sorted offsets packed with the bank in bits 14 and up
    std::span<const u32> excluded;  // opaque static offsets inside the verified indexed lanes
    u64 key = 0;               // banks with distinct read sets require their own copies
    u8 indexed_lanes = 0;      // verified word offsets modulo four
    bool indirect = false;     // all words are eligible
    // The shader's selection is constant across draws. Expand a mixed bank
    // only when a binding extends beyond the range already seen.
    std::span<const u32> read_words(u32 bank, u32 count) const;
private:
    mutable std::vector<u32> expanded_words_;
    mutable u32 covered_words_ = 0;
};
// A graphics stage's uniform buffer (bank 3 and up) of the draw begun last: `host` is its guest memory (CPU-visible pool), `bytes` the size the draw binds. A blended copy is
// written at an offset aligned to the ring's alignment and the ring's use advances past it, aligned again.
struct ShapePose;
struct InterpProducer {
    u64 owner = 0;
    const ShapePose* shape = nullptr;
    const u32* previous_palette = nullptr;  // same native upload sequence and size as the selected endpoint
    std::span<const u32> instances;
    bool batch_palette = false;
    bool stencil_volume = false;
    bool depth_view = false;
    float clip_center_y = 0, clip_height = 0;  // vertical scissor in clip space, when narrower than the viewport
};
InterpBank vk_interp_bank(u32 nvn_stage, u32 bank, const InterpBankLayout& layout, u64 gpu_address, const u32* host, u64 bytes, InterpRing& ring, InterpProducer producer);
// A CPU-visible vertex stream (`stream`: its binding) of the draw begun last: `gpu_address` where it is, `host` its guest memory, `bytes` what the draw binds (at most
// kInterpStreamBytes). A blended copy goes into the ring as for vk_interp_bank (the ring's buffer is also a vertex buffer). A stream at the address its instance had in the last pass,
// with no motion left, is not compared: the streams the game builds each step are allocated anew (a stream it rewrites in place between steps is shown as it is).
inline constexpr u64 kInterpStreamBytes = 16u << 10;
InterpBank vk_interp_stream(u32 stream, u64 gpu_address, const u32* host, u64 bytes, InterpRing& ring);
// What the draw begun last binds for a bank instead of the guest's memory (the words in the ring), or null: for --trace-commands.
const u32* vk_interp_shown(u32 nvn_stage, u32 bank);
// The display slot the layer timed the pass being recorded by (for --trace-commands).
double vk_interp_pass_slot();  // display slot in paced mode, pass number when uncapped

void vk_interp_report(JsonWriter& json);

}  // namespace ttyd
