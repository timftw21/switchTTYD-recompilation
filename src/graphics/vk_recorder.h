#pragma once
// The recording thread (the frame-rate enhancement's third performance round, P3, knowledge/README.md "The recording thread").
//
// The game's main thread records everything the game submits: the walk of the command streams and their translation to Vulkan calls (vk_queue.cpp, vk_draw.cpp) cost it about 4 ms of
// an update pass and 3.3 ms of each render-only pass, and at 144 Hz a step (33.3 ms: one update pass and about 3.8 render-only passes) did not fit with them. With the frame-rate enhancement
// on, the NVN calls that reach the back end are items of a FIFO instead, and a thread of its own ("vk recorder") runs them in order, each under the submit lock, as the game's thread did:
//   Submit (nvnQueueSubmitCommands), FenceSync, WaitSync, Flush (nvnQueueFlush), AcquireArm (the arming half of nvnWindowAcquireTexture), FlipCopy and Present (nvnQueuePresentTexture).
// The game's thread keeps only what the game and its scheduler read at once: the window's slots and flips (nvn_window.cpp), the pass counts, and the sync's reset.
//
// What makes it equal to recording on the game's thread (the order of the rules is the order they are checked in the report's `recording_thread`):
//  - Each item carries the pass as it was when it was enqueued (frame_rate.h, FramePassView) and the registers of the game's thread (a stop on the recording thread still names the thread and
//    the caller of the NVN function). The recorder installs the view for the item, so the accessors the back end reads answer for that pass.
//  - One pass in flight: the present of a pass waits until the recorder has run the previous pass's Present (vk_recorder_bound_pass). The game's per-pass ring buffers have two slots and its
//    palette and pose logic assumes one pass of overlap at most.
//  - An update can run while the preceding pass is recorded. Shape binds carry their poses and a skeleton slot about to be overwritten retains the old palette pair under the pool lock.
//    A single-slot shape, a scratch buffer rotation and the render task wait for that preceding pass (frame_rate.cpp). Display changes drain the recorder first.
//    Texture registrations travel in the FIFO. New textures and memory pools have independent storage. Changes to objects the recorder reads outside the FIFO
//    (finalization, texels, sampler registrations, program shaders and queue finishes) drain it first (nvn_proc_table.cpp).
//    A drain waits for the items enqueued before the call (any thread's), and never while holding the submit lock, the display lock or a lock the recorder takes.
//  - A sync is reset by the game's thread at the call (epoch, unsignalled), so a wait on it sees "not signalled" from then on, as on the console, and armed by the recorder when the item
//    runs (the queue's value after the flush); a signal of an older epoch is dropped (nvn_sync_signal).
//  - The ring image of a flip has no PresentedFrame until the recorder has recorded its copy: the flip is queued at the present, the recorder publishes the frame (nvn_window_flip_publish)
//    and the flip timer does not deliver a due flip before (it counts them: nvn.windows[].flip_ring.flips_waiting_for_recording).
//  - During a movie (frame_rate_movie_interpolation_epoch() != 0 without a display clock, or a pass that draws the movie's picture with one) every enqueue is followed by a wait for it: the decoders
//    write texture memory on threads of their own.
// Not with a frame summary or a diagnostic that needs the walk in the game's order (NvnOptions::recording_thread), nor at 30 Hz, nor with run --recording-thread off: the code is then the
// game's thread's own, unchanged.

#include <chrono>

#include "common/json.h"
#include "graphics/frame_rate.h"
#include "graphics/nvn_objects.h"

namespace ttyd {

struct NvnOptions;

// Whether the run records on a thread of its own (nvn_start): the option on, the capture off, none of the diagnostics that need the walk in the game's order. The thread is made at the
// first item.
void vk_recorder_configure(const NvnOptions& options);
// Items are enqueued now: the run is configured for it and the frame-rate enhancement is on (two atomic loads).
bool vk_recorder_active();
// The thread has been made (so a drain has something to wait for).
bool vk_recorder_started();
// The calling thread is the recording thread.
bool vk_recorder_on_thread();
// A guest stack of the recording thread's own, for the translated driver functions it calls (run --check-recording): the address of its top.
u64 vk_recorder_guest_stack();

// What perf_note_present_interval is told at a present (the performance capture's verdict), carried to the recorder with the Present item.
struct PresentNote {
    u32 interval = 1;
    double display_hz = 60.0;
    bool enhanced = false;
};

// ---- the items (the game's threads; each returns the item's number, 1 up, the order of the FIFO) ---------------------------------------------------------------------------------------------
// The registers of the calling thread (`c`) and the pass view of the moment go with the item. The FIFO holds a few dozen: a producer waits for a place when it is full.
// A submit with more handles than an item holds returns 0 and nothing was enqueued: the caller drains and submits on its own thread.
u64 vk_recorder_submit(Context& c, NvnQueue& queue, u32 count, const u64* handles);
void vk_recorder_register_texture(Context& c, NvnDescriptorPool& pool, u32 id, u64 texture, u64 serial, const u8* view);
u64 vk_recorder_fence_sync(Context& c, NvnQueue& queue, NvnSync& sync, u64 epoch);  // `epoch`: vk_sync_reset's, made at the call
u64 vk_recorder_wait_sync(Context& c, NvnQueue& queue, NvnSync& sync);
u64 vk_recorder_flush(Context& c, NvnQueue& queue);
u64 vk_recorder_acquire_arm(Context& c, NvnWindow& window, u32 index, NvnSync& sync, u64 epoch);
// The copy of the finished window texture into ring image `flip`, the readiness measure's arm for the flip (`slot_start` is nvn_window_present's; time_point{} for none) and the publication of
// the flip's frame (the window's crop is taken now). `view` is the pass's, taken before nvn_window_present counted it.
u64 vk_recorder_flip_copy(Context& c, const FramePassView& view, NvnQueue& queue, NvnWindow& window, u32 index, u32 flip, u64 frame, std::chrono::steady_clock::time_point slot_start);
// vk_present and what follows it (the pools' retirement).
u64 vk_recorder_present(Context& c, const FramePassView& view, NvnQueue& queue, NvnWindow& window, u32 index, u64 frame, const PresentNote& note);

// ---- waiting for it (the game's threads) -------------------------------------------------------------------------------------------------------------------------------------------------------
bool vk_recorder_done(u64 item);  // the item has run (0 is always done)
// One pass in flight: called after a pass's Present item is enqueued: waits until the Present item of the pass before has run, and remembers this one.
void vk_recorder_bound_pass(u64 present_item);
// Snapshot the last submitted item at the step boundary. Workers only
// wait for that item, never for commands from their own update.
void vk_recorder_begin_update();
bool vk_recorder_update_pending();
void vk_recorder_wait_previous_pass();
// Drain every item enqueued before the call.
void vk_recorder_drain_entry(u32 nvn_index);  // an NVN entry point that must see the recorder idle (nvn_proc_table.cpp)
void vk_recorder_drain_other();           // a place in the front end that needs it (the first present, a submit too large for an item)
// The run is ending: waits up to ten seconds (a report written by a stop must not hang on a recorder that is the reason for it) and says nothing if it could not.
void vk_recorder_drain_for_end();

// The run report's nvn.recording_thread object.
void vk_recorder_report(JsonWriter& json);

}  // namespace ttyd
