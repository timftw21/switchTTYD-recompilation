#pragma once
// The host side of NVN's objects. The game owns the storage of every NVN object (the device, a queue, a memory pool, a texture, ...)
// and calls Initialize on it; here Initialize makes one of the structures below and keeps a pointer to it inside the game's storage, so
// the object is still the game's to place and to copy where the console allows (only builders and state objects are copied, and those
// stay plain state, nvn_state.cpp). Finalize frees the structure.
//
// Where the pointer sits: the first 8 bytes of the storage, except for the device. The device's storage begins with two words the
// driver's own pure functions read and write (the window origin mode at +0 and the depth mode at +4, sdk 0x44f4c0 to 0x44f614), so its
// pointer is at +8.

#include <atomic>
#include <array>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "common/bytes.h"
#include "cpu/context.h"

namespace ttyd {

class JsonWriter;  // common/json.h
struct KEvent;  // system/kernel.h: the kernel's event, which a guest thread can wait on (nvnSyncWait)
// The Vulkan back end's records, hung off the objects they belong to (vk_resources.h, vk_texture.h, vk_queue.h).
struct VkPoolData;
struct VkTexData;
struct VkQueueData;
struct VkFlipRing;  // vk_queue.h: the images a window's flips are made of with the frame-rate enhancement
struct ShaderRow;
struct NvnBuffer;

// The object kinds the report counts.
enum class NvnKind : u8 { Device, Queue, MemoryPool, Buffer, Texture, TexturePool, Sampler, SamplerPool, Program, Sync, Event, Window, CommandBuffer, Count };
const char* nvn_kind_name(NvnKind kind);

struct NvnHeader {
    explicit NvnHeader(NvnKind k) : kind(k) {}
    NvnKind kind;
    u32 id = 0;       // creation order within the kind, starting at 1: the debug id the game can ask for
    u64 storage = 0;  // the game's storage address
};

// ---- the GPU's view of memory ---------------------------------------------------------------------------------------------------

// A view may still need its owner metadata when it is destroyed. The mapping and GPU resources
// have separate lifetimes and are released by MemoryPoolFinalize.
struct NvnPool : NvnHeader, std::enable_shared_from_this<NvnPool> {
    NvnPool() : NvnHeader(NvnKind::MemoryPool) {}
    u64 memory = 0;   // the guest address of the pool's memory (page aligned): CPU-visible pools stay where the game put them
    u64 size = 0;
    u32 flags = 0;    // NVNmemoryPoolFlags as the game set them in the builder
    u64 gpu_base = 0; // the GPU virtual address of byte 0 of the pool, in the address space of our own (nvn_memory.cpp)
    u64 created_present = 0;  // the present the back end was on when the game made it (for the message of a stop on an address of a finalized pool)
    u64 finalized_by = 0;     // the guest return address of its nvnMemoryPoolFinalize (lifetime diagnostics)
    bool cpu_visible = false;
    bool virtual_pool = false;
    u64 device = 0;   // the game's device storage
    VkPoolData* vk = nullptr;  // the pool's Vulkan buffer (vk_resources.cpp); null until it is needed for a pool without one
    // `vk` once vk_pool_data has found it complete (made, its contents in place): what a command's lookup reads without taking vk_resources.cpp's lock. Stored under the lock, cleared by
    // vk_pool_destroy; null before a command first uses the pool.
    std::atomic<VkPoolData*> vk_ready{nullptr};
    std::mutex pose_lock;
    std::unordered_map<u64, NvnBuffer*> pose_buffers;  // live shape and skeleton uploads by pool offset
};

struct ShapePose {
    std::array<u32, 12> previous{}, current{};
};

// The sprite instance bank stores a 3x4 transform, opacity and padding per slot.
inline constexpr u32 kSpriteInstanceWords = 16, kSpriteInstanceCapacity = 1024;
inline constexpr u32 kSpriteBankWords = kSpriteInstanceWords * kSpriteInstanceCapacity;

struct NvnBuffer : NvnHeader {
    NvnBuffer() : NvnHeader(NvnKind::Buffer) {}
    std::shared_ptr<NvnPool> pool;
    u64 offset = 0, size = 0;
    std::atomic<u64> decal_owner{0};  // source record of the decal uploaded into this buffer
    bool shape_uniform = false;
    u64 pose_step = 0;
    bool has_previous_pose = false;
    ShapePose pose;
    u32 palette_owner = 0;  // creation ID of this skeleton's first buffer
    u64 palette_bytes = 0, palette_step = 0;
    std::vector<u32> previous_palette;
    u64 saved_step = 0;
    u32 saved_owner = 0;
    std::vector<u32> saved_palette, saved_previous;
    std::vector<u32> visible_instances;  // source ordinals in this compacted batch
    u64 sprite_owner = 0;  // source array shared by the sprite's animation batches
};

// ---- textures and samplers ---------------------------------------------------------------------------------------------------------

struct NvnTexture : NvnHeader {
    NvnTexture() : NvnHeader(NvnKind::Texture) {}
    u32 target = 0, format = 0, flags = 0, samples = 0, depth_stencil_mode = 0;
    u32 width = 0, height = 0, depth = 0, levels = 0, stride = 0;
    u32 swizzle[4] = {};
    std::shared_ptr<NvnPool> pool;
    u64 offset = 0;
    u64 size = 0, alignment = 0;  // what the driver's own layout code said for this builder (nvnTextureGetStorageSize)
    u32 block_shape = 0;  // the block shape its file declares when that is not the driver's own choice (log2 of the GOBs down in bits 4 to 7, of the slices in bits 8 to 11); 0: the driver's choice
    u64 gpu_address = 0;
    VkTexData* vk = nullptr;      // the texture's image, made when it is first used (vk_texture.cpp)
    std::atomic<u32> window_id{0};  // the display surface identity shared by its swap-chain textures
};

// ---- the display: windows, syncs, events ---------------------------------------------------------------------------------------

// A sync's state is shared with the actions the completion threads run for it, so a sync that is finalized while its fence is pending is not a dangling
// pointer.
struct NvnSyncState {
    std::atomic<bool> signaled{false};
    std::atomic<u64> signal_order{0};  // which signal this was (1 for the first sync signalled in the run), 0 while unsignalled
    // What nvnSyncWait waits on: signalled together with `signaled`, so a waiting thread shows as blocked (the watchdog sees it) and wakes at once.
    std::shared_ptr<KEvent> event;
    // Where it is fenced: the queue and the timeline value at which it signals (null while it has no fence; a signal with no queue, such as the one a
    // window's texture gets when nothing was drawn into it, leaves the queue null). A wait on it from another queue is a GPU wait on that value.
    // With the recording thread (vk_recorder.h) these two are the recording thread's view: the fence the last item that armed the sync gave it, in the order of the items (the game's thread
    // only resets the sync at the call: epoch, signaled, event), so a wait item that precedes a later fence of the same sync still finds the fence it was made for.
    std::atomic<VkQueueData*> fence_queue{nullptr};
    std::atomic<u64> fence_value{0};
    std::atomic<bool> ever_fenced{false};  // an arm has run (fence_queue null then means "signalled at once"): a wait on a sync that never was is where the game would hang
    // A sync can be fenced again once it has signalled (the game reuses them): each fence takes a new epoch, and a signal that belongs to an older one is dropped.
    std::mutex fence_lock;
    u64 epoch = 0;  // protected by fence_lock
    // The last fence (reset) of the sync, for the report of what nvnSyncWait waited for (nvn_queue.cpp): the pass number it was made in, and by what (1 nvnQueueFenceSync, 2 the window's
    // acquire, 3 a command in a stream).
    std::atomic<u64> fenced_pass{0};
    std::atomic<u8> fenced_by{0};
};

struct NvnSync : NvnHeader {
    NvnSync() : NvnHeader(NvnKind::Sync) {}
    std::shared_ptr<NvnSyncState> state;
};

struct NvnEvent : NvnHeader {
    NvnEvent() : NvnHeader(NvnKind::Event) {}
    std::shared_ptr<NvnPool> pool;
    u64 offset = 0;
    u32* value = nullptr;  // the 32-bit word the event lives in (the pool's CPU memory)
};

struct NvnWindow : NvnHeader {
    NvnWindow() : NvnHeader(NvnKind::Window) {}
    u64 device = 0, native_window = 0;
    u32 texture_count = 0, active_count = 0, present_interval = 1;
    u64 texture_storage[4] = {};  // the game's NVNtexture storages, in swap-chain order
    NvnTexture* textures[4] = {};
    u32 crop[4] = {};
    // Swap chain state (nvn_window.cpp): the image on screen, the images queued for the next flips, the last texture handed out. The images are the game's textures, except with the
    // frame-rate enhancement (frame_rate.h), where a flip is of an image of the window's flip ring (below): `front`, `queued_mask` and `display_hold` then count ring images, and
    // the game's textures are only handed out (`acquired_mask`).
    s32 front = -1, last_acquired = -1;
    u32 queued_mask = 0;    // bit i: image i (texture i; ring image i with the enhancement) is presented and waiting for its flip
    u32 acquired_mask = 0;  // bit i: texture i is handed out and not yet presented
    // bit i: image i is on its way to the screen (ttyd's display thread still reads it): the game is not given it again until vk_display_release. Atomic so that releasing it needs no
    // lock: a run can end (a stop on a thread that holds the display lock) while the display thread is releasing, and neither may wait for the other (nvn_window.cpp).
    std::atomic<u32> display_hold{0};
    u64 presents = 0;
    // The GPU work that drew into texture i: the texture is free to draw into again once that queue's timeline reaches the value (vk_queue.cpp).
    VkQueueData* ready_queue[4] = {};
    u64 ready_value[4] = {};
    // With the recording thread (vk_recorder.h): the item that presented texture i last (0: none), so the acquire can tell whether ready_queue/ready_value[i] are final.
    u64 present_item[4] = {};
    // The flip ring (frame-rate enhancement only; null otherwise, and then nothing below is touched): vk_present copies the finished texture into a ring image and the flips, the display
    // thread and the acquire's pacing work on the ring images, so a game texture is free for the game as soon as its present is recorded (vk_queue.cpp, nvn_window.cpp).
    VkFlipRing* flip_ring = nullptr;
    u32 flip_count = 0;                 // the ring's images (0 until the first present)
    s32 flip_last = -1;                 // the ring image the last present took
    VkQueueData* flip_queue[8] = {};    // the GPU work that made ring image i (its copy): the display thread waits for the queue's timeline to reach the value
    u64 flip_value[8] = {};
};

// ---- descriptor pools, programs, queues, command buffers ---------------------------------------------------------------------------

// A texture or sampler descriptor pool: which texture (and a copy of its view state) or sampler (a copy of its 48 bytes of state) the
// game registered under each id. The console's driver writes hardware descriptors into the pool's memory for this; the capture
// back end keeps the registration instead.
//
// A registration names the storage of an NVNtexture, and the game may finalize that texture and initialize another in the same storage without registering the id again (the id is
// then stale: on the console its descriptor still describes the old texture). The entry keeps the creation id of the texture it was registered for, so a stale id is told from a
// current one: the bindless walk made a view of the old registration's format and levels on the new texture's image (a BC5 view of 9 levels on a BC7 image of 6, a 144 Hz validation
// run, 2026-12-01). Guest threads may register while the recording thread reads: an entry is written and read under its own sequence number (a seqlock: odd while a write is under
// way), so a reader always gets one registration whole.
struct NvnDescriptorPool : NvnHeader {
    explicit NvnDescriptorPool(NvnKind kind) : NvnHeader(kind) {}
    std::shared_ptr<NvnPool> pool;
    u64 offset = 0;
    u32 count = 0;                    // descriptors the pool holds
    struct Entry {
        u64 object = 0;               // the game's NVNtexture or NVNsampler storage
        u64 serial = 0;               // a texture's: the creation id (NvnTexture::id) of the texture at `object` when it was registered (0: none was alive there)
        alignas(8) u8 state[48] = {};  // the texture view (32 bytes of driver-layout state) or the sampler's 48 bytes at registration
        u32 sequence = 0;             // odd while a registration writes the entry (nvn_descriptor_write); only through std::atomic_ref
    };
    std::vector<Entry> entries;       // by id, sized once when the pool is initialized (never reallocated)
    std::atomic<u32> registered_end{0};  // one past the highest id ever registered
    std::atomic<u64> generation{0};   // counts the registrations, raised after the entry is written (vk_draw.cpp bind_pools: a draw finds the global arrays as the pool is, or brings them up to it)
};

// A registration: the entry's object, its serial and the first `bytes` of its state (the rest zero), then the pool's generation. Any guest thread.
void nvn_descriptor_write(NvnDescriptorPool& pool, u32 id, u64 object, u64 serial, const u8* state, size_t bytes);
// One registration whole: a copy of entry `id` (the caller checks the id against entries.size()). Any thread; it never waits for a lock.
NvnDescriptorPool::Entry nvn_descriptor_read(const NvnDescriptorPool& pool, u32 id);
u64 nvn_descriptor_read_retries();  // reads that met a registration under way and read again (the report's)

// One shader stage of a program: the code the game gave and a hash of it and of its control section (the identity step 1's BNSH
// variations are matched by).
struct NvnShaderStage {
    u32 stage = 0;                    // the control section's type word (the driver's class for the stage object, sdk 0x458230): 16 for every stage of this game, so
                                      // it does not name the pipeline stage. That is in the code's own header (the SPH), and NVNshaderStage numbers are vertex 0,
                                      // fragment 1, geometry 2, tessellation control 3, tessellation evaluation 4, compute 5 (BindProgram's mask bit 5, sdk 0x46a1b4)
    u64 code_address = 0;             // the GPU address of the code
    u64 control = 0;                  // the guest address of the control section
    u64 code_size = 0;
    u64 extra = 0;                    // the extra 64-bit value of nvnProgramSetShadersExt, 0 for nvnProgramSetShaders
    u64 code_hash = 0, control_hash = 0;
    const ShaderRow* row = nullptr;   // the stage of the shader files this code is (vk_shaders.h), null when the index does not know it
};

struct NvnProgram : NvnHeader {
    NvnProgram() : NvnHeader(NvnKind::Program) {}
    std::vector<NvnShaderStage> stages;
};

struct NvnQueue : NvnHeader {
    NvnQueue() : NvnHeader(NvnKind::Queue) {}
    u32 flags = 0;
    u64 submits = 0;
    VkQueueData* vk = nullptr;  // the Vulkan side of the queue (vk_queue.cpp)
};

struct NvnCommandBuffer : NvnHeader {
    NvnCommandBuffer() : NvnHeader(NvnKind::CommandBuffer) {}
    u64 device = 0;
    // Command memory: the chunk being written (words), its soft limit (the last 16 bytes are kept for the jump to the next chunk), and
    // its hard end. The numbers the game can read are the current chunk's (as the driver's are, sdk 0x444440).
    u32* chunk_begin = nullptr;
    u32* cursor = nullptr;
    u32* soft_end = nullptr;
    u32* hard_end = nullptr;
    u32* recording_start = nullptr;   // where this recording's first command is
    u32* registered = nullptr;        // the start of the commands written since the last boundary (the last record in control memory)
    u32* first_chunk_end = nullptr;   // where the first chunk's part of this recording ends (for the handle's length)
    bool chunk_changed = false;       // the recording moved to another chunk
    // Control memory: the game's memory for the driver's own bookkeeping; here a record per command chunk (the chunk's start and size).
    u8* control_begin = nullptr;
    u8* control_cursor = nullptr;
    u8* control_end = nullptr;
    // The out-of-memory callback: void (*)(NVNcommandBuffer*, event, size_t minimum, void* data); event 0 command memory, 1 control.
    u64 callback = 0, callback_data = 0;
    bool command_callback_enabled = true, control_callback_enabled = true;
    bool recording = false;
    u32 copy_row_stride = 0, copy_image_stride = 0;
    u64 commands_recorded = 0;
};

// ---- the device -----------------------------------------------------------------------------------------------------------------

// DeviceGetInteger exposes the GPU count of streaming multiprocessors and a scratch allocation factor (nvn_device.cpp).
// The latter does not measure how many warps can be active at once.
struct NvnDevice : NvnHeader {
    NvnDevice() : NvnHeader(NvnKind::Device) {}
    u32 flags = 0;
    u32 sm_count = 2;
    u32 compute_scratch_scale = 128;
    std::atomic<u64> fast_clears{0};  // clear values the game registered
};

NvnDevice* nvn_device();  // the one device, null before nvnDeviceInitialize

// Every live texture, in creation order (the frame summary and the full capture list them).
void nvn_textures_for_each(const std::function<void(const NvnTexture&)>& visit);
u64 nvn_texture_finalize_count();  // textures finalized so far: a pointer to a texture kept since a lower count may be to a deleted one
// The lock of the runtime's texture records. Held, it keeps every live texture alive: nvnTextureFinalize takes it before it detaches and deletes one (another guest
// thread can finalize textures while the render thread records).
std::unique_lock<std::mutex> nvn_texture_hold();
// The live texture whose NVNtexture is at `storage`, or null, from the runtime's own records (the caller holds nvn_texture_hold): it never reads the game's memory, which
// may be freed under a stale pool registration (nvn_object_at reads the storage).
NvnTexture* nvn_texture_live_at_held(u64 storage);
// For a report made at a hang from another thread: the lock, if it can be had within `ms` milliseconds (owns_lock() says), and whether `t` is a live texture (lock held).
std::unique_lock<std::mutex> nvn_texture_try_hold(u32 ms);
bool nvn_texture_is_live_held(const NvnTexture* t);
// The GPU's clock, nanoseconds since the run began: the guest's own CNTPCT clock (19.2 MHz), so timestamps a queue writes agree with the time the game reads.
u64 nvn_gpu_time_ns();

// ---- the GPU virtual address space (nvn_memory.cpp) ----------------------------------------------------------------------------

// The GPU addresses are the device's: a pool's address is the Vulkan device address of the buffer that holds it (vk_resources.cpp), so a shader that loads or stores through an
// address the game gave it (LDG, STG) reaches the memory, and an address the game wrote into a uniform buffer is real. They are what nvnBufferGetAddress and
// nvnTextureGetTextureAddress return and what command streams carry (they differ from run to run: nothing may be kept that depends on their value, the capture writes pool
// offsets).
NvnPool* nvn_pool_at_gpu(u64 gpu_address);         // the pool whose range holds the address, or null
void nvn_address_space_report(JsonWriter& json);   // the span of the pools' addresses and the smallest alignment any has
std::string nvn_describe_address(u64 gpu_address); // the pools around an address (for the message of a stop)
void* nvn_gpu_to_host(u64 gpu_address, u64 size);  // the guest memory behind [address, address + size): null unless one CPU-visible pool holds all of it
// The same for the host's own use (hashing shader code, capturing memory): any non-virtual pool, whatever its CPU access flags say (they bind the game, not us).
void* nvn_gpu_memory(u64 gpu_address, u64 size);
void nvn_pools_for_each(const std::function<void(const NvnPool&)>& visit);
u64 nvn_pool_generation();

// ---- the registry the report reads -----------------------------------------------------------------------------------------------

// Every object that was created, in order, with whether it is still alive. Created and finalized from guest threads.
struct NvnRegistry {
    std::mutex lock;
    u64 created[static_cast<size_t>(NvnKind::Count)] = {};
    u64 finalized[static_cast<size_t>(NvnKind::Count)] = {};
};
NvnRegistry& nvn_registry();
// Notes a new object: sets its id and storage and counts it. The storage is the game's.
void nvn_register_object(NvnHeader& object, u64 storage);
void nvn_unregister_object(NvnHeader& object);

// The game's storage of an object and our structure behind it.
template <class T>
T* nvn_object_at(u64 storage, size_t handle_offset = 0) {
    return *reinterpret_cast<T**>(storage + handle_offset);
}
template <class T>
void nvn_set_object(u64 storage, T* object, size_t handle_offset = 0) {
    *reinterpret_cast<T**>(storage + handle_offset) = object;
}

}  // namespace ttyd
