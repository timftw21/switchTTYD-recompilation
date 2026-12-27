#pragma once

#include <algorithm>
#include <array>
#include <map>
#include <span>
// Vulkan memory for NVN memory pools (DESIGN.txt section 4, step 4 M2): zero-copy where the CPU may see the pool, device-local where it may not.
//
// A pool the CPU may access is the guest's own memory, imported into Vulkan with VK_EXT_external_memory_host as ONE VkBuffer over the whole
// pool (every buffer usage, with a device address): the guest's writes are what the GPU reads and the GPU's writes are what the guest reads, no copy
// either way. The guest heap is demand-committed (cpu/arena.cpp), so the pool's range is committed before the import (the pages are pinned).
//
// A CPU_NO_ACCESS pool gets device-local memory through VMA. The driver does not copy a pool's contents when it initializes the pool (nvnMemoryPoolInitialize,
// sdk 0x456340: it records the builder's memory and size and maps that memory into the GPU service, 0x456620 and what it reaches), so what the GPU
// sees at the start is whatever the guest's memory holds: the game loads texture data into memory and then makes a pool over it. The device-local buffer
// therefore starts with the guest's bytes: the committed non-zero blocks are uploaded and the gaps are filled with zeros.
//
// Shader-code pools (flag 0x40, CPU no access) get a buffer only when something uses them as data. Physical and virtual pools stop the run when used.
//
// A buffer or texture address of the game is our own GPU address (nvn_memory.cpp); vk_resolve turns it into the VkBuffer of its pool and an offset
// (the lookup is nvn_pool_at_gpu's sorted interval search).

#include <functional>

#include "graphics/nvn_objects.h"
#include "graphics/vk_device.h"
#include "graphics/vk_queue.h"

namespace ttyd {

// Counters of what the back end did, for the run report and the frame summaries (vk_queue_report, vk_frame_report).
enum VkCounterId : u32 {
    kVcPoolsImported, kVcPoolBytesImported, kVcPoolsDevice, kVcPoolBytesDevice, kVcPoolsShaderCodeDeferred, kVcPoolInitialBytes,
    kVcSubmits, kVcSplits, kVcClears, kVcFills, kVcCopiesBufferBuffer, kVcCopiesBufferTexture, kVcCopiesTextureBuffer, kVcCopiesTextureTexture,
    kVcUniformUpdates, kVcBarriers, kVcRenderPasses, kVcDrawsNotRendered, kVcDispatchesNotRendered, kVcStateCommands,
    kVcImagesCreated, kVcImagesShared, kVcOverlappingImages, kVcAstcImages, kVcAstcBlocks, kVcUploads, kVcUploadBytes, kVcUploadsSkippedClean,
    kVcWriteWatchChecks, kVcWriteWatchDirtyPages, kVcScreenshots, kVcReports, kVcFences, kVcGpuWaits, kVcDraws, kVcDispatches,
    kVcOcclusionScopes, kVcOcclusionResets, kVcOcclusionReports, kVcOcclusionReportsNonzero, kVcOcclusionSamples,
    kVcImageStores, kVcSplitsForDescriptors, kVcSplitsForGpu, kVcCommandRingWaits, kVcCommandRingWaitUs,
    kVcCount
};
void vk_count(VkCounterId id, u64 n = 1);
u64 vk_counter(VkCounterId id);
const char* vk_counter_name(VkCounterId id);

struct VkPoolData {
    NvnPool* pool = nullptr;
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;     // device-local pools
    VkDeviceMemory imported = VK_NULL_HANDLE;  // imported host memory
    VkDeviceAddress address = 0;
    u64 size = 0;
    bool host_visible = false;              // imported guest memory (CPU-visible pools)
    bool contents_pending = false;          // a shader-code pool's device-local buffer that has not been given the guest's bytes (nothing has used the pool as data)
    u64 upload_value = 0;                   // completion of the last queued write of the initial contents
    GpuUse use;
    // Conservative envelope of render targets and GPU-written images, maintained under the submit lock.
    u64 image_begin = ~u64{0}, image_end = 0;
    void note_image(u64 offset, u64 bytes) {
        image_begin = std::min(image_begin, offset);
        image_end = std::max(image_end, offset + bytes);
    }
    // A uniform in a range the GPU can write need not have its draw-time
    // contents on the host yet. Keep these bounds under the submit lock too.
    u64 gpu_write_begin = ~u64{0}, gpu_write_end = 0;
    void note_buffer_write(u64 offset, u64 bytes) {
        gpu_write_begin = std::min(gpu_write_begin, offset);
        gpu_write_end = std::max(gpu_write_end, offset + bytes);
    }
    // Most recent observed CPU or recorded GPU buffer write to each 4 KiB page.
    std::vector<u64> page_version;
    u64 latest_version = 0;  // the highest of page_version (under g_pool_lock): vk_pool_written_since answers a version at or past it without looking at the pages
#ifdef _WIN32
    bool write_watch = false;
    std::vector<u64> initial_page_hashes;  // device-local copy diagnostics when shared pages lack write-watch
#endif
    std::map<u64, std::array<u8, 4096>> observed_pages;  // sampled pages in mappings without OS write watch
};

// The pool's Vulkan data, created now for a pool that has none yet (shader-code pools); stops the run for a virtual or physical pool.
VkPoolData& vk_pool_data(NvnPool& pool);
// nvnMemoryPoolInitialize and Finalize. Initialize stops the run when the memory cannot be imported or allocated.
void vk_pool_create(NvnPool& pool);
void vk_pool_destroy(NvnPool& pool);

struct VkBufferRange {
    VkBuffer buffer = VK_NULL_HANDLE;
    u64 offset = 0;
    VkPoolData* pool = nullptr;
};
// The VkBuffer and offset of `size` bytes at a GPU address of the game's; stops the run (naming `what`) when the range is in no pool or crosses one's end.
VkBufferRange vk_resolve(u64 gpu_address, u64 size, const char* what);
// The same, except that an address in no memory pool returns false (and `out` is left alone) instead of stopping the run, for a caller that has more to say about it than the address
// (build_stage_set names the stage and the bank). One pool lookup, where asking nvn_pool_at_gpu first and resolving after made two.
bool vk_resolve_if_mapped(u64 gpu_address, u64 size, const char* what, VkBufferRange& out);

// Updates page versions from Windows write-watch or the observed Linux range and returns the current version.
u64 vk_pool_sync_writes(VkPoolData& data, u64 offset = 0, u64 size = ~u64{0});
void vk_pool_gpu_write(VkQueueData& queue, const VkBufferRange& range, u64 size);
// The epoch of what vk_texture_needs_prepare's verdicts depend on (starts at 1): every GPU write into pool memory that vk_pool_gpu_write records (a page version of a device-local pool
// changes only with one) and every change vk_texture_prepare makes to an image's state (vk_texture.cpp) counts one. A verdict taken at one epoch holds while the epoch is the same.
extern std::atomic<u64> g_vk_texture_state_epoch;
inline u64 vk_texture_state_epoch() { return g_vk_texture_state_epoch.load(std::memory_order_acquire); }
// While one is alive, the second vk_pool_sync_writes of a pool with an OS write watch that this thread synced since the scope began answers with the first one's version and asks nothing:
// the walk over every registered texture (vk_draw.cpp bind_pools) asks about the 18 textures in CPU-visible pools one by one, and each such ask is a GetWriteWatch over its whole pool (8.6 us).
// A write the game makes between the two asks is seen by the next one (a draw that binds the texture, or the next command buffer). A pool without the watch (the guest heap's section
// mappings, Linux) compares only the pages asked about, so there every ask is made.
class VkPoolSyncCoalesce {
public:
    VkPoolSyncCoalesce();
    ~VkPoolSyncCoalesce();
    VkPoolSyncCoalesce(const VkPoolSyncCoalesce&) = delete;
    VkPoolSyncCoalesce& operator=(const VkPoolSyncCoalesce&) = delete;
};
void vk_pool_sync_selftest(const std::function<void(std::string_view, bool)>& check);  // the above, on made-up memory (no device)
// True when any page of [offset, offset + size) of the pool was written after `version`.
bool vk_pool_written_since(const VkPoolData& data, u64 offset, u64 size, u64 version);
u64 vk_write_version();
u64 vk_write_watch_ns();  // the total time the write-watch queries have taken (the report's cost of the watch)
void vk_pools_write_report(JsonWriter& json);  // the report member that counts CPU writes behind device-local pools since their contents were taken

// A buffer the back end owns (staging, readback): created through VMA.
struct VkOwnedBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    VkDeviceAddress address = 0;
    void* mapped = nullptr;
    u64 size = 0;
};
enum class VkBufferKind {
    Staging /* host, mapped, written by the CPU */,
    Readback /* host, mapped, read by the CPU */,
    CaptureReadback /* fixed-size host readback page with its own allocation */,
    DeviceScratch /* device-local, storage and transfer */,
    Shared /* host, mapped, and written by shaders through its device address (the shader guard's flag buffer) */
};
VkOwnedBuffer vk_create_buffer(u64 size, VkBufferKind kind);
void vk_make_compute_pipeline(std::span<const u32> code, u32 push_size, VkPipelineLayout& layout, VkPipeline& pipeline, VkDescriptorSetLayout set = VK_NULL_HANDLE);
void vk_destroy_buffer(VkOwnedBuffer& buffer);

// Runs `record` in a command buffer of its own and waits for it (setup work: pool contents, self-tests). Thread-safe.
void vk_immediate(const std::function<void(VkCommandBuffer)>& record);

}  // namespace ttyd
