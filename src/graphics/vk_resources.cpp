// Memory pools in Vulkan (vk_resources.h).

#include "graphics/vk_resources.h"

#include "diagnostics/crash_ring.h"
#include "graphics/capture.h"
#include "graphics/nvn_internal.h"
#include "graphics/vk_diag.h"
#include "graphics/vk_lifetime.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include <format>
#include <mutex>

#include "cpu/arena.h"

#ifdef _WIN32
#include <windows.h>
#include <common/xxhash.h>
#endif

namespace ttyd {

std::atomic<u64> g_vk_texture_state_epoch{1};

namespace {

constexpr u32 kPoolShaderCode = 0x40, kPoolPhysical = 0x100;
constexpr u64 kPage = 0x1000;
constexpr u64 kBlock = 64 * 1024;  // the unit the initial contents are scanned and uploaded in
constexpr u64 kStagingChunk = 16ull << 20;

u64 submit_setup(u64 staging_bytes, const std::function<void(VkCommandBuffer, VkOwnedBuffer&)>& record);
void wait_setup(u64 value);

std::atomic<u64> g_counters[kVcCount];
const char* const kCounterNames[kVcCount] = {
    "pools_imported", "pool_bytes_imported", "pools_device_local", "pool_bytes_device_local", "pools_shader_code_not_created", "pool_initial_bytes_copied",
    "submits", "splits", "clears", "buffer_fills", "copies_buffer_to_buffer", "copies_buffer_to_texture", "copies_texture_to_buffer", "copies_texture_to_texture",
    "uniform_updates", "barriers", "render_passes", "draws_not_rendered", "dispatches_not_rendered", "state_commands_recorded",
    "images_created", "images_shared_by_address", "overlapping_image_pairs", "astc_textures", "astc_blocks_decoded", "texture_uploads", "texture_upload_bytes", "texture_uploads_skipped_clean",
    "write_watch_checks", "write_watch_dirty_pages", "screenshots", "reports_written", "fences_signalled", "gpu_waits_recorded", "draws_executed", "dispatches_executed",
    "occlusion_scopes", "occlusion_resets", "occlusion_reports", "occlusion_reports_nonzero", "occlusion_samples_reported",
    "image_stores_to_pool", "command_buffers_split_for_descriptor_room", "command_buffers_split_to_start_the_gpu", "command_ring_waits_that_blocked", "command_ring_wait_us",
};
static_assert(std::size(kCounterNames) == kVcCount);

std::mutex g_pool_lock;
std::atomic<u64> g_write_version{0};
std::atomic<u64> g_write_watch_ns{0};  // the time spent in write-watch queries (GetWriteWatch and the page versions), for the report

VkBufferUsageFlags pool_usage() {
    return VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
           VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
           VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
}

// Imports the guest's memory of a CPU-visible pool as one buffer.
void import_pool(VkPoolData& d) {
    VkContext& v = vk();
    NvnPool& pool = *d.pool;
    if (pool.memory % v.host_pointer_alignment != 0 || pool.size % v.host_pointer_alignment != 0)
        vk_stop("memory pool", std::format("the pool at 0x{:x}+0x{:x} is not aligned to the host-pointer import alignment 0x{:x}", pool.memory, pool.size, v.host_pointer_alignment));
    arena_demand_touch(pool.memory, pool.size);  // the guest heap is committed on demand; the import pins every page, so they must exist
    VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.pNext = &external;
    info.size = pool.size;
    info.usage = pool_usage();
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vk_check(vkCreateBuffer(v.device, &info, nullptr, &d.buffer), "vkCreateBuffer (imported pool)");
    VkMemoryRequirements requirements;
    vkGetBufferMemoryRequirements(v.device, d.buffer, &requirements);
    VkMemoryHostPointerPropertiesEXT host{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    vk_check(vkGetMemoryHostPointerPropertiesEXT(v.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, reinterpret_cast<void*>(pool.memory), &host), "vkGetMemoryHostPointerPropertiesEXT");
    const u32 allowed = host.memoryTypeBits & requirements.memoryTypeBits;
    if (allowed == 0) vk_stop("memory pool", std::format("no memory type can hold the imported host memory of the pool at 0x{:x} (host 0x{:x}, buffer 0x{:x})", pool.memory, host.memoryTypeBits, requirements.memoryTypeBits));
    u32 type = 0;
    while (!(allowed & (1u << type))) ++type;
    if (!(v.memory.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
        vk_stop("memory pool", "the memory type for imported host memory is not host-coherent: the guest and the GPU would not see each other's writes");
    if (requirements.size > pool.size) vk_stop("memory pool", std::format("the buffer over the pool needs {} bytes of memory, the pool has {}", requirements.size, pool.size));
    VkImportMemoryHostPointerInfoEXT import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    import.pHostPointer = reinterpret_cast<void*>(pool.memory);
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    flags.pNext = &import;
    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocate.pNext = &flags;
    allocate.allocationSize = pool.size;
    allocate.memoryTypeIndex = type;
    vk_check(vkAllocateMemory(v.device, &allocate, nullptr, &d.imported), "vkAllocateMemory (host import)");
    vk_check(vkBindBufferMemory(v.device, d.buffer, d.imported, 0), "vkBindBufferMemory (host import)");
    d.host_visible = true;
    vk_count(kVcPoolsImported);
    vk_count(kVcPoolBytesImported, pool.size);
}

// The committed, non-zero 64 KiB blocks of the guest's memory for the pool, as (offset, size) runs.
std::vector<std::pair<u64, u64>> nonzero_blocks(const NvnPool& pool) {
    std::vector<std::pair<u64, u64>> runs;
    const u64 begin = pool.memory, end = pool.memory + pool.size;
    auto scan = [&](u64 from, u64 to) {
        for (u64 at = from; at < to; at += kBlock) {
            const u64 n = std::min<u64>(kBlock, to - at);
            const u64* words = reinterpret_cast<const u64*>(at);
            bool zero = true;
            for (u64 i = 0; i < n / 8 && zero; ++i) zero = words[i] == 0;
            if (zero) continue;
            const u64 offset = at - begin;
            if (!runs.empty() && runs.back().first + runs.back().second == offset) runs.back().second += n;
            else runs.emplace_back(offset, n);
        }
    };
#ifdef _WIN32
    for (u64 at = begin; at < end;) {
        MEMORY_BASIC_INFORMATION info{};
        if (VirtualQuery(reinterpret_cast<void*>(at), &info, sizeof info) == 0) break;
        const u64 region_end = std::min<u64>(reinterpret_cast<u64>(info.BaseAddress) + info.RegionSize, end);
        const bool readable = info.State == MEM_COMMIT && !(info.Protect & (PAGE_NOACCESS | PAGE_GUARD));
        if (readable) scan(at, region_end);
        at = region_end;
    }
#else
    scan(begin, end);
#endif
    return runs;
}

#ifdef _WIN32
u64 pool_page_hash(const u8* page, size_t bytes) {
    // Normalize a zero page to zero, including pages which were uncommitted when the pool was copied.
    static const std::array<char, kPage> zeros{};
    static const u64 full_zero = XXH64(zeros.data(), zeros.size(), 0);
    const u64 zero = bytes == zeros.size() ? full_zero : XXH64(zeros.data(), bytes, 0);
    return XXH64(page, bytes, 0) ^ zero;
}
#endif

void stage_pool_bytes(VkPoolData& d, u64 offset, u64 size, u8* upload) {
    const auto* source = reinterpret_cast<const u8*>(d.pool->memory + offset);
#ifdef _WIN32
    if (!d.write_watch) {
        // Hash exactly the bytes we upload. Reading back from write-combined upload memory stalls the CPU.
        alignas(64) std::array<u8, kPage> page;
        for (u64 i = 0; i < size; i += kPage) {
            const auto bytes = std::min(kPage, size - i);
            std::memcpy(page.data(), source + i, bytes);
            d.initial_page_hashes[(offset + i) / kPage] = pool_page_hash(page.data(), bytes);
            std::memcpy(upload + i, page.data(), bytes);
        }
        return;
    }
#endif
    std::memcpy(upload, source, size);
}

// From here on, a CPU write to the pool's guest memory is one the device-local copy does not have: the watch is reset, and the report counts the pages written
// since (vk_pools_write_report). Called when the pool's contents have been taken.
void watch_device_pool(const NvnPool& pool) {
#ifdef _WIN32
    ResetWriteWatch(reinterpret_cast<PVOID>(pool.memory), pool.size);
#else
    (void)pool;
#endif
}

// Snapshot the guest bytes before returning the pool to its owner. All GPU users
// submit on the same queue, so their work follows these transfers.
void fill_device_pool(VkPoolData& d) {
    NvnPool& pool = *d.pool;
    const std::vector<std::pair<u64, u64>> runs = nonzero_blocks(pool);
#ifdef _WIN32
    if (!d.write_watch) d.initial_page_hashes.assign((pool.size + kPage - 1) / kPage, 0);
#endif
    // The fill and the copies below are kernels the driver may run itself, over buffers of up to hundreds of MB: noted and checkpointed as commands (vk_diag.h).
    auto note_pool_job = [&](VkCommandBuffer cb, const char* kind, u64 bytes) {
        VkDiagCommand note;
        note.kind = kind;
        note.a = static_cast<u32>(pool.id);
        note.b = static_cast<u32>(bytes);
        note.c = static_cast<u32>(bytes >> 32);
        vk_diag_mark(cb, note);
    };
    u64 total = 0;
    for (const auto& r : runs) total += r.second;
    size_t next = 0;
    u64 done_in_run = 0, remaining = total;
    do {
        const u64 chunk = std::min(remaining, kStagingChunk);
        d.upload_value = submit_setup(chunk, [&](VkCommandBuffer cb, VkOwnedBuffer& staging) {
            if (remaining == total && total < pool.size) {
                u64 end = 0;
                for (const auto& [offset, bytes] : runs) {
                    if (offset > end) vkCmdFillBuffer(cb, d.buffer, end, offset - end, 0);
                    end = offset + bytes;
                }
                if (end < pool.size) vkCmdFillBuffer(cb, d.buffer, end, VK_WHOLE_SIZE, 0);
                note_pool_job(cb, "fill pool gaps", pool.size - total);
            }
            if (!chunk) return;
            std::vector<VkBufferCopy> copies;
            for (u64 filled = 0; filled < chunk;) {
                const auto& [start, bytes] = runs[next];
                const u64 size = std::min(bytes - done_in_run, chunk - filled);
                stage_pool_bytes(d, start + done_in_run, size, static_cast<u8*>(staging.mapped) + filled);
                copies.push_back({filled, start + done_in_run, size});
                filled += size;
                done_in_run += size;
                if (done_in_run == bytes) {
                    ++next;
                    done_in_run = 0;
                }
            }
            vk_check(vmaFlushAllocation(vk().vma, staging.allocation, 0, chunk), "vmaFlushAllocation (pool upload)");
            vkCmdCopyBuffer(cb, staging.buffer, d.buffer, static_cast<u32>(copies.size()), copies.data());
            note_pool_job(cb, "copy pool contents", chunk);
        });
        remaining -= chunk;
    } while (remaining);
    if (!nvn_options().faster_loading) {
        wait_setup(d.upload_value);
        d.upload_value = 0;
    }
    vk_count(kVcPoolInitialBytes, total);
    watch_device_pool(pool);
}

// The device-local buffer of a CPU_NO_ACCESS pool. Its contents are the guest's bytes as they were when the pool was made (`fill`), except for a shader-code pool, whose bytes
// nothing reads as data: the buffer exists so that the pool has a device address, and its contents are copied when a command first uses the pool (vk_pool_data).
void create_device_pool(VkPoolData& d, bool fill) {
    VkContext& v = vk();
    NvnPool& pool = *d.pool;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = pool.size;
    info.usage = pool_usage();
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo allocation{};
    allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    allocation.flags = pool.size >= (1u << 20) ? VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT : 0;
    vk_check(vmaCreateBuffer(v.vma, &info, &allocation, &d.buffer, &d.allocation, nullptr), "vmaCreateBuffer (device-local pool)");
    vk_count(kVcPoolsDevice);
    vk_count(kVcPoolBytesDevice, pool.size);
    if (fill) fill_device_pool(d);
    else d.contents_pending = true;
}

VkPoolData* make_pool_data(NvnPool& pool) {
    auto* d = new VkPoolData();
    d->pool = &pool;
    d->size = pool.size;
    d->page_version.assign((pool.size + kPage - 1) / kPage, 0);
#ifdef _WIN32
    MEMORY_BASIC_INFORMATION region{};
    d->write_watch = VirtualQuery(reinterpret_cast<void*>(pool.memory), &region, sizeof region) && region.Type == MEM_PRIVATE;
#endif
    if (pool.cpu_visible) import_pool(*d);
    else create_device_pool(*d, (pool.flags & kPoolShaderCode) == 0);
    VkBufferDeviceAddressInfo address{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    address.buffer = d->buffer;
    d->address = vkGetBufferDeviceAddress(vk().device, &address);
    return d;
}

}  // namespace

void vk_count(VkCounterId id, u64 n) { g_counters[id].fetch_add(n, std::memory_order_relaxed); }
u64 vk_counter(VkCounterId id) { return g_counters[id].load(std::memory_order_relaxed); }
const char* vk_counter_name(VkCounterId id) { return kCounterNames[id]; }

VkPoolData& vk_pool_data(NvnPool& pool) {
    if (pool.finalized_by) vk_stop("memory pool", std::format("a resource still references finalized pool {} (caller 0x{:x})", pool.id, pool.finalized_by));
    // The common case takes no lock: the pool's data was found complete by an earlier call (below), and nothing but vk_pool_destroy takes it back (it clears this under the lock).
    if (VkPoolData* ready = pool.vk_ready.load(std::memory_order_acquire)) return *ready;
    std::lock_guard lock(g_pool_lock);
    if (pool.virtual_pool) vk_stop("memory pool", "a virtual pool (sparse mappings) is used by a command: they are not implemented");
    if (pool.flags & kPoolPhysical) vk_stop("memory pool", "a physical pool is used by a command: they are not implemented");
    if (!pool.vk) pool.vk = make_pool_data(pool);
    if (pool.vk->contents_pending) {  // a shader-code pool that a command reads or writes as data now
        pool.vk->contents_pending = false;
        fill_device_pool(*pool.vk);
    }
    pool.vk_ready.store(pool.vk, std::memory_order_release);
    return *pool.vk;
}

// A pool that has no memory of its own to use (virtual and physical pools: a command that names one stops the run; the game creates none in the first 1,800 presents) still
// takes a range of the GPU address space: from 0x7000'0000'0000 up, where this device's allocations have not been seen to reach (the run report lists the lowest and the highest
// pool address, so a collision would show).
u64 vk_reserve_address(u64 size) {
    static std::atomic<u64> next{0x7000'0000'0000ull};
    return next.fetch_add((size + 0xFFFF) & ~u64{0xFFFF});
}

void vk_pool_create(NvnPool& pool) {
    if (pool.virtual_pool || (pool.flags & kPoolPhysical)) {
        pool.gpu_base = vk_reserve_address(pool.size);
        return;
    }
    std::lock_guard lock(g_pool_lock);
    if (!pool.vk) pool.vk = make_pool_data(pool);
    if (pool.vk->contents_pending) vk_count(kVcPoolsShaderCodeDeferred);  // shader code: the contents are copied only if something reads it as data
    // The game's addresses are the device's: a pool's GPU address is the device address of its buffer (so a shader's LDG and STG reach what the game gave it, and every
    // address in a uniform buffer is real).
    pool.gpu_base = pool.vk->address;
    vk_diag_pool_added(pool.gpu_base, pool.size);  // the global memory guard's table of the memory a shader may reach
    crash_ring_pool(pool.gpu_base, pool.size, true);  // and the crash forensics file's, which a dead process leaves behind
}

void vk_pool_destroy(NvnPool& pool) {
    VkPoolData* d;
    {
        std::lock_guard lock(g_pool_lock);
        d = pool.vk;
        pool.vk = nullptr;
        pool.vk_ready.store(nullptr, std::memory_order_release);
    }
    if (!d) return;
    vk_defer_destroy(d->use, [d] {
        VkContext& v = vk();
        wait_setup(d->upload_value);  // a pool can be finalized without ever being drawn
        vk_diag_pool_removed(d->address);
        crash_ring_pool(d->address, 1, false);
        if (d->allocation) vmaDestroyBuffer(v.vma, d->buffer, d->allocation);
        else {
            vkDestroyBuffer(v.device, d->buffer, nullptr);
            if (d->imported) vkFreeMemory(v.device, d->imported, nullptr);
        }
        delete d;
    }, "memory pool", pool.id);
}

bool vk_resolve_if_mapped(u64 gpu_address, u64 size, const char* what, VkBufferRange& out) {
    NvnPool* pool = nvn_pool_at_gpu(gpu_address);
    if (!pool) return false;
    if (vk_lifetime_on()) vk_lifetime_pool_resolved(*pool, gpu_address, size, what);  // run --lifetime-check: a finalized pool is a use after the end of its life
    const u64 offset = gpu_address - pool->gpu_base;
    if (offset > pool->size || size > pool->size - offset) vk_stop(what, std::format("the range 0x{:x}+0x{:x} runs past the end of its memory pool", gpu_address, size));
    VkPoolData& d = vk_pool_data(*pool);
    out = {d.buffer, offset, &d};
    return true;
}

VkBufferRange vk_resolve(u64 gpu_address, u64 size, const char* what) {
    VkBufferRange range;
    if (!vk_resolve_if_mapped(gpu_address, size, what, range)) vk_stop(what, std::format("the GPU address 0x{:x} is in no memory pool ({})", gpu_address, nvn_describe_address(gpu_address)));
    return range;
}

void vk_pool_sync_selftest(const std::function<void(std::string_view, bool)>& check) {
    alignas(kPage) static u8 memory[2 * kPage];
    NvnPool pool;
    pool.memory = reinterpret_cast<u64>(memory);
    pool.size = sizeof memory;
    VkPoolData d;  // write_watch stays false, as for the guest heap's section mappings
    d.pool = &pool;
    d.size = pool.size;
    d.host_visible = true;
    d.page_version.assign(2, 0);
    vk_pool_sync_writes(d, 0, kPage);
    const u64 before = vk_pool_sync_writes(d, kPage, kPage);
    memory[kPage] = 1;
    {
        const VkPoolSyncCoalesce coalesce;
        vk_pool_sync_writes(d, 0, kPage);
        vk_pool_sync_writes(d, kPage, kPage);
    }
    check("memory pools: inside one coalesced refresh a CPU write to the second texture of a pool without an OS write watch is seen, and the first texture is still clean",
          vk_pool_written_since(d, kPage, kPage, before) && !vk_pool_written_since(d, 0, kPage, before));
}

u64 vk_write_version() { return g_write_version.load(std::memory_order_acquire); }

u64 vk_write_watch_ns() { return g_write_watch_ns.load(std::memory_order_relaxed); }

// The CPU writes into the guest memory behind device-local pools since each pool's contents were taken: pages the device-local copies do not have.
void vk_pools_write_report(JsonWriter& json) {
    u64 pools = 0, bytes = 0, written_pools = 0, written_pages = 0, untracked_pools = 0;
    std::vector<std::string> samples;
    nvn_pools_for_each([&](const NvnPool& pool) {
        // A stop report can run on a thread already creating a pool.
        std::unique_lock lock(g_pool_lock, std::try_to_lock);
        if (!lock.owns_lock()) { ++untracked_pools; return; }
        const VkPoolData* d = pool.vk;
        if (!d || d->host_visible) return;
        ++pools;
        bytes += pool.size;
#ifdef _WIN32
        u64 pages = 0, start = pool.memory;
        const u64 end = pool.memory + pool.size;
        if (!d->write_watch) {
            if (d->initial_page_hashes.empty()) { ++untracked_pools; return; }
            while (start < end) {
                MEMORY_BASIC_INFORMATION info{};
                if (!VirtualQuery(reinterpret_cast<void*>(start), &info, sizeof info)) break;
                const u64 stop = std::min(end, reinterpret_cast<u64>(info.BaseAddress) + info.RegionSize);
                const bool readable = info.State == MEM_COMMIT && !(info.Protect & (PAGE_NOACCESS | PAGE_GUARD));
                for (; start < stop; start += kPage) {
                    const u64 hash = readable ? pool_page_hash(reinterpret_cast<const u8*>(start), std::min(kPage, end - start)) : 0;
                    pages += hash != d->initial_page_hashes[(start - pool.memory) / kPage];
                }
            }
        } else for (;;) {
            PVOID addresses[1024];
            ULONG_PTR count = 1024;
            DWORD granularity = 0;
            if (GetWriteWatch(0, reinterpret_cast<PVOID>(start), end - start, addresses, &count, &granularity) != 0) break;
            pages += count;
            if (count < 1024) break;
            start = reinterpret_cast<u64>(addresses[count - 1]) + kPage;
            if (start >= end) break;
        }
        if (pages) {
            ++written_pools;
            written_pages += pages;
            if (samples.size() < 8) samples.push_back(std::format("memory pool {} ({} KiB, flags 0x{:x}): {} pages", pool.id, pool.size >> 10, pool.flags, pages));
        }
#endif
    });
    json.key("device_local_pools_written_after_creation").begin_object().field("device_local_pools", pools).field("bytes", bytes).field("pools_with_cpu_writes", written_pools);
    json.field("pools_without_write_tracking", untracked_pools).field("pages_written", written_pages).field("note", "CPU writes to the guest memory behind a CPU_NO_ACCESS pool after its contents were copied to the device-local buffer: the copy does not have them");
    json.key("first_pools").begin_array();
    for (const std::string& s : samples) json.value(s);
    json.end_array().end_object();
}

namespace {
struct SyncCoalesce {
    u32 depth = 0;
    u32 count = 0;
    std::array<std::pair<const VkPoolData*, u64>, 16> done{};  // the pools synced since the outermost scope began, and the version each answered
};
thread_local SyncCoalesce t_coalesce;
u64 sync_writes(VkPoolData& d, u64 offset, u64 size);
}  // namespace

VkPoolSyncCoalesce::VkPoolSyncCoalesce() {
    if (t_coalesce.depth++ == 0) t_coalesce.count = 0;
}
VkPoolSyncCoalesce::~VkPoolSyncCoalesce() { --t_coalesce.depth; }

u64 vk_pool_sync_writes(VkPoolData& d, u64 offset, u64 size) {
    if (!d.host_visible) return vk_write_version();
#ifdef _WIN32
    const bool whole_pool = d.write_watch;  // one GetWriteWatch covers the pool; without it only the pages asked about are compared, so every ask must be made
#else
    const bool whole_pool = false;
#endif
    if (t_coalesce.depth == 0 || !whole_pool) return sync_writes(d, offset, size);
    for (u32 i = 0; i < t_coalesce.count; ++i)
        if (t_coalesce.done[i].first == &d) return t_coalesce.done[i].second;
    // Only a coalesced walk can answer a later request for different pages.
    const u64 version = sync_writes(d, 0, d.size);
    if (t_coalesce.count < t_coalesce.done.size()) t_coalesce.done[t_coalesce.count++] = {&d, version};
    return version;
}

namespace {
u64 sync_writes(VkPoolData& d, u64 offset, u64 size) {
    if (!d.host_visible || !size || offset >= d.size) return vk_write_version();
    std::lock_guard lock(g_pool_lock);
    const auto started = std::chrono::steady_clock::now();
    struct Timer {
        std::chrono::steady_clock::time_point started;
        ~Timer() { g_write_watch_ns.fetch_add(static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count()), std::memory_order_relaxed); }
    } timer{started};
    vk_count(kVcWriteWatchChecks);
    const u64 version = g_write_version.fetch_add(1, std::memory_order_acq_rel) + 1;
#ifdef _WIN32
    // A direct texture lookup only needs its own pages. Leave the write
    // watch armed on the rest of the pool until those pages are requested.
    const u64 base = d.pool->memory, end = base + offset + std::min(size, d.size - offset);
    u64 start = base + offset / kPage * kPage;
    while (d.write_watch) {
        PVOID addresses[1024];
        ULONG_PTR count = 1024;
        DWORD granularity = 0;
        if (GetWriteWatch(WRITE_WATCH_FLAG_RESET, reinterpret_cast<PVOID>(start), end - start, addresses, &count, &granularity) != 0) {
            d.write_watch = false;
            break;
        }
        for (ULONG_PTR i = 0; i < count; ++i) d.page_version[(reinterpret_cast<u64>(addresses[i]) - base) / kPage] = version;
        if (count) d.latest_version = version;
        vk_count(kVcWriteWatchDirtyPages, count);
        if (count < 1024) return version;
        start = reinterpret_cast<u64>(addresses[count - 1]) + kPage;
        if (start >= end) return version;
    }
#endif
    if (offset < d.size) {
        const u64 end = offset + std::min(size, d.size - offset);
        for (u64 page = offset / kPage; page * kPage < end; ++page) {
            const auto* data = reinterpret_cast<const u8*>(d.pool->memory + page * kPage);
            auto [it, first] = d.observed_pages.try_emplace(page);
            const u64 bytes = std::min(kPage, d.size - page * kPage);
            if (!first && std::memcmp(it->second.data(), data, bytes) == 0) continue;
            std::memcpy(it->second.data(), data, bytes);
            d.page_version[page] = version;
            d.latest_version = version;
            vk_count(kVcWriteWatchDirtyPages);
        }
    }
    return version;
}
}  // namespace

void vk_pool_gpu_write(VkQueueData& q, const VkBufferRange& range, u64 size) {
    if (!size) return;
    auto& d = *range.pool;
    d.note_buffer_write(range.offset, size);
    if (d.host_visible) {
        vk_barrier_readback(q.cb);
        if (capture_full()) capture_gpu_write(q, d.address + range.offset, size);
    }
    std::lock_guard lock(g_pool_lock);
    const u64 version = g_write_version.fetch_add(1, std::memory_order_acq_rel) + 1;
    const u64 last = (range.offset + size - 1) / kPage;  // vk_resolve checked the entire range
    std::fill(d.page_version.begin() + range.offset / kPage, d.page_version.begin() + last + 1, version);
    d.latest_version = version;
    g_vk_texture_state_epoch.fetch_add(1, std::memory_order_release);  // after the page versions: a reader of the new epoch sees them (vk_texture_needs_prepare)
}

bool vk_pool_written_since(const VkPoolData& d, u64 offset, u64 size, u64 version) {
    if (!size || offset >= d.size) return false;
    std::lock_guard lock(g_pool_lock);
    if (d.latest_version <= version) return false;  // no page of the pool was written after `version`
    const u64 last = (offset + std::min(size, d.size - offset) - 1) / kPage;
    for (u64 page = offset / kPage; page <= last; ++page)
        if (d.page_version[page] > version) return true;
    return false;
}

VkOwnedBuffer vk_create_buffer(u64 size, VkBufferKind kind) {
    VkContext& v = vk();
    VkOwnedBuffer out;
    out.size = size;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo allocation{};
    switch (kind) {
        case VkBufferKind::Staging:
            info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
            allocation.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
            break;
        case VkBufferKind::Readback:
        case VkBufferKind::CaptureReadback:
            info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
            allocation.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
            if (kind == VkBufferKind::CaptureReadback) allocation.flags |= VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
            break;
        case VkBufferKind::DeviceScratch:
            info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            allocation.flags = size >= (32u << 20) ? VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT : 0;
            break;
        case VkBufferKind::Shared:
            info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
            allocation.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
            break;
    }
    VmaAllocationInfo result{};
    vk_check(vmaCreateBuffer(v.vma, &info, &allocation, &out.buffer, &out.allocation, &result), "vmaCreateBuffer");
    out.mapped = result.pMappedData;
    if (kind == VkBufferKind::DeviceScratch || kind == VkBufferKind::Shared) {
        VkBufferDeviceAddressInfo address{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        address.buffer = out.buffer;
        out.address = vkGetBufferDeviceAddress(v.device, &address);
    }
    return out;
}

void vk_make_compute_pipeline(std::span<const u32> code, u32 push_size, VkPipelineLayout& layout, VkPipeline& pipeline, VkDescriptorSetLayout set) {
    VkDevice device = vk().device;
    VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    module_info.codeSize = code.size_bytes();
    module_info.pCode = code.data();
    VkShaderModule module;
    vk_check(vkCreateShaderModule(device, &module_info, nullptr, &module), "vkCreateShaderModule (compute pass)");
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size};
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.setLayoutCount = set ? 1 : 0;
    li.pSetLayouts = &set;
    li.pushConstantRangeCount = 1;
    li.pPushConstantRanges = &range;
    vk_check(vkCreatePipelineLayout(device, &li, nullptr, &layout), "vkCreatePipelineLayout (compute pass)");
    VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main", nullptr};
    pi.layout = layout;
    vk_check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pi, nullptr, &pipeline), "vkCreateComputePipelines (compute pass)");
    vkDestroyShaderModule(device, module, nullptr);
}

void vk_destroy_buffer(VkOwnedBuffer& buffer) {
    if (buffer.buffer) vmaDestroyBuffer(vk().vma, buffer.buffer, buffer.allocation);
    buffer = {};
}

namespace {

VkSemaphore setup_timeline = VK_NULL_HANDLE;

void wait_setup(u64 value) {
    if (!value) return;
    VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wait.semaphoreCount = 1;
    wait.pSemaphores = &setup_timeline;
    wait.pValues = &value;
    const VkResult waited = vkWaitSemaphores(vk().device, &wait, 30'000'000'000ull);
    if (waited == VK_TIMEOUT) vk_stop("wait", "a setup GPU job did not finish within 30 s");
    vk_check(waited, "vkWaitSemaphores (setup)");
}

u64 submit_setup(u64 staging_bytes, const std::function<void(VkCommandBuffer, VkOwnedBuffer&)>& record) {
    struct Slot {
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkOwnedBuffer staging;
        u64 value = 0;
    };
    static std::array<Slot, 3> slots;  // up to 48 MiB of reusable upload memory
    static u64 submitted = 0;
    static std::mutex lock;
    static VkCommandPool pool = VK_NULL_HANDLE;
    VkContext& v = vk();
    std::lock_guard guard(lock);
    if (!pool) {
        VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pool_info.queueFamilyIndex = v.queue_family;
        vk_check(vkCreateCommandPool(v.device, &pool_info, nullptr, &pool), "vkCreateCommandPool (immediate)");
        VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocate.commandPool = pool;
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 1;
        for (auto& slot : slots)
            vk_check(vkAllocateCommandBuffers(v.device, &allocate, &slot.cb), "vkAllocateCommandBuffers (setup)");
        VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        info.pNext = &type;
        vk_check(vkCreateSemaphore(v.device, &info, nullptr, &setup_timeline), "vkCreateSemaphore (setup)");
    }
    Slot& slot = slots[submitted % slots.size()];
    const VkCommandBuffer cb = slot.cb;
    if (slot.value) {
        wait_setup(slot.value);
        vk_check(vkResetCommandBuffer(cb, 0), "vkResetCommandBuffer (setup)");
    }
    if (slot.staging.size < staging_bytes) {
        vk_destroy_buffer(slot.staging);
        slot.staging = vk_create_buffer(std::bit_ceil(staging_bytes), VkBufferKind::Staging);
    }
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cb, &begin), "vkBeginCommandBuffer (immediate)");
    record(cb, slot.staging);
    // the transfers are visible to everything after (the next submits are on the same queue, so a memory barrier at the end is all it takes)
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cb, &dependency);
    vk_check(vkEndCommandBuffer(cb), "vkEndCommandBuffer (immediate)");
    VkCommandBufferSubmitInfo cb_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cb_info.commandBuffer = cb;
    VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signal.semaphore = setup_timeline;
    signal.value = ++submitted;
    signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &cb_info;
    submit.signalSemaphoreInfoCount = 1;
    submit.pSignalSemaphoreInfos = &signal;
    {
        std::lock_guard queue_guard(v.queue_lock);
        vk_check(vkQueueSubmit2(v.queue, 1, &submit, VK_NULL_HANDLE), "vkQueueSubmit2 (setup)");
    }
    slot.value = signal.value;
    return slot.value;
}

}  // namespace

void vk_immediate(const std::function<void(VkCommandBuffer)>& record) {
    static std::mutex lock;
    std::lock_guard guard(lock);  // keep immediate callers serialized through completion
    wait_setup(submit_setup(0, [&](VkCommandBuffer cb, VkOwnedBuffer&) { record(cb); }));
}

}  // namespace ttyd
