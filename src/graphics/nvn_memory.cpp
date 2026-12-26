// NVN memory: pools, buffers and the GPU's address space.
//
// A pool is the game's own guest memory, page aligned. A CPU-visible pool is never copied: its guest address stays what the game gave and
// is imported into Vulkan as one buffer (vk_resources.cpp, DESIGN.txt section 4); a CPU_NO_ACCESS pool gets device-local memory holding the guest's
// bytes as they were when the pool was made. The pool also gets a range of GPU virtual addresses in an address space of our own, which is what
// buffer and texture addresses are made from.
//
// Layout facts, all from the driver (sdk, translated):
//   memory pool flags (builder word at +4, default 0x21; MemoryPoolInitialize 0x456340 decodes them):
//       0x1 CPU no access   0x2 CPU uncached   0x4 CPU cached   0x8 GPU no access   0x10 GPU uncached   0x20 GPU cached
//       0x40 shader code    0x80 compressible  0x100 physical   0x200 virtual
//   nvnMemoryPoolMap (0x456520) is the pool's memory when the pool is not virtual and the CPU may access it, else null
//   nvnMemoryPoolGetFlags (0x4565e0) is the flags the builder had (the low 25 bits), GetSize the size, GetBufferAddress the GPU address
//   nvnBufferInitialize (0x443f40) fails when the pool is physical (flag 0x100); the buffer keeps pool, offset and size
//   nvnBufferGetAddress (0x443fd0) is the pool's GPU address plus the buffer's offset; nvnBufferMap (0x443fa0) is the CPU address plus it
// A pool's memory and size must be page (4 KiB) aligned; the driver maps it into the GPU service and fails the call (returns false)
// otherwise.

#include <algorithm>
#include <map>

#include "diagnostics/perf.h"
#include "graphics/frame_rate.h"
#include "graphics/nvn_internal.h"
#include "graphics/nvn_objects.h"
#include "graphics/vk_diag.h"
#include "graphics/vk_lifetime.h"
#include "graphics/vk_queue.h"
#include "graphics/vk_resources.h"

namespace ttyd {

namespace {

constexpr u32 kPoolCpuNoAccess = 0x1, kPoolPhysical = 0x100, kPoolVirtual = 0x200;
constexpr u64 kPage = 0x1000;

// GPU address -> pool. Pools come and go at load time and are looked up when a queue submits or a report is written, so one lock does.
struct GpuSpace {
    std::mutex lock;
    std::map<u64, std::shared_ptr<NvnPool>> pools;  // by gpu_base
    u64 lowest = ~u64{0}, highest = 0, min_alignment = ~u64{0};  // for the report: the span of the pools' device addresses and the smallest alignment any pool's address has
    struct Gone {
        u32 id;
        u64 base, size;
        u32 flags;
        u64 memory, created_present, finalized_present;  // the pool's guest storage, and when it was made and finalized
        u64 caller;  // the guest return address of the nvnMemoryPoolFinalize call
    };
    std::vector<Gone> finalized;  // the last pools that were finalized (for the message of a stop on an address nothing holds)
    u64 invalidated_bindings = 0;
} g_space;

// Only live GPU addresses resolve. The SDK drops the mapping at pool finalization (0x4564b0, 0x4566dc,
// 0x4625f4). A shader may declare a bank left over from a previous model without executing a load from it.
// Such state must not keep a mapping alive across scene changes.
//
// Cache the host records on each thread. A generation change invalidates all hits, including reuse
// of the same device address. Holding the record across a lookup does not retain the Vulkan allocation.
std::atomic<u64> g_pool_generation{1};
struct PoolCache {
    static constexpr u32 kEntries = 8;  // a draw's buffers sit in a handful of pools
    struct Entry {
        u64 base, size;
        std::shared_ptr<NvnPool> pool;
    };
    u64 generation = 0;
    u32 count = 0, next = 0;
    Entry entry[kEntries];
};
thread_local PoolCache t_pool_cache;

}  // namespace

NvnPool* nvn_pool_at_gpu(u64 gpu_address) {
    PoolCache& cache = t_pool_cache;
    if (cache.generation == g_pool_generation.load(std::memory_order_acquire))
        for (u32 i = 0; i < cache.count; ++i)
            if (gpu_address - cache.entry[i].base < cache.entry[i].size) return cache.entry[i].pool.get();  // unsigned: below the base is a miss too
    std::lock_guard lock(g_space.lock);
    auto it = g_space.pools.upper_bound(gpu_address);
    if (it != g_space.pools.begin() && gpu_address < std::prev(it)->first + std::prev(it)->second->size) {
        const auto& pool = std::prev(it)->second;
        const u64 generation = g_pool_generation.load(std::memory_order_relaxed);  // under the lock: what the search just saw
        if (cache.generation != generation) {
            cache.generation = generation;
            cache.count = cache.next = 0;
        }
        PoolCache::Entry& slot = cache.entry[cache.next];
        slot = {pool->gpu_base, pool->size, pool};
        cache.next = (cache.next + 1) % PoolCache::kEntries;
        cache.count = std::max(cache.count, cache.next == 0 ? PoolCache::kEntries : cache.next);
        return pool.get();
    }
    return nullptr;
}

std::string nvn_describe_address(u64 gpu_address) {
    std::lock_guard lock(g_space.lock);
    auto it = g_space.pools.upper_bound(gpu_address);
    std::string text = std::format("{} pools alive", g_space.pools.size());
    if (it != g_space.pools.begin()) {
        const NvnPool* below = std::prev(it)->second.get();
        text += std::format("; the pool below: id {} at 0x{:x} size 0x{:x} flags 0x{:x}", below->id, below->gpu_base, below->size, below->flags);
    }
    if (it != g_space.pools.end()) text += std::format("; the pool above: id {} at 0x{:x} size 0x{:x} flags 0x{:x}", it->second->id, it->second->gpu_base, it->second->size, it->second->flags);
    for (const auto& gone : g_space.finalized)
        if (gpu_address >= gone.base && gpu_address < gone.base + gone.size) {
            text += std::format("; a finalized pool held it: id {} at 0x{:x} size 0x{:x} flags 0x{:x} (storage 0x{:x}, made at present {}, finalized at present {} by the call returning to 0x{:x})", gone.id, gone.base, gone.size, gone.flags, gone.memory, gone.created_present, gone.finalized_present, gone.caller);
            for (const auto& [base, live] : g_space.pools)  // a live pool over the same guest storage (made again: its GPU address may differ)
                if (gone.memory >= live->memory && gone.memory < live->memory + live->size) text += std::format(" [its storage is now in pool {} at GPU 0x{:x}, made at present {}]", live->id, live->gpu_base, live->created_present);
        }
    return text;
}

void* nvn_gpu_to_host(u64 gpu_address, u64 size) {
    const NvnPool* pool = nvn_pool_at_gpu(gpu_address);
    if (!pool || !pool->cpu_visible || pool->virtual_pool) return nullptr;
    const u64 offset = gpu_address - pool->gpu_base;
    return offset <= pool->size && size <= pool->size - offset ? reinterpret_cast<void*>(pool->memory + offset) : nullptr;
}

void* nvn_gpu_memory(u64 gpu_address, u64 size) {
    const NvnPool* pool = nvn_pool_at_gpu(gpu_address);
    if (!pool || pool->virtual_pool) return nullptr;
    const u64 offset = gpu_address - pool->gpu_base;
    return offset <= pool->size && size <= pool->size - offset ? reinterpret_cast<void*>(pool->memory + offset) : nullptr;
}

void nvn_address_space_report(JsonWriter& json) {
    std::lock_guard lock(g_space.lock);
    json.key("gpu_address_space").begin_object().field("pools", g_space.pools.size());
    if (!g_space.pools.empty())
        json.field("lowest_address", std::format("0x{:x}", g_space.lowest)).field("highest_address", std::format("0x{:x}", g_space.highest)).field("smallest_alignment_of_a_pool_address", g_space.min_alignment);
    json.field("bindings_invalidated_on_finalize", g_space.invalidated_bindings);
    json.field("note", "Pool addresses expire at finalize. Vulkan buffers stay alive through completion of their last submitted use.").end_object();
}

u64 nvn_pool_generation() { return g_pool_generation.load(std::memory_order_acquire); }

void nvn_pools_for_each(const std::function<void(const NvnPool&)>& visit) {
    std::lock_guard lock(g_space.lock);
    for (const auto& [base, pool] : g_space.pools) visit(*pool);
}

}  // namespace ttyd

using namespace ttyd;

// bool nvnMemoryPoolInitialize(NVNmemoryPool* pool, const NVNmemoryPoolBuilder* builder)
NVN_FN(MemoryPoolInitialize) {
    PerfScope zone(PerfZone::NvnPoolCreate);
    const u64 storage = arg(c, 0), builder = arg(c, 1);
    const u64 device = nvn_driver_value(c, "MemoryPoolBuilderGetDevice", {builder});
    const u32 flags = static_cast<u32>(nvn_driver_value(c, "MemoryPoolBuilderGetFlags", {builder}));
    const u64 memory = nvn_driver_value(c, "MemoryPoolBuilderGetMemory", {builder});
    const u64 size = nvn_driver_value(c, "MemoryPoolBuilderGetSize", {builder});
    perf_count(PerfCounter::PoolsCreated);
    perf_count(PerfCounter::PoolBytes, size);
    const bool is_virtual = (flags & kPoolVirtual) != 0;
    // The driver maps the memory into the GPU service, which needs whole pages; a virtual pool has no storage of its own.
    if (size == 0 || (size & (kPage - 1)) != 0 || (!is_virtual && (memory == 0 || (memory & (kPage - 1)) != 0))) return set_result(c, 0);
    auto pool = std::make_shared<NvnPool>();
    pool->memory = is_virtual ? 0 : memory;
    pool->size = size;
    pool->flags = flags;
    pool->cpu_visible = (flags & kPoolCpuNoAccess) == 0;
    pool->virtual_pool = is_virtual;
    pool->device = device;
    nvn_register_object(*pool, storage);
    // The Vulkan side: the guest's own memory imported as one buffer (CPU-visible), or device-local memory seeded with the guest's bytes (CPU no access). The pool's GPU
    // address is that buffer's device address (the game's addresses are the device's, so a shader that loads from an address it was given reaches the memory).
    vk_pool_create(*pool);
    pool->created_present = vk_diag_present_now();
    {
        std::lock_guard lock(g_space.lock);
        const auto after = g_space.pools.lower_bound(pool->gpu_base);
        const bool overlaps = (after != g_space.pools.end() && after->first < pool->gpu_base + size) || (after != g_space.pools.begin() && std::prev(after)->first + std::prev(after)->second->size > pool->gpu_base);
        if (overlaps) nvn_unsupported(c, __func__, "a memory pool whose Vulkan device address range overlaps another pool's");
        g_space.pools[pool->gpu_base] = pool;
        g_pool_generation.fetch_add(1, std::memory_order_release);
        g_space.lowest = std::min(g_space.lowest, pool->gpu_base);
        g_space.highest = std::max(g_space.highest, pool->gpu_base + size);
        g_space.min_alignment = std::min<u64>(g_space.min_alignment, pool->gpu_base & -pool->gpu_base);
    }
    std::memset(reinterpret_cast<void*>(storage), 0, 16);
    nvn_set_object(storage, pool.get());
    set_result(c, 1);
}

// void nvnMemoryPoolFinalize(NVNmemoryPool*)
NVN_FN(MemoryPoolFinalize) {
    const u64 storage = arg(c, 0);
    auto pool = nvn_object_at<NvnPool>(storage)->shared_from_this();
    // MemoryPoolFinalize drains the recorder (nvn_proc_table.cpp). Serialize against submissions
    // from other guest threads as well. Recorded uses keep their own Vulkan timeline references.
    std::lock_guard submit(nvn_submit_lock());
    const u32 invalidated = vk_unbind_pool(*pool);
    {
        std::lock_guard lock(g_space.lock);
        g_space.pools.erase(pool->gpu_base);
        g_pool_generation.fetch_add(1, std::memory_order_release);  // every thread's cache of live pools is stale from here (nvn_pool_at_gpu)
        g_space.finalized.push_back({pool->id, pool->gpu_base, pool->size, pool->flags, pool->memory, pool->created_present, vk_diag_present_now(), c.x[30]});
        if (g_space.finalized.size() > 4096) g_space.finalized.erase(g_space.finalized.begin(), g_space.finalized.begin() + 1024);
        pool->finalized_by = c.x[30];
        g_space.invalidated_bindings += invalidated;
    }
    nvn_unregister_object(*pool);
    vk_lifetime_pool_finalized(*pool, vk_diag_present_now(), c.x[30]);
    vk_pool_destroy(*pool);
    nvn_set_object<NvnPool>(storage, nullptr);
}

// void* nvnMemoryPoolMap(const NVNmemoryPool*): the pool's memory when the CPU may use it (sdk 0x456520), else null
NVN_FN(MemoryPoolMap) {
    const NvnPool* pool = nvn_object_at<NvnPool>(arg(c, 0));
    set_result(c, pool->cpu_visible && !pool->virtual_pool ? pool->memory : 0);
}

// NVNmemoryPoolFlags nvnMemoryPoolGetFlags(const NVNmemoryPool*): the builder's flags (the low 25 bits, sdk 0x4565e0)
NVN_FN(MemoryPoolGetFlags) { set_result(c, nvn_object_at<NvnPool>(arg(c, 0))->flags & 0x1ffffff); }

// size_t nvnMemoryPoolGetSize(const NVNmemoryPool*)
NVN_FN(MemoryPoolGetSize) { set_result(c, nvn_object_at<NvnPool>(arg(c, 0))->size); }

// NVNbufferAddress nvnMemoryPoolGetBufferAddress(const NVNmemoryPool*): the pool's GPU address
NVN_FN(MemoryPoolGetBufferAddress) { set_result(c, nvn_object_at<NvnPool>(arg(c, 0))->gpu_base); }

// void nvnMemoryPoolFlushMappedRange(const NVNmemoryPool*, ptrdiff_t offset, size_t size) and InvalidateMappedRange: the driver cleans or
// invalidates the CPU cache over the range so the GPU and the CPU see the same bytes. The CPU and the capture back end share the
// guest's memory directly, so there is nothing to clean; step 4's zero-copy memory is host-coherent (or flushed there). The four entries
// (these two and the buffer forms) have rows in knowledge/platform-bindings.tsv.
NVN_FN(MemoryPoolFlushMappedRange) { (void)c; }
NVN_FN(MemoryPoolInvalidateMappedRange) { (void)c; }

// bool nvnMemoryPoolMapVirtual(NVNmemoryPool* virtualPool, int numRequests, const NVNmappingRequest* requests)
NVN_FN(MemoryPoolMapVirtual) { nvn_unsupported(c, __func__, "virtual memory pools (sparse mappings) are not implemented: the game never created one before this call"); }

// bool nvnBufferInitialize(NVNbuffer* buffer, const NVNbufferBuilder* builder)
NVN_FN(BufferInitialize) {
    const u64 storage = arg(c, 0), builder = arg(c, 1);
    const u64 pool_storage = nvn_driver_value(c, "BufferBuilderGetMemoryPool", {builder});
    const u64 offset = nvn_driver_value(c, "BufferBuilderGetMemoryOffset", {builder});
    const u64 size = nvn_driver_value(c, "BufferBuilderGetSize", {builder});
    NvnPool* pool = pool_storage ? nvn_object_at<NvnPool>(pool_storage) : nullptr;
    if (!pool || (pool->flags & kPoolPhysical)) return set_result(c, 0);  // the driver's check (sdk 0x443f50: flag 0x100 of the pool)
    auto* buffer = new NvnBuffer();
    buffer->pool = pool->shared_from_this();
    buffer->offset = offset;
    buffer->size = size;
    nvn_register_object(*buffer, storage);
    std::memset(reinterpret_cast<void*>(storage), 0, 16);
    nvn_set_object(storage, buffer);
    set_result(c, 1);
}

NVN_FN(BufferFinalize) {
    const u64 storage = arg(c, 0);
    NvnBuffer* buffer = nvn_object_at<NvnBuffer>(storage);
    if (buffer->palette_owner || buffer->shape_uniform) {
        const std::lock_guard lock(buffer->pool->pose_lock);
        auto& poses = buffer->pool->pose_buffers;
        const auto it = poses.find(buffer->offset);
        if (it != poses.end() && it->second == buffer) poses.erase(it);
    }
    nvn_unregister_object(*buffer);
    nvn_set_object<NvnBuffer>(storage, nullptr);
    delete buffer;
}

// NVNbufferAddress nvnBufferGetAddress(const NVNbuffer*)
NVN_BITS(BufferGetAddress) {
    const NvnBuffer* buffer = nvn_object_at<NvnBuffer>(arg(c, 0));
    set_result(c, buffer->pool->gpu_base + buffer->offset);
}

// void* nvnBufferMap(const NVNbuffer*): the CPU address of the buffer's first byte, null when the pool is not CPU-visible (sdk 0x443fa0)
NVN_FN(BufferMap) {
    NvnBuffer* buffer = nvn_object_at<NvnBuffer>(arg(c, 0));
    if (frame_rate_on()) {
        if (frame_rate_interpolating()) buffer->decal_owner.store(frame_rate_decal_upload_owner(c), std::memory_order_relaxed);
        frame_rate_buffer_upload(c, *buffer);
    }
    set_result(c, buffer->pool->cpu_visible && !buffer->pool->virtual_pool ? buffer->pool->memory + buffer->offset : 0);
}

NVN_FN(BufferGetSize) { set_result(c, nvn_object_at<NvnBuffer>(arg(c, 0))->size); }
NVN_FN(BufferGetMemoryOffset) { set_result(c, nvn_object_at<NvnBuffer>(arg(c, 0))->offset); }
NVN_FN(BufferGetMemoryPool) { set_result(c, nvn_object_at<NvnBuffer>(arg(c, 0))->pool->storage); }
// nvnBufferGetDebugID returns 0 in the driver (sdk 0x444030)
NVN_FN(BufferGetDebugID) { set_result(c, 0); }
// nvnBufferFlushMappedRange and InvalidateMappedRange: see MemoryPoolFlushMappedRange
NVN_FN(BufferFlushMappedRange) { (void)c; }
NVN_FN(BufferInvalidateMappedRange) { (void)c; }

namespace ttyd {
void nvn_link_memory() {}
}  // namespace ttyd
