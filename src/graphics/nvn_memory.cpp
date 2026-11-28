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

#include "graphics/nvn_internal.h"
#include "graphics/nvn_objects.h"
#include "graphics/vk_resources.h"

namespace ttyd {

namespace {

constexpr u32 kPoolCpuNoAccess = 0x1, kPoolPhysical = 0x100, kPoolVirtual = 0x200;
constexpr u64 kPage = 0x1000;

// GPU address -> pool. Pools come and go at load time and are looked up when a queue submits or a report is written, so one lock does.
struct GpuSpace {
    std::mutex lock;
    std::map<u64, NvnPool*> pools;  // by gpu_base
    u64 lowest = ~u64{0}, highest = 0, min_alignment = ~u64{0};  // for the report: the span of the pools' device addresses and the smallest alignment any pool's address has
    struct Gone {
        u32 id;
        u64 base, size;
        u32 flags;
    };
    std::vector<Gone> finalized;  // the last pools that were finalized (for the message of a stop on an address nothing holds)
} g_space;

}  // namespace

NvnPool* nvn_pool_at_gpu(u64 gpu_address) {
    std::lock_guard lock(g_space.lock);
    auto it = g_space.pools.upper_bound(gpu_address);
    if (it == g_space.pools.begin()) return nullptr;
    --it;
    return gpu_address < it->first + it->second->size ? it->second : nullptr;
}

std::string nvn_describe_address(u64 gpu_address) {
    std::lock_guard lock(g_space.lock);
    auto it = g_space.pools.upper_bound(gpu_address);
    std::string text = std::format("{} pools alive", g_space.pools.size());
    if (it != g_space.pools.begin()) {
        const NvnPool* below = std::prev(it)->second;
        text += std::format("; the pool below: id {} at 0x{:x} size 0x{:x} flags 0x{:x}", below->id, below->gpu_base, below->size, below->flags);
    }
    if (it != g_space.pools.end()) text += std::format("; the pool above: id {} at 0x{:x} size 0x{:x} flags 0x{:x}", it->second->id, it->second->gpu_base, it->second->size, it->second->flags);
    for (const auto& gone : g_space.finalized)
        if (gpu_address >= gone.base && gpu_address < gone.base + gone.size) text += std::format("; a finalized pool held it: id {} at 0x{:x} size 0x{:x} flags 0x{:x}", gone.id, gone.base, gone.size, gone.flags);
    return text;
}

void* nvn_gpu_to_host(u64 gpu_address, u64 size) {
    const NvnPool* pool = nvn_pool_at_gpu(gpu_address);
    if (!pool || !pool->cpu_visible || pool->virtual_pool) return nullptr;
    const u64 offset = gpu_address - pool->gpu_base;
    return offset + size <= pool->size ? reinterpret_cast<void*>(pool->memory + offset) : nullptr;
}

void* nvn_gpu_memory(u64 gpu_address, u64 size) {
    const NvnPool* pool = nvn_pool_at_gpu(gpu_address);
    if (!pool || pool->virtual_pool) return nullptr;
    const u64 offset = gpu_address - pool->gpu_base;
    return offset + size <= pool->size ? reinterpret_cast<void*>(pool->memory + offset) : nullptr;
}

void nvn_address_space_report(JsonWriter& json) {
    std::lock_guard lock(g_space.lock);
    json.key("gpu_address_space").begin_object().field("pools", g_space.pools.size());
    if (!g_space.pools.empty())
        json.field("lowest_address", std::format("0x{:x}", g_space.lowest)).field("highest_address", std::format("0x{:x}", g_space.highest)).field("smallest_alignment_of_a_pool_address", g_space.min_alignment);
    json.field("note", "a pool's GPU address is the device address of the buffer that holds it").end_object();
}

void nvn_pools_for_each(const std::function<void(const NvnPool&)>& visit) {
    std::lock_guard lock(g_space.lock);
    for (const auto& [base, pool] : g_space.pools) visit(*pool);
}

}  // namespace ttyd

using namespace ttyd;

// bool nvnMemoryPoolInitialize(NVNmemoryPool* pool, const NVNmemoryPoolBuilder* builder)
NVN_FN(MemoryPoolInitialize) {
    const u64 storage = arg(c, 0), builder = arg(c, 1);
    const u64 device = nvn_driver_value(c, "MemoryPoolBuilderGetDevice", {builder});
    const u32 flags = static_cast<u32>(nvn_driver_value(c, "MemoryPoolBuilderGetFlags", {builder}));
    const u64 memory = nvn_driver_value(c, "MemoryPoolBuilderGetMemory", {builder});
    const u64 size = nvn_driver_value(c, "MemoryPoolBuilderGetSize", {builder});
    const bool is_virtual = (flags & kPoolVirtual) != 0;
    // The driver maps the memory into the GPU service, which needs whole pages; a virtual pool has no storage of its own.
    if (size == 0 || (size & (kPage - 1)) != 0 || (!is_virtual && (memory == 0 || (memory & (kPage - 1)) != 0))) return set_result(c, 0);
    auto* pool = new NvnPool();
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
    {
        std::lock_guard lock(g_space.lock);
        const auto after = g_space.pools.lower_bound(pool->gpu_base);
        const bool overlaps = (after != g_space.pools.end() && after->first < pool->gpu_base + size) || (after != g_space.pools.begin() && std::prev(after)->first + std::prev(after)->second->size > pool->gpu_base);
        if (overlaps) nvn_unsupported(c, __func__, "a memory pool whose Vulkan device address range overlaps another pool's");
        g_space.pools[pool->gpu_base] = pool;
        g_space.lowest = std::min(g_space.lowest, pool->gpu_base);
        g_space.highest = std::max(g_space.highest, pool->gpu_base + size);
        g_space.min_alignment = std::min<u64>(g_space.min_alignment, pool->gpu_base & -pool->gpu_base);
    }
    std::memset(reinterpret_cast<void*>(storage), 0, 16);
    nvn_set_object(storage, pool);
    set_result(c, 1);
}

// void nvnMemoryPoolFinalize(NVNmemoryPool*)
NVN_FN(MemoryPoolFinalize) {
    const u64 storage = arg(c, 0);
    NvnPool* pool = nvn_object_at<NvnPool>(storage);
    {
        std::lock_guard lock(g_space.lock);
        g_space.pools.erase(pool->gpu_base);
        g_space.finalized.push_back({pool->id, pool->gpu_base, pool->size, pool->flags});
        if (g_space.finalized.size() > 4096) g_space.finalized.erase(g_space.finalized.begin(), g_space.finalized.begin() + 1024);
    }
    vk_pool_destroy(*pool);  // when no queue uses it any more
    nvn_unregister_object(*pool);
    nvn_set_object<NvnPool>(storage, nullptr);
    delete pool;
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
    buffer->pool = pool;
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
    nvn_unregister_object(*buffer);
    nvn_set_object<NvnBuffer>(storage, nullptr);
    delete buffer;
}

// NVNbufferAddress nvnBufferGetAddress(const NVNbuffer*)
NVN_FN(BufferGetAddress) {
    const NvnBuffer* buffer = nvn_object_at<NvnBuffer>(arg(c, 0));
    set_result(c, buffer->pool->gpu_base + buffer->offset);
}

// void* nvnBufferMap(const NVNbuffer*): the CPU address of the buffer's first byte, null when the pool is not CPU-visible (sdk 0x443fa0)
NVN_FN(BufferMap) {
    const NvnBuffer* buffer = nvn_object_at<NvnBuffer>(arg(c, 0));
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
