// The guest address space and the memory supervisor calls (DESIGN.txt sections 2 and 3).
//
// Inside the arena (src/cpu/layout.h) the modules sit at the base, then the bindings range. The kernel layer's own
// regions follow at fixed offsets from the arena base (A = layout::kArenaBase):
//
//   A + 0x00'0000'0000   modules (main, sdk) and the bindings range, as the linker placed them
//   A + 0x00'4000'0000   thread-local storage: one page for the user exception context, then 0x200-byte TLS blocks (16 MiB)
//   A + 0x01'0000'0000   stack region, 2 GiB: the main thread's stack at its end; svcMapMemory targets go here
//   A + 0x10'0000'0000   alias region, 64 GiB: svcMapPhysicalMemory (the SDK's address-space manager carves its regions from it)
//   A + 0x08'0000'0000   heap region, 6 GiB: svcSetHeapSize grows it from its start; committed 64 KiB at a time on first touch
//   A .. A + 256 GiB     the ASLR region svcGetInfo reports (everything the guest may map)
//
// The values svcGetInfo reports for these regions are exactly these (address space type 3 is the 39-bit space; the arena
// is the part of it this process uses). Memory the guest maps with svcMapMemory is a copy: Horizon makes the source
// inaccessible while the alias exists, so moving the bytes and protecting the source is indistinguishable.

#include <algorithm>
#include <map>

#include "cpu/arena.h"
#include "cpu/dispatch.h"
#include "cpu/layout.h"
#include "cpu/stop.h"
#include "system/kernel.h"

namespace ttyd {

namespace {

// Horizon's MemoryState values for the states this layer produces.
enum MemoryState : u32 { kFree = 0, kCodeStatic = 3, kCodeMutable = 4, kNormal = 5, kAlias = 8, kStack = 11, kThreadLocal = 12, kTransfer = 13, kSharedTransfer = 14, kInaccessible = 16 };
enum MemoryPermission : u32 { kPermNone = 0, kPermRead = 1, kPermReadWrite = 3, kPermReadExecute = 5 };
constexpr u32 kAttrUncached = 8, kAttrLocked = 1;

struct Block {
    u64 size = 0;
    u32 state = kFree, perm = kPermNone, attr = 0;
};

constexpr u64 kKiB4 = 0x1000;
constexpr u64 kMiB2 = 0x20'0000;

AddressSpace g_space;
std::map<u64, Block> g_blocks;  // begin -> block; gaps are Free. Guarded by the kernel lock.
u64 g_heap_size = 0;
std::mutex g_free_tls_lock;
std::vector<u64> g_free_tls;
u64 g_tls_next = 0, g_tls_end = 0;
u64 g_module_bytes = 0, g_stack_bytes = 0, g_physical_bytes = 0;
struct AliasMapping {
    u64 dst, src, size;
    u32 src_state;  // what the source was (heap or module data) and gets back
};
std::vector<AliasMapping> g_aliases;

// The block containing `address`, or end().
std::map<u64, Block>::iterator block_at(u64 address) {
    auto it = g_blocks.upper_bound(address);
    if (it == g_blocks.begin()) return g_blocks.end();
    --it;
    return address < it->first + it->second.size ? it : g_blocks.end();
}

// Makes [begin, begin + size) one block with `value`, splitting the blocks it overlaps. A Free value erases.
void assign(u64 begin, u64 size, const Block& value) {
    const u64 end = begin + size;
    auto it = g_blocks.lower_bound(begin);
    if (it != g_blocks.begin()) {
        auto prev = std::prev(it);
        if (prev->first + prev->second.size > begin) {  // overlaps from the left: keep the left part (and the right part if it spans)
            Block right = prev->second;
            const u64 prev_end = prev->first + prev->second.size;
            prev->second.size = begin - prev->first;
            if (prev_end > end) {
                right.size = prev_end - end;
                g_blocks[end] = right;
            }
        }
    }
    it = g_blocks.lower_bound(begin);
    while (it != g_blocks.end() && it->first < end) {
        const u64 block_end = it->first + it->second.size;
        if (block_end > end) {  // overlaps from the right: keep the right part
            Block right = it->second;
            right.size = block_end - end;
            it = g_blocks.erase(it);
            g_blocks[end] = right;
            break;
        }
        it = g_blocks.erase(it);
    }
    if (value.state != kFree) {
        Block b = value;
        b.size = size;
        g_blocks[begin] = b;
    }
}

bool aligned4k(u64 v) { return (v & (kKiB4 - 1)) == 0; }
bool inside(u64 begin, u64 size, u64 region_begin, u64 region_size) { return begin >= region_begin && begin + size <= region_begin + region_size && begin + size >= begin; }

// True when every page of the range is covered by blocks that satisfy `ok`.
template <class Pred>
bool range_all(u64 begin, u64 size, Pred ok) {
    for (u64 at = begin; at < begin + size;) {
        const auto it = block_at(at);
        if (it == g_blocks.end() || !ok(it->second)) return false;
        at = it->first + it->second.size;
    }
    return true;
}

}  // namespace

const AddressSpace& address_space() { return g_space; }

void memory_init(const GuestTables& tables) {
    const u64 a = layout::kArenaBase;
    g_space.aslr_base = a;
    g_space.aslr_size = layout::kArenaSize;
    g_space.tls_base = a + 0x00'4000'0000ull;
    g_space.tls_size = 0x100'0000;
    g_space.stack_base = a + 0x01'0000'0000ull;
    g_space.stack_size = 0x8000'0000ull;  // 2 GiB, the 39-bit space's stack region
    g_space.alias_base = a + 0x10'0000'0000ull;
    g_space.alias_size = 0x10'0000'0000ull;  // 64 GiB, the 39-bit space's alias region (the SDK carves its address regions from it)
    g_space.heap_base = a + 0x08'0000'0000ull;
    g_space.heap_size_max = 0x1'8000'0000ull;  // 6 GiB, the 39-bit space's heap region
    // What a retail application's memory pool allows: the SDK sizes its heap from this figure.
    g_space.total_memory = 0xCD50'0000ull;

    {
        std::lock_guard lock(kernel_lock());
        g_blocks.clear();
        for (size_t i = 0; i < tables.module_count; ++i) {
            const GuestModuleInfo& m = tables.modules[i];
            assign(m.base, m.text_size, {0, kCodeStatic, kPermReadExecute, 0});
            assign(m.base + m.rodata_offset, layout::align_up(m.rodata_size, kKiB4), {0, kCodeStatic, kPermRead, 0});
            const u64 data_end = layout::align_up(m.data_offset + m.data_size + m.bss_size, kKiB4);
            assign(m.base + m.data_offset, data_end - m.data_offset, {0, kCodeMutable, kPermReadWrite, 0});
            g_module_bytes += data_end;
        }
        g_tls_next = g_space.tls_base + kKiB4;
        g_tls_end = g_space.tls_base + g_space.tls_size;
    }
    // The page behind svcGetInfo(UserExceptionContextAddress), and the TLS blocks' pages.
    arena_commit(g_space.tls_base, kKiB4);
    g_space.exception_context = g_space.tls_base;
    assign(g_space.tls_base, kKiB4, {0, kThreadLocal, kPermReadWrite, 0});
    arena_demand_create(g_space.heap_base, g_space.heap_size_max);
    arena_demand_create(g_space.alias_base, g_space.alias_size);
}

u64 memory_alloc_tls() {
    std::lock_guard lock(kernel_lock());
    {
        std::lock_guard free_lock(g_free_tls_lock);
        if (!g_free_tls.empty()) {
            const u64 block = g_free_tls.back();
            g_free_tls.pop_back();
            std::memset(reinterpret_cast<void*>(block), 0, 0x200);
            return block;
        }
    }
    if (g_tls_next % kKiB4 == 0 && (g_tls_next >= g_tls_end || block_at(g_tls_next) != g_blocks.end())) {
        // A transfer mapping may occupy an otherwise unused TLS page. Pick a free page without disturbing it.
        g_tls_next = g_space.tls_base + kKiB4;
        while (g_tls_next < g_tls_end) {
            const auto it = block_at(g_tls_next);
            if (it == g_blocks.end()) break;
            g_tls_next = it->first + it->second.size;
        }
    }
    if (g_tls_next >= g_tls_end) return 0;
    const u64 block = g_tls_next;
    g_tls_next += 0x200;
    if (block % kKiB4 == 0) {
        arena_commit(block, kKiB4);
        assign(block, kKiB4, {0, kThreadLocal, kPermReadWrite, 0});
    }
    return block;
}

void memory_free_tls(u64 block) {
    std::lock_guard lock(g_free_tls_lock);
    g_free_tls.push_back(block);
}

u64 memory_alloc_main_stack(u64 size) {
    // The stack sits at the end of the stack region; the reserved, never committed space below it is its guard.
    const u64 base = g_space.stack_base + g_space.stack_size - size;
    arena_commit(base, size);
    std::lock_guard lock(kernel_lock());
    assign(base, size, {0, kStack, kPermReadWrite, 0});
    g_stack_bytes += size;
    return base;
}

u64 memory_used_bytes() {
    std::lock_guard lock(kernel_lock());
    return g_module_bytes + g_heap_size + g_stack_bytes + g_physical_bytes;
}

bool memory_get_info(u64 type, u64 /*subtype*/, u64& out) {
    switch (type) {
        case 2: out = g_space.alias_base; return true;       // AliasRegionAddress
        case 3: out = g_space.alias_size; return true;       // AliasRegionSize
        case 4: out = g_space.heap_base; return true;        // HeapRegionAddress
        case 5: out = g_space.heap_size_max; return true;    // HeapRegionSize
        case 6: out = g_space.total_memory; return true;     // TotalMemorySize
        case 7: out = memory_used_bytes(); return true;      // UsedMemorySize
        case 12: out = g_space.aslr_base; return true;       // AslrRegionAddress
        case 13: out = g_space.aslr_size; return true;       // AslrRegionSize
        case 14: out = g_space.stack_base; return true;      // StackRegionAddress
        case 15: out = g_space.stack_size; return true;      // StackRegionSize
        case 20: out = g_space.exception_context; return true;  // UserExceptionContextAddress
        case 21: out = g_space.total_memory; return true;    // TotalNonSystemMemorySize
        case 22: out = memory_used_bytes(); return true;     // UsedNonSystemMemorySize
        default: return false;
    }
}

namespace {

// MemoryInfo as svcQueryMemory writes it (0x28 bytes), PageInfo into w1.
struct MemoryInfo {
    u64 base, size;
    u32 type, attr, perm, ipc_count, device_count, padding;
};

u32 set_heap_size(u64 size, u64& out_address) {
    if (size % kMiB2 != 0) return result::kInvalidSize;
    if (size > g_space.heap_size_max || size > g_space.total_memory) return result::kOutOfMemory;
    std::lock_guard lock(kernel_lock());
    // Total memory bounds code, stacks and heap together, as on the console.
    if (g_module_bytes + g_stack_bytes + g_physical_bytes + size > g_space.total_memory) return result::kOutOfMemory;
    const u64 at = g_space.heap_base + std::min(size, g_heap_size);
    if (size < g_heap_size) {
        const u64 removed = g_heap_size - size;
        if (!range_all(at, removed, [](const Block& b) { return b.state == kNormal && !b.attr && b.perm == kPermReadWrite; }))
            return result::kInvalidCurrentMemory;
        arena_demand_set_valid(at, removed, false);
        assign(at, removed, {0, kFree, kPermNone, 0});
    } else if (size > g_heap_size) {
        arena_demand_set_valid(at, size - g_heap_size, true);
        assign(at, size - g_heap_size, {0, kNormal, kPermReadWrite, 0});
    }
    g_heap_size = size;
    out_address = g_space.heap_base;
    return result::kSuccess;
}

u32 query_memory(u64 info_address, u64 address, u32& page_info) {
    page_info = 0;
    std::lock_guard lock(kernel_lock());
    MemoryInfo info{};
    const auto it = block_at(address);
    if (address >= layout::kAddressSpaceEnd) {
        info = {layout::kAddressSpaceEnd, 0 - layout::kAddressSpaceEnd, kInaccessible, 0, kPermNone, 0, 0, 0};
    } else if (it != g_blocks.end()) {
        info = {it->first, it->second.size, it->second.state, it->second.attr, it->second.perm, 0, 0, 0};
    } else {
        // A free span: from the end of the block before to the start of the block after (to the end of the address space).
        const auto next = g_blocks.upper_bound(address);
        u64 begin = 0;
        if (next != g_blocks.begin()) {
            const auto prev = std::prev(next);
            begin = prev->first + prev->second.size;
        }
        const u64 end = next == g_blocks.end() ? layout::kAddressSpaceEnd : next->first;
        info = {begin, end - begin, kFree, 0, kPermNone, 0, 0, 0};
    }
    std::memcpy(reinterpret_cast<void*>(info_address), &info, sizeof info);
    return result::kSuccess;
}

u32 set_memory_permission(u64 address, u64 size, u32 perm) {
    if (!aligned4k(address) || !aligned4k(size) || size == 0) return result::kInvalidAddress;
    if (perm != kPermNone && perm != kPermRead && perm != kPermReadWrite) return result::kInvalidNewMemoryPermission;
    std::lock_guard lock(kernel_lock());
    // Only plain heap memory changes permission (the console allows no other state to).
    if (!range_all(address, size, [](const Block& b) { return b.state == kNormal && !(b.attr & kAttrLocked); })) return result::kInvalidCurrentMemory;
    const auto host = perm == kPermNone ? ArenaAccess::None : perm == kPermRead ? ArenaAccess::ReadOnly : ArenaAccess::ReadWrite;
    arena_demand_touch(address, size);  // commits what the range covers, so the protection can apply to it
    arena_protect(address, size, host);
    for (u64 at = address; at < address + size;) {
        const auto it = block_at(at);
        const u64 stop = std::min(address + size, it->first + it->second.size);
        Block b = it->second;
        b.perm = perm;
        assign(at, stop - at, b);
        at = stop;
    }
    return result::kSuccess;
}

u32 set_memory_attribute(u64 address, u64 size, u32 mask, u32 value) {
    if (!aligned4k(address) || !aligned4k(size) || size == 0) return result::kInvalidAddress;
    if ((mask | value) & ~kAttrUncached) return result::kInvalidCombination;  // only the uncached bit is the guest's to change
    std::lock_guard lock(kernel_lock());
    if (!range_all(address, size, [](const Block& b) { return (b.state == kNormal || b.state == kAlias) && !(b.attr & kAttrLocked); })) return result::kInvalidCurrentMemory;
    for (u64 at = address; at < address + size;) {
        const auto it = block_at(at);
        const u64 stop = std::min(address + size, it->first + it->second.size);
        Block b = it->second;
        b.attr = (b.attr & ~mask) | (value & mask);
        assign(at, stop - at, b);
        at = stop;
    }
    return result::kSuccess;  // the host's own caching is not the guest's to see: nothing else to change
}

u32 map_memory(u64 dst, u64 src, u64 size) {
    if (!aligned4k(dst) || !aligned4k(src)) return result::kInvalidAddress;
    if (size == 0 || !aligned4k(size)) return result::kInvalidSize;
    if (!inside(dst, size, g_space.stack_base, g_space.stack_size)) return result::kInvalidMemoryRegion;
    std::lock_guard lock(kernel_lock());
    // The source is heap or module data (a thread stack in .bss is common), readable and writable, and one kind throughout.
    const auto first = block_at(src);
    if (first == g_blocks.end()) return result::kInvalidCurrentMemory;
    const u32 src_state = first->second.state;
    if ((src_state != kNormal && src_state != kCodeMutable) || !range_all(src, size, [&](const Block& b) { return b.state == src_state && b.perm == kPermReadWrite && b.attr == 0; })) return result::kInvalidCurrentMemory;
    // The destination must be free.
    for (u64 at = dst; at < dst + size;) {
        const auto it = block_at(at);
        if (it != g_blocks.end()) return result::kInvalidCurrentMemory;
        const auto next = g_blocks.upper_bound(at);
        at = next == g_blocks.end() ? dst + size : next->first;
    }
    arena_commit(dst, size);
    std::memcpy(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src), size);  // first touch of src commits it (zero)
    arena_protect(src, size, ArenaAccess::None);
    assign(dst, size, {0, kStack, kPermReadWrite, 0});
    assign(src, size, {0, src_state, kPermNone, kAttrLocked});
    g_aliases.push_back({dst, src, size, src_state});
    return result::kSuccess;
}

u32 unmap_memory(u64 dst, u64 src, u64 size) {
    if (!aligned4k(dst) || !aligned4k(src)) return result::kInvalidAddress;
    if (size == 0 || !aligned4k(size)) return result::kInvalidSize;
    std::lock_guard lock(kernel_lock());
    const auto it = std::find_if(g_aliases.begin(), g_aliases.end(), [&](const AliasMapping& m) { return m.dst == dst && m.src == src && m.size == size; });
    if (it == g_aliases.end()) return result::kInvalidCurrentMemory;
    arena_protect(src, size, ArenaAccess::ReadWrite);
    std::memcpy(reinterpret_cast<void*>(src), reinterpret_cast<const void*>(dst), size);
    arena_decommit(dst, size);
    assign(dst, size, {0, kFree, kPermNone, 0});
    assign(src, size, {0, it->src_state, kPermReadWrite, 0});
    g_aliases.erase(it);
    return result::kSuccess;
}


// MapPhysicalMemory: zeroed memory of the process's own, mapped anywhere in the alias region (the SDK's address-space manager
// uses it for its bookkeeping pages). Pages already mapped stay as they are. Committed at once: the callers ask for small ranges.
u32 map_physical_memory(u64 address, u64 size) {
    if (!aligned4k(address)) return result::kInvalidAddress;
    if (size == 0 || !aligned4k(size)) return result::kInvalidSize;
    if (!inside(address, size, g_space.alias_base, g_space.alias_size)) return result::kInvalidMemoryRegion;
    std::lock_guard lock(kernel_lock());
    u64 needed = size;
    for (u64 at = address; at < address + size;) {  // only free space or earlier physical mappings may be in the way
        const auto it = block_at(at);
        if (it != g_blocks.end()) {
            if (it->second.state != kNormal) return result::kInvalidCurrentMemory;
            needed -= std::min(address + size, it->first + it->second.size) - at;
            at = it->first + it->second.size;
            continue;
        }
        const auto next = g_blocks.upper_bound(at);
        at = next == g_blocks.end() ? address + size : next->first;
    }
    if (g_module_bytes + g_stack_bytes + g_heap_size + g_physical_bytes + needed > g_space.total_memory) return result::kOutOfMemory;
    for (u64 at = address; at < address + size;) {
        const auto it = block_at(at);
        if (it != g_blocks.end()) {
            at = it->first + it->second.size;
            continue;
        }
        const auto next = g_blocks.upper_bound(at);
        const u64 stop = std::min(address + size, next == g_blocks.end() ? address + size : next->first);
        arena_demand_set_valid(at, stop - at, true);  // committed as it is touched
        assign(at, stop - at, {0, kNormal, kPermReadWrite, 0});
        g_physical_bytes += stop - at;
        at = stop;
    }
    return result::kSuccess;
}

// Transfer memory keeps its owner's requested access and locks the source pages until the object is released.
u32 create_transfer_memory(u64 address, u64 size, u32 perm, u32& handle_out) {
    if (!aligned4k(address)) return result::kInvalidAddress;
    if (size == 0 || !aligned4k(size)) return result::kInvalidSize;
    if (address + size < address) return result::kInvalidCurrentMemory;
    if (perm != kPermNone && perm != kPermRead && perm != kPermReadWrite) return result::kInvalidNewMemoryPermission;
    std::lock_guard lock(kernel_lock());
    if (!range_all(address, size, [](const Block& b) { return b.state == kNormal && b.perm == kPermReadWrite && b.attr == 0; })) return result::kInvalidCurrentMemory;
    const auto object = std::make_shared<KTransferMemory>(address, size, perm);
    handle_out = handle_create(object);
    if (handle_out == 0) return result::kOutOfHandles;
    object->locked = true;
    arena_demand_touch(address, size);
    arena_protect(address, size, perm == kPermNone ? ArenaAccess::None : perm == kPermRead ? ArenaAccess::ReadOnly : ArenaAccess::ReadWrite);
    for (u64 at = address; at < address + size;) {
        const auto it = block_at(at);
        const u64 stop = std::min(address + size, it->first + it->second.size);
        Block b = it->second;
        b.perm = perm;
        b.attr |= kAttrLocked;
        assign(at, stop - at, b);
        at = stop;
    }
    return result::kSuccess;
}

u32 unmap_physical_memory(u64 address, u64 size) {
    if (!aligned4k(address)) return result::kInvalidAddress;
    if (size == 0 || !aligned4k(size)) return result::kInvalidSize;
    if (!inside(address, size, g_space.alias_base, g_space.alias_size)) return result::kInvalidMemoryRegion;
    std::lock_guard lock(kernel_lock());
    std::vector<std::pair<u64,u64>> mapped;
    for (u64 at = address; at < address + size;) {
        const auto it = block_at(at);
        if (it == g_blocks.end()) {
            const auto next = g_blocks.upper_bound(at);
            at = next == g_blocks.end() ? address + size : next->first;
        } else {
            if (it->second.state != kNormal || it->second.attr) return result::kInvalidCurrentMemory;
            const u64 stop = std::min(address + size, it->first + it->second.size);
            mapped.emplace_back(at, stop - at);
            at = stop;
        }
    }
    for (const auto& [at, bytes] : mapped) {
        arena_demand_set_valid(at, bytes, false);
        assign(at, bytes, {0, kFree, kPermNone, 0});
        g_physical_bytes -= bytes;
    }
    return result::kSuccess;
}

// The audio server maps the same backing read/write. The original mapping retains the owner's permission.
std::map<u64, std::shared_ptr<KTransferMemory>> g_mapped_transfers;  // address -> the memory (alive while mapped, even if its handle closes)

u32 map_transfer_memory(u32 handle, u64 address, u64 size, u32 perm) {
    if (!aligned4k(address)) return result::kInvalidAddress;
    if (size == 0 || !aligned4k(size)) return result::kInvalidSize;
    if (address + size < address) return result::kInvalidCurrentMemory;
    if (perm != kPermNone && perm != kPermRead && perm != kPermReadWrite) return result::kInvalidNewMemoryPermission;
    const auto object = handle_get(handle);
    if (!object || object->type != KObject::Type::TransferMemory) return result::kInvalidHandle;
    const auto memory = std::static_pointer_cast<KTransferMemory>(object);
    auto overlaps = [&](u64 region_begin, u64 region_size) { return address < region_begin + region_size && region_begin < address + size; };
    if (!inside(address, size, g_space.aslr_base, g_space.aslr_size) || overlaps(g_space.heap_base, g_space.heap_size_max) || overlaps(g_space.alias_base, g_space.alias_size))
        return result::kInvalidCurrentMemory;
    std::lock_guard lock(kernel_lock());
    if (size != memory->size) return result::kInvalidSize;
    if (perm != memory->permission || memory->mapped_at != 0) return result::kInvalidState;
    for (u64 at = address; at < address + size;) {  // the destination must be free
        if (block_at(at) != g_blocks.end()) return result::kInvalidCurrentMemory;
        const auto next = g_blocks.upper_bound(at);
        at = next == g_blocks.end() ? address + size : next->first;
    }
    if (!arena_map_shared(memory->address, address, size)) return result::kInvalidCurrentMemory;
    assign(address, size, {0, perm == kPermNone ? kTransfer : kSharedTransfer, kPermReadWrite, 0});
    memory->mapped_at = address;
    g_mapped_transfers[address] = memory;
    return result::kSuccess;
}

u32 unmap_transfer_memory(u32 handle, u64 address, u64 size) {
    if (!aligned4k(address)) return result::kInvalidAddress;
    if (size == 0 || !aligned4k(size)) return result::kInvalidSize;
    if (address + size < address) return result::kInvalidCurrentMemory;
    const auto object = handle_get(handle);
    if (!object || object->type != KObject::Type::TransferMemory) return result::kInvalidHandle;
    const auto memory = std::static_pointer_cast<KTransferMemory>(object);
    std::lock_guard lock(kernel_lock());
    if (size != memory->size) return result::kInvalidSize;
    if (memory->mapped_at == 0) return result::kInvalidState;
    if (memory->mapped_at != address) return result::kInvalidCurrentMemory;
    arena_unmap_shared(address, size);
    assign(address, size, {0, kFree, kPermNone, 0});
    memory->mapped_at = 0;
    g_mapped_transfers.erase(address);
    return result::kSuccess;
}
}  // namespace

void memory_unlock_transfer(u64 address, u64 size) {
    std::lock_guard lock(kernel_lock());
    arena_protect(address, size, ArenaAccess::ReadWrite);
    for (u64 at = address; at < address + size;) {
        const auto it = block_at(at);
        if (it == g_blocks.end()) break;
        const u64 stop = std::min(address + size, it->first + it->second.size);
        Block b = it->second;
        b.perm = kPermReadWrite;
        b.attr &= ~kAttrLocked;
        assign(at, stop - at, b);
        at = stop;
    }
}

KTransferMemory::~KTransferMemory() {
    if (locked) memory_unlock_transfer(address, size);
}

// Horizon ABI: x0..x7 in, result in w0, outputs in x1.. . (The svc numbers are those of the NPDM's allowed list.)
void memory_svc(Context& c, u32 number, u64 site) {
    switch (number) {
        case 0x01: {  // SetHeapSize(size) -> result, address
            u64 address = 0;
            c.x[0] = set_heap_size(c.x[1], address);
            c.x[1] = c.x[0] == 0 ? address : 0;
            break;
        }
        case 0x02: c.x[0] = set_memory_permission(c.x[0], c.x[1], static_cast<u32>(c.x[2])); break;
        case 0x03: c.x[0] = set_memory_attribute(c.x[0], c.x[1], static_cast<u32>(c.x[2]), static_cast<u32>(c.x[3])); break;
        case 0x04: c.x[0] = map_memory(c.x[0], c.x[1], c.x[2]); break;
        case 0x05: c.x[0] = unmap_memory(c.x[0], c.x[1], c.x[2]); break;
        case 0x15: {  // CreateTransferMemory(_, address, size, permission) -> result, handle
            u32 handle = 0;
            c.x[0] = create_transfer_memory(c.x[1], c.x[2], static_cast<u32>(c.x[3]), handle);
            c.x[1] = c.x[0] == 0 ? handle : 0;
            break;
        }
        case 0x51: c.x[0] = map_transfer_memory(static_cast<u32>(c.x[0]), c.x[1], c.x[2], static_cast<u32>(c.x[3])); break;   // (handle, address, size, permission)
        case 0x52: c.x[0] = unmap_transfer_memory(static_cast<u32>(c.x[0]), c.x[1], c.x[2]); break;                          // (handle, address, size)
        case 0x2C: c.x[0] = map_physical_memory(c.x[0], c.x[1]); break;
        case 0x2D: c.x[0] = unmap_physical_memory(c.x[0], c.x[1]); break;
        case 0x06: {  // QueryMemory(MemoryInfo*, _, address) -> result, page info
            u32 page = 0;
            c.x[0] = query_memory(c.x[0], c.x[2], page);
            c.x[1] = page;
            break;
        }
        default: guest_stop(c, StopReason::Svc, site, number, "memory supervisor call not implemented");
    }
}

}  // namespace ttyd
