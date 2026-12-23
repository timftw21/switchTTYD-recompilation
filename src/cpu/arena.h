#pragma once
// The guest arena (DESIGN.txt section 2): 256 GiB of address space at a fixed address, reserved once.
// Modules, stacks, heap, TLS and GPU memory pools are committed inside it on demand, so a guest pointer
// is the host pointer.
//
// Windows: VirtualAlloc(MEM_RESERVE) at the fixed address, then MEM_COMMIT of the ranges in use.
// POSIX: mmap(PROT_NONE, MAP_FIXED_NOREPLACE) and mprotect. Both fail with a clear message when the
// address range is already taken.

#include "common/file.h"
#include "cpu/dispatch.h"
#include "cpu/layout.h"

namespace ttyd {

enum class ArenaAccess { None, ReadOnly, ReadWrite };

// Reserves [kArenaBase, kArenaEnd). Fails (Failure) when the range cannot be reserved. Idempotent.
void arena_reserve();
bool arena_reserved();

// Like arena_reserve, but when the range is taken it starts the same command again and ends this process with the
// new one's exit code. The operating system randomizes where it puts a new process's stacks and heaps, and now and
// then one lands inside the arena's fixed range; a fresh process gets a fresh layout. Gives up (Failure) after 16 restarts.
void arena_reserve_or_restart();

// Commits a range as zeroed read/write memory. The range must lie inside the arena. Page granular: the
// range is widened to whole pages.
void arena_commit(u64 address, u64 size);
// Changes the access of committed pages (the range is widened to whole pages).
void arena_protect(u64 address, u64 size, ArenaAccess access);

// Commits every module of `tables` at its fixed address, copies its linked image from `image_dir`
// (after checking its size and SHA-256), leaves .bss zeroed and makes .text and .rodata read-only.
struct ModPackage;
void arena_map_images(const GuestTables& tables, const fs::path& image_dir, const ModPackage* mods = nullptr);

// A bump allocator over the arena after the bindings range, for stacks, TLS and test memory. Returns
// the committed, zeroed range's address.
u64 arena_carve(u64 size, u64 alignment = 0x1000);

// Turns host access violations into MemoryFault stops (see stop.h): those of this executable's code, and those of the C runtime's
// DLLs on a guest address. Uses the Context registered with stop_set_current_context on the faulting thread. A fault inside a demand range (below) commits mapped pages in the same 64 KiB granule
// and resumes if the access is permitted.
void arena_install_fault_handler();

// Demand-committed memory: the guest's heap and its physically mapped pages. The range stays reserved (no access, no private
// memory) until a thread first touches a page the guest has mapped, and then the fault handler commits the newly mapped pages
// in that granule as zeroed read/write memory, so the process's private memory is what the game uses and not what it asked for.
inline constexpr u64 kDemandGranule = 0x1'0000;
// A demand range of `capacity` bytes (a multiple of kDemandGranule; reserved and otherwise unused), with no page mapped yet.
void arena_demand_create(u64 address, u64 capacity);
// Maps or unmaps pages of a range (4 KiB aligned). Unmapping gives the memory back and clears it.
void arena_demand_set_valid(u64 address, u64 size, bool valid);
// Commits mapped pages in the affected granules now (for a permission change, which needs committed pages).
void arena_demand_touch(u64 address, u64 size);
u64 arena_demand_committed();  // bytes committed by faults and still committed
// Gives the memory of a range back to the reserved state (no access, zero on the next commit).
void arena_decommit(u64 address, u64 size);
bool arena_map_shared(u64 source, u64 destination, u64 size);
void arena_unmap_shared(u64 destination, u64 size);

inline constexpr u64 kPageSize = 0x1000;

}  // namespace ttyd
