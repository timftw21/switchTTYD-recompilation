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
void arena_map_images(const GuestTables& tables, const fs::path& image_dir);

// A bump allocator over the arena after the bindings range, for stacks, TLS and test memory. Returns
// the committed, zeroed range's address.
u64 arena_carve(u64 size, u64 alignment = 0x1000);

// Turns host access violations into MemoryFault stops (see stop.h). Uses the Context registered with
// stop_set_current_context on the faulting thread.
void arena_install_fault_handler();

inline constexpr u64 kPageSize = 0x1000;

}  // namespace ttyd
