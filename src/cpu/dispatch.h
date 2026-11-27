#pragma once
// Guest address to host function (DESIGN.txt sections 2 and 9): the call tables of the generated code.
//
// Every function entry of main and sdk and every binding has an entry. The generated sources define the
// tables (data/local/generated/); tables_install hands them to the runtime. Lookup is a binary search in
// address order, which is fast enough until measured otherwise.
//
// Call entry points: dispatch_call is a BLR, dispatch_jump an indirect tail call (the generated code puts
// the target in Context::jump_target and the address of the branch in Context::jump_site, then makes a
// musttail call, so the host stack does not grow). A null target and an address without an entry stop
// the run through guest_stop.

#include <cstddef>

#include "cpu/context.h"

namespace ttyd {

struct DispatchEntry {
    u64 address;
    GuestFn fn;
};

// A run of entries in address order. The parts of a table are in address order too.
struct DispatchPart {
    const DispatchEntry* entries;
    size_t count;
};

struct GuestModuleInfo {
    const char* name;
    u64 base;
    u64 text_size;
    u64 rodata_offset, rodata_size;
    u64 data_offset, data_size;
    u64 bss_size;
    u64 image_bytes;           // bytes stored in the image file (text, rodata and data)
    const char* image_file;    // file name inside the recompiler output folder
    const char* image_sha256;  // hex
    u64 init_function;         // guest address of DT_INIT (0: none); it runs the module's static constructors
    u64 fini_function;         // guest address of DT_FINI (0: none)
};

// A function entry that has a symbol name (exported functions); sorted by address.
struct GuestSymbol {
    u64 address;
    const char* name;
};

// An import that resolves to native code. `fn` stops with UnimplementedBinding until a native
// implementation replaces it.
struct GuestBinding {
    u64 address;
    const char* symbol;
    const char* provider;
    GuestFn fn;
};

struct GuestTables {
    const GuestModuleInfo* modules;
    size_t module_count;
    u64 bindings_base, bindings_end;
    const GuestBinding* bindings;
    size_t binding_count;
    const DispatchPart* parts;
    size_t part_count;
    const GuestSymbol* symbols;
    size_t symbol_count;
};

// Defined by the generated tables.cpp (the ttyd_guest library), not by the runtime.
const GuestTables& guest_tables();

void tables_install(const GuestTables* tables);
const GuestTables* tables_installed();  // null until tables_install ran

// The host function for a guest address, or null.
GuestFn dispatch_find(u64 address);

// Entries the runtime itself hands to guest code (the process start's stand-ins for rtld's callbacks, the return
// marker of guest_call): the last kRuntimeEntryCount slots of the bindings range. They are not imports; the runtime
// sets them before the guest starts, and dispatch_find, symbol_at and the stop reports know them.
inline constexpr u32 kRuntimeEntryCount = 64;
u64 runtime_entry_address(u32 index);  // needs tables_install
void runtime_entry_set(u32 index, GuestFn fn, const char* name);

// BLR: x30 is already set and the registers saved. Stops on a null target or a missing entry; `site` is the
// guest address of the calling instruction.
void dispatch_call(Context& c, u64 target, u64 site);
// BR to a runtime-loaded target: reads Context::jump_target and jump_site and tail-calls.
void dispatch_jump(Context& c);

// Names: the module holding `address` ("main", "sdk", "bindings"), and the symbol of the function
// containing it with the offset from the symbol, when known.
const GuestModuleInfo* module_at(u64 address);
// The start of the function containing `address`, or 0 when it is outside translated code.
u64 function_start_at(u64 address);
const char* symbol_at(u64 address, u64* offset = nullptr);

}  // namespace ttyd
