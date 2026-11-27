#pragma once
// The registry of native bindings (DESIGN.txt section 3): which exported functions of main or sdk are replaced by native code.
//
// One table, read by two parties. The generator (ttyd-tool recompile) gives a registered function no translated body: its
// dispatch entry, every direct call to it and every PLT or GOT path to it go to the native function, `bind_<mangled name>`.
// The runtime and the reports use the same table for status and coverage. A binding is registered by adding a row to
// kBindings in bindings.cpp and defining the function (src/system/*.cpp) with TTYD_NATIVE; adding or removing a row means
// regenerating (the generator names the native function in the shards that call it) and rebuilding the changed shards.
//
// A native function has the shape of every generated function, `void bind_<symbol>(Context& c)`: arguments in x0..x7 (and
// v0..v7), the result in x0, callee-saved registers untouched (src/system/native.h has the helpers).

#include <atomic>
#include <set>
#include <span>
#include <string>
#include <string_view>

#include "common/bytes.h"
#include "cpu/context.h"

namespace ttyd {

enum class BindingStatus : u8 {
    Implemented,         // real native behaviour
    IntentionallyEmpty,  // does nothing on purpose; knowledge/platform-bindings.tsv holds the row (symbol, behaviour, evidence)
};

struct NativeBinding {
    const char* symbol;            // mangled name of the exported function the native code replaces
    GuestFn fn;
    BindingStatus status;
    std::atomic<u64>* calls;       // calls so far, or null when the function does not count them
};

std::span<const NativeBinding> native_bindings();  // in symbol order
const NativeBinding* find_native_binding(std::string_view symbol);
std::set<std::string> native_binding_symbols();

// The namespace family of a mangled name: "nn::fs" for _ZN2nn2fs..., "nvn" for nvn*, "c" for other C names, and the first namespace
// for non-nn C++ ("nne::nlib"). Used by the boot plan and the coverage report.
std::string symbol_family(std::string_view symbol);
// Namespaces and function name of a mangled _ZN...E name ("nn::os::SetThreadName"), or the name itself when it is not one.
std::string symbol_readable(std::string_view symbol);

// Defines a native function: TTYD_NATIVE(_ZN2nn2os10SomethingEv) { ... c.x[0] = ...; }
#define TTYD_NATIVE(symbol) void bind_##symbol(::ttyd::Context& c)
// Declares one (bindings.cpp needs every function it registers).
#define TTYD_NATIVE_DECLARE(symbol) void bind_##symbol(::ttyd::Context& c)

}  // namespace ttyd
