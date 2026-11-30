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
    // A wrapper keeps the translated function too: the generator still emits its body, reachable only through
    // original_address(symbol), and the native code calls it (call_original) for the cases it does not serve itself.
    bool wraps_original;
};

std::span<const NativeBinding> native_bindings();  // in symbol order
const NativeBinding* find_native_binding(std::string_view symbol);
std::set<std::string> native_binding_symbols();
std::set<std::string> native_binding_wrappers();   // the symbols whose binding wraps the translated original

// The dispatch address of the translated original of a wrapper: the function's guest address with this bit set (module addresses
// are far below it, so the alias never meets a real function).
inline constexpr u64 kOriginalAlias = u64{1} << 62;
u64 original_address(std::string_view symbol);  // needs tables_install; 0 when the symbol is not a wrapped function
// Runs the translated original of the function being replaced, with the registers the native function got (a tail call: the
// original returns to this function's caller). `address` is original_address(symbol), resolved once by the caller.
void call_original(Context& c, u64 address);

// The namespace family of a mangled name: "nn::fs" for _ZN2nn2fs..., "nvn" for nvn*, "c" for other C names, and the first namespace
// for non-nn C++ ("nne::nlib"). Used by the boot plan and the coverage report.
std::string symbol_family(std::string_view symbol);
// Namespaces and function name of a mangled _ZN...E name ("nn::os::SetThreadName"), or the name itself when it is not one.
std::string symbol_readable(std::string_view symbol);

// The call counter of a registered binding (the report's "calls"); a spare counter for a symbol that is not registered.
std::atomic<u64>& binding_counter(std::string_view symbol);
void binding_first_call(std::atomic<u64>& calls);  // the first call of a binding: notes its place in the order bindings were first used
u64 binding_first_call_order(const NativeBinding& binding);  // 1 for the first binding used, 0 when never used

// Defines a native function: TTYD_NATIVE(_ZN2nn2os10SomethingEv) { ... c.x[0] = ...; }
// The function counts its calls (one relaxed increment) and then runs the body.
#define TTYD_NATIVE(symbol)                                                                                         \
    static void native_##symbol(::ttyd::Context& c);                                                               \
    void bind_##symbol(::ttyd::Context& c) {                                                                       \
        ::ttyd::FpScope fp(c, ::ttyd::FpDomain::Host);                                                   \
        static ::std::atomic<::ttyd::u64>& calls = ::ttyd::binding_counter(#symbol);                               \
        if (calls.fetch_add(1, ::std::memory_order_relaxed) == 0) ::ttyd::binding_first_call(calls);               \
        native_##symbol(c);                                                                                        \
    }                                                                                                              \
    static void native_##symbol(::ttyd::Context& c)
// Declares one (bindings.cpp needs every function it registers).
#define TTYD_NATIVE_DECLARE(symbol) void bind_##symbol(::ttyd::Context& c)
// In a wrapper: TTYD_CALL_ORIGINAL(c, _ZN2nn2fs8OpenFileEPNS0_10FileHandleEPKci); the address is looked up once.
#define TTYD_CALL_ORIGINAL(c, symbol)                                                \
    do {                                                                             \
        static const ::ttyd::u64 original_ = ::ttyd::original_address(#symbol);     \
        ::ttyd::call_original(c, original_);                                         \
    } while (0)

}  // namespace ttyd
