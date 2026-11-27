#pragma once
// Helpers for native code (DESIGN.txt section 3): arguments and results by AAPCS64, guest pointers, and calling back into
// translated code. A guest pointer is a host pointer, so a native function reads and writes guest memory directly.

#include <cstring>
#include <initializer_list>

#include "cpu/context.h"

namespace ttyd {

// Integer and pointer arguments are x0..x7; `index` counts from 0. Floating-point arguments are the low lanes of v0..v7.
inline u64 arg(const Context& c, unsigned index) { return c.x[index]; }
inline u32 arg32(const Context& c, unsigned index) { return static_cast<u32>(c.x[index]); }
template <class T>
T* guest_ptr(u64 address) { return reinterpret_cast<T*>(address); }
template <class T>
T* arg_ptr(const Context& c, unsigned index) { return reinterpret_cast<T*>(c.x[index]); }
// The result is x0 (x1 for the upper half of a 128-bit result).
inline void set_result(Context& c, u64 value) { c.x[0] = value; }
// A 32-bit float argument is the low lane of v0..v7.
inline float arg_f32(const Context& c, unsigned index) {
    const u32 bits = static_cast<u32>(c.v[index][0]);
    float out;
    std::memcpy(&out, &bits, sizeof out);
    return out;
}

// Calls the guest function at `target` (a translated function, or another native one) with integer arguments in x0.. and
// returns its x0. The guest function returns through the host stack as usual; x30 holds an address in the runtime-entry range
// (a marker that shows in backtraces as "native return"). Only the caller-saved registers change, which the native function's
// own caller expects of any callee.
u64 guest_call(Context& c, u64 target, std::initializer_list<u64> args = {});

}  // namespace ttyd
