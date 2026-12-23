#pragma once
// The guest CPU context (DESIGN.txt section 2): everything guest code can observe about one thread.
//
// Generated functions have the shape `void f(Context& c)`. Hot functions promote registers to locals,
// writing changes back before calls and exits and reloading after calls. Compact functions work in
// the context directly. Either way the context is the only place registers live between functions,
// and the only thing a call passes. Guest pointers are host pointers.

#include <cstddef>
#include <cstdint>

namespace ttyd {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using s8 = std::int8_t;
using s16 = std::int16_t;
using s32 = std::int32_t;
using s64 = std::int64_t;
using f32 = float;
using f64 = double;

// One 128-bit vector register. Lane access (`v[0]`) and element reinterpretation go through the
// helpers in guest.h.
using V128 = unsigned long long __attribute__((vector_size(16)));

// FPSR bit assignments. Guest floating point runs on the host's SSE unit, so most cumulative exception flags (IOC,
// DZC, OFC, UFC, IXC, IDC) are read from the host MXCSR when the guest reads FPSR (guest_fpsr_read in runtime_fp.cpp).
// Context::fpsr holds QC and the flags the helpers detect themselves where SSE has no equivalent (the inexact and
// invalid results of float-to-integer conversions, the signalling compares, underflow judged before rounding); a read ORs the two sources.
inline constexpr u32 kFpsrQc = 1u << 27;
inline constexpr u32 kFpsrIoc = 1u << 0, kFpsrUfc = 1u << 3, kFpsrIxc = 1u << 4;
inline constexpr u32 kFpsrFlags = 0x9F;  // IOC DZC OFC UFC IXC IDC
inline constexpr u32 kFpcrAhp = 1u << 26;
inline constexpr u32 kFpcrFz = 1u << 24;  // FPCR.FZ: flush denormal inputs and results to zero
inline constexpr u32 kFpcrRMode = 3u << 22;  // FPCR.RMode: 0 to nearest, 1 towards +inf, 2 towards -inf, 3 towards zero

// Keep each flag directly addressable across calls. Convert only at the
// boundary with code that needs AArch64's packed register representation.
struct ConditionFlags {
    bool n, z, c, v;
    constexpr operator u32() const {
        return (u32(n) << 31) | (u32(z) << 30) | (u32(c) << 29) | (u32(v) << 28);
    }
    constexpr ConditionFlags& operator=(u32 word) {
        n = (word >> 31) & 1;
        z = (word >> 30) & 1;
        c = (word >> 29) & 1;
        v = (word >> 28) & 1;
        return *this;
    }
};
static_assert(sizeof(ConditionFlags) == sizeof(u32));

struct alignas(16) Context {
    u64 x[31];  // x0..x30
    u64 sp;
    ConditionFlags nzcv;
    u32 fpcr;   // as written; only the architected bits (AHP, DN, FZ, RMode, ...) are kept
    u32 fpsr;   // QC (bit 27) and the exception flags the helpers raised themselves (see kFpsrQc)
    u32 reserved0;
    u64 tpidr_el0;
    u64 tpidrro_el0;

    // The exclusive monitor (LDXR/STXR family): the monitored address, its size in bytes and the value
    // the load returned. STXR succeeds only when it matches and a compare-exchange from the recorded
    // value succeeds.
    u64 excl_addr;
    u64 excl_lo, excl_hi;
    u64 excl_generation;
    u32 excl_size;
    u32 excl_valid;

    // Hand-over for indirect tail calls (dispatch_jump): the target and the address of the branch.
    u64 jump_target;
    u64 jump_site;

    // Identifies the thread in stop reports.
    u64 thread_id;

    V128 v[32];
};

static_assert(sizeof(Context) % 16 == 0);
static_assert(alignof(Context) == 16);

enum class FpDomain { Guest, Host };
// Native bindings may call translated code again. Save the architectural flags at each
// transition so host arithmetic and nested callbacks keep independent environments.
class FpScope {
public:
    FpScope(Context& context, FpDomain domain);
    ~FpScope();
    FpScope(const FpScope&) = delete;
private:
    Context& c;
    FpDomain target;
    bool changed;
    u32 saved{};
};

// A translated function, a binding stub or any other guest-callable entry.
using GuestFn = void (*)(Context&);

// The host stack reserved for every guest thread and fiber: translated code keeps its call frames there
// (system/threads.cpp has the sizing).
inline constexpr u64 kHostStackBytes = u64{64} << 20;

}  // namespace ttyd
