#pragma once
// Inputs and comparison shared by the Unicorn checks (ttyd-tool cpu --unicorn and --unicorn-functions): deterministic
// random states with hard floating-point values, the registers and flags a test compares, and the text of a difference.

#include <string>
#include <vector>

#include "cpu/context.h"
#include "recompiler/a64.h"

namespace ttyd {

// xorshift64*: deterministic inputs.
struct Rng {
    u64 state = 0x9E3779B97F4A7C15ull;
    u64 next() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return state * 0x2545F4914F6CDD1Dull;
    }
    u32 below(u32 n) { return n == 0 ? 0 : static_cast<u32>((next() >> 32) % n); }
    u8 byte() { return static_cast<u8>(next() >> 56); }
    bool chance(u32 percent) { return below(100) < percent; }
};

// FPCR fields the Cortex-A57 implements (AHP, DN, FZ, RMode; no trap enables). FPSR is QC (kFpsrQc, bit 27) and the
// cumulative exception flags (kFpsrFlags: IOC, DZC, OFC, UFC, IXC, IDC), both from context.h.
inline constexpr u32 kFpcrImplemented = 0x07C00000;

// What a test needs from its inputs, found from the decoded instruction.
struct CaseProfile {
    bool memory = false;       // accesses memory through a base register
    int base = -1;             // the base register (31 = SP), -1 for none
    s64 offset = 0;            // immediate offset between the base and the address
    int index = -1;            // the register offset (register-offset and post-indexed register forms)
    bool index_in_address = false;  // the index is part of the address (register offset, not post-index)
    bool index_signed = false; // the index is sign-extended (SXTW, SXTX)
    bool index_word = false;   // only the low 32 bits of the index count (UXTW, SXTW)
    u32 index_shift = 0;
    u32 alignment = 1;         // alignment the address needs (exclusive and ordered accesses)
    int fp_bits = 0;           // 16, 32 or 64 for floating-point forms: the lane width of the hard values
    int msr_kind = 0;          // 1: MSR FPCR, 2: MSR FPSR (their sources must hold implemented bits only)
    int msr_reg = -1;
    u32 x_used = 0, v_used = 0;  // registers the instruction names, for the report (bit n = xn, vn)
    bool sp_used = false;
    u32 cases = 96;            // inputs to try per encoding
};

CaseProfile profile_of(const a64::Insn& insn);

// A random Context for the instruction: registers, flags, FPCR and FPSR, TLS pointers. Registers that address memory
// point into the middle of [window, window + window_size).
void make_input(Rng& rng, const CaseProfile& profile, u64 window, u64 window_size, Context& c);

// Hard integer and floating-point values (also used to fill function arguments).
u64 random_integer(Rng& rng);
u64 random_float(Rng& rng, int bits);  // zero, denormal, infinity, NaN with payloads, extremes, integer limits, halfway values
u32 random_fpcr(Rng& rng);
V128 random_vector(Rng& rng, int fp_bits);

// What differs between the reference (Unicorn) and the translated code. `results` holds everything but the cumulative
// FPSR exception flags, which are `flags`.
struct StateDiff {
    std::vector<std::string> results;
    std::vector<std::string> flags;
    u32 flags_missing = 0;  // exception flag bits Unicorn raised and the translated code did not
    u32 flags_extra = 0;    // and the other way round
    bool empty() const { return results.empty() && flags.empty(); }
};

// "IOC missing", "IXC extra", ...: one name per differing flag bit and direction.
std::vector<std::string> flag_difference_names(const StateDiff& diff);

// The FPSR exception flag differences that are understood and accepted: where the host's SSE unit cannot raise what Arm
// raises. Each has the condition under which it is accepted; a difference outside every rule is a finding.
struct FlagRule {
    const char* difference;  // as flag_difference_names writes it
    const char* when;
    const char* reason;
};
std::span<const FlagRule> flag_rules();
// Whether every flag difference of `diff` is covered by a rule for this input (`insn` is null at function level, where
// only the rules that depend on FPCR apply). Adds one to hits[rule index] for each rule used.
bool flag_differences_known(const a64::Insn* insn, const Context& input, const StateDiff& diff, std::vector<u64>& hits);

// Compares X0-X30, SP, NZCV, the pc (Context::jump_target), V0-V31, FPCR, FPSR, TPIDR_EL0 and TPIDRRO_EL0.
void compare_states(const Context& reference, const Context& translated, StateDiff& diff);

std::string hex64(u64 value);
std::string hex128(V128 value);
// The registers the profile names, plus NZCV, FPCR and FPSR, as "x1=0x... v0=0x...".
std::string describe_input(const CaseProfile& profile, const Context& c);

}  // namespace ttyd
