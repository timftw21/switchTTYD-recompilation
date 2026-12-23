// ttyd-tool shader --check-mem: the differential test of the translator's memory, atomic, system register and warp instructions (shader_census.h, DESIGN.txt step 4 M3b).
//
// Each module is a short program of instruction words run by the translator's test mode as a compute stage (shader_translate.h: 32 invocations per workgroup, the registers,
// predicates and flags loaded from and stored to the test buffer) over four workgroups. A C++ evaluator, written apart from the emitter (it reads the fields of a word with
// its own shifts and models memory as plain arrays), runs the same words for the 32 lanes of every workgroup in lockstep and the two states are compared: every register,
// predicate and flag of every invocation, and the whole of the global test buffer for the stores. What is covered: LDS and STS (32, 64 and 128 bits, guards, reads of other
// lanes' words behind a barrier), LDL and STL, LDG and STG through the buffer's device address (E form: the register pair holds the 64-bit address), ATOMS (every operation
// the translator builds, on distinct words and on one shared word), S2R, SHFL (the four modes, register and immediate operands, the in-window predicate), VOTE and FSWZADD.
// Game shader words are never used here.
//
// Only deterministic programs are generated: two lanes never write one word in one instruction, and where lanes do share a word (ATOMS of a commutative operation) the old
// values the lanes get back (which depend on the order the hardware serves them) are not compared, only the final value, read by LDS behind a barrier.

#pragma clang fp contract(off)

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <functional>
#include <map>
#include <print>
#include <random>
#include <span>
#include <stdexcept>
#include <string>

#include "graphics/shader_census.h"
#include "graphics/shader_check_gpu.h"
#include "graphics/shader_translate.h"
#include "graphics/spirv_tools.h"

namespace ttyd {

namespace {

constexpr u32 kRegs = 16;
constexpr u32 kStride = kRegs + 14;
constexpr u32 kGroups = 4;
constexpr u32 kLanes = 32;
constexpr u32 kSharedWords = 1024;  // the test mode's fixed workgroup memory (shader_translate_mem.cpp)
constexpr u32 kLocalWords = 16;     // 64 bytes: the translator sizes local memory from the highest static offset, at least 64 bytes
constexpr u32 kModules = 24;        // modules per template
constexpr u32 kLdcBank = 3;         // the constant bank LDC reads here (the ALU check's bank too)
constexpr u32 kLdcBankWords = 64;   // the words of it the programs fill and read

struct Lane {
    u32 r[kRegs] = {};
    bool p[7] = {};
    bool cc[4] = {};
    u32 local[kLocalWords] = {};
    u32 unknown = 0;  // the registers whose value the architecture leaves open (a shuffle from a lane that is not active): not compared
};
struct Group {
    Lane lane[kLanes];
    u32 shared[kSharedWords] = {};
    u32 id = 0;
    u32 active = 0xFFFFFFFFu;  // the lanes that run the next instruction (the divergent programs of this check move it; the others leave it whole)
};
struct Global {
    std::vector<u32> words;  // the whole test buffer
    u64 base = 0;            // its device address
    u32 bank[kLdcBankWords] = {};  // the first words of constant bank kLdcBank
};

enum class K : u8 { Sts, Lds, Stl, Ldl, Stg, Ldg, Ldc, Atoms, Shfl, Vote, Fswz, S2r, Bar, Bra, Exit };
struct Word {
    K kind;
    u64 bits;
};

struct Rng {
    std::mt19937_64 gen;
    explicit Rng(u64 seed) : gen(seed) {}
    u64 next() { return gen(); }
    u32 below(u32 n) { return static_cast<u32>(next() % n); }
    bool chance(u32 percent) { return below(100) < percent; }
    u64 bits(unsigned n) { return next() & ((u64{1} << n) - 1); }
};

u64 fld(u64 w, unsigned lo, unsigned n) { return (w >> lo) & ((u64{1} << n) - 1); }
s32 sx(u64 w, unsigned lo, unsigned n) {
    const u64 v = fld(w, lo, n);
    return static_cast<s32>(static_cast<s64>(v << (64 - n)) >> (64 - n));
}
u32 reg(const Lane& l, u32 index) { return index >= kRegs ? 0 : l.r[index]; }
void set_reg(Lane& l, u32 index, u32 v) {
    if (index < kRegs) l.r[index] = v;
}
bool guard_holds(const Lane& l, u64 w) {
    const u32 index = static_cast<u32>(fld(w, 16, 3));
    return (index >= 7 ? true : l.p[index]) != (fld(w, 19, 1) != 0);
}
u32 words_of(u64 size) { return size == 4 ? 1 : (size == 5 ? 2 : 4); }
// Does lane i run the instruction: it is active and its guard holds (a predicated-off lane is not part of the instruction).
bool runs(const Group& g, u32 i, u64 w) { return ((g.active >> i) & 1) != 0 && guard_holds(g.lane[i], w); }

// ---- the evaluator ---------------------------------------------------------------------------------------------------------------------------------------

[[noreturn]] void bad_program(const char* what) { throw std::runtime_error(std::string("check-mem generated an out-of-range access: ") + what); }

// The device does not preserve denormals (shaderDenormPreserveFloat32 is false on the reference machine): FSWZADD has no .FTZ here, so it may match either Maxwell's result or
// the flush-everywhere one (inputs and result), as the arithmetic check allows (shader --check-alu counts these).
float flushed(float f, bool flush) { return flush && (std::bit_cast<u32>(f) & 0x7F800000u) == 0 ? std::bit_cast<float>(std::bit_cast<u32>(f) & 0x80000000u) : f; }

void exec(const Word& word, Group& g, Global& global, bool flush = false) {
    const u64 w = word.bits;
    const u32 rd = static_cast<u32>(fld(w, 0, 8)), ra = static_cast<u32>(fld(w, 8, 8));
    switch (word.kind) {
        case K::Bar:
        case K::Bra:
        case K::Exit: return;  // branches are the program model's business
        case K::Sts:
        case K::Lds:
        case K::Stl:
        case K::Ldl: {
            const bool shared = word.kind == K::Sts || word.kind == K::Lds;
            const bool load = word.kind == K::Lds || word.kind == K::Ldl;
            const u32 n = words_of(fld(w, 48, 3));
            for (Lane& l : g.lane) {
                if (!guard_holds(l, w)) continue;
                const u32 address = reg(l, ra) + static_cast<u32>(sx(w, 20, 24));
                for (u32 k = 0; k < n; ++k) {
                    const u32 index = address / 4 + k;
                    const bool past = index >= (shared ? kSharedWords : kLocalWords);
                    if (past) {
                        // M4d: an access with a register base past the array reads 0 and a store is not made (the constant offset of an RZ-based access stays inside by construction)
                        if (ra == 255) bad_program(shared ? "shared" : "local");
                        if (load) set_reg(l, rd + k, 0);
                        continue;
                    }
                    u32* cell = shared ? &g.shared[index] : &l.local[index];
                    if (load) set_reg(l, rd + k, *cell);
                    else *cell = reg(l, rd + k);
                }
            }
            return;
        }
        case K::Stg:
        case K::Ldg: {
            const u32 n = words_of(fld(w, 48, 3));
            for (Lane& l : g.lane) {
                if (!guard_holds(l, w)) continue;
                const u64 address = ((u64{reg(l, ra + 1)} << 32) | reg(l, ra)) + static_cast<u64>(static_cast<s64>(sx(w, 20, 24)));
                for (u32 k = 0; k < n; ++k) {
                    const u64 byte = address + 4 * k - global.base;
                    if (byte / 4 >= global.words.size()) bad_program("global");
                    u32& cell = global.words[byte / 4];
                    if (word.kind == K::Ldg) set_reg(l, rd + k, cell);
                    else cell = reg(l, rd + k);
                }
            }
            return;
        }
        case K::Ldc: {
            // LDC.<size> Rd, c[bank][Ra + imm]: the byte address is read once, then every word (the programs keep it inside the first words of the bank)
            const u32 n = words_of(fld(w, 48, 3));
            for (Lane& l : g.lane) {
                if (!guard_holds(l, w)) continue;
                const u32 address = reg(l, ra) + static_cast<u32>(sx(w, 20, 16));
                u32 values[4];
                for (u32 k = 0; k < n; ++k) {
                    if (address / 4 + k >= kLdcBankWords) bad_program("ldc");
                    values[k] = global.bank[address / 4 + k];
                }
                for (u32 k = 0; k < n; ++k) set_reg(l, rd + k, values[k]);
            }
            return;
        }
        case K::Atoms: {
            const u32 rb = static_cast<u32>(fld(w, 20, 8)), size = static_cast<u32>(fld(w, 28, 2)), op = static_cast<u32>(fld(w, 52, 4));
            for (Lane& l : g.lane) {
                if (!guard_holds(l, w)) continue;
                const u32 index = (reg(l, ra) + static_cast<u32>(sx(w, 30, 22) * 4)) / 4;
                if (index >= kSharedWords) {  // M4d: past the shared array (a register base): no atomic, the old value is 0
                    if (ra == 255) bad_program("atoms");
                    set_reg(l, rd, 0);
                    continue;
                }
                const u32 old = g.shared[index], v = reg(l, rb);
                const bool sg = size == 1;
                u32 now;
                switch (op) {
                    case 0: now = old + v; break;
                    case 1: now = sg ? static_cast<u32>(std::min(static_cast<s32>(old), static_cast<s32>(v))) : std::min(old, v); break;
                    case 2: now = sg ? static_cast<u32>(std::max(static_cast<s32>(old), static_cast<s32>(v))) : std::max(old, v); break;
                    case 5: now = old & v; break;
                    case 6: now = old | v; break;
                    case 7: now = old ^ v; break;
                    default: now = v; break;  // 8, exchange
                }
                g.shared[index] = now;
                set_reg(l, rd, old);
            }
            return;
        }
        case K::S2r: {
            const u32 sr = static_cast<u32>(fld(w, 20, 8));
            for (u32 i = 0; i < kLanes; ++i) {
                if (!runs(g, i, w)) continue;
                u32 v = 0;
                switch (sr) {
                    case 0x00: v = i; break;                   // the lane id
                    case 0x21: v = i; break;                   // thread id x (the workgroup is 32 by 1 by 1)
                    case 0x22: case 0x23: v = 0; break;        // thread id y, z
                    case 0x25: v = g.id; break;                // workgroup id x
                    case 0x26: case 0x27: v = 0; break;        // workgroup id y, z
                    case 0x39: v = i == 0 ? 0 : (0xFFFFFFFFu >> (32 - i)); break;  // the lanes below this one
                    default: bad_program("s2r");
                }
                set_reg(g.lane[i], rd, v);
            }
            return;
        }
        case K::Shfl: {
            // The lanes that run the instruction are the active ones whose guard holds; a lane reads the register of its source lane (the register file is read by lane number), and
            // when that lane is not one of the running ones the architecture leaves the value open: the destination is then marked unknown and not compared.
            const u32 mode = static_cast<u32>(fld(w, 30, 2));
            u32 a[kLanes], out[kLanes];
            bool pv[kLanes];
            for (u32 i = 0; i < kLanes; ++i) {
                const Lane& l = g.lane[i];
                a[i] = reg(l, ra);
                pv[i] = false;
                out[i] = i;
                if (!runs(g, i, w)) continue;
                const u32 b = fld(w, 28, 1) ? static_cast<u32>(fld(w, 20, 5)) : reg(l, static_cast<u32>(fld(w, 20, 8)));
                const u32 c = fld(w, 29, 1) ? static_cast<u32>(fld(w, 34, 13)) : reg(l, static_cast<u32>(fld(w, 39, 8)));
                const s32 bval = static_cast<s32>(b & 31), cval = static_cast<s32>(c & 31), segmask = static_cast<s32>((c >> 8) & 31), lane = static_cast<s32>(i);
                const s32 max_lane = (lane & segmask) | (cval & ~segmask & 31), min_lane = lane & segmask;
                s32 j;
                switch (mode) {
                    case 0: j = min_lane | (bval & ~segmask & 31); pv[i] = j <= max_lane; break;
                    case 1: j = lane - bval; pv[i] = j >= max_lane; break;
                    case 2: j = lane + bval; pv[i] = j <= max_lane; break;
                    default: j = lane ^ bval; pv[i] = j <= max_lane; break;
                }
                out[i] = static_cast<u32>(pv[i] ? (j & 31) : lane);  // the source lane, resolved below
            }
            for (u32 i = 0; i < kLanes; ++i) {
                if (!runs(g, i, w)) continue;
                set_reg(g.lane[i], rd, a[out[i]]);
                if (rd < kRegs && !runs(g, out[i], w)) g.lane[i].unknown |= 1u << rd;
                else if (rd < kRegs) g.lane[i].unknown &= ~(1u << rd);
                const u32 pd = static_cast<u32>(fld(w, 48, 3));
                if (pd < 7) g.lane[i].p[pd] = pv[i];
            }
            return;
        }
        case K::Vote: {
            // the vote is over the lanes that run the instruction: the ballot has a bit for each of them whose source predicate holds, ALL asks that every one of them holds it, ANY
            // that one does, EQ that they agree; only they get the results
            u32 ballot = 0, running = 0;
            for (u32 i = 0; i < kLanes; ++i) {
                if (!runs(g, i, w)) continue;
                running |= 1u << i;
                const u32 index = static_cast<u32>(fld(w, 39, 3));
                const bool v = (index >= 7 ? true : g.lane[i].p[index]) != (fld(w, 42, 1) != 0);
                if (v) ballot |= 1u << i;
            }
            const u32 mode = static_cast<u32>(fld(w, 48, 2));
            const bool result = mode == 0 ? ballot == running : (mode == 1 ? ballot != 0 : (ballot == 0 || ballot == running));
            for (u32 i = 0; i < kLanes; ++i) {
                if (!((running >> i) & 1)) continue;
                Lane& l = g.lane[i];
                set_reg(l, rd, ballot);
                const u32 pd = static_cast<u32>(fld(w, 45, 3));
                if (pd < 7) l.p[pd] = result;
            }
            return;
        }
        case K::Fswz: {
            float a[kLanes], b[kLanes];
            for (u32 i = 0; i < kLanes; ++i) {
                a[i] = flushed(std::bit_cast<float>(reg(g.lane[i], ra)), flush);
                b[i] = flushed(std::bit_cast<float>(reg(g.lane[i], static_cast<u32>(fld(w, 20, 8)))), flush);
            }
            for (u32 i = 0; i < kLanes; ++i) {
                if (!runs(g, i, w)) continue;
                const u32 code = static_cast<u32>((fld(w, 28, 8) >> (2 * (i & 3))) & 3);
                float v;
                switch (code) {
                    case 0: v = a[i] + b[i]; break;
                    case 1: v = a[i] - b[i]; break;
                    case 2: v = b[i] - a[i]; break;
                    default: v = b[i]; break;
                }
                set_reg(g.lane[i], rd, std::bit_cast<u32>(flushed(v, flush)));
            }
            return;
        }
    }
}

// ---- the programs -----------------------------------------------------------------------------------------------------------------------------------------

u64 enc(MxOp op) {
    for (const MxEncoding& e : mx_encodings())
        if (e.op == op && e.form == MxForm::None) return u64{e.value} << 48;
    return 0;
}
u64 guard_bits(Rng& r, u32 percent) {
    if (!r.chance(percent)) return u64{7} << 16;
    return (r.bits(3) << 16) | (r.bits(1) << 19);
}
Word ldst(K kind, MxOp op, u32 size, u32 rd, u32 ra, s32 imm, bool extended, u64 guard) {
    return {kind, enc(op) | (u64{size} << 48) | rd | (u64{ra} << 8) | (u64{static_cast<u32>(imm) & 0xFFFFFF} << 20) | (extended ? u64{1} << 45 : 0) | guard};
}
// LDC.<size> Rd, c[kLdcBank][Ra + imm16]: imm at 20, bank at 36, mode (0) at 44, size at 48
Word ldc(u32 size, u32 rd, u32 ra, s32 imm, u64 guard) {
    return {K::Ldc, enc(MxOp::LDC) | (u64{size} << 48) | rd | (u64{ra} << 8) | (u64{static_cast<u32>(imm) & 0xFFFF} << 20) | (u64{kLdcBank} << 36) | guard};
}
Word barrier() { return {K::Bar, enc(MxOp::BAR) | (u64{7} << 39) | (u64{3} << 43) | (u64{7} << 16)}; }

struct Program {
    std::string name;
    std::vector<Word> words;
    std::function<void(Rng&, u32 group, u32 lane, Lane&, const Global&)> init;
    u32 ignore_reg = 255;     // a register the comparison skips (the old value an atomic returned on a word shared between lanes)
    bool floats = false;      // the inputs are floats, and a result may match the device's flush-everywhere behaviour instead
    u32 float_mask = 0;       // the registers compared as floats (a zero of either sign, any NaN, a denormal or zero pair)
    bool compare_global = false;
    std::function<void(Rng&, Global&)> prepare;  // sets words of the test buffer after its random fill (before the registers, so that init can point at them)
    bool divergent = false;   // warp operations under guards or branches: run as structured and as dispatcher, with and without maximal reconvergence
    std::function<void(Group&, Global&, bool flush)> model;  // the model of the whole program where the words alone do not say it (branches move the active lanes)
};

u32 special(Rng& r) {
    static const u32 values[] = {0, 1, 0xFFFFFFFFu, 0x7FFFFFFFu, 0x80000000u, 0xFFFFu, 2, 31, 0x3F800000u, 0xBF800000u, 0x7F800000u, 0x7FC00000u, 0x00000001u, 0x80000001u};
    switch (r.below(3)) {
        case 0: return values[r.below(sizeof values / sizeof values[0])];
        case 1: return static_cast<u32>(r.next());
        default: return static_cast<u32>(r.bits(r.below(33)));
    }
}
u32 special_float(Rng& r) {
    static const u32 values[] = {0, 0x80000000u, 0x3F800000u, 0xBF800000u, 0x40000000u, 0x7F800000u, 0xFF800000u, 0x7FC00000u, 0x00000001u, 0x007FFFFFu, 0x00800000u, 0x7F7FFFFFu, 0x3DCCCCCDu};
    switch (r.below(4)) {
        case 0: return values[r.below(sizeof values / sizeof values[0])];
        case 1: return static_cast<u32>(r.next());
        default: return (static_cast<u32>(r.below(2)) << 31) | ((127 - 10 + r.below(22)) << 23) | static_cast<u32>(r.bits(23));
    }
}
void randomize(Rng& r, Lane& l, bool floats) {
    for (u32 i = 0; i < kRegs; ++i) l.r[i] = floats ? special_float(r) : special(r);
    for (bool& p : l.p) p = r.below(2) != 0;
    for (bool& f : l.cc) f = r.below(2) != 0;
}

// the size fields (48..50): 4 b32, 5 b64, 6 b128 (7 is the same)
u32 pick_size(Rng& r) { return 4 + r.below(3); }
// a data register for a transfer of `size`, aligned to the transfer
u32 pick_data(Rng& r, u32 size, u32 first, u32 last) {
    const u32 n = words_of(size);
    const u32 slots = (last - first + 1) / n;
    return first + n * r.below(slots);
}
// an offset inside a 16-byte slot for a transfer of `size`, aligned to the transfer
s32 pick_offset(Rng& r, u32 size) {
    const u32 bytes = 4 * words_of(size);
    return static_cast<s32>(bytes * r.below(16 / bytes));
}

Program shared_roundtrip(Rng& r) {
    Program p;
    p.name = "STS/LDS";
    const u32 store_size = pick_size(r), load_size = pick_size(r);
    const u32 shift = 1 + r.below(31), region = r.below(4);
    const bool oob = r.chance(30);  // M4d: some lanes' bases are past the shared array: their stores are not made and their loads read 0
    p.words.push_back(ldst(K::Sts, MxOp::STS, 6, 4, 1, 0, false, u64{7} << 16));  // every slot gets four defined words first
    p.words.push_back(barrier());
    p.words.push_back(ldst(K::Sts, MxOp::STS, store_size, pick_data(r, store_size, 4, 7), 3, pick_offset(r, store_size), false, guard_bits(r, 30)));  // base R3: R1 (the first store's) stays in range, so every slot is defined
    p.words.push_back(barrier());
    p.words.push_back(ldst(K::Lds, MxOp::LDS, load_size, pick_data(r, load_size, 12, 15), 8, pick_offset(r, load_size), false, guard_bits(r, 30)));
    p.init = [=](Rng&, u32, u32 lane, Lane& l, const Global&) {
        l.r[1] = lane * 16 + 512 * region;
        l.r[3] = l.r[1];
        l.r[8] = ((lane + shift) % 32) * 16 + 512 * region;
        if (oob && lane % 5 == 1) l.r[3] = 4096 + lane * 16;           // the store's base: 1024 words is 4096 bytes
        if (oob && lane % 4 == 2) l.r[8] = 0xFFFFFFF0u - lane * 4;     // the load's base: far past it (a negative offset is the same thing)
        if (oob && lane % 7 == 3) l.r[8] = 4096 - 4 + (lane % 3) * 4;  // a wide load that starts inside and runs off the end
    };
    return p;
}

Program local_roundtrip(Rng& r) {
    Program p;
    p.name = "STL/LDL";
    for (u32 chunk = 0; chunk < 4; ++chunk) p.words.push_back(ldst(K::Stl, MxOp::STL, 6, 4, 255, static_cast<s32>(chunk * 16), false, u64{7} << 16));
    const u32 store_size = pick_size(r), load_size = pick_size(r);
    p.words.push_back(ldst(K::Stl, MxOp::STL, store_size, pick_data(r, store_size, 4, 7), 9, pick_offset(r, store_size), false, guard_bits(r, 30)));
    p.words.push_back(ldst(K::Ldl, MxOp::LDL, load_size, pick_data(r, load_size, 12, 15), 10, pick_offset(r, load_size), false, guard_bits(r, 30)));
    const bool oob = r.chance(30);  // M4d: some lanes' bases are past the 16 words of local memory
    p.init = [=](Rng& rr, u32, u32 lane, Lane& l, const Global&) {
        l.r[9] = 16 * rr.below(3);
        l.r[10] = 16 * rr.below(3);
        if (oob && lane % 5 == 0) l.r[9] = 64 + 16 * (lane % 3);
        if (oob && lane % 4 == 1) l.r[10] = 0xFFFFFFC0u + 16 * (lane % 2);
        if (oob && lane % 7 == 2) l.r[10] = 56 + 4 * (lane % 3);  // a wide load that starts inside and runs off the end
    };
    return p;
}

Program global_roundtrip(Rng& r) {
    Program p;
    p.name = "STG/LDG";
    p.compare_global = true;
    const u32 store_size = pick_size(r), load_size = pick_size(r), far_size = pick_size(r);
    // a load of the lane's own slot (behind its own store), and a load from a slot of the read-only half of the buffer
    p.words.push_back(ldst(K::Stg, MxOp::STG, store_size, pick_data(r, store_size, 4, 7), 2, pick_offset(r, store_size) - 16, true, guard_bits(r, 30)));
    p.words.push_back(ldst(K::Ldg, MxOp::LDG, load_size, pick_data(r, load_size, 12, 15), 2, pick_offset(r, load_size) - 16, true, guard_bits(r, 30)));
    p.words.push_back(ldst(K::Ldg, MxOp::LDG, far_size, pick_data(r, far_size, 8, 11), 6, pick_offset(r, far_size) - 16, true, guard_bits(r, 30)));
    p.init = [](Rng&, u32 group, u32 lane, Lane& l, const Global& g) {
        const u32 index = group * kLanes + lane;
        const u64 own = g.base + 4096 + u64{index} * 64 + 16;
        const u64 far = g.base + 524288 + u64{(index * 7) % 128} * 64 + 16;
        l.r[2] = static_cast<u32>(own);
        l.r[3] = static_cast<u32>(own >> 32);
        l.r[6] = static_cast<u32>(far);
        l.r[7] = static_cast<u32>(far >> 32);
    };
    return p;
}

// ---- M4e: the destination of a load is, or holds, its address --------------------------------------------------------------------------------------------------
//
// Maxwell reads every source of an instruction before it writes any destination. A load of several words (LDG, LDS, LDL with .64 or .128) may name a destination range that
// contains its own address register(s); the words are then read through the address as it was when the instruction began. The translation before M4e wrote word w's register
// before it formed the address of word w + 1, so the later words were read through an address made of loaded data (`shader --check-mem --legacy-writes` shows that translation).
// Each module is five such loads in registers of their own, over every width and (LDS, LDL) every position of the base among the destination words.

// Where a lane's block of 16 words lies in the test buffer (the 64-byte blocks start at 4096, as the roundtrip program's slots do).
u64 block_address(const Global& g, u32 index) { return g.base + 4096 + u64{index} * 64; }

struct OverlapForm {
    u32 size, rd, ra;
};

Program global_overlap(Rng& r) {
    Program p;
    p.name = "LDG overlap (the destination holds the address)";
    // four areas of four registers in a random order, one form each (a low-address overlap in area 0 beside a high-address one):
    //   .32  rd = ra        .32  rd = ra + 1 (the high word)        .64  rd = ra (word 1 is read through the new low word)
    //   .128 rd = ra (words 1 to 3 through the new low and high words)        .128 rd = ra - 2 (word 3 through the new low word)
    u32 area[4] = {0, 4, 8, 12};
    for (u32 i = 3; i > 0; --i) std::swap(area[i], area[r.below(i + 1)]);
    const u32 half = 2 * r.below(2);
    const OverlapForm forms[] = {{4, area[0], area[0]}, {4, area[0] + 3, area[0] + 2}, {5, area[1] + half, area[1] + half}, {6, area[2], area[2]}, {6, area[3], area[3] + 2}};
    for (const OverlapForm& f : forms) p.words.push_back(ldst(K::Ldg, MxOp::LDG, f.size, f.rd, f.ra, 0, true, guard_bits(r, 30)));
    // The block of a lane is eight pointers into itself (a low and a high word each, to an even word of its first 13 words); a lane's registers point at four-word slots of it.
    // Whatever the loads put into the address registers is then a pointer into the block too, so a load through a wrongly formed address (the old translation) stays inside the
    // buffer and the check reads wrong values instead of faulting.
    p.prepare = [](Rng& rr, Global& g) {
        for (u32 index = 0; index < kGroups * kLanes; ++index) {
            const u64 block = block_address(g, index);
            const u64 first = (block - g.base) / 4;
            for (u32 pair = 0; pair < 8; ++pair) {
                const u64 target = block + 4 * 2 * rr.below(7);
                g.words[first + 2 * pair] = static_cast<u32>(target);
                g.words[first + 2 * pair + 1] = static_cast<u32>(target >> 32);
            }
        }
    };
    p.init = [=](Rng& rr, u32 group, u32 lane, Lane& l, const Global& g) {
        const u64 block = block_address(g, group * kLanes + lane);
        for (const OverlapForm& f : forms) {
            const u64 at = block + 16 * rr.below(4);
            l.r[f.ra] = static_cast<u32>(at);
            l.r[f.ra + 1] = static_cast<u32>(at >> 32);
        }
    };
    return p;
}

// LDC with a register base: the same forms as LDS (every width, the base at every position of the destination words). The bank's words are byte offsets inside the bank's first words
// (multiples of 4 below 240), so that what the old translation took for an address stays inside the bank too.
Program constant_overlap(Rng& r) {
    Program p;
    p.name = "LDC overlap (the destination holds the base)";
    const u32 a = r.below(4), b = r.below(4), c = r.below(2), d = r.below(2);
    const OverlapForm forms[] = {{6, 4, 4 + a}, {6, 8, 8 + b}, {5, 12, 12 + c}, {5, 14, 14 + d}, {4, 2, 2}};
    for (const OverlapForm& f : forms) p.words.push_back(ldc(f.size, f.rd, f.ra, 0, guard_bits(r, 30)));
    p.prepare = [](Rng& rr, Global& g) {
        for (u32& word : g.bank) word = 4 * static_cast<u32>(rr.below(60));
    };
    p.init = [=](Rng& rr, u32, u32, Lane& l, const Global&) {
        for (const OverlapForm& f : forms) {
            const u32 within = f.size == 6 ? 0 : (f.size == 5 ? 8 * rr.below(2) : 4 * rr.below(4));
            l.r[f.ra] = 16 * rr.below(4) + within;  // the words from here on are inside the 64 filled ones
        }
    };
    return p;
}

Program shared_or_local_overlap(Rng& r, bool shared) {
    Program p;
    p.name = shared ? "LDS overlap (the destination holds the base)" : "LDL overlap (the destination holds the base)";
    // every width, the base register at every position of the destination words: .128 at R4 and R8, .64 at R12 and R14, .32 at R2
    const u32 a = r.below(4), b = r.below(4), c = r.below(2), d = r.below(2);
    const OverlapForm forms[] = {{6, 4, 4 + a}, {6, 8, 8 + b}, {5, 12, 12 + c}, {5, 14, 14 + d}, {4, 2, 2}};
    const u32 shift = 1 + r.below(31), region = r.below(4);
    if (shared) {
        p.words.push_back(ldst(K::Sts, MxOp::STS, 6, 4, 1, 0, false, u64{7} << 16));  // every slot of the region gets four defined words first
        p.words.push_back(barrier());
    } else {
        for (u32 chunk = 0; chunk < 4; ++chunk) p.words.push_back(ldst(K::Stl, MxOp::STL, 6, 4, 255, static_cast<s32>(chunk * 16), false, u64{7} << 16));
    }
    for (const OverlapForm& f : forms) p.words.push_back(ldst(shared ? K::Lds : K::Ldl, shared ? MxOp::LDS : MxOp::LDL, f.size, f.rd, f.ra, 0, false, guard_bits(r, 30)));
    p.init = [=](Rng& rr, u32, u32 lane, Lane& l, const Global&) {
        l.r[1] = lane * 16 + 512 * region;
        for (const OverlapForm& f : forms) {
            // inside a slot whose four words are defined, at the transfer's alignment
            const u32 within = f.size == 6 ? 0 : (f.size == 5 ? 8 * rr.below(2) : 4 * rr.below(4));
            l.r[f.ra] = shared ? ((lane + shift + rr.below(32)) % 32) * 16 + 512 * region + within : 16 * rr.below(4) + within;
        }
    };
    return p;
}
Program shared_overlap(Rng& r) { return shared_or_local_overlap(r, true); }
Program local_overlap(Rng& r) { return shared_or_local_overlap(r, false); }

Program atoms_distinct(Rng& r) {
    Program p;
    p.name = "ATOMS (own word)";
    static const u32 ops[] = {0, 1, 2, 5, 6, 7, 8};
    const u32 op = ops[r.below(7)], size = r.below(2), word = r.below(4), region = r.below(4);
    p.words.push_back(ldst(K::Sts, MxOp::STS, 6, 4, 1, 0, false, u64{7} << 16));
    p.words.push_back(barrier());
    // ATOMS Rd, [Ra + imm22 * 4], Rb: Rb at 20, size 28, the offset 30, the operation 52
    p.words.push_back({K::Atoms, enc(MxOp::ATOMS) | 12 | (u64{1} << 8) | (u64{5} << 20) | (u64{size} << 28) | (u64{word} << 30) | (u64{op} << 52) | guard_bits(r, 25)});
    p.words.push_back(barrier());
    p.words.push_back(ldst(K::Lds, MxOp::LDS, 4, 13, 1, static_cast<s32>(4 * word), false, u64{7} << 16));
    const bool oob = r.chance(30);  // M4d: some lanes' bases are past the shared array: no atomic for them, the old value is 0
    p.init = [=](Rng&, u32, u32 lane, Lane& l, const Global&) {
        l.r[1] = lane * 16 + 512 * region;
        if (oob && lane % 5 == 2) l.r[1] = 4096 + lane * 16;
        if (oob && lane % 7 == 4) l.r[1] = 0xFFFFFF00u + lane * 4;
    };
    return p;
}

Program atoms_shared(Rng& r) {
    Program p;
    p.name = "ATOMS (one word)";
    static const u32 ops[] = {0, 1, 2, 5, 6, 7};
    const u32 op = ops[r.below(6)], size = r.below(2), region = r.below(4);
    p.ignore_reg = 12;
    p.words.push_back(ldst(K::Sts, MxOp::STS, 4, 4, 1, 0, false, 0));  // only lane 0 (P0) writes the start value; the guard is P0
    p.words.push_back(barrier());
    p.words.push_back({K::Atoms, enc(MxOp::ATOMS) | 12 | (u64{1} << 8) | (u64{5} << 20) | (u64{size} << 28) | (u64{op} << 52) | guard_bits(r, 25)});
    p.words.push_back(barrier());
    p.words.push_back(ldst(K::Lds, MxOp::LDS, 4, 13, 1, 0, false, u64{7} << 16));
    p.init = [=](Rng&, u32, u32 lane, Lane& l, const Global&) {
        l.r[1] = 512 * region;
        l.p[0] = lane == 0;
    };
    return p;
}

Program s2r_program(Rng& r) {
    Program p;
    static const u32 registers[] = {0x00, 0x21, 0x22, 0x23, 0x25, 0x26, 0x27, 0x39};
    const u32 sr = registers[r.below(8)];
    p.name = std::format("S2R 0x{:02x}", sr);
    p.words.push_back({K::S2r, enc(MxOp::S2R) | 12 | (u64{sr} << 20) | (u64{7} << 16)});
    return p;
}

Program shfl_program(Rng& r) {
    Program p;
    const u32 mode = r.below(4);
    static const char* names[] = {"SHFL.IDX", "SHFL.UP", "SHFL.DOWN", "SHFL.BFLY"};
    const bool b_imm = r.chance(40), c_imm = r.chance(40);
    p.name = std::format("{} ({}, {})", names[mode], b_imm ? "b imm" : "b reg", c_imm ? "c imm" : "c reg");
    u64 w = enc(MxOp::SHFL) | 12 | (u64{4} << 8) | (u64{mode} << 30) | (u64{7} << 16) | (u64{r.below(8)} << 48);
    if (b_imm) w |= (u64{1} << 28) | (r.bits(5) << 20);
    else w |= u64{5} << 20;
    if (c_imm) w |= (u64{1} << 29) | (r.bits(13) << 34);
    else w |= u64{6} << 39;
    p.words.push_back({K::Shfl, w});
    p.init = [](Rng& rr, u32, u32, Lane& l, const Global&) {
        l.r[5] = rr.chance(70) ? static_cast<u32>(rr.below(40)) : static_cast<u32>(rr.next());
        const u32 clamp = rr.chance(50) ? 31 : rr.below(32), segment = rr.chance(40) ? 0 : rr.below(32);
        l.r[6] = clamp | (segment << 8) | (rr.chance(30) ? static_cast<u32>(rr.next()) & 0xFFFFE0E0u : 0);
    };
    return p;
}

Program vote_program(Rng& r) {
    Program p;
    const u32 mode = r.below(3);
    static const char* names[] = {"VOTE.ALL", "VOTE.ANY", "VOTE.EQ"};
    p.name = names[mode];
    const u32 source = r.below(7);
    p.words.push_back({K::Vote, enc(MxOp::VOTE) | (r.chance(80) ? 12u : 255u) | (u64{source} << 39) | (u64{r.below(2)} << 42) | (u64{r.below(8)} << 45) | (u64{mode} << 48) | (u64{7} << 16)});
    const u32 bias = r.below(4);  // all true, all false, mixed
    p.init = [=](Rng& rr, u32, u32, Lane& l, const Global&) {
        if (bias == 0) for (bool& v : l.p) v = rr.chance(97);
        else if (bias == 1) for (bool& v : l.p) v = rr.chance(3);
    };
    return p;
}

Program fswz_program(Rng& r) {
    Program p;
    p.name = "FSWZADD";
    p.floats = true;
    p.float_mask = 1u << 12;
    p.words.push_back({K::Fswz, enc(MxOp::FSWZADD) | 12 | (u64{4} << 8) | (u64{5} << 20) | (r.bits(8) << 28) | (u64{7} << 16)});
    return p;
}

// The quad's derivatives as the compiler writes them (and the game's one stage with FSWZADD): the neighbour's value by SHFL.BFLY, then FSWZADD with the mask 0x99 (across) or 0xa5 (down).
// The model is the derivative itself, right minus left and lower minus upper in every lane of the quad, and not a reading of the two-bit codes.
Program quad_derivative(Rng&) {
    Program p;
    p.name = "SHFL and FSWZADD (derivative)";
    p.floats = true;
    p.float_mask = (1u << 13) | (1u << 15);
    auto neighbour = [](u32 rd, u32 distance) {
        return Word{K::Shfl, enc(MxOp::SHFL) | rd | (u64{4} << 8) | (u64{distance} << 20) | (u64{1} << 28) | (u64{1} << 29) | (u64{3} << 30) | (u64{31} << 34) | (u64{7} << 48) | (u64{7} << 16)};
    };
    auto combine = [](u32 rd, u32 ra, u32 mask) { return Word{K::Fswz, enc(MxOp::FSWZADD) | rd | (u64{ra} << 8) | (u64{4} << 20) | (u64{mask} << 28) | (u64{7} << 16)}; };
    p.words = {neighbour(12, 1), combine(13, 12, 0x99), neighbour(14, 2), combine(15, 14, 0xA5)};
    p.init = [](Rng& rr, u32, u32, Lane& l, const Global&) { l.r[4] = std::bit_cast<u32>(static_cast<float>(rr.below(2048)) - 1024.0f); };
    p.model = [](Group& g, Global&, bool) {
        float v[kLanes];
        for (u32 i = 0; i < kLanes; ++i) v[i] = std::bit_cast<float>(g.lane[i].r[4]);
        for (u32 i = 0; i < kLanes; ++i) {
            u32* r = g.lane[i].r;
            r[12] = std::bit_cast<u32>(v[i ^ 1]);
            r[13] = std::bit_cast<u32>(v[i | 1] - v[i & ~1u]);
            r[14] = std::bit_cast<u32>(v[i ^ 2]);
            r[15] = std::bit_cast<u32>(v[i | 2] - v[i & ~2u]);
        }
    };
    return p;
}

// ---- warp operations in divergent code ---------------------------------------------------------------------------------------------------------------------
//
// The model of Maxwell's active mask, for the programs below: an instruction is run by the lanes that are active and whose guard holds; a branch splits the active lanes into
// those that take it and those that do not, and they are one set again where the paths meet; an EXIT with a guard removes the lanes whose guard holds for good. VOTE is then the
// vote of the lanes that run it (the ballot has a bit for each running lane whose source predicate holds, ALL means all of the running lanes, ANY one of them, EQ that they agree) and
// only they get its results; SHFL gives a running lane the register of its source lane, which is open (not compared) where the source is not running; FSWZADD is lane-local.

// The offset of the k-th instruction of a program: groups of three after a scheduling word, as in real code (a branch target on a scheduling slot is read as the group's first).
u32 inst_offset(u32 k) { return 32 * (k / 3) + 8 * (k % 3 + 1); }

// A guard on the predicate `pred` or its negation, or the always-true predicate (when the dice say so).
// True when the module is rejected (with the message); false when valid or when the validator is not available.
bool spirv_available_and_invalid(const std::vector<u32>& words, std::string& message, bool& available) {
    const bool valid = spirv_validate(words, message, available);
    return available && !valid;
}
u64 pick_guard(Rng& r, u32 percent, u32 pred) {
    if (!r.chance(percent)) return u64{7} << 16;
    return (u64{pred} << 16) | (r.bits(1) << 19);
}
Word bra_word(u32 from, u32 to, u32 pred, bool negate) {
    const s32 imm = static_cast<s32>(inst_offset(to)) - static_cast<s32>(inst_offset(from) + 8);
    return {K::Bra, enc(MxOp::BRA) | (u64{static_cast<u32>(imm) & 0xFFFFFF} << 20) | (u64{pred} << 16) | (u64{negate ? 1u : 0u} << 19) | 0xF};
}
Word exit_word(u32 pred) { return {K::Exit, enc(MxOp::EXIT) | (u64{pred} << 16) | 0xF}; }

// the warp operations: each writes R(12 + slot) and P(3 + slot)
Word vote_word(Rng& r, u32 slot, u64 guard) {
    const u32 mode = r.below(3), source = r.chance(15) ? 7 : 2 + r.below(4);
    return {K::Vote, enc(MxOp::VOTE) | (12 + slot) | (u64{source} << 39) | (u64{r.below(2)} << 42) | (u64{3 + slot} << 45) | (u64{mode} << 48) | guard};
}
Word shfl_word(Rng& r, u32 slot, u64 guard) {
    u64 w = enc(MxOp::SHFL) | (12 + slot) | (u64{4} << 8) | (u64{r.below(4)} << 30) | (u64{3 + slot} << 48) | guard;
    if (r.chance(40)) w |= (u64{1} << 28) | (r.bits(5) << 20);
    else w |= u64{5} << 20;
    if (r.chance(40)) w |= (u64{1} << 29) | (r.bits(13) << 34);
    else w |= u64{6} << 39;
    return {K::Shfl, w};
}
Word fswz_word(Rng& r, u32 slot, u64 guard) { return {K::Fswz, enc(MxOp::FSWZADD) | (12 + slot) | (u64{4} << 8) | (u64{5} << 20) | (r.bits(8) << 28) | guard}; }
Word warp_word(Rng& r, u32 slot, u64 guard) {
    const u32 pick = r.below(10);
    return pick < 4 ? vote_word(r, slot, guard) : (pick < 8 ? shfl_word(r, slot, guard) : fswz_word(r, slot, guard));
}

u32 mask_of(const Group& g, u32 pred) {
    u32 m = 0;
    for (u32 i = 0; i < kLanes; ++i)
        if (g.lane[i].p[pred]) m |= 1u << i;
    return m;
}

// the inputs of every divergent program: P0 and P1 are the branch conditions (a random subset of the lanes, dense or sparse), R4 the data, R5 and R6 the shuffle operands
void divergent_setup(Program& p, Rng& r) {
    p.divergent = true;
    bool fswz = false;
    for (const Word& word : p.words) {
        if (word.kind != K::Fswz) continue;
        fswz = true;
        p.float_mask |= 1u << (static_cast<u32>(word.bits) & 0xFF);  // the destination register of the instruction
    }
    p.floats = fswz;
    static const u32 densities[] = {10, 30, 50, 70, 90};
    const u32 density0 = densities[r.below(5)], density1 = densities[r.below(5)];
    p.init = [=](Rng& rr, u32, u32, Lane& l, const Global&) {
        l.p[0] = rr.chance(density0);
        l.p[1] = rr.chance(density1);
        l.r[5] = rr.chance(70) ? static_cast<u32>(rr.below(40)) : static_cast<u32>(rr.next());
        const u32 clamp = rr.chance(50) ? 31 : rr.below(32), segment = rr.chance(40) ? 0 : rr.below(32);
        l.r[6] = clamp | (segment << 8) | (rr.chance(30) ? static_cast<u32>(rr.next()) & 0xFFFFE0E0u : 0);
        if (fswz) {  // normal floats (R5 is also the shuffle's lane operand: its low bits are the mantissa's): the flush alternative of the device is not what these programs are about
            if ((l.r[4] & 0x7F800000u) == 0) l.r[4] |= 0x3F800000u;
            l.r[5] = (l.r[5] & 0x807FFFFFu) | 0x3F800000u;
        }
    };
}

Program divergent_guarded(Rng& r) {
    Program p;
    p.name = "warp operations under a guard";
    p.words = {warp_word(r, 0, pick_guard(r, 100, 1)), warp_word(r, 1, u64{7} << 16), warp_word(r, 2, pick_guard(r, 50, 1))};
    divergent_setup(p, r);
    return p;
}

Program divergent_if(Rng& r) {
    Program p;
    p.name = "warp operations after a branch";
    p.words = {bra_word(0, 2, 0, false), warp_word(r, 0, pick_guard(r, 40, 2)), warp_word(r, 1, u64{7} << 16)};
    divergent_setup(p, r);
    const std::vector<Word> w = p.words;
    p.model = [w](Group& g, Global& world, bool flush) {
        const u32 taken = mask_of(g, 0);
        g.active = ~taken;
        exec(w[1], g, world, flush);
        g.active = 0xFFFFFFFFu;  // the lanes meet again where the paths do
        exec(w[2], g, world, flush);
    };
    return p;
}

Program divergent_if_else(Rng& r) {
    Program p;
    p.name = "warp operations in both arms of a branch";
    p.words = {bra_word(0, 3, 0, false), warp_word(r, 0, pick_guard(r, 40, 2)), bra_word(2, 4, 7, false), warp_word(r, 1, pick_guard(r, 40, 2)), warp_word(r, 2, u64{7} << 16)};
    divergent_setup(p, r);
    const std::vector<Word> w = p.words;
    p.model = [w](Group& g, Global& world, bool flush) {
        const u32 taken = mask_of(g, 0);
        g.active = ~taken;
        exec(w[1], g, world, flush);
        g.active = taken;
        exec(w[3], g, world, flush);
        g.active = 0xFFFFFFFFu;
        exec(w[4], g, world, flush);
    };
    return p;
}

Program divergent_exit(Rng& r) {
    Program p;
    p.name = "warp operations after an early exit";
    p.words = {exit_word(0), warp_word(r, 0, pick_guard(r, 40, 2)), warp_word(r, 1, u64{7} << 16)};
    divergent_setup(p, r);
    const std::vector<Word> w = p.words;
    p.model = [w](Group& g, Global& world, bool flush) {
        g.active = ~mask_of(g, 0);  // the lanes with P0 are gone for good
        exec(w[1], g, world, flush);
        exec(w[2], g, world, flush);
    };
    return p;
}

Program divergent_nested(Rng& r) {
    Program p;
    p.name = "warp operations in nested branches";
    p.words = {bra_word(0, 4, 0, false), bra_word(1, 3, 1, false), warp_word(r, 0, u64{7} << 16), warp_word(r, 1, pick_guard(r, 30, 2)), warp_word(r, 2, u64{7} << 16)};
    divergent_setup(p, r);
    const std::vector<Word> w = p.words;
    p.model = [w](Group& g, Global& world, bool flush) {
        const u32 outer = mask_of(g, 0), outside = ~outer;
        const u32 inner = outside & mask_of(g, 1);
        g.active = outside & ~inner;
        exec(w[2], g, world, flush);
        g.active = outside;
        exec(w[3], g, world, flush);
        g.active = 0xFFFFFFFFu;
        exec(w[4], g, world, flush);
    };
    return p;
}

// ---- the comparison --------------------------------------------------------------------------------------------------------------------------------------

bool float_equal(u32 gpu, u32 ref) {
    if (gpu == ref) return true;
    const float g = std::bit_cast<float>(gpu), x = std::bit_cast<float>(ref);
    if (std::isnan(g) && std::isnan(x)) return true;
    if ((gpu & 0x7FFFFFFFu) == 0 && (ref & 0x7FFFFFFFu) == 0) return true;
    return (gpu & 0x7F800000u) == 0 && (ref & 0x7F800000u) == 0;  // both denormal or zero: the device flushes them
}

}  // namespace

int command_shader_check_mem(const InstallPaths&, const ShaderOptions& options, JsonWriter& result) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    CheckGpu gpu;
    Rng rng(0x3E3C0DE);
    CheckGpu::Buffer buffer = gpu.make_buffer(u64{1} << 20);
    struct Tally {
        u64 modules = 0, cases = 0, mismatches = 0, declined = 0, refused = 0, device_flush_only = 0;
        std::string example;
        std::vector<std::string> more;  // the first mismatches of a divergent program, in detail
        std::string validation;         // the SPIR-V validator's message for the first of its modules that it rejects
    };
    std::map<std::string, Tally> by_program;
    u64 total_cases = 0, total_mismatches = 0, total_declined = 0, total_refused = 0, total_flush_only = 0, total_invalid = 0;
    // (The overlap programs come last: the programs before them draw the same random cases as before M4e, whatever is added; see the note in the M4e report on the divergent programs.)
    const std::function<Program(Rng&)> makers[] = {shared_roundtrip, local_roundtrip, global_roundtrip, atoms_distinct, atoms_shared, s2r_program, shfl_program, vote_program, fswz_program,
                                                       divergent_guarded, divergent_if, divergent_if_else, divergent_exit, divergent_nested, global_overlap, shared_overlap, local_overlap, constant_overlap, quad_derivative};
    for (const auto& make : makers) {
        for (u32 module = 0; module < kModules; ++module) {
            Program program = make(rng);
            // the name of a template that varies by module (S2R, SHFL, the atomic operations) is the family's: strip the parenthesis for the key
            const std::string family = program.name.substr(0, program.name.find(" ("));
            if (!options.only.empty() && family.find(options.only) == std::string::npos) continue;
            // A program with branches or guards around warp operations is run in the four forms of the translator (structured or dispatcher, with and without the request for maximal
            // reconvergence, when the device has it) over the same inputs; every other program once. The body below runs once per form (it is not indented for it).
            const u64 module_seed = rng.next();
            struct Variant {
                const char* suffix;
                bool dispatcher, reconverge, lockstep;
            };
            static const Variant plain[] = {{"", false, false, true}};
            // the dispatcher normally holds the lanes together (lockstep, which makes the module ask for maximal reconvergence); the last form is the plain switch, to show what it does
            static const Variant forms[] = {{" [structured]", false, false, true}, {" [structured, maximal reconvergence]", false, true, true}, {" [dispatcher]", true, false, true},
                                            {" [dispatcher, lanes not held together]", true, true, false}};
            const std::span<const Variant> variants = program.divergent ? std::span<const Variant>(forms) : std::span<const Variant>(plain);
            for (const Variant& variant : variants) {
            if (variant.reconverge && !vk().maximal_reconvergence) continue;
            Rng wr(module_seed);
            const std::string key = family + variant.suffix;
            Tally& tally = by_program[key];
            ++tally.modules;
            ShaderStage stage;
            stage.kind = ShaderKind::Compute;
            for (u32 k = 0; k < program.words.size(); ++k) stage.code.insts.push_back(mx_decode(program.words[k].bits, inst_offset(k)));
            stage.code.insts.push_back(mx_decode(0xE30000000007000Full, inst_offset(static_cast<u32>(program.words.size()))));
            TranslateOptions topt;
            topt.alu_test = true;
            topt.test_register_count = kRegs;
            topt.force_dispatcher = variant.dispatcher;
            topt.maximal_reconvergence = variant.reconverge;
            topt.dispatcher_lockstep = variant.lockstep;
            topt.sequential_writes = options.legacy_writes;  // the translation before M4e: the overlap programs fail (they stay inside the test buffer, so they cannot fault)
            const TranslateResult tr = translate_shader(stage, topt);
            if (!tr.ok) {
                ++tally.declined;
                ++total_declined;
                if (tally.example.empty()) tally.example = "the translator declined: " + (tr.iface.unsupported.empty() ? tr.error : tr.iface.unsupported[0].what);
                continue;
            }
            if (program.divergent) {  // the module as the validator sees it (a check module was not validated before M4f): the first message of each form is in the report
                std::string message;
                bool available = false;
                if (spirv_available_and_invalid(tr.spirv, message, available)) {
                    ++total_invalid;
                    if (tally.validation.empty()) tally.validation = message;
                }
            }
            if (program.divergent && !variant.dispatcher && tr.iface.tier == FlowTier::Dispatcher) {  // the structured form must be the structurizer's
                ++tally.declined;
                ++total_declined;
                if (tally.example.empty()) tally.example = "the structurizer did not take the program: " + tr.iface.tier_reason;
                continue;
            }
            // the world: random contents of the buffer, the lanes' registers
            Global global;
            global.base = buffer.address;
            global.words.resize(buffer.size / 4);
            for (u32& v : global.words) v = static_cast<u32>(wr.next());
            if (program.prepare) program.prepare(wr, global);
            std::memcpy(buffer.mapped, global.words.data(), buffer.size);
            std::memcpy(gpu.bank_words(kLdcBank), global.bank, sizeof global.bank);
            vmaFlushAllocation(vk().vma, buffer.allocation, 0, VK_WHOLE_SIZE);
            std::vector<Group> groups(kGroups);
            u32* mapped = gpu.test_words();
            for (u32 gi = 0; gi < kGroups; ++gi) {
                groups[gi].id = gi;
                for (u32 li = 0; li < kLanes; ++li) {
                    Lane& l = groups[gi].lane[li];
                    randomize(wr, l, program.floats);
                    if (program.init) program.init(wr, gi, li, l, global);
                    u32* at = mapped + u64{gi * kLanes + li} * kStride;
                    for (u32 i = 0; i < kRegs; ++i) at[i] = l.r[i];
                    for (u32 i = 0; i < 7; ++i) at[kRegs + i] = l.p[i];
                    for (u32 i = 0; i < 4; ++i) at[kRegs + 7 + i] = l.cc[i];
                }
            }
            std::string error;
            if (!gpu.run(tr.spirv, kGroups, error)) {
                ++tally.refused;
                ++total_refused;
                if (tally.example.empty()) tally.example = error;
                continue;
            }
            vmaInvalidateAllocation(vk().vma, buffer.allocation, 0, VK_WHOLE_SIZE);
            // the evaluator (twice for the float programs: Maxwell's semantics, and the device's flush-everywhere ones), then the comparison
            std::vector<Group> original;
            if (program.divergent) original = groups;  // the inputs, for the detailed reports of the divergent programs
            std::vector<Group> flush_groups;
            if (program.floats) flush_groups = groups;
            auto evaluate = [&](Group& g, Global& world, bool flush) {
                if (program.model) program.model(g, world, flush);
                else
                    for (const Word& w : program.words) exec(w, g, world, flush);
            };
            for (Group& g : groups) evaluate(g, global, false);
            if (program.floats) {
                Global scratch = global;
                for (Group& g : flush_groups) evaluate(g, scratch, true);
            }
            for (u32 gi = 0; gi < kGroups; ++gi) {
                for (u32 li = 0; li < kLanes; ++li) {
                    const u32* at = mapped + u64{gi * kLanes + li} * kStride;
                    ++tally.cases;
                    ++total_cases;
                    auto difference = [&](const Lane& want) -> std::string {
                        for (u32 i = 0; i < kRegs; ++i) {
                            if (i == program.ignore_reg || ((want.unknown >> i) & 1)) continue;
                            const bool ok = ((program.float_mask >> i) & 1) ? float_equal(at[i], want.r[i]) : at[i] == want.r[i];
                            if (!ok) return std::format("R{}: gpu 0x{:08x}, expected 0x{:08x}", i, at[i], want.r[i]);
                        }
                        for (u32 i = 0; i < 7; ++i)
                            if ((at[kRegs + i] != 0) != want.p[i]) return std::format("P{}: gpu {}, expected {}", i, at[kRegs + i] != 0, want.p[i]);
                        for (u32 i = 0; i < 4; ++i)
                            if ((at[kRegs + 7 + i] != 0) != want.cc[i]) return std::format("flag {}: gpu {}, expected {}", "ZSCO"[i], at[kRegs + 7 + i] != 0, want.cc[i]);
                        return {};
                    };
                    const Lane& want = groups[gi].lane[li];
                    const std::string why = difference(want);
                    if (why.empty()) continue;
                    if (program.floats && difference(flush_groups[gi].lane[li]).empty()) {
                        ++tally.device_flush_only;
                        ++total_flush_only;
                        continue;
                    }
                    ++tally.mismatches;
                    ++total_mismatches;
                    if (program.divergent && tally.more.size() < 16) {  // more cases for the divergent programs: the lane, the inputs' predicates and every word
                        std::string words;
                        for (const Word& w : program.words) words += std::format(" {:016x}", w.bits);
                        tally.more.push_back(std::format("module {} group {} lane {}: {}; input P0 {} P1 {} P2 {}; words{}", module, gi, li, why, original[gi].lane[li].p[0], original[gi].lane[li].p[1], original[gi].lane[li].p[2], words));
                    }
                    if (tally.example.empty())
                        tally.example = std::format("{}: group {} lane {}: {}; words {:016x} {:016x}; R4 {:08x} R5 {:08x} R6 {:08x}", program.name, gi, li, why, program.words[0].bits, program.words.size() > 1 ? program.words[1].bits : 0, want.r[4], want.r[5], want.r[6]);
                }
            }
            if (program.compare_global) {
                ++tally.cases;
                ++total_cases;
                const u32* gpu_words = static_cast<const u32*>(buffer.mapped);
                for (size_t i = 0; i < global.words.size(); ++i) {
                    if (gpu_words[i] == global.words[i]) continue;
                    ++tally.mismatches;
                    ++total_mismatches;
                    if (tally.example.empty()) tally.example = std::format("{}: global word {}: gpu 0x{:08x}, expected 0x{:08x}", program.name, i, gpu_words[i], global.words[i]);
                    break;
                }
            }
            }  // the forms
        }
    }
    gpu.destroy(buffer);
    // The form "lanes not held together" (the dispatcher's plain switch) is run to show what it does to a merge block; it is not what the translator makes, and its differences from
    // Maxwell's model are reported apart and do not fail the check.
    u64 shown_differences = 0;
    for (const auto& [name, t] : by_program)
        if (name.find("lanes not held together") != std::string::npos) shown_differences += t.mismatches;
    total_mismatches -= shown_differences;
    const bool ok = total_cases != 0 && total_mismatches == 0 && total_declined == 0 && total_refused == 0 && total_invalid == 0;
    result.field("mode", "check_mem").field("ok", ok);
    result.field("programs", by_program.size()).field("cases_compared", total_cases).field("mismatching_cases", total_mismatches).field("modules_the_translator_declined", total_declined).field("modules_the_driver_refused", total_refused).field("modules_the_validator_rejected", total_invalid);
    result.field("cases_that_differ_in_the_form_that_does_not_hold_the_lanes_together", shown_differences);
    result.field("device_offers_maximal_reconvergence", vk().maximal_reconvergence).field("device_offers_subgroup_uniform_control_flow", vk().subgroup_uniform_control_flow);
    result.field("cases_matching_only_the_device_flush_behaviour", total_flush_only);
    result.field("seconds", std::chrono::duration<double>(Clock::now() - started).count());
    result.key("programs_detail").begin_array();
    for (const auto& [name, t] : by_program) {
        result.begin_object().field("program", name).field("modules", t.modules).field("cases", t.cases).field("mismatches", t.mismatches).field("declined", t.declined).field("refused", t.refused).field("device_flush_only", t.device_flush_only);
        if (!t.example.empty()) result.field("first_problem", t.example);
        if (!t.validation.empty()) result.field("spirv_validator_rejects", t.validation);
        if (!t.more.empty()) {
            result.key("more_problems").begin_array();
            for (const std::string& m : t.more) result.value(m);
            result.end_array();
        }
        result.end_object();
    }
    result.end_array();
    std::println(stderr, "shader check-mem: {} programs, {} cases, {} mismatches, {} modules declined, {} refused by the driver, {} rejected by the validator", by_program.size(), total_cases, total_mismatches, total_declined, total_refused, total_invalid);
    return ok ? 0 : 1;
}

}  // namespace ttyd
