#include "cpu/cpu_command.h"
#include "guest_config.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <print>
#include <thread>

#include "common/aes.h"
#include "common/memory.h"
#include "common/sha256.h"
#include "cpu/arena.h"
#include "cpu/cpu_cases.h"
#include "cpu/cpu_checks.h"
#include "cpu/dispatch.h"
#include "cpu/fp_estimate.h"
#include "cpu/guest.h"
#include "cpu/stop.h"
#include "cpu/report_watchdog.h"

namespace ttyd {

#ifndef TTYD_HAVE_GUEST

int command_cpu(const InstallPaths&, const CpuOptions&, JsonWriter& result) {
    result.field("ok", false);
    result.field("error", "the generated code is not part of this build: run ttyd-tool recompile --stage all, then build again");
    return 1;
}

#else

namespace {

u8* host(u64 address) { return reinterpret_cast<u8*>(address); }
void st64(u64 address, u64 value) { std::memcpy(host(address), &value, 8); }

struct FnResult {
    std::string name;
    u64 address = 0;
    u64 cases = 0, mismatches = 0;
    std::vector<std::string> examples;
    bool found = false;
};

constexpr u64 kReturnMarker = 0x5EED5EED5EED5EEDull;
constexpr u64 kStackSize = 0x10'0000;
constexpr u64 kHeapSize = 0x40'0000;

std::string g_partial;  // for the stop hook: the names and counts completed so far

class Smoke {
public:
    explicit Smoke(const GuestTables& tables) : tables_(tables) {
        stack_ = arena_carve(kStackSize + kPageSize);
        arena_protect(stack_, kPageSize, ArenaAccess::None);  // guard page below the stack
        stack_top_ = stack_ + kPageSize + kStackSize;
        const u64 tls = arena_carve(0x1000);
        heap_ = arena_carve(kHeapSize);
        // Two page-edge regions: the last page of each is inaccessible, so an access past the end of a buffer
        // placed against it faults (and a translated routine that reads outside its page is reported).
        edge_[0] = arena_carve(3 * kPageSize);
        edge_[1] = arena_carve(3 * kPageSize);
        for (u64 e : edge_) arena_protect(e + 2 * kPageSize, kPageSize, ArenaAccess::None);
        ctx_ = {};
        ctx_.tpidrro_el0 = tls;
        ctx_.thread_id = 1;
        cpu_thread_init(ctx_);
    }

    const GuestTables& tables() const { return tables_; }
    Rng rng;
    std::vector<FnResult> results;

    u64 symbol(const char* name) const {
        for (size_t i = 0; i < tables_.symbol_count; ++i)
            if (std::strcmp(tables_.symbols[i].name, name) == 0) return tables_.symbols[i].address;
        return 0;
    }

    // Starts the results of one function; null when the module does not export it.
    FnResult* begin(const char* name) {
        results.push_back({});
        FnResult& r = results.back();
        r.name = name;
        r.address = symbol(name);
        r.found = r.address != 0;
        fn_ = r.found ? dispatch_find(r.address) : nullptr;
        if (!fn_) r.found = false;
        current_ = &r;
        update_partial();
        return r.found ? &r : nullptr;
    }

    // Calls the function begun last with integer arguments: the first eight in x0..x7, the rest on the stack
    // (AAPCS64), and returns x0.
    u64 call(std::initializer_list<u64> args) {
        for (auto& r : ctx_.x) r = 0;
        size_t k = 0;
        const size_t on_stack = args.size() > 8 ? args.size() - 8 : 0;
        ctx_.sp = stack_top_ - ((on_stack * 8 + 15) & ~size_t{15});
        for (const u64 a : args) {
            if (k < 8) ctx_.x[k] = a;
            else st64(ctx_.sp + (k - 8) * 8, a);
            ++k;
        }
        ctx_.x[30] = kReturnMarker;
        run_with_context(fn_, ctx_);
        return ctx_.x[0];
    }
    // Calls another exported function by name (the function begun last stays current).
    u64 call_named(const char* name, std::initializer_list<u64> args) {
        const GuestFn saved = fn_;
        fn_ = dispatch_find(symbol(name));
        if (!fn_) fail("cpu --smoke: {} is not exported by the translated modules", name);
        const u64 result = call(args);
        fn_ = saved;
        return result;
    }
    // Calls with floating-point arguments in v0, v1 (doubles or floats as raw bits), returns v0's low bits.
    u64 call_fp(u64 a_bits, u64 b_bits) {
        for (auto& r : ctx_.x) r = 0;
        ctx_.v[0] = V128{a_bits, 0};
        ctx_.v[1] = V128{b_bits, 0};
        ctx_.x[30] = kReturnMarker;
        ctx_.sp = stack_top_;
        run_with_context(fn_, ctx_);
        return ctx_.v[0][0];
    }
    u64 call_int_fp(u64 x0) {
        for (auto& r : ctx_.x) r = 0;
        ctx_.x[0] = x0;
        ctx_.x[30] = kReturnMarker;
        ctx_.sp = stack_top_;
        run_with_context(fn_, ctx_);
        return ctx_.x[0];
    }

    void check(bool ok, const std::string& what) {
        ++current_->cases;
        if (ok) return;
        ++current_->mismatches;
        if (current_->examples.size() < 5) current_->examples.push_back(what);
    }

    u64 heap() const { return heap_; }
    // The end of the readable part of page-edge region `i`: a buffer ending here has the guard page right behind it.
    u64 edge_end(int i) const { return edge_[i] + 2 * kPageSize; }

    void update_partial() {
        g_partial.clear();
        for (const FnResult& r : results) g_partial += std::format("{}:{}/{} ", r.name, r.cases, r.mismatches);
    }

private:
    const GuestTables& tables_;
    u64 stack_ = 0, stack_top_ = 0, heap_ = 0;
    u64 edge_[2] = {0, 0};
    Context ctx_{};
    GuestFn fn_ = nullptr;
    FnResult* current_ = nullptr;
};

int sign_of(int v) { return v < 0 ? -1 : v > 0 ? 1 : 0; }
std::string hex(u64 v) { return std::format("0x{:x}", v); }

// Fills [p, p+n) with random bytes that are never zero.
void fill_text(Rng& rng, u8* p, size_t n, bool high) {
    for (size_t i = 0; i < n; ++i) {
        u8 b = rng.byte();
        if (!high) b &= 0x7F;
        if (b == 0) b = 'a' + static_cast<u8>(rng.below(26));
        p[i] = b;
    }
}

// A string of length `len` (random text, then a terminator) placed at `where` with the given placement.
u64 place(Smoke& s, int region, u32 mode, size_t len, size_t extra_after = 0) {
    // mode 0: in the heap at a random alignment; mode 1: the last byte of the readable page edge is the terminator
    // (plus `extra_after` bytes before the end); mode 2: aligned to 16 with the terminator on a 16-byte boundary.
    const size_t total = len + 1 + extra_after;
    if (mode == 1) return s.edge_end(region) - total;
    const u64 base = s.heap() + static_cast<u64>(region) * 0x8'0000;
    if (mode == 2) return (base + 0x100 + 15) & ~u64{15};
    return base + 0x100 + s.rng.below(64);
}

// ---- tests ---------------------------------------------------------------------------------------------------------------

void test_strlen(Smoke& s, const char* name = "strlen") {
    if (!s.begin(name)) return;
    for (size_t len = 0; len <= 300; ++len)
        for (u32 mode = 0; mode < 3; ++mode)
            for (u32 rep = 0; rep < (mode == 0 ? 4u : 1u); ++rep) {
                const u64 p = place(s, 0, mode, len);
                u8* h = host(p);
                fill_text(s.rng, h, len, rep & 1);
                h[len] = 0;
                if (mode != 1)
                    for (size_t k = 1; k < 24; ++k) h[len + k] = (s.rng.below(3) == 0) ? 0 : s.rng.byte();  // junk and zeros after the terminator
                const u64 got = s.call({p});
                const u64 want = std::strlen(reinterpret_cast<char*>(h));
                s.check(got == want, std::format("{}(len {} mode {}) = {} want {}", name, len, mode, got, want));
            }
}

void test_strnlen(Smoke& s, const char* name = "strnlen") {
    if (!s.begin(name)) return;
    for (size_t len = 0; len <= 300; len += (len < 40 ? 1 : 3))
        for (u32 mode = 0; mode < 3; ++mode) {
            const size_t ns[] = {0, 1, 15, 16, 17, 31, 32, 33, len > 0 ? len - 1 : 0, len, len + 1, len + 17, s.rng.below(320)};
            for (const size_t n : ns) {
                // For the page-edge placement the buffer is [len + 1 terminated]; n may exceed it only past the terminator.
                const u64 p = place(s, 0, mode, len);
                u8* h = host(p);
                fill_text(s.rng, h, len, true);
                h[len] = 0;
                if (mode != 1) for (size_t k = 1; k < 40; ++k) h[len + k] = s.rng.byte();
                const u64 got = s.call({p, n});
                const u64 want = ::strnlen(reinterpret_cast<char*>(h), n);
                s.check(got == want, std::format("{}(len {} n {} mode {}) = {} want {}", name, len, n, mode, got, want));
            }
        }
}

void two_strings(Smoke& s, size_t len_a, size_t len_b, size_t prefix, bool differ, u32 mode, u64& pa, u64& pb) {
    pa = place(s, 0, mode, len_a);
    pb = place(s, 1, mode, len_b);
    if (mode == 0) pb += 0x1000 * 0 + s.rng.below(16);
    u8 *a = host(pa), *b = host(pb);
    fill_text(s.rng, a, len_a, true);
    a[len_a] = 0;
    const size_t common = std::min({prefix, len_a, len_b});
    std::memcpy(b, a, common);
    if (len_b > common) fill_text(s.rng, b + common, len_b - common, true);
    if (differ && common < len_a && common < len_b && b[common] == a[common]) b[common] = static_cast<u8>(a[common] == 0xFF ? 0xFE : a[common] + 1);
    b[len_b] = 0;
}

void test_strcmp(Smoke& s, bool bounded) {
    if (!s.begin(bounded ? "strncmp" : "strcmp")) return;
    for (size_t len = 0; len <= 300; len += (len < 40 ? 1 : 2))
        for (u32 mode = 0; mode < 3; ++mode)
            for (u32 rep = 0; rep < 3; ++rep) {
                const size_t len_a = len, len_b = rep == 2 ? len + s.rng.below(8) : len;
                const size_t prefix = rep == 0 ? len : s.rng.below(static_cast<u32>(len + 1));
                u64 pa, pb;
                two_strings(s, len_a, len_b, prefix, rep != 0, mode, pa, pb);
                const size_t n = bounded ? s.rng.below(static_cast<u32>(len + 20)) : 0;
                const u64 got = bounded ? s.call({pa, pb, n}) : s.call({pa, pb});
                const int want = bounded ? ::strncmp(reinterpret_cast<char*>(host(pa)), reinterpret_cast<char*>(host(pb)), n) : ::strcmp(reinterpret_cast<char*>(host(pa)), reinterpret_cast<char*>(host(pb)));
                s.check(sign_of(static_cast<int>(static_cast<u32>(got))) == sign_of(want),
                        std::format("{}(len {} {} prefix {} n {} mode {}) = {} want sign {}", s.results.back().name, len_a, len_b, prefix, n, mode, static_cast<int>(static_cast<u32>(got)), sign_of(want)));
            }
}

void test_strchr(Smoke& s, bool reverse, const char* name = nullptr) {
    if (!s.begin(name ? name : reverse ? "strrchr" : "strchr")) return;
    for (size_t len = 0; len <= 300; len += (len < 40 ? 1 : 3))
        for (u32 mode = 0; mode < 3; ++mode)
            for (u32 rep = 0; rep < (name ? 3u : 4u); ++rep) {  // the SDK's own strchr_simd does not reduce its character argument to a byte
                const u64 p = place(s, 0, mode, len);
                u8* h = host(p);
                fill_text(s.rng, h, len, true);
                h[len] = 0;
                int ch;
                switch (rep) {
                    case 0: ch = len ? h[s.rng.below(static_cast<u32>(len))] : 'x'; break;  // present
                    case 1: ch = 0; break;                                                  // the terminator
                    case 2: ch = static_cast<int>(s.rng.below(256)); break;                  // anything
                    default: ch = 0x100 + static_cast<int>(s.rng.below(256)); break;        // only the low byte counts
                }
                const u64 got = s.call({p, static_cast<u64>(ch)});
                const char* want = reverse ? ::strrchr(reinterpret_cast<char*>(h), ch) : ::strchr(reinterpret_cast<char*>(h), ch);
                const u64 want_ptr = want ? reinterpret_cast<u64>(want) : 0;
                s.check(got == want_ptr, std::format("{}(len {} ch {} mode {}) = {} want {}", s.results.back().name, len, ch, mode, hex(got - p), want ? hex(want_ptr - p) : "null"));
            }
}

void test_memchr(Smoke& s, const char* name = "memchr", bool reverse = false) {
    if (!s.begin(name)) return;
    for (size_t len = 0; len <= 300; len += (len < 40 ? 1 : 3))
        for (u32 mode = 0; mode < 3; ++mode)
            for (u32 rep = 0; rep < 4; ++rep) {
                // A buffer of exactly `len` bytes (zeros allowed inside), against the page edge for mode 1.
                const u64 p = mode == 1 ? s.edge_end(0) - len : place(s, 0, mode, len);
                u8* h = host(p);
                for (size_t k = 0; k < len; ++k) h[k] = s.rng.below(5) == 0 ? 0 : s.rng.byte();
                const int ch = rep == 0 && len ? h[s.rng.below(static_cast<u32>(len))] : rep == 1 ? 0 : static_cast<int>(s.rng.below(256)) + (rep == 3 ? 0x100 : 0);
                const u64 got = s.call({p, static_cast<u64>(ch), len});
                const void* want = nullptr;
                if (reverse) {
                    for (size_t k = len; k-- > 0;)
                        if (h[k] == (ch & 0xFF)) {
                            want = h + k;
                            break;
                        }
                } else {
                    want = std::memchr(h, ch & 0xFF, len);
                }
                const u64 want_ptr = want ? reinterpret_cast<u64>(want) : 0;
                s.check(got == want_ptr, std::format("{}(n {} ch {} mode {}) = {} want {}", s.results.back().name, len, ch, mode, hex(got - p), want ? hex(want_ptr - p) : "null"));
            }
}

void test_memcmp(Smoke& s, const char* name = "memcmp") {
    if (!s.begin(name)) return;
    for (size_t len = 0; len <= 300; len += (len < 48 ? 1 : 3))
        for (u32 mode = 0; mode < 3; ++mode)
            for (u32 rep = 0; rep < 3; ++rep) {
                const u64 pa = mode == 1 ? s.edge_end(0) - len : place(s, 0, mode, len), pb = mode == 1 ? s.edge_end(1) - len : place(s, 1, mode, len);
                u8 *a = host(pa), *b = host(pb);
                for (size_t k = 0; k < len; ++k) a[k] = s.rng.byte();
                std::memcpy(b, a, len);
                if (rep != 0 && len) {
                    const size_t at = rep == 1 ? s.rng.below(static_cast<u32>(len)) : len - 1;
                    b[at] = static_cast<u8>(b[at] ^ (1u << s.rng.below(8)));
                }
                const u64 got = s.call({pa, pb, len});
                const int want = std::memcmp(a, b, len);
                s.check(sign_of(static_cast<int>(static_cast<u32>(got))) == sign_of(want), std::format("{}(n {} rep {} mode {}) = {} want sign {}", name, len, rep, mode, static_cast<int>(static_cast<u32>(got)), sign_of(want)));
            }
}

// Runs a copy-like routine against a host model on a shadow copy of the destination region, with canaries around it.
void test_copy(Smoke& s, const char* name, bool overlap) {
    if (!s.begin(name)) return;
    const size_t sizes[] = {0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 96, 127, 128, 129, 255, 256, 257, 300, 512, 1000, 1023, 1024, 1025, 4095, 4096, 4097, 5000, 9000};
    for (size_t n = 0; n <= 300; ++n)
        for (u32 rep = 0; rep < 3; ++rep) {
            const size_t len = n;
            const u64 base = s.heap() + 0x1000;
            const u32 da = s.rng.below(32), sa = s.rng.below(32);
            u64 dst = base + 0x400 + da, src = (overlap ? base + 0x400 : base + 0x8000) + sa;
            if (overlap) {
                const s32 delta = static_cast<s32>(s.rng.below(130)) - 65;
                src = static_cast<u64>(static_cast<s64>(dst) + delta);
            }
            const size_t span = 0x1000;
            u8* region = host(base);
            for (size_t k = 0; k < 0x10000; k += 8) { const u64 r = s.rng.next(); std::memcpy(region + k, &r, 8); }
            if (rep == 2 && len) {  // page-edge source: the source ends at the last readable byte
                src = s.edge_end(1) - len;
                for (size_t k = 0; k < len; ++k) host(src)[k] = s.rng.byte();
            }
            // Shadow of the destination area and the source (host copy of what the guest sees).
            std::vector<u8> shadow(host(dst - 64), host(dst - 64) + len + 128);
            std::vector<u8> source_copy(host(src), host(src) + len);
            if (overlap) std::memmove(shadow.data() + 64, source_copy.data(), len);  // the source is read before it is overwritten
            else std::memcpy(shadow.data() + 64, source_copy.data(), len);
            const u64 got = s.call({dst, src, len});
            const bool same = std::memcmp(shadow.data(), host(dst - 64), len + 128) == 0;
            s.check(got == dst && same, std::format("{}(n {} dst+{} src+{} rep {}) ret {} {}", name, len, da, sa, rep, got == dst ? "ok" : "wrong pointer", same ? "" : "memory differs"));
            (void)span;
        }
    for (const size_t n : sizes) {
        const u64 base = s.heap() + 0x1000;
        const u64 dst = base + 0x400 + s.rng.below(32);
        const u64 src = (overlap ? base + 0x400 + s.rng.below(32) + 17 : base + 0x10000 + s.rng.below(32));
        u8* region = host(base);
        for (size_t k = 0; k < 0x20000; k += 8) { const u64 r = s.rng.next(); std::memcpy(region + k, &r, 8); }
        std::vector<u8> shadow(host(dst - 64), host(dst - 64) + n + 128);
        std::vector<u8> source_copy(host(src), host(src) + n);
        if (overlap) {
            // Overlap through the shadow of the whole region.
            std::vector<u8> all(host(base), host(base) + 0x20000);
            std::memmove(all.data() + (dst - base), all.data() + (src - base), n);
            const u64 got = s.call({dst, src, n});
            s.check(got == dst && std::memcmp(all.data(), region, 0x20000) == 0, std::format("{}(n {}) large overlapping", name, n));
        } else {
            std::memcpy(shadow.data() + 64, source_copy.data(), n);
            const u64 got = s.call({dst, src, n});
            s.check(got == dst && std::memcmp(shadow.data(), host(dst - 64), n + 128) == 0, std::format("{}(n {}) large", name, n));
        }
    }
}

void test_memset(Smoke& s) {
    if (!s.begin("memset")) return;
    for (size_t n = 0; n <= 300 + 16; ++n)
        for (u32 rep = 0; rep < 3; ++rep) {
            const u64 base = s.heap() + 0x1000;
            const u64 dst = rep == 2 ? s.edge_end(0) - n : base + 0x400 + s.rng.below(64);
            const int ch = rep == 0 ? 0 : static_cast<int>(s.rng.below(512));
            u8* lo = host(dst - 32 < base ? base : dst - 32);
            const size_t pad = rep == 2 ? 0 : 32;
            for (size_t k = 0; k < n + pad + 32 && (rep != 2); ++k) lo[k] = s.rng.byte();
            if (rep == 2) for (size_t k = 0; k < n; ++k) host(dst)[k] = s.rng.byte();
            std::vector<u8> shadow(host(dst) - (rep == 2 ? 0 : 32), host(dst) + n + (rep == 2 ? 0 : 32));
            std::memset(shadow.data() + (rep == 2 ? 0 : 32), ch, n);
            const u64 got = s.call({dst, static_cast<u64>(ch), n});
            const bool same = std::memcmp(shadow.data(), host(dst) - (rep == 2 ? 0 : 32), shadow.size()) == 0;
            s.check(got == dst && same, std::format("memset(n {} ch {} rep {}) {}", n, ch, rep, got == dst ? "memory differs" : "wrong pointer"));
        }
    for (const size_t n : {512u, 1000u, 1024u, 4096u, 4097u, 8192u, 20000u}) {
        const u64 dst = s.heap() + 0x1000 + 0x400 + s.rng.below(64);
        const int ch = static_cast<int>(s.rng.below(256));
        std::vector<u8> shadow(host(dst - 32), host(dst - 32) + n + 64);
        std::memset(shadow.data() + 32, ch, n);
        const u64 got = s.call({dst, static_cast<u64>(ch), n});
        s.check(got == dst && std::memcmp(shadow.data(), host(dst - 32), n + 64) == 0, std::format("memset(n {}) large", n));
    }
}

void test_string_ops(Smoke& s) {
    // strcpy, strcat, stpcpy, strncpy, strstr, strspn, strcspn, strpbrk: only those the SDK's libc exports.
    if (s.begin("strcpy")) {
        for (size_t len = 0; len <= 200; ++len) {
            const u64 src = s.heap() + 0x100 + s.rng.below(32), dst = s.heap() + 0x8000 + s.rng.below(32);
            fill_text(s.rng, host(src), len, true);
            host(src)[len] = 0;
            for (size_t k = 0; k < len + 40; ++k) host(dst - 8)[k] = s.rng.byte();
            std::vector<u8> shadow(host(dst - 8), host(dst - 8) + len + 40);
            std::memcpy(shadow.data() + 8, host(src), len + 1);
            const u64 got = s.call({dst, src});
            s.check(got == dst && std::memcmp(shadow.data(), host(dst - 8), len + 40) == 0, std::format("strcpy(len {})", len));
        }
    }
    if (s.begin("strncpy")) {
        for (size_t len = 0; len <= 100; ++len)
            for (const size_t n : {size_t{0}, size_t{1}, len, len + 1, len + 7, size_t{64}}) {
                const u64 src = s.heap() + 0x100 + s.rng.below(32), dst = s.heap() + 0x8000 + s.rng.below(32);
                fill_text(s.rng, host(src), len, true);
                host(src)[len] = 0;
                for (size_t k = 0; k < n + 40; ++k) host(dst - 8)[k] = s.rng.byte();
                std::vector<u8> shadow(host(dst - 8), host(dst - 8) + n + 40);
                ::strncpy(reinterpret_cast<char*>(shadow.data() + 8), reinterpret_cast<char*>(host(src)), n);
                const u64 got = s.call({dst, src, n});
                s.check(got == dst && std::memcmp(shadow.data(), host(dst - 8), n + 40) == 0, std::format("strncpy(len {} n {})", len, n));
            }
    }
    if (s.begin("stpcpy")) {
        for (size_t len = 0; len <= 200; ++len) {
            const u64 src = s.heap() + 0x100 + s.rng.below(32), dst = s.heap() + 0x8000 + s.rng.below(32);
            fill_text(s.rng, host(src), len, true);
            host(src)[len] = 0;
            for (size_t k = 0; k < len + 40; ++k) host(dst - 8)[k] = s.rng.byte();
            std::vector<u8> shadow(host(dst - 8), host(dst - 8) + len + 40);
            std::memcpy(shadow.data() + 8, host(src), len + 1);
            const u64 got = s.call({dst, src});
            s.check(got == dst + len && std::memcmp(shadow.data(), host(dst - 8), len + 40) == 0, std::format("stpcpy(len {})", len));
        }
    }
    if (s.begin("strcat")) {
        for (size_t la = 0; la <= 80; la += 3)
            for (size_t lb = 0; lb <= 80; lb += 5) {
                const u64 src = s.heap() + 0x100 + s.rng.below(32), dst = s.heap() + 0x8000 + s.rng.below(32);
                fill_text(s.rng, host(src), lb, true);
                host(src)[lb] = 0;
                fill_text(s.rng, host(dst), la, true);
                host(dst)[la] = 0;
                for (size_t k = la + 1; k < la + lb + 40; ++k) host(dst)[k] = s.rng.byte();
                std::vector<u8> shadow(host(dst - 8), host(dst - 8) + la + lb + 40);
                ::strcat(reinterpret_cast<char*>(shadow.data() + 8), reinterpret_cast<char*>(host(src)));
                const u64 got = s.call({dst, src});
                s.check(got == dst && std::memcmp(shadow.data(), host(dst - 8), la + lb + 40) == 0, std::format("strcat({}, {})", la, lb));
            }
    }
    if (s.begin("strstr")) {
        for (size_t hay = 0; hay <= 120; hay += 2)
            for (size_t nl = 0; nl <= 12; ++nl) {
                const u64 h = s.heap() + 0x100 + s.rng.below(32), n = s.heap() + 0x8000 + s.rng.below(32);
                for (size_t k = 0; k < hay; ++k) host(h)[k] = 'a' + static_cast<u8>(s.rng.below(3));
                host(h)[hay] = 0;
                for (size_t k = 0; k < nl; ++k) host(n)[k] = 'a' + static_cast<u8>(s.rng.below(3));
                host(n)[nl] = 0;
                const u64 got = s.call({h, n});
                const char* want = ::strstr(reinterpret_cast<char*>(host(h)), reinterpret_cast<char*>(host(n)));
                s.check(got == (want ? reinterpret_cast<u64>(want) : 0), std::format("strstr(hay {} needle {})", hay, nl));
            }
    }
    for (const char* name : {"strspn", "strcspn", "strpbrk"}) {
        if (!s.begin(name)) continue;
        for (size_t len = 0; len <= 100; ++len)
            for (size_t set = 0; set <= 6; ++set) {
                const u64 a = s.heap() + 0x100 + s.rng.below(32), b = s.heap() + 0x8000 + s.rng.below(32);
                for (size_t k = 0; k < len; ++k) host(a)[k] = 'a' + static_cast<u8>(s.rng.below(8));
                host(a)[len] = 0;
                for (size_t k = 0; k < set; ++k) host(b)[k] = 'a' + static_cast<u8>(s.rng.below(10));
                host(b)[set] = 0;
                const u64 got = s.call({a, b});
                const char *ca = reinterpret_cast<char*>(host(a)), *cb = reinterpret_cast<char*>(host(b));
                if (std::strcmp(name, "strspn") == 0) s.check(got == ::strspn(ca, cb), std::format("strspn(len {} set {})", len, set));
                else if (std::strcmp(name, "strcspn") == 0) s.check(got == ::strcspn(ca, cb), std::format("strcspn(len {} set {})", len, set));
                else {
                    const char* w = ::strpbrk(ca, cb);
                    s.check(got == (w ? reinterpret_cast<u64>(w) : 0), std::format("strpbrk(len {} set {})", len, set));
                }
            }
    }
    if (s.begin("bcmp")) {
        for (size_t len = 0; len <= 100; ++len)
            for (u32 rep = 0; rep < 3; ++rep) {
                const u64 a = s.heap() + 0x100 + s.rng.below(32), b = s.heap() + 0x8000 + s.rng.below(32);
                for (size_t k = 0; k < len; ++k) host(a)[k] = s.rng.byte();
                std::memcpy(host(b), host(a), len);
                if (rep && len) host(b)[s.rng.below(static_cast<u32>(len))] ^= 0x10;
                const u64 got = s.call({a, b, len});
                s.check((static_cast<u32>(got) != 0) == (std::memcmp(host(a), host(b), len) != 0), std::format("bcmp(n {} rep {})", len, rep));
            }
    }
    if (s.begin("atoi")) {
        for (u32 rep = 0; rep < 2000; ++rep) {
            const u64 a = s.heap() + 0x100 + s.rng.below(32);
            char text[40];
            std::snprintf(text, sizeof text, "%s%d%s", rep % 3 == 0 ? "  -" : rep % 3 == 1 ? "+" : "", static_cast<int>(s.rng.next() >> (s.rng.below(33))), rep % 5 == 0 ? "xyz" : "");
            std::memcpy(host(a), text, std::strlen(text) + 1);
            const u64 got = s.call({a});
            s.check(static_cast<int>(static_cast<u32>(got)) == std::atoi(text), std::format("atoi(\"{}\") = {}", text, static_cast<int>(static_cast<u32>(got))));
        }
    }
}

u64 dbits(double v) { return std::bit_cast<u64>(v); }
u64 fbits(float v) { return std::bit_cast<u32>(v); }

double random_double(Rng& rng) {
    switch (rng.below(10)) {
        case 0: return 0.0;
        case 1: return -0.0;
        case 2: return std::bit_cast<double>(rng.next());  // anything, NaNs and infinities included
        case 3: return static_cast<double>(static_cast<s64>(rng.next())) / 4096.0;
        case 4: return std::ldexp(static_cast<double>(rng.next() >> 11), -1074 + static_cast<int>(rng.below(60)));  // denormal and tiny
        default: return (static_cast<double>(rng.next() >> 11) / 9007199254740992.0 - 0.5) * std::ldexp(1.0, static_cast<int>(rng.below(40)) - 10);
    }
}

bool same_double(double a, double b) { return (std::isnan(a) && std::isnan(b)) || dbits(a) == dbits(b); }
bool same_float(float a, float b) { return (std::isnan(a) && std::isnan(b)) || fbits(a) == fbits(b); }
// Distance in units in the last place (0 when equal or both NaN).
u64 ulps(double a, double b) {
    if (std::isnan(a) && std::isnan(b)) return 0;
    if (std::isnan(a) != std::isnan(b)) return ~u64{0};
    if (a == b) return 0;
    auto key = [](double v) { const s64 x = std::bit_cast<s64>(v); return x < 0 ? static_cast<s64>(0x8000000000000000ull) - x : x; };
    const s64 d = key(a) - key(b);
    return static_cast<u64>(d < 0 ? -d : d);
}

void test_math(Smoke& s) {
    struct D1 { const char* name; double (*host)(double); bool exact; };
    const D1 unary[] = {{"sqrt", [](double x) { return std::sqrt(x); }, true},    {"fabs", [](double x) { return std::fabs(x); }, true},
                        {"floor", [](double x) { return std::floor(x); }, true},  {"ceil", [](double x) { return std::ceil(x); }, true},
                        {"trunc", [](double x) { return std::trunc(x); }, true},  {"round", [](double x) { return std::round(x); }, true},
                        {"sin", [](double x) { return std::sin(x); }, false},     {"cos", [](double x) { return std::cos(x); }, false},
                        {"tan", [](double x) { return std::tan(x); }, false},     {"exp", [](double x) { return std::exp(x); }, false},
                        {"log", [](double x) { return std::log(x); }, false},     {"cbrt", [](double x) { return std::cbrt(x); }, false},
                        {"atan", [](double x) { return std::atan(x); }, false},   {"asin", [](double x) { return std::asin(x); }, false},
                        {"acos", [](double x) { return std::acos(x); }, false},   {"sinh", [](double x) { return std::sinh(x); }, false},
                        {"cosh", [](double x) { return std::cosh(x); }, false}};
    for (const D1& f : unary) {
        if (!s.begin(f.name)) continue;
        for (u32 rep = 0; rep < 3000; ++rep) {
            const double x = rep < 400 && !f.exact ? (static_cast<double>(s.rng.below(2000001)) - 1000000.0) / 100000.0 : random_double(s.rng);
            const double got = std::bit_cast<double>(s.call_fp(dbits(x), 0));
            const double want = f.host(x);
            if (f.exact) s.check(same_double(got, want), std::format("{}({:a}) = {:a} want {:a}", f.name, x, got, want));
            else s.check(ulps(got, want) <= 4 || (std::isnan(want) && std::isnan(got)), std::format("{}({:a}) = {:a} want {:a} ({} ulps)", f.name, x, got, want, ulps(got, want)));
        }
    }
    struct F1 { const char* name; float (*host)(float); bool exact; };
    const F1 unary_f[] = {{"sqrtf", [](float x) { return std::sqrt(x); }, true},  {"floorf", [](float x) { return std::floor(x); }, true},
                          {"ceilf", [](float x) { return std::ceil(x); }, true},  {"sinf", [](float x) { return std::sin(x); }, false},
                          {"cosf", [](float x) { return std::cos(x); }, false},   {"expf", [](float x) { return std::exp(x); }, false},
                          {"logf", [](float x) { return std::log(x); }, false},   {"tanf", [](float x) { return std::tan(x); }, false},
                          {"atanf", [](float x) { return std::atan(x); }, false}};
    for (const F1& f : unary_f) {
        if (!s.begin(f.name)) continue;
        for (u32 rep = 0; rep < 3000; ++rep) {
            const float x = rep % 4 == 0 ? std::bit_cast<float>(static_cast<u32>(s.rng.next())) : static_cast<float>(random_double(s.rng));
            const float got = std::bit_cast<float>(static_cast<u32>(s.call_fp(fbits(x), 0)));
            const float want = f.host(x);
            const double ug = got, uw = want;
            if (f.exact) s.check(same_float(got, want), std::format("{}({:a}) = {:a} want {:a}", f.name, x, got, want));
            else s.check((std::isnan(want) && std::isnan(got)) || got == want || std::fabs(ug - uw) <= 4 * std::ldexp(std::fabs(uw), -23) + 1e-30, std::format("{}({:a}) = {:a} want {:a}", f.name, x, got, want));
        }
    }
    struct D2 { const char* name; double (*host)(double, double); bool exact; };
    const D2 binary[] = {{"fmod", [](double a, double b) { return std::fmod(a, b); }, true},        {"fmin", [](double a, double b) { return std::fmin(a, b); }, true},
                         {"fmax", [](double a, double b) { return std::fmax(a, b); }, true},        {"copysign", [](double a, double b) { return std::copysign(a, b); }, true},
                         {"pow", [](double a, double b) { return std::pow(a, b); }, false},         {"atan2", [](double a, double b) { return std::atan2(a, b); }, false},
                         {"hypot", [](double a, double b) { return std::hypot(a, b); }, false}};
    for (const D2& f : binary) {
        if (!s.begin(f.name)) continue;
        for (u32 rep = 0; rep < 3000; ++rep) {
            const double x = random_double(s.rng), y = rep % 3 == 0 && !f.exact ? static_cast<double>(s.rng.below(40)) - 20.0 : random_double(s.rng);
            const double got = std::bit_cast<double>(s.call_fp(dbits(x), dbits(y)));
            const double want = f.host(x, y);
            // C leaves the sign of fmin(+0, -0) and fmax(+0, -0) unspecified; the hardware (FMINNM, FMAXNM) returns -0 for
            // the minimum when either is -0 and +0 for the maximum when either is +0, so that is what the check demands.
            const bool is_min = std::string_view(f.name) == "fmin", is_max = std::string_view(f.name) == "fmax";
            double expected = want;
            if ((is_min || is_max) && x == 0.0 && y == 0.0) expected = is_min ? ((std::signbit(x) || std::signbit(y)) ? -0.0 : 0.0) : ((!std::signbit(x) || !std::signbit(y)) ? 0.0 : -0.0);
            if (f.exact) s.check(same_double(got, expected),
                                 std::format("{}({:a}, {:a}) = {:a} want {:a}", f.name, x, y, got, want));
            else s.check(ulps(got, want) <= 4 || (std::isnan(want) && std::isnan(got)), std::format("{}({:a}, {:a}) = {:a} want {:a} ({} ulps)", f.name, x, y, got, want, ulps(got, want)));
        }
    }
}

// ---- crypto and NEON library routines --------------------------------------------------------------------------------------

using B16 = std::array<u8, 16>;

std::vector<u8> random_bytes(Rng& rng, size_t n) {
    std::vector<u8> v(n);
    for (u8& b : v) b = rng.byte();
    return v;
}

void put(u64 address, const std::vector<u8>& bytes) {
    if (!bytes.empty()) std::memcpy(host(address), bytes.data(), bytes.size());
}
std::vector<u8> get(u64 address, size_t n) { return std::vector<u8>(host(address), host(address) + n); }

// SHA-1, written here as an independent reference for the translated implementation (which uses SHA1C, SHA1P, ...).
std::array<u8, 20> reference_sha1(const std::vector<u8>& data) {
    u32 h[5] = {0x67452301u, 0xEFCDAB89u, 0x98BADCFEu, 0x10325476u, 0xC3D2E1F0u};
    std::vector<u8> m = data;
    m.push_back(0x80);
    while (m.size() % 64 != 56) m.push_back(0);
    const u64 bits = static_cast<u64>(data.size()) * 8;
    for (int i = 7; i >= 0; --i) m.push_back(static_cast<u8>(bits >> (8 * i)));
    auto rol = [](u32 x, int n) { return (x << n) | (x >> (32 - n)); };
    for (size_t off = 0; off < m.size(); off += 64) {
        u32 w[80];
        for (size_t i = 0; i < 16; ++i) w[i] = (u32{m[off + 4 * i]} << 24) | (u32{m[off + 4 * i + 1]} << 16) | (u32{m[off + 4 * i + 2]} << 8) | m[off + 4 * i + 3];
        for (size_t i = 16; i < 80; ++i) w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        u32 a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
        for (size_t i = 0; i < 80; ++i) {
            u32 f, k;
            if (i < 20) {
                f = (b & c) | (~b & d);
                k = 0x5A827999u;
            } else if (i < 40) {
                f = b ^ c ^ d;
                k = 0x6ED9EBA1u;
            } else if (i < 60) {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8F1BBCDCu;
            } else {
                f = b ^ c ^ d;
                k = 0xCA62C1D6u;
            }
            const u32 t = rol(a, 5) + f + e + k + w[i];
            e = d;
            d = c;
            c = rol(b, 30);
            b = a;
            a = t;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
    }
    std::array<u8, 20> out{};
    for (size_t i = 0; i < 5; ++i)
        for (size_t k = 0; k < 4; ++k) out[4 * i + k] = static_cast<u8>(h[i] >> (24 - 8 * k));
    return out;
}

// GHASH multiplication in GF(2^128) (bit-reflected, big-endian), the textbook shift-and-add form.
B16 gf_mul(const B16& x, const B16& y) {
    B16 z{}, v = y;
    for (size_t i = 0; i < 128; ++i) {
        if ((x[i / 8] >> (7 - i % 8)) & 1)
            for (size_t k = 0; k < 16; ++k) z[k] ^= v[k];
        const bool lsb = v[15] & 1;
        for (size_t k = 15; k > 0; --k) v[k] = static_cast<u8>((v[k] >> 1) | (v[k - 1] << 7));
        v[0] = static_cast<u8>(v[0] >> 1);
        if (lsb) v[0] ^= 0xE1;
    }
    return z;
}

// AES-128-GCM with a 96-bit IV: returns the ciphertext and writes the 16-byte tag.
std::vector<u8> reference_gcm(const std::vector<u8>& key, const std::vector<u8>& iv, const std::vector<u8>& aad, const std::vector<u8>& plain, B16& tag) {
    const Aes128 aes(key);
    B16 zero{}, h{};
    aes.encrypt_block(zero.data(), h.data());
    B16 j0{};
    std::memcpy(j0.data(), iv.data(), 12);
    j0[15] = 1;
    std::vector<u8> cipher(plain.size());
    B16 ctr = j0;
    for (size_t off = 0; off < plain.size(); off += 16) {
        for (size_t k = 15; k >= 12; --k)
            if (++ctr[k] != 0) break;
        B16 ks{};
        aes.encrypt_block(ctr.data(), ks.data());
        for (size_t k = 0; k < 16 && off + k < plain.size(); ++k) cipher[off + k] = plain[off + k] ^ ks[k];
    }
    B16 s{};
    auto absorb = [&](const std::vector<u8>& data) {
        for (size_t off = 0; off < data.size(); off += 16) {
            for (size_t k = 0; k < 16; ++k) s[k] ^= off + k < data.size() ? data[off + k] : 0;
            s = gf_mul(s, h);
        }
    };
    absorb(aad);
    absorb(cipher);
    B16 lens{};
    const u64 abits = static_cast<u64>(aad.size()) * 8, cbits = static_cast<u64>(cipher.size()) * 8;
    for (size_t i = 0; i < 8; ++i) {
        lens[i] = static_cast<u8>(abits >> (56 - 8 * i));
        lens[8 + i] = static_cast<u8>(cbits >> (56 - 8 * i));
    }
    for (size_t k = 0; k < 16; ++k) s[k] ^= lens[k];
    s = gf_mul(s, h);
    B16 ej0{};
    aes.encrypt_block(j0.data(), ej0.data());
    for (size_t k = 0; k < 16; ++k) tag[k] = s[k] ^ ej0[k];
    return cipher;
}

std::vector<u8> unhex(std::string_view text) {
    std::vector<u8> out;
    for (size_t i = 0; i + 1 < text.size(); i += 2) out.push_back(static_cast<u8>(std::stoi(std::string(text.substr(i, 2)), nullptr, 16)));
    return out;
}

void test_crypto(Smoke& s) {
    const u64 base = s.heap() + 0x20'0000;
    const u64 key_at = base, iv_at = base + 0x100, src_at = base + 0x1000, dst_at = base + 0x3'0000, tag_at = base + 0x6'0000, aad_at = base + 0x6'1000, out_at = base + 0x6'2000;
    const size_t lengths[] = {0, 1, 15, 16, 17, 31, 32, 33, 55, 56, 57, 63, 64, 65, 100, 127, 128, 129, 200, 300, 1000, 4096, 10000};

    if (s.begin("_ZN2nn6crypto14GenerateSha256EPvmPKvm")) {
        for (const size_t n : lengths)
            for (u32 rep = 0; rep < 3; ++rep) {
                const std::vector<u8> data = random_bytes(s.rng, n);
                const u64 at = src_at + 0x40 * rep;
                put(at, data);
                s.call({out_at, 32, at, n});
                const auto want = Sha256::of(data);
                s.check(std::memcmp(host(out_at), want.data(), 32) == 0, std::format("GenerateSha256(n {} rep {})", n, rep));
            }
    }
    if (s.begin("_ZN2nn6crypto12GenerateSha1EPvmPKvm")) {
        for (const size_t n : lengths)
            for (u32 rep = 0; rep < 3; ++rep) {
                const std::vector<u8> data = random_bytes(s.rng, n);
                const u64 at = src_at + 0x40 * rep;
                put(at, data);
                s.call({out_at, 20, at, n});
                const auto want = reference_sha1(data);
                s.check(std::memcmp(host(out_at), want.data(), 20) == 0, std::format("GenerateSha1(n {} rep {})", n, rep));
            }
    }
    // AES block cipher known answers (FIPS-197 appendix C): the first CTR keystream block is AES(key, iv).
    struct Kat {
        const char* name;
        const char* key;
        const char* cipher;
    };
    const Kat kats[] = {{"_ZN2nn6crypto16EncryptAes128CtrEPvmPKvmS3_mS3_m", "000102030405060708090a0b0c0d0e0f", "69c4e0d86a7b0430d8cdb78070b4c55a"},
                        {"_ZN2nn6crypto16EncryptAes192CtrEPvmPKvmS3_mS3_m", "000102030405060708090a0b0c0d0e0f1011121314151617", "dda97ca4864cdfe06eaf70a0ec0d7191"},
                        {"_ZN2nn6crypto16EncryptAes256CtrEPvmPKvmS3_mS3_m", "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f", "8ea2b7ca516745bfeafc49904b496089"}};
    for (const Kat& k : kats) {
        if (!s.begin(k.name)) continue;
        const std::vector<u8> key = unhex(k.key), iv = unhex("00112233445566778899aabbccddeeff"), want = unhex(k.cipher);
        put(key_at, key);
        put(iv_at, iv);
        put(src_at, std::vector<u8>(16, 0));
        const u64 n = s.call({dst_at, 16, key_at, key.size(), iv_at, 16, src_at, 16});
        s.check(n == 16 && get(dst_at, 16) == want, std::format("{}: FIPS-197 block", k.name));
        // Random data: the same CTR operation applied twice gives the plaintext back.
        for (u32 rep = 0; rep < 50; ++rep) {
            const size_t len = rep * 7;
            put(key_at, random_bytes(s.rng, key.size()));
            put(iv_at, random_bytes(s.rng, 16));
            const std::vector<u8> plain = random_bytes(s.rng, len);
            put(src_at, plain);
            s.call({dst_at, len, key_at, key.size(), iv_at, 16, src_at, len});
            const std::vector<u8> cipher = get(dst_at, len);
            put(src_at + 0x20000, cipher);
            s.call({dst_at + 0x20000, len, key_at, key.size(), iv_at, 16, src_at + 0x20000, len});
            s.check(get(dst_at + 0x20000, len) == plain && (len < 16 || cipher != plain), std::format("{}: ctr roundtrip len {}", k.name, len));
        }
    }
    // AES-128-CTR against the host implementation, and CBC against the host as well.
    if (s.begin("_ZN2nn6crypto16EncryptAes128CtrEPvmPKvmS3_mS3_m")) {
        for (u32 rep = 0; rep < 100; ++rep) {
            const size_t len = rep * 5 + (rep % 3);
            const std::vector<u8> key = random_bytes(s.rng, 16), plain = random_bytes(s.rng, len);
            std::vector<u8> iv = random_bytes(s.rng, 16);
            iv[8] &= 0x3F;  // keep the 64-bit counter clear of a carry into the nonce
            put(key_at, key);
            put(iv_at, iv);
            put(src_at, plain);
            s.call({dst_at, len, key_at, 16, iv_at, 16, src_at, len});
            u64 nonce = 0, counter = 0;
            for (size_t i = 0; i < 8; ++i) {
                nonce = (nonce << 8) | iv[i];
                counter = (counter << 8) | iv[8 + i];
            }
            std::vector<u8> want = plain;
            Aes128(key).ctr_xor(nonce, counter, want);
            s.check(get(dst_at, len) == want, std::format("EncryptAes128Ctr(len {})", len));
        }
    }
    if (s.begin("_ZN2nn6crypto16EncryptAes128CbcEPvmPKvmS3_mS3_m")) {
        for (u32 rep = 0; rep < 60; ++rep) {
            const size_t len = rep * 16;
            const std::vector<u8> key = random_bytes(s.rng, 16), iv = random_bytes(s.rng, 16), plain = random_bytes(s.rng, len);
            put(key_at, key);
            put(iv_at, iv);
            put(src_at, plain);
            s.call({dst_at, len, key_at, 16, iv_at, 16, src_at, len});
            const Aes128 aes(key);
            std::vector<u8> want(len);
            B16 chain{};
            std::memcpy(chain.data(), iv.data(), 16);
            for (size_t off = 0; off < len; off += 16) {
                B16 block{};
                for (size_t k = 0; k < 16; ++k) block[k] = plain[off + k] ^ chain[k];
                aes.encrypt_block(block.data(), chain.data());
                std::memcpy(want.data() + off, chain.data(), 16);
            }
            s.check(get(dst_at, len) == want, std::format("EncryptAes128Cbc(len {})", len));
        }
    }
    if (s.begin("_ZN2nn6crypto16DecryptAes128CbcEPvmPKvmS3_mS3_m")) {
        for (u32 rep = 0; rep < 60; ++rep) {
            const size_t len = rep * 16;
            const std::vector<u8> key = random_bytes(s.rng, 16), iv = random_bytes(s.rng, 16), cipher = random_bytes(s.rng, len);
            put(key_at, key);
            put(iv_at, iv);
            put(src_at, cipher);
            s.call({dst_at, len, key_at, 16, iv_at, 16, src_at, len});
            const Aes128 aes(key);
            std::vector<u8> want(len);
            B16 chain{};
            std::memcpy(chain.data(), iv.data(), 16);
            for (size_t off = 0; off < len; off += 16) {
                B16 block{};
                aes.decrypt_block(cipher.data() + off, block.data());
                for (size_t k = 0; k < 16; ++k) want[off + k] = block[k] ^ chain[k];
                std::memcpy(chain.data(), cipher.data() + off, 16);
            }
            s.check(get(dst_at, len) == want, std::format("DecryptAes128Cbc(len {})", len));
        }
    }
    // GCM: GHASH uses PMULL. The reference is checked against the two known-answer vectors of the GCM specification
    // (test cases 1 and 2) before the translated code is compared with it.
    if (s.begin("_ZN2nn6crypto16EncryptAes128GcmEPvmS1_mPKvmS3_mS3_mS3_m")) {
        {
            B16 tag{};
            const std::vector<u8> zero_key(16, 0), zero_iv(12, 0);
            reference_gcm(zero_key, zero_iv, {}, {}, tag);
            s.check(std::vector<u8>(tag.begin(), tag.end()) == unhex("58e2fccefa7e3061367f1d57a4e7455a"), "GCM reference, test case 1");
            const std::vector<u8> c = reference_gcm(zero_key, zero_iv, {}, std::vector<u8>(16, 0), tag);
            s.check(c == unhex("0388dace60b6a392f328c2b971b2fe78") && std::vector<u8>(tag.begin(), tag.end()) == unhex("ab6e47d42cec13bdf53a67b21257bddf"), "GCM reference, test case 2");
        }
        for (u32 rep = 0; rep < 120; ++rep) {
            const size_t len = rep < 70 ? rep : rep * 9, aad_len = rep % 41;
            const std::vector<u8> key = random_bytes(s.rng, 16), iv = random_bytes(s.rng, 12), plain = random_bytes(s.rng, len), aad = random_bytes(s.rng, aad_len);
            put(key_at, key);
            put(iv_at, iv);
            put(src_at, plain);
            put(aad_at, aad);
            std::memset(host(tag_at), 0, 16);
            s.call({dst_at, len, tag_at, 16, key_at, 16, iv_at, 12, src_at, len, aad_at, aad_len});
            B16 want_tag{};
            const std::vector<u8> want = reference_gcm(key, iv, aad, plain, want_tag);
            s.check(get(dst_at, len) == want && get(tag_at, 16) == std::vector<u8>(want_tag.begin(), want_tag.end()), std::format("EncryptAes128Gcm(len {} aad {})", len, aad_len));
        }
    }
}

// libpng's NEON row unfilters: sub, up, avg and paeth for 3 and 4 bytes per pixel, against the PNG specification.
void test_png_filters(Smoke& s) {
    struct F {
        const char* name;
        char kind;
        size_t bpp;
    };
    const F filters[] = {{"nndetailImagePng_png_read_filter_row_sub3_neon", 's', 3}, {"nndetailImagePng_png_read_filter_row_sub4_neon", 's', 4},
                         {"nndetailImagePng_png_read_filter_row_up_neon", 'u', 4},   {"nndetailImagePng_png_read_filter_row_avg3_neon", 'a', 3},
                         {"nndetailImagePng_png_read_filter_row_avg4_neon", 'a', 4}, {"nndetailImagePng_png_read_filter_row_paeth3_neon", 'p', 3},
                         {"nndetailImagePng_png_read_filter_row_paeth4_neon", 'p', 4}};
    const u64 base = s.heap() + 0x30'0000, info = base, row_at = base + 0x100, prev_at = base + 0x2000;
    for (const F& f : filters) {
        if (!s.begin(f.name)) continue;
        for (size_t pixels = 1; pixels <= 70; ++pixels)
            for (u32 rep = 0; rep < 4; ++rep) {
                const size_t n = pixels * f.bpp;
                std::vector<u8> row = random_bytes(s.rng, n), prev = random_bytes(s.rng, n);
                if (rep == 1) std::fill(prev.begin(), prev.end(), u8{0});
                if (rep == 2)
                    for (u8& b : row) b = static_cast<u8>(b | 0xF0);
                const u64 row_start = row_at + (rep == 3 ? s.rng.below(16) : 0), prev_start = prev_at + (rep == 3 ? s.rng.below(16) : 0);
                std::memset(host(info), 0, 32);
                const u32 width = static_cast<u32>(pixels);
                std::memcpy(host(info), &width, 4);
                const u64 rowbytes = n;
                std::memcpy(host(info + 8), &rowbytes, 8);
                put(row_start, row);
                put(prev_start, prev);
                s.call({info, row_start, prev_start});
                std::vector<u8> want = row;
                for (size_t i = 0; i < n; ++i) {
                    const int a = i >= f.bpp ? want[i - f.bpp] : 0, b = prev[i], c = i >= f.bpp ? prev[i - f.bpp] : 0;
                    int pred = 0;
                    switch (f.kind) {
                        case 's': pred = a; break;
                        case 'u': pred = b; break;
                        case 'a': pred = (a + b) / 2; break;
                        default: {
                            const int p = a + b - c, pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
                            pred = (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
                        }
                    }
                    want[i] = static_cast<u8>(want[i] + pred);
                }
                s.check(get(row_start, n) == want, std::format("{}(pixels {} rep {})", f.name, pixels, rep));
            }
    }
}

// The audio library's NEON complex float FFT (Ne10) against a direct DFT in double precision. It exercises the vector
// floating-point instructions (FMLA, FMLS, FMUL, FADD, FSUB by element and by vector), the structure loads and
// stores and the permutes.
void test_fft(Smoke& s) {
    if (!s.begin("nnaudiodetail_ne10_fft_c2c_1d_float32_neon")) return;
    const u64 base = s.heap() + 0x38'0000, fin_at = base, fout_at = base + 0x2'0000, cfg_at = base + 0x4'0000;
    for (const u32 n : {16u, 24u, 32u, 48u, 60u, 64u, 80u, 96u, 120u, 128u, 192u, 240u, 256u, 480u, 512u}) {
        const u64 size = s.call_named("nnaudiodetail_ne10_fft_sizeof_c2c_float32_neon", {n});
        const u64 cfg = s.call_named("nnaudiodetail_ne10_fft_init_c2c_float32_neon", {n, cfg_at});
        s.check(size <= 0x1'0000 && cfg != 0, std::format("fft init(n {}) size {} cfg {}", n, size, hex(cfg)));
        if (cfg == 0) continue;
        for (u32 inverse = 0; inverse < 2; ++inverse)
            for (u32 rep = 0; rep < 4; ++rep) {
                std::vector<std::complex<double>> in(n);
                std::vector<float> raw(2 * n);
                for (u32 k = 0; k < n; ++k) {
                    const float re = (static_cast<float>(s.rng.below(20001)) - 10000.0f) / 5000.0f, im = rep == 0 ? 0.0f : (static_cast<float>(s.rng.below(20001)) - 10000.0f) / 5000.0f;
                    raw[2 * k] = re;
                    raw[2 * k + 1] = im;
                    in[k] = {re, im};
                }
                std::memcpy(host(fin_at), raw.data(), raw.size() * 4);
                std::memset(host(fout_at), 0xCD, raw.size() * 4);
                s.call({fout_at, fin_at, cfg, inverse});
                std::vector<float> out(2 * n);
                std::memcpy(out.data(), host(fout_at), out.size() * 4);
                // Reference DFT: forward e^(-i...), inverse e^(+i...); the library may or may not scale the inverse by 1/n.
                std::vector<std::complex<double>> want(n);
                double peak = 1e-9;
                for (u32 k = 0; k < n; ++k) {
                    std::complex<double> acc = 0;
                    for (u32 j = 0; j < n; ++j) {
                        const double angle = (inverse ? 2.0 : -2.0) * 3.14159265358979323846 * static_cast<double>((static_cast<u64>(k) * j) % n) / n;
                        acc += in[j] * std::complex<double>(std::cos(angle), std::sin(angle));
                    }
                    want[k] = acc;
                    peak = std::max(peak, std::abs(acc));
                }
                auto close = [&](double scale) {
                    const double tolerance = 2e-4 * peak * scale + 1e-5;
                    for (u32 k = 0; k < n; ++k) {
                        const std::complex<double> bin(out[2 * k], out[2 * k + 1]);
                        if (!std::isfinite(bin.real()) || !std::isfinite(bin.imag()) || std::abs(bin - want[k] * scale) > tolerance) return false;
                    }
                    return true;
                };
                const bool ok = close(1.0) || (inverse && close(1.0 / n));
                s.check(ok, std::format("fft c2c float32 n {} {} rep {}", n, inverse ? "inverse" : "forward", rep));
            }
    }
}

fs::path g_report_path;  // reports/cpu.json

// Reported when a stop ends the run: the stop report, what the smoke test finished and what the Unicorn checks were doing. The stop ends the process
// before main can save the command's report, so this does.
void on_stop(const std::string& report) {
    const std::string text = std::format("{{\"command\": \"cpu\", \"ok\": false, \"stopped\": true, \"completed_before_stop\": \"{}\", \"during\": \"{}\", \"stop\": {}}}\n", g_partial, check_progress(), report);
    std::print("{}", text);
    std::fflush(stdout);
    try {
        write_text(g_report_path, text);
    } catch (const std::exception&) {
        // The report on stdout is authoritative.
    }
}

#ifdef TTYD_HAVE_GUEST_TESTS
// The guest images in Unicorn at their guest addresses, over the same host memory: text and rodata can be read and
// executed, data and bss can be read and written.
void map_guest_images(Oracle& oracle, const GuestTables& tables) {
    for (size_t i = 0; i < tables.module_count; ++i) {
        const GuestModuleInfo& m = tables.modules[i];
        oracle.map_host(m.base, m.data_offset, uc::kProtRead | uc::kProtExec);
        oracle.map_host(m.base + m.data_offset, (m.data_size + m.bss_size + kPageSize - 1) & ~(kPageSize - 1), uc::kProtRead | uc::kProtWrite);
    }
}
#endif

// The FRECPE / URECPE and FRSQRTE / URSQRTE estimate tables (fp_estimate.h, what runtime_fp.cpp looks up) against the reference loops they were made from, for every input: the 256
// inputs 256..511 of the reciprocal and the 384 inputs 128..511 of the reciprocal square root. The input goes through a volatile so that the loop runs here, at run time.
struct EstimateCheck {
    u32 recip_inputs = 0, recip_mismatches = 0, rsqrt_inputs = 0, rsqrt_mismatches = 0, out_of_range = 0;
    bool ok() const { return recip_inputs == 256 && rsqrt_inputs == 384 && recip_mismatches == 0 && rsqrt_mismatches == 0 && out_of_range == 0; }
};

EstimateCheck check_estimate_tables() {
    EstimateCheck check;
    volatile u32 input = 0;
    for (u32 a = 256; a < 512; ++a) {
        input = a;
        const u32 loop = recip_estimate_reference(input), table = recip_estimate_lookup(a);
        ++check.recip_inputs;
        check.recip_mismatches += loop != table;
        check.out_of_range += table < 256 || table > 511;
    }
    for (u32 a = 128; a < 512; ++a) {
        input = a;
        const u32 loop = recip_sqrt_estimate_reference(input), table = recip_sqrt_estimate_lookup(a);
        ++check.rsqrt_inputs;
        check.rsqrt_mismatches += loop != table;
        check.out_of_range += table < 256 || table > 511;
    }
    return check;
}

// STLR followed by LDAR of another address (guest.h st_rel, ld_ordered), which Unicorn cannot show: two threads that each store one word and then load the
// other's must not both miss the other's store. A quarter of a second gives hundreds of thousands of rounds, and a store without a barrier fails a few percent.
struct OrderCheck {
    u64 rounds = 0, both_missed = 0;
    bool ok() const { return rounds != 0 && both_missed == 0; }
};

OrderCheck check_store_load_order() {
    alignas(64) static u32 words[2 * 64];  // two words in different reservation granules
    static std::atomic<u64> turn{0};
    static std::atomic<u32> done{0};
    static u32 seen[2];
    constexpr u64 kStop = ~u64{0};
    const u64 at[2] = {reinterpret_cast<u64>(&words[0]), reinterpret_cast<u64>(&words[64])};
    const auto play = [&](u32 me) {
        st_rel<u32>(at[me], 1);
        seen[me] = ld_ordered<u32, __ATOMIC_ACQUIRE>(at[1 - me]);
        done.fetch_add(1);
    };
    std::thread other([&] {
        for (u64 last = 0;;) {
            u64 now;
            while ((now = turn.load()) == last) _mm_pause();
            if (now == kStop) return;
            last = now;
            play(1);
        }
    });
    OrderCheck check;
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
    while (std::chrono::steady_clock::now() < end) {
        for (int k = 0; k < 256; ++k) {
            words[0] = words[64] = 0;
            done.store(0);
            turn.store(++check.rounds);
            play(0);
            while (done.load() != 2) _mm_pause();
            check.both_missed += seen[0] == 0 && seen[1] == 0;
        }
    }
    turn.store(kStop);
    other.join();
    return check;
}

// cpu --smoke: calls translated C-library exports and compares them with the host's C library. Returns true without mismatches.
bool run_smoke(const GuestTables& tables, JsonWriter& result) {
    Smoke smoke_run(tables);
    std::println(stderr, "cpu: running the C-library cases");
    test_strlen(smoke_run);
    test_strnlen(smoke_run);
    test_strcmp(smoke_run, false);
    test_strcmp(smoke_run, true);
    test_strchr(smoke_run, false);
    test_strchr(smoke_run, true);
    test_memchr(smoke_run);
    test_memcmp(smoke_run);
    test_copy(smoke_run, "memcpy", false);
    test_copy(smoke_run, "memmove", false);
    test_copy(smoke_run, "memmove", true);
    test_memset(smoke_run);
    test_string_ops(smoke_run);
    test_math(smoke_run);
    test_crypto(smoke_run);
    test_png_filters(smoke_run);
    test_fft(smoke_run);
    std::println(stderr, "cpu: running the SDK's NEON string routines");
    test_strlen(smoke_run, "nnmem_nlib_strlen_simd");
    test_strnlen(smoke_run, "nnmem_nlib_strnlen_simd");
    test_strchr(smoke_run, false, "nnmem_nlib_strchr_simd");
    test_strchr(smoke_run, true, "nnmem_nlib_strrchr_simd");
    test_memchr(smoke_run, "nnmem_nlib_memchr_simd");
    test_memchr(smoke_run, "nnmem_nlib_memrchr_simd", true);
    test_memchr(smoke_run, "memrchr", true);
    test_memcmp(smoke_run, "nnmem_nlib_memcmp_simd");

    u64 total_cases = 0, total_mismatches = 0;
    bool required_found = !smoke_run.results.empty();  // every routine above is an export of the supported sdk: one that is missing was not checked
    result.key("smoke").begin_object();
    result.key("functions").begin_array();
    for (const FnResult& r : smoke_run.results) {
        total_cases += r.cases;
        total_mismatches += r.mismatches;
        required_found &= r.found && r.cases != 0;
        result.begin_object().field("name", r.name).field("found", r.found);
        if (r.found) result.field("address", std::format("0x{:016x}", r.address));
        result.field("cases", r.cases).field("mismatches", r.mismatches);
        if (!r.examples.empty()) {
            result.key("examples").begin_array();
            for (const std::string& e : r.examples) result.value(e);
            result.end_array();
        }
        result.end_object();
    }
    result.end_array();
    result.field("total_cases", total_cases).field("total_mismatches", total_mismatches).field("required_functions_tested", required_found);
    const EstimateCheck estimates = check_estimate_tables();
    result.key("estimate_tables").begin_object().field("recip_inputs", estimates.recip_inputs).field("recip_mismatches", estimates.recip_mismatches).field("rsqrt_inputs", estimates.rsqrt_inputs);
    result.field("rsqrt_mismatches", estimates.rsqrt_mismatches).field("results_out_of_range", estimates.out_of_range).field("ok", estimates.ok()).end_object();
    const OrderCheck order = check_store_load_order();
    result.key("store_release_load_acquire_order").begin_object().field("rounds", order.rounds).field("both_missed", order.both_missed).field("ok", order.ok()).end_object();
    result.end_object();
    return total_mismatches == 0 && required_found && estimates.ok() && order.ok();
}

constexpr u64 kMemoryBudget = u64{2} << 30;  // private bytes a heavy command may use

}  // namespace

int command_cpu(const InstallPaths& paths, const CpuOptions& options, JsonWriter& result) {
    if (!options.smoke && !options.unicorn && !options.unicorn_functions) fail("cpu needs a mode: --smoke, --unicorn or --unicorn-functions");
    const bool unicorn = options.unicorn || options.unicorn_functions;
#ifndef TTYD_HAVE_GUEST_TESTS
    if (unicorn) fail("the generated CPU tests are not part of this build: run ttyd-tool recompile --stage tests, then build again");
#endif
    // Unicorn first: a missing library should stop the command before anything is mapped.
    std::optional<Oracle> oracle;
    if (unicorn) oracle.emplace(uc::library_path(paths.local));
    const GuestTables& tables = guest_tables();
    tables_install(&tables);
    // The report of an earlier run must not survive this one, however it ends.
    g_report_path = paths.local / "reports" / "cpu.json";
    std::error_code ignored;
    fs::remove(g_report_path, ignored);
    stop_set_hook(on_stop);
    stop_set_report_file(display(paths.local / "reports" / "cpu-stop.json"));
    static const std::string report_path = display(g_report_path);
    report_watchdog_configure(report_path.c_str(), 0, true, "cpu");
    std::println(stderr, "cpu: mapping the linked images into the guest arena");
    arena_reserve_or_restart();
    arena_map_images(tables, paths.local / "recompiler");
    arena_install_fault_handler();

    bool ok = true;
    if (options.smoke) ok &= run_smoke(tables, result);
#ifdef TTYD_HAVE_GUEST_TESTS
    if (unicorn) {
        map_guest_images(*oracle, tables);
        result.key("unicorn").begin_object().field("library", display(uc::library_path(paths.local))).field("cpu_model", "Cortex-A57").field("version", oracle->version_text()).end_object();
        const CheckFilter filter{options.only, options.cases};
        if (options.unicorn) {
            std::println(stderr, "cpu: instruction cases against Unicorn");
            ok &= run_instruction_checks(*oracle, guest_test_tables(), filter, result);
        }
        if (options.unicorn_functions) {
            std::println(stderr, "cpu: function cases against Unicorn");
            ok &= run_function_checks(*oracle, tables, guest_test_tables(), filter, result);
        }
    }
#endif
    const MemoryUse use = memory_use();
    const bool within_budget = use.within_budget(kMemoryBudget);
    result.key("memory").begin_object().field("peak_private_bytes", use.peak_private_bytes).field("peak_working_set_bytes", use.peak_working_set);
    result.field("budget_bytes", kMemoryBudget).field("within_budget", within_budget).end_object();
    ok &= within_budget;
    result.field("ok", ok);
    return ok ? 0 : 1;
}

#endif

}  // namespace ttyd
