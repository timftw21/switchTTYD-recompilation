#pragma once
// The Cortex-A57 reference for the CPU checks (DESIGN.txt sections 6 and 8): a Unicorn engine, loaded at run time
// (see unicorn_api.h), that executes the original AArch64 instructions from the mapped guest images. The translated
// code and Unicorn start from the same Context and are compared afterwards.

#include <array>
#include <vector>

#include "cpu/context.h"
#include "cpu/unicorn_api.h"

namespace ttyd {

// A store the guest made under Unicorn: where, how many bytes (at most 16) and what was there before.
struct StoreRecord {
    u64 address = 0;
    u32 size = 0;
    u8 before[16] = {};
};

class Oracle {
public:
    // Loads the library, opens an AArch64 engine with the Cortex-A57 model and lets the guest use FP and SIMD.
    explicit Oracle(const fs::path& library);
    ~Oracle();
    Oracle(const Oracle&) = delete;
    Oracle& operator=(const Oracle&) = delete;

    // Memory the engine sees at the same address as the host (guest pointers are host pointers), page granular. A
    // mapping with no write permission can sit on read-only host pages.
    void map_host(u64 address, u64 size, u32 perms);
    // Memory only the engine has (the return sentinel page).
    void map_own(u64 address, u64 size, u32 perms);
    void write_own(u64 address, const void* bytes, u64 size);

    // X0-X30, SP, NZCV, FPCR, FPSR (all of it, exception flags included), TPIDR_EL0, TPIDRRO_EL0 and V0-V31 in
    // and out of a Context. read_state also puts the pc in Context::jump_target.
    void write_state(const Context& c);
    void read_state(Context& c);

    // Runs from `begin` until the pc reaches `until`, or `count` instructions have run (0: no limit). Returns the
    // Unicorn error code (0 when the run ended normally, whatever the reason).
    static constexpr int kAlignmentFault = -1;
    int run(u64 begin, u64 until, u64 count);
    std::string version_text() const;
    std::string error_text(int code) const;

    // Records every store into [begin, end] (inclusive) made by later runs, in order, in stores().
    void watch_stores(u64 begin, u64 end);
    std::vector<StoreRecord>& stores() { return stores_; }

private:
    static constexpr size_t kRegisters = 31 + 1 + 1 + 2 + 2 + 32;
    bool alignment_fault_{};
    void check_alignment(u64 address, unsigned width);
    static void on_access(void* engine, int type, uint64_t address, int size, int64_t value, void* user);

    const uc::Api& api_;
    void* engine_ = nullptr;
    struct Watch { u64 begin, end; };
    std::vector<Watch> watched_;
    std::array<int, kRegisters> ids_{};
    std::vector<StoreRecord> stores_;
};

}  // namespace ttyd
