#pragma once
// NSO modules: decompressed, hash-checked images plus their dynamic-linking
// and unwind metadata.

#include <map>

#include "common/bytes.h"

namespace ttyd {

struct NsoSegment {
    u32 file_offset = 0, memory_offset = 0, size = 0, file_size = 0;
    bool compressed = false, hash_checked = false;
    std::array<u8, 32> sha256{};
};

struct NsoModule {
    std::string name;
    std::array<u8, 32> module_id{};
    NsoSegment text, rodata, data;
    u32 bss_size = 0;
    u32 api_info_offset = 0, api_info_size = 0;  // relative to .rodata
    u32 dynstr_offset = 0, dynstr_size = 0;
    u32 dynsym_offset = 0, dynsym_size = 0;
    std::vector<u8> image;  // text, rodata and data at their memory offsets; bss not included

    std::string module_id_text() const;  // 20-byte build ID, as Nintendo tools print it
    u64 image_end() const { return u64{data.memory_offset} + data.size + bss_size; }
};

// Decompresses every segment and checks each against the SHA-256 in the NSO header.
NsoModule load_nso(std::span<const u8> file, std::string name);

struct ElfSymbol {
    std::string name;
    u64 value = 0, size = 0;
    u8 type = 0, bind = 0;
    u8 other = 0;  // st_other: bits 0-1 are the visibility (0 default, 1 internal, 2 hidden, 3 protected)
    u16 section = 0;
    bool defined() const { return section != 0; }
    bool has_image_offset() const { return defined() && section < 0xff00 && type != 4 && type != 6; }
};

// AArch64 ELF relocation types the Switch toolchain emits ("ELF for the Arm 64-bit
// Architecture"). The values are the ELF numbers.
inline constexpr u32 R_AARCH64_NONE = 0;
inline constexpr u32 R_AARCH64_ABS64 = 257;
inline constexpr u32 R_AARCH64_GLOB_DAT = 1025;
inline constexpr u32 R_AARCH64_JUMP_SLOT = 1026;
inline constexpr u32 R_AARCH64_RELATIVE = 1027;

// One dynamic relocation: the 8-byte place at module offset `offset`.
struct Relocation {
    enum class Table : u8 { Rela, Plt, Relr };
    u64 offset = 0;
    u32 type = 0;
    u32 symbol = 0;  // dynamic symbol index; 0 = none. ModuleInfo::symbols[symbol - 1] is the symbol.
    s64 addend = 0;  // RELR entries carry no addend: this is the value stored in the place
    Table table = Table::Rela;
};

// One frame description entry: a function's extent as the compiler recorded it.
struct Fde {
    u64 start = 0, size = 0;  // module offsets
    u64 lsda = 0;             // module offset of the exception table, 0 when none
};

struct UnwindInfo {
    bool present = false;
    u64 fde_count = 0;
    u64 covered_bytes = 0;     // sum of FDE ranges
    u64 fdes_with_lsda = 0;    // functions with C++ exception tables
    std::vector<u64> starts;   // FDE start addresses (module offsets), in table order
    std::vector<Fde> fdes;     // the same, with each range, in table order
    std::vector<u64> landing_pads;  // handler addresses named by the exception tables, sorted and unique
    u64 eh_frame_start = 0, eh_frame_end = 0;  // the .eh_frame records the search table points at (module offsets)
};

struct ModuleInfo {
    u32 mod0_offset = 0;
    u64 dynamic = 0, bss_start = 0, bss_end = 0, eh_frame_hdr = 0, eh_frame_hdr_end = 0, module_object = 0;
    std::map<std::string, u64> dynamic_tags;  // selected tags by name
    std::vector<ElfSymbol> symbols;
    std::map<std::string, u64> relocations;  // count by type
    std::vector<Relocation> relocation_table;  // every relocation: RELA, then PLT (JMPREL), then RELR
    UnwindInfo unwind;
    std::vector<std::string> api_info;  // "SDK MW+Vendor+Library" strings
    std::string module_path;            // build path stored at the start of .rodata
};

ModuleInfo analyze_module(const NsoModule& module);

const char* symbol_type_name(u8 type);
const char* symbol_bind_name(u8 bind);

}  // namespace ttyd
