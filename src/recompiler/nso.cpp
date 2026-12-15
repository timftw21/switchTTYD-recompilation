#include "recompiler/nso.h"

#include "common/sha256.h"
#include "recompiler/lz4.h"

namespace ttyd {

std::string NsoModule::module_id_text() const { return hex(std::span(module_id).first(20)); }

NsoModule load_nso(std::span<const u8> file, std::string name) {
    if (c_string(slice(file, 0, 4)) != "NSO0") fail("{} is not an NSO module", name);
    NsoModule m;
    m.name = std::move(name);
    const u32 flags = load<u32>(file, 0xC);
    NsoSegment* segments[3] = {&m.text, &m.rodata, &m.data};
    for (int i = 0; i < 3; ++i) {
        NsoSegment& s = *segments[i];
        s.file_offset = load<u32>(file, 0x10 + i * 0x10);
        s.memory_offset = load<u32>(file, 0x14 + i * 0x10);
        s.size = load<u32>(file, 0x18 + i * 0x10);
        s.file_size = load<u32>(file, 0x60 + i * 4);
        s.compressed = (flags >> i) & 1;
        s.hash_checked = (flags >> (i + 3)) & 1;
        const auto digest = slice(file, 0xA0 + i * 0x20, 32);
        std::copy(digest.begin(), digest.end(), s.sha256.begin());
    }
    m.bss_size = load<u32>(file, 0x3C);
    const auto id = slice(file, 0x40, 32);
    std::copy(id.begin(), id.end(), m.module_id.begin());
    m.api_info_offset = load<u32>(file, 0x88);
    m.api_info_size = load<u32>(file, 0x8C);
    m.dynstr_offset = load<u32>(file, 0x90);
    m.dynstr_size = load<u32>(file, 0x94);
    m.dynsym_offset = load<u32>(file, 0x98);
    m.dynsym_size = load<u32>(file, 0x9C);

    if (m.text.memory_offset != 0 || m.rodata.memory_offset < m.text.size || m.data.memory_offset < u64{m.rodata.memory_offset} + m.rodata.size)
        fail("{}: segments are not in text, rodata, data order", m.name);
    if (m.text.size % 4) fail("{}: partial instruction at end of text", m.name);
    for (const NsoSegment* s : segments) slice(file, s->file_offset, s->compressed ? s->file_size : s->size);
    m.image.assign(u64{m.data.memory_offset} + m.data.size, 0);
    static constexpr const char* names[3] = {"text", "rodata", "data"};
    for (int i = 0; i < 3; ++i) {
        const NsoSegment& s = *segments[i];
        const std::span<u8> out = std::span(m.image).subspan(s.memory_offset, s.size);
        if (s.compressed) lz4_decompress(slice(file, s.file_offset, s.file_size), out);
        else {
            const auto in = slice(file, s.file_offset, s.size);
            std::copy(in.begin(), in.end(), out.begin());
        }
        // Check every segment whose header carries a hash, whatever the check flag says.
        NsoSegment& seg = *segments[i];
        const bool has_hash = std::any_of(seg.sha256.begin(), seg.sha256.end(), [](u8 b) { return b != 0; });
        seg.hash_checked |= has_hash;
        if (seg.hash_checked && Sha256::of(out) != seg.sha256) fail("{}: {} segment fails its SHA-256 check", m.name, names[i]);
    }
    return m;
}

const char* symbol_type_name(u8 type) {
    switch (type) {
        case 0: return "notype";
        case 1: return "object";
        case 2: return "func";
        case 3: return "section";
        case 4: return "file";
        case 6: return "tls";
        default: return "other";
    }
}

const char* symbol_bind_name(u8 bind) {
    switch (bind) {
        case 0: return "local";
        case 1: return "global";
        case 2: return "weak";
        default: return "other";
    }
}

namespace {

constexpr s64 DT_NULL = 0, DT_PLTRELSZ = 2, DT_HASH = 4, DT_STRTAB = 5, DT_SYMTAB = 6, DT_RELA = 7,
                DT_RELASZ = 8, DT_STRSZ = 10, DT_INIT = 12, DT_FINI = 13, DT_JMPREL = 23,
                DT_INIT_ARRAY = 25, DT_FINI_ARRAY = 26, DT_INIT_ARRAYSZ = 27, DT_FINI_ARRAYSZ = 28, DT_RELRSZ = 35,
                DT_RELR = 36, DT_GNU_HASH = 0x6ffffef5, DT_RELACOUNT = 0x6ffffff9;

const char* tag_name(s64 tag) {
    switch (tag) {
        case DT_PLTRELSZ: return "DT_PLTRELSZ";
        case DT_HASH: return "DT_HASH";
        case DT_STRTAB: return "DT_STRTAB";
        case DT_SYMTAB: return "DT_SYMTAB";
        case DT_RELA: return "DT_RELA";
        case DT_RELASZ: return "DT_RELASZ";
        case DT_STRSZ: return "DT_STRSZ";
        case DT_INIT: return "DT_INIT";
        case DT_FINI: return "DT_FINI";
        case DT_JMPREL: return "DT_JMPREL";
        case DT_INIT_ARRAY: return "DT_INIT_ARRAY";
        case DT_FINI_ARRAY: return "DT_FINI_ARRAY";
        case DT_INIT_ARRAYSZ: return "DT_INIT_ARRAYSZ";
        case DT_FINI_ARRAYSZ: return "DT_FINI_ARRAYSZ";
        case DT_RELR: return "DT_RELR";
        case DT_RELRSZ: return "DT_RELRSZ";
        case DT_GNU_HASH: return "DT_GNU_HASH";
        case DT_RELACOUNT: return "DT_RELACOUNT";
        default: return nullptr;
    }
}

std::string relocation_name(u32 type) {
    switch (type) {
        case 0: return "R_AARCH64_NONE";
        case 257: return "R_AARCH64_ABS64";
        case 1024: return "R_AARCH64_COPY";
        case 1025: return "R_AARCH64_GLOB_DAT";
        case 1026: return "R_AARCH64_JUMP_SLOT";
        case 1027: return "R_AARCH64_RELATIVE";
        case 1028: return "R_AARCH64_TLS_DTPMOD64";
        case 1029: return "R_AARCH64_TLS_DTPREL64";
        case 1030: return "R_AARCH64_TLS_TPREL64";
        case 1031: return "R_AARCH64_TLSDESC";
        case 1032: return "R_AARCH64_IRELATIVE";
        default: return std::format("type_{}", type);
    }
}

class Reader {
public:
    explicit Reader(std::span<const u8> image) : image_(image), module_(image) {}
    u8 u8_at(u64 at) const { return load<u8>(image_, at); }
    u32 u32_at(u64 at) const { return load<u32>(image_, at); }
    u64 u64_at(u64 at) const { return load<u64>(image_, at); }
    std::span<const u8> bytes() const { return image_; }
    Reader through(u64 start, u64 length) const {
        slice(image_, start, length);
        Reader bounded = *this;
        bounded.image_ = image_.first(start + length);
        return bounded;
    }

    u64 uleb(u64& at) const {
        u64 v = 0;
        for (int shift = 0;; shift += 7) {
            const u8 b = u8_at(at++);
            if (shift == 63 && b > 1) fail("DWARF ULEB128 exceeds 64 bits");
            v |= u64{b & 0x7Fu} << shift;
            if (!(b & 0x80)) return v;
        }
    }
    s64 sleb(u64& at) const {
        u64 v = 0;
        int shift = 0;
        u8 b;
        do {
            b = u8_at(at++);
            if (shift == 63 && b != 0 && b != 0x7F) fail("DWARF SLEB128 exceeds 64 bits");
            v |= u64{b & 0x7Fu} << shift;
            shift += 7;
        } while (b & 0x80);
        if (shift < 64 && (b & 0x40)) v |= ~u64{0} << shift;
        return static_cast<s64>(v);
    }
    // DWARF exception-handling pointer encoding; addresses are module offsets.
    u64 encoded(u64& at, u8 enc, u64 datarel_base) const {
        if (enc == 0xFF) return 0;
        const u64 field = at;
        s64 v = 0;
        switch (enc & 0x0F) {
            case 0x00: v = static_cast<s64>(u64_at(at)); at += 8; break;
            case 0x01: v = static_cast<s64>(uleb(at)); break;
            case 0x02: v = load<u16>(image_, at); at += 2; break;
            case 0x03: v = u32_at(at); at += 4; break;
            case 0x04: v = static_cast<s64>(u64_at(at)); at += 8; break;
            case 0x09: v = sleb(at); break;
            case 0x0A: v = load<s16>(image_, at); at += 2; break;
            case 0x0B: v = load<s32>(image_, at); at += 4; break;
            case 0x0C: v = load<s64>(image_, at); at += 8; break;
            default: fail("unsupported DWARF pointer encoding 0x{:02x}", enc);
        }
        u64 address = static_cast<u64>(v);
        if (!address) return 0;
        switch (enc & 0x70) {
            case 0x00: break;
            case 0x10: address += field; break;
            case 0x30: address += datarel_base; break;
            default: fail("unsupported DWARF pointer base 0x{:02x}", enc);
        }
        return (enc & 0x80) ? load<u64>(module_, address) : address;
    }

private:
    std::span<const u8> image_;
    std::span<const u8> module_;
};

struct Cie {
    u8 fde_encoding = 0;
    u8 lsda_encoding = 0xFF;
    bool has_augmentation_data = false;
};

Cie parse_cie(const Reader& image, u64 at) {
    const u32 length = image.u32_at(at);
    if (length == 0xFFFFFFFF) fail("64-bit CIE records are not supported");
    at += 4;
    const Reader r = image.through(at, length);
    if (r.u32_at(at) != 0) fail("FDE points at a non-CIE record");
    at += 4;
    const u8 version = r.u8_at(at++);
    std::string augmentation;
    while (const u8 c = r.u8_at(at++)) augmentation += static_cast<char>(c);
    if (version == 4) {
        if (r.u8_at(at++) != 8 || r.u8_at(at++) != 0) fail("unsupported CIE address or segment size");
    } else if (version != 1 && version != 3) fail("unsupported CIE version {}", version);
    if (augmentation == "eh") { r.u64_at(at); at += 8; }
    else if (!augmentation.empty() && augmentation.front() != 'z') fail("unsupported CIE augmentation '{}'", augmentation);
    r.uleb(at);
    r.sleb(at);
    if (version == 1) r.u8_at(at++);
    else r.uleb(at);
    Cie cie;
    if (!augmentation.empty() && augmentation[0] == 'z') {
        cie.has_augmentation_data = true;
        const u64 size = r.uleb(at);
        const Reader aug = r.through(at, size);
        for (size_t i = 1; i < augmentation.size(); ++i) {
            switch (augmentation[i]) {
                case 'R': cie.fde_encoding = aug.u8_at(at++); break;
                case 'L': cie.lsda_encoding = aug.u8_at(at++); break;
                case 'P': {
                    const u8 enc = aug.u8_at(at++);
                    aug.encoded(at, enc & 0x0F, 0);  // skip the personality pointer, including indirect forms
                    break;
                }
                case 'S': case 'B': break;
                default: fail("unsupported CIE augmentation '{}'", augmentation);
            }
        }
    }
    return cie;
}

// Landing pads named by one exception table (LSDA). Handlers are reached only by the unwinder, never by
// a branch, so the translator needs them as extra entry points of their function.
void parse_lsda(const Reader& r, u64 lsda, u64 function_start, std::vector<u64>& pads) {
    u64 at = lsda;
    const u8 lp_enc = r.u8_at(at++);
    u64 lp_start = function_start;
    if (lp_enc != 0xFF) lp_start = r.encoded(at, lp_enc, 0);
    const u8 type_enc = r.u8_at(at++);
    if (type_enc != 0xFF) r.uleb(at);  // offset of the type table
    const u8 site_enc = r.u8_at(at++);
    const u64 length = r.uleb(at);
    const Reader sites = r.through(at, length);
    const u64 end = at + length;
    while (at < end) {
        sites.encoded(at, site_enc & 0x0F, 0);  // call-site start
        sites.encoded(at, site_enc & 0x0F, 0);  // call-site length
        const u64 pad = sites.encoded(at, site_enc & 0x0F, 0);
        sites.uleb(at);  // action
        if (pad != 0) pads.push_back(lp_start + pad);
    }
}

UnwindInfo parse_unwind(const Reader& r, u64 hdr, u64 hdr_end) {
    UnwindInfo info;
    if (hdr == hdr_end) return info;
    const Reader header = r.through(hdr, hdr_end - hdr);
    info.present = true;
    u64 at = hdr;
    if (r.u8_at(at) != 1) fail(".eh_frame_hdr version {} is not supported", r.u8_at(at));
    const u8 frame_enc = header.u8_at(at + 1), count_enc = header.u8_at(at + 2), table_enc = header.u8_at(at + 3);
    if (frame_enc == 0xFF) fail("missing .eh_frame pointer");
    at += 4;
    info.eh_frame_start = header.encoded(at, frame_enc, hdr);
    // The records are length-prefixed and end with a zero length.
    for (u64 q = info.eh_frame_start;; ) {
        const u32 length = r.u32_at(q);
        if (length == 0xFFFFFFFF) fail("64-bit unwind records are not supported");
        if (length == 0) {
            info.eh_frame_end = q + 4;
            break;
        }
        q += 4 + u64{length};
    }
    info.fde_count = header.encoded(at, count_enc, hdr);
    if (info.fde_count && table_enc == 0xFF) fail("missing FDE search table");
    std::map<u64, Cie> cies;
    for (u64 i = 0; i < info.fde_count; ++i) {
        const u64 start = header.encoded(at, table_enc, hdr);
        const u64 fde = header.encoded(at, table_enc, hdr);
        info.starts.push_back(start);
        u64 p = fde + 4;
        if (fde < info.eh_frame_start || fde >= info.eh_frame_end - 4) fail("FDE outside .eh_frame");
        const Reader record = r.through(p, r.u32_at(fde));
        const u64 cie_at = p - record.u32_at(p);
        if (cie_at < info.eh_frame_start || cie_at >= fde) fail("CIE outside .eh_frame");
        p += 4;
        auto it = cies.find(cie_at);
        if (it == cies.end()) it = cies.emplace(cie_at, parse_cie(r, cie_at)).first;
        const Cie& cie = it->second;
        const u64 pc_begin = record.encoded(p, cie.fde_encoding, hdr);
        if (pc_begin != start) fail("FDE at 0x{:x} starts at 0x{:x}, but the search table says 0x{:x}", fde, pc_begin, start);
        const u64 range = record.encoded(p, cie.fde_encoding & 0x0F, hdr);
        info.covered_bytes += range;
        u64 lsda = 0;
        if (cie.has_augmentation_data) {
            const u64 size = record.uleb(p);
            const Reader aug = record.through(p, size);
            if (cie.lsda_encoding != 0xFF) lsda = aug.encoded(p, cie.lsda_encoding, hdr);
        }
        if (lsda != 0) {
            ++info.fdes_with_lsda;
            parse_lsda(r, lsda, start, info.landing_pads);
        }
        info.fdes.push_back({start, range, lsda});
    }
    std::sort(info.landing_pads.begin(), info.landing_pads.end());
    info.landing_pads.erase(std::unique(info.landing_pads.begin(), info.landing_pads.end()), info.landing_pads.end());
    return info;
}

// Every relocation of the module in file order: DT_RELA, DT_JMPREL, then DT_RELR.
std::vector<Relocation> parse_relocations(const Reader& r, u64 rela, u64 rela_size, u64 jmprel, u64 jmprel_size, u64 relr, u64 relr_size) {
    std::vector<Relocation> out;
    auto read_rela = [&](u64 table, u64 size, Relocation::Table kind) {
        if (size % 24 || (!table && size)) fail("invalid RELA table length or address");
        slice(r.bytes(), table, size);
        for (u64 at = table; at < table + size; at += 24) {
            const u64 info = r.u64_at(at + 8);
            out.push_back({r.u64_at(at), static_cast<u32>(info), static_cast<u32>(info >> 32), static_cast<s64>(r.u64_at(at + 16)), kind});
        }
    };
    read_rela(rela, rela_size, Relocation::Table::Rela);
    read_rela(jmprel, jmprel_size, Relocation::Table::Plt);
    if (relr_size % 8 || (!relr && relr_size)) fail("invalid RELR table length or address");
    slice(r.bytes(), relr, relr_size);
    if (relr) {
        u64 where = 0;
        auto relative = [&](u64 place) {
            out.push_back({place, R_AARCH64_RELATIVE, 0, static_cast<s64>(r.u64_at(place)), Relocation::Table::Relr});
        };
        for (u64 at = relr; at < relr + relr_size; at += 8) {
            const u64 entry = r.u64_at(at);
            if ((entry & 1) == 0) {
                where = entry;
                relative(where);
                where += 8;
            } else {
                if (at == relr) fail("RELR bitmap precedes its base address");
                for (u64 bit = 1; bit < 64; ++bit)
                    if ((entry >> bit) & 1) relative(where + (bit - 1) * 8);
                where += 63 * 8;
            }
        }
    }
    return out;
}

}  // namespace

ModuleInfo analyze_module(const NsoModule& m) {
    const Reader r(m.image);
    ModuleInfo info;
    info.mod0_offset = r.u32_at(4);
    const u64 mod0 = info.mod0_offset;
    if (c_string(slice(m.image, mod0, 4)) != "MOD0") fail("{}: no MOD0 header", m.name);
    auto rel = [&](u64 field) { return static_cast<u64>(static_cast<s64>(mod0) + load<s32>(m.image, mod0 + field)); };
    info.dynamic = rel(4);
    info.bss_start = rel(8);
    info.bss_end = rel(12);
    info.eh_frame_hdr = rel(16);
    info.eh_frame_hdr_end = rel(20);
    info.module_object = rel(24);

    std::map<s64, u64> tags;
    for (u64 at = info.dynamic;; at += 16) {
        const s64 tag = static_cast<s64>(r.u64_at(at));
        if (tag == DT_NULL) break;
        tags[tag] = r.u64_at(at + 8);
        if (const char* name = tag_name(tag)) info.dynamic_tags[name] = tags[tag];
    }
    auto tag = [&](s64 t) -> u64 { const auto it = tags.find(t); return it == tags.end() ? 0 : it->second; };

    // Homebrew linkers can leave both NSO extents empty. The SysV hash chain count is
    // the number of dynamic symbols, including STN_UNDEF.
    const u64 symtab = tag(DT_SYMTAB), strtab = tag(DT_STRTAB), strsz = tag(DT_STRSZ);
    const bool elf_only = !m.dynsym_size && !m.dynstr_size;
    u64 symbol_count = m.dynsym_size / 24;
    if (elf_only) {
        if (const auto hash = tag(DT_HASH)) symbol_count = r.u32_at(hash + 4);
        else if (strtab > symtab && (strtab - symtab) % 24 == 0) symbol_count = (strtab - symtab) / 24;
        else fail("{}: no dynamic symbol extent", m.name);
    } else if (symtab != m.rodata.memory_offset + u64{m.dynsym_offset} ||
               strtab != m.rodata.memory_offset + u64{m.dynstr_offset} || strsz > m.dynstr_size ||
               u64{m.dynstr_offset} + m.dynstr_size > m.rodata.size) {
        fail("{}: dynamic tables disagree with the NSO header", m.name);
    }
    const auto inside = [&](u64 at, u64 size) { return at >= m.rodata.memory_offset && size <= m.rodata.size && at - m.rodata.memory_offset <= m.rodata.size - size; };
    if (m.dynsym_size % 24 || !inside(symtab, symbol_count * 24) || !inside(strtab, strsz))
        fail("{}: invalid dynamic symbol or string table extent", m.name);
    const auto strings = slice(m.image, strtab, strsz);
    if (!strings.empty() && (strings.front() || strings.back())) fail("{}: unterminated dynamic string table", m.name);
    for (u64 i = 1; i < symbol_count; ++i) {
        const u64 at = symtab + i * 24;
        ElfSymbol s;
        const u32 name = r.u32_at(at);
        if (name >= strings.size()) fail("{}: symbol name out of range", m.name);
        s.name = std::string(c_string(strings.subspan(name)));
        s.type = r.u8_at(at + 4) & 0xF;
        s.bind = r.u8_at(at + 4) >> 4;
        s.other = r.u8_at(at + 5);
        s.section = load<u16>(m.image, at + 6);
        s.value = r.u64_at(at + 8);
        s.size = r.u64_at(at + 16);
        info.symbols.push_back(std::move(s));
    }

    info.relocation_table = parse_relocations(r, tag(DT_RELA), tag(DT_RELASZ), tag(DT_JMPREL), tag(DT_PLTRELSZ), tag(DT_RELR), tag(DT_RELRSZ));
    for (const Relocation& reloc : info.relocation_table)
        ++info.relocations[reloc.table == Relocation::Table::Relr ? "R_AARCH64_RELATIVE (RELR)" : relocation_name(reloc.type)];
    info.unwind = parse_unwind(r, info.eh_frame_hdr, info.eh_frame_hdr_end);

    if (m.api_info_size) {
        if (u64{m.api_info_offset} + m.api_info_size > m.rodata.size) fail("{}: API info outside rodata", m.name);
        const auto api = slice(m.image, m.rodata.memory_offset + u64{m.api_info_offset}, m.api_info_size);
        for (u64 at = 0; at < api.size();) {
            const std::string_view s = c_string(api.subspan(at));
            if (!s.empty()) info.api_info.emplace_back(s);
            at += s.size() + 1;
        }
    }

    // .rodata usually starts with {u32 0, u32 length, path}: the module's build path.
    const u64 ro = m.rodata.memory_offset;
    if (m.rodata.size >= 8 && r.u32_at(ro) == 0) {
        const u32 length = r.u32_at(ro + 4);
        if (length > 0 && length < 0x300 && length <= m.rodata.size - 8) {
            const std::string_view path = c_string(slice(m.image, ro + 8, length));
            if (std::all_of(path.begin(), path.end(), [](char c) { return c >= 0x20 && c < 0x7F; })) info.module_path = path;
        }
    }
    return info;
}

}  // namespace ttyd
