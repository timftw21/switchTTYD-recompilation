#include "recompiler/link.h"

#include <unordered_map>

#include "common/sha256.h"

namespace ttyd {

namespace {

constexpr u16 kShnAbs = 0xFFF1, kShnCommon = 0xFFF2;
constexpr u8 kSttFile = 4;

struct Export {
    size_t module = 0;  // index into the input list
    u64 value = 0, size = 0;
    bool absolute = false;
};

const char* relocation_type_name(u32 type) {
    switch (type) {
        case R_AARCH64_NONE: return "R_AARCH64_NONE";
        case R_AARCH64_ABS64: return "R_AARCH64_ABS64";
        case R_AARCH64_GLOB_DAT: return "R_AARCH64_GLOB_DAT";
        case R_AARCH64_JUMP_SLOT: return "R_AARCH64_JUMP_SLOT";
        case R_AARCH64_RELATIVE: return "R_AARCH64_RELATIVE";
        default: return "other";
    }
}

// What a dynamic symbol of a translated module resolves to.
struct Decision {
    SymbolKind kind = SymbolKind::WeakNull;
    u64 value = 0;
    std::string binding;  // Binding: the symbol name
};

// rtld skips file symbols and common symbols when it searches, and only a symbol with a section is a definition.
bool is_definition(const ElfSymbol& s) { return s.defined() && s.type != kSttFile && s.section != kShnCommon && !s.name.empty(); }

std::string compare_definitions(const LinkInput& a, const ElfSymbol& sa, const LinkInput& b, const Export& eb) {
    if (sa.section == kShnAbs || eb.absolute || sa.size == 0 || sa.size != eb.size) return "not comparable";
    if (sa.value > a.nso.image.size() || sa.size > a.nso.image.size() - sa.value ||
        eb.value > b.nso.image.size() || eb.size > b.nso.image.size() - eb.value) return "not comparable";
    return std::memcmp(a.nso.image.data() + sa.value, b.nso.image.data() + eb.value, sa.size) == 0 ? "identical" : "different";
}

}  // namespace

const LinkedModule* LinkedProgram::find(std::string_view name) const {
    for (const LinkedModule& m : modules)
        if (m.nso.name == name) return &m;
    return nullptr;
}

const Binding* LinkedProgram::binding_at(u64 address) const {
    const u64 index = layout.binding_index(address);
    return index < bindings.size() ? &bindings[index] : nullptr;
}

LinkedProgram link_program(std::vector<LinkInput> inputs, const std::set<std::string>& native_exports) {
    LinkedProgram program;

    // Place the translated modules in load order.
    std::vector<u64> sizes;
    for (const LinkInput& in : inputs)
        if (in.translated) sizes.push_back(in.nso.image_end());
    program.layout = layout::compute_layout(sizes);

    std::vector<std::string> names;  // input names
    for (const LinkInput& in : inputs) names.push_back(in.nso.name);
    std::vector<int> placement(inputs.size(), -1);  // input index -> index in program.modules
    {
        int next = 0;
        for (size_t i = 0; i < inputs.size(); ++i)
            if (inputs[i].translated) placement[i] = next++;
    }
    auto base_of = [&](size_t input) { return program.layout.modules[static_cast<size_t>(placement[input])].base; };

    // Definitions by name, in load order. The first one wins, weak or not, as in rtld's lookup.
    std::unordered_map<std::string, std::vector<Export>> exports;
    for (size_t i = 0; i < inputs.size(); ++i)
        for (const ElfSymbol& s : inputs[i].info.symbols)
            if (is_definition(s) && s.bind != 0 && (s.other & 3) != 1 && (s.other & 3) != 2)
                exports[s.name].push_back({i, s.value, s.size, s.section == kShnAbs});

    // Pass 1: decide what every dynamic symbol of a translated module resolves to.
    std::map<std::string, Binding> bindings;  // by symbol
    std::vector<std::string> unresolved;
    std::vector<std::vector<Decision>> decisions(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (!inputs[i].translated) continue;
        const auto& symbols = inputs[i].info.symbols;
        std::vector<bool> referenced(symbols.size(), false);
        for (const Relocation& r : inputs[i].info.relocation_table)
            if (r.symbol != 0 && r.symbol <= symbols.size()) referenced[r.symbol - 1] = true;
        std::set<std::string> interposed;
        decisions[i].resize(symbols.size());
        for (size_t j = 0; j < symbols.size(); ++j) {
            const ElfSymbol& s = symbols[j];
            Decision& d = decisions[i][j];
            const bool own = is_definition(s);
            const bool local_only = s.bind == 0 || (s.other & 3) != 0;
            const u64 own_value = s.section == kShnAbs ? s.value : base_of(i) + s.value;
            const Export* first = nullptr;
            if (local_only) {
                if (s.defined() && s.section != kShnCommon) {
                    d = {SymbolKind::Local, own_value, {}};
                    continue;
                }
            } else if (const auto it = exports.find(s.name); it != exports.end()) {
                first = &it->second.front();
            }
            if (!first) {
                if (s.bind != 2 && !s.name.empty()) unresolved.push_back(std::format("{}: {}", names[i], s.name));
                d = {SymbolKind::WeakNull, 0, {}};  // rtld stores 0 for a weak symbol it cannot find
                continue;
            }
            const bool provider_loaded = inputs[first->module].translated;
            if (!provider_loaded && own) {
                // The console would bind this to the unloaded module's copy. Here the module keeps its own.
                d = {SymbolKind::Local, own_value, {}};
                if (referenced[j] && interposed.insert(s.name).second)
                    program.interpositions.push_back({s.name, names[i], names[first->module], false,
                                                      compare_definitions(inputs[i], s, inputs[first->module], *first)});
                continue;
            }
            if (!provider_loaded || native_exports.contains(s.name)) {
                d = {SymbolKind::Binding, 0, s.name};
                Binding& b = bindings[s.name];
                b.symbol = s.name;
                b.provider = names[first->module];
                b.reason = provider_loaded ? "marked native" : "unloaded module";
                if (std::find(b.imported_by.begin(), b.imported_by.end(), names[i]) == b.imported_by.end()) b.imported_by.push_back(names[i]);
                continue;
            }
            d = {first->module == i ? SymbolKind::Local : SymbolKind::Module, first->absolute ? first->value : base_of(first->module) + first->value, {}};
            if (own && first->module != i && referenced[j] && interposed.insert(s.name).second)
                program.interpositions.push_back({s.name, names[i], names[first->module], true, {}});
        }
    }
    if (!unresolved.empty()) {
        std::string list;
        for (size_t k = 0; k < unresolved.size() && k < 5; ++k) list += (k ? ", " : "") + unresolved[k];
        fail("{} imports resolve to nothing and are not weak, for example {}", unresolved.size(), list);
    }

    // Binding addresses: one per symbol, in name order.
    for (auto& [name, b] : bindings) {
        b.index = program.bindings.size();
        constexpr u64 kImportSlots = layout::kBindingCapacity - layout::kRuntimeEntrySlots - layout::kServiceEntrySlots;
        if (b.index >= kImportSlots) fail("more than {} bindings", kImportSlots);
        b.address = program.layout.binding_address(b.index);
        program.bindings.push_back(b);
    }

    // Pass 2: symbol values and the relocated image of each translated module.
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (!inputs[i].translated) continue;
        LinkedModule m;
        m.nso = std::move(inputs[i].nso);
        m.info = std::move(inputs[i].info);
        m.base = base_of(i);
        const auto& symbols = m.info.symbols;
        m.symbol_value.assign(symbols.size(), 0);
        m.symbol_kind.assign(symbols.size(), SymbolKind::WeakNull);
        for (size_t j = 0; j < symbols.size(); ++j) {
            const Decision& d = decisions[i][j];
            m.symbol_kind[j] = d.kind;
            m.symbol_value[j] = d.kind == SymbolKind::Binding ? bindings.at(d.binding).address : d.value;
        }

        std::vector<u8>& image = m.nso.image;
        std::vector<u64> places;
        places.reserve(m.info.relocation_table.size());
        for (const Relocation& r : m.info.relocation_table) {
            if (r.type == R_AARCH64_NONE) continue;
            if (r.offset % 8 != 0 || r.offset > image.size() || image.size() - r.offset < 8)
                fail("{}: relocation at 0x{:x} is outside the image", m.nso.name, r.offset);
            if (r.offset < m.nso.text.size) fail("{}: relocation at 0x{:x} is inside .text", m.nso.name, r.offset);
            u64 value = 0;
            if (r.type == R_AARCH64_RELATIVE) {
                value = m.base + static_cast<u64>(r.addend);
            } else if (r.type == R_AARCH64_ABS64 || r.type == R_AARCH64_GLOB_DAT || r.type == R_AARCH64_JUMP_SLOT) {
                if (r.symbol == 0 || r.symbol > symbols.size()) fail("{}: relocation at 0x{:x} names symbol {}", m.nso.name, r.offset, r.symbol);
                value = m.symbol_value[r.symbol - 1] + static_cast<u64>(r.addend);
                if (m.symbol_kind[r.symbol - 1] == SymbolKind::WeakNull) {
                    m.weak_null_relocations[symbols[r.symbol - 1].name]++;
                    if (load<u64>(image.data() + r.offset) != 0) ++m.weak_null_nonzero_places;
                }
            } else {
                fail("{}: unsupported relocation type {} at 0x{:x}", m.nso.name, r.type, r.offset);
            }
            std::memcpy(image.data() + r.offset, &value, 8);
            m.relocations_applied[relocation_type_name(r.type)]++;
            places.push_back(r.offset);
        }
        std::sort(places.begin(), places.end());
        for (size_t k = 1; k < places.size(); ++k)
            if (places[k] == places[k - 1]) ++program.duplicate_relocation_places;

        program.modules.push_back(std::move(m));
    }
    return program;
}

void write_linked_images(const LinkedProgram& program, const fs::path& dir) {
    for (const LinkedModule& m : program.modules) write_file(dir / (m.nso.name + ".image"), m.nso.image);
}

void describe_layout(const LinkedProgram& program, JsonWriter& json) {
    auto addr = [](u64 v) { return std::format("0x{:016x}", v); };
    json.begin_object();
    json.key("arena").begin_object();
    json.field("base", addr(layout::kArenaBase)).field("size", layout::kArenaSize).field("end", addr(layout::kArenaEnd));
    json.field("note", "256 GiB inside Horizon's 39-bit application address space; guest pointers equal host pointers");
    json.end_object();
    json.field("module_alignment", layout::kModuleAlignment);
    json.key("modules").begin_array();
    for (size_t i = 0; i < program.modules.size(); ++i) {
        const LinkedModule& m = program.modules[i];
        const layout::ModulePlacement& place = program.layout.modules[i];
        json.begin_object();
        json.field("name", m.nso.name).field("module_id", m.nso.module_id_text());
        json.field("base", addr(place.base)).field("size", place.size).field("end", addr(place.end()));
        json.field("image_file", m.nso.name + ".image").field("image_bytes", m.image_size());
        json.field("image_sha256", hex(Sha256::of(m.nso.image)));
        json.key("segments").begin_object();
        const std::pair<const char*, const NsoSegment*> segments[] = {{"text", &m.nso.text}, {"rodata", &m.nso.rodata}, {"data", &m.nso.data}};
        for (const auto& [name, s] : segments) {
            json.key(name).begin_object();
            json.field("offset", std::format("0x{:08x}", s->memory_offset)).field("size", s->size);
            json.field("start", addr(place.base + s->memory_offset)).field("end", addr(place.base + s->memory_offset + s->size));
            json.end_object();
        }
        json.key("bss").begin_object();
        json.field("offset", std::format("0x{:08x}", u64{m.nso.data.memory_offset} + m.nso.data.size)).field("size", m.nso.bss_size);
        json.field("start", addr(place.base + m.nso.data.memory_offset + m.nso.data.size)).field("end", addr(place.end())).field("stored", false);
        json.end_object();
        json.end_object();
        json.key("relocations_applied").begin_object();
        for (const auto& [type, n] : m.relocations_applied) json.field(type, n);
        json.end_object();
        std::map<std::string, u64> by_kind;
        for (const SymbolKind k : m.symbol_kind) {
            const char* name = k == SymbolKind::Local ? "own_definition" : k == SymbolKind::Module ? "other_module" : k == SymbolKind::Binding ? "binding" : "weak_null";
            by_kind[name]++;
        }
        json.key("symbols").begin_object();
        for (const auto& [kind, n] : by_kind) json.field(kind, n);
        json.end_object();
        json.field("weak_null_places_not_zero_before_linking", m.weak_null_nonzero_places);
        json.key("weak_null_imports").begin_array();
        for (const auto& [name, n] : m.weak_null_relocations)
            json.begin_object().field("symbol", name).field("relocations", n).end_object();
        json.end_array();
        json.end_object();
    }
    json.end_array();
    json.key("bindings").begin_object();
    json.field("base", addr(program.layout.bindings_base)).field("end", addr(program.layout.bindings_end));
    json.field("stride", layout::kBindingStride).field("capacity", layout::kBindingCapacity).field("count", program.bindings.size());
    json.field("note", "addresses are never stored or executed; dispatch maps them to native code");
    json.key("entries").begin_array();
    for (const Binding& b : program.bindings) {
        json.begin_object().field("index", b.index).field("address", addr(b.address)).field("symbol", b.symbol);
        json.field("provider", b.provider).field("reason", b.reason);
        json.key("imported_by").begin_array();
        for (const auto& name : b.imported_by) json.value(name);
        json.end_array();
        json.end_object();
    }
    json.end_array();
    json.end_object();
    json.field("duplicate_relocation_places", program.duplicate_relocation_places);
    json.field("resolution_rule", "rtld: default-visibility symbols resolve to the first definition in load order (main, subsdk0, sdk); other visibilities to the module's own; weak and undefined resolves to 0");
    json.key("rebound_symbols").begin_array();
    for (const Interposition& x : program.interpositions) {
        json.begin_object().field("symbol", x.symbol).field("module", x.module).field("rtld_binds_to", x.bound_to);
        json.field("bound_here_to", x.loaded ? x.bound_to : x.module);
        if (!x.loaded) json.field("copies", x.content);
        json.end_object();
    }
    json.end_array();
    json.end_object();
}

}  // namespace ttyd
