#pragma once
// Static linking of the translated modules (DESIGN.txt section 2): each module gets its fixed guest
// address, every import is resolved across modules in load order the way rtld does, and every
// relocation is applied. The result is the image the generated code is built from.
//
// Load order is main, subsdk0, sdk. subsdk0 is never placed or loaded: the symbols it exports
// resolve main's movie:: imports to native bindings.
//
// Resolution follows rtld's own code (nnrtld, disassembled from the extracted rtld module). Every
// ABS64, GLOB_DAT and JUMP_SLOT relocation names a dynamic symbol. A symbol with default visibility
// is looked up by name through all loaded modules in load order, and the first module that defines
// it wins, even when the relocating module defines the symbol itself (ELF interposition). A symbol
// with another visibility is looked up in the relocating module only. A weak symbol nothing defines
// resolves to 0; any other unresolved symbol is an error here (rtld only warns).

#include <map>
#include <set>

#include "common/file.h"
#include "common/json.h"
#include "cpu/layout.h"
#include "recompiler/nso.h"

namespace ttyd {

enum class SymbolKind : u8 {
    Local,     // defined by the module itself and bound to its own definition
    Module,    // defined by a translated module: a guest address in that module
    Binding,   // native code: an address in the bindings range
    WeakNull,  // weak and defined nowhere: 0
};

struct Binding {
    u64 index = 0;
    u64 address = 0;
    std::string symbol;
    std::string provider;                  // module that exports it ("subsdk0"), or the translated module marked native
    std::string reason;                    // "unloaded module" or "marked native"
    std::vector<std::string> imported_by;  // translated modules that import it
};

struct LinkedModule {
    NsoModule nso;    // `image` holds the relocated segments (text, rodata and data); bss is sized, not stored
    ModuleInfo info;
    u64 base = 0;
    // Resolution of every dynamic symbol, indexed like ModuleInfo::symbols (dynamic symbol index minus 1).
    std::vector<u64> symbol_value;  // guest address, 0 for WeakNull
    std::vector<SymbolKind> symbol_kind;
    std::map<std::string, u64> relocations_applied;  // count by relocation type name
    std::map<std::string, u64> weak_null_relocations;  // symbol -> relocations that resolved to 0
    u64 weak_null_nonzero_places = 0;  // weak-null relocations whose place held a non-zero value before linking

    u64 guest(u64 offset) const { return base + offset; }
    u64 text_size() const { return nso.text.size; }
    u64 image_size() const { return nso.image.size(); }  // bytes stored (up to the end of .data)
    u64 memory_size() const { return nso.image_end(); }  // including bss
};

// A symbol a module defines itself, but that its relocations bind elsewhere (or would, on the console).
struct Interposition {
    std::string symbol;
    std::string module;    // the module whose relocations name the symbol
    std::string bound_to;  // the module rtld's lookup finds first
    bool loaded = true;    // false: bound_to is not loaded here, so the module keeps its own definition
    std::string content;   // unloaded only: "identical", "different" or "not comparable" (the two definitions' bytes)
};

struct LinkedProgram {
    layout::GuestLayout layout;
    std::vector<LinkedModule> modules;  // translated modules in load order (main, sdk)
    std::vector<Binding> bindings;      // sorted by symbol; the index is the position in the bindings range
    std::vector<Interposition> interpositions;
    u64 duplicate_relocation_places = 0;

    const LinkedModule* find(std::string_view name) const;
    const Binding* binding_at(u64 address) const;  // null when no binding lives there
};

// One module as the linker sees it, in load order.
struct LinkInput {
    NsoModule nso;
    ModuleInfo info;
    bool translated = false;  // placed in the arena and relocated; false: only its exports are used
};

// `native_exports` names exported symbols (of any module) that must resolve to a native binding for
// importers, as if they were exported by an unloaded module. Fails on an import that nothing defines
// and that is not weak.
LinkedProgram link_program(std::vector<LinkInput> inputs, const std::set<std::string>& native_exports);

// Writes <dir>/<module>.image for each translated module.
void write_linked_images(const LinkedProgram& program, const fs::path& dir);
// Layout, bindings and relocation results as JSON (data/local/recompiler/layout.json).
void describe_layout(const LinkedProgram& program, JsonWriter& json);

}  // namespace ttyd
