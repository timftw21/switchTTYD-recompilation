// The NVN function table: nvnBootstrapLoader, nvnDeviceGetProcAddress and the 534 native entries behind them (see nvn.h).
//
// Every name of the console's table has an entry at a fixed address (cpu/service_entries.h). What an entry does when called:
//   native           the function registered with NVN_FN in one of the nvn_*.cpp files runs
//   driver original  the driver's own translated function runs, for the names that are pure state (builders, state objects)
//   missing          the run stops (UnimplementedBinding) with the NVN name, the caller and the thread
// The address of a name can always be asked for: only calling a missing entry stops the run.

#include <algorithm>
#include <format>
#include <map>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cpu/dispatch.h"
#include "cpu/service_entries.h"
#include "graphics/nvn_internal.h"
#include "system/bindings.h"

namespace ttyd {

namespace {

struct Registration {
    NvnImpl native = nullptr;
    bool driver_original = false;
};

// Registration happens before main, from the registrars of each nvn_*.cpp; the map exists by then (function-local static).
std::map<std::string, Registration, std::less<>>& registrations() {
    static std::map<std::string, Registration, std::less<>> map;
    return map;
}

// One slot per name: what to run, and how often it ran.
struct Slot {
    NvnImpl native = nullptr;
    GuestFn driver = nullptr;
    std::atomic<u64> calls{0};
};
Slot g_slots[kNvnFunctionCount];
const char* g_entry_names[kNvnFunctionCount];
GuestFn g_entry_functions[kNvnFunctionCount];
u64 g_sdk_base = 0;

// The sdk module's guest base (0 before the tables are installed).
u64 sdk_base() {
    const GuestTables* tables = tables_installed();
    if (!tables) return 0;
    for (size_t i = 0; i < tables->module_count; ++i)
        if (std::strcmp(tables->modules[i].name, "sdk") == 0) return tables->modules[i].base;
    return 0;
}

[[noreturn]] void missing(Context& c, u32 index) {
    static thread_local char text[160];
    std::snprintf(text, sizeof text, "nvn%s has no native implementation yet", kNvnFunctionNames[index].name);
    guest_stop(c, StopReason::UnimplementedBinding, service_entry_address(index), 0, text);
}

template <size_t I>
void entry(Context& c) {
    Slot& slot = g_slots[I];
    slot.calls.fetch_add(1, std::memory_order_relaxed);
    if (slot.native) {
        FpScope fp(c, FpDomain::Host);
        return slot.native(c);
    }
    if (slot.driver) {
        FpScope fp(c, FpDomain::Guest);
        return slot.driver(c);
    }
    missing(c, static_cast<u32>(I));
}

template <size_t... I>
constexpr std::array<GuestFn, sizeof...(I)> make_entries(std::index_sequence<I...>) {
    return {&entry<I>...};
}
const std::array<GuestFn, kNvnFunctionCount> kEntries = make_entries(std::make_index_sequence<kNvnFunctionCount>{});

}  // namespace

NvnRegistrar::NvnRegistrar(const char* name, NvnImpl fn) { registrations()[name].native = fn; }
NvnDriverRegistrar::NvnDriverRegistrar(std::initializer_list<const char*> names) {
    for (const char* name : names) registrations()[name].driver_original = true;
}

int nvn_find(std::string_view name) {
    const NvnFunctionName* end = kNvnFunctionNames + kNvnFunctionCount;
    const NvnFunctionName* it = std::lower_bound(kNvnFunctionNames, end, name, [](const NvnFunctionName& n, std::string_view v) { return std::string_view(n.name) < v; });
    return it != end && name == it->name ? static_cast<int>(it - kNvnFunctionNames) : -1;
}

const char* nvn_name(u32 index) { return index < kNvnFunctionCount ? kNvnFunctionNames[index].name : "?"; }

u64 nvn_driver_address(u32 index) { return g_sdk_base + kNvnFunctionNames[index].driver; }

u64 nvn_sdk_base() { return g_sdk_base; }

void nvn_call_driver(Context& c, u32 index) {
    const GuestFn fn = dispatch_find(nvn_driver_address(index));
    if (!fn) guest_stop(c, StopReason::DispatchMiss, c.x[30], nvn_driver_address(index), "an NVN driver function is not translated");
    FpScope fp(c, FpDomain::Guest);
    fn(c);
}

u64 nvn_driver_call(Context& c, u64 offset, std::initializer_list<u64> args) {
    const u64 address = g_sdk_base + offset;
    const GuestFn fn = dispatch_find(address);
    if (!fn) guest_stop(c, StopReason::DispatchMiss, c.x[30], address, "a driver function is not translated");
    // The caller's own registers: only the caller-saved ones change, which any callee may do (the same as guest_call). The return address
    // is the caller's own: it is put back, so a stop after the call reports who called the NVN function, not the call made here.
    const u64 caller = c.x[30];
    unsigned i = 0;
    for (const u64 a : args) c.x[i++] = a;
    c.x[30] = runtime_entry_address(0);
    FpScope fp(c, FpDomain::Guest);
    fn(c);
    c.x[30] = caller;
    return c.x[0];
}

u64 nvn_driver_value(Context& c, std::string_view name, std::initializer_list<u64> args) {
    const int index = nvn_find(name);
    if (index < 0) guest_stop(c, StopReason::DispatchMiss, c.x[30], 0, "nvn_driver_value: not an NVN name");
    return nvn_driver_call(c, kNvnFunctionNames[index].driver, args);
}

std::string nvn_table_difference(const NvnFunctionName* table, u32 count) {
    // Where the driver keeps its table in the sdk module (the lookup at sdk 0x455010 reads them): the names as one blob of NUL-ended
    // strings, a u32 offset of each name in the blob, and the pointer of each name's function (a relocated value in the loaded image).
    constexpr u64 kNameBlob = 0xb34373, kNameOffsets = 0xb37cdc, kFunctionPointers = 0xd03428;
    const u64 base = sdk_base();
    if (base == 0) return "the sdk module is not loaded";
    const char* blob = reinterpret_cast<const char*>(base + kNameBlob);
    const u32* offsets = reinterpret_cast<const u32*>(base + kNameOffsets);
    const u64* pointers = reinterpret_cast<const u64*>(base + kFunctionPointers);
    const u64 blob_size = kNameOffsets - kNameBlob;
    u64 expected_start = 0;  // the names follow each other in the blob
    for (u32 i = 0; i < count; ++i) {
        if (i > 0 && std::strcmp(table[i - 1].name, table[i].name) >= 0)
            return std::format("name {} (\"{}\") does not sort after name {} (\"{}\"): the lookup is a binary search", i, table[i].name, i - 1, table[i - 1].name);
        if (offsets[i] >= blob_size) return std::format("name {}: the driver's offset 0x{:x} is outside its string blob", i, offsets[i]);
        const char* driver_name = blob + offsets[i];
        if (std::strcmp(driver_name, table[i].name) != 0) return std::format("name {}: the driver's table has \"{}\", nvn_names.cpp has \"{}\"", i, driver_name, table[i].name);
        if (offsets[i] != expected_start) return std::format("name {} (\"{}\"): the driver's blob has it at 0x{:x}, after name {} it would be at 0x{:x}", i, table[i].name, offsets[i], i - 1, expected_start);
        expected_start = offsets[i] + std::strlen(driver_name) + 1;
        if (pointers[i] - base != table[i].driver)
            return std::format("name {} (\"{}\"): the driver's table points at sdk 0x{:x}, nvn_names.cpp has 0x{:x}", i, table[i].name, pointers[i] - base, table[i].driver);
    }
    // No name beyond the last: only zero padding is left between the blob's last string and the u32 offsets (they are 8-byte aligned).
    for (u64 at = expected_start; at < blob_size; ++at)
        if (blob[at] != 0 || blob_size - expected_start >= 8) return std::format("the driver's string blob holds more after name {}: {} bytes before its offsets", count - 1, blob_size - expected_start);
    return {};
}

void nvn_unsupported(Context& c, const char* function, const char* reason) {
    static thread_local char text[256];
    std::snprintf(text, sizeof text, "%s: %s", function, reason);
    guest_stop(c, StopReason::UnimplementedBinding, c.x[30], 0, text);
}

// Looks `name` (a guest C string) up the way the driver does: the prefix "nvn", then the sorted table. Returns the entry address or 0.
u64 nvn_proc_address(const char* name) {
    if (!name || name[0] != 'n' || name[1] != 'v' || name[2] != 'n') return 0;
    const int index = nvn_find(name + 3);
    return index < 0 ? 0 : service_entry_address(static_cast<u32>(index));
}

void nvn_install_entries() {
    g_sdk_base = sdk_base();
    // The names and offsets of nvn_names.cpp were read from the driver's table once; the loaded image must still say the same.
    const std::string difference = nvn_table_difference(kNvnFunctionNames, kNvnFunctionCount);
    if (!difference.empty()) throw std::runtime_error("nvn_names.cpp does not match the loaded sdk image's NVN table: " + difference);
    for (u32 i = 0; i < kNvnFunctionCount; ++i) {
        g_entry_names[i] = kNvnFunctionNames[i].name;
        g_entry_functions[i] = kEntries[i];
        const auto found = registrations().find(std::string_view(kNvnFunctionNames[i].name));
        Slot& slot = g_slots[i];
        slot.native = nullptr;
        slot.driver = nullptr;
        if (found == registrations().end()) continue;
        if (found->second.native) slot.native = found->second.native;
        else if (found->second.driver_original) slot.driver = dispatch_find(nvn_driver_address(i));
    }
    service_entries_set(g_entry_functions, g_entry_names, kNvnFunctionCount);
}

NvnTableStats nvn_table_stats() {
    NvnTableStats stats;
    stats.total = kNvnFunctionCount;
    for (u32 i = 0; i < kNvnFunctionCount; ++i) {
        const Slot& slot = g_slots[i];
        const bool implemented = slot.native || slot.driver;
        const bool called = slot.calls.load(std::memory_order_relaxed) != 0;
        stats.native += slot.native != nullptr;
        stats.driver_original += slot.driver != nullptr;
        stats.called += called;
        stats.called_implemented += called && implemented;
    }
    return stats;
}

void nvn_table_report(JsonWriter& json) {
    const NvnTableStats stats = nvn_table_stats();
    json.key("functions").begin_object().field("total", stats.total).field("implemented", stats.native + stats.driver_original);
    json.field("native", stats.native).field("driver_original", stats.driver_original).field("missing", stats.total - stats.native - stats.driver_original);
    json.field("called", stats.called).field("called_and_implemented", stats.called_implemented);
    json.key("missing_list").begin_array();  // the names that stop the run when called
    for (u32 i = 0; i < kNvnFunctionCount; ++i)
        if (!g_slots[i].native && !g_slots[i].driver) json.value(std::string("nvn") + kNvnFunctionNames[i].name);
    json.end_array();
    json.key("called_list").begin_array();
    for (u32 i = 0; i < kNvnFunctionCount; ++i) {
        const Slot& slot = g_slots[i];
        const u64 calls = slot.calls.load(std::memory_order_relaxed);
        if (calls == 0) continue;
        json.begin_object().field("name", std::string("nvn") + kNvnFunctionNames[i].name).field("calls", calls);
        json.field("served_by", slot.native ? "native" : slot.driver ? "driver original" : "missing").end_object();
    }
    json.end_array().end_object();
}

u64 nvn_function_calls(u32 index) { return g_slots[index].calls.load(std::memory_order_relaxed); }

}  // namespace ttyd

using namespace ttyd;

// nvnBootstrapLoader(const char* name): the first function the game asks the SDK for. On the console it is the driver's lookup with
// no device (sdk 0x4900d0 calls through to 0x455010 with x0 = 0): the same table as nvnDeviceGetProcAddress, null for a name the
// table does not hold.
TTYD_NATIVE(nvnBootstrapLoader) {
    set_result(c, nvn_proc_address(arg_ptr<const char>(c, 0)));
}

// nvnDeviceGetProcAddress(const NVNdevice* device, const char* name): the same lookup (sdk 0x455010; the device only matters to the
// driver's interception layer).
NVN_FN(DeviceGetProcAddress) {
    set_result(c, nvn_proc_address(arg_ptr<const char>(c, 1)));
}
