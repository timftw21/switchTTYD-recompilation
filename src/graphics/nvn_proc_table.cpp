// The NVN function table: nvnBootstrapLoader, nvnDeviceGetProcAddress and the 534 native entries behind them (see nvn.h).
//
// Every name of the console's table has an entry at a fixed address (cpu/service_entries.h). What an entry does when called:
//   native           the function registered with NVN_FN in one of the nvn_*.cpp files runs
//   driver original  the driver's own translated function runs, for the names that are pure state (builders, state objects)
//   missing          the run stops (UnimplementedBinding) with the NVN name, the caller and the thread
// The address of a name can always be asked for: only calling a missing entry stops the run.

#include <algorithm>
#include <array>
#include <atomic>
#include <format>
#include <map>
#include <mutex>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cpu/dispatch.h"
#include "cpu/service_entries.h"
#include "diagnostics/perf.h"
#include "graphics/nvn_census.h"
#include "graphics/nvn_internal.h"
#include "graphics/vk_recorder.h"
#include "system/bindings.h"
#include "system/kernel.h"

namespace ttyd {

namespace {

struct Registration {
    NvnImpl native = nullptr;
    FpDomain domain = FpDomain::Host;
    bool driver_original = false;
};

// Registration happens before main, from the registrars of each nvn_*.cpp; the map exists by then (function-local static).
std::map<std::string, Registration, std::less<>>& registrations() {
    static std::map<std::string, Registration, std::less<>> map;
    return map;
}

// One slot per name. Keep the read-only dispatch table separate from the counters.
struct Slot {
    NvnImpl native = nullptr;
    GuestFn driver = nullptr;
    FpDomain domain = FpDomain::Host;
    bool drain = false;  // the entry runs after the recording thread has run every item enqueued before the call (vk_recorder.h)
};

// The entry points that call into the back end outside the recorder's items, or change a host object it reads (what its items name by storage address, the pools the draws resolve addresses in, the
// descriptor pools, the shaders of a program, a queue's or a window's state): with the recording thread on they run on an idle recorder, then as they ever did. None is called in the steady
// state of a scene (the call census of the walk, knowledge/README.md): a loading screen or a scene change pays for the drain, a play pass does not. A drain never waits for a call that is
// not enqueued yet, so a thread that is not the game's main thread is not held by the main thread's later work.
constexpr std::string_view kDrainFirst[] = {
    "DeviceFinalize",
    "MemoryPoolInitialize", "MemoryPoolFinalize", "BufferFinalize", "ProgramFinalize", "ProgramSetShaders", "ProgramSetShadersExt", "QueueFinalize", "QueueFinish", "SyncFinalize",
    "TextureInitialize", "TextureFinalize", "TextureWriteTexels", "TextureWriteTexelsStrided", "TextureReadTexels", "TextureReadTexelsStrided",
    "TexturePoolInitialize", "TexturePoolFinalize", "TexturePoolRegisterTexture", "TexturePoolRegisterImage",
    "SamplerPoolInitialize", "SamplerPoolFinalize", "SamplerPoolRegisterSampler", "SamplerPoolRegisterSamplerBuilder",
    "WindowFinalize",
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

// ---- the call census (nvn_census.h): the performance capture's window, per present and per guest thread ----

constexpr u32 kCensusThreads = 32;
struct alignas(64) CensusThread {
    std::atomic<u64> guest_id{0};
    std::atomic<u64> calls[kNvnFunctionCount];
};
CensusThread g_census_threads[kCensusThreads];
std::atomic<u32> g_census_threads_used{0};

struct Census {
    std::mutex lock;
    bool have = false;
    u64 first_present = 0;
    u32 frames_wanted = 0;
    std::vector<u32> deltas;      // [frame * kNvnFunctionCount + entry]: the calls since the present before
    std::vector<u32> pass;        // each frame's pass index
    std::vector<u64> previous;    // the table's counters at the last present
    std::array<std::pair<u64, std::vector<u64>>, 8> at_present;  // the totals at the game's own last presents, by present: the recording thread asks for them up to a few presents later
    u32 threads = 0;
    std::vector<u64> thread_base;   // [thread * kNvnFunctionCount + entry] at the window's start
    std::vector<u32> thread_calls;  // the window's calls by thread
    std::vector<std::string> thread_names;
    std::vector<u64> thread_ids;
} g_census;

// Recording workers often make the same calls at the same time. Each
// thread writes its own row. Only the overflow row has multiple writers.
CensusThread* census_row() {
    const u32 slot = g_census_threads_used.fetch_add(1);
    if (slot >= kCensusThreads - 1) return &g_census_threads[kCensusThreads - 1];
    const KThread* thread = current_thread();
    g_census_threads[slot].guest_id.store(thread ? thread->id : 0, std::memory_order_relaxed);
    return &g_census_threads[slot];
}
inline void census_note(u32 index) {
    thread_local CensusThread* row = census_row();
    auto& count = row->calls[index];
    if (row == &g_census_threads[kCensusThreads - 1]) [[unlikely]] count.fetch_add(1, std::memory_order_relaxed);
    else count.store(count.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
}

template <size_t I>
void entry(Context& c) {
    Slot& slot = g_slots[I];
    census_note(static_cast<u32>(I));
    if (slot.native) {
        if (slot.drain && vk_recorder_started()) vk_recorder_drain_entry(static_cast<u32>(I));
        FpScope fp(c, slot.domain);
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

NvnRegistrar::NvnRegistrar(const char* name, NvnImpl fn, FpDomain domain) {
    auto& entry = registrations()[name];
    entry.native = fn;
    entry.domain = domain;
}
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
        slot.domain = found->second.domain;
        if (found->second.native) slot.native = found->second.native;
        else if (found->second.driver_original) slot.driver = dispatch_find(nvn_driver_address(i));
    }
    for (const std::string_view name : kDrainFirst) {
        const int index = nvn_find(name);
        if (index < 0) throw std::runtime_error("nvn_proc_table.cpp: a drain-first entry that is not in the NVN table: " + std::string(name));
        g_slots[index].drain = true;
    }
    service_entries_set(g_entry_functions, g_entry_names, kNvnFunctionCount);
}

NvnTableStats nvn_table_stats() {
    NvnTableStats stats;
    stats.total = kNvnFunctionCount;
    for (u32 i = 0; i < kNvnFunctionCount; ++i) {
        const Slot& slot = g_slots[i];
        const bool implemented = slot.native || slot.driver;
        const bool called = nvn_function_calls(i) != 0;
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
        const u64 calls = nvn_function_calls(i);
        if (calls == 0) continue;
        json.begin_object().field("name", std::string("nvn") + kNvnFunctionNames[i].name).field("calls", calls);
        json.field("served_by", slot.native ? "native" : slot.driver ? "driver original" : "missing").end_object();
    }
    json.end_array().end_object();
}

u64 nvn_function_calls(u32 index) {
    u64 total = 0;
    const u32 rows = std::min(g_census_threads_used.load(std::memory_order_relaxed), kCensusThreads);
    for (u32 t = 0; t < rows; ++t) total += g_census_threads[t].calls[index].load(std::memory_order_relaxed);
    return total;
}

// ---- the call census (nvn_census.h) ----

void nvn_census_begin(u64 first_present, u32 frames) {
    std::lock_guard lock(g_census.lock);
    g_census.have = true;
    g_census.first_present = first_present;
    g_census.frames_wanted = frames;
    g_census.deltas.clear();
    g_census.deltas.reserve(static_cast<size_t>(frames) * kNvnFunctionCount);
    g_census.pass.clear();
    g_census.pass.reserve(frames);
    for (auto& [of, totals] : g_census.at_present) of = 0;
    g_census.previous.assign(kNvnFunctionCount, 0);
    for (u32 i = 0; i < kNvnFunctionCount; ++i) g_census.previous[i] = nvn_function_calls(i);
    g_census.threads = std::min(g_census_threads_used.load(), kCensusThreads);
    g_census.thread_base.assign(static_cast<size_t>(kCensusThreads) * kNvnFunctionCount, 0);
    for (u32 t = 0; t < g_census.threads; ++t)
        for (u32 i = 0; i < kNvnFunctionCount; ++i) g_census.thread_base[static_cast<size_t>(t) * kNvnFunctionCount + i] = g_census_threads[t].calls[i].load(std::memory_order_relaxed);
    g_census.thread_calls.clear();
    g_census.thread_names.clear();
    g_census.thread_ids.clear();
}

void nvn_census_game_present(u64 present) {
    std::lock_guard lock(g_census.lock);
    if (!g_census.have || g_census.pass.size() >= g_census.frames_wanted) return;
    auto& [of, totals] = g_census.at_present[present % g_census.at_present.size()];
    of = present;
    totals.resize(kNvnFunctionCount);
    for (u32 i = 0; i < kNvnFunctionCount; ++i) totals[i] = nvn_function_calls(i);
}

void nvn_census_present(u64 present, u32 pass_index) {
    std::lock_guard lock(g_census.lock);
    if (!g_census.have || g_census.pass.size() >= g_census.frames_wanted) return;
    const auto& [of, totals] = g_census.at_present[present % g_census.at_present.size()];
    const bool noted = of == present && !totals.empty();  // the game's own thread noted them; without the recording thread this is that thread
    const size_t at = g_census.deltas.size();
    g_census.deltas.resize(at + kNvnFunctionCount);
    for (u32 i = 0; i < kNvnFunctionCount; ++i) {
        const u64 now = std::max(noted ? totals[i] : nvn_function_calls(i), g_census.previous[i]);
        g_census.deltas[at + i] = static_cast<u32>(now - g_census.previous[i]);
        g_census.previous[i] = now;
    }
    g_census.pass.push_back(pass_index);
}

void nvn_census_end() {
    std::lock_guard lock(g_census.lock);
    if (!g_census.have) return;
    const u32 threads = std::min(g_census_threads_used.load(), kCensusThreads);  // threads that called for the first time during the window have a base of 0
    g_census.threads = threads;
    g_census.thread_calls.assign(static_cast<size_t>(threads) * kNvnFunctionCount, 0);
    g_census.thread_names.assign(threads, {});
    g_census.thread_ids.assign(threads, 0);
    for (u32 t = 0; t < threads; ++t) {
        const size_t row = static_cast<size_t>(t) * kNvnFunctionCount;
        for (u32 i = 0; i < kNvnFunctionCount; ++i) {
            const u64 base = row + i < g_census.thread_base.size() ? g_census.thread_base[row + i] : 0;
            g_census.thread_calls[row + i] = static_cast<u32>(g_census_threads[t].calls[i].load(std::memory_order_relaxed) - base);
        }
        const u64 id = g_census_threads[t].guest_id.load(std::memory_order_relaxed);
        g_census.thread_ids[t] = id;
        const std::string name = id ? perf_guest_thread_name(id) : std::string();
        g_census.thread_names[t] = id ? std::format("guest {} {}", id, name.empty() ? std::string("(unnamed)") : "\"" + name + "\"") : std::string("host thread");
    }
}

bool nvn_census_report(JsonWriter& json) {
    std::lock_guard lock(g_census.lock);
    if (!g_census.have) return false;
    const size_t frames = g_census.pass.size();
    if (frames == 0 || g_census.thread_calls.empty()) return false;
    size_t updates = 0;
    for (const u32 pass : g_census.pass) updates += pass == 0;
    json.key("call_census").begin_object();
    json.field("what", "calls of each NVN entry point the game made, per present, over the performance capture's window (the calls between one present and the next); by_thread is the window's total by calling thread");
    json.field("first_present", g_census.first_present).field("presents", static_cast<u64>(frames)).field("update_passes", static_cast<u64>(updates)).field("render_only_passes", static_cast<u64>(frames - updates));
    json.key("threads").begin_array();
    for (u32 t = 0; t < g_census.threads; ++t) json.begin_object().field("index", t).field("guest_thread_id", g_census.thread_ids[t]).field("name", g_census.thread_names[t]).end_object();
    json.end_array();
    auto median_of = [](std::vector<u32>& v) -> u32 {
        if (v.empty()) return 0;
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    u64 command_buffer_total = 0;
    json.key("entries").begin_array();
    std::vector<u32> all, update, render_only;
    for (u32 i = 0; i < kNvnFunctionCount; ++i) {
        all.clear();
        update.clear();
        render_only.clear();
        u64 total = 0;
        u32 largest = 0, with_calls = 0;
        for (size_t f = 0; f < frames; ++f) {
            const u32 n = g_census.deltas[f * kNvnFunctionCount + i];
            all.push_back(n);
            (g_census.pass[f] == 0 ? update : render_only).push_back(n);
            total += n;
            largest = std::max(largest, n);
            with_calls += n != 0;
        }
        if (total == 0) continue;
        if (std::string_view(kNvnFunctionNames[i].name).starts_with("CommandBuffer")) command_buffer_total += total;
        json.begin_object().field("name", std::string("nvn") + kNvnFunctionNames[i].name).field("total", total).field("per_present_mean", static_cast<double>(total) / static_cast<double>(frames));
        json.field("per_present_median", median_of(all)).field("per_present_max", largest).field("presents_with_calls", with_calls);
        json.field("median_update_pass", median_of(update)).field("median_render_only_pass", median_of(render_only));
        json.key("by_thread").begin_array();
        for (u32 t = 0; t < g_census.threads; ++t)
            if (const u32 n = g_census.thread_calls[static_cast<size_t>(t) * kNvnFunctionCount + i]) json.begin_array().value(t).value(n).end_array();
        json.end_array().end_object();
    }
    json.end_array();
    json.field("command_buffer_calls_total", command_buffer_total).field("command_buffer_calls_per_present_mean", static_cast<double>(command_buffer_total) / static_cast<double>(frames));
    json.end_object();
    return true;
}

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
