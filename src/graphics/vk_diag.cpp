// Diagnosis of a GPU that stops answering (vk_diag.h).

#include "graphics/vk_diag.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <format>
#include <mutex>
#include <vector>

#include <cstdio>
#include <string_view>

#include "diagnostics/crash_ring.h"
#include "graphics/vk_resources.h"
#include "graphics/vk_shaders.h"

namespace ttyd {

namespace {

constexpr u64 kRing = 4096;  // the commands the report can name

struct Note {
    u64 seq = 0;
    VkDiagCommand command;
    u64 present = 0;
};

std::array<Note, kRing> g_ring;
std::atomic<u64> g_seq{0}, g_present{0};

VkOwnedBuffer g_guard;
u32 g_guard_budget = 0;
constexpr u32 kGuardTableBytes = 256, kGuardTableEntries = 1024;
std::mutex g_pool_lock;
std::vector<std::pair<u64, u64>> g_pool_entries;  // the guard's pool table by index; (0, 0) is free
u64 g_pool_overflow = 0;

std::string stage_name(const ShaderRow* row) {
    if (!row) return "-";
    return row->hash.substr(0, 12);
}

// The sites of bounds hardening that flagged an index past its array (guard buffer word 0 = 3), distinct by stage, instruction and kind.
struct BoundsFlag {
    u32 tag = 0, offset = 0, kind = 0, value = 0, limit = 0;
    u64 seen = 0, present = 0;
};
std::mutex g_bounds_lock;
std::vector<BoundsFlag> g_bounds;

const char* bounds_kind_name(u32 kind) {
    switch (kind) {
        case 1: return "texture index (read the reserved null descriptor)";
        case 2: return "image index (wrote to the reserved null descriptor)";
        case 4: return "local load (read 0)";
        case 5: return "local store (not made)";
        case 6: return "shared load (read 0)";
        case 7: return "shared store (not made)";
        case 8: return "shared atomic (not made, old value 0)";
        default: return "index";
    }
}

std::string describe(const Note& n) {
    const VkDiagCommand& c = n.command;
    std::string text = std::format("#{} {} (present {}, queue {})", n.seq, c.kind, n.present, c.queue);
    if (std::string_view(c.kind) == "dispatch") {
        text += std::format(": compute stage {}, {}x{}x{} groups", stage_name(c.stages[0]), c.a, c.b, c.c);
    } else {
        text += std::format(": vertex stage {}, fragment stage {}, {} {} and {} instance(s), base vertex {}, topology {}", stage_name(c.stages[0]), stage_name(c.stages[1]), c.a,
                            std::string_view(c.kind) == "draw indexed" ? "indices" : "vertices", c.b, static_cast<s32>(c.c), c.d);
    }
    return text;
}

// The stall gate (vk_diag.h): set by a queue's completion thread when the GPU has work and makes no progress, cleared when it moves again.
std::atomic<bool> g_stalled{false};
std::mutex g_stall_lock;
std::condition_variable g_stall_cv;

void wait_while_stalled() {
    const std::string line = std::format("the GPU has made no progress for {} ms with work pending (at command {}, present {}): recording waits, so that a reset reaches the device-lost report and not "
                                         "a driver call\n", kVkDiagStallMs, g_seq.load(), g_present.load());
    crash_ring_append(line.c_str(), true);
    std::unique_lock lock(g_stall_lock);
    if (!g_stall_cv.wait_for(lock, std::chrono::seconds(10), [] { return !g_stalled.load(); }))
        crash_ring_append("the GPU stall lasted 10 s without a device loss being reported: recording goes on\n", true);
    else
        crash_ring_append("the GPU moved again: recording goes on\n", true);
}

}  // namespace

void vk_diag_set_stalled(bool stalled) {
    if (g_stalled.exchange(stalled) == stalled) return;
    if (!stalled) {
        std::lock_guard lock(g_stall_lock);
        g_stall_cv.notify_all();
    }
}

u64 vk_diag_mark(VkCommandBuffer cb, const VkDiagCommand& command) {
    if (g_stalled.load(std::memory_order_relaxed)) wait_while_stalled();
    const u64 seq = g_seq.fetch_add(1) + 1;
    Note& n = g_ring[seq % kRing];
    n.seq = seq;
    n.command = command;
    n.present = g_present.load(std::memory_order_relaxed);
    if (crash_ring_active()) {  // the crash forensics file keeps the last 256: a snprintf into the slot and one store, no allocation
        auto hash = [](const ShaderRow* row) { return row ? row->hash.c_str() : "-"; };
        char text[kCrashRingRecordBytes];
        if (std::string_view(command.kind) == "dispatch")
            std::snprintf(text, sizeof text, "#%llu present=%llu queue=%u kind=dispatch compute=%.12s groups=%ux%ux%u", static_cast<unsigned long long>(seq), static_cast<unsigned long long>(n.present), command.queue,
                          hash(command.stages[0]), command.a, command.b, command.c);
        else
            std::snprintf(text, sizeof text, "#%llu present=%llu queue=%u kind=%s vertex=%.12s fragment=%.12s other=%.12s count=%u instances=%u base_vertex=%d topology=%u", static_cast<unsigned long long>(seq),
                          static_cast<unsigned long long>(n.present), command.queue, command.kind, hash(command.stages[0]), hash(command.stages[1]), hash(command.stages[2]), command.a, command.b,
                          static_cast<s32>(command.c), command.d);
        // the buffers the stage reads through c0 (storage, by slot) and c3 and up (uniform, by bank): "storage=3:0x<address>+0x<size> uniform=3:..."
        size_t at = std::strlen(text);
        for (u32 i = 0; i < command.storage_count && at + 48 < sizeof text; ++i)
            at += static_cast<size_t>(std::snprintf(text + at, sizeof text - at, "%s%u:0x%llx+0x%llx", i == 0 ? " storage=" : ",", command.storage[i].index, static_cast<unsigned long long>(command.storage[i].address),
                                                    static_cast<unsigned long long>(command.storage[i].size)));
        for (u32 i = 0; i < command.uniform_count && at + 48 < sizeof text; ++i)
            at += static_cast<size_t>(std::snprintf(text + at, sizeof text - at, "%s%u:0x%llx+0x%llx", i == 0 ? " uniform=" : ",", command.uniform[i].index, static_cast<unsigned long long>(command.uniform[i].address),
                                                    static_cast<unsigned long long>(command.uniform[i].size)));
        crash_ring_record(seq, text);
    }
    if (vk().checkpoints && vkCmdSetCheckpointNV) vkCmdSetCheckpointNV(cb, reinterpret_cast<const void*>(static_cast<uintptr_t>(seq)));
    return seq;
}

u64 vk_diag_commands_noted() { return g_seq.load(std::memory_order_relaxed); }

std::string vk_diag_note_device_lost(const char* where) {
    // Before anything asks the driver: recording waits at its next command (the stall gate), and the file says the loss was seen, in case the report below never returns
    // (a driver that holds its lock while it resets) or the recording thread dies in the driver first.
    vk_diag_set_stalled(true);
    crash_ring_append(std::format("DEVICE_LOST seen at {} (last command noted {}, present {}): asking the driver for its report\n", where, g_seq.load(), g_present.load()).c_str(), true);
    const std::string report = vk_diag_device_lost_report();
    const std::string line = std::format("DEVICE_LOST at {} (last command noted {}):{}\n", where, g_seq.load(), report);
    crash_ring_append(line.c_str(), true);
    return report;
}

void vk_diag_present(u64 present) { g_present.store(present, std::memory_order_relaxed); }
u64 vk_diag_present_now() { return g_present.load(std::memory_order_relaxed); }

std::string vk_diag_device_lost_report() {
    VkContext& v = vk();
    static std::mutex lock;
    std::lock_guard guard(lock);
    std::string text;
    u64 low = ~u64{0}, high = 0;
    if (v.checkpoints && vkGetQueueCheckpointDataNV) {
        u32 count = 0;
        vkGetQueueCheckpointDataNV(v.queue, &count, nullptr);
        std::vector<VkCheckpointDataNV> data(count);
        for (VkCheckpointDataNV& d : data) d = VkCheckpointDataNV{VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV};
        if (count) vkGetQueueCheckpointDataNV(v.queue, &count, data.data());
        for (u32 i = 0; i < count; ++i) {
            const u64 marker = static_cast<u64>(reinterpret_cast<uintptr_t>(data[i].pCheckpointMarker));
            text += std::format(" checkpoint: stage 0x{:x} reached marker {};", static_cast<u32>(data[i].stage), marker);
            if (marker) {
                low = std::min(low, marker);
                high = std::max(high, marker);
            }
        }
        if (!count) text += " the driver reported no checkpoint;";
    }
    const u64 total = g_seq.load();
    if (total) {
        // the commands from the one before the lowest marker the driver reached to the one after the highest: the suspect is among them
        u64 first = high ? (low > 1 ? low - 1 : 1) : (total > 3 ? total - 2 : 1), last = high ? std::min(total, high + 1) : total;
        if (last - first > 12) first = last - 12;
        for (u64 seq = first; seq <= last; ++seq) {
            const Note& n = g_ring[seq % kRing];
            if (n.seq == seq) text += " " + describe(n) + ";";
        }
    }
    if (v.device_fault && vkGetDeviceFaultInfoEXT) {
        VkDeviceFaultCountsEXT counts{VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
        if (vkGetDeviceFaultInfoEXT(v.device, &counts, nullptr) == VK_SUCCESS) {
            std::vector<VkDeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
            std::vector<VkDeviceFaultVendorInfoEXT> vendors(counts.vendorInfoCount);
            VkDeviceFaultInfoEXT info{VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT};
            info.pAddressInfos = addresses.empty() ? nullptr : addresses.data();
            info.pVendorInfos = vendors.empty() ? nullptr : vendors.data();
            if (vkGetDeviceFaultInfoEXT(v.device, &counts, &info) == VK_SUCCESS) {
                text += std::format(" device fault: {};", info.description);
                for (const VkDeviceFaultAddressInfoEXT& a : addresses) text += std::format(" address type {} at 0x{:x} (precision 0x{:x});", static_cast<int>(a.addressType), a.reportedAddress, a.addressPrecision);
                for (const VkDeviceFaultVendorInfoEXT& d : vendors) text += std::format(" vendor {} code 0x{:x} data 0x{:x};", d.description, d.vendorFaultCode, d.vendorFaultData);
            }
        }
    }
    if (text.empty()) text = " (no checkpoint or fault report: the device offers neither VK_NV_device_diagnostic_checkpoints nor VK_EXT_device_fault)";
    return text;
}

void vk_diag_report(JsonWriter& json) {
    VkContext& v = vk();
    const u64 total = g_seq.load();
    json.key("diagnostics").begin_object();
    json.field("checkpoints", v.checkpoints).field("device_fault_report", v.device_fault).field("robust_image_access", v.robust_images).field("shader_guard_blocks", g_guard_budget);
    json.field("commands_noted", total);
    if (g_guard.mapped) {
        vmaInvalidateAllocation(v.vma, g_guard.allocation, 0, 64);
        const volatile u32* words = static_cast<const volatile u32*>(g_guard.mapped);
        json.field("guard_pools_in_table", static_cast<u64>(g_pool_entries.size())).field("guard_pool_table_overflow", g_pool_overflow);
        if (words[8]) {  // the first access outside the stage's own storage ranges that was inside a pool
            const u64 address = u64{words[11]} | (u64{words[12]} << 32);
            json.key("guard_global_access_outside_stage_ranges").begin_object();
            json.field("stage", stage_name(vk_shader_with_tag(words[9]))).field("instruction_offset", static_cast<u64>(words[10])).field("address", std::format("0x{:x}", address));
            json.field("kind", (words[13] & 0xFF) == 1 ? "load" : "store").field("bytes", static_cast<u64>(words[13] >> 8)).field("where", nvn_describe_address(address)).end_object();
        }
    }
    {
        std::lock_guard lock(g_bounds_lock);
        json.key("guard_bounds_flags").begin_array();  // every index past its array that a guarded module clamped (flag 3): the finding of the bounds hardening
        for (const BoundsFlag& b : g_bounds) {
            json.begin_object().field("stage", stage_name(vk_shader_with_tag(b.tag))).field("instruction_offset", std::format("0x{:x}", b.offset)).field("kind", bounds_kind_name(b.kind));
            json.field("first_value", b.value).field("limit", b.limit).field("times_seen", b.seen).field("first_present", b.present).end_object();
        }
        json.end_array();
    }
    json.key("last_commands").begin_array();
    for (u64 seq = total > 24 ? total - 23 : 1; seq <= total; ++seq) {
        const Note& n = g_ring[seq % kRing];
        if (n.seq == seq) json.value(describe(n));
    }
    json.end_array();
    json.end_object();
}

// The guard's buffer (shader_translate_mem.cpp has the shader side): byte 0 the flag (1 a hang, 2 a global access outside every pool), 4 the stage's tag and 8 the block of a hang; of a
// global access outside every pool 12 the tag, 16 the instruction's offset in the blob, 20 and 24 the address, 28 the kind (1 load, 2 store) and the size in bytes above bit 8; of one
// outside the stage's own ranges but in a pool (a note) 32 the flag, 36 the tag, 40 the offset, 44 and 48 the address, 52 the kind; 248 the number of table entries and from 256 the
// pools, 16 bytes each (base, end), an entry with an end of 0 free.
namespace {

void write_entry(u32 index, u64 base, u64 end) {
    u8* at = static_cast<u8*>(g_guard.mapped) + kGuardTableBytes + 16 * index;
    const u64 words[2] = {base, end};
    std::memcpy(at, words, 16);
    vmaFlushAllocation(vk().vma, g_guard.allocation, kGuardTableBytes + 16 * index, 16);
}

void write_count() {
    const u32 count = static_cast<u32>(g_pool_entries.size());
    std::memcpy(static_cast<u8*>(g_guard.mapped) + 248, &count, 4);
    vmaFlushAllocation(vk().vma, g_guard.allocation, 248, 4);
}

}  // namespace

void vk_diag_guard_start(u32 budget) {
    g_guard_budget = budget;
    if (!budget) return;
    const u64 size = kGuardTableBytes + 16ull * kGuardTableEntries;
    g_guard = vk_create_buffer(size, VkBufferKind::Shared);
    std::memset(g_guard.mapped, 0, size);
    vmaFlushAllocation(vk().vma, g_guard.allocation, 0, VK_WHOLE_SIZE);
}

// The live memory pools, for the global memory guard: a pool is in the table from its creation to the end of the last command that uses it.
void vk_diag_pool_added(u64 base, u64 size) {
    if (!g_guard.mapped || !size) return;
    std::lock_guard lock(g_pool_lock);
    u32 index = static_cast<u32>(g_pool_entries.size());
    for (u32 i = 0; i < g_pool_entries.size(); ++i)
        if (g_pool_entries[i].second == 0) {
            index = i;
            break;
        }
    if (index >= kGuardTableEntries) {
        ++g_pool_overflow;
        return;
    }
    if (index == g_pool_entries.size()) g_pool_entries.emplace_back();
    g_pool_entries[index] = {base, base + size};
    write_entry(index, base, base + size);
    write_count();
}

void vk_diag_pool_removed(u64 base) {
    if (!g_guard.mapped) return;
    std::lock_guard lock(g_pool_lock);
    for (u32 i = 0; i < g_pool_entries.size(); ++i)
        if (g_pool_entries[i].first == base && g_pool_entries[i].second != 0) {
            g_pool_entries[i] = {0, 0};
            write_entry(i, 0, 0);
            return;
        }
}

u64 vk_diag_guard_address() { return g_guard.address; }
u32 vk_diag_guard_budget() { return g_guard_budget; }

void vk_diag_guard_check(const char* where) {
    if (!g_guard.mapped) return;
    vmaInvalidateAllocation(vk().vma, g_guard.allocation, 0, 96);
    const volatile u32* words = static_cast<const volatile u32*>(g_guard.mapped);
    const u32 flag = words[0];
    if (flag == 0) return;
    if (flag == 3) {
        // An index past its array that the module clamped (bounds hardening): the access did what the hardware does with an invalid index, nothing faulted, and the run goes on. Every
        // distinct site (stage, instruction, kind) is kept with the first offending value, how often it was seen and the present, for the report and the crash forensics file.
        const u32 tag = words[16], offset = words[17], kind = words[18], value = words[19], limit = words[20];
        {
            std::lock_guard lock(g_bounds_lock);
            auto it = std::find_if(g_bounds.begin(), g_bounds.end(), [&](const BoundsFlag& b) { return b.tag == tag && b.offset == offset && b.kind == kind; });
            if (it == g_bounds.end() && g_bounds.size() < 256) {
                g_bounds.push_back({tag, offset, kind, value, limit, 0, g_present.load()});
                it = g_bounds.end() - 1;
                const ShaderRow* row = vk_shader_with_tag(tag);
                crash_ring_append(std::format("BOUNDS FLAG 3: stage {} instruction 0x{:x} {} index {} limit {} present {} (found {})\n", stage_name(row), offset, bounds_kind_name(kind), value, limit, g_present.load(), where).c_str());
            }
            if (it != g_bounds.end()) ++it->seen;
        }
        volatile u32* writable = const_cast<volatile u32*>(words);
        if (writable[0] == 3) {  // clear it so that the next site can be seen (a trip of the hang guard or of the global guard in the same instant could be lost: they stop the run, and are not this)
            writable[0] = 0;
            vmaFlushAllocation(vk().vma, g_guard.allocation, 0, 4);
        }
        return;
    }
    if (flag == 2) {
        const u32 tag = words[3], offset = words[4], kind = words[7];
        const u64 address = u64{words[5]} | (u64{words[6]} << 32);
        const ShaderRow* row = vk_shader_with_tag(tag);
        vk_stop("shader guard", std::format("stage {} (tag {:08x}), instruction at blob offset 0x{:x}: a global {} of {} bytes at address 0x{:x}, which is in no memory pool (the GPU would have faulted: the access was skipped); {}; found {}; the commands before: {}",
                                            stage_name(row), tag, offset, (kind & 0xFF) == 1 ? "load" : "store", kind >> 8, address, nvn_describe_address(address), where, vk_diag_device_lost_report()));
    }
    const u32 tag = words[1], block = words[2];
    const ShaderRow* row = vk_shader_with_tag(tag);
    vk_stop("shader guard", std::format("an invocation of stage {} (tag {:08x}) ran {} blocks without ending and the guard ended it, at block {} (found {}): a loop that does not end; the commands before: {}",
                                        stage_name(row), tag, g_guard_budget, block ? block - 1 : 0, where, vk_diag_device_lost_report()));
}

}  // namespace ttyd
