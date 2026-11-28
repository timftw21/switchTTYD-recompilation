// Diagnosis of a GPU that stops answering (vk_diag.h).

#include "graphics/vk_diag.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <format>
#include <mutex>
#include <vector>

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

std::string stage_name(const ShaderRow* row) {
    if (!row) return "-";
    return row->hash.substr(0, 12);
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

}  // namespace

u64 vk_diag_mark(VkCommandBuffer cb, const VkDiagCommand& command) {
    const u64 seq = g_seq.fetch_add(1) + 1;
    Note& n = g_ring[seq % kRing];
    n.seq = seq;
    n.command = command;
    n.present = g_present.load(std::memory_order_relaxed);
    if (vk().checkpoints && vkCmdSetCheckpointNV) vkCmdSetCheckpointNV(cb, reinterpret_cast<const void*>(static_cast<uintptr_t>(seq)));
    return seq;
}

void vk_diag_present(u64 present) { g_present.store(present, std::memory_order_relaxed); }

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
    json.key("last_commands").begin_array();
    for (u64 seq = total > 24 ? total - 23 : 1; seq <= total; ++seq) {
        const Note& n = g_ring[seq % kRing];
        if (n.seq == seq) json.value(describe(n));
    }
    json.end_array();
    json.end_object();
}

void vk_diag_guard_start(u32 budget) {
    g_guard_budget = budget;
    if (!budget) return;
    g_guard = vk_create_buffer(64, VkBufferKind::Shared);
    std::memset(g_guard.mapped, 0, 64);
    vmaFlushAllocation(vk().vma, g_guard.allocation, 0, VK_WHOLE_SIZE);
}

u64 vk_diag_guard_address() { return g_guard.address; }
u32 vk_diag_guard_budget() { return g_guard_budget; }

void vk_diag_guard_check(const char* where) {
    if (!g_guard.mapped) return;
    vmaInvalidateAllocation(vk().vma, g_guard.allocation, 0, VK_WHOLE_SIZE);
    const volatile u32* words = static_cast<const volatile u32*>(g_guard.mapped);
    if (words[0] == 0) return;
    const u32 tag = words[1], block = words[2];
    const ShaderRow* row = vk_shader_with_tag(tag);
    vk_stop("shader guard", std::format("an invocation of stage {} (tag {:08x}) ran {} blocks without ending and the guard ended it, at block {} (found {}): a loop that does not end; the commands before: {}",
                                        stage_name(row), tag, g_guard_budget, block ? block - 1 : 0, where, vk_diag_device_lost_report()));
}

}  // namespace ttyd
