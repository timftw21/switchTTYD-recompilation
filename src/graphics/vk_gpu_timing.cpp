// GPU time of the game's commands for the performance capture (vk_gpu_timing.h).

#include "graphics/vk_gpu_timing.h"

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

#include "graphics/vk_device.h"
#include "graphics/vk_shaders.h"

namespace ttyd {

namespace {

constexpr u32 kSlots = 16384;  // queries: two per command
constexpr u32 kPairs = kSlots / 2;

struct Rec {
    u32 slot;
    const char* kind;
    const ShaderRow* first;
    const ShaderRow* second;
    u64 frame;
};
struct Batch {
    u64 value = 0;
    std::mutex lock;
    std::vector<Rec> recs;
};

struct FrameSum {
    u64 commands = 0, busy = 0, first = ~u64{0}, last = 0;
};
struct ProgramSum {
    const char* kind = "";
    u64 count = 0, total = 0, max = 0;
};
struct Slow {
    u64 ticks = 0, frame = 0;
    std::string program;
    const char* kind = "";
};

std::atomic<bool> g_on{false};
std::mutex g_lock;  // the sums
VkQueryPool g_pool = VK_NULL_HANDLE;
std::atomic<u8> g_busy[kPairs];
u32 g_next = 0;  // the recording thread's (under the submit lock)
std::atomic<u64> g_pending{0}, g_timed{0}, g_dropped{0}, g_unavailable{0};
std::atomic<u64> g_frame{1};
std::shared_ptr<Batch> g_batch[kMaxVkQueues];
std::map<u64, FrameSum> g_frames;
std::map<std::string, ProgramSum> g_programs;
std::map<std::string, ProgramSum> g_kinds;
std::vector<Slow> g_slowest;

std::string program_of(const char* kind, const ShaderRow* first, const ShaderRow* second) {
    auto tag = [](const ShaderRow* row) -> std::string {
        if (!row) return {};
        const char* k = row->kind == ShaderKind::Vertex ? "vs" : row->kind == ShaderKind::Pixel ? "ps" : row->kind == ShaderKind::Compute ? "cs" : "ts";
        return std::format("{}={}", k, row->hash.substr(0, 12));
    };
    if (!first && !second) return kind;
    std::string text = tag(first);
    if (second) text += (text.empty() ? "" : " ") + tag(second);
    return text;
}

void settle(Batch& batch) {
    std::vector<Rec> recs;
    {
        std::lock_guard lock(batch.lock);
        recs.swap(batch.recs);
    }
    const VkContext& v = vk();
    const u64 mask = v.timestamp_bits >= 64 ? ~u64{0} : (u64{1} << v.timestamp_bits) - 1;
    for (const Rec& r : recs) {
        u64 ts[2] = {};
        const VkResult result = vkGetQueryPoolResults(v.device, g_pool, r.slot, 2, sizeof ts, ts, sizeof(u64), VK_QUERY_RESULT_64_BIT);
        vkResetQueryPool(v.device, g_pool, r.slot, 2);
        g_busy[r.slot / 2].store(0, std::memory_order_release);
        if (result != VK_SUCCESS) {
            g_unavailable.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        const u64 begin = ts[0] & mask, end = ts[1] & mask;
        const u64 ticks = (end - begin) & mask;
        g_timed.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard lock(g_lock);
        FrameSum& f = g_frames[r.frame];
        ++f.commands;
        f.busy += ticks;
        f.first = std::min(f.first, begin);
        f.last = std::max(f.last, end);
        const std::string program = program_of(r.kind, r.first, r.second);
        ProgramSum& p = g_programs[program];
        p.kind = r.kind;
        ++p.count;
        p.total += ticks;
        p.max = std::max(p.max, ticks);
        ProgramSum& k = g_kinds[r.kind];
        k.kind = r.kind;
        ++k.count;
        k.total += ticks;
        k.max = std::max(k.max, ticks);
        if (g_slowest.size() < 32 || ticks > g_slowest.back().ticks) {
            g_slowest.push_back({ticks, r.frame, program, r.kind});
            std::sort(g_slowest.begin(), g_slowest.end(), [](const Slow& a, const Slow& b) { return a.ticks > b.ticks; });
            if (g_slowest.size() > 32) g_slowest.pop_back();
        }
    }
    g_pending.fetch_sub(recs.size(), std::memory_order_release);
}

double ms_of(u64 ticks) { return static_cast<double>(ticks) * vk().timestamp_period / 1e6; }

}  // namespace

bool vk_gpu_timing_supported(std::string* why) {
    if (!vk_ready()) {
        if (why) *why = "Vulkan is not running";
        return false;
    }
    const VkContext& v = vk();
    if (v.timestamp_bits == 0) {
        if (why) *why = "the queue family has no timestamps";
        return false;
    }
    if (!v.host_query_reset) {
        if (why) *why = "the device has no hostQueryReset";
        return false;
    }
    return true;
}

void vk_gpu_timing_enable(bool on) {
    if (on && !vk_gpu_timing_supported()) return;
    if (on) {
        std::lock_guard lock(g_lock);
        g_frames.clear();
        g_programs.clear();
        g_kinds.clear();
        g_slowest.clear();
        g_timed = 0;
        g_dropped = 0;
        g_unavailable = 0;
    }
    g_on.store(on, std::memory_order_release);
}

bool vk_gpu_timing_on() { return g_on.load(std::memory_order_relaxed); }

u32 vk_gpu_timing_begin(VkQueueData& q) {
    if (!g_on.load(std::memory_order_relaxed)) return ~0u;
    const VkContext& v = vk();
    if (g_pool == VK_NULL_HANDLE) {
        VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = kSlots;
        if (vkCreateQueryPool(v.device, &info, nullptr, &g_pool) != VK_SUCCESS) {
            g_on = false;
            return ~0u;
        }
        vkResetQueryPool(v.device, g_pool, 0, kSlots);
    }
    const u32 slot = g_next;
    if (g_busy[slot / 2].load(std::memory_order_acquire)) {
        g_dropped.fetch_add(1, std::memory_order_relaxed);
        return ~0u;
    }
    g_next = (slot + 2) % kSlots;
    g_busy[slot / 2].store(1, std::memory_order_relaxed);
    g_pending.fetch_add(1, std::memory_order_acq_rel);
    vkCmdWriteTimestamp2(vk_queue_cb(q), VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, g_pool, slot);
    return slot;
}

void vk_gpu_timing_end(VkQueueData& q, u32 slot, const char* kind, const ShaderRow* first, const ShaderRow* second) {
    if (slot == ~0u) return;
    vkCmdWriteTimestamp2(vk_queue_cb(q), VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, g_pool, slot + 1);
    const u64 value = vk_queue_open_value(q);
    std::shared_ptr<Batch>& batch = g_batch[q.index % kMaxVkQueues];
    if (!batch || batch->value != value) {
        batch = std::make_shared<Batch>();
        batch->value = value;
        std::shared_ptr<Batch> held = batch;
        vk_queue_after(q, value, [held] { settle(*held); });
    }
    std::lock_guard lock(batch->lock);
    batch->recs.push_back({slot, kind, first, second, g_frame.load(std::memory_order_relaxed)});
}

void vk_gpu_timing_present(u64 frame) { g_frame.store(frame + 1, std::memory_order_relaxed); }

bool vk_gpu_timing_settled() { return g_pending.load(std::memory_order_acquire) == 0; }

std::vector<VkGpuFrameTime> vk_gpu_timing_frames() {
    std::vector<VkGpuFrameTime> out;
    std::lock_guard lock(g_lock);
    for (const auto& [frame, f] : g_frames) {
        VkGpuFrameTime t;
        t.frame = frame;
        t.commands = static_cast<u32>(f.commands);
        t.busy_ms = ms_of(f.busy);
        t.span_ms = f.last >= f.first ? ms_of(f.last - f.first) : 0;
        out.push_back(t);
    }
    return out;
}

std::vector<VkGpuProgramTime> vk_gpu_timing_programs() {
    std::vector<VkGpuProgramTime> out;
    {
        std::lock_guard lock(g_lock);
        for (const auto& [program, p] : g_programs) out.push_back({program, p.kind, p.count, ms_of(p.total), ms_of(p.max) * 1000.0});
    }
    std::sort(out.begin(), out.end(), [](const VkGpuProgramTime& a, const VkGpuProgramTime& b) { return a.total_ms > b.total_ms; });
    return out;
}

void vk_gpu_timing_report(JsonWriter& json, u32 frames, u32 top) {
    std::string why;
    const bool supported = vk_gpu_timing_supported(&why);
    json.key("gpu").begin_object().field("supported", supported);
    if (!supported) {
        json.field("why_not", why).end_object();
        return;
    }
    json.field("timed_commands", g_timed.load()).field("dropped_ring_full", g_dropped.load()).field("results_unavailable", g_unavailable.load()).field("timestamp_period_ns", static_cast<double>(vk().timestamp_period));
    json.field("method", "two timestamps (all commands) around every draw, dispatch, clear, copy and update; commands are fenced by full barriers, so an interval is the command's own time including its uploads and barriers");
    const double per = std::max<u32>(frames, 1);
    auto list = [&](const char* name, const std::map<std::string, ProgramSum>& map, u32 limit) {
        std::vector<std::pair<std::string, ProgramSum>> rows(map.begin(), map.end());
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.total > b.second.total; });
        json.key(name).begin_array();
        for (size_t i = 0; i < rows.size() && i < limit; ++i) {
            const ProgramSum& p = rows[i].second;
            json.begin_object().field("name", rows[i].first).field("kind", p.kind).field("count", p.count).field("total_ms", ms_of(p.total)).field("per_frame_ms", ms_of(p.total) / per);
            json.field("mean_us", p.count ? ms_of(p.total) * 1000.0 / static_cast<double>(p.count) : 0.0).field("max_us", ms_of(p.max) * 1000.0).end_object();
        }
        json.end_array();
    };
    std::lock_guard lock(g_lock);
    list("programs", g_programs, top);
    list("kinds", g_kinds, 32);
    json.key("slowest_commands").begin_array();
    for (const Slow& s : g_slowest) json.begin_object().field("frame", s.frame).field("kind", s.kind).field("program", s.program).field("us", ms_of(s.ticks) * 1000.0).end_object();
    json.end_array().end_object();
}


// ---- the GPU's time per frame without the per-command barriers --------------------------------------------------------------------------------------------------------------

namespace {

constexpr u32 kFramePairs = 1024;  // command buffers in flight at once (the command ring has 16 per queue)
constexpr u32 kFrameKept = 16384;  // frames whose busy time the report lists in order

struct FrameBuf {
    u32 pair = ~0u;  // the open command buffer's slot (the recording thread's; one open buffer per queue)
    u64 frame = 0;
};
struct FrameGpuSum {
    u32 buffers = 0;
    u64 busy = 0, first = ~u64{0}, last = 0;
};

std::atomic<bool> g_frame_on{false};
VkQueryPool g_frame_pool = VK_NULL_HANDLE;
std::atomic<u8> g_frame_busy[kFramePairs];
u32 g_frame_next = 0;  // the recording thread's
FrameBuf g_frame_open[kMaxVkQueues];
std::mutex g_frame_lock;
std::map<u64, FrameGpuSum> g_frame_sums;
std::atomic<u64> g_frame_dropped{0}, g_frame_unavailable{0};

void frame_settle(u32 pair, u64 frame) {
    const VkContext& v = vk();
    const u64 mask = v.timestamp_bits >= 64 ? ~u64{0} : (u64{1} << v.timestamp_bits) - 1;
    u64 ts[2] = {};
    const VkResult result = vkGetQueryPoolResults(v.device, g_frame_pool, pair * 2, 2, sizeof ts, ts, sizeof(u64), VK_QUERY_RESULT_64_BIT);
    vkResetQueryPool(v.device, g_frame_pool, pair * 2, 2);
    g_frame_busy[pair].store(0, std::memory_order_release);
    if (result != VK_SUCCESS) {
        g_frame_unavailable.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const u64 begin = ts[0] & mask, end = ts[1] & mask;
    std::lock_guard lock(g_frame_lock);
    FrameGpuSum& f = g_frame_sums[frame];
    ++f.buffers;
    f.busy += (end - begin) & mask;
    f.first = std::min(f.first, begin);
    f.last = std::max(f.last, end);
}

}  // namespace

void vk_gpu_frame_timing_enable(bool on) {
    if (on && !vk_gpu_timing_supported()) return;
    g_frame_on.store(on, std::memory_order_release);
}

std::vector<VkGpuFrameTime> vk_gpu_buffer_times() {
    std::vector<VkGpuFrameTime> out;
    std::lock_guard lock(g_frame_lock);
    for (const auto& [frame, f] : g_frame_sums)
        out.push_back({frame, static_cast<u32>(f.buffers), ms_of(f.busy), f.last >= f.first ? ms_of(f.last - f.first) : 0.0});
    return out;
}

void vk_gpu_frame_begin(VkQueueData& q) {
    if (!g_frame_on.load(std::memory_order_relaxed)) return;
    const VkContext& v = vk();
    if (g_frame_pool == VK_NULL_HANDLE) {
        VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = kFramePairs * 2;
        if (vkCreateQueryPool(v.device, &info, nullptr, &g_frame_pool) != VK_SUCCESS) {
            g_frame_on = false;
            return;
        }
        vkResetQueryPool(v.device, g_frame_pool, 0, kFramePairs * 2);
    }
    FrameBuf& open = g_frame_open[q.index % kMaxVkQueues];
    const u32 pair = g_frame_next;
    if (g_frame_busy[pair].load(std::memory_order_acquire)) {
        g_frame_dropped.fetch_add(1, std::memory_order_relaxed);
        open.pair = ~0u;
        return;
    }
    g_frame_next = (pair + 1) % kFramePairs;
    g_frame_busy[pair].store(1, std::memory_order_relaxed);
    open.pair = pair;
    open.frame = g_frame.load(std::memory_order_relaxed);
    vkCmdWriteTimestamp2(q.cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, g_frame_pool, pair * 2);
}

void vk_gpu_frame_end(VkQueueData& q) {
    FrameBuf& open = g_frame_open[q.index % kMaxVkQueues];
    if (open.pair == ~0u) return;
    const u32 pair = std::exchange(open.pair, ~0u);
    const u64 frame = open.frame;
    vkCmdWriteTimestamp2(q.cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, g_frame_pool, pair * 2 + 1);
    g_pending.fetch_add(1, std::memory_order_relaxed);
    vk_queue_after(q, q.open_value, [pair, frame] {
        frame_settle(pair, frame);
        g_pending.fetch_sub(1, std::memory_order_release);
    });
}

void vk_gpu_frame_report(JsonWriter& json) {
    if (!g_frame_on.load(std::memory_order_acquire)) return;
    std::vector<double> busy, span;
    std::vector<std::pair<u64, double>> ordered;
    {
        std::lock_guard lock(g_frame_lock);
        for (const auto& [frame, f] : g_frame_sums) {
            busy.push_back(ms_of(f.busy));
            span.push_back(f.last >= f.first ? ms_of(f.last - f.first) : 0.0);
            if (ordered.size() < kFrameKept) ordered.emplace_back(frame, ms_of(f.busy));
        }
    }
    auto distribution = [&](const char* name, std::vector<double> values) {
        json.key(name).begin_object().field("frames", static_cast<u64>(values.size()));
        if (!values.empty()) {
            std::sort(values.begin(), values.end());
            auto at = [&](double q) { return values[std::min(values.size() - 1, static_cast<size_t>(q * static_cast<double>(values.size())))]; };
            double sum = 0;
            for (const double x : values) sum += x;
            json.field("median_ms", at(0.5)).field("p95_ms", at(0.95)).field("p99_ms", at(0.99)).field("mean_ms", sum / static_cast<double>(values.size())).field("max_ms", values.back());
        }
        json.end_object();
    };
    json.key("gpu_frames").begin_object();
    json.field("method", "two timestamps (all commands) around each command buffer: busy is the buffers' own time (one per frame, plus the flip copy's), span the first start to the last end; no timestamps or barriers inside");
    json.field("dropped_ring_full", g_frame_dropped.load()).field("results_unavailable", g_frame_unavailable.load()).field("timestamp_period_ns", static_cast<double>(vk().timestamp_period));
    distribution("busy", busy);
    distribution("span", span);
    json.key("busy_ms_by_frame").begin_array();  // [frame, ms] (the frame is the present that shows the work: the same number as run --perf-capture's)
    for (const auto& [frame, ms] : ordered) json.begin_array().value(frame).value(ms).end_array();
    json.end_array().end_object();
}

}  // namespace ttyd
