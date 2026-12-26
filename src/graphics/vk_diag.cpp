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
#include "graphics/frame_rate.h"
#include "graphics/nvn_objects.h"
#include "graphics/vk_draw.h"
#include "graphics/vk_interpolate.h"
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
constexpr u32 kGuardTableBytes = 256, kGuardTableEntries = 4096;  // (the title screen alone has 1,047 pools; an access to a pool the table has no room for stops the run)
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
    const std::string_view kind(c.kind);
    if (kind == "dispatch") {
        text += std::format(": compute stage {}, {}x{}x{} groups", stage_name(c.stages[0]), c.a, c.b, c.c);
        if (c.d > 1) text += std::format(", run {} times (the sub-dispatches of the internal resolution scale)", c.d);
    } else if (kind == "capture diff") {
        text += std::format(": capture command {}, texture {}", c.a, c.b);
    } else if (kind.starts_with("texture") || kind.starts_with("copy") || kind.starts_with("clear") || kind.starts_with("fill") || kind.starts_with("update") || kind.starts_with("begin") || kind.starts_with("end")) {  // a transfer: a, b, c, d say what (vk_texture.cpp, vk_queue.cpp)
        if (kind.starts_with("texture")) text += std::format(": texture {} (NVN format {}, {} levels, {} layers)", c.a, c.c, c.b, c.d);
        else text += std::format(": words {} {} {} {}", c.a, c.b, c.c, c.d);
    } else {
        text += std::format(": vertex stage {}, fragment stage {}, {} {} and {} instance(s), base vertex {}, topology {}", stage_name(c.stages[0]), stage_name(c.stages[1]), c.a,
                            std::string_view(c.kind) == "draw indexed" ? "indices" : "vertices", c.b, static_cast<s32>(c.c), c.d);
    }
    return text;
}

// The driver's checkpoint after every command (vkCmdSetCheckpointNV) is a driver call per draw, and the GPU breadcrumbs below name the unfinished command without it: it is made only when
// asked for (run --nv-diagnostics, run --gpu-sync). Set by vk_diag_gpu_sync_start.
bool g_checkpoint_commands = false;

// Text into a fixed buffer, cut at the end like snprintf's. No allocation and no locale: the ucrt's snprintf (which allocates) cost ~2 ms of the 29 ms of a game frame of 1,000 draws.
class RecordText {
public:
    RecordText(char* buffer, size_t size) : buffer_(buffer), size_(size) { buffer_[0] = 0; }  // size >= 1
    size_t length() const { return length_; }
    void put(char c) {
        if (length_ + 1 < size_) buffer_[length_++] = c;
    }
    void put(const char* text) {  // %s
        while (*text) put(*text++);
    }
    void put_most(const char* text, size_t most) {  // %.<most>s
        for (size_t i = 0; i < most && text[i]; ++i) put(text[i]);
    }
    void put_dec(u64 value) {  // %llu, %u
        char digits[20];
        size_t n = 0;
        do {
            digits[n++] = static_cast<char>('0' + value % 10);
            value /= 10;
        } while (value);
        while (n) put(digits[--n]);
    }
    void put_signed(s32 value) {  // %d
        if (value < 0) put('-');
        put_dec(value < 0 ? u64{0} - static_cast<u64>(static_cast<s64>(value)) : static_cast<u64>(value));
    }
    void put_hex(u64 value) {  // %llx
        char digits[16];
        size_t n = 0;
        do {
            digits[n++] = "0123456789abcdef"[value & 15];
            value >>= 4;
        } while (value);
        while (n) put(digits[--n]);
    }
    void finish() { buffer_[length_] = 0; }

private:
    char* buffer_;
    size_t size_;
    size_t length_ = 0;
};

// ---- GPU breadcrumbs (VK_AMD_buffer_marker) -------------------------------------------------------------------------------------------------------------------
//
// With each noted command the GPU writes the command's number (its low 32 bits) twice into host memory: word 2 q when the front end of queue q reaches it (top of pipe), word
// 2 q + 1 when every command recorded before the marker has finished (bottom of pipe). The memory is the host's, so after a hang it is read without asking the driver anything: after the
// checkpoint and fault queries had crashed the user-mode driver (2026-11-29, present 16278), nothing said which command the GPU was on. The marker of a draw or a dispatch is recorded before
// it, the marker of a transfer after it (noted_after), so which command had not finished follows from the kinds of the last marker's command and of the one after it (unfinished); the front
// end's number says how far the GPU had read ahead.
constexpr u32 kCrumbQueues = 8;
struct Crumbs {
    std::once_flag made;
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    volatile u32* words = nullptr;
};
Crumbs g_crumbs;

bool crumbs_ready() {
    std::call_once(g_crumbs.made, [] {
        VkContext& v = vk();
        if (!v.buffer_marker || !vkCmdWriteBufferMarkerAMD) return;
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = kCrumbQueues * 8;
        info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VmaAllocationCreateInfo allocation{};
        allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        allocation.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        allocation.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;  // read after a loss with no driver call (no invalidate)
        VmaAllocationInfo result{};
        if (vmaCreateBuffer(v.vma, &info, &allocation, &g_crumbs.buffer, &g_crumbs.allocation, &result) != VK_SUCCESS || !result.pMappedData) return;
        g_crumbs.words = static_cast<volatile u32*>(result.pMappedData);
        for (u32 i = 0; i < kCrumbQueues * 2; ++i) g_crumbs.words[i] = 0;
    });
    return g_crumbs.words != nullptr;
}

// The full command number whose low 32 bits are `low`, the latest noted at or below `noted`.
u64 crumb_seq(u32 low, u64 noted) {
    if (!low) return 0;
    u64 seq = (noted & ~u64{0xFFFFFFFF}) | low;
    if (seq > noted) seq -= u64{1} << 32;
    return seq;
}

fs::path g_reports_dir;  // data/local/reports (vk_diag_gpu_sync_start)

// The command the breadcrumbs name as not finished: the textures its stages bound (id, NVN format, size, levels), for the forensics line. Its uniform buffers go to
// gpu-hang.txt in full (write_hang_file): the forensics file's crash area is 8 KiB.
std::string hung_detail(const Note& n, u32 most = 16) {
    const VkDiagCommand& c = n.command;
    static const char* const stage_names[6] = {"vs", "ps", "gs", "tcs", "tes", "cs"};
    std::string text;
    if (c.texture_count > most) text += std::format(" (the first {} of {} textures; gpu-hang.txt has all)", most, c.texture_count);
    for (u32 i = 0; i < c.texture_count && i < most; ++i) {
        const VkDiagCommand::Texture& t = c.textures[i];
        text += std::format(" {} slot {} = texture {} (NVN format {}, {}x{}x{}, {} levels, view from level {});", stage_names[t.stage < 6 ? t.stage : 0], t.slot, t.id, t.format, t.width, t.height, t.depth, t.levels, t.base_level);
    }
    return text;
}

// Whether a command of this kind is noted once it is recorded: its marker says that it has finished. (vk_queue.cpp, vk_texture.cpp and vk_resources.cpp note their clears, copies, fills, updates
// and uploads so: what is recorded can start with a scope or a barrier of its own. The copy into the flip ring is noted before.)
bool noted_after(std::string_view kind) {
    if (kind == "copy window texture to flip image") return false;
    return kind.starts_with("clear") || kind.starts_with("copy") || kind.starts_with("fill") || kind.starts_with("update") || kind.starts_with("texture") || kind.starts_with("begin");
}

// The commands that may be the unfinished one when the last bottom-of-pipe marker is `last`'s: at most two, in the order they were recorded. `next` is the command noted after it (null: none).
//   last noted before it ran, next too:       last (everything before it had finished, and next's marker waits for it)
//   last noted before it ran, next after:     last or next (next's marker is behind both)
//   last noted after it ran:                  next (last had finished)
struct Unfinished {
    const Note* first = nullptr;
    const Note* second = nullptr;
};
Unfinished unfinished(const Note& last, const Note* next) {
    if (noted_after(last.command.kind)) return {next, nullptr};
    return {&last, next && noted_after(next->command.kind) ? next : nullptr};
}
Unfinished unfinished_at(u64 marker) {
    const Note& last = g_ring[marker % kRing];
    if (last.seq != marker) return {};
    const Note* next = nullptr;  // the queue's: another queue's notes can lie between
    for (u64 seq = marker + 1; !next && seq < marker + 64 && g_ring[seq % kRing].seq == seq; ++seq)
        if (g_ring[seq % kRing].command.queue == last.command.queue) next = &g_ring[seq % kRing];
    return unfinished(last, next);
}

std::string unfinished_text(const Unfinished& u) {
    if (!u.first) return " (no command noted after it: the GPU had finished what was noted)";
    std::string text = " " + describe(*u.first) + ";" + hung_detail(*u.first, 8);
    if (u.second) text += " or " + describe(*u.second) + ", noted once it was recorded;" + hung_detail(*u.second, 8);
    return text;
}

std::FILE* open_diagnostic(const fs::path& path) {
#ifdef _WIN32
    return _wfopen(path.c_str(), L"wb");
#else
    return std::fopen(path.c_str(), "wb");
#endif
}

// gpu-hang.txt: the hung command and every uniform and storage buffer its stages read, word by word, as the guest's memory holds them now, and whether that memory is the GPU's
// own (a CPU-visible pool: imported, the GPU reads these very bytes) or a device-local pool's (the GPU has its own copy). The words the game may have written since the command was
// recorded are the only difference from what the GPU read. Then what every entry of the global texture and image arrays holds, and whether its texture is still alive: a handle
// read from those buffers names an entry by its low 20 bits. A plain file: the process is alive at a stall.
void write_hang_file(const Unfinished& u, const std::string& when) {
    // the buffers of the one of the two that runs a shader
    const auto shader = [](const Note& n) { const std::string_view kind(n.command.kind); return kind.starts_with("draw") || kind == "dispatch"; };
    const Note& n = u.second && !shader(*u.first) ? *u.second : *u.first;
    if (g_reports_dir.empty()) return;
    const fs::path path = g_reports_dir / "gpu-hang.txt";
    std::FILE* f = open_diagnostic(path);
    if (!f) return;
    const VkDiagCommand& c = n.command;
    std::fprintf(f, "Written %s.\nThe command the GPU did not finish (GPU breadcrumbs): %s%s\n", when.c_str(), describe(*u.first).c_str(), u.second ? (" or " + describe(*u.second)).c_str() : "");
    std::fprintf(f, "textures:%s\n", hung_detail(n).c_str());
    const bool dispatch = std::string_view(c.kind) == "dispatch";
    auto dump = [&](u32 s, const char* what, const VkDiagCommand::Bound& b, u32 limit) {
        const u32 bytes = static_cast<u32>(std::min<u64>(b.size, limit)) & ~3u;
        const bool shared = bytes && nvn_gpu_to_host(b.address, bytes);
        std::fprintf(f, "\n%s %s%u at 0x%llx, 0x%llx bytes%s (%s):\n", s == 0 ? (dispatch ? "compute" : "vertex") : "pixel", what, b.index, static_cast<unsigned long long>(b.address), static_cast<unsigned long long>(b.size),
                     b.size > limit ? std::format(", the first 0x{:x} shown", limit).c_str() : "", shared ? "a CPU-visible pool: the GPU reads these bytes" : "a device-local pool: the GPU reads its own copy");
        const u8* data = bytes ? static_cast<const u8*>(nvn_gpu_memory(b.address, bytes)) : nullptr;
        if (!data) {
            std::fprintf(f, "  (not in a live pool)\n");
            return;
        }
        for (u32 w = 0; w < bytes / 4; ++w) {
            if (w % 8 == 0) std::fprintf(f, "  %04x:", w * 4);
            u32 word;
            float v;
            std::memcpy(&word, data + 4 * w, 4);
            std::memcpy(&v, &word, 4);
            std::fprintf(f, " %08x(%g)", word, static_cast<double>(v));
            if (w % 8 == 7 || w + 1 == bytes / 4) std::fprintf(f, "\n");
        }
    };
    for (u32 s = 0; s < 2; ++s) {
        for (u32 i = 0; i < c.stage_uniform_count[s]; ++i) dump(s, "uniform bank c", c.stage_uniform[s][i], 0x1000);
        for (u32 i = 0; i < c.stage_storage_count[s]; ++i) dump(s, "storage slot ", c.stage_storage[s][i], 0x2000);
    }
    std::fprintf(f, "\nThe global arrays (a bindless handle names entry handle & 0xFFFFF): %s", vk_draw_slots_text().c_str());
    std::fclose(f);
    crash_ring_append(std::format("the hung command's uniform and storage buffers, word by word, and the global texture arrays: {}\n", display(path)).c_str(), true);
}

// The breadcrumbs as text, for the forensics file: per queue that has any, what the front end reached and what had finished, and the command that had not.
std::string crumbs_text() {
    if (!g_crumbs.words) return {};
    const u64 noted = g_seq.load();
    std::string text;
    for (u32 q = 0; q < kCrumbQueues; ++q) {
        const u64 reached = crumb_seq(g_crumbs.words[2 * q], noted), finished_before = crumb_seq(g_crumbs.words[2 * q + 1], noted);
        if (!reached && !finished_before) continue;
        text += std::format(" queue {}: the GPU's front end reached #{}; the last marker behind finished work is #{}'s; not finished (when work was pending: in a hang, the hung command):", q, reached, finished_before);
        text += g_ring[finished_before % kRing].seq == finished_before ? unfinished_text(unfinished_at(finished_before)) : " (no longer in the ring of notes);";
        if (reached > finished_before) text += std::format(" the {} after it were read ahead;", reached - finished_before);
    }
    return text.empty() ? " (no breadcrumb written yet)" : text;
}

std::atomic<bool> g_crumbs_written{false};  // the breadcrumbs went to the forensics file at a stall: the loss that follows does not write them again (the crash area is 8 KiB)
std::atomic<bool> g_hang_file_written{false};

// What the breadcrumbs say, into the forensics file, and gpu-hang.txt for the command they name: once per run, from host memory, with no driver call. `when` says at what
// ("at the stall ..." or "at the loss ..."). Called by the completion thread as soon as it sees the stall (the GPU is still hung then), by the recording thread at the gate, and
// at the loss, whichever comes first.
void hang_evidence(const std::string& when) {
    if (!g_crumbs.words) return;
    if (!g_crumbs_written.exchange(true)) crash_ring_append(("GPU breadcrumbs " + when + ":" + crumbs_text() + "\n").c_str(), true);
    if (g_hang_file_written.exchange(true)) return;
    const u64 noted = g_seq.load();
    for (u32 q = 0; q < kCrumbQueues; ++q)
        if (const u64 marker = crumb_seq(g_crumbs.words[2 * q + 1], noted); marker)
            if (const Unfinished u = unfinished_at(marker); u.first) {
                write_hang_file(u, when);
                break;
            }
}

// The stall gate (vk_diag.h): set by a queue's completion thread when the GPU has work and makes no progress, cleared when it moves again.
std::atomic<bool> g_stalled{false};
std::mutex g_stall_lock;
std::condition_variable g_stall_cv;

void wait_while_stalled() {
    const std::string line = std::format("the GPU has made no progress for {} ms with work pending (at command {}, present {}): recording waits, so that a reset reaches the device-lost report and not "
                                         "a driver call\n", kVkDiagStallMs, g_seq.load(), g_present.load());
    crash_ring_append(line.c_str(), true);
    hang_evidence("at the stall (the recording thread's next command)");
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
        // the GPU moved again: that stall was slow work, not a hang, and the next stall writes its own evidence (over this one's gpu-hang.txt)
        g_crumbs_written.store(false);
        g_hang_file_written.store(false);
        std::lock_guard lock(g_stall_lock);
        g_stall_cv.notify_all();
    }
}

void vk_diag_stall_seen(u32 queue, u64 completed, u64 submitted, u64 since_progress_ms) {
    const std::string when = std::format("at the stall (queue {} at timeline value {} of {} submitted, no progress for {} ms; the last command noted {}, present {})", queue, completed, submitted,
                                         since_progress_ms, g_seq.load(), g_present.load());
    crash_ring_append(("the completion thread sees the GPU stalled: " + when + "\n").c_str(), true);
    hang_evidence(when);
}

namespace {

// The text of a command's record, from its parts: the stages' hash texts ("-" for none), the counts and the buffers the stage read (any type with index, address and size).
template <class Bound>
size_t format_record_text(char* out, size_t size, u64 seq, u64 present, u32 queue, const char* kind, const char* const hash[3], u32 a, u32 b, u32 c, u32 d, const Bound* storage, u32 storage_count,
                          const Bound* uniform, u32 uniform_count) {
    RecordText text(out, size);
    text.put('#');
    text.put_dec(seq);
    text.put(" present=");
    text.put_dec(present);
    text.put(" queue=");
    text.put_dec(queue);
    if (std::string_view(kind) == "dispatch") {
        text.put(" kind=dispatch compute=");
        text.put_most(hash[0], 12);
        text.put(" groups=");
        text.put_dec(a);
        text.put('x');
        text.put_dec(b);
        text.put('x');
        text.put_dec(c);
        if (d > 1) {  // internal resolution: N * N sub-dispatches of one command, one note
            text.put(" reps=");
            text.put_dec(d);
        }
    } else {
        text.put(" kind=");
        text.put(kind);
        text.put(" vertex=");
        text.put_most(hash[0], 12);
        text.put(" fragment=");
        text.put_most(hash[1], 12);
        text.put(" other=");
        text.put_most(hash[2], 12);
        text.put(" count=");
        text.put_dec(a);
        text.put(" instances=");
        text.put_dec(b);
        text.put(" base_vertex=");
        text.put_signed(static_cast<s32>(c));
        text.put(" topology=");
        text.put_dec(d);
    }
    // the buffers the stage reads through c0 (storage, by slot) and c3 and up (uniform, by bank): "storage=3:0x<address>+0x<size> uniform=3:..."; an entry is only started with 48 bytes left
    auto bounds = [&](const Bound* list, u32 count, const char* first) {
        for (u32 i = 0; i < count && text.length() + 48 < size; ++i) {
            if (i == 0) text.put(first);
            else text.put(',');
            text.put_dec(list[i].index);
            text.put(":0x");
            text.put_hex(list[i].address);
            text.put("+0x");
            text.put_hex(list[i].size);
        }
    };
    bounds(storage, storage_count, " storage=");
    bounds(uniform, uniform_count, " uniform=");
    text.finish();
    return text.length();
}

}  // namespace

size_t vk_diag_format_record(char* out, size_t size, u64 seq, u64 present, const VkDiagCommand& command) {
    auto hash = [](const ShaderRow* row) { return row ? row->hash.c_str() : "-"; };
    const char* const hashes[3] = {hash(command.stages[0]), hash(command.stages[1]), hash(command.stages[2])};
    return format_record_text(out, size, seq, present, command.queue, command.kind, hashes, command.a, command.b, command.c, command.d, command.storage, command.storage_count, command.uniform, command.uniform_count);
}

size_t vk_diag_format_crash_record(char* out, size_t size, u64 seq, const VkDiagCrashRecord& r) {
    const char* const hashes[3] = {r.hash[0], r.hash[1], r.hash[2]};
    return format_record_text(out, size, seq, r.present, r.queue, r.kind, hashes, r.a, r.b, r.c, r.d, r.storage, r.storage_count, r.uniform, r.uniform_count);
}

namespace {

thread_local Note* t_pending_note = nullptr;  // the note vk_diag_note_begin handed out on this thread, until vk_diag_note_end

}  // namespace

VkDiagCrashRecord vk_diag_crash_record_of(const VkDiagCommand& command, u64 present) {
    VkDiagCrashRecord r;
    r.queue = command.queue;
    r.a = command.a;
    r.b = command.b;
    r.c = command.c;
    r.d = command.d;
    r.present = present;
    std::memcpy(r.kind, command.kind, strnlen(command.kind, sizeof r.kind - 1));
    for (u32 i = 0; i < 3; ++i) {
        if (const ShaderRow* row = command.stages[i]) std::memcpy(r.hash[i], row->hash.data(), std::min<size_t>(row->hash.size(), 12));
        else r.hash[i][0] = '-';
    }
    r.storage_count = static_cast<u8>(std::min<u32>(command.storage_count, 4));
    r.uniform_count = static_cast<u8>(std::min<u32>(command.uniform_count, 3));
    for (u32 i = 0; i < r.storage_count; ++i) r.storage[i] = {command.storage[i].index, command.storage[i].address, command.storage[i].size};
    for (u32 i = 0; i < r.uniform_count; ++i) r.uniform[i] = {command.uniform[i].index, command.uniform[i].address, command.uniform[i].size};
    return r;
}

namespace {

// What a note needs once its command is in the ring: the label for the validation layer, the crash forensics record, the driver's checkpoint and the GPU breadcrumbs.
void note_finish(VkCommandBuffer cb, Note& n, u64 seq) {
    const VkDiagCommand& command = n.command;
    if (vk().validation && vkCmdInsertDebugUtilsLabelEXT) {  // the layer names the command in a message that carries the command buffer's labels (--vk-validation)
        const std::string name = std::format("command #{} {} present {} vs={} fs={}", seq, command.kind, n.present, stage_name(command.stages[0]), stage_name(command.stages[1]));
        VkDebugUtilsLabelEXT label{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
        label.pLabelName = name.c_str();
        vkCmdInsertDebugUtilsLabelEXT(cb, &label);
    }
    if (crash_ring_active()) {  // the crash forensics file keeps the last 256: the fields, as they are (the text is made when the file is read), and one store into the slot, no allocation
        const VkDiagCrashRecord r = vk_diag_crash_record_of(command, n.present);
        crash_ring_record_binary(seq, &r, sizeof r);
    }
    if (g_checkpoint_commands && vk().checkpoints && vkCmdSetCheckpointNV) vkCmdSetCheckpointNV(cb, reinterpret_cast<const void*>(static_cast<uintptr_t>(seq)));
    if (crumbs_ready()) {  // the breadcrumbs (above): reached, and everything before it finished
        const VkDeviceSize at = (command.queue % kCrumbQueues) * 8;
        vkCmdWriteBufferMarkerAMD(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_crumbs.buffer, at, static_cast<u32>(seq));
        vkCmdWriteBufferMarkerAMD(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_crumbs.buffer, at + 4, static_cast<u32>(seq));
    }
}

}  // namespace

u64 vk_diag_mark(VkCommandBuffer cb, const VkDiagCommand& command) {
    if (g_stalled.load(std::memory_order_relaxed)) wait_while_stalled();
    const u64 seq = g_seq.fetch_add(1) + 1;
    Note& n = g_ring[seq % kRing];
    n.seq = seq;
    n.command = command;
    n.present = g_present.load(std::memory_order_relaxed);
    note_finish(cb, n, seq);
    return seq;
}

VkDiagCommand& vk_diag_note_begin(u32 queue) {
    if (g_stalled.load(std::memory_order_relaxed)) wait_while_stalled();
    const u64 seq = g_seq.fetch_add(1) + 1;
    Note& n = g_ring[seq % kRing];
    n.seq = seq;
    VkDiagCommand& c = n.command;
    c.kind = "";
    c.stages[0] = c.stages[1] = c.stages[2] = nullptr;
    c.a = c.b = c.c = c.d = 0;
    c.queue = queue;
    c.storage_count = c.uniform_count = c.texture_count = 0;
    c.stage_uniform_count[0] = c.stage_uniform_count[1] = 0;
    c.stage_storage_count[0] = c.stage_storage_count[1] = 0;
    t_pending_note = &n;
    return c;
}

u64 vk_diag_note_end(VkCommandBuffer cb, VkDiagCommand& command) {
    Note& n = *t_pending_note;
    if (&n.command != &command) vk_stop("diagnostics", "vk_diag_note_end was given a command that vk_diag_note_begin did not hand out last");
    n.present = g_present.load(std::memory_order_relaxed);
    note_finish(cb, n, n.seq);
    return n.seq;
}
u64 vk_diag_commands_noted() { return g_seq.load(std::memory_order_relaxed); }

// ---- naming a command, and --gpu-sync ---------------------------------------------------------------------------------------------------------------------

namespace {

constexpr u32 kDetailRing = 64;
struct GpuSyncState {
    NvnOptions::GpuSync mode = NvnOptions::GpuSync::Off;
    u32 from = 0, timeout_ms = 500;
    std::atomic<u64> synced_seq{0};  // the last command known to have run (the commands after it are the suspects of a wait that times out)
    std::atomic<u64> waits{0}, slowest_us{0};
    std::atomic<u64> slowest_seq{0};
    std::atomic<bool> hung{false};
    std::mutex detail_lock;
    std::array<std::pair<u64, std::string>, kDetailRing> detail;
} g_sync;

}  // namespace

void vk_diag_detail(u64 seq, std::string text) {
    std::lock_guard lock(g_sync.detail_lock);
    g_sync.detail[seq % kDetailRing] = {seq, std::move(text)};
}

std::string vk_diag_describe_command(u64 seq, bool buffers) {
    if (seq == 0 || seq > g_seq.load()) return "(no command noted yet)";
    const Note n = g_ring[seq % kRing];
    if (n.seq != seq) return std::format("#{} (no longer in the ring of the last {})", seq, kRing);
    std::string text = describe(n);
    if (!buffers) return text;
    const VkDiagCommand& c = n.command;
    for (u32 i = 0; i < c.storage_count; ++i) text += std::format("; storage buffer {} 0x{:x}+0x{:x}: {}", c.storage[i].index, c.storage[i].address, c.storage[i].size, nvn_describe_address(c.storage[i].address));
    for (u32 i = 0; i < c.uniform_count; ++i) text += std::format("; uniform buffer (bank c{}) 0x{:x}+0x{:x}: {}", c.uniform[i].index, c.uniform[i].address, c.uniform[i].size, nvn_describe_address(c.uniform[i].address));
    std::lock_guard lock(g_sync.detail_lock);
    if (g_sync.detail[seq % kDetailRing].first == seq) text += "; " + g_sync.detail[seq % kDetailRing].second;
    return text;
}

namespace {
struct TraceState {
    u32 from = 0, to = 0, step_from = 0, step_to = 0;
    std::string stage;
    std::mutex lock;
    std::FILE* file = nullptr;
} g_trace;

std::string words_hex_host(const void* host, u64 size) {
    const u64 n = std::min<u64>(size, 128) & ~u64{3};
    std::string text;
    for (u64 i = 0; i < n / 4; ++i) {
        u32 word;
        std::memcpy(&word, static_cast<const u8*>(host) + 4 * i, 4);
        text += std::format("{}{:08x}", i ? " " : "", word);
    }
    return text;
}

std::string words_hex(u64 gpu_address, u64 size) {
    const u64 n = std::min<u64>(size, 128) & ~u64{3};
    const void* host = n ? nvn_gpu_memory(gpu_address, n) : nullptr;
    return host ? words_hex_host(host, size) : "(no host memory behind the address)";
}
}  // namespace

void vk_diag_gpu_sync_start(const NvnOptions& options) {
    g_sync.mode = options.gpu_sync;
    g_checkpoint_commands = options.nv_diagnostics || options.gpu_sync != NvnOptions::GpuSync::Off;  // the driver's checkpoint after every command: on request only
    g_sync.from = options.gpu_sync_from;
    g_sync.timeout_ms = options.gpu_sync_timeout_ms;
    g_trace.from = options.trace_from;
    g_trace.to = options.trace_to;
    g_trace.step_from = options.trace_step_from;
    g_trace.step_to = options.trace_step_to;
    g_trace.stage = options.trace_stage;
    if (!options.crash_file.empty()) g_reports_dir = options.crash_file.parent_path();
    if (g_trace.from || g_trace.step_from) {
        const fs::path path = options.crash_file.parent_path() / "command-trace.txt";
        g_trace.file = open_diagnostic(path);
        if (!g_trace.file) fail("cannot create {}", display(path));
    }
}

bool vk_diag_trace_on() {
    const u64 present = g_present.load(std::memory_order_relaxed);
    if (!g_trace.file) return false;
    if (g_trace.step_from) {
        const u64 step = frame_rate_step_number();
        if (step >= g_trace.step_from && step <= g_trace.step_to) return true;
    }
    return g_trace.from != 0 && present >= g_trace.from && present <= g_trace.to;
}

void vk_diag_trace(u64 seq) {
    if (!vk_diag_trace_on() || seq == 0) return;
    const Note n = g_ring[seq % kRing];
    if (n.seq != seq) return;
    const VkDiagCommand& c = n.command;
    if (!g_trace.stage.empty()) {
        bool match = false;
        for (const ShaderRow* row : c.stages) match |= row && row->hash.starts_with(g_trace.stage);
        if (!match) return;
    }
    std::string text = vk_diag_describe_command(seq, true) + "\n";
    // the frame-rate enhancement's pass this draw is recorded in: its number, its place in the step, the display slot it is planned to flip at, the slot its step was due at, and the step period in slots
    // (slot: planned at the decision, used: the slot the interpolation timed the pass by, flipped_before: the slot the pass before really flipped at)
    if (frame_rate_on()) text += std::format("    pass {} index {} slot {} anchor {:.3f} step_slots {:.4f} used {:.0f} flipped_before {}\n", frame_rate_pass_number(), frame_rate_pass_index(), frame_rate_pass_slot(), frame_rate_pass_anchor(), frame_rate_step_slots(),
                                             vk_interp_on() ? vk_interp_pass_slot() : 0.0, frame_rate_pass_number() ? frame_rate_flip_slot_of(frame_rate_pass_number() - 1) : 0);
    for (u32 i = 0; i < c.uniform_count; ++i) {
        text += std::format("    uniform bank c{} first words: {}\n", c.uniform[i].index, words_hex(c.uniform[i].address, c.uniform[i].size));
        // the frame-rate enhancement's interpolation: the words the draw binds instead (the buffer shown between the game's last two states, vk_interpolate.h)
        if (c.uniform[i].shown) text += std::format("    uniform bank c{} shown words: {}\n", c.uniform[i].index, words_hex_host(reinterpret_cast<const void*>(c.uniform[i].shown), c.uniform[i].size));
        if (!g_trace.stage.empty() && c.uniform[i].index == 5 && c.uniform[i].size == kInterpCameraBytes) {
            text += std::format("    uniform bank c5 view-projection words: {}\n", words_hex(c.uniform[i].address + kInterpViewProjectionOffset, kInterpMatrixBytes));
            if (c.uniform[i].shown) text += std::format("    uniform bank c5 shown view-projection words: {}\n", words_hex_host(reinterpret_cast<const void*>(c.uniform[i].shown + kInterpViewProjectionOffset), kInterpMatrixBytes));
        }
        if (!g_trace.stage.empty() && c.uniform[i].index == kInterpCameraRingBank && c.uniform[i].size == kInterpCameraRingBytes) {
            for (u32 offset = 0x80; offset < kInterpCameraRingBytes; offset += 0x40) {
                text += std::format("    uniform bank c8 words at {:#x}: {}\n", offset, words_hex(c.uniform[i].address + offset, 0x40));
                if (c.uniform[i].shown) text += std::format("    uniform bank c8 shown words at {:#x}: {}\n", offset, words_hex_host(reinterpret_cast<const void*>(c.uniform[i].shown + offset), 0x40));
            }
        }
    }
    for (u32 i = 0; i < c.storage_count; ++i) text += std::format("    storage buffer {} first words: {}\n", c.storage[i].index, words_hex(c.storage[i].address, c.storage[i].size));
    {
        std::lock_guard lock(g_trace.lock);
        if (std::fputs(text.c_str(), g_trace.file) >= 0 && std::fflush(g_trace.file) == 0) return;
    }
    vk_stop("command trace", "could not write command-trace.txt");
}
bool vk_diag_gpu_sync_on() { return g_sync.mode != NvnOptions::GpuSync::Off && g_present.load(std::memory_order_relaxed) >= g_sync.from; }
bool vk_diag_gpu_sync_commands() { return g_sync.mode == NvnOptions::GpuSync::Command && g_present.load(std::memory_order_relaxed) >= g_sync.from; }
bool vk_diag_gpu_sync_before_dispatch() { return (g_sync.mode == NvnOptions::GpuSync::BeforeDispatch || g_sync.mode == NvnOptions::GpuSync::Command) && g_present.load(std::memory_order_relaxed) >= g_sync.from; }
bool vk_diag_gpu_sync_after_dispatch() { return g_sync.mode == NvnOptions::GpuSync::AfterDispatch && g_present.load(std::memory_order_relaxed) >= g_sync.from; }
const char* gpu_sync_mode_name(NvnOptions::GpuSync mode) {
    switch (mode) {
        case NvnOptions::GpuSync::Submit: return "submit";
        case NvnOptions::GpuSync::Command: return "command";
        case NvnOptions::GpuSync::BeforeDispatch: return "before-dispatch";
        case NvnOptions::GpuSync::AfterDispatch: return "after-dispatch";
        default: return "off";
    }
}
u32 vk_diag_gpu_sync_timeout_ms() { return g_sync.timeout_ms; }
void vk_diag_gpu_sync_done() { g_sync.synced_seq.store(g_seq.load(std::memory_order_relaxed), std::memory_order_relaxed); }
static std::atomic<bool> g_gpu_gone{false};  // a device loss was seen, or a wait hit its limit (vk_diag_note_device_lost)
bool vk_diag_gpu_hung() { return g_sync.hung.load(std::memory_order_relaxed) || g_gpu_gone.load(std::memory_order_relaxed); }

// The checkpoint report from a thread of its own with a limit: the driver of a hung GPU may not answer, and the report must not keep the process from ending.
[[noreturn]] void vk_diag_gpu_sync_timeout(u32 queue, u64 value, u64 reached, const char* where) {
    g_sync.hung.store(true);
    const u64 last = g_seq.load(), first = g_sync.synced_seq.load();
    std::string text = std::format("--gpu-sync {}: {} (queue {}, timeline value {}, limit {} ms, the queue had reached {}), at present {}. A timeout comes before the operating system resets the GPU. Commands noted "
                                   "since the last wait that ended in time (#{} to #{}; the guilty one is among them, the last first):",
                                   gpu_sync_mode_name(g_sync.mode), where, queue, value, g_sync.timeout_ms, reached, g_present.load(), first + 1, last);
    u32 listed = 0;
    for (u64 seq = last; seq > first && listed < 12; --seq, ++listed) text += std::format("\n  {}", vk_diag_describe_command(seq, listed < 3));
    if (last > first + 12) text += std::format("\n  ... and {} earlier ones", last - first - 12);
    // What the driver reached: the checkpoints (the markers are command numbers), asked from a helper thread with a limit of 1.5 s.
    struct Answer {
        std::mutex lock;
        std::condition_variable done;
        std::string text;
        bool ready = false;
    };
    auto answer = std::make_shared<Answer>();
    std::thread([answer] {
        std::string report = vk_diag_device_lost_report();
        std::lock_guard lock(answer->lock);
        answer->text = std::move(report);
        answer->ready = true;
        answer->done.notify_all();
    }).detach();
    {
        std::unique_lock lock(answer->lock);
        if (answer->done.wait_for(lock, std::chrono::milliseconds(1500), [&] { return answer->ready; })) text += "\nthe driver's checkpoints and device fault report:" + answer->text;
        else text += "\nthe driver did not answer the checkpoint query within 1.5 s";
    }
    text += "\n";
    crash_ring_append(text.c_str(), true);  // to stderr and the forensics file first: the stop below may be slow on a hung device
    vk_stop("gpu-sync", text);
}

namespace {

void sync_report(JsonWriter& json) {
    json.key("gpu_sync").begin_object().field("mode", gpu_sync_mode_name(g_sync.mode));
    json.field("from_present", g_sync.from).field("timeout_ms", g_sync.timeout_ms).field("waits", g_sync.waits.load()).field("slowest_wait_us", g_sync.slowest_us.load()).field("slowest_wait_command", g_sync.slowest_seq.load());
    json.field("timed_out", g_sync.hung.load()).end_object();
}

}  // namespace

void vk_diag_gpu_sync_note_wait(u64 microseconds) {
    g_sync.waits.fetch_add(1, std::memory_order_relaxed);
    u64 seen = g_sync.slowest_us.load(std::memory_order_relaxed);
    while (microseconds > seen && !g_sync.slowest_us.compare_exchange_weak(seen, microseconds, std::memory_order_relaxed)) {}
    if (microseconds >= seen) g_sync.slowest_seq.store(g_seq.load(std::memory_order_relaxed), std::memory_order_relaxed);
}

std::string vk_diag_note_device_lost(const char* where) {
    g_gpu_gone.store(true);
    // Before anything asks the driver: recording waits at its next command (the stall gate), and the file says the loss was seen, in case the report below never returns
    // (a driver that holds its lock while it resets) or the recording thread dies in the driver first.
    vk_diag_set_stalled(true);
    crash_ring_append(std::format("DEVICE_LOST seen at {} (last command noted {}, present {}): asking the driver for its report\n", where, g_seq.load(), g_present.load()).c_str(), true);
    hang_evidence(std::format("at the loss (seen at {})", where));  // before any driver call (one crashed in its report, present 16278)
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
    if (v.checkpoints && !g_checkpoint_commands) text += " no driver checkpoints were set (run --nv-diagnostics or --gpu-sync makes them): the GPU breadcrumbs name the command;";
    if (v.checkpoints && g_checkpoint_commands && vkGetQueueCheckpointDataNV) {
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
        crash_ring_append(("DEVICE_LOST checkpoints (before the fault query, which can crash the driver):" + text + "\n").c_str(), true);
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
        const VkResult first = vkGetDeviceFaultInfoEXT(v.device, &counts, nullptr);
        // Into the file before the second call: what the driver said it has. That call used to pass the driver's vendorBinarySize back with no buffer for the binary
        // (pVendorBinaryData null), and the driver wrote its crash dump to address 0: the write of 0x0 in nvoglv64.dll+0xeaacfc after every loss so far (2026-11-29).
        // The binary is not wanted (deviceFaultVendorBinary is not enabled), so its size goes back as 0, and nothing is written there.
        crash_ring_append(std::format("device fault query: VkResult {}, {} addresses, {} vendor records, a vendor binary of {} bytes (not asked for)\n", static_cast<int>(first), counts.addressInfoCount,
                                      counts.vendorInfoCount, counts.vendorBinarySize).c_str(), true);
        if (first == VK_SUCCESS || first == VK_INCOMPLETE) {
            counts.addressInfoCount = std::min<u32>(counts.addressInfoCount, 64);
            counts.vendorInfoCount = std::min<u32>(counts.vendorInfoCount, 64);
            counts.vendorBinarySize = 0;
            std::vector<VkDeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
            std::vector<VkDeviceFaultVendorInfoEXT> vendors(counts.vendorInfoCount);
            VkDeviceFaultInfoEXT info{VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT};
            info.pAddressInfos = addresses.empty() ? nullptr : addresses.data();
            info.pVendorInfos = vendors.empty() ? nullptr : vendors.data();
            info.pVendorBinaryData = nullptr;
            const VkResult second = vkGetDeviceFaultInfoEXT(v.device, &counts, &info);
            if (second == VK_SUCCESS || second == VK_INCOMPLETE) {
                std::string fault = std::format(" device fault: {};", info.description);
                for (u32 i = 0; i < counts.addressInfoCount && i < addresses.size(); ++i) {
                    const VkDeviceFaultAddressInfoEXT& a = addresses[i];
                    static const char* const kinds[] = {"none", "read of an invalid address", "write to an invalid address", "execution at an invalid address", "instruction pointer (unknown)",
                                                        "instruction pointer (invalid)", "instruction pointer (fault)"};
                    const u32 kind = static_cast<u32>(a.addressType);
                    fault += std::format(" {} at 0x{:x} (precision 0x{:x});", kind < std::size(kinds) ? kinds[kind] : "address type ?", a.reportedAddress, a.addressPrecision);
                }
                for (u32 i = 0; i < counts.vendorInfoCount && i < vendors.size(); ++i)
                    fault += std::format(" vendor {} code 0x{:x} data 0x{:x};", vendors[i].description, vendors[i].vendorFaultCode, vendors[i].vendorFaultData);
                crash_ring_append(("DEVICE_LOST fault report:" + fault + "\n").c_str(), true);
                text += fault;
            } else {
                crash_ring_append(std::format("device fault query: the second call returned VkResult {}\n", static_cast<int>(second)).c_str(), true);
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
    json.field("checkpoints", v.checkpoints).field("checkpoint_per_command", g_checkpoint_commands).field("device_fault_report", v.device_fault).field("robust_image_access", v.robust_images).field("shader_guard_blocks", g_guard_budget);
    json.field("commands_noted", total).field("nv_device_diagnostics_config", v.nv_diagnostics);
    json.field("breadcrumbs", v.buffer_marker ? (g_crumbs.words ? crumbs_text() : std::string(" (none written)")) : std::string("off (on in play through the window)"));
    sync_report(json);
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
        if (kind == 9)
            vk_stop("shader guard", std::format("stage {} at 0x{:x} loaded c{}[0x{:x}] after its memory pool was finalized ({})", stage_name(vk_shader_with_tag(tag)), offset, value, limit, where));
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

// ---- the self-test ---------------------------------------------------------------------------------------------------------------------------------------

namespace {

// The record as vk_diag_mark made it with snprintf before the formatter above: what the self-test holds the formatter to.
std::string reference_record(u64 seq, u64 present, const VkDiagCommand& command) {
    auto hash = [](const ShaderRow* row) { return row ? row->hash.c_str() : "-"; };
    char text[kCrashRingRecordBytes];
    if (std::string_view(command.kind) == "dispatch" && command.d > 1)
        std::snprintf(text, sizeof text, "#%llu present=%llu queue=%u kind=dispatch compute=%.12s groups=%ux%ux%u reps=%u", static_cast<unsigned long long>(seq), static_cast<unsigned long long>(present), command.queue,
                      hash(command.stages[0]), command.a, command.b, command.c, command.d);
    else if (std::string_view(command.kind) == "dispatch")
        std::snprintf(text, sizeof text, "#%llu present=%llu queue=%u kind=dispatch compute=%.12s groups=%ux%ux%u", static_cast<unsigned long long>(seq), static_cast<unsigned long long>(present), command.queue,
                      hash(command.stages[0]), command.a, command.b, command.c);
    else
        std::snprintf(text, sizeof text, "#%llu present=%llu queue=%u kind=%s vertex=%.12s fragment=%.12s other=%.12s count=%u instances=%u base_vertex=%d topology=%u", static_cast<unsigned long long>(seq),
                      static_cast<unsigned long long>(present), command.queue, command.kind, hash(command.stages[0]), hash(command.stages[1]), hash(command.stages[2]), command.a, command.b,
                      static_cast<s32>(command.c), command.d);
    size_t at = std::strlen(text);
    for (u32 i = 0; i < command.storage_count && at + 48 < sizeof text; ++i)
        at += static_cast<size_t>(std::snprintf(text + at, sizeof text - at, "%s%u:0x%llx+0x%llx", i == 0 ? " storage=" : ",", command.storage[i].index, static_cast<unsigned long long>(command.storage[i].address),
                                                static_cast<unsigned long long>(command.storage[i].size)));
    for (u32 i = 0; i < command.uniform_count && at + 48 < sizeof text; ++i)
        at += static_cast<size_t>(std::snprintf(text + at, sizeof text - at, "%s%u:0x%llx+0x%llx", i == 0 ? " uniform=" : ",", command.uniform[i].index, static_cast<unsigned long long>(command.uniform[i].address),
                                                static_cast<unsigned long long>(command.uniform[i].size)));
    return text;
}

}  // namespace

void vk_diag_selftest(const std::function<void(std::string_view, bool)>& check) {
    ShaderRow vertex, pixel, other, empty;
    vertex.hash = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    pixel.hash = "fedcba98";  // shorter than the 12 characters the record keeps
    other.hash = "00ff00ff00ff00ff00ff";
    const ShaderRow* const rows[] = {&vertex, &pixel, &other, &empty, nullptr};
    static const char* const kinds[] = {"draw", "draw indexed", "dispatch", "texture upload", "copy texture", "clear texture", "begin rendering", "a kind with a long name that runs on and on to push the record toward its end"};
    u64 state = 0x2545F4914F6CDD1Dull;
    auto next = [&] {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    };
    auto wide = [&](u64 r) -> u64 { return (r & 3) == 0 ? ~u64{0} : (r & 3) == 1 ? r >> 33 : r; };  // a mix of small, large and the largest values
    u32 cases = 0, mismatches = 0, cut = 0, compact_cases = 0, compact_mismatches = 0;
    std::string first_difference, compact_difference;
    for (u32 i = 0; i < 4000; ++i) {
        VkDiagCommand command;
        command.kind = kinds[next() % std::size(kinds)];
        for (const ShaderRow*& stage : command.stages) stage = rows[next() % std::size(rows)];
        command.a = static_cast<u32>(wide(next()));
        command.b = static_cast<u32>(wide(next()));
        command.c = static_cast<u32>(wide(next()));
        command.d = static_cast<u32>(wide(next()));
        command.queue = static_cast<u32>(next() % 5);
        command.storage_count = static_cast<u32>(next() % 5);
        command.uniform_count = static_cast<u32>(next() % 4);
        for (u32 k = 0; k < command.storage_count; ++k) command.storage[k] = {static_cast<u32>(wide(next()) % 20), wide(next()), wide(next())};
        for (u32 k = 0; k < command.uniform_count; ++k) command.uniform[k] = {static_cast<u32>(wide(next()) % 20), wide(next()), wide(next())};
        const u64 seq = wide(next()), present = wide(next());
        char text[kCrashRingRecordBytes];
        const size_t length = vk_diag_format_record(text, sizeof text, seq, present, command);
        const std::string want = reference_record(seq, present, command);
        ++cases;
        if (std::strlen(command.kind) < 32) {  // the compact form (the hot path's) says the same
            char compact_text[kCrashRingRecordBytes];
            const VkDiagCrashRecord compact = vk_diag_crash_record_of(command, present);
            vk_diag_format_crash_record(compact_text, sizeof compact_text, seq, compact);
            ++compact_cases;
            if (want != compact_text) {
                ++compact_mismatches;
                if (compact_difference.empty()) compact_difference = std::format("wanted \"{}\", got \"{}\"", want, compact_text);
            }
        }
        cut += want.size() >= kCrashRingRecordBytes - 1;
        if (want != text || length != want.size()) {
            ++mismatches;
            if (first_difference.empty()) first_difference = std::format("wanted \"{}\", got \"{}\"", want, text);
        }
    }
    check(std::format("crash ring: the allocation-free record formatter writes the text of the snprintf version ({} commands of every kind, {} of them cut at the end of the record){}", cases, cut,
                      mismatches ? std::format(": {} differ, the first {}", mismatches, first_difference) : std::string()),
          mismatches == 0 && cut > 0);
    check(std::format("crash ring: the compact record the hot path writes reads as the same text ({} commands){}", compact_cases, compact_mismatches ? std::format(": {} differ, the first {}", compact_mismatches, compact_difference) : std::string()),
          compact_mismatches == 0 && compact_cases > 0);
    {  // which command the breadcrumbs name, by the kinds of the last marker's command and of the next one
        const auto note = [](u64 seq, const char* kind) {
            Note n;
            n.seq = seq;
            n.command.kind = kind;
            return n;
        };
        const Note draw_before = note(7, "draw indexed"), scope_end = note(7, "end rendering scope"), cleared = note(7, "clear texture"), draw_next = note(8, "draw"), copy_next = note(8, "copy texture to texture"),
                   upload_next = note(8, "texture upload"), flip_next = note(8, "copy window texture to flip image");
        const auto named = [](const Unfinished& u) { return std::pair<u64, u64>{u.first ? u.first->seq : 0, u.second ? u.second->seq : 0}; };
        using Two = std::pair<u64, u64>;
        check("breadcrumbs: a draw or dispatch whose marker is the last one is the unfinished command, and so is the draw behind a clear or a copy that has finished",
              named(unfinished(draw_before, &draw_next)) == Two{7, 0} && named(unfinished(draw_before, &flip_next)) == Two{7, 0} && named(unfinished(draw_before, nullptr)) == Two{7, 0} &&
                  named(unfinished(cleared, &draw_next)) == Two{8, 0} && named(unfinished(cleared, nullptr)) == Two{0, 0});
        check("breadcrumbs: a clear, copy or upload that hangs is named (its own marker is behind it, so the last one is the command's before it)",
              named(unfinished(scope_end, &copy_next)) == Two{7, 8} && named(unfinished(scope_end, &upload_next)) == Two{7, 8} && named(unfinished(cleared, &copy_next)) == Two{8, 0} &&
                  unfinished_text(unfinished(scope_end, &copy_next)).find("copy texture to texture") != std::string::npos);
    }
    // a record of a draw as the crash report knows it: the fields, in order, and the buffers
    VkDiagCommand draw;
    draw.kind = "draw indexed";
    draw.stages[0] = &vertex;
    draw.stages[1] = &pixel;
    draw.a = 36;
    draw.b = 2;
    draw.c = static_cast<u32>(-5);
    draw.d = 4;
    draw.storage_count = 1;
    draw.storage[0] = {3, 0x12345000, 0x40};
    draw.uniform_count = 1;
    draw.uniform[0] = {4, 0xabc0, 0x100};
    char text[kCrashRingRecordBytes];
    vk_diag_format_record(text, sizeof text, 7, 12, draw);
    check("crash ring: a draw's record reads as the crash report expects", std::string_view(text) == "#7 present=12 queue=0 kind=draw indexed vertex=0123456789ab fragment=fedcba98 other=- count=36 instances=2 base_vertex=-5 topology=4 storage=3:0x12345000+0x40 uniform=4:0xabc0+0x100");
}

}  // namespace ttyd
