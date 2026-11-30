#include "system/log.h"
#include "diagnostics/perf.h"

#include <atomic>
#include <chrono>
#include <deque>
#include <mutex>
#include <thread>

#include "system/kernel.h"

namespace ttyd {

namespace {

// A bounded queue of fixed slots (many producers, one reader at a time). Slot i holds sequence number i when it is free for
// the producer at position i, and i + 1 when that producer has published it. A message longer than a slot is cut into several
// slots; when every slot is full the message is dropped and counted.
constexpr u32 kSlots = 4096;
constexpr u32 kSlotBytes = 500;

struct Slot {
    std::atomic<u64> sequence{0};
    u32 size = 0;
    char text[kSlotBytes];
};

Slot g_ring[kSlots];
struct RingInit {
    RingInit() {
        for (u32 i = 0; i < kSlots; ++i) g_ring[i].sequence.store(i, std::memory_order_relaxed);
    }
} g_ring_init;
std::atomic<u64> g_head{0};  // next position to produce
u64 g_tail = 0;              // next position to drain (reader only, under g_read)
std::atomic<u64> g_dropped{0}, g_written{0};

std::mutex g_read;
std::FILE* g_file = nullptr;
std::deque<std::string> g_lines;  // the last lines, for reports
constexpr size_t kLineBytes = 4096;
std::string g_partial;
bool g_truncated = false;
std::atomic<bool> g_started{false};

void drain_locked() {
    for (;;) {
        Slot& slot = g_ring[g_tail % kSlots];
        if (slot.sequence.load(std::memory_order_acquire) != g_tail + 1) return;
        if (g_file) std::fwrite(slot.text, 1, slot.size, g_file);
        g_written.fetch_add(slot.size, std::memory_order_relaxed);
        for (u32 i = 0; i < slot.size; ++i) {
            if (slot.text[i] == '\n') {
                if (g_truncated) g_partial = "[truncated] " + g_partial;
                g_lines.push_back(std::move(g_partial));
                g_truncated = false;
                g_partial.clear();
                if (g_lines.size() > 256) g_lines.pop_front();
            } else if (slot.text[i] != '\r') {
                if (g_partial.size() == 2 * kLineBytes) { g_partial.erase(0, kLineBytes); g_truncated = true; }
                g_partial += slot.text[i];
            }
        }
        slot.sequence.store(g_tail + kSlots, std::memory_order_release);
        ++g_tail;
    }
}

void writer_main() {
    perf_thread_register("log writer");
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        std::lock_guard lock(g_read);
        drain_locked();
        if (g_file) std::fflush(g_file);
    }
}

}  // namespace

void log_start(const fs::path& path) {
    if (g_started.exchange(true)) return;
    fs::create_directories(path.parent_path());
#ifdef _WIN32
    g_file = _wfopen(path.c_str(), L"wb");
#else
    g_file = std::fopen(path.c_str(), "wb");
#endif
    std::thread(writer_main).detach();
}

// Called from guest threads: a memcpy into the ring, no locks, no allocation.
void log_write(const char* data, u64 size) {
    while (size > 0) {
        const u32 chunk = static_cast<u32>(std::min<u64>(size, kSlotBytes));
        for (;;) {
            u64 position = g_head.load(std::memory_order_relaxed);
            Slot& slot = g_ring[position % kSlots];
            const s64 diff = static_cast<s64>(slot.sequence.load(std::memory_order_acquire) - position);
            if (diff == 0) {
                if (!g_head.compare_exchange_weak(position, position + 1, std::memory_order_relaxed)) continue;
                slot.size = chunk;
                std::memcpy(slot.text, data, chunk);
                slot.sequence.store(position + 1, std::memory_order_release);
            } else if (diff < 0) {
                g_dropped.fetch_add(chunk, std::memory_order_relaxed);  // every slot is full: the reader is a ring behind
            } else {
                continue;  // another producer took this position
            }
            break;
        }
        data += chunk;
        size -= chunk;
    }
}

void log_flush() {
    std::lock_guard lock(g_read);
    drain_locked();
    if (g_file) std::fflush(g_file);
}

std::vector<std::string> log_last_lines(size_t count) {
    log_flush();
    std::lock_guard lock(g_read);
    std::vector<std::string> out;
    const size_t n = std::min(count, g_lines.size());
    for (size_t i = g_lines.size() - n; i < g_lines.size(); ++i) out.push_back(g_lines[i]);
    if (!g_partial.empty()) out.push_back(g_truncated ? "[truncated] " + g_partial : g_partial);
    return out;
}

u64 log_bytes_written() { return g_written.load(); }
u64 log_bytes_dropped() { return g_dropped.load(); }

}  // namespace ttyd
