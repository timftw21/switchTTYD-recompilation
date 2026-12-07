#include "system/faster_loading.h"

#define ZSTD_STATIC_LINKING_ONLY
#include <zstd.h>
#include <common/xxhash.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <system_error>
#include <thread>

#include "common/json.h"
#include "cpu/dispatch_hook.h"
#include "cpu/patch_points.h"
#include "cpu/stop.h"
#include "system/native.h"

namespace ttyd {
namespace {

// One helper can checksum completed output while the loading thread unpacks the
// next block. Contending streams use zstd's synchronous checksum.
class ChecksumWorker {
public:
    static ChecksumWorker* attach(ZSTD_DCtx* decoder, size_t capacity) {
        if (capacity < 1024 * 1024) return nullptr;
        static ChecksumWorker worker;
        if (!worker.thread_.joinable() || worker.leased_.test_and_set()) return nullptr;
        ZSTD_DCtx_setBlockHash(decoder, submit, &worker);
        return &worker;
    }
    void release(ZSTD_DCtx* decoder) {
        drain();
        ZSTD_DCtx_setBlockHash(decoder, nullptr, nullptr);
        next_ = nullptr;
        leased_.clear();
    }
private:
    static void submit(void* opaque, void* state, const void* data, size_t size) {
        auto& worker = *static_cast<ChecksumWorker*>(opaque);
        if (!data) {
            worker.drain();
            worker.next_ = nullptr;
            return;
        }
        if (worker.next_ != data || worker.state_ != state) {
            worker.drain();
            worker.state_ = static_cast<XXH64_state_t*>(state);
            worker.base_ = static_cast<const u8*>(data);
            worker.start_ = worker.tail_;
        }
        worker.next_ = static_cast<const u8*>(data) + size;
        worker.tail_ += size;
        // Wake for two full zstd blocks at a time. The final digest flushes any tail.
        if (worker.tail_ - worker.published_.load(std::memory_order_relaxed) >= 256 * 1024)
            worker.publish();
    }
    ChecksumWorker() {
        try { thread_ = std::thread([this] { run(); }); }
        catch (const std::system_error&) {}  // thread creation is optional
    }
    ~ChecksumWorker() {
        if (!thread_.joinable()) return;
        drain();
        published_.store(UINT64_MAX);
        published_.notify_one();
        thread_.join();
    }
    void publish() {
        published_.store(tail_, std::memory_order_release);
        published_.notify_one();
    }
    void drain() {
        if (published_.load(std::memory_order_relaxed) != tail_) publish();
        for (u64 pos = completed_.load(std::memory_order_acquire); pos != tail_;
             pos = completed_.load(std::memory_order_acquire))
            completed_.wait(pos, std::memory_order_relaxed);
    }
    void run() {
        u64 pos = 0;
        for (;;) {
            const u64 end = published_.load(std::memory_order_acquire);
            if (end == UINT64_MAX) return;
            if (pos == end) {
                published_.wait(pos, std::memory_order_relaxed);
            } else {
                XXH64_update(state_, base_ + (pos - start_), static_cast<size_t>(end - pos));
                pos = end;
                completed_.store(pos, std::memory_order_release);
                completed_.notify_one();
            }
        }
    }
    std::atomic_flag leased_{};
    // Monotonic byte counts span leases. The producer drains before changing
    // the base pointer or hash state, or returning either allocation to the game.
    std::atomic<u64> published_{0}, completed_{0};
    u64 start_{}, tail_{};
    const u8* base_{};
    const u8* next_{};
    XXH64_state_t* state_{};
    std::thread thread_;
};

// The loader supplies ZSTD_customMem by address (three 64-bit words under AAPCS64).
// Its callbacks allocate/free the scratch space from the game's heap. They can run
// on a different thread from the one that created the stream.
struct Stream {
    u64 alloc, free, opaque;
    Context* caller;
    ZSTD_DStream* decoder;
    ChecksumWorker* checksum{};
};

void release_checksum(Stream& s) {
    if (!s.checksum) return;
    s.checksum->release(s.decoder);
    s.checksum = nullptr;
}

void* allocate_scratch(void* stream, size_t bytes) {
    auto& s = *static_cast<Stream*>(stream);
    Context callback = *s.caller;
    return guest_ptr<void>(guest_call(callback, s.alloc, {s.opaque, bytes}));
}

void free_scratch(void* stream, void* ptr) {
    auto& s = *static_cast<Stream*>(stream);
    Context callback = *s.caller;
    guest_call(callback, s.free, {s.opaque, reinterpret_cast<u64>(ptr)});
}

void create_stream(Context& c) {
    const auto* allocator = arg_ptr<const u64>(c, 0);
    std::unique_ptr<Stream> s(new (std::nothrow) Stream{allocator[0], allocator[1], allocator[2], &c, nullptr});
    if (s && bool(s->alloc) == bool(s->free)) {
        ZSTD_customMem mem = ZSTD_defaultCMem;
        if (s->alloc) mem = {allocate_scratch, free_scratch, s.get()};
        s->decoder = ZSTD_createDStream_advanced(mem);
        if (s->decoder) return set_result(c, reinterpret_cast<u64>(s.release()));
    }
    set_result(c, 0);
}

void decode_result(Context& c, size_t result) {
    // The loader advances by the buffer positions and does not inspect decoder errors.
    if (ZSTD_isError(result)) guest_stop(c, StopReason::Break, c.x[30] - 4, result, ZSTD_getErrorName(result));
    set_result(c, result);
}

void init_stream(Context& c) {
    auto* s = arg_ptr<Stream>(c, 0);
    if (!s) guest_stop(c, StopReason::Break, c.x[30] - 4, 0, "asset decompression: could not allocate the stream");
    s->caller = &c;
    release_checksum(*s);
    // The loading thread gives the worker one final allocation for the entire asset.
    // Use that allocation as the match history across chunks, without a second output buffer.
    decode_result(c, ZSTD_DCtx_setParameter(s->decoder, ZSTD_d_stableOutBuffer, 1));
    decode_result(c, ZSTD_initDStream(s->decoder));
}

void decode_chunk(Context& c) {
    auto* s = arg_ptr<Stream>(c, 0);
    s->caller = &c;
    // Both ABIs use {pointer, size, position}. Only the position is an output.
    static_assert(sizeof(ZSTD_outBuffer) == 24 && offsetof(ZSTD_outBuffer, pos) == 16);
    static_assert(sizeof(ZSTD_inBuffer) == 24 && offsetof(ZSTD_inBuffer, pos) == 16);
    auto* out = arg_ptr<u8>(c, 1);
    auto* in = arg_ptr<u8>(c, 2);
    ZSTD_outBuffer dst;
    ZSTD_inBuffer src;
    std::memcpy(&dst, out, sizeof dst);
    std::memcpy(&src, in, sizeof src);
    if (!s->checksum && dst.pos == 0) s->checksum = ChecksumWorker::attach(s->decoder, dst.size);
    const size_t result = ZSTD_decompressStream(s->decoder, &dst, &src);
    if (result == 0 || ZSTD_isError(result) || dst.pos == dst.size) release_checksum(*s);
    std::memcpy(out + offsetof(ZSTD_outBuffer, pos), &dst.pos, sizeof dst.pos);
    std::memcpy(in + offsetof(ZSTD_inBuffer, pos), &src.pos, sizeof src.pos);
    decode_result(c, result);
}

void free_stream(Context& c) {
    std::unique_ptr<Stream> s(arg_ptr<Stream>(c, 0));
    if (!s) return set_result(c, 0);
    s->caller = &c;
    release_checksum(*s);
    set_result(c, ZSTD_freeDStream(s->decoder));
}

void decode_frame(Context& c) {
    auto* decoder = ZSTD_createDCtx();
    if (!decoder) guest_stop(c, StopReason::Break, c.x[30] - 4, 0, "asset decompression: could not allocate the decoder");
    auto* checksum = ChecksumWorker::attach(decoder, arg(c, 1));
    const size_t result = ZSTD_decompressDCtx(decoder, arg_ptr<void>(c, 0), arg(c, 1), arg_ptr<const void>(c, 2), arg(c, 3));
    if (checksum) checksum->release(decoder);
    ZSTD_freeDCtx(decoder);
    decode_result(c, result);
}

// Room entry polls its UI models in order and stops at the first unfinished one.
// That poll also issues file requests, although their names come from the same
// resident model table the primary request just used. Issue them together.
struct ModelRequest {
    Context callback;
    u64 model;
};
thread_local const ModelRequest* active_request = nullptr;

bool discovering_dependencies(const Context& c) {
    return active_request && &active_request->callback == &c && active_request->model == c.x[19];
}

void queue_model_dependencies(Context& c) {
    ModelRequest request{c, c.x[19]};
    struct DiscoveryScope {
        const ModelRequest* previous;
        ~DiscoveryScope() { active_request = previous; }
    } scope{active_request};
    active_request = &request;
    guest_call(request.callback, guest_module_base("main") + 0x2e9c14, {request.model});
}

void discover_before_primary_completes(Context& c) {
    // This branch only enters dependency discovery. It never reads primary file data.
    if (discovering_dependencies(c)) c.x[8] |= 4;
}

void await_requested_models(Context& c) {
    if (!discovering_dependencies(c)) return;
    // Phase 1 checks *every* file's real completion flag, including the primary
    // when there were no dependencies. Only the normal poll may publish phase 2.
    c.x[8] = 1;
    set_result(c, 0);
}

// The exit state asks fades whether their animation has ended (virtual slot 3).
// Room entry instead tests their direction: an OUT object can remain installed
// at its final frame until the next IN. Let that case end the watchdog early.
void release_finished_fades(Context& c) {
    if (arg_f32(c, 0) <= 1.0f) return;
    const u64 slot = *guest_ptr<const u64>(guest_module_base("main") + 0xf0c130);
    const u64* fades = *guest_ptr<const u64* const>(slot);
    Context poll = c;
    for (const unsigned i : {0u, 1u, 3u, 4u, 5u}) {  // the slots tested by phase 14
        const u64 fade = fades[i];
        if (!fade) continue;
        const u32 direction = *guest_ptr<const u32>(fade + 0x5c);
        if (direction == 0) continue;  // IN
        if (direction != 1) return;    // looping or uninitialized
        const u64* methods = *guest_ptr<const u64* const>(fade);
        if (!(guest_call(poll, methods[3], {fade}) & 1)) return;
    }
    c.v[0] = {std::bit_cast<u32>(1.0f), 0};  // the game's decrement expires the watchdog
}

void release_prepared_field(Context& c) {
    c.x[8] = 0;  // the final phase still runs on the next update, after actor setup
}

using LoadClock = std::chrono::steady_clock;
struct FieldTimes {
    LoadClock::time_point start, model_poll, models_ready, ready;
};
thread_local FieldTimes current_field{};
std::mutex field_times_lock;
std::array<FieldTimes, 32> recent_fields{};
size_t field_count = 0;

void begin_field(Context&) { current_field = {LoadClock::now(), {}, {}, {}}; }
void poll_field_models(Context&) {
    if (current_field.model_poll == LoadClock::time_point{}) current_field.model_poll = LoadClock::now();
}
void field_models_ready(Context&) { current_field.models_ready = LoadClock::now(); }
void finish_field(Context&) {
    current_field.ready = LoadClock::now();
    if (current_field.start != LoadClock::time_point{}) {
        std::lock_guard lock(field_times_lock);
        recent_fields[field_count++ % recent_fields.size()] = current_field;
    }
    current_field = {};
}

}  // namespace

void faster_loading_install(bool enabled) {
    patch_point_set(patch_point_index("load_zstd_frame"), enabled ? decode_frame : nullptr);
    patch_point_set(patch_point_index("load_zstd_create"), enabled ? create_stream : nullptr);
    patch_point_set(patch_point_index("load_zstd_init"), enabled ? init_stream : nullptr);
    patch_point_set(patch_point_index("load_zstd_chunk"), enabled ? decode_chunk : nullptr);
    patch_point_set(patch_point_index("load_zstd_free"), enabled ? free_stream : nullptr);
    patch_point_set(patch_point_index("load_ui_model_requested"), enabled ? queue_model_dependencies : nullptr);
    patch_point_set(patch_point_index("load_ui_discover_dependencies"), enabled ? discover_before_primary_completes : nullptr);
    patch_point_set(patch_point_index("load_ui_commit_phase"), enabled ? await_requested_models : nullptr);
    patch_point_set(patch_point_index("load_field_begin"), enabled ? begin_field : nullptr);
    patch_point_set(patch_point_index("load_field_poll_models"), enabled ? poll_field_models : nullptr);
    patch_point_set(patch_point_index("load_field_models_ready"), enabled ? field_models_ready : nullptr);
    patch_point_set(patch_point_index("load_field_fade_wait"), enabled ? release_finished_fades : nullptr);
    patch_point_set(patch_point_index("load_field_hold"), enabled ? release_prepared_field : nullptr);
    patch_point_set(patch_point_index("load_field_ready"), enabled ? finish_field : nullptr);
}

void field_loading_report(JsonWriter& json) {
    const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    // A crash report may run on the thread that was publishing a sample.
    std::unique_lock lock(field_times_lock, std::try_to_lock);
    if (!lock) return;
    json.key("field_loading").begin_object().field("completed", field_count).key("recent").begin_array();
    for (size_t i = field_count - std::min(field_count, recent_fields.size()); i < field_count; ++i) {
        const auto& t = recent_fields[i % recent_fields.size()];
        json.begin_object().field("entry_ms", ms(t.start, t.ready));
        if (t.model_poll >= t.start && t.models_ready >= t.model_poll) {
            json.field("before_model_poll_ms", ms(t.start, t.model_poll)).field("model_wait_ms", ms(t.model_poll, t.models_ready))
                .field("after_models_ready_ms", ms(t.models_ready, t.ready));
        }
        json.end_object();
    }
    json.end_array().end_object();
}

}  // namespace ttyd
