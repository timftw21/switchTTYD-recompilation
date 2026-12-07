#include "system/faster_loading.h"

#define ZSTD_STATIC_LINKING_ONLY
#include <zstd.h>
#include <common/xxhash.h>

#include <atomic>
#include <cstddef>
#include <cstring>
#include <memory>
#include <new>
#include <system_error>
#include <thread>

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

}  // namespace

void faster_loading_install(bool enabled) {
    patch_point_set(patch_point_index("load_zstd_frame"), enabled ? decode_frame : nullptr);
    patch_point_set(patch_point_index("load_zstd_create"), enabled ? create_stream : nullptr);
    patch_point_set(patch_point_index("load_zstd_init"), enabled ? init_stream : nullptr);
    patch_point_set(patch_point_index("load_zstd_chunk"), enabled ? decode_chunk : nullptr);
    patch_point_set(patch_point_index("load_zstd_free"), enabled ? free_stream : nullptr);
}

}  // namespace ttyd
