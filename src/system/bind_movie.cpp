// movie::, NintendoSDK's movie library (WebM extractor and decoder) as the game sees it. main imports 26 functions of it from subsdk0
// (knowledge/symbols.tsv); subsdk0 is NVIDIA's multimedia stack and drives the video-decode hardware, so it is never translated
// (DESIGN.txt sections 2 and 3). The player is native: movie::Extractor demuxes the WebM file the game loaded into memory and movie::Decoder decodes
// VP9 and Vorbis with the FFmpeg build of third_party/ffmpeg (src/system/movie.cpp has the FFmpeg side; this file is the library's guest-visible API).
//
// What the game sees of the library (found in main's player code and in subsdk0's own implementation; the survey is in the M5b report):
//   * Buffer (64 bytes), MediaData (one pointer to the library's table of keys and values), Extractor and Decoder (a vtable pointer and one pointer to the library's
//     own state, 16 bytes each, allocated by the game and constructed by the library) are objects in guest memory. Their constructors and the Buffer and MediaData
//     members are the imports bound below. Everything else the game calls on an Extractor or a Decoder it calls through the vtable the constructor stores, so the
//     vtables are ours too: static tables whose slots are runtime entries (cpu/dispatch.h) that run the functions below. The slot order is subsdk0's own
//     (_ZTVN5movie9ExtractorE and _ZTVN5movie7DecoderE, read with `inspect subsdk0`); a slot the game has not been seen to call stops the run naming the method.
//   * The decoder is the MediaCodec model: the game asks for an input buffer by index, fills it through a movie::Buffer, sends it for decode, asks for an output buffer
//     by index, copies the frame out through another movie::Buffer and releases the index. The library tells the game what is ready by signalling four nn::os events the
//     game registered (RegisterClientEvents); signals are made with the SDK's own nn::os::SignalEvent from the guest thread that made the call.
//   * Decoding happens on the calling guest thread (the game's own extractor thread for the input it sends, never a render or audio thread), with FFmpeg's decoder threads
//     (at most three). Input buffers are given out again only while fewer than a bounded number of decoded buffers wait for the game, so a file is never decoded ahead of
//     the picture and sound by more than that.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <vector>

#include "cpu/dispatch.h"
#include "cpu/guest.h"
#include "cpu/stop.h"
#include "system/bindings.h"
#include "system/host.h"
#include "system/movie.h"
#include "system/native.h"
#include "system/platform_state.h"

namespace ttyd {

namespace {

// ---- what SetAllocator and SetCoreMask were given ------------------------------------------------------------------------------------------------------

struct MovieSetup {
    bool allocator_set = false, core_mask_set = false;
    u64 allocate = 0, release = 0, reallocate = 0, user_data = 0;
    u64 core_mask = 0;
};
MovieSetup g_movie;

// ---- statistics for the report -------------------------------------------------------------------------------------------------------------------------

struct DecoderRecord {
    int type = 0;
    bool video = false;
    u64 packets = 0, end_inputs = 0, frames = 0, frames_taken = 0, bytes_taken = 0;  // end_inputs: the inputs sent with the end-of-stream flag
    double decode_seconds = 0;
    u32 max_backlog = 0;
    bool configured = false, ended = false;
    std::string error;
};

struct MovieStats {
    std::mutex lock;
    u64 extractors = 0, extractors_destroyed = 0, extractor_packets = 0, decoders = 0;
    std::vector<DecoderRecord> finished;
    std::vector<struct DecoderState*> live;  // decoders that exist now (their records are read for the report)
    // Audio and video, as the game consumed them: when a video frame is taken, how much audio the game has already taken (in seconds of sound) against the frame's time.
    u64 audio_samples_taken = 0;
    u64 sync_samples = 0;  // of them, those of the movie that plays now; sync_rate is 0 until it has given sound (most movies have none here)
    s32 sync_rate = 0;
    std::vector<float> sync_ms;  // (frame time - audio taken) in milliseconds, one per video frame taken
    double first_cpu = -1, last_cpu = 0;
    double first_wall = -1, last_wall = 0;
};
MovieStats g_stats;

double wall_seconds() {
    static const auto start = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

void note_activity() {
    const double cpu = host_process_cpu_seconds(), wall = wall_seconds();
    if (g_stats.first_cpu < 0) {
        g_stats.first_cpu = cpu;
        g_stats.first_wall = wall;
    }
    g_stats.last_cpu = cpu;
    g_stats.last_wall = wall;
}

// ---- status codes (the library's own numbers where subsdk0 shows them) --------------------------------------------------------------------------------

constexpr s32 kOk = 0;
constexpr s32 kBadState = 0x1006;
constexpr s32 kInvalidArgument = 0x100b;
constexpr s32 kNoBuffer = 0x1011;  // nothing to give out (subsdk0: AcquireInputBufferIndex with an empty list)
constexpr s32 kFailed = 0x1000;

constexpr u32 kEntryBase = 20;  // runtime entries 20 to 54 (0 to 4 boot, 5 to 14 the self-tests, 16 the audio renderer)

u64 symbol_address(const char* name) {
    const GuestTables* tables = tables_installed();
    for (size_t i = 0; tables && i < tables->symbol_count; ++i)
        if (std::strcmp(tables->symbols[i].name, name) == 0) return tables->symbols[i].address;
    return 0;
}

[[noreturn]] void stop_with(Context& c, u32 entry, const std::string& text) {
    static thread_local char message[512];
    std::snprintf(message, sizeof message, "%s", text.c_str());
    guest_stop(c, StopReason::UnimplementedBinding, entry ? runtime_entry_address(entry) : c.x[30], 0, message);
}

void set_status(Context& c, s32 status) { c.x[0] = static_cast<u32>(status); }

// ---- movie::Buffer (64 bytes: the layout subsdk0's own members use) ------------------------------------------------------------------------------------

struct GuestBuffer {
    s32 offset;        // 0x00
    s32 size;          // 0x04
    s32 int32_data;    // 0x08
    u32 uint32_data;   // 0x0c
    u8 owns;           // 0x10  the buffer frees `base` itself
    u8 pad[7];
    u64 capacity;      // 0x18
    s64 int64_data;    // 0x20
    u8* base;          // 0x28
    u64 nvn_device;    // 0x30
    u64 nvn_sync;      // 0x38
};
static_assert(sizeof(GuestBuffer) == 64 && offsetof(GuestBuffer, capacity) == 0x18 && offsetof(GuestBuffer, base) == 0x28 && offsetof(GuestBuffer, nvn_sync) == 0x38);

u8* buffer_new(Context& c, u64 bytes) {
    try {
        return static_cast<u8*>(::operator new(static_cast<size_t>(bytes ? bytes : 1), std::align_val_t(16)));
    } catch (const std::bad_alloc&) {
        stop_with(c, 0, std::format("movie::Buffer: {} bytes of memory could not be allocated", bytes));
    }
}
void buffer_free(u8* p) { ::operator delete(p, std::align_val_t(16)); }

// Subsdk0's copy rule (0x127d00): an owning buffer is copied deeply (into the destination's own storage when that is already owned and large enough), a non-owning one shares
// the data; the three data words and the two NVN words are copied either way.
void buffer_assign(Context& c, GuestBuffer& dst, const GuestBuffer& src, bool dst_owned, bool src_owned) {
    if (src_owned && dst_owned && dst.capacity >= static_cast<u64>(src.size)) {
        dst.offset = 0;
        dst.size = src.size;
        std::memcpy(dst.base, src.base + src.offset, static_cast<size_t>(src.size));
    } else if (src_owned) {
        const u64 n = static_cast<u64>(src.size);
        u8* p = buffer_new(c, n);
        const bool old_owned = dst.owns;
        u8* old = dst.base;
        dst.offset = 0;
        dst.size = static_cast<s32>(n);
        dst.owns = 1;
        dst.capacity = n;
        dst.base = p;
        dst.nvn_device = 0;
        dst.nvn_sync = 0;
        std::memcpy(p, src.base + src.offset, static_cast<size_t>(n));
        if (old_owned && old) buffer_free(old);
    } else {
        const bool old_owned = dst.owns;
        u8* old = dst.base;
        dst.owns = 0;
        dst.nvn_sync = 0;
        dst.size = src.size;
        dst.int32_data = 0;
        dst.offset = src.offset;
        dst.capacity = src.capacity;
        dst.base = src.base;
        dst.nvn_device = 0;
        if (old_owned && old) buffer_free(old);
    }
    dst.int32_data = src.int32_data;
    dst.int64_data = src.int64_data;
    dst.uint32_data = src.uint32_data;
    dst.nvn_device = src.nvn_device;
    dst.nvn_sync = src.nvn_sync;
    dst.owns = src.owns;
}

// ---- movie::MediaData (an 8-byte object: one pointer to the table) -------------------------------------------------------------------------------------

struct MediaValue {
    enum class Kind { Int32, String, Bytes } kind = Kind::Int32;
    s32 number = 0;
    std::string text;
    std::vector<u8> bytes;
};
struct MediaTable {
    std::map<std::string, MediaValue> values;
};
struct GuestMediaData {
    MediaTable* table;
};

// The keys the game has been seen to ask for (main's player code: the track configuration, the decoder's output format). Any other key stops the run naming it.
bool known_key(const std::string& key) {
    static const char* const keys[] = {"mime", "bit-rate", "frame-rate", "channel-count", "sample-rate", "width", "height"};
    for (const char* k : keys)
        if (key == k) return true;
    return false;
}

MediaTable& table_of(Context& c, GuestMediaData* md) {
    if (!md || !md->table) stop_with(c, 0, "movie::MediaData used before its constructor ran");
    return *md->table;
}

void media_set(MediaTable& t, const char* key, s32 value) {
    MediaValue v;
    v.kind = MediaValue::Kind::Int32;
    v.number = value;
    t.values[key] = std::move(v);
}
void media_set(MediaTable& t, const char* key, const std::string& text) {
    MediaValue v;
    v.kind = MediaValue::Kind::String;
    v.text = text;
    t.values[key] = std::move(v);
}
void media_set(MediaTable& t, const char* key, const std::vector<u8>& bytes) {
    MediaValue v;
    v.kind = MediaValue::Kind::Bytes;
    v.bytes = bytes;
    t.values[key] = std::move(v);
}

// ---- the Extractor --------------------------------------------------------------------------------------------------------------------------------------

struct GuestObject {  // a movie::Extractor or movie::Decoder as the game allocated it: 16 bytes
    u64 vptr;
    u64 impl;
};

struct ExtractorState {
    std::mutex lock;
    MovieExtractor core;
    bool opened = false;
    u64 data = 0, size = 0;
};

ExtractorState& extractor_of(Context& c, GuestObject* o) {
    if (!o || !o->impl) stop_with(c, 0, "movie::Extractor used after its destructor or before its constructor");
    return *reinterpret_cast<ExtractorState*>(o->impl);
}

// ---- the Decoder ----------------------------------------------------------------------------------------------------------------------------------------

constexpr s32 kTypeVp9 = 3, kTypeVorbis = 5, kFormatNv12 = 4, kFormatPcm16 = 1, kModeBuffers = 1;
constexpr u32 kVideoInputs = 4, kAudioInputs = 8;
constexpr u32 kVideoInputBytes = 2u << 20, kAudioInputBytes = 64u << 10;
constexpr u32 kVideoOutputs = 24, kVideoBacklog = 16, kAudioOutputs = 160, kAudioBacklog = 128;  // output buffers: slots, and the backlog below which inputs are given out
constexpr u32 kAudioChunkBytes = 0x8000;  // the game's PCM buffers are 32 KiB (main 0x84756c: 0x8000)
constexpr u32 kDecoderThreads = 3;

enum DecoderEvent : u32 { kInputAvailable = 0, kOutputAvailable = 1, kFormatChanged = 2, kErrorEvent = 3 };

struct InputSlot {
    std::vector<u8> memory;
    bool acquired = false;
};
struct OutputSlot {
    MovieFrame frame;
    enum class State : u8 { Free, Ready, Acquired } state = State::Free;
};

// A presentation origin for an unpaced run. It belongs to the decoder so a
// pause, flush, restart or a different movie starts a new timeline.
struct MoviePlaybackClock {
    s64 pts = 0, last_pts = 0;
    u64 tick = 0, audio_id = 0, audio_start = 0, audio_last = 0;
    bool started = false;
};

struct DecoderState {
    std::mutex state_lock;
    s32 type = 0, format = 0, mode = 0;
    bool video = false;
    std::unique_ptr<MovieDecoder> codec;
    MovieTrack track;
    std::atomic<u64> events{0};  // movie::DecoderEvents*: four nn::os::EventType pointers
    bool configured = false, running = false, eos_emitted = false, format_signalled = false;
    std::vector<InputSlot> inputs;
    std::deque<s32> free_inputs, pending_free;
    std::vector<OutputSlot> outputs;
    std::deque<s32> ready;
    u32 acquired = 0;
    u32 backlog_limit = 0;
    s32 last_error = 0;
    DecoderRecord record, published;  // published is read and written under g_stats.lock
    MoviePlaybackClock playback;

    u32 backlog() const { return static_cast<u32>(ready.size()) + acquired; }
};

DecoderState& decoder_of(Context& c, GuestObject* o) {
    if (!o || !o->impl) stop_with(c, 0, "movie::Decoder used after its destructor or before its constructor");
    return *reinterpret_cast<DecoderState*>(o->impl);
}

// Signals one of the game's four decoder events from the calling guest thread (the SDK's own nn::os::SignalEvent). Never called with a lock held.
void signal(Context& c, const DecoderState& d, DecoderEvent which) {
    const u64 events = d.events.load();
    if (!events) return;
    const u64 event = *reinterpret_cast<const u64*>(events + 8ull * which);
    if (!event) return;
    static const u64 signal_event = symbol_address("_ZN2nn2os11SignalEventEPNS0_9EventTypeE");
    if (!signal_event) stop_with(c, 0, "movie::Decoder: the SDK has no nn::os::SignalEvent to signal the game's decoder events with");
    guest_call(c, signal_event, {event});
}

void finish_record(DecoderState& d) {
    std::lock_guard state(d.state_lock);
    if (d.codec) {
        d.record.decode_seconds = d.codec->decode_seconds();
        d.record.packets = d.codec->packets();
        d.record.frames = d.codec->frames();
    }
    std::lock_guard lock(g_stats.lock);
    std::erase(g_stats.live, &d);
    g_stats.finished.push_back(d.record);
}

// ---- the vtables ----------------------------------------------------------------------------------------------------------------------------------------

using Fn = void (*)(Context&);

#define MOVIE_STUB(fn, index, text) \
    void fn(Context& c) { stop_with(c, index, text); }

// Extractor slots (subsdk0 _ZTVN5movie9ExtractorE, from the vptr: +0x00 .. +0x78).
constexpr u32 kExtractorSlots = 16, kDecoderSlots = 19;
constexpr u32 kExtractorEntry = kEntryBase, kDecoderEntry = kEntryBase + kExtractorSlots;

void free_guest_object(Context& c, GuestObject* object, u32 entry) {
    MovieSetup setup;
    {
        std::lock_guard lock(g_stats.lock);
        setup = g_movie;
    }
    if (!setup.allocator_set) stop_with(c, entry, "movie object deleted before SetAllocator");
    guest_call(c, setup.release, {reinterpret_cast<u64>(object), setup.user_data});
}

void extractor_destroy(Context& c, GuestObject* o) {
    if (o->impl) {
        delete reinterpret_cast<ExtractorState*>(o->impl);
        std::lock_guard lock(g_stats.lock);
        ++g_stats.extractors_destroyed;
    }
    o->impl = 0;
    (void)c;
}
void ext_d1(Context& c) { extractor_destroy(c, arg_ptr<GuestObject>(c, 0)); }
void ext_d0(Context& c) {  // the deleting destructor: the library frees the object with the allocator it was given (SetAllocator)
    GuestObject* o = arg_ptr<GuestObject>(c, 0);
    extractor_destroy(c, o);
    free_guest_object(c, o, kExtractorEntry + 1);
}
MOVIE_STUB(ext_set_data_source_path, kExtractorEntry + 2, "movie::Extractor::SetDataSource(const char*): the game has not been seen to open a movie by name (it hands the file's bytes over)")
void ext_set_data_source_memory(Context& c) {  // (const void* data, int size)
    ExtractorState& e = extractor_of(c, arg_ptr<GuestObject>(c, 0));
    const u64 data = arg(c, 1);
    const s32 size = static_cast<s32>(arg32(c, 2));
    if (!data || size <= 0) {
        set_status(c, kInvalidArgument);
        return;
    }
    std::string error;
    std::lock_guard lock(e.lock);
    if (!e.core.open(reinterpret_cast<const u8*>(data), static_cast<u64>(size), error)) stop_with(c, kExtractorEntry + 3, "movie::Extractor::SetDataSource: " + error);
    e.opened = true;
    e.data = data;
    e.size = static_cast<u64>(size);
    set_status(c, kOk);
}
void ext_track_count(Context& c) {  // (int* count)
    ExtractorState& e = extractor_of(c, arg_ptr<GuestObject>(c, 0));
    s32* out = arg_ptr<s32>(c, 1);
    if (!out) return set_status(c, kInvalidArgument);
    std::lock_guard lock(e.lock);
    *out = e.opened ? e.core.track_count() : 0;
    set_status(c, e.opened ? kOk : kBadState);
}
void ext_track_configuration(Context& c) {  // (int index, MediaData*)
    ExtractorState& e = extractor_of(c, arg_ptr<GuestObject>(c, 0));
    const s32 index = static_cast<s32>(arg32(c, 1));
    MediaTable& table = table_of(c, arg_ptr<GuestMediaData>(c, 2));
    std::lock_guard lock(e.lock);
    if (!e.opened || index < 0 || index >= e.core.track_count()) return set_status(c, kInvalidArgument);
    const MovieTrack& t = e.core.track(index);
    table.values.clear();
    media_set(table, "mime", t.mime.empty() ? std::string("application/x-unknown") : t.mime);
    if (t.video) {
        media_set(table, "width", t.width);
        media_set(table, "height", t.height);
        if (t.frame_rate > 0) media_set(table, "frame-rate", t.frame_rate);
    } else {
        media_set(table, "sample-rate", t.sample_rate);
        media_set(table, "channel-count", t.channels);
    }
    if (t.bit_rate > 0) media_set(table, "bit-rate", t.bit_rate);
    // what the decoder needs from the same MediaData when the game configures it (the game never asks for these: they are not in known_key)
    media_set(table, "codec-id", t.codec_id);
    media_set(table, "is-video", t.video ? 1 : 0);
    if (!t.extradata.empty()) media_set(table, "extradata", t.extradata);
    set_status(c, kOk);
}
void ext_select_track(Context& c) {
    ExtractorState& e = extractor_of(c, arg_ptr<GuestObject>(c, 0));
    std::lock_guard lock(e.lock);
    set_status(c, e.core.select_track(static_cast<s32>(arg32(c, 1)), true) ? kOk : kInvalidArgument);
}
void ext_unselect_track(Context& c) {
    ExtractorState& e = extractor_of(c, arg_ptr<GuestObject>(c, 0));
    std::lock_guard lock(e.lock);
    set_status(c, e.core.select_track(static_cast<s32>(arg32(c, 1)), false) ? kOk : kInvalidArgument);
}
void ext_seek_to(Context& c) {  // (long microseconds)
    ExtractorState& e = extractor_of(c, arg_ptr<GuestObject>(c, 0));
    std::lock_guard lock(e.lock);
    set_status(c, e.core.seek_us(static_cast<s64>(arg(c, 1))) ? kOk : kFailed);
}
void ext_track_index(Context& c) {  // (unsigned long* track): the track of the next sample, or "no more data"
    ExtractorState& e = extractor_of(c, arg_ptr<GuestObject>(c, 0));
    u64* out = arg_ptr<u64>(c, 1);
    if (!out) return set_status(c, kInvalidArgument);
    std::lock_guard lock(e.lock);
    u64 track = 0;
    if (!e.core.sample_track(track)) return set_status(c, e.core.read_error() ? kFailed : kNoBuffer);
    *out = track;
    set_status(c, kOk);
}
void ext_read(Context& c) {  // (Buffer*): the next sample's bytes at the buffer's base plus its offset; the size is set
    ExtractorState& e = extractor_of(c, arg_ptr<GuestObject>(c, 0));
    GuestBuffer* b = arg_ptr<GuestBuffer>(c, 1);
    if (!b || !b->base) return set_status(c, kInvalidArgument);
    std::lock_guard lock(e.lock);
    u64 size = 0;
    s64 unused = 0;
    if (!e.core.sample_time_us(unused)) return set_status(c, e.core.read_error() ? kFailed : kNoBuffer);
    const u64 room = b->capacity > static_cast<u64>(b->offset) ? b->capacity - static_cast<u64>(b->offset) : 0;
    if (!e.core.read_sample(b->base + b->offset, room, size))
        stop_with(c, kExtractorEntry + 10, std::format("movie::Extractor::Read: a sample of {} bytes does not fit the buffer ({} bytes of room)", size, room));
    b->size = static_cast<s32>(size);
    set_status(c, kOk);
}
void ext_advance(Context& c) {
    ExtractorState& e = extractor_of(c, arg_ptr<GuestObject>(c, 0));
    std::lock_guard lock(e.lock);
    e.core.advance();
    set_status(c, kOk);
}
void ext_sample_time(Context& c) {  // (long* microseconds)
    ExtractorState& e = extractor_of(c, arg_ptr<GuestObject>(c, 0));
    s64* out = arg_ptr<s64>(c, 1);
    if (!out) return set_status(c, kInvalidArgument);
    std::lock_guard lock(e.lock);
    s64 us = 0;
    if (!e.core.sample_time_us(us)) return set_status(c, e.core.read_error() ? kFailed : kNoBuffer);
    *out = us;
    set_status(c, kOk);
}
MOVIE_STUB(ext_sample_meta, kExtractorEntry + 13, "movie::Extractor::GetSampleMetaData: the game has not been seen to ask for a sample's metadata")
MOVIE_STUB(ext_buffered_range, kExtractorEntry + 14, "movie::Extractor::GetBufferedRange: the game has not been seen to ask for the buffered range of a movie")
MOVIE_STUB(ext_set_data_source_reader, kExtractorEntry + 15, "movie::Extractor::SetDataSource(ClientStreamReader*, const char*): the game has not been seen to stream a movie through a reader")

// Decoder slots (_ZTVN5movie7DecoderE).
void dec_d1(Context& c) {
    GuestObject* o = arg_ptr<GuestObject>(c, 0);
    if (o->impl) {
        DecoderState* d = reinterpret_cast<DecoderState*>(o->impl);
        finish_record(*d);
        delete d;
    }
    o->impl = 0;
}
void dec_d0(Context& c) {
    GuestObject* o = arg_ptr<GuestObject>(c, 0);
    dec_d1(c);
    free_guest_object(c, o, kDecoderEntry + 1);
}

// Reads what Configure needs out of the track's MediaData (the one Extractor::GetTrackConfiguration filled, which the game hands over unchanged).
bool track_of(const MediaTable& t, MovieTrack& out) {
    auto number = [&](const char* key, s32& v) {
        const auto it = t.values.find(key);
        if (it != t.values.end() && it->second.kind == MediaValue::Kind::Int32) v = it->second.number;
    };
    const auto mime = t.values.find("mime");
    if (mime == t.values.end()) return false;
    out = {};
    out.mime = mime->second.text;
    s32 video = 0, codec = 0;
    number("is-video", video);
    number("codec-id", codec);
    out.video = video != 0;
    out.codec_id = codec;
    number("width", out.width);
    number("height", out.height);
    number("frame-rate", out.frame_rate);
    number("bit-rate", out.bit_rate);
    number("sample-rate", out.sample_rate);
    number("channel-count", out.channels);
    if (const auto bytes = t.values.find("extradata"); bytes != t.values.end()) out.extradata = bytes->second.bytes;
    return true;
}

void dec_configure(Context& c) {  // (MediaData*)
    DecoderState& d = decoder_of(c, arg_ptr<GuestObject>(c, 0));
    const MediaTable& table = table_of(c, arg_ptr<GuestMediaData>(c, 1));
    MovieTrack track;
    if (!track_of(table, track)) return set_status(c, kInvalidArgument);
    const char* expected = d.type == kTypeVp9 ? "video/x-vnd.on2.vp9" : "audio/vorbis";
    if (track.mime != expected) stop_with(c, kDecoderEntry + 2, std::format("movie::Decoder::Configure: type {} was given a track of mime '{}'", d.type, track.mime));
    std::string error;
    auto codec = std::make_unique<MovieDecoder>(d.video);
    if (!codec->open(track, kDecoderThreads, kAudioChunkBytes, error)) stop_with(c, kDecoderEntry + 2, "movie::Decoder::Configure: " + error);
    std::lock_guard lock(d.state_lock);
    d.codec = std::move(codec);
    d.track = track;
    const u32 inputs = d.video ? kVideoInputs : kAudioInputs, input_bytes = d.video ? kVideoInputBytes : kAudioInputBytes;
    d.inputs.assign(inputs, {});
    for (InputSlot& s : d.inputs) s.memory.assign(input_bytes, 0);
    d.outputs.assign(d.video ? kVideoOutputs : kAudioOutputs, {});
    d.backlog_limit = d.video ? kVideoBacklog : kAudioBacklog;
    d.running = false;
    d.ready.clear();
    d.acquired = 0;
    d.eos_emitted = false;
    d.format_signalled = false;
    d.playback = {};
    d.configured = true;
    d.record.configured = true;
    { std::lock_guard stats(g_stats.lock); d.published = d.record; }
    set_status(c, kOk);
}
void dec_register_events(Context& c) {  // (DecoderEvents*)
    DecoderState& d = decoder_of(c, arg_ptr<GuestObject>(c, 0));
    std::lock_guard lock(d.state_lock);
    d.events = arg(c, 1);
    set_status(c, kOk);
}
void dec_output_format(Context& c) {  // (MediaData*): what a decoded buffer is
    DecoderState& d = decoder_of(c, arg_ptr<GuestObject>(c, 0));
    MediaTable& table = table_of(c, arg_ptr<GuestMediaData>(c, 1));
    std::lock_guard lock(d.state_lock);
    if (!d.configured) return set_status(c, kBadState);
    table.values.clear();
    if (d.video) {
        media_set(table, "mime", std::string("video/raw"));
        media_set(table, "width", d.track.width);
        media_set(table, "height", d.track.height);
        if (d.track.frame_rate > 0) media_set(table, "frame-rate", d.track.frame_rate);
    } else {
        media_set(table, "mime", std::string("audio/raw"));
        media_set(table, "sample-rate", d.track.sample_rate);
        media_set(table, "channel-count", d.track.channels);
    }
    set_status(c, kOk);
}
void dec_start(Context& c) {
    DecoderState& d = decoder_of(c, arg_ptr<GuestObject>(c, 0));
    {
        std::lock_guard lock(d.state_lock);
        if (!d.configured) return set_status(c, kBadState);
        d.running = true;
        d.playback = {};
        d.free_inputs.clear();
        d.pending_free.clear();
        for (u32 i = 0; i < d.inputs.size(); ++i) {
            d.inputs[i].acquired = false;
            d.free_inputs.push_back(static_cast<s32>(i));
        }
    }
    {
        std::lock_guard lock(g_stats.lock);
        note_activity();
        if (d.video) g_stats.sync_samples = 0, g_stats.sync_rate = 0;  // a movie starts, or starts again: its times count from 0 (the game starts the picture before the sound, main 0x95432c)
    }
    signal(c, d, kInputAvailable);
    set_status(c, kOk);
}
void dec_stop(Context& c) {
    DecoderState& d = decoder_of(c, arg_ptr<GuestObject>(c, 0));
    std::lock_guard lock(d.state_lock);
    d.running = false;
    d.playback = {};
    set_status(c, kOk);
}
// Drops everything in flight: the codec's frames, the decoded buffers, the inputs the game still held.
void dec_reset_all(DecoderState& d, bool stop) {
    std::lock_guard lock(d.state_lock);
    if (stop) d.running = false;
    if (d.codec) d.codec->flush();
    for (OutputSlot& o : d.outputs) {
        o.state = OutputSlot::State::Free;
        o.frame = {};
    }
    d.ready.clear();
    d.acquired = 0;
    d.pending_free.clear();
    d.free_inputs.clear();
    for (u32 i = 0; i < d.inputs.size(); ++i) {
        d.inputs[i].acquired = false;
        d.free_inputs.push_back(static_cast<s32>(i));
    }
    d.eos_emitted = false;
    d.format_signalled = false;
    d.playback = {};
}
void dec_reset(Context& c) {
    DecoderState& d = decoder_of(c, arg_ptr<GuestObject>(c, 0));
    dec_reset_all(d, true);
    set_status(c, kOk);
}
void dec_flush(Context& c) {
    DecoderState& d = decoder_of(c, arg_ptr<GuestObject>(c, 0));
    dec_reset_all(d, false);
    signal(c, d, kInputAvailable);
    set_status(c, kOk);
}
void dec_acquire_input(Context& c) {  // (int* index, int* remaining)
    DecoderState& d = decoder_of(c, arg_ptr<GuestObject>(c, 0));
    s32* index = arg_ptr<s32>(c, 1);
    s32* remaining = arg_ptr<s32>(c, 2);
    if (!index || !remaining) return set_status(c, kInvalidArgument);
    std::lock_guard lock(d.state_lock);
    *index = -1;
    *remaining = 0;
    if (d.free_inputs.empty()) return set_status(c, kNoBuffer);
    const s32 i = d.free_inputs.front();
    d.free_inputs.pop_front();
    d.inputs[static_cast<size_t>(i)].acquired = true;
    *index = i;
    *remaining = static_cast<s32>(d.free_inputs.size());
    set_status(c, kOk);
}
void dec_get_input_buffer(Context& c) {  // (int index, Buffer*): the slot's memory, as a buffer of its capacity with an empty range
    DecoderState& d = decoder_of(c, arg_ptr<GuestObject>(c, 0));
    const s32 index = static_cast<s32>(arg32(c, 1));
    GuestBuffer* b = arg_ptr<GuestBuffer>(c, 2);
    if (!b) return set_status(c, kInvalidArgument);
    std::lock_guard lock(d.state_lock);
    if (index < 0 || static_cast<size_t>(index) >= d.inputs.size() || !d.inputs[static_cast<size_t>(index)].acquired) return set_status(c, kInvalidArgument);
    InputSlot& s = d.inputs[static_cast<size_t>(index)];
    if (b->owns && b->base) buffer_free(b->base);
    b->owns = 0;
    b->base = s.memory.data();
    b->capacity = s.memory.size();
    b->offset = 0;
    b->size = 0;
    set_status(c, kOk);
}

// Puts what the decoder made into free output slots. A slot that is not free when a frame arrives is a game that does not take what it is given: the run stops.
void queue_frames(Context& c, DecoderState& d, std::vector<MovieFrame>& frames) {
    for (MovieFrame& f : frames) {
        size_t slot = d.outputs.size();
        for (size_t i = 0; i < d.outputs.size(); ++i)
            if (d.outputs[i].state == OutputSlot::State::Free) {
                slot = i;
                break;
            }
        if (slot == d.outputs.size()) stop_with(c, kDecoderEntry + 11, std::format("movie::Decoder: all {} output buffers are full: the game is not taking or releasing what it is given", d.outputs.size()));
        d.outputs[slot].frame = std::move(f);
        d.outputs[slot].state = OutputSlot::State::Ready;
        d.ready.push_back(static_cast<s32>(slot));
    }
    d.record.max_backlog = std::max(d.record.max_backlog, d.backlog());
}

void dec_send_input(Context& c) {  // (int index, int offset, int size, long pts_us, unsigned flags)
    DecoderState& d = decoder_of(c, arg_ptr<GuestObject>(c, 0));
    const s32 index = static_cast<s32>(arg32(c, 1)), offset = static_cast<s32>(arg32(c, 2)), size = static_cast<s32>(arg32(c, 3));
    const s64 pts = static_cast<s64>(arg(c, 4));
    const u32 flags = arg32(c, 5);
    bool output = false, input = false, format = false;
    {
        std::lock_guard lock(d.state_lock);
        if (!d.running || index < 0 || static_cast<size_t>(index) >= d.inputs.size() || !d.inputs[static_cast<size_t>(index)].acquired) return set_status(c, kInvalidArgument);
        InputSlot& s = d.inputs[static_cast<size_t>(index)];
        if (offset < 0 || size < 0 || static_cast<u64>(offset) + static_cast<u64>(size) > s.memory.size())
            stop_with(c, kDecoderEntry + 11, std::format("movie::Decoder::SendInputBufferForDecode: range {} + {} is outside the input buffer of {} bytes", offset, size, s.memory.size()));
        const u8* data = s.memory.data() + offset;
        if (flags & ~4u) stop_with(c, kDecoderEntry + 11, std::format("movie::Decoder: unsupported input flags {:#x}", flags));
        const bool eos = (flags & 4u) != 0;
        std::vector<MovieFrame> frames;
        std::string error;
        if (!(eos && d.eos_emitted) && !d.codec->decode(data, static_cast<u64>(size), pts, eos, frames, error)) {
            d.last_error = kFailed;
            d.record.error = error;
            {
                std::lock_guard stats(g_stats.lock);
                d.published = d.record;
            }
            stop_with(c, kDecoderEntry + 11, "movie::Decoder: " + error);
        }
        s.acquired = false;
        if (eos) d.eos_emitted = true;
        ++d.record.packets;
        d.record.end_inputs += eos;
        output = !frames.empty();
        if (output && !d.format_signalled) {
            d.format_signalled = true;
            format = true;
        }
        queue_frames(c, d, frames);
        // An input sent with the end of the stream is not given out again before Start, Flush or Reset lists them all: the game answers every free input with another end of stream (main 0x954ec4), and its
        // three movie threads would go round without a pause until the movie is destroyed.
        if (eos) {
        } else if (d.backlog() < d.backlog_limit) {
            d.free_inputs.push_back(index);
            input = true;
        } else {
            d.pending_free.push_back(index);
        }
        d.record.ended = d.eos_emitted;
        d.record.decode_seconds = d.codec->decode_seconds();
        d.record.frames = d.codec->frames();
        std::lock_guard stats(g_stats.lock);
        d.published = d.record;
        note_activity();
    }
    if (format) signal(c, d, kFormatChanged);
    if (output) signal(c, d, kOutputAvailable);
    if (input) signal(c, d, kInputAvailable);
    set_status(c, kOk);
}
void dec_acquire_output(Context& c) {  // (int* index, long* pts_us, unsigned* flags, int* remaining)
    DecoderState& d = decoder_of(c, arg_ptr<GuestObject>(c, 0));
    s32* index = arg_ptr<s32>(c, 1);
    s64* pts = arg_ptr<s64>(c, 2);
    u32* flags = arg_ptr<u32>(c, 3);
    s32* remaining = arg_ptr<s32>(c, 4);
    if (!index || !pts || !flags || !remaining) return set_status(c, kInvalidArgument);
    std::lock_guard lock(d.state_lock);
    *index = -1;
    *remaining = 0;
    if (d.ready.empty()) return set_status(c, kNoBuffer);
    const s32 i = d.ready.front();
    d.ready.pop_front();
    OutputSlot& o = d.outputs[static_cast<size_t>(i)];
    o.state = OutputSlot::State::Acquired;
    ++d.acquired;
    *index = i;
    *pts = o.frame.pts_us;
    *flags = o.frame.flags;
    *remaining = static_cast<s32>(d.ready.size());
    set_status(c, kOk);
}
void dec_get_output_buffer(Context& c) {  // (int index, Buffer*): the decoded bytes at the buffer's base, its range set to them
    DecoderState& d = decoder_of(c, arg_ptr<GuestObject>(c, 0));
    const s32 index = static_cast<s32>(arg32(c, 1));
    GuestBuffer* b = arg_ptr<GuestBuffer>(c, 2);
    if (!b || !b->base) return set_status(c, kInvalidArgument);
    std::lock_guard lock(d.state_lock);
    if (index < 0 || static_cast<size_t>(index) >= d.outputs.size() || d.outputs[index].state != OutputSlot::State::Acquired) return set_status(c, kInvalidArgument);
    const MovieFrame& frame = d.outputs[index].frame;
    if (frame.data.size() > b->capacity)
        stop_with(c, kDecoderEntry + 13, std::format("movie::Decoder::GetOutputBuffer: decoded buffer of {} bytes exceeds capacity {}", frame.data.size(), b->capacity));
    if (!frame.data.empty()) std::memcpy(b->base, frame.data.data(), frame.data.size());
    b->offset = 0;
    b->size = static_cast<s32>(frame.data.size());
    if (frame.flags == 0 && !frame.data.empty()) {
        ++d.record.frames_taken;
        d.record.bytes_taken += frame.data.size();
        std::lock_guard stats(g_stats.lock);
        d.published = d.record;
        note_activity();
        if (!d.video) {
            const u64 samples = frame.data.size() / (2ull * static_cast<u64>(std::max(d.track.channels, 1)));
            g_stats.sync_rate = d.track.sample_rate;
            g_stats.sync_samples += samples;
            g_stats.audio_samples_taken += samples;
        } else if (g_stats.sync_rate > 0 && g_stats.sync_ms.size() < 20000) {
            const double audio_ms = 1000.0 * static_cast<double>(g_stats.sync_samples) / g_stats.sync_rate;
            g_stats.sync_ms.push_back(static_cast<float>(static_cast<double>(frame.pts_us) / 1000.0 - audio_ms));
        }
    }
    set_status(c, kOk);
}
void dec_output_size(Context& c) {  // (int* bytes, int* count)
    DecoderState& d = decoder_of(c, arg_ptr<GuestObject>(c, 0));
    s32* bytes = arg_ptr<s32>(c, 1);
    s32* count = arg_ptr<s32>(c, 2);
    if (!bytes || !count) return set_status(c, kInvalidArgument);
    std::lock_guard lock(d.state_lock);
    if (!d.configured) return set_status(c, kBadState);
    *bytes = d.video ? d.track.width * d.track.height * 3 / 2 : static_cast<s32>(kAudioChunkBytes);
    *count = 1;
    set_status(c, kOk);
}
void dec_release_output(Context& c) {  // (int index)
    DecoderState& d = decoder_of(c, arg_ptr<GuestObject>(c, 0));
    const s32 index = static_cast<s32>(arg32(c, 1));
    bool input = false;
    {
        std::lock_guard lock(d.state_lock);
        if (index < 0 || static_cast<size_t>(index) >= d.outputs.size() || d.outputs[static_cast<size_t>(index)].state != OutputSlot::State::Acquired) return set_status(c, kInvalidArgument);
        OutputSlot& o = d.outputs[static_cast<size_t>(index)];
        o.state = OutputSlot::State::Free;
        o.frame.data.clear();
        o.frame.data.shrink_to_fit();
        --d.acquired;
        while (!d.pending_free.empty() && d.backlog() < d.backlog_limit) {
            d.free_inputs.push_back(d.pending_free.front());
            d.pending_free.pop_front();
            input = true;
        }
    }
    if (input) signal(c, d, kInputAvailable);
    set_status(c, kOk);
}
void dec_last_error(Context& c) { set_status(c, decoder_of(c, arg_ptr<GuestObject>(c, 0)).last_error); }
MOVIE_STUB(dec_output_buffer_with_format, kDecoderEntry + 17, "movie::Decoder::GetOutputBuffer(int, Buffer*, MediaData*): the game has not been seen to ask for a buffer with its format")
MOVIE_STUB(dec_output_buffer_format, kDecoderEntry + 18, "movie::Decoder::GetOutputBufferFormat: the game has not been seen to ask for the format of one buffer")

struct SlotFunction {
    Fn fn;
    const char* name;
};
const SlotFunction kExtractorTable[kExtractorSlots] = {
    {ext_d1, "movie::Extractor::~Extractor"},
    {ext_d0, "movie::Extractor::~Extractor (deleting)"},
    {ext_set_data_source_path, "movie::Extractor::SetDataSource(const char*)"},
    {ext_set_data_source_memory, "movie::Extractor::SetDataSource(const void*, int)"},
    {ext_track_count, "movie::Extractor::GetTrackCount"},
    {ext_track_configuration, "movie::Extractor::GetTrackConfiguration"},
    {ext_select_track, "movie::Extractor::SelectTrack"},
    {ext_unselect_track, "movie::Extractor::UnselectTrack"},
    {ext_seek_to, "movie::Extractor::SeekTo"},
    {ext_track_index, "movie::Extractor::GetTrackIndexForAvailableData"},
    {ext_read, "movie::Extractor::Read"},
    {ext_advance, "movie::Extractor::Advance"},
    {ext_sample_time, "movie::Extractor::GetSampleTime"},
    {ext_sample_meta, "movie::Extractor::GetSampleMetaData"},
    {ext_buffered_range, "movie::Extractor::GetBufferedRange"},
    {ext_set_data_source_reader, "movie::Extractor::SetDataSource(ClientStreamReader*, const char*)"},
};
const SlotFunction kDecoderTable[kDecoderSlots] = {
    {dec_d1, "movie::Decoder::~Decoder"},
    {dec_d0, "movie::Decoder::~Decoder (deleting)"},
    {dec_configure, "movie::Decoder::Configure"},
    {dec_register_events, "movie::Decoder::RegisterClientEvents"},
    {dec_output_format, "movie::Decoder::GetOutputFormat"},
    {dec_start, "movie::Decoder::Start"},
    {dec_stop, "movie::Decoder::Stop"},
    {dec_reset, "movie::Decoder::Reset"},
    {dec_flush, "movie::Decoder::Flush"},
    {dec_acquire_input, "movie::Decoder::AcquireInputBufferIndex"},
    {dec_get_input_buffer, "movie::Decoder::GetInputBuffer"},
    {dec_send_input, "movie::Decoder::SendInputBufferForDecode"},
    {dec_acquire_output, "movie::Decoder::AcquireOutputBufferIndex"},
    {dec_get_output_buffer, "movie::Decoder::GetOutputBuffer"},
    {dec_output_size, "movie::Decoder::GetOutputBufferSize"},
    {dec_release_output, "movie::Decoder::ReleaseOutputBufferIndex"},
    {dec_last_error, "movie::Decoder::GetLastError"},
    {dec_output_buffer_with_format, "movie::Decoder::GetOutputBuffer(int, Buffer*, MediaData*)"},
    {dec_output_buffer_format, "movie::Decoder::GetOutputBufferFormat"},
};

// The vtables: two words (offset to top, typeinfo), then the slots; an object's vptr points at the first slot.
u64 g_extractor_vtable[2 + kExtractorSlots];
u64 g_decoder_vtable[2 + kDecoderSlots];
std::once_flag g_vtables_once;

void init_vtables() {
    std::call_once(g_vtables_once, [] {
        for (u32 i = 0; i < kExtractorSlots; ++i) {
            runtime_entry_set(kExtractorEntry + i, kExtractorTable[i].fn, kExtractorTable[i].name);
            g_extractor_vtable[2 + i] = runtime_entry_address(kExtractorEntry + i);
        }
        for (u32 i = 0; i < kDecoderSlots; ++i) {
            runtime_entry_set(kDecoderEntry + i, kDecoderTable[i].fn, kDecoderTable[i].name);
            g_decoder_vtable[2 + i] = runtime_entry_address(kDecoderEntry + i);
        }
    });
}

}  // namespace

bool movie_picture_due(u64 renderer, s64 pts_us) {
    const u64 player = ld<u64>(renderer + 1560);
    const auto* video = reinterpret_cast<const GuestObject*>(ld<u64>(player + 112));
    if (!video || !video->impl) return false;
    auto& decoder = *reinterpret_cast<DecoderState*>(video->impl);

    // The PCM player at player+144 owns an audio device at +16. The native
    // open at main 0x845d90 and start at 0x847a2c use device+208.
    const auto* audio = reinterpret_cast<const GuestObject*>(ld<u64>(player + 120));
    const u64 output = audio ? ld<u64>(player + 144) : 0;
    const u64 device = output ? ld<u64>(output + 16) : 0;
    const AudioOutPosition position = device ? audio_out_position(device + 208) : AudioOutPosition{};
    bool audio_drained = false;
    if (position.started && !position.queued && audio && audio->impl) {
        auto& sound = *reinterpret_cast<DecoderState*>(audio->impl);
        std::lock_guard lock(sound.state_lock);
        audio_drained = sound.eos_emitted && sound.ready.empty() && !sound.acquired;
    }

    const u64 tick = guest_cntpct();
    const auto microseconds = [](u64 units, u64 rate) {
        return units / rate * 1'000'000 + (units % rate) * 1'000'000 / rate;
    };
    std::lock_guard lock(decoder.state_lock);
    if (!decoder.video || !decoder.running) return false;
    MoviePlaybackClock& clock = decoder.playback;
    if (!clock.started || pts_us < clock.last_pts) {
        clock = {pts_us, pts_us, tick, position.id, position.played_frames, position.played_frames, true};
        return true;
    }

    u64 elapsed;
    if (audio) {
        if (!position.started || !position.rate) return false;
        if (position.id != clock.audio_id) {
            clock = {clock.last_pts, clock.last_pts, tick, position.id, position.played_frames, position.played_frames, true};
        }
        if (position.played_frames != clock.audio_last) {
            clock.audio_last = position.played_frames;
            clock.tick = tick;
        }
        elapsed = microseconds(position.played_frames - clock.audio_start, position.rate);
        // Only the tail after a drained audio decoder and output uses the
        // guest clock. A temporarily empty or paused AudioOut holds the pose.
        if (audio_drained) elapsed += microseconds(tick - clock.tick, guest_cntfrq());
    } else {
        elapsed = microseconds(tick - clock.tick, guest_cntfrq());
    }
    if (static_cast<u64>(pts_us - clock.pts) > elapsed) return false;
    clock.last_pts = pts_us;
    return true;
}

void movie_report(JsonWriter& json) {
    std::lock_guard lock(g_stats.lock);
    json.key("movie").begin_object().field("allocator_set", g_movie.allocator_set);
    json.field("allocate", std::format("0x{:016x}", g_movie.allocate)).field("free", std::format("0x{:016x}", g_movie.release));
    json.field("reallocate", std::format("0x{:016x}", g_movie.reallocate)).field("user_data", std::format("0x{:016x}", g_movie.user_data));
    json.field("core_mask_set", g_movie.core_mask_set).field("core_mask", g_movie.core_mask);
    json.field("extractors", g_stats.extractors).field("extractors_destroyed", g_stats.extractors_destroyed).field("decoders", g_stats.decoders).field("decoders_destroyed", static_cast<u64>(g_stats.finished.size()));
    json.key("decoder_runs").begin_array();
    for (const DecoderRecord& r : g_stats.finished) {
        json.begin_object().field("kind", r.video ? "video" : "audio").field("type", r.type).field("packets_sent", r.packets).field("end_of_stream_inputs", r.end_inputs).field("frames_decoded", r.frames).field("buffers_taken", r.frames_taken);
        json.field("bytes_taken", r.bytes_taken).field("decode_seconds", r.decode_seconds).field("max_backlog", r.max_backlog).field("ended", r.ended);
        if (!r.error.empty()) json.field("error", r.error);
        json.end_object();
    }
    for (const DecoderState* d : g_stats.live) {
        const DecoderRecord& r = d->published;
        json.begin_object().field("kind", r.video ? "video" : "audio").field("live", true).field("type", r.type).field("packets_sent", r.packets).field("end_of_stream_inputs", r.end_inputs).field("frames_decoded", r.frames).field("buffers_taken", r.frames_taken);
        json.field("bytes_taken", r.bytes_taken).field("decode_seconds", r.decode_seconds).field("max_backlog", r.max_backlog).field("ended", r.ended).end_object();
    }
    json.end_array();
    if (g_stats.first_cpu >= 0) json.field("process_cpu_seconds_during_playback", g_stats.last_cpu - g_stats.first_cpu).field("wall_seconds_during_playback", g_stats.last_wall - g_stats.first_wall);
    if (!g_stats.sync_ms.empty()) {
        std::vector<float> v = g_stats.sync_ms;
        std::sort(v.begin(), v.end());
        double sum = 0;
        for (float x : v) sum += x;
        json.key("av_sync").begin_object().field("video_frames_measured", static_cast<u64>(v.size())).field("note", "frame time minus the audio the game had taken when it took the frame, in milliseconds");
        json.field("mean_ms", sum / static_cast<double>(v.size())).field("min_ms", v.front()).field("max_ms", v.back());
        json.field("median_ms", v[v.size() / 2]).field("p99_ms", v[std::min(v.size() - 1, static_cast<size_t>(static_cast<double>(v.size()) * 0.99))]).end_object();
    }
    json.field("audio_samples_taken", g_stats.audio_samples_taken);
    json.end_object();
}

}  // namespace ttyd

using namespace ttyd;

// movie::SetAllocator(void* (*allocate)(size_t size, size_t alignment, void* user), void (*free)(void* address, void* user),
//                     void* (*reallocate)(void* address, size_t size, void* user), void* user)
// Recorded, and used for one thing: the library frees an Extractor or a Decoder it deletes (the deleting destructor in the vtable) with the allocator it was given; the game allocated
// those 16-byte objects itself on the same heap. The buffers the native player makes (movie::Buffer(size_t), the decoders' input and output memory) are host memory.
TTYD_NATIVE(_ZN5movie12SetAllocatorEPFPvmmS0_EPFvS0_S0_EPFS0_S0_mS0_ES0_) {
    std::lock_guard lock(g_stats.lock);
    g_movie.allocate = arg(c, 0);
    g_movie.release = arg(c, 1);
    g_movie.reallocate = arg(c, 2);
    g_movie.user_data = arg(c, 3);
    g_movie.allocator_set = true;
}

// movie::SetCoreMask(unsigned long mask)
TTYD_NATIVE(_ZN5movie11SetCoreMaskEm) {
    std::lock_guard lock(g_stats.lock);
    g_movie.core_mask = arg(c, 0);
    g_movie.core_mask_set = true;
}

// int movie::GetThreadPriority(): the priority the library gives its decoder threads, which the game passes back as the last argument of the Decoder constructor. subsdk0's
// function returns the byte at subsdk0 0x560550/0x560551 (the audio and video thread priority statics, both 0x10 at load) unless SetThreadPriority changed it; the native decoder
// runs on the game's threads and FFmpeg's, so the value reaches nothing.
TTYD_NATIVE(_ZN5movie17GetThreadPriorityEv) { set_result(c, 16); }

// ---- movie::Buffer ----

TTYD_NATIVE(_ZN5movie6BufferC1Ev) {  // Buffer()
    std::memset(arg_ptr<GuestBuffer>(c, 0), 0, sizeof(GuestBuffer));
}
TTYD_NATIVE(_ZN5movie6BufferC1Em) {  // Buffer(size_t capacity): owns freshly allocated memory; the range is the whole of it
    GuestBuffer* b = arg_ptr<GuestBuffer>(c, 0);
    const u64 n = arg(c, 1);
    std::memset(b, 0, sizeof(GuestBuffer));
    b->size = static_cast<s32>(n);
    b->owns = 1;
    b->capacity = n;
    b->base = buffer_new(c, n);
}
TTYD_NATIVE(_ZN5movie6BufferC1EPvm) {  // Buffer(void* data, size_t capacity): wraps memory it does not own
    GuestBuffer* b = arg_ptr<GuestBuffer>(c, 0);
    const u64 n = arg(c, 2);
    std::memset(b, 0, sizeof(GuestBuffer));
    b->size = static_cast<s32>(n);
    b->capacity = n;
    b->base = arg_ptr<u8>(c, 1);
}
TTYD_NATIVE(_ZN5movie6BufferC1ERKS0_) {  // Buffer(const Buffer&)
    GuestBuffer* dst = arg_ptr<GuestBuffer>(c, 0);
    const GuestBuffer* src = arg_ptr<const GuestBuffer>(c, 1);
    std::memset(dst, 0, sizeof(GuestBuffer));
    buffer_assign(c, *dst, *src, false, src->owns != 0);
}
TTYD_NATIVE(_ZN5movie6BufferaSERKS0_) {  // Buffer& operator=(const Buffer&)
    GuestBuffer* dst = arg_ptr<GuestBuffer>(c, 0);
    const GuestBuffer* src = arg_ptr<const GuestBuffer>(c, 1);
    if (dst != src) buffer_assign(c, *dst, *src, dst->owns != 0, src->owns != 0);
    set_result(c, reinterpret_cast<u64>(dst));
}
TTYD_NATIVE(_ZN5movie6BufferD1Ev) {
    GuestBuffer* b = arg_ptr<GuestBuffer>(c, 0);
    if (b->owns && b->base) buffer_free(b->base);
    b->base = nullptr;
}
TTYD_NATIVE(_ZN5movie6Buffer8SetRangeEii) {
    GuestBuffer* b = arg_ptr<GuestBuffer>(c, 0);
    b->offset = static_cast<s32>(arg32(c, 1));
    b->size = static_cast<s32>(arg32(c, 2));
}
TTYD_NATIVE(_ZN5movie6Buffer18SetDataAndCapacityEPvm) {
    GuestBuffer* b = arg_ptr<GuestBuffer>(c, 0);
    if (b->owns) {
        if (b->base) buffer_free(b->base);
        b->owns = 0;
    }
    b->base = arg_ptr<u8>(c, 1);
    b->capacity = arg(c, 2);
}
TTYD_NATIVE(_ZN5movie6Buffer12SetInt32DataEi) { arg_ptr<GuestBuffer>(c, 0)->int32_data = static_cast<s32>(arg32(c, 1)); }
TTYD_NATIVE(_ZN5movie6Buffer12SetInt64DataEl) { arg_ptr<GuestBuffer>(c, 0)->int64_data = static_cast<s64>(arg(c, 1)); }
TTYD_NATIVE(_ZN5movie6Buffer13SetUint32DataEj) { arg_ptr<GuestBuffer>(c, 0)->uint32_data = arg32(c, 1); }
TTYD_NATIVE(_ZNK5movie6Buffer12GetInt64DataEv) { set_result(c, static_cast<u64>(arg_ptr<const GuestBuffer>(c, 0)->int64_data)); }
TTYD_NATIVE(_ZNK5movie6Buffer13GetUint32DataEv) { set_result(c, arg_ptr<const GuestBuffer>(c, 0)->uint32_data); }
TTYD_NATIVE(_ZNK5movie6Buffer4BaseEv) { set_result(c, reinterpret_cast<u64>(arg_ptr<const GuestBuffer>(c, 0)->base)); }
TTYD_NATIVE(_ZNK5movie6Buffer4SizeEv) { set_result(c, static_cast<u32>(arg_ptr<const GuestBuffer>(c, 0)->size)); }
TTYD_NATIVE(_ZNK5movie6Buffer6OffsetEv) { set_result(c, static_cast<u32>(arg_ptr<const GuestBuffer>(c, 0)->offset)); }
TTYD_NATIVE(_ZNK5movie6Buffer8CapacityEv) { set_result(c, arg_ptr<const GuestBuffer>(c, 0)->capacity); }

// ---- movie::MediaData ----

TTYD_NATIVE(_ZN5movie9MediaDataC1Ev) { arg_ptr<GuestMediaData>(c, 0)->table = new MediaTable; }
TTYD_NATIVE(_ZN5movie9MediaDataD1Ev) {
    GuestMediaData* m = arg_ptr<GuestMediaData>(c, 0);
    delete m->table;
    m->table = nullptr;
}
// bool FindString(const char* key, const char** value) const: false when the key is not there (the game sets its defaults before asking)
TTYD_NATIVE(_ZNK5movie9MediaData10FindStringEPKcPS2_) {
    MediaTable& t = table_of(c, arg_ptr<GuestMediaData>(c, 0));
    const std::string key = arg_ptr<const char>(c, 1);
    if (!known_key(key)) stop_with(c, 0, std::format("movie::MediaData::FindString: the key '{}' (the game has been seen to ask for mime, bit-rate, frame-rate, channel-count, sample-rate, width and height)", key));
    const auto it = t.values.find(key);
    if (it == t.values.end() || it->second.kind != MediaValue::Kind::String) return set_result(c, 0);
    *arg_ptr<const char*>(c, 2) = it->second.text.c_str();
    set_result(c, 1);
}
// bool FindInt32(const char* key, int* value) const
TTYD_NATIVE(_ZNK5movie9MediaData9FindInt32EPKcPi) {
    MediaTable& t = table_of(c, arg_ptr<GuestMediaData>(c, 0));
    const std::string key = arg_ptr<const char>(c, 1);
    if (!known_key(key)) stop_with(c, 0, std::format("movie::MediaData::FindInt32: the key '{}' (the game has been seen to ask for mime, bit-rate, frame-rate, channel-count, sample-rate, width and height)", key));
    const auto it = t.values.find(key);
    if (it == t.values.end() || it->second.kind != MediaValue::Kind::Int32) return set_result(c, 0);
    *arg_ptr<s32>(c, 2) = it->second.number;
    set_result(c, 1);
}

// ---- movie::Extractor and movie::Decoder: the constructors (the rest is in the vtables above) ----

// Extractor(ContainerType type, CacheSize cache): the object's first word becomes the vtable, the second the library's state. ContainerType 3 is WebM, 1 is MP4 (main 0x954358 picks
// by the file name's extension); only WebM exists in the game's files.
TTYD_NATIVE(_ZN5movie9ExtractorC1ENS_13ContainerTypeENS_9CacheSizeE) {
    GuestObject* o = arg_ptr<GuestObject>(c, 0);
    const s32 container = static_cast<s32>(arg32(c, 1));
    if (container != 3) stop_with(c, 0, std::format("movie::Extractor: container type {} (only 3, WebM, is built)", container));
    init_vtables();
    o->vptr = reinterpret_cast<u64>(&g_extractor_vtable[2]);
    o->impl = reinterpret_cast<u64>(new ExtractorState);
    {
        std::lock_guard lock(g_stats.lock);
        ++g_stats.extractors;
    }
}

// Decoder(DecoderType type, DecoderOutputFormat format, DecoderMode mode, int thread priority): VP9 (type 3) as NV12 (format 4) and Vorbis (type 5) as 16-bit PCM (format 1), both in
// buffer mode (mode 1), the combinations subsdk0's IsOutputFormatSupported accepts and the game asks for. Anything else stops the run.
TTYD_NATIVE(_ZN5movie7DecoderC1ENS_11DecoderTypeENS_19DecoderOutputFormatENS_11DecoderModeEi) {
    GuestObject* o = arg_ptr<GuestObject>(c, 0);
    const s32 type = static_cast<s32>(arg32(c, 1)), format = static_cast<s32>(arg32(c, 2)), mode = static_cast<s32>(arg32(c, 3));
    const bool vp9 = type == kTypeVp9 && format == kFormatNv12 && mode == kModeBuffers;
    const bool vorbis = type == kTypeVorbis && format == kFormatPcm16 && mode == kModeBuffers;
    if (!vp9 && !vorbis) stop_with(c, 0, std::format("movie::Decoder: decoder type {} with output format {} in mode {} (VP9 as NV12 and Vorbis as PCM, both in mode 1, are built)", type, format, mode));
    init_vtables();
    auto d = std::make_unique<DecoderState>();
    d->type = type;
    d->format = format;
    d->mode = mode;
    d->video = vp9;
    d->record.type = type;
    d->record.video = vp9;
    d->published = d->record;
    o->vptr = reinterpret_cast<u64>(&g_decoder_vtable[2]);
    DecoderState* raw = d.release();
    o->impl = reinterpret_cast<u64>(raw);
    std::lock_guard lock(g_stats.lock);
    ++g_stats.decoders;
    g_stats.live.push_back(raw);
}

// ---- the self-test (ttyd-tool selftest): the Buffer and MediaData members on guest-style memory, called as the guest would call them ----

namespace ttyd {

void movie_bind_selftest(const std::function<void(std::string_view, bool)>& check) {
    Context c{};
    auto call = [&](void (*fn)(Context&), std::initializer_list<u64> args) {
        u32 i = 0;
        for (const u64 a : args) c.x[i++] = a;
        fn(c);
        return c.x[0];
    };
    alignas(16) GuestBuffer a{}, b{}, copy{}, shared{};
    std::memset(&a, 0xAA, sizeof a);  // the guest's stack holds anything
    call(bind__ZN5movie6BufferC1Ev, {reinterpret_cast<u64>(&a)});
    bool zero = true;
    for (size_t i = 0; i < sizeof a; ++i) zero &= reinterpret_cast<const u8*>(&a)[i] == 0;
    check("movie::Buffer(): all 64 bytes are zero", zero);

    call(bind__ZN5movie6BufferC1Em, {reinterpret_cast<u64>(&b), 100});
    check("movie::Buffer(size_t): owns 100 bytes of its own, the range is all of them",
          b.owns == 1 && b.capacity == 100 && b.size == 100 && b.offset == 0 && b.base != nullptr && call(bind__ZNK5movie6Buffer8CapacityEv, {reinterpret_cast<u64>(&b)}) == 100 &&
              call(bind__ZNK5movie6Buffer4BaseEv, {reinterpret_cast<u64>(&b)}) == reinterpret_cast<u64>(b.base));
    for (int i = 0; i < 100; ++i) b.base[i] = static_cast<u8>(i);
    call(bind__ZN5movie6Buffer8SetRangeEii, {reinterpret_cast<u64>(&b), 10, 20});
    call(bind__ZN5movie6Buffer12SetInt64DataEl, {reinterpret_cast<u64>(&b), static_cast<u64>(-5)});
    call(bind__ZN5movie6Buffer13SetUint32DataEj, {reinterpret_cast<u64>(&b), 4});
    check("movie::Buffer: SetRange, Size, Offset, the 64-bit and the unsigned data words",
          static_cast<s32>(call(bind__ZNK5movie6Buffer4SizeEv, {reinterpret_cast<u64>(&b)})) == 20 && static_cast<s32>(call(bind__ZNK5movie6Buffer6OffsetEv, {reinterpret_cast<u64>(&b)})) == 10 &&
              static_cast<s64>(call(bind__ZNK5movie6Buffer12GetInt64DataEv, {reinterpret_cast<u64>(&b)})) == -5 && call(bind__ZNK5movie6Buffer13GetUint32DataEv, {reinterpret_cast<u64>(&b)}) == 4);

    call(bind__ZN5movie6BufferC1ERKS0_, {reinterpret_cast<u64>(&copy), reinterpret_cast<u64>(&b)});
    check("movie::Buffer copy of an owning buffer: its own storage holding the source's range (20 bytes from offset 10), the data words copied",
          copy.owns == 1 && copy.base != b.base && copy.size == 20 && copy.offset == 0 && copy.capacity == 20 && copy.base[0] == 10 && copy.base[19] == 29 && copy.int64_data == -5 && copy.uint32_data == 4);

    alignas(16) u8 outside[32] = {};
    call(bind__ZN5movie6BufferC1EPvm, {reinterpret_cast<u64>(&shared), reinterpret_cast<u64>(outside), sizeof outside});
    check("movie::Buffer(void*, size_t): does not own the memory", shared.owns == 0 && shared.base == outside && shared.capacity == 32 && shared.size == 32);
    GuestBuffer view{};
    call(bind__ZN5movie6BufferC1ERKS0_, {reinterpret_cast<u64>(&view), reinterpret_cast<u64>(&shared)});
    check("movie::Buffer copy of a non-owning buffer shares the memory", view.owns == 0 && view.base == outside && view.capacity == 32);

    call(bind__ZN5movie6Buffer18SetDataAndCapacityEPvm, {reinterpret_cast<u64>(&b), reinterpret_cast<u64>(outside), 32});
    check("movie::Buffer::SetDataAndCapacity frees what the buffer owned and then only points at the new memory", b.owns == 0 && b.base == outside && b.capacity == 32);
    call(bind__ZN5movie6BufferaSERKS0_, {reinterpret_cast<u64>(&view), reinterpret_cast<u64>(&copy)});
    check("movie::Buffer::operator= from an owning buffer copies it deeply", view.owns == 1 && view.base != copy.base && view.size == 20 && view.base[0] == 10 && c.x[0] == reinterpret_cast<u64>(&view));
    call(bind__ZN5movie6BufferD1Ev, {reinterpret_cast<u64>(&view)});
    call(bind__ZN5movie6BufferD1Ev, {reinterpret_cast<u64>(&copy)});
    check("movie::Buffer destructor frees an owning buffer's memory and clears the pointer", view.base == nullptr && copy.base == nullptr);

    GuestMediaData md{};
    call(bind__ZN5movie9MediaDataC1Ev, {reinterpret_cast<u64>(&md)});
    media_set(*md.table, "mime", std::string("video/x-test"));
    media_set(*md.table, "width", 1600);
    const char* text = nullptr;
    s32 number = 7;
    const bool found_string = call(bind__ZNK5movie9MediaData10FindStringEPKcPS2_, {reinterpret_cast<u64>(&md), reinterpret_cast<u64>("mime"), reinterpret_cast<u64>(&text)}) == 1;
    const bool found_number = call(bind__ZNK5movie9MediaData9FindInt32EPKcPi, {reinterpret_cast<u64>(&md), reinterpret_cast<u64>("width"), reinterpret_cast<u64>(&number)}) == 1;
    check("movie::MediaData: FindString and FindInt32 return the stored values", found_string && text && std::string(text) == "video/x-test" && found_number && number == 1600);
    number = 7;
    const bool missing = call(bind__ZNK5movie9MediaData9FindInt32EPKcPi, {reinterpret_cast<u64>(&md), reinterpret_cast<u64>("height"), reinterpret_cast<u64>(&number)}) == 0;
    const bool wrong_kind = call(bind__ZNK5movie9MediaData9FindInt32EPKcPi, {reinterpret_cast<u64>(&md), reinterpret_cast<u64>("mime"), reinterpret_cast<u64>(&number)}) == 0;
    check("movie::MediaData: a key that is not there, or holds another kind, is not found and the output keeps the game's default", missing && wrong_kind && number == 7);
    call(bind__ZN5movie9MediaDataD1Ev, {reinterpret_cast<u64>(&md)});
    check("movie::MediaData destructor frees the table", md.table == nullptr);
    call(bind__ZN5movie17GetThreadPriorityEv, {});
    check("movie::GetThreadPriority is 16, subsdk0's default", c.x[0] == 16);
}

}  // namespace ttyd
