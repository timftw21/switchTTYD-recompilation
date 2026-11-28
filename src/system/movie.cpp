// The movie player's decoding core and the probe (movie.h).

#include "system/movie.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "common/memory.h"

#ifdef TTYD_HAVE_FFMPEG
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/channel_layout.h>
#include <libavutil/error.h>
#include <libavutil/imgutils.h>
#include <libavutil/mem.h>
#include <libavutil/pixdesc.h>
#include <libavutil/samplefmt.h>
#include <libswresample/swresample.h>
}
#endif

namespace ttyd {

#ifdef TTYD_HAVE_FFMPEG

namespace {

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// ---- the byte source behind the AVIOContext -----------------------------------------------------------------------------------------------------------

// What the demuxer reads from: a file of the extracted RomFS here; a memory range (the self-test's, and later the bytes the guest hands over) works the same way.
class MovieSource {
public:
    virtual ~MovieSource() = default;
    virtual u64 size() const = 0;
    virtual void read(u64 offset, std::span<u8> out) const = 0;  // inside the source only; may throw
};

class FileSource final : public MovieSource {
public:
    explicit FileSource(const fs::path& path) : file_(path) {}
    u64 size() const override { return file_.size(); }
    void read(u64 offset, std::span<u8> out) const override { file_.read(offset, out); }

private:
    InputFile file_;
};

class MemorySource final : public MovieSource {
public:
    explicit MemorySource(std::vector<u8> bytes) : bytes_(std::move(bytes)) {}
    u64 size() const override { return bytes_.size(); }
    void read(u64 offset, std::span<u8> out) const override { std::memcpy(out.data(), bytes_.data() + offset, out.size()); }

private:
    std::vector<u8> bytes_;
};

// The state behind one AVIOContext: the position, and counts of what the demuxer asked for.
struct IoState {
    const MovieSource* source = nullptr;
    u64 position = 0;
    u64 reads = 0, bytes = 0, seeks = 0, size_queries = 0;
};

// FFmpeg calls these from its C code: nothing may throw through it.
int io_read(void* opaque, uint8_t* buffer, int size) {
    IoState& io = *static_cast<IoState*>(opaque);
    try {
        const u64 total = io.source->size();
        if (io.position >= total) return AVERROR_EOF;
        const u64 count = std::min<u64>(static_cast<u64>(size), total - io.position);
        io.source->read(io.position, std::span<u8>(buffer, count));
        io.position += count;
        ++io.reads;
        io.bytes += count;
        return static_cast<int>(count);
    } catch (...) {
        return AVERROR(EIO);
    }
}

int64_t io_seek(void* opaque, int64_t offset, int whence) {
    IoState& io = *static_cast<IoState*>(opaque);
    try {
        const int64_t total = static_cast<int64_t>(io.source->size());
        if (whence & AVSEEK_SIZE) {
            ++io.size_queries;
            return total;
        }
        int64_t target = 0;
        switch (whence & ~AVSEEK_FORCE) {
            case SEEK_SET: target = offset; break;
            case SEEK_CUR: target = static_cast<int64_t>(io.position) + offset; break;
            case SEEK_END: target = total + offset; break;
            default: return AVERROR(EINVAL);
        }
        if (target < 0) return AVERROR(EINVAL);
        io.position = static_cast<u64>(target);
        ++io.seeks;
        return target;
    } catch (...) {
        return AVERROR(EIO);
    }
}

constexpr int kIoBufferBytes = 64 * 1024;

struct AvioDeleter {
    void operator()(AVIOContext* c) const {
        if (!c) return;
        av_freep(&c->buffer);
        avio_context_free(&c);
    }
};
struct FormatDeleter {
    void operator()(AVFormatContext* c) const { avformat_close_input(&c); }
};
struct CodecDeleter {
    void operator()(AVCodecContext* c) const { avcodec_free_context(&c); }
};
struct FrameDeleter {
    void operator()(AVFrame* f) const { av_frame_free(&f); }
};
struct PacketDeleter {
    void operator()(AVPacket* p) const { av_packet_free(&p); }
};
struct SwrDeleter {
    void operator()(SwrContext* s) const { swr_free(&s); }
};

using AvioPtr = std::unique_ptr<AVIOContext, AvioDeleter>;
using FormatPtr = std::unique_ptr<AVFormatContext, FormatDeleter>;
using CodecPtr = std::unique_ptr<AVCodecContext, CodecDeleter>;
using FramePtr = std::unique_ptr<AVFrame, FrameDeleter>;
using PacketPtr = std::unique_ptr<AVPacket, PacketDeleter>;
using SwrPtr = std::unique_ptr<SwrContext, SwrDeleter>;

std::string av_error_text(int code) {
    char text[AV_ERROR_MAX_STRING_SIZE] = {};
    av_strerror(code, text, sizeof text);
    return std::format("{} ({})", text, code);
}

// Opens the demuxer over `io`. Returns the AVERROR code (0 on success).
int open_input(IoState& io, AvioPtr& avio, FormatPtr& format) {
    auto* buffer = static_cast<uint8_t*>(av_malloc(kIoBufferBytes));
    if (!buffer) return AVERROR(ENOMEM);
    avio.reset(avio_alloc_context(buffer, kIoBufferBytes, 0, &io, io_read, nullptr, io_seek));
    if (!avio) {
        av_free(buffer);
        return AVERROR(ENOMEM);
    }
    AVFormatContext* raw = avformat_alloc_context();
    if (!raw) return AVERROR(ENOMEM);
    raw->pb = avio.get();
    raw->flags |= AVFMT_FLAG_CUSTOM_IO;
    int code = avformat_open_input(&raw, nullptr, nullptr, nullptr);  // frees `raw` on failure
    if (code < 0) return code;
    format.reset(raw);
    return avformat_find_stream_info(format.get(), nullptr);
}

// ---- digests (a fingerprint of the decoded data, to compare two decodes; never the data itself) -------------------------------------------------------

u64 digest_mix(u64 h, const u8* p, size_t n) {
    while (n >= 8) {
        u64 w;
        std::memcpy(&w, p, 8);
        h = (h ^ w) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 29;
        p += 8;
        n -= 8;
    }
    while (n--) h = (h ^ *p++) * 0x100000001B3ull;
    return h;
}

struct StreamStats {
    AVMediaType type = AVMEDIA_TYPE_UNKNOWN;
    CodecPtr codec;
    SwrPtr swr;  // audio: the decoded samples to interleaved 16-bit, as the game's sink takes them
    u64 packets = 0, frames = 0, samples = 0, errors = 0;
    double first_seconds = -1, last_seconds = -1, last_frame_seconds = 0;
    u64 digest = 0xCBF29CE484222325ull;
    u64 packet_bytes = 0;
    bool opened = false;
    std::string open_error;
    std::vector<std::string> error_texts;
};

struct Timers {
    double demux = 0, decode = 0, convert = 0, digest = 0;
};

std::string describe_layout(const AVChannelLayout& layout) {
    char text[128] = {};
    if (av_channel_layout_describe(&layout, text, sizeof text) < 0) return "unknown";
    return text;
}

void note_error(StreamStats& s, const std::string& text) {
    ++s.errors;
    if (s.error_texts.size() < 8) s.error_texts.push_back(text);
}

void note_time(StreamStats& s, double seconds) {
    if (s.first_seconds < 0) s.first_seconds = seconds;
    s.last_seconds = seconds;
}

void digest_video(StreamStats& s, const AVFrame& frame) {
    const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(frame.format));
    if (!desc) return;
    const int planes = av_pix_fmt_count_planes(static_cast<AVPixelFormat>(frame.format));
    for (int p = 0; p < planes; ++p) {
        const int row_bytes = av_image_get_linesize(static_cast<AVPixelFormat>(frame.format), frame.width, p);
        const int rows = (p == 1 || p == 2) ? AV_CEIL_RSHIFT(frame.height, desc->log2_chroma_h) : frame.height;
        for (int y = 0; y < rows; ++y) s.digest = digest_mix(s.digest, frame.data[p] + static_cast<size_t>(y) * frame.linesize[p], static_cast<size_t>(row_bytes));
    }
}

// One decoded audio frame: converted to interleaved 16-bit (swresample), counted and fingerprinted.
void convert_audio(StreamStats& s, const AVFrame* frame, Timers& timers, std::vector<u8>& scratch) {
    const int channels = s.codec->ch_layout.nb_channels;
    if (frame && frame->format != s.codec->sample_fmt) {  // the converter was made for the decoder's declared format
        note_error(s, std::format("audio frame format {} differs from the decoder's {}", frame->format, static_cast<int>(s.codec->sample_fmt)));
        return;
    }
    const int in_samples = frame ? frame->nb_samples : 0;
    const int capacity = swr_get_out_samples(s.swr.get(), in_samples);
    if (capacity <= 0) return;
    scratch.resize(static_cast<size_t>(capacity) * channels * sizeof(s16));
    uint8_t* out[1] = {scratch.data()};
    const auto t = Clock::now();
    const int produced = swr_convert(s.swr.get(), out, capacity, frame ? const_cast<const uint8_t**>(frame->extended_data) : nullptr, in_samples);
    timers.convert += seconds_since(t);
    if (produced < 0) {
        note_error(s, "swr_convert: " + av_error_text(produced));
        return;
    }
    s.samples += static_cast<u64>(produced);
    const auto d = Clock::now();
    s.digest = digest_mix(s.digest, scratch.data(), static_cast<size_t>(produced) * channels * sizeof(s16));
    timers.digest += seconds_since(d);
}

// Sends one packet (or null: end of stream) and drains the frames it makes.
void decode_packet(StreamStats& s, const AVStream& stream, const AVPacket* packet, Timers& timers, FramePtr& frame, std::vector<u8>& scratch) {
    auto t = Clock::now();
    int code = avcodec_send_packet(s.codec.get(), packet);
    timers.decode += seconds_since(t);
    if (code < 0 && code != AVERROR_EOF) {
        note_error(s, "avcodec_send_packet: " + av_error_text(code));
        return;
    }
    for (;;) {
        t = Clock::now();
        code = avcodec_receive_frame(s.codec.get(), frame.get());
        timers.decode += seconds_since(t);
        if (code == AVERROR(EAGAIN) || code == AVERROR_EOF) return;
        if (code < 0) {
            note_error(s, "avcodec_receive_frame: " + av_error_text(code));
            return;
        }
        const int64_t pts = frame->best_effort_timestamp != AV_NOPTS_VALUE ? frame->best_effort_timestamp : frame->pts;
        const double seconds = pts == AV_NOPTS_VALUE ? -1.0 : static_cast<double>(pts) * av_q2d(stream.time_base);
        if (s.type == AVMEDIA_TYPE_VIDEO) {
            ++s.frames;
            if (seconds >= 0) note_time(s, seconds);
            const auto d = Clock::now();
            digest_video(s, *frame);
            timers.digest += seconds_since(d);
        } else {
            if (seconds >= 0) note_time(s, seconds);
            s.last_frame_seconds = frame->sample_rate > 0 ? static_cast<double>(frame->nb_samples) / frame->sample_rate : 0.0;
            ++s.frames;
            convert_audio(s, frame.get(), timers, scratch);
        }
        av_frame_unref(frame.get());
    }
}

bool open_decoder(StreamStats& s, AVStream& stream, u32 threads) {
    const AVCodec* codec = avcodec_find_decoder(stream.codecpar->codec_id);
    if (!codec) {
        s.open_error = std::format("no decoder for codec id {} ({})", static_cast<int>(stream.codecpar->codec_id), avcodec_get_name(stream.codecpar->codec_id));
        return false;
    }
    s.codec.reset(avcodec_alloc_context3(codec));
    if (!s.codec) {
        s.open_error = "avcodec_alloc_context3 failed";
        return false;
    }
    int code = avcodec_parameters_to_context(s.codec.get(), stream.codecpar);
    if (code < 0) {
        s.open_error = "avcodec_parameters_to_context: " + av_error_text(code);
        return false;
    }
    s.codec->pkt_timebase = stream.time_base;
    s.codec->thread_count = static_cast<int>(threads);
    s.codec->thread_type = FF_THREAD_FRAME | FF_THREAD_SLICE;
    code = avcodec_open2(s.codec.get(), codec, nullptr);
    if (code < 0) {
        s.open_error = "avcodec_open2: " + av_error_text(code);
        return false;
    }
    if (s.type == AVMEDIA_TYPE_AUDIO) {
        SwrContext* swr = nullptr;
        AVChannelLayout layout = {};
        av_channel_layout_copy(&layout, &s.codec->ch_layout);
        code = swr_alloc_set_opts2(&swr, &layout, AV_SAMPLE_FMT_S16, s.codec->sample_rate, &s.codec->ch_layout, s.codec->sample_fmt, s.codec->sample_rate, 0, nullptr);
        av_channel_layout_uninit(&layout);
        s.swr.reset(swr);
        if (code < 0 || !swr || (code = swr_init(swr)) < 0) {
            s.open_error = "swresample: " + av_error_text(code);
            return false;
        }
    }
    s.opened = true;
    return true;
}

void write_stream(JsonWriter& json, const AVStream& stream, const StreamStats& s, AVFormatContext* format) {
    const AVCodecParameters& par = *stream.codecpar;
    json.begin_object().field("index", stream.index).field("type", av_get_media_type_string(par.codec_type) ? av_get_media_type_string(par.codec_type) : "unknown");
    json.field("codec", avcodec_get_name(par.codec_id)).field("bit_rate", static_cast<s64>(par.bit_rate));
    json.field("time_base", std::format("{}/{}", stream.time_base.num, stream.time_base.den));
    if (stream.duration != AV_NOPTS_VALUE) json.field("duration_seconds", static_cast<double>(stream.duration) * av_q2d(stream.time_base));
    if (const AVDictionaryEntry* language = av_dict_get(stream.metadata, "language", nullptr, 0)) json.field("language", language->value);
    if (par.codec_type == AVMEDIA_TYPE_VIDEO) {
        json.field("width", par.width).field("height", par.height);
        const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(par.format));
        json.field("pixel_format", desc ? desc->name : "unknown").field("bits_per_component", desc ? desc->comp[0].depth : 0);
        json.field("profile", par.profile).field("level", par.level);
        const AVRational rate = av_guess_frame_rate(format, const_cast<AVStream*>(&stream), nullptr);
        json.field("frame_rate", rate.den ? av_q2d(rate) : 0.0).field("frame_rate_ratio", std::format("{}/{}", rate.num, rate.den));
        json.field("sample_aspect_ratio", std::format("{}/{}", par.sample_aspect_ratio.num, par.sample_aspect_ratio.den));
        json.field("color_range", av_color_range_name(par.color_range) ? av_color_range_name(par.color_range) : "?").field("color_space", av_color_space_name(par.color_space) ? av_color_space_name(par.color_space) : "?");
        json.field("color_primaries", av_color_primaries_name(par.color_primaries) ? av_color_primaries_name(par.color_primaries) : "?");
        json.field("color_transfer", av_color_transfer_name(par.color_trc) ? av_color_transfer_name(par.color_trc) : "?");
    } else if (par.codec_type == AVMEDIA_TYPE_AUDIO) {
        json.field("sample_rate", par.sample_rate).field("channels", par.ch_layout.nb_channels).field("channel_layout", describe_layout(par.ch_layout));
        json.field("sample_format", av_get_sample_fmt_name(static_cast<AVSampleFormat>(par.format)) ? av_get_sample_fmt_name(static_cast<AVSampleFormat>(par.format)) : "unknown");
        json.field("initial_padding", par.initial_padding);
    }
    json.key("decoded").begin_object();
    json.field("opened", s.opened);
    if (!s.opened) json.field("open_error", s.open_error);
    json.field("packets", s.packets).field("packet_bytes", s.packet_bytes).field("frames", s.frames);
    if (par.codec_type == AVMEDIA_TYPE_AUDIO) {
        json.field("samples_per_channel", s.samples);
        if (par.sample_rate > 0) json.field("audio_seconds", static_cast<double>(s.samples) / par.sample_rate);
    }
    if (s.first_seconds >= 0) json.field("first_timestamp_seconds", s.first_seconds).field("last_timestamp_seconds", s.last_seconds);
    json.field("errors", s.errors);
    json.key("error_texts").begin_array();
    for (const std::string& t : s.error_texts) json.value(t);
    json.end_array();
    json.field("digest", std::format("{:016x}", s.digest));
    json.end_object().end_object();
}

}  // namespace

bool movie_probe(const fs::path& file, const MovieProbeOptions& options, JsonWriter& json) {
    const auto started = Clock::now();
    FileSource source(file);
    IoState io;
    io.source = &source;
    json.key("movie").begin_object();
    json.field("file", display(file)).field("file_bytes", source.size());
    json.key("ffmpeg").begin_object().field("version", av_version_info()).field("avcodec_license", avcodec_license()).field("avformat_license", avformat_license());
    json.field("swresample_license", swresample_license()).field("avutil_license", avutil_license()).field("configuration", avcodec_configuration()).end_object();

    AvioPtr avio;
    FormatPtr format;
    const int open_code = open_input(io, avio, format);
    bool ok = open_code >= 0;
    if (!ok) {
        json.field("open_error", av_error_text(open_code)).field("ok", false).end_object();
        return false;
    }
    json.key("container").begin_object().field("format", format->iformat->name).field("long_name", format->iformat->long_name ? format->iformat->long_name : "");
    if (format->duration != AV_NOPTS_VALUE) json.field("duration_seconds", static_cast<double>(format->duration) / AV_TIME_BASE);
    json.field("bit_rate", static_cast<s64>(format->bit_rate)).field("streams", format->nb_streams);
    if (const AVDictionaryEntry* title = av_dict_get(format->metadata, "encoder", nullptr, 0)) json.field("encoder", title->value);
    json.end_object();

    std::vector<StreamStats> stats(format->nb_streams);
    for (unsigned i = 0; i < format->nb_streams; ++i) {
        AVStream& stream = *format->streams[i];
        stats[i].type = stream.codecpar->codec_type;
        stream.discard = AVDISCARD_DEFAULT;
        if (stats[i].type == AVMEDIA_TYPE_VIDEO || stats[i].type == AVMEDIA_TYPE_AUDIO) {
            if (!open_decoder(stats[i], stream, std::max(options.threads, 1u))) ok = false;
        } else {
            stream.discard = AVDISCARD_ALL;
        }
    }

    Timers timers;
    PacketPtr packet(av_packet_alloc());
    FramePtr frame(av_frame_alloc());
    std::vector<u8> scratch;
    const auto loop_started = Clock::now();
    for (;;) {
        auto t = Clock::now();
        const int code = av_read_frame(format.get(), packet.get());
        timers.demux += seconds_since(t);
        if (code == AVERROR_EOF) break;
        if (code < 0) {
            ok = false;
            json.field("read_error", av_error_text(code));
            break;
        }
        StreamStats& s = stats[packet->stream_index];
        ++s.packets;
        s.packet_bytes += static_cast<u64>(packet->size);
        if (s.opened) decode_packet(s, *format->streams[packet->stream_index], packet.get(), timers, frame, scratch);
        av_packet_unref(packet.get());
    }
    for (unsigned i = 0; i < format->nb_streams; ++i) {  // end of stream: the frames the decoders still hold
        if (!stats[i].opened) continue;
        decode_packet(stats[i], *format->streams[i], nullptr, timers, frame, scratch);
        if (stats[i].type == AVMEDIA_TYPE_AUDIO) convert_audio(stats[i], nullptr, timers, scratch);  // swresample's tail
    }
    const double loop_seconds = seconds_since(loop_started);

    u64 video_frames = 0, total_errors = 0;
    double media_seconds = 0;
    bool every_stream_produced = true;
    for (unsigned i = 0; i < format->nb_streams; ++i) {
        const StreamStats& s = stats[i];
        if (s.type != AVMEDIA_TYPE_VIDEO && s.type != AVMEDIA_TYPE_AUDIO) continue;
        total_errors += s.errors;
        if (s.type == AVMEDIA_TYPE_VIDEO) video_frames += s.frames;
        if (s.frames == 0 || !s.opened) every_stream_produced = false;
        media_seconds = std::max(media_seconds, s.last_seconds >= 0 ? s.last_seconds + (s.type == AVMEDIA_TYPE_AUDIO ? s.last_frame_seconds : 0.0) : 0.0);
    }
    ok = ok && total_errors == 0 && every_stream_produced;

    json.key("streams").begin_array();
    for (unsigned i = 0; i < format->nb_streams; ++i) write_stream(json, *format->streams[i], stats[i], format.get());
    json.end_array();
    json.key("io").begin_object().field("avio_buffer_bytes", kIoBufferBytes).field("reads", io.reads).field("bytes_read", io.bytes).field("seeks", io.seeks).field("size_queries", io.size_queries).end_object();
    const double decode_only = timers.decode;
    json.key("decode").begin_object().field("threads", std::max(options.threads, 1u));
    json.field("video_frames", video_frames).field("media_seconds", media_seconds);
    json.field("loop_seconds", loop_seconds).field("demux_seconds", timers.demux).field("decode_seconds", decode_only).field("audio_convert_seconds", timers.convert).field("digest_seconds", timers.digest);
    json.field("decode_fps", decode_only > 0 ? static_cast<double>(video_frames) / decode_only : 0.0);
    json.field("realtime_factor", loop_seconds > 0 ? media_seconds / loop_seconds : 0.0);
    json.field("total_seconds", seconds_since(started)).end_object();
    const MemoryUse memory = memory_use();
    json.key("memory").begin_object().field("peak_private_bytes", memory.peak_private_bytes).field("peak_working_set_bytes", memory.peak_working_set).end_object();
    json.field("decode_errors", total_errors).field("ok", ok).end_object();
    return ok;
}

bool movie_selftest(const std::function<void(std::string_view, bool)>& check) {
    // The licence the vendored build declares: LGPL, never GPL, version 3 or nonfree.
    const std::string license = avcodec_license(), configuration = avcodec_configuration();
    check("movie: FFmpeg is the LGPL 2.1 or later build (no --enable-gpl, --enable-version3 or --enable-nonfree)",
          license.find("LGPL version 2.1") != std::string::npos && configuration.find("--enable-gpl") == std::string::npos && configuration.find("--enable-version3") == std::string::npos &&
              configuration.find("--enable-nonfree") == std::string::npos);
    check("movie: the three decoders and the Matroska demuxer are in, a protocol is not",
          avcodec_find_decoder(AV_CODEC_ID_VP9) && avcodec_find_decoder(AV_CODEC_ID_OPUS) && avcodec_find_decoder(AV_CODEC_ID_VORBIS) && av_find_input_format("matroska") && !avio_find_protocol_name("file:x"));

    // The AVIO source: reads, seeks from the start, the current position and the end, the size query, and a read at the end.
    std::vector<u8> bytes(100000);
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<u8>((i * 7 + (i >> 8)) & 0xFF);
    MemorySource source(bytes);
    IoState io;
    io.source = &source;
    uint8_t chunk[4096];
    bool reads_ok = io_read(&io, chunk, 4096) == 4096 && std::memcmp(chunk, bytes.data(), 4096) == 0 && io.position == 4096;
    reads_ok = reads_ok && io_seek(&io, 50000, SEEK_SET) == 50000 && io_read(&io, chunk, 100) == 100 && std::memcmp(chunk, bytes.data() + 50000, 100) == 0;
    reads_ok = reads_ok && io_seek(&io, -100, SEEK_CUR) == 50000 && io_seek(&io, -10, SEEK_END) == 99990 && io_read(&io, chunk, 4096) == 10 && std::memcmp(chunk, bytes.data() + 99990, 10) == 0;
    reads_ok = reads_ok && io_read(&io, chunk, 4096) == AVERROR_EOF && io_seek(&io, 0, AVSEEK_SIZE) == 100000 && io_seek(&io, -1, SEEK_SET) == AVERROR(EINVAL);
    check("movie: the AVIO source reads, seeks (set, current, end), answers the size query and ends with EOF", reads_ok && io.seeks == 3 && io.size_queries == 1);

    // Bytes that are not a WebM file are refused by name, through the same path.
    IoState garbage_io;
    MemorySource garbage(std::vector<u8>(5000, 0x5A));
    garbage_io.source = &garbage;
    AvioPtr avio;
    FormatPtr format;
    const int code = open_input(garbage_io, avio, format);
    check("movie: bytes that are not a Matroska file are refused (invalid data), not accepted and not a crash", code == AVERROR_INVALIDDATA && !format);
    return true;
}

#else  // no FFmpeg for this platform (third_party/ffmpeg is built for Windows only so far)

bool movie_probe(const fs::path&, const MovieProbeOptions&, JsonWriter& json) {
    json.key("movie").begin_object().field("ok", false).field("error", "FFmpeg is not built for this platform").end_object();
    return false;
}

bool movie_selftest(const std::function<void(std::string_view, bool)>&) { return false; }

#endif

}  // namespace ttyd
