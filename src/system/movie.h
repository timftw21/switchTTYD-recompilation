#pragma once
// The movie player's decoding core (DESIGN.txt sections 3 and 9): FFmpeg 8.1.3 (third_party/ffmpeg: LGPL 2.1, static, libavformat, libavcodec, libavutil and libswresample only)
// demuxes the game's WebM files (Matroska container, VP9 video, Opus or Vorbis audio) and decodes them. The bytes never come from an FFmpeg protocol: every read and seek goes through a
// custom AVIOContext over a source of our own, so that the same code serves a file of the extracted RomFS and, later, the bytes the guest hands to movie::Extractor.
//
// M5a has the probe only (`ttyd-tool movie --probe <romfs path>`, hidden): it opens one file through that AVIOContext, decodes every packet of every stream and reports the streams, the
// frame and sample counts, the decode time and the peak memory. Decoded pictures and sound are never printed or saved. The movie:: bindings come with M5b.

#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/file.h"
#include "common/json.h"

namespace ttyd {

bool movie_picture_due(u64 renderer, s64 pts_us);
// Whether the game took a decoded video picture in the last quarter of a second (any thread): a movie is showing, 16:9 content that the aspect-ratio enhancement keeps in black bars at 21:9.
bool movie_video_showing();

struct MovieProbeOptions {
    u32 threads = 3;  // the decoder's threads (frame and slice threading); 1 decodes on the calling thread
};

// Opens `file` through the custom AVIOContext, decodes everything and writes a "movie" object (the file, FFmpeg's version and licence, the container, the streams, the I/O counts,
// the decode times and the peak memory) into `json`, which must be inside an open object. Returns whether every packet decoded without an error and every stream produced output.
bool movie_probe(const fs::path& file, const MovieProbeOptions& options, JsonWriter& json);

// The self-test of the probe's pieces that need no game file (the AVIO source's reads and seeks, a rejected non-WebM file); false when FFmpeg is not built in.
bool movie_selftest(const std::function<void(std::string_view, bool)>& check);
// The Buffer and MediaData members called on stack objects, as the guest calls them (src/system/bind_movie.cpp).
void movie_bind_selftest(const std::function<void(std::string_view, bool)>& check);

// ---- the player's two halves (M5b; src/system/bind_movie.cpp puts them behind movie::Extractor and movie::Decoder) -------------------------------------------------------------

// One track of a container as the game's extractor reports it.
struct MovieTrack {
    bool video = false;
    std::string mime;  // "video/x-vnd.on2.vp9", "audio/vorbis", "audio/opus", or "" for a codec the player does not name
    int codec_id = 0;  // FFmpeg's AVCodecID
    s32 width = 0, height = 0, frame_rate = 0, bit_rate = 0, sample_rate = 0, channels = 0;
    std::vector<u8> extradata;  // the codec's own header bytes (Vorbis: the three headers, Xiph-laced)
};

// A demuxer over a byte range of memory that the caller keeps alive (the file the game loaded). Not thread-safe: the caller serialises.
class MovieExtractor {
public:
    MovieExtractor();
    ~MovieExtractor();
    MovieExtractor(const MovieExtractor&) = delete;
    MovieExtractor& operator=(const MovieExtractor&) = delete;

    bool open(const u8* data, u64 size, std::string& error);  // Matroska/WebM
    int track_count() const;
    const MovieTrack& track(int index) const;
    bool select_track(int index, bool selected);
    // The current sample (the next one of a selected track, in file order): false at the end of the data.
    bool sample_track(u64& track);
    bool sample_time_us(s64& us);
    // Copies the current sample to out; `size` is its length even when it does not fit (nothing is copied then and false is returned).
    bool read_sample(u8* out, u64 capacity, u64& size);
    void advance();
    bool seek_us(s64 us);
    int read_error() const;
    u64 packets_read() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct MovieFrame {
    s64 pts_us = 0;
    u32 flags = 0;  // 4: end of stream (then data is empty)
    std::vector<u8> data;
};

// A decoder for one track: VP9 to NV12 (width x height bytes of Y, then width x height / 2 of interleaved U and V, rows tightly packed) or Opus and Vorbis to interleaved 16-bit samples
// in chunks of at most `max_chunk_bytes`. Decoding happens on the calling thread (with FFmpeg's own threads for VP9, at most `threads`). Not thread-safe.
class MovieDecoder {
public:
    explicit MovieDecoder(bool video);
    ~MovieDecoder();
    MovieDecoder(const MovieDecoder&) = delete;
    MovieDecoder& operator=(const MovieDecoder&) = delete;

    bool open(const MovieTrack& track, u32 threads, u32 max_chunk_bytes, std::string& error);
    // One packet (end_of_stream: no packet, drain everything and end with a frame flagged 4). Frames go to `out` in presentation order.
    bool decode(const u8* data, u64 size, s64 pts_us, bool end_of_stream, std::vector<MovieFrame>& out, std::string& error);
    void flush();
    s32 width() const;
    s32 height() const;
    s32 sample_rate() const;
    s32 channels() const;
    double decode_seconds() const;  // wall time inside the codec calls
    u64 packets() const;
    u64 frames() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ttyd
