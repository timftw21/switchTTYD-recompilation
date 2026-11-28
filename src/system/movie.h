#pragma once
// The movie player's decoding core (DESIGN.txt sections 3 and 9): FFmpeg 8.1.3 (third_party/ffmpeg: LGPL 2.1, static, libavformat, libavcodec, libavutil and libswresample only)
// demuxes the game's WebM files (Matroska container, VP9 video, Opus or Vorbis audio) and decodes them. The bytes never come from an FFmpeg protocol: every read and seek goes through a
// custom AVIOContext over a source of our own, so that the same code serves a file of the extracted RomFS and, later, the bytes the guest hands to movie::Extractor.
//
// M5a has the probe only (`ttyd-tool movie --probe <romfs path>`, hidden): it opens one file through that AVIOContext, decodes every packet of every stream and reports the streams, the
// frame and sample counts, the decode time and the peak memory. Decoded pictures and sound are never printed or saved. The movie:: bindings come with M5b.

#include <functional>
#include <string_view>

#include "common/file.h"
#include "common/json.h"

namespace ttyd {

struct MovieProbeOptions {
    u32 threads = 3;  // the decoder's threads (frame and slice threading); 1 decodes on the calling thread
};

// Opens `file` through the custom AVIOContext, decodes everything and writes a "movie" object (the file, FFmpeg's version and licence, the container, the streams, the I/O counts,
// the decode times and the peak memory) into `json`, which must be inside an open object. Returns whether every packet decoded without an error and every stream produced output.
bool movie_probe(const fs::path& file, const MovieProbeOptions& options, JsonWriter& json);

// The self-test of the probe's pieces that need no game file (the AVIO source's reads and seeks, a rejected non-WebM file); false when FFmpeg is not built in.
bool movie_selftest(const std::function<void(std::string_view, bool)>& check);

}  // namespace ttyd
