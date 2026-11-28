#!/bin/sh
# The configure line and the build of FFmpeg 8.1.3 (third_party/ffmpeg/build.cmd runs this under the msys2 shell that vcpkg keeps, with the MSVC environment and clang-cl,
# lld-link, llvm-lib, llvm-nm and nasm on PATH). Usage: build.sh <work dir as a Windows path>; it expects <work>/src (the extracted tarball) and writes <work>/build and <work>/install.
set -e
# ar-lib (automake's wrapper, in the msys2 tree) turns the archiver call of the makefiles (ar rc out objs) into llvm-lib's: configure only knows Microsoft's lib.exe by its banner.
PATH=/usr/share/automake-1.17:$PATH
work=$(cygpath -u "$1")
jobs=3
rm -rf "$work/build" "$work/install"
mkdir -p "$work/build" "$work/install"
cd "$work/build"
# LGPL 2.1 or later only: no --enable-gpl, --enable-version3 or --enable-nonfree. Nothing is built that the movie player does not use: the container is Matroska/WebM, the video VP9, the
# audio Opus or Vorbis, and the bytes come from a custom AVIOContext, so there are no protocols and no network. swscale is left out (the player converts the planes itself).
# --enable-w32threads: VP9 decodes in frame and tile threads. nasm: the VP9 and Opus assembly (runtime CPU detection chooses the instruction set). -MD: the dynamic C runtime, which
# is what the project's own CMake build (Release, clang-cl) uses; clang-cl's default (-MT) would not link with it.
../src/configure \
    --prefix="$work/install" \
    --toolchain=msvc --arch=x86_64 --target-os=win32 \
    --cc=clang-cl --host-cc=clang-cl --cxx=clang-cl --ld=lld-link --nm=llvm-nm --windres=rc.exe --ar="ar-lib llvm-lib" --ranlib=: \
    --disable-everything --disable-programs --disable-doc --disable-network --disable-autodetect --disable-debug \
    --enable-static --disable-shared \
    --disable-avdevice --disable-avfilter --disable-swscale \
    --enable-avcodec --enable-avformat --enable-avutil --enable-swresample \
    --enable-w32threads --extra-cflags=-MD \
    --enable-decoder=vp9 --enable-decoder=opus --enable-decoder=vorbis \
    --enable-demuxer=matroska \
    --enable-parser=vp9 --enable-parser=opus --enable-parser=vorbis
echo "=== CONFIGURED ==="
make -j"$jobs"
echo "=== BUILT ==="
make install
echo "=== INSTALLED ==="
