cmake_minimum_required(VERSION 3.30)
project(ttyd_recompilation LANGUAGES C CXX)

# Toolchain policy (DESIGN.txt section 2): the latest stable Clang/LLVM, C++23.
set(TTYD_MIN_CLANG 23)
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR CMAKE_CXX_COMPILER_VERSION VERSION_LESS ${TTYD_MIN_CLANG})
    message(FATAL_ERROR "Clang/LLVM ${TTYD_MIN_CLANG} or newer is required; found ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}.")
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    # clang-cl
    add_compile_options(/utf-8 /clang:-march=x86-64-v3)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
    set(TTYD_WARNINGS /W4)
    set(TTYD_THIRD_PARTY_WARNINGS /W0)
else()
    add_compile_options(-march=x86-64-v3)
    set(TTYD_WARNINGS -Wall -Wextra)
    set(TTYD_THIRD_PARTY_WARNINGS -w)
endif()

# zstd 1.5.7, decompression only (third_party/zstd/VERSION.txt), for ttyd-tool's asset work.
file(GLOB TTYD_ZSTD_SOURCES third_party/zstd/lib/common/*.c third_party/zstd/lib/decompress/*.c)
add_library(zstd_decompress STATIC ${TTYD_ZSTD_SOURCES})
target_include_directories(zstd_decompress PUBLIC third_party/zstd/lib)
target_compile_definitions(zstd_decompress PRIVATE ZSTD_DISABLE_ASM=1 ZSTD_LEGACY_SUPPORT=0)
target_compile_options(zstd_decompress PRIVATE ${TTYD_THIRD_PARTY_WARNINGS})

# Shared core: everything both executables use.
add_library(ttyd_core STATIC
    src/common/aes.cpp
    src/common/bytes.cpp
    src/common/cpu.cpp
    src/common/file.cpp
    src/common/json.cpp
    src/common/memory.cpp
    src/common/sha256.cpp
    src/install/assets.cpp
    src/install/install.cpp
    src/install/keys.cpp
    src/install/metadata.cpp
    src/install/nca.cpp
    src/install/pfs0.cpp
    src/install/romfs.cpp
    src/install/storage.cpp
    src/recompiler/a64.cpp
    src/recompiler/accounting.cpp
    src/recompiler/analysis.cpp
    src/recompiler/analysis_report.cpp
    src/recompiler/a64_selftest.cpp
    src/recompiler/a64_simd.cpp
    src/recompiler/a64_text.cpp
    src/recompiler/branch.cpp
    src/recompiler/census.cpp
    src/recompiler/constflow.cpp
    src/recompiler/decode_check.cpp
    src/recompiler/disasm.cpp
    src/recompiler/discover.cpp
    src/recompiler/hints.cpp
    src/recompiler/inspect.cpp
    src/recompiler/link.cpp
    src/recompiler/lz4.cpp
    src/recompiler/nso.cpp
    src/recompiler/plt.cpp
    src/recompiler/recompile.cpp
)
target_include_directories(ttyd_core PUBLIC src)
target_compile_options(ttyd_core PRIVATE ${TTYD_WARNINGS})
target_link_libraries(ttyd_core PRIVATE zstd_decompress)
if(NOT WIN32)
    target_link_libraries(ttyd_core PUBLIC ${CMAKE_DL_LIBS} pthread)
endif()

# ttyd-tool: install, recompilation and diagnostics (DESIGN.txt sections 8 and 9).
add_executable(ttyd-tool src/tool.cpp)
target_link_libraries(ttyd-tool PRIVATE ttyd_core)
target_compile_options(ttyd-tool PRIVATE ${TTYD_WARNINGS})
