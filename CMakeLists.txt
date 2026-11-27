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
    src/cpu/arena.cpp
    src/cpu/dispatch.cpp
    src/cpu/runtime.cpp
    src/cpu/runtime_crypto.cpp
    src/cpu/runtime_fp.cpp
    src/cpu/stop.cpp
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
    src/recompiler/emit_fp.cpp
    src/recompiler/emit_function.cpp
    src/recompiler/emit_int.cpp
    src/recompiler/emit_program.cpp
    src/recompiler/emit_tests.cpp
    src/recompiler/hints.cpp
    src/recompiler/inspect.cpp
    src/recompiler/link.cpp
    src/recompiler/lz4.cpp
    src/recompiler/nso.cpp
    src/recompiler/plt.cpp
    src/graphics/bnsh.cpp
    src/graphics/capture.cpp
    src/graphics/maxwell_decode.cpp
    src/graphics/nvn_checks.cpp
    src/graphics/nvn_command_defs.cpp
    src/graphics/nvn_commands.cpp
    src/graphics/nvn_core.cpp
    src/graphics/nvn_device.cpp
    src/graphics/nvn_memory.cpp
    src/graphics/nvn_names.cpp
    src/graphics/nvn_proc_table.cpp
    src/graphics/nvn_program.cpp
    src/graphics/nvn_queue.cpp
    src/graphics/nvn_state.cpp
    src/graphics/nvn_texture.cpp
    src/graphics/nvn_window.cpp
    src/graphics/shader_census.cpp
    src/recompiler/recompile.cpp
    src/system/audio_checks.cpp
    src/system/bindings.cpp
    src/system/bind_account.cpp
    src/system/bind_aoc.cpp
    src/system/bind_audio.cpp
    src/system/bind_csrng.cpp
    src/system/bind_err.cpp
    src/system/bind_fs.cpp
    src/system/bind_hid.cpp
    src/system/bind_lm.cpp
    src/system/bind_movie.cpp
    src/system/bind_nv.cpp
    src/system/bind_oe.cpp
    src/system/bind_pctl.cpp
    src/system/bind_settings.cpp
    src/system/bind_time.cpp
    src/system/bind_vi.cpp
    src/system/boot_plan.cpp
    src/system/host.cpp
    src/system/kernel.cpp
    src/system/log.cpp
    src/system/memory.cpp
    src/system/platform_config.cpp
    src/system/selftest.cpp
    src/system/sync.cpp
    src/system/threads.cpp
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
if(WIN32)
    # The guest arena sits at a fixed address (src/cpu/layout.h). High-entropy ASLR scatters stacks and heaps
    # across the first terabyte and collides with it in about one launch in three; without it they stay low.
    target_link_options(ttyd-tool PRIVATE /HIGHENTROPYVA:NO)
endif()

# The generated guest code (DESIGN.txt section 2): ttyd-tool recompile --stage generate writes the shards, the
# dispatch tables and the binding stubs to data/local/generated/ and lists them in sources.cmake. Without that file
# ttyd-tool still builds (without guest code), so generation can bootstrap.
set(TTYD_GUEST_SOURCES_FILE "${CMAKE_SOURCE_DIR}/data/local/generated/sources.cmake")
# The CPU checks (cpu --smoke, --unicorn, --unicorn-functions). Unicorn itself is never linked: src/cpu/unicorn_oracle.cpp
# loads data/local/unicorn/unicorn.dll at run time (third_party/unicorn/build.cmd builds it).
target_sources(ttyd-tool PRIVATE src/cpu/cpu_command.cpp src/cpu/cpu_cases.cpp src/cpu/cpu_function_checks.cpp
    src/cpu/cpu_insn_checks.cpp src/cpu/unicorn_oracle.cpp
    src/system/boot.cpp)

# Generated code is built with plain host memory accesses and exact arithmetic: wrapping signed overflow, no type-based
# aliasing, no contraction of a*b+c into a fused multiply-add (FMADD is explicit), no errno from math builtins, no
# exceptions or RTTI. The warnings switched off are the ones generated straight-line code triggers by design: locals
# loaded for a register that a path never reads, and set but not read.
function(ttyd_generated_code_options target)
    target_include_directories(${target} PRIVATE src)
    if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        target_compile_options(${target} PRIVATE /EHs- /EHc- /GR- /clang:-fwrapv /clang:-fno-strict-aliasing /clang:-fno-math-errno
            /clang:-ffp-contract=off ${TTYD_WARNINGS})
    else()
        target_compile_options(${target} PRIVATE -fno-exceptions -fno-rtti -fwrapv -fno-strict-aliasing -fno-math-errno
            -ffp-contract=off ${TTYD_WARNINGS})
    endif()
    target_compile_options(${target} PRIVATE -Wno-unused-variable -Wno-unused-but-set-variable)
endfunction()

if(EXISTS "${TTYD_GUEST_SOURCES_FILE}")
    include("${TTYD_GUEST_SOURCES_FILE}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${TTYD_GUEST_SOURCES_FILE}")
    add_library(ttyd_guest STATIC ${TTYD_GUEST_SOURCES})
    target_precompile_headers(ttyd_guest PRIVATE src/cpu/guest.h)
    ttyd_generated_code_options(ttyd_guest)
    target_link_libraries(ttyd-tool PRIVATE ttyd_guest)
    target_compile_definitions(ttyd-tool PRIVATE TTYD_HAVE_GUEST=1)
endif()

# The CPU test functions (ttyd-tool recompile --stage tests writes them to data/local/generated_tests/): one function
# per chosen instruction encoding, built like the guest code and linked into ttyd-tool only. Without the sources.cmake
# ttyd-tool still builds (without them), so generation can bootstrap.
set(TTYD_TEST_SOURCES_FILE "${CMAKE_SOURCE_DIR}/data/local/generated_tests/sources.cmake")
if(EXISTS "${TTYD_TEST_SOURCES_FILE}" AND EXISTS "${TTYD_GUEST_SOURCES_FILE}")
    include("${TTYD_TEST_SOURCES_FILE}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${TTYD_TEST_SOURCES_FILE}")
    add_library(ttyd_guest_tests STATIC ${TTYD_TEST_SOURCES})
    target_precompile_headers(ttyd_guest_tests REUSE_FROM ttyd_guest)
    ttyd_generated_code_options(ttyd_guest_tests)
    target_link_libraries(ttyd-tool PRIVATE ttyd_guest_tests)
    target_compile_definitions(ttyd-tool PRIVATE TTYD_HAVE_GUEST_TESTS=1)
endif()
