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
# All translation units use headers. Skip the C++ module scan before each compile.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    # clang-cl
    add_compile_options(/utf-8 /clang:-march=x86-64-v3)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
    set(TTYD_WARNINGS /W4)
    set(TTYD_THIRD_PARTY_WARNINGS /W0)
    set(TTYD_VULKAN_STRUCT_WARNINGS /clang:-Wno-missing-field-initializers)
else()
    add_compile_options(-march=x86-64-v3)
    set(TTYD_WARNINGS -Wall -Wextra)
    set(TTYD_THIRD_PARTY_WARNINGS -w)
    set(TTYD_VULKAN_STRUCT_WARNINGS -Wno-missing-field-initializers)
endif()

# Debug info for the host side only (D1 item 6): a crash or a stack in the run's forensics can be symbolized (README.md, "Symbolizing a stack"). The runtime, the translator, the
# system layer and the two executables' own sources (ttyd_core, ttyd-tool, ttyd) are compiled with CodeView debug info in their objects (/Z7, with type hashes for a fast link) and
# the executables link a PDB. The generated guest code (ttyd_guest, ttyd_guest_tests), the third-party libraries and the
# vendored sources get none: their symbols are in the PDB as names only, as the linker finds them. TTYD_DEBUG_INFO=OFF (cmake -DTTYD_DEBUG_INFO=OFF) turns it off.
option(TTYD_DEBUG_INFO "debug info (CodeView and a PDB) for the host-side objects" ON)
set(TTYD_HOST_DEBUG "")
set(TTYD_HOST_DEBUG_LINK "")
if(TTYD_DEBUG_INFO AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set(TTYD_HOST_DEBUG /Z7 /clang:-gcodeview-ghash)
    set(TTYD_HOST_DEBUG_LINK /DEBUG:FULL)
endif()

# zstd 1.5.7, decompression only (third_party/zstd/VERSION.txt), for game assets.
file(GLOB TTYD_ZSTD_SOURCES third_party/zstd/lib/common/*.c third_party/zstd/lib/decompress/*.c)
add_library(zstd_decompress STATIC ${TTYD_ZSTD_SOURCES})
target_include_directories(zstd_decompress PUBLIC third_party/zstd/lib)
target_compile_definitions(zstd_decompress PRIVATE ZSTD_DISABLE_ASM=1 ZSTD_LEGACY_SUPPORT=0)
target_compile_options(zstd_decompress PRIVATE ${TTYD_THIRD_PARTY_WARNINGS})

# Streaming DEFLATE for the capture writer. Only the PNG encoder uses this header.
add_library(capture_deflate STATIC third_party/miniz/miniz.c)
target_compile_definitions(capture_deflate PRIVATE MINIZ_NO_ARCHIVE_APIS MINIZ_NO_INFLATE_APIS MINIZ_NO_ZLIB_COMPATIBLE_NAMES)
target_compile_options(capture_deflate PRIVATE ${TTYD_THIRD_PARTY_WARNINGS})
set_property(SOURCE src/graphics/vk_png.cpp APPEND PROPERTY INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/third_party/miniz")

# FFmpeg 8.1.3 (third_party/ffmpeg/VERSION.txt): LGPL 2.1 static libraries for the movie player, linked into the core because headless runs play movies too. Only libavformat, libavcodec,
# libavutil and libswresample, built by third_party/ffmpeg/build.cmd with the dynamic C runtime; the system libraries are what those libraries import. Windows only so far (Linux waits).
if(WIN32)
    set(TTYD_FFMPEG_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ffmpeg")
    add_library(ffmpeg INTERFACE)
    target_include_directories(ffmpeg SYSTEM INTERFACE "${TTYD_FFMPEG_DIR}/include")
    target_link_libraries(ffmpeg INTERFACE
        "${TTYD_FFMPEG_DIR}/lib/avformat.lib" "${TTYD_FFMPEG_DIR}/lib/avcodec.lib" "${TTYD_FFMPEG_DIR}/lib/swresample.lib" "${TTYD_FFMPEG_DIR}/lib/avutil.lib"
        bcrypt ole32 user32)
    target_compile_definitions(ffmpeg INTERFACE TTYD_HAVE_FFMPEG=1)
endif()

# Vulkan (DESIGN.txt section 4). volk loads the Vulkan loader at run time (VK_NO_PROTOTYPES everywhere, so nothing links vulkan-1); VMA is
# header only, its implementation is src/graphics/vk_vma.cpp; stb_image and stb_image_write (src/graphics/vk_png.cpp) write and read the
# screenshots. The runtime's own compute shaders (src/graphics/shaders/*.comp) are GLSL compiled to SPIR-V at build time by the Vulkan SDK's
# glslc and embedded as C arrays.
add_library(volk STATIC third_party/volk/volk.c)
target_include_directories(volk SYSTEM PUBLIC third_party/volk third_party/vulkan/include)
target_compile_definitions(volk PUBLIC VK_NO_PROTOTYPES)
target_compile_options(volk PRIVATE ${TTYD_THIRD_PARTY_WARNINGS})

if(DEFINED ENV{VULKAN_SDK})
    find_program(TTYD_GLSLC glslc HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin" NO_DEFAULT_PATH)
endif()
if(NOT TTYD_GLSLC)
    message(FATAL_ERROR "glslc was not found. Install the Vulkan SDK (1.4 or newer) and set VULKAN_SDK (its Bin folder holds glslc): ttyd compiles its compute shaders with it at build time.")
endif()
set(TTYD_SHADER_DIR "${CMAKE_BINARY_DIR}/generated/shaders")
file(GLOB TTYD_COMPUTE_SHADERS CONFIGURE_DEPENDS src/graphics/shaders/*.comp)
# Shared code the shaders include (*.glsl), and SMAA's reference implementation, which the SMAA passes include as it is (third_party/smaa, src/graphics/vk_smaa.h).
file(GLOB TTYD_SHADER_INCLUDES CONFIGURE_DEPENDS src/graphics/shaders/*.glsl)
function(ttyd_compile_shader shader shader_name)
    set(shader_out "${TTYD_SHADER_DIR}/${shader_name}.spv.inc")
    add_custom_command(OUTPUT "${shader_out}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${TTYD_SHADER_DIR}"
        COMMAND "${TTYD_GLSLC}" --target-env=vulkan1.3 -O -I "${CMAKE_SOURCE_DIR}/src/graphics/shaders" -I "${CMAKE_SOURCE_DIR}/third_party/smaa" ${ARGN} -mfmt=c -o "${shader_out}" "${shader}"
        DEPENDS "${shader}" ${TTYD_SHADER_INCLUDES} "${CMAKE_SOURCE_DIR}/third_party/smaa/SMAA.hlsl"
        COMMENT "glslc ${shader_name}"
        VERBATIM)
    set(TTYD_SHADER_HEADERS ${TTYD_SHADER_HEADERS} "${shader_out}" PARENT_SCOPE)
endfunction()
set(TTYD_SHADER_HEADERS "")
foreach(shader ${TTYD_COMPUTE_SHADERS})
    get_filename_component(shader_name "${shader}" NAME)
    ttyd_compile_shader("${shader}" "${shader_name}")
endforeach()
ttyd_compile_shader("${CMAKE_SOURCE_DIR}/src/graphics/shaders/clear.vert" clear.vert)
foreach(aspects 1 2)
    foreach(to_ms 0 1)
        ttyd_compile_shader("${CMAKE_SOURCE_DIR}/src/graphics/shaders/depth_grid.frag" "depth_grid_${aspects}_${to_ms}.frag" "-DASPECTS=${aspects}" "-DTO_MS=${to_ms}")
    endforeach()
endforeach()
foreach(type vec4 ivec4 uvec4)
    ttyd_compile_shader("${CMAKE_SOURCE_DIR}/src/graphics/shaders/clear.frag" "clear_${type}.frag" "-DCLEAR_TYPE=${type}")
endforeach()
add_custom_target(ttyd_shaders DEPENDS ${TTYD_SHADER_HEADERS})

# Shared core: everything both executables use.
add_library(ttyd_core STATIC
    src/common/aes.cpp
    src/common/bytes.cpp
    src/common/cpu.cpp
    src/common/file.cpp
    src/common/json.cpp
    src/common/json_read.cpp
    src/audio/audio_ring.cpp
    src/diagnostics/capture_tool.cpp
    src/diagnostics/compare.cpp
    src/diagnostics/crash_ring.cpp
    src/diagnostics/perf.cpp
    src/common/memory.cpp
    src/common/sha256.cpp
    src/cpu/arena.cpp
    src/cpu/dispatch.cpp
    src/cpu/dispatch_selftest.cpp
    src/cpu/patch_points.cpp
    src/cpu/report_watchdog.cpp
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
    src/recompiler/exlaunch.cpp
    src/recompiler/plt.cpp
    src/graphics/astc_reference.cpp
    src/graphics/bnsh.cpp
    src/graphics/capture.cpp
    src/graphics/frame_rate.cpp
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
    src/graphics/shader_alu_check.cpp
    src/graphics/shader_check_enc.cpp
    src/graphics/shader_check_flow.cpp
    src/graphics/shader_check_gpu.cpp
    src/graphics/shader_check_mem.cpp
    src/graphics/shader_check_tex.cpp
    src/graphics/shader_translate_mem.cpp
    src/graphics/shader_translate_tex.cpp
    src/graphics/shader_census.cpp
    src/graphics/shader_create.cpp
    src/graphics/shader_record.cpp
    src/graphics/shader_tool.cpp
    src/graphics/shader_translate.cpp
    src/graphics/shader_translate_alu.cpp
    src/graphics/shader_translate_flow.cpp
    src/graphics/shader_translate_tess.cpp
    src/graphics/shader_usage.cpp
    src/graphics/spirv_builder.cpp
    src/graphics/spirv_tools.cpp
    src/graphics/texel.cpp
    src/graphics/vk_checks.cpp
    src/graphics/vk_device.cpp
    src/graphics/vk_diag.cpp
    src/graphics/vk_draw.cpp
    src/graphics/vk_interpolate.cpp
    src/graphics/vk_dump.cpp
    src/graphics/vk_framecap.cpp
    src/graphics/vk_gpu_timing.cpp
    src/graphics/vk_lifetime.cpp
    src/graphics/vk_png.cpp
    src/graphics/vk_queue.cpp
    src/graphics/vk_recorder.cpp
    src/graphics/vk_smaa.cpp
    src/graphics/vk_resources.cpp
    src/graphics/vk_shaders.cpp
    src/graphics/vk_survey.cpp
    src/graphics/vk_texture.cpp
    src/graphics/vk_vma.cpp
    src/recompiler/recompile.cpp
    src/system/aspect_ratio.cpp
    src/system/audio_checks.cpp
    src/system/bindings.cpp
    src/system/bind_account.cpp
    src/system/bind_aoc.cpp
    src/system/bind_audio.cpp
    src/system/bind_csrng.cpp
    src/system/bind_fiber.cpp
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
    src/system/boot.cpp
    src/system/boot_plan.cpp
    src/system/host.cpp
    src/system/input.cpp
    src/system/kernel.cpp
    src/system/log.cpp
    src/system/memory.cpp
    src/system/movie.cpp
    src/system/platform_config.cpp
    src/system/opening_skip.cpp
    src/system/save_tree.cpp
    src/system/selftest.cpp
    src/system/settings.cpp
    src/system/mods.cpp
    src/system/exlaunch.cpp
    src/system/text_speed.cpp
    src/system/faster_loading.cpp
    src/system/sync.cpp
    src/system/threads.cpp
)
target_include_directories(ttyd_core PUBLIC src "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_include_directories(ttyd_core SYSTEM PUBLIC third_party/vma third_party/stb third_party/spirv)
target_include_directories(ttyd_core SYSTEM PRIVATE third_party/smaa)  # AreaTex.h and SearchTex.h (src/graphics/vk_smaa.cpp)
target_include_directories(ttyd_core PRIVATE "${TTYD_SHADER_DIR}")
target_compile_definitions(ttyd_core PUBLIC VMA_STATIC_VULKAN_FUNCTIONS=0 VMA_DYNAMIC_VULKAN_FUNCTIONS=1)
target_compile_options(ttyd_core PRIVATE ${TTYD_WARNINGS} ${TTYD_HOST_DEBUG})
# Only standard headers go into the shared host PCH.
target_precompile_headers(ttyd_core PRIVATE
    <algorithm> <array> <atomic> <chrono> <filesystem> <format> <functional> <map> <memory>
    <mutex> <print> <set> <span> <string> <thread> <unordered_map> <vector>)
target_link_libraries(ttyd_core PRIVATE zstd_decompress capture_deflate)
if(TARGET ffmpeg)
    target_link_libraries(ttyd_core PUBLIC ffmpeg)
endif()
target_link_libraries(ttyd_core PUBLIC volk)
add_dependencies(ttyd_core ttyd_shaders)
# The library code of other people's headers (VMA's implementation, stb) is built without our warnings.
set_source_files_properties(src/graphics/vk_vma.cpp src/graphics/vk_png.cpp PROPERTIES COMPILE_OPTIONS "${TTYD_THIRD_PARTY_WARNINGS}")
# Vulkan's C structs are written VkFoo info{VK_STRUCTURE_TYPE_FOO}: the rest zero, as the API intends; the files that fill them do not warn about it.
set_source_files_properties(src/graphics/vk_checks.cpp src/graphics/vk_device.cpp src/graphics/vk_queue.cpp src/graphics/vk_resources.cpp src/graphics/vk_texture.cpp
                            src/graphics/vk_smaa.cpp src/graphics/vk_draw.cpp src/graphics/vk_dump.cpp src/graphics/vk_framecap.cpp src/graphics/vk_gpu_timing.cpp src/diagnostics/perf.cpp src/graphics/vk_diag.cpp src/graphics/vk_lifetime.cpp src/graphics/vk_shaders.cpp src/graphics/shader_create.cpp src/graphics/shader_alu_check.cpp src/graphics/shader_check_gpu.cpp
                            src/graphics/shader_check_enc.cpp src/graphics/shader_check_flow.cpp src/graphics/shader_check_mem.cpp src/graphics/shader_check_tex.cpp
                            PROPERTIES COMPILE_OPTIONS "${TTYD_VULKAN_STRUCT_WARNINGS}")
if(NOT WIN32)
    target_link_libraries(ttyd_core PUBLIC ${CMAKE_DL_LIBS} pthread)
endif()

# ttyd-tool: install, recompilation and diagnostics (DESIGN.txt sections 8 and 9).
add_executable(ttyd-tool src/tool.cpp)
target_link_libraries(ttyd-tool PRIVATE ttyd_core)
target_compile_options(ttyd-tool PRIVATE ${TTYD_WARNINGS} ${TTYD_HOST_DEBUG})
if(WIN32)
    # The guest arena sits at a fixed address (src/cpu/layout.h). High-entropy ASLR scatters stacks and heaps
    # across the first terabyte and collides with it in about one launch in three; without it they stay low.
    target_link_options(ttyd-tool PRIVATE /HIGHENTROPYVA:NO ${TTYD_HOST_DEBUG_LINK})
endif()

# ttyd: the game with its settings (DESIGN.txt sections 8 and 9). SDL3 (third_party/sdl3: headers, import library, DLL) and Dear ImGui (third_party/imgui: core, SDL3 and Vulkan backends,
# the Vulkan one through volk) are linked here and nowhere else, so that ttyd-tool stays headless and free of SDL. Windows only for now: Linux takes SDL3 from the system later.
if(WIN32)
    add_library(imgui STATIC
        third_party/imgui/imgui.cpp
        third_party/imgui/imgui_draw.cpp
        third_party/imgui/imgui_tables.cpp
        third_party/imgui/imgui_widgets.cpp
        third_party/imgui/backends/imgui_impl_sdl3.cpp
        third_party/imgui/backends/imgui_impl_vulkan.cpp)
    target_include_directories(imgui SYSTEM PUBLIC third_party/imgui third_party/imgui/backends third_party/sdl3/include)
    target_link_libraries(imgui PUBLIC volk)
    target_compile_definitions(imgui PRIVATE IMGUI_IMPL_VULKAN_USE_VOLK)
    target_compile_options(imgui PRIVATE ${TTYD_THIRD_PARTY_WARNINGS})
    # The play executable carries the same start of the game as ttyd-tool run (src/system/boot.cpp and the generated code, linked below) with a window around it (src/ui).
    add_executable(ttyd src/play.cpp src/ui/audio_game_test.cpp src/ui/audio_output.cpp src/ui/audio_selftest.cpp src/ui/display.cpp src/ui/game_font.cpp src/ui/play_host.cpp src/ui/settings_theme.cpp src/ui/settings_ui.cpp src/ui/ui_selftest.cpp)
    set_source_files_properties(src/ui/display.cpp PROPERTIES COMPILE_OPTIONS "${TTYD_VULKAN_STRUCT_WARNINGS}"
        COMPILE_DEFINITIONS IMGUI_IMPL_VULKAN_USE_VOLK SKIP_PRECOMPILE_HEADERS ON)
    target_link_libraries(ttyd PRIVATE ttyd_core imgui zstd_decompress "${CMAKE_CURRENT_SOURCE_DIR}/third_party/sdl3/lib/SDL3.lib")  # zstd: the game's font (src/ui/game_font.cpp)
    target_include_directories(ttyd PRIVATE "${TTYD_SHADER_DIR}")  # display_blit.comp.spv.inc
    # Keep the restart helper in the executable. Quote its text for the single Windows PowerShell -Command argument.
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/mod_build.ps1")
    file(READ src/ui/mod_build.ps1 MOD_BUILD_SCRIPT)
    string(REPLACE "\"" "\\\"" MOD_BUILD_SCRIPT "${MOD_BUILD_SCRIPT}")
    file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/mod_build.inc" CONTENT [=[LR"ps(@MOD_BUILD_SCRIPT@)ps"]=] @ONLY)
    set_source_files_properties(src/ui/play_host.cpp PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
    add_dependencies(ttyd ttyd_shaders)
    target_compile_options(ttyd PRIVATE ${TTYD_WARNINGS} ${TTYD_HOST_DEBUG})
    target_link_options(ttyd PRIVATE /HIGHENTROPYVA:NO ${TTYD_HOST_DEBUG_LINK})
    add_custom_command(TARGET ttyd POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_CURRENT_SOURCE_DIR}/third_party/sdl3/bin/SDL3.dll" "$<TARGET_FILE_DIR:ttyd>")
    # The project icon (resources/ttyd.svg is its source): the executable's first icon, which SDL also gives the window and the taskbar.
    enable_language(RC)
    target_sources(ttyd PRIVATE resources/ttyd.rc resources/ttyd.manifest)  # the manifest: no console window unless a terminal started it (resources/ttyd.manifest)
    set_property(SOURCE resources/ttyd.rc APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/resources/ttyd.ico")  # the resource compiler's scan misses it
    target_include_directories(ttyd PRIVATE resources)

    # PaperMacheSetup.exe (src/setup/setup.h): installs the tools that build Paper Mache, for players who have none of them yet. No game code, and no part of
    # ttyd_core. Not in the default build: cmake --build --preset windows-release --target ttyd-setup. It must start on a fresh Windows install, so it uses
    # the static C runtime, and on any x64 processor, so it drops the project's x86-64-v3 flags (it tells the player when the game cannot run).
    add_executable(ttyd-setup EXCLUDE_FROM_ALL src/setup/main.cpp src/setup/prerequisites.cpp src/setup/style.cpp src/setup/system.cpp src/setup/window.cpp resources/setup.rc
                   resources/setup.manifest)
    set_target_properties(ttyd-setup PROPERTIES OUTPUT_NAME PaperMacheSetup MSVC_RUNTIME_LIBRARY MultiThreaded COMPILE_OPTIONS "/utf-8;${TTYD_WARNINGS};${TTYD_VULKAN_STRUCT_WARNINGS}")  # Win32 and Vulkan C structs
    target_include_directories(ttyd-setup PRIVATE src resources)
    target_include_directories(ttyd-setup SYSTEM PRIVATE third_party/vulkan/include)
    target_compile_definitions(ttyd-setup PRIVATE UNICODE _UNICODE)
    # resources/setup.manifest holds its asInvoker level. DEPENDENTLOADFLAG 0x800 (LOAD_LIBRARY_SEARCH_SYSTEM32): its DLLs come from System32 alone, never from the
    # folder it was downloaded to, where another program could have left a file of the same name for the elevated helper to load.
    target_link_options(ttyd-setup PRIVATE /MANIFESTUAC:NO /DEPENDENTLOADFLAG:0x800)
    target_link_libraries(ttyd-setup PRIVATE winhttp bcrypt crypt32 wintrust comctl32 shell32 ole32 windowscodecs gdiplus dwmapi)
    set_property(SOURCE resources/setup.rc APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/resources/ttyd.ico")
endif()

set(TTYD_PGO "" CACHE STRING "Windows Release profile-guided optimization (generate, absolute .profdata path, or empty to disable)")
# Batch related host sources in the Windows release build. Keep the runtime's
# busiest helpers at full optimization and give them separate translation units
# because Clang requires the PCH to match the optimization level.
if(WIN32 AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC" AND CMAKE_BUILD_TYPE STREQUAL "Release")
    set(TTYD_FAST_RELEASE ON)
    target_precompile_headers(ttyd-tool REUSE_FROM ttyd_core)
    target_precompile_headers(ttyd REUSE_FROM ttyd_core)
    foreach(target ttyd_core ttyd ttyd-tool)
        target_compile_options(${target} PRIVATE /clang:-O1 /clang:-fpch-codegen)
        if(TTYD_DEBUG_INFO)
            target_compile_options(${target} PRIVATE /clang:-fpch-debuginfo)
        endif()
    endforeach()
    set(hot_sources src/common/sha256.cpp src/cpu/dispatch.cpp src/cpu/runtime.cpp src/cpu/runtime_fp.cpp
        src/graphics/frame_rate.cpp src/graphics/nvn_commands.cpp src/graphics/nvn_command_defs.cpp
        src/graphics/nvn_memory.cpp src/graphics/nvn_proc_table.cpp src/graphics/vk_diag.cpp
        src/graphics/vk_draw.cpp src/graphics/vk_interpolate.cpp src/graphics/vk_queue.cpp
        src/graphics/vk_resources.cpp src/graphics/vk_texture.cpp src/system/sync.cpp)
    set_property(SOURCE ${hot_sources} APPEND PROPERTY COMPILE_OPTIONS /clang:-O3)
    set_source_files_properties(${hot_sources} PROPERTIES SKIP_PRECOMPILE_HEADERS ON)

    set_target_properties(ttyd PROPERTIES UNITY_BUILD ON)
    set_target_properties(ttyd_core PROPERTIES UNITY_BUILD ON UNITY_BUILD_MODE GROUP)
    get_target_property(host_sources ttyd_core SOURCES)
    foreach(source IN LISTS host_sources)
        get_filename_component(group "${source}" DIRECTORY)
        get_filename_component(stem "${source}" NAME_WE)
        if(stem MATCHES "^(vk_|nvn_|bind_|shader_)")
            set(group "${CMAKE_MATCH_1}")
        endif()
        set_source_files_properties("${source}" PROPERTIES UNITY_GROUP "${group}")
    endforeach()
    # Keep conflicting file-local names and the guest-dependent boot code out of the groups.
    set_source_files_properties(
        src/common/memory.cpp src/cpu/arena.cpp src/cpu/runtime_fp.cpp
        src/graphics/shader_translate_alu.cpp src/graphics/shader_translate_mem.cpp src/graphics/shader_translate_tex.cpp
        src/recompiler/emit_tests.cpp src/recompiler/inspect.cpp
        src/system/aspect_ratio.cpp src/system/bind_movie.cpp src/system/boot.cpp src/system/log.cpp
        src/system/memory.cpp src/system/opening_skip.cpp src/system/selftest.cpp
        PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
endif()

# The generated guest code (DESIGN.txt section 2): ttyd-tool recompile --stage generate writes the shards, the
# dispatch tables and the binding stubs to data/local/generated/ and lists them in sources.cmake. Without that file
# ttyd-tool still builds (without guest code), so generation can bootstrap.
set(TTYD_GUEST_SOURCES_FILE "${CMAKE_SOURCE_DIR}/data/local/generated/sources.cmake")
# The CPU checks (cpu --smoke, --unicorn, --unicorn-functions). Unicorn itself is never linked: src/cpu/unicorn_oracle.cpp
# loads data/local/unicorn/unicorn.dll at run time (third_party/unicorn/build.cmd builds it).
target_sources(ttyd-tool PRIVATE src/cpu/cpu_command.cpp src/cpu/cpu_cases.cpp src/cpu/cpu_function_checks.cpp
    src/cpu/cpu_insn_checks.cpp src/cpu/unicorn_oracle.cpp)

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
    if(TTYD_FAST_RELEASE)
        # Compile every function ahead of time. Only the profiled shards need
        # the expensive optimizer. Keep one PCH per set of compilation flags.
        set(compact_sources ${TTYD_GUEST_SOURCES})
        list(FILTER compact_sources INCLUDE REGEX "/compact_[^/]+[.]cpp$")
        list(FILTER TTYD_GUEST_SOURCES EXCLUDE REGEX "/compact_[^/]+[.]cpp$")
        if(compact_sources)
            add_library(ttyd_compact OBJECT ${compact_sources})
            ttyd_generated_code_options(ttyd_compact)
            target_precompile_headers(ttyd_compact PRIVATE src/cpu/guest.h)
            target_compile_definitions(ttyd_compact PRIVATE TTYD_COMPACT)
            target_compile_options(ttyd_compact PRIVATE /clang:-O0 /Gy-)
        endif()
    endif()
    add_library(ttyd_guest STATIC ${TTYD_GUEST_SOURCES})
    if(TARGET ttyd_compact)
        target_sources(ttyd_guest PRIVATE $<TARGET_OBJECTS:ttyd_compact>)
    endif()
    if(TTYD_FAST_RELEASE)
        # Combine only the dispatch tables. Address shards stay independently rebuildable.
        set_target_properties(ttyd_guest PROPERTIES UNITY_BUILD ON UNITY_BUILD_MODE GROUP)
        foreach(source IN LISTS TTYD_GUEST_SOURCES)
            if(source MATCHES "/dispatch_[^/]+[.]cpp$")
                set_source_files_properties("${source}" PROPERTIES UNITY_GROUP dispatch)
            endif()
        endforeach()
    endif()
    target_precompile_headers(ttyd_guest PRIVATE src/cpu/guest.h)
    ttyd_generated_code_options(ttyd_guest)
    if(TTYD_FAST_RELEASE AND TTYD_PGO)
        # Train the optimized shards and the hot host code with the same
        # gameplay workload. Leave compact code and the accuracy checks alone.
        execute_process(COMMAND "${CMAKE_CXX_COMPILER}" /clang:-print-resource-dir
            OUTPUT_VARIABLE clang_dir OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
        target_link_libraries(ttyd_core PUBLIC "${clang_dir}/lib/windows/clang_rt.builtins-x86_64.lib")
        if(TTYD_PGO STREQUAL "generate")
            set(pgo_option "/clang:-fprofile-generate=${CMAKE_CURRENT_BINARY_DIR}/profiles")
            target_link_libraries(ttyd_core PUBLIC "${clang_dir}/lib/windows/clang_rt.profile-x86_64.lib")
            set_property(SOURCE src/system/boot.cpp APPEND PROPERTY COMPILE_DEFINITIONS TTYD_PROFILE_GENERATE)
            set_property(SOURCE src/system/boot.cpp PROPERTY SKIP_PRECOMPILE_HEADERS ON)
        elseif(IS_ABSOLUTE "${TTYD_PGO}" AND EXISTS "${TTYD_PGO}")
            set(pgo_option "/clang:-fprofile-use=${TTYD_PGO}")
        else()
            message(FATAL_ERROR "Set TTYD_PGO to generate, an existing absolute .profdata path, or an empty string.")
        endif()
        target_compile_options(ttyd_guest PRIVATE ${pgo_option})
        set_property(SOURCE ${hot_sources} APPEND PROPERTY COMPILE_OPTIONS ${pgo_option})
    endif()
    target_link_libraries(ttyd_core PUBLIC ttyd_guest)
    set(TTYD_HAVE_GUEST ON)
endif()

# The CPU test functions (ttyd-tool recompile --stage tests writes them to data/local/generated_tests/): one function
# per chosen instruction encoding, built like the guest code and linked into ttyd-tool only. Without the sources.cmake
# ttyd-tool still builds (without them), so generation can bootstrap.
set(TTYD_TEST_SOURCES_FILE "${CMAKE_SOURCE_DIR}/data/local/generated_tests/sources.cmake")
if(EXISTS "${TTYD_TEST_SOURCES_FILE}" AND EXISTS "${TTYD_GUEST_SOURCES_FILE}")
    include("${TTYD_TEST_SOURCES_FILE}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${TTYD_TEST_SOURCES_FILE}")
    add_library(ttyd_guest_tests STATIC ${TTYD_TEST_SOURCES})
    if(TTYD_FAST_RELEASE)
        set_target_properties(ttyd_guest_tests PROPERTIES UNITY_BUILD ON UNITY_BUILD_BATCH_SIZE 24)
    endif()
    target_precompile_headers(ttyd_guest_tests REUSE_FROM ttyd_guest)
    ttyd_generated_code_options(ttyd_guest_tests)
    target_link_libraries(ttyd-tool PRIVATE ttyd_guest_tests)
    set(TTYD_HAVE_GUEST_TESTS ON)
endif()

# Only the users of these switches need to rebuild after generating code.
# Keeping them out of the compiler flags lets both executables reuse the core PCH.
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/guest_config.h" CONTENT [=[
#pragma once
#cmakedefine TTYD_HAVE_GUEST 1
#cmakedefine TTYD_HAVE_GUEST_TESTS 1
]=])
