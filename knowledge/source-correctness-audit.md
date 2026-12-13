# Source correctness audit

December 13, 2026 · Windows x64 release and Linux x86-64 checks · Switch version 1.0.1

## Coverage

The inventory contained **311 files**. The review combined source-wide checks, focused reading of code paths and callers, Clang analysis of all 166 C++ translation units in 28 batches, and compilation and SPIR-V validation of all ten compute shaders. Source checks and consuming translation units covered the 133 headers and two GLSL includes. Runtime checks exercised a subset of those paths.

| Area under `src` | Files | Main checks |
|---|---:|---|
| `play.cpp` and `tool.cpp` | 2 | Option parsing, mode selection, exit status and reporting |
| `common` | 17 | Byte ranges, file errors, JSON, hashes, AES and clocks |
| `install` | 17 | PFS0, NCA, patch mapping, RomFS, ELF, BNTX and compression |
| `cpu` | 32 | Arena, register and flag results, SIMD, atomics, dispatch and oracle coverage |
| `recompiler` | 42 | Module bounds, decoding, control flow, call targets, generated operations and test inputs |
| `system` | 55 | Binding names, ABI, boot outcomes, guest memory, synchronization, I/O, settings and saves |
| `audio` | 2 | Ring wrap, channel and frame counts and playback |
| `graphics` | 111 | NVN dispatch, shaders, Vulkan capabilities, transfers, resource lifetime and readback |
| `diagnostics` | 8 | Capture metadata, image geometry, comparators, performance windows and output failures |
| `ui` | 18 | Settings, input ownership, display, audio and shutdown |
| `setup` | 7 | Prerequisites, Windows PATH, installer selection, worker results and window messages |

<details>
<summary>All 311 files by directory. The 54 changed files are in bold.</summary>

**`src`** (2)

- **[`play.cpp`](../src/play.cpp)**, **[`tool.cpp`](../src/tool.cpp)**

**`src/audio`** (2)

- `audio_ring.cpp`, `audio_ring.h`

**`src/common`** (17)

- `aes.cpp`, `aes.h`, `bytes.cpp`, `bytes.h`, `cpu.cpp`, `cpu.h`, **[`file.cpp`](../src/common/file.cpp)**, **[`file.h`](../src/common/file.h)**
- `json_read.cpp`, `json_read.h`, `json.cpp`, `json.h`, `memory.cpp`, `memory.h`, `sha256.cpp`, `sha256.h`
- `time_scale.h`

**`src/diagnostics`** (8)

- **[`capture_tool.cpp`](../src/diagnostics/capture_tool.cpp)**, `capture_tool.h`, **[`compare.cpp`](../src/diagnostics/compare.cpp)**, `compare.h`, **[`crash_ring.cpp`](../src/diagnostics/crash_ring.cpp)**, `crash_ring.h`, **[`perf.cpp`](../src/diagnostics/perf.cpp)**, **[`perf.h`](../src/diagnostics/perf.h)**

**`src/install`** (17)

- **[`assets.cpp`](../src/install/assets.cpp)**, `assets.h`, `install.cpp`, `install.h`, `keys.cpp`, `keys.h`, `metadata.cpp`, `metadata.h`
- **[`nca.cpp`](../src/install/nca.cpp)**, `nca.h`, **[`pfs0.cpp`](../src/install/pfs0.cpp)**, `pfs0.h`, **[`romfs.cpp`](../src/install/romfs.cpp)**, `romfs.h`, **[`storage.cpp`](../src/install/storage.cpp)**, `storage.h`
- `supported.h`

**`src/setup`** (7)

- **[`main.cpp`](../src/setup/main.cpp)**, **[`prerequisites.cpp`](../src/setup/prerequisites.cpp)**, `setup.h`, `style.cpp`, `style.h`, **[`system.cpp`](../src/setup/system.cpp)**, **[`window.cpp`](../src/setup/window.cpp)**

**`src/ui`** (18)

- `audio_game_test.cpp`, `audio_game_test.h`, `audio_output.cpp`, `audio_output.h`, `audio_selftest.cpp`, `audio_selftest.h`, **[`display.cpp`](../src/ui/display.cpp)**, **[`display.h`](../src/ui/display.h)**
- `game_font.cpp`, `game_font.h`, **[`play_host.cpp`](../src/ui/play_host.cpp)**, **[`play_host.h`](../src/ui/play_host.h)**, `settings_theme.cpp`, `settings_theme.h`, `settings_ui.cpp`, `settings_ui.h`
- `ui_selftest.cpp`, `ui_selftest.h`

**`src/cpu`** (32)

- `arena.cpp`, `arena.h`, `context.h`, `cpu_cases.cpp`, `cpu_cases.h`, `cpu_checks.h`, `cpu_command.cpp`, `cpu_command.h`
- `cpu_function_checks.cpp`, `cpu_insn_checks.cpp`, `dispatch_hook.h`, `dispatch.cpp`, `dispatch.h`, `fp_estimate.h`, **[`guest_fp.h`](../src/cpu/guest_fp.h)**, `guest_simd.h`
- `guest.h`, `insn_tests.h`, `layout.h`, `patch_points.cpp`, `patch_points.h`, **[`report_watchdog.cpp`](../src/cpu/report_watchdog.cpp)**, **[`report_watchdog.h`](../src/cpu/report_watchdog.h)**, `runtime_crypto.cpp`
- `runtime_fp.cpp`, `runtime.cpp`, `service_entries.h`, `stop.cpp`, `stop.h`, `unicorn_api.h`, `unicorn_oracle.cpp`, `unicorn_oracle.h`

**`src/recompiler`** (42)

- `a64_internal.h`, `a64_selftest.cpp`, `a64_selftest.h`, `a64_simd.cpp`, `a64_text.cpp`, `a64.cpp`, `a64.h`, `accounting.cpp`
- `analysis_internal.h`, `analysis_report.cpp`, `analysis_report.h`, `analysis.cpp`, `analysis.h`, `branch.cpp`, `census.cpp`, `census.h`
- `constflow.cpp`, `decode_check.cpp`, `decode_check.h`, `disasm.cpp`, `disasm.h`, `discover.cpp`, `emit_fp.cpp`, `emit_function.cpp`
- `emit_int.cpp`, `emit_internal.h`, **[`emit_program.cpp`](../src/recompiler/emit_program.cpp)**, `emit_tests.cpp`, `emit.h`, `eval.h`, `hints.cpp`, `hints.h`
- `inspect.cpp`, `link.cpp`, `link.h`, `lz4.cpp`, `lz4.h`, `nso.cpp`, `nso.h`, `plt.cpp`
- `recompile.cpp`, `recompile.h`

**`src/system`** (55)

- `aspect_ratio.cpp`, `aspect_ratio.h`, `audio_checks.cpp`, `audio_checks.h`, `bind_account.cpp`, `bind_aoc.cpp`, **[`bind_audio.cpp`](../src/system/bind_audio.cpp)**, `bind_csrng.cpp`
- `bind_err.cpp`, `bind_fiber.cpp`, `bind_fs.cpp`, `bind_hid.cpp`, `bind_lm.cpp`, `bind_movie.cpp`, `bind_nv.cpp`, `bind_oe.cpp`
- `bind_pctl.cpp`, `bind_settings.cpp`, `bind_time.cpp`, `bind_vi.cpp`, `bindings.cpp`, `bindings.h`, `boot_plan.cpp`, **[`boot.cpp`](../src/system/boot.cpp)**, `boot.h`
- `faster_loading.cpp`, `faster_loading.h`, `host.cpp`, `host.h`, `input.cpp`, `input.h`, `kernel.cpp`, `kernel.h`
- `log.cpp`, `log.h`, `memory.cpp`, `movie.cpp`, `movie.h`, `native.h`, `opening_skip.cpp`, `opening_skip.h`
- `platform_config.cpp`, `platform_config.h`, `platform_state.h`, `render_resolution.h`, `save_tree.cpp`, `save_tree.h`, `selftest.cpp`, `selftest.h`
- **[`settings.cpp`](../src/system/settings.cpp)**, `settings.h`, **[`sync.cpp`](../src/system/sync.cpp)**, `text_speed.cpp`, `text_speed.h`, `threads.cpp`

**`src/graphics`** (99)

- `anti_aliasing.h`, `astc_reference.cpp`, `astc.h`, **[`bnsh.cpp`](../src/graphics/bnsh.cpp)**, `bnsh.h`, `capture.cpp`, `capture.h`, `frame_rate.cpp`, `frame_rate.h`
- `maxwell_decode.cpp`, **[`maxwell_decode.h`](../src/graphics/maxwell_decode.h)**, `nvn_checks.cpp`, `nvn_command_defs.cpp`, `nvn_commands.cpp`, `nvn_commands.h`, `nvn_core.cpp`, `nvn_device.cpp`
- `nvn_enums.h`, `nvn_internal.h`, `nvn_memory.cpp`, `nvn_names.cpp`, `nvn_objects.h`, `nvn_proc_table.cpp`, **[`nvn_program.cpp`](../src/graphics/nvn_program.cpp)**, `nvn_programs.h`
- `nvn_queue.cpp`, `nvn_selftest.h`, `nvn_state.cpp`, `nvn_texture.cpp`, `nvn_window.cpp`, `nvn_window.h`, `nvn.h`, `render_scale.h`
- `texel.cpp`, `texel.h`, **[`shader_alu_check.cpp`](../src/graphics/shader_alu_check.cpp)**, **[`shader_census.cpp`](../src/graphics/shader_census.cpp)**, **[`shader_census.h`](../src/graphics/shader_census.h)**, **[`shader_check_enc.cpp`](../src/graphics/shader_check_enc.cpp)**, `shader_check_enc.h`, **[`shader_check_flow.cpp`](../src/graphics/shader_check_flow.cpp)**
- **[`shader_check_gpu.cpp`](../src/graphics/shader_check_gpu.cpp)**, `shader_check_gpu.h`, **[`shader_check_mem.cpp`](../src/graphics/shader_check_mem.cpp)**, **[`shader_check_tex.cpp`](../src/graphics/shader_check_tex.cpp)**, `shader_create.cpp`, `shader_create.h`, `shader_record.cpp`, `shader_record.h`
- **[`shader_tool.cpp`](../src/graphics/shader_tool.cpp)**, `shader_translate_alu.cpp`, `shader_translate_flow.cpp`, `shader_translate_internal.h`, `shader_translate_mem.cpp`, `shader_translate_tess.cpp`, `shader_translate_tex.cpp`, `shader_translate.cpp`, `shader_translate.h`
- **[`shader_usage.cpp`](../src/graphics/shader_usage.cpp)**, `shader_usage.h`, `spirv_builder.cpp`, `spirv_builder.h`, **[`spirv_tools.cpp`](../src/graphics/spirv_tools.cpp)**, `spirv_tools.h`, **[`vk_checks.cpp`](../src/graphics/vk_checks.cpp)**, `vk_checks.h`
- **[`vk_device.cpp`](../src/graphics/vk_device.cpp)**, `vk_device.h`, **[`vk_diag.cpp`](../src/graphics/vk_diag.cpp)**, `vk_diag.h`, `vk_display.h`, `vk_draw.cpp`, `vk_draw.h`, `vk_dump.cpp`, `vk_dump.h`
- `vk_framecap.cpp`, `vk_framecap.h`, `vk_gpu_timing.cpp`, `vk_gpu_timing.h`, `vk_interpolate.cpp`, `vk_interpolate.h`, `vk_lifetime.cpp`, `vk_lifetime.h`
- **[`vk_png.cpp`](../src/graphics/vk_png.cpp)**, **[`vk_png.h`](../src/graphics/vk_png.h)**, **[`vk_queue.cpp`](../src/graphics/vk_queue.cpp)**, `vk_queue.h`, `vk_resources.cpp`, `vk_resources.h`, **[`vk_shaders.cpp`](../src/graphics/vk_shaders.cpp)**, `vk_shaders.h`
- `vk_smaa.cpp`, `vk_smaa.h`, `vk_state.h`, `vk_survey.cpp`, `vk_survey.h`, **[`vk_texture.cpp`](../src/graphics/vk_texture.cpp)**, `vk_texture.h`, `vk_vma.cpp`

**`src/graphics/shaders`** (12)

- **[`astc.comp`](../src/graphics/shaders/astc.comp)**, `capture_diff.comp`, `depth_stencil_copy.comp`, **[`deswizzle.comp`](../src/graphics/shaders/deswizzle.comp)**, `display_blit.comp`, `masked_clear.comp`, `smaa_blend.comp`, `smaa_common.glsl`
- `smaa_edges.comp`, `smaa_weights_diag.comp`, `smaa_weights.comp`, `smaa_weights.inc.glsl`

</details>

## Findings and changes

- **Package and asset readers.** Check ranges before allocation and before adding offsets. Require ordered, bounded patch mappings, valid IVFC block sizes and terminated PFS0 names. RomFS now checks the entire length-prefixed name, including embedded zero bytes, and rejects repeated directory or file records. See the [libnx RomFS structures](https://github.com/switchbrew/libnx/blob/master/nx/include/switch/runtime/devices/romfs_dev.h). ELF and BNTX offset checks, streaming Zstandard completion and Unicode paths were also corrected. The asset census uses at most three workers.
- **Shader inputs and results.** Both shader index consumers use one checked parser. BNSH now checks the whole program and stage record used by reflection and translation. Bit surveys reject invalid ranges and support the full 64-bit word. Shader checks reject empty selections, including filtered storage-image cases. Translation reports creation failures consistently and skips index replacement and stale-module deletion when a complete run fails.
- **Vulkan.** A 2048 × 2048 RGBA8 level needs 65,536 groups at 64 words per group. This exceeds the [guaranteed minimum of 65,535 per axis](https://docs.vulkan.org/spec/latest/chapters/limits.html). Deswizzling now continues across Z, and ASTC decoding uses separate block columns and rows. Graphics and compute queues already support [transfer operations](https://docs.vulkan.org/refpages/latest/refpages/source/VkQueueFlagBits.html). Device enumeration, shader-test submission and readback now check return values. Duplicate validation callbacks are counted even while the first message is being formatted.
- **Diagnostics.** The frame reader checks dimensions, flattened slice counts, command indices, pixel sizes and both PNG heights before addressing a texel. Malformed frame and performance bundles fail. Invalid numeric arguments, tolerances and rectangles no longer fall back to plausible values. PNG output uses the existing streaming compressor and checked writes. Failed heat maps, missing requested captures, unbound calls and Vulkan validation errors no longer count as successful runs.
- **Host and setup.** Address arbitration uses wrapping word arithmetic and avoids writing an unchanged value. SDL text input is retained until delivery, window dimensions are sampled on the SDL thread, and swapchain rebuilds preserve changes arriving during creation. Failed settings saves remain pending and a failed final save cancels restart. Setup now distinguishes a missing PATH from other [registry read errors](https://learn.microsoft.com/en-us/windows/win32/api/winreg/nf-winreg-reggetvaluew), checks prerequisites and selections, rejects malformed worker jobs and checks completion. Posted window messages retain an owner on failure.
- **Windows paths.** A Japanese heat-map filename crashed the tool. Windows now passes wide arguments to both entry points. File handling preserves Unicode in test folders, generated-source cleanup, Vulkan diagnostic reports, shader dumps and SDK lookup. A requested command trace fails the run if it cannot be opened or written. GPU hang diagnostics read potentially unaligned words by copying the bytes. Crash and stop checks start the child executable directly, so shell punctuation in a folder name stays part of the name. The validator checks both objects before [configuring the options](https://github.com/KhronosGroup/SPIRV-Tools/blob/main/source/spirv_validator_options.cpp).
- **Linux build.** Double-precision sign, magnitude, flush-to-zero and scaling expressions mixed the platform's 64-bit type with `unsigned long long`. Clang could not choose between the float and double conversions. The masks now have the same type as the 64-bit input. The audio binding includes the math declarations it uses.

## Verification

| Check | Result |
|---|---|
| Local base and update NSPs | Both metadata content IDs and all six indexed content IDs and lengths matched the supported target. The native readers opened both packages, parsed 119 relocation entries and indexed 9,959 files in 454 directories. Five selected data blocks matched the IVFC hashes. |
| Release build | `ttyd`, `ttyd-tool` and `PaperMacheSetup` built. All ten compute shaders passed `spirv-val` for Vulkan 1.3. |
| Linux x86-64 | Clang 23.1.6 checked all 161 C++ files outside Windows setup for a Linux target with GNU C++ 14 headers. Under WSL2, native checks passed for sign, magnitude, signed zero, subnormals, infinities, NaNs and scaling overflow, as well as Unicode environment paths, child exit status and redirected error output. |
| Core, compare, setup, UI and audio | 249, 16, 21, 23 and 20 checks passed, respectively. |
| CPU smoke and Unicorn | All 9,125 instruction encodings ran across 1,229,856 cases. Another 24,563 cases compared 3,206 functions. There were zero result or flag mismatches and zero stray writes. |
| GPU checks | The arithmetic, memory, texture and encoding checks compared 1,177,600, 101,400, 65,131 and 324,608 cases with zero mismatches. All 733 control-flow checks passed. |
| Game shaders | The census found no unknown instructions. The 10,675 distinct stages all translated, passed validation and were accepted by the driver. A second pass used the saved records and repeated the sample checks. |
| Headless runtime | Synchronization, platform, audio, graphics and all 72 Vulkan self-test checks passed. The 150- and 600-present runs used core validation. A 35-present run used synchronization validation. Each reached its requested end with zero validation errors or warnings. |
| Captures | The 150-present run wrote six requested screenshots. A 45-frame performance bundle and the capture of present 28 were read back, including a pixel trace and a command lookup. |
| Windows paths | The core suite passed with spaces, Japanese characters, `&` and `%` in the temporary path. A heat map round-tripped, a command trace for present 28 wrote 4,239 bytes, and the sampled flow checks wrote 44 shader modules. Translation also passed through a Unicode SDK path. |
| Invalid inputs | 12 archive boundary checks and 80 command, filter, capture, comparison and setup rejection cases passed with valid controls. Covered short PNGs, invalid texel sizes, out-of-range numbers, missing captures, empty selections and unwritable heat-map and trace destinations. |

The Vulkan self-test compared deswizzled texels and decoded ASTC blocks to CPU results. Separate index checks covered 14 word counts around group and row boundaries and all 728,633 block coordinates of 4096 × 4096 ASTC 6×6 and 8×8 examples.

## SignalToAddress follow-up

On December 13, 2026, I changed [the type-2 address signal](../src/system/sync.cpp#L232) to subtract **one** when a nonpositive count wakes a nonempty queue. This matches the case where a positive count covers the entire queue. On a matching word, an empty queue increments it and a partial wake leaves it alone. A mismatch returns `InvalidState` without waking anyone.

**Evidence for the counter change.** [Strato's May 2022 change](https://github.com/Strato-Emu/strato/commit/37327f1955b5f58de76df97a1650f2e9bcf2e687) used a decrement of two. [Atmosphère's June 2022 correction](https://github.com/Atmosphere-NX/Atmosphere/commit/5f2d713fe47f10275828db5ac27ce90b69bc5c1b) changed exactly that branch from two to one. Its [1.4.0 release notes](https://github.com/Atmosphere-NX/Atmosphere/releases/tag/1.4.0) identify this as an off-by-one error. [Atmosphère 1.7.1 supports Horizon 18.1.0](https://github.com/Atmosphere-NX/Atmosphere/releases/tag/1.7.1) and [still uses one](https://github.com/Atmosphere-NX/Atmosphere/blob/1.7.1/libraries/libmesosphere/source/kern_k_address_arbiter.cpp#L106-L150). This is the best available evidence for the retail rule. I found no independent stock-console measurement of this branch.

**What the game can verify.** The local base and update NSP metadata require Horizon 15.0.0 and 18.1.0 respectively. I checked the update's ExeFS block hashes for the SDK ranges examined. All 4,844 selected bytes matched the linked image. The SDK calls the system through `svc #0x35` at `sdk+0x15852c`. Of 11 direct calls, only `nn::os::SignalLightEvent` at `sdk+0x12493c` uses type 2. It supplies both value and count as 1. The other ten use type 1. The NSP contains the caller, while the console kernel performs the update.

**Verification.** A temporary check drove the project's SVC handler through 280 combinations of queue length, count, expected word and match status, including signed limits and a waiter on a different address. Before the change, 45 cases produced the wrong word against the corrected rule. All 280 passed afterward. Wake sets and return codes matched in both runs. The release build and synchronization self-test passed. A 150-frame headless run logged all 673 signals without dropped bytes. It recorded 329 type-2 calls with count 1 and 344 type-1 calls with count −1. No type-2 broadcast occurred in that run.

## Limits and open evidence

- The package check used headers, tables and selected blocks. It did not hash every byte of either NSP. The optional static `boot --plan` check stopped before analysis because the isolated check directory lacked ExeFS. It was left out of the results because it would load and analyze both entire modules. The headless runs exercised the linked game directly.
- Unicorn's function suite samples generated inputs. It skipped 23,225 cases for invalid memory access, alignment or guest exceptions, and reached its instruction limit 80 times. These are outside the successful comparisons above.
- The reference catalogue contained no frames, so visual parity remains unverified. I did not link or run the full game on Linux, test physical controllers or live window resizing, run an elevated installation, write to the registry or complete a playthrough.
