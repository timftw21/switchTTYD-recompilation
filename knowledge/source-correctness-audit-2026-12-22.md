# Second source correctness audit

December 22, 2026 · Windows x64 release · Switch version 1.0.1 · audited at commit 205144c

The audit read every line of all 330 files under `src`, 102,356 lines in 19 areas, and checked them against the 1.0.1 modules, assets and shaders and against published references. It follows the [December 13 audit](source-correctness-audit.md) and gave the code written since then extra weight: higher frame rates, the recording thread, mods, save import and rumble. It found 110 distinct defects. All are repaired except one that 1.0.1 cannot reach, which is documented, and one repaired in part (see [Left open](#left-open)).

## What a player could notice

| Finding | Repair |
|---|---|
| **A save could be lost without a word.** Windows refuses to rename a folder while another program has a file in it open or uses it as its working folder. The commit then failed, the game ignored the error (main `0x9f9c24`) and the next mount discarded the new save. | [The commit](../src/system/save_tree.cpp) tries again, then replaces the files one at a time by atomic renames. A stop part-way is finished at the next mount or start. A commit that still fails raises a message in the window and is counted as `failed_commits`. |
| **Stereo output was 10.6 dB too quiet.** The SDK had already mixed the game's six channels to two (command type `0x11`, sdk `0x20c254`, run at `0x21d9fc`). The runtime still sent six, and SDL folded them down again with a gain of 0.2945. In 809,760 captured frames channels 3 to 6 were all zero. | [The device sink](../src/system/bind_audio.cpp) gives as many channels as `GetActiveChannelCount` reports. |
| **Ambient occlusion sampled the wrong texels.** `TLD4.PTP` takes texel i0j0 at each of its four offsets. The translation took a different corner for each, so three of four depths were one texel off. The texture check had the same mistake. [Texel gathering](https://docs.vulkan.org/spec/latest/chapters/textures.html) | [Gather component 3 at every offset](../src/graphics/shader_translate_tex.cpp). |
| **Magnified particles used a coarse mip.** `TMML` with only its second channel enabled returned the unclamped level. 13 particle stages are affected. | The value follows the mask bit. |
| **The game ran 4 to 28% fast at some display rates**, about 31 to 47, 61 to 71 and 91 to 95 Hz. Its time task rounds each step to whole 60ths, at least 2 (main `0x2e7750`). | A step that keeps the step clock's rhythm adds exactly its period. [Details](README.md#measuring-complete-updates-2026-12-21) |
| **Effects timed by the frame counter ran too fast** at higher frame rates. The main loop raises `main+0x2520810` once a pass. | Render-only passes no longer count. |
| **Cameras and models were sampled at different moments** in 37.5% of passes at 144 Hz. | Both start each step from the same point. |
| **Closing the window could cut off a save.** | The close waits up to 5 s while a save job is queued or running. |
| **`--no-mods` switched every mod off for good.** | What the player chose is kept apart from what was loaded. |
| **Implicit-level samples had undefined derivatives** in up to 183 lighting, material and UI stages, because the dispatcher can separate a quad's lanes. | Pixel stages with a `BRX` are structured. |

## All findings

| Area | Repaired |
|---|---|
| CPU runtime | Store-release and a later load-acquire keep their order. Faults inside the C runtime on a guest address are reported. Fibers reserve the same 64 MiB host stack as threads. Narrowing `FCVT` sets the underflow flag at the smallest normal. Vector compares keep a NaN's flag in unread lanes. A write from untouched guest memory succeeds. |
| CPU checks | The last-resort exit no longer needs the heap, loader or exit lock. A stopped run replaces the old `cpu.json`. Inputs reach the narrowing boundaries. `--stage all` refreshes existing instruction tests. The function run includes folded atomics, names what it could not compare and has a floor of 90%. Every smoke entry is required. Functions with unchecked jump tables are left out. |
| Mod compiler | Switches and function pointers in exlaunch callbacks are followed. Constructors are matched by the bytes they touch. newlib's heap is set up. Atomic stores in `exl_main`, and detours into the middle of a function, are rejected with their address instead of stopping the game. |
| Kernel and boot | Time the PC slept no longer counts as a hang or as play time. `GetInfo(DebuggerAttached)` takes no handle. Windows may no longer ignore the 1 ms timer request, and guest sleeps use a high-resolution timer. |
| Services | Late save jobs after an import finish without writing. A read past the end is `ResultOutOfRange`. Five `nn::fs` results have the console's numbers. A held directory cannot be renamed. Space is counted from the files, not the folder listing. The game does read the stick-direction buttons (main `0x311c8c`). |
| Audio and movies | `GetAudioOutBufferCount` leaves out released buffers. End-of-stream inputs are not handed out again. The A/V report starts afresh for each movie. |
| Enhancements | At 21:9 the iris keeps its top limit. |
| NVN | A command that triggers the memory callback keeps its arguments. A recording whose first command does not fit still starts at written memory. Never-fenced syncs answer 3. Device integers have the console's values. Control-memory getters use the current block. |
| Shader translation | `IADD.PO`, `IADD.X` with a negation, `IADD.SAT`, partial colour masks, immediate `SHF`, `RRO` with an immediate, signed `BFE` past bit 31, `LOP` with predicate mode F, `IPA` offset mode, `TEXS` mode 5 and condition codes on `SYNC`, `BRK`, `CONT` and `BRX`. No shipped stage uses these. `FSWZADD`'s two subtractions were exchanged, which affects one stage. The generated tessellation control stage had no memory model. |
| Shader checks | The evaluators no longer share the translator's errors, and the corrected checks fail on the old translator. `--check-mem` fails on modules the validator rejects. `--translate` also validates the generated control stage. |
| Vulkan drawing | Blend factors `0x61` to `0x64` are the constant ones; `0x10` to `0x13` stop the run. Render-target changes keep the viewport and scissor. Bindless refreshes see CPU writes to every texture of a pool and drop textures of finalized pools. Advanced blend modes stop by name. Conservative raster is recorded. |
| Vulkan queue | A fence waits for the reports before it. A lost device ends with a full report. The display filter stays inside the picture. Masked clears use their own layer count and view format. Copies between formats convert. 1D arrays, 3D-to-array copies and empty regions follow the driver. Clears of a shared image use the texture's own format. |
| Textures | A file's own block height is used. Three cases of GPU-written textures in CPU-visible pools are ordered correctly. ASTC views may change between sRGB and UNORM. Linear render targets are linear. ETC2 is not taken for ASTC. |
| Diagnostics | F9 traces start at the right pixel in 16:9. Hitches no longer blame idle threads. Update and render-only costs are separated by the game's own present. Stencil draws, transfers, pool tables, fatal lines, chunk counts, previews and overlaps are reported correctly. |
| Install and Setup | A wrong key is found before anything is deleted. An unfinished extraction is refused. Cancelling a clone stops git. The Setup window fits the screen. "Done" needs a second check. Setup loads DLLs from System32 only. |
| Window and tools | A size chosen in fullscreen is applied. Key repeats do not rebind. `--mod` with the wrong command and `--time-scale` out of range exit 2. |

## Verification

| Check | Result |
|---|---|
| Generated code | Regenerating the unmodified game changed none of its 161 files. A real IPS mod gave the same files with the old and the new tool. |
| Self-tests | The tool, compare, window, audio, game audio, synchronization, platform, thread, memory, CPU, graphics and Vulkan suites passed, Vulkan also with core validation. The game audio test failed in all 5 runs before the repair and passed in all 10 after it. Setup passed 25 of 25. |
| CPU | 1,229,856 instruction cases and 26,651 whole-function cases against Unicorn, with no result or flag mismatch. 3,760 of 3,982 selected translated functions were compared, up from 3,206 of 3,989. |
| Shader checks | The arithmetic, encoding, memory and texture checks pass. With the old translator all four fail. The structured and dispatcher forms agree on all 6,225 structured stages. |
| Game shaders | All 10,675 stages translate, validate and are accepted by the driver. Exactly 209 changed, each for a known reason: 193 with `BRX`, 13 with `TMML`, 2 with `TLD4.PTP`, 1 with `FSWZADD`. |
| Game runs with validation | 600 presents at 30 Hz and 4,200 at 144 Hz with core validation, 1,500 at 144 Hz (2×, 21:9, SMAA) and 2,100 at 70 Hz with synchronization validation: no errors or warnings. |
| Pictures | A scripted walk in Rogueport Sublevel One, docked, handheld and at 144 Hz in 21:9. Docked, the new build differed from the old one as much as the old one differs from itself, in the parts that move by themselves. No draw used a viewport or scissor that the old reset would have changed. |
| Step count | At 144 Hz the game's frame counter equals the number of game steps, 1,379 of 1,379. At 70 Hz it is within one. |
| Opening movie | All 3,256 pictures and 6,278 sound packets were played, with 4 and 8 end-of-stream inputs. |
| Saves | With another program's working folder set to the save folder during a run, all six commits succeeded. |
| Speed | At 144 Hz in 21:9, the busiest thread needs 2.51 ms a frame (3.10 before) and the GPU 3.29 ms (3.32 before), one run each. All 600 frames were ready for their slot in both builds. |

The validation run found the missing memory model that the shader cache had hidden: a cached binary is never validated.

## Left open

- **pthread exit.** `pthread_exit` ends in the SDK's `longjmp`, which returns into the middle of a function and stops the run. 1.0.1 creates no pthread and reaches no `setjmp` failure that could be found. A mod could.
- **`FCVTXN`** has the same missing underflow flag as `FCVT` had. No reachable code uses it.
- **Setup's elevated helper** starts the installer from the file's resolved path, but does not copy it to a folder only administrators can write. That needs a machine where elevation can be tested.
- **Not seen on screen:** the particle, `FSWZADD` and iris repairs. No recorded scene draws them.
- **Not measured on a console:** the stick-direction threshold, the result for a full save and `MUFU`'s last bits.
- A PC sleep during play, closing the window during a save, and Setup's real installs need a person at the machine.
