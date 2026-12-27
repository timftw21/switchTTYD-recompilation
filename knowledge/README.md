# knowledge/

Facts about the supported build (Paper Mario: The Thousand-Year Door 1.0.1),
read from the verified NSPs. `ttyd-tool extract` and `ttyd-tool census`
regenerate the data files here except `hints/` and
`platform-bindings.tsv`; do not edit them by hand. The output is deterministic,
so a diff shows exactly what changed. Two files are written by hand, each row
with its evidence: `hints/recompiler_hints.tsv` (facts the recompiler cannot
derive, such as trap words and data inside `.text`) and
`platform-bindings.tsv` (native bindings that do nothing on purpose).

The [graphics accuracy priorities](graphics-accuracy-priorities.md) rank the
remaining limitations by their impact on play and picture quality and suggest
what to check next.

The [December 25 graphics audit](graphics-accuracy-audit-2026-12-25.md) covers all
115 files in `src/graphics`. Its [repair verification](graphics-accuracy-audit-2026-12-25.md#repair-verification)
separates the original findings from later SDK evidence, code changes and automated runs.
The [uncommon rendering paths follow-up](graphics-rendering-paths.md) covers transfers,
sampling, draw commands and raster state in the same 1.0.1 build.

The [December 22 source correctness audit](source-correctness-audit-2026-12-22.md) covers all
330 files under `src`: 110 findings, their repairs, the checks and what is still open.

The [December 13 source correctness audit](source-correctness-audit.md) covers all
311 files under `src`, the fixes, package and runtime checks, and remaining uncertainties.
The [SignalToAddress follow-up](source-correctness-audit.md#signaltoaddress-follow-up)
documents the type-2 broadcast correction and the game's actual signal counts.

The [common utility correctness audit](common-correctness-audit.md) covers all 17 files in `src/common`, with package verification and native checks on Windows and Linux.

The [recompiler correctness audit](recompiler-correctness-audit.md) covers all 42
files in `src/recompiler`, the repairs, and checks against the 1.0.1 game and Arm instruction semantics.

The [graphics correctness audit](graphics-correctness-audit.md) covers all 92 graphics
source files as of November 29, 2026. It includes the game-package checks, the
frame-capture synchronization error and the rendering issues found with small,
isolated inputs.

The [CPU correctness audit](cpu-correctness-audit.md) covers all 28 CPU source
files as of November 29, 2026. It records all 23 repairs, their individual checks
and the release comparison against the game instructions and functions.

The [system and audio correctness audit](system-audio-correctness-audit.md) covers
all 48 files in those directories. All 39 findings have been repaired. The report
records the checks for each fix, including save recovery, transfer-memory sharing,
audio shutdown, movie playback and thread scheduling.

| File | Contents |
|---|---|
| `supported_target.json` | packages, NCAs and their SHA-256, decryption key names, ExeFS, modules (IDs, segments, MOD0, dynamic tags, relocations, unwind coverage, SDK middleware), NPDM, NACP, control and logo files, RomFS summary |
| `romfs_index.tsv` | every RomFS file: path, size, SHA-256 and whether 1.0.1's patch serves it |
| `symbols.tsv` | every dynamic symbol: exports with addresses, imports with the module that resolves them |
| `census.json` | census summary: instructions per module; assets, shaders and ELF objects |
| `instruction_mnemonics.tsv` | instruction counts by mnemonic and module (Cortex-A57 decoding) |
| `instruction_forms.tsv` | the same by operand form, e.g. `ldr x, [x, #]` |
| `svc_sites.tsv` | every SVC instruction and its offset |
| `undecodable_words.tsv` | words in `.text` the A57 cannot decode, and what a later ISA makes of them |
| `asset_extensions.tsv`, `asset_directories.tsv`, `asset_magics.tsv` | RomFS file types, stored and unpacked sizes, magic numbers, shader and texture containers |
| `shader_files.tsv` | every nn::gfx shader file (BNSH) in the RomFS: file, offset, size, API, code type, variations |
| `shader_instructions.tsv` | Maxwell instructions in the distinct shader stages, by opcode and operand form: class, count, stages using it |
| `texture_formats.tsv` | texture formats in every BNTX container (standalone and inside models): block shape, count, dimensions, largest size |
| `hints/recompiler_hints.tsv` | hand-written: trap words and data inside `.text`, with evidence |
| `hints/hot_functions.txt` | Windows optimization profile for 1.0.1, one translated function name per line |
| `platform-bindings.tsv` | hand-written: native bindings that do nothing on purpose, with evidence |

## Findings from step 1 (2026-11-26)

- **Integrity:** every NCA in both NSPs matches its content-meta SHA-256. Every
  ExeFS block, every RomFS block of the patched image (IVFC), every NSO segment
  and every zstd frame checksum checks out.
- **Modules:** `main` is the game (11.3 MB of code, built as "gogos.nss"), with
  NintendoWare Atk, Vfx and G3d and NintendoSDK gfx linked in. `subsdk0` is
  NVIDIA's multimedia stack behind the `movie::` API. `sdk` is NintendoSDK 15.3.2
  (C library, zlib, NVN). Only `main` changed in 1.0.1.
- **Imports:** `main` imports 813 symbols: 775 from `sdk`, 26 from `subsdk0`
  (`movie::`) and 12 weak symbols nothing defines. Those include the GLSLC
  shader compiler, so every shader ships precompiled.
- **System access:** all 60 SVC instructions are in `sdk`. The NPDM lists 48
  allowed services and 50 allowed SVCs.
- **Function boundaries:** unwind tables (FDEs) cover 99.4% of `main`'s code
  (32,728 functions) and 96% of `sdk`'s (31,238). 19 functions in `main` have
  C++ exception tables.
- **Instructions:** 294 distinct mnemonics across all modules, decoded as
  Cortex-A57. `sdk` has about 100 LSE atomics (ARMv8.1), which the A57 cannot
  execute. The other undecodable words are data embedded in `.text`; step 2
  confirms each one.
- **RomFS:** 9,959 files, 5.43 GB, 454 directories. 8,726 files are zstd
  frames, 16.2 GB unpacked. The update changes 75 files and adds or removes none.
- **Shaders:** 289 nn::gfx shader files with 33,668 variations, all
  precompiled NVN binaries (API 4, code type 0, BNSH 2.2.1). 227 sit in the 28
  `shaders/*.bfsha` archives, 62 in `effect/*.ptcl`.
- **Textures:** 3,456 BNTX containers, standalone and inside models.
- **ELF objects:** 1,833 AArch64 relocatable objects (`*.elf` data tables and
  `*.cam` camera data). None contains code or undefined symbols; their 842,928
  relocations are all `R_AARCH64_ABS64` within the same object.
- **Movies:** 7 WebM files with VP9 video and Opus (6) or Vorbis (1) audio.
- **Control data:** 13 supported languages; a 4 MiB user save with a 4 MiB
  journal.

## Windows build profile

The recompiler groups functions by their start address in 256 KiB windows.
Each window has separate sources for frequently used functions and the rest.
Both sets compile ahead of time. The Windows release build spends most of
its optimization time on the first set. Functions with code mods also use
full optimization. A missing or empty profile selects full optimization
for every function the next time code is generated.

The profile comes from CPU stack samples during startup, title and file
selection, loading and scripted movement. The original profile used a separate
measurement for sound setup and other work before the first frame. Use
`run --perf-capture 1:1` to sample from guest entry through the first present.
Samples came from both fully optimized and split builds, so code that became
expensive in the compact build could be promoted.

To refresh the list, count active samples in `stacks.folded` by the innermost
`main_XXXXXXXX` or `sdk_XXXXXXXX` function. Include time in guest memory,
rotation and floating-point helpers. Exclude waits, drivers and native
services. Use the sizes and call counts in the analysis report's
`functions.tsv` to estimate compilation cost. Calls matter because each
one can require saving and reloading a large set of registers.

The first pass selected 993 functions by samples per byte. A follow-up
capture of that build exposed smaller functions whose combined cost was
still significant. Giving that capture extra weight and accounting for
call counts brought the list to 1,795 functions. The list only affects
compilation. Run `ttyd-tool recompile --stage all` after edits, then rebuild
and compare time to first frame, CPU use and frame times with the previous
build, including a scene outside the training run.

### Time to first frame

On the Ryzen 5 5600X and RTX 5060 Ti, five alternating pairs of Windows
Release launches with prepared shaders gave these medians. Both builds used
the same local LLVM profile, Original settings, docked 1× and the same four
preloaded shaders. The baseline was `d96c133`.

| Measurement | Before | After |
| --- | ---: | ---: |
| Process launch to first present | 3,609 ms | 1,557 ms |
| Device shader setup | 1,384 ms | 15 ms |
| Guest startup | 1,970 ms | 1,263 ms |

Run `ttyd-tool run --headless --capture off --until first-present`. For both
builds the launch measurement combines time to the main-thread startup message
with `timing.seconds`. This excludes the diagnostic report written after the
first frame. The new `timing.first_present_seconds` measures from entry to
`command_run`, including platform and graphics setup. Its median was 1.534 s.

`shader --prepare` verifies the full device packs and saves each record's
lengths and digest. A missing or stale index costs one full check on launch.
Play verifies each binary as it loads. The loader works through the previous
session's shaders while the game starts, giving current requests priority.
Stages with the same header share one pass over their code for all candidate
lengths. The recompiler uses the context's integer registers directly when
saving all written registers at each call would exceed the instruction count.
Run `ttyd-tool recompile --stage all` and rebuild to apply this last change.

## Findings from step 2 so far (2026-11-26)

- **Linking:** `rtld`'s rule (the first definition in load order main,
  subsdk0, sdk wins) rebinds 119 symbols. 81 are identical copies in `subsdk0`,
  5 are IPC and Opus routines that differ, and 33 bind to `main`.
- **Functions:** 33,437 in `main` and 40,272 in `sdk` (8,932 of them PLT
  stubs), 4,323,139 reachable instructions. 1,596 jump tables are recovered
  (40 with an inferred extent) and no indirect branch is unresolved.
- **LSE atomics:** the ~100 ARMv8.1 helpers in `sdk` sit behind a flag that
  nothing sets, so they never run on the Switch.
- **Exceptions:** the exception tables name 1,653 landing pads. Unwinding is
  not supported yet; a throw stops the run.
- **System registers:** guest code reads `CTR_EL0` in 3 places (cache
  maintenance), and nothing else outside TLS, FPCR/FPSR and the counters.
- **Floating-point environment:** the only code that writes FPCR or reads
  FPSR is in `sdk`'s fenv functions. `main` imports none of them, and their
  only callers in `sdk` (`fmal`, `lrintl`, `llrintl`, `nearbyintl`,
  `__flt_rounds`) are never called. The game runs in FPCR's reset state:
  round to nearest, no flush-to-zero.
- **CPU checks:** 21,154 of 64,075 functions have a call closure without SVCs,
  bindings, indirect calls or other system registers, so they can run whole
  against Unicorn.

## Findings from step 3 so far (2026-11-26)

- **Process entry:** the kernel enters rtld with x0 = 0, x1 = the main thread's
  handle, sp at the top of the 1 MiB main stack and a zeroed TLS block. rtld
  calls sdk's `nn::init::Start(handle, main module base, f, init, fini)`.
  `init` runs each module's DT_INIT in the order sdk, subsdk0, main, rtld, and
  `fini` the reverse. The loader replaces rtld and passes the same.
- **Address space:** the game asks the SDK for a 62 GiB address region, so the
  alias region must be the console's 64 GiB. The game keeps thread stacks in
  `.bss` and maps them into the stack region with `svcMapMemory`.
- **Threads:** TLS+0x1F8 holds the thread's `nn::os::ThreadType*`, and its
  name pointer is at ThreadType+0x1A0. The SDK starts about a dozen named
  threads during boot (`FS_Load0`-`3`, `SYS_Notification` and others).
- **Condition variables:** the SDK's `Signal` and `Broadcast` skip the
  supervisor call while the condition variable's word is 0, so the kernel must
  set it while threads wait and clear it when the last one is woken.
- **Boot path:** about 3,200 functions are statically reachable from
  `nn::init::Start`. With the system families bound, the boot calls them in
  this order: `nn::lm`, `nn::oe`, `nn::aoc`, `nn::err`, `nn::pctl`, the CSRNG
  (`std::random_device`), `nn::oe` performance set-up, `nn::time`,
  `nn::settings`, `nn::fs` (mounts), `nn::hid`, then `nv::InitializeGraphics`
  and NVN device creation. `nn::apm` and `nn::applet` are only reached
  through `nn::oe`.
- **Launch message:** `nn::oe::Initialize` waits for FocusStateChanged (15),
  then polls the focus state until it is InFocus (sdk 0x39b7e0). The game
  enables operation- and performance-mode notifications afterwards, so
  nothing else is queued at launch.
- **File systems:** the game mounts `contents` (RomFS), `save` (with the
  user's id) and `cache`, an SDK-side RAM disk on a buffer the game supplies
  (`cache:/%08zx` paths). The game never calls CreateSaveData or
  EnsureSaveData, so the save's size and journal (4 MiB each) are the NACP's.
- **RomFS order and cache:** the image header's table sizes are 1,828
  (directory hash), 14,060 (directory entries), 39,836 (file hash) and 541,572
  (file entries), so `QueryMountRomCacheSize` is 597,296. In all 455
  directories the sibling lists are in byte order, and the SDK lists child
  directories before files (sdk 0xe4ac0).
- **Input sampling:** the binary holds no input sampling period. The run
  assumes 5 ms, the SDK's vibration sample interval; the game never reads the
  sampling number.
- **Controller rumble.** The game's common BNVIB bank has 191 effects, 49
  with one track and 142 with two. All 333 tracks use 200 Hz sampling.
  The SDK decoder (sdk 0x49df20) reads an amplitude and frequency for each
  of two bands per sample. The game plays, scales and mixes these tracks
  before `SendVibrationValues` supplies the values for the left and right
  actuators (handles at sdk 0x4a6e20).
  [SDL](https://wiki.libsdl.org/SDL3/SDL_RumbleGamepad) accepts two motor
  strengths for the whole pad. Play keeps the original peak per band for
  devices SDL identifies as Switch Pro Controllers or Joy-Cons. For other
  pads it averages squared amplitudes across both sides and all samples
  since the last poll, then takes the square root in each band. To approximate
  the [Joy-Con's 160 and 320 Hz resonances](https://www.andrews-cooper.com/tech-talks/ac-teardowns-inside-the-nintendo-switch-joy-con),
  each octave away halves the amplitude before averaging. Up to a combined
  level `x = low + high` of 0.4 the motors get exactly that. Above it both are
  scaled so that their sum is `0.4 + (x - 0.4) / (1 + 3 (x - 0.4))`, which
  keeps their balance and holds the strongest one-shot effect at 0.60.
- **Held rumble (2026-12-22).** Until then both outputs were divided by
  `1 + low + high` at every level, so moderate, steady rumble was cut too.
  The SDK sends new values every 5 ms for as long as an effect lasts, and
  each one became a command to the pad, 187 a second on average. Of the bank's 333
  tracks 55 loop. In a model of a motor that follows its drive with a 60 ms
  time constant, two of them (115 and 116) stayed below a tenth of full
  strength for up to 9.5 s at a stretch, so a held rumble could die away. Now a rise of more
  than a quarter goes out at once, at least 10 ms after the last command, and
  everything else is averaged for 50 ms. These are the gaps SDL's own driver
  leaves an Xbox pad over
  [USB and Bluetooth](https://github.com/libsdl-org/SDL/blob/release-3.4.14/src/joystick/hidapi/SDL_hidapi_xboxone.c#L542).
  In the same model the loops spend 3.5% of their time below a tenth instead
  of 15%, the longest quiet stretch is 0.8 s and is in the effect itself, and
  a loop takes about 36 commands a second. A boost for faint cues was removed.
  Switch pads still get the original peaks. These are tuning choices, and
  the strength of real motors was not measured.
- **NVN function table:** the driver's lookup (sdk 0x455010, behind both
  `nvnBootstrapLoader` and `nvnDeviceGetProcAddress`) binary-searches a sorted
  table of 534 names (strings at sdk 0xb34373, offsets at 0xb37cdc, function
  pointers at 0xd03428). main asks for exactly these names (main 0x200240).
  The driver reports API version 55.15, and most `nvnDeviceGetInteger`
  answers come from a static limits table (sdk 0xb33de8).
- **Texture layout:** sizes and alignments come from the driver's own pure
  code. It asks the GPU service one thing, the page kind for a format
  (`NvRmGpuDeviceChooseKind`), and reads a few device fields the GPU service
  fills in. Console measurements support 2 multiprocessors, a compute
  scratch scaling factor of 128 and a 64 KiB page. They do not give the
  number of resident warps. The queue-size term, alignment switch, 4 KiB
  queue alignment and availability of compressible kinds remain assumptions.
  The run report gives the basis for each field.
- **Before the first frame:** the game creates 1 device, 1 queue, 231 memory
  pools, 16 textures, 27,402 programs and 2 command buffers. Its 1,765
  distinct shader stages are all found in the RomFS shader files (code and
  control header). The common 288-byte header is only the start of the
  control record.
- **Audio comes first:** the game opens its AudioRenderer before its first
  present (main 0x3bf3f0, through `GetAudioRendererWorkBufferSize`). The SDK
  picks the IPC service when the renderer parameter's execution mode (+44) is
  0 (automatic) and its own in-process renderer
  (`nn::audio::server::AudioRendererManagerImpl`) when it is 1 (manual).
  The game asks for 48 kHz, 240 samples (5 ms), 96 voices and one 6-channel
  device sink, `MainAudioOut`.
- **The in-process renderer:** the SDK's server and software DSP (about 560
  functions) need no IPC, but four pieces of the console are missing from it:
  - nothing calls `AudioRenderSystemManager::Add` (sdk 0x207968);
  - its thread asks for nn priority -8, a system priority outside the NPDM's
    range (the run uses 0, the application's highest);
  - `dsp::Wait`, `dsp::Start` and `dsp::SendCommandBuffer` are empty stubs
    (sdk 0x220510, 0x220470, 0x220500), the DSP's porting boundary;
  - the device sink command (type 0x13) is skipped by the processor, because
    the DSP plays it.

  The server creates its system events in-process (`SystemEventHolderPool`,
  interProcess = false), so a client in the same process gets no handle to
  wait on; the run makes them kernel events. It maps the client's work buffer
  with `svcMapTransferMemory` at random addresses in the ASLR region.
  `AudioRendererHandle` is two words, passed in x0 and x1.
- **Returns through `br x30`:** six hand-written call stubs in main (from
  0x17c390, no FDEs) and one function in sdk (0x5b86b0) end with `br x30`
  after restoring x30, which is a return. The generated code returns when
  x30 still holds its value from entry, and dispatches otherwise.
- **Textures:** NVN texture targets are 0 = 1D, 1 = 2D, 2 = 3D. The driver's
  format table has 48-byte entries at sdk 0xd015f8 (block width and height at
  +8 and +9, bytes per block at +16). The block-linear block shape comes from
  sdk 0x48f9b0. 2D block heights step at 1.5 × the height (15, 31, 63, 127
  rows). 3D blocks are one GOB tall, and their depths step at 1.5 × the depth
  (1, 3, 7, 15).
- **First frames:** the first frame has 1 submit, 2 draws, 11 clears and 23
  textures (two 1920×1080 swap-chain images and a 1600×900 set of render
  targets). Each frame calls `nvnQueueFlush` once. In 30 frames the game
  inserts 76 debug markers and writes texels once.
- **Generated code:** 574 files, 238 MB of C++. A clean build takes about 5
  minutes on 3 workers, at most 340 MB per compiler process. A headless run to
  the first present takes 1.9 s and peaks at 565 MB; 30 frames take 3.4 s and
  peak at 990 MB, most of it heap the game clears. Rendering one 5 ms audio
  quantum takes a median of 40 µs (p99 85 µs).

## Findings from step 4 so far (2026-11-27)

Addresses are sdk offsets unless they name main.

- **Nested command buffers:** `CallCommands` (0x445f00) and `CopyCommands`
  (0x445f50) loop over an array of handles with one helper (0x44563c), with a
  flag of 0 or 1. A frame is one submit of one command buffer that calls 14 or
  15 others, and those call none.
- **Boot frames without rendering:** presents 1–246 have 2–4 draws each
  (likely the logos). Present 247 starts a heavier scene. Draw counts rise
  from 68 to 111 over presents 488–535, and from 536 every frame is identical
  (111 draws, 78 passes), waiting for input. Which scene is which needs the
  references.
- **Counters:** present ~250 reports counter type 1 32 times in one frame.
  The driver treats type 16 as the timestamp (0x47ba6c) and 15 as ZCull
  statistics, and looks every other type up in a table (0xb39c00), so type 1
  counts rendering: samples passed. Vulkan occlusion queries now answer it,
  one per rendering scope after the game's first reset. `run --counters
  zero` is still there as an opt-in diagnostic that writes 0 and says so in
  the report.
- **Shader stages:** the 289 BNSH files hold 33,668 variations and 63,794 stage
  records, but only 10,675 distinct code blobs: 2,593 vertex, 7,219 pixel, 861
  compute and 2 tessellation evaluation. There are no geometry or tessellation
  control stages. The blobs total 5.7 million instructions, and every one
  decodes. There is no fp64, CAL or RET; 1,447 stages use BRX jump tables.
- **BNSH layout:** a variation's program holds six stage offsets (vertex,
  tessellation control, tessellation evaluation, geometry, pixel, compute).
  Each stage gives a control-section offset, a code-blob offset and the blob
  size.
- **Blob layout:**
  - A graphics blob is 0x30 bytes the driver stamps when the program is set
    (0x458c1c), the 0x50-byte program header (SPH), then the code. A compute
    blob's code starts at +0x100.
  - Code comes in 32-byte groups: a scheduling word, then three instructions.
    It ends with `EXIT` and a branch to itself, padded to a 0x100 boundary.
  - The stage's constant bank c1 runs from that boundary to the blob's end.
    The closing group (the branch to itself and NOPs) belongs to the code:
    when the last EXIT's group ends exactly on a boundary, the closing group
    lies past it and c1 starts at the next boundary (395 stages).
- **Control section**. The first 288 bytes of all 63,794 records match
  (magic 0x98761234, version 1, type 16). The word at +12 gives the
  header size. Stage offset +0x1c gives the full control length. The
  SDK chooses the type-16 reader at 0x458470. Its callbacks read fields
  far beyond the common header.
- **Compute group size**. The BNSH reflection data covers all 861 stages.
  Its offset is the u64 at stage +0x68. Words at +0x40 to +0x48 within
  reflection give x, y and z. The NVN control record holds the same three
  dimensions at +0x748 through +0x750. The SDK reads the next word
  (+0x754) into the compute program's shared byte count (0x459df4,
  0x458e38 and 0x479300). All 40 programs without shared operations
  specify zero. The other 821 specify 384 to 15,376 bytes. None of
  their fixed access ends exceeds its allocation. A register can
  increase the address. The largest fixed end is 4,112 bytes.
- **Tessellation**. All four occurrences of the two evaluation stages
  use triangles and fractional odd spacing. SDK 0x4592c4 reads the
  settings at +0x738, with presence flags read by 0x4597cc at +0x868.
  The driver applies the default counterclockwise order at 0x4795dc.
- **Stage numbers:** NVN numbers stages vertex 0, fragment 1, geometry 2,
  tessellation control 3, tessellation evaluation 4, compute 5 (0xb3896c,
  0x46a1b4).
- **Constant banks:**
  - Uniform buffer `i` of a stage is bank `c[i+3]` (BindUniformBuffer,
    0x46a7e0).
  - Bank c2 holds the bound texture handles at `0x20 + 8i`, low 32 bits only
    (0x46b758), and image handles at `0x120 + 8i` (0x46d0d8). A texture
    instruction's 13-bit index field is that offset divided by 4.
  - Storage buffer `i` is a 16-byte {address, size} descriptor at
    `c0[(base+i)*16]`, where base is 0x11 for vertex, 0x51 for fragment, 0x41
    for geometry, 0x21 for tessellation control and 0x31 for tessellation
    evaluation (table at 0xabc0c4). Compute reaches its descriptors from
    0x310 the same way (sdk 0x4728a0 writes them).
  - A compute stage's uniform buffer `i` is also a 16-byte {address, size}
    descriptor at `c0[(0x21+i)*16]` (sdk 0x472780). The compute launch has
    hardware banks c3 to c7 only, so the compiler reads a block of a higher
    binding through this address: 28 compute stages read bindings 6 to 8
    this way.
- **Handles:** `DeviceGetTextureHandle` (0x44f550) returns
  `texture id | sampler id << 20`, with a driver flag at bit 32;
  `DeviceGetImageHandle` (0x44f4d0) returns the image id. Images are
  registered in the texture pool, so an image id is a texture id (the game
  binds image 4504 at file select). The runtime's storage-image arrays are
  therefore as large as the sampled ones (65,536).
- **Mip levels:** the driver chooses level 0's block height from its size.
  Each mip level keeps that block clamped to the level: log2 GOBs tall =
  min(level 0's, ceil log2 of the level's GOB rows), and likewise for
  depth. A 1100×600 BC texture has blocks 16 GOBs tall at level 0, 16 at
  level 1 and 8 at level 2. Computing each level's block from its own size
  instead gives the same storage sizes for many shapes but a different
  layout, and the file-select cards came out in stripes.
- **State layouts:** the driver's own getters fix the bit layouts of the
  blend, channel-mask, colour, depth-stencil, polygon and multisample state
  objects, and of the 4-byte vertex attribute and 8-byte vertex stream states
  nn::gfx fills itself (0x47a1d0, 0x47a340).
- **Textures:** the BNTX containers hold 43,988 textures in 21 formats.
  Of these, 13,959 occur in 937 files starting with BNTX. The
  remaining 30,029 occur in containers inside other files. Check
  the header offset, since names can have multiple extensions.
  - BC formats account for 27,848, BC7 sRGB being the most common.
  - ASTC accounts for 12,768: 6x6 sRGB, 8x8 sRGB and UNORM, and 8x6 sRGB. The
    game creates an ASTC 6x6 texture by present 106.
  - Everything else is uncompressed, mostly R11G11B10F and R16F, many of them
    3D.
- **Pools without CPU access:** `nvnMemoryPoolInitialize` (0x456340) maps the
  game's memory into the GPU service and copies nothing, so the GPU first sees
  whatever that memory holds. The game fills it with texture data before it
  creates the pool. In 1,800 presents the game makes 153 such pools (697 MB) and
  never writes their memory afterwards, so the device-local copy made at
  creation stays current. It also makes 216 CPU-visible pools (140 MB) and 234
  shader-code pools.
- **Format table:** the driver's 48-byte format entries (reached through sdk
  0xd18b60) hold the block size in texels at +8 and +9, bits per channel at +10
  to +15, bytes per block at +16, an sRGB flag at +18 and a normalized flag at
  +19. The normalized flag is set for UNORM formats only, not for the ten SNORM
  ones. NVN formats 65–80 are BC1–BC7; formats above 80 with blocks larger than
  one texel are ASTC.
- **Texture copies:** `CopyTextureToTexture` (0x44e430) takes flags: 0x1
  linear filter, 0x4 and 0x8 mirror the source in x and y, 0x10 in depth. The
  game uses 0x8.
- **The window:** the game presents 1920×1080 `R8G8B8A8_UNORM` textures (NVN
  format 37), so a screenshot's bytes are the texture's own values.
- **Memory on the GPU:** by present 1,800 the game holds 823 MB of VRAM. On
  Windows, device-local allocations count towards the process's private bytes
  (not its working set), so a run's private bytes are about 1.2 GB higher than
  without Vulkan.
- **Shader modifiers the game uses:**
  - Every FADD, FMUL, FFMA and FMNMX word has `.FTZ`; none uses FMZ.
  - FADD and FFMA always round to nearest, but 6,048 FMUL words use `.RZ`.
  - F2F rounds to an integer, nearly always with floor (all but 64 of
    21,894 words).
  - 32-bit integer multiplies are XMAD sequences (XMAD, XMAD.MRG,
    XMAD.PSL.CBCC). No word uses IMUL, IMAD, PRMT, BFI, P2R, CS2R, LEA.HI,
    HMUL2, HFMA2 or HSET2.
  - HADD2 and HSETP2 (180 stages) and LEA.LO (118 stages, shift always 3)
    appear in one fixed form each.
  - Branches test condition codes T and NEU only: NEU in 478 BRA and all
    2,848 CSETP words.
  - All 1,034 VMNMX words (129 stages) are full-word unsigned min-then-min
    (1,029) or max-then-max (5): a three-way minimum or maximum. VMAD and
    VSETP appear only in the two tessellation stages.
  - IADD3's bits 51, 50 and 49 negate A, B and C (envytools agrees). All
    5,305 register-form words have A = RZ with B and C negated, so they
    compute −(B + C); M3a had read those two bits as opcode.
  - SSY and PBK have no guard: the guard field is zero in all 18,349 SSY and
    1,865 PBK words.
  - TLD4 with per-texel offsets packs one signed byte per offset (x0 y0 x1
    y1, then x2 y2 x3 y3). TLD4S with bit 55 clear returns 32-bit floats.
  - Encodings checked against envytools (gm107.c, MIT) on 2026-11-28, after
    the translator and check-alu's evaluator turned out to share several
    misreadings:
    - FADD and FMNMX: A is negated by bit 48 and B by bit 45 (an `a - b`
      sets 45); the abs bits are 46 and 49.
    - FFMA32I: sat 55, negated product 56, negated C 57.
    - FMUL's post factor (bits 41–43): 1, 2, 3 divide by 2, 4, 8 and 4, 5, 6
      multiply by 8, 4, 2. About 28,000 game FMUL words carry one.
    - XMAD with a constant-bank B: B.H1 52, mode 50–51 (no CBCC), extend
      54, PSL 55, MRG 56. 1,024 game words set B.H1 and MRG.
    - SULD, SUST and SURED name their image in the last operand: bit 51
      set, a word of bank 2 at the 13-bit index at bit 36; bit 51 clear, a
      register at bits 39–46. All 1,665 SUST words in the game are the
      register form (R0 to R11, all 2D, formatted, all four components),
      the register loaded from bank 2's image handles at `0x120 + 8i`.
      Before translator m4h.1, SUST read bank 2 at the register number's
      offset, which is a texture handle for most registers, so its stores
      went to the wrong image or stopped the run (599 compute stages
      appeared to read `c2[0x0]`).
    Retranslating after the FADD fix changed 9,742 of the 10,675 modules.
    The rest of the float and integer modifier, compare-code, MUFU-function
    and rounding fields agree with envytools. Before trusting a field the
    check tools exercise, compare it with an independent source: the
    evaluator can share the translator's reading.
- **System values:** the vertex id is attribute 0x2fc and the instance id
  0x2f8. 647 translated vertex stages read the first and 21 the second.
- **Pixel input map:** the pixel SPH lists each generic input component's
  interpolation in 2 bits from bit 192 (0 unused, 1 constant, 2 perspective,
  3 screen-linear). It agrees with all 99,134 generic IPA words, and it, not
  the IPA mode, decides the interpolation.
- **Warp operations:** 817 stages use SHFL, VOTE or FSWZADD. In 816 of them,
  all compute, some run in divergent code, and all 816 need the dispatcher
  loop. That loop keeps the lanes in step, and the modules ask for
  `VK_KHR_shader_maximal_reconvergence`, which the reference GPU offers.
- **Shader translation:**
  - All 10,675 stages translate (2,593 vertex, 7,219 pixel, 861 compute and 2
    tessellation evaluation), and all pass spirv-val. The driver accepted
    the 10,673 built before the device loss; the 2 tessellation stages have
    not been given to it yet.
  - (These counts are of November 27. Since December 22 the 193 pixel stages with a BRX are structured too.)
  - 3,173 are one block, 4,641 are structured and 2,859 use the dispatcher
    loop: 1,447 for BRX, 1,227 for loops with two exits and 185 for
    irregular merges.
  - BRX jump tables are in c1, loaded by `LDC c[1][R+imm]`. Code that only a
    BRX reaches can lie after the last EXIT, so c1 starts at the first 0x100
    boundary where every table names instructions before it.
  - The structured and dispatcher forms agree on every one of the 4,641
    stages both can build. The 545 distinct branch shapes cover the same
    stages, so a check of one stage per shape is enough after a change.
- **Tessellation evaluation:** Mesa's NAK compiler (MIT) gives the meaning,
  and both stages now translate. Per-vertex input `v` is read through ALD
  with a vertex handle from ISBERD of `b0 × b2 + v`, where b0 and b2 are
  bytes 0 and 2 of system register 0x1d (invocation info). ALD bit 31 marks a
  patch attribute and bit 32 an output. The tessellation coordinate is an
  output-flagged ALD of 0x2f0 indexed by the lane id.
  - The four occurrences of the two evaluation stages use triangles and
    fractional-odd spacing. The type-16 reader takes these parameters from
    +0x738 and +0x73c. It reads their presence flags at +0x868 and +0x86c.
    The point-mode and winding overrides are absent. The SDK uses its
    counter-clockwise default in lower-left coordinates. See the
    [Maxwell fields](https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/3d/clb197.h#L376-L389)
    and [Vulkan spacing rules](https://docs.vulkan.org/spec/latest/chapters/tessellation.html).
  - In the first 600 presents the game never calls `SetPatchSize` or sets
    tessellation levels, so the defaults apply (patch size 3, levels 1 are
    assumed). The game has no control stage, so the runtime supplies a
    pass-through one.
- **Warp order:** the dispatcher runs the lanes at the lowest block first. In
  all 817 warp-operation stages, no reconvergence point lies at a lower
  address than a block that leads to it, so this matches Maxwell's
  reconvergence stack.
- **TMML:** the first result is the LOD as signed 8.8 fixed point, unclamped,
  and the second the clamped one, unsigned 8.8 (nouveau's codegen agrees).
- **GPU addresses:** a pool's GPU address is the Vulkan device address of the
  buffer that holds it, so addresses a shader reads from memory (LDG, STG)
  are real. They change from run to run; captures record pool offsets.
- **The GPU fault at present 248:** a translator bug. A multi-word load
  wrote each destination register before computing the next word's address,
  so a load whose destination overlaps its own address registers (such as
  `LDG.E.64 R2, [R2]`) read its later words through an address built from
  the loaded data. 13,879 LDG words in 3,566 stages, and 57 register-based
  LDC words, have such an overlap. The first scene change (present 247) runs
  a compute stage with one, and the wild address faulted the GPU every time.
  Every instruction now reads all its sources before writing any
  destination, and check-mem has overlap cases that fail on the old order.
  The guarded modules always loaded into temporaries first, which is why
  they never faulted.
- **The GPU fault at present 989 (M5b):** in the curtain scene, once in six
  runs. The driver log had the same MMU-fault value (`0x1174_1c813b60`, in
  the ESR's third and fourth words) on every faulting SM, and the same as at
  present 248. A data address would differ between warps, so it is most
  likely the PC of one instruction. The curtain lighting stage
  `376bffd18108` loads a 128-byte light record from a storage buffer at an
  index read from a texture (texel × 255, F2I, × 128), with no carry into
  the high address word, so a texel outside [0, 1] gives a wild address.
  Its SUSTs name registers R6 and R7, which the translator before m4h.1
  read as bank-2 offsets `0xC0` and `0xE0`: the stage's lighting results
  went into the textures bound at slots 20 and 24 (it samples slot 20
  itself), and the sibling stage `561e460eae83` wrote into slots 4 and 8.
  That corrupted sampled textures, but it was not the cause.
- **The GPU resets at scene changes (cause found, M4h):** a guarded run
  reset too, at present 953, with the same ESR value. So that value is not
  a shader's PC: it stayed the same across guarded and plain code, so it is
  most likely a fixed driver address. The driver logs a reset (nvlddmkm 153)
  first and the SM faults after it. The runtime's global texture
  descriptors were keyed by the address of our texture structure. A scene
  change finalizes and re-creates textures by the hundred, and the heap
  gives a new structure the old one's address, so a slot whose view state
  matched kept the descriptor of an image that had been destroyed. The key
  now uses the texture's creation id (runs count 8 such slots by present
  9,700). That was not all of it: resets went on in 1 of 4 runs, and once
  the stall gate let the checkpoints through they named two compute
  dispatches of the scene:
  - Image lifetime (M4j): a sampled texture's or storage image's GPU use
    was noted only when the draw also had to prepare (upload) a texture.
    In steady state nothing needs preparing, so an image's last noted use
    stayed at its first upload, and a texture the game finalized at a
    scene change lost its image while frames in flight still sampled it.
    Every draw and dispatch now notes the use of every image it binds.
  - Early exits before barriers (translator m4i.1): the curtain scene's
    reduction stage `01f7b49eaaee` exits invocations conditionally
    (`@!P1 EXIT`) and then runs more BAR.SYNCs. Maxwell counts an exited
    invocation as arrived; a Vulkan barrier waits for every invocation, so
    the workgroup could deadlock. A conditional EXIT now executes the
    barriers the rest of its workgroup still has ahead (counted along the
    straight path to the end) before it returns. Only 2 stages (4 sites,
    12 barriers) have the shape, and none has a branch between the EXIT
    and a later barrier.
  After both fixes, resets went on in about 1 run in 4 to 7. A device loss
  is reported through a stall gate (no timeline progress for 750 ms:
  recording waits) and the checkpoints; after a hang the driver sometimes
  never answers the `VK_EXT_device_fault` query.
- **What the fault lines say (D1):** every reset since the first has the
  same ESR words (`0x1c813b60`, `0x1174`). That held for two different
  pinned stages, for gpu-av runs (every shader rebuilt by the layer), and
  across three translator versions that changed the stage's code. So the
  address identifies no shader. Most likely it is the driver's trap or
  preemption handler, faulting while the hung channel is torn down: the MMU
  fault follows a hang, it does not cause it. With `--gpu-sync submit` the
  run stops by name at a 500 ms wait before the OS resets the GPU, and the
  checkpoints pin the command. Five pins (core validation at 970, submit
  mode at 984 three times and at 986) were a middle dispatch of the five
  per present of the mip-chain stage `01f7b49eaaee`; one (985) was the
  lighting stage `3b07dd70f145`. Waiting before every dispatch, or after
  every command, never hung (0 of 5 runs).
- **Image size queries (M4l):** GLSLC compiles `imageSize` to a TXQ of the
  image handle (bank 2 at `0x120 + 8 i`). The translator sent every TXQ to
  the sampled arrays and the type table, which the runtime fills only for
  texture handles, so the size of every image was 0 (a null descriptor).
  The mip-chain stage bounds its stores by those sizes, so it never wrote
  mip levels 1 to 3 (it reads level 0 of a 128x128 RGBA8 texture and writes
  levels 1, 2 and 3 through three image views). A TXQ of an image handle
  now queries the storage image, whose array the image half of the type
  table names; the runtime writes that word with the storage descriptor.
  Image views are now made of one level (an NVN view of levels 1 to 3 bound
  as an image accesses level 1), and an id whose view class changes gets a
  null descriptor in its old array. Four stages (eight sites) have such a
  TXQ. At present 970 the five textures' levels 1 to 3 now hold the
  reduced image (they were all zero).
- **Exits before barriers, again (M4m):** m4i.1 made the invocation that
  leaves through a conditional EXIT execute copies of the barriers its
  workgroup still had ahead, in its own branch. Those barriers sit in
  divergent control flow, which SPIR-V leaves undefined; the driver may
  compile them as aligned barriers that expect the whole warp, and in the
  mip-chain stage the odd lanes of every warp leave. In the structured form
  the leaving invocation is now marked dead (a function-local flag) and
  goes on with the others: every instruction after the EXIT runs only
  while the flag holds, and every invocation executes the stage's own
  barriers in uniform control flow. All four sites take this form; the
  dispatcher form still adds copies, and no game stage needs it.
- **A trap while testing M4l and M4m:** the runtime's cache of driver
  binaries names a binary by the game's stage hash and the translator
  version, not by the module's content. Runs made under an unchanged
  version used the old binaries, so the first series "with" the fixes (1
  hang in 6, then 2 in 10) tested neither. The version now changes with
  every change of module content (m4m.1).
- **Open: the scene-change hang (2026-11-28, after m4m.1).** Status: likely
  fixed, not proven.
  - Measured: `--gpu-sync submit --gpu-sync-from 940` on the scripted path
    to present 1,100 hung in 5 of 24 runs before m4m.1 (always at presents
    970 to 986) and in 0 of 8 after it. Waiting before every dispatch or
    after every command hung in 0 of 5 runs before m4m.1.
  - Every pinned hang but one was a middle dispatch (the second, where the
    index was checked) of the five mip-chain dispatches `01f7b49eaaee` of a
    present, which read texture 4709 and its image ids 4551 to 4554. One
    run (present 985) pinned the lighting stage `3b07dd70f145` (1600x900,
    samples the open scope's colour and depth targets, four new 3D
    textures and a cube; reads storage buffers through device addresses).
    m4m.1 changed nothing in 3b07dd70f145, so if hangs come back there,
    start with it.
  - Ruled out by runs or by reading: per-command-buffer ring and descriptor
    pool reuse (it waits for the slot's last submit), barriers between
    commands (every command is fenced by a full memory barrier), deswizzle
    and ASTC bounds, uploads and copies past their buffers, occlusion query
    slots, a later bind of the image ids as textures (none in 7,014 and
    9,352 parsed binds), core validation (no VUID before a loss), the
    lifetime check (clean in one stop run to 1,100).
  - If it recurs: run the series above (about 45 s a run; a hang stops by
    name before the OS resets the GPU, and `vulkaninfoSDK` is run once
    after it) and look at what the stop text pins. A hang that waits only
    in submit mode and never in before-dispatch mode needs work recorded
    ahead of the running dispatch: descriptor writes to other slots of the
    update-after-bind set, deferred destroys on the completion thread,
    shader object creation, memory allocation. Next experiments: (1)
    `--lifetime-check` in submit mode, ten runs (it delays every destroy by
    240 presents); (2) a mode that submits before each dispatch without
    waiting, to tell the command-buffer boundary from the recording ahead;
    (3) plain runs through the window, ten, to measure the rate the player
    sees.
- **Hangs in play (2026-11-29):** the user saw a handful of device losses after
  the 750 ms stall in long play sessions. At present 16,278 the last frame
  recorded held four dispatches of the mip-chain stage `01f7b49eaaee` (the
  stage of most pins above), but nothing said what the GPU was running: the
  user-mode driver crashed (a write to 0 in `nvoglv64.dll`) while it was
  asked for its checkpoints and fault report, before either reached the
  file. Play through the window now writes GPU breadcrumbs
  (`VK_AMD_buffer_marker`, which the RTX 5060 Ti driver 621.40 offers): per
  noted command, its number when the front end reaches it and when every
  command before it has finished, in host-coherent memory that the stall
  gate and the loss read without a driver call ("every command before #N
  had finished": #N is the hung command). The checkpoints are written to the
  file before the fault query. Unpaced at the title screen the markers cost
  about a tenth of the frame time (1.58 against 1.76 ms median), so headless
  runs leave them off.
  - The first pin (present 2,855, after a save was loaded): the breadcrumbs
    and the driver's checkpoints agree on draw #2053568, the first of 13
    quads in a 1600x900 scope right after a texture clear: vertex stage
    `0f79b3cb7821`, pixel stage `142df96294c8` (`change_layer.bfsha`). The
    pixel stage ray-marches: a loop from 0x6f8 to 0x838 samples texture slot
    0 each step, counts R39 up by 1.0 from 1.0, and ends when the sample
    crosses the ray or the count reaches R38 = min(R29, 0.9 x max(width,
    height)), the size coming from two TXQs of slot 0. A float count stops
    moving at 2^24, so a bound that large, or one the comparisons never meet
    (NaN), never ends. Which input runs away is not known yet: the stall
    report now also names the hung command's textures (id, format, size,
    levels) and the first 64 bytes of its uniform buffers. The driver's
    `VK_EXT_device_fault` query crashed it again (after the checkpoints).
  - The second pin (present 1,108): the same draw, the first of the 13
    quads; slot 0 was texture 7794 (NVN format 78, 84x106, 7 levels), so a
    right size query bounds the march near 76 to 95 steps. With Maxwell's
    FMNMX (the operand that is not NaN) the bound stays finite whatever the
    uniforms hold, and both loops (0x778 to 0x838 and 0x890 to 0x950: the
    disassembly prints branch targets 0x80 low) end; only a NaN or a bound of
    2^24 or more runs them away. Words 6, 7, 14 and 15 of the vertex stage's
    c7 held odd values (0x0d5ff337, 0x1ce4010f, 0x3426f237, 0xf0f0fe40)
    where another draw of the same layout has zeros, and the bound reads
    c7[0xb8], past the 64 bytes kept. A stall now writes
    `data/local/reports/gpu-hang.txt`: every uniform buffer of the hung
    command in full, and whether its pool is CPU-visible (the GPU reads those
    bytes) or device-local.
  - The third pin (present 1,019): the same first quad again (slot 0 texture
    7792, 84x106 BC7 sRGB). No `gpu-hang.txt`: the recording thread was itself
    waiting on the GPU (`vkWaitSemaphores`), so it never reached the stall
    gate, where the file was written. A closer reading of the stage:
    - Both loops are bounded as translated: L1 continues on
      `FSET.BF.LT.CC RZ, R39, R38` with `@!P0 BRA CC.NEU` (Z clear: the
      compare held), L2 on `FSETP.GE`, and R38 = min(R29, 0.9 x min(w, h))
      with FMNMX's NMin (the predicate field decodes to PT: min). At most
      about 76 steps each.
    - Before m4n.1 it used the dispatcher because the second loop had two
      exits. The TEXS instructions inside the two loops sample level zero.
      The stage also uses implicit-LOD samples later.
    - Its `TEX.B` at 0x2f68 takes the handle from bank 2 (slot 13 or 28) or
      from a storage buffer: `LDG.64` at 0x1288 from c0[0x540] (pixel storage
      slot 3) at offset 0x770 or 0x7f0 (record 14 or 15 of 128 bytes, by
      c7[0x60]). That id can be any entry of the global arrays.
    - Every loss so far crashed the driver in our `VK_EXT_device_fault`
      query (a write to 0 in `nvoglv64.dll+0xeaacfc`): the second call
      passed the driver's `vendorBinarySize` back with no buffer for the
      binary. It now passes 0, and the counts go to the file first.
    - The completion thread writes the breadcrumbs and `gpu-hang.txt` the
      moment it sees the stall. The file now also holds each stage's storage
      buffers (the handle records), all of the command's textures (16), and
      every non-null entry of the global texture and image arrays with
      whether its texture is still alive: a bindless read of an entry whose
      texture is gone reaches a destroyed view, which faults the GPU.
- **Brightness screen (2026-12-26, graphics audit N2).** The original
  report stopped at present 34,003. Opening Brightness from the pause menu
  reproduced the stop at present 1,300 on a copy of the save. Pixel shader
  `302a362a7ddf` in `filter.bfsha` makes an unconditional filtered read at
  `0xb0` using slot 0. Texture 2580 uses sampler 0. The earlier audit only
  saw that sampler number on direct texel fetches, which need no filter.
  - [Switch device constants](https://github.com/open-ead/nnheaders/blob/master/include/nvn/nvn_DeviceConstantsNX.h)
    reserve 256 sampler indices for the driver. The game's own
    `SamplerPoolInitialize` at SDK `0x45c8a0` fills the first two. It calls
    the descriptor encoder at `0x47d3a0` twice and writes 32 bytes per slot.
    Both use linear filtering without mipmaps and clamp all three axes to
    the texture edge. The constants at `0xa9e630` and `0xa9e640` select
    1× and 2× anisotropy respectively. The texture pool initializer at
    `0x4600d0` has no such writes.
  - [Sampler pool creation](../src/graphics/nvn_texture.cpp#L479) now uses
    the translated SDK builder functions and publishes both entries through
    the normal registration path. A capture at present 1,340 confirmed that
    the draw read texture 2580 with registered sampler 0 and the expected
    filter, wrap modes and 1× anisotropy. The preview darkened with Left and
    returned to its original brightness with Right. Closing and reopening
    the screen succeeded. The 30 Hz test completed 1,720 presents with zero
    core validation errors or warnings. The threaded 120 Hz test completed
    6,500 presents and opened the screen twice. In both runs the measured
    preview brightness returned to its original value after adjustment.
    A separate startup check compared both built-in samplers with the SDK
    values, including the second sampler that this screen does not read.
- **Petal Meadows shop entry (2026-12-26).** At present 42,316 the game
  requested conservative rasterization, which includes pixels a triangle
  only touches. The RTX 5060 Ti advertised the [Vulkan extension](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdSetConservativeRasterizationModeEXT.html).
  Device creation omitted it, so the draw's new support check always failed.
  The renderer now enables it when available. A debugger set one NVN enable
  command in each of two runs, 350 presents at 30 Hz and 920 at 120 Hz with
  the recording thread active. In both, Vulkan received overestimate mode
  and then disabled mode. Core validation reported zero errors and warnings.
  These runs exercised the state change independently of the shop route.
  The earlier audit sample had only exercised the disabled state.
  - **Heap corruption during shutdown.** Reproducing the same renderer stop
    in the previous play build showed two threads destroying the same SDL
    audio stream, followed by Windows error `0xc0000374` in `RtlFreeHeap`.
    The recording thread cleared the open format before destruction finished.
    The window loop saw the outstanding format request, tried to reopen the
    output and closed the stream again. Shutdown now waits for the current
    window update and prevents further updates before closing audio.
    In five forced failures at 120 Hz, each run destroyed the stream once
    and wrote a complete report with the original renderer error.
- **Item shop GPU fault (2026-11-29, m4n.1).** After taking the pipe from
  Rogueport Sublevel One to the surface and entering the shop, draw #646572
  at present 995 stalled. The driver reported an invalid read. The shader's
  two possible storage-buffer records fit inside the captured binding, and
  both contained a zero texture handle.
  - An isolated draw on the RTX 5060 Ti reproduced the invalid read with
    the original pixel shader, the captured pixel uniforms and storage
    contents, a fresh storage-buffer address and a synthetic 84×106 texture.
    Changing only the pixel shader to the structured translation completed
    the draw. A repeat under Vulkan core validation completed 16 draws with
    no validation errors.
  - The translator now follows branches through loops when finding where
    paths rejoin. Instructions specific to one break path stay inside the
    loop. Shared instructions run after the paths rejoin. The shop shader now
    has two SPIR-V loops, down from 33 in the dispatcher translation.
    All 10,675 stages validated. The two translations agreed in the GPU
    control-flow check for the shop shader and all 733 structured branch shapes.
- **Reflection GPU fault (2026-11-29, m4n.2).** At present 14,658 the GPU
  reported an invalid read during draw #9576384 (`reflection.bfsha`, pixel
  stage `fec1404f7c4e`). At 0x2298 the shader puts texture handle 260 in
  R21 only when P0 is true. The fetch at 0x22a8 has the same predicate.
  The old translation always fetched, using the previous contents of R21
  for pixels where P0 was false. The descriptor table still contained 1,523
  entries for retired textures. The report did not identify which entry faulted.
  - A GPU check isolated those two instructions with alternating predicates
    and valid test textures in both slots. Before the fix, all 64 disabled
    invocations fetched. After the fix, zero fetched and all 64 enabled
    invocations returned the expected texel. Inverting the predicate gave
    the same counts.
- **Crash forensics:** when the user-mode driver crashes before the device
  is reported lost, the crash file also asks for the checkpoints and the
  `VK_EXT_device_fault` report from a helper thread (3 s limit). At present
  992 the driver did not answer in time.
- **Debugging tools (D1, Sonnet):**
  - `run --vk-validation core|sync|gpu-av` loads the Khronos layer with the
    mode set through `VK_EXT_layer_settings`. `vulkan.validation.records`
    lists each distinct message id with its count, presents, the command
    being recorded, objects and text; the first messages also go to the
    forensics file. gpu-av cannot instrument a shader made from a driver
    binary, so that mode builds every shader from SPIR-V and runs the layer
    in safe mode. No run so far has produced a VUID.
  - `run --gpu-sync submit|command|before-dispatch|after-dispatch
    [--gpu-sync-from <present>]` waits for the GPU at that granularity and
    stops by name (stages, buffers by pool and offset, textures and images,
    the driver's checkpoints) before the OS resets the GPU. Waiting changes
    the timing of the recording, so it can make a hang vanish. Transfers,
    uploads, rendering scopes and pool fills are noted as commands.
  - `run --trace-commands <from>[-<to>] [--trace-stage <prefix>]` writes what
    each draw and dispatch binds, with the first bytes of its buffers.
  - `run --lifetime-check [stop|count]` records every finalized pool,
    texture and descriptor pool as dead, delays the real destruction by 240
    presents, and stops by name on (or counts) any later use.
    The previous 3,600-step mapping lifetime is gone. The SDK closes the
    mapping at pool finalization (0x4564b0, 0x4566dc, 0x4625f4). In a scene
    transition the renderer had kept resolving the previous model's bank 8.
    All 32,336 traced draws selected rigid transforms (bank 10, byte 48
    was zero) and skipped those matrix loads. Queue state now drops every
    binding in the closed range. `--shader-guard` checks for an executed
    load through an invalidated uniform slot. See the
    [trace and replay](graphics-accuracy-audit-2026-12-25.md#why-the-old-pool-lookups-disappeared).
  - `run --time-scale <x>` runs the guest's clock x times as fast (counter,
    sleeps, waits, vblank, audio, movie sync). Inputs keyed by present land
    on the same scenes from about present 600. The opening movie of a new
    file takes Plus (and the boot's short opening takes A) to end early
    ("Opening skip", below; `run --skippable-opening off` is the game as it
    shipped), and at 4 most of its presents are late.
  - `shader --check-enc` builds words from envytools' bit positions and
    compares the translation with models of each instruction's intent. It
    disagrees on forms the game does not use: `BAR.SYNC n` for n > 0 is read
    as barrier 0, HSETP2 with FTZ and SUST dimension 1 (a buffer image) are
    translated rather than declined, and the HADD2 and HSETP2 swizzle codes
    0 and 1, the LOP result modes 1 and 2, the SHF.R signed bit and the F2F
    and F2I immediates are read differently. It found the SHF.L error (m4j.1).
  - A stop's text is read with checked reads. A fault inside a report, or a
    report that blocks for 45 s, ends the process with a minimal run report
    (`"degraded": true` and the phase). The host has debug info
    (`build\release\*.pdb`): `llvm-symbolizer --obj=build\release\ttyd-tool.exe
    --relative-address --demangle 0x<rva>` turns a forensics line's
    `ttyd-tool.exe+0x<rva>` into a function and line.
- **Bounds:** texture handles the runtime didn't write at a constant c2
  offset (6,511 sites in 2,672 stages) are clamped to a reserved null
  descriptor. Dynamic local-memory accesses (1,036 sites in 74 stages) and
  shared-memory accesses (17,589 sites in 821 stages) read 0 or do nothing
  past their arrays. In 600 guarded presents, no index or offset went past
  its array.
- **Integer vertex attributes:** some draws feed UINT or SINT attribute
  formats to vertex stages, which then read the raw integer. The runtime
  makes a variant of the stage with those inputs declared as integer
  vectors (4 variants in 600 presents). Some pixel stages read a location
  their vertex stage never writes (102 draws in 600 presents); the vertex
  variant then writes 0 there.
- **Denormals on the reference GPU:** the driver (621.40) offers neither the
  flush nor the preserve mode for 32-bit floats, and in practice flushes
  everywhere. `.FTZ` is written out in each module. Skipping flushes of
  values already known to be flushed saves 25 % of the SPIR-V (1.60 GB
  instead of 2.14 GB) and 26 % of driver time.
- **Driver compile time:** building all 10,673 stages from scratch takes
  1,771 s on one thread (150 ms each) and 741 s on three. NVIDIA's disk cache
  does not keep a set this large. ttyd-tool records which modules passed,
  keyed by their hash, the translator, the validator and the driver, so a
  rerun takes about 20 s and builds only what changed (plus a fixed 1-in-32
  sample).

## Findings from step 5 so far (2026-11-28)

- **Controller:** the game asks for the styles FullKey, Handheld and JoyDual
  on the ids No1 and Handheld (main 0x3119ec). It reads the buttons and both
  sticks of `GetNpadState`, and its button bits are the SDK's (A bit 0
  through Down bit 15, main 0x311b8c). It imports no touch-screen function.
  The binary has no threshold for the virtual stick-direction buttons (bits
  16 to 23). The game copies them into its pad flags (main 0x311c8c) and its
  menus test them together with the D-pad (main 0x9ae804, 0x9af128,
  0x4b354c). The input core sets them at half range; the console's own
  threshold is unknown.
- **Save commits:** a commit copies the working tree, flushes every file,
  writes a completion marker, then swaps the trees with two renames. At the
  next start, a stop at any point leaves the old save or the whole new one.
  When another program has the save open Windows refuses those renames, and the
  files go in one by one instead, each by its own atomic rename (save_tree.h).
  The game never looks at the result of a commit, so a failed one is counted
  and shown by ttyd.
  Play keeps its save in data/user/save and runs keep theirs in
  data/local/runs/save.
- **Reference catalogue:** `knowledge/references.json` lists the reference
  frames. It is curated by hand and never generated, and `extract` and
  `census` leave it alone. Each entry gives the video URL and timestamp, the
  resolution, the mode, the scene, the save and inputs that reach it, the
  local file under screenshots/, the present or scenario it is compared
  with, masks and tolerance overrides. The format is defined in
  src/diagnostics/compare.h. `ttyd-tool compare` allows for video blur,
  limited colour range and a shift or scale of a few pixels; its default
  tolerances (mean error 6, 2 % bad pixels, PSNR 26 dB) are still to be
  calibrated.
- **Audio output:** the renderer's first device sink gives one quantum of
  240 frames of 16-bit audio at 48 kHz every 5 ms. The game's sink has 6
  channels (5.1), but the SDK folds them to 2 before it for a stereo output
  (the game's coefficients are 1 for front and back, 0 for centre and LFE,
  main 0x18eeb0), so the first two are the whole mix and the rest silence.
  Only those two are taken. Sending all six made SDL fold them again, at 0.29
  of the level (-10.6 dB), until December 2026. In play they go through
  a lock-free ring to an SDL3 audio stream, with about 3 quanta (15 ms) of
  latency in tests on SDL's disk driver, bit for bit. A real device has not
  been tested yet. At start the renderer delivers its first quanta faster
  than real time while it catches up with its clock, so a ring bounded at 3
  quanta drops one or two of them.
- **Settings:** `data/user/settings.json` holds the game-file and key
  locations, display, docked or handheld, the language (the 13 the NACP
  lists), audio, the key and gamepad bindings, the enhancements behind the
  one Original switch, and the advanced view. Any invalid field falls back
  to its default with a note, and saves are atomic.
- **Movies:** main imports 26 `movie::` functions from subsdk0: the start-up
  pair `SetAllocator` and `SetCoreMask`, `GetThreadPriority`, 14 `Buffer`
  members, the `MediaData` constructor, destructor, `FindString` and
  `FindInt32`, and the `Extractor` and `Decoder` constructors. Everything
  else goes through the two objects' vtables.
  - Objects: `Buffer` is 64 bytes (offset, size, two data words, an
    owns-memory byte, capacity, a 64-bit time in microseconds, the data
    pointer and two GPU words); a copy is deep for an owning buffer and
    shared otherwise. `MediaData` is one pointer to a table of named values.
    `Extractor` and `Decoder` are 16 bytes: a vtable pointer and the
    library's state. The game allocates them and deletes them through the
    vtable's deleting destructor, which frees with the allocator given to
    `SetAllocator`.
  - Order: the game loads the whole file itself and hands the bytes to
    `Extractor::SetDataSource(const void*, int)` (container type 3, WebM).
    For each track it reads seven keys (`mime`, `bit-rate`, `frame-rate`,
    `channel-count`, `sample-rate`, `width`, `height`) and creates a decoder
    only for VP9 and H.264 video and Vorbis audio, so an Opus track is never
    played. Then it starts one extractor thread per track, one event thread,
    and the decoders.
  - Decoding uses MediaCodec-style buffer indices. The library signals four
    `nn::os` events the game registers (input free, output ready, format
    changed, error). The end of the stream is an input buffer with flags 4,
    answered by a last empty output buffer with flags 4.
  - Output: video is NV12 with the pitch equal to the width (`w*h*3/2`
    bytes), which the game copies into a luma and a chroma texture and
    converts in its own shader. Audio is interleaved 16-bit PCM in chunks of
    up to 32 KiB, each stamped with the time of its first sample.
  - The native player (FFmpeg) decodes on the game's own track threads.
    `opening.webm` plays in real time with 0 errors; the picture runs a
    steady 200 ms behind the audio the game has taken, without drift, which
    is the game's own pacing.
- **Fibers:** the scene code after the opening movie uses `nn::os` fibers.
  The SDK switches them with one assembly function
  (`nn::os::detail::DispatchFiberContext`, sdk 0x12f614). It saves x19 to
  x30 and q8 to q15 as a 0xF0-byte frame on the fiber's stack and swaps
  stack pointers through `FiberType + 0x50`. Translated code keeps its frames
  on the host stack, so the runtime runs each fiber on a host fiber of its
  own on the same thread and writes the same frame. A fiber can only be
  resumed on the guest thread it last ran on; switching from another thread
  stops the run by name.
- **Debug captures (2026-11-28):** F9 in `ttyd` takes a frame capture
  (graphics/vk_framecap.h) and F10 a performance capture
  (diagnostics/perf.h), into `data/local/debug`; `run --frame-capture <n>`
  and `--perf-capture <n>[:<frames>]` take them headless, and `ttyd-tool
  frame` / `ttyd-tool perf` read them.
  - Ownership is found on the GPU (shaders/capture_diff.comp): after each
    command, its region of each image it writes is compared with a shadow
    copy, so only the results come back. A 932-command frame of the
    opening movie stalled the game 112 ms (10.9 GB compared on the GPU,
    0.58 GB read back); reading every command's targets back to the CPU had
    taken about 16 s and 11.7 GB. The files take about 12 s more on a
    thread of their own (about 100 MB).
  - A copy of the depth aspect of `D24_UNORM_S8_UINT` gives 32-bit words
    whose top byte is undefined: two copies of the same depth image differed
    there. Only the low 24 bits are compared and decoded.
  - A texel's owner is the last command that changed its value. The title
    screen redraws most of the picture with the values it already holds, so
    a pixel's chain goes on through the last command whose region covers it,
    marked as assumed.
  - First profile, play mode, title screen (present 551, 150 frames): the
    cadence holds; the game's main thread (`MainThread`, which also records
    the GPU commands) is busy 15 ms of each 33.3 ms frame (draw recording
    5.9 ms, descriptors 2.9 ms, present 1.5 ms, command translation 1.3 ms),
    the GPU 6.7 ms. Hot runtime functions: `nvn_programs_report` (the
    per-present frame summary of graphics/capture.cpp, written in play too)
    0.76 ms, `nvn_pool_at_gpu` 0.73 ms, heap frees 0.69 ms, the
    `note_value` statistics map 0.46 ms. Headless at present 400 the main
    thread needs 4.1 ms and the GPU 2.4 ms. A sampler suspension costs about
    19 µs.
- **Bindless texture handles (2026-11-28):** 2,672 of the 10,479 stages the
  game sets have a texture instruction in a bindless form (TEX, TLD, TLD4,
  TXD, TXQ or TMML with the handle in a register). The handles come from the
  game's own uniform buffers, not from the driver's bank 2: the lighting pass
  of the boat scene loops over up to 32 lights (count at c14[0x710]) and
  samples each one's projector texture through the handle at c14[8 i]; the
  floor reflections (shaders/reflection.bfsha) fetch the G-buffer and the
  depth-stencil through the handles at c14[8], [0x10] and [0x18] (pool ids
  258, 260 and 262; the high word of each 64-bit handle is 1). The runtime
  bound only bank 2's handles, so such a read found whatever an earlier draw
  had left under the id: text-like garbage on the sea, streaks under Mario
  and Luigi's reflections, coming and going with what was drawn before. A
  draw with such a stage now makes the global arrays hold the whole texture
  and sampler pools (vk_draw.cpp bind_pools): about 3,580 textures at the
  opening, 13 ms when the pools change, about 0.46 ms per command buffer
  otherwise (1.6 per frame in the prologue). Walking the pools must never
  read the game's NVNtexture storage (a stale registration's storage can be
  freed memory) and must not keep texture pointers across a finalize (they
  are deleted at once). It holds the runtime's texture lock while it touches
  textures: another guest thread can finalize textures while the render
  thread records, and `ensure()` on a texture being detached wrote into
  freed memory (heap corruption at present 5161 of a play session).
- **Movie sound (2026-11-28):** the movie player plays its decoded PCM
  through an `nn::audio::AudioOut` (opened at main 0x845d90, next to the
  32 KiB PCM buffers at 0x84756c), not through the renderer. Its frames are
  now mixed into the renderer's quantum (bind_audio.cpp
  mix_audio_out_locked); the opening movie gives about 2.7 million frames
  at 48 kHz stereo.
- **Frame capture fixes (2026-11-28):** the uniform buffer heads were never
  read back: `f(g(..., v), std::move(v))` moved the vector before `g` filled
  it (Windows evaluates arguments right to left). A draw can keep a uniform
  binding into a pool the game finalized; the capture notes it instead of
  resolving it (which stopped the run).
- **Petalburg cloud shadows (2026-11-30).** Moving toward the inn switches
  the cloud draw from an indexed volume (`6e2c5a355e30`) to a full-screen
  triangle (`25275847b1c8`). Both use pixel shader `0d6025e2881a`, which
  divides the projected X and Y by W to locate the ground in the depth
  texture. The triangle exports only X and Y. Initializing its unwritten W
  to zero broke the projection. With vertex outputs initialized to
  (0, 0, 0, 1), a headless walk toward the inn switched shaders at present
  1055. At present 1095 the triangle changed 132,788 pixels in the ground
  shadow mask.

## Findings on higher frame rates (2026-12-01)

- **The game's logic is frame-locked.** `ttyd-tool run --present-interval 1`
  lets the window flip every 60 Hz vblank. The game then presents at about
  60 fps, and every scene transition of the no-input boot happens at the same
  present number as at its own interval 2 (presents 244/243 and 487/484). The
  243 frames between them took 4.4 s instead of 8.3 s: the game runs at
  double speed, with no catch-up.
- **The interval is a constant of the graphics manager.** The game's present
  wrapper (main 0x204714, called from the frame function main 0x30dcac) reads
  the interval from its graphics manager (`+0x7448`, set to 2), asks
  `nvnWindowGetPresentInterval` once per present and sets it only when it
  differs. Writing 1 into that field as well (so the game believes it chose
  60 fps) changed nothing: transitions at presents 242/486. No timestep comes
  from it.
- **Clock reads.** The game module reads the system counter through
  `nn::os::GetSystemTick` (43 call sites). Its time task (main 0x2e7750) uses
  `nn::oe::GetProgramTotalActiveTime` instead: it measures the time since its
  last run and rounds it to 60ths of a second, 2 to 4 of them (more than 14
  count as 2). That is the time step of scripts, text and fades, so the game
  makes up for a slow frame, but never runs slower for a fast one. See
  [the game's own counts](#the-games-own-counts-2026-12-22).
- **So:** real frames above 30 fps need the simulation kept at 30 Hz and
  extra frames drawn between updates with interpolated camera and object
  transforms (the approach of the N64 recompilations), or the frame-step
  constants of every system found and halved. Image interpolation is the
  fallback (a frame of latency, artifacts on the paper sprites and the UI).
- **The update/draw split (2026-12-01).** The main loop main 0x2e6d5c runs
  about 30 tasks per frame in priority order through their run method
  (vtable slot 2, the call at main 0x2e6e54). Most are wrappers (main
  0x2e7428) of a delegate whose thunk tail-calls the work. The render task is
  main 0x30dcac. In order, it acquires the window texture (main 0x206b68),
  sets up and waits on its syncs (main 0x1fe2xx, 0x1ff320), builds the
  scene's draws with the gfx::ParallelManager workers (main 0x3492ac),
  submits (main 0x204668) and presents (main 0x204714). In the user's
  1,077-draw scene it takes ~9.4 ms of the ~13.6 ms main thread, ~6.3 ms of it
  our NVN translation of the submit. The largest update task is main 0x2f2670
  (~2.5 ms).
- **The render task can run alone.** `run --present-interval 1
  --render-twice` hooks the task call (dispatch site hook, cpu/dispatch_hook.h)
  so that every other pass of the loop runs only the render task (the one
  whose run presents). The game then presents at 60 fps at its normal speed:
  transitions at presents 487 and 967, 8.3 s apart as at 30 fps. Each
  render-only frame is bit-identical to the frame before it (frames 701 = 702
  and 703 = 704; each update changes the picture, 45 to 47 dB). So drawing
  advances nothing: the render-only pass is where an interpolated state can be
  drawn.
- **The camera (2026-12-01).** Found from a headless walk in Rogueport (the
  user's save through `run --save`, then the stick; the camera pans x 18.5 to
  22.3 over game frames 1150 to 1167). The view constant bank c8 (a ring of
  0x140-byte buffers, a new one each pass) holds view then projection; c5
  (one fixed buffer) holds view, inverse view and more. Their source is a
  heap matrix set: a 16-byte header, then 4x4 column-major view, inverse view
  (its translation is the camera position), projection, view-projection and
  one more matrix. One update task (delegate thunk main 0x329fec, not the
  render task) writes the set every frame. The render task copies it into
  the c8 ring one pass ahead (the draws submitted in pass N use the c8 written
  in pass N-1). The pointer path from that task is task `+0x98` → `+0x340`
  → `+0x8` (a camera manager; a second camera's set is at its `+0xb8`) → the
  set. Heap addresses vary between runs.
- **Camera blending works.** With `--render-twice`, writing the midpoint of
  the previous and new matrix sets into the block before the update pass's
  render task, and restoring it after, made c8's view move every present in
  half-steps (x −18.5, −18.6875, −18.875, −19.1, …). The game's own camera
  trajectory stayed identical to a normal run's: no feedback into game
  logic. Still to do: c5 is written on the update side and keeps whole-frame
  values; object transforms (Mario, partners, NPCs) are not interpolated, so
  a followed character would judder on screen against the smooth camera; the
  set must be located by its pointer path. The experiment code is in
  data/local/debug/camera-hunt-2026-12-01.patch (local, not committed).

## The frame-rate framework (2026-12-01)

- **What it is.** `run --frame-rate <hz>` (a multiple of 30; 30 installs nothing) and the settings' Enhancements page (Original off, 60 or 120, read at start) make
  R = hz / 30 render passes per game step (src/graphics/frame_rate.cpp). The hook on the main loop's task call (main 0x2e6e54) runs every task in the first pass of a step
  and only the render task in the other R-1; the others answer "still running". The window's virtual vblank is 60 R Hz and the game's own present interval (2) is kept, so
  a present follows every 1/(30 R) s, and every interval the game might set keeps its proportion. `--present-interval` forces an interval in the
  vblanks of that clock; `--render-twice` is `--frame-rate 60 --interpolation off`. The back end asks `frame_rate_passes()`, `frame_rate_interpolating()`,
  `frame_rate_pass_number()` (one per present, counted from 0) and `frame_rate_pass_index()` (0 for the pass that ran the update); `nvn.frame_rate` in the run report
  counts steps, render-only passes and skipped task runs. `nn::vi` is never asked for a vsync (the game makes four calls only), so the 60 Hz clock is the window's alone;
  the performance capture's cadence is the interval times that clock.
- **The game keeps its speed.** The no-input boot (paced, whole run with its start-up), 490 steps: 24.2 s at 30 Hz, 24.7 s at 60 Hz (980 presents) and 25.4 s at 120 Hz (1960 presents). The windows at
  steps 100, 243 and 244 (the book of the opening, then the transition) are bit-identical to the 30 Hz run's, in the update pass and in the last render-only pass, at R = 2
  and 4 (the opening movie is clocked by the audio, so a later step of it differs by the wall time: step 300 is a few frames further).
- **Render-only frames are nearly, not exactly, the frame before.** In the Rogueport walk (the user's save) the update pass and the next pass of R = 2 differ in a handful
  of pixels (PSNR 79 to 83 dB, at most 21 levels in a channel), the save block's animated shading among them: some effects read the system tick. The same scene
  at 30 Hz is not reproducible from run to run either (two runs differ by 38 to 46 dB at the same step), so pixel identity across runs holds only in the movie scenes.
- **Speed limit of the renderer.** Headless, 120 Hz holds in the Rogueport pan but with an every fourth pass of 13 to 14 ms (the update pass) against the 8.33 ms
  cadence (perf capture: median interval 8.60 ms, p95 13.2, p99 14.2; main thread 4.95 ms and GPU 4.0 ms at the median). In play (a window, FIFO or mailbox, the same
  result) 60 Hz holds (60.1 fps shown, none dropped, 17 late flips in 1,504 presents) and 120 Hz does not through the boot: about 81 fps, 23 game steps per second,
  1,326 late flips of 2,324 (the average pass takes 12 ms there). The display thread draws every flip it is given (frames received equal images
  presented, none dropped, in both modes); the game is the limit.

## Frame interpolation in the Vulkan back end (2026-12-01)

These measurements describe the first interpolation implementation. The [higher frame rate system audit](#higher-frame-rate-system-audit-2026-12-02) records the current draw keys, shader read rules and camera timing.

- **What it does.** With `--frame-rate 60|120` (and `--interpolation on`, the default) every draw of a graphics stage binds, for each uniform buffer of banks c3 and up that lives in a CPU-visible
  pool, the words between the game's last two steps instead of the pool's own (src/graphics/vk_interpolate.cpp; build_stage_set in vk_draw.cpp binds the ring range it returns). A word that
  changed starts at the value shown in the pass before and reaches the new one after R passes; a buffer that shows the game's content as it is keeps the zero-copy binding. Off (30 Hz, or
  `--interpolation off`) nothing of it runs (an atomic load per draw). Nothing in the game's memory is touched; the layer only reads it at record time.
- **Draw identity.** The key is the programs (row pointers), the index buffer address and type, the counts, first/base vertex and instance, and the texture ids of the stages, plus the draw's
  place among the draws of that key in the pass. Over the Rogueport walk (about 380 draws a pass) 99.3% of the draws at R = 2 and 99.6% at R = 4 were in the pass before; with the
  vertex streams' buffer addresses in the key it was 92.8% and 93.0% (the game moves its dynamic vertex buffers), so they are not in it.
- **Words.** From the second pass of a draw: `cur` (what the game wrote last), `from` (what was shown when it changed) and the pass of the change, per word; the shown value is
  `from + (cur - from) * min(1, (P - changed + 1) / R)`, exactly `cur` when the fraction reaches 1. What is not blended and why:
  - NaN, infinity, denormals, anything of 1e7 or more and anything below 1e-5: integers read as floats are denormal or tiny (a texture handle `sampler << 20 | id` is a float of 1e-29 for
    sampler 256; the reflection stages' bank c14 holds such handles and 64-bit GPU addresses such as 0x1_10001154), and a handle or an address moved a fraction of the way names nothing.
  - Word pairs that are an address inside a live memory pool (the table of pool ranges is taken at each pass); none was found in the walk after the limit above.
  - The unused words of a buffer: the game's standard object draws bind 64 words of c10 of which 13 are data, and the other 51 hold whatever the memory held before (random every step, two
    patterns alternating). A word that jumps or turns into a non-number twice in a row is shown as it is and no longer makes its buffer snap (the snaps of the walk fell from 97,544 to
    2,314 with this).
- **Snap.** A step of a word over 8.0 (floats) shows the whole buffer as the game wrote it (a cut, a teleport); so does a step over 0.5 inside the unit range (a texture offset wrapping from
  0.99 to 0.01). A step that continues the word's own motion (the same way, at most 4 times the previous one) is a motion, however long: the cloud shadows' volume moves 11 units a step
  (c10 words 6 and 7), the title's and the menus' slides 80 or more. The histogram in the report (`changed_buffers_by_largest_word_step`) over the walk: of 344,000 changed buffers, 227,000 move
  by less than 0.001, 306,000 by less than 1, 18,600 from 2 to 4, 4,500 from 4 to 8, 2,700 from 8 to 64 and 1,300 by more than 64 (Mario's and the camera's steps are below 1). 1,500 buffers snapped by
  a step and 460 by a wrap in 2,900 passes. 8.0 was kept: the buffers between 4 and 64 are the sliding ones, and the trend rule takes them.
- **Bug worth remembering.** A blended copy written to the command buffer's ring must leave `ring_used` a multiple of the uniform buffer offset alignment (256): the next stage set's c0 and c2
  are bound at `ring_used`, and a misaligned offset made the driver read other bytes (storage addresses of 0 in a reflection shader, the same fault).
- **The camera lags by one pass.** c5 changes at pass index 0, c8 (the ring copy the render task makes one pass ahead) at index 1, so c8's shown view is the c5 one a pass later. At R = 2 the
  view x went -18.5, -18.519, -18.5375, -18.875, -19.2, -19.55, -19.89 over presents 2306 to 2312 (the game's steps -18.5375, -19.2, -19.89): even, monotonic. In the update pass the game's own frame already has the camera
  one step behind the objects' new state; the layer has it one pass behind.
- **Results (60 Hz, the user's save, input script of the Rogueport walk).** Consecutive presents of the pan differ evenly: the pairs are 41.0, 41.0, 38.1, 38.1 ... dB where interpolation off
  alternates 38 and 87 dB (a repeated frame). At R = 4 the four steps inside a game step differ equally (25.2, 25.2, 25.3, 25.3 dB). Mario's cap on screen moves in equal parts
  (R = 2: dy -2.4, -2.6, -2.5 against -5.1 in a step with the layer off; R = 4: -1.7, -2.3, -1.6, -2.0 in one step, the centroid of the cap's pixels being noisy by half a pixel). The curtains of the title and of the arrival in Rogueport, the white fade and the book scene show
  no slide. The windows at steps 60, 100, 243 and 244 of the boot are bit-identical to the 30 Hz run's in the update pass and the last render-only pass, at 60 and 120 Hz.
  Validation core (60 Hz 2,900 presents, 120 Hz 3,200): 0 errors, 0 warnings, the same single message id as with the layer off.
- **The game's logic reads the clock.** With interpolation off at 60 Hz the camera's x per step is the 30 Hz run's, bit for bit, in three runs. With interpolation on and a trace of the camera's
  bank (`--trace-commands`, which makes more frames late: 52 to 68 late flips of 2,345 against 36 to 40) the pan comes out different, run to run, from the fourth step on; with `--time-scale 0.5`
  (no late frames) it equals the 30 Hz run's for all 17 steps. So the game's camera depends on frame times, and a layer that makes frames late changes the trajectory; the layer itself
  writes nothing the game reads. Without the trace, the late flips with and without the layer are the same (37 to 43 against 38 in 2,300 to 2,900 presents at 60 Hz).
- **Cost.** In the walk (about 380 draws, 2,260 uniform bindings a pass, about 40 of them blended): 0.36 ms a pass at 60 Hz (median 0.36, p99 0.87, max 1.2) and 0.33 ms at 120 Hz
  (median 0.37, p99 0.81, max 1.3), measured with the time stamp counter; a third of it is the key and the draw's place, the rest the history. 15 to 22 KB of blended words a pass into the ring.
- **Limits.** A draw order that changes between passes (sorted transparent draws of one key) swaps two draws' histories (a slide when they are closer than 8 units); a packed integer
  that happens to be a float between 1e-5 and 1e7 and changes would be blended (none seen); data a command writes into a uniform buffer after record time (UpdateUniformBuffer: none in the game
  so far, `uniform_updates` is 0) would not be seen; the first step of a fast motion is shown unblended (a snap) and the later ones blended.

## Time-based steps and any display rate (2026-12-01)

Supersedes the fixed R passes per step and the 60 R Hz clock of "The frame-rate framework" above (the game still steps at 30 Hz of its own time; the rest of that
section stands).

- **The model.** `run --frame-rate <hz>` takes any whole number from 30 to 360 (30 is off and hooks nothing: the 30 Hz run has no `frame_rate` block, and its boot frames are M2's byte for byte at presents 60, 100 and 243;
  in the opening movie, which the audio clocks, M2's frames 150 and 200 are this build's 149 and 199 in every run of the final build, and were 150 and 200 in an earlier build of the day). The settings offer Original (30), 60, 120, 144, 165, 240 and "Match display" (stored as 0; ttyd resolves it
  after the window exists from `SDL_GetCurrentDisplayMode` of the window's display, exact numerator/denominator, clamped to 31..360, 60 when unknown; a file with another number
  falls back to 30 with a note, files with 30, 60 and 120 load as they were). With H above 30 the window's virtual vblank is H Hz and every pass presents at interval 1 of it,
  one flip per slot (nvn_window.cpp). The step clock is the game's: a step is due every n/60 s of guest time, n being the present interval the game set on the window (2), which
  is r = n H / 60 slots (4 at 120 Hz, 4.8 at 144, 5.5 at 165). When the render task returns, `frame_schedule_next` (graphics/frame_rate.cpp, a pure function) picks the next pass:
  its planned slot is max(the slot after this pass's flip, the slot after now); it is the update pass (index 0, every task runs) when that slot is at or past the due time less
  half a slot, else a render-only pass. An update moves the due time on by r; when its slot is more than r past the due time the due time restarts from the slot (the game
  slows as on the console and never makes the lost time up in a burst). `--unpaced` has no clock and keeps round(H/30) passes per step (4.00 passes per step at 120 Hz, 5.00 at
  144). `--present-interval` with `--frame-rate` above 30 is a usage error (exit 2), as are non-integers and rates outside 30..360; `--render-twice` is `--frame-rate 60
  --interpolation off`. The self-test simulates the rule against a model of the 2-texture swap chain: 60, 120, 144, 165, 240 and 360 Hz with fast passes give 30.0 steps a
  second and H/30 passes per step (144 Hz: 4 and 5 in the proportion 1 to 4, 165 Hz: 5 and 6, no restarts); passes of 12 ms at 120 and 144 Hz and of 4+9 ms keep 30.0 steps a
  second with fewer passes (2.78 and 3.26 on average) and no restarts; an update + render of 40 ms slows the steps to 25.0 a second, restarts the due time and makes no burst
  when fast passes return (at most 31 steps in any second). The rule needs no estimate of a pass's duration: the flip slots already carry it (a late pass flips at the slot after
  now, so the next planned slot moves with it).
- **API for the back end** (frame_rate.h, valid on the recording thread from the start of the render task until it presents): the pass number and index, `frame_rate_pass_slot()`
  (planned display slot), `frame_rate_pass_expected_slot()`, `frame_rate_pass_anchor()`, `frame_rate_step_slots()` (r) and the display and step periods in ns. Times are in
  slots of the display clock because every planned time is a whole slot, so differences are exact (ns would put 4 d at 33333332 against T = 33333333 and break the settled
  test). `frame_rate_passes()` is only the nominal H/30 (table sizes, wording). `frame_rate_step_number()` is the game step being run (the present at 30 Hz): `run --inputs`
  scripts count steps while the enhancement is on, so the one walk script plays at every rate, and `--trace-steps` and `--screenshot-steps` select presents by game step. The
  report's `nvn.frame_rate` has steps and presents per second (and by second), passes per step (mean, min, max, histogram), `render_only_dropped` (slots before the due time
  that a flip skipped), `due_restarts`, `late_passes` (flipped after the planned slot), the present of every 50th step's update pass, and `render_runs_without_a_present` /
  `presents_beyond_one_per_render_run` in place of phase_mismatches. `nvn.windows` reports the swap chain: **the game's window has 2 textures**.
- **The interpolation layer by time.** shown = from + (cur - from) * min(1, (t[P] - t[changed] + d) / T), times in slots, d = 1, T = r, from a 256-pass ring of recent passes' times
  (a change older than the ring is settled; the settled test, gap reset and eviction are in slots too). With whole passes per step it is the old formula bit for bit (it
  multiplies `float(slots) * (1.0f / float(r))` as `float(k+1) * inverse` did). Checks: 60 Hz pairs of the pan 41.4 41.5 38.5 38.4 37.7 37.6 34.2 34.0 22.9 22.9 22.4 dB against
  M2's 41.0 41.0 38.1 38.1 37.4 37.3 34.2 34.0 22.9 22.9 22.5 (the pan falls at another present: the step-keyed script and the load stalls move it), c8's view x -18.6875 -18.875 -19.1
  -19.325 .. at 60 Hz; at 120 Hz (`--time-scale 0.5`) groups of four equal pairs (45.0, 40.2, 39.0, 36.0, 25.2 dB) as M2's. Two refinements, both equal to the formula when slots
  hold whole steps: a pass is timed by the slot it is *expected* to flip at when it is recorded (the planned slot, or the one after now when the pass is late), and a change is
  counted from its pass's *nominal* slot (the planned slot less the rounding of its step's update pass to a slot). Evidence (c8 view x, the pan's six steps of 0.45, fit against
  display slot, `--time-scale 0.25` so that no pass is late): 144 Hz worst residual from a straight line 10.1% of a step's motion (rms 3.1%) with the brief's planned slots, 6.3%
  (2.2%) with nominal ones; 165 Hz 6.8% (3.4%) against 6.4% (3.0%); 120 Hz 0.0%. The remaining 6% is the single pass of a late-rounded update that must still hold the old state. (2026-12-22: part of it was where a motion started from. See [the game's own counts](#the-games-own-counts-2026-12-22).)
- **Acceptance.** *Walk with the user's save, one script at every rate* (`present` numbers are steps, a Rogueport pan at steps 1150 to 1167): steps a second over the seconds after
  the loads, 30.00 at 60 Hz, 30.03 at 120 (30 to 31 in any second), 30.00 at 144, 30.00 at 165, with 60, 85, 74 and 78 presents a second, 2.0, 2.8, 2.5 and 2.6 passes a step:
  headless the walk's ~1,000-draw frames do not fit every slot above 60 Hz (below), so render-only passes are dropped and the steps keep their pace (before: 23 steps a second
  through the 120 Hz boot, M1). In the boot scenes, where passes are short, 144 Hz gives 144 presents and 30 steps a second (4.8 passes a step, 4 or 5). 240 and 360 Hz through the
  walk: 30 steps a second again, 100 presents a second at both (the loads cost the same wall time at every rate, so the whole-run mean is 27.9 steps a second). *The game's
  logic does not see the 4/5-slot jitter*: with `--time-scale 0.25` (no late pass; 0.5 at 120 Hz) the 15 distinct c8 view x values of the pan (-18.5 -18.875 -19.325 .. -22.2999,
  printed to four decimals) are the 30 Hz run's at 120, 144 and 165 Hz (a traced run at ordinary speed, whose passes are late, is not: the game reads the clock, M2). *Consecutive presents of the pan at 144 Hz differ* (PSNR 24 to 28 dB
  between neighbours during the 0.45-per-step stretch, 52 to 54 dB only in the first passes of the pan, when the camera has moved a few hundredths; 91 presents with `--time-scale 0.25`
  and 45 at ordinary speed). *Boot at 144 Hz:* all 21 passes of the steps 60, 100, 150, 200 and 243 are byte-identical to the 30 Hz frames. *A door* (the inn): `walk.txt` up to step 1056, then
  `present 1150 for 19: stick_l=-1,0`, `present 1170 for 6: stick_l=0,1`, `present 1184 for 3: A` (up shows the "A Open" prompt, A opens it; 33 steps of walking left overshoots):
  the door, Mario's entry, the game's own vertical wipe and the inn interior at 144 Hz are the 30 Hz picture with the wipe moving in finer steps (no slide of scene content; the 77 presents of
  steps 1205 to 1240 against the 30 Hz run's steps 1222 to 1245). Mario's own motion could not be isolated in the trace (his draw's matrix was not found among the
  c10 buffers in a few tries) and his cap's pixel centroid is too noisy (the camera follows him): not measured.
- **Why the walk does not keep up (measure, no optimization yet).** `--perf-capture` over 300 presents of the walk, main game thread, ms per pass (the capture adds
  `by_pass_kind` to perf.json): 144 Hz, render-only pass: interval 12.6, CPU 7.8 = guest render task about 1.5 + NVN submit walk 0.6 (nvn_submit) + 1.5 (vk_draw) + 2.2 (vk_descriptors,
  the largest) + 0.24 (transfers) + 0.1 (queue submit) + 1.7 (nvn_present: the capture's bookkeeping, the present itself) and **3.9 ms waiting in nvn_acquire_wait** (+0.9 blocked
  elsewhere); update pass: interval 15.7, CPU 13.5, about 5.7 ms more than a render-only pass (the update tasks), no acquire wait; GPU 4.0 ms either way, 505 draws. 120 Hz: render-only 14.1 interval, CPU 8.8, acquire wait
  4.1; update 18.5, CPU 15.8. The interpolation layer costs 0.27 ms a render-only pass and 0.48 an update pass (whole-run means; median 0.23; p99 0.8 to 1.1). The wait is the
  texture: the game's swap chain has 2 textures, so a pass cannot start drawing before the flip of the pass before it, and a render-only pass of 8 ms CPU against a slot of 6.9 or 8.3
  ms waits for the next flip (about half a slot on average): every pass that does not fit one slot takes two, as with double buffering and a vsync. Cheaper passes (the 4.6 ms of
  descriptors and draw recording) or an acquire that does not wait for the flip of a texture nothing reads would give more passes; neither was tried.
- **Validation.** `--vk-validation core`, 3,300 presents of the walk: 60 Hz, 120 Hz and a second 144 Hz run 0 errors and 0 warnings with the loader's one message id, as the 30 Hz run
  (3,000 presents). The first 144 Hz run had two errors, once each, at present 1207, with the texture 4843's first clear: `VUID-VkImageViewCreateInfo-subresourceRange-01718` (levelCount 9
  on an image of 6 levels) and `-image-01761` (BC5_SNORM view of a BC7_SRGB image): a texture descriptor naming another texture's image while the game loads a scene. Not reproduced in
  the other three runs; it looks like the texture-pool walk racing a texture the game is rewriting, which more render passes per second make likelier, but this is a guess.
- **Open.** (1) The two errors above. (2) Render-only passes cost 8 ms and wait half a slot: only 2.5 to 3 passes a step in the busy walk at 120 to 165 Hz. (3) The 4/5-slot
  update jitter is invisible to the camera but other clock-readers were not checked. (4) The windowed `ttyd` was not run: Match display is checked in the settings self-test and
  the resolution only compiled.

## The recording path's CPU cost (P1, 2026-12-01)

- **What was measured.** The game's main thread records everything (`nvnQueueSubmitCommands`: walk, translate, Vulkan calls). Scene A of the headless walk (the user's save, `--frame-rate 144`, presents 1110 to 1260: the
  first scene after the load, 847 draws a pass, 0.5 s of steady state) is the nearest the headless runs come to the user's capture of Rogueport (979 draws, 8.4 ms of recording in a render-only pass); the pan of the walk
  has 470 draws and is lighter. Two measures: `--perf-capture 1110:150` (the sampler's own cost is in it, about a fifth) and the submit timed with one `rdtsc` pair a pass, the baseline binary (HEAD plus that one timer)
  and the new one in alternating runs (run to run the machine moves by 10 to 20%: only alternating pairs are compared). The baseline binary is the build of commit 9bfb6a4. The command: `ttyd-tool run --headless --save data\user\save --inputs <walk> --frame-rate 144 --frames 1300 --perf-capture 1110:150` (the walk script presses A every 18
  steps from step 300 to 1056, then the stick right from step 1150 for 120 steps and left from 1300 for 120; the present of a step varies from run to run by a few dozen, and the capture window is checked by its
  draw counts: 847 a pass, the pan 470), with `--capture off --breadcrumbs` for the play-like figures and `--frames 4300 --perf-capture 4040:150` for the pan.
- **Results (scene A, 847 draws, medians of three captures).** Render-only pass, main thread CPU: 10.87 ms to 8.20 with the default capture (recording 7.06 to 4.49); play-like (`--capture off --breadcrumbs`, no
  frame summaries, the GPU breadcrumbs of play on): 8.38 to 5.65 (recording 6.50 to 3.97). Update pass: 13.75 to 10.56 (recording 7.39 to 4.52) with the default capture, 11.10 to 8.20 play-like (6.82 to 4.28). Pure
  submit time a pass (the rdtsc timer, breadcrumbs on, taken with the build that still had the timers: the clean-up that followed changed no logic): the baseline 5.88 ms (5.81 to 5.89 in four alternating series),
  the new build 4.52, 4.42, 4.30 and, after the last change, 4.15 (-23 to -29%). The pan (483 draws): render-only recording 5.45 to 2.75 ms, main thread 8.85 to 5.36, and the render-only passes now come every
  7.3 ms (138 a second: 109 of 149 captured presents were render-only, 82 before). Per draw, the recording of a render-only pass went from 8.3 to 5.3 us in the default capture and from 7.7 to 4.7 play-like, and in
  the submit timer from 6.9 to 4.9. **The brief's target (render-only main thread 4.5 ms, recording 3.5 ms for about 1,000 draws) is not reached here**: scaled to 980 draws the play-like recording is 4.6 ms and the
  main thread 6.5.
- **What a draw cost (rdtsc zones of scene A, ms a pass of 847 draws, breadcrumbs on; the zones' own timers add about 15%).** Before, in play-like order: build_stage_set 2.16 (the bank loop 1.2 of it: the interpolation
  layer 0.68, the pool lookups 0.2; filling the ring 0.35, vkAllocateDescriptorSets 0.21, vkUpdateDescriptorSets 0.24), bind_handles 0.97 (the bindless walk 0.3), emit_state 0.52, the diagnostic note and mark 0.67
  (formatting the crash record's text 0.34, the two breadcrumb writes 0.2), the layer's draw begin 0.24, the render scopes 0.24, vkCmdBindDescriptorSets 0.18, shaders 0.17, the 12,000 state commands 0.24, the
  275 other commands 0.57: 6.75 ms. After: 1.16, 0.53 (bindless 0.19), 0.29, 0.43 (text 0.06, breadcrumbs 0.18), 0.11, 0.18, 0.20, 0.14, 0.17, 0.34: 4.26 ms. The driver calls themselves are small (an allocate
  or an update 80 to 130 ns, a descriptor bind 120 ns); the cost was our own logic around them, spread over thirty places, none above a quarter.
- **What changed.**
  - *Descriptor sets* (vk_draw.cpp, StagePlan): what a stage reads of c0 and c2 is worked out once per row (ShaderRow::draw_plan); a draw writes only those words (no 3 KiB zero fill: the stage reads nothing else),
    keeps the ring bytes of an earlier draw of the command buffer with the same inputs (the vertex stage's repeat 74% in a row and nearly always in a pass, the pixel stage's 37% in a pass), writes only the banks the
    stage reads (the layout's bindings are partially bound; the null descriptors for the others went), and takes its set from a slot's persistent chunks (no allocate, no pool reset; the pools are 2.2 times larger,
    4,608 sets a slot). The type masks of c2 come from the handles bind_handles resolved (they were resolved again). Push descriptors would give about one call in place of an update and a bind (0.35 ms a pass), and
    change the layouts the shader objects are made with (the binary pack would be made again): not done.
  - *Resolution* (bind_handles): a texture id's resolution (view, key, sampled format) is kept by the entry's sequence number, the finalize count and the storage's pointer; a sampler slot remembers the entry it was written
    from; the hash is eight bytes a step (the FNV took 100 ns for a sampler); the sampled format is made once. The bindless walk (every registered texture, once a command buffer) keeps a pointer to each texture's
    verdict and use (the loop was memory bound), asks the operating system about a CPU-visible pool once a walk (18 textures cost 8.6 us each, a GetWriteWatch over the whole pool) and answers `written since` from a
    per-pool latest version.
  - *Dynamic state* (emit_state): the render block of the draw state (one run of memory, vk_state.h) is compared with the copy of the last full pass; the same block, primitive and targets records nothing (the 14
    state commands a draw have change it for 18%); the vertex input is an entry (formats, call arguments, counts) kept by program and block (64 a queue), so a draw that repeats it skips the call too. What the
    skipped passes would have counted (state_values) is replayed. Push constants that repeat are not pushed again (a dispatch always pushes), unless one of the back end's own compute passes (a texture upload, the masked clear, the frame capture's diff) pushed its own in between: Vulkan does not keep push constants across a push with an incompatible layout (`g_vk_foreign_pushes`, added in review).
  - *Diagnostics*: the note of a command is made in its place in the ring (no 1.3 KiB zero and copy), the crash forensics record is written in a compact form and turned into the same text when the file is read
    (`ttyd-tool crash-report` shows it as before; the self-test compares the two forms), the counters of the recording thread are a load and a store (about 25 locked adds a draw), the 12,000 state commands go
    straight to the state switch, texture views are decoded from the 16 bytes (three driver getters a view), the interpolation layer's three std::unordered_maps are flat tables (about 250 ns for a buffer not in the
    pass's cache became about 130), a barrier that follows the one a scope end records is not recorded.
- **`run --check-recording`.** Every shortcut above is checked against the work it replaces, at every draw, and a difference stops the run naming it (the ring bytes the stage can read against the old algorithm's, the
  dynamic state calls of a skipped part, the kept resolutions, sampler slots and bindless pointers, the views against the driver's getters); the report counts the agreements (`vulkan_backend.draws.
  recording_check`; one 144 Hz walk of 4,400 presents: 2.6 million stage byte comparisons, 1.0 million render-state skips, 0.7 million vertex-input skips, 8.2 million resolutions, 0.7 million views). It is slow
  and for the next change to this path. `run --breadcrumbs` turns the GPU breadcrumbs on in a headless run (play always has them: two marker writes and the textures noted per draw, 0.35 ms a pass, which the
  headless runs did not pay).
- **The `_intrinsic_setjmpex` of the profile.** It is the nearest export of VCRUNTIME140 below the CRT's memcmp, memcpy and memset (nothing in vk_interp_bank sets a jump): the layer compares and processes the whole
  bound range of each buffer, and the game binds 12,288, 24,576 and 49,152 bytes for the vertex stage's banks c12 and c13 (a pass: 6 of each from the cache at 0.3, 0.7 and 1.3 us, 110 more of 12,288 bytes from the memo) where
  a shader reads a part. In headless that is 0.08 ms a pass; in play, with those lines cold in another core's cache, more. The translator's bank metadata has only which banks a stage reads, not up to which byte:
  to bound the compare it must record the highest offset read per bank (a change to the translator and the index, so the shader files would be translated again): not done.
- **The main thread's "kernel: blocked" (1.3 ms in a render-only pass, 2.1 in an update pass)** is not ours: it matches the busy time of the three gfx::ParallelManager workers (0.75 and 1.9 ms) the render task waits
  for. Waits in the guest are not sampled; this is inferred from the two thread tables, not traced.
- **Checks (all headless, the final build).** selftest 0, `run --selftest graphics` and `vulkan` 0, `cpu --smoke --unicorn --unicorn-functions` 0; runs of 1,500 presents at 30 and 144 Hz 0, the same with
  `--check-recording` (30 Hz 1,500, 144 Hz 4,400) 0; `--vk-validation core`: 30 Hz 3,300 presents, 144 Hz 3,600 and 4,800 (through the pan): 0 errors, 0 warnings, the loader's one message id as before. Boot presents
  60, 100 and 243 at 30 Hz are bit-identical to the old build's; presents 150 and 200 are the opening movie, which the audio clocks: the old build's frames 150 and 200 are this build's 149 and 199, bit for bit
  (every hash from presents 148 to 152 and 198 to 202 listed). The frames of the walk are not repeatable run to run at 30 Hz even with one binary (the game reads the clock: two runs of the old build differ by
  62 dB in eight of the ten frames compared, 83 in one and 32.7 at present 400), and the faster recording moves the game's phases (the curtain of the Rogueport arrival, the mouse's place), so the new build's
  differ from the old build's by 18.6 to 40.6 dB (66 dB at 400); looked at side by side they show the same scene with the same shading and no wrong texture. `--check-recording` is the exact check. At 144 Hz consecutive presents of the pan move evenly.
- **What is left, and why.** The recording is still 4.0 ms (play-like, 847 draws) and the per-draw floor is the Vulkan calls (about ten a draw, 1 us) plus our logic (about 3.5 us): the interpolation layer 0.5 ms
  (five buffers a draw, one flat-table lookup and a compare each), the bindless walk 0.2 ms (6,000 textures a command buffer), the render scopes 0.5 ms (100 a pass: begin, end, two barriers, the targets decode),
  stage set bookkeeping 0.6. What would change the order of magnitude is structural: recording on a thread of its own (the game's main thread would only copy the stream: NVN's own semantics allow it, the
  fences and the window's acquire would have to follow the recording thread, which is P2's ground), or secondary command buffers recorded by workers; below that, push descriptors, a lazy stamp of the bindless
  set (the lifetime logic reads the per-texture stamps), and the translator's per-bank read extent. Memory: 45 to 90 MiB more private (the larger pools, the resolution cache of 65,536 entries, the 64-entry caches).

## The flip ring: the game's two textures no longer set the pace (P2, 2026-12-01)

- **The problem, measured.** The game's window has 2 textures (1920x1080, RGBA8). With the flips on those textures a pass could not start drawing before the pass before it had flipped (the acquire needed a
  texture that was not queued, not on screen, not held), so a pass that overran its slot by any amount cost two. Scene A of the headless walk at 144 Hz (the P1 build, play-like, 847 draws; the windows come from
  a calibration run of each build and rate: the present of game step 255, and of step 1170 for the pan, 494 draws): render-only pass 5.6 ms of main thread and 6.4 ms waiting in the acquire, update pass 8.2 and
  4.1, a present every 13.4 ms on average (75 a second, 144 wanted); in the pan 3.7 + 3.6 and 9.5, 8.8 ms (114 a second).
- **What was built (only with the enhancement on; `frame_rate_on()` gates every new path).** (1) *Copy at present.* `nvnQueuePresentTexture` takes a free image of the window's flip ring, records a GPU copy
  of the finished window texture into it on the game's queue right behind the frame's work and submits it at once (`vk_flip_copy`, vk_queue.cpp: two full barriers around `vkCmdCopyImage2`, its own tiny command buffer, so the
  display's frame is ready when the copy completes and does not wait for the next frame's first submit). The ring is made at the first present from the presented texture (`vk_flip_ring_ensure`: 7 images of the texture's format
  and size, 8.85 MB each, device-local, usage transfer-dst and sampled, mutable format for the display thread's UNORM view of an sRGB image; remade if the texture's format or size ever differs from the ring's, the
  old images then going when nothing can read them). (2) *Flips of ring images.* The pending flips, `front`, `queued_mask`, the hold (`display_hold`) and the display hook (`vk_display_flip`, `PresentedFrame`,
  `vk_display_release`) are indexed by ring image: the hook reports the ring image, the game queue's timeline and the value of the copy; the display thread holds a ring image and never a game texture. (3) *Acquire.*
  A game texture is free once its present is recorded (`acquired_mask` only: the next draws into it are on the same queue behind the copy and its two barriers); the acquire waits while `--flip-queue` (D = 2)
  presents are queued and not yet flipped, or while no ring image is free (not queued, not on screen, not held by the display thread). The sync of `nvnWindowAcquireTexture` is armed with the value of the present's
  last submit (the copy), as before (`vk_window_acquire`); it is a GPU wait on the same queue, so it costs nothing. (4) *Scheduler.* `frame_schedule_next` is unchanged: it already plans a pass at max(the slot after the
  last queued flip, the slot after now), and `nvn_display_clock`'s last slot is the last queued flip, so a deeper queue plans further ahead and the interpolation's planned and expected slots (the display time of the pass)
  stay what the window will give the present; the self-test's pipeline model has the depth (`simulate(.., depth)`: 1, 2, 3 keep 30.0 steps a second at 120, 144 and 165 Hz and 4.8 passes a step with fast passes,
  and an update pass of 10.5 ms among render-only passes of 5.5 loses 1.0, 0.0 and 0.0 passes a step at depth 1, 2 and 3 in the model). No new threads.
- **Ring size.** K = D + 5 (7 at D = 2, 62 MB of device memory; the brief said about 5): D queued flips, and what ttyd's display thread can hold at once: the frame on screen (`current_`), the one in its mailbox
  (`mail_`) and the two it has finished with whose blits are still running (`releases_`, two display slots), 4, and one spare so that a slow release does not stop the copy at once. Evidence from `run --fake-display <ms>`
  (below): with 6 images and a display that releases a frame 2 ms after the next one arrives, the fewest free images at an acquire was 1 and 4 images were held at once; at 15 ms the ring ran out once in 1,600 presents;
  with 7 images the fewest free was 3 (2 ms) and 1 (15 ms, no acquire waited for an image), and at 40 ms (a display 5.5 slots slow) the ring is the limit (92 presents a second): that is the display's own pace.
- **Report.** `nvn.windows[].flip_ring` (images, size, depth, copies, `queued_flips_at_each_present`: the histogram of the flips queued and not yet flipped when each present was made, and `acquire`: calls, the ones that
  waited, the mean and the largest wait, what the first wait was for (the queue, a ring image, the game's texture), the fewest free ring images); `nvn.frame_rate.flip_gaps` (the slots between consecutive flips: histogram,
  median/p95/p99/max in slots and ms, the share that is one slot); `frame_timing` gains p95 (only with the enhancement: the 30 Hz report keeps its shape). `run --flip-queue <1..4>` sets D (1 is the pacing the two
  textures gave); `run --gpu-frame-timing` and `run --fake-display <ms>` are diagnostics (below).
- **Readiness (2026-12-15): did the frame reach the screen on time?** A present only queues a flip; the frame's GPU work and the ring copy behind it complete later, and a frame whose copy completes after the start of its
  slot reaches the screen a slot late (the display waits for it). Every flip of the ring in a paced run is measured: lag = the time the copy's timeline value was reached (`vk_queue_after`, the queue's completion thread) minus
  `epoch + target * slot` (the slot `nvn_window_present` assigned), negative = ready early (nvn_window.cpp: `nvn_flip_readiness_arm`, one `vk_queue_after` per present, a ring of lags indexed by present number; the whole run's
  lags go into a histogram of 0.02 ms buckets). Reports: `nvn.frame_rate.readiness` (flips measured, `frames_ready_late` = lag > 0, share, lag min/median/p95/p99/max, and the capture window's own, exact),
  the capture's `perf.json` (`ready_by_slot`, `frames[].ready_lag_ms`) and its `summary.txt` verdict ("Ready by their slot: N of M frames (x%); lag p99 y ms"). Not measured: 30 Hz, unpaced runs. A value that was already complete
  when the present registered it runs inline on the game thread, so its lag can read up to a few microseconds high.
- **NVN call census.** While a performance capture records, the calls of each NVN entry point between presents are counted (the presenting thread reads the table's `calls` at each present) and by calling guest thread (one array of
  counters per thread, written by its own thread, only while the window records: nvn_proc_table.cpp, nvn_census.h): `nvn.call_census` in the run report and `call_census` in perf.json (per entry: total, mean, median and max per
  present, presents with a call, medians for update and render-only passes, calls by thread).
- **Results (headless, play-like: `--capture off --breadcrumbs`, medians of two runs; each pair is the P1 build and this one in a run of its own; the capture window is 150 presents).**
  Capture-window presents a second (1000 / mean interval), median / p95 / p99 / max of the interval in ms, and the main thread of a render-only pass (busy + waiting in the acquire) and of an update pass:

  | scene, rate | P1 build | flip ring (D = 2) |
  |---|---|---|
  | A 120 Hz | 75 a s; 14.8 / 17.8 / 18.7 / 18.8; render 6.0 + 5.4, update 8.6 + 4.0 | 118 a s; 8.3 / 10.9 / 11.7 / 12.1; render 6.1 + 0.5, update 8.5 + 0 |
  | A 144 Hz | 75 a s; 13.7 / 15.4 / 15.9 / 16.2; render 5.6 + 6.4, update 8.2 + 4.1 | 130 a s; 7.0 / 10.8 / 11.6 / 12.6; render 5.8 + 0.0, update 8.4 + 0 |
  | A 165 Hz | 82 a s; 12.4 / 14.6 / 16.3 / 16.8; render 6.3 + 4.7, update 8.9 + 1.6 | 135 a s; 6.9 / 10.3 / 10.9 / 11.3; render 5.5 + 0.0, update 8.0 + 0 |
  | pan 120 Hz | 92 a s; 11.7 / 14.2 / 14.9 / 15.1; render 4.2 + 5.6 | 120 a s; 8.0 / 12.4 / 13.1 / 14.0; render 4.0 + 2.4 |
  | pan 144 Hz | 114 a s; 8.5 / 11.8 / 12.1 / 12.3; render 3.7 + 3.6 | 143 a s; 6.2 / 12.2 / 13.0 / 13.1; render 3.8 + 1.3 |
  | pan 165 Hz | 122 a s; 7.1 / 11.9 / 12.7 / 13.4; render 3.7 + 2.9 | 164 a s; 4.7 / 11.6 / 12.4 / 12.6; render 3.7 + 0.5 |

  The update pass is the interval's upper tail (8 to 12 ms of CPU, then 1.8 ms more blocked on the three worker threads): its present-to-present time is the same in both builds; what changed is that the queue
  absorbs it: the screen's view is the flips, whole run, loads included (the walk's loads, gaps of over 6 slots, are 490 of the 144 Hz pan's slots and show in both builds): the **share of flips one slot after the
  one before**: 96.5 % and 98.5 % (scene A run, pan run) at 144 Hz, 98.3 % and 99.0 % at 120 Hz, 95.3 % and 97.3 % at 165 Hz (p99 gap 2 slots in the pan runs, median 1 everywhere); outside the loads the slots
  without a new frame fell from about 1,000 of 6,500 (15 %: the P1 build's 1,487 `slots_without_a_new_frame` less the same loads) to about 95 (1.6 %, gaps of 2 to 6 slots) in the 144 Hz pan; the `late_passes` of the
  whole pan run fell from 750 to 84 (120 Hz: 465 to 48; 165 Hz: 1,041 to 170). Presents a second in the seconds of the pan run after the first 8 (loads included): median 116 to 144 at 144 Hz (22 and 21 of 35
  seconds at 142 or more against 7 and 7), 107 to 120 at 120 Hz, 125 to 163 at 165 Hz. Steps a second stay 30 (median of the seconds in both builds; at 144 Hz 30 and 31 of 35 seconds at 30 for the P1 build, 28 and
  30 for this one, the rest the loads), passes per step 4.09 to 4.63 (144 Hz pan; 4.8 is nominal), 3.58 to 3.90 (120 Hz), 4.47 to 5.23 (165 Hz). Depth, scene A and pan at 144 Hz (two runs each): D = 1 gives the
  P1 build back within noise (75 and 113 presents a second, 84.6 % and 85.2 % of flips in one slot: the copy costs nothing measurable), D = 2 130 and 143 (96.7 % and 98.5 %), D = 3 135 and 144 (97.5 % and
  99.0 %, one more frame of latency): D = 2 stays the default.
- **GPU (`run --gpu-frame-timing`, the new measure).** Two timestamps (all commands) around each command buffer, so none inside it: the frame is one command buffer plus the flip copy's. Scene A: **6.5 ms a frame**
  (update 6.49 and 6.47, render-only 6.51 and 6.47, p95 6.6; two runs), 94 % of the 6.94 ms slot; the pan 4.1 (update) and 3.9 (render-only). The capture's per-command timing says 6.2 and 3.7: its barriers do not
  inflate it (the 0.3 ms between them is presumably the work between commands that it does not time: the rendering scopes' begin and end and their barriers). Turning the new timing on changed no throughput
  (7.4 against 7.7 ms mean interval). What costs the most on the GPU in
  scene A (the capture's per-command times, ms a frame of 6.2): draws 5.5 (847; mean 6.5 us), of which the two programs of the objects and sprites (vs 21a9d529 ps 39ddf22f, 214 draws, and vs b8df2909 ps 5122d3cb, 220
  draws, 4.5 us each) 1.94 ms, five draws of vs c0b76f06 ps de6afcc6 (92 us each) 0.46, vs c5b371c4 ps a912871e (4 draws, 81 us) 0.32, vs d65c6758 ps bb22b11b (2 draws, 146 us) 0.29, vs 5339eb02 ps
  c3aa59ff 0.27; 52 clears 0.26; 7 copies 0.21; 1 dispatch (cs 3b07dd70, 175 us) 0.23. A frame is 101 rendering scopes. The user's 980-draw Rogueport capture measured 6.0 ms per command and 6.6 ms span (the
  span is what the per-buffer figure matches here: 6.48 against 6.5): about 6.6 ms, 95 % of the slot: **the GPU is as much a limit at 144 Hz in that scene as the CPU** (an estimate from the user's capture, not
  a measurement of it).
- **What limits it now (numbers).** A step is 33.3 ms (144 Hz: 4.8 slots) and must hold one update pass and 3.8 render-only passes. Scene A: update pass 10.0 to 10.4 ms between the flips it makes (8.3 busy + 1.9 blocked
  on the gfx workers), render-only 6.7 to 6.9 (5.7 busy + 1.1 blocked): 10.4 + 3.4 x 6.9 fills the step, so 4.5 passes a step happen (not 4.8) and 130 presents a second; the main thread is at the slot and the GPU
  at 94 % of it. The pan (494 draws): update 11.2 to 11.7 (9.5 busy), render-only 5.7 (3.8 busy, 1.3 waiting for the slot): fits, 143 of 144 a second. A render-only pass of the user's scene (980 draws) would be, scaling
  P1's figures (main thread 6.5 ms play-like for 980 draws, 1.1 blocked, update about 5 ms more), about 7.6 ms and the update pass 13 (an extrapolation, not a run): **recording on a thread of its own (P3)** is what takes the
  4 ms of recording off the main thread, and then the GPU's 6.5 to 6.6 ms becomes the limit; what P3 must keep
  from this design: the pacing is the queue of flips and the ring's free images, both settled at the present (the recording thread would make the copy and queue the flip; the game thread's acquire would wait on the
  same two counts), nothing reads a game texture after its present is recorded, and the sync of `nvnWindowAcquireTexture` is already a same-queue wait.
- **`run --fake-display <ms>`.** ttyd's display thread cannot run headless, so a stand-in runs its rules: the hook is set (every flip is reported as a `PresentedFrame` of the ring image), a thread holds the frame a flip
  replaces until `ms` after the replacing flip and until its GPU work completed (a `vkWaitSemaphores` on the frame's timeline value, the wait the display's blit makes), then releases it with `vk_display_release`; the last frame
  is held for ever. The report's `nvn.fake_display` counts frames (0 bad: every frame had an image, a timeline, a value and a hold bit; 0 GPU waits timed out) and the most images held at once.
- **The display thread (src/ui/display.cpp), read against the new rules (not run).** `Display::hook` (under the display lock, on the game thread) replaces `mail_` and releases the frame it drops with an atomic AND on
  `display_hold` of the window by the frame's `index`, which is now the ring image's: the same bit the flip set. `adopt` moves `current_` to `releases_` with the display's timeline value, `process_releases` releases
  it once the display's own submit (the blit that read the image) completed; every wait of the display is on the game queue's timeline value of the copy (`frame.value`), which signals after the whole frame and the
  copy, and the image is in GENERAL layout with the copy's writes visible by the semaphore. No game texture is ever named, so the game's drawing into a texture does not touch what the display reads; a ring image is
  written only after `vk_display_release` cleared its bit, which is after the display's GPU work on it completed (the host saw the timeline value), so the next copy into it is ordered after the blit. `source_views_`
  has one view per image (the ring has 7, under its limit of 8 before it clears), and the image handles live as long as the ring (a ring that a finalized window leaves while the display runs is never destroyed). A
  stalled display holds at most 4 images (above), which the ring's 7 minus the 2 queued covers. `ttyd --selftest-ui` (exit 0) does not exercise the display.
- **The 30 Hz game is untouched.** Every new path is behind `frame_rate_on()` or a null `flip_ring` (nvn_window.cpp's acquire has the old loop as the `else` branch, `vk_display_flip` the old statements in its `else`,
  `QueuePresentTexture` calls nothing new, the window report prints `flip_ring` only when a ring exists, `frame_timing` gains p95 only with the enhancement, and the two timestamps of `--gpu-frame-timing` are
  behind an option); a 30 Hz run has no `flip_ring` and no `frame_rate` block in its report, which is the evidence that the ring never existed. Boot presents 60, 100 and 243 are bit-identical to the P1 build's in six
  runs (two P1, two of the 6-image build, two of the final one; 150, 200 and 280 are the movie that the audio clocks and come in two variants in either build: one P1 run and one final run show the other at 150, 200 and
  280 or at 280 alone, as the P1 notes found), the walk's frames are the same scenes side by side (looked at side by side at presents 400, 1100, 1250 and 1360; the 30 Hz walk is not
  repeatable run to run: two P1 runs differ as much as a P1 run from a new one; presents 1100 of P1 and new: 42.9 dB), and the 30 Hz report's flips and late flips are 1,449 and 26 to 29 for both builds (1,450 presents).
- **Checks (final binary, all headless).** `ttyd-tool selftest` exit 0 (240 tests, the new depth model among them); `run --headless --selftest graphics` 0 and `vulkan` 0; `cpu --smoke --unicorn --unicorn-functions` 0;
  runs of 1,600 presents at 30, 60, 144 and 165 Hz exit 0 (`frames_done`); also exit 0: 900 presents `--unpaced` at 144 Hz, 1,500 at `--flip-queue 4`, at 240 and at 360 Hz. `--vk-validation core`: 30 Hz 3,300
  presents, 144 Hz 3,700 and 5,000 (through the pan), 144 Hz at `--flip-queue 1` and `3` 1,500, 61 Hz 1,500, 144 Hz with `--fake-display 5` 1,500: 0 errors, 0 warnings, the loader's one message id (38 infos), as the
  P1 build; `--vk-validation sync` at 144 Hz 1,500 presents (and with the fake display): 0 and 0 and the same id, as the P1 build's own run. `ttyd --selftest-ui` exit 0. The final binary repeats the matrix at 144 Hz
  (scene A 132 presents a second, 97.2 % of flips in one slot, render-only 5.6 + 0.0 and update 8.1 + 0; the pan 143 and 98.7 %, 3.7 + 1.4 and 9.6): the same as the 6-image build above, whose runs the tables show.
  `--screenshot-steps 1160-1163` at 144 Hz (steps of the pan; 18 presents, 5389 to 5406 in the last run): PSNR between neighbours 23.6 to 34.0 dB (the P1 build's pan: 22.7 to 33.7), against the first one falling
  monotonically 25.2 to 17.5 dB and the mean difference rising 6.0 to 21.5: the camera moves evenly and in one direction, no stale, repeated, torn or out-of-order frame, and a contact sheet of every second one shows
  the same picture with the pan.
- **Open.** (1) The display thread was read, not run; `--fake-display` covers its hold rules but not its Vulkan. (2) D = 2 adds a frame of latency (6.9 ms at 144 Hz) over D = 1; D = 3 gained 4 % of presents in the heavy
  scene and 1 point of one-slot flips for another frame: not worth it. (3) The ring is 62 MB more device memory, made at the first present on the game thread. (4) A mode change that makes the game's window
  textures different remakes the ring (`nvn_window_flip_reset`, the old images left when the display thread runs): not exercised, the game never did it. (5) Both limits above (main thread and GPU at the slot in the heavy
  scene) remain.

## The recording thread (P3, M2b, 2026-12-15)

- **What it is.** With the frame-rate enhancement on, the NVN calls that reach the Vulkan back end are items of a FIFO (64 places, preallocated, `src/graphics/vk_recorder.{h,cpp}`) and a thread of its own ("vk recorder", registered with the
  perf capture) runs them in order, each under the submit lock, as the game's thread did: submit (the walk of the streams and its translation), fence, wait, flush, the acquire's arm, the flip ring's copy and the present. The game's thread keeps
  the window's slots and flips, the pass counts and the sync's reset. `run --recording-thread on|off` (default on; ttyd uses the default). It is off at 30 Hz and in a run that asks for a frame summary (`--capture summary|full`),
  `--trace-commands`, `--trace-steps`, `--dump-targets`, `--texture-survey`, `--gpu-sync`, `--probe`, `--guest-scan` or `--guest-peek` (the report's `nvn.recording_thread.off_because` says which); `--screenshots`, `--screenshot-steps`,
  `--frame-capture`, `--perf-capture`, `--check-recording`, `--lifetime-check`, `--vk-validation` and `--fake-display` work with it on. The 30 Hz game's boot presents 60, 100 and 243 are byte-identical to the old build's.
- **Rules.** (1) Each item carries the registers of the guest thread that made the call (a stop on the recorder names that thread and the NVN function's caller: tested with a forced stop, exit 1 in 11 s) and a `FramePassView`
  (frame_rate.h: pass number, index, slot, anchor, the slot the pass is expected to flip at, step number and period, the movie clock, the interpolating flag, taken when the item was enqueued); the recorder installs it for the item and the
  frame-rate accessors the back end reads answer from it. (2) One pass in flight: a present waits until the recorder has run the present of the pass before. (3) The scheduler drains the recorder after choosing an update pass and before
  the update tasks (and before `apply_frame_settings`): the update changes poses, palettes and buffers the recording of the passes before it reads. (4) The entries that call into the back end outside the items or change what it reads
  (initialize and finalize of pools, buffers, textures, programs, syncs, queues, windows; texels; the descriptor pools; the program's shaders; QueueFinish) run on an idle recorder (`kDrainFirst`, nvn_proc_table.cpp: 63,685 calls
  in the walk run, none blocked: the loads call them, a play pass does not); a thread that is not the game's main thread drains only what was enqueued before its call. (5) A sync is reset by the game's thread at the call (epoch,
  unsignalled, event) and armed by the recorder (the queue's value after the flush; a signal of an older epoch is dropped); `NvnSyncState::fence_queue/fence_value` are the recorder's view (written only by an arm), which is what a
  wait item must read: the game re-fences a sync after waiting on it, and a "pending" mark set at the call (the design's first idea) would have stopped the wait item of the pass before. The acquire's arm is done by the game's thread
  when the present item that last drew into the texture has run (the usual case), else it is an item. (6) The ring image's `PresentedFrame` is published by the recorder after the copy is recorded (`nvn_window_flip_publish`); a
  due flip whose frame is not published waits (`flips_waiting_for_recording`, the wait in ms), and the flip timer waits for the publication instead of the slot. The readiness measure's arm is made by the copy item, with the slot
  start `nvn_window_present` returned. (7) A pass that draws a movie's picture, or any pass while the unpaced movie clock runs (epoch != 0: the epoch is only set without a display clock), is followed by a wait for each of its items.
  (8) A window's crop is copied into the copy and present items. (9) The ring is made at the first present (after a drain); with the recorder a window whose textures change under an existing ring stops the run by name (the display
  reset that a resolution change makes frees the ring, so the next present makes a new one: `--resolution-scale-at` ran).
- **Report.** `nvn.recording_thread` (items by kind with their time and how long after the enqueue the recorder started them, the items pending at each enqueue, what the game's threads waited for: the pass bound, the update drain, the
  NVN entries, a full FIFO, movies, the end; the entries that drained), `nvn.sync_waits` (the `nvnSyncWait` calls that blocked, by sync: count, time, how many passes before the wait the sync was fenced), `flip_ring.flips_waiting_for_recording`,
  the capture's `ready_by_slot.flips_waited_for_recording`, and in `perf.json` the thread "vk recorder" with the zones `recorder_idle` and `recorder_wait`. bench.ps1 (scratchpad) takes `-Extra '--recording-thread off'`.
- **Result (walking window of the benchmark, 600 presents at 144 Hz; the machine was quiet: 23:00 to 23:20; the pinned save, `--capture off --breadcrumbs --fake-display 1`).** Recorder on, 3 runs: 144.0 presents a second in each,
  slots without a new frame 0.0 to 0.1 %, frames ready late 26.7, 25.7 and 26.0 %, lag p99 3.9, 3.5 and 3.6 ms, main thread CPU 6.9 to 7.0 ms in an update pass (10.0 without the recorder) and 0.95 ms in a render-only pass (4.1),
  the recorder 4.1 and 3.15 ms (median of the median capture), GPU 4.1 ms. Idle window: 143.9, 0.1 %, 12.3 % late, p99 1.55 ms (the old build's 143.7, 0.2 %, 10.3 %). Recorder off, same binary: 144.0, 0.1 %, 26.0 %, p99 3.2 ms,
  main thread 9.9 and 4.1 ms. **What the main thread no longer does is not what limits the frame**: the late frames are the same as before, because the flip's slot is assigned at the present and the work then needs the recording
  (4.1 ms of an update pass, 3.15 of a render-only one) and the GPU (4.1 ms) one after the other, the GPU starting only when the whole command buffer is submitted. By pass kind (median capture): update passes are late in 98 % of
  them (lag median 1.9, p99 4.1, max 4.2 ms: the queue of flips is empty when the update pass presents, so its slot is the next one), render-only passes in 7 % (lag median -2.9 ms, p99 1.3, max 1.9). The update pass's main thread:
  7.0 ms of CPU, 2.6 blocked on the gfx workers (as before), 1.2 in the acquire's pacing and 2.1 ms waiting for the recorder (the drain before the update tasks: the recorder is still on the pass before); a render-only pass 0.75, 3.0,
  1.3 and 0.4 ms. `nvnSyncWait` blocks in the loads (1,558 times in the 5,360-present run, 3.6 s, always the fence of 2 passes before, syncs 1 and 2, mean 2.3 ms) and not in the window (0.0005 ms a frame, at most 4 us).
  Flips that waited for the recording: 37 in the run (the loads; 246 ms in all, 80 ms the longest), none in the window. The recorder starts a submit 0.07 ms after it is enqueued on average (the wake-up) and is never more than
  7 ms behind; the FIFO is never full. **Measured again on 2026-12-16, with other programs running (a browser, an overlay app, Defender), the same binary was 15 to 25 % slower in CPU in both modes** (off: 122 to 129 presents a
  second, 15 % of slots without a frame, 5.1 ms for a render-only pass; on: 138 to 142 presents a second, 1 to 4 %, 0.8 to 1.0 ms), and the frames ready late rose to 55 to 77 % with the recorder on and 46 to 54 % off: a slower recorder
  puts the GPU's start later behind a slot that was fixed at the present. The comparison is only meaningful between runs of the same hour.
- **Open.** (1) **Start the GPU earlier (M2c):** flush the command buffer at the end of a rendering scope once N draws are recorded, so the GPU runs while the rest is recorded (the bindless walk and the ring caches repeat with
  each flush: measure that). Until then the frames are as late as before and the gain is the main thread's: 3.1 ms an update pass and 3.1 a render-only pass. (2) The drain before an update pass costs 2.1 ms of its main thread. (3)
  Paced movie passes wait for each item (1,568 times, 1.1 ms in the run): correct, not tuned. (4) The census of the perf capture counts calls between the recorder's presents, so its per-present rows are up to a pass behind.
  (5) A window whose textures change under a live ring is not remade with the recorder on. (6) The paced path of `Cmd::Fence` (a fence recorded in a stream) resets its sync on the recorder: the game never uses it.

## Three queued flips by default, and the present timeline (2026-12-16)

- **Why update passes were late.** `perf.json` frames[] now carry each ring present's timeline (`nvn_present_timeline`): `queued_at_present` (flips queued ahead of it), `acquire_to_present_ms` and
  `present_to_slot_ms`. With D = 2 (walking, 144 Hz, GPU split on), 114 of 125 update passes presented with no flip queued ahead: the game spends ~11.8 ms of the update pass before its acquire (3.3 of
  it the drain before an update pass), so the two flips queued behind the pass before have both gone to the screen. The flip then takes the next slot, 5.6 ms away (median), and completes 6.9 ms after
  its present (~5 ms of recording, then the last chunk's GPU tail): 88 to 95 % late. Render-only passes present with one flip ahead, 10.6 to 11 ms before their slot: 0 to 8 % late.
- **The fix: D = 3** (`nvn.h` and `boot.h` `flip_queue`, the user's decision: one 144 Hz frame, ~7 ms, more input latency at high frame rates for frames that are on time; 30 Hz is unchanged). Alternated with D = 2,
  walking, two rounds each: late 0.2 % and 9.5 % (the second a slow spell in frames 8 to 111 of the window, update-pass intervals of 16 to 18 ms; nothing late after it), against 22.5 and 22.7 %;
  update passes 0.8 and 18.4 % late against 89.6 and 95.2 %. Missed slots 0.1 / 0.5 % against 0.0 / 0.3 %; GPU and recorder unchanged.

## The GPU split: the GPU starts before the pass is recorded (M2c, 2026-12-16)

- **What it is.** The game submits a pass as one `nvnQueueSubmitCommands`, and until now the walk made one command buffer of it and handed it to the GPU at the end (`vk_submit_end`): recording (4.6 ms of an update pass, 3.3 of a
  render-only one) and the GPU (4.1 ms) ran one after the other. With the frame-rate enhancement on (`frame_rate_on()`, whichever thread records, so `--recording-thread off` gets it too), `vk_command` now hands the open command buffer to the
  GPU before a draw or dispatch when no rendering scope is open (the last scope was ended by a SetRenderTargets, a clear, a copy or a barrier: the split is never mid-scope) and the buffer holds `next` draws and dispatches
  (`first` for the first buffer of a submit). It is the descriptor split's own path (`vk_queue_flush`; `vk_queue_cb` makes the next buffer and forgets the dynamic state): `vulkan_backend.counters.command_buffers_split_to_start_the_gpu`,
  `gpu_split` in the report, `gpu_splits`, `ring_waits` and `ring_wait_us` per frame in `perf.json`. `run --gpu-split <first>[:<next>]|off`; **the default is 24:128** (about 3.8 command buffers a pass: a submit of 500 draws has 3 to 4).
  At 30 Hz nothing changes: the boot presents 60, 100 and 243 are still byte-identical to the old build's.
- **Tuning (alternated runs, medians of 2 to 3 runs each, walking window, a quiet machine; late = frames ready after the start of their slot, update/render-only = the share of each kind).** No split: late 41 to 56 %,
  render-only passes 25 to 45 %, lag p99 6.5 to 8.5 ms. 32:64 (6.7 buffers a pass): 24.5 %, render-only 6.5 %, p99 3.3, the recorder 5.43 / 4.14 ms. 16:96, 96:96, 48:160, 24:128, 32:128: 21.7 to 24 %, p99 3.0 to 3.5,
  the recorder 4.95 to 5.2 / 3.8 to 3.9 ms (no real difference between them: three buffers a pass are enough). One early split only (32 or 64 draws, then the rest in one buffer): 36 to 46 %; two (24:256): 25 to 33 %, p99 4.4:
  the GPU must be kept fed all through the recording. 24:128 is the cheapest of the group for the readiness it gives. Each split costs the recorder about 0.1 ms (32:64 against no split, the zones that rise: vk_descriptors +0.37 and vk_draw +0.29 ms for 6.7 splits, the state
  emitted again and the per-buffer sets and stamps; vk_queue_submit +0.025 ms a split); the command ring (16 buffers) never ran out: 0 waits that blocked in any run.
- **Result (24:128, alternated with no split, 3 runs each).** 144.0 presents a second (143.8), 0.0 % slots without a frame (0.1), frames ready late 20.8 to 24.3 % (21.3 median; no split 40.0 to 44.8 %, 42.8), lag p99 3.5 ms (8.1),
  update passes late 90 % (100 %; lag median 1.2 to 1.6 ms, p99 3.2 to 5.5; no split 3.0 to 3.4 and 8.6 to 9.5), render-only passes late 4.2 % (27.8 %; lag median -4.4 ms), main thread 7.7 and 1.0 ms (the
  same), the recorder 4.98 / 3.75 ms (4.60 / 3.32), GPU 4.06 ms. Idle window (one run each): 11.0 % late (20.3 %), update passes 45 % (94 %), lag p99 4.4 ms (2.9). **An update pass is still late** whatever the split: its flip's
  slot is the next one after its present (the queue of flips is empty after the update's long main-thread time), on average 3.5 ms away, and the pass completes about 5 ms after its present (recording and GPU now overlap,
  but 5 ms of recording is the floor). Only an update pass planned a slot later (the scheduler's `frame_schedule_next`, one slot of latency for those frames) would make them on time; that is not part of this change.
- **The recording thread's priority (`run --recorder-priority above|normal`, THREAD_PRIORITY_ABOVE_NORMAL on Windows; the default is above).** Alternated with normal, same split: on a quiet machine (3 rounds) frames late 22.8, 18.7, 19.8 %
  against 21.0, 23.2, 22.0 %, the recorder 4.9 / 3.7 ms against 5.1 / 3.8; with four spinning threads on the machine (4 rounds: a stand-in for a browser and other apps) late 53.2 % against 57.0 %, slots without a frame 3.8 against
  4.5 %, 139.4 against 138.2 presents a second, 5 of the 7 paired rounds better and none much worse. A small gain; kept. Under that load the split is worth far more than the priority: no split 129.7 presents a second, 10.4 % of slots
  without a frame, 90.7 % late; split 138.2, 4.5 %, 57 %.
- **Open.** (1) The update pass's slot (above). (2) The per-split cost (0.1 ms) was not taken apart: the bindless walk stamps every registered texture (6,000) for each command buffer, probably the largest part.
  (3) `--gpu-frame-timing` was not looked at with the split (it takes two timestamps around each command buffer).

## The recording thread's cost, taken apart (M3, 2026-12-16)

- **Measuring it without a capture.** `run` reports `nvn.recording_thread.ms_per_pass`: the recording thread's time for every item of a pass (submit, fence, wait, flush, flip copy, present), by the pass's kind (update
  or render-only), mean, median and p95, over the whole run (reserved storage on the thread: nothing allocated in play). The perf capture's "recorder ms" of the sections above carries the capture's own cost
  (zone enter and leave, per-command GPU timing, thread cycle queries: 8 to 10 % of the thread's samples), so 5.0 / 3.7 ms there are 3.7 / 2.7 ms here (walking route, 144 Hz, D = 3, medians; means 3.2 / 2.3).
- **Where the time goes** (a temporary rdtsc instrument in `vk_draw_command`, `build_stage_set`, `bind_handles` and `vk_interp_bank`, taken out again; average ms per pass over the 5,400-present walk, 5,360 passes, 1.85
  million draws; the instrument adds about 0.1 ms; a submit's mean is 2.4 ms). Draws 1.85 ms (5.3 us each): the interpolation layer 0.40 (11.1 million bank calls, 193 ns: pass-cache hits 5.5 million at 131 ns, 0.13 ms;
  banks processed and finished 2.1 million at 217 ns, 0.08; typed and camera banks 1.5 million at 379 ns, 0.11; banks no word of which is read 1.3 million at 14 ns), `bind_handles` 0.30 (`bind_pools` 0.15, the rest
  0.15: handles 0.03, samplers 0.03, texture resolve 0.02, masks 0.02, slot writes and stamps 0.03), the rest of `build_stage_set` 0.25 (`vkUpdateDescriptorSets` 3.2 million calls at 118 ns, 0.07; the set binds 0.075),
  the diagnostic note 0.18 (the two breadcrumb markers of `note_end` 0.10), `emit_state` 0.14, `begin_rendering` and the global set 0.135 (84 scopes a pass), the draw's own start 0.07, shader objects 0.07,
  index buffer and draw 0.04. Outside the draws about 0.5 (state commands, scope ends, the GPU split's submits, the command walk). Nothing is more than 17 % of the thread, and the driver's own calls (vkCmd*, markers,
  submits) are about a third of it. **The bindless stamp is not the big item** it was taken for: `bind_pools` runs 6,200 refreshes (one per command buffer with a bindless draw, 89 us each: 53 us are the write watch of the
  CPU-visible pools, `GetWriteWatch` at 13 us a pool, which cannot be skipped without changing when a texture the game writes is uploaded; 29 us the stamps of 5,900 images' uses; 7 us the slots) and 32 walks (7 ms each,
  at scene changes): 0.15 ms a pass, 6 %.
- **What changed (small).** A draw whose stage set would be written from the same buffers as the last set its kind bound in the command buffer binds that set again and writes nothing (`SlotData::set_memo`: the banks
  and buffer infos compared bytewise; 0.5 million of 3.7 million sets in the walk; `stage_sets_reused_without_a_write`). An indexed draw binds the pool's buffer whole, once per command buffer and index type, and starts at its first
  index (`DynamicShadow::index_buffer`; 1.27 million of 1.69 million index binds skipped; a range that is not a whole number of indices, or past 2^31 indices, is bound at its offset as before). `begin_rendering` builds its
  attachment list in an array (a vector allocated about a hundred times a pass). Alternated against the build before, three rounds, walking, D = 3: update passes 3.70 / 3.17 ms (median / mean) against 3.73 / 3.24, render-only
  2.70 / 2.27 against 2.74 / 2.31, GPU 4.08 against 4.03, update-pass present to done 6.89 (p90 7.40) against 6.82 (7.27): **1 to 2 %, inside the run-to-run noise**. With four spinning threads on the machine (three rounds):
  late 29.7 % (update passes 63.3, render-only 19.7) against 33.2 % (66.7, 24.0), 140.3 against 138.9 presents a second, present to done 7.37 against 7.55 ms: the direction is right, the size is not established. At 30 Hz the boot
  presents 60, 100 and 243 are byte-identical to the build before (and 13 of 13 screenshots of the first 1,400 presents at 144 Hz are identical to it, as they are between two runs of it).
- **Tried and not kept.** (1) Continuing a rendering scope when SetRenderTargets names the targets it already renders into (beginning a scope costs about 1.6 us, and its end a full barrier on the GPU): of 440,000 SetRenderTargets
  commands in the walk, 25,800 (5.9 %) name the open scope's targets; the others change them. Not worth the hazards (a scope's end is the barrier the game's own code may rely on). (2) Evicting the interpolation histories
  every fourth update pass instead of every one (the 0.2 ms of an update pass): a history that is older than the limit and is asked for again keeps its sticky `ambiguous` flag until the next eviction, so the output can change;
  taken out. A cheaper exact eviction (deleting in place, scanning without rebuilding) is open. (3) A bindless draw's answer without the texture lock, and skipping the 5,900 verdict checks while the texture epoch holds: bindless
  draws are 2 % of the draws (30,000 of 1.85 million), and the refreshes are the write watch and the use stamps above, so neither moved the time; taken out.
- **The cost of the breadcrumbs** (alternated, three rounds, same build with and without `--breadcrumbs`): update passes 3.47 / 3.32 / 3.44 ms against 3.67 / 3.59 / 3.56, render-only 2.60 / 2.52 / 2.62 against 2.68 / 2.69 / 2.67:
  0.15 to 0.25 ms of an update pass and 0.05 to 0.15 of a render-only one (two `vkCmdWriteBufferMarkerAMD` and the note a draw: 6 %). Play has them on; whether one marker a draw (the bottom-of-pipe one) is enough for the crash
  report is a decision about forensics, not made here.
- **Open.** The target (an update pass of 3.5 ms and a render-only one of 2.5, from 5.0 and 3.7 *with the capture*) is 2.5 and 1.8 ms without it: 30 % off a thread that has no item above 17 %. What would do it: (1) the
  interpolation layer's compare of whole banks: bounding it by the highest word the shader reads needs the translator to record it per bank (the shaders retranslated; P1's notes); (2) the breadcrumbs (above); (3) the bindless
  refresh: lazy stamps (a slot's and an image's last use named by the command buffer's value, read by `settle_entry` and `vk_defer_destroy`) instead of 5,900 writes, a change to the lifetime rules; (4) descriptor sets: the banks
  c0 and c2 as dynamic-offset buffers of the ring would remove a set update and bind per stage, at the cost of the set layout (the shaders' interface); (5) recording the segments between GPU splits on more than one thread
  (each from a snapshot of the draw state at its start; the interpolation layer is order-dependent and would stay serial). None is a few hours' work; (1) and (3) are the best value for the risk.

## Text speed and patch points (2026-12-01)

- **Patch points** (`src/cpu/patch_points.h`). A list of guest instructions where native code runs first, with the registers in the Context: the generator emits
  `G_SAVE; guest_patch_point(c, <index>); G_LOAD;` before each listed instruction and declares the function in the shards that have one, and `generate` fails unless every point
  is exactly one instruction of the generated functions. Changing the list rewrites only the shards that hold the addresses (one, here: a 30-second rebuild). A point with no handler
  returns at once; a handler runs under the host's floating-point mode (FpScope). This is the general way an enhancement changes the game's code below the function level.
- **The typewriter** (main 0x296604, msg::Message's text update, called each frame while a message prints; the class's RTTI is `msg::Message`, vtable 0xebde18, and slot 3,
  0x2a2c40, is the script binding IsTextEnd: state +9244 == 10). Per frame: an increment from the message's speed value +9944 (24: a global float, [*0xf0c3b0]+176; less than 24:
  24 / speed; 0 or more than 24: 1.0) is added to an accumulator +9948 when it is below the increment; then for each character, at 0x296ca8, the cost -2 / max(X, 1) is added
  (X = [*0xf0bea0]+104, a global time factor), the accumulator is clamped at 0, and the reveal stops for the frame when it falls below 1 (0x296cd4). About two characters a frame at
  30 Hz. The per-character talk sound is 0x2a36a4; at a full stop, U+2026 and U+30FB, 0x2a348c stops the talk animation.
- **Stops written into the text.** Wall-clock waits are checked at the top of each frame: +9268 (set by a wait tag: control group type 0 at 0x2974c4, its parameter, times 1.3 in
  one mode; or a pause with no length at 0x2971a4, from +9832) and +9264. Control type 16 (0x29798c) clears the printing flag +10464 and ends the frame: the text stops until the
  event script resumes it. That is the beat after many sentences in partners' lines (Goombella's chatter in Rogueport: the speaker gestures, then the next sentence comes).
  Control type 3 (0x296e38) is the speed tag (+9944, negative: 24). The control-tag jump tables are at 0xd18552 (types 0 to 17) and 0xd18576 (types 5 to 18).
- **The enhancement** (`src/system/text_speed.cpp`, setting `enhancements.text_speed`: default, fast, faster, instant; Default while Original is on; `run --text-speed`). One patch
  point, 0x296cc4 (`fadd s0, s1, s0`, s0 the cost): Fast multiplies the cost by 1/2, Faster by 1/4, Instant by 0; Default returns before touching anything. Stops written into the
  text are not shortened: timed waits keep cutscene and auto-advancing text as written, and the script stops are the script's. Measured on Goombella's chatter (X in Rogueport,
  30 Hz, frames 1168 to 1186 after the press at 1150): Default about 2 characters a frame (the first sentence complete at about frame 1186), Fast about 4, Faster about 8 (complete
  at 1174), Instant the whole sentence at the first frame (1170); the second sentence follows the script stop at about 1184 at every speed. The run report's `text_speed` gives the
  speed and the characters revealed (each passes the point once).
- **Not done.** An in-game settings row (the Settings tab is `ui/menu/MainMenu_Setting.bfres`, a 3D UI model whose buttons are `Btn_Common_Setting` parts on the bones `Lct_Vibe`,
  `Lct_Bright`, `Lct_TitleBack` listed in `data_ui.elf`'s `s_uiModelPropertyData_MainMenu_Setting`; the box and the value boxes are painted into its 1780x930 BC3 texture; the tab's
  update is main 0x995750 with three entries hard-coded): left for later, by the user's choice.

## Internal resolution scaling (2026-12-02)

- **What the game renders (survey: `run --texture-survey`, `shader --usage`; docked and handheld walks of 1,300 presents and the user's Rogueport capture).** 129 textures are
  GPU-written; every one has NVN flags 0xc (COMPRESSIBLE|IMAGE; the two window textures 0xd, with DISPLAY), and of the 7,425 textures the GPU never writes only five do (four
  CPU-filled transition masks, one linear). The flags therefore separate targets from assets but not screen targets from shadow maps, probes and blur chains (all 0xc); their shape
  does: the screen family is 16:9 within a texel (1920x1080 UI and window, 1600x900 G-buffer and lighting, the 800x450 to 100x56 bloom chain; handheld 1280x720, 1152x648, 576x324
  to 72x40), everything else is square (256, 128, 64, 32, 448x448x4) or tiny. Handheld keeps 1920x1080 window textures and draws a 1280x720 picture in their lower-left corner
  (crop 1280x720). The screen-transition targets stay 1600x900 in both modes. No multisampling, resolves, ClearColor, line width, points, polygon offset, SULD or global atomics.
- **What depends on texel units.** 85 % of draws into screen targets sample by normalized coordinates only. FragCoord x/y is read by six pixel stages, all in one group of passes that
  draw at one third resolution (viewport 534x300 inside 1600x900) and pair it with TLDS fetches; TLDS/TLDB fetches of the G-buffer are in 11 pixel stages; TXQ of a screen target in
  three; one TLD4 with per-texel offsets reads the depth (AO); register-handle reads (TEXB/TLDB) of the G-buffer come from `c14`, so a scale flag must be per texture id. The
  lighting compute stages (3b07dd70f145 and five variants, 16x16 groups over 1600x912) fetch the G-buffer at the invocation's (x, y), store t9/t10 with SUST at (x, y), turn the
  texel into NDC through a uniform holding 1600.0 and 900.0, have no bounds test (the image's end drops rows 900-911), and STG a per-tile flag or light list indexed by workgroup id.
- **The enhancement** (setting `enhancements.resolution_scale` 1 to 4, `run --resolution-scale n`; 1 while Original is on; read at start). A texture is scaled when it is COMPRESSIBLE
  or DISPLAY, 2D, one sample, not linear, not integer or compressed, at least 64 wide and 16:9 within a texel (`vk_scaled_texture_scale`); its VkImage is N times its NVN size, all
  NVN state and regions stay in the game's units and are converted where they meet an image. Shaders (translator aot.3, the ABI in shader_translate.h RESOLUTION SCALING): bit 8 of
  the type-table word marks a scaled id; push words 6 (N), 7 (pass scale) and 10 (sub-dispatch offset); fetches and SUST use coordinate * N + the sub-texel offset (the pixel's
  position in its game texel, from raw FragCoord, or the sub-dispatch's), TXQ divides by N, gather offsets multiply by N, FragCoord x/y divides by the pass scale; at N = 1 a
  uniform branch skips all of it. A dispatch that writes scaled images runs N*N times with a barrier between, so the per-tile buffers stay in the game's tile grid. Viewports,
  scissors, clears and the depth-bias slope scale with the pass; copies scale both regions (a plain copy when they then match, else a filtered blit: the thumbnail readback is a
  downscale); memory transfers into or out of a scaled image go through a reused 1x scratch image; occlusion samples of scaled scopes are divided by N*N; the window crop is scaled
  at present, screenshot and frame capture, and the display's integer mode counts multiples of the game's size.
- **Measured (title 3D scene, GPU busy per present, RTX 5060 Ti):** 1x 6.35 ms, 2x 10.96, 3x 20.03, 4x 36.40 (below the 30 fps cadence); main thread about 7.1 ms at every scale.
  Peak VRAM over the walk 3.53 GiB at 1x, 4.06 at 2x, 4.93 at 3x, 6.13 at 4x; the VRAM stop limit is 8 GiB plus the live scaled images. Validation core: 0 messages at 2x and 3x.
  The 2x pictures resampled to 1x match the 1x ones within animation phase (38 to 57 dB PSNR); 1x is unchanged.
- **Approximations.** A compute sub-dispatch reconstructs positions at the game texel's centre (under half a game pixel); the tile light lists are the last repetition's; TEX/TEXS
  constant offsets on a scaled texture stay in image texels (none seen); passes at one third resolution fetch one image texel per game texel of their input.
- **Pre-existing, unrelated:** `run --unpaced` renders black from present 300 on (seen with the build before this work too).

## Anisotropic filtering (2026-12-02)

- **What the game asks for.** Of the 53 sampler states of a headless walk, 29 are world samplers (mag LINEAR, min LINEAR with mipmaps, no depth compare, no min/max reduction): 26 ask
  for no anisotropy, one for 2x and two for 4x. In the user's Rogueport capture 140 of about 740 sampler uses are 4x and the rest 1 (or 0). The back end has always passed the
  game's value through (`sampler_for`: anisotropy on when the state's float at byte 20 is above 1).
- **The enhancement** (setting `enhancements.anisotropic_filtering`: 0 the game's own, 2, 4, 8, 16; 0 while Original is on; `run --anisotropic-filtering n`, and
  `--anisotropic-filtering-at <present>:<level>` to change it during a run). `nvn::effective_anisotropy` (nvn_enums.h): a world sampler gets max(the game's value, the level),
  clamped to the device's maxSamplerAnisotropy (16 on the RTX 5060 Ti); every other sampler, and every sampler at level 0, is made exactly as before. It applies at once: the
  level is an atomic the play host sets; a sampler slot remembers the level it was written at, so the per-draw fast path takes one more compare, and a slot met at another
  level is written again (raised states get a new sampler, kept in the cache; the others keep theirs). A switch rewrote 29 slots in 0.07 ms in all, with no GPU wait.
- **Measured:** no GPU cost within the noise (title 3D 6.73 ms at the game's own against 6.42 at 16x; walk 4.17 against 4.19). Validation core: 0 messages at 16x and across a live
  change. The far cobblestones of Rogueport keep their cracks and grain at 16x where the game's own filtering blurs them.

## Anti-aliasing (2026-12-09)

- **What the game does.** The 3D is drawn at 1600x900 per resolution step into a deferred G-buffer (two RGBA8 targets and an A2B10G10R10 target with D24S8 depth,
  then lighting passes that read it) and lit into a B10G11R11 target. Tonemapping writes A2B10G10R10 at that size, a `filter.bfsha` stage scales it up to the output (1920x1080 per step),
  and then one full-screen draw of an `aa.bfsha` pixel stage reads and writes that same output in place: a simple FXAA, the console variant (five taps, luma from
  0.299/0.587/0.114, a 1/128 reduce minimum, a span of 8, two- and four-tap blends). The HUD is drawn onto the output after it. No texture of the game is multisampled
  (all 1,732 texture records of an F9 capture at present 23,491 of play have one sample).
- **`aa.bfsha`** holds 14 pixel stages that sample a texture (the FXAA variants) and others that do not (a 6-instruction stage that writes constant white through a
  stencil test, drawn mid-frame). `shader_file_sampling_pixel_stages` finds the first kind at the start; the back end takes a draw as the game's anti-aliasing when its pixel
  stage is one of them and it is one full-screen triangle.
- **Why not MSAA.** Multisampled geometry would need the G-buffer multisampled and every sample lit by the game's own lighting passes; the resolution enhancement is the
  supersampling.
- **The enhancement** (setting `enhancements.anti_aliasing`: fxaa the game's own, off, smaa_low, smaa_medium, smaa_high, smaa_ultra; fxaa while Original is on;
  `run --anti-aliasing <mode>`). Off skips the draw; SMAA 1x (third_party/smaa, the reference shader unmodified, as three compute passes) reads the output and writes an
  image of its own, copied over the output where the draw was, so the HUD after it is untouched. Low and Medium detect edges by luma, High and Ultra by colour with
  diagonal and corner detection. It applies at once.
- **Measured.** The Vulkan self-test's staircase edge of slope 1/8 (64x64, SMAA High): the error against each texel's exact coverage falls from 16.00 to 2.22 along x and
  along y, every column or row gets a blended texel, and nothing more than four texels from the edge changes. In a headless boot to the title, all 659 of the game's passes
  were replaced, on a 1920x1080 A2B10G10R10 output. Title 3D, median GPU frame time (frames 700 to 900): off 3.38 ms, the game's FXAA 3.46, SMAA 3.65 to 3.92 (Low to Ultra,
  within about 0.15 ms of noise); at 2x (3840x2160) the game's FXAA 4.71 and SMAA Ultra 5.28. At 1x, Low changed 21,013 texels of the title's output, Ultra 56,439, and the
  game's FXAA 80,054. Validation core: no messages from the self-test's passes.

## Paper Mache Setup (2026-12-09)

- **What it is.** `PaperMacheSetup.exe` (src/setup/, target `ttyd-setup`, not in the default build) installs the build tools a player lacks and can clone the source.
  It holds no game code and downloads no game files. Static C runtime and no x86-64-v3 flags, so it starts on a fresh Windows install and can report a processor
  without AVX2; it imports only system DLLs (1 MB).
- **Pins** (src/setup/prerequisites.cpp): LLVM 23.1.7 (`LLVM-23.1.7-win64.msi`), Vulkan SDK 1.4.363.1, Git for Windows 2.56.1.2, each with the SHA-256 from GitHub's
  release-asset `digest` or LunarG's `https://vulkan.lunarg.com/sdk/sha/<version>/windows/<file>.json`; Visual Studio through Microsoft's evergreen
  `https://aka.ms/vs/18/stable/vs_buildtools.exe`, checked by Authenticode (signer Microsoft Corporation, chain to a Microsoft root). `--download-only` fetched and
  verified all four (980 MB, 14 s on the reference machine's line).
- **LLVM's Windows installer is an MSI from 23 on** and never touches PATH: one feature, no Environment table, `INSTALL_ROOT` defaults to `C:\Program Files\LLVM`.
  Setup adds `bin` to the machine PATH after installing it; Build.cmd also falls back to that folder when no clang-cl is on PATH. LLVM-C.dll (disasm.cpp) is in the same folder.
- **Visual Studio 2026.** The 18 stable channel's catalog has `Microsoft.VisualStudio.Workload.VCTools`, `Component.VC.Tools.x86.x64`, `Component.VC.CMake.Project`
  and Windows 11 SDKs 22621, 26100 and 28000; Setup adds the workload, the x64 tools, SDK 26100 and the CMake tools (`--passive --wait --norestart --nocache`). The CMake
  component brings CMake 4.3.1-msvc1 and Ninja, which vcvars64 puts on PATH, so no separate CMake or Ninja is needed. An existing 2026 install missing CMake or the SDK gets
  the Build Tools installed beside it rather than changed: the installer's `setup.exe modify` takes no `--wait` (only the bootstrapper does) and its docs do not say
  whether it blocks. Build.cmd prefers an install with `Component.VC.CMake.Project`, then any with the C++ tools. Exit codes follow Microsoft's documented table.
- **Vulkan SDK** installs silently with `--root C:\VulkanSDK\<version> --accept-licenses --default-answer --confirm-command install` (flags confirmed from its `--help`).
- **Elevation.** One UAC prompt starts the same exe as `--worker <job>`, from a single-threaded COM thread. The job names only steps (`install <key> <file>`); the
  helper re-hashes or re-verifies each file through a handle that denies writes and deletes while the installer runs, and runs only the compiled-in command lines.
  That handle (read access, read sharing) still lets an EXE start and Windows Installer open an MSI: both checked. Tested without elevation: a tampered MSI (hash),
  an unsigned bootstrapper and a Git installer in its place (signer Johannes Schindelin) were all refused before anything ran. A missing PATH entry or VULKAN_SDK
  alone is fixed in the user's environment, without a prompt.
- **The default source folder sits under a drive's root** (`C:\switchTTYD-recompilation`), and SHCreateDirectoryEx answers "access denied" for `C:\` itself, so a
  folder that exists is never created again. A clone directly under `D:\` was checked.
- **Tested here:** detection (0.5 s, all ready on the reference machine), `--selftest` (21 checks), window screenshots, and getting the source through both the CLI and
  the window (clone, then the game and Keys folders). **Not tested:** the real installs, which would change this machine's toolchain; they need a clean Windows (a VM).

## Higher frame rate system audit (2026-12-02)

The presentation rate, game step and media clock have different responsibilities. The following map identifies what the extra render passes touch and which behavior must be checked at its own cadence.

| System | Timing and validation |
|---|---|
| World and battle simulation | The task hook at main `0x2e6e54` runs the full task order once per game step. Movement, collision, interactions, enemy AI, scripts, action commands, Stylish windows and RNG in those tasks inherit that clock. Walk, doors and the first Crump battle have replay coverage. Original and 120 Hz reached victory on the same update. Enemy-specific AI and later action commands need their own gameplay evidence. |
| Controller, controller feedback and overlay | Game input scripts advance at the start of each update. The native controller samples pending input every 5 ms of guest time. The play host retains vibration peaks between polls and renews a held SDL motor request every 125 ms of wall time. In the handheld crowd runs, Original made 19,807 controller reads over 6,602 updates. The 60 Hz run made 20,032 reads over 6,677 updates. Both averaged three reads per update. The settings overlay refreshes on the display thread. Physical motor output was not measured. |
| Cameras and visibility | The update-side camera writes the view and lens. Meshes, reflections and lighting can read different representations of the same camera. A small c8 camera buffer can hold the previous pass's view. The harbor replay checks the moving geometry and reflection matrices. Visibility uses GPU occlusion counters from the last completed pass of an earlier game step. |
| Actors, props, skinning and sprites | The update produces poses and animation frames. The render pass can bind continuous model or palette values, per-frame vertices, discrete sprite texture slots and material flags. Uniform interpolation covers eligible banks. The renderer still consumes the game's source vertex and storage buffers at submission. Cloth, deforming geometry, animation frame changes, culling and depth order need coverage beyond the Rogueport walk. |
| Shadows, reflections and screen effects | These draws and compute passes run on every render. Shadow-map layers, G-buffer, lighting, reflection targets, fog, bloom and transitions have dependent reads and writes. A render draw now keys its history to the queue, exact target views and sampled views. Check moving occluders against shading and reflected geometry, especially when a pass uses a differently timed camera, has a history buffer, or reads data through a compute dispatch. |
| Particles and material animation | Changes made by update tasks retain step cadence. Render-side clock reads and draw-order changes need their own traces. Prior Rogueport runs with interpolation off showed small changes in the save block's shading on repeated renders. That evidence does not determine timing for other emitters, effects or materials. |
| Message text, HUD, menus and wipes | Input repeat, glyph reveal, choice logic and scripted transitions advance in their game tasks. Continuous positions, colors and opacity can come from graphics uniforms. Visibility, glyph/atlas selection and state transitions are discrete. The opening book, file transitions and an inn wipe were checked in the earlier walk. |
| Movies | FFmpeg decodes on the extractor threads. Extra paced renders reuse the selected picture. Uncapped enhanced renders advance video against the movie's played audio samples or the guest media clock when the player has no AudioOut, and gameplay updates keep the native interval while the movie plays. An empty queue holds the picture and an explicit decoder end-of-stream buffer ends playback. Picture delivery is checked below. |
| Audio, clocks and asynchronous work | AudioRenderer quanta, AudioOut samples, threads, sleeps, timeouts and the guest system counter continue on the host-derived guest clock. The `--time-scale` diagnostic scales both guest time and virtual vblank periods. Sample-count and wall-time comparisons are needed where render work calls into time-sensitive logic. The install, scene loads and file I/O remain separate from interpolation. |
| Saves, calendar time and randomness | The filesystem publishes a save when the game commits its journal. Calendar conversions come from the host or configured test clock. The first-attack Original and 60 Hz runs each made eight save commits, wrote 285,365 bytes, converted the calendar six times and made seven system random requests totaling 168 bytes. In the first 6,600 updates of the crowd route, Original called the SDK's shared `rand` 4,694,212 times and 60 Hz called it 4,696,158 times. All 16,016 calls observed during extra renders came from the asynchronous `SND_Update` thread. Private random state in translated gameplay code falls outside these counts. |
| GPU resources and display | Extra submissions rotate render resources more often per simulation step. Pool retirement ages in game steps, while release of Vulkan resources still follows GPU completion. The flip timer can deliver a queued frame during a render or update stall. In an A/B run of the same route, 67 deliveries arrived at least one vblank late before the timer, with a maximum delay of 140 slots. The corrected run had zero. |
| Uploads, streaming and GPU synchronization | The game records vertex streams, skinning palettes, texture uploads, storage buffers and compute work into command buffers. The recorder and the GPU can be working on different buffer slots. Resource readiness, fences and occlusion results follow queue completion. A simulation update can publish data before the draw that actually consumes it. The attack and particle traces compare the published data with the submitted draws. |
| GPU diagnostics | Validation messages, frame captures and the optional GPU lifetime checker identify submissions by present number. The lifetime checker retains already-completed resources for a fixed number of extra presents to diagnose late accesses. VRAM peak sampling occurs every 60 presents. Those counters measure rendering work and presentation history. |
| Captures, settings and the benchmark | Input scripts and step traces use game steps. Per-present screenshots, flips and performance captures count rendered frames. The benchmark reports whether it waited for display slots and how often simulation actually advanced. Runs covered an exact fractional display rate, handheld rendering at 2× resolution with 16× filtering, and an unpaced harbor walk. |

The old draw history paired identical key occurrences by their order. The command trace shows common shader pairs used across targets, including `c0b76f06e428` and `3a461f5d98d3` across six attachment sets. The new history identifies render-target subresources, the actual sampled views and the vertex layout. A pair of textures rotating through the same window shares the window's identity. The earlier vertex-address experiment lost more than 6% of cross-pass matches because the game moves some streams. Device-only, nonvirtual vertex ranges can further distinguish meshes. CPU-visible and virtual stream addresses stay out of the draw key.

For a single draw series the source of each uniform bank is checked independently within a pass. Different object buffers at one key make the object bank ambiguous, while a camera or lighting bank with a single source can keep moving. For three frequent stages in the walk, the c10 addresses stayed the same inside a step, and none carried over to the next step. The first draw of a previously unique series precedes discovery of a newly ambiguous source. Once observed, the ambiguity remains while the series is visible. Actor and particle draws that need reliable interpolation despite this ambiguity require stable identity from their producers.

The model draw at main `0x2665c8` carries the model object in x23 and the part index in w19 through the bind at `0x266728`. A c10 vertex binding returning to `0x26672c` carries that identity in its recorded command. The other producer identities observed in `win_04` came from an indexed item record at return `0x3a3fc0`, x21 at `0x1d95dc` and x25 at `0x9e8254`. That lets two draws using the same mesh and material sample the corresponding model part, even when their uniform addresses rotate. The step trace found the model and part pair stable across four steps and unique to one c10 source within each pass for the two dominant render loops. At 144 Hz the walk had 1,728,546 producer-owned requests with zero ambiguity among them, and 160,561 unowned c10 fallbacks.

**Projected decals (2026-12-05).** In present 6277, draws 46 and 49 supplied the two marked brick patches, draw 42 supplied the wall trim, and draws 36 and 37 shaded the floor near the chair. All used vertex stage `6e2c5a355e30`. The decal's vertex stage positions its volume using the first 12 c10 words. The pixel stage uses the next 12 as the inverse to place the texture on the surface reconstructed from depth.

The slot selected at `0x3a3f70` changes occupants when the visible list changes. The producer advances x22 through the source model's decal records in strides of 0xe0 at `0x3a010c`. It skips hidden records and maps the selected buffer at `0x3a0c70`. That buffer now carries the source record's identity into both c10 binds, returning to `0x3a3fc0` and `0x3a3fdc`.

A headless walk and turn at 60 Hz, 2× resolution and 16× anisotropy exercised 14 buffer reassignments across seven stationary decals in steps 1248–1275. Before the fix six stationary draws borrowed another decal's transform and ten forward/inverse pairs disagreed by more than 0.001 in their product. The replay after the fix had the same reassignments. All 567 stationary draws kept their exact native transforms, and the largest error from identity across all 873 measured pairs, including moving projections, was 0.0000054.

At 120 Hz with the diagnostic clock at half speed, the same 28 updates produced 112 presentations. All 1,244 stationary draws kept their native transforms through the same 14 reassignments. The largest error across 1,916 forward/inverse pairs was 0.0000057.

The shader index records which static uniform words serve as scalar floating-point arithmetic operands. The two common vertex stages `6e2c5a355e30` and `64c310849cf2` read just the 12 c10 words at bytes 0 to 44 as floats. Unused words at the end of their bindings used to trigger whole-buffer snaps. The bank cache uses the word layout as part of its key. Direct fields read opaquely, such as control words and handles loaded into registers, stay at the game's value.

Register-indexed inputs matter to this route. Before checking their exact uses, 23 vertex stages accounting for 1,884 of 2,810 traced draws had an eligible indexed bank. Most were c8, including 0xc000-byte transform arrays and 0x140-byte matrix blocks. The translator now follows raw indexed load results through SPIR-V register stores, loads, value selection and control-flow merges. It tracks byte addresses modulo 16, so an opaque use only excludes the possible word positions it can reach. A word position needs verified floating-point arithmetic and no integer, control, pointer or escaped use to qualify. Unresolved addresses cover every position. Individual opaque static words are also excluded.

The c8 integer comparison in `21a9d52965db` and `463f1cfb59c6` uses an address with byte offset `48 × index + 24`. It excludes word position 2 in each four-word group and leaves positions 0, 1 and 3 eligible. `fca17cac0e00` retains positions 0 and 2. `6355dac7ee36` retains 0 and 1. The lane proof brought indexed eligibility from 12 to 1,878 of the 2,810 sampled `win_04` draws, and from 14 to 1,679 of 2,784 harbor draws. The installed set has 1,104 vertex stages with an eligible indexed range, including 681 with a fully eligible bank. Mixed transform arrays may contain several independently classified fields. The verified camera group uses its known source layout so every coupled field shares the same sample. The metadata is CPU-side only and reuses an unchanged native shader pack. Use `ttyd-tool shader --translate` after rebuilding to update the installed index.

In a filtered 144 Hz harbor trace, vertex stage `b21e04fbcf0f` bound a mixed 48 KiB c8 array 168 times. All 148 interpolated copies changed the two moving transform words in the captured head. Across 4,736 raw and displayed word comparisons the excluded word positions remained identical.

Lighting compute stage `e9edec2a7c25` read its c5 view and inverse from the same 0x1f0-byte binding used by graphics. The two 3×4 matrices at the front multiply to identity in the recorded samples. When graphics establishes a valid camera binding, the renderer samples its view, inverse and view-projection once and shares the result among the typed consumers. The exact GPU address and raw matrix words must agree for a compute dispatch to join. The dispatch retains its original workgroup counts, storage and tile lists, and other uniform fields. The camera history follows matching geometry, target subresources and programs across buffer rotation and draw reordering. Model identities with a known producer follow the same rule. A different material texture therefore no longer resets camera or known model motion.

The c5 words at byte offset 0x190 hold the prior game update's view-projection. In two filtered harbor captures of lighting stage `3b07dd70f145`, all 212 samples with a preceding update in the trace matched that update's raw c5 matrix at 0x110 bit-for-bit. Only 130 of those samples matched the current raw matrix. The prior matrix retains the game's cadence through extra renders. The translated index lists no numeric direct read of these words or eligible indexed c5 range.

The first visible mesh can change from one presentation to the next. Previously, a mesh without camera history could make the whole pass jump to the native camera. Over 7,950 presentations at 60 Hz, 1,161 later draws could identify a history that the first mesh had missed. In 590 cases the native pose had changed or its intermediate motion was still in progress. The renderer now checks the preceding pass for the same native pose, or, on an update, for the exact clip matrix named by the new camera's previous-update field. It uses a unique match, with the same physical address breaking a tie only when that candidate is also unique. In the replay, later draws confirmed the selected history 1,160 times. None identified a missed moving history. Across a further 25,450 presentations at 120 Hz, 2,409 later draws confirmed the selection and none identified a missed moving history. When a continuing mesh supplies a full camera whose native link disagrees with the mesh's history, the renderer now drops that history before looking for another. If no unique candidate matches, the new camera starts at its native pose and has no earlier pose to share with the small camera binding. Five focused moving-lighting and reflection captures covered 104 adjacent updates with exact native links and 318 repeat passes with unchanged poses. These captures showed continuous cameras and contained no competing link candidates.

The 12,600-present half-speed crowd replay rejected four camera histories. Three started fresh at the native pose and one recovered from a unique alternate camera. No native-link tie occurred in this run.

A draw that shared its material key with another object could also bypass a known intermediate camera. In the initial 60 Hz capture this happened 132 times, with a maximum absolute difference of 0.2743 in an eligible camera coefficient. Those draws now use the verified camera fields while the other words retain the game's exact data. All 132 corrected bindings fit in the upload ring. After restoring the missing histories, 54,294 such bindings needed the shared camera in the 60 Hz replay, again with zero ring exhaustion.

In the 75 Hz handheld prologue and post-battle crowd run, 19,337,606 camera cache hits agreed bit-for-bit with the independently sampled fields for that binding. Some draws and dispatches ran before their camera was known. All 130 comparable early compute bindings and all 85 comparable early small-camera bindings already had the right displayed values. The renderer delivered all 21,600 submitted flips in their assigned slots. Vulkan synchronization validation reported zero errors and warnings.

The 0x1f0-byte camera block stores the view at word 0, inverse view at 12, another view at 24, lens at 36, inverse lens at 52, view-projection at 68, inverse view-projection at 84 and eye at 116. The renderer checks those relationships before treating the fields as one camera. During intermediate frames it samples the view and the X and Y rows of the lens. For a rigid camera it samples the world-space eye and restores unit-length perpendicular camera axes before constructing the dependent matrices. The game supplies the exact values at the native endpoints. Lighting compute stages can then consume the same derived coordinates as geometry.

**Pipe entry and camera depth (2026-12-21).** Entering the background pipe outside Flurrie's house (`win_03`) switches the near plane from 10 to 1 while the far plane stays at 1,000. The repeated jump check took the new depth offset immediately but blended the depth scale. In a 120 Hz replay at 16:9, the four frames of that update had effective far planes of 128, 180, 306 and 1,000. The first frame clipped the sky. The renderer now takes both Z and W rows from the current projection. In 120 Hz replays at 16:9 and 21:9 the far plane stayed at 1,000 and the sky remained visible in all four frames.

**Ground reflections during a pipe move (2026-12-22).** In present 192182 the grass mirrors the plants and rocks (`reflection.bfsha`, pixel stage `fec1404f7c4e`, draw 123). The patches flickered while the camera moved from the front pipe to the back one. The game moves the near plane with the camera there: 3.67 in one capture and 3.25 in another, with the far plane at 1,000. Since the change above, every pass draws its depth with the current near plane. The stage turns that depth into distance with near and far at c5 bytes `0x1e0` and `0x1e4`, which were still blended between steps, so in the passes between two updates the rays hit and missed at the wrong places.

Three places hold values made from near and far, and all now follow the depth buffer:

- c5 `0x1e0` and `0x1e4`: near and far, read by 102 pixel stages.
- c8 `0x120` to `0x12c`: near, far, near × far and far − near. 196 pixel stages use them for soft edges. The ring can be a pass behind, and then also had the range of the step before.
- c7 `0x8` and `0xc` of the two ambient-occlusion stages (`8952d4ea99ee`, `10e409cdd981`): 1/near − 1/far and −1/near.

A scan of all 7,219 pixel stages for a sampled depth that is scaled, offset and inverted found no other copy. The self-test moves the near plane by up to 0.4 a step and reads back a point 60 units away. At 120 Hz the old rules were off by 8.8% in c5, 11.8% in c8 and 8.6% in c7. All three are now right in every pass. At 30 Hz none of this runs.

In a 144 Hz replay through step 1,535, independent interpolation of the view and its inverse produced 323 moving camera samples outside tolerance. The worst translation error in the product was 8.60 world units, against 0.0000061 for the corresponding native camera. Deriving the inverse removed those mismatches. Directly blending the rotation axes still distorted the basis in 237 of 5,239 moving samples, with a worst dot-product error of 0.244. In the rigid-camera retest, all 5,202 moving samples passed both checks. The worst translation and orthogonality errors were 0.000011 and 0.00000020.

In the moving harbor, the lighting dispatch `3b07dd70f145` and the reflection draws supplied 188 pairs with the same raw camera across 47 presentations. Reconstructing the inverse view-projection from the reflection's displayed eye, rotation and lens disagreed with the native lighting input on all 164 moving pairs. The largest relative coefficient error was 0.01286. The lighting input actually bound after the fix matched in every pair, with a worst relative error of 0.0000035. The prior projection and trailing controls stayed byte-identical.

Across 18,500 presentations on the route into battle, the earlier camera code produced 38 lens/view-projection mismatches in 45,309 matched camera buffers. Its worst relative error was 0.00187. The same route after reconstruction had zero mismatches in 45,250 buffers and a worst relative error of 0.00000013. All 10,692 moving camera sources in that run passed the native layout and rigid-basis checks.

The 256×256 target pair 4330 and 4331 in `win_04` has multiple moving c5 views, including view X 2.6416, −0.1389 and −2.1571 across three updates. A stage-filtered trace prints the target layers and the c5 view-projection matrix at byte 0x110. In the `b08e0c9bd648` pass, exchanging one sampled texture among IDs 1032, 1026 and 1076 used to make the view-projection skip an intermediate frame despite small matrix changes. After the fix, all 20 sampled on-time updates at 60 Hz showed exact midpoints within one float rounding, with a maximum coefficient error of 2.4 × 10⁻⁷.

The main view moved in the `gor_00` harbor route. At 144 Hz, 227 bindings of the small c8 range held the previous pass's exact c5 view on moving updates while other draws already used the current one. All 227 came after a graphics draw that held the current c5 view. The c8 range contains a view at 0x00, projection at 0x40, view-projection at 0x80, the inverse rotation at 0xc0, the view's Z axis at 0x100 and the camera position at 0x110. In 57 moving Original samples the c8 projection times the c5 view reproduced the c5 view-projection within 3.3 × 10⁻⁶. The renderer matches the c8 fields against the exact current or preceding c5 view and the other matrix relationships, then uses the same sampled camera for the whole verified motion group. A conflicting camera match keeps the original binding. A recognized camera layout supplies its sampled lens as well as its view. Other layouts require the original lens to agree. Other c8 sizes and unrelated controls use their normal binding rules.

In the filtered harbor retest, c5 and c8 showed the same view-projection in all 384 measured draws, against 352 mismatches in 400 draws before the handoff. All 136 lagged bindings in the retest were corrected. The maximum error against projection times shown view was 4.1 × 10⁻⁶, and 45 scheduled eye-X samples matched within 4.8 × 10⁻⁷. A full run matched 1,099,047 small camera bindings and found 4,635 lagged bindings with zero ring exhaustion. The lens and unrelated control words stayed byte-identical. At 59.94 Hz (60000/1001), 9,818 frames reached the display with zero late or invalid deliveries. Audio stayed at 48 kHz with zero clock resyncs. The cadence report counted 155 one-second buckets with 30 update steps.

In the first-attack trace at 60 Hz, 564 shadow caster draws matched a full-resolution draw's model producer, exact c10 buffer and first twelve raw matrix words. For 304 of those draws the displayed matrices differed in zero-based words 1 and 5. Both visible vertex programs load all twelve words and send the missing values through floating-point position math after moving their raw bits through registers. The earlier direct-offset rule looked only at the instruction that read the uniform and missed those uses. The translator now follows directly addressed words through the same register and control-flow analysis as indexed loads. A proven numeric use enables interpolation only if the same raw word has no opaque use. The regenerated index includes all twelve matrix words in both visible programs and excludes word 12, which participates in an integer comparison. All 10,675 SPIR-V modules remained byte-identical.

The retest found the same 564 matched caster and visible-model pairs, including 315 moving pairs. The first twelve displayed words agreed bit-for-bit across all of them. Before the fix, the maximum absolute coefficient difference was 0.058053. Of the matched pairs after the fix, 270 used interpolated data. The moving matches use the 128×128 caster path. The twelve matched 512×512 caster draws stayed stationary in this capture.

The command trace also shows GPU work that only runs on update passes. In `win_04`, stage `762c46a6fb3f` draws three fullscreen triangles into a 256×256 RGBA16F target using fragment coordinates and c6. Another stage writes one draw into the same target pair on every pass. The trace did not resolve a sampled consumer of that pair.

The indexed particle archives identify 222 distinct vertex and fragment program pairs across `gor`, `win` and `MAR`. In the harbor capture, `gor` particle compute stage `2edeb291013b` made two one-workgroup dispatches on each of five updates and no dispatches on either sampled render-only pass. It uses two sets of physical storage bindings. The draw counts agreed across both same-step comparisons, and all 22 matched draws used identical shapes and raw uniform words. Ten changed displayed c8 words after interpolation. The `win_04` traces add 22 same-step particle draw comparisons with the same counts, shapes and raw uniform words. The observed emitter work follows the update cadence. The capture covers the reported bindings and words in these routes.

The winning arena route opened no new particle archive between the stage load and the return to the field. It had already loaded `CMN`, `MAR`, `NPC`, `EMY`, `gor`, `aaa`, `dmo`, `muj` and `sys`. No draw or dispatch in the five captured arena-introduction presents matched the eight small archives checked, including `win`. This sample precedes player attacks and leaves attack effects and the larger `CMN` and `EMY` archives unmeasured.

In battle, harbor and `win_04` command traces, 4,304 matching textured draws bound the same texture objects and views between each update and its extra renders. Twelve matched dispatches also kept the same reported storage buffers and their captured words. The texture trace covers statically resolved handles. Frame capture records vertex stream addresses, strides and attribute types separately, so the command trace alone cannot support a comparison of vertex contents or bindless selectors.

The focused first-attack vertex probe checked all six indexed position fetches of each draw using vertex stage `898b66a5feeb`. The 32 update-pass draws and 24 extra-pass draws at 60 Hz all matched Original's attribute-0 bytes. Each extra draw also matched its update pass's stream address and index list. Across the same eight game updates, the all-stage comparison sampled 640 update draws and 240 extra draws in vertex stages `0f79b3cb7821` and `6355dac7ee36`. All sampled position digests matched Original for the same update, shader, target, draw parameters and index layout. All 240 extra draws also kept the positions and stream addresses used by their update passes. The probe covered every index of 814 quad draws and eight indices each from the other 66 draws. The typed uniform paths carried the measured animation motion. Other vertex producers and unsampled indices require separate evidence.

The battle comparison counted 1,317,579 vertex-buffer binds in 3,960 Original presents and 2,636,026 in the 7,950-present 60 Hz run. The latter ran 38 additional updates. BufferMap calls increased from 3,029,685 to 3,074,531, with the same buffer creation, finalization and dirty texture-page counts. Both runs issued zero buffer fills, buffer-to-buffer copies, texture-to-buffer copies and GPU uniform updates. Those totals count native operations and cannot identify writes made directly to mapped memory.

The 60 Hz run repeated render-side texture copies. Four earlier detailed captures contained 15 small RGBA8 copies into 128×128 and 256×256 textures and four full-size D24S8 copies. Mip generator `01f7b49eaaee` samples each small target after its copy and writes image levels. Each full-size copy destination was already cleared and drawn before its first depth lookup in that frame. In the matching battle and harbor phases, lighting dispatch `3b07dd70f145` reads storage slot 3 and writes slot 1, with those ranges disjoint. `e9edec2a7c25` also reads slot 0. Its stages do not read the slot 1 output as an input. The traced particle update can read and write the same logical storage slots, so its observed simulation-only scheduling is significant.

The battle's 0x60-byte c8 block is a two-joint skinning palette. The vertex programs index 48-byte matrices with vertex attribute 3. The stock routine at main `0x1fc244` writes the palette into alternating buffers, and the bind returning to `0x2669c0` takes those buffers from the same skeleton. The Original recorder selects the newly produced slot while its visible draw uses the previous slot. In the stage-filtered 60 Hz comparison, the update pass matched Original's raw visible palette for all eight sampled updates. On all six updates with a captured extra render, the extra render already selected the palette that Original would show on the next update. Both modes made 16 native palette uploads in the capture.

The shadow caster and visible model consume that palette at distinct points in the stock command stream. In an all-stage Original capture, the caster bound the next update's visible pose in all seven comparable updates. At 60 Hz the 18 caster and 13 visible draws in each of eight inspected update passes shared a producer identity but bound distinct slots. The renderer uses each consumer's update-pass palette as that step's raw interpolation endpoint. It keys the source by both buffer creation IDs, the queue, shader stages and attachment views, and checks the earlier slot's pool and contents. A substituted palette lives in the Vulkan submission's ring while the next update may rewrite either native slot. The same correction applies with interpolation disabled.

The corrected 60 Hz capture held the visible model's update-pass palette for all 39 extra draws that selected the later slot, and all 54 matched caster draws retained their own update-pass palette. With interpolation disabled, the same checks passed for 65 visible and 90 caster draws. Every extra draw tested bound its exact native endpoint for that consumer. With interpolation enabled, 468 moving visible coefficients and 432 eligible caster coefficients sampled after a completed preceding step matched their scheduled midpoints within 4.8 × 10⁻⁷ and 3.0 × 10⁻⁸, respectively. Across all six tracked vertex stages, 2,280 displayed words changed and all fell in verified numeric lanes. Neither run exhausted the palette ring. Both native slots kept the same contents throughout each of the eight traced updates. The next update could still write its selected slot after the preceding GPU submission queued, so a substituted buffer retains its snapshot until that submission completes.

The same native producer bound palettes of 0x90, 0x240 and 0xae0 bytes in this scene. Only the 0x60-byte binding showed a slot advance in the measured render-only passes. For the larger palettes, the source address and the first 128 bytes stayed identical in 124, 380 and 52 matched extra-pass draws, respectively. All 96 sampled uploads by the exact native writer occurred on updates, including a 0x330-byte palette that had no observed bind. The larger sizes retain their direct binding. In the small visible palette, the moving coefficient positions were 0, 1 and 3 modulo four. The shadow program uses positions 0 and 1 for interpolation because some paths use position 3 in integer bit extracts that select another palette address.

NVN samples-passed queries run during extra renders. The `win_04` 1,230-present Original run counted 5,370 query resets and reports and the 2,460-present 60 Hz run counted 10,378 of each. The resets track the reports, which makes each pass's counts independent. A twelve-step harbor capture found both operations in the model draw's render path 0xd, returning to main `0x26700c` and `0x267404`. Original and 144 Hz alternate between two fixed sets of 18 destinations per update. Every render-only pass reports into that update's active set again. The shared `DefaultObj` and `PeraChara` callback at main `0x265514` toggles both indices, reads the selected 64-bit counts and stores a visibility ratio in its render context. The slots are the same buffer records used by the reporting draw.

In a second harbor capture, all 216 CPU reads per mode took place on the update pass. All 180 reads with captured history followed a completed report for the same address from two updates earlier. At 144 Hz every such report was from the last render pass of that step, and the counts for all slots agreed on the source pass. Across 216 destinations matched by update and report order, the mean absolute difference from Original was 18.73 samples on the last pass and 149.22 on the first. The last pass disagreed with Original on zero versus nonzero once, compared with six times on the first pass. The later samples better match the native pose in this route. The capture did not find a visibility-read race.

The 144 Hz `win_04` run delivered 5,899 frames on time, zero invalid frames and zero GPU wait timeouts. The unskipped opening at 60 Hz consumed all 3,256 video pictures and 6,277 audio buffers to the natural end. A 2,530-present 60 Hz run loading `gor_00` reported zero Vulkan synchronization validation errors and warnings.

In paced playback, render-only branches at main `0x9530ac` and `0x9530b4` follow the native current-picture path at `0x9531bc`. At 144 Hz, all 599 video buffer handoffs in the corrected capture were on updates. The median video PTS relative to audio taken into the game's queue changed from +1,488 ms to −197.67 ms, compared with −197.00 ms in Original. The game has taken more audio than AudioOut has played because it queues samples ahead. A separate capture followed each decoded buffer through sampled source bytes for both texture planes, the sampled luma and chroma bindings, the queued flip, and the flip's delivery by the display timer. Both paced Original and exact 60,000/1,001 Hz delivered all 3,256 distinct successive pictures. In Original all 3,255 picture changes were two display slots apart. At 60,000/1,001 Hz, 3,248 changes were two slots apart and seven were one slot apart. The timer delivered each change in its assigned slot. The median video PTS relative to played audio samples was −31.73 ms in Original and −50.63 ms at 60,000/1,001 Hz. Both runs played 5,210,496 samples per channel. The final picture remained selected for about 2.5 seconds after it first appeared. These are headless game-flip measurements.

Before the uncapped fix, a capture advanced from 0 to 3.867 s of video PTS in 2.263 s of wall time. The picture was 1.571 s ahead of the played audio at the last new picture, and repeated empty queue polls marked the movie finished while the decoder was still live. The opening script also retires the picture after about 3,330 game steps. Uncapped gameplay could reach that step deadline in roughly half the movie's running time. The movie window now keeps game updates on the guest clock at the requested native vblank interval. Uncapped draws independently take only a PTS-due queue entry at main `0x9530c8`. Main `0x953594` holds the current picture if the queue has no due entry. The decoder's explicit end-of-stream entry still passes through the native handler.

The corrected uncapped opening delivered all 3,256 pictures up to PTS 108.500 s in 108.5016 s of wall time, with 30.00 game updates per second. Every one of 12,977 flips used the expected picture's luma and chroma textures, and samples from all 25,954 plane uploads matched their decoded source. Median video PTS relative to played audio was −28.67 ms. The last picture first appeared on pass 16782. On pass 16783 the renderer and decoder both signaled end of stream, with 5,209,371 audio samples played per channel. The last picture stayed selected for 2.39 s. AudioOut played all 5,210,496 samples per channel by the last flip, with zero dropped frames. The same process later opened the movie again. Its first 840 observed pictures advanced 27.967 s of PTS in 27.965 s with a median −29.54 ms audio offset. The native restart flushes both decoders and the queued renderer pictures before seeking the extractor back to zero. A manual seek or pause during a later event movie remains unmeasured.

An uncapped run at `--time-scale 2` showed all 2,920 consecutive pictures from the sampled opening, advancing video by 97.300 s in 48.6504 s of wall time. Every observed pair and plane upload matched, no PCM frames were dropped, and the first and last picture offsets against played audio were −77.17 and −77.46 ms of guest time. The present limit ended this run during the movie.

A final paced 60,000/1,001 Hz retest delivered all 3,256 pictures in order on update passes, all 5,210,496 audio samples per channel, and zero late deliveries, invalid frames or GPU waits. The assigned and delivered picture intervals agreed on 3,243 two-slot intervals, ten one-slot intervals and two three-slot intervals. Median video PTS relative to played audio was −29.33 ms. The renderer and decoder reached end of stream on the same pass. The two fractional runs differed by a median 21.04 ms at the same picture PTS. Their median offsets relative to Original were −19.10 and +2.10 ms, with at most 30.17 ms of extra delay in the observed pictures. Played audio elapsed across the 108.50-second sequence agreed with video PTS elapsed within 22.6 ms in both runs, with no audio clock resyncs.

Before the final clock fix, uncapped movie updates followed guest time while uniform interpolation counted renders. At 60 Hz, 3,260 of 3,327 opening-movie steps had more than two renders, and their second render arrived a median 7.17 ms into a 33.33 ms update. A changing uniform could reach its endpoint at that second render. During uncapped movies the renderer now samples guest time once per pass and clears interpolation history when it enters or leaves that clock. The complete opening used the movie clock on 13,789 render passes with two clock changes. Both decoders completed, processing 3,256 video pictures and 6,277 audio buffers. A separate skip and re-entry run changed clocks three times and dropped zero PCM frames. The movie pictures use their PTS clock and the host settings overlay uses its display thread. The opening captures did not isolate a visible moving guest overlay.

The seven packaged movies are 30 fps VP9. The opening contains Vorbis and takes the native `audio/vorbis` branch that creates the PCM decoder and AudioOut; the six remaining movie containers contain Opus. The TEC event resources explicitly start background music and monitor sound effects alongside movie events. The offline codec check decoded two of those Opus sources. Playback synchronization at the actual later event stages remains unmeasured.

The prologue sweep in `gor_00` reached the full first battle in Original and at 60 Hz. `gor_00_Osoware` owns the earlier field encounter through `mac_0_021`, and `gor_00_1000Tai` owns the field scenes before and after the battle. On both runs the later field dialogue led to battle stage `bti_01`, the Crump battle unit and its first dialogue `mac_0_b_t1_000`. The battle system separates attack selection from target selection. Releasing the stick after entry and tapping A every 12 steps advanced the Original and 120 Hz runs through Crump's `mac_0_b_t1_002`/`003` and Goombella's `mac_0_b_t1_004`–`007` in the same order. Both normal-speed runs loaded the victory music at step 5111. Original returned to the field and produced `mac_0_025` at steps 5753–5833. At 120 Hz screenshots from steps 5770 and 5800 independently identified the same line. This run completed 6,476 game updates and 25,450 presentations. An earlier accelerated Original run (`--time-scale 2`) loaded the music at step 5125.

The moving harbor trace contained 98 draws whose pixel stage matches a variant in `reflection.bfsha`. Four draws per sampled pass paired vertex stage `5339eb0213b4` with pixel stage `c3aa59ff7660` and both camera bindings. In a 144 Hz run filtered to this pair, the two shown view-projection matrices agreed in all 208 draws across 52 presentations, including 172 draws between game poses. Multiplying the lens by the shown view reproduced the shown clip matrix within 6.3 × 10⁻⁶. The lens and unrelated controls stayed unchanged.

The exact display-matching path at 60,000/1,001 Hz delivered 9,818 queued frames with zero whole-slot delays, invalid frames or GPU wait timeouts. The audio renderer ran at 48 kHz with no clock resyncs. The 360 Hz harbor run delivered all 14,900 submitted frames on time and dropped 4,560 render-only slots before submission. Median and p99 time between submissions were 3.92 and 10.82 ms across boot, loading and gameplay.

A scripted 46-second run of the normal play executable selected the monitor's 144.001 Hz mode. The 1280×720 FIFO swapchain received 5,965 game flips. The mailbox dropped zero and the flip timer delivered every queued frame in its assigned slot. The window presented 2,160 images from seconds 30 to 45, and both the game and display reported 143.97 fps in the final reporting interval. Boot and loading included eight scheduler restarts. The 48 kHz audio device had no underruns, overruns or trimmed frames. The display thread shut down normally and both shader compilation counters were zero.

In a second normal-play run at 60 Hz, an in-game script opened the settings overlay, switched from FIFO to mailbox presentation, and closed the overlay during the opening. The display received 1,624 game frames, dropped zero, and made 2,741 presents including overlay redraws. Its final rate was 60.04 fps. The 48 kHz audio device again had zero underruns, overruns or trimmed frames.

An unpaced 120 Hz run loaded the harbor and rendered 15,000 frames in 3,750 game updates. In a 300-frame gameplay measurement it produced 159.5 frames per second. Median and p99 intervals were 5.12 and 11.39 ms. The busiest CPU thread used 3.72 ms per frame and median GPU work was 4.62 ms. The benchmark target is 2.778 ms. Captures now identify display pacing explicitly and report the measured update count and rate.

With Original enabled, all six PNGs captured at presents 306 through 311 matched their earlier Original counterparts byte for byte. In the 120 Hz first-battle replay, 6,458,712 model-uniform requests carried a producer identity. None of those requests had conflicting sources, the upload ring had room for every interpolated buffer, and all 22,298 delivered frames arrived in their assigned display slots.

Three sets of consecutive game screenshots were checked for a single-frame flash. At 640×360, a pixel counted when its largest channel change was at least 48 on both sides of a frame and the two surrounding frames agreed within 8. The largest connected returning region was 13 pixels in 18 triplets from another 120 Hz save route (`gor_01` and `tik_22` scripts loaded), eight pixels in ten first-battle triplets at 120 Hz, and 19 pixels in five moving-harbor triplets at 144 Hz. This measurement covers isolated, high-contrast flashes within those sequences.

In the post-battle crowd, the same test initially flagged a large dark moving object on the update pass of 60 Hz step 6111. At 320×180, all 545 returning pixels in its region matched the first Original run at step 6108 bit-for-bit. At 60 Hz step 6112, 266 of 308 pixels matched Original step 6109 exactly and 296 were within four levels in every channel. The repeated Original replay itself shifted the first observations of `mac_0_027`, `mac_0_028` and `mac_0_029` to steps 6107, 6393 and 6491, compared with 6111, 6403 and 6503 in the first Original run. Scene comparisons therefore aligned the moving object as well as counting steps. In the other recurring region around pixel (201, 99), update-pass images at steps 6239–6241 displaced the local image by one pixel in opposite directions from each adjacent endpoint. The corresponding final passes matched the first Original replay's position. Original also showed more high-contrast returning pixels in the examined 6239–6241 and 6349–6351 triplets. The measured effects included native motion and the expected intermediate positions.

The half-speed trace around steps 6237–6242 matched 351 sampled c7 sprite and c9 model binding prefixes between an update pass and its extra render. Those source prefixes stayed identical and had no conflicting values within a pass. The shown c8 camera changed by 0.1 in the view translation where the shared camera supplied it. The shadow sprites also had small changes in their c10 transforms. This trace covered one extra render in the window and sampled the first words of the larger banks.

A later 180-frame uncapped harbor capture measured 130.12 fps, with 6.41 ms median and 13.24 ms p99 intervals. It included 45 updates. The busiest CPU thread took 5.44 ms per frame and GPU work took 4.85 ms at the median. An earlier 180-frame run of the route measured 159.24 fps with about ten fewer draws per frame. Neither reached the 360 fps target.

That run did not cover pipe entry and exit. The shared pipe script changes actor position, animation, depth handling, shadows and camera state. The Rogueport square and its basement return were identified in the map-link records.

### Shape motion, interaction and message playback

The shape writer at main `0x1f5d10` transposes three rows of the input transform into the first 48 bytes of a 256-byte block. The following word is a skin influence count. The renderer now carries the current and preceding uploaded pose through the shape bind. A face that becomes visible after Mario changes expression can use its preceding pose even on its first draw. The pipe transition model `Capt_DokanMove` contains nine rigid shapes on a ten-bone skeleton. The plane, roll, vertical roll, ship and bellows Mario models also use skinning. The skeleton writer at `0x1fc244` writes one 48-byte affine matrix per smooth or rigid palette entry. Shape and palette sampling now uses the producer's buffer lifetime and render target across material changes. Visibility, facing and teleport discontinuities select a complete transform.

The pipe wipe also deforms vertices through `vat.bfsha`. In the transition capture at present 15486, draws 147 and 158 read the frame count and selector from vertex c6 at bytes 0x14 and 0x18. The position and rotation textures are 1024 by 200 with nearest sampling. Each of the 40 frames occupies five rows, so interpolating the selector moves the lookup onto another vertex's row. All three vertex variants use the same base UV at attributes 0x100 and 0x104. The renderer keeps both material fields exact and interpolates positions and rotations after sampling the two native poses.

In the 60 Hz airplane capture at present 1694, both visible airplane draws (100 and 101) have an identity shape transform, two skin influences and a 576-byte joint palette. The `MAR_Plane` skeleton has 12 smooth palette entries. The mapping call returning to main `0x1fc27c` identifies the skeleton and the slot about to be written. Tracking that upload supplies consecutive poses even when a render target first sees the plane. The color, depth and shadow views can still select their own native endpoints. Both exact and blended poses stay in submission-owned memory while the GPU uses them.

An offline check used the five complete joint matrices in the captured uniform head and a synthetic two-unit movement along X. On a view's first draw at half a step the previous sampler showed 74.863113 for the first joint. The corrected sampler showed the expected 73.863113. The check also covered a one-slot overwrite, rotating slots, display of the exact endpoint and a gap in the uploads. The capture contains one presentation. Visual confirmation during flight is pending.

The subsequent capture at present 7484 exposed a different failure in sustained flight. Draws 10–28 had the airplane's earlier palette slot bound on the same color and depth targets as the airplane. All 19 scenery shapes had zero skin influences. Their vertex shaders test the word at c10 byte 48 and take the rigid shape path, leaving c8 unread. Draws 90 and 91 used two influences and the other slot. Counting both slots as poses consumed by the airplane marked its history ambiguous and made the halfway render show the full game update.

The native shape writer stores the influence count from its resource at byte 90 into the shape uniform at byte 48. The renderer identifies these live shape buffers at upload and checks the count on the buffer bound for the draw. In an offline replay of the capture's color-target draw order, only draws 90 and 91 contributed a palette pose. Using the captured joint data, the first joint's halfway X and Y positions were 25.1479 and 21.9791. Before the correction they were already at the endpoint, 24.9369 and 21.8032. Both airplane draws matched the expected quarter-step, half-step and endpoint values across all five complete captured joints.

In the yellow-object capture, draws 61–65 use compacted instance lists. The native writer at `0x3897e0` advances the output slot only for a visible source item. Both pages of c12 and the parameters in c13 follow this ordering. The c13 selector in the second word chooses a group of eight matrices in c8. The renderer records the source ordinals during compaction and matches records by those ordinals when sampling a later step. The selector retains its integer value.

In the red Toad capture, draws 99, 102 and 118 describe the same light space in the stencil volume, shadow caster and receiver. The first two rows of the volume's inverse equal half the caster's projection rows. Its third row applies a factor of −0.01 and a depth offset of 0.5. The receiver supplies both the projection and its inverse. Draws 168, 171 and 187 reuse the target with a second projection. The renderer recognizes these relationships and uses each shadow's native light space throughout its passes while sampling the moving geometry.

At present 23491, draws 682 and 683 own the airborne scraps. Their vertex program reads a local position and a displacement per emitter tick from separate per-particle streams. The particle update computes that displacement by subtracting the old position from the new position and dividing by the timestep at byte 40 of the dynamic emitter block. The vertex shader uses the clock at byte 32 for particle age, rotation and lifetime checks. Both the position stream and that clock previously advanced only on game updates. The renderer now samples both at the same time using the particle's own displacement and the elapsed clock of its position stream. The shader archive names the inputs and uniform binding. Sixty-five vertex programs expose this interface.

An offline GPU check used the captured flying-paper program and emitter settings with controlled particle inputs. At a quarter, half and three quarters of a step, all four clip coordinates matched the original shader evaluated with the corresponding position and time. At the native endpoint the coordinates matched bit for bit. A stationary emitter clock, a restart and a newly observed stream all produced zero rewind.

Draws 21 and 27 show the pink cans. Draws 249 and 254 cast their shadows into a 256×256 map. The receiver in draw 269 projects their centers to (108.52, 187.65) and (100.68, 193.26), inside the captured footprints. The light view in the Shadow block maps the scene camera's eye to the origin within 0.000002 world units. The caster's View block contains a standalone light projection. All 16 casters used this layout, while the 102 other depth-only draws with a vertex View block used the ordinary camera layout. The renderer now keeps the native light projection in both the caster and receiver. In an offline check with a controlled four-texel light movement and a newly visible caster, independent receiver interpolation displaced the first can's lookup by two texels at half a step. With the fix the caster and receiver agreed at 108.52.

Message rendering builds four 72-byte vertices per emitted glyph. The resets at `0x297768` and `0x297860` expose the preceding glyph counts for the two text layers. The renderer samples their positions and the opacity of newly revealed glyphs after quad construction at `0x276274`. The effect decay at `0x275610` and tick increment at `0x275638` advance on game updates. These changes were checked offline. The jump, paper moves, pipe traversal and the two captured scenes still need a visual check in motion.

### Great Tree and Boggly Woods motion (2026-12-14)

The Punies share a sprite array. At `0x942074` the writer has already sorted visible sprites into opaque and translucent lists for the animation batch. It packs the lists consecutively into c12. Each 64-byte record starts with a 3×4 transform. The array address and the original index identify the same sprite across changes of batch or slot. Only the transform needs interpolation.

The airborne flowers use the particle interface described above. The clock at byte 32 advances by the **previous** step length. The displacement stream uses the **current** step length at byte 40. When those lengths differ, position and clock need separate offsets for the same fraction of a step. In a 120 Hz replay, 534 intermediate flower draws crossed a change in step length. All sampled the same fraction for both values.

The vertex shader for draws 322–327 at present 10334 also uses the displacement to orient each petal. Rewinding position and time alone left the turn concentrated in the first frame of a step. The renderer now keeps the previous displacement and velocity streams on the GPU. The fourth word of `sysLocalVecAttr` gives the birth tick that identifies a continuing particle. Direct reads of `sysLocalDiffAttr` blend the two directions. Position reconstruction still uses the full current displacement.

To measure the turn, a temporary vertex probe recorded the four projected corners. For each complete four-frame step at 120 Hz, the check removed center motion and summed the distance traveled by the four corners. For visible particles whose normalized direction changed by over 0.05, the median share of that distance traveled in the first frame fell from 75.3% (267 turns) to 25.1% (155 turns) on the same route. Even movement would give 25%.

The foliage task at `0x37969c` scrolls and damps a pair of alternating 256×256 displacement textures, adds contacts and ages them. Extra presentations must reuse the current texture and its exact texel origin in c14. The texture barrier and binding still run on every pass. At 120 Hz all 8,952 foliage draws on extra passes used the update's texture, and those passes made no writes to the pair.

### Recycled list rows and particle timing (2026-12-17)

At present 99829 the Badge List uses owned shapes. The game reassigns visible slots as it scrolls. In a replay, a slot jumped about 142 pixels against the scroll when the visible content moved 22 pixels along a 164-pixel row. Searching nearby draws by material missed these transforms entirely. The renderer now retains the previous positions of clipped shapes in canvas space. A column of evenly spaced copies of a mesh gives the row pitch. Each position starts at the nearest previous row, extending the column by one at the edge. Layers sharing that position use the same translation.

The Sound Gallery uses a separate mesh for each title. The selected row also replaces a regular background with several offset layers. At 120 Hz a 99-pixel row change separated the letters from the background by as much as 49.5 pixels. The renderer checks the spacing of the previous positions in each clipped column, allowing gaps in a repeated mesh and using the whole column for unique meshes. An offset layer shares that motion when it maps back to a previous position modulo the row spacing. Holding Down then Up produced 101 reversals before the change. The next run crossed 40 row changes in 828 frames with no reversals or separated layers. At 144 Hz the Badge List still kept all 25,624 sampled pairs aligned.

The particle interface includes emitters without a displacement attribute. Their shaders animate by age. The translator now recognises the position and velocity pair and the plugin strip layout. It samples the dynamic clock once and leaves the other reflected continuous fields available for interpolation. The program and static block identify the resource. Within a pass, one dynamic block can serve many depth-sorted draws of the same emitter.

- **Walking clouds.** Each footprint creates new emitters. When an older one expired, all later ones shifted in draw order and lost their histories. Each live emitter now claims one preceding emitter of the same resource whose clock plus its previous duration equals the current clock. At 120 Hz the two smoke layers previously missed 872 intermediate samples. After the change all 3,840 continuing samples had the expected fractional time, and no new cloud inherited the previous cloud's time.
- **Boggly Woods, present 121073.** Four `FlowerA` and fifteen `Petal` draws use individual instances. Walking right from the woods save at 144 Hz produced 4,588 intermediate draws with the expected clock, including 319 across a change of step length. All 3,408 sampled petal positions agreed with the interpolated endpoints within 0.000002 units.
- **Flurrie, present 140588.** The gust and trailing smoke use the emitter clock. The spiral clouds also have CPU-built strips. A 42,240-byte shared buffer exceeded the old 16 KiB limit even though each strip used only 38 vertices of 80 bytes. The renderer keeps the active range per binding, including the first vertex or instance, and checks the birth tick before blending a particle across steps.

At 144 Hz a headless replay switched to Flurrie, held the wind action and scrolled the Badge List in both directions. Across 999 list frames, 18 slot reassignments produced no reverse movement and all 28,740 sampled layer pairs stayed aligned. The gust showed 855 distinct times across 179 game updates. The first vertex of 2,255 blended strip draws matched the expected intermediate position within 0.000003 units. The probes checked renderer inputs and were removed after measurement.

### Hammer shake, pipe wipes and battle controls (2026-12-15)

In present 45923, commands 412 and 413 write depth under the puddle surfaces drawn by 595 and 594. The depth pass uses the effect camera in c8 and the surfaces use c5. A hammer strike changed both views but left the position vector at c8 byte 272 unshaken. Checking the position as part of the matrix match made the two passes sample different moments. The renderer now matches the matrices independently and shares the eye only when its three components match. A 60 Hz replay with two hammer strikes had no clip translation disagreements above 0.00002 across 149 paired samples, including 50 moving samples.

The pipe rotation atlas stores `(q.xyz / q.w, q.w)`. Across 400 sampled texels near frame 30, the squared lengths after decoding were within 0.0011 of one. The shader unpacks the two rotations, blends along the short arc and packs the result for the original vertex calculation. Exact frames keep their original texels.

Battle commands and Bingo use an orthographic canvas. A movement of 53.125 canvas units can be one normal reel step. The pose jump check now uses the orthographic scale for planar motion. Two alternating tiles in the 400-unit clip window recycle over a period of 800. Wrapping the sampled position at the hidden edge kept the centers 400 units apart throughout 1,792 samples of backgrounds and icons at 60, 120 and 240 Hz in an isolated replay. In a headless battle, all 18 sampled intermediate menu steps with moves over eight units advanced their moving parts together.

The audience disappearance also occurs without frame interpolation. In a 30 Hz replay of the encounter in `win_00`, the game submitted 29 audience draws before the zoom, one at present 4224 and none from 4225 through 4277. Fifteen returned at present 4278. In a 60 Hz battle close-up the same vertex program (`06afe152`) went from 29 draws to zero and returned to 29. The missing draws are upstream of Vulkan pose sampling. This comparison does not establish whether the Switch omits the same draws.

### Landing dust and pipe animation timing (2026-12-21)

The landing clouds in the Rogueport sewers use vertex program `fda945d844`. Compute program `30a79099f2` updates their positions and velocities in place on the game update. The CPU saw the old positions while recording the draw and the new ones on the next presentation of the same step. The emitter clock already advanced smoothly. The renderer now keeps the completed positions and velocities in the GPU history used for particle directions. The vertex shader checks the birth tick before blending the two samples.

At 120 Hz, I measured the change in brightness between consecutive frames in a 220 × 68 area around Mario's feet. For each of ten complete updates during the landing, I calculated how much of the change occurred in the single frame with the most movement. The median fell from 51.4% to 26.2%. Evenly distributed changes would give 25%.

The 40-pose pipe animation selected 1, 4, 4, 5 at startup and skipped another pose during the fold. The renderer previously snapped across the gaps and held the repeated pose. It now advances the animation by one pose per update and spreads any extra distance over the remaining updates. Each presentation samples the two whole poses on either side of that time. The material's original selector still determines the end of the animation.

On round trips to Rogueport East at 60 Hz in 16:9 and 120 Hz in 21:9, the two draws agreed on animation time for all 330 and 535 presentations respectively. Each of the eight wipes advanced on every presentation until reaching pose 39.

### Flurrie's wall flap (2026-12-21)

Draw 304 at present 9317 uses a 56-joint palette. The skin matrices include a rotating joint's distance from its pivot. In the perspective canvas, a change of 303.7 canvas units was being treated as a teleport by the eight-unit world-space check. The camera at c5 places the canvas one focal length away. Dividing the view depth by the vertical lens scale recovers the canvas half-height of 540. Use that distance on all three axes for these palettes, including the shadow pass. Checks for a collapsed axis, a reflection, an invalid matrix or a reused slot still apply.

In the 21:9 replay, only 27 of 192 intermediate samples originally moved every changing joint. After the change, all 223 did. The passes for the shadow, depth and colour agreed. At the start of the interaction, part zero of `Capt_CLDA` displayed the full 2134×900 room capture in the centre 1600×900 for two updates. It now uses the full capture area. The flap itself keeps the projected outline of the wall.

### The game's own counts (2026-12-22)

Three things ran at the wrong pace between two updates.

**The frame counter.** The main loop adds 1 to a counter at main `0x2520810` before each pass (`0x329854`). With render-only passes in between it counted 144 a second instead of 30. Update code uses it as a count of frames. `nannpc_main_func`, the crowd on the two ships, waits for 72 of them. The rainbow line of the scissors move takes its colour from it, and scripts read it as `get_tick_count()`. The hook now takes 1 off before each render-only pass, so the counter follows the steps. `nvn.frame_rate.game_frame_counter` in the run report should stay a few frames from `steps`.

**The time step.** At 70 Hz a step lasts two or three display slots, 28.6 or 42.9 ms. The game's time task rounds those to 2 and 3 60ths, which made it run 17% fast. In the scheduler's model the game gained 4 to 28% from 31 to 47 Hz, 2 to 18% from 61 to 71 Hz and 2 to 8% from 91 to 95 Hz, and a few percent at other rates when passes were very uneven. A step that keeps the step clock's rhythm now adds exactly its period to the time the task reads. Steps at 30 Hz, steps after a restart and the first step after a live change add the measured time. The self-test runs the game's arithmetic from 40 to 360 Hz. The time a PC spends asleep is left out of it, as on the console, so it no longer enters the save's play time.

**The camera beside the models.** A model's pose moves from the end of the last step. Every other uniform, the camera's among them, used to start from the value last shown. When the last pass of a step comes before its end, as with 4 passes in 4.8 slots, that value is short of the end and the camera stayed behind the models. They were apart in 37.5% of passes at 144 Hz and 45.5% at 165 Hz, by up to 0.08 of a step's motion, and by up to 0.16 at 75 Hz. After a stall longer than a step the camera also jumped to its new place while the models still moved there. Both now start from the same point. The self-test compares the two paths from 50 to 240 Hz, with and without stalls.

### Measuring complete updates (2026-12-21)

`ttyd --benchmark-updates 240 4000 1200 --inputs <route>` selects the 240 FPS preset through the settings UI for this run, applies the rest of the user's settings and loads a scratch copy of the save. Each ordinary pass advances the game and submits a full render. The benchmark removes display pacing and the extra renders between updates. Normal play keeps the game's own timing. The input script addresses game steps, so the movie before file select can shift the first gameplay step relative to the present number.

The measurement covers 1,200 intervals beginning at present 4,000. It rejects any skipped, repeated or render-only step, including at the start of the window. Check the update count and GPU times in `summary.txt` and the individual steps in `perf.json` in the performance bundle. The GPU timestamps surround command buffers. Adding `--profile` records the more expensive F10 traces and is for locating bottlenecks.

On the Ryzen 5 5600X and RTX 5060 Ti, these were the results for Rogueport Sublevel One at 21:9, docked 1×, game FXAA. The route pressed A for eight steps every 20 steps starting at step 300. The stationary route ended those presses at 3640. The movement route ended them at 3540, then alternated full right and left on the stick every 50 steps starting at 3800. The first stationary measurement before optimization took 7.59 ms per frame at the median and 9.43 ms at p99 over 420 full updates (131.1/s).

| Release with local profile | Complete updates/s in three runs | Frame median / p99 | Busiest CPU thread / GPU median |
| --- | --- | --- | --- |
| Standing still | 247.47, 249.95, 247.50 | 3.96 / 5.42 ms | 2.72 / 3.63 ms |
| Running back and forth | 227.52, 221.74, 226.50 | 4.18 / 6.82 ms | 2.75 / 3.68 ms |

Each timing column shows the median of the three measurements. All 7,200 steps passed the consecutive-update check. Field entry took about 1.05 s and peak working set was about 2.9 GiB. The moving route still exceeds the 4.167 ms budget. These are uncapped throughput measurements and exclude display presentation latency.

The game can start the next update while the previous submission is being recorded. The palette writer at `main+0x1fc27c` saves both endpoints before overwriting a slot that the previous pass may still read. A single-slot shape, the scratch arena rotation at `0x1e73c4` and the next render task wait for the preceding submission. The graphics workers also use exclusive load/add/store retry loops for shared counters. A straight-line loop with an immediate increment or decrement, no other entry and no intervening hooks can use the existing atomic fetch-add helper. The emitted code still calculates the arithmetic result and flags and clears the exclusive monitor.

For a Windows Release build, regenerate the translated code after changing `hints/hot_functions.txt`. The optional LLVM profile also trains the optimized guest functions and the busiest host sources. In a shell with the build toolchain loaded, use the following commands from the project root with a local input route. Keep the merged profile for as long as the build uses it. Reconfigure with `-DTTYD_PGO=` to switch back to a build without a profile.

```powershell
cmake --preset windows-release -DTTYD_PGO=generate
cmake --build --preset windows-release --target ttyd --parallel 3
$env:LLVM_PROFILE_FILE = "$PWD/data/local/ttyd.profraw"
& "$PWD/build/release/ttyd.exe" --benchmark-updates 240 5500 2600 --inputs "$PWD/data/local/route.md"
llvm-profdata merge -j 2 -o "$PWD/data/local/ttyd.profdata" $env:LLVM_PROFILE_FILE
Remove-Item Env:LLVM_PROFILE_FILE
cmake --preset windows-release "-DTTYD_PGO=$PWD/data/local/ttyd.profdata"
cmake --build --preset windows-release --parallel 3
```

### Petalburg bridge benchmark (2026-12-26)

Start with the save in the first part of Petalburg. Cross the small bridge by the save block and turn left. The camera settles within one world unit of the reference capture, facing the same way. The script uses game steps. The opening movie can shift the present number associated with a step. The measurement begins after the camera settles.

```powershell
$route = "$PWD/data/local/petal-bridge-measure.md"
@(
    for ($n = 300; $n -le 4380; $n += 20) { "present $n for 8: A" }
    "present 4550 for 6: stick_l=1,0"
    "present 4556 for 104: stick_l=0,-1"
    "present 4660 for 54: stick_l=-1,0"
) | Set-Content -Encoding ascii -LiteralPath $route
& "$PWD/build/release/ttyd.exe" --benchmark-updates 144 5200 1200 --inputs $route
```

The full-update benchmark checks every step and measures throughput without display pacing. The `frame_budget` object in `perf.json` counts individual intervals over 6.944 ms and reports the longest span among all 1,057 overlapping groups of 144 updates. A span under 1,000 ms means the engine sustained that rate over the group. Individual frames can still take longer than the budget.

Windows Release with the local profile on the Ryzen 5 5600X and RTX 5060 Ti, docked, 16:9, 1×, game FXAA and faster loading. Each row covers 1,200 complete updates starting at present 5,200. Command profiling was off.

| Run | Updates/s | Median / p99 interval (ms) | Main / recorder / GPU median (ms) | Over 6.944 ms | Slowest 144 updates (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before | 92.57 | 10.760 / 13.983 | 4.74 / 5.65 / 10.70 | 1,200 | 1,575.04 |
| After 1 | 156.51 | 6.317 / 8.113 | 4.40 / 4.24 / 5.91 | 90 | 932.52 |
| After 2 | 157.00 | 6.286 / 8.137 | 4.38 / 4.20 / 5.92 | 88 | 935.56 |
| After 3 | 157.64 | 6.259 / 8.201 | 4.30 / 4.29 / 5.89 | 83 | 931.90 |

All 3,600 updates were consecutive within their runs. All 3,171 spans met the one-second target. The slowest individual interval was 10.89 ms. No measured GPU work exceeded 6.944 ms. Field entry took 1.04–1.10 s. Peak working set ranged from 2,447 to 2,494 MiB and peak video memory from 3,016 to 3,404 MiB.

A final continuous run of 3,600 full updates averaged 157.80/s. The median interval was 6.261 ms and p99 was 8.009 ms. Of those intervals, 216 exceeded 6.944 ms. The slowest group of 144 took 933.74 ms. Every rolling second contained at least 154 updates.

With normal game timing and the headless display, the last 30 complete seconds each contained 144 presentations and 30 game updates. GPU busy time over presents 5,701–10,020 was 5.44 ms at the median, 6.15 ms at p99 and 6.80 ms at most. This measures the game's presentation queue and excludes the desktop compositor and physical display.

```powershell
& "$PWD/build/release/ttyd-tool.exe" run --headless --capture off --faster-loading --frame-rate 31 --frame-rate-at 5400:144 --save "$PWD/data/user/save" --inputs $route --frames 10100 --fake-display 1 --breadcrumbs --gpu-frame-timing --seconds 300
```

To check each deadline in town separately from loading, repeat the command with `--frames 7400` and add `--perf-capture 5700:1440`. In this second run all 1,440 frames were ready by their display slots. The smallest margin was 4.34 ms and the median was 10.40 ms. This margin includes the normal queued frames. The game advanced 300 times in the ten-second window.

The original bottleneck was GPU work. The profiler showed 42 draws sampling the depth attachment and seven instanced draws that repeatedly read mesh data from host memory. The renderer now keeps read-only feedback draws together and reuses attachment copies until the image changes. Devices with separate depth and stencil access can sample read-only depth directly while writing stencil. Other devices keep the isolated attachment. See the Vulkan rules for [attachment access](https://docs.vulkan.org/spec/latest/chapters/renderpass.html) and [separate depth and stencil access](https://docs.vulkan.org/spec/latest/chapters/limits.html).

On discrete GPUs the recorder copies reusable vertex streams into command-buffer storage on the GPU before instanced draws. Screen filters whose alpha comparison always passes can use a precompiled shader without the discard branch. Existing installations can generate the 302 additional variants with `ttyd-tool shader --translate` and `ttyd-tool shader --prepare`. Older indexes still use the original shaders.

Registering three textures or releasing them periodically caused the recorder to revisit roughly 4,700 textures. Registrations now travel in order with the draw commands. The recorder reuses unchanged views, checks the live texture registry after finalization and checks for writes only on the relevant memory pages for direct texture reads. A one-pass unpaced clock needs no interpolation history outside movies.

The self-tests, graphics and Vulkan checks passed. A 5,300-frame run with `--vk-validation core --check-recording --resolution-scale-at 5080:1440p,5150:1` exercised replacement of the cached attachments and the return to 1×. The recorder checked 19,361,212 cached texture pointers. Vulkan reported no errors or warnings. There were no shader compiles at startup or in play with the prepared packs.

## Bottom of the room by the save block (2026-12-26)

The reference is the 20:51:32 capture at present 42952. From the save, walk down, left around the obstruction, then down again. The camera reached (−0.568, 13.306, 43.366), within 0.083 of the reference with the same heading. The local route and benchmark can be reproduced from the project root with that save.

```powershell
$route = "$PWD/data/local/room-bottom-measure.md"
@(
    for ($n = 300; $n -le 4180; $n += 20) { "present $n for 8: A" }
    "present 4550 for 90: stick_l=0,-1"
    "present 4640 for 43: stick_l=-1,0"
    "present 4683 for 26: stick_l=0,-1"
) | Set-Content -Encoding ascii -LiteralPath $route
& "$PWD/build/release/ttyd.exe" --benchmark-updates 144 5200 840 --inputs $route
```

At 1× docked resolution the original 1,200 updates averaged 121.13 FPS. Comparing the first 840 complete updates of each recording gives the following results. This benchmark advances the game on every frame. The optimized build still exceeded the 6.94 ms target on 626 of 840 frames.

| Measurement | Original | Optimized |
| --- | ---: | ---: |
| Updates per second | 119.76 | 134.77 |
| Median frame time | 8.21 ms | 7.33 ms |
| 99th percentile frame time | 11.52 ms | 9.66 ms |
| Median GPU time | 7.50 ms | 6.31 ms |

The most expensive draw group sampled textures by ID. The renderer had to assume that it might read both of its own color targets, so it copied them repeatedly. Shader translation now records which uniform buffers can supply those IDs. When the recorder can read all possible IDs safely, it checks only the textures they identify. Unknown sources and older shader indexes keep the full check. Regenerate the index with `ttyd-tool shader --translate` and `ttyd-tool shader --prepare`.

The build also resolves NVN command argument layouts at compile time. The CPU measurements include the updated hot function list (`ttyd-tool recompile --stage all`) and a local release profile combining this route with the earlier training run at a 3 to 1 weight.

## Merlon's house in Rogueport East (2026-12-26)

At the door with the Shine Sprite, the live 144 Hz run measured 143.86 FPS outside and 68.35 inside. The indoor frame at present 19302 had 132 consecutive draws (349–480) using vertex stage `9635d67d632a` and pixel stage `4012aee29b8d`. Each shaded about 255 fragments on average, yet the renderer isolated two 1600×900 color targets and the depth target on every draw. It had to allow for sampling any of them through a texture ID fetched from GPU memory.

In all 132 draws the word at byte 28 of pixel uniform bank 6 was zero. This takes a branch around the GPU memory load. The remaining possible texture IDs come from fixed slots or zero. The translator now follows direct uniform zero tests through the shader's control flow and records a conditional set of texture sources when it can prove one. The recorder checks the condition in the same unmodified CPU-visible buffer as the draw. A nonzero, unavailable, potentially modified or interpolated input retains the full pool check.

Two live F10 captures in the room at 144 Hz each contained 150 frames and 19,800 executions of that draw group.

| Measurement | Before | After |
| --- | ---: | ---: |
| Frames per second | 68.35 | 143.74 |
| Median GPU time | 13.97 ms | 3.26 ms |
| GPU time per frame for the group | 10.33 ms | 0.13 ms |
| 99th percentile frame interval | 21.43 ms | 8.54 ms |
| Frames ready after their display slot | 150 | 0 |

The last 20 complete seconds of the second session contained 2,880 presentations and 600 game updates. The indoor capture covers just over a second of that session. Rebuild both executables and regenerate the index with `ttyd-tool shader --translate` and `ttyd-tool shader --prepare`. All 10,675 shader stages validated with unchanged SPIR-V hashes. The new conditional check applies to 401 stages.

## Aspect ratio (2026-12-05)

- **Title scenery (2026-12-21).** In the 21:9 capture at present 2372, draws 429–435 placed the sky, ground and five hills of `Mobj_TitleBG` in the middle of a 2134×900 target. The sky reached columns 265–1868. The cast, logo, curtains and text use separate models. The vertex c10 bind now marks the backdrop for a uniform zoom at 21:9. The viewport grows equally in both directions around the crest of the hill, one third up from the bottom. The scissor crops sky and grass while keeping the stage beneath the cast. The viewport choice is part of the cached render state so the next model returns to its own framing.

- **Splash screens and movies (2026-12-17).** At the vertex c10 bind from `0x26672c`, x23 is the model and w19 selects its part. The FMDL pointer is at model + 0x600. The table at model + 0x640 has a 0x70-byte entry for each part, starting with its FSHP pointer. Both resources point to a length-prefixed name at +8. The `Nin_Logo` and `IS_Logo` layouts draw a solid `BG__Mt_BG` plate and then the artwork. Movies draw the converted video on the `Movie` layout. The bind records which shapes need side fill along with their pose, so the renderer follows the actual draw even on a held movie frame.
  After the plate or movie is drawn, `extend_sides.comp` reads the centre of the output and writes only the outer eighth on each side. It reflects the adjacent edge with a blur that increases towards the outside. This preserves solid colours, leaves the original picture intact and runs before later artwork and fades. In a docked replay the centre 1920×1080 matched the 16:9 output byte for byte for both logos and eleven matching video frames. In handheld mode both margins were 213 pixels wide and followed live aspect changes during the first logo and the opening movie.

- **Pause background (2026-12-17).** In a docked 21:9 replay, the pause effect drew with a 2560×1080 viewport into a 1920×1080 capture and two 1920×1080 blur targets. This clipped the rightmost 640 columns. Draw 38 at present 1280 then stretched the remaining image across the output. The capture and blur passes call the output viewport builder at `0x3866d4` and `0x386844`. Their texture sizes are chosen separately. The patch at `0x364a60` widens the capture width in w8 and the one at `0x386f74` widens w21 for both blur targets using the height in w22. Both paths run on creation and resize. The paused image now covers the full 2560×1080 docked or 1706×720 handheld output. Comparing twelve vertical strips of the docked blur texture to the field frame just before pausing gave horizontal offsets within one pixel.

- **What the enhancement is** (`src/system/aspect_ratio.{h,cpp}`, setting `enhancements.aspect_ratio`: 16:9 the default, 21:9; 16:9 while Original is on; `run --aspect-ratio`, `--aspect-ratio-at <present>:<ratio>`;
  a row on the Enhancements page; applies at once). 21:9 is exactly 64:27 at the output: docked 2560x1080, handheld 1706x720, a 2134x900 (handheld 1536x648) G-buffer; a width is
  `2 * round(height * 32 / 27)` (576 gives 1366, 648 1536, 720 1706, 864 2048, 900 2134, 1080 2560, 2160 5120). The vertical field of view is the game's (Hor+). Seventeen patch points at first, thirty-one after M3, thirty-seven now (M4, below)
  (`src/cpu/patch_points.h`); at 16:9 every handler returns before touching anything: the no-input boot at presents 60, 100 and 243 is byte for byte the build before.
- **Facts the patches rest on (all main module offsets; M1's findings plus these).** The graphics manager's wanted render size (+12432 width, +12436 height) is stored by **three**
  functions, not two: the docked setter 0x30ee08 (store at 0x30eed4), the handheld setter 0x30ed1c (0x30ede8) and the chooser 0x30eef8 (0x30f088), which picks by the docked flag +0x7458 and
  runs again a few presents after the start; the manager's constructors (0x309990, 0x30a0bc) set current and wanted to 1600x900 with one 64-bit store. Patching the first two only
  left the G-buffer at 1600x900 under a widened lens: the chooser put 1600 back at present 4 and the apply task re-created every set at it. The apply task 0x30e3a0 runs every frame (also
  once at the end of start-up): it resizes the output set with `bl 0x916510` at 0x30e4c0 (w1 width, w2 height) when the wanted size differs from the current one, and calls
  nvnWindowSetCrop(window, 0, 0, w, h) through `blr x8` at 0x30e78c on **every** frame (w3, w4; the crop is the picture inside the window's 1920x1080 textures).
- **The viewports are separate constants.** 0x30fb68 fills a viewport and scissor record at manager + 22896 + 0x50 * pass (float width +22920, float height +22924, int width +22952, int
  height +22956) for the filter pass, the AA pass and the copy into the window: 3840x2160, 1920x1080 docked or 1280x720 handheld. The UI pass is not one of them: the scene render loop
  (0x24109c, called from 0x331138) makes each scene's viewport from the scene's width and height getters (vtable slots, 0x331554 and 0x3315a4: 3840, 1920 or 1280 wide by the docked flag,
  or a size the scene was given). With only the render sizes, the output set and the crop patched, the UI and the copy still drew into 1920x1080 of a 2560x1080 image: the picture came out
  squeezed to 0.5625 of its width, the left 1080 columns of 2560.
- **What each patch does** (handler in `aspect_ratio.cpp`; `values_changed` in the report counts it):
  `aspect_ratio_docked_size` 0x30eed4, `_handheld_size` 0x30ede8, `_mode_size` 0x30f088: before `str w8, [x19, #12432]` w8 is the width, w9 the height; a 16:9 pair gets the wide width.
  `_output_size` 0x30e4c0 (w1, w2) and `_window_crop` 0x30e78c (w3, w4) do the same for the output set and the crop. `_output_viewport` 0x30fc48 (before `fmov s0, w11`): w9 and w10 are the
  scissor's int width and height, the viewport's float width was stored by the game just before; the handler writes the wide width to w9 and to that float. `_scene_width` 0x33159c
  (before `scvtf s0, w8` in the width getter): the width of 3840, 1920 or 1280 becomes the wide one of its 16:9 height. `_lens` 0x23c488 (the instruction after `ldr s2, [x19, #32]` in the
  perspective lens builder 0x23c304) widens s2 to 64/27 when it is within one float step of 16/9 (0x3fe38e39). The lens object keeps its original aspect for offscreen cameras
  (0x335ea4 copies fov and aspect from it) and a later switch back to 16:9. The initial culling frustum (tail call 0x1f2d9c) uses that same register.
  **Camera movement.** Four view updates (0x23d100, 0x23da6c, 0x23e80c and 0x23f490) rebuild the perspective frustum from the original aspect at lens + 32.
  `_view_frustum` at their common destination 0x1f2d0c applies the lens rule to s1. The battle camera calls 0x23da6c at 0x453ee0 after setting its projection at 0x452dcc.
  In a 21:9 headless battle with the camera zoomed to z = 51.2, switching this correction on restored ten distinct indexed meshes with vertices inside the picture,
  including four entirely within the left extension (x between -0.944 and -0.767 in normalized device coordinates). The game's audience visibility rules are unchanged.
  **Camera blends (2026-12-17).** The blend at 0x240e84 through 0x240ed0 computes `a*t + b*(1-t)` in single precision. Even when both lenses are 16:9, rounding can produce either adjacent float.
  Outside Flurrie's house (`win_03`), the aspect reached 0x3fe38e3a on both pipe trips. The old exact comparison let the horizontal projection scale jump from 1.90296 to 2.53727
  while the vertical scale stayed at 4.51071. In a 360-frame round trip, the world projection fell back to 16:9 on 12 frames before the change and zero afterward.
  `_ortho_first` 0x23bfcc, `_ortho_second` 0x23c064, `_ortho_frustum` 0x23c15c: the
  orthographic builder 0x23bf84 reads left, right, bottom and top **three** times (projection, matrix products, culling extents handed to 0x1f33f4); when they are exactly -960, 960, -540,
  540 the two UI cameras' left and right become -1280 and 1280 in each read (registers; bottom and top from memory in the first two), so the 1920x1080 canvas keeps its scale and sits
  centred. The lens objects' memory is never written.
- **The live switch.** `aspect_ratio_set` (the play host, `--aspect-ratio-at`) stores an atomic; every handler follows `applied`, which only the apply task changes. `_apply` 0x30e3a0 (entry,
  x0 the manager): when the requested ratio differs it puts the new wanted width in +12432 (a 16:9 width becomes the wide one of its height; the wide one becomes height * 16 / 9 again) and
  builds every known camera lens again, in the same call; the task goes on, sees wanted != current and re-creates the render sets, the output set and the post-effect chain by the path
  M1 found for message 30, and sets the crop. Message 30 is not used (it would run the setters again, which are patched the same way). The lenses are rebuilt from native code: `guest_call`
  (`system/native.h`) on main + 0x23c304 (lens+40 byte 1, perspective) or + 0x23bf84 (0, orthographic) with the lens in x0, the whole `Context` saved first and put back after (the builders
  change the caller-saved registers and a patch point is between two instructions of the apply task), under the registry's lock. First frame after a request already has the new size
  and the new lenses: with a request after present 905, 906 is 2560x1080 and complete, no frame with a stretched picture.
- **The registry of lenses is needed, and was measured.** Hits of the builders per present (counts of 40 or 25 presents, 16:9): the perspective builder 3 a present in the title, the field
  and the pause menu; the orthographic one 6, 1.9 and 1.8, but only 18 of the 2,406 orthographic builds of a 1,010-present run had the canvas extents (the UI cameras, built when a scene
  makes them): the game does not rebuild its UI lenses every frame. So the lenses are recorded when the camera constructor 0x23fef8 stores its lens (`str x20, [x19, #512]` at 0x240018) and
  forgotten when a destructor frees it. **Which destructors matters:** `gfx::cam::Viewproj`'s own (0x240110, 0x2401b4) are never run (0 hits in 1,010 presents); its three users
  (`gfx::Camera` 0x24832c and the deleting 0x248488, `wld::cam::MainCamera` 0x3cadac, `wld::cam::Manager` 0x3ccf70; their deleting destructors call these, except Camera's) have the
  base destructor inlined. Registering only the first two left dangling lenses: the first live switch rebuilt one, wrote through a null matrix pointer in 0x23c17c's caller (memory fault at
  0x20). With the four entry points: 106 lenses made and 59 freed in 1,010 presents, 47 known at the end, 5 switches rebuilt 235 lenses (5 switches in 1,015 presents, none stopped);
  `run --lifetime-check count` over the same run: 0 stale slots, 0 uses of dead objects.
- **Back end.** The game's window textures (NVN DISPLAY, 1920x1080 in both modes) are made once; their VkImages are as wide as the widest picture (`max(NVN width, wide width of the NVN
  height)` times the resolution scale: 2560x1080, 5120x2160 at 2x), and that width is the image's `nvn_width`, so default viewports, scissors, clears and render areas are not clamped to
  1920. Only the crop is shown, screenshot, copied into the flip ring (the copy is now the crop's region, not the image) and captured. The rule that scales the screen-sized targets at
  resolution scale 2 to 4 (`vk_scaled_texture_scale`) also takes 64:27 within a texel of height, |64 h - 27 w| <= 64, from the sizes the game makes at 21:9 (survey, docked and handheld, GPU-written
  targets: 2134x900 -18, 2560x1080 0, 1066x450 +18, 532x224 -28, 266x112 -14, 132x56 +20; 1536x648 0, 1706x720 +18, 768x324 0, 384x162 0, 192x80 -64, 96x40 -32; the nearest target that is not
  the screen's is 8x8 at 296, the 32x32 probes at 1184, the 256x256 at 9472). F9 captures take images up to 10240 wide (the 21:9 output at 4x).
- **Measured (RTX 5060 Ti, `s2.txt` with the pinned save, `--gpu-frame-timing`, 1x):** GPU busy median in the field (presents 905 to 955) 3.28 ms at 16:9 and 3.68 at 21:9 (+12 %, p99 3.59 and
  3.86), title 5.42 and 6.05, pause menu 0.72 and 0.80; peak VRAM 3,273 and 3,324 MiB (+51 MiB: the wider targets; the window images are wide in both). Five switches in a run do not grow VRAM
  (peak 3,273 MiB). 21:9 at resolution scale 2: pictures of 5120x2160 (docked) and 3412x1440 (handheld), no mixed pass or dispatch, 1,006 MiB of scaled images at the peak.
  Validation core over a run with five live changes: 0 errors, 0 warnings. 16:9 `s2.txt` frames compare with the earlier ones at 40.8 to 49.5 dB (animation phase; the scenes also shift by
  tens of presents from run to run, M1's note).
- **M3: what the UI does at 21:9 now (2026-12-05).** Fourteen more patch points (31 in the enhancement), a native signal and one back-end draw; at 16:9 every handler returns before touching anything (the boot frames 60,
  100 and 243 are still byte for byte the build before). What was found, and what each point does:
  - **The projection family.** `gfx::cam::Viewproj` has three functions that turn a world position into NDC at x1: main `0x2403bc` (57 callers), its copy `0x2404ec` (only wrappers `0x2ca7c0` and `0x2ca8d0`, the
    `0x2cab00` test and the camera follow `0x56bbb8` call it) and `0x24061c`, which clips to the near plane first (msg::Message `0x29bbd4` slot 2 and `0x29d484`, `0x29ec98`, `0x2a1d10`, `0x2a3ce4`). The callers
    that place something turn the NDC into canvas units inline, `x = 1920 * 0.5 * ndc.x` or `960 * ndc.x + 960`, `y = 540 - 540 * ndc.y` (or the same with 1080); at 21:9 that is 0.75 of the true position.
    `aspect_ratio_ndc_view` (0x2404dc, before `str q2, [x1]`), `_ndc_clip_a` (0x24085c, `str q2, [x1]`) and `_ndc_clip_b` (0x2408e4, `str q3, [x1]`) multiply the stored x by 4/3 when `x30` (the caller's return
    address, which the function does not change: no frame) is in a sorted table of 40 return addresses, and `x * 960` then is the 21:9 canvas position. A table of call sites (not of functions) because a function
    can both convert and test. The table was made by reading every call site's use of the result (classification below); the clip paths are the ones the message windows take (904 hits in the prologue, none
    through `_clip_a`).
  - **Classification of the 57 + 6 + 5 callers** (call site, what the result is used for): *converts and places (scaled, in the table)*: `ui::hud::Balloon` 0x6a1d00 (balloon tail target, then clamped), `msg::Message`
    windows (0x29bbd4 two sites, 0x29d484, 0x29ec98, 0x2a3ce4), `ui::hud::PartySelect` 0x9b0e94, `wld::btl::ui::` `UIStatusIcon` 0x78bbe0, `UIRingCommand` 0x7ccd54 (4), `UIEnemyName` 0x7d899c (2), `UIEnemyHP` 0x7dbce0,
    `UITimingA` 0x7e57a0, `UIMonosiriTarget` 0x7e8ad8 (2), `UIElementAP` 0x7f1364, `UIShotTarget` 0x80da2c (2), `UITimingWide` 0x81fe4c, `UIZubastar` 0x832914, `UIAcrobat` 0x833eb0, `UIDamage` 0x83da9c (3),
    `UIAudienceAttack` 0x86c57c, `UIUpDown` 0x86d298, `UIGuard` 0xabe0f8, and the helpers 0x7d06e0 (2), 0x7ffe44 (5), 0x833138, 0x86d618, 0x762d00; *on-screen tests, left alone* (the wide lens makes |ndc| <= 1 the
    wide picture): 0x413008, `0x42e4b8` (4, +-1.2), 0x5d8a10 (2), 0x2ca9d0, 0x2cab00, 0x403bbc (4: the result is compared with the input to see that it was written), 0x454c1c and 0x6d7220 (tests and counts in canvas
    units against +-980, +-1010, +-960: the unscaled value is the right one); *y only*: 0x28b014, 0x61aa00, 0x68e5e0, 0x4cbc20, 0x834c1c, 0x2a1d10; *result unused*: the five field managers' slot 5
    (0x522004, 0x54950c, 0x557cf8, 0x55baac, 0x569070; the out buffer is a std::string slot later), 0x4201b0, 0x420b78, 0x439088, 0x96e820; *screen-relative, left alone*: the 3D sound pan 0x3bfacc (canvas
    back to +-1), 0x365444 and `gfx::EventDistortionFilter` 0x967358 (UV), the effect emitters 0x92fb80 and 0x930d7c (pixels of the render size, which is the wide one), 0x979610 (a 608x480 monitor); *pair
    compares*: 0x6a1740 and 0x6a2274 (which side the balloon tail is on: relative); *wrappers without callers*: 0x2ca5b0, 0x2ca6c0; *left, with evidence*: `fade::FadeSubModel` 0x231164 and 0x231e7c (the
    iris's centre: converts, then clamps x to 100..1820 and y to 100..980 in the 0..1920 canvas, 0x2313c0 and 0x2320f4), 0x98e550 (stores a canvas position and a UV, no caller found), 0x9e01c0 (clamps to
    bounds a script gives).
  - **Clamps that keep a placed element on the screen** (the canvas edges less a margin; the margin is the game's): `aspect_ratio_balloon_limit` 0x6a1f3c (`fmax s0, s1, s0`: s0 -850 and, in w8 for the `fmov s1, w8`
    that follows, 850, become +-1170), `_damage_limit` 0x83dc10 and `_judgement_limit` 0x7ff910 (before `fadd s10, s0, s1` / `fadd s8, s0, s1`: s1 -960 and s2 960 become +-1280; the margins are the
    `DAMAGE_UI_LIMIT_SCREEN_LEFT_RIGHT` and `NICE_LIMIT_SCREEN_LEFT_RIGHT` parameters), `_message_visible_left`/`_right` 0x29c130/0x29c140 (w9, the on-screen test of a message window's anchor),
    `_message_limit` 0x29d7a8 (`fadd s2, s8, s2`: s2 -960, s3 960) and `_message_limit_left`/`_right` 0x2a3ec0/0x2a3ecc (`fmaxnm`/`fminnm s0, s0, s2`). HUD-like: they follow the wide screen. Not clamps of
    the canvas but of something else: `PartySelect`'s +-1420 and 240..-440 stay.
  - **UI parked off the 16:9 canvas.** The two mirrored label strips (the part of them the wider canvas showed read "UPad (mad jump)" and "UPad (mad Ring)"; shown, they are the hints "Partner Hint" and "Partner Ring") are `Unit_Status_Key` models bound to the locators `Lct_KeyAssign_1` (0, -260) and `Lct_KeyAssign_2` (0,
    -192) of `Info_Status` (the status bar's layout; module 0x969820, created at 0x968eb0): the layout `ui/cmn/Unit_Status_Key.bfres` has its bone `Base` at x = -1235 in `Unit_Status_Key_Hide` (the sprite is
    550 wide, so -1510..-960: parked just outside the canvas) and `_L_In` slides it to -700, `_M_In` to -880. They are anchored to the left edge, so `aspect_ratio_ui_locator` (0x2eba54, the locator-bound
    models' node matrix store in `ui::UI::Update` 0x2eafe8: x22 the map node whose key has the locator's name at +160, x19 the ui::UI whose registry name is the char* at +48) adds -320 to the x of their
    translation: parked flush with the wide picture's edge (still hidden), and when the hints show they slide in to that edge (checked: the hints "Partner Hint" and "Partner Ring" after the status bar
    appears at about present 1360 of the pinned save's route). Other parked elements the layouts have between 960 and 1280 (the new-mail popup at +500, the key sheet's text sliding in from 1650, the
    battle menu's -1370, the sort window's -1500): not seen in any frame yet, listed in the F survey below.
  - **Full-canvas fills.** The menu dim is the model `Fade` (registry name; layout `ui/cmn/Fade.bfres`, a plate of +-970 x +-550 half-float vertices and an 8x8 BC4 texture, z -200; the same plate is in
    `IS_Logo`, `Nin_Logo`, `Screen_Flash` and `StaffCredit_BG`): `aspect_ratio_ui_node` (0x2eb770, the root model's node matrix store: v6, v17, v4 the axes' images, v0 the translation) multiplies the x of
    all four by 4/3 for `Fade` and `Screen_Flash`, so the plate covers +-1293 (the models contain nothing else). `ui_node` is idempotent (the node matrix is rebuilt from scratch each time it runs). The
    opening book (and every movie: `opening.webm`, `ending.webm`, `evt_*.webm`) is a 16:9 video drawn on the `Movie` model (z -100) over a 3D scene the game keeps rendering behind it: at 21:9 the
    scene showed at the sides. M3 cleared the margins of the display texture to black for 250 ms after each decoded picture. The splash and movie fill above supersedes that timer.
    The file select's stage and a scene change in flight showed the output set's own clear colour at the
    sides, gray (0.5, 0.5, 0.5, 1): `aspect_ratio_output_clear` (0x30e1c0, the `bl 0x1ff320` of the render task 0x30dcac that clears the set at manager + 12384; the colour is in s0 to s3) makes it black.
    Not covered at 21:9 in M3 (the curtain and the cutscene bars are since M4, below): the red curtain of the file select and of the scene-change wipe (`OFF_d_maku_center`, 154 bones, built from pieces at +-864 and further, spans only the
    16:9 canvas; the field shows beside it during a wipe), the iris/circle fade (centred on a world point by `fade::FadeSubModel`: see the converters left above) and the pipe/door transitions that
    use it, and the 1600x900 transition capture targets (`capture_r10g10b10a2` at 0x35981c: not seen to be used in the routes taken).
- **HUD edge anchoring: the survey (M3; static, from the layouts and the code; M4 implemented A and the D-pad hint's locator, below).** Every UI position is data in canvas units in the game's own layout files
  (`ui/**/*.bfres.zst`, Switch BFRES v9: a skeleton of bones and `FSKA` animations); the code holds 960 only in clamps and conversions. A `ui::UI` (embedded at owner + 112 in every `ui::hud::*` class,
  constructor 0x2e96e8) has its registry name at +48 (a row of `wld::fld::data::s_uiModelData`: 329 rows of name, directory, layout file, text-pane property table); the c10 of a pane is its bone chain
  times the node matrix that `ui::UI::Update` 0x2eafe8 writes every frame (0x2eb770 for the root model, 0x2eba54 for models bound to a locator: both used above); battle layers (`wld::btl::ui::UILayer`,
  vtable 0xedc870 slot 7 = 0x6ae69c) have their own copy of the loop (the locator children's translation is `fadd v3.4s, v3.4s, v4.4s` at 0x6ae8f4 and 0x6ae96c). Elements, their edge and where the number is:
  the map-name banner is `ui::hud::Caption` (ctor 0x991fe0, tick 0x992ae8; **not** `Telop`, which is the script's `OpenTelop` banner, ctor 0x992f64, tick 0x993548, layout `Info_Place`, side chosen by
  posIndex at [obj+508] at 0x9936fc and 0x9938e8): layout `Info_Place_Sub`, bone `Base` (960, -460), text `Txt_Place` (-20, 0) sliding in from +150 (bottom-right); `Info_Status` (module 0x969820): `Lct_Hp_MAR` -787,
  `Lct_Hp_Party` -456, `Lct_Fp` -125, `SpSkill` 278, `Sp` 604, `Coin` 823 and `Icon_Coin` 735 under `Pos` (0, 484) (top, full width: both edges in one model); `KpaUI`'s `Info_Status_Key` IO (-732, -410)
  (bottom left D-pad hint, ctor 0x9a3c08) and `Info_kpa` texts at -920 and +920 (both edges, root panes); `Skip`/`Status` `Info_System_Key` (960, -505) (bottom-right key sheet, ctor 0x9b6a94); `Incoming`
  `Info_NewMail` (710, 330), `PuniCounter` `Info_Puni` (-730, 370), `Timer` `Info_Timer` (756, -320); the pause menu's `MainMenu_Common` arrows `Pos_Key_L/R` (-885, 454) and (885, 454), the hints `Txt_Key_Select`
  (-791, -374) and `Txt_Key_Close` (786, -374) in the `MainMenu_*` models; the battle `Command_Layout` (`KeyAssign` 1154, `Starpoint` 867, `Minislot` 779, `TargetName` 670 and 1175 on the right,
  `Num_Audience` -760 and `SelectSkill_IO` -410 on the left; used by `UIMessage` 0x789e78, `UIBreakSlot` 0x796130, `UIRingCommand` 0x7cbed0, `UICommandList` 0x7d0f74, `UIAudience` 0x7dc82c, `UIStarPoint`
  0x7dd144, `UIHelpAC` 0x7eded8, `UIKeyAssign` 0x826c8c). Proposed ways, in order of cost: **(A)** a table name -> dx at 0x2eb770 (add dx to the x of v0, the translation: idempotent, the matrix is rebuilt
  each frame) moves a whole single-sided model: `Info_Place_Sub` +320, `Info_Place` +-320 (by posIndex), `Info_System_Key` +320, `Info_Status_Key` -320, `Info_NewMail` +320, `Info_Puni` -320, `Info_Timer` +320,
  `Wdw_Sort` -320; **(B)** the same keyed by (ui, locator name) at 0x2eba54 for the locator children (the status bar's HP and key units; a parent's shift moves its locator children, so B uses net
  values); **(C)** 0x6ae8f4 and 0x6ae96c for battle locator children; **(D)** for models with both sides in one skeleton (the status bar's coins, `KpaUI`, the pause arrows, the battle `Command_Layout`):
  patch the layout after the game decompresses it (`fs::DecompedCacheFile` slot 2, 0x93dfbc; the file layout is in the survey: bone translation x at +0x54 of the 0x60-byte bone, `FSKA` curve offsets) or
  find a per-bone hook (none found). Scroll-list scissors (`ui::UI::Update` tail 0x2ebd70..0x2ebe30) add 960 and 540 and clamp to 1920 and 1080 of a reference space that the target scales (M4 below: the corners' x times 0.75 at 21:9); the script globals
  `M_UI_RENDER_WIDTH` and `M_FULL_RENDER_WIDTH` are rodata ints at 0xd19430..0xd1943c (1920, 1080, 1920, 1080) read by an unknown set of scripts. Method A is already proven by `Fade` (scaling) and
  `Unit_Status_Key` (B, a shift).
- **The registry of lenses is validated before each rebuild (M3).** `lens_valid` (aspect_ratio.cpp) checks that the lens is readable memory, that its back-pointers are a camera's (the constructor 0x23fef8 stores
  camera + 16 and + 80 at lens + 48 and + 56 and camera + 144 and + 208 at + 64 and + 72, and the camera stores the lens at +512: `[[lens+48] - 16 + 512] == lens` and `[lens+64] == camera + 144`) and that the camera's
  vtable is one of the four the constructor's callers give (the base 0xebb1f0, `gfx::Camera` 0xebb220, `wld::cam::MainCamera` 0xecb240, `wld::cam::Manager` 0xecb390: the only callers of 0x23fef8 are
  the three constructors 0x247c4c, 0x3ca8fc and 0x3cce30). A lens that fails is dropped and counted (`aspect_ratio.lenses_dropped` in the run report): a camera freed through a path the destructors'
  points do not see has its first bytes overwritten by the allocator. Live switches: 0 dropped in the runs made then (5 switches, 47 lenses, 235 rebuilds); M4 found that in about one run in seven it was not 0, and why (below). The window textures (NVN DISPLAY, ids 1 and 2) are
  only drawn into (the last draw of a frame) and presented: `run --texture-survey` over 1,110 presents (342,158 commands) of the pinned save's route at 21:9 has, for each, 555 `color_target` and 555
  `present_source` uses and nothing else (no sample, copy, readback or upload), so their images being wider than their NVN size matters to nothing but the flip and the screenshots.
- **Measured (M3).** The prologue of a new game at 21:9 (5,000 presents, `--time-scale 3`): `_ndc_view` 7,885 hits (4,763 scaled: all the balloon's), `_ndc_clip_b` 904 of 904 scaled (the message windows,
  `_clip_a` none), `_balloon_limit` 4,763, `_message_limit_left` and `_right` 7, `_ui_node` 30,303 hits and 3 changes (`Fade`), `_ui_locator` 33,604 and 9,530 changes (the strips); the speech balloons' tails
  and the windows sit on the speakers as at 16:9 (side by side at presents 3,700, 3,900, 4,500 and 4,700: the tail tip is the same distance from Peach's and the rat's heads). A live switch run
  (the pinned save's route with the pause menu opened at present 1040: five switches through the field and the pause menu): Vulkan validation core 0 errors and 0 warnings, `--lifetime-check count` 0 stale slots and 0 uses of dead objects; a run with three switches
  during the opening movie: validation 0 and 0 (the bars follow each switch). Self-tests: `ttyd-tool selftest` 246 of 246, `run --selftest platform` exit 0, `ttyd.exe --selftest-ui` 12 of 12. 16:9: the boot
  frames 60, 100 and 243 are byte for byte the same as before M2.
- **A battle at 21:9: not reached (M3).** From the pinned save the room is closed: the gate on the right (the iron fence) and the pipe on the left block Mario (he walked 300 and 600 presents to either side
  and stopped at both), and a new game (File 2 selected with `Right` once the file select is ready, then A every 48 presents) reaches the harbor of gor_00 at about present 6,300 with control, where the dock's
  right end is the water (game over); walking left and up from there for 450 and 250 presents brought Mario to the dock's far end without an encounter. The first battle (the Crump battle) is 18,500
  presents into that route in an earlier run (above), with a script that was not kept. So the battle display's behaviour at 21:9 rests on the code: the 40 call sites above (damage numbers, enemy HP and name,
  command ring, timing, target, icons, guard, acrobat), their two clamps (`_damage_limit`, `_judgement_limit`) and the balloons' and message windows' behaviour in the prologue (checked), not on a captured
  battle frame; the stage's sides (does the wider view show past the set) are also unseen.
- **What 21:9 looks like now (M3; presents 20 and 140 the logos, 300 and 400 the opening movie, 940 the field, 1080 the pause menu of the pinned save's route, and the prologue):** the world is Hor+
  with no stretching; the pause menu, the file select cards, the dialogue box and text are the canvas, unstretched, centred in 2560x1080 (the file select and the title as before: the title's curtains
  fill the width, the file select's stage is black beside the 1920 canvas); the menu dim covers the whole picture; the movie is the 16:9 picture between black bars; the logos have black sides; the
  strips are gone from the field, pause and dialogue frames and slide in to the left edge; balloons, message windows and the tails follow their speakers; the map-name banner is still right-anchored to the
  16:9 canvas edge (x 2240), and the status bar, the D-pad hint and the key strips' text sit in the middle 1920 columns (M4 anchors them to the edges, below). **Left in M3:** HUD edge anchoring (survey above); the cinema bars of the cutscenes
  (the `Trans_Cinema` layout: bars at (0, +-540) with +-960 plates, driven by `CinemaIn`/`CinemaOut` through flags the natives 0x8715c0 and 0x871690 set at +512 and +513 of a global manager, not a root
  `ui::UI` of the registry) stop at the 16:9 canvas edges, so the world shows beside them in a cutscene (seen in the first scenes of a new game); the red curtain of the file select and the scene change
  wipe (`OFF_d_maku_center`); the iris/circle fade centred on a world point (converters left above, with the clamp 100..1820 and 100..980 of 0x2313c0 and 0x2320f4 to widen to -220..2140 with the
  converter); the 1600x900 transition captures; the battle stage's sides; whether anything else is parked between 960 and 1280. The 3840x2160 branches (5120 wide) are patched by the same rule and
  were never run.
- **M4: the dropped lens, scroll lists, fades, HUD edges (2026-12-05).** Six more patch points (37 in the enhancement); at 16:9 every handler returns before touching anything (the boot frames 60, 100
  and 243 are byte for byte the build before). What was found and done:
  - **The registry dropped a live camera's lens in about one run in seven (and why).** The live-switch command (`run --headless --frames 1015 --save <pinned> --inputs s2.txt --vk-validation core
    --aspect-ratio-at 905:21:9,925:16:9,940:21:9,990:16:9,1002:21:9`) reported `lenses_dropped 1` (46 lenses, 230 rebuilds, not 47 and 235) in 3 of 22 runs, at the first switch (present 905, inside the
    scene change), the other runs 0: a timing difference between runs, not a different scene. The run report now has `aspect_ratio.dropped_lenses_detail` (the first eight: lens, camera, the check that
    failed, [camera + 512], [lens + 64], the vtable, the host region of the camera's first byte, the present it was recorded and dropped at). The two runs that carried it: camera `0x206096fe00` and
    `0x2061e5fe00`, lens + 64 = camera + 144 (the constructor's pointer), check `camera_unreadable`, made at presents 441 and 501. In the second the camera's first byte was in a host region of one page
    (`0x2061e5f000` + 0x1000, read-write, MEM_MAPPED) and its last byte (+ 519) in the next, `0x2061e60000` + 0x10000, also readable, and the camera's own fields read with a check of their own
    were a live one: vtable main + 0xebb220 (`gfx::Camera`) and [camera + 512] equal to the lens. So it was **not** a stale lens (a camera freed by a path no destructor hook sees: that one has no
    vtable of a camera) but **a live camera the check wrongly rejected**: `readable()` (M3) wanted the 520 bytes inside **one** `VirtualQuery` region, and the guest's heap is mapped in pieces, a
    camera that crosses the 64 KiB boundary of two views is in two regions. `readable_regions()` now walks the regions the range touches (all must be readable); the camera was no fifth class and
    no lens caught between the base constructor and the derived one (the cameras of both records were complete: vtable, back-pointers and lens all as a finished camera's). The report counts `lens_checks_spanning_regions` (cameras accepted that lie in two regions) beside `lenses_dropped`. After the fix, 20 runs of the same command: every one 47 lenses, 235 rebuilds, 0 dropped,
    validation core 0 errors and 0 warnings, and 3 of the 20 (4, 10, 18) accepted a camera that lay in two regions (5 checks, one a switch): the ones that dropped a lens before.
  - **Scroll lists.** The two corner nodes of a list's rectangle (the locators `Lct_ScissorTop` and `Lct_ScissorBottom`) become a rectangle of a **1920 by 1080 reference space** in
    `ui::UI::Update`'s tail (0x2ebd70..0x2ebe30: x + 960, y + 540, clamped to 0..1920 and 0..1080), which the `gfx::models::ScissorObj` (vtable 0xef1fb0; update 0x9618a0, ints at +1576..+1588) maps
    onto its scene's target by width / 1920 and height / 1080 into pixels (+1552..+1564). At 21:9 the target is 2560 wide for a canvas of 2560 units: the scale is 4/3 across it but the canvas is not
    stretched, so a canvas x is at 0.75 * x + 960 in the reference space, not at x + 960: the survey's "960 -> 1280 and 1920 -> 2560" would be 4/3 off again. `aspect_ratio_scissor_nodes` (0x2ebd70,
    before the corners' x are first used; v0 and v2 lane 0) scales both by 0.75. Measured (probe, since removed): the Gear list's corners are x -534.5 and 803.8, which are the pixels 745 and 2084 at
    2560 wide (x + 1280; the panel is 780..2050, the margin the game's own, 425..1764 against 460..1730 at 16:9); before, they mapped to 567 and 2351 (178 pixels past the panel on the left, 267 on the
    right, wider about the centre). Handheld (1706 by 720) maps by the same ratio. The other ScissorObj users (message windows and the like) keep adding 960 to a canvas x and are 4/3 as wide as their
    window about its centre: harmless, left alone. The Gear, Badges and Journal pages of the pinned save at 21:9, docked and handheld, scroll and clip as at 16:9.
  - **The pause menu's neighbouring pages (found while checking the lists).** The pages are root models (`MainMenu_Mario`, `_Party`, `_Item`, `_Badge`, `_Log`, `_Setting`, and units such as
    `MainMenu_Item_Unit`): the game slides the page being shown in from +-1920 to 0 and the one it replaces to -+1920, where it stays, 1780 wide. At 16:9 a parked page is outside the canvas (from
    1030 on); at 21:9 250 units of it showed at the left edge on every page but the first (the Party page beside Gear, and so on). `aspect_ratio_ui_node` pushes the x of the six page roots and the `_Unit` models
    (not the Journal's sub-pages: their x is a map's or a list's scroll) outward beyond 900, by up to 320 at 1920 (a parked page is 2240 away, 1350 from its near edge), and leaves the page at rest and the units at their offsets from it where they are; the sheets
    no longer show at either edge (docked and handheld, every page of the pinned save). Not looked at: the Journal's sub-pages sliding in.
  - **The fades.** Every fade made from a model of its own is a `fade::FadeSubModel` (vtable main 0xeb9f88), which `data/param/data_param_fade.elf` lists (88-byte rows: name, FADE_OUT / FADE_IN,
    Color or Model, scene, model file, animations): the cutscene bars (`cinema_out`, `cinema_in`, and the `_2d` pair, `ui/cmn/Trans_Cinema`), the iris (`mario_*`: `Trans_MAR`; `spot_*` and
    `world_link_*`: `Trans_Circle`), `OFF_d_maku_*` (`OFF_d_maku_down` and `_up`: `OFF_d_maku_up_down`; `OFF_d_maku_center_*`: the red curtain), `btl_start_*` (`Trans_Battle`), `OFF_f_*`
    (`Trans_Part`), `OFF_map_*`, `OFF_dokan_*` (the pipe, `Capt_DokanMove`), `local_link_*` and the wipes (`Trans_Vertical`), `gameover_*`, `telescope_*` and `flash_*`. They are not in the UI
    registry: the cinema manager (0x3e35c0, which `CinemaIn` and `CinemaOut` flag) starts them by name through the fade manager's start (0x22e814, type 2), the model is the 2368-byte object at
    fade + 168 (the same class as a UI's root model) and its placement is 0x231e7c (when the fade starts, and each tick of slot 2, 0x230ed4), which sets the model's "SetTranslateVec3" property
    (+1720) and leaves the node matrix ("SetMtx43", +1704, which a `ui::UI` rewrites each frame) as the model was made. `aspect_ratio_fade_model` (0x2321d0, the function's end; x19 the fade,
    name char* at +88) makes the node matrix's x axis 4/3 as long for the names `cinema_*` and `OFF_d_maku*`, and the dirty flag is set as every property write does: the bars (flat black,
    +-960 plates) cover the wide canvas as they were, the curtain's pieces and folds are 4/3 as wide (its 17 strips a side reach -968, the valance's 9 pieces +-864: nothing outside the 16:9
    canvas to place beyond, so a stretch is the only way; folds and tassels look right side by side with 16:9). A switch back to 16:9 puts the ones still alive back to 1.
    The iris (the `[fade + 132]` path of 0x231164 and 0x231e7c: Mario's position through the projection at 0x2312dc and 0x231f5c, which are in the converter table now, then clamped to 100..1820 at
    0x2313c0, 0x2313c8, 0x2320f4 and 0x2320fc, which become -220 and 2140; the clamp of y to 100..980 that follows uses the same register for its 100, so the right limit's point puts that back): **not reached** (the new points hit 0 times in the runs made; the fades the prologue of a new game and the pinned save's scene change meet at 21:9 are `OFF_d_maku_center_*` and `cinema_out_2d`); the plate and a circle's shape were not touched (a circle
    must stay one), so whether the iris plate covers the wide picture is unknown. Not touched either, unseen: `btl_start_*`, `OFF_f_*`, `Trans_Vertical`, `gameover_*`, `telescope_*`, `flash_*`,
    `OFF_map_*`. The report's `fade_names_seen` lists the fades a run met at 21:9.
    **Pipe transitions (2026-12-21).** All four directions in and out use `Capt_DokanMove`. In capture 18834, draw 253 laid down the black backing and draw 254 folded a 2134×900 room capture.
    Widening the model moved the base vertices while the animation still supplied the original displacements. The first draw also preceded the node update, exposing the room at both sides.
    At 120 Hz the scale in the exit wipe went from 1 through 1.25 to 4/3. The renderer now fits the backing and the deformed sheet to the wide viewport from their first draw, leaving the
    model, UVs and square shadow pass alone. In the 120 Hz round trip through Rogueport East the model kept unit scale for all 501 transition frames at 21:9.
    At pose 24 of the first fold, the visible shape measured 169×74 before and 88×74 after in a 640×270 preview. The corresponding 16:9 shape measured 67×74 at 480×270.
    The first frame of the arrival wipe went from 41,564 lit pixels in the outer eighths to zero.
  - **HUD edges.** `aspect_ratio_ui_node` (0x2eb770) adds +-320 to the x of the translation row of the single-sided models, by registry name: `Info_Place_Sub` (the map-name banner) +320,
    `Info_System_Key` +320, `Info_NewMail` +320, `Info_Timer` +320, `Info_Status_Key` -320, `Info_Puni` -320, and `Info_Place` (the Telop) by its posIndex (at +508 of the owner, which is the UI's address less 112 and has the vtable 0xef3480): 1 is -320, any other +320; the status bar (`Info_Status`), the menus and windows and the battle HUD stay centred. A root shift moves the locator children of
    the model with it (their matrices come from the model's). **The D-pad hint in the field is not `Info_Status_Key` as a root:** it is the model bound to the status bar's locator `Lct_Key`
    (found by logging the (name, locator) pairs that 0x2eba54 sees), so `aspect_ratio_ui_locator` shifts it -320 with the two key strips (`Lct_KeyAssign_1` and `_2`). Seen at 21:9 (docked
    2560 and handheld 1706 wide): the map-name banner flush with the right edge (it slides in from there), the D-pad hint and the two strips flush with the left edge at the same distance from it as
    at 16:9, the status bar centred; and a live switch both ways (16:9, 21:9, 16:9, 21:9 at presents 1330, 1385, 1440: the elements are where the ratio puts them each
    time, validation core 0 and 0). Not seen in any frame (so unverified): `Info_Place` (Telop, either side), `Info_System_Key`, `Info_NewMail`, `Info_Timer`, `Info_Puni`, `Info_Status_Key` as a root.
  - **A battle: still not reached (M4, three runs).** From the pinned save: Left for 600 presents (Mario stops at the pipe's base, as in M3), a Down press (the D-pad shortcuts of the field: Down opens the
    Journal, so it is not an "enter the pipe" press here) and Right for 300 (Mario stops at the iron gate). The battle display, the 40 converters' placement and the stage's sides stay unseen.
  - **Verified (M4).** The no-input boot at presents 60, 100 and 243 at 16:9 is byte for byte the baseline (every `values_changed` 0), `ttyd-tool selftest` 246 of 246, `run --headless --selftest platform`
    exit 0, the live-switch command above 5 changes, 47 lenses, 235 rebuilds, 0 dropped, validation 0 and 0, peak private 5.06 GB.
- **Unsure.** (M4: the iris plate and the battle transitions at 21:9, the Journal's sub-pages' slide, the Telop and the other one-sided HUD that no frame showed, and whether the 4/3 curtain is the way you would want it.) The full set of culling consumers was not enumerated.
  Shadow maps have their own lenses. Whether anything reads the 16:9 wanted width of +12432 between a switch and the next apply was not checked beyond the 30 readers M1
  listed (the pictures after a switch are complete). The classification of the call sites is by reading each one's use of the result (a table of 40 sites out of 68): a converter missed would sit at
  0.75 of its place, one wrongly scaled at 1.33 (only the balloons and the message windows were seen). Models that are written once (a node matrix is rebuilt only when `ui::UI::Update` runs for
  a visible model) keep the ratio they were made at until their next update: `Fade` was seen being updated each time it is shown.

## Opening skip (2026-12-05)

- **What plays, and when (found by probing the script natives, not by reading scripts).** `opening.webm` (108.5 s, 3,256 pictures: the storybook with its narration) is played by one script, the
  title script `evt_title` (`script/wld/fld/evt/evt_title`, run from the demo map `dmo_00`), through the native `mov::Playback(const string& webm, bool disable_audio)` (main 0x869ec0; the movie's name
  is "opening"), polled every frame with `mov::IsPlaying()` (0x86a140) and ended with `mov::Stop()` (0x86a240). No other script calls `Playback` for it; `Playback` is also the ending's
  (`aaa_00_Epilogue`), and the Tec monitors use the `Prepare`/`Start` family. Two entries, told apart by the title sequence (an int at +18856 of the game global, `GetTitleSeq`/`SetTitleSeq`,
  natives 0x656650 and 0x656710): (1) **after a new file on a console with no save yet** (title sequence 0): logos, title, file select, File 1, then the movie from about present 985, an in-engine scene
  of Peach in Rogueport, then the prologue's house, letter, map and boat. Nothing reads the controller during the movie (A pressed every 48 presents for 3,000 presents did nothing; `IsTrigA` is polled only
  from 704 to 748, the file select), so it cannot be skipped. (2) **At boot when a save exists** (title sequence 1): the same movie as the short opening, before the title; the game's own loop
  ends it on A (at any time; a white fade follows within about 30 presents, then the title), by some other read of the pad than `IsTrigA` (0 hits). A press of Plus or B does nothing there. With a save, a new file
  (File 2 of the pinned save) shows no movie at all: the new-game routes of the earlier milestones (File 2 chosen with Right, A every 48 presents) never reach it: they run the boot opening, skipped by their first A at present 400, then the house.
  An empty save directory reaches it (`run --save <empty folder>`, A every 48 presents from present 700). Idling at the title (3,400 presents, no input) plays no movie.
- **The game's own skip prompt, `ui::hud::Skip`** (vtable 0xef5c30, size 464; slots: 0 destructor 0x9b6ca0, 1 deleting 0x9b6e10, 2 update 0x9b71cc, 3 0x9b6f94, 6 a `ret`). The HUD manager (global at
  main + 0xf0c3d8 -> pointer; the Skip object is at +176) makes it once, in its create-everything function 0x6a35e8 (called from 0x3e3f4c), so it exists from boot (its update runs every frame from
  present 228); the script native `CreateSkip` (0x9846f0) makes it again if it is missing and `DestroySkip` (0x984890) marks it dead (+32) and clears the pointer. Its constructor 0x9b6a94 finds the
  layout row for `Info_System_Key` in the HUD's model table (the layout's name is the string at 0xcd7d2d). **It reads no button.** Slot 2 calls slot 3, which, once the layout has loaded (+64 is set),
  hides the models (bit 2 of the flags at +104 of each model in the vector at +216, bit 1 of those at +400 and +408), then `ui::UI::Update` (0x2eafe8). `SkipOn` (script native 0x984510) calls 0x9b704c:
  it clears those hide bits, plays the layout's animations `Info_System_Key_On` and `Info_System_Key_TypeS`, and sets the pane `Txt_Key` to the message `Info_Skip` (in `ui.msbt`: the Plus
  button's glyph and "Skip"); `SkipOff` (0x9845e0) sets the bits again. The sheet is at (960, -505) of the canvas, bottom right (the aspect-ratio code moves it to the wide edge at 21:9).
- **Who uses it: the game's event-skip framework, in script** (`script/wld/fld/helper/helper_evt_skip`, about 300 scripts carry its names: field events of most maps, the battle systems and the player's attacks,
  `evt_gameover` (which also calls `CreateSkip`/`DestroySkip`), the ship events, the tou_* arena maps...). A skippable event calls `helper::evt_skip::StartSkipCtrl(...)` with callbacks and a `<event>_SkipFadeout`, `_SkipMain` and `_SkipAbort`
  of its own; the framework (`run_ctrl`) shows the prompt with `ui::hud::SkipOn()`, polls **`hid::IsTrigPlus()` (main 0x8789d0): Plus, pressed, not held** (the top bit of the byte at +1016 of the controller
  state, global at main + 0xf0c3e0; +1008 is the held byte read by `IsButtonPlus`, +1012 the repeat, +1020 the release), and on a press fades out, aborts the event's threads except the exempted ones,
  stops the sound (`DoneSkip`, `StartSkipPoint`, `StopAfterSkip`), closes messages and runs the event's own `_SkipMain`, which puts the world where the event would have left it; then `SkipOff()`. I
  did not run such an event (no route of mine passes one): this is from the natives' code and the scripts' strings. The prologue has none (the new-game route through 9,000 presents, with Plus pulsed
  every 317 presents, called none of `IsTrigPlus`, `SkipOn`, `SkipOff`, `CreateSkip`, `DestroySkip`).
- **What the opening got** (`src/system/opening_skip.{h,cpp}`; six patch points appended in cpu/patch_points.h; `run --skippable-opening on|off`, on by default in a run, always on in ttyd, no setting). With
  the title sequence at 0 when `Playback("opening")` is entered (0x869ec0: x0 the std::string): `skip_update` (0x9b71cc, the Skip object's update, entry: x0 the object) runs every frame; once the object's
  layout is loaded (+64) it shows the prompt with the method SkipOn calls (0x9b704c, through `guest_call`, the Context saved and put back), and reads Plus from the controller state as `IsTrigPlus` does (an
  edge of the held byte counts too: the script's poll skips a frame in a dozen, and `IsTrigPlus` is true for one frame). The request is carried out at the script's next poll, `is_playing` (0x86a140, entry): the
  prompt is hidden by the stores of `SkipOff`, and the game's own native `mov::Stop()` is called (nested in the poll: the same call the script makes about 150 frames after leaving the movie): its manager
  unbinds every movie from its textures (0x953bc8) and destroys it (0x953910), which ends the decoders, the extractor, the event threads and the AudioOut. The poll then finds no movie, and the script's
  wait loop ends and goes on: a white fade (the game's own, as after A at boot), the Rogueport scene, the script's `Stop()` 77 to 150 frames later (a no-op: the vector is empty). `is_playing_result`
  (0x86a1a0, w19 the result), `stop` (0x86a240) and `movie_destroy` (0x953910) only keep the prompt and the report in step. **The script's loop never sees `IsPlaying` false at the natural end**: its
  own timeline ends the movie (last poll at present 3,970 to 4,081 in four runs; the movie would end at about 4,240; the script's `Stop` destroys it at 4,116 to 4,228, 136 to 148 frames after the last poll) and crossfades to the Rogueport scene while the
  decoders still run. So the prompt follows the polling (the longest gap between two polls in a movie is 22 frames; hidden after 36 unpolled frames, shown again if polling resumes). The boot's short
  opening (title sequence 1) is not touched: it has its own skip, which destroys the movie at the scene change (`mov::Stop()` is not called there), and Plus would land in the Peach scene rather than at the title.
  The 21:9 HUD shift of `Info_System_Key` (+320, M4) is skipped while the opening's prompt is up so it stays inside the movie picture.
- **Measured (an empty save folder, `--time-scale 3`; every number from the run reports).** Prompt up from present 985 (the layout is loaded at boot; the first update after Playback), through the
  whole movie, 1 show, hidden 36 frames after the script's last poll; Plus at present 1003, 1503 (also held for 60), 3903: skips at 1004, 1504, 3904; each left 1 extractor made and destroyed and 2 decoders made
  and destroyed (the movie report's new `extractors_destroyed` and `decoders_destroyed`; the natural run: the same), threads unchanged against a no-movie run (36, the same three `undefined` ones); the AudioOut's frames played at the skip and at the script's `Stop` differ by 0 to
  819 frames over eight runs (48,000 a second: at most 17 ms): the sound ends with the skip; the scene after is the Rogueport square of the natural run (Peach enters, the same balloons), its
  camera about a second apart. `--vk-validation core`: 0 errors, 0 warnings (39 info messages, loader and cache); `--lifetime-check count`: 0 stale slots, 0 uses of dead objects; 16:9 and 21:9 shown.
  `--skippable-opening off` (nothing installed) or on without a Plus: the no-input boot at presents 60, 100 and 243 is byte for byte the baseline either way; the pinned-save new-game route reaches the same
  scenes on and off; the option off ignores Plus and plays the movie out.
- **Unsure / not done.** The game's own skippable events were not run, so what the prompt does around a press there (shown from the start of the event, as here, or after a first press; one press or two) is read from the
  script's names and natives. Whether music or ambience that the script's timeline would have changed at the movie's end is the same after a skip was not compared (only the movie's own sound and the picture
  were). The skip lands after the narration with the white fade rather than the natural crossfade. The poll-gap rule (36 frames) rests on a longest gap of 22 in every natural run (four). Plus is Enter, M or the
  controller's Start by default (a rebound Plus follows); A is not accepted. The title-sequence test (0) is what tells a new file's opening from the boot's: a path that plays it with another value is left as shipped.


### Frame capture memory and recording time

The interrupted capture at present 11021 reached 4,305,395,712 host bytes against the 4 GiB limit. Previously, capture transfers kept their buffers until PNG compression finished.
The capture now recycles four transfer pages after their bytes reach a temporary file. The worker reads the file to encode each PNG a row at a time. GPU change counters stay in device memory until the end of the frame.

A synthetic 3200×1800 workload on Windows issued 532 commands against 19 color targets, compared 12.26 GB on the GPU and downloaded 1.34 GB. Recording took 17.10 s before and 0.53 s after.
The bundle finished in 9.85 s from the start. All 96 decoded PNGs and all 532 command records matched the earlier implementation. These measurements cover the capture backend in isolation.

### Faster loading

The 1.0.1 RomFS contains 8,726 Zstandard-compressed files. The streaming loader in `main` creates and initializes its decoder at call sites `0x302630` and `0x302638`. Its worker decodes input at `0x305fc4`, and the loader frees the stream at `0x3029c4` after the worker signals completion. The cached-file path calls the whole-frame decoder at `0x93e518`. The enhancement runs these decoder operations through the bundled native zstd library. The game still owns the output buffer, supplies the streaming allocator and decides when each asset is ready.

In five isolated Windows release runs of the platform self-test, streaming the icon atlas into 14,508,168 bytes took a median of 31.74 ms with the original decoder and 10.65 ms with the native decoder. Both native paths reproduced all the original output bytes in every run. The timings cover decompression from memory. Full scene transitions also include disk reads, asset setup and fades.

The optimized decoder writes directly to the game's final allocation. For assets of at least 1 MiB, one shared helper can calculate the frame checksum while the next blocks decompress. zstd checks the result against the file before completing the frame. Small assets and other simultaneous loads use the synchronous checksum.

On the Ryzen 5 5600X, 31 paired Windows release runs alternated the previous and optimized native decoders. Each fresh process streamed the same atlas in 64 KiB input chunks and compared all 14,508,168 output bytes with the original game's decoder. Median streaming time fell from 8.29 ms to 4.94 ms. The optimized path finished under 6.00 ms in 29 of 31 runs, with a 6.33 ms p95 and a 6.38 ms maximum. The whole-frame path took a median of 4.84 ms. Separate checks covered split and damaged checksums, concatenated frames, early stream release and concurrent loads.

Field entry calls `main+0x47cee0` once per update from `0x54e4e0`. It polls 249 UI objects and returns at the first unfinished one. The UI load poll at `0x2e9c14` waits for the primary file before it requests the linked models, then yields once whenever it adds a file, even on a cache hit. All the names come from the resident `s_uiModelData` table already used by the primary request at `0x2e96e8`. Faster loading runs the dependency lookup when that request finishes queuing the primary file. The regular poll checks the completion flag of every resulting handle before reporting the model ready.

An isolated release check used dependency counts from 33 layouts referenced by field setup at `0x4780d0`. Of those, 22 refer to other models, with 133 linked requests in total. With a file service returning immediately ready handles, the original request and poll code deferred the batch 22 times. The enhanced path finished on the first poll with the same handle counts for each layout. Holding either the primary file or its child pending for 50 polls kept the group pending until both completed. These are loader checks. Individual rooms can perform other work during those updates.

The December 6 manual run ending at 21:37 created 2,024 device-local graphics pools and copied 2,558,353,408 bytes of initial contents. Each populated pool previously waited for a GPU clear and then for one or more copies. Windows also hashed the initial contents of shared pages for the shutdown report. The renderer now uses XXH64 for that diagnostic, clears only gaps and snapshots the data into reusable staging buffers. Faster loading queues the transfers ahead of draws on the same Vulkan queue. Reusing staging memory and releasing the destination both respect the upload timeline.

On the RTX 5060 Ti, a release check repeatedly created 48 one-MiB pools with zero gaps and independent snapshots of reused guest memory. Median enqueue time over three batches fell from 66.73 ms to 10.28 ms. Including readback and finalization, the medians were 66.87 and 10.53 ms. A separate synchronization-validation check covered a multi-chunk pool, overwriting its source immediately, and finalizing pools before their first draw.

Field entry also has two waits after its resource checks. Phase 14 can wait for eight updates while an outgoing fade remains registered, including after its animation has finished. Fade direction is assigned at `main+0x22f508`. The enhancement asks each outgoing fade the same completion question used in field exit at `0x54f600` and retains the original timeout for unfinished and looping effects. Phase 15 follows actor setup with two additional countdown updates. In an isolated execution of these field-entry phases with a finished outgoing fade, the enhanced path took one update to reach the handoff versus ten originally. The `field_loading.recent` entries in the play report measure actual field entry from phase 0 to handoff and record when the UI-model wait began and ended.
