// ttyd-tool: install, recompilation and diagnostics (DESIGN.txt section 8).
//
// Every command is non-interactive, prints progress to stderr, prints a JSON
// result to stdout (also saved in data/local/reports/<command>.json) and exits with:
//   0 success, 1 a check failed or the input is unsupported, 2 usage error, 3 internal error.

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <print>
#include <stdexcept>
#include <type_traits>

#include "audio/audio_ring.h"
#include "common/aes.h"
#include "guest_config.h"
#include "common/cpu.h"
#include "common/file.h"
#include "common/json.h"
#include "common/sha256.h"
#include "install/assets.h"
#include "diagnostics/compare.h"
#include "diagnostics/capture_tool.h"
#include "diagnostics/crash_ring.h"
#include "diagnostics/perf.h"
#include "graphics/astc.h"
#include "graphics/frame_rate.h"
#include "graphics/maxwell_decode.h"
#include "graphics/shader_census.h"
#include "graphics/vk_diag.h"
#include "graphics/vk_draw.h"
#include "graphics/vk_lifetime.h"
#include "graphics/vk_resources.h"
#include "install/install.h"
#include "recompiler/a64_selftest.h"
#include "recompiler/census.h"
#include "recompiler/decode_check.h"
#include "recompiler/exlaunch.h"
#include "recompiler/lz4.h"
#include "recompiler/nso.h"
#include "cpu/cpu_command.h"
#include "cpu/dispatch_selftest.h"
#include "cpu/report_watchdog.h"
#include "recompiler/recompile.h"
#include "system/boot.h"
#include "system/input.h"
#include "system/mods.h"
#include "system/movie.h"
#include "system/render_resolution.h"
#include "system/save_tree.h"
#include "system/settings.h"

using namespace ttyd;

namespace {

constexpr const char* kUsage = R"(usage: ttyd-tool <command> [options]

commands:
  selftest   check the crypto, hashing, decompression and A64 decoder code against known answers
  verify     check the NSPs and keys without writing anything
  extract    verify, then unpack the game into data/local and record findings in knowledge
  census     count instructions, assets and shaders in the extracted files
  decode-check  verify the A64 decoder against LLVM for every word of every module
  recompile  link main and sdk, then find and analyse every function
               --stage link | analysis | generate | tests | all   (default: analysis; all = link, analysis, generate;
                                tests = the CPU test sources in data/local/generated_tests; all refreshes them once
                                they exist, unless mods are given)
               --shard-kib <n>  generate: kibibytes of module text per generated shard (default: 256)
               --annotate 1     generate: comment every instruction with its address and disassembly
  cpu        checks of the translated CPU code (the options combine)
               --smoke          call translated sdk C-library exports and compare them with the host C library
               --unicorn        every instruction form of reachable code against Unicorn (third_party/unicorn/build.cmd
                                builds it; recompile --stage tests writes the test functions)
               --unicorn-functions  a sample of whole functions against Unicorn
               --only <text>    --unicorn: only the forms whose text contains it; --unicorn-functions: only such functions
               --cases <n>      inputs per encoding (or function) instead of the defaults (96 or 400; 12)
  run        start the game on the translated code and report where it stops
               --headless       no window, muted (required; windowed play is ttyd)
               --selftest <n>   run a check instead of the game: sync, platform, audio, hang, threads, memory, cpu, graphics or vulkan (exit 0 when it ends as named)
               --vk-validation [core|sync|gpu-av]  load the Khronos validation layer (needs it installed); its messages are counted by message id (VUID) in the run
                                report with the first occurrence's text, objects, present and command. core (the default): the standard checks; sync: synchronization
                                validation; gpu-av: GPU-assisted validation (descriptor indexing and buffer device address bounds). The mode is set through VK_EXT_layer_settings.
                                Slow: core about 2.6x, sync and gpu-av more (set --seconds accordingly)
               --gpu-sync submit|command|before-dispatch|after-dispatch  a diagnostic for a GPU that hangs: the run waits for the GPU after every submit (or every draw and dispatch) with a
                                short limit (--gpu-sync-timeout <ms>, default 500, below the 2 s after which the OS resets the GPU) and, when it is not done in time,
                                stops naming the command (its stages, bound buffers with pool and offset, textures) and the checkpoints the driver reached, before the
                                driver resets. --gpu-sync-from <present> starts the waiting at that present (the waiting is slow: about a millisecond per command)
               --lifetime-check [stop|count]  a diagnostic: every finalized memory pool, texture and descriptor entry is recorded dead (present, guest caller), the real
                                destruction of its GPU side is delayed, and a later use stops the run naming the object (stop, the default) or is counted in the report
                                (count): a GPU address that resolves into a finalized pool, a texture handle naming a dead texture, a descriptor slot that refers to another
                                image than the one its command binds (an object made again at a reused host address), an image destroyed while a descriptor slot used by an
                                unfinished command buffer still refers to it
               --time-scale <x>  a diagnostic for reaching a late present sooner with the timeline of a paced run: the guest's clock (the system counter, every sleep and wait
                                timeout, the 60 Hz vblank, the audio quanta, the movies' audio-against-video sync) runs x times as fast as the host's (0.1 to 32, default 1). Inputs
                                keyed by present land on the same scenes; the run takes about 1/x of the time when the machine keeps up (the report's nvn.late_flips counts the
                                presents that were already late for their vblank). Never in accuracy runs (a paced play session is x = 1)
               --trace-commands <from>[-<to>]  a diagnostic: every draw and dispatch of those presents (only the stages whose hash starts with --trace-stage <prefix>, when given)
                                is written to data/local/reports/command-trace.txt with its stages, group or vertex counts, the buffers it binds (pool, offset), the textures and images
                                of its stages and the first 128 bytes of each uniform buffer it reads (the guest memory behind the buffer: for a GPU-only pool that is its first contents)
               --texture-survey <from>[-<to>][,...]  a diagnostic: which textures the GPU writes and how each texture is used, over the whole run and, for each window of presents
                                (a present's work is what is recorded after the one before, as for --dump-targets), every distinct draw, dispatch, clear, copy and upload with the textures
                                its stages bind by slot; data/local/runs/latest/texture-survey.json (src/graphics/vk_survey.h; `shader --usage` joins it with the stages' code)
               --trace-steps <from>[-<to>]  --trace-commands for the presents of those game steps (with --frame-rate above 30 a step has several presents; at 30 Hz it is the present)
               --screenshot-steps <list>  --screenshots of every present of those game steps (100,1150-1166: a step's presents are what the pan of a script looks like at any rate)
               --nv-diagnostics  an evaluation: VK_NV_device_diagnostics_config with automatic checkpoints, resource tracking and shader debug info (no Aftermath library)
               --inputs <file>  a scripted controller timeline: lines of `present <n>[ for <k>]: A+B stick_l=0,1 ...` (src/system/input.h has the format). The numbers are
                                presents, except with --frame-rate above 30: then they count game steps (the game's own 30 per second), so one script plays at every rate
               --unpaced        benchmark: the window does not wait for the 60 Hz virtual vblank (the report's frame_timing then shows what the renderer can do)
               --robust-images on|off  robust image access when the device has it (default on; off to measure its cost)
               --gpu-split <first>[:<next>]|off  with --frame-rate above 30: the draws and dispatches the open command buffer of a submit holds before it is handed to the GPU at the end of a rendering scope (the first
                                one of a submit: <first>, then <next>; one number is both), so the GPU runs the first part of a pass while the rest is recorded. off: one command buffer a submit, as at 30 Hz. Default 24:128
                                (the report's vulkan_backend.counters: command_buffers_split_to_start_the_gpu, command_ring_waits_that_blocked)
               --recorder-priority above|normal  the recording thread's priority (Windows: THREAD_PRIORITY_ABOVE_NORMAL, the default, or normal)
               --recording-thread on|off  with --frame-rate above 30 (default on, as in play): the walk of the game's command streams and its translation to Vulkan run on a thread of their own
                                (src/graphics/vk_recorder.h), so the game's main thread keeps only the game's work; off records on the game's thread, as at 30 Hz. Runs that ask for a frame summary
                                (--capture summary|full) or for --trace-commands, --trace-steps, --dump-targets, --texture-survey, --gpu-sync, --probe, --guest-scan or --guest-peek record on the game's thread whatever this says
                                (the report's nvn.recording_thread says which)
               --breadcrumbs    the GPU breadcrumbs (VK_AMD_buffer_marker: two marker writes a draw, what a crash report names the unfinished command by) in a headless run, as in play, where
                                they are always on: to measure what play pays for them
               --flip-queue <n>  with --frame-rate above 30 (1 to 4, default 3): how many presents the game may have queued and not yet flipped when it starts a pass. The window copies each
                                finished frame into an image of a ring of its own (src/graphics/vk_queue.h) and flips that, so the game's two textures no longer set the pace; 1 is the
                                pacing the two textures gave (a pass waits for the flip of the pass before), 2 one frame of latency more, and so on
               --fake-display <ms>  headless: stands in for ttyd's display thread (which cannot run without a window): the display hook is set and a thread holds each flipped frame until the
                                next flip and <ms> more, and until its GPU work is done, then releases it, so the window's rules for the images the display holds run in a headless run; the last frame
                                is held for ever. The report's nvn.fake_display counts the frames (bad: a frame with no image, timeline or value)
               --gpu-frame-timing  the GPU's time per frame from two timestamps around each command buffer (no timestamps around every command, whose barriers the performance
                                capture's per-command timing adds): the report's vulkan_backend.gpu_frames
               --check-recording  a diagnostic: each shortcut of the recording (the driver banks' bytes kept by what they were made from, the dynamic state a draw skips because the command
                                buffer holds it, the kept texture and sampler resolutions, the bindless walk's kept pointers, the texture views decoded without the driver) is checked against the
                                work it replaces, at every draw, and a difference stops the run naming it; the report counts the agreements (vulkan_backend.draws.recording_check). Slow
               --shader-guard <n>  a diagnostic, never in accuracy runs: the stages are the ones translated with a hang guard
                                (shader --translate --hang-guard <n>, in data/local/shaders-guard): an invocation that has run n blocks ends and flags
                                its stage, and the run stops naming it, instead of the GPU hanging
               --screenshots <list>  present numbers (1,60,246) whose window texture is written as a PNG to data/local/runs/latest/frames
               --screenshot-every <k>  also every k-th present
               --probe <stage>:<address>:<reg>  a diagnostic: the pixel stage whose hash starts with <stage> is translated again so that its colour output 0 is
                                the four registers from <reg> after the instruction at <address> (hex, as `inspect --shader` prints it); read them with --dump-targets
                                and --debug-float-targets
               --dump-pixel <x>,<y>  with --dump-targets: every dump also lists the values of that texel (memory row 0 is the bottom of the picture)
               --dump-targets <n>  a diagnostic: every image a pass wrote in present n's work (render targets, clears, copies, the images a dispatch
                                writes, and the textures its draws sample) as a PNG preview plus per-channel min, max and mean, in
                                data/local/runs/latest/targets (src/graphics/vk_dump.h); --dump-draws adds a dump after every draw
               --frame-capture <n>  the frame capture ttyd takes with F9 (src/graphics/vk_framecap.h): present n's work taken apart command by command into
                                data/local/debug/frame-<time>-p<n> (the images each command wrote, which command wrote each texel, every command's state, statistics
                                and GPU time, the problems found); --frame-probe <u>,<v> the pixel followed through it (fractions of the picture, default the centre);
                                --frame-capture-deep also a preview of what each command changed; --frame-capture-vertices also the first 256 bytes of each draw's vertex
                                streams and index buffer (in the command's uniform_buffers, as "vertex stream N" and "index buffer")
               --operation-mode-at <present>:handheld|docked[,...]  a diagnostic: after that present the console's operation mode changes (nn::oe reports it from then on; the controller and the audio device stay as they were) and nn::oe
                                posts OperationModeChanged (message 30), as when the console is docked or undocked; read what the game does with the report's oe section, a texture survey or a frame capture
               --guest-scan <present>:<word>[,<word>...][:<context>]  a diagnostic: after that present every committed, readable page of the guest arena is scanned for the 32-bit words
                                (0x1234abcd exact; 2.5372 a float within 1e-4; 0 or any integer exact; * any); each hit is written with <context> words (default 24) on each side, floats
                                beside the hex and the pointers into main named by offset, to data/local/reports/guest-probe.txt
               --guest-peek <present>:<hex address>:<bytes>  the same file: that many bytes of guest memory after that present
               --perf-capture <n>[:<frames>]  the performance capture ttyd takes with F10 (src/diagnostics/perf.h): from present n, <frames> presents
                                (default 150) of frame times, per-thread CPU time, runtime zones, a 1 kHz stack sampler, GPU time per command, into
                                data/local/debug/perf-<time>-p<n> (summary.txt, perf.json, stacks.folded). Use 1:1 to profile guest startup through the first present.
               --trace-svc      log every supervisor call with its arguments and results to data/local/reports/guest-log.txt
               --language <c>   the system language code the console reports (default en-US; ja, en-GB, fr-CA, es-419, ...)
               --handheld       Joy-Cons attached instead of docked (the operation mode, performance mode and controller follow)
               --clock <time>   freeze the wall clock at an ISO time (2026-01-02T03:04:05Z or with an offset such as +09:00)
               --random         host cryptographic random for the console's CSRNG (default: a fixed seed, so runs repeat)
               --mod <dir>      load an extracted mod (repeatable). Also accepted by recompile --stage all to compile code patches.
               --mod-settings <file>  load enabled packages from settings.json (recompile builds all listed packages)
               --enabled-only   with recompile --mod-settings, skip disabled packages
               --save <dir>     copy a console save into the run's save directory (data/local/runs/save) before the game starts
               --frames <n>     stop after n presented frames (exit 0, reason frames_done; default 1). --until first-present is --frames 1
                                timing.first_present_seconds includes platform and graphics setup before the guest starts
               --frame-rate <hz>  the frame-rate enhancement (never in accuracy runs): a whole number of Hz from 30 to 360, 30 (the default) being the game as it shipped. The game
                                still steps 30 times a second; the window's virtual vblank is hz Hz and every pass flips at its interval 1. A step is due every n/60 s (n: the
                                game's present interval, 2); the pass that follows the render task is the step's update (every task of the main loop runs) when its planned
                                flip is at or past the due time, else a render-only pass (only the render task runs), so a pass the machine cannot fit is the first thing
                                dropped. Unpaced gameplay draws round(hz/30) passes per step outside movie playback. The report gives update and presentation rates and dropped slots
               --frame-rate-at <present>:<hz>[,...]  request live rate changes after these presents, e.g. 60:120,240:30
               --skippable-opening on|off  the opening movie after a new file shows the game's skip prompt (ui::hud::Skip, bottom right) and ends when Plus is pressed (default on; off is the game as it
                                shipped, which has no way to skip it: accuracy runs and the scripted inputs written for it). The report's opening_skip says what each opening movie of the run got
                                (src/system/opening_skip.h)
               --faster-loading  use native decompression, overlap asset uploads and shorten room-entry waits (off by default).
               --text-speed default|fast|faster|instant  the text-speed enhancement (never in accuracy runs): message text appears 2x, 4x as fast, or a page at once
                                (src/system/text_speed.h); default is the game as it shipped. The report's text_speed counts the characters revealed
               --resolution-scale 1|2|3|4|1080p|1440p  internal resolution (never in accuracy runs). Multipliers scale the game's native targets; 2x docked presents 3840x2160.
                                Fixed presets scale screen targets to produce the chosen output height in either play mode.
               --resolution-scale-at <present>:<preset>[,...]  request live resolution changes, e.g. 60:1440p,120:2,180:1
               --anisotropic-filtering <n>  the anisotropic-filtering enhancement (never in accuracy runs): 0 (the default: the game's own anisotropy everywhere), 2, 4, 8 or 16. The samplers
                                of the world's textures (mag filter LINEAR, min filter LINEAR with mipmaps, no depth compare, no min/max reduction) are made with at least that anisotropy,
                                clamped to the device's limit; the game's own value (4 on some surfaces) is never lowered, and every other sampler is the game's. The report's
                                vulkan_backend.anisotropic_filtering counts the sampler states, how many qualified and were raised (src/graphics/nvn_enums.h, vk_draw.h)
               --anti-aliasing <mode>  the anti-aliasing enhancement (never in accuracy runs): fxaa (the default: the game's own FXAA pass), off (that pass skipped), or smaa_low,
                                smaa_medium, smaa_high or smaa_ultra (SMAA 1x on the same picture instead, before the HUD: src/graphics/vk_smaa.h). The report's vulkan_backend.anti_aliasing
                                counts the game's passes seen and what replaced them
               --anisotropic-filtering-at <present>:<level>[,...]  with it: after that present the level is set again, as ttyd's play host sets it when the settings change, to test
                                the live change (900:16,1100:0); the report's level_changes and slots_rewritten_for_a_level_change count what it did
               --aspect-ratio 16:9|21:9  the aspect-ratio enhancement (never in accuracy runs): 16:9 (the default: the game as it shipped) or 21:9 (ultrawide, exactly 64:27: the output is 2560x1080
                                docked, 1706x720 handheld). The render sizes, the output set, the window crop and the 3D and UI cameras' lenses are widened (more of the world to the sides, the
                                menus and text centred as designed); the window's images are wide enough for both. The report's aspect_ratio says the ratio in effect, the live changes and each
                                patch point's hits and changes (src/system/aspect_ratio.h)
               --aspect-ratio-at <present>:<ratio>[,...]  with it: after that present the ratio is requested again, as ttyd's play host requests it when the settings change, to test the
                                live change (900:21:9,1100:16:9: the game applies it at its next apply task and re-creates its screen targets); the report's live_changes_applied counts them
               --interpolation on|off  with --frame-rate: whether the back end may draw the steps between the game's states (default on; off: the extra passes
                                draw the same state again; on: the Vulkan back end draws the state between the game's last two steps, src/graphics/vk_interpolate.h)
               --present-interval <n>  an experiment, never in accuracy runs: the window flips every n vblanks of its 60 Hz virtual clock (1 to 4) whatever interval the
                                game set (it still reads back its own). Not with --frame-rate above 30 (usage error: every pass flips at interval 1 of the hz clock)
               --render-twice   the first experiment of --frame-rate: the same as --frame-rate 60 --interpolation off
               --capture <m>    summary (default): one JSON summary per presented frame in data/local/captures/latest;
                                full: also each submitted command stream and the memory it references (src/graphics/capture.h);
                                off: no summaries and no per-command counting (what ttyd does in play: the presents are only counted)
               --counters zero  diagnostic: reports of counters that count rendering write 0 (the samples-passed counter is otherwise
                                answered by occlusion queries) and those of the other counters, which stop the run by default, too
               --seconds <n>    wall-time limit (default: 30). Exit 0 for the requested frames, a clean exit or a passed self-test.
                                Unbound calls, traps, timeouts, failed captures and validation errors fail the run.
  frame      read a frame capture (default: the newest in data/local/debug): its summary and problems; --pixel <x>,<y> traces a pixel of the
               picture to the commands that made it (owner in each image, the chain through the images they sampled); --command <n> prints one command whole;
               --bundle <dir> another capture
  perf       read a performance capture (default: the newest): the verdict, threads, systems, hot functions, GPU programs and hitches; --baseline <dir>
               compares it with an earlier one; --bundle <dir> another capture
  crash-report  the crash forensics file of the last run as JSON: the last 256 commands it noted, and what the exception handlers and the device-lost report wrote (default
               data/local/reports/crash-forensics.bin; --file <path>)
  compare    image comparison with masks and tolerances (src/diagnostics/compare.h: what it allows for and the reference catalogue format)
               --reference <png> --candidate <png>   one pair; exit 0 when it passes, 1 when it fails (data/local/reports/compare/<name>.png is the error heat map)
               --catalogue [--runs <dir>]   every entry of knowledge/references.json against the run's screenshots (data/local/runs/latest/frames); missing ones are listed
               --selftest       synthetic images only
               --mask <png>     pixels with red >= 128 are ignored;  --rect x0,y0,x1,y1  an ignored rectangle, fractions of the frame (repeatable)
               --blur <sigma> (1.0)  --downscale <k> (1)  --range auto|full|limited (auto)  --candidate-range full|limited  --max-shift <px> (2: shift and scale search)
               --threshold <levels> (32)  --tolerance-mean <levels> (6)  --tolerance-bad <share> (0.02)  --tolerance-psnr <dB> (26)  --heatmap <png>
  boot       --plan: what the boot path reaches, which nn:: functions lead to IPC and where to bind them (static; no game run)
  shader     --census: every Maxwell stage in the game's shader files, decoded (data/local/reports/shader.json): the instructions by opcode
             and form, stage types, control flow, constant banks and handle fields, undecodable words, and the structure checks
             --prepare: build or verify the native shader pack for the current GPU and driver before play.
             --translate: every distinct stage to SPIR-V (data/local/shaders/<sha256>.spv and index.tsv), validated with the Vulkan SDK's
             SPIRV-Tools; the ranked list of what blocks the rest is in data/local/reports/shader.json. --create also makes a VkShaderEXT
             for each valid stage on the GPU. --only <hash prefix> limits the run to the stages it names. --salt <n> puts n in the header of
             every module (the driver's shader cache misses: a cold compile time; a salted run writes no files and no records);
             --full ignores the records of modules already validated, created or flow-tested (data/local/shaders/*.tsv: a run sends the driver and
             the validator only what the record lacks, plus a fixed one in 32 of the rest); --threads <1 to 3> compile threads (default 3) for
             --create and --check-flow; --flush-compare also translates every stage without the
             .FTZ tracking and reports bytes (and with --create the driver's time) for both; --hang-guard <n> writes the modules of
             `run --shader-guard` instead (data/local/shaders-guard): each invocation ends and flags its stage after n blocks
             --check-alu: the differential ALU test: generated instruction words run through the translator on the GPU against a C++ evaluator
               (--only <text>: only the forms whose name contains it)
             --check-flow: one stage per distinct control-flow shape (--every-stage: every stage) with more than one block, structured against the
               forced dispatcher (same random registers, external reads replaced by hashes), compared on the GPU; --check-mem: LDS, STS, ATOMS, LDL, STL, LDG, STG, SHFL, VOTE, FSWZADD
               and S2R against a C++ evaluator (--legacy-writes: the translation before M4e, which must fail the "overlap" programs: a diagnostic);
               --check-tex: TLD, TLDS, TEX, TEXS, TLD4, TXQ on a synthetic texture
             --check-enc: the encoding audit (D1 item 3): instruction words built from envytools' bit positions by an encoder of its own, compared on the GPU with models of the
               instruction's intent; the decoder's opcode patterns against envytools'; words the translator must decline; and the programs in which some invocations leave early (a
               guarded EXIT) before BAR.SYNC and the rest must still finish and compute right (--only <family>, "opcodes", "declines", "barrier" or "barrier:<text>")
             --usage: what stages do with textures, images and memory, as static facts: each texture and surface instruction by the bank 2 handle it reads, the fragment coordinate
               components a pixel stage reads, the global, shared and atomic operations (src/graphics/shader_usage.h). --only <hash prefixes, comma separated>, or --only @<file> with a
               `run --texture-survey` file: every stage it saw, joined with its commands (per texture, the instruction kinds that read it); data/local/runs/latest/shader-usage.json
             --survey: which instruction bits the game's shaders use (development report, local only; --only a,b: the forms whose name contains a or b;
               --only "form@lo-hi,lo-hi": the values of those bit ranges of the form; --only imap: the pixel program header's input map against the IPA modes;
               --only control: the words of the control sections and stage records that differ between stages, and the compute stages' record words against their code)
  inspect <module> <offset-hex | symbol>
             the function around an address: seeds, instructions (ours and LLVM's), bytes, symbols
               <module> is rtld, main, subsdk0 or sdk; the offset is relative to the module base
  inspect --shader <hash>
             one shader stage (a prefix of its SHA-256 from shader.json): where it is, its SPH fields and its disassembly (local report only)

options:
  --game <dir>       folder with the NSPs     (default: "Paper Mario The Thousand Year Door")
  --keys <dir>       folder with prod.keys    (default: <game>/Keys)
  --local <dir>      extracted and generated files (default: data/local)
  --knowledge <dir>  verified findings        (default: knowledge)
  --stage <stage>    recompile stage          (default: analysis)
  --module <name>    recompile: analyse only main or sdk (default: both)
  --window <n>       inspect: instructions (or 8-byte words) on each side of the address (default: 16)
)";

int command_selftest(JsonWriter& result) {
    int failures = 0;
    result.key("tests").begin_array();
    auto check = [&](std::string_view name, bool ok) {
        result.begin_object().field("name", name).field("ok", ok).end_object();
        if (!ok) ++failures;
    };

    // FIPS-197 appendix C.1
    const auto key = *parse_hex("000102030405060708090a0b0c0d0e0f");
    const auto plain = *parse_hex("00112233445566778899aabbccddeeff");
    u8 block[16];
    const Aes128 aes(key);
    aes.encrypt_block(plain.data(), block);
    check("aes128 encrypt (FIPS-197)", hex(block) == "69c4e0d86a7b0430d8cdb78070b4c55a");
    aes.decrypt_block(block, block);
    check("aes128 decrypt (FIPS-197)", hex(block) == hex(plain));

    // CTR keystream block i is AES(counter_i); compare bulk and single-block paths.
    std::vector<u8> zeros(16 * 11, 0);
    aes.ctr_xor(0x0102030405060708ull, 0xFFFFFFFFFFFFFFF8ull, zeros);
    bool ctr_ok = true;
    for (u64 i = 0; i < 11; ++i) {
        u8 counter[16], expect[16];
        store_be64(counter, 0x0102030405060708ull);
        store_be64(counter + 8, 0xFFFFFFFFFFFFFFF8ull + i);
        aes.encrypt_block(counter, expect);
        ctr_ok &= std::memcmp(expect, zeros.data() + 16 * i, 16) == 0;
    }
    check("aes128 ctr keystream", ctr_ok);

    const std::pair<std::string, std::string> vectors[] = {
        {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
        {std::string(1000000, 'a'), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"},
    };
    for (const bool hardware : {false, true}) {
        if (hardware && !cpu_has_sha()) continue;
        sha256_set_hardware(hardware);
        for (const auto& [text, digest] : vectors)
            check(std::format("sha256 {} ({} bytes)", hardware ? "sha-ni" : "portable", text.size()),
                  hex(Sha256::of({reinterpret_cast<const u8*>(text.data()), text.size()})) == digest);
    }
    if (cpu_has_sha()) {
        std::vector<u8> data(70000);
        u32 x = 12345;
        for (auto& b : data) b = static_cast<u8>((x = x * 1103515245 + 12345) >> 16);
        bool same = true;
        for (size_t n : {0, 1, 55, 56, 63, 64, 65, 127, 128, 1000, 65536, 70000}) {
            sha256_set_hardware(false);
            const auto a = Sha256::of(std::span(data).first(n));
            sha256_set_hardware(true);
            same &= a == Sha256::of(std::span(data).first(n));
        }
        check("sha256 sha-ni matches portable", same);
    }
    sha256_set_hardware(true);

    const auto lz4 = [](std::string_view in_hex, size_t size) {
        const auto in = *parse_hex(in_hex);
        std::string out(size, '\0');
        lz4_decompress(in, {reinterpret_cast<u8*>(out.data()), out.size()});
        return out;
    };
    check("lz4 literals", lz4("5068656c6c6f", 5) == "hello");
    check("lz4 overlapping match", lz4("32616263" "0300", 9) == "abcabcabc");
    bool rejected = false;
    try {
        lz4("3261626308" "00", 9);
    } catch (const Failure&) {
        rejected = true;
    }
    check("lz4 rejects bad offsets", rejected);

    a64_selftest(check);
    astc_selftest(check);
    {  // M4f: the epilogue (BRA to itself and NOPs) is code behind the last EXIT; when the EXIT's group ends at a boundary the constant data starts at the next one
        MxCode code;
        auto push = [&](u64 word) {
            const size_t n = code.insts.size();
            code.insts.push_back(mx_decode(word, static_cast<u32>(n / 3 * 32 + (n % 3 + 1) * 8)));
        };
        for (int i = 0; i < 11; ++i) push(0x50b0000000070f00ull);  // NOP
        push(0xe30000000007000full);                               // EXIT: the last instruction of the fourth group, which ends at the boundary 0x80 (phase 0x80)
        push(0xe2400fffff07000full);                               // the epilogue group: BRA to itself,
        push(0x50b0000000070f00ull);                               // NOP,
        push(0x50b0000000070f00ull);                               // NOP
        for (int i = 0; i < 6; ++i) push(0);                       // zero padding
        const MxExtent extent = mx_code_extent(code, 0x80);
        check("maxwell: the epilogue group behind an EXIT that ends at a boundary belongs to the code", extent.real_end == 12 && extent.instructions == 21 && extent.padding_ok);  // (before: 12, the boundary right behind the EXIT's group)
        MxCode inside;                                              // the usual layout: the epilogue inside the padding before the boundary
        auto push_inside = [&](u64 word) {
            const size_t n = inside.insts.size();
            inside.insts.push_back(mx_decode(word, static_cast<u32>(n / 3 * 32 + (n % 3 + 1) * 8)));
        };
        for (int i = 0; i < 8; ++i) push_inside(0x50b0000000070f00ull);
        push_inside(0xe30000000007000full);                         // EXIT in the third group
        push_inside(0xe2400fffff07000full);                         // epilogue group
        push_inside(0x50b0000000070f00ull);
        push_inside(0x50b0000000070f00ull);
        for (int i = 0; i < 3; ++i) push_inside(0);                 // a zero group up to the boundary 0x80
        const MxExtent usual = mx_code_extent(inside, 0x80);
        check("maxwell: the epilogue inside the padding before the boundary leaves the extent as it was", usual.real_end == 9 && usual.instructions == 12 && usual.padding_ok);
    }
    compare_selftest(check);
    input_selftest(check);
    movie_selftest(check);
    movie_bind_selftest(check);
    save_tree_selftest(check);
    audio_ring_selftest(check);
    crash_ring_selftest(fs::temp_directory_path() / "ttyd-crash-selftest", check);  // starts child processes of this executable that die by a deliberate fault
    vk_lifetime_selftest(check);  // run --lifetime-check: every kind of violation on made-up objects
    vk_draw_selftest(check);      // the blend factors, and the viewport and scissor through a change of render targets
    vk_pool_sync_selftest(check);  // CPU writes to pools without an OS write watch
    mods_selftest(check);
    exlaunch_selftest(check);     // callbacks with switches, function pointers, constructors and heaps, on hand-assembled modules
    vk_diag_selftest(check);      // the crash ring's record formatter against the snprintf it replaced
    perf_selftest(check);         // the performance capture's cadence: the present interval, not the nearest multiple of 16.67 ms
    frame_rate_selftest(check);   // the frame-rate scheduler: a pure decision, simulated against a model of the display
    stop_recovery_selftest(fs::temp_directory_path() / "ttyd-stop-selftest", check);  // children that stop with a bad text pointer, a faulting or blocked hook, two threads at once
    settings_selftest(check);
#ifdef TTYD_HAVE_GUEST
    dispatch_selftest(guest_tables(), check);  // the constant-time indirect-call lookup against a binary search of the generated tables
#endif

    // The Maxwell decoder (words built from the public ISA description, not from the game's shaders).
    const std::string mx_table = mx_table_check();
    check(mx_table.empty() ? std::string("maxwell encodings: no two patterns of the same specificity overlap") : "maxwell encodings: " + mx_table, mx_table.empty());
    {
        const MxInst exit_inst = mx_decode(0xE30000000007000Full);
        check("maxwell EXIT decodes, always executed", exit_inst.op == MxOp::EXIT && exit_inst.flow == MxFlow::Exit && !exit_inst.predicated());
        const MxInst nop = mx_decode(0x50B0000000070F00ull);
        check("maxwell NOP decodes", nop.op == MxOp::NOP);
        const MxInst bra = mx_decode(0xE2400FFFFF87000Full, 0x48);
        check("maxwell BRA to itself: target is its own offset", bra.op == MxOp::BRA && bra.flow == MxFlow::Branch && mx_branch_target(bra) == 0x48);
        const MxInst guarded = mx_decode(0x5C58000000050F00ull);  // FADD (reg) guarded by @P5 (bits 16..18 = 5)
        check("maxwell FADD (reg) with guard P5", guarded.op == MxOp::FADD && guarded.form == MxForm::Reg && guarded.pred() == 5 && !guarded.pred_neg() && guarded.predicated());
        const MxInst unknown = mx_decode(0);
        check("maxwell: the zero word matches no encoding", !unknown.known());
    }
    result.end_array();

    result.field("sha256_hardware", cpu_has_sha()).field("aes_ni", cpu_has_aes());
    result.field("ok", failures == 0);
    return failures == 0 ? 0 : 1;
}

// movie --probe <path inside the RomFS>: opens the file of the extracted RomFS (data/local/romfs) through the movie player's custom AVIOContext and decodes it all (src/system/movie.h).
// Not in the usage text. The decoded pictures and sound are neither printed nor saved; the report holds counts, times and fingerprints only.
int command_movie(const InstallPaths& paths, const fs::path& romfs_path, u32 threads, JsonWriter& result) {
    const fs::path root = fs::weakly_canonical(paths.local / "romfs");
    const fs::path file = fs::weakly_canonical(root / romfs_path);
    const fs::path relative = file.lexically_relative(root);
    if (romfs_path.is_absolute() || relative.empty() || *relative.begin() == fs::path("..")) throw Failure(std::format("{} is not a path inside the RomFS", display(romfs_path)));
    if (!fs::is_regular_file(file)) throw Failure(std::format("{} is not in the extracted RomFS ({}); run extract first", display(romfs_path), display(root)));
    MovieProbeOptions options;
    options.threads = threads;
    const bool ok = movie_probe(file, options, result);
    result.field("ok", ok);
    return ok ? 0 : 1;
}

int command_census(const InstallPaths& paths, JsonWriter& result) {
    std::vector<NsoModule> modules;
    for (const char* name : {"rtld", "main", "subsdk0", "subsdk1", "subsdk2", "subsdk3", "sdk"}) {
        const fs::path path = paths.local / "exefs" / name;
        if (fs::exists(path)) modules.push_back(load_nso(read_file(path), name));
    }
    if (modules.empty()) fail("no modules in {}; run ttyd-tool extract first", display(paths.local / "exefs"));
    fs::create_directories(paths.knowledge);
    JsonWriter census;
    census.begin_object();
    census.field("note", "Generated by ttyd-tool census from the extracted files. Do not edit by hand.");
    std::println(stderr, "instruction census");
    census.key("instructions");
    write_instruction_census(modules, paths.knowledge, census);
    std::println(stderr, "asset census");
    census.key("assets");
    write_asset_census(paths.local / "romfs", paths.knowledge, census);
    std::println(stderr, "shader census");
    census.key("shader_instructions");
    const bool shaders_ok = write_shader_instruction_census(paths, census);
    if (!shaders_ok) std::println(stderr, "shader census: structure checks or decoding failed; run ttyd-tool shader --census for the details");
    census.end_object();
    write_text(paths.knowledge / "census.json", census.text());
    result.field("ok", shaders_ok).field("knowledge", "census.json").field("shader_checks_passed", shaders_ok);
    return shaders_ok ? 0 : 1;
}

int command_decode_check(const InstallPaths& paths, JsonWriter& result) {
    std::vector<NsoModule> modules;
    for (const char* name : {"rtld", "main", "subsdk0", "sdk"}) {
        const fs::path path = paths.local / "exefs" / name;
        if (fs::exists(path)) modules.push_back(load_nso(read_file(path), name));
        else if (std::string_view(name) == "main" || std::string_view(name) == "sdk") fail("{} not found; run ttyd-tool extract first", display(path));
    }
    std::println(stderr, "decode-check: {} modules", modules.size());
    const bool ok = run_decode_check(modules, result);
    return ok ? 0 : 1;
}

struct InvalidValue : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

template <class T>
T number(std::string_view option, std::string_view text, T low = std::numeric_limits<T>::lowest(), T high = std::numeric_limits<T>::max(), int base = 10) {
    T value{};
    if (base == 16 && (text.starts_with("0x") || text.starts_with("0X"))) text.remove_prefix(2);
    if (text.empty()) throw InvalidValue{std::string(option)};
    const char* end = text.data() + text.size();
    std::from_chars_result parsed;
    if constexpr (std::is_integral_v<T>) parsed = std::from_chars(text.data(), end, value, base);
    else parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !(value >= low && value <= high)) throw InvalidValue{std::string(option)};
    return value;
}

std::pair<u32, u32> step_range(std::string_view option, std::string_view text) {
    const size_t dash = text.find('-');
    const u32 from = number<u32>(option, text.substr(0, dash), 1);
    return {from, dash == std::string_view::npos ? from : number<u32>(option, text.substr(dash + 1), from)};
}

}  // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** args) try {
    std::vector<std::string> argv;
    for (int i = 0; i < argc; ++i) argv.push_back(display(args[i]));
#else
int main(int argc, char** argv) try {
#endif
    if (argc < 2 || std::string_view(argv[1]) == "help" || std::string_view(argv[1]) == "--help") {
        std::print("{}", kUsage);
        return argc < 2 ? 2 : 0;
    }
    const std::string command = argv[1];
    InstallPaths paths{"Paper Mario The Thousand Year Door", {}, "data/local", "knowledge"};
    std::string stage = "analysis";
    std::string only_module;
    int window = 16;
    GenerateSettings generate_settings;
    fs::path mod_settings;
    bool enabled_only = false;
    CpuOptions cpu_options;
    RunOptions run_options;
    bool render_twice = false;  // --render-twice, folded into --frame-rate 60 --interpolation off after the options are read
    BootOptions boot_options;
    ShaderOptions shader_options;
    CompareCommand compare_command;
    fs::path movie_path;         // movie --probe <path inside the RomFS> (hidden: not in the usage text)
    std::string inspect_shader;  // inspect --shader <hash>
    fs::path crash_file;         // crash-report --file
    std::string crash_child_mode;  // crash-test --child <own|other|lost> <file>: the deliberate fault of the crash ring's self-test (not in the usage text)
    CaptureToolOptions capture_tool;  // frame, perf: --bundle, --pixel, --command, --baseline
    std::vector<std::string> positional;
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (!arg.starts_with("--")) {
            positional.emplace_back(arg);
            continue;
        }
        if (command == "recompile" && arg == "--enabled-only") {
            enabled_only = true;
            continue;
        }
        if (arg == "--headless") {
            run_options.headless = true;
            continue;
        }
        if (arg == "--trace-svc") {
            run_options.trace_svc = true;
            continue;
        }
        if (arg == "--handheld") {
            run_options.handheld = true;
            continue;
        }
        if (arg == "--random") {
            run_options.random = true;
            continue;
        }
        if (arg == "--unpaced") {
            run_options.unpaced = true;
            continue;
        }
        if (arg == "--render-twice") {  // the experiment before --frame-rate: 60 Hz with the extra passes drawing the same state again
            render_twice = true;
            continue;
        }
        if (arg == "--vk-validation") {  // optional mode: core (the default), sync or gpu-av
            run_options.vk_validation = true;
            if (i + 1 < argc && (std::string_view(argv[i + 1]) == "core" || std::string_view(argv[i + 1]) == "sync" || std::string_view(argv[i + 1]) == "gpu-av")) run_options.vk_validation_mode = argv[++i];
            continue;
        }
        if (arg == "--lifetime-check") {  // optional mode: stop (the default) or count
            run_options.lifetime_check = 1;
            if (i + 1 < argc && (std::string_view(argv[i + 1]) == "stop" || std::string_view(argv[i + 1]) == "count")) run_options.lifetime_check = std::string_view(argv[++i]) == "count" ? 2 : 1;
            continue;
        }
        if (arg == "--breadcrumbs") {
            run_options.breadcrumbs = true;
            continue;
        }
        if (arg == "--gpu-frame-timing") {
            run_options.gpu_frame_timing = true;
            continue;
        }
        if (arg == "--check-recording") {
            run_options.check_recording = true;
            continue;
        }
        if (arg == "--nv-diagnostics") {
            run_options.nv_diagnostics = true;
            continue;
        }
        if (arg == "--plan") {
            boot_options.plan = true;
            continue;
        }
        if (arg == "--faster-loading" && command == "run") {
            run_options.faster_loading = true;
            continue;
        }
        if (arg == "--census") {
            shader_options.census = true;
            continue;
        }
        if (arg == "--flush-compare") {
            shader_options.flush_compare = true;
            continue;
        }
        if (arg == "--every-stage") {
            shader_options.every_stage = true;
            continue;
        }
        if (arg == "--debug-flip-front-face") {
            run_options.debug_flip_front_face = true;
            continue;
        }
        if (arg == "--debug-float-targets") {
            run_options.debug_float_targets = true;
            continue;
        }
        if (arg == "--dump-draws") {
            run_options.dump_draws = true;
            continue;
        }
        if (arg == "--frame-capture-deep") {
            run_options.frame_capture_deep = true;
            continue;
        }
        if (arg == "--frame-capture-vertices") {
            run_options.frame_capture_vertices = true;
            continue;
        }
        if (arg == "--full") {
            shader_options.full = true;
            continue;
        }
        if (arg == "--legacy-writes") {
            shader_options.legacy_writes = true;
            continue;
        }
        if (arg == "--prepare" || arg == "--translate" || arg == "--create" || arg == "--check-alu" || arg == "--check-flow" || arg == "--check-mem" || arg == "--check-tex" || arg == "--check-enc" || arg == "--survey" || arg == "--usage") {
            (arg == "--prepare"      ? shader_options.prepare
             : arg == "--translate"  ? shader_options.translate
             : arg == "--create"     ? shader_options.create
             : arg == "--check-alu"  ? shader_options.check_alu
             : arg == "--check-flow" ? shader_options.check_flow
             : arg == "--check-mem"  ? shader_options.check_mem
             : arg == "--check-tex"  ? shader_options.check_tex
             : arg == "--check-enc"  ? shader_options.check_enc
                                     : arg == "--survey"     ? shader_options.survey
                                                             : shader_options.usage) = true;
            continue;
        }
        if (arg == "--catalogue") {
            compare_command.catalogue = true;
            continue;
        }
        if (arg == "--selftest" && command == "compare") {
            compare_command.selftest = true;
            continue;
        }
        if (arg == "--smoke" || arg == "--unicorn" || arg == "--unicorn-functions") {
            (arg == "--smoke" ? cpu_options.smoke : arg == "--unicorn" ? cpu_options.unicorn : cpu_options.unicorn_functions) = true;
            continue;
        }
        if (i + 1 >= argc) {
            std::print(stderr, "{} needs a value\n{}", arg, kUsage);
            return 2;
        }
        const fs::path value = utf8_path(argv[++i]);
        const std::string_view input = argv[i];
        if (arg == "--game") paths.game = value;
        else if (arg == "--keys") paths.keys = value;
        else if (arg == "--local") paths.local = value;
        else if (arg == "--knowledge") paths.knowledge = value;
        else if (arg == "--stage") stage = display(value);
        else if (arg == "--file") crash_file = value;
        else if (arg == "--child") crash_child_mode = display(value);
        else if (arg == "--module") only_module = display(value);
        else if (arg == "--window") window = number<int>(arg, input, 1);
        else if (arg == "--only") cpu_options.only = shader_options.only = display(value);
        else if (arg == "--shader") inspect_shader = display(value);
        else if (arg == "--salt") shader_options.salt = number<u32>(arg, input, 0, UINT32_MAX, input.starts_with("0x") || input.starts_with("0X") ? 16 : 10);
        else if (arg == "--threads") shader_options.threads = number<u32>(arg, input, 1, 3);
        else if (arg == "--cases") cpu_options.cases = number<u32>(arg, input, 1);
        else if (arg == "--seconds") run_options.seconds = number<u32>(arg, input, 1);
        else if (arg == "--selftest") run_options.selftest = display(value);
        else if (arg == "--language") run_options.language = display(value);
        else if (arg == "--clock") run_options.clock = display(value);
        else if (arg == "--mod-settings") mod_settings = value;
        else if (arg == "--mod") {
            if (command == "recompile") generate_settings.mods.emplace_back(value);
            else if (command == "run") run_options.mods.push_back(display(value));
            else {
                std::print(stderr, "--mod is for run or recompile\n{}", kUsage);
                return 2;
            }
        }
        else if (arg == "--save") run_options.save = display(value);
        else if (arg == "--frames") run_options.frames = number<u32>(arg, input, 1);
        else if (arg == "--present-interval") run_options.present_interval = number<u32>(arg, input, 1, 4);
        else if (arg == "--flip-queue") run_options.flip_queue = number<u32>(arg, input, 1, 4);
        else if (arg == "--fake-display") run_options.fake_display_ms = number<u32>(arg, input, 0, 1000);
        else if (arg == "--frame-rate") {
            const std::string text = display(value);
            const u32 hz = number<u32>(arg, input);
            if (!frame_rate_valid(hz)) {
                std::print(stderr, "--frame-rate takes a whole number of Hz from {} to {} (30 is the game as it is; got {})\n{}", kFrameRateBase, kFrameRateMax, text, kUsage);
                return 2;
            }
            run_options.frame_rate = hz;
        }
        else if (arg == "--interpolation" && (display(value) == "on" || display(value) == "off")) run_options.frame_interpolation = display(value) == "on";
        else if (arg == "--skippable-opening" && (display(value) == "on" || display(value) == "off")) run_options.skippable_opening = display(value) == "on";
        else if (arg == "--aspect-ratio") {
            if (!aspect_ratio_parse(display(value), run_options.aspect_ratio)) {
                std::print(stderr, "--aspect-ratio takes 16:9 (the game as it is) or 21:9 (got {})\n{}", display(value), kUsage);
                return 2;
            }
        }
        else if (arg == "--aspect-ratio-at") {  // <present>:<ratio>[,<present>:<ratio>...]
            const std::string text = display(value);
            bool ok = !text.empty() && !text.ends_with(',');
            for (size_t from = 0; ok && from < text.size();) {
                const size_t comma = std::min(text.find(',', from), text.size());
                const std::string item = text.substr(from, comma - from);
                const size_t colon = item.find(':');
                const u32 present = number<u32>(arg, std::string_view(item).substr(0, colon), 1);
                AspectRatio ratio = AspectRatio::Ratio16x9;
                if (colon == std::string::npos || !aspect_ratio_parse(std::string_view(item).substr(colon + 1), ratio)) ok = false;
                else run_options.aspect_ratio_at.emplace_back(present, ratio);
                from = comma + 1;
            }
            if (!ok) {
                std::print(stderr, "--aspect-ratio-at takes <present>:<ratio> pairs, comma separated, the ratio 16:9 or 21:9 (got {})\n{}", text, kUsage);
                return 2;
            }
        }
        else if (arg == "--text-speed") {
            if (!text_speed_parse(display(value), run_options.text_speed)) {
                std::print(stderr, "--text-speed takes default, fast, faster or instant (got {})\n{}", display(value), kUsage);
                return 2;
            }
        }
        else if (arg == "--resolution-scale" || arg == "--resolution-scale-at" || arg == "--frame-rate-at") {
            auto preset = [&](std::string_view text) {
                if (arg == "--frame-rate-at") return number<u32>(arg, text, kFrameRateBase, kFrameRateMax);
                const bool pixels = text.ends_with('p');
                if (pixels) text.remove_suffix(1);
                const u32 n = number<u32>(arg, text);
                if (render_resolution(n).setting != n || (pixels && !render_resolution(n).fixed_height())) throw InvalidValue{std::string(arg)};
                return n;
            };
            if (arg == "--resolution-scale") run_options.resolution_scale = preset(input);
            else {
                auto& changes = arg == "--frame-rate-at" ? run_options.frame_rate_at : run_options.resolution_scale_at;
                for (auto remaining = input;;) {
                    const auto comma = remaining.find(',');
                    const auto item = remaining.substr(0, comma);
                    const auto colon = item.find(':');
                    if (colon == std::string_view::npos) throw InvalidValue{std::string(arg)};
                    changes.emplace_back(number<u32>(arg, item.substr(0, colon), 1), preset(item.substr(colon + 1)));
                    if (comma == std::string_view::npos) break;
                    remaining.remove_prefix(comma + 1);
                }
            }
        }
        else if (arg == "--anti-aliasing") {
            const std::string text = display(value);
            if (!anti_aliasing_parse(text, run_options.anti_aliasing)) {
                std::print(stderr, "--anti-aliasing takes off, fxaa (the game's own), smaa_low, smaa_medium, smaa_high or smaa_ultra (got {})\n{}", text, kUsage);
                return 2;
            }
        }
        else if (arg == "--anisotropic-filtering") {
            const std::string text = display(value);
            const u32 n = number<u32>(arg, input);
            const std::vector<u32>& levels = enhancement_anisotropic_filtering_levels();
            if (std::find(levels.begin(), levels.end(), n) == levels.end()) {
                std::print(stderr, "--anisotropic-filtering takes 0 (the game's own), 2, 4, 8 or 16 (got {})\n{}", text, kUsage);
                return 2;
            }
            run_options.anisotropic_filtering = n;
        }
        else if (arg == "--anisotropic-filtering-at") {  // <present>:<level>[,<present>:<level>...]
            const std::string text = display(value);
            const std::vector<u32>& levels = enhancement_anisotropic_filtering_levels();
            bool ok = !text.empty() && !text.ends_with(',');
            for (size_t from = 0; ok && from < text.size();) {
                const size_t comma = std::min(text.find(',', from), text.size());
                const std::string item = text.substr(from, comma - from);
                const size_t colon = item.find(':');
                const u32 present = number<u32>(arg, std::string_view(item).substr(0, colon), 1);
                const u32 level = number<u32>(arg, std::string_view(item).substr(colon + 1));
                if (colon == std::string::npos || std::find(levels.begin(), levels.end(), level) == levels.end()) ok = false;
                else run_options.anisotropic_filtering_at.emplace_back(present, level);
                from = comma + 1;
            }
            if (!ok) {
                std::print(stderr, "--anisotropic-filtering-at takes <present>:<level> pairs, comma separated, the level 0, 2, 4, 8 or 16 (got {})\n{}", text, kUsage);
                return 2;
            }
        }
        else if (arg == "--operation-mode-at") {  // <present>:handheld|docked[,<present>:...]
            const std::string text = display(value);
            bool ok = !text.empty() && !text.ends_with(',');
            for (size_t from = 0; ok && from < text.size();) {
                const size_t comma = std::min(text.find(',', from), text.size());
                const std::string item = text.substr(from, comma - from);
                const size_t colon = item.find(':');
                const u32 present = number<u32>(arg, std::string_view(item).substr(0, colon), 1);
                const std::string mode = colon == std::string::npos ? "" : item.substr(colon + 1);
                if (colon == std::string::npos || (mode != "handheld" && mode != "docked")) ok = false;
                else run_options.operation_mode_at.emplace_back(present, mode == "docked");
                from = comma + 1;
            }
            if (!ok) {
                std::print(stderr, "--operation-mode-at takes <present>:handheld or <present>:docked pairs, comma separated (got {})\n{}", text, kUsage);
                return 2;
            }
        }
        else if (arg == "--guest-scan" || arg == "--guest-peek") {  // <present>:<word>[,<word>...][:<context>]  |  <present>:<hex address>:<bytes>
            const std::string text = display(value);
            RunOptions::GuestProbe probe;
            probe.scan = arg == "--guest-scan";
            const size_t first = text.find(':');
            bool ok = first != std::string::npos && first > 0;
            if (ok) {
                probe.present = number<u32>(arg, input.substr(0, first), 1);
                const size_t second = text.find(':', first + 1);
                const std::string middle = text.substr(first + 1, second == std::string::npos ? std::string::npos : second - first - 1);
                const std::string last = second == std::string::npos ? "" : text.substr(second + 1);
                if (probe.scan) {
                    for (size_t from = 0; ok && from < middle.size();) {
                        const size_t comma = std::min(middle.find(',', from), middle.size());
                        const std::string token = middle.substr(from, comma - from);
                        RunOptions::GuestProbe::Word word;
                        if (token == "*") word.kind = 2;
                        else if (token.starts_with("0x")) word.bits = number<u32>(arg, token, 0, UINT32_MAX, 16);
                        else if (token.find_first_of(".eE") != std::string::npos) {
                            const float f = number<float>(arg, token);
                            std::memcpy(&word.bits, &f, 4);
                            word.kind = 1;
                        } else if (!token.empty()) word.bits = static_cast<u32>(number<s64>(arg, token, INT32_MIN, UINT32_MAX));
                        else ok = false;
                        probe.pattern.push_back(word);
                        from = comma + 1;
                    }
                    ok = ok && !probe.pattern.empty() && !middle.ends_with(',');
                    if (second != std::string::npos) probe.context = number<u32>(arg, last, 0, 512);
                } else {
                    probe.address = number<u64>(arg, middle, 1, UINT64_MAX, 16);
                    probe.bytes = number<u64>(arg, last, 4, 65536);
                    ok = probe.address <= UINT64_MAX - probe.bytes;
                }
            }
            if (!ok) {
                std::print(stderr, "{} takes {}\n{}", arg, probe.scan ? "<present>:<word>[,<word>...][:<context>] (0x.. exact, 1.5 a float, 0 an integer, * any)" : "<present>:<hex address>:<bytes>", kUsage);
                return 2;
            }
            run_options.guest_probes.push_back(std::move(probe));
        }
        else if (arg == "--until" && display(value) == "first-present") run_options.frames = 1;
        else if (arg == "--capture" && (display(value) == "summary" || display(value) == "full" || display(value) == "off")) {
            run_options.capture_full = display(value) == "full";
            run_options.capture_off = display(value) == "off";
        }
        else if (arg == "--counters" && display(value) == "zero") run_options.zero_counters = true;
        else if (arg == "--inputs") run_options.inputs = display(value);
        else if (arg == "--robust-images" && (display(value) == "on" || display(value) == "off")) run_options.robust_images = display(value) == "on";
        else if (arg == "--recording-thread" && (display(value) == "on" || display(value) == "off")) run_options.recording_thread = display(value) == "on";
        else if (arg == "--recorder-priority" && (display(value) == "above" || display(value) == "normal")) run_options.recorder_priority_above = display(value) == "above";
        else if (arg == "--gpu-split") {  // <first>[:<next>] | off
            const std::string text = display(value);
            if (text == "off") run_options.gpu_split_first = run_options.gpu_split_next = 0;
            else {
                const size_t colon = text.find(':');
                run_options.gpu_split_first = number<u32>(arg, std::string_view(text).substr(0, colon), 1, 100000);
                run_options.gpu_split_next = colon == std::string::npos ? run_options.gpu_split_first : number<u32>(arg, std::string_view(text).substr(colon + 1), 1, 100000);
            }
        }
        else if (arg == "--gpu-sync" && (display(value) == "submit" || display(value) == "command" || display(value) == "before-dispatch" || display(value) == "after-dispatch")) run_options.gpu_sync = display(value);
        else if (arg == "--time-scale") {
            run_options.time_scale_milli = static_cast<u32>(number<double>(arg, input, 0.1, 32.0) * 1000.0 + 0.5);
        }
        else if (arg == "--gpu-sync-from") run_options.gpu_sync_from = number<u32>(arg, input);
        else if (arg == "--trace-commands") {  // <from>[-<to>]: presents
            const auto [from, to] = step_range(arg, input);
            run_options.trace_from = from;
            run_options.trace_to = to;
        }
        else if (arg == "--trace-steps" || arg == "--screenshot-steps") {  // <from>[-<to>] (--screenshot-steps: a comma list of them): game steps (the enhancement's update passes; presents at 30 Hz)
            const std::string list = display(value);
            if (list.empty() || list.ends_with(',') || (arg == "--trace-steps" && list.contains(','))) throw InvalidValue{std::string(arg)};
            for (size_t at = 0; at < list.size();) {
                size_t end = list.find(',', at);
                if (end == std::string::npos) end = list.size();
                const auto [from, to] = step_range(arg, input.substr(at, end - at));
                if (arg == "--trace-steps") {
                    run_options.trace_step_from = from;
                    run_options.trace_step_to = to;
                } else {
                    run_options.screenshot_steps.emplace_back(from, to);
                }
                at = end + 1;
            }
        }
        else if (arg == "--trace-stage") run_options.trace_stage = display(value);
        else if (arg == "--gpu-sync-timeout") run_options.gpu_sync_timeout_ms = number<u32>(arg, input, 1, 1500);
        else if (arg == "--shader-guard") run_options.shader_guard = number<u32>(arg, input);
        else if (arg == "--hang-guard") shader_options.hang_guard = number<u32>(arg, input);
        else if (arg == "--screenshots") {  // 1,60,246: a comma list of present numbers
            const std::string list = display(value);
            if (list.empty() || list.ends_with(',')) throw InvalidValue{std::string(arg)};
            for (size_t at = 0; at < list.size();) {
                size_t end = list.find(',', at);
                if (end == std::string::npos) end = list.size();
                run_options.screenshots.push_back(number<u32>(arg, input.substr(at, end - at), 1));
                at = end + 1;
            }
        } else if (arg == "--dump-pixel") {  // x,y
            const std::string text = display(value);
            const size_t comma = text.find(',');
            if (comma == std::string::npos) {
                std::print(stderr, "--dump-pixel takes x,y\n{}", kUsage);
                return 2;
            }
            run_options.dump_pixel_x = number<u32>(arg, input.substr(0, comma));
            run_options.dump_pixel_y = number<u32>(arg, input.substr(comma + 1));
        } else if (arg == "--probe" && command == "movie") {  // movie --probe <path inside the RomFS>, for example movie/opening.webm
            movie_path = value;
        } else if (arg == "--probe") {  // <stage hash prefix>:<address in hex>:<register>
            const std::string text = display(value);
            const size_t a = text.find(':'), b = a == std::string::npos ? a : text.find(':', a + 1);
            if (b == std::string::npos || a == 0) {
                std::print(stderr, "--probe takes <stage hash prefix>:<address in hex>:<register>\n{}", kUsage);
                return 2;
            }
            run_options.probe_stage = text.substr(0, a);
            run_options.probe_address = number<u32>(arg, input.substr(a + 1, b - a - 1), 0, INT32_MAX, 16);
            run_options.probe_register = number<u32>(arg, input.substr(b + 1), 0, 255);
        } else if (arg == "--frame-probe" || arg == "--pixel") {  // u,v (fractions of the picture) or x,y (pixels)
            const std::string text = display(value);
            const size_t comma = text.find(',');
            if (comma == std::string::npos) {
                std::print(stderr, "{} takes two numbers separated by a comma\n{}", arg, kUsage);
                return 2;
            }
            if (arg == "--pixel") {
                capture_tool.pixel_x = number<s32>(arg, input.substr(0, comma), 0);
                capture_tool.pixel_y = number<s32>(arg, input.substr(comma + 1), 0);
            } else {
                run_options.frame_probe_u = number<double>(arg, input.substr(0, comma), 0, 1);
                run_options.frame_probe_v = number<double>(arg, input.substr(comma + 1), 0, 1);
            }
        } else if (arg == "--perf-capture") {  // <present>[:<frames>]
            const size_t colon = input.find(':');
            run_options.perf_capture = number<u32>(arg, input.substr(0, colon), 1);
            if (colon != std::string::npos) run_options.perf_capture_frames = number<u32>(arg, input.substr(colon + 1), 1, 3600);
        } else if (arg == "--frame-capture") run_options.frame_capture = number<u32>(arg, input, 1);
        else if (arg == "--bundle") capture_tool.bundle = value;
        else if (arg == "--baseline") capture_tool.baseline = value;
        else if (arg == "--command") capture_tool.command = number<s32>(arg, input, 0);
        else if (arg == "--texture-survey") {  // <from>[-<to>][,<from>[-<to>]]...: windows of presents
            const std::string list = display(value);
            if (list.empty() || list.ends_with(',')) throw InvalidValue{std::string(arg)};
            for (size_t at = 0; at < list.size();) {
                size_t end = list.find(',', at);
                if (end == std::string::npos) end = list.size();
                const auto [from, to] = step_range(arg, input.substr(at, end - at));
                run_options.texture_survey.push_back({from, to});
                at = end + 1;
            }
        }
        else if (arg == "--dump-targets") run_options.dump_targets = number<u32>(arg, input, 1);
        else if (arg == "--screenshot-every") run_options.screenshot_every = number<u32>(arg, input, 1);
        else if (arg == "--shard-kib") generate_settings.shard_window = number<u64>(arg, input, 1, UINT64_MAX / 1024) * 1024;
        else if (arg == "--annotate") generate_settings.annotate = number<u32>(arg, input, 0, 1) != 0;
        else if (arg == "--reference") compare_command.reference = value;
        else if (arg == "--candidate") compare_command.candidate = value;
        else if (arg == "--mask") compare_command.mask_file = value;
        else if (arg == "--heatmap") compare_command.heatmap = value;
        else if (arg == "--runs") compare_command.runs = value;
        else if (arg == "--blur") compare_command.options.blur = number<double>(arg, input, 0);
        else if (arg == "--downscale") compare_command.options.downscale = number<u32>(arg, input, 1, 16);
        else if (arg == "--range" && (display(value) == "auto" || display(value) == "full" || display(value) == "limited")) compare_command.options.range = display(value);
        else if (arg == "--candidate-range" && (display(value) == "full" || display(value) == "limited")) compare_command.options.candidate_range = display(value);
        else if (arg == "--max-shift") compare_command.options.max_shift = number<u32>(arg, input, 0, 8);
        else if (arg == "--threshold") compare_command.options.threshold = number<double>(arg, input, 0);
        else if (arg == "--tolerance-mean") compare_command.options.tolerance_mean = number<double>(arg, input, 0);
        else if (arg == "--tolerance-bad") compare_command.options.tolerance_bad = number<double>(arg, input, 0, 1);
        else if (arg == "--tolerance-psnr") compare_command.options.tolerance_psnr = number<double>(arg, input, 0);
        else if (arg == "--rect") {  // x0,y0,x1,y1: fractions of the frame
            std::array<double, 4> rect{};
            const std::string text = display(value);
            size_t at = 0;
            bool ok = true;
            for (size_t k = 0; k < 4 && ok; ++k) {
                const size_t end = text.find(',', at);
                if ((end == std::string::npos) != (k == 3)) ok = false;
                rect[k] = number<double>(arg, input.substr(at, end - at), 0, 1);
                at = end == std::string::npos ? text.size() : end + 1;
            }
            if (!ok || rect[0] > rect[2] || rect[1] > rect[3]) {
                std::print(stderr, "--rect takes x0,y0,x1,y1 as fractions from 0 to 1 (got {})\n{}", text, kUsage);
                return 2;
            }
            compare_command.options.mask_rects.push_back(rect);
        } else {
            std::print(stderr, "unknown option {}\n{}", arg, kUsage);
            return 2;
        }
    }
    if (render_twice) {  // the old experiment: 60 Hz, the extra pass drawing the state again
        run_options.frame_rate = 60;
        run_options.frame_interpolation = false;
    }
    if (run_options.present_interval && !run_options.frame_rate_at.empty()) {
        std::print(stderr, "--present-interval does not go with --frame-rate-at\n");
        return 2;
    }
    if (run_options.present_interval && run_options.frame_rate > kFrameRateBase) {  // every pass flips at interval 1 of the hz clock: a forced interval has no meaning
        std::print(stderr, "--present-interval does not go with --frame-rate above 30 (every pass flips at interval 1 of the {} Hz clock){}\n{}", run_options.frame_rate, render_twice ? " or --render-twice" : "", kUsage);
        return 2;
    }
    const bool inspect_shader_mode = command == "inspect" && !inspect_shader.empty();
    if (command == "crash-test" && !crash_child_mode.empty()) {  // the child of the crash ring's self-test: it dies by design
        if (positional.size() != 1) return 2;
        crash_ring_child(crash_child_mode, utf8_path(positional[0]));
    }
    if (command == "stop-test" && !crash_child_mode.empty()) {  // the child of the stop recovery's self-test (cpu/report_watchdog.h): it stops in a way that breaks the report
        if (positional.size() != 1) return 2;
        stop_test_child(crash_child_mode, utf8_path(positional[0]));
    }
    if ((command == "inspect" && !inspect_shader_mode) != (positional.size() == 2) || (command != "inspect" && !positional.empty()) || (inspect_shader_mode && !positional.empty())) {
        std::print(stderr, "{}{}", command == "inspect" ? "inspect needs <module> and <offset-hex | symbol>, or --shader <hash>\n" : "unexpected argument\n", kUsage);
        return 2;
    }
    if (command == "movie" && movie_path.empty()) {
        std::print(stderr, "movie needs --probe <path inside the RomFS>, for example movie/opening.webm\n");
        return 2;
    }
    if (command == "shader") {
        const auto& s = shader_options;
        const int modes = (s.prepare || s.translate) + s.census + s.check_alu + s.check_flow + s.check_mem + s.check_tex + s.check_enc + s.survey + s.usage;
        if (modes != 1) {
            std::print(stderr, "Choose one shader mode. --prepare and --translate may be combined.\n{}", kUsage);
            return 2;
        }
    }
    if (command == "compare" && !compare_command.selftest && !compare_command.catalogue && (compare_command.reference.empty() || compare_command.candidate.empty())) {
        std::print(stderr, "compare needs --reference and --candidate, --catalogue or --selftest\n{}", kUsage);
        return 2;
    }
    if (shader_options.prepare && (!shader_options.only.empty() || shader_options.salt)) {
        std::print(stderr, "--prepare needs a complete, unsalted shader set\n");
        return 2;
    }
    if (shader_options.create && !shader_options.translate) {
        std::print(stderr, "--create goes with shader --translate\n{}", kUsage);
        return 2;
    }
    if (command == "cpu" && !cpu_options.smoke && !cpu_options.unicorn && !cpu_options.unicorn_functions) {
        std::print(stderr, "cpu needs a mode: --smoke, --unicorn or --unicorn-functions\n{}", kUsage);
        return 2;
    }
    if ((command == "run" && !run_options.headless) || (command == "boot" && !boot_options.plan)) {
        std::print(stderr, "{}\n{}", command == "run" ? "run needs --headless" : "boot needs --plan", kUsage);
        return 2;
    }
    if (paths.keys.empty()) paths.keys = paths.game / "Keys";

    JsonWriter result;
    result.begin_object().field("command", command);
    int code = 0;
    try {
        if (!mod_settings.empty()) {
            if (command != "run" && command != "recompile") fail("--mod-settings is for run or recompile");
            Settings settings;
            std::vector<SettingsNote> notes;
            if (!fs::is_regular_file(mod_settings) || !settings_load(mod_settings, 0, settings, notes))
                fail("Could not load mod list from {}", display(mod_settings));
            for (const auto& mod : settings.mods) {
                if (command == "recompile") {
                    if (mod.enabled || !enabled_only) generate_settings.mods.push_back(utf8_path(mod.folder));
                } else if (mod.enabled) run_options.mods.push_back(mod.folder);
            }
        }
        for (const std::string_view reader : {"census", "decode-check", "recompile", "run", "boot", "inspect", "shader", "movie"})  // the commands that read the extracted game
            if (command == reader) require_whole_extraction(paths);
        if (command == "selftest") code = command_selftest(result);
        else if (command == "verify") code = command_verify(paths, result);
        else if (command == "extract") code = command_extract(paths, result);
        else if (command == "census") code = command_census(paths, result);
        else if (command == "decode-check") code = command_decode_check(paths, result);
        else if (command == "recompile") code = command_recompile(paths, stage, only_module, result, generate_settings);
        else if (command == "cpu") code = command_cpu(paths, cpu_options, result);
        else if (command == "run") code = command_run(paths, run_options, result);
        else if (command == "boot") code = command_boot(paths, boot_options, result);
        else if (command == "inspect") code = inspect_shader_mode ? command_inspect_shader(paths, inspect_shader, result) : command_inspect(paths, positional[0], positional[1], window, result);
        else if (command == "shader") code = command_shader(paths, shader_options, result);
        else if (command == "compare") code = command_compare(paths, compare_command, result);
        else if (command == "frame") code = command_frame(paths, capture_tool, result);
        else if (command == "perf") code = command_perf(paths, capture_tool, result);
        else if (command == "movie") code = command_movie(paths, movie_path, shader_options.threads, result);
        else if (command == "crash-report") {
            code = crash_ring_read(crash_file.empty() ? paths.local / "reports" / "crash-forensics.bin" : crash_file, result) ? 0 : 1;
            result.field("ok", code == 0);
        }
        else {
            std::print(stderr, "unknown command {}\n{}", command, kUsage);
            return 2;
        }
    } catch (const Failure& f) {
        // Start a fresh result: the partial one may be mid-object.
        result = JsonWriter();
        result.begin_object().field("command", command).field("ok", false).field("error", f.what());
        std::println(stderr, "error: {}", f.what());
        code = 1;
    } catch (const std::exception& e) {
        result = JsonWriter();
        result.begin_object().field("command", command).field("ok", false).field("error", std::string("internal error: ") + e.what());
        std::println(stderr, "internal error: {}", e.what());
        code = 3;
    }
    result.end_object();
    std::print("{}", result.text());
    try {
        write_text(paths.local / "reports" / (command + ".json"), result.text());
    } catch (const std::exception&) {
        // The report on stdout is authoritative; a missing copy is not an error.
    }
    return code;
} catch (const InvalidValue& error) {
    std::println(stderr, "Invalid value for {}", error.what());
    return 2;
} catch (const std::exception& error) {  // before the command ran (reading the options): a command's own errors are caught above
    std::println(stderr, "internal error: {}", error.what());
    return 3;
}
