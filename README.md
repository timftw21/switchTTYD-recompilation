<p align="center">
  <img src="resources/ttyd.png" alt="Paper Mache project icon, a faceted crystal star in the colors of the Crystal Stars" width="128">
</p>

<h1 align="center">Paper Mache</h1>

<p align="center">
  <strong>An unofficial Paper Mario: The Thousand-Year Door recompilation</strong>
</p>

<p align="center">
  <em>From the creator of the <a href="https://github.com/timftw21/burnout2-recompilation">Burnout 2</a>, <a href="https://github.com/timftw21/scoobymm-recompilation">Scooby-Doo! Mystery Mayhem</a> and <a href="https://github.com/timftw21/smbd-recompilation">Super Monkey Ball Deluxe</a> recompilations.</em>
</p>

Paper Mache is an unofficial native version of the Nintendo Switch game *Paper Mario: The Thousand-Year Door* for Windows x64. It aims for accurate gameplay and the original presentation, with optional enhancements. This fan project is independent of Nintendo and Intelligent Systems.

**There are no game downloads.** You build the game yourself from your own copy of the game, its 1.0.1 update and your console's keys. [Paper Mache Setup](https://github.com/timftw21/switchTTYD-recompilation/releases) installs the build tools and gets the source code. Releases contain no game files, keys or compiled game code. See [Legal](#legal).

**Early development.** The game starts, plays its opening and has been played through Chapter 1 into Chapter 2. Most of the game has not been tested yet, so expect bugs, slowdowns and stops.

**[Download Paper Mache Setup 0.5.0 for Windows x64](https://github.com/timftw21/switchTTYD-recompilation/releases/download/v0.5.0/PaperMacheSetup.exe)** · [Build instructions](#building-the-game-windows-x64) · [Updating an existing installation](#updating-an-existing-installation)

## What's new in 0.5.0

- **Saves.** A save is no longer lost when another program has the save folder open. If a save still cannot be written, the game tells you. Closing the window now lets a running save finish.
- **Sound.** Stereo speakers and headphones now play at full volume. They were about 11 dB too quiet before, so check your volume before you play.
- **Controller rumble.** Rumble now suits the motors in Xbox and other conventional controllers, and strong hits are softer. Switch controllers work as before.
- **Higher frame rates.** The game no longer runs too fast at some display rates, such as 70 Hz. Cameras and models move together, and pipe transitions, landing dust and Flurrie's paper animation are smoother. The sky no longer flashes when Mario enters certain background pipes.
- **Ultrawide.** The title screen's scenery, pipe transitions and Flurrie's wall effect now fill a 21:9 display.
- **Graphics.** Fixed ambient occlusion and the detail of particles seen up close.
- **Performance.** Game updates now overlap with rendering work, and the busiest thread does less for each frame. The game's code also compiles faster during installation.

These fixes include the results of a [second correctness audit](knowledge/source-correctness-audit-2026-12-22.md) of all the source code.

See the [release notes](https://github.com/timftw21/switchTTYD-recompilation/releases/tag/v0.5.0) or [update your existing installation](#updating-an-existing-installation).

## AI disclosure

OpenAI Codex and Anthropic Claude have assisted with development and research. Changes are checked using native diagnostics, CPU checks against the Unicorn reference emulator, scripted gameplay, and frame and performance captures. Those checks establish specific results, rather than complete game compatibility.

## Legal

This section describes the project's policy. It is not legal advice, and you are responsible for following the laws where you live.

- **Not affiliated with Nintendo.** This is an unofficial fan project, not affiliated with, endorsed or sponsored by Nintendo Co., Ltd. or Intelligent Systems Co., Ltd. *Nintendo*, *Nintendo Switch* and *Paper Mario* are trademarks of Nintendo. Their names appear here only to identify the game this project works with. *Paper Mache* is this project's own name, a pun on papier-mâché, and not a Nintendo product. The project icon is original artwork.
- **No game content in this repository.** It holds original source code, third-party libraries under their own licenses, and factual records about the supported game version, used to verify your files and work with them. These records are file names, sizes, hashes, addresses and instruction statistics. The repository contains no game code, graphics, sound, text, movies, shaders, keys or system firmware.
- **You need your own copy.** You must own the game, which is sold on [Nintendo's official page](https://www.nintendo.com/us/store/products/paper-mario-the-thousand-year-door-switch/), and dump it, its update and your keys from your own Nintendo Switch. Everything made from your copy, including the unpacked files in the `data\local` folder and the compiled game in the `build` folder, stays on your machine.
- **Nothing made from the game is shared.** A build contains code translated from the game, so this project never distributes builds, and you should not share yours. Do not share your `data\local` or `build` folders, your NSPs or your keys either.
- **No piracy.** Issues and pull requests that ask for, include or link to game files, keys, firmware or builds will be closed. This project does not help anyone obtain the game in any way other than buying it.
- **Rights holders:** if you have a concern about this repository, please open an issue or contact the owner through GitHub, and it will be addressed promptly.

## Screenshots

| Title Screen | Battle |
| :---: | :---: |
| [<img src="resources/screenshots/title.jpg" alt="The title screen, with Mario, Goombella, Koops, Bowser, Peach and Kammy Koopa" width="400">](resources/screenshots/title.jpg) | [<img src="resources/screenshots/battle.jpg" alt="Mario and Koops facing two Spiky Goombas on the battle stage" width="400">](resources/screenshots/battle.jpg) |
| **Rogueport** | **Boggly Woods** |
| [<img src="resources/screenshots/rogueport.jpg" alt="Mario and Goombella in Rogueport's town square" width="400">](resources/screenshots/rogueport.jpg) | [<img src="resources/screenshots/boggly-woods.jpg" alt="Mario and Koops in Boggly Woods" width="400">](resources/screenshots/boggly-woods.jpg) |

## Current status

### Known issues

- Timing issues at higher frame rates.
- Ultrawide rendering issues during battles and certain other scenes.
- High frame rates may not hold steady in busy scenes. Selecting a frame rate does not guarantee the hardware can reach it.
- Bugs and stops in parts of the game that have not been played yet.

### What works

- Startup, the logos, the title screen, file select and new games.
- The opening movie with its sound.
- The prologue in Rogueport, Chapter 1 and the start of Chapter 2.
- All 10,675 of the game's shaders. Install translates them to Vulkan ahead of time and prepares them for your graphics card.
- Keyboard and controller input with rebinding, controller rumble, docked and handheld modes, and the game's languages.
- Saving and loading. An interrupted save never leaves a half-written file.
- Enhancements: higher frame rates with interpolated frames, 1080p and 1440p presets or 1×–4× internal resolution, up to 16× anisotropic filtering, SMAA anti-aliasing, faster text, faster loading, and an early 21:9 ultrawide mode.
- Frame captures and performance captures for bug reports.

### What still needs work

- Testing the rest of the game.
- Visual and audio comparisons against the Switch release.
- Performance at high frame rates, toward the 360 fps benchmark target.
- Linux x86-64. Windows comes first; macOS is undecided.

## Building the game (Windows x64)

### What you need

- **Your own copy of the game,** dumped from a Nintendo Switch you own:
  - the base game, *Paper Mario: The Thousand-Year Door* (title ID `0100ECD018EBE000`), as an NSP;
  - its version 1.0.1 update, as an NSP;
  - `prod.keys` and `title.keys` from the same console, dumped after it has installed update 1.0.1.

  Other versions are refused. Every file is checked against [the supported-target record](knowledge/supported_target.json).
- Windows 11 x64.
- Visual Studio 2026 C++ build tools and the Windows SDK.
- Clang/LLVM 23 or newer, including `clang-cl` and LLD.
- CMake 3.30 or newer, and Ninja. Visual Studio's CMake tools include both.
- The Vulkan SDK 1.4 or newer, with `VULKAN_SDK` set. Its installer sets it.
- Git.
- A graphics card and driver with Vulkan 1.3 and shader objects (`VK_EXT_shader_object`), for example a recent NVIDIA GeForce. If something is missing, the game names it.
- About 20 GB of free disk space, your NSPs included.

**Paper Mache Setup can install the tools for you.** `PaperMacheSetup.exe`, from the [Releases page](https://github.com/timftw21/switchTTYD-recompilation/releases), checks your PC: Windows, the processor, the graphics driver and disk space. Then it installs whatever is missing from the list above: the Visual Studio 2026 C++ tools (with the Windows SDK, CMake and Ninja), Clang/LLVM, the Vulkan SDK and Git. It can also get the source code for you.

- Each tool is downloaded from its publisher and checked before it runs, against a pinned SHA-256, or against Microsoft's signature for Visual Studio.
- One administrator prompt covers every install.
- Setup contains no game code and downloads no game files.
- Setup is not code-signed, so Windows may warn about an unknown publisher.

### Steps

Run Paper Mache Setup and choose **Install**. It gets the source code into `C:\switchTTYD-recompilation` unless you choose another folder, and then you can go straight to step 1. Or install the tools yourself, clone the repository, and run these from its folder in PowerShell:

```powershell
git clone https://github.com/timftw21/switchTTYD-recompilation.git
cd switchTTYD-recompilation
```

1. Put both NSPs in the `Paper Mario The Thousand Year Door` folder.
2. Put `prod.keys` and `title.keys` in the `Keys` folder inside it.
3. Run `.\Install.cmd`.
4. Double-click `build\release\ttyd.exe` or run `.\Play.cmd` to start the game.

Install.cmd does the following:

1. Builds the tools.
2. Checks every file against Nintendo's own hashes.
3. Unpacks the game into the `data\local` folder.
4. Translates the game's code to C++ and compiles it.
5. Translates the game's shaders and prepares them for your graphics card.

The compile is the longest step. Your NSPs and keys are never modified. If something is wrong, Install.cmd stops and says what, for example a damaged file or a missing key. A later graphics driver update rebuilds the prepared shaders the next time the game starts.

### Updating an existing installation

1. Close the game and back up `data\user`, which holds your saves and settings.
2. Run [Paper Mache Setup](https://github.com/timftw21/switchTTYD-recompilation/releases/latest), select your existing source folder and choose **Update**. If you manage the source yourself, run `git pull --ff-only` in that folder.
3. Run `.\Install.cmd` again to rebuild the game, then start it with `.\Play.cmd`. The rebuild keeps your saves and settings.

## Game settings

Press **F1**, or the **Home** button on a controller, to open settings. Preferences save automatically to `data\user\settings.json`.

- **Game Files** lets you select your NSP and key folders and import a Switch save.
- **Display:** fullscreen, vertical sync, window size, scaling and filtering.
- **Console:** docked or handheld mode, and the game's language.
- **Audio:** volume, mute, mute on focus loss (silent while another window is in front) and the output device.
- **Controls:** rebind keys, controller buttons and stick directions.
- **Enhancements:** off by default, and all of them stay off while **Original** is on. You can change the frame rate and resolution while playing.
  - **Frame rate:** 60, 120, 144, 165 or 240 Hz, or Match display. The game still runs 30 steps a second, and the frames between steps are interpolated.
  - **Resolution:** At 16:9, **1×** gives 1920×1080 in Docked mode or 1280×720 in Handheld mode. Handheld also offers **1080p**, and both modes offer **1440p**. The 2×, 3× and 4× options multiply the native resolution for the selected mode.
  - **Anisotropic filtering:** 2× to 16×.
  - **Anti-aliasing:** off, the game's own FXAA, or SMAA Low, Medium, High or Ultra in its place, applied at once. The HUD is drawn after it and stays sharp.
  - **Aspect ratio** switches to 21:9 ultrawide (2560×1080 docked) immediately. You see more of the world on both sides. Menus and the status bar stay centred, button hints stay near the edges and speech balloons follow the characters. Cutscene bars, curtain wipes and pipe transitions span the full screen. Splash screens extend the background behind each logo. Movies keep the entire 16:9 picture and fill the sides with a softly blurred reflection of the edges.
  - **Text speed:** fast, faster or instant.
  - **Faster loading** uses native decompression, overlaps graphics uploads with room setup, and shortens the hold after a room is ready. Enable it and restart to apply.
- **Mods** lets you add folders, enable packages and choose their [load order](#mods).
- **Advanced:** an on-screen statistics overlay, diagnostics and restoring every default.

**Restart game** stays beside the title on every settings tab. It changes to **Restart to apply** when a setting needs a restart. Selecting it shows which changes are pending and asks for confirmation.

One behaviour differs from the Switch version and has no setting: the opening movie that plays after a new file on a fresh save shows the game's own skip prompt at the bottom right and ends when you press **+** (Enter, M or Start), where the Switch version offers no way to skip it.

## Import a Switch save

1. Extract your Switch save backup if it is zipped. Find the folder containing `cf.bin` and numbered files such as `data00_0.bin`.
2. Press **F1** or **Home**, open **Game Files** and choose **Import Switch save**. Select that folder.
3. Check the folder and file count, then choose **Import & restart**. This replaces all local slots. Save any progress you want to keep before importing.

The game backs up existing saves in a new folder under `data\user\save-backups` and leaves the selected source files untouched. To restore a backup, import its dated folder the same way.

## Mods

Use extracted **Switch 1.0.1** mods from authors you trust. Back up `data\user\save` before playing. Mods use the same save files as the original game.

1. Unpack each mod in its own folder. Keep the package structure intact.
2. Open **F1 → Mods → Add mod folder** and select the package. For NG+, select the outer folder containing `v1.0.1` so the game finds the files, cheats and patches together.
3. Press the mod's button to switch it **On** or **Off**. Use the up and down arrows beside it to change its position, then select **Restart to apply**. The **Original** switch controls enhancements separately.

If a mod needs new native code, the restart confirmation tells you. The game closes and a progress window shows the current step and elapsed time. Closing that window leaves the build running. The game reopens automatically when the build finishes, which can take a few minutes. File-only mods and code patches already in the build use a normal restart. If compilation fails, check `data\local\reports\mod-build.log` and disable the affected mod or retry from Settings.

Enabled mods load from top to bottom, starting at 1. If two packages supply the same RomFS file, the lower one wins. The **×** button removes a mod from the list and leaves its folder on disk. To recover from a bad mod, launch `build\release\ttyd.exe --no-mods` and remove the package in Settings.

The loader supports new and replacement files under `romfs`, main-module IPS and IPS32 patches named for the supported build ID, and static main-memory writes from the matching cheat text file. The loader follows the package's Ryujinx `enabled.txt` when present. Otherwise, it enables the package's cheats together. Overlapping writes or competing versions of the same function cannot be combined. A code patch must branch to the start of a function: detours that return into the middle of one are rejected when the mod is built. Runtime cheat programs and replacement shader programs are unsupported.

For exlaunch mods, select the extracted folder containing `0100ECD018EBE000` or its `exefs` folder. During recompilation the tool follows the module's startup code to find inline, replacement and trampoline hooks on the main game module. It translates the callbacks and their dependencies ahead of time. Keep a separate backup of your save.

One executable module (`subsdk0` through `subsdk9`) can be built at a time. Compatibility depends on the exlaunch and compiler versions. The tool needs to resolve the hook sites and callbacks statically. Installers that choose hooks at runtime, patch instructions directly or require unavailable Switch services are unsupported. Check `data\local\reports\mod-build.log` for discovery results and errors.

Code is translated ahead of time. The original game files remain unchanged. [Build Mods.cmd](Build%20Mods.cmd) is optional and prepares all listed packages, including disabled ones. For a headless run, use `ttyd-tool run --headless --mod <folder>` or `--mod-settings <settings.json>`. To prepare variants manually, run `ttyd-tool recompile --stage all --mod <folder>` once with a separate `--mod` for each package, then rebuild.

## Controls

Controllers use the Switch's button positions: the right face button is **A** and the bottom one is **B**.

| Switch | Keyboard |
| --- | --- |
| Left stick | W / A / S / D |
| Right stick | I / J / K / L |
| A / B / X / Y | F / G / R / T |
| L / R | Q / E |
| ZL / ZR | 1 / 3 |
| + / − | Enter or M / Backspace or N |
| D-pad | Arrow keys |
| Stick buttons | Z / X |
| Open settings | F1 |
| Capture a frame | F9 (Shift+F9 also records what each draw changed) |
| Record performance | F10 (press again to stop early) |

Change bindings in **Controls**.

## Saves and bug reports

Game saves are in the `data\user\save` folder and settings in `data\user\settings.json`. **Back up the whole `data\user` folder.**

F9 and F10 each write a folder inside `data\local\debug` with a `summary.txt`. To report a rendering bug, point the mouse at the wrong pixel and press F9. To report a slowdown, press F10 while it happens. Then attach the folder's `summary.txt` to your issue. The captures can contain pieces of the game's data, so never attach anything else from them.

Started from Explorer or a shortcut, `ttyd.exe` opens no terminal window and writes its log to `data\local\reports\ttyd-stderr.txt`. Started from a terminal, it prints the log there as before.

## Development and credits

The game's code is translated ahead of time into native C++23 and compiled with Clang. There is no CPU emulator or interpreter at run time. Nintendo SDK and system calls are bound to native implementations. The NVN graphics API runs on Vulkan 1.3, with the game's Maxwell shaders translated to SPIR-V ahead of time.

- SDL3: the window, controllers and audio output.
- Dear ImGui: the settings.
- Vulkan, volk, the Vulkan Memory Allocator and the SPIR-V headers: rendering.
- FFmpeg (an LGPL build): the game's movies.
- zstd and stb_image: compressed game assets and images.
- LLVM: disassembly for offline analysis.
- Unicorn: the reference that the translated CPU code is checked against.
- SwitchBrew, Atmosphère's Mesosphere, envytools, Mesa's nouveau compiler and Ryujinx: public documentation of the Switch's system and of the Maxwell instruction set, used as research references.

Paper Mache Setup is not part of a normal build. Build it with `cmake --build --preset windows-release --target ttyd-setup` (after `.\Build.cmd` has configured the build), which writes `build\release\PaperMacheSetup.exe`. Besides its window, it has these commands:

- `--check` prints what is installed as JSON.
- `--install [--only vs,llvm,vulkan,git] [--source <folder>] [--yes]` shows the plan and installs only with `--yes`.
- `--download-only <folder>` downloads and checks each pinned installer and installs nothing.
- `--selftest` runs its own checks.

Its pinned versions and how to move them are in `src/setup/prerequisites.cpp`.

See [DESIGN.txt](DESIGN.txt), the [research notes](knowledge/) and [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) for the requirements, evidence and dependency notices. NSPs, keys, extracted game files, generated game sources, saves and local diagnostics are intentionally excluded from this repository.

## License

This project's source code is licensed under the [GNU General Public License](LICENSE), version 3 or (at your option) any later version (GPL-3.0-or-later). Third-party components keep their own licenses, listed in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt). The license does not cover Paper Mario: The Thousand-Year Door itself or any of its game files, which remain the property of Nintendo and are not distributed here.
