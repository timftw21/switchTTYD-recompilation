# knowledge/

Facts about the supported build (Paper Mario: The Thousand-Year Door 1.0.1),
read from the verified NSPs. `ttyd-tool extract` and `ttyd-tool census`
regenerate every file here except this README; do not edit them by hand. The
output is deterministic, so a diff shows exactly what changed.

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
