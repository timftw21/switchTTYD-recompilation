#pragma once
// The encoding audit of the shader translator (ttyd-tool shader --check-enc; see shader_check_enc.cpp): instruction words built from envytools' bit positions by an encoder of
// its own, compared on the GPU with models written from the instruction's intent, plus the checks that need no GPU (the decoder's opcode patterns against envytools', words the
// translator must decline, a pixel stage's outputs and sample modes). Nothing here reads the game's shaders.

#include "common/json.h"
#include "graphics/shader_census.h"
#include "graphics/shader_check_gpu.h"

namespace ttyd {

// Runs every check on `gpu` (the filter is options.only: a substring of a family name such as "FADD" or "HSETP2.reg", "opcodes", "declines", "pixel", "barrier", or "barrier:<text>" for the barrier
// programs whose name contains the text) and writes the object "check_enc" into `result`. Returns the
// number of failures: mismatching cases, modules the translator declined or the driver refused where the intent has them translate, opcode patterns that disagree, words accepted
// that must be declined, and workgroups of the barrier programs that came out wrong. A hang of the barrier programs is a device loss, which stops the process (CheckGpu waits
// without a limit): the program in flight is the last "check-enc: barrier" line on stderr.
u64 shader_check_enc(CheckGpu& gpu, const ShaderOptions& options, JsonWriter& result);

// The tool command: makes its own CheckGpu, runs shader_check_enc and reports.
int command_shader_check_enc(const InstallPaths& paths, const ShaderOptions& options, JsonWriter& result);

}  // namespace ttyd
