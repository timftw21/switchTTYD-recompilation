#pragma once
// The command encoding (DESIGN.txt sections 4 and 8): what nvnCommandBuffer* functions write into the command memory the game gave
// the command buffer, and how a queue's submit reads it back.
//
// The console's driver writes the GPU's own method stream (a draw is four 32-bit words, sdk 0x46d8a0). This back end writes a compact
// stream of its own into the same memory, so what the game sees of the command memory (nvnCommandBufferGetCommandMemoryUsed and Free,
// the out-of-memory callbacks) is real for this encoding. The encoding differs from the Maxwell stream in size: most commands are
// 2 to 6 words here against 2 to 8 there, so a frame uses a similar but not equal amount of command memory.
//
//   command  u32 header = (words << 12) | opcode; words counts the header and the arguments, opcode < 4096
//            then the arguments as u32 words: a 64-bit value takes two (low word first), a float is its bits, and a pointer argument
//            the data points at is copied in after the other arguments (the game may reuse its memory once the call returns)
//   chunk    a chunk of command memory ends with kOpJump (the address of the next chunk, 3 words) when the callback gave another, and
//            a recording ends with kOpEnd (1 word)
//   handle   NVNcommandHandle = (first chunk's words << 48) | the address of the first command | 1 (the driver's own handle has this
//            shape: bit 0 set, the length above bit 48, the address between; sdk 0x45c110)
//
// The opcodes are the index of the function in nvn_commands.cpp's table; kOpJump and kOpEnd are the last two.

#include "common/bytes.h"

namespace ttyd {

inline constexpr u32 kOpMax = 4096;
inline constexpr u32 kOpJump = kOpMax - 2, kOpEnd = kOpMax - 1;
constexpr u32 command_header(u32 words, u32 opcode) { return (words << 12) | opcode; }
constexpr u32 command_words(u32 header) { return header >> 12; }
constexpr u32 command_opcode(u32 header) { return header & 0xFFF; }

}  // namespace ttyd
