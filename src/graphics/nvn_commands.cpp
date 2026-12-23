// NVN command buffers: recording into the game's command memory in our own encoding (nvn_commands.h), and the walk a queue's submit makes
// over what was recorded.
//
// The game gives a command buffer memory in two kinds (the driver's own, sdk 0x444160 and 0x444340):
//   command memory  a range of a CPU-visible pool (AddCommandMemory(pool, offset, size)); the commands go here
//   control memory  plain memory (AddControlMemory(memory, size)); the driver keeps its bookkeeping here. Ours is one 16-byte record per
//                   chunk of command memory (the chunk's address and size), so the control memory the game sees consumed is real too
// When a command does not fit, the driver calls the game's callback (set with SetMemoryCallback) with event 0 (out of command memory)
// and a minimum of at least 512 bytes, or event 1 (out of control memory) and 256 bytes, and goes on once the game added memory
// (sdk 0x444774, 0x4444f0); a callback that adds too little, or none set, is fatal there. The same here, with nvn_unsupported as the end.
// The last 16 bytes of every chunk are kept for the jump to the next one.
//
// Recording is hot (thousands of calls per frame): no allocation, no logging and no lock. A command buffer is used by one thread at a time.

#include <algorithm>
#include <cstring>
#include <map>

#include "graphics/capture.h"
#include "graphics/nvn_commands.h"
#include "graphics/nvn_internal.h"
#include "graphics/nvn_objects.h"
#include "graphics/vk_queue.h"

namespace ttyd {

namespace {

constexpr u64 kJumpReserveBytes = 16;
constexpr u64 kControlRecordBytes = 16;
constexpr u64 kMinCommandMemoryEvent = 512, kMinControlMemoryEvent = 256;

// ---- the command table: name, opcode ------------------------------------------------------------------------------------------

struct CommandInfo {
    const char* name;
    std::string_view name_view;  // the same name, measured once when the command registers (the walk asks for it once per command)
    const char* spec;
};
std::vector<CommandInfo>& command_table() {
    static std::vector<CommandInfo> table;
    return table;
}

// ---- memory ----------------------------------------------------------------------------------------------------------------------

// Calls the game's callback so it adds memory. The caller checks that it added enough. The callback is guest code: it can leave anything in the registers a call does not keep (x0 to x18, v0 to v7,
// v16 to v31 and the upper halves of v8 to v15), and the NVN function that ran out of memory reads its arguments from them after this (record_command writes in a second pass). The driver moves its
// arguments out of the way before it calls (sdk 0x47ba50); here the registers are put back as they were.
void call_memory_callback(Context& c, NvnCommandBuffer& cmd, u32 event, u64 minimum) {
    if (!cmd.callback || !(event == 0 ? cmd.command_callback_enabled : cmd.control_callback_enabled))
        nvn_unsupported(c, "nvnCommandBuffer", event == 0 ? "out of command memory and no callback to add more" : "out of control memory and no callback to add more");
    u64 x[std::size(c.x)];
    V128 v[std::size(c.v)];
    std::memcpy(x, c.x, sizeof x);
    std::memcpy(v, c.v, sizeof v);
    guest_call(c, cmd.callback, {cmd.storage, event, minimum, cmd.callback_data});
    std::memcpy(c.x, x, sizeof x);
    std::memcpy(c.v, v, sizeof v);
}

// Makes room for `words` more 32-bit words in the command memory, calling the game's callback when the chunk is full.
void ensure_command_space(Context& c, NvnCommandBuffer& cmd, u32 words) {
    if (cmd.cursor + words <= cmd.soft_end) return;
    const u64 needed = u64{words} * 4;
    call_memory_callback(c, cmd, 0, std::max(needed + kJumpReserveBytes, kMinCommandMemoryEvent));
    if (cmd.cursor + words > cmd.soft_end) nvn_unsupported(c, "nvnCommandBuffer", "the memory callback did not add enough command memory");
}

}  // namespace

NvnCommandBuffer* nvn_command_buffer_at(u64 storage) { return nvn_object_at<NvnCommandBuffer>(storage); }

// The 32-bit header and arguments of a command are written by record_command (below); the opcode table is shared with the walk.
u32 nvn_command_register(const char* name, const char* spec) {
    command_table().push_back({name, std::string_view(name), spec});
    return static_cast<u32>(command_table().size() - 1);
}
const char* nvn_command_name(u32 opcode) {
    if (opcode == kOpJump) return "Jump";
    if (opcode == kOpEnd) return "End";
    return opcode < command_table().size() ? command_table()[opcode].name : "?";
}
std::string_view nvn_command_name_view(u32 opcode) {
    if (opcode == kOpJump) return "Jump";
    if (opcode == kOpEnd) return "End";
    return opcode < command_table().size() ? command_table()[opcode].name_view : "?";
}
u32 nvn_command_count() { return static_cast<u32>(command_table().size()); }

// Writes one command. `spec` says how the registers become the command's words:
//   i  a 32-bit integer (from x1, x2, ... in order)    q  a 64-bit integer or pointer, kept as a value    f  a float (from v0, v1, ...)
//   pN a pointer whose N words are copied in           nN the same when it may be null: a presence word, then N words (zeros when null)
//   aN an array of N-word elements, as many as the last i said
//   d  a block of bytes the pointer points at, as many as the last q said, rounded up to whole words with zeros (UpdateUniformBuffer's data)
//   T  the SetRenderTargets block (colour textures, their views, the depth texture and its view; see below)
//   S  the command buffer's copy row stride and image stride (nvnCommandBufferSetCopyRowStride and SetCopyImageStride), two words, no register
// Two passes over the spec: the first counts the words (so one check makes room), the second writes.
void record_command(Context& c, u32 opcode, const char* spec, u64 metadata, std::span<const std::byte> extra) {
    NvnCommandBuffer& cmd = *nvn_command_buffer_at(arg(c, 0));
    unsigned next_int = 1, next_fp = 0;
    const u32 extra_words = static_cast<u32>((extra.size() + sizeof(u32) - 1) / sizeof(u32));
    u32 total_words = 1 + (metadata ? 2 : 0) + extra_words, last_int = 0;
    u64 last_quad = 0;
    for (const char* s = spec; *s;) {
        const char kind = *s++;
        u32 n = 0;
        while (*s >= '0' && *s <= '9') n = n * 10 + static_cast<u32>(*s++ - '0');
        switch (kind) {
            case 'i': last_int = arg32(c, next_int++); total_words += 1; break;
            case 'q': last_quad = arg(c, next_int++); total_words += 2; break;
            case 'd': ++next_int; total_words += static_cast<u32>((last_quad + 3) / 4); break;
            case 'f': ++next_fp; total_words += 1; break;
            case 'p': ++next_int; total_words += n; break;
            case 'n': ++next_int; total_words += n + 1; break;
            case 'a': ++next_int; total_words += n * last_int; break;
            case 'T': last_int = arg32(c, next_int); total_words += 1 + last_int * (2 + 5) + 2 + 5; next_int += 5; break;  // count, then per target: texture, view; depth: texture, view
            case 'S': total_words += 2; break;  // takes no register: the copy strides the command buffer holds now
            default: break;
        }
    }
    ensure_command_space(c, cmd, total_words);
    u32* out = cmd.cursor;
    *out++ = command_header(total_words, opcode);
    next_int = 1;
    next_fp = 0;
    last_int = 0;
    last_quad = 0;
    auto copy_words = [&](u64 address, u32 words) {
        std::memcpy(out, reinterpret_cast<const void*>(address), u64{words} * 4);
        out += words;
    };
    auto copy_nullable = [&](u64 address, u32 words) {
        *out++ = address ? 1 : 0;
        if (address) copy_words(address, words);
        else {
            std::memset(out, 0, u64{words} * 4);
            out += words;
        }
    };
    for (const char* s = spec; *s;) {
        const char kind = *s++;
        u32 n = 0;
        while (*s >= '0' && *s <= '9') n = n * 10 + static_cast<u32>(*s++ - '0');
        switch (kind) {
            case 'i': last_int = arg32(c, next_int++); *out++ = last_int; break;
            case 'q': { const u64 v = arg(c, next_int++); last_quad = v; *out++ = static_cast<u32>(v); *out++ = static_cast<u32>(v >> 32); break; }
            case 'd': {
                const u32 words = static_cast<u32>((last_quad + 3) / 4);
                const u64 address = arg(c, next_int++);
                if (words) {
                    out[words - 1] = 0;  // the bytes past the data's end in the last word
                    std::memcpy(out, reinterpret_cast<const void*>(address), last_quad);
                }
                out += words;
                break;
            }
            case 'f': *out++ = static_cast<u32>(c.v[next_fp++][0]); break;
            case 'p': copy_words(arg(c, next_int++), n); break;
            case 'n': copy_nullable(arg(c, next_int++), n); break;
            case 'a': copy_words(arg(c, next_int++), n * last_int); break;
            case 'T': {
                // SetRenderTargets(count, textures**, views**, depth, depthView): the texture pointers are kept as values, a view is 4 words
                // (its 16 bytes of state); views may be null as a whole or one by one.
                const u32 count = arg32(c, next_int++);
                const u64* textures = arg_ptr<const u64>(c, next_int++);
                const u64* views = arg_ptr<const u64>(c, next_int++);
                const u64 depth = arg(c, next_int++), depth_view = arg(c, next_int++);
                *out++ = count;
                for (u32 i = 0; i < count; ++i) {
                    *out++ = static_cast<u32>(textures[i]);
                    *out++ = static_cast<u32>(textures[i] >> 32);
                    copy_nullable(views ? views[i] : 0, 4);
                }
                *out++ = static_cast<u32>(depth);
                *out++ = static_cast<u32>(depth >> 32);
                copy_nullable(depth_view, 4);
                break;
            }
            case 'S': *out++ = cmd.copy_row_stride; *out++ = cmd.copy_image_stride; break;  // the strides are the command buffer's state when the copy is recorded
            default: break;
        }
    }
    // Keep the optional producer identity with the recorded bind through queue submission,
    // nested command buffers and command copies. The header includes these two words.
    if (metadata) {
        *out++ = static_cast<u32>(metadata);
        *out++ = static_cast<u32>(metadata >> 32);
    }
    if (!extra.empty()) {
        if (extra.size() % sizeof(u32)) out[extra_words - 1] = 0;
        std::memcpy(out, extra.data(), extra.size_bytes());
        out += extra_words;
    }
    cmd.cursor = out;
    ++cmd.commands_recorded;
}


}  // namespace ttyd

using namespace ttyd;

// bool nvnCommandBufferInitialize(NVNcommandBuffer*, NVNdevice*)
NVN_FN(CommandBufferInitialize) {
    const u64 storage = arg(c, 0);
    auto* cmd = new NvnCommandBuffer();
    cmd->device = arg(c, 1);
    nvn_register_object(*cmd, storage);
    std::memset(reinterpret_cast<void*>(storage), 0, 16);
    nvn_set_object(storage, cmd);
    set_result(c, 1);
}

NVN_FN(CommandBufferFinalize) {
    const u64 storage = arg(c, 0);
    NvnCommandBuffer* cmd = nvn_command_buffer_at(storage);
    nvn_unregister_object(*cmd);
    nvn_set_object<NvnCommandBuffer>(storage, nullptr);
    delete cmd;
}

// Makes sure control memory has room for one 16-byte record, asking the game's callback for more when it has not (sdk 0x444388).
static void ensure_control_space(Context& c, NvnCommandBuffer& cmd, const char* function) {
    if (cmd.control_cursor + kControlRecordBytes <= cmd.control_end) return;
    call_memory_callback(c, cmd, 1, kMinControlMemoryEvent);
    if (cmd.control_cursor + kControlRecordBytes > cmd.control_end) nvn_unsupported(c, function, "no control memory for a record");
}

// Notes the commands written since the last boundary (a range of the current chunk) in control memory: one record, the range's address and size.
static void write_control_record(NvnCommandBuffer& cmd) {
    const u64 begin = reinterpret_cast<u64>(cmd.registered), size = reinterpret_cast<u64>(cmd.cursor) - begin;
    std::memcpy(cmd.control_cursor, &begin, 8);
    std::memcpy(cmd.control_cursor + 8, &size, 8);
    cmd.control_cursor += kControlRecordBytes;
}

// void nvnCommandBufferAddCommandMemory(NVNcommandBuffer*, const NVNmemoryPool*, ptrdiff_t offset, size_t size)
// The new chunk follows the current one. Commands written to the current chunk since its last boundary are noted in control memory (the driver
// does the same, sdk 0x444190: with nothing written it adds no note). In a recording the chunk always ends with a jump to the new one, also when
// nothing was written since the boundary: the handle names the place the recording began at, and a jump before it may lead here (the driver's handle
// names its list of notes instead, so an empty start needs nothing there). The bytes kept at the chunk's end always hold the jump.
NVN_FN(CommandBufferAddCommandMemory) {
    NvnCommandBuffer& cmd = *nvn_command_buffer_at(arg(c, 0));
    const NvnPool* pool = nvn_object_at<NvnPool>(arg(c, 1));
    const u64 offset = arg(c, 2), size = arg(c, 3);
    if (!pool->cpu_visible || pool->virtual_pool || offset + size > pool->size || size < 2 * kJumpReserveBytes || ((pool->memory + offset) & 3) != 0)
        nvn_unsupported(c, __func__, "command memory must be a 4-byte aligned range of a CPU-visible pool, at least 32 bytes");
    u32* begin = reinterpret_cast<u32*>(pool->memory + offset);
    const bool written = cmd.cursor && cmd.cursor != cmd.registered;
    if (written) ensure_control_space(c, cmd, __func__);
    if (cmd.recording) {
        cmd.cursor[0] = command_header(3, kOpJump);
        *reinterpret_cast<u64*>(cmd.cursor + 1) = reinterpret_cast<u64>(begin);
        cmd.cursor += 3;
        cmd.chunk_changed = true;
    }
    if (written) write_control_record(cmd);
    cmd.chunk_begin = cmd.cursor = cmd.registered = begin;
    cmd.hard_end = reinterpret_cast<u32*>(reinterpret_cast<u8*>(begin) + size);
    cmd.soft_end = reinterpret_cast<u32*>(reinterpret_cast<u8*>(cmd.hard_end) - kJumpReserveBytes);
}

// void nvnCommandBufferAddControlMemory(NVNcommandBuffer*, void* memory, size_t size)
NVN_FN(CommandBufferAddControlMemory) {
    NvnCommandBuffer& cmd = *nvn_command_buffer_at(arg(c, 0));
    u8* memory = arg_ptr<u8>(c, 1);
    const u64 size = arg(c, 2);
    if (size < 2 * kControlRecordBytes) nvn_unsupported(c, __func__, "control memory needs at least 32 bytes");
    cmd.control_begin = cmd.control_cursor = memory;  // Used, Free and Size are of the block given last (sdk 0x4443ec, 0x444460 to 0x444498)
    cmd.control_end = memory + size;
}

// void nvnCommandBufferBeginRecording(NVNcommandBuffer*): needs control memory for the recording's record and command memory to write in
NVN_FN(CommandBufferBeginRecording) {
    NvnCommandBuffer& cmd = *nvn_command_buffer_at(arg(c, 0));
    if (cmd.recording) nvn_unsupported(c, __func__, "a command buffer that is already recording");
    ensure_control_space(c, cmd, __func__);
    if (!cmd.cursor || cmd.cursor + 4 > cmd.soft_end) call_memory_callback(c, cmd, 0, kMinCommandMemoryEvent);
    if (!cmd.cursor) nvn_unsupported(c, __func__, "no command memory");
    cmd.recording = true;
    cmd.recording_start = cmd.registered = cmd.cursor;
    cmd.chunk_changed = false;
}

// NVNcommandHandle nvnCommandBufferEndRecording(NVNcommandBuffer*): the handle of what was recorded
NVN_FN(CommandBufferEndRecording) {
    NvnCommandBuffer& cmd = *nvn_command_buffer_at(arg(c, 0));
    if (!cmd.recording) nvn_unsupported(c, __func__, "a command buffer that is not recording");
    ensure_command_space(c, cmd, 1);
    *cmd.cursor++ = command_header(1, kOpEnd);
    ensure_control_space(c, cmd, __func__);
    write_control_record(cmd);
    cmd.registered = cmd.cursor;
    cmd.recording = false;
    // The handle names the first command; its length is the first chunk's part of the recording (as far as the field holds), the rest is followed by jumps.
    const u64 start = reinterpret_cast<u64>(cmd.recording_start);
    u64 first_chunk_words = cmd.chunk_changed ? 0xFFFF : static_cast<u64>(cmd.cursor - cmd.recording_start);
    first_chunk_words = std::min<u64>(first_chunk_words, 0xFFFF);
    set_result(c, (first_chunk_words << 48) | start | 1);
}

NVN_FN(CommandBufferIsRecording) { set_result(c, nvn_command_buffer_at(arg(c, 0))->recording ? 1 : 0); }

// The debug annotations (nvnCommandBufferInsertDebugMarker, PushDebugGroup and their Static, Dynamic and Pop forms) label a stream for the
// GPU debuggers (the driver writes the label into the stream, sdk 0x471770 and after). They change nothing a GPU draws or writes, and the
// strings they carry belong to the game, so they are not recorded. Each has a row in knowledge/platform-bindings.tsv.
NVN_FN(CommandBufferInsertDebugMarker) {}
NVN_FN(CommandBufferInsertDebugMarkerStatic) {}
NVN_FN(CommandBufferInsertDebugMarkerDynamic) {}
NVN_FN(CommandBufferPushDebugGroup) {}
NVN_FN(CommandBufferPushDebugGroupStatic) {}
NVN_FN(CommandBufferPushDebugGroupDynamic) {}
NVN_FN(CommandBufferPopDebugGroup) {}
NVN_FN(CommandBufferPopDebugGroupId) {}

// size_t counts of the current chunk, as the driver's are (sdk 0x444430 to 0x444490): used = written, free = to the hard end, size = whole
NVN_FN(CommandBufferGetCommandMemoryUsed) {
    const NvnCommandBuffer& cmd = *nvn_command_buffer_at(arg(c, 0));
    set_result(c, static_cast<u64>(reinterpret_cast<u8*>(cmd.cursor) - reinterpret_cast<u8*>(cmd.chunk_begin)));
}
NVN_FN(CommandBufferGetCommandMemoryFree) {
    const NvnCommandBuffer& cmd = *nvn_command_buffer_at(arg(c, 0));
    set_result(c, static_cast<u64>(reinterpret_cast<u8*>(cmd.hard_end) - reinterpret_cast<u8*>(cmd.cursor)));
}
NVN_FN(CommandBufferGetCommandMemorySize) {
    const NvnCommandBuffer& cmd = *nvn_command_buffer_at(arg(c, 0));
    set_result(c, static_cast<u64>(reinterpret_cast<u8*>(cmd.hard_end) - reinterpret_cast<u8*>(cmd.chunk_begin)));
}
NVN_FN(CommandBufferGetControlMemoryUsed) {
    const NvnCommandBuffer& cmd = *nvn_command_buffer_at(arg(c, 0));
    set_result(c, static_cast<u64>(cmd.control_cursor - cmd.control_begin));
}
NVN_FN(CommandBufferGetControlMemoryFree) {
    const NvnCommandBuffer& cmd = *nvn_command_buffer_at(arg(c, 0));
    set_result(c, static_cast<u64>(cmd.control_end - cmd.control_cursor));
}
NVN_FN(CommandBufferGetControlMemorySize) {
    const NvnCommandBuffer& cmd = *nvn_command_buffer_at(arg(c, 0));
    set_result(c, static_cast<u64>(cmd.control_end - cmd.control_begin));
}

// void nvnCommandBufferSetMemoryCallback(NVNcommandBuffer*, PFNNVNCOMMANDBUFFERMEMORYCALLBACK) and the data, the getters, and the enables
NVN_FN(CommandBufferSetMemoryCallback) { nvn_command_buffer_at(arg(c, 0))->callback = arg(c, 1); }
NVN_FN(CommandBufferSetMemoryCallbackData) { nvn_command_buffer_at(arg(c, 0))->callback_data = arg(c, 1); }
NVN_FN(CommandBufferGetMemoryCallback) { set_result(c, nvn_command_buffer_at(arg(c, 0))->callback); }
NVN_FN(CommandBufferGetMemoryCallbackData) { set_result(c, nvn_command_buffer_at(arg(c, 0))->callback_data); }
NVN_FN(CommandBufferSetCommandMemoryCallbackEnabled) { nvn_command_buffer_at(arg(c, 0))->command_callback_enabled = (arg32(c, 1) & 0xFF) != 0; }
NVN_FN(CommandBufferSetControlMemoryCallbackEnabled) { nvn_command_buffer_at(arg(c, 0))->control_callback_enabled = (arg32(c, 1) & 0xFF) != 0; }
NVN_FN(CommandBufferSetCopyRowStride) { nvn_command_buffer_at(arg(c, 0))->copy_row_stride = arg32(c, 1); }
NVN_FN(CommandBufferSetCopyImageStride) { nvn_command_buffer_at(arg(c, 0))->copy_image_stride = arg32(c, 1); }
NVN_FN(CommandBufferGetCopyRowStride) { set_result(c, nvn_command_buffer_at(arg(c, 0))->copy_row_stride); }
NVN_FN(CommandBufferGetCopyImageStride) { set_result(c, nvn_command_buffer_at(arg(c, 0))->copy_image_stride); }

// void nvnCommandBufferCopyCommands(NVNcommandBuffer*, int numCommands, const NVNcommandHandle* handles): the driver's loop (sdk 0x445f50) calls its
// one helper (0x44563c) for each handle with the flag 1, and CallCommands (0x445f00) with the flag 0; the signature is the same. The commands of
// each recording are written into this command buffer as they are (our encoding is position independent: pointer arguments were copied into the
// words when they were recorded, and only the chunk ends hold an address, which a copy leaves out). A CallCommands inside a copied recording is
// copied as the call it is.
NVN_FN(CommandBufferCopyCommands) {
    NvnCommandBuffer& cmd = *nvn_command_buffer_at(arg(c, 0));
    const s32 count = static_cast<s32>(arg32(c, 1));
    const u64* handles = arg_ptr<const u64>(c, 2);
    if (!cmd.recording) nvn_unsupported(c, __func__, "a command buffer that is not recording");
    for (s32 i = 0; i < count; ++i) {
        if (!(handles[i] & 1)) nvn_unsupported(c, __func__, "a command handle without its low bit");
        const u32* at = reinterpret_cast<const u32*>(handles[i] & 0x0000'FFFF'FFFF'FFFEull);
        for (;;) {
            const u32 header = *at;
            const u32 opcode = command_opcode(header), words = command_words(header);
            if (words == 0) nvn_unsupported(c, __func__, "a zero-length command in the recording to copy");
            if (opcode == kOpEnd) break;
            if (opcode == kOpJump) {
                at = reinterpret_cast<const u32*>(*reinterpret_cast<const u64*>(at + 1));
                continue;
            }
            ensure_command_space(c, cmd, words);
            std::memcpy(cmd.cursor, at, u64{words} * 4);
            cmd.cursor += words;
            ++cmd.commands_recorded;
            at += words;
        }
    }
}

// The commands themselves are in nvn_command_defs.cpp. The submit's walk over a recording:
namespace ttyd {

namespace {

// CallCommands inside CallCommands is legal in NVN. A stream that nests deeper than this stops the run, in case a handle ever pointed back into the
// streams that call it (the run report says the deepest nesting it saw).
constexpr u32 kMaxCallDepth = 8;
std::atomic<u32> g_deepest_call{0};

std::atomic<u64> g_zeroed_counter_reports{0};  // reports of rendering counters that run --counters zero wrote as 0
std::atomic<u64> g_zeroed_by_type[32];         // the same by counter type (types past 31 count in the last slot)

// The opcode of CallCommands (nvn_command_defs.cpp), found by name once.
u32 call_commands_opcode() {
    static const u32 opcode = nvn_command_find("CallCommands");
    return opcode;
}

// What nvn_command_execute does with each command, worked out from its name once: the walk used to compare the name with a dozen strings for every command (about 15,000 a
// frame). The commands all register before main (nvn_command_defs.cpp's static initialisers), so a table made on the first command is complete.
enum class Counted : u8 { Other, Draw, Clear, Dispatch, Copy, SetRenderTargets, FenceSync, ReportValue, ReportCounter, WaitSync };
// The full capture's list of the memory a command names (capture_reference).
enum class Referenced : u8 { Nothing, VertexBuffer, StageBuffer, VertexBuffers, StageBuffers, Indices };
struct CommandFacts {
    std::string_view name = "?";
    Counted counted = Counted::Other;
    Referenced referenced = Referenced::Nothing;
};

CommandFacts facts_of(std::string_view name) {
    CommandFacts f;
    f.name = name;
    if (name.starts_with("Draw")) f.counted = Counted::Draw;
    else if (name.starts_with("Clear")) f.counted = Counted::Clear;
    else if (name.starts_with("Dispatch")) f.counted = Counted::Dispatch;
    else if (name.starts_with("Copy")) f.counted = Counted::Copy;
    else if (name == "SetRenderTargets") f.counted = Counted::SetRenderTargets;
    else if (name == "FenceSync") f.counted = Counted::FenceSync;
    else if (name == "ReportValue") f.counted = Counted::ReportValue;
    else if (name == "ReportCounter") f.counted = Counted::ReportCounter;
    else if (name == "WaitSync") f.counted = Counted::WaitSync;
    if (name == "BindVertexBuffer") f.referenced = Referenced::VertexBuffer;
    else if (name == "BindUniformBuffer" || name == "BindStorageBuffer") f.referenced = Referenced::StageBuffer;
    else if (name == "BindVertexBuffers") f.referenced = Referenced::VertexBuffers;
    else if (name == "BindUniformBuffers" || name == "BindStorageBuffers") f.referenced = Referenced::StageBuffers;
    else if (name.starts_with("DrawElements") && name != "DrawElementsIndirect") f.referenced = Referenced::Indices;
    return f;
}

const CommandFacts& command_facts(u32 opcode) {
    static const std::vector<CommandFacts> table = nvn_opcode_table<CommandFacts>(facts_of);
    static const CommandFacts unknown;  // an opcode that is no command (a corrupt stream): the name "?" and nothing counted, as the names gave
    return opcode < table.size() ? table[opcode] : unknown;
}

// Walks one recording to its end: each command is executed in order, and a CallCommands is replaced by the recordings it names, walked
// in place (a flat order, which is also what the full capture stores: the stream before the call, then the called streams, then the rest).
void walk_recording(Context& c, NvnQueue& queue, u64 handle, u32 depth) {
    if (!(handle & 1)) nvn_unsupported(c, "nvnQueueSubmitCommands", "a command handle without its low bit");
    FrameStats& stats = capture_stats();
    const bool counting = capture_counting();  // off in play: nothing is counted (FrameStats is only read by the frame summaries)
    if (counting) ++stats.command_buffers;
    const u32* at = reinterpret_cast<const u32*>(handle & 0x0000'FFFF'FFFF'FFFEull);
    const u32* part = at;  // the part of the stream (up to a jump, a call or the end) not yet handed to the full capture
    auto flush_part = [&](const u32* end) {
        if (capture_full() && end > part) capture_stream(queue.id, part, static_cast<u64>(end - part));
    };
    const u32 call_opcode = call_commands_opcode();
    for (;;) {
        const u32 header = *at;
        const u32 opcode = command_opcode(header), words = command_words(header);
        if (words == 0) nvn_unsupported(c, "nvnQueueSubmitCommands", "a zero-length command in a command stream");
        if (counting) ++stats.command_words;
        queue.command_memory_used += u64{words} * 4;
        if (opcode == kOpEnd) {
            flush_part(at + 1);
            return;
        }
        if (opcode == kOpJump) {
            flush_part(at + words);
            at = reinterpret_cast<const u32*>(*reinterpret_cast<const u64*>(at + 1));
            part = at;
            continue;
        }
        if (opcode == call_opcode) {
            // { count, then count handles of 2 words each }, the layout record_command wrote for "ia2"
            const u32 count = at[1];
            if (words != 2 + 2 * count) nvn_unsupported(c, "nvnQueueSubmitCommands", "a CallCommands whose length does not match its handle count");
            if (depth + 1 > kMaxCallDepth) nvn_unsupported(c, "nvnQueueSubmitCommands", "command streams nested deeper than 8 levels of CallCommands");
            for (u32 seen = g_deepest_call.load(std::memory_order_relaxed); seen < depth + 1 && !g_deepest_call.compare_exchange_weak(seen, depth + 1, std::memory_order_relaxed);) {}
            flush_part(at);  // the call itself is not part of the flat stream
            nvn_command_execute(c, queue, opcode, at, words);
            for (u32 i = 0; i < count; ++i) walk_recording(c, queue, u64{at[2 + 2 * i]} | (u64{at[3 + 2 * i]} << 32), depth + 1);
            at += words;
            part = at;
            continue;
        }
        nvn_command_execute(c, queue, opcode, at, words);
        at += words;
    }
}

}  // namespace

u32 nvn_command_find(std::string_view name) {
    const auto& table = command_table();
    for (u32 i = 0; i < table.size(); ++i)
        if (name == table[i].name) return i;
    return kOpEnd;  // no such command: never matches a real opcode (the walk handles kOpEnd before it looks for a call)
}

void nvn_commands_submit(Context& c, NvnQueue& queue, u64 handle) { walk_recording(c, queue, handle, 0); }

u32 nvn_deepest_call() { return g_deepest_call.load(std::memory_order_relaxed); }

u64 nvn_zeroed_counter_reports() { return g_zeroed_counter_reports.load(std::memory_order_relaxed); }

void nvn_zeroed_counter_report(JsonWriter& json) {
    json.key("zeroed_counter_reports").begin_object().field("total", nvn_zeroed_counter_reports()).key("by_counter_type").begin_object();
    for (u32 type = 0; type < 32; ++type)
        if (const u64 n = g_zeroed_by_type[type].load(std::memory_order_relaxed)) json.field(std::to_string(type), n);
    json.end_object().end_object();
}

// What one command does when its queue submits it. Draws, clears, dispatches and copies are counted for the frame summary (and attributed to the render
// pass they happen in), the rendering counters are answered or stopped on (run --counters zero), and every command is handed to the Vulkan back end, which
// executes it (vk_queue.cpp: fences, reports and waits are the timelines' business there).
void nvn_command_execute(Context& c, NvnQueue& queue, u32 opcode, const u32* at, u32 words) {
    // The counting below is the frame summary's (capture.h); with the capture off (play) none of it runs. What a command must do whatever the capture says (the checks on a report) stays.
    const bool counting = capture_counting();
    FrameStats& stats = capture_stats();
    if (counting) {
        if (stats.by_opcode.empty()) stats.by_opcode.assign(kOpMax, 0);
        ++stats.by_opcode[opcode];
    }
    const CommandFacts& facts = command_facts(opcode);  // the name's classes, from the table made once (no string is compared per command)
    const std::string_view name = facts.name;
    auto pass = [&]() -> CapturePass& {
        if (stats.passes.empty()) stats.passes.emplace_back();
        return stats.passes.back();
    };
    auto u64_at = [&](u32 index) { return u64{at[index]} | (u64{at[index + 1]} << 32); };
    switch (facts.counted) {
        case Counted::Draw:
            if (counting) {
                ++stats.draws;
                ++pass().draws;
            }
            break;
        case Counted::Clear:
            if (counting) {
                ++stats.clears;
                ++pass().clears;
            }
            break;
        case Counted::Dispatch:
            if (counting) {
                ++stats.dispatches;
                ++pass().dispatches;
            }
            break;
        case Counted::Copy:
            if (counting) {
                ++stats.copies;
                ++pass().copies;
            }
            break;
        case Counted::SetRenderTargets:
            if (counting) {
                CapturePass next;
                const u32 count = at[1];
                u32 index = 2;
                for (u32 i = 0; i < count; ++i, index += 7) {
                    const u64 storage = u64_at(index);
                    next.color_textures.push_back(storage ? nvn_object_at<NvnTexture>(storage)->id : 0);
                }
                const u64 depth = u64_at(index);
                next.depth_texture = depth ? nvn_object_at<NvnTexture>(depth)->id : 0;
                stats.passes.push_back(std::move(next));
            }
            break;
        case Counted::FenceSync:
            // The Vulkan back end signals the sync when its queue's timeline reaches the fence (vk_queue.cpp); counted here as the capture always did.
            if (counting) {
                ++stats.fences;
                ++stats.syncs_signalled;
            }
            break;
        case Counted::ReportValue:
        case Counted::ReportCounter: {
            // The GPU writes a 16-byte report for the CPU: { u32 value; u32 0; u64 timestamp } for ReportValue, { u64 counter; u64 timestamp }
            // for ReportCounter, written by the Vulkan back end's completion thread once the GPU has passed the command (vk_queue.cpp), with the virtual
            // GPU clock (nanoseconds) as the timestamp. The driver gives the timestamp counter a command of its own (type 16 is a plain semaphore
            // release, sdk 0x47ba74); every other type selects a hardware counter (samples passed and so on), which counts what rendering did, so it
            // stops the run, except the samples-passed counter (type 1), which the Vulkan back end answers with occlusion queries (step 4 M4e).
            const bool value_form = facts.counted == Counted::ReportValue;
            const u32 first = at[1];
            const u64 address = u64_at(2);
            // The samples-passed counter (type 1) is answered by occlusion queries (vk_queue.cpp) unless `run --counters zero` asks for the zero.
            const bool counts_rendering = !value_form && first != 16 && !(first == 1 && !nvn_options().zero_counters);
            if (counts_rendering) {
                // run --counters zero (a diagnostic, off by default): the report says 0, the answer of a GPU that drew nothing, and is counted
                if (!nvn_options().zero_counters) {
                    static thread_local char text[128];
                    std::snprintf(text, sizeof text, "nvnCommandBufferReportCounter(type %u) reports a hardware counter that counts rendering", first);
                    nvn_unsupported(c, "nvnQueueSubmitCommands", text);
                }
                g_zeroed_counter_reports.fetch_add(1, std::memory_order_relaxed);
                g_zeroed_by_type[std::min<u32>(first, 31)].fetch_add(1, std::memory_order_relaxed);
            }
            if (!nvn_gpu_memory(address, 16)) nvn_unsupported(c, "nvnQueueSubmitCommands", "a report address that is not in any memory pool");
            if (counting) ++stats.reports;
            if (capture_full()) capture_reference(address, 16);
            break;
        }
        case Counted::WaitSync:
            if (counting) ++stats.waits;
            break;
        case Counted::Other: break;
    }
    if (facts.referenced != Referenced::Nothing && capture_full()) {
        // The memory a stream names: the buffers it binds and the indices it draws with. (Textures are named by handles in descriptor
        // pools, not by address here.)
        switch (facts.referenced) {
            case Referenced::VertexBuffer: capture_reference(u64_at(2), u64_at(4)); break;
            case Referenced::StageBuffer: capture_reference(u64_at(3), u64_at(5)); break;
            case Referenced::VertexBuffers:
            case Referenced::StageBuffers: {
                const bool uniform = facts.referenced == Referenced::StageBuffers;  // stage, first, count, ranges (the vertex form has no stage)
                const u32 count = at[uniform ? 3 : 2];
                const u32* ranges = at + (uniform ? 4 : 3);
                for (u32 i = 0; i < count; ++i) capture_reference(u64{ranges[4 * i]} | (u64{ranges[4 * i + 1]} << 32), u64{ranges[4 * i + 2]} | (u64{ranges[4 * i + 3]} << 32));
                break;
            }
            case Referenced::Indices: {
                const u32 index_bytes = at[2] == 0 ? 1 : at[2] == 1 ? 2 : 4;  // NVNindexType: unsigned byte, short, int
                capture_reference(u64_at(4), u64{at[3]} * index_bytes);
                break;
            }
            case Referenced::Nothing: break;
        }
    }
    vk_command(c, queue, opcode, name, at, words);  // the one back end: translated into Vulkan commands (the capture above only observes)
}

void nvn_link_commands() {}

}  // namespace ttyd
