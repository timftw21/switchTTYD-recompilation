// run --headless --selftest graphics: checks of the NVN front end through its real entries, called the way the game's function pointers call
// them (dispatch_find on the entry address, arguments in the registers). The game itself reaches audio before its first present (the run
// report says where), so this is the end-to-end check of everything the first frame needs from graphics: the proc table, the device and its
// answers, pools and buffers, the texture sizes against the driver and against the block-linear rule, command memory with the out-of-memory
// callback, the submit, reports and fences, the swap chain with its pacing, and the frame summary a present writes. The last check is a
// present: the run ends there with frames_done, which is the way a game run ends too.

#include <chrono>
#include <cstring>
#include <format>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "cpu/dispatch.h"
#include "cpu/service_entries.h"
#include "graphics/capture.h"
#include "graphics/nvn_commands.h"
#include "graphics/nvn_internal.h"
#include "graphics/nvn_objects.h"
#include "graphics/nvn_selftest.h"
#include "graphics/vk_queue.h"
#include "graphics/vk_resources.h"
#include "system/bindings.h"
#include "system/platform_state.h"

namespace ttyd {

namespace {

using Check = std::function<void(const std::string&, bool, const std::string&)>;

// Calls an NVN function by name through its service entry. Arguments are x1.. after x0 = the first; floats go in v0...
u64 call(Context& c, const char* name, std::initializer_list<u64> args, std::initializer_list<float> floats = {}) {
    const int index = nvn_find(name);
    GuestFn fn = index >= 0 ? dispatch_find(service_entry_address(static_cast<u32>(index))) : nullptr;
    if (!fn) guest_stop(c, StopReason::DispatchMiss, 0, 0, "the graphics self-test called a name that has no entry");
    unsigned i = 0;
    for (const u64 a : args) c.x[i++] = a;
    unsigned f = 0;
    for (const float v : floats) {
        std::memset(&c.v[f], 0, sizeof c.v[f]);
        std::memcpy(&c.v[f], &v, sizeof v);
        ++f;
    }
    c.x[30] = runtime_entry_address(0);
    fn(c);
    return c.x[0];
}

constexpr u32 kCallbackEntry = 14;  // a runtime entry slot selftest.cpp leaves free (it uses 5 to 13)
u64 g_callback_pool = 0;
int g_callback_calls = 0;

// What nn::gfx's out-of-memory callback does: void (*)(NVNcommandBuffer*, event, size_t minimum, void* data). It adds memory of the kind
// asked for: the next 256 bytes of a pool for commands (event 0) or fresh control memory (event 1). It leaves other values in the registers a
// call does not keep, as compiled code may: the command that ran out of memory must still be recorded with its own arguments.
void memory_callback(Context& c) {
    const u64 cmd = c.x[0], event = c.x[1];
    static u64 offset = 128;
    ++g_callback_calls;
    if (event == 0) {
        call(c, "CommandBufferAddCommandMemory", {cmd, g_callback_pool, offset, 256});
        offset += 256;
    } else {
        static u8 extra[512];
        call(c, "CommandBufferAddControlMemory", {cmd, reinterpret_cast<u64>(extra), sizeof extra});
    }
    for (u32 i = 0; i <= 17; ++i) c.x[i] = 0xDEAD0000 + i;
    for (u32 i = 0; i < 32; ++i)
        if (i < 8 || i >= 16) c.v[i] = V128{0xDEAD0100 + i, 0xDEAD0200 + i};
}

// The commands of a recording, as `name argument argument ...` with the arguments as words in hex, read from the handle the way a submit does. A recording
// that holds anything else ends the list with a line that says so, where a submit would stop the run.
std::vector<std::string> recorded_commands(u64 handle) {
    std::vector<std::string> commands;
    const u32* at = reinterpret_cast<const u32*>(handle & 0x0000'FFFF'FFFF'FFFEull);
    while (commands.size() < 1000) {
        const u32 opcode = command_opcode(*at), words = command_words(*at);
        if (opcode == kOpEnd) return commands;
        if (opcode == kOpJump) {
            at = reinterpret_cast<const u32*>(*reinterpret_cast<const u64*>(at + 1));
            continue;
        }
        if (opcode >= nvn_command_count() || words == 0 || words > 64) {
            commands.push_back(std::format("not a command (0x{:08x})", *at));
            return commands;
        }
        std::string text = nvn_command_name(opcode);
        for (u32 i = 1; i < words; ++i) text += std::format(" {:x}", at[i]);
        commands.push_back(std::move(text));
        at += words;
    }
    return commands;
}

u64 roundup(u64 v, u64 a) { return (v + a - 1) / a * a; }

// The block-linear size of one 2D level (no mipmaps): the GOB is 64 bytes by 8 rows, a block is 1 to 16 GOBs high (the most that still
// fits the texture's height), and the size is whole blocks of GOBs across the rows.
u64 block_linear_size(u64 width, u64 height, u64 bytes_per_texel) {
    const u64 gobs_across = roundup(width * bytes_per_texel, 64) / 64;
    const u64 gob_rows = roundup(height, 8) / 8;
    u64 block = 16;
    while (block > 1 && gob_rows * 2 <= block) block /= 2;  // the smallest power of two (up to 16) holding every row
    return gobs_across * roundup(gob_rows, block) * 512;
}

}  // namespace

void nvn_selftest(Context& c, u64 heap, u64 heap_size, const Check& report) {
    auto check = [&report](const std::string& name, bool ok, const std::string& detail = {}) { report(name, ok, detail); };
    // Layout of the scratch memory: the game's storage for the objects, and page-aligned pool memory.
    const u64 objects = heap;                       // 128 KiB of storage
    const u64 pools = roundup(heap + 0x20000, 0x1000);
    auto zero = [&](u64 at, u64 size) { std::memset(reinterpret_cast<void*>(at), 0, size); };
    zero(objects, 0x20000);
    u64 next = objects;
    auto storage = [&](u64 size) {
        const u64 at = next;
        next += roundup(size, 64);
        return at;
    };
    (void)heap_size;

    // ---- the proc table ---------------------------------------------------------------------------------------------------------
    {
        bool all = true, sorted = true;
        for (u32 i = 0; i < kNvnFunctionCount; ++i) {
            const std::string name = std::string("nvn") + nvn_name(i);
            all &= nvn_proc_address(name.c_str()) == service_entry_address(i) && dispatch_find(service_entry_address(i)) != nullptr;
            if (i) sorted &= std::string_view(kNvnFunctionNames[i - 1].name) < std::string_view(kNvnFunctionNames[i].name);
        }
        check("proc table: all 534 names have an entry at service_entry_address(index)", all);
        check("proc table: the names are sorted (the driver's binary search needs it)", sorted);
        // nvn_names.cpp against the loaded image: strings 0xb34373, their offsets 0xb37cdc, function pointers 0xd03428 (nvn_install_entries
        // refuses to start on a difference; here a changed copy shows the difference is found and named).
        const std::string difference = nvn_table_difference(kNvnFunctionNames, kNvnFunctionCount);
        check("proc table: the 534 names, their order and their driver offsets are the loaded sdk image's own table", difference.empty(), difference);
        std::vector<NvnFunctionName> altered(kNvnFunctionNames, kNvnFunctionNames + kNvnFunctionCount);
        altered[9].driver += 16;
        const std::string offset_difference = nvn_table_difference(altered.data(), kNvnFunctionCount);
        altered[9].driver = kNvnFunctionNames[9].driver;
        altered[3].name = "NotTheDriversName";
        const std::string name_difference = nvn_table_difference(altered.data(), kNvnFunctionCount);
        check("proc table: a changed driver offset is found and named (name 9)", offset_difference.find("name 9 (") == 0, offset_difference);
        check("proc table: a changed name is found and named (name 3)", name_difference.find("name 3:") == 0, name_difference);
        check("proc table: a name the console's table does not hold has no entry", nvn_proc_address("nvnNotAnNvnFunction") == 0 && nvn_proc_address("DeviceGetProcAddress") == 0 && nvn_proc_address("nvnPrivate0") == 0);
        const u64 name_text = storage(64);
        std::memcpy(reinterpret_cast<void*>(name_text), "nvnDeviceGetProcAddress", 24);
        const NativeBinding* loader = find_native_binding("nvnBootstrapLoader");
        c.x[0] = name_text;
        if (loader) loader->fn(c);
        check("proc table: nvnBootstrapLoader(\"nvnDeviceGetProcAddress\") returns that entry", loader && c.x[0] == service_entry_address(static_cast<u32>(nvn_find("DeviceGetProcAddress"))));
        // The 61 names without an implementation (the run report lists them) stop the run when called; the game asks for none of them. A name that loses its
        // registration shows here.
        const NvnTableStats stats = nvn_table_stats();
        check("proc table: at most 61 of the names have neither native code nor the driver's own pure function",
              stats.native + stats.driver_original + 61 >= kNvnFunctionCount, std::format("{} native, {} driver original", stats.native, stats.driver_original));
    }

    // ---- state objects and builders (the driver's own functions) ---------------------------------------------------------------------
    const u64 device_builder = storage(64), device = storage(0x3000);
    call(c, "DeviceBuilderSetDefaults", {device_builder});
    call(c, "DeviceBuilderSetFlags", {device_builder, 5});
    check("builder: DeviceBuilderGetFlags returns what SetFlags stored", call(c, "DeviceBuilderGetFlags", {device_builder}) == 5);
    {
        const u64 blend = storage(16);
        call(c, "BlendStateSetDefaults", {blend});
        call(c, "BlendStateSetBlendTarget", {blend, 3});
        check("state: BlendStateGetBlendTarget returns what SetBlendTarget stored", call(c, "BlendStateGetBlendTarget", {blend}) == 3);
    }

    // ---- the device -------------------------------------------------------------------------------------------------------------------
    check("device: nvnDeviceInitialize preserves the builder flags used by queue sizing",
          call(c, "DeviceInitialize", {device, device_builder}) == 1 && *reinterpret_cast<const u32*>(device + 6908) == 5);
    const u64 out = storage(64);
    auto info = [&](u32 which) {
        call(c, "DeviceGetInteger", {device, which, out});
        return *reinterpret_cast<s32*>(out);
    };
    check("device: the API version is 55.15 (the driver's answers)", info(0) == 55 && info(1) == 15, std::format("{}.{}", info(0), info(1)));
    check("device: a number above the table (99) answers 0", info(99) == 0 && info(1000) == 0);
    check("device: the scratch memory scale factors are a console's (cases 23, 24 and 55: 2, 256 and 128)", info(23) == 2 && info(24) == 256 && info(55) == 128, std::format("{} {} {}", info(23), info(24), info(55)));
    check("device: the static limits are the driver's own table (case 2 is 14, case 4 is 256, case 15 is 32, case 36 is 1 MiB)", info(2) == 14 && info(4) == 256 && info(15) == 32 && info(36) == 1048576, std::format("{} {} {} {}", info(2), info(4), info(15), info(36)));
    check("device: the handle encodings are the driver's (texture 5 sampler 3 = 0x1'0030'0005)", call(c, "DeviceGetTextureHandle", {device, 5, 3}) == 0x1'0030'0005ull);
    call(c, "DeviceSetDepthMode", {device, 1});
    check("device: DeviceGetDepthMode returns what SetDepthMode stored", call(c, "DeviceGetDepthMode", {device}) == 1);
    check("device: the GPU clock runs (DeviceGetCurrentTimestampInNanoseconds)", call(c, "DeviceGetCurrentTimestampInNanoseconds", {device}) > 0);

    // ---- memory pools, the GPU address space, buffers --------------------------------------------------------------------------------
    const u64 pool_builder = storage(64), pool_a = storage(256), pool_b = storage(256), pool_none = storage(256);
    auto make_pool = [&](u64 pool, u64 memory, u64 size, u32 flags) {
        call(c, "MemoryPoolBuilderSetDefaults", {pool_builder});
        call(c, "MemoryPoolBuilderSetDevice", {pool_builder, device});
        call(c, "MemoryPoolBuilderSetFlags", {pool_builder, flags});
        call(c, "MemoryPoolBuilderSetStorage", {pool_builder, memory, size});
        return call(c, "MemoryPoolInitialize", {pool, pool_builder});
    };
    const u64 memory_a = pools, memory_b = pools + 0x40000, memory_none = pools + 0x80000;
    check("pool: a CPU-visible pool initializes", make_pool(pool_a, memory_a, 0x40000, 0x24) == 1);
    check("pool: a second pool initializes", make_pool(pool_b, memory_b, 0x20000, 0x24) == 1);
    check("pool: a GPU-only pool initializes", make_pool(pool_none, memory_none, 0x10000, 0x9) == 1);
    check("pool: storage that is not page aligned is refused", make_pool(storage(256), memory_a + 0x100, 0x1000, 0x24) == 0);
    check("pool: MemoryPoolMap is the memory the game gave, zero-copy", call(c, "MemoryPoolMap", {pool_a}) == memory_a && call(c, "MemoryPoolMap", {pool_b}) == memory_b);
    check("pool: a GPU-only pool has no CPU mapping", call(c, "MemoryPoolMap", {pool_none}) == 0);
    check("pool: GetFlags and GetSize return the builder's", call(c, "MemoryPoolGetFlags", {pool_a}) == 0x24 && call(c, "MemoryPoolGetSize", {pool_a}) == 0x40000);
    const u64 gpu_a = call(c, "MemoryPoolGetBufferAddress", {pool_a}), gpu_b = call(c, "MemoryPoolGetBufferAddress", {pool_b});
    check("pool: GPU addresses are the pools' Vulkan device addresses, without overlap",
          gpu_a != 0 && gpu_b != 0 && (gpu_b >= gpu_a + 0x40000 || gpu_a >= gpu_b + 0x20000) && nvn_object_at<NvnPool>(pool_a)->vk && nvn_object_at<NvnPool>(pool_a)->vk->address == gpu_a &&
              nvn_object_at<NvnPool>(pool_b)->vk && nvn_object_at<NvnPool>(pool_b)->vk->address == gpu_b,
          std::format("a=0x{:x} b=0x{:x}", gpu_a, gpu_b));
    const u64 buffer_builder = storage(64), buffer = storage(64), buffer_physical = storage(64), pool_physical = storage(256);
    call(c, "BufferBuilderSetDefaults", {buffer_builder});
    call(c, "BufferBuilderSetDevice", {buffer_builder, device});
    call(c, "BufferBuilderSetStorage", {buffer_builder, pool_a, 0x2000, 0x800});
    check("buffer: BufferInitialize succeeds", call(c, "BufferInitialize", {buffer, buffer_builder}) == 1);
    check("buffer: GetAddress is the pool's address plus the offset", call(c, "BufferGetAddress", {buffer}) == gpu_a + 0x2000);
    check("buffer: Map is the guest memory plus the offset", call(c, "BufferMap", {buffer}) == memory_a + 0x2000 && call(c, "BufferGetSize", {buffer}) == 0x800);
    check("buffer: a buffer on a physical pool is refused (the driver's check)", make_pool(pool_physical, pools + 0xA0000, 0x10000, 0x124) == 1 && [&] {
        call(c, "BufferBuilderSetStorage", {buffer_builder, pool_physical, 0, 0x100});
        return call(c, "BufferInitialize", {buffer_physical, buffer_builder}) == 0;
    }());

    // ---- textures: the driver's layout code and the block-linear rule -------------------------------------------------------------------
    const u64 texture_builder = storage(128);
    auto sizes = [&](u32 target, u32 format, u32 width, u32 height, u32 flags, u32 levels = 1, u32 depth = 0) {
        call(c, "TextureBuilderSetDefaults", {texture_builder});
        call(c, "TextureBuilderSetDevice", {texture_builder, device});
        call(c, "TextureBuilderSetTarget", {texture_builder, target});
        call(c, "TextureBuilderSetFormat", {texture_builder, format});
        if (depth) call(c, "TextureBuilderSetSize3D", {texture_builder, width, height, depth});
        else call(c, "TextureBuilderSetSize2D", {texture_builder, width, height});
        call(c, "TextureBuilderSetFlags", {texture_builder, flags});
        call(c, "TextureBuilderSetLevels", {texture_builder, levels});
        return std::pair<u64, u64>{call(c, "TextureBuilderGetStorageSize", {texture_builder}), call(c, "TextureBuilderGetStorageAlignment", {texture_builder})};
    };
    {
        // NVNformat: RGBA8 is 0x25 and its sizes are 4 bytes a texel, 2D is target 1 (these two numbers are the driver's own: format 0x25 is
        // the entry of its format table whose texel size is 4 and which every 32-bit colour target uses).
        const u32 kTarget2D = 1, kRgba8 = 0x25;
        struct Case { u32 w, h; };
        bool rule_agrees = true;
        std::string disagreement;
        for (const Case& t : {Case{64, 64}, Case{128, 128}, Case{256, 256}, Case{512, 512}, Case{1280, 720}, Case{1920, 1080}, Case{640, 360}, Case{16, 16}}) {
            const auto [size, alignment] = sizes(kTarget2D, kRgba8, t.w, t.h, 0);
            const u64 expected = block_linear_size(t.w, t.h, 4);
            if (size != expected) {
                rule_agrees = false;
                disagreement += std::format(" {}x{}: driver {} rule {};", t.w, t.h, size, expected);
            }
            if (alignment != 512 && alignment != 0x10000 && alignment != 0x1000) {
                rule_agrees = false;
                disagreement += std::format(" {}x{} alignment {};", t.w, t.h, alignment);
            }
        }
        check("texture: RGBA8 2D sizes from the driver's layout code equal the block-linear rule (GOB 64 x 8, block height up to 16 GOBs)", rule_agrees, disagreement);
        {
            // The rule nvnTextureWriteTexels lays texels out by (nvn_texture.cpp) against the driver's own size answers, over shapes of
            // four formats (1 byte, 4 bytes, 16 bytes, a 4 x 4 block of 8 bytes), 2D and 3D, odd sizes and depths either side of each
            // block-depth step: if the block height or depth rule were wrong anywhere in them the sizes would differ.
            struct Shape {
                u32 w, h;
            };
            const Shape flat[] = {{1, 1}, {8, 8}, {31, 17}, {64, 64}, {100, 3}, {333, 77}, {512, 40}, {1024, 1024}, {16, 200}, {1920, 1080}, {7, 129}};
            const u32 depths[] = {2, 3, 5, 8, 9, 16, 17, 32, 33, 40, 64};
            const Shape slices[] = {{8, 8}, {32, 32}, {64, 16}, {17, 5}, {256, 130}};
            u32 compared = 0, differing = 0;
            std::string differences;
            auto compare = [&](u32 target, u32 format, u32 w, u32 h, u32 d) {
                const u64 driver = sizes(target, format, w, h, 0, 1, target == 2 ? d : 0).first;
                const u64 rule = nvn_block_linear_size(target, format, w, h, d);
                ++compared;
                if (driver != rule && ++differing <= 6) differences += std::format(" target {} format {} {}x{}x{}: driver {} rule {};", target, format, w, h, d, driver, rule);
            };
            for (const u32 format : {1u, 0x25u, 0x30u, 0x41u}) {
                for (const Shape& s : flat) compare(kTarget2D, format, s.w, s.h, 1);
                for (const Shape& s : slices)
                    for (const u32 d : depths) compare(2, format, s.w, s.h, d);
            }
            check("texture: the block-linear rule texel access uses equals the driver's storage size over 2D and 3D shapes of four formats", differing == 0,
                  std::format("{} of {} differ:{}", differing, compared, differences));
            // The same with full mip chains (before M4g only single levels were compared, and a wrong block height of the mip levels went unseen: the levels
            // came out striped). Each level's block is level 0's clamped to the level, so the chain's size is the sum the rule gives; 2D shapes of five formats
            // (with BC3 and BC5 at the game's 1100 x 600 card size) and 3D shapes.
            {
                u32 chains = 0, chains_differing = 0;
                std::string chain_differences;
                auto full_chain = [](u32 w, u32 h, u32 d) { return static_cast<u32>(std::bit_width(std::max({w, h, d, 1u}))); };
                auto compare_chain = [&](u32 target, u32 format, u32 w, u32 h, u32 d) {
                    const u32 levels = full_chain(w, h, target == 2 ? d : 1);
                    const u64 driver = sizes(target, format, w, h, 0, levels, target == 2 ? d : 0).first;
                    const u64 rule = nvn_block_linear_size(target, format, w, h, d, levels);
                    ++chains;
                    if (driver != rule && ++chains_differing <= 6)
                        chain_differences += std::format(" target {} format {} {}x{}x{} {} levels: driver {} rule {};", target, format, w, h, d, levels, driver, rule);
                };
                const Shape chain_flat[] = {{1100, 600}, {1024, 1024}, {1920, 1080}, {333, 77}, {256, 130}, {640, 360}, {100, 3000}, {16, 200}, {7, 129}, {512, 40}};
                for (const u32 format : {1u, 0x25u, 0x30u, 0x41u, 0x44u, 0x4bu})
                    for (const Shape& s : chain_flat) compare_chain(kTarget2D, format, s.w, s.h, 1);
                for (const u32 format : {1u, 0x25u})
                    for (const Shape& s : slices)
                        for (const u32 d : {5u, 16u, 33u}) compare_chain(2, format, s.w, s.h, d);
                check("texture: the block-linear rule's full mip chains equal the driver's storage size (2D, 3D, BC3 and BC5 at the game's 1100 x 600)", chains_differing == 0,
                      std::format("{} of {} differ:{}", chains_differing, chains, chain_differences));
            }
            // The block shape itself (not only the sizes it makes, which agree for shapes that pad alike): the driver's own function for
            // it (sdk 0x48f9b0: out, bytes per block, 1, 1, dimension class, width, height in blocks, depth) over every height up to 600
            // and every depth up to 80. The out words are [width log2, height log2, depth log2].
            u32 shapes_compared = 0, shapes_differing = 0;
            std::string shape_differences;
            const u64 out_words = storage(16);
            for (const bool three_d : {false, true})
                for (u32 n = 1; n <= (three_d ? 80u : 600u); ++n) {
                    std::memset(reinterpret_cast<void*>(out_words), 0xFF, 16);
                    nvn_driver_call(c, 0x48f9b0, {out_words, 4, 1, 1, three_d ? 3u : 2u, 64, three_d ? 64u : n, three_d ? n : 1u});
                    const u32* driver = reinterpret_cast<const u32*>(out_words);
                    u32 tall = 0, deep = 0;
                    nvn_block_shape(three_d, n, &tall, &deep);
                    ++shapes_compared;
                    if (driver[0] != 0 || driver[1] != tall || driver[2] != deep) {
                        if (++shapes_differing <= 8) shape_differences += std::format(" {} {}: driver [{} {} {}] rule [0 {} {}];", three_d ? "3D depth" : "2D height", n, driver[0], driver[1], driver[2], tall, deep);
                    }
                }
            check("texture: the block shape rule equals the driver's own function for every 2D height to 600 and 3D depth to 80", shapes_differing == 0,
                  std::format("{} of {} differ:{}", shapes_differing, shapes_compared, shape_differences));
        }
        const auto plain = sizes(kTarget2D, kRgba8, 256, 256, 0);
        check("texture: an incompressible texture aligns to a GOB (512)", plain.second == 512, std::format("{}", plain.second));
        const auto compressible = sizes(kTarget2D, kRgba8, 1920, 1080, 0x8);
        check("texture: a compressible texture gets the big page alignment and a size rounded to it (the chosen kind is compressible)",
              compressible.second == 0x10000 && compressible.first % 0x10000 == 0 && compressible.first >= block_linear_size(1920, 1080, 4),
              std::format("size {} alignment {}", compressible.first, compressible.second));
        // A probe for device fields the sizing code reads that nvn_fill_gpu_record does not fill: poison every other word of the device
        // storage two ways; the answers must not change.
        std::vector<u8> saved(0x3000);
        std::memcpy(saved.data(), reinterpret_cast<void*>(device), 0x3000);
        auto run_all = [&] {
            std::vector<u64> results;
            for (const u32 target : {1u, 2u, 4u})
                for (const u32 format : {0x25u, 0x2cu, 0x30u, 0x1u})
                    for (const u32 flags : {0u, 8u}) {
                        const auto r = sizes(target, format, 333, 77, flags, 3);
                        results.push_back(r.first);
                        results.push_back(r.second);
                    }
            return results;
        };
        const std::vector<u64> reference = run_all();
        auto poisoned = [&](u32 word) {
            std::memcpy(reinterpret_cast<void*>(device), saved.data(), 0x3000);
            auto* words = reinterpret_cast<u32*>(device);
            // The words the record owns stay; every other one is poison. The first 16 bytes are the modes and the handle.
            for (u32 i = 4; i < 0x3000 / 4; ++i) {
                const u32 byte = i * 4;
                const bool owned_word = byte == 120 || byte == 124 || byte == 172 || byte == 180 || byte == 184 || byte == 200 || byte == 248 || byte == 252 ||
                                        byte == 2448 || byte == 2452 || byte == 6664 || byte == 6668 || byte == 6908 || byte == 6936 || byte == 6940;
                if (!owned_word) words[i] = word;
            }
            return run_all();
        };
        const bool stable = poisoned(0xA5A5A5A5u) == reference && poisoned(0x5A5A5A5Au) == reference;
        std::memcpy(reinterpret_cast<void*>(device), saved.data(), 0x3000);
        check("texture: the sizing code reads no device word the GPU record leaves out (poisoned device storage changes no answer)", stable);
    }
    {
        // A texture and a pool of descriptors.
        const u64 texture_pool_memory = pools + 0xC0000;
        const u64 texture_memory_pool = storage(256), tex_builder = storage(128), texture = storage(256);
        check("texture: a pool for texture memory initializes", make_pool(texture_memory_pool, texture_pool_memory, 0x100000, 0x20) == 1);
        call(c, "TextureBuilderSetDefaults", {tex_builder});
        call(c, "TextureBuilderSetDevice", {tex_builder, device});
        call(c, "TextureBuilderSetTarget", {tex_builder, 1});
        call(c, "TextureBuilderSetFormat", {tex_builder, 0x25});
        call(c, "TextureBuilderSetSize2D", {tex_builder, 128, 128});
        call(c, "TextureBuilderSetStorage", {tex_builder, texture_memory_pool, 0});
        check("texture: TextureInitialize succeeds and the getters return the builder's", call(c, "TextureInitialize", {texture, tex_builder}) == 1 && call(c, "TextureGetWidth", {texture}) == 128 &&
              call(c, "TextureGetHeight", {texture}) == 128 && call(c, "TextureGetFormat", {texture}) == 0x25 && call(c, "TextureGetStorageSize", {texture}) == block_linear_size(128, 128, 4));
        const u64 gpu_texture_pool = call(c, "MemoryPoolGetBufferAddress", {texture_memory_pool});
        check("texture: TextureGetTextureAddress is the pool address plus the offset", call(c, "TextureGetTextureAddress", {texture}) == gpu_texture_pool);
        const u64 texture_pool = storage(64);
        check("texture: a texture pool initializes and registers the texture", call(c, "TexturePoolInitialize", {texture_pool, texture_memory_pool, 0x80000, 64}) == 1 &&
              (call(c, "TexturePoolRegisterTexture", {texture_pool, 3, texture, 0}), true) && call(c, "TexturePoolGetSize", {texture_pool}) == 64);
        {
            // Texel access: texels written linearly land in the block-linear places and read back the same.
            auto make_texture = [&](u32 target, u32 format, u32 w, u32 h, u32 d, u64 offset, u32 levels = 1) -> u64 {
                const u64 builder = storage(128), tex = storage(256);
                call(c, "TextureBuilderSetDefaults", {builder});
                call(c, "TextureBuilderSetDevice", {builder, device});
                call(c, "TextureBuilderSetTarget", {builder, target});
                call(c, "TextureBuilderSetFormat", {builder, format});
                if (target == 2 || target == 4) call(c, "TextureBuilderSetSize3D", {builder, w, h, d});
                else call(c, "TextureBuilderSetSize2D", {builder, w, h});
                call(c, "TextureBuilderSetLevels", {builder, levels});
                call(c, "TextureBuilderSetStorage", {builder, texture_memory_pool, offset});
                return call(c, "TextureInitialize", {tex, builder}) == 1 ? tex : 0;
            };
            struct Region {
                s32 x, y, z, w, h, d;
            };
            // Every texel of a texture is written once with its own number; the storage then holds each number exactly once.
            auto permutation = [&](u32 target, u32 format, u32 w, u32 h, u32 d, u64 offset, const char* what) {
                const u64 tex = make_texture(target, format, w, h, d, offset);
                const u32 bytes = format == 1 ? 1 : 4;
                const u64 count = u64{w} * h * d, size = tex ? call(c, "TextureGetStorageSize", {tex}) : 0;
                std::memset(reinterpret_cast<void*>(texture_pool_memory + offset), 0, size);
                std::vector<u32> linear(count * bytes / 4 + 1);
                auto* bytes_in = reinterpret_cast<u8*>(linear.data());
                for (u64 i = 0; i < count; ++i) {
                    if (bytes == 1) bytes_in[i] = static_cast<u8>(i % 251 + 1);
                    else linear[i] = static_cast<u32>(i + 1);
                }
                const Region region{0, 0, 0, static_cast<s32>(w), static_cast<s32>(h), static_cast<s32>(d)};
                call(c, "TextureWriteTexels", {tex, 0, reinterpret_cast<u64>(&region), reinterpret_cast<u64>(linear.data())});
                // Each byte value the pattern holds appears as often in the storage as in the linear data, and nowhere else is written.
                std::vector<u32> wanted(256, 0), found(256, 0);
                u64 touched = 0;
                for (u64 i = 0; i < count * bytes; ++i) ++wanted[bytes_in[i]];
                const auto* stored = reinterpret_cast<const u8*>(texture_pool_memory + offset);
                for (u64 i = 0; i < size; ++i) {
                    ++found[stored[i]];
                    touched += stored[i] != 0;
                }
                bool same = true;
                for (u32 v = 1; v < 256; ++v) same &= wanted[v] == found[v];
                std::vector<u32> back(linear.size(), 0);
                call(c, "TextureReadTexels", {tex, 0, reinterpret_cast<u64>(&region), reinterpret_cast<u64>(back.data())});
                const bool round_trip = std::memcmp(back.data(), linear.data(), count * bytes) == 0;
                check(std::string("texture: texel access ") + what + ": every texel lands once inside the storage and reads back",
                      tex && same && round_trip && size > 0, std::format("size {} touched {} same {} round trip {}", size, touched, same, round_trip));
                return tex;
            };
            const u64 rgba_128 = permutation(1, 0x25, 128, 128, 1, 0x20000, "2D RGBA8 128 x 128");
            permutation(1, 0x25, 100, 37, 1, 0x40000, "2D RGBA8 100 x 37 (a partial last GOB column and block)");
            permutation(1, 1, 8, 8, 1, 0x50000, "2D R8 8 x 8");
            permutation(2, 0x25, 32, 32, 32, 0x60000, "3D RGBA8 32 x 32 x 32 (the shape of the game's 3D texture)");
            permutation(2, 0x25, 20, 11, 5, 0x80000, "3D RGBA8 20 x 11 x 5");
            // The driver's own swizzle (sdk 0x4437b0, what nvnTextureWriteTexels calls, 0x4605b0) over the same texels: dst, src, the byte range of a row,
            // the row range, the source's row stride, the block's three log2 shapes (width, height, depth in GOBs), then on the stack the GOB columns
            // of a row. The whole storage the native write fills must equal the storage the driver's routine fills, for 2D shapes of four formats.
            {
                struct Shape {
                    u32 format, w, h;
                };
                const Shape shapes[] = {{0x25, 100, 37}, {0x25, 128, 128}, {0x25, 33, 300}, {1, 8, 8}, {1, 61, 90}, {0x30, 17, 9}, {0x41, 40, 28}, {0x41, 64, 100}, {0x25, 1, 1}, {0x25, 512, 12}};
                u32 compared = 0, differing = 0;
                std::string detail;
                for (const Shape& s : shapes) {
                    u32 bw = 1, bh = 1, bytes = 0;
                    nvn_format_block(s.format, &bw, &bh, &bytes);
                    const u32 width_blocks = (s.w + bw - 1) / bw, height_blocks = (s.h + bh - 1) / bh, row_bytes = width_blocks * bytes;
                    const u64 tex = make_texture(1, s.format, s.w, s.h, 1, 0x90000);
                    const u64 size = tex ? call(c, "TextureGetStorageSize", {tex}) : 0;
                    if (!tex || size == 0 || size > 0x40000) {
                        ++differing;
                        detail += std::format(" format {} {}x{}: no texture;", s.format, s.w, s.h);
                        continue;
                    }
                    std::vector<u8> linear(static_cast<size_t>(row_bytes) * height_blocks);
                    for (size_t i = 0; i < linear.size(); ++i) linear[i] = static_cast<u8>(i * 131 + (i >> 8) * 17 + 1);
                    std::memset(reinterpret_cast<void*>(texture_pool_memory + 0x90000), 0, size);
                    const Region region{0, 0, 0, static_cast<s32>(s.w), static_cast<s32>(s.h), 1};
                    call(c, "TextureWriteTexels", {tex, 0, reinterpret_cast<u64>(&region), reinterpret_cast<u64>(linear.data())});
                    std::vector<u8> reference(size, 0);
                    u32 tall = 0, deep = 0;
                    nvn_block_shape(false, height_blocks, &tall, &deep);
                    const u32 params[3] = {0, tall, deep};
                    const u64 columns = (u64{row_bytes} + 63) / 64;
                    c.sp -= 64;  // the thread's sp is the top of its stack: room for the ninth argument, which the callee reads at [sp] on entry
                    *reinterpret_cast<u32*>(c.sp) = static_cast<u32>(columns);
                    nvn_driver_call(c, 0x4437b0, {reinterpret_cast<u64>(reference.data()), reinterpret_cast<u64>(linear.data()), 0, row_bytes, 0, height_blocks, row_bytes,
                                                  reinterpret_cast<u64>(params)});
                    c.sp += 64;
                    ++compared;
                    size_t first_difference = size;
                    for (size_t i = 0; i < size; ++i)
                        if (reference[i] != reinterpret_cast<const u8*>(texture_pool_memory + 0x90000)[i]) {
                            first_difference = i;
                            break;
                        }
                    if (first_difference != size) {
                        ++differing;
                        detail += std::format(" format {} {}x{}: first difference at byte {} of {};", s.format, s.w, s.h, first_difference, size);
                    }
                }
                check("texture: the native texel write fills the storage as the driver's own swizzle does (2D, four formats, ten shapes)", differing == 0 && compared == std::size(shapes),
                      std::format("{} of {} differ:{}", differing, compared, detail));
            }
            // Where texels land (the 128 x 128 RGBA8 texture: 8 GOB columns, 16 GOB rows, one block of 16 GOBs per column): texel (3, 5)
            // is in the first GOB at the interleaved offset, texel (20, 9) in the second column's block, second GOB.
            {
                const u8* base = reinterpret_cast<const u8*>(texture_pool_memory + 0x20000);
                u32 at_3_5 = 0, at_20_9 = 0;
                std::memcpy(&at_3_5, base + 156, 4);     // (x byte 12, row 5): (5 / 2) * 64 + (5 % 2) * 16 + 12
                std::memcpy(&at_20_9, base + 8752, 4);   // (x byte 80, row 9): column 1 of 8192-byte blocks + GOB row 1 * 512 + 32 + 16
                check("texture: texels land at the GOB offsets (3, 5) -> 156 and (20, 9) -> 8752", at_3_5 == 5 * 128 + 3 + 1 && at_20_9 == 9 * 128 + 20 + 1, std::format("{} {}", at_3_5, at_20_9));
            }
            // Compare two actual layer starts with the size returned by the SDK's builder.
            {
                const u64 array = make_texture(4, 0x25, 64, 32, 3, 0xD0000, 2), view = storage(16);
                const u64 stride = call(c, "TextureGetStorageSize", {array}) / 3;
                call(c, "TextureViewSetDefaults", {view});
                call(c, "TextureViewSetLevels", {view, 1, 1});
                call(c, "TextureViewSetLayers", {view, 1, 2});
                const Region region{0, 0, 0, 1, 1, 2};
                const u32 values[] = {41, 73};
                call(c, "TextureWriteTexels", {array, view, reinterpret_cast<u64>(&region), reinterpret_cast<u64>(values)});
                const u64 offset = call(c, "TextureGetViewOffset", {array, view});
                const auto* bytes = reinterpret_cast<const u8*>(texture_pool_memory + 0xD0000);
                check("texture: a mip view locates each array layer relative to its own level zero",
                      offset == stride + 64 * 32 * 4 && !std::memcmp(bytes + offset, values, 4) && !std::memcmp(bytes + offset + stride, values + 1, 4));
                call(c, "TextureFinalize", {array});
            }
            // Strided access: a 16 x 8 window of the texture at (8, 8) read into a buffer with its own row stride, then written back from it.
            {
                std::vector<u8> wide(8 * 256, 0xEE);
                const Region window{8, 8, 0, 16, 8, 1};
                call(c, "TextureReadTexelsStrided", {rgba_128, 0, reinterpret_cast<u64>(&window), reinterpret_cast<u64>(wide.data()), 256, 0});
                bool ok = true;
                for (u32 row = 0; row < 8; ++row)
                    for (u32 col = 0; col < 16; ++col) {
                        u32 value = 0;
                        std::memcpy(&value, wide.data() + row * 256 + col * 4, 4);
                        ok &= value == (8 + row) * 128 + (8 + col) + 1;
                    }
                bool padding = true;
                for (u32 row = 0; row < 8; ++row)
                    for (u32 i = 64; i < 256; ++i) padding &= wide[row * 256 + i] == 0xEE;
                check("texture: a strided read of a window returns its texels and leaves the padding between rows alone", ok && padding);
            }
            // Cache maintenance for texels is nothing here (platform-bindings.tsv).
            {
                const u8* storage_bytes = reinterpret_cast<const u8*>(texture_pool_memory + 0x20000);
                const std::vector<u8> before(storage_bytes, storage_bytes + call(c, "TextureGetStorageSize", {rgba_128}));
                call(c, "TextureFlushTexels", {rgba_128, 0, 0});
                call(c, "TextureInvalidateTexels", {rgba_128, 0, 0});
                check("texture: nvnTextureFlushTexels and InvalidateTexels leave the texture's bytes alone", !before.empty() && std::memcmp(before.data(), storage_bytes, before.size()) == 0);
            }
        }
        const u64 sampler_builder = storage(64), sampler = storage(128);
        call(c, "SamplerBuilderSetDefaults", {sampler_builder});
        call(c, "SamplerBuilderSetDevice", {sampler_builder, device});
        check("sampler: the driver's own initialize and getters work on the game's storage", call(c, "SamplerInitialize", {sampler, sampler_builder}) == 1);
    }

    // ---- command buffers, the out-of-memory callback, submit, reports, fences ----------------------------------------------------------
    {
        const u64 command_pool_storage = storage(256), command_memory = pools + 0x1C0000;
        check("commands: a pool for command memory initializes", make_pool(command_pool_storage, command_memory, 0x10000, 0x24) == 1);
        const u64 cmd = storage(256), control = storage(512);
        check("commands: CommandBufferInitialize succeeds", call(c, "CommandBufferInitialize", {cmd, device}) == 1);
        // No callback set yet and no control memory: BeginRecording has nowhere to put the recording, so it stops: not tested here (it ends the run).
        call(c, "CommandBufferAddControlMemory", {cmd, control, 512});
        call(c, "CommandBufferAddCommandMemory", {cmd, command_pool_storage, 0, 256});
        check("commands: free command memory is the chunk's size before anything is recorded", call(c, "CommandBufferGetCommandMemoryFree", {cmd}) == 256 && call(c, "CommandBufferGetCommandMemoryUsed", {cmd}) == 0);
        call(c, "CommandBufferBeginRecording", {cmd});
        check("commands: IsRecording", call(c, "CommandBufferIsRecording", {cmd}) == 1);
        for (int i = 0; i < 6; ++i) call(c, "CommandBufferDrawArrays", {cmd, 4, static_cast<u64>(i), 3});
        call(c, "CommandBufferSetViewport", {cmd, 0, 0, 1280, 720});
        const u64 used = call(c, "CommandBufferGetCommandMemoryUsed", {cmd});
        check("commands: the memory the game sees used is real for our encoding (6 draws of 4 words and a viewport of 5)", used == (6 * 4 + 5) * 4, std::format("{} bytes", used));
        const u64 handle = call(c, "CommandBufferEndRecording", {cmd});
        check("commands: the handle has bit 0 set and the stream's address", (handle & 1) == 1 && (handle & 0xFFFFFFFFFFFEull) == command_memory);
        const u64 queue_builder = storage(64), queue = storage(256), sync = storage(128);
        call(c, "QueueBuilderSetDefaults", {queue_builder});
        call(c, "QueueBuilderSetDevice", {queue_builder, device});
        check("queue: QueueInitialize succeeds", call(c, "QueueInitialize", {queue, queue_builder}) == 1);
        check("queue: SyncWait on a sync nothing has fenced fails at once (3, the driver's answer)", call(c, "SyncInitialize", {sync, device}) == 1 && call(c, "SyncWait", {sync, 0}) == 3);
        FrameStats& stats = capture_stats();
        const u64 draws_before = stats.draws;
        const u64 handles = storage(64);
        *reinterpret_cast<u64*>(handles) = handle;
        call(c, "QueueSubmitCommands", {queue, 1, handles});
        check("queue: a submit walks the stream (6 draws counted, 1 command buffer)", stats.draws == draws_before + 6 && stats.command_buffers >= 1);
        call(c, "QueueFenceSync", {queue, sync, 0, 0});
        // The sync signals from the queue's completion thread when the timeline reaches the fence: a wait of a few seconds ends with 0 (already signalled) or 1.
        const u64 fence_wait = call(c, "SyncWait", {sync, 5'000'000'000ull});
        check("queue: a fence signals its sync when the queue's work has completed", fence_wait == 0 || fence_wait == 1, std::format("SyncWait answered {}", fence_wait));

        // nvnSyncWait waits for the signal (the driver's codes, sdk 0x45dcc0): 2 when its time runs out, 1 when a signal comes during the wait,
        // 0 when the sync is signalled at the call. A timeout of ~0 has no limit. Both syncs are reset as a fence's call does, so they are fenced and not signalled.
        {
            using Clock = std::chrono::steady_clock;
            const u64 waiting = storage(128), unlimited = storage(128);
            call(c, "SyncInitialize", {waiting, device});
            call(c, "SyncInitialize", {unlimited, device});
            for (const u64 s : {waiting, unlimited}) vk_sync_reset(*nvn_object_at<NvnSync>(s), 1);
            auto started = Clock::now();
            const u64 timed_out = call(c, "SyncWait", {waiting, 20'000'000});
            auto waited = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - started);
            check("sync: SyncWait on a sync nobody signals waits its time (20 ms) and answers 2", timed_out == 2 && waited.count() >= 15 && waited.count() < 1000, std::format("{} ms", waited.count()));
            std::thread signaller([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
                nvn_sync_signal(*nvn_object_at<NvnSync>(waiting)->state);
            });
            started = Clock::now();
            const u64 woken = call(c, "SyncWait", {waiting, 5'000'000'000ull});
            waited = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - started);
            signaller.join();
            check("sync: a signal during SyncWait ends it at once (not at its 5 s) and the answer is 1", woken == 1 && waited.count() >= 20 && waited.count() < 1000, std::format("{} ms", waited.count()));
            check("sync: SyncWait on a signalled sync answers 0 at once", call(c, "SyncWait", {waiting, 5'000'000'000ull}) == 0);
            std::thread late_signaller([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
                nvn_sync_signal(*nvn_object_at<NvnSync>(unlimited)->state);
            });
            started = Clock::now();
            const u64 never_ending = call(c, "SyncWait", {unlimited, ~u64{0}});
            waited = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - started);
            late_signaller.join();
            check("sync: a timeout of ~0 has no limit: it waits for the signal and answers 1", never_ending == 1 && waited.count() >= 20 && waited.count() < 1000, std::format("{} ms", waited.count()));
        }

        // The callback: a small chunk fills, the game's callback adds the next, the recording goes on through a jump.
        const u64 big_memory = pools + 0x1D0000;
        const u64 second_pool = storage(256);
        make_pool(second_pool, big_memory, 0x10000, 0x24);
        const u64 cmd2 = storage(256), control2 = storage(1024);
        call(c, "CommandBufferInitialize", {cmd2, device});
        g_callback_pool = second_pool;
        g_callback_calls = 0;
        runtime_entry_set(kCallbackEntry, memory_callback, "selftest: graphics memory callback");
        call(c, "CommandBufferSetMemoryCallback", {cmd2, runtime_entry_address(kCallbackEntry)});
        call(c, "CommandBufferSetMemoryCallbackData", {cmd2, 0});
        call(c, "CommandBufferAddControlMemory", {cmd2, control2, 1024});
        call(c, "CommandBufferAddCommandMemory", {cmd2, second_pool, 0, 128});
        call(c, "CommandBufferBeginRecording", {cmd2});
        const u64 reports = pools + 0x1E0000;
        for (int i = 0; i < 40; ++i) call(c, "CommandBufferDrawArrays", {cmd2, 4, 0, 3});
        const int draw_callbacks = g_callback_calls;
        for (int i = 0; i < 40; ++i) call(c, "CommandBufferSetDepthRange", {cmd2}, {0.0f, 1.0f});  // (the range every queue starts with) floats, which arrive in v0 and v1
        call(c, "CommandBufferReportValue", {cmd2, 0xBEEF, gpu_a + 0x3000});
        const u64 handle2 = call(c, "CommandBufferEndRecording", {cmd2});
        (void)reports;
        check("commands: the out-of-memory callback was called and added memory to go on", draw_callbacks >= 1 && g_callback_calls > draw_callbacks, std::format("{} calls", g_callback_calls));
        {
            std::vector<std::string> expected(40, "DrawArrays 4 0 3");
            expected.insert(expected.end(), 40, "SetDepthRange 0 3f800000");
            const u64 report_address = gpu_a + 0x3000;
            expected.push_back(std::format("ReportValue beef {:x} {:x}", static_cast<u32>(report_address), static_cast<u32>(report_address >> 32)));
            const std::vector<std::string> recorded = recorded_commands(handle2);
            size_t same = 0;
            while (same < std::min(recorded.size(), expected.size()) && recorded[same] == expected[same]) ++same;
            check("commands: every command keeps its arguments, also the ones that made the callback add memory", recorded == expected,
                  std::format("{} commands, {} expected; the first {} agree{}", recorded.size(), expected.size(), same, same < recorded.size() ? "; then: " + recorded[same] : ""));
        }
        // A second recording that begins 4 words before a chunk's end (enough to begin) with a command of 5: the callback's chunk comes before anything is written.
        {
            const u64 cmd3 = storage(256), first_control = storage(256), control3 = storage(512);
            call(c, "CommandBufferInitialize", {cmd3, device});
            call(c, "CommandBufferSetMemoryCallback", {cmd3, runtime_entry_address(kCallbackEntry)});
            call(c, "CommandBufferAddControlMemory", {cmd3, first_control, 256});
            call(c, "CommandBufferAddControlMemory", {cmd3, control3, 512});
            check("commands: control memory used, free and size are the last block's", call(c, "CommandBufferGetControlMemorySize", {cmd3}) == 512 && call(c, "CommandBufferGetControlMemoryUsed", {cmd3}) == 0 &&
                  call(c, "CommandBufferGetControlMemoryFree", {cmd3}) == 512);
            call(c, "CommandBufferAddCommandMemory", {cmd3, second_pool, 0x8000, (5 + 4) * 4 + 16});  // a draw and the end, 4 words, and the 16 bytes kept for the jump
            call(c, "CommandBufferBeginRecording", {cmd3});
            call(c, "CommandBufferDrawArrays", {cmd3, 4, 0, 3});
            call(c, "CommandBufferEndRecording", {cmd3});
            g_callback_calls = 0;
            call(c, "CommandBufferBeginRecording", {cmd3});
            const int at_begin = g_callback_calls;
            call(c, "CommandBufferSetViewport", {cmd3, 0, 0, 1280, 720});
            for (int i = 0; i < 3; ++i) call(c, "CommandBufferDrawArrays", {cmd3, 4, 0, 3});
            const u64 handle3 = call(c, "CommandBufferEndRecording", {cmd3});
            const std::vector<std::string> recorded = recorded_commands(handle3), expected = {"SetViewport 0 0 500 2d0", "DrawArrays 4 0 3", "DrawArrays 4 0 3", "DrawArrays 4 0 3"};
            check("commands: a recording whose first command does not fit its chunk is found through its handle", at_begin == 0 && g_callback_calls >= 1 && recorded == expected,
                  std::format("{} callbacks; {} commands{}", g_callback_calls, recorded.size(), recorded.empty() ? "" : "; the first: " + recorded[0]));
            call(c, "CommandBufferFinalize", {cmd3});
        }
        *reinterpret_cast<u64*>(handles) = handle2;
        const u64 draws_mid = stats.draws;
        call(c, "QueueSubmitCommands", {queue, 1, handles});
        check("queue: a stream that jumps between chunks executes completely (40 draws)", stats.draws == draws_mid + 40);
        call(c, "QueueFinish", {queue});  // the report is written by the completion thread once the GPU has passed it
        const u32* report = reinterpret_cast<const u32*>(memory_a + 0x3000);
        check("queue: ReportValue wrote its value and a timestamp from the GPU clock", report[0] == 0xBEEF && *reinterpret_cast<const u64*>(report + 2) > 0);

        // CallCommands and CopyCommands (one loop each in the driver, sdk 0x445f00 and 0x445f50: command buffer, count, handles): an outer recording draws,
        // calls the two recordings above (6 draws and a viewport, then 40 draws and a report), copies the first into itself and draws again.
        {
            const u64 outer_pool = storage(256), outer_memory = pools + 0x1F0000, outer = storage(256), outer_control = storage(512);
            make_pool(outer_pool, outer_memory, 0x10000, 0x24);
            call(c, "CommandBufferInitialize", {outer, device});
            call(c, "CommandBufferAddControlMemory", {outer, outer_control, 512});
            call(c, "CommandBufferAddCommandMemory", {outer, outer_pool, 0, 0x1000});
            call(c, "CommandBufferBeginRecording", {outer});
            call(c, "CommandBufferDrawArrays", {outer, 4, 0, 3});
            const u64 callees = storage(64);
            reinterpret_cast<u64*>(callees)[0] = handle;
            reinterpret_cast<u64*>(callees)[1] = handle2;
            call(c, "CommandBufferCallCommands", {outer, 2, callees});
            call(c, "CommandBufferCopyCommands", {outer, 1, callees});
            call(c, "CommandBufferDrawArrays", {outer, 4, 0, 3});
            *reinterpret_cast<u64*>(handles) = call(c, "CommandBufferEndRecording", {outer});
            const u64 draws_nested = stats.draws, streams_nested = stats.command_buffers;
            call(c, "QueueSubmitCommands", {queue, 1, handles});
            check("queue: CallCommands runs the recordings it names in place and CopyCommands records a copy (1 + 6 + 40 + 6 + 1 = 54 draws, 3 streams walked)",
                  stats.draws == draws_nested + 54 && stats.command_buffers == streams_nested + 3, std::format("{} draws, {} streams", stats.draws - draws_nested, stats.command_buffers - streams_nested));
        }
    }

    // ---- the swap chain, pacing and the frame summary ------------------------------------------------------------------------------------
    {
        const u64 window_builder = storage(64), window = storage(512), sync = storage(128);
        const u64 target_memory_pool = storage(256);
        make_pool(target_memory_pool, pools + 0x200000, 0x400000, 0x20);
        u64 textures[2];
        const u64 texture_array = storage(64);
        for (int i = 0; i < 2; ++i) {
            const u64 builder = storage(128);
            textures[i] = storage(256);
            call(c, "TextureBuilderSetDefaults", {builder});
            call(c, "TextureBuilderSetDevice", {builder, device});
            call(c, "TextureBuilderSetTarget", {builder, 1});
            call(c, "TextureBuilderSetFormat", {builder, 0x25});
            call(c, "TextureBuilderSetSize2D", {builder, 320, 180});
            call(c, "TextureBuilderSetStorage", {builder, target_memory_pool, static_cast<u64>(i) * 0x100000});
            call(c, "TextureInitialize", {textures[i], builder});
            reinterpret_cast<u64*>(texture_array)[i] = textures[i];
        }
        call(c, "WindowBuilderSetDefaults", {window_builder});
        call(c, "WindowBuilderSetDevice", {window_builder, device});
        check("window: no native window is refused", call(c, "WindowInitialize", {window, window_builder}) == 0);
        call(c, "WindowBuilderSetNativeWindow", {window_builder, vi_state().native_window ? vi_state().native_window : 0x1000});
        call(c, "WindowBuilderSetTextures", {window_builder, 2, texture_array});
        call(c, "WindowBuilderSetPresentInterval", {window_builder, 2});
        check("window: WindowInitialize succeeds with two textures and interval 2", call(c, "WindowInitialize", {window, window_builder}) == 1 && call(c, "WindowGetNumTextures", {window}) == 2 && call(c, "WindowGetPresentInterval", {window}) == 2);
        call(c, "SyncInitialize", {sync, device});
        const u64 index_out = storage(16);
        const u64 queue_builder = storage(64), queue = storage(256);
        call(c, "QueueBuilderSetDefaults", {queue_builder});
        call(c, "QueueBuilderSetDevice", {queue_builder, device});
        call(c, "QueueInitialize", {queue, queue_builder});
        const auto t0 = std::chrono::steady_clock::now();
        bool order = true, signalled = true;
        for (int frame = 0; frame < 3; ++frame) {
            const u64 result = call(c, "WindowAcquireTexture", {window, sync, index_out});
            order &= result == 0 && *reinterpret_cast<s32*>(index_out) == (frame % 2);
            signalled &= call(c, "SyncWait", {sync, 0}) == 0;
            call(c, "QueuePresentTexture", {queue, window, static_cast<u64>(frame % 2)});
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        check("window: AcquireTexture goes round the swap chain (0, 1, 0) and signals its sync", order && signalled);
        check("window: three presents at interval 2 take about 4 vblanks of 1/60 s or more (paced by the virtual vblank)", seconds >= 0.05, std::format("{:.3f} s", seconds));
        check("capture: each present wrote a frame summary", capture_frames() == 3 && fs::exists(nvn_options().capture_dir / "frame-000003.json") && fs::exists(nvn_options().capture_dir / "frame-000001.json"));
        // The last present ends the run with frames_done (nvn_options().frames is 4 for this test).
        call(c, "WindowAcquireTexture", {window, sync, index_out});
        call(c, "QueuePresentTexture", {queue, window, static_cast<u64>(*reinterpret_cast<s32*>(index_out))});
    }
    check("the present that was meant to end the run did not", false);
}

}  // namespace ttyd
