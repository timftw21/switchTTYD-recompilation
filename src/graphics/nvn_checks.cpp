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
#include "graphics/nvn_internal.h"
#include "graphics/nvn_objects.h"
#include "graphics/nvn_selftest.h"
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
// asked for: the next 256 bytes of a pool for commands (event 0) or fresh control memory (event 1).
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
        const NvnTableStats stats = nvn_table_stats();
        check("proc table: every name is served by native code or by the driver's own pure function, or stops when called",
              stats.native + stats.driver_original <= kNvnFunctionCount, std::format("{} native, {} driver original", stats.native, stats.driver_original));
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
    check("device: nvnDeviceInitialize succeeds", call(c, "DeviceInitialize", {device, device_builder}) == 1);
    const u64 out = storage(64);
    auto info = [&](u32 which) {
        call(c, "DeviceGetInteger", {device, which, out});
        return *reinterpret_cast<s32*>(out);
    };
    check("device: the API version is 55.15 (the driver's answers)", info(0) == 55 && info(1) == 15, std::format("{}.{}", info(0), info(1)));
    check("device: a number above the table (99) answers 0", info(99) == 0 && info(1000) == 0);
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
    check("pool: GPU addresses are 64 KiB aligned, in our space, in creation order, without overlap",
          gpu_a >= kGpuBase && gpu_a % kGpuPageSize == 0 && gpu_b == gpu_a + roundup(0x40000, kGpuPageSize), std::format("a=0x{:x} b=0x{:x}", gpu_a, gpu_b));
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
    auto sizes = [&](u32 target, u32 format, u32 width, u32 height, u32 flags, u32 levels = 1) {
        call(c, "TextureBuilderSetDefaults", {texture_builder});
        call(c, "TextureBuilderSetDevice", {texture_builder, device});
        call(c, "TextureBuilderSetTarget", {texture_builder, target});
        call(c, "TextureBuilderSetFormat", {texture_builder, format});
        call(c, "TextureBuilderSetSize2D", {texture_builder, width, height});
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
            if (alignment != 512 && alignment != 0x10000 && alignment != 0x1000) disagreement += std::format(" {}x{} alignment {};", t.w, t.h, alignment);
        }
        check("texture: RGBA8 2D sizes from the driver's layout code equal the block-linear rule (GOB 64 x 8, block height up to 16 GOBs)", rule_agrees, disagreement);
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
        check("queue: a new sync is not signalled (SyncWait times out)", call(c, "SyncInitialize", {sync, device}) == 1 && call(c, "SyncWait", {sync, 0}) == 2);
        FrameStats& stats = capture_stats();
        const u64 draws_before = stats.draws;
        const u64 handles = storage(64);
        *reinterpret_cast<u64*>(handles) = handle;
        call(c, "QueueSubmitCommands", {queue, 1, handles});
        check("queue: a submit walks the stream (6 draws counted, 1 command buffer)", stats.draws == draws_before + 6 && stats.command_buffers >= 1);
        call(c, "QueueFenceSync", {queue, sync, 0, 0});
        check("queue: a fence signals its sync at once (the work is complete at submit)", call(c, "SyncWait", {sync, 0}) == 0);

        // nvnSyncWait waits for the signal (the driver's codes, sdk 0x45dcc0): 2 when its time runs out, 1 when a signal comes during the wait,
        // 0 when the sync is signalled at the call. A timeout of ~0 has no limit.
        {
            using Clock = std::chrono::steady_clock;
            const u64 waiting = storage(128), unlimited = storage(128);
            call(c, "SyncInitialize", {waiting, device});
            call(c, "SyncInitialize", {unlimited, device});
            auto started = Clock::now();
            const u64 timed_out = call(c, "SyncWait", {waiting, 20'000'000});
            auto waited = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - started);
            check("sync: SyncWait on a sync nobody signals waits its time (20 ms) and answers 2", timed_out == 2 && waited.count() >= 15 && waited.count() < 1000, std::format("{} ms", waited.count()));
            std::thread signaller([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
                nvn_sync_signal(*nvn_object_at<NvnSync>(waiting));
            });
            started = Clock::now();
            const u64 woken = call(c, "SyncWait", {waiting, 5'000'000'000ull});
            waited = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - started);
            signaller.join();
            check("sync: a signal during SyncWait ends it at once (not at its 5 s) and the answer is 1", woken == 1 && waited.count() >= 20 && waited.count() < 1000, std::format("{} ms", waited.count()));
            check("sync: SyncWait on a signalled sync answers 0 at once", call(c, "SyncWait", {waiting, 5'000'000'000ull}) == 0);
            std::thread late_signaller([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
                nvn_sync_signal(*nvn_object_at<NvnSync>(unlimited));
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
        call(c, "CommandBufferReportValue", {cmd2, 0xBEEF, gpu_a + 0x3000});
        const u64 handle2 = call(c, "CommandBufferEndRecording", {cmd2});
        (void)reports;
        check("commands: the out-of-memory callback was called and added memory to go on", g_callback_calls >= 1, std::format("{} calls", g_callback_calls));
        *reinterpret_cast<u64*>(handles) = handle2;
        const u64 draws_mid = stats.draws;
        call(c, "QueueSubmitCommands", {queue, 1, handles});
        check("queue: a stream that jumps between chunks executes completely (40 draws)", stats.draws == draws_mid + 40);
        const u32* report = reinterpret_cast<const u32*>(memory_a + 0x3000);
        check("queue: ReportValue wrote its value and a timestamp from the GPU clock", report[0] == 0xBEEF && *reinterpret_cast<const u64*>(report + 2) > 0);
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
