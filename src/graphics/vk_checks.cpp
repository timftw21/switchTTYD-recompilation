// run --headless --selftest vulkan: checks of the Vulkan back end through the NVN entries the game calls (the same way nvn_checks.cpp calls them).
//
// What it shows, in the order of the list in DESIGN.txt step 4 M2: the device and its features; memory pools in both directions (the CPU's bytes read by
// the GPU and the GPU's bytes read by the CPU, no copy: the pool is the guest's own memory) and the initial contents of a CPU_NO_ACCESS pool; the GPU
// deswizzle of block-linear textures against the CPU rule (1, 2, 4, 8 and 16 bytes per texel, 8 and 16 byte BC blocks, 2D with mip levels, an array, 3D);
// the write watch (a texture is uploaded again after the CPU wrote its memory and not otherwise); clears, copies with strides, fills and updates that
// execute on the GPU and read back, across layers, dimensions and formats too; the order of syncs, reports and completion actions on the timelines of two queues; and the PNG writer.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <format>
#include <functional>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include "cpu/dispatch.h"
#include "cpu/service_entries.h"
#include "graphics/astc.h"
#include "graphics/texel.h"
#include "graphics/nvn_enums.h"
#include "graphics/nvn_internal.h"
#include "graphics/nvn_objects.h"
#include "graphics/vk_checks.h"
#include "graphics/vk_device.h"
#include "graphics/vk_draw.h"
#include "graphics/vk_png.h"
#include "graphics/vk_queue.h"
#include "graphics/vk_resources.h"
#include "graphics/vk_smaa.h"
#include "graphics/vk_texture.h"

namespace ttyd {

namespace {

using Check = std::function<void(const std::string&, bool, const std::string&)>;

u64 call(Context& c, const char* name, std::initializer_list<u64> args, std::initializer_list<float> floats = {}) {
    const int index = nvn_find(name);
    GuestFn fn = index >= 0 ? dispatch_find(service_entry_address(static_cast<u32>(index))) : nullptr;
    if (!fn) guest_stop(c, StopReason::DispatchMiss, 0, 0, "the Vulkan self-test called a name that has no entry");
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

u64 roundup(u64 v, u64 a) { return (v + a - 1) / a * a; }

void fill_random(u8* data, u64 size, u64 seed) {
    u64 s = seed * 0x9E3779B97F4A7C15ull + 1;
    for (u64 i = 0; i < size; ++i) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        data[i] = static_cast<u8>(s >> 24);
    }
}

struct Region {
    s32 x, y, z, w, h, d;
};

struct Case {
    const char* name;
    u32 target, format, w, h, d, levels;  // d: slices of a 3D texture or layers of an array
};

}  // namespace

void vk_selftest(Context& c, u64 heap, u64 heap_size, const Check& report) {
    auto check = [&report](const std::string& name, bool ok, const std::string& detail = {}) { report("vulkan: " + name, ok, detail); };
    (void)heap_size;
    const u64 objects = heap;
    const u64 pools = roundup(heap + 0x20000, 0x1000);
    std::memset(reinterpret_cast<void*>(objects), 0, 0x20000);
    u64 next_storage = objects;
    auto storage = [&](u64 size) {
        const u64 at = next_storage;
        next_storage += roundup(size, 64);
        return at;
    };
    auto bytes_at = [](u64 address) { return reinterpret_cast<u8*>(address); };

    // ---- the device -----------------------------------------------------------------------------------------------------------------------
    {
        VkContext& v = vk();
        check("the device is a discrete GPU with Vulkan 1.3", vk_ready() && v.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && v.properties.apiVersion >= VK_API_VERSION_1_3,
              std::format("{} (api {}.{}.{})", v.properties.deviceName, VK_API_VERSION_MAJOR(v.properties.apiVersion), VK_API_VERSION_MINOR(v.properties.apiVersion), VK_API_VERSION_PATCH(v.properties.apiVersion)));
        const char* required[] = {"VK_EXT_shader_object", "VK_EXT_extended_dynamic_state3", "VK_EXT_vertex_input_dynamic_state", "VK_EXT_custom_border_color", "VK_EXT_depth_clip_control",
                                  "VK_EXT_depth_clip_enable", "VK_EXT_provoking_vertex", "VK_EXT_external_memory_host", "VK_KHR_maintenance5"};
        std::string missing;
        for (const char* name : required)
            if (std::find(v.extensions.begin(), v.extensions.end(), name) == v.extensions.end()) missing += std::format(" {}", name);
        check("every required extension is enabled", missing.empty(), missing);
        check("the features the renderer needs are enabled (timeline semaphores, buffer device address, descriptor indexing, dynamic rendering, synchronization2, shader objects)",
              v.features_missing.empty() && [&] {
                  for (const char* name : {"timelineSemaphore", "bufferDeviceAddress", "descriptorIndexing", "dynamicRendering", "synchronization2", "shaderObject"})
                      if (std::find(v.features.begin(), v.features.end(), name) == v.features.end()) return false;
                  return true;
              }(),
              [&] {
                  std::string text = std::format("{} enabled in the structs the device was made with; without:", v.features.size());
                  for (const std::string& name : v.features_missing) text += " " + name;
                  return v.features_missing.empty() ? text + " none" : text;
              }());
        const auto problems = vk_format_table_problems();
        std::string text;
        for (const auto& [id, why] : problems) text += std::format(" format {}: {};", id, why);
        check("every row of the NVN format table agrees with the driver's own table (bytes, bits, sRGB, normalized)", problems.empty(), text);
        // RGB formats need a shared alignment for word addressing and texel addressing even on devices without RGB images.
        std::string rgb_error;
        for (const u32 format : {25u, 29u, 34u}) {
            VkTextureLayout layout;
            if (!vk_texture_layout(1, format, 7, 9, 1, 4, layout, rgb_error)) break;
            const u32 bytes = nvn_format_entry(format)[16];
            for (const auto& level : layout.levels)
                if (level.staging_offset % bytes || level.staging_offset % 4 || level.pitch_words * 4 % bytes || level.pitch_words * 4 < level.width * bytes)
                    rgb_error = std::format("format {} width {}", format, level.width);
        }
        check("RGB rows and mip starts align to both texels and words", rgb_error.empty(), rgb_error);
        u32 astc_found = 0, astc_ok = 0;
        std::string not_astc, other_blocks;
        for (u32 id = 81; id <= 160; ++id) {
            const u8* entry = nvn_format_entry(id);
            if (!entry || entry[16] == 0 || (entry[8] <= 1 && entry[9] <= 1)) continue;
            VkFormatInfo info;
            std::string why;
            const bool mapped = vk_format_info(id, info, why);
            if (id < 121 || id > 148) {  // the 4x4 entries past ASTC (ids 157 to 160, of 8 and 16 bytes) are other formats, which the game cannot name
                other_blocks += std::format(" {}{}", id, mapped ? " (taken!)" : "");
                if (mapped) not_astc += std::format(" {} is not ASTC and is taken", id);
                continue;
            }
            ++astc_found;
            if (mapped && info.astc) ++astc_ok;
            else not_astc += std::format(" {}({}x{}, {} bytes: {})", id, entry[8], entry[9], entry[16], why);
        }
        check("the 28 ASTC formats are recognized and map to the RGBA8 image the decode fills, and no other block format past BC is taken", astc_found == 28 && astc_ok == astc_found && not_astc.empty(),
              std::format("{} of {};{} (other blocks:{})", astc_ok, astc_found, not_astc, other_blocks));
    }

    // ---- the blend factors: the 19 values nn::gfx's own table converts to (main 0xd12f24) -------------------------------------------------------------------------------------
    {
        constexpr std::pair<u32, VkBlendFactor> factors[] = {
            {1, VK_BLEND_FACTOR_ZERO}, {2, VK_BLEND_FACTOR_ONE}, {3, VK_BLEND_FACTOR_SRC_COLOR}, {4, VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR}, {5, VK_BLEND_FACTOR_SRC_ALPHA}, {6, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA},
            {7, VK_BLEND_FACTOR_DST_ALPHA}, {8, VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA}, {9, VK_BLEND_FACTOR_DST_COLOR}, {10, VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR}, {11, VK_BLEND_FACTOR_SRC_ALPHA_SATURATE},
            {0x61, VK_BLEND_FACTOR_CONSTANT_COLOR}, {0x62, VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR}, {0x63, VK_BLEND_FACTOR_CONSTANT_ALPHA}, {0x64, VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA}};
        constexpr VkBlendFactor second_source[] = {VK_BLEND_FACTOR_SRC1_COLOR, VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR, VK_BLEND_FACTOR_SRC1_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA};
        std::string wrong;
        for (u32 value = 0; value < 256; ++value) {
            VkBlendFactor got = VK_BLEND_FACTOR_MAX_ENUM;
            const bool taken = nvn::blend_factor(value, got);
            const auto row = std::find_if(std::begin(factors), std::end(factors), [&](const auto& f) { return f.first == value; });
            // 0x10 to 0x13 name the second source: refused by name (no translated stage writes one), or that factor and no other
            const bool right = row != std::end(factors) ? taken && got == row->second : value >= 0x10 && value <= 0x13 ? !taken || got == second_source[value - 0x10] : !taken;
            if (!right) wrong += std::format(" 0x{:02x}: {}", value, taken ? std::format("Vulkan's {}", static_cast<int>(got)) : std::string("refused"));
        }
        check("the blend factors are the values nn::gfx converts to: 1 to 11 and 0x61 to 0x64, the second source at 0x10 to 0x13, and no other value is one", wrong.empty(), wrong);
    }

    // ---- the anisotropic-filtering enhancement's rule (nvn_enums.h effective_anisotropy), and that the device makes the samplers it gives ---------------------------------------
    {
        // an NVN sampler state of the 48 bytes: wrap REPEAT on the three axes, the filters, the reduction, the compare mode and function, the LODs, the game's own max anisotropy
        const auto state = [](u32 min, u32 mag, float asked, u32 compare_mode = 0, u32 reduction = 0) {
            std::array<u8, 48> s{};
            const u32 modes = 1u | (1u << 4) | (1u << 8) | (reduction << 12) | (min << 16) | (mag << 20) | (compare_mode << 24) | (compare_mode ? 4u << 26 : 0u);
            const float lod_max = 1000.0f;
            std::memcpy(s.data() + 12, &lod_max, 4);
            std::memcpy(s.data() + 20, &asked, 4);
            std::memcpy(s.data() + 44, &modes, 4);
            return s;
        };
        const float device_max = vk().properties.limits.maxSamplerAnisotropy;
        std::string wrong;
        const auto expect = [&](const char* what, const std::array<u8, 48>& s, u32 level, float limit, float effective, bool qualifies) {
            const nvn::SamplerAnisotropy a = nvn::effective_anisotropy(s.data(), level, limit);
            if (a.effective != effective || a.qualifies != qualifies || a.raised != (a.effective > a.game)) wrong += std::format(" [{} at {}: {} qualifies {} raised {}, wanted {} {}]", what, level, a.effective, a.qualifies, a.raised, effective, qualifies);
        };
        const std::array<u8, 48> world = state(5, 1, 1.0f), world_mip_nearest = state(3, 1, 1.0f), world_zero = state(5, 1, 0.0f), world4 = state(5, 1, 4.0f), world16 = state(3, 1, 16.0f);
        wrong.clear();
        for (const u32 level : {2u, 4u, 8u, 16u}) {
            const float want = std::min(static_cast<float>(level), device_max);
            expect("LINEAR_MIPMAP_LINEAR, game 1", world, level, device_max, want, true);
            expect("LINEAR_MIPMAP_NEAREST, game 1", world_mip_nearest, level, device_max, want, true);
            expect("LINEAR_MIPMAP_LINEAR, game 0", world_zero, level, device_max, want, true);
        }
        check("anisotropy: a mag LINEAR, min LINEAR_MIPMAP_LINEAR or LINEAR_MIPMAP_NEAREST sampler with no compare or reduction qualifies and is raised to 2, 4, 8 and 16 (the device's limit clamps it)", wrong.empty(),
              std::format("device limit {}{}", device_max, wrong));
        wrong.clear();
        expect("game 4 at 2", world4, 2, 16.0f, 4.0f, true);
        expect("game 4 at 4", world4, 4, 16.0f, 4.0f, true);
        expect("game 4 at 8", world4, 8, 16.0f, 8.0f, true);
        expect("game 16 at 8", world16, 8, 16.0f, 16.0f, true);
        expect("game 16 at 16", world16, 16, 16.0f, 16.0f, true);
        check("anisotropy: it only raises: the game's own 4x stays 4x at 2x and 4x, and 8x makes it 8x; the game's 16x stays", wrong.empty(), wrong);
        wrong.clear();
        {
            const std::array<u8, 48> every[] = {world, world_mip_nearest, world_zero, world4, world16, state(1, 1, 1.0f), state(0, 0, 1.0f), state(5, 0, 4.0f), state(5, 1, 1.0f, 1), state(5, 1, 1.0f, 0, 1), state(2, 1, 1.0f), state(4, 1, 8.0f)};
            const float game[] = {1.0f, 1.0f, 1.0f, 4.0f, 16.0f, 1.0f, 1.0f, 4.0f, 1.0f, 1.0f, 1.0f, 8.0f};
            for (size_t i = 0; i < std::size(every); ++i) {
                const nvn::SamplerAnisotropy a = nvn::effective_anisotropy(every[i].data(), 0, device_max);
                if (a.effective != game[i] || a.raised) wrong += std::format(" [state {} at level 0: {} raised {}, the game's is {}]", i, a.effective, a.raised, game[i]);
            }
        }
        check("anisotropy: at level 0 every sampler keeps exactly the game's own value (a state of 0 is 1, 4 is 4), raised or not", wrong.empty(), wrong);
        wrong.clear();
        expect("min LINEAR without mipmaps", state(1, 1, 1.0f), 16, 16.0f, 1.0f, false);
        expect("min NEAREST", state(0, 1, 1.0f), 16, 16.0f, 1.0f, false);
        expect("min NEAREST_MIPMAP_NEAREST", state(2, 1, 1.0f), 16, 16.0f, 1.0f, false);
        expect("min NEAREST_MIPMAP_LINEAR", state(4, 1, 1.0f), 16, 16.0f, 1.0f, false);
        expect("mag NEAREST", state(5, 0, 1.0f), 16, 16.0f, 1.0f, false);
        expect("mag NEAREST, game 4", state(5, 0, 4.0f), 16, 16.0f, 4.0f, false);
        expect("depth compare", state(5, 1, 1.0f, 1), 16, 16.0f, 1.0f, false);
        expect("reduction MIN", state(5, 1, 1.0f, 0, 1), 16, 16.0f, 1.0f, false);
        expect("reduction MAX", state(5, 1, 1.0f, 0, 2), 16, 16.0f, 1.0f, false);
        expect("an unknown min filter", state(9, 1, 1.0f), 16, 16.0f, 1.0f, false);
        expect("the plain sampler of a handle with no state (all zero)", std::array<u8, 48>{}, 16, 16.0f, 1.0f, false);
        check("anisotropy: a NEAREST filter, a LINEAR minification without mipmaps, a NEAREST magnification, a depth compare and a min or max reduction each keep the game's own value even at 16x", wrong.empty(), wrong);
        wrong.clear();
        expect("limit 8, level 16", world, 16, 8.0f, 8.0f, true);
        expect("limit 8, level 2", world, 2, 8.0f, 2.0f, true);
        expect("limit 2, game 4, level 16: never lowered", world4, 16, 2.0f, 4.0f, true);
        expect("limit 1, level 16: nothing to raise to", world, 16, 1.0f, 1.0f, true);
        expect("limit 1, game 4, level 16", world4, 16, 1.0f, 4.0f, true);
        check("anisotropy: the level is clamped to the device's limit and never below the game's own value (a limit under the game's 4 leaves the 4)", wrong.empty(), wrong);
        {  // the device accepts what the rule gives: a sampler of the world's kind at each level, with the effective value
            std::string refused;
            for (const u32 level : {2u, 4u, 8u, 16u}) {
                const nvn::SamplerAnisotropy a = nvn::effective_anisotropy(world.data(), level, device_max);
                VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
                info.magFilter = info.minFilter = VK_FILTER_LINEAR;
                info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
                info.addressModeU = info.addressModeV = info.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
                info.anisotropyEnable = a.raised ? VK_TRUE : VK_FALSE;
                info.maxAnisotropy = a.effective;
                info.maxLod = 1000.0f;
                VkSampler sampler = VK_NULL_HANDLE;
                const VkResult result = vkCreateSampler(vk().device, &info, nullptr, &sampler);
                if (result != VK_SUCCESS) refused += std::format(" {}x: result {}", level, static_cast<int>(result));
                if (sampler) vkDestroySampler(vk().device, sampler, nullptr);
            }
            check("anisotropy: the device makes a sampler at 2x, 4x, 8x and 16x (the effective value, clamped to its limit)", refused.empty(), std::format("limit {}{}", device_max, refused));
        }
        {  // the level in effect: set from any thread, 1 is off, a value above 16 is 16; put back as it was
            const u32 before = vk_anisotropic_filtering();
            std::string got;
            for (const u32 level : {16u, 4u, 1u, 0u, 3u, 99u}) {
                vk_set_anisotropic_filtering(level);
                got += std::format(" {}:{}", level, vk_anisotropic_filtering());
            }
            vk_set_anisotropic_filtering(before);
            check("anisotropy: vk_set_anisotropic_filtering takes 0 and 2 to 16 (1 is 0, more than 16 is 16) and vk_anisotropic_filtering returns it", got == " 16:16 4:4 1:0 0:0 3:3 99:16" && vk_anisotropic_filtering() == before, got);
        }
    }

    // ---- the device, queues and pools through the entries ---------------------------------------------------------------------------------
    const u64 device_builder = storage(64), device = storage(0x3000);
    call(c, "DeviceBuilderSetDefaults", {device_builder});
    call(c, "DeviceBuilderSetFlags", {device_builder, 5});
    check("nvnDeviceInitialize succeeds", call(c, "DeviceInitialize", {device, device_builder}) == 1);
    const u64 queue_builder = storage(64), queue = storage(256), queue2 = storage(256);
    call(c, "QueueBuilderSetDefaults", {queue_builder});
    call(c, "QueueBuilderSetDevice", {queue_builder, device});
    check("two NVN queues initialize (each with a timeline semaphore and a completion thread)", call(c, "QueueInitialize", {queue, queue_builder}) == 1 && call(c, "QueueInitialize", {queue2, queue_builder}) == 1 && vk_queue_count() >= 2);

    const u64 pool_builder = storage(64);
    auto make_pool = [&](u64 pool, u64 memory, u64 size, u32 flags) {
        call(c, "MemoryPoolBuilderSetDefaults", {pool_builder});
        call(c, "MemoryPoolBuilderSetDevice", {pool_builder, device});
        call(c, "MemoryPoolBuilderSetFlags", {pool_builder, flags});
        call(c, "MemoryPoolBuilderSetStorage", {pool_builder, memory, size});
        return call(c, "MemoryPoolInitialize", {pool, pool_builder});
    };
    // The scratch memory: command memory, two CPU-visible data pools, a pool the CPU may not access, a texture pool and a render-target pool.
    const u64 cmd_memory = pools, data_a = pools + 0x10000, data_b = pools + 0x90000, none_memory = pools + 0x110000, texture_memory = pools + 0x200000, target_memory = pools + 0x600000;
    constexpr u64 kCmdSize = 0x10000, kDataSize = 0x80000, kNoneSize = 0x20000, kTextureSize = 0x400000, kTargetSize = 0x200000;

    // The CPU_NO_ACCESS pool's initial contents are the guest's memory at the time the pool is made (the driver does not copy; sdk 0x456340): a pattern in the
    // first 16 KiB, zeros after it, and a second pattern in the block at 0x10000.
    fill_random(bytes_at(none_memory), 0x4000, 11);
    fill_random(bytes_at(none_memory + 0x10000), 0x2000, 12);

    const u64 cmd_pool = storage(256), pool_a = storage(256), pool_b = storage(256), pool_none = storage(256), pool_texture = storage(256), pool_target = storage(256);
    check("the memory pools initialize: command memory, two CPU-visible data pools, a CPU_NO_ACCESS pool, a texture pool and a render-target pool",
          make_pool(cmd_pool, cmd_memory, kCmdSize, 0x24) == 1 && make_pool(pool_a, data_a, kDataSize, 0x24) == 1 && make_pool(pool_b, data_b, kDataSize, 0x24) == 1 &&
              make_pool(pool_none, none_memory, kNoneSize, 0x9) == 1 && make_pool(pool_texture, texture_memory, kTextureSize, 0x20) == 1 && make_pool(pool_target, target_memory, kTargetSize, 0x20) == 1);
    NvnPool* a = nvn_object_at<NvnPool>(pool_a);
    NvnPool* b = nvn_object_at<NvnPool>(pool_b);
    NvnPool* none = nvn_object_at<NvnPool>(pool_none);
    const u64 gpu_a = a->gpu_base, gpu_b = b->gpu_base, gpu_none = none->gpu_base;
    check("a CPU-visible pool is the guest's own memory imported as one buffer (zero-copy, no staging)", a->vk && a->vk->host_visible && a->vk->imported != VK_NULL_HANDLE && a->vk->address != 0 && b->vk && b->vk->host_visible);
    check("a CPU_NO_ACCESS pool is device-local memory (not imported)", none->vk && !none->vk->host_visible && none->vk->allocation != nullptr);

    const u64 cmd = storage(256), control = storage(512), handles = storage(16);
    call(c, "CommandBufferInitialize", {cmd, device});
    // One recording: the commands `record` writes, submitted to `on` and finished (every timeline passed, every report written).
    auto run_on = [&](u64 on, const std::function<void()>& record) {
        call(c, "CommandBufferAddControlMemory", {cmd, control, 512});
        call(c, "CommandBufferAddCommandMemory", {cmd, cmd_pool, 0, kCmdSize});
        call(c, "CommandBufferBeginRecording", {cmd});
        record();
        *reinterpret_cast<u64*>(handles) = call(c, "CommandBufferEndRecording", {cmd});
        call(c, "QueueSubmitCommands", {on, 1, handles});
        call(c, "QueueFinish", {on});
    };
    auto run = [&](const std::function<void()>& record) { run_on(queue, record); };

    // ---- memory pools in both directions --------------------------------------------------------------------------------------------------
    {
        fill_random(bytes_at(data_a), 0x8000, 1);
        std::memset(bytes_at(data_b), 0xCD, 0x2000);
        run([&] { call(c, "CommandBufferCopyBufferToBuffer", {cmd, gpu_a, gpu_b + 0x100, 0x8000}); });
        check("pool, CPU to GPU to CPU: the GPU copied the bytes the CPU wrote into another pool and the CPU reads them there, no copy of the pools", std::memcmp(bytes_at(data_a), bytes_at(data_b + 0x100), 0x8000) == 0);
        std::memset(bytes_at(data_b + 0x10000), 0, 0x1000);
        run([&] { call(c, "CommandBufferClearBuffer", {cmd, gpu_b + 0x10000, 0x1000, 0xA5A5A5A5ull}); });
        bool filled = true;
        for (u32 i = 0; i < 0x1000 / 4; ++i) filled &= reinterpret_cast<u32*>(data_b + 0x10000)[i] == 0xA5A5A5A5u;
        check("pool, GPU to CPU: a GPU fill is read by the CPU in the same memory", filled);
        u8 update[64];
        fill_random(update, sizeof update, 3);
        std::memset(bytes_at(data_b + 0x11000), 0, 0x100);
        run([&] { call(c, "CommandBufferUpdateUniformBuffer", {cmd, gpu_b + 0x11000, 0x100, 0x10, 64, reinterpret_cast<u64>(update)}); });
        check("UpdateUniformBuffer writes its data at the buffer's offset on the GPU", std::memcmp(update, bytes_at(data_b + 0x11010), 64) == 0 && bytes_at(data_b + 0x11000)[0x0F] == 0 && bytes_at(data_b + 0x11050)[0] == 0);
        // the CPU_NO_ACCESS pool: pattern, zeros, pattern
        std::memset(bytes_at(data_b + 0x20000), 0xFF, 0x8000);
        run([&] {
            call(c, "CommandBufferCopyBufferToBuffer", {cmd, gpu_none, gpu_b + 0x20000, 0x4000});
            call(c, "CommandBufferCopyBufferToBuffer", {cmd, gpu_none + 0x8000, gpu_b + 0x24000, 0x2000});
            call(c, "CommandBufferCopyBufferToBuffer", {cmd, gpu_none + 0x10000, gpu_b + 0x26000, 0x2000});
        });
        bool zeros = true;
        for (u32 i = 0; i < 0x2000; ++i) zeros &= bytes_at(data_b + 0x24000)[i] == 0;
        check("a CPU_NO_ACCESS pool starts with the guest's memory (the first pattern, zeros, the second pattern), as the driver leaves it",
              std::memcmp(bytes_at(none_memory), bytes_at(data_b + 0x20000), 0x4000) == 0 && zeros && std::memcmp(bytes_at(none_memory + 0x10000), bytes_at(data_b + 0x26000), 0x2000) == 0,
              std::format("{} bytes copied at pool creation", vk_counter(kVcPoolInitialBytes)));
        // A CPU write to the memory behind that pool after its contents were taken is found by the write watch (the device-local copy would not have it).
        {
            const auto pages_written = [] {
                JsonWriter w;
                w.begin_object();
                vk_pools_write_report(w);
                w.end_object();
                const std::string text = w.text();
                const size_t at = text.find("\"pages_written\": ");
                return at == std::string::npos ? ~u64{0} : static_cast<u64>(std::strtoull(text.c_str() + at + 17, nullptr, 10));
            };
            const u64 before = pages_written();
            bytes_at(none_memory + 0x6000)[0] ^= 1;
            const u64 after = pages_written();
            check("a CPU write to the memory behind a CPU_NO_ACCESS pool after its contents were copied is counted (the device-local copy does not have it)", before == 0 && after == 1,
                  std::format("{} pages before the write, {} after", before, after));
        }
        const u64 draws_before = vk_counter(kVcDrawsNotRendered);
        run([&] {
            call(c, "CommandBufferDrawArrays", {cmd, 4, 0, 3});
            call(c, "CommandBufferDrawArrays", {cmd, 4, 0, 3});
            call(c, "CommandBufferDispatchCompute", {cmd, 1, 1, 1});
        });
        check("draws and dispatches are counted, not executed (draws_not_rendered, dispatches_not_rendered)", vk_counter(kVcDrawsNotRendered) == draws_before + 2 && vk_counter(kVcDispatchesNotRendered) >= 1);
    }

    // ---- the deswizzle: every texel of every level against the CPU's block-linear rule --------------------------------------------------------
    const u64 view_storage = storage(64), region_storage = storage(64), color_storage = storage(64), texture_builder = storage(128);
    struct Made {
        u64 storage = 0;
        NvnTexture* texture = nullptr;
        u64 offset = 0, size = 0;
    };
    u64 texture_next = 0, target_next = 0;
    auto make_texture = [&](u64 pool, u64& next, u32 target, u32 format, u32 w, u32 h, u32 d, u32 levels, u32 flags, u32 stride = 0, u32 samples = 0) -> Made {
        call(c, "TextureBuilderSetDefaults", {texture_builder});
        call(c, "TextureBuilderSetDevice", {texture_builder, device});
        call(c, "TextureBuilderSetTarget", {texture_builder, target});
        call(c, "TextureBuilderSetFormat", {texture_builder, format});
        if (target == 2 || target == 4 || target == 6) call(c, "TextureBuilderSetSize3D", {texture_builder, w, h, d});
        else call(c, "TextureBuilderSetSize2D", {texture_builder, w, h});
        if (samples) call(c, "TextureBuilderSetSamples", {texture_builder, samples});
        call(c, "TextureBuilderSetLevels", {texture_builder, levels});
        if (stride) call(c, "TextureBuilderSetStride", {texture_builder, stride});
        call(c, "TextureBuilderSetFlags", {texture_builder, flags});
        const u64 size = call(c, "TextureBuilderGetStorageSize", {texture_builder}), alignment = std::max<u64>(call(c, "TextureBuilderGetStorageAlignment", {texture_builder}), 0x1000);
        const NvnPool* p = nvn_object_at<NvnPool>(pool);
        if (next + roundup(size, alignment) > p->size) next = 0;
        const u64 offset = roundup(next, alignment);
        next = offset + roundup(size, 0x1000);
        call(c, "TextureBuilderSetStorage", {texture_builder, pool, offset});
        Made m;
        m.storage = storage(256);
        m.offset = offset;
        m.size = size;
        if (call(c, "TextureInitialize", {m.storage, texture_builder}) != 1) return m;
        m.texture = nvn_object_at<NvnTexture>(m.storage);
        return m;
    };
    auto set_view_level = [&](u32 level) {
        call(c, "TextureViewSetDefaults", {view_storage});
        call(c, "TextureViewSetLevels", {view_storage, level, 1});
    };
    auto set_region = [&](const Region& r) { *reinterpret_cast<Region*>(region_storage) = r; };

    const Case cases[] = {
        {"R8 61x37, 4 levels (1 byte per texel)", 1, 1, 61, 37, 1, 4},
        {"RG8 100x60, 3 levels (2 bytes)", 1, 13, 100, 60, 1, 3},
        {"RGBA8 128x128, 8 levels (4 bytes)", 1, 37, 128, 128, 1, 8},
        {"RGBA8 33x17, 3 levels", 1, 37, 33, 17, 1, 3},
        {"RGBA8 16x300, 3 levels (tall blocks)", 1, 37, 16, 300, 1, 3},
        {"RGBA16F 70x45, 3 levels (8 bytes)", 1, 41, 70, 45, 1, 3},
        {"RGBA32F 37x20, 3 levels (16 bytes)", 1, 46, 37, 20, 1, 3},
        {"BC1 100x60, 5 levels (8-byte blocks)", 1, 66, 100, 60, 1, 5},
        {"BC3 64x64, 4 levels (16-byte blocks)", 1, 68, 64, 64, 1, 4},
        {"BC7 90x50, 4 levels (16-byte blocks)", 1, 77, 90, 50, 1, 4},
        {"RGBA8 2D array 32x32 with 5 layers, 3 levels", 4, 37, 32, 32, 5, 3},
        {"R8 2D array 20x20 with 3 layers, 2 levels", 4, 1, 20, 20, 3, 2},
        {"RGBA8 3D 24x16x10, 3 levels", 2, 37, 24, 16, 10, 3},
        {"R8 3D 40x40x40, 4 levels", 2, 1, 40, 40, 40, 4},
    };
    constexpr u64 kOutput = 0x40000;  // where the read-back of a case begins in the second data pool
    {
        u64 offset = 0;
        Made linear = make_texture(pool_texture, offset, 1, 37, 8, 8, 1, 1, 0x10, 64);
        offset = 0;
        Made srgb = make_texture(pool_texture, offset, 1, 56, 8, 8, 1, 1, 0x10, 64);
        offset = 0;
        Made padded = make_texture(pool_texture, offset, 1, 37, 8, 8, 1, 1, 0x10, 128);
        bool formats = false, strides = false;
        if (linear.texture && srgb.texture && padded.texture) {
            VkViewInfo view{};
            view.sampled = true;
            auto& image = vk_texture_image(*linear.texture);
            formats = &vk_texture_image(*srgb.texture) == &image && vk_texture_view(*linear.texture, view) != vk_texture_view(*srgb.texture, view);
            strides = &vk_texture_image(*padded.texture) != &image;
        }
        check("UNORM and sRGB aliases share storage and use distinct default views", formats);
        check("linear textures with different row pitches have separate images", strides);
        for (const Made& m : {linear, srgb, padded}) if (m.texture) call(c, "TextureFinalize", {m.storage});
    }
    // The first destination write covers a whole mip, while another mip still needs its pool contents.
    for (bool host_visible : {false, true}) {
        u64 offset = 0;
        Made m = make_texture(host_visible ? pool_texture : pool_none, offset, 1, 37, 8, 8, 1, 2, 0);
        bool correct = m.texture != nullptr;
        if (correct) {
            u8* original = bytes_at((host_visible ? texture_memory : none_memory) + m.offset);
            if (host_visible) fill_random(original, m.size, 17);
            const std::vector<u8> initial(original, original + m.size);
            const float red[4]{1, 0, 0, 1};
            std::memcpy(bytes_at(color_storage), red, sizeof red);
            run([&] {
                call(c, "CommandBufferSetCopyRowStride", {cmd, 0});
                call(c, "CommandBufferSetCopyImageStride", {cmd, 0});
                set_view_level(1);
                set_region({0, 0, 0, 4, 4, 1});
                call(c, "CommandBufferClearTexture", {cmd, m.storage, view_storage, region_storage, color_storage, 0xF});
                call(c, "CommandBufferClearBuffer", {cmd, m.texture->pool->gpu_base + 0x18000, 4, 0x12345678});
                call(c, "CommandBufferCopyTextureToBuffer", {cmd, m.storage, view_storage, region_storage, gpu_b + kOutput + 256, 0});
                set_view_level(0);
                set_region({0, 0, 0, 8, 8, 1});
                call(c, "CommandBufferCopyTextureToBuffer", {cmd, m.storage, view_storage, region_storage, gpu_b + kOutput, 0});
            });
            const u8* out = bytes_at(data_b + kOutput);
            for (unsigned y = 0; y < 8; ++y) for (unsigned x = 0; x < 32; ++x)
                correct &= out[y * 32 + x] == initial[nvn_block_linear_offset(1, 37, 8, 8, 1, 0, x, y, 0)];
            const auto* mip = reinterpret_cast<const u32*>(out + 256);
            correct &= std::all_of(mip, mip + 16, [](u32 pixel) { return pixel == 0xFF0000FF; });
            if (host_visible) {
                original[0] ^= 1;  // edit level 0 after the GPU wrote level 1
                std::memset(bytes_at(data_b + kOutput + 256), 0, 64);
                run([&] {
                    set_view_level(1);
                    set_region({0, 0, 0, 4, 4, 1});
                    call(c, "CommandBufferCopyTextureToBuffer", {cmd, m.storage, view_storage, region_storage, gpu_b + kOutput + 256, 0});
                });
                correct &= std::all_of(mip, mip + 16, [](u32 pixel) { return pixel == 0xFF0000FF; });
            }
            call(c, "TextureFinalize", {m.storage});
        }
        check(host_visible ? "first mip clear preserves both levels in a CPU-visible pool" : "first mip clear preserves both levels in a device-local pool", correct);
    }
    for (const Case& cs : cases) {
        Made m = make_texture(pool_texture, texture_next, cs.target, cs.format, cs.w, cs.h, cs.d, cs.levels, 0);
        if (!m.texture) {
            check(std::string("deswizzle, ") + cs.name, false, "the texture did not initialize");
            continue;
        }
        const bool array = cs.target == 4, three_d = cs.target == 2;
        const u32 max_dim = std::max({cs.w, cs.h, three_d ? cs.d : 1u});
        const u32 levels = std::min<u32>(cs.levels, std::bit_width(max_dim));
        VkTextureLayout layout;
        std::string why;
        if (!vk_texture_layout(cs.target, cs.format, cs.w, cs.h, cs.d, levels, layout, why)) {
            check(std::string("deswizzle, ") + cs.name, false, why);
            continue;
        }
        const u32 layers = array ? cs.d : 1;
        u8* texture_bytes = bytes_at(texture_memory + m.offset);
        fill_random(texture_bytes, m.size, 100 + cs.format + cs.w);
        const u32 bytes = [&] {
            u32 bw, bh, bb;
            nvn_format_block(cs.format, &bw, &bh, &bb);
            return bb;
        }();
        u64 total_out = 0;
        std::vector<u64> out_offsets;
        for (const VkLevelGeometry& g : layout.levels) {
            out_offsets.push_back(total_out);
            total_out += u64{g.width_blocks} * bytes * g.height_blocks * g.depth * layers;
        }
        if (total_out > 0x40000) {
            check(std::string("deswizzle, ") + cs.name, false, std::format("the read-back needs {} bytes, the scratch pool has {}", total_out, 0x40000));
            continue;
        }
        std::memset(bytes_at(data_b + kOutput), 0xCD, total_out);
        const u64 uploads_before = vk_counter(kVcUploads);
        run([&] {
            call(c, "CommandBufferSetCopyRowStride", {cmd, 0});
            call(c, "CommandBufferSetCopyImageStride", {cmd, 0});
            for (u32 level = 0; level < levels; ++level) {
                const VkLevelGeometry& g = layout.levels[level];
                set_view_level(level);
                set_region({0, 0, 0, static_cast<s32>(g.width), static_cast<s32>(g.height), static_cast<s32>(array ? layers : g.depth)});
                call(c, "CommandBufferCopyTextureToBuffer", {cmd, m.storage, view_storage, region_storage, gpu_b + kOutput + out_offsets[level], 0});
            }
        });
        u64 differing = 0, compared = 0;
        std::string detail;
        for (u32 level = 0; level < levels && differing == 0; ++level) {
            const VkLevelGeometry& g = layout.levels[level];
            const u64 row_bytes = u64{g.width_blocks} * bytes;
            const u8* out = bytes_at(data_b + kOutput + out_offsets[level]);
            for (u32 layer = 0; layer < layers && differing == 0; ++layer)
                for (u32 z = 0; z < g.depth && differing == 0; ++z)
                    for (u32 row = 0; row < g.height_blocks && differing == 0; ++row)
                        for (u64 x = 0; x < row_bytes; ++x) {
                            const u64 source = g.source_offset + layer * layout.layer_stride + nvn_block_linear_offset(cs.target, cs.format, cs.w, cs.h, cs.d, level, x, row, z);
                            const u64 index = ((u64{layer} * g.depth + z) * g.height_blocks + row) * row_bytes + x;
                            ++compared;
                            if (texture_bytes[source] != out[index]) {
                                ++differing;
                                detail = std::format("level {} layer {} slice {} row {} byte {}: GPU 0x{:02x}, CPU rule 0x{:02x}", level, layer, z, row, x, out[index], texture_bytes[source]);
                                break;
                            }
                        }
        }
        const bool size_ok = layout.source_bytes == m.size || layout.source_bytes < m.size;
        check(std::string("deswizzle, ") + cs.name + ": every texel of every level and layer equals the CPU block-linear read", differing == 0 && size_ok && vk_counter(kVcUploads) == uploads_before + 1,
              differing ? detail : std::format("{} bytes compared, one upload, the rule's size {} against the driver's {}", compared, layout.source_bytes, m.size));
        call(c, "TextureFinalize", {m.storage});
    }

    // ---- ASTC: the GPU decode against the CPU reference, byte for byte ------------------------------------------------------------------------------
    // The textures the game uses are 6x6, 8x8 and 8x6, sRGB and UNORM. Each texture here is 128 x 128 blocks cropped by a few texels (so the last block row and
    // column are partial), three levels, filled with synthetic blocks (astc.h: every valid block mode of the footprint, void extents, random bits) at the
    // block-linear offsets, uploaded through the same path a draw takes and read back from the image.
    {
        struct AstcFormat {
            u32 id, bw, bh;
            bool srgb;
        };
        std::vector<AstcFormat> astc_formats;
        for (u32 id = 81; id < 160; ++id) {
            const u8* entry = nvn_format_entry(id);
            if (!entry || entry[16] != 16) continue;
            const u32 fw = entry[8], fh = entry[9];
            if ((fw == 6 && fh == 6) || (fw == 8 && fh == 8) || (fw == 8 && fh == 6)) astc_formats.push_back({id, fw, fh, entry[18] != 0});
        }
        check("the driver's format table has ASTC 6x6, 8x8 and 8x6 in sRGB and UNORM", astc_formats.size() == 6, std::format("{} formats", astc_formats.size()));
        VkQueueData& vq = *nvn_object_at<NvnQueue>(queue)->vk;
        for (u32 pass = 0; pass < 2; ++pass) {  // pass 0: sRGB, pass 1: UNORM
            u64 blocks_total = 0, mismatches = 0, uploads_ok = 0;
            double decode_ms = 0;
            AstcCoverage coverage;
            std::string detail, missing;
            for (const AstcFormat& f : astc_formats) {
                if (f.srgb != (pass == 0)) continue;
                AstcSynthetic synthetic(f.bw, f.bh, 7 + f.bw * 16 + f.bh);
                AstcCoverage per_footprint;
                const u64 want = std::max<u64>(synthetic.modes().size() * 40, 40000);
                const u32 width = 128 * f.bw - 3, height = 128 * f.bh - 5;
                u64 made = 0;
                while (made < want) {
                    Made m = make_texture(pool_texture, texture_next, 1, f.id, width, height, 1, 3, 0);
                    if (!m.texture) {
                        detail = std::format("the ASTC texture of format {} did not initialize", f.id);
                        break;
                    }
                    VkTextureLayout layout;
                    std::string why;
                    if (!vk_texture_layout(1, f.id, width, height, 1, 3, layout, why)) {
                        detail = why;
                        break;
                    }
                    u8* texture_bytes = bytes_at(texture_memory + m.offset);
                    std::memset(texture_bytes, 0, m.size);
                    // the blocks of every level, at their block-linear places
                    std::vector<std::vector<u8>> level_blocks(layout.levels.size());
                    for (u32 level = 0; level < layout.levels.size(); ++level) {
                        const VkLevelGeometry& g = layout.levels[level];
                        level_blocks[level].resize(u64{g.width_blocks} * g.height_blocks * 16);
                        for (u32 by = 0; by < g.height_blocks; ++by)
                            for (u32 bx = 0; bx < g.width_blocks; ++bx) {
                                u8* block = &level_blocks[level][(u64{by} * g.width_blocks + bx) * 16];
                                const AstcBlockInfo info = synthetic.next(block);
                                per_footprint.add(info);
                                ++made;
                                for (u32 k = 0; k < 16; ++k) texture_bytes[g.source_offset + nvn_block_linear_offset(1, f.id, width, height, 1, level, u64{bx} * 16 + k, by, 0)] = block[k];
                            }
                    }
                    const u64 uploads_before = vk_counter(kVcUploads), decoded_before = vk_counter(kVcAstcBlocks);
                    u64 texel_bytes = 0;
                    std::vector<u64> texel_offsets;
                    for (const VkLevelGeometry& g : layout.levels) {
                        texel_offsets.push_back(texel_bytes);
                        texel_bytes += u64{g.width} * g.height * 4;
                    }
                    VkOwnedBuffer readback = vk_create_buffer(texel_bytes, VkBufferKind::Readback);
                    std::memset(readback.mapped, 0xCD, texel_bytes);
                    const auto started = std::chrono::steady_clock::now();
                    vk_texture_prepare(c, vq, *m.texture, VkTexUse::Source, false);
                    const VkImageRec& image = vk_texture_image(*m.texture);
                    VkCommandBuffer cb = vk_queue_cb(vq);
                    for (u32 level = 0; level < layout.levels.size(); ++level) {
                        VkBufferImageCopy2 region{VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
                        region.bufferOffset = texel_offsets[level];
                        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
                        region.imageExtent = {layout.levels[level].width, layout.levels[level].height, 1};
                        VkCopyImageToBufferInfo2 copy{VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2};
                        copy.srcImage = image.image;
                        copy.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
                        copy.dstBuffer = readback.buffer;
                        copy.regionCount = 1;
                        copy.pRegions = &region;
                        vkCmdCopyImageToBuffer2(cb, &copy);
                    }
                    VkMemoryBarrier2 to_host{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                    to_host.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                    to_host.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    to_host.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
                    to_host.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
                    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                    dependency.memoryBarrierCount = 1;
                    dependency.pMemoryBarriers = &to_host;
                    vkCmdPipelineBarrier2(cb, &dependency);
                    vk_queue_flush(vq);
                    vk_queue_finish(vq);
                    decode_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
                    uploads_ok += vk_counter(kVcUploads) == uploads_before + 1 && vk_counter(kVcAstcBlocks) > decoded_before ? 1 : 0;
                    // every texel of every level against the reference
                    const u8* gpu = static_cast<const u8*>(readback.mapped);
                    for (u32 level = 0; level < layout.levels.size() && mismatches < 8; ++level) {
                        const VkLevelGeometry& g = layout.levels[level];
                        for (u32 by = 0; by < g.height_blocks && mismatches < 8; ++by)
                            for (u32 bx = 0; bx < g.width_blocks && mismatches < 8; ++bx) {
                                const u8* block = &level_blocks[level][(u64{by} * g.width_blocks + bx) * 16];
                                u8 expect[12 * 12 * 4];
                                astc_decode_block(block, f.bw, f.bh, f.srgb, expect);
                                ++blocks_total;
                                for (u32 t = 0; t < f.bh; ++t)
                                    for (u32 s = 0; s < f.bw; ++s) {
                                        const u32 x = bx * f.bw + s, y = by * f.bh + t;
                                        if (x >= g.width || y >= g.height) continue;
                                        const u8* got = gpu + texel_offsets[level] + (u64{y} * g.width + x) * 4;
                                        if (std::memcmp(got, expect + (t * f.bw + s) * 4, 4) != 0) {
                                            if (mismatches++ == 0) {
                                                std::string hex;
                                                for (u32 k = 0; k < 16; ++k) hex += std::format("{:02x}", block[k]);
                                                detail = std::format("{}x{} {} level {} block ({}, {}) texel ({}, {}): GPU {:02x}{:02x}{:02x}{:02x}, reference {:02x}{:02x}{:02x}{:02x}; block {}", f.bw, f.bh, f.srgb ? "sRGB" : "UNORM", level, bx,
                                                                     by, s, t, got[0], got[1], got[2], got[3], expect[(t * f.bw + s) * 4], expect[(t * f.bw + s) * 4 + 1], expect[(t * f.bw + s) * 4 + 2], expect[(t * f.bw + s) * 4 + 3], hex);
                                            }
                                        }
                                    }
                            }
                    }
                    vk_destroy_buffer(readback);
                    call(c, "TextureFinalize", {m.storage});
                    if (mismatches) break;
                }
                if (const std::string p = per_footprint.problems(synthetic.modes()); !p.empty()) missing += std::format(" [{}x{}:{}]", f.bw, f.bh, p);
                coverage.blocks += per_footprint.blocks;
                coverage.valid += per_footprint.valid;
                coverage.invalid += per_footprint.invalid;
                coverage.hdr += per_footprint.hdr;
                coverage.void_extents += per_footprint.void_extents;
                coverage.dual += per_footprint.dual;
                for (u32 p = 0; p < 5; ++p) coverage.partitions[p] += per_footprint.partitions[p];
                for (u32 m = 0; m < 16; ++m) coverage.cem[m] += per_footprint.cem[m];
            }
            check(std::string("ASTC ") + (pass == 0 ? "sRGB" : "UNORM") + ": the GPU decode of 6x6, 8x8 and 8x6 textures (3 levels, cropped) is the reference's, every byte, over every valid block mode",
                  mismatches == 0 && detail.empty() && missing.empty() && uploads_ok > 0,
                  mismatches || !detail.empty() || !missing.empty() ? detail + missing : std::format("{} blocks compared in {} uploads, {:.0f} ms of upload, decode and readback; {}", blocks_total, uploads_ok, decode_ms, coverage.summary()));
        }
    }

    // ---- the write watch: upload again after a CPU write, not otherwise -------------------------------------------------------------------------
    {
        Made m = make_texture(pool_texture, texture_next, 1, 37, 64, 64, 1, 1, 0);
        u8* texture_bytes = bytes_at(texture_memory + m.offset);
        fill_random(texture_bytes, m.size, 77);
        std::vector<u8> expected(64 * 64 * 4);
        auto read_back = [&] {
            std::memset(bytes_at(data_b + kOutput), 0xCD, expected.size());
            run([&] {
                set_view_level(0);
                set_region({0, 0, 0, 64, 64, 1});
                call(c, "CommandBufferSetCopyRowStride", {cmd, 0});
                call(c, "CommandBufferSetCopyImageStride", {cmd, 0});
                call(c, "CommandBufferCopyTextureToBuffer", {cmd, m.storage, view_storage, region_storage, gpu_b + kOutput, 0});
            });
            std::memcpy(expected.data(), bytes_at(data_b + kOutput), expected.size());
        };
        const u64 uploads0 = vk_counter(kVcUploads), clean0 = vk_counter(kVcUploadsSkippedClean), checks0 = vk_counter(kVcWriteWatchChecks);
        read_back();
        const std::vector<u8> first = expected;
        read_back();
        const u64 uploads1 = vk_counter(kVcUploads), clean1 = vk_counter(kVcUploadsSkippedClean);
        check("write watch: reading an unchanged texture again uploads nothing", uploads1 == uploads0 + 1 && clean1 == clean0 + 1 && first == expected,
              std::format("{} upload(s), {} skipped clean", uploads1 - uploads0, clean1 - clean0));
        // The CPU writes a byte inside the texture: the next use uploads again and sees it. (Texel (0,0) is at storage offset 0.)
        texture_bytes[0] ^= 0x5A;
        read_back();
        const u64 uploads2 = vk_counter(kVcUploads);
        check("write watch: a CPU write inside the texture's pages uploads it again and the GPU sees the new byte", uploads2 == uploads1 + 1 && expected[0] == texture_bytes[0] && expected[0] != first[0],
              std::format("{} upload(s) after the write", uploads2 - uploads1));
        // A write elsewhere in the pool (another page) does not.
        bytes_at(texture_memory + (m.offset + 0x100000) % kTextureSize)[0] ^= 0xFF;  // a megabyte away from the texture
        read_back();
        const u64 uploads3 = vk_counter(kVcUploads);
        check("write watch: a CPU write to other pages of the pool uploads nothing", uploads3 == uploads2, std::format("{} upload(s)", uploads3 - uploads2));
        // The cost of one check of a 4 MiB pool (every page was queried): the OS call plus the page versions.
        const auto t0 = std::chrono::steady_clock::now();
        constexpr int kRounds = 200;
        VkPoolData& pool_data = vk_pool_data(*nvn_object_at<NvnPool>(pool_texture));
        for (int i = 0; i < kRounds; ++i) vk_pool_sync_writes(pool_data);
        const double micros = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kRounds;
        check("write watch: one check of the 4 MiB texture pool (GetWriteWatch with reset, no writes)", vk_counter(kVcWriteWatchChecks) > checks0, std::format("{:.1f} microseconds per check", micros));
        vk_measurement(std::format("self-test: one write-watch check of a 4 MiB pool (GetWriteWatch with reset, nothing written) takes {:.1f} microseconds, over {} checks", micros, kRounds));
        call(c, "TextureFinalize", {m.storage});
    }

    // ---- the textures the game does not make: declared block shapes, GPU writes in memory the CPU sees, linear targets, 1D arrays, views and images of shared memory ----------------
    {
        VkQueueData& vq = *nvn_object_at<NvnQueue>(queue)->vk;
        u8* const memory = bytes_at(texture_memory);
        const auto finalize = [&](std::initializer_list<Made> list) {
            for (const Made& m : list)
                if (m.texture) call(c, "TextureFinalize", {m.storage});
        };
        const auto at_start = [&](u32 target, u32 format, u32 w, u32 h, u32 flags, u32 stride = 0) {  // at the start of the CPU-visible texture pool
            u64 start = 0;
            return make_texture(pool_texture, start, target, format, w, h, 1, 1, flags, stride);
        };
        const auto gpu_read = [&](const Made& m, s32 w, s32 h) {
            std::memset(bytes_at(data_b + kOutput), 0xCD, static_cast<size_t>(w * h * 4));
            run([&] {
                call(c, "CommandBufferSetCopyRowStride", {cmd, 0});
                call(c, "CommandBufferSetCopyImageStride", {cmd, 0});
                set_view_level(0);
                set_region({0, 0, 0, w, h, 1});
                call(c, "CommandBufferCopyTextureToBuffer", {cmd, m.storage, view_storage, region_storage, gpu_b + kOutput, 0});
            });
            const u32* out = reinterpret_cast<const u32*>(data_b + kOutput);
            return std::vector<u32>(out, out + w * h);
        };
        const u64 cpu_side = data_a + 0x60000;
        const auto cpu_read = [&](const Made& m, s32 w, s32 h) {
            std::memset(bytes_at(cpu_side), 0xCD, static_cast<size_t>(w * h * 4));
            set_region({0, 0, 0, w, h, 1});
            call(c, "TextureReadTexels", {m.storage, 0, region_storage, cpu_side});
            const u32* out = reinterpret_cast<const u32*>(cpu_side);
            return std::vector<u32>(out, out + w * h);
        };
        {
            // 32x40 RGBA8 is two GOBs across and five down: the driver picks blocks of four GOBs, this file declares eight. Both need 8 KiB, so nothing but the order of the GOBs differs.
            const u64 packaged = storage(16);
            const auto declared = [&](u32 tall_log2) {
                Made m = at_start(1, 37, 32, 40, 0);  // (it leaves the builder as it was set)
                finalize({m});
                *reinterpret_cast<u32*>(packaged) = tall_log2;
                call(c, "TextureBuilderSetPackagedTextureLayout", {texture_builder, packaged});
                m.size = call(c, "TextureBuilderGetStorageSize", {texture_builder});
                m.texture = call(c, "TextureInitialize", {m.storage, texture_builder}) == 1 ? nvn_object_at<NvnTexture>(m.storage) : nullptr;
                return m;
            };
            const Made usual = declared(2);
            check("a file that declares the driver's own block shape leaves the texture as it is without one", usual.texture && usual.texture->block_shape == 0);
            finalize({usual});
            const Made tall = declared(3);
            std::string detail = "the texture did not initialize";
            if (tall.texture) {
                fill_random(memory + tall.offset, tall.size, 91);
                const std::vector<u32> gpu = gpu_read(tall, 32, 40), cpu = cpu_read(tall, 32, 40);
                detail.clear();
                for (u32 y = 0; y < 40 && detail.empty(); ++y)
                    for (u32 x = 0; x < 32 && detail.empty(); ++x) {
                        u32 want;  // eight GOBs down each column, then the next column; inside a GOB as in a texture of one
                        std::memcpy(&want, memory + tall.offset + (x / 16 * 8 + y / 8) * 512 + nvn_block_linear_offset(1, 37, 16, 8, 1, 0, x % 16 * 4, y % 8, 0), 4);
                        if (gpu[y * 32 + x] != want || cpu[y * 32 + x] != want) detail = std::format("texel ({}, {}): GPU 0x{:08x}, ReadTexels 0x{:08x}, expected 0x{:08x}", x, y, gpu[y * 32 + x], cpu[y * 32 + x], want);
                    }
            }
            check("a texture whose file declares another block height than the driver's choice is read with it, by the GPU and by ReadTexels", detail.empty(), detail);
            finalize({tall});
        }
        {
            Made m = at_start(1, 37, 16, 16, 0);
            bool rendered = m.texture != nullptr, marked = rendered, copied = rendered, newer = rendered;
            if (m.texture) {
                fill_random(memory + m.offset, m.size, 92);
                const u64 targets = storage(16);
                *reinterpret_cast<u64*>(targets) = m.storage;
                const float red[4] = {1.0f, 0.0f, 0.0f, 1.0f};
                std::memcpy(bytes_at(color_storage), red, sizeof red);
                run([&] {
                    call(c, "CommandBufferSetRenderTargets", {cmd, 1, targets, 0, 0, 0});
                    call(c, "CommandBufferClearColor", {cmd, 0, color_storage, 0xF});
                    call(c, "CommandBufferSetRenderTargets", {cmd, 0, 0, 0, 0, 0});
                });
                const std::vector<u32> after = gpu_read(m, 16, 16);
                rendered = std::all_of(after.begin(), after.end(), [](u32 p) { return p == 0xFF0000FFu; });
                finalize({m});
                m = at_start(1, 37, 16, 16, 0);
                gpu_read(m, 16, 16);  // uploaded and clean: a dispatch that writes it still has to say so
                marked = vk_texture_needs_prepare(*m.texture, VkTexUse::Dest);
                vk_texture_prepare(c, vq, *m.texture, VkTexUse::Dest, false);
                marked &= vk_texture_image(*m.texture).rendered && !vk_texture_needs_prepare(*m.texture, VkTexUse::Dest);
                vk_queue_flush(vq);
                vk_queue_finish(vq);
                std::vector<u32> by_gpu(256), by_cpu(256);
                for (u32 i = 0; i < 256; ++i) by_gpu[i] = 0x11000000u + i, by_cpu[i] = 0x22000000u + i;
                const auto gpu_write = [&] {
                    std::memcpy(bytes_at(data_a + 0x28000), by_gpu.data(), 1024);
                    run([&] {
                        call(c, "CommandBufferSetCopyRowStride", {cmd, 0});
                        call(c, "CommandBufferSetCopyImageStride", {cmd, 0});
                        set_region({0, 0, 0, 16, 16, 1});
                        call(c, "CommandBufferCopyBufferToTexture", {cmd, gpu_a + 0x28000, m.storage, 0, region_storage, 0});
                    });
                };
                gpu_write();
                copied = cpu_read(m, 16, 16) == by_gpu;
                // A one-texel edit must leave the other 255 GPU-written texels intact, including those on the same write-watch page.
                std::memcpy(bytes_at(cpu_side + 0x1000), by_cpu.data(), 4);
                set_region({0, 0, 0, 1, 1, 1});
                call(c, "TextureWriteTexels", {m.storage, 0, region_storage, cpu_side + 0x1000});
                auto mixed = by_gpu;
                mixed[0] = by_cpu[0];
                newer = cpu_read(m, 16, 16) == mixed && gpu_read(m, 16, 16) == mixed;
                std::memcpy(bytes_at(cpu_side + 0x1000), by_cpu.data(), 1024);
                set_region({0, 0, 0, 16, 16, 1});
                call(c, "TextureWriteTexels", {m.storage, 0, region_storage, cpu_side + 0x1000});
                newer &= cpu_read(m, 16, 16) == by_cpu && gpu_read(m, 16, 16) == by_cpu;
                gpu_write();
                copied &= cpu_read(m, 16, 16) == by_gpu;
            }
            check("a target in memory the CPU sees keeps what was rendered when it is read next", rendered);
            check("the first GPU write into a clean texture the CPU can read is noted, and only the first", marked);
            check("ReadTexels gives what the GPU copied into a texture", copied);
            check("ReadTexels and the GPU preserve untouched texels across partial and full WriteTexels after the GPU's copy", newer);
            finalize({m});
        }
        {
            const Made linear = at_start(1, 37, 8, 8, 0x40, 64);
            bool rows = linear.texture != nullptr;
            if (rows) {
                fill_random(memory + linear.offset, linear.size, 93);
                const std::vector<u32> got = gpu_read(linear, 8, 8);
                for (u32 y = 0; y < 8; ++y) rows &= std::memcmp(&got[y * 8], memory + linear.offset + y * 64, 32) == 0;
            }
            check("a linear texture that is a render target (flag 0x40 alone) is read row by row", rows);
            finalize({linear});
        }
        {
            const Made lines = at_start(3, 37, 16, 4, 0);
            bool layers = lines.texture != nullptr;
            if (layers) {
                const VkImageRec& image = vk_texture_image(*lines.texture);
                layers = image.layers == 4 && image.nvn_height == 1 && call(c, "TextureGetHeight", {lines.storage}) == 4;
                fill_random(memory + lines.offset, lines.size, 94);
                const std::vector<u32> got = gpu_read(lines, 16, 4);
                for (u32 layer = 0; layer < 4; ++layer)
                    for (u32 x = 0; x < 16; ++x) layers &= std::memcmp(&got[layer * 16 + x], memory + lines.offset + layer * 512 + nvn_block_linear_offset(1, 37, 16, 1, 1, 0, x * 4, 0, 0), 4) == 0;
            }
            check("a 1D array has as many layers as its height, one GOB apart, and the getter keeps the height", layers);
            finalize({lines});
        }
        {
            const Made astc = at_start(1, 128, 16, 16, 0);
            bool distinct = astc.texture != nullptr;
            if (distinct) {
                VkViewInfo own, unorm, srgb;
                own.sampled = unorm.sampled = srgb.sampled = true;
                unorm.format = 128;
                srgb.format = 142;
                distinct = vk_texture_view(*astc.texture, own) == vk_texture_view(*astc.texture, unorm) && vk_texture_view(*astc.texture, own) != vk_texture_view(*astc.texture, srgb);
            }
            check("the UNORM and sRGB views of an ASTC texture are different views", distinct);
            finalize({astc});
        }
        {
            u64 start = 0;
            const Made srgb = make_texture(pool_target, start, 1, 56, 16, 16, 1, 1, 0x8);
            start = 0;
            const Made unorm = make_texture(pool_target, start, 1, 37, 16, 16, 1, 1, 0x8);
            bool storage_use = srgb.texture && unorm.texture;
            if (storage_use) {
                const VkImageRec& image = vk_texture_image(*srgb.texture);  // made as sRGB
                storage_use = &vk_texture_image(*unorm.texture) == &image && (image.usage & VK_IMAGE_USAGE_STORAGE_BIT);
                vk_texture_view(*srgb.texture, VkViewInfo{});
                vk_texture_view(*unorm.texture, VkViewInfo{});
            }
            check("an image first made as an sRGB target can be bound as a UNORM storage image", storage_use);
            finalize({srgb, unorm});
        }
        {
            u64 start = 0, inside = 0x1000, apart = 0x10000;
            const Made large = make_texture(pool_none, start, 1, 37, 64, 64, 1, 1, 0);
            const Made small = make_texture(pool_none, inside, 1, 37, 16, 16, 1, 1, 0), other = make_texture(pool_none, apart, 1, 37, 16, 16, 1, 1, 0);
            bool counted = large.texture && small.texture && other.texture;
            if (counted) {
                const auto clear = [&](const Made& m, s32 side, float green) {
                    const float color[4] = {1.0f - green, green, 0.0f, 1.0f};
                    std::memcpy(bytes_at(color_storage), color, sizeof color);
                    set_region({0, 0, 0, side, side, 1});
                    run([&] { call(c, "CommandBufferClearTexture", {cmd, m.storage, 0, region_storage, color_storage, 0xF}); });
                };
                run([&] { call(c, "CommandBufferClearBuffer", {cmd, gpu_none, large.size, 0x12345678}); });
                clear(large, 1, 1.0f);
                auto pixels = gpu_read(large, 64, 64);
                counted &= pixels[0] == 0xff00ff00 && std::count(pixels.begin(), pixels.end(), 0x12345678u) == 4095;
                clear(large, 64, 0.0f);
                const u64 before = vk_counter(kVcOverlappingImages);
                vk_texture_image(*other.texture);
                counted &= vk_counter(kVcOverlappingImages) == before;
                vk_texture_image(*small.texture);
                counted &= vk_counter(kVcOverlappingImages) == before + 1;
                counted &= gpu_read(small, 16, 16) == std::vector<u32>(256, 0xff0000ff);
                clear(small, 1, 1.0f);
                pixels = gpu_read(large, 64, 64);
                counted &= std::count(pixels.begin(), pixels.end(), 0xff0000ffu) == 4095 && std::count(pixels.begin(), pixels.end(), 0xff00ff00u) == 1;
            }
            check("a partial clear preserves device-local bytes and differently shaped overlapping images see each other's writes", counted);
            finalize({large, small, other});
        }
        {
            texel::Desc depth, color;
            const bool described = texel::describe(VK_FORMAT_D32_SFLOAT, depth) && texel::describe(VK_FORMAT_R32_SFLOAT, color);
            check("the preview of a float depth format shows the stored depth, that of a float colour format v / (1 + v)",
                  described && texel::preview_byte(1.0f, depth.kind, texel::preview_as_float(VK_FORMAT_D32_SFLOAT, depth)) == 255 && texel::preview_byte(1.0f, color.kind, texel::preview_as_float(VK_FORMAT_R32_SFLOAT, color)) == 128);
        }
    }

    // ---- clears and copies that execute on the GPU, read back -----------------------------------------------------------------------------------
    {
        constexpr u32 kSize = 64;
        Made rt = make_texture(pool_target, target_next, 1, 37, kSize, kSize, 1, 1, 0x8);
        Made rt2 = make_texture(pool_target, target_next, 1, 37, kSize, kSize, 1, 1, 0x8);
        if (!rt.texture || !rt2.texture) {
            check("clears: render-target textures initialize", false);
        } else {
            const u64 targets = storage(16);
            reinterpret_cast<u64*>(targets)[0] = rt.storage;
            auto read_texture = [&](const Made& m, std::vector<u32>& out) {
                std::memset(bytes_at(data_b + kOutput), 0xCD, kSize * kSize * 4);
                run([&] {
                    call(c, "CommandBufferSetCopyRowStride", {cmd, 0});
                    call(c, "CommandBufferSetCopyImageStride", {cmd, 0});
                    set_view_level(0);
                    set_region({0, 0, 0, kSize, kSize, 1});
                    call(c, "CommandBufferCopyTextureToBuffer", {cmd, m.storage, view_storage, region_storage, gpu_b + kOutput, 0});
                });
                out.resize(kSize * kSize);
                std::memcpy(out.data(), bytes_at(data_b + kOutput), kSize * kSize * 4);
            };
            const float red_ish[4] = {1.0f, 0.0f, 0.2f, 0.6f};  // 255, 0, 51, 153
            std::memcpy(bytes_at(color_storage), red_ish, 16);
            const u64 clears_before = vk_counter(kVcClears);
            run([&] {
                call(c, "CommandBufferSetRenderTargets", {cmd, 1, targets, 0, 0, 0});
                call(c, "CommandBufferClearColor", {cmd, 0, color_storage, 0xF});
            });
            std::vector<u32> pixels;
            read_texture(rt, pixels);
            const u32 red_value = 255u | (0u << 8) | (51u << 16) | (153u << 24);
            check("ClearColor of a render target executes on the GPU (64x64 RGBA8, every pixel)", std::all_of(pixels.begin(), pixels.end(), [&](u32 p) { return p == red_value; }) && vk_counter(kVcClears) > clears_before,
                  std::format("pixel 0 is 0x{:08x}, expected 0x{:08x}", pixels[0], red_value));
            // A scissored clear changes only its rectangle.
            const float green[4] = {0.0f, 1.0f, 0.0f, 1.0f};
            std::memcpy(bytes_at(color_storage), green, 16);
            run([&] {
                call(c, "CommandBufferSetRenderTargets", {cmd, 1, targets, 0, 0, 0});
                call(c, "CommandBufferSetScissor", {cmd, 8, 8, 16, 16});
                call(c, "CommandBufferClearColor", {cmd, 0, color_storage, 0xF});
            });
            read_texture(rt, pixels);
            const u32 green_value = 0u | (255u << 8) | (0u << 16) | (255u << 24);
            bool scissor_ok = true;
            for (u32 y = 0; y < kSize; ++y)
                for (u32 x = 0; x < kSize; ++x) scissor_ok &= pixels[y * kSize + x] == (x >= 8 && x < 24 && y >= 8 && y < 24 ? green_value : red_value);
            check("a clear under a scissor changes only the scissor's rectangle", scissor_ok);
            // The scissor is the queue's state: a change of targets and a new submit leave it, for the clears as for the draws.
            for (const bool white : {true, false}) {
                const float ones[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                std::memcpy(bytes_at(color_storage), white ? ones : green, 16);
                run([&] {
                    call(c, "CommandBufferSetRenderTargets", {cmd, 1, targets, 0, 0, 0});
                    call(c, "CommandBufferClearColor", {cmd, 0, color_storage, 0xF});
                });
                if (!white) break;  // (the rectangle is green again for the checks below)
                read_texture(rt, pixels);
                bool kept = true;
                for (u32 y = 0; y < kSize; ++y)
                    for (u32 x = 0; x < kSize; ++x) kept &= pixels[y * kSize + x] == (x >= 8 && x < 24 && y >= 8 && y < 24 ? 0xFFFFFFFFu : red_value);
                check("SetRenderTargets and a new submit keep the scissor", kept);
            }
            // ClearTexture with a region, no render targets needed.
            const u32 blue_bits[4] = {0, 0, 0x3F800000u, 0x3F800000u};  // 0, 0, 1.0f, 1.0f
            std::memcpy(bytes_at(color_storage), blue_bits, 16);
            call(c, "TextureViewSetDefaults", {view_storage});
            set_region({40, 4, 0, 10, 20, 1});
            run([&] { call(c, "CommandBufferClearTexture", {cmd, rt.storage, 0, region_storage, color_storage, 0xF}); });
            read_texture(rt, pixels);
            const u32 blue_value = 0u | (0u << 8) | (255u << 16) | (255u << 24);
            bool region_ok = true;
            for (u32 y = 0; y < kSize; ++y)
                for (u32 x = 0; x < kSize; ++x) {
                    const u32 want = x >= 40 && x < 50 && y >= 4 && y < 24 ? blue_value : (x >= 8 && x < 24 && y >= 8 && y < 24 ? green_value : red_value);
                    region_ok &= pixels[y * kSize + x] == want;
                }
            check("ClearTexture clears the region it names", region_ok);
            // CopyBufferToTexture with a row stride of 256 bytes (the command buffer's copy stride) into the second target, then CopyTextureToTexture back.
            std::vector<u32> source(16 * 16);
            for (u32 i = 0; i < source.size(); ++i) source[i] = 0x01000000u | i * 0x00010203u;
            for (u32 row = 0; row < 16; ++row) std::memcpy(bytes_at(data_a + 0x20000 + row * 256), &source[row * 16], 64);
            set_region({4, 6, 0, 16, 16, 1});
            run([&] {
                call(c, "CommandBufferSetCopyRowStride", {cmd, 256});
                call(c, "CommandBufferSetCopyImageStride", {cmd, 0});
                call(c, "CommandBufferCopyBufferToTexture", {cmd, gpu_a + 0x20000, rt2.storage, 0, region_storage, 0});
            });
            read_texture(rt2, pixels);
            bool strided_ok = true;
            for (u32 y = 0; y < 16; ++y)
                for (u32 x = 0; x < 16; ++x) strided_ok &= pixels[(y + 6) * kSize + (x + 4)] == source[y * 16 + x];
            check("CopyBufferToTexture reads rows 256 bytes apart (the command buffer's copy row stride)", strided_ok);
            const u64 ttt_before = vk_counter(kVcCopiesTextureTexture);
            set_region({4, 6, 0, 16, 16, 1});
            const u64 dst_region = storage(32);
            *reinterpret_cast<Region*>(dst_region) = {30, 40, 0, 16, 16, 1};
            run([&] {
                call(c, "CommandBufferCopyTextureToTexture", {cmd, rt2.storage, 0, region_storage, rt.storage, 0, dst_region, 0});
            });
            read_texture(rt, pixels);
            bool copy_ok = true;
            for (u32 y = 0; y < 16; ++y)
                for (u32 x = 0; x < 16; ++x) copy_ok &= pixels[(y + 40) * kSize + (x + 30)] == source[y * 16 + x];
            check("CopyTextureToTexture copies a rectangle between two textures on the GPU", copy_ok && vk_counter(kVcCopiesTextureTexture) > ttt_before);
            // The same copy with the driver's flip-y flag (0x8: the source runs backwards in y) and with the flip-x flag (0x4) into free rectangles of the target.
            set_region({4, 6, 0, 16, 16, 1});  // read_texture used the same storage for its own region
            *reinterpret_cast<Region*>(dst_region) = {10, 44, 0, 16, 16, 1};
            run([&] { call(c, "CommandBufferCopyTextureToTexture", {cmd, rt2.storage, 0, region_storage, rt.storage, 0, dst_region, 0x8}); });
            *reinterpret_cast<Region*>(dst_region) = {44, 44, 0, 16, 16, 1};
            run([&] { call(c, "CommandBufferCopyTextureToTexture", {cmd, rt2.storage, 0, region_storage, rt.storage, 0, dst_region, 0x4}); });
            read_texture(rt, pixels);
            bool flip_y_ok = true, flip_x_ok = true;
            std::string flip_detail;
            for (u32 y = 0; y < 16; ++y)
                for (u32 x = 0; x < 16; ++x) {
                    const u32 got_y = pixels[(y + 44) * kSize + (x + 10)], want_y = source[(15 - y) * 16 + x];
                    const u32 got_x = pixels[(y + 44) * kSize + (x + 44)], want_x = source[y * 16 + (15 - x)];
                    if (got_y != want_y && flip_y_ok) flip_detail += std::format(" y-flip ({}, {}): 0x{:08x}, expected 0x{:08x};", x, y, got_y, want_y);
                    if (got_x != want_x && flip_x_ok) flip_detail += std::format(" x-flip ({}, {}): 0x{:08x}, expected 0x{:08x};", x, y, got_x, want_x);
                    flip_y_ok &= got_y == want_y;
                    flip_x_ok &= got_x == want_x;
                }
            check("CopyTextureToTexture with the flip flags (0x8 y, 0x4 x) mirrors the rectangle (a blit)", flip_y_ok && flip_x_ok, flip_detail);
            // Depth: a clear and a read-back through a copy.
            Made depth = make_texture(pool_target, target_next, 1, 52, kSize, kSize, 1, 1, 0x8);
            if (depth.texture) {
                run([&] {
                    call(c, "CommandBufferSetScissor", {cmd, 0, 0, kSize, kSize});
                    call(c, "CommandBufferSetRenderTargets", {cmd, 0, 0, 0, depth.storage, 0});
                    call(c, "CommandBufferClearDepthStencil", {cmd, 1, 0, 0}, {0.5f});
                });
                std::memset(bytes_at(data_b + kOutput), 0xCD, kSize * kSize * 4);
                run([&] {
                    call(c, "CommandBufferSetCopyRowStride", {cmd, 0});
                    call(c, "CommandBufferSetCopyImageStride", {cmd, 0});
                    set_view_level(0);
                    set_region({0, 0, 0, kSize, kSize, 1});
                    call(c, "CommandBufferCopyTextureToBuffer", {cmd, depth.storage, view_storage, region_storage, gpu_b + kOutput, 0});
                });
                const float* depths = reinterpret_cast<const float*>(data_b + kOutput);
                check("ClearDepthStencil clears a D32F depth target to 0.5 on the GPU", std::all_of(depths, depths + kSize * kSize, [](float d) { return d == 0.5f; }), std::format("first value {}", depths[0]));
                call(c, "TextureFinalize", {depth.storage});
            } else {
                check("ClearDepthStencil clears a D32F depth target to 0.5 on the GPU", false, "the depth texture did not initialize");
            }
            // Use a GPU clear as an independent reference for the order of the two packed components.
            for (u32 format : {51u, 53u, 54u}) {
                Made ds = make_texture(pool_target, target_next, 1, format, 5, 3, 1, 1, 0x8);
                bool correct = ds.texture != nullptr;
                if (correct) {
                    const u32 words = format != 54 ? 1 : 2;
                    auto* input = reinterpret_cast<u32*>(bytes_at(data_a + 0x38000));
                    auto* out = reinterpret_cast<u32*>(bytes_at(data_b + kOutput));
                    for (u32 i = 0; i < 21; ++i) {
                        input[i * words] = format == 51 ? (0x12340000 + i * 256) : format == 53 ? (0x12340000 + i * 257) : std::bit_cast<u32>(float(i) / 32);
                        if (words == 2) input[i * words + 1] = 13 + i;
                    }
                    if (format == 54 && vk().unrestricted_depth) {
                        // A raw D32F copy must keep negative and greater-than-one
                        // values intact, independently of the adjacent stencil.
                        input[0] = std::bit_cast<u32>(-0.25f);
                        input[2] = std::bit_cast<u32>(1.25f);
                    }
                    std::fill_n(out, 21 * words, 0xCDCDCDCDu);
                    auto transfer = [&](bool upload) {
                        call(c, "CommandBufferSetCopyRowStride", {cmd, 7 * words * 4});
                        call(c, "CommandBufferSetCopyImageStride", {cmd, 0});
                        set_view_level(0);
                        set_region({0, 0, 0, 5, 3, 1});
                        if (upload) call(c, "CommandBufferCopyBufferToTexture", {cmd, gpu_a + 0x38000, ds.storage, view_storage, region_storage, 0});
                        else call(c, "CommandBufferCopyTextureToBuffer", {cmd, ds.storage, view_storage, region_storage, gpu_b + kOutput, 0});
                    };
                    run([&] {
                        call(c, "CommandBufferSetRenderTargets", {cmd, 0, 0, 0, ds.storage, 0});
                        call(c, "CommandBufferClearDepthStencil", {cmd, 1, 0x59, format == 51 ? 0u : 0xFFu}, {1.0f});
                        transfer(false);
                    });
                    for (u32 i = 0; i < 21; ++i) {
                        bool padding = i % 7 >= 5;
                        correct &= out[i * words] == (padding ? 0xCDCDCDCDu : format == 51 ? 0xFFFFFF00u : format == 53 ? 0xFFFFFF59u : 0x3F800000u);
                        if (words == 2) correct &= out[i * words + 1] == (padding ? 0xCDCDCDCDu : 0x59u);
                    }
                    if (format != 51) {
                        run([&] {
                            call(c, "CommandBufferSetRenderTargets", {cmd, 0, 0, 0, ds.storage, 0});
                            call(c, "CommandBufferClearDepthStencil", {cmd, 0, 0xa6, 0x0f}, {0.0f});
                            transfer(false);
                        });
                        for (u32 i = 0; i < 21; ++i) if (i % 7 < 5) {
                            correct &= out[i * words] == (format == 53 ? 0xffffff56u : 0x3f800000u);
                            if (words == 2) correct &= out[i * words + 1] == 0x56u;
                        }
                    }
                    run([&] { transfer(true); transfer(false); });
                    for (u32 i = 0; i < 21; ++i) if (i % 7 < 5)
                        correct &= std::equal(input + i * words, input + (i + 1) * words, out + i * words);
                    call(c, "TextureFinalize", {ds.storage});
                }
                check(std::format("packed depth/stencil format {} preserves depth, any stencil and row padding", format), correct);
            }
            // Compressible is a layout hint. It does not suppress a write through a CPU-visible mapping.
            read_texture(rt, pixels);
            auto mixed = pixels;
            mixed[0] ^= 0x11223344u;
            std::memcpy(bytes_at(target_memory + rt.offset), mixed.data(), 4);
            read_texture(rt, pixels);
            check("editing the first texel of a CPU-visible compressible target preserves the other rendered pixels", pixels == mixed);
        }
        if (rt.texture) call(c, "TextureFinalize", {rt.storage});
        if (rt2.texture) call(c, "TextureFinalize", {rt2.storage});
    }

    // ---- two textures in one CPU-visible pool, asked about in one refresh of the bindless arrays --------------------------------------------------
    {
        Made first = make_texture(pool_texture, texture_next, 1, 37, 64, 64, 1, 1, 0), second = make_texture(pool_texture, texture_next, 1, 37, 64, 64, 1, 1, 0);
        bool clean = false, dirty = false;
        if (first.texture && second.texture) {
            fill_random(bytes_at(texture_memory + first.offset), first.size, 31);
            fill_random(bytes_at(texture_memory + second.offset), second.size, 32);
            run([&] {
                set_view_level(0);
                set_region({0, 0, 0, 64, 64, 1});
                call(c, "CommandBufferSetCopyRowStride", {cmd, 0});
                call(c, "CommandBufferSetCopyImageStride", {cmd, 0});
                for (const Made& m : {first, second}) call(c, "CommandBufferCopyTextureToBuffer", {cmd, m.storage, view_storage, region_storage, gpu_b + kOutput, 0});
            });
            bytes_at(texture_memory + second.offset)[0] ^= 0x5A;
            const VkPoolSyncCoalesce coalesce;
            clean = !vk_texture_needs_prepare(*first.texture, VkTexUse::Source);
            dirty = vk_texture_needs_prepare(*second.texture, VkTexUse::Source);
        }
        check("two textures in one CPU-visible pool, asked about in one coalesced refresh: the one the CPU rewrote needs an upload, the other does not", clean && dirty, std::format("first clean {}, second needs one {}", clean, dirty));
        for (const Made& m : {first, second})
            if (m.texture) call(c, "TextureFinalize", {m.storage});
    }

    // ---- clears and copies across layers, dimensions and formats, read back ------------------------------------------------------------------------
    {
        const u64 target_list = storage(16), view_list = storage(16), layer_view = storage(64), second_region = storage(32);
        const auto set_color = [&](float red, float green, float blue, float alpha) {
            const float value[4] = {red, green, blue, alpha};
            std::memcpy(bytes_at(color_storage), value, sizeof value);
        };
        const auto tight_copies = [&] {
            call(c, "CommandBufferSetCopyRowStride", {cmd, 0});
            call(c, "CommandBufferSetCopyImageStride", {cmd, 0});
            set_view_level(0);
        };
        const auto upload = [&](const Made& m, const Region& r, const std::vector<u32>& texels) {
            std::memcpy(bytes_at(data_a + 0x20000), texels.data(), texels.size() * 4);
            run([&] {
                tight_copies();
                set_region(r);
                call(c, "CommandBufferCopyBufferToTexture", {cmd, gpu_a + 0x20000, m.storage, view_storage, region_storage, 0});
            });
        };
        const auto read = [&](const Made& m, const Region& r) {
            const size_t texels = static_cast<size_t>(r.w) * static_cast<size_t>(r.h) * static_cast<size_t>(r.d);
            std::memset(bytes_at(data_b + kOutput), 0xCD, texels * 4);
            run([&] {
                tight_copies();
                set_region(r);
                call(c, "CommandBufferCopyTextureToBuffer", {cmd, m.storage, view_storage, region_storage, gpu_b + kOutput, 0});
            });
            std::vector<u32> out(texels);
            std::memcpy(out.data(), bytes_at(data_b + kOutput), texels * 4);
            return out;
        };
        const auto pattern = [](size_t texels, u32 seed) {
            std::vector<u32> out(texels);
            for (size_t i = 0; i < texels; ++i) out[i] = seed + static_cast<u32>(i) * 0x00010203u;
            return out;
        };
        const auto finalize = [&](std::initializer_list<Made> list) {
            for (const Made& m : list)
                if (m.texture) call(c, "TextureFinalize", {m.storage});
        };
        {
            Made src = make_texture(pool_target, target_next, 1, 128, 32, 24, 1, 1, 0);
            Made dst = make_texture(pool_target, target_next, 1, 128, 32, 24, 1, 1, 0);
            const Region whole{0, 0, 0, 32, 24, 1};
            const auto blocks = pattern(4 * 3 * 4, 0x31000000u);
            bool correct = src.texture && dst.texture;
            if (correct) {
                upload(src, whole, blocks);
                upload(dst, whole, std::vector<u32>(blocks.size(), 0));
                run([&] {
                    set_region({8, 0, 0, 16, 16, 1});
                    *reinterpret_cast<Region*>(second_region) = {16, 8, 0, 16, 16, 1};
                    call(c, "CommandBufferCopyTextureToTexture", {cmd, src.storage, 0, region_storage, dst.storage, 0, second_region, 0});
                });
                auto expected = std::vector<u32>(blocks.size(), 0);
                for (u32 row = 0; row < 2; ++row) std::copy_n(blocks.begin() + 4 + 16 * row, 8, expected.begin() + 24 + 16 * row);
                const auto result = read(dst, whole);
                correct &= std::equal(expected.begin(), expected.end(), result.begin());
            }
            check("ASTC region transfers preserve original blocks and adjacent data", correct);
            finalize({src, dst});
        }
        check("line loops, quads, quad strips and polygons preserve restarts and flat attribute order", vk_draw_check_primitives());
        // Ordinary game scenes use one sample. Exercise the actual NVN transfers with
        // distinct sample values so an accidental single-sample copy cannot pass.
        const auto resolved = [&](const Made& m, VkImageAspectFlags aspect) {
            VkQueueData& vq = *nvn_object_at<NvnQueue>(queue)->vk;
            VkImageRec& img = vk_texture_image(*m.texture);
            VkCommandBuffer cb = vk_queue_cb(vq);
            VkOwnedBuffer buffer = vk_create_buffer(8 * 8 * 4, VkBufferKind::Readback);
            VkBufferImageCopy region{};
            region.imageSubresource = {aspect, 0, 0, 1};
            region.imageExtent = {8, 8, 1};
            vkCmdCopyImageToBuffer(cb, vk_texture_resolve_picture(cb, img), VK_IMAGE_LAYOUT_GENERAL, buffer.buffer, 1, &region);
            vk_barrier_readback(cb);
            vk_queue_flush(vq);
            vk_queue_finish(vq);
            vmaInvalidateAllocation(vk().vma, buffer.allocation, 0, VK_WHOLE_SIZE);
            std::vector<u32> result(64);
            std::memcpy(result.data(), buffer.mapped, aspect == VK_IMAGE_ASPECT_STENCIL_BIT ? 64 : 256);
            vk_destroy_buffer(buffer);
            return result;
        };
        for (const u32 samples : {2u, 4u, 8u}) {
            if (!vk().multisample_storage || !(vk().properties.limits.storageImageSampleCounts & vk().properties.limits.framebufferColorSampleCounts & samples)) continue;
            Made ms = make_texture(pool_target, target_next, 5, 37, 8, 8, 1, 1, 0x8, 0, samples);
            Made single = make_texture(pool_target, target_next, 1, 37, 8, 8, 1, 1, 0x8);
            bool correct = ms.texture && single.texture;
            std::string ms_error;
            if (correct) {
                const int w = samples == 8 ? 32 : 16, h = samples == 2 ? 8 : 16;
                const Region grid{0, 0, 0, w, h, 1}, pixels{0, 0, 0, 8, 8, 1};
                auto raw = pattern(w * h, 0x11000000u);
                upload(ms, grid, raw);
                upload(ms, {1, 2, 0, 1, 1, 1}, {0xdeadbeefu});
                raw[2 * w + 1] = 0xdeadbeefu;
                const auto actual = read(ms, grid);
                correct &= actual == raw;
                if (!correct) ms_error += std::format(" raw {:08x} first mismatch {}", actual[0], std::mismatch(actual.begin(), actual.end(), raw.begin()).first - actual.begin());
                // For 8x the middle two columns average to 80, all four
                // average to 50. Distinguish a filtered blit from a resolve.
                constexpr u32 columns[] = {0, 40, 120, 40};
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x) raw[y * w + x] = 0xff000000u | columns[x % (w / 8)];
                upload(ms, grid, raw);
                run([&] {
                    set_region(pixels);
                    call(c, "CommandBufferCopyTextureToTexture", {cmd, ms.storage, 0, region_storage, single.storage, 0, region_storage, 1});
                });
                const std::vector<u32> expected(64, 0xff000000u | (samples == 8 ? 80u : 20u));
                const std::vector<u32> picture(64, 0xff000000u | (samples == 8 ? 50u : 20u));
                const auto filtered = read(single, pixels);
                const auto shown = resolved(ms, VK_IMAGE_ASPECT_COLOR_BIT);
                correct &= filtered == expected && shown == picture;
                if (!correct) ms_error += std::format(" filtered {:08x} resolved {:08x}", filtered[0], shown[0]);
                for (bool views : {false, true}) {
                    upload(single, pixels, std::vector<u32>(64, 0));
                    run([&] {
                        if (views) call(c, "CommandBufferDownsampleTextureView", {cmd, ms.storage, 0, single.storage, 0});
                        else call(c, "CommandBufferDownsample", {cmd, ms.storage, single.storage});
                    });
                    const auto down = read(single, pixels);
                    correct &= down == expected;
                    if (down != expected) ms_error += std::format(" downsample {:08x}", down[0]);
                }
            }
            check(std::format("{}x multisample raw storage, partial update and filtered copy", samples), correct, ms_error);
            if (samples == 4 && ms.texture) {
                // Half-strength green survives multiplication by opaque green.
                // Where ordinary blending is restored, green must reach full strength.
                VkQueueData& vq = *nvn_object_at<NvnQueue>(queue)->vk;
                VkCommandBuffer cb = vk_queue_cb(vq);
                vk_texture_prepare(c, vq, *ms.texture, VkTexUse::RenderTarget, true);
                vk_barrier_all(cb);
                VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                color.imageView = vk_texture_view(*ms.texture, VkViewInfo{.attachment = true});
                color.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                color.clearValue.color = {{1.0f, 128.0f / 255.0f, 0, 1}};
                VkRenderingInfo info{VK_STRUCTURE_TYPE_RENDERING_INFO};
                info.renderArea.extent = {8, 8};
                info.layerCount = info.colorAttachmentCount = 1;
                info.pColorAttachments = &color;
                vkCmdBeginRendering(cb, &info);
                vk_draw_check_raster(vq);
                vk_draw_end_rendering(vq);
                vk_barrier_all(cb);
                vk_texture_written(vq, *ms.texture);
                const auto result = resolved(ms, VK_IMAGE_ASPECT_COLOR_BIT);
                const u32 left = vk().advanced_blend.advancedBlendMaxColorAttachments ? 0xff008000 : 0xff0080ff;
                std::string mismatch;
                for (u32 i = 0; i < 64; ++i) {
                    const u32 want = (i % 8) < 4 ? left : 0xff00ff00;
                    if (result[i] != want) {
                        mismatch = std::format("pixel {} is {:08x}, expected {:08x}", i, result[i], want);
                        break;
                    }
                }
                if (!mismatch.empty()) {
                    const auto raw = read(ms, {0,0,0,16,16,1});
                    mismatch += std::format(" resolved {:08x} {:08x} {:08x} raw {:08x} {:08x} {:08x}", result[3], result[4], result[7], raw[0], raw[1], raw[15]);
                }
                check("4x draw restores ordinary blending and respects the sample positions and viewport axes", mismatch.empty(), mismatch);
            }
            finalize({ms, single});
        }
        // A round trip alone cannot detect a permutation of the samples.
        // Check sample zero independently with Vulkan's DS resolve.
        for (const u32 samples : {2u, 4u, 8u}) {
            const auto& limits = vk().properties.limits;
            if (!(limits.framebufferDepthSampleCounts & limits.framebufferStencilSampleCounts & samples)) continue;
            Made ms = make_texture(pool_target, target_next, 5, 53, 8, 8, 1, 1, 0x8, 0, samples);
            bool correct = ms.texture != nullptr;
            if (correct) {
                const int w = samples == 8 ? 32 : 16, h = samples == 2 ? 8 : 16;
                const Region grid{0, 0, 0, w, h, 1};
                auto raw = pattern(w * h, 0x12345678u);
                upload(ms, grid, raw);
                upload(ms, {1, 2, 0, 1, 1, 1}, {0x765432abu});
                raw[2 * w + 1] = 0x765432abu;
                correct &= read(ms, grid) == raw;
                run([&] { call(c, "CommandBufferResolveDepthBuffer", {cmd}); });
                const auto stencil = resolved(ms, VK_IMAGE_ASPECT_STENCIL_BIT);
                const u32 first = samples == 2 ? 1 : samples == 4 ? 0 : 2;
                for (u32 i = 0; i < 64; ++i)
                    correct &= reinterpret_cast<const u8*>(stencil.data())[i] == (raw[i / 8 * (h / 8) * w + i % 8 * (w / 8) + first] & 0xff);
            }
            check(std::format("{}x packed depth and stencil, partial update and sample-zero resolve", samples), correct);
            finalize({ms});
        }
        {  // a clear with a channel mask covers its own target's layers, not the last scope's
            Made one = make_texture(pool_target, target_next, 1, 37, 16, 16, 1, 1, 0x8), three = make_texture(pool_target, target_next, 4, 37, 16, 16, 3, 1, 0x8);
            bool correct = one.texture && three.texture;
            std::string detail;
            if (correct) {
                run([&] {
                    set_view_level(0);
                    set_region({0, 0, 0, 16, 16, 3});
                    set_color(0, 0, 0, 1);
                    call(c, "CommandBufferClearTexture", {cmd, three.storage, view_storage, region_storage, color_storage, 0xF});
                    call(c, "CommandBufferSetScissor", {cmd, 0, 0, 16, 16});
                    reinterpret_cast<u64*>(target_list)[0] = one.storage;
                    call(c, "CommandBufferSetRenderTargets", {cmd, 1, target_list, 0, 0, 0});
                    call(c, "CommandBufferClearColor", {cmd, 0, color_storage, 0xF});  // a scope of one layer
                    call(c, "TextureViewSetDefaults", {layer_view});
                    call(c, "TextureViewSetLevels", {layer_view, 0, 1});
                    call(c, "TextureViewSetLayers", {layer_view, 0, 3});
                    reinterpret_cast<u64*>(target_list)[0] = three.storage;
                    reinterpret_cast<u64*>(view_list)[0] = layer_view;
                    call(c, "CommandBufferSetRenderTargets", {cmd, 1, target_list, view_list, 0, 0});
                    set_color(1, 0, 0, 0);
                    call(c, "CommandBufferClearColor", {cmd, 0, color_storage, 0x7});
                });
                const std::vector<u32> out = read(three, {0, 0, 0, 16, 16, 3});
                for (u32 layer = 0; layer < 3; ++layer) detail += std::format(" layer {}: 0x{:08x}", layer, out[layer * 256]);
                correct = std::all_of(out.begin(), out.end(), [](u32 p) { return p == 0xFF0000FFu; });
            }
            check("ClearColor with a channel mask clears every layer of its target, whatever the scope before had, and leaves the masked channel", correct, detail);
            finalize({one, three});
        }
        {  // a copy between formats of one size converts the colour
            Made from = make_texture(pool_target, target_next, 1, 37, 16, 16, 1, 1, 0x8), to = make_texture(pool_target, target_next, 1, 63, 16, 16, 1, 1, 0x8);
            texel::Desc desc;
            bool correct = from.texture && to.texture && texel::describe(VK_FORMAT_B10G11R11_UFLOAT_PACK32, desc);
            std::string detail;
            if (correct) {
                run([&] {
                    set_view_level(0);
                    set_region({0, 0, 0, 16, 16, 1});
                    set_color(0.5f, 0.25f, 1, 1);
                    call(c, "CommandBufferClearTexture", {cmd, from.storage, view_storage, region_storage, color_storage, 0xF});
                    call(c, "CommandBufferCopyTextureToTexture", {cmd, from.storage, 0, region_storage, to.storage, 0, region_storage, 0});
                });
                for (const u32 pixel : read(to, {0, 0, 0, 16, 16, 1})) {
                    float rgb[4] = {};
                    texel::decode_one(VK_FORMAT_B10G11R11_UFLOAT_PACK32, desc, reinterpret_cast<const u8*>(&pixel), rgb);
                    if (detail.empty()) detail = std::format("({:.3f}, {:.3f}, {:.3f})", rgb[0], rgb[1], rgb[2]);
                    correct &= std::abs(rgb[0] - 0.5f) < 0.02f && std::abs(rgb[1] - 0.25f) < 0.02f && std::abs(rgb[2] - 1.0f) < 0.02f;
                }
            }
            check("CopyTextureToTexture from RGBA8 to R11G11B10F at the same size converts the colour (0.5, 0.25, 1)", correct, detail);
            finalize({from, to});
        }
        {  // the slices of a 3D texture and the layers of an array
            Made volume = make_texture(pool_target, target_next, 2, 37, 8, 8, 4, 1, 0x8), array = make_texture(pool_target, target_next, 4, 37, 8, 8, 5, 1, 0x8);
            bool to_array = volume.texture && array.texture, to_volume = to_array;
            if (to_array) {
                const std::vector<u32> slices = pattern(8 * 8 * 4, 0x11000000u), layers = pattern(8 * 8 * 5, 0x77000000u);
                upload(volume, {0, 0, 0, 8, 8, 4}, slices);
                upload(array, {0, 0, 0, 8, 8, 5}, layers);
                const auto copy = [&](const Made& from, const Region& source, const Made& to, const Region& dest) {
                    set_region(source);
                    *reinterpret_cast<Region*>(second_region) = dest;
                    run([&] { call(c, "CommandBufferCopyTextureToTexture", {cmd, from.storage, 0, region_storage, to.storage, 0, second_region, 0}); });
                };
                std::vector<u32> want = layers;
                std::copy_n(slices.begin() + 64, 128, want.begin() + 128);  // slices 1 and 2 into layers 2 and 3
                copy(volume, {0, 0, 1, 8, 8, 2}, array, {0, 0, 2, 8, 8, 2});
                to_array = read(array, {0, 0, 0, 8, 8, 5}) == want;
                want = slices;
                std::copy_n(layers.begin(), 128, want.begin() + 128);  // layers 0 and 1 into slices 2 and 3
                copy(array, {0, 0, 0, 8, 8, 2}, volume, {0, 0, 2, 8, 8, 2});
                to_volume = read(volume, {0, 0, 0, 8, 8, 4}) == want;
                run([&] {
                    set_region({0, 0, 0, 8, 8, 4});
                    call(c, "CommandBufferCopyTextureToTexture", {cmd, volume.storage, 0, region_storage, volume.storage, 0, region_storage, 0x10});
                    set_view_level(0);
                    call(c, "TextureViewSetLayers", {view_storage, 1, 2});
                    set_region({1, 2, 0, 2, 3, 2});
                    set_color(1, 0, 1, 1);
                    call(c, "CommandBufferClearTexture", {cmd, volume.storage, view_storage, region_storage, color_storage, 5});
                    set_region({0, 0, 0, 8, 8, 4});
                    call(c, "CommandBufferCopyTextureToBuffer", {cmd, volume.storage, 0, region_storage, gpu_b + kOutput + 1, 0x18});
                });
                bool masked = true;
                for (u32 i = 0; i < want.size(); ++i) {
                    const u32 x = i % 8, y = (i / 8) % 8, z = i / 64;
                    u32 got;
                    std::memcpy(&got, bytes_at(data_b + kOutput + 1 + 4 * (i ^ 56)), 4);
                    masked &= got == (want[i] | (x >= 1 && x < 3 && y >= 2 && y < 5 && z >= 1 && z < 3 ? 0xff00ffu : 0u));
                }
                check("in-place slice reversal, masked volume clear and unaligned flipped readback", masked);
            }
            check("CopyTextureToTexture pairs the slices of a 3D texture with the layers of an array, in both directions", to_array && to_volume, std::format("to the array {}, to the 3D texture {}", to_array, to_volume));
            finalize({volume, array});
        }
        {  // the layers of a 1D array are its regions' y and height
            Made lines = make_texture(pool_target, target_next, 3, 37, 16, 4, 1, 1, 0x8);  // 4 layers: the builder's height (sdk 0x45edd8)
            bool correct = lines.texture != nullptr && vk_texture_image(*lines.texture).layers == 4;
            if (correct) {
                std::vector<u32> want = pattern(16 * 4, 0x22000000u);
                const std::vector<u32> middle = pattern(16 * 2, 0x99000000u);
                upload(lines, {0, 0, 0, 16, 4, 1}, want);
                upload(lines, {0, 1, 0, 16, 2, 1}, middle);
                std::copy(middle.begin(), middle.end(), want.begin() + 16);
                correct = read(lines, {0, 0, 0, 16, 4, 1}) == want;
            }
            check("copies to and from a 1D array take the layers from the region's y and height", correct);
            finalize({lines});
        }
        {  // nothing to do is nothing done
            Made m = make_texture(pool_target, target_next, 1, 37, 8, 8, 1, 1, 0x8), other = make_texture(pool_target, target_next, 1, 37, 8, 8, 1, 1, 0x8);
            bool correct = m.texture && other.texture;
            if (correct) {
                const std::vector<u32> texels = pattern(64, 0x33000000u);
                upload(m, {0, 0, 0, 8, 8, 1}, texels);
                upload(other, {0, 0, 0, 8, 8, 1}, pattern(64, 0x44000000u));
                u32* words = reinterpret_cast<u32*>(data_b + 0x3F000);
                words[0] = 0x600DF00D;
                const u32 update = 0xBADBAD;
                set_color(1, 1, 1, 1);
                run([&] {
                    tight_copies();
                    for (const Region& r : {Region{0, 0, 0, 0, 8, 1}, Region{0, 0, 0, 8, 0, 1}, Region{0, 0, 0, 8, 8, 0}}) {
                        set_region(r);
                        call(c, "CommandBufferClearTexture", {cmd, m.storage, view_storage, region_storage, color_storage, 0xF});
                        call(c, "CommandBufferCopyBufferToTexture", {cmd, gpu_a, m.storage, view_storage, region_storage, 0});
                        call(c, "CommandBufferCopyTextureToBuffer", {cmd, m.storage, view_storage, region_storage, gpu_b + 0x3F000, 0});
                        call(c, "CommandBufferCopyTextureToTexture", {cmd, other.storage, 0, region_storage, m.storage, 0, region_storage, 0});
                    }
                    call(c, "CommandBufferClearBuffer", {cmd, gpu_b + 0x3F000, 0, 0xBADBAD});
                    call(c, "CommandBufferCopyBufferToBuffer", {cmd, gpu_a, gpu_b + 0x3F000, 0});
                    call(c, "CommandBufferUpdateUniformBuffer", {cmd, gpu_b + 0x3F000, 0x100, 0, 0, reinterpret_cast<u64>(&update)});
                });
                correct = words[0] == 0x600DF00D && read(m, {0, 0, 0, 8, 8, 1}) == texels;
            }
            check("clears and copies of an empty region, and fills, copies and updates of no bytes, do nothing", correct);
            finalize({m, other});
        }
        {  // two textures of one memory share an image: a clear of the second is in the second's format
            u64 at = target_next;
            Made unorm = make_texture(pool_target, at, 1, 37, 16, 16, 1, 1, 0x8);
            at = target_next;
            Made srgb = make_texture(pool_target, at, 1, 56, 16, 16, 1, 1, 0x8);
            target_next = at;
            bool correct = unorm.texture && srgb.texture && unorm.offset == srgb.offset;
            u32 first_pixel = 0;
            if (correct) {
                const VkImageRec* image = &vk_texture_image(*unorm.texture);
                correct = &vk_texture_image(*srgb.texture) == image;
                run([&] {
                    set_view_level(0);
                    set_region({0, 0, 0, 16, 16, 1});
                    set_color(0.5f, 0, 1, 1);
                    call(c, "CommandBufferClearTexture", {cmd, srgb.storage, view_storage, region_storage, color_storage, 0xF});
                });
                const std::vector<u32> out = read(unorm, {0, 0, 0, 16, 16, 1});
                first_pixel = out[0];
                correct &= std::all_of(out.begin(), out.end(), [](u32 p) { return (p & 0xFF) >= 187 && (p & 0xFF) <= 188 && (p & 0xFFFFFF00u) == 0xFFFF0000u; });
            }
            check("ClearTexture of a whole sRGB texture that shares a UNORM texture's image stores the sRGB code (0.5 is 188)", correct, std::format("pixel 0 is 0x{:08x}", first_pixel));
            if (correct) {
                // The same VkImage is interpreted differently on each side.
                // Check both directions and the untouched pixels around the copy.
                const auto convert = [&](const Made& from, const Made& to, u32 flags) {
                    run([&] {
                        set_region({1, 2, 0, 8, 8, 1});
                        call(c, "CommandBufferCopyTextureToTexture", {cmd, from.storage, 0, region_storage, to.storage, 0, region_storage, flags});
                    });
                    return read(unorm, {0, 0, 0, 16, 16, 1});
                };
                const auto linear = convert(srgb, unorm, 2);
                const auto encoded = convert(unorm, srgb, 6);
                for (u32 i = 0; i < 256; ++i) {
                    if (i % 16 >= 1 && i % 16 < 9 && i / 16 >= 2 && i / 16 < 10) {
                        correct &= (linear[i] & 0xffffff00u) == 0xffff0000u && (linear[i] & 255) >= 126 && (linear[i] & 255) <= 129;
                        correct &= (encoded[i] & 0xffffff00u) == 0xffff0000u && (encoded[i] & 255) >= 187 && (encoded[i] & 255) <= 188;
                    } else correct &= linear[i] == first_pixel && encoded[i] == first_pixel;
                }
                check("partial in-place 2D blits use both view formats and leave adjacent texels intact", correct, std::format("red {} to {} to {}", first_pixel & 255, linear[33] & 255, encoded[33] & 255));
            }
            finalize({unorm, srgb});
        }
    }

    // ---- the completion actions of a value the GPU has already reached run in the order they were registered -------------------------------------
    {
        VkQueueData& vq = *nvn_object_at<NvnQueue>(queue)->vk;
        run([&] { call(c, "CommandBufferClearBuffer", {cmd, gpu_b + 0x3F000, 4, 1}); });
        const u64 value = vk_queue_completed(vq);
        std::atomic<u32> next{0}, first_at{~0u}, second_at{~0u};
        std::atomic<bool> started{false}, release{false};
        vk_queue_after_ordered(vq, value, [&] {  // a report being written
            started = true;
            while (!release) std::this_thread::sleep_for(std::chrono::microseconds(50));
            first_at = next++;
        });
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!started && std::chrono::steady_clock::now() < limit) std::this_thread::sleep_for(std::chrono::microseconds(50));
        vk_queue_after(vq, value, [&] { second_at = next++; });  // the fence behind it
        const bool waited = second_at == ~0u;
        release = true;
        while ((first_at == ~0u || second_at == ~0u) && std::chrono::steady_clock::now() < limit) std::this_thread::sleep_for(std::chrono::microseconds(50));
        call(c, "QueueFinish", {queue});
        check("a fence registered while the report before it is still being written signals after it, though the GPU has passed both", started && waited && first_at == 0 && second_at == 1,
              std::format("the report ran as number {}, the fence as number {}", first_at.load(), second_at.load()));
    }

    // ---- syncs and reports on the timelines ---------------------------------------------------------------------------------------------------
    {
        const u64 sync1 = storage(128), sync2 = storage(128), sync3 = storage(128);
        for (const u64 s : {sync1, sync2, sync3}) call(c, "SyncInitialize", {s, device});
        const u64 report_a = gpu_b + 0x30000, report_b = gpu_b + 0x30010, report_c = gpu_b + 0x30020;
        std::memset(bytes_at(data_b + 0x30000), 0, 0x40);
        call(c, "CommandBufferAddControlMemory", {cmd, control, 512});
        call(c, "CommandBufferAddCommandMemory", {cmd, cmd_pool, 0, kCmdSize});
        call(c, "CommandBufferBeginRecording", {cmd});
        call(c, "CommandBufferReportValue", {cmd, 1, report_a});
        call(c, "CommandBufferFenceSync", {cmd, sync1, 0, 0});
        call(c, "CommandBufferReportValue", {cmd, 2, report_b});
        call(c, "CommandBufferFenceSync", {cmd, sync2, 0, 0});
        call(c, "CommandBufferReportValue", {cmd, 3, report_c});
        *reinterpret_cast<u64*>(handles) = call(c, "CommandBufferEndRecording", {cmd});
        call(c, "QueueSubmitCommands", {queue, 1, handles});
        const u64 wait1 = call(c, "SyncWait", {sync1, 5'000'000'000ull}), wait2 = call(c, "SyncWait", {sync2, 5'000'000'000ull});
        call(c, "QueueFinish", {queue});
        const u32* ra = reinterpret_cast<const u32*>(data_b + 0x30000);
        const u32* rb = reinterpret_cast<const u32*>(data_b + 0x30010);
        const u32* rc = reinterpret_cast<const u32*>(data_b + 0x30020);
        const u64 ta = *reinterpret_cast<const u64*>(ra + 2), tb = *reinterpret_cast<const u64*>(rb + 2), tc = *reinterpret_cast<const u64*>(rc + 2);
        const u64 order1 = nvn_object_at<NvnSync>(sync1)->state->signal_order.load(), order2 = nvn_object_at<NvnSync>(sync2)->state->signal_order.load();
        check("reports and fences in one stream are written and signalled in order (report 1, fence 1, report 2, fence 2, report 3)",
              (wait1 == 0 || wait1 == 1) && (wait2 == 0 || wait2 == 1) && ra[0] == 1 && rb[0] == 2 && rc[0] == 3 && order1 != 0 && order1 < order2,
              std::format("values {} {} {}, signal order {} then {}", ra[0], rb[0], rc[0], order1, order2));
        check("a report's timestamp is the guest's GPU clock and never goes back (consistent with nvn_gpu_time_ns)", ta > 0 && ta <= tb && tb <= tc && tc <= nvn_gpu_time_ns(), std::format("{} <= {} <= {} ns", ta, tb, tc));
        // A GPU wait across queues: queue 1 gets a long stretch of GPU work that ends in a fence (submitted, not waited for), then queue 2's stream waits for that
        // sync and writes a report. The wait is a timeline-semaphore wait on queue 1's value when queue 1 has not got there yet (the counter says so).
        const u64 report_d = gpu_b + 0x30040;
        std::memset(bytes_at(data_b + 0x30040), 0, 16);
        const u64 waits_before = vk_counter(kVcGpuWaits);
        call(c, "CommandBufferAddControlMemory", {cmd, control, 512});
        call(c, "CommandBufferAddCommandMemory", {cmd, cmd_pool, 0, kCmdSize});
        call(c, "CommandBufferBeginRecording", {cmd});
        for (u32 i = 0; i < 2000; ++i) call(c, "CommandBufferClearBuffer", {cmd, gpu_b + 0x44000, 0x30000, i});
        call(c, "CommandBufferFenceSync", {cmd, sync3, 0, 0});
        *reinterpret_cast<u64*>(handles) = call(c, "CommandBufferEndRecording", {cmd});
        call(c, "QueueSubmitCommands", {queue, 1, handles});
        run_on(queue2, [&] {
            call(c, "CommandBufferWaitSync", {cmd, sync3});
            call(c, "CommandBufferReportValue", {cmd, 9, report_d});
        });
        call(c, "QueueFinish", {queue});
        const u64 gpu_waits = vk_counter(kVcGpuWaits) - waits_before;
        check("a stream on one queue waits on the GPU for a sync another queue fenced (timeline semaphore wait) and goes on after it",
              *reinterpret_cast<const u32*>(data_b + 0x30040) == 9 && nvn_object_at<NvnSync>(sync3)->state->signaled.load() && gpu_waits >= 1, std::format("{} GPU wait(s) recorded", gpu_waits));
        const u64 sync_ok = storage(128);
        call(c, "SyncInitialize", {sync_ok, device});
        check("nvnSyncWait on a sync nobody fenced fails without waiting (3, sdk 0x45df14) and nvnQueueFinish returns with nothing in flight", call(c, "SyncWait", {sync_ok, 10'000'000}) == 3 && (call(c, "QueueFinish", {queue}), true));

        auto state = nvn_object_at<NvnSync>(sync3)->state;
        u64 old;
        {
            std::lock_guard lock(state->fence_lock);
            old = state->epoch++;
            state->signaled.store(false);
        }
        nvn_sync_signal(*state, old);
        bool correct = !state->signaled.load();
        nvn_sync_signal(*state, old + 1);
        check("only the current fence generation can signal a reused sync", correct && state->signaled.load());
    }
    {
        const u64 spare = storage(256);
        bool reused = true;
        for (u32 i = 0; i < kMaxVkQueues + 2; ++i) {
            if (!call(c, "QueueInitialize", {spare, queue_builder})) { reused = false; break; }
            call(c, "QueueFinish", {spare});
            call(c, "QueueFinalize", {spare});
        }
        check("queues can be created and retired beyond the simultaneous queue limit", reused);
    }

    {
        const u8 bc3[]{255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255};
        std::vector<float> rgba;
        u32 channels;
        texel::decode_bc(VK_FORMAT_BC3_UNORM_BLOCK, 16, bc3, 1, 1, rgba, channels);
        check("BC3 uses four colours with either endpoint order", std::abs(rgba[0] - 2.0f / 3) < 0.005f && rgba[3] == 1);
        texel::decode_bc(VK_FORMAT_BC1_RGB_UNORM_BLOCK, 8, bc3 + 8, 1, 1, rgba, channels);
        check("BC1 RGB selector three gives opaque black", rgba[0] == 0 && rgba[3] == 1);
    }

    // ---- the PNG writer -------------------------------------------------------------------------------------------------------------------------
    {
        const fs::path local = nvn_options().capture_dir.parent_path().parent_path();
        const fs::path directory = local / "runs" / "selftest-png";
        std::error_code ignored;
        fs::remove_all(directory, ignored);
        std::vector<u8> rgb(64 * 48 * 3);
        for (u32 y = 0; y < 48; ++y)
            for (u32 x = 0; x < 64; ++x) {
                rgb[(y * 64 + x) * 3 + 0] = static_cast<u8>(x * 4);
                rgb[(y * 64 + x) * 3 + 1] = static_cast<u8>(y * 5);
                rgb[(y * 64 + x) * 3 + 2] = static_cast<u8>((x ^ y) * 3);
            }
        const fs::path direct = directory / "direct.png";
        const bool written = vk_png_write(direct, 64, 48, rgb);
        u32 w = 0, h = 0;
        std::vector<u8> back;
        const bool read = vk_png_read(direct, w, h, back);
        check("a PNG written with miniz reads back with stb_image as the same 64x48 pixels", written && read && w == 64 && h == 48 && back == rgb);
        vk_png_start(directory / "frames");
        vk_png_submit(42, 21, 1, 64, 48, rgb);
        vk_png_flush();
        const std::vector<VkShot> shots = vk_png_shots();
        bool thread_ok = false;
        for (const VkShot& s : shots)
            if (s.frame == 42 && s.ok) {
                std::vector<u8> again;
                u32 w2 = 0, h2 = 0;
                thread_ok = s.step == 21 && s.pass_index == 1 && vk_png_read(fs::path(s.path), w2, h2, again) && again == rgb;
            }
        check("the background PNG writer writes frame-000042.png and lists it, pixels intact", thread_ok && fs::exists(directory / "frames" / "frame-000042.png"));
        fs::remove_all(directory, ignored);
    }

    // ---- the anti-aliasing enhancement's SMAA passes (vk_smaa.h) ----------------------------------------------------------------------------------------
    {
        std::string detail;
        const bool ok = vk_smaa_selftest(detail);
        check("SMAA High smooths a staircase edge of slope 1/8 along x and along y towards each texel's exact coverage and leaves the rest of the picture alone", ok, detail);
        vk_measurement("self-test: SMAA High: " + detail);
    }

    // ---- validation -----------------------------------------------------------------------------------------------------------------------------
    {
        const VkValidationCounts counts = vk_validation_counts();
        if (vk().validation) {
            std::string first;
            for (const std::string& e : counts.first_errors) first += (first.empty() ? "" : " | ") + e;
            check("the Khronos validation layer reported no errors", counts.errors == 0, std::format("{} errors, {} warnings{}{}", counts.errors, counts.warnings, first.empty() ? "" : ": ", first));
        } else {
            check("validation is off for this run (run with --vk-validation to count its messages)", true, "no layer loaded");
        }
    }
    vk_vram_sample();
    const VkVramUse vram = vk_vram_use();
    check("VRAM in use is within the budget", vram.used <= vram.budget, std::format("{} MiB of {} MiB", vram.used >> 20, vram.budget >> 20));
    vk_measurement(std::format("self-test: VRAM in use at the end {} MiB of a {} MiB budget", vram.used >> 20, vram.budget >> 20));
}

}  // namespace ttyd
