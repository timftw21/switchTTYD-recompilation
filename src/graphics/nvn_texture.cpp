// NVN textures: the driver's own layout code for sizes and alignments, and the native texture object.
//
// Storage sizes and alignments (nvnTextureBuilderGetStorageSize and GetStorageAlignment) must be the console's, because nn::gfx
// lays out its memory pools with them. They are not re-derived here: the driver computes them in pure arithmetic (the block-linear
// layout, GOB and block-height rules in the helper at sdk 0x45ed90, the format table at sdk GOT slot 0xd18b60) from the builder and a
// handful of fields of the device record, so the translated driver functions run as they are (nvn_state.cpp lists them as driver
// originals). What they reach outside that arithmetic is the GPU service, in one place: D (sdk 0x457c94) asks
// NvRmGpuDeviceChooseKind which page-table kind (the memory layout the GPU uses: generic, or a compressible kind) a format gets,
// and rounds sizes and alignments up to the big page when it is a compressible one. That function is bound natively below.
//
// The device fields the sizing code reads (sdk 0x45e530, 0x45e8c0, 0x45ed90, 0x45e654, 0x457c94) are filled into the game's device storage
// at nvnDeviceInitialize (nvn_gpu_record below); each value says how it was established. nvn_checks.cpp probes the translated code for
// any field this list misses.

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstring>
#include <immintrin.h>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>

#include "graphics/nvn_internal.h"
#include "graphics/nvn_objects.h"
#include "graphics/vk_diag.h"
#include "graphics/vk_lifetime.h"
#include "graphics/vk_recorder.h"
#include "graphics/vk_survey.h"
#include "graphics/vk_texture.h"
#include "system/bindings.h"

namespace ttyd {

namespace {

// The page-table kinds the GPU service answers with. 0xFE is the generic block-linear kind, the one the driver treats as "not
// compressible" (sdk 0x45e668 compares the answer with 254); any other non-zero answer is a compressible kind, which makes the driver
// round sizes and alignments up to the big page (the device's field at +200).
constexpr u32 kKindGeneric = 0xFE;
constexpr u32 kKindCompressible = 0x70;

}  // namespace


namespace {
std::mutex g_texture_lock;
std::set<NvnTexture*> g_textures;  // live textures
std::atomic<u64> g_texture_finalizes{0};
std::unordered_map<u64, NvnTexture*> g_by_storage;  // live textures by the game's NVNtexture storage address
}  // namespace

u64 nvn_texture_finalize_count() { return g_texture_finalizes.load(std::memory_order_acquire); }

std::unique_lock<std::mutex> nvn_texture_hold() { return std::unique_lock(g_texture_lock); }

NvnTexture* nvn_texture_live_at_held(u64 storage) {
    const auto it = g_by_storage.find(storage);
    return it == g_by_storage.end() ? nullptr : it->second;
}

std::unique_lock<std::mutex> nvn_texture_try_hold(u32 ms) {
    std::unique_lock lock(g_texture_lock, std::defer_lock);
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (!lock.try_lock() && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return lock;
}

bool nvn_texture_is_live_held(const NvnTexture* t) { return g_textures.contains(const_cast<NvnTexture*>(t)); }

void nvn_textures_for_each(const std::function<void(const NvnTexture&)>& visit) {
    std::lock_guard lock(g_texture_lock);
    std::vector<const NvnTexture*> sorted(g_textures.begin(), g_textures.end());
    std::sort(sorted.begin(), sorted.end(), [](const NvnTexture* a, const NvnTexture* b) { return a->id < b->id; });
    for (const NvnTexture* texture : sorted) visit(*texture);
}
// The device fields the driver's translated code reads for texture sizes and alignments (sdk 0x45e530, 0x45e8c0, 0x45ed90, 0x45e654, 0x457c94), for the
// queue-memory size (0x45a290) and for the timestamp conversion (0x44f560), as the Switch's GM20B and its driver leave them. The driver fills
// the returned record at device +8 (sdk 0x4536ac..0x4537d0). Thus a store at +N in the record builder (0x457f04) supplies
// device offset N+8. The game binary identifies a field without necessarily establishing the hardware's value.
struct GpuRecordField {
    u32 offset;
    u32 size;     // 4 or 8 bytes (a byte field is stored as 4: the driver reads it with a byte load and the rest is zero)
    u64 value;
    bool assumed;
    const char* basis;
};
constexpr GpuRecordField kGpuRecord[] = {
    {120, 4, 1, false, "timestamp ratio numerator: GPU timestamps are the virtual clock in nanoseconds (nvn_gpu_time_ns), so the ratio is 1:1 (sdk 0x44f560 multiplies by +120 and divides by +124)"},
    {124, 4, 1, false, "timestamp ratio denominator (see +120)"},
    {172, 4, 128, false, "compute scratch scaling factor: 128, as measured on a console (DeviceGetInteger cases 23, 24 and 55 answer from +172 and +180, sdk 0x454550; nvn_device.cpp has the source)"},
    {180, 4, 2, false, "streaming multiprocessors: two on the GM20B, as measured on a console (see +172)"},
    {184, 4, 0, true, "queue-size term from the GPU description's +0xf0 pointer, word +8 (sdk 0x458078, 0x453730), shifted by 10"},
    {200, 4, 0x10000, false, "64 KiB page size measured as DeviceGetInteger case 58 (sdk 0x458094, 0x4536d8 and 0x454614)"},
    {248, 4, 1, true, "nonzero enables queue alignment, GPU description +0x2a8 (sdk 0x4580ec, 0x453700, 0x45a304)"},
    {252, 4, 0x1000, true, "queue alignment, GPU description +0x2ac (sdk 0x4580f4, 0x453700, 0x45a310)"},
    {2448, 8, 0, false, "the GPU service object NvRmGpuDeviceChooseKind is called with; the native binding ignores it, but the driver's code needs it non-null (set below)"},
    {6664, 4, 0, false, "compared with 0x76165656 (a debug override that turns compression off, sdk 0x45e5f0); a retail device has no override"},
    {6668, 4, 0, false, "compared with 0x76165656 (see +6664)"},
    {6908, 4, 0, false, "device builder flags without debug overrides (sdk 0x454040..0x4540a8), bit 8 selects the queue-size constant"},
    {6936, 4, 0, false, "cleared by the driver at start (sdk 0x454118), read as a byte; zero"},
    {6940, 4, 1, true, "whether the GPU service offers compressible kinds at all: yes on the GM20B (the driver asks NvRmGpuDeviceChooseKind)"},
};

void nvn_fill_gpu_record(u64 device_storage, u32 flags) {
    for (const GpuRecordField& field : kGpuRecord) {
        if (field.offset == 2448) *reinterpret_cast<u64*>(device_storage + field.offset) = device_storage;  // any non-null value
        else if (field.offset == 6908) *reinterpret_cast<u32*>(device_storage + field.offset) = flags;
        else if (field.size == 8) *reinterpret_cast<u64*>(device_storage + field.offset) = field.value;
        else *reinterpret_cast<u32*>(device_storage + field.offset) = static_cast<u32>(field.value);
    }
}

void nvn_gpu_record_report(JsonWriter& json) {
    const auto* device = nvn_device();
    json.key("gpu_record").begin_array();
    for (const GpuRecordField& field : kGpuRecord)
        json.begin_object().field("device_offset", field.offset).field("value", field.offset == 6908 && device ? device->flags : field.value).field("status", field.assumed ? "assumed" : "established").field("basis", field.basis).end_object();
    json.end_array();
}

}  // namespace ttyd

using namespace ttyd;

// u32 NvRmGpuDeviceChooseKind(NvRmGpuDevice* gpu, const KindRequest* request, u32* kind): the page-table kind for a texture format. The
// request is built by D (sdk 0x457c94): byte +4 says whether the caller wants a compressible kind. The GM20B's kind tables are the
// GPU service's, not in the binary: a compressible request gets a compressible kind, anything else the generic one. The status is
// success (0).
TTYD_NATIVE(NvRmGpuDeviceChooseKind) {
    const u8* request = arg_ptr<const u8>(c, 1);
    *arg_ptr<u32>(c, 2) = (request[4] & 1) ? kKindCompressible : kKindGeneric;
    set_result(c, 0);
}

// bool nvnTextureInitialize(NVNtexture* texture, const NVNtextureBuilder* builder)
NVN_FN(TextureInitialize) {
    const u64 storage = arg(c, 0), builder = arg(c, 1);
    auto get = [&](const char* name) { return nvn_driver_value(c, name, {builder}); };
    const u64 pool_storage = get("TextureBuilderGetMemoryPool");
    NvnPool* pool = pool_storage ? nvn_object_at<NvnPool>(pool_storage) : nullptr;
    if (!pool) return set_result(c, 0);
    auto* texture = new NvnTexture();
    texture->pool = pool->shared_from_this();
    texture->offset = get("TextureBuilderGetMemoryOffset");
    texture->target = static_cast<u32>(get("TextureBuilderGetTarget"));
    texture->format = static_cast<u32>(get("TextureBuilderGetFormat"));
    texture->flags = static_cast<u32>(get("TextureBuilderGetFlags"));
    texture->samples = static_cast<u32>(get("TextureBuilderGetSamples"));
    texture->depth_stencil_mode = static_cast<u32>(get("TextureBuilderGetDepthStencilMode"));
    texture->width = static_cast<u32>(get("TextureBuilderGetWidth"));
    texture->height = static_cast<u32>(get("TextureBuilderGetHeight"));
    texture->depth = static_cast<u32>(get("TextureBuilderGetDepth"));
    texture->levels = static_cast<u32>(get("TextureBuilderGetLevels"));
    texture->stride = static_cast<u32>(get("TextureBuilderGetStride"));
    {
        // TextureBuilderGetSwizzle(builder, int* r, int* g, int* b, int* a): the four outputs are 32-bit.
        u32 swizzle[4] = {};
        nvn_driver_value(c, "TextureBuilderGetSwizzle", {builder, reinterpret_cast<u64>(&swizzle[0]), reinterpret_cast<u64>(&swizzle[1]),
                                                         reinterpret_cast<u64>(&swizzle[2]), reinterpret_cast<u64>(&swizzle[3])});
        std::memcpy(texture->swizzle, swizzle, sizeof swizzle);
    }
    // The block shape a texture file declares (nn::gfx passes it on with nvnTextureBuilderSetPackagedTextureLayout, main 0x2043f8; the word is at +0x54 of the builder: bit 0 set, then the
    // log2 of a block's GOBs down at bit 4, of its slices at bit 8 and of its GOBs across at bit 12). The driver lays the storage out with it in place of its own choice (sdk 0x45f024 to
    // 0x45f04c). Every file of the game declares the driver's choice, which stays 0 here.
    if (const u32 shape = *reinterpret_cast<const u16*>(builder + 0x54); (shape & 0xF) != 0) {
        if (shape >> 12) nvn_unsupported(c, __func__, "a packaged texture layout with blocks more than one GOB across");
        u32 block_width = 1, block_height = 1, bytes = 0, tall = 0, deep = 0;
        nvn_format_block(texture->format, &block_width, &block_height, &bytes);
        const bool three_d = texture->target == 2;
        const u32 rows = texture->target == 3 ? 1 : texture->height * nvn_sample_grid(texture->samples).y;
        if (bytes) nvn_block_shape(three_d, three_d ? std::max(texture->depth, 1u) : (rows + block_height - 1) / block_height, &tall, &deep);
        if (((shape >> 4) & 0xF) != tall || ((shape >> 8) & 0xF) != deep) texture->block_shape = shape;
    }
    texture->size = get("TextureBuilderGetStorageSize");
    texture->alignment = get("TextureBuilderGetStorageAlignment");
    // The driver refuses a texture that does not fit its pool or sits at an offset the layout cannot have.
    if (texture->alignment == 0 || (texture->offset % texture->alignment) != 0 || texture->offset > pool->size || texture->size > pool->size - texture->offset) {
        delete texture;
        return set_result(c, 0);
    }
    texture->gpu_address = pool->gpu_base + texture->offset;
    nvn_register_object(*texture, storage);
    vk_texture_attach(*texture);  // its image is made when a command first uses it
    {
        std::lock_guard lock(g_texture_lock);
        g_textures.insert(texture);
        g_by_storage[storage] = texture;
    }
    std::memset(reinterpret_cast<void*>(storage), 0, 16);
    nvn_set_object(storage, texture);
    set_result(c, 1);
}

NVN_FN(TextureFinalize) {
    const u64 storage = arg(c, 0);
    NvnTexture* texture = nvn_object_at<NvnTexture>(storage);
    {
        std::lock_guard lock(g_texture_lock);
        g_textures.erase(texture);
        if (const auto it = g_by_storage.find(storage); it != g_by_storage.end() && it->second == texture) g_by_storage.erase(it);
        // Under the lock, before the detach and the delete: vk_draw.cpp bind_pools, which holds the lock while it touches textures, either finds the texture gone and
        // the count moved, or finishes with it before this finalize goes on.
        g_texture_finalizes.fetch_add(1, std::memory_order_release);
    }
    vk_lifetime_texture_finalized(*texture, vk_diag_present_now(), c.x[30]);  // run --lifetime-check: dead from here on
    vk_texture_detach(*texture);  // the image goes when no queue uses it any more (and no other texture shares it)
    nvn_unregister_object(*texture);
    nvn_set_object<NvnTexture>(storage, nullptr);
    delete texture;
}

NVN_FN(TextureGetWidth) { set_result(c, nvn_object_at<NvnTexture>(arg(c, 0))->width); }
NVN_FN(TextureGetHeight) { set_result(c, nvn_object_at<NvnTexture>(arg(c, 0))->height); }
NVN_FN(TextureGetDepth) { set_result(c, nvn_object_at<NvnTexture>(arg(c, 0))->depth); }
NVN_FN(TextureGetLevels) { set_result(c, nvn_object_at<NvnTexture>(arg(c, 0))->levels); }
NVN_FN(TextureGetSamples) { set_result(c, nvn_object_at<NvnTexture>(arg(c, 0))->samples); }
NVN_FN(TextureGetFormat) { set_result(c, nvn_object_at<NvnTexture>(arg(c, 0))->format); }
NVN_FN(TextureGetTarget) { set_result(c, nvn_object_at<NvnTexture>(arg(c, 0))->target); }
NVN_FN(TextureGetFlags) { set_result(c, nvn_object_at<NvnTexture>(arg(c, 0))->flags); }
NVN_FN(TextureGetStride) { set_result(c, nvn_object_at<NvnTexture>(arg(c, 0))->stride); }
NVN_FN(TextureGetDepthStencilMode) { set_result(c, nvn_object_at<NvnTexture>(arg(c, 0))->depth_stencil_mode); }
NVN_FN(TextureGetStorageSize) { set_result(c, nvn_object_at<NvnTexture>(arg(c, 0))->size); }
NVN_FN(TextureGetMemoryPool) { set_result(c, nvn_object_at<NvnTexture>(arg(c, 0))->pool->storage); }
NVN_FN(TextureGetMemoryOffset) { set_result(c, nvn_object_at<NvnTexture>(arg(c, 0))->offset); }
NVN_FN(TextureGetTextureAddress) { set_result(c, nvn_object_at<NvnTexture>(arg(c, 0))->gpu_address); }
NVN_FN(TextureGetDebugID) { set_result(c, 0); }  // the driver returns 0 (sdk 0x460d10)

// void nvnTextureGetSwizzle(const NVNtexture*, int* r, int* g, int* b, int* a)
NVN_FN(TextureGetSwizzle) {
    const NvnTexture* texture = nvn_object_at<NvnTexture>(arg(c, 0));
    for (unsigned i = 0; i < 4; ++i) *arg_ptr<u32>(c, 1 + i) = texture->swizzle[i];
}


// ---- texel access (nvnTextureWriteTexels, ReadTexels) -----------------------------------------------------------------------------
//
// The CPU reads and writes a texture's texels through these: linear memory on one side and the texture's block-linear storage on the other.
// The console's driver does it with a swizzle copy (sdk 0x4437b0, called by 0x4605b0 for a write and 0x460830 for a read) over a layout it
// keeps inside the texture object. The native object shares its view offsets, layer strides and block geometry with the GPU copies.
// Array layers have independent mip chains. Pitch-linear textures and buffers use direct byte addresses.
//
// The layout is the GM20B's block-linear one:
//   a GOB is 64 bytes across and 8 rows down, 512 bytes, with the bytes of a row in 16-byte pieces interleaved by the rule in
//   BlockLinear::offset
//   a block is one GOB across and 1 to 16 GOBs down (block_log2 has the driver's rule for the shape) and, for a 3D texture, 1 to 16 slices
//   deep; the GOBs of a block run down first, then slice by slice (the driver's slice address, sdk 0x45f6d4 to 0x45f708, adds
//   (z & (depth - 1)) << height-log2 GOBs inside a block and (z >> depth-log2) blocks of the level's grid across and down)
//   blocks run across the level first, then down, then slice by slice
// The driver's own swizzle (0x4437b0) takes the block shape as three log2 values (the words at +0, +4 and +8 of the layout it is given, the
// block's size being 512 shifted by their sum, 0x4437e0 to 0x443894), the same shape. The storage size this rule gives is compared with the
// driver's own answer (nvnTextureBuilderGetStorageSize) over many shapes in nvn_checks.cpp, and the shape rule with the driver's function.
// A format's block size in texels (1 x 1 for every uncompressed format) and bytes per block come from the driver's own format table,
// 48-byte entries indexed by NVNformat (reached through the GOT slot at sdk 0xd18b60, the way 0x45edfc reads it): byte +8 and +9 the
// block's width and height in texels, byte +16 its size in bytes (the layout helper 0x45ed90 copies exactly these into the layout).

namespace {

// NVNtextureTarget as the driver numbers it: 0 is 1D, 1 is 2D (nvn_checks.cpp sizes a 2D texture with it), 2 is 3D (the game's 32 x 32 x 32
// texture has it). 3 (1D array), 5 to 8 and 10 are the targets the layout helper special-cases (sdk 0x45edd8, 0x45ee64, 0x45eed8).
constexpr u32 kTarget3D = 2, kTarget1DArray = 3, kTargetBuffer = 10;
constexpr u64 kFormatTableGotSlot = 0xd18b60;
constexpr u32 kFormatTableEntries = 0x100;  // the table's entries are NVNformat values; the game's are all below this

struct FormatBlock {
    u32 width = 1, height = 1, bytes = 0;
};

FormatBlock format_block(u32 format) {
    FormatBlock block;
    if (format >= kFormatTableEntries) return block;
    const u8* entry = *reinterpret_cast<const u8* const*>(nvn_sdk_base() + kFormatTableGotSlot) + 48ull * format;
    block.width = entry[8];
    block.height = entry[9];
    block.bytes = entry[16];
    return block;
}

// The block shape the driver picks (the function at sdk 0x48f9b0, called by the level layout code at 0x442afc), as log2 of the GOBs a block
// is tall and deep. It looks at one number, t = n + n / 2 (n is the level's height in texel blocks for a 1D or 2D texture, its depth for a
// 3D one) and steps: a 2D block is 1 GOB tall for t <= 15, 2 for t <= 31, 4 for t <= 63, 8 for t <= 127 and 16 above; a 3D block is always 1
// GOB tall and 1 slice deep for t <= 1, 2 for t <= 3, 4 for t <= 7, 8 for t <= 15, 16 above. nvn_checks.cpp calls the driver's own function
// over a sweep and compares.
u32 block_log2(u32 t, bool three_d) {
    if (three_d) return t <= 1 ? 0 : t <= 3 ? 1 : t <= 7 ? 2 : t <= 15 ? 3 : 4;
    return t <= 15 ? 0 : t <= 31 ? 1 : t <= 63 ? 2 : t <= 127 ? 3 : 4;
}

struct BlockLinear {
    u32 block_width = 1, block_height = 1, bytes = 0;  // the format's block: texels across and down, bytes
    u32 width_blocks = 0, height_blocks = 0, depth = 1;
    u64 gob_columns = 0, gob_rows = 0;                 // the level in GOBs: across and down
    u32 gobs_tall = 1, gobs_deep = 1;                  // the block's shape
    u64 blocks_down = 0;                               // blocks down one slice

    // Level 0 (the default `level` 0): the block shape is the driver's choice for the texture's size (block_log2). A mip level keeps level 0's shape
    // clamped to the level: log2 of its GOBs tall is min(level 0's, ceil log2 of the level's GOB rows), and the same for depth (the hardware's rule:
    // Mesa's nil_tiling_clamp, MIT, agrees). Before M4g every level took the driver's choice for its own size, which is up to half the height for
    // levels that are not much smaller than a block (a 1100 x 600 BC texture: level 1 has 10 GOB rows, a block of 16, which the old rule made 8), and
    // the texture's mips came out in stripes.
    // `shape`: the shape the texture's file declares, when it is not the driver's choice (NvnTexture::block_shape); the levels clamp it the same way.
    BlockLinear(u32 target, u32 width, u32 height, u32 texture_depth, const FormatBlock& block, u32 level = 0, u32 shape = 0) {
        block_width = block.width;
        block_height = block.height;
        bytes = block.bytes;
        const bool three_d = target == kTarget3D;
        const u32 base_height_blocks = (height + block_height - 1) / block_height;
        const u32 base_depth = three_d ? std::max(texture_depth, 1u) : 1;
        u32 tall_log2 = three_d ? 0 : block_log2(base_height_blocks + base_height_blocks / 2, false);
        u32 deep_log2 = three_d ? block_log2(base_depth + base_depth / 2, true) : 0;
        if (shape) tall_log2 = (shape >> 4) & 0xF, deep_log2 = (shape >> 8) & 0xF;
        const u32 level_width = std::max(width >> level, 1u), level_height = std::max(height >> level, 1u);
        width_blocks = (level_width + block_width - 1) / block_width;
        height_blocks = (level_height + block_height - 1) / block_height;
        depth = three_d ? std::max(base_depth >> level, 1u) : 1;
        gob_columns = (u64{width_blocks} * bytes + 63) / 64;
        gob_rows = (u64{height_blocks} + 7) / 8;
        auto ceil_log2 = [](u64 n) { return n <= 1 ? 0u : static_cast<u32>(std::bit_width(n - 1)); };
        tall_log2 = std::min(tall_log2, ceil_log2(gob_rows));
        deep_log2 = std::min(deep_log2, ceil_log2(depth));
        gobs_tall = 1u << tall_log2;
        gobs_deep = 1u << deep_log2;
        blocks_down = (gob_rows + gobs_tall - 1) / gobs_tall;
    }

    // The byte offset of the byte at column `x` (bytes across the row) of row `y` (block rows) in slice `z`.
    u64 offset(u64 x, u64 y, u64 z) const {
        const u64 gob_x = x / 64, gob_y = y / 8;
        const u64 block_index = ((z / gobs_deep) * blocks_down + gob_y / gobs_tall) * gob_columns + gob_x;
        const u64 gob_in_block = (z % gobs_deep) * gobs_tall + gob_y % gobs_tall;
        // The bytes inside a GOB: 16-byte pieces, two across the 32-byte halves of a row pair, interleaved so a 64 x 8 GOB is
        // [x bit 5][y bits 2..1][x bit 4][y bit 0][x bits 3..0] from the top (the shape of the console's GOB, 0x4437b0's inner loops).
        const u64 gx = x % 64, gy = y % 8;
        const u64 in_gob = (gx / 32) * 256 + (gy / 2) * 64 + ((gx % 32) / 16) * 32 + (gy % 2) * 16 + gx % 16;
        return block_index * (512ull * gobs_tall * gobs_deep) + gob_in_block * 512 + in_gob;
    }
    u64 storage_bytes() const { return gob_columns * blocks_down * gobs_tall * ((depth + gobs_deep - 1) / gobs_deep) * gobs_deep * 512; }
};

// NVNcopyRegion: xoffset, yoffset, zoffset, width, height, depth (the driver reads them at +0, +4, +8, +12, +16, +20, sdk 0x4605e0 to 0x46068c).
struct CopyRegion {
    s32 x, y, z, width, height, depth;
};

// TextureGetViewOffset and the texel copy routines use the same address
// calculation (sdk 0x45f3d0). A 3D slice lives inside the mip's blocks,
// whereas an array layer has its own complete chain of levels.
struct TexelSurface {
    BlockLinear layout;
    u64 offset = 0, layer_stride = 0, pitch = 0;
    u32 target, base, slices;

    u64 address(u64 x, u64 y, u64 z) const {
        if (pitch) return y * pitch + x;
        return offset + layer_stride * (base + z) + layout.offset(x, y, layer_stride ? 0 : base + z);
    }
};

TexelSurface texel_surface(Context& c, const char* function, const NvnTexture& t, u64 view) {
    u32 target = t.target, level = 0, layer = 0, layers = 0;
    if (view) {
        u32 count = 0;
        if (!(nvn_driver_value(c, "TextureViewGetLevels", {view, reinterpret_cast<u64>(&level), reinterpret_cast<u64>(&count)}) & 1)) level = 0;
        if (!(nvn_driver_value(c, "TextureViewGetLayers", {view, reinterpret_cast<u64>(&layer), reinterpret_cast<u64>(&layers)}) & 1)) layer = layers = 0;
        if (!(nvn_driver_value(c, "TextureViewGetTarget", {view, reinterpret_cast<u64>(&target)}) & 1)) target = t.target;
    }
    // The driver rounds the region by the texture's stored block geometry,
    // even if the view changes the interpretation of a texel (sdk 0x4606a0).
    const auto format = format_block(t.format);
    if (!format.bytes || !format.width || !format.height) nvn_unsupported(c, function, "the format has no block size");
    if (t.flags & 0x222) nvn_unsupported(c, function, "a sparse, video or minimal texture layout");
    const auto grid = nvn_sample_grid(t.samples);
    const u32 width = t.width * grid.x, height = t.target == kTarget1DArray ? 1 : t.height * grid.y;
    const u32 levels = std::max(t.levels, 1u);
    if (level >= levels || levels > 32) nvn_unsupported(c, function, "a view outside the texture's mip levels");
    TexelSurface s{BlockLinear(t.target, width, height, t.depth, format, level, t.block_shape), 0, 0, 0, target, layer, 0};
    const u32 depth = t.target == kTarget3D ? s.layout.depth : vk_target_layers(t.target, t.height, t.depth);
    if (layer >= depth || layers > depth - layer) nvn_unsupported(c, function, "a view outside the texture's slices");
    s.slices = layers ? layers : depth - layer;
    if ((t.flags & 0x50) || t.target == kTargetBuffer) {
        const u64 row = u64{s.layout.width_blocks} * format.bytes;
        s.pitch = t.stride ? t.stride : row;
        if (levels != 1 || depth != 1 || s.pitch < row || s.pitch * (s.layout.height_blocks - 1) + row > t.size)
            nvn_unsupported(c, function, "invalid pitch-linear texture dimensions");
    } else if (level || (depth > 1 && t.target != kTarget3D)) {
        VkTextureLayout storage;
        std::string why;
        if (!vk_texture_layout(t.target, t.format, width, t.height * grid.y, t.depth, levels, storage, why, t.block_shape))
            nvn_unsupported(c, function, why.c_str());
        if (storage.source_bytes > t.size) nvn_unsupported(c, function, "mip or array layout exceeds the texture's storage");
        s.offset = storage.levels[level].source_offset;
        if (t.target != kTarget3D) s.layer_stride = storage.layer_stride;
    } else if (s.layout.storage_bytes() > t.size) {
        nvn_unsupported(c, function, "the block-linear layout exceeds the texture's storage");
    }
    return s;
}

// One call of the four texel functions. `write` moves linear memory (`data`) into the texture, otherwise the texture into it.
void texel_copy(Context& c, const char* function, bool write, bool strided) {
    NvnTexture* texture = nvn_object_at<NvnTexture>(arg(c, 0));
    const u64 view = arg(c, 1);
    const CopyRegion* region = arg_ptr<const CopyRegion>(c, 2);
    const u64 data = arg(c, 3);
    s64 row_stride = strided ? static_cast<s64>(arg(c, 4)) : 0, image_stride = strided ? static_cast<s64>(arg(c, 5)) : 0;
    const auto surface = texel_surface(c, function, *texture, view);
    // sdk 0x460628..0x460678 selects array slices along Y for a 1D array.
    CopyRegion mapped;
    if (surface.target == kTarget1DArray) {
        mapped = {region->x, 0, region->y, region->width, 1, region->height};
        region = &mapped;
    }
    const NvnPool* pool = texture->pool.get();
    if (!pool || !pool->cpu_visible || pool->virtual_pool) nvn_unsupported(c, function, "texel access to a texture in memory the CPU cannot see");
    // GPU writes to a CPU-visible pool are stored in the same tiled bytes before its fence signals.
    if (vk_survey_on()) vk_survey_use(*texture, write ? SurveyUse::CpuWriteTexels : SurveyUse::CpuReadTexels, std::format("region {},{},{} {}x{}x{}", region->x, region->y, region->z, region->width, region->height, region->depth));
    const auto& layout = surface.layout;
    const FormatBlock format{layout.block_width, layout.block_height, layout.bytes};
    // The region in blocks, as the driver rounds it (sdk 0x4606a0 to 0x46072c).
    const u32 depth_limit = surface.slices;
    if (region->width < 0 || region->height < 0 || region->x < 0 || region->y < 0 || region->z < 0)
        nvn_unsupported(c, function, "a copy region with a negative offset or size");
    if (region->depth < 1) return;  // the driver's loop over slices runs while depth >= 1 (0x460698)
    if (region->width == 0 || region->height == 0) return;
    const u64 x0 = (u64{static_cast<u32>(region->x)} + format.width - 1) / format.width, y0 = (u64{static_cast<u32>(region->y)} + format.height - 1) / format.height;
    const u64 width_blocks = (u64{static_cast<u32>(region->width)} + format.width - 1) / format.width;
    const u64 height_blocks = (u64{static_cast<u32>(region->height)} + format.height - 1) / format.height;
    if (x0 + width_blocks > layout.width_blocks || y0 + height_blocks > layout.height_blocks ||
        u64{static_cast<u32>(region->z)} + static_cast<u32>(region->depth) > depth_limit)
        nvn_unsupported(c, function, "a copy region outside the texture");
    // A stride of 0 means tightly packed rows and slices (the driver's csel on the stride, sdk 0x460758 and 0x460768).
    const s64 row_bytes = static_cast<s64>(width_blocks * format.bytes);
    if (row_stride == 0) row_stride = row_bytes;
    if (image_stride == 0) image_stride = row_stride * static_cast<s64>(height_blocks);

    u8* const storage = reinterpret_cast<u8*>(pool->memory + texture->offset);
    for (u64 slice = 0; slice < static_cast<u32>(region->depth); ++slice) {
        for (u64 row = 0; row < height_blocks; ++row) {
            u8* linear = reinterpret_cast<u8*>(data) + static_cast<s64>(slice) * image_stride + static_cast<s64>(row) * row_stride;
            // A row goes in pieces that stay inside one 16-byte run of a GOB row, whatever the texel size.
            const u64 x_begin = x0 * format.bytes, x_end = x_begin + static_cast<u64>(row_bytes);
            for (u64 x = x_begin; x < x_end;) {
                const u64 run = surface.pitch ? x_end - x : std::min<u64>(16 - x % 16, x_end - x);
                u8* texture_bytes = storage + surface.address(x, y0 + row, static_cast<u64>(region->z) + slice);
                if (write) std::memcpy(texture_bytes, linear + (x - x_begin), run);
                else std::memcpy(linear + (x - x_begin), texture_bytes, run);
                x += run;
            }
        }
    }
}

}  // namespace

// The storage the block-linear rule above needs for one level (0 when the format has no size in the driver's table): nvn_checks.cpp
// compares it with the driver's own answers (nvnTextureBuilderGetStorageSize) over many shapes.
namespace ttyd {
void nvn_format_block(u32 format, u32* block_width, u32* block_height, u32* bytes) {
    const FormatBlock block = format_block(format);
    *block_width = block.width;
    *block_height = block.height;
    *bytes = block.bytes;
}
void nvn_block_shape(bool three_d, u32 n, u32* tall_log2, u32* deep_log2) {
    const u32 log2 = block_log2(n + n / 2, three_d);
    *tall_log2 = three_d ? 0 : log2;
    *deep_log2 = three_d ? log2 : 0;
}
u64 nvn_block_linear_size(u32 target, u32 format, u32 width, u32 height, u32 depth, u32 levels) {
    const FormatBlock block = format_block(format);
    if (block.bytes == 0 || block.width == 0 || block.height == 0) return 0;
    u64 total = 0;
    for (u32 level = 0; level < std::max(levels, 1u); ++level) total += BlockLinear(target, width, height, depth, block, level).storage_bytes();
    return total;
}
const u8* nvn_format_entry(u32 format) {
    if (format >= kFormatTableEntries) return nullptr;
    return *reinterpret_cast<const u8* const*>(nvn_sdk_base() + kFormatTableGotSlot) + 48ull * format;
}
bool nvn_block_linear_level(u32 target, u32 format, u32 width, u32 height, u32 depth, u32 level, NvnBlockLinearLevel* out, u32 shape) {
    const FormatBlock block = format_block(format);
    if (block.bytes == 0 || block.width == 0 || block.height == 0) return false;
    const BlockLinear layout(target, width, height, depth, block, level, shape);
    out->width_blocks = layout.width_blocks;
    out->height_blocks = layout.height_blocks;
    out->depth = layout.depth;
    out->gob_columns = layout.gob_columns;
    out->blocks_down = layout.blocks_down;
    out->gobs_tall = layout.gobs_tall;
    out->gobs_deep = layout.gobs_deep;
    out->storage_bytes = layout.storage_bytes();
    return true;
}
u64 nvn_block_linear_offset(u32 target, u32 format, u32 width, u32 height, u32 depth, u32 level, u64 x_bytes, u64 y, u64 z, u32 shape) {
    const FormatBlock block = format_block(format);
    return BlockLinear(target, width, height, depth, block, level, shape).offset(x_bytes, y, z);
}
}  // namespace ttyd

// void nvnTextureWriteTexels(const NVNtexture*, const NVNtextureView*, const NVNcopyRegion*, const void* data) and the Strided one with
// a row and an image stride in bytes (0 meaning tightly packed): linear memory into the texture. ReadTexels is the other way.
NVN_FN(TextureGetViewOffset) {
    const auto surface = texel_surface(c, __func__, *nvn_object_at<NvnTexture>(arg(c, 0)), arg(c, 1));
    set_result(c, surface.address(0, 0, 0));
}
NVN_FN(TextureWriteTexels) { texel_copy(c, __func__, true, false); }
NVN_FN(TextureWriteTexelsStrided) { texel_copy(c, __func__, true, true); }
NVN_FN(TextureReadTexels) { texel_copy(c, __func__, false, false); }
NVN_FN(TextureReadTexelsStrided) { texel_copy(c, __func__, false, true); }
// void nvnTextureFlushTexels(const NVNtexture*, const NVNtextureView*, const NVNcopyRegion*) and InvalidateTexels: cache maintenance
// for CPU-cached texture memory, nothing here (rows in knowledge/platform-bindings.tsv).
NVN_FN(TextureFlushTexels) {}
NVN_FN(TextureInvalidateTexels) {}

// ---- texture and sampler descriptor pools -----------------------------------------------------------------------------------------

namespace {

// Unlike TexturePoolInitialize (sdk 0x4600d0), SamplerPoolInitialize (0x45c8a0) writes two descriptors before any registration.
// Both use the builder defaults with edge clamping. The constants at sdk 0xa9e630 and 0xa9e640 select 1x and 2x anisotropy.
void initialize_pool_samplers(Context& c, NvnDescriptorPool& pool) {
    alignas(8) u8 builder[48] = {};
    const u64 address = reinterpret_cast<u64>(builder);
    nvn_driver_value(c, "SamplerBuilderSetDevice", {address, pool.pool ? pool.pool->device : 0});
    nvn_driver_value(c, "SamplerBuilderSetDefaults", {address});
    constexpr u32 clamp_to_edge = 7;
    nvn_driver_value(c, "SamplerBuilderSetWrapMode", {address, clamp_to_edge, clamp_to_edge, clamp_to_edge});
    for (u32 id = 0; id < std::min(pool.count, 2u); ++id) {
        c.v[0] = V128{std::bit_cast<u32>(static_cast<float>(id + 1)), 0};
        nvn_driver_value(c, "SamplerBuilderSetMaxAnisotropy", {address});
        nvn_descriptor_write(pool, id, 0, 0, builder, sizeof builder);
    }
}

void initialize_descriptor_pool(Context& c, NvnKind kind) {
    const u64 storage = arg(c, 0);
    auto* pool = new NvnDescriptorPool(kind);
    const u64 memory_pool = arg(c, 1);
    pool->pool = memory_pool ? nvn_object_at<NvnPool>(memory_pool)->shared_from_this() : nullptr;
    pool->offset = arg(c, 2);
    pool->count = arg32(c, 3);
    pool->entries.resize(pool->count);
    if (kind == NvnKind::SamplerPool) initialize_pool_samplers(c, *pool);
    nvn_register_object(*pool, storage);
    std::memset(reinterpret_cast<void*>(storage), 0, 16);
    nvn_set_object(storage, pool);
    set_result(c, 1);
}

void finalize_descriptor_pool(Context& c) {
    const u64 storage = arg(c, 0);
    NvnDescriptorPool* pool = nvn_object_at<NvnDescriptorPool>(storage);
    vk_lifetime_descriptor_pool_finalized(*pool, vk_diag_present_now(), c.x[30]);  // run --lifetime-check
    nvn_unregister_object(*pool);
    nvn_set_object<NvnDescriptorPool>(storage, nullptr);
    delete pool;
}

u32 checked_id(Context& c, const NvnDescriptorPool& pool, u32 id) {
    if (id >= pool.entries.size()) nvn_unsupported(c, "nvn*PoolRegister*", "a descriptor id beyond the pool's size");
    return id;
}

std::mutex g_descriptor_write_lock;  // one registration at a time (writers are rare; readers never take it)
std::atomic<u64> g_descriptor_read_retries{0};

constexpr size_t kEntryWords = 2 + sizeof(NvnDescriptorPool::Entry::state) / 8;  // object, serial and state, as 64-bit words

}  // namespace

namespace ttyd {

// The entry's words go through std::atomic_ref (relaxed): with the sequence number's fences around them this is the seqlock of nvn_objects.h without a data race.
void nvn_descriptor_write(NvnDescriptorPool& pool, u32 id, u64 object, u64 serial, const u8* state, size_t bytes) {
    NvnDescriptorPool::Entry& e = pool.entries[id];
    u64 words[kEntryWords] = {};
    words[0] = object;
    words[1] = serial;
    if (state) std::memcpy(&words[2], state, std::min(bytes, sizeof e.state));
    const std::lock_guard lock(g_descriptor_write_lock);
    std::atomic_ref<u32> sequence(e.sequence);
    const u32 s = sequence.load(std::memory_order_relaxed);
    sequence.store(s + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);  // the odd number is seen before any word of the new registration
    std::atomic_ref<u64>(e.object).store(words[0], std::memory_order_relaxed);
    std::atomic_ref<u64>(e.serial).store(words[1], std::memory_order_relaxed);
    u64* state_words = reinterpret_cast<u64*>(e.state);
    for (size_t i = 2; i < kEntryWords; ++i) std::atomic_ref<u64>(state_words[i - 2]).store(words[i], std::memory_order_relaxed);
    sequence.store(s + 2, std::memory_order_release);
    if (id >= pool.registered_end.load(std::memory_order_relaxed)) pool.registered_end.store(id + 1, std::memory_order_release);
    pool.generation.fetch_add(1, std::memory_order_release);
}

NvnDescriptorPool::Entry nvn_descriptor_read(const NvnDescriptorPool& pool, u32 id) {
    auto& e = const_cast<NvnDescriptorPool::Entry&>(pool.entries[id]);
    std::atomic_ref<u32> sequence(e.sequence);
    u64* state_words = reinterpret_cast<u64*>(e.state);
    NvnDescriptorPool::Entry copy;
    for (;;) {
        const u32 before = sequence.load(std::memory_order_acquire);
        if (!(before & 1)) {
            copy.object = std::atomic_ref<u64>(e.object).load(std::memory_order_relaxed);
            copy.serial = std::atomic_ref<u64>(e.serial).load(std::memory_order_relaxed);
            for (size_t i = 2; i < kEntryWords; ++i) {
                const u64 word = std::atomic_ref<u64>(state_words[i - 2]).load(std::memory_order_relaxed);
                std::memcpy(copy.state + (i - 2) * 8, &word, 8);
            }
            std::atomic_thread_fence(std::memory_order_acquire);  // the words are read before the number is read again
            if (sequence.load(std::memory_order_relaxed) == before) {
                copy.sequence = before;
                return copy;
            }
        }
        g_descriptor_read_retries.fetch_add(1, std::memory_order_relaxed);
        _mm_pause();
    }
}

u64 nvn_descriptor_read_retries() { return g_descriptor_read_retries.load(std::memory_order_relaxed); }

}  // namespace ttyd

NVN_FN(TexturePoolInitialize) { initialize_descriptor_pool(c, NvnKind::TexturePool); }
NVN_FN(TexturePoolFinalize) { finalize_descriptor_pool(c); }
NVN_FN(TexturePoolGetMemoryPool) { set_result(c, nvn_object_at<NvnDescriptorPool>(arg(c, 0))->pool->storage); }
NVN_FN(TexturePoolGetMemoryOffset) { set_result(c, nvn_object_at<NvnDescriptorPool>(arg(c, 0))->offset); }
NVN_FN(TexturePoolGetSize) { set_result(c, nvn_object_at<NvnDescriptorPool>(arg(c, 0))->count); }

// void nvnTexturePoolRegisterTexture(NVNtexturePool*, int id, const NVNtexture*, const NVNtextureView* view) and RegisterImage
static void register_texture(Context& c) {
    NvnDescriptorPool& pool = *nvn_object_at<NvnDescriptorPool>(arg(c, 0));
    const u32 id = checked_id(c, pool, arg32(c, 1));
    u64 serial = 0;  // the texture this registration is for (the storage can hold another texture later: the id is stale then)
    if (arg(c, 2)) {
        const auto hold = nvn_texture_hold();
        if (const NvnTexture* t = nvn_texture_live_at_held(arg(c, 2))) serial = t->id;
    }
    // a texture view is 16 bytes (sdk 0x45eb00); none: zeros
    const u8* view = arg(c, 3) ? arg_ptr<const u8>(c, 3) : nullptr;
    if (vk_recorder_active() && !vk_lifetime_on()) {
        vk_recorder_register_texture(c, pool, id, arg(c, 2), serial, view);
        return;
    }
    if (vk_recorder_started()) vk_recorder_drain_other();
    nvn_descriptor_write(pool, id, arg(c, 2), serial, view, 16);
    if (vk_lifetime_on()) vk_lifetime_texture_registered(pool, id, arg(c, 2) ? nvn_object_at<NvnTexture>(arg(c, 2)) : nullptr, c.x[30]);  // run --lifetime-check
}
NVN_FN(TexturePoolRegisterTexture) { register_texture(c); }
NVN_FN(TexturePoolRegisterImage) { register_texture(c); }

NVN_FN(SamplerPoolInitialize) { initialize_descriptor_pool(c, NvnKind::SamplerPool); }
NVN_FN(SamplerPoolFinalize) { finalize_descriptor_pool(c); }
NVN_FN(SamplerPoolGetMemoryPool) { set_result(c, nvn_object_at<NvnDescriptorPool>(arg(c, 0))->pool->storage); }
NVN_FN(SamplerPoolGetMemoryOffset) { set_result(c, nvn_object_at<NvnDescriptorPool>(arg(c, 0))->offset); }
NVN_FN(SamplerPoolGetSize) { set_result(c, nvn_object_at<NvnDescriptorPool>(arg(c, 0))->count); }

// void nvnSamplerPoolRegisterSampler(NVNsamplerPool*, int id, const NVNsampler*): the sampler's 48 bytes of state (a sampler keeps its
// builder's 48 bytes at +8, sdk 0x45c710)
NVN_FN(SamplerPoolRegisterSampler) {
    NvnDescriptorPool& pool = *nvn_object_at<NvnDescriptorPool>(arg(c, 0));
    nvn_descriptor_write(pool, checked_id(c, pool, arg32(c, 1)), arg(c, 2), 0, arg_ptr<const u8>(c, 2) + 8, 48);
}
// void nvnSamplerPoolRegisterSamplerBuilder(NVNsamplerPool*, int id, const NVNsamplerBuilder*)
NVN_FN(SamplerPoolRegisterSamplerBuilder) {
    NvnDescriptorPool& pool = *nvn_object_at<NvnDescriptorPool>(arg(c, 0));
    nvn_descriptor_write(pool, checked_id(c, pool, arg32(c, 1)), 0, 0, arg_ptr<const u8>(c, 2), 48);
}
namespace ttyd {
void nvn_link_texture() {}
}  // namespace ttyd
