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
#include <set>

#include "graphics/nvn_internal.h"
#include "graphics/nvn_objects.h"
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
}  // namespace

void nvn_textures_for_each(const std::function<void(const NvnTexture&)>& visit) {
    std::lock_guard lock(g_texture_lock);
    std::vector<const NvnTexture*> sorted(g_textures.begin(), g_textures.end());
    std::sort(sorted.begin(), sorted.end(), [](const NvnTexture* a, const NvnTexture* b) { return a->id < b->id; });
    for (const NvnTexture* texture : sorted) visit(*texture);
}
// The device fields the driver's translated code reads for texture sizes and alignments (sdk 0x45e530, 0x45e8c0, 0x45ed90, 0x45e654, 0x457c94), for the
// queue-memory size (0x45a290) and for the timestamp conversion (0x44f560), as the Switch's GM20B and its driver leave them. The driver fills
// them from the GPU service's description when the device starts (sdk 0x457fc0); that description is hardware, not something the binary holds, so each
// value says whether the binary establishes it or it is an assumption, and why. nvn_checks.cpp's poison probe shows the sizing code reads no other word.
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
    {172, 4, 2, true, "streaming multiprocessors: two on the GM20B (DeviceGetInteger cases 23, 24 and 55 answer from +172 and +180, sdk 0x454550; the count itself is the GPU's)"},
    {180, 4, 64, true, "warps one multiprocessor holds: 64 on the GM20B"},
    {184, 4, 0, true, "low word of a 64-bit field the driver copies from the GPU description (sdk 0x463720); the queue-memory size adds it shifted by 10"},
    {200, 4, 0x10000, true, "alignment of a compressible texture's storage, the GPU's big page: 64 KiB on the GM20B (copied from the description at sdk 0x45809c)"},
    {248, 4, 1, false, "a flag the driver sets at start (strb #1, sdk 0x458088)"},
    {252, 4, 0x1000, true, "alignment the queue-memory size rounds to: 4 KiB"},
    {2448, 8, 0, false, "the GPU service object NvRmGpuDeviceChooseKind is called with; the native binding ignores it, but the driver's code needs it non-null (set below)"},
    {6664, 4, 0, false, "compared with 0x76165656 (a debug override that turns compression off, sdk 0x45e5f0); a retail device has no override"},
    {6668, 4, 0, false, "compared with 0x76165656 (see +6664)"},
    {6908, 4, 0, true, "bit 8 clear selects the smaller constant of the queue-memory size (sdk 0x45a2f8)"},
    {6936, 4, 0, false, "cleared by the driver at start (sdk 0x454118), read as a byte; zero"},
    {6940, 4, 1, true, "whether the GPU service offers compressible kinds at all: yes on the GM20B (the driver asks NvRmGpuDeviceChooseKind)"},
};

void nvn_fill_gpu_record(u64 device_storage) {
    for (const GpuRecordField& field : kGpuRecord) {
        if (field.offset == 2448) *reinterpret_cast<u64*>(device_storage + field.offset) = device_storage;  // any non-null value
        else if (field.size == 8) *reinterpret_cast<u64*>(device_storage + field.offset) = field.value;
        else *reinterpret_cast<u32*>(device_storage + field.offset) = static_cast<u32>(field.value);
    }
}

void nvn_gpu_record_report(JsonWriter& json) {
    json.key("gpu_record").begin_array();
    for (const GpuRecordField& field : kGpuRecord)
        json.begin_object().field("device_offset", field.offset).field("value", field.value).field("status", field.assumed ? "assumed" : "established").field("basis", field.basis).end_object();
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
    texture->pool = pool;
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
    texture->size = get("TextureBuilderGetStorageSize");
    texture->alignment = get("TextureBuilderGetStorageAlignment");
    // The driver refuses a texture that does not fit its pool or sits at an offset the layout cannot have.
    if (texture->alignment == 0 || (texture->offset % texture->alignment) != 0 || texture->offset + texture->size > pool->size) {
        delete texture;
        return set_result(c, 0);
    }
    texture->gpu_address = pool->gpu_base + texture->offset;
    nvn_register_object(*texture, storage);
    {
        std::lock_guard lock(g_texture_lock);
        g_textures.insert(texture);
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
    }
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


// ---- texture and sampler descriptor pools -----------------------------------------------------------------------------------------

namespace {

// bool nvnTexturePoolInitialize(NVNtexturePool*, const NVNmemoryPool*, ptrdiff_t offset, int numDescriptors) and the sampler pool's: the driver
// keeps the arguments and returns true (sdk 0x4600d0); the descriptors are written when something is registered.
void initialize_descriptor_pool(Context& c, NvnKind kind) {
    const u64 storage = arg(c, 0);
    auto* pool = new NvnDescriptorPool(kind);
    const u64 memory_pool = arg(c, 1);
    pool->pool = memory_pool ? nvn_object_at<NvnPool>(memory_pool) : nullptr;
    pool->offset = arg(c, 2);
    pool->count = arg32(c, 3);
    pool->entries.resize(pool->count);
    nvn_register_object(*pool, storage);
    std::memset(reinterpret_cast<void*>(storage), 0, 16);
    nvn_set_object(storage, pool);
    set_result(c, 1);
}

void finalize_descriptor_pool(Context& c) {
    const u64 storage = arg(c, 0);
    NvnDescriptorPool* pool = nvn_object_at<NvnDescriptorPool>(storage);
    nvn_unregister_object(*pool);
    nvn_set_object<NvnDescriptorPool>(storage, nullptr);
    delete pool;
}

NvnDescriptorPool::Entry& entry_at(Context& c, NvnDescriptorPool& pool, u32 id) {
    if (id >= pool.entries.size()) nvn_unsupported(c, "nvn*PoolRegister*", "a descriptor id beyond the pool's size");
    return pool.entries[id];
}

}  // namespace

NVN_FN(TexturePoolInitialize) { initialize_descriptor_pool(c, NvnKind::TexturePool); }
NVN_FN(TexturePoolFinalize) { finalize_descriptor_pool(c); }
NVN_FN(TexturePoolGetMemoryPool) { set_result(c, nvn_object_at<NvnDescriptorPool>(arg(c, 0))->pool->storage); }
NVN_FN(TexturePoolGetMemoryOffset) { set_result(c, nvn_object_at<NvnDescriptorPool>(arg(c, 0))->offset); }
NVN_FN(TexturePoolGetSize) { set_result(c, nvn_object_at<NvnDescriptorPool>(arg(c, 0))->count); }

// void nvnTexturePoolRegisterTexture(NVNtexturePool*, int id, const NVNtexture*, const NVNtextureView* view) and RegisterImage
static void register_texture(Context& c) {
    NvnDescriptorPool& pool = *nvn_object_at<NvnDescriptorPool>(arg(c, 0));
    NvnDescriptorPool::Entry& entry = entry_at(c, pool, arg32(c, 1));
    entry.object = arg(c, 2);
    std::memset(entry.state, 0, sizeof entry.state);
    if (arg(c, 3)) std::memcpy(entry.state, arg_ptr<const u8>(c, 3), 16);  // a texture view is 16 bytes (sdk 0x45eb00)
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
    NvnDescriptorPool::Entry& entry = entry_at(c, pool, arg32(c, 1));
    entry.object = arg(c, 2);
    std::memcpy(entry.state, arg_ptr<const u8>(c, 2) + 8, 48);
}
// void nvnSamplerPoolRegisterSamplerBuilder(NVNsamplerPool*, int id, const NVNsamplerBuilder*)
NVN_FN(SamplerPoolRegisterSamplerBuilder) {
    NvnDescriptorPool& pool = *nvn_object_at<NvnDescriptorPool>(arg(c, 0));
    NvnDescriptorPool::Entry& entry = entry_at(c, pool, arg32(c, 1));
    entry.object = 0;
    std::memcpy(entry.state, arg_ptr<const u8>(c, 2), 48);
}
namespace ttyd {
void nvn_link_texture() {}
}  // namespace ttyd
