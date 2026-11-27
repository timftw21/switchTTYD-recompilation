// The NVN functions that are pure state: builders (device, queue, memory pool, buffer, texture, sampler, window) and the state objects
// (blend, channel mask, color, depth-stencil, multisample, polygon, vertex attribute, vertex stream, texture view). Each reads and
// writes only the storage of the object it is given (a few bit fields or words of it), and calls nothing.
//
// The driver's own translated function serves them. That is the console's behaviour by construction: the layout, the bit packing and the
// defaults are the driver's, the object stays in the game's own storage (nn::gfx copies a builder by value and gets a builder that
// behaves the same), and a getter returns what the setter stored. A native copy would have to rediscover each of these layouts. Step 4
// reads a state object the same way (the driver's getters, or the layout once it matters), and the checks (nvn_checks.cpp) compare the
// natively computed storage sizes with the driver's getters on builders these functions filled in.
//
// The criterion, from the translated code of all 534 functions: no call (bl, blr), no indirect branch, and every memory access based on
// an argument register, the stack or the sdk's own read-only constants; so none of these functions reaches the device, a pool or anything
// else a native object keeps. Left out although they are in these families: QueueBuilderGetQueueMemorySize (reads the device's
// capabilities) and the TextureBuilder functions that size or lay out storage (GetStorageSize, GetStorageAlignment, GetStorageClass,
// GetRawStorageClass, GetZCullStorageSize, GetViewOffset, GetSparseTileLayout), which nvn_texture.cpp implements natively.

#include "graphics/nvn_internal.h"

namespace ttyd {

namespace {

const NvnDriverRegistrar kPureState{
// BlendState
    "BlendStateGetAdvancedMode",
    "BlendStateGetAdvancedNormalizedDst",
    "BlendStateGetAdvancedOverlap",
    "BlendStateGetAdvancedPremultipliedSrc",
    "BlendStateGetBlendEquation",
    "BlendStateGetBlendFunc",
    "BlendStateGetBlendTarget",
    "BlendStateSetAdvancedMode",
    "BlendStateSetAdvancedNormalizedDst",
    "BlendStateSetAdvancedOverlap",
    "BlendStateSetAdvancedPremultipliedSrc",
    "BlendStateSetBlendEquation",
    "BlendStateSetBlendFunc",
    "BlendStateSetBlendTarget",
    "BlendStateSetDefaults",
// ChannelMaskState
    "ChannelMaskStateGetChannelMask",
    "ChannelMaskStateSetChannelMask",
    "ChannelMaskStateSetDefaults",
// ColorState
    "ColorStateGetAlphaTest",
    "ColorStateGetBlendEnable",
    "ColorStateGetLogicOp",
    "ColorStateSetAlphaTest",
    "ColorStateSetBlendEnable",
    "ColorStateSetDefaults",
    "ColorStateSetLogicOp",
// DepthStencilState
    "DepthStencilStateGetDepthFunc",
    "DepthStencilStateGetDepthTestEnable",
    "DepthStencilStateGetDepthWriteEnable",
    "DepthStencilStateGetStencilFunc",
    "DepthStencilStateGetStencilOp",
    "DepthStencilStateGetStencilTestEnable",
    "DepthStencilStateSetDefaults",
    "DepthStencilStateSetDepthFunc",
    "DepthStencilStateSetDepthTestEnable",
    "DepthStencilStateSetDepthWriteEnable",
    "DepthStencilStateSetStencilFunc",
    "DepthStencilStateSetStencilOp",
    "DepthStencilStateSetStencilTestEnable",
// MultisampleState
    "MultisampleStateGetAlphaToCoverageDither",
    "MultisampleStateGetAlphaToCoverageEnable",
    "MultisampleStateGetCoverageModulationMode",
    "MultisampleStateGetCoverageToColorEnable",
    "MultisampleStateGetCoverageToColorOutput",
    "MultisampleStateGetMultisampleEnable",
    "MultisampleStateGetRasterSamples",
    "MultisampleStateGetSampleLocationsEnable",
    "MultisampleStateGetSampleLocationsGridEnable",
    "MultisampleStateGetSamples",
    "MultisampleStateSetAlphaToCoverageDither",
    "MultisampleStateSetAlphaToCoverageEnable",
    "MultisampleStateSetCoverageModulationMode",
    "MultisampleStateSetCoverageToColorEnable",
    "MultisampleStateSetCoverageToColorOutput",
    "MultisampleStateSetDefaults",
    "MultisampleStateSetMultisampleEnable",
    "MultisampleStateSetRasterSamples",
    "MultisampleStateSetSampleLocations",
    "MultisampleStateSetSampleLocationsEnable",
    "MultisampleStateSetSampleLocationsGridEnable",
    "MultisampleStateSetSamples",
// PolygonState
    "PolygonStateGetCullFace",
    "PolygonStateGetFrontFace",
    "PolygonStateGetPolygonMode",
    "PolygonStateGetPolygonOffsetEnables",
    "PolygonStateSetCullFace",
    "PolygonStateSetDefaults",
    "PolygonStateSetFrontFace",
    "PolygonStateSetPolygonMode",
    "PolygonStateSetPolygonOffsetEnables",
// VertexAttribState
    "VertexAttribStateGetFormat",
    "VertexAttribStateGetStreamIndex",
    "VertexAttribStateSetDefaults",
    "VertexAttribStateSetFormat",
    "VertexAttribStateSetStreamIndex",
// VertexStreamState
    "VertexStreamStateGetDivisor",
    "VertexStreamStateGetStride",
    "VertexStreamStateSetDefaults",
    "VertexStreamStateSetDivisor",
    "VertexStreamStateSetStride",
// SamplerBuilder
    "SamplerBuilderGetBorderColor",
    "SamplerBuilderGetBorderColori",
    "SamplerBuilderGetBorderColorui",
    "SamplerBuilderGetCompare",
    "SamplerBuilderGetDevice",
    "SamplerBuilderGetLodBias",
    "SamplerBuilderGetLodClamp",
    "SamplerBuilderGetLodSnap",
    "SamplerBuilderGetMaxAnisotropy",
    "SamplerBuilderGetMinMagFilter",
    "SamplerBuilderGetReductionFilter",
    "SamplerBuilderGetWrapMode",
    "SamplerBuilderSetBorderColor",
    "SamplerBuilderSetBorderColori",
    "SamplerBuilderSetBorderColorui",
    "SamplerBuilderSetCompare",
    "SamplerBuilderSetDefaults",
    "SamplerBuilderSetDevice",
    "SamplerBuilderSetLodBias",
    "SamplerBuilderSetLodClamp",
    "SamplerBuilderSetLodSnap",
    "SamplerBuilderSetMaxAnisotropy",
    "SamplerBuilderSetMinMagFilter",
    "SamplerBuilderSetReductionFilter",
    "SamplerBuilderSetWrapMode",
// TextureBuilder
    "TextureBuilderGetDepth",
    "TextureBuilderGetDepthStencilMode",
    "TextureBuilderGetDevice",
    "TextureBuilderGetFlags",
    "TextureBuilderGetFormat",
    "TextureBuilderGetGLTextureName",
    "TextureBuilderGetHeight",
    "TextureBuilderGetLevels",
    "TextureBuilderGetMemoryOffset",
    "TextureBuilderGetMemoryPool",
    "TextureBuilderGetPackagedTextureData",
    "TextureBuilderGetPackagedTextureLayout",
    "TextureBuilderGetSamples",
    "TextureBuilderGetStride",
    "TextureBuilderGetSwizzle",
    "TextureBuilderGetTarget",
    "TextureBuilderGetWidth",
    "TextureBuilderSetDefaults",
    "TextureBuilderSetDepth",
    "TextureBuilderSetDepthStencilMode",
    "TextureBuilderSetDevice",
    "TextureBuilderSetFlags",
    "TextureBuilderSetFormat",
    "TextureBuilderSetGLTextureName",
    "TextureBuilderSetHeight",
    "TextureBuilderSetLevels",
    "TextureBuilderSetPackagedTextureData",
    "TextureBuilderSetPackagedTextureLayout",
    "TextureBuilderSetSamples",
    "TextureBuilderSetSize1D",
    "TextureBuilderSetSize2D",
    "TextureBuilderSetSize3D",
    "TextureBuilderSetStorage",
    "TextureBuilderSetStride",
    "TextureBuilderSetSwizzle",
    "TextureBuilderSetTarget",
    "TextureBuilderSetWidth",
// TextureView
    "TextureViewCompare",
    "TextureViewGetDepthStencilMode",
    "TextureViewGetFormat",
    "TextureViewGetLayers",
    "TextureViewGetLevels",
    "TextureViewGetSwizzle",
    "TextureViewGetTarget",
    "TextureViewSetDefaults",
    "TextureViewSetDepthStencilMode",
    "TextureViewSetFormat",
    "TextureViewSetLayers",
    "TextureViewSetLevels",
    "TextureViewSetSwizzle",
    "TextureViewSetTarget",
// QueueBuilder
    "QueueBuilderGetCommandFlushThreshold",
    "QueueBuilderGetCommandMemorySize",
    "QueueBuilderGetComputeMemorySize",
    "QueueBuilderGetControlMemorySize",
    "QueueBuilderGetDevice",
    "QueueBuilderGetFlags",
    "QueueBuilderGetMemory",
    "QueueBuilderGetMemorySize",
    "QueueBuilderGetQueuePriority",
    "QueueBuilderSetCommandFlushThreshold",
    "QueueBuilderSetCommandMemorySize",
    "QueueBuilderSetComputeMemorySize",
    "QueueBuilderSetControlMemorySize",
    "QueueBuilderSetDefaults",
    "QueueBuilderSetDevice",
    "QueueBuilderSetFlags",
    "QueueBuilderSetQueueMemory",
    "QueueBuilderSetQueuePriority",
// WindowBuilder
    "WindowBuilderGetDevice",
    "WindowBuilderGetNativeWindow",
    "WindowBuilderGetNumActiveTextures",
    "WindowBuilderGetNumTextures",
    "WindowBuilderGetPresentInterval",
    "WindowBuilderGetTexture",
    "WindowBuilderSetDefaults",
    "WindowBuilderSetDevice",
    "WindowBuilderSetNativeWindow",
    "WindowBuilderSetNumActiveTextures",
    "WindowBuilderSetPresentInterval",
    "WindowBuilderSetTextures",
// DeviceBuilder
    "DeviceBuilderGetFlags",
    "DeviceBuilderSetDefaults",
    "DeviceBuilderSetFlags",
// MemoryPoolBuilder
    "MemoryPoolBuilderGetDevice",
    "MemoryPoolBuilderGetFlags",
    "MemoryPoolBuilderGetMemory",
    "MemoryPoolBuilderGetSize",
    "MemoryPoolBuilderSetDefaults",
    "MemoryPoolBuilderSetDevice",
    "MemoryPoolBuilderSetFlags",
    "MemoryPoolBuilderSetStorage",
// BufferBuilder
    "BufferBuilderGetDevice",
    "BufferBuilderGetMemoryOffset",
    "BufferBuilderGetMemoryPool",
    "BufferBuilderGetSize",
    "BufferBuilderSetDefaults",
    "BufferBuilderSetDevice",
    "BufferBuilderSetStorage",
};


// Device-level and debug functions the driver implements without touching anything but their argument: the window origin and depth mode
// words at the start of the device storage, the handle encodings (the id arithmetic of DeviceGetTextureHandle and the others), and
// the debug hooks (a single ret, or `movz w0, #1; ret` for the automatic-checkpoint switches).
const NvnDriverRegistrar kDevicePure{
    "DeviceGetDepthMode", "DeviceSetDepthMode", "DeviceGetWindowOriginMode", "DeviceSetWindowOriginMode",
    "DeviceGetTextureHandle", "DeviceGetImageHandle", "DeviceGetSeparateSamplerHandle", "DeviceGetSeparateTextureHandle", "DeviceGetTexelFetchHandle",
    "DeviceGenerateDebugDomainId", "DeviceFinalizeCommandHandle", "DeviceInstallDebugCallback", "DeviceIsExternalDebuggerAttached", "DeviceWalkDebugDatabase",
    "DeviceSetAutomaticCheckpointsByDebugGroup", "DeviceSetAutomaticCheckpointsEnable", "DeviceSetAutomaticCheckpointsMask",
    "DeviceSetAutomaticCheckpointsSamplingInterval", "DeviceSetCheckpointCallStacksEnable", "DeviceSetCheckpointMaxCallStacksDepth",
    "DeviceSetIntermediateShaderCache",
    "BufferSetDebugLabel", "CommandBufferSetDebugLabel", "DeviceSetDebugLabel", "MemoryPoolSetDebugLabel", "ProgramSetDebugLabel", "QueueSetDebugLabel",
    "SamplerPoolSetDebugLabel", "SamplerSetDebugLabel", "SyncSetDebugLabel", "TexturePoolSetDebugLabel", "TextureSetDebugLabel", "WindowSetDebugLabel",
};

// The texture sizing functions run the driver's translated layout code (see nvn_texture.cpp: the device fields it reads are filled in at
// device start, and the one question it asks the GPU service is answered by the native NvRmGpuDeviceChooseKind).
const NvnDriverRegistrar kTextureLayout{"TextureBuilderGetStorageSize", "TextureBuilderGetStorageAlignment"};

// The sampler object keeps its builder's 48 bytes at +8 (sdk 0x45c710) and every one of its functions reads or compares only those; the
// queue-memory size and the timestamp conversion read device fields that nvn_texture.cpp's GPU record fills.
const NvnDriverRegistrar kSamplerAndSizes{
    "SamplerInitialize", "SamplerFinalize", "SamplerCompare", "SamplerGetBorderColor", "SamplerGetBorderColori", "SamplerGetBorderColorui",
    "SamplerGetCompare", "SamplerGetLodBias", "SamplerGetLodClamp", "SamplerGetMaxAnisotropy", "SamplerGetMinMagFilter", "SamplerGetReductionFilter",
    "SamplerGetWrapMode", "SamplerGetDebugID",
    "QueueBuilderGetQueueMemorySize", "DeviceGetTimestampInNanoseconds",
    // The event builder is two words, and the checkpoint calls answer 1 (checkpoints are a debugger feature).
    "EventBuilderSetDefaults", "EventBuilderSetStorage", "EventBuilderGetMemoryPool", "EventBuilderGetMemoryOffset", "EventBuilderGetStorage",
    "CommandBufferInsertCheckpointStatic", "CommandBufferInsertCheckpointDynamic",
};
}  // namespace

void nvn_link_state() {}

}  // namespace ttyd
