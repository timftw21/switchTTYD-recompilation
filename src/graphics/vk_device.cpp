// The Vulkan instance, device and allocator (vk_device.h).

#include "graphics/vk_device.h"

#include "graphics/shader_translate.h"
#include "graphics/vk_diag.h"

#include <algorithm>
#include <deque>
#include <cstdlib>
#include <cstring>
#include <format>
#include <set>
#include <thread>

#include "cpu/stop.h"
#include "diagnostics/crash_ring.h"

namespace ttyd {

namespace {

VkContext g_context;
std::atomic<bool> g_ready{false};
std::mutex g_validation_lock;
VkValidationCounts g_validation;
std::map<std::string, size_t> g_record_index;  // "error <id>" -> its entry in g_validation.records (under g_validation_lock)
std::atomic<u64> g_vram_peak{0};
std::string g_device_name, g_driver_text;
bool g_denorm_preserve_f32 = false, g_denorm_flush_f32 = false;  // shaderDenormPreserveFloat32 and shaderDenormFlushToZeroFloat32 of the last device checked (the report's)
u32 g_api_version = 0;

constexpr const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";
constexpr size_t kFirstErrors = 12;

const char* object_type_name(VkObjectType type) {
    switch (type) {
        case VK_OBJECT_TYPE_INSTANCE: return "VkInstance";
        case VK_OBJECT_TYPE_PHYSICAL_DEVICE: return "VkPhysicalDevice";
        case VK_OBJECT_TYPE_DEVICE: return "VkDevice";
        case VK_OBJECT_TYPE_QUEUE: return "VkQueue";
        case VK_OBJECT_TYPE_SEMAPHORE: return "VkSemaphore";
        case VK_OBJECT_TYPE_COMMAND_BUFFER: return "VkCommandBuffer";
        case VK_OBJECT_TYPE_FENCE: return "VkFence";
        case VK_OBJECT_TYPE_DEVICE_MEMORY: return "VkDeviceMemory";
        case VK_OBJECT_TYPE_BUFFER: return "VkBuffer";
        case VK_OBJECT_TYPE_IMAGE: return "VkImage";
        case VK_OBJECT_TYPE_QUERY_POOL: return "VkQueryPool";
        case VK_OBJECT_TYPE_IMAGE_VIEW: return "VkImageView";
        case VK_OBJECT_TYPE_SHADER_MODULE: return "VkShaderModule";
        case VK_OBJECT_TYPE_PIPELINE_LAYOUT: return "VkPipelineLayout";
        case VK_OBJECT_TYPE_SAMPLER: return "VkSampler";
        case VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT: return "VkDescriptorSetLayout";
        case VK_OBJECT_TYPE_DESCRIPTOR_POOL: return "VkDescriptorPool";
        case VK_OBJECT_TYPE_DESCRIPTOR_SET: return "VkDescriptorSet";
        case VK_OBJECT_TYPE_COMMAND_POOL: return "VkCommandPool";
        case VK_OBJECT_TYPE_SHADER_EXT: return "VkShaderEXT";
        default: return "object";
    }
}

VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
    // The text is made before the lock (the layer may call from any thread, often under its own locks, and the command description takes the diagnostics' ring).
    const bool error = (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0, warning = !error && (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) != 0;
    const std::string id = data && data->pMessageIdName ? data->pMessageIdName : "(no id)";
    const std::string key = std::string(error ? "error " : warning ? "warning " : "info ") + id;
    bool first = false;
    {
        std::lock_guard lock(g_validation_lock);
        if (error) ++g_validation.errors;
        else if (warning) ++g_validation.warnings;
        else ++g_validation.infos;
        u64& count = g_validation.ids[key];
        first = count++ == 0;
        if (!first) {
            if (const auto it = g_record_index.find(key); it != g_record_index.end()) {
                VkValidationRecord& r = g_validation.records[it->second];
                ++r.count;
                r.last_present = vk_diag_present_now();
            }
            return VK_FALSE;
        }
    }
    // The first message of an id: everything the report keeps of it.
    VkValidationRecord record;
    record.id = id;
    record.severity = error ? "error" : warning ? "warning" : "info";
    record.first_present = record.last_present = vk_diag_present_now();
    record.first_command = vk_diag_commands_noted();
    record.first_command_text = vk_diag_describe_command(record.first_command);
    record.first_message = data && data->pMessage ? data->pMessage : "(no text)";
    if (data) {
        for (u32 i = 0; i < data->objectCount; ++i) {
            const VkDebugUtilsObjectNameInfoEXT& o = data->pObjects[i];
            record.first_objects += std::format("{}{} 0x{:x}{}{}", i ? "; " : "", object_type_name(o.objectType), o.objectHandle, o.pObjectName ? " " : "", o.pObjectName ? o.pObjectName : "");
        }
        for (u32 i = 0; i < data->cmdBufLabelCount; ++i) record.first_labels += std::format("{}{}", i ? "; " : "", data->pCmdBufLabels[i].pLabelName ? data->pCmdBufLabels[i].pLabelName : "");
        for (u32 i = 0; i < data->queueLabelCount; ++i) record.first_labels += std::format("{}queue: {}", record.first_labels.empty() ? "" : "; ", data->pQueueLabels[i].pLabelName ? data->pQueueLabels[i].pLabelName : "");
    }
    record.first_thread = static_cast<u32>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
    std::lock_guard lock(g_validation_lock);
    if (error || warning) {
        // One text per distinct message id (VUID or the layer's own), with how often it came: a hundred draws that all miss the same state are one line, not twelve.
        std::vector<std::string>& list = error ? g_validation.first_errors : g_validation.first_warnings;
        if (list.size() < kFirstErrors) list.push_back(std::format("[{}] {}", id, record.first_message));
    }
    record.count = g_validation.ids.at(key);  // include repeats received while formatting the first message
    g_record_index[key] = g_validation.records.size();
    if (g_validation.records.size() <= 16) {  // the first message of each id also goes to the crash forensics file at once: a process that dies of the fault the layer was looking for keeps what it found
        std::string line = std::format("VALIDATION [{}] {} present {} after command #{}: {}\n", record.severity, record.id, record.first_present, record.first_command, record.first_message.substr(0, 400));
        std::replace(line.begin(), line.end() - 1, '\n', ' ');  // one line in the forensics file (the layer's text has several)
        crash_ring_append(line.c_str());
    }
    g_validation.records.push_back(std::move(record));
    return VK_FALSE;
}

// The settings of the validation layer, set through VK_EXT_layer_settings (no environment variables, no settings file: the run's own flags decide). A setting's values stay in these
// containers until vkCreateInstance returns.
class LayerSettings {
public:
    void boolean(const char* name, bool value) {
        bools_.push_back(value ? VK_TRUE : VK_FALSE);
        list_.push_back({kValidationLayer, name, VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &bools_.back()});
    }
    void strings(const char* name, std::initializer_list<const char*> values) {
        strings_.emplace_back(values);
        list_.push_back({kValidationLayer, name, VK_LAYER_SETTING_TYPE_STRING_EXT, static_cast<u32>(strings_.back().size()), strings_.back().data()});
    }
    VkLayerSettingsCreateInfoEXT info() const {
        VkLayerSettingsCreateInfoEXT i{VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT};
        i.settingCount = static_cast<u32>(list_.size());
        i.pSettings = list_.data();
        return i;
    }
    size_t count() const { return list_.size(); }

private:
    std::vector<VkLayerSettingEXT> list_;
    std::deque<VkBool32> bools_;
    std::deque<std::vector<const char*>> strings_;
};

// The settings of one validation mode. The layer's own presets (its manifest's "Standard", "Synchronization" and "GPU-Assisted") name the same sets; every setting is given, so that
// a settings file or environment variable on the machine cannot change a mode.
void validation_settings(LayerSettings& s, const std::string& mode) {
    const bool core = mode == "core", sync = mode == "sync", gpuav = mode == "gpu-av";
    // Every message reaches the callback (the counts by id are exact: the layer's default stops reporting an id after 10 times), and only the callback gets them (nothing on stdout,
    // which carries the run's JSON, and nothing to OutputDebugString).
    s.boolean("enable_message_limit", false);
    s.strings("debug_action", {"VK_DBG_LAYER_ACTION_CALLBACK"});
    s.strings("report_flags", {"error", "warn", "info"});
    s.boolean("validate_core", core);
    if (core) {
        s.boolean("check_image_layout", true);
        s.boolean("check_command_buffer", true);
        s.boolean("check_object_in_use", true);
        s.boolean("check_query", true);
        s.boolean("check_shaders", true);
        s.boolean("check_shaders_caching", true);
    }
    s.boolean("validate_sync", sync);
    if (sync) {
        s.boolean("syncval_submit_time_validation", true);
        s.boolean("syncval_shader_accesses_heuristic", false);
    }
    s.boolean("stateless_param", core);
    s.boolean("object_lifetime", core);
    s.boolean("thread_safety", core || sync);
    s.boolean("unique_handles", core || sync);
    s.boolean("legacy_detection", false);
    s.boolean("validate_best_practices", false);
    s.boolean("gpuav_enable", gpuav);
    if (gpuav) {
        s.boolean("gpuav_shader_instrumentation", true);
        s.boolean("gpuav_descriptor_checks", true);
        s.boolean("gpuav_post_process_descriptor_indexing", true);
        s.boolean("gpuav_buffer_address_oob", true);
        s.boolean("gpuav_shader_sanitizer", true);
        s.boolean("gpuav_shared_memory_data_race", true);
        s.boolean("gpuav_buffers_validation", true);
        s.boolean("gpuav_vertex_attribute_fetch_oob", true);
        // Safe mode: the layer prevents an invalid buffer-address or descriptor access (a read gives 0, a write is skipped) and reports it, so a wild access is a message and not a
        // device loss that takes the process, and the messages that were still to come, with it (the first gpu-av run of D1 lost the device at present 954 before any message arrived).
        s.boolean("gpuav_safe_mode", true);
    }
}

// What a candidate device lacks, in words.
struct Requirements {
    std::vector<std::string> missing;
    void need(bool have, const char* name) {
        if (!have) missing.emplace_back(name);
    }
};

struct FeatureChain {
    VkPhysicalDeviceFeatures2 core{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceShaderObjectFeaturesEXT shader_object{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT};
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT eds3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT};
    VkPhysicalDeviceExtendedDynamicState2FeaturesEXT eds2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT};
    VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT vertex_input{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT};
    VkPhysicalDeviceCustomBorderColorFeaturesEXT border{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    VkPhysicalDeviceDepthClipControlFeaturesEXT clip_control{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT};
    VkPhysicalDeviceDepthClipEnableFeaturesEXT clip_enable{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT};
    VkPhysicalDeviceProvokingVertexFeaturesEXT provoking{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT};
    VkPhysicalDeviceMaintenance5FeaturesKHR maintenance5{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR};
    VkPhysicalDeviceRobustness2FeaturesEXT robustness2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT};
    VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR maximal{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR};
    FeatureChain() {
        // each struct points at the next one; the chain starts at `core`
        core.pNext = &v11;
        v11.pNext = &v12;
        v12.pNext = &v13;
        v13.pNext = &shader_object;
        shader_object.pNext = &eds3;
        eds3.pNext = &eds2;
        eds2.pNext = &vertex_input;
        vertex_input.pNext = &border;
        border.pNext = &clip_control;
        clip_control.pNext = &clip_enable;
        clip_enable.pNext = &provoking;
        provoking.pNext = &maintenance5;
        maintenance5.pNext = &robustness2;
        robustness2.pNext = &maximal;
    }
    FeatureChain(const FeatureChain&) = delete;
    FeatureChain& operator=(const FeatureChain&) = delete;
};

constexpr const char* kDeviceExtensions[] = {
    VK_EXT_SHADER_OBJECT_EXTENSION_NAME,          VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME, VK_EXT_EXTENDED_DYNAMIC_STATE_2_EXTENSION_NAME, VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME,
    VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME,
    VK_EXT_DEPTH_CLIP_CONTROL_EXTENSION_NAME,     VK_EXT_DEPTH_CLIP_ENABLE_EXTENSION_NAME,        VK_EXT_PROVOKING_VERTEX_EXTENSION_NAME,      VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME,
    VK_KHR_MAINTENANCE_5_EXTENSION_NAME,      VK_EXT_ROBUSTNESS_2_EXTENSION_NAME,            VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME,
};

std::set<std::string> device_extensions(VkPhysicalDevice physical) {
    u32 count = 0;
    vk_check(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr), "vkEnumerateDeviceExtensionProperties");
    std::vector<VkExtensionProperties> available(count);
    if (count) vk_check(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, available.data()), "vkEnumerateDeviceExtensionProperties");
    std::set<std::string> names;
    for (u32 i = 0; i < count; ++i) names.insert(available[i].extensionName);
    return names;
}

// Checks one physical device against everything required, naming what is missing.
Requirements check_device(VkPhysicalDevice physical, FeatureChain& f) {
    Requirements r;
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(physical, &properties);
    r.need(properties.apiVersion >= VK_API_VERSION_1_3, "Vulkan 1.3 on the device");
    const auto names = device_extensions(physical);
    for (const char* name : kDeviceExtensions) r.need(names.contains(name), name);
    vkGetPhysicalDeviceFeatures2(physical, &f.core);
    const VkPhysicalDeviceFeatures& c = f.core.features;
    r.need(c.textureCompressionBC, "feature textureCompressionBC");
    r.need(c.samplerAnisotropy, "feature samplerAnisotropy");
    r.need(f.v11.shaderDrawParameters, "feature shaderDrawParameters");
    r.need(f.v12.samplerMirrorClampToEdge, "feature samplerMirrorClampToEdge");
    r.need(f.v12.samplerFilterMinmax, "feature samplerFilterMinmax");
    r.need(c.occlusionQueryPrecise, "feature occlusionQueryPrecise (samples-passed counter)");
    const auto& limits = properties.limits;
    r.need(limits.maxComputeWorkGroupInvocations >= 256, "256 invocations per compute workgroup");
    r.need(c.independentBlend, "feature independentBlend");
    r.need(c.depthClamp, "feature depthClamp");
    r.need(c.depthBiasClamp, "feature depthBiasClamp");
    r.need(c.fillModeNonSolid, "feature fillModeNonSolid");
    r.need(c.geometryShader, "feature geometryShader");
    r.need(c.tessellationShader, "feature tessellationShader");
    r.need(c.imageCubeArray, "feature imageCubeArray");
    r.need(c.shaderStorageImageReadWithoutFormat, "feature shaderStorageImageReadWithoutFormat");
    r.need(c.shaderStorageImageWriteWithoutFormat, "feature shaderStorageImageWriteWithoutFormat");
    r.need(c.fragmentStoresAndAtomics, "feature fragmentStoresAndAtomics");
    r.need(c.vertexPipelineStoresAndAtomics, "feature vertexPipelineStoresAndAtomics");
    r.need(c.logicOp, "feature logicOp");
    r.need(c.dualSrcBlend, "feature dualSrcBlend");
    r.need(c.multiViewport, "feature multiViewport");
    r.need(c.shaderClipDistance, "feature shaderClipDistance");
    r.need(c.shaderCullDistance, "feature shaderCullDistance");
    r.need(c.sampleRateShading, "feature sampleRateShading");
    r.need(c.shaderInt64, "feature shaderInt64");
    r.need(c.wideLines, "feature wideLines");
    r.need(f.v12.timelineSemaphore, "feature timelineSemaphore");
    r.need(f.v12.bufferDeviceAddress, "feature bufferDeviceAddress");
    r.need(f.v12.descriptorIndexing, "feature descriptorIndexing");
    r.need(f.v12.runtimeDescriptorArray, "feature runtimeDescriptorArray");
    r.need(f.v12.descriptorBindingPartiallyBound, "feature descriptorBindingPartiallyBound");
    r.need(f.v12.descriptorBindingUpdateUnusedWhilePending, "feature descriptorBindingUpdateUnusedWhilePending (the global descriptor arrays are rewritten while other work runs)");
    r.need(f.v12.descriptorBindingSampledImageUpdateAfterBind, "feature descriptorBindingSampledImageUpdateAfterBind");
    r.need(f.v12.descriptorBindingStorageImageUpdateAfterBind, "feature descriptorBindingStorageImageUpdateAfterBind");
    r.need(f.v12.shaderSampledImageArrayNonUniformIndexing, "feature shaderSampledImageArrayNonUniformIndexing");
    r.need(f.v12.shaderStorageImageArrayNonUniformIndexing, "feature shaderStorageImageArrayNonUniformIndexing");
    r.need(f.v12.storageBuffer8BitAccess, "feature storageBuffer8BitAccess");
    r.need(f.v13.dynamicRendering, "feature dynamicRendering");
    r.need(f.v13.synchronization2, "feature synchronization2");
    r.need(f.shader_object.shaderObject, "feature shaderObject");
    r.need(f.eds3.extendedDynamicState3PolygonMode && f.eds3.extendedDynamicState3ColorBlendEnable && f.eds3.extendedDynamicState3ColorBlendEquation &&
               f.eds3.extendedDynamicState3ColorWriteMask && f.eds3.extendedDynamicState3DepthClipEnable && f.eds3.extendedDynamicState3ProvokingVertexMode &&
               f.eds3.extendedDynamicState3RasterizationSamples && f.eds3.extendedDynamicState3SampleMask && f.eds3.extendedDynamicState3AlphaToCoverageEnable &&
               f.eds3.extendedDynamicState3LogicOpEnable && f.eds3.extendedDynamicState3DepthClampEnable,
           "features extendedDynamicState3 (polygon mode, blend, write mask, depth clip and clamp, provoking vertex, samples, sample mask, alpha to coverage, logic op)");
    r.need(f.eds2.extendedDynamicState2LogicOp && f.eds2.extendedDynamicState2PatchControlPoints, "features extendedDynamicState2LogicOp and extendedDynamicState2PatchControlPoints");
    r.need(f.vertex_input.vertexInputDynamicState, "feature vertexInputDynamicState");
    r.need(f.border.customBorderColors && f.border.customBorderColorWithoutFormat, "features customBorderColors and customBorderColorWithoutFormat");
    r.need(f.clip_control.depthClipControl, "feature depthClipControl");
    r.need(f.clip_enable.depthClipEnable, "feature depthClipEnable");
    r.need(f.provoking.provokingVertexLast, "feature provokingVertexLast");
    r.need(f.maintenance5.maintenance5, "feature maintenance5");
    // 816 of the game's compute stages (every one with a warp operation in divergent code) need the lanes that diverged at a branch to be one subgroup again at its merge, as
    // Maxwell's reconvergence stack makes them (shader_translate.h, "Which lanes are active"): SPV_KHR_maximal_reconvergence, so the device must have it.
    r.need(f.maximal.shaderMaximalReconvergence, "feature shaderMaximalReconvergence (VK_KHR_shader_maximal_reconvergence: the lanes of a warp reconverge at a merge, 816 compute stages need it)");
    // Maxwell reads 0 from a constant bank that is not bound and from an offset past a bank's end: robustBufferAccess2 and nullDescriptor give the same on a uniform buffer.
    r.need(f.robustness2.robustBufferAccess2, "feature robustBufferAccess2 (VK_EXT_robustness2)");
    r.need(f.robustness2.nullDescriptor, "feature nullDescriptor (VK_EXT_robustness2)");
    r.need(c.robustBufferAccess, "feature robustBufferAccess");
    r.need(f.v12.scalarBlockLayout, "feature scalarBlockLayout (constant banks are 64 KiB blocks of 32-bit words)");
    // The translator's modules ask for Maxwell's signed zeros, infinities and NaNs with the SignedZeroInfNanPreserve execution mode. Denormals: Maxwell's .FTZ is written
    // out in the modules (this device offers neither the flush nor the preserve mode for 32-bit floats, and what its arithmetic does with a denormal is its own).
    VkPhysicalDeviceVulkan11Properties p11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
    VkPhysicalDeviceVulkan12Properties p12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &p11;
    p11.pNext = &p12;
    p12.pNext = &p13;
    vkGetPhysicalDeviceProperties2(physical, &p2);
    r.need(p12.shaderSignedZeroInfNanPreserveFloat32, "shaderSignedZeroInfNanPreserveFloat32 (Maxwell's signed zeros, infinities and NaNs)");
    // Maxwell's warp is 32 lanes and the translated shaders use the subgroup operations for SHFL, VOTE, FSWZADD and the lane masks: vote, ballot and shuffle in the compute and
    // fragment stages, and a subgroup size of 32 (the device's own, or one a compute shader can require with subgroupSizeControl).
    const VkSubgroupFeatureFlags needed_operations = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    r.need((p11.subgroupSupportedOperations & needed_operations) == needed_operations, "subgroup operations basic, vote, arithmetic, ballot and shuffle");
    r.need((p11.subgroupSupportedStages & (VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT)) == (VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT), "subgroup operations in the compute and fragment stages");
    r.need(f.v13.subgroupSizeControl && p13.minSubgroupSize <= 32 && p13.maxSubgroupSize >= 32, "subgroup size control with a subgroup size of 32");
    r.need(p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT, "compute shaders with a required subgroup size");
    r.need(p13.maxComputeWorkgroupSubgroups >= 8, "eight subgroups of 32 per compute workgroup");
    r.need(c.shaderImageGatherExtended, "feature shaderImageGatherExtended");
    r.need(c.shaderSampledImageArrayDynamicIndexing && c.shaderStorageImageArrayDynamicIndexing, "features shaderSampledImageArrayDynamicIndexing and shaderStorageImageArrayDynamicIndexing");
    // The global descriptor set (shader_create.cpp): six arrays of sampled images and five of storage images, one sampler array, one storage buffer, all update-after-bind and visible to every
    // stage. An image is registered in the texture pool, so an image id is a texture id and the storage arrays have the sampled arrays' size (shader_translate.h, M4g).
    {
        const u64 sampled = 6ull * kSampledArrayCount, storage = 5ull * kStorageArrayCount, samplers = kSamplerArrayCount;
        const bool fits = p12.maxPerStageDescriptorUpdateAfterBindSampledImages >= sampled && p12.maxDescriptorSetUpdateAfterBindSampledImages >= sampled &&
                          p12.maxPerStageDescriptorUpdateAfterBindStorageImages >= storage && p12.maxDescriptorSetUpdateAfterBindStorageImages >= storage &&
                          p12.maxPerStageDescriptorUpdateAfterBindSamplers >= samplers && p12.maxDescriptorSetUpdateAfterBindSamplers >= samplers &&
                          p12.maxPerStageUpdateAfterBindResources >= sampled + storage + samplers + 1;
        const std::string text = std::format(
            "descriptor limits for the global arrays with update-after-bind: {} sampled images, {} storage images, {} samplers, {} resources per stage (the device offers per stage {}, {}, {}, {} resources; per set {}, {}, {})", sampled, storage,
            samplers, sampled + storage + samplers + 1, p12.maxPerStageDescriptorUpdateAfterBindSampledImages, p12.maxPerStageDescriptorUpdateAfterBindStorageImages, p12.maxPerStageDescriptorUpdateAfterBindSamplers,
            p12.maxPerStageUpdateAfterBindResources, p12.maxDescriptorSetUpdateAfterBindSampledImages, p12.maxDescriptorSetUpdateAfterBindStorageImages, p12.maxDescriptorSetUpdateAfterBindSamplers);
        r.need(fits, text.c_str());
    }
    g_denorm_flush_f32 = p12.shaderDenormFlushToZeroFloat32 != VK_FALSE;
    g_denorm_preserve_f32 = p12.shaderDenormPreserveFloat32 != VK_FALSE;
    return r;
}

std::string join(const std::vector<std::string>& items) {
    std::string out;
    for (const std::string& s : items) out += (out.empty() ? "" : ", ") + s;
    return out;
}

std::string driver_text(const VkPhysicalDeviceProperties& p) {
    const u32 v = p.driverVersion;
    if (p.vendorID == 0x10DE) return std::format("{}.{}.{}.{}", (v >> 22) & 0x3FF, (v >> 14) & 0xFF, (v >> 6) & 0xFF, v & 0x3F);  // NVIDIA's packing
    return std::format("{}.{}.{}", VK_API_VERSION_MAJOR(v), VK_API_VERSION_MINOR(v), VK_API_VERSION_PATCH(v));
}

}  // namespace

VkContext& vk() { return g_context; }
std::string vk_driver_key() {
    const VkPhysicalDeviceProperties& p = g_context.properties;
    std::string uuid;
    for (const u8 b : p.pipelineCacheUUID) uuid += std::format("{:02x}", b);
    return std::format("{} (0x{:04x}:0x{:04x}), driver {}, pipeline cache {}", p.deviceName, p.vendorID, p.deviceID, driver_text(p), uuid);
}
bool vk_ready() { return g_ready.load(std::memory_order_acquire); }

void vk_init(const NvnOptions& options) {
    if (vk_ready()) return;
    VkContext& v = g_context;
    v.validation = options.vk_validation;
    const fs::path sdk = v.validation ? environment_path("VULKAN_SDK") : fs::path{};
    if (!sdk.empty() && environment_path("VK_ADD_LAYER_PATH").empty()) {
        // The SDK registers its layers with the loader; the path is the fallback when it does not (before the loader starts).
#ifdef _WIN32
        _wputenv_s(L"VK_ADD_LAYER_PATH", (sdk / "Bin").c_str());
#else
        setenv("VK_ADD_LAYER_PATH", (sdk / "lib").c_str(), 1);
#endif
    }
    if (volkInitialize() != VK_SUCCESS) fail("Vulkan: the Vulkan loader (vulkan-1.dll) was not found; install a GPU driver with Vulkan 1.3 support");
    if (volkGetInstanceVersion() < VK_API_VERSION_1_3)
        fail("Vulkan: the loader supports Vulkan {}.{} only; 1.3 is required", VK_API_VERSION_MAJOR(volkGetInstanceVersion()), VK_API_VERSION_MINOR(volkGetInstanceVersion()));

    std::vector<const char*> layers, instance_extensions;
    if (v.validation) {
        u32 count = 0;
        vk_check(vkEnumerateInstanceLayerProperties(&count, nullptr), "vkEnumerateInstanceLayerProperties");
        std::vector<VkLayerProperties> available(count);
        vk_check(vkEnumerateInstanceLayerProperties(&count, available.data()), "vkEnumerateInstanceLayerProperties");
        const bool found = std::any_of(available.begin(), available.end(), [](const VkLayerProperties& l) { return std::strcmp(l.layerName, kValidationLayer) == 0; });
        if (!found) fail("Vulkan: --vk-validation needs {} (the Vulkan SDK ships it; VULKAN_SDK is {})", kValidationLayer, sdk.empty() ? "not set" : display(sdk));
        layers.push_back(kValidationLayer);
        instance_extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        // The layer's settings go in through VK_EXT_layer_settings, which the layer itself provides: the instance extensions of the layer, not of the loader, say whether it is there.
        u32 layer_extension_count = 0;
        vk_check(vkEnumerateInstanceExtensionProperties(kValidationLayer, &layer_extension_count, nullptr), "vkEnumerateInstanceExtensionProperties");
        std::vector<VkExtensionProperties> layer_extensions(layer_extension_count);
        vk_check(vkEnumerateInstanceExtensionProperties(kValidationLayer, &layer_extension_count, layer_extensions.data()), "vkEnumerateInstanceExtensionProperties");
        const bool has_settings = std::any_of(layer_extensions.begin(), layer_extensions.end(), [](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, VK_EXT_LAYER_SETTINGS_EXTENSION_NAME) == 0; });
        if (!has_settings) fail("Vulkan: {} does not offer {}: the validation modes (--vk-validation core|sync|gpu-av) cannot be set; update the Vulkan SDK (1.3.272 or newer)", kValidationLayer, VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
        instance_extensions.push_back(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
    }
    const std::string validation_mode = options.vk_validation_mode.empty() ? "core" : options.vk_validation_mode;
    if (v.validation && validation_mode != "core" && validation_mode != "sync" && validation_mode != "gpu-av") fail("Vulkan: unknown validation mode '{}': use core, sync or gpu-av", validation_mode);
    v.validation_mode = v.validation ? validation_mode : std::string();
    LayerSettings layer_settings;
    if (v.validation) validation_settings(layer_settings, validation_mode);
    VkLayerSettingsCreateInfoEXT layer_settings_info = layer_settings.info();
    for (const std::string& name : options.instance_extensions)  // the window's surface (ttyd); the strings are the options' own and outlive the call
        if (std::find_if(instance_extensions.begin(), instance_extensions.end(), [&](const char* have) { return name == have; }) == instance_extensions.end()) instance_extensions.push_back(name.c_str());
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "ttyd";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instance_info.pApplicationInfo = &app;
    instance_info.enabledLayerCount = static_cast<u32>(layers.size());
    instance_info.ppEnabledLayerNames = layers.data();
    instance_info.enabledExtensionCount = static_cast<u32>(instance_extensions.size());
    instance_info.ppEnabledExtensionNames = instance_extensions.data();
    if (v.validation) instance_info.pNext = &layer_settings_info;
    if (const VkResult r = vkCreateInstance(&instance_info, nullptr, &v.instance); r != VK_SUCCESS) fail("Vulkan: vkCreateInstance failed ({})", static_cast<int>(r));
    volkLoadInstance(v.instance);
    if (v.validation) {
        VkDebugUtilsMessengerCreateInfoEXT messenger{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        messenger.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT;
        messenger.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        messenger.pfnUserCallback = debug_callback;
        vk_check(vkCreateDebugUtilsMessengerEXT(v.instance, &messenger, nullptr, &v.messenger), "vkCreateDebugUtilsMessengerEXT");
    }

    // The discrete GPU that has everything; failing that, the first discrete one's list of what is missing (or any device's).
    u32 device_count = 0;
    vk_check(vkEnumeratePhysicalDevices(v.instance, &device_count, nullptr), "vkEnumeratePhysicalDevices");
    std::vector<VkPhysicalDevice> devices(device_count);
    if (!device_count) fail("Vulkan: no Vulkan device was found");
    vk_check(vkEnumeratePhysicalDevices(v.instance, &device_count, devices.data()), "vkEnumeratePhysicalDevices");
    devices.resize(device_count);
    auto chain = std::make_unique<FeatureChain>();
    std::vector<std::pair<std::string, Requirements>> reports;
    VkPhysicalDevice chosen = VK_NULL_HANDLE;
    for (const int pass : {0, 1}) {  // discrete devices first, then the rest
        for (VkPhysicalDevice d : devices) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(d, &p);
            if ((p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) != (pass == 0)) continue;
            Requirements r = check_device(d, *chain);
            if (r.missing.empty()) {
                chosen = d;
                break;
            }
            reports.emplace_back(p.deviceName, std::move(r));
        }
        if (chosen) break;
    }
    if (!chosen) {
        std::string text;
        bool shader_object_missing = false;
        for (const auto& [name, r] : reports) {
            text += std::format("{}{}: {}", text.empty() ? "" : "; ", name, join(r.missing));
            for (const std::string& m : r.missing) shader_object_missing |= m.find("shaderObject") != std::string::npos || m.find(VK_EXT_SHADER_OBJECT_EXTENSION_NAME) != std::string::npos;
        }
        fail("Vulkan: no device has everything the renderer needs. Missing: {}{}", text,
             shader_object_missing ? ". VK_EXT_shader_object is missing: install the Khronos shader-object layer (VK_LAYER_KHRONOS_shader_object, in the Vulkan SDK) as the fallback" : "");
    }
    v.physical = chosen;
    check_device(chosen, *chain);  // the feature structs hold this device's answers
    vkGetPhysicalDeviceProperties(chosen, &v.properties);
    vkGetPhysicalDeviceMemoryProperties(chosen, &v.memory);
    {
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT host{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &host;
        vkGetPhysicalDeviceProperties2(chosen, &p2);
        v.host_pointer_alignment = host.minImportedHostPointerAlignment;
        VkPhysicalDeviceShaderObjectPropertiesEXT object{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 q2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        q2.pNext = &object;
        vkGetPhysicalDeviceProperties2(chosen, &q2);
        std::memcpy(v.shader_binary_uuid, object.shaderBinaryUUID, VK_UUID_SIZE);
        v.shader_binary_version = object.shaderBinaryVersion;
    }
    g_device_name = v.properties.deviceName;
    g_driver_text = driver_text(v.properties);
    g_api_version = v.properties.apiVersion;

    // Both graphics and compute imply transfer support, even without the transfer bit.
    u32 family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(chosen, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(chosen, &family_count, families.data());
    bool family_found = false;
    for (u32 i = 0; i < family_count && !family_found; ++i) {
        const VkQueueFlags need = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        if ((families[i].queueFlags & need) == need) {
            v.queue_family = i;
            family_found = true;
        }
    }
    if (!family_found) fail("Vulkan: {} has no queue family with graphics and compute", g_device_name);
    const auto names = device_extensions(chosen);
    const bool memory_budget = names.contains(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    const float priorities[2] = {1.0f, 1.0f};
    VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue_info.queueFamilyIndex = v.queue_family;
    queue_info.queueCount = options.present && families[v.queue_family].queueCount >= 2 ? 2 : 1;  // play: a second queue for the display thread, when the family has one
    queue_info.pQueuePriorities = priorities;

    // Everything the device supports of the required structs is enabled. Buffer robustness is on for the constant banks (robustBufferAccess2 needs
    // robustBufferAccess). Image robustness (robustImageAccess2 and robustImageAccess: an access outside an image or through a null descriptor reads zero and writes nothing) is on
    // when the device offers it: a bad texture or image index is then a wrong picture and not a device loss. `run --robust-images off` turns it off to measure its cost.
    chain->core.features.robustBufferAccess = VK_TRUE;
    chain->robustness2.robustBufferAccess2 = VK_TRUE;
    chain->robustness2.nullDescriptor = VK_TRUE;
    // the captures' measurements (vk_gpu_timing.h): all optional, enabled with the rest of the structs when offered
    v.timestamp_bits = families[v.queue_family].timestampValidBits;
    v.timestamp_period = v.properties.limits.timestampPeriod;
    v.host_query_reset = chain->v12.hostQueryReset != VK_FALSE;
    v.indirect_first_instance = chain->core.features.drawIndirectFirstInstance;
    v.indirect_count = chain->core.features.multiDrawIndirect && chain->v12.drawIndirectCount;
    v.large_points = chain->core.features.largePoints;
    v.non_solid_fill = chain->core.features.fillModeNonSolid;
    v.pipeline_statistics = chain->core.features.pipelineStatisticsQuery != VK_FALSE;
    v.robust_images = options.robust_images && chain->robustness2.robustImageAccess2 != VK_FALSE;
    chain->robustness2.robustImageAccess2 = v.robust_images ? VK_TRUE : VK_FALSE;
    chain->v13.robustImageAccess = options.robust_images && chain->v13.robustImageAccess != VK_FALSE ? VK_TRUE : VK_FALSE;
    // Maximal reconvergence is required (check_device); subgroup uniform control flow is optional: asked of the device on its own, enabled when it says yes.
    v.maximal_reconvergence = chain->maximal.shaderMaximalReconvergence != VK_FALSE;
    VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR uniform_flow{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR};
    VkPhysicalDeviceFaultFeaturesEXT fault{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT};
    VkPhysicalDeviceMaintenance7FeaturesKHR maintenance7{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR};
    VkPhysicalDeviceIndexTypeUint8FeaturesKHR byte_indices{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_KHR};
    VkPhysicalDeviceVertexAttributeDivisorFeaturesKHR divisors{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_KHR};
    VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT list_restart{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT};
    VkPhysicalDevicePrimitiveRestartIndexFeaturesEXT restart_index{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_RESTART_INDEX_FEATURES_EXT};
    VkPhysicalDeviceBlendOperationAdvancedFeaturesEXT blend{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BLEND_OPERATION_ADVANCED_FEATURES_EXT};
    std::vector<const char*> extensions(std::begin(kDeviceExtensions), std::end(kDeviceExtensions));
    VkPhysicalDeviceDiagnosticsConfigFeaturesNV diag_features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DIAGNOSTICS_CONFIG_FEATURES_NV};
    VkDeviceDiagnosticsConfigCreateInfoNV diag_config{VK_STRUCTURE_TYPE_DEVICE_DIAGNOSTICS_CONFIG_CREATE_INFO_NV};
    {
        const bool has_uniform = names.contains(VK_KHR_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_EXTENSION_NAME);
        if (has_uniform) {
            VkPhysicalDeviceFeatures2 ask{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            ask.pNext = &uniform_flow;
            vkGetPhysicalDeviceFeatures2(chosen, &ask);
        }
        v.subgroup_uniform_control_flow = has_uniform && uniform_flow.shaderSubgroupUniformControlFlow;
        uniform_flow.pNext = nullptr;
        // The diagnostic extensions (vk_diag.h): the checkpoints need no feature; the fault report asks for its feature on its own.
        v.checkpoints = names.contains(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
        // The breadcrumbs (vk_diag.cpp) cost about a tenth of the frame time unpaced (two marker writes per command: 1.58 against 1.76 ms median at the title screen), so they are
        // on where a hang cannot be run again: play, through the window. A headless run that hangs is rerun with --gpu-sync instead.
        v.buffer_marker = (options.present || options.breadcrumbs) && names.contains(VK_AMD_BUFFER_MARKER_EXTENSION_NAME);  // run --breadcrumbs turns them on in a headless run too
        if (names.contains(VK_EXT_DEVICE_FAULT_EXTENSION_NAME)) {
            VkPhysicalDeviceFeatures2 ask{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            ask.pNext = &fault;
            vkGetPhysicalDeviceFeatures2(chosen, &ask);
            v.device_fault = fault.deviceFault != VK_FALSE;
            fault.pNext = nullptr;
            fault.deviceFaultVendorBinary = VK_FALSE;
        }
        void** tail = &chain->maximal.pNext;
        // Keep optional draw capabilities tied to the features enabled on this device.
        auto optional = [&](const char* extension, auto& feature) {
            if (!names.contains(extension)) return;
            VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &feature};
            vkGetPhysicalDeviceFeatures2(chosen, &query);
            extensions.push_back(extension);
            *tail = &feature;
            tail = &feature.pNext;
        };
        optional(names.contains(VK_KHR_INDEX_TYPE_UINT8_EXTENSION_NAME) ? VK_KHR_INDEX_TYPE_UINT8_EXTENSION_NAME : VK_EXT_INDEX_TYPE_UINT8_EXTENSION_NAME, byte_indices);
        optional(VK_EXT_PRIMITIVE_TOPOLOGY_LIST_RESTART_EXTENSION_NAME, list_restart);
        optional(VK_EXT_PRIMITIVE_RESTART_INDEX_EXTENSION_NAME, restart_index);
        optional(VK_KHR_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME, divisors);
        optional(VK_EXT_BLEND_OPERATION_ADVANCED_EXTENSION_NAME, blend);
        if (blend.advancedBlendCoherentOperations && chain->eds3.extendedDynamicState3ColorBlendAdvanced) {
            v.advanced_blend.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BLEND_OPERATION_ADVANCED_PROPERTIES_EXT;
            VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &v.advanced_blend};
            vkGetPhysicalDeviceProperties2(chosen, &properties);
        }
        v.index_uint8 = byte_indices.indexTypeUint8;
        v.restart_index = restart_index.primitiveRestartIndex;
        v.list_restart = list_restart.primitiveTopologyListRestart;
        v.patch_restart = list_restart.primitiveTopologyPatchListRestart;
        if (divisors.vertexAttributeInstanceRateDivisor) {
            VkPhysicalDeviceVertexAttributeDivisorPropertiesKHR limits{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_KHR};
            VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &limits};
            vkGetPhysicalDeviceProperties2(chosen, &properties);
            v.max_vertex_divisor = limits.maxVertexAttribDivisor;
            v.divisor_first_instance = limits.supportsNonZeroFirstInstance;
        }
        if (names.contains(VK_KHR_MAINTENANCE_7_EXTENSION_NAME)) {
            VkPhysicalDeviceMaintenance7PropertiesKHR props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_PROPERTIES_KHR};
            VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &props};
            vkGetPhysicalDeviceProperties2(chosen, &properties);
            VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &maintenance7};
            vkGetPhysicalDeviceFeatures2(chosen, &features);
            if (maintenance7.maintenance7 && props.separateDepthStencilAttachmentAccess) {
                v.separate_depth_stencil_access = true;
                *tail = &maintenance7;
                tail = &maintenance7.pNext;
            }
        }
        if (v.subgroup_uniform_control_flow) {
            *tail = &uniform_flow;
            tail = &uniform_flow.pNext;
        }
        if (v.device_fault) {
            *tail = &fault;
            tail = &fault.pNext;
        }
        // run --nv-diagnostics (an evaluation): the driver's own crash tracking switches, which NVIDIA's Aftermath library reads. Without that library the only observable effect is
        // what vkGetQueueCheckpointData*NV returns after a hang; the report says whether the device took them.
        if (options.nv_diagnostics && names.contains(VK_NV_DEVICE_DIAGNOSTICS_CONFIG_EXTENSION_NAME)) {
            diag_features.diagnosticsConfig = VK_TRUE;
            diag_config.flags = VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_SHADER_DEBUG_INFO_BIT_NV | VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_RESOURCE_TRACKING_BIT_NV |
                                VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_AUTOMATIC_CHECKPOINTS_BIT_NV | VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_SHADER_ERROR_REPORTING_BIT_NV;
            *tail = &diag_features;
            tail = &diag_features.pNext;
            *tail = &diag_config;
            v.nv_diagnostics = true;
        }
    }
    VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    device_info.pNext = &chain->core;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    {
        // VK_EXT_memory_budget, when the driver has it: the heap usage VMA then reports is the process's own, which is what the run's VRAM budget measures.
        if (memory_budget) extensions.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        const auto& dynamic = chain->eds3;
        v.viewport_swizzle = dynamic.extendedDynamicState3ViewportSwizzle && names.contains(VK_NV_VIEWPORT_SWIZZLE_EXTENSION_NAME);
        if (v.viewport_swizzle) extensions.push_back(VK_NV_VIEWPORT_SWIZZLE_EXTENSION_NAME);
        v.mixed_samples = dynamic.extendedDynamicState3CoverageModulationMode && dynamic.extendedDynamicState3CoverageModulationTable &&
                          dynamic.extendedDynamicState3CoverageModulationTableEnable && names.contains(VK_NV_FRAMEBUFFER_MIXED_SAMPLES_EXTENSION_NAME);
        if (v.mixed_samples) extensions.push_back(VK_NV_FRAMEBUFFER_MIXED_SAMPLES_EXTENSION_NAME);
        v.coverage_to_color = dynamic.extendedDynamicState3CoverageToColorEnable && dynamic.extendedDynamicState3CoverageToColorLocation &&
                              names.contains(VK_NV_FRAGMENT_COVERAGE_TO_COLOR_EXTENSION_NAME);
        if (v.coverage_to_color) extensions.push_back(VK_NV_FRAGMENT_COVERAGE_TO_COLOR_EXTENSION_NAME);
        if (dynamic.extendedDynamicState3SampleLocationsEnable && names.contains(VK_EXT_SAMPLE_LOCATIONS_EXTENSION_NAME)) {
            v.sample_locations.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLE_LOCATIONS_PROPERTIES_EXT;
            VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &v.sample_locations};
            vkGetPhysicalDeviceProperties2(chosen, &props);
            // Without variable locations Vulkan requires a matching table
            // at render-pass creation. This renderer uses dynamic rendering.
            if (!v.sample_locations.variableSampleLocations) v.sample_locations.sampleLocationSampleCounts = 0;
            if (v.sample_locations.sampleLocationSampleCounts) {
                extensions.push_back(VK_EXT_SAMPLE_LOCATIONS_EXTENSION_NAME);
                for (u32 i = 0; i < 5; ++i) {
                    if (!(v.sample_locations.sampleLocationSampleCounts & (1u << i))) continue;
                    VkMultisamplePropertiesEXT grid{VK_STRUCTURE_TYPE_MULTISAMPLE_PROPERTIES_EXT};
                    vkGetPhysicalDeviceMultisamplePropertiesEXT(chosen, static_cast<VkSampleCountFlagBits>(1u << i), &grid);
                    v.sample_grids[i] = grid.maxSampleLocationGridSize;
                }
            }
        }
        if (names.contains(VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME)) extensions.push_back(VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME);
        // A raw D32 transfer must preserve floating-point texels, including
        // values outside the normalized range. See also SDK 0x46f270.
        v.unrestricted_depth = names.contains(VK_EXT_DEPTH_RANGE_UNRESTRICTED_EXTENSION_NAME);
        if (v.unrestricted_depth) extensions.push_back(VK_EXT_DEPTH_RANGE_UNRESTRICTED_EXTENSION_NAME);
        if (names.contains(VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME)) extensions.push_back(VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
        else if (names.contains(VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME)) extensions.push_back(VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
        if (v.subgroup_uniform_control_flow) extensions.push_back(VK_KHR_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_EXTENSION_NAME);
        if (v.checkpoints) extensions.push_back(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
        if (v.buffer_marker) extensions.push_back(VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
        if (v.device_fault) extensions.push_back(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
        if (v.separate_depth_stencil_access) extensions.push_back(VK_KHR_MAINTENANCE_7_EXTENSION_NAME);
        if (v.nv_diagnostics) extensions.push_back(VK_NV_DEVICE_DIAGNOSTICS_CONFIG_EXTENSION_NAME);
        if (options.present) {
            if (!names.contains(VK_KHR_SWAPCHAIN_EXTENSION_NAME)) fail("Vulkan: {} has no {}: the window cannot be presented to", g_device_name, VK_KHR_SWAPCHAIN_EXTENSION_NAME);
            extensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
            v.present_enabled = true;
        }
    }
    device_info.enabledExtensionCount = static_cast<u32>(extensions.size());
    device_info.ppEnabledExtensionNames = extensions.data();
    vk_check(vkCreateDevice(chosen, &device_info, nullptr, &v.device), "vkCreateDevice");
    volkLoadDevice(v.device);
    if (names.contains(VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME)) v.calibrated_timestamps = vkGetCalibratedTimestampsKHR;
    else if (names.contains(VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME)) v.calibrated_timestamps = vkGetCalibratedTimestampsEXT;
    vkGetDeviceQueue(v.device, v.queue_family, 0, &v.queue);
    if (v.present_enabled) {
        if (queue_info.queueCount >= 2) vkGetDeviceQueue(v.device, v.queue_family, 1, &v.present_queue);
        else {
            v.present_queue = v.queue;
            v.present_queue_shared = true;
        }
    }
    for (const char* e : extensions) v.extensions.emplace_back(e);
    // From the structs the device was made with, not from what was asked of it.
    const VkPhysicalDeviceFeatures& core = chain->core.features;
    v.multisample_storage = core.shaderStorageImageMultisample;
    const auto &v12 = chain->v12;
    const auto &v13 = chain->v13;
    const std::pair<const char*, VkBool32> enabled[] = {
        {"timelineSemaphore", v12.timelineSemaphore}, {"bufferDeviceAddress", v12.bufferDeviceAddress}, {"descriptorIndexing", v12.descriptorIndexing}, {"runtimeDescriptorArray", v12.runtimeDescriptorArray},
        {"descriptorBindingPartiallyBound", v12.descriptorBindingPartiallyBound}, {"descriptorBindingSampledImageUpdateAfterBind", v12.descriptorBindingSampledImageUpdateAfterBind},
        {"descriptorBindingStorageImageUpdateAfterBind", v12.descriptorBindingStorageImageUpdateAfterBind}, {"shaderSampledImageArrayNonUniformIndexing", v12.shaderSampledImageArrayNonUniformIndexing},
        {"shaderStorageImageArrayNonUniformIndexing", v12.shaderStorageImageArrayNonUniformIndexing}, {"dynamicRendering", v13.dynamicRendering}, {"synchronization2", v13.synchronization2},
        {"shaderObject", chain->shader_object.shaderObject}, {"extendedDynamicState3 (polygon mode and blend equation; check_device has all 11)", chain->eds3.extendedDynamicState3PolygonMode && chain->eds3.extendedDynamicState3ColorBlendEquation},
        {"vertexInputDynamicState", chain->vertex_input.vertexInputDynamicState}, {"customBorderColors", chain->border.customBorderColors}, {"depthClipControl", chain->clip_control.depthClipControl},
        {"depthClipEnable", chain->clip_enable.depthClipEnable}, {"provokingVertexLast", chain->provoking.provokingVertexLast}, {"maintenance5", chain->maintenance5.maintenance5},
        {"textureCompressionBC", core.textureCompressionBC}, {"samplerAnisotropy", core.samplerAnisotropy}, {"independentBlend", core.independentBlend}, {"depthClamp", core.depthClamp},
        {"geometryShader", core.geometryShader}, {"tessellationShader", core.tessellationShader}, {"shaderInt64", core.shaderInt64},
        {"shaderStorageImageWriteWithoutFormat", core.shaderStorageImageWriteWithoutFormat}, {"robustBufferAccess", core.robustBufferAccess},
        {"robustBufferAccess2 (VK_EXT_robustness2)", chain->robustness2.robustBufferAccess2}, {"nullDescriptor (VK_EXT_robustness2)", chain->robustness2.nullDescriptor},
        {"scalarBlockLayout", v12.scalarBlockLayout}, {"subgroupSizeControl", v13.subgroupSizeControl}, {"shaderImageGatherExtended", core.shaderImageGatherExtended},
        {"samplerMirrorClampToEdge", v12.samplerMirrorClampToEdge}, {"samplerFilterMinmax", v12.samplerFilterMinmax}, {"occlusionQueryPrecise", core.occlusionQueryPrecise},
        {"sampled and storage image array dynamic indexing", core.shaderSampledImageArrayDynamicIndexing && core.shaderStorageImageArrayDynamicIndexing},
        {"shaderMaximalReconvergence (VK_KHR_shader_maximal_reconvergence)", chain->maximal.shaderMaximalReconvergence}};
    for (const auto& [name, on] : enabled) (on ? v.features : v.features_missing).emplace_back(name);
    for (const char* property : {"shaderSignedZeroInfNanPreserveFloat32 (property)", "subgroup basic, vote, arithmetic, ballot, shuffle in compute and fragment (property)", "subgroup size 32 (property)"})
        v.features.emplace_back(property);  // properties, not switches: check_device refuses a device without them
    if (v.subgroup_uniform_control_flow) v.features.emplace_back("shaderSubgroupUniformControlFlow (optional)");
    if (v.index_uint8) v.features.emplace_back("indexTypeUint8 (optional)");
    if (v.restart_index) v.features.emplace_back("primitiveRestartIndex (optional)");
    if (v.advanced_blend.advancedBlendMaxColorAttachments) v.features.emplace_back("advancedBlendCoherentOperations (optional)");
    if (v.sample_locations.sampleLocationSampleCounts) v.features.emplace_back("variableSampleLocations (optional)");
    if (v.viewport_swizzle) v.features.emplace_back("viewportSwizzle (optional)");
    if (v.mixed_samples) v.features.emplace_back("framebufferMixedSamples (optional)");
    if (v.coverage_to_color) v.features.emplace_back("coverageToColor (optional)");
    if (v.indirect_count) v.features.emplace_back("drawIndirectCount (optional)");
    if (v.list_restart) v.features.emplace_back("primitiveTopologyListRestart (optional)");
    if (v.patch_restart) v.features.emplace_back("primitiveTopologyPatchListRestart (optional)");
    if (v.max_vertex_divisor > 1) v.features.emplace_back("vertexAttributeInstanceRateDivisor (optional)");
    if (v.robust_images) v.features.emplace_back("robustImageAccess2 and robustImageAccess (optional, on by default)");
    if (v.checkpoints) v.features.emplace_back("VK_NV_device_diagnostic_checkpoints (optional)");
    if (v.buffer_marker) v.features.emplace_back("VK_AMD_buffer_marker (optional: GPU breadcrumbs)");
    if (v.device_fault) v.features.emplace_back("VK_EXT_device_fault (optional)");
    if (v.nv_diagnostics) v.features.emplace_back("VK_NV_device_diagnostics_config (run --nv-diagnostics: shader debug info, resource tracking, automatic checkpoints, shader error reporting)");

    VmaVulkanFunctions functions{};
    functions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    functions.vkGetDeviceProcAddr = vkGetDeviceProcAddr;
    VmaAllocatorCreateInfo allocator_info{};
    allocator_info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT | (memory_budget ? VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT : 0);
    allocator_info.physicalDevice = chosen;
    allocator_info.device = v.device;
    allocator_info.instance = v.instance;
    allocator_info.vulkanApiVersion = VK_API_VERSION_1_3;
    allocator_info.pVulkanFunctions = &functions;
    vk_check(vmaCreateAllocator(&allocator_info, &v.vma), "vmaCreateAllocator");
    g_ready.store(true, std::memory_order_release);
}

VkValidationCounts vk_validation_counts() {
    std::lock_guard lock(g_validation_lock);
    return g_validation;
}

void vk_check(VkResult result, const char* call) {
    if (result == VK_SUCCESS) return;
    if (result == VK_ERROR_DEVICE_LOST) {
        // first: the report goes to the crash forensics file and to stderr before the stop's own machinery touches anything
        const std::string report = vk_diag_note_device_lost(call);
        vk_stop(call, std::format("returned VkResult {} (VK_ERROR_DEVICE_LOST: the GPU hung or faulted); what the driver and the back end know:{}", static_cast<int>(result), report));
    }
    vk_stop(call, std::format("returned VkResult {}", static_cast<int>(result)));
}

void vk_stop(const char* what, const std::string& detail) {
    static thread_local char text[4096];  // a device loss names the commands around the last checkpoint (vk_diag.h)
    std::snprintf(text, sizeof text, "Vulkan %s: %s", what, detail.c_str());
    static Context fallback{};
    Context* c = stop_current_context();
    guest_stop(c ? *c : fallback, StopReason::UnimplementedBinding, c ? c->x[30] : 0, 0, text);
}

VkVramUse vk_vram_use() {
    VkVramUse use;
    if (!vk_ready()) return use;
    VkContext& v = g_context;
    VmaBudget budgets[VK_MAX_MEMORY_HEAPS] = {};
    vmaGetHeapBudgets(v.vma, budgets);
    for (u32 i = 0; i < v.memory.memoryHeapCount; ++i) {
        if (!(v.memory.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) continue;
        if (budgets[i].budget > use.budget) {
            use.budget = budgets[i].budget;
            use.used = budgets[i].usage;
        }
    }
    return use;
}

void vk_vram_sample() {
    const u64 used = vk_vram_use().used;
    u64 peak = g_vram_peak.load(std::memory_order_relaxed);
    while (used > peak && !g_vram_peak.compare_exchange_weak(peak, used, std::memory_order_relaxed)) {}
}

void vk_report(JsonWriter& json) {
    json.key("vulkan").begin_object();
    if (!vk_ready()) {
        json.field("initialized", false).end_object();
        return;
    }
    VkContext& v = g_context;
    vk_vram_sample();
    json.field("initialized", true).field("device_name", g_device_name).field("driver_version", g_driver_text).field("vendor_id", std::format("0x{:04x}", v.properties.vendorID));
    json.field("api_version", std::format("{}.{}.{}", VK_API_VERSION_MAJOR(g_api_version), VK_API_VERSION_MINOR(g_api_version), VK_API_VERSION_PATCH(g_api_version)));
    json.field("device_type", v.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? "discrete" : "other").field("queue_family", v.queue_family);
    json.field("validation_layer", v.validation).field("min_imported_host_pointer_alignment", v.host_pointer_alignment);
    json.field("max_storage_buffer_range", v.properties.limits.maxStorageBufferRange).field("max_push_constants_size", v.properties.limits.maxPushConstantsSize);
    {  // the descriptor limits the global arrays are sized against (check_device)
        VkPhysicalDeviceVulkan12Properties p12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &p12;
        vkGetPhysicalDeviceProperties2(v.physical, &p2);
        json.key("global_descriptor_arrays").begin_object().field("sampled_images_per_array", kSampledArrayCount).field("storage_images_per_array", kStorageArrayCount).field("samplers", kSamplerArrayCount);
        json.field("limit_per_stage_sampled_images", p12.maxPerStageDescriptorUpdateAfterBindSampledImages).field("limit_per_stage_storage_images", p12.maxPerStageDescriptorUpdateAfterBindStorageImages);
        json.field("limit_per_stage_samplers", p12.maxPerStageDescriptorUpdateAfterBindSamplers).field("limit_per_stage_resources", p12.maxPerStageUpdateAfterBindResources);
        json.field("limit_set_sampled_images", p12.maxDescriptorSetUpdateAfterBindSampledImages).field("limit_set_storage_images", p12.maxDescriptorSetUpdateAfterBindStorageImages);
        json.field("limit_set_samplers", p12.maxDescriptorSetUpdateAfterBindSamplers).end_object();
    }
    json.key("reconvergence").begin_object().field("shader_maximal_reconvergence", v.maximal_reconvergence).field("shader_subgroup_uniform_control_flow", v.subgroup_uniform_control_flow).end_object();
    json.key("float_controls_f32").begin_object().field("denorm_flush_to_zero", g_denorm_flush_f32).field("denorm_preserve", g_denorm_preserve_f32).field("signed_zero_inf_nan_preserve", true).end_object();
    json.key("extensions").begin_array();
    for (const std::string& e : v.extensions) json.value(e);
    json.end_array().key("features_enabled").begin_array();
    for (const std::string& f : v.features) json.value(f);
    json.end_array();
    VmaBudget budgets[VK_MAX_MEMORY_HEAPS] = {};
    vmaGetHeapBudgets(v.vma, budgets);
    json.key("memory_heaps").begin_array();
    for (u32 i = 0; i < v.memory.memoryHeapCount; ++i)
        json.begin_object().field("size", v.memory.memoryHeaps[i].size).field("device_local", (v.memory.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0)
            .field("budget", budgets[i].budget).field("used_now", budgets[i].usage).field("allocation_bytes_now", budgets[i].statistics.allocationBytes).end_object();
    json.end_array();
    const VkVramUse use = vk_vram_use();
    json.field("vram_used_bytes", use.used).field("vram_budget_bytes", use.budget).field("vram_peak_sampled_bytes", g_vram_peak.load());
    json.field("vram_usage_is_process_wide", std::find(v.extensions.begin(), v.extensions.end(), std::string(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) != v.extensions.end());
    const VkValidationCounts counts = vk_validation_counts();
    json.key("validation").begin_object().field("enabled", v.validation).field("mode", v.validation_mode).field("errors", counts.errors).field("warnings", counts.warnings).field("infos", counts.infos);
    json.field("distinct_message_ids", static_cast<u64>(counts.records.size()));
    json.key("first_errors").begin_array();
    for (const std::string& e : counts.first_errors) json.value(e);
    json.end_array().key("first_warnings").begin_array();
    for (const std::string& e : counts.first_warnings) json.value(e);
    json.end_array().key("by_message_id").begin_object();
    for (const auto& [id, count] : counts.ids) json.field(id, count);
    json.end_object();
    // Every distinct message id with its first occurrence in full: where in the run (present, the last command the back end had noted), which objects, what the layer said.
    json.key("records").begin_array();
    for (const VkValidationRecord& r : counts.records) {
        json.begin_object().field("id", r.id).field("severity", r.severity).field("count", r.count).field("first_present", r.first_present).field("last_present", r.last_present);
        json.field("first_command", r.first_command).field("first_command_text", r.first_command_text).field("first_thread", r.first_thread);
        json.field("first_objects", r.first_objects).field("first_labels", r.first_labels).field("first_message", r.first_message).end_object();
    }
    json.end_array().end_object();
    json.end_object();
}

}  // namespace ttyd
