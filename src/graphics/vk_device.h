#pragma once
// The Vulkan device behind the NVN front end (DESIGN.txt section 4, step 4 M2): headless, no surface. One Vulkan 1.3 instance, one logical
// device on the discrete GPU, one queue every NVN queue submits to, and the allocator (VMA) the memory that is not the guest's comes from.
//
// Everything the translation needs is required up front: Vulkan 1.3 (dynamic rendering, synchronization2, timeline semaphores, buffer device
// address, descriptor indexing) and the extensions shader objects, extended dynamic state 3, vertex input dynamic state, custom border
// colours, depth clip control and enable, the provoking vertex, host memory import and maintenance 5. A missing piece stops the run with one
// message that lists all of them (vk_init throws Failure); when shader objects are the missing piece it names the Khronos shader-object layer as
// the fallback to install.
//
// Not for use outside src/graphics: it includes the Vulkan headers (through volk, so no Vulkan prototype is linked) and VMA.

#include <volk.h>

#include <vk_mem_alloc.h>

#include <atomic>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "common/bytes.h"
#include "common/json.h"
#include "graphics/nvn.h"

namespace ttyd {

struct VkContext {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;  // the queue everything submits to; use queue_lock around vkQueueSubmit2
    std::mutex queue_lock;
    u32 queue_family = 0;
    // Play only (NvnOptions::present): VK_KHR_swapchain is enabled and the display thread has a queue of its own from the same family, so that a present that waits for the display's
    // vertical blank never holds up the game's submits. When the family has only one queue the display shares `queue` and takes `queue_lock` around its submit and present.
    bool present_enabled = false;
    VkQueue present_queue = VK_NULL_HANDLE;
    bool present_queue_shared = false;
    VmaAllocator vma = nullptr;
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceMemoryProperties memory{};
    u64 host_pointer_alignment = 0x1000;  // VkPhysicalDeviceExternalMemoryHostPropertiesEXT::minImportedHostPointerAlignment
    bool validation = false;
    std::string validation_mode;  // "core", "sync" or "gpu-av" when validation is on
    // The device guarantees that invocations that diverged reconverge at the merge of a branch (VK_KHR_shader_maximal_reconvergence: required, 816 compute stages need it), and
    // optionally that a subgroup operation in uniform control flow sees the whole subgroup (VK_KHR_shader_subgroup_uniform_control_flow, enabled when the device has it).
    bool maximal_reconvergence = false, subgroup_uniform_control_flow = false;
    // Safety and diagnosis (vk_diag.h): robust image access (an out-of-range or null image access reads zero and writes nowhere instead of faulting; on by default, `run
    // --robust-images off` is for measuring), the NVIDIA diagnostic checkpoints (the last command the GPU reached after a device loss) and VK_EXT_device_fault (the address of
    // a fault), each enabled when the device offers it.
    bool robust_images = false, checkpoints = false, device_fault = false;
    bool separate_depth_stencil_access = false;
    bool index_uint8 = false, restart_index = false, list_restart = false, patch_restart = false;
    bool multisample_storage = false;
    bool indirect_first_instance = false, indirect_count = false;
    bool large_points = false, non_solid_fill = false;
    bool unrestricted_depth = false;
    bool viewport_swizzle = false;
    bool mixed_samples = false, coverage_to_color = false;
    VkPhysicalDeviceSampleLocationsPropertiesEXT sample_locations{};
    VkExtent2D sample_grids[5] = {};  // indexed by log2 of the sample count
    VkPhysicalDeviceBlendOperationAdvancedPropertiesEXT advanced_blend{};
    u32 max_vertex_divisor = 1;
    bool divisor_first_instance = false;
    bool buffer_marker = false;  // VK_AMD_buffer_marker: the GPU breadcrumbs in host memory (vk_diag.cpp), read after a hang without a driver call
    bool nv_diagnostics = false;  // run --nv-diagnostics: VK_NV_device_diagnostics_config was enabled with its checkpoint and tracking flags
    // The captures' GPU measurements (vk_gpu_timing.h): timestamps on the queue family (timestamp_bits > 0, timestamp_period nanoseconds per tick), host query reset and pipeline
    // statistics queries, each enabled when the device offers it.
    u32 timestamp_bits = 0;
    float timestamp_period = 1.0f;
    PFN_vkGetCalibratedTimestampsKHR calibrated_timestamps = nullptr;  // aligns GPU reports with the guest clock
    bool host_query_reset = false, pipeline_statistics = false;
    // What a shader object's binary (vkGetShaderBinaryDataEXT) is valid for: it can be loaded again on a device with the same UUID and version.
    u8 shader_binary_uuid[VK_UUID_SIZE] = {};
    u32 shader_binary_version = 0;
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    std::vector<std::string> extensions, features;  // what was enabled, for the report
    std::vector<std::string> features_missing;      // required features the device was made without (none: check_device refuses such a device, so one here is a slip after it)
};

VkContext& vk();  // valid after vk_init
// What a driver's answer about a module (it compiles, it runs this way) depends on: the device, the driver's version and its pipeline cache UUID (which changes with the driver's
// compiler). The key of the records in shader_record.h.
std::string vk_driver_key();
bool vk_ready();

// Loads Vulkan and creates the device. Throws Failure naming everything the machine lacks. Options: validation (--vk-validation).
void vk_init(const NvnOptions& options);
void vk_report(JsonWriter& json);

// Validation messages seen (VK_LAYER_KHRONOS_validation, with --vk-validation): by severity, and the text of the first few errors.
struct VkValidationRecord {
    std::string id, severity;       // the message id (a VUID or the layer's own id) and "error", "warning" or "info"
    u64 count = 0;
    u64 first_present = 0, last_present = 0;  // the present the back end was on at the first and the last message (a GPU-AV message can come after its command has run: it names the present of the check)
    u64 first_command = 0;          // the number of the last command the back end had noted at the first message (vk_diag.h): the command being recorded, for a message at record time
    std::string first_command_text; // that command, described (stages, counts)
    std::string first_message;      // the layer's full text of the first message
    std::string first_objects;      // the objects it names: type, handle and name
    std::string first_labels;       // the debug labels active in the command buffer (the command notes, when the layer is on)
    u32 first_thread = 0;
};
struct VkValidationCounts {
    u64 errors = 0, warnings = 0, infos = 0;
    std::vector<std::string> first_errors, first_warnings;  // the first text of each distinct message id, up to a dozen of each
    std::map<std::string, u64> ids;                         // "error <id>" or "warning <id>" -> how many times
    std::vector<VkValidationRecord> records;                // one per distinct (severity, id), in order of first occurrence
};
VkValidationCounts vk_validation_counts();

// A Vulkan result that must be success: stops the run with the call and the code (a guest thread's stop report; any other thread ends the process).
void vk_check(VkResult result, const char* call);
// Stops the run: `what` names the subsystem, `detail` says why. Never returns.
[[noreturn]] void vk_stop(const char* what, const std::string& detail);

// The device-local memory the allocator has handed out and its budget, in bytes (the largest heap with the device-local bit).
struct VkVramUse {
    u64 used = 0, budget = 0;
};
VkVramUse vk_vram_use();
void vk_vram_sample();  // notes the current use for the report's peak

}  // namespace ttyd
