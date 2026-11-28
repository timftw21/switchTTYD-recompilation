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
    VmaAllocator vma = nullptr;
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceMemoryProperties memory{};
    u64 host_pointer_alignment = 0x1000;  // VkPhysicalDeviceExternalMemoryHostPropertiesEXT::minImportedHostPointerAlignment
    bool validation = false;
    // Optional: the device guarantees that invocations that diverged reconverge at the merge of a branch (VK_KHR_shader_maximal_reconvergence), and that a subgroup operation in
    // uniform control flow sees the whole subgroup (VK_KHR_shader_subgroup_uniform_control_flow). Enabled when the device has them; the translator asks for the first.
    bool maximal_reconvergence = false, subgroup_uniform_control_flow = false;
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    std::vector<std::string> extensions, features;  // what was enabled, for the report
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
struct VkValidationCounts {
    u64 errors = 0, warnings = 0, infos = 0;
    std::vector<std::string> first_errors;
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
