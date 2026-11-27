// The implementation of the Vulkan Memory Allocator (third_party/vma, header only), in one translation unit. Vulkan functions come from volk at run
// time (VMA_DYNAMIC_VULKAN_FUNCTIONS, with the entry points vk_device.cpp gives the allocator); built without our warnings (CMakeLists.txt).

#include <volk.h>

#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>
