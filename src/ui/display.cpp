#include "ui/display.h"

#include <SDL3/SDL_vulkan.h>
#include <backends/imgui_impl_sdl3.h>
#include <backends/imgui_impl_vulkan.h>
#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <format>

#include "diagnostics/perf.h"
#include "graphics/vk_device.h"

namespace ttyd {

namespace {

// The blit compute shader (src/graphics/shaders/display_blit.comp), compiled by glslc at build time.
const u32 kBlitSpirv[] =
#include "display_blit.comp.spv.inc"
    ;

struct BlitPush {
    s32 target_size[2];
    s32 picture_position[2];
    s32 picture_size[2];
    float source_from[2];
    float source_to[2];
};
static_assert(sizeof(BlitPush) == 40);

constexpr u32 kSlots = 2;
constexpr u64 kWaitNs = 2'000'000'000ull;  // every wait of the display has a limit

VkFormat unorm_of(VkFormat format) {
    switch (format) {
        case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
        case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
        default: return format;
    }
}

const char* present_mode_name(VkPresentModeKHR mode) {
    switch (mode) {
        case VK_PRESENT_MODE_IMMEDIATE_KHR: return "immediate";
        case VK_PRESENT_MODE_MAILBOX_KHR: return "mailbox";
        case VK_PRESENT_MODE_FIFO_KHR: return "fifo";
        case VK_PRESENT_MODE_FIFO_RELAXED_KHR: return "fifo_relaxed";
        default: return "other";
    }
}

void imgui_check(VkResult result) {
    if (result < 0) vk_stop("display", std::format("Dear ImGui's Vulkan backend got VkResult {}", static_cast<int>(result)));
}

VkImageMemoryBarrier2 image_barrier(VkImage image, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = src_stage;
    b.srcAccessMask = src_access;
    b.dstStageMask = dst_stage;
    b.dstAccessMask = dst_access;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return b;
}

void barrier(VkCommandBuffer cb, const VkImageMemoryBarrier2& b) {
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb, &dep);
}

}  // namespace

Display::Display(SDL_Window* window) : window_(window) {
    SDL_GetWindowSizeInPixels(window_, &pixel_width_, &pixel_height_);
}

Display::~Display() {
    if (!stop()) return;  // the thread did not end in time and is still using these objects: they are left to the process's end
    VkContext& v = vk();
    if (v.device) {
        if (v.present_queue) {
            std::unique_lock<std::mutex> lock;
            lock_queue_if_shared(lock);
            vkQueueWaitIdle(v.present_queue);
        }
        destroy_swapchain();
        for (auto& [image, view] : source_views_) vkDestroyImageView(v.device, view, nullptr);
        source_views_.clear();
        for (Slot& s : slots_)
            if (s.acquire) vkDestroySemaphore(v.device, s.acquire, nullptr);
        if (timeline_) vkDestroySemaphore(v.device, timeline_, nullptr);
        for (VkSampler s : samplers_)
            if (s) vkDestroySampler(v.device, s, nullptr);
        if (pipeline_) vkDestroyPipeline(v.device, pipeline_, nullptr);
        if (pipeline_layout_) vkDestroyPipelineLayout(v.device, pipeline_layout_, nullptr);
        if (set_layout_) vkDestroyDescriptorSetLayout(v.device, set_layout_, nullptr);
        if (descriptor_pool_) vkDestroyDescriptorPool(v.device, descriptor_pool_, nullptr);
        if (pool_) vkDestroyCommandPool(v.device, pool_, nullptr);
    }
    if (surface_) SDL_Vulkan_DestroySurface(v.instance, surface_, nullptr);
}

void Display::lock_queue_if_shared(std::unique_lock<std::mutex>& lock) {
    VkContext& v = vk();
    if (v.present_queue_shared) lock = std::unique_lock<std::mutex>(v.queue_lock);
}

bool Display::create(const DisplayConfig& config, std::string& error) {
    VkContext& v = vk();
    config_ = config;
    if (!v.present_enabled) {
        error = "the Vulkan device was made without VK_KHR_swapchain";
        return false;
    }
    if (!SDL_Vulkan_CreateSurface(window_, v.instance, nullptr, &surface_)) {
        error = std::format("SDL_Vulkan_CreateSurface: {}", SDL_GetError());
        return false;
    }
    VkBool32 supported = VK_FALSE;
    vk_check(vkGetPhysicalDeviceSurfaceSupportKHR(v.physical, v.queue_family, surface_, &supported), "vkGetPhysicalDeviceSurfaceSupportKHR");
    if (!supported) {
        error = "the game's queue family cannot present to the window's surface";
        return false;
    }
    // the compute pipeline: set 0 = the game's picture (combined image sampler) and the swap chain image (storage image)
    VkDescriptorSetLayoutBinding bindings[2]{};
    bindings[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_info.bindingCount = 2;
    layout_info.pBindings = bindings;
    vk_check(vkCreateDescriptorSetLayout(v.device, &layout_info, nullptr, &set_layout_), "vkCreateDescriptorSetLayout (display)");
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BlitPush)};
    VkPipelineLayoutCreateInfo pipeline_layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipeline_layout_info.setLayoutCount = 1;
    pipeline_layout_info.pSetLayouts = &set_layout_;
    pipeline_layout_info.pushConstantRangeCount = 1;
    pipeline_layout_info.pPushConstantRanges = &range;
    vk_check(vkCreatePipelineLayout(v.device, &pipeline_layout_info, nullptr, &pipeline_layout_), "vkCreatePipelineLayout (display)");
    VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    module_info.codeSize = sizeof kBlitSpirv;
    module_info.pCode = kBlitSpirv;
    VkShaderModule module;
    vk_check(vkCreateShaderModule(v.device, &module_info, nullptr, &module), "vkCreateShaderModule (display)");
    VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeline_info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main", nullptr};
    pipeline_info.layout = pipeline_layout_;
    vk_check(vkCreateComputePipelines(v.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline_), "vkCreateComputePipelines (display)");
    vkDestroyShaderModule(v.device, module, nullptr);
    for (u32 i = 0; i < 2; ++i) {
        VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sampler.magFilter = sampler.minFilter = i == 0 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        vk_check(vkCreateSampler(v.device, &sampler, nullptr, &samplers_[i]), "vkCreateSampler (display)");
    }
    VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kSlots}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kSlots}};
    VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_info.maxSets = kSlots;
    pool_info.poolSizeCount = 2;
    pool_info.pPoolSizes = sizes;
    vk_check(vkCreateDescriptorPool(v.device, &pool_info, nullptr, &descriptor_pool_), "vkCreateDescriptorPool (display)");
    VkCommandPoolCreateInfo cpool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpool_info.queueFamilyIndex = v.queue_family;
    vk_check(vkCreateCommandPool(v.device, &cpool_info, nullptr, &pool_), "vkCreateCommandPool (display)");
    VkSemaphoreTypeCreateInfo type_info{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    type_info.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo semaphore_info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    semaphore_info.pNext = &type_info;
    vk_check(vkCreateSemaphore(v.device, &semaphore_info, nullptr, &timeline_), "vkCreateSemaphore (display timeline)");
    for (Slot& s : slots_) {
        VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        alloc.commandPool = pool_;
        alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        alloc.commandBufferCount = 1;
        vk_check(vkAllocateCommandBuffers(v.device, &alloc, &s.cb), "vkAllocateCommandBuffers (display)");
        VkSemaphoreCreateInfo binary{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        vk_check(vkCreateSemaphore(v.device, &binary, nullptr, &s.acquire), "vkCreateSemaphore (display acquire)");
        VkDescriptorSetAllocateInfo set_alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        set_alloc.descriptorPool = descriptor_pool_;
        set_alloc.descriptorSetCount = 1;
        set_alloc.pSetLayouts = &set_layout_;
        vk_check(vkAllocateDescriptorSets(v.device, &set_alloc, &s.set), "vkAllocateDescriptorSets (display)");
    }
    return create_swapchain(error);
}

bool Display::create_swapchain(std::string& error) {
    swapchain_stale_ = false;  // a change during creation must request another rebuild
    VkContext& v = vk();
    VkSurfaceCapabilitiesKHR caps;
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(v.physical, surface_, &caps) != VK_SUCCESS) {
        error = "vkGetPhysicalDeviceSurfaceCapabilitiesKHR failed";
        return false;
    }
    if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_STORAGE_BIT) || !(caps.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {
        error = "the surface's images cannot be both written by a compute shader and drawn into (a blit-based path is the fallback this build does not have)";
        return false;
    }
    VkExtent2D extent = caps.currentExtent;
    if (extent.width == 0xFFFFFFFFu) {
        std::lock_guard lock(mail_lock_);
        extent.width = std::clamp<u32>(static_cast<u32>(std::max(pixel_width_, 0)), caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp<u32>(static_cast<u32>(std::max(pixel_height_, 0)), caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    u32 format_count = 0;
    vk_check(vkGetPhysicalDeviceSurfaceFormatsKHR(v.physical, surface_, &format_count, nullptr), "vkGetPhysicalDeviceSurfaceFormatsKHR");
    std::vector<VkSurfaceFormatKHR> formats(format_count);
    vk_check(vkGetPhysicalDeviceSurfaceFormatsKHR(v.physical, surface_, &format_count, formats.data()), "vkGetPhysicalDeviceSurfaceFormatsKHR");
    VkSurfaceFormatKHR chosen{VK_FORMAT_UNDEFINED, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    for (const VkFormat want : {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM}) {  // UNORM: the game's bytes are already encoded, the overlay draws in plain 8-bit values
        for (const VkSurfaceFormatKHR& f : formats) {
            if (f.format != want || f.colorSpace != VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) continue;
            VkFormatProperties props;
            vkGetPhysicalDeviceFormatProperties(v.physical, f.format, &props);
            if (props.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) chosen = f;
            if (chosen.format != VK_FORMAT_UNDEFINED) break;
        }
        if (chosen.format != VK_FORMAT_UNDEFINED) break;
    }
    if (chosen.format == VK_FORMAT_UNDEFINED) {
        error = "the surface has no 8-bit UNORM format that a compute shader can write";
        return false;
    }
    swap_format_ = chosen.format;
    if (extent.width == 0 || extent.height == 0) {  // minimised: the format is known (the overlay's pipeline needs it), the swap chain waits for a window with an area
        extent_ = extent;
        swapchain_stale_ = true;
        return true;
    }
    u32 mode_count = 0;
    vk_check(vkGetPhysicalDeviceSurfacePresentModesKHR(v.physical, surface_, &mode_count, nullptr), "vkGetPhysicalDeviceSurfacePresentModesKHR");
    std::vector<VkPresentModeKHR> modes(mode_count);
    vk_check(vkGetPhysicalDeviceSurfacePresentModesKHR(v.physical, surface_, &mode_count, modes.data()), "vkGetPhysicalDeviceSurfacePresentModesKHR");
    auto has = [&](VkPresentModeKHR m) { return std::find(modes.begin(), modes.end(), m) != modes.end(); };
    DisplayConfig config;
    {
        std::lock_guard lock(config_lock_);
        config = config_;
    }
    present_mode_ = VK_PRESENT_MODE_FIFO_KHR;
    if (!config.vsync) present_mode_ = has(VK_PRESENT_MODE_MAILBOX_KHR) ? VK_PRESENT_MODE_MAILBOX_KHR : has(VK_PRESENT_MODE_IMMEDIATE_KHR) ? VK_PRESENT_MODE_IMMEDIATE_KHR : VK_PRESENT_MODE_FIFO_KHR;
    u32 count = std::max(caps.minImageCount + 1, 3u);
    if (caps.maxImageCount > 0) count = std::min(count, caps.maxImageCount);
    VkSwapchainCreateInfoKHR info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    info.surface = surface_;
    info.minImageCount = count;
    info.imageFormat = chosen.format;
    info.imageColorSpace = chosen.colorSpace;
    info.imageExtent = extent;
    info.imageArrayLayers = 1;
    info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.preTransform = caps.currentTransform;
    for (const auto mode : {VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
                            VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR, VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR}) {
        if (caps.supportedCompositeAlpha & mode) {
            info.compositeAlpha = mode;
            break;
        }
    }
    info.presentMode = present_mode_;
    info.clipped = VK_TRUE;
    info.oldSwapchain = swapchain_;
    VkSwapchainKHR created = VK_NULL_HANDLE;
    if (const VkResult r = vkCreateSwapchainKHR(v.device, &info, nullptr, &created); r != VK_SUCCESS) {
        error = std::format("vkCreateSwapchainKHR failed ({})", static_cast<int>(r));
        return false;
    }
    {
        // the old one is retired: the display's queue is idle before its images and semaphores go
        std::unique_lock<std::mutex> lock;
        lock_queue_if_shared(lock);
        vk_check(vkQueueWaitIdle(v.present_queue), "vkQueueWaitIdle");
    }
    VkSwapchainKHR old = swapchain_;
    for (VkImageView view : image_views_) vkDestroyImageView(v.device, view, nullptr);
    for (VkSemaphore s : render_done_) vkDestroySemaphore(v.device, s, nullptr);
    image_views_.clear();
    render_done_.clear();
    if (old) vkDestroySwapchainKHR(v.device, old, nullptr);
    swapchain_ = created;
    swap_format_ = chosen.format;
    extent_ = extent;
    u32 image_count = 0;
    vk_check(vkGetSwapchainImagesKHR(v.device, swapchain_, &image_count, nullptr), "vkGetSwapchainImagesKHR");
    images_.resize(image_count);
    vk_check(vkGetSwapchainImagesKHR(v.device, swapchain_, &image_count, images_.data()), "vkGetSwapchainImagesKHR");
    for (VkImage image : images_) {
        VkImageViewCreateInfo view_info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        view_info.image = image;
        view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view_info.format = swap_format_;
        view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView view;
        vk_check(vkCreateImageView(v.device, &view_info, nullptr, &view), "vkCreateImageView (swap chain)");
        image_views_.push_back(view);
        VkSemaphoreCreateInfo binary{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkSemaphore done;
        vk_check(vkCreateSemaphore(v.device, &binary, nullptr, &done), "vkCreateSemaphore (render done)");
        render_done_.push_back(done);
    }
    {
        std::lock_guard lock(stats_lock_);
        ++stats_.swapchains_created;
        stats_.width = extent.width;
        stats_.height = extent.height;
        stats_.present_mode = present_mode_name(present_mode_);
    }
    return true;
}

void Display::destroy_swapchain() {
    VkContext& v = vk();
    for (VkImageView view : image_views_) vkDestroyImageView(v.device, view, nullptr);
    for (VkSemaphore s : render_done_) vkDestroySemaphore(v.device, s, nullptr);
    image_views_.clear();
    render_done_.clear();
    images_.clear();
    if (swapchain_) vkDestroySwapchainKHR(v.device, swapchain_, nullptr);
    swapchain_ = VK_NULL_HANDLE;
}

void Display::set_config(const DisplayConfig& config) {
    {
        std::lock_guard lock(config_lock_);
        if (config.vsync != config_.vsync) swapchain_stale_ = true;  // the present mode is the swap chain's
        config_ = config;
    }
    {
        std::lock_guard lock(mail_lock_);
        redraw_ = true;
    }
    mail_cv_.notify_one();
}

void Display::push_event(const SDL_Event& event) {
    {
        std::lock_guard lock(mail_lock_);
        // SDL releases text input on the next poll, before the display thread may see it.
        events_.push_back({event, event.type == SDL_EVENT_TEXT_INPUT && event.text.text ? event.text.text : ""});
        if (event.type == SDL_EVENT_WINDOW_RESIZED || event.type == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED || event.type == SDL_EVENT_WINDOW_EXPOSED || event.type == SDL_EVENT_WINDOW_RESTORED ||
            event.type == SDL_EVENT_WINDOW_ENTER_FULLSCREEN || event.type == SDL_EVENT_WINDOW_LEAVE_FULLSCREEN) {
            redraw_ = true;
            if (event.type != SDL_EVENT_WINDOW_EXPOSED) {
                SDL_GetWindowSizeInPixels(window_, &pixel_width_, &pixel_height_);
                swapchain_stale_ = true;
            }
        }
    }
    mail_cv_.notify_one();
}

// The hook (vk_display.h): under the display lock, on whichever thread processed the flip. A copy and a wake-up, nothing else.
void Display::hook(void* self, const PresentedFrame& frame) {
    Display& d = *static_cast<Display*>(self);
    {
        std::lock_guard lock(d.mail_lock_);
        if (d.mail_) {  // never drawn: drop it, and let the game have its texture (a flip ring image with the frame-rate enhancement) back (the hold is an atomic: no lock to take, our caller holds the display lock)
            d.mail_->window->display_hold.fetch_and(~(1u << d.mail_->index));
            std::lock_guard stats(d.stats_lock_);
            ++d.stats_.frames_dropped;
        }
        d.mail_ = frame;
        std::lock_guard stats(d.stats_lock_);
        ++d.stats_.frames_received;
    }
    d.mail_cv_.notify_one();
}

bool Display::reset_sources(void* self) {
    auto& d = *static_cast<Display*>(self);
    std::unique_lock lock(d.mail_lock_);
    d.reset_sources_ = true;
    d.mail_cv_.notify_one();
    return d.mail_cv_.wait_for(lock, std::chrono::seconds(3), [&] { return !d.reset_sources_; });
}

void Display::start() {
    // Both backends are initialized before the guest starts; the display thread owns them from then on.
    if (swapchain_ == VK_NULL_HANDLE) {
        std::string error;
        if (!create_swapchain(error)) vk_stop("display", error);
    }
    init_imgui();
    stop_ = false;
    running_ = true;
    fps_since_ = std::chrono::steady_clock::now();
    vk_display_set_hook(&Display::hook, this, &Display::reset_sources);
    finished_ = false;
    thread_ = std::thread([this] {
        run();
        finished_ = true;
    });
}

// The run can end from any thread: the main thread (the window closed), a guest thread that stopped (possibly inside a flip, holding the display lock, or inside a submit, holding the
// queue lock the display shares when the family has one queue), or this thread itself (a Vulkan call of the display failed). So stopping never waits without a limit: it clears the
// hook, releases every texture the game was kept from (no lock needed: nvn_window.cpp), and waits up to three seconds for the thread; past that the thread is left behind (detached) and
// the caller, which is ending the process, goes on. Returns whether the thread ended in time.
bool Display::stop() {
    vk_display_set_hook(nullptr, nullptr);
    stop_ = true;
    mail_cv_.notify_all();
    vk_display_release_all();
    if (!thread_.joinable()) return true;
    if (thread_.get_id() == std::this_thread::get_id()) {  // called from the display thread (it stopped the run): it cannot join itself
        thread_.detach();
        return false;
    }
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!finished_.load() && std::chrono::steady_clock::now() < limit) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (!finished_.load()) {
        thread_.detach();
        return false;
    }
    thread_.join();
    running_ = false;
    vk_display_release_all();
    return true;
}

// ---- the display thread --------------------------------------------------------------------------------------------------------------------------------

void Display::init_imgui() {
    VkContext& v = vk();
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;  // the settings are ours (data/user/settings.json); the window layout is not worth a file
    // NoMouseCursorChange: the cursor is the main thread's (play_host.cpp hides it when the mouse is still). On Windows a cursor change takes effect only on the thread that owns the
    // window, so the backend's per-pass SDL_ShowCursor and SDL_SetCursor from this thread changed nothing on screen and would undo a hide the main thread makes.
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad | ImGuiConfigFlags_NoMouseCursorChange;
    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    const float scale = std::max(SDL_GetWindowDisplayScale(window_), 1.0f);
    style.ScaleAllSizes(scale);
    style.FontScaleDpi = scale;
    style.WindowRounding = 4.0f;
    if (overlay_setup_) overlay_setup_();
    ImGui_ImplSDL3_InitForVulkan(window_);
    ImGui_ImplVulkan_InitInfo init{};
    init.ApiVersion = VK_API_VERSION_1_3;
    init.Instance = v.instance;
    init.PhysicalDevice = v.physical;
    init.Device = v.device;
    init.QueueFamily = v.queue_family;
    init.Queue = v.present_queue;
    init.DescriptorPoolSize = 16;
    init.MinImageCount = 2;
    init.ImageCount = static_cast<uint32_t>(std::max<size_t>(images_.size(), 2));
    init.UseDynamicRendering = true;
    init.PipelineInfoMain.PipelineRenderingCreateInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR};
    init.PipelineInfoMain.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    init.PipelineInfoMain.PipelineRenderingCreateInfo.pColorAttachmentFormats = &swap_format_;
    init.CheckVkResultFn = imgui_check;
    if (!ImGui_ImplVulkan_Init(&init)) vk_stop("display", "Dear ImGui's Vulkan backend did not start");
    imgui_ready_ = true;
}

void Display::shutdown_imgui() {
    if (!imgui_ready_) return;
    VkContext& v = vk();
    {
        std::unique_lock<std::mutex> lock;
        lock_queue_if_shared(lock);
        vkQueueWaitIdle(v.present_queue);
    }
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();
    imgui_ready_ = false;
}

void Display::run() {
    perf_thread_register("display");
    bool overlay_was_active = false;
    while (!stop_.load()) {
        std::optional<PresentedFrame> fresh;
        std::vector<QueuedEvent> events;
        bool redraw = false;
        {
            std::unique_lock lock(mail_lock_);
            // A texture waiting for its release is looked at again within a millisecond: the game may be waiting in nvnWindowAcquireTexture for it. A moving overlay with vsync (FIFO)
            // does not wait here at all: its pass waits for the swap chain instead, so the passes follow the refresh (and the releases are looked at after each, within one refresh).
            const bool paced = overlay_moving_ && present_mode_ == VK_PRESENT_MODE_FIFO_KHR;
            const auto wait = paced                                              ? std::chrono::milliseconds(0)
                              : !releases_.empty()                               ? std::chrono::milliseconds(1)
                              : overlay_moving_                                  ? std::chrono::milliseconds(2)  // without vsync: at most about 500 passes a second
                              : overlay_active_.load(std::memory_order_relaxed) ? std::chrono::milliseconds(8)
                                                                                 : std::chrono::milliseconds(50);
            PerfScope zone(PerfZone::DisplayWait);
            mail_cv_.wait_for(lock, wait, [&] { return stop_.load() || reset_sources_ || mail_.has_value() || !events_.empty() || redraw_; });
            if (reset_sources_) {
                // Even an overlay redraw can still be reading the current image. The last display submit covers every outstanding read.
                lock.unlock();
                VkSemaphoreWaitInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
                info.semaphoreCount = 1;
                info.pSemaphores = &timeline_;
                info.pValues = &timeline_value_;
                if (timeline_value_ && vkWaitSemaphores(vk().device, &info, kWaitNs) != VK_SUCCESS)
                    vk_stop("display", "timed out releasing the previous display images");
                for (auto& [image, view] : source_views_) vkDestroyImageView(vk().device, view, nullptr);
                source_views_.clear();
                current_.reset();
                releases_.clear();
                lock.lock();
                mail_.reset();
                reset_sources_ = false;
                mail_cv_.notify_one();
                // Leave the last swap-chain picture on screen instead of drawing the overlay over a blank frame.
                // (stop() sets stop_ without this lock, which a crashed thread could hold, so its wake-up can fall just before the wait: look again now and then.)
                while (!mail_cv_.wait_for(lock, std::chrono::milliseconds(50), [&] { return stop_.load() || reset_sources_ || mail_.has_value(); })) {}
                continue;
            }
            fresh = std::move(mail_);
            mail_.reset();
            events.swap(events_);
            redraw = std::exchange(redraw_, false);
        }
        if (stop_.load()) break;
        for (QueuedEvent& e : events) {
            if (e.event.type == SDL_EVENT_TEXT_INPUT) e.event.text.text = e.text.c_str();
            ImGui_ImplSDL3_ProcessEvent(&e.event);
        }
        if (fresh) adopt(*fresh);
        process_releases();
        // An input event alone draws nothing: the overlay's ImGui has seen it, and the next pass shows what it changed. (Every event used to be a pass of its own: a moving stick or
        // mouse made about four presents per game frame, which with vsync (FIFO) queued up behind the vertical blank, held this thread for up to 40 ms and with it the release of
        // the texture the game was waiting for.) Passes without a new frame (the overlay's) never wait for the swap chain: they are skipped when it is busy (pass). The exception is a
        // moving overlay's: each of those waits its turn, one per refresh.
        const bool overlay = overlay_active_.load(std::memory_order_relaxed);
        const bool forced = redraw || config_dirty_.exchange(false) || overlay != overlay_was_active;  // a resize, a setting, the overlay opening or closing
        overlay_was_active = overlay;
        if (fresh || forced || overlay) pass(fresh.has_value(), !fresh && !forced && !overlay_moving_);
        process_releases();
    }
    // the thread ends: whatever the game was kept from is released, and the GPU work this thread submitted is done before the overlay goes
    {
        VkContext& v = vk();
        std::unique_lock<std::mutex> lock;
        lock_queue_if_shared(lock);
        vkQueueWaitIdle(v.present_queue);
    }
    shutdown_imgui();
}

void Display::adopt(const PresentedFrame& frame) {
    if (current_) releases_.push_back({current_->window, current_->index, timeline_value_});  // the submits so far are the last that read it
    current_ = frame;
    const auto now = std::chrono::steady_clock::now();
    ++fps_frames_;
    if (now - fps_since_ >= std::chrono::seconds(1)) {
        std::lock_guard lock(stats_lock_);
        const double seconds = std::chrono::duration<double>(now - fps_since_).count();
        stats_.game_fps = static_cast<double>(stats_.frames_received - fps_received_) / seconds;  // the game's flips, the ones the monitor could not show too
        stats_.shown_fps = static_cast<double>(fps_frames_) / seconds;
        fps_received_ = stats_.frames_received;
        fps_frames_ = 0;
        fps_since_ = now;
    }
}

void Display::process_releases() {
    if (releases_.empty()) return;
    u64 counter = 0;
    vkGetSemaphoreCounterValue(vk().device, timeline_, &counter);
    for (size_t i = 0; i < releases_.size();) {
        if (releases_[i].after <= counter) {
            vk_display_release(*releases_[i].window, releases_[i].index);
            releases_.erase(releases_.begin() + static_cast<std::ptrdiff_t>(i));
        } else {
            ++i;
        }
    }
}

VkImageView Display::source_view(const PresentedFrame& frame) {
    const auto it = source_views_.find(frame.image);
    if (it != source_views_.end()) return it->second;
    VkContext& v = vk();
    if (source_views_.size() > 8) {  // window textures are made once per run: a long list means handles were reused
        for (auto& [image, view] : source_views_) vkDestroyImageView(v.device, view, nullptr);
        source_views_.clear();
    }
    VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    info.image = frame.image;
    info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    info.format = unorm_of(frame.format);  // the raw bytes of an sRGB window texture too
    info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageView view;
    vk_check(vkCreateImageView(v.device, &info, nullptr, &view), "vkCreateImageView (game picture)");
    source_views_[frame.image] = view;
    return view;
}

// Where the picture goes in the swap chain image, by the scaling setting.
void Display::rectangle(const PresentedFrame& frame, s32 position[2], s32 size[2]) const {
    DisplayConfig config;
    {
        std::lock_guard lock(config_lock_);
        config = config_;
    }
    picture_rectangle(frame, config, extent_.width, extent_.height, position, size);
}

// The pure part of rectangle (ttyd --selftest-ui holds it to its rules): the window is `window_width` by `window_height`.
void picture_rectangle(const PresentedFrame& frame, const DisplayConfig& config, u32 window_width, u32 window_height, s32 position[2], s32 size[2]) {
    const double cw = std::max<u32>(frame.crop[2], 1), ch = std::max<u32>(frame.crop[3], 1);
    const double w = window_width, h = window_height;
    double cw_display = cw, ch_display = ch, scale = std::min(w / cw, h / ch);
    if (config.scaling == "stretch") {
        position[0] = position[1] = 0;
        size[0] = static_cast<s32>(window_width);
        size[1] = static_cast<s32>(window_height);
        return;
    }
    if (config.scaling == "integer") {
        // Whole multiples of the game's own picture size, not of the image's: a frame rendered at 2x (3840 by 2160 for a 1920 by 1080 game picture) in a 2560 by 1440 window shows at 1920 by
        // 1080 (one multiple of the game's size), not at 0.67 of the image. (`fit` and `stretch` follow the image's crop, which is already scaled.) At 1x the game's size is the image's.
        const double gw = std::max(frame.guest_width, 1u), gh = std::max(frame.guest_height, 1u);
        const double game_scale = std::min(w / gw, h / gh);
        if (game_scale >= 1.0) {
            cw_display = gw;
            ch_display = gh;
            scale = std::floor(game_scale);
        }
    }
    size[0] = std::max(1, static_cast<s32>(std::lround(cw_display * scale)));
    size[1] = std::max(1, static_cast<s32>(std::lround(ch_display * scale)));
    position[0] = (static_cast<s32>(window_width) - size[0]) / 2;
    position[1] = (static_cast<s32>(window_height) - size[1]) / 2;
}

// `may_skip`: a redraw of the overlay over the same game frame. It never waits: when the slot's last submit has not completed or no swap chain image is free yet (with vsync, the
// presents before it are still queued for their vertical blanks) it is skipped, and the overlay is drawn again at the thread's next turn. A pass with a new game frame, or one asked for
// by a resize or a setting, waits as long as it has to.
void Display::pass(bool new_frame, bool may_skip) {
    (void)new_frame;
    VkContext& v = vk();
    if (may_skip && !swapchain_stale_ && swapchain_ != VK_NULL_HANDLE) {
        const Slot& next = slots_[slot_next_];
        u64 done = 0;
        if (next.value) vkGetSemaphoreCounterValue(v.device, timeline_, &done);
        if (done < next.value) {
            std::lock_guard lock(stats_lock_);
            ++stats_.redraws_skipped;
            return;
        }
    }
    PerfScope pass_zone(PerfZone::DisplayPass);
    const auto began = std::chrono::steady_clock::now();
    if (swapchain_stale_ || swapchain_ == VK_NULL_HANDLE) {
        std::string error;
        if (!create_swapchain(error)) vk_stop("display", error);
    }
    if (swapchain_ == VK_NULL_HANDLE || extent_.width == 0 || extent_.height == 0) {  // minimised
        std::lock_guard lock(stats_lock_);
        ++stats_.minimised_skips;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        return;
    }
    // the overlay's frame, before the swap chain image is taken
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
    overlay_moving_ = overlay_ && overlay_();
    ImGui::Render();

    Slot& slot = slots_[slot_next_];
    slot_next_ = (slot_next_ + 1) % kSlots;
    if (slot.value) {
        VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wait.semaphoreCount = 1;
        wait.pSemaphores = &timeline_;
        wait.pValues = &slot.value;
        if (const VkResult r = vkWaitSemaphores(v.device, &wait, kWaitNs); r != VK_SUCCESS) vk_stop("display", std::format("the display's own submit did not complete within 2 s (VkResult {})", static_cast<int>(r)));
    }
    u32 image_index = 0;
    VkResult acquired;
    {
        PerfScope zone(PerfZone::DisplayAcquire);
        acquired = vkAcquireNextImageKHR(v.device, swapchain_, may_skip ? 0 : 200'000'000ull, slot.acquire, VK_NULL_HANDLE, &image_index);
    }
    if (may_skip && (acquired == VK_TIMEOUT || acquired == VK_NOT_READY)) {
        std::lock_guard lock(stats_lock_);
        ++stats_.redraws_skipped;
        return;
    }
    if (acquired == VK_ERROR_OUT_OF_DATE_KHR) {
        swapchain_stale_ = true;
        std::lock_guard lock(stats_lock_);
        ++stats_.out_of_date;
        return;
    }
    if (acquired == VK_TIMEOUT || acquired == VK_NOT_READY) return;
    if (acquired != VK_SUCCESS && acquired != VK_SUBOPTIMAL_KHR) vk_stop("display", std::format("vkAcquireNextImageKHR returned {}", static_cast<int>(acquired)));
    if (acquired == VK_SUBOPTIMAL_KHR) swapchain_stale_ = true;

    VkCommandBuffer cb = slot.cb;
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cb, &begin), "vkBeginCommandBuffer (display)");
    VkImage target = images_[image_index];
    const bool picture = current_.has_value() && current_->image != VK_NULL_HANDLE;
    if (picture) {
        DisplayConfig config;
        {
            std::lock_guard lock(config_lock_);
            config = config_;
        }
        const PresentedFrame& f = *current_;
        VkDescriptorImageInfo source{samplers_[config.filter == "nearest" ? 1 : 0], source_view(f), VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo storage{VK_NULL_HANDLE, image_views_[image_index], VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet writes[2]{};
        writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.set, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &source, nullptr, nullptr};
        writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &storage, nullptr, nullptr};
        vkUpdateDescriptorSets(v.device, 2, writes, 0, nullptr);
        barrier(cb, image_barrier(target, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT));
        BlitPush push{};
        push.target_size[0] = static_cast<s32>(extent_.width);
        push.target_size[1] = static_cast<s32>(extent_.height);
        rectangle(f, push.picture_position, push.picture_size);
        {
            std::lock_guard lock(stats_lock_);
            picture_[0] = push.picture_position[0];
            picture_[1] = push.picture_position[1];
            picture_[2] = push.picture_size[0];
            picture_[3] = push.picture_size[1];
        }
        const float iw = 1.0f / static_cast<float>(std::max(f.width, 1u)), ih = 1.0f / static_cast<float>(std::max(f.height, 1u));
        push.source_from[0] = static_cast<float>(f.crop[0]) * iw;
        push.source_to[0] = static_cast<float>(f.crop[0] + f.crop[2]) * iw;
        push.source_from[1] = static_cast<float>(f.flip_y ? f.crop[1] + f.crop[3] : f.crop[1]) * ih;  // a lower-left origin: row 0 is the bottom of the picture
        push.source_to[1] = static_cast<float>(f.flip_y ? f.crop[1] : f.crop[1] + f.crop[3]) * ih;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout_, 0, 1, &slot.set, 0, nullptr);
        vkCmdPushConstants(cb, pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
        vkCmdDispatch(cb, (extent_.width + 7) / 8, (extent_.height + 7) / 8, 1);
        barrier(cb, image_barrier(target, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT));
    } else {
        barrier(cb, image_barrier(target, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT));
    }
    // the overlay over it (black behind it until the game's first frame)
    VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    color.imageView = image_views_[image_index];
    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color.loadOp = picture ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.clearValue.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
    VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendering.renderArea = {{0, 0}, extent_};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachments = &color;
    vkCmdBeginRendering(cb, &rendering);
    {
        std::unique_lock<std::mutex> lock;  // the backend uploads a new font texture on the queue it was given: when that is the game's, under its lock
        lock_queue_if_shared(lock);
        ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cb);
    }
    vkCmdEndRendering(cb);
    barrier(cb, image_barrier(target, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_NONE, 0));
    vk_check(vkEndCommandBuffer(cb), "vkEndCommandBuffer (display)");

    // one submit: waits for the swap chain image and for the game's drawing of the frame (GPU waits), signals the present semaphore and the display's own timeline
    VkSemaphoreSubmitInfo waits[2]{};
    u32 wait_count = 0;
    waits[wait_count++] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, slot.acquire, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0};
    if (picture && current_->timeline != VK_NULL_HANDLE) waits[wait_count++] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, current_->timeline, current_->value, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0};
    const u64 value = ++timeline_value_;
    VkSemaphoreSubmitInfo signals[2]{};
    signals[0] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, render_done_[image_index], 0, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    signals[1] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timeline_, value, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    VkCommandBufferSubmitInfo cb_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cb, 0};
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.waitSemaphoreInfoCount = wait_count;
    submit.pWaitSemaphoreInfos = waits;
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &cb_info;
    submit.signalSemaphoreInfoCount = 2;
    submit.pSignalSemaphoreInfos = signals;
    VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &render_done_[image_index];
    present.swapchainCount = 1;
    present.pSwapchains = &swapchain_;
    present.pImageIndices = &image_index;
    VkResult presented;
    {
        std::unique_lock<std::mutex> lock;
        lock_queue_if_shared(lock);
        vk_check(vkQueueSubmit2(v.present_queue, 1, &submit, VK_NULL_HANDLE), "vkQueueSubmit2 (display)");
        slot.value = value;
        PerfScope zone(PerfZone::DisplayPresent);
        presented = vkQueuePresentKHR(v.present_queue, &present);  // may wait for the vertical blank: on a queue of its own it holds up nothing
    }
    if (presented == VK_ERROR_OUT_OF_DATE_KHR || presented == VK_SUBOPTIMAL_KHR) {
        swapchain_stale_ = true;
        std::lock_guard lock(stats_lock_);
        ++stats_.out_of_date;
    } else if (presented != VK_SUCCESS) {
        vk_stop("display", std::format("vkQueuePresentKHR returned {}", static_cast<int>(presented)));
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
    std::lock_guard lock(stats_lock_);
    ++stats_.images_presented;
    ++pass_count_;
    pass_ms_sum_ += ms;
    stats_.pass_ms_mean = pass_ms_sum_ / static_cast<double>(pass_count_);
    stats_.pass_ms_max = std::max(stats_.pass_ms_max, ms);
}

DisplayStats Display::stats() const {
    std::lock_guard lock(stats_lock_);
    return stats_;
}

bool Display::picture_rect(s32 out[4]) const {
    std::lock_guard lock(stats_lock_);
    for (u32 i = 0; i < 4; ++i) out[i] = picture_[i];
    return picture_[2] > 0 && picture_[3] > 0;
}

void Display::report(JsonWriter& json) const {
    const DisplayStats s = stats();
    json.key("display").begin_object().field("present_mode", s.present_mode).field("width", s.width).field("height", s.height).field("frames_received", s.frames_received);
    json.field("frames_dropped", s.frames_dropped).field("images_presented", s.images_presented).field("swapchains_created", s.swapchains_created).field("out_of_date", s.out_of_date);
    json.field("minimised_skips", s.minimised_skips).field("redraws_skipped", s.redraws_skipped).field("pass_ms_mean", s.pass_ms_mean).field("pass_ms_max", s.pass_ms_max).field("game_fps", s.game_fps).field("shown_fps", s.shown_fps).end_object();
}

}  // namespace ttyd
