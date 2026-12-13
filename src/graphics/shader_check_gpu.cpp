// The GPU side of the shader check tools (shader_check_gpu.h).

#include "graphics/shader_check_gpu.h"

#include <array>
#include <chrono>
#include <cstring>
#include <format>
#include <mutex>

#include "graphics/vk_resources.h"

namespace ttyd {

CheckGpu::CheckGpu() {
    VkDevice d = vk().device;
    // set 7: the test buffer
    VkDescriptorSetLayoutBinding test_binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo test_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    test_info.bindingCount = 1;
    test_info.pBindings = &test_binding;
    vk_check(vkCreateDescriptorSetLayout(d, &test_info, nullptr, &test_layout_), "test set layout");
    // the pipeline layout: sets 0 to 6 as the interface has them, then set 7
    std::array<VkDescriptorSetLayout, 8> sets;
    sets[0] = creator_.global_layout();
    for (u32 k = 0; k < kShaderKindCount; ++k) sets[1 + k] = creator_.bank_layout(k);
    sets[7] = test_layout_;
    const VkPushConstantRange push = creator_.push_range();
    VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout_info.setLayoutCount = 8;
    layout_info.pSetLayouts = sets.data();
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push;
    vk_check(vkCreatePipelineLayout(d, &layout_info, nullptr, &pipeline_layout_), "check pipeline layout");
    // pools
    {
        std::array<VkDescriptorPoolSize, 4> sizes{{{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 6 * 65536}, {VK_DESCRIPTOR_TYPE_SAMPLER, 4096}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 5 * 4096}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}}};
        VkDescriptorPoolCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        info.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
        info.maxSets = 1;
        info.poolSizeCount = static_cast<u32>(sizes.size());
        info.pPoolSizes = sizes.data();
        vk_check(vkCreateDescriptorPool(d, &info, nullptr, &global_pool_), "global descriptor pool");
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = global_pool_;
        alloc.descriptorSetCount = 1;
        VkDescriptorSetLayout layout = sets[0];
        alloc.pSetLayouts = &layout;
        vk_check(vkAllocateDescriptorSets(d, &alloc, &global_set_), "global descriptor set");
    }
    {
        std::array<VkDescriptorPoolSize, 2> sizes{{{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 17}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}}};
        VkDescriptorPoolCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        info.maxSets = 2;
        info.poolSizeCount = static_cast<u32>(sizes.size());
        info.pPoolSizes = sizes.data();
        vk_check(vkCreateDescriptorPool(d, &info, nullptr, &small_pool_), "small descriptor pool");
        VkDescriptorSetLayout layouts[2] = {sets[6], sets[7]};
        VkDescriptorSet allocated[2];
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = small_pool_;
        alloc.descriptorSetCount = 2;
        alloc.pSetLayouts = layouts;
        vk_check(vkAllocateDescriptorSets(d, &alloc, allocated), "check descriptor sets");
        bank_set_ = allocated[0];
        test_set_ = allocated[1];
    }
    test_ = make_buffer(kTestWords * 4);
    std::vector<VkDescriptorBufferInfo> bank_infos;
    std::vector<VkWriteDescriptorSet> writes;
    bank_infos.reserve(18);
    for (u32 b = 0; b < 18; ++b) {
        if (b == 1) continue;
        banks_[b] = make_buffer(65536);
        bank_infos.push_back({banks_[b].buffer, 0, 65536});
    }
    u32 n = 0;
    for (u32 b = 0; b < 18; ++b) {
        if (b == 1) continue;
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = bank_set_;
        w.dstBinding = b;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w.pBufferInfo = &bank_infos[n++];
        writes.push_back(w);
    }
    VkDescriptorBufferInfo test_info_buffer{test_.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet tw{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    tw.dstSet = test_set_;
    tw.dstBinding = 0;
    tw.descriptorCount = 1;
    tw.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    tw.pBufferInfo = &test_info_buffer;
    writes.push_back(tw);
    vkUpdateDescriptorSets(d, static_cast<u32>(writes.size()), writes.data(), 0, nullptr);
    VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp.queueFamilyIndex = vk().queue_family;
    vk_check(vkCreateCommandPool(d, &cp, nullptr, &command_pool_), "command pool");
    VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ca.commandPool = command_pool_;
    ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ca.commandBufferCount = 1;
    vk_check(vkAllocateCommandBuffers(d, &ca, &command_buffer_), "command buffer");
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vk_check(vkCreateFence(d, &fi, nullptr, &fence_), "fence");
}

CheckGpu::~CheckGpu() {
    VkDevice d = vk().device;
    vkDeviceWaitIdle(d);
    destroy(test_);
    for (Buffer& b : banks_) destroy(b);
    vkDestroyFence(d, fence_, nullptr);
    vkDestroyCommandPool(d, command_pool_, nullptr);
    vkDestroyDescriptorPool(d, small_pool_, nullptr);
    vkDestroyDescriptorPool(d, global_pool_, nullptr);
    vkDestroyPipelineLayout(d, pipeline_layout_, nullptr);
    vkDestroyDescriptorSetLayout(d, test_layout_, nullptr);
}

CheckGpu::Buffer CheckGpu::make_buffer(u64 size) {
    Buffer out;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo alloc{};
    alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    alloc.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo result{};
    vk_check(vmaCreateBuffer(vk().vma, &info, &alloc, &out.buffer, &out.allocation, &result), "check buffer");
    out.mapped = result.pMappedData;
    out.size = size;
    VkBufferDeviceAddressInfo address{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    address.buffer = out.buffer;
    out.address = vkGetBufferDeviceAddress(vk().device, &address);
    std::memset(out.mapped, 0, size);
    return out;
}

void CheckGpu::destroy(Buffer& buffer) {
    if (buffer.buffer) vmaDestroyBuffer(vk().vma, buffer.buffer, buffer.allocation);
    buffer = Buffer{};
}

void CheckGpu::write_sampled(u32 dim, u32 index, VkImageView view) {
    VkDescriptorImageInfo image{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = global_set_;
    w.dstBinding = dim;
    w.dstArrayElement = index;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w.pImageInfo = &image;
    vkUpdateDescriptorSets(vk().device, 1, &w, 0, nullptr);
}

void CheckGpu::write_sampler(u32 index, VkSampler sampler) {
    VkDescriptorImageInfo image{sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = global_set_;
    w.dstBinding = 6;
    w.dstArrayElement = index;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    w.pImageInfo = &image;
    vkUpdateDescriptorSets(vk().device, 1, &w, 0, nullptr);
}

void CheckGpu::write_storage_image(u32 dim, u32 index, VkImageView view) {
    VkDescriptorImageInfo image{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = global_set_;
    w.dstBinding = 7 + dim;
    w.dstArrayElement = index;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w.pImageInfo = &image;
    vkUpdateDescriptorSets(vk().device, 1, &w, 0, nullptr);
}

void CheckGpu::write_type_table(const Buffer& table) {
    VkDescriptorBufferInfo info{table.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = global_set_;
    w.dstBinding = 12;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &info;
    vkUpdateDescriptorSets(vk().device, 1, &w, 0, nullptr);
}

void CheckGpu::immediate(const std::function<void(VkCommandBuffer)>& record) { vk_immediate(record); }

bool CheckGpu::run(const std::vector<u32>& spirv, u32 groups, std::string& error) {
    VkShaderEXT shader = VK_NULL_HANDLE;
    const auto compile_started = std::chrono::steady_clock::now();
    const bool compiled = compile(spirv, shader, error);
    compile_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - compile_started).count();
    if (!compiled) return false;
    const bool ok = dispatch(shader, groups, error);
    release(shader);
    return ok;
}
// (compile_seconds_ is the time of run()'s own compiles; a caller that compiles on other threads keeps its own count)

bool CheckGpu::compile(const std::vector<u32>& spirv, VkShaderEXT& shader, std::string& error) const {
    VkDevice d = vk().device;
    std::array<VkDescriptorSetLayout, 8> sets;
    sets[0] = creator_.global_layout();
    for (u32 k = 0; k < kShaderKindCount; ++k) sets[1 + k] = creator_.bank_layout(k);
    sets[7] = test_layout_;
    const VkPushConstantRange push = creator_.push_range();
    VkShaderRequiredSubgroupSizeCreateInfoEXT subgroup{VK_STRUCTURE_TYPE_SHADER_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT};
    subgroup.requiredSubgroupSize = 32;
    VkShaderCreateInfoEXT info{VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT};
    info.pNext = &subgroup;
    info.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
    info.codeSize = spirv.size() * 4;
    info.pCode = spirv.data();
    info.pName = "main";
    info.setLayoutCount = 8;
    info.pSetLayouts = sets.data();
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &push;
    shader = VK_NULL_HANDLE;
    const VkResult created = vkCreateShadersEXT(d, 1, &info, nullptr, &shader);
    if (created != VK_SUCCESS) {
        error = std::format("vkCreateShadersEXT returned {}", static_cast<int>(created));
        return false;
    }
    return true;
}

void CheckGpu::release(VkShaderEXT shader) { vkDestroyShaderEXT(vk().device, shader, nullptr); }

bool CheckGpu::dispatch(VkShaderEXT shader, u32 groups, std::string& error) {
    (void)error;
    VkDevice d = vk().device;
    vk_check(vkResetCommandBuffer(command_buffer_, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(command_buffer_, &begin), "vkBeginCommandBuffer");
    const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
    vkCmdBindShadersEXT(command_buffer_, 1, &stage, &shader);
    vkCmdBindDescriptorSets(command_buffer_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout_, 0, 1, &global_set_, 0, nullptr);
    const VkPushConstantRange push = creator_.push_range();
    vkCmdPushConstants(command_buffer_, pipeline_layout_, push.stageFlags, 0, sizeof push_, push_.data());
    const VkDescriptorSet upper[2] = {bank_set_, test_set_};
    vkCmdBindDescriptorSets(command_buffer_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout_, 6, 2, upper, 0, nullptr);
    vkCmdDispatch(command_buffer_, groups, 1, 1);
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(command_buffer_, &dependency);
    vk_check(vkEndCommandBuffer(command_buffer_), "vkEndCommandBuffer");
    vk_check(vmaFlushAllocation(vk().vma, test_.allocation, 0, VK_WHOLE_SIZE), "vmaFlushAllocation");
    for (const Buffer& b : banks_)
        if (b.buffer) vk_check(vmaFlushAllocation(vk().vma, b.allocation, 0, VK_WHOLE_SIZE), "vmaFlushAllocation");
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command_buffer_;
    vk_check(vkResetFences(d, 1, &fence_), "vkResetFences");
    {
        std::lock_guard lock(vk().queue_lock);
        vk_check(vkQueueSubmit(vk().queue, 1, &submit, fence_), "vkQueueSubmit");
    }
    vk_check(vkWaitForFences(d, 1, &fence_, VK_TRUE, 30'000'000'000ull), "vkWaitForFences");
    vk_check(vmaInvalidateAllocation(vk().vma, test_.allocation, 0, VK_WHOLE_SIZE), "vmaInvalidateAllocation");
    return true;
}

}  // namespace ttyd
