// VkShaderEXT creation for translated stages (shader_create.h).

#include "graphics/shader_create.h"

#include <array>
#include <chrono>
#include <format>

#include "graphics/vk_device.h"

namespace ttyd {

struct ShaderObjectCreator::State {
    VkDescriptorSetLayout global = VK_NULL_HANDLE;        // set 0
    VkDescriptorSetLayout empty = VK_NULL_HANDLE;         // a set a stage does not use
    VkDescriptorSetLayout banks[kShaderKindCount] = {};   // set 1 + stage
    VkPushConstantRange push{VK_SHADER_STAGE_ALL, 0, 128};
    std::vector<VkShaderEXT> objects;
};

namespace {

VkShaderStageFlagBits stage_bit(ShaderKind kind) {
    switch (kind) {
        case ShaderKind::Vertex: return VK_SHADER_STAGE_VERTEX_BIT;
        case ShaderKind::TessControl: return VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
        case ShaderKind::TessEval: return VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
        case ShaderKind::Geometry: return VK_SHADER_STAGE_GEOMETRY_BIT;
        case ShaderKind::Pixel: return VK_SHADER_STAGE_FRAGMENT_BIT;
        default: return VK_SHADER_STAGE_COMPUTE_BIT;
    }
}

}  // namespace

ShaderObjectCreator::ShaderObjectCreator() : state_(new State()) {
    NvnOptions options;
    vk_init(options);
    VkDevice device = vk().device;
    // set 0: sampled images (1D, 2D, 2D array, 3D, cube, cube array), samplers, storage images (1D, 2D, 2D array, 3D, cube as 2D array); the last binding has a variable count
    constexpr u32 kSampled = 65536, kSamplers = 4096, kStorage = 4096;
    std::array<VkDescriptorSetLayoutBinding, 12> bindings{};
    std::array<VkDescriptorBindingFlags, 12> flags{};
    for (u32 b = 0; b < 12; ++b) {
        bindings[b].binding = b;
        bindings[b].descriptorType = b < 6 ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : (b == 6 ? VK_DESCRIPTOR_TYPE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        bindings[b].descriptorCount = b < 6 ? kSampled : (b == 6 ? kSamplers : kStorage);
        bindings[b].stageFlags = VK_SHADER_STAGE_ALL;
        flags[b] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | (b == 11 ? VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT : 0);
    }
    VkDescriptorSetLayoutBindingFlagsCreateInfo binding_flags{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    binding_flags.bindingCount = static_cast<u32>(flags.size());
    binding_flags.pBindingFlags = flags.data();
    VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    info.pNext = &binding_flags;
    info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    info.bindingCount = static_cast<u32>(bindings.size());
    info.pBindings = bindings.data();
    vk_check(vkCreateDescriptorSetLayout(device, &info, nullptr, &state_->global), "vkCreateDescriptorSetLayout (global)");
    VkDescriptorSetLayoutCreateInfo empty{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    vk_check(vkCreateDescriptorSetLayout(device, &empty, nullptr, &state_->empty), "vkCreateDescriptorSetLayout (empty)");
    // set 1 + stage: the constant banks 0 and 2 to 17 as uniform buffers (null descriptors allowed: partially bound)
    for (u32 k = 0; k < kShaderKindCount; ++k) {
        std::array<VkDescriptorSetLayoutBinding, 17> banks{};
        std::array<VkDescriptorBindingFlags, 17> bank_flags{};
        u32 n = 0;
        for (u32 bank = 0; bank < 18; ++bank) {
            if (bank == 1) continue;
            banks[n].binding = bank;
            banks[n].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            banks[n].descriptorCount = 1;
            banks[n].stageFlags = stage_bit(static_cast<ShaderKind>(k));
            bank_flags[n] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
            ++n;
        }
        VkDescriptorSetLayoutBindingFlagsCreateInfo flag_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
        flag_info.bindingCount = n;
        flag_info.pBindingFlags = bank_flags.data();
        VkDescriptorSetLayoutCreateInfo bank_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        bank_info.pNext = &flag_info;
        bank_info.bindingCount = n;
        bank_info.pBindings = banks.data();
        vk_check(vkCreateDescriptorSetLayout(device, &bank_info, nullptr, &state_->banks[k]), "vkCreateDescriptorSetLayout (banks)");
    }
}

ShaderObjectCreator::~ShaderObjectCreator() {
    VkDevice device = vk().device;
    for (VkShaderEXT s : state_->objects) vkDestroyShaderEXT(device, s, nullptr);
    for (VkDescriptorSetLayout l : state_->banks) vkDestroyDescriptorSetLayout(device, l, nullptr);
    vkDestroyDescriptorSetLayout(device, state_->empty, nullptr);
    vkDestroyDescriptorSetLayout(device, state_->global, nullptr);
    delete state_;
}

bool ShaderObjectCreator::add(const std::string& hash, ShaderKind kind, const std::vector<u32>& spirv, std::string& error) {
    (void)hash;
    // the layouts a stage's pipeline layout has: set 0, empty sets up to its own, its banks
    const u32 own = 1 + static_cast<u32>(kind);
    std::array<VkDescriptorSetLayout, 8> layouts{};
    layouts[0] = state_->global;
    for (u32 s = 1; s < own; ++s) layouts[s] = state_->empty;
    layouts[own] = state_->banks[static_cast<u32>(kind)];
    VkShaderCreateInfoEXT info{VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT};
    info.stage = stage_bit(kind);
    info.nextStage = kind == ShaderKind::Vertex ? static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_FRAGMENT_BIT) : 0;
    info.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
    info.codeSize = spirv.size() * 4;
    info.pCode = spirv.data();
    info.pName = "main";
    info.setLayoutCount = own + 1;
    info.pSetLayouts = layouts.data();
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &state_->push;
    VkShaderEXT shader = VK_NULL_HANDLE;
    const auto started = std::chrono::steady_clock::now();
    const VkResult r = vkCreateShadersEXT(vk().device, 1, &info, nullptr, &shader);
    seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    if (r != VK_SUCCESS) {
        ++failed_;
        error = std::format("vkCreateShadersEXT returned {}", static_cast<int>(r));
        return false;
    }
    ++created_;
    state_->objects.push_back(shader);
    return true;
}

}  // namespace ttyd
