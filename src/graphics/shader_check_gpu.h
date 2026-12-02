#pragma once
// The GPU side of the shader check tools (shader_alu_check.cpp: --check-alu, --check-mem, --check-tex and --check-flow): the real interface of shader_translate.h (set 0 the
// global descriptor arrays, set 1 + stage the constant banks, here set 6 for the compute stage the tests run as), plus set 7, one storage buffer the translator's test mode
// loads the registers from and stores them to (TranslateOptions::alu_test). A compute module of 32 invocations per workgroup is made into a shader object (subgroup size 32 required), bound, dispatched and
// waited for. Single-threaded; nothing here is used by the game.

#include <array>
#include <functional>
#include <string>
#include <vector>

#include "graphics/shader_create.h"
#include "graphics/vk_device.h"

namespace ttyd {

class CheckGpu {
public:
    CheckGpu();
    ~CheckGpu();
    CheckGpu(const CheckGpu&) = delete;
    CheckGpu& operator=(const CheckGpu&) = delete;

    struct Buffer {
        VkBuffer buffer = VK_NULL_HANDLE;
        VmaAllocation allocation = nullptr;
        void* mapped = nullptr;
        u64 size = 0;
        u64 address = 0;  // the device address (VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)
    };
    Buffer make_buffer(u64 size);  // host visible, mapped, coherent enough for the checks (flushed and invalidated around a dispatch), usable as storage and uniform buffer
    void destroy(Buffer& buffer);

    u32* test_words() { return static_cast<u32*>(test_.mapped); }
    // The push constants of the interface (128 bytes, shader_translate.h): all zero unless a check sets words, and pushed before every dispatch (a module that reads a word nothing pushed would
    // read whatever the last command left). The internal-resolution words are 6 (the run's scale N), 7 (the pass scale) and 10 (the sub-dispatch offset): 0 in a word that was never set means 1x.
    void set_push_word(u32 index, u32 value) { push_[index] = value; }
    u32* bank_words(u32 bank) { return static_cast<u32*>(banks_[bank].mapped); }  // 16384 words; banks 0 and 2 to 17
    static constexpr u64 kTestWords = 1u << 20;

    // set 0: the global descriptor arrays (binding = the dimension index of shader_translate.h)
    void write_sampled(u32 dim, u32 index, VkImageView view);
    void write_sampler(u32 index, VkSampler sampler);
    void write_storage_image(u32 dim, u32 index, VkImageView view);
    void write_type_table(const Buffer& table);

    // Makes the shader object of `spirv` (a compute module of the check tools), runs it over `groups` workgroups of 32 and waits; false (with the driver's answer) when the
    // driver refuses the module.
    bool run(const std::vector<u32>& spirv, u32 groups, std::string& error);
    // The same in three steps, so that modules can be compiled on other threads while this one runs the earlier ones: compile (thread-safe), dispatch and wait (one thread at a time),
    // release.
    bool compile(const std::vector<u32>& spirv, VkShaderEXT& shader, std::string& error) const;
    bool dispatch(VkShaderEXT shader, u32 groups, std::string& error);
    void release(VkShaderEXT shader);
    void immediate(const std::function<void(VkCommandBuffer)>& record);  // one command buffer of setup work, waited for

    ShaderObjectCreator& layouts() { return creator_; }
    double compile_seconds() const { return compile_seconds_; }  // the time the driver spent in vkCreateShadersEXT for the modules of run()

private:
    ShaderObjectCreator creator_;  // starts Vulkan and owns the set layouts of the interface
    VkDescriptorSetLayout test_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool global_pool_ = VK_NULL_HANDLE, small_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet global_set_ = VK_NULL_HANDLE, bank_set_ = VK_NULL_HANDLE, test_set_ = VK_NULL_HANDLE;
    Buffer test_, banks_[18];
    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    double compile_seconds_ = 0;
    std::array<u32, 32> push_{};
};

}  // namespace ttyd
