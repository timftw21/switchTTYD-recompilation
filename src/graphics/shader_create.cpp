// VkShaderEXT creation for translated stages (shader_create.h).

#include "graphics/shader_create.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <format>
#include <map>
#include <mutex>
#include <thread>

#include "graphics/vk_device.h"

namespace ttyd {

struct ShaderObjectCreator::State {
    VkDescriptorSetLayout global = VK_NULL_HANDLE;        // set 0
    VkDescriptorSetLayout banks[kShaderKindCount] = {};   // set 1 + stage: the constant banks, visible to that stage
    VkPushConstantRange push{VK_SHADER_STAGE_ALL, 0, 128};
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    std::vector<VkShaderEXT> objects;
    std::mutex lock;  // the counters and the list of kept objects: modules are compiled from several threads (CompileQueue)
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
    // set 0: sampled images (1D, 2D, 2D array, 3D, cube, cube array), samplers, storage images (1D, 2D, 2D array, 3D, cube as 2D array), and the table of view types (binding
    // 12: one word per texture id, a storage buffer). Fixed counts (no variable count); all update-after-bind and partially bound.
    constexpr u32 kSampled = kSampledArrayCount, kSamplers = kSamplerArrayCount, kStorage = kStorageArrayCount;  // shader_translate.h (the runtime sizes its pool and null descriptors the same way)
    std::array<VkDescriptorSetLayoutBinding, 13> bindings{};
    std::array<VkDescriptorBindingFlags, 13> flags{};
    for (u32 b = 0; b < 13; ++b) {
        bindings[b].binding = b;
        bindings[b].descriptorType = b < 6 ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : (b == 6 ? VK_DESCRIPTOR_TYPE_SAMPLER : (b == 12 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE));
        bindings[b].descriptorCount = b < 6 ? kSampled : (b == 6 ? kSamplers : (b == 12 ? 1 : kStorage));
        bindings[b].stageFlags = VK_SHADER_STAGE_ALL;
        // Update-unused-while-pending: an entry no running command buffer uses may be rewritten while others run (vk_draw.cpp settle_entry waits for the ones that use it first).
        flags[b] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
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
    // the pipeline layout the draws bind descriptors with: the same seven sets and the push constants every shader object was made with
    std::array<VkDescriptorSetLayout, 1 + kShaderKindCount> layouts{};
    layouts[0] = state_->global;
    for (u32 k = 0; k < kShaderKindCount; ++k) layouts[1 + k] = state_->banks[k];
    VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout_info.setLayoutCount = static_cast<u32>(layouts.size());
    layout_info.pSetLayouts = layouts.data();
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &state_->push;
    vk_check(vkCreatePipelineLayout(device, &layout_info, nullptr, &state_->pipeline_layout), "vkCreatePipelineLayout (shader objects)");
}

ShaderObjectCreator::~ShaderObjectCreator() {
    VkDevice device = vk().device;
    vkDestroyPipelineLayout(device, state_->pipeline_layout, nullptr);
    for (VkShaderEXT s : state_->objects) vkDestroyShaderEXT(device, s, nullptr);
    for (VkDescriptorSetLayout l : state_->banks) vkDestroyDescriptorSetLayout(device, l, nullptr);
    vkDestroyDescriptorSetLayout(device, state_->global, nullptr);
    delete state_;
}

VkDescriptorSetLayout ShaderObjectCreator::global_layout() const { return state_->global; }
VkDescriptorSetLayout ShaderObjectCreator::bank_layout(u32 stage_kind) const { return state_->banks[stage_kind]; }
VkPushConstantRange ShaderObjectCreator::push_range() const { return state_->push; }

VkPipelineLayout ShaderObjectCreator::pipeline_layout() const { return state_->pipeline_layout; }

bool ShaderObjectCreator::compile(ShaderKind kind, const std::vector<u32>& spirv, VkShaderEXT& shader, std::string& error, const ShaderSpecialization* spec) const {
    return create(kind, VK_SHADER_CODE_TYPE_SPIRV_EXT, spirv.data(), spirv.size() * 4, shader, error, spec);
}

bool ShaderObjectCreator::compile_binary(ShaderKind kind, const void* data, u64 bytes, VkShaderEXT& shader, std::string& error) const {
    return create(kind, VK_SHADER_CODE_TYPE_BINARY_EXT, data, bytes, shader, error, nullptr);
}

bool ShaderObjectCreator::binary_of(VkShaderEXT shader, std::vector<u8>& out) const {
    for (;;) {
        size_t size = 0;
        if (vkGetShaderBinaryDataEXT(vk().device, shader, &size, nullptr) != VK_SUCCESS || !size) return false;
        out.resize(size);
        const auto result = vkGetShaderBinaryDataEXT(vk().device, shader, &size, out.data());
        if (result == VK_INCOMPLETE) continue;
        if (result != VK_SUCCESS || !size) return false;
        out.resize(size);
        return true;
    }
}

bool ShaderObjectCreator::create(ShaderKind kind, VkShaderCodeTypeEXT code_type, const void* code, u64 bytes, VkShaderEXT& shader, std::string& error, const ShaderSpecialization* spec) const {
    // Every stage uses the same seven set layouts, in the same order, with the same push constant range, so that a vertex and a pixel stage drawn together have compatible
    // layouts for every set (shader_translate.h: M4 binds with this one pipeline layout): set 0 the global arrays, set 1 + stage the banks of that stage.
    std::array<VkDescriptorSetLayout, 1 + kShaderKindCount> layouts{};
    layouts[0] = state_->global;
    for (u32 k = 0; k < kShaderKindCount; ++k) layouts[1 + k] = state_->banks[k];
    VkShaderCreateInfoEXT info{VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT};
    info.stage = stage_bit(kind);
    // the stages a vertex stage can be followed by: a pixel stage, or the tessellation pair (the pass-through control stage M4 makes for a tessellation evaluation stage)
    info.nextStage = kind == ShaderKind::Vertex ? static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT) : 0;
    if (kind == ShaderKind::TessControl) info.nextStage = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
    if (kind == ShaderKind::TessEval) info.nextStage = VK_SHADER_STAGE_FRAGMENT_BIT;
    info.codeType = code_type;
    info.codeSize = bytes;
    info.pCode = code;
    info.pName = "main";
    // A compute stage's workgroup size and shared memory are specialization constants (shader_translate.h: ids 0 to 2 the size, 3 the shared memory in words).
    VkSpecializationMapEntry entries[4];
    u32 values[4] = {};
    VkSpecializationInfo specialization{};
    if (spec && kind == ShaderKind::Compute && code_type == VK_SHADER_CODE_TYPE_SPIRV_EXT) {
        for (u32 i = 0; i < 4; ++i) {
            entries[i] = {i, i * 4, 4};
            values[i] = i < 3 ? spec->group[i] : spec->shared_words;
        }
        specialization.mapEntryCount = 4;
        specialization.pMapEntries = entries;
        specialization.dataSize = sizeof values;
        specialization.pData = values;
        info.pSpecializationInfo = &specialization;
    }
    // A compute shader runs 32 invocations to a subgroup, as Maxwell's warp does (the shuffles, votes and lane masks of SHFL, VOTE and S2R assume it).
    VkShaderRequiredSubgroupSizeCreateInfoEXT subgroup{VK_STRUCTURE_TYPE_SHADER_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT};
    subgroup.requiredSubgroupSize = 32;
    if (kind == ShaderKind::Compute) info.pNext = &subgroup;
    info.setLayoutCount = static_cast<u32>(layouts.size());
    info.pSetLayouts = layouts.data();
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &state_->push;
    shader = VK_NULL_HANDLE;
    const VkResult r = vkCreateShadersEXT(vk().device, 1, &info, nullptr, &shader);
    if (r != VK_SUCCESS) {
        error = std::format("vkCreateShadersEXT returned {}", static_cast<int>(r));
        return false;
    }
    return true;
}

void ShaderObjectCreator::note(bool ok, double seconds) {
    std::lock_guard lock(state_->lock);
    (ok ? created_ : failed_) += 1;
    seconds_ += seconds;
}

bool ShaderObjectCreator::add(const std::string& hash, ShaderKind kind, const std::vector<u32>& spirv, std::string& error, bool keep) {
    (void)hash;
    VkShaderEXT shader = VK_NULL_HANDLE;
    const auto started = std::chrono::steady_clock::now();
    const bool ok = compile(kind, spirv, shader, error);
    note(ok, std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
    if (!ok) return false;
    if (keep) {
        std::lock_guard lock(state_->lock);
        state_->objects.push_back(shader);
    } else {
        vkDestroyShaderEXT(vk().device, shader, nullptr);
    }
    return true;
}

// ---- the compile queue ---------------------------------------------------------------------------------------------------------------------------------------

struct CompileQueue::Impl {
    Compile compile;
    u32 threads = 1, window = 8;
    std::mutex lock;
    std::condition_variable work_ready, space_free, result_ready;
    struct Job {
        u64 ticket;
        ShaderKind kind;
        std::vector<u32> spirv;
    };
    std::deque<Job> jobs;
    std::map<u64, Result> results;
    u64 next_ticket = 0;
    u32 in_flight = 0;  // queued or compiling
    bool stop = false;
    std::vector<std::thread> workers;

    Result run(const Job& job) {
        Result r;
        const auto started = std::chrono::steady_clock::now();
        r.ok = compile(job.kind, job.spirv, r.shader, r.error);
        r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        return r;
    }
    void work() {
        std::unique_lock guard(lock);
        for (;;) {
            work_ready.wait(guard, [&] { return stop || !jobs.empty(); });
            if (jobs.empty()) return;  // stopped, and nothing left
            Job job = std::move(jobs.front());
            jobs.pop_front();
            guard.unlock();
            Result r = run(job);
            guard.lock();
            results[job.ticket] = std::move(r);
            --in_flight;
            result_ready.notify_all();
            space_free.notify_all();
        }
    }
};

CompileQueue::CompileQueue(Compile compile, u32 threads, u32 window) : impl_(new Impl()) {
    impl_->compile = std::move(compile);
    impl_->threads = std::clamp<u32>(threads, 1, 3);  // the user's limit: the build's three jobs
    impl_->window = std::max<u32>(window, impl_->threads);
    if (impl_->threads > 1)
        for (u32 i = 0; i < impl_->threads; ++i) impl_->workers.emplace_back([this] { impl_->work(); });
}

CompileQueue::~CompileQueue() {
    {
        std::lock_guard guard(impl_->lock);
        impl_->stop = true;
    }
    impl_->work_ready.notify_all();
    for (std::thread& t : impl_->workers) t.join();
    delete impl_;
}

u32 CompileQueue::threads() const { return impl_->threads; }

u64 CompileQueue::submit(ShaderKind kind, std::vector<u32> spirv) {
    Impl::Job job{0, kind, std::move(spirv)};
    if (impl_->threads == 1) {  // compiled right here
        job.ticket = impl_->next_ticket++;
        Result r = impl_->run(job);
        std::lock_guard guard(impl_->lock);
        impl_->results[job.ticket] = std::move(r);
        return job.ticket;
    }
    std::unique_lock guard(impl_->lock);
    impl_->space_free.wait(guard, [&] { return impl_->in_flight < impl_->window; });
    job.ticket = impl_->next_ticket++;
    ++impl_->in_flight;
    impl_->jobs.push_back(std::move(job));
    const u64 ticket = impl_->next_ticket - 1;
    impl_->work_ready.notify_one();
    return ticket;
}

CompileQueue::Result CompileQueue::wait(u64 ticket) {
    std::unique_lock guard(impl_->lock);
    impl_->result_ready.wait(guard, [&] { return impl_->results.contains(ticket); });
    Result r = std::move(impl_->results[ticket]);
    impl_->results.erase(ticket);
    return r;
}

}  // namespace ttyd
