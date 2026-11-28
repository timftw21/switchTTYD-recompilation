#pragma once
// VkShaderEXT objects for translated stages on the real driver (ttyd-tool shader --translate --create), with the set layouts of the resource interface
// (shader_translate.h): set 0 the global descriptor arrays, set 1 + stage the stage's constant banks, push constants of 128 bytes. The same layouts are what M4's pipeline
// layout uses.

#include <functional>
#include <string>
#include <vector>

#include "common/bytes.h"
#include "graphics/shader_translate.h"
#include "graphics/vk_device.h"

namespace ttyd {

struct ShaderSpecialization {
    u32 group[3] = {8, 8, 1};
    u32 shared_words = 8192;
};

class ShaderObjectCreator {
public:
    ShaderObjectCreator();   // starts Vulkan (throws Failure naming what the machine lacks) and makes the set layouts
    ~ShaderObjectCreator();
    // Creates the shader object of one stage; false (with the driver's result in `error`) when the driver refuses it.
    // (keep false: the object is destroyed at once, for measuring the driver's time on modules that are not needed afterwards)
    bool add(const std::string& hash, ShaderKind kind, const std::vector<u32>& spirv, std::string& error, bool keep = true);
    // Creates the object of one stage (thread-safe: the layouts are fixed at construction). The caller owns the object and says to note() how it went. A compute stage's workgroup
    // size and shared memory are given at creation (shader_translate.h: specialization constants 0 to 3); `spec` null leaves the module's defaults (8 by 8 by 1, 32 KiB).
    bool compile(ShaderKind kind, const std::vector<u32>& spirv, VkShaderEXT& shader, std::string& error, const ShaderSpecialization* spec = nullptr) const;
    // The same from the binary a driver gave for an object of this device (vkGetShaderBinaryDataEXT, kept in a file): no compile. False when the driver does not take it.
    bool compile_binary(ShaderKind kind, const void* data, u64 bytes, VkShaderEXT& shader, std::string& error) const;
    bool binary_of(VkShaderEXT shader, std::vector<u8>& out) const;  // the object's binary, for a cache file
    VkPipelineLayout pipeline_layout() const;                       // the one layout every stage is made with (the seven sets and the push constants)
    void note(bool ok, double seconds);  // counts one compile (thread-safe)
    u64 created() const { return created_; }  // the objects the driver accepted, kept or not
    u64 failed() const { return failed_; }
    double seconds() const { return seconds_; }  // the time spent in vkCreateShadersEXT (summed over threads: more than the wall time when several compile at once)
    // The seven set layouts of the interface (set 0, then the banks of vertex, tessellation control, tessellation evaluation, geometry, pixel and compute) and the push range.
    VkDescriptorSetLayout global_layout() const;
    VkDescriptorSetLayout bank_layout(u32 stage_kind) const;
    VkPushConstantRange push_range() const;

private:
    bool create(ShaderKind kind, VkShaderCodeTypeEXT code_type, const void* code, u64 bytes, VkShaderEXT& shader, std::string& error, const ShaderSpecialization* spec) const;
    struct State;
    State* state_;
    u64 created_ = 0, failed_ = 0;
    double seconds_ = 0;
};

// Up to three threads that compile modules (vkCreateShadersEXT: the driver's time is nearly all of --create and --check-flow), fed from one queue by the one thread that
// translates. A ticket numbers each module in submission order and the caller takes the results in that order, so the counts and the report do not depend on which thread was
// quick. One thread compiles in the submitting thread itself. `window` bounds the modules queued or compiling (and so the memory of the SPIR-V waiting).
class CompileQueue {
public:
    using Compile = std::function<bool(ShaderKind kind, const std::vector<u32>& spirv, VkShaderEXT& shader, std::string& error)>;
    struct Result {
        bool ok = false;
        std::string error;
        double seconds = 0;  // the driver's time on this module
        VkShaderEXT shader = VK_NULL_HANDLE;
    };
    CompileQueue(Compile compile, u32 threads, u32 window);
    ~CompileQueue();
    CompileQueue(const CompileQueue&) = delete;
    CompileQueue& operator=(const CompileQueue&) = delete;
    u64 submit(ShaderKind kind, std::vector<u32> spirv);  // blocks while `window` modules are waiting or compiling
    Result wait(u64 ticket);                              // blocks until that module is done; each ticket is waited for once
    u32 threads() const;

private:
    struct Impl;
    Impl* impl_;
};

}  // namespace ttyd
