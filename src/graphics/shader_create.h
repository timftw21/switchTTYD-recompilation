#pragma once
// VkShaderEXT objects for translated stages on the real driver (ttyd-tool shader --translate --create), with the set layouts of the resource interface
// (shader_translate.h): set 0 the global descriptor arrays, set 1 + stage the stage's constant banks, push constants of 128 bytes. The same layouts are what M4's pipeline
// layout uses.

#include <string>
#include <vector>

#include "common/bytes.h"
#include "graphics/shader_translate.h"

namespace ttyd {

class ShaderObjectCreator {
public:
    ShaderObjectCreator();   // starts Vulkan (throws Failure naming what the machine lacks) and makes the set layouts
    ~ShaderObjectCreator();
    // Creates the shader object of one stage; false (with the driver's result in `error`) when the driver refuses it.
    bool add(const std::string& hash, ShaderKind kind, const std::vector<u32>& spirv, std::string& error);
    u64 created() const { return created_; }
    u64 failed() const { return failed_; }
    double seconds() const { return seconds_; }  // the time spent in vkCreateShadersEXT

private:
    struct State;
    State* state_;
    u64 created_ = 0, failed_ = 0;
    double seconds_ = 0;
};

}  // namespace ttyd
