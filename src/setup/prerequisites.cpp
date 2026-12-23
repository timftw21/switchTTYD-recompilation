// What Paper Mache needs to build, how to tell whether it is there, and how to install it (setup.h).
#include "setup/setup.h"

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan_core.h>

#include <intrin.h>
#include <immintrin.h>
#include <shellapi.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <memory>

namespace setup {

const wchar_t* const kRepositoryUrl = L"https://github.com/timftw21/switchTTYD-recompilation.git";
const wchar_t* const kGameFolder = L"Paper Mario The Thousand Year Door";

// ---- pins
//
// To move a pin: GitHub release assets give their SHA-256 in the API (gh api repos/llvm/llvm-project/releases/tags/llvmorg-X.Y.Z, "digest"; the same for
// git-for-windows/git), and LunarG gives the SDK's at https://vulkan.lunarg.com/sdk/sha/<version>/windows/vulkansdk-windows-X64-<version>.exe.json. Then run
// PaperMacheSetup.exe --download-only <folder>, which downloads each one and checks it. Visual Studio's bootstrapper is Microsoft's evergreen link for the 2026
// (version 18) stable channel: it always installs the newest 2026 build tools, and is checked by its Microsoft signature.
const std::vector<Pin>& pins() {
    static const std::vector<Pin> list = {
        {L"vs", L"Visual Studio 2026 Build Tools", L"(newest)", L"https://aka.ms/vs/18/stable/vs_buildtools.exe", L"vs_BuildTools.exe", nullptr,
         L"Microsoft Corporation", 3ull << 30, 8ull << 30, L"Visual Studio Build Tools", L"https://go.microsoft.com/fwlink/?LinkId=2327714"},
        {L"llvm", L"Clang/LLVM", L"23.1.7", L"https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.7/LLVM-23.1.7-win64.msi",
         L"LLVM-23.1.7-win64.msi", "cd0b22824b56c238f1049d87d62e849469b1cc8e8101b594e1d96d66d12ddbac", nullptr, 639592177, 4ull << 30, L"LLVM",
         L"https://github.com/llvm/llvm-project/blob/main/LICENSE.TXT"},
        {L"vulkan", L"Vulkan SDK", L"1.4.363.1", L"https://sdk.lunarg.com/sdk/download/1.4.363.1/windows/vulkansdk-windows-X64-1.4.363.1.exe",
         L"vulkansdk-windows-X64-1.4.363.1.exe", "c02932bd9a968b22d404536108adaacac908c081cd6b0113f5bfefc523dd0a6a", nullptr, 303066832, 1ull << 30,
         L"the Vulkan SDK", L"https://vulkan.lunarg.com/license/"},
        {L"git", L"Git", L"2.56.1.2", L"https://github.com/git-for-windows/git/releases/download/v2.56.1.windows.2/Git-2.56.1.2-64-bit.exe",
         L"Git-2.56.1.2-64-bit.exe", "4666c08263a3d9e2b2631cc27a4b4b4fac67ce9815470b8fe10219dc09bd8b1f", nullptr, 75244576, 400ull << 20, L"Git",
         L"https://github.com/git-for-windows/git/blob/main/COPYING"},
    };
    return list;
}

const Pin* find_pin(std::wstring_view key) {
    for (const Pin& pin : pins())
        if (key == pin.key) return &pin;
    return nullptr;
}

// What the build needs (README.md, "What you need"; CMakeLists.txt checks the same).
static const Version kMinVs{18}, kMinLlvm{23}, kMinVulkan{1, 4}, kMinCmake{3, 30};
// Visual Studio's parts: the MSVC libraries clang-cl links against, the Windows SDK, and CMake with Ninja (Build.cmd's vcvars puts both on PATH).
static const wchar_t* const kVsComponents[] = {
    L"Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
    L"Microsoft.VisualStudio.Component.Windows11SDK.26100",
    L"Microsoft.VisualStudio.Component.VC.CMake.Project",
};
static const wchar_t* const kVsWorkload = L"Microsoft.VisualStudio.Workload.VCTools";

const char* state_name(State state) {
    switch (state) {
    case State::Ready: return "ready";
    case State::Missing: return "missing";
    case State::Outdated: return "outdated";
    case State::Incomplete: return "incomplete";
    case State::Problem: return "problem";
    case State::Warning: return "warning";
    }
    return "?";
}

const Check* Report::find(std::wstring_view key) const {
    for (const Check& check : checks)
        if (check.key == key) return &check;
    return nullptr;
}

Check* Report::find(std::wstring_view key) {
    for (Check& check : checks)
        if (check.key == key) return &check;
    return nullptr;
}

bool Report::ready() const {
    for (const Check& check : checks) {
        if (check.state == State::Problem) return false;
        if (check.fix != Fix::None) return false;
    }
    return true;
}

// The elevated helper keeps its files beside its job, in the folder of the user who started Setup, even when another account approved the prompt.
static std::wstring g_setup_folder;
std::wstring setup_folder() { return g_setup_folder.empty() ? join(local_app_data(), L"PaperMacheSetup") : g_setup_folder; }
std::wstring log_path() { return join(setup_folder(), L"setup-log.txt"); }
static std::wstring downloads_folder() { return join(setup_folder(), L"downloads"); }
static std::wstring logs_folder() { return join(setup_folder(), L"logs"); }

// ---- Visual Studio

std::vector<VsInstance> parse_vswhere(std::string_view text) {
    std::vector<VsInstance> instances;
    size_t start = 0;
    while (start < text.size()) {
        size_t end = text.find('\n', start);
        if (end == std::string_view::npos) end = text.size();
        std::string_view line = text.substr(start, end - start);
        start = end + 1;
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        const size_t colon = line.find(": ");
        if (colon == std::string_view::npos) continue;
        const std::string_view key = line.substr(0, colon);
        const std::wstring value = wide(line.substr(colon + 2));
        if (key == "instanceId") instances.emplace_back();
        if (instances.empty()) continue;
        VsInstance& instance = instances.back();
        if (key == "installationPath") instance.path = value;
        else if (key == "displayName") instance.name = value;
        else if (key == "installationVersion") instance.version = value;
        else if (key == "catalog_productDisplayVersion") instance.display_version = value;
    }
    std::erase_if(instances, [](const VsInstance& instance) { return instance.path.empty(); });
    return instances;
}

static std::wstring vswhere_path() { return join(program_files_x86(), L"Microsoft Visual Studio\\Installer\\vswhere.exe"); }

// Every Visual Studio with the C++ x64 tools, newest first.
static std::vector<VsInstance> vs_instances() {
    const std::wstring vswhere = vswhere_path();
    if (!file_exists(vswhere)) return {};
    const ProcessResult result =
        run(quote(vswhere) + L" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -format text -utf8 -nologo -sort", 60000);
    if (!result.started || result.exit_code != 0) return {};
    return parse_vswhere(result.output);
}

static std::wstring vs_cmake(const VsInstance& instance) { return join(instance.path, L"Common7\\IDE\\CommonExtensions\\Microsoft\\CMake\\CMake\\bin\\cmake.exe"); }
static std::wstring vs_ninja(const VsInstance& instance) { return join(instance.path, L"Common7\\IDE\\CommonExtensions\\Microsoft\\CMake\\Ninja\\ninja.exe"); }

// The newest Windows 10/11 SDK with the x64 libraries clang-cl links, as "10.0.26100.0"; empty if none.
static std::wstring windows_sdk() {
    std::wstring root = registry_string(HKEY_LOCAL_MACHINE, L"SOFTWARE\\Microsoft\\Windows Kits\\Installed Roots", L"KitsRoot10", true);
    if (root.empty()) root = join(program_files_x86(), L"Windows Kits\\10");
    const std::wstring lib = join(root, L"Lib");
    WIN32_FIND_DATAW data;
    const HANDLE find = FindFirstFileW(join(lib, L"10.*").c_str(), &data);
    if (find == INVALID_HANDLE_VALUE) return {};
    std::wstring best;
    do {
        if (!(data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) continue;
        const std::wstring dir = join(lib, data.cFileName);
        if (!file_exists(join(dir, L"um\\x64\\kernel32.lib")) || !file_exists(join(dir, L"ucrt\\x64\\ucrt.lib"))) continue;
        if (best.empty() || compare_versions(parse_version(data.cFileName), parse_version(best)) > 0) best = data.cFileName;
    } while (FindNextFileW(find, &data));
    FindClose(find);
    return best;
}

static Version tool_version(const std::wstring& exe, const char* marker) {
    if (exe.empty() || !file_exists(exe)) return {};
    const ProcessResult result = run(quote(exe) + L" --version", 30000);
    if (!result.started) return {};
    const size_t at = result.output.find(marker);
    if (at == std::string::npos) return {};
    return parse_version(wide(std::string_view(result.output).substr(at, 200)));
}

// "Visual Studio Community 2026" 18.12.1 as "Community 2026 18.12.1": the row already says Visual Studio.
static std::wstring short_vs_name(const VsInstance& instance) {
    std::wstring name = instance.name;
    if (name.rfind(L"Visual Studio ", 0) == 0) name.erase(0, 14);
    return name + L" " + instance.display_version;
}

static Check check_vs(const std::wstring& path) {
    Check check{L"vs", L"Visual Studio 2026 C++ tools"};
    check.detail = L"The MSVC libraries that clang-cl links against, the Windows SDK, and CMake and Ninja (Visual Studio's own copies).";
    const Pin& pin = *find_pin(L"vs");
    std::vector<VsInstance> all = vs_instances(), current;
    for (const VsInstance& instance : all)
        if (compare_versions(parse_version(instance.version), kMinVs) >= 0) current.push_back(instance);

    const std::wstring cmake = find_on_path(path, L"cmake.exe");
    const bool standalone_cmake = !cmake.empty() && compare_versions(tool_version(cmake, "version"), kMinCmake) >= 0 && !find_on_path(path, L"ninja.exe").empty();
    const std::wstring sdk = windows_sdk();
    for (const VsInstance& instance : current) {
        const bool has_cmake = standalone_cmake || (file_exists(vs_cmake(instance)) && file_exists(vs_ninja(instance)));
        if (!has_cmake || sdk.empty()) continue;
        check.state = State::Ready;
        check.found = short_vs_name(instance) + L", SDK " + sdk;
        check.detail += L" Found in " + instance.path + L".";
        return check;
    }
    if (!current.empty()) {
        const VsInstance& instance = current.front();
        const bool has_cmake = standalone_cmake || (file_exists(vs_cmake(instance)) && file_exists(vs_ninja(instance)));
        std::wstring missing = !has_cmake && sdk.empty() ? L"CMake and the Windows SDK" : !has_cmake ? L"CMake" : L"the Windows SDK";
        // The Build Tools go in beside it, with everything: changing another edition's install from the command line has no documented way to wait for it
        // to finish. Build.cmd picks the install that has CMake.
        check.state = State::Incomplete;
        check.found = short_vs_name(instance) + L", without " + missing;
        check.action = L"Install Build Tools (about " + format_bytes(pin.download_size) + L")";
        check.detail += L" " + instance.path + L" lacks " + missing + L", so Setup installs the Build Tools beside it, with everything.";
        check.fix = Fix::Install;
        check.download = pin.download_size;
        check.disk = pin.disk_size;
        return check;
    }
    check.state = all.empty() ? State::Missing : State::Outdated;
    check.found = all.empty() ? L"Not installed" : short_vs_name(all.front()) + L" (2026 is needed)";
    check.action = L"Install Build Tools (about " + format_bytes(pin.download_size) + L")";
    check.fix = Fix::Install;
    check.download = pin.download_size;
    check.disk = pin.disk_size;
    return check;
}

// ---- LLVM, the Vulkan SDK and Git

static std::wstring llvm_bin() { return join(program_files(), L"LLVM\\bin"); }

static Check check_llvm(const std::wstring& path) {
    Check check{L"llvm", L"Clang/LLVM 23 or newer"};
    check.detail = L"clang-cl compiles the game's translated code, LLD links it, and LLVM-C disassembles it while it is translated.";
    const Pin& pin = *find_pin(L"llvm");
    const std::wstring on_path = find_on_path(path, L"clang-cl.exe");
    const Version path_version = tool_version(on_path, "version");
    const std::wstring installed = join(llvm_bin(), L"clang-cl.exe");
    const Version installed_version = tool_version(installed, "version");
    auto install = [&](State state, const std::wstring& found) {
        check.state = state;
        check.found = found;
        check.action = L"Install " + std::wstring(pin.version) + L" (" + format_bytes(pin.download_size) + L")";
        check.fix = Fix::Install;
        check.download = pin.download_size;
        check.disk = pin.disk_size;
    };
    auto complete = [](const std::wstring& dir) {
        return file_exists(join(dir, L"lld-link.exe")) && file_exists(join(dir, L"LLVM-C.dll"));
    };
    if (!path_version.empty() && compare_versions(path_version, kMinLlvm) >= 0) {
        const std::wstring dir = parent_path(on_path);
        if (!complete(dir)) {
            install(State::Incomplete, version_text(path_version) + L" in " + dir + L", without LLD or LLVM-C");
            return check;
        }
        check.found = version_text(path_version) + L" in " + dir;
        return check;
    }
    if (!installed_version.empty() && compare_versions(installed_version, kMinLlvm) >= 0) {
        if (!complete(llvm_bin())) {
            install(State::Incomplete, version_text(installed_version) + L" in " + llvm_bin() + L", without LLD or LLVM-C");
            return check;
        }
        if (on_path.empty()) {
            check.state = State::Incomplete;
            check.found = version_text(installed_version) + L", not on PATH";
            check.action = L"Add it to PATH";
            check.fix = Fix::LlvmPath;
            return check;
        }
        check.state = State::Problem;
        check.found = L"clang-cl " + version_text(path_version) + L" comes first on PATH (" + parent_path(on_path) + L")";
        check.action = L"Fix the PATH order";
        check.detail += L" An older clang-cl is found first on PATH, so the build would use it. Remove its folder from PATH, or move " + llvm_bin() +
                        L" before it (Windows Settings, Edit the system environment variables).";
        return check;
    }
    const Version old = !path_version.empty() ? path_version : installed_version;
    install(old.empty() ? State::Missing : State::Outdated, old.empty() ? L"Not installed" : version_text(old) + L" (23 or newer is needed)");
    return check;
}

static std::wstring vulkan_sdk_root() {
    wchar_t windows[MAX_PATH] = {};
    GetWindowsDirectoryW(windows, MAX_PATH);
    return std::wstring(windows, 2) + L"\\VulkanSDK";
}

static bool vulkan_sdk_usable(const std::wstring& dir) {
    return !dir.empty() && file_exists(join(dir, L"Bin\\glslc.exe")) && compare_versions(parse_version(dir.substr(dir.find_last_of(L"\\/") + 1)), kMinVulkan) >= 0;
}

// The newest usable SDK under C:\VulkanSDK, for when VULKAN_SDK is not set.
static std::wstring newest_vulkan_sdk() {
    const std::wstring root = vulkan_sdk_root();
    WIN32_FIND_DATAW data;
    const HANDLE find = FindFirstFileW(join(root, L"*").c_str(), &data);
    if (find == INVALID_HANDLE_VALUE) return {};
    std::wstring best;
    do {
        const std::wstring dir = join(root, data.cFileName);
        if (!(data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || !vulkan_sdk_usable(dir)) continue;
        if (best.empty() || compare_versions(parse_version(data.cFileName), parse_version(best.substr(root.size() + 1))) > 0) best = dir;
    } while (FindNextFileW(find, &data));
    FindClose(find);
    return best;
}

static Check check_vulkan() {
    Check check{L"vulkan", L"Vulkan SDK 1.4 or newer"};
    check.detail = L"Its glslc compiles Paper Mache's own compute shaders while it builds. The build finds it through VULKAN_SDK.";
    const Pin& pin = *find_pin(L"vulkan");
    const std::wstring sdk = fresh_env(L"VULKAN_SDK");
    const std::wstring sdk_name = sdk.substr(sdk.find_last_of(L"\\/") + 1);
    if (vulkan_sdk_usable(sdk)) {
        check.found = version_text(parse_version(sdk_name)) + L" in " + sdk;
        return check;
    }
    const std::wstring other = newest_vulkan_sdk();
    if (!other.empty()) {
        check.state = State::Incomplete;
        check.found = version_text(parse_version(other.substr(other.find_last_of(L'\\') + 1))) + (sdk.empty() ? L", VULKAN_SDK not set" : L", VULKAN_SDK points elsewhere");
        check.action = L"Set VULKAN_SDK";
        check.detail += L" Setup sets it to " + other + L" for you.";
        check.fix = Fix::VulkanEnv;
        return check;
    }
    check.state = sdk.empty() ? State::Missing : State::Outdated;
    check.found = sdk.empty() ? L"Not installed" : sdk_name + L" (1.4 or newer is needed)";
    check.action = L"Install " + std::wstring(pin.version) + L" (" + format_bytes(pin.download_size) + L")";
    check.fix = Fix::Install;
    check.download = pin.download_size;
    check.disk = pin.disk_size;
    return check;
}

static std::wstring find_git(const std::wstring& path) {
    std::wstring git = find_on_path(path, L"git.exe");
    if (git.empty() && file_exists(join(program_files(), L"Git\\cmd\\git.exe"))) git = join(program_files(), L"Git\\cmd\\git.exe");
    return git;
}

static Check check_git(const std::wstring& path) {
    Check check{L"git", L"Git"};
    check.detail = L"Gets Paper Mache's source code and its updates.";
    const Pin& pin = *find_pin(L"git");
    const std::wstring git = find_on_path(path, L"git.exe");
    if (!git.empty()) {
        check.found = version_text(tool_version(git, "version")) + L" in " + parent_path(git);
        return check;
    }
    check.state = file_exists(join(program_files(), L"Git\\cmd\\git.exe")) ? State::Incomplete : State::Missing;
    check.found = check.state == State::Incomplete ? L"Installed, not on PATH" : L"Not installed";
    check.action = L"Install " + std::wstring(pin.version) + L" (" + format_bytes(pin.download_size) + L")";
    check.fix = Fix::Install;
    check.download = pin.download_size;
    check.disk = pin.disk_size;
    return check;
}

// ---- the PC

static Check check_windows() {
    Check check{L"windows", L"Windows"};
    check.detail = L"Paper Mache is built and tested on Windows 11 x64.";
    RTL_OSVERSIONINFOW info{sizeof info};
    using RtlGetVersion = LONG(WINAPI*)(RTL_OSVERSIONINFOW*);
    if (const auto get = reinterpret_cast<RtlGetVersion>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "RtlGetVersion")))) get(&info);
    USHORT process_machine = 0, native_machine = 0;
    IsWow64Process2(GetCurrentProcess(), &process_machine, &native_machine);
    const bool x64 = native_machine == IMAGE_FILE_MACHINE_AMD64;
    const std::wstring display = registry_string(HKEY_LOCAL_MACHINE, L"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion", L"DisplayVersion");
    check.found = std::wstring(info.dwBuildNumber >= 22000 ? L"Windows 11" : L"Windows 10") + (display.empty() ? L"" : L" " + display) + L" (build " +
                  std::to_wstring(info.dwBuildNumber) + L"), " + (x64 ? L"x64" : native_machine == IMAGE_FILE_MACHINE_ARM64 ? L"ARM64" : L"not x64");
    if (!x64) {
        check.state = State::Problem;
        check.action = L"Needs an x64 PC";
    } else if (info.dwBuildNumber < 22000) {
        check.state = State::Warning;
        check.action = L"Windows 11 recommended";
    }
    return check;
}

__attribute__((target("xsave"))) static unsigned long long xcr0() { return _xgetbv(0); }

static Check check_processor() {
    Check check{L"cpu", L"Processor"};
    check.detail = L"The game is compiled for x86-64-v3: AVX2, FMA, BMI1/2, F16C, LZCNT and MOVBE (Intel Haswell, AMD Zen and later). Installation also requires AES-NI.";
    int regs[4] = {};
    char brand[49] = {};
    __cpuid(regs, static_cast<int>(0x80000000));
    if (static_cast<unsigned>(regs[0]) >= 0x80000004) {
        for (int i = 0; i < 3; ++i) {
            __cpuid(regs, static_cast<int>(0x80000002 + i));
            memcpy(brand + i * 16, regs, 16);
        }
    }
    std::wstring name = trim(wide(brand));
    __cpuid(regs, 0);
    const int max_leaf = regs[0];
    __cpuid(regs, 1);
    const unsigned ecx1 = static_cast<unsigned>(regs[2]);
    unsigned ebx7 = 0;
    if (max_leaf >= 7) {
        __cpuidex(regs, 7, 0);
        ebx7 = static_cast<unsigned>(regs[1]);
    }
    __cpuid(regs, static_cast<int>(0x80000001));
    const unsigned ecx81 = static_cast<unsigned>(regs[2]);
    std::vector<const wchar_t*> missing;
    const bool osxsave = ecx1 & (1u << 27);
    const bool avx_state = osxsave && (xcr0() & 6) == 6;
    if (!(ecx1 & (1u << 25))) missing.push_back(L"AES-NI");
    if (!(ecx1 & (1u << 28)) || !avx_state) missing.push_back(L"AVX");
    if (!(ebx7 & (1u << 5)) || !avx_state) missing.push_back(L"AVX2");
    if (!(ecx1 & (1u << 12))) missing.push_back(L"FMA");
    if (!(ebx7 & (1u << 3))) missing.push_back(L"BMI1");
    if (!(ebx7 & (1u << 8))) missing.push_back(L"BMI2");
    if (!(ecx1 & (1u << 29))) missing.push_back(L"F16C");
    if (!(ecx1 & (1u << 22))) missing.push_back(L"MOVBE");
    if (!(ecx81 & (1u << 5))) missing.push_back(L"LZCNT");
    if (name.empty()) name = L"x64 processor";
    if (missing.empty()) {
        check.found = name;
        return check;
    }
    std::wstring list;
    for (size_t i = 0; i < missing.size(); ++i) list += (i ? L", " : L"") + std::wstring(missing[i]);
    check.state = State::Problem;
    check.found = name + L", without " + list;
    check.action = L"Cannot run the game";
    check.detail += L" This processor lacks " + list + L", so the game cannot run on it.";
    return check;
}

static Check check_graphics() {
    Check check{L"gpu", L"Graphics driver"};
    check.detail = L"The game draws with Vulkan 1.3 and shader objects (VK_EXT_shader_object). A current driver from your graphics card's maker has both.";
    check.state = State::Problem;
    check.action = L"Update the graphics driver";
    const std::unique_ptr<std::remove_pointer_t<HMODULE>, decltype(&FreeLibrary)> loader(
        LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32), FreeLibrary);
    if (!loader) {
        check.found = L"No Vulkan driver";
        return check;
    }
    const auto get_instance_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(reinterpret_cast<void*>(GetProcAddress(loader.get(), "vkGetInstanceProcAddr")));
    const auto create_instance = get_instance_proc ? reinterpret_cast<PFN_vkCreateInstance>(get_instance_proc(nullptr, "vkCreateInstance")) : nullptr;
    VkInstance instance = nullptr;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "Paper Mache Setup";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo create{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    create.pApplicationInfo = &app;
    if (!create_instance || create_instance(&create, nullptr, &instance) != VK_SUCCESS) {
        check.found = L"Vulkan 1.3 is not available";
        return check;
    }
    const auto enumerate_devices = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(get_instance_proc(instance, "vkEnumeratePhysicalDevices"));
    const auto properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(get_instance_proc(instance, "vkGetPhysicalDeviceProperties"));
    const auto extensions = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(get_instance_proc(instance, "vkEnumerateDeviceExtensionProperties"));
    const auto destroy = reinterpret_cast<PFN_vkDestroyInstance>(get_instance_proc(instance, "vkDestroyInstance"));
    uint32_t count = 0;
    const bool counted = enumerate_devices(instance, &count, nullptr) == VK_SUCCESS;
    std::vector<VkPhysicalDevice> devices(counted ? count : 0);
    if (!counted || (count && enumerate_devices(instance, &count, devices.data()) != VK_SUCCESS)) {
        destroy(instance, nullptr);
        check.found = L"Could not list Vulkan graphics cards";
        return check;
    }
    devices.resize(count);
    int best_score = -1;
    std::wstring best, fallback;
    for (VkPhysicalDevice device : devices) {
        VkPhysicalDeviceProperties props{};
        properties(device, &props);
        uint32_t extension_count = 0;
        if (extensions(device, nullptr, &extension_count, nullptr) != VK_SUCCESS) {
            fallback = L"Could not list Vulkan device extensions";
            continue;
        }
        std::vector<VkExtensionProperties> list(extension_count);
        if (extension_count && extensions(device, nullptr, &extension_count, list.data()) != VK_SUCCESS) {
            fallback = L"Could not list Vulkan device extensions";
            continue;
        }
        list.resize(extension_count);
        const bool shader_object = std::any_of(list.begin(), list.end(), [](const VkExtensionProperties& e) { return strcmp(e.extensionName, "VK_EXT_shader_object") == 0; });
        const bool api13 = props.apiVersion >= VK_API_VERSION_1_3;
        const std::wstring text = wide(props.deviceName) + L" (Vulkan " + std::to_wstring(VK_API_VERSION_MAJOR(props.apiVersion)) + L"." +
                                  std::to_wstring(VK_API_VERSION_MINOR(props.apiVersion)) + L"." + std::to_wstring(VK_API_VERSION_PATCH(props.apiVersion)) + L")";
        if (!api13 || !shader_object) {
            if (fallback.empty()) fallback = text + (api13 ? L", without shader objects" : L", Vulkan 1.3 is needed");
            continue;
        }
        const int score = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2 : props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 1 : 0;
        if (score > best_score) best_score = score, best = text;
    }
    destroy(instance, nullptr);
    if (!best.empty()) {
        check.state = State::Ready;
        check.found = best;
        check.action.clear();
    } else {
        check.found = fallback.empty() ? L"No Vulkan graphics card found" : fallback;
    }
    return check;
}

void update_disk_check(Report& report, const std::wstring& source_dir, const std::vector<std::wstring>& selected) {
    Check* check = report.find(L"disk");
    if (!check) {
        report.checks.push_back(Check{L"disk", L"Disk space"});
        check = &report.checks.back();
    }
    check->detail = L"The tools go on the system drive. The source folder needs about 20 GB for your game files, the unpacked game and the build.";
    uint64_t tools = 0;
    for (const Check& other : report.checks)
        if (other.fix != Fix::None && std::find(selected.begin(), selected.end(), other.key) != selected.end()) tools += other.disk;
    const std::wstring system_drive = program_files().substr(0, 2);
    const std::wstring source_drive = source_dir.size() >= 2 ? source_dir.substr(0, 2) : system_drive;
    const bool same = CompareStringOrdinal(system_drive.c_str(), 2, source_drive.c_str(), 2, TRUE) == CSTR_EQUAL;
    const uint64_t source_need = 20ull << 30;
    const uint64_t system_free = free_bytes(system_drive + L"\\"), source_free = free_bytes(source_dir.empty() ? system_drive + L"\\" : source_dir);
    check->found = system_drive + L" " + format_bytes(system_free) + L" free";
    if (!same) check->found += L", " + source_drive + L" " + format_bytes(source_free) + L" free";
    std::wstring short_of;
    if (same && system_free < tools + source_need) short_of = L"about " + format_bytes(tools + source_need) + L" is needed on " + system_drive;
    if (!same && system_free < tools) short_of = L"about " + format_bytes(tools) + L" is needed on " + system_drive;
    if (!same && source_free < source_need) short_of += (short_of.empty() ? L"" : L"; ") + std::wstring(L"about 20 GB is needed on ") + source_drive;
    check->state = short_of.empty() ? State::Ready : State::Warning;
    check->action = short_of.empty() ? L"" : L"Free up space";
    if (!short_of.empty()) check->detail += L" Free up space: " + short_of + L".";
}

Report detect(const std::wstring& source_dir) {
    Report report;
    const std::wstring path = fresh_path();
    report.checks.push_back(check_vs(path));
    report.checks.push_back(check_llvm(path));
    report.checks.push_back(check_vulkan());
    report.checks.push_back(check_git(path));
    report.checks.push_back(check_windows());
    report.checks.push_back(check_processor());
    report.checks.push_back(check_graphics());
    std::vector<std::wstring> all;
    for (const Check& check : report.checks)
        if (check.fix != Fix::None) all.push_back(check.key);
    update_disk_check(report, source_dir, all);
    return report;
}

std::vector<std::wstring> unusable_tools(const Report& report, const std::vector<std::wstring>& keys) {
    std::vector<std::wstring> names;
    for (const std::wstring& key : keys) {
        const Check* check = report.find(key);
        if (!check || check->fix != Fix::None || check->state == State::Problem) names.push_back(check ? check->name : key);
    }
    return names;
}

// ---- the source

static bool is_source(const std::wstring& dir) { return file_exists(join(dir, L"Install.cmd")) && file_exists(join(dir, L"CMakeLists.txt")); }

bool is_checkout(const std::wstring& dir) { return is_source(dir) && directory_exists(join(dir, L".git")); }

std::wstring default_source_dir() {
    std::wstring dir = parent_path(self_path());
    for (int i = 0; i < 4 && !dir.empty(); ++i, dir = parent_path(dir))
        if (is_source(dir)) return dir;
    wchar_t windows[MAX_PATH] = {};
    GetWindowsDirectoryW(windows, MAX_PATH);
    return std::wstring(windows, 2) + L"\\switchTTYD-recompilation";
}

// ---- the elevated steps

namespace {

struct Step {
    std::wstring verb;  // install
    std::wstring key;
    std::wstring file;  // the download, for install
};

std::wstring msiexec() {
    wchar_t system[MAX_PATH] = {};
    GetSystemDirectoryW(system, MAX_PATH);
    return join(system, L"msiexec.exe");
}

// The command line each installer runs with. Nothing in the job file reaches these but the path of a file that was just checked.
std::wstring install_command(const Pin& pin, const std::wstring& file) {
    const std::wstring key = pin.key;
    if (key == L"vs") {
        std::wstring line = quote(file) + L" --passive --wait --norestart --nocache --add " + kVsWorkload;
        for (const wchar_t* component : kVsComponents) line += std::wstring(L" --add ") + component;
        return line;
    }
    if (key == L"llvm") return quote(msiexec()) + L" /i " + quote(file) + L" /qn /norestart /l*v " + quote(join(logs_folder(), L"llvm-install.log"));
    if (key == L"vulkan")
        return quote(file) + L" --root " + quote(join(vulkan_sdk_root(), pin.version)) + L" --accept-licenses --default-answer --confirm-command install";
    if (key == L"git") return quote(file) + L" /VERYSILENT /NORESTART /NOCANCEL /SP- /SUPPRESSMSGBOXES /LOG=" + quote(join(logs_folder(), L"git-install.log"));
    return {};
}

std::wstring exit_meaning(const std::wstring& key, DWORD code) {
    // Visual Studio's documented exit codes (learn.microsoft.com, "Use command-line parameters to install Visual Studio"); its logs are in %TEMP%, dd_*.log.
    if (key == L"vs") {
        switch (code) {
        case 740: return L"it needs administrator rights";
        case 1001: return L"the Visual Studio Installer is already running: close it and try again";
        case 1003: case 8006: return L"Visual Studio is running: close it and try again";
        case 1602: case 5004: return L"it was cancelled";
        case 1618: return L"another installation is in progress: wait for it and try again";
        case 5003: return L"it could not download the Visual Studio Installer: check the internet connection";
        case 5007: return L"this PC does not meet its requirements (its logs in %TEMP%, dd_*.log, say why)";
        case 8010: return L"this version of Windows is not supported";
        case static_cast<DWORD>(-1073720687): return L"it lost its internet connection: try again";
        default: return L"its installer stopped with code " + std::to_wstring(static_cast<int>(code)) + L" (its logs are in %TEMP%, dd_*.log)";
        }
    } else if (key == L"llvm") {
        switch (code) {
        case 1618: return L"another installation is in progress: wait for it and try again";
        case 1602: return L"it was cancelled";
        default: break;
        }
    }
    return L"its installer stopped with code " + std::to_wstring(code);
}

// The newest usable SDK, as installed; VULKAN_SDK is set to it.
std::wstring vulkan_after_install(const Pin& pin) {
    const std::wstring pinned = join(vulkan_sdk_root(), pin.version);
    return vulkan_sdk_usable(pinned) ? pinned : newest_vulkan_sdk();
}

struct StatusFile {
    HANDLE file = INVALID_HANDLE_VALUE;
    explicit StatusFile(const std::wstring& path) {
        file = CreateFileW(path.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    }
    ~StatusFile() {
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
    }
    StatusFile(const StatusFile&) = delete;
    StatusFile& operator=(const StatusFile&) = delete;
    void line(const std::wstring& text) {
        if (file == INVALID_HANDLE_VALUE) return;
        std::wstring clean = text;
        std::replace(clean.begin(), clean.end(), L'\n', L' ');
        std::replace(clean.begin(), clean.end(), L'\r', L' ');
        const std::string bytes = utf8(clean) + "\n";
        DWORD written = 0;
        WriteFile(file, bytes.data(), static_cast<DWORD>(bytes.size()), &written, nullptr);
    }
};

void save_output(const std::wstring& key, const std::string& output) {
    if (output.empty()) return;
    create_directories(logs_folder());
    std::ofstream(join(logs_folder(), key + L"-output.txt"), std::ios::binary) << output;
}

// Runs the steps: each sends "begin", then "ok", "restart" or "fail" lines to the status file. Returns whether every step succeeded.
bool run_steps(const std::vector<Step>& steps, StatusFile& status) {
    bool all_ok = true, environment_changed = false;
    create_directories(logs_folder());
    for (const Step& step : steps) {
        const Pin* pin = find_pin(step.key);
        auto fail = [&](const std::wstring& why) {
            status.line(L"fail " + step.key + L" " + why);
            all_ok = false;
        };
        if (step.verb == L"install") {
            if (!pin) {
                fail(L"unknown step");
                continue;
            }
            status.line(L"begin " + step.key + L" Installing " + pin->name + (pin->sha256 ? L" " + std::wstring(pin->version) : L""));
            // Opened so nothing can change the file between the check and the install: no write or delete sharing while it runs.
            const HANDLE file = CreateFileW(step.file.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (file == INVALID_HANDLE_VALUE) {
                fail(L"could not open " + step.file + L": " + windows_error(GetLastError()));
                continue;
            }
            // What is checked and started is the open file's own place. A link (a junction) on the way the job names could be pointed at another file after the check;
            // the folders the file is really in cannot be renamed or replaced while it is open.
            const std::wstring installer = path_of(file);
            if (installer.empty()) {
                CloseHandle(file);
                fail(L"could not tell where " + step.file + L" is");
                continue;
            }
            std::wstring why;
            bool verified = false;
            if (pin->sha256) {
                std::string hash;
                verified = sha256_handle(file, hash) && hash == pin->sha256;
                if (!verified) why = L"the download does not match its pinned SHA-256";
            } else {
                verified = signed_by(file, installer, pin->publisher, true, why);
            }
            if (!verified) {
                CloseHandle(file);
                fail(why);
                continue;
            }
            const ProcessResult result = run(install_command(*pin, installer), 0);
            CloseHandle(file);
            save_output(step.key, result.output);
            if (!result.started) {
                fail(L"its installer did not start: " + result.error);
                continue;
            }
            if (result.exit_code == ERROR_SUCCESS_REBOOT_REQUIRED || result.exit_code == ERROR_SUCCESS_REBOOT_INITIATED) {
                status.line(L"restart " + step.key);
            } else if (result.exit_code != 0) {
                fail(exit_meaning(step.key, result.exit_code));
                continue;
            }
            // LLVM's installer leaves PATH alone; the Vulkan SDK's sets VULKAN_SDK, but an older one could still be what it points to.
            if (step.key == L"llvm") {
                std::wstring error;
                if (!file_exists(join(llvm_bin(), L"clang-cl.exe"))) {
                    fail(L"clang-cl.exe is not in " + llvm_bin() + L" after the install");
                    continue;
                }
                if (!add_to_path(llvm_bin(), true, error)) {
                    fail(error);
                    continue;
                }
                environment_changed = true;
            }
            if (step.key == L"vulkan") {
                const std::wstring sdk = vulkan_after_install(*pin);
                std::wstring error;
                if (sdk.empty()) {
                    fail(L"no Vulkan SDK with glslc was found after the install");
                    continue;
                }
                const std::wstring machine = registry_string(HKEY_LOCAL_MACHINE, L"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Environment", L"VULKAN_SDK");
                if (CompareStringOrdinal(machine.c_str(), -1, sdk.c_str(), -1, TRUE) != CSTR_EQUAL) {
                    if (!set_env(L"VULKAN_SDK", sdk, true, error)) {
                        fail(error);
                        continue;
                    }
                    environment_changed = true;
                }
            }
            status.line(L"ok " + step.key);
        } else {
            fail(L"unknown step " + step.verb);
        }
    }
    if (environment_changed) broadcast_environment_change();
    return all_ok;
}

bool read_job(const std::wstring& path, std::wstring& status_path, std::vector<Step>& steps) {
    std::ifstream in(path, std::ios::binary);
    std::string line;
    if (!std::getline(in, line) || line != "paper-mache-setup 1") return false;
    while (std::getline(in, line)) {
        if (in.eof()) return false;  // an incomplete last line
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const std::wstring text = wide(line);
        if (text.rfind(L"status ", 0) == 0) {
            if (!status_path.empty() || text.size() == 7) return false;
            status_path = text.substr(7);
            continue;
        }
        if (text.rfind(L"step ", 0) != 0) return false;
        Step step;
        const size_t verb_end = text.find(L' ', 5);
        if (verb_end == std::wstring::npos) return false;
        step.verb = text.substr(5, verb_end - 5);
        const size_t key_end = text.find(L' ', verb_end + 1);
        step.key = text.substr(verb_end + 1, key_end == std::wstring::npos ? std::wstring::npos : key_end - verb_end - 1);
        if (key_end != std::wstring::npos) step.file = text.substr(key_end + 1);
        if (step.verb != L"install" || !find_pin(step.key) || step.file.empty()) return false;
        steps.push_back(step);
    }
    return in.eof() && !in.bad() && !status_path.empty() && !steps.empty();
}

}  // namespace

int worker_main(const std::wstring& job_file) {
    std::wstring status_path;
    std::vector<Step> steps;
    if (!read_job(job_file, status_path, steps)) return 3;
    g_setup_folder = parent_path(job_file);
    StatusFile status(status_path);
    const bool ok = run_steps(steps, status);
    status.line(ok ? L"end 0" : L"end 1");
    return ok ? 0 : 1;
}

// ---- apply

namespace {

struct Logger {
    const Events& events;
    std::ofstream file;
    explicit Logger(const Events& e) : events(e) {
        create_directories(setup_folder());
        file.open(log_path(), std::ios::binary | std::ios::app);
    }
    void operator()(const std::wstring& text) {
        if (events.log) events.log(text);
        SYSTEMTIME now;
        GetLocalTime(&now);
        char stamp[32];
        snprintf(stamp, sizeof stamp, "%04u-%02u-%02u %02u:%02u:%02u ", now.wYear, now.wMonth, now.wDay, now.wHour, now.wMinute, now.wSecond);
        file << stamp << utf8(text) << "\n";
        file.flush();
    }
    void progress(const std::wstring& text, double fraction) {
        if (events.progress) events.progress(text, fraction);
    }
    bool cancelled() const { return events.cancel && events.cancel->load(); }
};

// Checks a file already on disk, as the worker will: a pinned hash, or the publisher's signature.
bool verify_file(const Pin& pin, const std::wstring& file, std::wstring& why) {
    const HANDLE handle = CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        why = L"could not open " + file;
        return false;
    }
    bool ok = false;
    if (pin.sha256) {
        std::string hash;
        ok = sha256_handle(handle, hash) && hash == pin.sha256;
        if (!ok) why = L"its SHA-256 is " + wide(hash) + L", not the pinned " + wide(pin.sha256);
    } else {
        ok = signed_by(handle, file, pin.publisher, true, why);
    }
    CloseHandle(handle);
    return ok;
}

// Downloads one pin into a folder and checks it, reusing a file already there that checks out.
bool fetch(const Pin& pin, const std::wstring& folder, Logger& log, std::wstring& file) {
    file = join(folder, pin.file);
    std::wstring why;
    if (file_exists(file) && verify_file(pin, file, why)) {
        log(std::wstring(pin.name) + L": using the download from earlier (" + file + L").");
        return true;
    }
    const std::wstring part = file + L".part";
    for (int attempt = 1; attempt <= 3; ++attempt) {
        if (log.cancelled()) return false;
        log(L"Downloading " + std::wstring(pin.name) + L" " + pin.version + L" from " + pin.url + (attempt > 1 ? L" (try " + std::to_wstring(attempt) + L")" : L""));
        std::wstring error;
        std::string hash;
        const std::wstring label = L"Downloading " + std::wstring(pin.name);
        ULONGLONG last = 0;
        const bool ok = download(pin.url, part, [&](uint64_t done, uint64_t total) {
            const ULONGLONG now = GetTickCount64();
            if (now - last >= 100 || done == total) {
                last = now;
                log.progress(label + (total ? L" (" + format_bytes(done) + L" of " + format_bytes(total) + L")" : L""), total ? double(done) / double(total) : -1.0);
            }
            return !log.cancelled();
        }, error, &hash);
        if (!ok) {
            if (log.cancelled()) return false;
            log(L"  " + error);
            Sleep(2000);
            continue;
        }
        if (pin.sha256 && hash != pin.sha256) {
            DeleteFileW(part.c_str());
            log(L"  The download's SHA-256 is " + wide(hash) + L", not the pinned " + wide(pin.sha256) + L". It was deleted.");
            continue;
        }
        if (!MoveFileExW(part.c_str(), file.c_str(), MOVEFILE_REPLACE_EXISTING)) {
            log(L"  Could not save " + file + L": " + windows_error(GetLastError()));
            return false;
        }
        if (!pin.sha256 && !verify_file(pin, file, why)) {
            DeleteFileW(file.c_str());
            log(L"  The download was refused: " + why + L". It was deleted.");
            return false;
        }
        log(L"  Checked: " + (pin.sha256 ? L"SHA-256 " + wide(pin.sha256) : L"signed by " + std::wstring(pin.publisher)) + L".");
        return true;
    }
    return false;
}

// Waits for the worker, passing on its status lines.
struct WorkerResult {
    bool ok = true, restart = false;
    std::vector<std::wstring> done;
};

void read_status(const std::wstring& path, uint64_t& offset, std::string& pending, Logger& log, WorkerResult& result) {
    const HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return;
    LARGE_INTEGER at{};
    at.QuadPart = static_cast<LONGLONG>(offset);
    if (!SetFilePointerEx(file, at, nullptr, FILE_BEGIN)) {
        CloseHandle(file);
        return;
    }
    char buffer[4096];
    DWORD got = 0;
    while (ReadFile(file, buffer, sizeof buffer, &got, nullptr) && got) {
        pending.append(buffer, got);
        offset += got;
    }
    CloseHandle(file);
    size_t newline;
    while ((newline = pending.find('\n')) != std::string::npos) {
        const std::wstring line = wide(std::string_view(pending).substr(0, newline));
        pending.erase(0, newline + 1);
        const size_t space = line.find(L' ');
        const std::wstring verb = line.substr(0, space);
        const std::wstring rest = space == std::wstring::npos ? L"" : line.substr(space + 1);
        const size_t key_end = rest.find(L' ');
        const std::wstring key = rest.substr(0, key_end), text = key_end == std::wstring::npos ? L"" : rest.substr(key_end + 1);
        const Pin* pin = find_pin(key);
        const std::wstring name = pin ? pin->name : key;
        if (verb == L"begin") {
            const bool long_one = key == L"vs";
            log(text + L"...");
            log.progress(text + (long_one ? L": its own window shows progress, and this can take 10 to 30 minutes" : L": this takes a minute or two"), -1.0);
        } else if (verb == L"ok") {
            log(L"  " + name + L": done.");
            result.done.push_back(key);
        } else if (verb == L"restart") {
            log(L"  " + name + L" asks for Windows to restart before it is used.");
            result.restart = true;
        } else if (verb == L"fail") {
            log(L"  " + name + L" failed: " + text + L".");
            result.ok = false;
        }
    }
}

std::wstring write_job(const std::vector<Step>& steps, const std::wstring& status_path) {
    const std::wstring path = join(setup_folder(), L"job.txt");
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << "paper-mache-setup 1\n" << "status " << utf8(status_path) << "\n";
    for (const Step& step : steps) out << "step " << utf8(step.verb) << " " << utf8(step.key) << (step.file.empty() ? "" : " " + utf8(step.file)) << "\n";
    out.close();
    return out ? path : L"";
}

bool run_elevated(const std::vector<Step>& steps, Logger& log, const Events& events, WorkerResult& result) {
    // Always a separate helper: when Setup already runs as administrator, "runas" starts it without a prompt.
    const std::wstring status_path = join(setup_folder(), L"job-status.txt");
    if (!DeleteFileW(status_path.c_str()) && GetLastError() != ERROR_FILE_NOT_FOUND) {
        log(L"Could not clear the previous installer status.");
        result.ok = false;
        return false;
    }
    const std::wstring job = write_job(steps, status_path);
    if (job.empty()) {
        log(L"Could not write " + join(setup_folder(), L"job.txt") + L".");
        result.ok = false;
        return false;
    }
    const std::wstring parameters = L"--worker " + quote(job);
    const std::wstring exe = self_path();
    SHELLEXECUTEINFOW info{sizeof info};
    info.fMask = SEE_MASK_NOCLOSEPROCESS | SEE_MASK_NOASYNC;
    info.hwnd = events.owner;
    info.lpVerb = L"runas";
    info.lpFile = exe.c_str();
    info.lpParameters = parameters.c_str();
    info.nShow = SW_HIDE;
    log(L"Asking Windows for administrator rights to install (one prompt for everything)...");
    log.progress(L"Waiting for the administrator prompt", -1.0);
    if (!ShellExecuteExW(&info) || !info.hProcess) {
        const DWORD error = GetLastError();
        log(error == ERROR_CANCELLED ? L"The administrator prompt was declined, so nothing was installed."
                                     : L"The installer helper did not start: " + windows_error(error) + L".");
        result.ok = false;
        return false;
    }
    uint64_t offset = 0;
    std::string pending;
    for (;;) {
        read_status(status_path, offset, pending, log, result);
        const DWORD wait = WaitForSingleObject(info.hProcess, 250);
        if (wait == WAIT_OBJECT_0) break;
        if (wait != WAIT_TIMEOUT) {
            CloseHandle(info.hProcess);
            log(L"Lost contact with the installer helper. Check installation status before trying again.");
            result.ok = false;
            return true;
        }
    }
    read_status(status_path, offset, pending, log, result);
    DWORD code = 0;
    if (!GetExitCodeProcess(info.hProcess, &code)) code = 1;
    CloseHandle(info.hProcess);
    if (code == 3) {
        log(L"The installer helper could not read its job.");
        result.ok = false;
    } else if (code != 0) {
        result.ok = false;
    } else if (result.done.size() != steps.size() ||
               !std::equal(steps.begin(), steps.end(), result.done.begin(), [](const Step& step, const auto& key) { return step.key == key; })) {
        log(L"The installer helper did not confirm all requested steps.");
        result.ok = false;
    }
    return true;
}

bool get_source(const std::wstring& dir, Logger& log, const Events& events) {
    const std::wstring git = find_git(fresh_path());
    if (git.empty()) {
        log(L"Git is needed to get the source code, and it was not found.");
        return false;
    }
    struct Command {
        std::wstring line;
        const std::atomic<bool>* cancel;
    };
    std::vector<Command> commands;
    const bool cloning = !is_checkout(dir), new_folder = !directory_exists(dir);
    if (!cloning) {
        log(L"Updating the source code in " + dir + L"...");
        // git pull --ff-only in its two halves: the download can be stopped at any time, but a git stopped while it changes the files would leave its lock and a mix
        // of old and new files, so that short half always finishes.
        commands.push_back({quote(git) + L" -C " + quote(dir) + L" fetch --progress", events.cancel});
        commands.push_back({quote(git) + L" -C " + quote(dir) + L" merge --ff-only --progress @{upstream}", nullptr});
    } else {
        if (directory_exists(dir) && !directory_empty(dir)) {
            log(L"The source folder " + dir + L" is not empty and holds no Paper Mache checkout. Choose an empty or new folder.");
            return false;
        }
        const std::wstring parent = parent_path(dir);
        if (!parent.empty() && !create_directories(parent)) {
            log(L"Could not create " + parent + L".");
            return false;
        }
        log(L"Getting the source code from " + std::wstring(kRepositoryUrl) + L" into " + dir + L"...");
        commands.push_back({quote(git) + L" clone --progress " + kRepositoryUrl + L" " + quote(dir), events.cancel});
    }
    std::string pending;
    const auto on_output = [&](std::string_view chunk) {
        pending.append(chunk);
        size_t end;
        while ((end = pending.find_first_of("\r\n")) != std::string::npos) {
            const std::wstring line = trim(wide(std::string_view(pending).substr(0, end)));
            pending.erase(0, end + 1);
            if (line.empty()) continue;
            const size_t percent = line.find(L'%');
            double fraction = -1.0;
            if (percent != std::wstring::npos && percent >= 1) {
                size_t start = percent;
                while (start > 0 && iswdigit(line[start - 1])) --start;
                if (start < percent) fraction = _wtoi(line.substr(start, percent - start).c_str()) / 100.0;
            }
            log.progress(L"Getting the source code: " + line, fraction);
        }
    };
    ProcessResult result;
    for (const Command& command : commands) {
        result = run(command.line, 0, on_output, {}, command.cancel);
        if (!result.started || result.exit_code != 0 || !result.error.empty()) break;
    }
    if (!result.started) {
        log(L"Git did not start: " + result.error + L".");
        return false;
    }
    if (result.exit_code != 0 || !result.error.empty()) {
        std::string tail = result.output.size() > 600 ? result.output.substr(result.output.size() - 600) : result.output;
        log(L"Git stopped" + (result.error.empty() ? L" with code " + std::to_wstring(result.exit_code) : L" (" + result.error + L")") + L": " + trim(wide(tail)));
        // A git that was stopped leaves its half-made copy, and the next try would refuse the folder. It was missing or empty before the clone, so all of it is the
        // clone's, unless the player has made the folder for the game files there in the meantime (the source holds none): then nothing is touched.
        if (cloning && directory_exists(dir)) {
            if (directory_exists(join(dir, kGameFolder)) || !remove_contents(dir))
                log(L"An unfinished copy of the source code is left in " + dir + L": move your own files out of it and delete it before you try again.");
            else if (new_folder) RemoveDirectoryW(dir.c_str());
        }
        return false;
    }
    const std::wstring game = join(dir, kGameFolder);
    if (!create_directories(join(game, L"Keys"))) {
        log(L"Could not create the Keys folder in " + game + L".");
        return false;
    }
    log(L"The source code is in " + dir + L".");
    return true;
}

}  // namespace

Outcome apply(const Report& report, const Plan& plan, const Events& events) {
    Logger log(events);
    Outcome outcome;
    log(L"Paper Mache Setup: " + std::to_wstring(plan.fixes.size()) + L" tool step(s)" + (plan.get_source ? L" and the source code" : L"") + L".");

    // Download everything first, so a slow or failed download never leaves a half-installed set.
    std::vector<Step> steps;
    std::vector<Fix> user_fixes;  // fixed for this user alone, without administrator rights
    const std::wstring folder = downloads_folder();
    create_directories(folder);
    for (const wchar_t* order : {L"git", L"llvm", L"vulkan", L"vs"}) {
        if (std::find(plan.fixes.begin(), plan.fixes.end(), order) == plan.fixes.end()) continue;
        const Check* check = report.find(order);
        if (!check) continue;
        switch (check->fix) {
        case Fix::Install: {
            std::wstring file;
            if (!fetch(*find_pin(order), folder, log, file)) {
                outcome.summary = log.cancelled() ? L"Stopped. Nothing was installed." : L"A download failed, so nothing was installed. The log says why.";
                return outcome;
            }
            steps.push_back({L"install", order, file});
            break;
        }
        case Fix::LlvmPath:
        case Fix::VulkanEnv: user_fixes.push_back(check->fix); break;
        case Fix::None: break;
        }
    }

    WorkerResult worker;
    if (!steps.empty()) {
        if (log.cancelled()) {
            outcome.summary = L"Stopped. Nothing was installed.";
            return outcome;
        }
        if (!run_elevated(steps, log, events, worker) && worker.done.empty()) {
            outcome.summary = L"Nothing was installed. The log says why.";
            return outcome;
        }
        // An installed download is not needed again.
        for (size_t i = 0; i < steps.size(); ++i)
            if (steps[i].verb == L"install" && std::find(worker.done.begin(), worker.done.end(), steps[i].key) != worker.done.end())
                DeleteFileW(steps[i].file.c_str());
    }

    // The helper sets VULKAN_SDK for the PC, and a value of this user's own comes before that one: one that points at no usable SDK has to follow.
    if (std::find(worker.done.begin(), worker.done.end(), L"vulkan") != worker.done.end() && !vulkan_sdk_usable(fresh_env(L"VULKAN_SDK"))) user_fixes.push_back(Fix::VulkanEnv);

    // An installed tool the build cannot find: point this user's environment at it.
    for (const Fix fix : user_fixes) {
        std::wstring error;
        if (fix == Fix::LlvmPath) {
            log(L"Adding " + llvm_bin() + L" to your PATH...");
            if (!add_to_path(llvm_bin(), false, error)) log(L"  " + error + L"."), worker.ok = false;
        } else if (fix == Fix::VulkanEnv) {
            const std::wstring sdk = newest_vulkan_sdk();
            log(L"Setting VULKAN_SDK to " + sdk + L" for you...");
            if (sdk.empty() || !set_env(L"VULKAN_SDK", sdk, false, error)) log(L"  " + (sdk.empty() ? L"no Vulkan SDK 1.4 or newer was found" : error) + L"."), worker.ok = false;
        }
    }
    if (!user_fixes.empty()) broadcast_environment_change();

    bool source_ok = true;
    const bool updating = plan.get_source && is_checkout(plan.source_dir);
    if (plan.get_source) {
        if (log.cancelled()) {
            outcome.summary = L"Stopped before getting the source code.";
            return outcome;
        }
        source_ok = get_source(plan.source_dir, log, events);
    }

    // An installer that ran well is not yet a tool the build can use (an older clang-cl can still come first on PATH): look again. A tool that waits for a restart is
    // left to the check after it.
    std::vector<std::wstring> tools;
    for (const Pin& pin : pins()) tools.push_back(pin.key);
    const Report after = detect(plan.source_dir);
    const std::vector<std::wstring> unusable = worker.restart ? std::vector<std::wstring>() : unusable_tools(after, plan.fixes), missing = unusable_tools(after, tools);
    const auto names = [](const std::vector<std::wstring>& list) {
        std::wstring text;
        for (const std::wstring& name : list) text += (text.empty() ? L"" : L", ") + name;
        return text;
    };
    for (const std::wstring& key : plan.fixes)
        if (const Check* check = after.find(key); check && !unusable.empty() && !unusable_tools(after, {key}).empty())
            log(L"  " + check->name + L": " + check->found + (check->action.empty() ? L"" : L" (" + check->action + L")") + L".");

    outcome.restart_needed = worker.restart;
    outcome.ok = worker.ok && source_ok && unusable.empty();
    if (!outcome.ok) {
        outcome.summary = !worker.ok          ? L"Something did not install. The log says what; run Setup again to retry."
                          : !unusable.empty() ? L"Setup ran, but the build cannot use this yet: " + names(unusable) + L". Its row and the log say why."
                                              : L"The tools are installed, but getting the source code failed. The log says why.";
    } else if (updating) {
        outcome.summary = L"Done. The source code is up to date: run Install.cmd again to rebuild (double-click it, or use a new terminal window).";
    } else if (plan.get_source) {
        outcome.summary = L"Done. Put your two NSPs in \"" + join(plan.source_dir, kGameFolder) + L"\" and your keys in its Keys folder, then run Install.cmd (double-click it, or use a new terminal window).";
    } else {
        outcome.summary = missing.empty() ? L"Done. Every tool Paper Mache needs to build is installed." : L"Done.";
    }
    if (outcome.ok && !worker.restart && !missing.empty()) outcome.summary += L" Still needed to build: " + names(missing) + L".";
    if (outcome.restart_needed) outcome.summary += L" Restart Windows first: an installer asked for it.";
    log(outcome.summary);
    return outcome;
}

Outcome download_only(const std::vector<std::wstring>& keys, const std::wstring& dir, const Events& events) {
    Logger log(events);
    Outcome outcome;
    create_directories(dir);
    outcome.ok = true;
    for (const std::wstring& key : keys) {
        const Pin* pin = find_pin(key);
        if (!pin) {
            log(L"Unknown download: " + key);
            outcome.ok = false;
            continue;
        }
        std::wstring file;
        if (!fetch(*pin, dir, log, file)) outcome.ok = false;
    }
    outcome.summary = outcome.ok ? L"Every download arrived and checked out." : L"A download failed or did not check out.";
    log(outcome.summary);
    return outcome;
}

}  // namespace setup
