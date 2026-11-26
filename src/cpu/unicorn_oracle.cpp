#include "cpu/unicorn_oracle.h"

#include <cstring>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace ttyd {

namespace uc {

namespace {

// A function pointer from a library symbol (a plain cast between the two is not portable C++).
template <class F>
F symbol(void* library, const char* name) {
    void* address = nullptr;
#ifdef _WIN32
    address = reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(library), name));
#else
    address = dlsym(library, name);
#endif
    if (!address) fail("the Unicorn library does not export {}: it is not Unicorn 2.1.4 (run third_party/unicorn/build.cmd)", name);
    F function;
    static_assert(sizeof function == sizeof address);
    std::memcpy(&function, &address, sizeof function);
    return function;
}

}  // namespace

fs::path library_path(const fs::path& local) {
#ifdef _WIN32
    return local / "unicorn" / "unicorn.dll";
#else
    return local / "unicorn" / "libunicorn.so";
#endif
}

const Api& load_api(const fs::path& path) {
    static Api api;
    static bool loaded = false;
    if (loaded) return api;
    if (!fs::exists(path)) fail("Unicorn is not built: {} is missing; run third_party/unicorn/build.cmd (third_party\\unicorn\\build.cmd on Windows)", display(path));
#ifdef _WIN32
    void* library = LoadLibraryW(fs::absolute(path).c_str());  // by full path, so no other copy is found
#else
    void* library = dlopen(fs::absolute(path).c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
    if (!library) fail("cannot load {}: run third_party/unicorn/build.cmd again", display(path));
    api.version = symbol<decltype(api.version)>(library, "uc_version");
    api.open = symbol<decltype(api.open)>(library, "uc_open");
    api.close = symbol<decltype(api.close)>(library, "uc_close");
    api.ctl = symbol<decltype(api.ctl)>(library, "uc_ctl");
    api.strerror = symbol<decltype(api.strerror)>(library, "uc_strerror");
    api.reg_write_batch = symbol<decltype(api.reg_write_batch)>(library, "uc_reg_write_batch");
    api.reg_read_batch = symbol<decltype(api.reg_read_batch)>(library, "uc_reg_read_batch");
    api.mem_map = symbol<decltype(api.mem_map)>(library, "uc_mem_map");
    api.mem_map_ptr = symbol<decltype(api.mem_map_ptr)>(library, "uc_mem_map_ptr");
    api.mem_write = symbol<decltype(api.mem_write)>(library, "uc_mem_write");
    api.emu_start = symbol<decltype(api.emu_start)>(library, "uc_emu_start");
    api.hook_add = symbol<decltype(api.hook_add)>(library, "uc_hook_add");
    api.hook_del = symbol<decltype(api.hook_del)>(library, "uc_hook_del");
    unsigned major = 0, minor = 0;
    api.version(&major, &minor);
    if (major != 2 || minor != 1) fail("{} is Unicorn {}.{}; ttyd-tool expects 2.1.4 (run third_party/unicorn/build.cmd)", display(path), major, minor);
    loaded = true;
    return api;
}

}  // namespace uc

Oracle::Oracle(const fs::path& library) : api_(uc::load_api(library)) {
    int error = api_.open(uc::kArchArm64, uc::kModeArm, &engine_);
    if (error != uc::kErrOk) fail("Unicorn: uc_open failed: {}", api_.strerror(error));
    // The CPU model has to be chosen before the engine starts.
    error = api_.ctl(engine_, uc::kCtlWriteCpuModel, uc::kCpuCortexA57);
    if (error != uc::kErrOk) fail("Unicorn: cannot select the Cortex-A57 model: {}", api_.strerror(error));
    // FP and SIMD: CPACR_EL1.FPEN = 0b11 (the engine starts at EL3, where they are on already).
    const uint32_t cpacr = 3u << 20;
    int reg = uc::kRegCpacrEl1;
    const void* value = &cpacr;
    if (api_.reg_write_batch(engine_, &reg, const_cast<void* const*>(&value), 1) != uc::kErrOk) fail("Unicorn: cannot enable FP and SIMD access");
    size_t k = 0;
    for (int n = 0; n < 29; ++n) ids_[k++] = uc::kRegX0 + n;
    ids_[k++] = uc::kRegX29;
    ids_[k++] = uc::kRegX30;
    ids_[k++] = uc::kRegSp;
    ids_[k++] = uc::kRegNzcv;
    ids_[k++] = uc::kRegFpcr;
    ids_[k++] = uc::kRegFpsr;
    ids_[k++] = uc::kRegTpidrEl0;
    ids_[k++] = uc::kRegTpidrroEl0;
    for (int n = 0; n < 32; ++n) ids_[k++] = uc::kRegQ0 + n;
}

Oracle::~Oracle() {
    if (engine_) api_.close(engine_);
}

void Oracle::map_host(u64 address, u64 size, u32 perms) {
    const int error = api_.mem_map_ptr(engine_, address, size, perms, reinterpret_cast<void*>(address));
    if (error != uc::kErrOk) fail("Unicorn: cannot map host memory 0x{:x}+0x{:x}: {}", address, size, api_.strerror(error));
}

void Oracle::map_own(u64 address, u64 size, u32 perms) {
    const int error = api_.mem_map(engine_, address, size, perms);
    if (error != uc::kErrOk) fail("Unicorn: cannot map memory 0x{:x}+0x{:x}: {}", address, size, api_.strerror(error));
}

void Oracle::write_own(u64 address, const void* bytes, u64 size) {
    const int error = api_.mem_write(engine_, address, bytes, size);
    if (error != uc::kErrOk) fail("Unicorn: cannot write 0x{:x}+0x{:x}: {}", address, size, api_.strerror(error));
}

void Oracle::write_state(const Context& c) {
    std::array<void*, kRegisters> values;
    size_t k = 0;
    for (int n = 0; n < 31; ++n) values[k++] = const_cast<u64*>(&c.x[n]);
    values[k++] = const_cast<u64*>(&c.sp);
    values[k++] = const_cast<u32*>(&c.nzcv);
    values[k++] = const_cast<u32*>(&c.fpcr);
    values[k++] = const_cast<u32*>(&c.fpsr);
    values[k++] = const_cast<u64*>(&c.tpidr_el0);
    values[k++] = const_cast<u64*>(&c.tpidrro_el0);
    for (int n = 0; n < 32; ++n) values[k++] = const_cast<V128*>(&c.v[n]);
    const int error = api_.reg_write_batch(engine_, ids_.data(), values.data(), static_cast<int>(kRegisters));
    if (error != uc::kErrOk) fail("Unicorn: cannot write the register state: {}", api_.strerror(error));
}

void Oracle::read_state(Context& c) {
    std::array<void*, kRegisters> values;
    size_t k = 0;
    for (int n = 0; n < 31; ++n) values[k++] = &c.x[n];
    values[k++] = &c.sp;
    values[k++] = &c.nzcv;
    values[k++] = &c.fpcr;
    values[k++] = &c.fpsr;
    values[k++] = &c.tpidr_el0;
    values[k++] = &c.tpidrro_el0;
    for (int n = 0; n < 32; ++n) values[k++] = &c.v[n];
    int error = api_.reg_read_batch(engine_, ids_.data(), values.data(), static_cast<int>(kRegisters));
    if (error != uc::kErrOk) fail("Unicorn: cannot read the register state: {}", api_.strerror(error));
    int pc_id = uc::kRegPc;
    void* pc = &c.jump_target;
    error = api_.reg_read_batch(engine_, &pc_id, &pc, 1);
    if (error != uc::kErrOk) fail("Unicorn: cannot read the pc: {}", api_.strerror(error));
}

int Oracle::run(u64 begin, u64 until, u64 count) { return api_.emu_start(engine_, begin, until, 0, count); }

std::string Oracle::error_text(int code) const { return api_.strerror(code); }

void Oracle::on_store(void*, int, uint64_t address, int size, int64_t, void* user) {
    Oracle& self = *static_cast<Oracle*>(user);
    // The store has not happened yet: what the host memory holds is the old value. Long accesses are split.
    for (int done = 0; done < size; done += 16) {
        StoreRecord record;
        record.address = address + static_cast<u64>(done);
        record.size = static_cast<u32>(std::min(16, size - done));
        std::memcpy(record.before, reinterpret_cast<const void*>(record.address), record.size);
        self.stores_.push_back(record);
    }
}

void Oracle::watch_stores(u64 begin, u64 end) {
    if (hook_ != 0) api_.hook_del(engine_, hook_);
    const int error = api_.hook_add(engine_, &hook_, uc::kHookMemWrite, reinterpret_cast<void*>(&Oracle::on_store), this, begin, end);
    if (error != uc::kErrOk) fail("Unicorn: cannot watch stores: {}", api_.strerror(error));
}

}  // namespace ttyd
