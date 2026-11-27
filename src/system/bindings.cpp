#include "system/bindings.h"

#include <algorithm>
#include <cctype>

#include "cpu/dispatch.h"
#include "cpu/stop.h"
#include "system/native.h"

// Every native function the table registers, declared at global scope like the generated functions that call them.
// (Add `TTYD_NATIVE_DECLARE(symbol);` here, the definition in a src/system/bind_<family>.cpp, and a row below.)
TTYD_NATIVE_DECLARE(_ZN2nn2lm10InitializeEv);
extern std::atomic<ttyd::u64> g_calls_lm_initialize;

namespace ttyd {

namespace {

// Sorted by symbol. Status IntentionallyEmpty rows need a row in knowledge/platform-bindings.tsv.
#define TTYD_ROW(symbol, status, counter) {#symbol, &bind_##symbol, BindingStatus::status, counter}
const NativeBinding kBindings[] = {
    TTYD_ROW(_ZN2nn2lm10InitializeEv, IntentionallyEmpty, &g_calls_lm_initialize),
    {nullptr, nullptr, BindingStatus::Implemented, nullptr},  // end marker
};
constexpr size_t kBindingCount = sizeof(kBindings) / sizeof(kBindings[0]) - 1;

}  // namespace

std::span<const NativeBinding> native_bindings() { return {kBindings, kBindingCount}; }

const NativeBinding* find_native_binding(std::string_view symbol) {
    for (const NativeBinding& b : native_bindings())
        if (symbol == b.symbol) return &b;
    return nullptr;
}

std::set<std::string> native_binding_symbols() {
    std::set<std::string> out;
    for (const NativeBinding& b : native_bindings()) out.insert(b.symbol);
    return out;
}

std::string symbol_readable(std::string_view s) {
    if (!s.starts_with("_ZN")) return std::string(s);
    size_t i = 3;
    std::string out;
    while (i < s.size() && (s[i] == 'K' || s[i] == 'V' || s[i] == 'r')) ++i;  // const, volatile, restrict on a member function
    if (s.compare(i, 2, "St") == 0) {  // the std:: abbreviation
        out = "std";
        i += 2;
    }
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
        size_t length = 0;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) length = length * 10 + static_cast<size_t>(s[i++] - '0');
        if (i + length > s.size()) break;
        if (!out.empty()) out += "::";
        out.append(s.substr(i, length));
        i += length;
    }
    if (i + 1 < s.size() && (s[i] == 'C' || s[i] == 'D') && std::isdigit(static_cast<unsigned char>(s[i + 1]))) out += s[i] == 'C' ? "::{ctor}" : "::{dtor}";
    return out.empty() ? std::string(s) : out;
}

std::string symbol_family(std::string_view symbol) {
    if (symbol.starts_with("_ZN")) {
        const std::string readable = symbol_readable(symbol);
        const size_t first = readable.find("::");
        if (first == std::string::npos) return readable;
        if (readable.compare(0, first, "nn") == 0) {
            const size_t second = readable.find("::", first + 2);
            return second == std::string::npos ? "nn" : readable.substr(0, second);
        }
        return readable.substr(0, first);
    }
    if (symbol.starts_with("_Z")) return "c++";
    if (symbol.starts_with("nvn")) return "nvn";
    if (symbol.starts_with("nnos") || symbol.starts_with("nnfs") || symbol.starts_with("nn")) return "nn(c)";
    return "c";
}

u64 guest_call(Context& c, u64 target, std::initializer_list<u64> args) {
    const GuestFn fn = dispatch_find(target);
    if (!fn) guest_stop(c, StopReason::DispatchMiss, c.x[30], target, "a native function called a guest address that is not a function");
    unsigned i = 0;
    for (const u64 a : args) c.x[i++] = a;
    c.x[30] = runtime_entry_address(0);
    fn(c);
    return c.x[0];
}

}  // namespace ttyd
