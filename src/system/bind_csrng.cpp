// The console's cryptographically secure random number generator (the csrng service). The SDK reaches it through
// nn::crypto::GenerateCryptographicallyRandomBytes, which std::random_device::operator() (getentropy, sdk 0x5708a0) and the game
// (main 0x93c54c) both call; its body connects to csrng once (nn::crypto::InitializeCsrng, sdk 0x8efc0) and sends every request
// to the service. Native: host cryptographic random (the operating system's, through std::random_device) when the run asked for
// it, else a fixed-seed generator, so a headless run repeats. The report says which one served the run.

#include <mutex>
#include <random>

#include "system/bindings.h"
#include "system/native.h"
#include "system/platform_config.h"
#include "system/platform_state.h"

namespace ttyd {

namespace {

struct Csrng {
    std::mutex lock;
    bool started = false, from_host = false;
    u64 state = 0;
    std::random_device host;
    u64 calls = 0, bytes = 0;
} g_csrng;

// splitmix64: a full-period generator whose every output depends on the whole seed.
u64 next_fixed() {
    u64 z = (g_csrng.state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

}  // namespace

void csrng_report(JsonWriter& json) {
    std::lock_guard lock(g_csrng.lock);
    json.key("csrng").begin_object().field("source", g_csrng.from_host ? "host cryptographic random" : "fixed seed");
    if (!g_csrng.from_host) json.field("seed", std::format("0x{:016x}", platform_config().random_seed));
    json.field("used", g_csrng.started).field("calls", g_csrng.calls).field("bytes", g_csrng.bytes).end_object();
}

}  // namespace ttyd

using namespace ttyd;

TTYD_NATIVE(_ZN2nn6crypto36GenerateCryptographicallyRandomBytesEPvm) {
    u8* out = arg_ptr<u8>(c, 0);
    const u64 size = arg(c, 1);
    std::lock_guard lock(g_csrng.lock);
    if (!g_csrng.started) {
        g_csrng.started = true;
        g_csrng.from_host = platform_config().random_from_host;
        g_csrng.state = platform_config().random_seed;
    }
    ++g_csrng.calls;
    g_csrng.bytes += size;
    for (u64 i = 0; i < size; i += 8) {
        const u64 word = g_csrng.from_host ? (u64{g_csrng.host()} << 32 | g_csrng.host()) : next_fixed();
        std::memcpy(out + i, &word, std::min<u64>(8, size - i));
    }
}
