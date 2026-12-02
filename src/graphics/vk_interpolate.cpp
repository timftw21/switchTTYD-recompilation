// Frame interpolation in the Vulkan back end (vk_interpolate.h).

#include "graphics/vk_interpolate.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <atomic>
#include <cstring>
#include <format>
#include <memory>
#include <mutex>
#include <vector>

#ifdef _WIN32
#include <intrin.h>
#else
#include <x86intrin.h>
#endif

#include "graphics/frame_rate.h"
#include "graphics/nvn_objects.h"
#include "graphics/vk_device.h"

namespace ttyd {

namespace {

// ---- what is a number, and what is a jump -------------------------------------------------------------------------------------------

// A step of a word larger than this (as a float) is a jump (a teleport, a cut, a wrap-around) unless it continues the word's own motion (kTrendRatio): the whole buffer then shows the new
// content at once. Evidence (knowledge/README.md, the walk through Rogueport): 0.6% of the changed buffers snap; Mario's and the camera's steps are below 1.
constexpr float kSnapThreshold = 8.0f;
// A step of more than this inside the unit range (both values within [-1, 1]) is a wrap-around of a coordinate (a texture offset going from 0.99 to 0.01), not a motion: a jump too.
constexpr float kWrapStep = 0.5f;
// A large step that goes the way the word moved at its previous change, and is at most this many times as long, is a motion (a menu sliding in, a shadow swinging across the ground):
// a fixed limit cannot tell it from a jump, the word's own history can.
constexpr float kTrendRatio = 4.0f;
// The words the layer treats as numbers: zero and the floats from 1e-5 to 1e7 in magnitude. NaN, infinity, denormals, anything larger, and anything smaller than 1e-5 are data or garbage,
// shown as they are: integers (texture and sampler handles, counts, flags, the low half of an address) read as floats are denormal or tiny, and a handle or an address that is moved a
// fraction of the way toward another one names nothing (a GPU fault, for an address).
constexpr u32 kPlausibleLow = 0x3727C5ACu;   // 1e-5f
constexpr u32 kPlausibleLimit = 0x4B189680u;  // 1e7f
constexpr u32 kMaxWords = 16384;              // a buffer of more than 64 KiB is passed through
constexpr u32 kEvictSteps = 4;                // an entry not seen for 4 step periods is dropped
constexpr u32 kSettled = ~0u;                 // a change so long ago that its motion is over (a new entry's words; no pass has this number)
constexpr u32 kTimeRing = 256;                // the display slots of the last passes (a step is at most a few dozen slots: the 360 Hz display has 12 per step of the game's interval 2)
constexpr double kSlotEpsilon = 1e-6;         // slots are whole numbers and the step period is a rational one: a motion is over when it has run for the step period less this
constexpr bool kNominalChange = true;         // a change is counted from its pass's nominal slot (frame_rate_pass_anchor: the slot less its step's update pass's rounding to a slot), not from the slot itself: equal with whole passes per step, and it makes the motion linear in time at 144 and 165 Hz (knowledge/README.md)
constexpr bool kExpectedSlot = true;          // a pass is timed by the slot it is expected to flip at when it is recorded (frame_rate_pass_expected_slot: the planned slot, or the one after now when the pass is late); false: by the planned slot
constexpr u32 kStageCount = 6, kBankCount = 18;
constexpr u64 kHistoryHistogramMax = 1u << 20;  // passes whose cost is kept for the percentiles (the totals go on)
constexpr float kDeltaBuckets[11] = {0.001f, 0.01f, 0.05f, 0.1f, 0.25f, 0.5f, 1.0f, 2.0f, 4.0f, 8.0f, 64.0f};  // the report's histogram of the largest step of a changed buffer

inline bool plausible(u32 bits) {
    const u32 magnitude = bits & 0x7FFFFFFFu;
    return magnitude == 0 || (magnitude >= kPlausibleLow && magnitude < kPlausibleLimit);
}
inline float as_float(u32 bits) { return std::bit_cast<float>(bits); }
inline u32 as_bits(float value) { return std::bit_cast<u32>(value); }

inline u64 mix(u64 a, u64 b) {
    u64 h = (a ^ (b + 0x9E3779B97F4A7C15ull + (a << 6) + (a >> 2))) * 0xBF58476D1CE4E5B9ull;
    return h ^ (h >> 31);
}

// ---- the history ---------------------------------------------------------------------------------------------------------------------

// What the layer remembers of one buffer of one draw: for each word, the content the game last wrote (cur), the value that was shown when it last changed (from) and the pass of
// that change. The value shown at pass P is from + (cur - from) * min(1, (t[P] - t[changed] + d) / T): t[] is the display time (slot) a pass is planned to flip at, d the display
// period (one slot) and T the step period (r slots, frame_rate.h). With passes in every slot, T = R d, this is (P - changed + 1) / R.
struct Entry {
    u64 last_seen = 0;
    u32 words = 0;
    u32 latest = 0;          // the pass of the newest change of any word: once its motion has run for a step period, the whole buffer shows `cur`
    std::vector<u32> data;   // cur[words], from[words], changed[words]
    std::array<u32, 32> shown_head{};  // the first words of the blended copy that was last written to the ring, for the trace (the ring is write-combined memory: slow to read)
    std::vector<float> step;  // per word: the signed step of its latest change that was a number (0: none yet)
    std::vector<u8> wild;    // per word: how many of its latest changes in a row were wild (a jump, or into something that is not a number), up to 3
    u32* cur() { return data.data(); }
    u32* from() { return data.data() + words; }
    u32* changed() { return data.data() + 2 * words; }
};

struct CacheKey {
    u64 address, bytes;
    const void* slot;
    u64 generation;
    bool operator==(const CacheKey& o) const { return address == o.address && bytes == o.bytes && slot == o.slot && generation == o.generation; }
};
struct CacheValue {
    Entry* entry = nullptr;
    bool blended = false;
    u64 offset = 0;
    const u32* shown = nullptr;
};
struct Memo {  // the last buffer a stage's bank was asked for in this pass: a run of draws binds the same camera banks
    u64 pass = ~u64{0};
    CacheKey key{};
    CacheValue value;
};

// ---- the tables ----------------------------------------------------------------------------------------------------------------------------
// Open addressing, linear probing, a power-of-two size. They replace three std::unordered_maps whose nodes were allocated and chased for every draw's buffers (about 5,000 a pass in the
// walk; 150 to 350 ns a buffer that was not in the pass's cache, against about 30 ns for one that was).

inline u64 table_hash(u64 a, u64 b) {
    u64 h = (a ^ (b * 0x9E3779B97F4A7C15ull)) * 0xBF58476D1CE4E5B9ull;
    return h ^ (h >> 29);
}

// The history: draw key -> Entry (a stable address: the pass's cache and memos hold it). A key of 0 is the empty slot (a drawn key of 0 is stored as another number).
struct HistoryTable {
    struct Slot {
        u64 key = 0;
        std::unique_ptr<Entry> entry;
    };
    std::vector<Slot> slots = std::vector<Slot>(1u << 13);
    size_t count = 0;
    static u64 fix(u64 key) { return key ? key : 0x9E3779B97F4A7C15ull; }
    Entry& get(u64 key) {
        key = fix(key);
        for (size_t at = table_hash(key, 1) & (slots.size() - 1);; at = (at + 1) & (slots.size() - 1)) {
            Slot& slot = slots[at];
            if (slot.key == key) return *slot.entry;
            if (slot.key == 0) {
                if ((count + 1) * 2 > slots.size()) {
                    grow();
                    return get(key);
                }
                slot.key = key;
                slot.entry = std::make_unique<Entry>();
                ++count;
                return *slot.entry;
            }
        }
    }
    void grow() { rebuild(slots.size() * 2, [](const Entry&) { return true; }); }
    // Keeps the entries `keep` says (the others are destroyed), in a table of `size` slots.
    template <class Keep>
    size_t rebuild(size_t size, Keep&& keep) {
        std::vector<Slot> old(size);
        old.swap(slots);
        count = 0;
        size_t dropped = 0;
        for (Slot& s : old) {
            if (!s.key) continue;
            if (!keep(*s.entry)) {
                ++dropped;
                continue;
            }
            for (size_t at = table_hash(s.key, 1) & (size - 1);; at = (at + 1) & (size - 1))
                if (!slots[at].key) {
                    slots[at] = std::move(s);
                    ++count;
                    break;
                }
        }
        return dropped;
    }
};

// How many draws of one key a pass had, and the pass before: a draw is the same draw as in the pass before when that had more draws of its key than this draw's place among them.
struct Ordinal {
    u64 pass = ~u64{0}, previous_pass = ~u64{0};
    u32 count = 0, previous_count = 0;
};
struct OrdinalTable {
    struct Slot {
        u64 key = 0;
        Ordinal ordinal;
    };
    std::vector<Slot> slots = std::vector<Slot>(1u << 12);
    size_t count = 0;
    Ordinal& get(u64 key) {
        key = HistoryTable::fix(key);
        for (size_t at = table_hash(key, 2) & (slots.size() - 1);; at = (at + 1) & (slots.size() - 1)) {
            Slot& slot = slots[at];
            if (slot.key == key) return slot.ordinal;
            if (slot.key == 0) {
                if ((count + 1) * 2 > slots.size()) {
                    rebuild(slots.size() * 2, [](const Ordinal&) { return true; });
                    return get(key);
                }
                slot.key = key;
                ++count;
                return slot.ordinal;
            }
        }
    }
    template <class Keep>
    void rebuild(size_t size, Keep&& keep) {
        std::vector<Slot> old(size);
        old.swap(slots);
        count = 0;
        for (Slot& s : old) {
            if (!s.key || !keep(s.ordinal)) continue;
            for (size_t at = table_hash(s.key, 2) & (size - 1);; at = (at + 1) & (size - 1))
                if (!slots[at].key) {
                    slots[at] = s;
                    ++count;
                    break;
                }
        }
    }
};

// The pass's cache: the buffers already asked for in this pass. A slot belongs to the pass its tag names, so the table is never cleared.
struct CacheTable {
    struct Slot {
        CacheKey key{};
        CacheValue value;
        u64 tag = 0;
    };
    std::vector<Slot> slots = std::vector<Slot>(1u << 13);
    u64 tag = 0;
    size_t used = 0;
    void new_pass() {
        ++tag;
        used = 0;
    }
    static size_t index(const CacheKey& k, size_t mask) { return table_hash(table_hash(k.address, k.bytes), table_hash(reinterpret_cast<u64>(k.slot), k.generation)) & mask; }
    const CacheValue* find(const CacheKey& key) const {
        for (size_t at = index(key, slots.size() - 1);; at = (at + 1) & (slots.size() - 1)) {
            const Slot& slot = slots[at];
            if (slot.tag != tag) return nullptr;
            if (slot.key == key) return &slot.value;
        }
    }
    void put(const CacheKey& key, const CacheValue& value) {
        if ((used + 1) * 2 > slots.size()) grow();
        for (size_t at = index(key, slots.size() - 1);; at = (at + 1) & (slots.size() - 1)) {
            Slot& slot = slots[at];
            if (slot.tag != tag) {
                slot = {key, value, tag};
                ++used;
                return;
            }
            if (slot.key == key) {
                slot.value = value;
                return;
            }
        }
    }
    void grow() {
        std::vector<Slot> old(slots.size() * 2);
        old.swap(slots);
        used = 0;
        for (const Slot& s : old)
            if (s.tag == tag) {
                for (size_t at = index(s.key, slots.size() - 1);; at = (at + 1) & (slots.size() - 1))
                    if (slots[at].tag != tag) {
                        slots[at] = s;
                        ++used;
                        break;
                    }
            }
    }
};

struct Counters {
    u64 passes = 0, draws = 0, draws_matched = 0;
    u64 buffers = 0, buffers_cached = 0, buffers_new = 0, buffers_settled = 0, buffers_moving = 0, buffers_written = 0, buffers_skipped_size = 0, buffers_ring_full = 0;
    u64 words_blended = 0, words_changed = 0, pointer_words = 0, snaps = 0, snaps_large = 0, snaps_wrap = 0, gap_resets = 0, evictions = 0, bytes_written = 0, entries_peak = 0;
    u64 ticks_draw_begin = 0, ticks_buffers = 0;
    u64 changed_at_index[16] = {};  // buffers that changed (any word) at the pass index of the step
    float largest_delta = 0.0f;
    u64 delta_histogram[12] = {};  // changed buffers by the largest step of a word (kDeltaBuckets)
};

struct PassTime {  // the display slot of one recent pass
    u64 pass = ~u64{0};
    double slot = 0;     // the slot it is expected to flip at
    double nominal = 0;  // where it would be if the step clock were exact (frame_rate_pass_anchor): the slot less the rounding of its step's update pass to a slot
};

struct State {
    double step_slots = 1.0;  // r = T / d: the step period in display periods (frame_rate_step_slots)
    u32 pass_index = 0;
    u64 pass = ~u64{0};
    double pass_slot = 0;     // the slot of the pass being recorded
    std::array<PassTime, kTimeRing> times{};  // the slots of the last kTimeRing passes that drew, by pass number
    u64 pass_ticks = 0;
    std::mutex report_lock;      // the report reads what a pass adds to these from another thread
    std::vector<u64> pass_cost;  // the layer's time of each finished pass, in clock ticks
    std::vector<u64> pass_cost_kind[2];  // the same, of the update passes (0) and of the render-only passes (1) alone
    std::atomic<u64> history_size{0};
    HistoryTable history;
    CacheTable cache;
    Memo memo[kStageCount][kBankCount];
    OrdinalTable ordinals;
    // the draw begun last
    u64 draw_key = 0;
    u32 draw_ordinal = 0;
    const u32* shown[kStageCount][kBankCount] = {};
    std::vector<u32> scratch;
    std::vector<u8> blendable;                 // scratch: per word of the buffer being processed, whether its change may be blended
    std::vector<std::pair<u64, u64>> pools;    // the live memory pools' GPU address ranges [base, end), sorted: a word pair that is an address into one is a pointer
    Counters counters;
    // the clock the layer measures itself with: the processor's time stamp counter, against the steady clock at the start and at the report
    u64 start_ns = 0, start_ticks = 0;
};

inline u64 ticks() { return __rdtsc(); }
u64 steady_ns() { return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count()); }

State& state() {
    static State* s = [] {
        State* made = new State();
        made->pass_cost.reserve(1 << 16);
        made->start_ns = steady_ns();
        made->start_ticks = ticks();
        return made;
    }();
    return *s;
}

// The display slot of a recent pass that drew; false for a pass older than the ring (or one that never drew), which is longer ago than any motion lasts.
inline bool slot_of(const State& s, u64 pass, double& slot) {
    const PassTime& entry = s.times[pass % kTimeRing];
    if (entry.pass != pass) return false;
    slot = entry.slot;
    return true;
}

// The time a change that began at pass `pass` is counted from (its slot, or its nominal slot); false when the pass is too old to know.
inline bool change_time(const State& s, u64 pass, double& time) {
    const PassTime& entry = s.times[pass % kTimeRing];
    if (entry.pass != pass) return false;
    time = kNominalChange ? entry.nominal : entry.slot;
    return true;
}

// How long ago pass `since` was, in display periods: this pass's slot minus its own (0 for the pass itself), or a negative number when it is too old to know.
inline double slots_since(const State& s, u64 since) {
    double slot;
    return slot_of(s, since, slot) ? s.pass_slot - slot : -1.0;
}

// A motion that started at the pass `since` shows the fraction (slots_since + 1) / r of its way now (1 when it is over); `over` says the whole way has been made. A pass that is not
// known is a motion that is over.
inline bool motion_over(const State& s, u64 since, double& x) {
    double time;
    if (!change_time(s, since, time)) return true;
    x = s.pass_slot - time + 1.0;
    return x >= s.step_slots - kSlotEpsilon;
}

void evict(State& s) {
    const double limit = kEvictSteps * s.step_slots + 0.5;
    s.counters.evictions += s.history.rebuild(s.history.slots.size(), [&](const Entry& e) {
        const double ago = slots_since(s, e.last_seen);
        return !(ago < 0.0 || ago > limit);
    });
    s.ordinals.rebuild(s.ordinals.slots.size(), [&](const Ordinal& o) {
        const double ago = slots_since(s, o.pass);
        return !(ago < 0.0 || ago > limit);
    });
}

void begin_pass(State& s, u64 pass) {
    if (s.pass != ~u64{0}) {
        const std::lock_guard lock(s.report_lock);
        if (s.pass_cost.size() < kHistoryHistogramMax) s.pass_cost.push_back(s.pass_ticks);
        if (s.pass_cost.size() < kHistoryHistogramMax) s.pass_cost_kind[s.pass_index == 0 ? 0 : 1].push_back(s.pass_ticks);  // (the index is still the finished pass's)
    }
    s.pass_ticks = 0;
    s.pass = pass;
    s.step_slots = frame_rate_step_slots();
    s.pass_slot = static_cast<double>(kExpectedSlot ? frame_rate_pass_expected_slot() : frame_rate_pass_slot());
    s.times[pass % kTimeRing] = {pass, s.pass_slot, frame_rate_pass_anchor()};
    s.pass_index = frame_rate_pass_index();
    ++s.counters.passes;
    s.cache.new_pass();
    s.pools.clear();
    nvn_pools_for_each([&](const NvnPool& pool) {
        if (!pool.virtual_pool) s.pools.emplace_back(pool.gpu_base, pool.gpu_base + pool.size);
    });
    std::sort(s.pools.begin(), s.pools.end());
    if (s.pass_index == 0) evict(s);
    s.counters.entries_peak = std::max<u64>(s.counters.entries_peak, s.history.count);
    s.history_size.store(s.history.count, std::memory_order_relaxed);
}

// Whether the two words are a GPU address inside a live memory pool (a pointer the shaders load through: it must never be moved a fraction of the way toward another).
bool is_pointer(const State& s, u32 low, u32 high) {
    if (high >= 0x100u || low < 0x1000u) return false;  // the GPU address space is a few hundred GB, above the first page
    const u64 address = (u64{high} << 32) | low;
    const auto it = std::upper_bound(s.pools.begin(), s.pools.end(), std::make_pair(address, ~u64{0}));
    return it != s.pools.begin() && address < std::prev(it)->second;
}

// What a word's change is: 0 a motion (blended), 1 a large step, 2 a wrap-around in the unit range (jumps: the buffer snaps), 3 not a number. `previous_step` is the signed step the word
// made at its last change (0: none).
inline u32 change_kind(float a, float b, float previous_step) {
    const float step = b - a, length = std::fabs(step);
    const bool large = length > kSnapThreshold, wrap = !large && length > kWrapStep && std::fabs(a) <= 1.0f && std::fabs(b) <= 1.0f;
    if (!large && !wrap) return 0;
    // a step that continues the word's own motion (the same way, not much longer than the one before) is a motion, however long
    if (previous_step != 0.0f && (previous_step > 0.0f) == (step > 0.0f) && length <= kTrendRatio * std::fabs(previous_step)) return 0;
    return large ? 1 : 2;
}

// Takes the game's words `now` into `e` at pass `pass` and leaves the value to show for each word in `shown`; returns whether any differs from `now` (the buffer needs the ring).
bool process(State& s, Entry& e, const u32* now, u32 n, u32 pass, u32* shown) {
    Counters& c = s.counters;
    const double since_last = slots_since(s, e.last_seen);
    if (e.words != n || e.data.empty() || since_last < 0.0 || since_last > s.step_slots + 0.5) {  // new, or not seen for more than a step period: no history to move from
        if (!e.data.empty() && e.words == n) ++c.gap_resets;
        e.words = n;
        e.data.assign(3 * size_t{n}, 0);
        e.step.assign(n, 0.0f);
        e.wild.assign(n, 0);
        std::memcpy(e.cur(), now, size_t{n} * 4);
        std::memcpy(e.from(), now, size_t{n} * 4);
        std::fill_n(e.changed(), n, kSettled);
        e.latest = kSettled;
        e.last_seen = pass;
        ++c.buffers_new;
        return false;
    }
    u32* cur = e.cur();
    u32* from = e.from();
    u32* changed = e.changed();
    double x_latest;
    const bool settled = motion_over(s, e.latest, x_latest);
    if (settled && std::memcmp(cur, now, size_t{n} * 4) == 0) {  // nothing moves: the game's content is shown as it is
        e.last_seen = pass;
        ++c.buffers_settled;
        return false;
    }
    // What changed, and whether a word jumped.
    u32 nchanged = 0;
    bool snap = false, snap_large = false, snap_wrap = false;
    float max_delta = 0.0f;
    s.blendable.assign(n, 0);
    u8* wild = e.wild.data();
    float* step = e.step.data();
    for (u32 w = 0; w < n; ++w) {
        const u32 a = cur[w], b = now[w];
        if (a == b) continue;
        ++nchanged;
        u32 kind = 3;
        if (plausible(a) && plausible(b)) {
            if (w + 1 < n && (is_pointer(s, a, cur[w + 1]) || is_pointer(s, b, now[w + 1]))) {
                ++c.pointer_words;
            } else {
                kind = change_kind(as_float(a), as_float(b), step[w]);
                step[w] = as_float(b) - as_float(a);
            }
        }
        if (kind == 3) step[w] = 0.0f;
        if (kind == 0) {
            wild[w] = 0;
            s.blendable[w] = 1;
            max_delta = std::max(max_delta, std::fabs(as_float(b) - as_float(a)));
            continue;
        }
        // A word that jumps or changes into something that is not a number at every step is not data the shaders move along (the unused words of a buffer hold whatever the memory held
        // before): from its second wild change in a row it is shown as it is, and its jumps no longer make the buffer snap.
        wild[w] = static_cast<u8>(std::min<u32>(wild[w] + 1u, 3u));
        if (kind == 3 || wild[w] >= 2) continue;
        max_delta = std::max(max_delta, std::fabs(as_float(b) - as_float(a)));
        snap = true;
        (kind == 1 ? snap_large : snap_wrap) = true;
    }
    if (nchanged) {
        c.words_changed += nchanged;
        c.largest_delta = std::max(c.largest_delta, max_delta);
        u32 bucket = 0;
        while (bucket < std::size(kDeltaBuckets) && max_delta >= kDeltaBuckets[bucket]) ++bucket;
        ++c.delta_histogram[bucket];
        ++c.changed_at_index[std::min<u32>(s.pass_index, 15)];
    }
    if (snap) {
        ++c.snaps;
        c.snaps_large += snap_large;
        c.snaps_wrap += !snap_large && snap_wrap;
        std::memcpy(cur, now, size_t{n} * 4);
        std::memcpy(from, now, size_t{n} * 4);
        std::fill_n(changed, n, pass);
        e.latest = pass;
        e.last_seen = pass;
        return false;
    }
    const float inverse = 1.0f / static_cast<float>(s.step_slots);
    if (nchanged) {
        // a change that began at pass P (the words of one buffer mostly changed together): the fraction of its way the word was at in the pass this buffer was seen in last, or 1
        u32 memo_pass = kSettled;
        double memo_x = 0.0;
        bool memo_over = true;
        const double slot_last = s.pass_slot - since_last;
        for (u32 w = 0; w < n; ++w) {
            const u32 b = now[w];
            if (cur[w] == b) continue;
            // the value shown in the pass this buffer was seen in last
            if (changed[w] != memo_pass) {
                memo_pass = changed[w];
                double time_changed;
                memo_over = !change_time(s, memo_pass, time_changed) || (memo_x = slot_last - time_changed + 1.0) >= s.step_slots - kSlotEpsilon;
            }
            u32 previous = cur[w];
            if (!memo_over && from[w] != cur[w] && plausible(from[w]) && plausible(cur[w])) {
                const float f = as_float(from[w]), t = as_float(cur[w]);
                previous = as_bits(f + (t - f) * (static_cast<float>(memo_x) * inverse));
            }
            from[w] = s.blendable[w] && plausible(previous) ? previous : b;
            cur[w] = b;
            changed[w] = pass;
        }
        e.latest = pass;
    }
    e.last_seen = pass;
    if (motion_over(s, e.latest, x_latest)) {  // every word has arrived
        ++c.buffers_settled;
        return false;
    }
    ++c.buffers_moving;
    u32 memo_pass = kSettled;
    double memo_x = 0.0;
    bool memo_over = true;
    u64 blended = 0;
    for (u32 w = 0; w < n; ++w) {
        if (changed[w] != memo_pass) {
            memo_pass = changed[w];
            double time_changed;
            memo_over = !change_time(s, memo_pass, time_changed) || (memo_x = s.pass_slot - time_changed + 1.0) >= s.step_slots - kSlotEpsilon;
        }
        u32 value = cur[w];
        if (!memo_over && from[w] != cur[w]) {
            const float f = as_float(from[w]), t = as_float(cur[w]);
            value = as_bits(f + (t - f) * (static_cast<float>(memo_x) * inverse));
        }
        shown[w] = value;
        blended += value != cur[w];
    }
    c.words_blended += blended;
    return blended != 0;
}

}  // namespace

bool vk_interp_on() { return frame_rate_interpolating(); }
u64 vk_interp_ticks() { return ticks(); }

void vk_interp_draw_begin(u64 key, u64 key_ticks) {
    const u64 started = ticks();
    State& s = state();
    const u64 pass = frame_rate_pass_number();
    if (pass != s.pass) begin_pass(s, pass);
    Counters& c = s.counters;
    ++c.draws;
    Ordinal& o = s.ordinals.get(key);
    if (o.pass != pass) {
        o.previous_pass = o.pass;
        o.previous_count = o.count;
        o.pass = pass;
        o.count = 0;
    }
    s.draw_key = key;
    s.draw_ordinal = o.count++;
    if (o.previous_pass + 1 == pass && s.draw_ordinal < o.previous_count) ++c.draws_matched;
    std::memset(s.shown, 0, sizeof s.shown);
    const u64 spent = ticks() - started + key_ticks;
    s.pass_ticks += spent;
    c.ticks_draw_begin += spent;
}

InterpBank vk_interp_bank(u32 nvn_stage, u32 bank, u64 gpu_address, const u32* host, u64 bytes, InterpRing& ring) {
    const u64 started = ticks();
    State& s = state();
    Counters& c = s.counters;
    InterpBank result;
    ++c.buffers;
    const u32 n = static_cast<u32>(bytes / 4);
    const auto finish = [&] {
        const u64 spent = ticks() - started;
        s.pass_ticks += spent;
        c.ticks_buffers += spent;
        return result;
    };
    if (n == 0 || n > kMaxWords || nvn_stage >= kStageCount || bank >= kBankCount) {
        ++c.buffers_skipped_size;
        return finish();
    }
    const CacheKey cache_key{gpu_address, bytes, ring.slot, ring.generation};
    // A buffer another draw of this pass bound already (the camera's, say) is shown as it was then, if the game's words are still the ones it was made from.
    Memo& memo = s.memo[nvn_stage][bank];
    const CacheValue* hit = nullptr;
    if (memo.pass == s.pass && memo.key == cache_key) {
        hit = &memo.value;
    } else {
        hit = s.cache.find(cache_key);
    }
    if (hit && std::memcmp(host, hit->entry->cur(), size_t{n} * 4) == 0) {
        ++c.buffers_cached;
        result = {hit->blended, hit->offset};
        s.shown[nvn_stage][bank] = hit->shown;
        memo = {s.pass, cache_key, *hit};
        return finish();
    }
    const u64 key = mix(mix(s.draw_key, s.draw_ordinal), (u64{nvn_stage} << 8) | bank);
    Entry& entry = s.history.get(key);
    s.scratch.resize(n);
    const bool differs = process(s, entry, host, n, static_cast<u32>(s.pass), s.scratch.data());
    CacheValue value;
    value.entry = &entry;
    if (differs) {
        const u64 offset = (*ring.used + ring.alignment - 1) & ~(ring.alignment - 1);
        if (offset + bytes > ring.capacity) {
            ++c.buffers_ring_full;
        } else {
            std::memcpy(ring.mapped + offset, s.scratch.data(), size_t{n} * 4);
            if (bytes % 4) std::memcpy(ring.mapped + offset + size_t{n} * 4, reinterpret_cast<const u8*>(host) + size_t{n} * 4, bytes % 4);
            *ring.used = (offset + bytes + ring.alignment - 1) & ~(ring.alignment - 1);  // the next set of driver banks starts at an aligned offset too
            vmaFlushAllocation(vk().vma, static_cast<VmaAllocation>(ring.allocation), offset, bytes);
            value.blended = true;
            value.offset = offset;
            std::memcpy(entry.shown_head.data(), s.scratch.data(), std::min<size_t>(size_t{n}, entry.shown_head.size()) * 4);
            value.shown = entry.shown_head.data();
            ++c.buffers_written;
            c.bytes_written += bytes;
        }
    }
    s.cache.put(cache_key, value);
    memo = {s.pass, cache_key, value};
    result = {value.blended, value.offset};
    s.shown[nvn_stage][bank] = value.shown;
    return finish();
}

double vk_interp_pass_slot() { return state().pass_slot; }

const u32* vk_interp_shown(u32 nvn_stage, u32 bank) {
    if (!vk_interp_on() || nvn_stage >= kStageCount || bank >= kBankCount) return nullptr;
    return state().shown[nvn_stage][bank];
}

void vk_interp_report(JsonWriter& json) {
    if (!vk_interp_on()) return;
    State& s = state();
    const Counters& c = s.counters;
    const double ticks_now = static_cast<double>(ticks() - s.start_ticks);
    const double ms_per_tick = ticks_now > 0 ? static_cast<double>(steady_ns() - s.start_ns) / 1e6 / ticks_now : 0.0;
    std::vector<u64> times, kind_times[2];
    {
        const std::lock_guard lock(s.report_lock);
        times = s.pass_cost;
        kind_times[0] = s.pass_cost_kind[0];
        kind_times[1] = s.pass_cost_kind[1];
    }
    for (std::vector<u64>& v : kind_times) std::sort(v.begin(), v.end());
    std::sort(times.begin(), times.end());
    const auto percentile = [&](double p) { return times.empty() ? 0.0 : static_cast<double>(times[std::min<size_t>(times.size() - 1, static_cast<size_t>(p * static_cast<double>(times.size())))]) * ms_per_tick; };
    double sum = 0;
    for (const u64 t : times) sum += static_cast<double>(t);
    json.key("interpolation").begin_object();
    json.field("passes", c.passes).field("draws_seen", c.draws).field("draws_matched_by_the_pass_before", c.draws_matched);
    json.field("buffers_seen", c.buffers).field("buffers_served_from_the_pass_cache", c.buffers_cached).field("buffers_new_or_reset", c.buffers_new).field("history_gap_resets", c.gap_resets);
    json.field("buffers_settled", c.buffers_settled).field("buffers_moving", c.buffers_moving).field("buffers_blended_into_the_ring", c.buffers_written).field("buffers_skipped_by_size", c.buffers_skipped_size).field("buffers_ring_full", c.buffers_ring_full);
    json.field("words_changed", c.words_changed).field("words_blended", c.words_blended).field("pointer_words_not_blended", c.pointer_words);
    json.field("snaps", c.snaps).field("snaps_of_a_step_over_the_threshold", c.snaps_large).field("snaps_of_a_wrap_around_only", c.snaps_wrap).field("largest_change_seen", static_cast<double>(c.largest_delta)).field("evictions", c.evictions);
    json.field("bytes_written", c.bytes_written).field("history_entries", s.history_size.load(std::memory_order_relaxed)).field("history_entries_peak", c.entries_peak);
    json.key("changed_buffers_by_largest_word_step").begin_object();
    for (u32 i = 0; i < 12; ++i) json.field(i == 0 ? std::string("below_0.001") : std::format("from_{}", kDeltaBuckets[i - 1]), c.delta_histogram[i]);
    json.end_object();
    json.key("buffers_changed_at_pass_index").begin_array();
    for (u32 i = 0; i < 16; ++i) json.value(c.changed_at_index[i]);
    json.end_array();
    json.key("layer_ms_per_pass").begin_object().field("mean", times.empty() ? 0.0 : sum / static_cast<double>(times.size()) * ms_per_tick).field("median", percentile(0.5)).field("p99", percentile(0.99));
    json.field("max", times.empty() ? 0.0 : static_cast<double>(times.back()) * ms_per_tick).field("passes_timed", static_cast<u64>(times.size())).end_object();
    for (u32 kind = 0; kind < 2; ++kind) {  // the cost of an update pass against a render-only pass
        const std::vector<u64>& v = kind_times[kind];
        double kind_sum = 0;
        for (const u64 t : v) kind_sum += static_cast<double>(t);
        json.key(kind == 0 ? "layer_ms_per_update_pass" : "layer_ms_per_render_only_pass").begin_object().field("passes_timed", static_cast<u64>(v.size())).field("mean", v.empty() ? 0.0 : kind_sum / static_cast<double>(v.size()) * ms_per_tick);
        json.field("median", v.empty() ? 0.0 : static_cast<double>(v[v.size() / 2]) * ms_per_tick).field("p99", v.empty() ? 0.0 : static_cast<double>(v[std::min(v.size() - 1, v.size() * 99 / 100)]) * ms_per_tick).end_object();
    }
    json.field("ms_total_in_draw_begin_and_hashing", static_cast<double>(c.ticks_draw_begin) * ms_per_tick).field("ms_total_in_buffers", static_cast<double>(c.ticks_buffers) * ms_per_tick);
    json.end_object();
}

}  // namespace ttyd
