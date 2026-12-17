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
constexpr u32 kComputeStage = 5;
constexpr u32 kViewProjection = kInterpViewProjectionOffset / 4, kMatrixWords = kInterpMatrixBytes / 4;
constexpr u32 kViewWords = 12, kViewPairWords = 2 * kViewWords;
constexpr u32 kDuplicateView = 24, kLens = 36, kInverseLens = 52, kInverseViewProjection = 84, kPreviousViewProjection = 100, kEye = 116;
constexpr u32 kRingProjection = 0x40 / 4, kRingViewProjection = 0x80 / 4, kRingInverseRotation = 0xc0 / 4;
constexpr u32 kRingCameraAxis = 0x100 / 4, kRingCameraPosition = 0x110 / 4;
constexpr auto kCameraMatrixWords = [] {
    std::array<u32, kViewPairWords + kMatrixWords> words{};
    constexpr u32 bank = kInterpCameraBank << 14;
    for (u32 i = 0; i < kViewPairWords; ++i) words[i] = bank + i;
    for (u32 i = 0; i < kMatrixWords; ++i) words[kViewPairWords + i] = bank + kViewProjection + i;
    return words;
}();
// The other matrices and the eye position in the full camera layout are
// derived from these two independent inputs.
constexpr auto kCameraInputs = [] {
    std::array<u32, kViewWords + kMatrixWords> words{};
    constexpr u32 bank = kInterpCameraBank << 14;
    for (u32 i = 0; i < kViewWords; ++i) words[i] = bank + i;
    for (u32 i = 0; i < kMatrixWords; ++i) words[kViewWords + i] = bank + kLens + i;
    return words;
}();
constexpr auto kRigidCameraInputs = [] {
    std::array<u32, kViewWords + kMatrixWords> words{};
    constexpr u32 bank = kInterpCameraBank << 14;
    u32 at = 0;
    for (u32 i = 0; i < kViewWords; ++i)
        if (i % 4 != 3) words[at++] = bank + i;
    for (u32 i = 0; i < kMatrixWords; ++i) words[at++] = bank + kLens + i;
    for (u32 i = 0; i < 3; ++i) words[at++] = bank + kEye + i;
    return words;
}();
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

enum class CameraLayout : u8 { ViewPair, Affine, Rigid };

// What the layer remembers of one buffer of one draw: for each word, the content the game last wrote (cur), the value that was shown when it last changed (from) and the pass of
// that change. The value shown at pass P is from + (cur - from) * min(1, (t[P] - t[changed] + d) / T): t[] is the display time (slot) a pass is planned to flip at, d the display
// period (one slot) and T the step period (r slots, frame_rate.h). With passes in every slot, T = R d, this is (P - changed + 1) / R.
struct Entry {
    u64 last_seen = 0;
    u64 pose_step = ~u64{0};
    u64 revision = 0;
    u64 source_pass = ~u64{0}, source_address = 0, source_bytes = 0;
    const Entry* source = nullptr;  // the entry supplying this pass's data, possibly shared with another draw
    bool ambiguous = false;        // several sources have appeared for this draw and bank in one pass
    bool per_pass = false;         // a vertex stream the game rewrote in a render-only pass: made for each pass already, shown as it is (vk_interp_stream)
    CameraLayout camera_layout = CameraLayout::ViewPair;  // the independent fields this camera history tracks
    std::shared_ptr<Entry> camera;  // the camera history this logical graphics consumer saw
    u32 words = 0;
    u32 latest = 0;          // the pass of the newest change of any word: once its motion has run for a step period, the whole buffer shows `cur`
    std::vector<u32> data;   // cur[words], from[words], changed[words]
    std::vector<float> step;  // per word: the signed step of its latest change that was a number (0: none yet)
    std::vector<u8> wild;    // per word: how many of its latest changes in a row were wild (a jump, or into something that is not a number), up to 3
    u32* cur() { return data.data(); }
    u32* from() { return data.data() + words; }
    u32* changed() { return data.data() + 2 * words; }
};

struct CacheKey {
    u64 address, bytes, layout, model_owner;
    const void* slot;
    u64 generation;
    bool operator==(const CacheKey&) const = default;
};
struct CacheValue {
    Entry* entry = nullptr;
    u64 revision = 0;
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
    std::vector<Slot> rehash_slots;  // keep the storage for the next eviction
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
        rehash_slots.resize(size);
        rehash_slots.swap(slots);
        count = 0;
        size_t dropped = 0;
        for (Slot& s : rehash_slots) {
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
        rehash_slots.clear();
        return dropped;
    }
};

// The instances of one bank of one draw key (vk_interp_bank: the key, the stage and the bank; vk_interp_stream: the key and the stream). A key is often drawn several times in a
// pass with different data: the cells of a menu list, the emitters of an effect, identical props. Each draw of it has a history of its own, an instance, found by the order the draws
// come in, checked against their data (claim_instance). `order_prev` holds the instances in the order the last pass that drew the key took them, `order_cur` this pass's.
struct InstanceGroup {
    u64 pass = ~u64{0};
    u32 next_id = 0;
    u32 expected = 0;  // the place in order_prev the next draw of this pass is expected at
    std::vector<u32> order_prev, order_cur;
};
struct GroupTable {
    struct Slot {
        u64 key = 0;
        InstanceGroup group;
    };
    std::vector<Slot> slots = std::vector<Slot>(1u << 12);
    std::vector<Slot> rehash_slots;
    size_t count = 0;
    InstanceGroup& get(u64 key) {
        key = HistoryTable::fix(key);
        for (size_t at = table_hash(key, 3) & (slots.size() - 1);; at = (at + 1) & (slots.size() - 1)) {
            Slot& slot = slots[at];
            if (slot.key == key) return slot.group;
            if (slot.key == 0) {
                if ((count + 1) * 2 > slots.size()) {
                    rebuild(slots.size() * 2, [](const InstanceGroup&) { return true; });
                    return get(key);
                }
                slot.key = key;
                ++count;
                return slot.group;
            }
        }
    }
    template <class Keep>
    void rebuild(size_t size, Keep&& keep) {
        rehash_slots.resize(size);
        rehash_slots.swap(slots);
        count = 0;
        for (Slot& s : rehash_slots) {
            if (!s.key || !keep(s.group)) continue;
            for (size_t at = table_hash(s.key, 3) & (size - 1);; at = (at + 1) & (size - 1))
                if (!slots[at].key) {
                    slots[at] = std::move(s);
                    ++count;
                    break;
                }
        }
        rehash_slots.clear();
    }
};

// The source addresses can rotate at a game step. Within a pass they distinguish draws of the same geometry and material with different uniform data.
struct DrawSeries {
    u64 pass = ~u64{0}, previous_pass = ~u64{0};
    u64 sources = 0;
    bool ambiguous = false;
};
struct DrawTable {
    struct Slot {
        u64 key = 0;
        DrawSeries draw;
    };
    std::vector<Slot> slots = std::vector<Slot>(1u << 12);
    std::vector<Slot> rehash_slots;
    size_t count = 0;
    DrawSeries& get(u64 key) {
        key = HistoryTable::fix(key);
        for (size_t at = table_hash(key, 2) & (slots.size() - 1);; at = (at + 1) & (slots.size() - 1)) {
            Slot& slot = slots[at];
            if (slot.key == key) return slot.draw;
            if (slot.key == 0) {
                if ((count + 1) * 2 > slots.size()) {
                    rebuild(slots.size() * 2, [](const DrawSeries&) { return true; });
                    return get(key);
                }
                slot.key = key;
                ++count;
                return slot.draw;
            }
        }
    }
    template <class Keep>
    void rebuild(size_t size, Keep&& keep) {
        rehash_slots.resize(size);
        rehash_slots.swap(slots);
        count = 0;
        for (Slot& s : rehash_slots) {
            if (!s.key || !keep(s.draw)) continue;
            for (size_t at = table_hash(s.key, 2) & (size - 1);; at = (at + 1) & (size - 1))
                if (!slots[at].key) {
                    slots[at] = s;
                    ++count;
                    break;
                }
        }
        rehash_slots.clear();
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
    static size_t index(const CacheKey& k, size_t mask) {
        return table_hash(table_hash(k.address ^ k.model_owner, k.bytes ^ k.layout), table_hash(reinterpret_cast<u64>(k.slot), k.generation)) & mask;
    }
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
    u64 passes = 0, draws = 0, draws_matched = 0, draws_ambiguous = 0;
    u64 buffers = 0, buffers_cached = 0, buffers_new = 0, buffers_settled = 0, buffers_moving = 0, buffers_written = 0, buffers_skipped_size = 0, buffers_ring_full = 0;
    u64 ambiguous_banks[kBankCount] = {};
    u64 shared_compute_cameras = 0, ambiguous_camera_consumers = 0;
    u64 shared_camera_ring = 0, lagged_camera_ring = 0;
    u64 owned_model_uniforms = 0, ambiguous_owned_models = 0;
    u64 shared_ambiguous_cameras = 0;
    u64 recovered_camera_sources = 0, recovered_moving_cameras = 0;
    u64 rejected_camera_histories = 0, fresh_camera_histories_after_rejection = 0, ambiguous_native_camera_links = 0;
    u64 movie_clock_passes = 0, clock_basis_changes = 0;
    u64 instances_same_words = 0, instances_in_order = 0, instances_realigned = 0, instances_new = 0;  // claim_instance: how each draw of a key found its history
    u64 streams_seen = 0, streams_blended = 0, streams_rewritten_per_pass = 0, streams_unchanged_address = 0;  // vk_interp_stream
    u64 particle_emitters_matched = 0, particle_emitters_unmatched = 0;                                // vk_interp_particle_rewind
    u64 words_blended = 0, words_changed = 0, pointer_words = 0, snaps = 0, snaps_large = 0, snaps_wrap = 0, gap_resets = 0, evictions = 0, bytes_written = 0, entries_peak = 0;
    u64 ticks_draw_begin = 0, ticks_buffers = 0;
    u64 changed_at_index[16] = {};  // buffers that changed (any word) at the pass index of the step
    float largest_delta = 0.0f;
    u64 delta_histogram[12] = {};  // changed buffers by the largest step of a word (kDeltaBuckets)
};

struct PassTime {  // time of one recent pass in the current interpolation basis
    u64 pass = ~u64{0};
    double sample = 0;
    double anchor = 0;  // scheduled step time on an update pass
};
struct CameraSource {
    u64 address;
    std::array<u32, kInterpCameraBytes / 4> raw;
    std::array<u32, kInterpCameraBytes / 4> sampled;
    std::array<u32, kInterpCameraBytes / 4> previous;
    bool has_previous = false;
    CameraLayout layout = CameraLayout::ViewPair;
    std::shared_ptr<Entry> motion;
};
struct CameraRingSource {
    u64 address;
    std::array<u32, kInterpCameraRingBytes / 4> raw;
    std::array<u32, kInterpCameraRingBytes / 4> sampled;
    size_t cameras_checked = 0;
    bool matched = false, lagged = false, conflicted = false, lens_changed = false;
};
struct State {
    double step_span = 1.0, sample_lead = 1.0;
    bool reset_clock = false;
    u64 movie_epoch = 0;
    u32 pass_index = 0;
    u64 step = 0;
    float fraction = 1;
    u64 pass = ~u64{0};
    double sample_time = 0;
    std::array<PassTime, kTimeRing> times{};
    u64 pass_ticks = 0;
    std::mutex report_lock;      // the report reads what a pass adds to these from another thread
    std::vector<u64> pass_cost;  // the layer's time of each finished pass, in clock ticks
    std::vector<u64> pass_cost_kind[2];  // the same, of the update passes (0) and of the render-only passes (1) alone
    std::atomic<u64> history_size{0};
    HistoryTable history;
    CacheTable cache;
    Memo memo[kStageCount][kBankCount];
    DrawTable draws;
    GroupTable groups;
    // the draw begun last
    u64 draw_key = 0, geometry_key = 0;
    float planar_snap = kSnapThreshold;
    float clip_center_y = 0, clip_height = 0;
    const u32* shown[kStageCount][kBankCount] = {};
    std::vector<u32> scratch;
    std::vector<CameraSource> graphics_cameras;
    std::vector<CameraSource> previous_cameras;
    std::vector<CameraRingSource> camera_ring;
    std::vector<std::array<u32, 12>> stencil_views;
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

// The time a change that began at pass `pass` is counted from. A missing entry has no active motion.
inline bool change_time(const State& s, u64 pass, double& time) {
    const PassTime& entry = s.times[pass % kTimeRing];
    if (entry.pass != pass) return false;
    time = kNominalChange ? entry.anchor : entry.sample;
    return true;
}

// Elapsed time since a sampled pass, or a negative number when its time is no longer known.
inline double time_since(const State& s, u64 since) {
    const PassTime& entry = s.times[since % kTimeRing];
    return entry.pass == since ? s.sample_time - entry.sample : -1.0;
}

// Display slots and ordinary uncapped passes include their usual one-sample lead.
// Movie passes sample the elapsed guest time directly.
inline bool motion_over(const State& s, u64 since, double& x) {
    double time;
    if (!change_time(s, since, time)) return true;
    x = s.sample_time - time + s.sample_lead;
    return x >= s.step_span - kSlotEpsilon;
}

void evict(State& s) {
    const double limit = kEvictSteps * s.step_span + s.sample_lead * 0.5;
    s.counters.evictions += s.history.rebuild(s.history.slots.size(), [&](const Entry& e) {
        const double ago = time_since(s, e.source_pass);
        return !(ago < 0.0 || ago > limit);
    });
    s.draws.rebuild(s.draws.slots.size(), [&](const DrawSeries& draw) {
        const double ago = time_since(s, draw.pass);
        return !(ago < 0.0 || ago > limit);
    });
    s.groups.rebuild(s.groups.slots.size(), [&](const InstanceGroup& group) {
        const double ago = time_since(s, group.pass);
        return !(ago < 0.0 || ago > limit);
    });
}

void begin_pass(State& s, u64 pass, u64 movie_epoch) {
    if (s.pass != ~u64{0}) {
        const std::lock_guard lock(s.report_lock);
        if (s.pass_cost.size() < kHistoryHistogramMax) s.pass_cost.push_back(s.pass_ticks);
        if (s.pass_cost.size() < kHistoryHistogramMax) s.pass_cost_kind[s.pass_index == 0 ? 0 : 1].push_back(s.pass_ticks);  // (the index is still the finished pass's)
    }
    s.pass_ticks = 0;
    s.pass = pass;
    const bool basis_changed = s.reset_clock || movie_epoch != s.movie_epoch;
    s.reset_clock = false;
    s.movie_epoch = movie_epoch;
    if (basis_changed) {
        s.times = {};
        for (auto& stage : s.memo) for (Memo& memo : stage) memo = {};
        // Forget the old histories before publishing this pass's new time. A
        // renderer recovery or a movie ending need not have presented yet.
        evict(s);
        ++s.counters.clock_basis_changes;
    }
    if (movie_epoch) {
        const FrameMovieInterpolationTime time = frame_rate_movie_interpolation_time();
        const double sample = static_cast<double>(time.sample_tick);
        s.sample_time = basis_changed ? sample : std::max(s.sample_time, sample);
        s.step_span = static_cast<double>(time.step_ticks);
        s.sample_lead = 0.0;
        s.times[pass % kTimeRing] = {pass, s.sample_time, static_cast<double>(time.anchor_tick)};
        ++s.counters.movie_clock_passes;
    } else {
        s.step_span = frame_rate_step_slots();
        s.sample_lead = 1.0;
        s.sample_time = static_cast<double>(kExpectedSlot ? frame_rate_pass_expected_slot() : frame_rate_pass_slot());
        s.times[pass % kTimeRing] = {pass, s.sample_time, frame_rate_pass_anchor()};
    }
    s.pass_index = frame_rate_pass_index();
    s.step = frame_rate_step_number();
    s.fraction = static_cast<float>(frame_rate_step_fraction_at(s.sample_time, movie_epoch != 0));
    ++s.counters.passes;
    s.cache.new_pass();
    s.previous_cameras.swap(s.graphics_cameras);
    s.graphics_cameras.clear();
    if (basis_changed) s.previous_cameras.clear();
    s.camera_ring.clear();
    s.stencil_views.clear();
    s.pools.clear();
    nvn_pools_for_each([&](const NvnPool& pool) {
        if (!pool.virtual_pool) s.pools.emplace_back(pool.gpu_base, pool.gpu_base + pool.size);
    });
    std::sort(s.pools.begin(), s.pools.end());
    if (s.pass_index == 0 && !basis_changed) evict(s);
    s.counters.entries_peak = std::max<u64>(s.counters.entries_peak, s.history.count);
    s.history_size.store(s.history.count, std::memory_order_relaxed);
}

// Whether the two words are a GPU address inside a live memory pool (a pointer the shaders load through: it must never be moved a fraction of the way toward another).
bool is_pointer(const State& s, u32 low, u32 high) {
    if (high >= 0x100u) return false;  // the GPU address space is a few hundred GB
    const u64 address = (u64{high} << 32) | low;
    const auto it = std::upper_bound(s.pools.begin(), s.pools.end(), std::make_pair(address, ~u64{0}));
    return it != s.pools.begin() && address < std::prev(it)->second;
}

// What a word's change is: 0 a motion (blended), 1 a large step, 2 a wrap-around in the unit range (jumps: the buffer snaps), 3 not a number. `previous_step` is the signed step the word
// made at its last change (0: none). `snap` is the draw's jump threshold: kSnapThreshold, or more in an orthographic canvas whose units are pixels (State::planar_snap: a menu that scrolls
// 40 pixels in a step moves, it does not jump).
inline u32 change_kind(float a, float b, float previous_step, float snap) {
    const float step = b - a, length = std::fabs(step);
    const bool large = length > snap, wrap = !large && length > kWrapStep && std::fabs(a) <= 1.0f && std::fabs(b) <= 1.0f;
    if (!large && !wrap) return 0;
    // a step that continues the word's own motion (the same way, not much longer than the one before) is a motion, however long
    if (previous_step != 0.0f && (previous_step > 0.0f) == (step > 0.0f) && length <= kTrendRatio * std::fabs(previous_step)) return 0;
    return large ? 1 : 2;
}

// Takes the game's words `now` into `e` at pass `pass` and leaves the value to show for each word in `shown`; returns whether any differs from `now` (the buffer needs the ring).
bool process(State& s, Entry& e, const u32* now, u32 n, u32 pass, std::span<const u32> words, bool all_words, u32* shown) {
    Counters& c = s.counters;
    const u32 nread = all_words ? n : static_cast<u32>(words.size());
    const double since_last = time_since(s, e.last_seen);
    if (e.words != n || e.data.empty() || since_last < 0.0 || since_last > s.step_span + s.sample_lead * 0.5) {  // new, or not seen for more than a step period: no history to move from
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
    s.blendable.assign(nread, 0);
    u8* wild = e.wild.data();
    float* step = e.step.data();
    const auto word_at = [&](u32 i) { return all_words ? i : words[i] & 0x3fffu; };
    for (u32 i = 0; i < nread; ++i) {
        const u32 w = word_at(i);
        const u32 a = cur[w], b = now[w];
        if (a == b) continue;
        ++nchanged;
        u32 kind = 3;
        if (plausible(a) && plausible(b)) {
            if (w + 1 < n && (is_pointer(s, a, cur[w + 1]) || is_pointer(s, b, now[w + 1]))) {
                ++c.pointer_words;
            } else {
                kind = change_kind(as_float(a), as_float(b), step[w], s.planar_snap);
                step[w] = as_float(b) - as_float(a);
            }
        }
        if (kind == 3) step[w] = 0.0f;
        if (kind == 0) {
            wild[w] = 0;
            s.blendable[i] = 1;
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
    const float inverse = 1.0f / static_cast<float>(s.step_span);
    if (nchanged) {
        // a change that began at pass P (the words of one buffer mostly changed together): the fraction of its way the word was at in the pass this buffer was seen in last, or 1
        u32 memo_pass = kSettled;
        double memo_x = 0.0;
        bool memo_over = true;
        const double time_last = s.sample_time - since_last;
        for (u32 i = 0; i < nread; ++i) {
            const u32 w = word_at(i);
            const u32 b = now[w];
            if (cur[w] == b) continue;
            // the value shown in the pass this buffer was seen in last
            if (changed[w] != memo_pass) {
                memo_pass = changed[w];
                double time_changed;
                memo_over = !change_time(s, memo_pass, time_changed) || (memo_x = time_last - time_changed + s.sample_lead) >= s.step_span - kSlotEpsilon;
            }
            u32 previous = cur[w];
            if (!memo_over && from[w] != cur[w] && plausible(from[w]) && plausible(cur[w])) {
                const float f = as_float(from[w]), t = as_float(cur[w]);
                previous = as_bits(f + (t - f) * (static_cast<float>(memo_x) * inverse));
            }
            from[w] = s.blendable[i] && plausible(previous) ? previous : b;
            cur[w] = b;
            changed[w] = pass;
        }
        e.latest = pass;
    }
    // Keep the source comparison and the bytes the GPU actually binds exact, including words this shader never reads.
    if (!all_words) std::memcpy(cur, now, size_t{n} * 4);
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
    if (!all_words) std::memcpy(shown, now, size_t{n} * 4);
    for (u32 i = 0; i < nread; ++i) {
        const u32 w = word_at(i);
        if (changed[w] != memo_pass) {
            memo_pass = changed[w];
            double time_changed;
            memo_over = !change_time(s, memo_pass, time_changed) || (memo_x = s.sample_time - time_changed + s.sample_lead) >= s.step_span - kSlotEpsilon;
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

// ---- the instances of a draw key (InstanceGroup) ----------------------------------------------------------------------------------------

constexpr u64 kInstanceSalt = 0x696e7374616e6365ull;  // an instance's history key: mix(group key, salt + instance id)
constexpr u32 kInstanceWindow = 8;                     // how far past the expected place a draw looks for its instance (a row of a menu grid that scrolled out of view: 7 cells)
constexpr float kMuchCloser = 0.25f;                   // a draw takes an instance other than the expected one when its words moved at most this part as far

// How far the game's words `now` are from what an instance's history holds, by the rules of process: `exact` (the same words), `jump` (a word jumped: the instance would snap), the
// words that changed into or out of something that is not a number (`discrete`), and the largest step of a word that is a number (`motion`). Words that change wildly at every step (the
// unused words of a buffer) are not counted.
struct InstanceMatch {
    bool exact = false, jump = false;
    u32 discrete = 0;
    float motion = 0;
    u32 rank() const { return exact ? 0 : jump ? 3 : discrete ? 2 : 1; }
};
InstanceMatch compare_instance(const State& s, Entry& e, const u32* now, u32 n, std::span<const u32> words, bool all_words) {
    InstanceMatch m;
    if (e.words != n || e.data.empty()) {
        m.jump = true;
        return m;
    }
    const u32* cur = e.cur();
    if (std::memcmp(cur, now, size_t{n} * 4) == 0) {
        m.exact = true;
        return m;
    }
    const u32 nread = all_words ? n : static_cast<u32>(words.size());
    for (u32 i = 0; i < nread; ++i) {
        const u32 w = all_words ? i : words[i] & 0x3fffu;
        const u32 a = cur[w], b = now[w];
        if (a == b || e.wild[w] >= 2) continue;
        if (plausible(a) && plausible(b) && !(w + 1 < n && (is_pointer(s, a, cur[w + 1]) || is_pointer(s, b, now[w + 1])))) {
            if (change_kind(as_float(a), as_float(b), e.step[w], s.planar_snap)) m.jump = true;
            else m.motion = std::max(m.motion, std::fabs(as_float(b) - as_float(a)));
        } else {
            ++m.discrete;
        }
    }
    return m;
}

// Whether `a` is a better instance for the draw than `b`. `b_expected`: `b` is the instance at the expected place, which keeps the draw unless `a` moved much less (a sort that swapped
// two draws, a draw added or removed before this one).
bool better_instance(const InstanceMatch& a, const InstanceMatch& b, bool b_expected) {
    if (a.rank() != b.rank()) return a.rank() < b.rank();
    if (a.rank() != 1 && a.rank() != 2) return false;
    if (a.discrete != b.discrete) return a.discrete < b.discrete;
    return b_expected ? a.motion < kMuchCloser * b.motion : a.motion < b.motion;
}

// The instances of `group_key`, their order of the last pass in order_prev (the first draw of the key in a pass moves this pass's order there).
InstanceGroup& instance_group(State& s, u64 group_key) {
    InstanceGroup& g = s.groups.get(group_key);
    if (g.pass != s.pass) {
        if (g.pass != ~u64{0}) g.order_prev.swap(g.order_cur);
        g.order_cur.clear();
        g.pass = s.pass;
        g.expected = 0;
    }
    return g;
}
inline Entry& instance_entry(State& s, u64 group_key, u32 id) { return s.history.get(mix(group_key, kInstanceSalt + id)); }
// Takes the instance at the expected place for this draw, as claim_instance would when its words are the same.
Entry& take_expected(State& s, u64 group_key, InstanceGroup& g) {
    const u32 id = g.order_prev[g.expected++];
    g.order_cur.push_back(id);
    ++s.counters.instances_same_words;
    Entry& entry = instance_entry(s, group_key, id);
    entry.source_pass = s.pass;
    return entry;
}

// The history of this draw's buffer (`now`, n words, read at `words` or all of them) among the instances of `group_key`. A render-only pass repeats its update pass's draws, so the
// instance at the expected place holds the same words; at a game step the draws mostly come in the same order, and when they do not (a sort, a draw added or removed) a nearby instance
// whose words moved much less takes the draw and the expected place follows it. A draw for which no instance is left starts a new one. The instance is claimed for this pass.
Entry& claim_instance(State& s, u64 group_key, const u32* now, u32 n, std::span<const u32> words, bool all_words) {
    Counters& c = s.counters;
    InstanceGroup& g = instance_group(s, group_key);
    const auto entry_of = [&](u32 id) -> Entry& { return instance_entry(s, group_key, id); };
    const auto free_at = [&](u32 place) { return place < g.order_prev.size() && entry_of(g.order_prev[place]).source_pass != s.pass; };
    const u32 expected = g.expected;
    s64 chosen = -1;
    InstanceMatch chosen_match;
    if (free_at(expected)) {
        chosen = expected;
        chosen_match = compare_instance(s, entry_of(g.order_prev[expected]), now, n, words, all_words);
    }
    if (!chosen_match.exact && !g.order_prev.empty()) {
        const u32 first = expected >= 2 ? expected - 2 : 0;
        const u32 last = std::min<u32>(expected + kInstanceWindow, static_cast<u32>(g.order_prev.size()) - 1);
        for (u32 place = first; place <= last; ++place) {
            if (place == expected || !free_at(place)) continue;
            const InstanceMatch m = compare_instance(s, entry_of(g.order_prev[place]), now, n, words, all_words);
            if (chosen < 0 || better_instance(m, chosen_match, chosen == static_cast<s64>(expected))) {
                chosen = place;
                chosen_match = m;
            }
        }
    }
    u32 id;
    if (chosen >= 0) {
        id = g.order_prev[static_cast<size_t>(chosen)];
        g.expected = static_cast<u32>(chosen) + 1;
        if (chosen_match.exact) ++c.instances_same_words;
        else if (chosen == static_cast<s64>(expected)) ++c.instances_in_order;
        else ++c.instances_realigned;
    } else {
        id = g.next_id++;
        ++g.expected;
        ++c.instances_new;
    }
    g.order_cur.push_back(id);
    Entry& entry = entry_of(id);
    entry.source_pass = s.pass;
    return entry;
}

// The camera block begins with a pair of affine 3x4 matrices. Check that they are
// inverses before treating a c5 binding with this size as a camera.
bool has_view_and_inverse(const u32* words) {
    const auto value = [&](u32 at) { return static_cast<double>(as_float(words[at])); };
    for (u32 row = 0; row < 3; ++row) {
        for (u32 col = 0; col < 4; ++col) {
            double product = col == 3 ? value(row * 4 + 3) : 0;
            for (u32 k = 0; k < 3; ++k) product += value(row * 4 + k) * value(12 + k * 4 + col);
            if (!(std::abs(product - (row == col ? 1.0 : 0.0)) < 0.01)) return false;
        }
    }
    return true;
}

// The stencil volume, shadow caster and receiver express the same light
// space in three layouts. It is a coordinate system for a texture regenerated
// this pass. Sampling its forward and inverse transforms independently moves
// the stencil relative to that texture, especially when a target is reused.
bool shadow_coordinates(State& s, u32 bank, u64 bytes, const u32* raw, bool stencil_volume) {
    if (stencil_volume && has_view_and_inverse(raw)) {
        std::array<u32, 12> view;
        std::copy_n(raw + 12, 12, view.begin());
        if (std::ranges::find(s.stencil_views, view) == s.stencil_views.end()) s.stencil_views.push_back(view);
        return true;
    }
    if (!((bank == 14 && bytes == 108) || (bank == 7 && bytes == 192))) return false;
    if (raw[12] || raw[13] || raw[14] || raw[15] != as_bits(1.0f)) return false;
    return std::ranges::any_of(s.stencil_views, [&](const auto& view) {
        // Recover the light's depth range from its depth axis. Different
        // projections can use the same shadow target in this presentation.
        float dot = 0, length_squared = 0;
        for (u32 i = 8; i < 11; ++i) {
            const float z = as_float(raw[i]);
            dot += z * as_float(view[i]);
            length_squared += z * z;
        }
        if (!(length_squared > 0 && dot < 0)) return false;
        const float depth_scale = dot / length_squared;
        for (u32 i = 0; i < 12; ++i) {
            const float projected = as_float(raw[i]);
            const float volume = i < 8 ? 0.5f * projected : (i == 11 ? 0.5f : 0.f) + depth_scale * projected;
            if (!(std::abs(volume - as_float(view[i])) <= 2e-5f * std::max(1.f, std::abs(volume)))) return false;
        }
        return true;
    });
}

using Matrix = std::array<std::array<double, 4>, 4>;
constexpr Matrix kIdentity{{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}};

Matrix read_matrix(const u32* words, u32 rows = 4) {
    Matrix result = kIdentity;
    for (u32 r = 0; r < rows; ++r)
        for (u32 c = 0; c < 4; ++c) result[r][c] = as_float(words[r * 4 + c]);
    return result;
}

void write_matrix(u32* words, const Matrix& matrix, u32 rows = 4) {
    for (u32 r = 0; r < rows; ++r)
        for (u32 c = 0; c < 4; ++c) words[r * 4 + c] = as_bits(static_cast<float>(matrix[r][c]));
}

Matrix multiply(const Matrix& a, const Matrix& b) {
    Matrix result{};
    for (u32 r = 0; r < 4; ++r)
        for (u32 c = 0; c < 4; ++c)
            for (u32 k = 0; k < 4; ++k) result[r][c] += a[r][k] * b[k][c];
    return result;
}

bool matrix_matches(const Matrix& a, const Matrix& b, double tolerance) {
    for (u32 r = 0; r < 4; ++r)
        for (u32 c = 0; c < 4; ++c)
            if (!std::isfinite(b[r][c]) || !(std::abs(a[r][c] - b[r][c]) <= tolerance * std::max(1.0, std::abs(b[r][c])))) return false;
    return true;
}

bool invert(Matrix a, Matrix& inverse) {
    inverse = kIdentity;
    for (u32 i = 0; i < 4; ++i) {
        u32 pivot = i;
        for (u32 r = i + 1; r < 4; ++r)
            if (std::abs(a[r][i]) > std::abs(a[pivot][i])) pivot = r;
        if (!(std::abs(a[pivot][i]) > 1e-10)) return false;
        std::swap(a[i], a[pivot]);
        std::swap(inverse[i], inverse[pivot]);
        const double scale = 1.0 / a[i][i];
        for (u32 c = 0; c < 4; ++c) {
            a[i][c] *= scale;
            inverse[i][c] *= scale;
        }
        for (u32 r = 0; r < 4; ++r) {
            if (r == i) continue;
            const double factor = a[r][i];
            for (u32 c = 0; c < 4; ++c) {
                a[r][c] -= factor * a[i][c];
                inverse[r][c] -= factor * inverse[i][c];
            }
        }
    }
    return true;
}

bool full_camera_layout(const u32* words) {
    if (!std::equal(words, words + kViewWords, words + kDuplicateView)) return false;
    for (u32 r = 0; r < 3; ++r)
        if (words[kEye + r] != words[kViewWords + r * 4 + 3]) return false;
    const Matrix lens = read_matrix(words + kLens), inverse_lens = read_matrix(words + kInverseLens);
    return matrix_matches(multiply(lens, read_matrix(words, 3)), read_matrix(words + kViewProjection), 2e-5) &&
           matrix_matches(multiply(lens, inverse_lens), kIdentity, 2e-4) &&
           matrix_matches(multiply(read_matrix(words + kViewWords, 3), inverse_lens), read_matrix(words + kInverseViewProjection), 5e-4);
}

// A shadow-map caster puts the light's complete projection in the clip field.
// Its view, inverse view and lens are identities, and its duplicate view is
// empty. Real scene cameras also draw depth passes, with a populated view.
bool projection_only_view(const u32* words) {
    for (u32 i = 0; i < kMatrixWords; ++i) {
        const float identity = i % 5 == 0 ? 1.f : 0.f;
        if (as_float(words[kLens + i]) != identity) return false;
        if (i < kViewWords && (as_float(words[i]) != identity || as_float(words[kViewWords + i]) != identity ||
                               as_float(words[kDuplicateView + i]) != 0.f)) return false;
    }
    return true;
}

double dot3(const std::array<double, 4>& a, const std::array<double, 4>& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

bool rigid_view(const Matrix& view) {
    for (u32 r = 0; r < 3; ++r)
        for (u32 c = 0; c <= r; ++c)
            if (std::abs(dot3(view[r], view[c]) - static_cast<double>(r == c)) > 1e-5) return false;
    return true;
}

// A linear blend of camera axes can shorten or skew the view. Restore an
// orthonormal basis and place its origin at the sampled world-space eye.
bool rigid_pose(Matrix& view, Matrix& inverse, const u32* eye) {
    const auto normalize = [](std::array<double, 4>& row) {
        const double length = std::sqrt(dot3(row, row));
        if (!(length > 1e-5)) return false;
        for (u32 c = 0; c < 3; ++c) row[c] /= length;
        return true;
    };
    // Keep the third axis's original handedness, including mirrored views.
    for (u32 r = 0; r < 3; ++r) {
        for (u32 other = 0; other < r; ++other) {
            const double projection = dot3(view[r], view[other]);
            for (u32 c = 0; c < 3; ++c) view[r][c] -= projection * view[other][c];
        }
        if (!normalize(view[r])) return false;
    }
    for (u32 r = 0; r < 3; ++r) {
        view[r][3] = 0.0;
        for (u32 c = 0; c < 3; ++c) {
            view[r][3] -= view[r][c] * as_float(eye[c]);
            inverse[c][r] = view[r][c];
        }
        inverse[r][3] = as_float(eye[r]);
    }
    return true;
}

// Reconstruct the game's dependent matrices from the pose being displayed.
// Preserve the native bits at the endpoint and for an unchanged lens or view.
void derive_camera(CameraSource& source) {
    u32* sampled = source.sampled.data();
    const bool native_view = std::equal(sampled, sampled + kViewWords, source.raw.begin());
    const bool moving_view = !native_view || (source.layout == CameraLayout::Rigid && !std::equal(sampled + kEye, sampled + kEye + 3, source.raw.begin() + kEye));
    const bool moving_lens = !std::equal(sampled + kLens, sampled + kInverseLens, source.raw.begin() + kLens);
    if (!moving_view && !moving_lens) return;
    Matrix view = read_matrix(sampled, 3);
    const Matrix lens = read_matrix(sampled + kLens);
    Matrix inverse_view = read_matrix(sampled + kViewWords, 3), inverse_lens = read_matrix(sampled + kInverseLens);
    bool valid_view = true;
    if (moving_view && source.layout == CameraLayout::Rigid && native_view) {
        // A pure pan keeps both native rotation matrices. Apply the world
        // displacement to the native translation at its original precision.
        for (u32 r = 0; r < 3; ++r) {
            for (u32 c = 0; c < 3; ++c)
                view[r][3] -= view[r][c] * (static_cast<double>(as_float(sampled[kEye + c])) - as_float(source.raw[kEye + c]));
            inverse_view[r][3] = as_float(sampled[kEye + r]);
        }
    } else if (moving_view) {
        valid_view = source.layout == CameraLayout::Rigid ? rigid_pose(view, inverse_view, sampled + kEye) : invert(view, inverse_view);
    }
    if (!valid_view || (moving_lens && !invert(lens, inverse_lens))) {
        source.sampled = source.raw;
        return;
    }
    if (moving_view) {
        if (source.layout == CameraLayout::Rigid) write_matrix(sampled, view, 3);
        write_matrix(sampled + kViewWords, inverse_view, 3);
        std::copy_n(sampled, kViewWords, sampled + kDuplicateView);
        for (u32 r = 0; r < 3; ++r) sampled[kEye + r] = sampled[kViewWords + r * 4 + 3];
    }
    if (moving_lens) write_matrix(sampled + kInverseLens, inverse_lens);
    write_matrix(sampled + kViewProjection, multiply(lens, view));
    write_matrix(sampled + kInverseViewProjection, multiply(inverse_view, inverse_lens));
}

bool shared_camera_word(CameraLayout layout, u32 word) {
    if (layout == CameraLayout::ViewPair) return word < kViewPairWords || (word >= kViewProjection && word < kViewProjection + kMatrixWords);
    return word < kInverseViewProjection + kMatrixWords || (word >= kEye && word < kEye + 3);
}

bool same_camera_pose(const u32* prior, const u32* now) {
    return std::equal(prior, prior + kPreviousViewProjection, now) && std::equal(prior + kEye, prior + kEye + 3, now + kEye);
}

bool orthographic_clip(const u32* words) {
    // The view is affine. Clip w is constant for an orthographic lens and
    // depends on world position for a perspective lens.
    const u32* w = words + kViewProjection + 12;
    return !((w[0] | w[1] | w[2]) & 0x7fffffff) && (w[3] & 0x7fffffff);
}

bool follows_camera(const u32* prior, const u32* now, bool update) {
    return (update && std::equal(prior + kViewProjection, prior + kViewProjection + kMatrixWords, now + kPreviousViewProjection)) || same_camera_pose(prior, now);
}

// A newly visible mesh may be the first draw to bind the camera this pass.
// The full native camera records its previous update's clip matrix. Use that
// link on an update, or the unchanged native pose on a repeat render, when
// the first mesh has no history. A reused address can distinguish otherwise
// identical views. A tie at that address also leaves the views independent.
const CameraSource* previous_camera(State& s, const CameraSource& now) {
    if (now.layout == CameraLayout::ViewPair) return nullptr;
    const CameraSource* match = nullptr;
    const CameraSource* same_address = nullptr;
    bool multiple = false, address_conflict = false;
    for (const CameraSource& prior : s.previous_cameras) {
        if (prior.layout != now.layout || prior.motion->source_pass + 1 != s.pass) continue;
        if (orthographic_clip(prior.raw.data()) != orthographic_clip(now.raw.data()) ||
            !follows_camera(prior.raw.data(), now.raw.data(), s.pass_index == 0)) continue;
        multiple |= match != nullptr;
        match = &prior;
        if (prior.address == now.address) {
            address_conflict |= same_address != nullptr;
            same_address = &prior;
        }
    }
    if (same_address ? address_conflict : multiple) {
        ++s.counters.ambiguous_native_camera_links;
        return nullptr;
    }
    return same_address ? same_address : match;
}

// Sample a graphics camera once. Later graphics and compute bindings of those
// same bytes use this result for the camera fields their shader can interpolate.
const CameraSource* camera_source(State& s, u64 address, const u32* words, bool compute) {
    CameraSource* found = nullptr;
    for (CameraSource& source : s.graphics_cameras) {
        if (source.address == address && same_camera_pose(source.raw.data(), words)) {
            found = &source;
            break;
        }
    }
    if (compute) return found;
    if (!found && !has_view_and_inverse(words)) return nullptr;

    // Each graphics consumer carries its camera's history to the next pass. The
    // physical buffer can rotate and another consumer may be the first one there.
    Entry& consumer = s.history.get(mix(s.geometry_key, ~u64{0}));
    if (!found) {
        CameraSource& source = s.graphics_cameras.emplace_back();
        source.address = address;
        std::copy_n(words, source.raw.size(), source.raw.begin());
        source.sampled = source.raw;
        if (full_camera_layout(words)) source.layout = rigid_view(read_matrix(words, 3)) ? CameraLayout::Rigid : CameraLayout::Affine;
        if (!consumer.ambiguous && consumer.source_pass != ~u64{0} && consumer.source_pass + 1 == s.pass &&
            consumer.camera && consumer.camera->source_pass != s.pass && consumer.camera->camera_layout == source.layout) {
            source.motion = consumer.camera;
        }
        // A mesh can remain visible across a change to a different camera.
        // A rejected history can neither drive motion nor identify the c8 ring's previous pose.
        const bool rejected = source.motion && (orthographic_clip(source.motion->cur()) != orthographic_clip(words) ||
            (source.layout != CameraLayout::ViewPair && !follows_camera(source.motion->cur(), words, s.pass_index == 0)));
        if (rejected) {
            source.motion.reset();
            ++s.counters.rejected_camera_histories;
        }
        bool recovered = false;
        if (!source.motion) {
            if (const CameraSource* prior = previous_camera(s, source)) {
                source.motion = prior->motion;
                recovered = true;
                ++s.counters.recovered_camera_sources;
            }
        }
        if (!source.motion) {
            source.motion = std::make_shared<Entry>();
            s.counters.fresh_camera_histories_after_rejection += rejected;
        }
        source.has_previous = source.motion->words == source.raw.size() && source.motion->last_seen + 1 == s.pass;
        if (source.has_previous) std::copy_n(source.motion->cur(), source.previous.size(), source.previous.begin());
        source.motion->source_pass = s.pass;
        source.motion->camera_layout = source.layout;
        std::span<const u32> inputs = kCameraMatrixWords;
        if (source.layout == CameraLayout::Rigid) inputs = kRigidCameraInputs;
        if (source.layout == CameraLayout::Affine) inputs = kCameraInputs;
        const bool moving = process(s, *source.motion, words, static_cast<u32>(source.raw.size()), static_cast<u32>(s.pass), inputs, false, source.sampled.data());
        if (moving && source.layout != CameraLayout::ViewPair) derive_camera(source);
        s.counters.recovered_moving_cameras += recovered && source.raw != source.sampled;
        found = &source;
    }
    if (!consumer.ambiguous && consumer.source_pass == s.pass && consumer.camera != found->motion) {
        consumer.ambiguous = true;
        ++s.counters.ambiguous_camera_consumers;
    }
    consumer.source_pass = s.pass;
    if (!consumer.ambiguous) consumer.camera = found->motion;
    return found;
}

bool near_camera_value(double actual, double expected) {
    return std::abs(actual - expected) <= 2e-5 * std::max(1.0, std::abs(expected));
}

bool affine_row(const u32* row) {
    return as_float(row[0]) == 0.0f && as_float(row[1]) == 0.0f && as_float(row[2]) == 0.0f && row[3] == as_bits(1.0f);
}

bool projection_matches(const u32* projection, const u32* camera) {
    // The c8 lens is the same camera when projection times view gives the c5 clip matrix.
    for (u32 row = 0; row < 4; ++row) {
        for (u32 col = 0; col < 4; ++col) {
            double product = col == 3 ? as_float(projection[row * 4 + 3]) : 0.0;
            for (u32 k = 0; k < 3; ++k)
                product += static_cast<double>(as_float(projection[row * 4 + k])) * as_float(camera[k * 4 + col]);
            if (!near_camera_value(product, as_float(camera[kViewProjection + row * 4 + col]))) return false;
        }
    }
    return true;
}

bool camera_ring_matches(const u32* ring, const u32* camera) {
    if (std::memcmp(ring, camera, kViewWords * sizeof(u32)) != 0) return false;
    if (!affine_row(ring + kViewWords) || !affine_row(ring + kRingInverseRotation + kViewWords) ||
        !projection_matches(ring + kRingProjection, camera)) return false;
    for (u32 i = 0; i < kMatrixWords; ++i) {
        if (!near_camera_value(as_float(ring[kRingViewProjection + i]), as_float(camera[kViewProjection + i]))) return false;
    }
    for (u32 i = 0; i < 3; ++i) {
        const u32 row = i * 4;
        for (u32 j = 0; j < 3; ++j)
            if (!near_camera_value(as_float(ring[kRingInverseRotation + row + j]), as_float(camera[kViewWords + row + j]))) return false;
        if (as_float(ring[kRingInverseRotation + row + 3]) != 0.0f ||
            !near_camera_value(as_float(ring[kRingCameraAxis + i]), as_float(camera[8 + i]))) return false;
    }
    return true;
}

const CameraRingSource& camera_ring_source(State& s, u64 address, const u32* words) {
    auto it = std::find_if(s.camera_ring.begin(), s.camera_ring.end(), [&](const CameraRingSource& source) {
        return source.address == address && std::memcmp(words, source.raw.data(), sizeof source.raw) == 0;
    });
    const bool new_source = it == s.camera_ring.end();
    CameraRingSource& source = new_source ? s.camera_ring.emplace_back() : *it;
    if (new_source) {
        source.address = address;
        std::copy_n(words, source.raw.size(), source.raw.begin());
    }
    // A later draw can introduce another camera for these same ring bytes.
    while (!source.conflicted && source.cameras_checked < s.graphics_cameras.size()) {
        const CameraSource& camera = s.graphics_cameras[source.cameras_checked++];
        const bool current = camera_ring_matches(words, camera.raw.data());
        const bool previous = !current && camera.has_previous && camera_ring_matches(words, camera.previous.data());
        if (previous && camera.layout == CameraLayout::ViewPair && !projection_matches(words + kRingProjection, camera.raw.data())) {
            source.lens_changed = true;
            continue;
        }
        if (!current && !previous) continue;
        // The effect camera can carry the unshaken position even when its
        // matrices include the hammer shake. Only share the eye if the
        // whole vector belongs to the matched view.
        const auto& matched = current ? camera.raw : camera.previous;
        bool shares_eye = true;
        for (u32 i = 0; i < 3; ++i)
            shares_eye &= near_camera_value(as_float(words[kRingCameraPosition + i]), as_float(matched[kViewWords + 4 * i + 3]));
        auto sample = source.raw;
        // A current ring at its native endpoint already has the game's exact
        // representation, including any rounding from its own matrix writes.
        if (previous || camera.sampled != camera.raw) {
            if (camera.layout != CameraLayout::ViewPair) std::copy_n(camera.sampled.begin() + kLens, kMatrixWords, sample.begin() + kRingProjection);
            std::copy_n(camera.sampled.begin(), kViewWords, sample.begin());
            std::copy_n(camera.sampled.begin() + kViewProjection, kMatrixWords, sample.begin() + kRingViewProjection);
            for (u32 i = 0; i < 3; ++i) {
                const u32 row = i * 4;
                std::copy_n(camera.sampled.begin() + kViewWords + row, 3, sample.begin() + kRingInverseRotation + row);
                sample[kRingCameraAxis + i] = camera.sampled[8 + i];
                if (shares_eye) sample[kRingCameraPosition + i] = camera.sampled[kViewWords + row + 3];
            }
        }
        if (source.matched && source.sampled != sample) {
            source.matched = false;  // two otherwise plausible camera sources disagree
            source.conflicted = true;
            break;
        }
        source.matched = true;
        source.lagged |= previous;
        source.sampled = sample;
    }
    return source;
}

}  // namespace

bool vk_interp_on() { return frame_rate_interpolating(); }
void vk_interp_reset_clock() { state().reset_clock = true; }
u64 vk_interp_ticks() { return ticks(); }

std::span<const u32> InterpBankLayout::read_words(u32 bank, u32 count) const {
    const u32 base = bank << 14, end = base + count;
    if (!indexed_lanes) return {words.begin(), std::lower_bound(words.begin(), words.end(), end)};
    if (count > covered_words_) {
        const u32 first = base + covered_words_;
        auto include = std::lower_bound(words.begin(), words.end(), first);
        auto exclude = std::lower_bound(excluded.begin(), excluded.end(), first);
        for (u32 word = first; word < end; ++word) {
            const bool direct = include != words.end() && *include == word;
            const bool opaque = exclude != excluded.end() && *exclude == word;
            if (direct) ++include;
            if (opaque) ++exclude;
            if (!opaque && (direct || (indexed_lanes & (1u << (word & 3))))) expanded_words_.push_back(word);
        }
        covered_words_ = count;
    }
    if (count == covered_words_) return expanded_words_;
    return {expanded_words_.begin(), std::lower_bound(expanded_words_.begin(), expanded_words_.end(), end)};
}

void vk_interp_draw_begin(u64 key, u64 geometry, u64 sources, u64 key_ticks) {
    const u64 started = ticks();
    State& s = state();
    const u64 pass = frame_rate_pass_number();
    const u64 movie_epoch = frame_rate_movie_interpolation_epoch();
    if (pass != s.pass || movie_epoch != s.movie_epoch) begin_pass(s, pass, movie_epoch);
    Counters& c = s.counters;
    ++c.draws;
    DrawSeries& draw = s.draws.get(key);
    if (draw.pass != pass) {
        draw.previous_pass = draw.pass;
        draw.pass = pass;
        draw.sources = sources;
    } else if (draw.sources != sources) {
        draw.ambiguous = true;
    }
    s.draw_key = key;
    s.geometry_key = geometry;
    s.planar_snap = kSnapThreshold;
    s.clip_height = 0;
    if (draw.ambiguous) ++c.draws_ambiguous;
    else if (draw.previous_pass != ~u64{0} && draw.previous_pass + 1 == pass) ++c.draws_matched;
    std::memset(s.shown, 0, sizeof s.shown);
    const u64 spent = ticks() - started + key_ticks;
    s.pass_ticks += spent;
    c.ticks_draw_begin += spent;
}

namespace {

bool continuous_affine(const u32* previous, const u32* current, const u32* earlier, float planar_snap) {
    for (u32 i = 0; i < 12; ++i)
        if (!std::isfinite(as_float(previous[i])) || !std::isfinite(as_float(current[i]))) return false;
    for (u32 axis = 0; axis < 3; ++axis) {
        float before = 0, after = 0;
        for (u32 row = 0; row < 3; ++row) {
            const float a = as_float(previous[4 * row + axis]), b = as_float(current[4 * row + axis]);
            before += a * a;
            after += b * b;
        }
        // Parts are hidden by collapsing an axis. A blend across that switch
        // would draw a stretched triangle between the hidden and visible poses.
        if (std::min(before, after) < 1e-12f && std::max(before, after) > 1e-8f) return false;
        const u32 translation = 4 * axis + 3;
        const float delta = as_float(current[translation]) - as_float(previous[translation]);
        if (std::abs(delta) > (axis < 2 ? planar_snap : kSnapThreshold)) {
            const float prior_delta = earlier ? as_float(previous[translation]) - as_float(earlier[translation]) : 0.f;
            if (delta * prior_delta <= 0 || std::abs(delta) > kTrendRatio * std::abs(prior_delta)) return false;
        }
    }
    // Changing handedness passes through a singular transform. A mesh that
    // flips its facing must switch all three axes on the same presentation.
    const auto determinant = [](const u32* p) {
        return as_float(p[0]) * (as_float(p[5]) * as_float(p[10]) - as_float(p[6]) * as_float(p[9])) -
               as_float(p[1]) * (as_float(p[4]) * as_float(p[10]) - as_float(p[6]) * as_float(p[8])) +
               as_float(p[2]) * (as_float(p[4]) * as_float(p[9]) - as_float(p[5]) * as_float(p[8]));
    };
    const float a = determinant(previous), b = determinant(current);
    if (std::signbit(a) != std::signbit(b)) return false;
    // A half-turn can also collapse two axes in the linear interpolant even
    // though both endpoints have the same handedness.
    std::array<u32, 12> middle;
    for (u32 i = 0; i < 12; ++i) middle[i] = as_bits(std::lerp(as_float(previous[i]), as_float(current[i]), 0.5f));
    return std::abs(determinant(middle.data())) >= 1e-5f * std::min(std::abs(a), std::abs(b));
}

// Sample one producer's observations of successive game steps. Subsequent
// draws of this step can bind the other ring slot. Keep the selected endpoint.
Entry& pose_endpoints(State& s, u64 key, const u32* raw, u32 count, u32 stride, const u32* uploaded_previous, bool affine) {
    Entry& e = s.history.get(key);
    e.source_pass = s.pass;
    if (e.pose_step != s.step || e.words != count) {
        const bool adjacent = !e.ambiguous && e.words == count && e.pose_step + 1 == s.step;
        e.words = count;
        e.data.resize(2 * count);
        const u32* prior = adjacent ? e.cur() : uploaded_previous;
        if (!prior) prior = raw;
        if (affine) {
            e.wild.resize(count / stride);
            for (u32 i = 0; i < count; i += stride)
                e.wild[i / stride] = std::memcmp(prior + i, raw + i, stride * sizeof(u32)) &&
                                     !continuous_affine(prior + i, raw + i, adjacent ? e.from() + i : nullptr, s.planar_snap);
        }
        std::copy_n(prior, count, e.from());
        std::copy_n(raw, count, e.cur());
        e.pose_step = s.step;
        e.ambiguous = false;
    } else if (!s.pass_index && std::memcmp(raw, e.cur(), count * sizeof(u32))) {
        // Several native endpoints really were used in one update of this
        // view. Keep them distinct until a subsequent step has one endpoint.
        e.ambiguous = true;
    }
    return e;
}

void sample_records(State& s, u64 key, const u32* raw, u32 count, u32 stride, const u32* uploaded_previous,
                    u32 lanes, bool affine, u32* out) {
    Entry& e = pose_endpoints(s, key, raw, count, stride, uploaded_previous, affine);
    if (e.ambiguous) {
        std::copy_n(raw, count, out);
        return;
    }
    for (u32 start = 0; start < count; start += stride) {
        const u32* current = e.cur() + start;
        const u32* previous = e.from() + start;
        std::copy_n(current, stride, out + start);
        if (s.fraction >= 1 || !std::memcmp(previous, current, stride * sizeof(u32))) continue;
        if (affine && e.wild[start / stride]) {
            // Two alternating tiles scroll through a one-tile-high scissor.
            // A vertical jump between opposite outer margins recycles a tile.
            // Follow the short path and switch sides only when fully clipped.
            const float h = s.clip_height;
            if (count == 12 && h > 0.f && std::equal(previous, previous + 7, current) &&
                std::equal(previous + 8, previous + 12, current + 8)) {
                const float a = as_float(previous[7]) - s.clip_center_y, b = as_float(current[7]) - s.clip_center_y;
                if (std::max(std::abs(a), std::abs(b)) <= h + 0.01f && std::abs(b - a) > 1.5f * h) {
                    const float y = std::lerp(a + std::copysign(2.f * h, b), b, s.fraction);
                    out[7] = as_bits(s.clip_center_y + std::remainder(y, 2.f * h));
                }
            }
            continue;
        }
        for (u32 j = 0; j < stride; ++j) {
            if (!(lanes & (1u << j)) || previous[j] == current[j]) continue;
            const float a = as_float(previous[j]), b = as_float(current[j]);
            if (std::isfinite(a) && std::isfinite(b)) out[start + j] = as_bits(std::lerp(a, b, s.fraction));
        }
    }
}

void sample_producer(State& s, const InterpProducer& producer, u32 bank, u64 key, const u32* raw, u32 n,
                     const InterpBankLayout& layout) {
    std::copy_n(raw, n, s.scratch.begin());
    if (bank == 10) {
        const auto& pose = *producer.shape;
        const u32* previous = std::equal(pose.current.begin(), pose.current.end(), raw) ? pose.previous.data() : nullptr;
        sample_records(s, key, raw, 12, 12, previous, 0xfff, true, s.scratch.data());
    } else if (bank == 8) {
        const u32 stride = producer.batch_palette ? 16 : 12;
        sample_records(s, key, raw, n, stride, producer.previous_palette, 0xffff, true, s.scratch.data());
    } else if (bank == 12 && n == kSpriteBankWords) {
        // A sprite can move between animation batches and between the two
        // visibility lists. The source index is shared by all those draws.
        for (size_t slot = 0; slot < producer.instances.size(); ++slot) {
            const u64 item = mix(key, producer.instances[slot]);
            const size_t start = kSpriteInstanceWords * slot;
            sample_records(s, item, raw + start, 12, 12, nullptr, 0xfff, true, s.scratch.data() + start);
        }
    } else {
        // The source ordinals are recorded before the producer advances the
        // compacted output slot. Each page of the matrix bank uses this order.
        const auto selected = bank == 13 ? layout.read_words(bank, n) : std::span<const u32>{};
        for (u32 page = 0; page < n / (512 * 12); ++page) {
            for (size_t slot = 0; slot < producer.instances.size(); ++slot) {
                const u32 start = (page * 512 + static_cast<u32>(slot)) * 12;
                u32 lanes = 0xfff;
                if (bank == 13) {
                    lanes = 0;
                    for (u32 j = 0; j < 12; ++j)
                        if (j != 1 && std::ranges::binary_search(selected, (bank << 14) + start + j)) lanes |= 1u << j;
                }
                const u64 item = mix(key, (u64{page} << 32) | producer.instances[slot]);
                sample_records(s, item, raw + start, 12, 12, nullptr, lanes, bank == 12, s.scratch.data() + start);
            }
        }
    }
}

}  // namespace

VertexAnimationBlend vk_interp_vertex_animation(u32 count_bits, u32 frame_bits) {
    State& s = state();
    const u32 raw[] = {count_bits, frame_bits};
    Entry& e = pose_endpoints(s, mix(s.draw_key, 0x766174), raw, 2, 2, nullptr, false);
    if (e.ambiguous || e.from()[0] != count_bits || !std::equal(std::begin(raw), std::end(raw), e.cur()) || s.fraction >= 1.f) return {};
    const float count = as_float(count_bits), frame = as_float(frame_bits), previous = as_float(e.from()[1]);
    if (!std::isfinite(count) || count < 2 || count != std::floor(count) ||
        !std::isfinite(frame) || frame != std::floor(frame) || !std::isfinite(previous) || previous != std::floor(previous)) return {};
    // Only successive poses (in either direction, including a loop). A gap,
    // changed atlas, or seek presents the game's exact sample.
    if (frame < 0 || frame >= count || previous < 0 || previous >= count) return {};
    const float distance = std::abs(frame - previous);
    if (distance != 1.f && distance != count - 1.f) return {};
    const float phase = previous * (1.f / count);
    return {phase - std::floor(phase), 1.f - s.fraction, {}};
}

ParticleRewind vk_interp_particle_rewind(u64 emitter_key, u32 clock_bits, u32 step_bits) {
    State& s = state();
    // The emitter's draws of a pass in their order: an effect that runs one emitter twice (two instances of one effect) draws both in the order it keeps them, and each has its clock.
    InstanceGroup& order = s.groups.get(mix(emitter_key, 0x6f72646572ull));
    if (order.pass != s.pass) {
        order.pass = s.pass;
        order.order_cur.clear();
    }
    const u64 key = mix(mix(emitter_key, 0x7061727469636c65ull), order.order_cur.size());
    order.order_cur.push_back(0);
    const u32 raw[] = {clock_bits, step_bits};
    Entry& e = pose_endpoints(s, key, raw, 2, 2, nullptr, false);
    ParticleRewind none;
    none.key = key;
    if (e.ambiguous || !std::equal(std::begin(raw), std::end(raw), e.cur()) || s.fraction >= 1.f) return none;
    const float clock = as_float(clock_bits), previous = as_float(e.from()[0]);
    const float step = as_float(step_bits), previous_step = as_float(e.from()[1]);
    const float elapsed = clock - previous;
    // The clock names the start of the compute step. It advances by the
    // preceding duration, but the displacement just written was divided by
    // the current duration. They differ when the update interval changes.
    if (!(elapsed > 0 && step > 0 && previous_step > 0) || !std::isfinite(elapsed) || !std::isfinite(step) ||
        previous + previous_step != clock) {
        ++s.counters.particle_emitters_unmatched;
        return none;
    }
    ++s.counters.particle_emitters_matched;
    const float weight = 1.f - s.fraction;
    ParticleRewind rewind;
    rewind.position = step * weight;
    rewind.clock = elapsed * weight;
    rewind.previous_weight = weight;
    rewind.key = key;
    return rewind;
}

InterpBank vk_interp_stream(u32 stream, u64 gpu_address, const u32* host, u64 bytes, InterpRing& ring) {
    const u64 started = ticks();
    State& s = state();
    Counters& c = s.counters;
    InterpBank result;
    const auto finish = [&] {
        const u64 spent = ticks() - started;
        s.pass_ticks += spent;
        c.ticks_buffers += spent;
        return result;
    };
    const u32 n = static_cast<u32>(bytes / 4);
    if (n == 0 || n > kMaxWords || bytes % 4) return finish();
    ++c.streams_seen;
    const u64 group_key = mix(s.draw_key, 0x73747265616d0000ull | stream);
    {
        // The stream at the address the expected instance read it from in the last pass, its motion over: a mesh the game does not rewrite between steps (the streams it builds
        // each step are allocated anew), passed through without comparing its bytes.
        InstanceGroup& g = instance_group(s, group_key);
        if (g.expected < g.order_prev.size()) {
            Entry& e = instance_entry(s, group_key, g.order_prev[g.expected]);
            double x;
            if (e.source_pass != s.pass && e.source_address == gpu_address && e.source_bytes == bytes && e.words == n && motion_over(s, e.latest, x)) {
                take_expected(s, group_key, g).last_seen = s.pass;
                ++c.streams_unchanged_address;
                return finish();
            }
        }
    }
    Entry& entry = claim_instance(s, group_key, host, n, {}, true);
    entry.source_address = gpu_address;
    entry.source_bytes = bytes;
    // Vertices the game writes again in a render-only pass are made for that pass already (a text quad sampled for it, a clock read): they are shown as they are, from then on.
    if (!entry.per_pass && s.pass_index != 0 && entry.words == n && !entry.data.empty() && std::memcmp(entry.cur(), host, size_t{n} * 4) != 0) {
        entry.per_pass = true;
        ++c.streams_rewritten_per_pass;
    }
    if (entry.per_pass) {
        if (entry.words == n && !entry.data.empty()) std::memcpy(entry.cur(), host, size_t{n} * 4);  // (the next draws find this instance by its words)
        return finish();
    }
    s.scratch.resize(n);
    if (!process(s, entry, host, n, static_cast<u32>(s.pass), {}, true, s.scratch.data())) return finish();
    const u64 offset = (*ring.used + ring.alignment - 1) & ~(ring.alignment - 1);
    if (offset + bytes > ring.capacity) {
        ++c.buffers_ring_full;
        return finish();
    }
    std::memcpy(ring.mapped + offset, s.scratch.data(), bytes);
    *ring.used = (offset + bytes + ring.alignment - 1) & ~(ring.alignment - 1);
    vmaFlushAllocation(vk().vma, static_cast<VmaAllocation>(ring.allocation), offset, bytes);
    ++c.streams_blended;
    c.bytes_written += bytes;
    result = {true, offset};
    return finish();
}

InterpBank vk_interp_bank(u32 nvn_stage, u32 bank, const InterpBankLayout& layout, u64 gpu_address, const u32* host, u64 bytes, InterpRing& ring, InterpProducer producer) {
    const u64 started = ticks();
    State& s = state();
    Counters& c = s.counters;
    InterpBank result;
    ++c.buffers;
    const u64 model_owner = producer.owner;
    const bool owned_model = bank == 10 && model_owner;
    if (owned_model) ++c.owned_model_uniforms;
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
    const bool compute = nvn_stage == kComputeStage;
    // The interaction map writer at main 0x3795cc stores its integer texel
    // origin followed by the two world-to-texture scales. The origin moves
    // with the texture copy. Blending it shifts the field under the plants.
    if (bank == 14 && bytes == 28 && host[2] == as_bits(1.f / 128.f) && host[3] == as_bits(-1.f / 512.f)) return finish();
    if (producer.depth_view && bytes == kInterpCameraBytes && projection_only_view(host)) return finish();
    if (shadow_coordinates(s, bank, bytes, host, producer.stencil_volume)) return finish();
    const bool typed = model_owner && ((bank == 10 && producer.shape && n >= 12) ||
                       (bank == 8 && n % (producer.batch_palette ? 16 : 12) == 0) ||
                       (bank == 12 && n == kSpriteBankWords && !producer.instances.empty() && producer.instances.size() <= kSpriteInstanceCapacity) ||
                       ((bank == 12 || bank == 13) && !producer.instances.empty() && producer.instances.size() <= 512 &&
                        n == (bank == 12 ? 2u : 1u) * 512 * 12));
    const CameraSource* camera = bank == kInterpCameraBank && bytes == kInterpCameraBytes ? camera_source(s, gpu_address, host, compute) : nullptr;
    // The vertex camera is bound before the pose banks. In an orthographic
    // canvas the translations can be in pixels. Allow a quarter of the short
    // side in one step, while retaining the jump check for reel wraps.
    // Depth and color passes must sample the same pose or moving folds can
    // fail the depth test. Projection-only shadow views were excluded above.
    if (nvn_stage == 0 && camera && orthographic_clip(host)) {
        const float scale = std::max(std::abs(as_float(host[kLens])), std::abs(as_float(host[kLens + 5])));
        if (scale > 0.f) s.planar_snap = std::max(kSnapThreshold, 0.5f / scale);
        const u32* y = host + kViewProjection + 4;
        if (producer.clip_height && as_float(y[0]) == 0.f && as_float(y[2]) == 0.f && as_float(y[1]) != 0.f) {
            s.clip_center_y = (producer.clip_center_y - as_float(y[3])) / as_float(y[1]);
            s.clip_height = producer.clip_height / std::abs(as_float(y[1]));
        }
    }
    if (compute) {
        if (!camera) return finish();
        ++c.shared_compute_cameras;
    }
    const CameraRingSource* camera_ring = nullptr;
    if (!typed && !compute && bank == kInterpCameraRingBank && bytes == kInterpCameraRingBytes) {
        const CameraRingSource& candidate = camera_ring_source(s, gpu_address, host);
        if (candidate.matched) {
            camera_ring = &candidate;
            ++c.shared_camera_ring;
            c.lagged_camera_ring += candidate.lagged;
        } else if (candidate.conflicted || candidate.lens_changed) return finish();
    }
    if (!typed && !camera_ring && !layout.indexed_lanes && (layout.words.empty() || layout.words.front() >= (bank << 14) + n)) return finish();
    u64 key = mix(model_owner ? s.geometry_key : s.draw_key, (u64{nvn_stage} << 8) | bank);
    if (model_owner) key = mix(key, model_owner);
    if (typed) key = mix(mix(0x706f7365, bank), model_owner);
    if (camera_ring) key = mix(key, gpu_address);
    if (!typed && !camera && !camera_ring && !model_owner) {
        // A buffer of the draw's own (no camera, no owner that names it): each draw of the key has its history (claim_instance). A buffer another draw of this pass bound already is
        // shown as it was then, if the game's words are still the ones it was made from.
        const CacheKey cache_key{gpu_address, bytes, layout.key, 0, ring.slot, ring.generation};
        Memo& memo = s.memo[nvn_stage][bank];
        const CacheValue* hit = memo.pass == s.pass && memo.key == cache_key ? &memo.value : s.cache.find(cache_key);
        if (hit && hit->revision == hit->entry->revision && hit->entry->words == n && std::memcmp(host, hit->entry->cur(), size_t{n} * 4) == 0) {
            ++c.buffers_cached;
            result = {hit->blended, hit->offset};
            s.shown[nvn_stage][bank] = hit->shown;
            memo = {s.pass, cache_key, *hit};
            return finish();
        }
        const bool all_words = layout.indirect;
        const auto selected = all_words ? std::span<const u32>{} : layout.read_words(bank, n);
        s.scratch.resize(n);
        Entry& instance = claim_instance(s, key, host, n, selected, all_words);
        instance.source = &instance;
        CacheValue value;
        value.entry = &instance;
        value.revision = instance.revision;
        if (process(s, instance, host, n, static_cast<u32>(s.pass), selected, all_words, s.scratch.data())) {
            const u64 offset = (*ring.used + ring.alignment - 1) & ~(ring.alignment - 1);
            if (offset + bytes > ring.capacity) {
                ++c.buffers_ring_full;
            } else {
                std::memcpy(ring.mapped + offset, s.scratch.data(), size_t{n} * 4);
                if (bytes % 4) std::memcpy(ring.mapped + offset + size_t{n} * 4, reinterpret_cast<const u8*>(host) + size_t{n} * 4, bytes % 4);
                *ring.used = (offset + bytes + ring.alignment - 1) & ~(ring.alignment - 1);
                vmaFlushAllocation(vk().vma, static_cast<VmaAllocation>(ring.allocation), offset, bytes);
                value.blended = true;
                value.offset = offset;
                value.shown = reinterpret_cast<const u32*>(ring.mapped + offset);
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
    Entry& entry = s.history.get(key);
    if (entry.source_pass != s.pass) {
        entry.source_pass = s.pass;
        entry.source_address = gpu_address;
        entry.source_bytes = bytes;
        entry.source = nullptr;
    } else if (!typed && (entry.source_address != gpu_address || entry.source_bytes != bytes ||
               (entry.source && std::memcmp(host, entry.source->data.data(), size_t{n} * 4) != 0))) {
        entry.ambiguous = true;
    }
    if (entry.ambiguous) {
        ++c.ambiguous_banks[bank];
        if (owned_model) ++c.ambiguous_owned_models;
        // A draw with multiple sources cannot supply a material history. Its
        // verified camera can still provide exactly the fields this stage reads.
        if ((!camera || camera->sampled == camera->raw) && (!camera_ring || camera_ring->sampled == camera_ring->raw)) return finish();
    }
    u64 layout_key = camera_ring ? mix(layout.key, ~u64{0}) : compute ? mix(layout.key, kComputeStage) : layout.key;
    if (typed) {
        layout_key = mix(layout_key, key);
        for (u32 id : producer.instances) layout_key = mix(layout_key, id);
    }
    const CacheKey cache_key{gpu_address, bytes, layout_key, model_owner, ring.slot, ring.generation};
    // A buffer another draw of this pass bound already (the camera's, say) is shown as it was then, if the game's words are still the ones it was made from.
    Memo& memo = s.memo[nvn_stage][bank];
    const CacheValue* hit = nullptr;
    if (!entry.ambiguous) {
        if (memo.pass == s.pass && memo.key == cache_key) hit = &memo.value;
        else hit = s.cache.find(cache_key);
    }
    if (hit && hit->revision == hit->entry->revision && hit->entry->words == n && std::memcmp(host, hit->entry->cur(), size_t{n} * 4) == 0) {
        entry.source = hit->entry;
        ++c.buffers_cached;
        result = {hit->blended, hit->offset};
        s.shown[nvn_stage][bank] = hit->shown;
        memo = {s.pass, cache_key, *hit};
        return finish();
    }
    s.scratch.resize(n);
    const bool all_words = !camera_ring && layout.indirect;
    const auto selected = typed || camera_ring || all_words ? std::span<const u32>{} : layout.read_words(bank, n);
    bool differs;
    if (typed) {
        sample_producer(s, producer, bank, mix(key, 0x6a6f696e74), host, n, layout);
        entry.words = n;
        entry.data.assign(host, host + n);
        ++entry.revision;
        differs = std::memcmp(s.scratch.data(), host, size_t{n} * 4) != 0;
    } else {
        differs = !entry.ambiguous && process(s, entry, host, n, static_cast<u32>(s.pass), compute ? std::span<const u32>{} : selected, all_words, s.scratch.data());
    }
    if (camera_ring) {
        std::copy(camera_ring->sampled.begin(), camera_ring->sampled.end(), s.scratch.begin());
        differs = camera_ring->sampled != camera_ring->raw;
    } else if (camera) {
        if (!differs) std::memcpy(s.scratch.data(), host, size_t{n} * 4);
        if (all_words) {
            for (u32 word = 0; word < n; ++word)
                if (shared_camera_word(camera->layout, word)) s.scratch[word] = camera->sampled[word];
        } else {
            for (const u32 packed : selected) {
                const u32 word = packed & 0x3fffu;
                if (shared_camera_word(camera->layout, word)) s.scratch[word] = camera->sampled[word];
            }
        }
        differs = std::memcmp(s.scratch.data(), host, size_t{n} * 4) != 0;
    }
    CacheValue value;
    value.entry = &entry;
    value.revision = entry.revision;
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
            value.shown = reinterpret_cast<const u32*>(ring.mapped + offset);
            ++c.buffers_written;
            c.shared_ambiguous_cameras += entry.ambiguous;
            c.bytes_written += bytes;
        }
    }
    if (!entry.ambiguous) {
        entry.source = &entry;
        s.cache.put(cache_key, value);
        memo = {s.pass, cache_key, value};
    }
    result = {value.blended, value.offset};
    s.shown[nvn_stage][bank] = value.shown;
    return finish();
}

double vk_interp_pass_slot() { return state().movie_epoch ? static_cast<double>(state().pass) : state().sample_time; }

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
    json.field("passes", c.passes).field("draws_seen", c.draws).field("draws_matched_by_the_pass_before", c.draws_matched).field("draws_with_ambiguous_sources", c.draws_ambiguous);
    json.field("passes_using_movie_clock", c.movie_clock_passes).field("interpolation_clock_changes", c.clock_basis_changes);
    json.key("draw_instances").begin_object().field("what", "the draws of a key in a pass each have their history: found holding the same words, at the expected place, at another place nearby, or new");
    json.field("same_words", c.instances_same_words).field("in_order", c.instances_in_order).field("realigned", c.instances_realigned).field("new", c.instances_new).end_object();
    json.key("vertex_streams").begin_object().field("what", "the CPU-visible vertex streams of 16 KiB or less a draw reads, blended between the game's steps like its uniform buffers");
    json.field("seen", c.streams_seen).field("passed_through_at_the_same_address", c.streams_unchanged_address).field("blended", c.streams_blended).field("rewritten_in_render_only_passes", c.streams_rewritten_per_pass).end_object();
    json.field("particle_emitters_rewound", c.particle_emitters_matched).field("particle_emitters_without_a_continuous_clock", c.particle_emitters_unmatched);
    json.field("buffers_seen", c.buffers).field("buffers_served_from_the_pass_cache", c.buffers_cached).field("buffers_new_or_reset", c.buffers_new).field("history_gap_resets", c.gap_resets);
    json.field("buffers_settled", c.buffers_settled).field("buffers_moving", c.buffers_moving).field("buffers_blended_into_the_ring", c.buffers_written).field("buffers_skipped_by_size", c.buffers_skipped_size).field("buffers_ring_full", c.buffers_ring_full);
    json.field("shared_compute_camera_bindings", c.shared_compute_cameras).field("ambiguous_camera_consumers", c.ambiguous_camera_consumers);
    json.field("ambiguous_draws_using_shared_camera", c.shared_ambiguous_cameras);
    json.field("camera_histories_from_native_link", c.recovered_camera_sources).field("moving_cameras_from_native_link", c.recovered_moving_cameras);
    json.field("camera_consumer_histories_rejected", c.rejected_camera_histories).field("camera_histories_restarted_after_rejection", c.fresh_camera_histories_after_rejection);
    json.field("ambiguous_native_camera_links", c.ambiguous_native_camera_links);
    json.field("shared_camera_ring_bindings", c.shared_camera_ring).field("lagged_camera_ring_bindings", c.lagged_camera_ring);
    json.field("model_uniforms_with_owner", c.owned_model_uniforms).field("ambiguous_model_uniforms_with_owner", c.ambiguous_owned_models);
    json.key("ambiguous_uniforms_by_bank").begin_object();
    for (u32 bank = 3; bank < kBankCount; ++bank)
        if (c.ambiguous_banks[bank]) json.field(std::format("c{}", bank), c.ambiguous_banks[bank]);
    json.end_object();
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
