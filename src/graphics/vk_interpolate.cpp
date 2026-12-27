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
#include <utility>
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
constexpr u32 kDuplicateView = 24, kLens = 36, kInverseLens = 52, kInverseViewProjection = 84, kPreviousViewProjection = 100, kEye = 116, kNear = 120, kFar = 121;
constexpr u32 kRingProjection = 0x40 / 4, kRingViewProjection = 0x80 / 4, kRingInverseRotation = 0xc0 / 4;
constexpr u32 kRingCameraAxis = 0x100 / 4, kRingCameraPosition = 0x110 / 4;
constexpr u32 kRingDepthRange = 0x120 / 4;                      // near, far, near * far, far - near
constexpr u32 kOcclusionWords = 12, kOcclusionDepthScale = 2;  // c7 of the ambient-occlusion stages: 1 / near - 1 / far, then -1 / near
constexpr auto kCameraMatrixWords = [] {
    std::array<u32, kViewPairWords + kMatrixWords> words{};
    constexpr u32 bank = kInterpCameraBank << 14;
    for (u32 i = 0; i < kViewPairWords; ++i) words[i] = bank + i;
    for (u32 i = 0; i < kMatrixWords; ++i) words[kViewPairWords + i] = bank + kViewProjection + i;
    return words;
}();
// Interpolate the view and the lens's X and Y rows. Keep clip Z and W
// together at the game's current depth range. A near-plane switch can make
// only one depth coefficient trip the jump check, clipping distant scenery
// if the other coefficient is still moving. The depth buffer of every pass is
// therefore drawn with the current range, and whatever turns its values back
// into distances has to use that range too: near and far in this block
// (shared_camera_word), their copies in the c8 ring (camera_ring_source) and
// the ambient-occlusion scale in c7 (occlusion_depth_scale). While the near
// plane follows a camera move, a blended copy puts every depth off by a few
// percent in the passes between two steps, and reflections hit and miss.
constexpr u32 kFramingWords = 2 * 4;
constexpr auto kCameraInputs = [] {
    std::array<u32, kViewWords + kFramingWords> words{};
    constexpr u32 bank = kInterpCameraBank << 14;
    for (u32 i = 0; i < kViewWords; ++i) words[i] = bank + i;
    for (u32 i = 0; i < kFramingWords; ++i) words[kViewWords + i] = bank + kLens + i;
    return words;
}();
constexpr auto kRigidCameraInputs = [] {
    // Rigid views derive the translation column from the world-space eye.
    auto words = kCameraInputs;
    for (u32 i = 0; i < 3; ++i) words[4 * i + 3] = (kInterpCameraBank << 14) + kEye + i;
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

// What the layer remembers of one buffer of one draw: for each word, the content the game last wrote (cur), the value its last change starts from (from) and the pass of
// that change. The value shown at pass P is from + (cur - from) * min(1, (t[P] - t[changed] + d) / T): t[] is the display time (slot) a pass is planned to flip at, d the display
// period (one slot) and T the step period (r slots, frame_rate.h). With passes in every slot, T = R d, this is (P - changed + 1) / R.
struct Entry {
    u64 last_seen = 0;
    u64 pose_step = ~u64{0};
    u64 revision = 0;
    u64 source_pass = ~u64{0}, source_address = 0, source_bytes = 0;
    const Entry* source = nullptr;  // the entry supplying this pass's data, possibly shared with another draw
    bool ambiguous = false;        // several sources have appeared for this draw and bank in one pass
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

// The source addresses can rotate at a game step. Within a pass they distinguish draws of the same geometry and material with different uniform data.
struct DrawSeries {
    u64 pass = ~u64{0}, previous_pass = ~u64{0};
    u64 sources = 0;
    bool ambiguous = false;
};

template<class Value, u64 Salt>
struct History {
    struct Slot {
        u64 key = 0;
        Value value{};
    };
    explicit History(size_t size) : slots(size) {}
    std::vector<Slot> slots;
    size_t count = 0;

    Slot& find(u64 key) {
        const size_t mask = slots.size() - 1;
        size_t at = table_hash(key, Salt) & mask;
        while (slots[at].key && slots[at].key != key) at = (at + 1) & mask;
        return slots[at];
    }

    Value& get(u64 key) {
        if (!key) key = 0x9E3779B97F4A7C15ull;
        Slot& slot = find(key);
        if (!slot.key) {
            if ((count + 1) * 2 > slots.size()) {
                std::vector<Slot> old(slots.size() * 2);
                old.swap(slots);
                for (Slot& s : old)
                    if (s.key) find(s.key) = std::move(s);
                return get(key);
            }
            slot.key = key;
            ++count;
        }
        return slot.value;
    }

    // Repair only probe chains crossing a removed entry. Test the hole
    // again because another expired record may have moved into it.
    template<class Expired>
    size_t evict(Expired expired) {
        const size_t before = count, mask = slots.size() - 1;
        for (size_t i = 0; i < slots.size();) {
            if (!slots[i].key || !expired(slots[i].value)) {
                ++i;
                continue;
            }
            size_t hole = i;
            for (size_t j = (i + 1) & mask; slots[j].key; j = (j + 1) & mask) {
                const size_t home = table_hash(slots[j].key, Salt) & mask;
                if (((hole - home) & mask) < ((j - home) & mask)) {
                    slots[hole] = std::move(slots[j]);
                    hole = j;
                }
            }
            slots[hole] = {};
            --count;
        }
        return before - count;
    }
};

// The pass's cache and memos need a stable address even when the table grows.
struct HistoryTable : History<std::unique_ptr<Entry>, 1> {
    HistoryTable() : History(1u << 13) {}
    Entry& get(u64 key) {
        auto& entry = History::get(key);
        if (!entry) entry = std::make_unique<Entry>();
        return *entry;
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
    u64 streams_seen = 0, streams_blended = 0;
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

// A clipped list can reassign every visible model to a neighbouring row in
// one update. Keep the previous layout in canvas space, independently of
// which shape slot supplied the icon, text or background at each position.
struct CanvasCell {
    u64 view, mesh;
    float x, y, clip_height, clip_center;
    float dx = 0, dy = 0, pitch = 0;
};

struct Emitter {
    u64 resource, address, pass;
    float clock, duration, elapsed;
    ParticleRewind sample;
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
    History<DrawSeries, 2> draws{1u << 12};
    // the draw begun last
    u64 draw_key = 0, geometry_key = 0;
    float planar_snap = kSnapThreshold;
    float clip_center_y = 0, clip_height = 0;
    const u32* shown[kStageCount][kBankCount] = {};
    std::vector<u32> scratch;
    std::vector<CameraSource> graphics_cameras;
    std::vector<CameraSource> previous_cameras;
    std::vector<CameraRingSource> camera_ring;
    std::vector<CanvasCell> cells, previous_cells;
    std::vector<Emitter> emitters, previous_emitters;
    u64 next_emitter = 0;
    std::vector<std::array<u32, 12>> stencil_views;
    std::vector<u8> blendable;                 // scratch: per word of the buffer being processed, whether its change may be blended
    u64 pool_generation = 0;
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

// What the pass before drew stays, however long ago that was: its motion goes on after a stall. A change of clock (`keep_last` false) leaves no time to count it from.
void evict(State& s, bool keep_last) {
    const double limit = kEvictSteps * s.step_span + s.sample_lead * 0.5;
    const auto expired = [&](u64 pass) {
        if (keep_last && pass + 1 == s.pass) return false;
        const double ago = time_since(s, pass);
        return ago < 0.0 || ago > limit;
    };
    s.counters.evictions += s.history.evict([&](const auto& entry) { return expired(entry->source_pass); });
    s.draws.evict([&](const DrawSeries& draw) { return expired(draw.pass); });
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
        evict(s, false);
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
    const u64 step = frame_rate_step_number();
    if (step != s.step || basis_changed) {
        s.previous_cells.swap(s.cells);
        s.cells.clear();
        s.previous_emitters.swap(s.emitters);
        s.emitters.clear();
        if (basis_changed || step != s.step + 1) {
            s.previous_cells.clear();
            s.previous_emitters.clear();
        }
        std::ranges::sort(s.previous_cells, {}, &CanvasCell::y);
    }
    s.step = step;
    s.fraction = static_cast<float>(frame_rate_step_fraction_at(s.sample_time, movie_epoch != 0));
    ++s.counters.passes;
    s.cache.new_pass();
    s.previous_cameras.swap(s.graphics_cameras);
    s.graphics_cameras.clear();
    if (basis_changed) s.previous_cameras.clear();
    s.camera_ring.clear();
    s.stencil_views.clear();
    if (const u64 generation = nvn_pool_generation(); generation != s.pool_generation) {
        s.pools.clear();
        nvn_pools_for_each([&](const NvnPool& pool) {
            if (!pool.virtual_pool) s.pools.emplace_back(pool.gpu_base, pool.gpu_base + pool.size);
        });
        std::sort(s.pools.begin(), s.pools.end());
        s.pool_generation = generation;
    }
    if (s.pass_index == 0 && !basis_changed) evict(s, true);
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
bool process(State& s, Entry& e, const u32* now, u32 n, u32 pass, std::span<const u32> words, bool all_words, u32* shown) {
    Counters& c = s.counters;
    const u32 nread = all_words ? n : static_cast<u32>(words.size());
    const double since_last = time_since(s, e.last_seen);
    // New, or not seen for more than a step period: no history to move from. A stall between two passes is not a gap: the models drawn beside it go on from their last pose too (pose_endpoints).
    if (e.words != n || e.data.empty() || since_last < 0.0 || (e.last_seen + 1 != pass && since_last > s.step_span + s.sample_lead * 0.5)) {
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
                kind = change_kind(as_float(a), as_float(b), step[w]);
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
        // The new motion starts where the old one is at the time the new one is counted from, not where the last pass showed it. A step can end a fraction of a slot after its last pass (4
        // passes in 4.8 slots at 144 Hz): starting from the value shown would then leave this buffer behind the models, which start each step from the pose before (sample_records).
        double began = 0.0;
        change_time(s, pass, began);
        const double time_before = began - s.sample_lead;
        // of a change that began at pass P (the words of one buffer mostly changed together): how far along its way the word is then, or that it has arrived
        u32 memo_pass = kSettled;
        double memo_x = 0.0;
        bool memo_over = true;
        for (u32 i = 0; i < nread; ++i) {
            const u32 w = word_at(i);
            const u32 b = now[w];
            if (cur[w] == b) continue;
            if (changed[w] != memo_pass) {
                memo_pass = changed[w];
                double time_changed;
                memo_over = !change_time(s, memo_pass, time_changed) || (memo_x = time_before - time_changed + s.sample_lead) >= s.step_span - kSlotEpsilon;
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
    // Past the eye are near and far, which the samples keep at the game's current values.
    return word < kInverseViewProjection + kMatrixWords || (word >= kEye && word < kEye + 3) || word == kNear || word == kFar;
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

struct DepthRange {
    float near_plane, far_plane;
    explicit DepthRange(const u32* camera) : near_plane(as_float(camera[kNear])), far_plane(as_float(camera[kFar])) {}
    bool valid() const { return near_plane > 0.f && far_plane > near_plane; }
    std::array<float, 4> ring() const { return {near_plane, far_plane, near_plane * far_plane, far_plane - near_plane}; }
    std::array<float, 2> occlusion() const { return {1.f / near_plane - 1.f / far_plane, -1.f / near_plane}; }
};

template <size_t N>
bool depth_values_match(const u32* words, const std::array<float, N>& values) {
    for (size_t i = 0; i < N; ++i)
        if (!near_camera_value(as_float(words[i]), values[i])) return false;
    return true;
}

// The two depth coefficients of an ambient-occlusion block, for the depth range
// this pass is drawn with: the game's own when they are of it, or made again when
// the block still has the previous range. False when the block belongs to neither.
bool occlusion_depth_scale(const State& s, const u32* words, std::array<u32, 2>& shown) {
    for (const CameraSource& camera : s.graphics_cameras) {
        if (camera.layout == CameraLayout::ViewPair) continue;
        const DepthRange now(camera.raw.data()), before(camera.previous.data());
        if (!now.valid()) continue;
        if (depth_values_match(words, now.occlusion())) {
            std::copy_n(words, 2, shown.begin());
            return true;
        }
        if (camera.has_previous && before.valid() && depth_values_match(words, before.occlusion())) {
            const auto values = now.occlusion();
            shown = {as_bits(values[0]), as_bits(values[1])};
            return true;
        }
    }
    return false;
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
        // A ring one pass behind also has the depth range of the step before.
        if (previous && camera.layout != CameraLayout::ViewPair) {
            const DepthRange before(camera.previous.data()), now(camera.raw.data());
            if (now.valid() && depth_values_match(words + kRingDepthRange, before.ring())) {
                const auto values = now.ring();
                for (u32 i = 0; i < values.size(); ++i) sample[kRingDepthRange + i] = as_bits(values[i]);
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

bool vk_interp_on() {
    // With one slot per step, sampling one slot ahead lands on the current
    // state exactly. Movies use their own clock and can still need history.
    return frame_rate_interpolating() && (frame_rate_paced() || frame_rate_step_slots() > 1.0 || frame_rate_movie_interpolation_epoch());
}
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

bool continuous_affine(const u32* previous, const u32* current, const u32* earlier, float planar_snap, float depth_snap) {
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
        if (std::abs(delta) > (axis < 2 ? planar_snap : depth_snap)) {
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
void pose_endpoints(State& s, Entry& e, const u32* raw, u32 count, u32 stride, const u32* uploaded_previous, bool affine, float snap = kSnapThreshold) {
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
                                     !continuous_affine(prior + i, raw + i, adjacent ? e.from() + i : nullptr, std::max(s.planar_snap, snap), snap);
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
}

void sample_records(State& s, u64 key, const u32* raw, u32 count, u32 stride, const u32* uploaded_previous,
                    u32 lanes, bool affine, u32* out, float snap = kSnapThreshold) {
    Entry& e = s.history.get(key);
    pose_endpoints(s, e, raw, count, stride, uploaded_previous, affine, snap);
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

// The positions in a clipped column are visited in ascending y. A selected
// row can replace a regular background, leaving a hole in that sequence.
struct Column {
    const CanvasCell* low = nullptr;
    const CanvasCell* high = nullptr;
    u32 count = 0;
    float spacing = 0;

    void add(const CanvasCell& c) {
        if (!low) low = &c;
        if (high && (!spacing || c.y - high->y < spacing)) spacing = c.y - high->y;
        high = &c;
        ++count;
    }
};

void match_canvas_cell(const State& s, CanvasCell& cell) {
    const auto same_column = [&](const CanvasCell& c) {
        return c.view == cell.view && c.clip_height == cell.clip_height &&
               c.clip_center == cell.clip_center && std::abs(c.x - cell.x) < 1.f;
    };
    // Other layers can have a different origin, mesh or owner. Reuse
    // the column's motion only if it maps back to a previous row.
    const auto motion = std::ranges::find_if(s.cells, [&](const CanvasCell& c) { return c.pitch && same_column(c); });
    Column all, mesh;
    for (const auto& c : s.previous_cells) {
        if (!same_column(c)) continue;
        if (motion != s.cells.end() && std::abs(std::remainder(cell.y - c.y - motion->dy, motion->pitch)) < 0.01f) {
            cell.dx = motion->dx;
            cell.dy = motion->dy;
            cell.pitch = motion->pitch;
            return;
        }
        all.add(c);
        if (c.mesh == cell.mesh) mesh.add(c);
    }
    // Repeated backgrounds can be recognised by their mesh. A label's
    // mesh contains its own glyphs, so verify the column by position alone.
    const Column& rows = mesh.count >= 3 ? mesh : all;
    if (rows.count < 3 || rows.spacing < 1.f || rows.spacing > cell.clip_height) return;
    const auto& low = *rows.low;
    const auto& high = *rows.high;
    const float intervals = std::round((high.y - low.y) / rows.spacing);
    const float pitch = (high.y - low.y) / intervals;
    if (cell.y < all.low->y - 1.5f * pitch || cell.y > all.high->y + 1.5f * pitch) return;
    for (const auto& c : s.previous_cells) {
        if (!same_column(c) || (mesh.count >= 3 && c.mesh != cell.mesh)) continue;
        if (std::abs(std::remainder(c.y - low.y, pitch)) > 0.01f) return;
    }
    const float row = std::round((cell.y - low.y) / pitch);
    cell.dx = cell.x - (low.x + row * (high.x - low.x) / intervals);
    cell.dy = cell.y - (low.y + row * pitch);
    cell.pitch = pitch;
}

void sample_canvas_cell(State& s, const InterpProducer& producer, const u32* raw, u32* out) {
    const float x = as_float(raw[3]), y = as_float(raw[7]);
    if (!std::isfinite(x) || !std::isfinite(y)) return;
    auto cell = std::ranges::find_if(s.cells, [&](const CanvasCell& c) {
        return c.view == producer.view && c.x == x && c.y == y;
    });
    if (cell == s.cells.end()) {
        if (!producer.mesh || !s.clip_height) return;
        s.cells.push_back({producer.view, producer.mesh, x, y, s.clip_height, s.clip_center_y});
        cell = std::prev(s.cells.end());
        match_canvas_cell(s, *cell);
    }
    if (cell->pitch && s.fraction < 1.f) {
        out[3] = as_bits(std::lerp(x - cell->dx, x, s.fraction));
        out[7] = as_bits(std::lerp(y - cell->dy, y, s.fraction));
    }
}

void sample_producer(State& s, const InterpProducer& producer, u32 bank, u64 key, const u32* raw, u32 n,
                     const InterpBankLayout& layout) {
    std::copy_n(raw, n, s.scratch.begin());
    if (bank == 10) {
        const auto& pose = *producer.shape;
        const u32* previous = std::equal(pose.current.begin(), pose.current.end(), raw) ? pose.previous.data() : nullptr;
        sample_records(s, key, raw, 12, 12, previous, 0xfff, true, s.scratch.data());
        if (s.planar_snap > kSnapThreshold) sample_canvas_cell(s, producer, raw, s.scratch.data());
    } else if (bank == 8) {
        // The perspective canvas puts its origin one focal length from
        // the camera. At z=0 one unit is one of the canvas's 1080 pixels.
        // Skin matrices include the offset from a rotating joint's pivot,
        // which can travel hundreds of these units, including in depth.
        // Use the same scale for the visible mesh and its shadow.
        const u32* camera = producer.palette_camera;
        float snap = kSnapThreshold;
        if (camera && camera[0] == as_bits(1.f) && camera[5] == as_bits(1.f) && camera[10] == as_bits(1.f) &&
            camera[kLens + 14] == as_bits(-1.f) && camera[kLens + 15] == 0 && as_float(camera[kLens + 5]) > 0.f) {
            const float half_height = -as_float(camera[11]) / as_float(camera[kLens + 5]);
            if (std::abs(half_height - 540.f) < 0.01f) snap = half_height;
        }
        const u32 stride = producer.batch_palette ? 16 : 12;
        sample_records(s, key, raw, n, stride, producer.previous_palette, 0xffff, true, s.scratch.data(), snap);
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

// (The self-test's ring is plain memory.)
static void flush_ring(const InterpRing& ring, u64 offset, u64 bytes) {
    if (ring.allocation) vmaFlushAllocation(vk().vma, static_cast<VmaAllocation>(ring.allocation), offset, bytes);
}

VertexAnimationBlend vk_interp_vertex_animation(u32 count_bits, u32 frame_bits) {
    State& s = state();
    const float count = as_float(count_bits), frame = as_float(frame_bits);
    if (!std::isfinite(count) || count < 2 || count != std::floor(count) ||
        !std::isfinite(frame) || frame < 0 || frame >= count || frame != std::floor(frame)) return {};
    Entry& e = s.history.get(mix(s.draw_key, 0x766174));
    // The material selector can skip two poses on start-up, then repeat,
    // or skip one during playback. Advance one pose per tick and distribute
    // any excess over the remaining ticks so the animation ends on time.
    constexpr float max_advance = 3.f;
    float target = frame;
    if (e.pose_step == s.step && e.words == 3) {
        target = as_float(e.cur()[2]);
    } else if (e.pose_step + 1 == s.step && !e.ambiguous && e.words == 3 && e.cur()[0] == count_bits) {
        const float advance = frame - as_float(e.cur()[1]);
        const float last = as_float(e.cur()[2]);
        const float delta = frame - last;
        if (std::abs(advance) <= max_advance && std::abs(advance) != count - 1 && std::abs(delta) > 1) {
            const float remaining = delta > 0 ? count - 1 - frame : frame;
            target = last + std::copysign(1 + (std::abs(delta) - 1) / (remaining + 1), delta);
        }
    }
    const u32 raw[] = {count_bits, frame_bits, as_bits(target)};
    pose_endpoints(s, e, raw, 3, 3, nullptr, false);
    if (e.ambiguous || e.from()[0] != count_bits || e.cur()[1] != frame_bits) return {};
    const float previous = as_float(e.from()[1]);
    const float distance = std::abs(frame - previous);
    if (distance == count - 1) return {previous / count, 1.f - s.fraction, frame, {}};
    if (distance > max_advance) return {};
    // Always fetch whole poses. A fractional texture row belongs to a
    // different vertex. Blend the decoded position and rotation instead.
    const float pose = std::lerp(as_float(e.from()[2]), target, s.fraction);
    if (pose == frame) return {};
    const float lower = std::floor(pose);
    return {lower / count, 1.f - (pose - lower), std::ceil(pose), {}};
}

ParticleRewind vk_interp_particle_rewind(u64 emitter_key, u64 dynamic_address, u32 clock_bits, u32 step_bits) {
    State& s = state();
    const float clock = as_float(clock_bits), step = as_float(step_bits);
    // A depth sort can split one emitter into many draws. Its dynamic
    // address is stable within a pass, but can change on the next one.
    Emitter* current = nullptr;
    for (auto& e : s.emitters) {
        if (e.resource != emitter_key || e.clock != clock || e.duration != step) continue;
        if (e.pass == s.pass) {
            if (e.address == dynamic_address) return e.sample;
        } else if (!current) current = &e;
    }
    if (!current) {
        current = &s.emitters.emplace_back(Emitter{emitter_key, dynamic_address, s.pass, clock, step, 0, {}});
        // Expiring emitters compact the draw list. Match the next clock
        // each previous emitter actually predicted, once per live emitter.
        for (auto& prior : s.previous_emitters) {
            if (!prior.sample.key || prior.resource != emitter_key || prior.clock + prior.duration != clock ||
                !(clock > prior.clock) || !std::isfinite(clock - prior.clock)) continue;
            current->sample.key = std::exchange(prior.sample.key, 0);
            current->elapsed = clock - prior.clock;
            break;
        }
        if (!current->sample.key) current->sample.key = mix(0x7061727469636c65ull, ++s.next_emitter);
    }
    current->pass = s.pass;
    current->address = dynamic_address;
    ParticleRewind& rewind = current->sample;
    rewind.position = rewind.clock = rewind.previous_weight = 0;
    if (s.fraction >= 1.f) return rewind;
    // The clock advances by the previous duration. The displacement just
    // written was divided by the current duration, which can be different.
    if (!current->elapsed || !(step > 0) || !std::isfinite(step)) {
        ++s.counters.particle_emitters_unmatched;
        return rewind;
    }
    ++s.counters.particle_emitters_matched;
    const float weight = 1.f - s.fraction;
    rewind.position = step * weight;
    rewind.clock = current->elapsed * weight;
    rewind.previous_weight = weight;
    return rewind;
}

InterpBank vk_interp_stream(const ParticleRewind& emitter, InterpStream stream, const u32* host, InterpRing& ring) {
    State& s = state();
    const u64 started = ticks();
    const auto finish = [&](InterpBank result = {}) {
        const u64 spent = ticks() - started;
        s.pass_ticks += spent;
        s.counters.ticks_buffers += spent;
        return result;
    };
    ++s.counters.streams_seen;
    const u64 bytes = u64{stream.count} * stream.stride;
    const u64 prefix = u64{stream.first} * stream.stride;
    if (!bytes || prefix + bytes > ring.capacity) return finish();
    const size_t words = bytes / sizeof(u32);
    const u32 stride = stream.stride / sizeof(u32);
    const u64 key = mix(mix(emitter.key, (u64{stream.binding} << 32) | stream.first), stream.stride);
    // The same scratch allocation can be filled again, and the length of a
    // strip can change. Retain only active records, once per simulation step.
    Entry& current = s.history.get(mix(key, s.step & 1));
    current.source_pass = s.pass;
    if (current.pose_step != s.step) {
        current.pose_step = s.step;
        current.words = static_cast<u32>(words);
        current.data.resize(words + (stream.velocities ? stream.count : 0));
        std::copy_n(host, words, current.data.begin());
        if (stream.velocities)
            for (u32 i = 0; i < stream.count; ++i) current.data[words + i] = stream.velocities[4 * i + 3];
    }
    if (emitter.previous_weight <= 0.f || current.words != words ||
        std::memcmp(host, current.data.data(), bytes) != 0) return finish();
    const Entry& previous = s.history.get(mix(key, (s.step & 1) ^ 1));
    if (previous.pose_step + 1 != s.step || !previous.words) return finish();
    const u32 count = std::min(stream.count, previous.words / stride);
    if (stream.velocities && previous.data.size() < previous.words + count) return finish();
    s.scratch.assign(host, host + words);
    bool changed = false;
    for (u32 i = 0; i < count; ++i) {
        if (stream.velocities && stream.velocities[i * 4 + 3] != previous.data[previous.words + i]) continue;
        for (u64 mask = stream.float_words; mask; mask &= mask - 1) {
            const u32 w = i * stride + std::countr_zero(mask);
            if (host[w] == previous.data[w]) continue;
            const float a = as_float(previous.data[w]), b = as_float(host[w]);
            if (!std::isfinite(a) || !std::isfinite(b)) continue;
            s.scratch[w] = as_bits(std::lerp(a, b, s.fraction));
            changed |= s.scratch[w] != host[w];
        }
    }
    if (!changed) return finish();
    // Preserve firstVertex/firstInstance (including shader built-ins). Bias
    // the binding back so the first active fetch lands on the copied bytes.
    const u64 offset = (std::max(*ring.used, prefix) + ring.alignment - 1) & ~(ring.alignment - 1);
    if (offset + bytes > ring.capacity) {
        ++s.counters.buffers_ring_full;
        return finish();
    }
    std::memcpy(ring.mapped + offset, s.scratch.data(), bytes);
    *ring.used = (offset + bytes + ring.alignment - 1) & ~(ring.alignment - 1);
    flush_ring(ring, offset, bytes);
    ++s.counters.streams_blended;
    s.counters.bytes_written += bytes;
    return finish({true, offset - prefix});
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
    if (producer.emitter) key = mix(producer.emitter, bank);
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
    } else if (bank == 7 && nvn_stage == 1 && n == kOcclusionWords) {
        if (std::array<u32, 2> scale; occlusion_depth_scale(s, host + kOcclusionDepthScale, scale)) {
            if (!differs) std::memcpy(s.scratch.data(), host, size_t{n} * 4);
            std::copy(scale.begin(), scale.end(), s.scratch.begin() + kOcclusionDepthScale);
            differs = std::memcmp(s.scratch.data(), host, size_t{n} * 4) != 0;
        }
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
            flush_ring(ring, offset, bytes);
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

bool vk_interp_selftest(std::string& detail) {
    // One linear motion, seen through a uniform the layer knows nothing about (as the camera's words are) and through a model's pose: both must be where the motion is at the time of every pass.
    std::vector<u8> memory(4096);
    u64 used = 0;
    InterpRing ring{memory.data(), &used, memory.size(), 256, nullptr, memory.data(), 0};
    InterpBankLayout layout;
    layout.indirect = true;
    layout.indexed_lanes = 15;
    layout.key = 1;
    FramePassView view;
    view.interpolating = true;
    view.step_number = 1;
    bool ok = true;
    for (const double hz : {50.0, 60.0, 75.0, 100.0, 120.0, 144.0, 165.0, 240.0}) {
        for (const bool stalls : {false, true}) {
            FrameStepClock clock;
            double shift = 0.0, apart = 0.0, off = 0.0;
            vk_interp_reset_clock();
            const u64 first = ++view.step_number;
            view.pass_index = 0;
            view.expected_slot = view.pass_slot = 1;
            view.pass_anchor = view.update_anchor = 1.0;
            view.step_slots = 2.0 * hz / 60.0;
            for (u32 i = 0; i < 400; ++i) {
                frame_rate_set_pass_view(&view);
                const float value = static_cast<float>(view.step_number - first);
                alignas(16) u32 words[4] = {as_bits(value), 0, 0, as_bits(1.0f)};
                alignas(16) u32 shape[64] = {};
                ShapePose pose;
                for (u32 k : {0u, 5u, 10u}) pose.current[k] = pose.previous[k] = as_bits(1.0f);
                pose.current[3] = words[0];
                pose.previous[3] = as_bits(value - 1.0f);
                std::copy(pose.current.begin(), pose.current.end(), shape);
                InterpProducer model;
                model.owner = 1;
                model.shape = &pose;
                ++ring.generation;
                used = 0;
                vk_interp_draw_begin(1, 2, 3, 0);
                const auto shown = [&](const InterpBank& bank, u32 word) { return bank.blended ? static_cast<double>(as_float(reinterpret_cast<const u32*>(memory.data() + bank.offset)[word])) : static_cast<double>(value); };
                const double uniform = shown(vk_interp_bank(0, 6, layout, 0x100 * (view.step_number & 1), words, sizeof words, ring, {}), 0);
                const double posed = shown(vk_interp_bank(0, 10, layout, 0x1000 + 0x100 * (view.step_number & 1), shape, sizeof shape, ring, model), 3);
                if (view.step_number - first >= 2) {
                    const double expected = value - 1.0 + std::clamp((static_cast<double>(view.expected_slot) - view.update_anchor + 1.0) / view.step_slots, 0.0, 1.0);
                    apart = std::max(apart, std::fabs(uniform - posed));
                    off = std::max(off, std::fabs(uniform - expected));
                }
                const u64 last = view.expected_slot, late = stalls && i % 40 == 30 ? static_cast<u64>(1.5 * view.step_slots) + (i % 80 == 30 ? 4 : 1) : 0;
                const FrameDecision d = frame_schedule_next(clock, last, last + late, view.step_slots);
                ++view.pass_number;
                view.expected_slot = view.pass_slot = d.slot;
                if (d.update) {
                    ++view.step_number;
                    view.pass_index = 0;
                    shift = static_cast<double>(d.slot) - d.anchor;
                    view.pass_anchor = view.update_anchor = d.anchor;
                } else {
                    ++view.pass_index;
                    view.pass_anchor = static_cast<double>(d.slot) - shift;
                }
            }
            if (apart > 1e-3 || off > 1e-3) {
                ok = false;
                detail += std::format(" {} Hz{}: up to {:.3f} of a step between them, {:.3f} from the motion;", hz, stalls ? " with stalls" : "", apart, off);
            }
        }
    }
    frame_rate_set_pass_view(nullptr);
    vk_interp_reset_clock();
    return ok;
}

bool vk_interp_depth_selftest(std::string& detail) {
    // A camera that pans and tilts while its near plane follows the move, as on the way to a background pipe. The depth of a point is what the lens this pass shows makes of it: every copy of the
    // depth range a stage can read must turn it back into the point's distance, in every pass.
    std::vector<u8> memory(16384);
    u64 used = 0;
    InterpRing ring{memory.data(), &used, memory.size(), 256, nullptr, memory.data(), 0};
    InterpBankLayout layout;
    layout.indirect = true;
    layout.indexed_lanes = 15;
    layout.key = 2;
    FramePassView view;
    view.interpolating = true;
    view.step_number = 1;
    using Camera = std::array<u32, kInterpCameraBytes / 4>;
    const auto camera_of = [](u64 step) {
        Camera words{};
        const double at = static_cast<double>(step), angle = 0.17 + 0.01 * std::sin(0.3 * at), near_plane = 3.5 + std::sin(0.4 * at), far_plane = 1000.0;
        const double eye[3] = {43.5 + 0.4 * at, 9.6 + 0.1 * at, 54.0};
        Matrix pose{}, lens{}, inverse_pose{}, inverse_lens{};
        pose[0] = {1, 0, 0, 0};
        pose[1] = {0, std::cos(angle), -std::sin(angle), 0};
        pose[2] = {0, std::sin(angle), std::cos(angle), 0};
        pose[3] = {0, 0, 0, 1};
        for (u32 r = 0; r < 3; ++r)
            for (u32 c = 0; c < 3; ++c) pose[r][3] -= pose[r][c] * eye[c];
        lens[0][0] = 2.53727;
        lens[1][1] = 4.51071;
        lens[2][2] = -far_plane / (far_plane - near_plane);
        lens[2][3] = -near_plane * far_plane / (far_plane - near_plane);
        lens[3][2] = -1;
        invert(pose, inverse_pose);
        invert(lens, inverse_lens);
        write_matrix(words.data(), pose, 3);
        write_matrix(words.data() + kViewWords, inverse_pose, 3);
        write_matrix(words.data() + kDuplicateView, pose, 3);
        write_matrix(words.data() + kLens, lens);
        write_matrix(words.data() + kInverseLens, inverse_lens);
        write_matrix(words.data() + kViewProjection, multiply(lens, pose));
        write_matrix(words.data() + kInverseViewProjection, multiply(inverse_pose, inverse_lens));
        for (u32 r = 0; r < 3; ++r) words[kEye + r] = words[kViewWords + 4 * r + 3];
        words[kNear] = as_bits(static_cast<float>(near_plane));
        words[kFar] = as_bits(static_cast<float>(far_plane));
        return words;
    };
    bool ok = true;
    for (const double hz : {60.0, 120.0, 144.0, 165.0}) {
        FrameStepClock clock;
        double shift = 0.0, reflection = 0.0, soft = 0.0, occlusion = 0.0;
        u32 between = 0;
        vk_interp_reset_clock();
        const u64 first = ++view.step_number;
        view.pass_index = 0;
        view.expected_slot = view.pass_slot = 1;
        view.pass_anchor = view.update_anchor = 1.0;
        view.step_slots = 2.0 * hz / 60.0;
        Camera last_pass = camera_of(view.step_number);
        for (u32 i = 0; i < 300; ++i) {
            frame_rate_set_pass_view(&view);
            alignas(16) Camera camera = camera_of(view.step_number);
            const Camera before = camera_of(view.step_number - 1);
            std::copy_n(before.begin() + kViewProjection, kMatrixWords, camera.begin() + kPreviousViewProjection);
            // the game writes the c8 ring one pass ahead: what a pass reads is the camera of the pass before it
            alignas(16) std::array<u32, kInterpCameraRingBytes / 4> effects{};
            std::copy_n(last_pass.begin(), kViewWords, effects.begin());
            std::copy_n(last_pass.begin() + kLens, kMatrixWords, effects.begin() + kRingProjection);
            std::copy_n(last_pass.begin() + kViewProjection, kMatrixWords, effects.begin() + kRingViewProjection);
            for (u32 r = 0; r < 3; ++r) {
                std::copy_n(last_pass.begin() + kViewWords + 4 * r, 3, effects.begin() + kRingInverseRotation + 4 * r);
                effects[kRingCameraAxis + r] = last_pass[8 + r];
                effects[kRingCameraPosition + r] = last_pass[kEye + r];
            }
            effects[kViewWords + 3] = effects[kRingInverseRotation + 15] = as_bits(1.f);
            const auto range = DepthRange(last_pass.data()).ring();
            for (u32 k = 0; k < range.size(); ++k) effects[kRingDepthRange + k] = as_bits(range[k]);
            const auto scale = DepthRange(camera.data()).occlusion();
            alignas(16) std::array<u32, kOcclusionWords> shading{as_bits(1600.f), as_bits(900.f), as_bits(scale[0]), as_bits(scale[1]), as_bits(-0.788f), as_bits(-0.443f)};
            last_pass = camera;

            ++ring.generation;
            used = 0;
            vk_interp_draw_begin(11, 12, 13, 0);
            const auto shown = [&](u32 stage, u32 bank, u64 address, const auto& words) {
                const InterpBank result = vk_interp_bank(stage, bank, layout, address, words.data(), sizeof words, ring, {});
                return result.blended ? reinterpret_cast<const u32*>(memory.data() + result.offset) : words.data();
            };
            const u32* scene = shown(0, kInterpCameraBank, 0x2000, camera);
            const u32* effect = shown(0, kInterpCameraRingBank, 0x3000 + 0x200 * (i & 1), effects);
            const u32* occluded = shown(1, 7, 0x4000, shading);
            between += scene[kEye] != camera[kEye];
            if (view.step_number - first >= 2) {
                const auto value = [](const u32* words, u32 word) { return static_cast<double>(as_float(words[word])); };
                const double distance = 60.0, depth = -value(scene, kLens + 10) + value(scene, kLens + 11) / distance;
                const double near_plane = value(scene, kNear), far_plane = value(scene, kFar);
                const auto off = [&](double got) { return std::fabs(got / distance - 1.0); };
                reflection = std::max(reflection, off(near_plane * far_plane / (far_plane - depth * (far_plane - near_plane))));
                soft = std::max(soft, off(value(effect, kRingDepthRange + 2) / (value(effect, kRingDepthRange + 1) - depth * value(effect, kRingDepthRange + 3))));
                occlusion = std::max(occlusion, off(-1.0 / (depth * value(occluded, kOcclusionDepthScale) + value(occluded, kOcclusionDepthScale + 1))));
            }
            const u64 last = view.expected_slot;
            const FrameDecision d = frame_schedule_next(clock, last, last, view.step_slots);
            ++view.pass_number;
            view.expected_slot = view.pass_slot = d.slot;
            if (d.update) {
                ++view.step_number;
                view.pass_index = 0;
                shift = static_cast<double>(d.slot) - d.anchor;
                view.pass_anchor = view.update_anchor = d.anchor;
            } else {
                ++view.pass_index;
                view.pass_anchor = static_cast<double>(d.slot) - shift;
            }
        }
        if (reflection > 1e-3 || soft > 1e-3 || occlusion > 1e-3 || between < 100) {
            ok = false;
            detail += std::format(" {} Hz: distances off by {:.2f}% in c5, {:.2f}% in c8 and {:.2f}% in c7, {} passes between two steps;", hz, 100 * reflection, 100 * soft, 100 * occlusion, between);
        }
    }
    frame_rate_set_pass_view(nullptr);
    vk_interp_reset_clock();
    return ok;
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
    json.key("vertex_streams").begin_object().field("what", "active float records of particle instances and strips");
    json.field("seen", c.streams_seen).field("blended", c.streams_blended).end_object();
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
