// run --lifetime-check (vk_lifetime.h).

#include "graphics/vk_lifetime.h"

#include <algorithm>
#include <deque>
#include <format>
#include <map>
#include <mutex>
#include <unordered_map>

#include "cpu/stop.h"
#include "graphics/shader_translate.h"
#include "graphics/vk_diag.h"
#include "graphics/vk_queue.h"
#include "graphics/vk_texture.h"

namespace ttyd {

bool g_lifetime_on = false;

namespace {

struct DeadObject {
    std::string what;
    u32 id = 0;           // the object's creation id (NvnHeader::id), 0 when it has none
    u64 present = 0;      // when it was finalized
    u64 caller = 0;       // the guest return address of its Finalize call (0: not from a guest thread)
    u64 created = 0;      // the present it was created at, when known
    u64 size = 0;
    u32 flags = 0;
};

struct Registration {
    u32 texture_id = 0;
    u64 present = 0, caller = 0;
};

struct ImageInfo {
    u32 first_texture_id = 0;
    u64 created_present = 0;
    bool dead = false;
    u64 dead_present = 0, dead_caller = 0;
};

struct SlotShadow {
    VkImageView view = VK_NULL_HANDLE;
    const VkImageRec* image = nullptr;
    u32 texture_id = 0;
    u64 value = 0, present = 0;  // the timeline value of the command buffer that last bound it, and the present
    u32 queue = 0;
};

struct Violation {
    std::string kind, text;
    u64 count = 0, first_present = 0, first_command = 0;
};

struct PoolUse {  // a finalized pool that was used afterwards
    DeadObject pool;
    u64 uses = 0, first_age = ~u64{0}, last_age = 0, first_use_present = 0;
    std::string kinds;
};

struct Grave {
    u64 due = 0;
    const GpuUse* use = nullptr;
    const VkImageRec* image = nullptr;
    std::function<void()> destroy;
};

struct State {
    std::mutex lock;
    bool stop = true;
    std::unordered_map<const GpuUse*, DeadObject> dead_uses;
    std::unordered_map<u32, DeadObject> dead_textures;  // by creation id
    std::unordered_map<u32, DeadObject> dead_pools;     // by creation id
    std::unordered_map<u32, DeadObject> dead_descriptor_pools;
    std::unordered_map<u64, Registration> registrations;  // (descriptor pool id << 32) | entry id
    std::unordered_map<const VkImageRec*, ImageInfo> images;
    std::unordered_map<VkImageView, const VkImageRec*> views;
    std::vector<SlotShadow> slots[2];
    std::deque<Grave> graveyard;
    std::vector<Violation> violations;
    std::map<std::string, size_t> violation_index;
    std::map<u32, PoolUse> pool_uses;
    u64 pools_finalized = 0, textures_finalized = 0, descriptor_pools_finalized = 0, images_dead = 0;
    u64 pool_resolves = 0, pool_resolves_dead = 0, entry_checks = 0, slot_checks = 0, slot_stale = 0, graveyard_destroyed = 0, destroys_checked = 0, uses_noted_dead = 0;
} g_state;

State& st() { return g_state; }

// "(guest thread N, the caller returned to 0x...)" for the thread that is recording, else the host thread.
std::string whereabouts() {
    const Context* c = stop_current_context();
    if (!c) return "a host thread";
    return std::format("guest thread {}, x30 0x{:x}", c->thread_id, c->x[30]);
}

std::string who_text(const DeadObject& o) {
    return std::format("{} {} ({}finalized at present {} by the call returning to 0x{:x})", o.what, o.id, o.created ? std::format("made at present {}, ", o.created) : std::string(), o.present, o.caller);
}

// Records or stops. `key` makes distinct violations of one kind distinct entries. Never returns in stop mode.
void violate(const char* kind, const std::string& key, std::string text) {
    const u64 present = vk_diag_present_now();
    const u64 command = vk_diag_commands_noted();
    text += std::format(" [at present {}, {}; last command noted: {}]", present, whereabouts(), vk_diag_describe_command(command));
    {
        std::lock_guard lock(st().lock);
        const std::string full_key = std::string(kind) + "|" + key;
        if (const auto it = st().violation_index.find(full_key); it != st().violation_index.end()) {
            ++st().violations[it->second].count;
            if (!st().stop) return;
        } else if (!st().stop && st().violations.size() < 400) {
            st().violation_index[full_key] = st().violations.size();
            st().violations.push_back({kind, text, 1, present, command});
            return;
        } else if (!st().stop) {
            return;
        }
    }
    vk_stop("lifetime-check", std::format("{}: {}", kind, text));
}

u64 (*g_test_completed)(u32) = nullptr;  // the self-test's stand-in for the timelines (there is no device in it)

u64 completed_of(u32 queue) {
    if (g_test_completed) return g_test_completed(queue);
    VkQueueData* q = vk_queue_registry(queue);
    return q ? vk_queue_completed(*q) : ~u64{0};
}

}  // namespace

void vk_lifetime_start(const NvnOptions& options) {
    if (!options.lifetime_check) return;
    st().stop = options.lifetime_check == 1;
    st().slots[0].resize(kSampledArrayCount);
    st().slots[1].resize(kStorageArrayCount);
    g_lifetime_on = true;
}

// ---- finalize events -----------------------------------------------------------------------------------------------------------------------

void vk_lifetime_pool_finalized(const NvnPool& pool, u64 present, u64 caller) {
    if (!g_lifetime_on) return;
    std::lock_guard lock(st().lock);
    ++st().pools_finalized;
    st().dead_pools[pool.id] = {"memory pool", pool.id, present, caller, pool.created_present, pool.size, pool.flags};
}

void vk_lifetime_texture_finalized(const NvnTexture& texture, u64 present, u64 caller) {
    if (!g_lifetime_on) return;
    std::lock_guard lock(st().lock);
    ++st().textures_finalized;
    st().dead_textures[texture.id] = {"texture", texture.id, present, caller, 0, texture.size, texture.format};
}

void vk_lifetime_descriptor_pool_finalized(const NvnDescriptorPool& pool, u64 present, u64 caller) {
    if (!g_lifetime_on) return;
    std::lock_guard lock(st().lock);
    ++st().descriptor_pools_finalized;
    st().dead_descriptor_pools[pool.id] = {pool.kind == NvnKind::TexturePool ? "texture pool" : "sampler pool", pool.id, present, caller, 0, pool.count, 0};
}

// ---- descriptor entries --------------------------------------------------------------------------------------------------------------------

void vk_lifetime_texture_registered(const NvnDescriptorPool& pool, u32 id, const NvnTexture* texture, u64 caller) {
    if (!g_lifetime_on) return;
    std::lock_guard lock(st().lock);
    st().registrations[(u64{pool.id} << 32) | id] = {texture ? texture->id : 0, vk_diag_present_now(), caller};
}

void vk_lifetime_texture_resolved(const NvnDescriptorPool& pool, u32 id, const NvnTexture& texture, const char* what) {
    if (!g_lifetime_on) return;
    Registration reg;
    DeadObject was;
    bool known = false, dead = false;
    {
        std::lock_guard lock(st().lock);
        ++st().entry_checks;
        const auto it = st().registrations.find((u64{pool.id} << 32) | id);
        if (it == st().registrations.end()) return;
        reg = it->second;
        known = true;
        if (const auto d = st().dead_textures.find(reg.texture_id); d != st().dead_textures.end()) {
            was = d->second;
            dead = true;
        }
    }
    if (!known || reg.texture_id == texture.id) return;
    violate("entry", std::format("pool {} entry {} registered {} now {}", pool.id, id, reg.texture_id, texture.id),
            std::format("{} names entry {} of texture pool {}, which the game registered at present {} (by the call returning to 0x{:x}) for texture {}{}; the NVNtexture storage 0x{:x} that the entry refers to now holds texture {} "
                        "(on the console the entry's descriptor still describes the first one)",
                        what, id, pool.id, reg.present, reg.caller, reg.texture_id, dead ? " (" + who_text(was) + ")" : std::string(" (still alive)"), texture.storage, texture.id));
}

// ---- pools ---------------------------------------------------------------------------------------------------------------------------------

void vk_lifetime_pool_resolved(const NvnPool& pool, u64 gpu_address, u64 size, const char* what) {
    if (!g_lifetime_on) return;
    const bool dead = pool.finalized_by != 0;
    DeadObject was;
    {
        std::lock_guard lock(st().lock);
        ++st().pool_resolves;
        if (!dead) return;
        ++st().pool_resolves_dead;
        if (const auto it = st().dead_pools.find(pool.id); it != st().dead_pools.end()) was = it->second;
        else was = {"memory pool", pool.id, 0, pool.finalized_by, pool.created_present, pool.size, pool.flags};
        PoolUse& use = st().pool_uses[pool.id];
        use.pool = was;
        const u64 now = vk_diag_present_now(), age = now >= was.present ? now - was.present : 0;
        if (use.uses++ == 0) use.first_use_present = now;
        use.first_age = std::min(use.first_age, age);
        use.last_age = std::max(use.last_age, age);
        if (use.kinds.find(what) == std::string::npos && use.kinds.size() < 200) use.kinds += (use.kinds.empty() ? "" : ", ") + std::string(what);
    }
    const u64 now = vk_diag_present_now();
    violate("pool resolve", std::format("pool {} {}", pool.id, what),
            std::format("the GPU address 0x{:x} (+0x{:x} bytes) of {} resolves into a memory pool the game finalized: {}, {} presents ago; pool GPU base 0x{:x}, size 0x{:x}, flags 0x{:x}", gpu_address, size, what,
                        who_text(was), now >= was.present ? now - was.present : 0, pool.gpu_base, pool.size, pool.flags));
}

// ---- images, views and the slots of the global descriptor arrays ------------------------------------------------------------------------------

void vk_lifetime_image_created(const VkImageRec* image, const NvnTexture& texture) {
    if (!g_lifetime_on) return;
    std::lock_guard lock(st().lock);
    st().images[image] = {texture.id, vk_diag_present_now(), false, 0, 0};
}

void vk_lifetime_view_created(VkImageView view, const VkImageRec* image, const NvnTexture&) {
    if (!g_lifetime_on) return;
    std::lock_guard lock(st().lock);
    st().views[view] = image;
}

void vk_lifetime_bind(const VkLifetimeBind& bind) {
    if (!g_lifetime_on) return;
    std::string problem, key;
    {
        std::lock_guard lock(st().lock);
        ++st().slot_checks;
        std::vector<SlotShadow>& array = st().slots[bind.image ? 1 : 0];
        if (bind.id < array.size()) {
            SlotShadow& shadow = array[bind.id];
            if (bind.cache_hit) {
                // The runtime keeps the descriptor. It is right only when it holds the view this texture resolves to now.
                const bool reused_address = bind.slot_texture == bind.texture && bind.slot_texture_id != bind.texture->id;
                if (bind.slot_view != bind.view || reused_address) {
                    ++st().slot_stale;
                    std::string old_image = "an unknown image";
                    if (const auto v = st().views.find(bind.slot_view); v != st().views.end()) {
                        const VkImageRec* old = v->second;
                        if (const auto i = st().images.find(old); i != st().images.end())
                            old_image = std::format("the image of texture {} (made at present {}{})", i->second.first_texture_id, i->second.created_present,
                                                    i->second.dead ? std::format(", DEAD: its last texture was finalized at present {} by the call returning to 0x{:x}", i->second.dead_present, i->second.dead_caller) : std::string(", alive"));
                    }
                    problem = std::format("a command binds texture {} (creation id) under id {} of the {} descriptor array and the runtime keeps the slot as it is, but the slot holds a view of {} while the texture's view is another one{}; the slot was last "
                                          "bound for texture {} at present {}",
                                          bind.texture->id, bind.id, bind.image ? "storage image" : "sampled image", old_image,
                                          reused_address ? std::format("; the slot's texture structure is at the same host address as this texture's (0x{:x}) but is texture {}: an object made again at a reused host address", reinterpret_cast<u64>(bind.texture), bind.slot_texture_id) : std::string(),
                                          shadow.texture_id, shadow.present);
                    key = std::format("{} {} texture {} slot {}", bind.image ? "image" : "texture", bind.id, bind.texture->id, bind.slot_texture_id);
                }
            }
            shadow = {bind.view, bind.image_rec, bind.texture->id, bind.value, vk_diag_present_now(), bind.queue};
        }
    }
    if (!problem.empty()) violate("slot", key, problem);
}

// ---- delayed destruction -------------------------------------------------------------------------------------------------------------------

std::function<void()> vk_lifetime_wrap_destroy(GpuUse& use, const char* what, u64 id, const VkImageRec* image, std::function<void()> destroy) {
    const Context* c = stop_current_context();
    const u64 caller = c ? c->x[30] : 0, present = vk_diag_present_now();
    {
        std::lock_guard lock(st().lock);
        st().dead_uses[&use] = {what, static_cast<u32>(id), present, caller, 0, 0, 0};
        if (image) {
            ImageInfo& info = st().images[image];
            if (!info.dead) ++st().images_dead;
            info.dead = true;
            info.dead_present = present;
            info.dead_caller = caller;
        }
    }
    const GpuUse* use_ptr = &use;
    return [use_ptr, what, id, image, destroy = std::move(destroy)]() mutable {
        // The plain run destroys the object here: every use it noted has completed. First the checks the plain run cannot make.
        std::string problem, key;
        const char* kind = "early destroy";
        {
            std::lock_guard lock(st().lock);
            ++st().destroys_checked;
            for (u32 q = 0; q < kMaxVkQueues; ++q) {
                const u64 noted = use_ptr->value[q].load(std::memory_order_relaxed);
                if (noted && noted > completed_of(q)) {
                    problem = std::format("{} {} is destroyed while its noted use (queue {}, timeline value {}) has not completed (completed {})", what, id, q, noted, completed_of(q));
                    key = std::format("{} {} pending use", what, id);
                    kind = "pending use";
                }
            }
            if (problem.empty() && image) {
                for (u32 array = 0; array < 2 && problem.empty(); ++array) {
                    const std::vector<SlotShadow>& slots = st().slots[array];
                    for (u32 slot = 0; slot < slots.size(); ++slot) {
                        const SlotShadow& s = slots[slot];
                        if (s.image != image || s.value == 0) continue;
                        const u64 done = completed_of(s.queue);
                        if (s.value > done) {
                            problem = std::format("the image of {} {} is destroyed while slot {} of the {} descriptor array still refers to it and was last bound by the command buffer of timeline value {} on queue {} (present {}), which has not "
                                                  "completed (completed {}): the GPU may still sample it; its own use notes ended earlier",
                                                  what, id, slot, array ? "storage image" : "sampled image", s.value, s.queue, s.present, done);
                            key = std::format("{} {} slot {}", what, id, slot);
                            break;
                        }
                    }
                }
            }
        }
        if (!problem.empty()) violate(kind, key, problem);
        // Then the real destruction is put off.
        std::lock_guard lock(st().lock);
        st().graveyard.push_back({vk_diag_present_now() + kLifetimeGraveyardPresents, use_ptr, image, std::move(destroy)});
    };
}

void vk_lifetime_use_noted(const GpuUse& use, u32 queue, u64 value) {
    if (!g_lifetime_on) return;
    DeadObject was;
    {
        std::lock_guard lock(st().lock);
        const auto it = st().dead_uses.find(&use);
        if (it == st().dead_uses.end()) return;
        ++st().uses_noted_dead;
        was = it->second;
    }
    const u64 now = vk_diag_present_now();
    violate("dead use", std::format("{} {}", was.what, was.id),
            std::format("a command recorded on queue {} (timeline value {}) uses {} {}, whose destruction was scheduled at present {} by the call returning to 0x{:x} ({} presents ago)", queue, value, was.what, was.id, was.present, was.caller,
                        now >= was.present ? now - was.present : 0));
}

void vk_lifetime_present(u64 present) {
    if (!g_lifetime_on) return;
    std::vector<Grave> due;
    {
        std::lock_guard lock(st().lock);
        while (!st().graveyard.empty() && st().graveyard.front().due <= present) {
            due.push_back(std::move(st().graveyard.front()));
            st().graveyard.pop_front();
        }
        for (const Grave& g : due) {
            st().dead_uses.erase(g.use);
            if (g.image) {
                st().images.erase(g.image);
                for (auto it = st().views.begin(); it != st().views.end();) it = it->second == g.image ? st().views.erase(it) : std::next(it);
                for (std::vector<SlotShadow>& array : st().slots)
                    for (SlotShadow& s : array)
                        if (s.image == g.image) s = {};
            }
            ++st().graveyard_destroyed;
        }
    }
    for (Grave& g : due) g.destroy();
}

// ---- the self-test -------------------------------------------------------------------------------------------------------------------------

// Every kind of violation on made-up objects, in count mode, with no device: a use after the end of life is found, and a use of a live object is not. (A detection that never fires in
// a clean run is only worth something when this says it can.)
void vk_lifetime_selftest(const std::function<void(std::string_view, bool)>& check) {
    const bool was_on = g_lifetime_on, was_stop = st().stop;
    {
        std::lock_guard lock(st().lock);
        st().violations.clear();
        st().violation_index.clear();
        st().pool_uses.clear();
        st().dead_uses.clear();
        st().images.clear();
        st().views.clear();
        st().graveyard.clear();
        st().registrations.clear();
    }
    g_lifetime_on = true;
    st().stop = false;
    st().slots[0].assign(kSampledArrayCount, SlotShadow{});
    st().slots[1].assign(kStorageArrayCount, SlotShadow{});
    auto count_of = [&](std::string_view kind) {
        std::lock_guard lock(st().lock);
        u64 n = 0;
        for (const Violation& v : st().violations)
            if (v.kind == kind) n += v.count;
        return n;
    };
    const auto handle = [](u64 value) { return reinterpret_cast<VkImageView>(static_cast<std::uintptr_t>(value)); };

    // a memory pool the game finalized, and one it did not
    NvnPool alive, dead;
    alive.id = 5;
    alive.size = 0x10000;
    dead.id = 6;
    dead.size = 0x20000;
    dead.finalized_by = 0x7100'1234;
    vk_lifetime_pool_finalized(dead, 100, dead.finalized_by);
    vk_lifetime_pool_resolved(alive, 0x1000, 16, "a self-test");
    check("lifetime: an address that resolves into a live pool is no violation", count_of("pool resolve") == 0);
    vk_lifetime_pool_resolved(dead, 0x2000, 16, "a self-test");
    vk_lifetime_pool_resolved(dead, 0x2010, 16, "a self-test");
    const u64 resolves = count_of("pool resolve");
    {
        std::lock_guard lock(st().lock);
        check("lifetime: an address that resolves into a finalized pool is found, counted once per (pool, use) and the pool's uses are kept",
              resolves == 2 && st().violations.size() == 1 && st().pool_uses.size() == 1 && st().pool_uses.begin()->second.uses == 2);
    }

    // a texture pool entry registered for one texture and now holding another
    NvnDescriptorPool entries(NvnKind::TexturePool);
    entries.id = 1;
    NvnTexture first, second;
    first.id = 10;
    second.id = 11;
    vk_lifetime_texture_registered(entries, 3, &first, 0xAA);
    vk_lifetime_texture_resolved(entries, 3, first, "a self-test");
    check("lifetime: a descriptor entry that still names its texture is no violation", count_of("entry") == 0);
    vk_lifetime_texture_finalized(first, 120, 0xBB);
    vk_lifetime_texture_resolved(entries, 3, second, "a self-test");
    check("lifetime: a descriptor entry whose storage holds another texture now is found", count_of("entry") == 1);

    // the slots of the global descriptor arrays
    VkImageRec image_a, image_b;
    vk_lifetime_image_created(&image_a, first);
    vk_lifetime_image_created(&image_b, second);
    vk_lifetime_view_created(handle(0x100), &image_a, first);
    vk_lifetime_view_created(handle(0x200), &image_b, second);
    VkLifetimeBind bind;
    bind.id = 40;
    bind.texture = &second;
    bind.slot_texture = &second;
    bind.slot_texture_id = second.id;
    bind.slot_view = handle(0x200);
    bind.view = handle(0x200);
    bind.image_rec = &image_b;
    bind.cache_hit = true;
    bind.value = 7;
    bind.queue = 0;
    vk_lifetime_bind(bind);
    check("lifetime: a kept descriptor slot that holds the command's own view is no violation", count_of("slot") == 0);
    bind.slot_view = handle(0x100);  // the slot holds a view of the other image
    vk_lifetime_bind(bind);
    check("lifetime: a kept descriptor slot that holds another image's view is found", count_of("slot") == 1);
    bind.slot_view = handle(0x200);
    bind.slot_texture_id = 99;  // the slot's texture structure is at this texture's address but was another texture
    vk_lifetime_bind(bind);
    check("lifetime: a kept descriptor slot whose texture structure is at a reused host address is found", count_of("slot") == 2);

    // destroying an image that a descriptor slot still refers to, whose command buffer (value 7, queue 0) has not completed
    g_test_completed = [](u32) -> u64 { return 3; };
    GpuUse image_use;
    bool destroyed = false;
    std::function<void()> at_destroy = vk_lifetime_wrap_destroy(image_use, "image of texture", second.id, &image_b, [&] { destroyed = true; });
    at_destroy();
    check("lifetime: an image destroyed while a slot that refers to it was last bound by an unfinished command buffer is found, though its own use notes are clear", count_of("early destroy") == 1);
    vk_lifetime_use_noted(image_use, 0, 9);
    check("lifetime: a use noted of an object whose destruction is scheduled is found", count_of("dead use") == 1);
    vk_lifetime_present(vk_diag_present_now() + kLifetimeGraveyardPresents - 1);
    const bool kept = !destroyed;
    vk_lifetime_present(vk_diag_present_now() + kLifetimeGraveyardPresents);
    check("lifetime: the real destruction is delayed by the graveyard's presents and then runs", kept && destroyed);
    GpuUse noted_use;
    noted_use.value[0].store(7);
    std::function<void()> pending = vk_lifetime_wrap_destroy(noted_use, "memory pool", 9, nullptr, [] {});
    pending();
    check("lifetime: a destroy that finds a noted use ahead of the completed timeline value is found", count_of("pending use") == 1);
    g_test_completed = nullptr;

    {
        std::lock_guard lock(st().lock);
        st().violations.clear();
        st().violation_index.clear();
        st().pool_uses.clear();
        st().dead_uses.clear();
        st().dead_pools.clear();
        st().dead_textures.clear();
        st().registrations.clear();
        st().images.clear();
        st().views.clear();
        st().graveyard.clear();
        st().slots[0].clear();
        st().slots[1].clear();
        st().pools_finalized = st().textures_finalized = st().slot_checks = st().slot_stale = st().pool_resolves = st().pool_resolves_dead = st().entry_checks = st().destroys_checked = st().uses_noted_dead = 0;
        st().images_dead = st().graveyard_destroyed = 0;
    }
    g_lifetime_on = was_on;
    st().stop = was_stop;
}

// ---- the report ----------------------------------------------------------------------------------------------------------------------------

void vk_lifetime_report(JsonWriter& json) {
    json.key("lifetime_check").begin_object().field("enabled", g_lifetime_on);
    if (!g_lifetime_on) {
        json.end_object();
        return;
    }
    std::lock_guard lock(st().lock);
    json.field("mode", st().stop ? "stop" : "count").field("graveyard_presents", kLifetimeGraveyardPresents);
    json.field("memory_pools_finalized", st().pools_finalized).field("textures_finalized", st().textures_finalized).field("descriptor_pools_finalized", st().descriptor_pools_finalized).field("images_dead", st().images_dead);
    json.field("address_resolutions_checked", st().pool_resolves).field("address_resolutions_into_finalized_pools", st().pool_resolves_dead).field("descriptor_entries_checked", st().entry_checks);
    json.field("slot_binds_checked", st().slot_checks).field("stale_slots_found", st().slot_stale).field("destroys_checked", st().destroys_checked).field("uses_noted_of_dead_objects", st().uses_noted_dead);
    json.field("graveyard_pending", static_cast<u64>(st().graveyard.size())).field("graveyard_destroyed", st().graveyard_destroyed);
    json.field("note", "samplers are copied into the sampler pool's entry at registration and the VkSamplers are cached by state for the whole run, so none can be dead; buffers (nvnBufferFinalize) are views of their pool's address range, so a use after a buffer's finalize is a use of the pool");
    json.key("finalized_pools_used_after_finalize").begin_array();
    u32 listed = 0;
    for (const auto& [id, use] : st().pool_uses) {
        if (listed++ >= 80) break;
        json.begin_object().field("pool", id).field("size", use.pool.size).field("flags", std::format("0x{:x}", use.pool.flags)).field("created_present", use.pool.created).field("finalized_present", use.pool.present);
        json.field("finalized_by", std::format("0x{:x}", use.pool.caller)).field("uses", use.uses).field("first_use_present", use.first_use_present).field("youngest_use_age_presents", use.first_age == ~u64{0} ? 0 : use.first_age);
        json.field("oldest_use_age_presents", use.last_age).field("used_for", use.kinds).end_object();
    }
    json.end_array();
    json.key("violations").begin_array();
    for (const Violation& v : st().violations)
        json.begin_object().field("kind", v.kind).field("count", v.count).field("first_present", v.first_present).field("first_command", v.first_command).field("first_text", v.text).end_object();
    json.end_array().end_object();
}

}  // namespace ttyd
