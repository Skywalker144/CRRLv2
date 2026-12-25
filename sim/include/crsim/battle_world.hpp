// Ported from crforge core/src/main/java/org/crforge/core/battle/{Battle,EntityHolder,HolderPasses}.java
// and core/src/main/java/org/crforge/core/battle/unit/{BattleWorld,WorldEntity,CharacterEntity,TowerEntity,BuffComponent,BuffInstance,HitQueue,CharacterSpawns,EntityDeaths,KingElixir,ChampionController,AbilityCommand,Standard1v1Battle,BattleExpressionEnvironment,EntityFilterSubject,BattleValidatorQueries}.java
// @ c82e2d0f (https://github.com/voonhous/crforge)
#pragma once

#include "crsim/core_types.hpp"
#include "crsim/expr_filter.hpp"
#include "crsim/data_tables.hpp"
#include "crsim/pathfinding_grid.hpp"
#include "crsim/pathfinding_move.hpp"
#include "crsim/combat_target.hpp"
#include "crsim/match_deploy.hpp"
#include "crsim/projectile_area.hpp"
#include "crsim/actions_batch_b.hpp"
#include "crsim/actions_runtime.hpp"
#include "crsim/parity_trace.hpp"
#include "crsim/official_replay.hpp"
#include "crsim/coverage_stats.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace crsim {

// ============================================================================
// BattleWorld Fixed-Capacity POD Pool Sizes (Zero Heap Allocation in step())
// ============================================================================
inline constexpr int32_t BW_MAX_CHARACTERS      = 80;
inline constexpr int32_t BW_MAX_PROJECTILES     = 64;
inline constexpr int32_t BW_MAX_AREAS           = 32;
inline constexpr int32_t BW_MAX_ACTION_HOLDERS  = 48;
inline constexpr int32_t BW_MAX_PROJ_GROUPS     = 16;
inline constexpr int32_t BW_MAX_PROJ_CHAINS     = 16;
inline constexpr int32_t BW_MAX_BUFFS           = 8;
inline constexpr int32_t BW_MAX_BUFF_APPS       = 6;
inline constexpr int32_t BW_MAX_HIT_QUEUE       = 64;
inline constexpr int32_t BW_MAX_HEAL_QUEUE      = 16;
inline constexpr int32_t BW_MAX_COMMANDS        = 160;
inline constexpr int32_t BW_MAX_HEIGHT_PUSHES   = 4;
inline constexpr int32_t BW_MAX_TARGET_QUEUE    = 4;
inline constexpr int32_t BW_MAX_RIDERS          = 4;
inline constexpr int32_t BW_MAX_GROUP_LINKS     = 16;
inline constexpr int32_t BW_MAX_REFLECT_KEYS    = 128;
inline constexpr int32_t BW_MAX_DEAD_SPAWN_OBJECTS = 32;
inline constexpr int32_t BW_MAX_CHAMPION_COPIES = 8;

struct ReflectKeyEntry {
    int32_t reflector_id = INVALID_ENTITY_ID;
    int32_t pad = 0;
    int64_t key = 0;
};

// Component slot indices matching CharacterEntity / TowerEntity
inline constexpr int32_t SLOT_TARGETING  = 0;
inline constexpr int32_t SLOT_MOVEMENT   = 1;
inline constexpr int32_t SLOT_HIT_POINTS = 2;
inline constexpr int32_t SLOT_BUFFS      = 3;

// ============================================================================
// BuffInstanceState & BuffComponentState (POD)
// Ported from crforge core/src/main/java/org/crforge/core/battle/unit/{BuffInstance,BuffComponent}.java @ c82e2d0f
// ============================================================================
// Ported from BuffInstance.java:367-376 (Client 17 SourceApplication) @ c82e2d0f
struct BuffSourceApp {
    int32_t key = INVALID_ENTITY_ID;
    int32_t time_ms = 0;
    int32_t packed_level = 0;
};
static_assert(std::is_trivially_copyable_v<BuffSourceApp>);

struct BuffInstanceState {
    int32_t buff_id = INVALID_ROW_INDEX;
    int32_t remaining_ms = 0;
    int32_t packed_level = 0;
    int32_t source_id = INVALID_ENTITY_ID;
    int32_t source_launcher_id = INVALID_ENTITY_ID;
    int32_t source_side = 0;
    int32_t parent_id = INVALID_ENTITY_ID;
    int32_t cast_id = -1;
    int32_t hit_counter = 0;
    int32_t spawner_timer_ms = 0;
    int32_t spawns_left = 0;
    int32_t spawn_made = 0;
    int32_t source_app_count = 0;
    BuffSourceApp source_apps[BW_MAX_BUFF_APPS] = {};
    bool from_own_action = false;
    bool finished = false;
    uint8_t pad[2] = {};
};
static_assert(std::is_trivially_copyable_v<BuffInstanceState>);

struct BuffPool {
    static constexpr int32_t MAX_SLOTS = 64;

    BuffInstanceState items[MAX_SLOTS] = {};
    uint8_t used[MAX_SLOTS] = {};
    int16_t active_count = 0;
    int16_t high_water = 0;

    void clear() noexcept {
        if (high_water > 0) {
            std::memset(used, 0, static_cast<size_t>(high_water));
        }
        active_count = 0;
        high_water = 0;
    }

    int16_t alloc() noexcept {
        for (int16_t i = 0; i < MAX_SLOTS; ++i) {
            if (!used[i]) {
                used[i] = 1;
                items[i] = BuffInstanceState{};
                ++active_count;
                if (i + 1 > high_water) high_water = static_cast<int16_t>(i + 1);
                return i;
            }
        }
        return -1;
    }

    void free_slot(int16_t idx) noexcept {
        if (idx >= 0 && idx < MAX_SLOTS && used[idx]) {
            used[idx] = 0;
            --active_count;
        }
    }
};
static_assert(std::is_trivially_copyable_v<BuffPool>);

struct BuffComponentState {
    int16_t indices[BW_MAX_BUFFS] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int16_t count = 0;
    int16_t pad = 0;

    void clear() noexcept { count = 0; }
    void release_all(BuffPool& pool) noexcept {
        for (int32_t i = 0; i < count; ++i) {
            pool.free_slot(indices[i]);
            indices[i] = -1;
        }
        count = 0;
    }
    BuffInstanceState& at(BuffPool& pool, int32_t i) noexcept {
        return pool.items[indices[i]];
    }
    const BuffInstanceState& at(const BuffPool& pool, int32_t i) const noexcept {
        return pool.items[indices[i]];
    }
};
static_assert(std::is_trivially_copyable_v<BuffComponentState>);

// ============================================================================
// ChampionSlotState (POD)
// Ported from crforge core/src/main/java/org/crforge/core/battle/unit/ChampionController.java @ c82e2d0f
// ============================================================================
struct ChampionSlotState {
    bool active = false;
    bool allow_dynamic_reassignments = false;
    uint8_t pad[2] = {};
    int32_t slot = 0; // 1 or 2
    int32_t champion_unit_id = INVALID_ROW_INDEX;
    int32_t deploy_index = -1;
    int32_t cooldown_ms = 0;
    int32_t cooldown_full_ms = 1000;
    int32_t charges = -1; // UNLIMITED
    int32_t state = champion_button_state::ABSENT;
    int32_t override_state = 0;
    int32_t trigger_ms = 0;
    int32_t paid_mana = 0;
    int32_t deck_index = -1;
    int32_t copy_ids[BW_MAX_CHAMPION_COPIES] = {};
    int32_t copy_count = 0;
};
static_assert(std::is_trivially_copyable_v<ChampionSlotState>);

// ============================================================================
// CharacterSlot (unified POD for both CharacterEntity and TowerEntity)
// Ported from crforge core/src/main/java/org/crforge/core/battle/unit/{WorldEntity,CharacterEntity,TowerEntity}.java @ c82e2d0f
// ============================================================================
struct HeightPushEntry {
    int32_t height = 0;
    int32_t floor_height = 0;
};
static_assert(std::is_trivially_copyable_v<HeightPushEntry>);

struct TargetQueueEntry {
    int32_t entity_id = INVALID_ENTITY_ID;
    int32_t priority = 0;
};
static_assert(std::is_trivially_copyable_v<TargetQueueEntry>);

struct CharacterSlot {
    bool in_use = false;
    bool is_tower = false;
    bool crown_tower = false;
    bool building = false;
    bool air = false;
    bool occludes = false;
    bool occluder = false;
    bool moved_since_copy = false;
    bool alive = true;
    bool movement_active = false;
    bool movement_component = false;
    bool attached = false;
    bool is_clone = false;
    bool left = false;
    bool released = false;
    bool morphed = false;
    bool destroyed_at_limit = false;
    bool layered = false;
    bool holding_fire = false;
    bool king_activated = false;
    bool kamikaze_hit_ended = false;
    bool charged = false;
    bool start_on_admission = false;
    bool has_hit_points = false;
    bool undelivered_group_cost = false;
    bool troop_destroyed_listening = false;
    bool chained = false;
    bool has_registered_on_holder = false;

    int32_t id = INVALID_ENTITY_ID;
    int32_t unit_id = INVALID_ROW_INDEX;
    int32_t side = 0;
    int32_t lane = 0;

    int32_t x = 0;
    int32_t y = 0;
    int32_t z = 0;
    int32_t height_offset = 0;
    int32_t flying_height_override = 0;
    int32_t creator_id = INVALID_ENTITY_ID;
    int32_t dir_x = 0;
    int32_t dir_y = 0;
    int32_t prev_x = 0;
    int32_t prev_y = 0;
    int32_t prev_z = 0;

    int32_t state = GridEntityState::STANDING;
    uint64_t flags = 0;
    uint64_t pending_flags = 0;

    int32_t collision_radius = 0;
    int32_t mass = 0;
    int32_t deploy_countdown = 0;
    int32_t delay = 0;
    int32_t block_countdown_ms = 0;
    int32_t king_candidate = 0;
    int32_t targetable = 0;
    int32_t squared_distance_reduction = 0;
    int32_t pending_damage_amount = 0;
    int32_t pending_damage_duration_ms = 0;

    int32_t packed_level = 0;
    int32_t damage = 0;
    int32_t deploy_index = -1;
    int32_t cast_id = SPAWN_UNMODELLED_CAST_ID;
    int32_t hit_counter = 0;
    int32_t attack_count = 0;
    int32_t speed_budget = 0;

    // Component active bitmask (bit 0 = TARGETING, bit 1 = MOVEMENT, bit 2 = HIT_POINTS, bit 3 = BUFFS)
    uint8_t active_slots = 0;
    uint8_t pad_slots[3] = {};

    // Held projectile (pingpong / hook hold on targeting)
    int32_t held_projectile_id = INVALID_ENTITY_ID;

    // Action holder & variable pool indices (-1 if none allocated)
    int16_t action_holder_idx = -1;
    int16_t var_pool_idx = -1;

    // Not-attacking buff countdown
    int32_t not_attacking_ms = 0;

    // Spawner & collector state
    int32_t spawn_timer = 0;
    int32_t spawn_wave_made = 0;
    int32_t spawn_row_turn = 0;
    int32_t spawns_left = 0;
    int32_t collector_timer_ms = 0;

    // Champion / ability state
    int32_t souls = 0;
    int32_t undelivered_cost = 0;
    int32_t king_activation_timer_ms = 0;

    // Riders / parent / group / chain links (ID-based, pointer-free for memcpy fork!)
    int32_t parent_id = INVALID_ENTITY_ID;
    int32_t attach_angle = 0;
    int32_t rider_ids[BW_MAX_RIDERS] = {};
    int32_t rider_count = 0;

    int32_t group_source_id = INVALID_ENTITY_ID;
    int32_t group_ids[BW_MAX_GROUP_LINKS] = {};
    int32_t group_count = 0;

    int32_t chain_prev_id = INVALID_ENTITY_ID;
    int32_t chain_next_id = INVALID_ENTITY_ID;

    // Height pushes & targeting queue
    HeightPushEntry height_pushes[BW_MAX_HEIGHT_PUSHES] = {};
    int32_t height_push_count = 0;
    TargetQueueEntry target_queue[BW_MAX_TARGET_QUEUE] = {};
    int32_t target_queue_count = 0;

    // Fork-safe ID-based targeting links (rebound to pointers on step)
    int32_t reference_id = INVALID_ENTITY_ID;
    int32_t previous_reference_id = INVALID_ENTITY_ID;
    int32_t registered_tower_ids[SelectionChain::MAX_REGISTERED_TOWERS] = {};
    int32_t registered_tower_count = 0;
    int32_t seed_tower_id = INVALID_ENTITY_ID;

    // Fork-safe ID-based follow target (rebound before StateVisit)
    int32_t follow_target_id = INVALID_ENTITY_ID;

    // Embedded POD components
    HitPoints hp{};
    move::MovementState movement{};
    TargetingState targeting{};
    move::StateTimers timers{};
    BuffComponentState buffs{};

    constexpr bool is_active(int32_t slot) const noexcept {
        return (active_slots & (uint8_t{1} << slot)) != 0;
    }
    constexpr void set_active(int32_t slot, bool on) noexcept {
        if (on) active_slots |= static_cast<uint8_t>(uint8_t{1} << slot);
        else    active_slots &= static_cast<uint8_t>(~(uint8_t{1} << slot));
    }
    constexpr int32_t z_total() const noexcept { return wrap_add(z, height_offset); }
};
static_assert(std::is_trivially_copyable_v<CharacterSlot>);

// ============================================================================
// ProjectileSlot & AreaEffectSlot (with pool slot metadata & ActionHolder idx)
// ============================================================================
struct ProjectileSlot {
    bool in_use = false;
    uint8_t pad = 0;
    int16_t action_holder_idx = -1;
    ProjectileState state{};
};
static_assert(std::is_trivially_copyable_v<ProjectileSlot>);

struct AreaEffectSlot {
    bool in_use = false;
    uint8_t pad[3] = {};
    int16_t action_holder_idx = -1;
    int16_t pad2 = 0;
    AreaEffectState state{};
};
static_assert(std::is_trivially_copyable_v<AreaEffectSlot>);

// ============================================================================
// HitQueueState (POD)
// Ported from crforge core/src/main/java/org/crforge/core/battle/unit/HitQueue.java @ c82e2d0f
// ============================================================================
enum class QueuedHitKind : uint8_t {
    DIRECT = 0,
    PROJECTILE = 1,
    TYPED = 2,
    ACTION_DAMAGE = 3,
    AREA_TYPED = 4,
    CIRCLE_SHAPE_TYPED = 5,
    KILL = 6,
    KAMIKAZE_KILL = 7,
    KAMIKAZE_DRAIN = 8,
    CIRCLE_KILL = 9,
    CLEARING_KILL = 10,
    DRAIN = 11,
    DEFLECTED = 12,
    CAPTURE_HIT = 13,
    PROJECTILE_TRAVELLING = 14,
    REFLECTED = 15,
    AREA_CHAR = 16,
    BUFF_OVER_TIME = 17,
};

struct QueuedHit {
    QueuedHitKind kind = QueuedHitKind::DIRECT;
    bool reflected = false;
    bool passes_hidden = false;
    bool settled_at_queue = false;
    bool no_counter = false;
    uint8_t pad[3] = {};
    int32_t source_id = INVALID_ENTITY_ID;
    int32_t cause_id = INVALID_ENTITY_ID;
    int32_t target_id = INVALID_ENTITY_ID;
    int32_t source_side = 0;
    int32_t amount = 0;
    int32_t damage_id = 0;
    int32_t dir_x = 0;
    int32_t dir_y = 0;
    int32_t damage_type_id = INVALID_ROW_INDEX;
    int32_t added_damage = 0;
    int32_t projectile_id = INVALID_ENTITY_ID;
    int32_t from_x = 0;
    int32_t from_y = 0;
};
static_assert(std::is_trivially_copyable_v<QueuedHit>);

struct QueuedHeal {
    int32_t target_id = INVALID_ENTITY_ID;
    int32_t cause_id = INVALID_ENTITY_ID;
    int32_t heal_type_id = INVALID_ROW_INDEX;
    int32_t amount = 0;
    int32_t max_heal_percent = 100;
    bool is_typed = false;
    uint8_t pad[3] = {};
};
static_assert(std::is_trivially_copyable_v<QueuedHeal>);

struct HitQueueState {
    QueuedHit hits[BW_MAX_HIT_QUEUE] = {};
    int32_t hit_count = 0;
    QueuedHeal heals[BW_MAX_HEAL_QUEUE] = {};
    int32_t heal_count = 0;

    // Tracks per-character queued-total index start (for HitQueue::emptyQueuedTotal)
    int32_t queued_total_start[BW_MAX_CHARACTERS] = {};

    void clear() noexcept {
        hit_count = 0;
        heal_count = 0;
        std::memset(queued_total_start, 0, sizeof(queued_total_start));
    }

    constexpr bool has_queued_damage_or_healing() const noexcept {
        return hit_count > 0 || heal_count > 0;
    }
};
static_assert(std::is_trivially_copyable_v<HitQueueState>);

// ============================================================================
// EntityHolderState (POD)
// Ported from crforge core/src/main/java/org/crforge/core/battle/EntityHolder.java @ c82e2d0f
// ============================================================================
struct EntityRef {
    int32_t id = INVALID_ENTITY_ID;
    uint8_t kind = 0;     // KIND_AREA_EFFECT(3), KIND_PROJECTILE(4), KIND_CHARACTER(5)
    uint8_t pad = 0;
    int16_t slot = -1;    // index into characters/projectiles/areas pool
    int32_t required_id = INVALID_ENTITY_ID; // for addRequiring (buff children)
};
static_assert(std::is_trivially_copyable_v<EntityRef>);

struct EntityHolderState {
    EntityRef live[MAX_ENTITIES] = {};
    int32_t live_count = 0;

    EntityRef pending[MAX_ENTITIES] = {};
    int32_t pending_count = 0;

    // Per-kind monotonic ID counters (index by kind: 3=AreaEffect, 4=Projectile, 5=Character)
    int32_t next_counter[8] = {};

    bool ticking = false;
    bool in_pending_pass = false;
    bool pending_passes_done = false;
    uint8_t pad = 0;
    int32_t run_pass_tick = -1;

    int32_t allocate_id(int32_t kind) noexcept {
        int32_t seq = next_counter[kind]++;
        return kind * IDS_PER_KIND + (seq % IDS_PER_KIND);
    }
};
static_assert(std::is_trivially_copyable_v<EntityHolderState>);

// ============================================================================
// BattleCommandQueue (POD)
// ============================================================================
enum class BattleCmdKind : uint8_t {
    PLAY_CARD = 0,
    PLAY_MIRROR = 1,
    PLAY_VARIANT = 2,
    USE_ABILITY = 3,
    DEPLOY_UNIT = 4,
    PLACE_AREA_EFFECT = 5,
};

// Only board events are published. No resource balances, button/queue state,
// command attempts or payment callbacks can enter a public ledger.
struct BoardObserver {
    virtual void deploy(int side, int index, int card_row, bool mirror, int x, int y) noexcept = 0;
    virtual void clock(int side, int public_bar_ms, int draw_cooldown_ms) noexcept = 0;
    virtual void cast(int side, int id, int index, int unit_row, int x, int y) noexcept = 0;
    virtual void delivered(int side, int id, int index) noexcept = 0;
    virtual void lost(int side, int id, int index, int chain_heir) noexcept = 0;
    virtual void harvest(int side, int unit_row) noexcept = 0;
    virtual void death(int side, int unit_row, bool own) noexcept = 0;
    virtual void flash(int, int, int, int) noexcept {}
    virtual void visible_death(const CharacterSlot&) noexcept {}
protected:
    ~BoardObserver() = default;
};

struct QueuedBattleCommand {
    BattleCmdKind kind = BattleCmdKind::PLAY_CARD;
    uint8_t executed = 0;
    int8_t side = 0;
    int8_t variant_option = -1;
    int32_t given_tick = 0;
    int32_t run_tick = 0;
    int32_t card_id = INVALID_ROW_INDEX;
    int32_t level = 1;
    int32_t x = 0;
    int32_t y = 0;
    int32_t object_id = INVALID_ENTITY_ID; // for USE_ABILITY
    int32_t tracked_cmd_id = 0;            // 0 = untracked replay/oracle; >0 = tracked in cmd_trackers
};
static_assert(std::is_trivially_copyable_v<QueuedBattleCommand>);

struct BattleCommandQueue {
    QueuedBattleCommand items[BW_MAX_COMMANDS] = {};
    int32_t count = 0;

    void clear() noexcept { count = 0; }
};
static_assert(std::is_trivially_copyable_v<BattleCommandQueue>);

// ============================================================================
// BattleState (100% Trivially Copyable POD — Microsecond memcpy Fork!)
// ============================================================================
// Separate occupancy from the large, cold pool objects. Lowest free slot
// is part of the deterministic allocation order. A clone only invalidates
// slots previously occupied in dst, including any not yet on the live list.
template<int Capacity>
struct SlotMask {
    static constexpr int words = (Capacity + 63) / 64;
    uint64_t bits[words]{};

    int16_t acquire() noexcept {
        for (int w = 0; w < words; ++w) {
            const uint64_t free = ~bits[w];
            if (!free) continue;
            const int bit = __builtin_ctzll(free);
            const int slot = 64 * w + bit;
            if (slot >= Capacity) break;
            bits[w] |= uint64_t{1} << bit;
            return static_cast<int16_t>(slot);
        }
        return -1;
    }
    void release(int slot) noexcept {
        bits[slot / 64] &= ~(uint64_t{1} << (slot % 64));
    }
    template<class Slot>
    void copy_to(SlotMask& prev, Slot (&dst)[Capacity], const Slot (&src)[Capacity]) const noexcept {
        for (int w = 0; w < words; ++w) {
            for (uint64_t b = prev.bits[w] & ~bits[w]; b; b &= b - 1)
                dst[64*w + __builtin_ctzll(b)].in_use = false;
            for (uint64_t b = bits[w]; b; b &= b - 1) {
                const int slot = 64*w + __builtin_ctzll(b);
                dst[slot] = src[slot];
            }
            prev.bits[w] = bits[w];
        }
    }
};

struct BattleState {
    // Core battle clock & counters
    int32_t command_delay_ticks = COMMAND_DELAY_TICKS;
    int32_t tick = 0;
    int32_t clock_ms = 0;
    int32_t hit_counter = 0;
    int32_t projectile_group_counter = 0;
    int32_t next_own_cast_id = -2;
    int32_t characters_made = 0;
    int32_t pre_passes = 0;
    int32_t active_context_id = INVALID_CONTEXT_ID;

    // Flags
    bool has_match = false;
    bool match_ended = false;
    bool hits_held = false;
    bool endless_mode = false;
    bool towers_attack = true;
    bool settle_typed_damage_at_queue = true; // Client-17 default
    bool client_17 = true;
    uint8_t pad_flags = 0;

    // King character slot indices (-1 if none)
    int16_t king_slot[2] = {-1, -1};
    int16_t pad_king[2] = {};

    // Champion slots per side (2 per king)
    ChampionSlotState champion_slots[2][2] = {};

    // RNG & Match state
    BattleRandom rng{};
    LadderMatch match{};
    TargetLocks locks{};
    bool locks_created = false;
    uint8_t pad_locks[3] = {};

    // Entity holder & command queue
    EntityHolderState holder{};
    SlotMask<BW_MAX_CHARACTERS> char_used{};
    SlotMask<BW_MAX_PROJECTILES> proj_used{};
    SlotMask<BW_MAX_AREAS> area_used{};
    BattleCommandQueue commands{};

    // P0-3: Per-side tracked player commands & promised elixir (POD, 0-alloc)
    PlayerCommandTracker cmd_trackers[2] = {};
    int32_t next_tracked_cmd_id = 1;
    int32_t pad_cmd_tracker = 0;

    // Persistent routing grid (overlays[2], hashes, change flags, footprints)
    CellGrid grid{};

    // Entity & auxiliary POD pools
    CharacterSlot characters[BW_MAX_CHARACTERS] = {};
    BuffPool buff_pool{};
    ProjectileSlot projectiles[BW_MAX_PROJECTILES] = {};
    AreaEffectSlot areas[BW_MAX_AREAS] = {};
    ActionHolder action_holders[BW_MAX_ACTION_HOLDERS] = {};
    uint8_t action_holder_used[BW_MAX_ACTION_HOLDERS] = {};
    ActionStoragePool action_storage{};
    EntityIdListPool id_list_pool{};
    EntityVarPool var_pool{};
    SpawnOrderPool spawn_order_pool{};
    ProjectileGroupState proj_groups[BW_MAX_PROJ_GROUPS] = {};
    ProjectileChainState proj_chains[BW_MAX_PROJ_CHAINS] = {};
    ActionContextPool context_pool{};
    HitQueueState hit_queue{};
    ReflectKeyEntry reflect_keys[BW_MAX_REFLECT_KEYS] = {};
    int32_t reflect_key_count = 0;
    int32_t dead_spawn_write_idx = 0;
    int32_t dead_spawn_count = 0;
    int32_t pad_reflect = 0;
    SpawnObject dead_spawn_objects[BW_MAX_DEAD_SPAWN_OBJECTS] = {};
    CapturePool capture_pool{};

    // Ultra-fast active-only snapshot copy (zero heap allocation, bit-exact evolution vs memcpy).
    // Copies only live/in-use slots and active pool entries, skipping unused tail capacity.
    void clone_active_to(BattleState& dst) const noexcept {
        // 1. Header scalars, flags, king/champion slots, RNG, match, locks
        std::memcpy(static_cast<void*>(&dst), static_cast<const void*>(this), offsetof(BattleState, holder));

        // 2. EntityHolderState (copy only live[0..live_count-1] & pending[0..pending_count-1])
        dst.holder.live_count = holder.live_count;
        if (holder.live_count > 0) {
            std::memcpy(dst.holder.live, holder.live,
                        sizeof(EntityRef) * static_cast<size_t>(holder.live_count));
        }
        dst.holder.pending_count = holder.pending_count;
        if (holder.pending_count > 0) {
            std::memcpy(dst.holder.pending, holder.pending,
                        sizeof(EntityRef) * static_cast<size_t>(holder.pending_count));
        }
        std::memcpy(dst.holder.next_counter, holder.next_counter, sizeof(holder.next_counter));
        dst.holder.ticking = holder.ticking;
        dst.holder.in_pending_pass = holder.in_pending_pass;
        dst.holder.pending_passes_done = holder.pending_passes_done;
        dst.holder.pad = holder.pad;
        dst.holder.run_pass_tick = holder.run_pass_tick;

        // 3. BattleCommandQueue & PlayerCommandTrackers
        dst.commands.count = commands.count;
        if (commands.count > 0) {
            std::memcpy(dst.commands.items, commands.items,
                        sizeof(QueuedBattleCommand) * static_cast<size_t>(commands.count));
        }
        for (int32_t s = 0; s < 2; ++s) {
            dst.cmd_trackers[s].count = cmd_trackers[s].count;
            if (cmd_trackers[s].count > 0) {
                std::memcpy(dst.cmd_trackers[s].commands, cmd_trackers[s].commands,
                            sizeof(GivenCommand) * static_cast<size_t>(cmd_trackers[s].count));
            }
        }
        dst.next_tracked_cmd_id = next_tracked_cmd_id;

        // 4. Routing CellGrid (compact ~9.6 KB)
        dst.grid = grid;

        // 5. Entity pools
        char_used.copy_to(dst.char_used, dst.characters, characters);
        proj_used.copy_to(dst.proj_used, dst.projectiles, projectiles);
        area_used.copy_to(dst.area_used, dst.areas, areas);
        dst.buff_pool.active_count = buff_pool.active_count;
        dst.buff_pool.high_water = buff_pool.high_water;
        std::memcpy(dst.buff_pool.used, buff_pool.used, sizeof(buff_pool.used));
        for (int32_t i = 0; i < buff_pool.high_water; ++i) {
            if (buff_pool.used[i]) {
                dst.buff_pool.items[i] = buff_pool.items[i];
            }
        }

        // 6. ActionHolders & ActionStoragePool
        std::memcpy(dst.action_holder_used, action_holder_used, sizeof(action_holder_used));
        for (int32_t i = 0; i < BW_MAX_ACTION_HOLDERS; ++i) {
            if (action_holder_used[i]) {
                dst.action_holders[i] = action_holders[i];
            }
        }
        dst.action_storage.pending_active = action_storage.pending_active;
        dst.action_storage.running_active = action_storage.running_active;
        dst.action_storage.pending_high_water = action_storage.pending_high_water;
        dst.action_storage.running_high_water = action_storage.running_high_water;
        std::memcpy(dst.action_storage.pending_used, action_storage.pending_used, sizeof(action_storage.pending_used));
        std::memcpy(dst.action_storage.running_used, action_storage.running_used, sizeof(action_storage.running_used));
        for (int32_t i = 0; i < action_storage.pending_high_water; ++i) {
            if (action_storage.pending_used[i]) {
                dst.action_storage.pending[i] = action_storage.pending[i];
            }
        }
        for (int32_t i = 0; i < action_storage.running_high_water; ++i) {
            if (action_storage.running_used[i]) {
                dst.action_storage.running[i] = action_storage.running[i];
            }
        }

        // 7. Compact shared ID-list, variable, and spawn-order pools
        dst.id_list_pool.active_count = id_list_pool.active_count;
        dst.id_list_pool.high_water = id_list_pool.high_water;
        std::memcpy(dst.id_list_pool.used, id_list_pool.used, sizeof(id_list_pool.used));
        if (id_list_pool.high_water > 0) {
            std::memcpy(dst.id_list_pool.counts, id_list_pool.counts,
                        sizeof(int16_t) * static_cast<size_t>(id_list_pool.high_water));
            for (int32_t i = 0; i < id_list_pool.high_water; ++i) {
                if (id_list_pool.used[i] && id_list_pool.counts[i] > 0) {
                    std::memcpy(dst.id_list_pool.items[i], id_list_pool.items[i],
                                sizeof(int32_t) * static_cast<size_t>(id_list_pool.counts[i]));
                }
            }
        }
        dst.var_pool.active_count = var_pool.active_count;
        dst.var_pool.high_water = var_pool.high_water;
        std::memcpy(dst.var_pool.used, var_pool.used, sizeof(var_pool.used));
        for (int32_t i = 0; i < var_pool.high_water; ++i) {
            if (var_pool.used[i]) {
                dst.var_pool.maps[i] = var_pool.maps[i];
            }
        }
        dst.spawn_order_pool.active_count = spawn_order_pool.active_count;
        dst.spawn_order_pool.high_water = spawn_order_pool.high_water;
        std::memcpy(dst.spawn_order_pool.used, spawn_order_pool.used, sizeof(spawn_order_pool.used));
        for (int32_t i = 0; i < spawn_order_pool.high_water; ++i) {
            if (spawn_order_pool.used[i]) {
                std::memcpy(dst.spawn_order_pool.orders[i], spawn_order_pool.orders[i],
                            sizeof(spawn_order_pool.orders[i]));
            }
        }

        // 8. Projectile groups/chains, action contexts, hit queue, reflect keys, dead spawns, captures
        for (int32_t i = 0; i < BW_MAX_PROJ_GROUPS; ++i) {
            if (proj_groups[i].active) dst.proj_groups[i] = proj_groups[i];
            else dst.proj_groups[i].active = false;
        }
        for (int32_t i = 0; i < BW_MAX_PROJ_CHAINS; ++i) {
            if (proj_chains[i].active) dst.proj_chains[i] = proj_chains[i];
            else dst.proj_chains[i].active = false;
        }
        for (int32_t i = 0; i < MAX_ACTION_CONTEXTS; ++i) {
            if (context_pool.slots[i].active) dst.context_pool.slots[i] = context_pool.slots[i];
            else dst.context_pool.slots[i].active = 0;
        }
        dst.hit_queue.hit_count = hit_queue.hit_count;
        if (hit_queue.hit_count > 0) {
            std::memcpy(dst.hit_queue.hits, hit_queue.hits,
                        sizeof(QueuedHit) * static_cast<size_t>(hit_queue.hit_count));
        }
        dst.hit_queue.heal_count = hit_queue.heal_count;
        if (hit_queue.heal_count > 0) {
            std::memcpy(dst.hit_queue.heals, hit_queue.heals,
                        sizeof(QueuedHeal) * static_cast<size_t>(hit_queue.heal_count));
        }
        std::memcpy(dst.hit_queue.queued_total_start, hit_queue.queued_total_start,
                    sizeof(hit_queue.queued_total_start));
        dst.reflect_key_count = reflect_key_count;
        if (reflect_key_count > 0) {
            std::memcpy(dst.reflect_keys, reflect_keys,
                        sizeof(ReflectKeyEntry) * static_cast<size_t>(reflect_key_count));
        }
        dst.dead_spawn_write_idx = dead_spawn_write_idx;
        dst.dead_spawn_count = dead_spawn_count;
        if (dead_spawn_count > 0) {
            std::memcpy(dst.dead_spawn_objects, dead_spawn_objects,
                        sizeof(SpawnObject) * static_cast<size_t>(dead_spawn_count));
        }
        for (int32_t i = 0; i < CapturePool::MAX_SLOTS; ++i) {
            if (capture_pool.slots[i].in_use) dst.capture_pool.slots[i] = capture_pool.slots[i];
            else dst.capture_pool.slots[i].in_use = 0;
        }
    }
};
static_assert(std::is_trivially_copyable_v<BattleState>, "BattleState MUST be trivially copyable POD for memcpy fork");

// ============================================================================
// P0-3: Even-Footprint Building Symmetry & Canonical Self-Frame Tile Helpers
// ============================================================================
inline bool is_even_footprint_building(const DeployCard& card) noexcept {
    const DeployUnitInfo* pu = card.placement_unit();
    return (pu != nullptr) && !card.spell_as_deploy && pu->building
        && ((PlacementSearch::footprint(*pu) & 1) == 0);
}

inline constexpr int32_t mirror_x_tile(int32_t tx, bool is_even_fp) noexcept {
    if (is_even_fp) return (tx <= 0) ? 0 : (18 - tx);
    return 17 - tx;
}

inline constexpr void self_tile_to_world_tile(
    int32_t side,
    int32_t tx_self,
    int32_t ty_self,
    bool is_even_fp,
    int32_t& out_tx_world,
    int32_t& out_ty_world) noexcept {
    if ((side & 1) == 0) {
        out_tx_world = tx_self;
        out_ty_world = ty_self;
    } else if (is_even_fp) {
        out_tx_world = (tx_self <= 0) ? 0 : (18 - tx_self);
        out_ty_world = (ty_self <= 0) ? 0 : (32 - ty_self);
    } else {
        out_tx_world = 17 - tx_self;
        out_ty_world = 31 - ty_self;
    }
}

inline constexpr void world_tile_to_self_tile(
    int32_t side,
    int32_t tx_world,
    int32_t ty_world,
    bool is_even_fp,
    int32_t& out_tx_self,
    int32_t& out_ty_self) noexcept {
    self_tile_to_world_tile(side, tx_world, ty_world, is_even_fp, out_tx_self, out_ty_self);
}

inline constexpr void world_tile_to_world_units(
    int32_t tx_world,
    int32_t ty_world,
    bool is_even_fp,
    int32_t& out_x_units,
    int32_t& out_y_units) noexcept {
    out_x_units = is_even_fp ? (tx_world * 1000) : (tx_world * 1000 + 500);
    out_y_units = is_even_fp ? (ty_world * 1000) : (ty_world * 1000 + 500);
}

// ============================================================================
// CompiledBattleTables (Immutable Read-Only Cache Shared Across Worker Threads)
// ============================================================================
struct CompiledBattleTables {
    TileMap tile_map{};
    CellMapView cell_map_view{};

    EntityFlags entity_flags{};
    CombatEntityFlags combat_flags{};
    move::EntityFlagBits move_flags{};
    CellCosts cell_costs = CellCosts::standard();
    move::MovementGlobals move_globals{};
    ScalingGlobals scaling_globals = ScalingGlobals::standard();

    std::vector<RarityTable> rarity_tables;
    std::vector<TargetingConfig> targeting_configs;
    std::vector<move::MovementConfig> movement_configs;
    std::vector<move::SpeedConfig> speed_configs;
    std::vector<move::StateVisitConfig> state_visit_configs;
    std::vector<DeployCard> deploy_cards;
    std::vector<MatchCard> match_cards;
    std::vector<GameObjectFilter> compiled_filters;
    std::vector<Expression> compiled_expressions;
    std::vector<uint8_t> expr_valid;
    std::vector<int32_t> variable_start_values;

    int32_t champion_ability_action_id[2] = {INVALID_ROW_INDEX, INVALID_ROW_INDEX};
    int32_t knight_unit_id = INVALID_ROW_INDEX;
    int32_t default_support_spawn_group_id = INVALID_ROW_INDEX;

    static std::shared_ptr<const CompiledBattleTables> build(const GameTables& tables);
};

// ============================================================================
// BattleEngine (Immutable Tables + Precompiled Caches + Per-Thread Workspace)
// Kept OUTSIDE BattleState so BattleState stays compact & 0-alloc in step()!
// ============================================================================
struct BattleStepContext;

class BattleEngine {
public:
    explicit BattleEngine(const GameTables& tables);
    BattleEngine(const GameTables& tables, std::shared_ptr<const CompiledBattleTables> compiled);
    ~BattleEngine();

    const GameTables& tables() const noexcept { return *tables_; }
    const std::shared_ptr<const CompiledBattleTables>& compiled_tables() const noexcept { return compiled_; }
    const TileMap& tile_map() const noexcept { return tile_map_; }
    const CellMapView& cell_map_view() const noexcept { return cell_map_view_; }
    const EntityFlags& entity_flags() const noexcept { return entity_flags_; }
    int32_t default_support_spawn_group_id() const noexcept { return compiled_->default_support_spawn_group_id; }

    // Optional coverage instrumentation (kept outside BattleState -> zero overhead when nullptr)
    CoverageStats* cov = nullptr;
    void set_coverage(CoverageStats* stats) noexcept { cov = stats; }
    CoverageStats* coverage() const noexcept { return cov; }

    // ------------------------------------------------------------------------
    // Initialization APIs
    // ------------------------------------------------------------------------

    // Initialize a standard 1v1 Ladder match from a 10-card ScenarioScript (parity_trace.hpp)
    void init_from_scenario_script(BattleState& state, const ScenarioScript& script) const;

    // Initialize a standard 1v1 Ladder match from an OfficialScenarioPlan (official_replay.hpp)
    void init_from_official_plan(BattleState& state, const OfficialScenarioPlan& plan) const;

    // Fast zero-alloc 1v1 Ladder initializer (supports evo/hero slot flags & custom support towers)
    void init_standard_1v1(
        BattleState& state,
        int32_t seed,
        int32_t blue_player_word,
        int32_t red_player_word,
        int32_t blue_spawn_group_id,
        int32_t blue_king_level,
        int32_t blue_tower_level,
        int32_t red_spawn_group_id,
        int32_t red_king_level,
        int32_t red_tower_level,
        const int32_t* blue_deck_card_ids,
        const int32_t* blue_slot_flags,
        int32_t blue_deck_size,
        const int32_t* red_deck_card_ids,
        const int32_t* red_slot_flags,
        int32_t red_deck_size) const;

    // Queue commands directly onto BattleState (untracked replay/oracle path, 100% bit-exact)
    bool queue_play(BattleState& state, int32_t given_tick, int32_t run_tick,
                    int32_t side, int32_t card_id, int32_t level, int32_t x, int32_t y) const noexcept;
    bool queue_mirror(BattleState& state, int32_t given_tick, int32_t run_tick,
                      int32_t side, int32_t card_id, int32_t level, int32_t x, int32_t y) const noexcept;
    bool queue_variant(BattleState& state, int32_t given_tick, int32_t run_tick,
                       int32_t side, int32_t card_id, int32_t option, int32_t level, int32_t x, int32_t y) const noexcept;
    bool queue_ability(BattleState& state, int32_t given_tick, int32_t run_tick,
                       int32_t side, int32_t object_id) const noexcept;

    // P0-3 / P1-1: Client action legality, tracked play & ability submission
    // Ported from crforge core/src/main/java/org/crforge/core/battle/unit/{PlayerCommands,AbilityCommand}.java @ c82e2d0f
    PlayerGiving try_card(
        const BattleState& state,
        int32_t side,
        int32_t hand_slot,
        int32_t card_level = 11,
        int32_t* out_search_card_id = nullptr) const noexcept;

    // World-coordinate client play (exact port of PlayerCommands.playCard)
    PlayerGiving submit_tracked_play_world(
        BattleState& state,
        int32_t side,
        int32_t hand_slot,
        int32_t drop_x,
        int32_t drop_y,
        int32_t card_level = 11) const noexcept;

    // P0-3: Tracked play submission with PlayerCommandTracker, promised_elixir, duplicate-slot block,
    // and canonical self-frame -> world-frame coordinate decoding (including Tesla & GoblinDrill 2x2 even-footprint!)
    PlayerGiving submit_tracked_play(
        BattleState& state,
        int32_t side,
        int32_t hand_slot,
        int32_t tile_x_self,
        int32_t tile_y_self,
        int32_t card_level = 11) const noexcept;

    // Client champion ability legality & submission (exact port of PlayerCommands.{championUnit,tryAbility,useAbility} & AbilityCommand.tryGates)
    int32_t champion_unit_id(const BattleState& state, int32_t side, int32_t champ_slot) const noexcept;
    PlayerGiving try_ability(const BattleState& state, int32_t side, int32_t object_id) const noexcept;
    PlayerGiving submit_tracked_ability(BattleState& state, int32_t side, int32_t object_id) const noexcept;

    // Full 32x18 legal landing tile mask for a hand slot (world-frame or canonical self-frame)
    bool legal_tile_mask(
        const BattleState& state,
        int32_t side,
        int32_t hand_slot,
        uint8_t* out_mask_576,
        bool self_frame = true,
        int32_t card_level = 11) const noexcept;

    int32_t promised_elixir(const BattleState& state, int32_t side) const noexcept;
    int32_t free_elixir_units(const BattleState& state, int32_t side) const noexcept;
    void prune_released_commands(BattleState& state, int32_t side) const noexcept;

    // Thread-safe read-only helpers (do not mutate StepWorkspace)
    void read_towers_readonly(const BattleState& state, MatchTowerState& out) const noexcept;
    int32_t collect_mask_entities_readonly(const BattleState& state, MaskEntity* out, int32_t cap, int observer = -1) const noexcept;

    // ------------------------------------------------------------------------
    // Core Simulation Step (ZERO heap allocation!)
    // ------------------------------------------------------------------------
    void step(BattleState& state);
    void step_observed(BattleState& state, BoardObserver& events);

    // Returns true when match is decided and end screen timer has elapsed
    bool is_over(const BattleState& state) const noexcept;

    // ------------------------------------------------------------------------
    // Snapshot, Hash & Observation Extraction
    // ------------------------------------------------------------------------
    uint64_t compute_state_hash(const BattleState& state) const noexcept;
    void extract_tick_snapshot(const BattleState& state, TickSnapshot& out) const noexcept;
    void extract_official_observation(
        const BattleState& state, SmokeSchema schema, OfficialObservation& out) const;

    // Pre-built table lookup helpers
    const TargetingConfig& targeting_config(int32_t unit_id) const noexcept { return targeting_configs_[unit_id]; }
    const move::MovementConfig& movement_config(int32_t unit_id) const noexcept { return movement_configs_[unit_id]; }
    const move::SpeedConfig& speed_config(int32_t unit_id) const noexcept { return speed_configs_[unit_id]; }
    const move::StateVisitConfig& state_visit_config(int32_t unit_id) const noexcept { return state_visit_configs_[unit_id]; }
    const DeployCard& deploy_card(int32_t card_id) const noexcept { return deploy_cards_[card_id]; }
    const MatchCard& match_card(int32_t card_id) const noexcept { return match_cards_[card_id]; }
    const RarityTable& rarity_table(int32_t rarity_id) const noexcept { return rarity_tables_[rarity_id]; }
    const GameObjectFilter& compiled_filter(int32_t filter_id) const noexcept { return compiled_filters_[filter_id]; }

private:
    struct Impl;
    friend struct BattleStepContext;

    const GameTables* tables_ = nullptr;
    std::shared_ptr<const CompiledBattleTables> compiled_;

    // Read-only aliases into *compiled_ (zero-overhead access for BattleStepContext)
    const TileMap& tile_map_;
    const CellMapView& cell_map_view_;
    const EntityFlags& entity_flags_;
    const CombatEntityFlags& combat_flags_;
    const move::EntityFlagBits& move_flags_;
    const CellCosts& cell_costs_;
    const move::MovementGlobals& move_globals_;
    const ScalingGlobals& scaling_globals_;

    const std::vector<RarityTable>& rarity_tables_;
    const std::vector<TargetingConfig>& targeting_configs_;
    const std::vector<move::MovementConfig>& movement_configs_;
    const std::vector<move::SpeedConfig>& speed_configs_;
    const std::vector<move::StateVisitConfig>& state_visit_configs_;
    const std::vector<DeployCard>& deploy_cards_;
    const std::vector<MatchCard>& match_cards_;
    const std::vector<GameObjectFilter>& compiled_filters_;

    const std::vector<Expression>& compiled_expressions_;
    const std::vector<uint8_t>& expr_valid_;
    const std::vector<int32_t>& variable_start_values_;

    const int32_t (&champion_ability_action_id_)[2];
    int32_t knight_unit_id_ = INVALID_ROW_INDEX;

    // Reusable per-step workspace (OUTSIDE BattleState -> zero heap allocs & compact memcpy!)
    struct StepWorkspace {
        SpatialIndex spatial_index{};
        DeflectionIndex deflection_index{};
        RouteSearchBuffers route_buffers{};

        // Per-character-slot synchronized views (indexed by CharacterSlot index 0..BW_MAX_CHARACTERS-1)
        GridEntity grid_views[BW_MAX_CHARACTERS]{};
        CombatEntityView combat_views[BW_MAX_CHARACTERS]{};
        move::MoveEntity move_views[BW_MAX_CHARACTERS]{};
        TargetView target_views[BW_MAX_CHARACTERS]{};
        SelectionChain selection_chains[BW_MAX_CHARACTERS]{};

        // Pre-pass lists (character slots in ascending id order)
        int16_t present_slots[BW_MAX_CHARACTERS]{};
        int32_t present_count = 0;

        // Tick entity snapshot (EntityRef copy of holder.live at start of tick)
        EntityRef snapshot[MAX_ENTITIES]{};
        int32_t snapshot_count = 0;

        // Scratch buffers
        GridEntity* overlay_ptrs[BW_MAX_CHARACTERS]{};
        TargetView* present_target_ptrs[BW_MAX_CHARACTERS]{};
        const AreaEffectState* live_area_ptrs[BW_MAX_AREAS]{};
        int32_t live_area_count = 0;
        move::MarkerLog marker_log{};
        TargetView* side_king_tv[2] = {nullptr, nullptr};
        TargetView* side_princess_tv[2][SelectionChain::MAX_REGISTERED_TOWERS] = {};
        int32_t side_princess_count[2] = {0, 0};
    };
    mutable StepWorkspace ws_{};
    mutable std::unique_ptr<BattleStepContext> step_ctx_;

    BattleStepContext& bind_ctx(BattleState& state) const noexcept;

    void setup_towers(
        BattleState& state,
        int32_t spawn_group_id0, int32_t king_lvl0, int32_t tower_lvl0,
        int32_t spawn_group_id1, int32_t king_lvl1, int32_t tower_lvl1) const;
    int16_t create_tower(
        BattleState& state, int32_t unit_id, int32_t side,
        int32_t x, int32_t y, int32_t level) const;
};

} // namespace crsim
