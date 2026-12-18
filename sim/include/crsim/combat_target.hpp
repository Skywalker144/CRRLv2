// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/{target,combat}/* @ c82e2d0f (https://github.com/voonhous/crforge)
// Also ports crforge core/src/main/java/org/crforge/core/battle/TargetLocks.java,
// battle/unit/CombatGate.java, pathfinding/index/ShapeTests.java,
// pathfinding/state/StateSetter.java @ c82e2d0f (https://github.com/voonhous/crforge)
#pragma once

#include "crsim/core_types.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace crsim {

// ============================================================================
// Decoupled Pathfinding/Entity Constants & POD Views (No W1-M3/M4 Dependency)
// ============================================================================

namespace pathfinding_globals {
inline constexpr bool ADD_CHARACTER_RANGE_TO_RADIUS = true;
inline constexpr int32_t EXTRA_SIGHT_RANGE_TO_BUILDING = 0;
inline constexpr int32_t EXTRA_SIGHT_RANGE_TO_CROWN_TOWERS = 2000;
inline constexpr int32_t LOGIC_RANGE_EXTENSION_TO_KEEP_TARGET = 25;
inline constexpr int32_t LOGIC_CHARACTER_CONTINUOUS_DAMAGE_ATTACK_CLOSER = 500;
inline constexpr int32_t ATTACK_FINISH_TIME_MS = 250;
inline constexpr bool LOGIC_PATHFIND_BACKWARDS_TRY_KEEP_TARGET = true;
inline constexpr bool LOGIC_XPOS_BASED_TOWER_TARGETING = true;
inline constexpr bool LOGIC_DEFAULT_TARGET_USE_LANE_ID = false;
inline constexpr bool LOGIC_PRINCESS_TOWERS_ALWAYS_AS_DEFAULT_TARGET = true;
inline constexpr bool DISABLE_PATH_LINEID = true;
inline constexpr int32_t NEUTRAL_SIDE = 100;
} // namespace pathfinding_globals

namespace entity_state {
inline constexpr int32_t STANDING = 0;
inline constexpr int32_t MOVING = 1;
inline constexpr int32_t ATTACKING = 2;
inline constexpr int32_t DASHING = 3;
inline constexpr int32_t DEPLOYING = 4;
inline constexpr int32_t JUMPING = 5;
inline constexpr int32_t SPAWN_PATHFIND = 6;
inline constexpr int32_t INGAME_PATHFIND = 7;
inline constexpr int32_t CLONE_SETUP = 8;
inline constexpr int32_t MORPHING = 9;
inline constexpr int32_t CASTING = 10;
inline constexpr int32_t WAITING_TO_DEPLOY = 11;
inline constexpr int32_t FOLLOWING_REMOVED = 12;
inline constexpr int32_t FOLLOWING_REMOVED_BUILDING = 13;
inline constexpr int32_t COMPONENTS_DISABLED = 14;
inline constexpr int32_t ROUTE_FOLLOWING_ALTERNATE = 15;
inline constexpr int32_t ABILITY_FOLLOW_UP = 16;
} // namespace entity_state

// Dynamic game-tag bitmasks read by targeting, combat, and CombatGate (mirrors EntityFlags.java).
struct CombatEntityFlags {
    uint64_t dashing = 0;
    uint64_t no_dash = 0;
    uint64_t no_attack = 0;
    uint64_t lock_target = 0;
    uint64_t no_special_attack = 0;
    uint64_t untargetable = 0;
    uint64_t ignore_range_extension_to_keep_target = 0;
    uint64_t inactive = 0;
    uint64_t activating = 0;
    uint64_t hidden = 0;
    uint64_t no_damage = 0;
    uint64_t unkillable = 0;

    constexpr uint64_t keeps_targeting_off() const noexcept {
        return inactive | activating;
    }

    static constexpr CombatEntityFlags none() noexcept { return {}; }
};

// Lightweight POD view of GridEntity fields read/written by targeting, combat, and CombatGate.
struct CombatEntityView {
    int32_t id = 0;
    int32_t side = 0;
    int32_t type = 5;  // 5 = character/tower, 4 = projectile, 3 = contact/area effect
    int32_t lane = 0;
    int32_t x = 0;
    int32_t y = 0;
    int32_t z = 0;
    int32_t height_offset = 0;
    int32_t collision_radius = 0;
    int32_t state = entity_state::STANDING;
    uint64_t flags = 0;
    uint64_t pending_flags = 0;
    const CombatEntityFlags* flag_bits = nullptr;
    int32_t deploy_countdown = 0;
    int32_t delay = 0;
    int32_t king_candidate = 0;
    int32_t targetable = 0;
    int32_t squared_distance_reduction = 0;
    int32_t pending_damage_amount = 0;
    int32_t pending_damage_duration_ms = 0;
    bool crown_tower = false;
    bool building = false;
    bool air = false;
    bool alive = true;

    constexpr int32_t z_total() const noexcept { return wrap_add(z, height_offset); }

    // Mirrors SpatialIndex.team(GridEntity): neutral side (100) -> team 2, else side & 1.
    constexpr int32_t team() const noexcept {
        return side == pathfinding_globals::NEUTRAL_SIDE ? 2 : (side & 1);
    }

    constexpr CombatEntityFlags resolved_flag_bits() const noexcept {
        return flag_bits != nullptr ? *flag_bits : CombatEntityFlags::none();
    }
};

// Lightweight POD view of the MovementState fields read/written by TargetingVisit.
struct MovementView {
    int32_t pushback_in_flight = 0;
    int32_t block_countdown = 0;
    int32_t attack_pushback = 0;
    int32_t dash_time_ms = 0;
};

// Mirrors StateSetter.java
namespace state_setter {
inline void direct(void* /*ctx*/, CombatEntityView& entity, int32_t new_state) noexcept {
    entity.state = new_state;
}

inline void guarded(void* /*ctx*/, CombatEntityView& entity, int32_t new_state) noexcept {
    if (entity.deploy_countdown > 0 &&
        new_state != entity_state::CLONE_SETUP &&
        new_state != entity_state::FOLLOWING_REMOVED &&
        new_state != entity_state::FOLLOWING_REMOVED_BUILDING) {
        return;
    }
    entity.state = new_state;
}
} // namespace state_setter

// Mirrors ShapeTests.java (required by AreaDamage & spatial circle/box checks).
namespace shape_tests {

inline constexpr int32_t squared_distance_to_centre(
    const CombatEntityView& entity, int32_t x, int32_t y) noexcept {
    return fixed::guarded_sum_of_squares(wrap_sub(x, entity.x), wrap_sub(y, entity.y));
}

inline constexpr bool within_circle(
    int32_t ex, int32_t ey, int32_t er, int32_t x, int32_t y, int32_t radius) noexcept {
    int32_t reach = wrap_add(er, radius);
    return fixed::guarded_sum_of_squares(wrap_sub(x, ex), wrap_sub(y, ey)) < wrap_mul(reach, reach);
}

inline constexpr bool within_circle(
    const CombatEntityView& entity, int32_t x, int32_t y, int32_t radius) noexcept {
    return within_circle(entity.x, entity.y, entity.collision_radius, x, y, radius);
}

inline constexpr int32_t clamped_offset(int32_t value, int32_t low, int32_t size) noexcept {
    int32_t upper = wrap_add(low, size);
    int32_t clamped = value < upper ? value : upper;
    clamped = clamped > low ? clamped : low;
    return wrap_sub(clamped, value);
}

inline constexpr bool within_box(
    int32_t ex, int32_t ey, int32_t r,
    int32_t left, int32_t top, int32_t width, int32_t height) noexcept {
    int32_t dx = clamped_offset(ex, left, width);
    if (dx > r || dx < wrap_neg(r)) {
        return false;
    }
    int32_t dy = clamped_offset(ey, top, height);
    if (dy > r || dy < wrap_neg(r)) {
        return false;
    }
    uint32_t dist_sq = static_cast<uint32_t>(wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy)));
    uint32_t r_sq = static_cast<uint32_t>(wrap_mul(r, r));
    return dist_sq < r_sq;
}

inline constexpr bool within_box(
    const CombatEntityView& entity,
    int32_t left, int32_t top, int32_t width, int32_t height) noexcept {
    return within_box(entity.x, entity.y, entity.collision_radius, left, top, width, height);
}

inline constexpr bool within_circle_shape(
    const CombatEntityView& entity, int32_t x, int32_t y, int32_t radius) noexcept {
    if (!entity.building) {
        return within_circle(entity, x, y, radius);
    }
    int32_t r = entity.collision_radius;
    int32_t dx = clamped_offset(x, wrap_sub(entity.x, r), wrap_mul(2, r));
    if (dx > radius || dx < wrap_neg(radius)) {
        return false;
    }
    int32_t dy = clamped_offset(y, wrap_sub(entity.y, r), wrap_mul(2, r));
    if (dy > radius || dy < wrap_neg(radius)) {
        return false;
    }
    uint32_t dist_sq = static_cast<uint32_t>(wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy)));
    uint32_t rad_sq = static_cast<uint32_t>(wrap_mul(radius, radius));
    return dist_sq < rad_sq;
}

inline constexpr bool box_overlap(
    const CombatEntityView& entity,
    int32_t x, int32_t y, int32_t radius, int32_t half_height) noexcept {
    int32_t r = entity.collision_radius;
    int32_t ex = entity.x;
    int32_t ey = entity.y;
    if (wrap_add(ex, r) < wrap_sub(x, radius)) {
        return false;
    }
    if (wrap_add(ey, r) < wrap_sub(y, half_height)) {
        return false;
    }
    if (wrap_sub(ex, r) >= wrap_add(x, radius)) {
        return false;
    }
    return wrap_sub(ey, r) < wrap_add(y, half_height);
}

} // namespace shape_tests

// ============================================================================
// Part 1: Combat — Level Scaling, HitPoints, Healing, Damage, AreaDamage
// ============================================================================

// Mirrors RarityTable.java
struct RarityTable {
    static constexpr int32_t MAX_MULTIPLIERS = 24;

    const char* name = "";
    int32_t relative_level = 0;
    int32_t level_count = 0;
    int32_t multiplier_count = 0;
    int32_t power_level_multiplier[MAX_MULTIPLIERS] = {};

    constexpr int32_t first_level() const noexcept { return relative_level + 1; }
    int32_t multiplier(int32_t index) const;

    static const RarityTable COMMON;
    static const RarityTable RARE;
    static const RarityTable EPIC;
    static const RarityTable LEGENDARY;
    static const RarityTable CHAMPION;
    static const RarityTable EXPERIMENTAL;
};

// Mirrors PackedLevel.java
struct PackedLevel {
    static constexpr int32_t pack(int32_t level, const RarityTable& rarity) noexcept {
        int32_t high = level >> 8;
        int32_t relative = rarity.relative_level;
        if (high == relative) {
            return level;
        }
        int32_t low_signed = static_cast<int32_t>(static_cast<int8_t>(level));
        int32_t raw_steps = wrap_sub(wrap_add(high, low_signed), relative);
        int32_t steps_val = raw_steps > 0 ? raw_steps : 0;
        return (relative << 8) | (steps_val & 0xff);
    }

    static int32_t from_level(int32_t level, const RarityTable& rarity);
    static int32_t king(int32_t level, const RarityTable& rarity);

    static constexpr int32_t steps(int32_t packed) noexcept {
        return static_cast<int32_t>(static_cast<int8_t>(packed));
    }

    static constexpr int32_t relative_level(int32_t packed) noexcept {
        return packed >> 8;
    }

    static constexpr int32_t level(int32_t packed) noexcept {
        return wrap_add(wrap_add(relative_level(packed), steps(packed)), 1);
    }
};

// Mirrors ScalingMode.java
enum class ScalingMode : uint8_t {
    NONE = 0,
    CARD_DAMAGE = 1,
    CARD_HITPOINTS = 2,
    KING_DAMAGE = 3,
    KING_HITPOINTS = 4,
    TOWER_DAMAGE = 5,
    TOWER_HITPOINTS = 6
};

inline constexpr bool is_card_scaling(ScalingMode mode) noexcept {
    return mode == ScalingMode::CARD_DAMAGE || mode == ScalingMode::CARD_HITPOINTS;
}

// Mirrors ScalingGlobals.java
struct ScalingGlobals {
    struct Percentages {
        int32_t per_level = 0;
        int32_t at_cap = 0;
        int32_t after_cap = 0;
        constexpr bool operator==(const Percentages& o) const noexcept {
            return per_level == o.per_level && at_cap == o.at_cap && after_cap == o.after_cap;
        }
        constexpr bool operator!=(const Percentages& o) const noexcept { return !(*this == o); }
    };

    int32_t tower_scaling_start_exp_level = 9;
    int32_t damage_increase_percent_per_king_level = 8;
    int32_t damage_increase_percent_per_king_level_at_tournament_cap = 10;
    int32_t damage_increase_percent_per_king_level_after_tournament_cap = 10;
    int32_t hitpoint_increase_percent_per_king_level = 7;
    int32_t hitpoint_increase_percent_per_king_level_at_tournament_cap = 10;
    int32_t hitpoint_increase_percent_per_king_level_after_tournament_cap = 10;
    int32_t damage_increase_percent_per_tower_level = 8;
    int32_t damage_increase_percent_per_tower_level_at_tournament_cap = 10;
    int32_t damage_increase_percent_per_tower_level_after_tournament_cap = 10;
    int32_t hitpoint_increase_percent_per_tower_level = 8;
    int32_t hitpoint_increase_percent_per_tower_level_at_tournament_cap = 10;
    int32_t hitpoint_increase_percent_per_tower_level_after_tournament_cap = 10;

    static constexpr ScalingGlobals standard() noexcept { return {}; }

    constexpr Percentages percentages(ScalingMode mode) const noexcept {
        switch (mode) {
            case ScalingMode::KING_DAMAGE:
                return {damage_increase_percent_per_king_level,
                        damage_increase_percent_per_king_level_at_tournament_cap,
                        damage_increase_percent_per_king_level_after_tournament_cap};
            case ScalingMode::KING_HITPOINTS:
                return {hitpoint_increase_percent_per_king_level,
                        hitpoint_increase_percent_per_king_level_at_tournament_cap,
                        hitpoint_increase_percent_per_king_level_after_tournament_cap};
            case ScalingMode::TOWER_DAMAGE:
                return {damage_increase_percent_per_tower_level,
                        damage_increase_percent_per_tower_level_at_tournament_cap,
                        damage_increase_percent_per_tower_level_after_tournament_cap};
            case ScalingMode::TOWER_HITPOINTS:
                return {hitpoint_increase_percent_per_tower_level,
                        hitpoint_increase_percent_per_tower_level_at_tournament_cap,
                        hitpoint_increase_percent_per_tower_level_after_tournament_cap};
            case ScalingMode::NONE:
            case ScalingMode::CARD_DAMAGE:
            case ScalingMode::CARD_HITPOINTS:
            default:
                return {0, 0, 0};
        }
    }
};

// Mirrors LevelScaling.java
struct LevelScaling {
    static constexpr int32_t LARGE_MULTIPLIER = 100000;

    static int32_t scale(
        const ScalingGlobals& globals,
        int32_t base,
        int32_t packed_level,
        ScalingMode mode,
        const RarityTable* rarity);

    static int32_t hitpoints(
        const ScalingGlobals& globals,
        int32_t hp,
        int32_t packed_level,
        const RarityTable* rarity,
        bool summoner,
        bool summoner_tower);

    using IntSupplierFn = int32_t (*)(void* ctx);

    static int32_t damage(
        const ScalingGlobals& globals,
        int32_t dmg,
        int32_t packed_level,
        const RarityTable* rarity,
        bool summoner,
        bool summoner_tower,
        IntSupplierFn projectile_damage_fn = nullptr,
        void* projectile_damage_ctx = nullptr);
};

// Mirrors HitPoints.java (zero-allocation POD)
struct HitPoints {
    static constexpr int32_t MAX_DEDUPE_IDS = 12;

    int32_t hit_points = 0;
    int32_t maximum = 0;
    int32_t last_hit_heading = 0;
    int32_t team_pools[2] = {0, 0};
    int32_t shield = 0;
    int32_t shield_maximum = 0;
    int32_t decay_step = 0;
    int32_t decay_carry = 0;
    int32_t dedupe_ids[MAX_DEDUPE_IDS] = {};
    int32_t dedupe_ticks[MAX_DEDUPE_IDS] = {};
    int32_t dedupe_count = 0;

    static HitPoints create(int32_t max_hp);

    static constexpr int32_t calc_decay_step(int32_t max_hp, int32_t life_time_ms) noexcept {
        if (life_time_ms < 1) {
            return 0;
        }
        return fixed::div(fixed::div(wrap_mul(max_hp, 100000), life_time_ms), 20);
    }

    bool decay() noexcept;
    void end_decay() noexcept;

    constexpr bool alive() const noexcept { return hit_points > 0; }
    static constexpr bool is_alive(const HitPoints* hp) noexcept {
        return hp == nullptr || hp->alive();
    }
    static constexpr bool is_removable(bool removal_requested, const HitPoints* hp) noexcept {
        return removal_requested || !is_alive(hp);
    }

    constexpr int32_t team_pool(int32_t team) const noexcept { return team_pools[team]; }
    constexpr void set_team_pool(int32_t team, int32_t value) noexcept { team_pools[team] = value; }

    bool is_dedupe_listed(int32_t dedupe_id) const noexcept;
    int32_t dedupe_tick(int32_t dedupe_id) const;
    void list_dedupe(int32_t dedupe_id, int32_t tick) noexcept;
    void refresh_dedupe(int32_t dedupe_id, int32_t tick);
};

// Mirrors Healing.java
struct Healing {
    static void heal(HitPoints& hp, int32_t amount, int32_t over_heal_percent, bool king_tower) noexcept;
    static void typed_heal(HitPoints& hp, int32_t amount, int32_t max_heal_percent, bool king_tower) noexcept;
};

// Mirrors DamageResult.java
struct DamageResult {
    bool landed = false;
    int32_t applied = 0;
    bool died = false;
    bool accepted = false;

    static constexpr DamageResult nothing() noexcept { return {false, 0, false, false}; }
    static constexpr DamageResult ended() noexcept { return {false, 0, false, true}; }
    static constexpr DamageResult make(bool landed_v, int32_t applied_v, bool died_v) noexcept {
        return {landed_v, applied_v, died_v, landed_v};
    }

    constexpr bool operator==(const DamageResult& o) const noexcept {
        return landed == o.landed && applied == o.applied && died == o.died && accepted == o.accepted;
    }
    constexpr bool operator!=(const DamageResult& o) const noexcept { return !(*this == o); }
};

// Mirrors DamageQueries.java (zero-allocation POD with direct fields + optional callbacks)
struct DamageQueries {
    void* ctx = nullptr;

    bool damage_forbidden = false;
    bool immune = false;
    bool hidden = false;
    bool untouchable = false;
    bool damage_held = false;
    bool battle_ended = false;
    bool target_has_buff_component = true;
    int32_t extra_damage = 0;
    bool attacker_has_buff_component = true;
    int32_t attacker_damage_percent = 100;
    int32_t attacker_crown_tower_percent = 100;
    bool crown_tower_target = false;
    bool unkillable = false;
    int32_t battle_tick = 0;

    // Optional dynamic callbacks (when nullptr, fall back to the POD value/default above).
    bool (*untouchable_fn)(void* ctx) = nullptr;
    bool (*unkillable_fn)(void* ctx) = nullptr;
    int32_t (*modify_damage_fn)(void* ctx, int32_t damage) = nullptr;
    int32_t (*extra_damage_fn)(void* ctx) = nullptr;
    int32_t (*heard_fn)(void* ctx, int32_t amount) = nullptr;
    void (*hit_counted_fn)(void* ctx) = nullptr;
    void (*before_subtraction_fn)(void* ctx) = nullptr;
    void (*hit_points_taken_fn)(void* ctx, int32_t amount) = nullptr;

    static constexpr DamageQueries standard() noexcept { return {}; }

    bool is_untouchable() const noexcept {
        return untouchable_fn != nullptr ? untouchable_fn(ctx) : untouchable;
    }
    bool is_unkillable() const noexcept {
        return unkillable_fn != nullptr ? unkillable_fn(ctx) : unkillable;
    }
    int32_t call_modify_damage(int32_t dmg) const noexcept {
        return modify_damage_fn != nullptr ? modify_damage_fn(ctx, dmg) : dmg;
    }
    int32_t call_extra_damage() const noexcept {
        return extra_damage_fn != nullptr ? extra_damage_fn(ctx) : extra_damage;
    }
    int32_t call_heard(int32_t amount) const noexcept {
        return heard_fn != nullptr ? heard_fn(ctx, amount) : amount;
    }
    void call_hit_counted() const noexcept {
        if (hit_counted_fn != nullptr) hit_counted_fn(ctx);
    }
    void call_before_subtraction() const noexcept {
        if (before_subtraction_fn != nullptr) before_subtraction_fn(ctx);
    }
    void call_hit_points_taken(int32_t amount) const noexcept {
        if (hit_points_taken_fn != nullptr) hit_points_taken_fn(ctx, amount);
    }
};

// Mirrors DamageApplication.java
struct DamageApplication {
    static DamageResult damage(
        HitPoints& hit_points,
        int32_t damage,
        int32_t dedupe_id,
        int32_t direction_x,
        int32_t direction_y,
        const DamageQueries& queries);

    static DamageResult settled_typed_hit(
        HitPoints& hit_points,
        int32_t damage,
        int32_t dedupe_id,
        int32_t direction_x,
        int32_t direction_y,
        const DamageQueries& queries);

    static DamageResult over_time(
        HitPoints& hit_points,
        int32_t damage,
        const DamageQueries& queries);

    static DamageResult kill(HitPoints& hit_points, const DamageQueries& queries);
    static DamageResult kill(HitPoints& hit_points, int32_t amount, const DamageQueries& queries);

    static DamageResult drain(HitPoints& hit_points, int32_t damage, const DamageQueries& queries);
    static DamageResult kamikaze_drain(HitPoints& hit_points, int32_t damage, const DamageQueries& queries);

    static DamageResult typed_hit(
        HitPoints& hit_points,
        int32_t amount,
        int32_t damage_id,
        int32_t direction_x,
        int32_t direction_y,
        const DamageQueries& queries);
};

// ============================================================================
// Part 2: Targeting — Config, State, Views, Ranges, Validation, Selection, Visit
// ============================================================================

// Mirrors AttackSequenceEntry.java
struct AttackSequenceEntry {
    static constexpr int32_t NO_OVERRIDE = -1;
    static constexpr int32_t DEFAULT_HIT_SPEED_MULTIPLIER = 100;

    int32_t range_override = NO_OVERRIDE;
    int32_t minimum_range_override = NO_OVERRIDE;
    int32_t sight_range_override = NO_OVERRIDE;
    int32_t hit_speed_multiplier = DEFAULT_HIT_SPEED_MULTIPLIER;
    int32_t multiple_targets_override = NO_OVERRIDE;
    int32_t remember_multiple_targets = NO_OVERRIDE;
    int32_t attack_start_delay = 0;

    static constexpr AttackSequenceEntry none() noexcept { return {}; }
};

// Mirrors TargetingConfig.java (zero-allocation POD)
struct TargetingConfig {
    static constexpr int32_t STANDARD_SIGHT_CLIP = 1000;
    static constexpr int32_t MAX_ATTACK_SEQUENCE_STEPS = 16;
    static constexpr int32_t MAX_ATTACK_SEQUENCE_ENTRIES = 16;

    const char* config_key = nullptr;
    int32_t range = 0;
    int32_t minimum_range = 0;
    int32_t special_range = 0;
    int32_t collision_radius = 0;
    int32_t sight_range = 0;
    int32_t sight_range_for_characters = 0;
    int32_t sight_clip = 0;
    int32_t sight_clip_side = 0;
    int32_t attack_sequence_mode = 0;
    int32_t attack_sequence_length = 0;
    int32_t attack_sequence_step_ids[MAX_ATTACK_SEQUENCE_STEPS] = {};
    int32_t attack_sequence_step_id_count = 0;
    int32_t attack_sequence_step_before_start = 0;
    AttackSequenceEntry attack_sequence_entries[MAX_ATTACK_SEQUENCE_ENTRIES] = {};
    int32_t attack_sequence_entry_count = 0;
    bool target_lowest_hp = false;
    bool is_building = false;
    bool is_summoner_tower = false;
    bool building_target = false;
    bool target_only_buildings = false;
    bool target_only_troops = false;
    bool target_only_towers = false;
    bool target_only_king_tower = false;
    bool do_not_target_towers = false;
    bool attacks_ground = false;
    bool attacks_air = false;
    int32_t suck_elixir_speed = 0;
    int32_t dash_count = 0;
    bool ignore_targets_with_buff = false;
    bool deprioritize_targets_with_buff = false;
    bool morph_keep_target = false;
    int32_t life_time = 0;
    bool has_projectile = false;
    bool has_special_projectile = false;
    int32_t hit_speed = 0;
    int32_t load_time = 0;
    bool load_first_hit = false;
    bool load_after_retarget = false;
    bool reset_hit_timer_when_no_target = false;
    bool reselects_every_visit = false;
    bool drops_reference_after_attack = false;
    int32_t dash_cooldown = 0;
    int32_t dash_min_range = 0;
    int32_t dash_max_range = 0;
    int32_t dash_distance = 0;
    int32_t dash_landing_time = 0;
    int32_t dashing_pushback = 0;
    bool dash_stops_at_contact = false;
    bool has_dash_start_effect = false;
    int32_t special_min_range = 0;
    int32_t special_load_time = 0;
    int32_t special_charge_time = 0;
    bool special_ignore_buildings = false;
    bool special_attacks_to_ignore_list = false;
    int32_t burst = 0;
    int32_t burst_delay = 0;
    bool burst_keep_target = false;
    int32_t multiple_targets = 0;
    bool unique_multiple_targets = false;
    bool all_targets_hit = false;
    bool remember_multiple_targets = false;
    int32_t attack_dash_time = 0;
    int32_t attack_finish_time = 0;
    bool override_attack_finish_time = false;
    bool keep_target_with_pending_damage = false;
    int32_t jump_height = 0;
    bool has_on_starting_attack_action = false;
    bool has_hit_effect = false;
    int32_t hit_effect_variant = 0;
    bool burst_affect_animation = false;
    int32_t stop_time_after_attack = 0;
    int32_t crown_tower_damage_percent = 0;
    int32_t area_damage_radius = 0;
    bool self_as_aoe_center = false;
    bool keep_charging_after_attack = false;
    int32_t dash_immune_to_damage_time = 0;

    static TargetingConfig for_unit(
        int32_t raw_range,
        int32_t sight_range_v,
        int32_t collision_radius_v,
        int32_t hit_speed_ms,
        int32_t load_time_ms,
        bool attacks_ground_v,
        bool attacks_air_v) noexcept;

    static TargetingConfig tower(
        const char* config_key_v,
        int32_t raw_range,
        int32_t sight_range_v,
        int32_t collision_radius_v,
        int32_t hit_speed_ms,
        int32_t load_time_ms,
        bool summoner_tower) noexcept;

    const AttackSequenceEntry* entry(int32_t step_id) const noexcept;
    int32_t multiple_targets_at(int32_t index) const noexcept;
    bool remembers_targets_at(int32_t index) const noexcept;
    bool remembers_any_targets() const noexcept;
    int32_t attack_start_delay_at(int32_t index) const noexcept;
    int32_t step_id(int32_t index) const noexcept;
};

// Mirrors TargetingGlobals.java
struct TargetingGlobals {
    int32_t range_extension_to_keep_target = pathfinding_globals::LOGIC_RANGE_EXTENSION_TO_KEEP_TARGET;
    int32_t attack_finish_time_ms = 250;
    bool preserve_target_if_hit_started = true;
    bool current_target_ignores_pending_damage = true;
    bool compare_using_hit_started = true;
    bool clear_special_load_on_reference_loss = true;
    bool load_first_hit_reset_timer_when_zapped = true;
    bool load_first_hit_reset_timer_after_attack = true;
    bool load_first_hit_keep_loaded_after_discard = true;
    int32_t pending_damage_ignore_if_duration_less = 600;
    bool cancel_hit_from_long_distance = true;
    int32_t cancel_hit_from_long_distance_range = 1500;

    static constexpr TargetingGlobals standard_1v1() noexcept { return {}; }
};

// Mirrors TargetView.java
struct TargetView {
    CombatEntityView* entity = nullptr;
    const TargetingConfig* config = nullptr;
    int32_t hit_points = 0;
    bool hit_points_present = true;

    using AcceptanceFn = bool (*)(void* ctx, const CombatEntityView* asker, bool area_query);
    AcceptanceFn accepts_fn = nullptr;
    void* accepts_ctx = nullptr;
    bool accepts_all = true;

    bool buff_component_present = false;
    int32_t pending_damage_key = 0;
    int32_t hidden_countdown_ms = 0;
    bool crown_tower_target = false;
    bool summoner_tower_entity = false;
    int16_t view_slot = -1;

    static constexpr TargetView make(CombatEntityView* e, const TargetingConfig* cfg) noexcept {
        TargetView v{};
        v.entity = e;
        v.config = cfg;
        v.summoner_tower_entity = (cfg != nullptr && cfg->is_summoner_tower);
        return v;
    }

    bool accepts_attacker(const CombatEntityView* asker, bool acceptance_flag) const noexcept {
        if (accepts_fn != nullptr) {
            return accepts_fn(accepts_ctx, asker, acceptance_flag);
        }
        return accepts_all;
    }

    void set_accepts_attacker(bool accepts) noexcept {
        accepts_fn = nullptr;
        accepts_ctx = nullptr;
        accepts_all = accepts;
    }

    int32_t pending_damage_amount() const noexcept { return entity->pending_damage_amount; }
    int32_t pending_damage_duration() const noexcept { return entity->pending_damage_duration_ms; }
    int32_t x() const noexcept { return entity->x; }
    int32_t y() const noexcept { return entity->y; }
    int32_t z() const noexcept { return entity->z_total(); }
    int32_t radius() const noexcept { return entity->collision_radius; }
    int32_t id() const noexcept { return entity->id; }
    bool alive() const noexcept { return entity->alive; }
    bool building() const noexcept { return entity->building; }
    bool crown_tower() const noexcept { return entity->crown_tower; }
    bool air() const noexcept { return entity->air; }
    bool ground() const noexcept { return !entity->air; }
    bool tower_flag() const noexcept { return (entity->king_candidate & 1) != 0; }
    bool presence_flag() const noexcept { return (entity->targetable & 1) != 0; }
    int32_t squared_distance_reduction() const noexcept { return entity->squared_distance_reduction; }
    bool summoner_tower_column() const noexcept { return config != nullptr && config->is_summoner_tower; }
};

// Mirrors TargetingState.java (zero-allocation POD)
struct TargetingState {
    static constexpr int32_t NO_SEQUENCE_STEP = -1;
    static constexpr int32_t MAX_HIT_TARGET_IDS = 16;
    static constexpr int32_t MAX_REMEMBERED_TARGET_IDS = 8;

    CombatEntityView* owner = nullptr;
    const TargetingConfig* config = nullptr;
    TargetView* reference = nullptr;
    void (*reference_listener)(void* ctx, TargetView* ref) = nullptr;
    void* reference_listener_ctx = nullptr;
    TargetView* previous_reference = nullptr;
    TargetingGlobals globals = TargetingGlobals::standard_1v1();

    int32_t target_locking_buffs = 0;
    int32_t last_reference_x = 0;
    int32_t last_reference_y = 0;
    int32_t last_reference_z = 0;

    int32_t retarget_cooldown_ms = 0;
    int32_t attack_sequence_index = 0;
    int32_t attack_timer_ms = 0;
    int32_t load_timer_ms = 0;
    int32_t attack_block_timer_ms = 0;
    int32_t resume_delay_elapsed_ms = 0;
    int32_t resume_delay_ms = 0;
    int32_t visit_hold_ms = 0;
    int32_t target_lost_timer_ms = 0;

    int32_t special_load_timer_ms = 0;
    int32_t special_charge_timer_ms = 0;
    int32_t dash_windup_ms = 0;

    int32_t burst_progress_ms = 0;
    int32_t burst_origin_x = 0;
    int32_t burst_origin_y = 0;
    int32_t burst_delay_timer_ms = 0;

    int32_t hit_target_ids[MAX_HIT_TARGET_IDS] = {};
    int32_t hit_target_id_count = 0;
    int32_t remembered_target_ids[MAX_REMEMBERED_TARGET_IDS] = {};
    int32_t remembered_target_id_count = 0;

    int32_t attack_start_delay_ms = 0;
    int32_t dash_chain_count = 0;
    int32_t dash_first_x = 0;
    int32_t dash_first_y = 0;
    int32_t hit_bookkeeping_count = 0;
    int32_t hit_bookkeeping_flag = 0;

    bool targeting_component_active = true;
    bool movement_component_active = false;
    bool route_leads_away = false;
    bool kept_by_pending_damage_check = false;
    bool hit_started = false;
    bool charge_strike = false;
    bool instant_hit = false;
    bool attack_time_rounded_up = false;
    bool attack_resume_flag = false;
    bool hit_in_progress = false;
    bool hit_in_progress_without_reference = false;
    bool visit_suspended = false;
    bool special_load_pending = false;
    bool alive_check_bypass = false;
    bool skip_selection_next_visit = false;
    uint8_t pad_flags = 0;

    void clear_attack() noexcept;
    void store_reference_position() noexcept;

    bool has_hit_target_id(int32_t id) const noexcept;
    void add_hit_target_id(int32_t id) noexcept;
    bool has_remembered_target_id(int32_t id) const noexcept;
    void add_remembered_target_id(int32_t id) noexcept;
    bool remove_first_remembered_target_id(int32_t id) noexcept;
    void clear_remembered_target_ids() noexcept { remembered_target_id_count = 0; }
};

// Mirrors TargetingOutcome.java
struct TargetingOutcome {
    bool resume_requested = false;
    bool route_preparation_requested = false;
    void (*route_preparer)(void* ctx) = nullptr;
    void* route_preparer_ctx = nullptr;

    void request_route_preparation() noexcept {
        route_preparation_requested = true;
        if (route_preparer != nullptr) {
            route_preparer(route_preparer_ctx);
        }
    }

    void clear() noexcept {
        resume_requested = false;
        route_preparation_requested = false;
    }
};

// Mirrors AttackRange.java
struct AttackRange {
    static constexpr int32_t CONTACT_RANGE = 250;
    static constexpr int32_t CONTACT_RANGE_TYPE = 3;

    static int32_t attack_range(const TargetingState& t) noexcept;
    static int32_t min_range(const TargetingState& t) noexcept;
    static int32_t attack_range_with_radius(const TargetingState* t) noexcept;
    static const AttackSequenceEntry* sequence_entry(
        const TargetingState& t, const TargetingConfig& cfg) noexcept;
};

// Mirrors SightRange.java
struct SightRange {
    static constexpr int32_t OVERRIDING_SEQUENCE_LENGTH = 2;

    static int32_t sight_range(const TargetingState& t) noexcept;
};

// Mirrors RangeTest.java
struct RangeTest {
    static constexpr int32_t squared_distance(
        int32_t px, int32_t py, int32_t x, int32_t y) noexcept {
        return fixed::squared_distance(px, py, x, y);
    }

    static bool range_test(
        const TargetView& target,
        int32_t x,
        int32_t y,
        int32_t range,
        int32_t minimum_range,
        bool inner_only) noexcept;

    static bool reference_in_range(
        const TargetingState& t, const TargetView& target, int32_t extension) noexcept;

    static bool touch(const TargetingState& t, const TargetView& target) noexcept;
};

// Mirrors ValidatorQueries.java
struct ValidatorQueries {
    int32_t avatar_count = 2;
    const char* excluded_config_key = "HeistStorage3";
    void* ctx = nullptr;

    bool (*owner_ignores_fn)(void* ctx, int32_t target_id) = nullptr;
    bool (*maps_to_tower_slot_fn)(void* ctx, const TargetView& target) = nullptr;
    bool (*non_character_owner_accepts_fn)(void* ctx, const TargetView& target) = nullptr;
    bool (*attack_sequence_rejects_fn)(void* ctx, const TargetView& target) = nullptr;
    bool (*carries_ignored_buff_fn)(void* ctx, const TargetView& target) = nullptr;
    bool (*pending_damage_buff_holds_fn)(void* ctx, const TargetView& target) = nullptr;
    bool (*pending_damage_is_recent_fn)(void* ctx, const TargetView& target, int32_t duration) = nullptr;
    int32_t (*committed_damage_fn)(void* ctx, const TargetView& target, int32_t key) = nullptr;
    bool (*pending_damage_accepted_fn)(void* ctx, const TargetView& target, int32_t amount) = nullptr;
    bool (*unkillable_fn)(void* ctx, const TargetView& target) = nullptr;

    static constexpr ValidatorQueries standard_1v1() noexcept { return {}; }
};

// Mirrors ReferenceValidator.java
struct ReferenceValidator {
    static constexpr int32_t MODE_RECHECK = 0;
    static constexpr int32_t MODE_TAKE = 1;
    static constexpr int32_t TYPE_CHARACTER = 5;
    static constexpr int32_t TYPE_CONTACT = 3;

    static bool validate(
        const TargetingState& t,
        const TargetView* target,
        int32_t mode,
        const ValidatorQueries& queries) noexcept;

    static bool shared_validate(
        const TargetingState& t,
        const TargetView* target,
        bool skip_team_check,
        bool only_buildings,
        bool acceptance_flag,
        bool mode,
        const ValidatorQueries& queries) noexcept;

    static bool air_only_gate(const TargetingConfig& cfg, const TargetView& target) noexcept;
};

// Mirrors AreaDamage.java (placed here because it references TargetingState, TargetView, ValidatorQueries)
struct AreaDamageSpec {
    int32_t x = 0;
    int32_t y = 0;
    int32_t radius = 0;
    int32_t damage = 0;
    int32_t tower_damage = 0;
    int32_t hit_id = 0;
    int32_t limit = 0;
    bool own_side = false;
    bool hits_air = false;
    bool hits_ground = false;
    bool split = false;
    int32_t push = 0;
    int32_t push_x = 0;
    int32_t push_y = 0;
};

struct AreaDamageChain {
    int32_t x = 0;
    int32_t y = 0;
    int32_t radius = 0;
    int32_t hit_ids[MAX_ENTITIES] = {};
    int32_t hit_id_count = 0;

    bool contains(int32_t id) const noexcept {
        for (int32_t i = 0; i < hit_id_count; ++i) {
            if (hit_ids[i] == id) return true;
        }
        return false;
    }

    void add(int32_t id) noexcept {
        if (hit_id_count < MAX_ENTITIES) {
            hit_ids[hit_id_count++] = id;
        }
    }
};

struct AreaDamageOutcome {
    TargetView* in_circle[MAX_ENTITIES] = {};
    int32_t in_circle_count = 0;
    TargetView* validated[MAX_ENTITIES] = {};
    int32_t validated_count = 0;
    TargetView* victims[MAX_ENTITIES] = {};
    int32_t victims_count = 0;
    TargetView* damaged[MAX_ENTITIES] = {};
    int32_t damaged_count = 0;
    TargetView* pushed[MAX_ENTITIES] = {};
    int32_t pushed_count = 0;

    void clear() noexcept {
        in_circle_count = 0;
        validated_count = 0;
        victims_count = 0;
        damaged_count = 0;
        pushed_count = 0;
    }
};

struct AreaDamageQueries {
    void* ctx = nullptr;
    bool (*untouchable_fn)(void* ctx, const TargetView& victim) = nullptr;
    DamageResult (*damage_fn)(void* ctx, TargetView& victim, int32_t damage, int32_t hit_id) = nullptr;
    bool (*push_fn)(void* ctx, TargetView& victim, int32_t x, int32_t y, int32_t distance) = nullptr;
};

struct AreaDamage {
    static void damage(
        const TargetingState& owner,
        TargetView* const* entities,
        int32_t entity_count,
        const AreaDamageSpec& area,
        AreaDamageChain* chain,
        const ValidatorQueries& validator_queries,
        const AreaDamageQueries& queries,
        AreaDamageOutcome* out_outcome = nullptr);
};

// Mirrors SelectionQueries.java
struct SelectionQueries {
    void* ctx = nullptr;

    int32_t (*candidates_fn)(
        void* ctx, int32_t x, int32_t y, int32_t radius,
        TargetView** out_buf, int32_t max_out) = nullptr;
    int32_t (*all_candidates_fn)(
        void* ctx, TargetView** out_buf, int32_t max_out) = nullptr;
    void (*release_candidates_fn)(void* ctx) = nullptr;
    bool (*validate_fn)(void* ctx, TargetView* candidate, int32_t mode) = nullptr;
    bool (*carries_deprioritizing_buff_fn)(void* ctx, const TargetView& candidate) = nullptr;
    TargetView* (*default_target_fn)(void* ctx) = nullptr;
    bool touchdown_mode = false;
    void (*on_starting_attack_fn)(void* ctx) = nullptr;
};

// Mirrors TargetPriority.java
struct TargetPriority {
    static constexpr int32_t PREFERRED = 1;
    static constexpr int32_t ORDINARY = 0;

    static int32_t priority(
        const TargetingState& t,
        const TargetView& candidate,
        const SelectionQueries& queries) noexcept;
};

// Mirrors DefaultSelectionQueries.java
struct DefaultSelectionQueries {
    bool alternate_seed_active = false;
    TargetView* alternate_seed = nullptr;
    bool suppress_tower_seed = false;
    bool alternate_goal_mode = false;
    bool special_objects_active = false;
    TargetView* const* special_objects = nullptr;
    int32_t special_object_count = 0;
    int32_t registered_object_count = 4;
    bool plugin_override = false;
    int32_t unit_side = -1;
    const char* excluded_config_key = "HeistStorage3";

    static constexpr DefaultSelectionQueries standard_1v1() noexcept { return {}; }
    constexpr int32_t expected_candidate_count() const noexcept {
        return registered_object_count / 2;
    }
};

// Mirrors DefaultTargetSelection.java
struct DefaultTargetSelection {
    struct Rules {
        bool disable_path_lane_id = pathfinding_globals::DISABLE_PATH_LINEID;
        bool princess_towers_always_default = pathfinding_globals::LOGIC_PRINCESS_TOWERS_ALWAYS_AS_DEFAULT_TARGET;
        bool x_position_based_tower_targeting = pathfinding_globals::LOGIC_XPOS_BASED_TOWER_TARGETING;
        bool use_lane_id = pathfinding_globals::LOGIC_DEFAULT_TARGET_USE_LANE_ID;

        static constexpr Rules standard() noexcept { return {}; }
    };

    struct Ranking {
        TargetView* selected = nullptr;
        int32_t threshold = INT32_MAX_VAL;
    };

    using ValidateFn = bool (*)(void* ctx, TargetView* candidate);

    static constexpr int32_t approx_distance(int32_t dx, int32_t dy) noexcept {
        return fixed::approx_distance(dx, dy);
    }

    static Ranking rank_candidates(
        int32_t unit_x,
        int32_t unit_y,
        int32_t unit_lane,
        int32_t arena_height_cells,
        TargetView* const* candidates,
        int32_t candidate_count,
        TargetView* incumbent,
        int32_t threshold,
        bool use_lane_id,
        bool require_matching_lane,
        ValidateFn validate_fn,
        void* validate_ctx) noexcept;

    static TargetView* select_default_target(
        int32_t unit_x,
        int32_t unit_y,
        int32_t unit_lane,
        int32_t elapsed_ms,
        int32_t arena_height_cells,
        TargetView* seed,
        TargetView* const* candidates,
        int32_t candidate_count,
        const Rules& rules,
        const DefaultSelectionQueries& queries,
        ValidateFn validate_fn,
        void* validate_ctx) noexcept;
};

// Mirrors ReferenceSetter.java
struct ReferenceSetter {
    static void set_reference(
        TargetingState& t,
        TargetView* reference,
        bool force_refresh,
        bool suppress_wind_up_reload,
        bool skip_recheck,
        const SelectionQueries* queries,
        TargetingOutcome& outcome) noexcept;
};

// Mirrors CandidateSelector.java
struct CandidateSelector {
    static void select(
        TargetingState& t,
        bool use_all,
        bool buildings_only,
        const SelectionQueries& queries,
        TargetingOutcome& outcome) noexcept;
};

// Mirrors MultiTargetLookup.java
struct MultiTargetLookup {
    static constexpr int32_t REMEMBERED_PRIORITY = 1000;

    struct Queries {
        SelectionQueries base{};
        int32_t (*lookup_candidates_fn)(
            void* ctx, int32_t x, int32_t y, int32_t radius,
            TargetView** out_buf, int32_t max_out) = nullptr;
    };

    static TargetView* lookup(
        const TargetingState& t, int32_t index, const Queries& queries) noexcept;
};

// Mirrors RemovalNotice.java
struct RemovalNotice {
    static void entity_removed(
        TargetingState& t, const TargetView* removed, TargetView* replacement) noexcept;
};

// Mirrors HitQueries.java
struct HitQueries {
    static constexpr int32_t NO_CHARGE = -1;
    static constexpr int32_t CHARGE_COMPLETE = 10000;

    void* ctx = nullptr;

    int32_t (*damage_fn)(void* ctx) = nullptr;
    int32_t (*special_damage_fn)(void* ctx) = nullptr;
    int32_t (*charge_progress_fn)(void* ctx) = nullptr;
    int32_t (*charged_damage_fn)(void* ctx) = nullptr;
    void (*reset_charge_fn)(void* ctx) = nullptr;
    void (*hit_allowed_fn)(void* ctx) = nullptr;
    void (*attack_counted_fn)(void* ctx) = nullptr;
    void (*step_pushback_fn)(void* ctx, TargetView* target) = nullptr;
    void (*direct_hit_dealt_fn)(void* ctx) = nullptr;
    bool (*owner_movement_on_fn)(void* ctx) = nullptr;
    void (*attack_recoil_fn)(void* ctx, int32_t x, int32_t y) = nullptr;
    bool (*attack_forbidden_fn)(void* ctx) = nullptr;
    int32_t (*next_hit_id_fn)(void* ctx) = nullptr;
    void (*deal_damage_fn)(
        void* ctx, TargetView* target, int32_t damage, int32_t hit_id,
        int32_t direction_x, int32_t direction_y) = nullptr;
    void (*launch_projectiles_fn)(
        void* ctx, TargetingState& t, TargetView* target,
        int32_t sequence_index, bool special) = nullptr;
    bool (*projectile_overridden_fn)(void* ctx) = nullptr;
    bool (*entry_decides_projectile_fn)(void* ctx) = nullptr;
    bool (*entry_fires_fn)(void* ctx) = nullptr;
    bool (*entry_action_fn)(void* ctx) = nullptr;
    void (*run_entry_action_fn)(void* ctx, TargetView* target) = nullptr;
    void (*run_attack_action_fn)(void* ctx, TargetView* target) = nullptr;
    void (*run_attack_self_action_fn)(void* ctx) = nullptr;
    void (*run_additional_attack_action_fn)(void* ctx, TargetView* target) = nullptr;
    void (*area_damage_fn)(
        void* ctx, int32_t x, int32_t y, int32_t radius,
        int32_t damage, int32_t tower_damage, int32_t hit_id) = nullptr;
    void (*buff_on_damage_fn)(void* ctx, TargetView* target) = nullptr;
    void (*hit_ended_fn)(void* ctx) = nullptr;
    bool (*skips_end_of_discarded_hit_fn)(void* ctx) = nullptr;
    bool (*hit_listeners_fn)(void* ctx) = nullptr;
    int32_t (*listened_damage_fn)(
        void* ctx, int32_t damage, int32_t hit_id, bool crown_tower) = nullptr;
    void (*attack_ended_fn)(void* ctx) = nullptr;

    int32_t call_damage() const noexcept { return damage_fn != nullptr ? damage_fn(ctx) : 0; }
    int32_t call_special_damage() const noexcept {
        return special_damage_fn != nullptr ? special_damage_fn(ctx) : call_damage();
    }
    int32_t call_charge_progress() const noexcept {
        return charge_progress_fn != nullptr ? charge_progress_fn(ctx) : NO_CHARGE;
    }
    int32_t call_charged_damage() const noexcept {
        return charged_damage_fn != nullptr ? charged_damage_fn(ctx) : call_damage();
    }
};

// Mirrors DirectHit.java
struct DirectHit {
    static void resolve(
        TargetingState& t,
        TargetView* target,
        int32_t damage,
        bool missed,
        const HitQueries& queries) noexcept;

    static constexpr int32_t crown_tower_damage(int32_t percent, int32_t damage) noexcept {
        int32_t clamped = percent > -100 ? percent : -100;
        int32_t scale = wrap_add(clamped, 100);
        return fixed::div_or_zero(wrap_add(wrap_mul(scale, damage), 99), 100);
    }
};

// Mirrors HitApplication.java
struct HitApplication {
    static bool apply(TargetingState& t, TargetView* target, const HitQueries& queries);
    static bool apply(
        TargetingState& t, TargetView* target, int32_t sequence_index, const HitQueries& queries);
    static bool apply(
        TargetingState& t,
        TargetView* target,
        int32_t sequence_index,
        bool last,
        const HitQueries& queries);
};

// Mirrors TargetingQueries.java + HitSink.java
struct TargetingQueries {
    static constexpr int32_t TICK_MS = crsim::TICK_MS;

    void* ctx = nullptr;

    int32_t (*scale_time_step_fn)(void* ctx, int32_t base_ms) = nullptr;
    bool (*attack_timers_held_fn)(void* ctx) = nullptr;
    void (*state_setter_fn)(void* ctx, CombatEntityView& entity, int32_t new_state) = nullptr;
    void* state_setter_ctx = nullptr;
    bool has_buff_component = false;
    int32_t (*extra_target_count_fn)(void* ctx) = nullptr;
    bool (*ability_in_progress_fn)(void* ctx) = nullptr;
    bool (*dash_range_reached_fn)(void* ctx, TargetView* reference) = nullptr;
    bool (*stops_without_target_fn)(void* ctx) = nullptr;
    bool attack_timers_held = false;
    bool building_keeps_attacking = false;
    int32_t (*null_target_id_fn)(void* ctx) = nullptr;
    int32_t (*next_attack_sequence_step_fn)(void* ctx, int32_t attack_timer_ms) = nullptr;
    TargetView* (*run_selection_fn)(void* ctx) = nullptr;
    bool (*validate_reference_fn)(void* ctx, int32_t mode) = nullptr;
    // Mirrors HitSink.hit(target, sequenceIndex, extraTargets, last) -> true when nothing landed.
    bool (*hit_sink_fn)(
        void* ctx, TargetView* target, int32_t sequence_index,
        int32_t extra_targets, bool last) = nullptr;
    void (*on_starting_attack_fn)(void* ctx) = nullptr;
    void (*turn_toward_fn)(void* ctx, TargetView* reference) = nullptr;
    void (*start_dash_fn)(
        void* ctx, TargetView* target, int32_t x, int32_t y, int32_t radius) = nullptr;
    int32_t (*dash_damage_index_fn)(void* ctx, int32_t slot) = nullptr;
    int32_t (*dash_candidates_fn)(
        void* ctx, int32_t x, int32_t y, int32_t radius,
        TargetView** out_buf, int32_t max_out) = nullptr;
    void (*release_dash_candidates_fn)(void* ctx) = nullptr;
    bool (*apply_dash_hit_fn)(
        void* ctx, TargetView* target, int32_t damage_index,
        int32_t vector_x, int32_t vector_y) = nullptr;
    void (*apply_dash_pushback_fn)(
        void* ctx, TargetView* target, int32_t from_x, int32_t from_y, int32_t pushback) = nullptr;
    TargetView* (*multi_target_fn)(void* ctx, int32_t index, bool unique) = nullptr;
    int32_t (*unique_multi_targets_fn)(
        void* ctx, TargetView** out_buf, int32_t max_out) = nullptr;

    int32_t call_scale_time_step(int32_t base_ms) const noexcept {
        return scale_time_step_fn != nullptr ? scale_time_step_fn(ctx, base_ms) : base_ms;
    }
    int32_t call_time_step_ms() const noexcept { return call_scale_time_step(TICK_MS); }
    bool call_attack_timers_held() const noexcept {
        return attack_timers_held || (attack_timers_held_fn != nullptr && attack_timers_held_fn(ctx));
    }
    void call_set_state(CombatEntityView& e, int32_t new_state) const noexcept {
        if (state_setter_fn != nullptr) {
            state_setter_fn(state_setter_ctx != nullptr ? state_setter_ctx : ctx, e, new_state);
        } else {
            state_setter::guarded(nullptr, e, new_state);
        }
    }
};

// Mirrors AttackTimerAdvance.java
struct AttackTimerAdvance {
    static void advance(
        TargetingState& t, const TargetingConfig& cfg, const TargetingQueries& queries) noexcept;
};

// Mirrors TargetingVisit.java
struct TargetingVisit {
    static constexpr int32_t DASH_KEEP_RANGE_MARGIN = 1000;
    static constexpr int32_t PROJECTILE_KEEP_EXTENSION = 500;

    static void targeting_visit(
        TargetingState& t,
        CombatEntityView& e,
        MovementView* movement,
        const TargetingQueries& queries,
        TargetingOutcome& outcome) noexcept;

    static void clear_reference(
        TargetingState& t, CombatEntityView& e, TargetingOutcome& outcome) noexcept;

    static void attack_reset(TargetingState& t, TargetingOutcome& outcome) noexcept;
};

// Mirrors SelectionChain.java (decoupled from W1-M3 SpatialIndex via POD query callbacks)
struct SpatialQueryAdapter {
    void* ctx = nullptr;
    int32_t (*target_candidates_fn)(
        void* ctx, int32_t x, int32_t y, int32_t radius,
        TargetView** out_buf, int32_t max_out) = nullptr;
    int32_t (*multi_target_candidates_fn)(
        void* ctx, int32_t x, int32_t y, int32_t radius,
        TargetView** out_buf, int32_t max_out) = nullptr;
    int32_t (*all_candidates_fn)(
        void* ctx, TargetView** out_buf, int32_t max_out) = nullptr;
    void (*release_fn)(void* ctx) = nullptr;
};

struct SelectionChain {
    static constexpr int32_t MAX_REGISTERED_TOWERS = 8;

    SpatialQueryAdapter spatial{};
    TargetingState* state = nullptr;
    int32_t arena_height_cells = 64;
    ValidatorQueries validator_queries = ValidatorQueries::standard_1v1();
    DefaultSelectionQueries default_selection_queries = DefaultSelectionQueries::standard_1v1();
    DefaultTargetSelection::Rules default_selection_rules = DefaultTargetSelection::Rules::standard();

    TargetView* registered_towers[MAX_REGISTERED_TOWERS] = {};
    int32_t registered_tower_count = 0;
    TargetView* seed = nullptr;

    void* hooks_ctx = nullptr;
    bool (*hit_sink_fn)(
        void* ctx, TargetView* target, int32_t sequence_index,
        int32_t extra_targets, bool last) = nullptr;
    bool (*attack_timers_held_fn)(void* ctx) = nullptr;
    int32_t (*time_scaler_fn)(void* ctx, int32_t base_ms) = nullptr;
    int32_t (*window_walk_fn)(void* ctx, int32_t attack_timer_ms) = nullptr;
    bool (*deprioritizing_buff_carrier_fn)(void* ctx, const TargetView& candidate) = nullptr;
    void (*state_setter_fn)(void* ctx, CombatEntityView& entity, int32_t new_state) = nullptr;
    void* state_setter_ctx = nullptr;
    bool building_keeps_attacking = false;
    bool (*stops_without_target_fn)(void* ctx) = nullptr;
    void (*on_starting_attack_fn)(void* ctx) = nullptr;
    void (*turn_toward_fn)(void* ctx, TargetView* reference) = nullptr;
    bool (*in_dash_range_fn)(void* ctx, TargetView* reference) = nullptr;
    void (*start_dash_fn)(void* ctx, int32_t x, int32_t y, int32_t radius) = nullptr;

    TargetingOutcome outcome{};
    bool selection_done = false;
    TargetView* selection_result = nullptr;

    void begin_tick() noexcept;
    void register_tower(TargetView* tower) noexcept;
    void clear_default_targets() noexcept;
    void unregister(const CombatEntityView* entity) noexcept;

    TargetView* run_selection() noexcept;
    bool validate(const TargetView* candidate, int32_t mode) const noexcept;
    TargetView* default_target() noexcept;
    TargetView* multi_target(int32_t index, bool unique);

    SelectionQueries as_selection_queries() noexcept;
    MultiTargetLookup::Queries as_multi_target_queries() noexcept;
    TargetingQueries as_targeting_queries() noexcept;
};

// ============================================================================
// Part 3: Battle Target Locks & Combat Gate
// ============================================================================

// Mirrors battle/TargetLocks.java (zero-allocation POD)
struct TargetLocks {
    static constexpr int32_t CHANNELS = 2;
    static constexpr int32_t NO_TIMEOUT = -1;
    static constexpr int32_t STEP_MS = 50;
    static constexpr int32_t MAX_REQUESTS_PER_CHANNEL = 32;
    static constexpr int32_t MAX_HELD_LOCKS = 32;
    static constexpr int32_t MAX_RELEASES = 32;

    struct Request {
        int32_t owner = 0;
        int32_t target = 0;
        int32_t priority = 0;
        int32_t flags = 0;
        int32_t timeout = NO_TIMEOUT;
    };

    struct Lock {
        int32_t target = 0;
        int32_t owner = 0;
        int32_t channel = 0;
        int32_t flags = 0;
        int32_t timeout = NO_TIMEOUT;
    };

    struct Release {
        int32_t target = 0;
        int32_t owner = 0;
        int32_t channel = 0;
    };

    Request requests[CHANNELS][MAX_REQUESTS_PER_CHANNEL] = {};
    int32_t request_count[CHANNELS] = {0, 0};
    Lock held[MAX_HELD_LOCKS] = {};
    int32_t held_count = 0;
    Release releases[MAX_RELEASES] = {};
    int32_t release_count = 0;

    bool request(
        int32_t owner, int32_t target, int32_t channel,
        int32_t priority, int32_t flags, int32_t timeout = NO_TIMEOUT) noexcept;

    bool claim(int32_t owner, int32_t target, int32_t channel) const noexcept;
    bool held_by_other(int32_t owner, int32_t target, int32_t channel) const noexcept;
    void release(int32_t owner, int32_t target, int32_t channel) noexcept;

    using AliveFn = bool (*)(void* ctx, int32_t id);
    void pre_pass(AliveFn alive_fn, void* ctx) noexcept;
    void post_pass() noexcept;

    void clear() noexcept {
        request_count[0] = 0;
        request_count[1] = 0;
        held_count = 0;
        release_count = 0;
    }
};

// Mirrors battle/unit/CombatGate.java
struct CombatGate {
    static constexpr int32_t HIT_SPEED_STEP_MS = 50;

    static bool targeting_on(
        CombatEntityView& view,
        TargetingState& targeting,
        bool targeting_on_now,
        bool alive,
        int32_t hit_speed,
        bool row_has_hit_points,
        void (*route_preparer)(void* ctx),
        void* route_preparer_ctx,
        void (*resume)(void* ctx),
        void* resume_ctx,
        bool keep_current_target) noexcept;
};

// ============================================================================
// POD / Trivially Copyable Invariants (guarantees zero-alloc memcpy fork)
// ============================================================================
static_assert(std::is_trivially_copyable_v<CombatEntityFlags>);
static_assert(std::is_trivially_copyable_v<CombatEntityView>);
static_assert(std::is_trivially_copyable_v<MovementView>);
static_assert(std::is_trivially_copyable_v<RarityTable>);
static_assert(std::is_trivially_copyable_v<ScalingGlobals>);
static_assert(std::is_trivially_copyable_v<HitPoints>);
static_assert(std::is_trivially_copyable_v<DamageResult>);
static_assert(std::is_trivially_copyable_v<DamageQueries>);
static_assert(std::is_trivially_copyable_v<AreaDamageSpec>);
static_assert(std::is_trivially_copyable_v<AreaDamageChain>);
static_assert(std::is_trivially_copyable_v<AreaDamageOutcome>);
static_assert(std::is_trivially_copyable_v<AreaDamageQueries>);
static_assert(std::is_trivially_copyable_v<AttackSequenceEntry>);
static_assert(std::is_trivially_copyable_v<TargetingConfig>);
static_assert(std::is_trivially_copyable_v<TargetingGlobals>);
static_assert(std::is_trivially_copyable_v<TargetView>);
static_assert(std::is_trivially_copyable_v<TargetingState>);
static_assert(std::is_trivially_copyable_v<TargetingOutcome>);
static_assert(std::is_trivially_copyable_v<ValidatorQueries>);
static_assert(std::is_trivially_copyable_v<DefaultSelectionQueries>);
static_assert(std::is_trivially_copyable_v<SelectionQueries>);
static_assert(std::is_trivially_copyable_v<MultiTargetLookup::Queries>);
static_assert(std::is_trivially_copyable_v<HitQueries>);
static_assert(std::is_trivially_copyable_v<TargetingQueries>);
static_assert(std::is_trivially_copyable_v<SelectionChain>);
static_assert(std::is_trivially_copyable_v<TargetLocks>);

} // namespace crsim
