// Ported from crforge core/src/main/java/org/crforge/core/battle/projectile/{CaptureHost,CaptureRun,ExecutionerRun,ProjectileAmounts,ProjectileBinding,ProjectileChain,ProjectileData,ProjectileEntity,ProjectileFlight,ProjectileGroup,ProjectileLauncher,RollingRun}.java
// and core/src/main/java/org/crforge/core/battle/unit/{AreaDamageType,AreaEffectBinding,AreaEffectData,AreaEffectEntity,ProjectileDeflection,BattleWorld}.java
// @ c82e2d0f (https://github.com/voonhous/crforge)
#pragma once

#include "crsim/core_types.hpp"
#include "crsim/data_tables.hpp"
#include "crsim/combat_target.hpp"
#include "crsim/pathfinding_grid.hpp"
#include "crsim/pathfinding_move.hpp"
#include "crsim/expr_filter.hpp"

#include <cstdint>
#include <cstring>
#include <optional>
#include <string_view>
#include <type_traits>

namespace crsim {

// ============================================================================
// Constants (exact crforge values)
// ============================================================================
inline constexpr int32_t KIND_AREA_EFFECT = 3;
inline constexpr int32_t KIND_PROJECTILE  = 4;
inline constexpr int32_t KIND_CHARACTER   = 5;
inline constexpr int32_t IDS_PER_KIND     = 1000000;

inline constexpr int32_t PROJ_UNMODELLED_CAST_ID = INT32_MIN_VAL;
inline constexpr int32_t PROJ_STEP_MS            = 50;
inline constexpr int32_t PROJ_HOP_DELAY_MS       = 150;
inline constexpr int32_t PROJ_PERCENT            = 100;

inline constexpr int32_t HOOK_PULL_SPEED_FLOOR   = 60;
inline constexpr int32_t MIN_HOOK_SPEED_FLOOR    = 30;
inline constexpr int32_t AREA_EFFECT_BUFF_LIMIT  = 0x10000;
inline constexpr int32_t THROWN_DEFAULT_RADIUS   = 1400;
inline constexpr int32_t CREATION_INSET          = 250;

inline constexpr int32_t CAPTURE_CHANNEL         = 0;
inline constexpr int32_t CAPTURE_BUFF_MS         = 99999;
inline constexpr int32_t CAPTURE_DEFAULT_HEIGHT_MOD = -15000;

inline constexpr int32_t ROLL_WALK_BACK          = 100;
inline constexpr int32_t ROLL_BLOCKING_CELL      = TileMap::NOT_PLACEABLE_BIT;

inline constexpr int32_t MAX_ENTITY_VARS         = 16;
inline constexpr int32_t MAX_GROUP_MEMBERS       = 32;
inline constexpr int32_t MAX_DEFLECTORS          = 32;
inline constexpr int32_t MAX_SPAWN_ORDER         = 64;
inline constexpr int32_t MAX_CAPTURE_SLOTS       = 32;
inline constexpr int32_t MAX_CAPTURE_LENGTHS     = 64;

// Action expression special IDs (matching BattleExpressionEnvironment / AreaEffectBinding / ProjectileBinding)
inline constexpr int32_t PROJ_EXPR_VARIABLE_BASE = 20000;
inline constexpr int32_t AREA_EXPR_AS_INT_ID     = 10000;
inline constexpr int32_t AREA_EXPR_SELF_ID       = 10001;
inline constexpr int32_t AREA_EXPR_VARIABLE_BASE = 20000;
inline constexpr int32_t AREA_EXPR_AS_INT_NO_DEFAULT = -1;

// ============================================================================
// Pure Integer Helpers
// ============================================================================
inline constexpr int32_t shift_toward_zero_1024(int32_t value) noexcept {
    return wrap_add(value, value < 0 ? 1023 : 0) >> 10;
}

inline constexpr int32_t half_toward_zero(int32_t value) noexcept {
    return wrap_add(value, value < 0 ? 1 : 0) >> 1;
}

inline constexpr int32_t area_y_direction(int32_t side) noexcept {
    return (side & 1) == 0 ? 1 : -1;
}

inline constexpr int32_t arena_inset(int32_t value, int32_t cells) noexcept {
    int32_t hi = wrap_sub(wrap_mul(cells, TileMap::CELL_UNITS), CREATION_INSET);
    int32_t lo = value > CREATION_INSET ? value : CREATION_INSET;
    return lo < hi ? lo : hi;
}

inline constexpr int32_t length_squared_guarded(int32_t x, int32_t y) noexcept {
    if (x < -GUARD_LIMIT || x > GUARD_LIMIT || y < -GUARD_LIMIT || y > GUARD_LIMIT) {
        return INT32_MAX_VAL;
    }
    int64_t sum = static_cast<int64_t>(x) * static_cast<int64_t>(x)
                + static_cast<int64_t>(y) * static_cast<int64_t>(y);
    return sum > INT32_MAX_VAL ? INT32_MAX_VAL : static_cast<int32_t>(sum);
}

inline const RarityTable& rarity_table_for_id(int32_t rarity_id) noexcept {
    switch (rarity_id) {
        case RARITY_COMMON:       return RarityTable::COMMON;
        case RARITY_RARE:         return RarityTable::RARE;
        case RARITY_EPIC:         return RarityTable::EPIC;
        case RARITY_LEGENDARY:    return RarityTable::LEGENDARY;
        case RARITY_CHAMPION:     return RarityTable::CHAMPION;
        case RARITY_EXPERIMENTAL: return RarityTable::EXPERIMENTAL;
        default:                  return RarityTable::COMMON;
    }
}

inline constexpr ScalingMode scaling_mode_from_table(int32_t mode) noexcept {
    switch (mode) {
        case SCALING_NONE:            return ScalingMode::NONE;
        case SCALING_CARD_DAMAGE:     return ScalingMode::CARD_DAMAGE;
        case SCALING_CARD_HITPOINTS:  return ScalingMode::CARD_HITPOINTS;
        case SCALING_KING_DAMAGE:     return ScalingMode::KING_DAMAGE;
        case SCALING_KING_HITPOINTS:  return ScalingMode::KING_HITPOINTS;
        case SCALING_TOWER_DAMAGE:    return ScalingMode::TOWER_DAMAGE;
        case SCALING_TOWER_HITPOINTS: return ScalingMode::TOWER_HITPOINTS;
        default:                      return ScalingMode::CARD_DAMAGE;
    }
}

// Ported from ProjectileData.java#buffTime @ c82e2d0f
inline constexpr int32_t projectile_buff_time(const ProjectileRow& row, int32_t packed_level) noexcept {
    return wrap_add(
        wrap_mul(row.buff_time_increase_per_level, PackedLevel::steps(packed_level)),
        row.buff_time_ms);
}

// Ported from ProjectileEntity.java#battleColumns @ c82e2d0f
bool projectile_battle_columns_equal(const ProjectileRow& a, const ProjectileRow& b) noexcept;

// Ported from AreaEffectEntity.java#chainsOnlyHits @ c82e2d0f
inline constexpr bool area_chains_only_hits(const AreaEffectRow& row) noexcept {
    return row.spawn_character_unit_id == INVALID_ROW_INDEX
        && row.projectile_id == INVALID_ROW_INDEX
        && row.on_starting_action_id == INVALID_ROW_INDEX
        && row.on_hit_action_id == INVALID_ROW_INDEX
        && row.on_hit_self_action_id == INVALID_ROW_INDEX
        && row.on_life_time_end_action_id == INVALID_ROW_INDEX
        && row.spawn_area_effect_id == INVALID_ROW_INDEX;
}

// Ported from BuffComponent.java#damagePerSecond @ c82e2d0f
int32_t buff_damage_per_second(
    const BuffRow& buff, int32_t packed_level, const ScalingGlobals& globals = ScalingGlobals::standard()) noexcept;

// ============================================================================
// Fixed-Capacity POD Containers (Zero Heap Allocation)
// ============================================================================
template <int32_t Cap>
struct FixedIdList {
    int32_t items[Cap] = {};
    int32_t count = 0;

    constexpr bool empty() const noexcept { return count == 0; }
    constexpr int32_t size() const noexcept { return count; }
    constexpr void clear() noexcept { count = 0; }

    constexpr int32_t index_of(int32_t id) const noexcept {
        for (int32_t i = 0; i < count; ++i) {
            if (items[i] == id) return i;
        }
        return -1;
    }

    constexpr bool contains(int32_t id) const noexcept {
        return index_of(id) >= 0;
    }

    constexpr bool add(int32_t id) noexcept {
        if (count >= Cap) return false;
        items[count++] = id;
        return true;
    }

    constexpr bool add_unique(int32_t id) noexcept {
        if (contains(id)) return false;
        return add(id);
    }

    constexpr bool remove_at(int32_t idx) noexcept {
        if (idx < 0 || idx >= count) return false;
        for (int32_t i = idx; i + 1 < count; ++i) {
            items[i] = items[i + 1];
        }
        --count;
        return true;
    }

    constexpr bool remove_value(int32_t id) noexcept {
        int32_t idx = index_of(id);
        return idx >= 0 ? remove_at(idx) : false;
    }
};

struct EntityVarMap {
    int32_t keys[MAX_ENTITY_VARS] = {};
    int32_t values[MAX_ENTITY_VARS] = {};
    int32_t count = 0;

    constexpr void clear() noexcept { count = 0; }

    constexpr int32_t get(int32_t key, int32_t default_val) const noexcept {
        for (int32_t i = 0; i < count; ++i) {
            if (keys[i] == key) return values[i];
        }
        return default_val;
    }

    constexpr bool set(int32_t key, int32_t value) noexcept {
        for (int32_t i = 0; i < count; ++i) {
            if (keys[i] == key) {
                values[i] = value;
                return true;
            }
        }
        if (count >= MAX_ENTITY_VARS) return false;
        keys[count] = key;
        values[count] = value;
        ++count;
        return true;
    }
};
static_assert(std::is_trivially_copyable_v<EntityVarMap>);

// ============================================================================
// Shared Compact POD Pools (Zero Heap Allocation, Lazy Slot Allocation)
// ============================================================================
struct EntityIdListPool {
    static constexpr int32_t MAX_SLOTS = 24;
    static constexpr int32_t LIST_CAP = 48;

    int32_t items[MAX_SLOTS][LIST_CAP] = {};
    int16_t counts[MAX_SLOTS] = {};
    uint8_t used[MAX_SLOTS] = {};
    int16_t active_count = 0;
    int16_t high_water = 0;

    void clear() noexcept {
        if (high_water > 0) {
            std::memset(used, 0, static_cast<size_t>(high_water));
            std::memset(counts, 0, sizeof(int16_t) * static_cast<size_t>(high_water));
        }
        active_count = 0;
        high_water = 0;
    }

    int16_t alloc() noexcept {
        for (int16_t i = 0; i < MAX_SLOTS; ++i) {
            if (!used[i]) {
                used[i] = 1;
                counts[i] = 0;
                ++active_count;
                if (i + 1 > high_water) high_water = static_cast<int16_t>(i + 1);
                return i;
            }
        }
        return -1;
    }

    void release(int16_t& idx) noexcept {
        if (idx >= 0 && idx < MAX_SLOTS && used[idx]) {
            used[idx] = 0;
            counts[idx] = 0;
            --active_count;
        }
        idx = -1;
    }

    void clear_list(int16_t idx) noexcept {
        if (idx >= 0 && idx < MAX_SLOTS) {
            counts[idx] = 0;
        }
    }

    int32_t size(int16_t idx) const noexcept {
        return (idx >= 0 && idx < MAX_SLOTS) ? static_cast<int32_t>(counts[idx]) : 0;
    }

    const int32_t* data(int16_t idx) const noexcept {
        return (idx >= 0 && idx < MAX_SLOTS) ? items[idx] : nullptr;
    }

    bool contains(int16_t idx, int32_t id) const noexcept {
        if (idx < 0 || idx >= MAX_SLOTS) return false;
        const int32_t n = counts[idx];
        const int32_t* arr = items[idx];
        for (int32_t i = 0; i < n; ++i) {
            if (arr[i] == id) return true;
        }
        return false;
    }

    bool add(int16_t& idx, int32_t id) noexcept {
        if (idx < 0) {
            idx = alloc();
            if (idx < 0) return false;
        }
        if (counts[idx] >= LIST_CAP) return false;
        items[idx][counts[idx]++] = id;
        return true;
    }

    bool add_unique(int16_t& idx, int32_t id) noexcept {
        if (contains(idx, id)) return false;
        return add(idx, id);
    }
};
static_assert(std::is_trivially_copyable_v<EntityIdListPool>);

struct EntityVarPool {
    static constexpr int32_t MAX_SLOTS = 24;

    EntityVarMap maps[MAX_SLOTS] = {};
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

    int32_t get(int16_t idx, int32_t key, int32_t default_val) const noexcept {
        if (idx < 0 || idx >= MAX_SLOTS || !used[idx]) return default_val;
        return maps[idx].get(key, default_val);
    }

    bool set(int16_t& idx, int32_t key, int32_t value) noexcept {
        if (idx < 0) {
            for (int16_t i = 0; i < MAX_SLOTS; ++i) {
                if (!used[i]) {
                    used[i] = 1;
                    maps[i].clear();
                    ++active_count;
                    if (i + 1 > high_water) high_water = static_cast<int16_t>(i + 1);
                    idx = i;
                    break;
                }
            }
            if (idx < 0) return false;
        }
        return maps[idx].set(key, value);
    }

    void release(int16_t& idx) noexcept {
        if (idx >= 0 && idx < MAX_SLOTS && used[idx]) {
            used[idx] = 0;
            maps[idx].clear();
            --active_count;
        }
        idx = -1;
    }
};
static_assert(std::is_trivially_copyable_v<EntityVarPool>);

struct SpawnOrderPool {
    static constexpr int32_t MAX_SLOTS = 8;

    uint8_t orders[MAX_SLOTS][MAX_SPAWN_ORDER] = {};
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
                ++active_count;
                if (i + 1 > high_water) high_water = static_cast<int16_t>(i + 1);
                return i;
            }
        }
        return -1;
    }

    void release(int16_t& idx) noexcept {
        if (idx >= 0 && idx < MAX_SLOTS && used[idx]) {
            used[idx] = 0;
            --active_count;
        }
        idx = -1;
    }
};
static_assert(std::is_trivially_copyable_v<SpawnOrderPool>);

// ============================================================================
// ProjectileChainState & ProjectileGroupState (POD)
// Ported from ProjectileChain.java & ProjectileGroup.java @ c82e2d0f
// ============================================================================
struct ProjectileChainState {
    int32_t x = 0;
    int32_t y = 0;
    int32_t radius = 0;
    bool ring_points = false;
    bool active = false;
    int16_t hit_ids_idx = -1;

    constexpr void init(int32_t cx, int32_t cy, int32_t r) noexcept {
        x = cx;
        y = cy;
        radius = r;
        ring_points = false;
        active = true;
        hit_ids_idx = -1;
    }

    constexpr void mark_ring_points() noexcept { ring_points = true; }
};
static_assert(std::is_trivially_copyable_v<ProjectileChainState>);

struct ProjectileGroupState {
    FixedIdList<MAX_GROUP_MEMBERS> members{};
    bool deflects_as_one = false;
    bool active = false;
    int16_t doomed_idx = -1;

    constexpr void init() noexcept {
        members.clear();
        deflects_as_one = false;
        active = true;
        doomed_idx = -1;
    }

    constexpr void join(int32_t projectile_id) noexcept { members.add(projectile_id); }
    constexpr void leave(int32_t projectile_id) noexcept { members.remove_value(projectile_id); }
    constexpr int32_t first() const noexcept { return members.empty() ? INVALID_ENTITY_ID : members.items[0]; }
    constexpr void deflect_as_one() noexcept { deflects_as_one = true; }
    void doom(EntityIdListPool& pool, int32_t id) noexcept { pool.add_unique(doomed_idx, id); }
    bool dooms(const EntityIdListPool& pool, int32_t id) const noexcept { return pool.contains(doomed_idx, id); }
};
static_assert(std::is_trivially_copyable_v<ProjectileGroupState>);

// ============================================================================
// ProjectileAmounts
// Ported from ProjectileAmounts.java @ c82e2d0f
// ============================================================================
struct ProjectileAmounts {
    static int32_t damage(
        const ScalingGlobals& globals,
        const ProjectileRow& row,
        int32_t packed_level,
        const RarityTable* rarity_override = nullptr);

    static int32_t tower_damage(
        const ScalingGlobals& globals,
        const ProjectileRow& row,
        int32_t packed_level,
        const RarityTable* rarity_override = nullptr);
};

// ============================================================================
// ProjectileState (POD)
// Ported from ProjectileEntity.java @ c82e2d0f
// ============================================================================
struct ProjectileState {
    int32_t id = INVALID_ENTITY_ID;
    int32_t kind = KIND_PROJECTILE;
    int32_t row_index = INVALID_ROW_INDEX;
    int32_t side = 0;
    int32_t deflections = 0;

    int32_t group_pool_idx = -1;
    int32_t chain_pool_idx = -1;

    int32_t owner_id = INVALID_ENTITY_ID;
    int32_t owner_id_kept = INVALID_ENTITY_ID;
    int32_t root_id = INVALID_ENTITY_ID;
    int32_t area_launcher_id = INVALID_ENTITY_ID;
    int32_t target_id = INVALID_ENTITY_ID;
    int32_t area_target_id = INVALID_ENTITY_ID;
    int32_t homing_target_id = INVALID_ENTITY_ID;
    int32_t homing_time_ms = 0;

    int32_t x = 0;
    int32_t y = 0;
    int32_t z = 0;
    int32_t start_x = 0;
    int32_t start_y = 0;
    int32_t start_z = 0;
    int32_t aim_x = 0;
    int32_t aim_y = 0;
    int32_t aim_z = 0;

    int32_t packed_level = 0;
    int32_t facing = 0;
    int32_t delay_ms = 0;
    int32_t speed_override = 0;
    int32_t chained_hits = 0;
    int32_t spawn_chain = 0;
    int32_t group_id = 0;

    int32_t ring_x = 0;
    int32_t ring_y = 0;

    int32_t pingpong_time_ms = 0;
    int32_t pingpong_distance = 0;
    int32_t pingpong_step_ms = 0;

    int32_t deploy_index = -1;
    int32_t cast_id = PROJ_UNMODELLED_CAST_ID;

    bool released = false;
    bool hooked = false;
    bool first_visit = true;
    bool spawned_by_impact = false;
    bool is_clone = false;
    bool pending_registered = false;
    bool has_action_holder = false;
    uint8_t pad = 0;

    int16_t hit_ids_idx = -1;
    int16_t var_pool_idx = -1;

    constexpr void init(int32_t proj_row_index, int32_t proj_side) noexcept {
        *this = ProjectileState{};
        kind = KIND_PROJECTILE;
        row_index = proj_row_index;
        side = proj_side;
        first_visit = true;
        deploy_index = -1;
        cast_id = PROJ_UNMODELLED_CAST_ID;
    }

    constexpr int32_t level() const noexcept { return PackedLevel::level(packed_level); }
    constexpr bool is_removable() const noexcept { return released; }
    constexpr bool is_grouped() const noexcept { return group_pool_idx >= 0; }

    constexpr void move_to(int32_t nx, int32_t ny, int32_t nz) noexcept {
        x = nx; y = ny; z = nz;
    }
    constexpr void set_aim(int32_t ax, int32_t ay, int32_t az) noexcept {
        aim_x = ax; aim_y = ay; aim_z = az;
    }
    constexpr void set_start(int32_t sx, int32_t sy) noexcept {
        start_x = sx; start_y = sy;
    }
    constexpr void hook() noexcept { hooked = true; }
    constexpr void drop_target() noexcept { target_id = INVALID_ENTITY_ID; }
    constexpr void forget_homing_target() noexcept {
        homing_target_id = INVALID_ENTITY_ID;
        homing_time_ms = 0;
    }
    constexpr bool take_first_visit() noexcept {
        bool f = first_visit;
        first_visit = false;
        return f;
    }
    constexpr void step_delay() noexcept {
        delay_ms = (delay_ms > PROJ_STEP_MS ? delay_ms : PROJ_STEP_MS) - PROJ_STEP_MS;
    }
    constexpr void mark_clone() noexcept { is_clone = true; }
    constexpr void override_speed(int32_t speed) noexcept { speed_override = speed; }

    void aim(const ProjectileRow& row, int32_t origin_x, int32_t origin_y, int32_t hx, int32_t hy) noexcept;

    int32_t undeflected_damage(
        const GameTables& tables, const ScalingGlobals& globals = ScalingGlobals::standard()) const;
    int32_t undeflected_tower_damage(
        const GameTables& tables, const ScalingGlobals& globals = ScalingGlobals::standard()) const;
    int32_t damage(
        const GameTables& tables, const ScalingGlobals& globals = ScalingGlobals::standard()) const;
    int32_t tower_damage(
        const GameTables& tables, const ScalingGlobals& globals = ScalingGlobals::standard()) const;

    // Swaps row_index if all battle columns match (except name & on_starting_action_id); throws std::logic_error otherwise.
    void change_projectile_data(const GameTables& tables, int32_t next_row_index);

    // Constructs lightweight CombatEntityView & TargetingState representing this projectile as area owner / asker.
    void make_area_owner(
        const CombatEntityFlags* flag_bits,
        CombatEntityView& out_view,
        TargetingState& out_owner) const noexcept;

    // Handles entity removal notification (exact match to ProjectileEntity#entityRemoved).
    void entity_removed(
        int32_t removed_id,
        int32_t removed_kind,
        int32_t removed_x,
        int32_t removed_y,
        int32_t removed_z,
        const ProjectileRow& row,
        ProjectileGroupState* group_ptr) noexcept;
};
static_assert(std::is_trivially_copyable_v<ProjectileState>);

// ============================================================================
// AreaEffectState (POD)
// Ported from AreaEffectEntity.java & AreaDamageType.java @ c82e2d0f
// ============================================================================
struct AreaEffectState {
    int32_t id = INVALID_ENTITY_ID;
    int32_t kind = KIND_AREA_EFFECT;
    int32_t row_index = INVALID_ROW_INDEX;
    int32_t side = 0;
    int32_t x = 0;
    int32_t y = 0;
    int32_t packed_level = 0;

    int32_t countdown = 0;
    int32_t lifetime_override = -1;

    int32_t parent_id = INVALID_ENTITY_ID;
    int32_t follow_id = INVALID_ENTITY_ID;
    int32_t follow_offset_x = 0;
    int32_t follow_offset_y = 0;

    int32_t cast_id = PROJ_UNMODELLED_CAST_ID;

    bool chained = false;
    bool is_clone = false;
    bool has_spawn_order = false;
    uint8_t pad = 0;

    int16_t spawn_order_count = 0;
    int16_t spawn_order_idx = -1;
    int16_t reached_idx = -1;
    int16_t struck_idx = -1;
    int16_t var_pool_idx = -1;
    int16_t pad_pool = 0;

    void init(
        const GameTables& tables,
        int32_t area_row_index,
        int32_t area_side,
        int32_t px,
        int32_t py,
        int32_t level_packed,
        int32_t parent_entity_id = INVALID_ENTITY_ID,
        int32_t follow_entity_id = INVALID_ENTITY_ID) noexcept;

    constexpr int32_t lifetime(const AreaEffectRow& row) const noexcept {
        return lifetime_override >= 0 ? lifetime_override : row.life_duration_ms;
    }

    constexpr int32_t age(const AreaEffectRow& row) const noexcept {
        return wrap_sub(lifetime(row), countdown);
    }

    constexpr int32_t radius_now(const AreaEffectRow& row) const noexcept {
        int32_t life = lifetime(row);
        int32_t big = row.max_radius;
        int32_t small = row.radius;
        if (big == 0 || life == 0) {
            return small;
        }
        int32_t t = wrap_sub(big, fixed::div(wrap_mul(countdown, wrap_sub(big, small)), life));
        return t > small ? (t < big ? t : big) : small;
    }

    constexpr int32_t deflect_radius(const AreaEffectRow& row) const noexcept {
        return row.deflects_projectiles != 0 ? radius_now(row) : 0;
    }

    constexpr bool is_removable() const noexcept { return countdown < 0; }
    constexpr void end() noexcept { countdown = -1; }
    constexpr void zero_countdown() noexcept { countdown = 0; }
    constexpr void override_lifetime(int32_t lifetime_ms) noexcept {
        lifetime_override = lifetime_ms;
        countdown = lifetime_ms;
    }
    constexpr void restart_life(const AreaEffectRow& row) noexcept {
        countdown = lifetime(row);
    }
    constexpr void cut_life(int32_t countdown_ms) noexcept { countdown = countdown_ms; }
    constexpr void mark_clone() noexcept { is_clone = true; }
    constexpr void follow_with_offsets(int32_t ox, int32_t oy) noexcept {
        follow_offset_x = ox;
        follow_offset_y = oy;
    }

    bool struck_list_holds(const EntityIdListPool& pool, int32_t entity_id) const noexcept {
        return pool.contains(struck_idx, entity_id);
    }
    bool reached_list_holds(const EntityIdListPool& pool, int32_t entity_id) const noexcept {
        return pool.contains(reached_idx, entity_id);
    }

    static constexpr bool filter_hit_due(const AreaEffectRow& row, int32_t start, int32_t speed) noexcept {
        int32_t step = fixed::div(start, PROJ_STEP_MS);
        int32_t offset = fixed::div(row.hit_speed_offset_ms, PROJ_STEP_MS);
        if (step == offset) {
            return true;
        }
        int32_t every = fixed::div(speed, PROJ_STEP_MS);
        return every >= 1 && wrap_sub(step, offset) > 0 && fixed::mod(wrap_sub(step, offset), every) == 0;
    }

    void make_owner_view(
        const CombatEntityFlags* flag_bits,
        CombatEntityView& out_view,
        TargetingState& out_owner) const noexcept;

    void entity_removed(int32_t removed_id, const AreaEffectRow& row) noexcept;
};
static_assert(std::is_trivially_copyable_v<AreaEffectState>);

// ============================================================================
// ExecutionerRunState, RollingRunState, CaptureRunState (POD)
// Ported from ExecutionerRun.java, RollingRun.java, CaptureRun.java @ c82e2d0f
// ============================================================================
struct ExecutionerRunState {
    int32_t projectile_id = INVALID_ENTITY_ID;
    int32_t packed_level = 0;
    int32_t rarity_id = RARITY_COMMON;
    int32_t last_hit_id = -1;
    int32_t damage = 0;
    int32_t strong_damage = 0;
    int32_t strong_damage_range = 0;
    int32_t first_strong_hit_pushback = 0;
    int32_t strong_hit_action_id = INVALID_ROW_INDEX;
    bool active = false;
    uint8_t pad[3] = {};
};
static_assert(std::is_trivially_copyable_v<ExecutionerRunState>);

struct RollingRunState {
    int32_t projectile_id = INVALID_ENTITY_ID;
    int32_t speed = 0;
    int32_t distance_x = 0;
    int32_t distance_y = 0;
    int32_t radius = 0;
    int32_t target_filter_id = INVALID_ROW_INDEX;
    int32_t buff_on_hit_id = INVALID_ROW_INDEX;
    int32_t buff_time_ms = 0;
    int32_t destination_x = 0;
    int32_t destination_y = 0;
    int32_t seen_deflections = 0;
    int32_t rolled_x = 0;
    int32_t rolled_y = 0;
    bool active = false;
    bool finished = false;
    uint8_t pad[2] = {};
    FixedIdList<MAX_ENTITIES> hit_ids{};
};
static_assert(std::is_trivially_copyable_v<RollingRunState>);

struct CaptureRunColumns {
    int32_t capture_radius = 0;
    int32_t number_of_units_to_capture = 0;
    int32_t capture_priority = 0;
    int32_t capture_drag_time_ms = 0;
    int32_t hide_distance = 0;
    int32_t hit_frequency_ms = 0;
    int32_t damage_per_hit = 0;
    int32_t drag_delay_ms = 0;
    int32_t time_paused_when_grabbing_ms = 0;
    int32_t pull_center_offset_x = 0;
    int32_t pull_center_offset_y = 0;
    int32_t capture_cooldown_ms = 0;
    int32_t height_modifier = CAPTURE_DEFAULT_HEIGHT_MOD;
    int32_t height_modifier_cap = 0;
    int32_t target_filter_id = INVALID_ROW_INDEX;
    int32_t hide_action_id = INVALID_ROW_INDEX;
    int32_t on_first_capture_action_id = INVALID_ROW_INDEX;
    int32_t on_capture_action_id = INVALID_ROW_INDEX;
    int32_t action_on_captured_object_id = INVALID_ROW_INDEX;
    int32_t buff_during_capture_id = INVALID_ROW_INDEX;
};
static_assert(std::is_trivially_copyable_v<CaptureRunColumns>);

struct CaptureRunState {
    int32_t owner_id = INVALID_ENTITY_ID;
    int32_t owner_kind = KIND_PROJECTILE;
    CaptureRunColumns columns{};

    // Separate lengths list: preserves crforge/game quirk where leaving captures remove
    // from captured/times_ms/complete but leave their distance entry behind in lengths.
    int32_t captured[MAX_CAPTURE_SLOTS] = {};
    int32_t times_ms[MAX_CAPTURE_SLOTS] = {};
    int32_t captured_count = 0;

    int32_t lengths[MAX_CAPTURE_LENGTHS] = {};
    int32_t lengths_count = 0;

    FixedIdList<MAX_CAPTURE_SLOTS> complete{};
    FixedIdList<MAX_CAPTURE_SLOTS> claimed{};

    int32_t hit_timer_ms = 0;
    int32_t cooldown_ms = 0;
    bool first_captured = false;
    bool active = false;
    uint8_t pad[2] = {};
};
static_assert(std::is_trivially_copyable_v<CaptureRunState>);

// ============================================================================
// DeflectionIndex (POD)
// Ported from ProjectileDeflection.java @ c82e2d0f
// ============================================================================
struct IndexedDeflector {
    int32_t area_id = INVALID_ENTITY_ID;
    int32_t x_low = 0;
    int32_t x_high = 0;
    int32_t y_low = 0;
    int32_t y_high = 0;
};
static_assert(std::is_trivially_copyable_v<IndexedDeflector>);

struct DeflectionIndex {
    IndexedDeflector entries[MAX_DEFLECTORS] = {};
    int32_t count = 0;
    int32_t bucket_width = 18;
    int32_t bucket_height = 32;

    constexpr void clear() noexcept { count = 0; }

    void index_deflectors(
        const GameTables& tables,
        const AreaEffectState* const* live_areas,
        int32_t live_area_count,
        int32_t spatial_bucket_width,
        int32_t spatial_bucket_height) noexcept;

    int32_t listed_deflectors(
        const GameTables& tables,
        AreaEffectState* (*get_area_fn)(void* ctx, int32_t area_id),
        void* ctx,
        int32_t x,
        int32_t y,
        int32_t radius,
        int32_t half_height,
        AreaEffectState** out_buf,
        int32_t max_out) const noexcept;

    int32_t listed_deflector_points(
        const GameTables& tables,
        AreaEffectState* (*get_area_fn)(void* ctx, int32_t area_id),
        void* ctx,
        int32_t x,
        int32_t y,
        int32_t radius,
        Vec2i* out_points,
        int32_t max_out) const noexcept;
};
static_assert(std::is_trivially_copyable_v<DeflectionIndex>);

// ============================================================================
// Host Callback Interfaces (Zero std::function, Plain C Function Pointers, POD)
// ============================================================================
struct ProjectileHostOps {
    void* ctx = nullptr;
    const GameTables* tables = nullptr;
    ScalingGlobals scaling_globals = ScalingGlobals::standard();
    BattleRandom* random = nullptr;
    const TileMap* tile_map = nullptr;
    const CellGrid* cell_grid = nullptr;
    const CombatEntityFlags* combat_flag_bits = nullptr;
    DeflectionIndex* deflection_index = nullptr;
    EntityIdListPool* id_list_pool = nullptr;
    ValidatorQueries validator_queries = ValidatorQueries::standard_1v1();
    bool client_17 = true;

    // Entity lookup & status
    bool (*get_entity_info_fn)(
        void* ctx, int32_t entity_id,
        CombatEntityView* out_view,
        int32_t* out_unit_row_index,
        int32_t* out_packed_level,
        int32_t* out_cast_id) = nullptr;
    TargetView* (*get_target_view_fn)(void* ctx, int32_t entity_id) = nullptr;
    HitPoints* (*get_hit_points_fn)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*get_unit_speed_fn)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*get_rider_parent_fn)(void* ctx, int32_t entity_id) = nullptr;
    bool (*is_passed_by_area_collection_fn)(void* ctx, int32_t entity_id) = nullptr;
    bool (*is_untouchable_fn)(void* ctx, int32_t entity_id, bool include_after_dash) = nullptr;
    bool (*is_passed_by_hidden_fn)(void* ctx, int32_t entity_id, bool affects_hidden) = nullptr;

    // Pool lookup & allocation
    ProjectileState* (*get_projectile_fn)(void* ctx, int32_t proj_id) = nullptr;
    ProjectileState* (*alloc_projectile_fn)(void* ctx, int32_t row_index, int32_t side) = nullptr;
    ProjectileGroupState* (*get_group_fn)(void* ctx, int32_t pool_idx) = nullptr;
    int32_t (*alloc_group_fn)(void* ctx) = nullptr;
    ProjectileChainState* (*get_chain_fn)(void* ctx, int32_t pool_idx) = nullptr;
    int32_t (*alloc_chain_fn)(void* ctx, int32_t x, int32_t y, int32_t radius) = nullptr;
    AreaEffectState* (*get_area_effect_fn)(void* ctx, int32_t area_id) = nullptr;
    int32_t (*next_hit_id_fn)(void* ctx) = nullptr;
    int32_t (*next_projectile_group_id_fn)(void* ctx) = nullptr;
    void (*register_projectile_fn)(void* ctx, ProjectileState& p, int32_t spawner_proj_id) = nullptr;

    // Pending damage, pingpong/hook hold, actions & listeners
    void (*add_pending_damage_fn)(void* ctx, int32_t target_id, int32_t amount, int32_t duration_ms) = nullptr;
    void (*hold_projectile_fn)(
        void* ctx, int32_t launcher_id, int32_t proj_id,
        int32_t resume_delay_ms, int32_t* out_hit_speed_step_ms) = nullptr;
    void (*pingpong_returned_fn)(void* ctx, int32_t launcher_id, int32_t proj_id) = nullptr;
    void (*pingpong_deflected_fn)(void* ctx, int32_t launcher_id, int32_t proj_id) = nullptr;
    void (*schedule_action_on_projectile_fn)(
        void* ctx, int32_t proj_id, int32_t action_id, int32_t cause_entity_id) = nullptr;
    void (*schedule_action_on_entity_fn)(
        void* ctx, int32_t entity_id, int32_t action_id, int32_t cause_entity_id, int32_t delay_override_ms) = nullptr;
    bool (*action_is_take_damage_fn)(void* ctx, int32_t action_id) = nullptr;
    int32_t (*listened_damage_fn)(
        void* ctx, ProjectileState& p, int32_t damage, int32_t hit_id, bool crown_tower, int32_t target_id) = nullptr;
    void (*projectile_registered_notify_fn)(
        void* ctx, int32_t source_id, bool source_is_proj, int32_t spawned_proj_id) = nullptr;

    // Flight / Hook callbacks
    void (*initial_collision_check_fn)(void* ctx, ProjectileState& p) = nullptr;
    void (*target_routing_in_flight_fn)(void* ctx, ProjectileState& p, int32_t target_id) = nullptr;
    bool (*hook_owner_lost_fn)(void* ctx, const ProjectileState& p) = nullptr;
    bool (*hook_target_lost_fn)(void* ctx, const ProjectileState& p) = nullptr;
    bool (*hook_target_held_fn)(void* ctx, const ProjectileState& p) = nullptr;
    bool (*hook_kept_off_fn)(void* ctx, const ProjectileState& p) = nullptr;
    void (*hook_ended_fn)(void* ctx, ProjectileState& p) = nullptr;
    void (*hook_let_go_held_target_fn)(void* ctx, ProjectileState& p) = nullptr;
    void (*hook_request_state_fn)(void* ctx, ProjectileState& p, int32_t entity_id, int32_t state) = nullptr;
    void (*hook_follow_fn)(void* ctx, int32_t follower_id, int32_t proj_id) = nullptr;
    void (*hook_put_down_fn)(void* ctx, ProjectileState& p, int32_t target_id) = nullptr;
    void (*hook_drag_to_fn)(void* ctx, int32_t owner_id, int32_t nx, int32_t ny) = nullptr;

    // Spatial / Entity listing & Damage / Buff / Spawn hooks
    int32_t (*list_present_targets_fn)(void* ctx, TargetView** out_buf, int32_t max_out) = nullptr;
    int32_t (*list_live_deflectors_fn)(void* ctx, AreaEffectState** out_buf, int32_t max_out) = nullptr;
    int32_t (*list_live_crown_towers_fn)(void* ctx, int32_t* out_ids, int32_t max_out) = nullptr;
    int32_t (*spatial_query_body_fn)(
        void* ctx, int32_t x, int32_t y, int32_t radius, int32_t half_height,
        int32_t* out_ids, int32_t max_out) = nullptr;
    int32_t (*segment_query_fn)(
        void* ctx, int32_t team, int32_t owner_unit_row_index,
        int32_t x0, int32_t y0, int32_t x1, int32_t y1,
        int32_t radius, int32_t filter_id, int32_t* out_ids, int32_t max_out) = nullptr;
    bool (*travelling_hit_fn)(
        void* ctx, ProjectileState& p, int32_t target_id,
        int32_t from_x, int32_t from_y, int32_t hit_id) = nullptr;
    void (*deal_projectile_hit_fn)(
        void* ctx, ProjectileState& p, int32_t target_id,
        int32_t dealt, int32_t hit_id, int32_t dir_x, int32_t dir_y) = nullptr;
    DamageResult (*deal_projectile_area_damage_fn)(
        void* ctx, ProjectileState& p, int32_t target_id,
        int32_t dealt, int32_t hit_id) = nullptr;
    void (*queue_deflected_hit_fn)(
        void* ctx, ProjectileState& p, int32_t parent_id,
        int32_t damage, int32_t hit_id) = nullptr;
    bool (*push_by_area_fn)(
        void* ctx, int32_t target_id, int32_t from_x, int32_t from_y, int32_t distance) = nullptr;
    void (*apply_buff_fn)(
        void* ctx, int32_t target_id, int32_t buff_id, int32_t time_ms,
        int32_t packed_level, int32_t source_id, int32_t source_side, int32_t parent_id) = nullptr;
    void (*impact_spawn_characters_fn)(void* ctx, ProjectileState& p, int32_t px, int32_t py) = nullptr;
    void (*impact_spawn_area_effect_fn)(void* ctx, ProjectileState& p, int32_t px, int32_t py) = nullptr;

    // Launcher & Run-specific hooks
    int32_t (*hand_projectile_fn)(
        void* ctx, int32_t launcher_id, int32_t proj_row_index, int32_t target_id) = nullptr;
    int32_t (*override_projectile_buff_fn)(void* ctx, int32_t launcher_id) = nullptr;
    bool (*launcher_picks_projectile_fn)(void* ctx, int32_t launcher_id) = nullptr;
    void (*on_projectile_launched_by_unit_fn)(void* ctx, int32_t launcher_id, int32_t hx, int32_t hy) = nullptr;
    void (*axe_push_fn)(
        void* ctx, ProjectileState& axe, int32_t target_id,
        int32_t sx, int32_t sy, int32_t distance, int32_t hit_id) = nullptr;
    int32_t (*roll_query_fn)(
        void* ctx, const ProjectileState& p, int32_t radius, int32_t filter_id,
        int32_t* out_ids, int32_t max_out) = nullptr;
    void (*roll_buff_fn)(
        void* ctx, ProjectileState& p, int32_t target_id, int32_t buff_id, int32_t time_ms) = nullptr;

    // Observer notifications (optional, may be nullptr)
    void (*on_projectile_area_damaged_fn)(
        void* ctx, ProjectileState& p, const AreaDamageSpec& area, const AreaDamageOutcome& outcome) = nullptr;
    void (*on_projectile_deflected_fn)(
        void* ctx, AreaEffectState& deflector, ProjectileState& p, int32_t parent_id, int32_t sent_at_id) = nullptr;
    void (*on_projectile_self_deflected_fn)(
        void* ctx, ProjectileState& p, int32_t deflector_id) = nullptr;
};
static_assert(std::is_trivially_copyable_v<ProjectileHostOps>);

struct AreaEffectHostOps {
    void* ctx = nullptr;
    const GameTables* tables = nullptr;
    ScalingGlobals scaling_globals = ScalingGlobals::standard();
    BattleRandom* random = nullptr;
    const TileMap* tile_map = nullptr;
    const CombatEntityFlags* combat_flag_bits = nullptr;
    ProjectileHostOps* projectile_ops = nullptr;
    EntityIdListPool* id_list_pool = nullptr;
    SpawnOrderPool* spawn_order_pool = nullptr;

    bool (*get_follow_pos_fn)(void* ctx, int32_t follow_id, int32_t* out_x, int32_t* out_y) = nullptr;
    int32_t (*list_present_targets_fn)(void* ctx, TargetView** out_buf, int32_t max_out) = nullptr;
    int32_t (*list_live_entities_fn)(void* ctx, int32_t* out_ids, int32_t max_out) = nullptr;
    int32_t (*shape_query_circle_fn)(
        void* ctx, const AreaEffectState& area, int32_t radius, int32_t filter_id,
        int32_t* out_ids, int32_t max_out) = nullptr;
    int32_t (*shape_query_rect_fn)(
        void* ctx, const AreaEffectState& area, int32_t cx, int32_t cy,
        int32_t half_w, int32_t half_h, int32_t filter_id,
        int32_t* out_ids, int32_t max_out) = nullptr;
    int32_t (*index_query_characters_circle_fn)(
        void* ctx, int32_t x, int32_t y, int32_t radius,
        int32_t* out_ids, int32_t max_out) = nullptr;

    TargetView* (*get_target_view_fn)(void* ctx, int32_t entity_id) = nullptr;
    HitPoints* (*get_hit_points_fn)(void* ctx, int32_t entity_id) = nullptr;
    bool (*get_unit_info_fn)(
        void* ctx, int32_t entity_id,
        int32_t* out_unit_row_id,
        bool* out_is_clone,
        bool* out_movement_on,
        bool* out_layer_air,
        bool* out_layer_hovering) = nullptr;
    move::MovementState* (*get_movement_state_fn)(void* ctx, int32_t entity_id) = nullptr;

    bool (*is_hidden_fn)(void* ctx, int32_t entity_id) = nullptr;
    bool (*is_passed_by_fn)(void* ctx, int32_t entity_id, bool affects_hidden) = nullptr;
    bool (*is_untouchable_fn)(void* ctx, int32_t entity_id, bool include_after_dash) = nullptr;

    void (*pushed_by_area_filter_fn)(
        void* ctx, int32_t entity_id, int32_t from_x, int32_t from_y,
        int32_t pushback, bool pushback_all, bool relative_pushback, bool continuous_pushback) = nullptr;
    bool (*pushed_by_area_damage_fn)(
        void* ctx, int32_t entity_id, int32_t from_x, int32_t from_y, int32_t distance) = nullptr;
    void (*pushed_by_circle_shape_fn)(
        void* ctx, int32_t entity_id, int32_t from_x, int32_t from_y, int32_t pushback) = nullptr;

    DamageResult (*deal_area_effect_damage_fn)(
        void* ctx, AreaEffectState& area, int32_t target_id, int32_t amount) = nullptr;
    void (*queue_area_typed_damage_fn)(
        void* ctx, AreaEffectState& area, int32_t target_id, int32_t damage_type_id) = nullptr;
    void (*queue_circle_shape_typed_hit_fn)(
        void* ctx, AreaEffectState& area, int32_t target_id, int32_t damage_type_id, int32_t amount) = nullptr;
    void (*apply_buff_fn)(
        void* ctx, int32_t target_id, int32_t buff_id, int32_t time_ms,
        int32_t packed_level, int32_t source_id, int32_t source_side, int32_t parent_id) = nullptr;

    void (*schedule_action_on_area_fn)(
        void* ctx, AreaEffectState& area, int32_t action_id, int32_t cause_entity_id) = nullptr;
    void (*schedule_action_on_entity_fn)(
        void* ctx, int32_t entity_id, int32_t action_id, int32_t cause_entity_id) = nullptr;
    void (*create_chained_area_effect_fn)(
        void* ctx, AreaEffectState& parent_area, int32_t area_row_id,
        int32_t x, int32_t y, int32_t side, int32_t packed_level) = nullptr;
    void (*area_spawn_unit_fn)(
        void* ctx, AreaEffectState& area, int32_t angle_deg, int32_t radius) = nullptr;
    void (*launch_area_projectile_fn)(
        void* ctx, AreaEffectState& area, int32_t proj_row_id, int32_t target_id,
        int32_t sx, int32_t sy, int32_t sz) = nullptr;
    void (*on_area_effect_damaged_fn)(
        void* ctx, AreaEffectState& area, const AreaDamageSpec& spec, const AreaDamageOutcome& outcome) = nullptr;
};
static_assert(std::is_trivially_copyable_v<AreaEffectHostOps>);

struct CaptureHostOps {
    void* ctx = nullptr;
    TargetLocks* locks = nullptr;

    bool (*get_owner_pos_fn)(void* ctx, int32_t owner_id, int32_t* out_x, int32_t* out_y) = nullptr;
    bool (*claims_fn)(void* ctx, int32_t owner_id) = nullptr;
    bool (*listed_and_alive_fn)(void* ctx, int32_t entity_id) = nullptr;
    bool (*get_unit_pos_fn)(void* ctx, int32_t unit_id, int32_t* out_x, int32_t* out_y) = nullptr;
    bool (*tagged_hidden_fn)(void* ctx, int32_t unit_id) = nullptr;
    int32_t (*query_fn)(
        void* ctx, int32_t owner_id, int32_t radius, int32_t filter_id,
        int32_t* out_ids, int32_t max_out) = nullptr;
    bool (*passes_fn)(void* ctx, int32_t owner_id, int32_t unit_id, int32_t filter_id) = nullptr;
    void (*buff_fn)(void* ctx, int32_t owner_id, int32_t unit_id, int32_t buff_id, int32_t time_ms) = nullptr;
    void (*schedule_on_owner_fn)(void* ctx, int32_t owner_id, int32_t cause_unit_id, int32_t action_id) = nullptr;
    void (*schedule_on_unit_fn)(void* ctx, int32_t unit_id, int32_t owner_id, int32_t action_id) = nullptr;
    void (*has_capture_fn)(void* ctx, int32_t owner_id) = nullptr;
    int32_t (*hit_step_fn)(void* ctx, int32_t owner_id, int32_t step_ms) = nullptr;
    void (*hit_fn)(void* ctx, int32_t owner_id, int32_t unit_id, int32_t damage_per_hit) = nullptr;
    void (*capture_tagged_fn)(void* ctx, int32_t unit_id, bool without_buff) = nullptr;
    void (*capture_faced_fn)(void* ctx, int32_t owner_id, int32_t unit_id, int32_t x, int32_t y) = nullptr;
    void (*capture_put_on_fn)(
        void* ctx, int32_t owner_id, int32_t unit_id, int32_t x, int32_t y,
        int32_t height_modifier, int32_t height_modifier_cap) = nullptr;
    void (*capture_dragged_fn)(
        void* ctx, int32_t owner_id, int32_t unit_id,
        int32_t nx, int32_t ny, int32_t owner_x, int32_t owner_y) = nullptr;
};
static_assert(std::is_trivially_copyable_v<CaptureHostOps>);

// ============================================================================
// Expression Environments (Zero Hot-Path Allocation)
// Ported from ProjectileBinding.java & AreaEffectBinding.java @ c82e2d0f
// ============================================================================
class ProjectileExpressionEnv final : public ExpressionEnvironment {
public:
    ProjectileExpressionEnv(
        const GameTables* tables,
        const ProjectileState* projectile,
        int32_t (*var_start_fn)(void* ctx, int32_t key) = nullptr,
        void* var_ctx = nullptr,
        const EntityVarPool* var_pool = nullptr) noexcept
        : tables_(tables), projectile_(projectile), var_start_fn_(var_start_fn), var_ctx_(var_ctx), var_pool_(var_pool) {}

    std::optional<ExprFunction> resolve(std::string_view name) const override;
    int32_t call(int32_t id, const int32_t* args, int32_t arg_count) override;

private:
    const GameTables* tables_ = nullptr;
    const ProjectileState* projectile_ = nullptr;
    int32_t (*var_start_fn_)(void* ctx, int32_t key) = nullptr;
    void* var_ctx_ = nullptr;
    const EntityVarPool* var_pool_ = nullptr;
};

class AreaEffectExpressionEnv final : public ExpressionEnvironment {
public:
    AreaEffectExpressionEnv(
        const GameTables* tables,
        const AreaEffectState* area,
        const TileMap* tile_map,
        BattleRandom* random,
        bool (*read_context_int_fn)(void* ctx, int32_t key, int32_t* out_val) = nullptr,
        void* context_ctx = nullptr,
        int32_t (*var_start_fn)(void* ctx, int32_t key) = nullptr,
        void* var_ctx = nullptr,
        const EntityVarPool* var_pool = nullptr) noexcept
        : tables_(tables),
          area_(area),
          tile_map_(tile_map),
          random_(random),
          read_context_int_fn_(read_context_int_fn),
          context_ctx_(context_ctx),
          var_start_fn_(var_start_fn),
          var_ctx_(var_ctx),
          var_pool_(var_pool) {}

    std::optional<ExprFunction> resolve(std::string_view name) const override;
    std::optional<int32_t> constant(std::string_view name) const override;
    int32_t call(int32_t id, const int32_t* args, int32_t arg_count) override;

private:
    const GameTables* tables_ = nullptr;
    const AreaEffectState* area_ = nullptr;
    const TileMap* tile_map_ = nullptr;
    BattleRandom* random_ = nullptr;
    bool (*read_context_int_fn_)(void* ctx, int32_t key, int32_t* out_val) = nullptr;
    void* context_ctx_ = nullptr;
    int32_t (*var_start_fn_)(void* ctx, int32_t key) = nullptr;
    void* var_ctx_ = nullptr;
    const EntityVarPool* var_pool_ = nullptr;
};

// ============================================================================
// ProjectileEntityOps
// Ported from ProjectileEntity.java @ c82e2d0f
// ============================================================================
struct ProjectileEntityOps {
    static void place(
        ProjectileState& p,
        const ProjectileHostOps& ops,
        int32_t launcher_id,
        int32_t root_owner_id,
        int32_t target_id,
        int32_t launcher_level,
        int32_t sx, int32_t sy, int32_t sz,
        int32_t hx, int32_t hy,
        int32_t origin_x, int32_t origin_y);

    static void launch(
        ProjectileState& p,
        const ProjectileHostOps& ops,
        int32_t launcher_id,
        int32_t target_id,
        int32_t sx, int32_t sy, int32_t sz,
        int32_t hx, int32_t hy);

    static void launch_from_unit(
        ProjectileState& p,
        const ProjectileHostOps& ops,
        int32_t unit_id,
        int32_t play,
        int32_t sx, int32_t sy, int32_t sz,
        int32_t hx, int32_t hy);

    static void cast(
        ProjectileState& p,
        const ProjectileHostOps& ops,
        int32_t king_id,
        int32_t card_level,
        int32_t sx, int32_t sy, int32_t sz,
        int32_t hx, int32_t hy,
        int32_t delay_ms,
        int32_t play);

    static void cast_mirrored(
        ProjectileState& p,
        const ProjectileHostOps& ops,
        const ProjectileState& source,
        int32_t hx, int32_t hy);

    static void launch_across(
        ProjectileState& p,
        const ProjectileHostOps& ops,
        const ProjectileState& source,
        int32_t sx, int32_t sy,
        int32_t hx, int32_t hy);

    static void launch_from_area(
        ProjectileState& p,
        const ProjectileHostOps& ops,
        const AreaEffectState& area,
        int32_t target_id,
        int32_t sx, int32_t sy, int32_t sz,
        int32_t hx, int32_t hy);

    static void launch_at_signal(
        ProjectileState& p,
        const ProjectileHostOps& ops,
        int32_t launcher_id,
        const AreaEffectState& signal,
        int32_t sx, int32_t sy, int32_t sz);

    static void drop_onto(
        ProjectileState& p,
        const ProjectileHostOps& ops,
        const AreaEffectState& area,
        int32_t sz,
        int32_t speed);

    static void launch_spawned(
        ProjectileState& p,
        const ProjectileHostOps& ops,
        const ProjectileState& parent,
        int32_t hx, int32_t hy);

    static void join_chain(
        ProjectileState& p,
        ProjectileChainState& chain,
        int32_t chain_pool_idx,
        int32_t rx, int32_t ry) noexcept;

    static void join_group(
        ProjectileState& p,
        ProjectileGroupState& group,
        int32_t group_pool_idx) noexcept;

    static void hop(
        ProjectileState& p,
        const ProjectileHostOps& ops,
        int32_t next_target_id);

    static void deflect(
        ProjectileState& p,
        const ProjectileHostOps& ops,
        int32_t deflector_id,
        int32_t source_id);

    static void deflect_at(
        ProjectileState& p,
        const ProjectileHostOps& ops,
        int32_t deflector_id,
        int32_t px, int32_t py);

    static void release(ProjectileState& p, const ProjectileHostOps& ops);
    static void finish_over_deflected(ProjectileState& p, const ProjectileHostOps& ops);
    static void finish_rootless(ProjectileState& p, const ProjectileHostOps& ops);
    static void finish_on_collision(ProjectileState& p, const ProjectileHostOps& ops);

    static void on_registered(ProjectileState& p, const ProjectileHostOps& ops);
    static void register_pending(ProjectileState& p, const ProjectileHostOps& ops);
    static void hand_back_pending(ProjectileState& p, const ProjectileHostOps& ops);
    static int32_t registered_pending_amount(const ProjectileState& p, const ProjectileHostOps& ops);

    // Ported from ProjectileEntity#projectileDeflected @ c82e2d0f
    static void projectile_deflected_action(
        ProjectileState& p,
        const ProjectileHostOps& ops,
        int32_t deflector_id,
        int32_t deflector_side);
};

// ============================================================================
// ProjectileFlight
// Ported from ProjectileFlight.java & BattleWorld.java @ c82e2d0f
// ============================================================================
struct ProjectileFlight {
    static void fly(ProjectileState& p, const ProjectileHostOps& ops);

    static int32_t arc_height(
        const ProjectileState& p,
        const ProjectileHostOps& ops,
        int32_t x, int32_t y) noexcept;

    static void registration_pass(
        ProjectileState& p,
        const ProjectileHostOps& ops,
        int32_t spawner_proj_id = INVALID_ENTITY_ID);

    static void cell_pass(
        ProjectileState& p,
        const ProjectileHostOps& ops,
        int32_t x, int32_t y, int32_t extra);

    static void initial_collision_check(
        ProjectileState& p,
        const ProjectileHostOps& ops);

    static int32_t chain_target(
        const ProjectileState& p,
        const ProjectileHostOps& ops);

    static void impact_projectile(
        const ProjectileState& parent,
        const ProjectileHostOps& ops);

    static void projectile_area_buff(
        ProjectileState& p,
        const ProjectileHostOps& ops,
        int32_t x, int32_t y);

    static void projectile_target_buff(
        ProjectileState& p,
        const ProjectileHostOps& ops,
        int32_t target_id);

    static bool projectile_buff_reaches(
        const ProjectileState& p,
        const ProjectileHostOps& ops,
        const TargetView& target) noexcept;

    // Ported from BattleWorld#castProjectiles @ c82e2d0f (returns first projectile ID or INVALID_ENTITY_ID)
    static int32_t cast_spell_projectiles(
        const ProjectileHostOps& ops,
        const CardRow& card,
        int32_t card_level,
        int32_t side,
        int32_t king_id,
        int32_t king_x,
        int32_t king_y,
        int32_t king_collision_radius,
        int32_t x,
        int32_t y,
        int32_t play,
        int32_t cast_id);

    // Ported from BattleWorld#castMirroredExtraSpell @ c82e2d0f
    static int32_t cast_mirrored_extra_spell(
        const ProjectileHostOps& ops,
        const ProjectileState& source,
        int32_t projectile_row_index);

    // Ported from BattleWorld#shootProjectilesAcross @ c82e2d0f
    static void shoot_projectiles_across(
        const ProjectileHostOps& ops,
        const ProjectileState& source,
        int32_t projectile_row_index,
        int32_t count,
        int32_t distance);
};

// ============================================================================
// ProjectileLauncher
// Ported from ProjectileLauncher.java @ c82e2d0f
// ============================================================================
struct LauncherAttackParams {
    int32_t launcher_id = INVALID_ENTITY_ID;
    int32_t unit_row_index = INVALID_ROW_INDEX;
    int32_t attack_projectile_id = INVALID_ROW_INDEX;
    int32_t custom_first_projectile_id = INVALID_ROW_INDEX;
    int32_t projectile_start_radius = 0;
    int32_t projectile_start_z = 0;
    int32_t launcher_dir_x = 0;
    int32_t launcher_dir_y = 0;
    int32_t sequence_index = -1;
    bool special = false;
};
static_assert(std::is_trivially_copyable_v<LauncherAttackParams>);

struct ProjectileLauncher {
    static void launch(
        const LauncherAttackParams& params,
        TargetingState& targeting,
        int32_t target_id,
        const ProjectileHostOps& ops);

    static void launch_at(
        ProjectileState& projectile,
        int32_t launcher_id,
        int32_t unit_row_index,
        int32_t start_radius,
        int32_t start_z,
        int32_t friend_id,
        const ProjectileHostOps& ops);

    static void launch_thrown(
        ProjectileState& projectile,
        int32_t launcher_id,
        int32_t target_id,
        int32_t sx, int32_t sy, int32_t sz,
        const ProjectileHostOps& ops);

    static void launch_on_death(
        ProjectileState& projectile,
        int32_t dying_id,
        int32_t hx, int32_t hy,
        const ProjectileHostOps& ops);

    static void launch_from_action(
        ProjectileState& projectile,
        int32_t owner_id,
        int32_t target_id,
        int32_t sx, int32_t sy, int32_t sz,
        int32_t hx, int32_t hy,
        const ProjectileHostOps& ops);

    static Vec2i line_offset(
        const CombatEntityView& launcher_view,
        int32_t launcher_dir_x,
        int32_t launcher_dir_y,
        int32_t launcher_range,
        TargetingState& targeting,
        const CombatEntityView* target_view,
        int32_t degrees) noexcept;
};

// ============================================================================
// ProjectileDeflection
// Ported from ProjectileDeflection.java @ c82e2d0f
// ============================================================================
struct ProjectileDeflection {
    static bool arrival_pass(ProjectileState& p, const ProjectileHostOps& ops);

    static bool deflect_pass(
        ProjectileState& p,
        const ProjectileHostOps& ops,
        int32_t x, int32_t y, int32_t z);

    static void roll_deflection_pass(
        ProjectileState& p,
        const ProjectileHostOps& ops);

    static bool touches(
        const AreaEffectState& deflector,
        const AreaEffectRow& deflector_row,
        int32_t x, int32_t y, int32_t z,
        int32_t rx, int32_t ry) noexcept;

    static bool deflect(
        AreaEffectState& deflector,
        ProjectileState& p,
        const ProjectileHostOps& ops);

    static constexpr bool spell_like(const ProjectileRow& row) noexcept {
        int32_t behaviour = row.deflect_behaviour & ~PROJ_CHECK_ONLY_TARGET_POSITION;
        return behaviour == PROJ_USE_SPELLS_TOWER_DAMAGE_MUL
            && row.projectile_radius == 0
            && row.projectile_radius_y == 0;
    }

    static constexpr bool rolling_body(const ProjectileRow& row) noexcept {
        return (row.deflect_behaviour & ~PROJ_USE_SPELLS_TOWER_DAMAGE_MUL) == PROJ_INVERT_DIRECTION
            && row.homing_like()
            && row.pingpong_visual_time_ms < 1
            && row.deflect_radius == 0;
    }

    static constexpr bool piercing_body(const ProjectileRow& row) noexcept {
        return (row.deflect_behaviour & ~PROJ_IGNORE_HEIGHT) == 0
            && row.homing_like()
            && row.pingpong_visual_time_ms < 1
            && row.check_collisions == 0
            && row.projectile_radius_y == 0
            && row.deflect_radius == 0
            && row.min_distance == 0;
    }

    static bool near_owner(
        const AreaEffectState& deflector,
        const ProjectileState& p,
        const ProjectileHostOps& ops) noexcept;

    static int32_t nearest_enemy_crown_tower(
        const AreaEffectState& deflector,
        const ProjectileState& p,
        const ProjectileHostOps& ops) noexcept;
};

// ============================================================================
// AreaEffectOps
// Ported from AreaEffectEntity.java & BattleWorld.java @ c82e2d0f
// ============================================================================
struct AreaEffectOps {
    static void on_registered(AreaEffectState& area, const AreaEffectHostOps& ops);
    static void post_hook(AreaEffectState& area, const AreaEffectHostOps& ops);

    static bool accepts(
        const AreaEffectState& area,
        const AreaEffectRow& row,
        const TargetView& target,
        const AreaEffectHostOps& ops) noexcept;

    static bool buff_reaches(
        const AreaEffectState& area,
        const AreaEffectRow& row,
        const TargetView& target,
        const AreaEffectHostOps& ops) noexcept;

    static bool on_hit_filter(
        const AreaEffectState& area,
        const AreaEffectRow& row,
        const TargetView& target,
        const AreaEffectHostOps& ops) noexcept;

    // Generates shuffled spawn direction indices (exact match to CharacterSpawns#spawnOrder)
    static void build_spawn_order(BattleRandom& rng, int32_t total, int32_t* out_order) noexcept;

    // Area buff target collection with king-tower damaging-buff deduplication (BattleWorld#buffTargets)
    static int32_t collect_buff_targets(
        const AreaEffectHostOps& ops,
        int32_t cx, int32_t cy, int32_t radius,
        const BuffRow& buff,
        int32_t limit,
        bool (*reaches_fn)(void* ctx, const TargetView& target),
        void* reaches_ctx,
        int32_t* out_ids,
        int32_t max_out) noexcept;
};

// ============================================================================
// ExecutionerRunOps, RollingRunOps, CaptureRunOps
// Ported from ExecutionerRun.java, RollingRun.java, CaptureRun.java @ c82e2d0f
// ============================================================================
struct ExecutionerRunOps {
    static void init(
        ExecutionerRunState& run,
        const ProjectileState& axe,
        const ProjectileRow& axe_row,
        int32_t damage,
        int32_t strong_damage,
        int32_t strong_damage_range,
        int32_t first_strong_hit_pushback,
        int32_t strong_hit_action_id) noexcept;

    static int32_t edge_distance(
        const ProjectileState& axe,
        const TargetView& target) noexcept;

    static int32_t damage(
        ExecutionerRunState& run,
        const ProjectileState& axe,
        const ProjectileHostOps& ops,
        int32_t in_damage,
        int32_t hit_id,
        int32_t target_id);

    static void hit(
        const ExecutionerRunState& run,
        ProjectileState& axe,
        const ProjectileHostOps& ops,
        int32_t hit_id,
        int32_t target_id);
};

struct RollingRunOps {
    static bool roll_blocked(const TileMap& tile_map, int32_t x, int32_t y) noexcept;

    static void start(
        RollingRunState& run,
        ProjectileState& p,
        const ProjectileHostOps& ops,
        int32_t speed,
        int32_t distance_x,
        int32_t distance_y,
        int32_t radius,
        int32_t target_filter_id,
        int32_t buff_on_hit_id,
        int32_t buff_time_ms);

    static void compute_destination(
        RollingRunState& run,
        const ProjectileState& p,
        const TileMap& tile_map,
        int32_t dx, int32_t dy) noexcept;

    static void update(
        RollingRunState& run,
        ProjectileState& p,
        const ProjectileHostOps& ops);
};

struct CaptureRunOps {
    static void init(
        CaptureRunState& run,
        int32_t owner_id,
        int32_t owner_kind,
        const CaptureRunColumns& columns) noexcept;

    static void update(
        CaptureRunState& run,
        const CaptureHostOps& ops);
};

} // namespace crsim
