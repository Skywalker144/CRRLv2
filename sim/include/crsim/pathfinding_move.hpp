// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/{move,state}/* @ c82e2d0f (https://github.com/voonhous/crforge)
#pragma once

#include "crsim/core_types.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace crsim::move {

// ============================================================================
// Constants (crforge TileMap / PathfindingGlobals / MovementVisit / StateVisit)
// ============================================================================
inline constexpr int32_t CELL_UNITS = 500;
inline constexpr int32_t UNSET_POSITION = INT32_MAX_VAL;
inline constexpr int32_t ENTITY_TYPE_CHARACTER = 5;

inline constexpr int32_t MAX_ROUTE_NODES = 96;
inline constexpr int32_t MAX_JUMP_SAMPLES = 4;
inline constexpr int32_t MAX_OTHER_OBJECTS = 64;
inline constexpr int32_t MAX_HIDE_EFFECTS = 4;
inline constexpr int32_t MAX_MARKER_LOG = 128;

// Default published PathfindingGlobals constants used by MovementGlobals / StateVisitGlobals
inline constexpr int32_t DEFAULT_SAMEPATH_EPSILON = 3;
inline constexpr bool DEFAULT_FRIENDLY_ONLY_OCCLUSIONS = true;
inline constexpr bool DEFAULT_SPAWN_PATHFIND_REACHED_RADIUS_FROM_SPEED = true;
inline constexpr bool DEFAULT_TOUCHDOWN_RESTRICTED_SIDE_MOVEMENT = true;
inline constexpr int32_t DEFAULT_ATTACK_FINISH_TIME_MS = 250;

// ============================================================================
// GridEntityState (17 states + gate bitmasks, exact crforge values)
// Ported from org/crforge/core/pathfinding/GridEntityState.java @ c82e2d0f
// ============================================================================
namespace GridEntityState {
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
inline constexpr int32_t MAX_STATE = ABILITY_FOLLOW_UP;

inline constexpr int32_t SPEED_ZERO_STATES = 0x3415;
inline constexpr int32_t FACING_GATE_MASK = 0x3515;
inline constexpr int32_t AVOIDANCE_GATE_MASK = 0x35ed;
inline constexpr int32_t PUSH_GATE_MASK = 0x3140;
inline constexpr int32_t DELAY_SKIP_MASK = 0x850;

inline constexpr bool in_mask(int32_t state, int32_t mask) noexcept {
    return state >= 0 && state <= 13 && ((mask >> state) & 1) != 0;
}
} // namespace GridEntityState

// ============================================================================
// EntityFlagBits (all 41 game-tag bitmasks read by routing/move/state passes)
// Ported from org/crforge/core/pathfinding/EntityFlags.java @ c82e2d0f
// ============================================================================
struct EntityFlagBits {
    uint64_t dashing = 0;
    uint64_t charging = 0;
    uint64_t attacking = 0;
    uint64_t no_move = 0;
    uint64_t no_dash = 0;
    uint64_t no_attack = 0;
    uint64_t lock_target = 0;
    uint64_t no_spawn_timer = 0;
    uint64_t no_check_collisions = 0;
    uint64_t no_check_avoidance = 0;
    uint64_t no_buffs = 0;
    uint64_t no_pushed_by_enemy = 0;
    uint64_t inactive = 0;
    uint64_t activating = 0;
    uint64_t has_shield = 0;
    uint64_t hidden = 0;
    uint64_t ability_disabled = 0;
    uint64_t building_death_spawn_find_location = 0;
    uint64_t ability_postponed = 0;
    uint64_t no_summon = 0;
    uint64_t no_special_attack = 0;
    uint64_t has_capture = 0;
    uint64_t combat_disabled = 0;
    uint64_t force_is_ground = 0;
    uint64_t no_pushback = 0;
    uint64_t no_damage = 0;
    uint64_t no_giantbuffer_chef_enchantment = 0;
    uint64_t force_is_air = 0;
    uint64_t captured = 0;
    uint64_t disable_physical = 0;
    uint64_t casting_ability = 0;
    uint64_t ability_casted = 0;
    uint64_t untargetable = 0;
    uint64_t no_pushed_by_ally = 0;
    uint64_t avoidance_as_obstacle = 0;
    uint64_t ability_cooldown_paused = 0;
    uint64_t warp = 0;
    uint64_t no_clone = 0;
    uint64_t no_move_allow_attract = 0;
    uint64_t ignore_range_extension_to_keep_target = 0;
    uint64_t unkillable = 0;

    constexpr uint64_t keeps_targeting_off() const noexcept {
        return inactive | activating;
    }

    static constexpr EntityFlagBits sequential_test_bits() noexcept {
        EntityFlagBits b{};
        b.dashing = uint64_t{1} << 0;
        b.charging = uint64_t{1} << 1;
        b.attacking = uint64_t{1} << 2;
        b.no_move = uint64_t{1} << 3;
        b.no_dash = uint64_t{1} << 4;
        b.no_attack = uint64_t{1} << 5;
        b.lock_target = uint64_t{1} << 6;
        b.no_spawn_timer = uint64_t{1} << 7;
        b.no_check_collisions = uint64_t{1} << 8;
        b.no_check_avoidance = uint64_t{1} << 9;
        b.no_buffs = uint64_t{1} << 10;
        b.no_pushed_by_enemy = uint64_t{1} << 11;
        b.inactive = uint64_t{1} << 12;
        b.activating = uint64_t{1} << 13;
        b.has_shield = uint64_t{1} << 14;
        b.hidden = uint64_t{1} << 15;
        b.ability_disabled = uint64_t{1} << 16;
        b.building_death_spawn_find_location = uint64_t{1} << 17;
        b.ability_postponed = uint64_t{1} << 18;
        b.no_summon = uint64_t{1} << 19;
        b.no_special_attack = uint64_t{1} << 20;
        b.has_capture = uint64_t{1} << 21;
        b.combat_disabled = uint64_t{1} << 22;
        b.force_is_ground = uint64_t{1} << 23;
        b.no_pushback = uint64_t{1} << 24;
        b.no_damage = uint64_t{1} << 25;
        b.no_giantbuffer_chef_enchantment = uint64_t{1} << 26;
        b.force_is_air = uint64_t{1} << 27;
        b.captured = uint64_t{1} << 28;
        b.disable_physical = uint64_t{1} << 29;
        b.casting_ability = uint64_t{1} << 30;
        b.ability_casted = uint64_t{1} << 31;
        b.untargetable = uint64_t{1} << 32;
        b.no_pushed_by_ally = uint64_t{1} << 33;
        b.avoidance_as_obstacle = uint64_t{1} << 34;
        b.ability_cooldown_paused = uint64_t{1} << 35;
        b.warp = uint64_t{1} << 36;
        b.no_clone = uint64_t{1} << 37;
        b.no_move_allow_attract = uint64_t{1} << 38;
        b.ignore_range_extension_to_keep_target = uint64_t{1} << 39;
        b.unkillable = uint64_t{1} << 40;
        return b;
    }
};

inline constexpr EntityFlagBits EMPTY_FLAG_BITS{};

// ============================================================================
// MoveRoute (POD fixed-capacity goal-first route container)
// Ported from org/crforge/core/pathfinding/grid/Route.java @ c82e2d0f
// ============================================================================
struct MoveRoute {
    int16_t nodes[MAX_ROUTE_NODES] = {};
    int16_t count = 0;

    constexpr int32_t size() const noexcept { return static_cast<int32_t>(count); }
    constexpr bool empty() const noexcept { return count == 0; }
    constexpr int32_t get(int32_t index) const noexcept { return static_cast<int32_t>(nodes[index]); }
    constexpr int32_t last() const noexcept { return static_cast<int32_t>(nodes[count - 1]); }
    constexpr void set(int32_t index, int32_t node) noexcept { nodes[index] = static_cast<int16_t>(node); }
    constexpr void add(int32_t node) noexcept {
        if (count < MAX_ROUTE_NODES) {
            nodes[count++] = static_cast<int16_t>(node);
        }
    }
    constexpr int32_t pop() noexcept { return static_cast<int32_t>(nodes[--count]); }
    constexpr void clear() noexcept { count = 0; }

    static constexpr MoveRoute single(int32_t node) noexcept {
        MoveRoute r{};
        r.nodes[0] = static_cast<int16_t>(node);
        r.count = 1;
        return r;
    }

    constexpr bool operator==(const MoveRoute& o) const noexcept {
        if (count != o.count) return false;
        for (int32_t i = 0; i < count; ++i) {
            if (nodes[i] != o.nodes[i]) return false;
        }
        return true;
    }
    constexpr bool operator!=(const MoveRoute& o) const noexcept { return !(*this == o); }
};

// ============================================================================
// GridView (zero-allocation POD view over CellGrid + TileMap)
// Decouples W1-M4 from W1-M3 (pathfinding_grid.hpp)
// ============================================================================
struct GridView {
    int32_t width = 0;
    int32_t height = 0;
    const int32_t* tile_bits = nullptr;        // Optional row-major TileMap bits (bit 5 = water)
    int32_t (*water_fn)(const void* ctx, int32_t col, int32_t row) = nullptr;
    const void* water_ctx = nullptr;
    const int16_t* current_overlay = nullptr;  // Row-major overlay for this tick
    const int16_t* previous_overlay = nullptr; // Row-major overlay for previous tick
    int32_t overlay_len = 0;
    const int32_t* change_flags = nullptr;     // Pointer to int32_t[2] per-side change flags

    inline int32_t water(int32_t col, int32_t row) const noexcept {
        if (water_fn != nullptr) {
            return water_fn(water_ctx, col, row);
        }
        if (tile_bits != nullptr && col >= 0 && row >= 0 && col < width && row < height) {
            return (tile_bits[row * width + col] >> 5) & 1;
        }
        return 0;
    }

    inline int32_t change_flag(int32_t side) const noexcept {
        if (change_flags == nullptr || side < 0 || side > 1) {
            return 0;
        }
        return change_flags[side];
    }
};

// ============================================================================
// MoveEntity (POD entity state corresponding to crforge GridEntity)
// Ported from org/crforge/core/pathfinding/GridEntity.java @ c82e2d0f
// ============================================================================
struct MoveEntity {
    int32_t id = 0;
    int32_t side = 0;
    int32_t type = ENTITY_TYPE_CHARACTER;
    int32_t lane = 0;

    int32_t x = 0;
    int32_t y = 0;
    int32_t z = 0;
    int32_t height_offset = 0;

    int32_t dir_x = 0;
    int32_t dir_y = 0;

    int32_t prev_x = 0;
    int32_t prev_y = 0;
    int32_t prev_z = 0;

    int32_t state = GridEntityState::STANDING;

    uint64_t flags = 0;
    uint64_t pending_flags = 0;
    const EntityFlagBits* flag_bits = &EMPTY_FLAG_BITS;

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

    bool (*beside_building_fn)(const void* ctx) = nullptr;
    const void* beside_building_ctx = nullptr;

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
    int16_t view_slot = -1;

    inline const EntityFlagBits& bits() const noexcept {
        return flag_bits != nullptr ? *flag_bits : EMPTY_FLAG_BITS;
    }

    inline bool occludes_cells() const noexcept {
        return occludes || (occluder && (!movement_component || !moved_since_copy));
    }

    inline bool beside_another_building() const noexcept {
        return beside_building_fn != nullptr && beside_building_fn(beside_building_ctx);
    }

    inline int32_t z_total() const noexcept {
        return wrap_add(z, height_offset);
    }
};

// ============================================================================
// MarkerLog (optional zero-allocation POD trace log for tests/diagnostics)
// ============================================================================
struct MarkerLog {
    static constexpr uint8_t FLAG_REMOVE = 1u << 0;
    static constexpr uint8_t FLAG_ELIXIR = 1u << 1;
    static constexpr uint8_t FLAG_MORPH  = 1u << 2;
    static constexpr uint8_t FLAG_SPAWNER = 1u << 3;

    const char* items[MAX_MARKER_LOG] = {};
    int32_t count = 0;
    uint8_t flags = 0;
    bool last_is_visit_tail = false;

    inline void add(const char* name) noexcept {
        if (count < MAX_MARKER_LOG) {
            items[count++] = name;
        }
        last_is_visit_tail = false;
        if (name != nullptr) {
            switch (name[0]) {
                case 'r':
                    if (name[1] == 'e' && name[2] == 'm' && std::strcmp(name, "remove") == 0) {
                        flags |= FLAG_REMOVE;
                    }
                    break;
                case 'e':
                    if (name[1] == 'l' && std::strcmp(name, "elixir") == 0) {
                        flags |= FLAG_ELIXIR;
                    }
                    break;
                case 'v':
                    if (name[1] == 'i' && std::strcmp(name, "visit_tail") == 0) {
                        last_is_visit_tail = true;
                    }
                    break;
                case 's':
                    if (name[1] == 'p' && name[2] == 'a' && name[3] == 'w' && name[4] == 'n') {
                        if (name[5] == 'e' && std::strcmp(name, "spawner") == 0) {
                            flags |= FLAG_SPAWNER;
                        } else if (name[5] == '_' && name[6] == 'p' &&
                                   std::strcmp(name, "spawn_pathfind_morph") == 0) {
                            flags |= FLAG_MORPH;
                        }
                    }
                    break;
                default:
                    break;
            }
        }
    }
    inline void clear() noexcept {
        count = 0;
        flags = 0;
        last_is_visit_tail = false;
    }
};

// ============================================================================
// MovementState (POD working state of one entity's movement component)
// Ported from org/crforge/core/pathfinding/move/MovementState.java @ c82e2d0f
// ============================================================================
struct MovementState {
    static constexpr int32_t CHARGE_INACTIVE = -1;
    static constexpr int32_t CHARGE_COMPLETE = 10000;
    static constexpr int32_t DIRECTION_SCALE = 256;
    static constexpr int32_t NO_LANDING_NODE = -1;

    int32_t target_x = 0;
    int32_t target_y = 0;
    int32_t pushback_budget = 0;
    int32_t block_countdown = 0;
    int32_t pushback_in_flight = 0;
    int32_t attack_pushback = 0;

    int32_t explicit_x = -1;
    int32_t explicit_y = -1;

    MoveRoute route{};
    int32_t route_leads_away = 0;

    int32_t charge_progress = CHARGE_INACTIVE;
    int32_t move_time_ms = 0;
    int32_t move_time_ms_copy = 0;
    int32_t avoidance_blend = 0;
    int32_t dash_stops_in_range = 1;
    int32_t waypoint_reached = 0;

    int32_t jump_total_distance = 0;
    int32_t jump_landing_node = NO_LANDING_NODE;
    int32_t dash_time_ms = 0;

    int32_t jump_heights[MAX_JUMP_SAMPLES] = {};
    int32_t jump_absolute_heights[MAX_JUMP_SAMPLES] = {};
    int32_t jump_sample_count = 0;

    int32_t push_x = 0;
    int32_t push_y = 0;
    int32_t push_count = 0;
    Vec2i work_vector{};
    int32_t push_stuck = 0;
    int32_t push_unclamped = 0;

    int32_t route_dir_x = 0;
    int32_t route_dir_y = 0;

    static constexpr MovementState for_side(int32_t side, int32_t x, int32_t y) noexcept {
        MovementState s{};
        s.target_x = x;
        s.target_y = y;
        s.route_dir_y = (side == 0) ? DIRECTION_SCALE : -DIRECTION_SCALE;
        return s;
    }

    constexpr void set_work_vector(int32_t wx, int32_t wy) noexcept {
        work_vector.x = wx;
        work_vector.y = wy;
    }

    constexpr void clear_push() noexcept {
        push_x = 0;
        push_y = 0;
        push_count = 0;
        push_stuck = 0;
        push_unclamped = 0;
    }

    constexpr void stop_pushback() noexcept {
        pushback_in_flight = 0;
        attack_pushback = 0;
    }

    constexpr void add_jump_sample(int32_t rel_h, int32_t abs_h) noexcept {
        if (jump_sample_count < MAX_JUMP_SAMPLES) {
            jump_heights[jump_sample_count] = rel_h;
            jump_absolute_heights[jump_sample_count] = abs_h;
            ++jump_sample_count;
        }
    }

    constexpr void clear_jump_samples() noexcept {
        jump_sample_count = 0;
    }
};

// ============================================================================
// Configuration & Small Value Structs
// Ported from MovementConfig, MovementGlobals, SpeedConfig, SpeedGlobals,
// SpeedInputs, GridMoveEntity, ReferencePoint, AttachedParent, MovementOutcome
// ============================================================================
struct MovementConfig {
    int32_t spawn_angle_shift = 0;
    int32_t spawn_max_angle = 0;
    int32_t spawn_attach_max_rotation = 0;
    int32_t spawn_radius = 0;
    int32_t flying_height = 0;
    bool fly_direct_paths = false;
    int32_t charge_range = 0;
    const char* on_start_charging_action = nullptr;
    const char* attack_pushback_end_action = nullptr;
    bool jump_enabled = false;
    int32_t jump_height = 0;
    int32_t dash_constant_time = 0;
    int32_t stop_movement_after_ms = 0;
    int32_t wait_ms = 0;
    int32_t spawn_pathfind_speed = 0;
    int32_t ingame_pathfind_speed = 0;
    bool enters_water_while_spawn_pathfinding = false;
    bool hovering = false;

    static constexpr MovementConfig for_ground_unit(
        int32_t stop_after_ms = 0, int32_t pause_ms = 0) noexcept {
        MovementConfig c{};
        c.stop_movement_after_ms = stop_after_ms;
        c.wait_ms = pause_ms;
        return c;
    }

    static constexpr MovementConfig for_rider(
        int32_t angle_shift, int32_t max_angle, int32_t max_rot, int32_t fly_h) noexcept {
        MovementConfig c{};
        c.spawn_angle_shift = angle_shift;
        c.spawn_max_angle = max_angle;
        c.spawn_attach_max_rotation = max_rot;
        c.flying_height = fly_h;
        return c;
    }

    static constexpr MovementConfig for_parent(int32_t radius) noexcept {
        MovementConfig c{};
        c.spawn_radius = radius;
        return c;
    }

    constexpr MovementConfig with_charge(int32_t range) const noexcept {
        MovementConfig c = *this;
        c.charge_range = range;
        return c;
    }

    constexpr MovementConfig with_dash_constant_time(int32_t constant_time) const noexcept {
        MovementConfig c = *this;
        c.dash_constant_time = constant_time;
        return c;
    }

    constexpr MovementConfig with_jump(bool enabled, int32_t height) const noexcept {
        MovementConfig c = *this;
        c.jump_enabled = enabled;
        c.jump_height = height;
        return c;
    }

    constexpr MovementConfig with_spawn_pathfind_speed(int32_t speed) const noexcept {
        MovementConfig c = *this;
        c.spawn_pathfind_speed = speed;
        return c;
    }

    constexpr MovementConfig with_ingame_pathfind_speed(int32_t speed) const noexcept {
        MovementConfig c = *this;
        c.ingame_pathfind_speed = speed;
        return c;
    }

    constexpr MovementConfig with_enters_water_while_spawn_pathfinding(bool enters) const noexcept {
        MovementConfig c = *this;
        c.enters_water_while_spawn_pathfinding = enters;
        return c;
    }

    constexpr MovementConfig with_hovering(bool hovers) const noexcept {
        MovementConfig c = *this;
        c.hovering = hovers;
        return c;
    }

    constexpr MovementConfig with_flight(int32_t height, bool direct_paths) const noexcept {
        MovementConfig c = *this;
        c.flying_height = height;
        c.fly_direct_paths = direct_paths;
        return c;
    }
};

struct MovementGlobals {
    int32_t width = 36;
    bool touchdown_restricted_side_movement = DEFAULT_TOUCHDOWN_RESTRICTED_SIDE_MOVEMENT;
    int32_t same_path_epsilon = DEFAULT_SAMEPATH_EPSILON;
    bool friendly_only_occlusions = DEFAULT_FRIENDLY_ONLY_OCCLUSIONS;
    bool spawn_pathfind_reached_radius_from_speed = DEFAULT_SPAWN_PATHFIND_REACHED_RADIUS_FROM_SPEED;
    bool pushback_end_drops_route = false;
    bool reset_charge_during_pushback_when_movement_disabled = false;
    bool jump_aims_at_landing_node = false;

    static constexpr MovementGlobals for_standard_arena(int32_t grid_width) noexcept {
        MovementGlobals g{};
        g.width = grid_width;
        return g;
    }

    constexpr MovementGlobals with_pushback_end_drops_route(bool drops) const noexcept {
        MovementGlobals g = *this;
        g.pushback_end_drops_route = drops;
        return g;
    }

    constexpr MovementGlobals with_reset_charge_during_pushback_when_movement_disabled(
        bool resets) const noexcept {
        MovementGlobals g = *this;
        g.reset_charge_during_pushback_when_movement_disabled = resets;
        return g;
    }

    constexpr MovementGlobals with_jump_aims_at_landing_node(bool aims) const noexcept {
        MovementGlobals g = *this;
        g.jump_aims_at_landing_node = aims;
        return g;
    }
};

struct SpeedConfig {
    static constexpr int32_t NEUTRAL_CHARGE_MULTIPLIER = 100;

    int32_t speed = 0;
    int32_t jump_speed = 0;
    int32_t spawn_pathfind_speed = 0;
    int32_t ingame_pathfind_speed = 0;
    int32_t charge_speed_multiplier = NEUTRAL_CHARGE_MULTIPLIER;
    bool ingame_pathfind_visible = false;

    static constexpr SpeedConfig for_ground_unit(int32_t raw_speed) noexcept {
        SpeedConfig c{};
        c.speed = raw_speed;
        return c;
    }

    constexpr SpeedConfig with_charge_multiplier(int32_t mult) const noexcept {
        SpeedConfig c = *this;
        c.charge_speed_multiplier = mult;
        return c;
    }

    constexpr SpeedConfig with_jump_speed(int32_t js) const noexcept {
        SpeedConfig c = *this;
        c.jump_speed = js;
        return c;
    }

    constexpr SpeedConfig with_spawn_pathfind_speed(int32_t s) const noexcept {
        SpeedConfig c = *this;
        c.spawn_pathfind_speed = s;
        return c;
    }

    constexpr SpeedConfig with_ingame_pathfind(int32_t s, bool visible) const noexcept {
        SpeedConfig c = *this;
        c.ingame_pathfind_speed = s;
        c.ingame_pathfind_visible = visible;
        return c;
    }
};

struct SpeedGlobals {
    int32_t clone_distance_x = 0;
    int32_t clone_distance_y = 250;

    static constexpr SpeedGlobals standard() noexcept { return SpeedGlobals{0, 250}; }
};

struct SpeedInputs {
    uint64_t flags = 0;
    const EntityFlagBits* flag_bits = &EMPTY_FLAG_BITS;
    int32_t state = GridEntityState::STANDING;
    bool has_targeting_component = false;
    int32_t dash_windup = 0;
    int32_t resume_delay_ms = 0;
    int32_t special_load_pending = 0;
    int32_t block_countdown_ms = 0;
    const int32_t* modifier_percents = nullptr;
    int32_t modifier_count = 0;
    bool has_movement_component = false;
    int32_t charge_progress = MovementState::CHARGE_INACTIVE;

    inline const EntityFlagBits& bits() const noexcept {
        return flag_bits != nullptr ? *flag_bits : EMPTY_FLAG_BITS;
    }

    static inline SpeedInputs of(
        const MoveEntity& entity, const MovementState* movement) noexcept {
        SpeedInputs in{};
        in.flags = entity.flags;
        in.flag_bits = entity.flag_bits;
        in.state = entity.state;
        in.block_countdown_ms = entity.block_countdown_ms;
        in.has_movement_component = (movement != nullptr);
        in.charge_progress =
            (movement == nullptr) ? MovementState::CHARGE_INACTIVE : movement->charge_progress;
        return in;
    }
};

struct GridMoveEntity {
    static constexpr int32_t CHARACTER_TYPE = ENTITY_TYPE_CHARACTER;

    int32_t type = CHARACTER_TYPE;
    int32_t state = GridEntityState::STANDING;
    bool air = false;
    bool water_permission = false;

    static constexpr GridMoveEntity of(
        const MoveEntity& entity, const MovementConfig& config) noexcept {
        return GridMoveEntity{
            entity.type,
            entity.state,
            entity.air,
            config.enters_water_while_spawn_pathfinding};
    }

    constexpr bool placing() const noexcept {
        return type == CHARACTER_TYPE && state == GridEntityState::DEPLOYING;
    }
};

struct ReferencePoint {
    int32_t x = 0;
    int32_t y = 0;
};

struct AttachedParent {
    const MoveEntity* entity = nullptr;
    int32_t share_angle = 0;
};

struct MovementOutcome {
    int32_t x = 0;
    int32_t y = 0;
    int32_t reached = 0;
};

// ============================================================================
// Decoupled Zero-Allocation Callback Interfaces (POD function-pointer tables)
// ============================================================================
struct NeighbourQuery {
    void* ctx = nullptr;
    // Fills out_entities[0..cap-1] and returns count of entities written.
    int32_t (*near_fn)(
        void* ctx, int32_t x, int32_t y, int32_t radius,
        const MoveEntity** out_entities, int32_t cap) = nullptr;
    // Fills out_points[0..cap-1] (ground static non-entity objects, e.g. deflecting AE) and returns count.
    int32_t (*other_objects_near_fn)(
        void* ctx, int32_t x, int32_t y, int32_t radius,
        Vec2i* out_points, int32_t cap) = nullptr;
    void (*release_fn)(void* ctx) = nullptr;

    inline int32_t near(
        int32_t x, int32_t y, int32_t radius,
        const MoveEntity** out_entities, int32_t cap) const noexcept {
        return near_fn != nullptr ? near_fn(ctx, x, y, radius, out_entities, cap) : 0;
    }

    inline int32_t other_objects_near(
        int32_t x, int32_t y, int32_t radius,
        Vec2i* out_points, int32_t cap) const noexcept {
        return other_objects_near_fn != nullptr
            ? other_objects_near_fn(ctx, x, y, radius, out_points, cap)
            : 0;
    }

    inline void release() const noexcept {
        if (release_fn != nullptr) release_fn(ctx);
    }
};

struct MovementRequests {
    void* ctx = nullptr;
    void (*request_state_fn)(void* ctx, int32_t state) = nullptr;
    void (*charge_completed_fn)(void* ctx) = nullptr;
    void (*dash_landed_fn)(void* ctx) = nullptr;

    inline void request_state(int32_t state) const noexcept {
        if (request_state_fn != nullptr) request_state_fn(ctx, state);
    }
    inline void charge_completed() const noexcept {
        if (charge_completed_fn != nullptr) charge_completed_fn(ctx);
    }
    inline void dash_landed() const noexcept {
        if (dash_landed_fn != nullptr) dash_landed_fn(ctx);
    }
};

struct PushbackQueries {
    void* ctx = nullptr;
    bool (*ignores_pushback_fn)(void* ctx) = nullptr;
    bool (*buff_refuses_pushback_fn)(void* ctx) = nullptr;
    bool (*hidden_fn)(void* ctx) = nullptr;
    int32_t (*dash_windup_ms_fn)(void* ctx) = nullptr;
    void (*resume_dash_windup_fn)(void* ctx) = nullptr;
    int32_t (*max_pushback_length_fn)(void* ctx) = nullptr;

    inline bool ignores_pushback() const noexcept {
        return ignores_pushback_fn != nullptr && ignores_pushback_fn(ctx);
    }
    inline bool buff_refuses_pushback() const noexcept {
        return buff_refuses_pushback_fn != nullptr && buff_refuses_pushback_fn(ctx);
    }
    inline bool hidden() const noexcept {
        return hidden_fn != nullptr && hidden_fn(ctx);
    }
    inline int32_t dash_windup_ms() const noexcept {
        return dash_windup_ms_fn != nullptr ? dash_windup_ms_fn(ctx) : 0;
    }
    inline void resume_dash_windup() const noexcept {
        if (resume_dash_windup_fn != nullptr) resume_dash_windup_fn(ctx);
    }
    inline int32_t max_pushback_length() const noexcept {
        return max_pushback_length_fn != nullptr ? max_pushback_length_fn(ctx) : 40000;
    }
};

struct ContactRule {
    static int32_t collides(const MoveEntity& entity) noexcept;
    static int32_t collides_in_any_state(const MoveEntity& entity) noexcept;
    static int32_t avoidable(const MoveEntity& entity) noexcept;
};

// Zero-allocation POD callback table matching crforge MovementQueries.java.
// Any null function pointer falls back to the exact Java default answer.
struct MovementQueryOps {
    void (*search_fn)(
        void* ctx, int32_t start_col, int32_t start_row,
        int32_t goal_col, int32_t goal_row, int32_t adjust, MoveRoute& out_route) = nullptr;
    int32_t (*endpoint_fn)(
        void* ctx, int32_t ref_col, int32_t ref_row, int32_t radius) = nullptr;
    int32_t (*relocate_fn)(void* ctx, int32_t x, int32_t y) = nullptr;
    int32_t (*cell_test_fn)(void* ctx, int32_t world_x, int32_t world_y) = nullptr;
    int32_t (*speed_budget_fn)(void* ctx) = nullptr;
    int32_t (*facing_gate_fn)(void* ctx) = nullptr;
    int32_t (*avoidance_gate_fn)(void* ctx) = nullptr;
    int32_t (*push_gate_fn)(void* ctx) = nullptr;
    int32_t (*route_request_fn)(void* ctx) = nullptr;
    int32_t (*attack_range_fn)(void* ctx) = nullptr;
    int32_t (*farther_fn)(void* ctx) = nullptr;
    int32_t (*owner_side_fn)(void* ctx) = nullptr;
    int32_t (*air_fn)(void* ctx) = nullptr;
    int32_t (*ground_fn)(void* ctx) = nullptr;
    int32_t (*reference_available_fn)(void* ctx) = nullptr;
    int32_t (*grid_width_fn)(void* ctx) = nullptr;
    GridMoveEntity (*entity_view_fn)(void* ctx) = nullptr;

    // Optional overrides (null => exact crforge default)
    int32_t (*game_mode_goal_fn)(void* ctx) = nullptr;
    int32_t (*hovering_fn)(void* ctx) = nullptr;
    bool (*has_modifier_component_fn)(void* ctx) = nullptr;
    bool (*targeting_present_fn)(void* ctx) = nullptr;
    bool (*targeting_lookup_fn)(void* ctx) = nullptr;
    bool (*targeting_slot_zero_fn)(void* ctx) = nullptr;
    void (*set_charge_strike_fn)(void* ctx, bool set) = nullptr;
    bool (*targeting_active_fn)(void* ctx) = nullptr;
    int32_t (*touchdown_edge_separate_fn)(void* ctx) = nullptr;
    Vec2i (*special_waypoint_fn)(void* ctx) = nullptr;
    int32_t (*touchdown_mode_active_fn)(void* ctx) = nullptr;
    int32_t (*push_displacement_enabled_fn)(void* ctx) = nullptr;
    int32_t (*facing_update_suppressed_fn)(void* ctx) = nullptr;
    int32_t (*charge_range_from_modifiers_fn)(void* ctx) = nullptr;
    int32_t (*row_speed_fn)(void* ctx) = nullptr;
    int32_t (*speed_through_modifiers_fn)(void* ctx, int32_t base) = nullptr;
    int32_t (*search_counter_fn)(void* ctx) = nullptr;
    int32_t (*scaled_time_step_fn)(void* ctx) = nullptr;
    int32_t (*reference_in_range_fn)(void* ctx) = nullptr;
    int32_t (*owner_side_zero_fn)(void* ctx) = nullptr;

    int32_t (*neighbour_accepts_contact_fn)(void* ctx, const MoveEntity& other) = nullptr;
    int32_t (*neighbour_avoidance_blend_fn)(void* ctx, const MoveEntity& other) = nullptr;
    int32_t (*neighbour_special_load_pending_fn)(void* ctx, const MoveEntity& other) = nullptr;
};

struct MovementQueries {
    void* ctx = nullptr;
    const MovementQueryOps* ops = nullptr;

    inline void search(
        int32_t sc, int32_t sr, int32_t gc, int32_t gr, int32_t adjust,
        MoveRoute& out) const noexcept {
        out.clear();
        if (ops != nullptr && ops->search_fn != nullptr) {
            ops->search_fn(ctx, sc, sr, gc, gr, adjust, out);
        }
    }
    inline int32_t endpoint(int32_t rc, int32_t rr, int32_t radius) const noexcept {
        return (ops && ops->endpoint_fn) ? ops->endpoint_fn(ctx, rc, rr, radius) : -1;
    }
    inline int32_t relocate(int32_t x, int32_t y) const noexcept {
        return (ops && ops->relocate_fn) ? ops->relocate_fn(ctx, x, y) : 0;
    }
    inline int32_t cell_test(int32_t wx, int32_t wy) const noexcept {
        return (ops && ops->cell_test_fn) ? ops->cell_test_fn(ctx, wx, wy) : 0;
    }
    inline int32_t speed_budget() const noexcept {
        return (ops && ops->speed_budget_fn) ? ops->speed_budget_fn(ctx) : 0;
    }
    inline int32_t facing_gate() const noexcept {
        return (ops && ops->facing_gate_fn) ? ops->facing_gate_fn(ctx) : 0;
    }
    inline int32_t avoidance_gate() const noexcept {
        return (ops && ops->avoidance_gate_fn) ? ops->avoidance_gate_fn(ctx) : 0;
    }
    inline int32_t push_gate() const noexcept {
        return (ops && ops->push_gate_fn) ? ops->push_gate_fn(ctx) : 0;
    }
    inline int32_t route_request() const noexcept {
        return (ops && ops->route_request_fn) ? ops->route_request_fn(ctx) : 0;
    }
    inline int32_t attack_range() const noexcept {
        return (ops && ops->attack_range_fn) ? ops->attack_range_fn(ctx) : 0;
    }
    inline int32_t farther() const noexcept {
        return (ops && ops->farther_fn) ? ops->farther_fn(ctx) : 0;
    }
    inline int32_t owner_side() const noexcept {
        return (ops && ops->owner_side_fn) ? ops->owner_side_fn(ctx) : 0;
    }
    inline int32_t air() const noexcept {
        return (ops && ops->air_fn) ? ops->air_fn(ctx) : 0;
    }
    inline int32_t ground() const noexcept {
        return (ops && ops->ground_fn) ? ops->ground_fn(ctx) : 0;
    }
    inline int32_t reference_available() const noexcept {
        return (ops && ops->reference_available_fn) ? ops->reference_available_fn(ctx) : 0;
    }
    inline int32_t grid_width() const noexcept {
        return (ops && ops->grid_width_fn) ? ops->grid_width_fn(ctx) : 36;
    }
    inline GridMoveEntity entity_view() const noexcept {
        return (ops && ops->entity_view_fn)
            ? ops->entity_view_fn(ctx)
            : GridMoveEntity{ENTITY_TYPE_CHARACTER, GridEntityState::MOVING, false, false};
    }

    // Defaulted queries
    inline int32_t game_mode_goal() const noexcept {
        return (ops && ops->game_mode_goal_fn) ? ops->game_mode_goal_fn(ctx) : -1;
    }
    inline int32_t hovering() const noexcept {
        return (ops && ops->hovering_fn) ? ops->hovering_fn(ctx) : 0;
    }
    inline bool has_modifier_component() const noexcept {
        return (ops && ops->has_modifier_component_fn) ? ops->has_modifier_component_fn(ctx) : false;
    }
    inline bool targeting_present() const noexcept {
        return (ops && ops->targeting_present_fn) ? ops->targeting_present_fn(ctx) : true;
    }
    inline bool targeting_lookup() const noexcept {
        return (ops && ops->targeting_lookup_fn) ? ops->targeting_lookup_fn(ctx) : true;
    }
    inline bool targeting_slot_zero() const noexcept {
        return (ops && ops->targeting_slot_zero_fn) ? ops->targeting_slot_zero_fn(ctx) : true;
    }
    inline void set_charge_strike(bool set) const noexcept {
        if (ops && ops->set_charge_strike_fn) ops->set_charge_strike_fn(ctx, set);
    }
    inline bool targeting_active() const noexcept {
        return (ops && ops->targeting_active_fn) ? ops->targeting_active_fn(ctx) : true;
    }
    inline int32_t touchdown_edge_separate() const noexcept {
        return (ops && ops->touchdown_edge_separate_fn) ? ops->touchdown_edge_separate_fn(ctx) : 0;
    }
    inline Vec2i special_waypoint() const noexcept {
        return (ops && ops->special_waypoint_fn) ? ops->special_waypoint_fn(ctx) : Vec2i{0, 0};
    }
    inline int32_t touchdown_mode_active() const noexcept {
        return (ops && ops->touchdown_mode_active_fn) ? ops->touchdown_mode_active_fn(ctx) : 0;
    }
    inline int32_t push_displacement_enabled() const noexcept {
        return (ops && ops->push_displacement_enabled_fn)
            ? ops->push_displacement_enabled_fn(ctx)
            : 0;
    }
    inline int32_t facing_update_suppressed() const noexcept {
        return (ops && ops->facing_update_suppressed_fn)
            ? ops->facing_update_suppressed_fn(ctx)
            : 0;
    }
    inline int32_t charge_range_from_modifiers() const noexcept {
        return (ops && ops->charge_range_from_modifiers_fn)
            ? ops->charge_range_from_modifiers_fn(ctx)
            : 0;
    }
    inline int32_t row_speed() const noexcept {
        return (ops && ops->row_speed_fn) ? ops->row_speed_fn(ctx) : 0;
    }
    inline int32_t speed_through_modifiers(int32_t base) const noexcept {
        return (ops && ops->speed_through_modifiers_fn)
            ? ops->speed_through_modifiers_fn(ctx, base)
            : base;
    }
    inline int32_t search_counter() const noexcept {
        return (ops && ops->search_counter_fn) ? ops->search_counter_fn(ctx) : 0;
    }
    inline int32_t scaled_time_step() const noexcept {
        return (ops && ops->scaled_time_step_fn) ? ops->scaled_time_step_fn(ctx) : 100;
    }
    inline int32_t reference_in_range() const noexcept {
        return (ops && ops->reference_in_range_fn) ? ops->reference_in_range_fn(ctx) : 0;
    }
    inline int32_t owner_side_zero() const noexcept {
        if (ops && ops->owner_side_zero_fn) return ops->owner_side_zero_fn(ctx);
        return owner_side() == 0 ? 1 : 0;
    }
    inline int32_t neighbour_accepts_contact(const MoveEntity& other) const noexcept {
        if (ops && ops->neighbour_accepts_contact_fn) {
            return ops->neighbour_accepts_contact_fn(ctx, other);
        }
        return ContactRule::avoidable(other);
    }
    inline int32_t neighbour_avoidance_blend(const MoveEntity& other) const noexcept {
        return (ops && ops->neighbour_avoidance_blend_fn)
            ? ops->neighbour_avoidance_blend_fn(ctx, other)
            : 0;
    }
    inline int32_t neighbour_special_load_pending(const MoveEntity& other) const noexcept {
        return (ops && ops->neighbour_special_load_pending_fn)
            ? ops->neighbour_special_load_pending_fn(ctx, other)
            : 0;
    }
};

// ============================================================================
// StateSetter (shared by DashStart and state/)
// Ported from org/crforge/core/pathfinding/state/StateSetter.java @ c82e2d0f
// ============================================================================
struct StateSetter {
    void* ctx = nullptr;
    void (*set_state_fn)(void* ctx, MoveEntity& entity, int32_t new_state) = nullptr;

    inline void set_state(MoveEntity& entity, int32_t new_state) const noexcept {
        if (set_state_fn != nullptr) {
            set_state_fn(ctx, entity, new_state);
        }
    }

    static void direct_impl(void*, MoveEntity& entity, int32_t new_state) noexcept {
        entity.state = new_state;
    }

    static void guarded_impl(void*, MoveEntity& entity, int32_t new_state) noexcept {
        if (entity.deploy_countdown > 0 &&
            new_state != GridEntityState::CLONE_SETUP &&
            new_state != GridEntityState::FOLLOWING_REMOVED &&
            new_state != GridEntityState::FOLLOWING_REMOVED_BUILDING) {
            return;
        }
        entity.state = new_state;
    }

    static constexpr StateSetter direct() noexcept {
        return StateSetter{nullptr, &direct_impl};
    }

    static constexpr StateSetter guarded() noexcept {
        return StateSetter{nullptr, &guarded_impl};
    }
};

// ============================================================================
// MovementChain (wires MovementVisit to all passes, zero heap allocation)
// Ported from org/crforge/core/pathfinding/move/MovementChain.java @ c82e2d0f
// ============================================================================
struct MovementChain {
    MovementState* component = nullptr;
    MoveEntity* owner = nullptr;
    const GridView* grid = nullptr;
    const MovementConfig* config = nullptr;
    const MovementGlobals* globals = nullptr;
    const ReferencePoint* reference = nullptr;
    NeighbourQuery neighbours{};
    MovementQueries queries{};
    MovementRequests requests{};
    MarkerLog* markers = nullptr;

    inline void mark(const char* name) noexcept {
        if (markers != nullptr) {
            markers->add(name);
        }
    }

    void request_state(const char* name, int32_t state) noexcept;
    void dash_landed() noexcept;
    void start_charging() noexcept;

    void prepare_route() noexcept;
    void follow() noexcept;
    void avoidance() noexcept;
    void push_pass() noexcept;
    int32_t aligned_static_neighbours() noexcept;
    MovementOutcome displace(
        int32_t target_x, int32_t target_y, int32_t budget,
        int32_t update_facing, int32_t attack_flag) noexcept;
    void direction_init() noexcept;
};

// ============================================================================
// Movement Pass Classes (all 35 crforge pathfinding/move/* classes)
// ============================================================================

struct AlignedStaticCheck {
    static constexpr int32_t QUERY_RADIUS = 1000;

    static int32_t answer(
        const MoveEntity& owner,
        const MoveEntity* const* listed, int32_t listed_count,
        const Vec2i* others = nullptr, int32_t others_count = 0) noexcept;
};

struct AvoidanceHandler {
    static constexpr int32_t QUERY_RADIUS_CLAMP = 500;
    static constexpr int32_t INITIAL_BLEND = 200;
    static constexpr int32_t BLEND_STEP = 20;

    static void avoidance(
        MovementState& component,
        const MoveEntity& owner,
        const MoveEntity* const* others, int32_t others_count,
        const MovementQueries& queries,
        MovementChain& chain) noexcept;
};

struct BuffPush {
    static constexpr int32_t PERCENT = 100;
    static constexpr int32_t MASS_SCALE = 1000;

    static void push(
        MovementState& component,
        int32_t dx, int32_t dy,
        int32_t attract_percentage, int32_t lateral_percentage,
        int32_t mass_factor, int32_t speed_factor,
        int32_t state, int32_t speed, int32_t jump_height,
        int32_t side, int32_t mass,
        bool air, bool hovering) noexcept;
};

struct ChargeBookkeeping {
    static constexpr int32_t CHARGE_SCALE = 1000;

    static void post_move(
        MovementState& component,
        MoveEntity& owner,
        const MovementConfig& config,
        const MovementQueries& queries,
        MovementChain& chain,
        int32_t step,
        int32_t attack_flag) noexcept;

    static void reset_charge(
        MovementState& component,
        const MovementConfig& config,
        const MovementQueries& queries,
        MovementChain& chain) noexcept;
};

struct DashStart {
    static void start(
        MoveEntity& owner,
        MovementState* movement,
        const MovementConfig& config,
        int32_t x, int32_t y,
        int32_t radius, int32_t stops_in_range,
        int32_t width, int32_t height,
        const StateSetter& setter) noexcept;
};

struct DirectionInitializer {
    static void direction_init(
        MovementState& component, const MoveEntity& owner, int32_t width) noexcept;
};

struct GridMove {
    static void grid_move(
        const GridView& grid,
        Vec2i& position,
        int32_t dx, int32_t dy,
        const GridMoveEntity* entity,
        int32_t flag) noexcept;
};

struct Displacement {
    static constexpr int32_t MAX_STEP = 250;
    static constexpr int32_t DIRECTION_SCALE = 256;
    static constexpr int32_t REACHED_THRESHOLD = 1000;
    static constexpr int32_t PUSH_CLAMP_LENGTH = 150;
    static constexpr int32_t PUSH_CLAMP_SQUARED = 22501;
    static constexpr int32_t RIVER_NUDGE = 256;

    static int32_t displace(
        MovementState& component,
        MoveEntity& owner,
        const GridView& grid,
        const MovementConfig& config,
        const MovementGlobals& globals,
        const MovementQueries& queries,
        MovementChain& chain,
        int32_t target_x, int32_t target_y,
        int32_t budget, int32_t update_facing, int32_t attack_flag) noexcept;

    static inline void mark_charging(MoveEntity& owner) noexcept {
        owner.pending_flags |= owner.bits().charging;
    }
};

struct SpeedBudget {
    static constexpr int32_t PERCENT = 100;
    static constexpr int32_t CLONE_STEP_NUMERATOR = 250;
    static constexpr int32_t CLONE_STEP_DENOMINATOR = 500;

    static int32_t speed_budget(
        const SpeedInputs& entity,
        const SpeedConfig& config,
        const SpeedGlobals& globals) noexcept;

    static int32_t speed_modifier(
        const int32_t* percents, int32_t count, int32_t base) noexcept;

    static constexpr bool targeting_active(const SpeedInputs& entity) noexcept {
        return entity.has_targeting_component && entity.dash_windup > 0;
    }
};

struct MovementGates {
    static int32_t facing_gate(const SpeedInputs& entity) noexcept;
    static int32_t avoidance_gate(const SpeedInputs& entity) noexcept;
    static int32_t push_gate(const SpeedInputs& entity, const SpeedConfig& config) noexcept;
};

struct PushbackRequest {
    static constexpr int32_t MAX_PUSHBACK_LENGTH = 40000;
    static constexpr int32_t BUDGET_STEP = 25;

    static int32_t request(
        MovementState& m,
        const MoveEntity& owner,
        const PushbackQueries& queries,
        int32_t x, int32_t y, int32_t distance,
        bool lift_gates, bool attack, bool subtract,
        bool keep_longer, bool even_if_hidden) noexcept;

    static void set(
        MovementState& m,
        const MoveEntity& owner,
        const PushbackQueries& queries,
        int32_t x, int32_t y, int32_t distance,
        bool attack, bool subtract, bool keep_longer) noexcept;
};

struct PushPass {
    static constexpr int32_t QUERY_MARGIN = 20;
    static constexpr int32_t STATIC_RADIUS_CLAMP = 500;
    static constexpr int32_t MAX_OVERLAP = 300;
    static constexpr int32_t EDGE_SEPARATION = 256;

    static void push_pass(
        MovementState& component,
        const MoveEntity& owner,
        const MoveEntity* const* others, int32_t others_count,
        const MovementQueries& queries,
        MovementChain& chain) noexcept;
};

struct RouteBeyondReference {
    static int32_t route_beyond_reference(
        MovementState& component,
        const MoveEntity& owner,
        const ReferencePoint& reference,
        int32_t width) noexcept;
};

struct RouteRetention {
    static bool overlay_change_affects_routes(
        const int16_t* current, int32_t current_len,
        const int16_t* previous, int32_t previous_len,
        const MoveRoute& old_route, const MoveRoute& new_route) noexcept;
};

struct RoutePreparation {
    static void prepare_route(
        MovementState& component,
        const MoveEntity& owner,
        const GridView& grid,
        const MovementGlobals& globals,
        const ReferencePoint* reference,
        const MovementQueries& queries,
        MovementChain& chain) noexcept;
};

struct SingleNodeRoute {
    static void set(
        MovementState& component,
        const MoveEntity& owner,
        const MovementConfig& config,
        int32_t x, int32_t y,
        int32_t stops_in_range,
        int32_t width, int32_t height) noexcept;
};

struct WaypointSelector {
    static Vec2i select_waypoint(
        const MovementState& component,
        const MoveEntity& owner,
        const MovementConfig& config,
        const MovementGlobals& globals,
        const MovementQueries& queries,
        MovementChain& chain) noexcept;
};

struct RouteFollower {
    static constexpr int32_t SUBSTEP = 250;
    static constexpr int32_t MIN_SPEED = -249;
    static constexpr int32_t BLEND_DECAY = 10;
    static constexpr int32_t JUMP_SAMPLES = 32;
    static constexpr int32_t MIN_ARC_HEIGHT = 16;

    static void follow(
        MovementState& component,
        MoveEntity& owner,
        const MovementConfig& config,
        const MovementGlobals& globals,
        const GridView& grid,
        const MovementQueries& queries,
        MovementChain& chain) noexcept;

    static void tail_displace(
        MovementState& component,
        MoveEntity& owner,
        const MovementConfig& config,
        const MovementGlobals& globals,
        const MovementQueries& queries,
        MovementChain& chain,
        int32_t speed) noexcept;

    static void substep_loop(
        MovementState& component,
        MoveEntity& owner,
        const MovementConfig& config,
        const MovementGlobals& globals,
        const GridView& grid,
        const MovementQueries& queries,
        MovementChain& chain,
        int32_t speed,
        int32_t substep_limit) noexcept;
};

struct MovementVisit {
    static constexpr int32_t PUSHBACK_DECAY = 25;
    static constexpr int32_t FULL_TURN = 360;
    static constexpr int32_t SINE_SCALE = 1024;

    static void movement_visit(
        MovementState& component,
        MoveEntity& owner,
        const AttachedParent* parent,
        const MovementConfig& config,
        const MovementConfig* parent_config,
        const MovementQueries& queries,
        bool no_check_collisions,
        MovementChain& chain) noexcept;

    static bool movement_disabled(
        const MoveEntity& owner, const MovementQueries& queries) noexcept;

    static void attached_placement(
        MoveEntity& owner,
        const AttachedParent& parent,
        const MovementConfig& config,
        const MovementConfig& parent_config,
        MovementChain& chain) noexcept;

    static void pushback_visit(
        MovementState& component,
        MoveEntity& owner,
        const MovementConfig& config,
        const MovementQueries& queries,
        bool no_check_collisions,
        MovementChain& chain) noexcept;

    static void set_position(MoveEntity& entity, int32_t x, int32_t y, int32_t z) noexcept;
};

// ============================================================================
// Entity State & Hide Handler (all 9 crforge pathfinding/state/* classes)
// Ported from org/crforge/core/pathfinding/state/* @ c82e2d0f
// ============================================================================

struct FollowedObject {
    const void* ctx = nullptr;
    Vec2i (*position_fn)(const void* ctx) = nullptr;

    constexpr bool valid() const noexcept { return position_fn != nullptr; }
    inline Vec2i position() const noexcept { return position_fn(ctx); }

    static Vec2i from_entity_fn(const void* ctx) noexcept {
        const auto* e = static_cast<const MoveEntity*>(ctx);
        return Vec2i{e->x, e->y};
    }

    static constexpr FollowedObject of_entity(const MoveEntity* entity) noexcept {
        return entity != nullptr ? FollowedObject{entity, &from_entity_fn} : FollowedObject{};
    }
};

struct StateTimers {
    bool spawn_immune = false;
    int32_t spawn_immune_elapsed_ms = 0;
    int32_t dash_immunity_remaining_ms = 0;
    int32_t morph_countdown_ms = 0;
    int32_t ability_warning_countdown = 0;
    int32_t ability_countdown = 0;
    bool ability_ready = false;
    bool removal_requested = false;
    bool stops_at_goal_row = false;
    bool attached = false;
    FollowedObject follow_target{};
    int32_t hide_counter_ms = 0;
};

struct StateVisitConfig {
    int32_t deploy_time_ms = 0;
    int32_t dash_landing_time_ms = 0;
    int32_t dash_immune_to_damage_time_ms = 0;
    int32_t flying_height = 0;
    bool ingame_pathfind_ends_in_deploy = false;
    bool spawn_pathfind_morph = false;
    const char* on_ingame_pathfind_stop_action = nullptr;
    bool kamikaze = false;
    bool king_tower_middle = false;
    bool neutral_object = false;
    bool hide_before_first_hit = false;
    bool hides_when_not_attacking = false;
    bool deploy_time_affected_by_character_speed = false;
    bool ability_present = false;
    bool ability_holds_state = false;
    uint64_t ability_state_flags = 0;

    static constexpr StateVisitConfig for_ground_unit(int32_t deploy_ms) noexcept {
        StateVisitConfig c{};
        c.deploy_time_ms = deploy_ms;
        return c;
    }

    constexpr StateVisitConfig with_spawn_pathfind_morph(bool morph) const noexcept {
        StateVisitConfig c = *this;
        c.spawn_pathfind_morph = morph;
        return c;
    }

    constexpr StateVisitConfig with_ingame_pathfind_arrival(bool ends_in_deploy) const noexcept {
        StateVisitConfig c = *this;
        c.ingame_pathfind_ends_in_deploy = ends_in_deploy;
        return c;
    }

    constexpr StateVisitConfig with_hides_when_not_attacking(bool hides) const noexcept {
        StateVisitConfig c = *this;
        c.hides_when_not_attacking = hides;
        return c;
    }

    constexpr StateVisitConfig with_ability(uint64_t state_flags) const noexcept {
        StateVisitConfig c = *this;
        c.ability_present = true;
        c.ability_holds_state = false;
        c.ability_state_flags = state_flags;
        return c;
    }

    constexpr StateVisitConfig with_dash(int32_t landing_ms, int32_t immune_ms) const noexcept {
        StateVisitConfig c = *this;
        c.dash_landing_time_ms = landing_ms;
        c.dash_immune_to_damage_time_ms = immune_ms;
        return c;
    }
};

struct StateVisitGlobals {
    int32_t attack_finish_time_ms = DEFAULT_ATTACK_FINISH_TIME_MS;

    static constexpr StateVisitGlobals standard() noexcept {
        return StateVisitGlobals{DEFAULT_ATTACK_FINISH_TIME_MS};
    }
};

struct StateQueries {
    int32_t team = 0;
    bool may_hold_route = true;
    bool grid_allows_route = true;
    bool grid_route_flag = false;
    bool has_hit_points = true;
    bool ability_cast_active = false;
    bool protected_from_damage = false;
    bool protection_applies = false;
    int32_t goal_row = -1;
    int32_t scaled_deploy_step_ms = TICK_MS;

    void* ctx = nullptr;
    bool (*ability_trigger_ready_fn)(void* ctx) = nullptr;
    void (*not_attacking_fn)(void* ctx) = nullptr;
    void (*kamikaze_drain_fn)(void* ctx) = nullptr;
    void (*deploy_end_visit_fn)(void* ctx) = nullptr;
    void (*hide_fn)(void* ctx) = nullptr;
    void (*ability_effect_fn)(void* ctx) = nullptr;
    void (*cast_orientation_fn)(void* ctx) = nullptr;
    void (*landing_end_fn)(void* ctx) = nullptr;

    inline bool grid_allows_route_for(bool /*route_flag*/) const noexcept {
        return grid_allows_route;
    }
    inline bool ability_trigger_ready() const noexcept {
        return ability_trigger_ready_fn != nullptr && ability_trigger_ready_fn(ctx);
    }
    inline void run_not_attacking() const noexcept {
        if (not_attacking_fn != nullptr) not_attacking_fn(ctx);
    }
    inline void run_kamikaze_drain() const noexcept {
        if (kamikaze_drain_fn != nullptr) kamikaze_drain_fn(ctx);
    }
    inline void run_deploy_end_visit() const noexcept {
        if (deploy_end_visit_fn != nullptr) deploy_end_visit_fn(ctx);
    }
    inline void run_hide() const noexcept {
        if (hide_fn != nullptr) hide_fn(ctx);
    }
    inline void run_ability_effect() const noexcept {
        if (ability_effect_fn != nullptr) ability_effect_fn(ctx);
    }
    inline void run_cast_orientation() const noexcept {
        if (cast_orientation_fn != nullptr) cast_orientation_fn(ctx);
    }
    inline void run_landing_end() const noexcept {
        if (landing_end_fn != nullptr) landing_end_fn(ctx);
    }

    static constexpr StateQueries for_unit_with_route(int32_t team_id) noexcept {
        StateQueries q{};
        q.team = team_id;
        return q;
    }

    constexpr StateQueries with_may_hold_route(bool value) const noexcept {
        StateQueries q = *this;
        q.may_hold_route = value;
        return q;
    }
};

enum class HideEffect : uint8_t {
    None = 0,
    Hide = 1,   // "HideEffect"
    Appear = 2  // "AppearEffect"
};

struct HideEffectLog {
    HideEffect items[MAX_HIDE_EFFECTS] = {};
    int32_t count = 0;

    inline void add(HideEffect e) noexcept {
        if (count < MAX_HIDE_EFFECTS) {
            items[count++] = e;
        }
    }
    inline void clear() noexcept { count = 0; }
};

struct HideHandler {
    static constexpr const char* HIDE_EFFECT_NAME = "HideEffect";
    static constexpr const char* APPEAR_EFFECT_NAME = "AppearEffect";

    static int32_t visit(
        int32_t counter,
        int32_t state,
        int32_t step_ms,
        bool hides_when_not_attacking,
        int32_t hide_time_ms,
        int32_t up_time_ms,
        bool building,
        HideEffectLog* effects) noexcept;

    static constexpr bool hidden(int32_t counter, int32_t hide_time_ms) noexcept {
        return counter == hide_time_ms;
    }
};

struct ResumeHelper {
    static void resume(
        MoveEntity& entity,
        const StateVisitConfig& config,
        const StateQueries& queries,
        MarkerLog* chain,
        const StateSetter& setter) noexcept;
};

struct EntityStateVisit {
    static void state_visit(
        MoveEntity& entity,
        StateTimers& timers,
        MovementState* movement,
        const StateVisitConfig& config,
        const StateVisitGlobals& globals,
        const StateQueries& queries,
        MarkerLog* chain,
        const StateSetter& setter) noexcept;

    static int32_t arrival(
        MoveEntity& entity,
        MovementState& component,
        const StateVisitConfig& config,
        const StateQueries& queries,
        MarkerLog* chain,
        const StateSetter& setter) noexcept;

    static void accumulate(
        StateTimers& timers, const StateVisitGlobals& globals) noexcept;
};

// ============================================================================
// POD / Zero-Allocation Layout Invariants
// ============================================================================
static_assert(std::is_trivially_copyable_v<EntityFlagBits>, "EntityFlagBits must be POD");
static_assert(std::is_trivially_copyable_v<MoveRoute>, "MoveRoute must be POD");
static_assert(std::is_trivially_copyable_v<GridView>, "GridView must be POD");
static_assert(std::is_trivially_copyable_v<MoveEntity>, "MoveEntity must be POD");
static_assert(std::is_trivially_copyable_v<MovementState>, "MovementState must be POD");
static_assert(std::is_trivially_copyable_v<MovementConfig>, "MovementConfig must be POD");
static_assert(std::is_trivially_copyable_v<MovementGlobals>, "MovementGlobals must be POD");
static_assert(std::is_trivially_copyable_v<SpeedConfig>, "SpeedConfig must be POD");
static_assert(std::is_trivially_copyable_v<SpeedGlobals>, "SpeedGlobals must be POD");
static_assert(std::is_trivially_copyable_v<SpeedInputs>, "SpeedInputs must be POD");
static_assert(std::is_trivially_copyable_v<GridMoveEntity>, "GridMoveEntity must be POD");
static_assert(std::is_trivially_copyable_v<StateTimers>, "StateTimers must be POD");
static_assert(std::is_trivially_copyable_v<StateVisitConfig>, "StateVisitConfig must be POD");
static_assert(std::is_trivially_copyable_v<StateVisitGlobals>, "StateVisitGlobals must be POD");
static_assert(std::is_trivially_copyable_v<StateQueries>, "StateQueries must be POD");
static_assert(std::is_trivially_copyable_v<HideEffectLog>, "HideEffectLog must be POD");
static_assert(std::is_trivially_copyable_v<MarkerLog>, "MarkerLog must be POD");

} // namespace crsim::move
