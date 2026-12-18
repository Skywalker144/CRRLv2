// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/{grid,index}/* @ c82e2d0f (https://github.com/voonhous/crforge)
#pragma once

#include "crsim/core_types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace crsim {

// ============================================================================
// GridEntityState
// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/GridEntityState.java @ c82e2d0f
// ============================================================================
struct GridEntityState {
    static constexpr int32_t STANDING                  = 0;
    static constexpr int32_t MOVING                    = 1;
    static constexpr int32_t ATTACKING                 = 2;
    static constexpr int32_t DASHING                   = 3;
    static constexpr int32_t DEPLOYING                 = 4;
    static constexpr int32_t JUMPING                   = 5;
    static constexpr int32_t SPAWN_PATHFIND            = 6;
    static constexpr int32_t INGAME_PATHFIND           = 7;
    static constexpr int32_t CLONE_SETUP               = 8;
    static constexpr int32_t MORPHING                  = 9;
    static constexpr int32_t CASTING                   = 10;
    static constexpr int32_t WAITING_TO_DEPLOY         = 11;
    static constexpr int32_t FOLLOWING_REMOVED         = 12;
    static constexpr int32_t FOLLOWING_REMOVED_BUILDING = 13;
    static constexpr int32_t COMPONENTS_DISABLED       = 14;
    static constexpr int32_t ROUTE_FOLLOWING_ALTERNATE = 15;
    static constexpr int32_t ABILITY_FOLLOW_UP         = 16;
    static constexpr int32_t MAX_STATE                 = ABILITY_FOLLOW_UP;

    static constexpr int32_t SPEED_ZERO_STATES   = 0x3415;
    static constexpr int32_t FACING_GATE_MASK    = 0x3515;
    static constexpr int32_t AVOIDANCE_GATE_MASK = 0x35ed;
    static constexpr int32_t PUSH_GATE_MASK      = 0x3140;
    static constexpr int32_t DELAY_SKIP_MASK     = 0x850;

    static constexpr bool in_mask(int32_t state, int32_t mask) noexcept {
        return state >= 0 && state <= 13 && ((mask >> state) & 1) != 0;
    }
};

// ============================================================================
// EntityFlags
// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/EntityFlags.java @ c82e2d0f
// ============================================================================
struct EntityFlags {
    static constexpr int32_t TAG_COUNT = 41;
    static const char* const TAGS[TAG_COUNT];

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

    static const EntityFlags& none() noexcept;

    // Resolve all 41 tags using a lookup functor `int32_t(const char* name)` returning row index (< 0 if missing).
    template <typename TagIndexFn>
    static EntityFlags from_tag_lookup(TagIndexFn&& lookup) {
        auto bit = [&](const char* name) -> uint64_t {
            int32_t idx = lookup(name);
            if (idx < 0 || idx >= 64) {
                throw std::invalid_argument("Missing or out-of-range game tag");
            }
            return uint64_t{1} << idx;
        };
        EntityFlags f{};
        f.dashing = bit("DASHING");
        f.charging = bit("CHARGING");
        f.attacking = bit("ATTACKING");
        f.no_move = bit("NO_MOVE");
        f.no_dash = bit("NO_DASH");
        f.no_attack = bit("NO_ATTACK");
        f.lock_target = bit("LOCK_TARGET");
        f.no_spawn_timer = bit("NO_SPAWNTIMER");
        f.no_check_collisions = bit("NO_CHECKCOLLISIONS");
        f.no_check_avoidance = bit("NO_CHECKAVOIDANCE");
        f.no_buffs = bit("NO_BUFFS");
        f.no_pushed_by_enemy = bit("NO_PUSHED_BY_ENEMY");
        f.inactive = bit("INACTIVE");
        f.activating = bit("ACTIVATING");
        f.has_shield = bit("HAS_SHIELD");
        f.hidden = bit("HIDDEN");
        f.ability_disabled = bit("ABILITY_DISABLED");
        f.building_death_spawn_find_location = bit("BUILDING_DEATH_SPAWN_FIND_LOCATION");
        f.ability_postponed = bit("ABILITY_POSTPONED");
        f.no_summon = bit("NO_SUMMON");
        f.no_special_attack = bit("NO_SPECIAL_ATTACK");
        f.has_capture = bit("HAS_CAPTURE");
        f.combat_disabled = bit("COMBAT_DISABLED");
        f.force_is_ground = bit("FORCE_IS_GROUND");
        f.no_pushback = bit("NO_PUSHBACK");
        f.no_damage = bit("NO_DAMAGE");
        f.no_giantbuffer_chef_enchantment = bit("NO_GIANTBUFFER_CHEF_ENCHANTMENT");
        f.force_is_air = bit("FORCE_IS_AIR");
        f.captured = bit("CAPTURED");
        f.disable_physical = bit("DISABLE_PHYSICAL_INTERACTIONS_WITH_OBJECTS");
        f.casting_ability = bit("CASTING_ABILITY");
        f.ability_casted = bit("ABILITY_CASTED");
        f.untargetable = bit("UNTARGETABLE");
        f.no_pushed_by_ally = bit("NO_PUSHED_BY_ALLY");
        f.avoidance_as_obstacle = bit("AVOIDANCE_AS_OBSTACLE");
        f.ability_cooldown_paused = bit("ABILITY_COOLDOWN_PAUSED");
        f.warp = bit("WARP");
        f.no_clone = bit("NO_CLONE");
        f.no_move_allow_attract = bit("NO_MOVE_ALLOW_ATTRACT");
        f.ignore_range_extension_to_keep_target = bit("IGNORE_RANGE_EXTENSION_TO_KEEP_TARGET");
        f.unkillable = bit("UNKILLABLE");
        return f;
    }
};

// ============================================================================
// GridEntity
// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/GridEntity.java @ c82e2d0f
// ============================================================================
struct GridEntity {
    using BesideBuildingFn = bool (*)(const void* ctx, const GridEntity* self);

    int32_t id = 0;
    int32_t side = 0;
    int32_t type = 5;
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
    const EntityFlags* flag_bits = nullptr;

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

    BesideBuildingFn beside_building_fn = nullptr;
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
    bool clone = false;

    constexpr bool occludes_cells() const noexcept {
        return occludes || (occluder && (!movement_component || !moved_since_copy));
    }

    constexpr int32_t z_total() const noexcept {
        return wrap_add(z, height_offset);
    }

    bool beside_another_building() const noexcept {
        return beside_building_fn != nullptr && beside_building_fn(beside_building_ctx, this);
    }

    const EntityFlags& get_flag_bits() const noexcept {
        return flag_bits != nullptr ? *flag_bits : EntityFlags::none();
    }
};

// ============================================================================
// PathfindingGlobals
// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/grid/PathfindingGlobals.java @ c82e2d0f
// ============================================================================
struct PathfindingGlobals {
    // Route search: per-cell costs
    static constexpr int32_t PATHFINDING_DEFAULT_COST      = 8;
    static constexpr int32_t PATHFINDING_ROAD_COST         = 5;
    static constexpr int32_t PATHFINDING_MATCHINGROAD_COST = 5;
    static constexpr int32_t PATHFINDING_WATER_COST        = 7;
    static constexpr int32_t PATHFINDING_BLOCKED_COST      = 50;
    static constexpr int32_t PATHFINDING_BUILDING_COST     = 50;

    // Route search: heuristic and node handling
    static constexpr int32_t PATHFINDING_HEURISTIC_METHOD        = 1;
    static constexpr int32_t PATHFINDING_DEFAULTHEURISTIC_COST   = 5;
    static constexpr bool    PATHFINDING_REFRESH_OPENNODES       = true;
    static constexpr bool    PATHFINDING_REOPEN_CLOSEDNODES      = false;
    static constexpr int32_t PATHFINDING_SAMEPATH_EPSILON        = 3;
    static constexpr bool    NEW_PATHFINDING_CODE                = true;
    static constexpr bool    DISABLE_PATH_LINEID                 = true;

    // Dynamic occlusions
    static constexpr bool PATHFINDING_DYNAMIC_OCCLUSIONS     = true;
    static constexpr bool PATHFINDING_FRIENDLYONLY_OCCLUSIONS = true;

    // Endpoint selection near target
    static constexpr bool KS_POS_TO_TARGET_FLYING_NO_WATER         = true;
    static constexpr bool KS_POS_TO_TARGET_GROUND_AVOID_BUILDINGS  = true;

    // Sight and range
    static constexpr bool    ADD_CHARACTER_RANGE_TO_RADIUS                 = true;
    static constexpr int32_t EXTRA_SIGHT_RANGE_TO_BUILDING                 = 0;
    static constexpr int32_t EXTRA_SIGHT_RANGE_TO_CROWN_TOWERS             = 2000;
    static constexpr int32_t LOGIC_RANGE_EXTENSION_TO_KEEP_TARGET          = 25;
    static constexpr int32_t LOGIC_CHARACTER_CONTINUOUS_DAMAGE_ATTACK_CLOSER = 500;
    static constexpr int32_t ATTACK_FINISH_TIME_MS                         = 250;

    // Movement and target selection rules
    static constexpr bool LOGIC_SPAWN_PATHFIND_REACHED_RADIUS_FROM_SPEED  = true;
    static constexpr bool LOGIC_TOUCHDOWN_RESTRICTED_SIDE_MOVEMENT        = true;
    static constexpr bool LOGIC_PATHFIND_BACKWARDS_TRY_KEEP_TARGET        = true;
    static constexpr bool LOGIC_XPOS_BASED_TOWER_TARGETING                = true;
    static constexpr bool LOGIC_DEFAULT_TARGET_USE_LANE_ID                = false;
    static constexpr bool LOGIC_PRINCESS_TOWERS_ALWAYS_AS_DEFAULT_TARGET  = true;
};

// ============================================================================
// CellCosts
// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/grid/CellCosts.java @ c82e2d0f
// ============================================================================
struct CellCosts {
    int32_t water_cost         = PathfindingGlobals::PATHFINDING_WATER_COST;
    int32_t blocked_cost       = PathfindingGlobals::PATHFINDING_BLOCKED_COST;
    int32_t building_cost      = PathfindingGlobals::PATHFINDING_BUILDING_COST;
    int32_t default_cost       = PathfindingGlobals::PATHFINDING_DEFAULT_COST;
    int32_t road_cost          = PathfindingGlobals::PATHFINDING_ROAD_COST;
    int32_t matching_road_cost = PathfindingGlobals::PATHFINDING_MATCHINGROAD_COST;

    static constexpr CellCosts standard() noexcept {
        return CellCosts{
            PathfindingGlobals::PATHFINDING_WATER_COST,
            PathfindingGlobals::PATHFINDING_BLOCKED_COST,
            PathfindingGlobals::PATHFINDING_BUILDING_COST,
            PathfindingGlobals::PATHFINDING_DEFAULT_COST,
            PathfindingGlobals::PATHFINDING_ROAD_COST,
            PathfindingGlobals::PATHFINDING_MATCHINGROAD_COST
        };
    }
};

// ============================================================================
// Arena Routing Grid Capacities
// ============================================================================
inline constexpr int32_t STANDARD_GRID_WIDTH  = 36;
inline constexpr int32_t STANDARD_GRID_HEIGHT = 64;
inline constexpr int32_t MAX_GRID_CELLS       = STANDARD_GRID_WIDTH * STANDARD_GRID_HEIGHT; // 2304
inline constexpr int32_t MAX_FOOTPRINTS       = 96;

struct RoadCell {
    int16_t col = 0;
    int16_t row = 0;
    uint8_t road_id = 0;
    uint8_t pad = 0;
};

// ============================================================================
// TileMap & TileMapLoader
// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/grid/{TileMap,TileMapLoader,TileLookup,WaterTest}.java @ c82e2d0f
// ============================================================================
struct TileMap {
    static constexpr int32_t CELL_UNITS        = 500;
    static constexpr int32_t ROUTING_BITS_MASK = 0x7f;
    static constexpr int32_t ROAD_ID_MASK      = 0x3;
    static constexpr int32_t NOT_PLACEABLE_BIT = 1 << 4;
    static constexpr int32_t WATER_BIT         = 1 << 5;
    static constexpr int32_t BLOCKED_BIT       = 1 << 6;

    int32_t width = 0;
    int32_t height = 0;
    int32_t road_count = 0;
    uint8_t cell_bits[MAX_GRID_CELLS] = {};
    RoadCell road_cells[MAX_GRID_CELLS] = {};

    TileMap() = default;
    TileMap(int32_t w, int32_t h, const int32_t* raw_values, int32_t raw_count);

    void init(int32_t w, int32_t h, const int32_t* raw_values, int32_t raw_count);

    static const TileMap& standard_1v1() noexcept;

    constexpr int32_t width_units() const noexcept { return width * CELL_UNITS; }
    constexpr int32_t height_units() const noexcept { return height * CELL_UNITS; }

    constexpr bool contains(int32_t col, int32_t row) const noexcept {
        return col >= 0 && row >= 0 && col < width && row < height;
    }

    int32_t bits(int32_t col, int32_t row) const {
        if (!contains(col, row)) {
            throw std::out_of_range("Cell is outside the tile map");
        }
        return static_cast<int32_t>(cell_bits[row * width + col]);
    }

    constexpr int32_t bits_unchecked(int32_t col, int32_t row) const noexcept {
        return static_cast<int32_t>(cell_bits[row * width + col]);
    }

    constexpr int32_t index(int32_t col, int32_t row) const noexcept {
        return row * width + col;
    }

    constexpr int32_t col_of(int32_t idx) const noexcept { return idx % width; }
    constexpr int32_t row_of(int32_t idx) const noexcept { return idx / width; }

    int32_t road_id(int32_t col, int32_t row) const { return bits(col, row) & ROAD_ID_MASK; }
    bool is_water(int32_t col, int32_t row) const { return (bits(col, row) & WATER_BIT) != 0; }
    bool is_not_placeable(int32_t col, int32_t row) const { return (bits(col, row) & NOT_PLACEABLE_BIT) != 0; }
    bool is_blocked(int32_t col, int32_t row) const { return (bits(col, row) & BLOCKED_BIT) != 0; }
};

struct TileMapLoader {
    static TileMap parse_text(const char* text, const char* source_name = "<memory>");
    static TileMap load_file(const char* file_path);
};

// ============================================================================
// CellGrid
// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/grid/CellGrid.java @ c82e2d0f
// ============================================================================
struct CellGrid {
    static constexpr int32_t SIDES = 2;

    const TileMap* tile_map = nullptr;
    int32_t width = 0;
    int32_t height = 0;
    bool dynamic_occlusions_enabled = PathfindingGlobals::PATHFINDING_DYNAMIC_OCCLUSIONS;
    int32_t building_cost = PathfindingGlobals::PATHFINDING_BUILDING_COST;

    int16_t overlays[2][MAX_GRID_CELLS] = {};
    uint8_t current_idx = 0;

    int32_t hash[SIDES] = {0, 0};
    int32_t changed[SIDES] = {0, 0};
    int32_t change_flags[SIDES] = {0, 0};

    int32_t footprints[MAX_FOOTPRINTS] = {};
    int32_t footprint_count = 0;
    int32_t footprint_counter = 0;
    int32_t active = 0;

    CellGrid() = default;
    CellGrid(const TileMap& map,
             bool dynamic_occlusions = PathfindingGlobals::PATHFINDING_DYNAMIC_OCCLUSIONS,
             int32_t building_cost_val = PathfindingGlobals::PATHFINDING_BUILDING_COST) noexcept {
        init(map, dynamic_occlusions, building_cost_val);
    }

    void init(const TileMap& map,
              bool dynamic_occlusions = PathfindingGlobals::PATHFINDING_DYNAMIC_OCCLUSIONS,
              int32_t building_cost_val = PathfindingGlobals::PATHFINDING_BUILDING_COST) noexcept;

    constexpr int32_t dynamic_enabled() const noexcept { return dynamic_occlusions_enabled ? 1 : 0; }

    int32_t tiles(int32_t col, int32_t row) const { return tile_map->bits(col, row); }
    int32_t tiles_unchecked(int32_t col, int32_t row) const noexcept {
        return tile_map->bits_unchecked(col, row);
    }

    int32_t water(int32_t col, int32_t row) const { return (tile_map->bits(col, row) >> 5) & 1; }
    int32_t water_unchecked(int32_t col, int32_t row) const noexcept {
        return (tile_map->bits_unchecked(col, row) >> 5) & 1;
    }

    constexpr int32_t index(int32_t col, int32_t row) const noexcept { return row * width + col; }

    int16_t* current() noexcept { return overlays[current_idx]; }
    const int16_t* current() const noexcept { return overlays[current_idx]; }
    int16_t* previous() noexcept { return overlays[current_idx ^ 1u]; }
    const int16_t* previous() const noexcept { return overlays[current_idx ^ 1u]; }

    void copy_change_flags() noexcept {
        change_flags[0] = changed[0];
        change_flags[1] = changed[1];
    }

    void swap() noexcept {
        current_idx ^= 1u;
        std::memset(overlays[current_idx], 0,
                    sizeof(int16_t) * static_cast<size_t>(width * height));
    }
};

// ============================================================================
// CellCostField & GridCellCostLookup
// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/grid/{CellCostField,CellCostLookup}.java @ c82e2d0f
// ============================================================================
struct GridCellCostLookup {
    const CellGrid* grid = nullptr;
    CellCosts costs = CellCosts::standard();
    int32_t state = GridEntityState::MOVING;
    int32_t lane = 0;
    bool water_permission = false;
    bool alternate_water_permission = false;

    int32_t operator()(int32_t col, int32_t row) const noexcept;
    int32_t cost(int32_t col, int32_t row) const noexcept { return (*this)(col, row); }
};

struct CellCostField {
    static constexpr bool is_pathfinding_state(int32_t state) noexcept {
        return state == GridEntityState::SPAWN_PATHFIND
            || state == GridEntityState::INGAME_PATHFIND
            || state == GridEntityState::ROUTE_FOLLOWING_ALTERNATE;
    }

    static constexpr int32_t cell_cost(
        int32_t width,
        int32_t height,
        int32_t col,
        int32_t row,
        int32_t tile_bits,
        const CellCosts& costs,
        bool entity_present,
        bool water_permission,
        bool alternate_water_permission,
        int32_t state,
        int32_t lane,
        bool dynamic_active,
        int32_t occlusion_cost) noexcept {
        if (col < 0 || row < 0 || col >= width || row >= height) {
            return -1;
        }
        if ((tile_bits & TileMap::WATER_BIT) != 0) {
            bool may_enter_water = entity_present && (water_permission || alternate_water_permission);
            return may_enter_water ? costs.water_cost : costs.blocked_cost;
        }
        if ((tile_bits & TileMap::BLOCKED_BIT) != 0) {
            return costs.blocked_cost;
        }
        if (entity_present && is_pathfinding_state(state)) {
            return costs.default_cost;
        }
        int32_t road_id = tile_bits & TileMap::ROAD_ID_MASK;
        int32_t cost = (road_id != 0)
            ? ((entity_present && lane == road_id) ? costs.matching_road_cost : costs.road_cost)
            : costs.default_cost;
        return dynamic_active ? (cost > occlusion_cost ? cost : occlusion_cost) : cost;
    }

    static constexpr GridCellCostLookup cost_lookup(
        const CellGrid& grid,
        const CellCosts& costs,
        int32_t state,
        int32_t lane,
        bool water_permission,
        bool alternate_water_permission) noexcept {
        return GridCellCostLookup{
            &grid, costs, state, lane, water_permission, alternate_water_permission
        };
    }

    static void cost_field(
        const CellGrid& grid,
        const CellCosts& costs,
        int32_t state,
        int32_t lane,
        bool water_permission,
        bool alternate_water_permission,
        int32_t* out_field,
        int32_t out_len);
};

inline int32_t GridCellCostLookup::operator()(int32_t col, int32_t row) const noexcept {
    int32_t w = grid->width;
    int32_t h = grid->height;
    bool inside = col >= 0 && row >= 0 && col < w && row < h;
    int32_t tile_bits = inside ? grid->tiles_unchecked(col, row) : 0;
    int32_t occlusion_cost = inside ? grid->current()[row * w + col] : 0;
    return CellCostField::cell_cost(
        w, h, col, row, tile_bits, costs, true,
        water_permission, alternate_water_permission,
        state, lane, grid->active != 0, occlusion_cost);
}

// ============================================================================
// CellTests
// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/grid/CellTests.java @ c82e2d0f
// ============================================================================
struct CellTests {
    static constexpr int32_t STANDING_REJECT_BITS = TileMap::NOT_PLACEABLE_BIT | TileMap::BLOCKED_BIT;

    static int32_t overlay_blocks(const CellGrid& grid, int32_t col, int32_t row) noexcept {
        if (col < 0 || row < 0) {
            return 0;
        }
        if (grid.dynamic_enabled() == 0) {
            return 0;
        }
        if (col >= grid.width || row >= grid.height) {
            return 0;
        }
        int32_t value = grid.current()[grid.width * row + col];
        return value >= grid.building_cost ? 1 : 0;
    }

    static int32_t cell_blocked(const CellGrid& grid, int32_t world_x, int32_t world_y) noexcept {
        if (world_x < 0 || world_y < 0) {
            return 1;
        }
        if (grid.width * TileMap::CELL_UNITS <= world_x ||
            grid.height * TileMap::CELL_UNITS <= world_y) {
            return 1;
        }
        int32_t col = world_x / TileMap::CELL_UNITS;
        int32_t row = world_y / TileMap::CELL_UNITS;
        int32_t bits = grid.tiles_unchecked(col, row);
        if ((bits & STANDING_REJECT_BITS) != 0) {
            return 1;
        }
        return (bits & TileMap::WATER_BIT) != 0 ? 1 : 0;
    }
};

// ============================================================================
// FootprintOverlay (BuildingOverlay)
// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/grid/FootprintOverlay.java @ c82e2d0f
// ============================================================================
struct FootprintOverlay {
    static constexpr int32_t ROUTING_ENTITY_TYPE = 5;
    static constexpr int32_t SIDES               = 2;
    static constexpr int32_t HASH_ROTATION       = 31;
    static constexpr int32_t HASH_ID_OFFSET      = 9;

    static constexpr int32_t pack_footprint(
        int32_t first_col, int32_t last_col, int32_t first_row, int32_t last_row) noexcept {
        uint32_t u = (static_cast<uint32_t>(last_col) << 16)
                   | (static_cast<uint32_t>(first_col) << 24)
                   | (static_cast<uint32_t>(first_row) << 8)
                   | static_cast<uint32_t>(last_row);
        return static_cast<int32_t>(u);
    }

    static constexpr int32_t footprint_first_col(int32_t packed) noexcept {
        return static_cast<int32_t>((static_cast<uint32_t>(packed) >> 24) & 0xffu);
    }
    static constexpr int32_t footprint_last_col(int32_t packed) noexcept {
        return static_cast<int32_t>((static_cast<uint32_t>(packed) >> 16) & 0xffu);
    }
    static constexpr int32_t footprint_first_row(int32_t packed) noexcept {
        return static_cast<int32_t>((static_cast<uint32_t>(packed) >> 8) & 0xffu);
    }
    static constexpr int32_t footprint_last_row(int32_t packed) noexcept {
        return static_cast<int32_t>(static_cast<uint32_t>(packed) & 0xffu);
    }

    static std::optional<int32_t> rasterize(
        CellGrid& grid, int32_t x, int32_t y, int32_t half_width, int32_t half_height, int32_t cost) noexcept;

    // Builds overlay from pointer array (creation order). Stamped footprints live in grid.footprints[0..grid.footprint_count-1].
    static void build_overlay(CellGrid& grid, const GridEntity* const* entities, int32_t entity_count) noexcept;

    // Builds overlay from contiguous entity array (creation order).
    static void build_overlay(CellGrid& grid, const GridEntity* entities, int32_t entity_count) noexcept;
};

// ============================================================================
// LaneAssignment
// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/grid/LaneAssignment.java @ c82e2d0f
// ============================================================================
struct LaneAssignment {
    static int32_t nearest_road(const RoadCell* roads, int32_t road_count, int32_t col, int32_t row) noexcept;

    static int32_t lane(const RoadCell* roads, int32_t road_count, int32_t half_source,
                        int32_t x, int32_t y, int32_t reference_x, int32_t flag) noexcept;

    static int32_t lane(const TileMap& map, int32_t x, int32_t y,
                        int32_t reference_x, int32_t flag) noexcept {
        return lane(map.road_cells, map.road_count, map.width, x, y, reference_x, flag);
    }

    static int32_t nearest_road(const TileMap& map, int32_t col, int32_t row) noexcept {
        return nearest_road(map.road_cells, map.road_count, col, row);
    }

    // Zero-heap templated overloads for arbitrary synthetic TileLookup(col, row) -> bits
    template <typename TileLookupFn>
    static int32_t nearest_road(int32_t width, int32_t height, int32_t col, int32_t row,
                                TileLookupFn&& tiles) noexcept {
        int32_t best = 0;
        int32_t best_dist = INT32_MAX_VAL;
        for (int32_t scan_col = 0; scan_col < width; ++scan_col) {
            for (int32_t scan_row = 0; scan_row < height; ++scan_row) {
                int32_t road_id = tiles(scan_col, scan_row) & TileMap::ROAD_ID_MASK;
                if (road_id < 1) {
                    continue;
                }
                int32_t dx = wrap_sub(scan_col, col);
                int32_t dy = wrap_sub(scan_row, row);
                int32_t dist = wrap_add(wrap_mul(dy, dy), wrap_mul(dx, dx));
                if (dist < best_dist) {
                    best = road_id;
                    best_dist = dist;
                }
            }
        }
        return best;
    }

    template <typename TileLookupFn>
    static int32_t lane(int32_t width, int32_t height, int32_t half_source,
                        int32_t x, int32_t y, int32_t reference_x, int32_t flag,
                        TileLookupFn&& tiles) noexcept {
        if (width < 1) {
            return 0;
        }
        int32_t col = fixed::div(x, TileMap::CELL_UNITS);
        int32_t row = fixed::div(y, TileMap::CELL_UNITS);
        if (reference_x == -1 || (flag & 1) != 0) {
            return nearest_road(width, height, col, row, tiles);
        }
        int32_t shifted_col = fixed::div(wrap_add(x, 5), TileMap::CELL_UNITS);
        int32_t reference_col = fixed::div(reference_x, TileMap::CELL_UNITS);
        int32_t half = fixed::div(half_source, 2);

        int32_t nearest_to_pos = 0;
        int32_t dist_to_pos = INT32_MAX_VAL;
        int32_t nearest_to_ref = -1;
        int32_t dist_to_ref = INT32_MAX_VAL;
        bool opposite_halves = false;

        for (int32_t scan_col = 0; scan_col < width; ++scan_col) {
            for (int32_t scan_row = 0; scan_row < height; ++scan_row) {
                int32_t road_id = tiles(scan_col, scan_row) & TileMap::ROAD_ID_MASK;
                if (road_id < 1) {
                    continue;
                }
                int32_t dy = wrap_sub(scan_row, row);
                int32_t dy2 = wrap_mul(dy, dy);
                int32_t dx_ref = wrap_sub(scan_col, reference_col);
                int32_t dx_pos = wrap_sub(scan_col, col);
                int32_t dist_from_ref = wrap_add(dy2, wrap_mul(dx_ref, dx_ref));
                int32_t dist_from_pos = wrap_add(dy2, wrap_mul(dx_pos, dx_pos));
                if (dist_from_ref < dist_to_ref) {
                    nearest_to_ref = road_id;
                    dist_to_ref = dist_from_ref;
                }
                bool closer = dist_from_pos <= dist_to_pos;
                if (dist_from_pos < dist_to_pos) {
                    nearest_to_pos = road_id;
                    dist_to_pos = dist_from_pos;
                }
                if (closer && !opposite_halves) {
                    if (reference_x > x) {
                        opposite_halves = reference_col > half && shifted_col <= half;
                    } else if (reference_x == x) {
                        opposite_halves = false;
                    } else {
                        opposite_halves = reference_col < half && shifted_col >= half;
                    }
                }
            }
        }
        if (opposite_halves && nearest_to_pos == nearest_to_ref) {
            if (nearest_to_ref == 1) return 2;
            return nearest_to_ref == 2 ? 1 : nearest_to_ref;
        }
        return nearest_to_pos;
    }
};

// ============================================================================
// ReferenceEndpoint
// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/grid/{ReferenceEndpoint,CellPredicate,CellVisitor,TargetDistanceSquared}.java @ c82e2d0f
// ============================================================================
struct EndpointDestination {
    int32_t x = 0;
    int32_t y = 0;
    bool fallback = false;
};

struct NoOpCellVisitor {
    constexpr void operator()(int32_t, int32_t) const noexcept {}
};

struct EveryCellInBounds {
    int32_t width = 0;
    int32_t height = 0;
    constexpr int32_t operator()(int32_t col, int32_t row) const noexcept {
        return (col >= 0 && row >= 0 && col < width && row < height) ? 1 : 0;
    }
};

struct ReferenceEndpoint {
    static constexpr int32_t RANK_PLAIN   = 2;
    static constexpr int32_t RANK_AVOIDED = 1;

    static constexpr EveryCellInBounds every_cell_in_bounds(int32_t width, int32_t height) noexcept {
        return EveryCellInBounds{width, height};
    }

    static constexpr int32_t unpack_col(int32_t packed) noexcept { return packed >> 16; }
    static constexpr int32_t unpack_row(int32_t packed) noexcept { return packed & 0xffff; }

    static constexpr EndpointDestination reference_endpoint_and_fallback(
        int32_t packed, int32_t target_world_x, int32_t target_world_y) noexcept {
        if (packed < 0) {
            return EndpointDestination{target_world_x, target_world_y, true};
        }
        return EndpointDestination{unpack_col(packed), unpack_row(packed), false};
    }

    template <typename AcceptedFn, typename TargetDistSqFn, typename WaterFn, typename OverlayFn,
              typename VisitorFn = NoOpCellVisitor>
    static int32_t select_endpoint(
        int32_t width,
        int32_t height,
        int32_t unit_x,
        int32_t unit_y,
        int32_t target_col,
        int32_t target_row,
        int32_t range,
        bool avoidance_rule_flag,
        bool flying_no_water,
        bool ground_avoid_buildings,
        AcceptedFn&& accepted,
        TargetDistSqFn&& target_dist_sq,
        WaterFn&& water_bit,
        OverlayFn&& overlay_blocked,
        VisitorFn&& visitor = NoOpCellVisitor{}) {
        int32_t extent = fixed::div(range, TileMap::CELL_UNITS) + 1;
        int32_t low_col = std::max(target_col - extent, int32_t{0});
        int32_t high_col = std::min(target_col + extent, width - 1);
        int32_t low_row = std::max(target_row - extent, int32_t{0});
        int32_t high_row = std::min(target_row + extent, height - 1);
        bool use_water_rank = !avoidance_rule_flag || !flying_no_water;
        bool use_overlay_rank = !avoidance_rule_flag && ground_avoid_buildings;
        bool left_to_right = unit_x < width * (TileMap::CELL_UNITS / 2);
        int32_t range_sq = wrap_mul(range, range);

        int32_t best = -1;
        int32_t best_rank = 0;
        int32_t best_distance = INT32_MAX_VAL;

        for (int32_t row = low_row; row <= high_row; ++row) {
            int32_t columns = high_col - low_col + 1;
            for (int32_t step = 0; step < columns; ++step) {
                int32_t col = left_to_right ? (low_col + step) : (high_col - step);
                visitor(col, row);
                if (accepted(col, row) == 0) {
                    continue;
                }
                int32_t centre_x = col * TileMap::CELL_UNITS + TileMap::CELL_UNITS / 2;
                int32_t centre_y = row * TileMap::CELL_UNITS + TileMap::CELL_UNITS / 2;
                int32_t dx = wrap_sub(centre_x, unit_x);
                int32_t dy = wrap_sub(centre_y, unit_y);
                int32_t distance = wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy));
                if (best_rank == RANK_PLAIN && distance >= best_distance) {
                    continue;
                }
                if (target_dist_sq(centre_x, centre_y) > range_sq) {
                    continue;
                }
                int32_t rank;
                if (use_water_rank) {
                    if (water_bit(col, row) != 0) {
                        rank = RANK_AVOIDED;
                    } else if (use_overlay_rank && overlay_blocked(col, row) != 0) {
                        rank = RANK_AVOIDED;
                    } else {
                        rank = RANK_PLAIN;
                    }
                } else {
                    rank = (use_overlay_rank && overlay_blocked(col, row) != 0)
                               ? RANK_AVOIDED
                               : RANK_PLAIN;
                }
                if (rank > best_rank || (rank == best_rank && distance < best_distance)) {
                    best = static_cast<int32_t>(
                        (static_cast<uint32_t>(col) << 16) |
                        (static_cast<uint32_t>(row) & 0xffffu));
                    best_rank = rank;
                    best_distance = distance;
                }
            }
        }
        if (best_distance == INT32_MAX_VAL) {
            return -1;
        }
        // Offered once more as in crforge (side-effect compatibility)
        (void)accepted(best >> 16, best & 0xffff);
        return best;
    }

    // Standard CellGrid convenience overload matching GridMovementQueries::endpoint()
    static int32_t select_endpoint(
        const CellGrid& grid,
        int32_t unit_x,
        int32_t unit_y,
        int32_t ref_x,
        int32_t ref_y,
        int32_t ref_col,
        int32_t ref_row,
        int32_t range,
        bool is_air) noexcept {
        return select_endpoint(
            grid.width,
            grid.height,
            unit_x,
            unit_y,
            ref_col,
            ref_row,
            range,
            is_air,
            PathfindingGlobals::KS_POS_TO_TARGET_FLYING_NO_WATER,
            PathfindingGlobals::KS_POS_TO_TARGET_GROUND_AVOID_BUILDINGS,
            every_cell_in_bounds(grid.width, grid.height),
            [ref_x, ref_y](int32_t cx, int32_t cy) noexcept {
                return fixed::squared_distance(ref_x, ref_y, cx, cy);
            },
            [&grid](int32_t col, int32_t row) noexcept {
                return grid.water_unchecked(col, row);
            },
            [&grid](int32_t col, int32_t row) noexcept {
                return CellTests::overlay_blocks(grid, col, row);
            });
    }
};

// ============================================================================
// Relocation
// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/grid/Relocation.java @ c82e2d0f
// ============================================================================
struct Relocation {
    static constexpr int32_t EDGE_MARGIN       = 250;
    static constexpr int32_t ROW_SPAN          = 5;
    static constexpr int32_t COLUMN_SCAN_START = -5500;
    static constexpr int32_t COLUMN_RECENTRE   = 3250;

    static constexpr int32_t pack(int32_t x, int32_t y) noexcept {
        return static_cast<int32_t>(
            (static_cast<uint32_t>(x) & 0xffffffffu) |
            (static_cast<uint32_t>(y) << 16));
    }

    static constexpr int32_t unpack_x(int32_t packed) noexcept { return packed & 0xffff; }
    static constexpr int32_t unpack_y(int32_t packed) noexcept { return packed >> 16; }

    template <typename WaterFn>
    static int32_t relocate(int32_t width, int32_t height, int32_t x, int32_t y,
                            int32_t reference_y, WaterFn&& water) {
        int32_t clamped_x = std::min(std::max(x, EDGE_MARGIN), width * TileMap::CELL_UNITS - EDGE_MARGIN);
        int32_t clamped_y = std::min(std::max(y, EDGE_MARGIN), height * TileMap::CELL_UNITS - EDGE_MARGIN);
        int32_t start_col = fixed::div(clamped_x, TileMap::CELL_UNITS);
        int32_t start_row = fixed::div(clamped_y, TileMap::CELL_UNITS);
        if ((water(start_col, start_row) & 1) == 0) {
            return pack(clamped_x, clamped_y);
        }

        int32_t first_row_offset;
        int32_t last_row_offset;
        if (reference_y == -1) {
            first_row_offset = -ROW_SPAN;
            last_row_offset = ROW_SPAN;
        } else if (clamped_y < reference_y) {
            first_row_offset = 1;
            last_row_offset = ROW_SPAN;
        } else {
            first_row_offset = -ROW_SPAN;
            last_row_offset = clamped_y > reference_y ? 0 : ROW_SPAN;
        }

        int32_t best = INT32_MAX_VAL;
        int32_t best_x = clamped_x;
        int32_t best_y = clamped_y;
        int32_t max_x = width * TileMap::CELL_UNITS;
        int32_t max_y = height * TileMap::CELL_UNITS;

        for (int32_t row_offset = first_row_offset; row_offset <= last_row_offset; ++row_offset) {
            int32_t candidate_y = row_offset * TileMap::CELL_UNITS + clamped_y + EDGE_MARGIN;
            if (candidate_y < 0) {
                continue;
            }
            int32_t dy = candidate_y - clamped_y;
            int32_t candidate_row = candidate_y / TileMap::CELL_UNITS;
            for (int32_t dx = COLUMN_SCAN_START; dx < 0; dx += TileMap::CELL_UNITS) {
                int32_t candidate_x = clamped_x + dx + COLUMN_RECENTRE;
                if (candidate_x < 0) {
                    continue;
                }
                if (candidate_x >= max_x || candidate_y >= max_y) {
                    continue;
                }
                if ((water(candidate_x / TileMap::CELL_UNITS, candidate_row) & 1) != 0) {
                    continue;
                }
                int32_t dist = fixed::approx_distance(dx + COLUMN_RECENTRE, dy);
                if (dist < best) {
                    best = dist;
                    best_y = candidate_y;
                    best_x = candidate_x;
                }
            }
        }
        return pack(best_x, best_y);
    }

    static int32_t relocate(const CellGrid& grid, int32_t x, int32_t y, int32_t reference_y = -1) noexcept {
        return relocate(grid.width, grid.height, x, y, reference_y,
                        [&grid](int32_t c, int32_t r) noexcept { return grid.water_unchecked(c, r); });
    }
};

// ============================================================================
// Route (zero-heap fixed-capacity POD, destination-first)
// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/grid/Route.java @ c82e2d0f
// ============================================================================
struct Route {
    static constexpr int32_t MAX_ROUTE_NODES = 256;

    int16_t nodes[MAX_ROUTE_NODES] = {};
    int32_t count = 0;

    Route() = default;

    static Route of(std::initializer_list<int32_t> goal_first_nodes) {
        Route r;
        for (int32_t n : goal_first_nodes) {
            r.add(n);
        }
        return r;
    }

    constexpr int32_t size() const noexcept { return count; }
    constexpr bool empty() const noexcept { return count == 0; }

    int32_t get(int32_t index) const {
        if (index < 0 || index >= count) {
            throw std::out_of_range("Route index out of bounds");
        }
        return static_cast<int32_t>(nodes[index]);
    }

    constexpr int32_t get_unchecked(int32_t index) const noexcept {
        return static_cast<int32_t>(nodes[index]);
    }

    int32_t last() const {
        if (count == 0) {
            throw std::logic_error("Route is empty");
        }
        return static_cast<int32_t>(nodes[count - 1]);
    }

    constexpr int32_t last_unchecked() const noexcept {
        return static_cast<int32_t>(nodes[count - 1]);
    }

    void set(int32_t index, int32_t node) {
        if (index < 0 || index >= count) {
            throw std::out_of_range("Route index out of bounds");
        }
        nodes[index] = static_cast<int16_t>(node);
    }

    void add(int32_t node) {
        if (count >= MAX_ROUTE_NODES) {
            throw std::length_error("Route capacity exceeded");
        }
        nodes[count++] = static_cast<int16_t>(node);
    }

    int32_t pop() {
        if (count == 0) {
            throw std::logic_error("Route is empty");
        }
        return static_cast<int32_t>(nodes[--count]);
    }

    void clear() noexcept { count = 0; }

    void copy_from(const Route& other) noexcept {
        count = other.count;
        if (count > 0) {
            std::memcpy(nodes, other.nodes, sizeof(int16_t) * static_cast<size_t>(count));
        }
    }

    bool operator==(const Route& o) const noexcept {
        if (count != o.count) return false;
        for (int32_t i = 0; i < count; ++i) {
            if (nodes[i] != o.nodes[i]) return false;
        }
        return true;
    }

    bool operator!=(const Route& o) const noexcept { return !(*this == o); }

    int32_t hash_code() const noexcept {
        int32_t h = 1;
        for (int32_t i = 0; i < count; ++i) {
            h = wrap_add(wrap_mul(31, h), static_cast<int32_t>(nodes[i]));
        }
        return h;
    }
};

// ============================================================================
// RouteSearchHeap (exact tie-break binary heap over external priority array)
// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/grid/RouteSearchHeap.java @ c82e2d0f
// ============================================================================
struct RouteSearchHeap {
    static constexpr int32_t MAX_NODES = MAX_GRID_CELLS;

    int16_t nodes[MAX_NODES] = {};
    int16_t pos[MAX_NODES] = {};
    int32_t count = 0;

    void clear() noexcept { count = 0; }
    constexpr int32_t size() const noexcept { return count; }
    constexpr bool empty() const noexcept { return count == 0; }
    constexpr int32_t peek() const noexcept { return static_cast<int32_t>(nodes[0]); }

    void append(int32_t node) noexcept {
        pos[node] = static_cast<int16_t>(count);
        nodes[count++] = static_cast<int16_t>(node);
    }

    void add(int32_t node, const int32_t* priority) noexcept {
        append(node);
        sift_up(count - 1, priority);
    }

    void sift_up(int32_t index, const int32_t* priority) noexcept {
        int32_t i = index;
        const int16_t moving = nodes[i];
        const int32_t moving_p = priority[moving];
        while (i > 0) {
            int32_t parent = (i - 1) >> 1;
            int16_t parent_node = nodes[parent];
            if (moving_p >= priority[parent_node]) {
                break;
            }
            nodes[i] = parent_node;
            pos[parent_node] = static_cast<int16_t>(i);
            i = parent;
        }
        nodes[i] = moving;
        pos[moving] = static_cast<int16_t>(i);
    }

    constexpr int32_t index_of_fast(int32_t node) const noexcept {
        return static_cast<int32_t>(pos[node]);
    }

    int32_t index_of(int32_t node) const {
        if (node >= 0 && node < MAX_NODES) {
            int32_t p = static_cast<int32_t>(pos[node]);
            if (p >= 0 && p < count && nodes[p] == static_cast<int16_t>(node)) {
                return p;
            }
        }
        int16_t target = static_cast<int16_t>(node);
        for (int32_t i = 0; i < count; ++i) {
            if (nodes[i] == target) {
                return i;
            }
        }
        throw std::logic_error("Node is not in the heap");
    }

    int32_t pop(const int32_t* priority) noexcept {
        int32_t top = static_cast<int32_t>(nodes[0]);
        int16_t last = nodes[--count];
        if (count > 0) {
            nodes[0] = last;
            pos[last] = 0;
            sift_down(priority);
        }
        return top;
    }

private:
    void sift_down(const int32_t* priority) noexcept {
        int32_t i = 0;
        const int16_t moving = nodes[0];
        const int32_t moving_p = priority[moving];
        while (true) {
            int32_t left = (i << 1) + 1;
            if (left >= count) {
                break;
            }
            int32_t right = left + 1;
            int32_t best = i;
            int32_t best_p = moving_p;
            // Right child examined first so equal children favor the right child.
            if (right < count) {
                int32_t rp = priority[nodes[right]];
                if (best_p > rp) {
                    best = right;
                    best_p = rp;
                }
            }
            int32_t lp = priority[nodes[left]];
            if (best_p > lp) {
                best = left;
            }
            if (best == i) {
                break;
            }
            int16_t child = nodes[best];
            nodes[i] = child;
            pos[child] = static_cast<int16_t>(i);
            i = best;
        }
        nodes[i] = moving;
        pos[moving] = static_cast<int16_t>(i);
    }
};

// ============================================================================
// RouteSearchBuffers, RouteSearchResult & RouteSearch
// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/grid/{RouteSearch,RouteSearchResult}.java @ c82e2d0f
// ============================================================================
struct RouteSearchBuffers {
    uint16_t node_tag[MAX_GRID_CELLS] = {};
    uint32_t cost_tag[MAX_GRID_CELLS] = {};
    int16_t parents[MAX_GRID_CELLS] = {};
    int32_t carried[MAX_GRID_CELLS] = {};
    int32_t priority[MAX_GRID_CELLS] = {};
    int32_t cost_field[MAX_GRID_CELLS] = {};
    RouteSearchHeap heap;
    uint16_t current_gen = 0;
    uint32_t current_cost_gen = 0;

    void prepare() noexcept {
        if (current_gen >= 65520u) {
            std::memset(node_tag, 0, sizeof(node_tag));
            current_gen = 0;
        }
        current_gen = static_cast<uint16_t>(current_gen + 4u);
        if (current_cost_gen >= 0xFFFFFFF0u) {
            std::memset(cost_tag, 0, sizeof(cost_tag));
            current_cost_gen = 0;
        }
        current_cost_gen += 4u;
        heap.clear();
    }

    // Fast prepare for route_into (only touches node_tag generation + heap.clear)
    void prepare_fast() noexcept {
        if (current_gen >= 65520u) {
            std::memset(node_tag, 0, sizeof(node_tag));
            current_gen = 0;
        }
        current_gen = static_cast<uint16_t>(current_gen + 4u);
        heap.clear();
    }
};

struct RouteSearchResult {
    static constexpr int32_t NEW_NODES       = 0;
    static constexpr int32_t REFRESHED_NODES = 1;
    static constexpr int32_t REOPENED_NODES  = 2;
    static constexpr int32_t PEAK_OPEN_NODES = 3;

    Route route;
    int32_t counters[4] = {0, 0, 0, 0};
    int32_t remaining_budget = 0;
};

struct RouteSearch {
    static constexpr int32_t NEIGHBOURS[8][3] = {
        { 0, -1, 10},
        { 0,  1, 10},
        {-1,  0, 10},
        { 1,  0, 10},
        {-1, -1, 14},
        {-1,  1, 14},
        { 1,  1, 14},
        { 1, -1, 14}
    };

    static constexpr int32_t UNVISITED = 0;
    static constexpr int32_t OPEN      = 1;
    static constexpr int32_t CLOSED    = 2;

    static inline int32_t heuristic_inline(
        int32_t dx, int32_t dy, int32_t method, bool accumulated_heuristic) noexcept {
        if (method == 1 && !accumulated_heuristic) {
            int32_t ax = java_abs(dx);
            int32_t ay = java_abs(dy);
            int32_t hi = ax > ay ? ax : ay;
            int32_t lo = ax < ay ? ax : ay;
            return wrap_add(wrap_mul(10, hi), wrap_mul(4, lo));
        }
        if (method == 3 && !accumulated_heuristic) {
            return wrap_mul(10, fixed::isqrt(wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy))));
        }
        int32_t ax = java_abs(dx);
        int32_t ay = java_abs(dy);
        if (accumulated_heuristic || method == 0) {
            return wrap_mul(10, ax > ay ? ax : ay);
        }
        int32_t hi = ax > ay ? ax : ay;
        int32_t lo = ax < ay ? ax : ay;
        return wrap_add(wrap_mul(10, hi), wrap_mul(4, lo));
    }

    static int32_t heuristic(int32_t dx, int32_t dy, int32_t method, bool accumulated_heuristic);

    // Search over a precomputed row-major cost array (`width * height` entries).
    static RouteSearchResult search(
        int32_t width,
        int32_t height,
        const int32_t* costs,
        int32_t cost_count,
        int32_t start,
        int32_t goal,
        int32_t method,
        int32_t weight,
        bool accumulated_heuristic,
        bool refresh,
        bool reopen,
        int32_t budget,
        RouteSearchBuffers& buffers);

    // Search pricing each cell lazily on first touch via `lookup(col, row) -> cost`.
    template <typename CostLookupFn>
    static RouteSearchResult search_with_lookup(
        int32_t width,
        int32_t height,
        CostLookupFn&& lookup,
        int32_t start,
        int32_t goal,
        int32_t method,
        int32_t weight,
        bool accumulated_heuristic,
        bool refresh,
        bool reopen,
        int32_t budget,
        RouteSearchBuffers& buffers) {
        int32_t cells = width * height;
        if (width <= 0 || height <= 0 || cells > MAX_GRID_CELLS) {
            throw std::invalid_argument("Invalid map dimensions for route search");
        }
        if (start < 0 || start >= cells || goal < 0 || goal >= cells) {
            throw std::invalid_argument("Start or goal is off the map");
        }
        buffers.prepare();
        const uint16_t gen = buffers.current_gen;
        const uint16_t open_tag = static_cast<uint16_t>(gen + 1u);
        const uint16_t closed_tag = static_cast<uint16_t>(gen + 2u);
        const uint32_t cgen = buffers.current_cost_gen;

        int32_t goal_col = goal % width;
        int32_t goal_row = goal / width;

        buffers.parents[start] = -1;
        buffers.parents[goal] = -1;
        buffers.carried[start] = 0;
        buffers.priority[start] = 0;

        RouteSearchResult res;
        int32_t remaining = budget;

        auto expand = [&](int32_t node) {
            int32_t row = (width == STANDARD_GRID_WIDTH) ? (node / STANDARD_GRID_WIDTH) : (node / width);
            int32_t col = node - row * width;
            for (int32_t d = 0; d < 8; ++d) {
                int32_t next_col = col + NEIGHBOURS[d][0];
                int32_t next_row = row + NEIGHBOURS[d][1];
                if (next_col < 0 || next_col >= width || next_row < 0 || next_row >= height) {
                    continue;
                }
                int32_t target = next_row * width + next_col;
                int32_t cost;
                if (buffers.cost_tag[target] != cgen) {
                    cost = lookup(next_col, next_row);
                    buffers.cost_field[target] = cost;
                    buffers.cost_tag[target] = cgen;
                } else {
                    cost = buffers.cost_field[target];
                }
                if (cost == -1) {
                    continue;
                }
                uint16_t tag = buffers.node_tag[target];
                int32_t state = (tag < gen) ? UNVISITED : static_cast<int32_t>(tag - gen);
                if (state == CLOSED && !reopen) {
                    continue;
                }
                if (state == OPEN && !refresh) {
                    continue;
                }
                int32_t accumulated = wrap_add(buffers.carried[node], wrap_mul(cost, NEIGHBOURS[d][2]));
                int32_t h = heuristic_inline(goal_col - next_col, goal_row - next_row, method, accumulated_heuristic);
                int32_t estimate = wrap_add(accumulated, wrap_mul(weight, h));
                if (state != UNVISITED && estimate >= buffers.priority[target]) {
                    continue;
                }
                buffers.parents[target] = static_cast<int16_t>(node);
                buffers.carried[target] = accumulated_heuristic ? estimate : accumulated;
                buffers.priority[target] = estimate;
                if (state == OPEN) {
                    buffers.heap.sift_up(buffers.heap.index_of_fast(target), buffers.priority);
                    res.counters[RouteSearchResult::REFRESHED_NODES]++;
                } else {
                    buffers.node_tag[target] = open_tag;
                    buffers.heap.add(target, buffers.priority);
                    res.counters[state == CLOSED ? RouteSearchResult::REOPENED_NODES
                                                 : RouteSearchResult::NEW_NODES]++;
                    if (buffers.heap.size() > res.counters[RouteSearchResult::PEAK_OPEN_NODES]) {
                        res.counters[RouteSearchResult::PEAK_OPEN_NODES] = buffers.heap.size();
                    }
                }
            }
        };

        // Start is expanded before it is closed.
        expand(start);
        buffers.node_tag[start] = closed_tag;
        if (buffers.heap.empty()) {
            res.route.add(start);
            res.remaining_budget = remaining;
            return res;
        }

        while (!buffers.heap.empty()) {
            int32_t node = buffers.heap.pop(buffers.priority);
            buffers.node_tag[node] = closed_tag;
            // Goal is expanded before termination check.
            expand(node);
            if (remaining > 0) {
                remaining--;
                if (remaining == 0) {
                    break;
                }
            }
            if (buffers.node_tag[goal] == closed_tag) {
                break;
            }
        }

        int32_t node = goal;
        while (buffers.parents[node] != -1) {
            res.route.add(node);
            node = buffers.parents[node];
            if (res.route.size() > cells) {
                throw std::logic_error("Route search produced a cycle of parents");
            }
        }
        res.remaining_budget = remaining;
        return res;
    }
};

// ============================================================================
// RouteSearchWrapper
// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/grid/RouteSearchWrapper.java @ c82e2d0f
// ============================================================================
struct RouteNodes {
    int32_t start_node = -1;
    int32_t goal_node  = -1;
    bool valid         = false;
};

struct NoWaterTest {
    constexpr int32_t operator()(int32_t, int32_t) const noexcept { return 0; }
};

struct RouteSearchWrapper {
    static constexpr int32_t clip_window_edge(int32_t edge, int32_t extent) noexcept {
        return edge > 0 ? (edge < extent ? edge : extent) : 0;
    }

    template <typename WaterFn = NoWaterTest>
    static bool start_is_valid(
        int32_t width, int32_t height, int32_t col, int32_t row,
        int32_t flags, WaterFn&& water_bit = NoWaterTest{}, bool shortcut = false) {
        if (col < 0 || row < 0 || col >= width || row >= height) {
            return false;
        }
        if (shortcut) {
            return true;
        }
        if ((flags & 1) != 0) {
            return water_bit(col, row) == 0;
        }
        return true;
    }

    template <typename CostLookupFn>
    static RouteNodes search_wrapper(
        int32_t width,
        int32_t height,
        CostLookupFn&& cost,
        int32_t start_col,
        int32_t start_row,
        int32_t goal_col,
        int32_t goal_row,
        int32_t adjust,
        bool start_valid) {
        if (!start_valid) {
            return RouteNodes{-1, -1, false};
        }
        int32_t col = goal_col;
        int32_t row = goal_row;
        if (cost(col, row) == -1 && (adjust & 1) != 0) {
            int32_t dc = wrap_sub(col, start_col);
            int32_t dr = wrap_sub(row, start_row);
            int32_t reach = fixed::isqrt(wrap_add(wrap_mul(dc, dc), wrap_mul(dr, dr)));
            int32_t low_col = clip_window_edge(col - reach, width);
            int32_t low_row = clip_window_edge(row - reach, height);
            int32_t high_col = clip_window_edge(col + reach, width);
            int32_t high_row = clip_window_edge(row + reach, height);
            if (high_col <= low_col || high_row <= low_row) {
                return RouteNodes{-1, -1, false};
            }
            int32_t best = INT32_MAX_VAL;
            int32_t best_col = -1;
            int32_t best_row = -1;
            for (int32_t scan_row = low_row; scan_row < high_row; ++scan_row) {
                for (int32_t scan_col = low_col; scan_col < high_col; ++scan_col) {
                    int32_t sc = wrap_sub(scan_col, col);
                    int32_t sr = wrap_sub(scan_row, row);
                    int32_t dist = wrap_add(wrap_mul(sc, sc), wrap_mul(sr, sr));
                    if (cost(scan_col, scan_row) != -1 && dist < best) {
                        best = dist;
                        best_col = scan_col;
                        best_row = scan_row;
                    }
                }
            }
            if (best_col == -1) {
                return RouteNodes{-1, -1, false};
            }
            col = best_col;
            row = best_row;
        }
        if (cost(col, row) == -1) {
            return RouteNodes{-1, -1, false};
        }
        return RouteNodes{start_row * width + start_col, row * width + col, true};
    }

    template <typename CostLookupFn>
    static RouteNodes search_wrapper(
        int32_t width,
        int32_t height,
        CostLookupFn&& cost,
        int32_t start_col,
        int32_t start_row,
        int32_t goal_col,
        int32_t goal_row,
        int32_t adjust) {
        return search_wrapper(
            width, height, cost, start_col, start_row, goal_col, goal_row, adjust,
            start_is_valid(width, height, start_col, start_row, 0, NoWaterTest{}, false));
    }
};

// ============================================================================
// GridSearchService
// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/grid/GridSearchService.java @ c82e2d0f
// ============================================================================
struct GridSearchService {
    static constexpr int32_t UNLIMITED_BUDGET = 0;

    static RouteSearchResult search(
        const CellGrid& grid,
        const CellCosts& costs,
        int32_t state,
        int32_t lane,
        bool water_permission,
        bool alternate_water_permission,
        int32_t start_col,
        int32_t start_row,
        int32_t goal_col,
        int32_t goal_row,
        int32_t adjust,
        RouteSearchBuffers& buffers);

    static Route route(
        const CellGrid& grid,
        const CellCosts& costs,
        int32_t state,
        int32_t lane,
        bool water_permission,
        bool alternate_water_permission,
        int32_t start_col,
        int32_t start_row,
        int32_t goal_col,
        int32_t goal_row,
        int32_t adjust,
        RouteSearchBuffers& buffers);

    // Zero-copy, noexcept, specialized fast path for BattleWorld::mq_search
    static void route_into(
        const CellGrid& grid,
        const CellCosts& costs,
        int32_t state,
        int32_t lane,
        bool water_permission,
        bool alternate_water_permission,
        int32_t start_col,
        int32_t start_row,
        int32_t goal_col,
        int32_t goal_row,
        int32_t adjust,
        RouteSearchBuffers& buffers,
        int16_t* out_nodes,
        int16_t& out_count,
        int32_t out_cap) noexcept;
};

// ============================================================================
// ShapeTests
// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/index/ShapeTests.java @ c82e2d0f
// ============================================================================
struct ShapeTests {
    static constexpr int32_t squared_distance_to_centre(
        const GridEntity& entity, int32_t x, int32_t y) noexcept {
        return fixed::guarded_sum_of_squares(wrap_sub(x, entity.x), wrap_sub(y, entity.y));
    }

    static constexpr bool within_circle(
        int32_t ex, int32_t ey, int32_t er, int32_t x, int32_t y, int32_t radius) noexcept {
        int32_t reach = wrap_add(er, radius);
        return fixed::guarded_sum_of_squares(wrap_sub(x, ex), wrap_sub(y, ey)) < wrap_mul(reach, reach);
    }

    static constexpr bool within_circle(
        const GridEntity& entity, int32_t x, int32_t y, int32_t radius) noexcept {
        return within_circle(entity.x, entity.y, entity.collision_radius, x, y, radius);
    }

    static constexpr int32_t clamped_offset(int32_t value, int32_t low, int32_t size) noexcept {
        int32_t upper = wrap_add(low, size);
        int32_t clamped = value < upper ? value : upper;
        clamped = clamped > low ? clamped : low;
        return wrap_sub(clamped, value);
    }

    static constexpr bool within_box(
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
        uint32_t d2 = static_cast<uint32_t>(wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy)));
        uint32_t r2 = static_cast<uint32_t>(wrap_mul(r, r));
        return d2 < r2;
    }

    static constexpr bool within_box(
        const GridEntity& entity, int32_t left, int32_t top, int32_t width, int32_t height) noexcept {
        return within_box(entity.x, entity.y, entity.collision_radius, left, top, width, height);
    }

    static constexpr bool within_circle_shape(
        const GridEntity& entity, int32_t x, int32_t y, int32_t radius) noexcept {
        if (!entity.building) {
            return within_circle(entity, x, y, radius);
        }
        int32_t r = entity.collision_radius;
        int32_t two_r = wrap_mul(2, r);
        int32_t dx = clamped_offset(x, wrap_sub(entity.x, r), two_r);
        if (dx > radius || dx < wrap_neg(radius)) {
            return false;
        }
        int32_t dy = clamped_offset(y, wrap_sub(entity.y, r), two_r);
        if (dy > radius || dy < wrap_neg(radius)) {
            return false;
        }
        uint32_t d2 = static_cast<uint32_t>(wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy)));
        uint32_t rad2 = static_cast<uint32_t>(wrap_mul(radius, radius));
        return d2 < rad2;
    }

    static constexpr bool box_overlap(
        const GridEntity& entity, int32_t x, int32_t y, int32_t radius, int32_t half_height) noexcept {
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
};

// ============================================================================
// SegmentTests
// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/index/SegmentTests.java @ c82e2d0f
// ============================================================================
struct SegmentTests {
    static constexpr int32_t THOUSANDTHS = 1000;

    static bool within_segment(
        const GridEntity& entity, int32_t ax, int32_t ay, int32_t bx, int32_t by, int32_t width) noexcept {
        int32_t x = entity.x;
        int32_t y = entity.y;
        int32_t r = entity.collision_radius;
        if (entity.building) {
            return box_near_segment(
                wrap_sub(x, r), wrap_sub(y, r), wrap_add(x, r), wrap_add(y, r),
                ax, ay, bx, by, width);
        }
        return circle_near_segment(x, y, r, ax, ay, bx, by, width);
    }

    static bool circle_near_segment(
        int32_t cx, int32_t cy, int32_t r,
        int32_t ax, int32_t ay, int32_t bx, int32_t by, int32_t width) noexcept;

    static bool box_near_segment(
        int32_t left, int32_t bottom, int32_t right, int32_t top,
        int32_t ax, int32_t ay, int32_t bx, int32_t by, int32_t width) noexcept;

    static Vec2i nearest_point(
        int32_t ax, int32_t ay, int32_t bx, int32_t by, int32_t px, int32_t py) noexcept;
};

// ============================================================================
// SpatialQuery, SpatialResult & SpatialIndex
// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/index/{SpatialQuery,SpatialIndex}.java @ c82e2d0f
// ============================================================================
struct SpatialQuery {
    int32_t x = 0;
    int32_t y = 0;
    int32_t radius = 0;
    int32_t half_height = 0;
    bool kings_last = false;
    bool building_aware = false;
    int32_t type_mask = 0;
    int32_t exclude_team = -1;

    static constexpr SpatialQuery target_candidates(int32_t x, int32_t y, int32_t radius) noexcept {
        return SpatialQuery{x, y, radius, 0, true, false, 0, -1};
    }

    static constexpr SpatialQuery multi_target_candidates(int32_t x, int32_t y, int32_t radius) noexcept {
        return SpatialQuery{x, y, radius, 0, false, false, 0, -1};
    }
};

struct SpatialResult {
    GridEntity* items[MAX_ENTITIES] = {};
    int32_t count = 0;

    constexpr int32_t size() const noexcept { return count; }
    constexpr bool empty() const noexcept { return count == 0; }
    GridEntity* operator[](int32_t i) const noexcept { return items[i]; }
    GridEntity* const* begin() const noexcept { return items; }
    GridEntity* const* end() const noexcept { return items + count; }
};

struct SpatialIndex {
    static constexpr int32_t BUCKET_UNITS         = 1024;
    static constexpr int32_t BUCKET_SHIFT         = 10;
    static constexpr int32_t RESULT_LIST_POOL_SIZE = 10;
    static constexpr int32_t MOVING_ENTITY_MARGIN = 250;
    static constexpr int32_t NEUTRAL_SIDE         = 100;

    static constexpr int32_t MAX_BUCKET_WIDTH     = 32;
    static constexpr int32_t MAX_BUCKET_HEIGHT    = 64;
    static constexpr int32_t MAX_BUCKETS          = 1024;
    static constexpr int32_t MAX_BUCKET_ENTRIES   = 4096;
    static constexpr int32_t SEEN_WORDS           = (MAX_ENTITIES + 63) / 64;

    struct Dimensions {
        int32_t wide = 0;
        int32_t high = 0;
    };

    static constexpr Dimensions dimensions(int32_t cells_wide, int32_t cells_high) noexcept {
        return Dimensions{
            (cells_wide * TileMap::CELL_UNITS + BUCKET_UNITS - 1) >> BUCKET_SHIFT,
            (cells_high * TileMap::CELL_UNITS + BUCKET_UNITS - 1) >> BUCKET_SHIFT
        };
    }

    static constexpr int32_t team(const GridEntity& entity) noexcept {
        return entity.side == NEUTRAL_SIDE ? 2 : (entity.side & 1);
    }

    int32_t width = 0;
    int32_t high = 0;
    int32_t entity_count = 0;
    int32_t filled_count = 0;
    int32_t entry_count = 0;
    int32_t free_result_lists = RESULT_LIST_POOL_SIZE;
    uint16_t pool_in_use_mask = 0;
    bool populated = false;

    int16_t bucket_head[MAX_BUCKETS] = {};
    int16_t bucket_tail[MAX_BUCKETS] = {};
    int16_t filled[MAX_BUCKETS] = {};
    uint64_t occupied[MAX_BUCKET_WIDTH] = {};
    // Per-observer occupancy rejects friendly-only buckets before traversing
    // their linked lists. Both observers see neutral entities.
    uint64_t visible_rows[2][MAX_BUCKET_WIDTH] = {};
    bool generic_insert = false;
    uint32_t occupied_cols = 0;

    int16_t entry_slot[MAX_BUCKET_ENTRIES] = {};
    int16_t entry_next[MAX_BUCKET_ENTRIES] = {};

    GridEntity* entities[MAX_ENTITIES] = {};
    int16_t entity_view_slots[MAX_ENTITIES] = {};
    int8_t entity_team[MAX_ENTITIES] = {};
    SpatialResult result_pool[RESULT_LIST_POOL_SIZE] = {};

    SpatialIndex() = default;
    SpatialIndex(int32_t cells_wide, int32_t cells_high) { init(cells_wide, cells_high); }

    void init(int32_t cells_wide, int32_t cells_high);

    void insert(GridEntity* entity);
    void insert_unique(GridEntity* entity) noexcept;
    void insert_unique_slot(GridEntity* entity, int16_t view_slot) noexcept;
    void clear() noexcept;

    // Direct zero-copy slot queries (bypass SpatialResult pool & GridEntity* chasing!)
    // skip_team: -2 = include all teams; 0 or 1 = skip entities whose (side != NEUTRAL && (side&1) == skip_team).
    int32_t query_circle_slots(
        int32_t x, int32_t y, int32_t radius,
        bool building_aware, bool kings_last,
        int16_t* out_slots, int32_t max_out,
        int8_t skip_team = -2) const noexcept;
    int32_t list_slots(bool kings_last, int16_t* out_slots, int32_t max_out,
                       int8_t skip_team = -2) const noexcept;

    void rebuild(GridEntity* const* entity_ptrs, int32_t count) {
        clear();
        for (int32_t i = 0; i < count; ++i) {
            insert(entity_ptrs[i]);
        }
    }

    void rebuild(GridEntity* entity_arr, int32_t count) {
        clear();
        for (int32_t i = 0; i < count; ++i) {
            insert(&entity_arr[i]);
        }
    }

    void release(SpatialResult* result) noexcept;

    SpatialResult* query(const SpatialQuery& q) noexcept;
    SpatialResult* list_query(bool kings_last) noexcept;

    template <typename Pred>
    SpatialResult* segment_query(
        int32_t ax, int32_t ay, int32_t bx, int32_t by, int32_t half_w, Pred&& accepts) {
        SpatialResult* res = acquire_result_list();
        if (res == nullptr) {
            return nullptr;
        }
        int32_t x_low = wrap_sub(std::min(ax, bx), half_w) >> BUCKET_SHIFT;
        int32_t x_high = wrap_add(std::max(ax, bx), half_w) >> BUCKET_SHIFT;
        int32_t y_low = wrap_sub(std::min(ay, by), half_w) >> BUCKET_SHIFT;
        int32_t y_high = wrap_add(std::max(ay, by), half_w) >> BUCKET_SHIFT;
        if (x_low > x_high || y_low > y_high) {
            return res;
        }
        uint64_t row_mask = row_range(y_low, y_high);
        if (row_mask == 0) {
            return res;
        }
        uint64_t seen[SEEN_WORDS] = {};
        int32_t first_cx = std::max(x_low, int32_t{0});
        int32_t last_cx = std::min(x_high, width - 1);
        for (int32_t cx = first_cx; cx <= last_cx; ++cx) {
            for (uint64_t rows = occupied[cx] & row_mask; rows != 0; rows &= rows - 1) {
                int32_t cy = __builtin_ctzll(rows);
                int32_t b = width * cy + cx;
                for (int16_t e = bucket_head[b]; e != -1; e = entry_next[e]) {
                    int32_t slot = entry_slot[e];
                    if (is_marked(seen, slot)) {
                        continue;
                    }
                    mark_seen(seen, slot);
                    GridEntity* entity = entities[slot];
                    if (accepts(*entity)) {
                        res->items[res->count++] = entity;
                    }
                }
            }
        }
        return res;
    }

    template <typename Pred>
    SpatialResult* centre_query(int32_t x, int32_t y, int32_t radius, Pred&& passes) {
        SpatialResult* res = acquire_result_list();
        if (res == nullptr) {
            return nullptr;
        }
        int32_t x_low = wrap_sub(x, radius) >> BUCKET_SHIFT;
        int32_t x_high = wrap_add(x, radius) >> BUCKET_SHIFT;
        if (x_low > x_high) {
            return res;
        }
        int32_t y_low = wrap_sub(y, radius) >> BUCKET_SHIFT;
        int32_t y_high = wrap_add(y, radius) >> BUCKET_SHIFT;
        if (y_low > y_high) {
            return res;
        }
        int32_t reach = wrap_mul(radius, radius);
        uint64_t row_mask = row_range(y_low, y_high);
        if (row_mask == 0) {
            return res;
        }
        uint64_t seen[SEEN_WORDS] = {};
        int32_t first_cx = std::max(x_low, int32_t{0});
        int32_t last_cx = std::min(x_high, width - 1);
        for (int32_t cx = first_cx; cx <= last_cx; ++cx) {
            for (uint64_t rows = occupied[cx] & row_mask; rows != 0; rows &= rows - 1) {
                int32_t cy = __builtin_ctzll(rows);
                int32_t b = width * cy + cx;
                for (int16_t e = bucket_head[b]; e != -1; e = entry_next[e]) {
                    int32_t slot = entry_slot[e];
                    // Only accepted entities are marked.
                    if (is_marked(seen, slot)) {
                        continue;
                    }
                    GridEntity* entity = entities[slot];
                    if (!passes(*entity)) {
                        continue;
                    }
                    if (fixed::squared_distance(entity->x, entity->y, x, y) < reach) {
                        mark_seen(seen, slot);
                        res->items[res->count++] = entity;
                    }
                }
            }
        }
        return res;
    }

    // Box query does NOT draw from the 10-list pool (matches crforge SpatialIndex.boxQuery).
    template <typename Pred>
    void box_query(int32_t x, int32_t y, int32_t half_width, int32_t half_height,
                   Pred&& passes, SpatialResult& out) const {
        out.count = 0;
        int32_t x_low = wrap_sub(x, half_width) >> BUCKET_SHIFT;
        int32_t x_high = wrap_add(x, half_width) >> BUCKET_SHIFT;
        if (x_low > x_high) {
            return;
        }
        int32_t y_low = wrap_sub(y, half_height) >> BUCKET_SHIFT;
        int32_t y_high = wrap_add(y, half_height) >> BUCKET_SHIFT;
        if (y_low > y_high) {
            return;
        }
        uint64_t row_mask = row_range(y_low, y_high);
        if (row_mask == 0) {
            return;
        }
        uint64_t seen[SEEN_WORDS] = {};
        int32_t first_cx = std::max(x_low, int32_t{0});
        int32_t last_cx = std::min(x_high, width - 1);
        int32_t box_left = wrap_sub(x, half_width);
        int32_t box_top = wrap_sub(y, half_height);
        int32_t box_w = wrap_mul(2, half_width);
        int32_t box_h = wrap_mul(2, half_height);
        for (int32_t cx = first_cx; cx <= last_cx; ++cx) {
            for (uint64_t rows = occupied[cx] & row_mask; rows != 0; rows &= rows - 1) {
                int32_t cy = __builtin_ctzll(rows);
                int32_t b = width * cy + cx;
                for (int16_t e = bucket_head[b]; e != -1; e = entry_next[e]) {
                    int32_t slot = entry_slot[e];
                    // Only accepted entities are marked.
                    if (is_marked(seen, slot)) {
                        continue;
                    }
                    GridEntity* entity = entities[slot];
                    if (!passes(*entity)) {
                        continue;
                    }
                    bool inside = entity->building
                        ? ShapeTests::box_overlap(*entity, x, y, half_width, half_height)
                        : ShapeTests::within_box(*entity, box_left, box_top, box_w, box_h);
                    if (inside) {
                        mark_seen(seen, slot);
                        out.items[out.count++] = entity;
                    }
                }
            }
        }
    }

    template <typename Pred>
    SpatialResult box_query(int32_t x, int32_t y, int32_t half_width, int32_t half_height,
                            Pred&& passes) const {
        SpatialResult out;
        box_query(x, y, half_width, half_height, passes, out);
        return out;
    }

private:
    int32_t slot_of(GridEntity* entity);
    SpatialResult* acquire_result_list() noexcept;

    uint64_t row_range(int32_t y_low, int32_t y_high) const noexcept {
        int32_t low = std::max(y_low, int32_t{0});
        int32_t high_row = std::min(y_high, high - 1);
        if (low > high_row) {
            return 0;
        }
        return (~uint64_t{0} >> (63 - (high_row - low))) << low;
    }

    static constexpr bool is_marked(const uint64_t* seen, int32_t slot) noexcept {
        return (seen[static_cast<uint32_t>(slot) >> 6] & (uint64_t{1} << (slot & 63))) != 0;
    }

    static constexpr void mark_seen(uint64_t* seen, int32_t slot) noexcept {
        seen[static_cast<uint32_t>(slot) >> 6] |= (uint64_t{1} << (slot & 63));
    }

    static bool accepts(const GridEntity& entity, const SpatialQuery& q) noexcept;
    static void move_kings_last(SpatialResult& res) noexcept;
};

// ============================================================================
// IndexNeighbourQuery
// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/IndexNeighbourQuery.java @ c82e2d0f
// ============================================================================
struct IndexNeighbourQuery {
    SpatialIndex* index = nullptr;

    SpatialResult* near(int32_t x, int32_t y, int32_t radius) noexcept {
        if (index == nullptr) {
            return nullptr;
        }
        return index->query(SpatialQuery{x, y, radius, 0, false, false, 0, -1});
    }

    void release(SpatialResult* result) noexcept {
        if (index != nullptr && result != nullptr) {
            index->release(result);
        }
    }
};

// ============================================================================
// POD & Zero-Heap Static Invariants
// ============================================================================
static_assert(std::is_trivially_copyable_v<EntityFlags>,        "EntityFlags must be POD");
static_assert(std::is_trivially_copyable_v<GridEntity>,         "GridEntity must be POD");
static_assert(std::is_trivially_copyable_v<CellCosts>,          "CellCosts must be POD");
static_assert(std::is_trivially_copyable_v<TileMap>,            "TileMap must be POD");
static_assert(std::is_trivially_copyable_v<CellGrid>,           "CellGrid must be POD");
static_assert(std::is_trivially_copyable_v<Route>,              "Route must be POD");
static_assert(std::is_trivially_copyable_v<RouteSearchHeap>,    "RouteSearchHeap must be POD");
static_assert(std::is_trivially_copyable_v<RouteSearchBuffers>, "RouteSearchBuffers must be POD");
static_assert(std::is_trivially_copyable_v<RouteSearchResult>,  "RouteSearchResult must be POD");
static_assert(std::is_trivially_copyable_v<RouteNodes>,         "RouteNodes must be POD");
static_assert(std::is_trivially_copyable_v<EndpointDestination>,"EndpointDestination must be POD");
static_assert(std::is_trivially_copyable_v<SpatialQuery>,       "SpatialQuery must be POD");
static_assert(std::is_trivially_copyable_v<SpatialResult>,      "SpatialResult must be POD");
static_assert(std::is_trivially_copyable_v<SpatialIndex>,       "SpatialIndex must be POD");

} // namespace crsim
