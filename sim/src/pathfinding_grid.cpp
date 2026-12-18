// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/{grid,index}/* @ c82e2d0f (https://github.com/voonhous/crforge)
#include "crsim/pathfinding_grid.hpp"

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

namespace crsim {

// ============================================================================
// EntityFlags static data
// ============================================================================
const char* const EntityFlags::TAGS[EntityFlags::TAG_COUNT] = {
    "DASHING",
    "CHARGING",
    "ATTACKING",
    "NO_MOVE",
    "NO_DASH",
    "NO_ATTACK",
    "LOCK_TARGET",
    "NO_SPAWNTIMER",
    "NO_CHECKCOLLISIONS",
    "NO_CHECKAVOIDANCE",
    "NO_BUFFS",
    "NO_PUSHED_BY_ENEMY",
    "INACTIVE",
    "ACTIVATING",
    "HAS_SHIELD",
    "HIDDEN",
    "ABILITY_DISABLED",
    "BUILDING_DEATH_SPAWN_FIND_LOCATION",
    "ABILITY_POSTPONED",
    "NO_SUMMON",
    "NO_SPECIAL_ATTACK",
    "HAS_CAPTURE",
    "COMBAT_DISABLED",
    "FORCE_IS_GROUND",
    "NO_PUSHBACK",
    "NO_DAMAGE",
    "NO_GIANTBUFFER_CHEF_ENCHANTMENT",
    "FORCE_IS_AIR",
    "CAPTURED",
    "DISABLE_PHYSICAL_INTERACTIONS_WITH_OBJECTS",
    "CASTING_ABILITY",
    "ABILITY_CASTED",
    "UNTARGETABLE",
    "NO_PUSHED_BY_ALLY",
    "AVOIDANCE_AS_OBSTACLE",
    "ABILITY_COOLDOWN_PAUSED",
    "WARP",
    "NO_CLONE",
    "NO_MOVE_ALLOW_ATTRACT",
    "IGNORE_RANGE_EXTENSION_TO_KEEP_TARGET",
    "UNKILLABLE"
};

const EntityFlags& EntityFlags::none() noexcept {
    static const EntityFlags kNone{};
    return kNone;
}

// ============================================================================
// Standard 1v1 Arena Map Data (36 cols x 64 rows = 2304 cells)
// Exact copy of crforge core/src/main/resources/arena/standard_1v1_cells.txt @ c82e2d0f
// ============================================================================
namespace {

constexpr int32_t kStandard1v1RawValues[MAX_GRID_CELLS] = {
    // Row 0
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    // Row 1
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    // Row 2
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    // Row 3
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 17, 17, 17, 18, 18, 18, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    // Row 4
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 17, 17, 17, 18, 18, 18, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    // Row 5
    0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 17, 17, 17, 18, 18, 18, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 6
    0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 17, 17, 17, 18, 18, 18, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 7
    0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 17, 17, 17, 18, 18, 18, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 8
    0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 17, 17, 17, 18, 18, 18, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 9
    0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 10
    0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0,
    // Row 11
    0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0,
    // Row 12
    0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0,
    // Row 13
    0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0,
    // Row 14
    0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0,
    // Row 15
    0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0,
    // Row 16
    0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0,
    // Row 17
    0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 18
    0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 19
    0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 20
    0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 21
    0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 22
    0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 23
    0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 24
    0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 25
    0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 26
    0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 27
    0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 28
    16, 16, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 16, 16,
    // Row 29
    16, 16, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 16, 16,
    // Row 30
    32, 32, 32, 32, 32, 1, 1, 1, 1, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 2, 2, 2, 2, 32, 32, 32, 32, 32,
    // Row 31
    32, 32, 32, 32, 32, 0, 1, 1, 0, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 0, 2, 2, 0, 32, 32, 32, 32, 32,
    // Row 32
    32, 32, 32, 32, 32, 0, 1, 257, 0, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 0, 258, 2, 0, 32, 32, 32, 32, 32,
    // Row 33
    32, 32, 32, 32, 32, 1, 1, 1, 1, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 2, 2, 2, 2, 32, 32, 32, 32, 32,
    // Row 34
    16, 16, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 16, 16,
    // Row 35
    16, 16, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 16, 16,
    // Row 36
    0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 37
    0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 38
    0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 39
    0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 40
    0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 41
    0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 512, 512, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 42
    0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 43
    0, 0, 0, 128, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 128, 0, 0,
    // Row 44
    0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 45
    0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 46
    0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 47
    0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0,
    // Row 48
    0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0,
    // Row 49
    0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0,
    // Row 50
    0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0,
    // Row 51
    0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0,
    // Row 52
    0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0,
    // Row 53
    0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0,
    // Row 54
    0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 55
    0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 17, 17, 17, 18, 18, 18, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 56
    0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 17, 17, 17, 18, 18, 18, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 57
    0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 17, 17, 17, 18, 18, 18, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 58
    0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 17, 17, 17, 18, 18, 18, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0,
    // Row 59
    0, 0, 0, 0, 0, 0, 0, 128, 0, 0, 0, 0, 0, 0, 1, 17, 17, 17, 18, 18, 18, 2, 0, 0, 0, 0, 0, 0, 0, 128, 0, 0, 0, 0, 0, 0,
    // Row 60
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 17, 17, 17, 18, 18, 18, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    // Row 61
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    // Row 62
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    // Row 63
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16
};

inline constexpr int32_t rotate_right_32(int32_t value, int32_t distance) noexcept {
    uint32_t u = static_cast<uint32_t>(value);
    uint32_t d = static_cast<uint32_t>(distance) & 31u;
    if (d == 0u) return value;
    return static_cast<int32_t>((u >> d) | (u << (32u - d)));
}

inline void update_overlay_flags(CellGrid& grid, const int32_t hashes[CellGrid::SIDES]) noexcept {
    for (int32_t side = 0; side < CellGrid::SIDES; ++side) {
        grid.changed[side] = (hashes[side] != grid.hash[side]) ? 1 : 0;
        grid.hash[side] = hashes[side];
    }
}

} // namespace

// ============================================================================
// TileMap & TileMapLoader
// ============================================================================
TileMap::TileMap(int32_t w, int32_t h, const int32_t* raw_values, int32_t raw_count) {
    init(w, h, raw_values, raw_count);
}

void TileMap::init(int32_t w, int32_t h, const int32_t* raw_values, int32_t raw_count) {
    if (w <= 0 || h <= 0) {
        throw std::invalid_argument("Tile map must be at least 1x1");
    }
    int64_t expected64 = static_cast<int64_t>(w) * static_cast<int64_t>(h);
    if (expected64 > MAX_GRID_CELLS || raw_count != static_cast<int32_t>(expected64) || raw_values == nullptr) {
        throw std::invalid_argument("Tile map raw values length mismatch or exceeds MAX_GRID_CELLS");
    }
    width = w;
    height = h;
    for (int32_t i = 0; i < raw_count; ++i) {
        cell_bits[i] = static_cast<uint8_t>(raw_values[i] & ROUTING_BITS_MASK);
    }
    // Precompute road cells in column-major order (columns outer, rows inner) matching LaneAssignment.roadCells.
    road_count = 0;
    for (int32_t col = 0; col < width; ++col) {
        for (int32_t row = 0; row < height; ++row) {
            uint8_t road_id = static_cast<uint8_t>(cell_bits[row * width + col] & ROAD_ID_MASK);
            if (road_id >= 1u) {
                road_cells[road_count++] = RoadCell{
                    static_cast<int16_t>(col),
                    static_cast<int16_t>(row),
                    road_id,
                    0
                };
            }
        }
    }
}

const TileMap& TileMap::standard_1v1() noexcept {
    static const TileMap kStandard(STANDARD_GRID_WIDTH, STANDARD_GRID_HEIGHT,
                                   kStandard1v1RawValues, MAX_GRID_CELLS);
    return kStandard;
}

TileMap TileMapLoader::parse_text(const char* text, const char* source_name) {
    if (text == nullptr) {
        throw std::invalid_argument("Tile map text is null");
    }
    std::istringstream iss(text);
    std::string line;
    int32_t values[MAX_GRID_CELLS];
    int32_t total = 0;
    int32_t width = -1;
    int32_t height = 0;
    int32_t line_number = 0;

    while (std::getline(iss, line)) {
        line_number++;
        size_t start = 0;
        while (start < line.size() && std::isspace(static_cast<unsigned char>(line[start]))) {
            start++;
        }
        if (start == line.size() || line[start] == '#') {
            continue;
        }
        std::istringstream row_ss(line.substr(start));
        int32_t row_count = 0;
        std::string tok;
        while (row_ss >> tok) {
            char* end_ptr = nullptr;
            long val = std::strtol(tok.c_str(), &end_ptr, 10);
            if (end_ptr == tok.c_str() || *end_ptr != '\0') {
                throw std::invalid_argument(
                    std::string(source_name) + " line " + std::to_string(line_number) +
                    ": not an integer: " + tok);
            }
            if (total >= MAX_GRID_CELLS) {
                throw std::invalid_argument("Tile map exceeds MAX_GRID_CELLS");
            }
            values[total++] = static_cast<int32_t>(val);
            row_count++;
        }
        if (width == -1) {
            width = row_count;
        } else if (row_count != width) {
            throw std::invalid_argument(
                std::string(source_name) + " line " + std::to_string(line_number) +
                ": expected " + std::to_string(width) + " values, got " + std::to_string(row_count));
        }
        height++;
    }
    if (height == 0 || width <= 0) {
        throw std::invalid_argument(std::string(source_name) + " holds no map rows");
    }
    return TileMap(width, height, values, total);
}

TileMap TileMapLoader::load_file(const char* file_path) {
    if (file_path == nullptr) {
        throw std::invalid_argument("Tile map path is null");
    }
    std::ifstream ifs(file_path);
    if (!ifs.is_open()) {
        throw std::invalid_argument(std::string("Tile map file not found: ") + file_path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_text(oss.str().c_str(), file_path);
}

// ============================================================================
// CellGrid
// ============================================================================
void CellGrid::init(const TileMap& map, bool dynamic_occlusions, int32_t building_cost_val) noexcept {
    tile_map = &map;
    width = map.width;
    height = map.height;
    dynamic_occlusions_enabled = dynamic_occlusions;
    building_cost = building_cost_val;
    current_idx = 0;
    std::memset(overlays, 0, sizeof(overlays));
    hash[0] = hash[1] = 0;
    changed[0] = changed[1] = 0;
    change_flags[0] = change_flags[1] = 0;
    footprint_count = 0;
    footprint_counter = 0;
    active = 0;
}

// ============================================================================
// CellCostField
// ============================================================================
void CellCostField::cost_field(
    const CellGrid& grid,
    const CellCosts& costs,
    int32_t state,
    int32_t lane,
    bool water_permission,
    bool alternate_water_permission,
    int32_t* out_field,
    int32_t out_len) {
    int32_t expected = grid.width * grid.height;
    if (out_field == nullptr || out_len != expected) {
        throw std::invalid_argument("Cost field buffer length does not match grid dimensions");
    }
    GridCellCostLookup lookup =
        cost_lookup(grid, costs, state, lane, water_permission, alternate_water_permission);
    int32_t w = grid.width;
    for (int32_t i = 0; i < expected; ++i) {
        out_field[i] = lookup(i % w, i / w);
    }
}

// ============================================================================
// FootprintOverlay
// ============================================================================
std::optional<int32_t> FootprintOverlay::rasterize(
    CellGrid& grid, int32_t x, int32_t y, int32_t half_width, int32_t half_height, int32_t cost) noexcept {
    int32_t width = grid.width;
    int32_t height = grid.height;
    int32_t anchor_x = wrap_add(
        wrap_mul(fixed::div(wrap_sub(x, 1), TileMap::CELL_UNITS), TileMap::CELL_UNITS),
        TileMap::CELL_UNITS);
    int32_t low_x = wrap_sub(anchor_x, half_width);
    if (low_x < 0) {
        return std::nullopt;
    }
    int32_t anchor_y = wrap_add(
        wrap_mul(fixed::div(wrap_sub(y, 1), TileMap::CELL_UNITS), TileMap::CELL_UNITS),
        TileMap::CELL_UNITS);
    int32_t low_y = wrap_sub(anchor_y, half_height);
    if (low_y < 0) {
        return std::nullopt;
    }
    int32_t high_x = wrap_add(anchor_x, half_width);
    if (high_x >= width * TileMap::CELL_UNITS) {
        return std::nullopt;
    }
    int32_t high_y = wrap_add(anchor_y, half_height);
    if (high_y >= height * TileMap::CELL_UNITS) {
        return std::nullopt;
    }
    int32_t last_col = fixed::div(high_x - 1, TileMap::CELL_UNITS);
    int32_t first_col = low_x / TileMap::CELL_UNITS;
    int32_t first_row = low_y / TileMap::CELL_UNITS;
    int32_t last_row = fixed::div(high_y - 1, TileMap::CELL_UNITS);
    int32_t packed = pack_footprint(first_col, last_col, first_row, last_row);
    if (grid.footprint_count < MAX_FOOTPRINTS) {
        grid.footprints[grid.footprint_count++] = packed;
    }
    if (first_row > last_row || first_col > last_col) {
        return packed;
    }
    int16_t* overlay = grid.current();
    const int16_t cost16 = static_cast<int16_t>(cost);
    for (int32_t row = first_row; row <= last_row; ++row) {
        for (int32_t col = first_col; col <= last_col; ++col) {
            int32_t idx = row * width + col;
            if (cost16 > overlay[idx]) {
                overlay[idx] = cost16;
            }
        }
    }
    return packed;
}

void FootprintOverlay::build_overlay(
    CellGrid& grid, const GridEntity* const* entities, int32_t entity_count) noexcept {
    grid.footprint_count = 0;
    int32_t hashes[SIDES] = {0, 0};
    if (grid.dynamic_enabled() == 0) {
        update_overlay_flags(grid, hashes);
        return;
    }
    grid.footprint_counter = 0;
    grid.active = 1;
    for (int32_t i = 0; i < entity_count; ++i) {
        const GridEntity* entity = entities[i];
        if (entity == nullptr || entity->type != ROUTING_ENTITY_TYPE) {
            continue;
        }
        if (!entity->occludes_cells()) {
            continue;
        }
        int32_t radius = entity->collision_radius;
        (void)rasterize(grid, entity->x, entity->y, radius, radius, grid.building_cost);
        int32_t side = entity->side;
        if (static_cast<uint32_t>(side) <= static_cast<uint32_t>(SIDES - 1)) {
            int32_t rotated = rotate_right_32(hashes[side], HASH_ROTATION);
            hashes[side] = wrap_add(wrap_add(rotated, entity->id), HASH_ID_OFFSET);
        }
    }
    update_overlay_flags(grid, hashes);
}

void FootprintOverlay::build_overlay(
    CellGrid& grid, const GridEntity* entities, int32_t entity_count) noexcept {
    grid.footprint_count = 0;
    int32_t hashes[SIDES] = {0, 0};
    if (grid.dynamic_enabled() == 0) {
        update_overlay_flags(grid, hashes);
        return;
    }
    grid.footprint_counter = 0;
    grid.active = 1;
    for (int32_t i = 0; i < entity_count; ++i) {
        const GridEntity& entity = entities[i];
        if (entity.type != ROUTING_ENTITY_TYPE) {
            continue;
        }
        if (!entity.occludes_cells()) {
            continue;
        }
        int32_t radius = entity.collision_radius;
        (void)rasterize(grid, entity.x, entity.y, radius, radius, grid.building_cost);
        int32_t side = entity.side;
        if (static_cast<uint32_t>(side) <= static_cast<uint32_t>(SIDES - 1)) {
            int32_t rotated = rotate_right_32(hashes[side], HASH_ROTATION);
            hashes[side] = wrap_add(wrap_add(rotated, entity.id), HASH_ID_OFFSET);
        }
    }
    update_overlay_flags(grid, hashes);
}

// ============================================================================
// LaneAssignment
// ============================================================================
int32_t LaneAssignment::nearest_road(
    const RoadCell* roads, int32_t road_count, int32_t col, int32_t row) noexcept {
    int32_t best = 0;
    int32_t best_dist = INT32_MAX_VAL;
    for (int32_t i = 0; i < road_count; ++i) {
        int32_t dx = wrap_sub(static_cast<int32_t>(roads[i].col), col);
        int32_t dy = wrap_sub(static_cast<int32_t>(roads[i].row), row);
        int32_t dist = wrap_add(wrap_mul(dy, dy), wrap_mul(dx, dx));
        if (dist < best_dist) {
            best = static_cast<int32_t>(roads[i].road_id);
            best_dist = dist;
        }
    }
    return best;
}

int32_t LaneAssignment::lane(
    const RoadCell* roads, int32_t road_count, int32_t half_source,
    int32_t x, int32_t y, int32_t reference_x, int32_t flag) noexcept {
    int32_t col = fixed::div(x, TileMap::CELL_UNITS);
    int32_t row = fixed::div(y, TileMap::CELL_UNITS);
    if (reference_x == -1 || (flag & 1) != 0) {
        return nearest_road(roads, road_count, col, row);
    }
    int32_t shifted_col = fixed::div(wrap_add(x, 5), TileMap::CELL_UNITS);
    int32_t reference_col = fixed::div(reference_x, TileMap::CELL_UNITS);
    int32_t half = fixed::div(half_source, 2);

    int32_t nearest_to_pos = 0;
    int32_t dist_to_pos = INT32_MAX_VAL;
    int32_t nearest_to_ref = -1;
    int32_t dist_to_ref = INT32_MAX_VAL;
    bool opposite_halves = false;

    for (int32_t i = 0; i < road_count; ++i) {
        int32_t scan_col = static_cast<int32_t>(roads[i].col);
        int32_t scan_row = static_cast<int32_t>(roads[i].row);
        int32_t road_id = static_cast<int32_t>(roads[i].road_id);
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

    if (opposite_halves && nearest_to_pos == nearest_to_ref) {
        if (nearest_to_ref == 1) return 2;
        return nearest_to_ref == 2 ? 1 : nearest_to_ref;
    }
    return nearest_to_pos;
}

// ============================================================================
// RouteSearch
// ============================================================================
constexpr int32_t RouteSearch::NEIGHBOURS[8][3];

int32_t RouteSearch::heuristic(
    int32_t dx, int32_t dy, int32_t method, bool accumulated_heuristic) {
    if (method == 3 && !accumulated_heuristic) {
        return wrap_mul(10, fixed::isqrt(wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy))));
    }
    int32_t ax = java_abs(dx);
    int32_t ay = java_abs(dy);
    if (accumulated_heuristic || method == 0) {
        return wrap_mul(10, ax > ay ? ax : ay);
    }
    if (method == 1 || method == 2) {
        int32_t hi = ax > ay ? ax : ay;
        int32_t lo = ax < ay ? ax : ay;
        return wrap_add(wrap_mul(10, hi), wrap_mul(4, lo));
    }
    throw std::invalid_argument("Unknown heuristic method");
}

RouteSearchResult RouteSearch::search(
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
    RouteSearchBuffers& buffers) {
    int32_t cells = width * height;
    if (width <= 0 || height <= 0 || costs == nullptr || cost_count != cells || cells > MAX_GRID_CELLS) {
        throw std::invalid_argument("Cost array does not match map dimensions");
    }
    if (start < 0 || start >= cells || goal < 0 || goal >= cells) {
        throw std::invalid_argument("Start or goal is off the map");
    }
    buffers.prepare();
    const uint16_t gen = buffers.current_gen;
    const uint16_t open_tag = static_cast<uint16_t>(gen + 1u);
    const uint16_t closed_tag = static_cast<uint16_t>(gen + 2u);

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
            int32_t cost = costs[target];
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

// ============================================================================
// GridSearchService
// ============================================================================
RouteSearchResult GridSearchService::search(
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
    RouteSearchBuffers& buffers) {
    GridCellCostLookup lookup = CellCostField::cost_lookup(
        grid, costs, state, lane, water_permission, alternate_water_permission);
    RouteNodes nodes = RouteSearchWrapper::search_wrapper(
        grid.width, grid.height, lookup, start_col, start_row, goal_col, goal_row, adjust);
    if (!nodes.valid) {
        RouteSearchResult empty;
        empty.remaining_budget = UNLIMITED_BUDGET;
        return empty;
    }
    return RouteSearch::search_with_lookup(
        grid.width,
        grid.height,
        lookup,
        nodes.start_node,
        nodes.goal_node,
        PathfindingGlobals::PATHFINDING_HEURISTIC_METHOD,
        PathfindingGlobals::PATHFINDING_DEFAULTHEURISTIC_COST,
        !PathfindingGlobals::NEW_PATHFINDING_CODE,
        PathfindingGlobals::PATHFINDING_REFRESH_OPENNODES,
        PathfindingGlobals::PATHFINDING_REOPEN_CLOSEDNODES,
        UNLIMITED_BUDGET,
        buffers);
}

Route GridSearchService::route(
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
    RouteSearchBuffers& buffers) {
    return search(
        grid, costs, state, lane, water_permission, alternate_water_permission,
        start_col, start_row, goal_col, goal_row, adjust, buffers).route;
}

void GridSearchService::route_into(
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
    int32_t out_cap) noexcept {
    out_count = 0;
    const int32_t w = grid.width;
    const int32_t h = grid.height;
    if (w <= 0 || h <= 0 || w * h > MAX_GRID_CELLS) return;

    GridCellCostLookup lookup = CellCostField::cost_lookup(
        grid, costs, state, lane, water_permission, alternate_water_permission);
    RouteNodes nodes = RouteSearchWrapper::search_wrapper(
        w, h, lookup, start_col, start_row, goal_col, goal_row, adjust);
    if (!nodes.valid) return;

    const int32_t start = nodes.start_node;
    const int32_t goal = nodes.goal_node;
    const int32_t cells = w * h;
    if (start < 0 || start >= cells || goal < 0 || goal >= cells) return;

    buffers.prepare_fast();
    const uint16_t gen = buffers.current_gen;
    const uint16_t open_tag = static_cast<uint16_t>(gen + 1u);
    const uint16_t closed_tag = static_cast<uint16_t>(gen + 2u);

    const bool is_std = (w == STANDARD_GRID_WIDTH && h == STANDARD_GRID_HEIGHT);
    const int32_t g_row = is_std ? (goal / STANDARD_GRID_WIDTH) : (goal / w);
    const int32_t g_col = goal - g_row * w;

    buffers.parents[start] = -1;
    buffers.parents[goal] = -1;
    buffers.carried[start] = 0;
    buffers.priority[start] = 0;

    // Pre-hoist all constant cell-cost parameters out of the inner A* neighbor loop!
    // Eliminates cost_tag[2304] + cost_field[2304] (18.4 KB L1 thrash) by reading compact cell_bits + overlay directly!
    const uint8_t* const cell_bits = grid.tile_map->cell_bits;
    const int16_t* const overlay = grid.current();
    const bool dyn_active = (grid.active != 0);
    const bool pf_state = CellCostField::is_pathfinding_state(state);
    const int32_t water_cost_v = (water_permission || alternate_water_permission) ? costs.water_cost : costs.blocked_cost;
    const int32_t blocked_cost_v = costs.blocked_cost;
    const int32_t road_lut[4] = {
        costs.default_cost,
        pf_state ? costs.default_cost : ((lane == 1) ? costs.matching_road_cost : costs.road_cost),
        pf_state ? costs.default_cost : ((lane == 2) ? costs.matching_road_cost : costs.road_cost),
        pf_state ? costs.default_cost : ((lane == 3) ? costs.matching_road_cost : costs.road_cost)
    };
    const bool use_overlay = dyn_active && !pf_state;

    uint16_t* const node_tag = buffers.node_tag;
    int16_t* const parents = buffers.parents;
    int32_t* const carried = buffers.carried;
    int32_t* const priority = buffers.priority;
    RouteSearchHeap& heap = buffers.heap;

    auto relax_neighbor = [&](int32_t node, int32_t base_carried, int32_t nc, int32_t nr, int32_t target, int32_t step_w) noexcept {
        const uint16_t tag = node_tag[target];
        if (tag == closed_tag) {
            return; // reopen == false
        }
        const uint8_t tb = cell_bits[target];
        int32_t cost;
        if (tb >= TileMap::WATER_BIT) {
            cost = (tb & TileMap::WATER_BIT) ? water_cost_v : blocked_cost_v;
        } else {
            cost = road_lut[tb & 3u];
            if (use_overlay) {
                const int32_t oc = static_cast<int32_t>(overlay[target]);
                if (oc > cost) cost = oc;
            }
        }
        const int32_t accumulated = wrap_add(base_carried, wrap_mul(cost, step_w));
        const int32_t ax = java_abs(g_col - nc);
        const int32_t ay = java_abs(g_row - nr);
        const int32_t hi = ax > ay ? ax : ay;
        const int32_t lo = ax < ay ? ax : ay;
        // weight = 5, method = 1: 5 * (10*hi + 4*lo) = 50*hi + 20*lo
        const int32_t estimate = wrap_add(accumulated, hi * 50 + lo * 20);
        if (tag == open_tag) {
            if (estimate >= priority[target]) return;
            parents[target] = static_cast<int16_t>(node);
            carried[target] = accumulated;
            priority[target] = estimate;
            heap.sift_up(heap.index_of_fast(target), priority);
        } else {
            parents[target] = static_cast<int16_t>(node);
            carried[target] = accumulated;
            priority[target] = estimate;
            node_tag[target] = open_tag;
            heap.add(target, priority);
        }
    };

    auto expand = [&](int32_t node) noexcept {
        const int32_t row = is_std ? (node / STANDARD_GRID_WIDTH) : (node / w);
        const int32_t col = node - row * w;
        const int32_t base_carried = carried[node];
        if (col > 0 && col + 1 < w && row > 0 && row + 1 < h) {
            // Fast interior path: ZERO bounds checks, ZERO nr*w+nc multiplies!
            relax_neighbor(node, base_carried, col,     row - 1, node - w,     10);
            relax_neighbor(node, base_carried, col,     row + 1, node + w,     10);
            relax_neighbor(node, base_carried, col - 1, row,     node - 1,     10);
            relax_neighbor(node, base_carried, col + 1, row,     node + 1,     10);
            relax_neighbor(node, base_carried, col - 1, row - 1, node - w - 1, 14);
            relax_neighbor(node, base_carried, col - 1, row + 1, node + w - 1, 14);
            relax_neighbor(node, base_carried, col + 1, row + 1, node + w + 1, 14);
            relax_neighbor(node, base_carried, col + 1, row - 1, node - w + 1, 14);
        } else {
            for (int32_t d = 0; d < 8; ++d) {
                const int32_t nc = col + RouteSearch::NEIGHBOURS[d][0];
                const int32_t nr = row + RouteSearch::NEIGHBOURS[d][1];
                if (static_cast<uint32_t>(nc) >= static_cast<uint32_t>(w) ||
                    static_cast<uint32_t>(nr) >= static_cast<uint32_t>(h)) {
                    continue;
                }
                relax_neighbor(node, base_carried, nc, nr, nr * w + nc, RouteSearch::NEIGHBOURS[d][2]);
            }
        }
    };

    expand(start);
    node_tag[start] = closed_tag;
    if (heap.empty()) {
        if (out_cap > 0) {
            out_nodes[0] = static_cast<int16_t>(start);
            out_count = 1;
        }
        return;
    }

    while (!heap.empty()) {
        const int32_t node = heap.pop(priority);
        node_tag[node] = closed_tag;
        expand(node);
        if (node_tag[goal] == closed_tag) {
            break;
        }
    }

    int32_t node = goal;
    int32_t n = 0;
    while (parents[node] != -1) {
        if (n < out_cap) {
            out_nodes[n] = static_cast<int16_t>(node);
        }
        ++n;
        node = parents[node];
        if (n > cells) break;
    }
    out_count = static_cast<int16_t>(n < out_cap ? n : out_cap);
}

// ============================================================================
// SegmentTests
// ============================================================================
bool SegmentTests::circle_near_segment(
    int32_t cx, int32_t cy, int32_t r,
    int32_t ax, int32_t ay, int32_t bx, int32_t by, int32_t width) noexcept {
    int32_t dx = wrap_sub(bx, ax);
    int32_t dy = wrap_sub(by, ay);
    int32_t length_sq = wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy));
    int32_t nx = ax;
    int32_t ny = ay;
    if (length_sq != 0) {
        int32_t t = wrap_add(wrap_mul(dx, wrap_sub(cx, ax)), wrap_mul(dy, wrap_sub(cy, ay)));
        if (t >= length_sq) {
            t = length_sq;
        }
        if (t < 0) {
            t = 0;
        }
        int64_t length = static_cast<int64_t>(static_cast<uint32_t>(length_sq));
        nx = wrap_add(s32((static_cast<int64_t>(t) * static_cast<int64_t>(dx)) / length), ax);
        ny = wrap_add(s32((static_cast<int64_t>(t) * static_cast<int64_t>(dy)) / length), ay);
    }
    int32_t dcy = wrap_sub(cy, ny);
    int32_t dcx = wrap_sub(cx, nx);
    int32_t dist_sq = wrap_add(wrap_mul(dcy, dcy), wrap_mul(dcx, dcx));
    int32_t wr = wrap_add(width, r);
    int32_t reach = wrap_mul(wr, wr);
    return static_cast<uint32_t>(dist_sq) <= static_cast<uint32_t>(reach);
}

bool SegmentTests::box_near_segment(
    int32_t left, int32_t bottom, int32_t right, int32_t top,
    int32_t ax, int32_t ay, int32_t bx, int32_t by, int32_t width) noexcept {
    if (!(ay > top) && !(ay < bottom) && !(ax < left) && !(ax > right)) {
        return true;
    }
    if (!(by > top) && !(by < bottom) && !(bx < left) && !(bx > right)) {
        return true;
    }
    int32_t dx = wrap_sub(bx, ax);
    int32_t dy = wrap_sub(by, ay);
    int32_t length_sq = wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy));
    int32_t px = bx;
    int32_t py = by;
    if (length_sq == 0) {
        px = ax;
        py = ay;
    } else {
        int32_t mx = fixed::div(wrap_add(right, left), 2);
        int32_t my = fixed::div(wrap_add(top, bottom), 2);
        int32_t dot = wrap_add(wrap_mul(dx, wrap_sub(mx, ax)), wrap_mul(dy, wrap_sub(my, ay)));
        int64_t s = (static_cast<int64_t>(dot) * THOUSANDTHS) /
                    static_cast<int64_t>(static_cast<uint32_t>(length_sq));
        if (s < 0) {
            px = ax;
            py = ay;
        } else if (s <= THOUSANDTHS) {
            px = wrap_add(s32((s * static_cast<int64_t>(dx)) / THOUSANDTHS), ax);
            py = wrap_add(s32((s * static_cast<int64_t>(dy)) / THOUSANDTHS), ay);
        }
    }
    int32_t qx = px > left ? (px < right ? px : right) : left;
    int32_t qy = py > bottom ? (py < top ? py : top) : bottom;
    int32_t dpx = wrap_sub(px, qx);
    int32_t dpy = wrap_sub(py, qy);
    int32_t dist_sq = wrap_add(wrap_mul(dpx, dpx), wrap_mul(dpy, dpy));
    return static_cast<uint32_t>(dist_sq) <= static_cast<uint32_t>(wrap_mul(width, width));
}

Vec2i SegmentTests::nearest_point(
    int32_t ax, int32_t ay, int32_t bx, int32_t by, int32_t px, int32_t py) noexcept {
    int32_t dx = wrap_sub(bx, ax);
    int32_t dy = wrap_sub(by, ay);
    int32_t length_sq = wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy));
    if (length_sq == 0) {
        return Vec2i{ax, ay};
    }
    int32_t dot = wrap_add(wrap_mul(wrap_sub(px, ax), dx), wrap_mul(wrap_sub(py, ay), dy));
    int64_t s = (static_cast<int64_t>(dot) * THOUSANDTHS) /
                static_cast<int64_t>(static_cast<uint32_t>(length_sq));
    if (s < 0) {
        return Vec2i{ax, ay};
    }
    if (s > THOUSANDTHS) {
        return Vec2i{bx, by};
    }
    return Vec2i{
        wrap_add(s32((s * static_cast<int64_t>(dx)) / THOUSANDTHS), ax),
        wrap_add(s32((s * static_cast<int64_t>(dy)) / THOUSANDTHS), ay)
    };
}

// ============================================================================
// SpatialIndex
// ============================================================================
void SpatialIndex::init(int32_t cells_wide, int32_t cells_high) {
    Dimensions dims = dimensions(cells_wide, cells_high);
    if (dims.high > MAX_BUCKET_HEIGHT) {
        throw std::invalid_argument("an arena of more than 64 bucket rows is not supported");
    }
    if (dims.wide <= 0 || dims.high <= 0 ||
        dims.wide > MAX_BUCKET_WIDTH || dims.wide * dims.high > MAX_BUCKETS) {
        throw std::invalid_argument("SpatialIndex dimensions out of POD bounds");
    }
    width = dims.wide;
    high = dims.high;
    entity_count = 0;
    filled_count = 0;
    entry_count = 0;
    free_result_lists = RESULT_LIST_POOL_SIZE;
    pool_in_use_mask = 0;
    populated = false;
    generic_insert = false;
    int32_t total_buckets = width * high;
    for (int32_t i = 0; i < total_buckets; ++i) {
        bucket_head[i] = -1;
        bucket_tail[i] = -1;
    }
    for (int32_t cx = 0; cx < width; ++cx) {
        occupied[cx] = visible_rows[0][cx] = visible_rows[1][cx] = 0;
    }
    occupied_cols = 0;
}

int32_t SpatialIndex::slot_of(GridEntity* entity) {
    for (int32_t slot = 0; slot < entity_count; ++slot) {
        if (entities[slot] == entity) {
            return slot;
        }
    }
    if (entity_count >= MAX_ENTITIES) {
        throw std::length_error("SpatialIndex entity capacity exceeded");
    }
    entities[entity_count] = entity;
    return entity_count++;
}

void SpatialIndex::insert(GridEntity* entity) {
    if (entity == nullptr) {
        return;
    }
    int32_t radius = entity->collision_radius;
    if (radius < 1) {
        return;
    }
    int32_t slot = slot_of(entity);
    // Generic insert allows a second insertion of the same pointer after
    // a team change. Fall back to full occupancy for this build.
    generic_insert = true;
    entity_team[slot] = (entity->side == NEUTRAL_SIDE) ? int8_t{-1} : static_cast<int8_t>(entity->side & 1);
    int32_t margin = entity->movement_active ? wrap_add(radius, MOVING_ENTITY_MARGIN) : radius;
    int32_t x_low = wrap_sub(entity->x, margin) >> BUCKET_SHIFT;
    int32_t x_high = wrap_add(entity->x, margin) >> BUCKET_SHIFT;
    int32_t y_low = wrap_sub(entity->y, margin) >> BUCKET_SHIFT;
    int32_t y_high = wrap_add(entity->y, margin) >> BUCKET_SHIFT;
    if (x_low <= x_high && y_low <= y_high) {
        for (int32_t cx = x_low; cx <= x_high; ++cx) {
            if (cx < 0 || cx >= width) {
                continue;
            }
            for (int32_t cy = y_low; cy <= y_high; ++cy) {
                if (cy < 0 || cy >= high) {
                    continue;
                }
                int32_t b = width * cy + cx;
                if (entry_count >= MAX_BUCKET_ENTRIES) {
                    throw std::length_error("SpatialIndex bucket entry pool exceeded");
                }
                int16_t node_idx = static_cast<int16_t>(entry_count++);
                entry_slot[node_idx] = static_cast<int16_t>(slot);
                entry_next[node_idx] = -1;
                if (bucket_head[b] == -1) {
                    bucket_head[b] = node_idx;
                    bucket_tail[b] = node_idx;
                    filled[filled_count++] = static_cast<int16_t>(b);
                    occupied[cx] |= (uint64_t{1} << cy);
                    occupied_cols |= (uint32_t{1} << cx);
                } else {
                    entry_next[bucket_tail[b]] = node_idx;
                    bucket_tail[b] = node_idx;
                }
            }
        }
    }
    populated = true;
}

void SpatialIndex::insert_unique_slot(GridEntity* entity, int16_t view_slot) noexcept {
    if (entity == nullptr) {
        return;
    }
    int32_t radius = entity->collision_radius;
    if (radius < 1 || entity_count >= MAX_ENTITIES) {
        return;
    }
    int32_t slot = entity_count++;
    entities[slot] = entity;
    entity_view_slots[slot] = view_slot;
    entity_team[slot] = (entity->side == NEUTRAL_SIDE) ? int8_t{-1} : static_cast<int8_t>(entity->side & 1);
    int32_t margin = entity->movement_active ? wrap_add(radius, MOVING_ENTITY_MARGIN) : radius;
    int32_t x_low = wrap_sub(entity->x, margin) >> BUCKET_SHIFT;
    int32_t x_high = wrap_add(entity->x, margin) >> BUCKET_SHIFT;
    int32_t y_low = wrap_sub(entity->y, margin) >> BUCKET_SHIFT;
    int32_t y_high = wrap_add(entity->y, margin) >> BUCKET_SHIFT;
    if (x_low <= x_high && y_low <= y_high) {
        int32_t cx0 = x_low > 0 ? x_low : 0;
        int32_t cx1 = x_high < width ? x_high : (width - 1);
        int32_t cy0 = y_low > 0 ? y_low : 0;
        int32_t cy1 = y_high < high ? y_high : (high - 1);
        const uint64_t rows = cy0 <= cy1 ? row_range(cy0, cy1) : 0;
        const int team = entity_team[slot];
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            if (team != 0) visible_rows[0][cx] |= rows;
            if (team != 1) visible_rows[1][cx] |= rows;
            uint64_t occ = occupied[cx];
            for (int32_t cy = cy0; cy <= cy1; ++cy) {
                int32_t b = width * cy + cx;
                if (entry_count >= MAX_BUCKET_ENTRIES) {
                    occupied[cx] = occ;
                    if (occ != 0) occupied_cols |= (uint32_t{1} << cx);
                    populated = true;
                    return;
                }
                int16_t node_idx = static_cast<int16_t>(entry_count++);
                entry_slot[node_idx] = static_cast<int16_t>(slot);
                entry_next[node_idx] = -1;
                if (bucket_head[b] == -1) {
                    bucket_head[b] = node_idx;
                    bucket_tail[b] = node_idx;
                    filled[filled_count++] = static_cast<int16_t>(b);
                    occ |= (uint64_t{1} << cy);
                } else {
                    entry_next[bucket_tail[b]] = node_idx;
                    bucket_tail[b] = node_idx;
                }
            }
            occupied[cx] = occ;
            if (occ != 0) occupied_cols |= (uint32_t{1} << cx);
        }
    }
    populated = true;
}

void SpatialIndex::insert_unique(GridEntity* entity) noexcept {
    insert_unique_slot(entity, -1);
}

int32_t SpatialIndex::query_circle_slots(
    int32_t x, int32_t y, int32_t radius,
    bool building_aware, bool kings_last,
    int16_t* out_slots, int32_t max_out,
    int8_t skip_team) const noexcept {
    if (occupied_cols == 0) {
        return 0;
    }
    int32_t x_low = wrap_sub(x, radius) >> BUCKET_SHIFT;
    int32_t x_high = wrap_add(x, radius) >> BUCKET_SHIFT;
    int32_t y_low = wrap_sub(y, radius) >> BUCKET_SHIFT;
    int32_t y_high = wrap_add(y, radius) >> BUCKET_SHIFT;
    if (x_low > x_high || y_low > y_high) {
        return 0;
    }
    const int32_t first_cx = x_low > 0 ? x_low : 0;
    const int32_t last_cx = x_high < width ? x_high : (width - 1);
    if (first_cx > last_cx) {
        return 0;
    }
    uint32_t col_mask = (last_cx >= 31 ? ~uint32_t{0} : ((uint32_t{1} << (last_cx + 1)) - 1u))
                      & (~uint32_t{0} << first_cx);
    uint32_t cols = occupied_cols & col_mask;
    if (cols == 0) {
        return 0;
    }
    uint64_t row_mask = row_range(y_low, y_high);
    if (row_mask == 0) {
        return 0;
    }
    uint64_t seen0 = 0;
    uint64_t seen1 = 0;
    uint64_t seen2 = 0;
    auto check_and_mark = [&](int32_t slot) noexcept -> bool {
        if (slot < 64) {
            uint64_t bit = uint64_t{1} << slot;
            if (seen0 & bit) return true;
            seen0 |= bit;
            return false;
        }
        if (slot < 128) {
            uint64_t bit = uint64_t{1} << (slot - 64);
            if (seen1 & bit) return true;
            seen1 |= bit;
            return false;
        }
        uint64_t bit = uint64_t{1} << (slot - 128);
        if (seen2 & bit) return true;
        seen2 |= bit;
        return false;
    };
    int16_t king_slots[16];
    int32_t king_count = 0;
    int32_t out_n = 0;
    const auto* rows_by_col = !generic_insert && static_cast<unsigned>(skip_team) < 2 ? visible_rows[skip_team] : occupied;
    if (!building_aware) {
        for (; cols != 0; cols &= cols - 1) {
            int32_t cx = __builtin_ctz(cols);
            for (uint64_t rows = rows_by_col[cx] & row_mask; rows != 0; rows &= rows - 1) {
                int32_t cy = __builtin_ctzll(rows);
                int32_t b = width * cy + cx;
                for (int16_t e = bucket_head[b]; e != -1; e = entry_next[e]) {
                    int32_t slot = entry_slot[e];
                    if (entity_team[slot] == skip_team) {
                        continue;
                    }
                    if (check_and_mark(slot)) {
                        continue;
                    }
                    const GridEntity* entity = entities[slot];
                    if (!ShapeTests::within_circle(*entity, x, y, radius)) {
                        continue;
                    }
                    const int16_t vs = entity_view_slots[slot];
                    if (kings_last && entity->crown_tower) {
                        if (king_count < 16) {
                            king_slots[king_count++] = vs;
                        }
                    } else if (out_n < max_out) {
                        out_slots[out_n++] = vs;
                    }
                }
            }
        }
    } else {
        for (; cols != 0; cols &= cols - 1) {
            int32_t cx = __builtin_ctz(cols);
            for (uint64_t rows = rows_by_col[cx] & row_mask; rows != 0; rows &= rows - 1) {
                int32_t cy = __builtin_ctzll(rows);
                int32_t b = width * cy + cx;
                for (int16_t e = bucket_head[b]; e != -1; e = entry_next[e]) {
                    int32_t slot = entry_slot[e];
                    if (entity_team[slot] == skip_team) {
                        continue;
                    }
                    if (check_and_mark(slot)) {
                        continue;
                    }
                    const GridEntity* entity = entities[slot];
                    if (!ShapeTests::within_circle_shape(*entity, x, y, radius)) {
                        continue;
                    }
                    const int16_t vs = entity_view_slots[slot];
                    if (kings_last && entity->crown_tower) {
                        if (king_count < 16) {
                            king_slots[king_count++] = vs;
                        }
                    } else if (out_n < max_out) {
                        out_slots[out_n++] = vs;
                    }
                }
            }
        }
    }
    if (kings_last) {
        for (int32_t i = king_count - 1; i >= 0 && out_n < max_out; --i) {
            out_slots[out_n++] = king_slots[i];
        }
    }
    return out_n;
}

int32_t SpatialIndex::list_slots(bool kings_last, int16_t* out_slots, int32_t max_out,
                                 int8_t skip_team) const noexcept {
    if (occupied_cols == 0) {
        return 0;
    }
    uint64_t seen0 = 0;
    uint64_t seen1 = 0;
    uint64_t seen2 = 0;
    auto check_and_mark = [&](int32_t slot) noexcept -> bool {
        if (slot < 64) {
            uint64_t bit = uint64_t{1} << slot;
            if (seen0 & bit) return true;
            seen0 |= bit;
            return false;
        }
        if (slot < 128) {
            uint64_t bit = uint64_t{1} << (slot - 64);
            if (seen1 & bit) return true;
            seen1 |= bit;
            return false;
        }
        uint64_t bit = uint64_t{1} << (slot - 128);
        if (seen2 & bit) return true;
        seen2 |= bit;
        return false;
    };
    int16_t king_slots[16];
    int32_t king_count = 0;
    int32_t out_n = 0;
    for (uint32_t cols = occupied_cols; cols != 0; cols &= cols - 1) {
        int32_t cx = __builtin_ctz(cols);
        for (uint64_t rows = occupied[cx]; rows != 0; rows &= rows - 1) {
            int32_t cy = __builtin_ctzll(rows);
            int32_t b = width * cy + cx;
            for (int16_t e = bucket_head[b]; e != -1; e = entry_next[e]) {
                int32_t slot = entry_slot[e];
                if (entity_team[slot] == skip_team) {
                    continue;
                }
                if (check_and_mark(slot)) {
                    continue;
                }
                const int16_t vs = entity_view_slots[slot];
                if (kings_last && entities[slot]->crown_tower) {
                    if (king_count < 16) {
                        king_slots[king_count++] = vs;
                    }
                } else if (out_n < max_out) {
                    out_slots[out_n++] = vs;
                }
            }
        }
    }
    if (kings_last) {
        for (int32_t i = king_count - 1; i >= 0 && out_n < max_out; --i) {
            out_slots[out_n++] = king_slots[i];
        }
    }
    return out_n;
}

void SpatialIndex::clear() noexcept {
    for (int32_t i = 0; i < filled_count; ++i) {
        int32_t b = filled[i];
        bucket_head[b] = -1;
        bucket_tail[b] = -1;
    }
    if (occupied_cols != 0) {
        for (uint32_t cols = occupied_cols; cols != 0; cols &= cols - 1) {
            const auto cx = __builtin_ctz(cols);
            occupied[cx] = visible_rows[0][cx] = visible_rows[1][cx] = 0;
        }
        occupied_cols = 0;
    }
    filled_count = 0;
    entry_count = 0;
    entity_count = 0;
    populated = false;
    generic_insert = false;
}

SpatialResult* SpatialIndex::acquire_result_list() noexcept {
    if (free_result_lists <= 0) {
        return nullptr;
    }
    int32_t slot = -1;
    for (int32_t i = 0; i < RESULT_LIST_POOL_SIZE; ++i) {
        if ((pool_in_use_mask & static_cast<uint16_t>(uint16_t{1} << i)) == 0u) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        return nullptr;
    }
    pool_in_use_mask |= static_cast<uint16_t>(uint16_t{1} << slot);
    free_result_lists--;
    result_pool[slot].count = 0;
    return &result_pool[slot];
}

void SpatialIndex::release(SpatialResult* result) noexcept {
    if (result == nullptr) {
        return;
    }
    if (result >= result_pool && result < result_pool + RESULT_LIST_POOL_SIZE) {
        int32_t slot = static_cast<int32_t>(result - result_pool);
        uint16_t bit = static_cast<uint16_t>(uint16_t{1} << slot);
        if ((pool_in_use_mask & bit) != 0u) {
            pool_in_use_mask &= static_cast<uint16_t>(~bit);
            free_result_lists++;
        }
    } else if (free_result_lists < RESULT_LIST_POOL_SIZE) {
        free_result_lists++;
        if (pool_in_use_mask != 0u) {
            int32_t lowest = __builtin_ctz(pool_in_use_mask);
            pool_in_use_mask &= static_cast<uint16_t>(~(uint16_t{1} << lowest));
        }
    }
}

bool SpatialIndex::accepts(const GridEntity& entity, const SpatialQuery& q) noexcept {
    if (q.half_height != 0) {
        if (q.building_aware && entity.building) {
            return ShapeTests::box_overlap(entity, q.x, q.y, q.radius, q.half_height);
        }
        return ShapeTests::within_box(
            entity,
            wrap_sub(q.x, q.radius),
            wrap_sub(q.y, q.half_height),
            wrap_mul(2, q.radius),
            wrap_mul(2, q.half_height));
    }
    if (q.building_aware) {
        return ShapeTests::within_circle_shape(entity, q.x, q.y, q.radius);
    }
    return ShapeTests::within_circle(entity, q.x, q.y, q.radius);
}

void SpatialIndex::move_kings_last(SpatialResult& res) noexcept {
    // Matches Java's reverse scan: non-kings keep forward order, crown towers appear at end in reverse order.
    GridEntity* kings[MAX_ENTITIES];
    int32_t non_king_count = 0;
    int32_t king_count = 0;
    for (int32_t i = 0; i < res.count; ++i) {
        if (!res.items[i]->crown_tower) {
            res.items[non_king_count++] = res.items[i];
        } else {
            kings[king_count++] = res.items[i];
        }
    }
    for (int32_t i = king_count - 1; i >= 0; --i) {
        res.items[non_king_count++] = kings[i];
    }
}

SpatialResult* SpatialIndex::query(const SpatialQuery& q) noexcept {
    SpatialResult* res = acquire_result_list();
    if (res == nullptr) {
        return nullptr;
    }
    int32_t x_low = wrap_sub(q.x, q.radius) >> BUCKET_SHIFT;
    int32_t x_high = wrap_add(q.x, q.radius) >> BUCKET_SHIFT;
    int32_t y_low = wrap_sub(q.y, q.radius) >> BUCKET_SHIFT;
    int32_t y_high = wrap_add(q.y, q.radius) >> BUCKET_SHIFT;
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
                if (q.type_mask >= 1 &&
                    ((static_cast<uint32_t>(q.type_mask) >>
                      (static_cast<uint32_t>(entity->type) & 31u)) & 1u) == 0u) {
                    continue;
                }
                if (q.exclude_team != -1 && team(*entity) == q.exclude_team) {
                    continue;
                }
                if (!accepts(*entity, q)) {
                    continue;
                }
                res->items[res->count++] = entity;
            }
        }
    }
    if (res->count > 0 && q.kings_last) {
        move_kings_last(*res);
    }
    return res;
}

SpatialResult* SpatialIndex::list_query(bool kings_last) noexcept {
    SpatialResult* res = acquire_result_list();
    if (res == nullptr) {
        return nullptr;
    }
    uint64_t seen[SEEN_WORDS] = {};
    for (int32_t cx = 0; cx < width; ++cx) {
        for (uint64_t rows = occupied[cx]; rows != 0; rows &= rows - 1) {
            int32_t cy = __builtin_ctzll(rows);
            int32_t b = width * cy + cx;
            for (int16_t e = bucket_head[b]; e != -1; e = entry_next[e]) {
                int32_t slot = entry_slot[e];
                if (!is_marked(seen, slot)) {
                    mark_seen(seen, slot);
                    res->items[res->count++] = entities[slot];
                }
            }
        }
    }
    if (kings_last && res->count > 0) {
        // Stable partition: non-kings first in bucket order, then crown towers in bucket order.
        GridEntity* kings[MAX_ENTITIES];
        int32_t non_king_count = 0;
        int32_t king_count = 0;
        for (int32_t i = 0; i < res->count; ++i) {
            if (!res->items[i]->crown_tower) {
                res->items[non_king_count++] = res->items[i];
            } else {
                kings[king_count++] = res->items[i];
            }
        }
        for (int32_t i = 0; i < king_count; ++i) {
            res->items[non_king_count + i] = kings[i];
        }
    }
    return res;
}

} // namespace crsim
