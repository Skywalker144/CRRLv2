// Ported from crforge core/src/main/java/org/crforge/core/battle/expression/{BattleFunctions,Builtins,Expression,ExpressionCompiler,ExpressionEnvironment,ExpressionEvaluator,ExpressionException}.java
// and core/src/main/java/org/crforge/core/battle/filter/{FilterSubject,GameObjectFilter,ObjectCensus}.java
// @ c82e2d0f (https://github.com/voonhous/crforge)
#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

#include "crsim/core_types.hpp"

namespace crsim {

// ============================================================================
// Expression Bytecode Constants & Opcodes
// ============================================================================
inline constexpr int32_t MAX_EXPR_WORDS = 256;
inline constexpr int32_t MAX_EXPR_STACK = 64;

enum ExprOp : int32_t {
    OP_PUSH             = 1,
    OP_BUILTIN          = 2,
    OP_CALL             = 3,
    OP_ADD              = 4,
    OP_SUBTRACT         = 5,
    OP_MULTIPLY         = 6,
    OP_DIVIDE           = 7,
    OP_MODULO           = 8,
    OP_LESS             = 9,
    OP_LESS_OR_EQUAL    = 10,
    OP_GREATER          = 11,
    OP_GREATER_OR_EQUAL = 12,
    OP_EQUAL            = 13,
    OP_NOT_EQUAL        = 14,
    OP_NEGATE           = 15,
    OP_NOT              = 16,
    OP_AND              = 17,
    OP_OR               = 18,
};

// ============================================================================
// ExpressionException (thrown only during cold-path compilation)
// ============================================================================
class ExpressionException : public std::runtime_error {
public:
    explicit ExpressionException(const std::string& message) : std::runtime_error(message) {}
    explicit ExpressionException(const char* message) : std::runtime_error(message) {}
};

// ============================================================================
// Expression (fixed-capacity POD bytecode, zero heap allocation)
// ============================================================================
struct Expression {
    int32_t code[MAX_EXPR_WORDS] = {};
    int32_t length = 0;
    int32_t max_depth = 0;

    constexpr bool empty() const noexcept { return length == 0; }

    bool operator==(const Expression& other) const noexcept {
        if (length != other.length || max_depth != other.max_depth) {
            return false;
        }
        for (int32_t i = 0; i < length; ++i) {
            if (code[i] != other.code[i]) {
                return false;
            }
        }
        return true;
    }

    bool operator!=(const Expression& other) const noexcept { return !(*this == other); }
};

static_assert(std::is_trivially_copyable_v<Expression>, "Expression must be trivially copyable POD");

// ============================================================================
// BattleFunctions (all 59 battle expression functions, IDs 0..58)
// ============================================================================
enum BattleFuncId : int32_t {
    BF_X                                = 0,
    BF_Y                                = 1,
    BF_TEAM_INDEX                       = 2,
    BF_HP                               = 3,
    BF_MAX_HP                           = 4,
    BF_TARGET_IN_RANGE                  = 5,
    BF_TARGET_HP                        = 6,
    BF_TARGET_MAX_HP                    = 7,
    BF_TARGET_IS_GROUND                 = 8,
    BF_IS_MOVING                        = 9,
    BF_HIT_TIMER                        = 10,
    BF_ATTACK_COUNT                     = 11,
    BF_IS_COMBAT_ENABLED                = 12,
    BF_SHOULD_HIDE                      = 13,
    BF_TIMELINE_INDEX                   = 14,
    BF_TIMELINE_CURRENT_MS              = 15,
    BF_TIMELINE_TOTAL_MS                = 16,
    BF_IS_DAMAGED                       = 17,
    BF_KING_TOWER_DAMAGED               = 18,
    BF_COOP_KING_TOWER_DAMAGED          = 19,
    BF_TOWER_DESTROYED                  = 20,
    BF_COOP_TOWER_DESTROYED             = 21,
    BF_IS_NPC_BATTLE                    = 22,
    BF_IS_NPC_AVATAR                    = 23,
    BF_RANDOM_CHANCE                    = 24,
    BF_RAND                             = 25,
    BF_SET_CONTEXT_TO_AOE_FOLLOW_OBJECT = 26,
    BF_TIMER                            = 27,
    BF_TEAM_Y_DIRECTION                 = 28,
    BF_HAS_DATA                         = 29,
    BF_GET_RADIUS                       = 30,
    BF_GET_PING_PONG_PROJECTILE_DISTANCE = 31,
    BF_IS_KAMIKAZING                    = 32,
    BF_IS_CLONE                         = 33,
    BF_GET_SPEED                        = 34,
    BF_IS_ACTIVE_OR_SECONDARY_CHAMPION  = 35,
    BF_MAP_WIDTH                        = 36,
    BF_MAP_HEIGHT                       = 37,
    BF_MAP_TILE_WIDTH                   = 38,
    BF_MAP_TILE_HEIGHT                  = 39,
    BF_IS_DEPLOYING                     = 40,
    BF_IS_FLYING                        = 41,
    BF_IS_GROUNDED                      = 42,
    BF_IS_CHAMPION                      = 43,
    BF_HAS_CROWN_TOWER_IN_RANGE         = 44,
    BF_GROUP_COUNT                      = 45,
    BF_TARGET_IS_CROWN_TOWER            = 46,
    BF_ABILITY_CHARGES_LEFT             = 47,
    BF_IS_VALID_POSITION                = 48,
    BF_IS_DODGING_DAMAGE                = 49,
    BF_IS_CROWN_TOWER                   = 50,
    BF_CHARACTER_LEVEL                  = 51,
    BF_IS_ENOUGH_TO_KILL_TARGET         = 52,
    BF_IS_CONTAINED_BY_CIRCLE           = 53,
    BF_COLLISION_RADIUS                 = 54,
    BF_DIRECTION_OFFSET_X               = 55,
    BF_DIRECTION_OFFSET_Y               = 56,
    BF_DAMAGE                           = 57,
    BF_CROWN_TOWER_DAMAGE               = 58,
    BF_COUNT                            = 59,
};

struct BattleFuncEntry {
    const char* name;
    int32_t id;
    int32_t min_args;
    int32_t max_args;
};

struct BattleFunctions {
    static constexpr int32_t COUNT = BF_COUNT;

    static const std::array<BattleFuncEntry, COUNT>& all() noexcept;
    static const BattleFuncEntry* by_name(std::string_view name) noexcept;
    static const BattleFuncEntry* by_id(int32_t id) noexcept;
    static int32_t id(std::string_view name);
};

// ============================================================================
// Builtins (all 7 builtins: min, max, abs, clamp, select, logx10000, log10x10000)
// Pure integer implementation (zero floating-point instructions)
// ============================================================================
enum BuiltinId : int32_t {
    BUILTIN_MIN         = 1,
    BUILTIN_MAX         = 2,
    BUILTIN_ABS         = 3,
    BUILTIN_CLAMP       = 4,
    BUILTIN_SELECT      = 5,
    BUILTIN_LOGX10000   = 6,
    BUILTIN_LOG10X10000 = 7,
};

struct BuiltinEntry {
    int32_t id = 0;
    int32_t arguments = 0;
};

struct Builtins {
    static std::optional<BuiltinEntry> resolve(std::string_view name) noexcept;
    static int32_t call(int32_t id, const int32_t* args, int32_t arg_count);

    // Pure-integer bit-exact ports of (int) Math.round(Math.log(x) * 10000)
    // and (int) Math.round(Math.log10(x) * 10000). Returns 0 for x <= 0.
    static int32_t log_x10000(int32_t x) noexcept;
    static int32_t log10_x10000(int32_t x) noexcept;
};

// ============================================================================
// ExpressionEnvironment (abstract interface for BattleWorld integration)
// ============================================================================
struct ExprFunction {
    int32_t id = 0;
    int32_t min_args = 0;
    int32_t max_args = 0;
};

class ExpressionEnvironment {
public:
    virtual ~ExpressionEnvironment() = default;

    // Resolve a function symbol by name. Returns std::nullopt if none.
    virtual std::optional<ExprFunction> resolve(std::string_view name) const = 0;

    // Resolve a compile-time fixed symbol (e.g. context key #name). Returns std::nullopt if none.
    virtual std::optional<int32_t> constant(std::string_view name) const {
        (void)name;
        return std::nullopt;
    }

    // Evaluate a function call on the hot path. Zero heap allocation.
    // args points to arg_count contiguous int32_t values in left-to-right order (nullptr if 0).
    virtual int32_t call(int32_t id, const int32_t* args, int32_t arg_count) = 0;
};

// ============================================================================
// ExpressionCompiler & ExpressionEvaluator
// ============================================================================
class ExpressionCompiler {
public:
    static Expression compile(std::string_view text, const ExpressionEnvironment* env);
    static Expression compile(std::string_view text,
                              const ExpressionEnvironment* env,
                              bool allow_empty,
                              bool fold);
    static int32_t compute_max_depth(const int32_t* code, int32_t length) noexcept;
};

class ExpressionEvaluator {
public:
    // Zero-allocation stack-machine evaluation over signed 32-bit integers.
    static int32_t evaluate(const Expression& expression, ExpressionEnvironment* env);
    static int32_t apply(int32_t op, int32_t a, int32_t b);
};

// ============================================================================
// FilterNameSet (POD fixed-capacity string set, zero heap allocation)
// ============================================================================
inline constexpr int32_t MAX_FILTER_NAMES = 32;
inline constexpr int32_t MAX_FILTER_NAME_LEN = 64;

struct FilterNameSet {
    char entries[MAX_FILTER_NAMES][MAX_FILTER_NAME_LEN] = {};
    uint8_t lengths[MAX_FILTER_NAMES] = {};
    int32_t count = 0;

    constexpr bool empty() const noexcept { return count == 0; }
    constexpr int32_t size() const noexcept { return count; }
    constexpr void clear() noexcept { count = 0; }

    bool add(std::string_view name) noexcept;
    bool contains(std::string_view name) const noexcept;
    std::string_view at(int32_t index) const noexcept;
};

static_assert(std::is_trivially_copyable_v<FilterNameSet>, "FilterNameSet must be trivially copyable POD");

// ============================================================================
// FilterSubject (abstract interface for battle objects queried by GameObjectFilter)
// ============================================================================
class FilterSubject {
public:
    static constexpr int32_t AREA_EFFECT = 3;
    static constexpr int32_t PROJECTILE  = 4;
    static constexpr int32_t CHARACTER   = 5;
    static constexpr int32_t GOBLIN_REF  = 6;

    // GridEntityState values referenced by GameObjectFilter (from crforge GridEntityState.java)
    static constexpr int32_t STATE_DASHING                    = 3;
    static constexpr int32_t STATE_JUMPING                    = 5;
    static constexpr int32_t STATE_CLONE_SETUP                = 8;
    static constexpr int32_t STATE_FOLLOWING_REMOVED          = 12;
    static constexpr int32_t STATE_FOLLOWING_REMOVED_BUILDING = 13;

    virtual ~FilterSubject() = default;

    virtual int32_t object_type() const = 0;
    virtual int32_t team() const = 0;
    virtual uint64_t tags() const = 0;
    virtual bool crown_tower() const = 0;
    virtual bool building() const = 0;
    virtual bool alive() const = 0;
    virtual bool hidden() const = 0;
    virtual bool underground() const = 0;
    virtual bool summoner() const = 0;
    virtual bool flying() const = 0;
    virtual bool has_hit_points() const = 0;
    virtual bool princess_tower() const = 0;
    virtual bool is_clone() const = 0;
    virtual bool attached_child() const = 0;
    virtual std::string_view row_name() const = 0;

    virtual int32_t row_global_id() const {
        throw std::logic_error("the row of this object carries no global id");
    }

    virtual int32_t state() const = 0;
    virtual int32_t dash_immune_ms() const = 0;
    virtual int32_t dash_immunity_left_ms() const = 0;
    virtual int32_t invisible_counter() const = 0;
    virtual bool ignores_pushback() const = 0;
    virtual bool kamikaze() const = 0;
    virtual bool ignores_resurrect() const = 0;

    virtual bool buffed_by(const FilterNameSet& rows, int32_t applier_id) const {
        (void)rows;
        (void)applier_id;
        return false;
    }
};

// ============================================================================
// GameObjectFilter (trivially copyable POD filter, exact crforge semantics)
// ============================================================================
struct GameObjectFilter {
    bool match_team_own = false;
    bool match_team_enemy = false;
    bool match_type_characters = false;
    bool match_type_buildings = false;
    bool match_type_projectiles = false;
    bool match_type_aoe = false;
    bool match_type_goblin_ref = false;
    bool match_towers = false;

    bool filter_hidden = false;
    bool filter_invisible = false;
    bool filter_underground = false;
    bool filter_buildings = false;
    bool filter_towers = false;
    bool filter_summoner = false;
    bool filter_flying = false;
    bool filter_jumping = false;
    bool filter_dash_immune = false;
    bool filter_dragging = false;
    bool filter_cloning = false;
    bool filter_if_no_hitpoint_component = false;
    bool filter_pushback_ignore = false;
    bool match_attached_children = false;
    bool filter_same_objects = false;
    uint64_t filter_tags = 0;
    bool filter_princess_towers = false;

    // Columns defaulted to true in crforge (client 16.635.1 / 17.456 loader defaults)
    bool filter_dead = true;
    bool respect_dodging_damage_cooldown = true;

    bool filter_clones = false;
    bool match_self = false;
    bool filter_self = false;
    bool filter_kamikaze = false;
    bool filter_ignore_resurrect = false;

    FilterNameSet include_characters_with_data{};
    FilterNameSet exclude_characters_with_data{};
    FilterNameSet require_buffs_from_asker{};
    FilterNameSet refuse_buffs_from_asker{};

    bool matches(const FilterSubject& object, int32_t team, std::string_view name) const;
    bool matches(const FilterSubject& object, int32_t team, std::string_view name, bool asker) const;
    bool matches(const FilterSubject& object,
                 int32_t team,
                 std::string_view name,
                 bool asker,
                 int32_t asker_id) const;

private:
    void refuse_checkers_without_asker() const;
    bool dodging_damage(const FilterSubject& object, int32_t state) const;
    bool passes(const FilterSubject& object, int32_t team, std::string_view name) const;
};

static_assert(std::is_trivially_copyable_v<GameObjectFilter>, "GameObjectFilter must be trivially copyable POD");

// ============================================================================
// ObjectCensus (zero-allocation non-owning view of live objects in id order)
// ============================================================================
struct ObjectCensus {
    const FilterSubject* const* objects = nullptr;
    int32_t count = 0;
    int32_t team = TEAM_NONE;
    std::string_view row_name{};

    // Filters live objects into a caller-owned buffer without heap allocation.
    // Returns the number of matching subjects written (up to max_out).
    int32_t collect_matching(const GameObjectFilter& filter,
                             const FilterSubject** out_buf,
                             int32_t max_out) const;
};

} // namespace crsim
