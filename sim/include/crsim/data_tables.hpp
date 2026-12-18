// Ported from crforge core/src/main/java/org/crforge/core/battle/data/{GameTables,GameTable,GameRow,RowReader,BattleRecords,UnitRecords,CardRecords,BuffRecords,ProjectileRecords,AreaEffectRecords,FilterRecords,DamageTypeRecords,DamageTypeRow,HealTypeRecords,ActionRows,GameAction,ActionBinding,CycleReference,GameVersions}.java
// @ c82e2d0f (https://github.com/voonhous/crforge)
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "crsim/core_types.hpp"

namespace crsim {

// ============================================================================
// Binary Format Constants & Section IDs (CRTB v1)
// ============================================================================
inline constexpr char CRTB_MAGIC[4] = {'C', 'R', 'T', 'B'};
inline constexpr uint32_t CRTB_SCHEMA_VERSION = 1;
inline constexpr uint32_t CRTB_FLAG_CLIENT_17 = 1u << 0;

using StringId = int32_t;
inline constexpr StringId INVALID_STRING_ID = -1;

// Exact crforge constants
inline constexpr int32_t STANDARD_SIGHT_CLIP = 1000;
inline constexpr int32_t DEFAULT_PROJECTILE_MAX_TARGETS = 1000;
inline constexpr int32_t ATTACK_SEQ_ROW_DAMAGE = -1;
inline constexpr int32_t ATTACK_SEQ_ROW_BUFF_TIME = -1;
inline constexpr int32_t VARIANT_TRIGGER_SCALE = 10;
inline constexpr int32_t MATCH_ELIXIR_SCALE = 10000;
inline constexpr int32_t REPLAY_IDS_PER_TABLE = 1000000;

// Action update phases (EntityActions.java / BattleAction.java)
inline constexpr int32_t ACTION_PHASE_ANY = 0;
inline constexpr int32_t ACTION_PHASE_POST_TICK_INIT = 1;
inline constexpr int32_t ACTION_PHASE_POST_COMPONENT_TICK = 2;
inline constexpr int32_t ACTION_PHASE_POST_GAME_OBJECT_TICK = 3;

// Projectile deflection behaviour bits (ProjectileData.java)
inline constexpr int32_t PROJ_NO_DEFLECT = 1;
inline constexpr int32_t PROJ_INVERT_DIRECTION = 2;
inline constexpr int32_t PROJ_CHECK_ONLY_TARGET_POSITION = 4;
inline constexpr int32_t PROJ_USE_SPELLS_TOWER_DAMAGE_MUL = 8;
inline constexpr int32_t PROJ_IGNORE_HEIGHT = 16;

// Damage type flag bits (DamageTypeRow.java / TakeDamage.java / BuffDamage.java / ActionRows.java:2681)
inline constexpr uint32_t DMG_FLAG_REFLECTED = 1u << 0;
inline constexpr uint32_t DMG_FLAG_NO_SCALING = 1u << 1;
inline constexpr uint32_t DMG_FLAG_NO_PROTECTION = 1u << 2;
inline constexpr uint32_t DMG_FLAG_NO_AMPLIFICATION = 1u << 3;
inline constexpr uint32_t DMG_FLAG_DAMAGES_HIDDEN = 1u << 4;
inline constexpr uint32_t DMG_FLAG_NO_COUNTER = 1u << 5;

// ============================================================================
// Exact crforge Pure Helpers (bit-exact Java integer semantics)
// ============================================================================

// Ported from crforge core/src/main/java/org/crforge/core/battle/action/ActionContext.java
// and tables/src/main/java/org/crforge/tables/TableExport.java @ c82e2d0f
inline constexpr int32_t fnv1a_32(std::string_view text) noexcept {
    uint32_t h = 0x811c9dc5u;
    for (char c : text) {
        h ^= static_cast<uint8_t>(c);
        h *= 0x01000193u;
    }
    return static_cast<int32_t>(h);
}

// Ported from crforge core/src/main/java/org/crforge/core/battle/data/UnitRecords.java @ c82e2d0f
inline constexpr int32_t loaded_mass(int32_t mass, int32_t collision_radius) noexcept {
    int32_t loaded = mass;
    if (loaded == 0) {
        uint32_t sq = static_cast<uint32_t>(wrap_mul(collision_radius, collision_radius));
        int32_t square_over_250 = static_cast<int32_t>(sq / 250u);
        loaded = fixed::div(wrap_mul(square_over_250, collision_radius), 62500);
    }
    if (loaded > 20) loaded = 20;
    if (loaded < 1) loaded = 1;
    return loaded;
}

// Ported from crforge core/src/main/java/org/crforge/core/battle/data/UnitRecords.java @ c82e2d0f
inline constexpr int32_t loaded_speed(
    int32_t speed, int32_t stop_movement_after_ms, int32_t wait_ms) noexcept {
    if (stop_movement_after_ms < 1) {
        return speed;
    }
    int32_t ratio = fixed::div(wrap_mul(wrap_add(wait_ms, stop_movement_after_ms), 1000), stop_movement_after_ms);
    return fixed::div(wrap_mul(ratio, speed), 1000);
}

// ============================================================================
// Enums
// ============================================================================

enum TableSectionId : uint32_t {
    SEC_STRING_BLOB = 1,
    SEC_STRING_OFFSETS = 2,
    SEC_INT_POOL = 3,
    SEC_ID_POOL = 4,
    SEC_EXPRESSIONS = 5,
    SEC_GAME_TAGS = 6,
    SEC_ENTITY_FLAGS = 7,
    SEC_VARIABLES = 8,
    SEC_RARITIES = 9,
    SEC_SUPPORT_RARITIES = 10,
    SEC_EXP_LEVELS = 11,
    SEC_GLOBALS = 12,
    SEC_GLOBAL_CONFIG = 13,
    SEC_SHAPES = 14,
    SEC_DAMAGE_TYPES = 15,
    SEC_HEAL_TYPES = 16,
    SEC_FILTERS = 17,
    SEC_TARGET_RESOLVERS = 18,
    SEC_BUFFS = 19,
    SEC_PROJECTILES = 20,
    SEC_AREA_EFFECTS = 21,
    SEC_ABILITIES = 22,
    SEC_ATTACK_SEQ_ENTRIES = 23,
    SEC_UNITS = 24,
    SEC_CARD_LISTED_UNITS = 25,
    SEC_VARIANT_OPTIONS = 26,
    SEC_CARDS = 27,
    SEC_CARD_GROUPS = 28,
    SEC_TIMELINES = 29,
    SEC_GAME_MODES = 30,
    SEC_LOCATIONS = 31,
    SEC_ARENAS = 32,
    SEC_SPAWN_GROUPS = 33,
    SEC_SPAWN_GROUP_OBJECTS = 34,
    SEC_SUPPORT_CARDS = 35,
    SEC_ACTION_FIELDS = 36,
    SEC_ACTIONS = 37,
};

enum RarityId : int32_t {
    RARITY_COMMON = 0,
    RARITY_RARE = 1,
    RARITY_EPIC = 2,
    RARITY_LEGENDARY = 3,
    RARITY_CHAMPION = 4,
    RARITY_EXPERIMENTAL = 5,
};

enum TableScalingMode : int32_t {
    SCALING_NONE = 0,
    SCALING_CARD_DAMAGE = 1,
    SCALING_CARD_HITPOINTS = 2,
    SCALING_KING_DAMAGE = 3,
    SCALING_KING_HITPOINTS = 4,
    SCALING_TOWER_DAMAGE = 5,
    SCALING_TOWER_HITPOINTS = 6,
};

enum ShapeClass : int32_t {
    SHAPE_UNKNOWN = 0,
    SHAPE_CIRCLE = 1,
    SHAPE_RECTANGLE = 2,
    SHAPE_CONE = 3,
    SHAPE_GLOBAL = 4,
};

enum AttackSequenceMode : int32_t {
    ATK_SEQ_NONE = 0,
    ATK_SEQ_STATIC_LOOP = 1,
    ATK_SEQ_HITTIME_LOOP = 2,
    ATK_SEQ_HITTIME = 3,
    ATK_SEQ_MANUAL = 4,
};

enum CardTableKind : int32_t {
    CARD_TABLE_CHARACTERS = 0,
    CARD_TABLE_BUILDINGS = 1,
    CARD_TABLE_OTHER = 2,
    CARD_TABLE_EVOLVED = 3,
    CARD_TABLE_HERO_FORM = 4,
};

enum CardForm : int32_t {
    CARD_FORM_BASIC = 0,
    CARD_FORM_EVO = 1,
    CARD_FORM_HERO = 2,
    CARD_FORM_AUTO_CHESS = 3,
    CARD_FORM_FLEX_SLOT = 5,
};

enum TimelineSectionType : int32_t {
    SECTION_NORMAL = 0,
    SECTION_OVERTIME = 1,
    SECTION_BONUS_TIME = 2,
};

enum ActionClassType : int32_t {
    ACT_UNKNOWN = 0,
    ACT_ABILITY_DELIVERED = 1,
    ACT_ACTIVATE_EVOLUTIONS = 2,
    ACT_ACTIVATE_ON_CARD_DEPLOY = 3,
    ACT_ADD_GAME_OBJECT_TO_CONTEXT_LIST = 4,
    ACT_AEO_RUN_ACTION_AT_ALIVE_TIMER = 5,
    ACT_AIR_TO_GROUND = 6,
    ACT_ARC_PULL_TO_POSITION = 7,
    ACT_ATTACK_CHAIN = 8,
    ACT_BARB_BARREL_HERO_RE_ROLL = 9,
    ACT_BERSERK = 10,
    ACT_BLACKBOARD_SET_INT = 11,
    ACT_BLOWDART_GOBLIN_EVO_CONTROLLER = 12,
    ACT_BLOWDART_GOBLIN_EVO_DAMAGE = 13,
    ACT_BLOWDART_GOBLIN_EVO_DART_SELECT = 14,
    ACT_BOSS_BANDIT_ABILITY = 15,
    ACT_BURST_ATTACK = 16,
    ACT_CANNON_BARRAGE = 17,
    ACT_CANNON_PROJECTILE_SPAWN = 18,
    ACT_CAPTURE_CHARACTER = 19,
    ACT_CHAIN_PROJECTILE_ATTACK = 20,
    ACT_CHAMPION_ABILITY_DATA = 21,
    ACT_CHANGE_GAME_OBJECT_DATA = 22,
    ACT_CHAOS_S2_BADGE_TRACKER = 23,
    ACT_CHEF_TOWER = 24,
    ACT_CLAIM_LOCKS_ON_RESOLVED_GAME_OBJECTS = 25,
    ACT_CLONE = 26,
    ACT_CONTEXT_TO_VARIABLE = 27,
    ACT_COUNTER = 28,
    ACT_CREATE_PARALLEL_PROJECTILES = 29,
    ACT_DAMAGE_REACTION = 30,
    ACT_DAMAGING_PUSH_BACK = 31,
    ACT_DASHING_ATTACK_CHAIN = 32,
    ACT_DEAL_DAMAGE = 33,
    ACT_DO_PUSHBACK_FROM_INSTIGATOR = 34,
    ACT_ENABBLE_HP_BAR_CONDITION_FOR_DURATION = 35,
    ACT_EXECUTIONER_EVO_PROJECTILE = 36,
    ACT_FILTER = 37,
    ACT_FILTER_BY_ENEMY = 38,
    ACT_FLIP_FLOP = 39,
    ACT_GHOST_EVO_ACTION = 40,
    ACT_GHOST_EVO_SPAWN_SUMMON = 41,
    ACT_GIANT_BUFFER_BUFF = 42,
    ACT_GIANT_BUFFER_BUFF_VISUAL = 43,
    ACT_GIANT_BUFFER_COLLECT_FRIENDS = 44,
    ACT_GOBLIN_DRILL_EVO_RELOCATE = 45,
    ACT_GOBLIN_HUT_LIFE_STATE = 46,
    ACT_GOBLINSTEIN_ABILITY = 47,
    ACT_GROUND_TO_AIR = 48,
    ACT_GROUP = 49,
    ACT_HEAL = 50,
    ACT_HIDE = 51,
    ACT_HUNTER_NET_ATTACK = 52,
    ACT_INTERVAL = 53,
    ACT_KILL = 54,
    ACT_KNOCKBACK = 55,
    ACT_LASER_BALL = 56,
    ACT_LUMBERJACK_GHOST_WAIT_UNTIL_LOOSE_BUFF = 57,
    ACT_MEGA_KNIGHT_UPPERCUT = 58,
    ACT_MEGA_MINION_HERO_ABILITY = 59,
    ACT_MINI_PEKKA_HERO_QUEST = 60,
    ACT_MIRRORED_EXTRA_SPELL = 61,
    ACT_MORPH = 62,
    ACT_MUSKETEER_SNIPE = 63,
    ACT_OVERRIDE_ABILITY_BUTTON_STATE = 64,
    ACT_OVERRIDE_PROJECTILE_SPEED = 65,
    ACT_PLAY_ANIMATION_IF_HAS_TARGET = 66,
    ACT_PLAY_EFFECT = 67,
    ACT_PROJECTILE_DEFLECTED = 68,
    ACT_RAMPING_BEAM_ATTACK = 69,
    ACT_READY_CHAMPION_ABILITY = 70,
    ACT_RESET_PATH = 71,
    ACT_RESET_TARGET = 72,
    ACT_ROLLING_PROJECTILE = 73,
    ACT_RUN_ACTION_AT_HEALTH = 74,
    ACT_RUN_ACTION_IF_UNIT_GROUP_CONTAINS = 75,
    ACT_RUN_ACTION_LIST_ON_OBJECTS_IN_SHAPE_WITH_PRIO = 76,
    ACT_RUN_ACTION_ON_CALLBACK_WITH_THRESHOLD = 77,
    ACT_RUN_ACTION_ON_INSTIGATOR_DEATH = 78,
    ACT_RUN_ACTION_ON_OBJECTS_IN_CONTEXT = 79,
    ACT_RUN_ACTION_ON_RESOLVED_GAME_OBJECTS = 80,
    ACT_RUN_ACTION_ON_SHOOTER = 81,
    ACT_RUN_ACTION_ON_TROOP_DESTROYED = 82,
    ACT_RUN_FORCED_ANIMATION_ONCE = 83,
    ACT_RUN_IF_GAME_OBJECT_EXISTS = 84,
    ACT_RUN_IF_INSTIGATOR_MATCHES = 85,
    ACT_RUN_ON_ATTACHED = 86,
    ACT_RUN_ON_CARD_DEPLOY = 87,
    ACT_RUN_ON_INSTIGATOR = 88,
    ACT_RUN_ON_MATCHING_UNITS_IN_GROUP = 89,
    ACT_SELECT = 90,
    ACT_SET_ANIMATION_MODIFIER = 91,
    ACT_SET_ATTACK_SEQUENCE_INDEX = 92,
    ACT_SET_CHARACTER_LEVEL = 93,
    ACT_SET_CHARGE = 94,
    ACT_SET_INDICATOR_ON_TARGET = 95,
    ACT_SET_INSTANT_HIT = 96,
    ACT_SET_SHIELD = 97,
    ACT_SET_TARGET_FROM_CONTEXT = 98,
    ACT_SET_VARIABLE = 99,
    ACT_SKELETON_BARREL_POP_BALLOON = 100,
    ACT_SOUL_DRAIN = 101,
    ACT_SPAWN = 102,
    ACT_SPAWN_GUARD = 103,
    ACT_SPAWN_RESETABLE_AEO = 104,
    ACT_SPAWN_THROUGH_RESOLVER = 105,
    ACT_SPAWN_TO_LOCATION = 106,
    ACT_SPAWN_WITH_INSTIGATOR_DATA = 107,
    ACT_STOP_FORCED_ANIMATION = 108,
    ACT_TAKE_DAMAGE = 109,
    ACT_TARGET_INDICATOR_ATTACK = 110,
    ACT_TAUNT = 111,
    ACT_TIMER_QUEST = 112,
    ACT_USE_ABILITY = 113,
    ACT_WAIT_TO_ACTIVATE = 114,
    ACT_WARP_CHARACTER = 115,
    ACT_WITH_DURATION = 116,
    ACT_WRITE_INSTIGATOR_INFO_TO_CONTEXT = 117,
    ACT_WRITE_RESOLVER_RESULT_TO_CONTEXT = 118,
    ACT_CHAMPION_LOGIC_ABILITY_BUTTON_ANIMATOR_DATA = 119,
    ACT_ANIMATOR_LAYER = 120,
    ACT_ADD_HEALTH_BAR_PART = 121,
    ACT_VISUAL_ACTION_GROUP = 122,
};

enum ActionFieldType : uint8_t {
    AFT_NONE = 0,
    AFT_INT = 1,
    AFT_BOOL = 2,
    AFT_STRING = 3,
    AFT_ACTION_REF = 4,
    AFT_EXPR = 5,
    AFT_INT_LIST = 6,
    AFT_ACTION_LIST = 7,
    AFT_STRING_LIST = 8,
    AFT_EXPR_LIST = 9,
    AFT_DAMAGE_TYPE = 10,
    AFT_HEAL_TYPE = 11,
    AFT_BUFF_REF = 12,
    AFT_FILTER_REF = 13,
    AFT_SHAPE_REF = 14,
    AFT_RESOLVER_REF = 15,
    AFT_UNIT_REF = 16,
    AFT_PROJ_REF = 17,
    AFT_AOE_REF = 18,
    AFT_VAR_REF = 19,
    AFT_TAG_MASK = 20,
    AFT_CARD_GROUP = 21,
    AFT_UNIT_LIST = 22,
    AFT_DAMAGE_TYPE_LIST = 23,
};

// ============================================================================
// Binary Header & Section Directory (POD, little-endian)
// ============================================================================

struct BinaryHeader {
    char magic[4] = {'C', 'R', 'T', 'B'};
    uint32_t schema_version = CRTB_SCHEMA_VERSION;
    uint32_t section_count = 0;
    uint32_t flags = 0;
    uint32_t version_str_id = 0;
    uint32_t content_sha_str_id = 0;
    uint32_t character_count = 0;
    uint32_t building_count = 0;
    uint32_t total_file_bytes = 0;
    uint32_t checksum_fnv1a = 0;
    uint32_t reserved[6] = {};
};
static_assert(std::is_trivially_copyable_v<BinaryHeader>);
static_assert(sizeof(BinaryHeader) == 64);

struct SectionEntry {
    uint32_t section_id = 0;
    uint32_t elem_size = 0;
    uint32_t elem_count = 0;
    uint32_t byte_offset = 0;
};
static_assert(std::is_trivially_copyable_v<SectionEntry>);
static_assert(sizeof(SectionEntry) == 16);

// ============================================================================
// Flat Slice & Expression Slot (POD)
// ============================================================================

struct Slice {
    int32_t offset = 0;
    int32_t count = 0;

    constexpr bool empty() const noexcept { return count <= 0; }
};
static_assert(std::is_trivially_copyable_v<Slice>);
static_assert(sizeof(Slice) == 8);

struct ExpressionSlot {
    StringId source_text = INVALID_STRING_ID;
    int32_t const_value = 0;
    uint8_t is_const = 0;
    uint8_t pad[3] = {};
};
static_assert(std::is_trivially_copyable_v<ExpressionSlot>);
static_assert(sizeof(ExpressionSlot) == 12);

// ============================================================================
// Game Tags & EntityFlagBits (game_tags.json / EntityFlags.java)
// ============================================================================

struct GameTagRow {
    StringId name = INVALID_STRING_ID;
    int32_t row_index = 0;
};
static_assert(std::is_trivially_copyable_v<GameTagRow>);
static_assert(sizeof(GameTagRow) == 8);

struct EntityFlagBits {
    TagMask dashing{};
    TagMask charging{};
    TagMask attacking{};
    TagMask no_move{};
    TagMask no_dash{};
    TagMask no_attack{};
    TagMask lock_target{};
    TagMask no_spawn_timer{};
    TagMask no_check_collisions{};
    TagMask no_check_avoidance{};
    TagMask no_buffs{};
    TagMask no_pushed_by_enemy{};
    TagMask inactive{};
    TagMask activating{};
    TagMask has_shield{};
    TagMask hidden{};
    TagMask ability_disabled{};
    TagMask building_death_spawn_find_location{};
    TagMask ability_postponed{};
    TagMask no_summon{};
    TagMask no_special_attack{};
    TagMask has_capture{};
    TagMask combat_disabled{};
    TagMask force_is_ground{};
    TagMask no_pushback{};
    TagMask no_damage{};
    TagMask no_giantbuffer_chef_enchantment{};
    TagMask force_is_air{};
    TagMask captured{};
    TagMask disable_physical{};
    TagMask casting_ability{};
    TagMask ability_casted{};
    TagMask untargetable{};
    TagMask no_pushed_by_ally{};
    TagMask avoidance_as_obstacle{};
    TagMask ability_cooldown_paused{};
    TagMask warp{};
    TagMask no_clone{};
    TagMask no_move_allow_attract{};
    TagMask ignore_range_extension_to_keep_target{};
    TagMask unkillable{};

    constexpr TagMask keeps_targeting_off() const noexcept {
        return inactive | activating;
    }
};
static_assert(std::is_trivially_copyable_v<EntityFlagBits>);
static_assert(sizeof(EntityFlagBits) == 41 * 16);

// ============================================================================
// Variables, Rarities, ExpLevels, Globals, GlobalConfig
// ============================================================================

struct VariableRow {
    StringId name = INVALID_STRING_ID;
    int32_t row_index = 0;
    int32_t default_value = 0;
};
static_assert(std::is_trivially_copyable_v<VariableRow>);
static_assert(sizeof(VariableRow) == 12);

struct RarityRow {
    StringId name = INVALID_STRING_ID;
    int32_t row_index = 0;
    int32_t relative_level = 0;
    int32_t level_count = 0;
    int32_t tournament_level_index = 0;
    Slice power_level_multiplier{};

    constexpr int32_t first_level() const noexcept { return relative_level + 1; }
};
static_assert(std::is_trivially_copyable_v<RarityRow>);
static_assert(sizeof(RarityRow) == 28);

struct ExpLevelRow {
    StringId name = INVALID_STRING_ID;
    int32_t row_index = 0;
    int32_t summoner_level = 0;
};
static_assert(std::is_trivially_copyable_v<ExpLevelRow>);
static_assert(sizeof(ExpLevelRow) == 12);

struct GlobalRow {
    StringId name = INVALID_STRING_ID;
    int32_t row_index = 0;
    int32_t number_value = 0;
    StringId text_value = INVALID_STRING_ID;
    uint8_t boolean_value = 0;
    uint8_t pad[3] = {};
};
static_assert(std::is_trivially_copyable_v<GlobalRow>);
static_assert(sizeof(GlobalRow) == 20);

struct GlobalConfig {
    int32_t logic_battle_start_cooldown = 4500;
    int32_t max_mana = 10;
    int32_t mirror_level_offset = 1;
    int32_t mirror_evo_level_offset = 1;
    int32_t max_deflection_times = 2;
    int32_t deflected_prj_units_dmg_mul = 100;
    int32_t deflected_prj_towers_dmg_mul = 25;
    int32_t deflected_spell_towers_dmg_mul = 100;
    int32_t double_deflect_spell_min_distance = 2000;
    int32_t protection_cap_percentage = 100;
    int32_t tournament_max_exp_level = 11;
    int32_t end_screen_delay_ms = 0;
    int32_t summoner_champion_ability_action_id = INVALID_ROW_INDEX;
    // ScalingGlobals (published defaults matching ScalingGlobals.java)
    int32_t tower_scaling_start_exp_level = 9;
    int32_t damage_inc_pct_per_king_level = 8;
    int32_t damage_inc_pct_per_king_level_at_cap = 10;
    int32_t damage_inc_pct_per_king_level_after_cap = 10;
    int32_t hp_inc_pct_per_king_level = 7;
    int32_t hp_inc_pct_per_king_level_at_cap = 10;
    int32_t hp_inc_pct_per_king_level_after_cap = 10;
    int32_t damage_inc_pct_per_tower_level = 8;
    int32_t damage_inc_pct_per_tower_level_at_cap = 10;
    int32_t damage_inc_pct_per_tower_level_after_cap = 10;
    int32_t hp_inc_pct_per_tower_level = 8;
    int32_t hp_inc_pct_per_tower_level_at_cap = 10;
    int32_t hp_inc_pct_per_tower_level_after_cap = 10;
    int32_t extra_sight_range_to_crown_towers = 2000;
    uint8_t reset_charge_during_pushback_when_movement_disabled = 1;
    uint8_t skip_kamikaze_on_discarded_hit = 1;
    uint8_t allow_aoe_attacks_without_target = 0;
    uint8_t pad = 0;
};
static_assert(std::is_trivially_copyable_v<GlobalConfig>);
static_assert(sizeof(GlobalConfig) == 27 * 4 + 4);

// ============================================================================
// Shapes, DamageTypes, HealTypes, Filters, TargetResolvers
// ============================================================================

struct ShapeRow {
    StringId name = INVALID_STRING_ID;
    int32_t row_index = 0;
    int32_t shape_class = SHAPE_UNKNOWN;
    int32_t radius = 0;
    int32_t width = 0;
    int32_t height = 0;
    int32_t angle = 0;
    int32_t angle_offset = 0;
    uint8_t check_origin = 0;
    uint8_t use_game_object_direction = 0;
    uint8_t pad[2] = {};
};
static_assert(std::is_trivially_copyable_v<ShapeRow>);
static_assert(sizeof(ShapeRow) == 36);

struct DamageTypeRow {
    StringId name = INVALID_STRING_ID;
    int32_t row_index = INVALID_ROW_INDEX;
    int32_t base_damage = 0;
    int32_t tower_damage = -1;
    int32_t building_damage = -1;
    int32_t action_on_source_id = INVALID_ROW_INDEX;
    int32_t action_on_target_id = INVALID_ROW_INDEX;
    uint32_t flags = 0;
    uint8_t is_inline = 0;
    uint8_t enable_level_scaling = 1;
    uint8_t enable_protection = 1;
    uint8_t enable_damage_multiplier = 1;
    uint8_t enable_damage_on_hit = 1;
    uint8_t acquire_damage_id = 1;
    uint8_t pad[2] = {};

    constexpr int32_t amount(bool crown_tower, bool building_target = false) const noexcept {
        if (crown_tower && tower_damage >= 0) return tower_damage;
        if (building_target && building_damage >= 0) return building_damage;
        return base_damage;
    }
};
static_assert(std::is_trivially_copyable_v<DamageTypeRow>);
static_assert(sizeof(DamageTypeRow) == 40);

struct HealTypeRow {
    int32_t base_healing = 0;
    int32_t tower_healing = -1;
    int32_t max_heal_percent = 100;
    uint8_t level_scaling = 1;
    uint8_t pad[3] = {};

    constexpr int32_t amount(bool crown_tower) const noexcept {
        return (crown_tower && tower_healing >= 0) ? tower_healing : base_healing;
    }
};
static_assert(std::is_trivially_copyable_v<HealTypeRow>);
static_assert(sizeof(HealTypeRow) == 16);

struct FilterRow {
    TagMask filter_tags{};
    StringId name = INVALID_STRING_ID;
    int32_t row_index = 0;
    Slice include_unit_ids{};
    Slice exclude_unit_ids{};
    Slice require_buff_ids{};
    Slice refuse_buff_ids{};
    uint8_t match_team_own = 0;
    uint8_t match_team_enemy = 0;
    uint8_t match_type_characters = 0;
    uint8_t match_type_buildings = 0;
    uint8_t match_type_projectiles = 0;
    uint8_t match_type_aoe = 0;
    uint8_t match_type_goblin_ref = 0;
    uint8_t match_towers = 0;
    uint8_t filter_hidden = 0;
    uint8_t filter_invisible = 0;
    uint8_t filter_underground = 0;
    uint8_t filter_buildings = 0;
    uint8_t filter_towers = 0;
    uint8_t filter_summoner = 0;
    uint8_t filter_flying = 0;
    uint8_t filter_jumping = 0;
    uint8_t filter_dash_immune = 0;
    uint8_t filter_dragging = 0;
    uint8_t filter_cloning = 0;
    uint8_t filter_if_no_hitpoint_component = 0;
    uint8_t filter_pushback_ignore = 0;
    uint8_t match_attached_children = 0;
    uint8_t filter_same_objects = 0;
    uint8_t filter_princess_towers = 0;
    uint8_t filter_dead = 1;
    uint8_t respect_dodging_damage_cooldown = 1;
    uint8_t filter_clones = 0;
    uint8_t match_self = 0;
    uint8_t filter_self = 0;
    uint8_t filter_kamikaze = 0;
    uint8_t filter_ignore_resurrect = 0;
    uint8_t pad = 0;
};
static_assert(std::is_trivially_copyable_v<FilterRow>);
static_assert(sizeof(FilterRow) == 16 + 8 + 32 + 32);

struct TargetResolverRow {
    StringId name = INVALID_STRING_ID;
    int32_t row_index = 0;
    int32_t shape_id = INVALID_ROW_INDEX;
    int32_t filter_id = INVALID_ROW_INDEX;
    Slice strategies{}; // StringIds in id_pool
};
static_assert(std::is_trivially_copyable_v<TargetResolverRow>);
static_assert(sizeof(TargetResolverRow) == 24);

// ============================================================================
// CharacterBuffRow (character_buffs.json + inline buffs from actions.json)
// ============================================================================

struct BuffRow {
    TagMask game_tags_to_set{};
    StringId name = INVALID_STRING_ID;
    int32_t row_index = INVALID_ROW_INDEX;
    int32_t rarity_id = RARITY_COMMON;
    int32_t speed_multiplier = 0;
    int32_t hit_speed_multiplier = 0;
    int32_t damage_multiplier = 0;
    int32_t spawn_speed_multiplier = 0;
    int32_t hit_frequency = 0;
    int32_t damage_per_second = 0;
    int32_t damage_type_id = INVALID_ROW_INDEX;
    int32_t heal_type_id = INVALID_ROW_INDEX;
    int32_t crown_tower_damage_per_hit = 0;
    int32_t crown_tower_damage_percent = 0;
    int32_t character_crown_tower_damage_percent = 0;
    int32_t building_damage_percent = 0;
    int32_t attract_percentage = 0;
    int32_t lateral_push_percentage = 0;
    int32_t push_mass_factor = 0;
    int32_t push_speed_factor = 0;
    int32_t attract_min_angle = 0;
    int32_t attract_max_angle = 0;
    int32_t death_spawn_unit_id = INVALID_ROW_INDEX;
    int32_t death_spawn_count = 0;
    int32_t death_spawn_radius = 0;
    int32_t heal_per_second = 0;
    int32_t allowed_over_heal_percent = 0;
    int32_t alive_if_true_expr_id = INVALID_ROW_INDEX;
    int32_t damage_reduction = 0;
    int32_t attached_inherit_as_buff_id = INVALID_ROW_INDEX;
    int32_t override_charge_range = 0;
    int32_t override_projectile_id = INVALID_ROW_INDEX;
    int32_t on_start_action_id = INVALID_ROW_INDEX;
    int32_t on_remove_action_id = INVALID_ROW_INDEX;
    int32_t on_stacked_action_id = INVALID_ROW_INDEX;
    int32_t spawn_object_unit_id = INVALID_ROW_INDEX;
    int32_t spawn_start_time_ms = 0;
    int32_t spawn_interval_ms = 0;
    int32_t spawn_limit = 0;
    int32_t spawn_number = 0;
    int32_t spawn_pause_time_ms = 0;
    uint8_t hit_tick_from_source = 0;
    uint8_t controlled_by_parent = 0;
    uint8_t enable_stacking = 0;
    uint8_t player_specific_buff = 0;
    uint8_t cast_id_specific_buff = 0;
    uint8_t no_effect_to_crown_towers = 0;
    uint8_t ignore_buildings = 0;
    uint8_t death_spawn_same_location = 0;
    uint8_t death_spawn_is_enemy = 0;
    uint8_t death_spawn_deploy_delay = 0;
    uint8_t other_buff_death_spawn_allowed = 0;
    uint8_t invisible = 0;
    uint8_t not_cloned = 0;
    uint8_t lock_target = 0;
    uint8_t add_as_individual_buff = 0;
    uint8_t ignore_push_back = 0;
    uint8_t clone_buff = 0;
    uint8_t remove_on_attack = 0;
    uint8_t spawner_alive_required = 0;
    uint8_t is_inline = 0;
    uint8_t pad[4] = {};

    constexpr bool attracts() const noexcept {
        return attract_percentage != 0 || lateral_push_percentage != 0;
    }
};
static_assert(std::is_trivially_copyable_v<BuffRow>);
static_assert(sizeof(BuffRow) == 16 + 40 * 4 + 24);

// ============================================================================
// ProjectileRow (projectiles.json)
// ============================================================================

struct ProjectileRow {
    StringId name = INVALID_STRING_ID;
    int32_t row_index = 0;
    int32_t rarity_id = RARITY_COMMON;
    int32_t speed = 0;
    int32_t gravity = 0;
    int32_t homing_time_ms = 0;
    int32_t homing_min_distance = 0;
    int32_t damage = 0;
    int32_t crown_tower_damage_percent = 0;
    int32_t damage_mode = SCALING_CARD_DAMAGE;
    int32_t radius = 0;
    int32_t radius_y = 0;
    int32_t projectile_radius = 0;
    int32_t projectile_radius_y = 0;
    int32_t projectile_range = 0;
    int32_t projectile_start_extra_radius = 0;
    int32_t min_distance = 0;
    int32_t pushback = 0;
    int32_t spawn_character_unit_id = INVALID_ROW_INDEX;
    int32_t spawn_character_count = 0;
    int32_t spawn_character_deploy_time_ms = 0;
    int32_t deflected_character_spawn_unit_id = INVALID_ROW_INDEX;
    int32_t spawn_projectile_id = INVALID_ROW_INDEX;
    int32_t spawn_chain = 0;
    int32_t on_starting_action_id = INVALID_ROW_INDEX;
    int32_t constant_height = 0;
    int32_t target_buff_id = INVALID_ROW_INDEX;
    int32_t buff_time_ms = 0;
    int32_t buff_time_increase_per_level = 0;
    int32_t maximum_targets = DEFAULT_PROJECTILE_MAX_TARGETS;
    int32_t spawn_count = 0;
    int32_t spawn_radius = 0;
    int32_t chained_hit_radius = 0;
    int32_t chained_hit_count = 0;
    int32_t pingpong_visual_time_ms = 0;
    int32_t random_delay_ms = 0;
    int32_t on_hit_target_action_id = INVALID_ROW_INDEX;
    int32_t on_target_reached_action_id = INVALID_ROW_INDEX;
    int32_t spawn_area_effect_id = INVALID_ROW_INDEX;
    int32_t drag_back_speed = 0;
    int32_t drag_self_speed = 0;
    int32_t drag_margin = 0;
    int32_t deflect_behaviour = 0;
    int32_t deflect_radius = 0;
    int32_t action_on_deflector_id = INVALID_ROW_INDEX;
    int32_t custom_deflect_action_id = INVALID_ROW_INDEX;
    int32_t initial_collision_check_filter_id = INVALID_ROW_INDEX;
    uint8_t homing = 0;
    uint8_t aoe_to_air = 0;
    uint8_t aoe_to_ground = 0;
    uint8_t only_enemies = 0;
    uint8_t check_collisions = 0;
    uint8_t consider_z_distance = 0;
    uint8_t always_apply_pushback = 0;
    uint8_t circle_scatter = 0;
    uint8_t line_scatter = 0;
    uint8_t spawn_const_priority = 0;
    uint8_t pushback_all = 0;
    uint8_t chain_is_new_projectile = 0;
    uint8_t apply_buff_before_damage = 0;
    uint8_t apply_buff_even_if_immune_to_damage = 0;
    uint8_t only_own_troops = 0;
    uint8_t ignore_reflected_attack = 0;
    uint8_t drag_back_as_attractor = 0;
    uint8_t allow_reset_target = 1;
    uint8_t deflect_group = 1;
    uint8_t use_custom_movement = 0;
    uint8_t spawn_axis_y = 0;
    uint8_t pad[3] = {};

    constexpr bool homing_like() const noexcept {
        if (projectile_radius < 1) return false;
        if (!homing && projectile_range > 0) return true;
        return check_collisions != 0 || circle_scatter != 0;
    }

    constexpr bool deals_only_damage() const noexcept {
        return spawn_character_unit_id == INVALID_ROW_INDEX
            && deflected_character_spawn_unit_id == INVALID_ROW_INDEX
            && spawn_projectile_id == INVALID_ROW_INDEX
            && spawn_area_effect_id == INVALID_ROW_INDEX
            && on_starting_action_id == INVALID_ROW_INDEX
            && on_hit_target_action_id == INVALID_ROW_INDEX
            && on_target_reached_action_id == INVALID_ROW_INDEX
            && action_on_deflector_id == INVALID_ROW_INDEX
            && custom_deflect_action_id == INVALID_ROW_INDEX
            && target_buff_id == INVALID_ROW_INDEX
            && chained_hit_count == 0;
    }

    constexpr bool deals_damage_or_spawns_characters() const noexcept {
        return deflected_character_spawn_unit_id == INVALID_ROW_INDEX
            && spawn_projectile_id == INVALID_ROW_INDEX
            && spawn_area_effect_id == INVALID_ROW_INDEX
            && on_starting_action_id == INVALID_ROW_INDEX
            && on_hit_target_action_id == INVALID_ROW_INDEX
            && on_target_reached_action_id == INVALID_ROW_INDEX
            && action_on_deflector_id == INVALID_ROW_INDEX
            && custom_deflect_action_id == INVALID_ROW_INDEX
            && target_buff_id == INVALID_ROW_INDEX
            && chained_hit_count == 0;
    }
};
static_assert(std::is_trivially_copyable_v<ProjectileRow>);
static_assert(sizeof(ProjectileRow) == 47 * 4 + 24);

// ============================================================================
// AreaEffectRow (area_effect_objects.json)
// ============================================================================

struct AreaEffectRow {
    StringId name = INVALID_STRING_ID;
    int32_t row_index = 0;
    int32_t rarity_id = RARITY_COMMON;
    int32_t life_duration_ms = 0;
    int32_t radius = 0;
    int32_t max_radius = 0;
    int32_t hit_speed_ms = 0;
    int32_t hit_speed_offset_ms = 0;
    int32_t damage = 0;
    int32_t crown_tower_damage_percent = 0;
    int32_t pushback = 0;
    int32_t maximum_targets = 0;
    int32_t on_starting_action_id = INVALID_ROW_INDEX;
    int32_t on_life_time_end_action_id = INVALID_ROW_INDEX;
    int32_t buff_id = INVALID_ROW_INDEX;
    int32_t buff_time_ms = 0;
    int32_t spawn_area_effect_id = INVALID_ROW_INDEX;
    int32_t projectile_id = INVALID_ROW_INDEX;
    int32_t projectile_start_height = 0;
    int32_t on_hit_action_id = INVALID_ROW_INDEX;
    int32_t on_hit_self_action_id = INVALID_ROW_INDEX;
    int32_t spawn_character_unit_id = INVALID_ROW_INDEX;
    int32_t spawn_interval_ms = 0;
    int32_t spawn_initial_delay_ms = 0;
    int32_t spawn_time_ms = 0;
    int32_t spawn_max_count = 0;
    int32_t spawn_min_radius = 0;
    int32_t shape_id = INVALID_ROW_INDEX;
    int32_t shape_width = 0;
    int32_t shape_height = 0;
    int32_t shape_radius = 0;
    int32_t damage_type_id = INVALID_ROW_INDEX;
    int32_t filter_id = INVALID_ROW_INDEX;
    int32_t typed_damage_id = INVALID_ROW_INDEX;
    uint8_t hits_air = 0;
    uint8_t hits_ground = 0;
    uint8_t only_enemies = 0;
    uint8_t ignore_buildings = 0;
    uint8_t pushback_all = 0;
    uint8_t relative_pushback = 0;
    uint8_t continuous_pushback = 0;
    uint8_t shared_damage = 0;
    uint8_t cap_buff_time_to_area_effect_time = 0;
    uint8_t only_own_troops = 0;
    uint8_t hit_biggest_targets = 0;
    uint8_t target_projectiles = 1;
    uint8_t affects_hidden = 0;
    uint8_t controls_buff = 0;
    uint8_t cloning = 0;
    uint8_t one_hit_per_target = 0;
    uint8_t expire_on_trigger = 0;
    uint8_t follows_parent = 0;
    uint8_t follows_target = 0;
    uint8_t deflects_projectiles = 0;
    uint8_t spawn_randomize_sequence = 0;
    uint8_t spawn_clones = 0;
    uint8_t stay_after_parent_dies = 0;
    uint8_t link_to_instigator_life = 0;
    uint8_t shaped = 0;
    uint8_t filter_hits = 0;
    uint8_t pad[2] = {};
};
static_assert(std::is_trivially_copyable_v<AreaEffectRow>);
static_assert(sizeof(AreaEffectRow) == 34 * 4 + 28);

// ============================================================================
// AbilityRow (character_abilities.json)
// ============================================================================

struct AbilityRow {
    TagMask game_tags_while_ability_active{};
    StringId name = INVALID_STRING_ID;
    int32_t row_index = 0;
    int32_t cast_time_ms = 0;
    int32_t trigger_delay_ms = 0;
    int32_t on_activation_action_id = INVALID_ROW_INDEX;
    int32_t buff_id = INVALID_ROW_INDEX;
    int32_t buff_time_ms = 0;
    int32_t mana_cost = 0;
    int32_t refund_window_ms = 0;
    int32_t cooldown_ms = 0;
    int32_t max_charges = 0;
    int32_t dash_range = 0;
    int32_t pending_buff_id = INVALID_ROW_INDEX;
    int32_t activation_spawn_character_unit_id = INVALID_ROW_INDEX;
    int32_t area_effect_id = INVALID_ROW_INDEX;
    int32_t ability_state_duration_ms = 0;
    int32_t resurrect_base_count = 0;
    int32_t spawn_limit = 0;
    int32_t resurrect_charges_expr_id = INVALID_ROW_INDEX;
    int32_t spawn_count_reset_action_id = INVALID_ROW_INDEX;
    int32_t cast_orientation_expr_id = INVALID_ROW_INDEX;
    uint8_t keep_current_target = 0;
    uint8_t champion = 1;
    uint8_t refund_until_delivered = 0;
    uint8_t refund_until_group_delivered = 0;
    uint8_t switch_lanes = 0;
    uint8_t resurrect_enemies = 0;
    uint8_t resurrect_own_troops = 0;
    uint8_t souls_from_deaths = 1;
    uint8_t pad[4] = {};
};
static_assert(std::is_trivially_copyable_v<AbilityRow>);
static_assert(sizeof(AbilityRow) == 16 + 21 * 4 + 12);

// ============================================================================
// AttackSequenceEntryRow & UnitRow (characters.json + buildings.json)
// ============================================================================

struct AttackSequenceEntryRow {
    int32_t damage = ATTACK_SEQ_ROW_DAMAGE;
    int32_t projectile_id = INVALID_ROW_INDEX;
    int32_t variable_damage_time = 0;
    int32_t hit_speed_multiplier = 100;
    int32_t custom_range = -1;
    int32_t custom_sight_range = -1;
    int32_t custom_minimum_range = -1;
    int32_t custom_projectile_start_z = -1;
    int32_t custom_projectile_start_radius = -1;
    int32_t melee_pushback = 0;
    int32_t do_attack_action_id = INVALID_ROW_INDEX;
    int32_t custom_first_projectile_id = INVALID_ROW_INDEX;
    int32_t custom_multiple_targets = -1;
    int32_t custom_remember_multiple_targets = -1;
    int32_t custom_on_attack_action_id = INVALID_ROW_INDEX;
    int32_t attack_start_delay = 0;
    int32_t custom_buff_on_damage_id = INVALID_ROW_INDEX;
    int32_t custom_buff_on_damage_time = ATTACK_SEQ_ROW_BUFF_TIME;
    int32_t damage_special_override = ATTACK_SEQ_ROW_DAMAGE;
    int32_t additional_on_normal_attack_action_id = INVALID_ROW_INDEX;
    int32_t additional_on_special_attack_action_id = INVALID_ROW_INDEX;
    uint8_t melee_pushback_all = 0;
    uint8_t pad[3] = {};
};
static_assert(std::is_trivially_copyable_v<AttackSequenceEntryRow>);
static_assert(sizeof(AttackSequenceEntryRow) == 21 * 4 + 4);

struct UnitRow {
    TagMask game_tags_to_set{};
    StringId name = INVALID_STRING_ID;
    int32_t table_id = 0; // 34 = characters, 35 = buildings
    int32_t table_row_index = 0;
    int32_t global_id = 0;
    int32_t rarity_id = RARITY_COMMON;
    int32_t speed = 0;     // loadedSpeed (adjusted for StopMovementAfterMS/WaitMS)
    int32_t raw_speed = 0; // original Speed column
    int32_t range = 0;
    int32_t sight_range = 0;
    int32_t collision_radius = 0;
    int32_t mass = 1;      // loadedMass (computed from collision_radius if 0, clamped [1,20])
    int32_t raw_mass = 0;  // original Mass column
    int32_t hit_speed_ms = 0;
    int32_t load_time_ms = 0;
    int32_t deploy_time_ms = 0;
    int32_t hitpoints = 0;
    int32_t shield_hitpoints = 0;
    int32_t damage = 0;
    int32_t damage_special = 0;
    int32_t crown_tower_damage_percent = 0;
    int32_t projectile_id = INVALID_ROW_INDEX;
    int32_t custom_first_projectile_id = INVALID_ROW_INDEX;
    int32_t projectile_start_radius = 0;
    int32_t projectile_start_z = 0;
    int32_t projectile_y_offset = 0;
    int32_t multiple_projectiles = 0;
    int32_t area_damage_radius = 0;
    int32_t attack_finish_time_ms = 0;
    int32_t spawn_radius = 0;
    int32_t spawn_angle_shift = 0;
    int32_t flying_height = 0;
    int32_t spawn_pathfind_speed = 0;
    int32_t spawn_pathfind_morph_unit_id = INVALID_ROW_INDEX;
    int32_t ingame_pathfind_speed = 0;
    int32_t spawn_pushback = 0;
    int32_t spawn_pushback_radius = 0;
    int32_t tile_size_override = 0;
    int32_t no_deploy_size_w = 0;
    int32_t no_deploy_size_h = 0;
    int32_t attack_push_back = 0;
    int32_t on_starting_action_id = INVALID_ROW_INDEX;
    int32_t on_death_action_id = INVALID_ROW_INDEX;
    int32_t on_killed_action_id = INVALID_ROW_INDEX;
    int32_t on_killed_done_action_id = INVALID_ROW_INDEX;
    int32_t death_damage = 0;
    int32_t death_damage_radius = 0;
    int32_t death_push_back = 0;
    int32_t death_spawn_character_unit_id = INVALID_ROW_INDEX;
    int32_t death_spawn_count = 0;
    int32_t death_spawn_character2_unit_id = INVALID_ROW_INDEX;
    int32_t death_spawn_count2 = 0;
    int32_t death_spawn_radius = 0;
    int32_t death_spawn_deploy_time_ms = 0;
    int32_t death_area_effect_id = INVALID_ROW_INDEX;
    int32_t death_spawn_min_radius = 0;
    int32_t death_spawn_projectile_id = INVALID_ROW_INDEX;
    int32_t ability_id = INVALID_ROW_INDEX;
    int32_t life_time_ms = 0;
    int32_t attack_sequence_mode = ATK_SEQ_NONE;
    Slice attack_sequence_order{};   // into int_pool
    Slice attack_sequence_entries{}; // into attack_sequence_entries
    int32_t on_starting_attack_action_id = INVALID_ROW_INDEX;
    int32_t on_attack_action_id = INVALID_ROW_INDEX;
    int32_t on_start_charging_action_id = INVALID_ROW_INDEX;
    int32_t shield_lost_action_id = INVALID_ROW_INDEX;
    int32_t on_damage_taken_action_id = INVALID_ROW_INDEX;
    int32_t on_attack_self_action_id = INVALID_ROW_INDEX;
    int32_t on_hit_target_action_id = INVALID_ROW_INDEX;
    int32_t minimum_range = 0;
    int32_t sight_clip = 0; // 0 for buildings, 1000 default for troops
    int32_t sight_clip_side = 0;
    int32_t spawn_character_unit_id = INVALID_ROW_INDEX;
    int32_t spawn_character2_unit_id = INVALID_ROW_INDEX;
    int32_t spawn_character3_unit_id = INVALID_ROW_INDEX;
    int32_t spawn_number = 0;
    int32_t spawn_interval_ms = 0;
    int32_t spawn_pause_time_ms = 0;
    int32_t spawn_start_time_ms = 0;
    int32_t spawn_limit = 0;
    int32_t mana_collect_amount = 0;
    int32_t mana_generate_time_ms = 0;
    int32_t mana_on_death_for_opponent = 0;
    int32_t mana_on_death = 0;
    Slice ignore_buff_ids{}; // buff_ids in id_pool
    int32_t stop_movement_after_ms = 0;
    int32_t wait_ms = 0;
    int32_t spawn_max_angle = 0;
    int32_t spawn_attach_max_rotation = 0;
    int32_t charge_range = 0;
    int32_t charge_speed_multiplier = 0;
    int32_t jump_height = 0;
    int32_t jump_speed = 0;
    int32_t kamikaze_time_ms = 0;
    int32_t multiple_targets = 0;
    int32_t buff_on_damage_id = INVALID_ROW_INDEX;
    int32_t buff_on_damage_time_ms = 0;
    int32_t group_max_size = 0;
    Slice buff_after_hits_ids{};      // buff_ids in id_pool
    Slice buff_after_hits_counts{};   // ints in int_pool
    Slice buff_after_hits_times_ms{}; // ints in int_pool
    int32_t dash_cooldown = 0;
    int32_t dash_min_range = 0;
    int32_t dash_max_range = 0;
    int32_t dash_damage = 0;
    int32_t dash_radius = 0;
    int32_t dash_push_back = 0;
    int32_t dash_landing_time_ms = 0;
    int32_t dash_constant_time_ms = 0;
    int32_t dash_immune_to_damage_time_ms = 0;
    int32_t dash_count = 0;
    int32_t dash_secondary_range = 0;
    int32_t back_dash_radius = 0;
    int32_t ignore_targets_with_buff_id = INVALID_ROW_INDEX;
    int32_t buff_when_not_attacking_id = INVALID_ROW_INDEX;
    int32_t buff_when_not_attacking_time_ms = 0;
    int32_t starting_buff_id = INVALID_ROW_INDEX;
    int32_t starting_buff_time_ms = 0;
    int32_t area_effect_on_hit_id = INVALID_ROW_INDEX;
    int32_t hide_time_ms = 0;
    int32_t up_time_ms = 0;
    int32_t on_appear_action_id = INVALID_ROW_INDEX;
    int32_t on_disappear_action_id = INVALID_ROW_INDEX;
    int32_t cloned_version_unit_id = INVALID_ROW_INDEX;
    int32_t reflected_attack_buff_id = INVALID_ROW_INDEX;
    int32_t reflected_attack_buff_duration_ms = 0;
    int32_t reflected_attack_radius = 0;
    int32_t reflected_attack_damage = 0;
    int32_t reflect_attack_crown_tower_damage = 0;
    int32_t special_range = 0;
    int32_t special_min_range = 0;
    int32_t special_load_time_ms = 0;
    int32_t projectile_special_id = INVALID_ROW_INDEX;
    uint8_t is_from_buildings_table = 0;
    uint8_t attacks_ground = 0;
    uint8_t attacks_air = 0;
    uint8_t air = 0;
    uint8_t building = 0;
    uint8_t character_building = 0;
    uint8_t king = 0;
    uint8_t summoner_tower = 0;
    uint8_t self_as_aoe_center = 0;
    uint8_t override_attack_finish_time = 0;
    uint8_t reset_hit_timer_when_no_target = 0;
    uint8_t fly_direct_paths = 0;
    uint8_t ingame_pathfind_visible = 0;
    uint8_t ingame_pathfind_stop_deploys = 0;
    uint8_t group_projectiles = 0;
    uint8_t ignore_pushback = 0;
    uint8_t death_spawn_pushback = 0;
    uint8_t spawn_const_priority = 0;
    uint8_t champion = 0;
    uint8_t target_only_buildings = 0;
    uint8_t load_first_hit = 0;
    uint8_t destroy_at_limit = 0;
    uint8_t spawn_character_with_deploy = 0;
    uint8_t untargetable_when_spawned = 0;
    uint8_t death_inherit_ignore_list = 0;
    uint8_t spawn_attach = 0;
    uint8_t keep_charging_after_attack = 0;
    uint8_t jump_enabled = 0;
    uint8_t kamikaze = 0;
    uint8_t all_targets_hit = 0;
    uint8_t unique_multiple_targets = 0;
    uint8_t remember_multiple_targets = 0;
    uint8_t dash_to_target_radius = 0;
    uint8_t target_only_troops = 0;
    uint8_t deprioritize_targets_with_buff = 0;
    uint8_t hovering = 0;
    uint8_t buff_when_not_attacking_use_attack_range = 0;
    uint8_t start_with_buff_when_not_attacking = 1;
    uint8_t allow_area_damage_when_invisible = 0;
    uint8_t keep_target_with_pending_damage = 1;
    uint8_t hides_when_not_attacking = 0;
    uint8_t ignore_clone = 0;
    uint8_t ignore_resurrect = 0;
    uint8_t occluder = 0;
    uint8_t special_ignore_buildings = 0;
    uint8_t on_damage_taken_action_instigator_as_self = 0;
    uint8_t pad[2] = {};

    constexpr bool has_movement_component() const noexcept { return speed >= 1; }
    constexpr bool has_projectile() const noexcept { return projectile_id != INVALID_ROW_INDEX; }
    constexpr bool pushes_on_deploy() const noexcept { return spawn_pushback != 0 && spawn_pushback_radius != 0; }
};
static_assert(std::is_trivially_copyable_v<UnitRow>);
static_assert(sizeof(UnitRow) == 16 + 126 * 4 + 6 * 8 + 48);

// ============================================================================
// CardRow, CardListedUnit, SpellVariantOption, CardGroupRow
// ============================================================================

struct CardListedUnit {
    int32_t unit_id = INVALID_ROW_INDEX;
    int32_t offset_x = 0;
    int32_t offset_y = 0;
    int32_t delay_ms = 0;
};
static_assert(std::is_trivially_copyable_v<CardListedUnit>);
static_assert(sizeof(CardListedUnit) == 16);

struct SpellVariantOption {
    int32_t spell_card_id = INVALID_ROW_INDEX;
    int32_t trigger = 0; // AvailableManaTrigger * 10 (ten-thousandths of elixir)
    int32_t precast_pending_time_ms = 0;
    int32_t cost = 0;
    int32_t elixir_production_stop_time_ms = 0;
};
static_assert(std::is_trivially_copyable_v<SpellVariantOption>);
static_assert(sizeof(SpellVariantOption) == 20);

struct CardRow {
    StringId name = INVALID_STRING_ID;
    int32_t table_kind = CARD_TABLE_CHARACTERS;
    int32_t table_id = 26;
    int32_t table_row_index = 0;
    int32_t rarity_id = RARITY_COMMON;
    int32_t form = CARD_FORM_BASIC;
    // MatchCard fields
    int32_t mana_cost = 0;
    int32_t elixir_production_stop_time_ms = 0;
    int32_t dark_elixir_cost = 0;
    Slice variant_options{};         // into variant_options
    Slice evolved_spell_card_ids{};  // into id_pool
    int32_t base_card_id = INVALID_ROW_INDEX;
    int32_t linked_champion_unit_id = INVALID_ROW_INDEX;
    int32_t champion_unit_id = INVALID_ROW_INDEX;
    Slice family_champion_unit_ids{}; // into id_pool
    // DeployCard fields
    int32_t unit_id = INVALID_ROW_INDEX;
    int32_t count = 0;
    int32_t secondary_unit_id = INVALID_ROW_INDEX;
    int32_t secondary_count = 0;
    int32_t summon_radius = 0;
    int32_t summon_width = 0;
    int32_t summon_deploy_delay_ms = 0;
    int32_t summon_deploy_delay_second_ms = 0;
    int32_t deploy_w_tile_margin = 0;
    int32_t deploy_start_y = 0;
    int32_t deploy_end_y = 0;
    int32_t projectile_id = INVALID_ROW_INDEX;
    int32_t area_effect_id = INVALID_ROW_INDEX;
    int32_t search_unit_id = INVALID_ROW_INDEX;
    int32_t radius = 0;
    int32_t multiple_projectiles = 0;
    int32_t projectile_waves = 0;
    int32_t projectile_wave_interval_ms = 0;
    int32_t projectile_interval_ms = 0;
    Slice listed_units{}; // into card_listed_units
    int32_t on_execute_action_id = INVALID_ROW_INDEX;
    // Flags
    uint8_t is_spell = 0;
    uint8_t names_character = 0;
    uint8_t force_to_starting_hand = 0;
    uint8_t omit_from_starting_hand = 0;
    uint8_t is_mirror = 0;
    uint8_t mirror_uses_root_spell = 1;
    uint8_t is_spell_variant = 0;
    uint8_t use_projected_time_summon = 0;
    uint8_t can_deploy_on_enemy_side = 0;
    uint8_t can_place_on_buildings = 0;
    uint8_t can_place_on_water = 0;
    uint8_t full_lane_deploy = 0;
    uint8_t touchdown_limited_deploy = 0;
    uint8_t spell_as_deploy = 0;
    uint8_t list_offsets_x_mirrored = 0;
    uint8_t is_a_group = 0;

    constexpr bool casts() const noexcept {
        return is_spell != 0 || projectile_id != INVALID_ROW_INDEX;
    }
    constexpr int32_t primary_count() const noexcept {
        return names_character != 0 ? count : 0;
    }
    constexpr int32_t secondary_total() const noexcept {
        return secondary_unit_id == INVALID_ROW_INDEX ? 0 : secondary_count;
    }
    constexpr int32_t total_units() const noexcept {
        return is_spell != 0 ? 0 : (primary_count() + secondary_total() + listed_units.count);
    }
    constexpr int32_t placement_unit_id() const noexcept {
        return (is_spell != 0 || search_unit_id != INVALID_ROW_INDEX) ? search_unit_id : unit_id;
    }
    constexpr int32_t replay_data_id() const noexcept {
        return table_id * REPLAY_IDS_PER_TABLE + table_row_index;
    }
};
static_assert(std::is_trivially_copyable_v<CardRow>);
static_assert(sizeof(CardRow) == 32 * 4 + 4 * 8 + 16);

struct CardGroupRow {
    StringId name = INVALID_STRING_ID;
    int32_t row_index = 0;
    Slice playable_card_ids{}; // into id_pool
    Slice hero_card_ids{};     // into id_pool
};
static_assert(std::is_trivially_copyable_v<CardGroupRow>);
static_assert(sizeof(CardGroupRow) == 24);

// ============================================================================
// BattleTimelineRow, GameModeRow, LocationRow, ArenaRow, SpawnGroup, SupportCard
// ============================================================================

struct BattleTimelineRow {
    StringId name = INVALID_STRING_ID;
    int32_t row_index = 0;
    int32_t starting_elixir = 0;
    Slice section_lengths{}; // int_pool
    Slice section_types{};   // int_pool (TimelineSectionType)
    Slice section_flags{};   // int_pool
    Slice rate_lengths{};    // int_pool
    Slice full_bar_ms{};     // int_pool
    Slice rate_visible{};    // int_pool
    Slice rate_notify{};     // int_pool (0 or 1)
    Slice cooldown_lengths{}; // int_pool
    Slice cooldown_ms{};     // int_pool
    Slice event_times{};     // int_pool
};
static_assert(std::is_trivially_copyable_v<BattleTimelineRow>);
static_assert(sizeof(BattleTimelineRow) == 12 + 10 * 8);

struct GameModeRow {
    StringId name = INVALID_STRING_ID;
    int32_t row_index = 0;
    int32_t battle_timeline_id = INVALID_ROW_INDEX;
    int32_t battle_start_cooldown_ms = 0; // resolved with global fallback
    int32_t raw_battle_start_cooldown_ms = 0;
    StringId deck_selection = INVALID_STRING_ID;
    StringId card_level_adjustment = INVALID_STRING_ID;
};
static_assert(std::is_trivially_copyable_v<GameModeRow>);
static_assert(sizeof(GameModeRow) == 28);

struct LocationRow {
    StringId name = INVALID_STRING_ID;
    int32_t row_index = 0;
    int32_t legacy_global_id = 0;
    int32_t end_screen_delay_ms = 0;
    StringId tile_data_file_name = INVALID_STRING_ID;
    uint8_t has_legacy_global_id = 0;
    uint8_t pad[3] = {};
};
static_assert(std::is_trivially_copyable_v<LocationRow>);
static_assert(sizeof(LocationRow) == 24);

struct ArenaRow {
    StringId name = INVALID_STRING_ID;
    int32_t row_index = 0;
    int32_t arena_number = 0;
    int32_t location_id = INVALID_ROW_INDEX;
};
static_assert(std::is_trivially_copyable_v<ArenaRow>);
static_assert(sizeof(ArenaRow) == 16);

struct SpawnGroupObject {
    int32_t unit_id = INVALID_ROW_INDEX;
    int32_t x = 0;
    int32_t y = 0;
};
static_assert(std::is_trivially_copyable_v<SpawnGroupObject>);
static_assert(sizeof(SpawnGroupObject) == 12);

struct SpawnGroupRow {
    StringId name = INVALID_STRING_ID;
    int32_t row_index = 0;
    Slice objects{}; // into spawn_group_objects
    uint8_t mirror_y = 1;
    uint8_t pad[3] = {};
};
static_assert(std::is_trivially_copyable_v<SpawnGroupRow>);
static_assert(sizeof(SpawnGroupRow) == 20);

struct SupportCardRow {
    StringId name = INVALID_STRING_ID;
    int32_t row_index = 0;
    int32_t support_rarity_id = INVALID_ROW_INDEX;
    int32_t spawn_group_id = INVALID_ROW_INDEX;
    int32_t summoner_action_id = INVALID_ROW_INDEX;
};
static_assert(std::is_trivially_copyable_v<SupportCardRow>);
static_assert(sizeof(SupportCardRow) == 20);

// ============================================================================
// ActionField & ActionRow (flat POD action graph from actions.json)
// ============================================================================

struct ActionField {
    uint64_t aux64 = 0;            // TagMask.lo for AFT_TAG_MASK, or fnv1a_32 hash for AFT_STRING
    uint32_t key_hash = 0;         // fnv1a_32(field_name) — fields sorted ascending by key_hash
    StringId key_name = INVALID_STRING_ID;
    int32_t val_a = 0;             // scalar int/bool, resolved ref id, or Slice.offset
    int32_t val_b = 0;             // Slice.count, or original StringId for refs/exprs
    uint8_t type = AFT_NONE;
    uint8_t pad[7] = {};
};
static_assert(std::is_trivially_copyable_v<ActionField>);
static_assert(sizeof(ActionField) == 32);

struct ActionRow {
    TagMask game_tags_to_set{};
    StringId name = INVALID_STRING_ID;
    StringId class_name = INVALID_STRING_ID;
    StringId class_type_name = INVALID_STRING_ID;
    int32_t class_type = ACT_UNKNOWN;
    int32_t action_id = INVALID_ROW_INDEX;
    int32_t phase = ACTION_PHASE_ANY;
    int32_t delay_ms = 0;
    int32_t next_action_id = INVALID_ROW_INDEX;
    int32_t execute_if_expr_id = INVALID_ROW_INDEX;
    int32_t force_stop_if_expr_id = INVALID_ROW_INDEX;
    int32_t paused_if_expr_id = INVALID_ROW_INDEX;
    Slice sub_actions{};       // action_ids in id_pool (SubActions)
    Slice sub_actions_delay{}; // ints in int_pool (SubActionsDelay)
    Slice fields{};            // ActionFields in action_fields (sorted by key_hash)
    uint8_t singleton = 0;
    uint8_t next_action_wait = 0;
    uint8_t abort_if_instigator_dies = 1;
    uint8_t is_inert = 0;
    uint8_t is_lasting_effect = 0;
    uint8_t pad[7] = {};
};
static_assert(std::is_trivially_copyable_v<ActionRow>);
static_assert(sizeof(ActionRow) == 16 + 11 * 4 + 3 * 8 + 12);

// ============================================================================
// GameTables — Immutable Read-Only Container Shared Across All Battles/Threads
// ============================================================================

struct GameTables {
    // Metadata
    uint32_t schema_version = 0;
    uint32_t flags = 0;
    StringId version_str_id = INVALID_STRING_ID;
    StringId content_sha_str_id = INVALID_STRING_ID;
    int32_t character_count = 0;
    int32_t building_count = 0;

    // Flat Pools
    std::vector<char> string_blob;
    std::vector<uint32_t> string_offsets;
    std::vector<int32_t> int_pool;
    std::vector<int32_t> id_pool;
    std::vector<ExpressionSlot> expressions;

    // Tables
    std::vector<GameTagRow> game_tags;
    EntityFlagBits entity_flags{};
    std::vector<VariableRow> variables;
    std::vector<RarityRow> rarities;
    std::vector<RarityRow> support_rarities;
    std::vector<ExpLevelRow> exp_levels;
    std::vector<GlobalRow> globals;
    GlobalConfig global_config{};
    std::vector<ShapeRow> shapes;
    std::vector<DamageTypeRow> damage_types;
    std::vector<HealTypeRow> heal_types;
    std::vector<FilterRow> filters;
    std::vector<TargetResolverRow> target_resolvers;
    std::vector<BuffRow> buffs;
    std::vector<ProjectileRow> projectiles;
    std::vector<AreaEffectRow> area_effects;
    std::vector<AbilityRow> abilities;
    std::vector<AttackSequenceEntryRow> attack_sequence_entries;
    std::vector<UnitRow> units; // [0..character_count) characters, [character_count..end) buildings
    std::vector<CardListedUnit> card_listed_units;
    std::vector<SpellVariantOption> variant_options;
    std::vector<CardRow> cards;
    std::vector<CardGroupRow> card_groups;
    std::vector<BattleTimelineRow> timelines;
    std::vector<GameModeRow> game_modes;
    std::vector<LocationRow> locations;
    std::vector<ArenaRow> arenas;
    std::vector<SpawnGroupRow> spawn_groups;
    std::vector<SpawnGroupObject> spawn_group_objects;
    std::vector<SupportCardRow> support_cards;
    std::vector<ActionField> action_fields;
    std::vector<ActionRow> actions;

    // Startup-only lookup indices (NEVER used in Battle::step hot path)
    std::unordered_map<std::string_view, int32_t> unit_by_name;
    std::unordered_map<int32_t, int32_t> unit_by_global_id;
    std::unordered_map<std::string_view, int32_t> card_by_name;
    std::unordered_map<int32_t, int32_t> card_by_replay_id;
    std::unordered_map<std::string_view, int32_t> projectile_by_name;
    std::unordered_map<std::string_view, int32_t> buff_by_name;
    std::unordered_map<std::string_view, int32_t> area_effect_by_name;
    std::unordered_map<std::string_view, int32_t> ability_by_name;
    std::unordered_map<std::string_view, int32_t> filter_by_name;
    std::unordered_map<std::string_view, int32_t> shape_by_name;
    std::unordered_map<std::string_view, int32_t> damage_type_by_name;
    std::unordered_map<std::string_view, int32_t> target_resolver_by_name;
    std::unordered_map<std::string_view, int32_t> action_by_name;
    std::unordered_map<std::string_view, int32_t> variable_by_name;
    std::unordered_map<std::string_view, int32_t> game_tag_by_name;
    std::unordered_map<std::string_view, int32_t> rarity_by_name;
    std::unordered_map<std::string_view, int32_t> support_rarity_by_name;
    std::unordered_map<std::string_view, int32_t> game_mode_by_name;
    std::unordered_map<std::string_view, int32_t> timeline_by_name;
    std::unordered_map<std::string_view, int32_t> card_group_by_name;
    std::unordered_map<std::string_view, int32_t> location_by_name;
    std::unordered_map<std::string_view, int32_t> arena_by_name;
    std::unordered_map<std::string_view, int32_t> spawn_group_by_name;
    std::unordered_map<std::string_view, int32_t> support_card_by_name;
    std::unordered_map<std::string_view, int32_t> global_by_name;

    // Loaders
    static GameTables load_binary(const std::string& path);
    static GameTables load_binary_bytes(const uint8_t* data, size_t size);

    // Rebuild startup-only lookup indices (called automatically by loaders)
    void build_indices();

    // Version & metadata
    std::string_view version() const noexcept { return str(version_str_id); }
    std::string_view content_sha() const noexcept { return str(content_sha_str_id); }

    // Battle-only aliases. Do not relabel serialized tables or replay metadata.
    bool battle_compatible(std::string_view requested, std::string_view sha) const noexcept {
        auto pinned = [](std::string_view v, std::string_view h) {
            return (v == "17.456.261210" && h == "68fd183ca597b6745fe238f12111055900b92717") ||
                   (v == "17.456.261212" && h == "306fc2ec971df79597e16049dfc0dba0abc26469");
        };
        return (requested == version() && sha == content_sha()) ||
               (pinned(version(), content_sha()) && pinned(requested, sha));
    }
    bool is_client_17() const noexcept { return (flags & CRTB_FLAG_CLIENT_17) != 0; }

    // O(1) String Pool Accessor
    std::string_view str(StringId id) const noexcept {
        if (id < 0 || static_cast<size_t>(id + 1) >= string_offsets.size()) {
            return {};
        }
        uint32_t start = string_offsets[static_cast<size_t>(id)];
        uint32_t end = string_offsets[static_cast<size_t>(id) + 1];
        return std::string_view(string_blob.data() + start, end - start);
    }

    // O(1) Pool Slice Accessors
    const int32_t* ints_ptr(Slice s) const noexcept {
        return s.count > 0 ? (int_pool.data() + s.offset) : nullptr;
    }
    const int32_t* ids_ptr(Slice s) const noexcept {
        return s.count > 0 ? (id_pool.data() + s.offset) : nullptr;
    }

    // Startup-only Name/ID Lookups (return INVALID_ROW_INDEX = -1 if absent)
    int32_t find_unit_by_name(std::string_view name) const noexcept;
    int32_t find_character_by_name(std::string_view name) const noexcept;
    int32_t find_building_by_name(std::string_view name) const noexcept;
    int32_t find_unit_by_global_id(int32_t global_id) const noexcept;
    int32_t find_card_by_name(std::string_view name) const noexcept;
    int32_t find_spell_by_name(std::string_view name) const noexcept { return find_card_by_name(name); }
    int32_t find_card_by_replay_id(int32_t replay_id) const noexcept;
    int32_t find_projectile_by_name(std::string_view name) const noexcept;
    int32_t find_buff_by_name(std::string_view name) const noexcept;
    int32_t find_area_effect_by_name(std::string_view name) const noexcept;
    int32_t find_ability_by_name(std::string_view name) const noexcept;
    int32_t find_filter_by_name(std::string_view name) const noexcept;
    int32_t find_shape_by_name(std::string_view name) const noexcept;
    int32_t find_damage_type_by_name(std::string_view name) const noexcept;
    int32_t find_target_resolver_by_name(std::string_view name) const noexcept;
    int32_t find_action_by_name(std::string_view name) const noexcept;
    int32_t find_variable_by_name(std::string_view name) const noexcept;
    int32_t find_game_tag_by_name(std::string_view name) const noexcept;
    int32_t find_rarity_by_name(std::string_view name) const noexcept;
    int32_t find_support_rarity_by_name(std::string_view name) const noexcept;
    int32_t find_game_mode_by_name(std::string_view name) const noexcept;
    int32_t find_timeline_by_name(std::string_view name) const noexcept;
    int32_t find_card_group_by_name(std::string_view name) const noexcept;
    int32_t find_location_by_name(std::string_view name) const noexcept;
    int32_t find_arena_by_name(std::string_view name) const noexcept;
    int32_t find_spawn_group_by_name(std::string_view name) const noexcept;
    int32_t find_support_card_by_name(std::string_view name) const noexcept;
    int32_t find_global_by_name(std::string_view name) const noexcept;

    // Hot-path O(1) / O(log F) Pure Helpers (ZERO allocations!)
    int32_t rarity_multiplier(int32_t rarity_id, int32_t step_index) const noexcept;
    int32_t card_form_row(int32_t card_id, int32_t form) const noexcept;
    int32_t variant_pick(int32_t card_id, int32_t free_elixir, int32_t full_bar_ms, int32_t max_mana) const noexcept;
    int32_t attack_seq_window_at(int32_t unit_id, int32_t attack_timer_ms) const noexcept;
    int32_t card_unit_at(int32_t card_id, int32_t index) const noexcept;
    int32_t timeline_section_flag(int32_t timeline_id, int32_t section) const noexcept;

    // Flat ActionField O(log F) Lookup (binary search on key_hash, zero alloc)
    const ActionField* find_action_field(int32_t action_id, uint32_t key_hash) const noexcept;
    const ActionField* find_action_field(int32_t action_id, std::string_view field_name) const noexcept {
        return find_action_field(action_id, static_cast<uint32_t>(fnv1a_32(field_name)));
    }
    int32_t action_field_int(int32_t action_id, uint32_t key_hash, int32_t fallback = 0) const noexcept;
    bool action_field_bool(int32_t action_id, uint32_t key_hash, bool fallback = false) const noexcept;
    int32_t action_field_ref(int32_t action_id, uint32_t key_hash) const noexcept;
};

} // namespace crsim
