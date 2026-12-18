// Ported from crforge core/src/main/java/org/crforge/core/battle/action/{ActionHolder,ActionInstance,ActionContext,ActionOwner,BattleAction,ActionRow,RowAction,InertAction,DamageHeard,ConeShape,Group,Interval,WithDuration,Select,Filter,WaitToActivate,FlipFlop,FilterByEnemy,RunActionAtHealth,AliveTimer,TimerQuest,SoulDrain,SetVariable,BlackboardSetInt,WriteInstigatorInfoToContext,ContextToVariable,WriteResolverResultToContext,RunOnResolvedObjects,RunOnInstigator,CardDeployListener,RunOnMatchingUnitsInGroup,RunIfUnitGroupContains,RunActionOnShooter,RunIfGameObjectExists,RunActionOnTroopDestroyed,RunOnAttached,RunIfInstigatorMatches,RunActionOnInstigatorDeath,RunActionOnObjectsInContext,ClaimLocksOnResolvedObjects,RunOnCardDeploy,SetAttackSequenceIndex,ChangeGameObjectData,TakeDamage,DealDamage,Kill,SetCharacterLevel,Heal,Hide,Knockback,ResetPath,SetShield,DoPushbackFromInstigator,SetInstantHit,ResetTarget,OverrideProjectileSpeed,SpawnBuff,Clone,SpawnResetableAreaEffect,AbilityDelivered,UseAbility,OverrideAbilityButtonState,ReadyChampionAbility,ChampionAbility,ProjectileDeflected,PlayAnimationIfHasTarget}.java,
// battle/EntityActions.java, battle/EntityHolder.java,
// battle/spawn/{SpawnCharacters,SpawnProjectile,SpawnAreaEffect}.java,
// battle/unit/{KnockbackRun,PushbackFromInstigatorRun,ResetableAreaEffectRun,ChampionController}.java
// @ c82e2d0f (https://github.com/voonhous/crforge)
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <type_traits>

#include "crsim/combat_target.hpp"
#include "crsim/core_types.hpp"
#include "crsim/data_tables.hpp"
#include "crsim/expr_filter.hpp"
#include "crsim/match_deploy.hpp"

namespace crsim {

// ============================================================================
// Batch A (W2-M8A, 67 classes) vs Batch B (W2-M9, 55 classes) Ownership Split
// ============================================================================
// Every ActionClassType (1..122) is assigned unambiguously to Batch A or Batch B:
//
// BATCH A — Core Runtime + 67 Foundational / General / Inert Action Classes
//   (implemented in src/actions_batch_a.cpp; covers 1,851 / 1,987 rows = 93.16% of 17.456.261210)
//
//   [1] Control Flow & Timing Combinators (12):
//     ACT_GROUP (49)                                   ACT_INTERVAL (53)
//     ACT_WITH_DURATION (116)                          ACT_SELECT (90)
//     ACT_FILTER (37)                                  ACT_WAIT_TO_ACTIVATE (114)
//     ACT_RUN_ACTION_AT_HEALTH (74)                    ACT_ENABBLE_HP_BAR_CONDITION_FOR_DURATION (35)
//     ACT_SOUL_DRAIN (101)                             ACT_AEO_RUN_ACTION_AT_ALIVE_TIMER (5)
//     ACT_TIMER_QUEST (112)                            ACT_FLIP_FLOP (39)
//
//   [2] Variables & Blackboard Context (5):
//     ACT_SET_VARIABLE (99)                            ACT_BLACKBOARD_SET_INT (11)
//     ACT_WRITE_INSTIGATOR_INFO_TO_CONTEXT (117)       ACT_CONTEXT_TO_VARIABLE (27)
//     ACT_WRITE_RESOLVER_RESULT_TO_CONTEXT (118)
//
//   [3] Routing, Delegation, Filters, Resolvers & Triggers (15):
//     ACT_RUN_ACTION_ON_RESOLVED_GAME_OBJECTS (80)     ACT_RUN_ON_INSTIGATOR (88)
//     ACT_ACTIVATE_ON_CARD_DEPLOY (3)                  ACT_RUN_ON_MATCHING_UNITS_IN_GROUP (89)
//     ACT_RUN_ACTION_IF_UNIT_GROUP_CONTAINS (75)       ACT_RUN_ACTION_ON_SHOOTER (81)
//     ACT_RUN_IF_GAME_OBJECT_EXISTS (84)               ACT_RUN_ACTION_ON_TROOP_DESTROYED (82)
//     ACT_RUN_ON_ATTACHED (86)                         ACT_RUN_IF_INSTIGATOR_MATCHES (85)
//     ACT_FILTER_BY_ENEMY (38)                         ACT_RUN_ACTION_ON_INSTIGATOR_DEATH (78)
//     ACT_RUN_ACTION_ON_OBJECTS_IN_CONTEXT (79)        ACT_CLAIM_LOCKS_ON_RESOLVED_GAME_OBJECTS (25)
//     ACT_RUN_ON_CARD_DEPLOY (87)
//
//   [4] Combat, Health, Damage, Heal, Pushback & Unit State (15):
//     ACT_SET_ATTACK_SEQUENCE_INDEX (92)               ACT_CHANGE_GAME_OBJECT_DATA (22)
//     ACT_TAKE_DAMAGE (109)                            ACT_DEAL_DAMAGE (33)
//     ACT_KILL (54)                                    ACT_SET_CHARACTER_LEVEL (93)
//     ACT_HEAL (50)                                    ACT_HIDE (51)
//     ACT_KNOCKBACK (55)                               ACT_RESET_PATH (71)
//     ACT_SET_SHIELD (97)                              ACT_DO_PUSHBACK_FROM_INSTIGATOR (34)
//     ACT_SET_INSTANT_HIT (96)                         ACT_RESET_TARGET (72)
//     ACT_OVERRIDE_PROJECTILE_SPEED (65)
//
//   [5] Spawning, Cloning & Core Abilities (10):
//     ACT_SPAWN (102)                                  ACT_SPAWN_TO_LOCATION (106)
//     ACT_OVERRIDE_ABILITY_BUTTON_STATE (64)           ACT_ABILITY_DELIVERED (1)
//     ACT_SPAWN_RESETABLE_AEO (104)                    ACT_CLONE (26)
//     ACT_PROJECTILE_DEFLECTED (68)                    ACT_USE_ABILITY (113)
//     ACT_READY_CHAMPION_ABILITY (70)                  ACT_CHAMPION_ABILITY_DATA (21)
//
//   [6] Inert / Visual-Only Actions (10):
//     ACT_PLAY_EFFECT (67)                             ACT_RUN_FORCED_ANIMATION_ONCE (83)
//     ACT_SET_ANIMATION_MODIFIER (91)                  ACT_STOP_FORCED_ANIMATION (108)
//     ACT_PLAY_ANIMATION_IF_HAS_TARGET (66)            ACT_RUN_ACTION_ON_CALLBACK_WITH_THRESHOLD (77)
//     ACT_CHAMPION_LOGIC_ABILITY_BUTTON_ANIMATOR_DATA (119)
//     ACT_ANIMATOR_LAYER (120)                         ACT_ADD_HEALTH_BAR_PART (121)
//     ACT_VISUAL_ACTION_GROUP (122)
//
// BATCH B — 55 Card-Specific / Evo / Hero / Champion / Chaos Specialty Actions
//   (reserved for W2-M9 src/actions_batch_b.cpp via set_batch_b_dispatcher(); 136 / 1,987 rows):
//     ACT_ACTIVATE_EVOLUTIONS (2)                      ACT_ADD_GAME_OBJECT_TO_CONTEXT_LIST (4)
//     ACT_AIR_TO_GROUND (6)                            ACT_ARC_PULL_TO_POSITION (7)
//     ACT_ATTACK_CHAIN (8)                             ACT_BARB_BARREL_HERO_RE_ROLL (9)
//     ACT_BERSERK (10)                                 ACT_BLOWDART_GOBLIN_EVO_CONTROLLER (12)
//     ACT_BLOWDART_GOBLIN_EVO_DAMAGE (13)              ACT_BLOWDART_GOBLIN_EVO_DART_SELECT (14)
//     ACT_BOSS_BANDIT_ABILITY (15)                     ACT_BURST_ATTACK (16)
//     ACT_CANNON_BARRAGE (17)                          ACT_CANNON_PROJECTILE_SPAWN (18)
//     ACT_CAPTURE_CHARACTER (19)                       ACT_CHAIN_PROJECTILE_ATTACK (20)
//     ACT_CHAOS_S2_BADGE_TRACKER (23)                  ACT_CHEF_TOWER (24)
//     ACT_COUNTER (28)                                 ACT_CREATE_PARALLEL_PROJECTILES (29)
//     ACT_DAMAGE_REACTION (30)                         ACT_DAMAGING_PUSH_BACK (31)
//     ACT_DASHING_ATTACK_CHAIN (32)                    ACT_EXECUTIONER_EVO_PROJECTILE (36)
//     ACT_GHOST_EVO_ACTION (40)                        ACT_GHOST_EVO_SPAWN_SUMMON (41)
//     ACT_GIANT_BUFFER_BUFF (42)                       ACT_GIANT_BUFFER_BUFF_VISUAL (43)
//     ACT_GIANT_BUFFER_COLLECT_FRIENDS (44)            ACT_GOBLIN_DRILL_EVO_RELOCATE (45)
//     ACT_GOBLIN_HUT_LIFE_STATE (46)                   ACT_GOBLINSTEIN_ABILITY (47)
//     ACT_GROUND_TO_AIR (48)                           ACT_HUNTER_NET_ATTACK (52)
//     ACT_LASER_BALL (56)                              ACT_LUMBERJACK_GHOST_WAIT_UNTIL_LOOSE_BUFF (57)
//     ACT_MEGA_KNIGHT_UPPERCUT (58)                    ACT_MEGA_MINION_HERO_ABILITY (59)
//     ACT_MINI_PEKKA_HERO_QUEST (60)                   ACT_MIRRORED_EXTRA_SPELL (61)
//     ACT_MORPH (62)                                   ACT_MUSKETEER_SNIPE (63)
//     ACT_RAMPING_BEAM_ATTACK (69)                     ACT_ROLLING_PROJECTILE (73)
//     ACT_RUN_ACTION_LIST_ON_OBJECTS_IN_SHAPE_WITH_PRIO (76)
//     ACT_SET_CHARGE (94)                              ACT_SET_INDICATOR_ON_TARGET (95)
//     ACT_SET_TARGET_FROM_CONTEXT (98)                 ACT_SKELETON_BARREL_POP_BALLOON (100)
//     ACT_SPAWN_GUARD (103)                            ACT_SPAWN_THROUGH_RESOLVER (105)
//     ACT_SPAWN_WITH_INSTIGATOR_DATA (107)             ACT_TARGET_INDICATOR_ATTACK (110)
//     ACT_TAUNT (111)                                  ACT_WARP_CHARACTER (115)
// ============================================================================

inline constexpr bool is_batch_a_action(int32_t class_type) noexcept {
    switch (class_type) {
        // Control flow & timing (12)
        case ACT_GROUP:
        case ACT_INTERVAL:
        case ACT_WITH_DURATION:
        case ACT_SELECT:
        case ACT_FILTER:
        case ACT_WAIT_TO_ACTIVATE:
        case ACT_RUN_ACTION_AT_HEALTH:
        case ACT_ENABBLE_HP_BAR_CONDITION_FOR_DURATION:
        case ACT_SOUL_DRAIN:
        case ACT_AEO_RUN_ACTION_AT_ALIVE_TIMER:
        case ACT_TIMER_QUEST:
        case ACT_FLIP_FLOP:
        // Variables & blackboard context (5)
        case ACT_SET_VARIABLE:
        case ACT_BLACKBOARD_SET_INT:
        case ACT_WRITE_INSTIGATOR_INFO_TO_CONTEXT:
        case ACT_CONTEXT_TO_VARIABLE:
        case ACT_WRITE_RESOLVER_RESULT_TO_CONTEXT:
        // Routing, delegation, filters, resolvers & triggers (15)
        case ACT_RUN_ACTION_ON_RESOLVED_GAME_OBJECTS:
        case ACT_RUN_ON_INSTIGATOR:
        case ACT_ACTIVATE_ON_CARD_DEPLOY:
        case ACT_RUN_ON_MATCHING_UNITS_IN_GROUP:
        case ACT_RUN_ACTION_IF_UNIT_GROUP_CONTAINS:
        case ACT_RUN_ACTION_ON_SHOOTER:
        case ACT_RUN_IF_GAME_OBJECT_EXISTS:
        case ACT_RUN_ACTION_ON_TROOP_DESTROYED:
        case ACT_RUN_ON_ATTACHED:
        case ACT_RUN_IF_INSTIGATOR_MATCHES:
        case ACT_FILTER_BY_ENEMY:
        case ACT_RUN_ACTION_ON_INSTIGATOR_DEATH:
        case ACT_RUN_ACTION_ON_OBJECTS_IN_CONTEXT:
        case ACT_CLAIM_LOCKS_ON_RESOLVED_GAME_OBJECTS:
        case ACT_RUN_ON_CARD_DEPLOY:
        // Combat, health, damage, heal, pushback & unit state (15)
        case ACT_SET_ATTACK_SEQUENCE_INDEX:
        case ACT_CHANGE_GAME_OBJECT_DATA:
        case ACT_TAKE_DAMAGE:
        case ACT_DEAL_DAMAGE:
        case ACT_KILL:
        case ACT_SET_CHARACTER_LEVEL:
        case ACT_HEAL:
        case ACT_HIDE:
        case ACT_KNOCKBACK:
        case ACT_RESET_PATH:
        case ACT_SET_SHIELD:
        case ACT_DO_PUSHBACK_FROM_INSTIGATOR:
        case ACT_SET_INSTANT_HIT:
        case ACT_RESET_TARGET:
        case ACT_OVERRIDE_PROJECTILE_SPEED:
        // Spawning, cloning & core abilities (10)
        case ACT_SPAWN:
        case ACT_SPAWN_TO_LOCATION:
        case ACT_OVERRIDE_ABILITY_BUTTON_STATE:
        case ACT_ABILITY_DELIVERED:
        case ACT_SPAWN_RESETABLE_AEO:
        case ACT_CLONE:
        case ACT_PROJECTILE_DEFLECTED:
        case ACT_USE_ABILITY:
        case ACT_READY_CHAMPION_ABILITY:
        case ACT_CHAMPION_ABILITY_DATA:
        // Inert / visual-only (10)
        case ACT_PLAY_EFFECT:
        case ACT_RUN_FORCED_ANIMATION_ONCE:
        case ACT_SET_ANIMATION_MODIFIER:
        case ACT_STOP_FORCED_ANIMATION:
        case ACT_PLAY_ANIMATION_IF_HAS_TARGET:
        case ACT_RUN_ACTION_ON_CALLBACK_WITH_THRESHOLD:
        case ACT_CHAMPION_LOGIC_ABILITY_BUTTON_ANIMATOR_DATA:
        case ACT_ANIMATOR_LAYER:
        case ACT_ADD_HEALTH_BAR_PART:
        case ACT_VISUAL_ACTION_GROUP:
            return true;
        default:
            return false;
    }
}

inline constexpr bool is_batch_b_action(int32_t class_type) noexcept {
    return class_type >= 1 && class_type <= ACT_VISUAL_ACTION_GROUP && !is_batch_a_action(class_type);
}

// ============================================================================
// Constants
// ============================================================================

inline constexpr int32_t ACTION_OWN_DELAY = -1;
inline constexpr int32_t INVALID_CONTEXT_ID = -1;
inline constexpr int32_t ACTION_NO_VARIABLE = -1;
inline constexpr int32_t ACTION_NO_UNIT_ROW = -1;
inline constexpr int32_t ACTION_NO_KEY = 0;

inline constexpr int32_t ACTION_INTERVAL_USUAL_RATE = 100;
inline constexpr int32_t ACTION_INTERVAL_NO_LIMIT = -1;
inline constexpr int32_t ACTION_CLONE_DEFAULT_DURATION_MS = 500;
inline constexpr int32_t ACTION_TIMER_QUEST_DEFAULT_INTERVAL_MS = 1000;
inline constexpr int32_t ACTION_CLAIM_LOCK_CHANNEL = 0;

// ChampionController button states (ChampionController.java @ c82e2d0f)
namespace champion_button_state {
inline constexpr int32_t UNKNOWN                 = 0;
inline constexpr int32_t ABSENT                  = 1;
inline constexpr int32_t READY                   = 2;
inline constexpr int32_t DEPLOYING               = 3;
inline constexpr int32_t LIMITED_AVAILABILITY    = 4;
inline constexpr int32_t ERR_START               = 5;
inline constexpr int32_t ALL_CHARGES_CONSUMED    = 6;
inline constexpr int32_t PENDING                 = 7;
inline constexpr int32_t ON_COOLDOWN             = 8;
inline constexpr int32_t NOT_ENOUGH_ELIXIR       = 9;
inline constexpr int32_t CASTING                 = 10;
inline constexpr int32_t DISABLED                = 11;
inline constexpr int32_t TEMPORARILY_UNAVAILABLE = 12;
inline constexpr int32_t NO_YET_AVAILABLE        = 13;
inline constexpr int32_t ERR_MAX                 = 14;

int32_t from_name(std::string_view name) noexcept;
} // namespace champion_button_state

// ============================================================================
// ActionContext & ActionContextPool (Zero-Allocation POD)
// Ported from ActionContext.java @ c82e2d0f
// ============================================================================

inline constexpr int32_t MAX_ACTION_CONTEXTS = 32;
inline constexpr int32_t MAX_CTX_MAIN_INTS = 12;
inline constexpr int32_t MAX_CTX_SCRATCH_INTS = 8;
inline constexpr int32_t MAX_CTX_MAIN_OBJ_LISTS = 3;
inline constexpr int32_t MAX_CTX_SCRATCH_OBJ_LISTS = 2;
inline constexpr int32_t MAX_CTX_MAIN_OBJ_IDS = 24;
inline constexpr int32_t MAX_CTX_SCRATCH_OBJ_IDS = 12;

struct ActionContextIntEntry {
    int32_t key = 0;
    int32_t value = 0;
};

struct ActionContextMainObjList {
    int32_t key = 0;
    int32_t count = 0;
    int32_t ids[MAX_CTX_MAIN_OBJ_IDS] = {};
};

struct ActionContextScratchObjList {
    int32_t key = 0;
    int32_t count = 0;
    int32_t ids[MAX_CTX_SCRATCH_OBJ_IDS] = {};
};

struct ActionContext {
    ActionContextIntEntry main_ints[MAX_CTX_MAIN_INTS] = {};
    int32_t main_int_count = 0;

    ActionContextIntEntry scratch_ints[MAX_CTX_SCRATCH_INTS] = {};
    int32_t scratch_int_count = 0;

    ActionContextMainObjList main_lists[MAX_CTX_MAIN_OBJ_LISTS] = {};
    int32_t main_list_count = 0;

    ActionContextScratchObjList scratch_lists[MAX_CTX_SCRATCH_OBJ_LISTS] = {};
    int32_t scratch_list_count = 0;

    int32_t ref_count = 0;
    uint8_t active = 0;
    uint8_t pad[3] = {};

    static constexpr int32_t key_of(std::string_view name) noexcept {
        return fnv1a_32(name);
    }

    void reset() noexcept {
        main_int_count = 0;
        scratch_int_count = 0;
        main_list_count = 0;
        scratch_list_count = 0;
        ref_count = 0;
        active = 0;
    }

    void write(bool to_scratch, int32_t key, int32_t value) noexcept;
    bool read_board(bool from_scratch, int32_t key, int32_t& out_value) const noexcept;
    bool read(int32_t key, int32_t& out_value) const noexcept;

    // Clears or creates the object list under key in the chosen board, returns true on success.
    bool prepare_object_list(bool to_scratch, int32_t key, bool clear_existing) noexcept;
    bool append_object_id(bool to_scratch, int32_t key, int32_t entity_id) noexcept;

    // Reads object IDs under key in one board. Returns count (0 if absent), sets out_ptr.
    int32_t read_objects(bool from_scratch, int32_t key, const int32_t*& out_ptr) const noexcept;

    // Removes id from every object list in the main board, keeping order.
    void object_left(int32_t entity_id) noexcept;
};
static_assert(std::is_trivially_copyable_v<ActionContext>, "ActionContext must be trivially copyable POD");

struct ActionContextPool {
    ActionContext slots[MAX_ACTION_CONTEXTS] = {};

    void clear() noexcept {
        for (int32_t i = 0; i < MAX_ACTION_CONTEXTS; ++i) {
            slots[i].reset();
        }
    }

    // Allocates a fresh active context with ref_count = 1. Returns INVALID_CONTEXT_ID if full.
    int32_t alloc() noexcept {
        for (int32_t i = 0; i < MAX_ACTION_CONTEXTS; ++i) {
            if (!slots[i].active) {
                slots[i].reset();
                slots[i].active = 1;
                slots[i].ref_count = 1;
                return i;
            }
        }
        return INVALID_CONTEXT_ID;
    }

    ActionContext* get(int32_t context_id) noexcept {
        if (context_id < 0 || context_id >= MAX_ACTION_CONTEXTS || !slots[context_id].active) {
            return nullptr;
        }
        return &slots[context_id];
    }

    const ActionContext* get(int32_t context_id) const noexcept {
        if (context_id < 0 || context_id >= MAX_ACTION_CONTEXTS || !slots[context_id].active) {
            return nullptr;
        }
        return &slots[context_id];
    }

    void retain(int32_t context_id) noexcept {
        if (ActionContext* c = get(context_id)) {
            ++c->ref_count;
        }
    }

    void release(int32_t context_id) noexcept {
        if (ActionContext* c = get(context_id)) {
            if (c->ref_count > 0) {
                --c->ref_count;
            }
            if (c->ref_count == 0) {
                c->reset();
            }
        }
    }

    int32_t active_count() const noexcept {
        int32_t n = 0;
        for (int32_t i = 0; i < MAX_ACTION_CONTEXTS; ++i) {
            if (slots[i].active) ++n;
        }
        return n;
    }
};
static_assert(std::is_trivially_copyable_v<ActionContextPool>, "ActionContextPool must be trivially copyable POD");

// ============================================================================
// ConeShape & Target Resolver Helpers (Zero-Allocation POD)
// Ported from ConeShape.java, RunOnResolvedObjects.java @ c82e2d0f
// ============================================================================

struct ConeShape {
    static constexpr int32_t FULL_TURN = 359;
    static constexpr int32_t REACH_LIMIT = 89;

    int32_t radius = 0;
    int32_t angle = 0;
    int32_t angle_offset = 0;
    bool use_direction = false;
    bool check_origin = false;

    static constexpr ConeShape circle(int32_t radius_v, bool check_origin_v = false) noexcept {
        return ConeShape{radius_v, 360, 0, false, check_origin_v};
    }

    static constexpr ConeShape from_shape_row(const ShapeRow& row) noexcept {
        if (row.shape_class == SHAPE_CIRCLE) {
            return ConeShape{row.radius, 360, 0, false, row.check_origin != 0};
        }
        return ConeShape{
            row.radius,
            row.angle,
            row.angle_offset,
            row.use_game_object_direction != 0,
            row.check_origin != 0
        };
    }

    constexpr int32_t direction(int32_t heading) const noexcept {
        return floor_mod(wrap_add(angle_offset, use_direction ? heading : 0), 360);
    }

    bool keeps(int32_t dir, int32_t dx, int32_t dy, int32_t collision_radius) const noexcept;
};
static_assert(std::is_trivially_copyable_v<ConeShape>, "ConeShape must be trivially copyable POD");

struct ActionResolverCandidate {
    int32_t entity_id = INVALID_ENTITY_ID;
    int32_t x = 0;
    int32_t y = 0;
    int32_t current_hp_plus_shield = 0;
    int32_t max_hp_plus_shield = 0;
    int32_t unit_global_id = ACTION_NO_UNIT_ROW;
    StringId row_name_sid = INVALID_STRING_ID;
};
static_assert(std::is_trivially_copyable_v<ActionResolverCandidate>, "ActionResolverCandidate must be POD");

// Exact port of RunOnResolvedObjects.pick() and RunOnResolvedObjects.ranked() (zero heap alloc)
int32_t resolve_pick_index(
    const GameTables& tables,
    int32_t origin_x,
    int32_t origin_y,
    const ActionResolverCandidate* pool,
    int32_t pool_count,
    Slice strategies) noexcept;

int32_t resolve_ranked_indices(
    const GameTables& tables,
    int32_t origin_x,
    int32_t origin_y,
    const ActionResolverCandidate* pool,
    int32_t pool_count,
    Slice strategies,
    int32_t cap,
    int32_t* out_indices) noexcept;

// ============================================================================
// DamageHeard & PushbackFromInstigatorParams (POD)
// ============================================================================

struct DamageHeard {
    int32_t amount = 0;
    int32_t source_entity_id = INVALID_ENTITY_ID;
    bool reflected = false;
    bool no_counter = false;
};
static_assert(std::is_trivially_copyable_v<DamageHeard>, "DamageHeard must be POD");

struct PushbackFromInstigatorParams {
    int32_t strength = 1000;
    int32_t directional_offset = 50;
    TagMask disallow_tags{};
    bool forced = true;
    bool attack = false;
    bool proportional = false;
    bool reset_if_stronger = true;
    bool invisible = false;
    bool reset_avoidance = true;
};
static_assert(std::is_trivially_copyable_v<PushbackFromInstigatorParams>, "PushbackFromInstigatorParams must be POD");

// ============================================================================
// ActionInstance & PendingActionEntry (Zero-Allocation POD)
// Ported from ActionInstance.java & ActionHolder.Entry @ c82e2d0f
// ============================================================================

inline constexpr int32_t ACTION_INSTANCE_I64_SLOTS = 2;
inline constexpr int32_t ACTION_INSTANCE_I32_SLOTS = 16;
inline constexpr int32_t ACTION_TROOP_DESTROYED_MAX_SPAWNED = 15;

struct PendingActionEntry {
    int32_t action_id = INVALID_ROW_INDEX;
    int32_t instigator_id = INVALID_ENTITY_ID;
    int32_t context_id = INVALID_CONTEXT_ID;
    int32_t cause_x = 0;
    int32_t ticks = 0;
};
static_assert(std::is_trivially_copyable_v<PendingActionEntry>, "PendingActionEntry must be POD");
static_assert(sizeof(PendingActionEntry) == 20, "PendingActionEntry expected 20 bytes");

// Generic POD state storage inside ActionInstance (80 bytes — supports all Batch A & Batch B runs)
union ActionInstancePayload {
    struct {
        int64_t i64[ACTION_INSTANCE_I64_SLOTS];
        int32_t i32[ACTION_INSTANCE_I32_SLOTS];
    } raw;

    struct {
        int64_t counter_us;     // thousandths of a millisecond (WithDuration.java)
        int64_t duration_us;    // durationMs * 1000
        int32_t affected_by_hit_speed;
        int32_t reset_if_singleton;
    } duration;

    struct {
        int64_t reserved64[2];
        int32_t counter_ms;
        int32_t repetitions;
    } interval;

    struct {
        int64_t reserved64[2];
        int32_t timer_ms;
        int32_t active;
    } flip_flop;

    struct {
        int64_t reserved64[2];
        int32_t next_index;
    } at_health;

    struct {
        int64_t reserved64[2];
        int32_t index;
        int32_t count;
    } alive_timer;

    struct {
        int64_t reserved64[2];
        int32_t progress_ms;
        int32_t delay_ms;
        int32_t done;
    } timer_quest;

    struct {
        int64_t reserved64[2];
        int32_t end_tick;
    } soul_drain;

    struct {
        int64_t reserved64[2];
        int32_t hider_id;
        int32_t time_ms;
        int32_t duration_ms;
        int32_t stop_when_hider_dies;
    } hide;

    struct {
        int64_t reserved64[2];
        int32_t watched_instigator_id;
    } on_instigator_death;

    struct {
        int64_t reserved64[2];
        int32_t spawned_count;
        int32_t spawned_ids[ACTION_TROOP_DESTROYED_MAX_SPAWNED];
    } troop_destroyed;

    struct {
        int64_t reserved64[2];
        int32_t total_elixir;
    } card_deploy;

    struct {
        int64_t reserved64[2];
        int32_t counter_ms;
        int32_t height;
        int32_t duration_ms;
        int32_t top_height;
        int32_t kept_instigator_id;
        int32_t pass_instigator;
        int32_t landing_action_id;
    } knockback;

    struct {
        int64_t reserved64[2];
        int32_t due_tick;
        int32_t cause_gone;
    } pushback_instigator;

    struct {
        int64_t reserved64[2];
        int32_t aoe_entity_id;
        int32_t stay_ms;
    } resetable_aoe;

    struct {
        int64_t reserved64[2];
        int32_t slot_index;
    } champion_slot;

    uint8_t bytes[80];
};
static_assert(std::is_trivially_copyable_v<ActionInstancePayload>, "ActionInstancePayload must be POD");
static_assert(sizeof(ActionInstancePayload) == 80, "ActionInstancePayload expected 80 bytes");

struct ActionInstance {
    TagMask tags{};
    int32_t action_id = INVALID_ROW_INDEX;
    int32_t class_type = ACT_UNKNOWN;
    int32_t context_id = INVALID_CONTEXT_ID;
    int32_t instigator_id = INVALID_ENTITY_ID;
    int32_t cause_x = 0;
    uint8_t finished = 0;
    uint8_t flags = 0;
    uint8_t sub_state = 0;
    uint8_t pad0 = 0;
    uint32_t pad1 = 0;
    ActionInstancePayload payload{};

    constexpr bool is_finished() const noexcept { return finished != 0; }
    constexpr void finish() noexcept { finished = 1; }
    constexpr void add_tags(TagMask more) noexcept { tags = tags | more; }
    constexpr void clear_tags(TagMask mask) noexcept {
        tags.lo &= ~mask.lo;
        tags.hi &= ~mask.hi;
    }
};
static_assert(std::is_trivially_copyable_v<ActionInstance>, "ActionInstance must be trivially copyable POD");
static_assert(sizeof(ActionInstance) == 128, "ActionInstance expected exactly 128 bytes (2 cache lines)");

// ============================================================================
// ActionStoragePool (Shared Zero-Allocation POD Pool for All ActionHolders)
// Replaces per-holder 14.8 KiB inline arrays with compact 188-byte handle holders!
// ============================================================================
struct ActionStoragePool {
    static constexpr int32_t MAX_POOL_PENDING = 128;
    static constexpr int32_t MAX_POOL_RUNNING = 96;

    PendingActionEntry pending[MAX_POOL_PENDING] = {};
    ActionInstance running[MAX_POOL_RUNNING] = {};
    uint8_t pending_used[MAX_POOL_PENDING] = {};
    uint8_t running_used[MAX_POOL_RUNNING] = {};
    int16_t pending_active = 0;
    int16_t running_active = 0;
    int16_t pending_high_water = 0;
    int16_t running_high_water = 0;

    void clear() noexcept {
        if (pending_high_water > 0) {
            std::memset(pending_used, 0, static_cast<size_t>(pending_high_water));
        }
        if (running_high_water > 0) {
            std::memset(running_used, 0, static_cast<size_t>(running_high_water));
        }
        pending_active = 0;
        running_active = 0;
        pending_high_water = 0;
        running_high_water = 0;
    }

    int16_t alloc_pending() noexcept {
        for (int16_t i = 0; i < MAX_POOL_PENDING; ++i) {
            if (!pending_used[i]) {
                pending_used[i] = 1;
                ++pending_active;
                if (i + 1 > pending_high_water) pending_high_water = static_cast<int16_t>(i + 1);
                return i;
            }
        }
        return -1;
    }

    void free_pending(int16_t idx) noexcept {
        if (idx >= 0 && idx < MAX_POOL_PENDING && pending_used[idx]) {
            pending_used[idx] = 0;
            --pending_active;
        }
    }

    int16_t alloc_running() noexcept {
        for (int16_t i = 0; i < MAX_POOL_RUNNING; ++i) {
            if (!running_used[i]) {
                running_used[i] = 1;
                ++running_active;
                if (i + 1 > running_high_water) running_high_water = static_cast<int16_t>(i + 1);
                return i;
            }
        }
        return -1;
    }

    void free_running(int16_t idx) noexcept {
        if (idx >= 0 && idx < MAX_POOL_RUNNING && running_used[idx]) {
            running_used[idx] = 0;
            --running_active;
        }
    }
};
static_assert(std::is_trivially_copyable_v<ActionStoragePool>, "ActionStoragePool must be POD");

// ============================================================================
// Forward Declarations & ActionHostOps (Plain C Function Pointer Table — ZERO virtuals)
// ============================================================================

struct ActionHolder;
struct ActionEnv;

struct ActionHostOps {
    void* ctx = nullptr;
    void* batch_b_ctx = nullptr; // Extension hook for W2-M9 specialized BattleWorld ops

    // Immutable tables & POD context/action-storage pools
    const GameTables* tables = nullptr;
    ActionContextPool* context_pool = nullptr;
    ActionStoragePool* storage_pool = nullptr;

    // Battle-level queries
    bool (*in_pending_pass)(void* ctx) = nullptr;
    int32_t (*battle_tick)(void* ctx) = nullptr;
    int32_t (*arena_tile_width)(void* ctx) = nullptr;
    int32_t (*random_next)(void* ctx, int32_t range) = nullptr;
    ActionHolder* (*holder_of)(void* ctx, int32_t entity_id) = nullptr;
    bool (*is_live_object)(void* ctx, int32_t entity_id) = nullptr;
    bool (*is_live_or_queued)(void* ctx, int32_t entity_id) = nullptr;

    // Expression & filter evaluation (zero heap allocation)
    int32_t (*eval_expr)(void* ctx, int32_t owner_id, int32_t expr_id, int32_t context_id) = nullptr;
    bool (*matches_filter)(
        void* ctx, int32_t filter_id, int32_t candidate_id, int32_t asker_id, bool has_asker) = nullptr;

    // Entity property queries
    int32_t (*entity_x)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_y)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_heading)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_team)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_side)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_state)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_alive)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_is_character)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_is_area_effect)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_is_king_tower)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_has_movement)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_in_the_air)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_layer_ground)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_targeting_active)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_unit_global_id)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_packed_level)(void* ctx, int32_t entity_id) = nullptr;
    TagMask (*entity_tags)(void* ctx, int32_t entity_id) = nullptr;
    HitPoints* (*entity_hit_points)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_hit_speed_scale)(void* ctx, int32_t entity_id, int32_t base_value) = nullptr;
    int32_t (*entity_spawn_rate)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_age_ms)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_context_hitpoints)(
        void* ctx, int32_t entity_id, int32_t level_index, int32_t* out_hp, int32_t* out_shield) = nullptr;
    int32_t (*entity_shooter_id)(void* ctx, int32_t proj_id) = nullptr;
    int32_t (*entity_aoe_parent_id)(void* ctx, int32_t aoe_id) = nullptr;
    int32_t (*entity_attached_children)(
        void* ctx, int32_t owner_id, int32_t* out_ids, int32_t max_out) = nullptr;
    // Returns < 0 if owner is not in a group; otherwise writes member entity IDs (including owner) and returns count.
    int32_t (*entity_group_members)(
        void* ctx, int32_t owner_id, int32_t* out_ids, int32_t max_out) = nullptr;
    bool (*card_is_hero_form)(void* ctx, int32_t card_id) = nullptr;

    // Entity variables
    int32_t (*get_variable)(void* ctx, int32_t entity_id, int32_t var_key) = nullptr;
    void (*set_variable)(void* ctx, int32_t entity_id, int32_t var_key, int32_t value) = nullptr;

    // Combat, health, damage, heal, unit state mutations
    void (*queue_typed_hit)(
        void* ctx, int32_t target_id, int32_t source_id, int32_t amount, int32_t damage_type_id) = nullptr;
    void (*queue_action_damage)(
        void* ctx, int32_t target_id, int32_t source_id, int32_t damage_type_id, int32_t added_damage) = nullptr;
    void (*queue_heal)(
        void* ctx, int32_t target_id, int32_t cause_id, int32_t heal_type_id, int32_t added_heal) = nullptr;
    void (*kill_by)(void* ctx, int32_t target_id, int32_t killer_id) = nullptr;
    void (*change_level)(void* ctx, int32_t entity_id, int32_t new_packed_level) = nullptr;
    void (*change_character_data)(
        void* ctx, int32_t entity_id, int32_t new_unit_id, bool reset_target) = nullptr;
    void (*change_projectile_data)(void* ctx, int32_t entity_id, int32_t new_proj_id) = nullptr;
    void (*set_attack_sequence_index)(
        void* ctx, int32_t entity_id, int32_t index, bool even_if_combat_disabled) = nullptr;
    void (*reset_hit_in_progress)(
        void* ctx, int32_t entity_id, bool even_if_combat_disabled) = nullptr;
    void (*set_instant_hit)(void* ctx, int32_t entity_id) = nullptr;
    void (*reset_path)(void* ctx, int32_t entity_id) = nullptr;
    void (*reset_target)(void* ctx, int32_t entity_id) = nullptr;
    void (*override_projectile_speed)(void* ctx, int32_t entity_id, int32_t speed) = nullptr;
    void (*projectile_deflected)(void* ctx, int32_t proj_id, int32_t cause_id) = nullptr;

    // Ability & champion controller hooks
    void (*ability_delivered)(void* ctx, int32_t entity_id) = nullptr;
    void (*use_ability)(void* ctx, int32_t entity_id) = nullptr;
    void (*override_ability_button)(
        void* ctx, int32_t entity_id, int32_t champion_unit_id, int32_t state,
        bool reset_charges, bool is_perform) = nullptr;
    void (*ready_champion_ability)(void* ctx, int32_t entity_id, bool force_cooldown) = nullptr;
    bool (*register_champion_slot)(
        void* ctx, int32_t king_id, bool allow_dynamic_reassignments, int32_t* out_slot_index) = nullptr;
    void (*tick_champion_slot)(void* ctx, int32_t king_id, int32_t slot_index) = nullptr;
    void (*ability_paid_champion_slot)(
        void* ctx, int32_t king_id, int32_t slot_index, int32_t unit_id) = nullptr;

    // Knockback & pushback physics hooks
    void (*put_down_in_air)(void* ctx, int32_t entity_id) = nullptr;
    void (*start_layering)(void* ctx, int32_t entity_id) = nullptr;
    void (*raise_watched_tags)(void* ctx, int32_t entity_id, TagMask tags) = nullptr;
    void (*reset_charge_if_tracking)(void* ctx, int32_t entity_id) = nullptr;
    void (*stop_pushback)(void* ctx, int32_t entity_id) = nullptr;
    void (*push_height)(void* ctx, int32_t entity_id, int32_t height, int32_t floor_height) = nullptr;
    bool (*push_from_instigator)(
        void* ctx, int32_t entity_id, int32_t from_x, int32_t from_y,
        const PushbackFromInstigatorParams& params) = nullptr;
    void (*clear_avoidance_blend)(void* ctx, int32_t entity_id) = nullptr;

    // Buffs, spawns, clone & resetable AoE
    void (*spawn_buff)(
        void* ctx, int32_t target_id, int32_t buff_id, int32_t time_ms,
        int32_t source_id, bool source_as_parent) = nullptr;
    bool (*get_spawn_object)(void* ctx, int32_t entity_id, SpawnObject& out) = nullptr;
    SpawnHostCallbacks (*spawn_host_callbacks)(void* ctx) = nullptr;
    int32_t (*spawn_resetable_aoe)(
        void* ctx, int32_t owner_id, int32_t aoe_id, int32_t offset_x, int32_t offset_y) = nullptr;
    void (*restart_aoe_life)(void* ctx, int32_t aoe_entity_id) = nullptr;
    void (*cut_aoe_life)(void* ctx, int32_t aoe_entity_id, int32_t max_remaining_ms) = nullptr;
    bool (*may_be_cloned)(void* ctx, int32_t owner_id, int32_t cause_id) = nullptr;
    void (*make_clone)(void* ctx, int32_t owner_id, int32_t cause_id, int32_t clone_duration_ms) = nullptr;
    bool (*step_clone_move)(void* ctx, int32_t owner_id, int32_t& elapsed_ms, int32_t duration_ms, TagMask& inst_tags) = nullptr;

    // Spatial / census / resolver / target-lock queries
    int32_t (*collect_census)(
        void* ctx, int32_t asker_id, int32_t filter_id,
        ActionResolverCandidate* out_buf, int32_t max_out) = nullptr;
    int32_t (*collect_cone)(
        void* ctx, int32_t asker_id, int32_t filter_id, const ConeShape& cone,
        ActionResolverCandidate* out_buf, int32_t max_out) = nullptr;
    bool (*request_target_lock)(
        void* ctx, int32_t owner_id, int32_t target_id,
        int32_t channel, int32_t priority, int32_t timeout_ms) = nullptr;

    // Death listener registration
    void (*set_troop_destroyed_listening)(void* ctx, int32_t owner_id, bool listening) = nullptr;

    // Optional observer / trace callbacks (zero overhead when nullptr)
    void (*on_scheduled_hook)(
        void* ctx, int32_t owner_id, int32_t action_id, int32_t delay_ms) = nullptr;
    void (*on_starting)(
        void* ctx, int32_t owner_id, int32_t action_id, int32_t phase, bool queued) = nullptr;
    void (*on_retriggering)(
        void* ctx, int32_t owner_id, int32_t action_id, int32_t phase, bool queued) = nullptr;
    void (*on_started)(
        void* ctx, int32_t owner_id, int32_t action_id, int32_t phase) = nullptr;
    void (*on_finished)(void* ctx, int32_t owner_id, const ActionInstance& inst) = nullptr;
    void (*on_force_stopped)(void* ctx, int32_t owner_id, const ActionInstance& inst) = nullptr;
    void (*on_removed)(void* ctx, int32_t owner_id, const ActionInstance& inst) = nullptr;
    void (*on_dropped)(
        void* ctx, int32_t owner_id, int32_t action_id, int32_t ticks_left) = nullptr;
    void (*on_instigator_checked)(
        void* ctx, int32_t owner_id, int32_t action_id,
        int32_t instigator_id, int32_t chosen_action_id) = nullptr;
    void (*on_filtered_by_team)(
        void* ctx, int32_t owner_id, int32_t action_id,
        int32_t instigator_id, bool same_team, int32_t chosen_action_id) = nullptr;
    void (*on_alive_timer_fired)(
        void* ctx, int32_t owner_id, int32_t fired_action_id) = nullptr;
    void (*on_instigator_gone)(
        void* ctx, int32_t owner_id, int32_t action_id, int32_t scheduled_action_id) = nullptr;
};
static_assert(std::is_trivially_copyable_v<ActionHostOps>, "ActionHostOps must be POD");

// Lightweight environment bundle passed into ActionHolder methods
struct ActionEnv {
    const ActionHostOps* host = nullptr;
    // Innermost active context across all holders in the current battle step (mirrors ActionHolder.ACTIVE)
    int32_t* active_context_id = nullptr;
};

// ============================================================================
// Batch A & Batch B Clean Dispatch Interface (ZERO virtuals, ZERO std::function)
// ============================================================================

enum class ActionDispatchResult : uint8_t {
    UNHANDLED = 0,
    DONE = 1,
    STARTED_INSTANCE = 2,
};

struct ActionBatchBDispatcher {
    void (*on_scheduled)(
        ActionHolder& holder, const ActionEnv& env,
        int32_t action_id, int32_t delay_ms, bool immediate,
        int32_t instigator_id, int32_t context_id) = nullptr;

    ActionDispatchResult (*on_start)(
        ActionHolder& holder, const ActionEnv& env,
        int32_t action_id, int32_t instigator_id, int32_t context_id,
        int32_t cause_x, ActionInstance& out_instance) = nullptr;

    void (*on_start_listed)(
        ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) = nullptr;

    void (*on_update)(
        ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) = nullptr;

    bool (*on_same_run)(const ActionEnv& env, const ActionInstance& inst, int32_t instigator_id) = nullptr;

    void (*on_retrigger)(
        ActionHolder& holder, const ActionEnv& env,
        ActionInstance& inst, int32_t instigator_id) = nullptr;

    void (*on_object_left)(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst, int32_t left_id) = nullptr;
    void (*on_child_spawned)(ActionInstance& inst, int32_t child_id) = nullptr;
    void (*on_reference_stored)(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst, int32_t ref_id) = nullptr;

    void (*on_damage_heard)(
        ActionHolder& holder, const ActionEnv& env,
        ActionInstance& inst, DamageHeard& hit) = nullptr;

    void (*on_attack_ended)(
        ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) = nullptr;

    int32_t (*on_offer_buff)(const ActionInstance& inst, int32_t buff_id) = nullptr;

    void (*on_ability_paid)(
        ActionHolder& holder, const ActionEnv& env,
        ActionInstance& inst, int32_t unit_id) = nullptr;

    void (*on_owner_leaving)(
        ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) = nullptr;

    void (*on_stop)(
        ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) = nullptr;
};
static_assert(std::is_trivially_copyable_v<ActionBatchBDispatcher>, "ActionBatchBDispatcher must be POD");

// Batch B registration hook (W2-M9 calls this once to plug in all 55 specialized actions)
void set_batch_b_dispatcher(const ActionBatchBDispatcher* dispatcher) noexcept;
const ActionBatchBDispatcher* get_batch_b_dispatcher() noexcept;

// Batch A dispatch entry points (implemented in src/actions_batch_a.cpp)
void dispatch_action_scheduled_batch_a(
    ActionHolder& holder, const ActionEnv& env,
    int32_t action_id, int32_t delay_ms, bool immediate,
    int32_t instigator_id, int32_t context_id) noexcept;

ActionDispatchResult dispatch_action_start_batch_a(
    ActionHolder& holder, const ActionEnv& env,
    int32_t action_id, int32_t instigator_id, int32_t context_id,
    int32_t cause_x, ActionInstance& out_instance) noexcept;

void dispatch_action_update_batch_a(
    ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept;

void dispatch_action_retrigger_batch_a(
    ActionHolder& holder, const ActionEnv& env,
    ActionInstance& inst, int32_t instigator_id) noexcept;

void dispatch_action_object_left_batch_a(ActionInstance& inst, int32_t left_id) noexcept;
void dispatch_action_child_spawned_batch_a(ActionInstance& inst, int32_t child_id) noexcept;
void dispatch_action_ability_paid_batch_a(
    ActionHolder& holder, const ActionEnv& env, ActionInstance& inst, int32_t unit_id) noexcept;
void dispatch_action_stop_batch_a(
    ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept;

// Knockback arc helper exposed for unit-testing exact crforge arithmetic (KnockbackRun.java)
int32_t knockback_arc_height(
    int32_t duration_ms, int32_t top_height, int32_t counter_ms, int32_t previous_height) noexcept;

// ============================================================================
// ActionHolder (Zero-Allocation POD — Exact 5-Pass Client-17 Action Runtime)
// Ported from ActionHolder.java & EntityActions.java @ c82e2d0f
//
// 5-Pass Client-17 Tick Order (EntityHolder.java):
//   Pass 1: pending_pass(env, ACTION_PHASE_POST_TICK_INIT)       [before component visits]
//   Pass 2: run_pass(env, tick)                                  [after component visits]
//   Pass 3: pending_pass(env, ACTION_PHASE_POST_COMPONENT_TICK)  [after run_pass]
//   Pass 4: pending_pass(env, ACTION_PHASE_POST_GAME_OBJECT_TICK)[after postHooks; Client-17 repeats with damage/heal drain]
//   Pass 5: end_of_tick()                                        [Client-17: runs BEFORE closing cleanup so newly admitted entities keep full delay]
// ============================================================================

struct ActionHolder {
    static constexpr int32_t MAX_HOLDER_PENDING = 32;
    static constexpr int32_t MAX_HOLDER_RUNNING = 24;

    int32_t owner_entity_id = INVALID_ENTITY_ID;
    int16_t pending_count = 0;
    int16_t running_count = 0;
    int32_t pass_phase = ACTION_PHASE_ANY;
    int32_t starting_cause_x = 0;
    int32_t current_context_id = INVALID_CONTEXT_ID;
    int32_t last_tick = -1;

    int16_t pending_idx[MAX_HOLDER_PENDING] = {};
    int16_t running_idx[MAX_HOLDER_RUNNING] = {};

    PendingActionEntry& pending_at(ActionStoragePool& sp, int32_t i) noexcept {
        return sp.pending[pending_idx[i]];
    }
    const PendingActionEntry& pending_at(const ActionStoragePool& sp, int32_t i) const noexcept {
        return sp.pending[pending_idx[i]];
    }
    ActionInstance& running_at(ActionStoragePool& sp, int32_t i) noexcept {
        return sp.running[running_idx[i]];
    }
    const ActionInstance& running_at(const ActionStoragePool& sp, int32_t i) const noexcept {
        return sp.running[running_idx[i]];
    }

    void init(int32_t owner_id = INVALID_ENTITY_ID) noexcept {
        owner_entity_id = owner_id;
        pending_count = 0;
        running_count = 0;
        pass_phase = ACTION_PHASE_ANY;
        starting_cause_x = 0;
        current_context_id = INVALID_CONTEXT_ID;
        last_tick = -1;
    }

    // Releases all storage & context references held by pending and running entries and clears lists.
    void clear(ActionStoragePool* sp, ActionContextPool* pool = nullptr) noexcept;

    // Scheduling & starting (exact crforge ActionHolder semantics)
    void schedule(
        const ActionEnv& env,
        int32_t action_id,
        int32_t delay_ms = ACTION_OWN_DELAY,
        bool immediate = false,
        int32_t instigator_id = INVALID_ENTITY_ID,
        int32_t context_id = INVALID_CONTEXT_ID) noexcept;

    void start(
        const ActionEnv& env,
        int32_t action_id,
        int32_t instigator_id = INVALID_ENTITY_ID,
        int32_t context_id = INVALID_CONTEXT_ID) noexcept;

    // Lists a pre-built run carrying its row's tags, with no start of its own.
    bool list(const ActionEnv& env, const ActionInstance& instance) noexcept;

    // The 5 tick passes (Client-17)
    void pending_pass(const ActionEnv& env, int32_t phase) noexcept;
    void run_pass(const ActionEnv& env, int32_t tick) noexcept;
    void end_of_tick(ActionStoragePool& sp) noexcept;

    // Entity & battle notices
    void damage_heard(const ActionEnv& env, DamageHeard& hit) noexcept;
    void attack_ended(const ActionEnv& env) noexcept;
    void child_spawned(ActionStoragePool& sp, int32_t child_id) noexcept;
    void reference_stored(const ActionEnv& env, int32_t reference_id) noexcept;
    void object_left(const ActionEnv& env, int32_t left_id) noexcept;
    int32_t offer_buff(const ActionStoragePool& sp, int32_t buff_id) const noexcept;
    void ability_paid(const ActionEnv& env, int32_t unit_id) noexcept;
    void leaving(const ActionEnv& env) noexcept;
    void released(const ActionEnv& env) noexcept;
    void instigator_left(const ActionEnv& env, int32_t left_entity_id) noexcept;

    // Listener hooks for CardDeployListener / RunOnCardDeploy / RunActionOnTroopDestroyed
    void hear_card_deploy(
        const ActionEnv& env,
        int32_t owner_side,
        int32_t played_side,
        int32_t deployed_card_id,
        int32_t played_card_id,
        int32_t deployed_cost) noexcept;

    void hear_troop_destroyed(
        const ActionEnv& env,
        int32_t destroyed_id,
        int32_t destroyed_side) noexcept;

    // Folded TagMask of every listed running instance (finished ones included)
    TagMask tags(const ActionStoragePool& sp) const noexcept {
        TagMask acc{};
        for (int32_t i = 0; i < running_count; ++i) {
            acc = acc | sp.running[running_idx[i]].tags;
        }
        return acc;
    }

    constexpr bool in_own_pending_pass() const noexcept {
        return pass_phase != ACTION_PHASE_ANY;
    }

private:
    void start_internal(
        const ActionEnv& env,
        int32_t action_id,
        int32_t instigator_id,
        bool queued,
        int32_t context_id,
        int32_t cause_x) noexcept;

    bool is_in_pending_pass(const ActionEnv& env) const noexcept;
};
static_assert(std::is_trivially_copyable_v<ActionHolder>, "ActionHolder must be trivially copyable POD");

// ============================================================================
// Standalone Client-17 5-Pass Driver Helper (for tests & lightweight harnesses)
// Mirrors EntityHolder.tick() action pass ordering with actionCountdownBeforeCleanup = true
// ============================================================================
struct Client17TickCallbacks {
    void* ctx = nullptr;
    void (*component_passes)(void* ctx, int32_t tick) = nullptr;
    void (*post_hooks)(void* ctx, int32_t tick) = nullptr;
    void (*after_post_hooks)(void* ctx) = nullptr;
    bool (*repeat_after_post_hooks)(void* ctx) = nullptr;
    void (*post_pass)(void* ctx, int32_t tick) = nullptr;
    void (*closing_cleanup)(void* ctx) = nullptr;
    void (*set_in_pending_pass)(void* ctx, bool active) = nullptr;
};

void run_client17_action_tick(
    ActionHolder* const* snapshot_holders,
    int32_t snapshot_count,
    ActionHolder* const* live_holders,
    int32_t live_count,
    const ActionEnv& env,
    int32_t tick,
    const Client17TickCallbacks& cb) noexcept;

// ============================================================================
// Pure ActionField Lookup Helpers (Zero-Allocation)
// ============================================================================

inline constexpr uint32_t action_field_hash(std::string_view name) noexcept {
    return static_cast<uint32_t>(fnv1a_32(name));
}

// Parses a tag mask from either AFT_TAG_MASK or comma-separated AFT_STRING field.
TagMask action_field_tag_mask(
    const GameTables& tables, int32_t action_id, uint32_t key_hash) noexcept;

// Resolves a single string field as an FNV-1a key (returns 0 if absent or empty).
int32_t action_field_context_key(
    const GameTables& tables, int32_t action_id, uint32_t key_hash, bool hash_empty = false) noexcept;

} // namespace crsim
