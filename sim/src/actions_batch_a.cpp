// Ported from crforge core/src/main/java/org/crforge/core/battle/action/{ActionHolder,ActionInstance,ActionContext,InertAction,ConeShape,Group,Interval,WithDuration,Select,Filter,WaitToActivate,FlipFlop,FilterByEnemy,RunActionAtHealth,AliveTimer,TimerQuest,SoulDrain,SetVariable,BlackboardSetInt,WriteInstigatorInfoToContext,ContextToVariable,WriteResolverResultToContext,RunOnResolvedObjects,RunOnInstigator,CardDeployListener,RunOnMatchingUnitsInGroup,RunIfUnitGroupContains,RunActionOnShooter,RunIfGameObjectExists,RunActionOnTroopDestroyed,RunOnAttached,RunIfInstigatorMatches,RunActionOnInstigatorDeath,RunActionOnObjectsInContext,ClaimLocksOnResolvedObjects,RunOnCardDeploy,SetAttackSequenceIndex,ChangeGameObjectData,TakeDamage,DealDamage,Kill,SetCharacterLevel,Heal,Hide,Knockback,ResetPath,SetShield,DoPushbackFromInstigator,SetInstantHit,ResetTarget,OverrideProjectileSpeed,SpawnBuff,Clone,SpawnResetableAreaEffect,AbilityDelivered,UseAbility,OverrideAbilityButtonState,ReadyChampionAbility,ChampionAbility,ProjectileDeflected,PlayAnimationIfHasTarget}.java,
// battle/EntityHolder.java,
// battle/spawn/{SpawnCharacters,SpawnProjectile,SpawnAreaEffect}.java,
// battle/unit/{KnockbackRun,PushbackFromInstigatorRun,ResetableAreaEffectRun,ChampionController}.java
// @ c82e2d0f (https://github.com/voonhous/crforge)

#include "crsim/actions_runtime.hpp"

#include <algorithm>
#include <cstring>

namespace crsim {

// ============================================================================
// Batch B Dispatcher Registry (W2-M9 plugs in without modifying runtime header)
// ============================================================================
namespace {

const ActionBatchBDispatcher* g_batch_b_dispatcher = nullptr;

// Precomputed FNV-1a field key hashes (zero runtime string hashing)
constexpr uint32_t H_CONTEXT_MODE                       = action_field_hash("ContextMode");
constexpr uint32_t H_INTERVAL                           = action_field_hash("Interval");
constexpr uint32_t H_START_COUNTER_AT                   = action_field_hash("StartCounterAt");
constexpr uint32_t H_MAX_REPETITIONS                    = action_field_hash("MaxRepetitions");
constexpr uint32_t H_ACTION_TO_EXECUTE                  = action_field_hash("ActionToExecute");
constexpr uint32_t H_PAUSE_TAG                          = action_field_hash("PauseTag");
constexpr uint32_t H_AFFECTED_BY_HIT_SPEED              = action_field_hash("AffectedByHitSpeed");
constexpr uint32_t H_AFFECTED_BY_SPAWN_SPEED            = action_field_hash("AffectedBySpawnSpeed");
constexpr uint32_t H_ACTION_DURATION                    = action_field_hash("ActionDuration");
constexpr uint32_t H_RESET_TIMER_IF_SINGLETON           = action_field_hash("ResetTimerIfSingleton");
constexpr uint32_t H_CONDITION                          = action_field_hash("Condition");
constexpr uint32_t H_PER_ACTION_CONDITIONS              = action_field_hash("PerActionConditions");
constexpr uint32_t H_PASS_OPTIONAL_ACTION_DELAY         = action_field_hash("PassOptionalActionDelay");
constexpr uint32_t H_ON_TRUE_ACTION                     = action_field_hash("OnTrueAction");
constexpr uint32_t H_ON_FALSE_ACTION                    = action_field_hash("OnFalseAction");
constexpr uint32_t H_ON_ACTIVATE_ACTION                 = action_field_hash("OnActivateAction");
constexpr uint32_t H_ACTIVATION_TIME                    = action_field_hash("ActivationTime");
constexpr uint32_t H_DEACTIVATION_TIME                  = action_field_hash("DeactivationTime");
constexpr uint32_t H_ON_ACTIVATED_ACTION                = action_field_hash("OnActivatedAction");
constexpr uint32_t H_ON_DEACTIVATED_ACTION              = action_field_hash("OnDeactivatedAction");
constexpr uint32_t H_IS_SAME_TEAM_ACTION                = action_field_hash("IsSameTeamAction");
constexpr uint32_t H_IS_ENEMY_ACTION                    = action_field_hash("IsEnemyAction");
constexpr uint32_t H_HEALTH_PERCENTAGES                 = action_field_hash("HealthPercentages");
constexpr uint32_t H_ACTIONS                            = action_field_hash("Actions");
constexpr uint32_t H_ALIVE_TIME_LIST                    = action_field_hash("AliveTimeList");
constexpr uint32_t H_ALLOW_REPEAT_ACTION                = action_field_hash("AllowRepeatAction");
constexpr uint32_t H_INTERVALS                          = action_field_hash("Intervals");
constexpr uint32_t H_INTERVAL_START_AT                  = action_field_hash("IntervalStartAt");
constexpr uint32_t H_START_TIMER_DELAY                  = action_field_hash("StartTimerDelay");
constexpr uint32_t H_MAX_RESETS                         = action_field_hash("MaxResets");
constexpr uint32_t H_UPGRADE_BAR_IF_TRUE                = action_field_hash("UpgradeBarIfTrue");
constexpr uint32_t H_AMOUNT_TO_INCREASE_UPGRADE_BAR     = action_field_hash("AmountToIncreaseOnUpgradeBarList");
constexpr uint32_t H_ON_INTERVAL_REACHED_ACTION         = action_field_hash("OnIntervalReachedAction");
constexpr uint32_t H_CONSTANT_FLIGHT_DURATION           = action_field_hash("ConstantFlightDuration");
constexpr uint32_t H_ACTION_ON_TARGET_REACHED           = action_field_hash("ActionOnTargetReached");
constexpr uint32_t H_VARIABLE                           = action_field_hash("Variable");
constexpr uint32_t H_VALUE                              = action_field_hash("Value");
constexpr uint32_t H_KEY                                = action_field_hash("Key");
constexpr uint32_t H_USE_SCRATCH                        = action_field_hash("UseScratch");
constexpr uint32_t H_USE_SCRATCH_BLACKBOARD             = action_field_hash("UseScratchBlackboard");
constexpr uint32_t H_HITPOINTS_KEY                      = action_field_hash("HitpointsKey");
constexpr uint32_t H_SHIELD_HITPOINTS_KEY               = action_field_hash("ShieldHitpointsKey");
constexpr uint32_t H_HITPOINTS_LEVEL_INDEX              = action_field_hash("HitpointsLevelIndex");
constexpr uint32_t H_BLACKBOARD_KEY                     = action_field_hash("BlackboardKey");
constexpr uint32_t H_OUTPUT_VARIABLE                    = action_field_hash("OutputVariable");
constexpr uint32_t H_DEFAULT_VALUE                      = action_field_hash("DefaultValue");
constexpr uint32_t H_RESOLVER                           = action_field_hash("Resolver");
constexpr uint32_t H_RESULT_NAME                        = action_field_hash("ResultName");
constexpr uint32_t H_RESULT_KEY                         = action_field_hash("ResultKey");
constexpr uint32_t H_AMOUNT                             = action_field_hash("Amount");
constexpr uint32_t H_ACTION                             = action_field_hash("Action");
constexpr uint32_t H_ACTION_IF_NO_OBJECTS_FOUND         = action_field_hash("ActionToRunOnSelfIfNoObjectsFound");
constexpr uint32_t H_RUN_ACTIONS_ON_SELF                = action_field_hash("RunActionsOnSelf");
constexpr uint32_t H_APPEND                             = action_field_hash("Append");
constexpr uint32_t H_LOCK_PRIORITY                      = action_field_hash("LockPriority");
constexpr uint32_t H_LOCK_DURATION_EXPRESSION           = action_field_hash("LockDurationExpression");
constexpr uint32_t H_OBJECT_FILTER                      = action_field_hash("ObjectFilter");
constexpr uint32_t H_GAME_OBJECT_FILTER                 = action_field_hash("GameObjectFilter");
constexpr uint32_t H_TROOP_FILTER                       = action_field_hash("TroopFilter");
constexpr uint32_t H_ACTION_TO_RUN                      = action_field_hash("ActionToRun");
constexpr uint32_t H_ACTION_IF_NO_MATCH                 = action_field_hash("ActionIfNoMatch");
constexpr uint32_t H_ACTION_TO_RUN_IF_NO_MATCH          = action_field_hash("ActionToRunIfNoMatch");
constexpr uint32_t H_MATCH_NAME                         = action_field_hash("MatchName");
constexpr uint32_t H_EXCLUDE_NAME                       = action_field_hash("ExcludeName");
constexpr uint32_t H_NUM_MATCHES_NEEDED                 = action_field_hash("NumMatchesNeeded");
constexpr uint32_t H_MATCH_ONLY_OWN_SPAWNED_TROOPS      = action_field_hash("MatchOnlyOwnSpawnedTroops");
constexpr uint32_t H_MATCH_ONLY_SAME_OWNER_INDEX        = action_field_hash("MatchOnlyFromSameOwnerIndex");
constexpr uint32_t H_CARD_GROUP                         = action_field_hash("CardGroup");
constexpr uint32_t H_EVALUATE_DEPLOYED_CARD             = action_field_hash("EvaluateDeployedCard");
constexpr uint32_t H_ELIXIR_COST                        = action_field_hash("ElixirCost");
constexpr uint32_t H_ACTION_TO_RUN_ON_ACCEPTED_CARD     = action_field_hash("ActionToRunOnAcceptedCard");
constexpr uint32_t H_ATTACK_INDEX                       = action_field_hash("AttackIndex");
constexpr uint32_t H_SET_EVEN_IF_COMBAT_DISABLED        = action_field_hash("SetEvenIfCombatDisabled");
constexpr uint32_t H_RESET_REAL_HIT_STARTED             = action_field_hash("ResetRealHitStarted");
constexpr uint32_t H_NEW_CHARACTER_DATA                 = action_field_hash("NewCharacterData");
constexpr uint32_t H_NEW_PROJECTILE_DATA                = action_field_hash("NewProjectileData");
constexpr uint32_t H_RESET_TARGET                       = action_field_hash("ResetTarget");
constexpr uint32_t H_DAMAGE                             = action_field_hash("Damage");
constexpr uint32_t H_ADDED_DAMAGE                       = action_field_hash("AddedDamage");
constexpr uint32_t H_BASE_DAMAGE_AMOUNT                 = action_field_hash("BaseDamageAmount");
constexpr uint32_t H_BASE_DAMAGE_TYPE                   = action_field_hash("BaseDamageType");
constexpr uint32_t H_ON_KILL_ACTION                     = action_field_hash("OnKillAction");
constexpr uint32_t H_EXECUTE_ON_PARENT                  = action_field_hash("ExecuteOnParent");
constexpr uint32_t H_RELATIVE_LEVEL_ADJ_EXPR            = action_field_hash("RelativeLevelAdjustmentExpression");
constexpr uint32_t H_RELATIVE_LEVEL_ADJ                 = action_field_hash("RelativeLevelAdjustment");
constexpr uint32_t H_ABSOLUTE_LEVEL_TO_SET              = action_field_hash("AbsoluteLevelToSet");
constexpr uint32_t H_BASE_VALUE                         = action_field_hash("BaseValue");
constexpr uint32_t H_HEAL_DATA                          = action_field_hash("HealData");
constexpr uint32_t H_MAX_OVER_HEAL_PERCENT              = action_field_hash("MaxOverHealPercent");
constexpr uint32_t H_DURATION                           = action_field_hash("Duration");
constexpr uint32_t H_STOP_WHEN_HIDER_DIES               = action_field_hash("StopWhenHiderDies");
constexpr uint32_t H_HEIGHT                             = action_field_hash("Height");
constexpr uint32_t H_ACTION_ON_LANDING                  = action_field_hash("ActionOnLanding");
constexpr uint32_t H_PASS_INSTIGATOR_TO_LANDING         = action_field_hash("PassInstigatorToLandingAction");
constexpr uint32_t H_SHIELD_PERCENT                     = action_field_hash("ShieldPercent");
constexpr uint32_t H_PUSHBACK_DELAY                     = action_field_hash("PushbackDelay");
constexpr uint32_t H_PUSHBACK_STRENGTH                  = action_field_hash("PushbackStrength");
constexpr uint32_t H_PUSH_RADIUS_DIR_OFFSET             = action_field_hash("PushRadiusDirectionalOffset");
constexpr uint32_t H_GAME_TAGS_TO_DISALLOW_PUSH         = action_field_hash("GameTagsToDisallowPush");
constexpr uint32_t H_FORCED_PUSHBACK                    = action_field_hash("ForcedPushback");
constexpr uint32_t H_ATTACK_PUSHBACK                    = action_field_hash("AttackPushback");
constexpr uint32_t H_DISTANCE_PROPORTIONAL_PUSH         = action_field_hash("DistanceProportinalPush");
constexpr uint32_t H_RESET_PUSHBACK_IF_STRONGER         = action_field_hash("ResetPushbackIfStronger");
constexpr uint32_t H_PUSHBACK_INVISIBLE                 = action_field_hash("PushbackInvisible");
constexpr uint32_t H_RESET_AVOIDANCE_ON_TARGET          = action_field_hash("ResetAvoidanceOnTarget");
constexpr uint32_t H_SUCCESS_ACTION_ON_INSTIGATOR       = action_field_hash("SuccessActionOnInstigator");
constexpr uint32_t H_FAILURE_ACTION_ON_INSTIGATOR       = action_field_hash("FailureActionOnInstigator");
constexpr uint32_t H_SUCCESS_ACTION                     = action_field_hash("SuccessAction");
constexpr uint32_t H_SPEED_OVERRIDE                     = action_field_hash("SpeedOverride");
constexpr uint32_t H_SPAWN_TYPE                         = action_field_hash("SpawnType");
constexpr uint32_t H_SPAWN_DATA                         = action_field_hash("SpawnData");
constexpr uint32_t H_SPAWN_TIME                         = action_field_hash("SpawnTime");
constexpr uint32_t H_PARENT_GO_AS_SOURCE                = action_field_hash("ParentGOAsSource");
constexpr uint32_t H_INSTIGATOR_AS_BUFF_CTRL            = action_field_hash("InstigatorAsBuffController");
constexpr uint32_t H_OFFSET_X                           = action_field_hash("OffsetX");
constexpr uint32_t H_OFFSET_Y                           = action_field_hash("OffsetY");
constexpr uint32_t H_X_POS_EXPR                         = action_field_hash("XPositionExpression");
constexpr uint32_t H_Y_POS_EXPR                         = action_field_hash("YPositionExpression");
constexpr uint32_t H_ACTION_TO_RUN_ON_SPAWNED           = action_field_hash("ActionToRunOnSpawned");
constexpr uint32_t H_SHARE_CONTEXT                      = action_field_hash("ShareContext");
constexpr uint32_t H_START_POS_Z_OFFSET                 = action_field_hash("StartPositionZOffset");
constexpr uint32_t H_TARGET_EXPR_X                      = action_field_hash("TargetExprX");
constexpr uint32_t H_TARGET_EXPR_Y                      = action_field_hash("TargetExprY");
constexpr uint32_t H_TARGET_FROM_CONTEXT_NAME           = action_field_hash("TargetFromContextName");
constexpr uint32_t H_PROJECTILE_START_OFFSET            = action_field_hash("ProjectileStartOffset");
constexpr uint32_t H_COUNT                              = action_field_hash("Count");
constexpr uint32_t H_SPAWN_RADIUS                       = action_field_hash("SpawnRadius");
constexpr uint32_t H_DEPLOY_TIME                        = action_field_hash("DeployTime");
constexpr uint32_t H_SPAWN_LEVEL_INDEX                  = action_field_hash("SpawnLevelIndex");
constexpr uint32_t H_USE_DEPLOY                         = action_field_hash("UseDeploy");
constexpr uint32_t H_IS_ENEMY                           = action_field_hash("IsEnemy");
constexpr uint32_t H_IS_DEATH_SPAWN                     = action_field_hash("IsDeathSpawn");
constexpr uint32_t H_IS_SPAWN_CONST_PRIO                = action_field_hash("IsSpawnConstPriority");
constexpr uint32_t H_SPAWN_PUSHBACK                     = action_field_hash("SpawnPushback");
constexpr uint32_t H_IGNORE_EFFECTS                     = action_field_hash("IgnoreEffects");
constexpr uint32_t H_USE_MORPH                          = action_field_hash("UseMorph");
constexpr uint32_t H_ADD_TO_SOURCE_GROUP                = action_field_hash("AddToSourceGroup");
constexpr uint32_t H_SPAWN_AS_CLONE                     = action_field_hash("SpawnAsClone");
constexpr uint32_t H_INHERIT_PRESTIGE                   = action_field_hash("InheritPrestigeFromParent");
constexpr uint32_t H_VALIDATE_PLACEMENT_BUILDING        = action_field_hash("ValidatePlacementAsBuilding");
constexpr uint32_t H_ABSOLUTE_X                         = action_field_hash("AbsoluteX");
constexpr uint32_t H_ABSOLUTE_Y                         = action_field_hash("AbsoluteY");
constexpr uint32_t H_RELATIVE_X                         = action_field_hash("RelativeX");
constexpr uint32_t H_RELATIVE_Y                         = action_field_hash("RelativeY");
constexpr uint32_t H_MIRRORED_X                         = action_field_hash("MirroredX");
constexpr uint32_t H_MIRRORED_Y                         = action_field_hash("MirroredY");
constexpr uint32_t H_AEO                                = action_field_hash("Aeo");
constexpr uint32_t H_STAY_ALIVE_AFTER_PARENT_DIES       = action_field_hash("StayAliveAfterParentDiesDuration");
constexpr uint32_t H_ON_CLONED_ACTION                   = action_field_hash("OnClonedAction");
constexpr uint32_t H_CLONE_DURATION                     = action_field_hash("CloneDuration");
constexpr uint32_t H_CHAMPION_CHARACTER_DATA            = action_field_hash("ChampionCharacterData");
constexpr uint32_t H_STATE_TO_SET                       = action_field_hash("StateToSet");
constexpr uint32_t H_RESET_CHARGES                      = action_field_hash("ResetCharges");
constexpr uint32_t H_PERSISTENT                         = action_field_hash("Persistent");
constexpr uint32_t H_FORCE_COOLDOWN                     = action_field_hash("ForceCooldown");
constexpr uint32_t H_ALLOW_DYNAMIC_REASSIGNMENTS        = action_field_hash("AllowDynamicReassignments");

// Resolver strategy string hashes (RunOnResolvedObjects.java / SetIndicatorOnTarget.java)
constexpr uint32_t H_STRAT_CLOSEST_TARGET               = action_field_hash("RESOLVER_STRATEGY_CLOSEST_TARGET");
constexpr uint32_t H_STRAT_HIGHEST_CURR_HP              = action_field_hash("RESOLVER_STRATEGY_HIGHEST_CURR_HP");
constexpr uint32_t H_STRAT_FURTHEST_TARGET              = action_field_hash("RESOLVER_STRATEGY_FURTHEST_TARGET");
constexpr uint32_t H_STRAT_LOWEST_MAX_HP                = action_field_hash("RESOLVER_STRATEGY_LOWEST_MAX_HP");

// Helper: fetch ActionRow safely
inline const ActionRow* get_action_row(const ActionEnv& env, int32_t action_id) noexcept {
    if (env.host == nullptr || env.host->tables == nullptr) {
        return nullptr;
    }
    const auto& acts = env.host->tables->actions;
    if (action_id < 0 || static_cast<size_t>(action_id) >= acts.size()) {
        return nullptr;
    }
    return &acts[static_cast<size_t>(action_id)];
}

inline int32_t eval_expr_safe(
    const ActionEnv& env, int32_t owner_id, int32_t expr_id, int32_t context_id, int32_t fallback = 0) noexcept {
    if (expr_id == INVALID_ROW_INDEX || env.host == nullptr) {
        return fallback;
    }
    if (env.host->eval_expr != nullptr) {
        return env.host->eval_expr(env.host->ctx, owner_id, expr_id, context_id);
    }
    if (env.host->tables != nullptr
        && expr_id >= 0
        && static_cast<size_t>(expr_id) < env.host->tables->expressions.size()) {
        const ExpressionSlot& slot = env.host->tables->expressions[static_cast<size_t>(expr_id)];
        if (slot.is_const) {
            return slot.const_value;
        }
    }
    return fallback;
}

inline int32_t eval_field_expr(
    const ActionEnv& env,
    const GameTables& tables,
    int32_t owner_id,
    int32_t action_id,
    uint32_t key_hash,
    int32_t context_id,
    int32_t fallback = 0) noexcept {
    const ActionField* f = tables.find_action_field(action_id, key_hash);
    if (f == nullptr) {
        return fallback;
    }
    if (f->type == AFT_EXPR) {
        return eval_expr_safe(env, owner_id, f->val_a, context_id, fallback);
    }
    if (f->type == AFT_INT || f->type == AFT_BOOL) {
        return f->val_a;
    }
    return fallback;
}

inline int32_t compute_cause_x(const ActionEnv& env, int32_t instigator_id) noexcept {
    if (instigator_id == INVALID_ENTITY_ID || env.host == nullptr || env.host->entity_x == nullptr) {
        return 0;
    }
    return env.host->entity_x(env.host->ctx, instigator_id);
}

inline void retain_ctx(const ActionEnv& env, int32_t context_id) noexcept {
    if (context_id != INVALID_CONTEXT_ID && env.host != nullptr && env.host->context_pool != nullptr) {
        env.host->context_pool->retain(context_id);
    }
}

inline void release_ctx(const ActionEnv& env, int32_t context_id) noexcept {
    if (context_id != INVALID_CONTEXT_ID && env.host != nullptr && env.host->context_pool != nullptr) {
        env.host->context_pool->release(context_id);
    }
}

inline DeployUnitInfo unit_row_to_deploy_info(const UnitRow& u, int32_t unit_id) noexcept {
    DeployUnitInfo info{};
    info.unit_id = unit_id;
    info.collision_radius = u.collision_radius;
    info.tile_size_override = u.tile_size_override;
    info.spawn_radius = u.spawn_radius;
    info.spawn_angle_shift = u.spawn_angle_shift;
    info.deploy_time_ms = u.deploy_time_ms;
    info.flying_height = u.flying_height;
    info.spawn_pathfind_speed = u.spawn_pathfind_speed;
    info.no_deploy_size_w = u.no_deploy_size_w;
    info.no_deploy_size_h = u.no_deploy_size_h;
    info.building = u.building != 0;
    info.summoner_tower = u.summoner_tower != 0;
    info.king = u.king != 0;
    info.champion = u.champion != 0;
    return info;
}

inline int32_t divide_by_100_magic(int32_t x, int32_t magic) noexcept {
    const int64_t product = static_cast<int64_t>(x) * static_cast<int64_t>(magic);
    return static_cast<int32_t>((product >> 37) + static_cast<int64_t>(static_cast<uint64_t>(product) >> 63));
}

// Helper: checks if a unit global_id or string name is listed in an ActionField (AFT_STRING_LIST / AFT_UNIT_LIST / AFT_STRING)
inline bool field_list_contains_unit(
    const GameTables& tables,
    const ActionField* f,
    int32_t candidate_global_id,
    StringId candidate_row_name_sid) noexcept {
    if (f == nullptr) {
        return false;
    }
    if (f->type == AFT_UNIT_LIST) {
        const int32_t* uids = tables.ids_ptr(Slice{f->val_a, f->val_b});
        for (int32_t i = 0; i < f->val_b; ++i) {
            const int32_t uid = uids[i];
            if (uid >= 0 && static_cast<size_t>(uid) < tables.units.size()) {
                if (tables.units[static_cast<size_t>(uid)].global_id == candidate_global_id) {
                    return true;
                }
            }
        }
        return false;
    }
    if (f->type == AFT_STRING_LIST) {
        const int32_t* sids = tables.ids_ptr(Slice{f->val_a, f->val_b});
        for (int32_t i = 0; i < f->val_b; ++i) {
            const StringId sid = sids[i];
            if (candidate_row_name_sid != INVALID_STRING_ID && sid == candidate_row_name_sid) {
                return true;
            }
            const int32_t uid = tables.find_unit_by_name(tables.str(sid));
            if (uid != INVALID_ROW_INDEX
                && tables.units[static_cast<size_t>(uid)].global_id == candidate_global_id) {
                return true;
            }
        }
        return false;
    }
    if (f->type == AFT_STRING) {
        const StringId sid = f->val_a;
        if (candidate_row_name_sid != INVALID_STRING_ID && sid == candidate_row_name_sid) {
            return true;
        }
        const int32_t uid = tables.find_unit_by_name(tables.str(sid));
        if (uid != INVALID_ROW_INDEX
            && tables.units[static_cast<size_t>(uid)].global_id == candidate_global_id) {
            return true;
        }
    }
    return false;
}

// Helper: collect candidates for a TargetResolverRow (Global / Circle / Cone)
inline int32_t collect_resolver_candidates(
    const ActionEnv& env,
    const GameTables& tables,
    int32_t owner_id,
    const TargetResolverRow& resolver,
    ActionResolverCandidate* out_buf,
    int32_t max_out) noexcept {
    if (resolver.filter_id == INVALID_ROW_INDEX || resolver.shape_id == INVALID_ROW_INDEX) {
        return 0;
    }
    if (resolver.shape_id < 0 || static_cast<size_t>(resolver.shape_id) >= tables.shapes.size()) {
        return 0;
    }
    const ShapeRow& shape = tables.shapes[static_cast<size_t>(resolver.shape_id)];
    if (shape.shape_class == SHAPE_GLOBAL) {
        if (env.host->collect_census == nullptr) {
            return 0;
        }
        return env.host->collect_census(env.host->ctx, owner_id, resolver.filter_id, out_buf, max_out);
    }
    if (shape.shape_class == SHAPE_CONE || shape.shape_class == SHAPE_CIRCLE) {
        if (env.host->collect_cone == nullptr) {
            return 0;
        }
        const ConeShape cone = ConeShape::from_shape_row(shape);
        return env.host->collect_cone(env.host->ctx, owner_id, resolver.filter_id, cone, out_buf, max_out);
    }
    return 0;
}

} // namespace

// ============================================================================
// Batch B Registration
// ============================================================================

void set_batch_b_dispatcher(const ActionBatchBDispatcher* dispatcher) noexcept {
    g_batch_b_dispatcher = dispatcher;
}

const ActionBatchBDispatcher* get_batch_b_dispatcher() noexcept {
    return g_batch_b_dispatcher;
}

// ============================================================================
// Champion Button State Name Resolver (ChampionController.java @ c82e2d0f)
// ============================================================================

namespace champion_button_state {

int32_t from_name(std::string_view name) noexcept {
    static constexpr const char* kNames[15] = {
        "ChampionUnknown",
        "ChampionAbsent",
        "Ready",
        "ChampionDeploying",
        "LimitedAvailability",
        "ERR_START",
        "AllChargesConsumed",
        "ChampionPending",
        "OnCooldown",
        "NotEnoughElixir",
        "ChampionCasting",
        "Disabled",
        "TemporarilyUnavailable",
        "NoYetAvailable",
        "ERR_MAX",
    };
    for (int32_t i = 0; i < 15; ++i) {
        if (name == kNames[i]) {
            return i;
        }
    }
    return UNKNOWN;
}

} // namespace champion_button_state

// ============================================================================
// Pure ActionField Helpers
// ============================================================================

TagMask action_field_tag_mask(
    const GameTables& tables, int32_t action_id, uint32_t key_hash) noexcept {
    const ActionField* f = tables.find_action_field(action_id, key_hash);
    if (f == nullptr) {
        return {};
    }
    if (f->type == AFT_TAG_MASK) {
        TagMask m{};
        m.lo = f->aux64;
        m.hi = static_cast<uint64_t>(static_cast<uint32_t>(f->val_a));
        return m;
    }
    if (f->type == AFT_STRING) {
        const std::string_view text = tables.str(f->val_a);
        TagMask m{};
        size_t pos = 0;
        while (pos < text.size()) {
            size_t comma = text.find(',', pos);
            if (comma == std::string_view::npos) {
                comma = text.size();
            }
            std::string_view token = text.substr(pos, comma - pos);
            while (!token.empty() && (token.front() == ' ' || token.front() == '\t')) {
                token.remove_prefix(1);
            }
            while (!token.empty() && (token.back() == ' ' || token.back() == '\t')) {
                token.remove_suffix(1);
            }
            if (!token.empty()) {
                for (const GameTagRow& tag : tables.game_tags) {
                    if (tables.str(tag.name) == token) {
                        m.set(tag.row_index);
                        break;
                    }
                }
            }
            pos = comma + 1;
        }
        return m;
    }
    return {};
}

int32_t action_field_context_key(
    const GameTables& tables, int32_t action_id, uint32_t key_hash, bool hash_empty) noexcept {
    const ActionField* f = tables.find_action_field(action_id, key_hash);
    if (f == nullptr) {
        return hash_empty ? fnv1a_32("") : ACTION_NO_KEY;
    }
    if (f->type == AFT_STRING) {
        const std::string_view s = tables.str(f->val_a);
        if (s.empty() && !hash_empty) {
            return ACTION_NO_KEY;
        }
        return static_cast<int32_t>(static_cast<uint32_t>(f->aux64));
    }
    return hash_empty ? fnv1a_32("") : ACTION_NO_KEY;
}

// ============================================================================
// ActionContext Implementation (ActionContext.java @ c82e2d0f)
// ============================================================================

void ActionContext::write(bool to_scratch, int32_t key, int32_t value) noexcept {
    if (to_scratch) {
        for (int32_t i = 0; i < scratch_int_count; ++i) {
            if (scratch_ints[i].key == key) {
                scratch_ints[i].value = value;
                return;
            }
        }
        if (scratch_int_count < MAX_CTX_SCRATCH_INTS) {
            scratch_ints[scratch_int_count++] = ActionContextIntEntry{key, value};
        }
    } else {
        for (int32_t i = 0; i < main_int_count; ++i) {
            if (main_ints[i].key == key) {
                main_ints[i].value = value;
                return;
            }
        }
        if (main_int_count < MAX_CTX_MAIN_INTS) {
            main_ints[main_int_count++] = ActionContextIntEntry{key, value};
        }
    }
}

bool ActionContext::read_board(bool from_scratch, int32_t key, int32_t& out_value) const noexcept {
    if (from_scratch) {
        for (int32_t i = 0; i < scratch_int_count; ++i) {
            if (scratch_ints[i].key == key) {
                out_value = scratch_ints[i].value;
                return true;
            }
        }
        return false;
    }
    for (int32_t i = 0; i < main_int_count; ++i) {
        if (main_ints[i].key == key) {
            out_value = main_ints[i].value;
            return true;
        }
    }
    return false;
}

bool ActionContext::read(int32_t key, int32_t& out_value) const noexcept {
    if (read_board(false, key, out_value)) {
        return true;
    }
    return read_board(true, key, out_value);
}

bool ActionContext::prepare_object_list(bool to_scratch, int32_t key, bool clear_existing) noexcept {
    if (to_scratch) {
        for (int32_t i = 0; i < scratch_list_count; ++i) {
            if (scratch_lists[i].key == key) {
                if (clear_existing) {
                    scratch_lists[i].count = 0;
                }
                return true;
            }
        }
        if (scratch_list_count >= MAX_CTX_SCRATCH_OBJ_LISTS) {
            return false;
        }
        scratch_lists[scratch_list_count].key = key;
        scratch_lists[scratch_list_count].count = 0;
        ++scratch_list_count;
        return true;
    }
    for (int32_t i = 0; i < main_list_count; ++i) {
        if (main_lists[i].key == key) {
            if (clear_existing) {
                main_lists[i].count = 0;
            }
            return true;
        }
    }
    if (main_list_count >= MAX_CTX_MAIN_OBJ_LISTS) {
        return false;
    }
    main_lists[main_list_count].key = key;
    main_lists[main_list_count].count = 0;
    ++main_list_count;
    return true;
}

bool ActionContext::append_object_id(bool to_scratch, int32_t key, int32_t entity_id) noexcept {
    if (to_scratch) {
        for (int32_t i = 0; i < scratch_list_count; ++i) {
            if (scratch_lists[i].key == key) {
                if (scratch_lists[i].count < MAX_CTX_SCRATCH_OBJ_IDS) {
                    scratch_lists[i].ids[scratch_lists[i].count++] = entity_id;
                    return true;
                }
                return false;
            }
        }
        if (!prepare_object_list(true, key, false)) {
            return false;
        }
        scratch_lists[scratch_list_count - 1].ids[0] = entity_id;
        scratch_lists[scratch_list_count - 1].count = 1;
        return true;
    }
    for (int32_t i = 0; i < main_list_count; ++i) {
        if (main_lists[i].key == key) {
            if (main_lists[i].count < MAX_CTX_MAIN_OBJ_IDS) {
                main_lists[i].ids[main_lists[i].count++] = entity_id;
                return true;
            }
            return false;
        }
    }
    if (!prepare_object_list(false, key, false)) {
        return false;
    }
    main_lists[main_list_count - 1].ids[0] = entity_id;
    main_lists[main_list_count - 1].count = 1;
    return true;
}

int32_t ActionContext::read_objects(
    bool from_scratch, int32_t key, const int32_t*& out_ptr) const noexcept {
    out_ptr = nullptr;
    if (from_scratch) {
        for (int32_t i = 0; i < scratch_list_count; ++i) {
            if (scratch_lists[i].key == key) {
                out_ptr = scratch_lists[i].ids;
                return scratch_lists[i].count;
            }
        }
        return 0;
    }
    for (int32_t i = 0; i < main_list_count; ++i) {
        if (main_lists[i].key == key) {
            out_ptr = main_lists[i].ids;
            return main_lists[i].count;
        }
    }
    return 0;
}

void ActionContext::object_left(int32_t entity_id) noexcept {
    for (int32_t l = 0; l < main_list_count; ++l) {
        ActionContextMainObjList& list = main_lists[l];
        int32_t write_idx = 0;
        for (int32_t r = 0; r < list.count; ++r) {
            if (list.ids[r] != entity_id) {
                list.ids[write_idx++] = list.ids[r];
            }
        }
        list.count = write_idx;
    }
}

// ============================================================================
// ConeShape & Resolver Strategies (ConeShape.java & RunOnResolvedObjects.java)
// ============================================================================

namespace {

inline constexpr int32_t cone_off_axis(int32_t dir, int32_t dx, int32_t dy) noexcept {
    const int32_t turn = floor_mod(wrap_sub(fixed::angle_of_vector(dx, dy), dir), 360);
    return turn > 179 ? turn - 360 : turn;
}

inline int64_t strategy_score(
    uint32_t strat_hash,
    int32_t origin_x,
    int32_t origin_y,
    const ActionResolverCandidate& c) noexcept {
    const int64_t dx = static_cast<int64_t>(c.x) - static_cast<int64_t>(origin_x);
    const int64_t dy = static_cast<int64_t>(c.y) - static_cast<int64_t>(origin_y);
    if (strat_hash == H_STRAT_CLOSEST_TARGET) {
        return dx * dx + dy * dy;
    }
    if (strat_hash == H_STRAT_HIGHEST_CURR_HP) {
        return -static_cast<int64_t>(c.current_hp_plus_shield);
    }
    if (strat_hash == H_STRAT_FURTHEST_TARGET) {
        return -(dx * dx + dy * dy);
    }
    // RESOLVER_STRATEGY_LOWEST_MAX_HP
    return static_cast<int64_t>(c.max_hp_plus_shield);
}

inline bool is_known_strategy(uint32_t strat_hash) noexcept {
    return strat_hash == H_STRAT_CLOSEST_TARGET
        || strat_hash == H_STRAT_HIGHEST_CURR_HP
        || strat_hash == H_STRAT_FURTHEST_TARGET
        || strat_hash == H_STRAT_LOWEST_MAX_HP;
}

inline int32_t compute_ties(
    uint32_t strat_hash,
    int32_t origin_x,
    int32_t origin_y,
    const ActionResolverCandidate* pool,
    const int32_t* active_indices,
    int32_t active_count,
    int32_t* out_ties) noexcept {
    if (active_count <= 0 || !is_known_strategy(strat_hash)) {
        return 0;
    }
    int64_t scores[MAX_ENTITIES];
    const int32_t n = active_count < MAX_ENTITIES ? active_count : MAX_ENTITIES;
    int64_t best = strategy_score(strat_hash, origin_x, origin_y, pool[active_indices[0]]);
    scores[0] = best;
    for (int32_t i = 1; i < n; ++i) {
        const int64_t sc = strategy_score(strat_hash, origin_x, origin_y, pool[active_indices[i]]);
        scores[i] = sc;
        if (sc < best) {
            best = sc;
        }
    }
    int32_t tie_count = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (scores[i] == best) {
            out_ties[tie_count++] = active_indices[i];
        }
    }
    return tie_count;
}

} // namespace

bool ConeShape::keeps(int32_t dir, int32_t dx, int32_t dy, int32_t collision_radius) const noexcept {
    const int32_t half = angle / 2;
    const uint32_t squared = static_cast<uint32_t>(wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy)));
    if (check_origin) {
        const uint32_t rad_sq = static_cast<uint32_t>(wrap_mul(radius, radius));
        if (squared > rad_sq) {
            return false;
        }
        if (angle > FULL_TURN || (dx | dy) == 0) {
            return true;
        }
        return java_abs(cone_off_axis(dir, dx, dy)) <= half;
    }
    if (angle > FULL_TURN) {
        return true;
    }
    const int32_t past = java_abs(cone_off_axis(dir, dx, dy)) - half;
    const uint32_t cr_sq = static_cast<uint32_t>(wrap_mul(collision_radius, collision_radius));
    if (past < 1 || squared <= cr_sq) {
        return true;
    }
    if (past > REACH_LIMIT) {
        return false;
    }
    const int64_t across =
        static_cast<int64_t>(fixed::sine1024(past))
        * static_cast<int64_t>(fixed::isqrt(static_cast<int32_t>(squared)));
    return collision_radius >= static_cast<int32_t>(across / 1024);
}

int32_t resolve_pick_index(
    const GameTables& tables,
    int32_t origin_x,
    int32_t origin_y,
    const ActionResolverCandidate* pool,
    int32_t pool_count,
    Slice strategies) noexcept {
    if (pool == nullptr || pool_count <= 0) {
        return -1;
    }
    int32_t active[MAX_ENTITIES];
    int32_t ties[MAX_ENTITIES];
    int32_t active_count = pool_count < MAX_ENTITIES ? pool_count : MAX_ENTITIES;
    for (int32_t i = 0; i < active_count; ++i) {
        active[i] = i;
    }
    const int32_t* strat_sids = tables.ids_ptr(strategies);
    for (int32_t s = 0; s < strategies.count; ++s) {
        const uint32_t sh = action_field_hash(tables.str(strat_sids[s]));
        const int32_t tie_count =
            compute_ties(sh, origin_x, origin_y, pool, active, active_count, ties);
        if (tie_count > 0) {
            for (int32_t i = 0; i < tie_count; ++i) {
                active[i] = ties[i];
            }
            active_count = tie_count;
            if (active_count == 1) {
                break;
            }
        }
    }
    return active[0];
}

int32_t resolve_ranked_indices(
    const GameTables& tables,
    int32_t origin_x,
    int32_t origin_y,
    const ActionResolverCandidate* pool,
    int32_t pool_count,
    Slice strategies,
    int32_t cap,
    int32_t* out_indices) noexcept {
    if (pool == nullptr || pool_count <= 0 || cap <= 0 || out_indices == nullptr) {
        return 0;
    }
    int32_t left[MAX_ENTITIES];
    int32_t ties[MAX_ENTITIES];
    int32_t left_count = pool_count < MAX_ENTITIES ? pool_count : MAX_ENTITIES;
    for (int32_t i = 0; i < left_count; ++i) {
        left[i] = i;
    }
    int32_t out_count = 0;
    const int32_t* strat_sids = tables.ids_ptr(strategies);
    for (int32_t k = 0; k < strategies.count && out_count < cap && left_count > 0; ++k) {
        const uint32_t sh = action_field_hash(tables.str(strat_sids[k]));
        while (out_count < cap && left_count > 0) {
            const int32_t tie_count =
                compute_ties(sh, origin_x, origin_y, pool, left, left_count, ties);
            if (tie_count == 0) {
                break;
            }
            if (out_count + tie_count <= cap) {
                for (int32_t i = 0; i < tie_count; ++i) {
                    out_indices[out_count++] = ties[i];
                }
                // Remove ties from left, keeping order
                int32_t w = 0;
                for (int32_t i = 0; i < left_count; ++i) {
                    bool is_tie = false;
                    for (int32_t t = 0; t < tie_count; ++t) {
                        if (left[i] == ties[t]) {
                            is_tie = true;
                            break;
                        }
                    }
                    if (!is_tie) {
                        left[w++] = left[i];
                    }
                }
                left_count = w;
                continue;
            }
            if (k < strategies.count - 1) {
                for (int32_t i = 0; i < tie_count; ++i) {
                    left[i] = ties[i];
                }
                left_count = tie_count;
                break;
            }
            const int32_t take = cap - out_count;
            for (int32_t i = 0; i < take; ++i) {
                out_indices[out_count++] = ties[i];
            }
            return out_count;
        }
    }
    return out_count;
}

// ============================================================================
// KnockbackRun::arc (KnockbackRun.java @ c82e2d0f — exact 32-bit magic math)
// ============================================================================

int32_t knockback_arc_height(
    int32_t duration_ms, int32_t top_height, int32_t counter_ms, int32_t previous_height) noexcept {
    const int32_t half = duration_ms / 2;
    const int32_t den = half > 1 ? half : 1;
    const uint64_t steps_u64 =
        (static_cast<uint64_t>(static_cast<uint32_t>(den)) * 0x51eb851full) >> 36;
    const int32_t steps = static_cast<int32_t>(steps_u64);
    const int32_t per =
        steps == 0
            ? 0
            : static_cast<int32_t>(
                  static_cast<uint64_t>(static_cast<uint32_t>(top_height))
                  / static_cast<uint64_t>(static_cast<uint32_t>(steps)));
    int32_t step = 0;
    if (den >= counter_ms) {
        const int32_t q = fixed::div(wrap_mul(wrap_sub(den, counter_ms), 100), den);
        step = divide_by_100_magic(
            wrap_mul(wrap_add(wrap_mul(q, 2), 10), per),
            static_cast<int32_t>(0xae147ae1u));
    } else {
        const int32_t q = fixed::div(wrap_mul(wrap_sub(duration_ms, counter_ms), 100), den);
        step = divide_by_100_magic(
            wrap_mul(wrap_sub(190, wrap_mul(q, 2)), per),
            static_cast<int32_t>(0x51eb851fu));
    }
    return wrap_add(step, previous_height);
}

// ============================================================================
// ActionHolder Core Runtime (ActionHolder.java @ c82e2d0f)
// ============================================================================

void ActionHolder::clear(ActionStoragePool* sp, ActionContextPool* pool) noexcept {
    if (sp != nullptr) {
        if (pool != nullptr) {
            for (int32_t i = 0; i < pending_count; ++i) {
                pool->release(sp->pending[pending_idx[i]].context_id);
            }
            for (int32_t i = 0; i < running_count; ++i) {
                pool->release(sp->running[running_idx[i]].context_id);
            }
        }
        for (int32_t i = 0; i < pending_count; ++i) {
            sp->free_pending(pending_idx[i]);
        }
        for (int32_t i = 0; i < running_count; ++i) {
            sp->free_running(running_idx[i]);
        }
    }
    pending_count = 0;
    running_count = 0;
    pass_phase = ACTION_PHASE_ANY;
    starting_cause_x = 0;
    current_context_id = INVALID_CONTEXT_ID;
    last_tick = -1;
}

bool ActionHolder::is_in_pending_pass(const ActionEnv& env) const noexcept {
    if (env.host != nullptr && env.host->in_pending_pass != nullptr) {
        return env.host->in_pending_pass(env.host->ctx);
    }
    return pass_phase != ACTION_PHASE_ANY;
}

void ActionHolder::schedule(
    const ActionEnv& env,
    int32_t action_id,
    int32_t delay_ms,
    bool immediate,
    int32_t instigator_id,
    int32_t context_id) noexcept {
    const ActionRow* row = get_action_row(env, action_id);
    if (row == nullptr) {
        return;
    }
    // Keep context alive across start(), scheduled(), and next_action chaining.
    retain_ctx(env, context_id);

    const int32_t delay = (delay_ms == ACTION_OWN_DELAY) ? row->delay_ms : delay_ms;
    const int32_t cause_x = compute_cause_x(env, instigator_id);
    if (delay <= 0 && (immediate || is_in_pending_pass(env))) {
        start_internal(env, action_id, instigator_id, false, context_id, cause_x);
    } else if (pending_count < MAX_HOLDER_PENDING && env.host->storage_pool != nullptr) {
        int16_t ps = env.host->storage_pool->alloc_pending();
        if (ps >= 0) {
            const int32_t ticks = (delay > 0 ? delay : 0) / TICK_MS;
            env.host->storage_pool->pending[ps] =
                PendingActionEntry{action_id, instigator_id, context_id, cause_x, ticks};
            pending_idx[pending_count++] = ps;
            retain_ctx(env, context_id);
        }
    }

    const int32_t ctx_before = current_context_id;
    const int32_t active_before =
        env.active_context_id != nullptr ? *env.active_context_id : INVALID_CONTEXT_ID;
    current_context_id = context_id;
    if (env.active_context_id != nullptr) {
        *env.active_context_id = context_id;
    }

    if (env.host->on_scheduled_hook != nullptr) {
        env.host->on_scheduled_hook(env.host->ctx, owner_entity_id, action_id, delay);
    }
    if (is_batch_a_action(row->class_type)) {
        dispatch_action_scheduled_batch_a(*this, env, action_id, delay, immediate, instigator_id, context_id);
    } else if (g_batch_b_dispatcher != nullptr && g_batch_b_dispatcher->on_scheduled != nullptr) {
        g_batch_b_dispatcher->on_scheduled(*this, env, action_id, delay, immediate, instigator_id, context_id);
    }

    current_context_id = ctx_before;
    if (env.active_context_id != nullptr) {
        *env.active_context_id = active_before;
    }

    if (row->next_action_id != INVALID_ROW_INDEX && !row->next_action_wait) {
        const ActionRow* next_row = get_action_row(env, row->next_action_id);
        if (next_row != nullptr) {
            int32_t next_delay = wrap_add(wrap_sub(delay, row->delay_ms), next_row->delay_ms);
            if (next_delay < 0) {
                next_delay = 0;
            }
            schedule(env, row->next_action_id, next_delay, immediate, instigator_id, context_id);
        }
    }

    release_ctx(env, context_id);
}

void ActionHolder::start(
    const ActionEnv& env,
    int32_t action_id,
    int32_t instigator_id,
    int32_t context_id) noexcept {
    const int32_t cause_x = compute_cause_x(env, instigator_id);
    retain_ctx(env, context_id);
    start_internal(env, action_id, instigator_id, false, context_id, cause_x);
    release_ctx(env, context_id);
}

bool ActionHolder::list(const ActionEnv& env, const ActionInstance& instance) noexcept {
    if (running_count >= MAX_HOLDER_RUNNING || env.host == nullptr || env.host->storage_pool == nullptr) {
        return false;
    }
    int16_t rs = env.host->storage_pool->alloc_running();
    if (rs < 0) {
        return false;
    }
    ActionInstance copy = instance;
    if (const ActionRow* row = get_action_row(env, copy.action_id)) {
        copy.add_tags(row->game_tags_to_set);
    }
    retain_ctx(env, copy.context_id);
    env.host->storage_pool->running[rs] = copy;
    running_idx[running_count++] = rs;
    return true;
}

void ActionHolder::start_internal(
    const ActionEnv& env,
    int32_t action_id,
    int32_t instigator_id,
    bool queued,
    int32_t context_id,
    int32_t cause_x) noexcept {
    const ActionRow* row = get_action_row(env, action_id);
    if (row == nullptr) {
        return;
    }
    const ActionHostOps* host = env.host;
    ActionStoragePool* sp = host->storage_pool;

    if (row->singleton && sp != nullptr) {
        for (int32_t i = 0; i < running_count; ++i) {
            ActionInstance& ri = sp->running[running_idx[i]];
            const ActionRow* listed_row = get_action_row(env, ri.action_id);
            const bool same_row =
                (ri.action_id == action_id)
                || (listed_row != nullptr && row->name != INVALID_STRING_ID && listed_row->name == row->name);
            if (same_row) {
                if (!ri.is_finished()) {
                    bool same_run = true;
                    if (!is_batch_a_action(ri.class_type)
                        && g_batch_b_dispatcher != nullptr
                        && g_batch_b_dispatcher->on_same_run != nullptr) {
                        same_run = g_batch_b_dispatcher->on_same_run(env, ri, instigator_id);
                    }
                    if (!same_run) {
                        return;
                    }
                    if (host->on_retriggering != nullptr) {
                        host->on_retriggering(host->ctx, owner_entity_id, action_id, pass_phase, queued);
                    }
                    if (is_batch_a_action(ri.class_type)) {
                        dispatch_action_retrigger_batch_a(*this, env, ri, instigator_id);
                    } else if (g_batch_b_dispatcher != nullptr && g_batch_b_dispatcher->on_retrigger != nullptr) {
                        g_batch_b_dispatcher->on_retrigger(*this, env, ri, instigator_id);
                    }
                    return;
                }
                break;
            }
        }
    }

    const int32_t ctx_before = current_context_id;
    const int32_t active_before =
        env.active_context_id != nullptr ? *env.active_context_id : INVALID_CONTEXT_ID;
    const int32_t cause_x_before = starting_cause_x;
    current_context_id = context_id;
    if (env.active_context_id != nullptr) {
        *env.active_context_id = context_id;
    }
    starting_cause_x = cause_x;

    // Start gate: absent -> true; 0 -> do nothing
    if (row->execute_if_expr_id != INVALID_ROW_INDEX
        && eval_expr_safe(env, owner_entity_id, row->execute_if_expr_id, context_id, 1) == 0) {
        current_context_id = ctx_before;
        if (env.active_context_id != nullptr) {
            *env.active_context_id = active_before;
        }
        starting_cause_x = cause_x_before;
        return;
    }

    if (host->on_starting != nullptr) {
        host->on_starting(host->ctx, owner_entity_id, action_id, pass_phase, queued);
    }

    ActionInstance inst{};
    inst.action_id = action_id;
    inst.class_type = row->class_type;
    inst.instigator_id = instigator_id;
    inst.cause_x = cause_x;

    ActionDispatchResult res = ActionDispatchResult::UNHANDLED;
    if (is_batch_a_action(row->class_type)) {
        res = dispatch_action_start_batch_a(*this, env, action_id, instigator_id, context_id, cause_x, inst);
    } else if (g_batch_b_dispatcher != nullptr && g_batch_b_dispatcher->on_start != nullptr) {
        res = g_batch_b_dispatcher->on_start(*this, env, action_id, instigator_id, context_id, cause_x, inst);
    }

    if (host->on_started != nullptr) {
        host->on_started(host->ctx, owner_entity_id, action_id, pass_phase);
    }

    if (res == ActionDispatchResult::STARTED_INSTANCE && running_count < MAX_HOLDER_RUNNING && sp != nullptr) {
        int16_t rs = sp->alloc_running();
        if (rs >= 0) {
            inst.add_tags(row->game_tags_to_set);
            inst.context_id = context_id;
            retain_ctx(env, context_id);
            sp->running[rs] = inst;
            running_idx[running_count++] = rs;
            // Listed before its own startListed() (ActionHolder.java line 400-401)
            if (!is_batch_a_action(sp->running[rs].class_type)
                && g_batch_b_dispatcher != nullptr
                && g_batch_b_dispatcher->on_start_listed != nullptr) {
                g_batch_b_dispatcher->on_start_listed(*this, env, sp->running[rs]);
            }
        }
    }

    if (row->next_action_id != INVALID_ROW_INDEX && row->next_action_wait) {
        schedule(env, row->next_action_id, ACTION_OWN_DELAY, false, instigator_id, context_id);
    }

    current_context_id = ctx_before;
    if (env.active_context_id != nullptr) {
        *env.active_context_id = active_before;
    }
    starting_cause_x = cause_x_before;
}

void ActionHolder::pending_pass(const ActionEnv& env, int32_t phase) noexcept {
    if (pending_count == 0 || env.host == nullptr || env.host->storage_pool == nullptr) {
        return;
    }
    ActionStoragePool* sp = env.host->storage_pool;
    pass_phase = phase;
    int32_t i = 0;
    while (i < pending_count) {
        const int16_t pidx = pending_idx[i];
        const PendingActionEntry& entry = sp->pending[pidx];
        const ActionRow* row = get_action_row(env, entry.action_id);
        const int32_t wanted = row != nullptr ? row->phase : ACTION_PHASE_ANY;
        if (entry.ticks <= 0 && (wanted == ACTION_PHASE_ANY || wanted == phase)) {
            const bool paused =
                row != nullptr
                && row->paused_if_expr_id != INVALID_ROW_INDEX
                && eval_expr_safe(env, owner_entity_id, row->paused_if_expr_id, current_context_id, 0) != 0;
            if (!paused) {
                const PendingActionEntry taken = entry;
                pending_idx[i] = pending_idx[--pending_count]; // Exact crforge removeBySwap order (a b c d -> a d c b)
                sp->free_pending(pidx);
                start_internal(
                    env, taken.action_id, taken.instigator_id, true, taken.context_id, taken.cause_x);
                release_ctx(env, taken.context_id);
                continue;
            }
        }
        ++i;
    }
    pass_phase = ACTION_PHASE_ANY;
}

void ActionHolder::run_pass(const ActionEnv& env, int32_t tick) noexcept {
    last_tick = tick;
    if (running_count == 0 || env.host == nullptr || env.host->storage_pool == nullptr) {
        return;
    }
    const ActionHostOps* host = env.host;
    ActionStoragePool* sp = host->storage_pool;
    int32_t i = 0;
    while (i < running_count) {
        const int16_t ridx = running_idx[i];
        ActionInstance& ri = sp->running[ridx];
        if (ri.is_finished()) {
            const ActionInstance removed = ri;
            running_idx[i] = running_idx[--running_count];
            sp->free_running(ridx);
            if (host->on_removed != nullptr) {
                host->on_removed(host->ctx, owner_entity_id, removed);
            }
            release_ctx(env, removed.context_id);
            continue;
        }

        const int32_t inst_ctx = ri.context_id;
        const int32_t ctx_before = current_context_id;
        const int32_t active_before =
            env.active_context_id != nullptr ? *env.active_context_id : INVALID_CONTEXT_ID;
        current_context_id = inst_ctx;
        if (env.active_context_id != nullptr) {
            *env.active_context_id = inst_ctx;
        }

        const ActionRow* row = get_action_row(env, ri.action_id);
        const bool stopped =
            row != nullptr
            && row->force_stop_if_expr_id != INVALID_ROW_INDEX
            && eval_expr_safe(env, owner_entity_id, row->force_stop_if_expr_id, inst_ctx, 0) != 0;
        if (!stopped) {
            if (is_batch_a_action(ri.class_type)) {
                dispatch_action_update_batch_a(*this, env, ri);
            } else if (g_batch_b_dispatcher != nullptr && g_batch_b_dispatcher->on_update != nullptr) {
                g_batch_b_dispatcher->on_update(*this, env, ri);
            }
        }

        current_context_id = ctx_before;
        if (env.active_context_id != nullptr) {
            *env.active_context_id = active_before;
        }

        if (stopped) {
            ri.finish();
            const ActionInstance removed = ri;
            if (host->on_force_stopped != nullptr) {
                host->on_force_stopped(host->ctx, owner_entity_id, removed);
            }
            running_idx[i] = running_idx[--running_count];
            sp->free_running(ridx);
            if (host->on_removed != nullptr) {
                host->on_removed(host->ctx, owner_entity_id, removed);
            }
            release_ctx(env, removed.context_id);
            continue;
        }

        if (ri.is_finished()) {
            if (host->on_finished != nullptr) {
                host->on_finished(host->ctx, owner_entity_id, ri);
            }
        }
        ++i;
    }
}

void ActionHolder::end_of_tick(ActionStoragePool& sp) noexcept {
    // No floor: a held entry keeps counting down past zero.
    for (int32_t i = 0; i < pending_count; ++i) {
        --sp.pending[pending_idx[i]].ticks;
    }
}

// ============================================================================
// ActionHolder Battle Notices (exact traversal order matching ActionHolder.java)
// ============================================================================

void ActionHolder::damage_heard(const ActionEnv& env, DamageHeard& hit) noexcept {
    if (running_count == 0 || env.host == nullptr || env.host->storage_pool == nullptr) return;
    ActionStoragePool* sp = env.host->storage_pool;
    // Last to first over snapshot count (runs added meanwhile are not told)
    const int32_t count = running_count;
    for (int32_t i = count - 1; i >= 0; --i) {
        ActionInstance& ri = sp->running[running_idx[i]];
        if (!is_batch_a_action(ri.class_type)
            && g_batch_b_dispatcher != nullptr
            && g_batch_b_dispatcher->on_damage_heard != nullptr) {
            g_batch_b_dispatcher->on_damage_heard(*this, env, ri, hit);
        }
    }
}

void ActionHolder::attack_ended(const ActionEnv& env) noexcept {
    if (running_count == 0 || env.host == nullptr || env.host->storage_pool == nullptr) return;
    ActionStoragePool* sp = env.host->storage_pool;
    // First to last over snapshot count
    const int32_t count = running_count;
    for (int32_t i = 0; i < count; ++i) {
        ActionInstance& ri = sp->running[running_idx[i]];
        if (!is_batch_a_action(ri.class_type)
            && g_batch_b_dispatcher != nullptr
            && g_batch_b_dispatcher->on_attack_ended != nullptr) {
            g_batch_b_dispatcher->on_attack_ended(*this, env, ri);
        }
    }
}

void ActionHolder::child_spawned(ActionStoragePool& sp, int32_t child_id) noexcept {
    // Last to first
    const int32_t count = running_count;
    for (int32_t i = count - 1; i >= 0; --i) {
        ActionInstance& ri = sp.running[running_idx[i]];
        if (is_batch_a_action(ri.class_type)) {
            dispatch_action_child_spawned_batch_a(ri, child_id);
        } else if (g_batch_b_dispatcher != nullptr && g_batch_b_dispatcher->on_child_spawned != nullptr) {
            g_batch_b_dispatcher->on_child_spawned(ri, child_id);
        }
    }
}

void ActionHolder::reference_stored(const ActionEnv& env, int32_t reference_id) noexcept {
    if (running_count == 0 || env.host == nullptr || env.host->storage_pool == nullptr) return;
    ActionStoragePool* sp = env.host->storage_pool;
    // Last to first
    const int32_t count = running_count;
    for (int32_t i = count - 1; i >= 0; --i) {
        ActionInstance& ri = sp->running[running_idx[i]];
        if (!is_batch_a_action(ri.class_type)
            && g_batch_b_dispatcher != nullptr
            && g_batch_b_dispatcher->on_reference_stored != nullptr) {
            g_batch_b_dispatcher->on_reference_stored(*this, env, ri, reference_id);
        }
    }
}

void ActionHolder::object_left(const ActionEnv& env, int32_t left_id) noexcept {
    if (env.host == nullptr || env.host->storage_pool == nullptr) return;
    ActionStoragePool* sp = env.host->storage_pool;
    // First to last over running instances, THEN strip left_id from contexts in pending & running
    const int32_t count = running_count;
    for (int32_t i = 0; i < count; ++i) {
        ActionInstance& ri = sp->running[running_idx[i]];
        if (is_batch_a_action(ri.class_type)) {
            dispatch_action_object_left_batch_a(ri, left_id);
        } else if (g_batch_b_dispatcher != nullptr && g_batch_b_dispatcher->on_object_left != nullptr) {
            g_batch_b_dispatcher->on_object_left(*this, env, ri, left_id);
        }
    }
    if (env.host->context_pool != nullptr) {
        ActionContextPool* pool = env.host->context_pool;
        for (int32_t i = 0; i < pending_count; ++i) {
            if (ActionContext* c = pool->get(sp->pending[pending_idx[i]].context_id)) {
                c->object_left(left_id);
            }
        }
        for (int32_t i = 0; i < running_count; ++i) {
            if (ActionContext* c = pool->get(sp->running[running_idx[i]].context_id)) {
                c->object_left(left_id);
            }
        }
    }
}

int32_t ActionHolder::offer_buff(const ActionStoragePool& sp, int32_t buff_id) const noexcept {
    int32_t offered = buff_id;
    for (int32_t i = running_count - 1; i >= 0; --i) {
        const ActionInstance& ri = sp.running[running_idx[i]];
        if (!is_batch_a_action(ri.class_type)
            && g_batch_b_dispatcher != nullptr
            && g_batch_b_dispatcher->on_offer_buff != nullptr) {
            offered = g_batch_b_dispatcher->on_offer_buff(ri, offered);
        }
    }
    return offered;
}

void ActionHolder::ability_paid(const ActionEnv& env, int32_t unit_id) noexcept {
    if (running_count == 0 || env.host == nullptr || env.host->storage_pool == nullptr) return;
    ActionStoragePool* sp = env.host->storage_pool;
    // Last to first over snapshot count
    const int32_t count = running_count;
    for (int32_t i = count - 1; i >= 0; --i) {
        ActionInstance& ri = sp->running[running_idx[i]];
        if (is_batch_a_action(ri.class_type)) {
            dispatch_action_ability_paid_batch_a(*this, env, ri, unit_id);
        } else if (g_batch_b_dispatcher != nullptr && g_batch_b_dispatcher->on_ability_paid != nullptr) {
            g_batch_b_dispatcher->on_ability_paid(*this, env, ri, unit_id);
        }
    }
}

void ActionHolder::leaving(const ActionEnv& env) noexcept {
    if (running_count == 0 || env.host == nullptr || env.host->storage_pool == nullptr) return;
    ActionStoragePool* sp = env.host->storage_pool;
    // Last to first over snapshot count
    const int32_t count = running_count;
    for (int32_t i = count - 1; i >= 0; --i) {
        ActionInstance& ri = sp->running[running_idx[i]];
        if (!is_batch_a_action(ri.class_type)
            && g_batch_b_dispatcher != nullptr
            && g_batch_b_dispatcher->on_owner_leaving != nullptr) {
            g_batch_b_dispatcher->on_owner_leaving(*this, env, ri);
        }
    }
}

void ActionHolder::released(const ActionEnv& env) noexcept {
    if (running_count == 0 || env.host == nullptr || env.host->storage_pool == nullptr) return;
    ActionStoragePool* sp = env.host->storage_pool;
    // First to last over snapshot count
    const int32_t count = running_count;
    for (int32_t i = 0; i < count; ++i) {
        ActionInstance& ri = sp->running[running_idx[i]];
        if (is_batch_a_action(ri.class_type)) {
            dispatch_action_stop_batch_a(*this, env, ri);
        } else if (g_batch_b_dispatcher != nullptr && g_batch_b_dispatcher->on_stop != nullptr) {
            g_batch_b_dispatcher->on_stop(*this, env, ri);
        }
    }
}

void ActionHolder::instigator_left(const ActionEnv& env, int32_t left_entity_id) noexcept {
    if (left_entity_id == INVALID_ENTITY_ID || pending_count == 0
        || env.host == nullptr || env.host->storage_pool == nullptr) {
        return;
    }
    const ActionHostOps* host = env.host;
    ActionStoragePool* sp = host->storage_pool;
    int32_t i = 0;
    while (i < pending_count) {
        const int16_t pidx = pending_idx[i];
        const PendingActionEntry& entry = sp->pending[pidx];
        const ActionRow* row = get_action_row(env, entry.action_id);
        const bool abort_on_death = row == nullptr || row->abort_if_instigator_dies != 0;
        if (entry.instigator_id == left_entity_id && abort_on_death) {
            if (host->on_dropped != nullptr) {
                host->on_dropped(host->ctx, owner_entity_id, entry.action_id, entry.ticks);
            }
            const int32_t drop_ctx = entry.context_id;
            pending_idx[i] = pending_idx[--pending_count];
            sp->free_pending(pidx);
            release_ctx(env, drop_ctx);
        } else {
            ++i;
        }
    }
}

namespace {
inline int32_t action_ref_any(const GameTables& tables, int32_t action_id, uint32_t field_hash) noexcept {
    const int32_t ref = tables.action_field_ref(action_id, field_hash);
    if (ref != INVALID_ROW_INDEX) {
        return ref;
    }
    const ActionField* f = tables.find_action_field(action_id, field_hash);
    if (f != nullptr && f->type == AFT_STRING) {
        return tables.find_action_by_name(tables.str(f->val_a));
    }
    return INVALID_ROW_INDEX;
}
} // namespace

void ActionHolder::hear_card_deploy(
    const ActionEnv& env,
    int32_t owner_side,
    int32_t played_side,
    int32_t deployed_card_id,
    int32_t played_card_id,
    int32_t deployed_cost) noexcept {
    if (running_count == 0 || env.host == nullptr || env.host->tables == nullptr || env.host->storage_pool == nullptr) {
        return;
    }
    const GameTables& tables = *env.host->tables;
    ActionStoragePool* sp = env.host->storage_pool;
    const int32_t count = running_count;
    for (int32_t i = 0; i < count; ++i) {
        ActionInstance& inst = sp->running[running_idx[i]];
        if (inst.class_type == ACT_ACTIVATE_ON_CARD_DEPLOY) {
            // Ported from CardDeployListener.java @ c82e2d0f
            if ((played_side & 1) != (owner_side & 1)) {
                continue;
            }
            const bool eval_deployed =
                tables.action_field_bool(inst.action_id, H_EVALUATE_DEPLOYED_CARD, false);
            const int32_t card_id = eval_deployed ? deployed_card_id : played_card_id;
            const int32_t group_id = tables.action_field_ref(inst.action_id, H_CARD_GROUP);
            if (group_id != INVALID_ROW_INDEX
                && group_id >= 0
                && static_cast<size_t>(group_id) < tables.card_groups.size()) {
                const CardGroupRow& grp = tables.card_groups[static_cast<size_t>(group_id)];
                bool is_hero = false;
                if (env.host->card_is_hero_form != nullptr) {
                    is_hero = env.host->card_is_hero_form(env.host->ctx, card_id);
                } else if (card_id >= 0 && static_cast<size_t>(card_id) < tables.cards.size()) {
                    is_hero = tables.cards[static_cast<size_t>(card_id)].form == CARD_FORM_HERO;
                }
                const Slice list = is_hero ? grp.hero_card_ids : grp.playable_card_ids;
                const int32_t* ids = tables.ids_ptr(list);
                bool found = false;
                for (int32_t k = 0; k < list.count; ++k) {
                    if (ids[k] == card_id) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    continue;
                }
            }
            const int32_t elixir_cost = tables.action_field_int(inst.action_id, H_ELIXIR_COST, 0);
            if (inst.payload.card_deploy.total_elixir >= elixir_cost) {
                inst.payload.card_deploy.total_elixir -= elixir_cost;
                const int32_t act_id = tables.action_field_ref(inst.action_id, H_ON_ACTIVATE_ACTION);
                if (act_id != INVALID_ROW_INDEX) {
                    schedule(env, act_id, ACTION_OWN_DELAY, false, owner_entity_id, INVALID_CONTEXT_ID);
                }
            } else {
                inst.payload.card_deploy.total_elixir += deployed_cost;
            }
        } else if (inst.class_type == ACT_RUN_ON_CARD_DEPLOY) {
            // Ported from RunOnCardDeploy.java @ c82e2d0f (EnemyOnly)
            if ((played_side & 1) == (owner_side & 1)) {
                continue;
            }
            const int32_t act_id =
                action_ref_any(tables, inst.action_id, H_ACTION_TO_RUN_ON_ACCEPTED_CARD);
            if (act_id != INVALID_ROW_INDEX) {
                schedule(env, act_id, ACTION_OWN_DELAY, false, inst.instigator_id, INVALID_CONTEXT_ID);
            }
        }
    }
}

void ActionHolder::hear_troop_destroyed(
    const ActionEnv& env,
    int32_t destroyed_id,
    int32_t destroyed_side) noexcept {
    if (running_count == 0 || env.host == nullptr || env.host->tables == nullptr || env.host->storage_pool == nullptr) {
        return;
    }
    const GameTables& tables = *env.host->tables;
    const ActionHostOps* host = env.host;
    ActionStoragePool* sp = host->storage_pool;
    const int32_t owner_side = host->entity_side != nullptr ? host->entity_side(host->ctx, owner_entity_id) : 0;
    const int32_t count = running_count;
    for (int32_t i = 0; i < count; ++i) {
        ActionInstance& inst = sp->running[running_idx[i]];
        if (inst.class_type != ACT_RUN_ACTION_ON_TROOP_DESTROYED || (inst.flags & 1u) == 0) {
            continue;
        }
        const bool only_own_spawned =
            tables.action_field_bool(inst.action_id, H_MATCH_ONLY_OWN_SPAWNED_TROOPS, false);
        if (only_own_spawned) {
            int32_t found_idx = -1;
            const int32_t n = inst.payload.troop_destroyed.spawned_count;
            for (int32_t k = 0; k < n; ++k) {
                if (inst.payload.troop_destroyed.spawned_ids[k] == destroyed_id) {
                    found_idx = k;
                    break;
                }
            }
            if (found_idx < 0) {
                continue;
            }
            for (int32_t k = found_idx; k + 1 < n; ++k) {
                inst.payload.troop_destroyed.spawned_ids[k] =
                    inst.payload.troop_destroyed.spawned_ids[k + 1];
            }
            inst.payload.troop_destroyed.spawned_count = n - 1;
        }
        const bool same_owner =
            tables.action_field_bool(inst.action_id, H_MATCH_ONLY_SAME_OWNER_INDEX, true);
        if (same_owner && owner_side != destroyed_side) {
            continue;
        }
        const int32_t filter_id = tables.action_field_ref(inst.action_id, H_TROOP_FILTER);
        if (filter_id != INVALID_ROW_INDEX) {
            if (host->matches_filter == nullptr
                || !host->matches_filter(host->ctx, filter_id, destroyed_id, owner_entity_id, false)) {
                continue;
            }
        }
        const int32_t act_id = tables.action_field_ref(inst.action_id, H_ACTION_TO_RUN);
        if (act_id != INVALID_ROW_INDEX) {
            schedule(env, act_id, ACTION_OWN_DELAY, false, destroyed_id, INVALID_CONTEXT_ID);
        }
    }
}

// ============================================================================
// Client-17 5-Pass Driver (EntityHolder.java @ c82e2d0f)
// ============================================================================

void run_client17_action_tick(
    ActionHolder* const* snapshot_holders,
    int32_t snapshot_count,
    ActionHolder* const* live_holders,
    int32_t live_count,
    const ActionEnv& env,
    int32_t tick,
    const Client17TickCallbacks& cb) noexcept {
    // Pass 1: Phase 1 (POST_TICK_INIT) before component passes
    if (cb.set_in_pending_pass != nullptr) cb.set_in_pending_pass(cb.ctx, true);
    for (int32_t i = 0; i < snapshot_count; ++i) {
        snapshot_holders[i]->pending_pass(env, ACTION_PHASE_POST_TICK_INIT);
    }
    if (cb.set_in_pending_pass != nullptr) cb.set_in_pending_pass(cb.ctx, false);

    // Component passes
    if (cb.component_passes != nullptr) cb.component_passes(cb.ctx, tick);

    // Pass 2: Running actions pass
    for (int32_t i = 0; i < snapshot_count; ++i) {
        snapshot_holders[i]->run_pass(env, tick);
    }

    // Pass 3: Phase 2 (POST_COMPONENT_TICK)
    if (cb.set_in_pending_pass != nullptr) cb.set_in_pending_pass(cb.ctx, true);
    for (int32_t i = 0; i < snapshot_count; ++i) {
        snapshot_holders[i]->pending_pass(env, ACTION_PHASE_POST_COMPONENT_TICK);
    }
    if (cb.set_in_pending_pass != nullptr) cb.set_in_pending_pass(cb.ctx, false);

    // Post-hooks
    if (cb.post_hooks != nullptr) cb.post_hooks(cb.ctx, tick);

    // Pass 4: Client-17 repeat loop (afterPostHooks damage/heal drain + Phase 3 POST_GAME_OBJECT_TICK)
    do {
        if (cb.after_post_hooks != nullptr) cb.after_post_hooks(cb.ctx);
        if (cb.set_in_pending_pass != nullptr) cb.set_in_pending_pass(cb.ctx, true);
        for (int32_t i = 0; i < snapshot_count; ++i) {
            snapshot_holders[i]->pending_pass(env, ACTION_PHASE_POST_GAME_OBJECT_TICK);
        }
        if (cb.set_in_pending_pass != nullptr) cb.set_in_pending_pass(cb.ctx, false);
    } while (cb.repeat_after_post_hooks != nullptr && cb.repeat_after_post_hooks(cb.ctx));

    if (cb.post_pass != nullptr) cb.post_pass(cb.ctx, tick);

    // Pass 5: Client-17 countdownPendingBeforeCleanup = true
    // Count down live list FIRST, then closing cleanup admits newly spawned objects with full delay!
    if (env.host != nullptr && env.host->storage_pool != nullptr) {
        for (int32_t i = 0; i < live_count; ++i) {
            live_holders[i]->end_of_tick(*env.host->storage_pool);
        }
    }
    if (cb.closing_cleanup != nullptr) cb.closing_cleanup(cb.ctx);
}

// ============================================================================
// BATCH A — scheduled() Hook Dispatch (Group, Select)
// ============================================================================

void dispatch_action_scheduled_batch_a(
    ActionHolder& holder, const ActionEnv& env,
    int32_t action_id, int32_t delay_ms, bool immediate,
    int32_t instigator_id, int32_t context_id) noexcept {
    const ActionRow* row = get_action_row(env, action_id);
    if (row == nullptr || env.host == nullptr || env.host->tables == nullptr) {
        return;
    }
    const GameTables& tables = *env.host->tables;

    switch (row->class_type) {
        // Ported from Group.java @ c82e2d0f
        case ACT_GROUP: {
            if (row->execute_if_expr_id != INVALID_ROW_INDEX
                && eval_expr_safe(env, holder.owner_entity_id, row->execute_if_expr_id, context_id, 1) == 0) {
                return;
            }
            int32_t handed = INVALID_CONTEXT_ID;
            bool allocated = false;
            const ActionField* cm = tables.find_action_field(action_id, H_CONTEXT_MODE);
            const std::string_view mode = (cm != nullptr && cm->type == AFT_STRING) ? tables.str(cm->val_a) : std::string_view{};
            if (mode == "Create") {
                if (env.host->context_pool != nullptr) {
                    handed = env.host->context_pool->alloc();
                    allocated = (handed != INVALID_CONTEXT_ID);
                }
            } else if (mode == "Inherit") {
                if (context_id != INVALID_CONTEXT_ID) {
                    handed = context_id;
                } else if (env.host->context_pool != nullptr) {
                    handed = env.host->context_pool->alloc();
                    allocated = (handed != INVALID_CONTEXT_ID);
                }
            } else {
                handed = INVALID_CONTEXT_ID;
            }

            const int32_t* parts = tables.ids_ptr(row->sub_actions);
            const int32_t* delays = tables.ints_ptr(row->sub_actions_delay);
            for (int32_t i = 0; i < row->sub_actions.count; ++i) {
                const int32_t part_id = parts[i];
                if (part_id == INVALID_ROW_INDEX) {
                    continue;
                }
                const int32_t own = (i < row->sub_actions_delay.count) ? delays[i] : 0;
                holder.schedule(env, part_id, wrap_add(delay_ms, own), immediate, instigator_id, handed);
            }

            if (allocated) {
                release_ctx(env, handed);
            }
            return;
        }

        // Ported from Select.java @ c82e2d0f
        case ACT_SELECT: {
            if (row->execute_if_expr_id != INVALID_ROW_INDEX
                && eval_expr_safe(env, holder.owner_entity_id, row->execute_if_expr_id, context_id, 1) == 0) {
                return;
            }
            if (row->sub_actions.count <= 0) {
                return;
            }
            const int32_t* parts = tables.ids_ptr(row->sub_actions);
            int32_t chosen = INVALID_ROW_INDEX;

            const ActionField* per_conds = tables.find_action_field(action_id, H_PER_ACTION_CONDITIONS);
            if (per_conds != nullptr && per_conds->type == AFT_EXPR_LIST && per_conds->val_b > 0) {
                const int32_t* cond_ids = tables.ids_ptr(Slice{per_conds->val_a, per_conds->val_b});
                const int32_t limit =
                    per_conds->val_b < row->sub_actions.count ? per_conds->val_b : row->sub_actions.count;
                for (int32_t i = 0; i < limit; ++i) {
                    if (eval_expr_safe(env, holder.owner_entity_id, cond_ids[i], context_id, 0) != 0) {
                        chosen = parts[i];
                        break;
                    }
                }
                if (chosen == INVALID_ROW_INDEX && per_conds->val_b < row->sub_actions.count) {
                    chosen = parts[per_conds->val_b];
                }
            } else {
                const ActionField* cond = tables.find_action_field(action_id, H_CONDITION);
                if (cond != nullptr && cond->type == AFT_EXPR) {
                    const int32_t idx = eval_expr_safe(env, holder.owner_entity_id, cond->val_a, context_id, -1);
                    if (idx >= 0) {
                        chosen = parts[idx % row->sub_actions.count];
                    }
                }
            }

            if (chosen != INVALID_ROW_INDEX) {
                const bool pass_delay =
                    tables.action_field_bool(action_id, H_PASS_OPTIONAL_ACTION_DELAY, false);
                holder.schedule(
                    env, chosen, pass_delay ? delay_ms : 0, false, instigator_id, INVALID_CONTEXT_ID);
            }
            return;
        }

        default:
            return;
    }
}

// ============================================================================
// BATCH A — start() Dispatch (All 67 Foundational / General / Inert Classes)
// ============================================================================

namespace {

// Helper for ActionSpawn & ActionSpawnToLocation (SpawnBuff / SpawnCharacters / SpawnProjectile / SpawnAreaEffect)
ActionDispatchResult start_spawn_action(
    ActionHolder& holder, const ActionEnv& env,
    const ActionRow& row, int32_t action_id,
    int32_t instigator_id, int32_t context_id) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;

    const ActionField* st_field = tables.find_action_field(action_id, H_SPAWN_TYPE);
    const std::string_view spawn_type =
        (st_field != nullptr && st_field->type == AFT_STRING) ? tables.str(st_field->val_a) : std::string_view{};

    // 1. BuffType (only ActionSpawn; SpawnBuff.java @ c82e2d0f)
    if (spawn_type == "BuffType" && row.class_type == ACT_SPAWN) {
        const int32_t buff_id = tables.action_field_ref(action_id, H_SPAWN_DATA);
        const int32_t spawn_time = tables.action_field_int(action_id, H_SPAWN_TIME, 0);
        const bool parent_as_source = tables.action_field_bool(action_id, H_PARENT_GO_AS_SOURCE, false);
        const bool source_as_parent = tables.action_field_bool(action_id, H_INSTIGATOR_AS_BUFF_CTRL, false);
        const int32_t source_id =
            (instigator_id != INVALID_ENTITY_ID && !parent_as_source)
                ? instigator_id
                : holder.owner_entity_id;
        if (host->spawn_buff != nullptr && buff_id != INVALID_ROW_INDEX) {
            host->spawn_buff(
                host->ctx, holder.owner_entity_id, buff_id, spawn_time, source_id, source_as_parent);
        }
        return ActionDispatchResult::DONE;
    }

    // Obtain owner SpawnObject and SpawnHostCallbacks for AreaEffect / Projectile / Character spawns
    if (host->get_spawn_object == nullptr || host->spawn_host_callbacks == nullptr) {
        return ActionDispatchResult::DONE;
    }
    SpawnObject owner_obj{};
    if (!host->get_spawn_object(host->ctx, holder.owner_entity_id, owner_obj)) {
        return ActionDispatchResult::DONE;
    }
    SpawnObject inst_obj{};
    const SpawnObject* inst_ptr = nullptr;
    if (instigator_id != INVALID_ENTITY_ID && host->get_spawn_object(host->ctx, instigator_id, inst_obj)) {
        inst_ptr = &inst_obj;
    }
    const SpawnHostCallbacks spawn_cb = host->spawn_host_callbacks(host->ctx);

    // 2. AreaEffectType (SpawnAreaEffect.java @ c82e2d0f)
    if (spawn_type == "AreaEffectType") {
        SpawnAreaEffectSpec spec{};
        spec.area_effect_id = tables.action_field_ref(action_id, H_SPAWN_DATA);
        spec.parent_go_as_source = tables.action_field_bool(action_id, H_PARENT_GO_AS_SOURCE, false);
        spec.offset_x = tables.action_field_int(action_id, H_OFFSET_X, 0);
        spec.offset_y = tables.action_field_int(action_id, H_OFFSET_Y, 0);
        spec.on_spawned_action_id = action_ref_any(tables, action_id, H_ACTION_TO_RUN_ON_SPAWNED);
        spec.share_context = tables.action_field_bool(action_id, H_SHARE_CONTEXT, false);
        spec.context_id = spec.share_context ? context_id : INVALID_CONTEXT_ID;

        if (row.class_type == ACT_SPAWN_TO_LOCATION) {
            const ActionField* xf = tables.find_action_field(action_id, H_X_POS_EXPR);
            const ActionField* yf = tables.find_action_field(action_id, H_Y_POS_EXPR);
            if (xf != nullptr && yf != nullptr) {
                spec.has_location_xy = true;
                spec.loc_x = eval_field_expr(env, tables, holder.owner_entity_id, action_id, H_X_POS_EXPR, context_id, 0);
                spec.loc_y = eval_field_expr(env, tables, holder.owner_entity_id, action_id, H_Y_POS_EXPR, context_id, 0);
            }
        }
        SpawnObject src{};
        if (spec.resolve_source(owner_obj, inst_ptr, src) && spawn_cb.spawn_area_effect != nullptr) {
            spawn_cb.spawn_area_effect(spawn_cb.ctx, spec, owner_obj, src, holder.pass_phase);
        }
        return ActionDispatchResult::DONE;
    }

    // 3. ProjectileType (SpawnProjectile.java @ c82e2d0f)
    if (spawn_type == "ProjectileType") {
        SpawnProjectileSpec spec{};
        spec.projectile_id = tables.action_field_ref(action_id, H_SPAWN_DATA);
        spec.start_height = tables.action_field_int(action_id, H_START_POS_Z_OFFSET, 0);
        spec.spawn_class = (row.class_type == ACT_SPAWN);
        spec.parent_go_as_source = tables.action_field_bool(action_id, H_PARENT_GO_AS_SOURCE, false);
        spec.use_scratch = tables.action_field_bool(action_id, H_USE_SCRATCH_BLACKBOARD, false);
        spec.start_offset = tables.action_field_int(action_id, H_PROJECTILE_START_OFFSET, 0);

        if (tables.find_action_field(action_id, H_TARGET_EXPR_X) != nullptr) {
            spec.has_aim_x = true;
            spec.aim_x = eval_field_expr(env, tables, holder.owner_entity_id, action_id, H_TARGET_EXPR_X, context_id, owner_obj.x);
        }
        if (tables.find_action_field(action_id, H_TARGET_EXPR_Y) != nullptr) {
            spec.has_aim_y = true;
            spec.aim_y = eval_field_expr(env, tables, holder.owner_entity_id, action_id, H_TARGET_EXPR_Y, context_id, owner_obj.y);
        }

        bool has_target_id = false;
        int32_t target_id = INVALID_ENTITY_ID;
        if (const ActionField* tf = tables.find_action_field(action_id, H_TARGET_FROM_CONTEXT_NAME)) {
            if (tf->type == AFT_STRING && !tables.str(tf->val_a).empty()) {
                spec.has_context_target_key = true;
                spec.context_target_key = static_cast<int32_t>(static_cast<uint32_t>(tf->aux64));
                if (host->context_pool != nullptr) {
                    if (const ActionContext* c = host->context_pool->get(context_id)) {
                        int32_t held = -1;
                        if (c->read_board(spec.use_scratch, spec.context_target_key, held) && held != -1) {
                            has_target_id = true;
                            target_id = held;
                        }
                    }
                }
            }
        }

        if (spec.valid_source(holder.owner_entity_id, instigator_id) && spawn_cb.spawn_projectile != nullptr) {
            spawn_cb.spawn_projectile(
                spawn_cb.ctx, spec, owner_obj, has_target_id, target_id, holder.pass_phase);
        }
        return ActionDispatchResult::DONE;
    }

    // 4. CharacterType (default; SpawnCharacters.java @ c82e2d0f)
    const int32_t unit_id = tables.action_field_ref(action_id, H_SPAWN_DATA);
    if (unit_id < 0 || static_cast<size_t>(unit_id) >= tables.units.size()) {
        return ActionDispatchResult::DONE;
    }
    const UnitRow& urow = tables.units[static_cast<size_t>(unit_id)];

    SpawnCharactersSpec cspec{};
    SpawnRow& sr = cspec.spawn;
    sr.to_location = (row.class_type == ACT_SPAWN_TO_LOCATION);
    sr.spawn_data = unit_row_to_deploy_info(urow, unit_id);
    if (urow.cloned_version_unit_id != INVALID_ROW_INDEX
        && urow.cloned_version_unit_id >= 0
        && static_cast<size_t>(urow.cloned_version_unit_id) < tables.units.size()) {
        sr.has_spawn_data_clone = true;
        sr.spawn_data_clone = unit_row_to_deploy_info(
            tables.units[static_cast<size_t>(urow.cloned_version_unit_id)], urow.cloned_version_unit_id);
    }
    sr.count = tables.action_field_int(action_id, H_COUNT, 1);
    sr.spawn_radius = tables.action_field_int(action_id, H_SPAWN_RADIUS, 0);
    sr.deploy_time_ms = tables.action_field_int(action_id, H_DEPLOY_TIME, 0);
    sr.spawn_level_index = tables.action_field_int(action_id, H_SPAWN_LEVEL_INDEX, SPAWN_SOURCE_LEVEL);
    sr.use_deploy = tables.action_field_bool(action_id, H_USE_DEPLOY, false);
    sr.is_enemy = tables.action_field_bool(action_id, H_IS_ENEMY, false);
    sr.is_death_spawn = tables.action_field_bool(action_id, H_IS_DEATH_SPAWN, true);
    sr.is_spawn_const_priority = tables.action_field_bool(action_id, H_IS_SPAWN_CONST_PRIO, false);
    sr.spawn_pushback = tables.action_field_bool(action_id, H_SPAWN_PUSHBACK, false);
    sr.ignore_effects = tables.action_field_bool(action_id, H_IGNORE_EFFECTS, false);
    sr.use_morph = tables.action_field_bool(action_id, H_USE_MORPH, false);
    sr.add_to_source_group = tables.action_field_bool(action_id, H_ADD_TO_SOURCE_GROUP, false);
    sr.spawn_as_clone = tables.action_field_bool(action_id, H_SPAWN_AS_CLONE, false);
    sr.inherit_prestige_from_parent = tables.action_field_bool(action_id, H_INHERIT_PRESTIGE, false);
    sr.parent_go_as_source = tables.action_field_bool(action_id, H_PARENT_GO_AS_SOURCE, false);
    sr.share_context = tables.action_field_bool(action_id, H_SHARE_CONTEXT, false);
    sr.validate_placement_as_building = tables.action_field_bool(action_id, H_VALIDATE_PLACEMENT_BUILDING, false);
    sr.action_to_run_on_spawned_id = tables.action_field_ref(action_id, H_ACTION_TO_RUN_ON_SPAWNED);
    sr.absolute_x = tables.action_field_int(action_id, H_ABSOLUTE_X, 0);
    sr.absolute_y = tables.action_field_int(action_id, H_ABSOLUTE_Y, 0);
    sr.relative_x = tables.action_field_int(action_id, H_RELATIVE_X, 0);
    sr.relative_y = tables.action_field_int(action_id, H_RELATIVE_Y, 0);
    sr.mirrored_x = tables.action_field_int(action_id, H_MIRRORED_X, 0);
    sr.mirrored_y = tables.action_field_int(action_id, H_MIRRORED_Y, 0);
    if (tables.find_action_field(action_id, H_X_POS_EXPR) != nullptr) {
        sr.has_x_expr = true;
        sr.x_expr_value = eval_field_expr(env, tables, holder.owner_entity_id, action_id, H_X_POS_EXPR, context_id, 0);
    }
    if (tables.find_action_field(action_id, H_Y_POS_EXPR) != nullptr) {
        sr.has_y_expr = true;
        sr.y_expr_value = eval_field_expr(env, tables, holder.owner_entity_id, action_id, H_Y_POS_EXPR, context_id, 0);
    }

    (void)cspec.execute(owner_obj, inst_ptr, spawn_cb);
    return ActionDispatchResult::DONE;
}

} // namespace

ActionDispatchResult dispatch_action_start_batch_a(
    ActionHolder& holder, const ActionEnv& env,
    int32_t action_id, int32_t instigator_id, int32_t context_id,
    int32_t cause_x, ActionInstance& out_instance) noexcept {
    const ActionRow* row = get_action_row(env, action_id);
    if (row == nullptr || env.host == nullptr || env.host->tables == nullptr) {
        return ActionDispatchResult::UNHANDLED;
    }
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;

    switch (row->class_type) {
        // ====================================================================
        // [1] Control Flow & Timing Combinators (12)
        // ====================================================================

        // Group.java & Select.java: own start does nothing (work done in scheduled())
        case ACT_GROUP:
        case ACT_SELECT:
            return ActionDispatchResult::DONE;

        // Interval.java @ c82e2d0f
        case ACT_INTERVAL: {
            out_instance.payload.interval.counter_ms =
                tables.action_field_int(action_id, H_START_COUNTER_AT, 0);
            out_instance.payload.interval.repetitions = 0;
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // WithDuration.java & ActionEnabbleHPBarConditionForDuration @ c82e2d0f
        case ACT_WITH_DURATION:
        case ACT_ENABBLE_HP_BAR_CONDITION_FOR_DURATION: {
            const int32_t dur_ms = tables.action_field_int(action_id, H_ACTION_DURATION, 0);
            out_instance.payload.duration.counter_us = 0;
            out_instance.payload.duration.duration_us = static_cast<int64_t>(dur_ms) * 1000;
            out_instance.payload.duration.affected_by_hit_speed =
                tables.action_field_bool(action_id, H_AFFECTED_BY_HIT_SPEED, false) ? 1 : 0;
            out_instance.payload.duration.reset_if_singleton =
                tables.action_field_bool(action_id, H_RESET_TIMER_IF_SINGLETON, false) ? 1 : 0;
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // Filter.java @ c82e2d0f
        case ACT_FILTER: {
            const bool holds =
                eval_field_expr(env, tables, holder.owner_entity_id, action_id, H_CONDITION, context_id, 1) != 0;
            const int32_t branch =
                tables.action_field_ref(action_id, holds ? H_ON_TRUE_ACTION : H_ON_FALSE_ACTION);
            if (branch != INVALID_ROW_INDEX) {
                holder.schedule(env, branch, ACTION_OWN_DELAY, false, instigator_id, context_id);
            }
            return ActionDispatchResult::DONE;
        }

        // WaitToActivate.java @ c82e2d0f
        case ACT_WAIT_TO_ACTIVATE:
            return ActionDispatchResult::STARTED_INSTANCE;

        // FlipFlop.java @ c82e2d0f
        case ACT_FLIP_FLOP: {
            out_instance.payload.flip_flop.timer_ms = 0;
            out_instance.payload.flip_flop.active = 0;
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // RunActionAtHealth.java @ c82e2d0f
        case ACT_RUN_ACTION_AT_HEALTH: {
            out_instance.payload.at_health.next_index = 0;
            const ActionField* pcts = tables.find_action_field(action_id, H_HEALTH_PERCENTAGES);
            const ActionField* acts = tables.find_action_field(action_id, H_ACTIONS);
            const HitPoints* hp =
                host->entity_hit_points != nullptr
                    ? host->entity_hit_points(host->ctx, holder.owner_entity_id)
                    : nullptr;
            const int32_t pct_n = (pcts != nullptr && pcts->type == AFT_INT_LIST) ? pcts->val_b : 0;
            const int32_t act_n = (acts != nullptr && acts->type == AFT_ACTION_LIST) ? acts->val_b : 0;
            if (pct_n <= 0 || pct_n != act_n || hp == nullptr) {
                out_instance.finish();
            }
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // AliveTimer.java @ c82e2d0f
        case ACT_AEO_RUN_ACTION_AT_ALIVE_TIMER: {
            out_instance.payload.alive_timer.index = -1;
            out_instance.payload.alive_timer.count = -1;
            const ActionField* ages = tables.find_action_field(action_id, H_ALIVE_TIME_LIST);
            const ActionField* acts = tables.find_action_field(action_id, H_ACTIONS);
            const int32_t age_n = (ages != nullptr && ages->type == AFT_INT_LIST) ? ages->val_b : 0;
            const int32_t act_n = (acts != nullptr && acts->type == AFT_ACTION_LIST) ? acts->val_b : 0;
            if (age_n <= 0 || age_n != act_n) {
                out_instance.finish();
            }
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // TimerQuest.java @ c82e2d0f
        case ACT_TIMER_QUEST: {
            const int32_t start_at = tables.action_field_int(action_id, H_INTERVAL_START_AT, 0);
            out_instance.payload.timer_quest.progress_ms = start_at > 0 ? start_at : 0;
            out_instance.payload.timer_quest.delay_ms =
                tables.action_field_int(action_id, H_START_TIMER_DELAY, 0);
            out_instance.payload.timer_quest.done = 0;
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // SoulDrain.java @ c82e2d0f
        case ACT_SOUL_DRAIN: {
            const int32_t now_tick = host->battle_tick != nullptr ? host->battle_tick(host->ctx) : 0;
            const int32_t flight_ms = tables.action_field_int(action_id, H_CONSTANT_FLIGHT_DURATION, 0);
            out_instance.payload.soul_drain.end_tick = wrap_add(now_tick, flight_ms / TICK_MS);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ====================================================================
        // [2] Variables & Blackboard Context (5)
        // ====================================================================

        // SetVariable.java @ c82e2d0f
        case ACT_SET_VARIABLE: {
            const int32_t var_key = tables.action_field_ref(action_id, H_VARIABLE);
            if (var_key == ACTION_NO_VARIABLE || holder.owner_entity_id == INVALID_ENTITY_ID) {
                return ActionDispatchResult::DONE;
            }
            if (host->set_variable != nullptr) {
                const int32_t val =
                    eval_field_expr(env, tables, holder.owner_entity_id, action_id, H_VALUE, context_id, 0);
                host->set_variable(host->ctx, holder.owner_entity_id, var_key, val);
            }
            return ActionDispatchResult::DONE;
        }

        // BlackboardSetInt.java @ c82e2d0f
        case ACT_BLACKBOARD_SET_INT: {
            if (host->context_pool == nullptr) {
                return ActionDispatchResult::DONE;
            }
            ActionContext* c = host->context_pool->get(context_id);
            if (c == nullptr) {
                return ActionDispatchResult::DONE;
            }
            const bool to_scratch = tables.action_field_bool(action_id, H_USE_SCRATCH, false);
            const int32_t key = action_field_context_key(tables, action_id, H_KEY, true);
            const int32_t val =
                eval_field_expr(env, tables, holder.owner_entity_id, action_id, H_VALUE, context_id, 0);
            c->write(to_scratch, key, val);
            return ActionDispatchResult::DONE;
        }

        // WriteInstigatorInfoToContext.java @ c82e2d0f
        case ACT_WRITE_INSTIGATOR_INFO_TO_CONTEXT: {
            if (host->context_pool == nullptr || instigator_id == INVALID_ENTITY_ID) {
                return ActionDispatchResult::DONE;
            }
            ActionContext* c = host->context_pool->get(context_id);
            if (c == nullptr) {
                return ActionDispatchResult::DONE;
            }
            const int32_t hp_key = action_field_context_key(tables, action_id, H_HITPOINTS_KEY, false);
            const int32_t shield_key = action_field_context_key(tables, action_id, H_SHIELD_HITPOINTS_KEY, false);
            if (hp_key == ACTION_NO_KEY && shield_key == ACTION_NO_KEY) {
                return ActionDispatchResult::DONE;
            }
            const bool to_scratch = tables.action_field_bool(action_id, H_USE_SCRATCH, false);
            const int32_t level_idx = tables.action_field_int(action_id, H_HITPOINTS_LEVEL_INDEX, -1);
            int32_t hp_val = 0;
            int32_t shield_val = 0;
            if (host->entity_context_hitpoints != nullptr
                && host->entity_context_hitpoints(host->ctx, instigator_id, level_idx, &hp_val, &shield_val)) {
                if (hp_key != ACTION_NO_KEY) {
                    c->write(to_scratch, hp_key, hp_val);
                }
                if (shield_key != ACTION_NO_KEY) {
                    c->write(to_scratch, shield_key, shield_val);
                }
            }
            return ActionDispatchResult::DONE;
        }

        // ContextToVariable.java @ c82e2d0f
        case ACT_CONTEXT_TO_VARIABLE: {
            const int32_t var_key = tables.action_field_ref(action_id, H_OUTPUT_VARIABLE);
            if (var_key == ACTION_NO_VARIABLE
                || holder.owner_entity_id == INVALID_ENTITY_ID
                || host->context_pool == nullptr
                || host->set_variable == nullptr) {
                return ActionDispatchResult::DONE;
            }
            const ActionContext* c = host->context_pool->get(context_id);
            if (c == nullptr) {
                return ActionDispatchResult::DONE;
            }
            const bool from_scratch = tables.action_field_bool(action_id, H_USE_SCRATCH, false);
            const int32_t key = action_field_context_key(tables, action_id, H_BLACKBOARD_KEY, true);
            const int32_t def_val = tables.action_field_int(action_id, H_DEFAULT_VALUE, 0);
            int32_t out_val = def_val;
            if (!c->read_board(from_scratch, key, out_val)) {
                out_val = def_val;
            }
            host->set_variable(host->ctx, holder.owner_entity_id, var_key, out_val);
            return ActionDispatchResult::DONE;
        }

        // WriteResolverResultToContext.java @ c82e2d0f
        case ACT_WRITE_RESOLVER_RESULT_TO_CONTEXT: {
            if (host->context_pool == nullptr) {
                return ActionDispatchResult::DONE;
            }
            ActionContext* c = host->context_pool->get(context_id);
            const int32_t key = action_field_context_key(tables, action_id, H_RESULT_NAME, true);
            if (c == nullptr || key == 0) {
                return ActionDispatchResult::DONE;
            }
            const bool use_scratch = tables.action_field_bool(action_id, H_USE_SCRATCH_BLACKBOARD, false);
            int32_t value = tables.action_field_int(action_id, H_DEFAULT_VALUE, -1);
            const int32_t resolver_id = tables.action_field_ref(action_id, H_RESOLVER);
            if (resolver_id >= 0 && static_cast<size_t>(resolver_id) < tables.target_resolvers.size()) {
                const TargetResolverRow& res = tables.target_resolvers[static_cast<size_t>(resolver_id)];
                ActionResolverCandidate pool[MAX_ENTITIES];
                const int32_t pool_count = collect_resolver_candidates(
                    env, tables, holder.owner_entity_id, res, pool, MAX_ENTITIES);
                const int32_t ox = host->entity_x != nullptr ? host->entity_x(host->ctx, holder.owner_entity_id) : 0;
                const int32_t oy = host->entity_y != nullptr ? host->entity_y(host->ctx, holder.owner_entity_id) : 0;
                const int32_t picked = resolve_pick_index(tables, ox, oy, pool, pool_count, res.strategies);
                if (picked >= 0) {
                    value = pool[picked].entity_id;
                }
            }
            c->write(use_scratch, key, value);
            return ActionDispatchResult::DONE;
        }

        // ====================================================================
        // [3] Routing, Delegation, Filters, Resolvers & Triggers (15)
        // ====================================================================

        // RunOnResolvedObjects.java @ c82e2d0f
        case ACT_RUN_ACTION_ON_RESOLVED_GAME_OBJECTS: {
            const int32_t resolver_id = tables.action_field_ref(action_id, H_RESOLVER);
            const int32_t amount = tables.action_field_int(action_id, H_AMOUNT, 1);
            if (amount < 1
                || resolver_id < 0
                || static_cast<size_t>(resolver_id) >= tables.target_resolvers.size()) {
                return ActionDispatchResult::DONE;
            }
            const TargetResolverRow& res = tables.target_resolvers[static_cast<size_t>(resolver_id)];
            const int32_t act_id = tables.action_field_ref(action_id, H_ACTION);
            const int32_t no_obj_act = tables.action_field_ref(action_id, H_ACTION_IF_NO_OBJECTS_FOUND);
            const bool run_on_self = tables.action_field_bool(action_id, H_RUN_ACTIONS_ON_SELF, false);

            ActionResolverCandidate pool[MAX_ENTITIES];
            const int32_t pool_count = collect_resolver_candidates(
                env, tables, holder.owner_entity_id, res, pool, MAX_ENTITIES);

            if (amount != 1) {
                if (pool_count == 0) {
                    if (no_obj_act != INVALID_ROW_INDEX) {
                        holder.schedule(env, no_obj_act, ACTION_OWN_DELAY, false, holder.owner_entity_id, context_id);
                    }
                    return ActionDispatchResult::DONE;
                }
                if (act_id != INVALID_ROW_INDEX) {
                    const int32_t ox = host->entity_x != nullptr ? host->entity_x(host->ctx, holder.owner_entity_id) : 0;
                    const int32_t oy = host->entity_y != nullptr ? host->entity_y(host->ctx, holder.owner_entity_id) : 0;
                    int32_t ranked[MAX_ENTITIES];
                    const int32_t found_n = resolve_ranked_indices(
                        tables, ox, oy, pool, pool_count, res.strategies, amount, ranked);
                    for (int32_t i = 0; i < found_n; ++i) {
                        const int32_t target_id = pool[ranked[i]].entity_id;
                        if (run_on_self) {
                            holder.schedule(env, act_id, ACTION_OWN_DELAY, false, target_id, context_id);
                        } else if (host->holder_of != nullptr) {
                            if (ActionHolder* th = host->holder_of(host->ctx, target_id)) {
                                th->schedule(env, act_id, ACTION_OWN_DELAY, false, holder.owner_entity_id, context_id);
                            }
                        }
                    }
                }
                return ActionDispatchResult::DONE;
            }

            const int32_t ox = host->entity_x != nullptr ? host->entity_x(host->ctx, holder.owner_entity_id) : 0;
            const int32_t oy = host->entity_y != nullptr ? host->entity_y(host->ctx, holder.owner_entity_id) : 0;
            const int32_t picked = resolve_pick_index(tables, ox, oy, pool, pool_count, res.strategies);
            if (picked < 0) {
                if (no_obj_act != INVALID_ROW_INDEX) {
                    holder.schedule(env, no_obj_act, ACTION_OWN_DELAY, false, holder.owner_entity_id, context_id);
                }
                return ActionDispatchResult::DONE;
            }
            if (act_id != INVALID_ROW_INDEX) {
                const int32_t target_id = pool[picked].entity_id;
                if (run_on_self) {
                    holder.schedule(env, act_id, ACTION_OWN_DELAY, false, target_id, context_id);
                } else if (host->holder_of != nullptr) {
                    if (ActionHolder* th = host->holder_of(host->ctx, target_id)) {
                        th->schedule(env, act_id, ACTION_OWN_DELAY, false, holder.owner_entity_id, context_id);
                    }
                }
            }
            return ActionDispatchResult::DONE;
        }

        // RunOnInstigator.java @ c82e2d0f
        case ACT_RUN_ON_INSTIGATOR: {
            const int32_t act_id = tables.action_field_ref(action_id, H_ACTION_TO_EXECUTE);
            if (instigator_id != INVALID_ENTITY_ID && act_id != INVALID_ROW_INDEX && host->holder_of != nullptr) {
                if (ActionHolder* ih = host->holder_of(host->ctx, instigator_id)) {
                    ih->schedule(env, act_id, ACTION_OWN_DELAY, false, holder.owner_entity_id, INVALID_CONTEXT_ID);
                }
            }
            return ActionDispatchResult::DONE;
        }

        // CardDeployListener.java @ c82e2d0f
        case ACT_ACTIVATE_ON_CARD_DEPLOY: {
            out_instance.payload.card_deploy.total_elixir = 0;
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // RunOnCardDeploy.java @ c82e2d0f
        case ACT_RUN_ON_CARD_DEPLOY:
            return ActionDispatchResult::STARTED_INSTANCE;

        // RunOnMatchingUnitsInGroup.java @ c82e2d0f
        case ACT_RUN_ON_MATCHING_UNITS_IN_GROUP: {
            const int32_t act_id = tables.action_field_ref(action_id, H_ACTION_TO_RUN);
            const int32_t filter_id = tables.action_field_ref(action_id, H_OBJECT_FILTER);
            if (act_id == INVALID_ROW_INDEX
                || host->entity_group_members == nullptr
                || host->holder_of == nullptr) {
                return ActionDispatchResult::DONE;
            }
            int32_t members[MAX_ENTITIES];
            const int32_t n =
                host->entity_group_members(host->ctx, holder.owner_entity_id, members, MAX_ENTITIES);
            if (n < 0) {
                return ActionDispatchResult::DONE;
            }
            for (int32_t i = 0; i < n; ++i) {
                const int32_t mid = members[i];
                const bool pass =
                    filter_id == INVALID_ROW_INDEX
                    || (host->matches_filter != nullptr
                        && host->matches_filter(host->ctx, filter_id, mid, holder.owner_entity_id, true));
                if (pass) {
                    if (ActionHolder* mh = host->holder_of(host->ctx, mid)) {
                        // Exact crforge: delay 0 (not OWN_DELAY), immediate=false, cause=owner, context carried
                        mh->schedule(env, act_id, 0, false, holder.owner_entity_id, context_id);
                    }
                }
            }
            return ActionDispatchResult::DONE;
        }

        // RunIfUnitGroupContains.java @ c82e2d0f
        case ACT_RUN_ACTION_IF_UNIT_GROUP_CONTAINS: {
            if (host->entity_group_members == nullptr) {
                return ActionDispatchResult::DONE;
            }
            int32_t members[MAX_ENTITIES];
            const int32_t n =
                host->entity_group_members(host->ctx, holder.owner_entity_id, members, MAX_ENTITIES);
            if (n < 0) {
                return ActionDispatchResult::DONE;
            }
            const int32_t filter_id = tables.action_field_ref(action_id, H_OBJECT_FILTER);
            bool matched = false;
            for (int32_t i = 0; i < n; ++i) {
                const int32_t mid = members[i];
                if (mid == holder.owner_entity_id) {
                    continue;
                }
                const bool pass =
                    filter_id == INVALID_ROW_INDEX
                    || (host->matches_filter != nullptr
                        && host->matches_filter(host->ctx, filter_id, mid, holder.owner_entity_id, false));
                if (pass) {
                    matched = true;
                    break;
                }
            }
            const int32_t chosen =
                tables.action_field_ref(action_id, matched ? H_ACTION : H_ACTION_IF_NO_MATCH);
            if (chosen != INVALID_ROW_INDEX) {
                holder.schedule(env, chosen, ACTION_OWN_DELAY, false, holder.owner_entity_id, INVALID_CONTEXT_ID);
            }
            return ActionDispatchResult::DONE;
        }

        // RunActionOnShooter.java @ c82e2d0f
        case ACT_RUN_ACTION_ON_SHOOTER: {
            const int32_t act_id = tables.action_field_ref(action_id, H_ACTION_TO_EXECUTE);
            if (act_id == INVALID_ROW_INDEX
                || host->entity_shooter_id == nullptr
                || host->holder_of == nullptr) {
                return ActionDispatchResult::DONE;
            }
            const int32_t shooter_id = host->entity_shooter_id(host->ctx, holder.owner_entity_id);
            if (shooter_id != INVALID_ENTITY_ID) {
                if (ActionHolder* sh = host->holder_of(host->ctx, shooter_id)) {
                    sh->schedule(env, act_id, ACTION_OWN_DELAY, false, holder.owner_entity_id, INVALID_CONTEXT_ID);
                }
            }
            return ActionDispatchResult::DONE;
        }

        // RunIfGameObjectExists.java @ c82e2d0f
        case ACT_RUN_IF_GAME_OBJECT_EXISTS: {
            const int32_t filter_id = tables.action_field_ref(action_id, H_GAME_OBJECT_FILTER);
            if (filter_id == INVALID_ROW_INDEX || host->collect_census == nullptr) {
                return ActionDispatchResult::DONE;
            }
            ActionResolverCandidate found[MAX_ENTITIES];
            const int32_t found_n =
                host->collect_census(host->ctx, holder.owner_entity_id, filter_id, found, MAX_ENTITIES);

            const ActionField* match_f = tables.find_action_field(action_id, H_MATCH_NAME);
            const ActionField* excl_f = tables.find_action_field(action_id, H_EXCLUDE_NAME);
            const int32_t needed = tables.action_field_int(action_id, H_NUM_MATCHES_NEEDED, 1);

            bool is_match = false;
            if (found_n > 0) {
                bool vetoed = false;
                if (excl_f != nullptr) {
                    for (int32_t i = 0; i < found_n; ++i) {
                        if (field_list_contains_unit(
                                tables, excl_f, found[i].unit_global_id, found[i].row_name_sid)) {
                            vetoed = true;
                            break;
                        }
                    }
                }
                if (!vetoed) {
                    if (match_f == nullptr) {
                        is_match = found_n >= (needed > 1 ? needed : 1);
                    } else {
                        int32_t cnt = 0;
                        for (int32_t i = 0; i < found_n; ++i) {
                            if (field_list_contains_unit(
                                    tables, match_f, found[i].unit_global_id, found[i].row_name_sid)) {
                                ++cnt;
                            }
                            if (cnt >= needed) {
                                is_match = true;
                                break;
                            }
                        }
                    }
                }
            }

            const int32_t chosen = tables.action_field_ref(
                action_id, is_match ? H_ACTION_TO_RUN : H_ACTION_TO_RUN_IF_NO_MATCH);
            if (chosen != INVALID_ROW_INDEX) {
                holder.schedule(env, chosen, ACTION_OWN_DELAY, false, holder.owner_entity_id, INVALID_CONTEXT_ID);
            }
            return ActionDispatchResult::DONE;
        }

        // RunActionOnTroopDestroyed.java @ c82e2d0f
        case ACT_RUN_ACTION_ON_TROOP_DESTROYED: {
            out_instance.flags = 1u; // listening = true
            out_instance.payload.troop_destroyed.spawned_count = 0;
            if (host->set_troop_destroyed_listening != nullptr) {
                host->set_troop_destroyed_listening(host->ctx, holder.owner_entity_id, true);
            }
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // RunOnAttached.java @ c82e2d0f
        case ACT_RUN_ON_ATTACHED: {
            const int32_t act_id = tables.action_field_ref(action_id, H_ACTION_TO_RUN);
            if (act_id == INVALID_ROW_INDEX
                || host->entity_attached_children == nullptr
                || host->holder_of == nullptr) {
                return ActionDispatchResult::DONE;
            }
            int32_t riders[MAX_ENTITIES];
            const int32_t n =
                host->entity_attached_children(host->ctx, holder.owner_entity_id, riders, MAX_ENTITIES);
            for (int32_t i = 0; i < n; ++i) {
                if (ActionHolder* rh = host->holder_of(host->ctx, riders[i])) {
                    rh->schedule(env, act_id, ACTION_OWN_DELAY, false, instigator_id, INVALID_CONTEXT_ID);
                }
            }
            return ActionDispatchResult::DONE;
        }

        // RunIfInstigatorMatches.java @ c82e2d0f
        case ACT_RUN_IF_INSTIGATOR_MATCHES: {
            if (instigator_id == INVALID_ENTITY_ID) {
                return ActionDispatchResult::DONE;
            }
            const int32_t filter_id = tables.action_field_ref(action_id, H_GAME_OBJECT_FILTER);
            bool matches = true;
            if (filter_id != INVALID_ROW_INDEX) {
                matches = host->matches_filter != nullptr
                       && host->matches_filter(host->ctx, filter_id, instigator_id, holder.owner_entity_id, true);
            }
            if (matches) {
                const ActionField* match_f = tables.find_action_field(action_id, H_MATCH_NAME);
                if (match_f != nullptr) {
                    const int32_t gid =
                        host->entity_unit_global_id != nullptr
                            ? host->entity_unit_global_id(host->ctx, instigator_id)
                            : ACTION_NO_UNIT_ROW;
                    matches = field_list_contains_unit(tables, match_f, gid, INVALID_STRING_ID);
                }
            }
            const int32_t chosen = tables.action_field_ref(
                action_id, matches ? H_ACTION_TO_RUN : H_ACTION_TO_RUN_IF_NO_MATCH);
            if (chosen != INVALID_ROW_INDEX) {
                holder.schedule(env, chosen, ACTION_OWN_DELAY, false, holder.owner_entity_id, INVALID_CONTEXT_ID);
            }
            if (host->on_instigator_checked != nullptr) {
                host->on_instigator_checked(
                    host->ctx, holder.owner_entity_id, action_id, instigator_id, chosen);
            }
            return ActionDispatchResult::DONE;
        }

        // FilterByEnemy.java @ c82e2d0f
        case ACT_FILTER_BY_ENEMY: {
            if (instigator_id == INVALID_ENTITY_ID || host->entity_team == nullptr) {
                return ActionDispatchResult::DONE;
            }
            const bool same =
                host->entity_team(host->ctx, holder.owner_entity_id)
                == host->entity_team(host->ctx, instigator_id);
            const int32_t chosen = tables.action_field_ref(
                action_id, same ? H_IS_SAME_TEAM_ACTION : H_IS_ENEMY_ACTION);
            if (host->on_filtered_by_team != nullptr) {
                host->on_filtered_by_team(
                    host->ctx, holder.owner_entity_id, action_id, instigator_id, same, chosen);
            }
            if (chosen != INVALID_ROW_INDEX) {
                holder.schedule(env, chosen, ACTION_OWN_DELAY, false, holder.owner_entity_id, INVALID_CONTEXT_ID);
            }
            return ActionDispatchResult::DONE;
        }

        // RunActionOnInstigatorDeath.java @ c82e2d0f
        case ACT_RUN_ACTION_ON_INSTIGATOR_DEATH: {
            if (instigator_id == INVALID_ENTITY_ID) {
                return ActionDispatchResult::DONE;
            }
            out_instance.payload.on_instigator_death.watched_instigator_id = instigator_id;
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // RunActionOnObjectsInContext.java @ c82e2d0f
        case ACT_RUN_ACTION_ON_OBJECTS_IN_CONTEXT: {
            if (host->context_pool == nullptr || host->holder_of == nullptr) {
                return ActionDispatchResult::DONE;
            }
            const ActionContext* c = host->context_pool->get(context_id);
            if (c == nullptr) {
                return ActionDispatchResult::DONE;
            }
            const bool use_scratch = tables.action_field_bool(action_id, H_USE_SCRATCH, false);
            const int32_t key = action_field_context_key(tables, action_id, H_KEY, true);
            const int32_t act_id = tables.action_field_ref(action_id, H_ACTION_TO_EXECUTE);
            if (act_id == INVALID_ROW_INDEX) {
                return ActionDispatchResult::DONE;
            }
            const int32_t* ids_ptr = nullptr;
            const int32_t n = c->read_objects(use_scratch, key, ids_ptr);
            if (n <= 0 || ids_ptr == nullptr) {
                return ActionDispatchResult::DONE;
            }
            int32_t snapshot[MAX_CTX_MAIN_OBJ_IDS];
            const int32_t copy_n = n < MAX_CTX_MAIN_OBJ_IDS ? n : MAX_CTX_MAIN_OBJ_IDS;
            std::memcpy(snapshot, ids_ptr, static_cast<size_t>(copy_n) * sizeof(int32_t));
            for (int32_t i = 0; i < copy_n; ++i) {
                const int32_t tid = snapshot[i];
                if (host->is_live_object != nullptr && !host->is_live_object(host->ctx, tid)) {
                    continue;
                }
                if (ActionHolder* th = host->holder_of(host->ctx, tid)) {
                    th->schedule(env, act_id, ACTION_OWN_DELAY, false, holder.owner_entity_id, context_id);
                }
            }
            return ActionDispatchResult::DONE;
        }

        // ClaimLocksOnResolvedObjects.java @ c82e2d0f
        case ACT_CLAIM_LOCKS_ON_RESOLVED_GAME_OBJECTS: {
            if (host->context_pool == nullptr) {
                return ActionDispatchResult::DONE;
            }
            ActionContext* c = host->context_pool->get(context_id);
            if (c == nullptr) {
                return ActionDispatchResult::DONE;
            }
            const int32_t resolver_id = tables.action_field_ref(action_id, H_RESOLVER);
            if (resolver_id < 0 || static_cast<size_t>(resolver_id) >= tables.target_resolvers.size()) {
                return ActionDispatchResult::DONE;
            }
            const TargetResolverRow& res = tables.target_resolvers[static_cast<size_t>(resolver_id)];
            const int32_t result_key = action_field_context_key(tables, action_id, H_RESULT_KEY, true);
            const bool append = tables.action_field_bool(action_id, H_APPEND, true);
            const int32_t amount = tables.action_field_int(action_id, H_AMOUNT, 1);
            const int32_t priority = tables.action_field_int(action_id, H_LOCK_PRIORITY, 1);

            c->prepare_object_list(false, result_key, !append);
            ActionResolverCandidate pool[MAX_ENTITIES];
            const int32_t pool_count = collect_resolver_candidates(
                env, tables, holder.owner_entity_id, res, pool, MAX_ENTITIES);
            const int32_t ox = host->entity_x != nullptr ? host->entity_x(host->ctx, holder.owner_entity_id) : 0;
            const int32_t oy = host->entity_y != nullptr ? host->entity_y(host->ctx, holder.owner_entity_id) : 0;
            int32_t ranked[MAX_ENTITIES];
            const int32_t found_n = resolve_ranked_indices(
                tables, ox, oy, pool, pool_count, res.strategies, amount, ranked);
            const int32_t duration_ms = eval_field_expr(
                env, tables, holder.owner_entity_id, action_id, H_LOCK_DURATION_EXPRESSION, context_id, 1000);
            for (int32_t i = 0; i < found_n; ++i) {
                const int32_t tid = pool[ranked[i]].entity_id;
                if (host->request_target_lock != nullptr
                    && host->request_target_lock(
                        host->ctx, holder.owner_entity_id, tid, ACTION_CLAIM_LOCK_CHANNEL, priority, duration_ms)) {
                    c->append_object_id(false, result_key, tid);
                }
            }
            return ActionDispatchResult::DONE;
        }

        // ====================================================================
        // [4] Combat, Health, Damage, Heal, Pushback & Unit State (15)
        // ====================================================================

        // SetAttackSequenceIndex.java @ c82e2d0f
        case ACT_SET_ATTACK_SEQUENCE_INDEX: {
            const int32_t idx = tables.action_field_int(action_id, H_ATTACK_INDEX, 0);
            const bool even_disabled = tables.action_field_bool(action_id, H_SET_EVEN_IF_COMBAT_DISABLED, false);
            const bool reset_hip = tables.action_field_bool(action_id, H_RESET_REAL_HIT_STARTED, false);
            if (host->set_attack_sequence_index != nullptr) {
                host->set_attack_sequence_index(host->ctx, holder.owner_entity_id, idx, even_disabled);
            }
            if (reset_hip && host->reset_hit_in_progress != nullptr) {
                host->reset_hit_in_progress(host->ctx, holder.owner_entity_id, even_disabled);
            }
            return ActionDispatchResult::DONE;
        }

        // ChangeGameObjectData.java @ c82e2d0f
        case ACT_CHANGE_GAME_OBJECT_DATA: {
            const int32_t new_proj = tables.action_field_ref(action_id, H_NEW_PROJECTILE_DATA);
            if (new_proj != INVALID_ROW_INDEX) {
                if (host->change_projectile_data != nullptr) {
                    host->change_projectile_data(host->ctx, holder.owner_entity_id, new_proj);
                }
            } else {
                const int32_t new_unit = tables.action_field_ref(action_id, H_NEW_CHARACTER_DATA);
                const bool reset_target = tables.action_field_bool(action_id, H_RESET_TARGET, false);
                if (new_unit != INVALID_ROW_INDEX && host->change_character_data != nullptr) {
                    host->change_character_data(host->ctx, holder.owner_entity_id, new_unit, reset_target);
                }
            }
            return ActionDispatchResult::DONE;
        }

        // TakeDamage.java @ c82e2d0f
        case ACT_TAKE_DAMAGE: {
            const HitPoints* hp =
                host->entity_hit_points != nullptr
                    ? host->entity_hit_points(host->ctx, holder.owner_entity_id)
                    : nullptr;
            if (hp == nullptr || host->queue_action_damage == nullptr) {
                return ActionDispatchResult::DONE;
            }
            const int32_t dt_id = tables.action_field_ref(action_id, H_DAMAGE);
            const int32_t added =
                eval_field_expr(env, tables, holder.owner_entity_id, action_id, H_ADDED_DAMAGE, context_id, 0);
            host->queue_action_damage(host->ctx, holder.owner_entity_id, instigator_id, dt_id, added);
            return ActionDispatchResult::DONE;
        }

        // DealDamage.java @ c82e2d0f
        case ACT_DEAL_DAMAGE: {
            if (holder.owner_entity_id != INVALID_ENTITY_ID && host->queue_typed_hit != nullptr) {
                const int32_t amount = tables.action_field_int(action_id, H_BASE_DAMAGE_AMOUNT, 0);
                const int32_t dt_id = tables.action_field_ref(action_id, H_BASE_DAMAGE_TYPE);
                host->queue_typed_hit(host->ctx, holder.owner_entity_id, instigator_id, amount, dt_id);
            }
            return ActionDispatchResult::DONE;
        }

        // Kill.java @ c82e2d0f
        case ACT_KILL: {
            if (holder.owner_entity_id == INVALID_ENTITY_ID) {
                return ActionDispatchResult::DONE;
            }
            if (host->entity_is_area_effect != nullptr
                && host->entity_is_area_effect(host->ctx, holder.owner_entity_id)) {
                return ActionDispatchResult::DONE;
            }
            const HitPoints* hp =
                host->entity_hit_points != nullptr
                    ? host->entity_hit_points(host->ctx, holder.owner_entity_id)
                    : nullptr;
            if (hp == nullptr) {
                return ActionDispatchResult::DONE;
            }
            const int32_t on_kill = tables.action_field_ref(action_id, H_ON_KILL_ACTION);
            if (on_kill != INVALID_ROW_INDEX) {
                holder.schedule(env, on_kill, ACTION_OWN_DELAY, false, holder.owner_entity_id, INVALID_CONTEXT_ID);
            }
            if (host->kill_by != nullptr) {
                host->kill_by(host->ctx, holder.owner_entity_id, instigator_id);
            }
            return ActionDispatchResult::DONE;
        }

        // SetCharacterLevel.java @ c82e2d0f
        case ACT_SET_CHARACTER_LEVEL: {
            const bool on_parent = tables.action_field_bool(action_id, H_EXECUTE_ON_PARENT, false);
            const int32_t target_id = on_parent ? holder.owner_entity_id : instigator_id;
            if (target_id == INVALID_ENTITY_ID
                || host->entity_packed_level == nullptr
                || host->change_level == nullptr) {
                return ActionDispatchResult::DONE;
            }
            if (host->entity_alive != nullptr && !host->entity_alive(host->ctx, target_id)) {
                return ActionDispatchResult::DONE;
            }
            const ActionField* expr_f = tables.find_action_field(action_id, H_RELATIVE_LEVEL_ADJ_EXPR);
            if (expr_f != nullptr) {
                if (host->entity_is_character != nullptr && !host->entity_is_character(host->ctx, target_id)) {
                    return ActionDispatchResult::DONE;
                }
                const int32_t cur = host->entity_packed_level(host->ctx, target_id);
                const int32_t delta =
                    eval_field_expr(env, tables, holder.owner_entity_id, action_id, H_RELATIVE_LEVEL_ADJ_EXPR, context_id, 0);
                int32_t steps = wrap_add(static_cast<int32_t>(static_cast<int8_t>(cur)), delta);
                if (steps < 0) steps = 0;
                if (steps > 99) steps = 99;
                host->change_level(host->ctx, target_id, (cur & ~0xff) | steps);
                return ActionDispatchResult::DONE;
            }
            const int32_t cur = host->entity_packed_level(host->ctx, target_id);
            const int32_t rel_adj = tables.action_field_int(action_id, H_RELATIVE_LEVEL_ADJ, 0);
            int32_t steps = 0;
            if (rel_adj != 0) {
                steps = wrap_add(cur, rel_adj) & 0xff;
            } else {
                const int32_t abs_lvl = tables.action_field_int(action_id, H_ABSOLUTE_LEVEL_TO_SET, 1);
                steps = wrap_add(abs_lvl, ~(cur >> 8)) & 0xff;
            }
            host->change_level(host->ctx, target_id, (cur & ~0xff) | steps);
            return ActionDispatchResult::DONE;
        }

        // Heal.java @ c82e2d0f (Client-17 queued HealData + BaseValue, fallback immediate Value)
        case ACT_HEAL: {
            HitPoints* hp =
                host->entity_hit_points != nullptr
                    ? host->entity_hit_points(host->ctx, holder.owner_entity_id)
                    : nullptr;
            if (hp == nullptr) {
                return ActionDispatchResult::DONE;
            }
            const int32_t heal_type_id = tables.action_field_ref(action_id, H_HEAL_DATA);
            if (heal_type_id != INVALID_ROW_INDEX) {
                const int32_t added =
                    eval_field_expr(env, tables, holder.owner_entity_id, action_id, H_BASE_VALUE, context_id, 0);
                if (host->queue_heal != nullptr) {
                    host->queue_heal(host->ctx, holder.owner_entity_id, instigator_id, heal_type_id, added);
                }
            } else {
                const int32_t val =
                    eval_field_expr(env, tables, holder.owner_entity_id, action_id, H_VALUE, context_id, 0);
                const int32_t over_heal = tables.action_field_int(action_id, H_MAX_OVER_HEAL_PERCENT, 0);
                const bool is_king =
                    host->entity_is_king_tower != nullptr
                    && host->entity_is_king_tower(host->ctx, holder.owner_entity_id);
                Healing::heal(*hp, val, over_heal, is_king);
            }
            return ActionDispatchResult::DONE;
        }

        // Hide.java @ c82e2d0f
        case ACT_HIDE: {
            if (instigator_id == INVALID_ENTITY_ID) {
                return ActionDispatchResult::DONE;
            }
            out_instance.payload.hide.hider_id = instigator_id;
            out_instance.payload.hide.time_ms = 0;
            out_instance.payload.hide.duration_ms = tables.action_field_int(action_id, H_DURATION, 0);
            out_instance.payload.hide.stop_when_hider_dies =
                tables.action_field_bool(action_id, H_STOP_WHEN_HIDER_DIES, true) ? 1 : 0;
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // Knockback.java + KnockbackRun.java @ c82e2d0f
        case ACT_KNOCKBACK: {
            const int32_t duration_ms = tables.action_field_int(action_id, H_DURATION, 0);
            const int32_t top_height = tables.action_field_int(action_id, H_HEIGHT, 0);
            const int32_t landing_act = tables.action_field_ref(action_id, H_ACTION_ON_LANDING);
            const bool pass_inst = tables.action_field_bool(action_id, H_PASS_INSTIGATOR_TO_LANDING, false);

            if (host->entity_in_the_air != nullptr
                && host->entity_in_the_air(host->ctx, holder.owner_entity_id)
                && host->put_down_in_air != nullptr) {
                host->put_down_in_air(host->ctx, holder.owner_entity_id);
            }
            out_instance.add_tags(tables.entity_flags.ability_postponed);
            out_instance.payload.knockback.counter_ms = duration_ms;
            out_instance.payload.knockback.height = 0;
            out_instance.payload.knockback.duration_ms = duration_ms;
            out_instance.payload.knockback.top_height = top_height;
            out_instance.payload.knockback.kept_instigator_id = pass_inst ? instigator_id : INVALID_ENTITY_ID;
            out_instance.payload.knockback.pass_instigator = pass_inst ? 1 : 0;
            out_instance.payload.knockback.landing_action_id = landing_act;

            if (host->start_layering != nullptr) {
                host->start_layering(host->ctx, holder.owner_entity_id);
            }
            if (host->raise_watched_tags != nullptr) {
                host->raise_watched_tags(
                    host->ctx,
                    holder.owner_entity_id,
                    tables.entity_flags.force_is_air | tables.entity_flags.disable_physical);
            }
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ResetPath.java @ c82e2d0f
        case ACT_RESET_PATH: {
            if (host->reset_path != nullptr) {
                host->reset_path(host->ctx, holder.owner_entity_id);
            }
            return ActionDispatchResult::DONE;
        }

        // SetShield.java @ c82e2d0f
        case ACT_SET_SHIELD: {
            HitPoints* hp =
                host->entity_hit_points != nullptr
                    ? host->entity_hit_points(host->ctx, holder.owner_entity_id)
                    : nullptr;
            const int32_t shield_max = hp != nullptr ? hp->shield_maximum : 0;
            if (shield_max < 1) {
                return ActionDispatchResult::DONE;
            }
            int32_t pct = tables.action_field_int(action_id, H_SHIELD_PERCENT, 0);
            if (pct < 0) pct = 0;
            if (pct > 100) pct = 100;
            hp->shield = fixed::div(wrap_mul(pct, shield_max), 100);
            return ActionDispatchResult::DONE;
        }

        // DoPushbackFromInstigator.java + PushbackFromInstigatorRun.java @ c82e2d0f
        case ACT_DO_PUSHBACK_FROM_INSTIGATOR: {
            if (instigator_id == INVALID_ENTITY_ID) {
                return ActionDispatchResult::DONE;
            }
            const int32_t delay_ms = tables.action_field_int(action_id, H_PUSHBACK_DELAY, 0);
            const int32_t now_tick = host->battle_tick != nullptr ? host->battle_tick(host->ctx) : 0;
            out_instance.cause_x = cause_x;
            out_instance.payload.pushback_instigator.due_tick = wrap_add(now_tick, delay_ms / TICK_MS);
            out_instance.payload.pushback_instigator.cause_gone = 0;
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // SetInstantHit.java @ c82e2d0f
        case ACT_SET_INSTANT_HIT: {
            if (host->set_instant_hit != nullptr) {
                host->set_instant_hit(host->ctx, holder.owner_entity_id);
            }
            return ActionDispatchResult::DONE;
        }

        // ResetTarget.java @ c82e2d0f
        case ACT_RESET_TARGET: {
            if (host->reset_target != nullptr) {
                host->reset_target(host->ctx, holder.owner_entity_id);
            }
            return ActionDispatchResult::DONE;
        }

        // OverrideProjectileSpeed.java @ c82e2d0f
        case ACT_OVERRIDE_PROJECTILE_SPEED: {
            if (holder.owner_entity_id != INVALID_ENTITY_ID && host->override_projectile_speed != nullptr) {
                const int32_t spd =
                    eval_field_expr(env, tables, holder.owner_entity_id, action_id, H_SPEED_OVERRIDE, context_id, 0);
                host->override_projectile_speed(host->ctx, holder.owner_entity_id, spd);
            }
            return ActionDispatchResult::DONE;
        }

        // ====================================================================
        // [5] Spawning, Cloning & Core Abilities (10)
        // ====================================================================

        case ACT_SPAWN:
        case ACT_SPAWN_TO_LOCATION:
            return start_spawn_action(holder, env, *row, action_id, instigator_id, context_id);

        // OverrideAbilityButtonState.java @ c82e2d0f
        case ACT_OVERRIDE_ABILITY_BUTTON_STATE: {
            const int32_t champ_unit = tables.action_field_ref(action_id, H_CHAMPION_CHARACTER_DATA);
            const ActionField* sf = tables.find_action_field(action_id, H_STATE_TO_SET);
            const int32_t state =
                (sf != nullptr && sf->type == AFT_STRING && !tables.str(sf->val_a).empty())
                    ? champion_button_state::from_name(tables.str(sf->val_a))
                    : 0;
            const bool reset_charges = tables.action_field_bool(action_id, H_RESET_CHARGES, false);
            const bool persistent = tables.action_field_bool(action_id, H_PERSISTENT, true);
            if (host->override_ability_button != nullptr && champ_unit != INVALID_ROW_INDEX) {
                host->override_ability_button(
                    host->ctx, holder.owner_entity_id, champ_unit, state, reset_charges, true);
            }
            return persistent ? ActionDispatchResult::STARTED_INSTANCE : ActionDispatchResult::DONE;
        }

        // AbilityDelivered.java @ c82e2d0f
        case ACT_ABILITY_DELIVERED: {
            if (holder.owner_entity_id != INVALID_ENTITY_ID && host->ability_delivered != nullptr) {
                host->ability_delivered(host->ctx, holder.owner_entity_id);
            }
            return ActionDispatchResult::DONE;
        }

        // SpawnResetableAreaEffect.java + ResetableAreaEffectRun.java @ c82e2d0f
        case ACT_SPAWN_RESETABLE_AEO: {
            const int32_t aoe_id = tables.action_field_ref(action_id, H_AEO);
            const int32_t ox = tables.action_field_int(action_id, H_OFFSET_X, 0);
            const int32_t oy = tables.action_field_int(action_id, H_OFFSET_Y, 0);
            const int32_t stay = tables.action_field_int(action_id, H_STAY_ALIVE_AFTER_PARENT_DIES, -1);
            int32_t spawned_id = INVALID_ENTITY_ID;
            if (host->spawn_resetable_aoe != nullptr && aoe_id != INVALID_ROW_INDEX) {
                spawned_id = host->spawn_resetable_aoe(host->ctx, holder.owner_entity_id, aoe_id, ox, oy);
            }
            out_instance.payload.resetable_aoe.aoe_entity_id =
                spawned_id != INVALID_ENTITY_ID ? spawned_id : -1;
            out_instance.payload.resetable_aoe.stay_ms = stay;
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // Clone.java @ c82e2d0f
        case ACT_CLONE: {
            if (holder.owner_entity_id == INVALID_ENTITY_ID
                || host->may_be_cloned == nullptr
                || !host->may_be_cloned(host->ctx, holder.owner_entity_id, instigator_id)) {
                return ActionDispatchResult::DONE;
            }
            const int32_t on_cloned = tables.action_field_ref(action_id, H_ON_CLONED_ACTION);
            if (on_cloned != INVALID_ROW_INDEX) {
                holder.schedule(env, on_cloned, ACTION_OWN_DELAY, false, instigator_id, INVALID_CONTEXT_ID);
            }
            int32_t dur = tables.action_field_int(action_id, H_CLONE_DURATION, 0);
            if (dur == 0) {
                dur = ACTION_CLONE_DEFAULT_DURATION_MS;
            }
            if (host->make_clone != nullptr) {
                host->make_clone(host->ctx, holder.owner_entity_id, instigator_id, dur);
            }
            return ActionDispatchResult::DONE;
        }

        // ProjectileDeflected.java @ c82e2d0f
        case ACT_PROJECTILE_DEFLECTED: {
            if (host->projectile_deflected != nullptr) {
                host->projectile_deflected(host->ctx, holder.owner_entity_id, instigator_id);
            }
            return ActionDispatchResult::DONE;
        }

        // UseAbility.java @ c82e2d0f
        case ACT_USE_ABILITY: {
            if (holder.owner_entity_id != INVALID_ENTITY_ID && host->use_ability != nullptr) {
                host->use_ability(host->ctx, holder.owner_entity_id);
            }
            return ActionDispatchResult::DONE;
        }

        // ReadyChampionAbility.java @ c82e2d0f
        case ACT_READY_CHAMPION_ABILITY: {
            const bool force_cd = tables.action_field_bool(action_id, H_FORCE_COOLDOWN, false);
            if (host->ready_champion_ability != nullptr) {
                host->ready_champion_ability(host->ctx, holder.owner_entity_id, force_cd);
            }
            return ActionDispatchResult::DONE;
        }

        // ChampionAbility.java @ c82e2d0f
        case ACT_CHAMPION_ABILITY_DATA: {
            const bool allow_dyn = tables.action_field_bool(action_id, H_ALLOW_DYNAMIC_REASSIGNMENTS, true);
            int32_t slot_index = 0;
            if (host->register_champion_slot != nullptr) {
                if (!host->register_champion_slot(host->ctx, holder.owner_entity_id, allow_dyn, &slot_index)) {
                    return ActionDispatchResult::DONE;
                }
            }
            out_instance.payload.champion_slot.slot_index = slot_index;
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ====================================================================
        // [6] Inert / Visual-Only Actions (10) — InertAction.java / PlayAnimationIfHasTarget.java
        // ====================================================================

        case ACT_PLAY_EFFECT:
            return row->is_lasting_effect ? ActionDispatchResult::STARTED_INSTANCE : ActionDispatchResult::DONE;

        case ACT_PLAY_ANIMATION_IF_HAS_TARGET:
        case ACT_RUN_ACTION_ON_CALLBACK_WITH_THRESHOLD:
            return ActionDispatchResult::STARTED_INSTANCE;

        case ACT_RUN_FORCED_ANIMATION_ONCE:
        case ACT_SET_ANIMATION_MODIFIER:
        case ACT_STOP_FORCED_ANIMATION:
        case ACT_CHAMPION_LOGIC_ABILITY_BUTTON_ANIMATOR_DATA:
        case ACT_ANIMATOR_LAYER:
        case ACT_ADD_HEALTH_BAR_PART:
        case ACT_VISUAL_ACTION_GROUP:
            return ActionDispatchResult::DONE;

        default:
            return ActionDispatchResult::UNHANDLED;
    }
}

// ============================================================================
// BATCH A — update() Dispatch
// ============================================================================

void dispatch_action_update_batch_a(
    ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    if (env.host == nullptr || env.host->tables == nullptr) {
        return;
    }
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;

    switch (inst.class_type) {
        // WithDuration.java @ c82e2d0f
        case ACT_WITH_DURATION:
        case ACT_ENABBLE_HP_BAR_CONDITION_FOR_DURATION: {
            if (inst.payload.duration.counter_us >= inst.payload.duration.duration_us) {
                inst.finish();
            } else if (inst.payload.duration.affected_by_hit_speed != 0) {
                const int32_t pct =
                    host->entity_hit_speed_scale != nullptr
                        ? host->entity_hit_speed_scale(host->ctx, holder.owner_entity_id, 100)
                        : 100;
                inst.payload.duration.counter_us += static_cast<int64_t>(pct) * 500;
            } else {
                inst.payload.duration.counter_us += 50000;
            }
            return;
        }

        // Interval.java @ c82e2d0f
        case ACT_INTERVAL: {
            const TagMask pause_mask = action_field_tag_mask(tables, inst.action_id, H_PAUSE_TAG);
            if (!pause_mask.empty() && host->entity_tags != nullptr) {
                if (host->entity_tags(host->ctx, holder.owner_entity_id).any(pause_mask)) {
                    return;
                }
            }
            const int32_t max_reps =
                tables.action_field_int(inst.action_id, H_MAX_REPETITIONS, ACTION_INTERVAL_NO_LIMIT);
            if (max_reps != ACTION_INTERVAL_NO_LIMIT && inst.payload.interval.repetitions >= max_reps) {
                inst.finish();
                return;
            }
            int32_t rate = ACTION_INTERVAL_USUAL_RATE;
            if (tables.action_field_bool(inst.action_id, H_AFFECTED_BY_HIT_SPEED, false)) {
                rate = host->entity_hit_speed_scale != nullptr
                           ? host->entity_hit_speed_scale(host->ctx, holder.owner_entity_id, ACTION_INTERVAL_USUAL_RATE)
                           : ACTION_INTERVAL_USUAL_RATE;
            } else if (tables.action_field_bool(inst.action_id, H_AFFECTED_BY_SPAWN_SPEED, false)) {
                rate = host->entity_spawn_rate != nullptr
                           ? host->entity_spawn_rate(host->ctx, holder.owner_entity_id)
                           : ACTION_INTERVAL_USUAL_RATE;
            }
            if (rate < 1) {
                return;
            }
            inst.payload.interval.counter_ms = wrap_sub(inst.payload.interval.counter_ms, rate / 2);
            if (inst.payload.interval.counter_ms <= 0) {
                const int32_t interval_ms = tables.action_field_int(inst.action_id, H_INTERVAL, 0);
                inst.payload.interval.counter_ms = wrap_add(inst.payload.interval.counter_ms, interval_ms);
                const int32_t act_id = tables.action_field_ref(inst.action_id, H_ACTION_TO_EXECUTE);
                if (act_id != INVALID_ROW_INDEX) {
                    holder.schedule(
                        env, act_id, ACTION_OWN_DELAY, false, holder.owner_entity_id, inst.context_id);
                }
                ++inst.payload.interval.repetitions;
            }
            return;
        }

        // WaitToActivate.java @ c82e2d0f
        case ACT_WAIT_TO_ACTIVATE: {
            const bool holds =
                eval_field_expr(env, tables, holder.owner_entity_id, inst.action_id, H_CONDITION, inst.context_id, 0) != 0;
            if (holds) {
                const int32_t act_id = tables.action_field_ref(inst.action_id, H_ON_ACTIVATE_ACTION);
                if (act_id != INVALID_ROW_INDEX) {
                    holder.schedule(
                        env, act_id, ACTION_OWN_DELAY, false, holder.owner_entity_id, inst.context_id);
                }
                inst.finish();
            }
            return;
        }

        // FlipFlop.java @ c82e2d0f
        case ACT_FLIP_FLOP: {
            const bool holds =
                eval_field_expr(env, tables, holder.owner_entity_id, inst.action_id, H_CONDITION, inst.context_id, 0) != 0;
            const bool active = inst.payload.flip_flop.active != 0;
            if (holds == active) {
                inst.payload.flip_flop.timer_ms = 0;
                return;
            }
            inst.payload.flip_flop.timer_ms += TICK_MS;
            const int32_t threshold = tables.action_field_int(
                inst.action_id, active ? H_DEACTIVATION_TIME : H_ACTIVATION_TIME, 0);
            if (inst.payload.flip_flop.timer_ms >= threshold) {
                const bool now_active = !active;
                inst.payload.flip_flop.active = now_active ? 1 : 0;
                inst.payload.flip_flop.timer_ms = 0;
                const int32_t turned = tables.action_field_ref(
                    inst.action_id, now_active ? H_ON_ACTIVATED_ACTION : H_ON_DEACTIVATED_ACTION);
                if (turned != INVALID_ROW_INDEX) {
                    holder.schedule(env, turned, ACTION_OWN_DELAY, false, INVALID_ENTITY_ID, INVALID_CONTEXT_ID);
                }
            }
            return;
        }

        // RunActionAtHealth.java @ c82e2d0f
        case ACT_RUN_ACTION_AT_HEALTH: {
            const HitPoints* hp =
                host->entity_hit_points != nullptr
                    ? host->entity_hit_points(host->ctx, holder.owner_entity_id)
                    : nullptr;
            const ActionField* pcts_f = tables.find_action_field(inst.action_id, H_HEALTH_PERCENTAGES);
            const ActionField* acts_f = tables.find_action_field(inst.action_id, H_ACTIONS);
            if (hp == nullptr
                || pcts_f == nullptr || pcts_f->type != AFT_INT_LIST
                || acts_f == nullptr || acts_f->type != AFT_ACTION_LIST) {
                inst.finish();
                return;
            }
            const int32_t* pcts = tables.ints_ptr(Slice{pcts_f->val_a, pcts_f->val_b});
            const int32_t* acts = tables.ids_ptr(Slice{acts_f->val_a, acts_f->val_b});
            int32_t idx = inst.payload.at_health.next_index;
            while (idx < pcts_f->val_b
                   && wrap_mul(pcts[idx], hp->maximum) >= wrap_mul(hp->hit_points, 100)) {
                const int32_t act_id = acts[idx];
                if (act_id != INVALID_ROW_INDEX) {
                    holder.schedule(
                        env, act_id, ACTION_OWN_DELAY, false, holder.owner_entity_id, INVALID_CONTEXT_ID);
                }
                ++idx;
            }
            inst.payload.at_health.next_index = idx;
            if (idx >= pcts_f->val_b) {
                inst.finish();
            }
            return;
        }

        // AliveTimer.java @ c82e2d0f
        case ACT_AEO_RUN_ACTION_AT_ALIVE_TIMER: {
            const ActionField* ages_f = tables.find_action_field(inst.action_id, H_ALIVE_TIME_LIST);
            const ActionField* acts_f = tables.find_action_field(inst.action_id, H_ACTIONS);
            if (ages_f == nullptr || ages_f->type != AFT_INT_LIST
                || acts_f == nullptr || acts_f->type != AFT_ACTION_LIST) {
                inst.finish();
                return;
            }
            const int32_t* ages = tables.ints_ptr(Slice{ages_f->val_a, ages_f->val_b});
            const int32_t* acts = tables.ids_ptr(Slice{acts_f->val_a, acts_f->val_b});
            const int32_t n = ages_f->val_b;
            const int32_t previous = inst.payload.alive_timer.index;
            inst.payload.alive_timer.index = -1;
            const int32_t now =
                host->entity_age_ms != nullptr ? host->entity_age_ms(host->ctx, holder.owner_entity_id) : 0;
            int32_t found = -1;
            if (n >= 1 && now >= ages[0]) {
                int32_t k = 0;
                while (k != n - 1 && now >= ages[k + 1]) {
                    ++k;
                }
                inst.payload.alive_timer.index = k;
                found = k;
            }
            const bool allow_repeat = tables.action_field_bool(inst.action_id, H_ALLOW_REPEAT_ACTION, true);
            if (found <= previous || (!allow_repeat && found <= inst.payload.alive_timer.count)) {
                return;
            }
            ++inst.payload.alive_timer.count;
            const int32_t fired_id = acts[found];
            if (host->on_alive_timer_fired != nullptr) {
                host->on_alive_timer_fired(host->ctx, holder.owner_entity_id, fired_id);
            }
            if (fired_id != INVALID_ROW_INDEX) {
                holder.schedule(
                    env, fired_id, ACTION_OWN_DELAY, false, holder.owner_entity_id, INVALID_CONTEXT_ID);
            }
            return;
        }

        // TimerQuest.java @ c82e2d0f
        case ACT_TIMER_QUEST: {
            if (inst.payload.timer_quest.delay_ms >= 1) {
                inst.payload.timer_quest.delay_ms -= TICK_MS;
                return;
            }
            const int32_t max_resets = tables.action_field_int(inst.action_id, H_MAX_RESETS, 0);
            if (inst.payload.timer_quest.done >= max_resets) {
                return;
            }
            const int32_t done = inst.payload.timer_quest.done;
            const bool upgrade =
                eval_field_expr(env, tables, holder.owner_entity_id, inst.action_id, H_UPGRADE_BAR_IF_TRUE, inst.context_id, 0) != 0;

            // Pick interval
            int32_t interval = ACTION_TIMER_QUEST_DEFAULT_INTERVAL_MS;
            const ActionField* iv_f = tables.find_action_field(inst.action_id, H_INTERVALS);
            if (iv_f != nullptr && iv_f->type == AFT_INT_LIST && iv_f->val_b > 0) {
                const int32_t* ivs = tables.ints_ptr(Slice{iv_f->val_a, iv_f->val_b});
                if (iv_f->val_b == 1) {
                    interval = ivs[0];
                } else {
                    int32_t pick_idx = done < (max_resets - 1) ? done : (max_resets - 1);
                    if (pick_idx >= iv_f->val_b) pick_idx = iv_f->val_b - 1;
                    if (pick_idx < 0) pick_idx = 0;
                    interval = ivs[pick_idx];
                }
            }

            if (upgrade) {
                int32_t amt = 0;
                const ActionField* up_f = tables.find_action_field(inst.action_id, H_AMOUNT_TO_INCREASE_UPGRADE_BAR);
                if (up_f != nullptr && up_f->type == AFT_INT_LIST && up_f->val_b > 0) {
                    const int32_t* ups = tables.ints_ptr(Slice{up_f->val_a, up_f->val_b});
                    if (up_f->val_b == 1) {
                        amt = ups[0];
                    } else {
                        int32_t pick_idx = done < (max_resets - 1) ? done : (max_resets - 1);
                        if (pick_idx >= up_f->val_b) pick_idx = up_f->val_b - 1;
                        if (pick_idx < 0) pick_idx = 0;
                        amt = ups[pick_idx];
                    }
                }
                inst.payload.timer_quest.progress_ms =
                    amt < 0 ? interval : wrap_add(inst.payload.timer_quest.progress_ms, amt);
            } else {
                const bool affected = tables.action_field_bool(inst.action_id, H_AFFECTED_BY_HIT_SPEED, true);
                const int32_t step =
                    (affected && host->entity_hit_speed_scale != nullptr)
                        ? host->entity_hit_speed_scale(host->ctx, holder.owner_entity_id, TICK_MS)
                        : TICK_MS;
                inst.payload.timer_quest.progress_ms = wrap_add(inst.payload.timer_quest.progress_ms, step);
            }

            if (inst.payload.timer_quest.progress_ms >= interval) {
                const int32_t act_id = tables.action_field_ref(inst.action_id, H_ON_INTERVAL_REACHED_ACTION);
                if (act_id != INVALID_ROW_INDEX) {
                    holder.schedule(
                        env, act_id, ACTION_OWN_DELAY, false, holder.owner_entity_id, INVALID_CONTEXT_ID);
                }
                ++inst.payload.timer_quest.done;
                if (inst.payload.timer_quest.done < max_resets) {
                    inst.payload.timer_quest.progress_ms -= interval;
                }
            }
            return;
        }

        // SoulDrain.java @ c82e2d0f
        case ACT_SOUL_DRAIN: {
            const int32_t now_tick = host->battle_tick != nullptr ? host->battle_tick(host->ctx) : 0;
            if (inst.payload.soul_drain.end_tick > now_tick) {
                return;
            }
            const int32_t act_id = tables.action_field_ref(inst.action_id, H_ACTION_ON_TARGET_REACHED);
            if (act_id != INVALID_ROW_INDEX) {
                holder.schedule(
                    env, act_id, ACTION_OWN_DELAY, false, holder.owner_entity_id, inst.context_id);
            }
            inst.finish();
            return;
        }

        // Hide.java @ c82e2d0f
        case ACT_HIDE: {
            inst.add_tags(tables.entity_flags.hidden);
            if (inst.payload.hide.duration_ms >= 1
                && inst.payload.hide.time_ms >= inst.payload.hide.duration_ms) {
                inst.finish();
                return;
            }
            inst.payload.hide.time_ms += TICK_MS;
            return;
        }

        // RunActionOnInstigatorDeath.java @ c82e2d0f
        case ACT_RUN_ACTION_ON_INSTIGATOR_DEATH: {
            if (host->is_live_object != nullptr
                && host->is_live_object(host->ctx, inst.payload.on_instigator_death.watched_instigator_id)) {
                return;
            }
            const int32_t act_id = tables.action_field_ref(inst.action_id, H_ACTION_TO_RUN);
            if (host->on_instigator_gone != nullptr) {
                host->on_instigator_gone(host->ctx, holder.owner_entity_id, inst.action_id, act_id);
            }
            if (act_id != INVALID_ROW_INDEX) {
                holder.schedule(
                    env, act_id, ACTION_OWN_DELAY, false, holder.owner_entity_id, INVALID_CONTEXT_ID);
            }
            inst.finish();
            return;
        }

        // KnockbackRun.java @ c82e2d0f
        case ACT_KNOCKBACK: {
            constexpr int32_t AIR_UNTIL = 149;
            TagMask tags = tables.entity_flags.disable_physical;
            if (inst.payload.knockback.counter_ms > AIR_UNTIL) {
                tags = tags | tables.entity_flags.force_is_air;
            }
            if (host->raise_watched_tags != nullptr) {
                host->raise_watched_tags(host->ctx, holder.owner_entity_id, tags);
            }
            const bool moving =
                host->entity_has_movement != nullptr
                && host->entity_has_movement(host->ctx, holder.owner_entity_id);
            if (moving && host->reset_charge_if_tracking != nullptr) {
                host->reset_charge_if_tracking(host->ctx, holder.owner_entity_id);
            }
            const int32_t st =
                host->entity_state != nullptr
                    ? host->entity_state(host->ctx, holder.owner_entity_id)
                    : entity_state::STANDING;
            if (st == entity_state::INGAME_PATHFIND) {
                if (moving && host->stop_pushback != nullptr) {
                    host->stop_pushback(host->ctx, holder.owner_entity_id);
                }
                inst.finish();
                return;
            }
            if (inst.payload.knockback.top_height >= 1) {
                inst.payload.knockback.height = knockback_arc_height(
                    inst.payload.knockback.duration_ms,
                    inst.payload.knockback.top_height,
                    inst.payload.knockback.counter_ms,
                    inst.payload.knockback.height);
                if (host->push_height != nullptr) {
                    host->push_height(
                        host->ctx,
                        holder.owner_entity_id,
                        inst.payload.knockback.height,
                        inst.payload.knockback.height);
                }
            }
            if (inst.payload.knockback.counter_ms <= 0) {
                if (moving && host->reset_path != nullptr) {
                    host->reset_path(host->ctx, holder.owner_entity_id);
                }
                if (inst.payload.knockback.landing_action_id != INVALID_ROW_INDEX
                    && (host->entity_layer_ground == nullptr
                        || host->entity_layer_ground(host->ctx, holder.owner_entity_id))) {
                    const int32_t cause_id =
                        inst.payload.knockback.pass_instigator != 0
                            ? inst.payload.knockback.kept_instigator_id
                            : holder.owner_entity_id;
                    holder.schedule(
                        env,
                        inst.payload.knockback.landing_action_id,
                        ACTION_OWN_DELAY,
                        false,
                        cause_id,
                        INVALID_CONTEXT_ID);
                }
                inst.finish();
            }
            inst.payload.knockback.counter_ms -= TICK_MS;
            return;
        }

        // PushbackFromInstigatorRun.java @ c82e2d0f
        case ACT_DO_PUSHBACK_FROM_INSTIGATOR: {
            const int32_t now_tick = host->battle_tick != nullptr ? host->battle_tick(host->ctx) : 0;
            if (now_tick != inst.payload.pushback_instigator.due_tick) {
                return;
            }
            const bool cause_gone = inst.payload.pushback_instigator.cause_gone != 0;
            PushbackFromInstigatorParams p{};
            p.strength = tables.action_field_int(inst.action_id, H_PUSHBACK_STRENGTH, 1000);
            p.directional_offset = tables.action_field_int(inst.action_id, H_PUSH_RADIUS_DIR_OFFSET, 50);
            p.disallow_tags = action_field_tag_mask(tables, inst.action_id, H_GAME_TAGS_TO_DISALLOW_PUSH);
            p.forced = tables.action_field_bool(inst.action_id, H_FORCED_PUSHBACK, true);
            p.attack = tables.action_field_bool(inst.action_id, H_ATTACK_PUSHBACK, false);
            p.proportional = tables.action_field_bool(inst.action_id, H_DISTANCE_PROPORTIONAL_PUSH, false);
            p.reset_if_stronger = tables.action_field_bool(inst.action_id, H_RESET_PUSHBACK_IF_STRONGER, true);
            p.invisible = tables.action_field_bool(inst.action_id, H_PUSHBACK_INVISIBLE, false);
            p.reset_avoidance = tables.action_field_bool(inst.action_id, H_RESET_AVOIDANCE_ON_TARGET, true);

            bool pushed = false;
            const bool has_move =
                host->entity_has_movement != nullptr
                && host->entity_has_movement(host->ctx, holder.owner_entity_id);
            const TagMask owner_tags =
                host->entity_tags != nullptr ? host->entity_tags(host->ctx, holder.owner_entity_id) : TagMask{};
            if (has_move && !owner_tags.any(p.disallow_tags) && host->push_from_instigator != nullptr) {
                const int32_t tile_w =
                    host->arena_tile_width != nullptr ? host->arena_tile_width(host->ctx) : (ARENA_TILES_W * 2);
                const int32_t centre = wrap_mul(tile_w, 250);
                const int32_t from_x =
                    cause_gone
                        ? inst.cause_x
                        : (host->entity_x != nullptr ? host->entity_x(host->ctx, inst.instigator_id) : inst.cause_x);
                const int32_t ox = host->entity_x != nullptr ? host->entity_x(host->ctx, holder.owner_entity_id) : 0;
                const int32_t oy = host->entity_y != nullptr ? host->entity_y(host->ctx, holder.owner_entity_id) : 0;
                const int32_t px = wrap_add(ox, (centre > from_x ? -1 : 1) * p.directional_offset);
                pushed = host->push_from_instigator(host->ctx, holder.owner_entity_id, px, oy, p);
            }

            if (pushed) {
                const int32_t succ_inst = tables.action_field_ref(inst.action_id, H_SUCCESS_ACTION_ON_INSTIGATOR);
                if (!cause_gone && succ_inst != INVALID_ROW_INDEX && host->holder_of != nullptr) {
                    if (ActionHolder* ih = host->holder_of(host->ctx, inst.instigator_id)) {
                        ih->schedule(
                            env, succ_inst, ACTION_OWN_DELAY, false, holder.owner_entity_id, INVALID_CONTEXT_ID);
                    }
                }
                const int32_t succ_self = tables.action_field_ref(inst.action_id, H_SUCCESS_ACTION);
                if (succ_self != INVALID_ROW_INDEX) {
                    holder.schedule(
                        env, succ_self, ACTION_OWN_DELAY, false, inst.instigator_id, INVALID_CONTEXT_ID);
                }
                if (p.reset_avoidance && host->clear_avoidance_blend != nullptr) {
                    host->clear_avoidance_blend(host->ctx, holder.owner_entity_id);
                }
            } else if (!cause_gone) {
                const int32_t fail_inst = tables.action_field_ref(inst.action_id, H_FAILURE_ACTION_ON_INSTIGATOR);
                if (fail_inst != INVALID_ROW_INDEX && host->holder_of != nullptr) {
                    if (ActionHolder* ih = host->holder_of(host->ctx, inst.instigator_id)) {
                        ih->schedule(
                            env, fail_inst, ACTION_OWN_DELAY, false, holder.owner_entity_id, INVALID_CONTEXT_ID);
                    }
                }
            }
            inst.finish();
            return;
        }

        // OverrideAbilityButtonState.java @ c82e2d0f (persistent run)
        case ACT_OVERRIDE_ABILITY_BUTTON_STATE: {
            const int32_t champ_unit = tables.action_field_ref(inst.action_id, H_CHAMPION_CHARACTER_DATA);
            const ActionField* sf = tables.find_action_field(inst.action_id, H_STATE_TO_SET);
            const int32_t state =
                (sf != nullptr && sf->type == AFT_STRING && !tables.str(sf->val_a).empty())
                    ? champion_button_state::from_name(tables.str(sf->val_a))
                    : 0;
            const bool reset_charges = tables.action_field_bool(inst.action_id, H_RESET_CHARGES, false);
            if (host->override_ability_button != nullptr && champ_unit != INVALID_ROW_INDEX) {
                host->override_ability_button(
                    host->ctx, holder.owner_entity_id, champ_unit, state, reset_charges, false);
            }
            return;
        }

        // ResetableAreaEffectRun.java @ c82e2d0f
        case ACT_SPAWN_RESETABLE_AEO: {
            if (inst.payload.resetable_aoe.aoe_entity_id == -1) {
                inst.finish();
            }
            return;
        }

        // ChampionAbility.java @ c82e2d0f
        case ACT_CHAMPION_ABILITY_DATA: {
            if (host->tick_champion_slot != nullptr) {
                host->tick_champion_slot(
                    host->ctx, holder.owner_entity_id, inst.payload.champion_slot.slot_index);
            }
            return;
        }

        // CharacterEntity.CloneMove (CharacterEntity.java:1374-1409)
        case ACT_CLONE: {
            if (inst.sub_state == 1 && host->step_clone_move != nullptr) {
                int32_t elapsed = inst.payload.duration.counter_us;
                const int32_t dur = inst.payload.duration.duration_us;
                if (host->step_clone_move(host->ctx, holder.owner_entity_id, elapsed, dur, inst.tags)) {
                    inst.finish();
                }
                inst.payload.duration.counter_us = elapsed;
            }
            return;
        }

        // Listener / Inert lasting runs: update() is a no-op
        case ACT_ACTIVATE_ON_CARD_DEPLOY:
        case ACT_RUN_ON_CARD_DEPLOY:
        case ACT_RUN_ACTION_ON_TROOP_DESTROYED:
        case ACT_PLAY_EFFECT:
        case ACT_PLAY_ANIMATION_IF_HAS_TARGET:
        case ACT_RUN_ACTION_ON_CALLBACK_WITH_THRESHOLD:
        default:
            return;
    }
}

// ============================================================================
// BATCH A — retrigger(), object_left(), child_spawned(), ability_paid(), stop()
// ============================================================================

void dispatch_action_retrigger_batch_a(
    ActionHolder& /*holder*/, const ActionEnv& env,
    ActionInstance& inst, int32_t /*instigator_id*/) noexcept {
    switch (inst.class_type) {
        // WithDuration.java @ c82e2d0f
        case ACT_WITH_DURATION:
        case ACT_ENABBLE_HP_BAR_CONDITION_FOR_DURATION:
            if (inst.payload.duration.reset_if_singleton != 0) {
                inst.payload.duration.counter_us = 0;
            }
            return;

        // ResetableAreaEffectRun.java @ c82e2d0f
        case ACT_SPAWN_RESETABLE_AEO: {
            const int32_t aoe_id = inst.payload.resetable_aoe.aoe_entity_id;
            if (aoe_id != -1
                && env.host != nullptr
                && env.host->is_live_object != nullptr
                && env.host->is_live_object(env.host->ctx, aoe_id)
                && env.host->restart_aoe_life != nullptr) {
                env.host->restart_aoe_life(env.host->ctx, aoe_id);
            }
            return;
        }

        default:
            return;
    }
}

void dispatch_action_object_left_batch_a(ActionInstance& inst, int32_t left_id) noexcept {
    switch (inst.class_type) {
        // Hide.java @ c82e2d0f
        case ACT_HIDE:
            if (inst.payload.hide.stop_when_hider_dies != 0 && left_id == inst.payload.hide.hider_id) {
                inst.finish();
            }
            return;

        // PushbackFromInstigatorRun.java @ c82e2d0f
        case ACT_DO_PUSHBACK_FROM_INSTIGATOR:
            if (!inst.is_finished() && left_id == inst.instigator_id) {
                inst.payload.pushback_instigator.cause_gone = 1;
            }
            return;

        // ResetableAreaEffectRun.java @ c82e2d0f
        case ACT_SPAWN_RESETABLE_AEO:
            if (inst.payload.resetable_aoe.aoe_entity_id != -1
                && left_id == inst.payload.resetable_aoe.aoe_entity_id) {
                inst.payload.resetable_aoe.aoe_entity_id = -1;
            }
            return;

        default:
            return;
    }
}

void dispatch_action_child_spawned_batch_a(ActionInstance& inst, int32_t child_id) noexcept {
    if (inst.class_type == ACT_RUN_ACTION_ON_TROOP_DESTROYED) {
        const int32_t n = inst.payload.troop_destroyed.spawned_count;
        if (n < ACTION_TROOP_DESTROYED_MAX_SPAWNED) {
            inst.payload.troop_destroyed.spawned_ids[n] = child_id;
            inst.payload.troop_destroyed.spawned_count = n + 1;
        }
    }
}

void dispatch_action_ability_paid_batch_a(
    ActionHolder& holder, const ActionEnv& env, ActionInstance& inst, int32_t unit_id) noexcept {
    if (inst.class_type == ACT_CHAMPION_ABILITY_DATA
        && env.host != nullptr
        && env.host->ability_paid_champion_slot != nullptr) {
        env.host->ability_paid_champion_slot(
            env.host->ctx, holder.owner_entity_id, inst.payload.champion_slot.slot_index, unit_id);
    }
}

void dispatch_action_stop_batch_a(
    ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    if (env.host == nullptr || env.host->tables == nullptr) {
        return;
    }
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;

    switch (inst.class_type) {
        // RunActionOnTroopDestroyed.java @ c82e2d0f
        case ACT_RUN_ACTION_ON_TROOP_DESTROYED:
            if ((inst.flags & 1u) != 0) {
                inst.flags &= ~1u;
                if (host->set_troop_destroyed_listening != nullptr) {
                    host->set_troop_destroyed_listening(host->ctx, holder.owner_entity_id, false);
                }
            }
            inst.payload.troop_destroyed.spawned_count = 0;
            return;

        // PushbackFromInstigatorRun.java @ c82e2d0f
        case ACT_DO_PUSHBACK_FROM_INSTIGATOR: {
            const int32_t now_tick = host->battle_tick != nullptr ? host->battle_tick(host->ctx) : 0;
            if (now_tick >= inst.payload.pushback_instigator.due_tick) {
                return;
            }
            if (inst.payload.pushback_instigator.cause_gone != 0) {
                return;
            }
            if (host->is_live_or_queued != nullptr && !host->is_live_or_queued(host->ctx, inst.instigator_id)) {
                return;
            }
            const int32_t fail_inst = tables.action_field_ref(inst.action_id, H_FAILURE_ACTION_ON_INSTIGATOR);
            if (fail_inst != INVALID_ROW_INDEX && host->holder_of != nullptr) {
                if (ActionHolder* ih = host->holder_of(host->ctx, inst.instigator_id)) {
                    ih->schedule(env, fail_inst, ACTION_OWN_DELAY, false, inst.instigator_id, INVALID_CONTEXT_ID);
                }
            }
            return;
        }

        // ResetableAreaEffectRun.java @ c82e2d0f
        case ACT_SPAWN_RESETABLE_AEO: {
            const int32_t keep = inst.payload.resetable_aoe.stay_ms;
            const int32_t aoe_id = inst.payload.resetable_aoe.aoe_entity_id;
            if (keep < 0 || aoe_id == -1) {
                return;
            }
            if (host->is_live_object != nullptr
                && host->is_live_object(host->ctx, aoe_id)
                && host->cut_aoe_life != nullptr) {
                host->cut_aoe_life(host->ctx, aoe_id, keep);
            }
            return;
        }

        default:
            return;
    }
}

} // namespace crsim
