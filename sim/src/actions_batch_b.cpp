// Ported from crforge core/src/main/java/org/crforge/core/battle/action/{AirToGround,ArcPullToPosition,AttackChain,BarbBarrelHeroReRoll,Berserk,BlowdartController,BlowdartDamage,BlowdartDartSelect,BossBanditAbility,BurstAttack,CannonBarrage,CannonProjectileSpawn,CaptureCharacter,ChainProjectileAttack,ChefCooking,CollectFriends,Counter,CreateParallelProjectiles,DamagingPushBack,DashingAttackChain,ExecutionerEvoProjectile,GhostEvo,GiantBufferBuff,GoblinDrillEvoRelocate,GoblinHutLifeState,GoblinsteinAbility,GroundToAir,HunterNetAttack,LaserBall,LumberjackGhostWait,MegaKnightUppercut,MegaMinionHeroAbility,MirroredExtraSpell,MusketeerSnipe,PopBalloons,RollingProjectile,SetIndicatorOnTarget,ShapeSelector,SpawnGuard,TargetIndicatorAttack,Taunt,TimerQuest,WarpCharacter}.java,
// battle/unit/{AirToGroundRun,ArcPullRun,AttackChainRun,BarbReRollRun,BlowdartControllerRun,BlowdartDamageRun,BlowdartDartSelectRun,CannonBarrageRun,CharacterSpawns,DamagingPushBackRun,DashingAttackChainRun,GoblinDrillRelocateRun,GoblinsteinRun,GroundToAirRun,TauntRun,UppercutRun,WarpRun}.java,
// battle/projectile/{CaptureRun,ExecutionerRun,RollingRun}.java
// @ c82e2d0f (https://github.com/voonhous/crforge)

#include "crsim/actions_batch_b.hpp"
#include "crsim/pathfinding_grid.hpp"

#include <algorithm>
#include <cstring>
#include <type_traits>

namespace crsim {

namespace {

inline const ActionBatchBHostOps* batch_b_ops(const ActionEnv& env) noexcept {
    if (env.host == nullptr || env.host->batch_b_ctx == nullptr) {
        return nullptr;
    }
    const auto* ops = static_cast<const ActionBatchBHostOps*>(env.host->batch_b_ctx);
    if (ops->magic != ACTION_BATCH_B_HOST_MAGIC || ops->struct_size != sizeof(ActionBatchBHostOps)) {
        return nullptr;
    }
    return ops;
}

// ============================================================================
// Precomputed FNV-1a Field Key Hashes (ZERO runtime hashing)
// ============================================================================

// Shared / Context / Expressions
constexpr uint32_t H_KEY                                    = action_field_hash("Key");
constexpr uint32_t H_USE_SCRATCH                            = action_field_hash("UseScratch");
constexpr uint32_t H_RESOLVER                               = action_field_hash("Resolver");
constexpr uint32_t H_TARGET_RESOLVER                        = action_field_hash("TargetResolver");
constexpr uint32_t H_TARGET_FILTER                          = action_field_hash("TargetFilter");
constexpr uint32_t H_OBJECT_FILTER                          = action_field_hash("ObjectFilter");
constexpr uint32_t H_HIT_FILTER                             = action_field_hash("HitFilter");
constexpr uint32_t H_GAME_OBJECT_FILTER                     = action_field_hash("GameObjectFilter");
constexpr uint32_t H_PUSH_FILTER                            = action_field_hash("PushFilter");
constexpr uint32_t H_INCLUDED_FILTER                        = action_field_hash("IncludedFilter");
constexpr uint32_t H_DURATION                               = action_field_hash("Duration");
constexpr uint32_t H_COOLDOWN                               = action_field_hash("Cooldown");
constexpr uint32_t H_RANGE                                  = action_field_hash("Range");
constexpr uint32_t H_MINIMUM_RANGE                          = action_field_hash("MinimumRange");
[[maybe_unused]] constexpr uint32_t H_MIN_RANGE                              = action_field_hash("MinRange");
constexpr uint32_t H_RADIUS                                 = action_field_hash("Radius");
constexpr uint32_t H_SPEED                                  = action_field_hash("Speed");
constexpr uint32_t H_PROJECTILE                             = action_field_hash("Projectile");
constexpr uint32_t H_PROJECTILE_TYPE                        = action_field_hash("ProjectileType");
constexpr uint32_t H_PROJECTILES                            = action_field_hash("Projectiles");
constexpr uint32_t H_SPAWN_DATA                             = action_field_hash("SpawnData");
[[maybe_unused]] constexpr uint32_t H_SPAWN_TYPE                             = action_field_hash("SpawnType");
constexpr uint32_t H_ACTION_TO_EXECUTE                      = action_field_hash("ActionToExecute");
constexpr uint32_t H_ON_FINISHED_ACTION                     = action_field_hash("OnFinishedAction");
constexpr uint32_t H_SHAPE                                  = action_field_hash("Shape");
constexpr uint32_t H_ACTIONS                                = action_field_hash("Actions");
constexpr uint32_t H_DELAYS                                 = action_field_hash("Delays");
constexpr uint32_t H_DELAY                                  = action_field_hash("Delay");

// Taunt
constexpr uint32_t H_RESETS_ON_DISTANCE                     = action_field_hash("ResetsOnDistance");
constexpr uint32_t H_RESET_ON_EXPIRATION                    = action_field_hash("ResetOnExpiration");
constexpr uint32_t H_ALLOW_BUILDING_RETARGETING             = action_field_hash("AllowBuildingRetargeting");
constexpr uint32_t H_FALLOFF_DELAY                          = action_field_hash("FalloffDelay");
constexpr uint32_t H_VALID_DURATION                         = action_field_hash("ValidDuration");
constexpr uint32_t H_VALID_TARGET_BUFF                      = action_field_hash("ValidTargetBuff");
constexpr uint32_t H_INVALID_DURATION                       = action_field_hash("InvalidDuration");
constexpr uint32_t H_INVALID_TARGET_BUFF                    = action_field_hash("InvalidTargetBuff");
constexpr uint32_t H_CROWN_TOWER_DURATION                   = action_field_hash("CrownTowerDuration");
constexpr uint32_t H_CROWN_TOWER_BUFF                       = action_field_hash("CrownTowerBuff");
constexpr uint32_t H_REMOVE_BUFF_ON_DEATH                   = action_field_hash("RemoveBuffOnDeath");

// Counter / DamageReaction
constexpr uint32_t H_TRIGGER_COUNT                          = action_field_hash("TriggerCount");
constexpr uint32_t H_DAMAGE_KEY                             = action_field_hash("DamageKey");
constexpr uint32_t H_SELF_ACTION                            = action_field_hash("SelfAction");
constexpr uint32_t H_INSTIGATOR_ACTION                      = action_field_hash("InstigatorAction");
constexpr uint32_t H_DEFENSE_SCALAR                         = action_field_hash("DefenseScalar");
constexpr uint32_t H_ATTACKER_RANGE_THRESHOLD               = action_field_hash("AttackerRangeThreshold");
constexpr uint32_t H_COUNTER_FLYING                         = action_field_hash("CounterFlying");
constexpr uint32_t H_DEPLOY_ACTIVE                          = action_field_hash("DeployActive");

// BurstAttack
constexpr uint32_t H_MAX_CHARGE_COUNT                       = action_field_hash("MaxChargeCount");
constexpr uint32_t H_RECHARGE_TIME                          = action_field_hash("RechargeTime");
constexpr uint32_t H_RECHARGE_INCREMENT                     = action_field_hash("RechargeIncrement");
constexpr uint32_t H_ATTACK_SEQUENCE_INDICES                = action_field_hash("AttackSequenceIndices");
constexpr uint32_t H_DEPLETED_ATTACK_SEQUENCE_INDEX         = action_field_hash("DepletedAttackSequenceIndex");

// LumberjackGhostWait
constexpr uint32_t H_BUFF_TO_CONSIDER                       = action_field_hash("BuffToConsider");
constexpr uint32_t H_BUFF_OVERRIDE                          = action_field_hash("BuffOverride");
constexpr uint32_t H_PORTAL_TIMER                           = action_field_hash("PortalTimer");
constexpr uint32_t H_ON_ABOUT_TO_DIE_ACTION                 = action_field_hash("OnAboutToDieAction");

// PopBalloons
constexpr uint32_t H_CONTAINER_AEO_LIST                     = action_field_hash("ContainerAeoList");
constexpr uint32_t H_OVERRIDE_KAMIKAZE_DOUBLE_CONTAINER     = action_field_hash("OverrideKamikazeDoubleContainer");
constexpr uint32_t H_TOTAL_BALLOONS                         = action_field_hash("TotalBalloons");
constexpr uint32_t H_OFFSET_X_LIST                          = action_field_hash("OffsetXList");
constexpr uint32_t H_OFFSET_Y_LIST                          = action_field_hash("OffsetYList");

// CreateParallelProjectiles
constexpr uint32_t H_PROJECTILE_COUNT                       = action_field_hash("ProjectileCount");
constexpr uint32_t H_PROJECTILE_DISTANCE                    = action_field_hash("ProjectileDistance");

// GiantBufferBuff / Visual / CollectFriends
constexpr uint32_t H_ATTACK_AMOUNT                          = action_field_hash("AttackAmount");
constexpr uint32_t H_ATTACK_AMOUNT_ACTION                   = action_field_hash("AttackAmountAction");
constexpr uint32_t H_ADDED_DAMAGE                           = action_field_hash("AddedDamage");
constexpr uint32_t H_ADDED_CROWN_TOWER_DAMAGE               = action_field_hash("AddedCrownTowerDamage");
constexpr uint32_t H_FINISH_IF_INSTIGATOR_DIES              = action_field_hash("FinishIfInstigatorDies");
constexpr uint32_t H_INSTIGATOR_DEPTH                       = action_field_hash("InstigatorDepth");
constexpr uint32_t H_DMG_MUL_PER_UNIT_NAMES                 = action_field_hash("DamageMultiplierPerUnitNames");
constexpr uint32_t H_DMG_MUL_PER_UNIT_VALUES                = action_field_hash("DamageMultiplierPerUnitValues");
constexpr uint32_t H_ADDED_DMG_MERGE_DURATION               = action_field_hash("AddedDamageMergeDuration");
constexpr uint32_t H_ON_ADDED_DMG_ACTION                    = action_field_hash("OnAddedDamageAction");
constexpr uint32_t H_MAX_FRIENDLY_TROOPS                    = action_field_hash("MaxFriendlyTroops");
constexpr uint32_t H_DISTANCE_TO_GET_TARGETS                = action_field_hash("DistanceToGetTargets");
constexpr uint32_t H_DISTANCE_TO_BUFF                       = action_field_hash("DistanceToBuff");
constexpr uint32_t H_DISTANCE_TO_UNBUFF                     = action_field_hash("DistanceToUnbuff");
constexpr uint32_t H_USE_ABILITY                            = action_field_hash("UseAbility");
constexpr uint32_t H_BUFF_DELAY                             = action_field_hash("BuffDelay");
constexpr uint32_t H_ON_BUFF_ACTION                         = action_field_hash("OnBuffAction");
constexpr uint32_t H_ON_TARGET_BUFF_ACTION                  = action_field_hash("OnTargetBuffAction");

// ChefCooking
constexpr uint32_t H_START_COOKING_DELAY                    = action_field_hash("StartCookingDelay");
constexpr uint32_t H_CONTRIBUTION_NEEDED                    = action_field_hash("ContributionNeeded");
constexpr uint32_t H_CONTRIBUTION_BASELINE                  = action_field_hash("ContributionBaseline");
constexpr uint32_t H_CONTRIBUTION_IDLE                      = action_field_hash("ContributionIdle");
constexpr uint32_t H_CONTRIBUTION_ATTACKING                 = action_field_hash("ContributionAttacking");
constexpr uint32_t H_CONTRIBUTION_DESTROYED                 = action_field_hash("ContributionDestroyed");
constexpr uint32_t H_MIN_CURR_HP_THRESHOLD                  = action_field_hash("MinCurrentHpThreshold");
constexpr uint32_t H_MIN_CURR_HP_PCT_THRESHOLD              = action_field_hash("MinCurrentHpPercentageThreshold");
constexpr uint32_t H_MIN_MAX_HP_THRESHOLD                   = action_field_hash("MinMaxHpThreshold");
constexpr uint32_t H_DEPRIORITIZE_BUFFED                    = action_field_hash("DeprioritizeBuffed");
constexpr uint32_t H_BUFF_PROJECTILE                        = action_field_hash("BuffProjectile");
constexpr uint32_t H_PANCAKE_THROW_DELAY                    = action_field_hash("PancakeThrowDelay");
constexpr uint32_t H_PANCAKE_START_OFFSET                   = action_field_hash("PancakeStartOffset");
constexpr uint32_t H_PANCAKE_THROW_DELAY_TRESHOLD           = action_field_hash("PancakeThrowDelayTreshold");
constexpr uint32_t H_WAIT_PANCAKE_AFTER_ATTACK              = action_field_hash("WaitPancakeThrowAfterAttackTime");
constexpr uint32_t H_FINISH_WHEN_BOTH_TOWERS_LOST           = action_field_hash("FinishWhenBothTowersLost");

// AirToGround / GroundToAir
constexpr uint32_t H_TRANSITION_DURATION                    = action_field_hash("TransitionDuration");
constexpr uint32_t H_TOTAL_DURATION                         = action_field_hash("TotalDuration");
constexpr uint32_t H_RESET_PATH_AT_END                      = action_field_hash("ResetPathAtEnd");
constexpr uint32_t H_ALLOW_IS_GROUND_TAG_ON_IDLE            = action_field_hash("AllowIsGroundTagOnIdle");
constexpr uint32_t H_CLONE_TRIGGERS_LANDING_ACTIONS         = action_field_hash("CloneTriggersLandingActions");
constexpr uint32_t H_ACTION_ON_GROUND                       = action_field_hash("ActionOnGround");
constexpr uint32_t H_FLYING_HEIGHT                          = action_field_hash("FlyingHeight");
constexpr uint32_t H_RESET_PATH_IN_AIR                      = action_field_hash("ResetPathInAir");
constexpr uint32_t H_RESET_PATH_WHEN_BACK_TO_GROUND         = action_field_hash("ResetPathWhenBackToGround");
constexpr uint32_t H_TAGS_TO_AIR                            = action_field_hash("GameTagsToSetOnToAirState");
constexpr uint32_t H_TAGS_ON_AIR                            = action_field_hash("GameTagsToSetOnOnAirState");
constexpr uint32_t H_TAGS_TO_GROUND                         = action_field_hash("GameTagsToSetOnToGroundState");
constexpr uint32_t H_ACTION_ON_FLY_HEIGHT_REACHED           = action_field_hash("ActionOnFlyHeightReached");
constexpr uint32_t H_ACTION_ON_START_DESCENDING             = action_field_hash("ActionOnStartDescending");

// ArcPullToPosition
constexpr uint32_t H_TIME_EXPRESSION                        = action_field_hash("TimeExpression");
constexpr uint32_t H_X_POSITION_EXPRESSION                  = action_field_hash("XPositionExpression");
constexpr uint32_t H_Y_POSITION_EXPRESSION                  = action_field_hash("YPositionExpression");
constexpr uint32_t H_SPREAD_RADIUS_EXPRESSION               = action_field_hash("SpreadRadiusExpression");
constexpr uint32_t H_TARGET_LIST_KEY                        = action_field_hash("TargetListKey");
constexpr uint32_t H_SPREAD_ANGLE_SHIFT                     = action_field_hash("SpreadAngleShift");
constexpr uint32_t H_PEAK_HEIGHT                            = action_field_hash("PeakHeight");
constexpr uint32_t H_PEAK_HEIGHT_CAP                        = action_field_hash("PeakHeightCap");
constexpr uint32_t H_AVOID_WATER_ON_LANDING                 = action_field_hash("AvoidWaterOnLanding");
constexpr uint32_t H_AVOID_BLOCKED_ON_LANDING               = action_field_hash("AvoidBlockedTilesOnLanding");
constexpr uint32_t H_ON_PULL_START_ACTION                   = action_field_hash("OnPullStartAction");
constexpr uint32_t H_ON_LANDING_ACTION                      = action_field_hash("OnLandingAction");
constexpr uint32_t H_ON_PULL_INTERRUPTED_ACTION             = action_field_hash("OnPullInterruptedAction");

// WarpCharacter & BossBanditAbility
constexpr uint32_t H_WARP_MODE                              = action_field_hash("WarpMode");
constexpr uint32_t H_WARP_X                                 = action_field_hash("WarpX");
constexpr uint32_t H_WARP_Y                                 = action_field_hash("WarpY");
constexpr uint32_t H_RESET_PATH                             = action_field_hash("ResetPath");
constexpr uint32_t H_RESET_TARGET                           = action_field_hash("ResetTarget");
constexpr uint32_t H_AVOID_WATER_VERTICALLY                 = action_field_hash("AvoidWaterVertically");
constexpr uint32_t H_AVOID_BLOCKED_VERTICALLY               = action_field_hash("AvoidBlockedTilesVertically");
constexpr uint32_t H_RESET_PENDING_DAMAGE_AT_WARP           = action_field_hash("ResetPendingDamageAtWarp");
constexpr uint32_t H_ACCELERATION                           = action_field_hash("Acceleration");
constexpr uint32_t H_OFFSET_X                               = action_field_hash("OffsetX");
constexpr uint32_t H_OFFSET_Y                               = action_field_hash("OffsetY");
constexpr uint32_t H_FORCE_KEEP_TARGET_AFTER_WARP           = action_field_hash("ForceKeepTargetAfterWarp");
constexpr uint32_t H_ON_WARP_END_ACTION                     = action_field_hash("OnWarpEndAction");
constexpr uint32_t H_WARP_DELAY                             = action_field_hash("WarpDelay");
constexpr uint32_t H_LOCK_DELAY                             = action_field_hash("LockDelay");
constexpr uint32_t H_RELEASE_LOCK_DELAY                     = action_field_hash("ReleaseLockDelay");
constexpr uint32_t H_WARP_ACTION                            = action_field_hash("WarpAction");
constexpr uint32_t H_WAIT_FOR_DASH_TO_FINISH                = action_field_hash("WaitForDashToFinish");

// MegaKnightUppercut & DamagingPushBack
constexpr uint32_t H_PUSH_BACK_STRENGTH                     = action_field_hash("PushBackStrength");
constexpr uint32_t H_PUSH_RADIUS_DIR_OFFSET                 = action_field_hash("PushRadiusDirectionalOffset");
constexpr uint32_t H_DISTANCE_PROPORTINAL_PUSH              = action_field_hash("DistanceProportinalPush");
constexpr uint32_t H_RESET_PUSHBACK_IF_STRONGER             = action_field_hash("ResetPushbackIfStronger");
constexpr uint32_t H_DASH_FOLLOW_UP_DELAY                   = action_field_hash("DashFollowUpDelay");
constexpr uint32_t H_RESET_AVOIDANCE_AT_PUSHBACK            = action_field_hash("ResetAvoidanceAtPushback");
constexpr uint32_t H_ONLY_RUN_ACTION_ON_PUSHBACK            = action_field_hash("OnlyRunActionOnPushback");
constexpr uint32_t H_LOCK_TARGET_AFTER_UPPERCUT             = action_field_hash("LockTargetAfterUppercut");
constexpr uint32_t H_ACTION_ON_TARGETS                      = action_field_hash("ActionOnTargets");
constexpr uint32_t H_PUSH_BACK_RADIUS                       = action_field_hash("PushBackRadius");
constexpr uint32_t H_CONTINUOS_PUSH_BACK                    = action_field_hash("ContinuosPushBack");
constexpr uint32_t H_PUSH_BACK_DAMAGE                       = action_field_hash("PushBackDamage");
constexpr uint32_t H_PUSH_TO_SIDE                           = action_field_hash("PushToSide");

// CaptureCharacter
constexpr uint32_t H_CAPTURE_RADIUS                         = action_field_hash("CaptureRadius");
constexpr uint32_t H_NUMBER_OF_UNITS_TO_CAPTURE             = action_field_hash("NumberOfUnitsToCapture");
constexpr uint32_t H_CAPTURE_PRIORITY                       = action_field_hash("CapturePriority");
constexpr uint32_t H_CAPTURE_DRAG_TIME                      = action_field_hash("CaptureDragTime");
constexpr uint32_t H_HIDE_DISTANCE                          = action_field_hash("HideDistance");
constexpr uint32_t H_HIT_FREQUENCY                          = action_field_hash("HitFrequency");
constexpr uint32_t H_DAMAGE_PER_HIT                         = action_field_hash("DamagePerHit");
constexpr uint32_t H_DRAG_DELAY                             = action_field_hash("DragDelay");
constexpr uint32_t H_TIME_PAUSED_WHEN_GRABBING              = action_field_hash("TimePausedWhenGrabbing");
constexpr uint32_t H_PULL_CENTER_OFFSET_X                   = action_field_hash("PullCenterOffsetX");
constexpr uint32_t H_PULL_CENTER_OFFSET_Y                   = action_field_hash("PullCenterOffsetY");
constexpr uint32_t H_CAPTURE_COOLDOWN                       = action_field_hash("CaptureCooldown");
constexpr uint32_t H_HEIGHT_MODIFIER                        = action_field_hash("HeightModifier");
constexpr uint32_t H_HEIGHT_MODIFIER_CAP                    = action_field_hash("HeightModifierCap");
constexpr uint32_t H_HIDE_ACTION                            = action_field_hash("HideAction");
constexpr uint32_t H_ON_FIRST_CAPTURE_ACTION                = action_field_hash("OnFirstCaptureAction");
constexpr uint32_t H_ON_CAPTURE_ACTION                      = action_field_hash("OnCaptureAction");
constexpr uint32_t H_ACTION_ON_CAPTURED_OBJECT              = action_field_hash("ActionOnCapturedObject");
constexpr uint32_t H_BUFF_DURING_CAPTURE                    = action_field_hash("BuffDuringCapture");

// GoblinDrillEvoRelocate
[[maybe_unused]] constexpr uint32_t H_USE_DISTANCE_BASED_POS                 = action_field_hash("UseDistanceBasedPositioning");
constexpr uint32_t H_STEPS_TO_MOVE                          = action_field_hash("StepsToMove");
constexpr uint32_t H_HIDE_TIME                              = action_field_hash("HideTime");
constexpr uint32_t H_HIDE_HP_THRESHOLDS                     = action_field_hash("HideHpThresholds");
constexpr uint32_t H_FIRST_APPEAR_ACTION                    = action_field_hash("FirstAppearAction");
constexpr uint32_t H_HIDE_ACTIONS                           = action_field_hash("HideActions");
constexpr uint32_t H_REAPPEAR_ACTIONS                       = action_field_hash("ReappearActions");

// BarbBarrelHeroReRoll
constexpr uint32_t H_DEPLOY_DURATION                        = action_field_hash("DeployDuration");
constexpr uint32_t H_SPAWN_DELAY                            = action_field_hash("SpawnDelay");
constexpr uint32_t H_REROLL_PROJECTILE                      = action_field_hash("ReRollProjectile");
constexpr uint32_t H_TAGS_WHILE_REROLLING                   = action_field_hash("GameTagsToSetWhileOnReRolling");
constexpr uint32_t H_ON_REROLL_START_ACTION                 = action_field_hash("OnReRollStartAction");
constexpr uint32_t H_ON_REROLL_END_ACTION                   = action_field_hash("OnReRollEndAction");
constexpr uint32_t H_ON_DEFLECTED_ACTION                    = action_field_hash("OnDeflectedAction");

// RollingProjectile & ExecutionerEvoProjectile
constexpr uint32_t H_DISTANCE_X                             = action_field_hash("DistanceX");
constexpr uint32_t H_DISTANCE_Y                             = action_field_hash("DistanceY");
constexpr uint32_t H_BUFF_ON_HIT                            = action_field_hash("BuffOnHit");
constexpr uint32_t H_BUFF_TIME                              = action_field_hash("BuffTime");
constexpr uint32_t H_DAMAGE                                 = action_field_hash("Damage");
constexpr uint32_t H_STRONG_DAMAGE                          = action_field_hash("StrongDamage");
constexpr uint32_t H_STRONG_DAMAGE_RANGE                    = action_field_hash("StrongDamageRange");
constexpr uint32_t H_FIRST_STRONG_HIT_PUSHBACK              = action_field_hash("FirstStrongHitPushback");
constexpr uint32_t H_STRONG_HIT_ACTION                      = action_field_hash("StrongHitAction");

// ChainProjectileAttack
constexpr uint32_t H_CHAIN_RANGE                            = action_field_hash("ChainRange");
constexpr uint32_t H_CHAIN_TARGETS                          = action_field_hash("ChainTargets");
constexpr uint32_t H_MAX_CHAIN_LENGTH                       = action_field_hash("MaxChainLength");
constexpr uint32_t H_REPEAT_TARGETS                         = action_field_hash("RepeatTargets");
constexpr uint32_t H_DEPRIORITIZE_REPEAT_TARGETS            = action_field_hash("DeprioritizeRepeatTargets");
constexpr uint32_t H_MAX_TARGETS_TO_REMEMBER                = action_field_hash("MaximumTargetsToRememberForRepeatChecks");
constexpr uint32_t H_MAX_TIME                               = action_field_hash("MaxTime");
constexpr uint32_t H_CHAIN_DELAYS                           = action_field_hash("ChainDelays");

// AttackChain & DashingAttackChain
constexpr uint32_t H_CHAIN_COUNT                            = action_field_hash("ChainCount");
constexpr uint32_t H_RESET_TARGET_AFTER_REACH               = action_field_hash("ResetTargetAfterReach");
constexpr uint32_t H_MAX_DURATION_MS                        = action_field_hash("MaxDurationMs");
constexpr uint32_t H_CHAIN_COMPLETE_IF_TRUE                 = action_field_hash("ChainCompleteIfTrue");
constexpr uint32_t H_PAUSE_IF_ATTACK_SPEED_ZERO             = action_field_hash("PauseIfAttackSpeedZero");
constexpr uint32_t H_STOP_MOVEMENT_WHEN_AT_TARGET           = action_field_hash("StopMovementWhenAtTarget");
constexpr uint32_t H_ON_CHAIN_BEGAN                         = action_field_hash("OnChainBegan");
constexpr uint32_t H_ON_REACH_TARGET                        = action_field_hash("OnReachTarget");
constexpr uint32_t H_ON_TARGET_DIED                         = action_field_hash("OnTargetDied");
constexpr uint32_t H_ON_CHAIN_COMPLETE                      = action_field_hash("OnChainComplete");
constexpr uint32_t H_CHAIN_PHASE_BUFF                       = action_field_hash("ChainPhaseBuff");
constexpr uint32_t H_DASH_COUNT                             = action_field_hash("DashCount");
constexpr uint32_t H_RESET_TARGET_AFTER_DASH                = action_field_hash("ResetTargetAfterDash");

// HunterNetAttack
constexpr uint32_t H_INITIAL_COOLDOWN                       = action_field_hash("InitialCooldown");
constexpr uint32_t H_PROJECTILE_START_Z                     = action_field_hash("ProjectileStartZ");
constexpr uint32_t H_PROJECTILE_START_EXTRA_RADIUS          = action_field_hash("ProjectileStartExtraRadius");
constexpr uint32_t H_TRAP_CAST_TIME                         = action_field_hash("TrapCastTime");
constexpr uint32_t H_FORBID_NET_IF_ATTACK_WITHIN            = action_field_hash("ForbidNetShotIfAttackWithin");
constexpr uint32_t H_FORBID_NET_IF_ATTACKED_IN              = action_field_hash("ForbidNetShotIfAttackedIn");
constexpr uint32_t H_ACTION_ON_COOLDOWN_READY               = action_field_hash("ActionOnCooldownReady");
constexpr uint32_t H_ACTION_ON_SHOT                         = action_field_hash("ActionOnShot");

// MusketeerSnipe
constexpr uint32_t H_AMMO_COUNT                             = action_field_hash("AmmoCount");
constexpr uint32_t H_SNIPE_SIDE_CLIP                        = action_field_hash("SnipeSideClip");
constexpr uint32_t H_LOCKED_TARGET_SNIPE_SIDE_CLIP          = action_field_hash("LockedTargetSnipeSideClip");
constexpr uint32_t H_SNIPE_MAX_RANGE                        = action_field_hash("SnipeMaxRange");
constexpr uint32_t H_SNIPE_MIN_RANGE                        = action_field_hash("SnipeMinRange");
constexpr uint32_t H_SNIPE_TARGET_FILTER                    = action_field_hash("SnipeTargetFilter");
constexpr uint32_t H_IGNORE_PENDING_DMG_TARGETS             = action_field_hash("IgnorePendingDamageTargets");
[[maybe_unused]] constexpr uint32_t H_ACTION_ON_SNIPE                        = action_field_hash("ActionOnSnipe");
[[maybe_unused]] constexpr uint32_t H_ACTION_ON_OUT_OF_AMMO                  = action_field_hash("ActionOnOutOfAmmo");

// TargetIndicatorAttack
constexpr uint32_t H_LOAD_TIME                              = action_field_hash("LoadTime");
constexpr uint32_t H_ATTACK_DELAY                           = action_field_hash("AttackDelay");
constexpr uint32_t H_ATTACK_COOLDOWN                        = action_field_hash("AttackCooldown");
constexpr uint32_t H_TARGET_AOE                             = action_field_hash("TargetAoE");
constexpr uint32_t H_PROJ_OFFSET_LOOK_DIR                   = action_field_hash("ProjectileOffsetToCharacterLookDirection");
constexpr uint32_t H_STOP_INDICATION_TAGS                   = action_field_hash("GameTagsToSetToStopTargetIndication");
constexpr uint32_t H_TARGET_START_INDICATION_ACTION         = action_field_hash("TargetStartIndicationAction");
constexpr uint32_t H_ON_PROJECTILE_SHOOT_ACTION             = action_field_hash("OnProjectileShootAction");

// SetIndicatorOnTarget & MegaMinionHeroAbility
constexpr uint32_t H_ON_PICK_NEW_TARGET_ACTION              = action_field_hash("OnPickNewTargetAction");
constexpr uint32_t H_ON_TARGET_DIED_ACTION                  = action_field_hash("OnTargetDiedAction");
constexpr uint32_t H_TAGS_WITHOUT_TARGET                    = action_field_hash("GameTagsToSetWhileHasNotTarget");
constexpr uint32_t H_TAGS_WITH_TARGET                       = action_field_hash("GameTagsToSetWhileHasTarget");
constexpr uint32_t H_PAUSE_IF_IN_COOLDOWN                   = action_field_hash("PauseIfInCooldown");
constexpr uint32_t H_DELAY_BEFORE_SEARCH_NEXT               = action_field_hash("DelayBeforeSearchForNextTarget");
constexpr uint32_t H_PINNED_ACTIVE_EXPR                     = action_field_hash("PinnedActiveExpression");
constexpr uint32_t H_PINNED_POS_X_EXPR                      = action_field_hash("PinnedPositionXExpression");
constexpr uint32_t H_PINNED_POS_Y_EXPR                      = action_field_hash("PinnedPositionYExpression");
constexpr uint32_t H_ACTION_TO_GET_TARGET_FROM              = action_field_hash("ActionToGetTargetFrom");
constexpr uint32_t H_NO_TARGET_ON_DEPLOY_ACTION             = action_field_hash("NoTargetOnDeployAction");
constexpr uint32_t H_HAS_TARGET_ON_DEPLOY_ACTION            = action_field_hash("HasTargetOnDeployAction");
constexpr uint32_t H_RETURN_TO_ORIGIN                       = action_field_hash("ReturnToOrigin");
constexpr uint32_t H_RETURN_ON_TARGET_DEATH                 = action_field_hash("ReturnOnTargetDeath");
constexpr uint32_t H_RETURN_DELAY                           = action_field_hash("ReturnDelay");
constexpr uint32_t H_RETURN_WARP_ACTION                     = action_field_hash("ReturnWarpAction");
constexpr uint32_t H_RETURN_REQUIRES_LOCK                   = action_field_hash("ReturnRequiresLock");
constexpr uint32_t H_DELAY_RETURN_IF_MOVE_DISABLED          = action_field_hash("DelayReturnIfMoveDisabled");
constexpr uint32_t H_WARP_WINDOW_ACTIVE_KEY                 = action_field_hash("WarpWindowActiveKey");
constexpr uint32_t H_WARP_WINDOW_ORIGIN_X_KEY               = action_field_hash("WarpWindowOriginXKey");
constexpr uint32_t H_WARP_WINDOW_ORIGIN_Y_KEY               = action_field_hash("WarpWindowOriginYKey");

// Blowdart Evo
constexpr uint32_t H_STACK_AMOUNT_CHECKS                    = action_field_hash("StackAmountChecks");
constexpr uint32_t H_MAX_STACKS                             = action_field_hash("MaxStacks");
constexpr uint32_t H_SPAWN_INTERVAL                         = action_field_hash("SpawnInterval");
constexpr uint32_t H_AEO_LIST                               = action_field_hash("AeoList");
constexpr uint32_t H_ACTION_TO_GET_DATA_FROM                = action_field_hash("ActionToGetDataFrom");
constexpr uint32_t H_ACTION_TO_TAKE_DATA_FROM               = action_field_hash("ActionToTakeDataFrom");
constexpr uint32_t H_HIT_SPEED                              = action_field_hash("HitSpeed");
constexpr uint32_t H_CROWN_DMG_DMG_MUL                      = action_field_hash("CrownDamageDamageMultiplier");
constexpr uint32_t H_DAMAGE_LIST                            = action_field_hash("DamageList");
constexpr uint32_t H_SPECIAL_PROJECTILE                     = action_field_hash("SpecialProjectile");

// CannonBarrage & CannonProjectileSpawn
constexpr uint32_t H_BOMB_VERTICAL_OFFSETS                  = action_field_hash("BombVerticalOffsets");
constexpr uint32_t H_BOMB_ABSOLUTE_HORIZ_OFFSETS            = action_field_hash("BombAbsoluteHorizontalOffsets");
constexpr uint32_t H_BOMB_HORIZ_OFFSETS                     = action_field_hash("BombHorizontalOffsets");
constexpr uint32_t H_BOMB_AREA_EFFECT_OBJECTS               = action_field_hash("BombAreaEffectObjects");
constexpr uint32_t H_BOMB_PROJECTILE                        = action_field_hash("BombProjectile");
constexpr uint32_t H_BOMB_Z_OFFSET                          = action_field_hash("BombZOffset");

// GhostEvo
constexpr uint32_t H_SUMMON_DISTANCE                        = action_field_hash("SummonDistance");
constexpr uint32_t H_DAMAGE_AEO                             = action_field_hash("DamageAEO");
constexpr uint32_t H_DAMAGE_AEO_SPAWN_DELAY                 = action_field_hash("DamageAEOSpawnDelay");
constexpr uint32_t H_SUMMON_SPAWN_DELAY                     = action_field_hash("SummonSpawnDelay");
constexpr uint32_t H_LEFT_SUMMON_AREA_TYPE                  = action_field_hash("LeftSummonAreaType");
constexpr uint32_t H_RIGHT_SUMMON_AREA_TYPE                 = action_field_hash("RightSummonAreaType");
constexpr uint32_t H_SUMMON_ACTION_DATA                     = action_field_hash("SummonActionData");
constexpr uint32_t H_LEFT_SUMMON_TYPE                       = action_field_hash("LeftSummonType");
constexpr uint32_t H_RIGHT_SUMMON_TYPE                      = action_field_hash("RightSummonType");

// GoblinHutLifeState
constexpr uint32_t H_SPAWN_NUMBER                           = action_field_hash("SpawnNumber");
constexpr uint32_t H_SPAWN_OFFSET                           = action_field_hash("SpawnOffset");
constexpr uint32_t H_SINGLE_DEPLOY_OFFSET_ANGLE             = action_field_hash("SingleDeployOffsetAngle");
constexpr uint32_t H_ON_SPAWN_ACTION                        = action_field_hash("OnSpawnAction");
constexpr uint32_t H_ON_START_SPAWNING_ACTION               = action_field_hash("OnStartSpawningAction");
constexpr uint32_t H_ON_START_WAITING_ACTION                = action_field_hash("OnStartWaitingAction");

// GoblinsteinAbility
constexpr uint32_t H_TETHER_DURATION                        = action_field_hash("TetherDuration");
constexpr uint32_t H_TETHER_WIDTH                           = action_field_hash("TetherWidth");
constexpr uint32_t H_TETHER_DAMAGE                          = action_field_hash("TetherDamage");
constexpr uint32_t H_TETHER_CROWN_TOWER_DAMAGE              = action_field_hash("TetherCrownTowerDamage");
constexpr uint32_t H_TETHER_HIT_INTERVAL                    = action_field_hash("TetherHitInterval");
constexpr uint32_t H_TETHER_DAMAGE_TARGETS                  = action_field_hash("TetherDamageTargets");
constexpr uint32_t H_TETHER_HIT_ACTION                      = action_field_hash("TetherHitAction");
constexpr uint32_t H_TETHER_HIT_ACTION_INTERVAL             = action_field_hash("TetherHitActionInterval");
constexpr uint32_t H_DEATH_AREA_EFFECT_DATA                 = action_field_hash("DeathAreaEffectData");
constexpr uint32_t H_ON_TETHER_ACTIVATION_ACTION            = action_field_hash("OnTetherActivationAction");
constexpr uint32_t H_ON_TETHER_ACT_ON_CONNECTED             = action_field_hash("OnTetherActivationActionOnConnectedUnit");

// LaserBall
constexpr uint32_t H_DETECTION_RADIUS                       = action_field_hash("DetectionRadius");
constexpr uint32_t H_FIRST_HIT_DELAY                        = action_field_hash("FirstHitDelay");
constexpr uint32_t H_MAX_UNIT_PER_ACTION_LIST               = action_field_hash("MaxUnitPerActionList");
constexpr uint32_t H_ON_DETECTED_UNIT_ACTION_LIST           = action_field_hash("OnDetectedUnitActionList");

// ShapeSelector
constexpr uint32_t H_ONCE_PER_TARGET                        = action_field_hash("OncePerTarget");
constexpr uint32_t H_TARGET_SELECTION_MODE                  = action_field_hash("TargetSelectionMode");
constexpr uint32_t H_WAIT_FOR_TARGET                        = action_field_hash("WaitForTarget");
constexpr uint32_t H_PAUSE_TAGS                             = action_field_hash("PauseTags");
constexpr uint32_t H_PARENT_AS_INSTIGATOR_SELF              = action_field_hash("ParentAsInstigatorForSelfActions");
constexpr uint32_t H_ACTION_ON_SELF_WHEN_TRIGGERED          = action_field_hash("ActionOnSelfWhenTriggered");
constexpr uint32_t H_ACTION_ON_SELF_LEFT                    = action_field_hash("ActionOnSelfWhenTriggeredLeft");
constexpr uint32_t H_ACTION_ON_SELF_RIGHT                   = action_field_hash("ActionOnSelfWhenTriggeredRight");

// SpawnGuard
constexpr uint32_t H_APPEAR_BEHIND_AT_DISTANCE              = action_field_hash("AppearBehindAtDistance");
constexpr uint32_t H_TARGET_RADIUS                          = action_field_hash("TargetRadius");
constexpr uint32_t H_SPAWN_AEO                              = action_field_hash("SpawnAEO");

// MiniPekkaHeroQuest (TimerQuest)
constexpr uint32_t H_INTERVALS                              = action_field_hash("Intervals");
constexpr uint32_t H_INTERVAL_START_AT                      = action_field_hash("IntervalStartAt");
constexpr uint32_t H_START_TIMER_DELAY                      = action_field_hash("StartTimerDelay");
constexpr uint32_t H_MAX_RESETS                             = action_field_hash("MaxResets");
constexpr uint32_t H_UPGRADE_BAR_IF_TRUE                    = action_field_hash("UpgradeBarIfTrue");
constexpr uint32_t H_AMOUNT_TO_INCREASE_UPGRADE_BAR         = action_field_hash("AmountToIncreaseOnUpgradeBarList");
constexpr uint32_t H_ON_INTERVAL_REACHED_ACTION             = action_field_hash("OnIntervalReachedAction");
constexpr uint32_t H_AFFECTED_BY_HIT_SPEED                  = action_field_hash("AffectedByHitSpeed");

// Supplemental / Chaos 11
constexpr uint32_t H_MORPH_DATA                             = action_field_hash("MorphData");
constexpr uint32_t H_CHARGE_PERCENT                         = action_field_hash("ChargePercent");
constexpr uint32_t H_ALLOW_INVALID_TARGET                   = action_field_hash("AllowInvalidTarget");
[[maybe_unused]] constexpr uint32_t H_EVEN_WITH_COMBAT_DISABLED              = action_field_hash("EvenWithCombatComponentDisabled");
constexpr uint32_t H_SPAWN_DISTANCE_FROM_TARGET             = action_field_hash("SpawnDistanceFromTarget");
constexpr uint32_t H_SPAWN_PROJECTILE_TYPE                  = action_field_hash("SpawnProjectileType");
constexpr uint32_t H_DAMAGE_STAGES                          = action_field_hash("DamageStages");
constexpr uint32_t H_STAGE_DURATIONS                        = action_field_hash("StageDurations");
constexpr uint32_t H_MAX_BEAMS                              = action_field_hash("MaxBeams");
constexpr uint32_t H_RESET_ON_SHIELD_LOST                   = action_field_hash("ResetOnShieldLost");
[[maybe_unused]] constexpr uint32_t H_SPAWN_AS_CLONE                         = action_field_hash("SpawnAsClone");
[[maybe_unused]] constexpr uint32_t H_ADD_TO_SOURCE_GROUP                    = action_field_hash("AddToSourceGroup");
constexpr uint32_t H_PARENT_GO_AS_SOURCE                    = action_field_hash("ParentGOAsSource");

// ============================================================================
// Zero-Allocation Field & Table Helpers
// ============================================================================

inline const ActionRow* get_row(const ActionEnv& env, int32_t action_id) noexcept {
    if (env.host == nullptr || env.host->tables == nullptr) {
        return nullptr;
    }
    const auto& acts = env.host->tables->actions;
    if (action_id < 0 || static_cast<size_t>(action_id) >= acts.size()) {
        return nullptr;
    }
    return &acts[static_cast<size_t>(action_id)];
}

inline int32_t eval_expr_b(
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

inline int32_t eval_field_expr_b(
    const ActionEnv& env, const GameTables& tables, int32_t owner_id,
    int32_t action_id, uint32_t key_hash, int32_t context_id, int32_t fallback = 0) noexcept {
    const ActionField* f = tables.find_action_field(action_id, key_hash);
    if (f == nullptr) {
        return fallback;
    }
    if (f->type == AFT_EXPR) {
        return eval_expr_b(env, owner_id, f->val_a, context_id, fallback);
    }
    if (f->type == AFT_INT || f->type == AFT_BOOL) {
        return f->val_a;
    }
    return fallback;
}

inline std::string_view field_str(const GameTables& tables, int32_t action_id, uint32_t key_hash) noexcept {
    const ActionField* f = tables.find_action_field(action_id, key_hash);
    if (f == nullptr) {
        return {};
    }
    if (f->type == AFT_STRING) {
        return tables.str(f->val_a);
    }
    if (f->type == AFT_ACTION_REF || f->type == AFT_BUFF_REF || f->type == AFT_PROJ_REF
        || f->type == AFT_AOE_REF || f->type == AFT_UNIT_REF || f->type == AFT_FILTER_REF
        || f->type == AFT_RESOLVER_REF || f->type == AFT_SHAPE_REF) {
        return tables.str(f->val_b);
    }
    return {};
}

// Universal zero-alloc resolvers accepting BOTH AFT_*_REF and AFT_STRING (handles fields not in compile_tables ref lists)
inline int32_t resolve_filter_id(const GameTables& tables, std::string_view name) noexcept {
    if (name.empty()) return INVALID_ROW_INDEX;
    const int32_t fast = tables.find_filter_by_name(name);
    if (fast != INVALID_ROW_INDEX) return fast;
    for (size_t i = 0; i < tables.filters.size(); ++i) {
        if (tables.str(tables.filters[i].name) == name) return static_cast<int32_t>(i);
    }
    return INVALID_ROW_INDEX;
}

inline int32_t field_filter_ref(const GameTables& tables, int32_t action_id, uint32_t key_hash) noexcept {
    const ActionField* f = tables.find_action_field(action_id, key_hash);
    if (f == nullptr) return INVALID_ROW_INDEX;
    if (f->type == AFT_FILTER_REF) return f->val_a;
    if (f->type == AFT_STRING) return resolve_filter_id(tables, tables.str(f->val_a));
    return INVALID_ROW_INDEX;
}

inline int32_t resolve_aoe_id(const GameTables& tables, std::string_view name) noexcept {
    if (name.empty()) return INVALID_ROW_INDEX;
    const int32_t fast = tables.find_area_effect_by_name(name);
    if (fast != INVALID_ROW_INDEX) return fast;
    for (size_t i = 0; i < tables.area_effects.size(); ++i) {
        if (tables.str(tables.area_effects[i].name) == name) return static_cast<int32_t>(i);
    }
    return INVALID_ROW_INDEX;
}

inline int32_t field_aoe_ref(const GameTables& tables, int32_t action_id, uint32_t key_hash) noexcept {
    const ActionField* f = tables.find_action_field(action_id, key_hash);
    if (f == nullptr) return INVALID_ROW_INDEX;
    if (f->type == AFT_AOE_REF) return f->val_a;
    if (f->type == AFT_STRING) return resolve_aoe_id(tables, tables.str(f->val_a));
    return INVALID_ROW_INDEX;
}

inline int32_t resolve_proj_id(const GameTables& tables, std::string_view name) noexcept {
    if (name.empty()) return INVALID_ROW_INDEX;
    const int32_t fast = tables.find_projectile_by_name(name);
    if (fast != INVALID_ROW_INDEX) return fast;
    for (size_t i = 0; i < tables.projectiles.size(); ++i) {
        if (tables.str(tables.projectiles[i].name) == name) return static_cast<int32_t>(i);
    }
    return INVALID_ROW_INDEX;
}

inline int32_t field_proj_ref(const GameTables& tables, int32_t action_id, uint32_t key_hash) noexcept {
    const ActionField* f = tables.find_action_field(action_id, key_hash);
    if (f == nullptr) return INVALID_ROW_INDEX;
    if (f->type == AFT_PROJ_REF) return f->val_a;
    if (f->type == AFT_STRING) return resolve_proj_id(tables, tables.str(f->val_a));
    return INVALID_ROW_INDEX;
}

inline int32_t resolve_buff_id(const GameTables& tables, std::string_view name) noexcept {
    if (name.empty()) return INVALID_ROW_INDEX;
    const int32_t fast = tables.find_buff_by_name(name);
    if (fast != INVALID_ROW_INDEX) return fast;
    for (size_t i = 0; i < tables.buffs.size(); ++i) {
        if (tables.str(tables.buffs[i].name) == name) return static_cast<int32_t>(i);
    }
    return INVALID_ROW_INDEX;
}

inline int32_t field_buff_ref(const GameTables& tables, int32_t action_id, uint32_t key_hash) noexcept {
    const ActionField* f = tables.find_action_field(action_id, key_hash);
    if (f == nullptr) return INVALID_ROW_INDEX;
    if (f->type == AFT_BUFF_REF) return f->val_a;
    if (f->type == AFT_STRING) return resolve_buff_id(tables, tables.str(f->val_a));
    return INVALID_ROW_INDEX;
}

inline int32_t resolve_unit_id(const GameTables& tables, std::string_view name) noexcept {
    if (name.empty()) return INVALID_ROW_INDEX;
    const int32_t fast = tables.find_unit_by_name(name);
    if (fast != INVALID_ROW_INDEX) return fast;
    for (size_t i = 0; i < tables.units.size(); ++i) {
        if (tables.str(tables.units[i].name) == name) return static_cast<int32_t>(i);
    }
    return INVALID_ROW_INDEX;
}

inline int32_t field_unit_ref(const GameTables& tables, int32_t action_id, uint32_t key_hash) noexcept {
    const ActionField* f = tables.find_action_field(action_id, key_hash);
    if (f == nullptr) return INVALID_ROW_INDEX;
    if (f->type == AFT_UNIT_REF) return f->val_a;
    if (f->type == AFT_STRING) return resolve_unit_id(tables, tables.str(f->val_a));
    return INVALID_ROW_INDEX;
}

inline int32_t resolve_action_id(const GameTables& tables, std::string_view name) noexcept {
    if (name.empty()) return INVALID_ROW_INDEX;
    const int32_t fast = tables.find_action_by_name(name);
    if (fast != INVALID_ROW_INDEX) return fast;
    for (size_t i = 0; i < tables.actions.size(); ++i) {
        if (tables.str(tables.actions[i].name) == name) return static_cast<int32_t>(i);
    }
    return INVALID_ROW_INDEX;
}

inline int32_t field_action_ref(const GameTables& tables, int32_t action_id, uint32_t key_hash) noexcept {
    const ActionField* f = tables.find_action_field(action_id, key_hash);
    if (f == nullptr) return INVALID_ROW_INDEX;
    if (f->type == AFT_ACTION_REF) return f->val_a;
    if (f->type == AFT_STRING) return resolve_action_id(tables, tables.str(f->val_a));
    return INVALID_ROW_INDEX;
}

inline int32_t field_resolver_ref(const GameTables& tables, int32_t action_id, uint32_t key_hash) noexcept {
    const ActionField* f = tables.find_action_field(action_id, key_hash);
    if (f == nullptr) return INVALID_ROW_INDEX;
    if (f->type == AFT_RESOLVER_REF) return f->val_a;
    if (f->type == AFT_STRING) {
        const std::string_view nm = tables.str(f->val_a);
        const int32_t fast = tables.find_target_resolver_by_name(nm);
        if (fast != INVALID_ROW_INDEX) return fast;
        for (size_t i = 0; i < tables.target_resolvers.size(); ++i) {
            if (tables.str(tables.target_resolvers[i].name) == nm) return static_cast<int32_t>(i);
        }
    }
    return INVALID_ROW_INDEX;
}

inline int32_t field_shape_ref(const GameTables& tables, int32_t action_id, uint32_t key_hash) noexcept {
    const ActionField* f = tables.find_action_field(action_id, key_hash);
    if (f == nullptr) return INVALID_ROW_INDEX;
    if (f->type == AFT_SHAPE_REF) return f->val_a;
    if (f->type == AFT_STRING) {
        const std::string_view nm = tables.str(f->val_a);
        const int32_t fast = tables.find_shape_by_name(nm);
        if (fast != INVALID_ROW_INDEX) return fast;
        for (size_t i = 0; i < tables.shapes.size(); ++i) {
            if (tables.str(tables.shapes[i].name) == nm) return static_cast<int32_t>(i);
        }
    }
    return INVALID_ROW_INDEX;
}

// Build a stack-local RarityTable from tables.rarities (zero heap alloc)
inline const RarityTable* resolve_rarity_table(
    const GameTables& tables, int32_t rarity_id, RarityTable& scratch) noexcept {
    if (rarity_id >= 0 && static_cast<size_t>(rarity_id) < tables.rarities.size()) {
        const RarityRow& rr = tables.rarities[static_cast<size_t>(rarity_id)];
        scratch.name = "";
        scratch.relative_level = rr.relative_level;
        scratch.level_count = rr.level_count;
        const int32_t cnt = rr.power_level_multiplier.count < RarityTable::MAX_MULTIPLIERS
                                ? rr.power_level_multiplier.count
                                : RarityTable::MAX_MULTIPLIERS;
        scratch.multiplier_count = cnt;
        const int32_t* mults = tables.ints_ptr(rr.power_level_multiplier);
        for (int32_t i = 0; i < cnt; ++i) {
            scratch.power_level_multiplier[i] = mults[i];
        }
        return &scratch;
    }
    switch (rarity_id) {
        case RARITY_RARE: return &RarityTable::RARE;
        case RARITY_EPIC: return &RarityTable::EPIC;
        case RARITY_LEGENDARY: return &RarityTable::LEGENDARY;
        case RARITY_CHAMPION: return &RarityTable::CHAMPION;
        case RARITY_EXPERIMENTAL: return &RarityTable::EXPERIMENTAL;
        default: return &RarityTable::COMMON;
    }
}

inline int32_t scale_card_damage(
    const GameTables& tables, int32_t base, int32_t packed_level, int32_t rarity_id) noexcept {
    RarityTable scratch{};
    const RarityTable* rt = resolve_rarity_table(tables, rarity_id, scratch);
    return LevelScaling::scale(ScalingGlobals::standard(), base, packed_level, ScalingMode::CARD_DAMAGE, rt);
}

inline int32_t collect_resolver_b(
    const ActionEnv& env, const GameTables& tables, int32_t owner_id,
    const TargetResolverRow& resolver, ActionResolverCandidate* out_buf, int32_t max_out) noexcept {
    if (resolver.filter_id == INVALID_ROW_INDEX || resolver.shape_id == INVALID_ROW_INDEX) {
        return 0;
    }
    if (resolver.shape_id < 0 || static_cast<size_t>(resolver.shape_id) >= tables.shapes.size()) {
        return 0;
    }
    const ShapeRow& shape = tables.shapes[static_cast<size_t>(resolver.shape_id)];
    if (shape.shape_class == SHAPE_GLOBAL) {
        if (env.host->collect_census == nullptr) return 0;
        return env.host->collect_census(env.host->ctx, owner_id, resolver.filter_id, out_buf, max_out);
    }
    if (shape.shape_class == SHAPE_CONE || shape.shape_class == SHAPE_CIRCLE) {
        if (env.host->collect_cone == nullptr) return 0;
        return env.host->collect_cone(
            env.host->ctx, owner_id, resolver.filter_id, ConeShape::from_shape_row(shape), out_buf, max_out);
    }
    return 0;
}

inline TagMask tag_mask_by_name(const GameTables& tables, std::string_view name) noexcept {
    TagMask m{};
    for (const GameTagRow& t : tables.game_tags) {
        if (tables.str(t.name) == name) {
            m.set(t.row_index);
            break;
        }
    }
    return m;
}

inline int32_t query_circle_safe(
    const ActionEnv& env, const ActionBatchBHostOps* b,
    int32_t asker_id, int32_t cx, int32_t cy, int32_t radius,
    int32_t filter_id, bool centre_only, int32_t* out_ids, int32_t max_out) noexcept {
    if (b != nullptr && b->query_circle != nullptr) {
        return b->query_circle(env.host->ctx, asker_id, cx, cy, radius, filter_id, centre_only, out_ids, max_out);
    }
    return 0;
}

// ============================================================================
// Strict-Aliasing-Safe POD Payload Helpers (All <= 80 bytes!)
// ============================================================================

template <typename T>
inline T load_payload(const ActionInstance& inst) noexcept {
    static_assert(sizeof(T) <= sizeof(ActionInstancePayload), "Batch B payload exceeds 80 bytes");
    static_assert(std::is_trivially_copyable_v<T>, "Batch B payload must be trivially copyable POD");
    T out{};
    std::memcpy(&out, inst.payload.bytes, sizeof(T));
    return out;
}

template <typename T>
inline void store_payload(ActionInstance& inst, const T& val) noexcept {
    static_assert(sizeof(T) <= sizeof(ActionInstancePayload), "Batch B payload exceeds 80 bytes");
    static_assert(std::is_trivially_copyable_v<T>, "Batch B payload must be trivially copyable POD");
    std::memcpy(inst.payload.bytes, &val, sizeof(T));
}

// ============================================================================
// Batch B Per-Action POD Payload Structs (all <= 80 bytes, zero heap)
// ============================================================================

struct PayloadTaunt {
    int32_t forced_id = INVALID_ENTITY_ID;
    int32_t duration_ms = 0;
    int32_t falloff_ms = 0;
};

struct PayloadCounter {
    int32_t elapsed_ms = 0;
    int32_t cooldown_ms = 0;
    int32_t counters = 0;
};

struct PayloadBurstAttack {
    int32_t charges = 0;
    int32_t recharge_ms = 0;
    int32_t depleted = 0;
};

struct PayloadLumberjackGhostWait {
    int32_t timer_ms = 0;
    int32_t armed = 0;
    int32_t about_to_die = 0;
    int32_t buff_consider_id = INVALID_ROW_INDEX;
    int32_t buff_override_id = INVALID_ROW_INDEX;
};

struct PayloadPopBalloons {
    int32_t left = 0;
};

struct PayloadGiantBufferBuff {
    static constexpr int32_t MAX_HITS = 12;
    int32_t source_id = INVALID_ENTITY_ID;
    int32_t rarity_id = RARITY_COMMON;
    int32_t packed_level = 0;
    int32_t counter = 0;
    int32_t phase = 0;          // 1 = RUNNING, 2 = FINISHING
    int32_t countdown_ms = 0;
    int32_t on_projectile = 0;
    int32_t hit_count = 0;
    int32_t hit_ids[MAX_HITS] = {};
};

struct PayloadGiantBufferVisual {
    int32_t remaining_ms = 0;
};

struct PayloadCollectFriends {
    static constexpr int32_t MAX_SLOTS = 8;
    int32_t state = 1; // 0=COOLING, 1=LOOKING, 2=WAITING, 3=FIRING
    int32_t counter_ms = 0;
    int16_t buffed_count = 0;
    int16_t req_count = 0;
    int32_t buffed[MAX_SLOTS] = {};
    int32_t requested[MAX_SLOTS] = {};
};

struct PayloadChefCooking {
    int32_t full = 0;
    int32_t delay_ms = 0;
    int32_t bar = 0;
    int32_t tower_id = -1;
    int32_t throw_ms = -1;
    int32_t target_id = -1;
};

struct PayloadAirToGround {
    int32_t height = -1;
    int32_t counter = -1;
    int32_t phase = 0;    // 0=GROUND, 1=DESCENDING, 2=HELD, 3=CLIMBING
    int32_t hovering = 0;
};

struct PayloadGroundToAir {
    int32_t row_height = 0;
    int32_t counter = 0;
    int32_t phase = 1;    // 1=CLIMBING, 2=HELD, 3=DESCENDING
};

struct PayloadArcPull {
    int32_t start_x = 0;
    int32_t start_y = 0;
    int32_t dest_x = 0;
    int32_t dest_y = 0;
    int32_t elapsed = 0;
    int32_t duration = 0;
};

struct PayloadWarpFlight {
    int32_t target_id = INVALID_ENTITY_ID;
    int32_t dest_x = 0;
    int32_t dest_y = 0;
    int32_t speed = 0;
};

struct PayloadBossBandit {
    int32_t warp_tick = 0;
    int32_t lock_tick = 0;
    int32_t locked = 0;
    int32_t release_ms = 0;
};

struct PayloadUppercut {
    int32_t target_id = INVALID_ENTITY_ID;
    int32_t pushed = 0;
    int32_t delay = 0;
};

struct PayloadDamagingPushBack {
    static constexpr int32_t MAX_HIT = 18;
    int32_t hit_id = 0;
    int32_t hit_count = 0;
    int32_t hit_ids[MAX_HIT] = {};
};

struct PayloadCapture {
    static constexpr int32_t MAX_CAP = 6;
    static constexpr int32_t MAX_LEN = 8;
    static constexpr int32_t MAX_CLM = 4;
    int32_t hit_timer_ms = 0;
    int32_t cooldown_ms = 0;
    uint8_t cap_count = 0;
    uint8_t len_count = 0;
    uint8_t claimed_count = 0;
    uint8_t complete_mask = 0;
    int32_t captured[MAX_CAP] = {};
    uint16_t times_ms[MAX_CAP] = {};
    uint16_t lengths[MAX_LEN] = {};
    int32_t claimed[MAX_CLM] = {};
};

struct PayloadGoblinDrillRelocate {
    int32_t phase = 1;
    int32_t timer_ms = 0;
    int32_t x = 0;
    int32_t y = 0;
    int32_t index = -1;
    int32_t backward = 0;
    int32_t moving = 0;
};

struct PayloadBarbReRoll {
    int32_t counter = 0;
    int32_t projectile_id = INVALID_ENTITY_ID;
    int32_t launched = 0;
    int32_t deflections = 0;
};

struct PayloadRolling {
    static constexpr int32_t MAX_HIT = 14;
    int32_t dest_x = 0;
    int32_t dest_y = 0;
    int32_t seen_deflections = 0;
    int32_t rolled_x = 0;
    int32_t rolled_y = 0;
    int32_t hit_count = 0;
    int32_t hit_ids[MAX_HIT] = {};
};

struct PayloadExecutioner {
    int32_t packed_level = 0;
    int32_t rarity_id = RARITY_COMMON;
    int32_t last_hit_id = -1;
};

struct PayloadChainProj {
    static constexpr int32_t MAX_REM = 10;
    int32_t instigator_id = -1;
    int32_t projectile_id = -1;
    int32_t x = 0;
    int32_t y = 0;
    int32_t z = 0;
    int32_t hops = 0;
    int32_t time_ms = 0;
    int32_t hop_timer_ms = -1;
    int32_t prev_id = -1;
    int32_t rem_count = 0;
    int32_t remembered[MAX_REM] = {};
};

struct PayloadAttackChain {
    static constexpr int32_t MAX_REACHED = 15;
    int32_t phase = 0; // 0=WAITING, 1=MOVING
    int32_t links = 0;
    int32_t elapsed_ms = 0;
    int32_t buff_on = 0;
    int32_t reached_count = 0;
    int32_t reached[MAX_REACHED] = {};
};

struct PayloadDashingChain {
    static constexpr int32_t MAX_HIT = 16;
    int32_t phase = 0; // 0=WAITING, 1=DASHING
    int32_t links = 0;
    int32_t was_dashing = 0;
    int32_t hit_count = 0;
    int32_t hit[MAX_HIT] = {};
};

struct PayloadHunterNet {
    int32_t cooldown_ms = 0;
    int32_t cast_ms = 0;
    int32_t target_id = -1;
};

struct PayloadMusketeerSnipe {
    int32_t rounds = 0;
    int32_t locked = 0;
    int32_t held_id = -1;
    int32_t candidate_id = -1;
};

struct PayloadTargetIndicator {
    static constexpr int32_t MAX_ATK = 5;
    int32_t load_ms = 0;
    int32_t cooldown_ms = -1;
    int32_t atk_count = 0;
    int32_t times_ms[MAX_ATK] = {};
    int32_t signals[MAX_ATK] = {};
    int32_t projectiles[MAX_ATK] = {};
};

struct PayloadSetIndicator {
    int32_t counter_ms = -1;
    int32_t target_id = -1;
    int32_t pinned = 0;
    int32_t pinned_x = 0;
    int32_t pinned_y = 0;
};

struct PayloadMegaMinion {
    int32_t warp_requested = 0;
    int32_t target_id = -1;
    int32_t target_x = 0;
    int32_t target_y = 0;
    int32_t state = 0; // 0=IDLE, 1=FLYING, 2=WAITING, 3=RETURNING
    int32_t origin_x = 0;
    int32_t origin_y = 0;
    int32_t wait_tick = 0;
};

struct PayloadBlowdartCtrl {
    static constexpr int32_t MAX_AREAS = 9;
    static constexpr int32_t FLAG_ACTIVE = 1 << 0;
    static constexpr int32_t FLAG_COUNTS_HITS = 1 << 1;
    static constexpr int32_t FLAG_THROWER_GONE = 1 << 2;
    static constexpr int32_t FLAG_IS_COPY = 1 << 3;
    int32_t darts = 0;
    int32_t stack = 0;
    int32_t maxed = 0;
    int32_t timer = 0;
    int32_t thrower = INVALID_ENTITY_ID;
    int32_t left_ms = 0;
    int32_t flags_bits = 0;
    int32_t level_index = 0;
    int32_t packed_level = 0;
    int32_t side = 0;
    int32_t area_count = 0;
    int32_t areas[MAX_AREAS] = {};
};

struct PayloadBlowdartDmg {
    int32_t clock_ms = 0;
    int32_t amount = 0;
    int32_t side = -1;
    int32_t left_ms = 0;
    int32_t thrower = INVALID_ENTITY_ID;
};

struct PayloadBlowdartSelect {
    int32_t cause_id = INVALID_ENTITY_ID;
};

struct PayloadGhostEvo {
    int32_t latch = 1;
    int32_t ref_id = INVALID_ENTITY_ID;
    int32_t point_x = 0;
    int32_t point_y = 0;
    int32_t countdown_ms = 0;
};

struct PayloadGhostSummon {
    int32_t unit_id = INVALID_ROW_INDEX;
    int32_t ref_id = INVALID_ENTITY_ID;
    int32_t point_x = 0;
    int32_t point_y = 0;
    int32_t countdown_ms = 0;
};

struct PayloadGoblinHut {
    int32_t timer_ms = 0;
    int32_t target_id = -1;
    int32_t lost = 0;
    int32_t count = 0;
};

struct PayloadGoblinstein {
    static constexpr int32_t MAX_ACTIONED = 13;
    int32_t state = 0; // 0=CONNECTING, 1=WAITING, 2=CASTING, 3=TETHERING
    int32_t connected_id = INVALID_ENTITY_ID;
    int32_t death_area_made = 0;
    int32_t remaining_ms = 0;
    int32_t hit_timer_ms = -1;
    int32_t action_timer_ms = -1;
    int32_t actioned_count = 0;
    int32_t actioned[MAX_ACTIONED] = {};
};

struct PayloadLaserBall {
    int32_t timer_ms = 0;
};

struct PayloadShapeSelector {
    static constexpr int32_t MAX_ITEMS = 9;
    int32_t due_count = 0;
    int32_t hit_count = 0;
    int32_t due[MAX_ITEMS] = {};
    int32_t hit[MAX_ITEMS] = {};
};

struct PayloadSpawnGuard {
    int32_t is_guard_run = 0;
    int32_t x = 0;
    int32_t y = 0;
    int32_t charging = 0;
    int32_t area_id = -1;
};

struct PayloadRampingBeam {
    static constexpr int32_t MAX_BEAMS = 3;
    int32_t load_ms = 0;
    int32_t beam_count = 0;
    int32_t target_id[MAX_BEAMS] = {INVALID_ENTITY_ID, INVALID_ENTITY_ID, INVALID_ENTITY_ID};
    int32_t stage[MAX_BEAMS] = {};
    int32_t stage_timer_ms[MAX_BEAMS] = {};
    int32_t hit_timer_ms[MAX_BEAMS] = {};
    int32_t had_shield[MAX_BEAMS] = {};
};

static_assert(sizeof(PayloadGiantBufferBuff) <= 80);
static_assert(sizeof(PayloadCollectFriends) <= 80);
static_assert(sizeof(PayloadDamagingPushBack) <= 80);
static_assert(sizeof(PayloadCapture) <= 80);
static_assert(sizeof(PayloadRolling) <= 80);
static_assert(sizeof(PayloadChainProj) <= 80);
static_assert(sizeof(PayloadAttackChain) <= 80);
static_assert(sizeof(PayloadDashingChain) <= 80);
static_assert(sizeof(PayloadTargetIndicator) <= 80);
static_assert(sizeof(PayloadBlowdartCtrl) <= 80);
static_assert(sizeof(PayloadGoblinstein) <= 80);
static_assert(sizeof(PayloadShapeSelector) <= 80);
static_assert(sizeof(PayloadRampingBeam) <= 80);

// ============================================================================
// [1] Taunt — Ported from crforge core/src/main/java/org/crforge/core/battle/action/Taunt.java
//     & battle/unit/TauntRun.java @ c82e2d0f (https://github.com/voonhous/crforge)
// ============================================================================

inline bool taunt_is_rider(const ActionHostOps* host, const ActionBatchBHostOps* b, int32_t owner_id) noexcept {
    if (b == nullptr || b->entity_parent_id == nullptr) return false;
    const bool is_char = host->entity_is_character != nullptr && host->entity_is_character(host->ctx, owner_id);
    return is_char && b->entity_parent_id(host->ctx, owner_id) != INVALID_ENTITY_ID;
}

inline bool taunt_reach(
    const ActionHostOps* host, const ActionBatchBHostOps* b, int32_t owner_id, int32_t forced_id) noexcept {
    const bool is_bldg = b != nullptr && b->entity_is_building != nullptr && b->entity_is_building(host->ctx, owner_id);
    if (!is_bldg && !taunt_is_rider(host, b, owner_id)) {
        return true;
    }
    if (b == nullptr || b->entity_sight_range == nullptr || b->entity_radius == nullptr) {
        return true;
    }
    int32_t sight = b->entity_sight_range(host->ctx, owner_id);
    if (pathfinding_globals::ADD_CHARACTER_RANGE_TO_RADIUS) {
        sight = wrap_add(sight, b->entity_radius(host->ctx, owner_id));
    }
    const int32_t radius = b->entity_radius(host->ctx, forced_id);
    const int32_t outer = wrap_add(radius, sight);
    const int32_t dx = wrap_sub(
        host->entity_x ? host->entity_x(host->ctx, forced_id) : 0,
        host->entity_x ? host->entity_x(host->ctx, owner_id) : 0);
    const int32_t dy = wrap_sub(
        host->entity_y ? host->entity_y(host->ctx, forced_id) : 0,
        host->entity_y ? host->entity_y(host->ctx, owner_id) : 0);
    const uint32_t squared = static_cast<uint32_t>(wrap_add(wrap_mul(dy, dy), wrap_mul(dx, dx)));
    const uint32_t outer_sq = static_cast<uint32_t>(wrap_mul(outer, outer));
    if (outer_sq < squared) {
        return false;
    }
    const int32_t min_r = b->entity_min_range != nullptr ? b->entity_min_range(host->ctx, owner_id) : 0;
    const int32_t inner_raw = wrap_sub(min_r, radius);
    const int32_t inner = inner_raw > 0 ? inner_raw : 0;
    const uint32_t inner_sq = static_cast<uint32_t>(wrap_mul(inner, inner));
    return inner_sq <= squared;
}

inline void taunt_end(
    const GameTables& tables, const ActionHostOps* host, const ActionBatchBHostOps* b,
    int32_t owner_id, ActionInstance& inst) noexcept {
    if (inst.is_finished()) return;
    inst.finish();
    if (!tables.action_field_bool(inst.action_id, H_REMOVE_BUFF_ON_DEATH, true)) {
        return;
    }
    if (b == nullptr || b->remove_buff_row == nullptr) return;
    const int32_t valid_b = field_buff_ref(tables, inst.action_id, H_VALID_TARGET_BUFF);
    if (valid_b != INVALID_ROW_INDEX) {
        b->remove_buff_row(host->ctx, owner_id, valid_b);
    }
    const int32_t inv_b = field_buff_ref(tables, inst.action_id, H_INVALID_TARGET_BUFF);
    if (inv_b != INVALID_ROW_INDEX) {
        b->remove_buff_row(host->ctx, owner_id, inv_b);
    }
}

inline void taunt_drop(
    const GameTables& tables, const ActionHostOps* host, const ActionBatchBHostOps* b,
    int32_t owner_id, ActionInstance& inst) noexcept {
    if (b != nullptr) {
        if (b->set_retarget_cooldown != nullptr) b->set_retarget_cooldown(host->ctx, owner_id, 0);
        if (b->set_reference != nullptr) b->set_reference(host->ctx, owner_id, INVALID_ENTITY_ID, false, false, false, false);
    }
    taunt_end(tables, host, b, owner_id, inst);
}

inline void taunt_force(
    const GameTables& tables, const ActionHostOps* host, const ActionBatchBHostOps* b,
    int32_t owner_id, int32_t forced_id, int32_t duration_ms, bool skip_recheck) noexcept {
    if (b != nullptr && b->set_reference != nullptr) {
        b->set_reference(host->ctx, owner_id, forced_id, false, false, skip_recheck, false);
    }
    if (host->raise_watched_tags != nullptr) {
        host->raise_watched_tags(host->ctx, owner_id, tables.entity_flags.lock_target);
    }
    if (b != nullptr && b->set_retarget_cooldown != nullptr) {
        b->set_retarget_cooldown(host->ctx, owner_id, duration_ms > 0 ? duration_ms : 0);
    }
}

inline void taunt_arm(
    const GameTables& tables, const ActionHostOps* host, const ActionBatchBHostOps* b,
    int32_t owner_id, ActionInstance& inst, PayloadTaunt& p) noexcept {
    const bool resets_on_dist = tables.action_field_bool(inst.action_id, H_RESETS_ON_DISTANCE, true);
    if (resets_on_dist && !taunt_reach(host, b, owner_id, p.forced_id)) {
        taunt_end(tables, host, b, owner_id, inst);
        return;
    }
    const int32_t unit_id = (b != nullptr && b->entity_unit_id != nullptr) ? b->entity_unit_id(host->ctx, owner_id) : INVALID_ROW_INDEX;
    const UnitRow* urow = (unit_id >= 0 && static_cast<size_t>(unit_id) < tables.units.size())
                              ? &tables.units[static_cast<size_t>(unit_id)]
                              : nullptr;
    const bool onto_bldg = b != nullptr && b->entity_is_building != nullptr && b->entity_is_building(host->ctx, p.forced_id);
    const bool forced_air = b != nullptr && b->entity_layer_air != nullptr && b->entity_layer_air(host->ctx, p.forced_id);
    const TagMask forced_tags = host->entity_tags != nullptr ? host->entity_tags(host->ctx, p.forced_id) : TagMask{};
    const bool flies = forced_air && !forced_tags.any(tables.entity_flags.force_is_air);
    const bool atk_air = urow != nullptr && urow->attacks_air != 0;
    const bool atk_gnd = urow == nullptr || urow->attacks_ground != 0;
    const bool able = flies ? atk_air : (atk_gnd || !atk_air);
    const bool tgt_only_troops = urow != nullptr && urow->target_only_troops != 0;
    const bool tgt_only_bldgs = urow != nullptr && urow->target_only_buildings != 0;
    const bool valid = able && !(onto_bldg ? tgt_only_troops : tgt_only_bldgs);
    const bool recheck = onto_bldg || taunt_is_rider(host, b, owner_id);
    const bool is_crown = b != nullptr && b->entity_is_crown_tower != nullptr && b->entity_is_crown_tower(host->ctx, owner_id);
    const bool crown_valid = is_crown && (b->entity_validates_target == nullptr || b->entity_validates_target(host->ctx, owner_id, p.forced_id, true));

    int32_t chosen_buff = INVALID_ROW_INDEX;
    if (crown_valid) {
        p.duration_ms = tables.action_field_int(inst.action_id, H_CROWN_TOWER_DURATION, 0);
        if (taunt_reach(host, b, owner_id, p.forced_id)) {
            taunt_force(tables, host, b, owner_id, p.forced_id, p.duration_ms, false);
        }
        chosen_buff = field_buff_ref(tables, inst.action_id, H_CROWN_TOWER_BUFF);
    } else if (valid) {
        p.duration_ms = tables.action_field_int(inst.action_id, H_VALID_DURATION, 0);
        const int32_t st = host->entity_state != nullptr ? host->entity_state(host->ctx, owner_id) : entity_state::STANDING;
        const int32_t dw = (b != nullptr && b->entity_dash_windup_ms != nullptr) ? b->entity_dash_windup_ms(host->ctx, owner_id) : 0;
        if ((!recheck || taunt_reach(host, b, owner_id, p.forced_id)) && st != entity_state::DASHING && dw <= 0) {
            taunt_force(tables, host, b, owner_id, p.forced_id, p.duration_ms, true);
        }
        chosen_buff = field_buff_ref(tables, inst.action_id, H_VALID_TARGET_BUFF);
    } else {
        const int32_t inv_b = field_buff_ref(tables, inst.action_id, H_INVALID_TARGET_BUFF);
        if (inv_b != INVALID_ROW_INDEX) {
            p.duration_ms = tables.action_field_int(inst.action_id, H_INVALID_DURATION, 0);
            if (!recheck || taunt_reach(host, b, owner_id, p.forced_id)) {
                taunt_force(tables, host, b, owner_id, p.forced_id, p.duration_ms, true);
            }
            chosen_buff = inv_b;
        }
    }
    if (chosen_buff != INVALID_ROW_INDEX && host->spawn_buff != nullptr) {
        host->spawn_buff(host->ctx, owner_id, chosen_buff, p.duration_ms, p.forced_id, false);
    }
    if (p.duration_ms == 0) {
        taunt_end(tables, host, b, owner_id, inst);
    }
}

inline void taunt_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadTaunt p = load_payload<PayloadTaunt>(inst);

    const int32_t st = host->entity_state != nullptr ? host->entity_state(host->ctx, owner_id) : entity_state::STANDING;
    const bool is_bldg = b != nullptr && b->entity_is_building != nullptr && b->entity_is_building(host->ctx, owner_id);
    const bool unit = !is_bldg;
    const bool ug = b != nullptr && b->entity_underground != nullptr && b->entity_underground(host->ctx, owner_id);
    if (ug || st == entity_state::SPAWN_PATHFIND) {
        taunt_drop(tables, host, b, owner_id, inst);
        store_payload(inst, p);
        return;
    }

    p.duration_ms = wrap_sub(p.duration_ms, TICK_MS);
    if (p.duration_ms <= 0) {
        if (tables.action_field_bool(inst.action_id, H_RESET_ON_EXPIRATION, true)) {
            p.falloff_ms = wrap_sub(p.falloff_ms, TICK_MS);
            if (p.falloff_ms <= 0) {
                if (b != nullptr && b->set_retarget_cooldown != nullptr) b->set_retarget_cooldown(host->ctx, owner_id, 0);
                if (st != entity_state::ATTACKING) {
                    if (b != nullptr && b->set_retarget_cooldown != nullptr) b->set_retarget_cooldown(host->ctx, owner_id, 0);
                    if (b != nullptr && b->set_reference != nullptr) {
                        b->set_reference(host->ctx, owner_id, INVALID_ENTITY_ID, false, true, false, false);
                    }
                }
            }
        }
        taunt_end(tables, host, b, owner_id, inst);
        store_payload(inst, p);
        return;
    }

    const bool forced_alive = p.forced_id != INVALID_ENTITY_ID
                              && (host->entity_alive == nullptr || host->entity_alive(host->ctx, p.forced_id));
    if (!forced_alive) {
        taunt_drop(tables, host, b, owner_id, inst);
        store_payload(inst, p);
        return;
    }

    const auto is_referenced = [&]() noexcept -> bool {
        if (p.forced_id == INVALID_ENTITY_ID || b == nullptr || b->entity_reference_id == nullptr) return false;
        return b->entity_reference_id(host->ctx, owner_id) == p.forced_id;
    };
    const bool forced_captured =
        host->entity_tags != nullptr
        && host->entity_tags(host->ctx, p.forced_id).any(tables.entity_flags.captured);

    if (forced_captured && is_referenced()) {
        if (b != nullptr && b->set_retarget_cooldown != nullptr) b->set_retarget_cooldown(host->ctx, owner_id, 0);
        if (b != nullptr && b->set_reference != nullptr) {
            b->set_reference(host->ctx, owner_id, INVALID_ENTITY_ID, false, false, false, false);
        }
    }

    if (unit && !taunt_is_rider(host, b, owner_id)) {
        const bool tgt_on = host->entity_targeting_active == nullptr || host->entity_targeting_active(host->ctx, owner_id);
        if (tgt_on && !is_referenced()) {
            const int32_t dw = (b != nullptr && b->entity_dash_windup_ms != nullptr) ? b->entity_dash_windup_ms(host->ctx, owner_id) : 0;
            const TagMask otags = host->entity_tags != nullptr ? host->entity_tags(host->ctx, owner_id) : TagMask{};
            if (!forced_captured && st != entity_state::DASHING && dw <= 0 && !otags.any(tables.entity_flags.dashing)) {
                if (b != nullptr && b->mark_target != nullptr) b->mark_target(host->ctx, owner_id, p.forced_id, 1);
                taunt_force(tables, host, b, owner_id, p.forced_id, p.duration_ms, true);
            }
        }
    } else {
        const bool allow_retarget = tables.action_field_bool(inst.action_id, H_ALLOW_BUILDING_RETARGETING, false);
        const bool resets_dist = tables.action_field_bool(inst.action_id, H_RESETS_ON_DISTANCE, true);
        if (taunt_reach(host, b, owner_id, p.forced_id)) {
            if (allow_retarget && !forced_captured) {
                if (b != nullptr && b->set_reference != nullptr) {
                    b->set_reference(host->ctx, owner_id, p.forced_id, false, false, true, false);
                }
                if (host->raise_watched_tags != nullptr) {
                    host->raise_watched_tags(host->ctx, owner_id, tables.entity_flags.lock_target);
                }
            }
            if (resets_dist) {
                p.falloff_ms = tables.action_field_int(inst.action_id, H_FALLOFF_DELAY, 0);
            }
        } else {
            if (resets_dist) {
                p.falloff_ms = wrap_sub(p.falloff_ms, TICK_MS);
                if (p.falloff_ms <= 0) {
                    taunt_drop(tables, host, b, owner_id, inst);
                }
            }
            if (allow_retarget && is_referenced()) {
                if (b != nullptr && b->set_retarget_cooldown != nullptr) b->set_retarget_cooldown(host->ctx, owner_id, 0);
                if (b != nullptr && b->set_reference != nullptr) {
                    b->set_reference(host->ctx, owner_id, INVALID_ENTITY_ID, false, false, false, false);
                }
            }
        }
    }

    if (is_referenced() && host->raise_watched_tags != nullptr) {
        host->raise_watched_tags(host->ctx, owner_id, tables.entity_flags.lock_target);
    }
    store_payload(inst, p);
}

// ============================================================================
// [2] Counter & DamageReaction — Ported from crforge
//     core/src/main/java/org/crforge/core/battle/action/Counter.java @ c82e2d0f
// ============================================================================

inline void counter_damage_heard(
    ActionHolder& holder, const ActionEnv& env, ActionInstance& inst, DamageHeard& hit, bool is_counter) noexcept {
    if (hit.reflected || hit.no_counter || hit.source_entity_id == INVALID_ENTITY_ID) {
        return;
    }
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    PayloadCounter p = load_payload<PayloadCounter>(inst);
    if (p.cooldown_ms >= 1) {
        return;
    }

    const int32_t owner_id = holder.owner_entity_id;
    const int32_t src_id = hit.source_entity_id;
    if (host->holder_of == nullptr) {
        return;
    }
    ActionHolder* struck = host->holder_of(host->ctx, src_id);
    if (struck == nullptr) {
        return;
    }

    if (is_counter) {
        // Counter.java:89-91: only characters, buildings, or towers (WorldEntity), never projectiles/areas
        const int32_t src_uid = (b != nullptr && b->entity_unit_id != nullptr) ? b->entity_unit_id(host->ctx, src_id) : INVALID_ROW_INDEX;
        if (src_uid == INVALID_ROW_INDEX) {
            return;
        }
        const TagMask otags = host->entity_tags != nullptr ? host->entity_tags(host->ctx, owner_id) : TagMask{};
        if (otags.any(tables.entity_flags.no_attack)) {
            return;
        }
        const bool tgt_on = host->entity_targeting_active == nullptr || host->entity_targeting_active(host->ctx, owner_id);
        const bool deploy_active = tables.action_field_bool(inst.action_id, H_DEPLOY_ACTIVE, false);
        if (!tgt_on && !deploy_active) {
            return;
        }
        const int32_t step = host->entity_hit_speed_scale != nullptr
                                 ? host->entity_hit_speed_scale(host->ctx, owner_id, TICK_MS)
                                 : TICK_MS;
        if (step < 1) {
            return;
        }
        const int32_t inc_filter = field_filter_ref(tables, inst.action_id, H_INCLUDED_FILTER);
        const bool inc_pass = inc_filter != INVALID_ROW_INDEX
                              && host->matches_filter != nullptr
                              && host->matches_filter(host->ctx, inc_filter, src_id, owner_id, true);
        if (!inc_pass) {
            const bool counter_flying = tables.action_field_bool(inst.action_id, H_COUNTER_FLYING, false);
            const bool src_air = b != nullptr && b->entity_layer_air != nullptr && b->entity_layer_air(host->ctx, src_id);
            if (src_air && !counter_flying) {
                return;
            }
            const int32_t threshold = tables.action_field_int(inst.action_id, H_ATTACKER_RANGE_THRESHOLD, 1800);
            const int32_t src_range = (src_uid >= 0 && static_cast<size_t>(src_uid) < tables.units.size())
                                          ? tables.units[static_cast<size_t>(src_uid)].range
                                          : 0;
            if (src_range > threshold) {
                return;
            }
        }
        if (b != nullptr && b->clear_attack_and_no_pushback != nullptr) {
            b->clear_attack_and_no_pushback(host->ctx, owner_id);
        }
    }

    p.cooldown_ms = tables.action_field_int(inst.action_id, H_COOLDOWN, 0);
    const int32_t self_act = field_action_ref(tables, inst.action_id, H_SELF_ACTION);
    if (self_act != INVALID_ROW_INDEX) {
        holder.schedule(env, self_act, ACTION_OWN_DELAY, false, src_id, inst.context_id);
    }
    const int32_t inst_act = field_action_ref(tables, inst.action_id, H_INSTIGATOR_ACTION);
    if (inst_act != INVALID_ROW_INDEX) {
        struck->schedule(env, inst_act, ACTION_OWN_DELAY, false, owner_id, inst.context_id);
    }
    const int32_t dmg_key = action_field_context_key(tables, inst.action_id, H_DAMAGE_KEY, false);
    if (dmg_key != ACTION_NO_KEY && inst.context_id != INVALID_CONTEXT_ID && host->context_pool != nullptr) {
        if (ActionContext* ctx = host->context_pool->get(inst.context_id)) {
            ctx->write(false, dmg_key, hit.amount);
        }
    }
    const int32_t trigger_count = tables.action_field_int(inst.action_id, H_TRIGGER_COUNT, 0);
    if (trigger_count >= 1) {
        ++p.counters;
        if (p.counters >= trigger_count) {
            inst.finish();
        }
    }
    if (is_counter) {
        const int32_t scalar = tables.action_field_int(inst.action_id, H_DEFENSE_SCALAR, 100);
        hit.amount = fixed::div(wrap_mul(hit.amount, scalar), 100);
    }
    store_payload(inst, p);
}

// ============================================================================
// [3] GiantBufferBuff — Ported from crforge
//     core/src/main/java/org/crforge/core/battle/action/GiantBufferBuff.java @ c82e2d0f
// ============================================================================

inline int32_t giant_buffer_multiplier(
    const GameTables& tables, int32_t action_id, std::string_view row_name) noexcept {
    if (row_name.empty()) return 1000;
    const ActionField* names_f = tables.find_action_field(action_id, H_DMG_MUL_PER_UNIT_NAMES);
    const ActionField* vals_f = tables.find_action_field(action_id, H_DMG_MUL_PER_UNIT_VALUES);
    if (names_f == nullptr || vals_f == nullptr || vals_f->type != AFT_INT_LIST) {
        return 1000;
    }
    const int32_t* vals = tables.ints_ptr(Slice{vals_f->val_a, vals_f->val_b});
    const int32_t count = names_f->val_b < vals_f->val_b ? names_f->val_b : vals_f->val_b;
    if (names_f->type == AFT_STRING_LIST) {
        const int32_t* sids = tables.ids_ptr(Slice{names_f->val_a, names_f->val_b});
        for (int32_t i = 0; i < count; ++i) {
            if (tables.str(sids[i]) == row_name) {
                return vals[i];
            }
        }
    } else if (names_f->type == AFT_UNIT_LIST) {
        const int32_t* uids = tables.ids_ptr(Slice{names_f->val_a, names_f->val_b});
        for (int32_t i = 0; i < count; ++i) {
            const int32_t uid = uids[i];
            if (uid >= 0 && static_cast<size_t>(uid) < tables.units.size()
                && tables.str(tables.units[static_cast<size_t>(uid)].name) == row_name) {
                return vals[i];
            }
        }
    }
    return 1000;
}

inline void giant_buffer_begin(
    const ActionEnv& env, ActionInstance& inst, int32_t owner_id, int32_t instigator_id) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    PayloadGiantBufferBuff p{};

    if (instigator_id == INVALID_ENTITY_ID) {
        inst.finish();
        store_payload(inst, p);
        return;
    }
    int32_t giver = instigator_id;
    int32_t depth = tables.action_field_int(inst.action_id, H_INSTIGATOR_DEPTH, 0);
    const bool keeps_source = depth >= 1;
    if (keeps_source && b != nullptr && b->entity_creator_id != nullptr) {
        while (depth >= 2) {
            const int32_t maker = b->entity_creator_id(host->ctx, giver);
            if (maker == INVALID_ENTITY_ID) {
                break;
            }
            giver = maker;
            --depth;
        }
    }
    if (keeps_source) {
        p.source_id = giver;
    }
    p.rarity_id = (b != nullptr && b->entity_rarity_id != nullptr)
                      ? b->entity_rarity_id(host->ctx, giver)
                      : RARITY_COMMON;
    p.packed_level = host->entity_packed_level != nullptr ? host->entity_packed_level(host->ctx, giver) : 0;
    p.phase = 1; // RUNNING
    store_payload(inst, p);

    // Hand on to attached children (e.g., Goblin Giant riders, Ram Rider, hero Ice Wizard cube)
    if (host->entity_attached_children != nullptr && host->holder_of != nullptr) {
        int32_t children[16];
        const int32_t n = host->entity_attached_children(host->ctx, owner_id, children, 16);
        for (int32_t i = 0; i < n; ++i) {
            if (ActionHolder* ch = host->holder_of(host->ctx, children[i])) {
                ActionInstance copy{};
                copy.action_id = inst.action_id;
                copy.class_type = ACT_GIANT_BUFFER_BUFF;
                copy.instigator_id = instigator_id;
                copy.context_id = inst.context_id;
                giant_buffer_begin(env, copy, children[i], instigator_id);
                ch->list(env, copy);
            }
        }
    }
}

// ============================================================================
// [4] CollectFriends — Ported from crforge
//     core/src/main/java/org/crforge/core/battle/action/CollectFriends.java @ c82e2d0f
// ============================================================================

inline bool list_contains_i32(const int32_t* arr, int32_t count, int32_t val) noexcept {
    for (int32_t i = 0; i < count; ++i) {
        if (arr[i] == val) return true;
    }
    return false;
}

inline int32_t collect_friends_sq_dist(
    const ActionHostOps* host, int32_t owner_id, int32_t id) noexcept {
    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    const int32_t tx = host->entity_x ? host->entity_x(host->ctx, id) : 0;
    const int32_t ty = host->entity_y ? host->entity_y(host->ctx, id) : 0;
    return fixed::squared_distance(ox, oy, tx, ty);
}

inline int32_t collect_friends_gather(
    const ActionEnv& env, const ActionBatchBHostOps* b, int32_t owner_id,
    int32_t action_id, const PayloadCollectFriends& p, int32_t radius,
    const int32_t* offered_again, int32_t offered_count, int32_t* out_ids) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const int32_t max_troops = tables.action_field_int(action_id, H_MAX_FRIENDLY_TROOPS, 0);
    int32_t room = max_troops - p.buffed_count;
    if (room < 1) return 0;
    if (room > PayloadCollectFriends::MAX_SLOTS) room = PayloadCollectFriends::MAX_SLOTS;

    // Exact port of CollectFriends.java:244-292 @ c82e2d0f: insert() refuses candidates beyond DistanceToUnbuff.
    const int32_t unbuff = tables.action_field_int(action_id, H_DISTANCE_TO_UNBUFF, 0);
    const int32_t unbuff_sq = wrap_mul(unbuff, unbuff);
    int32_t out_count = 0;

    auto offer_list = [&](const int32_t* list, int32_t n) noexcept {
        for (int32_t i = 0; i < n; ++i) {
            const int32_t id = list[i];
            if (id == owner_id || list_contains_i32(p.buffed, p.buffed_count, id)) continue;
            if (b != nullptr && b->lock_held_by_other != nullptr
                && b->lock_held_by_other(host->ctx, owner_id, id, 1)) {
                continue;
            }
            const int32_t d = collect_friends_sq_dist(host, owner_id, id);
            if (unbuff != 0 && d > unbuff_sq) continue;
            int32_t pos = 0;
            while (pos < out_count && d >= collect_friends_sq_dist(host, owner_id, out_ids[pos])) {
                ++pos;
            }
            if (pos < room) {
                const int32_t move_end = out_count < room ? out_count : (room - 1);
                for (int32_t j = move_end; j > pos; --j) {
                    out_ids[j] = out_ids[j - 1];
                }
                out_ids[pos] = id;
                if (out_count < room) ++out_count;
            }
        }
    };

    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    const int32_t flt = field_filter_ref(tables, action_id, H_TARGET_FILTER);
    int32_t qbuf[MAX_ENTITIES];
    const int32_t qn = query_circle_safe(env, b, owner_id, ox, oy, radius, flt, false, qbuf, MAX_ENTITIES);
    offer_list(qbuf, qn);

    if (room > out_count && offered_count > 0) {
        int32_t again[PayloadCollectFriends::MAX_SLOTS];
        int32_t again_n = 0;
        for (int32_t i = 0; i < offered_count; ++i) {
            const int32_t id = offered_again[i];
            if ((host->is_live_object == nullptr || host->is_live_object(host->ctx, id))
                && !list_contains_i32(out_ids, out_count, id)) {
                again[again_n++] = id;
            }
        }
        offer_list(again, again_n);
    }
    return out_count;
}

inline void collect_friends_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadCollectFriends p = load_payload<PayloadCollectFriends>(inst);

    // Forget lost buffed friends (swap-with-last from the end)
    int32_t k = p.buffed_count;
    while (k > 0) {
        --k;
        if (host->is_live_object != nullptr && !host->is_live_object(host->ctx, p.buffed[k])) {
            p.buffed[k] = p.buffed[--p.buffed_count];
        }
    }

    const bool no_atk = host->entity_tags != nullptr
                        && host->entity_tags(host->ctx, owner_id).any(tables.entity_flags.no_attack);
    auto hit_spd = [&](int32_t base) noexcept -> int32_t {
        return host->entity_hit_speed_scale != nullptr
                   ? host->entity_hit_speed_scale(host->ctx, owner_id, base)
                   : base;
    };

    if (p.state == 1) { // LOOKING
        int32_t cands[PayloadCollectFriends::MAX_SLOTS];
        const int32_t dist = tables.action_field_int(inst.action_id, H_DISTANCE_TO_GET_TARGETS, 0);
        const int32_t cn = collect_friends_gather(env, b, owner_id, inst.action_id, p, dist, nullptr, 0, cands);
        if (cn > 0) {
            for (int32_t i = 0; i < cn; ++i) {
                const int32_t id = cands[i];
                const int32_t prio = collect_friends_sq_dist(host, owner_id, id) ^ INT32_MAX_VAL;
                const bool ok = (b == nullptr || b->lock_request == nullptr)
                                || b->lock_request(host->ctx, owner_id, id, 1, prio, 0, -1);
                if (ok && p.req_count < PayloadCollectFriends::MAX_SLOTS) {
                    p.requested[p.req_count++] = id;
                }
            }
            if (p.req_count > 0 && tables.action_field_bool(inst.action_id, H_USE_ABILITY, true)) {
                if (host->use_ability != nullptr) host->use_ability(host->ctx, owner_id);
            }
            p.state = 2; // WAITING
            p.counter_ms = tables.action_field_int(inst.action_id, H_BUFF_DELAY, 0);
        }
    } else if (p.state == 0) { // COOLING
        const int32_t rate = no_atk ? 0 : TICK_MS;
        p.counter_ms = wrap_sub(p.counter_ms, hit_spd(rate));
        if (p.counter_ms <= 0) {
            p.state = 1;
        }
    } else if (p.state == 2) { // WAITING
        if (hit_spd(TICK_MS) >= 1 && !no_atk) {
            p.counter_ms = wrap_sub(p.counter_ms, TICK_MS);
        }
        if (p.counter_ms <= 0) {
            const int32_t on_buff = field_action_ref(tables, inst.action_id, H_ON_BUFF_ACTION);
            if (on_buff != INVALID_ROW_INDEX) {
                holder.schedule(env, on_buff, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
            }
            int32_t cands[PayloadCollectFriends::MAX_SLOTS];
            const int32_t dist = tables.action_field_int(inst.action_id, H_DISTANCE_TO_BUFF, 0);
            const int32_t cn = collect_friends_gather(
                env, b, owner_id, inst.action_id, p, dist, p.requested, p.req_count, cands);
            int32_t rk = p.req_count;
            while (rk > 0) {
                --rk;
                const int32_t id = p.requested[rk];
                if (list_contains_i32(cands, cn, id)) continue;
                if (b != nullptr && b->lock_release != nullptr) b->lock_release(host->ctx, owner_id, id, 1);
                for (int32_t j = rk; j + 1 < p.req_count; ++j) p.requested[j] = p.requested[j + 1];
                --p.req_count;
            }
            bool going = false;
            for (int32_t i = 0; i < cn; ++i) {
                const int32_t id = cands[i];
                const bool claimed = (b != nullptr && b->lock_claim != nullptr)
                                     && b->lock_claim(host->ctx, owner_id, id, 1);
                if (claimed) {
                    going = true;
                    continue;
                }
                const int32_t prio = collect_friends_sq_dist(host, owner_id, id) ^ INT32_MAX_VAL;
                const bool ok = (b == nullptr || b->lock_request == nullptr)
                                || b->lock_request(host->ctx, owner_id, id, 1, prio, 2, -1);
                if (ok) {
                    if (p.req_count < PayloadCollectFriends::MAX_SLOTS) p.requested[p.req_count++] = id;
                    going = true;
                } else {
                    for (int32_t j = 0; j < p.req_count; ++j) {
                        if (p.requested[j] == id) {
                            for (int32_t m = j; m + 1 < p.req_count; ++m) p.requested[m] = p.requested[m + 1];
                            --p.req_count;
                            break;
                        }
                    }
                }
            }
            if (going) {
                p.state = 3; // FIRING
            } else {
                p.state = 0; // COOLING
                p.counter_ms = tables.action_field_int(inst.action_id, H_COOLDOWN, 0);
            }
        }
    } else if (p.state == 3) { // FIRING
        const int32_t on_tgt = field_action_ref(tables, inst.action_id, H_ON_TARGET_BUFF_ACTION);
        const int32_t proj_id = field_proj_ref(tables, inst.action_id, H_PROJECTILE);
        const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
        const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
        const int32_t oz = (b != nullptr && b->entity_z != nullptr) ? b->entity_z(host->ctx, owner_id) : 0;
        for (int32_t i = 0; i < p.req_count; ++i) {
            const int32_t id = p.requested[i];
            if (b != nullptr && b->lock_claim != nullptr && !b->lock_claim(host->ctx, owner_id, id, 1)) {
                continue;
            }
            if (on_tgt != INVALID_ROW_INDEX && host->holder_of != nullptr) {
                if (ActionHolder* th = host->holder_of(host->ctx, id)) {
                    th->schedule(env, on_tgt, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
                }
            }
            if (proj_id != INVALID_ROW_INDEX && b != nullptr && b->launch_projectile != nullptr) {
                const int32_t tx = host->entity_x ? host->entity_x(host->ctx, id) : ox;
                const int32_t ty = host->entity_y ? host->entity_y(host->ctx, id) : oy;
                // CollectFriends.java:236 -> CharacterEntity.java:4664 -> BattleWorld.java:1082
                // -> ProjectileLauncher.launchAt (speed_ovr = -2)
                b->launch_projectile(host->ctx, owner_id, proj_id, id, ox, oy, oz, tx, ty, -2);
            }
            if (p.buffed_count < PayloadCollectFriends::MAX_SLOTS) {
                p.buffed[p.buffed_count++] = id;
            }
        }
        p.req_count = 0;
        p.state = 0; // COOLING
        p.counter_ms = tables.action_field_int(inst.action_id, H_COOLDOWN, 0);
    }

    store_payload(inst, p);
}

// ============================================================================
// [5] ChefCooking — Ported from crforge
//     core/src/main/java/org/crforge/core/battle/action/ChefCooking.java @ c82e2d0f
// ============================================================================

inline int32_t chef_choose_target(
    const ActionEnv& env, const ActionBatchBHostOps* b, int32_t owner_id, int32_t action_id) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const int32_t flt = field_filter_ref(tables, action_id, H_TARGET_FILTER);
    if (flt == INVALID_ROW_INDEX || host->collect_census == nullptr) {
        return -1;
    }
    const int32_t proj_id = field_proj_ref(tables, action_id, H_BUFF_PROJECTILE);
    const int32_t buff_id = (proj_id >= 0 && static_cast<size_t>(proj_id) < tables.projectiles.size())
                                ? tables.projectiles[static_cast<size_t>(proj_id)].target_buff_id
                                : INVALID_ROW_INDEX;
    const int32_t min_cur = tables.action_field_int(action_id, H_MIN_CURR_HP_THRESHOLD, 0);
    const int32_t min_pct = tables.action_field_int(action_id, H_MIN_CURR_HP_PCT_THRESHOLD, 0);
    const int32_t min_max = tables.action_field_int(action_id, H_MIN_MAX_HP_THRESHOLD, 0);
    const bool deprio = tables.action_field_bool(action_id, H_DEPRIORITIZE_BUFFED, false);

    ActionResolverCandidate cands[MAX_ENTITIES];
    const int32_t cn = host->collect_census(host->ctx, owner_id, flt, cands, MAX_ENTITIES);

    int32_t best = -1;
    int32_t best_cur = 0;
    int32_t best_buffs = INT32_MAX_VAL;

    for (int32_t i = 0; i < cn; ++i) {
        const int32_t id = cands[i].entity_id;
        if (host->entity_state != nullptr && host->entity_state(host->ctx, id) == entity_state::SPAWN_PATHFIND) {
            continue;
        }
        const HitPoints* hp = host->entity_hit_points != nullptr ? host->entity_hit_points(host->ctx, id) : nullptr;
        if (hp == nullptr) continue;

        const int32_t maximum = wrap_add(hp->maximum, hp->shield_maximum);
        const int32_t current = wrap_add(hp->hit_points, hp->shield);
        const int32_t lvl = host->entity_packed_level != nullptr ? host->entity_packed_level(host->ctx, id) : 0;
        const int32_t rar = (b != nullptr && b->entity_rarity_id != nullptr) ? b->entity_rarity_id(host->ctx, id) : RARITY_COMMON;
        RarityTable rtab{};
        const RarityTable* rt = resolve_rarity_table(tables, rar, rtab);
        const int32_t scaled_min_max = LevelScaling::scale(ScalingGlobals::standard(), min_max, lvl, ScalingMode::CARD_HITPOINTS, rt);
        if (maximum <= scaled_min_max) continue;
        const int32_t scaled_min_cur = LevelScaling::scale(ScalingGlobals::standard(), min_cur, lvl, ScalingMode::CARD_HITPOINTS, rt);
        if (current <= scaled_min_cur) continue;
        if (maximum == 0 || fixed::div(wrap_mul(current, 100), maximum) < min_pct) continue;

        const int32_t buffs = (buff_id != INVALID_ROW_INDEX && b != nullptr && b->entity_buff_count != nullptr)
                                  ? b->entity_buff_count(host->ctx, id, buff_id)
                                  : 0;
        if (deprio && buffs > best_buffs) continue;
        if (current > best_cur || (deprio && buffs < best_buffs)) {
            best = id;
            best_cur = current;
            best_buffs = buffs;
        }
    }
    return best;
}

inline void chef_cooking_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadChefCooking p = load_payload<PayloadChefCooking>(inst);

    if (p.delay_ms >= 1) {
        p.delay_ms = wrap_sub(p.delay_ms, TICK_MS);
        store_payload(inst, p);
        return;
    }

    const int32_t proj_id = field_proj_ref(tables, inst.action_id, H_BUFF_PROJECTILE);
    if (p.throw_ms >= 0) {
        const int32_t old = p.throw_ms;
        p.throw_ms = wrap_sub(old, TICK_MS);
        if (static_cast<uint32_t>(old) > static_cast<uint32_t>(TICK_MS)) {
            store_payload(inst, p);
            return;
        }
        if (p.target_id == -1 || (host->is_live_object != nullptr && !host->is_live_object(host->ctx, p.target_id))) {
            p.target_id = chef_choose_target(env, b, owner_id, inst.action_id);
            if (p.target_id == -1) {
                store_payload(inst, p);
                return;
            }
        }
        p.throw_ms = -1;
        if (host->is_live_object != nullptr && !host->is_live_object(host->ctx, p.tower_id)) {
            store_payload(inst, p);
            return;
        }
        if (proj_id != INVALID_ROW_INDEX && b != nullptr && b->launch_projectile != nullptr) {
            // Exact port of TowerEntity.java:726-745 (cookingHost().throwAt):
            // launcher is TowerEntity.this (owner_id, the King Tower), start is tower + startOffset toward target,
            // height is king.z + king.heightOffset.
            const int32_t sx = host->entity_x ? host->entity_x(host->ctx, p.tower_id) : 0;
            const int32_t sy = host->entity_y ? host->entity_y(host->ctx, p.tower_id) : 0;
            const int32_t kz = b->entity_z ? b->entity_z(host->ctx, owner_id) : 0;
            const int32_t kh = b->entity_height_offset ? b->entity_height_offset(host->ctx, owner_id) : 0;
            const int32_t sz = wrap_add(kz, kh);
            const int32_t tx = host->entity_x ? host->entity_x(host->ctx, p.target_id) : sx;
            const int32_t ty = host->entity_y ? host->entity_y(host->ctx, p.target_id) : sy;
            const int32_t offset = tables.action_field_int(inst.action_id, H_PANCAKE_START_OFFSET, 0);
            int32_t dx = wrap_sub(tx, sx);
            int32_t dy = wrap_sub(ty, sy);
            const int32_t length = fixed::isqrt(wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy)));
            if (length != 0) {
                dx = fixed::div(wrap_mul(offset, dx), length);
                dy = fixed::div(wrap_mul(dy, offset), length);
            }
            b->launch_projectile(host->ctx, owner_id, proj_id, p.target_id,
                                 wrap_add(sx, dx), wrap_add(sy, dy), sz, tx, ty, 0);
        }
        p.bar = wrap_sub(p.bar, p.full);
        store_payload(inst, p);
        return;
    }

    int32_t add = tables.action_field_int(inst.action_id, H_CONTRIBUTION_BASELINE, 22);
    const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
    int32_t towers[4];
    const int32_t tcount = (b != nullptr && b->side_princess_towers != nullptr)
                               ? b->side_princess_towers(host->ctx, side, towers, 4)
                               : 0;
    const int32_t c_atk = tables.action_field_int(inst.action_id, H_CONTRIBUTION_ATTACKING, 11);
    const int32_t c_idle = tables.action_field_int(inst.action_id, H_CONTRIBUTION_IDLE, 22);
    for (int32_t i = 0; i < tcount; ++i) {
        const bool atk = host->entity_state != nullptr
                         && host->entity_state(host->ctx, towers[i]) == entity_state::ATTACKING;
        const int32_t base = atk ? c_atk : c_idle;
        const int32_t scaled = host->entity_hit_speed_scale != nullptr
                                   ? host->entity_hit_speed_scale(host->ctx, towers[i], base)
                                   : base;
        add = wrap_add(add, scaled);
    }
    if (tcount == 0 && tables.action_field_bool(inst.action_id, H_FINISH_WHEN_BOTH_TOWERS_LOST, true)) {
        inst.finish();
        store_payload(inst, p);
        return;
    }
    if (p.bar >= p.full) {
        const int32_t target = chef_choose_target(env, b, owner_id, inst.action_id);
        if (target != -1) {
            int32_t best_t = -1;
            int32_t best_dist = INT32_MAX_VAL;
            bool best_atk = true;
            const int32_t tx = host->entity_x ? host->entity_x(host->ctx, target) : 0;
            const int32_t ty = host->entity_y ? host->entity_y(host->ctx, target) : 0;
            for (int32_t i = 0; i < tcount; ++i) {
                const int32_t tw = towers[i];
                const int32_t twx = host->entity_x ? host->entity_x(host->ctx, tw) : 0;
                const int32_t twy = host->entity_y ? host->entity_y(host->ctx, tw) : 0;
                const int32_t d = fixed::squared_distance(twx, twy, tx, ty);
                const bool atk = host->entity_state != nullptr
                                 && host->entity_state(host->ctx, tw) == entity_state::ATTACKING;
                if ((d < best_dist && atk == best_atk) || (!atk && best_atk)) {
                    best_t = tw;
                    best_dist = d;
                    best_atk = atk;
                }
            }
            if (best_t != -1 && (host->is_live_object == nullptr || host->is_live_object(host->ctx, best_t))) {
                const int32_t wait_after = tables.action_field_int(inst.action_id, H_WAIT_PANCAKE_AFTER_ATTACK, 200);
                const int32_t delay_thr = tables.action_field_int(inst.action_id, H_PANCAKE_THROW_DELAY_TRESHOLD, 200);
                const bool allowed = (b == nullptr || b->tower_throw_allowed == nullptr)
                                     || b->tower_throw_allowed(host->ctx, best_t, wait_after, delay_thr);
                if (allowed) {
                    p.target_id = target;
                    p.tower_id = best_t;
                    p.throw_ms = tables.action_field_int(inst.action_id, H_PANCAKE_THROW_DELAY, 300);
                    if (b != nullptr && b->face_toward != nullptr) {
                        b->face_toward(host->ctx, best_t, tx, ty);
                    }
                }
            }
        }
        store_payload(inst, p);
        return;
    }
    const int32_t c_dest = tables.action_field_int(inst.action_id, H_CONTRIBUTION_DESTROYED, 8);
    p.bar = wrap_add(wrap_add(p.bar, add), wrap_mul(c_dest, 2 - tcount));
    store_payload(inst, p);
}

// ============================================================================
// [6] AirToGround — Ported from crforge
//     core/src/main/java/org/crforge/core/battle/unit/AirToGroundRun.java @ c82e2d0f
// ============================================================================

inline void air_to_ground_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadAirToGround p = load_payload<PayloadAirToGround>(inst);

    const bool has_move = host->entity_has_movement != nullptr && host->entity_has_movement(host->ctx, owner_id);
    auto push_delta = [&](int32_t delta) noexcept {
        if (has_move && host->push_height != nullptr) {
            host->push_height(host->ctx, owner_id, delta, 0);
        }
    };
    auto finish_run = [&]() noexcept {
        inst.finish();
        if (tables.action_field_bool(inst.action_id, H_RESET_PATH_AT_END, true)
            && p.height >= 1 && has_move && host->reset_path != nullptr) {
            host->reset_path(host->ctx, owner_id);
        }
    };

    const int32_t t = tables.action_field_int(inst.action_id, H_TRANSITION_DURATION, 200);
    const int32_t total = tables.action_field_int(inst.action_id, H_TOTAL_DURATION, 1000);

    if (p.phase == 0) { // GROUND
        if (p.counter <= 0) {
            finish_run();
        } else {
            const int32_t ovr = (b != nullptr && b->entity_flying_height_override != nullptr)
                                    ? b->entity_flying_height_override(host->ctx, owner_id)
                                    : 0;
            push_delta(wrap_neg(ovr));
            if (tables.action_field_bool(inst.action_id, H_ALLOW_IS_GROUND_TAG_ON_IDLE, false)
                && host->raise_watched_tags != nullptr) {
                host->raise_watched_tags(host->ctx, owner_id, tables.entity_flags.force_is_ground);
            }
            p.counter = wrap_sub(p.counter, TICK_MS);
        }
    } else if (p.phase == 1) { // DESCENDING
        int32_t now = 0;
        if (p.counter < 0) now = 0;
        else if (p.counter > t) now = p.height;
        else now = fixed::div_or_zero(wrap_mul(p.counter, p.height), t);
        push_delta(wrap_sub(now, p.height));
        if (p.counter > 0) {
            p.counter = wrap_sub(p.counter, TICK_MS);
        } else {
            p.phase = 2; // HELD
            p.counter = wrap_sub(total, wrap_mul(2, t));
            const int32_t on_gnd = field_action_ref(tables, inst.action_id, H_ACTION_ON_GROUND);
            const bool is_clone = b != nullptr && b->entity_is_clone != nullptr && b->entity_is_clone(host->ctx, owner_id);
            const bool clone_trig = tables.action_field_bool(inst.action_id, H_CLONE_TRIGGERS_LANDING_ACTIONS, true);
            if (on_gnd != INVALID_ROW_INDEX && (!is_clone || clone_trig)) {
                holder.schedule(env, on_gnd, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
            }
        }
    } else if (p.phase == 2) { // HELD
        if (host->raise_watched_tags != nullptr) {
            host->raise_watched_tags(host->ctx, owner_id, tables.entity_flags.force_is_ground);
        }
        push_delta(wrap_neg(p.height));
        if (p.counter > 0) {
            p.counter = wrap_sub(p.counter, TICK_MS);
        } else if (p.hovering != 0) {
            finish_run();
        } else {
            p.phase = 3; // CLIMBING
            p.counter = wrap_sub(t, TICK_MS);
        }
    } else if (p.phase == 3) { // CLIMBING
        int32_t now = p.height;
        if (p.counter < 0) now = p.height;
        else if (p.counter > t) now = 0;
        else now = wrap_add(p.height, fixed::div_or_zero(wrap_mul(wrap_neg(p.height), p.counter), t));
        push_delta(wrap_sub(now, p.height));
        if (p.counter <= 0) {
            finish_run();
        } else {
            p.counter = wrap_sub(p.counter, TICK_MS);
        }
    }

    store_payload(inst, p);
}

// ============================================================================
// [7] GroundToAir — Ported from crforge
//     core/src/main/java/org/crforge/core/battle/unit/GroundToAirRun.java @ c82e2d0f
// ============================================================================

inline void ground_to_air_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadGroundToAir p = load_payload<PayloadGroundToAir>(inst);

    const int32_t t = tables.action_field_int(inst.action_id, H_TRANSITION_DURATION, 200);
    const int32_t total = tables.action_field_int(inst.action_id, H_TOTAL_DURATION, 1000);
    const int32_t height = tables.action_field_int(inst.action_id, H_FLYING_HEIGHT, 0);
    const bool has_move = host->entity_has_movement != nullptr && host->entity_has_movement(host->ctx, owner_id);
    const bool move_on = (b != nullptr && b->entity_movement_on != nullptr) ? b->entity_movement_on(host->ctx, owner_id) : has_move;

    if (p.phase == 1) { // CLIMBING
        const TagMask tags = tables.entity_flags.force_is_air | action_field_tag_mask(tables, inst.action_id, H_TAGS_TO_AIR);
        if (host->raise_watched_tags != nullptr) host->raise_watched_tags(host->ctx, owner_id, tags);
        int32_t now = 0;
        if (p.counter < 0) now = height;
        else if (p.counter > t) now = 0;
        else now = wrap_add(fixed::div_or_zero(wrap_neg(wrap_mul(height, p.counter)), t), height);
        if (move_on && host->push_height != nullptr) {
            host->push_height(host->ctx, owner_id, wrap_sub(now, p.row_height), height);
        }
        if (p.counter > 0) {
            p.counter = wrap_sub(p.counter, TICK_MS);
        } else {
            p.phase = 2; // HELD
            if (move_on && tables.action_field_bool(inst.action_id, H_RESET_PATH_IN_AIR, false) && host->reset_path != nullptr) {
                host->reset_path(host->ctx, owner_id);
            }
            p.counter = wrap_sub(total, wrap_mul(2, t));
            const int32_t reached = field_action_ref(tables, inst.action_id, H_ACTION_ON_FLY_HEIGHT_REACHED);
            if (reached != INVALID_ROW_INDEX) {
                holder.schedule(env, reached, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
            }
        }
    } else if (p.phase == 2) { // HELD
        const TagMask tags = tables.entity_flags.force_is_air | action_field_tag_mask(tables, inst.action_id, H_TAGS_ON_AIR);
        if (host->raise_watched_tags != nullptr) host->raise_watched_tags(host->ctx, owner_id, tags);
        if (has_move && host->push_height != nullptr) {
            host->push_height(host->ctx, owner_id, height, height);
        }
        if (p.counter <= 0) {
            p.phase = 3; // DESCENDING
            p.counter = t;
            const int32_t desc = field_action_ref(tables, inst.action_id, H_ACTION_ON_START_DESCENDING);
            if (desc != INVALID_ROW_INDEX) {
                holder.schedule(env, desc, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
            }
        }
        p.counter = wrap_sub(p.counter, TICK_MS);
    } else if (p.phase == 3) { // DESCENDING
        TagMask tags = action_field_tag_mask(tables, inst.action_id, H_TAGS_TO_GROUND);
        if (p.counter > 149) tags = tags | tables.entity_flags.force_is_air;
        if (host->raise_watched_tags != nullptr) host->raise_watched_tags(host->ctx, owner_id, tags);
        if (has_move && host->push_height != nullptr) {
            int32_t now = p.row_height;
            if (p.counter < 0) now = p.row_height;
            else if (p.counter > t) now = height;
            else now = wrap_add(fixed::div_or_zero(wrap_mul(wrap_sub(height, p.row_height), p.counter), t), p.row_height);
            host->push_height(host->ctx, owner_id, wrap_sub(now, p.row_height), height);
        }
        // Landing relocation off water (eased along Y)
        if (b != nullptr && b->relocate_off_water != nullptr && b->set_position != nullptr) {
            const int32_t x = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
            const int32_t y = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
            const int32_t z = b->entity_z ? b->entity_z(host->ctx, owner_id) : 0;
            int32_t rx = x, ry = y;
            b->relocate_off_water(host->ctx, x, y, &rx, &ry);
            if (ry != y) {
                int32_t share = 0;
                if (p.counter < 0) share = 0;
                else if (p.counter > t) share = wrap_sub(ry, y);
                else share = fixed::div_or_zero(wrap_mul(wrap_sub(ry, y), p.counter), t);
                b->set_position(host->ctx, owner_id, x, wrap_add(y, share), z, false);
            }
        }
        if (p.counter > 0) {
            p.counter = wrap_sub(p.counter, TICK_MS);
        } else {
            const int32_t on_gnd = field_action_ref(tables, inst.action_id, H_ACTION_ON_GROUND);
            if (on_gnd != INVALID_ROW_INDEX) {
                holder.schedule(env, on_gnd, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
            }
            inst.finish();
            if (b != nullptr && b->set_flying_height_override != nullptr) {
                b->set_flying_height_override(host->ctx, owner_id, 0);
            }
            if (tables.action_field_bool(inst.action_id, H_RESET_PATH_WHEN_BACK_TO_GROUND, false)
                && move_on && host->reset_path != nullptr) {
                host->reset_path(host->ctx, owner_id);
            }
        }
    }

    store_payload(inst, p);
}

// ============================================================================
// [8] ArcPullToPosition — Ported from crforge
//     core/src/main/java/org/crforge/core/battle/unit/ArcPullRun.java @ c82e2d0f
// ============================================================================

inline void arc_pull_start_listed(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    const int32_t cause_id = inst.instigator_id;
    PayloadArcPull p{};

    const bool has_move = host->entity_has_movement != nullptr && host->entity_has_movement(host->ctx, owner_id);
    const int32_t st = host->entity_state != nullptr ? host->entity_state(host->ctx, owner_id) : entity_state::STANDING;
    if (!has_move || st == entity_state::INGAME_PATHFIND) {
        inst.finish();
        store_payload(inst, p);
        return;
    }
    const bool cause_live = cause_id != INVALID_ENTITY_ID
                            && (host->is_live_object == nullptr || host->is_live_object(host->ctx, cause_id));
    if (cause_live && b != nullptr && b->lock_claim != nullptr
        && !b->lock_claim(host->ctx, cause_id, owner_id, ACTION_CLAIM_LOCK_CHANNEL)) {
        inst.finish();
        store_payload(inst, p);
        return;
    }

    if (host->entity_in_the_air != nullptr && host->entity_in_the_air(host->ctx, owner_id)) {
        if (host->put_down_in_air != nullptr) host->put_down_in_air(host->ctx, owner_id);
        if (host->reset_path != nullptr) host->reset_path(host->ctx, owner_id);
    }
    if (host->stop_pushback != nullptr) host->stop_pushback(host->ctx, owner_id);

    p.start_x = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    p.start_y = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    p.dest_x = p.start_x;
    p.dest_y = p.start_y;

    int32_t place = 0;
    int32_t count = 1;
    const int32_t list_key = action_field_context_key(tables, inst.action_id, H_TARGET_LIST_KEY, false);
    if (list_key != ACTION_NO_KEY && inst.context_id != INVALID_CONTEXT_ID && host->context_pool != nullptr) {
        if (const ActionContext* ctx = host->context_pool->get(inst.context_id)) {
            const int32_t* ids = nullptr;
            const int32_t n = ctx->read_objects(false, list_key, ids);
            for (int32_t i = 0; i < n; ++i) {
                if (ids[i] == owner_id) {
                    place = i;
                    count = n;
                    break;
                }
            }
        }
    }

    const int32_t expr_owner = cause_id != INVALID_ENTITY_ID ? cause_id : owner_id;
    const int32_t radius = eval_field_expr_b(env, tables, expr_owner, inst.action_id, H_SPREAD_RADIUS_EXPRESSION, inst.context_id, 0);
    int32_t x = eval_field_expr_b(env, tables, expr_owner, inst.action_id, H_X_POSITION_EXPRESSION, inst.context_id, p.start_x);
    int32_t y = eval_field_expr_b(env, tables, expr_owner, inst.action_id, H_Y_POSITION_EXPRESSION, inst.context_id, p.start_y);
    if (radius >= 1 && count >= 2) {
        const int32_t shift = tables.action_field_int(inst.action_id, H_SPREAD_ANGLE_SHIFT, 0);
        const int32_t angle = wrap_add(shift, static_cast<int32_t>(static_cast<int64_t>(place) * 360 / count));
        x = wrap_add(x, fixed::div(wrap_mul(fixed::sine1024(wrap_add(angle, 90)), radius), 1024));
        y = wrap_add(y, fixed::div(wrap_mul(fixed::sine1024(angle), radius), 1024));
    }

    // Landing check (clamped inside map, then 5-tile ring search off water/blocked)
    const int32_t map_w = host->arena_tile_width ? host->arena_tile_width(host->ctx) : (ARENA_TILES_W * 2);
    const int32_t map_h = (b != nullptr && b->arena_tile_height != nullptr) ? b->arena_tile_height(host->ctx) : (ARENA_TILES_H * 2);
    const int32_t last_x = wrap_mul(map_w, TileMap::CELL_UNITS) - 1;
    const int32_t last_y = wrap_mul(map_h, TileMap::CELL_UNITS) - 1;
    x = x > 0 ? (x < last_x ? x : last_x) : 0;
    y = y > 0 ? (y < last_y ? y : last_y) : 0;

    const bool avoid_water = tables.action_field_bool(inst.action_id, H_AVOID_WATER_ON_LANDING, true);
    const bool avoid_blocked = tables.action_field_bool(inst.action_id, H_AVOID_BLOCKED_ON_LANDING, true);
    auto avoided = [&](int32_t c, int32_t r) noexcept -> bool {
        if (c < 0 || c >= map_w || r < 0 || r >= map_h) return true;
        if (avoid_water && b != nullptr && b->tile_is_water != nullptr && b->tile_is_water(host->ctx, c, r)) return true;
        if (avoid_blocked && b != nullptr && b->tile_is_blocked_only != nullptr && b->tile_is_blocked_only(host->ctx, c, r)) return true;
        return false;
    };

    bool land_ok = true;
    if (avoid_water || avoid_blocked) {
        const int32_t col = fixed::div(x, TileMap::CELL_UNITS);
        const int32_t row0 = fixed::div(y, TileMap::CELL_UNITS);
        if (avoided(col, row0)) {
            int32_t best = INT32_MAX_VAL;
            int32_t bx = 0, by = 0;
            for (int32_t dy = -5; dy <= 5; ++dy) {
                const int32_t r = row0 + dy;
                if (r < 0) continue;
                const int32_t cy = r * TileMap::CELL_UNITS + TileMap::CELL_UNITS / 2;
                for (int32_t dx = -5; dx <= 5; ++dx) {
                    const int32_t c = col + dx;
                    if (c < 0 || c >= map_w || r >= map_h || avoided(c, r)) continue;
                    const int32_t cx = c * TileMap::CELL_UNITS + TileMap::CELL_UNITS / 2;
                    const int32_t d = fixed::approx_distance(wrap_sub(cx, x), wrap_sub(cy, y));
                    if (d < best) {
                        best = d;
                        bx = cx;
                        by = cy;
                    }
                }
            }
            if (best == INT32_MAX_VAL) {
                land_ok = false;
            } else {
                x = bx;
                y = by;
            }
        }
    }
    if (land_ok) {
        p.dest_x = x;
        p.dest_y = y;
    }

    p.duration = eval_field_expr_b(env, tables, expr_owner, inst.action_id, H_TIME_EXPRESSION, inst.context_id, 0);
    const int32_t on_start_act = field_action_ref(tables, inst.action_id, H_ON_PULL_START_ACTION);
    if (on_start_act != INVALID_ROW_INDEX) {
        holder.schedule(env, on_start_act, ACTION_OWN_DELAY, false, cause_id, inst.context_id);
    }
    if (p.duration <= 0) {
        if (b != nullptr && b->set_position != nullptr) {
            const int32_t z = b->entity_z ? b->entity_z(host->ctx, owner_id) : 0;
            b->set_position(host->ctx, owner_id, p.dest_x, p.dest_y, z, false);
        }
        if (host->reset_path != nullptr) host->reset_path(host->ctx, owner_id);
        const int32_t on_land = field_action_ref(tables, inst.action_id, H_ON_LANDING_ACTION);
        if (on_land != INVALID_ROW_INDEX) {
            holder.schedule(env, on_land, ACTION_OWN_DELAY, false, cause_id, inst.context_id);
        }
        inst.finish();
    }
    store_payload(inst, p);
}

inline void arc_pull_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    const int32_t cause_id = inst.instigator_id;
    PayloadArcPull p = load_payload<PayloadArcPull>(inst);

    if (host->raise_watched_tags != nullptr) {
        host->raise_watched_tags(host->ctx, owner_id, tables.entity_flags.disable_physical);
    }
    auto cut_short = [&]() noexcept {
        if (host->reset_path != nullptr) host->reset_path(host->ctx, owner_id);
        const int32_t on_int = field_action_ref(tables, inst.action_id, H_ON_PULL_INTERRUPTED_ACTION);
        if (on_int != INVALID_ROW_INDEX) {
            holder.schedule(env, on_int, ACTION_OWN_DELAY, false, cause_id, inst.context_id);
        }
        inst.finish();
    };
    auto land = [&]() noexcept {
        if (b != nullptr && b->set_position != nullptr) {
            const int32_t z = b->entity_z ? b->entity_z(host->ctx, owner_id) : 0;
            b->set_position(host->ctx, owner_id, p.dest_x, p.dest_y, z, false);
        }
        if (host->reset_path != nullptr) host->reset_path(host->ctx, owner_id);
        const int32_t on_land = field_action_ref(tables, inst.action_id, H_ON_LANDING_ACTION);
        if (on_land != INVALID_ROW_INDEX) {
            holder.schedule(env, on_land, ACTION_OWN_DELAY, false, cause_id, inst.context_id);
        }
        inst.finish();
    };

    const bool cause_live = cause_id != INVALID_ENTITY_ID
                            && (host->is_live_object == nullptr || host->is_live_object(host->ctx, cause_id));
    if (cause_live && b != nullptr && b->lock_claim != nullptr
        && !b->lock_claim(host->ctx, cause_id, owner_id, ACTION_CLAIM_LOCK_CHANNEL)) {
        cut_short();
        store_payload(inst, p);
        return;
    }
    if (host->entity_state != nullptr && host->entity_state(host->ctx, owner_id) == entity_state::INGAME_PATHFIND) {
        if (host->stop_pushback != nullptr) host->stop_pushback(host->ctx, owner_id);
        cut_short();
        store_payload(inst, p);
        return;
    }
    if (p.duration <= 0) {
        land();
        store_payload(inst, p);
        return;
    }
    p.elapsed = wrap_add(p.elapsed, TICK_MS);
    const int32_t t = p.elapsed < p.duration ? p.elapsed : p.duration;
    const int32_t nx = wrap_add(p.start_x, static_cast<int32_t>(static_cast<int64_t>(wrap_sub(p.dest_x, p.start_x)) * t / p.duration));
    const int32_t ny = wrap_add(p.start_y, static_cast<int32_t>(static_cast<int64_t>(wrap_sub(p.dest_y, p.start_y)) * t / p.duration));
    const int32_t z = (b != nullptr && b->entity_z != nullptr) ? b->entity_z(host->ctx, owner_id) : 0;
    if (b != nullptr && b->set_position != nullptr) {
        b->set_position(host->ctx, owner_id, nx, ny, z, false);
    }
    const int32_t peak = tables.action_field_int(inst.action_id, H_PEAK_HEIGHT, 0);
    if (peak != 0 && host->push_height != nullptr) {
        const int32_t angle = static_cast<int32_t>(static_cast<int64_t>(t) * 180 / p.duration);
        const int32_t h = fixed::div(wrap_mul(fixed::sine1024(angle), peak), 1024);
        const int32_t cap = tables.action_field_int(inst.action_id, H_PEAK_HEIGHT_CAP, 0);
        const int32_t floor_h = cap > 0 ? cap : wrap_add(z, h);
        host->push_height(host->ctx, owner_id, h, floor_h);
    }
    if (t >= p.duration) {
        land();
    }
    store_payload(inst, p);
}

// ============================================================================
// [9] WarpCharacter (Instant + Flying WarpRun) — Ported from crforge
//     core/src/main/java/org/crforge/core/battle/action/WarpCharacter.java,
//     battle/unit/CharacterSpawns.java & battle/unit/WarpRun.java @ c82e2d0f
// ============================================================================

inline void warp_instant(ActionHolder& holder, const ActionEnv& env, int32_t action_id) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;

    const int32_t sx = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t sy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
    const int32_t sign = side == 0 ? 1 : -1;
    int32_t x = wrap_add(wrap_mul(tables.action_field_int(action_id, H_WARP_X, 0), sign), sx);
    int32_t y = wrap_add(wrap_mul(tables.action_field_int(action_id, H_WARP_Y, 0), sign), sy);

    const int32_t map_w = host->arena_tile_width ? host->arena_tile_width(host->ctx) : (ARENA_TILES_W * 2);
    const int32_t map_h = (b != nullptr && b->arena_tile_height != nullptr) ? b->arena_tile_height(host->ctx) : (ARENA_TILES_H * 2);
    const int32_t max_x = wrap_mul(map_w, TileMap::CELL_UNITS) - 1;
    const int32_t max_y = wrap_mul(map_h, TileMap::CELL_UNITS) - 1;
    x = x > 0 ? (x < max_x ? x : max_x) : 0;
    y = y > 0 ? (y < max_y ? y : max_y) : 0;

    const bool avoid_water = tables.action_field_bool(action_id, H_AVOID_WATER_VERTICALLY, true);
    const bool avoid_blocked = tables.action_field_bool(action_id, H_AVOID_BLOCKED_VERTICALLY, true);
    if (avoid_water || avoid_blocked) {
        auto allowed = [&](int32_t c, int32_t r) noexcept -> bool {
            if (c < 0 || c >= map_w || r < 0 || r >= map_h) return false;
            if (avoid_water && b != nullptr && b->tile_is_water != nullptr && b->tile_is_water(host->ctx, c, r)) return false;
            if (avoid_blocked && b != nullptr && b->tile_is_blocked_only != nullptr && b->tile_is_blocked_only(host->ctx, c, r)) return false;
            return true;
        };
        const int32_t col = fixed::div(x, TileMap::CELL_UNITS);
        const int32_t row = fixed::div(y, TileMap::CELL_UNITS);
        if (!allowed(col, row)) {
            const int32_t first = (y - row * TileMap::CELL_UNITS >= TileMap::CELL_UNITS / 2) ? 1 : -1;
            int32_t found = row;
            for (int32_t k = 1; k <= 4; ++k) {
                if (allowed(col, row + first * k)) {
                    found = row + first * k;
                    break;
                }
                if (allowed(col, row - first * k)) {
                    found = row - first * k;
                    break;
                }
            }
            y = found * TileMap::CELL_UNITS + TileMap::CELL_UNITS / 2;
        }
    }

    if (b != nullptr && b->set_position != nullptr) {
        const int32_t z = b->entity_z ? b->entity_z(host->ctx, owner_id) : 0;
        b->set_position(host->ctx, owner_id, x, y, z, true);
    }
    if (tables.action_field_bool(action_id, H_RESET_PENDING_DAMAGE_AT_WARP, true)
        && b != nullptr && b->reset_pending_damage_at_warp != nullptr) {
        b->reset_pending_damage_at_warp(host->ctx, owner_id);
    }
    if (tables.action_field_bool(action_id, H_RESET_PATH, true) && host->reset_path != nullptr) {
        host->reset_path(host->ctx, owner_id);
    }
    if (tables.action_field_bool(action_id, H_RESET_TARGET, false) && host->reset_target != nullptr) {
        host->reset_target(host->ctx, owner_id);
    }
}

inline void warp_flight_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadWarpFlight p = load_payload<PayloadWarpFlight>(inst);

    const int32_t off_x = tables.action_field_int(inst.action_id, H_OFFSET_X, 0);
    const int32_t off_y = tables.action_field_int(inst.action_id, H_OFFSET_Y, 0);
    const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
    if (p.target_id != INVALID_ENTITY_ID) {
        p.dest_x = wrap_add(host->entity_x ? host->entity_x(host->ctx, p.target_id) : 0, off_x);
        p.dest_y = wrap_add(host->entity_y ? host->entity_y(host->ctx, p.target_id) : 0, side == 0 ? off_y : wrap_neg(off_y));
    }

    const int32_t acc = tables.action_field_int(inst.action_id, H_ACCELERATION, 1000);
    const int32_t top = tables.action_field_int(inst.action_id, H_SPEED, 0);
    const int32_t ux = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t uy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    Vec2i vec{wrap_sub(p.dest_x, ux), wrap_sub(p.dest_y, uy)};
    const int32_t left = fixed::guarded_sum_of_squares(vec.x, vec.y);
    const int32_t cur = p.speed;
    const int32_t steps = fixed::div_or_zero(wrap_sub(wrap_add(cur, acc), 1), acc);
    int32_t brake = wrap_sub(wrap_mul(steps, cur), fixed::div_or_zero(wrap_mul(wrap_mul(steps, acc), wrap_sub(steps, 1)), 2));
    brake = wrap_mul(brake, brake);
    int32_t next = 0;
    if (left > brake) {
        const int32_t up = wrap_add(cur, acc);
        next = up < top ? up : top;
    } else {
        const int32_t dn = wrap_sub(cur, acc);
        next = dn > 0 ? dn : 0;
    }
    p.speed = next;
    const int32_t z = (b != nullptr && b->entity_z != nullptr) ? b->entity_z(host->ctx, owner_id) : 0;
    if (next == 0 || left < wrap_mul(next, next)) {
        if (b != nullptr && b->set_position != nullptr) {
            b->set_position(host->ctx, owner_id, p.dest_x, p.dest_y, z, true);
        }
        if (tables.action_field_bool(inst.action_id, H_RESET_PATH, true) && host->reset_path != nullptr) {
            host->reset_path(host->ctx, owner_id);
        }
        if (tables.action_field_bool(inst.action_id, H_RESET_TARGET, false)) {
            if (host->reset_target != nullptr) host->reset_target(host->ctx, owner_id);
        } else if (tables.action_field_bool(inst.action_id, H_FORCE_KEEP_TARGET_AFTER_WARP, false)
                   && b != nullptr && b->set_reference != nullptr) {
            const bool keep = p.target_id != INVALID_ENTITY_ID
                              && (b->entity_validates_target == nullptr
                                  || b->entity_validates_target(host->ctx, owner_id, p.target_id, false));
            b->set_reference(host->ctx, owner_id, keep ? p.target_id : INVALID_ENTITY_ID, false, false, false, false);
        }
        const int32_t on_end = field_action_ref(tables, inst.action_id, H_ON_WARP_END_ACTION);
        if (on_end != INVALID_ROW_INDEX) {
            holder.schedule(env, on_end, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
        }
        inst.finish();
        store_payload(inst, p);
        return;
    }

    fixed::normalize(vec, next);
    if (b != nullptr && b->set_position != nullptr) {
        b->set_position(host->ctx, owner_id, wrap_add(vec.x, ux), wrap_add(vec.y, uy), z, true);
    }
    const TagMask warp_tags = tables.entity_flags.no_attack
                              | tables.entity_flags.disable_physical
                              | tables.entity_flags.no_damage
                              | tables.entity_flags.untargetable
                              | tables.entity_flags.warp;
    if (b != nullptr && b->raise_warp_tags != nullptr) {
        b->raise_warp_tags(host->ctx, owner_id, warp_tags);
    } else if (host->raise_watched_tags != nullptr) {
        host->raise_watched_tags(host->ctx, owner_id, warp_tags);
    }
    if (b != nullptr && b->face_toward != nullptr) {
        b->face_toward(host->ctx, owner_id, p.dest_x, p.dest_y);
    }
    store_payload(inst, p);
}

// ============================================================================
// [10] BossBanditAbility — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/action/BossBanditAbility.java @ c82e2d0f
// ============================================================================

inline void boss_bandit_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadBossBandit p = load_payload<PayloadBossBandit>(inst);

    if (p.release_ms >= 1) {
        const int32_t before = p.release_ms;
        p.release_ms = wrap_sub(before, TICK_MS);
        if (before <= TICK_MS) {
            inst.finish();
            if (b != nullptr && b->lock_release != nullptr) {
                b->lock_release(host->ctx, owner_id, owner_id, 0);
            }
        }
        store_payload(inst, p);
        return;
    }

    const int32_t tick = host->battle_tick ? host->battle_tick(host->ctx) : 0;
    if (p.locked == 0) {
        if (tick < p.lock_tick) {
            store_payload(inst, p);
            return;
        }
        const bool claimed = (b == nullptr || b->lock_claim == nullptr)
                             || b->lock_claim(host->ctx, owner_id, owner_id, 0);
        if (!claimed) {
            if (b != nullptr && b->lock_request != nullptr) {
                b->lock_request(host->ctx, owner_id, owner_id, 0, 1000, 2, -1);
            }
            store_payload(inst, p);
            return;
        }
        p.locked = 1;
    }
    const bool wait_dash = tables.action_field_bool(inst.action_id, H_WAIT_FOR_DASH_TO_FINISH, true);
    if (wait_dash && host->entity_state != nullptr && host->entity_state(host->ctx, owner_id) == entity_state::DASHING) {
        store_payload(inst, p);
        return;
    }
    if (tick < p.warp_tick) {
        store_payload(inst, p);
        return;
    }
    const int32_t warp_act = field_action_ref(tables, inst.action_id, H_WARP_ACTION);
    if (warp_act != INVALID_ROW_INDEX) {
        holder.schedule(env, warp_act, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
    }
    p.release_ms = tables.action_field_int(inst.action_id, H_RELEASE_LOCK_DELAY, 0);
    store_payload(inst, p);
}

// ============================================================================
// [11] MegaKnightUppercut — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/unit/UppercutRun.java @ c82e2d0f
// ============================================================================

inline void uppercut_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadUppercut p = load_payload<PayloadUppercut>(inst);

    if (p.target_id == INVALID_ENTITY_ID) {
        inst.finish();
        store_payload(inst, p);
        return;
    }
    if (p.pushed == 0) {
        p.pushed = 1;
        bool ran = false;
        const bool tgt_has_move = host->entity_has_movement != nullptr && host->entity_has_movement(host->ctx, p.target_id);
        const int32_t tgt_st = host->entity_state != nullptr ? host->entity_state(host->ctx, p.target_id) : entity_state::STANDING;
        if (tgt_has_move && tgt_st != entity_state::INGAME_PATHFIND) {
            const int32_t tx = host->entity_x ? host->entity_x(host->ctx, p.target_id) : 0;
            const int32_t ty = host->entity_y ? host->entity_y(host->ctx, p.target_id) : 0;
            const int32_t tgt_side = host->entity_side ? host->entity_side(host->ctx, p.target_id) : 0;
            const int32_t own_side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
            uint64_t best = 0xffffffffull;
            int32_t vx = 0, vy = 0;
            auto nearer = [&](int32_t tw_id) noexcept {
                if (tw_id == INVALID_ENTITY_ID) return;
                const int32_t dx = wrap_sub(tx, host->entity_x ? host->entity_x(host->ctx, tw_id) : 0);
                const int32_t dy = wrap_sub(ty, host->entity_y ? host->entity_y(host->ctx, tw_id) : 0);
                const uint64_t sq = static_cast<uint32_t>(wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy)));
                if (best > sq) {
                    best = sq;
                    vx = dx;
                    vy = dy;
                }
            };
            if (b != nullptr && b->side_princess_towers != nullptr) {
                int32_t tws[4];
                const int32_t tn = b->side_princess_towers(host->ctx, tgt_side, tws, 4);
                for (int32_t i = 0; i < tn; ++i) nearer(tws[i]);
            }
            if (b != nullptr && b->side_king_tower != nullptr) {
                nearer(b->side_king_tower(host->ctx, (own_side & 1) == 0 ? 1 : 0));
            }
            int32_t px = tx, py = ty;
            if (best != 0xffffffffull && static_cast<int32_t>(best) >= 1) {
                const int32_t root = fixed::isqrt(static_cast<int32_t>(best));
                const int32_t off = tables.action_field_int(inst.action_id, H_PUSH_RADIUS_DIR_OFFSET, 50);
                px = wrap_add(fixed::div(wrap_mul(off, vx), root), tx);
                py = wrap_add(fixed::div(wrap_mul(vy, off), root), ty);
            }
            const bool move_on = (b == nullptr || b->entity_movement_on == nullptr) || b->entity_movement_on(host->ctx, p.target_id);
            if (move_on) {
                const TagMask ttags = host->entity_tags ? host->entity_tags(host->ctx, p.target_id) : TagMask{};
                int32_t entered = 0;
                if (!ttags.any(tables.entity_flags.no_pushback) && b != nullptr && b->push_entry != nullptr) {
                    entered = b->push_entry(
                        host->ctx, p.target_id, px, py,
                        tables.action_field_int(inst.action_id, H_PUSH_BACK_STRENGTH, 0),
                        true,
                        tables.action_field_bool(inst.action_id, H_DISTANCE_PROPORTINAL_PUSH, false),
                        tables.action_field_bool(inst.action_id, H_RESET_PUSHBACK_IF_STRONGER, true),
                        false);
                }
                const bool only_on_push = tables.action_field_bool(inst.action_id, H_ONLY_RUN_ACTION_ON_PUSHBACK, true);
                if (entered != 0 || !only_on_push) {
                    const int32_t on_t = field_action_ref(tables, inst.action_id, H_ACTION_ON_TARGETS);
                    if (on_t != INVALID_ROW_INDEX && host->holder_of != nullptr) {
                        if (ActionHolder* th = host->holder_of(host->ctx, p.target_id)) {
                            th->schedule(env, on_t, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
                        }
                    }
                    if (entered == 1 && tables.action_field_bool(inst.action_id, H_RESET_AVOIDANCE_AT_PUSHBACK, true)
                        && host->clear_avoidance_blend != nullptr) {
                        host->clear_avoidance_blend(host->ctx, p.target_id);
                    }
                    ran = (entered == 1);
                }
            }
        }
        if (!ran) {
            inst.finish();
        } else {
            if (tables.action_field_bool(inst.action_id, H_LOCK_TARGET_AFTER_UPPERCUT, true)
                && host->raise_watched_tags != nullptr) {
                host->raise_watched_tags(host->ctx, owner_id, tables.entity_flags.lock_target);
            }
            p.delay = tables.action_field_int(inst.action_id, H_DASH_FOLLOW_UP_DELAY, 1000);
            if (p.delay == 0) {
                inst.finish();
            }
        }
        store_payload(inst, p);
        return;
    }

    // Hold phase
    const int32_t current = (b != nullptr && b->entity_reference_id != nullptr)
                                ? b->entity_reference_id(host->ctx, owner_id)
                                : INVALID_ENTITY_ID;
    if (current == INVALID_ENTITY_ID) {
        inst.finish();
        store_payload(inst, p);
        return;
    }
    const bool tgt_on = host->entity_targeting_active == nullptr || host->entity_targeting_active(host->ctx, owner_id);
    if (tgt_on && current != p.target_id) {
        if (b != nullptr && b->entity_reference_in_range != nullptr
            && b->entity_reference_in_range(host->ctx, owner_id, current)) {
            inst.finish();
            store_payload(inst, p);
            return;
        }
        if (b != nullptr && b->mark_target != nullptr) {
            b->mark_target(host->ctx, owner_id, p.target_id, 0);
        }
    }
    p.delay = wrap_sub(p.delay, TICK_MS);
    if (p.delay <= 0) {
        inst.finish();
    }
    store_payload(inst, p);
}

// ============================================================================
// [12] DamagingPushBack — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/unit/DamagingPushBackRun.java @ c82e2d0f
// ============================================================================

inline void damaging_push_back_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadDamagingPushBack p = load_payload<PayloadDamagingPushBack>(inst);

    const int32_t hx = (b != nullptr && b->entity_dir_x != nullptr) ? b->entity_dir_x(host->ctx, owner_id) : 0;
    const int32_t hy = (b != nullptr && b->entity_dir_y != nullptr) ? b->entity_dir_y(host->ctx, owner_id) : 0;
    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    const int32_t length = fixed::isqrt(fixed::guarded_sum_of_squares(hx, hy));
    const int32_t offset = tables.action_field_int(inst.action_id, H_PUSH_RADIUS_DIR_OFFSET, 0);
    const int32_t cx = wrap_add(fixed::div_or_zero(wrap_mul(offset, hx), length), ox);
    const int32_t cy = wrap_add(fixed::div_or_zero(wrap_mul(offset, hy), length), oy);

    const int32_t rad = tables.action_field_int(inst.action_id, H_PUSH_BACK_RADIUS, 0);
    const int32_t go_flt = field_filter_ref(tables, inst.action_id, H_GAME_OBJECT_FILTER);
    const int32_t push_flt = field_filter_ref(tables, inst.action_id, H_PUSH_FILTER);
    const int32_t strength = tables.action_field_int(inst.action_id, H_PUSH_BACK_STRENGTH, 0);
    const bool cont = tables.action_field_bool(inst.action_id, H_CONTINUOS_PUSH_BACK, false);
    const bool prop = tables.action_field_bool(inst.action_id, H_DISTANCE_PROPORTINAL_PUSH, false);
    const bool to_side = tables.action_field_bool(inst.action_id, H_PUSH_TO_SIDE, false);

    // PushBackDamage may be AFT_INT or inline AFT_DAMAGE_TYPE
    int32_t raw_dmg = 0;
    bool no_counter = false;
    if (const ActionField* df = tables.find_action_field(inst.action_id, H_PUSH_BACK_DAMAGE)) {
        if (df->type == AFT_INT) {
            raw_dmg = df->val_a;
        } else if (df->type == AFT_DAMAGE_TYPE && df->val_a >= 0
                   && static_cast<size_t>(df->val_a) < tables.damage_types.size()) {
            const DamageTypeRow& dtr = tables.damage_types[static_cast<size_t>(df->val_a)];
            raw_dmg = dtr.base_damage;
            // Exact port of ActionRows.java:2689-2695 & DamagingPushBackRun.java:124-132
            no_counter = (dtr.flags & DMG_FLAG_NO_COUNTER) != 0;
        }
    }
    const int32_t lvl = host->entity_packed_level ? host->entity_packed_level(host->ctx, owner_id) : 0;
    const int32_t rar = (b != nullptr && b->entity_rarity_id != nullptr) ? b->entity_rarity_id(host->ctx, owner_id) : RARITY_COMMON;
    const int32_t dmg = raw_dmg > 0 ? scale_card_damage(tables, raw_dmg, lvl, rar) : 0;

    int32_t found[MAX_ENTITIES];
    const int32_t fn = query_circle_safe(env, b, owner_id, cx, cy, rad, go_flt, false, found, MAX_ENTITIES);
    bool noticed = false;
    const int32_t map_w = host->arena_tile_width ? host->arena_tile_width(host->ctx) : (ARENA_TILES_W * 2);

    for (int32_t i = 0; i < fn; ++i) {
        const int32_t id = found[i];
        if (list_contains_i32(p.hit_ids, p.hit_count, id)) continue;

        const bool is_char = host->entity_is_character == nullptr || host->entity_is_character(host->ctx, id);
        if (is_char && push_flt != INVALID_ROW_INDEX
            && (host->matches_filter == nullptr || host->matches_filter(host->ctx, push_flt, id, owner_id, true))
            && b != nullptr && b->push_entry != nullptr) {
            int32_t fx = cx, fy = cy;
            if (to_side) {
                const int32_t ex = host->entity_x ? host->entity_x(host->ctx, id) : 0;
                const int32_t ey = host->entity_y ? host->entity_y(host->ctx, id) : 0;
                const int32_t dot = wrap_add(wrap_mul(hx, wrap_sub(ex, cx)), wrap_mul(hy, wrap_sub(ey, cy)));
                const uint64_t sq = static_cast<uint32_t>(wrap_add(wrap_mul(hx, hx), wrap_mul(hy, hy)));
                const int32_t t = sq == 0 ? 0 : static_cast<int32_t>(static_cast<int64_t>(dot) * 10000 / static_cast<int64_t>(sq));
                fx = wrap_add(fixed::div(wrap_mul(hx, t), 10000), cx);
                fy = wrap_add(fixed::div(wrap_mul(hy, t), 10000), cy);
                if (fx == ex && fy == ey) {
                    const int32_t half = map_w >> 1;
                    fx = ex <= half ? wrap_sub(ex, 10) : wrap_add(ex, 10);
                    fy = ey;
                }
            }
            // DamagingPushBackRun.java:108-114 -> CharacterEntity.pushedByGuard (attack=false, keepLonger=continuousPushBack)
            b->push_entry(host->ctx, id, fx, fy, strength, false, prop, cont, cont);
        }
        if (is_char && b != nullptr && b->entity_untouchable != nullptr && b->entity_untouchable(host->ctx, id, true)) {
            continue;
        }
        if (dmg < 1 || (host->entity_hit_points != nullptr && host->entity_hit_points(host->ctx, id) == nullptr)) {
            continue;
        }
        if (p.hit_count < PayloadDamagingPushBack::MAX_HIT) {
            p.hit_ids[p.hit_count++] = id;
        }
        const bool is_crown = b != nullptr && b->entity_is_crown_tower != nullptr && b->entity_is_crown_tower(host->ctx, id);
        const int32_t amount = (b != nullptr && b->listened_damage != nullptr)
                                   ? b->listened_damage(host->ctx, owner_id, dmg, p.hit_id, is_crown, id)
                                   : dmg;
        if (b != nullptr && b->queue_raw_damage != nullptr) {
            const int32_t ex = host->entity_x ? host->entity_x(host->ctx, id) : 0;
            const int32_t ey = host->entity_y ? host->entity_y(host->ctx, id) : 0;
            const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
            b->queue_raw_damage(host->ctx, owner_id, id, amount, wrap_sub(ex, ox), wrap_sub(ey, oy), side, no_counter, true);
        }
        if (!noticed) {
            holder.attack_ended(env);
            noticed = true;
        }
    }
    store_payload(inst, p);
}

// ============================================================================
// [13] CaptureCharacter — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/projectile/CaptureRun.java @ c82e2d0f
// ============================================================================

inline void capture_update_pooled(
    ActionHolder& holder, const ActionEnv& env, ActionInstance& inst, CapturePoolSlot& s) noexcept {
    // Exact port of CaptureRun.java:113-299 @ c82e2d0f backed by CapturePoolSlot (up to 64 units)
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;

    const int32_t cap_cd = tables.action_field_int(inst.action_id, H_CAPTURE_COOLDOWN, 0);
    // Forget dead / left captures from the end (keeps lengths array as in crforge!)
    for (int32_t k = s.cap_count - 1; k >= 0; --k) {
        const int32_t cid = s.captured[k];
        const bool alive = (host->is_live_object == nullptr || host->is_live_object(host->ctx, cid))
                           && (host->entity_alive == nullptr || host->entity_alive(host->ctx, cid));
        if (!alive) {
            for (int32_t j = k; j + 1 < s.cap_count; ++j) {
                s.captured[j] = s.captured[j + 1];
                s.times_ms[j] = s.times_ms[j + 1];
            }
            --s.cap_count;
            s.cooldown_ms = cap_cd;
            for (int32_t j = 0; j < s.complete_count; ++j) {
                if (s.complete_ids[j] == cid) {
                    for (int32_t m = j; m + 1 < s.complete_count; ++m) {
                        s.complete_ids[m] = s.complete_ids[m + 1];
                    }
                    --s.complete_count;
                    break;
                }
            }
        }
    }

    const bool is_proj = b != nullptr && b->entity_is_projectile != nullptr && b->entity_is_projectile(host->ctx, owner_id);
    const bool claims_allowed = is_proj || (host->entity_targeting_active == nullptr || host->entity_targeting_active(host->ctx, owner_id));
    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    const int32_t flt = field_filter_ref(tables, inst.action_id, H_TARGET_FILTER);

    if (claims_allowed) {
        const int32_t cx = wrap_add(ox, tables.action_field_int(inst.action_id, H_PULL_CENTER_OFFSET_X, 0));
        const int32_t cy = wrap_add(oy, tables.action_field_int(inst.action_id, H_PULL_CENTER_OFFSET_Y, 0));
        const int32_t on_first = field_action_ref(tables, inst.action_id, H_ON_FIRST_CAPTURE_ACTION);
        const int32_t on_obj = field_action_ref(tables, inst.action_id, H_ACTION_ON_CAPTURED_OBJECT);
        const int32_t buff_id = field_buff_ref(tables, inst.action_id, H_BUFF_DURING_CAPTURE);

        for (int32_t k = s.claimed_count - 1; k >= 0; --k) {
            const int32_t cid = s.claimed[k];
            if (b != nullptr && b->lock_claim != nullptr && !b->lock_claim(host->ctx, owner_id, cid, 0)) {
                continue;
            }
            if (host->is_live_object != nullptr && !host->is_live_object(host->ctx, cid)) continue;
            if (flt != INVALID_ROW_INDEX && host->matches_filter != nullptr
                && !host->matches_filter(host->ctx, flt, cid, owner_id, true)) {
                continue;
            }
            if (s.cap_count < CapturePoolSlot::MAX_CAP) {
                const int32_t ux = host->entity_x ? host->entity_x(host->ctx, cid) : cx;
                const int32_t uy = host->entity_y ? host->entity_y(host->ctx, cid) : cy;
                const int32_t dist = fixed::guarded_distance(wrap_sub(cx, ux), wrap_sub(cy, uy));
                s.captured[s.cap_count] = cid;
                s.times_ms[s.cap_count] = 0;
                ++s.cap_count;
                if (s.len_count < CapturePoolSlot::MAX_LEN) {
                    s.lengths[s.len_count++] = dist;
                }
                if ((inst.flags & 1u) == 0) {
                    inst.flags |= 1u;
                    if (on_first != INVALID_ROW_INDEX) {
                        holder.schedule(env, on_first, ACTION_OWN_DELAY, false, cid, INVALID_CONTEXT_ID);
                    }
                }
                if (on_obj != INVALID_ROW_INDEX && host->holder_of != nullptr) {
                    if (ActionHolder* uh = host->holder_of(host->ctx, cid)) {
                        uh->schedule(env, on_obj, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
                    }
                }
                if (buff_id != INVALID_ROW_INDEX && host->spawn_buff != nullptr) {
                    host->spawn_buff(host->ctx, cid, buff_id, 99999, owner_id, true);
                }
            }
        }
        s.claimed_count = 0;

        const int32_t max_units = tables.action_field_int(inst.action_id, H_NUMBER_OF_UNITS_TO_CAPTURE, 0);
        if (s.cap_count < max_units && s.cooldown_ms <= 0) {
            const int32_t cap_rad = tables.action_field_int(inst.action_id, H_CAPTURE_RADIUS, 0);
            const int32_t cap_prio = tables.action_field_int(inst.action_id, H_CAPTURE_PRIORITY, 0);
            int32_t found[MAX_ENTITIES];
            int32_t fn = query_circle_safe(env, b, owner_id, ox, oy, cap_rad, flt, false, found, MAX_ENTITIES);
            while (fn > 0 && s.cap_count + s.claimed_count < max_units
                   && s.claimed_count < CapturePoolSlot::MAX_CLM) {
                int32_t best_idx = 0;
                int32_t best_sq = INT32_MAX_VAL;
                for (int32_t i = 0; i < fn; ++i) {
                    const int32_t dx = wrap_sub(ox, host->entity_x ? host->entity_x(host->ctx, found[i]) : 0);
                    const int32_t dy = wrap_sub(oy, host->entity_y ? host->entity_y(host->ctx, found[i]) : 0);
                    const int32_t sq = wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy));
                    if (sq < best_sq) {
                        best_sq = sq;
                        best_idx = i;
                    }
                }
                const int32_t pick = found[best_idx];
                for (int32_t i = best_idx; i + 1 < fn; ++i) found[i] = found[i + 1];
                --fn;
                if (list_contains_i32(s.captured, s.cap_count, pick)) continue;
                const int32_t ux = host->entity_x ? host->entity_x(host->ctx, pick) : ox;
                const int32_t uy = host->entity_y ? host->entity_y(host->ctx, pick) : oy;
                const int32_t prio = wrap_sub(
                    static_cast<int32_t>(static_cast<uint32_t>(cap_prio) << 16),
                    fixed::guarded_distance(wrap_sub(ox, ux), wrap_sub(oy, uy)));
                if (b != nullptr && b->lock_request != nullptr) {
                    b->lock_request(host->ctx, owner_id, pick, 0, prio, 0, -1);
                }
                s.claimed[s.claimed_count++] = pick;
            }
        }
    }

    if (s.cap_count == 0) {
        s.hit_timer_ms = 0;
    } else {
        const int32_t hit_freq = tables.action_field_int(inst.action_id, H_HIT_FREQUENCY, 0);
        const int32_t dmg_per_hit = tables.action_field_int(inst.action_id, H_DAMAGE_PER_HIT, 0);
        const int32_t drag_delay = tables.action_field_int(inst.action_id, H_DRAG_DELAY, 0);
        const int32_t pause_grab = tables.action_field_int(inst.action_id, H_TIME_PAUSED_WHEN_GRABBING, 0);
        const int32_t drag_time = tables.action_field_int(inst.action_id, H_CAPTURE_DRAG_TIME, 0);
        const int32_t hide_dist = tables.action_field_int(inst.action_id, H_HIDE_DISTANCE, 0);
        const int32_t h_mod = tables.action_field_int(inst.action_id, H_HEIGHT_MODIFIER, -15000);
        const int32_t h_cap = tables.action_field_int(inst.action_id, H_HEIGHT_MODIFIER_CAP, 0);
        const int32_t hide_act = field_action_ref(tables, inst.action_id, H_HIDE_ACTION);
        const int32_t on_cap = field_action_ref(tables, inst.action_id, H_ON_CAPTURE_ACTION);
        const bool no_buff = field_buff_ref(tables, inst.action_id, H_BUFF_DURING_CAPTURE) == INVALID_ROW_INDEX;

        const int32_t timer = s.hit_timer_ms;
        if (timer >= hit_freq) s.hit_timer_ms = 0;
        bool reached = false;
        for (int32_t k = 0; k < s.cap_count; ++k) {
            const int32_t cid = s.captured[k];
            const int32_t t = s.times_ms[k];
            const bool delayed = t >= drag_delay;
            if (delayed) {
                if (b != nullptr && b->capture_tagged != nullptr) b->capture_tagged(host->ctx, cid, no_buff);
                const int32_t ux = host->entity_x ? host->entity_x(host->ctx, cid) : ox;
                const int32_t uy = host->entity_y ? host->entity_y(host->ctx, cid) : oy;
                const int32_t dist = fixed::guarded_distance(wrap_sub(ox, ux), wrap_sub(oy, uy));
                const int32_t paused = wrap_sub(wrap_sub(t, drag_delay), pause_grab);
                bool done_drag = false;
                if (paused < 0) {
                    if (b != nullptr && b->face_toward != nullptr) b->face_toward(host->ctx, cid, ox, oy);
                } else if (paused >= drag_time || dist < hide_dist) {
                    if (!is_proj && host->raise_watched_tags != nullptr) {
                        host->raise_watched_tags(host->ctx, owner_id, tables.entity_flags.has_capture);
                    }
                    if (b != nullptr && b->capture_put_on != nullptr) {
                        b->capture_put_on(host->ctx, owner_id, cid, ox, oy, h_mod, h_cap);
                    }
                    if (!list_contains_i32(s.complete_ids, s.complete_count, cid)) {
                        if (s.complete_count < CapturePoolSlot::MAX_CAP) {
                            s.complete_ids[s.complete_count++] = cid;
                        }
                        if (on_cap != INVALID_ROW_INDEX) {
                            holder.schedule(env, on_cap, ACTION_OWN_DELAY, false, cid, INVALID_CONTEXT_ID);
                        }
                    }
                    done_drag = true;
                } else if (drag_time > 0) {
                    const int32_t len = k < s.len_count ? s.lengths[k] : dist;
                    const int32_t angle = fixed::div(wrap_mul(fixed::div(wrap_mul(paused, 100000), drag_time), 90), 100000);
                    const int32_t sine = fixed::sine1024(angle);
                    const int32_t step = fixed::div(fixed::div(wrap_mul(wrap_mul(wrap_sub(len, hide_dist), sine), 50), 1048), drag_time);
                    Vec2i vec{wrap_sub(ox, ux), wrap_sub(oy, uy)};
                    fixed::normalize(vec, step);
                    if (b != nullptr && b->capture_dragged != nullptr) {
                        b->capture_dragged(host->ctx, owner_id, cid, wrap_add(ux, vec.x), wrap_add(uy, vec.y), ox, oy);
                    }
                }
                if (done_drag && hide_act != INVALID_ROW_INDEX) {
                    const bool is_hidden = host->entity_tags != nullptr
                                           && host->entity_tags(host->ctx, cid).any(tables.entity_flags.hidden);
                    if (!is_hidden && host->holder_of != nullptr) {
                        if (ActionHolder* uh = host->holder_of(host->ctx, cid)) {
                            uh->schedule(env, hide_act, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
                        }
                    }
                }
            }
            s.times_ms[k] = wrap_add(t, TICK_MS);
            if (timer >= hit_freq && !is_proj && dmg_per_hit > 0 && b != nullptr && b->queue_raw_damage != nullptr) {
                const int32_t lvl = host->entity_packed_level ? host->entity_packed_level(host->ctx, owner_id) : 0;
                const int32_t rar = b->entity_rarity_id ? b->entity_rarity_id(host->ctx, owner_id) : RARITY_COMMON;
                const int32_t dmg = scale_card_damage(tables, dmg_per_hit, lvl, rar);
                const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
                b->queue_raw_damage(host->ctx, owner_id, cid, dmg, 0, 0, side, false, true);
            }
            reached = reached || delayed;
        }
        const int32_t hit_step = (!is_proj && host->entity_hit_speed_scale != nullptr)
                                     ? host->entity_hit_speed_scale(host->ctx, owner_id, TICK_MS)
                                     : TICK_MS;
        s.hit_timer_ms = reached ? wrap_add(s.hit_timer_ms, hit_step) : 0;
    }

    if (s.cooldown_ms >= 1) {
        s.cooldown_ms = wrap_sub(s.cooldown_ms, TICK_MS);
    }
}

inline void capture_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionBatchBHostOps* b = batch_b_ops(env);
    if (b != nullptr && b->capture_pool != nullptr
        && inst.sub_state < static_cast<uint8_t>(CapturePool::MAX_SLOTS)) {
        capture_update_pooled(holder, env, inst, b->capture_pool->slots[inst.sub_state]);
        return;
    }
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const int32_t owner_id = holder.owner_entity_id;
    PayloadCapture p = load_payload<PayloadCapture>(inst);

    const int32_t cap_cd = tables.action_field_int(inst.action_id, H_CAPTURE_COOLDOWN, 0);
    // Forget dead / left captures from the end (keeps lengths array as in crforge!)
    for (int32_t k = static_cast<int32_t>(p.cap_count) - 1; k >= 0; --k) {
        const int32_t cid = p.captured[k];
        const bool alive = (host->is_live_object == nullptr || host->is_live_object(host->ctx, cid))
                           && (host->entity_alive == nullptr || host->entity_alive(host->ctx, cid));
        if (!alive) {
            for (int32_t j = k; j + 1 < static_cast<int32_t>(p.cap_count); ++j) {
                p.captured[j] = p.captured[j + 1];
                p.times_ms[j] = p.times_ms[j + 1];
                const uint8_t bit = static_cast<uint8_t>((p.complete_mask >> (j + 1)) & 1u);
                if (bit) p.complete_mask |= static_cast<uint8_t>(1u << j);
                else p.complete_mask &= static_cast<uint8_t>(~(1u << j));
            }
            --p.cap_count;
            p.complete_mask &= static_cast<uint8_t>(~(1u << p.cap_count));
            p.cooldown_ms = cap_cd;
        }
    }

    const bool is_proj = b != nullptr && b->entity_is_projectile != nullptr && b->entity_is_projectile(host->ctx, owner_id);
    const bool claims_allowed = is_proj || (host->entity_targeting_active == nullptr || host->entity_targeting_active(host->ctx, owner_id));
    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    const int32_t flt = field_filter_ref(tables, inst.action_id, H_TARGET_FILTER);

    if (claims_allowed) {
        const int32_t cx = wrap_add(ox, tables.action_field_int(inst.action_id, H_PULL_CENTER_OFFSET_X, 0));
        const int32_t cy = wrap_add(oy, tables.action_field_int(inst.action_id, H_PULL_CENTER_OFFSET_Y, 0));
        const int32_t on_first = field_action_ref(tables, inst.action_id, H_ON_FIRST_CAPTURE_ACTION);
        const int32_t on_obj = field_action_ref(tables, inst.action_id, H_ACTION_ON_CAPTURED_OBJECT);
        const int32_t buff_id = field_buff_ref(tables, inst.action_id, H_BUFF_DURING_CAPTURE);

        for (int32_t k = static_cast<int32_t>(p.claimed_count) - 1; k >= 0; --k) {
            const int32_t cid = p.claimed[k];
            if (b != nullptr && b->lock_claim != nullptr && !b->lock_claim(host->ctx, owner_id, cid, 0)) {
                continue;
            }
            if (host->is_live_object != nullptr && !host->is_live_object(host->ctx, cid)) continue;
            if (flt != INVALID_ROW_INDEX && host->matches_filter != nullptr
                && !host->matches_filter(host->ctx, flt, cid, owner_id, true)) {
                continue;
            }
            if (p.cap_count < PayloadCapture::MAX_CAP) {
                const int32_t ux = host->entity_x ? host->entity_x(host->ctx, cid) : cx;
                const int32_t uy = host->entity_y ? host->entity_y(host->ctx, cid) : cy;
                const int32_t dist = fixed::guarded_distance(wrap_sub(cx, ux), wrap_sub(cy, uy));
                p.captured[p.cap_count] = cid;
                p.times_ms[p.cap_count] = 0;
                ++p.cap_count;
                if (p.len_count < PayloadCapture::MAX_LEN) {
                    p.lengths[p.len_count++] = static_cast<uint16_t>(dist > 65535 ? 65535 : (dist < 0 ? 0 : dist));
                }
                if ((inst.flags & 1u) == 0) {
                    inst.flags |= 1u;
                    if (on_first != INVALID_ROW_INDEX) {
                        holder.schedule(env, on_first, ACTION_OWN_DELAY, false, cid, INVALID_CONTEXT_ID);
                    }
                }
                if (on_obj != INVALID_ROW_INDEX && host->holder_of != nullptr) {
                    if (ActionHolder* uh = host->holder_of(host->ctx, cid)) {
                        uh->schedule(env, on_obj, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
                    }
                }
                if (buff_id != INVALID_ROW_INDEX && host->spawn_buff != nullptr) {
                    host->spawn_buff(host->ctx, cid, buff_id, 99999, owner_id, true);
                }
            }
        }
        p.claimed_count = 0;

        const int32_t max_units = tables.action_field_int(inst.action_id, H_NUMBER_OF_UNITS_TO_CAPTURE, 0);
        if (static_cast<int32_t>(p.cap_count) < max_units && p.cooldown_ms <= 0) {
            const int32_t cap_rad = tables.action_field_int(inst.action_id, H_CAPTURE_RADIUS, 0);
            const int32_t cap_prio = tables.action_field_int(inst.action_id, H_CAPTURE_PRIORITY, 0);
            int32_t found[MAX_ENTITIES];
            int32_t fn = query_circle_safe(env, b, owner_id, ox, oy, cap_rad, flt, false, found, MAX_ENTITIES);
            while (fn > 0 && static_cast<int32_t>(p.cap_count + p.claimed_count) < max_units
                   && p.claimed_count < PayloadCapture::MAX_CLM) {
                int32_t best_idx = 0;
                int32_t best_sq = INT32_MAX_VAL;
                for (int32_t i = 0; i < fn; ++i) {
                    const int32_t dx = wrap_sub(ox, host->entity_x ? host->entity_x(host->ctx, found[i]) : 0);
                    const int32_t dy = wrap_sub(oy, host->entity_y ? host->entity_y(host->ctx, found[i]) : 0);
                    const int32_t sq = wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy));
                    if (sq < best_sq) {
                        best_sq = sq;
                        best_idx = i;
                    }
                }
                const int32_t pick = found[best_idx];
                for (int32_t i = best_idx; i + 1 < fn; ++i) found[i] = found[i + 1];
                --fn;
                if (list_contains_i32(p.captured, p.cap_count, pick)) continue;
                const int32_t ux = host->entity_x ? host->entity_x(host->ctx, pick) : ox;
                const int32_t uy = host->entity_y ? host->entity_y(host->ctx, pick) : oy;
                const int32_t prio = wrap_sub(
                    static_cast<int32_t>(static_cast<uint32_t>(cap_prio) << 16),
                    fixed::guarded_distance(wrap_sub(ox, ux), wrap_sub(oy, uy)));
                if (b != nullptr && b->lock_request != nullptr) {
                    b->lock_request(host->ctx, owner_id, pick, 0, prio, 0, -1);
                }
                p.claimed[p.claimed_count++] = pick;
            }
        }
    }

    // Drags
    if (p.cap_count == 0) {
        p.hit_timer_ms = 0;
    } else {
        const int32_t hit_freq = tables.action_field_int(inst.action_id, H_HIT_FREQUENCY, 0);
        const int32_t dmg_per_hit = tables.action_field_int(inst.action_id, H_DAMAGE_PER_HIT, 0);
        const int32_t drag_delay = tables.action_field_int(inst.action_id, H_DRAG_DELAY, 0);
        const int32_t pause_grab = tables.action_field_int(inst.action_id, H_TIME_PAUSED_WHEN_GRABBING, 0);
        const int32_t drag_time = tables.action_field_int(inst.action_id, H_CAPTURE_DRAG_TIME, 0);
        const int32_t hide_dist = tables.action_field_int(inst.action_id, H_HIDE_DISTANCE, 0);
        const int32_t h_mod = tables.action_field_int(inst.action_id, H_HEIGHT_MODIFIER, -15000);
        const int32_t h_cap = tables.action_field_int(inst.action_id, H_HEIGHT_MODIFIER_CAP, 0);
        const int32_t hide_act = field_action_ref(tables, inst.action_id, H_HIDE_ACTION);
        const int32_t on_cap = field_action_ref(tables, inst.action_id, H_ON_CAPTURE_ACTION);
        const bool no_buff = field_buff_ref(tables, inst.action_id, H_BUFF_DURING_CAPTURE) == INVALID_ROW_INDEX;

        const int32_t timer = p.hit_timer_ms;
        if (timer >= hit_freq) p.hit_timer_ms = 0;
        bool reached = false;
        for (int32_t k = 0; k < static_cast<int32_t>(p.cap_count); ++k) {
            const int32_t cid = p.captured[k];
            const int32_t t = static_cast<int32_t>(p.times_ms[k]);
            const bool delayed = t >= drag_delay;
            if (delayed) {
                if (b != nullptr && b->capture_tagged != nullptr) b->capture_tagged(host->ctx, cid, no_buff);
                const int32_t ux = host->entity_x ? host->entity_x(host->ctx, cid) : ox;
                const int32_t uy = host->entity_y ? host->entity_y(host->ctx, cid) : oy;
                const int32_t dist = fixed::guarded_distance(wrap_sub(ox, ux), wrap_sub(oy, uy));
                const int32_t paused = wrap_sub(wrap_sub(t, drag_delay), pause_grab);
                bool done_drag = false;
                if (paused < 0) {
                    if (b != nullptr && b->face_toward != nullptr) b->face_toward(host->ctx, cid, ox, oy);
                } else if (paused >= drag_time || dist < hide_dist) {
                    if (!is_proj && host->raise_watched_tags != nullptr) {
                        host->raise_watched_tags(host->ctx, owner_id, tables.entity_flags.has_capture);
                    }
                    if (b != nullptr && b->capture_put_on != nullptr) {
                        b->capture_put_on(host->ctx, owner_id, cid, ox, oy, h_mod, h_cap);
                    }
                    if ((p.complete_mask & static_cast<uint8_t>(1u << k)) == 0) {
                        p.complete_mask |= static_cast<uint8_t>(1u << k);
                        if (on_cap != INVALID_ROW_INDEX) {
                            holder.schedule(env, on_cap, ACTION_OWN_DELAY, false, cid, INVALID_CONTEXT_ID);
                        }
                    }
                    done_drag = true;
                } else if (drag_time > 0) {
                    const int32_t len = k < static_cast<int32_t>(p.len_count) ? static_cast<int32_t>(p.lengths[k]) : dist;
                    const int32_t angle = fixed::div(wrap_mul(fixed::div(wrap_mul(paused, 100000), drag_time), 90), 100000);
                    const int32_t sine = fixed::sine1024(angle);
                    const int32_t step = fixed::div(fixed::div(wrap_mul(wrap_mul(wrap_sub(len, hide_dist), sine), 50), 1048), drag_time);
                    Vec2i vec{wrap_sub(ox, ux), wrap_sub(oy, uy)};
                    fixed::normalize(vec, step);
                    if (b != nullptr && b->capture_dragged != nullptr) {
                        b->capture_dragged(host->ctx, owner_id, cid, wrap_add(ux, vec.x), wrap_add(uy, vec.y), ox, oy);
                    }
                }
                if (done_drag && hide_act != INVALID_ROW_INDEX) {
                    const bool is_hidden = host->entity_tags != nullptr
                                           && host->entity_tags(host->ctx, cid).any(tables.entity_flags.hidden);
                    if (!is_hidden && host->holder_of != nullptr) {
                        if (ActionHolder* uh = host->holder_of(host->ctx, cid)) {
                            uh->schedule(env, hide_act, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
                        }
                    }
                }
            }
            const int32_t nt = t + TICK_MS;
            p.times_ms[k] = static_cast<uint16_t>(nt > 65535 ? 65535 : nt);
            if (timer >= hit_freq && !is_proj && dmg_per_hit > 0 && b != nullptr && b->queue_raw_damage != nullptr) {
                const int32_t lvl = host->entity_packed_level ? host->entity_packed_level(host->ctx, owner_id) : 0;
                const int32_t rar = b->entity_rarity_id ? b->entity_rarity_id(host->ctx, owner_id) : RARITY_COMMON;
                const int32_t dmg = scale_card_damage(tables, dmg_per_hit, lvl, rar);
                const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
                b->queue_raw_damage(host->ctx, owner_id, cid, dmg, 0, 0, side, false, true);
            }
            reached = reached || delayed;
        }
        const int32_t hit_step = (!is_proj && host->entity_hit_speed_scale != nullptr)
                                     ? host->entity_hit_speed_scale(host->ctx, owner_id, TICK_MS)
                                     : TICK_MS;
        p.hit_timer_ms = reached ? wrap_add(p.hit_timer_ms, hit_step) : 0;
    }

    if (p.cooldown_ms >= 1) {
        p.cooldown_ms = wrap_sub(p.cooldown_ms, TICK_MS);
    }
    store_payload(inst, p);
}

// ============================================================================
// [14] GoblinDrillEvoRelocate — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/unit/GoblinDrillRelocateRun.java @ c82e2d0f
// ============================================================================

inline constexpr int32_t DRILL_RING[20][2] = {
    {-5, 5}, {-5, 3}, {-5, 1}, {-5, -1}, {-5, -3}, {-5, -5}, {-3, -5}, {-1, -5}, {1, -5}, {3, -5},
    {5, -5}, {5, -3}, {5, -1}, {5, 1},   {5, 3},   {5, 5},   {3, 5},   {1, 5},   {-1, 5}, {-3, 5}
};
inline constexpr int32_t DRILL_STEP_X[20] = {
    0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, -2, -2, -2, -2, -2
};
inline constexpr int32_t DRILL_STEP_Y[20] = {
    -2, -2, -2, -2, -2, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0
};

inline void goblin_drill_start(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadGoblinDrillRelocate p{};

    const int32_t first_act = field_action_ref(tables, inst.action_id, H_FIRST_APPEAR_ACTION);
    if (first_act != INVALID_ROW_INDEX) {
        holder.schedule(env, first_act, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
    }
    p.x = fixed::div(host->entity_x ? host->entity_x(host->ctx, owner_id) : 0, 500);
    p.y = fixed::div(host->entity_y ? host->entity_y(host->ctx, owner_id) : 0, 500);
    const int32_t enemy = 1 - ((host->entity_side ? host->entity_side(host->ctx, owner_id) : 0) & 1);
    p.index = -1;
    if (b != nullptr && b->side_princess_towers != nullptr) {
        int32_t tws[4];
        const int32_t tn = b->side_princess_towers(host->ctx, enemy, tws, 4);
        for (int32_t ti = 0; ti < tn && p.index < 0; ++ti) {
            const int32_t tx = fixed::div(host->entity_x ? host->entity_x(host->ctx, tws[ti]) : 0, 500);
            const int32_t ty = fixed::div(host->entity_y ? host->entity_y(host->ctx, tws[ti]) : 0, 500);
            for (int32_t i = 0; i < 20; ++i) {
                if (tx + DRILL_RING[i][0] == p.x && ty + DRILL_RING[i][1] == p.y) {
                    p.index = i;
                    break;
                }
            }
        }
    }
    if (p.index >= 0 && b != nullptr && b->side_king_tower != nullptr) {
        const int32_t king = b->side_king_tower(host->ctx, enemy);
        if (king != INVALID_ENTITY_ID) {
            const int32_t kx = fixed::div(host->entity_x ? host->entity_x(host->ctx, king) : 0, 500);
            const int32_t ky = fixed::div(host->entity_y ? host->entity_y(host->ctx, king) : 0, 500);
            const int32_t steps = tables.action_field_int(inst.action_id, H_STEPS_TO_MOVE, 5);
            int32_t fx = p.x, fy = p.y, fi = p.index;
            int32_t bx = p.x, by = p.y, bi = p.index;
            for (int32_t s = 0; s < steps; ++s) {
                fx += DRILL_STEP_X[fi];
                fy += DRILL_STEP_Y[fi];
                fi = fi > 18 ? fi - 19 : fi + 1;
                bi = bi < 1 ? 19 : bi - 1;
                bx -= DRILL_STEP_X[bi];
                by -= DRILL_STEP_Y[bi];
            }
            const int32_t fwd_raw = wrap_add(wrap_mul(fx - kx, fx - kx), wrap_mul(fy - ky, fy - ky));
            const int32_t fwd = fwd_raw > 0 ? fwd_raw : 0;
            const int32_t bwd = wrap_add(wrap_mul(bx - kx, bx - kx), wrap_mul(by - ky, by - ky));
            p.backward = (bwd > fwd) ? 1 : 0;
        }
    }
    store_payload(inst, p);
}

inline void goblin_drill_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadGoblinDrillRelocate p = load_payload<PayloadGoblinDrillRelocate>(inst);

    if (p.phase > 0 && (p.phase & 1) == 1) {
        const HitPoints* hp = host->entity_hit_points ? host->entity_hit_points(host->ctx, owner_id) : nullptr;
        if (hp == nullptr || hp->maximum <= 0) {
            store_payload(inst, p);
            return;
        }
        const int32_t share = fixed::div(wrap_mul(hp->hit_points, 100), hp->maximum);
        const int32_t idx = (p.phase - 1) / 2;
        int32_t thr = -1;
        if (const ActionField* tf = tables.find_action_field(inst.action_id, H_HIDE_HP_THRESHOLDS)) {
            if (tf->type == AFT_INT_LIST && idx < tf->val_b) {
                thr = tables.ints_ptr(Slice{tf->val_a, tf->val_b})[idx];
            }
        }
        if (share > thr) {
            const int32_t pend = (b != nullptr && b->entity_pending_damage != nullptr)
                                     ? b->entity_pending_damage(host->ctx, owner_id)
                                     : 0;
            const int32_t left = fixed::div(wrap_mul(wrap_sub(hp->hit_points, pend), 100), hp->maximum);
            if (left <= thr && b != nullptr && b->start_spawn_immunity != nullptr) {
                b->start_spawn_immunity(host->ctx, owner_id);
            }
            store_payload(inst, p);
            return;
        }
        ++p.phase;
        p.timer_ms = 0;
    }

    const int32_t st = host->entity_state ? host->entity_state(host->ctx, owner_id) : entity_state::STANDING;
    const bool is_hidden = (st == entity_state::WAITING_TO_DEPLOY)
                           || (b != nullptr && b->entity_hidden != nullptr && b->entity_hidden(host->ctx, owner_id));
    if (is_hidden) {
        p.timer_ms = wrap_sub(p.timer_ms, TICK_MS);
        if (b != nullptr && b->set_pending_flags != nullptr) {
            b->set_pending_flags(host->ctx, owner_id, tables.entity_flags.no_summon);
        }
        if (p.moving != 0 && p.timer_ms <= 100) {
            if (b != nullptr && b->set_position != nullptr) {
                b->set_position(host->ctx, owner_id, wrap_mul(p.x, 500), wrap_mul(p.y, 500), 0, true);
            }
            p.moving = 0;
        }
        if (p.timer_ms > 0) {
            store_payload(inst, p);
            return;
        }
        ++p.phase;
        const int32_t ri = (p.phase - 2) / 2;
        if (const ActionField* rf = tables.find_action_field(inst.action_id, H_REAPPEAR_ACTIONS)) {
            if (rf->type == AFT_ACTION_LIST && ri >= 0 && ri < rf->val_b) {
                const int32_t aid = tables.ids_ptr(Slice{rf->val_a, rf->val_b})[ri];
                if (aid != INVALID_ROW_INDEX) {
                    holder.schedule(env, aid, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
                }
            }
        }
        if (b != nullptr && b->request_state != nullptr) {
            b->request_state(host->ctx, owner_id, entity_state::DEPLOYING);
        }
        store_payload(inst, p);
        return;
    }

    if (p.timer_ms != 0) {
        store_payload(inst, p);
        return;
    }
    if (b != nullptr && b->request_state != nullptr) b->request_state(host->ctx, owner_id, entity_state::SPAWN_PATHFIND);
    if (b != nullptr && b->start_spawn_immunity != nullptr) b->start_spawn_immunity(host->ctx, owner_id);
    if (host->entity_state != nullptr && host->entity_state(host->ctx, owner_id) != entity_state::SPAWN_PATHFIND) {
        store_payload(inst, p);
        return;
    }
    p.timer_ms = tables.action_field_int(inst.action_id, H_HIDE_TIME, 0);
    const int32_t hi = (p.phase - 1) / 2;
    if (const ActionField* hf = tables.find_action_field(inst.action_id, H_HIDE_ACTIONS)) {
        if (hf->type == AFT_ACTION_LIST && hi >= 0 && hi < hf->val_b) {
            const int32_t aid = tables.ids_ptr(Slice{hf->val_a, hf->val_b})[hi];
            if (aid != INVALID_ROW_INDEX) {
                holder.schedule(env, aid, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
            }
        }
    }
    if (p.index >= 0) {
        const int32_t steps = tables.action_field_int(inst.action_id, H_STEPS_TO_MOVE, 5);
        for (int32_t s = 0; s < steps; ++s) {
            if (p.backward != 0) {
                p.index = p.index < 1 ? 19 : p.index - 1;
                p.x -= DRILL_STEP_X[p.index];
                p.y -= DRILL_STEP_Y[p.index];
            } else {
                p.x += DRILL_STEP_X[p.index];
                p.y += DRILL_STEP_Y[p.index];
                p.index = p.index > 18 ? p.index - 19 : p.index + 1;
            }
        }
    }
    p.moving = 1;
    store_payload(inst, p);
}

// ============================================================================
// [15] BarbBarrelHeroReRoll — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/unit/BarbReRollRun.java @ c82e2d0f
// ============================================================================

inline void barb_reroll_finish(
    const ActionHostOps* host, const ActionBatchBHostOps* b, int32_t owner_id, ActionInstance& inst) noexcept {
    inst.finish();
    if (b != nullptr && b->lock_claim != nullptr && b->lock_release != nullptr) {
        if (b->lock_claim(host->ctx, owner_id, owner_id, 0)) {
            b->lock_release(host->ctx, owner_id, owner_id, 0);
        }
    }
    if (b != nullptr && b->relocate_off_water != nullptr && b->set_position != nullptr) {
        const int32_t x = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
        const int32_t y = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
        const int32_t z = b->entity_z ? b->entity_z(host->ctx, owner_id) : 0;
        int32_t rx = x, ry = y;
        b->relocate_off_water(host->ctx, x, y, &rx, &ry);
        b->set_position(host->ctx, owner_id, rx, ry, z, false);
    }
}

inline void barb_reroll_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadBarbReRoll p = load_payload<PayloadBarbReRoll>(inst);

    const HitPoints* hp = host->entity_hit_points ? host->entity_hit_points(host->ctx, owner_id) : nullptr;
    if (hp != nullptr && hp->hit_points <= 0) {
        barb_reroll_finish(host, b, owner_id, inst);
        store_payload(inst, p);
        return;
    }
    const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
    const int32_t sign = (side & 1) == 0 ? 1 : -1;
    if (b != nullptr && b->set_facing != nullptr) {
        b->set_facing(host->ctx, owner_id, 0, sign * 256);
    }
    if (host->entity_tags != nullptr && host->entity_tags(host->ctx, owner_id).any(tables.entity_flags.captured)) {
        store_payload(inst, p);
        return;
    }
    p.counter = (p.counter > TICK_MS ? p.counter : TICK_MS) - TICK_MS;
    const int32_t spawn_delay = tables.action_field_int(inst.action_id, H_SPAWN_DELAY, 0);
    if (p.counter != 0) {
        const int32_t off_y = tables.action_field_int(inst.action_id, H_OFFSET_Y, 0);
        const int32_t share = fixed::div_or_zero(wrap_mul(off_y, TICK_MS), spawn_delay);
        if (b != nullptr && b->set_position != nullptr) {
            const int32_t x = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
            const int32_t y = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
            const int32_t z = b->entity_z ? b->entity_z(host->ctx, owner_id) : 0;
            b->set_position(host->ctx, owner_id, x, wrap_add(y, wrap_mul(sign, share)), z, false);
        }
        store_payload(inst, p);
        return;
    }
    if (p.projectile_id == INVALID_ENTITY_ID && p.launched == 0) {
        const int32_t start_act = field_action_ref(tables, inst.action_id, H_ON_REROLL_START_ACTION);
        if (start_act != INVALID_ROW_INDEX) {
            holder.schedule(env, start_act, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
        }
        const int32_t proj_row = field_proj_ref(tables, inst.action_id, H_REROLL_PROJECTILE);
        if (proj_row != INVALID_ROW_INDEX && b != nullptr && b->launch_projectile != nullptr) {
            const int32_t x = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
            const int32_t y = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
            const int32_t z = (b->entity_z ? b->entity_z(host->ctx, owner_id) : 0)
                              + (b->entity_height_offset ? b->entity_height_offset(host->ctx, owner_id) : 0);
            const int32_t range = static_cast<size_t>(proj_row) < tables.projectiles.size()
                                      ? tables.projectiles[static_cast<size_t>(proj_row)].projectile_range
                                      : 0;
            p.projectile_id = b->launch_projectile(
                host->ctx, owner_id, proj_row, INVALID_ENTITY_ID, x, y, z, x, wrap_add(y, wrap_mul(sign, range)), 0);
        }
        p.launched = 1;
    }
    if (p.projectile_id == INVALID_ENTITY_ID) {
        barb_reroll_finish(host, b, owner_id, inst);
        store_payload(inst, p);
        return;
    }
    if (b != nullptr && b->set_position != nullptr) {
        const int32_t px = host->entity_x ? host->entity_x(host->ctx, p.projectile_id) : 0;
        const int32_t py = host->entity_y ? host->entity_y(host->ctx, p.projectile_id) : 0;
        const int32_t z = b->entity_z ? b->entity_z(host->ctx, owner_id) : 0;
        b->set_position(host->ctx, owner_id, px, py, z, false);
    }
    const TagMask roll_tags = action_field_tag_mask(tables, inst.action_id, H_TAGS_WHILE_REROLLING);
    if (!roll_tags.empty() && host->raise_watched_tags != nullptr) {
        host->raise_watched_tags(host->ctx, owner_id, roll_tags);
    }
    if (b != nullptr && b->entity_projectile_deflections != nullptr) {
        const int32_t cur_defl = b->entity_projectile_deflections(host->ctx, p.projectile_id);
        if (cur_defl != p.deflections) {
            if (b->turn_over_unit != nullptr) {
                b->turn_over_unit(host->ctx, owner_id, (side & 1) == 0 ? 1 : 0);
            }
            p.deflections = cur_defl;
        }
    }
    store_payload(inst, p);
}


// ============================================================================
// [16] RollingProjectile — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/action/RollingProjectile.java
//      & battle/projectile/RollingRun.java @ c82e2d0f (https://github.com/voonhous/crforge)
// ============================================================================

inline void rolling_compute_dest(
    const GameTables& /*tables*/, const ActionHostOps* host, const ActionBatchBHostOps* b,
    int32_t owner_id, int32_t dx_in, int32_t dy_in, int32_t& out_dx, int32_t& out_dy) noexcept {
    // Ported line-for-line from crforge RollingRun.java:90-118 @ c82e2d0f
    const int32_t x = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t y = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
    // Standard 1v1 TileMap width = 36 half-tiles -> half = 18, CELL_UNITS = 500
    constexpr int32_t map_w_cells = 36;
    constexpr int32_t half = map_w_cells >> 1;
    int32_t tx = wrap_add(fixed::div(x, 500) >= half ? wrap_neg(dx_in) : dx_in, x);
    int32_t ty = wrap_add((side & 1) != 0 ? wrap_neg(dy_in) : dy_in, y);
    Vec2i step{wrap_sub(tx, x), wrap_sub(ty, y)};
    const int32_t distance = fixed::normalize(step, 100);
    out_dx = x;
    out_dy = y;
    if (distance < 0) {
        return;
    }
    if (b == nullptr || b->roll_blocked == nullptr) {
        out_dx = tx;
        out_dy = ty;
        return;
    }
    int32_t walked = 0;
    while (true) {
        if (!b->roll_blocked(host->ctx, tx, ty)) {
            out_dx = tx;
            out_dy = ty;
            return;
        }
        walked = wrap_add(walked, 100);
        tx = wrap_sub(tx, step.x);
        ty = wrap_sub(ty, step.y);
        if (walked > distance) {
            return;
        }
    }
}

inline void rolling_hit_pass(
    const ActionEnv& env, const ActionBatchBHostOps* b,
    int32_t owner_id, ActionInstance& inst, PayloadRolling& p) noexcept {
    // Ported line-for-line from crforge RollingRun.java:159-168 @ c82e2d0f
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    if (b == nullptr || b->query_circle == nullptr) {
        return;
    }
    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    const int32_t radius = tables.action_field_int(inst.action_id, H_RADIUS, 0);
    int32_t flt = field_filter_ref(tables, inst.action_id, H_TARGET_FILTER);
    if (flt == INVALID_ROW_INDEX) {
        flt = field_filter_ref(tables, inst.action_id, H_HIT_FILTER);
    }
    int32_t found[MAX_ENTITIES];
    const int32_t n = b->query_circle(host->ctx, owner_id, ox, oy, radius, flt, false, found, MAX_ENTITIES);

    const int32_t buff_id = field_buff_ref(tables, inst.action_id, H_BUFF_ON_HIT);
    const int32_t buff_ms = tables.action_field_int(inst.action_id, H_BUFF_TIME, 0);

    for (int32_t i = 0; i < n; ++i) {
        const int32_t tid = found[i];
        if (list_contains_i32(p.hit_ids, p.hit_count, tid)) continue;
        if (p.hit_count < PayloadRolling::MAX_HIT) {
            p.hit_ids[p.hit_count++] = tid;
        }
        if (buff_id != INVALID_ROW_INDEX && host->spawn_buff != nullptr) {
            host->spawn_buff(host->ctx, tid, buff_id, buff_ms, owner_id, false);
        }
    }
}

inline void rolling_start(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    // Ported line-for-line from crforge RollingRun.java:66-72 @ c82e2d0f
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    if (b != nullptr && b->roll_deflection_pass != nullptr) {
        b->roll_deflection_pass(host->ctx, owner_id);
    }
    PayloadRolling p{};
    const int32_t dist_x = tables.action_field_int(inst.action_id, H_DISTANCE_X, 0);
    const int32_t dist_y = tables.action_field_int(inst.action_id, H_DISTANCE_Y, 0);
    rolling_compute_dest(tables, host, b, owner_id, dist_x, dist_y, p.dest_x, p.dest_y);
    p.seen_deflections = 0;
    p.rolled_x = 0;
    p.rolled_y = 0;
    store_payload(inst, p);
}

inline void rolling_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    // Ported line-for-line from crforge RollingRun.java:127-156 @ c82e2d0f
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadRolling p = load_payload<PayloadRolling>(inst);

    const int32_t defl = (b != nullptr && b->entity_projectile_deflections != nullptr)
                             ? b->entity_projectile_deflections(host->ctx, owner_id)
                             : 0;
    if (defl > p.seen_deflections) {
        p.seen_deflections = defl;
        const int32_t rem_x = wrap_sub(tables.action_field_int(inst.action_id, H_DISTANCE_X, 0), p.rolled_x);
        const int32_t rem_y = wrap_sub(tables.action_field_int(inst.action_id, H_DISTANCE_Y, 0), p.rolled_y);
        rolling_compute_dest(tables, host, b, owner_id, rem_x, rem_y, p.dest_x, p.dest_y);
    }

    rolling_hit_pass(env, b, owner_id, inst, p);

    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    const int32_t oz = (b != nullptr && b->entity_z != nullptr) ? b->entity_z(host->ctx, owner_id) : 0;
    const int32_t dx = wrap_sub(p.dest_x, ox);
    const int32_t dy = wrap_sub(p.dest_y, oy);
    // Exact crforge RollingRun.java:138-139: plain wrapped dx*dx + dy*dy, dist = sum < 0 ? 0 : isqrt(sum)
    const int32_t sum = wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy));
    const int32_t dist = sum < 0 ? 0 : fixed::isqrt(sum);

    // RollingProjectile Speed column is already units per step (RollingRun.java:140-142)!
    const int32_t speed = tables.action_field_int(inst.action_id, H_SPEED, 0);
    if (speed < dist) {
        const int32_t sx = fixed::div(wrap_mul(speed, dx), dist);
        const int32_t sy = fixed::div(wrap_mul(speed, dy), dist);
        if (b != nullptr && b->set_position != nullptr) {
            b->set_position(host->ctx, owner_id, wrap_add(ox, sx), wrap_add(oy, sy), oz, false);
        }
        p.rolled_x = wrap_add(p.rolled_x, sx);
        p.rolled_y = wrap_add(p.rolled_y, sy);
        if (b != nullptr && b->roll_deflection_pass != nullptr) {
            b->roll_deflection_pass(host->ctx, owner_id);
        }
        store_payload(inst, p);
        return;
    }

    if (b != nullptr && b->set_position != nullptr) {
        b->set_position(host->ctx, owner_id, p.dest_x, p.dest_y, oz, false);
    }
    rolling_hit_pass(env, b, owner_id, inst, p);
    if (b != nullptr && b->release_projectile != nullptr) {
        b->release_projectile(host->ctx, owner_id);
    }
    inst.finish();
    store_payload(inst, p);
}

// ============================================================================
// [17] ChainProjectileAttack — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/action/ChainProjectileAttack.java @ c82e2d0f
// ============================================================================

inline int32_t chain_proj_resolve_row(
    const GameTables& tables, int32_t action_id, int32_t hop_index) noexcept {
    const ActionField* f = tables.find_action_field(action_id, H_PROJECTILES);
    if (f == nullptr || f->val_b <= 0) {
        return field_proj_ref(tables, action_id, H_PROJECTILE);
    }
    const int32_t idx = hop_index < f->val_b ? hop_index : (f->val_b - 1);
    if (f->type == AFT_PROJ_REF) {
        return f->val_a;
    }
    if (f->type == AFT_STRING_LIST) {
        const StringId sid = tables.ids_ptr(Slice{f->val_a, f->val_b})[idx];
        return resolve_proj_id(tables, tables.str(sid));
    }
    return INVALID_ROW_INDEX;
}

inline int32_t chain_proj_resolve_filter(
    const GameTables& tables, int32_t action_id, int32_t hop_index) noexcept {
    const ActionField* f = tables.find_action_field(action_id, H_CHAIN_TARGETS);
    if (f == nullptr || f->val_b <= 0) {
        return field_filter_ref(tables, action_id, H_TARGET_FILTER);
    }
    const int32_t idx = hop_index < f->val_b ? hop_index : (f->val_b - 1);
    if (f->type == AFT_FILTER_REF) {
        return f->val_a;
    }
    if (f->type == AFT_STRING_LIST) {
        const StringId sid = tables.ids_ptr(Slice{f->val_a, f->val_b})[idx];
        return resolve_filter_id(tables, tables.str(sid));
    }
    return INVALID_ROW_INDEX;
}

inline int32_t chain_proj_delay_for_hop(
    const GameTables& tables, int32_t action_id, int32_t hop_index) noexcept {
    const ActionField* f = tables.find_action_field(action_id, H_CHAIN_DELAYS);
    if (f == nullptr || f->type != AFT_INT_LIST || f->val_b <= 0) {
        return 0;
    }
    const int32_t idx = hop_index < f->val_b ? hop_index : (f->val_b - 1);
    return tables.ints_ptr(Slice{f->val_a, f->val_b})[idx];
}

inline void chain_proj_remember(
    const GameTables& tables, int32_t action_id, PayloadChainProj& p, int32_t target_id) noexcept {
    // Exact port of ChainProjectileAttack.java:260-264 @ c82e2d0f (max == -1 means unlimited)
    const int32_t cap = tables.action_field_int(action_id, H_MAX_TARGETS_TO_REMEMBER, -1);
    const int32_t max_keep = (cap < 0 || cap > PayloadChainProj::MAX_REM) ? PayloadChainProj::MAX_REM : cap;
    if (max_keep == 0) return;
    if (p.rem_count < max_keep) {
        p.remembered[p.rem_count++] = target_id;
    } else {
        for (int32_t i = 0; i + 1 < max_keep; ++i) {
            p.remembered[i] = p.remembered[i + 1];
        }
        p.remembered[max_keep - 1] = target_id;
    }
}

inline void chain_proj_hop(
    ActionHolder& holder, const ActionEnv& env, const ActionBatchBHostOps* b,
    ActionInstance& inst, PayloadChainProj& p, int32_t target_id) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const int32_t owner_id = holder.owner_entity_id;
    const int32_t proj_row = chain_proj_resolve_row(tables, inst.action_id, p.hops);
    int32_t sx = p.x;
    int32_t sy = p.y;
    int32_t sz = p.z;
    if (p.hops == 0) {
        sx = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
        sy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
        sz = (b != nullptr && b->entity_z != nullptr ? b->entity_z(host->ctx, owner_id) : 0)
             + (b != nullptr && b->entity_height_offset != nullptr ? b->entity_height_offset(host->ctx, owner_id) : 0);
    }
    const int32_t tx = host->entity_x ? host->entity_x(host->ctx, target_id) : sx;
    const int32_t ty = host->entity_y ? host->entity_y(host->ctx, target_id) : sy;
    int32_t pid = INVALID_ENTITY_ID;
    if (proj_row != INVALID_ROW_INDEX && b != nullptr && b->launch_projectile != nullptr) {
        // Exact port of CharacterEntity.java:5804-5813 / BattleWorld.java:1079-1106:
        // hop 0 uses launchAt (-2 sentinel), subsequent hops use launchThrown (-3 sentinel)
        const int32_t mode_sentinel = (p.hops == 0) ? -2 : -3;
        pid = b->launch_projectile(host->ctx, owner_id, proj_row, target_id, sx, sy, sz, tx, ty, mode_sentinel);
    }
    p.projectile_id = pid;
    p.prev_id = target_id;
    p.x = tx;
    p.y = ty;
    p.z = (b != nullptr && b->entity_z != nullptr) ? b->entity_z(host->ctx, target_id) : sz;
    chain_proj_remember(tables, inst.action_id, p, target_id);
    ++p.hops;
    p.hop_timer_ms = -1;
}

inline int32_t chain_proj_search(
    const ActionEnv& env, const ActionBatchBHostOps* b,
    int32_t owner_id, const ActionInstance& inst, const PayloadChainProj& p) noexcept {
    // Exact port of ChainProjectileAttack.java:271-309 @ c82e2d0f
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const int32_t range = tables.action_field_int(inst.action_id, H_CHAIN_RANGE, 0);
    const int32_t owner_r = (p.hops == 0 && b != nullptr && b->entity_radius != nullptr)
                                ? b->entity_radius(host->ctx, owner_id)
                                : 0;
    const int32_t reach = wrap_add(range, owner_r);
    const int32_t flt_hop = p.hops > 0 ? (p.hops - 1) : 0;
    const int32_t flt = chain_proj_resolve_filter(tables, inst.action_id, flt_hop);
    int32_t found[MAX_ENTITIES];
    const int32_t n = query_circle_safe(env, b, owner_id, p.x, p.y, reach, flt, true, found, MAX_ENTITIES);
    const bool repeat = tables.action_field_bool(inst.action_id, H_REPEAT_TARGETS, false);
    const bool deprio = tables.action_field_bool(inst.action_id, H_DEPRIORITIZE_REPEAT_TARGETS, false);
    const bool previous_only = repeat && !deprio;

    auto find_excluding = [&](bool use_previous_only) noexcept -> int32_t {
        int32_t best = INVALID_ENTITY_ID;
        int32_t best_dist = INT32_MAX_VAL;
        for (int32_t i = 0; i < n; ++i) {
            const int32_t cid = found[i];
            if (use_previous_only) {
                if (cid == p.prev_id) continue;
            } else {
                if (list_contains_i32(p.remembered, p.rem_count, cid)) continue;
            }
            const int32_t cx = host->entity_x ? host->entity_x(host->ctx, cid) : 0;
            const int32_t cy = host->entity_y ? host->entity_y(host->ctx, cid) : 0;
            const int32_t sq = fixed::squared_distance(cx, cy, p.x, p.y);
            const int32_t prio = (b != nullptr && b->entity_const_priority != nullptr)
                                     ? b->entity_const_priority(host->ctx, cid)
                                     : 0;
            const int32_t score_raw = wrap_sub(sq, prio);
            const int32_t d = score_raw > 0 ? score_raw : 0;
            if (d < best_dist) {
                best = cid;
                best_dist = d;
            }
        }
        return best;
    };

    int32_t pick = find_excluding(previous_only);
    if (pick == INVALID_ENTITY_ID && deprio) {
        pick = find_excluding(true);
    }
    return pick;
}

inline void chain_proj_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    // Exact port of ChainProjectileAttack.java:205-244 @ c82e2d0f
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadChainProj p = load_payload<PayloadChainProj>(inst);

    if (p.hops == 0) {
        const int32_t first_t = p.instigator_id != INVALID_ENTITY_ID ? p.instigator_id : inst.instigator_id;
        if (first_t == INVALID_ENTITY_ID || (host->is_live_object != nullptr && !host->is_live_object(host->ctx, first_t))) {
            inst.finish();
            store_payload(inst, p);
            return;
        }
        chain_proj_hop(holder, env, b, inst, p, first_t);
        p.time_ms = wrap_add(p.time_ms, TICK_MS);
        store_payload(inst, p);
        return;
    }

    const int32_t max_len = tables.action_field_int(inst.action_id, H_MAX_CHAIN_LENGTH, -1);
    const int32_t max_time = tables.action_field_int(inst.action_id, H_MAX_TIME, -1);
    const TagMask owner_tags = host->entity_tags != nullptr ? host->entity_tags(host->ctx, owner_id) : TagMask{};
    const bool atk_or_no_atk = owner_tags.any(tables.entity_flags.attacking) || owner_tags.any(tables.entity_flags.no_attack);
    const bool targeting_on = host->entity_targeting_active == nullptr || host->entity_targeting_active(host->ctx, owner_id);
    if (atk_or_no_atk
        || !targeting_on
        || (max_len != -1 && p.hops >= max_len)
        || (max_time != -1 && p.time_ms >= max_time)) {
        inst.finish();
        holder.attack_ended(env);
        store_payload(inst, p);
        return;
    }

    if (p.projectile_id != INVALID_ENTITY_ID) {
        if (host->is_live_object != nullptr && !host->is_live_object(host->ctx, p.projectile_id)) {
            p.hop_timer_ms = 0;
            p.projectile_id = INVALID_ENTITY_ID;
        } else if (b != nullptr && b->entity_projectile_aim != nullptr) {
            int32_t ax = p.x, ay = p.y, az = p.z;
            if (b->entity_projectile_aim(host->ctx, p.projectile_id, &ax, &ay, &az)) {
                p.x = ax;
                p.y = ay;
                p.z = az;
            }
        }
    }

    const int32_t need_delay = chain_proj_delay_for_hop(tables, inst.action_id, p.hops > 0 ? (p.hops - 1) : 0);
    if (p.hop_timer_ms >= need_delay) {
        const int32_t next_t = chain_proj_search(env, b, owner_id, inst, p);
        if (next_t != INVALID_ENTITY_ID) {
            chain_proj_hop(holder, env, b, inst, p, next_t);
        } else {
            inst.finish();
        }
        p.hop_timer_ms = -1;
    } else if (p.hop_timer_ms >= 0) {
        const int32_t step = host->entity_hit_speed_scale != nullptr
                                 ? host->entity_hit_speed_scale(host->ctx, owner_id, TICK_MS)
                                 : TICK_MS;
        p.hop_timer_ms = wrap_add(p.hop_timer_ms, step);
    }
    p.time_ms = wrap_add(p.time_ms, TICK_MS);
    store_payload(inst, p);
}

// ============================================================================
// [18] AttackChain — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/unit/AttackChainRun.java @ c82e2d0f
// ============================================================================

inline constexpr int32_t ATTACK_CHAIN_HELD_MS = 99999;
inline constexpr int32_t ATTACK_CHAIN_RANKED = 10;

inline void attack_chain_remove_buff(
    const ActionEnv& env, const ActionBatchBHostOps* b,
    int32_t owner_id, int32_t action_id, PayloadAttackChain& p) noexcept {
    if (p.buff_on != 0) {
        const GameTables& tables = *env.host->tables;
        const int32_t buff_id = field_buff_ref(tables, action_id, H_CHAIN_PHASE_BUFF);
        if (buff_id != INVALID_ROW_INDEX && b != nullptr && b->remove_buff_row != nullptr) {
            b->remove_buff_row(env.host->ctx, owner_id, buff_id);
        }
        p.buff_on = 0;
    }
}

inline void attack_chain_finish(
    ActionHolder& holder, const ActionEnv& env, const ActionBatchBHostOps* b,
    ActionInstance& inst, PayloadAttackChain& p) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const int32_t owner_id = holder.owner_entity_id;
    if (inst.is_finished()) return;
    inst.finish();
    const int32_t fin_act = field_action_ref(tables, inst.action_id, H_ON_FINISHED_ACTION);
    if (fin_act != INVALID_ROW_INDEX) {
        holder.schedule(env, fin_act, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
    }
    (void)b;
    (void)p;
}

inline void attack_chain_end(
    ActionHolder& holder, const ActionEnv& env, const ActionBatchBHostOps* b,
    ActionInstance& inst, PayloadAttackChain& p) noexcept {
    // AttackChainRun.java:284-292
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const int32_t owner_id = holder.owner_entity_id;
    attack_chain_remove_buff(env, b, owner_id, inst.action_id, p);
    if (b != nullptr && b->set_retarget_cooldown != nullptr) {
        b->set_retarget_cooldown(host->ctx, owner_id, 0);
    }
    if (tables.action_field_bool(inst.action_id, H_RESET_TARGET_AFTER_REACH, false)
        && b != nullptr && b->set_reference != nullptr) {
        b->set_reference(host->ctx, owner_id, INVALID_ENTITY_ID, false, false, false, false);
    }
    attack_chain_finish(holder, env, b, inst, p);
}

inline int32_t attack_chain_pick(
    const ActionEnv& env, const ActionBatchBHostOps* b, int32_t owner_id, int32_t action_id, const PayloadAttackChain& p) noexcept {
    // AttackChainRun.java:170-195
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const int32_t res_id = field_resolver_ref(tables, action_id, H_TARGET_RESOLVER);
    if (res_id == INVALID_ROW_INDEX || static_cast<size_t>(res_id) >= tables.target_resolvers.size()) {
        return INVALID_ENTITY_ID;
    }
    const TargetResolverRow& res = tables.target_resolvers[static_cast<size_t>(res_id)];
    ActionResolverCandidate pool[MAX_ENTITIES];
    const int32_t count = collect_resolver_b(env, tables, owner_id, res, pool, MAX_ENTITIES);
    if (count <= 0) return INVALID_ENTITY_ID;
    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    int32_t ranked[ATTACK_CHAIN_RANKED];
    const int32_t rn = resolve_ranked_indices(tables, ox, oy, pool, count, res.strategies, ATTACK_CHAIN_RANKED, ranked);
    const bool validates = (host->entity_targeting_active == nullptr || host->entity_targeting_active(host->ctx, owner_id));
    for (int32_t i = 0; i < rn; ++i) {
        const int32_t cid = pool[ranked[i]].entity_id;
        if (list_contains_i32(p.reached, p.reached_count, cid)) continue;
        if (host->is_live_object != nullptr && !host->is_live_object(host->ctx, cid)) continue;
        if (host->entity_alive != nullptr && !host->entity_alive(host->ctx, cid)) continue;
        if (validates && b != nullptr && b->entity_validates_target != nullptr
            && !b->entity_validates_target(host->ctx, owner_id, cid, true)) {
            continue;
        }
        return cid;
    }
    return INVALID_ENTITY_ID;
}

inline void attack_chain_begin(
    ActionHolder& holder, const ActionEnv& env, const ActionBatchBHostOps* b,
    ActionInstance& inst, PayloadAttackChain& p, int32_t target_id) noexcept {
    // AttackChainRun.java:202-225
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const int32_t owner_id = holder.owner_entity_id;
    if (host->entity_targeting_active != nullptr && !host->entity_targeting_active(host->ctx, owner_id)) {
        return;
    }
    if (b != nullptr && b->switch_movement != nullptr) {
        b->switch_movement(host->ctx, owner_id, true);
    }
    if (b != nullptr && b->set_retarget_cooldown != nullptr) {
        b->set_retarget_cooldown(host->ctx, owner_id, ATTACK_CHAIN_HELD_MS);
    }
    if (b != nullptr && b->set_reference != nullptr) {
        b->set_reference(host->ctx, owner_id, target_id, false, false, false, false);
    }
    p.phase = 1; // MOVING
    if (p.buff_on == 0) {
        const int32_t buff_id = field_buff_ref(tables, inst.action_id, H_CHAIN_PHASE_BUFF);
        if (buff_id != INVALID_ROW_INDEX && host->spawn_buff != nullptr) {
            host->spawn_buff(host->ctx, owner_id, buff_id, ATTACK_CHAIN_HELD_MS, owner_id, false);
            p.buff_on = 1;
        }
    }
    if (p.links == 0) {
        const int32_t began_act = field_action_ref(tables, inst.action_id, H_ON_CHAIN_BEGAN);
        if (began_act != INVALID_ROW_INDEX) {
            holder.schedule(env, began_act, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
        }
    }
}

inline void attack_chain_next_link(
    ActionHolder& holder, const ActionEnv& env, const ActionBatchBHostOps* b,
    ActionInstance& inst, PayloadAttackChain& p) noexcept {
    // AttackChainRun.java:252-278
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const int32_t owner_id = holder.owner_entity_id;
    const bool tgt_active = (host->entity_targeting_active == nullptr || host->entity_targeting_active(host->ctx, owner_id));
    p.phase = 1; // MOVING
    ++p.links;
    if (tgt_active && tables.action_field_bool(inst.action_id, H_RESET_TARGET_AFTER_REACH, false)
        && b != nullptr && b->set_reference != nullptr) {
        b->set_reference(host->ctx, owner_id, INVALID_ENTITY_ID, false, false, false, false);
    }
    const int32_t chain_cnt = tables.action_field_int(inst.action_id, H_CHAIN_COUNT, 0);
    if (p.links >= chain_cnt) {
        const int32_t comp_act = field_action_ref(tables, inst.action_id, H_ON_CHAIN_COMPLETE);
        if (comp_act != INVALID_ROW_INDEX) {
            holder.schedule(env, comp_act, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
        }
        attack_chain_end(holder, env, b, inst, p);
        return;
    }
    const int32_t next_t = attack_chain_pick(env, b, owner_id, inst.action_id, p);
    if (next_t != INVALID_ENTITY_ID) {
        if (tgt_active && b != nullptr && b->set_reference != nullptr) {
            b->set_reference(host->ctx, owner_id, next_t, true, false, false, false);
        }
        if (b != nullptr && b->switch_movement != nullptr) {
            b->switch_movement(host->ctx, owner_id, true);
        }
        return;
    }
    p.phase = 0; // WAITING
    attack_chain_remove_buff(env, b, owner_id, inst.action_id, p);
    if (tgt_active) {
        if (b != nullptr && b->set_reference != nullptr) {
            b->set_reference(host->ctx, owner_id, INVALID_ENTITY_ID, false, false, false, false);
        }
        if (b != nullptr && b->set_retarget_cooldown != nullptr) {
            b->set_retarget_cooldown(host->ctx, owner_id, 0);
        }
    }
}

inline void attack_chain_start_listed(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    // AttackChainRun.java:92-101
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadAttackChain p = load_payload<PayloadAttackChain>(inst);
    const int32_t res_id = field_resolver_ref(tables, inst.action_id, H_TARGET_RESOLVER);
    const int32_t chain_cnt = tables.action_field_int(inst.action_id, H_CHAIN_COUNT, 0);
    if (res_id == INVALID_ROW_INDEX || chain_cnt <= 0) {
        attack_chain_end(holder, env, b, inst, p);
        store_payload(inst, p);
        return;
    }
    const int32_t first_t = attack_chain_pick(env, b, owner_id, inst.action_id, p);
    if (first_t != INVALID_ENTITY_ID) {
        attack_chain_begin(holder, env, b, inst, p, first_t);
    }
    store_payload(inst, p);
}

inline void attack_chain_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    // AttackChainRun.java:104-150
    if (inst.is_finished()) return;
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadAttackChain p = load_payload<PayloadAttackChain>(inst);

    const bool tgt_active = (host->entity_targeting_active == nullptr || host->entity_targeting_active(host->ctx, owner_id));
    const int32_t ref_id = (tgt_active && b != nullptr && b->entity_reference_id != nullptr)
                               ? b->entity_reference_id(host->ctx, owner_id)
                               : INVALID_ENTITY_ID;

    p.elapsed_ms = wrap_add(p.elapsed_ms, TICK_MS);
    const bool expr_done = eval_field_expr_b(env, tables, owner_id, inst.action_id, H_CHAIN_COMPLETE_IF_TRUE, inst.context_id, 0) != 0;
    if (expr_done) {
        const int32_t comp_act = field_action_ref(tables, inst.action_id, H_ON_CHAIN_COMPLETE);
        if (comp_act != INVALID_ROW_INDEX) {
            holder.schedule(env, comp_act, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
        }
        attack_chain_end(holder, env, b, inst, p);
        store_payload(inst, p);
        return;
    }
    const int32_t max_dur = tables.action_field_int(inst.action_id, H_MAX_DURATION_MS, 0);
    if (max_dur >= 1 && p.elapsed_ms >= max_dur) {
        attack_chain_end(holder, env, b, inst, p);
        store_payload(inst, p);
        return;
    }
    const bool pause_zero = tables.action_field_bool(inst.action_id, H_PAUSE_IF_ATTACK_SPEED_ZERO, false);
    if (pause_zero && host->entity_hit_speed_scale != nullptr
        && host->entity_hit_speed_scale(host->ctx, owner_id, 100) == 0) {
        store_payload(inst, p);
        return;
    }

    auto reaches_fn = [&](int32_t tid) noexcept -> bool {
        if (tid == INVALID_ENTITY_ID || b == nullptr) return false;
        if (b->entity_reference_in_range != nullptr) return b->entity_reference_in_range(host->ctx, owner_id, tid);
        if (b->entity_in_row_reach != nullptr) return b->entity_in_row_reach(host->ctx, owner_id, tid);
        return false;
    };

    if (p.phase == 0) { // WAITING
        const int32_t next_t = attack_chain_pick(env, b, owner_id, inst.action_id, p);
        if (next_t != INVALID_ENTITY_ID) {
            attack_chain_begin(holder, env, b, inst, p, next_t);
            store_payload(inst, p);
            return;
        }
        if (tables.action_field_bool(inst.action_id, H_STOP_MOVEMENT_WHEN_AT_TARGET, false)
            && reaches_fn(ref_id) && host->raise_watched_tags != nullptr) {
            host->raise_watched_tags(host->ctx, owner_id, tables.entity_flags.no_move_allow_attract);
        }
        store_payload(inst, p);
        return;
    }

    if (ref_id == INVALID_ENTITY_ID) {
        attack_chain_next_link(holder, env, b, inst, p);
        store_payload(inst, p);
        return;
    }
    const bool ref_alive = (host->is_live_object == nullptr || host->is_live_object(host->ctx, ref_id))
                           && (host->entity_alive == nullptr || host->entity_alive(host->ctx, ref_id));
    if (ref_alive) {
        if (reaches_fn(ref_id)) {
            if (!list_contains_i32(p.reached, p.reached_count, ref_id)) {
                if (p.reached_count < PayloadAttackChain::MAX_REACHED) {
                    p.reached[p.reached_count++] = ref_id;
                }
                const int32_t reach_act = field_action_ref(tables, inst.action_id, H_ON_REACH_TARGET);
                if (reach_act != INVALID_ROW_INDEX) {
                    holder.schedule(env, reach_act, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
                }
                attack_chain_next_link(holder, env, b, inst, p);
            }
        }
        store_payload(inst, p);
        return;
    }
    if (!list_contains_i32(p.reached, p.reached_count, ref_id) && p.reached_count < PayloadAttackChain::MAX_REACHED) {
        p.reached[p.reached_count++] = ref_id;
    }
    const int32_t died_act = field_action_ref(tables, inst.action_id, H_ON_TARGET_DIED);
    if (died_act != INVALID_ROW_INDEX) {
        holder.schedule(env, died_act, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
    }
    attack_chain_next_link(holder, env, b, inst, p);
    store_payload(inst, p);
}

// ============================================================================
// [19] DashingAttackChain — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/unit/DashingAttackChainRun.java @ c82e2d0f
// ============================================================================

inline int32_t dashing_chain_pick(
    const ActionEnv& env, int32_t owner_id, int32_t action_id, const PayloadDashingChain& p) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const int32_t res_id = field_resolver_ref(tables, action_id, H_TARGET_RESOLVER);
    if (res_id == INVALID_ROW_INDEX || static_cast<size_t>(res_id) >= tables.target_resolvers.size()) {
        return INVALID_ENTITY_ID;
    }
    const TargetResolverRow& res = tables.target_resolvers[static_cast<size_t>(res_id)];
    ActionResolverCandidate pool[MAX_ENTITIES];
    const int32_t count = collect_resolver_b(env, tables, owner_id, res, pool, MAX_ENTITIES);
    if (count <= 0) return INVALID_ENTITY_ID;
    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    int32_t ranked[ATTACK_CHAIN_RANKED];
    const int32_t rn = resolve_ranked_indices(tables, ox, oy, pool, count, res.strategies, ATTACK_CHAIN_RANKED, ranked);
    const ActionBatchBHostOps* b = batch_b_ops(env);
    for (int32_t i = 0; i < rn; ++i) {
        const int32_t cid = pool[ranked[i]].entity_id;
        if (list_contains_i32(p.hit, p.hit_count, cid)) {
            continue;
        }
        if (b != nullptr && b->validate_target_take != nullptr
            && !b->validate_target_take(host->ctx, owner_id, cid)) {
            continue;
        }
        return cid;
    }
    return INVALID_ENTITY_ID;
}

inline void dashing_chain_launch(
    const ActionHostOps* host, const ActionBatchBHostOps* b, int32_t owner_id,
    PayloadDashingChain& p, int32_t target_id) noexcept {
    // Exact port of DashingAttackChainRun.java:151-157 (begin)
    if (host->entity_targeting_active != nullptr && !host->entity_targeting_active(host->ctx, owner_id)) {
        return;
    }
    p.phase = 1;
    if (p.hit_count < PayloadDashingChain::MAX_HIT && !list_contains_i32(p.hit, p.hit_count, target_id)) {
        p.hit[p.hit_count++] = target_id;
    }
    if (b != nullptr && b->dash_onto != nullptr) {
        b->dash_onto(host->ctx, owner_id, target_id);
    } else if (b != nullptr && b->set_reference != nullptr) {
        b->set_reference(host->ctx, owner_id, target_id, true, false, false, false);
    }
}

inline void dashing_chain_start(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    // Exact port of DashingAttackChainRun.java:72-78 (start)
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadDashingChain p{};
    const int32_t dash_cnt = tables.action_field_int(inst.action_id, H_DASH_COUNT, 0);
    if (dash_cnt <= 0) {
        inst.finish();
        store_payload(inst, p);
        return;
    }
    const int32_t first_t = dashing_chain_pick(env, owner_id, inst.action_id, p);
    if (first_t != INVALID_ENTITY_ID) {
        dashing_chain_launch(host, b, owner_id, p, first_t);
        p.was_dashing = 1;
    }
    store_payload(inst, p);
}

inline void dashing_chain_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    // Exact port of DashingAttackChainRun.java:80-108 & 164-183
    if (inst.is_finished()) return;
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadDashingChain p = load_payload<PayloadDashingChain>(inst);

    const int32_t st = host->entity_state ? host->entity_state(host->ctx, owner_id) : entity_state::STANDING;
    const bool is_dash = (st == entity_state::DASHING);
    if (p.phase == 0) {
        const int32_t next_t = dashing_chain_pick(env, owner_id, inst.action_id, p);
        if (next_t != INVALID_ENTITY_ID) {
            dashing_chain_launch(host, b, owner_id, p, next_t);
        }
        p.was_dashing = is_dash ? 1 : 0;
        store_payload(inst, p);
        return;
    }
    if (is_dash) {
        // A reference that died while the character dashes at it is counted as hit.
        const bool tgt_on = (host->entity_targeting_active == nullptr || host->entity_targeting_active(host->ctx, owner_id));
        if (tgt_on && b != nullptr && b->entity_reference_id != nullptr) {
            const int32_t ref_id = b->entity_reference_id(host->ctx, owner_id);
            if (ref_id != INVALID_ENTITY_ID
                && (host->is_live_object != nullptr && !host->is_live_object(host->ctx, ref_id))
                && p.hit_count < PayloadDashingChain::MAX_HIT
                && !list_contains_i32(p.hit, p.hit_count, ref_id)) {
                p.hit[p.hit_count++] = ref_id;
            }
        }
        p.was_dashing = 1;
        store_payload(inst, p);
        return;
    }
    if (p.was_dashing != 0) {
        p.was_dashing = 0;
        const bool tgt_on = (host->entity_targeting_active == nullptr || host->entity_targeting_active(host->ctx, owner_id));
        if (tgt_on) {
            if (b != nullptr && b->entity_reference_id != nullptr) {
                const int32_t ref_id = b->entity_reference_id(host->ctx, owner_id);
                if (ref_id != INVALID_ENTITY_ID
                    && p.hit_count < PayloadDashingChain::MAX_HIT
                    && !list_contains_i32(p.hit, p.hit_count, ref_id)) {
                    p.hit[p.hit_count++] = ref_id;
                }
            }
            ++p.links;
        }
        const int32_t dash_cnt = tables.action_field_int(inst.action_id, H_DASH_COUNT, 0);
        if (!tgt_on || p.links >= dash_cnt) {
            // ActionRows.java:3727: ResetTargetAfterDash defaults to true;
            // DashingAttackChainRun.java:174-182 clears via ReferenceSetter.setReference(..., null, ...)
            if (tables.action_field_bool(inst.action_id, H_RESET_TARGET_AFTER_DASH, true)) {
                if (b != nullptr && b->set_reference != nullptr) {
                    b->set_reference(host->ctx, owner_id, INVALID_ENTITY_ID, false, false, false, false);
                } else if (host->reset_target != nullptr) {
                    host->reset_target(host->ctx, owner_id);
                }
            }
            const int32_t fin_act = field_action_ref(tables, inst.action_id, H_ON_FINISHED_ACTION);
            if (fin_act != INVALID_ROW_INDEX) {
                holder.schedule(env, fin_act, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
            }
            inst.finish();
            store_payload(inst, p);
            return;
        }
        const int32_t next_t = dashing_chain_pick(env, owner_id, inst.action_id, p);
        if (next_t != INVALID_ENTITY_ID) {
            dashing_chain_launch(host, b, owner_id, p, next_t);
            p.was_dashing = 1;
        } else {
            if (tables.action_field_bool(inst.action_id, H_RESET_TARGET_AFTER_DASH, true)) {
                if (b != nullptr && b->set_reference != nullptr) {
                    b->set_reference(host->ctx, owner_id, INVALID_ENTITY_ID, false, false, false, false);
                } else if (host->reset_target != nullptr) {
                    host->reset_target(host->ctx, owner_id);
                }
            }
            const int32_t fin_act = field_action_ref(tables, inst.action_id, H_ON_FINISHED_ACTION);
            if (fin_act != INVALID_ROW_INDEX) {
                holder.schedule(env, fin_act, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
            }
            inst.finish();
        }
    }
    store_payload(inst, p);
}

// ============================================================================
// [20] HunterNetAttack — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/action/HunterNetAttack.java @ c82e2d0f
// ============================================================================

inline int32_t hunter_net_find(
    const ActionEnv& env, const ActionBatchBHostOps* b, int32_t owner_id, int32_t action_id) noexcept {
    // Exact port of HunterNetAttack.java:217-238 + CharacterEntity.java:5887-5893 (shapeQuery with range + ownerRadius)
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    const int32_t range = tables.action_field_int(action_id, H_RANGE, 2000);
    const int32_t owner_r = (b != nullptr && b->entity_radius != nullptr) ? b->entity_radius(host->ctx, owner_id) : 0;
    const int32_t flt = field_filter_ref(tables, action_id, H_TARGET_FILTER);
    int32_t found[MAX_ENTITIES];
    // CharacterEntity.java:5889 -> world.shapeQuery (building_aware=true, NOT centreQuery)
    const int32_t n = query_circle_safe(env, b, owner_id, ox, oy, wrap_add(range, owner_r), flt, false, found, MAX_ENTITIES);
    int32_t ordered[MAX_ENTITIES];
    int32_t dists[MAX_ENTITIES];
    int32_t ocount = 0;
    for (int32_t i = 0; i < n; ++i) {
        const int32_t cid = found[i];
        const int32_t cx = host->entity_x ? host->entity_x(host->ctx, cid) : 0;
        const int32_t cy = host->entity_y ? host->entity_y(host->ctx, cid) : 0;
        const int32_t d = fixed::squared_distance(cx, cy, ox, oy);
        int32_t at = 0;
        while (at < ocount && d >= dists[at]) {
            ++at;
        }
        for (int32_t j = ocount; j > at; --j) {
            ordered[j] = ordered[j - 1];
            dists[j] = dists[j - 1];
        }
        ordered[at] = cid;
        dists[at] = d;
        ++ocount;
    }
    for (int32_t i = 0; i < ocount; ++i) {
        const int32_t cid = ordered[i];
        if (b == nullptr || b->lock_held_by_other == nullptr || !b->lock_held_by_other(host->ctx, owner_id, cid, 0)) {
            return cid;
        }
    }
    return INVALID_ENTITY_ID;
}

inline bool hunter_net_shoot(
    ActionHolder& holder, const ActionEnv& env, const ActionBatchBHostOps* b,
    ActionInstance& inst, int32_t target_id) noexcept {
    // Exact port of HunterNetAttack.java:241-256
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const int32_t owner_id = holder.owner_entity_id;
    const int32_t proj_row = field_proj_ref(tables, inst.action_id, H_PROJECTILE);
    if (proj_row == INVALID_ROW_INDEX || b == nullptr || b->launch_projectile == nullptr) {
        return false;
    }
    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    const int32_t tx = host->entity_x ? host->entity_x(host->ctx, target_id) : ox;
    const int32_t ty = host->entity_y ? host->entity_y(host->ctx, target_id) : oy;
    const int32_t extra_r = tables.action_field_int(inst.action_id, H_PROJECTILE_START_EXTRA_RADIUS, 0);
    const int32_t owner_r = b->entity_radius ? b->entity_radius(host->ctx, owner_id) : 0;
    Vec2i dir{wrap_sub(tx, ox), wrap_sub(ty, oy)};
    fixed::normalize(dir, wrap_add(owner_r, extra_r));
    const int32_t start_z = tables.action_field_int(inst.action_id, H_PROJECTILE_START_Z, 1000);
    const int32_t net_id = b->launch_projectile(
        host->ctx, owner_id, proj_row, target_id, wrap_add(ox, dir.x), wrap_add(oy, dir.y), start_z, tx, ty, 0);
    if (net_id == INVALID_ENTITY_ID) {
        return false;
    }
    const int32_t on_shot = field_action_ref(tables, inst.action_id, H_ACTION_ON_SHOT);
    if (on_shot != INVALID_ROW_INDEX) {
        holder.schedule(env, on_shot, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
    }
    return true;
}

inline void hunter_net_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    // Exact port of HunterNetAttack.java:152-203 + ActionRows.java:2241-2253 + CharacterEntity.java:5841-5869
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadHunterNet p = load_payload<PayloadHunterNet>(inst);

    if (host->entity_tags != nullptr && host->entity_tags(host->ctx, owner_id).any(tables.entity_flags.no_attack)) {
        return;
    }
    const int32_t scaled = (host->entity_hit_speed_scale != nullptr)
                               ? host->entity_hit_speed_scale(host->ctx, owner_id, 100)
                               : 100;
    if (scaled < 1) {
        return;
    }
    const int32_t step = scaled >> 1;

    if (p.cast_ms >= 1) {
        p.cast_ms = std::max(0, wrap_sub(p.cast_ms, step));
        if (p.cast_ms > 0) {
            store_payload(inst, p);
            return;
        }
        if (p.target_id == INVALID_ENTITY_ID
            || (host->is_live_object != nullptr && !host->is_live_object(host->ctx, p.target_id))) {
            p.target_id = hunter_net_find(env, b, owner_id, inst.action_id);
            if (p.target_id == INVALID_ENTITY_ID) {
                store_payload(inst, p);
                return;
            }
        }
        if (hunter_net_shoot(holder, env, b, inst, p.target_id)) {
            p.cooldown_ms = tables.action_field_int(inst.action_id, H_COOLDOWN, 4000);
            p.target_id = INVALID_ENTITY_ID;
        }
        store_payload(inst, p);
        return;
    }

    if (p.cooldown_ms >= 1) {
        p.cooldown_ms = std::max(0, wrap_sub(p.cooldown_ms, step));
        if (p.cooldown_ms == 0) {
            const int32_t ready_act = field_action_ref(tables, inst.action_id, H_ACTION_ON_COOLDOWN_READY);
            if (ready_act != INVALID_ROW_INDEX) {
                holder.schedule(env, ready_act, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
            }
        }
        store_payload(inst, p);
        return;
    }

    const int32_t st = host->entity_state ? host->entity_state(host->ctx, owner_id) : entity_state::STANDING;
    const bool targeting_on = (host->entity_targeting_active == nullptr || host->entity_targeting_active(host->ctx, owner_id))
                              && st != entity_state::DEPLOYING
                              && st != entity_state::WAITING_TO_DEPLOY;
    if (targeting_on) {
        const int32_t forbid_in = tables.action_field_int(inst.action_id, H_FORBID_NET_IF_ATTACKED_IN, 200);
        const int32_t forbid_within = tables.action_field_int(inst.action_id, H_FORBID_NET_IF_ATTACK_WITHIN, 200);
        if (b != nullptr && b->entity_loaded_ms != nullptr) {
            if (b->entity_loaded_ms(host->ctx, owner_id) <= forbid_in) {
                store_payload(inst, p);
                return;
            }
        }
        const int32_t hit_speed = (b != nullptr && b->entity_hit_speed_ms != nullptr)
                                      ? b->entity_hit_speed_ms(host->ctx, owner_id)
                                      : 0;
        const int32_t atk_timer = (b != nullptr && b->entity_attack_timer_ms != nullptr)
                                      ? b->entity_attack_timer_ms(host->ctx, owner_id)
                                      : 0;
        const int32_t whole = hit_speed == 0 ? 0 : wrap_mul(fixed::div(atk_timer, hit_speed), hit_speed);
        if (wrap_add(hit_speed, wrap_sub(whole, atk_timer)) <= forbid_within) {
            store_payload(inst, p);
            return;
        }
    }

    const int32_t target = hunter_net_find(env, b, owner_id, inst.action_id);
    if (target == INVALID_ENTITY_ID) {
        store_payload(inst, p);
        return;
    }
    p.target_id = target;
    const int32_t cast_raw = tables.action_field_int(inst.action_id, H_TRAP_CAST_TIME, 0);
    p.cast_ms = cast_raw > 1 ? cast_raw : 1;
    store_payload(inst, p);
}

// ============================================================================
// [21] MusketeerSnipe — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/action/MusketeerSnipe.java @ c82e2d0f
// ============================================================================

inline bool musketeer_snipe_across(
    const ActionHostOps* host, const ActionBatchBHostOps* b,
    int32_t owner_id, int32_t held_id, int32_t cand_id, int32_t side_clip, int32_t locked_clip) noexcept {
    // MusketeerSnipe.java:305-309 @ c82e2d0f
    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t cx = host->entity_x ? host->entity_x(host->ctx, cand_id) : 0;
    const int32_t cr = (b != nullptr && b->entity_radius != nullptr) ? b->entity_radius(host->ctx, cand_id) : 0;
    const int32_t clip = (cand_id == held_id) ? locked_clip : side_clip;
    return java_abs(wrap_sub(cx, ox)) < wrap_add(clip, cr);
}

inline void musketeer_snipe_look(
    const ActionEnv& env, const ActionBatchBHostOps* b,
    int32_t owner_id, int32_t action_id, PayloadMusketeerSnipe& p) noexcept {
    // Exact port of MusketeerSnipe.java:277-299 @ c82e2d0f
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const int32_t side_clip = tables.action_field_int(action_id, H_SNIPE_SIDE_CLIP, 0);
    const int32_t locked_clip = tables.action_field_int(action_id, H_LOCKED_TARGET_SNIPE_SIDE_CLIP, side_clip);
    const int32_t max_r = tables.action_field_int(action_id, H_SNIPE_MAX_RANGE, 0);
    const int32_t min_r = tables.action_field_int(action_id, H_SNIPE_MIN_RANGE, 0);
    const int32_t flt = field_filter_ref(tables, action_id, H_SNIPE_TARGET_FILTER);
    const bool ignore_pend = tables.action_field_bool(action_id, H_IGNORE_PENDING_DMG_TARGETS, false);
    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    const int32_t owner_r = (b != nullptr && b->entity_radius != nullptr) ? b->entity_radius(host->ctx, owner_id) : 0;

    auto validates_fn = [&](int32_t id) noexcept -> bool {
        if (host->is_live_object != nullptr && !host->is_live_object(host->ctx, id)) return false;
        if (b != nullptr && b->entity_validates_target != nullptr) {
            return b->entity_validates_target(host->ctx, owner_id, id, ignore_pend);
        }
        return host->entity_alive == nullptr || host->entity_alive(host->ctx, id);
    };

    if (p.candidate_id != INVALID_ENTITY_ID
        && validates_fn(p.candidate_id)
        && musketeer_snipe_across(host, b, owner_id, p.held_id, p.candidate_id, side_clip, locked_clip)) {
        const int32_t reach = wrap_add(min_r, owner_r);
        const int32_t cx = host->entity_x ? host->entity_x(host->ctx, p.candidate_id) : 0;
        const int32_t cy = host->entity_y ? host->entity_y(host->ctx, p.candidate_id) : 0;
        if (fixed::squared_distance(cx, cy, ox, oy) > wrap_mul(reach, reach)) {
            return;
        }
    }
    p.candidate_id = INVALID_ENTITY_ID;
    int32_t found[MAX_ENTITIES];
    int32_t n = 0;
    if (b != nullptr && b->query_box != nullptr) {
        n = b->query_box(host->ctx, owner_id, locked_clip, max_r, min_r, flt, found, MAX_ENTITIES);
    } else {
        n = query_circle_safe(env, b, owner_id, ox, oy, max_r, flt, false, found, MAX_ENTITIES);
    }
    for (int32_t i = 0; i < n; ++i) {
        const int32_t cid = found[i];
        if (validates_fn(cid) && musketeer_snipe_across(host, b, owner_id, p.held_id, cid, side_clip, locked_clip)) {
            p.candidate_id = cid;
            return;
        }
    }
}

inline void musketeer_snipe_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    // Exact port of MusketeerSnipe.java:231-274 @ c82e2d0f
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadMusketeerSnipe p = load_payload<PayloadMusketeerSnipe>(inst);

    const int32_t st = host->entity_state ? host->entity_state(host->ctx, owner_id) : entity_state::STANDING;
    const bool targeting_on = (host->entity_targeting_active == nullptr || host->entity_targeting_active(host->ctx, owner_id))
                              && st != entity_state::DEPLOYING && st != entity_state::WAITING_TO_DEPLOY;
    if (!targeting_on) {
        p.held_id = INVALID_ENTITY_ID;
        if (host->set_attack_sequence_index != nullptr) {
            host->set_attack_sequence_index(host->ctx, owner_id, 0, true);
        }
        store_payload(inst, p);
        return;
    }
    if (p.rounds <= 0) {
        if (host->set_attack_sequence_index != nullptr) {
            host->set_attack_sequence_index(host->ctx, owner_id, 0, true);
        }
        inst.finish();
        store_payload(inst, p);
        return;
    }

    const bool was_locked = (p.locked != 0);
    p.locked = 0;
    bool taken = false;
    const bool lock_tag = host->entity_tags != nullptr
                          && host->entity_tags(host->ctx, owner_id).any(tables.entity_flags.lock_target);
    const bool ref_locked = b != nullptr && b->entity_reference_locked_by_buff != nullptr
                            && b->entity_reference_locked_by_buff(host->ctx, owner_id);
    const bool hits_stopped = host->entity_hit_speed_scale != nullptr
                              && host->entity_hit_speed_scale(host->ctx, owner_id, 100) == 0;

    if (!lock_tag && !ref_locked && !hits_stopped) {
        musketeer_snipe_look(env, b, owner_id, inst.action_id, p);
        if (was_locked && p.held_id != INVALID_ENTITY_ID && p.held_id == p.candidate_id) {
            if (b != nullptr && b->set_reference != nullptr) {
                b->set_reference(host->ctx, owner_id, p.held_id, false, false, false, false);
            }
            if (host->set_attack_sequence_index != nullptr) {
                host->set_attack_sequence_index(host->ctx, owner_id, 1, true);
            }
            taken = true;
            p.locked = 1;
        } else if (p.candidate_id != INVALID_ENTITY_ID) {
            const int32_t ref_id = (b != nullptr && b->entity_reference_id != nullptr)
                                       ? b->entity_reference_id(host->ctx, owner_id)
                                       : INVALID_ENTITY_ID;
            const bool in_reach = (ref_id != INVALID_ENTITY_ID && b != nullptr && b->entity_in_row_reach != nullptr)
                                      ? b->entity_in_row_reach(host->ctx, owner_id, ref_id)
                                      : false;
            if (ref_id == INVALID_ENTITY_ID || !in_reach) {
                const int32_t chosen = p.candidate_id;
                if (b != nullptr && b->set_reference != nullptr) {
                    b->set_reference(host->ctx, owner_id, chosen, false, false, false, false);
                }
                if (host->set_attack_sequence_index != nullptr) {
                    host->set_attack_sequence_index(host->ctx, owner_id, 1, true);
                }
                taken = true;
                p.locked = 1;
                p.held_id = chosen;
            }
        }
    }

    const int32_t cur_ref = (b != nullptr && b->entity_reference_id != nullptr)
                                ? b->entity_reference_id(host->ctx, owner_id)
                                : INVALID_ENTITY_ID;
    const bool lock_tag_now = host->entity_tags != nullptr
                              && host->entity_tags(host->ctx, owner_id).any(tables.entity_flags.lock_target);
    if (taken && (!lock_tag_now || cur_ref == p.held_id)) {
        store_payload(inst, p);
        return;
    }
    if (p.held_id != INVALID_ENTITY_ID) {
        if (b != nullptr && b->set_reference != nullptr) {
            b->set_reference(host->ctx, owner_id, INVALID_ENTITY_ID, false, false, false, true);
        }
    }
    p.held_id = INVALID_ENTITY_ID;
    if (host->set_attack_sequence_index != nullptr) {
        host->set_attack_sequence_index(host->ctx, owner_id, 0, true);
    }
    store_payload(inst, p);
}

// ============================================================================
// [22] TargetIndicatorAttack — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/action/TargetIndicatorAttack.java @ c82e2d0f
// ============================================================================

inline void target_indicator_end_attacks(
    const ActionHostOps* host, const ActionBatchBHostOps* b, PayloadTargetIndicator& p) noexcept {
    for (int32_t i = 0; i < p.atk_count; ++i) {
        if (p.signals[i] != INVALID_ENTITY_ID && b != nullptr && b->end_area_effect != nullptr) {
            b->end_area_effect(host->ctx, p.signals[i], false);
        }
    }
    p.atk_count = 0;
}

inline void target_indicator_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    // Ported line-for-line from crforge TargetIndicatorAttack.java:252-420 @ c82e2d0f
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadTargetIndicator p = load_payload<PayloadTargetIndicator>(inst);

    const int32_t rate = host->entity_hit_speed_scale
                             ? host->entity_hit_speed_scale(host->ctx, owner_id, TICK_MS)
                             : TICK_MS;
    const TagMask stop_tags = action_field_tag_mask(tables, inst.action_id, H_STOP_INDICATION_TAGS);
    if (!stop_tags.empty()) {
        inst.clear_tags(stop_tags);
    }

    const int32_t owner_st = host->entity_state ? host->entity_state(host->ctx, owner_id) : 0;
    const bool active = (host->entity_targeting_active == nullptr || host->entity_targeting_active(host->ctx, owner_id))
                        && owner_st != entity_state::DEPLOYING && owner_st != entity_state::WAITING_TO_DEPLOY;
    if (active) {
        p.load_ms = wrap_add(p.load_ms, rate);
    }
    const bool no_atk = host->entity_tags != nullptr
                        && host->entity_tags(host->ctx, owner_id).any(tables.entity_flags.no_attack);
    if (no_atk || !active) {
        if (!stop_tags.empty()) {
            inst.add_tags(stop_tags);
        }
        target_indicator_end_attacks(host, b, p);
        if (p.cooldown_ms >= 0) {
            p.cooldown_ms = 0;
        }
        store_payload(inst, p);
        return;
    }

    const int32_t load_time = tables.action_field_int(inst.action_id, H_LOAD_TIME, 0);
    if (p.load_ms <= load_time) {
        store_payload(inst, p);
        return;
    }

    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    const int32_t owner_r = (b != nullptr && b->entity_radius != nullptr) ? b->entity_radius(host->ctx, owner_id) : 0;

    bool cached = false;
    int32_t cached_target = INVALID_ENTITY_ID;
    auto find_target = [&]() noexcept -> int32_t {
        if (cached) return cached_target;
        cached = true;
        const int32_t range = tables.action_field_int(inst.action_id, H_RANGE, 0);
        const int32_t min_r = tables.action_field_int(inst.action_id, H_MINIMUM_RANGE, 0);
        const int32_t outer = wrap_add(range, owner_r);
        const int32_t inner = wrap_add(min_r, owner_r);
        const int32_t flt = field_filter_ref(tables, inst.action_id, H_TARGET_FILTER);
        int32_t found[MAX_ENTITIES];
        // CharacterEntity.java:5618 -> world.shapeQuery(unit, outer, filter) (building_aware=true, NOT centreQuery)
        const int32_t n = query_circle_safe(env, b, owner_id, ox, oy, outer, flt, false, found, MAX_ENTITIES);
        int32_t best = INVALID_ENTITY_ID;
        int32_t best_dist = INT32_MAX_VAL;
        for (int32_t i = 0; i < n; ++i) {
            const int32_t cid = found[i];
            const int32_t cx = host->entity_x ? host->entity_x(host->ctx, cid) : 0;
            const int32_t cy = host->entity_y ? host->entity_y(host->ctx, cid) : 0;
            if (inner >= 1) {
                const int32_t cr = (b != nullptr && b->entity_radius != nullptr) ? b->entity_radius(host->ctx, cid) : 0;
                const int32_t near_r = wrap_add(cr, inner);
                const int32_t near_sq = wrap_mul(near_r, near_r);
                const int32_t sq = fixed::squared_distance(ox, oy, cx, cy);
                if (sq < near_sq) continue;
            }
            const int32_t prio = (b != nullptr && b->entity_const_priority != nullptr)
                                     ? b->entity_const_priority(host->ctx, cid)
                                     : 0;
            int32_t d = wrap_sub(fixed::squared_distance(cx, cy, ox, oy), prio);
            if (d < 0) d = 0;
            if (d < best_dist) {
                best = cid;
                best_dist = d;
            }
        }
        cached_target = best;
        return best;
    };

    const int32_t atk_cd = tables.action_field_int(inst.action_id, H_ATTACK_COOLDOWN, 0);
    if (p.atk_count == 0 && (p.cooldown_ms < 0 || p.cooldown_ms >= atk_cd)) {
        if (find_target() != INVALID_ENTITY_ID && p.atk_count < PayloadTargetIndicator::MAX_ATK) {
            const int32_t slot = p.atk_count++;
            p.times_ms[slot] = 0;
            p.signals[slot] = INVALID_ENTITY_ID;
            p.projectiles[slot] = INVALID_ENTITY_ID;
        } else {
            p.cooldown_ms = -1;
        }
    }

    const int32_t atk_delay = tables.action_field_int(inst.action_id, H_ATTACK_DELAY, 0);
    const int32_t proj_row = field_proj_ref(tables, inst.action_id, H_PROJECTILE);
    const int32_t look_off = tables.action_field_int(inst.action_id, H_PROJ_OFFSET_LOOK_DIR, 0);
    const int32_t start_z = tables.action_field_int(inst.action_id, H_PROJECTILE_START_Z, 0);
    const int32_t on_shoot = field_action_ref(tables, inst.action_id, H_ON_PROJECTILE_SHOOT_ACTION);
    const int32_t aoe_row = field_aoe_ref(tables, inst.action_id, H_TARGET_AOE);
    const int32_t start_ind = field_action_ref(tables, inst.action_id, H_TARGET_START_INDICATION_ACTION);

    int32_t finished[PayloadTargetIndicator::MAX_ATK];
    int32_t fin_count = 0;

    for (int32_t i = 0; i < p.atk_count; ++i) {
        const int32_t sig = p.signals[i];
        const int32_t proj = p.projectiles[i];
        const bool sig_live = sig != INVALID_ENTITY_ID
                              && (host->is_live_object == nullptr || host->is_live_object(host->ctx, sig));
        const bool proj_gone = proj == INVALID_ENTITY_ID
                               || (host->is_live_object != nullptr && !host->is_live_object(host->ctx, proj));
        if (!sig_live) {
            const int32_t found_id = find_target();
            if (found_id == INVALID_ENTITY_ID) {
                finished[fin_count++] = i;
                continue;
            }
            const int32_t bx = host->entity_x ? host->entity_x(host->ctx, found_id) : ox;
            const int32_t by = host->entity_y ? host->entity_y(host->ctx, found_id) : oy;
            int32_t made = INVALID_ENTITY_ID;
            if (aoe_row != INVALID_ROW_INDEX && b != nullptr && b->create_area_effect != nullptr) {
                const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
                const int32_t lvl = host->entity_packed_level ? host->entity_packed_level(host->ctx, owner_id) : 0;
                made = b->create_area_effect(host->ctx, owner_id, aoe_row, bx, by, side, lvl, owner_id, INVALID_ENTITY_ID);
            }
            if (start_ind != INVALID_ROW_INDEX) {
                holder.schedule(env, start_ind, ACTION_OWN_DELAY, false, made, INVALID_CONTEXT_ID);
            }
            p.signals[i] = made;
            continue;
        }
        if (!proj_gone) {
            continue;
        }
        const int32_t t = p.times_ms[i];
        if (t < atk_delay) {
            continue;
        }
        if (t >= wrap_add(atk_delay, TICK_MS)) {
            finished[fin_count++] = i;
            continue;
        }
        Vec2i look{
            (b != nullptr && b->entity_dir_x != nullptr) ? b->entity_dir_x(host->ctx, owner_id) : 0,
            (b != nullptr && b->entity_dir_y != nullptr) ? b->entity_dir_y(host->ctx, owner_id) : 0
        };
        fixed::normalize(look, look_off);
        const int32_t sx = wrap_add(look.x, ox);
        const int32_t sy = wrap_add(look.y, oy);
        const int32_t ax = host->entity_x ? host->entity_x(host->ctx, sig) : ox;
        const int32_t ay = host->entity_y ? host->entity_y(host->ctx, sig) : oy;
        int32_t launched = INVALID_ENTITY_ID;
        if (proj_row != INVALID_ROW_INDEX && b != nullptr && b->launch_projectile != nullptr) {
            launched = b->launch_projectile(
                host->ctx, owner_id, proj_row, INVALID_ENTITY_ID,
                sx, sy, start_z, ax, ay, 0);
        }
        p.projectiles[i] = launched;
        p.cooldown_ms = 0;
        if (!stop_tags.empty()) {
            inst.add_tags(stop_tags);
        }
        if (on_shoot != INVALID_ROW_INDEX) {
            holder.schedule(env, on_shoot, ACTION_OWN_DELAY, false, launched, INVALID_CONTEXT_ID);
        }
    }

    for (int32_t k = fin_count - 1; k >= 0; --k) {
        const int32_t idx = finished[k];
        const int32_t sig = p.signals[idx];
        if (sig != INVALID_ENTITY_ID
            && (host->is_live_object == nullptr || host->is_live_object(host->ctx, sig))
            && b != nullptr && b->end_area_effect != nullptr) {
            b->end_area_effect(host->ctx, sig, false);
        }
        for (int32_t j = idx; j + 1 < p.atk_count; ++j) {
            p.times_ms[j] = p.times_ms[j + 1];
            p.signals[j] = p.signals[j + 1];
            p.projectiles[j] = p.projectiles[j + 1];
        }
        --p.atk_count;
    }

    for (int32_t i = 0; i < p.atk_count; ++i) {
        p.times_ms[i] = wrap_add(p.times_ms[i], rate);
    }
    if (p.cooldown_ms >= 0) {
        p.cooldown_ms = wrap_add(p.cooldown_ms, rate);
    }

    store_payload(inst, p);
}

// ============================================================================
// [23] SetIndicatorOnTarget — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/action/SetIndicatorOnTarget.java @ c82e2d0f
// ============================================================================

inline void set_indicator_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadSetIndicator p = load_payload<PayloadSetIndicator>(inst);

    // Ported line-for-line from crforge SetIndicatorOnTarget.java:256-305 @ c82e2d0f
    const int32_t previous = p.target_id;
    p.pinned = 0;
    if (inst.context_id != INVALID_CONTEXT_ID
        && tables.find_action_field(inst.action_id, H_PINNED_ACTIVE_EXPR) != nullptr) {
        const int32_t pinned_now = eval_field_expr_b(env, tables, owner_id, inst.action_id, H_PINNED_ACTIVE_EXPR, inst.context_id, 0);
        if (pinned_now != 0) {
            p.pinned = 1;
            p.pinned_x = eval_field_expr_b(env, tables, owner_id, inst.action_id, H_PINNED_POS_X_EXPR, inst.context_id, 0);
            p.pinned_y = eval_field_expr_b(env, tables, owner_id, inst.action_id, H_PINNED_POS_Y_EXPR, inst.context_id, 0);
        }
    }

    const bool pause_cd = tables.action_field_bool(inst.action_id, H_PAUSE_IF_IN_COOLDOWN, false);
    bool paused = false;
    if (pause_cd && b != nullptr) {
        const bool pending = b->entity_ability_pending != nullptr && b->entity_ability_pending(host->ctx, owner_id);
        const int32_t ab_cd = b->entity_ability_cooldown_ms != nullptr ? b->entity_ability_cooldown_ms(host->ctx, owner_id) : 0;
        const int32_t st = host->entity_state ? host->entity_state(host->ctx, owner_id) : entity_state::STANDING;
        const int32_t warn = b->entity_ability_warning_countdown != nullptr ? b->entity_ability_warning_countdown(host->ctx, owner_id) : 0;
        paused = !pending && ab_cd >= 1 && !(st == entity_state::CASTING && warn >= 1);
    }

    const int32_t delay_next = tables.action_field_int(inst.action_id, H_DELAY_BEFORE_SEARCH_NEXT, 0);
    // Only search when we have NO target, are not pinned, are not paused, and delay has elapsed!
    if (p.target_id == INVALID_ENTITY_ID
        && p.pinned == 0
        && !paused
        && (p.counter_ms == -1 || p.counter_ms >= delay_next)) {
        const int32_t res_id = field_resolver_ref(tables, inst.action_id, H_TARGET_RESOLVER);
        if (res_id != INVALID_ROW_INDEX && static_cast<size_t>(res_id) < tables.target_resolvers.size()) {
            const TargetResolverRow& res = tables.target_resolvers[static_cast<size_t>(res_id)];
            ActionResolverCandidate pool[MAX_ENTITIES];
            const int32_t count = collect_resolver_b(env, tables, owner_id, res, pool, MAX_ENTITIES);
            if (count > 0) {
                const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
                const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
                const int32_t pi = resolve_pick_index(tables, ox, oy, pool, count, res.strategies);
                if (pi >= 0 && pi < count) {
                    p.target_id = pool[pi].entity_id;
                }
            }
        }
    }

    const TagMask tags_with = action_field_tag_mask(tables, inst.action_id, H_TAGS_WITH_TARGET);
    const TagMask tags_without = action_field_tag_mask(tables, inst.action_id, H_TAGS_WITHOUT_TARGET);
    if (p.target_id == INVALID_ENTITY_ID) {
        if (!tags_without.empty()) inst.add_tags(tags_without);
        if (!tags_with.empty()) inst.clear_tags(tags_with);
        p.counter_ms = wrap_add(p.counter_ms, TICK_MS);
        store_payload(inst, p);
        return;
    }

    if (!tags_with.empty()) inst.add_tags(tags_with);
    if (!tags_without.empty()) inst.clear_tags(tags_without);
    if (p.target_id != previous) {
        const int32_t pick_act = field_action_ref(tables, inst.action_id, H_ON_PICK_NEW_TARGET_ACTION);
        p.counter_ms = 0;
        store_payload(inst, p);
        if (pick_act != INVALID_ROW_INDEX) {
            holder.schedule(env, pick_act, ACTION_OWN_DELAY, false, p.target_id, INVALID_CONTEXT_ID);
            // Reload in case the scheduled action dropped the target via objectLeft
            PayloadSetIndicator p2 = load_payload<PayloadSetIndicator>(inst);
            if (p2.target_id == INVALID_ENTITY_ID) {
                p2.counter_ms = wrap_add(p2.counter_ms, TICK_MS);
                store_payload(inst, p2);
            }
        }
        return;
    }
    store_payload(inst, p);
}

// ============================================================================
// [24] MegaMinionHeroAbility — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/action/MegaMinionHeroAbility.java @ c82e2d0f
// ============================================================================

inline void mega_minion_write_window(
    const ActionEnv& env, const GameTables& tables, int32_t action_id, int32_t context_id,
    bool active, int32_t ox, int32_t oy) noexcept {
    if (env.host == nullptr || env.host->context_pool == nullptr) return;
    ActionContext* ctx = env.host->context_pool->get(context_id);
    if (ctx == nullptr) return;
    int32_t k_act = action_field_context_key(tables, action_id, H_WARP_WINDOW_ACTIVE_KEY);
    if (k_act == ACTION_NO_KEY) k_act = static_cast<int32_t>(fnv1a_32("WarpWindowActive"));
    int32_t k_x = action_field_context_key(tables, action_id, H_WARP_WINDOW_ORIGIN_X_KEY);
    if (k_x == ACTION_NO_KEY) k_x = static_cast<int32_t>(fnv1a_32("WarpWindowOriginX"));
    int32_t k_y = action_field_context_key(tables, action_id, H_WARP_WINDOW_ORIGIN_Y_KEY);
    if (k_y == ACTION_NO_KEY) k_y = static_cast<int32_t>(fnv1a_32("WarpWindowOriginY"));
    ctx->write(false, k_act, active ? 1 : 0);
    if (active) {
        ctx->write(false, k_x, ox);
        ctx->write(false, k_y, oy);
    }
}

inline const ActionInstance* holder_listed_singleton(
    const ActionHolder& holder, const ActionEnv& env, const GameTables& tables, int32_t action_id) noexcept {
    if (action_id == INVALID_ROW_INDEX || env.host == nullptr || env.host->storage_pool == nullptr) return nullptr;
    const ActionStoragePool& sp = *env.host->storage_pool;
    for (int32_t i = 0; i < holder.running_count; ++i) {
        const ActionInstance& r = holder.running_at(sp, i);
        if (r.action_id == action_id
            && r.action_id >= 0 && static_cast<size_t>(r.action_id) < tables.actions.size()
            && tables.actions[static_cast<size_t>(r.action_id)].singleton) {
            return &r;
        }
    }
    return nullptr;
}

inline void launch_flying_warp_internal(
    ActionHolder& holder, const ActionEnv& env, int32_t warp_action_id,
    int32_t target_id, int32_t dest_x, int32_t dest_y, int32_t context_id) noexcept {
    const ActionHostOps* host = env.host;
    if (host == nullptr || host->tables == nullptr || warp_action_id == INVALID_ROW_INDEX) return;
    const GameTables& tables = *host->tables;
    if (warp_action_id < 0 || static_cast<size_t>(warp_action_id) >= tables.actions.size()) return;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    ActionInstance wi{};
    wi.action_id = warp_action_id;
    wi.class_type = ACT_WARP_CHARACTER;
    wi.context_id = context_id;
    wi.instigator_id = target_id;
    wi.sub_state = 1; // 1 = flying WarpRun
    wi.tags = tables.actions[static_cast<size_t>(warp_action_id)].game_tags_to_set;
    PayloadWarpFlight pf{};
    pf.target_id = target_id;
    const int32_t base_x = (target_id != INVALID_ENTITY_ID && host->entity_x != nullptr)
                               ? host->entity_x(host->ctx, target_id) : dest_x;
    const int32_t base_y = (target_id != INVALID_ENTITY_ID && host->entity_y != nullptr)
                               ? host->entity_y(host->ctx, target_id) : dest_y;
    const int32_t off_x = tables.action_field_int(warp_action_id, H_OFFSET_X, 0);
    const int32_t off_y = tables.action_field_int(warp_action_id, H_OFFSET_Y, 0);
    const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
    pf.dest_x = wrap_add(base_x, off_x);
    pf.dest_y = wrap_add(base_y, side == 0 ? off_y : wrap_neg(off_y));
    pf.speed = 0;
    store_payload(wi, pf);
    if (tables.action_field_bool(warp_action_id, H_RESET_PENDING_DAMAGE_AT_WARP, true)
        && b != nullptr && b->reset_pending_damage_at_warp != nullptr) {
        b->reset_pending_damage_at_warp(host->ctx, owner_id);
    }
    if (host->context_pool != nullptr && context_id != INVALID_CONTEXT_ID) {
        host->context_pool->retain(context_id);
    }
    holder.list(env, wi);
}

inline void mega_minion_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadMegaMinion p = load_payload<PayloadMegaMinion>(inst);

    const int32_t mark_act = field_action_ref(tables, inst.action_id, H_ACTION_TO_GET_TARGET_FROM);
    const ActionInstance* mark = holder_listed_singleton(holder, env, tables, mark_act);
    if (mark == nullptr || mark->class_type != ACT_SET_INDICATOR_ON_TARGET) {
        inst.finish();
        store_payload(inst, p);
        return;
    }

    // Write warp window before state moves: a step sees the state the last left.
    mega_minion_write_window(env, tables, inst.action_id, inst.context_id, p.state != 0, p.origin_x, p.origin_y);

    const int32_t exec_act = field_action_ref(tables, inst.action_id, H_ACTION_TO_EXECUTE);
    const int32_t ret_warp_act = field_action_ref(tables, inst.action_id, H_RETURN_WARP_ACTION);
    const bool req_lock = tables.action_field_bool(inst.action_id, H_RETURN_REQUIRES_LOCK, tables.is_client_17());
    const bool delay_move = tables.action_field_bool(inst.action_id, H_DELAY_RETURN_IF_MOVE_DISABLED, tables.is_client_17());
    const int32_t now_tick = host->battle_tick ? host->battle_tick(host->ctx) : 0;

    if (p.state == 0) { // IDLE
        const PayloadSetIndicator pi = load_payload<PayloadSetIndicator>(*mark);
        if (pi.target_id != INVALID_ENTITY_ID) {
            p.target_id = pi.target_id;
        } else if (p.target_id != INVALID_ENTITY_ID
                   && host->is_live_object != nullptr && !host->is_live_object(host->ctx, p.target_id)) {
            p.target_id = INVALID_ENTITY_ID;
        }
        if (p.target_id != INVALID_ENTITY_ID) {
            p.target_x = host->entity_x ? host->entity_x(host->ctx, p.target_id) : p.target_x;
            p.target_y = host->entity_y ? host->entity_y(host->ctx, p.target_id) : p.target_y;
        }
        if (host->entity_state != nullptr && host->entity_state(host->ctx, owner_id) == entity_state::DEPLOYING) {
            const int32_t deploy_act = (p.target_id == INVALID_ENTITY_ID)
                ? field_action_ref(tables, inst.action_id, H_NO_TARGET_ON_DEPLOY_ACTION)
                : field_action_ref(tables, inst.action_id, H_HAS_TARGET_ON_DEPLOY_ACTION);
            if (deploy_act != INVALID_ROW_INDEX) {
                holder.schedule(env, deploy_act, ACTION_OWN_DELAY, false, owner_id, inst.context_id);
            }
        }
        if (p.warp_requested != 0) {
            p.origin_x = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
            p.origin_y = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
            launch_flying_warp_internal(holder, env, exec_act, p.target_id, p.target_x, p.target_y, INVALID_CONTEXT_ID);
            p.warp_requested = 0;
            if (tables.action_field_bool(inst.action_id, H_RETURN_TO_ORIGIN, false)
                && ret_warp_act != INVALID_ROW_INDEX) {
                p.state = 1; // FLYING
            }
        }
        store_payload(inst, p);
        return;
    }

    if (p.state == 1) { // FLYING
        if (holder_listed_singleton(holder, env, tables, exec_act) == nullptr) {
            p.state = 2; // WAITING
            p.wait_tick = now_tick;
        }
        store_payload(inst, p);
        return;
    }

    if (p.state == 2) { // WAITING
        const bool target_live = p.target_id != INVALID_ENTITY_ID
                                 && (host->is_live_object == nullptr || host->is_live_object(host->ctx, p.target_id));
        const bool ret_on_death = tables.action_field_bool(inst.action_id, H_RETURN_ON_TARGET_DEATH, false);
        const int32_t ret_delay = tables.action_field_int(inst.action_id, H_RETURN_DELAY, 0);
        bool due = false;
        if (ret_on_death && !target_live) {
            due = true;
        } else if (ret_delay < 1) {
            due = !ret_on_death;
        } else {
            due = wrap_mul(wrap_sub(now_tick, p.wait_tick), TICK_MS) >= ret_delay;
        }
        if (due) {
            bool ready = true;
            // Exact port of MegaMinionHeroAbility.java:269 -> CharacterEntity.java:5172-5182
            if (delay_move && b != nullptr) {
                const bool move_ok = (b->entity_mega_minion_movement_allowed != nullptr)
                    ? b->entity_mega_minion_movement_allowed(host->ctx, owner_id)
                    : (b->entity_movement_on == nullptr || b->entity_movement_on(host->ctx, owner_id));
                if (!move_ok) {
                    ready = false;
                }
            }
            if (ready && req_lock && b != nullptr && b->lock_claim != nullptr
                && !b->lock_claim(host->ctx, owner_id, owner_id, 0)) {
                if (b->lock_request != nullptr) {
                    b->lock_request(host->ctx, owner_id, owner_id, 0, 1000, 0, 100);
                }
                ready = false;
            }
            if (ready) {
                launch_flying_warp_internal(
                    holder, env, ret_warp_act, INVALID_ENTITY_ID, p.origin_x, p.origin_y, INVALID_CONTEXT_ID);
                p.state = 3; // RETURNING
            }
        }
        store_payload(inst, p);
        return;
    }

    // state == 3 (RETURNING)
    if (holder_listed_singleton(holder, env, tables, ret_warp_act) == nullptr) {
        p.state = 0;
    } else if (req_lock && b != nullptr && b->lock_request != nullptr) {
        b->lock_request(host->ctx, owner_id, owner_id, 0, 1000, 0, 100);
    }
    store_payload(inst, p);
}

// ============================================================================
// [25] Blowdart Evo (Controller + Damage + DartSelect) — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/unit/Blowdart{Controller,Damage,DartSelect}Run.java @ c82e2d0f
// ============================================================================

inline int32_t blowdart_ctrl_duration_for_owner(
    const GameTables& tables, const ActionHostOps* host, const ActionBatchBHostOps* b,
    int32_t action_id, int32_t owner_id) noexcept {
    // BlowdartControllerRun.java:118-123 & BlowdartDamageRun.java:83-88
    const bool is_ct = b != nullptr && b->entity_is_crown_tower != nullptr
                       && b->entity_is_crown_tower(host->ctx, owner_id);
    const int32_t ct_dur = tables.action_field_int(action_id, H_CROWN_TOWER_DURATION, -1);
    if (is_ct && ct_dur != -1) {
        return ct_dur;
    }
    return tables.action_field_int(action_id, H_DURATION, 0);
}

inline int32_t blowdart_ctrl_aoe_at(const GameTables& tables, int32_t action_id, int32_t index) noexcept {
    const ActionField* f = tables.find_action_field(action_id, H_AEO_LIST);
    if (f == nullptr || f->val_b <= 0 || index < 0) return INVALID_ROW_INDEX;
    const int32_t idx = index >= f->val_b ? f->val_b - 1 : index;
    if (f->type == AFT_AOE_REF) return f->val_a;
    if (f->type == AFT_STRING_LIST) {
        return resolve_aoe_id(tables, tables.str(tables.ids_ptr(Slice{f->val_a, f->val_b})[idx]));
    }
    return INVALID_ROW_INDEX;
}

inline void blowdart_ctrl_drop(
    ActionHolder& holder, const ActionEnv& env, const ActionBatchBHostOps* b,
    const ActionInstance& inst, PayloadBlowdartCtrl& p) noexcept {
    // Ported line-for-line from crforge BlowdartControllerRun.java:243-262 @ c82e2d0f
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const int32_t owner_id = holder.owner_entity_id;
    const int32_t idx = (p.maxed != 0 ? 1 : 0) + p.stack - 1;
    const int32_t aoe_row = blowdart_ctrl_aoe_at(tables, inst.action_id, idx);
    if (aoe_row == INVALID_ROW_INDEX || b == nullptr || b->create_area_effect == nullptr) {
        return;
    }
    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    const int32_t aoe_eid = b->create_area_effect(
        host->ctx, owner_id, aoe_row, ox, oy, p.side, p.packed_level, INVALID_ENTITY_ID, INVALID_ENTITY_ID);
    if (aoe_eid == INVALID_ENTITY_ID) return;

    // List a Copy on the spawned AoE so BlowdartDamage can read level_index/side/thrower
    if (host->holder_of != nullptr) {
        if (ActionHolder* ah = host->holder_of(host->ctx, aoe_eid)) {
            ActionInstance copy{};
            copy.action_id = inst.action_id;
            copy.class_type = ACT_BLOWDART_GOBLIN_EVO_CONTROLLER;
            copy.context_id = INVALID_CONTEXT_ID;
            copy.instigator_id = p.thrower;
            PayloadBlowdartCtrl cp = p;
            cp.flags_bits |= PayloadBlowdartCtrl::FLAG_IS_COPY;
            cp.area_count = 1;
            cp.areas[0] = aoe_eid;
            store_payload(copy, cp);
            ah->list(env, copy);
        }
    }
    if (p.area_count < PayloadBlowdartCtrl::MAX_AREAS) {
        p.areas[p.area_count++] = aoe_eid;
    }
}

inline void blowdart_ctrl_stack_step(
    const ActionHostOps* host, const GameTables& tables, int32_t action_id, PayloadBlowdartCtrl& p) noexcept {
    // Ported line-for-line from crforge BlowdartControllerRun.java:161-182 @ c82e2d0f
    if (p.maxed != 0) return;
    const int32_t max_stacks = tables.action_field_int(action_id, H_MAX_STACKS, 1);
    const ActionField* cf = tables.find_action_field(action_id, H_STACK_AMOUNT_CHECKS);
    if (cf == nullptr || cf->type != AFT_INT_LIST || p.stack < 0 || p.stack >= cf->val_b) return;
    const int32_t* checks = tables.ints_ptr(Slice{cf->val_a, cf->val_b});
    if (p.darts < checks[p.stack]) {
        return;
    }
    ++p.stack;
    if ((p.flags_bits & PayloadBlowdartCtrl::FLAG_THROWER_GONE) == 0
        && p.thrower != INVALID_ENTITY_ID
        && host->is_live_object != nullptr && host->is_live_object(host->ctx, p.thrower)
        && host->entity_packed_level != nullptr) {
        p.packed_level = host->entity_packed_level(host->ctx, p.thrower);
    }
    if (p.stack >= max_stacks) {
        --p.stack;
        p.maxed = 1;
    }
}

inline void blowdart_ctrl_start(
    ActionHolder& holder, const ActionEnv& env, ActionInstance& inst, int32_t instigator_id) noexcept {
    // Ported line-for-line from crforge BlowdartControllerRun.java:81-115 @ c82e2d0f
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    PayloadBlowdartCtrl p{};
    const bool from_proj = (b != nullptr && b->entity_is_projectile != nullptr
                            && instigator_id != INVALID_ENTITY_ID
                            && b->entity_is_projectile(host->ctx, instigator_id));
    const int32_t cause_eid = instigator_id != INVALID_ENTITY_ID ? instigator_id : holder.owner_entity_id;
    p.left_ms = blowdart_ctrl_duration_for_owner(tables, host, b, inst.action_id, holder.owner_entity_id);
    p.thrower = cause_eid;
    p.packed_level = host->entity_packed_level ? host->entity_packed_level(host->ctx, cause_eid) : 0;
    p.side = (host->entity_side ? host->entity_side(host->ctx, cause_eid) : 0) & 1;
    p.darts = 1;
    p.stack = 0;
    p.maxed = 0;
    p.timer = 0;
    p.flags_bits = 0;
    blowdart_ctrl_stack_step(host, tables, inst.action_id, p);
    p.level_index = (p.maxed != 0 ? 1 : 0) + p.stack - 1;
    if (from_proj) {
        p.flags_bits |= PayloadBlowdartCtrl::FLAG_ACTIVE | PayloadBlowdartCtrl::FLAG_COUNTS_HITS;
        if (b->entity_projectile_owner_id != nullptr) {
            const int32_t po = b->entity_projectile_owner_id(host->ctx, instigator_id);
            if (po != INVALID_ENTITY_ID) p.thrower = po;
        }
        blowdart_ctrl_drop(holder, env, b, inst, p);
    }
    store_payload(inst, p);
}

inline void blowdart_ctrl_retrigger(
    ActionHolder& holder, const ActionEnv& env, ActionInstance& inst, int32_t instigator_id) noexcept {
    // Ported line-for-line from crforge BlowdartControllerRun.java:190-207 @ c82e2d0f
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    PayloadBlowdartCtrl p = load_payload<PayloadBlowdartCtrl>(inst);
    if ((p.flags_bits & PayloadBlowdartCtrl::FLAG_IS_COPY) != 0) return;
    const bool from_proj = (b != nullptr && b->entity_is_projectile != nullptr
                            && instigator_id != INVALID_ENTITY_ID
                            && b->entity_is_projectile(host->ctx, instigator_id));
    if (from_proj) {
        if ((p.flags_bits & PayloadBlowdartCtrl::FLAG_COUNTS_HITS) != 0) {
            ++p.darts;
        }
        if ((p.flags_bits & PayloadBlowdartCtrl::FLAG_ACTIVE) == 0) {
            p.flags_bits |= PayloadBlowdartCtrl::FLAG_ACTIVE;
            blowdart_ctrl_drop(holder, env, b, inst, p);
        }
    }
    if (p.left_ms <= 0) {
        blowdart_ctrl_drop(holder, env, b, inst, p);
    }
    p.left_ms = blowdart_ctrl_duration_for_owner(tables, host, b, inst.action_id, holder.owner_entity_id);
    blowdart_ctrl_stack_step(host, tables, inst.action_id, p);
    p.level_index = (p.maxed != 0 ? 1 : 0) + p.stack - 1;
    store_payload(inst, p);
}

inline void blowdart_ctrl_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    // Ported line-for-line from crforge BlowdartControllerRun.java:210-228 @ c82e2d0f
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    PayloadBlowdartCtrl p = load_payload<PayloadBlowdartCtrl>(inst);
    if ((p.flags_bits & PayloadBlowdartCtrl::FLAG_IS_COPY) != 0) {
        return;
    }
    if ((p.flags_bits & PayloadBlowdartCtrl::FLAG_ACTIVE) == 0) {
        return;
    }
    p.left_ms = wrap_sub(p.left_ms, TICK_MS);
    if (p.left_ms <= 0) {
        if (p.area_count == 0) {
            inst.finish();
        }
        p.timer = 0;
        store_payload(inst, p);
        return;
    }
    p.timer = wrap_add(p.timer, TICK_MS);
    const int32_t spawn_iv = tables.action_field_int(inst.action_id, H_SPAWN_INTERVAL, 0);
    if (spawn_iv > 0 && wrap_sub(p.timer, spawn_iv) >= 0) {
        p.timer = wrap_sub(p.timer, spawn_iv);
        blowdart_ctrl_drop(holder, env, b, inst, p);
    }
    store_payload(inst, p);
}

inline bool blowdart_dmg_find_copy(
    const ActionEnv& env, int32_t aoe_id, int32_t ctrl_action_id, PayloadBlowdartCtrl& out_copy) noexcept {
    // Ported line-for-line from crforge BlowdartDamageRun.java:91-101 @ c82e2d0f
    const ActionHostOps* host = env.host;
    if (host == nullptr || host->holder_of == nullptr || host->storage_pool == nullptr || aoe_id == INVALID_ENTITY_ID) return false;
    const ActionHolder* ah = host->holder_of(host->ctx, aoe_id);
    if (ah == nullptr) return false;
    const ActionStoragePool& sp = *host->storage_pool;
    for (int32_t i = 0; i < ah->running_count; ++i) {
        const ActionInstance& r = ah->running_at(sp, i);
        if (r.class_type == ACT_BLOWDART_GOBLIN_EVO_CONTROLLER
            && (ctrl_action_id == INVALID_ROW_INDEX || r.action_id == ctrl_action_id)) {
            PayloadBlowdartCtrl cp = load_payload<PayloadBlowdartCtrl>(r);
            if ((cp.flags_bits & PayloadBlowdartCtrl::FLAG_IS_COPY) != 0
                && (cp.area_count == 0 || cp.areas[0] == aoe_id)) {
                out_copy = cp;
                return true;
            }
        }
    }
    return false;
}

inline int32_t blowdart_dmg_compute(
    const GameTables& tables, const ActionHostOps* host, const ActionBatchBHostOps* b,
    int32_t owner_id, int32_t action_id, int32_t area_id, const PayloadBlowdartCtrl& copy) noexcept {
    // Ported line-for-line from crforge BlowdartDamageRun.java:110-124 @ c82e2d0f
    const ActionField* dl = tables.find_action_field(action_id, H_DAMAGE_LIST);
    if (dl == nullptr || dl->type != AFT_INT_LIST || dl->val_b <= 0) return 0;
    const int32_t idx = copy.level_index < 0 ? 0 : (copy.level_index >= dl->val_b ? dl->val_b - 1 : copy.level_index);
    const int32_t base = tables.ints_ptr(Slice{dl->val_a, dl->val_b})[idx];
    const int32_t area_lvl = (host->entity_packed_level != nullptr && area_id != INVALID_ENTITY_ID)
                                 ? host->entity_packed_level(host->ctx, area_id)
                                 : copy.packed_level;
    const int32_t rar = (b != nullptr && b->entity_rarity_id != nullptr && area_id != INVALID_ENTITY_ID)
                            ? b->entity_rarity_id(host->ctx, area_id)
                            : RARITY_COMMON;
    int32_t dmg = scale_card_damage(tables, base, area_lvl, rar);
    if (b != nullptr && b->entity_is_crown_tower != nullptr && b->entity_is_crown_tower(host->ctx, owner_id)) {
        const int32_t mul = tables.action_field_int(action_id, H_CROWN_DMG_DMG_MUL, 0);
        if (mul >= 1) {
            dmg = fixed::div(wrap_mul(dmg, mul), 100);
        }
    }
    return dmg;
}

inline void blowdart_dmg_start(
    ActionHolder& holder, const ActionEnv& env, ActionInstance& inst, int32_t instigator_id) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    PayloadBlowdartDmg p{};
    int32_t ctrl_act = field_action_ref(tables, inst.action_id, H_ACTION_TO_GET_DATA_FROM);
    if (ctrl_act == INVALID_ROW_INDEX) {
        ctrl_act = field_action_ref(tables, inst.action_id, H_ACTION_TO_TAKE_DATA_FROM);
    }
    PayloadBlowdartCtrl copy{};
    p.left_ms = blowdart_ctrl_duration_for_owner(tables, host, b, inst.action_id, holder.owner_entity_id);
    p.side = -1;
    if (blowdart_dmg_find_copy(env, instigator_id, ctrl_act, copy)) {
        const int32_t cand = blowdart_dmg_compute(tables, host, b, holder.owner_entity_id, inst.action_id, instigator_id, copy);
        if (cand > p.amount) {
            p.amount = cand;
            p.side = host->entity_side ? host->entity_side(host->ctx, instigator_id) : copy.side;
        }
        p.thrower = copy.thrower;
    } else {
        p.side = host->entity_side ? host->entity_side(host->ctx, instigator_id) : 0;
        p.thrower = instigator_id;
    }
    p.clock_ms = 0;
    store_payload(inst, p);
}

inline void blowdart_dmg_retrigger(
    ActionHolder& holder, const ActionEnv& env, ActionInstance& inst, int32_t instigator_id) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    PayloadBlowdartDmg p = load_payload<PayloadBlowdartDmg>(inst);
    p.left_ms = blowdart_ctrl_duration_for_owner(tables, host, b, inst.action_id, holder.owner_entity_id);
    int32_t ctrl_act = field_action_ref(tables, inst.action_id, H_ACTION_TO_GET_DATA_FROM);
    if (ctrl_act == INVALID_ROW_INDEX) {
        ctrl_act = field_action_ref(tables, inst.action_id, H_ACTION_TO_TAKE_DATA_FROM);
    }
    PayloadBlowdartCtrl copy{};
    if (blowdart_dmg_find_copy(env, instigator_id, ctrl_act, copy)) {
        const int32_t cand = blowdart_dmg_compute(tables, host, b, holder.owner_entity_id, inst.action_id, instigator_id, copy);
        if (cand > p.amount) {
            p.amount = cand;
            p.side = host->entity_side ? host->entity_side(host->ctx, instigator_id) : copy.side;
        }
    }
    store_payload(inst, p);
}

inline void blowdart_dmg_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    // Ported line-for-line from crforge BlowdartDamageRun.java:143-154 @ c82e2d0f
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadBlowdartDmg p = load_payload<PayloadBlowdartDmg>(inst);

    const int32_t hit_speed = tables.action_field_int(inst.action_id, H_HIT_SPEED, 1000);
    p.clock_ms = wrap_add(p.clock_ms, TICK_MS);
    p.left_ms = wrap_sub(p.left_ms, TICK_MS);
    if (hit_speed > 0 && (p.clock_ms % hit_speed) == 0
        && (host->entity_hit_points == nullptr || host->entity_hit_points(host->ctx, owner_id) != nullptr)) {
        if (b != nullptr && b->queue_raw_damage != nullptr) {
            b->queue_raw_damage(host->ctx, INVALID_ENTITY_ID, owner_id, p.amount, 0, 0, p.side, true, false);
        }
    }
    if (p.left_ms <= 0) {
        inst.finish();
    }
    store_payload(inst, p);
}

// ============================================================================
// [26] CannonBarrage — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/unit/CannonBarrageRun.java @ c82e2d0f
// ============================================================================

inline void cannon_barrage_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;

    const ActionField* af = tables.find_action_field(inst.action_id, H_BOMB_AREA_EFFECT_OBJECTS);
    const ActionField* vf = tables.find_action_field(inst.action_id, H_BOMB_VERTICAL_OFFSETS);
    const ActionField* ahf = tables.find_action_field(inst.action_id, H_BOMB_ABSOLUTE_HORIZ_OFFSETS);
    const ActionField* rhf = tables.find_action_field(inst.action_id, H_BOMB_HORIZ_OFFSETS);

    if (af != nullptr && b != nullptr && b->create_area_effect != nullptr) {
        const int32_t count = af->type == AFT_STRING_LIST ? af->val_b : (af->type == AFT_AOE_REF ? 1 : 0);
        const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
        const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
        const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
        const int32_t lvl = host->entity_packed_level ? host->entity_packed_level(host->ctx, owner_id) : 0;
        const int32_t* verts = (vf != nullptr && vf->type == AFT_INT_LIST) ? tables.ints_ptr(Slice{vf->val_a, vf->val_b}) : nullptr;
        const int32_t vert_n = (vf != nullptr && vf->type == AFT_INT_LIST) ? vf->val_b : 0;
        const int32_t* abs_h = (ahf != nullptr && ahf->type == AFT_INT_LIST) ? tables.ints_ptr(Slice{ahf->val_a, ahf->val_b}) : nullptr;
        const int32_t abs_n = (ahf != nullptr && ahf->type == AFT_INT_LIST) ? ahf->val_b : 0;
        const int32_t* rel_h = (rhf != nullptr && rhf->type == AFT_INT_LIST) ? tables.ints_ptr(Slice{rhf->val_a, rhf->val_b}) : nullptr;
        const int32_t rel_n = (rhf != nullptr && rhf->type == AFT_INT_LIST) ? rhf->val_b : 0;

        for (int32_t i = 0; i < count; ++i) {
            const int32_t aoe_row = af->type == AFT_STRING_LIST
                                        ? resolve_aoe_id(tables, tables.str(tables.ids_ptr(Slice{af->val_a, af->val_b})[i]))
                                        : af->val_a;
            if (aoe_row == INVALID_ROW_INDEX) continue;
            const int32_t v = (verts != nullptr && i < vert_n) ? verts[i] : 0;
            int32_t bx = ox;
            if (abs_h != nullptr && i < abs_n) {
                bx = wrap_mul(abs_h[i], 500);
            } else if (rel_h != nullptr && i < rel_n) {
                bx = wrap_add(ox, wrap_mul(rel_h[i], 500));
            }
            const int32_t by = wrap_add(oy, (side & 1) != 0 ? wrap_mul(-v, 500) : wrap_mul(v, 500));
            b->create_area_effect(host->ctx, owner_id, aoe_row, bx, by, side, lvl, owner_id, INVALID_ENTITY_ID);
        }
    }
    inst.finish();
}

// ============================================================================
// [27] GhostEvo & GhostEvoSpawnSummon — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/action/GhostEvo.java @ c82e2d0f
// ============================================================================

inline void ghost_evo_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadGhostEvo p = load_payload<PayloadGhostEvo>(inst);

    if (p.countdown_ms > 0) {
        p.countdown_ms = wrap_sub(p.countdown_ms, TICK_MS);
        if (p.countdown_ms == 0) {
            const int32_t dmg_aoe = field_aoe_ref(tables, inst.action_id, H_DAMAGE_AEO);
            if (dmg_aoe != INVALID_ROW_INDEX && b != nullptr && b->create_area_effect != nullptr) {
                const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
                const int32_t lvl = host->entity_packed_level ? host->entity_packed_level(host->ctx, owner_id) : 0;
                b->create_area_effect(host->ctx, owner_id, dmg_aoe, p.point_x, p.point_y, side, lvl, owner_id, INVALID_ENTITY_ID);
            }
        }
    }
    const bool inv = (b != nullptr && b->entity_invisible != nullptr && b->entity_invisible(host->ctx, owner_id))
                     || (host->entity_tags != nullptr && host->entity_tags(host->ctx, owner_id).any(tag_mask_by_name(tables, "INVISIBLE")));
    p.latch = inv ? 1 : 0;
    store_payload(inst, p);
}

inline void ghost_evo_attack_ended(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadGhostEvo p = load_payload<PayloadGhostEvo>(inst);

    if (p.latch == 0) return;
    p.latch = 0;

    const bool tgt_active = (host->entity_targeting_active == nullptr || host->entity_targeting_active(host->ctx, owner_id));
    const int32_t ref_id = (tgt_active && b != nullptr && b->entity_reference_id != nullptr)
                               ? b->entity_reference_id(host->ctx, owner_id)
                               : INVALID_ENTITY_ID;
    const int32_t gx = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t gy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    const int32_t px = (ref_id != INVALID_ENTITY_ID && host->entity_x != nullptr) ? host->entity_x(host->ctx, ref_id) : gx;
    const int32_t py = (ref_id != INVALID_ENTITY_ID && host->entity_y != nullptr) ? host->entity_y(host->ctx, ref_id) : gy;
    p.ref_id = ref_id;
    p.point_x = px;
    p.point_y = py;

    const int32_t dmg_delay = tables.action_field_int(inst.action_id, H_DAMAGE_AEO_SPAWN_DELAY, 0);
    if (dmg_delay <= 0) {
        const int32_t dmg_aoe = field_aoe_ref(tables, inst.action_id, H_DAMAGE_AEO);
        if (dmg_aoe != INVALID_ROW_INDEX && b != nullptr && b->create_area_effect != nullptr) {
            const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
            const int32_t lvl = host->entity_packed_level ? host->entity_packed_level(host->ctx, owner_id) : 0;
            b->create_area_effect(host->ctx, owner_id, dmg_aoe, px, py, side, lvl, owner_id, INVALID_ENTITY_ID);
        }
        p.countdown_ms = 0;
    } else {
        p.countdown_ms = dmg_delay;
    }

    // Exact crforge GhostEvo.java summon positions: dx = px - gx, dy = gy - py
    const int32_t summon_dist = tables.action_field_int(inst.action_id, H_SUMMON_DISTANCE, 0);
    const int32_t dx = wrap_sub(px, gx);
    const int32_t dy = wrap_sub(gy, py);
    const int32_t dist = fixed::isqrt(wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy)));
    const int32_t a = fixed::div_or_zero(wrap_mul(dy, summon_dist), dist);
    const int32_t bb = fixed::div_or_zero(wrap_mul(dx, summon_dist), dist);

    const int32_t left_aoe = field_aoe_ref(tables, inst.action_id, H_LEFT_SUMMON_AREA_TYPE);
    const int32_t right_aoe = field_aoe_ref(tables, inst.action_id, H_RIGHT_SUMMON_AREA_TYPE);
    const int32_t sum_act = field_action_ref(tables, inst.action_id, H_SUMMON_ACTION_DATA);
    int32_t left_unit = sum_act != INVALID_ROW_INDEX ? field_unit_ref(tables, sum_act, H_LEFT_SUMMON_TYPE) : INVALID_ROW_INDEX;
    if (left_unit == INVALID_ROW_INDEX) left_unit = field_unit_ref(tables, inst.action_id, H_LEFT_SUMMON_TYPE);
    int32_t right_unit = sum_act != INVALID_ROW_INDEX ? field_unit_ref(tables, sum_act, H_RIGHT_SUMMON_TYPE) : INVALID_ROW_INDEX;
    if (right_unit == INVALID_ROW_INDEX) right_unit = field_unit_ref(tables, inst.action_id, H_RIGHT_SUMMON_TYPE);
    const int32_t sum_delay = tables.action_field_int(inst.action_id, H_SUMMON_SPAWN_DELAY, 0);
    const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
    const int32_t lvl = host->entity_packed_level ? host->entity_packed_level(host->ctx, owner_id) : 0;

    auto spawn_side = [&](int32_t aoe_row, int32_t unit_row, int32_t sx, int32_t sy) noexcept {
        if (aoe_row == INVALID_ROW_INDEX || b == nullptr || b->create_area_effect == nullptr) return;
        const int32_t aid = b->create_area_effect(host->ctx, owner_id, aoe_row, sx, sy, side, lvl, owner_id, INVALID_ENTITY_ID);
        if (aid != INVALID_ENTITY_ID && sum_act != INVALID_ROW_INDEX && host->holder_of != nullptr) {
            if (ActionHolder* ah = host->holder_of(host->ctx, aid)) {
                ActionInstance si{};
                si.action_id = sum_act;
                si.class_type = ACT_GHOST_EVO_SPAWN_SUMMON;
                si.context_id = INVALID_CONTEXT_ID;
                si.instigator_id = owner_id;
                PayloadGhostSummon ps{};
                ps.unit_id = unit_row;
                ps.ref_id = ref_id;
                ps.point_x = px;
                ps.point_y = py;
                ps.countdown_ms = sum_delay;
                store_payload(si, ps);
                if (host->on_starting != nullptr) {
                    host->on_starting(host->ctx, aid, sum_act, 0, false);
                }
                ah->list(env, si);
            }
        }
    };

    spawn_side(left_aoe, left_unit, wrap_sub(px, a), wrap_sub(py, bb));
    spawn_side(right_aoe, right_unit, wrap_add(px, a), wrap_add(py, bb));
    store_payload(inst, p);
}

inline void ghost_summon_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    // Ported line-for-line from crforge GhostEvo.java:313-320 @ c82e2d0f
    const ActionHostOps* host = env.host;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    PayloadGhostSummon p = load_payload<PayloadGhostSummon>(inst);
    p.countdown_ms = wrap_sub(p.countdown_ms, TICK_MS);
    if (p.countdown_ms > 0) {
        store_payload(inst, p);
        return;
    }
    if (p.unit_id != INVALID_ROW_INDEX && b != nullptr && b->spawn_character != nullptr) {
        const int32_t area_id = holder.owner_entity_id;
        const int32_t ax = host->entity_x ? host->entity_x(host->ctx, area_id) : p.point_x;
        const int32_t ay = host->entity_y ? host->entity_y(host->ctx, area_id) : p.point_y;
        // CharacterSpawns.java:1628: pass target point (p.point_x, p.point_y) for child.faceToward(x, y)
        b->spawn_character(host->ctx, area_id, p.unit_id, ax, ay, p.ref_id, p.point_x, p.point_y, true, false);
    }
    inst.finish();
    store_payload(inst, p);
}

// ============================================================================
// [28] GoblinHutLifeState — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/action/GoblinHutLifeState.java @ c82e2d0f
// ============================================================================

inline int32_t goblin_hut_reach(const ActionHostOps* host, const ActionBatchBHostOps* b, int32_t owner_id) noexcept {
    const int32_t r = (b != nullptr && b->entity_radius != nullptr) ? b->entity_radius(host->ctx, owner_id) : 0;
    const int32_t rng = (b != nullptr && b->entity_attack_range != nullptr) ? b->entity_attack_range(host->ctx, owner_id) : 0;
    return wrap_add(r, rng);
}

inline bool goblin_hut_valid(const ActionHostOps* host, const ActionBatchBHostOps* b, int32_t owner_id, int32_t target_id) noexcept {
    // Exact port of CharacterEntity.java:4863-4872 (goblinHutLife().valid(id): ReferenceValidator.sharedValidate)
    if (b != nullptr && b->entity_shared_validates_target != nullptr) {
        return b->entity_shared_validates_target(host->ctx, owner_id, target_id);
    }
    if (b != nullptr && b->entity_validates_target != nullptr) {
        return b->entity_validates_target(host->ctx, owner_id, target_id, false);
    }
    return true;
}

inline int32_t goblin_hut_find(
    const ActionEnv& env, const ActionBatchBHostOps* b, int32_t owner_id, int32_t action_id) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    const int32_t reach = goblin_hut_reach(host, b, owner_id);
    int32_t flt = field_filter_ref(tables, action_id, H_OBJECT_FILTER);
    if (flt == INVALID_ROW_INDEX) flt = field_filter_ref(tables, action_id, H_TARGET_FILTER);
    int32_t found[MAX_ENTITIES];
    // CharacterEntity.java:4836 -> world.shapeQuery(unit, reach, filter) (building_aware=true, NOT centreQuery)
    const int32_t n = query_circle_safe(env, b, owner_id, ox, oy, reach, flt, false, found, MAX_ENTITIES);
    int32_t best = INVALID_ENTITY_ID;
    int32_t best_sq = INT32_MAX_VAL;
    for (int32_t i = 0; i < n; ++i) {
        const int32_t cid = found[i];
        if (!goblin_hut_valid(host, b, owner_id, cid)) continue;
        const int32_t cx = host->entity_x ? host->entity_x(host->ctx, cid) : 0;
        const int32_t cy = host->entity_y ? host->entity_y(host->ctx, cid) : 0;
        const int32_t dx = wrap_sub(ox, cx);
        const int32_t dy = wrap_sub(oy, cy);
        const int32_t sq = wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy));
        if (sq < best_sq) {
            best = cid;
            best_sq = sq;
        }
    }
    return best;
}

inline bool goblin_hut_keep(
    const ActionHostOps* host, const ActionBatchBHostOps* b,
    int32_t owner_id, int32_t target_id) noexcept {
    if (target_id == INVALID_ENTITY_ID) return false;
    if (host->is_live_object != nullptr && !host->is_live_object(host->ctx, target_id)) return false;
    const int32_t reach = wrap_add(
        (b != nullptr && b->entity_radius != nullptr) ? b->entity_radius(host->ctx, target_id) : 0,
        goblin_hut_reach(host, b, owner_id));
    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    const int32_t tx = host->entity_x ? host->entity_x(host->ctx, target_id) : 0;
    const int32_t ty = host->entity_y ? host->entity_y(host->ctx, target_id) : 0;
    const int32_t sq = fixed::guarded_sum_of_squares(wrap_sub(tx, ox), wrap_sub(ty, oy));
    if (sq > wrap_mul(reach, reach)) return false;
    return goblin_hut_valid(host, b, owner_id, target_id);
}

inline void goblin_hut_spawn(
    ActionHolder& holder, const ActionEnv& env, const ActionBatchBHostOps* b,
    ActionInstance& inst, PayloadGoblinHut& p, int32_t target_id) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const int32_t owner_id = holder.owner_entity_id;
    const int32_t unit_row = field_unit_ref(tables, inst.action_id, H_SPAWN_DATA);
    const int32_t n = tables.action_field_int(inst.action_id, H_SPAWN_NUMBER, 1);
    const int32_t offset = tables.action_field_int(inst.action_id, H_SPAWN_OFFSET, 0);
    const int32_t single_ang = tables.action_field_int(inst.action_id, H_SINGLE_DEPLOY_OFFSET_ANGLE, 0);
    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    const int32_t tx = host->entity_x ? host->entity_x(host->ctx, target_id) : ox;
    const int32_t ty = host->entity_y ? host->entity_y(host->ctx, target_id) : oy;
    const int32_t tile_w = host->arena_tile_width ? host->arena_tile_width(host->ctx) : 18;
    const int32_t max_x = wrap_sub(wrap_mul(tile_w, 500), 250);

    if (unit_row != INVALID_ROW_INDEX && b != nullptr && b->spawn_character != nullptr) {
        for (int32_t i = 0; i < n; ++i) {
            Vec2i v{wrap_sub(tx, ox), wrap_sub(ty, oy)};
            fixed::normalize(v, offset);
            if (n >= 2) {
                const int32_t ang = wrap_sub(45, fixed::div(wrap_mul(i, 90), n - 1));
                fixed::rotate1024(v, ang);
            } else {
                fixed::rotate1024(v, 0);
                const int32_t h = fixed::angle_of_vector(v.x, v.y);
                int32_t ang = (h < 91 || h >= 271) ? -single_ang : single_ang;
                if ((p.count & 1) != 0) ang = -ang;
                fixed::rotate1024(v, ang);
            }
            int32_t sx = wrap_add(ox, v.x);
            int32_t sy = wrap_add(oy, v.y);
            if (b->clamp_arena != nullptr) {
                b->clamp_arena(host->ctx, sx, sy, &sx, &sy);
            } else {
                if (sx < 250) sx = 250;
                else if (sx > max_x) sx = max_x;
            }
            if (b->relocate_off_water != nullptr) {
                b->relocate_off_water(host->ctx, sx, sy, &sx, &sy);
            }
            b->spawn_character(host->ctx, owner_id, unit_row, sx, sy, INVALID_ENTITY_ID, 0, 0, true, false);
            ++p.count;
        }
    }
    const int32_t on_spawn = field_action_ref(tables, inst.action_id, H_ON_SPAWN_ACTION);
    if (on_spawn != INVALID_ROW_INDEX) {
        holder.schedule(env, on_spawn, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
    }
}

inline void goblin_hut_start(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadGoblinHut p{};
    p.target_id = INVALID_ENTITY_ID;
    p.timer_ms = 0;
    p.lost = 0;
    p.count = 0;
    const int32_t t = goblin_hut_find(env, b, owner_id, inst.action_id);
    if (t != INVALID_ENTITY_ID) {
        p.target_id = t;
        const int32_t start_sp = field_action_ref(tables, inst.action_id, H_ON_START_SPAWNING_ACTION);
        if (start_sp != INVALID_ROW_INDEX) {
            holder.schedule(env, start_sp, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
        }
        goblin_hut_spawn(holder, env, b, inst, p, t);
    } else {
        const int32_t start_w = field_action_ref(tables, inst.action_id, H_ON_START_WAITING_ACTION);
        if (start_w != INVALID_ROW_INDEX) {
            holder.schedule(env, start_w, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
        }
    }
    store_payload(inst, p);
}

inline void goblin_hut_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadGoblinHut p = load_payload<PayloadGoblinHut>(inst);

    if (host->entity_targeting_active != nullptr && !host->entity_targeting_active(host->ctx, owner_id)) {
        p.target_id = INVALID_ENTITY_ID;
        p.lost = 1;
        store_payload(inst, p);
        return;
    }
    if (p.target_id == INVALID_ENTITY_ID && p.lost == 0) {
        const int32_t found = goblin_hut_find(env, b, owner_id, inst.action_id);
        if (found != INVALID_ENTITY_ID) {
            p.target_id = found;
            const int32_t start_sp = field_action_ref(tables, inst.action_id, H_ON_START_SPAWNING_ACTION);
            if (start_sp != INVALID_ROW_INDEX) {
                holder.schedule(env, start_sp, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
            }
            goblin_hut_spawn(holder, env, b, inst, p, found);
        }
        store_payload(inst, p);
        return;
    }
    const int32_t rate = host->entity_spawn_rate ? host->entity_spawn_rate(host->ctx, owner_id) : 100;
    const int32_t step = fixed::div(wrap_mul(TICK_MS, rate), 100);
    const int32_t interval = tables.action_field_int(inst.action_id, H_SPAWN_INTERVAL, 0);
    p.timer_ms = wrap_add(p.timer_ms, step);
    if (p.lost != 0) {
        const int32_t found = goblin_hut_find(env, b, owner_id, inst.action_id);
        if (found != INVALID_ENTITY_ID) {
            p.lost = 0;
            p.target_id = found;
        } else if (p.timer_ms >= interval) {
            const int32_t start_w = field_action_ref(tables, inst.action_id, H_ON_START_WAITING_ACTION);
            if (start_w != INVALID_ROW_INDEX) {
                holder.schedule(env, start_w, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
            }
            p.lost = 0;
            p.timer_ms = 0;
            p.target_id = INVALID_ENTITY_ID;
            store_payload(inst, p);
            return;
        }
    } else if (!goblin_hut_keep(host, b, owner_id, p.target_id)) {
        p.target_id = INVALID_ENTITY_ID;
        p.lost = 1;
        store_payload(inst, p);
        return;
    }
    if (p.timer_ms >= interval) {
        goblin_hut_spawn(holder, env, b, inst, p, p.target_id);
        p.timer_ms = wrap_sub(p.timer_ms, interval);
    }
    store_payload(inst, p);
}

// ============================================================================
// [29] GoblinsteinAbility — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/unit/GoblinsteinRun.java @ c82e2d0f
// ============================================================================

inline void segment_nearest_point(
    int32_t ax, int32_t ay, int32_t bx, int32_t by, int32_t px, int32_t py,
    int32_t& out_x, int32_t& out_y) noexcept {
    const int32_t dx = wrap_sub(bx, ax);
    const int32_t dy = wrap_sub(by, ay);
    const int32_t len_sq = wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy));
    if (len_sq == 0) {
        out_x = ax;
        out_y = ay;
        return;
    }
    const int32_t dot = wrap_add(wrap_mul(wrap_sub(px, ax), dx), wrap_mul(wrap_sub(py, ay), dy));
    const uint64_t ulen = static_cast<uint32_t>(len_sq);
    const int64_t s = static_cast<int64_t>(dot) * 1000 / static_cast<int64_t>(ulen);
    if (s < 0) {
        out_x = ax;
        out_y = ay;
        return;
    }
    if (s > 1000) {
        out_x = bx;
        out_y = by;
        return;
    }
    out_x = wrap_add(static_cast<int32_t>(s * dx / 1000), ax);
    out_y = wrap_add(static_cast<int32_t>(s * dy / 1000), ay);
}

inline void goblinstein_damage_pass(
    const ActionEnv& env, const ActionBatchBHostOps* b,
    int32_t owner_id, int32_t follow_id, const ActionInstance& inst, PayloadGoblinstein& p,
    int32_t hit_iv, int32_t act_iv) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    if (b == nullptr || b->query_segment == nullptr || p.connected_id == INVALID_ENTITY_ID) return;

    const int32_t ax = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t ay = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    const int32_t bx = host->entity_x ? host->entity_x(host->ctx, p.connected_id) : ax;
    const int32_t by = host->entity_y ? host->entity_y(host->ctx, p.connected_id) : ay;
    const int32_t width = tables.action_field_int(inst.action_id, H_TETHER_WIDTH, 0);
    const int32_t flt = field_filter_ref(tables, inst.action_id, H_TETHER_DAMAGE_TARGETS);

    int32_t found[MAX_ENTITIES];
    const int32_t n = b->query_segment(host->ctx, owner_id, ax, ay, bx, by, width, flt, found, MAX_ENTITIES);

    // GoblinsteinRun.java:200-213: on client 17 scaled at followed doctor's level & rarity
    const bool scale_by_followed = b->tether_scaled_by_followed != nullptr && b->tether_scaled_by_followed(host->ctx);
    const int32_t scale_eid = (scale_by_followed && follow_id != INVALID_ENTITY_ID) ? follow_id : owner_id;
    const int32_t lvl = host->entity_packed_level ? host->entity_packed_level(host->ctx, scale_eid) : 0;
    const int32_t rar = b->entity_rarity_id ? b->entity_rarity_id(host->ctx, scale_eid) : RARITY_CHAMPION;
    const int32_t base_dmg = tables.action_field_int(inst.action_id, H_TETHER_DAMAGE, 0);
    const int32_t raw_ct = tables.action_field_int(inst.action_id, H_TETHER_CROWN_TOWER_DAMAGE, 0);
    const int32_t base_ct = (raw_ct != 0) ? raw_ct : base_dmg;
    const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
    const int32_t hit_act = field_action_ref(tables, inst.action_id, H_TETHER_HIT_ACTION);

    for (int32_t i = 0; i < n; ++i) {
        const int32_t tid = found[i];
        // GoblinsteinRun.java:242: skip untouchable or units without hit points
        if (b->entity_untouchable != nullptr && b->entity_untouchable(host->ctx, tid, true)) continue;
        if (host->entity_hit_points != nullptr && host->entity_hit_points(host->ctx, tid) == nullptr) continue;
        const bool is_ct = b->entity_is_crown_tower != nullptr && b->entity_is_crown_tower(host->ctx, tid);
        const int32_t dmg = scale_card_damage(tables, is_ct ? base_ct : base_dmg, lvl, rar);
        if (dmg >= 1 && b->queue_raw_damage != nullptr) {
            const int32_t ox = host->entity_x ? host->entity_x(host->ctx, tid) : 0;
            const int32_t oy = host->entity_y ? host->entity_y(host->ctx, tid) : 0;
            int32_t nx = 0, ny = 0;
            segment_nearest_point(ax, ay, bx, by, ox, oy, nx, ny);
            // Exact crforge quirk preserved (GoblinsteinRun.java:251): dir = (nx - ox, ny - ox), lift_hidden=true
            b->queue_raw_damage(host->ctx, owner_id, tid, dmg, wrap_sub(nx, ox), wrap_sub(ny, ox), side, false, true);
        }
        if (hit_act != INVALID_ROW_INDEX && host->holder_of != nullptr) {
            if (act_iv != hit_iv) {
                if (list_contains_i32(p.actioned, p.actioned_count, tid)) continue;
                if (p.actioned_count < PayloadGoblinstein::MAX_ACTIONED) {
                    p.actioned[p.actioned_count++] = tid;
                }
            }
            if (ActionHolder* th = host->holder_of(host->ctx, tid)) {
                th->schedule(env, hit_act, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
            }
        }
    }
}

inline void goblinstein_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    // Ported line-for-line from GoblinsteinRun.java:122-191 @ c82e2d0f
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    const int32_t follow_id = (b != nullptr && b->entity_follow_id != nullptr)
        ? b->entity_follow_id(host->ctx, owner_id)
        : INVALID_ENTITY_ID;
    PayloadGoblinstein p = load_payload<PayloadGoblinstein>(inst);

    if (p.state == 0) { // CONNECTING
        if (p.connected_id == INVALID_ENTITY_ID && b != nullptr && b->entity_chain_peer_id != nullptr) {
            p.connected_id = b->entity_chain_peer_id(host->ctx, owner_id);
        }
        p.state = 1; // WAITING (unconditional on step 1: GoblinsteinRun.java:129)
        store_payload(inst, p);
        return;
    }

    if (p.state == 1) { // WAITING
        if (follow_id != INVALID_ENTITY_ID && host->entity_state != nullptr
            && host->entity_state(host->ctx, follow_id) == entity_state::CASTING) {
            p.hit_timer_ms = -1;
            p.action_timer_ms = -1;
            p.state = 2; // CASTING
        }
        store_payload(inst, p);
        return;
    }

    if (p.state == 2) { // CASTING
        bool still_casting = (follow_id != INVALID_ENTITY_ID && host->entity_state != nullptr
                              && host->entity_state(host->ctx, follow_id) == entity_state::CASTING);
        if (!still_casting) {
            p.remaining_ms = tables.action_field_int(inst.action_id, H_TETHER_DURATION, 0);
            p.state = 3; // TETHERING
        }
        store_payload(inst, p);
        return;
    }

    // state == 3 (TETHERING): GoblinsteinRun.java:148-191
    const int32_t hit_iv = tables.action_field_int(inst.action_id, H_TETHER_HIT_INTERVAL, 500);
    const int32_t act_iv = tables.action_field_int(inst.action_id, H_TETHER_HIT_ACTION_INTERVAL, 0);
    if (p.hit_timer_ms < 0 && p.action_timer_ms < 0) {
        const int32_t act_self = field_action_ref(tables, inst.action_id, H_ON_TETHER_ACTIVATION_ACTION);
        if (act_self != INVALID_ROW_INDEX) {
            holder.schedule(env, act_self, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
        }
        const int32_t act_conn = field_action_ref(tables, inst.action_id, H_ON_TETHER_ACT_ON_CONNECTED);
        if (act_conn != INVALID_ROW_INDEX && p.connected_id != INVALID_ENTITY_ID && host->holder_of != nullptr) {
            if (ActionHolder* ch = host->holder_of(host->ctx, p.connected_id)) {
                ch->schedule(env, act_conn, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
            }
        }
    }
    int32_t hit = p.hit_timer_ms;
    if (hit < 0 || hit >= hit_iv) {
        goblinstein_damage_pass(env, b, owner_id, follow_id, inst, p, hit_iv, act_iv);
        hit = 0;
    }
    int32_t act = p.action_timer_ms;
    if (act < 0 || act >= act_iv) {
        act = 0;
        p.actioned_count = 0;
    }
    p.hit_timer_ms = wrap_add(hit, TICK_MS);
    p.action_timer_ms = wrap_add(act, TICK_MS);

    if (p.remaining_ms >= 1) {
        const int32_t before = p.remaining_ms;
        p.remaining_ms = wrap_sub(p.remaining_ms, TICK_MS);
        if (before <= TICK_MS) {
            p.state = 1; // back to WAITING
        }
    }
    store_payload(inst, p);
}

inline void goblinstein_object_left(
    ActionHolder& holder, const ActionEnv& env, ActionInstance& inst, int32_t left_id) noexcept {
    // Ported from GoblinsteinRun.java:274-291 @ c82e2d0f
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    PayloadGoblinstein p = load_payload<PayloadGoblinstein>(inst);
    if (p.connected_id == INVALID_ENTITY_ID || left_id != p.connected_id) return;
    p.connected_id = INVALID_ENTITY_ID;
    const int32_t death_aoe = field_aoe_ref(tables, inst.action_id, H_DEATH_AREA_EFFECT_DATA);
    if (p.death_area_made == 0 && death_aoe != INVALID_ROW_INDEX && b != nullptr && b->create_area_effect != nullptr) {
        const int32_t lx = host->entity_x ? host->entity_x(host->ctx, left_id) : 0;
        const int32_t ly = host->entity_y ? host->entity_y(host->ctx, left_id) : 0;
        const int32_t side = host->entity_side ? host->entity_side(host->ctx, holder.owner_entity_id) : 0;
        const int32_t lvl = host->entity_packed_level ? host->entity_packed_level(host->ctx, holder.owner_entity_id) : 0;
        p.connected_id = b->create_area_effect(
            host->ctx, holder.owner_entity_id, death_aoe, lx, ly, side, lvl,
            holder.owner_entity_id, INVALID_ENTITY_ID);
        p.death_area_made = 1;
    }
    store_payload(inst, p);
}

inline void goblinstein_owner_leaving(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    // Ported from GoblinsteinRun.java:294-301 @ c82e2d0f
    const ActionHostOps* host = env.host;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    PayloadGoblinstein p = load_payload<PayloadGoblinstein>(inst);
    if (p.death_area_made != 0 && p.connected_id != INVALID_ENTITY_ID && b != nullptr && b->end_area_effect != nullptr) {
        b->end_area_effect(host->ctx, p.connected_id, true);
        p.connected_id = INVALID_ENTITY_ID;
        store_payload(inst, p);
    }
    (void)holder;
}

// ============================================================================
// [30] LaserBall — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/action/LaserBall.java @ c82e2d0f
// ============================================================================

inline void laser_ball_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadLaserBall p = load_payload<PayloadLaserBall>(inst);

    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    const int32_t rad = tables.action_field_int(inst.action_id, H_DETECTION_RADIUS, 0);
    int32_t flt = field_filter_ref(tables, inst.action_id, H_HIT_FILTER);
    if (flt == INVALID_ROW_INDEX) flt = field_filter_ref(tables, inst.action_id, H_TARGET_FILTER);
    int32_t found[MAX_ENTITIES];
    // AreaEffectEntity.java:1799 -> world.shapeQuery(ae, rad, filter) (building_aware=true, NOT centreQuery)
    const int32_t count = query_circle_safe(env, b, owner_id, ox, oy, rad, flt, false, found, MAX_ENTITIES);

    const int32_t freq = tables.action_field_int(inst.action_id, H_HIT_FREQUENCY, 0);
    if (p.timer_ms >= freq) {
        p.timer_ms = 0;
        const ActionField* mf = tables.find_action_field(inst.action_id, H_MAX_UNIT_PER_ACTION_LIST);
        const ActionField* af = tables.find_action_field(inst.action_id, H_ON_DETECTED_UNIT_ACTION_LIST);
        if (af != nullptr && af->type == AFT_ACTION_LIST && af->val_b > 0) {
            int32_t pick = 0;
            if (mf != nullptr && mf->type == AFT_INT_LIST && mf->val_b > 0) {
                const int32_t* maxs = tables.ints_ptr(Slice{mf->val_a, mf->val_b});
                pick = mf->val_b;
                for (int32_t i = 0; i < mf->val_b; ++i) {
                    if (maxs[i] >= count) {
                        pick = i;
                        break;
                    }
                }
            }
            if (pick >= af->val_b) pick = af->val_b - 1;
            if (pick < 0) pick = 0;
            const int32_t aid = tables.ids_ptr(Slice{af->val_a, af->val_b})[pick];
            if (aid != INVALID_ROW_INDEX && host->holder_of != nullptr) {
                for (int32_t i = 0; i < count; ++i) {
                    if (ActionHolder* th = host->holder_of(host->ctx, found[i])) {
                        th->schedule(env, aid, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
                    }
                }
            }
        }
    }
    p.timer_ms = wrap_add(p.timer_ms, TICK_MS);
    store_payload(inst, p);
}

// ============================================================================
// [31] ShapeSelector (RunActionListOnObjectsInShapeWithPrio) — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/action/ShapeSelector.java @ c82e2d0f
// ============================================================================

inline void shape_selector_finish(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    if (inst.is_finished()) return;
    inst.finish();
    const GameTables& tables = *env.host->tables;
    const int32_t fin_act = field_action_ref(tables, inst.action_id, H_ON_FINISHED_ACTION);
    if (fin_act != INVALID_ROW_INDEX) {
        holder.schedule(env, fin_act, ACTION_OWN_DELAY, false, holder.owner_entity_id, inst.context_id);
    }
}

inline void shape_selector_start(ActionHolder& /*holder*/, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    PayloadShapeSelector p{};
    const int32_t now_tick = host->battle_tick ? host->battle_tick(host->ctx) : 0;
    const ActionField* df = tables.find_action_field(inst.action_id, H_DELAYS);
    if (df != nullptr && df->type == AFT_INT_LIST && df->val_b > 0) {
        const int32_t* dels = tables.ints_ptr(Slice{df->val_a, df->val_b});
        const int32_t n = df->val_b < PayloadShapeSelector::MAX_ITEMS ? df->val_b : PayloadShapeSelector::MAX_ITEMS;
        p.due_count = n;
        for (int32_t i = 0; i < n; ++i) {
            p.due[i] = wrap_add(now_tick, fixed::div(dels[i], TICK_MS));
        }
    } else {
        p.due_count = 1;
        p.due[0] = now_tick;
    }
    store_payload(inst, p);
}

inline void shape_selector_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    // Exact port of ShapeSelector.java:228-376 @ c82e2d0f
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const int32_t owner_id = holder.owner_entity_id;
    PayloadShapeSelector p = load_payload<PayloadShapeSelector>(inst);

    const TagMask pause_tags = action_field_tag_mask(tables, inst.action_id, H_PAUSE_TAGS);
    if (!pause_tags.empty() && host->entity_tags != nullptr && host->entity_tags(host->ctx, owner_id).any(pause_tags)) {
        store_payload(inst, p);
        return;
    }

    const int32_t now_tick = host->battle_tick ? host->battle_tick(host->ctx) : 0;
    const bool wait_for = tables.action_field_bool(inst.action_id, H_WAIT_FOR_TARGET, false);
    const bool once_per = tables.action_field_bool(inst.action_id, H_ONCE_PER_TARGET, false);
    const int32_t shape_id = field_shape_ref(tables, inst.action_id, H_SHAPE);
    const int32_t flt = field_filter_ref(tables, inst.action_id, H_TARGET_FILTER);
    const std::string_view mode = field_str(tables, inst.action_id, H_TARGET_SELECTION_MODE);
    const ActionField* af = tables.find_action_field(inst.action_id, H_ACTIONS);

    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;

    bool queried = false;
    ActionResolverCandidate cands[MAX_ENTITIES];
    int32_t cn = 0;
    int32_t later = 0;

    for (int32_t i = 0; i < p.due_count; ++i) {
        const int32_t tick = p.due[i];
        if (wait_for) {
            if (now_tick < tick) continue;
        } else if (tick != now_tick) {
            if (tick > later) later = tick;
            continue;
        }

        if (!queried) {
            queried = true;
            if (shape_id != INVALID_ROW_INDEX && static_cast<size_t>(shape_id) < tables.shapes.size()) {
                const ShapeRow& sr = tables.shapes[static_cast<size_t>(shape_id)];
                if (sr.shape_class == SHAPE_GLOBAL && host->collect_census != nullptr) {
                    cn = host->collect_census(host->ctx, owner_id, flt, cands, MAX_ENTITIES);
                } else if ((sr.shape_class == SHAPE_CONE || sr.shape_class == SHAPE_CIRCLE) && host->collect_cone != nullptr) {
                    cn = host->collect_cone(host->ctx, owner_id, flt, ConeShape::from_shape_row(sr), cands, MAX_ENTITIES);
                    if (sr.check_origin && sr.radius > 0) {
                        const uint32_t r2 = static_cast<uint32_t>(wrap_mul(sr.radius, sr.radius));
                        int32_t kept = 0;
                        for (int32_t k = 0; k < cn; ++k) {
                            const int32_t dx = wrap_sub(cands[k].x, ox);
                            const int32_t dy = wrap_sub(cands[k].y, oy);
                            const uint32_t d2 = static_cast<uint32_t>(wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy)));
                            if (d2 <= r2) {
                                cands[kept++] = cands[k];
                            }
                        }
                        cn = kept;
                    }
                }
            }
            if (cn == 0) {
                // ShapeSelector.java:258-265: An empty circle ends the step before the finish's test.
                store_payload(inst, p);
                return;
            }
        }

        // ShapeSelector.java:359-376: scores start from 0, ties go to lower id
        int32_t pick_id = INVALID_ENTITY_ID;
        int32_t pick_x = ox;
        int32_t best_score = 0;
        const bool is_highest_hp = (mode == "HighestCurrentHp");
        const bool is_highest_hp_sh = (mode == "HighestCurrentHpIncludeShields");
        for (int32_t k = 0; k < cn; ++k) {
            const int32_t cid = cands[k].entity_id;
            if (list_contains_i32(p.hit, p.hit_count, cid)) continue;
            int32_t score = 0;
            if (is_highest_hp) {
                const HitPoints* hp = host->entity_hit_points ? host->entity_hit_points(host->ctx, cid) : nullptr;
                score = hp != nullptr ? hp->hit_points : cands[k].current_hp_plus_shield;
            } else if (is_highest_hp_sh) {
                score = cands[k].current_hp_plus_shield;
            } else {
                // Closest: guardedSumOfSquares ^ INT32_MAX
                score = fixed::squared_distance(ox, oy, cands[k].x, cands[k].y) ^ INT32_MAX_VAL;
            }
            if (score > best_score || (score == best_score && (pick_id == INVALID_ENTITY_ID || pick_id >= cid))) {
                pick_id = cid;
                pick_x = cands[k].x;
                best_score = score;
            }
        }

        if (pick_id == INVALID_ENTITY_ID) continue;

        // ShapeSelector.java:274-283: self actions BEFORE entry action on pick; carry inst.context_id
        const bool parent_cause = tables.action_field_bool(inst.action_id, H_PARENT_AS_INSTIGATOR_SELF, false);
        const int32_t self_cause = parent_cause ? owner_id : pick_id;
        const int32_t self_act = field_action_ref(tables, inst.action_id, H_ACTION_ON_SELF_WHEN_TRIGGERED);
        if (self_act != INVALID_ROW_INDEX) {
            holder.schedule(env, self_act, ACTION_OWN_DELAY, false, self_cause, inst.context_id);
        }
        const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
        const bool pick_below = ox > pick_x;
        const int32_t left_act = field_action_ref(tables, inst.action_id, H_ACTION_ON_SELF_LEFT);
        const int32_t right_act = field_action_ref(tables, inst.action_id, H_ACTION_ON_SELF_RIGHT);
        const int32_t side_act = ((side & 1) == 1)
                                     ? (pick_below ? left_act : right_act)
                                     : (pick_below ? right_act : left_act);
        if (side_act != INVALID_ROW_INDEX) {
            holder.schedule(env, side_act, ACTION_OWN_DELAY, false, self_cause, inst.context_id);
        }

        if (af != nullptr && af->type == AFT_ACTION_LIST && i < af->val_b && host->holder_of != nullptr) {
            const int32_t* aids = tables.ids_ptr(Slice{af->val_a, af->val_b});
            if (aids[i] != INVALID_ROW_INDEX) {
                if (ActionHolder* th = host->holder_of(host->ctx, pick_id)) {
                    th->schedule(env, aids[i], ACTION_OWN_DELAY, false, owner_id, inst.context_id);
                }
            }
        }

        if (once_per && p.hit_count < PayloadShapeSelector::MAX_ITEMS) {
            p.hit[p.hit_count++] = pick_id;
        }

        if (wait_for) {
            p.due[i] = p.due[p.due_count - 1];
            --p.due_count;
            --i;
        }
    }

    store_payload(inst, p);
    if (p.due_count == 0 || (!wait_for && later < now_tick)) {
        shape_selector_finish(holder, env, inst);
    }
}

// ============================================================================
// [32] SpawnGuard — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/action/SpawnGuard.java @ c82e2d0f
// ============================================================================

inline void spawn_guard_start(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadSpawnGuard p{};
    p.is_guard_run = 0;

    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
    const int32_t sign = (side & 1) == 0 ? 1 : -1;
    const int32_t behind = tables.action_field_int(inst.action_id, H_APPEAR_BEHIND_AT_DISTANCE, 0);
    const int32_t unit_row = field_unit_ref(tables, inst.action_id, H_SPAWN_DATA);

    if (unit_row != INVALID_ROW_INDEX && b != nullptr && b->spawn_character != nullptr) {
        const int32_t behind_y = wrap_sub(oy, wrap_mul(sign, behind));
        int32_t gx = ox;
        int32_t gy = behind_y;
        if (b->relocate_off_water != nullptr) {
            b->relocate_off_water(host->ctx, ox, behind_y, &gx, &gy);
        }
        // CharacterSpawns.spawnGuard: pass target point (ox, oy) via face_x/face_y;
        // BattleWorld creates guard in MOVING state, runs addRegistered (1 step),
        // faces toward (ox, oy), and calls deployAfterRegistration().
        const int32_t gid = b->spawn_character(host->ctx, owner_id, unit_row, gx, gy, INVALID_ENTITY_ID, ox, oy, false, true);
        if (gid != INVALID_ENTITY_ID && host->holder_of != nullptr) {
            if (ActionHolder* gh = host->holder_of(host->ctx, gid)) {
                ActionInstance gr{};
                gr.action_id = inst.action_id;
                gr.class_type = ACT_SPAWN_GUARD;
                gr.context_id = INVALID_CONTEXT_ID;
                gr.instigator_id = owner_id;
                gr.tags = tables.entity_flags.no_check_collisions
                          | tables.entity_flags.no_check_avoidance
                          | tables.entity_flags.no_buffs
                          | tag_mask_by_name(tables, "NO_SHADOW");
                PayloadSpawnGuard gp{};
                gp.is_guard_run = 1;
                gp.x = ox;
                gp.y = oy;
                gp.charging = 0;
                gp.area_id = INVALID_ENTITY_ID;
                store_payload(gr, gp);
                gh->list(env, gr);
            }
        }
    }
    store_payload(inst, p);
}

inline void spawn_guard_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    // Exact port of SpawnGuard.java:176-232 (GuardRun.step)
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadSpawnGuard p = load_payload<PayloadSpawnGuard>(inst);

    if (p.is_guard_run == 0) {
        inst.finish();
        return;
    }

    const int32_t st = host->entity_state ? host->entity_state(host->ctx, owner_id) : entity_state::STANDING;
    const TagMask shadow_tag = tag_mask_by_name(tables, "NO_SHADOW");
    if (st == entity_state::DEPLOYING) {
        const int32_t dep_cd = (b != nullptr && b->entity_deploy_countdown_ms != nullptr)
                                   ? b->entity_deploy_countdown_ms(host->ctx, owner_id)
                                   : 0;
        if (dep_cd > TICK_MS) {
            inst.add_tags(shadow_tag);
            if (p.charging != 0 && st != entity_state::DASHING) {
                inst.finish();
                if (p.area_id != INVALID_ENTITY_ID && b != nullptr && b->end_area_effect != nullptr) {
                    b->end_area_effect(host->ctx, p.area_id, false);
                }
            }
            store_payload(inst, p);
            return;
        }
        inst.clear_tags(shadow_tag);
    } else {
        inst.clear_tags(shadow_tag);
    }

    const int32_t spawn_aoe = field_aoe_ref(tables, inst.action_id, H_SPAWN_AEO);
    if (spawn_aoe != INVALID_ROW_INDEX && p.area_id == INVALID_ENTITY_ID && b != nullptr && b->create_area_effect != nullptr) {
        const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : p.x;
        const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : p.y;
        const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
        const int32_t lvl = host->entity_packed_level ? host->entity_packed_level(host->ctx, owner_id) : 0;
        const bool follows = static_cast<size_t>(spawn_aoe) < tables.area_effects.size()
                             && tables.area_effects[static_cast<size_t>(spawn_aoe)].follows_parent != 0;
        p.area_id = b->create_area_effect(
            host->ctx, owner_id, spawn_aoe, ox, oy, side, lvl, owner_id,
            follows ? owner_id : INVALID_ENTITY_ID);
    }

    if (p.charging != 0) {
        if (st != entity_state::DASHING) {
            inst.finish();
            if (p.area_id != INVALID_ENTITY_ID && b != nullptr && b->end_area_effect != nullptr) {
                b->end_area_effect(host->ctx, p.area_id, false);
            }
        }
        store_payload(inst, p);
        return;
    }

    if (st == entity_state::DEPLOYING && b != nullptr && b->cut_deploy != nullptr) {
        b->cut_deploy(host->ctx, owner_id);
    }
    const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
    const int32_t sign = (side & 1) == 0 ? 1 : -1;
    const int32_t target_r = tables.action_field_int(inst.action_id, H_TARGET_RADIUS, 1000);
    int32_t tx = p.x;
    int32_t ty = wrap_add(p.y, wrap_mul(sign, target_r));
    if (b != nullptr && b->clamp_arena != nullptr) {
        b->clamp_arena(host->ctx, tx, ty, &tx, &ty);
    }
    p.x = tx;
    p.y = ty;
    if (b != nullptr && b->charge_to != nullptr) {
        b->charge_to(host->ctx, owner_id, tx, ty);
    }
    p.charging = 1;
    store_payload(inst, p);
}

// ============================================================================
// [33] BurstAttack — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/action/BurstAttack.java @ c82e2d0f
// ============================================================================

inline void burst_attack_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadBurstAttack p = load_payload<PayloadBurstAttack>(inst);

    const int32_t max_c = tables.action_field_int(inst.action_id, H_MAX_CHARGE_COUNT, 0);
    const int32_t rech_ms = tables.action_field_int(inst.action_id, H_RECHARGE_TIME, 0);
    const int32_t rech_inc = tables.action_field_int(inst.action_id, H_RECHARGE_INCREMENT, 1);
    const bool targeting_on = host->entity_targeting_active == nullptr || host->entity_targeting_active(host->ctx, owner_id);
    const int32_t atk_timer = (b != nullptr && b->entity_attack_timer_ms != nullptr)
                                  ? b->entity_attack_timer_ms(host->ctx, owner_id)
                                  : 0;

    if ((targeting_on && atk_timer > 0) || p.charges >= max_c) {
        p.recharge_ms = 0;
    } else {
        const int32_t step = (host->entity_hit_speed_scale != nullptr)
                                 ? host->entity_hit_speed_scale(host->ctx, owner_id, TICK_MS)
                                 : TICK_MS;
        p.recharge_ms = wrap_add(p.recharge_ms, step);
        if (rech_ms > 0 && p.recharge_ms > rech_ms) {
            p.charges = wrap_add(p.charges, rech_inc);
            if (p.charges >= max_c) {
                p.charges = max_c;
                p.recharge_ms = 0;
            } else {
                p.recharge_ms = wrap_sub(p.recharge_ms, rech_ms);
            }
            if (p.charges >= 2) {
                p.depleted = 0;
            }
        }
    }

    if (p.charges <= 0) {
        inst.add_tags(tables.entity_flags.no_attack);
    } else {
        inst.clear_tags(tables.entity_flags.no_attack);
    }

    if (targeting_on && host->set_attack_sequence_index != nullptr) {
        int32_t idx = 0;
        if (p.depleted != 0) {
            idx = tables.action_field_int(inst.action_id, H_DEPLETED_ATTACK_SEQUENCE_INDEX, 0);
        } else {
            const ActionField* sf = tables.find_action_field(inst.action_id, H_ATTACK_SEQUENCE_INDICES);
            if (sf != nullptr && sf->type == AFT_INT_LIST && sf->val_b > 0) {
                const int32_t* idxs = tables.ints_ptr(Slice{sf->val_a, sf->val_b});
                int32_t slot = p.charges <= 1 ? 0 : (p.charges - 1);
                if (slot >= sf->val_b) slot = sf->val_b - 1;
                idx = idxs[slot];
            }
        }
        host->set_attack_sequence_index(host->ctx, owner_id, idx, false);
    }
    store_payload(inst, p);
}

inline void burst_attack_ended(const GameTables& tables, ActionInstance& inst) noexcept {
    PayloadBurstAttack p = load_payload<PayloadBurstAttack>(inst);
    const int32_t dep_idx = tables.action_field_int(inst.action_id, H_DEPLETED_ATTACK_SEQUENCE_INDEX, 0);
    if (p.charges > 0) {
        --p.charges;
        if (p.charges == 0 && dep_idx > 0) {
            p.depleted = 1;
        } else {
            p.depleted = 0;
        }
    }
    store_payload(inst, p);
}

// ============================================================================
// [34] LumberjackGhostWait — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/action/LumberjackGhostWait.java @ c82e2d0f
// ============================================================================

inline void lumberjack_wait_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadLumberjackGhostWait p = load_payload<PayloadLumberjackGhostWait>(inst);

    if (p.armed == 0) {
        store_payload(inst, p);
        return;
    }
    if (b != nullptr && b->start_spawn_immunity != nullptr) {
        b->start_spawn_immunity(host->ctx, owner_id);
    }
    const int32_t delay_ms = tables.action_field_int(inst.action_id, H_DELAY, 0);
    const int32_t portal_ms = tables.action_field_int(inst.action_id, H_PORTAL_TIMER, 0);
    const int32_t first_rem = (b != nullptr && b->entity_buff_first_remaining_ms != nullptr && p.buff_consider_id != INVALID_ROW_INDEX)
                                  ? b->entity_buff_first_remaining_ms(host->ctx, owner_id, p.buff_consider_id)
                                  : -1;
    const int32_t ttd = first_rem == -1 ? -1 : wrap_add(first_rem, delay_ms);
    if (ttd >= portal_ms) {
        p.about_to_die = 0;
    } else {
        if (p.about_to_die == 0) {
            p.about_to_die = 1;
            const int32_t die_act = field_action_ref(tables, inst.action_id, H_ON_ABOUT_TO_DIE_ACTION);
            if (die_act != INVALID_ROW_INDEX) {
                holder.schedule(env, die_act, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
            }
        }
    }

    const bool carries = (b != nullptr && b->entity_buff_count != nullptr && p.buff_consider_id != INVALID_ROW_INDEX)
                             && b->entity_buff_count(host->ctx, owner_id, p.buff_consider_id) > 0;
    if (carries) {
        p.timer_ms = 0;
    } else {
        p.timer_ms = wrap_add(p.timer_ms, TICK_MS);
        if (p.timer_ms >= delay_ms) {
            const int32_t exec_act = field_action_ref(tables, inst.action_id, H_ACTION_TO_EXECUTE);
            if (exec_act != INVALID_ROW_INDEX) {
                holder.schedule(env, exec_act, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
            }
            inst.finish();
        }
    }
    store_payload(inst, p);
}

// ============================================================================
// [35] PopBalloons — Ported from crforge
//      core/src/main/java/org/crforge/core/battle/action/PopBalloons.java @ c82e2d0f
// ============================================================================

inline void pop_balloons_drop_one(
    const ActionHostOps* host, const ActionBatchBHostOps* b,
    int32_t owner_id, int32_t action_id, PayloadPopBalloons& p) noexcept {
    const GameTables& tables = *host->tables;
    const ActionField* cf = tables.find_action_field(action_id, H_CONTAINER_AEO_LIST);
    if (cf == nullptr || cf->val_b <= 0 || b == nullptr || b->create_area_effect == nullptr) return;
    int32_t idx = cf->val_b - p.left;
    if (idx < 0) idx = 0;
    if (idx >= cf->val_b) idx = cf->val_b - 1;
    const int32_t aoe_row = cf->type == AFT_STRING_LIST
                                ? resolve_aoe_id(tables, tables.str(tables.ids_ptr(Slice{cf->val_a, cf->val_b})[idx]))
                                : (cf->type == AFT_AOE_REF ? cf->val_a : INVALID_ROW_INDEX);
    if (aoe_row == INVALID_ROW_INDEX) return;

    int32_t off_x = 0, off_y = 0;
    if (const ActionField* xf = tables.find_action_field(action_id, H_OFFSET_X_LIST)) {
        if (xf->type == AFT_INT_LIST && idx < xf->val_b) off_x = tables.ints_ptr(Slice{xf->val_a, xf->val_b})[idx];
    }
    if (const ActionField* yf = tables.find_action_field(action_id, H_OFFSET_Y_LIST)) {
        if (yf->type == AFT_INT_LIST && idx < yf->val_b) off_y = tables.ints_ptr(Slice{yf->val_a, yf->val_b})[idx];
    }
    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
    const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
    const int32_t lvl = host->entity_packed_level ? host->entity_packed_level(host->ctx, owner_id) : 0;
    const int32_t sign = (side & 1) == 0 ? 1 : -1;
    b->create_area_effect(
        host->ctx, owner_id, aoe_row, wrap_add(ox, off_x), wrap_add(oy, wrap_mul(sign, off_y)), side, lvl, owner_id, INVALID_ENTITY_ID);
    --p.left;
}

inline void pop_balloons_retrigger(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadPopBalloons p = load_payload<PayloadPopBalloons>(inst);

    const bool alive = host->entity_alive == nullptr || host->entity_alive(host->ctx, owner_id);
    if (alive) {
        if (p.left > 0) {
            pop_balloons_drop_one(host, b, owner_id, inst.action_id, p);
        }
    } else {
        const int32_t dbl = field_aoe_ref(tables, inst.action_id, H_OVERRIDE_KAMIKAZE_DOUBLE_CONTAINER);
        if (p.left >= 2 && dbl != INVALID_ROW_INDEX && b != nullptr && b->create_area_effect != nullptr) {
            const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
            const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
            const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
            const int32_t lvl = host->entity_packed_level ? host->entity_packed_level(host->ctx, owner_id) : 0;
            b->create_area_effect(host->ctx, owner_id, dbl, ox, oy, side, lvl, owner_id, INVALID_ENTITY_ID);
        } else {
            while (p.left > 0) {
                pop_balloons_drop_one(host, b, owner_id, inst.action_id, p);
            }
        }
    }
    store_payload(inst, p);
}

// ============================================================================
// [36] MiniPekkaHeroQuest — Ported from crforge TimerQuest.java @ c82e2d0f
// ============================================================================

inline void mini_pekka_quest_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    if (inst.payload.timer_quest.delay_ms >= 1) {
        inst.payload.timer_quest.delay_ms -= TICK_MS;
        return;
    }
    const int32_t max_resets = tables.action_field_int(inst.action_id, H_MAX_RESETS, 0);
    if (inst.payload.timer_quest.done >= max_resets) {
        return;
    }
    const int32_t done = inst.payload.timer_quest.done;
    const bool upgrade = eval_field_expr_b(
        env, tables, holder.owner_entity_id, inst.action_id, H_UPGRADE_BAR_IF_TRUE, inst.context_id, 0) != 0;

    int32_t interval = ACTION_TIMER_QUEST_DEFAULT_INTERVAL_MS;
    if (const ActionField* iv_f = tables.find_action_field(inst.action_id, H_INTERVALS)) {
        if (iv_f->type == AFT_INT_LIST && iv_f->val_b > 0) {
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
    }

    if (upgrade) {
        int32_t amt = 0;
        if (const ActionField* up_f = tables.find_action_field(inst.action_id, H_AMOUNT_TO_INCREASE_UPGRADE_BAR)) {
            if (up_f->type == AFT_INT_LIST && up_f->val_b > 0) {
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
        }
        inst.payload.timer_quest.progress_ms = amt < 0 ? interval : wrap_add(inst.payload.timer_quest.progress_ms, amt);
    } else {
        const bool affected = tables.action_field_bool(inst.action_id, H_AFFECTED_BY_HIT_SPEED, true);
        const int32_t step = (affected && host->entity_hit_speed_scale != nullptr)
                                 ? host->entity_hit_speed_scale(host->ctx, holder.owner_entity_id, TICK_MS)
                                 : TICK_MS;
        inst.payload.timer_quest.progress_ms = wrap_add(inst.payload.timer_quest.progress_ms, step);
    }

    if (inst.payload.timer_quest.progress_ms >= interval) {
        const int32_t act_id = field_action_ref(tables, inst.action_id, H_ON_INTERVAL_REACHED_ACTION);
        if (act_id != INVALID_ROW_INDEX) {
            holder.schedule(env, act_id, ACTION_OWN_DELAY, false, holder.owner_entity_id, INVALID_CONTEXT_ID);
        }
        ++inst.payload.timer_quest.done;
        if (inst.payload.timer_quest.done < max_resets) {
            inst.payload.timer_quest.progress_ms -= interval;
        }
    }
}

// ============================================================================
// [37] RampingBeamAttack (Chaos InfernoTower_crazy_2_beams) — 17.456.261210
// ============================================================================

inline void ramping_beam_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    PayloadRampingBeam p = load_payload<PayloadRampingBeam>(inst);

    const int32_t load_time = tables.action_field_int(inst.action_id, H_LOAD_TIME, 0);
    if (p.load_ms < load_time) {
        p.load_ms = wrap_add(p.load_ms, TICK_MS);
        store_payload(inst, p);
        return;
    }

    const int32_t max_b_raw = tables.action_field_int(inst.action_id, H_MAX_BEAMS, 1);
    const int32_t max_b = max_b_raw > PayloadRampingBeam::MAX_BEAMS
                              ? PayloadRampingBeam::MAX_BEAMS
                              : (max_b_raw < 1 ? 1 : max_b_raw);
    const int32_t range = tables.action_field_int(inst.action_id, H_RANGE, 0);
    const int32_t min_r = tables.action_field_int(inst.action_id, H_MINIMUM_RANGE, 0);
    const int32_t hit_speed = tables.action_field_int(inst.action_id, H_HIT_SPEED, 400);
    const bool reset_shield = tables.action_field_bool(inst.action_id, H_RESET_ON_SHIELD_LOST, false);
    const int32_t flt = field_filter_ref(tables, inst.action_id, H_TARGET_FILTER);
    const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
    const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;

    // Validate existing beams
    for (int32_t k = 0; k < max_b; ++k) {
        const int32_t tid = p.target_id[k];
        if (tid == INVALID_ENTITY_ID) continue;
        const bool alive = (host->is_live_object == nullptr || host->is_live_object(host->ctx, tid))
                           && (host->entity_alive == nullptr || host->entity_alive(host->ctx, tid));
        bool valid = alive;
        if (valid) {
            const int32_t tx = host->entity_x ? host->entity_x(host->ctx, tid) : 0;
            const int32_t ty = host->entity_y ? host->entity_y(host->ctx, tid) : 0;
            const int32_t tr = (b != nullptr && b->entity_radius != nullptr) ? b->entity_radius(host->ctx, tid) : 0;
            valid = shape_tests::within_circle(tx, ty, tr, ox, oy, range);
            if (valid && min_r > 0) {
                const int32_t sq = fixed::squared_distance(ox, oy, tx, ty);
                if (sq < wrap_mul(min_r, min_r)) valid = false;
            }
        }
        if (!valid) {
            p.target_id[k] = INVALID_ENTITY_ID;
            p.stage[k] = 0;
            p.stage_timer_ms[k] = 0;
            p.hit_timer_ms[k] = 0;
            p.had_shield[k] = 0;
        }
    }

    // Fill free beam slots from nearest targets in range
    int32_t free_slots = 0;
    for (int32_t k = 0; k < max_b; ++k) {
        if (p.target_id[k] == INVALID_ENTITY_ID) ++free_slots;
    }
    if (free_slots > 0 && (host->entity_targeting_active == nullptr || host->entity_targeting_active(host->ctx, owner_id))) {
        int32_t found[MAX_ENTITIES];
        const int32_t fn = query_circle_safe(env, b, owner_id, ox, oy, range, flt, false, found, MAX_ENTITIES);
        for (int32_t k = 0; k < max_b; ++k) {
            if (p.target_id[k] != INVALID_ENTITY_ID) continue;
            int32_t best = INVALID_ENTITY_ID;
            int32_t best_sq = INT32_MAX_VAL;
            for (int32_t i = 0; i < fn; ++i) {
                const int32_t cid = found[i];
                bool already = false;
                for (int32_t j = 0; j < max_b; ++j) {
                    if (p.target_id[j] == cid) { already = true; break; }
                }
                if (already) continue;
                const int32_t cx = host->entity_x ? host->entity_x(host->ctx, cid) : 0;
                const int32_t cy = host->entity_y ? host->entity_y(host->ctx, cid) : 0;
                const int32_t sq = fixed::squared_distance(ox, oy, cx, cy);
                if (min_r > 0 && sq < wrap_mul(min_r, min_r)) continue;
                if (best == INVALID_ENTITY_ID || sq < best_sq || (sq == best_sq && cid < best)) {
                    best = cid;
                    best_sq = sq;
                }
            }
            if (best != INVALID_ENTITY_ID) {
                p.target_id[k] = best;
                p.stage[k] = 0;
                p.stage_timer_ms[k] = 0;
                p.hit_timer_ms[k] = 0;
                const HitPoints* hp = host->entity_hit_points ? host->entity_hit_points(host->ctx, best) : nullptr;
                p.had_shield[k] = (hp != nullptr && hp->shield > 0) ? 1 : 0;
            }
        }
    }

    // Advance beam stages and fire damage ticks
    const ActionField* dsf = tables.find_action_field(inst.action_id, H_DAMAGE_STAGES);
    const ActionField* durf = tables.find_action_field(inst.action_id, H_STAGE_DURATIONS);
    const int32_t step = (host->entity_hit_speed_scale != nullptr)
                             ? host->entity_hit_speed_scale(host->ctx, owner_id, TICK_MS)
                             : TICK_MS;
    p.beam_count = 0;
    for (int32_t k = 0; k < max_b; ++k) {
        const int32_t tid = p.target_id[k];
        if (tid == INVALID_ENTITY_ID) continue;
        ++p.beam_count;
        if (reset_shield && host->entity_hit_points != nullptr) {
            const HitPoints* hp = host->entity_hit_points(host->ctx, tid);
            const int32_t now_sh = (hp != nullptr && hp->shield > 0) ? 1 : 0;
            if (p.had_shield[k] != 0 && now_sh == 0) {
                p.stage[k] = 0;
                p.stage_timer_ms[k] = 0;
            }
            p.had_shield[k] = now_sh;
        }
        p.stage_timer_ms[k] = wrap_add(p.stage_timer_ms[k], TICK_MS);
        if (durf != nullptr && durf->type == AFT_INT_LIST && p.stage[k] < durf->val_b) {
            const int32_t req_dur = tables.ints_ptr(Slice{durf->val_a, durf->val_b})[p.stage[k]];
            const int32_t max_stage = (dsf != nullptr && dsf->val_b > 0) ? (dsf->val_b - 1) : durf->val_b;
            if (req_dur > 0 && p.stage_timer_ms[k] >= req_dur && p.stage[k] < max_stage) {
                ++p.stage[k];
                p.stage_timer_ms[k] = 0;
            }
        }
        p.hit_timer_ms[k] = wrap_add(p.hit_timer_ms[k], step);
        if (hit_speed > 0 && p.hit_timer_ms[k] >= hit_speed) {
            p.hit_timer_ms[k] = wrap_sub(p.hit_timer_ms[k], hit_speed);
            if (dsf != nullptr && dsf->val_b > 0 && host->queue_action_damage != nullptr) {
                const int32_t idx = p.stage[k] < dsf->val_b ? p.stage[k] : (dsf->val_b - 1);
                const int32_t dmg_type_id = tables.ids_ptr(Slice{dsf->val_a, dsf->val_b})[idx];
                host->queue_action_damage(host->ctx, tid, owner_id, dmg_type_id, 0);
            }
        }
    }
    store_payload(inst, p);
}

// ============================================================================
// Batch B Dispatcher Callbacks (ALL 55 Batch B ActionClassType IDs!)
// ============================================================================

void b_on_scheduled(
    ActionHolder& /*holder*/, const ActionEnv& /*env*/,
    int32_t /*action_id*/, int32_t /*delay_ms*/, bool /*immediate*/,
    int32_t /*instigator_id*/, int32_t /*context_id*/) noexcept {
    // No Batch B action alters scheduling behavior before start.
}

ActionDispatchResult b_on_start(
    ActionHolder& holder, const ActionEnv& env,
    int32_t action_id, int32_t instigator_id, int32_t context_id,
    int32_t /*cause_x*/, ActionInstance& out_instance) noexcept {
    const ActionRow* row = get_row(env, action_id);
    if (row == nullptr || env.host == nullptr || env.host->tables == nullptr) {
        return ActionDispatchResult::UNHANDLED;
    }
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;

    switch (row->class_type) {
        // ---- [1] Taunt (Taunt.java:157-162 @ c82e2d0f) ----
        case ACT_TAUNT: {
            // Only an area effect with a parent taunts (forced = cause.areaEffectParent())
            const int32_t forced_id = (instigator_id != INVALID_ENTITY_ID && host->entity_aoe_parent_id != nullptr)
                                          ? host->entity_aoe_parent_id(host->ctx, instigator_id)
                                          : INVALID_ENTITY_ID;
            if (forced_id == INVALID_ENTITY_ID || owner_id == INVALID_ENTITY_ID) {
                return ActionDispatchResult::DONE;
            }
            PayloadTaunt p{};
            p.forced_id = forced_id;
            p.falloff_ms = tables.action_field_int(action_id, H_FALLOFF_DELAY, 0);
            taunt_arm(tables, host, b, owner_id, out_instance, p);
            store_payload(out_instance, p);
            // CharacterEntity.java:1642-1648: carrier's live riders are taunted onto the same object
            // after the carrier's run is armed, each listed directly on its own holder.
            if (b != nullptr && b->list_riders != nullptr && host->holder_of != nullptr) {
                int32_t riders[16] = {};
                const int32_t rc = b->list_riders(host->ctx, owner_id, riders, 16);
                for (int32_t ri = 0; ri < rc; ++ri) {
                    ActionHolder* rh = host->holder_of(host->ctx, riders[ri]);
                    if (rh == nullptr) continue;
                    ActionInstance rinst{};
                    rinst.action_id = action_id;
                    rinst.class_type = ACT_TAUNT;
                    rinst.instigator_id = instigator_id;
                    rinst.context_id = context_id;
                    PayloadTaunt rp{};
                    rp.forced_id = forced_id;
                    rp.falloff_ms = tables.action_field_int(action_id, H_FALLOFF_DELAY, 0);
                    taunt_arm(tables, host, b, riders[ri], rinst, rp);
                    store_payload(rinst, rp);
                    rh->list(env, rinst);
                }
            }
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [2] Counter & DamageReaction ----
        case ACT_COUNTER:
        case ACT_DAMAGE_REACTION: {
            PayloadCounter p{};
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [3] Berserk (Berserk.java @ c82e2d0f) ----
        case ACT_BERSERK: {
            if (host->set_attack_sequence_index != nullptr) {
                host->set_attack_sequence_index(host->ctx, owner_id, 0, true);
            }
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [4] BurstAttack ----
        case ACT_BURST_ATTACK: {
            PayloadBurstAttack p{};
            p.charges = tables.action_field_int(action_id, H_MAX_CHARGE_COUNT, 0);
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [5] LumberjackGhostWait ----
        case ACT_LUMBERJACK_GHOST_WAIT_UNTIL_LOOSE_BUFF: {
            PayloadLumberjackGhostWait p{};
            p.buff_consider_id = field_buff_ref(tables, action_id, H_BUFF_TO_CONSIDER);
            p.buff_override_id = field_buff_ref(tables, action_id, H_BUFF_OVERRIDE);
            store_payload(out_instance, p);
            if (host->raise_watched_tags != nullptr) {
                host->raise_watched_tags(host->ctx, owner_id, tables.entity_flags.no_damage);
            }
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [6] PopBalloons ----
        case ACT_SKELETON_BARREL_POP_BALLOON: {
            PayloadPopBalloons p{};
            p.left = tables.action_field_int(action_id, H_TOTAL_BALLOONS, 0);
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [7] MirroredExtraSpell (MirroredExtraSpell.java @ c82e2d0f) ----
        case ACT_MIRRORED_EXTRA_SPELL: {
            const int32_t proj_row = field_proj_ref(tables, action_id, H_PROJECTILE);
            if (proj_row != INVALID_ROW_INDEX && b != nullptr && b->mirrored_extra_spell != nullptr) {
                b->mirrored_extra_spell(host->ctx, instigator_id != INVALID_ENTITY_ID ? instigator_id : owner_id, proj_row);
            }
            return ActionDispatchResult::DONE;
        }

        // ---- [8] CreateParallelProjectiles (CreateParallelProjectiles.java @ c82e2d0f) ----
        case ACT_CREATE_PARALLEL_PROJECTILES: {
            int32_t proj_row = field_proj_ref(tables, action_id, H_PROJECTILE_TYPE);
            if (proj_row == INVALID_ROW_INDEX) {
                proj_row = field_proj_ref(tables, action_id, H_PROJECTILE);
            }
            const int32_t cnt = tables.action_field_int(action_id, H_PROJECTILE_COUNT, 0);
            const int32_t dist = tables.action_field_int(action_id, H_PROJECTILE_DISTANCE, 0);
            if (proj_row != INVALID_ROW_INDEX && cnt > 0 && b != nullptr && b->shoot_parallel_projectiles != nullptr) {
                b->shoot_parallel_projectiles(host->ctx, owner_id, proj_row, cnt, dist);
            }
            return ActionDispatchResult::DONE;
        }

        // ---- [9] CannonProjectileSpawn (CannonProjectileSpawn.java @ c82e2d0f) ----
        case ACT_CANNON_PROJECTILE_SPAWN: {
            const int32_t proj_row = field_proj_ref(tables, action_id, H_BOMB_PROJECTILE);
            const int32_t z_off = tables.action_field_int(action_id, H_BOMB_Z_OFFSET, 0);
            const int32_t area_id = instigator_id != INVALID_ENTITY_ID ? instigator_id : owner_id;
            if (proj_row != INVALID_ROW_INDEX && b != nullptr && b->cannon_bomb_drop != nullptr) {
                b->cannon_bomb_drop(host->ctx, area_id, proj_row, z_off);
            }
            return ActionDispatchResult::DONE;
        }

        // ---- [10] GiantBufferBuff ----
        case ACT_GIANT_BUFFER_BUFF: {
            giant_buffer_begin(env, out_instance, owner_id, instigator_id);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [11] GiantBufferBuffVisual ----
        case ACT_GIANT_BUFFER_BUFF_VISUAL: {
            PayloadGiantBufferVisual p{};
            p.remaining_ms = tables.action_field_int(action_id, H_ADDED_DMG_MERGE_DURATION, 0);
            store_payload(out_instance, p);
            const int32_t add_act = field_action_ref(tables, action_id, H_ON_ADDED_DMG_ACTION);
            if (add_act != INVALID_ROW_INDEX) {
                holder.schedule(env, add_act, ACTION_OWN_DELAY, false, instigator_id, context_id);
            }
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [12] CollectFriends (GiantBufferCollectFriends) ----
        case ACT_GIANT_BUFFER_COLLECT_FRIENDS: {
            PayloadCollectFriends p{};
            p.state = 1; // LOOKING
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [13] ChefTower (ChefCooking) ----
        case ACT_CHEF_TOWER: {
            PayloadChefCooking p{};
            p.delay_ms = tables.action_field_int(action_id, H_START_COOKING_DELAY, 0);
            // ChefCooking.java:67: BAR_SCALE = 20 (full bar = ContributionNeeded * 20)
            p.full = wrap_mul(tables.action_field_int(action_id, H_CONTRIBUTION_NEEDED, 0), 20);
            p.throw_ms = -1;
            p.tower_id = -1;
            p.target_id = -1;
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [14] AirToGround ----
        case ACT_AIR_TO_GROUND: {
            // Exact port of AirToGroundRun.java:83-139 & WorldEntity.java (airToGround)
            if (host->start_layering != nullptr) {
                host->start_layering(host->ctx, owner_id);
            }
            PayloadAirToGround p{};
            p.height = -1;
            p.hovering = 0;
            const int32_t t = tables.action_field_int(action_id, H_TRANSITION_DURATION, 200);
            const int32_t total = tables.action_field_int(action_id, H_TOTAL_DURATION, 1000);
            const int32_t ovr = (b != nullptr && b->entity_flying_height_override != nullptr)
                                    ? b->entity_flying_height_override(host->ctx, owner_id)
                                    : 0;
            int32_t row_fly = 0;
            const int32_t uid = (b != nullptr && b->entity_unit_id != nullptr)
                                    ? b->entity_unit_id(host->ctx, owner_id)
                                    : INVALID_ROW_INDEX;
            if (uid >= 0 && static_cast<size_t>(uid) < tables.units.size()) {
                row_fly = tables.units[static_cast<size_t>(uid)].flying_height;
            } else if (b != nullptr && b->entity_z != nullptr) {
                row_fly = b->entity_z(host->ctx, owner_id);
            }
            const int32_t flying = ovr > 0 ? ovr : row_fly;
            const bool is_air = b != nullptr && b->entity_layer_air != nullptr && b->entity_layer_air(host->ctx, owner_id);
            const bool is_hover = b != nullptr && b->entity_layer_hovering != nullptr && b->entity_layer_hovering(host->ctx, owner_id);
            if (flying >= 1) {
                p.height = flying;
                if (is_air) {
                    p.phase = 1; // DESCENDING
                    p.counter = t;
                } else {
                    p.phase = 2; // HELD
                    p.counter = wrap_sub(total, t);
                }
            } else if (is_hover) {
                p.hovering = 1;
                p.phase = 2; // HELD
                p.counter = total;
            } else {
                p.phase = 0; // GROUND
                p.counter = total;
            }
            if (p.phase != 1) { // startsOnTheGround() -> schedule ActionOnGround immediately
                const int32_t on_gnd = field_action_ref(tables, action_id, H_ACTION_ON_GROUND);
                const bool is_clone = b != nullptr && b->entity_is_clone != nullptr && b->entity_is_clone(host->ctx, owner_id);
                const bool clone_trig = tables.action_field_bool(action_id, H_CLONE_TRIGGERS_LANDING_ACTIONS, true);
                if (on_gnd != INVALID_ROW_INDEX && (!is_clone || clone_trig)) {
                    holder.schedule(env, on_gnd, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
                }
            }
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [15] GroundToAir ----
        case ACT_GROUND_TO_AIR: {
            // Exact port of GroundToAirRun.java:99-136
            if (host->start_layering != nullptr) {
                host->start_layering(host->ctx, owner_id);
            }
            PayloadGroundToAir p{};
            const int32_t fly_h = tables.action_field_int(action_id, H_FLYING_HEIGHT, 0);
            const int32_t t = tables.action_field_int(action_id, H_TRANSITION_DURATION, 200);
            const int32_t total = tables.action_field_int(action_id, H_TOTAL_DURATION, 1000);
            if (b != nullptr && b->set_flying_height_override != nullptr) {
                b->set_flying_height_override(host->ctx, owner_id, fly_h);
            }
            const int32_t uid = (b != nullptr && b->entity_unit_id != nullptr)
                                    ? b->entity_unit_id(host->ctx, owner_id)
                                    : INVALID_ROW_INDEX;
            p.row_height = (uid >= 0 && static_cast<size_t>(uid) < tables.units.size())
                               ? tables.units[static_cast<size_t>(uid)].flying_height
                               : ((b != nullptr && b->entity_z != nullptr) ? b->entity_z(host->ctx, owner_id) : 0);
            p.phase = 1; // CLIMBING
            const bool is_air = b != nullptr && b->entity_layer_air != nullptr && b->entity_layer_air(host->ctx, owner_id);
            if (!is_air) {
                p.counter = t;
            } else {
                const int32_t live_z = (b != nullptr && b->entity_z != nullptr ? b->entity_z(host->ctx, owner_id) : 0)
                                     + (b != nullptr && b->entity_height_offset != nullptr ? b->entity_height_offset(host->ctx, owner_id) : 0);
                if (live_z >= fly_h) {
                    p.phase = 2; // HELD
                    p.counter = wrap_sub(total, t);
                } else {
                    const int32_t share = (fly_h > live_z) ? fixed::div_or_zero(wrap_mul(t, live_z), fly_h) : t;
                    p.counter = wrap_sub(t, share);
                }
            }
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [16] ArcPullToPosition ----
        case ACT_ARC_PULL_TO_POSITION: {
            PayloadArcPull p{};
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [17] WarpCharacter ----
        case ACT_WARP_CHARACTER: {
            const std::string_view mode = field_str(tables, action_id, H_WARP_MODE);
            if (mode == "Fly" || mode == "Flying") {
                PayloadWarpFlight pf{};
                pf.target_id = instigator_id;
                pf.dest_x = eval_field_expr_b(env, tables, owner_id, action_id, H_WARP_X, context_id, 0);
                pf.dest_y = eval_field_expr_b(env, tables, owner_id, action_id, H_WARP_Y, context_id, 0);
                pf.speed = 0;
                out_instance.sub_state = 1;
                store_payload(out_instance, pf);
                return ActionDispatchResult::STARTED_INSTANCE;
            }
            warp_instant(holder, env, action_id);
            return ActionDispatchResult::DONE;
        }

        // ---- [18] BossBanditAbility ----
        case ACT_BOSS_BANDIT_ABILITY: {
            PayloadBossBandit p{};
            const int32_t now_tick = host->battle_tick ? host->battle_tick(host->ctx) : 0;
            const int32_t warp_d = tables.action_field_int(action_id, H_WARP_DELAY, 0);
            const int32_t lock_d = tables.action_field_int(action_id, H_LOCK_DELAY, 0);
            p.warp_tick = wrap_add(now_tick, fixed::div(warp_d, TICK_MS));
            p.lock_tick = wrap_add(now_tick, fixed::div(lock_d, TICK_MS));
            p.locked = 0;
            p.release_ms = 0;
            if (static_cast<uint32_t>(wrap_add(lock_d, 49)) <= 98u
                && b != nullptr && b->lock_request != nullptr) {
                b->lock_request(host->ctx, owner_id, owner_id, 0, 1000, 2, -1);
            }
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [19] MegaKnightUppercut ----
        case ACT_MEGA_KNIGHT_UPPERCUT: {
            // Exact port of UppercutRun.java:100-122
            PayloadUppercut p{};
            const int32_t cur_tgt = (b != nullptr && b->entity_reference_id != nullptr)
                ? b->entity_reference_id(host->ctx, owner_id)
                : INVALID_ENTITY_ID;
            p.target_id = (cur_tgt != INVALID_ENTITY_ID) ? cur_tgt : instigator_id;
            p.pushed = 0;
            p.delay = 0;
            if (p.target_id == INVALID_ENTITY_ID
                || (host->entity_has_movement != nullptr && !host->entity_has_movement(host->ctx, p.target_id))) {
                out_instance.finish();
            }
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [20] DamagingPushBack ----
        case ACT_DAMAGING_PUSH_BACK: {
            PayloadDamagingPushBack p{};
            p.hit_id = (b != nullptr && b->next_hit_id != nullptr) ? b->next_hit_id(host->ctx) : 0;
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [21] CaptureCharacter ----
        case ACT_CAPTURE_CHARACTER: {
            if (b != nullptr && b->capture_pool != nullptr) {
                const int32_t slot = b->capture_pool->alloc();
                if (slot >= 0 && slot < CapturePool::MAX_SLOTS) {
                    out_instance.sub_state = static_cast<uint8_t>(slot);
                    return ActionDispatchResult::STARTED_INSTANCE;
                }
            }
            out_instance.sub_state = 0xFFu;
            PayloadCapture p{};
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [22] GoblinDrillEvoRelocate ----
        case ACT_GOBLIN_DRILL_EVO_RELOCATE: {
            goblin_drill_start(holder, env, out_instance);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [23] BarbBarrelHeroReRoll (BarbReRollRun.java:81-91 @ c82e2d0f) ----
        case ACT_BARB_BARREL_HERO_RE_ROLL: {
            PayloadBarbReRoll p{};
            p.counter = tables.action_field_int(action_id, H_SPAWN_DELAY, 0);
            p.projectile_id = INVALID_ENTITY_ID;
            p.launched = 0;
            p.deflections = 0;
            if (b != nullptr && b->lock_request != nullptr) {
                const bool held = b->lock_claim != nullptr && b->lock_claim(host->ctx, owner_id, owner_id, 0);
                if (!held) {
                    b->lock_request(host->ctx, owner_id, owner_id, 0, 1000, 2, -1);
                }
            }
            if (b != nullptr && b->set_facing != nullptr) {
                const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
                const int32_t sign = (side & 1) == 0 ? 1 : -1;
                b->set_facing(host->ctx, owner_id, 0, sign * 256);
            }
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [24] RollingProjectile ----
        case ACT_ROLLING_PROJECTILE: {
            rolling_start(holder, env, out_instance);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [25] ExecutionerEvoProjectile ----
        case ACT_EXECUTIONER_EVO_PROJECTILE: {
            PayloadExecutioner p{};
            p.packed_level = host->entity_packed_level ? host->entity_packed_level(host->ctx, owner_id) : 0;
            p.rarity_id = (b != nullptr && b->entity_rarity_id != nullptr) ? b->entity_rarity_id(host->ctx, owner_id) : RARITY_EPIC;
            p.last_hit_id = -1;
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [26] ChainProjectileAttack ----
        case ACT_CHAIN_PROJECTILE_ATTACK: {
            PayloadChainProj p{};
            p.instigator_id = instigator_id;
            p.hop_timer_ms = -1;
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [27] AttackChain ----
        case ACT_ATTACK_CHAIN: {
            PayloadAttackChain p{};
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [28] DashingAttackChain ----
        case ACT_DASHING_ATTACK_CHAIN: {
            dashing_chain_start(holder, env, out_instance);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [29] HunterNetAttack ----
        case ACT_HUNTER_NET_ATTACK: {
            PayloadHunterNet p{};
            p.cooldown_ms = tables.action_field_int(action_id, H_INITIAL_COOLDOWN, 0);
            p.cast_ms = 0;
            p.target_id = INVALID_ENTITY_ID;
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [30] MusketeerSnipe ----
        case ACT_MUSKETEER_SNIPE: {
            PayloadMusketeerSnipe p{};
            p.rounds = tables.action_field_int(action_id, H_AMMO_COUNT, 0);
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [31] TargetIndicatorAttack ----
        case ACT_TARGET_INDICATOR_ATTACK: {
            PayloadTargetIndicator p{};
            p.load_ms = 0;
            p.cooldown_ms = -1;
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [32] SetIndicatorOnTarget ----
        case ACT_SET_INDICATOR_ON_TARGET: {
            PayloadSetIndicator p{};
            p.counter_ms = -1;
            p.target_id = INVALID_ENTITY_ID;
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [33] MegaMinionHeroAbility ----
        case ACT_MEGA_MINION_HERO_ABILITY: {
            PayloadMegaMinion p{};
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [34] BlowdartGoblinEvoController ----
        case ACT_BLOWDART_GOBLIN_EVO_CONTROLLER: {
            blowdart_ctrl_start(holder, env, out_instance, instigator_id);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [35] BlowdartGoblinEvoDamage ----
        case ACT_BLOWDART_GOBLIN_EVO_DAMAGE: {
            blowdart_dmg_start(holder, env, out_instance, instigator_id);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [36] BlowdartGoblinEvoDartSelect ----
        case ACT_BLOWDART_GOBLIN_EVO_DART_SELECT: {
            PayloadBlowdartSelect p{};
            p.cause_id = instigator_id != INVALID_ENTITY_ID ? instigator_id : owner_id;
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [37] CannonBarrage ----
        case ACT_CANNON_BARRAGE: {
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [38] GhostEvoAction ----
        case ACT_GHOST_EVO_ACTION: {
            PayloadGhostEvo p{};
            p.latch = 1;
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [39] GhostEvoSpawnSummon ----
        case ACT_GHOST_EVO_SPAWN_SUMMON: {
            PayloadGhostSummon p{};
            p.unit_id = field_unit_ref(tables, action_id, H_SPAWN_DATA);
            p.point_x = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
            p.point_y = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
            p.countdown_ms = tables.action_field_int(action_id, H_SUMMON_SPAWN_DELAY, 0);
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [40] GoblinHutLifeState ----
        case ACT_GOBLIN_HUT_LIFE_STATE: {
            goblin_hut_start(holder, env, out_instance);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [41] GoblinsteinAbility ----
        case ACT_GOBLINSTEIN_ABILITY: {
            PayloadGoblinstein p{};
            p.state = 0; // CONNECTING
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [42] LaserBall ----
        case ACT_LASER_BALL: {
            PayloadLaserBall p{};
            const int32_t freq = tables.action_field_int(action_id, H_HIT_FREQUENCY, 0);
            const int32_t first_d = tables.action_field_int(action_id, H_FIRST_HIT_DELAY, 0);
            p.timer_ms = wrap_sub(freq, first_d);
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [43] ShapeSelector (RunActionListOnObjectsInShapeWithPrio) ----
        case ACT_RUN_ACTION_LIST_ON_OBJECTS_IN_SHAPE_WITH_PRIO: {
            shape_selector_start(holder, env, out_instance);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [44] SpawnGuard ----
        case ACT_SPAWN_GUARD: {
            spawn_guard_start(holder, env, out_instance);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [45] MiniPekkaHeroQuest ----
        case ACT_MINI_PEKKA_HERO_QUEST: {
            const int32_t start_at = tables.action_field_int(action_id, H_INTERVAL_START_AT, 0);
            out_instance.payload.timer_quest.progress_ms = start_at > 0 ? start_at : 0;
            out_instance.payload.timer_quest.delay_ms = tables.action_field_int(action_id, H_START_TIMER_DELAY, 0);
            out_instance.payload.timer_quest.done = 0;
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [46] RampingBeamAttack ----
        case ACT_RAMPING_BEAM_ATTACK: {
            PayloadRampingBeam p{};
            store_payload(out_instance, p);
            return ActionDispatchResult::STARTED_INSTANCE;
        }

        // ---- [47] ActivateEvolutions ----
        case ACT_ACTIVATE_EVOLUTIONS: {
            if (b != nullptr && b->activate_evolutions != nullptr) {
                b->activate_evolutions(host->ctx, owner_id);
            }
            return ActionDispatchResult::DONE;
        }

        // ---- [48] AddGameObjectToContextList ----
        case ACT_ADD_GAME_OBJECT_TO_CONTEXT_LIST: {
            const int32_t key = action_field_context_key(tables, action_id, H_KEY);
            const bool scratch = tables.action_field_bool(action_id, H_USE_SCRATCH, false);
            if (key != ACTION_NO_KEY && host->context_pool != nullptr) {
                ActionContext* ctx = host->context_pool->get(context_id);
                if (ctx != nullptr) {
                    const int32_t add_id = instigator_id != INVALID_ENTITY_ID ? instigator_id : owner_id;
                    const int32_t* ptr = nullptr;
                    const int32_t cnt = ctx->read_objects(scratch, key, ptr);
                    if (!list_contains_i32(ptr, cnt, add_id)) {
                        ctx->prepare_object_list(scratch, key, false);
                        ctx->append_object_id(scratch, key, add_id);
                    }
                }
            }
            const int32_t next_act = field_action_ref(tables, action_id, action_field_hash("NextAction"));
            if (next_act != INVALID_ROW_INDEX) {
                holder.schedule(env, next_act, ACTION_OWN_DELAY, false, instigator_id, context_id);
            }
            return ActionDispatchResult::DONE;
        }

        // ---- [49] ChaosS2BadgeTracker (visual/tracker inert) ----
        case ACT_CHAOS_S2_BADGE_TRACKER: {
            return ActionDispatchResult::DONE;
        }

        // ---- [50] Morph ----
        case ACT_MORPH: {
            const int32_t unit_row = field_unit_ref(tables, action_id, H_MORPH_DATA);
            if (unit_row != INVALID_ROW_INDEX) {
                if (b != nullptr && b->morph_entity != nullptr) {
                    b->morph_entity(host->ctx, owner_id, unit_row);
                } else if (host->change_character_data != nullptr) {
                    host->change_character_data(host->ctx, owner_id, unit_row, true);
                }
            }
            return ActionDispatchResult::DONE;
        }

        // ---- [51] SetCharge ----
        case ACT_SET_CHARGE: {
            const int32_t pct = tables.action_field_int(action_id, H_CHARGE_PERCENT, 100);
            if (b != nullptr && b->set_charge_percent != nullptr) {
                b->set_charge_percent(host->ctx, owner_id, pct);
            }
            return ActionDispatchResult::DONE;
        }

        // ---- [52] SetTargetFromContext ----
        case ACT_SET_TARGET_FROM_CONTEXT: {
            const int32_t key = action_field_context_key(tables, action_id, H_KEY);
            const bool scratch = tables.action_field_bool(action_id, H_USE_SCRATCH, false);
            int32_t tid = INVALID_ENTITY_ID;
            if (key != ACTION_NO_KEY && host->context_pool != nullptr) {
                if (const ActionContext* ctx = host->context_pool->get(context_id)) {
                    const int32_t* objs = nullptr;
                    const int32_t n = ctx->read_objects(scratch, key, objs);
                    if (n > 0 && objs != nullptr) {
                        tid = objs[0];
                    } else {
                        int32_t v = INVALID_ENTITY_ID;
                        if (ctx->read_board(scratch, key, v)) {
                            tid = v;
                        }
                    }
                }
            }
            const bool allow_inv = tables.action_field_bool(action_id, H_ALLOW_INVALID_TARGET, false);
            if ((tid != INVALID_ENTITY_ID || allow_inv) && b != nullptr && b->set_reference != nullptr) {
                b->set_reference(host->ctx, owner_id, tid, true, false, allow_inv, false);
            }
            return ActionDispatchResult::DONE;
        }

        // ---- [53] SpawnThroughResolver ----
        case ACT_SPAWN_THROUGH_RESOLVER: {
            const int32_t res_id = field_resolver_ref(tables, action_id, H_RESOLVER);
            const int32_t proj_row = field_proj_ref(tables, action_id, H_SPAWN_PROJECTILE_TYPE);
            if (res_id != INVALID_ROW_INDEX && static_cast<size_t>(res_id) < tables.target_resolvers.size()
                && proj_row != INVALID_ROW_INDEX && b != nullptr && b->launch_projectile != nullptr) {
                const TargetResolverRow& res = tables.target_resolvers[static_cast<size_t>(res_id)];
                ActionResolverCandidate pool[MAX_ENTITIES];
                const int32_t cnt = collect_resolver_b(env, tables, owner_id, res, pool, MAX_ENTITIES);
                const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
                const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
                const int32_t pi = resolve_pick_index(tables, ox, oy, pool, cnt, res.strategies);
                if (pi >= 0 && pi < cnt) {
                    const int32_t tid = pool[pi].entity_id;
                    const int32_t tx = pool[pi].x;
                    const int32_t ty = pool[pi].y;
                    const int32_t dist = tables.action_field_int(action_id, H_SPAWN_DISTANCE_FROM_TARGET, 0);
                    Vec2i off{wrap_sub(ox, tx), wrap_sub(oy, ty)};
                    fixed::normalize(off, dist);
                    const int32_t sz = b->entity_z ? b->entity_z(host->ctx, owner_id) : 0;
                    b->launch_projectile(
                        host->ctx, owner_id, proj_row, tid, wrap_add(tx, off.x), wrap_add(ty, off.y), sz, tx, ty, 0);
                }
            }
            return ActionDispatchResult::DONE;
        }

        // ---- [54] SpawnWithInstigatorData ----
        case ACT_SPAWN_WITH_INSTIGATOR_DATA: {
            int32_t unit_row = INVALID_ROW_INDEX;
            if (instigator_id != INVALID_ENTITY_ID && b != nullptr && b->entity_unit_id != nullptr) {
                unit_row = b->entity_unit_id(host->ctx, instigator_id);
            }
            if (unit_row == INVALID_ROW_INDEX) {
                unit_row = field_unit_ref(tables, action_id, H_SPAWN_DATA);
            }
            if (unit_row != INVALID_ROW_INDEX && b != nullptr && b->spawn_character != nullptr) {
                const int32_t ox = host->entity_x ? host->entity_x(host->ctx, owner_id) : 0;
                const int32_t oy = host->entity_y ? host->entity_y(host->ctx, owner_id) : 0;
                const int32_t sx = eval_field_expr_b(env, tables, owner_id, action_id, H_X_POSITION_EXPRESSION, context_id, ox);
                const int32_t sy = eval_field_expr_b(env, tables, owner_id, action_id, H_Y_POSITION_EXPRESSION, context_id, oy);
                const bool parent_src = tables.action_field_bool(action_id, H_PARENT_GO_AS_SOURCE, false);
                int32_t src = owner_id;
                if (parent_src && b->entity_parent_id != nullptr) {
                    const int32_t par = b->entity_parent_id(host->ctx, owner_id);
                    if (par != INVALID_ENTITY_ID) src = par;
                }
                b->spawn_character(host->ctx, src, unit_row, sx, sy, INVALID_ENTITY_ID, 0, 0, true, false);
            }
            return ActionDispatchResult::DONE;
        }

        default:
            return ActionDispatchResult::UNHANDLED;
    }
}

void b_on_start_listed(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    if (inst.class_type == ACT_ARC_PULL_TO_POSITION) {
        arc_pull_start_listed(holder, env, inst);
    } else if (inst.class_type == ACT_ATTACK_CHAIN) {
        attack_chain_start_listed(holder, env, inst);
    }
}

void b_on_update(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    if (env.host == nullptr || env.host->tables == nullptr) return;
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);

    switch (inst.class_type) {
        case ACT_TAUNT:
            taunt_update(holder, env, inst);
            break;
        case ACT_COUNTER:
        case ACT_DAMAGE_REACTION: {
            PayloadCounter p = load_payload<PayloadCounter>(inst);
            p.elapsed_ms = wrap_add(p.elapsed_ms, TICK_MS);
            if (p.cooldown_ms > 0) {
                p.cooldown_ms = wrap_sub(p.cooldown_ms, TICK_MS);
                if (p.cooldown_ms < 0) p.cooldown_ms = 0;
            }
            const int32_t dur = tables.action_field_int(inst.action_id, H_DURATION, 0);
            if (dur > 0 && p.elapsed_ms >= dur) {
                inst.finish();
            }
            store_payload(inst, p);
            break;
        }
        case ACT_BERSERK:
        case ACT_SKELETON_BARREL_POP_BALLOON:
        case ACT_EXECUTIONER_EVO_PROJECTILE:
        case ACT_BLOWDART_GOBLIN_EVO_DART_SELECT:
            // Passive runs; react via notices / hooks only
            break;
        case ACT_BURST_ATTACK:
            burst_attack_update(holder, env, inst);
            break;
        case ACT_LUMBERJACK_GHOST_WAIT_UNTIL_LOOSE_BUFF:
            lumberjack_wait_update(holder, env, inst);
            break;
        case ACT_GIANT_BUFFER_BUFF: {
            // Exact port of GiantBufferBuff.java:306-337 @ c82e2d0f
            PayloadGiantBufferBuff p = load_payload<PayloadGiantBufferBuff>(inst);
            p.hit_count = 0;
            if (p.on_projectile != 0) {
                store_payload(inst, p);
                return;
            }
            auto finish_gbb = [&]() noexcept {
                inst.finish();
                store_payload(inst, p);
                if (env.host != nullptr && env.host->tables != nullptr) {
                    const int32_t fin_act = field_action_ref(*env.host->tables, inst.action_id, H_ON_FINISHED_ACTION);
                    if (fin_act != INVALID_ROW_INDEX) {
                        holder.schedule(env, fin_act, ACTION_OWN_DELAY, false, holder.owner_entity_id, INVALID_CONTEXT_ID);
                    }
                }
            };
            if (p.phase == 1) {
                const int32_t fin_ms = (env.host != nullptr && env.host->tables != nullptr)
                                           ? env.host->tables->action_field_int(inst.action_id, H_FINISH_IF_INSTIGATOR_DIES, -1)
                                           : -1;
                if (p.source_id != INVALID_ENTITY_ID && fin_ms >= 0
                    && env.host != nullptr && env.host->is_live_object != nullptr
                    && !env.host->is_live_object(env.host->ctx, p.source_id)) {
                    p.phase = 2;
                    p.countdown_ms = wrap_sub(fin_ms, TICK_MS);
                    if (p.countdown_ms <= 0) {
                        finish_gbb();
                        return;
                    }
                }
            } else if (p.phase == 2) {
                p.countdown_ms = wrap_sub(p.countdown_ms, TICK_MS);
                if (p.countdown_ms <= 0) {
                    finish_gbb();
                    return;
                }
            }
            store_payload(inst, p);
            break;
        }
        case ACT_GIANT_BUFFER_BUFF_VISUAL: {
            PayloadGiantBufferVisual p = load_payload<PayloadGiantBufferVisual>(inst);
            if (p.remaining_ms > 0) {
                p.remaining_ms = wrap_sub(p.remaining_ms, TICK_MS);
                if (p.remaining_ms <= 0) {
                    inst.finish();
                }
            }
            store_payload(inst, p);
            break;
        }
        case ACT_GIANT_BUFFER_COLLECT_FRIENDS:
            collect_friends_update(holder, env, inst);
            break;
        case ACT_CHEF_TOWER:
            chef_cooking_update(holder, env, inst);
            break;
        case ACT_AIR_TO_GROUND:
            air_to_ground_update(holder, env, inst);
            break;
        case ACT_GROUND_TO_AIR:
            ground_to_air_update(holder, env, inst);
            break;
        case ACT_ARC_PULL_TO_POSITION:
            arc_pull_update(holder, env, inst);
            break;
        case ACT_WARP_CHARACTER:
            if (inst.sub_state == 1) {
                warp_flight_update(holder, env, inst);
            } else {
                inst.finish();
            }
            break;
        case ACT_BOSS_BANDIT_ABILITY:
            boss_bandit_update(holder, env, inst);
            break;
        case ACT_MEGA_KNIGHT_UPPERCUT:
            uppercut_update(holder, env, inst);
            break;
        case ACT_DAMAGING_PUSH_BACK:
            damaging_push_back_update(holder, env, inst);
            break;
        case ACT_CAPTURE_CHARACTER:
            capture_update(holder, env, inst);
            break;
        case ACT_GOBLIN_DRILL_EVO_RELOCATE:
            goblin_drill_update(holder, env, inst);
            break;
        case ACT_BARB_BARREL_HERO_RE_ROLL:
            barb_reroll_update(holder, env, inst);
            break;
        case ACT_ROLLING_PROJECTILE:
            rolling_update(holder, env, inst);
            break;
        case ACT_CHAIN_PROJECTILE_ATTACK:
            chain_proj_update(holder, env, inst);
            break;
        case ACT_ATTACK_CHAIN:
            attack_chain_update(holder, env, inst);
            break;
        case ACT_DASHING_ATTACK_CHAIN:
            dashing_chain_update(holder, env, inst);
            break;
        case ACT_HUNTER_NET_ATTACK:
            hunter_net_update(holder, env, inst);
            break;
        case ACT_MUSKETEER_SNIPE:
            musketeer_snipe_update(holder, env, inst);
            break;
        case ACT_TARGET_INDICATOR_ATTACK:
            target_indicator_update(holder, env, inst);
            break;
        case ACT_SET_INDICATOR_ON_TARGET:
            set_indicator_update(holder, env, inst);
            break;
        case ACT_MEGA_MINION_HERO_ABILITY:
            mega_minion_update(holder, env, inst);
            break;
        case ACT_BLOWDART_GOBLIN_EVO_CONTROLLER:
            blowdart_ctrl_update(holder, env, inst);
            break;
        case ACT_BLOWDART_GOBLIN_EVO_DAMAGE:
            blowdart_dmg_update(holder, env, inst);
            break;
        case ACT_CANNON_BARRAGE:
            cannon_barrage_update(holder, env, inst);
            break;
        case ACT_GHOST_EVO_ACTION:
            ghost_evo_update(holder, env, inst);
            break;
        case ACT_GHOST_EVO_SPAWN_SUMMON:
            ghost_summon_update(holder, env, inst);
            break;
        case ACT_GOBLIN_HUT_LIFE_STATE:
            goblin_hut_update(holder, env, inst);
            break;
        case ACT_GOBLINSTEIN_ABILITY:
            goblinstein_update(holder, env, inst);
            break;
        case ACT_LASER_BALL:
            laser_ball_update(holder, env, inst);
            break;
        case ACT_RUN_ACTION_LIST_ON_OBJECTS_IN_SHAPE_WITH_PRIO:
            shape_selector_update(holder, env, inst);
            break;
        case ACT_SPAWN_GUARD:
            spawn_guard_update(holder, env, inst);
            break;
        case ACT_MINI_PEKKA_HERO_QUEST:
            mini_pekka_quest_update(holder, env, inst);
            break;
        case ACT_RAMPING_BEAM_ATTACK:
            ramping_beam_update(holder, env, inst);
            break;
        default:
            (void)b;
            break;
    }
}

bool b_on_same_run(const ActionEnv& env, const ActionInstance& inst, int32_t instigator_id) noexcept {
    if (inst.class_type == ACT_BLOWDART_GOBLIN_EVO_CONTROLLER) {
        // BlowdartControllerRun.java:130-139
        const PayloadBlowdartCtrl p = load_payload<PayloadBlowdartCtrl>(inst);
        if ((p.flags_bits & PayloadBlowdartCtrl::FLAG_IS_COPY) != 0) return false;
        const ActionBatchBHostOps* b = batch_b_ops(env);
        if (b != nullptr && b->entity_is_projectile != nullptr
            && instigator_id != INVALID_ENTITY_ID
            && b->entity_is_projectile(env.host->ctx, instigator_id)) {
            const int32_t po = b->entity_projectile_owner_id != nullptr
                                   ? b->entity_projectile_owner_id(env.host->ctx, instigator_id)
                                   : INVALID_ENTITY_ID;
            return po == p.thrower;
        }
        return p.thrower == instigator_id;
    }
    if (inst.class_type == ACT_BLOWDART_GOBLIN_EVO_DAMAGE) {
        // BlowdartDamageRun.java:128-130 @ c82e2d0f: copy(instigator).getThrower() == thrower
        const PayloadBlowdartDmg p = load_payload<PayloadBlowdartDmg>(inst);
        if (env.host != nullptr && env.host->tables != nullptr) {
            const GameTables& tables = *env.host->tables;
            int32_t ctrl_act = field_action_ref(tables, inst.action_id, H_ACTION_TO_GET_DATA_FROM);
            if (ctrl_act == INVALID_ROW_INDEX) {
                ctrl_act = field_action_ref(tables, inst.action_id, H_ACTION_TO_TAKE_DATA_FROM);
            }
            PayloadBlowdartCtrl copy{};
            if (blowdart_dmg_find_copy(env, instigator_id, ctrl_act, copy)) {
                return copy.thrower == p.thrower;
            }
        }
        return p.thrower == instigator_id;
    }
    return true;
}

void b_on_retrigger(
    ActionHolder& holder, const ActionEnv& env, ActionInstance& inst, int32_t instigator_id) noexcept {
    if (env.host == nullptr || env.host->tables == nullptr) return;
    const GameTables& tables = *env.host->tables;
    switch (inst.class_type) {
        case ACT_TAUNT: {
            // TauntRun.java:314-330: forced = cause.areaEffectParent()
            const int32_t parent_id = (instigator_id != INVALID_ENTITY_ID && env.host->entity_aoe_parent_id != nullptr)
                                          ? env.host->entity_aoe_parent_id(env.host->ctx, instigator_id)
                                          : INVALID_ENTITY_ID;
            PayloadTaunt p = load_payload<PayloadTaunt>(inst);
            if (parent_id == INVALID_ENTITY_ID || parent_id == p.forced_id) {
                break;
            }
            p.forced_id = parent_id;
            p.falloff_ms = tables.action_field_int(inst.action_id, H_FALLOFF_DELAY, 0);
            taunt_arm(tables, env.host, batch_b_ops(env), holder.owner_entity_id, inst, p);
            store_payload(inst, p);
            break;
        }
        case ACT_AIR_TO_GROUND: {
            // Exact port of AirToGroundRun.java:303-315 (retrigger)
            PayloadAirToGround p = load_payload<PayloadAirToGround>(inst);
            const int32_t t = tables.action_field_int(inst.action_id, H_TRANSITION_DURATION, 200);
            const int32_t total = tables.action_field_int(inst.action_id, H_TOTAL_DURATION, 1000);
            if (p.phase == 0) {
                p.counter = total;
            } else if (p.phase == 2) {
                p.counter = wrap_sub(total, t);
            } else if (p.phase == 3) {
                p.counter = wrap_sub(t, p.counter);
                p.phase = 1;
            }
            store_payload(inst, p);
            break;
        }
        case ACT_SKELETON_BARREL_POP_BALLOON:
            pop_balloons_retrigger(holder, env, inst);
            break;
        // Note: GiantBufferBuff.java:282-423 does NOT override retrigger() (inherits no-op).
        case ACT_GIANT_BUFFER_BUFF_VISUAL: {
            PayloadGiantBufferVisual p = load_payload<PayloadGiantBufferVisual>(inst);
            p.remaining_ms = tables.action_field_int(inst.action_id, H_ADDED_DMG_MERGE_DURATION, 0);
            store_payload(inst, p);
            const int32_t add_act = field_action_ref(tables, inst.action_id, H_ON_ADDED_DMG_ACTION);
            if (add_act != INVALID_ROW_INDEX) {
                holder.schedule(env, add_act, ACTION_OWN_DELAY, false, instigator_id, inst.context_id);
            }
            break;
        }
        case ACT_BLOWDART_GOBLIN_EVO_CONTROLLER:
            blowdart_ctrl_retrigger(holder, env, inst, instigator_id);
            break;
        case ACT_BLOWDART_GOBLIN_EVO_DAMAGE:
            blowdart_dmg_retrigger(holder, env, inst, instigator_id);
            break;
        case ACT_MEGA_MINION_HERO_ABILITY: {
            PayloadMegaMinion p = load_payload<PayloadMegaMinion>(inst);
            p.warp_requested = 1;
            store_payload(inst, p);
            break;
        }
        default:
            break;
    }
}

void b_on_object_left(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst, int32_t left_id) noexcept {
    switch (inst.class_type) {
        case ACT_CHEF_TOWER: {
            PayloadChefCooking p = load_payload<PayloadChefCooking>(inst);
            if (p.target_id == left_id) {
                p.target_id = -1;
                store_payload(inst, p);
            }
            break;
        }
        case ACT_TAUNT: {
            // TauntRun.java:337-348
            PayloadTaunt p = load_payload<PayloadTaunt>(inst);
            if (p.forced_id == left_id) {
                p.forced_id = INVALID_ENTITY_ID;
                store_payload(inst, p);
                if (env.host != nullptr && env.host->tables != nullptr) {
                    taunt_drop(*env.host->tables, env.host, batch_b_ops(env), holder.owner_entity_id, inst);
                }
            }
            break;
        }
        case ACT_HUNTER_NET_ATTACK: {
            // Exact port of HunterNetAttack.java:206-210 (objectLeft)
            PayloadHunterNet p = load_payload<PayloadHunterNet>(inst);
            if (p.target_id == left_id) {
                p.target_id = INVALID_ENTITY_ID;
                store_payload(inst, p);
            }
            break;
        }
        case ACT_SPAWN_GUARD: {
            // Exact port of SpawnGuard.java:170-174 (GuardRun.objectLeft)
            PayloadSpawnGuard p = load_payload<PayloadSpawnGuard>(inst);
            if (p.is_guard_run != 0 && p.area_id == left_id) {
                p.area_id = INVALID_ENTITY_ID;
                store_payload(inst, p);
            }
            break;
        }
        case ACT_GOBLIN_HUT_LIFE_STATE: {
            PayloadGoblinHut p = load_payload<PayloadGoblinHut>(inst);
            if (p.target_id == left_id) {
                p.lost = 1;
                store_payload(inst, p);
            }
            break;
        }
        case ACT_BLOWDART_GOBLIN_EVO_CONTROLLER: {
            // BlowdartControllerRun.java:232-237 @ c82e2d0f: mark throwerGone AND remove leftId from areas
            PayloadBlowdartCtrl p = load_payload<PayloadBlowdartCtrl>(inst);
            bool changed = false;
            if (p.thrower == left_id) {
                p.flags_bits |= PayloadBlowdartCtrl::FLAG_THROWER_GONE;
                changed = true;
            }
            for (int32_t i = 0; i < p.area_count; ++i) {
                if (p.areas[i] == left_id) {
                    for (int32_t j = i; j + 1 < p.area_count; ++j) {
                        p.areas[j] = p.areas[j + 1];
                    }
                    --p.area_count;
                    changed = true;
                    break;
                }
            }
            if (changed) {
                store_payload(inst, p);
            }
            break;
        }
        case ACT_MUSKETEER_SNIPE: {
            // MusketeerSnipe.java:344-351 @ c82e2d0f
            PayloadMusketeerSnipe p = load_payload<PayloadMusketeerSnipe>(inst);
            if (p.held_id == left_id) {
                p.held_id = INVALID_ENTITY_ID;
                p.candidate_id = INVALID_ENTITY_ID;
                store_payload(inst, p);
            } else if (p.candidate_id == left_id) {
                p.candidate_id = INVALID_ENTITY_ID;
                store_payload(inst, p);
            }
            break;
        }
        case ACT_SET_INDICATOR_ON_TARGET: {
            // Exact SetIndicatorOnTarget.java:312-321
            PayloadSetIndicator p = load_payload<PayloadSetIndicator>(inst);
            if (p.target_id == left_id) {
                if (env.host != nullptr && env.host->tables != nullptr) {
                    const int32_t died_act = field_action_ref(*env.host->tables, inst.action_id, H_ON_TARGET_DIED_ACTION);
                    if (died_act != INVALID_ROW_INDEX) {
                        holder.schedule(env, died_act, ACTION_OWN_DELAY, false, holder.owner_entity_id, INVALID_CONTEXT_ID);
                    }
                }
                p.target_id = INVALID_ENTITY_ID;
                store_payload(inst, p);
            }
            break;
        }
        case ACT_MEGA_MINION_HERO_ABILITY: {
            PayloadMegaMinion p = load_payload<PayloadMegaMinion>(inst);
            if (p.target_id == left_id) {
                p.target_id = INVALID_ENTITY_ID;
                store_payload(inst, p);
            }
            break;
        }
        case ACT_WARP_CHARACTER: {
            if (inst.sub_state == 1) {
                PayloadWarpFlight p = load_payload<PayloadWarpFlight>(inst);
                if (p.target_id == left_id) {
                    p.target_id = INVALID_ENTITY_ID;
                    store_payload(inst, p);
                }
            }
            break;
        }
        case ACT_BARB_BARREL_HERO_RE_ROLL: {
            // BarbReRollRun.java:195-223
            PayloadBarbReRoll p = load_payload<PayloadBarbReRoll>(inst);
            if (p.projectile_id == left_id) {
                const ActionHostOps* host = env.host;
                const ActionBatchBHostOps* b = batch_b_ops(env);
                const int32_t owner_id = holder.owner_entity_id;
                const int32_t defl = (b != nullptr && b->entity_projectile_deflections != nullptr && host != nullptr)
                                         ? b->entity_projectile_deflections(host->ctx, left_id)
                                         : 0;
                const bool turned = (defl >= 1 && (defl & 1) != 0);
                p.projectile_id = INVALID_ENTITY_ID;
                store_payload(inst, p);
                if (host != nullptr && host->tables != nullptr) {
                    const GameTables& tables = *host->tables;
                    const int32_t end_act = field_action_ref(tables, inst.action_id, H_ON_REROLL_END_ACTION);
                    if (end_act != INVALID_ROW_INDEX) {
                        holder.schedule(env, end_act, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
                    }
                    if (turned) {
                        const int32_t defl_act = field_action_ref(tables, inst.action_id, H_ON_DEFLECTED_ACTION);
                        if (defl_act != INVALID_ROW_INDEX) {
                            const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
                            const int32_t opp_king = (b != nullptr && b->side_king_tower != nullptr)
                                                         ? b->side_king_tower(host->ctx, (side & 1) == 0 ? 1 : 0)
                                                         : INVALID_ENTITY_ID;
                            holder.schedule(env, defl_act, ACTION_OWN_DELAY, false, opp_king, INVALID_CONTEXT_ID);
                        }
                    }
                    const int32_t dep_dur = tables.action_field_int(inst.action_id, H_DEPLOY_DURATION, 0);
                    if (b != nullptr && b->set_deploy_countdown != nullptr) {
                        b->set_deploy_countdown(host->ctx, owner_id, dep_dur, dep_dur >= 1);
                    }
                    if (b != nullptr && b->set_facing != nullptr) {
                        const int32_t side = host->entity_side ? host->entity_side(host->ctx, owner_id) : 0;
                        const int32_t sign = (side & 1) == 0 ? 1 : -1;
                        b->set_facing(host->ctx, owner_id, 0, sign * 256);
                    }
                }
            }
            break;
        }
        case ACT_MEGA_KNIGHT_UPPERCUT: {
            // Exact port of UppercutRun.java:290-296 @ c82e2d0f
            PayloadUppercut p = load_payload<PayloadUppercut>(inst);
            if (p.target_id == left_id) {
                p.target_id = INVALID_ENTITY_ID;
                store_payload(inst, p);
            }
            break;
        }
        case ACT_RAMPING_BEAM_ATTACK: {
            PayloadRampingBeam p = load_payload<PayloadRampingBeam>(inst);
            for (int32_t k = 0; k < PayloadRampingBeam::MAX_BEAMS; ++k) {
                if (p.target_id[k] == left_id) {
                    p.target_id[k] = INVALID_ENTITY_ID;
                    p.stage[k] = 0;
                    p.stage_timer_ms[k] = 0;
                    p.hit_timer_ms[k] = 0;
                }
            }
            store_payload(inst, p);
            break;
        }
        default:
            break;
    }
}

void b_on_child_spawned(ActionInstance& inst, int32_t child_id) noexcept {
    if (inst.class_type == ACT_GOBLINSTEIN_ABILITY) {
        PayloadGoblinstein p = load_payload<PayloadGoblinstein>(inst);
        if (p.connected_id == INVALID_ENTITY_ID) {
            p.connected_id = child_id;
            p.state = 1; // WAITING
            store_payload(inst, p);
        }
    }
}

void b_on_reference_stored(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst, int32_t ref_id) noexcept {
    // MusketeerSnipe.java:336-341 @ c82e2d0f
    if (inst.class_type == ACT_MUSKETEER_SNIPE) {
        const PayloadMusketeerSnipe p = load_payload<PayloadMusketeerSnipe>(inst);
        if (ref_id != INVALID_ENTITY_ID && ref_id == p.held_id) {
            return;
        }
        if (env.host != nullptr && env.host->set_attack_sequence_index != nullptr) {
            env.host->set_attack_sequence_index(env.host->ctx, holder.owner_entity_id, 0, true);
        }
    }
}

void b_on_damage_heard(
    ActionHolder& holder, const ActionEnv& env, ActionInstance& inst, DamageHeard& hit) noexcept {
    if (inst.class_type == ACT_COUNTER) {
        counter_damage_heard(holder, env, inst, hit, true);
    } else if (inst.class_type == ACT_DAMAGE_REACTION) {
        counter_damage_heard(holder, env, inst, hit, false);
    }
}

void b_on_attack_ended(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    if (env.host == nullptr || env.host->tables == nullptr) return;
    const ActionHostOps* host = env.host;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;

    switch (inst.class_type) {
        case ACT_BERSERK: {
            const int32_t before = (b != nullptr && b->entity_atk_seq_index != nullptr)
                                       ? b->entity_atk_seq_index(host->ctx, owner_id)
                                       : 0;
            if (host->set_attack_sequence_index != nullptr) {
                host->set_attack_sequence_index(host->ctx, owner_id, before > 0 ? 0 : before + 1, true);
            }
            break;
        }
        case ACT_BURST_ATTACK:
            burst_attack_ended(tables, inst);
            break;
        case ACT_GHOST_EVO_ACTION:
            ghost_evo_attack_ended(holder, env, inst);
            break;
        case ACT_GIANT_BUFFER_BUFF: {
            // Exact port of GiantBufferBuff.java:365-383 @ c82e2d0f (counts during both RUNNING and FINISHING phases!)
            PayloadGiantBufferBuff p = load_payload<PayloadGiantBufferBuff>(inst);
            if (p.on_projectile != 0) break;
            const int32_t limit = tables.action_field_int(inst.action_id, H_ATTACK_AMOUNT, 0);
            const int32_t before = p.counter;
            p.counter = before + 1;
            if (limit > 0 && before == limit - 2) {
                std::string_view rname{};
                if (b != nullptr && b->entity_row_name_sid != nullptr) {
                    rname = tables.str(b->entity_row_name_sid(host->ctx, owner_id));
                } else if (b != nullptr && b->entity_unit_id != nullptr) {
                    const int32_t uid = b->entity_unit_id(host->ctx, owner_id);
                    if (uid >= 0 && static_cast<size_t>(uid) < tables.units.size()) {
                        rname = tables.str(tables.units[static_cast<size_t>(uid)].name);
                    }
                }
                if (rname.find("Berserker") != std::string_view::npos && host->set_attack_sequence_index != nullptr) {
                    host->set_attack_sequence_index(host->ctx, owner_id, 2, true);
                }
            } else if (limit > 0 && p.counter >= limit) {
                const int32_t amt_act = field_action_ref(tables, inst.action_id, H_ATTACK_AMOUNT_ACTION);
                if (amt_act != INVALID_ROW_INDEX) {
                    holder.schedule(env, amt_act, ACTION_OWN_DELAY, false, owner_id, INVALID_CONTEXT_ID);
                }
                p.counter = 0;
            }
            p.hit_count = 0;
            store_payload(inst, p);
            break;
        }
        case ACT_MUSKETEER_SNIPE: {
            // Exact port of MusketeerSnipe.java:312-333 @ c82e2d0f
            PayloadMusketeerSnipe p = load_payload<PayloadMusketeerSnipe>(inst);
            if (p.held_id == INVALID_ENTITY_ID) break;
            if (host->raise_watched_tags != nullptr) {
                host->raise_watched_tags(host->ctx, owner_id, tables.entity_flags.lock_target);
            }
            --p.rounds;
            if (p.rounds == 0) {
                p.held_id = INVALID_ENTITY_ID;
                if (b != nullptr && b->set_reference != nullptr) {
                    b->set_reference(host->ctx, owner_id, INVALID_ENTITY_ID, false, false, false, true);
                }
                if (host->set_attack_sequence_index != nullptr) {
                    host->set_attack_sequence_index(host->ctx, owner_id, 0, false);
                }
            }
            store_payload(inst, p);
            break;
        }
        default:
            break;
    }
}

int32_t b_on_offer_buff(const ActionInstance& inst, int32_t buff_id) noexcept {
    if (inst.class_type == ACT_LUMBERJACK_GHOST_WAIT_UNTIL_LOOSE_BUFF) {
        PayloadLumberjackGhostWait p = load_payload<PayloadLumberjackGhostWait>(inst);
        if (p.buff_override_id != INVALID_ROW_INDEX && buff_id == p.buff_override_id) {
            p.armed = 1;
            store_payload(const_cast<ActionInstance&>(inst), p);
            return p.buff_consider_id != INVALID_ROW_INDEX ? p.buff_consider_id : buff_id;
        }
    }
    return buff_id;
}

void b_on_ability_paid(
    ActionHolder& holder, const ActionEnv& env, ActionInstance& inst, int32_t unit_id) noexcept {
    if (unit_id != INVALID_ENTITY_ID && unit_id != holder.owner_entity_id) return;
    switch (inst.class_type) {
        case ACT_GIANT_BUFFER_COLLECT_FRIENDS: {
            PayloadCollectFriends p = load_payload<PayloadCollectFriends>(inst);
            p.state = 3; // FIRING
            store_payload(inst, p);
            break;
        }
        case ACT_GOBLINSTEIN_ABILITY: {
            // Only used by standalone unit tests without a followed doctor entity
            const ActionBatchBHostOps* b = batch_b_ops(env);
            const int32_t follow_id = (b != nullptr && b->entity_follow_id != nullptr)
                ? b->entity_follow_id(env.host->ctx, holder.owner_entity_id)
                : INVALID_ENTITY_ID;
            if (follow_id == INVALID_ENTITY_ID) {
                PayloadGoblinstein p = load_payload<PayloadGoblinstein>(inst);
                if (p.state == 1) {
                    p.hit_timer_ms = -1;
                    p.action_timer_ms = -1;
                    p.state = 2; // CASTING
                    store_payload(inst, p);
                }
            }
            break;
        }
        case ACT_MEGA_MINION_HERO_ABILITY: {
            PayloadMegaMinion p = load_payload<PayloadMegaMinion>(inst);
            p.warp_requested = 1;
            store_payload(inst, p);
            break;
        }
        default:
            (void)env;
            break;
    }
}

void b_on_owner_leaving(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    if (env.host == nullptr || env.host->tables == nullptr) return;
    if (inst.class_type == ACT_GOBLINSTEIN_ABILITY) {
        goblinstein_owner_leaving(holder, env, inst);
    } else if (inst.class_type == ACT_TAUNT) {
        taunt_end(*env.host->tables, env.host, batch_b_ops(env), holder.owner_entity_id, inst);
    } else if (inst.class_type == ACT_TARGET_INDICATOR_ATTACK) {
        PayloadTargetIndicator p = load_payload<PayloadTargetIndicator>(inst);
        target_indicator_end_attacks(env.host, batch_b_ops(env), p);
        store_payload(inst, p);
    }
}

void b_on_stop(ActionHolder& holder, const ActionEnv& env, ActionInstance& inst) noexcept {
    if (env.host == nullptr || env.host->tables == nullptr) return;
    const GameTables& tables = *env.host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    switch (inst.class_type) {
        case ACT_TAUNT:
            taunt_drop(tables, env.host, b, holder.owner_entity_id, inst);
            break;
        case ACT_TARGET_INDICATOR_ATTACK: {
            PayloadTargetIndicator p = load_payload<PayloadTargetIndicator>(inst);
            target_indicator_end_attacks(env.host, b, p);
            const TagMask stop_tags = action_field_tag_mask(tables, inst.action_id, H_STOP_INDICATION_TAGS);
            if (!stop_tags.empty()) {
                inst.add_tags(stop_tags);
            }
            inst.finish();
            store_payload(inst, p);
            break;
        }
        case ACT_RUN_ACTION_LIST_ON_OBJECTS_IN_SHAPE_WITH_PRIO:
            // Exact crforge ShapeSelector.java: stop() does nothing
            break;
        case ACT_ARC_PULL_TO_POSITION: {
            inst.finish();
            const int32_t int_act = field_action_ref(tables, inst.action_id, H_ON_PULL_INTERRUPTED_ACTION);
            if (int_act != INVALID_ROW_INDEX) {
                holder.schedule(env, int_act, ACTION_OWN_DELAY, false, holder.owner_entity_id, inst.context_id);
            }
            break;
        }
        default:
            inst.finish();
            break;
    }
}

static const ActionBatchBDispatcher g_batch_b_table = {
    &b_on_scheduled,
    &b_on_start,
    &b_on_start_listed,
    &b_on_update,
    &b_on_same_run,
    &b_on_retrigger,
    &b_on_object_left,
    &b_on_child_spawned,
    &b_on_reference_stored,
    &b_on_damage_heard,
    &b_on_attack_ended,
    &b_on_offer_buff,
    &b_on_ability_paid,
    &b_on_owner_leaving,
    &b_on_stop,
};

} // namespace

// ============================================================================
// Public Batch B Registration & Specialized BattleWorld Hooks
// ============================================================================

const ActionBatchBDispatcher* actions_batch_b_dispatcher() noexcept {
    return &g_batch_b_table;
}

void register_actions_batch_b() noexcept {
    set_batch_b_dispatcher(&g_batch_b_table);
}

bool actions_batch_b_is_handled(int32_t class_type) noexcept {
    return is_batch_b_action(class_type);
}

// BattleWorld hook: invoke when Goblinstein's connected peer dies (triggers DeathAreaEffectData)
void actions_batch_b_goblinstein_peer_left(
    ActionHolder& holder, const ActionEnv& env, int32_t left_id) noexcept {
    if (env.host == nullptr || env.host->storage_pool == nullptr) return;
    ActionStoragePool& sp = *env.host->storage_pool;
    for (int32_t i = 0; i < holder.running_count; ++i) {
        ActionInstance& r = holder.running_at(sp, i);
        if (!r.is_finished() && r.class_type == ACT_GOBLINSTEIN_ABILITY) {
            goblinstein_object_left(holder, env, r, left_id);
        }
    }
}

// BattleWorld hook: whether holder carries any active hit-listening action
// Ported from crforge WorldEntity.java:902-908 @ c82e2d0f
bool actions_batch_b_has_hit_listeners(const ActionHolder& holder, const ActionStoragePool& sp, bool is_king) noexcept {
    for (int32_t i = 0; i < holder.running_count; ++i) {
        // Exact port of WorldEntity.java:902-985: finished runs still listed in running() remain active until next runPass
        const ActionInstance& r = holder.running_at(sp, i);
        switch (r.class_type) {
            case ACT_GIANT_BUFFER_BUFF: {
                if (!is_king) {
                    PayloadGiantBufferBuff p = load_payload<PayloadGiantBufferBuff>(r);
                    if (p.on_projectile == 0) return true;
                }
                break;
            }
            case ACT_BERSERK:
                if (!is_king) return true;
                break;
            case ACT_GHOST_EVO_ACTION:
            case ACT_BURST_ATTACK:
            case ACT_MUSKETEER_SNIPE:
                if (!is_king) return true;
                break;
            default:
                break;
        }
    }
    return false;
}

// BattleWorld hook: damage modifier for GiantBufferBuff & ExecutionerEvoProjectile
int32_t actions_batch_b_listened_damage(
    ActionHolder& holder, const ActionEnv& env,
    int32_t base_damage, int32_t hit_id, bool crown_tower, int32_t target_id) noexcept {
    if (env.host == nullptr || env.host->tables == nullptr || env.host->storage_pool == nullptr) return base_damage;
    const ActionHostOps* host = env.host;
    ActionStoragePool& sp = *host->storage_pool;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t owner_id = holder.owner_entity_id;
    int32_t dmg = base_damage;

    // Reverse order matches ProjectileEntity / CharacterEntity run iteration (last down)
    // Exact port of WorldEntity.java:910-978 & ProjectileEntity.java:1620-1635: includes finished runs still listed!
    for (int32_t i = holder.running_count - 1; i >= 0; --i) {
        ActionInstance& r = holder.running_at(sp, i);
        if (r.class_type == ACT_GIANT_BUFFER_BUFF) {
            // GiantBufferBuff.java:348-354, 412-421 @ c82e2d0f: only fires on completing hit (counter == attackAmount - 1)
            PayloadGiantBufferBuff p = load_payload<PayloadGiantBufferBuff>(r);
            const int32_t limit = tables.action_field_int(r.action_id, H_ATTACK_AMOUNT, 0);
            if (dmg < 1 || hit_id == 0 || (limit > 0 && p.counter != limit - 1)) {
                continue;
            }
            if (!list_contains_i32(p.hit_ids, p.hit_count, hit_id) && p.hit_count < PayloadGiantBufferBuff::MAX_HITS) {
                p.hit_ids[p.hit_count++] = hit_id;
                store_payload(r, p);
            }
            const int32_t raw_add = crown_tower
                                        ? tables.action_field_int(r.action_id, H_ADDED_CROWN_TOWER_DAMAGE, 0)
                                        : tables.action_field_int(r.action_id, H_ADDED_DAMAGE, 0);
            std::string_view rname{};
            if (b != nullptr && b->entity_row_name_sid != nullptr) {
                rname = tables.str(b->entity_row_name_sid(host->ctx, owner_id));
            } else if (b != nullptr && b->entity_unit_id != nullptr) {
                const int32_t uid = b->entity_unit_id(host->ctx, owner_id);
                if (uid >= 0 && static_cast<size_t>(uid) < tables.units.size()) {
                    rname = tables.str(tables.units[static_cast<size_t>(uid)].name);
                }
            }
            const int32_t mul = giant_buffer_multiplier(tables, r.action_id, rname);
            const int32_t product = static_cast<int32_t>(
                static_cast<int64_t>(raw_add) * static_cast<int64_t>(mul));
            const int32_t val = fixed::div(product, 1000);
            const int32_t scaled = scale_card_damage(tables, val, p.packed_level, p.rarity_id);
            dmg = wrap_add(dmg, scaled);
        } else if (r.class_type == ACT_EXECUTIONER_EVO_PROJECTILE) {
            // Exact port of ExecutionerRun.java:77-94 @ c82e2d0f
            PayloadExecutioner p = load_payload<PayloadExecutioner>(r);
            p.last_hit_id = hit_id;
            store_payload(r, p);
            if (target_id != INVALID_ENTITY_ID && b != nullptr) {
                const int32_t sx = b->entity_projectile_start_x ? b->entity_projectile_start_x(host->ctx, owner_id) : 0;
                const int32_t sy = b->entity_projectile_start_y ? b->entity_projectile_start_y(host->ctx, owner_id) : 0;
                const int32_t tx = host->entity_x ? host->entity_x(host->ctx, target_id) : sx;
                const int32_t ty = host->entity_y ? host->entity_y(host->ctx, target_id) : sy;
                const int32_t tr = b->entity_radius ? b->entity_radius(host->ctx, target_id) : 0;
                const int32_t edge = wrap_sub(fixed::guarded_distance(wrap_sub(tx, sx), wrap_sub(ty, sy)), tr);
                const int32_t strong_r = tables.action_field_int(r.action_id, H_STRONG_DAMAGE_RANGE, 0);
                const int32_t base_d = (edge < strong_r)
                                           ? tables.action_field_int(r.action_id, H_STRONG_DAMAGE, 0)
                                           : tables.action_field_int(r.action_id, H_DAMAGE, 0);
                dmg = scale_card_damage(tables, base_d, p.packed_level, p.rarity_id);
            }
        }
    }
    return dmg;
}

// BattleWorld hook: Executioner Evo strong-hit pushback & StrongHitAction
// Exact port of ExecutionerRun.java:104-128 @ c82e2d0f
void actions_batch_b_executioner_hit(
    ActionHolder& proj_holder, const ActionEnv& env,
    int32_t target_id, int32_t hit_id) noexcept {
    if (env.host == nullptr || env.host->tables == nullptr || env.host->storage_pool == nullptr) return;
    const ActionHostOps* host = env.host;
    ActionStoragePool& sp = *host->storage_pool;
    const GameTables& tables = *host->tables;
    const ActionBatchBHostOps* b = batch_b_ops(env);
    const int32_t proj_id = proj_holder.owner_entity_id;
    if (b == nullptr || target_id == INVALID_ENTITY_ID) return;

    for (int32_t i = proj_holder.running_count - 1; i >= 0; --i) {
        ActionInstance& r = proj_holder.running_at(sp, i);
        if (r.is_finished() || r.class_type != ACT_EXECUTIONER_EVO_PROJECTILE) continue;
        const PayloadExecutioner p = load_payload<PayloadExecutioner>(r);
        if (p.last_hit_id != hit_id) continue;
        const int32_t sx = b->entity_projectile_start_x ? b->entity_projectile_start_x(host->ctx, proj_id) : 0;
        const int32_t sy = b->entity_projectile_start_y ? b->entity_projectile_start_y(host->ctx, proj_id) : 0;
        const int32_t tx = host->entity_x ? host->entity_x(host->ctx, target_id) : sx;
        const int32_t ty = host->entity_y ? host->entity_y(host->ctx, target_id) : sy;
        const int32_t tr = b->entity_radius ? b->entity_radius(host->ctx, target_id) : 0;
        const int32_t edge = wrap_sub(fixed::guarded_distance(wrap_sub(tx, sx), wrap_sub(ty, sy)), tr);
        const int32_t strong_r = tables.action_field_int(r.action_id, H_STRONG_DAMAGE_RANGE, 0);
        if (edge >= strong_r) continue;

        const int32_t s_act = field_action_ref(tables, r.action_id, H_STRONG_HIT_ACTION);
        if (s_act != INVALID_ROW_INDEX && host->holder_of != nullptr) {
            if (ActionHolder* th = host->holder_of(host->ctx, target_id)) {
                th->schedule(env, s_act, 0, false, target_id, INVALID_CONTEXT_ID);
            }
        }
        const int32_t proj_row = b->entity_projectile_row_id ? b->entity_projectile_row_id(host->ctx, proj_id) : INVALID_ROW_INDEX;
        int32_t pingpong = 0;
        if (proj_row >= 0 && static_cast<size_t>(proj_row) < tables.projectiles.size()) {
            pingpong = tables.projectiles[static_cast<size_t>(proj_row)].pingpong_visual_time_ms;
        }
        const int32_t pp_time = b->entity_projectile_pingpong_time_ms
                                    ? b->entity_projectile_pingpong_time_ms(host->ctx, proj_id)
                                    : 0;
        const int32_t half = wrap_add(pingpong, pingpong < 0 ? 1 : 0) >> 1;
        if (pp_time < half) {
            const int32_t pb = tables.action_field_int(r.action_id, H_FIRST_STRONG_HIT_PUSHBACK, 0);
            if (pb > 0 && b->axe_push != nullptr) {
                b->axe_push(host->ctx, proj_id, target_id, sx, sy, pb, hit_id);
            }
        }
    }
}

// BattleWorld hook: copy GiantBufferBuff onto a newly launched projectile
// Exact port of GiantBufferBuff.java:393-405 & ProjectileEntity.java:1639-1652 @ c82e2d0f:
// both character shooters AND enchanted parent projectiles hand copies to spawned projectiles!
void actions_batch_b_projectile_registered(
    const ActionHolder& shooter_holder, ActionHolder& proj_holder, const ActionEnv& env) noexcept {
    if (env.host == nullptr || env.host->tables == nullptr || env.host->storage_pool == nullptr) return;
    const GameTables& tables = *env.host->tables;
    const ActionStoragePool& sp = *env.host->storage_pool;
    for (int32_t i = shooter_holder.running_count - 1; i >= 0; --i) {
        const ActionInstance& r = shooter_holder.running_at(sp, i);
        if (r.class_type == ACT_GIANT_BUFFER_BUFF) {
            PayloadGiantBufferBuff p = load_payload<PayloadGiantBufferBuff>(r);
            const int32_t limit = tables.action_field_int(r.action_id, H_ATTACK_AMOUNT, 0);
            if (limit > 0 && p.counter != limit - 1) continue;
            // Exact port of GiantBufferBuff.java:397-404: construct a FRESH unfinished Run copy
            // (do NOT copy r.finished from a shooter run that already finished on the same tick!).
            ActionInstance copy{};
            copy.action_id = r.action_id;
            copy.class_type = r.class_type;
            copy.tags = r.tags;
            copy.context_id = INVALID_CONTEXT_ID;
            p.on_projectile = 1;
            p.source_id = shooter_holder.owner_entity_id;
            p.phase = 1;
            p.hit_count = 0;
            store_payload(copy, p);
            proj_holder.list(env, copy);
        }
    }
}

// BattleWorld hook: Blowdart Evo special dart projectile override
// Ported line-for-line from crforge BlowdartDartSelectRun.java:52-78 @ c82e2d0f
int32_t actions_batch_b_blowdart_select_projectile(
    const ActionHolder& shooter_holder, const ActionEnv& env,
    int32_t default_proj_id, int32_t target_id) noexcept {
    if (env.host == nullptr || env.host->tables == nullptr || env.host->storage_pool == nullptr) return default_proj_id;
    const ActionHostOps* host = env.host;
    ActionStoragePool& sp = *host->storage_pool;
    const GameTables& tables = *host->tables;
    if (target_id == INVALID_ENTITY_ID || host->holder_of == nullptr) return default_proj_id;

    for (int32_t i = 0; i < shooter_holder.running_count; ++i) {
        const ActionInstance& r = shooter_holder.running_at(sp, i);
        if (r.is_finished() || r.class_type != ACT_BLOWDART_GOBLIN_EVO_DART_SELECT) continue;
        const int32_t spec = field_proj_ref(tables, r.action_id, H_SPECIAL_PROJECTILE);
        if (spec == INVALID_ROW_INDEX) continue;
        const int32_t ctrl_act = field_action_ref(tables, r.action_id, H_ACTION_TO_TAKE_DATA_FROM);
        ActionHolder* target_holder = host->holder_of(host->ctx, target_id);
        if (target_holder == nullptr || ctrl_act == INVALID_ROW_INDEX) {
            return spec;
        }
        const PayloadBlowdartSelect sp_pay = load_payload<PayloadBlowdartSelect>(r);
        const int32_t cause_id = sp_pay.cause_id != INVALID_ENTITY_ID ? sp_pay.cause_id : shooter_holder.owner_entity_id;
        ActionInstance* found_ctrl = nullptr;
        for (int32_t j = 0; j < target_holder->running_count; ++j) {
            ActionInstance& cr = target_holder->running_at(sp, j);
            if (cr.class_type == ACT_BLOWDART_GOBLIN_EVO_CONTROLLER && cr.action_id == ctrl_act) {
                PayloadBlowdartCtrl cp = load_payload<PayloadBlowdartCtrl>(cr);
                if ((cp.flags_bits & PayloadBlowdartCtrl::FLAG_IS_COPY) == 0 && cp.thrower == cause_id) {
                    found_ctrl = &cr;
                    break;
                }
            }
        }
        if (found_ctrl == nullptr) {
            // BlowdartDartSelectRun.java:68-73: no controller of this thrower on target -> schedule one, throw special
            target_holder->schedule(env, ctrl_act, ACTION_OWN_DELAY, false, shooter_holder.owner_entity_id, INVALID_CONTEXT_ID);
            return spec;
        }
        // BlowdartDartSelectRun.java:75-77: nextDartSpecial() then countDart()
        PayloadBlowdartCtrl cp = load_payload<PayloadBlowdartCtrl>(*found_ctrl);
        bool is_special = false;
        if (cp.maxed == 0) {
            const ActionField* cf = tables.find_action_field(ctrl_act, H_STACK_AMOUNT_CHECKS);
            if (cf != nullptr && cf->type == AFT_INT_LIST && cp.stack >= 0 && cp.stack < cf->val_b) {
                const int32_t* checks = tables.ints_ptr(Slice{cf->val_a, cf->val_b});
                is_special = (wrap_add(cp.darts, 1) >= checks[cp.stack]);
            }
        }
        cp.darts = wrap_add(cp.darts, 1);
        blowdart_ctrl_stack_step(host, tables, ctrl_act, cp);
        store_payload(*found_ctrl, cp);
        return is_special ? spec : default_proj_id;
    }
    return default_proj_id;
}

// BattleWorld hook: launch a flying WarpRun directly (used by MegaMinionHeroAbility or abilities)
void actions_batch_b_launch_flying_warp(
    ActionHolder& holder, const ActionEnv& env, int32_t warp_action_id,
    int32_t target_id, int32_t dest_x, int32_t dest_y, int32_t context_id) noexcept {
    launch_flying_warp_internal(holder, env, warp_action_id, target_id, dest_x, dest_y, context_id);
}

float tower_meter_v4(const ActionHolder& holder, const ActionStoragePool& storage,
                     bool chef) noexcept {
    for (int i = 0; i < holder.running_count; ++i) {
        const auto& inst = holder.running_at(storage, i);
        if (inst.is_finished()) continue;
        if (chef && inst.class_type == ACT_CHEF_TOWER) {
            const auto p = load_payload<PayloadChefCooking>(inst);
            return std::clamp(float(p.bar) / std::max(1, p.full), 0.f, 1.f);
        }
        if (!chef && inst.class_type == ACT_BURST_ATTACK) {
            const auto p = load_payload<PayloadBurstAttack>(inst);
            return std::clamp(float(p.charges) / 8.f, 0.f, 1.f);
        }
    }
    return -1.f;
}

bool rolling_motion_v4(const ActionHolder& holder, const ActionStoragePool& storage,
                       const GameTables& tables, int& x, int& y, int& speed) noexcept {
    for (int i = 0; i < holder.running_count; ++i) {
        const auto& inst = holder.running_at(storage, i);
        if (inst.is_finished() || inst.class_type != ACT_ROLLING_PROJECTILE) continue;
        const auto p = load_payload<PayloadRolling>(inst);
        x = p.dest_x;
        y = p.dest_y;
        speed = tables.action_field_int(inst.action_id, H_SPEED, 0);
        return true;
    }
    return false;
}

} // namespace crsim
