// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/{target,combat}/* @ c82e2d0f (https://github.com/voonhous/crforge)
// Also ports crforge core/src/main/java/org/crforge/core/battle/TargetLocks.java,
// battle/unit/CombatGate.java, pathfinding/index/ShapeTests.java,
// pathfinding/state/StateSetter.java @ c82e2d0f (https://github.com/voonhous/crforge)

#include "crsim/combat_target.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace crsim {

namespace {

inline bool str_equals(const char* a, const char* b) noexcept {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    return std::strcmp(a, b) == 0;
}

inline int32_t entry_reduction(int32_t amount, const DamageQueries& queries) noexcept {
    if (amount < 1 || !queries.target_has_buff_component) {
        return amount;
    }
    int32_t modified = queries.call_modify_damage(amount);
    return modified > 1 ? modified : 1;
}

inline int32_t scale_damage_percent(int32_t damage, int32_t percent) noexcept {
    int32_t scaled = fixed::div_or_zero(wrap_mul(percent, damage), 100);
    return scaled > 1 ? scaled : 1;
}

inline DamageResult damage_subtract(
    HitPoints& hit_points,
    int32_t damage,
    int32_t direction_x,
    int32_t direction_y,
    const DamageQueries& queries,
    bool ignore_holds,
    bool pierces_immunity) noexcept {
    if (!ignore_holds && queries.battle_ended) {
        return DamageResult::ended();
    }
    if (hit_points.hit_points < 1) {
        if (damage >= 1) {
            queries.call_hit_points_taken(damage);
        }
        return DamageResult::make(true, 0, false);
    }
    queries.call_before_subtraction();
    int32_t applied = 0;
    int32_t shield = hit_points.shield;
    if (shield >= 1) {
        applied = shield < damage ? shield : damage;
        int32_t rem = wrap_sub(shield, damage);
        hit_points.shield = rem > 0 ? rem : 0;
        damage = 0;
    } else {
        applied = damage;
    }
    hit_points.hit_points = wrap_sub(hit_points.hit_points, damage);
    if (hit_points.hit_points < 0) {
        applied = wrap_add(applied, hit_points.hit_points);
    }
    if (!pierces_immunity && queries.is_unkillable() && hit_points.hit_points < 1) {
        hit_points.hit_points = 1;
    }
    bool died = hit_points.hit_points < 1;
    if (died) {
        hit_points.last_hit_heading = fixed::angle_of_vector(direction_x, direction_y);
        if (hit_points.hit_points < 0) {
            hit_points.hit_points = 0;
        }
    }
    if (damage >= 1) {
        queries.call_hit_points_taken(damage);
    }
    return DamageResult::make(true, applied, died);
}

inline DamageResult damage_bookkeeping(
    HitPoints& hit_points,
    int32_t damage,
    int32_t dedupe_id,
    int32_t direction_x,
    int32_t direction_y,
    const DamageQueries& queries) noexcept {
    if (queries.damage_held || queries.is_untouchable()) {
        return DamageResult::nothing();
    }
    if (dedupe_id != 0) {
        if (hit_points.is_dedupe_listed(dedupe_id)) {
            hit_points.refresh_dedupe(dedupe_id, queries.battle_tick);
            return DamageResult::nothing();
        }
        hit_points.list_dedupe(dedupe_id, queries.battle_tick);
    }
    queries.call_hit_counted();
    return damage_subtract(hit_points, damage, direction_x, direction_y, queries, false, false);
}

inline DamageResult damage_impl(
    HitPoints& hit_points,
    int32_t damage,
    int32_t dedupe_id,
    int32_t direction_x,
    int32_t direction_y,
    const DamageQueries& queries,
    bool settled) noexcept {
    if (queries.damage_forbidden ||
        queries.immune ||
        queries.hidden ||
        queries.is_untouchable() ||
        damage < 1) {
        return DamageResult::nothing();
    }
    if (!settled && queries.target_has_buff_component) {
        int32_t modified = queries.call_modify_damage(damage);
        damage = modified > 1 ? modified : 1;
        int32_t extra = queries.call_extra_damage();
        if (extra > 0) {
            damage = wrap_add(damage, extra);
        }
        if (queries.attacker_has_buff_component) {
            damage = scale_damage_percent(damage, queries.attacker_damage_percent);
            if (queries.crown_tower_target) {
                damage = scale_damage_percent(damage, queries.attacker_crown_tower_percent);
            }
        }
    }
    damage = queries.call_heard(damage);
    if (damage == 0) {
        return DamageResult::nothing();
    }
    return damage_bookkeeping(hit_points, damage, dedupe_id, direction_x, direction_y, queries);
}

inline bool validator_accepted(
    const TargetingState& t, const TargetView* target, bool acceptance_flag) noexcept {
    return target->hit_points_present && target->accepts_attacker(t.owner, acceptance_flag);
}

inline bool pending_damage_rule(
    const TargetingState& t,
    const TargetView* target,
    const ValidatorQueries& queries,
    bool acceptance_flag) noexcept {
    int32_t amount = target->pending_damage_amount();
    int32_t duration = target->pending_damage_duration();
    if (amount == 0) {
        return validator_accepted(t, target, acceptance_flag);
    }
    bool hit_points_object = target->hit_points_present;
    bool not_buffed = true;
    if (target->buff_component_present) {
        bool holds = queries.pending_damage_buff_holds_fn != nullptr &&
                     queries.pending_damage_buff_holds_fn(queries.ctx, *target);
        not_buffed = !holds;
    }
    bool recent = false;
    bool keeps_attacker = false;
    bool already_committed = false;
    if (target->presence_flag()) {
        const TargetingConfig* target_cfg = target->config;
        keeps_attacker = target_cfg != nullptr && target_cfg->morph_keep_target;
        if (target_cfg != nullptr && target_cfg->life_time >= 1 && !target->building()) {
            keeps_attacker = true;
        }
        recent = queries.pending_damage_is_recent_fn != nullptr &&
                 queries.pending_damage_is_recent_fn(queries.ctx, *target, duration);
        int32_t committed = queries.committed_damage_fn != nullptr
            ? queries.committed_damage_fn(queries.ctx, *target, target->pending_damage_key)
            : 0;
        already_committed = committed <= amount;
    }
    if (!hit_points_object) {
        return validator_accepted(t, target, acceptance_flag);
    }
    bool accepted_pd = queries.pending_damage_accepted_fn != nullptr &&
                       queries.pending_damage_accepted_fn(queries.ctx, *target, amount);
    if (!accepted_pd) {
        return validator_accepted(t, target, acceptance_flag);
    }
    if (duration > t.globals.pending_damage_ignore_if_duration_less) {
        return validator_accepted(t, target, acceptance_flag);
    }
    bool keep = recent || keeps_attacker || !(not_buffed || already_committed);
    if (!keep) {
        return false;
    }
    return validator_accepted(t, target, acceptance_flag);
}

inline int32_t seed_distance_score(
    const TargetView* seed, int32_t unit_x, int32_t unit_y) noexcept {
    if (seed == nullptr) {
        return INT32_MAX_VAL;
    }
    return fixed::squared_distance(unit_x, unit_y, seed->x(), seed->y());
}

inline bool config_key_matches(const TargetView* candidate, const char* key) noexcept {
    if (candidate == nullptr || candidate->config == nullptr) {
        return false;
    }
    return str_equals(candidate->config->config_key, key);
}

inline void retarget_load(TargetingState& t, const TargetingConfig& cfg) noexcept {
    if (cfg.load_after_retarget) {
        if (t.attack_timer_ms >= 1) {
            t.clear_attack();
            t.load_timer_ms = cfg.load_time;
        }
        return;
    }
    if (cfg.load_first_hit) {
        if (t.attack_timer_ms >= 1) {
            int32_t credit = wrap_sub(cfg.load_time, t.attack_timer_ms);
            t.clear_attack();
            t.load_timer_ms = credit > 0 ? credit : 0;
        }
        return;
    }
    if (t.attack_timer_ms < 1 || cfg.hit_speed < 2) {
        return;
    }
    if (t.globals.attack_finish_time_ms < 1) {
        return;
    }
    if (t.visit_suspended || t.burst_progress_ms != 0 || cfg.override_attack_finish_time) {
        return;
    }
    t.target_lost_timer_ms = 1;
}

inline bool cancelled_for_distance(
    const TargetingState& t,
    const TargetView* target,
    const TargetingConfig& cfg,
    const TargetingGlobals& globals) noexcept {
    if (!globals.cancel_hit_from_long_distance ||
        cfg.is_building ||
        (cfg.dash_cooldown > 0 && cfg.dash_immune_to_damage_time > 0) ||
        target == nullptr) {
        return false;
    }
    int32_t range = wrap_add(AttackRange::attack_range(t), globals.cancel_hit_from_long_distance_range);
    return !RangeTest::range_test(*target, t.owner->x, t.owner->y, range, 0, false);
}

inline bool special_due(const TargetingState& t, const TargetingConfig& cfg) noexcept {
    if (t.special_load_pending) {
        return true;
    }
    if (cfg.special_charge_time < 1) {
        return false;
    }
    return t.special_charge_timer_ms >= cfg.special_charge_time;
}

inline int32_t charged_damage(
    const TargetingConfig& cfg, int32_t damage, const HitQueries& queries) noexcept {
    int32_t progress = queries.call_charge_progress();
    if (progress == HitQueries::NO_CHARGE) {
        return damage;
    }
    int32_t dealt = progress >= HitQueries::CHARGE_COMPLETE ? queries.call_charged_damage() : damage;
    if (!cfg.keep_charging_after_attack && queries.reset_charge_fn != nullptr) {
        queries.reset_charge_fn(queries.ctx);
    }
    return dealt;
}

// TargetingVisit private helpers (mirrors TargetingVisit.java)
inline void visit_tail(
    TargetingState& t,
    CombatEntityView& e,
    const TargetingConfig& cfg,
    const TargetingGlobals& globals,
    TargetingOutcome& outcome,
    bool just_attacked) noexcept {
    if (t.burst_delay_timer_ms >= 1) {
        int32_t next = wrap_add(t.burst_delay_timer_ms, TargetingQueries::TICK_MS);
        t.burst_delay_timer_ms = next < cfg.burst_delay ? next : 0;
    }
    if (just_attacked && cfg.drops_reference_after_attack) {
        TargetingVisit::clear_reference(t, e, outcome);
    }
    if (globals.clear_special_load_on_reference_loss &&
        t.reference == nullptr &&
        t.movement_component_active &&
        t.special_load_pending) {
        t.special_load_pending = false;
        t.special_load_timer_ms = 0;
    }
}

inline void visit_apply_dash_hits(
    TargetingState& t,
    CombatEntityView& e,
    MovementView* movement,
    const TargetingConfig& cfg,
    const TargetingQueries& queries) noexcept {
    e.pending_flags |= e.resolved_flag_bits().dashing;
    int32_t dash_idx0 = queries.dash_damage_index_fn != nullptr
        ? queries.dash_damage_index_fn(queries.ctx, 0)
        : 0;
    if (dash_idx0 < 1) {
        return;
    }
    TargetView* found[MAX_ENTITIES];
    int32_t found_count = queries.dash_candidates_fn != nullptr
        ? queries.dash_candidates_fn(queries.ctx, e.x, e.y, e.collision_radius, found, MAX_ENTITIES)
        : 0;
    for (int32_t i = 0; i < found_count; ++i) {
        TargetView* other = found[i];
        int32_t vector_x = wrap_sub(other->x(), e.x);
        int32_t vector_y = wrap_sub(other->y(), e.y);
        int32_t damage_index = queries.dash_damage_index_fn(queries.ctx, 0);
        if (other->entity->side == e.side) {
            continue;
        }
        if (t.has_hit_target_id(other->id())) {
            continue;
        }
        if (!cfg.attacks_air && other->air()) {
            continue;
        }
        if (!cfg.attacks_ground && cfg.attacks_air && !other->air()) {
            continue;
        }
        t.add_hit_target_id(other->id());
        if (queries.apply_dash_hit_fn != nullptr) {
            queries.apply_dash_hit_fn(queries.ctx, other, damage_index, vector_x, vector_y);
        }
        if (other->building() && movement != nullptr) {
            movement->dash_time_ms = 0;
        }
        if (cfg.dashing_pushback >= 1 && queries.apply_dash_pushback_fn != nullptr) {
            queries.apply_dash_pushback_fn(queries.ctx, other, e.x, e.y, cfg.dashing_pushback);
        }
    }
    if (queries.release_dash_candidates_fn != nullptr) {
        queries.release_dash_candidates_fn(queries.ctx);
    }
}

inline bool visit_check_reference_still_reachable(
    const TargetingState& t,
    const CombatEntityView& e,
    const TargetingConfig& cfg,
    const TargetingGlobals& globals) noexcept {
    TargetView* reference = t.reference;
    if (reference == nullptr) {
        return false;
    }
    bool no_extension =
        cfg.is_building ||
        (e.flags & e.resolved_flag_bits().ignore_range_extension_to_keep_target) != 0;
    int32_t extension = no_extension ? 0 : globals.range_extension_to_keep_target;
    bool in_range = RangeTest::reference_in_range(t, *reference, extension);
    if (!in_range && globals.preserve_target_if_hit_started && cfg.has_projectile) {
        if (RangeTest::reference_in_range(t, *reference, TargetingVisit::PROJECTILE_KEEP_EXTENSION) &&
            cfg.hit_speed != 0) {
            in_range = fixed::mod(t.attack_timer_ms, cfg.hit_speed) > TargetingQueries::TICK_MS;
        }
    }
    return in_range;
}

inline bool visit_decide_keep_reference(
    TargetingState& t,
    const TargetingQueries& queries,
    const TargetingConfig& cfg,
    const TargetingGlobals& globals,
    bool reference_in_range) noexcept {
    TargetView* reference = t.reference;
    if (reference == nullptr) {
        return reference_in_range;
    }
    if (!reference_in_range) {
        return false;
    }
    auto validate_ref = [&](int32_t mode) noexcept -> bool {
        return queries.validate_reference_fn != nullptr &&
               queries.validate_reference_fn(queries.ctx, mode);
    };
    if (validate_ref(ReferenceValidator::MODE_TAKE)) {
        return true;
    }
    if (t.hit_started &&
        cfg.keep_target_with_pending_damage &&
        globals.current_target_ignores_pending_damage) {
        bool kept = validate_ref(ReferenceValidator::MODE_RECHECK);
        t.kept_by_pending_damage_check = kept;
        return kept;
    }
    return false;
}

inline void visit_reselect(
    TargetingState& t,
    CombatEntityView& e,
    const TargetingConfig& cfg,
    int32_t attack_block_on_entry,
    bool skip_selection,
    const TargetingQueries& queries,
    TargetingOutcome& outcome) noexcept {
    if (cfg.attack_sequence_mode != 0 && t.reference != nullptr) {
        bool valid = queries.validate_reference_fn != nullptr &&
                     queries.validate_reference_fn(queries.ctx, ReferenceValidator::MODE_TAKE);
        if (valid &&
            !RangeTest::reference_in_range(t, *t.reference, 0) &&
            t.attack_timer_ms >= 1) {
            TargetingVisit::clear_reference(t, e, outcome);
            t.target_lost_timer_ms = 1;
        }
    }
    if (t.retarget_cooldown_ms == 0) {
        bool idle = !(attack_block_on_entry > 0 ||
                      t.target_lost_timer_ms != 0 ||
                      t.burst_progress_ms >= 1);
        if (idle) {
            if (!skip_selection && queries.run_selection_fn != nullptr) {
                t.reference = queries.run_selection_fn(queries.ctx);
            }
        } else if (!skip_selection && cfg.reselects_every_visit && queries.run_selection_fn != nullptr) {
            t.reference = queries.run_selection_fn(queries.ctx);
        }
    }
    if (t.reference == nullptr) {
        return;
    }
    if (t.reference->entity->state == entity_state::INGAME_PATHFIND) {
        TargetingVisit::clear_reference(t, e, outcome);
    }
    if (t.reference == nullptr) {
        return;
    }
    if (t.dash_windup_ms >= 1 &&
        !RangeTest::range_test(
            *t.reference,
            e.x,
            e.y,
            wrap_add(cfg.dash_max_range, TargetingVisit::DASH_KEEP_RANGE_MARGIN),
            0,
            false)) {
        TargetingVisit::clear_reference(t, e, outcome);
    }
    if (t.reference != nullptr &&
        (t.reference->entity->flags & t.reference->entity->resolved_flag_bits().untargetable) != 0) {
        TargetingVisit::clear_reference(t, e, outcome);
    }
}

inline void visit_keep_dash_windup_consistent(
    TargetingState& t,
    const CombatEntityView& e,
    const TargetingConfig& cfg,
    const TargetingQueries& queries) noexcept {
    if (cfg.dash_cooldown <= 0) {
        return;
    }
    if (t.dash_windup_ms >= 1 && (e.flags & e.resolved_flag_bits().no_dash) != 0) {
        t.dash_windup_ms = 0;
    }
    bool keep = t.reference != nullptr &&
                queries.dash_range_reached_fn != nullptr &&
                queries.dash_range_reached_fn(queries.ctx, t.reference);
    if (keep) {
        return;
    }
    if (queries.has_buff_component) {
        if (queries.call_time_step_ms() != 0) {
            t.dash_windup_ms = 0;
        }
    } else {
        t.dash_windup_ms = 0;
    }
}

inline void visit_apply_hits(
    TargetingState& t,
    const TargetingConfig& cfg,
    const TargetingGlobals& globals,
    const TargetingQueries& queries,
    int32_t burst_delay,
    int32_t bursts_now) noexcept {
    TargetView* target = t.reference;
    int32_t multiple = cfg.multiple_targets_at(t.attack_sequence_index);
    int32_t index = bursts_now;
    if (burst_delay >= 1) {
        if (bursts_now - 1 >= 0 && multiple >= 2) {
            TargetView* found = queries.multi_target_fn != nullptr
                ? queries.multi_target_fn(queries.ctx, bursts_now - 1, false)
                : nullptr;
            target = found != nullptr ? found : (cfg.all_targets_hit ? t.reference : nullptr);
        }
    } else {
        index = multiple < 2 ? -1 : 0;
    }
    int32_t extra = (queries.has_buff_component && queries.extra_target_count_fn != nullptr)
        ? queries.extra_target_count_fn(queries.ctx)
        : 0;
    bool nothing_landed = queries.hit_sink_fn != nullptr
        ? queries.hit_sink_fn(queries.ctx, target, index, extra, index == -1)
        : false;
    if (cfg.load_first_hit && globals.load_first_hit_reset_timer_after_attack) {
        if (nothing_landed && globals.load_first_hit_keep_loaded_after_discard) {
            t.attack_timer_ms = 0;
            t.load_timer_ms = 0;
        } else {
            t.hit_in_progress = false;
            t.hit_in_progress_without_reference = false;
            t.burst_progress_ms = 0;
            t.attack_timer_ms = 0;
            t.load_timer_ms = cfg.load_time;
            t.attack_resume_flag = false;
            t.target_lost_timer_ms = 0;
            t.resume_delay_ms = 0;
            t.resume_delay_elapsed_ms = 0;
        }
    }
    if (multiple >= 2 && cfg.burst == 0) {
        bool remembers = cfg.remembers_targets_at(t.attack_sequence_index);
        int32_t reached[TargetingState::MAX_REMEMBERED_TARGET_IDS];
        int32_t reached_count = 0;
        auto reached_contains = [&](int32_t id) noexcept -> bool {
            for (int32_t k = 0; k < reached_count; ++k) {
                if (reached[k] == id) return true;
            }
            return false;
        };
        if (remembers && target != nullptr) {
            reached[reached_count++] = target->id();
        }
        bool unique = cfg.unique_multiple_targets;
        TargetView* remaining[MAX_ENTITIES];
        int32_t remaining_count = 0;
        bool has_remaining = unique;
        if (unique && queries.unique_multi_targets_fn != nullptr) {
            remaining_count = queries.unique_multi_targets_fn(queries.ctx, remaining, MAX_ENTITIES);
        }
        int32_t last = multiple - 1;
        int32_t i = 0;
        while (true) {
            ++i;
            TargetView* found = queries.multi_target_fn != nullptr
                ? queries.multi_target_fn(queries.ctx, i - 1, has_remaining)
                : nullptr;
            TargetView* hit_target = found;
            if (found == nullptr) {
                hit_target = cfg.all_targets_hit ? t.reference : nullptr;
            }
            if (hit_target != nullptr) {
                if (queries.hit_sink_fn != nullptr) {
                    queries.hit_sink_fn(queries.ctx, hit_target, i, extra, i == last);
                }
                if (remembers && !reached_contains(hit_target->id()) &&
                    reached_count < TargetingState::MAX_REMEMBERED_TARGET_IDS) {
                    reached[reached_count++] = hit_target->id();
                }
                if (has_remaining && remaining_count > 0) {
                    int32_t k = -1;
                    for (int32_t r = 0; r < remaining_count; ++r) {
                        if (remaining[r] == hit_target) {
                            k = r;
                            break;
                        }
                    }
                    if (k >= 0) {
                        remaining[k] = remaining[remaining_count - 1];
                        --remaining_count;
                    }
                }
            }
            if (i == last) {
                break;
            }
        }
        if (remembers) {
            t.clear_remembered_target_ids();
            for (int32_t k = 0; k < reached_count; ++k) {
                t.add_remembered_target_id(reached[k]);
            }
        }
    }
}

inline void visit_attack(
    TargetingState& t,
    CombatEntityView& e,
    MovementView* /*movement*/,
    const TargetingConfig& cfg,
    const TargetingGlobals& globals,
    const TargetingQueries& queries,
    TargetingOutcome& outcome,
    int32_t hit_speed,
    int32_t burst_delay,
    int32_t bursts_before,
    bool pushback_blocks,
    bool attack_pushback_runs) noexcept {
    TargetView* reference = t.reference;
    int32_t attack_timer_on_entry = t.attack_timer_ms;
    bool within_plain_range = reference != nullptr && RangeTest::reference_in_range(t, *reference, 0);
    bool may_not_attack = (e.flags & e.resolved_flag_bits().no_attack) != 0;
    if (may_not_attack) {
        t.clear_attack();
        t.special_charge_timer_ms = 0;
    }

    bool mid_hit;
    if (globals.compare_using_hit_started) {
        mid_hit = t.hit_in_progress;
    } else {
        mid_hit = fixed::mod(t.attack_timer_ms, hit_speed) > TargetingQueries::TICK_MS;
    }
    bool timing_ready = t.burst_progress_ms <= 0 ? mid_hit : true;

    if (cfg.special_range >= 1 &&
        !t.special_load_pending &&
        (e.flags & e.resolved_flag_bits().no_special_attack) == 0 &&
        reference != nullptr &&
        RangeTest::range_test(*reference, e.x, e.y, cfg.special_range, cfg.special_min_range, false) &&
        !t.has_hit_target_id(reference->id()) &&
        !(reference->building() && cfg.special_ignore_buildings)) {
        t.special_load_timer_ms = cfg.special_load_time;
        t.special_load_pending = true;
        if (queries.turn_toward_fn != nullptr) {
            queries.turn_toward_fn(queries.ctx, reference);
        }
    }
    bool special_ready = t.special_load_pending && t.special_load_timer_ms < 1;
    if (t.special_load_pending && reference != nullptr && t.special_load_timer_ms >= 1) {
        int32_t rem = wrap_sub(t.special_load_timer_ms, queries.call_time_step_ms());
        t.special_load_timer_ms = rem > 0 ? rem : 0;
        if (queries.turn_toward_fn != nullptr) {
            queries.turn_toward_fn(queries.ctx, reference);
        }
        visit_tail(t, e, cfg, globals, outcome, false);
        return;
    }
    if (reference != nullptr && (!t.special_load_pending || t.special_load_timer_ms < 1)) {
        bool in_dash_range = queries.dash_range_reached_fn != nullptr &&
                             queries.dash_range_reached_fn(queries.ctx, reference);
        if (!may_not_attack && in_dash_range && !timing_ready) {
            if (t.dash_windup_ms <= 0) {
                t.dash_windup_ms = cfg.dash_cooldown;
            }
            int32_t rem = wrap_sub(t.dash_windup_ms, queries.call_time_step_ms());
            t.dash_windup_ms = rem > 0 ? rem : 0;
            if (queries.turn_toward_fn != nullptr) {
                queries.turn_toward_fn(queries.ctx, reference);
            }
            if (t.dash_windup_ms > 0) {
                visit_tail(t, e, cfg, globals, outcome, false);
                return;
            }
            t.dash_windup_ms = cfg.dash_landing_time > 0 ? 0 : cfg.dash_cooldown;
            int32_t aim_x = reference->x();
            int32_t aim_y = reference->y();
            if (cfg.dash_stops_at_contact && cfg.dash_distance == 0) {
                Vec2i back{wrap_sub(e.x, aim_x), wrap_sub(e.y, aim_y)};
                fixed::normalize(back, wrap_add(reference->radius(), e.collision_radius));
                aim_x = wrap_add(aim_x, back.x);
                aim_y = wrap_add(aim_y, back.y);
            }
            if (queries.start_dash_fn != nullptr) {
                queries.start_dash_fn(queries.ctx, reference, aim_x, aim_y, reference->radius());
            }
            visit_tail(t, e, cfg, globals, outcome, false);
            return;
        }
    }

    bool proceed;
    if (may_not_attack) {
        proceed = timing_ready && !pushback_blocks;
    } else {
        proceed = !pushback_blocks && (within_plain_range || special_ready || timing_ready);
    }
    if (proceed && e.state == entity_state::CASTING) {
        bool ability_on = queries.ability_in_progress_fn != nullptr &&
                          queries.ability_in_progress_fn(queries.ctx);
        if (!ability_on) {
            proceed = false;
        }
    }
    if (!proceed) {
        bool ready = cfg.load_first_hit
            ? (pushback_blocks && timing_ready)
            : (pushback_blocks && timing_ready && cfg.load_after_retarget);
        if (!ready || attack_pushback_runs) {
            TargetingVisit::attack_reset(t, outcome);
        } else {
            outcome.resume_requested = true;
        }
        visit_tail(t, e, cfg, globals, outcome, false);
        return;
    }

    bool special_hit = special_ready;
    if (cfg.dash_cooldown > 0) {
        t.dash_windup_ms = 0;
    }
    if (e.state != entity_state::ATTACKING && t.attack_timer_ms == 0) {
        t.attack_start_delay_ms = cfg.attack_start_delay_at(t.attack_sequence_index);
    }
    queries.call_set_state(e, entity_state::ATTACKING);
    if (t.reference != nullptr && queries.turn_toward_fn != nullptr) {
        queries.turn_toward_fn(queries.ctx, t.reference);
    }
    int32_t hits_before = fixed::div(attack_timer_on_entry, hit_speed);
    AttackTimerAdvance::advance(t, cfg, queries);
    t.hit_in_progress = fixed::mod(t.attack_timer_ms, hit_speed) > TargetingQueries::TICK_MS;
    if (attack_timer_on_entry == 0 || fixed::div(t.attack_timer_ms, hit_speed) > hits_before) {
        if (queries.on_starting_attack_fn != nullptr) {
            queries.on_starting_attack_fn(queries.ctx);
        }
    }
    if ((cfg.attack_sequence_mode & ~1) == 2) {
        t.attack_sequence_index = queries.next_attack_sequence_step_fn != nullptr
            ? queries.next_attack_sequence_step_fn(queries.ctx, t.attack_timer_ms)
            : 0;
    }
    bool hit_pending = fixed::div(t.attack_timer_ms, hit_speed) > hits_before;
    bool stops_without = queries.stops_without_target_fn != nullptr &&
                         queries.stops_without_target_fn(queries.ctx);
    bool hit_ready = false;
    if (hit_pending) {
        if (reference != nullptr) {
            hit_ready = t.special_load_timer_ms == 0;
        } else if (t.hit_in_progress_without_reference && !stops_without) {
            hit_ready = t.special_load_timer_ms == 0;
        }
    }
    int32_t bursts_now = burst_delay >= 1 ? fixed::div(t.burst_progress_ms, burst_delay) : 0;
    if (bursts_now > bursts_before) {
        if (bursts_now == cfg.burst - 1) {
            t.burst_progress_ms = 0;
            t.burst_delay_timer_ms = TargetingQueries::TICK_MS;
        }
        hit_ready = true;
    }
    int32_t dash_time = cfg.attack_dash_time;
    if (fixed::div(wrap_add(dash_time, t.attack_timer_ms), hit_speed) >
        fixed::div(wrap_add(dash_time, attack_timer_on_entry), hit_speed)) {
        if (t.reference != nullptr) {
            if (queries.turn_toward_fn != nullptr) {
                queries.turn_toward_fn(queries.ctx, t.reference);
            }
        } else if (t.hit_in_progress_without_reference && !stops_without) {
            if (queries.turn_toward_fn != nullptr) {
                queries.turn_toward_fn(queries.ctx, nullptr);
            }
        }
    }
    if (!(special_hit || hit_ready)) {
        visit_tail(t, e, cfg, globals, outcome, false);
        return;
    }

    bool keeps_attacking;
    if (burst_delay >= 1 && (t.burst_progress_ms | bursts_now) == 0) {
        t.burst_origin_x = t.last_reference_x;
        t.burst_origin_y = t.last_reference_y;
        t.burst_progress_ms = TargetingQueries::TICK_MS;
        keeps_attacking = false;
        if (cfg.burst_keep_target) {
            t.reference = nullptr;
        }
    } else {
        keeps_attacking = true;
        t.hit_in_progress = false;
        t.hit_in_progress_without_reference = false;
    }
    if (special_hit) {
        bool list_it = cfg.special_attacks_to_ignore_list || cfg.special_range <= 0;
        if (list_it) {
            int32_t null_id = queries.null_target_id_fn != nullptr
                ? queries.null_target_id_fn(queries.ctx)
                : 0;
            t.add_hit_target_id(t.reference != nullptr ? t.reference->id() : null_id);
        }
    }

    visit_apply_hits(t, cfg, globals, queries, burst_delay, bursts_now);
    if (cfg.attack_sequence_mode == 1 && cfg.attack_sequence_length != 0) {
        t.attack_sequence_index = fixed::mod(wrap_add(t.attack_sequence_index, 1), cfg.attack_sequence_length);
    }
    visit_tail(t, e, cfg, globals, outcome, keeps_attacking);
}

inline void visit_run_attack_logic(
    TargetingState& t,
    CombatEntityView& e,
    MovementView* movement,
    const TargetingConfig& cfg,
    const TargetingGlobals& globals,
    const TargetingQueries& queries,
    TargetingOutcome& outcome,
    bool pushback_blocks,
    bool attack_pushback_runs) noexcept {
    int32_t hit_speed = cfg.hit_speed;
    if (t.reference == nullptr) {
        bool idle_attack =
            t.hit_in_progress_without_reference ||
            t.attack_block_timer_ms < 0 ||
            t.burst_progress_ms >= 1;
        bool stops_without = queries.stops_without_target_fn != nullptr &&
                             queries.stops_without_target_fn(queries.ctx);
        if (idle_attack && !stops_without) {
            if (hit_speed == 0) {
                return;
            }
            int32_t burst_delay = cfg.burst_delay;
            int32_t bursts_before = burst_delay != 0 ? fixed::div(t.burst_progress_ms, burst_delay) : 0;
            visit_attack(
                t, e, movement, cfg, globals, queries, outcome,
                hit_speed, burst_delay, bursts_before, pushback_blocks, attack_pushback_runs);
            return;
        }
        if (t.target_lost_timer_ms >= 1) {
            t.target_lost_timer_ms = wrap_add(t.target_lost_timer_ms, TargetingQueries::TICK_MS);
            int32_t limit = cfg.override_attack_finish_time
                ? cfg.attack_finish_time
                : globals.attack_finish_time_ms;
            if (t.target_lost_timer_ms < limit) {
                visit_tail(t, e, cfg, globals, outcome, false);
                return;
            }
            t.clear_attack();
            visit_tail(t, e, cfg, globals, outcome, false);
            return;
        }
        if (!cfg.is_building || queries.building_keeps_attacking) {
            TargetingVisit::attack_reset(t, outcome);
        }
        visit_tail(t, e, cfg, globals, outcome, false);
        return;
    }
    if (hit_speed == 0) {
        return;
    }
    int32_t burst_delay = cfg.burst_delay;
    int32_t bursts_before = burst_delay != 0 ? fixed::div(t.burst_progress_ms, burst_delay) : 0;
    visit_attack(
        t, e, movement, cfg, globals, queries, outcome,
        hit_speed, burst_delay, bursts_before, pushback_blocks, attack_pushback_runs);
}

} // namespace

// ============================================================================
// RarityTable
// ============================================================================

const RarityTable RarityTable::COMMON = {
    "Common", 0, 16, 19,
    {110, 121, 133, 146, 160, 176, 193, 212, 233, 256, 281, 309, 339, 372, 409, 450, 495, 545, 600}
};

const RarityTable RarityTable::RARE = {
    "Rare", 2, 14, 17,
    {110, 121, 133, 146, 160, 176, 193, 212, 233, 256, 281, 309, 339, 372, 409, 450, 495}
};

const RarityTable RarityTable::EPIC = {
    "Epic", 5, 11, 14,
    {110, 121, 133, 146, 160, 176, 193, 212, 233, 256, 281, 309, 339, 372}
};

const RarityTable RarityTable::LEGENDARY = {
    "Legendary", 8, 8, 11,
    {110, 121, 133, 146, 160, 176, 193, 212, 233, 256, 281}
};

const RarityTable RarityTable::CHAMPION = {
    "Champion", 10, 6, 9,
    {110, 121, 133, 146, 160, 176, 193, 212, 233}
};

const RarityTable RarityTable::EXPERIMENTAL = {
    "Experimental", 8, 8, 9,
    {110, 121, 133, 146, 160, 176, 193, 212, 233}
};

int32_t RarityTable::multiplier(int32_t index) const {
    if (index < 0) {
        throw std::invalid_argument("multiplier index must not be negative");
    }
    if (multiplier_count > index) {
        return power_level_multiplier[index];
    }
    int32_t mult = 100;
    for (int32_t i = 0; i <= index; ++i) {
        mult = wrap_add(mult, fixed::div(mult, 10));
    }
    return mult;
}

// ============================================================================
// PackedLevel
// ============================================================================

int32_t PackedLevel::from_level(int32_t level, const RarityTable& rarity) {
    if (level < 1) {
        throw std::invalid_argument("a level is counted from 1");
    }
    return pack(level - 1, rarity);
}

int32_t PackedLevel::king(int32_t level, const RarityTable& rarity) {
    if (level < 0) {
        throw std::invalid_argument("a king's level is counted from 1 or is 0");
    }
    return pack((rarity.relative_level << 8) | ((level - 1) & 0xff), rarity);
}

// ============================================================================
// LevelScaling
// ============================================================================

int32_t LevelScaling::scale(
    const ScalingGlobals& globals,
    int32_t base,
    int32_t packed_level,
    ScalingMode mode,
    const RarityTable* rarity) {
    int32_t steps = PackedLevel::steps(packed_level);
    if (rarity != nullptr && is_card_scaling(mode)) {
        if (steps == 0) {
            return base;
        }
        if (steps < 0) {
            if (base == 0) {
                return 0;
            }
            throw std::logic_error("stat scaled as card below its rarity's first level is not modelled");
        }
        return fixed::div(wrap_mul(base, rarity->multiplier(steps - 1)), 100);
    }
    int32_t cap = wrap_sub(
        globals.tower_scaling_start_exp_level,
        rarity != nullptr ? rarity->relative_level : 0);
    ScalingGlobals::Percentages p = globals.percentages(mode);
    int32_t mult = 100;
    for (int32_t step = 0; step < steps; ++step) {
        int32_t pct = wrap_add(
            100,
            step == cap - 1 ? p.at_cap : (step < cap ? p.per_level : p.after_cap));
        if (mult < LARGE_MULTIPLIER) {
            mult = fixed::div(wrap_mul(pct, mult), 100);
        } else {
            int32_t q = static_cast<int32_t>(static_cast<uint32_t>(mult) / 100u);
            mult = wrap_mul(pct, q);
        }
    }
    return fixed::div(wrap_mul(base, mult), 100);
}

int32_t LevelScaling::hitpoints(
    const ScalingGlobals& globals,
    int32_t hp,
    int32_t packed_level,
    const RarityTable* rarity,
    bool summoner,
    bool summoner_tower) {
    ScalingMode mode = summoner
        ? ScalingMode::KING_HITPOINTS
        : (summoner_tower ? ScalingMode::TOWER_HITPOINTS : ScalingMode::CARD_HITPOINTS);
    return scale(globals, hp, packed_level, mode, rarity);
}

int32_t LevelScaling::damage(
    const ScalingGlobals& globals,
    int32_t dmg,
    int32_t packed_level,
    const RarityTable* rarity,
    bool summoner,
    bool summoner_tower,
    IntSupplierFn projectile_damage_fn,
    void* projectile_damage_ctx) {
    if (summoner) {
        return scale(globals, dmg, packed_level, ScalingMode::KING_DAMAGE, rarity);
    }
    if (summoner_tower) {
        return scale(globals, dmg, packed_level, ScalingMode::TOWER_DAMAGE, rarity);
    }
    int32_t value = scale(globals, dmg, packed_level, ScalingMode::CARD_DAMAGE, rarity);
    if (value > 0 || projectile_damage_fn == nullptr) {
        return value;
    }
    int32_t projectile = projectile_damage_fn(projectile_damage_ctx);
    return projectile < 1 ? value : projectile;
}

// ============================================================================
// HitPoints
// ============================================================================

HitPoints HitPoints::create(int32_t max_hp) {
    if (max_hp < 1) {
        throw std::invalid_argument("hit points are created only when positive");
    }
    HitPoints hp{};
    hp.hit_points = max_hp;
    hp.maximum = max_hp;
    hp.team_pools[0] = max_hp;
    hp.team_pools[1] = max_hp;
    return hp;
}

bool HitPoints::decay() noexcept {
    decay_carry = wrap_add(decay_carry, decay_step);
    if (decay_carry < 100) {
        return false;
    }
    int32_t hundreds = fixed::div(decay_carry, 100);
    decay_carry = wrap_sub(decay_carry, wrap_mul(hundreds, 100));
    hit_points = wrap_sub(hit_points, hundreds);
    if (hit_points > 0) {
        return false;
    }
    hit_points = 0;
    decay_carry = 0;
    return true;
}

void HitPoints::end_decay() noexcept {
    decay_step = 0;
    decay_carry = 0;
}

bool HitPoints::is_dedupe_listed(int32_t dedupe_id) const noexcept {
    for (int32_t i = 0; i < dedupe_count; ++i) {
        if (dedupe_ids[i] == dedupe_id) {
            return true;
        }
    }
    return false;
}

int32_t HitPoints::dedupe_tick(int32_t dedupe_id) const {
    for (int32_t i = 0; i < dedupe_count; ++i) {
        if (dedupe_ids[i] == dedupe_id) {
            return dedupe_ticks[i];
        }
    }
    throw std::invalid_argument("dedupe id is not listed");
}

void HitPoints::list_dedupe(int32_t dedupe_id, int32_t tick) noexcept {
    if (dedupe_count < MAX_DEDUPE_IDS) {
        dedupe_ids[dedupe_count] = dedupe_id;
        dedupe_ticks[dedupe_count] = tick;
        ++dedupe_count;
    } else {
        // Evict oldest entry to remain zero-allocation POD even in marathon battles.
        for (int32_t i = 1; i < MAX_DEDUPE_IDS; ++i) {
            dedupe_ids[i - 1] = dedupe_ids[i];
            dedupe_ticks[i - 1] = dedupe_ticks[i];
        }
        dedupe_ids[MAX_DEDUPE_IDS - 1] = dedupe_id;
        dedupe_ticks[MAX_DEDUPE_IDS - 1] = tick;
    }
}

void HitPoints::refresh_dedupe(int32_t dedupe_id, int32_t tick) {
    for (int32_t i = 0; i < dedupe_count; ++i) {
        if (dedupe_ids[i] == dedupe_id) {
            dedupe_ticks[i] = tick;
            return;
        }
    }
    throw std::invalid_argument("dedupe id is not listed");
}

// ============================================================================
// Healing
// ============================================================================

void Healing::heal(
    HitPoints& hp, int32_t amount, int32_t over_heal_percent, bool king_tower) noexcept {
    if (amount < 1) {
        return;
    }
    if (hp.shield >= 1) {
        int32_t added = wrap_add(hp.shield, amount);
        hp.shield = hp.shield_maximum < added ? hp.shield_maximum : added;
        return;
    }
    int32_t before = hp.hit_points;
    if (before < 1) {
        return;
    }
    int32_t cap = before > hp.maximum ? before : hp.maximum;
    if (king_tower && hp.hit_points < hp.maximum) {
        cap = wrap_sub(cap, 1);
    } else if (over_heal_percent >= 1) {
        cap = fixed::div(wrap_mul(hp.maximum, over_heal_percent), 100);
    }
    int32_t added = wrap_add(hp.hit_points, amount);
    hp.hit_points = cap < added ? cap : added;
}

void Healing::typed_heal(
    HitPoints& hp, int32_t amount, int32_t max_heal_percent, bool king_tower) noexcept {
    if (amount < 1) {
        return;
    }
    if (hp.shield >= 1) {
        int32_t added = wrap_add(hp.shield, amount);
        hp.shield = hp.shield_maximum < added ? hp.shield_maximum : added;
        return;
    }
    int32_t before = hp.hit_points;
    if (before < 1) {
        return;
    }
    int32_t scaled_cap = fixed::div(wrap_mul(hp.maximum, max_heal_percent), 100);
    int32_t cap = (king_tower && before < hp.maximum)
        ? wrap_sub(hp.maximum, 1)
        : (before > scaled_cap ? before : scaled_cap);
    int32_t added = wrap_add(before, amount);
    hp.hit_points = cap < added ? cap : added;
}

// ============================================================================
// DamageApplication
// ============================================================================

DamageResult DamageApplication::damage(
    HitPoints& hit_points,
    int32_t dmg,
    int32_t dedupe_id,
    int32_t direction_x,
    int32_t direction_y,
    const DamageQueries& queries) {
    return damage_impl(hit_points, dmg, dedupe_id, direction_x, direction_y, queries, false);
}

DamageResult DamageApplication::settled_typed_hit(
    HitPoints& hit_points,
    int32_t dmg,
    int32_t dedupe_id,
    int32_t direction_x,
    int32_t direction_y,
    const DamageQueries& queries) {
    return damage_impl(hit_points, dmg, dedupe_id, direction_x, direction_y, queries, true);
}

DamageResult DamageApplication::over_time(
    HitPoints& hit_points, int32_t dmg, const DamageQueries& queries) {
    if (queries.damage_forbidden || queries.hidden) {
        return DamageResult::nothing();
    }
    return damage_bookkeeping(hit_points, entry_reduction(dmg, queries), 0, 0, 0, queries);
}

DamageResult DamageApplication::kill(HitPoints& hit_points, const DamageQueries& queries) {
    return kill(hit_points, hit_points.hit_points, queries);
}

DamageResult DamageApplication::kill(
    HitPoints& hit_points, int32_t amount, const DamageQueries& queries) {
    queries.call_hit_counted();
    return damage_subtract(hit_points, entry_reduction(amount, queries), 0, 0, queries, true, true);
}

DamageResult DamageApplication::drain(
    HitPoints& hit_points, int32_t dmg, const DamageQueries& queries) {
    if (queries.is_untouchable()) {
        return DamageResult::nothing();
    }
    if (queries.is_unkillable()) {
        throw std::logic_error(
            "a drain on an unkillable object is not established");
    }
    queries.call_hit_counted();
    return damage_subtract(hit_points, dmg, 0, 0, queries, true, false);
}

DamageResult DamageApplication::kamikaze_drain(
    HitPoints& hit_points, int32_t dmg, const DamageQueries& queries) {
    if (queries.damage_forbidden) {
        return DamageResult::nothing();
    }
    return drain(hit_points, dmg, queries);
}

DamageResult DamageApplication::typed_hit(
    HitPoints& hit_points,
    int32_t amount,
    int32_t damage_id,
    int32_t direction_x,
    int32_t direction_y,
    const DamageQueries& queries) {
    if (queries.damage_held || queries.hidden || queries.is_untouchable()) {
        return DamageResult::nothing();
    }
    if (amount >= 1) {
        amount = entry_reduction(amount, queries);
        amount = queries.call_heard(amount);
        if (amount == 0) {
            return DamageResult::nothing();
        }
    }
    if (damage_id != 0 && hit_points.is_dedupe_listed(damage_id)) {
        return DamageResult::nothing();
    }
    int32_t shield_before = hit_points.shield;
    int32_t hp_before = hit_points.hit_points;
    if (damage_id != 0) {
        hit_points.list_dedupe(damage_id, queries.battle_tick);
    }
    queries.call_hit_counted();
    DamageResult result =
        damage_subtract(hit_points, amount, direction_x, direction_y, queries, false, false);
    int32_t lost = shield_before > 0
        ? wrap_sub(shield_before, hit_points.shield)
        : wrap_sub(hp_before, hit_points.hit_points);
    return {result.landed, lost, result.died, result.accepted};
}

// ============================================================================
// AreaDamage
// ============================================================================

void AreaDamage::damage(
    const TargetingState& owner,
    TargetView* const* entities,
    int32_t entity_count,
    const AreaDamageSpec& area,
    AreaDamageChain* chain,
    const ValidatorQueries& validator_queries,
    const AreaDamageQueries& queries,
    AreaDamageOutcome* out_outcome) {
    if (out_outcome != nullptr) {
        out_outcome->clear();
    }
    TargetView* victims[MAX_ENTITIES];
    int32_t victim_count = 0;
    bool tower_slot_taken = false;

    for (int32_t i = 0; i < entity_count; ++i) {
        TargetView* entity = entities[i];
        bool accepted = ReferenceValidator::shared_validate(
            owner, entity, area.own_side, false, true, false, validator_queries);
        if (out_outcome != nullptr &&
            shape_tests::within_circle_shape(*entity->entity, area.x, area.y, area.radius)) {
            if (out_outcome->in_circle_count < MAX_ENTITIES) {
                out_outcome->in_circle[out_outcome->in_circle_count++] = entity;
            }
            if (accepted && out_outcome->validated_count < MAX_ENTITIES) {
                out_outcome->validated[out_outcome->validated_count++] = entity;
            }
        }
        if (!accepted) {
            continue;
        }
        if (entity->air() && !area.hits_air) {
            continue;
        }
        if (entity->ground() && !area.hits_ground) {
            continue;
        }
        if (queries.untouchable_fn != nullptr && queries.untouchable_fn(queries.ctx, *entity)) {
            continue;
        }
        if (!shape_tests::within_circle_shape(*entity->entity, area.x, area.y, area.radius)) {
            continue;
        }
        if (chain != nullptr) {
            if (chain->radius >= 1 &&
                !shape_tests::within_circle_shape(*entity->entity, chain->x, chain->y, chain->radius)) {
                continue;
            }
            if (chain->contains(entity->id())) {
                continue;
            }
            chain->add(entity->id());
        }
        if (entity->tower_flag() && tower_slot_taken) {
            continue;
        }
        if (victim_count < MAX_ENTITIES) {
            victims[victim_count++] = entity;
        }
        tower_slot_taken = tower_slot_taken || entity->tower_flag();
        if (area.limit >= 1 && victim_count >= area.limit) {
            break;
        }
    }

    if (out_outcome != nullptr) {
        for (int32_t i = 0; i < victim_count; ++i) {
            out_outcome->victims[i] = victims[i];
        }
        out_outcome->victims_count = victim_count;
    }

    int32_t dmg = area.damage;
    int32_t tower_dmg = area.tower_damage;
    if (area.split && victim_count > 0) {
        int32_t n = victim_count;
        dmg = fixed::div(wrap_sub(wrap_add(dmg, n), 1), n);
        tower_dmg = fixed::div(wrap_sub(wrap_add(tower_dmg, n), 1), n);
    }

    for (int32_t i = 0; i < victim_count; ++i) {
        TargetView* victim = victims[i];
        if (!victim->hit_points_present) {
            continue;
        }
        int32_t dealt = victim->crown_tower_target ? tower_dmg : dmg;
        if (dealt >= 1) {
            if (queries.damage_fn != nullptr) {
                queries.damage_fn(queries.ctx, *victim, dealt, area.hit_id);
            }
            if (out_outcome != nullptr && out_outcome->damaged_count < MAX_ENTITIES) {
                out_outcome->damaged[out_outcome->damaged_count++] = victim;
            }
        }
        if (area.push >= 1) {
            if (queries.push_fn == nullptr) {
                throw std::logic_error("this area's battle does not push its victims");
            }
            if (queries.push_fn(queries.ctx, *victim, area.push_x, area.push_y, area.push)) {
                if (out_outcome != nullptr && out_outcome->pushed_count < MAX_ENTITIES) {
                    out_outcome->pushed[out_outcome->pushed_count++] = victim;
                }
            }
        }
    }
}

// ============================================================================
// TargetingConfig
// ============================================================================

TargetingConfig TargetingConfig::for_unit(
    int32_t raw_range,
    int32_t sight_range_v,
    int32_t collision_radius_v,
    int32_t hit_speed_ms,
    int32_t load_time_ms,
    bool attacks_ground_v,
    bool attacks_air_v) noexcept {
    TargetingConfig c{};
    c.config_key = "unit";
    c.range = raw_range;
    c.sight_range = sight_range_v;
    c.collision_radius = collision_radius_v;
    c.hit_speed = hit_speed_ms;
    c.load_time = load_time_ms;
    c.attacks_ground = attacks_ground_v;
    c.attacks_air = attacks_air_v;
    c.sight_clip = STANDARD_SIGHT_CLIP;
    c.attack_sequence_length = 1;
    c.attack_sequence_step_ids[0] = 0;
    c.attack_sequence_step_id_count = 1;
    c.attack_sequence_entries[0] = AttackSequenceEntry::none();
    c.attack_sequence_entry_count = 1;
    return c;
}

TargetingConfig TargetingConfig::tower(
    const char* config_key_v,
    int32_t raw_range,
    int32_t sight_range_v,
    int32_t collision_radius_v,
    int32_t hit_speed_ms,
    int32_t load_time_ms,
    bool summoner_tower) noexcept {
    TargetingConfig c{};
    c.config_key = config_key_v;
    c.range = raw_range;
    c.sight_range = sight_range_v;
    c.collision_radius = collision_radius_v;
    c.hit_speed = hit_speed_ms;
    c.load_time = load_time_ms;
    c.attacks_ground = true;
    c.attacks_air = true;
    c.is_building = true;
    c.is_summoner_tower = summoner_tower;
    c.sight_clip = STANDARD_SIGHT_CLIP;
    c.attack_sequence_length = 1;
    c.attack_sequence_step_ids[0] = 0;
    c.attack_sequence_step_id_count = 1;
    c.attack_sequence_entries[0] = AttackSequenceEntry::none();
    c.attack_sequence_entry_count = 1;
    return c;
}

const AttackSequenceEntry* TargetingConfig::entry(int32_t sid) const noexcept {
    if (sid < 0 || sid >= attack_sequence_entry_count) {
        return nullptr;
    }
    return &attack_sequence_entries[sid];
}

int32_t TargetingConfig::multiple_targets_at(int32_t index) const noexcept {
    if (index != TargetingState::NO_SEQUENCE_STEP) {
        const AttackSequenceEntry* step = entry(step_id(index));
        if (step != nullptr && step->multiple_targets_override != AttackSequenceEntry::NO_OVERRIDE) {
            return step->multiple_targets_override;
        }
    }
    return multiple_targets;
}

bool TargetingConfig::remembers_targets_at(int32_t index) const noexcept {
    if (index >= 0 && index < attack_sequence_length) {
        const AttackSequenceEntry* step = entry(step_id(index));
        if (step != nullptr && step->remember_multiple_targets != AttackSequenceEntry::NO_OVERRIDE) {
            return step->remember_multiple_targets != 0;
        }
    }
    return remember_multiple_targets;
}

bool TargetingConfig::remembers_any_targets() const noexcept {
    if (remember_multiple_targets) {
        return true;
    }
    for (int32_t i = 0; i < attack_sequence_entry_count; ++i) {
        if (attack_sequence_entries[i].remember_multiple_targets == 1) {
            return true;
        }
    }
    return false;
}

int32_t TargetingConfig::attack_start_delay_at(int32_t index) const noexcept {
    if (index < 0 || index >= attack_sequence_length) {
        return 0;
    }
    const AttackSequenceEntry* step = entry(step_id(index));
    return step == nullptr ? 0 : step->attack_start_delay;
}

int32_t TargetingConfig::step_id(int32_t index) const noexcept {
    if (index < 0 || index >= attack_sequence_step_id_count) {
        return attack_sequence_step_before_start;
    }
    return attack_sequence_step_ids[index];
}

// ============================================================================
// TargetingState
// ============================================================================

void TargetingState::clear_attack() noexcept {
    attack_timer_ms = 0;
    hit_in_progress = false;
    hit_in_progress_without_reference = false;
    burst_progress_ms = 0;
    attack_resume_flag = false;
    target_lost_timer_ms = 0;
    resume_delay_elapsed_ms = 0;
    resume_delay_ms = 0;
}

void TargetingState::store_reference_position() noexcept {
    if (reference != nullptr) {
        last_reference_x = reference->x();
        last_reference_y = reference->y();
    }
}

bool TargetingState::has_hit_target_id(int32_t id) const noexcept {
    for (int32_t i = 0; i < hit_target_id_count; ++i) {
        if (hit_target_ids[i] == id) {
            return true;
        }
    }
    return false;
}

void TargetingState::add_hit_target_id(int32_t id) noexcept {
    if (hit_target_id_count < MAX_HIT_TARGET_IDS) {
        hit_target_ids[hit_target_id_count++] = id;
    }
}

bool TargetingState::has_remembered_target_id(int32_t id) const noexcept {
    for (int32_t i = 0; i < remembered_target_id_count; ++i) {
        if (remembered_target_ids[i] == id) {
            return true;
        }
    }
    return false;
}

void TargetingState::add_remembered_target_id(int32_t id) noexcept {
    if (remembered_target_id_count < MAX_REMEMBERED_TARGET_IDS) {
        remembered_target_ids[remembered_target_id_count++] = id;
    }
}

bool TargetingState::remove_first_remembered_target_id(int32_t id) noexcept {
    for (int32_t i = 0; i < remembered_target_id_count; ++i) {
        if (remembered_target_ids[i] == id) {
            for (int32_t j = i + 1; j < remembered_target_id_count; ++j) {
                remembered_target_ids[j - 1] = remembered_target_ids[j];
            }
            --remembered_target_id_count;
            return true;
        }
    }
    return false;
}

// ============================================================================
// AttackRange & SightRange & RangeTest
// ============================================================================

const AttackSequenceEntry* AttackRange::sequence_entry(
    const TargetingState& t, const TargetingConfig& cfg) noexcept {
    int32_t index = t.attack_sequence_index;
    if (index == TargetingState::NO_SEQUENCE_STEP) {
        return nullptr;
    }
    return cfg.entry(cfg.step_id(index));
}

int32_t AttackRange::attack_range(const TargetingState& t) noexcept {
    TargetView* ref = t.reference;
    if (ref != nullptr && ref->entity->type == CONTACT_RANGE_TYPE) {
        return CONTACT_RANGE;
    }
    const TargetingConfig& cfg = *t.config;
    int32_t r;
    if (t.special_load_pending) {
        r = cfg.special_range;
    } else {
        r = cfg.range;
        const AttackSequenceEntry* e = sequence_entry(t, cfg);
        if (e != nullptr && e->range_override != AttackSequenceEntry::NO_OVERRIDE) {
            r = e->range_override;
        }
    }
    if (pathfinding_globals::ADD_CHARACTER_RANGE_TO_RADIUS) {
        r = wrap_add(r, cfg.collision_radius);
    }
    if (pathfinding_globals::LOGIC_CHARACTER_CONTINUOUS_DAMAGE_ATTACK_CLOSER == 0) {
        return r;
    }
    if (!t.movement_component_active) {
        return r;
    }
    if (cfg.attack_sequence_mode == 0) {
        return r;
    }
    if (t.owner->state != entity_state::MOVING) {
        return r;
    }
    return wrap_sub(r, pathfinding_globals::LOGIC_CHARACTER_CONTINUOUS_DAMAGE_ATTACK_CLOSER);
}

int32_t AttackRange::min_range(const TargetingState& t) noexcept {
    const TargetingConfig& cfg = *t.config;
    int32_t minimum = cfg.minimum_range;
    const AttackSequenceEntry* e = sequence_entry(t, cfg);
    if (e != nullptr && e->minimum_range_override != AttackSequenceEntry::NO_OVERRIDE) {
        minimum = e->minimum_range_override;
    }
    if (minimum >= 1 && pathfinding_globals::ADD_CHARACTER_RANGE_TO_RADIUS) {
        minimum = wrap_add(minimum, cfg.collision_radius);
    }
    return minimum;
}

int32_t AttackRange::attack_range_with_radius(const TargetingState* t) noexcept {
    if (t == nullptr || !t->targeting_component_active) {
        return 0;
    }
    return attack_range(*t);
}

int32_t SightRange::sight_range(const TargetingState& t) noexcept {
    const TargetingConfig& cfg = *t.config;
    int32_t r = cfg.sight_range;
    if (cfg.attack_sequence_length >= OVERRIDING_SEQUENCE_LENGTH) {
        const AttackSequenceEntry* e = cfg.entry(cfg.step_id(t.attack_sequence_index));
        if (e != nullptr && e->sight_range_override != AttackSequenceEntry::NO_OVERRIDE) {
            r = e->sight_range_override;
        }
    }
    return r;
}

bool RangeTest::range_test(
    const TargetView& target,
    int32_t x,
    int32_t y,
    int32_t range,
    int32_t minimum_range,
    bool inner_only) noexcept {
    int32_t radius = target.radius();
    int32_t outer_sum = wrap_add(radius, range);
    int32_t outer = wrap_mul(outer_sum, outer_sum);
    int32_t squared = squared_distance(target.x(), target.y(), x, y);
    if (minimum_range >= 1) {
        int32_t inner_sum = wrap_add(radius, minimum_range);
        int32_t inner = wrap_mul(inner_sum, inner_sum);
        bool beyond_inner = squared >= inner;
        return inner_only ? beyond_inner : (squared <= outer && beyond_inner);
    }
    return squared <= outer || inner_only;
}

bool RangeTest::reference_in_range(
    const TargetingState& t, const TargetView& target, int32_t extension) noexcept {
    int32_t r = AttackRange::attack_range(t);
    int32_t minimum = AttackRange::min_range(t);
    return range_test(target, t.owner->x, t.owner->y, wrap_add(r, extension), minimum, false);
}

bool RangeTest::touch(const TargetingState& t, const TargetView& target) noexcept {
    int32_t bound = wrap_add(target.radius(), fixed::div(SightRange::sight_range(t), 2));
    int32_t squared = squared_distance(t.owner->x, t.owner->y, target.x(), target.y());
    return squared <= wrap_mul(bound, bound);
}

// ============================================================================
// ReferenceValidator
// ============================================================================

bool ReferenceValidator::air_only_gate(
    const TargetingConfig& cfg, const TargetView& target) noexcept {
    if (!cfg.attacks_air) {
        return false;
    }
    if (cfg.attacks_ground) {
        return false;
    }
    if (!target.presence_flag()) {
        return false;
    }
    return target.air();
}

bool ReferenceValidator::validate(
    const TargetingState& t,
    const TargetView* target,
    int32_t mode,
    const ValidatorQueries& queries) noexcept {
    const TargetingConfig& cfg = *t.config;
    bool only_buildings = cfg.target_only_buildings;
    if ((cfg.special_range > 0 || cfg.dash_count > 0) &&
        target != nullptr &&
        t.has_hit_target_id(target->id())) {
        return false;
    }
    if (!t.alive_check_bypass) {
        if (target == nullptr || !target->alive()) {
            return false;
        }
    }
    return shared_validate(t, target, false, only_buildings, false, (mode & 1) != 0, queries);
}

bool ReferenceValidator::shared_validate(
    const TargetingState& t,
    const TargetView* target,
    bool skip_team_check,
    bool only_buildings,
    bool acceptance_flag,
    bool mode,
    const ValidatorQueries& queries) noexcept {
    const CombatEntityView* owner = t.owner;
    if (target == nullptr || target->entity == owner) {
        return false;
    }
    if (!skip_team_check && target->entity->team() == owner->team()) {
        return false;
    }
    if ((target->entity->flags & target->entity->resolved_flag_bits().untargetable) != 0) {
        return false;
    }
    if (queries.owner_ignores_fn != nullptr && queries.owner_ignores_fn(queries.ctx, target->id())) {
        return false;
    }

    if (owner->type == TYPE_CHARACTER) {
        if (target->entity->type == TYPE_CONTACT &&
            target->accepts_attacker(owner, acceptance_flag)) {
            return true;
        }
    } else {
        if (owner->type == TYPE_CONTACT &&
            !(queries.non_character_owner_accepts_fn != nullptr &&
              queries.non_character_owner_accepts_fn(queries.ctx, *target))) {
            return false;
        }
        return validator_accepted(t, target, acceptance_flag);
    }

    const TargetingConfig& cfg = *t.config;
    const TargetingConfig* target_cfg = target->config;
    if (target_cfg != nullptr && target_cfg->config_key != nullptr && queries.excluded_config_key != nullptr
        && target_cfg->config_key[0] == queries.excluded_config_key[0]
        && str_equals(target_cfg->config_key, queries.excluded_config_key)) {
        return false;
    }
    if (only_buildings) {
        if (cfg.target_only_buildings && !target->building() && !air_only_gate(cfg, *target)) {
            return false;
        }
        if (!target->building() && !target->tower_flag()) {
            if (!target->presence_flag()) {
                return false;
            }
            if (target_cfg == nullptr || !target_cfg->building_target) {
                return false;
            }
        }
        if (cfg.suck_elixir_speed >= 1 && !target->tower_flag() && !target->summoner_tower_column()) {
            return false;
        }
    }
    if (cfg.target_only_troops && target->building()) {
        return false;
    }
    if (cfg.do_not_target_towers) {
        if (target->summoner_tower_entity || target->tower_flag()) {
            return false;
        }
    }
    if (cfg.target_only_towers &&
        !target->tower_flag() &&
        !target->summoner_tower_entity &&
        !air_only_gate(cfg, *target)) {
        return false;
    }
    if (cfg.target_only_king_tower && !target->tower_flag() && !air_only_gate(cfg, *target)) {
        return false;
    }
    if (target->air() && !cfg.attacks_air) {
        return false;
    }
    if (target->tower_flag()) {
        constexpr int32_t AVATARS_WITH_TOWER_SLOTS = 4;
        constexpr int32_t AVATARS_WITH_STRICT_TOWERS = 6;
        if (queries.avatar_count == AVATARS_WITH_TOWER_SLOTS) {
            bool maps = queries.maps_to_tower_slot_fn != nullptr &&
                        queries.maps_to_tower_slot_fn(queries.ctx, *target);
            if (!target->alive() && maps) {
                return false;
            }
        } else if (queries.avatar_count == AVATARS_WITH_STRICT_TOWERS && !target->alive()) {
            return false;
        }
    }
    if (target->ground() && !cfg.attacks_ground && cfg.attacks_air) {
        return false;
    }
    if (cfg.attack_sequence_mode != 0 &&
        target->presence_flag() &&
        queries.attack_sequence_rejects_fn != nullptr &&
        queries.attack_sequence_rejects_fn(queries.ctx, *target)) {
        return false;
    }
    if (cfg.ignore_targets_with_buff &&
        target->presence_flag() &&
        !cfg.deprioritize_targets_with_buff &&
        target->buff_component_present &&
        queries.carries_ignored_buff_fn != nullptr &&
        queries.carries_ignored_buff_fn(queries.ctx, *target)) {
        return false;
    }
    if (target->presence_flag()) {
        if (target->entity->state == entity_state::JUMPING && !cfg.attacks_air) {
            return false;
        }
        if (target->entity->state == entity_state::INGAME_PATHFIND) {
            return false;
        }
    }
    if (cfg.has_projectile && mode) {
        const bool is_unkillable = (queries.unkillable_fn != nullptr)
            ? queries.unkillable_fn(queries.ctx, *target)
            : ((target->entity->flags & target->entity->resolved_flag_bits().unkillable) != 0);
        if (!is_unkillable) {
            return pending_damage_rule(t, target, queries, acceptance_flag);
        }
    }
    return validator_accepted(t, target, acceptance_flag);
}

// ============================================================================
// TargetPriority
// ============================================================================

int32_t TargetPriority::priority(
    const TargetingState& t,
    const TargetView& candidate,
    const SelectionQueries& queries) noexcept {
    if (t.owner->type != ReferenceValidator::TYPE_CHARACTER) {
        return ORDINARY;
    }
    const TargetingConfig& cfg = *t.config;
    if (cfg.target_only_buildings) {
        if (candidate.building()) {
            return PREFERRED;
        }
        const TargetingConfig* cand_cfg = candidate.config;
        if (candidate.presence_flag() && cand_cfg != nullptr && cand_cfg->building_target) {
            return PREFERRED;
        }
    }
    if (!cfg.ignore_targets_with_buff) {
        return ORDINARY;
    }
    if (!candidate.presence_flag()) {
        return ORDINARY;
    }
    if (!cfg.deprioritize_targets_with_buff) {
        return ORDINARY;
    }
    if (!candidate.buff_component_present) {
        return PREFERRED;
    }
    bool carries = queries.carries_deprioritizing_buff_fn != nullptr &&
                   queries.carries_deprioritizing_buff_fn(queries.ctx, candidate);
    return carries ? ORDINARY : PREFERRED;
}

// ============================================================================
// DefaultTargetSelection
// ============================================================================

DefaultTargetSelection::Ranking DefaultTargetSelection::rank_candidates(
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
    void* validate_ctx) noexcept {
    constexpr int32_t LANE_BONUS_AT_BACK_LINE = 1000;
    constexpr int32_t LANE_BONUS_IN_THE_FIELD = 125;
    constexpr int32_t BACK_LINE_BAND_CELLS = 3;

    TargetView* selected = incumbent;
    int32_t running = threshold;
    for (int32_t i = 0; i < candidate_count; ++i) {
        TargetView* candidate = candidates[i];
        int32_t lane = candidate->entity->lane;
        int32_t distance = approx_distance(
            wrap_sub(candidate->x(), unit_x), wrap_sub(candidate->y(), unit_y));
        int32_t score = wrap_mul(distance, distance);
        if (use_lane_id) {
            int32_t unit_row = fixed::div(unit_y, 500);
            int32_t bonus = 0;
            if (unit_lane == lane) {
                bonus = (unit_row < BACK_LINE_BAND_CELLS ||
                         unit_row >= wrap_sub(arena_height_cells, BACK_LINE_BAND_CELLS))
                    ? LANE_BONUS_AT_BACK_LINE
                    : LANE_BONUS_IN_THE_FIELD;
            }
            score = wrap_sub(score, wrap_mul(bonus, wrap_add(bonus, wrap_mul(2, distance))));
        }
        if (require_matching_lane && unit_lane != lane) {
            continue;
        }
        if (score >= running) {
            continue;
        }
        if (validate_fn == nullptr || validate_fn(validate_ctx, candidate)) {
            selected = candidate;
        }
        running = score;
    }
    return {selected, running};
}

TargetView* DefaultTargetSelection::select_default_target(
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
    void* validate_ctx) noexcept {
    constexpr int32_t NO_SCORE = INT32_MAX_VAL;
    constexpr int32_t LANE_RESTRICTION_TIME_MS = 500;

    TargetView* initial_seed = seed;
    TargetView* current = seed;
    if (queries.alternate_seed_active) {
        TargetView* alternate = queries.alternate_seed;
        if (current != nullptr && current->alive()) {
            if (alternate != nullptr &&
                alternate->alive() &&
                (rules.disable_path_lane_id || alternate->entity->lane == unit_lane)) {
                current = alternate;
            }
        } else if (alternate != nullptr && alternate->alive()) {
            current = alternate;
        }
    }
    if (current != nullptr && current->tower_flag() && queries.suppress_tower_seed) {
        current = nullptr;
    }
    if (queries.alternate_goal_mode && !queries.special_objects_active) {
        return initial_seed;
    }
    if (queries.special_objects_active) {
        int32_t threshold = seed_distance_score(current, unit_x, unit_y);
        for (int32_t i = 0; i < queries.special_object_count; ++i) {
            TargetView* object = queries.special_objects[i];
            if (!object->alive() ||
                object->entity->side == queries.unit_side ||
                config_key_matches(object, queries.excluded_config_key)) {
                continue;
            }
            int32_t distance = approx_distance(
                wrap_sub(object->x(), unit_x), wrap_sub(object->y(), unit_y));
            int32_t score = wrap_mul(distance, distance);
            if (score < threshold) {
                current = object;
                threshold = score;
            }
        }
        return current;
    }

    int32_t expected = queries.expected_candidate_count();
    if (candidate_count != expected &&
        !rules.princess_towers_always_default &&
        queries.alternate_seed_active) {
        return current;
    }
    int32_t threshold = NO_SCORE;
    if (!queries.suppress_tower_seed && !queries.plugin_override && current != nullptr) {
        threshold = seed_distance_score(current, unit_x, unit_y);
    }
    if (rules.x_position_based_tower_targeting) {
        if (candidate_count == 0) {
            return current;
        }
        bool restrict_to_lane = !queries.suppress_tower_seed && !queries.plugin_override;
        TargetView* chosen = nullptr;
        int32_t smallest_dx = NO_SCORE;
        for (int32_t i = 0; i < candidate_count; ++i) {
            TargetView* candidate = candidates[i];
            bool same_lane = candidate->entity->lane == unit_lane;
            if (restrict_to_lane && !same_lane) {
                if (elapsed_ms < LANE_RESTRICTION_TIME_MS) {
                    continue;
                }
                if (candidate_count == 1) {
                    continue;
                }
            }
            int32_t dx = java_abs(wrap_sub(candidate->x(), unit_x));
            if (dx < smallest_dx) {
                chosen = candidate;
                smallest_dx = dx;
            }
        }
        if (chosen != nullptr) {
            int32_t distance = approx_distance(
                wrap_sub(chosen->x(), unit_x), wrap_sub(chosen->y(), unit_y));
            int32_t score = wrap_mul(distance, distance);
            if (score < threshold && (validate_fn == nullptr || validate_fn(validate_ctx, chosen))) {
                current = chosen;
            }
        }
        return current;
    }
    bool require_matching_lane = rules.princess_towers_always_default && candidate_count < expected;
    return rank_candidates(
        unit_x,
        unit_y,
        unit_lane,
        arena_height_cells,
        candidates,
        candidate_count,
        current,
        threshold,
        rules.use_lane_id,
        require_matching_lane,
        validate_fn,
        validate_ctx).selected;
}

// ============================================================================
// ReferenceSetter
// ============================================================================

void ReferenceSetter::set_reference(
    TargetingState& t,
    TargetView* reference,
    bool force_refresh,
    bool suppress_wind_up_reload,
    bool skip_recheck,
    const SelectionQueries* queries,
    TargetingOutcome& outcome) noexcept {
    if (t.reference == reference && !force_refresh) {
        t.store_reference_position();
        return;
    }
    const TargetingConfig& cfg = *t.config;
    t.previous_reference = t.reference;
    t.reference = reference;
    t.kept_by_pending_damage_check = false;
    t.hit_started = false;

    if (reference != nullptr) {
        int32_t r = AttackRange::attack_range(t);
        int32_t minimum = AttackRange::min_range(t);
        bool in_range = RangeTest::range_test(*reference, t.owner->x, t.owner->y, r, minimum, false);
        if (in_range) {
            if (cfg.attack_sequence_mode != 0 || cfg.load_after_retarget) {
                t.clear_attack();
            } else if (t.attack_timer_ms >= 1 &&
                       cfg.has_on_starting_attack_action &&
                       queries != nullptr &&
                       queries->on_starting_attack_fn != nullptr) {
                queries->on_starting_attack_fn(queries->ctx);
            }
        } else {
            bool winds_up_before_hitting = cfg.load_first_hit || cfg.load_after_retarget;
            if (winds_up_before_hitting && t.attack_timer_ms != 0) {
                int32_t hit_speed = cfg.hit_speed;
                int32_t into_the_hit = hit_speed == 0
                    ? t.attack_timer_ms
                    : wrap_sub(t.attack_timer_ms, wrap_mul(fixed::div(t.attack_timer_ms, hit_speed), hit_speed));
                t.load_timer_ms = wrap_sub(cfg.load_time, into_the_hit);
                t.attack_timer_ms = 0;
                t.hit_in_progress = false;
                t.hit_in_progress_without_reference = false;
            } else if (!winds_up_before_hitting) {
                t.clear_attack();
            }
        }
        if (!skip_recheck && queries != nullptr && queries->validate_fn != nullptr) {
            (void)queries->validate_fn(queries->ctx, reference, ReferenceValidator::MODE_RECHECK);
        }
    } else {
        if (cfg.load_first_hit || cfg.load_after_retarget) {
            if (t.globals.load_first_hit_reset_timer_when_zapped && !suppress_wind_up_reload) {
                t.clear_attack();
                t.load_timer_ms = cfg.load_time;
            }
        } else if (cfg.attack_sequence_mode != 0 || cfg.reset_hit_timer_when_no_target) {
            t.clear_attack();
        } else if (cfg.dash_cooldown > 0 && (cfg.dash_min_range > 0 || cfg.dash_max_range >= 1)) {
            bool jumping_dash = t.owner->state == entity_state::DASHING && cfg.jump_height > 0;
            if (!jumping_dash) {
                if (!(t.dash_windup_ms >= 1 && cfg.jump_height >= 1)) {
                    t.dash_windup_ms = 0;
                }
                outcome.resume_requested = true;
            }
        }
    }
    t.special_load_pending = false;
    t.special_load_timer_ms = 0;
    if (t.target_lost_timer_ms == 0 && t.movement_component_active) {
        outcome.request_route_preparation();
    }
    if (t.reference_listener != nullptr) {
        t.reference_listener(t.reference_listener_ctx, reference);
    }
    t.store_reference_position();
}

// ============================================================================
// CandidateSelector
// ============================================================================

void CandidateSelector::select(
    TargetingState& t,
    bool use_all,
    bool buildings_only,
    const SelectionQueries& queries,
    TargetingOutcome& outcome) noexcept {
    if (t.reference != nullptr && t.target_locking_buffs > 0) {
        return;
    }
    int32_t state = t.owner->state;
    if (state == entity_state::DASHING || state == entity_state::JUMPING) {
        return;
    }
    if ((t.owner->flags & t.owner->resolved_flag_bits().lock_target) != 0) {
        return;
    }

    const TargetingConfig& cfg = *t.config;
    int32_t sight = SightRange::sight_range(t);
    if (pathfinding_globals::ADD_CHARACTER_RANGE_TO_RADIUS) {
        sight = wrap_add(sight, cfg.collision_radius);
    }
    int32_t minimum = AttackRange::min_range(t);
    int32_t building_extra = pathfinding_globals::EXTRA_SIGHT_RANGE_TO_BUILDING;
    int32_t crown_extra = pathfinding_globals::EXTRA_SIGHT_RANGE_TO_CROWN_TOWERS;

    TargetView* candidates[MAX_ENTITIES];
    int32_t candidate_count = 0;
    if (use_all) {
        if (queries.all_candidates_fn != nullptr) {
            candidate_count = queries.all_candidates_fn(queries.ctx, candidates, MAX_ENTITIES);
        }
    } else {
        if (queries.candidates_fn != nullptr) {
            int32_t max_extra = crown_extra > building_extra ? crown_extra : building_extra;
            candidate_count = queries.candidates_fn(
                queries.ctx, t.owner->x, t.owner->y, wrap_add(max_extra, sight), candidates, MAX_ENTITIES);
        }
    }

    TargetView* best = nullptr;
    int32_t best_distance = INT32_MAX_VAL;
    int32_t best_priority = TargetPriority::ORDINARY;
    int32_t best_hit_points = INT32_MAX_VAL;

    auto validate_take = [&](TargetView* cand) noexcept -> bool {
        return queries.validate_fn != nullptr &&
               queries.validate_fn(queries.ctx, cand, ReferenceValidator::MODE_TAKE);
    };

    const int32_t owner_team = t.owner->team();
    const int32_t owner_x = t.owner->x;
    const int32_t owner_y = t.owner->y;

    for (int32_t i = 0; i < candidate_count; ++i) {
        TargetView* candidate = candidates[i];
        // Cheap pure-data pre-checks BEFORE expensive indirect validate_take() (100% pure const, zero side effects!)
        if (candidate->entity == t.owner || !candidate->alive()) {
            continue;
        }
        if (candidate->entity->team() == owner_team) {
            continue;
        }
        if (buildings_only && !candidate->building()) {
            continue;
        }
        if (candidate->hidden_countdown_ms > 0) {
            continue;
        }
        if (minimum >= 1 &&
            !RangeTest::range_test(*candidate, owner_x, owner_y, 0, minimum, true)) {
            continue;
        }
        int32_t squared = RangeTest::squared_distance(
            owner_x, owner_y, candidate->x(), candidate->y());
        int32_t reduction = candidate->squared_distance_reduction();
        int32_t reach = wrap_add(candidate->radius(), sight);
        bool tower_like = false;
        if (!cfg.is_building) {
            const TargetingConfig* cand_cfg = candidate->config;
            if (candidate->presence_flag() &&
                cand_cfg != nullptr &&
                cand_cfg->sight_range_for_characters >= 1) {
                reach = cand_cfg->sight_range_for_characters > cfg.range
                    ? cand_cfg->sight_range_for_characters
                    : cfg.range;
                reach = wrap_add(reach, candidate->radius());
                if (cfg.dash_cooldown > 0) {
                    reach = reach > cfg.dash_max_range ? reach : cfg.dash_max_range;
                    reach = wrap_add(reach, candidate->radius());
                }
                tower_like = true;
            }
        }
        int32_t extra = candidate->crown_tower()
            ? crown_extra
            : (candidate->building() ? building_extra : 0);
        int32_t total = wrap_add(extra, reach);
        int32_t diff = wrap_sub(squared, reduction);
        int32_t reduced = diff > 0 ? diff : 0;
        if (static_cast<uint32_t>(reduced) > static_cast<uint32_t>(wrap_mul(total, total)) && !use_all) {
            continue;
        }
        int32_t clip = cfg.sight_clip;
        if (!(clip < 1 || use_all || tower_like || t.owner->building)) {
            int32_t raw_behind = wrap_sub(total, clip);
            int32_t behind = raw_behind > 0 ? raw_behind : 0;
            int32_t dy = wrap_sub(candidate->y(), owner_y);
            if (owner_team == 0) {
                if (dy < wrap_neg(behind)) {
                    continue;
                }
            } else if (dy > behind) {
                continue;
            }
        }
        int32_t clip_side = cfg.sight_clip_side;
        if (!(tower_like || use_all || clip_side < 1)) {
            int32_t raw_sideways = wrap_sub(total, clip_side);
            int32_t sideways = raw_sideways > 0 ? raw_sideways : 0;
            uint32_t abs_dx = static_cast<uint32_t>(java_abs(wrap_sub(candidate->x(), owner_x)));
            if (abs_dx > static_cast<uint32_t>(sideways)) {
                continue;
            }
        }
        if (!validate_take(candidate)) {
            continue;
        }
        int32_t prio = TargetPriority::priority(t, *candidate, queries);
        if (cfg.target_lowest_hp) {
            int32_t hp = candidate->hit_points_present ? candidate->hit_points : INT32_MAX_VAL;
            if (hp < best_hit_points) {
                best_hit_points = hp;
                best = candidate;
            }
            continue;
        }
        if (prio > best_priority) {
            best = candidate;
            best_distance = reduced;
            best_priority = prio;
        } else if (reduced < best_distance && prio >= best_priority) {
            best = candidate;
            best_distance = reduced;
            best_priority = prio;
        }
    }
    if (queries.release_candidates_fn != nullptr) {
        queries.release_candidates_fn(queries.ctx);
    }

    if (best != nullptr) {
        ReferenceSetter::set_reference(t, best, false, true, false, &queries, outcome);
        return;
    }
    TargetView* chosen = nullptr;
    if (t.reference != nullptr &&
        t.movement_component_active &&
        t.route_leads_away &&
        pathfinding_globals::LOGIC_PATHFIND_BACKWARDS_TRY_KEEP_TARGET &&
        validate_take(t.reference)) {
        chosen = t.reference;
    }
    if (chosen == nullptr && queries.default_target_fn != nullptr) {
        chosen = queries.default_target_fn(queries.ctx);
    }
    if (validate_take(chosen)) {
        ReferenceSetter::set_reference(t, chosen, false, true, false, &queries, outcome);
        return;
    }
    if (queries.touchdown_mode) {
        ReferenceSetter::set_reference(t, nullptr, false, true, false, &queries, outcome);
    }
}

// ============================================================================
// MultiTargetLookup
// ============================================================================

TargetView* MultiTargetLookup::lookup(
    const TargetingState& t, int32_t index, const Queries& queries) noexcept {
    const TargetingConfig& cfg = *t.config;
    int32_t owner_x = t.owner->x;
    int32_t owner_y = t.owner->y;
    int32_t sight = SightRange::sight_range(t);
    if (pathfinding_globals::ADD_CHARACTER_RANGE_TO_RADIUS) {
        sight = wrap_add(sight, cfg.collision_radius);
    }
    int32_t minimum = cfg.minimum_range;
    int32_t building_extra = pathfinding_globals::EXTRA_SIGHT_RANGE_TO_BUILDING;
    int32_t crown_extra = pathfinding_globals::EXTRA_SIGHT_RANGE_TO_CROWN_TOWERS;
    int32_t max_extra = crown_extra > building_extra ? crown_extra : building_extra;

    TargetView* candidates[MAX_ENTITIES];
    int32_t candidate_count = queries.lookup_candidates_fn != nullptr
        ? queries.lookup_candidates_fn(
              queries.base.ctx, owner_x, owner_y, wrap_add(sight, max_extra), candidates, MAX_ENTITIES)
        : 0;

    bool remembers = cfg.remembers_targets_at(t.attack_sequence_index);
    TargetView* best = nullptr;
    int32_t best_priority = TargetPriority::ORDINARY;
    int32_t best_distance = INT32_MAX_VAL;

    auto validate_take = [&](TargetView* cand) noexcept -> bool {
        return queries.base.validate_fn != nullptr &&
               queries.base.validate_fn(queries.base.ctx, cand, ReferenceValidator::MODE_TAKE);
    };

    for (int32_t i = 0; i < candidate_count; ++i) {
        TargetView* candidate = candidates[i];
        if (index > 0 && lookup(t, index - 1, queries) == candidate) {
            continue;
        }
        if (candidate == t.reference) {
            continue;
        }
        if (!validate_take(candidate)) {
            continue;
        }
        if (candidate->hidden_countdown_ms > 0) {
            continue;
        }
        int32_t squared = RangeTest::squared_distance(owner_x, owner_y, candidate->x(), candidate->y());
        if (minimum >= 1) {
            int32_t floor_sq = wrap_mul(minimum, minimum);
            if (pathfinding_globals::ADD_CHARACTER_RANGE_TO_RADIUS) {
                int32_t edge = wrap_sub(wrap_add(cfg.collision_radius, minimum), candidate->radius());
                floor_sq = wrap_mul(edge, edge);
            }
            if (squared < floor_sq) {
                continue;
            }
        }
        int32_t prio = TargetPriority::priority(t, *candidate, queries.base);
        if (remembers && t.has_remembered_target_id(candidate->id())) {
            prio = wrap_add(prio, REMEMBERED_PRIORITY);
        }
        int32_t extra = candidate->crown_tower()
            ? crown_extra
            : (candidate->building() ? building_extra : 0);
        int32_t reach = wrap_add(wrap_add(candidate->radius(), sight), extra);
        if (squared > wrap_mul(reach, reach)) {
            continue;
        }
        int32_t clip = cfg.sight_clip;
        if (clip >= 1 && !t.owner->building) {
            int32_t raw_behind = wrap_sub(reach, clip);
            int32_t behind = raw_behind > 0 ? raw_behind : 0;
            int32_t dy = wrap_sub(candidate->y(), owner_y);
            if (t.owner->team() == 0) {
                if (dy < wrap_neg(behind)) {
                    continue;
                }
            } else if (dy > behind) {
                continue;
            }
        }
        int32_t clip_side = cfg.sight_clip_side;
        if (clip_side >= 1) {
            int32_t raw_sideways = wrap_sub(reach, clip_side);
            int32_t sideways = raw_sideways > 0 ? raw_sideways : 0;
            uint32_t abs_dx = static_cast<uint32_t>(java_abs(wrap_sub(candidate->x(), owner_x)));
            if (abs_dx > static_cast<uint32_t>(sideways)) {
                continue;
            }
        }
        if (prio > best_priority) {
            best = candidate;
            best_priority = prio;
            best_distance = squared;
        } else if (squared < best_distance && prio >= best_priority) {
            best = candidate;
            best_priority = prio;
            best_distance = squared;
        }
    }
    if (queries.base.release_candidates_fn != nullptr) {
        queries.base.release_candidates_fn(queries.base.ctx);
    }
    if (best == nullptr || !validate_take(best)) {
        return nullptr;
    }
    return RangeTest::range_test(
               *best, owner_x, owner_y, AttackRange::attack_range(t), AttackRange::min_range(t), false)
        ? best
        : nullptr;
}

// ============================================================================
// RemovalNotice
// ============================================================================

void RemovalNotice::entity_removed(
    TargetingState& t, const TargetView* removed, TargetView* replacement) noexcept {
    const TargetingConfig& cfg = *t.config;
    if (t.reference != nullptr && t.reference == removed) {
        if (replacement != nullptr) {
            t.reference = replacement;
            if (cfg.attack_sequence_mode != 0) {
                t.clear_attack();
            }
            t.kept_by_pending_damage_check = false;
            retarget_load(t, cfg);
        } else {
            bool was_kept = t.kept_by_pending_damage_check;
            t.reference = nullptr;
            t.kept_by_pending_damage_check = false;
            if (!was_kept) {
                retarget_load(t, cfg);
            }
        }
    }
    if (t.previous_reference != nullptr && t.previous_reference == removed) {
        t.previous_reference = nullptr;
    }
    if (cfg.remembers_any_targets() && removed != nullptr) {
        t.remove_first_remembered_target_id(removed->id());
    }
}

// ============================================================================
// DirectHit & HitApplication
// ============================================================================

void DirectHit::resolve(
    TargetingState& t,
    TargetView* target,
    int32_t dmg,
    bool missed,
    const HitQueries& queries) noexcept {
    const TargetingConfig& cfg = *t.config;
    int32_t tower_dmg = crown_tower_damage(cfg.crown_tower_damage_percent, dmg);
    bool owner_moves = queries.owner_movement_on_fn != nullptr &&
                       queries.owner_movement_on_fn(queries.ctx);
    int32_t hit_id = queries.next_hit_id_fn != nullptr ? queries.next_hit_id_fn(queries.ctx) : 0;
    if (queries.hit_listeners_fn != nullptr && queries.hit_listeners_fn(queries.ctx) && !missed) {
        if (queries.listened_damage_fn != nullptr) {
            dmg = queries.listened_damage_fn(queries.ctx, dmg, hit_id, false);
            tower_dmg = queries.listened_damage_fn(queries.ctx, tower_dmg, hit_id, true);
        }
    }
    if (cfg.area_damage_radius >= 1 && !missed) {
        int32_t x = cfg.self_as_aoe_center ? t.owner->x : t.last_reference_x;
        int32_t y = cfg.self_as_aoe_center ? t.owner->y : t.last_reference_y;
        if (queries.area_damage_fn != nullptr) {
            queries.area_damage_fn(queries.ctx, x, y, cfg.area_damage_radius, dmg, tower_dmg, hit_id);
        }
        if (queries.step_pushback_fn != nullptr) {
            queries.step_pushback_fn(queries.ctx, nullptr);
        }
        return;
    }
    if (target == nullptr || missed) {
        return;
    }
    int32_t direction_x = wrap_sub(t.last_reference_x, t.owner->x);
    int32_t direction_y = wrap_sub(t.last_reference_y, t.owner->y);
    if (queries.step_pushback_fn != nullptr) {
        queries.step_pushback_fn(queries.ctx, target);
    }
    int32_t dealt = target->crown_tower_target ? tower_dmg : dmg;
    if (queries.deal_damage_fn != nullptr) {
        queries.deal_damage_fn(queries.ctx, target, dealt, hit_id, direction_x, direction_y);
    }
    if (queries.direct_hit_dealt_fn != nullptr) {
        queries.direct_hit_dealt_fn(queries.ctx);
    }
    if (owner_moves && queries.attack_recoil_fn != nullptr) {
        queries.attack_recoil_fn(queries.ctx, t.last_reference_x, t.last_reference_y);
    }
}

bool HitApplication::apply(TargetingState& t, TargetView* target, const HitQueries& queries) {
    return apply(t, target, -1, true, queries);
}

bool HitApplication::apply(
    TargetingState& t, TargetView* target, int32_t sequence_index, const HitQueries& queries) {
    return apply(t, target, sequence_index, true, queries);
}

bool HitApplication::apply(
    TargetingState& t,
    TargetView* target,
    int32_t sequence_index,
    bool last,
    const HitQueries& queries) {
    const TargetingConfig& cfg = *t.config;
    const TargetingGlobals& globals = t.globals;
    t.hit_started = true;
    if (queries.attack_forbidden_fn != nullptr && queries.attack_forbidden_fn(queries.ctx)) {
        return true;
    }
    bool missed = cancelled_for_distance(t, target, cfg, globals);
    if (!missed && queries.hit_allowed_fn != nullptr) {
        queries.hit_allowed_fn(queries.ctx);
    }
    if (!(cfg.load_first_hit && globals.load_first_hit_keep_loaded_after_discard && missed)) {
        t.load_timer_ms = cfg.load_time;
    }
    bool special = special_due(t, cfg);
    if (special) {
        t.special_charge_timer_ms = 0;
    } else if (cfg.special_charge_time <= 0) {
        t.special_charge_timer_ms = wrap_add(t.special_charge_timer_ms, 1);
    }
    int32_t dmg = special ? queries.call_special_damage() : queries.call_damage();
    if (!missed && queries.attack_counted_fn != nullptr) {
        queries.attack_counted_fn(queries.ctx);
    }
    if (cfg.stop_time_after_attack >= 1) {
        t.attack_block_timer_ms = cfg.stop_time_after_attack;
    }
    bool entry_decides = queries.entry_decides_projectile_fn != nullptr &&
                         queries.entry_decides_projectile_fn(queries.ctx);
    bool fires = entry_decides
        ? (queries.entry_fires_fn != nullptr && queries.entry_fires_fn(queries.ctx))
        : (cfg.has_projectile || (special && cfg.has_special_projectile));
    bool entry_action = queries.entry_action_fn != nullptr &&
                        queries.entry_action_fn(queries.ctx);
    bool proj_overridden = queries.projectile_overridden_fn != nullptr &&
                           queries.projectile_overridden_fn(queries.ctx);
    if (proj_overridden && (!fires || entry_action)) {
        throw std::logic_error(
            "a buff's projectile in place of a direct hit or an attack sequence entry's action is not modelled");
    }
    if (entry_action) {
        if (queries.run_entry_action_fn != nullptr) {
            queries.run_entry_action_fn(queries.ctx, target);
        }
        if (!missed && queries.buff_on_damage_fn != nullptr) {
            queries.buff_on_damage_fn(queries.ctx, target);
        }
    } else if (!fires) {
        dmg = charged_damage(cfg, dmg, queries);
        DirectHit::resolve(t, target, dmg, missed, queries);
        if (!missed && queries.buff_on_damage_fn != nullptr) {
            queries.buff_on_damage_fn(queries.ctx, target);
        }
    } else if (!missed) {
        if (queries.launch_projectiles_fn != nullptr) {
            queries.launch_projectiles_fn(queries.ctx, t, target, sequence_index, special);
        }
    }
    bool special_load = t.special_load_pending;
    t.special_load_pending = false;
    if (!missed) {
        if (queries.run_attack_action_fn != nullptr) {
            queries.run_attack_action_fn(queries.ctx, target);
        }
        if (queries.run_attack_self_action_fn != nullptr) {
            queries.run_attack_self_action_fn(queries.ctx);
        }
    }
    bool has_listeners = queries.hit_listeners_fn != nullptr && queries.hit_listeners_fn(queries.ctx);
    if (!missed && !entry_action && !special_load && last && has_listeners) {
        if (queries.attack_ended_fn != nullptr) {
            queries.attack_ended_fn(queries.ctx);
        }
    }
    if (!missed && last && queries.run_additional_attack_action_fn != nullptr) {
        queries.run_additional_attack_action_fn(queries.ctx, target);
    }
    bool skips_end = queries.skips_end_of_discarded_hit_fn != nullptr &&
                     queries.skips_end_of_discarded_hit_fn(queries.ctx);
    if (!missed || !skips_end) {
        if (queries.hit_ended_fn != nullptr) {
            queries.hit_ended_fn(queries.ctx);
        }
    }
    return missed;
}

// ============================================================================
// AttackTimerAdvance
// ============================================================================

void AttackTimerAdvance::advance(
    TargetingState& t, const TargetingConfig& cfg, const TargetingQueries& queries) noexcept {
    if (queries.call_attack_timers_held()) {
        t.attack_timer_ms = 0;
        t.hit_in_progress_without_reference = false;
        t.attack_time_rounded_up = false;
        return;
    }

    int32_t base;
    int32_t index = t.attack_sequence_index;
    if (index != TargetingState::NO_SEQUENCE_STEP) {
        const AttackSequenceEntry* e = cfg.entry(cfg.step_id(index));
        int32_t mult = e == nullptr
            ? AttackSequenceEntry::DEFAULT_HIT_SPEED_MULTIPLIER
            : e->hit_speed_multiplier;
        base = fixed::div(mult, 2);
    } else {
        base = TargetingQueries::TICK_MS;
    }
    int32_t step = queries.call_scale_time_step(base);
    int32_t hit_speed = cfg.hit_speed;
    if (step < 1) {
        t.hit_in_progress_without_reference = false;
        return;
    }

    int32_t attack_time = t.attack_timer_ms;
    bool round_up = t.charge_strike || t.instant_hit;
    if (attack_time == 0 && !round_up && t.attack_start_delay_ms >= 1) {
        t.attack_timer_ms = 0;
        t.hit_in_progress_without_reference = false;
        int32_t clamped = t.attack_start_delay_ms > TargetingQueries::TICK_MS
            ? t.attack_start_delay_ms
            : TargetingQueries::TICK_MS;
        t.attack_start_delay_ms = wrap_sub(clamped, TargetingQueries::TICK_MS);
        return;
    }
    if (attack_time == 0 && !round_up) {
        int32_t load_time = cfg.load_time;
        int32_t countdown = t.load_timer_ms;
        if (load_time <= hit_speed) {
            attack_time = wrap_sub(load_time, countdown);
            t.attack_timer_ms = attack_time;
            t.load_timer_ms = load_time;
            int32_t into_the_hit = wrap_sub(
                attack_time, wrap_mul(fixed::div_or_zero(attack_time, hit_speed), hit_speed));
            if (into_the_hit >= load_time) {
                if (t.reference != nullptr) {
                    t.hit_in_progress_without_reference = true;
                }
            } else {
                t.hit_in_progress_without_reference = false;
            }
        } else if (countdown <= hit_speed) {
            if (t.reference != nullptr) {
                t.hit_in_progress_without_reference = true;
            }
            t.load_timer_ms = 0;
        } else {
            t.attack_timer_ms = 0;
            t.hit_in_progress_without_reference = false;
            return;
        }
    }

    if (round_up) {
        t.charge_strike = false;
        t.instant_hit = false;
        t.attack_time_rounded_up = true;
        int32_t whole_hits = wrap_mul(fixed::div_or_zero(attack_time, hit_speed), hit_speed);
        t.attack_timer_ms = wrap_add(wrap_add(attack_time, hit_speed), wrap_sub(whole_hits, attack_time));
        return;
    }

    int32_t burst = t.burst_progress_ms;
    if (burst >= 1) {
        t.burst_progress_ms = wrap_add(burst, step);
    }
    if (burst != 0 && cfg.burst_affect_animation) {
        t.attack_time_rounded_up = false;
        return;
    }
    t.attack_timer_ms = wrap_add(attack_time, step);
    t.attack_time_rounded_up = false;
}

// ============================================================================
// TargetingVisit
// ============================================================================

void TargetingVisit::clear_reference(
    TargetingState& t, CombatEntityView& /*e*/, TargetingOutcome& outcome) noexcept {
    ReferenceSetter::set_reference(t, nullptr, false, false, false, nullptr, outcome);
}

void TargetingVisit::attack_reset(TargetingState& t, TargetingOutcome& outcome) noexcept {
    if (t.burst_delay_timer_ms != 0) {
        return;
    }
    t.clear_attack();
    outcome.resume_requested = true;
}

void TargetingVisit::targeting_visit(
    TargetingState& t,
    CombatEntityView& e,
    MovementView* movement,
    const TargetingQueries& queries,
    TargetingOutcome& outcome) noexcept {
    const TargetingConfig& cfg = *t.config;
    const TargetingGlobals& globals = t.globals;
    int32_t step = TargetingQueries::TICK_MS;

    bool skip_selection = t.skip_selection_next_visit;
    t.skip_selection_next_visit = false;
    t.load_timer_ms = wrap_sub(t.load_timer_ms > step ? t.load_timer_ms : step, step);
    t.retarget_cooldown_ms = wrap_sub(
        t.retarget_cooldown_ms > step ? t.retarget_cooldown_ms : step, step);

    int32_t state = e.state;
    if (state == entity_state::SPAWN_PATHFIND ||
        state == entity_state::INGAME_PATHFIND ||
        state == entity_state::MORPHING) {
        return;
    }
    if (t.reference != nullptr) {
        t.last_reference_x = t.reference->x();
        t.last_reference_y = t.reference->y();
        t.last_reference_z = t.reference->z();
    }
    if (state == entity_state::DASHING) {
        visit_apply_dash_hits(t, e, movement, cfg, queries);
    }

    bool pushback_blocks = false;
    bool attack_pushback_runs = false;
    if (movement != nullptr) {
        pushback_blocks = movement->pushback_in_flight != 0 || movement->block_countdown > 0;
        attack_pushback_runs = movement->attack_pushback != 0;
    }
    if (cfg.special_charge_time >= 1) {
        t.special_charge_timer_ms = wrap_add(t.special_charge_timer_ms, step);
    }
    int32_t attack_block_on_entry = t.attack_block_timer_ms;
    if (attack_block_on_entry >= 1) {
        t.attack_block_timer_ms = wrap_sub(
            attack_block_on_entry > step ? attack_block_on_entry : step, step);
        if (t.attack_block_timer_ms == 0) {
            t.clear_attack();
        }
    }
    if (t.resume_delay_ms >= 1) {
        t.resume_delay_elapsed_ms = wrap_add(t.resume_delay_elapsed_ms, step);
        if (t.resume_delay_elapsed_ms < t.resume_delay_ms) {
            return;
        }
        t.resume_delay_elapsed_ms = 0;
        t.resume_delay_ms = 0;
        if (t.visit_suspended) {
            return;
        }
        t.attack_timer_ms = 1;
        t.attack_resume_flag = true;
    } else if (t.visit_suspended) {
        return;
    }
    if (t.visit_hold_ms >= 1) {
        t.visit_hold_ms = wrap_sub(t.visit_hold_ms > step ? t.visit_hold_ms : step, step);
        return;
    }

    bool reference_in_range = visit_check_reference_still_reachable(t, e, cfg, globals);
    if (cfg.reselects_every_visit && t.retarget_cooldown_ms == 0) {
        clear_reference(t, e, outcome);
    }
    t.kept_by_pending_damage_check = false;
    bool may_attack = visit_decide_keep_reference(t, queries, cfg, globals, reference_in_range);
    if (!may_attack) {
        visit_reselect(t, e, cfg, attack_block_on_entry, skip_selection, queries, outcome);
    }
    visit_keep_dash_windup_consistent(t, e, cfg, queries);

    if (attack_block_on_entry > 0) {
        visit_tail(t, e, cfg, globals, outcome, false);
        return;
    }
    if (state == entity_state::DASHING || state == entity_state::JUMPING) {
        t.dash_windup_ms = 0;
        t.clear_attack();
        visit_tail(t, e, cfg, globals, outcome, false);
        return;
    }
    visit_run_attack_logic(
        t, e, movement, cfg, globals, queries, outcome, pushback_blocks, attack_pushback_runs);
}

// ============================================================================
// SelectionChain
// ============================================================================

void SelectionChain::begin_tick() noexcept {
    selection_done = false;
    selection_result = nullptr;
    outcome.clear();
}

void SelectionChain::register_tower(TargetView* tower) noexcept {
    if (registered_tower_count < MAX_REGISTERED_TOWERS) {
        registered_towers[registered_tower_count++] = tower;
    }
}

void SelectionChain::clear_default_targets() noexcept {
    registered_tower_count = 0;
    seed = nullptr;
}

void SelectionChain::unregister(const CombatEntityView* entity) noexcept {
    if (entity == nullptr) {
        return;
    }
    int32_t out = 0;
    for (int32_t i = 0; i < registered_tower_count; ++i) {
        if (registered_towers[i]->entity != entity) {
            registered_towers[out++] = registered_towers[i];
        }
    }
    registered_tower_count = out;
    if (seed != nullptr && seed->entity == entity) {
        seed = nullptr;
    }
    if (state != nullptr && state->reference != nullptr && state->reference->entity == entity) {
        state->reference = nullptr;
    }
}

bool SelectionChain::validate(const TargetView* candidate, int32_t mode) const noexcept {
    return ReferenceValidator::validate(*state, candidate, mode, validator_queries);
}

TargetView* SelectionChain::default_target() noexcept {
    auto val_fn = +[](void* c, TargetView* cand) noexcept -> bool {
        const auto* self = static_cast<const SelectionChain*>(c);
        return self->validate(cand, ReferenceValidator::MODE_TAKE);
    };
    return DefaultTargetSelection::select_default_target(
        state->owner->x,
        state->owner->y,
        state->owner->lane,
        state->owner->delay,
        arena_height_cells,
        seed,
        registered_towers,
        registered_tower_count,
        default_selection_rules,
        default_selection_queries,
        val_fn,
        this);
}

TargetView* SelectionChain::run_selection() noexcept {
    if (selection_done) {
        return selection_result;
    }
    SelectionQueries sq = as_selection_queries();
    CandidateSelector::select(*state, false, false, sq, outcome);
    selection_result = state->reference;
    selection_done = true;
    return selection_result;
}

TargetView* SelectionChain::multi_target(int32_t index, bool unique) {
    if (unique) {
        throw std::logic_error("a list of unique extra targets is not modelled");
    }
    MultiTargetLookup::Queries mq = as_multi_target_queries();
    return MultiTargetLookup::lookup(*state, index, mq);
}

SelectionQueries SelectionChain::as_selection_queries() noexcept {
    SelectionQueries q{};
    q.ctx = this;
    q.candidates_fn = +[](void* c, int32_t x, int32_t y, int32_t r,
                          TargetView** out_buf, int32_t max_out) noexcept -> int32_t {
        auto* self = static_cast<SelectionChain*>(c);
        if (self->spatial.target_candidates_fn == nullptr) return 0;
        return self->spatial.target_candidates_fn(self->spatial.ctx, x, y, r, out_buf, max_out);
    };
    q.all_candidates_fn = +[](void* c, TargetView** out_buf, int32_t max_out) noexcept -> int32_t {
        auto* self = static_cast<SelectionChain*>(c);
        if (self->spatial.all_candidates_fn == nullptr) return 0;
        return self->spatial.all_candidates_fn(self->spatial.ctx, out_buf, max_out);
    };
    if (spatial.release_fn != nullptr) {
        q.release_candidates_fn = +[](void* c) noexcept {
            auto* self = static_cast<SelectionChain*>(c);
            self->spatial.release_fn(self->spatial.ctx);
        };
    }
    q.validate_fn = +[](void* c, TargetView* cand, int32_t mode) noexcept -> bool {
        return static_cast<const SelectionChain*>(c)->validate(cand, mode);
    };
    q.carries_deprioritizing_buff_fn = +[](void* c, const TargetView& cand) noexcept -> bool {
        auto* self = static_cast<SelectionChain*>(c);
        return self->deprioritizing_buff_carrier_fn != nullptr &&
               self->deprioritizing_buff_carrier_fn(self->hooks_ctx, cand);
    };
    q.default_target_fn = +[](void* c) noexcept -> TargetView* {
        return static_cast<SelectionChain*>(c)->default_target();
    };
    q.on_starting_attack_fn = +[](void* c) noexcept {
        auto* self = static_cast<SelectionChain*>(c);
        if (self->on_starting_attack_fn != nullptr) {
            self->on_starting_attack_fn(self->hooks_ctx);
        }
    };
    return q;
}

MultiTargetLookup::Queries SelectionChain::as_multi_target_queries() noexcept {
    MultiTargetLookup::Queries mq{};
    mq.base = as_selection_queries();
    mq.lookup_candidates_fn = +[](void* c, int32_t x, int32_t y, int32_t r,
                                  TargetView** out_buf, int32_t max_out) noexcept -> int32_t {
        auto* self = static_cast<SelectionChain*>(c);
        if (self->spatial.multi_target_candidates_fn == nullptr) return 0;
        return self->spatial.multi_target_candidates_fn(self->spatial.ctx, x, y, r, out_buf, max_out);
    };
    return mq;
}

TargetingQueries SelectionChain::as_targeting_queries() noexcept {
    TargetingQueries q{};
    q.ctx = this;
    q.scale_time_step_fn = +[](void* c, int32_t base_ms) noexcept -> int32_t {
        auto* self = static_cast<SelectionChain*>(c);
        return self->time_scaler_fn != nullptr ? self->time_scaler_fn(self->hooks_ctx, base_ms) : base_ms;
    };
    q.attack_timers_held_fn = +[](void* c) noexcept -> bool {
        auto* self = static_cast<SelectionChain*>(c);
        return self->attack_timers_held_fn != nullptr && self->attack_timers_held_fn(self->hooks_ctx);
    };
    q.state_setter_fn = state_setter_fn;
    q.state_setter_ctx = state_setter_ctx;
    q.building_keeps_attacking = building_keeps_attacking;
    q.stops_without_target_fn = +[](void* c) noexcept -> bool {
        auto* self = static_cast<SelectionChain*>(c);
        return self->stops_without_target_fn != nullptr && self->stops_without_target_fn(self->hooks_ctx);
    };
    q.next_attack_sequence_step_fn = +[](void* c, int32_t timer_ms) noexcept -> int32_t {
        auto* self = static_cast<SelectionChain*>(c);
        return self->window_walk_fn != nullptr ? self->window_walk_fn(self->hooks_ctx, timer_ms) : 0;
    };
    q.run_selection_fn = +[](void* c) noexcept -> TargetView* {
        return static_cast<SelectionChain*>(c)->run_selection();
    };
    q.validate_reference_fn = +[](void* c, int32_t mode) noexcept -> bool {
        auto* self = static_cast<SelectionChain*>(c);
        return self->validate(self->state->reference, mode);
    };
    q.hit_sink_fn = +[](void* c, TargetView* target, int32_t seq_idx,
                        int32_t extra, bool last) noexcept -> bool {
        auto* self = static_cast<SelectionChain*>(c);
        return self->hit_sink_fn != nullptr &&
               self->hit_sink_fn(self->hooks_ctx, target, seq_idx, extra, last);
    };
    q.on_starting_attack_fn = +[](void* c) noexcept {
        auto* self = static_cast<SelectionChain*>(c);
        if (self->on_starting_attack_fn != nullptr) {
            self->on_starting_attack_fn(self->hooks_ctx);
        }
    };
    q.turn_toward_fn = +[](void* c, TargetView* ref) noexcept {
        auto* self = static_cast<SelectionChain*>(c);
        if (self->turn_toward_fn != nullptr) {
            self->turn_toward_fn(self->hooks_ctx, ref);
        }
    };
    q.dash_range_reached_fn = +[](void* c, TargetView* ref) noexcept -> bool {
        auto* self = static_cast<SelectionChain*>(c);
        return self->in_dash_range_fn != nullptr && self->in_dash_range_fn(self->hooks_ctx, ref);
    };
    q.start_dash_fn = +[](void* c, TargetView* /*target*/, int32_t x, int32_t y, int32_t r) noexcept {
        auto* self = static_cast<SelectionChain*>(c);
        if (self->start_dash_fn != nullptr) {
            self->start_dash_fn(self->hooks_ctx, x, y, r);
        }
    };
    q.multi_target_fn = +[](void* c, int32_t idx, bool unique) noexcept -> TargetView* {
        auto* self = static_cast<SelectionChain*>(c);
        if (unique) {
            return nullptr;
        }
        MultiTargetLookup::Queries mq = self->as_multi_target_queries();
        return MultiTargetLookup::lookup(*self->state, idx, mq);
    };
    return q;
}

// ============================================================================
// TargetLocks
// ============================================================================

bool TargetLocks::request(
    int32_t owner, int32_t target, int32_t channel,
    int32_t priority, int32_t flags, int32_t timeout) noexcept {
    for (int32_t i = 0; i < held_count; ++i) {
        Lock& lock = held[i];
        if (lock.target == target && lock.channel == channel) {
            if (lock.owner == owner) {
                lock.timeout = timeout;
            }
            return (flags & 2) != 0 && lock.owner == owner;
        }
    }
    if (channel >= 0 && channel < CHANNELS && request_count[channel] < MAX_REQUESTS_PER_CHANNEL) {
        requests[channel][request_count[channel]++] = {owner, target, priority, flags, timeout};
    }
    return true;
}

bool TargetLocks::claim(int32_t owner, int32_t target, int32_t channel) const noexcept {
    for (int32_t i = 0; i < held_count; ++i) {
        const Lock& lock = held[i];
        if (lock.target == target && lock.owner == owner && lock.channel == channel) {
            return true;
        }
    }
    return false;
}

bool TargetLocks::held_by_other(int32_t owner, int32_t target, int32_t channel) const noexcept {
    for (int32_t i = 0; i < held_count; ++i) {
        const Lock& lock = held[i];
        if (lock.target == target && lock.owner != owner && lock.channel == channel) {
            return true;
        }
    }
    return false;
}

void TargetLocks::release(int32_t owner, int32_t target, int32_t channel) noexcept {
    if (release_count < MAX_RELEASES) {
        releases[release_count++] = {target, owner, channel};
    }
}

void TargetLocks::pre_pass(AliveFn alive_fn, void* ctx) noexcept {
    for (int32_t i = 0; i < held_count; ++i) {
        Lock& lock = held[i];
        if (lock.timeout < 0) {
            continue;
        }
        int32_t before = lock.timeout;
        lock.timeout = wrap_sub(before, STEP_MS);
        if (before <= STEP_MS) {
            release(lock.owner, lock.target, lock.channel);
        }
    }
    int32_t out = 0;
    for (int32_t i = 0; i < held_count; ++i) {
        const Lock& lock = held[i];
        bool drop = (lock.flags & 1) == 0 &&
                    !(alive_fn(ctx, lock.target) && alive_fn(ctx, lock.owner));
        if (!drop) {
            held[out++] = lock;
        }
    }
    held_count = out;

    if (held_count > 0) {
        for (int32_t r = 0; r < release_count; ++r) {
            const Release& rel = releases[r];
            for (int32_t i = 0; i < held_count; ++i) {
                const Lock& lock = held[i];
                if (lock.target == rel.target && lock.channel == rel.channel) {
                    if (lock.owner == rel.owner) {
                        for (int32_t j = i + 1; j < held_count; ++j) {
                            held[j - 1] = held[j];
                        }
                        --held_count;
                    }
                    break;
                }
            }
        }
    }
    release_count = 0;
}

void TargetLocks::post_pass() noexcept {
    for (int32_t channel = 0; channel < CHANNELS; ++channel) {
        Request winners[MAX_REQUESTS_PER_CHANNEL];
        int32_t winner_count = 0;
        for (int32_t i = 0; i < request_count[channel]; ++i) {
            const Request& req = requests[channel][i];
            int32_t slot = -1;
            for (int32_t w = 0; w < winner_count; ++w) {
                if (winners[w].target == req.target) {
                    slot = w;
                    break;
                }
            }
            int32_t current_prio = slot >= 0 ? winners[slot].priority : -1;
            if (current_prio >= req.priority) {
                continue;
            }
            if (slot >= 0) {
                winners[slot] = req;
            } else {
                winners[winner_count++] = req;
            }
        }
        // Sort winners by ascending target id to match Java TreeMap<Integer, Request> iteration order.
        for (int32_t i = 1; i < winner_count; ++i) {
            Request key = winners[i];
            int32_t j = i - 1;
            while (j >= 0 && winners[j].target > key.target) {
                winners[j + 1] = winners[j];
                --j;
            }
            winners[j + 1] = key;
        }
        for (int32_t w = 0; w < winner_count; ++w) {
            if (held_count < MAX_HELD_LOCKS) {
                const Request& req = winners[w];
                held[held_count++] = {req.target, req.owner, channel, req.flags, req.timeout};
            }
        }
        request_count[channel] = 0;
    }
}

// ============================================================================
// CombatGate
// ============================================================================

bool CombatGate::targeting_on(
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
    bool keep_current_target) noexcept {
    int32_t state = view.state;
    if ((view.flags & view.resolved_flag_bits().keeps_targeting_off()) != 0) {
        return false;
    }
    if (state == entity_state::WAITING_TO_DEPLOY) {
        return false;
    }
    if (state == entity_state::CASTING && keep_current_target) {
        return false;
    }
    if (alive && view.deploy_countdown <= 0 && hit_speed != 0) {
        if (state == entity_state::ABILITY_FOLLOW_UP) {
            return false;
        }
        if (state != entity_state::FOLLOWING_REMOVED && state != entity_state::CLONE_SETUP) {
            return true;
        }
    }
    if (state != entity_state::CLONE_SETUP &&
        (targeting_on_now || hit_speed == 0) &&
        targeting.reference != nullptr) {
        TargetingOutcome outcome{};
        outcome.route_preparer = route_preparer;
        outcome.route_preparer_ctx = route_preparer_ctx;
        TargetingVisit::clear_reference(targeting, view, outcome);
        if (outcome.resume_requested && resume != nullptr) {
            resume(resume_ctx);
        }
    }
    return !row_has_hit_points && targeting_on_now;
}

} // namespace crsim
