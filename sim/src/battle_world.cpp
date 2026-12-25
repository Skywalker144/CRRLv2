// Ported from crforge core/src/main/java/org/crforge/core/battle/{Battle,EntityHolder,HolderPasses}.java
// and core/src/main/java/org/crforge/core/battle/unit/{BattleWorld,WorldEntity,CharacterEntity,TowerEntity,BuffComponent,BuffInstance,HitQueue,CharacterSpawns,EntityDeaths,KingElixir,ChampionController,AbilityCommand,Standard1v1Battle,BattleExpressionEnvironment,EntityFilterSubject,BattleValidatorQueries}.java
// @ c82e2d0f (https://github.com/voonhous/crforge)

#include "crsim/battle_world.hpp"
#include <exception>
#include "crsim/actions_batch_b.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace crsim {

namespace {

// ============================================================================
// Constants (exact crforge values)
// ============================================================================
constexpr int32_t SIDE_BOTTOM = 0;
[[maybe_unused]] constexpr int32_t SIDE_TOP    = 1;
constexpr int32_t FACING_LENGTH = move::MovementState::DIRECTION_SCALE; // 256
constexpr int32_t FOLLOWER_STEP = 100;
constexpr int32_t DEPLOY_STEP_MS = 50;
constexpr int32_t DASH_HIT_EXTENSION = 500;
constexpr int32_t LANDING_HOLD_START_MS = 50;
constexpr int32_t BESIDE_BUILDING_SEARCH = 2000;
constexpr int32_t BESIDE_BUILDING_GAP = 500;
[[maybe_unused]] constexpr int32_t PLACEMENT_ROWS = 9;
[[maybe_unused]] constexpr int32_t WARP_BLOCKED_CELL = 0x10;
[[maybe_unused]] constexpr int32_t WARP_SEARCH_ROWS = 4;
constexpr bool DEATH_SPAWN_IMMUNE_FIRST_TICK = true;
constexpr bool SYMMETRICAL_DEPLOY_SNAP = true;
constexpr bool LANE_BASED_DEPLOY_SEQUENCE = true;
constexpr bool LANE_MIRRORED_LIST_CLIENT_17 = true;

// Expression binding IDs (matching BattleExpressionEnvironment.java / AreaEffectBinding.java)
constexpr int32_t EXPR_AS_INT_ID   = AREA_EXPR_AS_INT_ID;     // 10000
constexpr int32_t EXPR_SELF_ID     = AREA_EXPR_SELF_ID;       // 10001
constexpr int32_t EXPR_VAR_BASE    = AREA_EXPR_VARIABLE_BASE; // 20000
constexpr int32_t EXPR_TAG_BASE    = 40000;                   // 40000 + game_tag index

// ============================================================================
// Precompile-time ExpressionEnvironment (used ONCE in BattleEngine ctor)
// Ported from crforge core/src/main/java/org/crforge/core/battle/unit/BattleExpressionEnvironment.java @ c82e2d0f
// ============================================================================
class CompileOnlyExprEnv final : public ExpressionEnvironment {
public:
    explicit CompileOnlyExprEnv(const GameTables& tables) noexcept : tables_(tables) {}

    std::optional<ExprFunction> resolve(std::string_view name) const override {
        if (name == "as_int") {
            return ExprFunction{EXPR_AS_INT_ID, 1, 2};
        }
        if (name == "self") {
            return ExprFunction{EXPR_SELF_ID, 0, 0};
        }
        if (const BattleFuncEntry* bf = BattleFunctions::by_name(name)) {
            return ExprFunction{bf->id, bf->min_args, bf->max_args};
        }
        int32_t var_idx = tables_.find_variable_by_name(name);
        if (var_idx != INVALID_ROW_INDEX) {
            return ExprFunction{EXPR_VAR_BASE + var_idx, 0, 0};
        }
        int32_t tag_idx = tables_.find_game_tag_by_name(name);
        if (tag_idx != INVALID_ROW_INDEX) {
            return ExprFunction{EXPR_TAG_BASE + tag_idx, 0, 0};
        }
        return std::nullopt;
    }

    std::optional<int32_t> constant(std::string_view name) const override {
        if (!name.empty() && name[0] == '#') {
            return ActionContext::key_of(name.substr(1));
        }
        int32_t unit_idx = tables_.find_unit_by_name(name);
        if (unit_idx != INVALID_ROW_INDEX) {
            return tables_.units[static_cast<size_t>(unit_idx)].global_id;
        }
        return std::nullopt;
    }

    int32_t call(int32_t /*id*/, const int32_t* /*args*/, int32_t /*arg_count*/) override {
        return 0;
    }

private:
    const GameTables& tables_;
};

// ============================================================================
// Helper: Populate DeployUnitInfo from UnitRow
// ============================================================================
DeployUnitInfo make_deploy_unit_info(const GameTables& tables, int32_t unit_id) noexcept {
    DeployUnitInfo info{};
    if (unit_id < 0 || static_cast<size_t>(unit_id) >= tables.units.size()) {
        return info;
    }
    const UnitRow& u = tables.units[static_cast<size_t>(unit_id)];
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
    info.building = (u.building != 0);
    info.summoner_tower = (u.summoner_tower != 0);
    info.king = (u.king != 0);
    info.champion = (u.champion != 0);
    return info;
}

// ============================================================================
// Helper: Build TargetingConfig for UnitRow (Tower vs Character)
// Ported from crforge core/src/main/java/org/crforge/core/battle/unit/{CharacterEntity,TowerEntity}.java @ c82e2d0f
// ============================================================================
TargetingConfig build_unit_targeting_config(const GameTables& tables, int32_t unit_id) noexcept {
    const UnitRow& u = tables.units[static_cast<size_t>(unit_id)];
    const char* name_cstr = tables.str(u.name).data();
    TargetingConfig cfg{};
    if (u.king || u.summoner_tower) {
        cfg = TargetingConfig::tower(
            name_cstr,
            u.range,
            u.sight_range,
            u.collision_radius,
            u.hit_speed_ms,
            u.load_time_ms,
            u.summoner_tower != 0);
        cfg.attacks_ground = (u.attacks_ground != 0);
        cfg.attacks_air = (u.attacks_air != 0);
        cfg.has_projectile = u.has_projectile();
        cfg.crown_tower_damage_percent = u.crown_tower_damage_percent;
        cfg.area_damage_radius = u.area_damage_radius;
        cfg.minimum_range = u.minimum_range;
        cfg.sight_clip = u.sight_clip;
        cfg.sight_clip_side = u.sight_clip_side;
        cfg.load_first_hit = (u.load_first_hit != 0);
        cfg.reset_hit_timer_when_no_target = (u.reset_hit_timer_when_no_target != 0);
        cfg.override_attack_finish_time = (u.override_attack_finish_time != 0);
        cfg.attack_finish_time = u.attack_finish_time_ms;
        cfg.has_on_starting_attack_action = (u.on_starting_attack_action_id != INVALID_ROW_INDEX);
        cfg.keep_target_with_pending_damage = (u.keep_target_with_pending_damage != 0);
    } else {
        cfg = TargetingConfig::for_unit(
            u.range,
            u.sight_range,
            u.collision_radius,
            u.hit_speed_ms,
            u.load_time_ms,
            u.attacks_ground != 0,
            u.attacks_air != 0);
        cfg.config_key = name_cstr;
        cfg.is_building = (u.building != 0);
        cfg.target_only_buildings = (u.target_only_buildings != 0);
        cfg.multiple_targets = u.multiple_targets;
        cfg.unique_multiple_targets = (u.unique_multiple_targets != 0);
        cfg.remember_multiple_targets = (u.remember_multiple_targets != 0);
        cfg.all_targets_hit = (u.all_targets_hit != 0);
        cfg.has_on_starting_attack_action = (u.on_starting_attack_action_id != INVALID_ROW_INDEX);
        cfg.crown_tower_damage_percent = u.crown_tower_damage_percent;
        cfg.has_projectile = u.has_projectile();
        cfg.has_special_projectile = (u.projectile_special_id != INVALID_ROW_INDEX);
        cfg.area_damage_radius = u.area_damage_radius;
        cfg.self_as_aoe_center = (u.self_as_aoe_center != 0);
        cfg.override_attack_finish_time = (u.override_attack_finish_time != 0);
        cfg.attack_finish_time = u.attack_finish_time_ms;
        cfg.reset_hit_timer_when_no_target = (u.reset_hit_timer_when_no_target != 0);
        cfg.minimum_range = u.minimum_range;
        cfg.sight_clip = u.sight_clip;
        cfg.sight_clip_side = u.sight_clip_side;
        cfg.load_first_hit = (u.load_first_hit != 0);
        cfg.keep_charging_after_attack = (u.keep_charging_after_attack != 0);
        cfg.jump_height = u.jump_height;
        cfg.dash_cooldown = u.dash_cooldown;
        cfg.dash_min_range = u.dash_min_range;
        cfg.dash_max_range = u.dash_max_range;
        cfg.dash_landing_time = u.dash_landing_time_ms;
        cfg.dash_stops_at_contact = (u.dash_to_target_radius != 0);
        cfg.dash_count = u.dash_count;
        cfg.dash_immune_to_damage_time = u.dash_immune_to_damage_time_ms;
        cfg.target_only_troops = (u.target_only_troops != 0);
        cfg.ignore_targets_with_buff = (u.ignore_targets_with_buff_id != INVALID_ROW_INDEX);
        cfg.deprioritize_targets_with_buff = (u.deprioritize_targets_with_buff != 0);
        cfg.keep_target_with_pending_damage = (u.keep_target_with_pending_damage != 0);
        cfg.life_time = u.life_time_ms;
        cfg.special_range = u.special_range;
        cfg.special_min_range = u.special_min_range;
        cfg.special_load_time = u.special_load_time_ms;
        cfg.special_ignore_buildings = (u.special_ignore_buildings != 0);
    }

    // Attack sequence order & entries
    cfg.attack_sequence_mode = u.attack_sequence_mode;
    cfg.attack_sequence_length = u.attack_sequence_order.count;
    int32_t order_n = std::min(u.attack_sequence_order.count, TargetingConfig::MAX_ATTACK_SEQUENCE_STEPS);
    cfg.attack_sequence_step_id_count = order_n;
    const int32_t* order_ptr = tables.ints_ptr(u.attack_sequence_order);
    for (int32_t i = 0; i < order_n; ++i) {
        cfg.attack_sequence_step_ids[i] = order_ptr[i];
    }
    int32_t entry_n = std::min(u.attack_sequence_entries.count, TargetingConfig::MAX_ATTACK_SEQUENCE_ENTRIES);
    cfg.attack_sequence_entry_count = entry_n;
    for (int32_t i = 0; i < entry_n; ++i) {
        const AttackSequenceEntryRow& src =
            tables.attack_sequence_entries[static_cast<size_t>(u.attack_sequence_entries.offset + i)];
        AttackSequenceEntry dst{};
        dst.range_override = src.custom_range;
        dst.minimum_range_override = src.custom_minimum_range;
        dst.sight_range_override = src.custom_sight_range;
        dst.hit_speed_multiplier = src.hit_speed_multiplier;
        dst.multiple_targets_override = src.custom_multiple_targets;
        dst.remember_multiple_targets = src.custom_remember_multiple_targets;
        dst.attack_start_delay = src.attack_start_delay;
        cfg.attack_sequence_entries[i] = dst;
    }
    return cfg;
}

move::MovementConfig build_unit_movement_config(const GameTables& tables, int32_t unit_id) noexcept {
    const UnitRow& u = tables.units[static_cast<size_t>(unit_id)];
    move::MovementConfig c = move::MovementConfig::for_ground_unit(u.stop_movement_after_ms, u.wait_ms);
    c.spawn_angle_shift = u.spawn_angle_shift;
    c.spawn_max_angle = u.spawn_max_angle;
    c.spawn_attach_max_rotation = u.spawn_attach_max_rotation;
    c.spawn_radius = u.spawn_radius;
    c.flying_height = u.flying_height;
    c.fly_direct_paths = (u.fly_direct_paths != 0);
    c.charge_range = u.charge_range;
    c.on_start_charging_action = (u.on_start_charging_action_id != INVALID_ROW_INDEX) ? "action" : nullptr;
    c.jump_enabled = (u.jump_enabled != 0);
    c.jump_height = u.jump_height;
    c.dash_constant_time = u.dash_constant_time_ms;
    c.spawn_pathfind_speed = u.spawn_pathfind_speed;
    c.ingame_pathfind_speed = u.ingame_pathfind_speed;
    c.hovering = (u.hovering != 0);
    return c;
}

move::SpeedConfig build_unit_speed_config(const GameTables& tables, int32_t unit_id) noexcept {
    const UnitRow& u = tables.units[static_cast<size_t>(unit_id)];
    int32_t charge_mult = u.charge_speed_multiplier != 0
        ? u.charge_speed_multiplier
        : move::SpeedConfig::NEUTRAL_CHARGE_MULTIPLIER;
    return move::SpeedConfig::for_ground_unit(u.speed)
        .with_charge_multiplier(charge_mult)
        .with_jump_speed(u.jump_speed)
        .with_spawn_pathfind_speed(u.spawn_pathfind_speed)
        .with_ingame_pathfind(u.ingame_pathfind_speed, u.ingame_pathfind_visible != 0);
}

move::StateVisitConfig build_unit_state_visit_config(const GameTables& tables, int32_t unit_id) noexcept {
    const UnitRow& u = tables.units[static_cast<size_t>(unit_id)];
    if (u.king || u.summoner_tower) {
        return move::StateVisitConfig::for_ground_unit(0);
    }
    move::StateVisitConfig c = move::StateVisitConfig::for_ground_unit(u.deploy_time_ms);
    c.dash_landing_time_ms = u.dash_landing_time_ms;
    c.dash_immune_to_damage_time_ms = u.dash_immune_to_damage_time_ms;
    c.flying_height = u.flying_height;
    c.ingame_pathfind_ends_in_deploy = (u.ingame_pathfind_stop_deploys != 0);
    c.spawn_pathfind_morph = (u.spawn_pathfind_morph_unit_id != INVALID_ROW_INDEX);
    c.kamikaze = (u.kamikaze != 0);
    c.hides_when_not_attacking = (u.hides_when_not_attacking != 0);
    if (u.ability_id != INVALID_ROW_INDEX && static_cast<size_t>(u.ability_id) < tables.abilities.size()) {
        const AbilityRow& ab = tables.abilities[static_cast<size_t>(u.ability_id)];
        c.ability_present = true;
        c.ability_holds_state = false;
        c.ability_state_flags = ab.game_tags_while_ability_active.lo;
    }
    return c;
}

DeployCard build_deploy_card(const GameTables& tables, int32_t card_id) noexcept {
    const CardRow& row = tables.cards[static_cast<size_t>(card_id)];
    DeployCard dc{};
    dc.card_id = card_id;
    dc.has_unit = (row.is_spell == 0);
    if (row.unit_id != INVALID_ROW_INDEX) {
        dc.unit = make_deploy_unit_info(tables, row.unit_id);
    }
    dc.count = row.count;
    dc.has_secondary = (row.secondary_unit_id != INVALID_ROW_INDEX);
    if (dc.has_secondary) {
        dc.secondary = make_deploy_unit_info(tables, row.secondary_unit_id);
    }
    dc.secondary_count = row.secondary_count;
    dc.summon_radius = row.summon_radius;
    dc.summon_width = row.summon_width;
    dc.summon_deploy_delay_ms = row.summon_deploy_delay_ms;
    dc.summon_deploy_delay_second_ms = row.summon_deploy_delay_second_ms;
    dc.can_deploy_on_enemy_side = (row.can_deploy_on_enemy_side != 0);
    dc.can_place_on_buildings = (row.can_place_on_buildings != 0);
    dc.can_place_on_water = (row.can_place_on_water != 0);
    dc.full_lane_deploy = (row.full_lane_deploy != 0);
    dc.touchdown_limited_deploy = (row.touchdown_limited_deploy != 0);
    dc.deploy_w_tile_margin = row.deploy_w_tile_margin;
    dc.deploy_start_y = row.deploy_start_y;
    dc.deploy_end_y = row.deploy_end_y;
    dc.projectile_id = row.projectile_id;
    dc.area_effect_id = row.area_effect_id;
    dc.has_search_unit = (row.search_unit_id != INVALID_ROW_INDEX);
    if (dc.has_search_unit) {
        dc.search_unit = make_deploy_unit_info(tables, row.search_unit_id);
    }
    dc.spell_as_deploy = (row.spell_as_deploy != 0);
    dc.radius = row.radius;
    dc.multiple_projectiles = row.multiple_projectiles;
    dc.projectile_waves = row.projectile_waves;
    dc.projectile_wave_interval_ms = row.projectile_wave_interval_ms;
    dc.projectile_interval_ms = row.projectile_interval_ms;
    dc.listed_count = std::min(row.listed_units.count, MAX_DEPLOY_LISTED);
    for (int32_t i = 0; i < dc.listed_count; ++i) {
        const CardListedUnit& lu =
            tables.card_listed_units[static_cast<size_t>(row.listed_units.offset + i)];
        dc.listed[i].unit = make_deploy_unit_info(tables, lu.unit_id);
        dc.listed[i].offset_x = lu.offset_x;
        dc.listed[i].offset_y = lu.offset_y;
        dc.listed[i].delay_ms = lu.delay_ms;
    }
    dc.list_offsets_x_mirrored = (row.list_offsets_x_mirrored != 0);
    dc.group = (row.is_a_group != 0);
    dc.on_execute_action_id = row.on_execute_action_id;
    dc.names_character = (row.names_character != 0);
    return dc;
}

GameObjectFilter build_game_object_filter(const GameTables& tables, int32_t filter_id) noexcept {
    const FilterRow& r = tables.filters[static_cast<size_t>(filter_id)];
    GameObjectFilter f{};
    f.match_team_own = (r.match_team_own != 0);
    f.match_team_enemy = (r.match_team_enemy != 0);
    f.match_type_characters = (r.match_type_characters != 0);
    f.match_type_buildings = (r.match_type_buildings != 0);
    f.match_type_projectiles = (r.match_type_projectiles != 0);
    f.match_type_aoe = (r.match_type_aoe != 0);
    f.match_type_goblin_ref = (r.match_type_goblin_ref != 0);
    f.match_towers = (r.match_towers != 0);
    f.filter_hidden = (r.filter_hidden != 0);
    f.filter_invisible = (r.filter_invisible != 0);
    f.filter_underground = (r.filter_underground != 0);
    f.filter_buildings = (r.filter_buildings != 0);
    f.filter_towers = (r.filter_towers != 0);
    f.filter_summoner = (r.filter_summoner != 0);
    f.filter_flying = (r.filter_flying != 0);
    f.filter_jumping = (r.filter_jumping != 0);
    f.filter_dash_immune = (r.filter_dash_immune != 0);
    f.filter_dragging = (r.filter_dragging != 0);
    f.filter_cloning = (r.filter_cloning != 0);
    f.filter_if_no_hitpoint_component = (r.filter_if_no_hitpoint_component != 0);
    f.filter_pushback_ignore = (r.filter_pushback_ignore != 0);
    f.match_attached_children = (r.match_attached_children != 0);
    f.filter_same_objects = (r.filter_same_objects != 0);
    f.filter_tags = r.filter_tags.lo;
    f.filter_princess_towers = (r.filter_princess_towers != 0);
    f.filter_dead = (r.filter_dead != 0);
    f.respect_dodging_damage_cooldown = (r.respect_dodging_damage_cooldown != 0);
    f.filter_clones = (r.filter_clones != 0);
    f.match_self = (r.match_self != 0);
    f.filter_self = (r.filter_self != 0);
    f.filter_kamikaze = (r.filter_kamikaze != 0);
    f.filter_ignore_resurrect = (r.filter_ignore_resurrect != 0);

    const int32_t* inc = tables.ids_ptr(r.include_unit_ids);
    for (int32_t i = 0; i < r.include_unit_ids.count; ++i) {
        if (inc[i] >= 0 && static_cast<size_t>(inc[i]) < tables.units.size()) {
            f.include_characters_with_data.add(tables.str(tables.units[static_cast<size_t>(inc[i])].name));
        }
    }
    const int32_t* exc = tables.ids_ptr(r.exclude_unit_ids);
    for (int32_t i = 0; i < r.exclude_unit_ids.count; ++i) {
        if (exc[i] >= 0 && static_cast<size_t>(exc[i]) < tables.units.size()) {
            f.exclude_characters_with_data.add(tables.str(tables.units[static_cast<size_t>(exc[i])].name));
        }
    }
    const int32_t* req = tables.ids_ptr(r.require_buff_ids);
    for (int32_t i = 0; i < r.require_buff_ids.count; ++i) {
        if (req[i] >= 0 && static_cast<size_t>(req[i]) < tables.buffs.size()) {
            f.require_buffs_from_asker.add(tables.str(tables.buffs[static_cast<size_t>(req[i])].name));
        }
    }
    const int32_t* ref = tables.ids_ptr(r.refuse_buff_ids);
    for (int32_t i = 0; i < r.refuse_buff_ids.count; ++i) {
        if (ref[i] >= 0 && static_cast<size_t>(ref[i]) < tables.buffs.size()) {
            f.refuse_buffs_from_asker.add(tables.str(tables.buffs[static_cast<size_t>(ref[i])].name));
        }
    }
    return f;
}

// ============================================================================
// Pure Integer Helpers for Level / Damage / Shield
// ============================================================================
[[maybe_unused]] inline int32_t effective_level(int32_t packed) noexcept {
    return ((packed >> 8) & 0xff) + static_cast<int32_t>(static_cast<int8_t>(packed));
}

inline int32_t unit_shield_at(
    const GameTables& /*tables*/, const ScalingGlobals& sg, const UnitRow& u, int32_t packed) noexcept {
    if (u.shield_hitpoints <= 0) return 0;
    const RarityTable& rt = rarity_table_for_id(u.rarity_id);
    return LevelScaling::scale(sg, u.shield_hitpoints, packed, ScalingMode::CARD_HITPOINTS, &rt);
}

inline int32_t unit_damage_at(
    const GameTables& tables, const ScalingGlobals& sg, const UnitRow& u, int32_t packed) noexcept {
    const RarityTable& rt = rarity_table_for_id(u.rarity_id);
    struct ProjCtx {
        const GameTables* tables;
        const ScalingGlobals* sg;
        int32_t proj_id;
        int32_t packed;
    };
    ProjCtx pctx{&tables, &sg, u.projectile_id, packed};
    auto proj_fn = [](void* c) -> int32_t {
        auto* p = static_cast<ProjCtx*>(c);
        const ProjectileRow& pr = p->tables->projectiles[static_cast<size_t>(p->proj_id)];
        return ProjectileAmounts::damage(*p->sg, pr, p->packed);
    };
    return LevelScaling::damage(
        sg, u.damage, packed, &rt, u.king != 0, u.summoner_tower != 0,
        u.has_projectile() ? +proj_fn : nullptr,
        u.has_projectile() ? &pctx : nullptr);
}

} // namespace

// ============================================================================
// CompiledBattleTables::build (Immutable Read-Only Cache Shared Across Threads)
// ============================================================================
std::shared_ptr<const CompiledBattleTables> CompiledBattleTables::build(const GameTables& t) {
    auto c = std::make_shared<CompiledBattleTables>();

    c->tile_map = TileMap::standard_1v1();
    c->cell_map_view.width = c->tile_map.width;
    c->cell_map_view.height = c->tile_map.height;
    c->cell_map_view.cells = c->tile_map.cell_bits;

    c->move_globals = move::MovementGlobals::for_standard_arena(c->tile_map.width)
        .with_pushback_end_drops_route(true)
        .with_reset_charge_during_pushback_when_movement_disabled(
            t.global_config.reset_charge_during_pushback_when_movement_disabled != 0)
        .with_jump_aims_at_landing_node(true);

    const GlobalConfig& gc = t.global_config;
    c->scaling_globals.tower_scaling_start_exp_level = gc.tower_scaling_start_exp_level;
    c->scaling_globals.damage_increase_percent_per_king_level = gc.damage_inc_pct_per_king_level;
    c->scaling_globals.damage_increase_percent_per_king_level_at_tournament_cap = gc.damage_inc_pct_per_king_level_at_cap;
    c->scaling_globals.damage_increase_percent_per_king_level_after_tournament_cap = gc.damage_inc_pct_per_king_level_after_cap;
    c->scaling_globals.hitpoint_increase_percent_per_king_level = gc.hp_inc_pct_per_king_level;
    c->scaling_globals.hitpoint_increase_percent_per_king_level_at_tournament_cap = gc.hp_inc_pct_per_king_level_at_cap;
    c->scaling_globals.hitpoint_increase_percent_per_king_level_after_tournament_cap = gc.hp_inc_pct_per_king_level_after_cap;
    c->scaling_globals.damage_increase_percent_per_tower_level = gc.damage_inc_pct_per_tower_level;
    c->scaling_globals.damage_increase_percent_per_tower_level_at_tournament_cap = gc.damage_inc_pct_per_tower_level_at_cap;
    c->scaling_globals.damage_increase_percent_per_tower_level_after_tournament_cap = gc.damage_inc_pct_per_tower_level_after_cap;
    c->scaling_globals.hitpoint_increase_percent_per_tower_level = gc.hp_inc_pct_per_tower_level;
    c->scaling_globals.hitpoint_increase_percent_per_tower_level_at_tournament_cap = gc.hp_inc_pct_per_tower_level_at_cap;
    c->scaling_globals.hitpoint_increase_percent_per_tower_level_after_tournament_cap = gc.hp_inc_pct_per_tower_level_after_cap;

    // Copy all 41 game-tag bitmasks into EntityFlags, CombatEntityFlags, move::EntityFlagBits
    const EntityFlagBits& src = t.entity_flags;
    c->entity_flags.dashing = src.dashing.lo;
    c->entity_flags.charging = src.charging.lo;
    c->entity_flags.attacking = src.attacking.lo;
    c->entity_flags.no_move = src.no_move.lo;
    c->entity_flags.no_dash = src.no_dash.lo;
    c->entity_flags.no_attack = src.no_attack.lo;
    c->entity_flags.lock_target = src.lock_target.lo;
    c->entity_flags.no_spawn_timer = src.no_spawn_timer.lo;
    c->entity_flags.no_check_collisions = src.no_check_collisions.lo;
    c->entity_flags.no_check_avoidance = src.no_check_avoidance.lo;
    c->entity_flags.no_buffs = src.no_buffs.lo;
    c->entity_flags.no_pushed_by_enemy = src.no_pushed_by_enemy.lo;
    c->entity_flags.inactive = src.inactive.lo;
    c->entity_flags.activating = src.activating.lo;
    c->entity_flags.has_shield = src.has_shield.lo;
    c->entity_flags.hidden = src.hidden.lo;
    c->entity_flags.ability_disabled = src.ability_disabled.lo;
    c->entity_flags.building_death_spawn_find_location = src.building_death_spawn_find_location.lo;
    c->entity_flags.ability_postponed = src.ability_postponed.lo;
    c->entity_flags.no_summon = src.no_summon.lo;
    c->entity_flags.no_special_attack = src.no_special_attack.lo;
    c->entity_flags.has_capture = src.has_capture.lo;
    c->entity_flags.combat_disabled = src.combat_disabled.lo;
    c->entity_flags.force_is_ground = src.force_is_ground.lo;
    c->entity_flags.no_pushback = src.no_pushback.lo;
    c->entity_flags.no_damage = src.no_damage.lo;
    c->entity_flags.no_giantbuffer_chef_enchantment = src.no_giantbuffer_chef_enchantment.lo;
    c->entity_flags.force_is_air = src.force_is_air.lo;
    c->entity_flags.captured = src.captured.lo;
    c->entity_flags.disable_physical = src.disable_physical.lo;
    c->entity_flags.casting_ability = src.casting_ability.lo;
    c->entity_flags.ability_casted = src.ability_casted.lo;
    c->entity_flags.untargetable = src.untargetable.lo;
    c->entity_flags.no_pushed_by_ally = src.no_pushed_by_ally.lo;
    c->entity_flags.avoidance_as_obstacle = src.avoidance_as_obstacle.lo;
    c->entity_flags.ability_cooldown_paused = src.ability_cooldown_paused.lo;
    c->entity_flags.warp = src.warp.lo;
    c->entity_flags.no_clone = src.no_clone.lo;
    c->entity_flags.no_move_allow_attract = src.no_move_allow_attract.lo;
    c->entity_flags.ignore_range_extension_to_keep_target = src.ignore_range_extension_to_keep_target.lo;
    c->entity_flags.unkillable = src.unkillable.lo;

    c->combat_flags.dashing = c->entity_flags.dashing;
    c->combat_flags.no_dash = c->entity_flags.no_dash;
    c->combat_flags.no_attack = c->entity_flags.no_attack;
    c->combat_flags.lock_target = c->entity_flags.lock_target;
    c->combat_flags.no_special_attack = c->entity_flags.no_special_attack;
    c->combat_flags.untargetable = c->entity_flags.untargetable;
    c->combat_flags.ignore_range_extension_to_keep_target = c->entity_flags.ignore_range_extension_to_keep_target;
    c->combat_flags.inactive = c->entity_flags.inactive;
    c->combat_flags.activating = c->entity_flags.activating;
    c->combat_flags.hidden = c->entity_flags.hidden;
    c->combat_flags.no_damage = c->entity_flags.no_damage;
    c->combat_flags.unkillable = c->entity_flags.unkillable;

    c->move_flags.dashing = c->entity_flags.dashing;
    c->move_flags.charging = c->entity_flags.charging;
    c->move_flags.attacking = c->entity_flags.attacking;
    c->move_flags.no_move = c->entity_flags.no_move;
    c->move_flags.no_dash = c->entity_flags.no_dash;
    c->move_flags.no_attack = c->entity_flags.no_attack;
    c->move_flags.lock_target = c->entity_flags.lock_target;
    c->move_flags.no_spawn_timer = c->entity_flags.no_spawn_timer;
    c->move_flags.no_check_collisions = c->entity_flags.no_check_collisions;
    c->move_flags.no_check_avoidance = c->entity_flags.no_check_avoidance;
    c->move_flags.no_buffs = c->entity_flags.no_buffs;
    c->move_flags.no_pushed_by_enemy = c->entity_flags.no_pushed_by_enemy;
    c->move_flags.inactive = c->entity_flags.inactive;
    c->move_flags.activating = c->entity_flags.activating;
    c->move_flags.has_shield = c->entity_flags.has_shield;
    c->move_flags.hidden = c->entity_flags.hidden;
    c->move_flags.ability_disabled = c->entity_flags.ability_disabled;
    c->move_flags.building_death_spawn_find_location = c->entity_flags.building_death_spawn_find_location;
    c->move_flags.ability_postponed = c->entity_flags.ability_postponed;
    c->move_flags.no_summon = c->entity_flags.no_summon;
    c->move_flags.no_special_attack = c->entity_flags.no_special_attack;
    c->move_flags.has_capture = c->entity_flags.has_capture;
    c->move_flags.combat_disabled = c->entity_flags.combat_disabled;
    c->move_flags.force_is_ground = c->entity_flags.force_is_ground;
    c->move_flags.no_pushback = c->entity_flags.no_pushback;
    c->move_flags.no_damage = c->entity_flags.no_damage;
    c->move_flags.no_giantbuffer_chef_enchantment = c->entity_flags.no_giantbuffer_chef_enchantment;
    c->move_flags.force_is_air = c->entity_flags.force_is_air;
    c->move_flags.captured = c->entity_flags.captured;
    c->move_flags.disable_physical = c->entity_flags.disable_physical;
    c->move_flags.casting_ability = c->entity_flags.casting_ability;
    c->move_flags.ability_casted = c->entity_flags.ability_casted;
    c->move_flags.untargetable = c->entity_flags.untargetable;
    c->move_flags.no_pushed_by_ally = c->entity_flags.no_pushed_by_ally;
    c->move_flags.avoidance_as_obstacle = c->entity_flags.avoidance_as_obstacle;
    c->move_flags.ability_cooldown_paused = c->entity_flags.ability_cooldown_paused;
    c->move_flags.warp = c->entity_flags.warp;
    c->move_flags.no_clone = c->entity_flags.no_clone;
    c->move_flags.no_move_allow_attract = c->entity_flags.no_move_allow_attract;
    c->move_flags.ignore_range_extension_to_keep_target = c->entity_flags.ignore_range_extension_to_keep_target;
    c->move_flags.unkillable = c->entity_flags.unkillable;

    // Rarities
    c->rarity_tables.resize(t.rarities.size());
    for (size_t i = 0; i < t.rarities.size(); ++i) {
        c->rarity_tables[i] = build_rarity_table(t, static_cast<int32_t>(i));
    }

    // Units
    c->targeting_configs.resize(t.units.size());
    c->movement_configs.resize(t.units.size());
    c->speed_configs.resize(t.units.size());
    c->state_visit_configs.resize(t.units.size());
    for (size_t i = 0; i < t.units.size(); ++i) {
        int32_t uid = static_cast<int32_t>(i);
        c->targeting_configs[i] = build_unit_targeting_config(t, uid);
        c->movement_configs[i] = build_unit_movement_config(t, uid);
        c->speed_configs[i] = build_unit_speed_config(t, uid);
        c->state_visit_configs[i] = build_unit_state_visit_config(t, uid);
    }

    // Cards
    c->deploy_cards.resize(t.cards.size());
    c->match_cards.resize(t.cards.size());
    for (size_t i = 0; i < t.cards.size(); ++i) {
        int32_t cid = static_cast<int32_t>(i);
        c->deploy_cards[i] = build_deploy_card(t, cid);
        c->match_cards[i] = build_match_card(t, cid);
    }

    // Filters
    c->compiled_filters.resize(t.filters.size());
    for (size_t i = 0; i < t.filters.size(); ++i) {
        c->compiled_filters[i] = build_game_object_filter(t, static_cast<int32_t>(i));
    }

    // Variable start values
    c->variable_start_values.resize(t.variables.size());
    for (size_t i = 0; i < t.variables.size(); ++i) {
        c->variable_start_values[i] = t.variables[i].default_value;
    }

    // Expressions
    CompileOnlyExprEnv env(t);
    c->compiled_expressions.resize(t.expressions.size());
    c->expr_valid.assign(t.expressions.size(), 0);
    for (size_t i = 0; i < t.expressions.size(); ++i) {
        const ExpressionSlot& slot = t.expressions[i];
        if (slot.is_const) {
            Expression e{};
            e.code[0] = OP_PUSH;
            e.code[1] = slot.const_value;
            e.length = 2;
            e.max_depth = 1;
            c->compiled_expressions[i] = e;
            c->expr_valid[i] = 1;
            continue;
        }
        std::string_view expr_src = t.str(slot.source_text);
        if (expr_src.empty()) continue;
        try {
            c->compiled_expressions[i] = ExpressionCompiler::compile(expr_src, &env);
            c->expr_valid[i] = 1;
        } catch (...) {
            c->expr_valid[i] = 0;
        }
    }

    // Champion ability action on king towers & default PrincessTower spawn group
    c->champion_ability_action_id[0] = t.global_config.summoner_champion_ability_action_id;
    c->champion_ability_action_id[1] = t.global_config.summoner_champion_ability_action_id;
    c->knight_unit_id = t.find_unit_by_name("Knight");

    int32_t default_sg = INVALID_ROW_INDEX;
    for (const SupportCardRow& sc : t.support_cards) {
        if (t.str(sc.name) == "PrincessTower" || t.str(sc.name) == "TowerPrincess") {
            default_sg = sc.spawn_group_id;
            break;
        }
    }
    if (default_sg == INVALID_ROW_INDEX) {
        default_sg = t.find_spawn_group_by_name("KingPrincessTowers");
    }
    if (default_sg == INVALID_ROW_INDEX && !t.support_cards.empty()) {
        default_sg = t.support_cards[0].spawn_group_id;
    }
    c->default_support_spawn_group_id = default_sg;

    register_actions_batch_b();
    return c;
}

// ============================================================================
// BattleStepContext: Complete Zero-Allocation Simulation Engine
// ============================================================================
struct BattleStepContext {
    const BattleEngine& eng;
    BoardObserver* events = nullptr;
    BattleState* st = nullptr;
    BattleEngine::StepWorkspace& ws;

    // The action/target callback graph has a no-throw contract. Preserve
    // the first engine failure at that boundary and propagate it from the
    // throwing step frame. A failed row is discarded/reset by the C caller.
    std::exception_ptr callback_error;
    template<class F>
    auto from_callback(F&& fn) noexcept -> decltype(fn()) {
        try {
            return fn();
        } catch (...) {
            if (!callback_error) callback_error = std::current_exception();
            if constexpr (!std::is_void_v<decltype(fn())>) return {};
        }
    }
    void checked_step() {
        callback_error = nullptr;
        run_battle_step();
        if (callback_error) std::rethrow_exception(callback_error);
    }

    ActionHostOps action_ops{};
    ActionBatchBHostOps batch_b_ops{};
    ActionEnv action_env{};
    ProjectileHostOps proj_ops{};
    AreaEffectHostOps area_ops{};
    SpawnHostCallbacks spawn_cb{};
    ValidatorQueries val_queries{};
    int32_t last_removed_id = INVALID_ENTITY_ID;
    int32_t last_removed_x = 0;
    int32_t last_removed_y = 0;

    explicit BattleStepContext(const BattleEngine& engine) noexcept
        : eng(engine), st(nullptr), ws(engine.ws_) {
        for (int16_t i = 0; i < BW_MAX_CHARACTERS; ++i) {
            accepts_ctxs_[i] = AcceptsSlotCtx{this, i};
            GridEntity& gv = ws.grid_views[i];
            gv.type = KIND_CHARACTER;
            gv.flag_bits = &eng.entity_flags_;
            gv.beside_building_ctx = this;
            CombatEntityView& cv = ws.combat_views[i];
            cv.type = KIND_CHARACTER;
            cv.flag_bits = &eng.combat_flags_;
            move::MoveEntity& mv = ws.move_views[i];
            mv.type = KIND_CHARACTER;
            mv.flag_bits = &eng.move_flags_;
            mv.view_slot = i;
            TargetView& tv = ws.target_views[i];
            tv.entity = &ws.combat_views[i];
            tv.accepts_fn = &target_view_accepts_cb;
            tv.accepts_ctx = &accepts_ctxs_[i];
            tv.accepts_all = true;
            tv.buff_component_present = true;
            tv.view_slot = i;
        }
        init_host_tables();
        init_static_selection_chains();
    }

    void bind(BattleState& state) noexcept {
        st = &state;
        state.grid.tile_map = &eng.tile_map_;
        action_ops.context_pool = &state.context_pool;
        action_ops.storage_pool = &state.action_storage;
        batch_b_ops.capture_pool = &state.capture_pool;
        action_env.active_context_id = &state.active_context_id;
        proj_ops.random = &state.rng;
        proj_ops.cell_grid = &state.grid;
        proj_ops.id_list_pool = &state.id_list_pool;
        proj_ops.client_17 = state.client_17;
        area_ops.random = &state.rng;
        area_ops.id_list_pool = &state.id_list_pool;
        area_ops.spawn_order_pool = &state.spawn_order_pool;
    }

    // ------------------------------------------------------------------------
    // Pool & Entity Lookup Helpers
    // ------------------------------------------------------------------------
    int16_t alloc_character_slot() noexcept {
        const int16_t i = st->char_used.acquire();
        if (i >= 0) {
            st->characters[i] = CharacterSlot{};
            st->characters[i].in_use = true;
        }
        return i;
    }

    int16_t alloc_projectile_slot() noexcept {
        const int16_t i = st->proj_used.acquire();
        if (i >= 0) {
            st->projectiles[i] = ProjectileSlot{};
            st->projectiles[i].in_use = true;
        }
        return i;
    }

    int16_t alloc_area_slot() noexcept {
        const int16_t i = st->area_used.acquire();
        if (i >= 0) {
            st->areas[i] = AreaEffectSlot{};
            st->areas[i].in_use = true;
        }
        return i;
    }

    int16_t alloc_action_holder(int32_t owner_id) noexcept {
        for (int16_t i = 0; i < BW_MAX_ACTION_HOLDERS; ++i) {
            if (!st->action_holder_used[i]) {
                st->action_holder_used[i] = 1;
                st->action_holders[i].init(owner_id);
                return i;
            }
        }
        return -1;
    }

    void free_action_holder(int16_t& idx) noexcept {
        if (idx >= 0 && idx < BW_MAX_ACTION_HOLDERS) {
            ActionHolder& ah = st->action_holders[idx];
            for (int32_t i = 0; i < ah.running_count; ++i) {
                const ActionInstance& r = ah.running_at(st->action_storage, i);
                if (r.class_type == ACT_CAPTURE_CHARACTER && r.sub_state < static_cast<uint8_t>(CapturePool::MAX_SLOTS)) {
                    st->capture_pool.release(static_cast<int32_t>(r.sub_state));
                }
            }
            ah.clear(&st->action_storage, &st->context_pool);
            st->action_holder_used[idx] = 0;
            idx = -1;
        }
    }

    ActionHolder* get_or_create_action_holder_for_char_slot(int16_t slot) noexcept {
        if (slot < 0 || slot >= BW_MAX_CHARACTERS) return nullptr;
        CharacterSlot& c = st->characters[slot];
        if (c.action_holder_idx < 0) {
            c.action_holder_idx = alloc_action_holder(c.id);
        }
        return (c.action_holder_idx >= 0) ? &st->action_holders[c.action_holder_idx] : nullptr;
    }

    ActionHolder* get_or_create_action_holder(int32_t entity_id) noexcept {
        int32_t kind = entity_id / IDS_PER_KIND;
        if (kind == KIND_CHARACTER) {
            int16_t s = find_char_slot_live_or_pending(entity_id);
            if (s < 0) return nullptr;
            CharacterSlot& c = st->characters[s];
            if (c.action_holder_idx < 0) {
                c.action_holder_idx = alloc_action_holder(entity_id);
            }
            return c.action_holder_idx >= 0 ? &st->action_holders[c.action_holder_idx] : nullptr;
        }
        if (kind == KIND_PROJECTILE) {
            int16_t s = find_proj_slot_live_or_pending(entity_id);
            if (s < 0) return nullptr;
            ProjectileSlot& p = st->projectiles[s];
            if (p.action_holder_idx < 0) {
                p.action_holder_idx = alloc_action_holder(entity_id);
                p.state.has_action_holder = (p.action_holder_idx >= 0);
            }
            return p.action_holder_idx >= 0 ? &st->action_holders[p.action_holder_idx] : nullptr;
        }
        if (kind == KIND_AREA_EFFECT) {
            int16_t s = find_area_slot_live_or_pending(entity_id);
            if (s < 0) return nullptr;
            AreaEffectSlot& a = st->areas[s];
            if (a.action_holder_idx < 0) {
                a.action_holder_idx = alloc_action_holder(entity_id);
            }
            return a.action_holder_idx >= 0 ? &st->action_holders[a.action_holder_idx] : nullptr;
        }
        return nullptr;
    }

    ActionHolder* existing_action_holder(const EntityRef& ref) noexcept {
        if (ref.kind == KIND_CHARACTER && ref.slot >= 0) {
            int16_t idx = st->characters[ref.slot].action_holder_idx;
            return idx >= 0 ? &st->action_holders[idx] : nullptr;
        }
        if (ref.kind == KIND_PROJECTILE && ref.slot >= 0) {
            int16_t idx = st->projectiles[ref.slot].action_holder_idx;
            return idx >= 0 ? &st->action_holders[idx] : nullptr;
        }
        if (ref.kind == KIND_AREA_EFFECT && ref.slot >= 0) {
            int16_t idx = st->areas[ref.slot].action_holder_idx;
            return idx >= 0 ? &st->action_holders[idx] : nullptr;
        }
        return nullptr;
    }

    // Direct-mapped hints are engine-local. Checking the full ID in the current
    // live array also validates hits after compaction, branch swaps and resets.
    mutable uint8_t live_hint[256]{};
    static_assert(MAX_ENTITIES <= 256);
    int32_t find_live_index(int32_t id) const noexcept {
        const EntityRef* arr = st->holder.live;
        int32_t lo = 0;
        int32_t hi = st->holder.live_count;
        uint8_t& hint = live_hint[static_cast<uint8_t>(id)];
        if (hint < hi && arr[hint].id == id) return hint;
        while (lo < hi) {
            int32_t mid = (lo + hi) >> 1;
            if (arr[mid].id < id) lo = mid + 1;
            else hi = mid;
        }
        if (lo >= st->holder.live_count || arr[lo].id != id) return -1;
        hint = static_cast<uint8_t>(lo);
        return lo;
    }

    int16_t find_char_slot_live(int32_t id) const noexcept {
        if (id == INVALID_ENTITY_ID) return -1;
        int32_t idx = find_live_index(id);
        return (idx >= 0 && st->holder.live[idx].kind == KIND_CHARACTER) ? st->holder.live[idx].slot : -1;
    }

    int16_t find_char_slot_live_or_pending(int32_t id) const noexcept {
        if (id == INVALID_ENTITY_ID) return -1;
        int16_t s = find_char_slot_live(id);
        if (s >= 0) return s;
        for (int32_t i = 0; i < st->holder.pending_count; ++i) {
            if (st->holder.pending[i].id == id && st->holder.pending[i].kind == KIND_CHARACTER) {
                return st->holder.pending[i].slot;
            }
        }
        return -1;
    }

    int16_t find_proj_slot_live(int32_t id) const noexcept {
        if (id == INVALID_ENTITY_ID) return -1;
        int32_t idx = find_live_index(id);
        return (idx >= 0 && st->holder.live[idx].kind == KIND_PROJECTILE) ? st->holder.live[idx].slot : -1;
    }

    int16_t find_proj_slot_live_or_pending(int32_t id) const noexcept {
        if (id == INVALID_ENTITY_ID) return -1;
        int16_t s = find_proj_slot_live(id);
        if (s >= 0) return s;
        for (int32_t i = 0; i < st->holder.pending_count; ++i) {
            if (st->holder.pending[i].id == id && st->holder.pending[i].kind == KIND_PROJECTILE) {
                return st->holder.pending[i].slot;
            }
        }
        return -1;
    }

    int16_t find_area_slot_live(int32_t id) const noexcept {
        if (id == INVALID_ENTITY_ID) return -1;
        int32_t idx = find_live_index(id);
        return (idx >= 0 && st->holder.live[idx].kind == KIND_AREA_EFFECT) ? st->holder.live[idx].slot : -1;
    }

    int16_t find_area_slot_live_or_pending(int32_t id) const noexcept {
        if (id == INVALID_ENTITY_ID) return -1;
        int16_t s = find_area_slot_live(id);
        if (s >= 0) return s;
        for (int32_t i = 0; i < st->holder.pending_count; ++i) {
            if (st->holder.pending[i].id == id && st->holder.pending[i].kind == KIND_AREA_EFFECT) {
                return st->holder.pending[i].slot;
            }
        }
        return -1;
    }

    bool find_entity_ref_live(int32_t id, EntityRef& out) const noexcept {
        if (id == INVALID_ENTITY_ID) return false;
        int32_t idx = find_live_index(id);
        if (idx >= 0) {
            out = st->holder.live[idx];
            return true;
        }
        return false;
    }

    bool find_entity_ref_live_or_pending(int32_t id, EntityRef& out) const noexcept {
        if (find_entity_ref_live(id, out)) return true;
        for (int32_t i = 0; i < st->holder.pending_count; ++i) {
            if (st->holder.pending[i].id == id) {
                out = st->holder.pending[i];
                return true;
            }
        }
        return false;
    }

    // ------------------------------------------------------------------------
    // View Synchronization (CharacterSlot <-> GridEntity / CombatEntityView / MoveEntity / TargetView)
    // ------------------------------------------------------------------------
    static bool beside_another_building_cb(const void* ctx, const GridEntity* self) noexcept {
        auto* self_ctx = static_cast<const BattleStepContext*>(ctx);
        return self_ctx->beside_another_building(self->id);
    }

    static bool beside_another_building_move_cb(const void* ctx) noexcept {
        // ctx points to ws.move_views[slot] 鈥?we pass pair via slot if needed; use thread-free static lookup via BattleStepContext
        (void)ctx;
        return false;
    }

    bool beside_another_building(int32_t self_id) const noexcept {
        int16_t self_slot = find_char_slot_live_or_pending(self_id);
        if (self_slot < 0) return false;
        const CharacterSlot& own = st->characters[self_slot];
        int32_t x = own.x;
        int32_t y = own.y;
        int16_t nearest = -1;
        int32_t best = INT32_MAX_VAL;
        for (int32_t i = 0; i < st->holder.live_count; ++i) {
            const EntityRef& ref = st->holder.live[i];
            if (ref.kind != KIND_CHARACTER || ref.id == self_id) continue;
            const CharacterSlot& other = st->characters[ref.slot];
            if (!other.building) continue;
            int32_t dx = wrap_sub(x, other.x);
            int32_t dy = wrap_sub(y, other.y);
            int32_t sq = wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy));
            if (sq >= best) continue;
            int32_t reach = wrap_add(other.collision_radius, BESIDE_BUILDING_SEARCH);
            if (static_cast<uint32_t>(sq) < static_cast<uint32_t>(wrap_mul(reach, reach))) {
                best = sq;
                nearest = ref.slot;
            }
        }
        if (nearest < 0) return false;
        const CharacterSlot& n = st->characters[nearest];
        int32_t dist = fixed::guarded_distance(wrap_sub(x, n.x), wrap_sub(y, n.y));
        return wrap_sub(wrap_sub(dist, own.collision_radius), n.collision_radius) < BESIDE_BUILDING_GAP;
    }

    // Character acceptance test (CharacterEntity::accepts)
    bool character_accepts(int16_t slot, const CombatEntityView* asker, bool area_query) const noexcept {
        const CharacterSlot& c = st->characters[slot];
        if (c.is_tower) {
            return true;
        }
        if (c.parent_id != INVALID_ENTITY_ID) {
            return false;
        }
        bool is_char_asker = (asker != nullptr && asker->type == ReferenceValidator::TYPE_CHARACTER);
        if (c.timers.spawn_immune && (asker == nullptr || is_char_asker)) {
            return false;
        }
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (c.buffs.count > 0 && buff_invisible_count(c) >= 1) {
            if (is_char_asker) {
                bool allow_area = area_query && (u.allow_area_damage_when_invisible != 0);
                bool bldg_no_hp = false;
                if (!allow_area && asker != nullptr) {
                    int16_t aslot = find_char_slot_live_or_pending(asker->id);
                    if (aslot >= 0) {
                        const UnitRow& au = eng.tables_->units[static_cast<size_t>(st->characters[aslot].unit_id)];
                        bldg_no_hp = (au.building != 0 && au.hitpoints == 0);
                    }
                }
                if (!allow_area && !bldg_no_hp) return false;
            }
            return !character_hidden(slot);
        }
        if (asker != nullptr && asker->type == ReferenceValidator::TYPE_CONTACT) {
            int16_t aslot = find_area_slot_live_or_pending(asker->id);
            if (aslot >= 0) {
                const AreaEffectRow& arow = eng.tables_->area_effects[static_cast<size_t>(st->areas[aslot].state.row_index)];
                if (arow.affects_hidden != 0) return true;
            }
        }
        return !character_hidden(slot);
    }

    bool character_hidden(int16_t slot) const noexcept {
        const CharacterSlot& c = st->characters[slot];
        if (c.is_tower) return false;
        if (c.state == GridEntityState::WAITING_TO_DEPLOY) return true;
        if (character_underground(slot)) return true;
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (u.hides_when_not_attacking && move::HideHandler::hidden(c.timers.hide_counter_ms, u.hide_time_ms)) {
            return true;
        }
        return (c.flags & eng.entity_flags_.hidden) != 0;
    }

    bool character_underground(int16_t slot) const noexcept {
        const CharacterSlot& c = st->characters[slot];
        if (c.is_tower) return false;
        if (c.state == GridEntityState::SPAWN_PATHFIND) return true;
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        return c.state == GridEntityState::INGAME_PATHFIND && !u.ingame_pathfind_visible;
    }

    bool character_untouchable(int16_t slot, bool dash_immunity) const noexcept {
        const CharacterSlot& c = st->characters[slot];
        if (c.is_tower) return false;
        if (c.state == GridEntityState::SPAWN_PATHFIND) return true;
        return character_untouchable_by_test(slot, dash_immunity);
    }

    bool character_untouchable_by_test(int16_t slot, bool dash_immunity) const noexcept {
        const CharacterSlot& c = st->characters[slot];
        if (c.is_tower) return false;
        if (c.parent_id != INVALID_ENTITY_ID) return true;
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (c.state == GridEntityState::DASHING && u.dash_immune_to_damage_time_ms > 0) return true;
        return dash_immunity && c.timers.dash_immunity_remaining_ms >= 1;
    }

    struct AcceptsSlotCtx {
        BattleStepContext* self;
        int16_t slot;
    };
    AcceptsSlotCtx accepts_ctxs_[BW_MAX_CHARACTERS]{};

    inline void refresh_target_view_accepts(int16_t slot) noexcept {
        const CharacterSlot& c = st->characters[slot];
        TargetView& tv = ws.target_views[slot];
        if (c.is_tower) {
            tv.accepts_fn = nullptr;
            tv.accepts_all = true;
            return;
        }
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        const bool fast_accept = (c.parent_id == INVALID_ENTITY_ID)
            && !c.timers.spawn_immune
            && (c.buffs.count == 0)
            && (c.state != GridEntityState::WAITING_TO_DEPLOY)
            && (c.state != GridEntityState::SPAWN_PATHFIND)
            && (c.state != GridEntityState::INGAME_PATHFIND)
            && !u.hides_when_not_attacking
            && ((c.flags & eng.entity_flags_.hidden) == 0);
        tv.accepts_fn = fast_accept ? nullptr : &target_view_accepts_cb;
        tv.accepts_all = true;
    }

    static bool target_view_accepts_cb(void* ctx, const CombatEntityView* asker, bool area_query) noexcept {
        auto* a = static_cast<AcceptsSlotCtx*>(ctx);
        return a->self->character_accepts(a->slot, asker, area_query);
    }

    static void reference_listener_cb(void* ctx, TargetView* ref) noexcept {
        auto* a = static_cast<AcceptsSlotCtx*>(ctx);
        CharacterSlot& c = a->self->st->characters[a->slot];
        c.reference_id = (ref != nullptr) ? ref->id() : INVALID_ENTITY_ID;
        if (c.action_holder_idx >= 0) {
            a->self->st->action_holders[c.action_holder_idx].reference_stored(a->self->action_env, c.reference_id);
        }
    }

    void sync_slot_to_views(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];

        // GridEntity (invariant fields initialized once in BattleStepContext ctor)
        GridEntity& gv = ws.grid_views[slot];
        gv.id = c.id;
        gv.side = c.side;
        gv.lane = c.lane;
        gv.x = c.x;
        gv.y = c.y;
        gv.z = c.z;
        gv.height_offset = c.height_offset;
        gv.dir_x = c.dir_x;
        gv.dir_y = c.dir_y;
        gv.prev_x = c.prev_x;
        gv.prev_y = c.prev_y;
        gv.prev_z = c.prev_z;
        gv.state = c.state;
        gv.flags = c.flags;
        gv.pending_flags = c.pending_flags;
        gv.collision_radius = c.collision_radius;
        gv.mass = c.mass;
        gv.deploy_countdown = c.deploy_countdown;
        gv.delay = c.delay;
        gv.block_countdown_ms = c.block_countdown_ms;
        gv.king_candidate = c.king_candidate;
        gv.targetable = c.targetable;
        gv.squared_distance_reduction = c.squared_distance_reduction;
        gv.pending_damage_amount = c.pending_damage_amount;
        gv.pending_damage_duration_ms = c.pending_damage_duration_ms;
        gv.beside_building_fn = u.character_building ? &beside_another_building_cb : nullptr;
        gv.crown_tower = c.crown_tower;
        gv.building = c.building;
        gv.air = c.air;
        gv.occludes = c.occludes;
        gv.occluder = c.occluder;
        gv.moved_since_copy = c.moved_since_copy;
        gv.alive = c.alive;
        gv.movement_active = c.movement_active;
        gv.movement_component = c.movement_component;
        gv.attached = c.attached;
        gv.clone = c.is_clone;

        // CombatEntityView
        CombatEntityView& cv = ws.combat_views[slot];
        cv.id = c.id;
        cv.side = c.side;
        cv.lane = c.lane;
        cv.x = c.x;
        cv.y = c.y;
        cv.z = c.z;
        cv.height_offset = c.height_offset;
        cv.collision_radius = c.collision_radius;
        cv.state = c.state;
        cv.flags = c.flags;
        cv.pending_flags = c.pending_flags;
        cv.deploy_countdown = c.deploy_countdown;
        cv.delay = c.delay;
        cv.king_candidate = c.king_candidate;
        cv.targetable = c.targetable;
        cv.squared_distance_reduction = c.squared_distance_reduction;
        cv.pending_damage_amount = c.pending_damage_amount;
        cv.pending_damage_duration_ms = c.pending_damage_duration_ms;
        cv.crown_tower = c.crown_tower;
        cv.building = c.building;
        cv.air = c.air;
        cv.alive = c.alive;

        // MoveEntity
        move::MoveEntity& mv = ws.move_views[slot];
        mv.id = c.id;
        mv.side = c.side;
        mv.lane = c.lane;
        mv.x = c.x;
        mv.y = c.y;
        mv.z = c.z;
        mv.height_offset = c.height_offset;
        mv.dir_x = c.dir_x;
        mv.dir_y = c.dir_y;
        mv.prev_x = c.prev_x;
        mv.prev_y = c.prev_y;
        mv.prev_z = c.prev_z;
        mv.state = c.state;
        mv.flags = c.flags;
        mv.pending_flags = c.pending_flags;
        mv.collision_radius = c.collision_radius;
        mv.mass = c.mass;
        mv.deploy_countdown = c.deploy_countdown;
        mv.delay = c.delay;
        mv.block_countdown_ms = c.block_countdown_ms;
        mv.king_candidate = c.king_candidate;
        mv.targetable = c.targetable;
        mv.squared_distance_reduction = c.squared_distance_reduction;
        mv.pending_damage_amount = c.pending_damage_amount;
        mv.pending_damage_duration_ms = c.pending_damage_duration_ms;
        if (u.character_building) {
            mv.beside_building_ctx = &accepts_ctxs_[slot];
            mv.beside_building_fn = [](const void* ctx) noexcept -> bool {
                auto* a = static_cast<const AcceptsSlotCtx*>(ctx);
                return a->self->beside_another_building(a->self->st->characters[a->slot].id);
            };
        } else {
            mv.beside_building_fn = nullptr;
            mv.beside_building_ctx = nullptr;
        }
        mv.crown_tower = c.crown_tower;
        mv.building = c.building;
        mv.air = c.air;
        mv.occludes = c.occludes;
        mv.occluder = c.occluder;
        mv.moved_since_copy = c.moved_since_copy;
        mv.alive = c.alive;
        mv.movement_active = c.movement_active;
        mv.movement_component = c.movement_component;
        mv.attached = c.attached;
        mv.is_clone = c.is_clone;

        // TargetView
        TargetView& tv = ws.target_views[slot];
        tv.config = &eng.targeting_configs_[static_cast<size_t>(c.unit_id)];
        tv.hit_points_present = c.has_hit_points;
        tv.hit_points = c.has_hit_points ? c.hp.hit_points : 0;
        tv.pending_damage_key = c.packed_level;
        tv.hidden_countdown_ms = 0;
        tv.crown_tower_target = c.crown_tower;
        tv.summoner_tower_entity = (u.summoner_tower != 0);
        refresh_target_view_accepts(slot);

        // Bind TargetingState pointers
        c.targeting.owner = &ws.combat_views[slot];
        c.targeting.config = &eng.targeting_configs_[static_cast<size_t>(c.unit_id)];
        c.targeting.reference_listener = &reference_listener_cb;
        c.targeting.reference_listener_ctx = &accepts_ctxs_[slot];
        c.targeting.targeting_component_active = c.is_active(SLOT_TARGETING);
        c.targeting.movement_component_active = c.movement_component && c.is_active(SLOT_MOVEMENT);
        c.targeting.target_locking_buffs = (c.buffs.count > 0) ? buff_target_lock_count(c) : 0;
    }

    inline void sync_combat_view_dynamic(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        CombatEntityView& cv = ws.combat_views[slot];
        cv.x = c.x;
        cv.y = c.y;
        cv.z = c.z;
        cv.height_offset = c.height_offset;
        cv.state = c.state;
        cv.flags = c.flags;
        cv.pending_flags = c.pending_flags;
        cv.deploy_countdown = c.deploy_countdown;
        cv.delay = c.delay;
        cv.pending_damage_amount = c.pending_damage_amount;
        cv.pending_damage_duration_ms = c.pending_damage_duration_ms;
        cv.air = c.air;
        cv.alive = c.alive;
        ws.target_views[slot].hit_points = c.has_hit_points ? c.hp.hit_points : 0;
        ws.target_views[slot].hidden_countdown_ms = 0;
        refresh_target_view_accepts(slot);
        c.targeting.targeting_component_active = c.is_active(SLOT_TARGETING);
        c.targeting.movement_component_active = c.movement_component && c.is_active(SLOT_MOVEMENT);
        c.targeting.target_locking_buffs = (c.buffs.count > 0) ? buff_target_lock_count(c) : 0;
    }

    inline void sync_move_view_dynamic(int16_t slot) noexcept {
        const CharacterSlot& c = st->characters[slot];
        move::MoveEntity& mv = ws.move_views[slot];
        mv.x = c.x;
        mv.y = c.y;
        mv.z = c.z;
        mv.height_offset = c.height_offset;
        mv.dir_x = c.dir_x;
        mv.dir_y = c.dir_y;
        mv.state = c.state;
        mv.flags = c.flags;
        mv.pending_flags = c.pending_flags;
        mv.deploy_countdown = c.deploy_countdown;
        mv.delay = c.delay;
        mv.block_countdown_ms = c.block_countdown_ms;
        mv.pending_damage_amount = c.pending_damage_amount;
        mv.pending_damage_duration_ms = c.pending_damage_duration_ms;
        mv.movement_active = c.movement_active;
        mv.moved_since_copy = c.moved_since_copy;
        mv.air = c.air;
        mv.alive = c.alive;
    }

    void bind_targeting_references(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        if (c.reference_id != INVALID_ENTITY_ID) {
            int16_t rs = find_char_slot_live_or_pending(c.reference_id);
            c.targeting.reference = (rs >= 0) ? &ws.target_views[rs] : nullptr;
            if (rs < 0) c.reference_id = INVALID_ENTITY_ID;
        } else {
            c.targeting.reference = nullptr;
        }
        if (c.previous_reference_id != INVALID_ENTITY_ID) {
            int16_t ps = find_char_slot_live_or_pending(c.previous_reference_id);
            c.targeting.previous_reference = (ps >= 0) ? &ws.target_views[ps] : nullptr;
            if (ps < 0) c.previous_reference_id = INVALID_ENTITY_ID;
        } else {
            c.targeting.previous_reference = nullptr;
        }
    }

    void pull_from_combat(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        const CombatEntityView& cv = ws.combat_views[slot];
        GridEntity& gv = ws.grid_views[slot];
        move::MoveEntity& mv = ws.move_views[slot];
        c.x = gv.x = mv.x = cv.x;
        c.y = gv.y = mv.y = cv.y;
        c.z = gv.z = mv.z = cv.z;
        c.height_offset = gv.height_offset = mv.height_offset = cv.height_offset;
        c.state = gv.state = mv.state = cv.state;
        c.flags = gv.flags = mv.flags = cv.flags;
        c.pending_flags = gv.pending_flags = mv.pending_flags = cv.pending_flags;
        c.deploy_countdown = gv.deploy_countdown = mv.deploy_countdown = cv.deploy_countdown;
        c.delay = gv.delay = mv.delay = cv.delay;
        c.pending_damage_amount = gv.pending_damage_amount = mv.pending_damage_amount = cv.pending_damage_amount;
        c.pending_damage_duration_ms = gv.pending_damage_duration_ms = mv.pending_damage_duration_ms = cv.pending_damage_duration_ms;
        c.alive = gv.alive = mv.alive = cv.alive;
        c.air = gv.air = mv.air = cv.air;
        c.reference_id = c.targeting.reference ? c.targeting.reference->id() : INVALID_ENTITY_ID;
        c.previous_reference_id = c.targeting.previous_reference ? c.targeting.previous_reference->id() : INVALID_ENTITY_ID;
    }

    void pull_from_move(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        const move::MoveEntity& mv = ws.move_views[slot];
        GridEntity& gv = ws.grid_views[slot];
        CombatEntityView& cv = ws.combat_views[slot];
        c.x = gv.x = cv.x = mv.x;
        c.y = gv.y = cv.y = mv.y;
        c.z = gv.z = cv.z = mv.z;
        c.height_offset = gv.height_offset = cv.height_offset = mv.height_offset;
        c.dir_x = gv.dir_x = mv.dir_x;
        c.dir_y = gv.dir_y = mv.dir_y;
        c.state = gv.state = cv.state = mv.state;
        c.flags = gv.flags = cv.flags = mv.flags;
        c.pending_flags = gv.pending_flags = cv.pending_flags = mv.pending_flags;
        c.deploy_countdown = gv.deploy_countdown = cv.deploy_countdown = mv.deploy_countdown;
        c.delay = gv.delay = cv.delay = mv.delay;
        c.block_countdown_ms = gv.block_countdown_ms = mv.block_countdown_ms;
        c.pending_damage_amount = gv.pending_damage_amount = cv.pending_damage_amount = mv.pending_damage_amount;
        c.pending_damage_duration_ms = gv.pending_damage_duration_ms = cv.pending_damage_duration_ms = mv.pending_damage_duration_ms;
        c.movement_active = gv.movement_active = mv.movement_active;
        c.moved_since_copy = gv.moved_since_copy = mv.moved_since_copy;
        c.alive = gv.alive = cv.alive = mv.alive;
        c.air = gv.air = cv.air = mv.air;
    }

    void refresh_hit_points(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        if (!c.has_hit_points) return;
        c.alive = c.hp.alive();
        ws.grid_views[slot].alive = c.alive;
        ws.combat_views[slot].alive = c.alive;
        ws.move_views[slot].alive = c.alive;
        ws.target_views[slot].hit_points = c.hp.hit_points;
    }

    // ------------------------------------------------------------------------
    // BuffComponent Helpers
    // Ported from crforge core/src/main/java/org/crforge/core/battle/unit/{BuffComponent,BuffInstance}.java @ c82e2d0f
    // ------------------------------------------------------------------------
    int32_t buff_invisible_count(const CharacterSlot& c) const noexcept {
        int32_t n = 0;
        for (int32_t i = 0; i < c.buffs.count; ++i) {
            const BuffRow& br = eng.tables_->buffs[static_cast<size_t>(c.buffs.at(st->buff_pool, i).buff_id)];
            if (br.invisible) ++n;
        }
        return n;
    }

    int32_t buff_target_lock_count(const CharacterSlot& c) const noexcept {
        int32_t n = 0;
        for (int32_t i = 0; i < c.buffs.count; ++i) {
            const BuffRow& br = eng.tables_->buffs[static_cast<size_t>(c.buffs.at(st->buff_pool, i).buff_id)];
            if (br.lock_target) ++n;
        }
        return n;
    }

    bool buff_ignores_pushback(const CharacterSlot& c) const noexcept {
        for (int32_t i = 0; i < c.buffs.count; ++i) {
            const BuffRow& br = eng.tables_->buffs[static_cast<size_t>(c.buffs.at(st->buff_pool, i).buff_id)];
            if (br.ignore_push_back) return true;
        }
        return false;
    }

    int32_t buff_override_charge_range(const CharacterSlot& c) const noexcept {
        for (int32_t i = 0; i < c.buffs.count; ++i) {
            const BuffRow& br = eng.tables_->buffs[static_cast<size_t>(c.buffs.at(st->buff_pool, i).buff_id)];
            if (br.override_charge_range > 0) return br.override_charge_range;
        }
        return 0;
    }

    int32_t buff_override_projectile(const CharacterSlot& c) const noexcept {
        for (int32_t i = 0; i < c.buffs.count; ++i) {
            const BuffRow& br = eng.tables_->buffs[static_cast<size_t>(c.buffs.at(st->buff_pool, i).buff_id)];
            if (br.override_projectile_id != INVALID_ROW_INDEX) return br.override_projectile_id;
        }
        return INVALID_ROW_INDEX;
    }

    uint64_t buff_tags(const CharacterSlot& c) const noexcept {
        uint64_t acc = 0;
        for (int32_t i = 0; i < c.buffs.count; ++i) {
            const BuffRow& br = eng.tables_->buffs[static_cast<size_t>(c.buffs.at(st->buff_pool, i).buff_id)];
            acc |= br.game_tags_to_set.lo;
        }
        return acc;
    }

    int32_t buff_speed_percents(const CharacterSlot& c, int32_t* out_buf) const noexcept {
        int32_t n = 0;
        for (int32_t i = 0; i < c.buffs.count; ++i) {
            const BuffRow& br = eng.tables_->buffs[static_cast<size_t>(c.buffs.at(st->buff_pool, i).buff_id)];
            out_buf[n++] = br.speed_multiplier;
        }
        return n;
    }

    int32_t buff_scale_multiplier(const CharacterSlot& c, int32_t base, int32_t kind) const noexcept {
        // kind: 0 = speed, 1 = hit_speed, 2 = spawn_speed, 3 = damage_percent
        // Exact crforge BuffComponent.scale(): percent starts at 100, each buff adds (mult - 100) if mult != 0?
        // Wait: let's match BuffComponent.java exact multiplier folding!
        // In BuffComponent.java:
        //   SpeedBudget.speedModifier(percents, base):
        //   fastest > 100 and slowest < 100 (or 0 => 0)!
        // Let's use move::SpeedBudget::speed_modifier!
        int32_t percents[BW_MAX_BUFFS];
        int32_t n = 0;
        for (int32_t i = 0; i < c.buffs.count; ++i) {
            const BuffRow& br = eng.tables_->buffs[static_cast<size_t>(c.buffs.at(st->buff_pool, i).buff_id)];
            int32_t m = 0;
            if (kind == 0) m = br.speed_multiplier;
            else if (kind == 1) m = br.hit_speed_multiplier;
            else if (kind == 2) m = br.spawn_speed_multiplier;
            else m = br.damage_multiplier;
            percents[n++] = m;
        }
        return move::SpeedBudget::speed_modifier(percents, n, base);
    }

    int32_t buff_speed(const CharacterSlot& c, int32_t base) const noexcept {
        return buff_scale_multiplier(c, base, 0);
    }

    int32_t buff_hit_speed(const CharacterSlot& c, int32_t base) const noexcept {
        return buff_scale_multiplier(c, base, 1);
    }

    int32_t buff_spawn_speed(const CharacterSlot& c, int32_t base) const noexcept {
        return buff_scale_multiplier(c, base, 2);
    }

    int32_t buff_spawn_rate(const CharacterSlot& c) const noexcept {
        if ((c.flags & eng.entity_flags_.no_spawn_timer) != 0) return 0;
        return buff_spawn_speed(c, 100);
    }

    int32_t buff_fold_percents(const CharacterSlot& c, bool crown_tower) const noexcept {
        // Exact port of BuffComponent.java:1018-1052 (foldPercents) @ c82e2d0f:
        // Values < 1 count for nothing (e.g. DamageMultiplier = -100 leaves hits at 100%).
        int32_t up = 100;
        int32_t down = 100;
        for (int32_t i = 0; i < c.buffs.count; ++i) {
            const BuffRow& br = eng.tables_->buffs[static_cast<size_t>(c.buffs.at(st->buff_pool, i).buff_id)];
            const int32_t value = crown_tower ? br.character_crown_tower_damage_percent : br.damage_multiplier;
            if (value < 1) continue;
            if (value > 100) {
                if (value > up) up = value;
            } else if (value < 100) {
                if (value < down) down = value;
            }
        }
        return fixed::div_or_zero(wrap_mul(down, up), 100);
    }

    int32_t buff_damage_percent(const CharacterSlot& c) const noexcept {
        return buff_fold_percents(c, false);
    }

    int32_t buff_crown_tower_damage_percent(const CharacterSlot& c) const noexcept {
        return buff_fold_percents(c, true);
    }

    int32_t buff_modify_incoming_damage(const CharacterSlot& c, int32_t dmg) const noexcept {
        // Exact BuffComponent.damageReduction @ c82e2d0f: high = max(0, v), low = min(0, v), total = high + low, clamp [-cap, +cap]
        int32_t high = 0;
        int32_t low = 0;
        for (int32_t i = 0; i < c.buffs.count; ++i) {
            const BuffRow& br = eng.tables_->buffs[static_cast<size_t>(c.buffs.at(st->buff_pool, i).buff_id)];
            if (br.damage_reduction > high) high = br.damage_reduction;
            if (br.damage_reduction < low) low = br.damage_reduction;
        }
        int32_t total = wrap_add(high, low);
        if (total == 0) return dmg;
        int32_t cap = eng.tables_->global_config.protection_cap_percentage;
        int32_t pct = total;
        if (pct > cap) pct = cap;
        if (pct < -cap) pct = -cap;
        return fixed::div(wrap_mul(wrap_sub(100, pct), dmg), 100);
    }

    bool buff_carries_id(const CharacterSlot& c, int32_t buff_id) const noexcept {
        for (int32_t i = 0; i < c.buffs.count; ++i) {
            if (c.buffs.at(st->buff_pool, i).buff_id == buff_id) return true;
        }
        return false;
    }

    bool buff_carries_name(const CharacterSlot& c, std::string_view name) const noexcept {
        for (int32_t i = 0; i < c.buffs.count; ++i) {
            if (eng.tables_->str(eng.tables_->buffs[static_cast<size_t>(c.buffs.at(st->buff_pool, i).buff_id)].name) == name) {
                return true;
            }
        }
        return false;
    }

    bool unit_ignores_buff(const UnitRow& u, int32_t buff_id) const noexcept {
        const int32_t* ids = eng.tables_->ids_ptr(u.ignore_buff_ids);
        for (int32_t i = 0; i < u.ignore_buff_ids.count; ++i) {
            if (ids[i] == buff_id) return true;
        }
        return false;
    }

    // Exact port of BuffComponent.java:480-489 (sourceKey) @ c82e2d0f
    int32_t buff_source_key(int32_t source_id) const noexcept {
        if (source_id == INVALID_ENTITY_ID) return INVALID_ENTITY_ID;
        int16_t ps = find_proj_slot_live_or_pending(source_id);
        if (ps >= 0) {
            int32_t oid = st->projectiles[ps].state.owner_id_kept;
            if (oid == INVALID_ENTITY_ID) oid = st->projectiles[ps].state.owner_id;
            if (oid != INVALID_ENTITY_ID) return oid;
        }
        return source_id;
    }

    // Exact port of BuffInstance.java:216-244 (Client 17 applyFromSource) @ c82e2d0f
    static void buff_apply_from_source(
        BuffInstanceState& inst, int32_t source_key, int32_t time_ms, int32_t packed_level) noexcept {
        int32_t idx = -1;
        for (int32_t i = 0; i < inst.source_app_count; ++i) {
            if (inst.source_apps[i].key == source_key) {
                idx = i;
                break;
            }
        }
        if (idx >= 0) {
            inst.source_apps[idx].time_ms = time_ms;
            inst.source_apps[idx].packed_level = packed_level;
        } else if (inst.source_app_count < BW_MAX_BUFF_APPS) {
            inst.source_apps[inst.source_app_count++] = BuffSourceApp{source_key, time_ms, packed_level};
        }
        bool found = false;
        for (int32_t i = 0; i < inst.source_app_count; ++i) {
            if (inst.source_apps[i].time_ms == 0) continue;
            if (!found || PackedLevel::level(inst.source_apps[i].packed_level) > PackedLevel::level(inst.packed_level)) {
                inst.packed_level = inst.source_apps[i].packed_level;
            }
            found = true;
        }
    }

    // Exact port of BuffInstance.java:268-278 (Client 17 step sourceApplications) @ c82e2d0f
    static void buff_step_source_apps(BuffInstanceState& inst, int32_t step_ms) noexcept {
        for (int32_t i = inst.source_app_count - 1; i >= 0; --i) {
            if (inst.source_apps[i].time_ms >= 0) {
                int32_t cur = inst.source_apps[i].time_ms;
                inst.source_apps[i].time_ms = wrap_sub(cur > step_ms ? cur : step_ms, step_ms);
            }
            if (inst.source_apps[i].time_ms == 0) {
                for (int32_t j = i; j + 1 < inst.source_app_count; ++j) {
                    inst.source_apps[j] = inst.source_apps[j + 1];
                }
                --inst.source_app_count;
            }
        }
    }

    int32_t entity_cast_id(int32_t id) const noexcept {
        if (id == INVALID_ENTITY_ID) return -1;
        EntityRef ref{};
        if (!find_entity_ref_live_or_pending(id, ref)) return -1;
        if (ref.kind == KIND_CHARACTER) return st->characters[ref.slot].cast_id;
        if (ref.kind == KIND_PROJECTILE) return st->projectiles[ref.slot].state.cast_id;
        if (ref.kind == KIND_AREA_EFFECT) return st->areas[ref.slot].state.cast_id;
        return -1;
    }

    void apply_buff(
        int16_t target_slot,
        int32_t buff_id,
        int32_t time_ms,
        int32_t packed_level,
        int32_t source_id,
        int32_t source_side,
        int32_t parent_id,
        bool from_own_action = false) noexcept {
        if (target_slot < 0 || buff_id < 0 || static_cast<size_t>(buff_id) >= eng.tables_->buffs.size()) {
            return;
        }
        CharacterSlot& target = st->characters[target_slot];
        // Exact BuffComponent.java:328-339 @ c82e2d0f: offerBuff runs BEFORE all gates (NO_BUFFS, ignoreBuffs, etc.)!
        if (target.action_holder_idx >= 0) {
            int32_t offered = st->action_holders[target.action_holder_idx].offer_buff(st->action_storage, buff_id);
            if (offered == INVALID_ROW_INDEX) return;
            buff_id = offered;
        }
        if ((target.flags & eng.entity_flags_.no_buffs) != 0) return;
        const UnitRow& tu = eng.tables_->units[static_cast<size_t>(target.unit_id)];
        if (unit_ignores_buff(tu, buff_id)) return;

        const BuffRow& br = eng.tables_->buffs[static_cast<size_t>(buff_id)];
        if (br.no_effect_to_crown_towers && target.crown_tower) return;
        if (br.ignore_buildings && target.building) return;
        if (st->client_17 && target.kamikaze_hit_ended && tu.kamikaze_time_ms == 0 && br.death_spawn_count >= 1) return;

        if (eng.cov != nullptr) {
            eng.cov->hit_buff_row(buff_id);
        }

        const int32_t rebased_level = PackedLevel::pack(packed_level, eng.rarity_table(br.rarity_id));
        const int32_t src_cast_id = (br.cast_id_specific_buff && source_id != INVALID_ENTITY_ID)
            ? entity_cast_id(source_id) : -1;

        bool create = true;
        // Exact BuffComponent.java:389-427 matching & refresh (does NOT return early before rider handOver!)
        for (int32_t i = target.buffs.count - 1; i >= 0 && !br.add_as_individual_buff; --i) {
            BuffInstanceState& inst = target.buffs.at(st->buff_pool, i);
            const bool same = (inst.buff_id == buff_id);
            bool refresh = false;
            if (br.enable_stacking) {
                refresh = same && (inst.source_id == source_id);
            } else if (!same) {
                refresh = false;
            } else if (br.player_specific_buff) {
                refresh = (source_id != INVALID_ENTITY_ID) && (inst.source_side == source_side);
            } else if (br.cast_id_specific_buff) {
                refresh = (source_id != INVALID_ENTITY_ID) && (inst.cast_id == src_cast_id);
            } else {
                refresh = true;
            }
            if (refresh) {
                if (time_ms < 0 || inst.remaining_ms >= 0) {
                    if (time_ms < 0) inst.remaining_ms = -1;
                    else if (time_ms > inst.remaining_ms) inst.remaining_ms = time_ms;
                }
                // Exact port of BuffComponent.java:412-416 & BuffInstance.java:175-194 @ c82e2d0f
                if (st->client_17 && source_id != INVALID_ENTITY_ID) {
                    buff_apply_from_source(inst, buff_source_key(source_id), time_ms, rebased_level);
                } else if (static_cast<int8_t>(inst.packed_level) < static_cast<int8_t>(rebased_level)) {
                    inst.packed_level = rebased_level;
                }
                if (br.on_stacked_action_id != INVALID_ROW_INDEX) {
                    if (ActionHolder* ah = get_or_create_action_holder_for_char_slot(target_slot)) {
                        // BuffComponent.java:755-764: buff hooks pass target's own holder as cause
                        ah->schedule(action_env, br.on_stacked_action_id, ACTION_OWN_DELAY, false, target.id);
                    }
                }
                create = false;
            }
        }

        // An instance with the same parent already listed, of any row, stops a new one.
        if (create && parent_id != INVALID_ENTITY_ID) {
            for (int32_t i = 0; i < target.buffs.count; ++i) {
                if (target.buffs.at(st->buff_pool, i).parent_id == parent_id) {
                    create = false;
                    break;
                }
            }
        }

        int32_t src_launcher_id = INVALID_ENTITY_ID;
        if (source_id != INVALID_ENTITY_ID) {
            int16_t ps = find_proj_slot_live_or_pending(source_id);
            if (ps >= 0) {
                src_launcher_id = st->projectiles[ps].state.owner_id_kept;
                if (src_launcher_id == INVALID_ENTITY_ID) {
                    src_launcher_id = st->projectiles[ps].state.owner_id;
                }
            }
        }

        if (create && target.buffs.count < BW_MAX_BUFFS) {
            int16_t bslot = st->buff_pool.alloc();
            if (bslot >= 0) {
                target.buffs.indices[target.buffs.count++] = bslot;
                if (!target.is_tower) {
                    ws.target_views[target_slot].accepts_fn = &target_view_accepts_cb;
                }
                BuffInstanceState& inst = st->buff_pool.items[bslot];
                inst = BuffInstanceState{};
                inst.buff_id = buff_id;
                inst.remaining_ms = time_ms;
                inst.packed_level = rebased_level;
                inst.source_id = source_id;
                inst.source_launcher_id = src_launcher_id;
                inst.source_side = source_side;
                // Exact port of BuffInstance.java:116 @ c82e2d0f: keep parent only when enableStacking
                inst.parent_id = br.enable_stacking ? parent_id : INVALID_ENTITY_ID;
                inst.cast_id = src_cast_id;
                inst.from_own_action = from_own_action;
                inst.spawner_timer_ms = br.spawn_start_time_ms;
                inst.spawns_left = br.spawn_limit;
                // Exact port of BuffComponent.java:457-459 (Client 17) @ c82e2d0f
                if (st->client_17 && source_id != INVALID_ENTITY_ID) {
                    buff_apply_from_source(inst, buff_source_key(source_id), time_ms, rebased_level);
                }

                if (br.override_charge_range != 0 && target.movement_component && !target.is_tower) {
                    reset_charge(target_slot);
                }
                if (br.on_start_action_id != INVALID_ROW_INDEX) {
                    if (ActionHolder* ah = get_or_create_action_holder_for_char_slot(target_slot)) {
                        // BuffComponent.java:755-764: buff hooks pass target's own holder as cause (works even before holder_add!)
                        ah->schedule(action_env, br.on_start_action_id, ACTION_OWN_DELAY, false, target.id);
                    }
                }
            }
        }

        // Exact BuffComponent.java:499-525 handOver: riders inherit buff on BOTH create and refresh!
        if (!target.is_tower && tu.spawn_attach != 0 && !br.clone_buff && target.rider_count > 0) {
            int32_t inherit_id = br.attached_inherit_as_buff_id != INVALID_ROW_INDEX
                ? br.attached_inherit_as_buff_id : buff_id;
            for (int32_t r = 0; r < target.rider_count; ++r) {
                // Only live riders (not pending riders made this tick!)
                int16_t rslot = find_char_slot_live(target.rider_ids[r]);
                if (rslot >= 0) {
                    apply_buff(rslot, inherit_id, time_ms, packed_level, source_id, source_side, parent_id, false);
                }
            }
        }
    }

    void remove_buff_at(int16_t slot, int32_t idx, bool run_remove_action) noexcept {
        CharacterSlot& c = st->characters[slot];
        if (idx < 0 || idx >= c.buffs.count) return;
        int16_t bslot = c.buffs.indices[idx];
        BuffInstanceState removed = st->buff_pool.items[bslot];
        st->buff_pool.free_slot(bslot);
        for (int32_t j = idx; j + 1 < c.buffs.count; ++j) {
            c.buffs.indices[j] = c.buffs.indices[j + 1];
        }
        c.buffs.indices[c.buffs.count - 1] = -1;
        --c.buffs.count;
        if (run_remove_action) {
            const BuffRow& br = eng.tables_->buffs[static_cast<size_t>(removed.buff_id)];
            if (br.on_remove_action_id != INVALID_ROW_INDEX) {
                if (ActionHolder* ah = get_or_create_action_holder_for_char_slot(slot)) {
                    // BuffComponent.java:755-764: buff hooks pass target's own holder as cause
                    ah->schedule(action_env, br.on_remove_action_id, ACTION_OWN_DELAY, false, c.id);
                }
            }
        }
    }

    void buff_remove_on_attack(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        for (int32_t i = c.buffs.count - 1; i >= 0; --i) {
            const BuffInstanceState& inst = c.buffs.at(st->buff_pool, i);
            const BuffRow& br = eng.tables_->buffs[static_cast<size_t>(inst.buff_id)];
            if (br.remove_on_attack && inst.parent_id == INVALID_ENTITY_ID) {
                remove_buff_at(slot, i, true);
            }
        }
    }

    void buff_delete_death_spawns(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        for (int32_t i = c.buffs.count - 1; i >= 0; --i) {
            const BuffRow& br = eng.tables_->buffs[static_cast<size_t>(c.buffs.at(st->buff_pool, i).buff_id)];
            if (br.death_spawn_unit_id != INVALID_ROW_INDEX) {
                remove_buff_at(slot, i, false);
            }
        }
    }

    void queue_buff_over_time_damage(
        int32_t target_id, int32_t source_id, int32_t source_side, int32_t amount, int32_t damage_type_id) noexcept {
        if (st->hit_queue.hit_count >= BW_MAX_HIT_QUEUE) return;
        QueuedHit& q = st->hit_queue.hits[st->hit_queue.hit_count++];
        q = QueuedHit{};
        q.kind = QueuedHitKind::BUFF_OVER_TIME;
        q.target_id = target_id;
        q.source_id = source_id;
        q.cause_id = source_id;
        q.source_side = source_side;
        q.amount = amount;
        q.damage_type_id = damage_type_id;
    }

    void queue_buff_heal_amount(int32_t target_id, int32_t amount, int32_t max_heal_percent) noexcept {
        if (st->hit_queue.heal_count >= BW_MAX_HEAL_QUEUE) return;
        QueuedHeal& h = st->hit_queue.heals[st->hit_queue.heal_count++];
        h = QueuedHeal{};
        h.target_id = target_id;
        h.cause_id = INVALID_ENTITY_ID;
        h.heal_type_id = INVALID_ROW_INDEX;
        h.amount = amount;
        h.max_heal_percent = max_heal_percent;
        h.is_typed = true;
    }

    bool accepts_typed_damage(int16_t slot, bool passes_hidden) noexcept {
        CharacterSlot& c = st->characters[slot];
        if (!c.has_hit_points) return false;
        DmgCbCtx dctx{};
        DamageQueries dq = build_damage_queries(slot, INVALID_ENTITY_ID, INVALID_ENTITY_ID, passes_hidden, false, false, dctx);
        return !dq.damage_forbidden && !dq.hidden && !dq.immune && !dq.untouchable;
    }

    void visit_buffs(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        if (c.buffs.count == 0) return;
        // Exact port of BuffComponent.java:772-969 & BuffInstance.java:264-353 @ c82e2d0f
        for (int32_t i = c.buffs.count - 1; i >= 0; --i) {
            if (i >= c.buffs.count) continue;
            BuffInstanceState& inst = c.buffs.at(st->buff_pool, i);
            const BuffRow& br = eng.tables_->buffs[static_cast<size_t>(inst.buff_id)];

            // 1. Step remaining time (never below 0; <0 is FOREVER) & Client 17 source apps
            if (inst.remaining_ms >= 0) {
                inst.remaining_ms = wrap_sub(inst.remaining_ms > TICK_MS ? inst.remaining_ms : TICK_MS, TICK_MS);
            }
            if (inst.source_app_count > 0) {
                buff_step_source_apps(inst, TICK_MS);
            }

            // 2. Life condition expression (only when remaining != FOREVER && remaining != 0)
            if (inst.remaining_ms > 0 && br.alive_if_true_expr_id != INVALID_ROW_INDEX) {
                int32_t keep = eval_expr_for_entity(c.id, br.alive_if_true_expr_id, INVALID_CONTEXT_ID);
                if (keep == 0) {
                    inst.remaining_ms = 0;
                }
            }

            // 3. Follow source clock (e.g. Earthquake synchronizing hit counter to AreaEffect age)
            if (br.hit_tick_from_source != 0 && inst.source_id != INVALID_ENTITY_ID && inst.remaining_ms >= 0) {
                int16_t as = find_area_slot_live_or_pending(inst.source_id);
                if (as >= 0) {
                    const AreaEffectState& ae = st->areas[as].state;
                    const AreaEffectRow& ar = eng.tables_->area_effects[static_cast<size_t>(ae.row_index)];
                    int32_t life = ae.lifetime_override >= 0 ? ae.lifetime_override : ar.life_duration_ms;
                    int32_t age = wrap_sub(life, ae.countdown);
                    int32_t freq = br.hit_frequency > 0 ? br.hit_frequency : 0;
                    int32_t rem = (freq == 0) ? age : (age % freq);
                    inst.hit_counter = fixed::div(rem, TICK_MS);
                }
            }

            // 4. Buff spawner step (e.g. Evo Skeletons)
            if (br.spawn_object_unit_id != INVALID_ROW_INDEX && br.spawn_interval_ms >= 1 && inst.spawns_left >= 1) {
                int32_t rate = buff_spawn_rate(c);
                inst.spawner_timer_ms = wrap_sub(inst.spawner_timer_ms, rate / 2);
                if (inst.spawner_timer_ms <= 0) {
                    // Spawn one unit of spawn_object_unit_id (checking group_max_size if same unit)
                    const UnitRow& cu = eng.tables_->units[static_cast<size_t>(br.spawn_object_unit_id)];
                    bool grouped = (cu.group_max_size >= 1 && c.chained && c.unit_id == br.spawn_object_unit_id);
                    bool allow = true;
                    if (grouped) {
                        // Exact port of CharacterEntity.java:2028-2038 (chainSize walks back to chainHead first!)
                        int16_t head = slot;
                        int32_t back_guard = 0;
                        while (back_guard < BW_MAX_CHARACTERS) {
                            int16_t prev = find_char_slot_live_or_pending(st->characters[head].chain_prev_id);
                            if (prev < 0) break;
                            head = prev;
                            ++back_guard;
                        }
                        int32_t csize = 0;
                        int16_t cur = head;
                        while (cur >= 0 && csize < BW_MAX_CHARACTERS) {
                            ++csize;
                            cur = find_char_slot_live_or_pending(st->characters[cur].chain_next_id);
                        }
                        if (csize >= cu.group_max_size) allow = false;
                    }
                    if (allow) {
                        live_spawn(slot, br.spawn_object_unit_id, 1, 0, grouped, br.spawner_alive_required ? c.id : INVALID_ENTITY_ID);
                    }
                    ++inst.spawn_made;
                    if (br.spawn_limit >= 1) --inst.spawns_left;
                    int32_t next_t = (inst.spawn_made < br.spawn_number) ? br.spawn_interval_ms : br.spawn_pause_time_ms;
                    if (inst.spawn_made >= br.spawn_number) inst.spawn_made = 0;
                    int32_t nt = wrap_add(inst.spawner_timer_ms, next_t);
                    inst.spawner_timer_ms = nt > 1 ? nt : 1;
                }
            }

            // 5. Over-time damage / healing (runs BEFORE finished removal!)
            // NOTE: Attract / lateral push (BuffPush) is applied ONLY by AreaEffectEntity (projectile_area.cpp),
            // matching crforge AreaEffectEntity.java:1382 @ c82e2d0f (not BuffComponent).
            int32_t period = 0;
            {
                const int32_t freq = br.hit_frequency > 0 ? br.hit_frequency : 0;
                const bool once = (freq < 1) || (br.hit_frequency < 0);
                if (freq > 0 || br.hit_frequency < 0) {
                    inst.hit_counter = wrap_add(inst.hit_counter, 1);
                    if (inst.hit_counter == 1 && once) {
                        period = 1000;
                    } else if (!once && inst.hit_counter >= fixed::div(freq, TICK_MS)) {
                        inst.hit_counter = 0;
                        period = freq;
                    }
                }
            }
            if (period != 0) {
                if (br.damage_type_id != INVALID_ROW_INDEX || br.heal_type_id != INVALID_ROW_INDEX) {
                    // Exact BuffComponent.typedOverTime (client 17)
                    if (br.damage_type_id != INVALID_ROW_INDEX) {
                        const DamageTypeRow& dt = eng.tables_->damage_types[static_cast<size_t>(br.damage_type_id)];
                        const bool damages_hidden = (dt.flags & DMG_FLAG_DAMAGES_HIDDEN) != 0;
                        if (accepts_typed_damage(slot, damages_hidden)) {
                            int32_t dmg = dt.amount(c.crown_tower, c.building);
                            const RarityTable& rt = eng.rarity_table(br.rarity_id);
                            dmg = LevelScaling::scale(eng.scaling_globals_, dmg, inst.packed_level, ScalingMode::CARD_DAMAGE, &rt);
                            int16_t src_slot = find_char_slot_live_or_pending(inst.source_id);
                            if (src_slot >= 0) {
                                const CharacterSlot& sc = st->characters[src_slot];
                                dmg = fixed::div(wrap_mul(dmg, buff_damage_percent(sc)), 100);
                                if (dmg < 0) dmg = 0;
                                if (c.crown_tower) {
                                    dmg = fixed::div(wrap_mul(dmg, buff_crown_tower_damage_percent(sc)), 100);
                                    if (dmg < 0) dmg = 0;
                                }
                            }
                            dmg = buff_modify_incoming_damage(c, dmg);
                            if (dmg < 0) dmg = 0;
                            if (dmg >= 1) {
                                queue_buff_over_time_damage(c.id, inst.source_id, inst.source_side, dmg, br.damage_type_id);
                            }
                        }
                    }
                    if (br.heal_type_id != INVALID_ROW_INDEX && c.has_hit_points && !c.kamikaze_hit_ended) {
                        const HealTypeRow& ht = eng.tables_->heal_types[static_cast<size_t>(br.heal_type_id)];
                        int32_t amt = ht.amount(c.crown_tower);
                        if (ht.level_scaling) {
                            const RarityTable& rt = eng.rarity_table(br.rarity_id);
                            amt = LevelScaling::scale(eng.scaling_globals_, amt, inst.packed_level, ScalingMode::CARD_DAMAGE, &rt);
                        }
                        queue_buff_heal_amount(c.id, amt, ht.max_heal_percent);
                    }
                } else {
                    // Exact BuffComponent.overTime (plain DPS/HPS)
                    const RarityTable& rt = eng.rarity_table(br.rarity_id);
                    int32_t dmg = 0;
                    int32_t heal = 0;
                    if (c.crown_tower) {
                        if (br.crown_tower_damage_per_hit >= 1) {
                            dmg = LevelScaling::scale(eng.scaling_globals_, br.crown_tower_damage_per_hit, inst.packed_level, ScalingMode::CARD_DAMAGE, &rt);
                        } else {
                            int32_t val = buff_damage_per_second(br, inst.packed_level, eng.scaling_globals_);
                            int32_t pct = wrap_add(br.crown_tower_damage_percent > -100 ? br.crown_tower_damage_percent : -100, 100);
                            val = fixed::div(wrap_add(wrap_mul(pct, val), 99), 100);
                            dmg = fixed::div(wrap_mul(val, br.hit_frequency > 0 ? br.hit_frequency : 0), 1000);
                        }
                        int32_t hval = LevelScaling::scale(eng.scaling_globals_, br.heal_per_second, inst.packed_level, ScalingMode::CARD_DAMAGE, &rt);
                        int32_t hpct = wrap_add(br.crown_tower_damage_percent > -100 ? br.crown_tower_damage_percent : -100, 100);
                        heal = fixed::div(wrap_add(wrap_mul(hpct, hval), 99), 100);
                    } else {
                        int32_t dps = buff_damage_per_second(br, inst.packed_level, eng.scaling_globals_);
                        dmg = fixed::div(wrap_mul(dps, period), 1000);
                        int32_t hps = LevelScaling::scale(eng.scaling_globals_, br.heal_per_second, inst.packed_level, ScalingMode::CARD_DAMAGE, &rt);
                        heal = fixed::div(wrap_mul(hps, period), 1000);
                        if (c.building && br.building_damage_percent != 0) {
                            dmg = fixed::div(wrap_mul(br.building_damage_percent, dmg), 100);
                        }
                    }
                    if (dmg >= 1) {
                        dmg = buff_modify_incoming_damage(c, dmg);
                        if (c.has_hit_points) {
                            queue_buff_over_time_damage(c.id, inst.source_id, inst.source_side, dmg, INVALID_ROW_INDEX);
                        }
                    }
                    if (c.kamikaze_hit_ended) heal = 0;
                    if (heal >= 1 && c.has_hit_points) {
                        bool is_king = c.is_tower && eng.tables_->units[static_cast<size_t>(c.unit_id)].king != 0;
                        Healing::heal(c.hp, heal, br.allowed_over_heal_percent, is_king);
                        refresh_hit_points(slot);
                    }
                }
            }

            // 7. Remove if finished (BuffInstance.java:159-164 & BuffComponent.java:800 @ c82e2d0f)
            const bool parent_removable =
                (inst.parent_id != INVALID_ENTITY_ID) && !is_listed_and_not_removable(inst.parent_id);
            if (parent_removable || inst.remaining_ms == 0) {
                inst.finished = true;
                remove_buff_at(slot, i, true);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Entity State Setter (exact port of GridStateSetter.java @ c82e2d0f)
    // ------------------------------------------------------------------------
    static constexpr bool hook_state(int32_t s) noexcept {
        return s == GridEntityState::FOLLOWING_REMOVED
            || s == GridEntityState::FOLLOWING_REMOVED_BUILDING
            || s == GridEntityState::COMPONENTS_DISABLED;
    }

    static constexpr bool interrupts_deployment(int32_t s) noexcept {
        return s == GridEntityState::CLONE_SETUP
            || s == GridEntityState::FOLLOWING_REMOVED
            || s == GridEntityState::FOLLOWING_REMOVED_BUILDING;
    }

    void reset_route(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        if (!c.movement_component) return;
        c.movement.route.clear();
        c.movement.route_leads_away = 0;
    }

    void reset_charge(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        if (!c.movement_component) return;
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        bool charges = (u.charge_range != 0) || (buff_override_charge_range(c) != 0);
        c.movement.charge_progress = charges ? 0 : move::MovementState::CHARGE_INACTIVE;
        c.targeting.charge_strike = false;
    }

    void switch_component(int16_t slot, int32_t comp_slot, bool on) noexcept {
        CharacterSlot& c = st->characters[slot];
        c.set_active(comp_slot, on);
        if (comp_slot == SLOT_TARGETING) {
            c.targeting.targeting_component_active = on;
            if (!on) {
                const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
                if (u.dash_count >= 1) {
                    dash_reset(slot);
                }
                c.targeting.charge_strike = false;
            }
        }
        if (comp_slot == SLOT_MOVEMENT && c.movement_component) {
            c.movement_active = on;
            c.targeting.movement_component_active = on;
            ws.grid_views[slot].movement_active = on;
            ws.move_views[slot].movement_active = on;
        }
    }

    void set_entity_state(int16_t slot, int32_t new_state) noexcept {
        CharacterSlot& c = st->characters[slot];
        int32_t old_state = c.state;
        if (old_state == new_state) return;
        if (c.deploy_countdown >= 1 && !interrupts_deployment(new_state)) return;

        if (old_state == GridEntityState::DASHING && !c.is_tower) {
            const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
            if (u.dash_count >= 1 && try_chain_dash(slot, new_state)) {
                return;
            }
        }

        // Exit old state
        switch (old_state) {
            case GridEntityState::ATTACKING: {
                if (c.is_active(SLOT_TARGETING)) {
                    c.targeting.target_lost_timer_ms = 0;
                }
                if (!c.is_tower) {
                    const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
                    if (u.buff_when_not_attacking_id != INVALID_ROW_INDEX) {
                        c.not_attacking_ms = u.buff_when_not_attacking_time_ms;
                    }
                }
                break;
            }
            case GridEntityState::DEPLOYING:
            case GridEntityState::SPAWN_PATHFIND:
            case GridEntityState::INGAME_PATHFIND: {
                if (new_state != GridEntityState::CLONE_SETUP) {
                    c.deploy_countdown = 0;
                }
                break;
            }
            case GridEntityState::CASTING: {
                if (!c.is_tower) {
                    const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
                    if (u.ability_id != INVALID_ROW_INDEX && c.timers.ability_warning_countdown >= 1 && !c.is_clone) {
                        c.pending_flags |= eng.entity_flags_.ability_cooldown_paused;
                        c.timers.ability_ready = true;
                    }
                    if (c.movement_component) reset_charge(slot);
                }
                break;
            }
            case GridEntityState::DASHING: {
                if (!c.is_tower) {
                    const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
                    if (u.dash_count >= 1) dash_reset(slot);
                }
                break;
            }
            case GridEntityState::FOLLOWING_REMOVED:
            case GridEntityState::FOLLOWING_REMOVED_BUILDING: {
                bool targeting_was_on = c.is_active(SLOT_TARGETING);
                switch_component(slot, SLOT_MOVEMENT, true);
                switch_component(slot, SLOT_TARGETING, true);
                if (c.movement_component) {
                    reset_route(slot);
                    c.movement.explicit_x = -1;
                    c.movement.explicit_y = -1;
                    c.movement.move_time_ms = 0;
                    c.movement.move_time_ms_copy = 0;
                    reset_charge(slot);
                    c.movement.stop_pushback();
                    if (targeting_was_on) {
                        drop_reference_out_of_range(slot);
                    }
                }
                if (new_state != GridEntityState::CLONE_SETUP) {
                    stand_or_relocate(slot);
                }
                break;
            }
            case GridEntityState::CLONE_SETUP: {
                if (c.movement_component) {
                    reset_route(slot);
                    c.movement.explicit_x = -1;
                    c.movement.explicit_y = -1;
                }
                break;
            }
            default: break;
        }

        // Store new state
        c.state = new_state;
        sync_slot_to_views(slot);

        // Enter new state
        bool cast_went_back = false;
        switch (new_state) {
            case GridEntityState::STANDING:
                reset_route(slot);
                break;
            case GridEntityState::ATTACKING:
                if (old_state == GridEntityState::COMPONENTS_DISABLED) {
                    switch_component(slot, SLOT_MOVEMENT, true);
                }
                reset_route(slot);
                break;
            case GridEntityState::FOLLOWING_REMOVED:
            case GridEntityState::FOLLOWING_REMOVED_BUILDING:
                if (c.is_active(SLOT_TARGETING)) {
                    drop_reference_out_of_range(slot);
                }
                switch_component(slot, SLOT_MOVEMENT, false);
                switch_component(slot, SLOT_TARGETING, false);
                break;
            case GridEntityState::COMPONENTS_DISABLED:
                switch_component(slot, SLOT_MOVEMENT, false);
                switch_component(slot, SLOT_TARGETING, false);
                break;
            case GridEntityState::CLONE_SETUP:
                if (c.movement_component) {
                    switch_component(slot, SLOT_MOVEMENT, true);
                }
                reset_route(slot);
                break;
            case GridEntityState::CASTING: {
                const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
                if (u.ability_id != INVALID_ROW_INDEX) {
                    const AbilityRow& ab = eng.tables_->abilities[static_cast<size_t>(u.ability_id)];
                    c.pending_flags |= eng.entity_flags_.casting_ability;
                    // Emit on actual entry, including a zero-duration cast.
                    // A postponed request is invisible until this transition.
                    if (events && ab.champion && !c.is_clone) {
                        events->cast(c.side & 1, c.id, c.deploy_index, c.unit_id, c.x, c.y);
                    }
                    int32_t cast_t = fixed::div(ab.cast_time_ms, TICK_MS);
                    int32_t trig_t = fixed::div(ab.trigger_delay_ms, TICK_MS);
                    c.timers.ability_countdown = cast_t;
                    c.timers.ability_warning_countdown = trig_t;
                    reset_route(slot);
                    cast_orient(slot);
                    if ((cast_t | trig_t) == 0) {
                        ability_fired(slot);
                        if (c.timers.ability_countdown <= 0 && c.state == GridEntityState::CASTING) {
                            if (old_state == GridEntityState::MOVING) {
                                c.state = GridEntityState::MOVING;
                                sync_slot_to_views(slot);
                            } else {
                                set_entity_state(slot, old_state);
                            }
                            cast_went_back = true;
                        }
                    }
                }
                break;
            }
            case GridEntityState::MOVING:
                if (old_state == GridEntityState::COMPONENTS_DISABLED) {
                    switch_component(slot, SLOT_MOVEMENT, true);
                }
                prepare_route_for(slot);
                break;
            case GridEntityState::DASHING: {
                c.pending_flags |= eng.entity_flags_.dashing;
                if (c.movement_component) {
                    reset_charge(slot);
                    const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
                    if (u.dash_constant_time_ms >= 1) {
                        c.movement.dash_time_ms = u.dash_constant_time_ms;
                    }
                    c.block_countdown_ms = 0;
                }
                break;
            }
            case GridEntityState::ABILITY_FOLLOW_UP: {
                const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
                if (u.ability_id != INVALID_ROW_INDEX) {
                    const AbilityRow& ab = eng.tables_->abilities[static_cast<size_t>(u.ability_id)];
                    c.timers.ability_countdown = fixed::div(ab.ability_state_duration_ms, TICK_MS);
                }
                break;
            }
            case GridEntityState::SPAWN_PATHFIND:
            case GridEntityState::INGAME_PATHFIND:
                c.pending_damage_amount = 0;
                ws.grid_views[slot].pending_damage_amount = 0;
                ws.combat_views[slot].pending_damage_amount = 0;
                ws.move_views[slot].pending_damage_amount = 0;
                drop_projectiles_aimed_at(c.id);
                if (c.movement_component && c.movement_active) {
                    c.movement.stop_pushback();
                }
                break;
            case GridEntityState::DEPLOYING: {
                if (c.movement_component) {
                    switch_component(slot, SLOT_MOVEMENT, true);
                }
                const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
                if (u.deploy_time_ms >= 0) {
                    if (u.deploy_time_ms > c.deploy_countdown) {
                        c.deploy_countdown = u.deploy_time_ms;
                    }
                }
                entered_deploying(slot);
                break;
            }
            default: break;
        }

        sync_slot_to_views(slot);
        if (cast_went_back) return;

        // Combat gate at end of state change (CharacterEntity.java:743, 748 @ c82e2d0f)
        // Always passes isActive(TARGETING_SLOT) without !deploying/!waiting so entering DEPLOYING
        // (e.g. from INGAME_PATHFIND or deployAfterRegistration) runs the on->off transition and drops target.
        if (!c.is_tower) {
            run_combat_gate(slot, c.is_active(SLOT_TARGETING));
        }
    }

    void drop_reference_out_of_range(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        bind_targeting_references(slot);
        TargetView* ref = c.targeting.reference;
        if (ref != nullptr && !RangeTest::reference_in_range(c.targeting, *ref, 0)) {
            c.targeting.reference = nullptr;
            c.targeting.kept_by_pending_damage_check = false;
            c.reference_id = INVALID_ENTITY_ID;
        }
    }

    void stand_or_relocate(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        if (CellTests::cell_blocked(st->grid, c.x, c.y) == 0) return;
        int32_t ref_y = -1;
        if (c.follow_target_id != INVALID_ENTITY_ID) {
            int16_t ps = find_proj_slot_live_or_pending(c.follow_target_id);
            if (ps >= 0) {
                const ProjectileState& p = st->projectiles[ps].state;
                if (p.side != SpatialIndex::NEUTRAL_SIDE && p.owner_id != INVALID_ENTITY_ID) {
                    int16_t os = find_char_slot_live_or_pending(p.owner_id);
                    if (os >= 0) ref_y = st->characters[os].y;
                }
            }
        }
        int32_t packed = Relocation::relocate(st->grid, c.x, c.y, ref_y);
        c.x = Relocation::unpack_x(packed);
        c.y = Relocation::unpack_y(packed);
        sync_slot_to_views(slot);
    }

    void run_combat_gate(int16_t slot, bool targeting_on_now) noexcept {
        CharacterSlot& c = st->characters[slot];
        sync_combat_view_dynamic(slot);
        bind_targeting_references(slot);
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        int32_t hs = buff_hit_speed(c, CombatGate::HIT_SPEED_STEP_MS);
        bool keep_target = (!c.is_tower && u.ability_id != INVALID_ROW_INDEX
                            && eng.tables_->abilities[static_cast<size_t>(u.ability_id)].keep_current_target != 0);
        AcceptsSlotCtx cb_ctx{this, slot};
        auto route_prep_fn = [](void* ctx) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            a->self->pull_from_combat(a->slot);
            a->self->prepare_route_for(a->slot);
        };
        auto resume_fn = [](void* ctx) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            if (!a->self->st->characters[a->slot].is_tower) {
                a->self->resume_character(a->slot);
            }
        };
        bool should_be_on = CombatGate::targeting_on(
            ws.combat_views[slot],
            c.targeting,
            targeting_on_now,
            c.alive,
            hs,
            c.has_hit_points,
            c.is_tower ? nullptr : +route_prep_fn,
            &cb_ctx,
            +resume_fn,
            &cb_ctx,
            keep_target);
        pull_from_combat(slot);
        if (c.is_tower) {
            c.set_active(SLOT_TARGETING, should_be_on);
            c.targeting.targeting_component_active = should_be_on;
        } else {
            switch_component(slot, SLOT_TARGETING, should_be_on);
        }
        if (!should_be_on) {
            // Exact port of WorldEntity.java:1385-1392: every gate off raises COMBAT_DISABLED
            c.pending_flags |= eng.entity_flags_.combat_disabled;
            sync_slot_to_views(slot);
        }
    }

    void state_tail_gate(int16_t slot) noexcept {
        const CharacterSlot& c = st->characters[slot];
        bool dep = (c.state == GridEntityState::DEPLOYING);
        bool wait = (c.state == GridEntityState::WAITING_TO_DEPLOY);
        run_combat_gate(slot, c.is_active(SLOT_TARGETING) && !dep && !wait);
    }

    // ------------------------------------------------------------------------
    // Movement Queries & Chain Wiring (Zero-Allocation!)
    // Ported from crforge core/src/main/java/org/crforge/core/pathfinding/GridMovementQueries.java @ c82e2d0f
    // ------------------------------------------------------------------------
    struct MoveQueryCtx {
        BattleStepContext* self;
        int16_t slot;
        bool targeting_on;
        bool has_reference;
        move::ReferencePoint ref_point;
        int32_t speed_percents[BW_MAX_BUFFS];
        int32_t speed_percent_count;
        int32_t follower_step;
        int32_t charge_range_mod;
        int32_t last_speed_budget;
        SpatialResult* active_spatial_result;
    };

    struct RouteCacheEntry {
        uint64_t ov_h1 = 0;
        uint64_t ov_h2 = 0;
        uint64_t qkey1 = 0;
        uint32_t qkey2 = 0;
        int16_t count = -1;
        int16_t pad = 0;
        int16_t nodes[move::MAX_ROUTE_NODES] = {};
    };
    static constexpr int32_t ROUTE_CACHE_SETS = 512;
    static constexpr int32_t ROUTE_CACHE_MASK = ROUTE_CACHE_SETS - 1;
    RouteCacheEntry route_cache_[ROUTE_CACHE_SETS][2]{};
    uint8_t route_cache_repl_[ROUTE_CACHE_SETS]{};

    static void mq_search(void* ctx, int32_t sc, int32_t sr, int32_t gc, int32_t gr, int32_t adjust, move::MoveRoute& out) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        const CharacterSlot& c = q->self->st->characters[q->slot];
        const UnitRow& u = q->self->eng.tables_->units[static_cast<size_t>(c.unit_id)];
        const bool hovers = ((c.flags & (q->self->eng.entity_flags_.force_is_air | q->self->eng.entity_flags_.force_is_ground)) == 0)
                      && (u.hovering != 0);
        const bool jump_en = (u.jump_enabled != 0);
        const CellGrid& grid = q->self->st->grid;
        const bool pf_state = CellCostField::is_pathfinding_state(c.state);
        const bool use_overlay = (grid.active != 0) && !pf_state;

        // 100% bit-exact A* route cache (zero bytes in BattleState; lives in BattleStepContext!)
        const bool can_cache = (static_cast<uint32_t>(sc + 128) < 256u)
                            && (static_cast<uint32_t>(sr + 128) < 256u)
                            && (static_cast<uint32_t>(gc + 128) < 256u)
                            && (static_cast<uint32_t>(gr + 128) < 256u);
        if (can_cache) {
            uint64_t h1 = 0xcbf29ce484222325ULL;
            uint64_t h2 = 0x9e3779b97f4a7c15ULL;
            const uint32_t ov_cnt = use_overlay ? static_cast<uint32_t>(grid.footprint_count) : 0u;
            if (use_overlay) {
                uint64_t meta = (static_cast<uint64_t>(static_cast<uint32_t>(grid.building_cost)) << 32)
                              | (static_cast<uint64_t>(grid.width) << 16)
                              | static_cast<uint64_t>(grid.height);
                h1 = (h1 ^ meta) * 0x100000001b3ULL;
                h2 = (h2 ^ (meta + 0x517cc1b727220a95ULL)) * 0xbf58476d1ce4e5b9ULL;
                for (int32_t i = 0; i < grid.footprint_count; ++i) {
                    const uint64_t fp = static_cast<uint64_t>(static_cast<uint32_t>(grid.footprints[i]));
                    h1 = (h1 ^ fp) * 0x100000001b3ULL;
                    h2 = (h2 ^ (fp + static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL)) * 0xbf58476d1ce4e5b9ULL;
                }
            }
            const uint64_t qkey1 = (static_cast<uint64_t>(static_cast<uint16_t>(sc)) << 48)
                                 | (static_cast<uint64_t>(static_cast<uint16_t>(sr)) << 32)
                                 | (static_cast<uint64_t>(static_cast<uint16_t>(gc)) << 16)
                                 |  static_cast<uint64_t>(static_cast<uint16_t>(gr));
            const uint32_t qkey2 = (pf_state ? 1u : 0u)
                                 | (hovers ? 2u : 0u)
                                 | (jump_en ? 4u : 0u)
                                 | ((adjust & 1) ? 8u : 0u)
                                 | (use_overlay ? 16u : 0u)
                                 | (static_cast<uint32_t>(c.lane & 0xF) << 5)
                                 | (ov_cnt << 9);
            uint64_t idx_hash = (h1 ^ qkey1 ^ (static_cast<uint64_t>(qkey2) * 0x9e3779b97f4a7c15ULL));
            idx_hash ^= (idx_hash >> 33);
            idx_hash *= 0xff51afd7ed558ccdULL;
            idx_hash ^= (idx_hash >> 33);
            const uint32_t set_idx = static_cast<uint32_t>(idx_hash & ROUTE_CACHE_MASK);
            RouteCacheEntry* set = q->self->route_cache_[set_idx];
            for (int32_t w = 0; w < 2; ++w) {
                RouteCacheEntry& ent = set[w];
                if (ent.count >= 0 && ent.ov_h1 == h1 && ent.ov_h2 == h2
                    && ent.qkey1 == qkey1 && ent.qkey2 == qkey2) {
                    out.count = ent.count;
                    if (ent.count > 0) {
                        std::memcpy(out.nodes, ent.nodes, sizeof(int16_t) * static_cast<size_t>(ent.count));
                    }
                    q->self->route_cache_repl_[set_idx] = static_cast<uint8_t>(w ^ 1);
                    return;
                }
            }
            GridSearchService::route_into(
                grid,
                q->self->eng.cell_costs_,
                c.state,
                c.lane,
                hovers,
                jump_en,
                sc, sr, gc, gr, adjust,
                q->self->ws.route_buffers,
                out.nodes,
                out.count,
                move::MAX_ROUTE_NODES);
            const uint8_t way = q->self->route_cache_repl_[set_idx] & 1u;
            q->self->route_cache_repl_[set_idx] = way ^ 1u;
            RouteCacheEntry& ent = set[way];
            ent.ov_h1 = h1;
            ent.ov_h2 = h2;
            ent.qkey1 = qkey1;
            ent.qkey2 = qkey2;
            ent.count = out.count;
            if (out.count > 0) {
                std::memcpy(ent.nodes, out.nodes, sizeof(int16_t) * static_cast<size_t>(out.count));
            }
            return;
        }
        GridSearchService::route_into(
            grid,
            q->self->eng.cell_costs_,
            c.state,
            c.lane,
            hovers,
            jump_en,
            sc, sr, gc, gr, adjust,
            q->self->ws.route_buffers,
            out.nodes,
            out.count,
            move::MAX_ROUTE_NODES);
    }

    static int32_t mq_endpoint(void* ctx, int32_t rc, int32_t rr, int32_t radius) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        if (!q->has_reference) return -1;
        const move::MoveEntity& e = q->self->ws.move_views[q->slot];
        return ReferenceEndpoint::select_endpoint(
            q->self->st->grid, e.x, e.y, q->ref_point.x, q->ref_point.y, rc, rr, radius, e.air);
    }

    static int32_t mq_relocate(void* ctx, int32_t x, int32_t y) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        return Relocation::relocate(q->self->st->grid, x, y, -1);
    }

    static int32_t mq_cell_test(void* ctx, int32_t wx, int32_t wy) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        return CellTests::cell_blocked(q->self->st->grid, wx, wy);
    }

    static move::SpeedInputs mq_build_speed_inputs(const MoveQueryCtx* q) noexcept {
        const CharacterSlot& c = q->self->st->characters[q->slot];
        const move::MoveEntity& e = q->self->ws.move_views[q->slot];
        move::SpeedInputs in{};
        in.flags = e.flags;
        in.flag_bits = e.flag_bits;
        in.state = e.state;
        in.has_targeting_component = q->targeting_on;
        in.dash_windup = c.targeting.dash_windup_ms;
        in.resume_delay_ms = c.targeting.resume_delay_ms;
        in.special_load_pending = c.targeting.special_load_pending ? 1 : 0;
        in.block_countdown_ms = e.block_countdown_ms;
        in.modifier_percents = q->speed_percents;
        in.modifier_count = q->speed_percent_count;
        in.has_movement_component = true;
        in.charge_progress = c.movement.charge_progress;
        return in;
    }

    static int32_t mq_speed_budget(void* ctx) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        const CharacterSlot& c = q->self->st->characters[q->slot];
        move::SpeedInputs in = mq_build_speed_inputs(q);
        q->last_speed_budget = move::SpeedBudget::speed_budget(
            in, q->self->eng.speed_configs_[static_cast<size_t>(c.unit_id)], move::SpeedGlobals::standard());
        return q->last_speed_budget;
    }

    static int32_t mq_facing_gate(void* ctx) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        return move::MovementGates::facing_gate(mq_build_speed_inputs(q));
    }

    static int32_t mq_avoidance_gate(void* ctx) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        return move::MovementGates::avoidance_gate(mq_build_speed_inputs(q));
    }

    static int32_t mq_push_gate(void* ctx) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        const CharacterSlot& c = q->self->st->characters[q->slot];
        return move::MovementGates::push_gate(
            mq_build_speed_inputs(q), q->self->eng.speed_configs_[static_cast<size_t>(c.unit_id)]);
    }

    static int32_t mq_route_request(void* ctx) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        int32_t s = q->self->ws.move_views[q->slot].state;
        return (s == GridEntityState::MOVING || s == GridEntityState::SPAWN_PATHFIND
                || s == GridEntityState::INGAME_PATHFIND) ? 1 : 0;
    }

    static int32_t mq_attack_range(void* ctx) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        return AttackRange::attack_range_with_radius(&q->self->st->characters[q->slot].targeting);
    }

    static int32_t mq_farther(void* ctx) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        if (!q->has_reference) return 0;
        return move::RouteBeyondReference::route_beyond_reference(
            q->self->st->characters[q->slot].movement,
            q->self->ws.move_views[q->slot],
            q->ref_point,
            q->self->st->grid.width);
    }

    static int32_t mq_owner_side(void* ctx) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        return q->self->ws.move_views[q->slot].side;
    }

    static int32_t mq_air(void* ctx) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        return q->self->ws.move_views[q->slot].air ? 1 : 0;
    }

    static int32_t mq_ground(void* ctx) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        return q->self->ws.move_views[q->slot].air ? 0 : 1;
    }

    static int32_t mq_ref_available(void* ctx) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        return q->has_reference ? 1 : 0;
    }

    static int32_t mq_grid_width(void* ctx) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        return q->self->st->grid.width;
    }

    static move::GridMoveEntity mq_entity_view(void* ctx) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        const CharacterSlot& c = q->self->st->characters[q->slot];
        return move::GridMoveEntity::of(
            q->self->ws.move_views[q->slot], q->self->eng.movement_configs_[static_cast<size_t>(c.unit_id)]);
    }

    static int32_t mq_hovering(void* ctx) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        const CharacterSlot& c = q->self->st->characters[q->slot];
        const UnitRow& u = q->self->eng.tables_->units[static_cast<size_t>(c.unit_id)];
        uint64_t forced = q->self->eng.entity_flags_.force_is_air | q->self->eng.entity_flags_.force_is_ground;
        return ((c.flags & forced) == 0 && u.hovering != 0) ? 1 : 0;
    }

    static bool mq_has_modifier(void* /*ctx*/) noexcept { return true; }

    static bool mq_targeting_lookup(void* ctx) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        return q->self->st->characters[q->slot].targeting.targeting_component_active;
    }

    static void mq_set_charge_strike(void* ctx, bool set) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        q->self->st->characters[q->slot].targeting.charge_strike = set;
    }

    static Vec2i mq_special_waypoint(void* ctx) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        const move::MoveEntity& e = q->self->ws.move_views[q->slot];
        Vec2i toward{wrap_sub(e.x, q->ref_point.x), wrap_sub(e.y, q->ref_point.y)};
        if (fixed::guarded_distance(toward.x, toward.y) == 0) {
            toward.y = 1;
        }
        fixed::normalize(toward, mq_attack_range(ctx));
        return Vec2i{wrap_add(q->ref_point.x, toward.x), wrap_add(q->ref_point.y, toward.y)};
    }

    static int32_t mq_charge_range_mod(void* ctx) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        return q->charge_range_mod;
    }

    static int32_t mq_row_speed(void* ctx) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        const CharacterSlot& c = q->self->st->characters[q->slot];
        return q->self->eng.speed_configs_[static_cast<size_t>(c.unit_id)].speed;
    }

    static int32_t mq_speed_through_mod(void* ctx, int32_t base) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        return move::SpeedBudget::speed_modifier(q->speed_percents, q->speed_percent_count, base);
    }

    static int32_t mq_scaled_time_step(void* ctx) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        return q->follower_step;
    }

    static int32_t mq_ref_in_range(void* ctx) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        CharacterSlot& c = q->self->st->characters[q->slot];
        // Sync live substep position from MoveEntity into CharacterSlot & TargetView before testing range!
        const move::MoveEntity& mv = q->self->ws.move_views[q->slot];
        c.x = mv.x;
        c.y = mv.y;
        c.z = mv.z;
        q->self->ws.grid_views[q->slot].x = mv.x;
        q->self->ws.grid_views[q->slot].y = mv.y;
        q->self->ws.grid_views[q->slot].z = mv.z;
        q->self->ws.combat_views[q->slot].x = mv.x;
        q->self->ws.combat_views[q->slot].y = mv.y;
        q->self->ws.combat_views[q->slot].z = mv.z;
        q->self->bind_targeting_references(q->slot);
        if (c.targeting.reference == nullptr) return 0;
        return RangeTest::reference_in_range(c.targeting, *c.targeting.reference, 0) ? 1 : 0;
    }

    static int32_t mq_neighbour_avoidance_blend(void* ctx, const move::MoveEntity& other) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        int16_t os = other.view_slot;
        if (os < 0 || os >= BW_MAX_CHARACTERS) return 0;
        const CharacterSlot& oc = q->self->st->characters[os];
        return (!oc.is_tower && oc.movement_component) ? oc.movement.avoidance_blend : 0;
    }

    static int32_t mq_neighbour_special_load(void* ctx, const move::MoveEntity& other) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        int16_t os = other.view_slot;
        if (os < 0 || os >= BW_MAX_CHARACTERS) return 0;
        const CharacterSlot& oc = q->self->st->characters[os];
        return (!oc.is_tower && oc.targeting.special_load_pending) ? 1 : 0;
    }

    static int32_t mq_neighbours_near(
        void* ctx, int32_t x, int32_t y, int32_t radius,
        const move::MoveEntity** out_entities, int32_t cap) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        int16_t slots[BW_MAX_CHARACTERS];
        const int32_t lim = cap < BW_MAX_CHARACTERS ? cap : BW_MAX_CHARACTERS;
        const int32_t n = q->self->ws.spatial_index.query_circle_slots(
            x, y, radius, false, false, slots, lim);
        const move::MoveEntity* const mvs = q->self->ws.move_views;
        for (int32_t i = 0; i < n; ++i) {
            out_entities[i] = &mvs[slots[i]];
        }
        return n;
    }

    static int32_t mq_other_objects_near(
        void* ctx, int32_t x, int32_t y, int32_t radius,
        Vec2i* out_points, int32_t cap) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        if (q->self->ws.deflection_index.count == 0) return 0;
        auto get_area = [](void* c, int32_t area_id) noexcept -> AreaEffectState* {
            auto* self = static_cast<BattleStepContext*>(c);
            int16_t s = self->find_area_slot_live_or_pending(area_id);
            return s >= 0 ? &self->st->areas[s].state : nullptr;
        };
        return q->self->ws.deflection_index.listed_deflector_points(
            *q->self->eng.tables_, +get_area, q->self, x, y, radius, out_points, cap);
    }

    static void mq_neighbours_release(void* ctx) noexcept {
        auto* q = static_cast<MoveQueryCtx*>(ctx);
        if (q->active_spatial_result != nullptr) {
            q->self->ws.spatial_index.release(q->active_spatial_result);
            q->active_spatial_result = nullptr;
        }
    }

    static const move::MovementQueryOps& move_query_ops() noexcept {
        static const move::MovementQueryOps ops = []() {
            move::MovementQueryOps o{};
            o.search_fn = &mq_search;
            o.endpoint_fn = &mq_endpoint;
            o.relocate_fn = &mq_relocate;
            o.cell_test_fn = &mq_cell_test;
            o.speed_budget_fn = &mq_speed_budget;
            o.facing_gate_fn = &mq_facing_gate;
            o.avoidance_gate_fn = &mq_avoidance_gate;
            o.push_gate_fn = &mq_push_gate;
            o.route_request_fn = &mq_route_request;
            o.attack_range_fn = &mq_attack_range;
            o.farther_fn = &mq_farther;
            o.owner_side_fn = &mq_owner_side;
            o.air_fn = &mq_air;
            o.ground_fn = &mq_ground;
            o.reference_available_fn = &mq_ref_available;
            o.grid_width_fn = &mq_grid_width;
            o.entity_view_fn = &mq_entity_view;
            o.hovering_fn = &mq_hovering;
            o.has_modifier_component_fn = &mq_has_modifier;
            o.targeting_lookup_fn = &mq_targeting_lookup;
            o.set_charge_strike_fn = &mq_set_charge_strike;
            o.special_waypoint_fn = &mq_special_waypoint;
            o.charge_range_from_modifiers_fn = &mq_charge_range_mod;
            o.row_speed_fn = &mq_row_speed;
            o.speed_through_modifiers_fn = &mq_speed_through_mod;
            o.scaled_time_step_fn = &mq_scaled_time_step;
            o.reference_in_range_fn = &mq_ref_in_range;
            o.neighbour_avoidance_blend_fn = &mq_neighbour_avoidance_blend;
            o.neighbour_special_load_pending_fn = &mq_neighbour_special_load;
            return o;
        }();
        return ops;
    }

    static int32_t grid_water_cb(const void* ctx, int32_t col, int32_t row) noexcept {
        auto* grid = static_cast<const CellGrid*>(ctx);
        return grid->water_unchecked(col, row);
    }

    move::GridView make_grid_view() const noexcept {
        move::GridView gv{};
        gv.width = st->grid.width;
        gv.height = st->grid.height;
        gv.water_fn = &grid_water_cb;
        gv.water_ctx = &st->grid;
        gv.current_overlay = st->grid.current();
        gv.previous_overlay = st->grid.previous();
        gv.overlay_len = st->grid.width * st->grid.height;
        gv.change_flags = st->grid.change_flags;
        return gv;
    }

    void init_move_query_ctx(int16_t slot, MoveQueryCtx& q) noexcept {
        CharacterSlot& c = st->characters[slot];
        sync_move_view_dynamic(slot);
        bind_targeting_references(slot);
        q.self = this;
        q.slot = slot;
        q.targeting_on = c.is_active(SLOT_TARGETING);
        TargetView* ref = q.targeting_on ? c.targeting.reference : nullptr;
        q.has_reference = (ref != nullptr);
        if (ref != nullptr) {
            q.ref_point = move::ReferencePoint{ref->x(), ref->y()};
        }
        q.speed_percent_count = buff_speed_percents(c, q.speed_percents);
        q.follower_step = q.speed_percent_count
            ? move::SpeedBudget::speed_modifier(q.speed_percents, q.speed_percent_count, FOLLOWER_STEP)
            : FOLLOWER_STEP;
        q.charge_range_mod = q.speed_percent_count ? buff_override_charge_range(c) : 0;
        q.last_speed_budget = 0;
        q.active_spatial_result = nullptr;
    }

    move::MovementRequests make_move_requests(AcceptsSlotCtx& rctx) noexcept {
        move::MovementRequests req{};
        req.ctx = &rctx;
        req.request_state_fn = [](void* ctx, int32_t new_state) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            a->self->pull_from_move(a->slot);
            a->self->set_entity_state(a->slot, new_state);
        };
        req.charge_completed_fn = [](void* ctx) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            const CharacterSlot& c = a->self->st->characters[a->slot];
            const UnitRow& u = a->self->eng.tables_->units[static_cast<size_t>(c.unit_id)];
            if (u.on_start_charging_action_id != INVALID_ROW_INDEX) {
                if (ActionHolder* ah = a->self->get_or_create_action_holder(c.id)) {
                    ah->schedule(a->self->action_env, u.on_start_charging_action_id, ACTION_OWN_DELAY, false, c.id);
                }
            }
        };
        req.dash_landed_fn = [](void* ctx) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            a->self->pull_from_move(a->slot);
            a->self->land_dash(a->slot);
        };
        return req;
    }

    void prepare_route_for(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        if (!c.movement_component || c.is_tower) return;
        MoveQueryCtx q{};
        init_move_query_ctx(slot, q);
        move::GridView gv = make_grid_view();
        AcceptsSlotCtx rctx{this, slot};

        move::MovementChain chain{};
        chain.component = &c.movement;
        chain.owner = &ws.move_views[slot];
        chain.grid = &gv;
        chain.config = &eng.movement_configs_[static_cast<size_t>(c.unit_id)];
        chain.globals = &eng.move_globals_;
        chain.reference = q.has_reference ? &q.ref_point : nullptr;
        chain.neighbours = move::NeighbourQuery{&q, &mq_neighbours_near, &mq_other_objects_near, &mq_neighbours_release};
        chain.queries = move::MovementQueries{&q, &move_query_ops()};
        chain.requests = make_move_requests(rctx);
        chain.markers = nullptr;
        chain.prepare_route();
        pull_from_move(slot);
    }

    // ------------------------------------------------------------------------
    // Pushback Queries & Helpers
    // ------------------------------------------------------------------------
    move::PushbackQueries make_pushback_queries(AcceptsSlotCtx& pctx) noexcept {
        move::PushbackQueries pq{};
        pq.ctx = &pctx;
        pq.ignores_pushback_fn = [](void* ctx) noexcept -> bool {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            const UnitRow& u = a->self->eng.tables_->units[static_cast<size_t>(a->self->st->characters[a->slot].unit_id)];
            return u.ignore_pushback != 0;
        };
        pq.buff_refuses_pushback_fn = [](void* ctx) noexcept -> bool {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            return a->self->buff_ignores_pushback(a->self->st->characters[a->slot]);
        };
        pq.hidden_fn = [](void* ctx) noexcept -> bool {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            return a->self->character_hidden(a->slot);
        };
        pq.dash_windup_ms_fn = [](void* ctx) noexcept -> int32_t {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            return a->self->st->characters[a->slot].targeting.dash_windup_ms;
        };
        pq.resume_dash_windup_fn = [](void* ctx) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            a->self->resume_character(a->slot);
        };
        pq.max_pushback_length_fn = [](void*) noexcept -> int32_t {
            return move::PushbackRequest::MAX_PUSHBACK_LENGTH;
        };
        return pq;
    }

    bool push_by_area(int16_t slot, int32_t x, int32_t y, int32_t distance, bool area_damage) noexcept {
        CharacterSlot& c = st->characters[slot];
        if (c.is_tower) return false;
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (!c.movement_component || u.ignore_pushback || buff_ignores_pushback(c) || !c.alive) {
            return false;
        }
        if (area_damage && (c.movement.pushback_in_flight != 0 || character_hidden(slot)
                            || c.state == GridEntityState::FOLLOWING_REMOVED_BUILDING)) {
            return false;
        }
        switch_component(slot, SLOT_MOVEMENT, true);
        sync_slot_to_views(slot);
        AcceptsSlotCtx pctx{this, slot};
        move::PushbackQueries pq = make_pushback_queries(pctx);
        move::PushbackRequest::request(c.movement, ws.move_views[slot], pq, x, y, distance, false, false, false, false, false);
        pull_from_move(slot);
        if (eng.cov != nullptr) {
            if (distance < 0) ++eng.cov->pull_applied;
            else if (distance > 0) ++eng.cov->knockback_applied;
        }
        return true;
    }

    void push_by_travelling_hit(int16_t slot, int32_t x, int32_t y, int32_t distance, bool lift_gates) noexcept {
        CharacterSlot& c = st->characters[slot];
        if (c.is_tower || !c.movement_component || !c.movement_active || c.state == GridEntityState::WAITING_TO_DEPLOY) {
            return;
        }
        sync_slot_to_views(slot);
        AcceptsSlotCtx pctx{this, slot};
        move::PushbackQueries pq = make_pushback_queries(pctx);
        move::PushbackRequest::request(c.movement, ws.move_views[slot], pq, x, y, distance, lift_gates, false, false, false, false);
        pull_from_move(slot);
    }

    void recoil_unit(int16_t slot, int32_t aim_x, int32_t aim_y) noexcept {
        CharacterSlot& c = st->characters[slot];
        if (c.is_tower || !c.movement_component) return;
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (u.attack_push_back < 1) return;
        sync_slot_to_views(slot);
        AcceptsSlotCtx pctx{this, slot};
        move::PushbackQueries pq = make_pushback_queries(pctx);
        move::PushbackRequest::request(c.movement, ws.move_views[slot], pq, aim_x, aim_y, u.attack_push_back, true, true, false, false, false);
        pull_from_move(slot);
    }

    // ------------------------------------------------------------------------
    // SelectionChain & Targeting Wiring (Zero-Allocation!)
    // Ported from crforge core/src/main/java/org/crforge/core/battle/unit/{WorldEntity,CharacterEntity,TowerEntity}.java @ c82e2d0f
    // ------------------------------------------------------------------------
    struct SpatialAdapterCtx {
        BattleStepContext* self;
        SpatialResult* active_res;
        int8_t skip_team;
    };
    SpatialAdapterCtx spatial_adapter_ctx_{this, nullptr, -2};

    static int32_t sa_target_candidates(void* ctx, int32_t x, int32_t y, int32_t radius, TargetView** out_buf, int32_t max_out) noexcept {
        auto* a = static_cast<SpatialAdapterCtx*>(ctx);
        int16_t slots[BW_MAX_CHARACTERS];
        const int32_t lim = max_out < BW_MAX_CHARACTERS ? max_out : BW_MAX_CHARACTERS;
        const int32_t n = a->self->ws.spatial_index.query_circle_slots(
            x, y, radius, false, true, slots, lim, a->skip_team);
        TargetView* const tvs = a->self->ws.target_views;
        for (int32_t i = 0; i < n; ++i) {
            out_buf[i] = &tvs[slots[i]];
        }
        return n;
    }

    static int32_t sa_multi_target_candidates(void* ctx, int32_t x, int32_t y, int32_t radius, TargetView** out_buf, int32_t max_out) noexcept {
        auto* a = static_cast<SpatialAdapterCtx*>(ctx);
        int16_t slots[BW_MAX_CHARACTERS];
        const int32_t lim = max_out < BW_MAX_CHARACTERS ? max_out : BW_MAX_CHARACTERS;
        const int32_t n = a->self->ws.spatial_index.query_circle_slots(
            x, y, radius, false, false, slots, lim, -2);
        TargetView* const tvs = a->self->ws.target_views;
        for (int32_t i = 0; i < n; ++i) {
            out_buf[i] = &tvs[slots[i]];
        }
        return n;
    }

    static int32_t sa_all_candidates(void* ctx, TargetView** out_buf, int32_t max_out) noexcept {
        auto* a = static_cast<SpatialAdapterCtx*>(ctx);
        int16_t slots[BW_MAX_CHARACTERS];
        const int32_t lim = max_out < BW_MAX_CHARACTERS ? max_out : BW_MAX_CHARACTERS;
        const int32_t n = a->self->ws.spatial_index.list_slots(true, slots, lim, a->skip_team);
        TargetView* const tvs = a->self->ws.target_views;
        for (int32_t i = 0; i < n; ++i) {
            out_buf[i] = &tvs[slots[i]];
        }
        return n;
    }

    static void sa_release(void* ctx) noexcept {
        auto* a = static_cast<SpatialAdapterCtx*>(ctx);
        if (a->active_res) {
            a->self->ws.spatial_index.release(a->active_res);
            a->active_res = nullptr;
        }
    }

    void init_static_selection_chains() noexcept {
        for (int16_t slot = 0; slot < BW_MAX_CHARACTERS; ++slot) {
            SelectionChain& sc = ws.selection_chains[slot];
            sc = SelectionChain{};
            sc.spatial = SpatialQueryAdapter{
                &spatial_adapter_ctx_,
                &sa_target_candidates,
                &sa_multi_target_candidates,
                &sa_all_candidates,
                nullptr
            };
            sc.arena_height_cells = eng.tile_map_.height;
            sc.validator_queries = val_queries;
            sc.default_selection_queries = DefaultSelectionQueries::standard_1v1();
            sc.default_selection_rules = DefaultTargetSelection::Rules::standard();
            sc.hooks_ctx = &accepts_ctxs_[slot];
            sc.state_setter_ctx = &accepts_ctxs_[slot];
            sc.state_setter_fn = [](void* ctx, CombatEntityView& /*e*/, int32_t new_state) noexcept {
                auto* a = static_cast<AcceptsSlotCtx*>(ctx);
                a->self->pull_from_combat(a->slot);
                a->self->set_entity_state(a->slot, new_state);
            };
            sc.outcome.route_preparer_ctx = &accepts_ctxs_[slot];
            sc.outcome.route_preparer = [](void* ctx) noexcept {
                auto* a = static_cast<AcceptsSlotCtx*>(ctx);
                a->self->pull_from_combat(a->slot);
                if (!a->self->st->characters[a->slot].is_tower) {
                    a->self->prepare_route_for(a->slot);
                }
            };
            sc.attack_timers_held_fn = [](void* ctx) noexcept -> bool {
                auto* a = static_cast<AcceptsSlotCtx*>(ctx);
                return a->self->st->match_ended;
            };
            sc.time_scaler_fn = [](void* ctx, int32_t base_ms) noexcept -> int32_t {
                auto* a = static_cast<AcceptsSlotCtx*>(ctx);
                return a->self->buff_hit_speed(a->self->st->characters[a->slot], base_ms);
            };
            sc.hit_sink_fn = [](void* ctx, TargetView* target, int32_t seq_idx, int32_t extra_targets, bool last) noexcept -> bool {
                auto* a = static_cast<AcceptsSlotCtx*>(ctx);
                return a->self->execute_hit_sink(a->slot, target, seq_idx, extra_targets, last);
            };
            sc.deprioritizing_buff_carrier_fn = [](void* ctx, const TargetView& candidate) noexcept -> bool {
                auto* a = static_cast<AcceptsSlotCtx*>(ctx);
                const CharacterSlot& owner = a->self->st->characters[a->slot];
                const UnitRow& u = a->self->eng.tables_->units[static_cast<size_t>(owner.unit_id)];
                if (u.ignore_targets_with_buff_id == INVALID_ROW_INDEX) return false;
                int16_t cs = a->self->find_char_slot_live_or_pending(candidate.id());
                return cs >= 0 && a->self->buff_carries_id(a->self->st->characters[cs], u.ignore_targets_with_buff_id);
            };
            sc.window_walk_fn = [](void* ctx, int32_t attack_timer_ms) noexcept -> int32_t {
                auto* a = static_cast<AcceptsSlotCtx*>(ctx);
                const UnitRow& u = a->self->eng.tables_->units[static_cast<size_t>(a->self->st->characters[a->slot].unit_id)];
                if (u.attack_sequence_mode != ATK_SEQ_HITTIME) return TargetingState::NO_SEQUENCE_STEP;
                const int32_t* order = a->self->eng.tables_->ints_ptr(u.attack_sequence_order);
                int32_t elapsed = 0;
                for (int32_t i = 0; i < u.attack_sequence_order.count; ++i) {
                    int32_t eid = order[i];
                    const AttackSequenceEntryRow& er =
                        a->self->eng.tables_->attack_sequence_entries[static_cast<size_t>(u.attack_sequence_entries.offset + eid)];
                    elapsed = wrap_add(elapsed, er.variable_damage_time);
                    if (attack_timer_ms < elapsed) return i;
                }
                return u.attack_sequence_order.count > 0 ? (u.attack_sequence_order.count - 1) : 0;
            };
            sc.stops_without_target_fn = [](void* ctx) noexcept -> bool {
                auto* a = static_cast<AcceptsSlotCtx*>(ctx);
                const CharacterSlot& oc = a->self->st->characters[a->slot];
                const UnitRow& ou = a->self->eng.tables_->units[static_cast<size_t>(oc.unit_id)];
                if (ou.self_as_aoe_center != 0 || oc.targeting.burst_progress_ms > 0) {
                    return false;
                }
                if (ou.projectile_id == INVALID_ROW_INDEX) {
                    return true;
                }
                const ProjectileRow& pr = a->self->eng.tables_->projectiles[static_cast<size_t>(ou.projectile_id)];
                return pr.homing != 0;
            };
            sc.on_starting_attack_fn = [](void* ctx) noexcept {
                auto* a = static_cast<AcceptsSlotCtx*>(ctx);
                CharacterSlot& oc = a->self->st->characters[a->slot];
                // Exact port of ReferenceSetter.java:63-83 @ c82e2d0f:
                // t.setReference(reference) is already visible when queries.onStartingAttack() runs,
                // so sync reference_id/previous_reference_id before scheduling OnStartingAttackAction
                // (prevents immediate ActionFilter expressions like target_in_range from reading or
                // rebinding the stale pre-store reference_id).
                oc.reference_id = oc.targeting.reference ? oc.targeting.reference->id() : INVALID_ENTITY_ID;
                oc.previous_reference_id = oc.targeting.previous_reference ? oc.targeting.previous_reference->id() : INVALID_ENTITY_ID;
                const UnitRow& u = a->self->eng.tables_->units[static_cast<size_t>(oc.unit_id)];
                if (u.on_starting_attack_action_id != INVALID_ROW_INDEX) {
                    if (ActionHolder* ah = a->self->get_or_create_action_holder(oc.id)) {
                        ah->schedule(a->self->action_env, u.on_starting_attack_action_id, ACTION_OWN_DELAY, false, oc.id);
                    }
                }
            };
            sc.turn_toward_fn = [](void* ctx, TargetView* ref) noexcept {
                auto* a = static_cast<AcceptsSlotCtx*>(ctx);
                if (!ref) return;
                CharacterSlot& oc = a->self->st->characters[a->slot];
                Vec2i v{wrap_sub(ref->x(), oc.x), wrap_sub(ref->y(), oc.y)};
                fixed::normalize(v, FACING_LENGTH);
                oc.dir_x = v.x;
                oc.dir_y = v.y;
                a->self->ws.grid_views[a->slot].dir_x = v.x;
                a->self->ws.grid_views[a->slot].dir_y = v.y;
                a->self->ws.move_views[a->slot].dir_x = v.x;
                a->self->ws.move_views[a->slot].dir_y = v.y;
            };
            sc.in_dash_range_fn = [](void* ctx, TargetView* ref) noexcept -> bool {
                auto* a = static_cast<AcceptsSlotCtx*>(ctx);
                if (!ref) return false;
                const CharacterSlot& oc = a->self->st->characters[a->slot];
                const UnitRow& u = a->self->eng.tables_->units[static_cast<size_t>(oc.unit_id)];
                // CharacterEntity.java:798: only rows with dashCooldown > 0 wire a dasher on Selection
                if (u.dash_cooldown <= 0) return false;
                for (int32_t bi = 0; bi < oc.buffs.count; ++bi) {
                    const BuffInstanceState& binst = oc.buffs.at(a->self->st->buff_pool, bi);
                    if (!binst.finished &&
                        a->self->eng.tables_->buffs[static_cast<size_t>(binst.buff_id)].attracts()) {
                        return false;
                    }
                }
                if (oc.targeting.dash_windup_ms > 0) {
                    return true;
                }
                int32_t sp_buf[BW_MAX_BUFFS];
                int32_t sp_n = a->self->buff_speed_percents(oc, sp_buf);
                if (move::SpeedBudget::speed_modifier(sp_buf, sp_n, u.speed) < 1) {
                    return false;
                }
                return RangeTest::range_test(
                    *ref, oc.x, oc.y, u.dash_max_range,
                    wrap_add(u.collision_radius, u.dash_min_range), false);
            };
            sc.start_dash_fn = [](void* ctx, int32_t x, int32_t y, int32_t radius) noexcept {
                auto* a = static_cast<AcceptsSlotCtx*>(ctx);
                a->self->start_dash_for(a->slot, x, y, radius);
            };
            tq_cache_[slot] = sc.as_targeting_queries();
            tq_cache_[slot].attack_timers_held_fn = nullptr;
            tq_scale_time_fn_ = tq_cache_[slot].scale_time_step_fn;
            tq_dash_range_fn_ = tq_cache_[slot].dash_range_reached_fn;
        }
    }

    TargetingQueries tq_cache_[BW_MAX_CHARACTERS]{};
    int32_t (*tq_scale_time_fn_)(void*, int32_t) = nullptr;
    bool (*tq_dash_range_fn_)(void*, TargetView*) = nullptr;

    void setup_selection_chain(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        SelectionChain& sc = ws.selection_chains[slot];
        sc.state = &c.targeting;
        sc.default_selection_queries.unit_side = c.side;
        sc.building_keeps_attacking = (eng.tables_->units[static_cast<size_t>(c.unit_id)].hitpoints != 0);

        int32_t enemy = (c.side & 1) ^ 1;
        // Fast O(1) lookup against cached pre_pass enemy towers; fallback to search if mutated
        sc.registered_tower_count = 0;
        if (c.registered_tower_count == ws.side_princess_count[enemy]) {
            bool exact = true;
            for (int32_t i = 0; i < c.registered_tower_count; ++i) {
                TargetView* tv = ws.side_princess_tv[enemy][i];
                if (tv != nullptr && tv->id() == c.registered_tower_ids[i]) {
                    sc.registered_towers[i] = tv;
                } else {
                    exact = false;
                    break;
                }
            }
            if (exact) {
                sc.registered_tower_count = c.registered_tower_count;
            } else {
                for (int32_t i = 0; i < c.registered_tower_count; ++i) {
                    int16_t ts = find_char_slot_live_or_pending(c.registered_tower_ids[i]);
                    if (ts >= 0) {
                        sc.registered_towers[sc.registered_tower_count++] = &ws.target_views[ts];
                    }
                }
            }
        } else {
            for (int32_t i = 0; i < c.registered_tower_count; ++i) {
                int16_t ts = find_char_slot_live_or_pending(c.registered_tower_ids[i]);
                if (ts >= 0) {
                    sc.registered_towers[sc.registered_tower_count++] = &ws.target_views[ts];
                }
            }
        }
        sc.seed = nullptr;
        if (c.seed_tower_id != INVALID_ENTITY_ID) {
            TargetView* ktv = ws.side_king_tv[enemy];
            if (ktv != nullptr && ktv->id() == c.seed_tower_id) {
                sc.seed = ktv;
            } else {
                int16_t ss = find_char_slot_live_or_pending(c.seed_tower_id);
                if (ss >= 0) sc.seed = &ws.target_views[ss];
            }
        }
    }

    void start_dash_for(int16_t slot, int32_t x, int32_t y, int32_t radius) noexcept {
        CharacterSlot& c = st->characters[slot];
        if ((c.flags & eng.entity_flags_.no_dash) != 0) return;
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (u.dash_count >= 1) {
            c.targeting.dash_chain_count++;
            if (c.targeting.reference) {
                c.targeting.add_hit_target_id(c.targeting.reference->id());
            }
            if ((c.targeting.dash_first_x | c.targeting.dash_first_y) == 0) {
                c.targeting.dash_first_x = wrap_sub(x, c.x);
                c.targeting.dash_first_y = wrap_sub(y, c.y);
            }
        }
        sync_slot_to_views(slot);
        AcceptsSlotCtx sctx{this, slot};
        move::StateSetter setter{&sctx, [](void* ctx, move::MoveEntity& /*e*/, int32_t ns) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            a->self->pull_from_move(a->slot);
            a->self->set_entity_state(a->slot, ns);
        }};
        move::DashStart::start(
            ws.move_views[slot],
            c.is_active(SLOT_MOVEMENT) ? &c.movement : nullptr,
            eng.movement_configs_[static_cast<size_t>(c.unit_id)],
            x, y, radius, 1, st->grid.width, st->grid.height, setter);
        pull_from_move(slot);
    }

    void dash_reset(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        c.targeting.dash_chain_count = 0;
        c.targeting.dash_first_x = 0;
        c.targeting.dash_first_y = 0;
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (u.dash_count >= 1) {
            c.targeting.hit_target_id_count = 0;
            setup_selection_chain(slot);
            SelectionQueries sq = ws.selection_chains[slot].as_selection_queries();
            ReferenceSetter::set_reference(c.targeting, nullptr, false, false, false, &sq, ws.selection_chains[slot].outcome);
            pull_from_combat(slot);
        }
    }

    bool try_chain_dash(int16_t slot, int32_t new_state) noexcept {
        CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (new_state != GridEntityState::MOVING) return false;
        int32_t count = c.targeting.dash_chain_count;
        bind_targeting_references(slot);
        TargetView* ref = c.targeting.reference;
        if (count < 1 || count >= u.dash_count) return false;
        int32_t radius = u.dash_secondary_range > 0 ? u.dash_secondary_range : u.dash_max_range;
        int32_t back_sq = wrap_mul(u.back_dash_radius, u.back_dash_radius);
        setup_selection_chain(slot);
        SelectionChain& sc = ws.selection_chains[slot];
        int16_t best_slot = -1;
        int32_t best_sq = INT32_MAX_VAL;
        int64_t reach_sq = static_cast<int64_t>(radius) * static_cast<int64_t>(radius);
        for (int32_t i = 0; i < st->holder.live_count; ++i) {
            const EntityRef& er = st->holder.live[i];
            if (er.kind != KIND_CHARACTER) continue;
            const CharacterSlot& other = st->characters[er.slot];
            int64_t dx = std::abs(static_cast<int64_t>(other.x) - c.x);
            int64_t dy = std::abs(static_cast<int64_t>(other.y) - c.y);
            if (dx > radius || dy > radius || dx * dx + dy * dy > reach_sq) continue;
            TargetView* otv = &ws.target_views[er.slot];
            if (otv == ref) continue;
            if (!sc.validate(otv, ReferenceValidator::MODE_TAKE)) continue;
            int32_t sq = fixed::squared_distance(c.x, c.y, other.x, other.y);
            if (sq > best_sq) continue;
            if (sq > back_sq && (c.targeting.dash_first_x | c.targeting.dash_first_y) != 0) {
                int32_t sign = (c.side & 1) == 0 ? 1 : -1;
                if (wrap_mul(sign, wrap_sub(other.y, c.y)) < 0) continue;
            }
            best_slot = er.slot;
            best_sq = sq;
        }
        if (best_slot < 0 || (ref != nullptr && ref->crown_tower())) return false;
        SelectionQueries sq = sc.as_selection_queries();
        ReferenceSetter::set_reference(c.targeting, &ws.target_views[best_slot], false, false, false, &sq, sc.outcome);
        pull_from_combat(slot);
        start_dash_for(slot, st->characters[best_slot].x, st->characters[best_slot].y, 0);
        return true;
    }

    void land_dash(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        const RarityTable& rt = eng.rarity_table(u.rarity_id);
        int32_t dmg = LevelScaling::scale(eng.scaling_globals_, u.dash_damage, c.packed_level, ScalingMode::CARD_DAMAGE, &rt);
        int32_t hit_id = ++st->hit_counter;
        // Exact port of CharacterEntity.java:3386 (landDash): damage = listenedDamage(damage, hitId)
        if (c.action_holder_idx >= 0) {
            dmg = actions_batch_b_listened_damage(
                st->action_holders[c.action_holder_idx], action_env, dmg, hit_id, false, INVALID_ENTITY_ID);
        }
        if (u.dash_radius >= 1) {
            AreaDamageSpec spec{};
            spec.x = c.x;
            spec.y = c.y;
            spec.radius = u.dash_radius;
            spec.damage = dmg;
            spec.tower_damage = dmg;
            spec.hit_id = hit_id;
            spec.own_side = false;
            spec.hits_air = (u.attacks_air != 0);
            spec.hits_ground = (!spec.hits_air) || (u.attacks_ground != 0);
            spec.push = u.dash_push_back;
            spec.push_x = c.x;
            spec.push_y = c.y;
            run_area_damage_for_char(slot, spec);
        } else {
            bind_targeting_references(slot);
            TargetView* ref = c.is_active(SLOT_TARGETING) ? c.targeting.reference : nullptr;
            if (ref != nullptr
                && ReferenceValidator::shared_validate(c.targeting, ref, false, u.target_only_buildings != 0, false, false, ValidatorQueries::standard_1v1())
                && RangeTest::reference_in_range(c.targeting, *ref, DASH_HIT_EXTENSION)) {
                queue_direct_hit(c.id, ref->id(), dmg, hit_id, c.dir_x, c.dir_y);
                c.targeting.clear_attack();
                c.targeting.load_timer_ms = u.load_time_ms;
            }
            if ((CellTests::cell_blocked(st->grid, c.x, c.y) & 1) != 0) {
                int32_t packed = Relocation::relocate(st->grid, c.x, c.y, -1);
                c.x = Relocation::unpack_x(packed);
                c.y = Relocation::unpack_y(packed);
                c.z = 0;
                sync_slot_to_views(slot);
            }
        }
        if (c.action_holder_idx >= 0) {
            st->action_holders[c.action_holder_idx].attack_ended(action_env);
        }
        if (u.dash_landing_time_ms < 1) {
            set_entity_state(slot, GridEntityState::MOVING);
        } else if (c.block_countdown_ms == 0) {
            c.block_countdown_ms = LANDING_HOLD_START_MS;
            sync_slot_to_views(slot);
        }
    }

    // ------------------------------------------------------------------------
    // HitSink & HitApplication Wiring
    // Ported from crforge core/src/main/java/org/crforge/core/battle/unit/WorldEntity.java @ c82e2d0f
    // ------------------------------------------------------------------------
    int32_t unit_attack_projectile(int16_t slot) const noexcept {
        const CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (u.attack_sequence_order.count >= 2) {
            int32_t idx = c.targeting.attack_sequence_index;
            if (idx >= 0 && idx < u.attack_sequence_order.count) {
                int32_t eid = eng.tables_->ints_ptr(u.attack_sequence_order)[idx];
                return eng.tables_->attack_sequence_entries[static_cast<size_t>(u.attack_sequence_entries.offset + eid)].projectile_id;
            }
        }
        return u.projectile_id;
    }

    int32_t unit_custom_first_projectile(int16_t slot) const noexcept {
        const CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (u.attack_sequence_order.count >= 2) {
            int32_t idx = c.targeting.attack_sequence_index;
            if (idx >= 0 && idx < u.attack_sequence_entries.count) {
                int32_t fp = eng.tables_->attack_sequence_entries[static_cast<size_t>(u.attack_sequence_entries.offset + idx)].custom_first_projectile_id;
                if (fp != INVALID_ROW_INDEX) return fp;
            }
        }
        return u.custom_first_projectile_id;
    }

    int32_t unit_projectile_start_radius(int16_t slot) const noexcept {
        const CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (u.attack_sequence_order.count >= 2) {
            int32_t idx = c.targeting.attack_sequence_index;
            if (idx >= 0 && idx < u.attack_sequence_order.count) {
                int32_t eid = eng.tables_->ints_ptr(u.attack_sequence_order)[idx];
                int32_t r = eng.tables_->attack_sequence_entries[static_cast<size_t>(u.attack_sequence_entries.offset + eid)].custom_projectile_start_radius;
                if (r != -1) return r;
            }
        }
        return u.projectile_start_radius;
    }

    int32_t unit_projectile_start_z(int16_t slot) const noexcept {
        const CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (u.attack_sequence_order.count >= 2) {
            int32_t idx = c.targeting.attack_sequence_index;
            if (idx >= 0 && idx < u.attack_sequence_order.count) {
                int32_t eid = eng.tables_->ints_ptr(u.attack_sequence_order)[idx];
                int32_t z = eng.tables_->attack_sequence_entries[static_cast<size_t>(u.attack_sequence_entries.offset + eid)].custom_projectile_start_z;
                if (z != -1) return z;
            }
        }
        return u.projectile_start_z;
    }

    int32_t unit_attack_damage(int16_t slot) const noexcept {
        const CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (u.attack_sequence_order.count < 2) return c.damage;
        int32_t idx = c.targeting.attack_sequence_index;
        if (idx < 0 || idx >= u.attack_sequence_order.count) return c.damage;
        int32_t eid = eng.tables_->ints_ptr(u.attack_sequence_order)[idx];
        const AttackSequenceEntryRow& er =
            eng.tables_->attack_sequence_entries[static_cast<size_t>(u.attack_sequence_entries.offset + eid)];
        if (er.damage == ATTACK_SEQ_ROW_DAMAGE) return c.damage;
        const RarityTable& rt = eng.rarity_table(u.rarity_id);
        struct PCtx { const GameTables* t; const ScalingGlobals* sg; int32_t pid; int32_t lvl; };
        PCtx pc{eng.tables_, &eng.scaling_globals_, er.projectile_id, c.packed_level};
        auto pfn = [](void* x) -> int32_t {
            auto* p = static_cast<PCtx*>(x);
            return ProjectileAmounts::damage(*p->sg, p->t->projectiles[static_cast<size_t>(p->pid)], p->lvl);
        };
        return LevelScaling::damage(
            eng.scaling_globals_, er.damage, c.packed_level, &rt, u.king != 0, u.summoner_tower != 0,
            er.projectile_id != INVALID_ROW_INDEX ? +pfn : nullptr,
            er.projectile_id != INVALID_ROW_INDEX ? &pc : nullptr);
    }

    int32_t unit_charged_damage(int16_t slot) const noexcept {
        const CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        int32_t base = u.damage_special;
        int32_t idx = c.targeting.attack_sequence_index;
        if (idx >= 0 && idx < u.attack_sequence_order.count && u.attack_sequence_entries.count > 0) {
            int32_t eid = eng.tables_->ints_ptr(u.attack_sequence_order)[idx];
            int32_t ov = eng.tables_->attack_sequence_entries[static_cast<size_t>(u.attack_sequence_entries.offset + eid)].damage_special_override;
            if (ov >= 0) base = ov;
        }
        const RarityTable& rt = eng.rarity_table(u.rarity_id);
        return LevelScaling::scale(eng.scaling_globals_, base, c.packed_level, ScalingMode::CARD_DAMAGE, &rt);
    }

    int32_t unit_attack_entry_action(int16_t slot) const noexcept {
        const CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (u.attack_sequence_entries.count == 0) return INVALID_ROW_INDEX;
        int32_t idx = c.targeting.attack_sequence_index;
        if (idx < 0 || idx >= u.attack_sequence_order.count) return INVALID_ROW_INDEX;
        int32_t eid = eng.tables_->ints_ptr(u.attack_sequence_order)[idx];
        return eng.tables_->attack_sequence_entries[static_cast<size_t>(u.attack_sequence_entries.offset + eid)].do_attack_action_id;
    }

    bool execute_hit_sink(int16_t slot, TargetView* target, int32_t sequence_index, int32_t extra_targets, bool last) noexcept {
        CharacterSlot& c = st->characters[slot];
        AcceptsSlotCtx hctx{this, slot};
        HitQueries hq{};
        hq.ctx = &hctx;
        hq.damage_fn = [](void* ctx) noexcept -> int32_t {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            return a->self->unit_attack_damage(a->slot);
        };
        hq.special_damage_fn = [](void* ctx) noexcept -> int32_t {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            return a->self->unit_attack_damage(a->slot);
        };
        hq.charge_progress_fn = [](void* ctx) noexcept -> int32_t {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            const CharacterSlot& oc = a->self->st->characters[a->slot];
            return (!oc.is_tower && oc.is_active(SLOT_MOVEMENT)) ? oc.movement.charge_progress : HitQueries::NO_CHARGE;
        };
        hq.charged_damage_fn = [](void* ctx) noexcept -> int32_t {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            return a->self->unit_charged_damage(a->slot);
        };
        hq.reset_charge_fn = [](void* ctx) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            a->self->reset_charge(a->slot);
        };
        hq.attack_forbidden_fn = [](void* ctx) noexcept -> bool {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            const CharacterSlot& oc = a->self->st->characters[a->slot];
            return (oc.flags & a->self->eng.entity_flags_.no_attack) != 0;
        };
        hq.next_hit_id_fn = [](void* ctx) noexcept -> int32_t {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            return ++a->self->st->hit_counter;
        };
        hq.deal_damage_fn = [](void* ctx, TargetView* tgt, int32_t dmg, int32_t hit_id, int32_t dx, int32_t dy) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            if (!tgt) return;
            const CharacterSlot& atk = a->self->st->characters[a->slot];
            a->self->queue_direct_hit(atk.id, tgt->id(), dmg, hit_id, dx, dy);
        };
        hq.launch_projectiles_fn = [](void* ctx, TargetingState& t, TargetView* tgt, int32_t seq_idx, bool special) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            const CharacterSlot& oc = a->self->st->characters[a->slot];
            LauncherAttackParams lp{};
            lp.launcher_id = oc.id;
            lp.unit_row_index = oc.unit_id;
            lp.attack_projectile_id = a->self->unit_attack_projectile(a->slot);
            lp.custom_first_projectile_id = a->self->unit_custom_first_projectile(a->slot);
            lp.projectile_start_radius = a->self->unit_projectile_start_radius(a->slot);
            lp.projectile_start_z = a->self->unit_projectile_start_z(a->slot);
            lp.launcher_dir_x = oc.dir_x;
            lp.launcher_dir_y = oc.dir_y;
            lp.sequence_index = seq_idx;
            lp.special = special;
            a->self->from_callback([&] { ProjectileLauncher::launch(lp, t, tgt ? tgt->id() : INVALID_ENTITY_ID, a->self->proj_ops); });
        };
        hq.projectile_overridden_fn = [](void* ctx) noexcept -> bool {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            return a->self->buff_override_projectile(a->self->st->characters[a->slot]) != INVALID_ROW_INDEX;
        };
        hq.entry_decides_projectile_fn = [](void* ctx) noexcept -> bool {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            const UnitRow& u = a->self->eng.tables_->units[static_cast<size_t>(a->self->st->characters[a->slot].unit_id)];
            return u.attack_sequence_order.count >= 2;
        };
        hq.entry_fires_fn = [](void* ctx) noexcept -> bool {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            return a->self->unit_attack_projectile(a->slot) != INVALID_ROW_INDEX;
        };
        hq.entry_action_fn = [](void* ctx) noexcept -> bool {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            return a->self->unit_attack_entry_action(a->slot) != INVALID_ROW_INDEX;
        };
        hq.run_entry_action_fn = [](void* ctx, TargetView* tgt) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            int32_t aid = a->self->unit_attack_entry_action(a->slot);
            if (aid != INVALID_ROW_INDEX) {
                const CharacterSlot& oc = a->self->st->characters[a->slot];
                if (ActionHolder* ah = a->self->get_or_create_action_holder(oc.id)) {
                    ah->schedule(a->self->action_env, aid, ACTION_OWN_DELAY, false, tgt ? tgt->id() : INVALID_ENTITY_ID);
                }
            }
        };
        hq.run_attack_action_fn = [](void* ctx, TargetView* tgt) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            if (!tgt) return;
            const CharacterSlot& oc = a->self->st->characters[a->slot];
            const UnitRow& u = a->self->eng.tables_->units[static_cast<size_t>(oc.unit_id)];
            int32_t aid = u.on_attack_action_id;
            int32_t idx = oc.targeting.attack_sequence_index;
            if (idx != TargetingState::NO_SEQUENCE_STEP && idx < u.attack_sequence_order.count && u.attack_sequence_entries.count > 0) {
                int32_t eid = a->self->eng.tables_->ints_ptr(u.attack_sequence_order)[idx];
                int32_t custom = a->self->eng.tables_->attack_sequence_entries[static_cast<size_t>(u.attack_sequence_entries.offset + eid)].custom_on_attack_action_id;
                if (custom != INVALID_ROW_INDEX) aid = custom;
            }
            if (aid != INVALID_ROW_INDEX) {
                if (ActionHolder* ah = a->self->get_or_create_action_holder(oc.id)) {
                    ah->schedule(a->self->action_env, aid, ACTION_OWN_DELAY, false, tgt->id());
                }
            }
        };
        hq.run_attack_self_action_fn = [](void* ctx) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            const CharacterSlot& oc = a->self->st->characters[a->slot];
            const UnitRow& u = a->self->eng.tables_->units[static_cast<size_t>(oc.unit_id)];
            if (u.on_attack_self_action_id != INVALID_ROW_INDEX) {
                if (ActionHolder* ah = a->self->get_or_create_action_holder(oc.id)) {
                    ah->schedule(a->self->action_env, u.on_attack_self_action_id, ACTION_OWN_DELAY, false, oc.id);
                }
            }
        };
        hq.run_additional_attack_action_fn = [](void* ctx, TargetView* tgt) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            if (!tgt) return;
            const CharacterSlot& oc = a->self->st->characters[a->slot];
            const UnitRow& u = a->self->eng.tables_->units[static_cast<size_t>(oc.unit_id)];
            int32_t idx = oc.targeting.attack_sequence_index;
            if (idx >= 0 && idx < u.attack_sequence_order.count && u.attack_sequence_entries.count > 0) {
                int32_t eid = a->self->eng.tables_->ints_ptr(u.attack_sequence_order)[idx];
                int32_t aid = a->self->eng.tables_->attack_sequence_entries[static_cast<size_t>(u.attack_sequence_entries.offset + eid)].additional_on_normal_attack_action_id;
                if (aid != INVALID_ROW_INDEX) {
                    if (ActionHolder* ah = a->self->get_or_create_action_holder(oc.id)) {
                        ah->schedule(a->self->action_env, aid, ACTION_OWN_DELAY, false, tgt->id());
                    }
                }
            }
        };
        hq.area_damage_fn = [](void* ctx, int32_t x, int32_t y, int32_t radius, int32_t dmg, int32_t tower_dmg, int32_t hit_id) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            const CharacterSlot& oc = a->self->st->characters[a->slot];
            const UnitRow& u = a->self->eng.tables_->units[static_cast<size_t>(oc.unit_id)];
            AreaDamageSpec spec{};
            spec.x = x;
            spec.y = y;
            spec.radius = radius;
            spec.damage = dmg;
            spec.tower_damage = tower_dmg;
            spec.hit_id = hit_id;
            spec.own_side = false;
            spec.hits_air = (u.attacks_air != 0);
            spec.hits_ground = (u.attacks_ground != 0);
            a->self->run_area_damage_for_char(a->slot, spec);
        };
        hq.step_pushback_fn = [](void* ctx, TargetView* tgt) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            if (!tgt) return;
            const CharacterSlot& oc = a->self->st->characters[a->slot];
            const UnitRow& u = a->self->eng.tables_->units[static_cast<size_t>(oc.unit_id)];
            if (u.attack_sequence_order.count < 2) return;
            int32_t idx = oc.targeting.attack_sequence_index;
            if (idx < 0 || idx >= u.attack_sequence_order.count) return;
            int32_t eid = a->self->eng.tables_->ints_ptr(u.attack_sequence_order)[idx];
            const AttackSequenceEntryRow& er =
                a->self->eng.tables_->attack_sequence_entries[static_cast<size_t>(u.attack_sequence_entries.offset + eid)];
            if (er.melee_pushback <= 0) return;
            int16_t ts = a->self->find_char_slot_live_or_pending(tgt->id());
            if (ts < 0 || a->self->st->characters[ts].is_tower || !a->self->st->characters[ts].movement_component) return;
            a->self->sync_slot_to_views(ts);
            AcceptsSlotCtx pctx{a->self, ts};
            move::PushbackQueries pq = a->self->make_pushback_queries(pctx);
            move::PushbackRequest::request(
                a->self->st->characters[ts].movement, a->self->ws.move_views[ts], pq,
                oc.x, oc.y, er.melee_pushback, er.melee_pushback_all != 0, false, false, false, false);
            a->self->pull_from_move(ts);
        };
        hq.owner_movement_on_fn = [](void* ctx) noexcept -> bool {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            const CharacterSlot& oc = a->self->st->characters[a->slot];
            return !oc.is_tower && oc.movement_component && oc.is_active(SLOT_MOVEMENT);
        };
        hq.attack_recoil_fn = [](void* ctx, int32_t x, int32_t y) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            a->self->recoil_unit(a->slot, x, y);
        };
        hq.direct_hit_dealt_fn = [](void* ctx) noexcept {
            // Exact port of WorldEntity.java:819-824 (areaEffectOnHit ONLY on direct melee hit!)
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            const CharacterSlot& oc = a->self->st->characters[a->slot];
            const UnitRow& u = a->self->eng.tables_->units[static_cast<size_t>(oc.unit_id)];
            if (u.area_effect_on_hit_id != INVALID_ROW_INDEX) {
                a->self->create_area_effect(
                    u.area_effect_on_hit_id, oc.x, oc.y, oc.side, oc.packed_level,
                    INVALID_ENTITY_ID, INVALID_ENTITY_ID, oc.cast_id);
            }
        };
        hq.attack_counted_fn = [](void* ctx) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            CharacterSlot& oc = a->self->st->characters[a->slot];
            // WorldEntity.java:811-816: attackCount is separate from hitCounter (BuffAfterHits)!
            ++oc.attack_count;
            oc.pending_flags |= a->self->eng.entity_flags_.attacking;
            a->self->ws.combat_views[a->slot].pending_flags = oc.pending_flags;
            const UnitRow& u = a->self->eng.tables_->units[static_cast<size_t>(oc.unit_id)];
            if (u.buff_when_not_attacking_id != INVALID_ROW_INDEX) {
                oc.not_attacking_ms = TICK_MS;
            }
        };
        hq.hit_ended_fn = [](void* ctx) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            a->self->on_hit_ended(a->slot);
        };
        hq.skips_end_of_discarded_hit_fn = [](void* ctx) noexcept -> bool {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            return a->self->eng.tables_->global_config.skip_kamikaze_on_discarded_hit != 0;
        };
        hq.hit_listeners_fn = [](void* ctx) noexcept -> bool {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            const CharacterSlot& oc = a->self->st->characters[a->slot];
            if (oc.action_holder_idx < 0) return false;
            const UnitRow& u = a->self->eng.tables_->units[static_cast<size_t>(oc.unit_id)];
            return actions_batch_b_has_hit_listeners(
                a->self->st->action_holders[oc.action_holder_idx], a->self->st->action_storage, u.king != 0);
        };
        hq.listened_damage_fn = [](void* ctx, int32_t dmg, int32_t hit_id, bool crown_tower) noexcept -> int32_t {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            const CharacterSlot& oc = a->self->st->characters[a->slot];
            if (oc.action_holder_idx < 0) return dmg;
            return actions_batch_b_listened_damage(
                a->self->st->action_holders[oc.action_holder_idx],
                a->self->action_env, dmg, hit_id, crown_tower, oc.reference_id);
        };
        hq.attack_ended_fn = [](void* ctx) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            const CharacterSlot& oc = a->self->st->characters[a->slot];
            if (oc.action_holder_idx >= 0) {
                a->self->st->action_holders[oc.action_holder_idx].attack_ended(a->self->action_env);
            }
        };

        (void)extra_targets;
        bool discarded = from_callback([&] { return HitApplication::apply(c.targeting, target, sequence_index, last, hq); });
        return discarded;
    }

    void on_hit_ended(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        if (c.is_tower) return;
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (!u.kamikaze) return;
        c.kamikaze_hit_ended = true;
        if (u.kamikaze_time_ms != 0) return;
        buff_delete_death_spawns(slot);
        if (!c.has_hit_points) return;
        queue_kamikaze_kill(slot);
    }

    void run_area_damage_for_char(int16_t slot, const AreaDamageSpec& spec) noexcept {
        CharacterSlot& c = st->characters[slot];
        AcceptsSlotCtx actx{this, slot};
        AreaDamageQueries adq{};
        adq.ctx = &actx;
        adq.untouchable_fn = [](void* ctx, const TargetView& victim) noexcept -> bool {
            // Exact port of WorldEntity.java:1147 & 1463-1465 (passedByAreaCollection)
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            int16_t vs = a->self->find_char_slot_live_or_pending(victim.id());
            return vs >= 0 && (a->self->character_hidden(vs) || a->self->character_untouchable(vs, true));
        };
        adq.damage_fn = [](void* ctx, TargetView& victim, int32_t dmg, int32_t hit_id) noexcept -> DamageResult {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            int32_t attacker_id = a->self->st->characters[a->slot].id;
            if (a->self->st->hit_queue.hit_count < BW_MAX_HIT_QUEUE) {
                QueuedHit& q = a->self->st->hit_queue.hits[a->self->st->hit_queue.hit_count++];
                q = QueuedHit{};
                q.kind = QueuedHitKind::AREA_CHAR;
                q.source_id = attacker_id;
                q.cause_id = attacker_id;
                q.target_id = victim.id();
                q.amount = dmg;
                q.damage_id = hit_id;
            }
            return DamageResult::nothing();
        };
        adq.push_fn = [](void* ctx, TargetView& victim, int32_t x, int32_t y, int32_t dist) noexcept -> bool {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            int16_t vs = a->self->find_char_slot_live_or_pending(victim.id());
            return vs >= 0 && a->self->push_by_area(vs, x, y, dist, true);
        };
        from_callback([&] { AreaDamage::damage(
            c.targeting, ws.present_target_ptrs, ws.present_count,
            spec, nullptr, val_queries, adq, nullptr); });
    }

    // ------------------------------------------------------------------------
    // Damage, HitQueue & EntityDeaths
    // Ported from crforge core/src/main/java/org/crforge/core/battle/unit/{HitQueue,EntityDeaths,WorldEntity}.java @ c82e2d0f
    // ------------------------------------------------------------------------
    void count_hit_on_attacker(int16_t attacker_slot, int16_t target_slot, bool buff_held) noexcept {
        CharacterSlot& atk = st->characters[attacker_slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(atk.unit_id)];
        int32_t old = atk.hit_counter;
        atk.hit_counter = wrap_add(old, 1);
        if (buff_held) {
            buff_remove_on_attack(attacker_slot);
            if (u.on_hit_target_action_id != INVALID_ROW_INDEX) {
                if (ActionHolder* ah = get_or_create_action_holder(atk.id)) {
                    ah->schedule(action_env, u.on_hit_target_action_id, ACTION_OWN_DELAY, false, st->characters[target_slot].id);
                }
            }
            if (u.buff_after_hits_counts.count > 0) {
                const int32_t* counts = eng.tables_->ints_ptr(u.buff_after_hits_counts);
                const int32_t* bids = eng.tables_->ids_ptr(u.buff_after_hits_ids);
                const int32_t* times = eng.tables_->ints_ptr(u.buff_after_hits_times_ms);
                int32_t chosen_buff = INVALID_ROW_INDEX;
                int32_t chosen_time = 0;
                for (int32_t i = 0; i < u.buff_after_hits_counts.count; ++i) {
                    if (counts[i] <= old) continue;
                    if (counts[i] > atk.hit_counter) break;
                    chosen_buff = bids[i];
                    chosen_time = times[i];
                    if (i == u.buff_after_hits_counts.count - 1) atk.hit_counter = 0;
                }
                if (chosen_buff != INVALID_ROW_INDEX) {
                    apply_buff(attacker_slot, chosen_buff, chosen_time, atk.packed_level, atk.id, atk.side, INVALID_ENTITY_ID);
                }
            }
        }
    }

    struct DmgCbCtx {
        BattleStepContext* self = nullptr;
        int16_t target_slot = -1;
        int16_t dealer_slot = -1;
        int32_t cause_id = INVALID_ENTITY_ID;
        bool buff_held = true;
        bool reflected = false;
        bool no_counter = false;
        int32_t exec_proj_id = INVALID_ENTITY_ID;
        int32_t exec_hit_id = 0;
    };

    DamageQueries build_damage_queries(
        int16_t target_slot,
        int32_t dealer_id,
        int32_t cause_id,
        bool passes_hidden,
        bool buff_held,
        bool reflected,
        DmgCbCtx& dctx,
        bool no_counter = false) noexcept {
        CharacterSlot& t = st->characters[target_slot];
        dctx.self = this;
        dctx.target_slot = target_slot;
        dctx.dealer_slot = find_char_slot_live_or_pending(dealer_id);
        dctx.cause_id = cause_id;
        dctx.buff_held = buff_held;
        dctx.reflected = reflected;
        dctx.no_counter = no_counter;

        DamageQueries dq = DamageQueries::standard();
        dq.ctx = &dctx;
        dq.damage_forbidden = ((t.flags & eng.entity_flags_.no_damage) != 0);
        dq.immune = false;
        dq.hidden = !passes_hidden && character_hidden(target_slot);
        // Exact port of WorldEntity.java:1299-1302 @ c82e2d0f:
        // passesHidden uses untouchableByTest(true), bypassing tunnelling!
        dq.untouchable = passes_hidden
            ? character_untouchable_by_test(target_slot, true)
            : character_untouchable(target_slot, true);
        dq.damage_held = st->hits_held;
        dq.battle_ended = st->match_ended;
        dq.target_has_buff_component = true;
        dq.crown_tower_target = t.crown_tower;
        dq.unkillable = ((t.flags & eng.entity_flags_.unkillable) != 0);
        dq.battle_tick = st->tick;

        if (dctx.dealer_slot >= 0) {
            const CharacterSlot& dealer = st->characters[dctx.dealer_slot];
            dq.attacker_has_buff_component = true;
            dq.attacker_damage_percent = buff_damage_percent(dealer);
            dq.attacker_crown_tower_percent = buff_crown_tower_damage_percent(dealer);
        }

        dq.modify_damage_fn = [](void* ctx, int32_t dmg) noexcept -> int32_t {
            auto* d = static_cast<DmgCbCtx*>(ctx);
            return d->self->buff_modify_incoming_damage(d->self->st->characters[d->target_slot], dmg);
        };
        dq.heard_fn = [](void* ctx, int32_t amount) noexcept -> int32_t {
            auto* d = static_cast<DmgCbCtx*>(ctx);
            const CharacterSlot& tc = d->self->st->characters[d->target_slot];
            if (tc.action_holder_idx < 0) return amount;
            DamageHeard dh{};
            dh.amount = amount;
            dh.source_entity_id = d->cause_id;
            dh.reflected = d->reflected;
            dh.no_counter = d->no_counter;
            d->self->st->action_holders[tc.action_holder_idx].damage_heard(d->self->action_env, dh);
            return dh.amount;
        };
        dq.hit_counted_fn = [](void* ctx) noexcept {
            auto* d = static_cast<DmgCbCtx*>(ctx);
            if (d->dealer_slot >= 0) {
                d->self->count_hit_on_attacker(d->dealer_slot, d->target_slot, d->buff_held);
            }
        };
        dq.hit_points_taken_fn = [](void* ctx, int32_t /*amount*/) noexcept {
            auto* d = static_cast<DmgCbCtx*>(ctx);
            const CharacterSlot& tc = d->self->st->characters[d->target_slot];
            const UnitRow& u = d->self->eng.tables_->units[static_cast<size_t>(tc.unit_id)];
            if (u.on_damage_taken_action_id != INVALID_ROW_INDEX) {
                if (ActionHolder* ah = d->self->get_or_create_action_holder(tc.id)) {
                    int32_t instig = u.on_damage_taken_action_instigator_as_self ? tc.id : d->cause_id;
                    ah->schedule(d->self->action_env, u.on_damage_taken_action_id, ACTION_OWN_DELAY, false, instig);
                }
            }
        };
        return dq;
    }

    void check_shield_lost(int16_t target_slot, int32_t shield_before, int32_t cause_id) noexcept {
        CharacterSlot& t = st->characters[target_slot];
        if (eng.cov != nullptr && shield_before > 0 && t.hp.shield < shield_before) {
            ++eng.cov->shield_absorbed;
        }
        if (shield_before >= 1 && t.hp.shield == 0) {
            // Exact port of BattleWorld.java:2411-2422 (shieldBroken):
            // reset attack of every character with an attackSequence mode attacking the broken-shield entity!
            for (int32_t i = 0; i < st->holder.live_count; ++i) {
                if (st->holder.live[i].kind != KIND_CHARACTER) continue;
                CharacterSlot& ch = st->characters[st->holder.live[i].slot];
                if (!ch.is_tower
                    && eng.tables_->units[static_cast<size_t>(ch.unit_id)].attack_sequence_mode != 0
                    && ch.is_active(SLOT_TARGETING)
                    && ch.reference_id == t.id
                    && ch.state == GridEntityState::ATTACKING) {
                    ch.targeting.clear_attack();
                }
            }
            const UnitRow& u = eng.tables_->units[static_cast<size_t>(t.unit_id)];
            if (u.shield_lost_action_id != INVALID_ROW_INDEX) {
                if (ActionHolder* ah = get_or_create_action_holder(t.id)) {
                    ah->schedule(action_env, u.shield_lost_action_id, ACTION_OWN_DELAY, false, cause_id);
                }
            }
        }
    }

    bool reflect_once(CharacterSlot& t, int32_t attack_count, int32_t keyed_id) noexcept {
        int64_t key = static_cast<int64_t>(
            (static_cast<uint64_t>(static_cast<uint32_t>(attack_count)) << 32)
            | static_cast<uint32_t>(keyed_id));
        for (int32_t i = 0; i < st->reflect_key_count; ++i) {
            if (st->reflect_keys[i].reflector_id == t.id && st->reflect_keys[i].key == key) return false;
        }
        if (st->reflect_key_count < BW_MAX_REFLECT_KEYS) {
            st->reflect_keys[st->reflect_key_count++] = ReflectKeyEntry{t.id, 0, key};
        }
        return true;
    }

    // Ported from HitQueue.java:668-815 (ElectroGiant reflected attack)
    void try_reflect_hit(
        int16_t target_slot,
        int32_t attacker_id,
        int32_t hp_before,
        const DamageResult& res,
        int32_t dir_x,
        int32_t dir_y) noexcept {
        if (!res.landed || hp_before < 1 || attacker_id == INVALID_ENTITY_ID) return;
        CharacterSlot& t = st->characters[target_slot];
        const UnitRow& row = eng.tables_->units[static_cast<size_t>(t.unit_id)];
        if (row.reflected_attack_buff_id == INVALID_ROW_INDEX) return;
        int32_t hs = buff_hit_speed(t, 100);
        if (hs < 1) return;

        int16_t source_slot = -1;
        if (attacker_id / IDS_PER_KIND == KIND_CHARACTER) {
            source_slot = find_char_slot_live_or_pending(attacker_id);
        } else if (attacker_id / IDS_PER_KIND == KIND_PROJECTILE) {
            int16_t ps = find_proj_slot_live_or_pending(attacker_id);
            if (ps >= 0) {
                const ProjectileState& p = st->projectiles[ps].state;
                const ProjectileRow& pr = eng.tables_->projectiles[static_cast<size_t>(p.row_index)];
                if (pr.ignore_reflected_attack != 0) return;
                int32_t root = (p.root_id != INVALID_ENTITY_ID) ? p.root_id : p.owner_id;
                source_slot = find_char_slot_live_or_pending(root);
            }
        }
        if (source_slot < 0) return;

        int16_t struck_slot = source_slot;
        const CharacterSlot& src = st->characters[source_slot];
        if (!src.is_tower && src.parent_id != INVALID_ENTITY_ID) {
            int16_t parent_s = find_char_slot_live_or_pending(src.parent_id);
            if (parent_s >= 0) struck_slot = parent_s;
        }
        CharacterSlot& struck = st->characters[struck_slot];
        if (character_untouchable(struck_slot, true)) return;
        if ((struck.side & 1) == (t.side & 1)) return;

        const UnitRow& srow = eng.tables_->units[static_cast<size_t>(struck.unit_id)];
        int32_t dx = wrap_sub(t.x, struck.x);
        int32_t dy = wrap_sub(t.y, struck.y);
        int32_t reach = wrap_add(wrap_add(row.reflected_attack_radius, row.collision_radius), srow.collision_radius);
        uint32_t dist_sq = static_cast<uint32_t>(wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy)));
        uint32_t reach_sq = static_cast<uint32_t>(wrap_mul(reach, reach));
        if (dist_sq >= reach_sq) return;

        int32_t lvl = t.packed_level;
        apply_buff(struck_slot, row.reflected_attack_buff_id, row.reflected_attack_buff_duration_ms,
                   lvl, t.id, t.side, INVALID_ENTITY_ID);

        // Client 17: reflectKeyedBySource = true (WorldEntity.java:587-594 keys by attackCount)
        const CharacterSlot& keyed = eng.tables_->is_client_17() ? src : struck;
        if (!struck.has_hit_points || !reflect_once(t, keyed.attack_count, keyed.id)) return;

        int32_t base = struck.crown_tower ? row.reflect_attack_crown_tower_damage : row.reflected_attack_damage;
        const RarityTable& rt = eng.rarity_table(row.rarity_id);
        int32_t dmg = LevelScaling::scale(eng.scaling_globals_, base, lvl, ScalingMode::CARD_DAMAGE, &rt);
        if (st->hit_queue.hit_count < BW_MAX_HIT_QUEUE) {
            QueuedHit& q = st->hit_queue.hits[st->hit_queue.hit_count++];
            q = QueuedHit{};
            q.kind = QueuedHitKind::REFLECTED;
            q.reflected = true;
            q.passes_hidden = true;
            q.source_id = t.id;
            q.cause_id = t.id;
            q.target_id = struck.id;
            q.amount = dmg;
            q.dir_x = dir_x;
            q.dir_y = dir_y;
            if (eng.cov != nullptr) ++eng.cov->reflected_damage_hit;
        }
    }

    DamageResult deal_immediate_damage(
        int16_t target_slot,
        int32_t dealer_id,
        int32_t cause_id,
        int32_t amount,
        int32_t dedupe_id,
        int32_t dir_x,
        int32_t dir_y,
        bool passes_hidden,
        bool reflected,
        bool settled_typed,
        int32_t reflect_attacker_id = INVALID_ENTITY_ID,
        int32_t exec_proj_id = INVALID_ENTITY_ID,
        int32_t exec_hit_id = 0,
        bool no_counter = false) noexcept {
        CharacterSlot& t = st->characters[target_slot];
        if (!t.has_hit_points) return DamageResult::nothing();
        int32_t hp_before = t.hp.hit_points;
        int32_t shield_before = t.hp.shield;
        DmgCbCtx dctx{};
        DamageQueries dq = build_damage_queries(target_slot, dealer_id, cause_id, passes_hidden, true, reflected, dctx, no_counter);
        dctx.exec_proj_id = exec_proj_id;
        dctx.exec_hit_id = exec_hit_id;
        if (exec_proj_id != INVALID_ENTITY_ID) {
            // Exact port of HitQueue.java:1073 -> projectile.hitHeard(hitId, target) before HP subtraction
            dq.before_subtraction_fn = [](void* ctx) noexcept {
                auto* d = static_cast<DmgCbCtx*>(ctx);
                int16_t eps = d->self->find_proj_slot_live_or_pending(d->exec_proj_id);
                if (eps >= 0 && d->self->st->projectiles[eps].action_holder_idx >= 0) {
                    actions_batch_b_executioner_hit(
                        d->self->st->action_holders[d->self->st->projectiles[eps].action_holder_idx],
                        d->self->action_env,
                        d->self->st->characters[d->target_slot].id,
                        d->exec_hit_id);
                }
            };
        }
        DamageResult res = settled_typed
            ? DamageApplication::settled_typed_hit(t.hp, amount, dedupe_id, dir_x, dir_y, dq)
            : DamageApplication::damage(t.hp, amount, dedupe_id, dir_x, dir_y, dq);
        check_shield_lost(target_slot, shield_before, cause_id);
        refresh_hit_points(target_slot);
        if (!reflected) {
            int32_t r_atk = (reflect_attacker_id != INVALID_ENTITY_ID) ? reflect_attacker_id
                          : (dealer_id != INVALID_ENTITY_ID ? dealer_id : cause_id);
            try_reflect_hit(target_slot, r_atk, hp_before, res, dir_x, dir_y);
        }
        if (res.died) {
            run_death(target_slot, dealer_id, cause_id);
        } else if (res.landed && !reflected) {
            int32_t drop_atk = (reflect_attacker_id != INVALID_ENTITY_ID) ? reflect_attacker_id : dealer_id;
            reference_drop_on_hit(drop_atk, target_slot, false);
        }
        return res;
    }

    // Ported from HitQueue.java:1137-1155 & CharacterEntity.java:3329-3339
    void reference_drop_on_hit(int32_t attacker_id, int16_t hit_slot, bool kills) noexcept {
        if (attacker_id == INVALID_ENTITY_ID) return;
        const CharacterSlot& hit = st->characters[hit_slot];
        int32_t hp_now = hit.has_hit_points ? hit.hp.hit_points : 0;
        if (!kills && hp_now < 1) return;
        int32_t shooter_id = attacker_id;
        if (attacker_id / IDS_PER_KIND == KIND_PROJECTILE) {
            int16_t ps = find_proj_slot_live_or_pending(attacker_id);
            shooter_id = (ps >= 0) ? st->projectiles[ps].state.owner_id : INVALID_ENTITY_ID;
        }
        if (shooter_id == INVALID_ENTITY_ID || shooter_id / IDS_PER_KIND != KIND_CHARACTER) return;
        int16_t s = find_char_slot_live_or_pending(shooter_id);
        if (s < 0 || st->characters[s].is_tower) return;
        CharacterSlot& unit = st->characters[s];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(unit.unit_id)];
        if (u.ignore_targets_with_buff_id == INVALID_ROW_INDEX || u.deprioritize_targets_with_buff == 0) return;
        if (!unit.is_active(SLOT_TARGETING)) return;
        bind_targeting_references(s);
        sync_slot_to_views(s);
        AcceptsSlotCtx actx{this, s};
        TargetingOutcome outcome{};
        outcome.route_preparer_ctx = &actx;
        outcome.route_preparer = [](void* ctx) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            a->self->pull_from_combat(a->slot);
            a->self->prepare_route_for(a->slot);
        };
        TargetingVisit::clear_reference(unit.targeting, ws.combat_views[s], outcome);
        unit.reference_id = unit.targeting.reference ? unit.targeting.reference->id() : INVALID_ENTITY_ID;
        unit.previous_reference_id = unit.targeting.previous_reference ? unit.targeting.previous_reference->id() : INVALID_ENTITY_ID;
        if (outcome.resume_requested) {
            resume_character(s);
        }
    }

    void deal_over_time_damage(int16_t target_slot, int32_t source_id, int32_t amount) noexcept {
        CharacterSlot& t = st->characters[target_slot];
        if (!t.has_hit_points) return;
        int32_t hp_before = t.hp.hit_points;
        int32_t shield_before = t.hp.shield;
        DmgCbCtx dctx{};
        DamageQueries dq = build_damage_queries(target_slot, source_id, source_id, false, false, false, dctx);
        DamageResult res = DamageApplication::over_time(t.hp, amount, dq);
        check_shield_lost(target_slot, shield_before, source_id);
        refresh_hit_points(target_slot);
        try_reflect_hit(target_slot, source_id, hp_before, res, 0, 0);
        if (res.died) {
            run_death(target_slot, source_id, source_id);
        }
    }

    void queue_direct_hit(int32_t source_id, int32_t target_id, int32_t amount, int32_t hit_id, int32_t dx, int32_t dy) noexcept {
        if (st->hit_queue.hit_count >= BW_MAX_HIT_QUEUE) return;
        QueuedHit& q = st->hit_queue.hits[st->hit_queue.hit_count++];
        q = QueuedHit{};
        q.kind = QueuedHitKind::DIRECT;
        q.source_id = source_id;
        q.cause_id = source_id;
        q.target_id = target_id;
        q.amount = amount;
        q.damage_id = hit_id;
        q.dir_x = dx;
        q.dir_y = dy;
    }

    void queue_projectile_hit(int32_t proj_id, int32_t target_id, int32_t amount, int32_t hit_id, int32_t dx, int32_t dy) noexcept {
        if (st->hit_queue.hit_count >= BW_MAX_HIT_QUEUE) return;
        QueuedHit& q = st->hit_queue.hits[st->hit_queue.hit_count++];
        q = QueuedHit{};
        q.kind = QueuedHitKind::PROJECTILE;
        q.projectile_id = proj_id;
        q.target_id = target_id;
        q.amount = amount;
        q.damage_id = hit_id;
        q.dir_x = dx;
        q.dir_y = dy;
    }

    void queue_typed_hit_internal(int32_t source_id, int32_t target_id, int32_t damage_type_id, int32_t explicit_amount) noexcept {
        if (st->hit_queue.hit_count >= BW_MAX_HIT_QUEUE) return;
        QueuedHit& q = st->hit_queue.hits[st->hit_queue.hit_count++];
        q = QueuedHit{};
        q.kind = QueuedHitKind::TYPED;
        q.source_id = source_id;
        q.cause_id = source_id;
        q.target_id = target_id;
        q.damage_type_id = damage_type_id;
        q.amount = explicit_amount;
    }

    void queue_action_damage_internal(int32_t source_id, int32_t target_id, int32_t damage_type_id, int32_t added) noexcept {
        // Exact port of HitQueue.java:1388-1423 (queueActionDamage)
        int16_t ts = find_char_slot_live_or_pending(target_id);
        if (ts < 0) return;
        const CharacterSlot& tgt = st->characters[ts];
        int32_t dir_x = 0;
        int32_t dir_y = 0;
        if (source_id != INVALID_ENTITY_ID) {
            int32_t sx = tgt.x;
            int32_t sy = tgt.y;
            if (get_entity_xy(source_id, sx, sy)) {
                dir_x = wrap_sub(tgt.x, sx);
                dir_y = wrap_sub(tgt.y, sy);
            }
        }
        int32_t settled_amt = 0;
        if (st->settle_typed_damage_at_queue && damage_type_id != INVALID_ROW_INDEX) {
            const DamageTypeRow& dt = eng.tables_->damage_types[static_cast<size_t>(damage_type_id)];
            const bool damages_hidden = (dt.flags & DMG_FLAG_DAMAGES_HIDDEN) != 0;
            if (!accepts_typed_damage(ts, damages_hidden)) {
                return;
            }
            settled_amt = settle_action_damage_amount(damage_type_id, source_id, ts, added);
        }
        if (st->hit_queue.hit_count >= BW_MAX_HIT_QUEUE) return;
        QueuedHit& q = st->hit_queue.hits[st->hit_queue.hit_count++];
        q = QueuedHit{};
        q.kind = QueuedHitKind::ACTION_DAMAGE;
        q.source_id = source_id;
        q.cause_id = source_id;
        q.target_id = target_id;
        q.damage_type_id = damage_type_id;
        q.added_damage = added;
        q.amount = settled_amt;
        q.dir_x = dir_x;
        q.dir_y = dir_y;
    }

    void queue_heal_internal(int32_t target_id, int32_t cause_id, int32_t heal_type_id, int32_t added) noexcept {
        if (st->hit_queue.heal_count >= BW_MAX_HEAL_QUEUE) return;
        QueuedHeal& h = st->hit_queue.heals[st->hit_queue.heal_count++];
        h = QueuedHeal{};
        h.target_id = target_id;
        h.cause_id = cause_id;
        h.heal_type_id = heal_type_id;
        h.amount = added;
        h.is_typed = true;
    }

    void queue_kill(int32_t target_id, int32_t killer_id, QueuedHitKind kind) noexcept {
        int16_t ts = find_char_slot_live_or_pending(target_id);
        if (ts < 0) return;
        const CharacterSlot& t = st->characters[ts];
        if (st->hit_queue.hit_count >= BW_MAX_HIT_QUEUE) return;
        QueuedHit& q = st->hit_queue.hits[st->hit_queue.hit_count++];
        q = QueuedHit{};
        q.kind = kind;
        q.source_id = killer_id;
        q.cause_id = killer_id;
        q.target_id = target_id;
        q.amount = t.has_hit_points ? t.hp.hit_points : 0;
    }

    void queue_kamikaze_kill(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        queue_kill(c.id, c.id, QueuedHitKind::KAMIKAZE_KILL);
    }

    void queue_kamikaze_drain(int16_t slot, int32_t amount) noexcept {
        if (st->hit_queue.hit_count >= BW_MAX_HIT_QUEUE) return;
        CharacterSlot& c = st->characters[slot];
        QueuedHit& q = st->hit_queue.hits[st->hit_queue.hit_count++];
        q = QueuedHit{};
        q.kind = QueuedHitKind::KAMIKAZE_DRAIN;
        q.source_id = c.id;
        q.cause_id = c.id;
        q.target_id = c.id;
        q.amount = amount;
    }

    void queue_drain(int16_t slot, int32_t amount) noexcept {
        if (st->hit_queue.hit_count >= BW_MAX_HIT_QUEUE) return;
        CharacterSlot& c = st->characters[slot];
        QueuedHit& q = st->hit_queue.hits[st->hit_queue.hit_count++];
        q = QueuedHit{};
        q.kind = QueuedHitKind::DRAIN;
        q.target_id = c.id;
        q.amount = amount;
    }

    // Exact port of HitQueue.java:1670-1719 (actionDamageAmount)
    int32_t settle_action_damage_amount(int32_t damage_type_id, int32_t source_id, int16_t target_slot, int32_t added) const noexcept {
        const DamageTypeRow& dt = eng.tables_->damage_types[static_cast<size_t>(damage_type_id)];
        const CharacterSlot& tgt = st->characters[target_slot];
        if ((tgt.flags & eng.entity_flags_.no_damage) != 0) {
            return 0;
        }
        int32_t amt = wrap_add(dt.amount(tgt.crown_tower, tgt.building), added);
        int32_t packed = 0;
        int32_t rarity_id = RARITY_COMMON;
        bool has_live_source = false;
        bool source_is_char = false;
        if (source_id != INVALID_ENTITY_ID) {
            int32_t skind = source_id / IDS_PER_KIND;
            if (skind == KIND_CHARACTER) {
                int16_t ss = find_char_slot_live_or_pending(source_id);
                if (ss >= 0) {
                    has_live_source = true;
                    source_is_char = true;
                    packed = st->characters[ss].packed_level;
                    rarity_id = eng.tables_->units[static_cast<size_t>(st->characters[ss].unit_id)].rarity_id;
                }
            } else if (skind == KIND_AREA_EFFECT) {
                int16_t as = find_area_slot_live_or_pending(source_id);
                if (as >= 0) {
                    has_live_source = true;
                    packed = st->areas[as].state.packed_level;
                    rarity_id = eng.tables_->area_effects[static_cast<size_t>(st->areas[as].state.row_index)].rarity_id;
                }
            } else if (skind == KIND_PROJECTILE) {
                int16_t ps = find_proj_slot_live_or_pending(source_id);
                if (ps >= 0) {
                    has_live_source = true;
                    packed = st->projectiles[ps].state.packed_level;
                    rarity_id = eng.tables_->projectiles[static_cast<size_t>(st->projectiles[ps].state.row_index)].rarity_id;
                }
            }
        }
        if (has_live_source && dt.enable_level_scaling && (dt.flags & DMG_FLAG_NO_SCALING) == 0) {
            const RarityTable& rt = eng.rarity_table(rarity_id);
            amt = LevelScaling::scale(eng.scaling_globals_, amt, packed, ScalingMode::CARD_DAMAGE, &rt);
        }
        if (source_is_char && (dt.flags & DMG_FLAG_NO_AMPLIFICATION) == 0) {
            if (amt < 0) amt = 0;
        }
        if ((dt.flags & DMG_FLAG_NO_PROTECTION) == 0) {
            amt = buff_modify_incoming_damage(tgt, amt);
            if (amt < 0) amt = 0;
        }
        return amt;
    }

    // Exact port of WorldEntity.java:3451-3476 (takeTypedHit -> DamageApplication.typedHit)
    DamageResult deal_typed_hit(
        int16_t target_slot,
        int32_t dealer_id,
        int32_t cause_id,
        int32_t amount,
        int32_t damage_id,
        int32_t dir_x,
        int32_t dir_y,
        bool run_reflect = true) noexcept {
        CharacterSlot& t = st->characters[target_slot];
        if (!t.has_hit_points) return DamageResult::nothing();
        int32_t hp_before = t.hp.hit_points;
        int32_t shield_before = t.hp.shield;
        DmgCbCtx dctx{};
        DamageQueries dq = build_damage_queries(target_slot, dealer_id, cause_id, false, false, false, dctx);
        DamageResult res = DamageApplication::typed_hit(t.hp, amount, damage_id, dir_x, dir_y, dq);
        check_shield_lost(target_slot, shield_before, cause_id);
        refresh_hit_points(target_slot);
        if (run_reflect) {
            int32_t r_atk = (dealer_id != INVALID_ENTITY_ID) ? dealer_id : cause_id;
            try_reflect_hit(target_slot, r_atk, hp_before, res, dir_x, dir_y);
        }
        if (res.died) {
            run_death(target_slot, dealer_id, cause_id);
        }
        return res;
    }

    void drain_hit_queue() {
        // 1. Drain queued heals FIRST (exact HitQueue.drainTypedHits order!)
        while (st->hit_queue.heal_count > 0) {
            int32_t n = st->hit_queue.heal_count;
            QueuedHeal local_heals[BW_MAX_HEAL_QUEUE];
            std::memcpy(local_heals, st->hit_queue.heals, sizeof(QueuedHeal) * static_cast<size_t>(n));
            st->hit_queue.heal_count = 0;
            for (int32_t i = 0; i < n; ++i) {
                const QueuedHeal& h = local_heals[i];
                int16_t ts = find_char_slot_live_or_pending(h.target_id);
                if (ts < 0) continue;
                CharacterSlot& t = st->characters[ts];
                if (!t.has_hit_points || !t.alive) continue;
                int32_t amt = h.amount;
                int32_t max_pct = h.max_heal_percent;
                if (h.heal_type_id != INVALID_ROW_INDEX) {
                    const HealTypeRow& ht = eng.tables_->heal_types[static_cast<size_t>(h.heal_type_id)];
                    int32_t base = ht.amount(t.crown_tower);
                    max_pct = ht.max_heal_percent;
                    if (ht.level_scaling && base > 0) {
                        int32_t packed = t.packed_level;
                        int32_t rid = eng.tables_->units[static_cast<size_t>(t.unit_id)].rarity_id;
                        int16_t cs = find_char_slot_live_or_pending(h.cause_id);
                        if (cs >= 0) {
                            packed = st->characters[cs].packed_level;
                            rid = eng.tables_->units[static_cast<size_t>(st->characters[cs].unit_id)].rarity_id;
                        }
                        const RarityTable& rt = eng.rarity_table(rid);
                        base = LevelScaling::scale(eng.scaling_globals_, base, packed, ScalingMode::CARD_DAMAGE, &rt);
                    }
                    amt = wrap_add(base, h.amount);
                }
                bool is_king = t.is_tower && eng.tables_->units[static_cast<size_t>(t.unit_id)].king != 0;
                Healing::typed_heal(t.hp, amt, max_pct, is_king);
                refresh_hit_points(ts);
            }
        }

        // 2. Drain queued hits (loop so reflected hits queued during drain execute in same drain)
        while (st->hit_queue.hit_count > 0) {
        int32_t n = st->hit_queue.hit_count;
        QueuedHit local_hits[BW_MAX_HIT_QUEUE];
        std::memcpy(local_hits, st->hit_queue.hits, sizeof(QueuedHit) * static_cast<size_t>(n));
        st->hit_queue.hit_count = 0;
        std::memset(st->hit_queue.queued_total_start, 0, sizeof(st->hit_queue.queued_total_start));

        for (int32_t i = 0; i < n; ++i) {
            const QueuedHit& h = local_hits[i];
            int16_t ts = find_char_slot_live_or_pending(h.target_id);
            if (ts < 0) continue;
            CharacterSlot& t = st->characters[ts];

            switch (h.kind) {
                case QueuedHitKind::REFLECTED: {
                    deal_immediate_damage(
                        ts, h.source_id, h.cause_id, h.amount, 0, h.dir_x, h.dir_y, true, true, false);
                    break;
                }
                case QueuedHitKind::AREA_CHAR: {
                    deal_immediate_damage(
                        ts, h.source_id, h.cause_id, h.amount, 0, 0, 0, false, false, false);
                    break;
                }
                case QueuedHitKind::DIRECT: {
                    // Exact port of HitQueue.java:114-116, 1517-1525: DirectHitDue carries no dedupe id (passes 0).
                    DamageResult res = deal_immediate_damage(
                        ts, h.source_id, h.cause_id, h.amount, 0, h.dir_x, h.dir_y, h.passes_hidden, false, false,
                        INVALID_ENTITY_ID, INVALID_ENTITY_ID, 0, h.no_counter);
                    if (res.landed) {
                        int16_t as = find_char_slot_live_or_pending(h.source_id);
                        if (as >= 0) {
                            // Apply BuffOnDamage at drain
                            const CharacterSlot& atk = st->characters[as];
                            const UnitRow& au = eng.tables_->units[static_cast<size_t>(atk.unit_id)];
                            int32_t bod = au.buff_on_damage_id;
                            int32_t bod_time = au.buff_on_damage_time_ms;
                            if (au.attack_sequence_order.count >= 2) {
                                int32_t sidx = atk.targeting.attack_sequence_index;
                                if (sidx >= 0 && sidx < au.attack_sequence_order.count) {
                                    int32_t eid = eng.tables_->ints_ptr(au.attack_sequence_order)[sidx];
                                    const AttackSequenceEntryRow& er =
                                        eng.tables_->attack_sequence_entries[static_cast<size_t>(au.attack_sequence_entries.offset + eid)];
                                    if (er.custom_buff_on_damage_id != INVALID_ROW_INDEX) bod = er.custom_buff_on_damage_id;
                                    if (er.custom_buff_on_damage_time >= 0) bod_time = er.custom_buff_on_damage_time;
                                }
                            }
                            if (bod != INVALID_ROW_INDEX && bod_time > 0) {
                                apply_buff(ts, bod, bod_time, atk.packed_level, atk.id, atk.side, INVALID_ENTITY_ID);
                            }
                        }
                    }
                    break;
                }
                case QueuedHitKind::PROJECTILE:
                case QueuedHitKind::PROJECTILE_TRAVELLING:
                case QueuedHitKind::DEFLECTED: {
                    int16_t ps = find_proj_slot_live_or_pending(h.projectile_id);
                    int32_t dealer_id = INVALID_ENTITY_ID;
                    int32_t cause_id = h.projectile_id;
                    int32_t dedupe_id = h.damage_id;
                    if (ps >= 0) {
                        const ProjectileState& p = st->projectiles[ps].state;
                        dealer_id = p.owner_id != INVALID_ENTITY_ID ? p.owner_id : p.root_id;
                        // Exact port of HitQueue.java:1071-1072: cause is the projectile itself (Counter ignores projectiles!)
                        cause_id = p.id;
                        dedupe_id = p.group_id;
                    }
                    DamageResult res = deal_immediate_damage(
                        ts, dealer_id, cause_id, h.amount, dedupe_id, h.dir_x, h.dir_y,
                        false, false, false, h.projectile_id, h.projectile_id, h.damage_id);
                    if (ps >= 0 && res.accepted &&
                        (h.kind == QueuedHitKind::PROJECTILE || h.kind == QueuedHitKind::DEFLECTED)) {
                        const ProjectileState& p = st->projectiles[ps].state;
                        const ProjectileRow& pr = eng.tables_->projectiles[static_cast<size_t>(p.row_index)];
                        if (pr.target_buff_id != INVALID_ROW_INDEX && !pr.apply_buff_before_damage) {
                            int32_t btime = projectile_buff_time(pr, p.packed_level);
                            apply_buff(ts, pr.target_buff_id, btime, p.packed_level, p.id, p.side, INVALID_ENTITY_ID);
                        }
                    }
                    break;
                }
                case QueuedHitKind::BUFF_OVER_TIME: {
                    if (!t.has_hit_points) break;
                    int32_t hp_before = t.hp.hit_points;
                    int32_t shield_before = t.hp.shield;
                    bool passes_hidden = false;
                    if (h.damage_type_id != INVALID_ROW_INDEX) {
                        const DamageTypeRow& dt = eng.tables_->damage_types[static_cast<size_t>(h.damage_type_id)];
                        passes_hidden = (dt.flags & DMG_FLAG_DAMAGES_HIDDEN) != 0;
                    }
                    int32_t dealer_id = (h.source_id / IDS_PER_KIND == KIND_CHARACTER) ? h.source_id : INVALID_ENTITY_ID;
                    DmgCbCtx dctx{};
                    DamageQueries dq = build_damage_queries(ts, dealer_id, h.source_id, passes_hidden, false, false, dctx);
                    DamageResult res = (h.damage_type_id == INVALID_ROW_INDEX)
                        ? DamageApplication::over_time(t.hp, h.amount, dq)
                        : DamageApplication::settled_typed_hit(t.hp, h.amount, 0, 0, 0, dq);
                    check_shield_lost(ts, shield_before, h.source_id);
                    refresh_hit_points(ts);
                    try_reflect_hit(ts, h.source_id, hp_before, res, 0, 0);
                    if (res.died) {
                        run_death(ts, h.source_id, h.source_id, h.source_side);
                    }
                    break;
                }
                case QueuedHitKind::ACTION_DAMAGE: {
                    // Exact port of HitQueue.java:1743-1802 (drainActionDamage)
                    if (!t.has_hit_points) break;
                    int32_t amt = h.amount;
                    bool passes_hidden = h.passes_hidden;
                    bool reflected = h.reflected;
                    if (h.damage_type_id != INVALID_ROW_INDEX) {
                        const DamageTypeRow& dt = eng.tables_->damage_types[static_cast<size_t>(h.damage_type_id)];
                        if (!st->settle_typed_damage_at_queue) {
                            amt = settle_action_damage_amount(h.damage_type_id, h.source_id, ts, h.added_damage);
                        }
                        passes_hidden = (dt.flags & DMG_FLAG_DAMAGES_HIDDEN) != 0;
                        reflected = (dt.flags & DMG_FLAG_REFLECTED) != 0;
                    }
                    int32_t dealer_id = INVALID_ENTITY_ID;
                    int32_t cause_id = INVALID_ENTITY_ID;
                    if (h.source_id != INVALID_ENTITY_ID) {
                        int32_t skind = h.source_id / IDS_PER_KIND;
                        if (skind == KIND_CHARACTER && find_char_slot_live_or_pending(h.source_id) >= 0) {
                            dealer_id = h.source_id;
                            cause_id = h.source_id;
                        } else if (skind == KIND_AREA_EFFECT && find_area_slot_live_or_pending(h.source_id) >= 0) {
                            cause_id = h.source_id;
                        } else if (skind == KIND_PROJECTILE && find_proj_slot_live_or_pending(h.source_id) >= 0) {
                            cause_id = h.source_id;
                        }
                    }
                    deal_immediate_damage(
                        ts, dealer_id, cause_id, amt, 0, h.dir_x, h.dir_y,
                        passes_hidden, reflected, st->settle_typed_damage_at_queue, cause_id);
                    break;
                }
                case QueuedHitKind::AREA_TYPED: {
                    // Exact port of HitQueue.java:1854-1880 (drainAreaDamage)
                    if (!t.has_hit_points) break;
                    if ((t.flags & eng.entity_flags_.no_damage) != 0) break;
                    if (h.damage_type_id == INVALID_ROW_INDEX) break;
                    const DamageTypeRow& dt = eng.tables_->damage_types[static_cast<size_t>(h.damage_type_id)];
                    int16_t as = find_area_slot_live_or_pending(h.source_id);
                    int32_t packed = (as >= 0) ? st->areas[as].state.packed_level : 0;
                    int32_t rarity_id = (as >= 0)
                        ? eng.tables_->area_effects[static_cast<size_t>(st->areas[as].state.row_index)].rarity_id
                        : RARITY_COMMON;
                    const RarityTable& rt = eng.rarity_table(rarity_id);
                    int32_t amt = LevelScaling::scale(
                        eng.scaling_globals_, dt.amount(t.crown_tower, t.building), packed, ScalingMode::CARD_DAMAGE, &rt);
                    amt = buff_modify_incoming_damage(t, amt);
                    if (amt <= 0) break;
                    deal_typed_hit(ts, INVALID_ENTITY_ID, h.cause_id, amt, 0, h.dir_x, h.dir_y, true);
                    break;
                }
                case QueuedHitKind::CIRCLE_SHAPE_TYPED: {
                    // Exact port of HitQueue.java:1813-1842 (drainAreaTypedHit)
                    if (!t.has_hit_points) break;
                    if (h.damage_type_id == INVALID_ROW_INDEX) break;
                    const DamageTypeRow& dt = eng.tables_->damage_types[static_cast<size_t>(h.damage_type_id)];
                    int32_t amt = ((t.flags & eng.entity_flags_.no_damage) != 0) ? 0 : h.amount;
                    if (amt != 0 && dt.enable_protection && (dt.flags & DMG_FLAG_NO_PROTECTION) == 0) {
                        amt = buff_modify_incoming_damage(t, amt);
                        if (amt < 0) amt = 0;
                    }
                    int32_t dmg_id = dt.acquire_damage_id ? (++st->hit_counter) : 0;
                    deal_typed_hit(ts, INVALID_ENTITY_ID, h.cause_id, amt, dmg_id, 0, 0, true);
                    if (dt.action_on_target_id != INVALID_ROW_INDEX) {
                        if (ActionHolder* ah = get_or_create_action_holder(t.id)) {
                            ah->schedule(action_env, dt.action_on_target_id, ACTION_OWN_DELAY, false, h.cause_id);
                        }
                    }
                    break;
                }
                case QueuedHitKind::TYPED: {
                    // Exact port of HitQueue.java:1631-1663 (drain TypedHit)
                    if (!t.has_hit_points) break;
                    int32_t amt = h.amount;
                    int32_t dmg_id = h.damage_id;
                    int32_t act_src = INVALID_ROW_INDEX;
                    int32_t act_tgt = INVALID_ROW_INDEX;
                    int32_t live_src = (h.source_id != INVALID_ENTITY_ID && find_char_slot_live_or_pending(h.source_id) >= 0)
                        ? h.source_id : INVALID_ENTITY_ID;
                    if (h.damage_type_id != INVALID_ROW_INDEX) {
                        const DamageTypeRow& dt = eng.tables_->damage_types[static_cast<size_t>(h.damage_type_id)];
                        if ((t.flags & eng.entity_flags_.no_damage) != 0) {
                            amt = 0;
                        } else {
                            if (dt.enable_level_scaling && (dt.flags & DMG_FLAG_NO_SCALING) == 0) {
                                int32_t packed = 0;
                                int32_t rarity_id = RARITY_COMMON;
                                int16_t ss = (live_src != INVALID_ENTITY_ID) ? find_char_slot_live_or_pending(live_src) : -1;
                                if (ss >= 0) {
                                    packed = st->characters[ss].packed_level;
                                    rarity_id = eng.tables_->units[static_cast<size_t>(st->characters[ss].unit_id)].rarity_id;
                                }
                                const RarityTable& rt = eng.rarity_table(rarity_id);
                                amt = LevelScaling::scale(eng.scaling_globals_, amt, packed, ScalingMode::CARD_DAMAGE, &rt);
                            }
                            if (dt.enable_protection && (dt.flags & DMG_FLAG_NO_PROTECTION) == 0) {
                                amt = buff_modify_incoming_damage(t, amt);
                                if (amt < 0) amt = 0;
                            }
                        }
                        if (dt.acquire_damage_id && dmg_id == 0) dmg_id = ++st->hit_counter;
                        act_src = dt.action_on_source_id;
                        act_tgt = dt.action_on_target_id;
                    }
                    deal_typed_hit(ts, live_src, live_src, amt, dmg_id, h.dir_x, h.dir_y, false);
                    if (act_src != INVALID_ROW_INDEX && h.source_id != INVALID_ENTITY_ID) {
                        if (ActionHolder* ah = get_or_create_action_holder(h.source_id)) {
                            ah->schedule(action_env, act_src, ACTION_OWN_DELAY, false, t.id);
                        }
                    }
                    if (act_tgt != INVALID_ROW_INDEX) {
                        if (ActionHolder* ah = get_or_create_action_holder(t.id)) {
                            ah->schedule(action_env, act_tgt, ACTION_OWN_DELAY, false, h.source_id);
                        }
                    }
                    break;
                }
                case QueuedHitKind::KILL:
                case QueuedHitKind::KAMIKAZE_KILL:
                case QueuedHitKind::CIRCLE_KILL:
                case QueuedHitKind::CLEARING_KILL: {
                    if (!t.has_hit_points) break;
                    int32_t shield_before = t.hp.shield;
                    DmgCbCtx dctx{};
                    DamageQueries dq = build_damage_queries(ts, h.source_id, h.cause_id, false, true, false, dctx);
                    DamageResult res = DamageApplication::kill(t.hp, h.amount, dq);
                    check_shield_lost(ts, shield_before, h.cause_id);
                    refresh_hit_points(ts);
                    if (res.died) {
                        run_death(ts, h.source_id, h.cause_id);
                    }
                    break;
                }
                case QueuedHitKind::KAMIKAZE_DRAIN: {
                    if (!t.has_hit_points) break;
                    int32_t shield_before = t.hp.shield;
                    DmgCbCtx dctx{};
                    DamageQueries dq = build_damage_queries(ts, t.id, t.id, false, true, false, dctx);
                    DamageResult res = DamageApplication::kamikaze_drain(t.hp, h.amount, dq);
                    check_shield_lost(ts, shield_before, t.id);
                    refresh_hit_points(ts);
                    if (res.died) {
                        run_death(ts, t.id, t.id);
                    }
                    break;
                }
                case QueuedHitKind::DRAIN: {
                    if (!t.has_hit_points) break;
                    int32_t shield_before = t.hp.shield;
                    DmgCbCtx dctx{};
                    DamageQueries dq = build_damage_queries(ts, INVALID_ENTITY_ID, INVALID_ENTITY_ID, false, true, false, dctx);
                    DamageResult res = DamageApplication::drain(t.hp, h.amount, dq);
                    check_shield_lost(ts, shield_before, INVALID_ENTITY_ID);
                    refresh_hit_points(ts);
                    if (res.died) {
                        run_death(ts, INVALID_ENTITY_ID, INVALID_ENTITY_ID);
                    }
                    break;
                }
                case QueuedHitKind::CAPTURE_HIT: {
                    // Exact port of HitQueue.java:248-249, 1594-1596: CaptureHitDue carries no dedupe id (passes 0).
                    deal_immediate_damage(ts, h.source_id, h.cause_id, h.amount, 0, 0, 0,
                                          true, false, false);
                    break;
                }
                default: break;
            }
        }
        }
    }

    // Ported from EntityDeaths.java @ c82e2d0f
    void run_death(int16_t dying_slot, int32_t killer_id, int32_t cause_id, int32_t killing_side_hint = -2) noexcept {
        CharacterSlot& dying = st->characters[dying_slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(dying.unit_id)];
        if (events && dying.has_hit_points && dying.hp.hit_points <= 0 &&
            dying.state != GridEntityState::WAITING_TO_DEPLOY)
            events->visible_death(dying);
        if (eng.cov != nullptr && dying.is_tower) {
            if (u.king) ++eng.cov->king_tower_destroyed;
            else ++eng.cov->princess_tower_destroyed;
        }

        // 1. Buff death spawns (CharacterSpawns.java:547-615 @ c82e2d0f) & remove actions
        if (!dying.building) {
            int32_t snap_count = dying.buffs.count;
            BuffInstanceState snap_buffs[BW_MAX_BUFFS];
            for (int32_t i = 0; i < snap_count; ++i) snap_buffs[i] = dying.buffs.at(st->buff_pool, i);
            for (int32_t i = 0; i < snap_count; ++i) {
                const BuffInstanceState& inst = snap_buffs[i];
                const BuffRow& br = eng.tables_->buffs[static_cast<size_t>(inst.buff_id)];
                if (br.death_spawn_unit_id == INVALID_ROW_INDEX || br.death_spawn_count <= 0) continue;
                const UnitRow& cu = eng.tables_->units[static_cast<size_t>(br.death_spawn_unit_id)];
                int32_t spawn_side = br.death_spawn_is_enemy ? (dying.side ^ 1) : dying.side;
                const RarityTable& crt = eng.rarity_table(cu.rarity_id);
                int32_t lvl = PackedLevel::level(PackedLevel::pack(inst.packed_level, crt));
                int32_t from_x = dying.x;
                int32_t from_y = dying.y;
                struct PassCtx { const CellMapView* cmv; int32_t col; };
                PassCtx pctx{&eng.cell_map_view_, cu.collision_radius};
                auto pass_fn = [](int32_t px, int32_t py, void* ctx) noexcept -> bool {
                    auto* pc = static_cast<PassCtx*>(ctx);
                    return SpawnPassable::passable(*pc->cmv, px, py, pc->col);
                };
                for (int32_t k = 0; k < br.death_spawn_count; ++k) {
                    Vec2i at{from_x, from_y};
                    SpawnPlacement::position(
                        from_x, from_y, k, br.death_spawn_count,
                        br.death_spawn_same_location != 0, 0, 0,
                        wrap_add(u.collision_radius, cu.collision_radius),
                        dying.side & 1, eng.tile_map_.width_units(),
                        +pass_fn, &pctx, at);
                    int32_t sx = arena_inset(at.x, eng.tile_map_.width);
                    int32_t sy = arena_inset(at.y, eng.tile_map_.height);
                    int16_t cslot = create_character(br.death_spawn_unit_id, spawn_side, sx, sy, lvl, -1, -1, true);
                    if (cslot < 0) continue;
                    CharacterSlot& child = st->characters[cslot];
                    if (br.death_spawn_deploy_delay != 0) {
                        set_entity_state(cslot, GridEntityState::DEPLOYING);
                    }
                    if (cu.deploy_time_ms != 0) {
                        if (child.state != GridEntityState::CLONE_SETUP) {
                            set_entity_state(cslot, GridEntityState::DEPLOYING);
                        }
                        child.deploy_countdown = cu.deploy_time_ms;
                        child.dir_x = dying.dir_x;
                        child.dir_y = dying.dir_y;
                        sync_slot_to_views(cslot);
                    }
                    if (dying.is_clone) {
                        child.is_clone = true;
                        if (child.has_hit_points) {
                            child.hp.hit_points = 1;
                            child.hp.maximum = 1;
                        }
                        sync_slot_to_views(cslot);
                    }
                    child.start_on_admission = true;
                    holder_add_registered(KIND_CHARACTER, cslot);
                }
            }
        }
        // Exact port of EntityDeaths.java:370-376 & BuffComponent.java:749 @ c82e2d0f:
        // Death does NOT wipe dying's own buffs ("a death removes nothing, so it runs none");
        // only remove dying's startingBuff where parent == dying across live carriers.
        if (u.starting_buff_id != INVALID_ROW_INDEX) {
            for (int32_t i = 0; i < st->holder.live_count; ++i) {
                const EntityRef& er = st->holder.live[i];
                if (er.kind != KIND_CHARACTER) continue;
                CharacterSlot& carrier = st->characters[er.slot];
                for (int32_t bi = carrier.buffs.count - 1; bi >= 0; --bi) {
                    const BuffInstanceState& binst = carrier.buffs.at(st->buff_pool, bi);
                    if (binst.buff_id == u.starting_buff_id && binst.parent_id == dying.id) {
                        remove_buff_at(er.slot, bi, true);
                    }
                }
            }
        }

        // 2. Character death switches (movement off)
        if (!dying.is_tower) {
            if (dying.movement_component) {
                switch_component(dying_slot, SLOT_MOVEMENT, false);
            } else {
                dying.movement_active = false;
                ws.grid_views[dying_slot].movement_active = false;
                ws.move_views[dying_slot].movement_active = false;
            }
        }

        // 3. Death damage area
        if (u.death_damage > 0 && u.death_damage_radius > 0) {
            const RarityTable& rt = eng.rarity_table(u.rarity_id);
            int32_t dd = LevelScaling::scale(eng.scaling_globals_, u.death_damage, dying.packed_level, ScalingMode::CARD_DAMAGE, &rt);
            int32_t hit_id = ++st->hit_counter;
            AreaDamageSpec spec{};
            spec.x = dying.x;
            spec.y = dying.y;
            spec.radius = u.death_damage_radius;
            spec.damage = dd;
            spec.tower_damage = DirectHit::crown_tower_damage(u.crown_tower_damage_percent, dd);
            spec.hit_id = hit_id;
            spec.own_side = false;
            spec.hits_air = true;
            spec.hits_ground = true;
            spec.push = u.death_push_back;
            spec.push_x = dying.x;
            spec.push_y = dying.y;
            run_area_damage_for_char(dying_slot, spec);
        }

        // 4. Death area effect (EntityDeaths.java:378-395 + AreaEffectEntity.java:303-308: inset + clone mark)
        if (u.death_area_effect_id != INVALID_ROW_INDEX) {
            int32_t ix = arena_inset(dying.x, eng.tile_map_.width);
            int32_t iy = arena_inset(dying.y, eng.tile_map_.height);
            int16_t das = create_area_effect(u.death_area_effect_id, ix, iy, dying.side, dying.packed_level, dying.id, INVALID_ENTITY_ID, dying.cast_id);
            if (das >= 0 && dying.is_clone) {
                st->areas[das].state.is_clone = true;
            }
        }

        // 5. Death spawn projectile (EntityDeaths.java:511-536 @ c82e2d0f: carry clone flag!)
        if (u.death_spawn_projectile_id != INVALID_ROW_INDEX) {
            int16_t ps = alloc_projectile_slot();
            if (ps >= 0) {
                ProjectileState& p = st->projectiles[ps].state;
                p.init(u.death_spawn_projectile_id, dying.side);
                p.is_clone = dying.is_clone;
                from_callback([&] { ProjectileLauncher::launch_on_death(p, dying.id, dying.x, dying.y, proj_ops); });
                register_projectile_entity(ps, INVALID_ENTITY_ID);
            }
        }

        // 6. Death spawn characters (CharacterSpawns.java:648-671)
        if (u.death_spawn_character_unit_id != INVALID_ROW_INDEX) {
            int32_t count = u.death_spawn_count;
            if (u.death_spawn_character2_unit_id == INVALID_ROW_INDEX) {
                if (count > 0) {
                    spawn_death_children(dying_slot, u.death_spawn_character_unit_id, count,
                                         u.death_spawn_radius, dying.side, dying.packed_level,
                                         u.death_spawn_deploy_time_ms > 0, u.death_spawn_pushback != 0,
                                         count == 1, -1, 0);
                }
            } else {
                int32_t total = wrap_add(count, u.death_spawn_count2);
                int32_t shift = u.spawn_angle_shift;
                int32_t second = (total > 0)
                    ? wrap_add(shift, (wrap_add(180, fixed::div(fixed::div(360, total), 2)) & 0xffff))
                    : shift;
                if (count > 0) {
                    spawn_death_children(dying_slot, u.death_spawn_character_unit_id, count,
                                         u.death_spawn_radius, dying.side, dying.packed_level,
                                         u.death_spawn_deploy_time_ms > 0, u.death_spawn_pushback != 0,
                                         count == 1, total, shift);
                }
                if (u.death_spawn_count2 > 0) {
                    spawn_death_children(dying_slot, u.death_spawn_character2_unit_id, u.death_spawn_count2,
                                         u.death_spawn_radius, dying.side, dying.packed_level,
                                         u.death_spawn_deploy_time_ms > 0, u.death_spawn_pushback != 0,
                                         false, total, second);
                }
            }
        }

        // 7. Mana on death (EntityDeaths.java:187-194 & WorldEntity.java:628-639)
        if (st->has_match) {
            if (u.mana_on_death > 0) {
                if (events) events->death(dying.side & 1, dying.unit_id, true);
                st->match.sides[dying.side & 1].add(u.mana_on_death * ELIXIR_SCALE, st->match.max_mana);
            }
            if (u.mana_on_death_for_opponent > 0) {
                int32_t kside = -1;
                if (killing_side_hint >= 0 && killing_side_hint <= 1) {
                    kside = killing_side_hint;
                } else {
                    int32_t sid_ent = (cause_id != INVALID_ENTITY_ID) ? cause_id : killer_id;
                    if (sid_ent != INVALID_ENTITY_ID) {
                        EntityRef kref{};
                        if (find_entity_ref_live_or_pending(sid_ent, kref)) {
                            if (kref.kind == KIND_CHARACTER) kside = st->characters[kref.slot].side;
                            else if (kref.kind == KIND_PROJECTILE) kside = st->projectiles[kref.slot].state.side;
                            else if (kref.kind == KIND_AREA_EFFECT) kside = st->areas[kref.slot].state.side;
                        }
                    }
                }
                if (kside == 0 || kside == 1) {
                    if (events) events->death(kside, dying.unit_id, false);
                    // EntityDeaths.java:188: manaOnDeathForOpponent * 10 (table is in milli-elixir, e.g. 1000 -> 10000 = 1.0 elixir)
                    st->match.sides[kside].add(wrap_mul(u.mana_on_death_for_opponent, 10), st->match.max_mana);
                }
            }
        }

        // 8. OnDeathAction, OnKilledDoneAction (EntityDeaths.java:152-180), & OnKilledAction (EntityDeaths.java:292-303)
        if (u.on_death_action_id != INVALID_ROW_INDEX) {
            if (ActionHolder* ah = get_or_create_action_holder(dying.id)) {
                ah->schedule(action_env, u.on_death_action_id, ACTION_OWN_DELAY, false, dying.id);
            }
        }
        // Killer's OnKilledDoneAction (EntityDeaths.java:152-180)
        {
            int32_t raw_atk = (killer_id != INVALID_ENTITY_ID) ? killer_id : cause_id;
            int32_t hook_id = raw_atk;
            if (raw_atk != INVALID_ENTITY_ID) {
                int16_t ps = find_proj_slot_live_or_pending(raw_atk);
                if (ps >= 0) {
                    hook_id = st->projectiles[ps].state.owner_id;
                }
            }
            if (hook_id != INVALID_ENTITY_ID && hook_id != dying.id) {
                int16_t ks = find_char_slot_live_or_pending(hook_id);
                if (ks >= 0) {
                    const UnitRow& ku = eng.tables_->units[static_cast<size_t>(st->characters[ks].unit_id)];
                    if (ku.on_killed_done_action_id != INVALID_ROW_INDEX) {
                        if (ActionHolder* kah = get_or_create_action_holder(hook_id)) {
                            kah->schedule(action_env, ku.on_killed_done_action_id, ACTION_OWN_DELAY, false, dying.id);
                        }
                    }
                }
            }
        }
        // Exact port of EntityDeaths.java:211-264: skip OnKilledAction when killingSide==-1 or self-kill (Kamikaze)
        int32_t eff_killed_cause = (cause_id != INVALID_ENTITY_ID) ? cause_id : killer_id;
        bool has_killing_cause = (eff_killed_cause != INVALID_ENTITY_ID) || (killing_side_hint >= 0);
        if (has_killing_cause && eff_killed_cause != dying.id && u.on_killed_action_id != INVALID_ROW_INDEX) {
            if (ActionHolder* ah = get_or_create_action_holder(dying.id)) {
                ah->schedule(action_env, u.on_killed_action_id, ACTION_OWN_DELAY, false, eff_killed_cause);
            }
        }

        // 9. Notify troop_destroyed listeners and soul collectors
        for (int32_t i = 0; i < st->holder.live_count; ++i) {
            const EntityRef& er = st->holder.live[i];
            if (er.kind == KIND_CHARACTER) {
                CharacterSlot& other = st->characters[er.slot];
                if (other.troop_destroyed_listening && other.action_holder_idx >= 0) {
                    st->action_holders[other.action_holder_idx].hear_troop_destroyed(action_env, dying.id, dying.side);
                }
                count_soul_for(er.slot, dying_slot);
            }
        }
        // 10. Killer referenceDrop on kill (EntityDeaths.java:153)
        int32_t drop_atk = (killer_id != INVALID_ENTITY_ID) ? killer_id : cause_id;
        if (drop_atk != INVALID_ENTITY_ID) {
            reference_drop_on_hit(drop_atk, dying_slot, true);
        }
    }

    void death_at_removal(int16_t slot) noexcept {
        run_death(slot, INVALID_ENTITY_ID, INVALID_ENTITY_ID);
    }

    void count_soul_for(int16_t collector_slot, int16_t dying_slot) noexcept {
        CharacterSlot& col = st->characters[collector_slot];
        if (col.is_tower || col.is_clone) return;
        const UnitRow& cu = eng.tables_->units[static_cast<size_t>(col.unit_id)];
        if (cu.ability_id == INVALID_ROW_INDEX) return;
        const AbilityRow& ab = eng.tables_->abilities[static_cast<size_t>(cu.ability_id)];
        if (!ab.souls_from_deaths || ab.resurrect_base_count <= 0) return;
        if (!followed_by_controller(collector_slot)) return;
        const CharacterSlot& dying = st->characters[dying_slot];
        const UnitRow& du = eng.tables_->units[static_cast<size_t>(dying.unit_id)];
        bool same_team = ((dying.side & 1) == (col.side & 1));
        bool elig = same_team ? (ab.resurrect_own_troops != 0) : (ab.resurrect_enemies != 0);
        if (!elig || du.ignore_resurrect || dying.building || ab.resurrect_base_count + col.souls >= ab.spawn_limit) {
            return;
        }
        col.souls++;
    }

    // ------------------------------------------------------------------------
    // Character Spawning & Creation
    // Ported from crforge core/src/main/java/org/crforge/core/battle/unit/{CharacterEntity,CharacterSpawns}.java @ c82e2d0f
    // ------------------------------------------------------------------------
    int16_t create_character(
        int32_t unit_id,
        int32_t side,
        int32_t x,
        int32_t y,
        int32_t level,
        int32_t lane,
        int32_t wait_ms,
        bool spawned) noexcept {
        int16_t slot = alloc_character_slot();
        if (slot < 0) return -1;
        if (eng.cov != nullptr) eng.cov->hit_unit_spawned(unit_id);
        CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(unit_id)];
        const RarityTable& rt = eng.rarity_table(u.rarity_id);

        c.is_tower = false;
        c.unit_id = unit_id;
        c.side = side;
        c.lane = (lane >= 0) ? lane : LaneAssignment::lane(eng.tile_map_, x, y, -1, 0);
        c.x = x;
        c.y = y;
        c.z = u.flying_height;
        c.prev_x = x;
        c.prev_y = y;
        c.prev_z = c.z;
        c.dir_x = 0;
        c.dir_y = (side == SIDE_BOTTOM) ? FACING_LENGTH : -FACING_LENGTH;
        c.collision_radius = u.collision_radius;
        c.mass = u.mass;
        c.crown_tower = false;
        c.building = (u.building != 0);
        c.air = (u.air != 0);
        c.occludes = (u.building != 0);
        c.occluder = (u.occluder != 0);
        c.movement_component = u.has_movement_component();
        c.movement_active = u.has_movement_component();
        c.targetable = 1;
        c.alive = true;

        if (wait_ms >= 0) {
            c.state = GridEntityState::WAITING_TO_DEPLOY;
            c.delay = wait_ms;
            c.deploy_countdown = 0;
            c.movement_active = false;
        } else if (spawned) {
            c.state = u.has_movement_component() ? GridEntityState::MOVING : GridEntityState::STANDING;
            c.deploy_countdown = 0;
        } else {
            c.state = GridEntityState::DEPLOYING;
            c.deploy_countdown = u.deploy_time_ms;
        }

        c.packed_level = PackedLevel::from_level(level, rt);
        c.damage = unit_damage_at(*eng.tables_, eng.scaling_globals_, u, c.packed_level);
        // Row static game tags are active immediately (before registrationVisit, e.g. NO_MOVE_ALLOW_ATTRACT on decoys)
        c.flags = u.game_tags_to_set.lo;

        int32_t max_hp = LevelScaling::hitpoints(
            eng.scaling_globals_, u.hitpoints, c.packed_level, &rt, false, false);
        c.has_hit_points = (max_hp > 0);
        if (c.has_hit_points) {
            c.hp = HitPoints::create(max_hp);
            c.hp.decay_step = HitPoints::calc_decay_step(max_hp, u.life_time_ms);
            int32_t sh = unit_shield_at(*eng.tables_, eng.scaling_globals_, u, c.packed_level);
            c.hp.shield = sh;
            c.hp.shield_maximum = sh;
        }

        c.movement = move::MovementState::for_side(side, x, y);
        if (u.charge_range != 0) {
            c.movement.charge_progress = 0;
        }
        c.targeting = TargetingState{};
        c.targeting.alive_check_bypass = true;
        c.targeting.load_timer_ms = u.load_first_hit ? u.load_time_ms : 0;
        c.targeting.attack_sequence_index = 0;

        c.set_active(SLOT_TARGETING, true);
        if (c.movement_component) {
            c.set_active(SLOT_MOVEMENT, wait_ms < 0);
        }
        if (c.has_hit_points) {
            c.set_active(SLOT_HIT_POINTS, true);
        }
        c.set_active(SLOT_BUFFS, true);

        // Spawner initial state
        c.spawn_timer = u.spawn_start_time_ms;
        c.spawns_left = u.spawn_limit;

        // UntargetableWhenSpawned (CharacterEntity.java:762-764)
        if (u.untargetable_when_spawned) {
            c.timers.spawn_immune = true;
            c.timers.spawn_immune_elapsed_ms = 0;
        }

        // Starting buff
        if (u.starting_buff_id != INVALID_ROW_INDEX) {
            apply_buff(slot, u.starting_buff_id, u.starting_buff_time_ms, c.packed_level, INVALID_ENTITY_ID, side, INVALID_ENTITY_ID);
        }
        // Not-attacking initial buff (exact CharacterEntity.java:822-832)
        if (u.buff_when_not_attacking_id != INVALID_ROW_INDEX) {
            if (u.start_with_buff_when_not_attacking) {
                c.not_attacking_ms = 0;
                apply_buff(slot, u.buff_when_not_attacking_id, 100000, c.packed_level, c.id, side, INVALID_ENTITY_ID);
            } else {
                c.not_attacking_ms = u.buff_when_not_attacking_time_ms;
            }
        }

        ++st->characters_made;
        sync_slot_to_views(slot);
        return slot;
    }

    void start_character(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (u.on_starting_action_id != INVALID_ROW_INDEX) {
            if (ActionHolder* ah = get_or_create_action_holder(c.id)) {
                ah->schedule(action_env, u.on_starting_action_id, ACTION_OWN_DELAY, false, c.id);
            }
        }
    }

    void entered_deploying(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (u.spawn_attach && u.spawn_character_unit_id != INVALID_ROW_INDEX && u.spawn_number > 0) {
            const UnitRow& cu = eng.tables_->units[static_cast<size_t>(u.spawn_character_unit_id)];
            struct PassCtx { const CellMapView* cmv; int32_t col; };
            PassCtx pctx{&eng.cell_map_view_, cu.collision_radius};
            auto pass_fn = [](int32_t px, int32_t py, void* ctx) noexcept -> bool {
                auto* pc = static_cast<PassCtx*>(ctx);
                return SpawnPassable::passable(*pc->cmv, px, py, pc->col);
            };
            int32_t count = u.spawn_number;
            int32_t radius = u.spawn_radius;
            int32_t turn = (u.spawn_angle_shift != 0)
                ? wrap_add(u.spawn_angle_shift, fixed::angle_of_vector(c.dir_x, c.dir_y))
                : 0;
            int32_t rlvl = PackedLevel::level(PackedLevel::pack(c.packed_level, eng.rarity_table(cu.rarity_id)));
            for (int32_t i = 0; i < count; ++i) {
                int32_t angle = fixed::div(wrap_mul(count - 1 - i, 360), count);
                Vec2i pos{c.x, c.y};
                SpawnPlacement::position(
                    c.x, c.y, i, count, true, radius, turn,
                    wrap_add(u.collision_radius, cu.collision_radius),
                    c.side & 1, eng.tile_map_.width * TileMap::CELL_UNITS,
                    +pass_fn, &pctx, pos);
                int32_t mx = arena_inset(pos.x, eng.tile_map_.width);
                int32_t my = arena_inset(pos.y, eng.tile_map_.height);
                int16_t rslot = create_character(u.spawn_character_unit_id, c.side, mx, my, rlvl, -1, -1, true);
                if (rslot >= 0) {
                    CharacterSlot& rider = st->characters[rslot];
                    rider.cast_id = c.cast_id;
                    rider.deploy_index = c.deploy_index;
                    if (u.deploy_time_ms != 0) {
                        if (rider.state != GridEntityState::CLONE_SETUP) {
                            set_entity_state(rslot, GridEntityState::DEPLOYING);
                        }
                        rider.deploy_countdown = u.deploy_time_ms;
                        rider.dir_x = c.dir_x;
                        rider.dir_y = c.dir_y;
                        sync_slot_to_views(rslot);
                    }
                    int32_t rid = holder_add_registered(KIND_CHARACTER, rslot);
                    rider.parent_id = c.id;
                    rider.attach_angle = angle;
                    rider.attached = true;
                    rider.timers.attached = true;
                    sync_slot_to_views(rslot);
                    if (c.rider_count < BW_MAX_RIDERS) c.rider_ids[c.rider_count++] = rid;
                    if (eng.cov != nullptr) ++eng.cov->rider_spawned;
                }
            }
        }
        if (u.pushes_on_deploy() && !c.is_clone && ws.spatial_index.populated) {
            SpatialResult* res = ws.spatial_index.query(
                SpatialQuery{c.x, c.y, u.spawn_pushback_radius, 0, false, false, 0, -1});
            if (res) {
                for (int32_t i = 0; i < res->count; ++i) {
                    int16_t os = static_cast<int16_t>(res->items[i] - ws.grid_views);
                    CharacterSlot& other = st->characters[os];
                    if (other.id == c.id || (other.side & 1) == (c.side & 1)) continue;
                    if (other.is_tower || !other.movement_component || !other.is_active(SLOT_MOVEMENT)) continue;
                    sync_slot_to_views(os);
                    AcceptsSlotCtx pctx{this, os};
                    move::PushbackQueries pq = make_pushback_queries(pctx);
                    move::PushbackRequest::request(
                        other.movement, ws.move_views[os], pq, c.x, c.y,
                        u.spawn_pushback, true, false, false, false, false);
                    pull_from_move(os);
                }
                ws.spatial_index.release(res);
            }
        }
    }

    void spawn_death_children(
        int16_t dying_slot, int32_t child_unit_id, int32_t count, int32_t radius,
        int32_t side, int32_t source_packed_level, bool /*use_deploy*/, bool pushback,
        bool no_offset, int32_t total, int32_t angle_base) noexcept {
        const CharacterSlot& dying = st->characters[dying_slot];
        if (eng.cov != nullptr && count > 0) ++eng.cov->death_spawn_triggered;
        const UnitRow& du = eng.tables_->units[static_cast<size_t>(dying.unit_id)];
        const UnitRow& cu = eng.tables_->units[static_cast<size_t>(child_unit_id)];
        const RarityTable& crt = eng.rarity_table(cu.rarity_id);
        int32_t child_level = PackedLevel::level(PackedLevel::pack(source_packed_level, crt));
        struct PassCtx { const CellMapView* map; int32_t radius; };
        PassCtx pctx{&eng.cell_map_view_, cu.collision_radius};
        auto pass_fn = [](int32_t px, int32_t py, void* ctx) noexcept -> bool {
            auto* p = static_cast<PassCtx*>(ctx);
            return SpawnPassable::passable(*p->map, px, py, p->radius);
        };
        auto always_pass = [](int32_t, int32_t, void*) noexcept -> bool { return true; };
        int32_t turn = 0;
        if (radius != 0 && du.spawn_angle_shift != 0) {
            turn = wrap_add(du.spawn_angle_shift, fixed::angle_of_vector(dying.dir_x, dying.dir_y));
        }
        for (int32_t i = 0; i < count; ++i) {
            Vec2i pos{dying.x, dying.y};
            if (radius != 0) {
                if (total == -1) {
                    SpawnPlacement::position(
                        dying.x, dying.y, i, count, false, radius, turn,
                        SPAWN_NO_REACH, 0, 0, +always_pass, nullptr, pos);
                } else {
                    pos = SpawnPlacement::ring(dying.x, dying.y, i, count, total, angle_base, radius);
                }
                if (du.spawn_const_priority) {
                    int32_t lane = LaneAssignment::lane(eng.tile_map_, dying.x, dying.y, -1, 0);
                    pos = SpawnPlacement::mirrored(pos, dying.x, dying.y, lane, dying.side & 1);
                }
            } else {
                SpawnPlacement::position(
                    dying.x, dying.y, i, count, no_offset, 0, 0,
                    wrap_add(du.collision_radius, cu.collision_radius),
                    dying.side & 1, eng.tile_map_.width * TileMap::CELL_UNITS,
                    +pass_fn, &pctx, pos);
            }
            int32_t mx = arena_inset(pos.x, eng.tile_map_.width);
            int32_t my = arena_inset(pos.y, eng.tile_map_.height);
            int16_t cslot = create_character(child_unit_id, side, mx, my, child_level, -1, -1, true);
            if (cslot < 0) continue;
            CharacterSlot& child = st->characters[cslot];
            child.cast_id = dying.cast_id;
            if (radius != 0 && pushback) {
                int32_t ring_x = child.x;
                int32_t ring_y = child.y;
                child.movement.target_x = ring_x;
                child.movement.target_y = ring_y;
                child.x = dying.x;
                child.y = dying.y;
                child.prev_x = dying.x;
                child.prev_y = dying.y;
                int64_t fdx = static_cast<int64_t>(ring_x) - dying.x;
                int64_t fdy = static_cast<int64_t>(ring_y) - dying.y;
                child.movement.block_countdown = static_cast<int32_t>(fixed::isqrt64(fdx * fdx + fdy * fdy) / 250);
                child.movement.pushback_budget = 250;
                sync_slot_to_views(cslot);
            }
            if (du.spawn_const_priority) {
                int32_t d = wrap_mul(i, 80);
                child.squared_distance_reduction = wrap_mul(d, d);
            }
            // Exact port of CharacterSpawns.java:785-794 & CharacterEntity.java:1013-1026 @ c82e2d0f:
            // Must enter DEPLOYING through set_entity_state so run_combat_gate switches SLOT_TARGETING off.
            if (cu.hitpoints <= 0 && cu.deploy_time_ms >= 1) {
                set_entity_state(cslot, GridEntityState::DEPLOYING);
            }
            if (du.death_spawn_deploy_time_ms > 0) {
                if (child.state != GridEntityState::CLONE_SETUP) {
                    set_entity_state(cslot, GridEntityState::DEPLOYING);
                }
                child.deploy_countdown = du.death_spawn_deploy_time_ms;
                child.dir_x = dying.dir_x;
                child.dir_y = dying.dir_y;
                sync_slot_to_views(cslot);
            }
            if (dying.is_clone) {
                child.is_clone = true;
                if (child.has_hit_points) {
                    child.hp.hit_points = 1;
                    child.hp.maximum = 1;
                }
            }
            child.start_on_admission = true;
            int32_t cid = holder_add_registered(KIND_CHARACTER, cslot);
            if (du.death_inherit_ignore_list) {
                for (int32_t li = 0; li < st->holder.live_count; ++li) {
                    if (st->holder.live[li].kind == KIND_PROJECTILE) {
                        ProjectileState& ps = st->projectiles[st->holder.live[li].slot].state;
                        if (st->id_list_pool.contains(ps.hit_ids_idx, dying.id)) {
                            st->id_list_pool.add_unique(ps.hit_ids_idx, cid);
                        }
                    }
                }
            }
            if (DEATH_SPAWN_IMMUNE_FIRST_TICK) {
                child.timers.spawn_immune = true;
                child.timers.spawn_immune_elapsed_ms = 0;
            }
        }
    }

    // ------------------------------------------------------------------------
    // EntityHolder Operations (EXACT EntityHolder.java @ c82e2d0f)
    // ------------------------------------------------------------------------
    // Exact port of WorldEntity.java:1800-1813, 2290-2292 & CharacterEntity.java:3508-3510 @ c82e2d0f
    void recompute_tags(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        uint64_t act_tags = (c.action_holder_idx >= 0) ? st->action_holders[c.action_holder_idx].tags(st->action_storage).lo : 0;
        uint64_t b_tags = buff_tags(c);
        uint64_t r_tags = c.is_tower ? 0ULL : u.game_tags_to_set.lo;
        c.flags = c.pending_flags | act_tags | b_tags | r_tags;
        c.pending_flags = 0;
        ws.grid_views[slot].flags = ws.combat_views[slot].flags = ws.move_views[slot].flags = c.flags;
        ws.grid_views[slot].pending_flags = ws.combat_views[slot].pending_flags = ws.move_views[slot].pending_flags = 0;
        if (!c.is_tower && (c.flags & eng.entity_flags_.hidden) != 0) {
            ws.target_views[slot].accepts_fn = &target_view_accepts_cb;
        }
    }

    int32_t holder_add(int32_t kind, int16_t slot, int32_t required_id = INVALID_ENTITY_ID) noexcept {
        // EntityHolder.java:137: entity.addTagFold() runs before ID assignment & pending queue addition
        if (kind == KIND_CHARACTER) {
            recompute_tags(slot);
        }
        int32_t id = st->holder.allocate_id(kind);
        if (kind == KIND_CHARACTER) {
            st->characters[slot].id = id;
            ws.grid_views[slot].id = id;
            ws.combat_views[slot].id = id;
            ws.move_views[slot].id = id;
            // Bind ActionHolder created during create_character (e.g. starting buff OnStartAction) to assigned ID
            if (st->characters[slot].action_holder_idx >= 0) {
                ActionHolder& ah = st->action_holders[st->characters[slot].action_holder_idx];
                if (ah.owner_entity_id == INVALID_ENTITY_ID) {
                    ah.owner_entity_id = id;
                    for (int32_t pi = 0; pi < ah.pending_count; ++pi) {
                        PendingActionEntry& pe = ah.pending_at(st->action_storage, pi);
                        if (pe.instigator_id == INVALID_ENTITY_ID) {
                            pe.instigator_id = id;
                        }
                    }
                }
            }
            const CharacterSlot& pc = st->characters[slot];
            for (int32_t ri = 0; ri < pc.rider_count; ++ri) {
                int16_t rs = find_char_slot_live_or_pending(pc.rider_ids[ri]);
                if (rs >= 0) st->characters[rs].parent_id = id;
            }
        } else if (kind == KIND_PROJECTILE) {
            st->projectiles[slot].state.id = id;
        } else if (kind == KIND_AREA_EFFECT) {
            st->areas[slot].state.id = id;
        }
        if (st->holder.pending_count < MAX_ENTITIES) {
            st->holder.pending[st->holder.pending_count++] = EntityRef{id, static_cast<uint8_t>(kind), 0, slot, required_id};
        }
        return id;
    }

    int32_t holder_add_registered(int32_t kind, int16_t slot, int32_t required_id = INVALID_ENTITY_ID) noexcept {
        int32_t id = holder_add(kind, slot, required_id);
        if (kind == KIND_CHARACTER) {
            sync_slot_to_views(slot);
            register_candidates_for_slot(slot, true);
            // Registration visit: all active components in slot order (BattleEntity.java:130-137)
            CharacterSlot& c = st->characters[slot];
            if (c.is_active(SLOT_TARGETING)) {
                visit_targeting(slot);
            }
            if (c.movement_component && c.is_active(SLOT_MOVEMENT)) {
                visit_movement(slot);
            }
            if (c.has_hit_points && c.is_active(SLOT_HIT_POINTS)) {
                visit_hit_points(slot);
            }
            if (c.is_active(SLOT_BUFFS)) {
                visit_buffs(slot);
            }
        }
        return id;
    }

    bool is_entity_removable(const EntityRef& ref) const noexcept {
        if (ref.kind == KIND_CHARACTER) {
            const CharacterSlot& c = st->characters[ref.slot];
            const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
            if (c.is_tower && u.king) return false;
            bool req = c.released || c.morphed || c.destroyed_at_limit || c.timers.removal_requested;
            return HitPoints::is_removable(req, c.has_hit_points ? &c.hp : nullptr);
        }
        if (ref.kind == KIND_PROJECTILE) {
            return st->projectiles[ref.slot].state.is_removable();
        }
        if (ref.kind == KIND_AREA_EFFECT) {
            return st->areas[ref.slot].state.is_removable();
        }
        return false;
    }

    bool is_listed_and_not_removable(int32_t id) const noexcept {
        EntityRef ref{};
        if (!find_entity_ref_live_or_pending(id, ref)) return false;
        return !is_entity_removable(ref);
    }

    void notify_entity_removed_to(const EntityRef& listener, const EntityRef& gone, int32_t gx, int32_t gy, int32_t gz) noexcept {
        if (listener.id == gone.id) return;
        int32_t prev_rem_id = last_removed_id, prev_rem_x = last_removed_x, prev_rem_y = last_removed_y;
        last_removed_id = gone.id;
        last_removed_x = gx;
        last_removed_y = gy;
        auto restore_removed = [&]() noexcept {
            last_removed_id = prev_rem_id;
            last_removed_x = prev_rem_x;
            last_removed_y = prev_rem_y;
        };
        if (listener.kind == KIND_CHARACTER) {
            CharacterSlot& c = st->characters[listener.slot];
            if (c.held_projectile_id == gone.id) {
                c.held_projectile_id = INVALID_ENTITY_ID;
                c.targeting.visit_suspended = false;
            }
            if (gone.kind == KIND_CHARACTER && gone.slot >= 0) {
                TargetView* gone_tv = &ws.target_views[gone.slot];
                c.targeting.config = &eng.targeting_configs_[static_cast<size_t>(c.unit_id)];
                c.targeting.owner = &ws.combat_views[listener.slot];
                const bool ref_is_gone = (c.reference_id == gone.id);
                const bool prev_is_gone = (c.previous_reference_id == gone.id);
                c.targeting.reference = ref_is_gone ? gone_tv : nullptr;
                c.targeting.previous_reference = prev_is_gone ? gone_tv : nullptr;
                RemovalNotice::entity_removed(c.targeting, gone_tv, nullptr);
                if (ref_is_gone) {
                    c.reference_id = c.targeting.reference ? c.targeting.reference->id() : INVALID_ENTITY_ID;
                }
                if (prev_is_gone) {
                    c.previous_reference_id = c.targeting.previous_reference ? c.targeting.previous_reference->id() : INVALID_ENTITY_ID;
                }
            }
            // Remove from registered towers / seed
            if (c.seed_tower_id == gone.id) c.seed_tower_id = INVALID_ENTITY_ID;
            for (int32_t k = 0; k < c.registered_tower_count; ++k) {
                if (c.registered_tower_ids[k] == gone.id) {
                    for (int32_t m = k; m + 1 < c.registered_tower_count; ++m) {
                        c.registered_tower_ids[m] = c.registered_tower_ids[m + 1];
                    }
                    --c.registered_tower_count;
                    break;
                }
            }
            // Follow target (hook)
            if (gone.kind == KIND_PROJECTILE && c.follow_target_id == gone.id) {
                c.follow_target_id = INVALID_ENTITY_ID;
                if (c.state != GridEntityState::CLONE_SETUP && !c.is_tower) {
                    resume_character(listener.slot);
                }
            }
            // BuffComponent.objectLeft: remove parent-controlled buffs (runs onRemoveAction per BuffComponent.java:979-980)
            // and forget departed sources (keep source_launcher_id per BuffInstance.java:359-367)
            for (int32_t bi = c.buffs.count - 1; bi >= 0; --bi) {
                BuffInstanceState& binst = c.buffs.at(st->buff_pool, bi);
                if (binst.parent_id == gone.id) {
                    remove_buff_at(listener.slot, bi, true);
                } else if (binst.source_id == gone.id) {
                    binst.source_id = INVALID_ENTITY_ID;
                }
            }
            // ActionHolder notices
            if (c.action_holder_idx >= 0) {
                st->action_holders[c.action_holder_idx].object_left(action_env, gone.id);
                st->action_holders[c.action_holder_idx].instigator_left(action_env, gone.id);
            }
            // Parent removed (riders)
            if (!c.is_tower && c.parent_id == gone.id) {
                c.parent_id = INVALID_ENTITY_ID;
                c.attached = false;
                c.timers.attached = false;
                run_death(listener.slot, INVALID_ENTITY_ID, INVALID_ENTITY_ID);
                c.released = true;
            }
        } else if (listener.kind == KIND_PROJECTILE) {
            ProjectileSlot& ps = st->projectiles[listener.slot];
            const ProjectileRow& pr = eng.tables_->projectiles[static_cast<size_t>(ps.state.row_index)];
            ProjectileGroupState* grp = ps.state.group_pool_idx >= 0 ? &st->proj_groups[ps.state.group_pool_idx] : nullptr;
            ps.state.entity_removed(gone.id, gone.kind, gx, gy, gz, pr, grp);
            if (ps.action_holder_idx >= 0) {
                st->action_holders[ps.action_holder_idx].object_left(action_env, gone.id);
                st->action_holders[ps.action_holder_idx].instigator_left(action_env, gone.id);
            }
        } else if (listener.kind == KIND_AREA_EFFECT) {
            AreaEffectSlot& as = st->areas[listener.slot];
            const AreaEffectRow& ar = eng.tables_->area_effects[static_cast<size_t>(as.state.row_index)];
            as.state.entity_removed(gone.id, ar);
            if (as.action_holder_idx >= 0) {
                actions_batch_b_goblinstein_peer_left(st->action_holders[as.action_holder_idx], action_env, gone.id);
                st->action_holders[as.action_holder_idx].object_left(action_env, gone.id);
                st->action_holders[as.action_holder_idx].instigator_left(action_env, gone.id);
            }
        }
        restore_removed();
    }

    void entity_leaving(const EntityRef& gone) noexcept {
        if (gone.kind == KIND_CHARACTER) {
            CharacterSlot& c = st->characters[gone.slot];
            if (events && !c.is_tower && !c.is_clone) {
                int32_t heir = INVALID_ENTITY_ID;
                if (c.chained) {
                    int32_t head = chain_head_id(gone.slot);
                    heir = head != c.id ? head : c.chain_next_id;
                    if (find_char_slot_live_or_pending(heir) < 0) heir = INVALID_ENTITY_ID;
                }
                events->lost(c.side & 1, c.id, c.deploy_index, heir);
            }
            if (!c.is_tower && c.undelivered_cost >= 1) {
                int32_t cost = c.undelivered_cost;
                c.undelivered_cost = 0;
                bool group_cost = c.undelivered_group_cost;
                c.undelivered_group_cost = false;
                int16_t heir_slot = -1;
                if (group_cost && c.chained) {
                    int32_t head_id = chain_head_id(gone.slot);
                    int32_t heir_id = (head_id != c.id) ? head_id : c.chain_next_id;
                    heir_slot = find_char_slot_live_or_pending(heir_id);
                }
                if (heir_slot >= 0) {
                    st->characters[heir_slot].undelivered_cost = cost;
                    st->characters[heir_slot].undelivered_group_cost = true;
                } else if (st->has_match) {
                    st->match.sides[c.side & 1].add(cost * ELIXIR_SCALE, st->match.max_mana);
                }
            }
            if (c.action_holder_idx >= 0) {
                st->action_holders[c.action_holder_idx].leaving(action_env);
            }
            leave_chain(gone.slot);
            c.left = true;
        } else if (gone.kind == KIND_PROJECTILE) {
            ProjectileSlot& ps = st->projectiles[gone.slot];
            if (ps.action_holder_idx >= 0) {
                st->action_holders[ps.action_holder_idx].leaving(action_env);
            }
        } else if (gone.kind == KIND_AREA_EFFECT) {
            AreaEffectSlot& as = st->areas[gone.slot];
            if (as.action_holder_idx >= 0) {
                st->action_holders[as.action_holder_idx].leaving(action_env);
            }
        }
    }

    void record_dead_spawn_object(const SpawnObject& obj) noexcept {
        // Exact Java retained-WorldEntity semantics (KnockbackRun.java:233-242 @ c82e2d0f):
        // actions whose cause has already died/left still read the cause's side/level/cast_id/position.
        st->dead_spawn_objects[st->dead_spawn_write_idx] = obj;
        st->dead_spawn_write_idx = (st->dead_spawn_write_idx + 1) % BW_MAX_DEAD_SPAWN_OBJECTS;
        if (st->dead_spawn_count < BW_MAX_DEAD_SPAWN_OBJECTS) {
            ++st->dead_spawn_count;
        }
    }

    void free_entity_slot(const EntityRef& gone) noexcept {
        if (gone.kind == KIND_CHARACTER) {
            CharacterSlot& c = st->characters[gone.slot];
            SpawnObject snap{};
            snap.entity_id = c.id;
            snap.kind = KIND_CHARACTER;
            snap.x = c.x;
            snap.y = c.y;
            snap.side = c.side;
            snap.is_character = true;
            snap.packed_level = c.packed_level;
            snap.cast_id = c.cast_id;
            record_dead_spawn_object(snap);
            int32_t w = 0;
            for (int32_t i = 0; i < st->reflect_key_count; ++i) {
                if (st->reflect_keys[i].reflector_id != gone.id) {
                    st->reflect_keys[w++] = st->reflect_keys[i];
                }
            }
            st->reflect_key_count = w;
            free_action_holder(c.action_holder_idx);
            c.buffs.release_all(st->buff_pool);
            st->var_pool.release(c.var_pool_idx);
            c.in_use = false;
            st->char_used.release(gone.slot);
        } else if (gone.kind == KIND_PROJECTILE) {
            ProjectileSlot& ps = st->projectiles[gone.slot];
            SpawnObject snap{};
            snap.entity_id = ps.state.id;
            snap.kind = KIND_PROJECTILE;
            snap.x = ps.state.x;
            snap.y = ps.state.y;
            snap.side = ps.state.side;
            snap.packed_level = ps.state.packed_level;
            snap.cast_id = ps.state.cast_id;
            record_dead_spawn_object(snap);
            free_action_holder(ps.action_holder_idx);
            st->id_list_pool.release(ps.state.hit_ids_idx);
            st->var_pool.release(ps.state.var_pool_idx);
            ps.in_use = false;
            st->proj_used.release(gone.slot);
        } else if (gone.kind == KIND_AREA_EFFECT) {
            AreaEffectSlot& as = st->areas[gone.slot];
            SpawnObject snap{};
            snap.entity_id = as.state.id;
            snap.kind = KIND_AREA_EFFECT;
            snap.x = as.state.x;
            snap.y = as.state.y;
            snap.side = as.state.side;
            snap.packed_level = as.state.packed_level;
            snap.cast_id = as.state.cast_id;
            record_dead_spawn_object(snap);
            free_action_holder(as.action_holder_idx);
            st->id_list_pool.release(as.state.reached_idx);
            st->id_list_pool.release(as.state.struck_idx);
            st->spawn_order_pool.release(as.state.spawn_order_idx);
            st->var_pool.release(as.state.var_pool_idx);
            as.in_use = false;
            st->area_used.release(gone.slot);
        }
    }

    void get_gone_xyz(const EntityRef& gone, int32_t& x, int32_t& y, int32_t& z) const noexcept {
        x = y = z = 0;
        if (gone.kind == KIND_CHARACTER) {
            const CharacterSlot& c = st->characters[gone.slot];
            // ProjectileEntity.java:1575: entityRemoved sets homing aim to view.getZ() (not getZTotal())
            x = c.x; y = c.y; z = c.z;
        } else if (gone.kind == KIND_PROJECTILE) {
            const ProjectileState& p = st->projectiles[gone.slot].state;
            x = p.x; y = p.y; z = p.z;
        } else if (gone.kind == KIND_AREA_EFFECT) {
            const AreaEffectState& a = st->areas[gone.slot].state;
            x = a.x; y = a.y; z = 0;
        }
    }

    bool removal_round() noexcept {
        bool removed_any = false;
        // 1. Walk pending (skip when empty)
        for (int32_t i = 0; i < st->holder.pending_count; ) {
            EntityRef gone = st->holder.pending[i];
            if (!is_entity_removable(gone)) {
                ++i;
                continue;
            }
            removed_any = true;
            int32_t gx, gy, gz;
            get_gone_xyz(gone, gx, gy, gz);
            // Remove from pending preserving order
            for (int32_t j = i; j + 1 < st->holder.pending_count; ++j) {
                st->holder.pending[j] = st->holder.pending[j + 1];
            }
            --st->holder.pending_count;
            // Notify pending + live
            EntityRef snap_pending[MAX_ENTITIES];
            int32_t sp_n = st->holder.pending_count;
            std::memcpy(snap_pending, st->holder.pending, sizeof(EntityRef) * static_cast<size_t>(sp_n));
            EntityRef snap_live[MAX_ENTITIES];
            int32_t sl_n = st->holder.live_count;
            std::memcpy(snap_live, st->holder.live, sizeof(EntityRef) * static_cast<size_t>(sl_n));
            for (int32_t k = 0; k < sp_n; ++k) notify_entity_removed_to(snap_pending[k], gone, gx, gy, gz);
            for (int32_t k = 0; k < sl_n; ++k) notify_entity_removed_to(snap_live[k], gone, gx, gy, gz);
            if (ActionHolder* ah = existing_action_holder(gone)) ah->released(action_env);
            free_entity_slot(gone);
        }

        // 2. Quick read-only check before draining live (99% of ticks have 0 removable)
        bool any_live_removable = false;
        for (int32_t i = 0; i < st->holder.live_count; ++i) {
            if (is_entity_removable(st->holder.live[i])) {
                any_live_removable = true;
                break;
            }
        }
        if (!any_live_removable) {
            return removed_any;
        }

        // Drain removable from live (preserving order)
        EntityRef removed_live[MAX_ENTITIES];
        int32_t removed_n = 0;
        int32_t write_i = 0;
        for (int32_t i = 0; i < st->holder.live_count; ++i) {
            if (is_entity_removable(st->holder.live[i])) {
                removed_live[removed_n++] = st->holder.live[i];
            } else {
                st->holder.live[write_i++] = st->holder.live[i];
            }
        }
        st->holder.live_count = write_i;

        for (int32_t r = 0; r < removed_n; ++r) {
            removed_any = true;
            EntityRef gone = removed_live[r];
            int32_t gx, gy, gz;
            get_gone_xyz(gone, gx, gy, gz);
            entity_leaving(gone);
            EntityRef snap_pending[MAX_ENTITIES];
            int32_t sp_n = st->holder.pending_count;
            std::memcpy(snap_pending, st->holder.pending, sizeof(EntityRef) * static_cast<size_t>(sp_n));
            EntityRef snap_live[MAX_ENTITIES];
            int32_t sl_n = st->holder.live_count;
            std::memcpy(snap_live, st->holder.live, sizeof(EntityRef) * static_cast<size_t>(sl_n));
            for (int32_t k = 0; k < sp_n; ++k) notify_entity_removed_to(snap_pending[k], gone, gx, gy, gz);
            for (int32_t k = 0; k < sl_n; ++k) notify_entity_removed_to(snap_live[k], gone, gx, gy, gz);
            if (ActionHolder* ah = existing_action_holder(gone)) ah->released(action_env);
            // Remove from present_slots if still there
            if (gone.kind == KIND_CHARACTER) {
                for (int32_t p = 0; p < ws.present_count; ++p) {
                    if (ws.present_slots[p] == gone.slot) {
                        for (int32_t m = p; m + 1 < ws.present_count; ++m) {
                            ws.present_slots[m] = ws.present_slots[m + 1];
                            ws.present_target_ptrs[m] = ws.present_target_ptrs[m + 1];
                        }
                        --ws.present_count;
                        break;
                    }
                }
            }
            free_entity_slot(gone);
        }
        return removed_any;
    }

    void holder_cleanup() noexcept {
        while (removal_round()) {}
        // Reclaim unused ProjectileGroup / ProjectileChain pool entries once no active projectile references them
        {
            uint64_t used_groups = 0;
            uint64_t used_chains = 0;
            for (int32_t i = 0; i < st->holder.live_count; ++i) {
                if (st->holder.live[i].kind == KIND_PROJECTILE) {
                    const ProjectileState& ps = st->projectiles[st->holder.live[i].slot].state;
                    if (ps.group_pool_idx >= 0 && ps.group_pool_idx < BW_MAX_PROJ_GROUPS) {
                        used_groups |= (1ULL << ps.group_pool_idx);
                    }
                    if (ps.chain_pool_idx >= 0 && ps.chain_pool_idx < BW_MAX_PROJ_CHAINS) {
                        used_chains |= (1ULL << ps.chain_pool_idx);
                    }
                }
            }
            for (int32_t i = 0; i < st->holder.pending_count; ++i) {
                if (st->holder.pending[i].kind == KIND_PROJECTILE) {
                    const ProjectileState& ps = st->projectiles[st->holder.pending[i].slot].state;
                    if (ps.group_pool_idx >= 0 && ps.group_pool_idx < BW_MAX_PROJ_GROUPS) {
                        used_groups |= (1ULL << ps.group_pool_idx);
                    }
                    if (ps.chain_pool_idx >= 0 && ps.chain_pool_idx < BW_MAX_PROJ_CHAINS) {
                        used_chains |= (1ULL << ps.chain_pool_idx);
                    }
                }
            }
            for (int32_t i = 0; i < BW_MAX_PROJ_GROUPS; ++i) {
                if (st->proj_groups[i].active && (used_groups & (1ULL << i)) == 0) {
                    st->id_list_pool.release(st->proj_groups[i].doomed_idx);
                    st->proj_groups[i].active = false;
                }
            }
            for (int32_t i = 0; i < BW_MAX_PROJ_CHAINS; ++i) {
                if (st->proj_chains[i].active && (used_chains & (1ULL << i)) == 0) {
                    st->id_list_pool.release(st->proj_chains[i].hit_ids_idx);
                    st->proj_chains[i].active = false;
                }
            }
        }
        // Fast path: live is already strictly sorted by ascending id; nothing to fold!
        if (st->holder.pending_count == 0) return;

        // Fold pending into live
        EntityRef to_fold[MAX_ENTITIES];
        int32_t fold_n = st->holder.pending_count;
        std::memcpy(to_fold, st->holder.pending, sizeof(EntityRef) * static_cast<size_t>(fold_n));
        st->holder.pending_count = 0;

        EntityRef admitted[MAX_ENTITIES];
        int32_t admitted_n = 0;

        for (int32_t i = 0; i < fold_n; ++i) {
            const EntityRef& e = to_fold[i];
            if (e.required_id != INVALID_ENTITY_ID && !is_listed_and_not_removable(e.required_id)) {
                if (e.kind == KIND_CHARACTER) {
                    leave_chain(e.slot);
                    st->characters[e.slot].left = true;
                }
                free_entity_slot(e);
                continue;
            }
            // EntityHolder.java:265: entity.addTagFold() runs again at admission into live
            if (e.kind == KIND_CHARACTER) {
                recompute_tags(e.slot);
            }
            if (st->holder.live_count < MAX_ENTITIES) {
                EntityRef* live_arr = st->holder.live;
                int32_t ins = st->holder.live_count;
                while (ins > 0 && live_arr[ins - 1].id > e.id) {
                    live_arr[ins] = live_arr[ins - 1];
                    --ins;
                }
                live_arr[ins] = e;
                ++st->holder.live_count;
            }
            admitted[admitted_n++] = e;
        }

        // live is maintained strictly sorted by ascending id on every insertion above
        std::sort(admitted, admitted + admitted_n,
                  [](const EntityRef& a, const EntityRef& b) noexcept { return a.id < b.id; });

        // on_registered in ascending id order
        for (int32_t i = 0; i < admitted_n; ++i) {
            const EntityRef& e = admitted[i];
            if (e.kind == KIND_CHARACTER) {
                CharacterSlot& c = st->characters[e.slot];
                c.has_registered_on_holder = true;
                sync_slot_to_views(e.slot);
                if (c.start_on_admission) {
                    c.start_on_admission = false;
                    start_character(e.slot);
                }
            } else if (e.kind == KIND_PROJECTILE) {
                from_callback([&] { ProjectileEntityOps::on_registered(st->projectiles[e.slot].state, proj_ops); });
            } else if (e.kind == KIND_AREA_EFFECT) {
                from_callback([&] { AreaEffectOps::on_registered(st->areas[e.slot].state, area_ops); });
            }
        }
    }

    // ------------------------------------------------------------------------
    // Pre-pass, Component Passes, Post-hooks & Client-17 12-Step Tick Loop
    // Ported from crforge core/src/main/java/org/crforge/core/battle/{EntityHolder,HolderPasses}.java @ c82e2d0f
    // ------------------------------------------------------------------------
    void register_candidates_for_slot(int16_t slot, bool from_live_present) noexcept {
        CharacterSlot& c = st->characters[slot];
        int32_t my_team = c.side & 1;
        c.registered_tower_count = 0;
        c.seed_tower_id = INVALID_ENTITY_ID;
        for (int32_t i = 0; i < ws.present_count; ++i) {
            int16_t os = ws.present_slots[i];
            const CharacterSlot& other = st->characters[os];
            if (!other.is_tower) continue;
            if (from_live_present && other.left) continue;
            if ((other.side & 1) == my_team) continue;
            const UnitRow& ou = eng.tables_->units[static_cast<size_t>(other.unit_id)];
            if (ou.king) {
                c.seed_tower_id = other.id;
            } else if (ou.summoner_tower) {
                if (c.registered_tower_count < SelectionChain::MAX_REGISTERED_TOWERS) {
                    c.registered_tower_ids[c.registered_tower_count++] = other.id;
                }
            }
        }
    }

    void pre_pass() noexcept {
        ++st->pre_passes;
        ws.present_count = 0;
        ws.live_area_count = 0;
        int32_t side_king[2] = {INVALID_ENTITY_ID, INVALID_ENTITY_ID};
        int32_t side_princess[2][SelectionChain::MAX_REGISTERED_TOWERS] = {};
        int32_t side_princess_count[2] = {0, 0};
        ws.side_king_tv[0] = nullptr;
        ws.side_king_tv[1] = nullptr;
        ws.side_princess_count[0] = 0;
        ws.side_princess_count[1] = 0;

        for (int32_t i = 0; i < ws.snapshot_count; ++i) {
            const EntityRef& er = ws.snapshot[i];
            if (er.kind == KIND_CHARACTER) {
                CharacterSlot& c = st->characters[er.slot];
                c.prev_x = c.x;
                c.prev_y = c.y;
                c.prev_z = c.z;
                sync_slot_to_views(er.slot);
                ws.present_slots[ws.present_count] = er.slot;
                ws.overlay_ptrs[ws.present_count] = &ws.grid_views[er.slot];
                ws.present_target_ptrs[ws.present_count] = &ws.target_views[er.slot];
                ++ws.present_count;
                if (c.is_tower) {
                    int32_t team = c.side & 1;
                    const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
                    if (u.king) {
                        side_king[team] = c.id;
                        ws.side_king_tv[team] = &ws.target_views[er.slot];
                    } else if (u.summoner_tower && side_princess_count[team] < SelectionChain::MAX_REGISTERED_TOWERS) {
                        int32_t idx = side_princess_count[team]++;
                        side_princess[team][idx] = c.id;
                        ws.side_princess_tv[team][idx] = &ws.target_views[er.slot];
                        ws.side_princess_count[team] = side_princess_count[team];
                    }
                }
            } else if (er.kind == KIND_AREA_EFFECT) {
                ws.live_area_ptrs[ws.live_area_count++] = &st->areas[er.slot].state;
            }
        }
        // O(N) tower candidate assignment for every present character/tower
        for (int32_t i = 0; i < ws.present_count; ++i) {
            CharacterSlot& c = st->characters[ws.present_slots[i]];
            int32_t enemy = (c.side & 1) ^ 1;
            c.seed_tower_id = side_king[enemy];
            int32_t pc = side_princess_count[enemy];
            c.registered_tower_count = pc;
            for (int32_t k = 0; k < pc; ++k) {
                c.registered_tower_ids[k] = side_princess[enemy][k];
            }
        }
        // Post-pass clears the index. A disrupted step may leave entries.
        if (ws.spatial_index.populated) ws.spatial_index.clear();
        for (int32_t i = 0; i < ws.present_count; ++i) {
            ws.spatial_index.insert_unique_slot(&ws.grid_views[ws.present_slots[i]], ws.present_slots[i]);
        }
        // Rebuild DeflectionIndex
        if (ws.live_area_count > 0) {
            ws.deflection_index.index_deflectors(
                *eng.tables_, ws.live_area_ptrs, ws.live_area_count,
                ws.spatial_index.width, ws.spatial_index.high);
        } else {
            ws.deflection_index.clear();
        }
        // Build FootprintOverlay
        FootprintOverlay::build_overlay(st->grid, ws.overlay_ptrs, ws.present_count);
        st->grid.copy_change_flags();
        // TargetLocks pre-pass
        if (st->locks_created) {
            auto alive_fn = [](void* ctx, int32_t id) noexcept -> bool {
                auto* self = static_cast<BattleStepContext*>(ctx);
                EntityRef ref{};
                if (!self->find_entity_ref_live(id, ref)) return false;
                if (ref.kind == KIND_CHARACTER) return self->st->characters[ref.slot].alive;
                return true;
            };
            st->locks.pre_pass(+alive_fn, this);
        }
    }

    void pre_hook_character(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        // 1. Recompute tags (WorldEntity.java:1809-1813)
        recompute_tags(slot);

        // 2. Fold layer & height pushes (exact port of WorldEntity.java:1952-1990 @ c82e2d0f)
        int32_t base = c.z;
        int32_t total = 0;
        int32_t low = base;
        int32_t high = base;
        for (int32_t i = 0; i < c.height_push_count; ++i) {
            total = wrap_add(total, c.height_pushes[i].height);
            int32_t fl = c.height_pushes[i].floor_height;
            if (fl > high) high = fl;
            else if (fl < low) low = fl;
        }
        c.height_push_count = 0;
        if (c.movement_component && c.movement.jump_sample_count > 0) {
            for (int32_t i = 0; i < c.movement.jump_sample_count; ++i) {
                total = wrap_add(total, c.movement.jump_heights[i]);
                int32_t fl = c.movement.jump_absolute_heights[i];
                if (fl > high) high = fl;
                else if (fl < low) low = fl;
            }
            c.movement.clear_jump_samples();
        }
        int32_t hi_lim = wrap_sub(high, base);
        int32_t lo_lim = wrap_sub(low, base);
        int32_t clamped = total < hi_lim ? total : hi_lim;
        if (clamped < lo_lim) clamped = lo_lim;
        c.height_offset = clamped;
        if (c.layered || (c.flags & (eng.entity_flags_.force_is_air | eng.entity_flags_.force_is_ground)) != 0) {
            // Exact port of WorldEntity.java:2005-2016 (layerAir)
            const bool f_air = (c.flags & eng.entity_flags_.force_is_air) != 0;
            const bool f_gnd = (c.flags & eng.entity_flags_.force_is_ground) != 0;
            if (f_air && f_gnd) c.air = (c.z_total() > 0);
            else if (f_air || f_gnd) c.air = f_air;
            else c.air = (u.flying_height > 0);
        }

        // Sync fields mutated by steps 1-2 BEFORE flushing target_queue, because
        // pull_from_combat() reads cv.pending_flags back into c.pending_flags.
        // Exact port of WorldEntity.java:1915-2040 (preHook writes flags/pendingFlags/height/air to view before flushing targetQueue).
        {
            GridEntity& gv = ws.grid_views[slot];
            CombatEntityView& cv = ws.combat_views[slot];
            move::MoveEntity& mv = ws.move_views[slot];
            gv.flags = cv.flags = mv.flags = c.flags;
            gv.pending_flags = cv.pending_flags = mv.pending_flags = c.pending_flags;
            gv.height_offset = cv.height_offset = mv.height_offset = c.height_offset;
            gv.air = cv.air = mv.air = c.air;
        }

        // 3. Flush target queue (if character & targeting active)
        if (!c.is_tower && c.target_queue_count > 0 && c.is_active(SLOT_TARGETING)) {
            int16_t taken = -1;
            for (int32_t i = 0; i < c.target_queue_count; ++i) {
                if (c.target_queue[i].priority >= 1) {
                    int16_t ts = find_char_slot_live(c.target_queue[i].entity_id);
                    if (ts >= 0) taken = ts;
                }
            }
            c.target_queue_count = 0;
            if (taken >= 0) {
                setup_selection_chain(slot);
                SelectionQueries sq = ws.selection_chains[slot].as_selection_queries();
                ReferenceSetter::set_reference(c.targeting, &ws.target_views[taken], false, false, true, &sq, ws.selection_chains[slot].outcome);
                c.targeting.skip_selection_next_visit = true;
                pull_from_combat(slot);
            }
        }
    }

    void visit_targeting(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        if (!c.is_tower) {
            if (c.state == GridEntityState::DEPLOYING || c.state == GridEntityState::WAITING_TO_DEPLOY) {
                return;
            }
            c.targeting.route_leads_away = (c.movement.route_leads_away != 0);
        }
        sync_combat_view_dynamic(slot);
        bind_targeting_references(slot);
        setup_selection_chain(slot);
        SelectionChain& sc = ws.selection_chains[slot];
        sc.begin_tick();

        MovementView mv{};
        MovementView* mv_ptr = nullptr;
        int32_t orig_dash_time_ms = 0;
        if (!c.is_tower && c.movement_component && c.is_active(SLOT_MOVEMENT)) {
            mv.pushback_in_flight = c.movement.pushback_in_flight;
            mv.block_countdown = c.movement.block_countdown;
            mv.attack_pushback = c.movement.attack_pushback;
            mv.dash_time_ms = c.movement.dash_time_ms;
            orig_dash_time_ms = mv.dash_time_ms;
            mv_ptr = &mv;
        }

        TargetingQueries& tq = tq_cache_[slot];
        tq.attack_timers_held = st->match_ended;
        tq.building_keeps_attacking = sc.building_keeps_attacking;
        tq.scale_time_step_fn = (c.buffs.count > 0) ? tq_scale_time_fn_ : nullptr;
        tq.dash_range_reached_fn = (c.targeting.config->dash_cooldown > 0) ? tq_dash_range_fn_ : nullptr;
        const int8_t prev_skip_team = spatial_adapter_ctx_.skip_team;
        spatial_adapter_ctx_.skip_team = (c.side == pathfinding_globals::NEUTRAL_SIDE)
            ? int8_t{-2} : static_cast<int8_t>(c.side & 1);
        TargetingVisit::targeting_visit(c.targeting, ws.combat_views[slot], mv_ptr, tq, sc.outcome);
        spatial_adapter_ctx_.skip_team = prev_skip_team;
        if (mv_ptr != nullptr) {
            if (mv.dash_time_ms != orig_dash_time_ms) {
                c.movement.dash_time_ms = mv.dash_time_ms;
            }
        }
        pull_from_combat(slot);
        if (sc.outcome.resume_requested) {
            if (c.is_tower) {
                resume_tower(slot);
            } else {
                resume_character(slot);
            }
        }
    }

    void refresh_movement(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        c.moved_since_copy = (c.x != c.prev_x || c.y != c.prev_y);
        ws.grid_views[slot].moved_since_copy = c.moved_since_copy;
        ws.move_views[slot].moved_since_copy = c.moved_since_copy;
    }

    void visit_movement(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        c.speed_budget = 0;
        if (!c.movement_active) return;

        MoveQueryCtx q{};
        init_move_query_ctx(slot, q);
        move::GridView gv = make_grid_view();
        AcceptsSlotCtx rctx{this, slot};

        move::MovementChain chain{};
        chain.component = &c.movement;
        chain.owner = &ws.move_views[slot];
        chain.grid = &gv;
        chain.config = &eng.movement_configs_[static_cast<size_t>(c.unit_id)];
        chain.globals = &eng.move_globals_;
        chain.reference = q.has_reference ? &q.ref_point : nullptr;
        chain.neighbours = move::NeighbourQuery{&q, &mq_neighbours_near, &mq_other_objects_near, &mq_neighbours_release};
        chain.queries = move::MovementQueries{&q, &move_query_ops()};
        chain.requests = make_move_requests(rctx);
        chain.markers = nullptr;

        if (c.parent_id != INVALID_ENTITY_ID) {
            int16_t ps = find_char_slot_live_or_pending(c.parent_id);
            if (ps >= 0) {
                const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
                const UnitRow& pu = eng.tables_->units[static_cast<size_t>(st->characters[ps].unit_id)];
                move::AttachedParent ap{&ws.move_views[ps], c.attach_angle};
                move::MovementConfig rcfg = move::MovementConfig::for_rider(
                    u.spawn_angle_shift, u.spawn_max_angle, u.spawn_attach_max_rotation, u.flying_height);
                move::MovementConfig pcfg = move::MovementConfig::for_parent(pu.spawn_radius);
                move::MovementVisit::movement_visit(
                    c.movement, ws.move_views[slot], &ap, rcfg, &pcfg, chain.queries, false, chain);
                pull_from_move(slot);
                return;
            }
        }

        move::MovementVisit::movement_visit(
            c.movement, ws.move_views[slot], nullptr, *chain.config, nullptr, chain.queries, false, chain);
        c.speed_budget = q.last_speed_budget;
        pull_from_move(slot);
        c.charged = (c.movement.charge_progress >= move::MovementState::CHARGE_COMPLETE);
    }

    void visit_hit_points(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        st->hit_queue.queued_total_start[slot] = st->hit_queue.hit_count;
        if (c.is_tower) return;

        if (c.hp.shield >= 1) {
            c.pending_flags |= eng.entity_flags_.has_shield;
        }
        if (c.hp.hit_points < 1
            || c.state == GridEntityState::DEPLOYING
            || c.state == GridEntityState::WAITING_TO_DEPLOY
            || c.state == GridEntityState::SPAWN_PATHFIND) {
            return;
        }
        if (c.hp.decay()) {
            if (eng.cov != nullptr && c.building && !c.is_tower) ++eng.cov->building_decay_death;
            refresh_hit_points(slot);
            run_death(slot, INVALID_ENTITY_ID, INVALID_ENTITY_ID);
        } else {
            refresh_hit_points(slot);
        }
    }

    move::StateQueries build_state_queries(int16_t slot, AcceptsSlotCtx& qctx) noexcept {
        CharacterSlot& c = st->characters[slot];
        qctx = AcceptsSlotCtx{this, slot};
        move::StateQueries sq = move::StateQueries::for_unit_with_route(c.side & 1);
        sq.may_hold_route = c.movement_component;
        sq.has_hit_points = c.has_hit_points;
        sq.scaled_deploy_step_ms = (c.is_tower || c.buffs.count == 0) ? DEPLOY_STEP_MS : buff_speed(c, DEPLOY_STEP_MS);
        sq.ctx = &qctx;
        if (!c.is_tower) {
            const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
            sq.ability_trigger_ready_fn = [](void* ctx) noexcept -> bool {
                auto* a = static_cast<AcceptsSlotCtx*>(ctx);
                return a->self->ability_gate(a->slot);
            };
            if (u.buff_when_not_attacking_id != INVALID_ROW_INDEX) {
                sq.not_attacking_fn = [](void* ctx) noexcept {
                    auto* a = static_cast<AcceptsSlotCtx*>(ctx);
                    a->self->pull_from_move(a->slot);
                    a->self->not_attacking_section(a->slot);
                };
            }
            sq.kamikaze_drain_fn = [](void* ctx) noexcept {
                auto* a = static_cast<AcceptsSlotCtx*>(ctx);
                a->self->kamikaze_drain_step(a->slot);
            };
            sq.deploy_end_visit_fn = [](void* ctx) noexcept {
                auto* a = static_cast<AcceptsSlotCtx*>(ctx);
                a->self->pull_from_move(a->slot);
                // CharacterEntity.java:3591: deployEndVisit uses isActive(TARGETING_SLOT)
                a->self->run_combat_gate(a->slot, a->self->st->characters[a->slot].is_active(SLOT_TARGETING));
                if (a->self->st->characters[a->slot].is_active(SLOT_TARGETING)) {
                    a->self->visit_targeting(a->slot);
                }
            };
            sq.hide_fn = [](void* ctx) noexcept {
                auto* a = static_cast<AcceptsSlotCtx*>(ctx);
                a->self->pull_from_move(a->slot);
                a->self->hide_visit(a->slot);
            };
            sq.ability_effect_fn = [](void* ctx) noexcept {
                auto* a = static_cast<AcceptsSlotCtx*>(ctx);
                a->self->pull_from_move(a->slot);
                a->self->ability_fired(a->slot);
            };
            sq.cast_orientation_fn = [](void* ctx) noexcept {
                auto* a = static_cast<AcceptsSlotCtx*>(ctx);
                // Exact port of EntityStateVisit.java:180-181, 219-227: preserve move_views mutations
                // (pending_damage_duration_ms decrement & CASTING_ABILITY pending_flag) before cast_orient syncs views.
                a->self->pull_from_move(a->slot);
                a->self->cast_orient(a->slot);
            };
            sq.landing_end_fn = [](void* ctx) noexcept {
                auto* a = static_cast<AcceptsSlotCtx*>(ctx);
                CharacterSlot& oc = a->self->st->characters[a->slot];
                if (oc.is_active(SLOT_TARGETING)) {
                    const UnitRow& u = a->self->eng.tables_->units[static_cast<size_t>(oc.unit_id)];
                    oc.targeting.clear_attack();
                    oc.targeting.load_timer_ms = u.load_time_ms;
                }
            };
        }
        return sq;
    }

    void resume_character(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        sync_slot_to_views(slot);
        AcceptsSlotCtx qctx{};
        move::StateQueries sq = build_state_queries(slot, qctx);
        AcceptsSlotCtx sctx{this, slot};
        move::StateSetter setter{&sctx, [](void* ctx, move::MoveEntity& /*e*/, int32_t ns) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            a->self->pull_from_move(a->slot);
            a->self->set_entity_state(a->slot, ns);
        }};
        move::ResumeHelper::resume(
            ws.move_views[slot], eng.state_visit_configs_[static_cast<size_t>(c.unit_id)], sq, nullptr, setter);
        pull_from_move(slot);
    }

    void resume_tower(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        sync_slot_to_views(slot);
        AcceptsSlotCtx qctx{};
        move::StateQueries sq = build_state_queries(slot, qctx);
        AcceptsSlotCtx sctx{this, slot};
        move::StateSetter setter{&sctx, [](void* ctx, move::MoveEntity& /*e*/, int32_t ns) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            a->self->pull_from_move(a->slot);
            a->self->set_entity_state(a->slot, ns);
        }};
        move::ResumeHelper::resume(
            ws.move_views[slot], eng.state_visit_configs_[static_cast<size_t>(c.unit_id)], sq, nullptr, setter);
        pull_from_move(slot);
    }

    void not_attacking_section(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (u.buff_when_not_attacking_id == INVALID_ROW_INDEX) return;
        // Exact port of CharacterEntity.java:842-878 @ c82e2d0f
        if (c.state == GridEntityState::ATTACKING) {
            if (buff_carries_id(c, u.buff_when_not_attacking_id) && c.not_attacking_ms >= 1) {
                c.not_attacking_ms = wrap_sub(c.not_attacking_ms, TICK_MS);
                if (c.not_attacking_ms <= 0) {
                    c.not_attacking_ms = 0;
                    for (int32_t i = c.buffs.count - 1; i >= 0; --i) {
                        const BuffInstanceState& binst = c.buffs.at(st->buff_pool, i);
                        if (binst.buff_id == u.buff_when_not_attacking_id
                            && binst.parent_id == INVALID_ENTITY_ID) {
                            remove_buff_at(slot, i, true);
                        }
                    }
                }
            }
            return;
        }
        bind_targeting_references(slot);
        const TargetView* ref = c.is_active(SLOT_TARGETING) ? c.targeting.reference : nullptr;
        if (ref != nullptr) {
            bool in_reach = u.buff_when_not_attacking_use_attack_range
                ? RangeTest::reference_in_range(c.targeting, *ref, 0)
                : RangeTest::touch(c.targeting, *ref);
            if (in_reach) return;
        }
        if (buff_carries_id(c, u.buff_when_not_attacking_id)) return;
        if (c.not_attacking_ms > 0 || c.delay == 0) {
            c.not_attacking_ms = wrap_sub(c.not_attacking_ms, TICK_MS);
            if (c.not_attacking_ms <= 0) {
                c.not_attacking_ms = 0;
                apply_buff(slot, u.buff_when_not_attacking_id, 180000, c.packed_level, c.id, c.side, INVALID_ENTITY_ID);
            }
        }
    }

    void kamikaze_drain_step(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (u.kamikaze_time_ms < 1 || !c.kamikaze_hit_ended || !c.has_hit_points) return;
        int32_t visits = fixed::div(u.kamikaze_time_ms, TICK_MS);
        int32_t share = fixed::div_or_zero(c.hp.maximum, visits);
        queue_kamikaze_drain(slot, static_cast<uint32_t>(share) > 1u ? share : 1);
    }

    void hide_visit(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        int32_t step = buff_speed(c, TICK_MS);
        move::HideEffectLog effects{};
        int32_t after = move::HideHandler::visit(
            c.timers.hide_counter_ms, c.state, step,
            u.hides_when_not_attacking != 0, u.hide_time_ms, u.up_time_ms,
            u.building != 0, &effects);
        c.timers.hide_counter_ms = after;
        for (int32_t i = 0; i < effects.count; ++i) {
            int32_t aid = (effects.items[i] == move::HideEffect::Hide)
                ? u.on_disappear_action_id : u.on_appear_action_id;
            if (aid != INVALID_ROW_INDEX) {
                if (ActionHolder* ah = get_or_create_action_holder(c.id)) {
                    ah->schedule(action_env, aid, ACTION_OWN_DELAY, false, c.id);
                }
            }
        }
    }

    void collect_elixir(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (u.mana_collect_amount <= 0 || !st->has_match) return;
        int32_t period = u.mana_generate_time_ms;
        c.collector_timer_ms = wrap_add(c.collector_timer_ms, fixed::div(buff_spawn_rate(c), 2));
        if (c.collector_timer_ms < period) return;
        int32_t amount = u.mana_collect_amount;
        MatchSide& ms = st->match.sides[c.side & 1];
        if (amount + ms.whole_elixir() > st->match.max_mana) {
            if (c.collector_timer_ms > period) c.collector_timer_ms = period;
            return;
        }
        c.collector_timer_ms = wrap_sub(c.collector_timer_ms, period);
        if (events) events->harvest(c.side & 1, c.unit_id);
        ms.add(amount * ELIXIR_SCALE, st->match.max_mana);
    }

    void spawner_visit(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        int32_t interval = u.spawn_interval_ms;
        int32_t pause = u.spawn_pause_time_ms;
        int32_t limit = u.spawn_limit;
        if (limit >= 1 && c.spawns_left <= 0 && u.destroy_at_limit && !c.destroyed_at_limit) {
            c.destroyed_at_limit = true;
        }
        bool due = (c.spawns_left > 0) ? (interval + pause >= 1) : (limit <= 0 && interval + pause > 0);
        if (u.spawn_character_unit_id == INVALID_ROW_INDEX || !due) return;
        if ((c.flags & eng.entity_flags_.no_summon) == 0) {
            c.spawn_timer = wrap_sub(c.spawn_timer, fixed::div(buff_spawn_rate(c), 2));
        }
        if (c.spawn_timer > 0) return;
        int32_t number = u.spawn_number;
        int32_t count = (interval != 0) ? 1 : number;
        int32_t radius = (interval != 0) ? 0 : u.spawn_radius;
        int32_t row_uid = u.spawn_character_unit_id;
        if (c.spawn_row_turn == 1 && u.spawn_character2_unit_id != INVALID_ROW_INDEX) row_uid = u.spawn_character2_unit_id;
        else if (c.spawn_row_turn == 2 && u.spawn_character3_unit_id != INVALID_ROW_INDEX) row_uid = u.spawn_character3_unit_id;

        live_spawn(slot, row_uid, count, radius);
        if (limit >= 1) c.spawns_left--;
        c.spawn_wave_made += count;
        int32_t next = 0;
        if (c.spawn_wave_made < number) {
            next = interval;
        } else {
            c.spawn_wave_made = 0;
            int32_t rows = 1 + (u.spawn_character2_unit_id != INVALID_ROW_INDEX ? 1 : 0)
                             + (u.spawn_character3_unit_id != INVALID_ROW_INDEX ? 1 : 0);
            c.spawn_row_turn = (c.spawn_row_turn + 1) % rows;
            next = pause;
        }
        int32_t nt = wrap_add(c.spawn_timer, next);
        c.spawn_timer = nt > 1 ? nt : 1;
    }

    void live_spawn(int16_t spawner_slot, int32_t child_uid, int32_t count, int32_t radius, bool link_chain = false, int32_t required_id = INVALID_ENTITY_ID) noexcept {
        CharacterSlot& sp = st->characters[spawner_slot];
        const UnitRow& cu = eng.tables_->units[static_cast<size_t>(child_uid)];
        const RarityTable& crt = eng.rarity_table(cu.rarity_id);
        int32_t level = PackedLevel::level(PackedLevel::pack(sp.packed_level, crt));
        struct PassCtx { const CellMapView* map; int32_t r; };
        PassCtx pctx{&eng.cell_map_view_, cu.collision_radius};
        auto pass_fn = [](int32_t px, int32_t py, void* ctx) noexcept -> bool {
            auto* p = static_cast<PassCtx*>(ctx);
            return SpawnPassable::passable(*p->map, px, py, p->r);
        };
        int32_t turn = 0;
        const UnitRow& su = eng.tables_->units[static_cast<size_t>(sp.unit_id)];
        if (radius != 0 && su.spawn_angle_shift != 0) {
            turn = wrap_add(su.spawn_angle_shift, fixed::angle_of_vector(sp.dir_x, sp.dir_y));
        }
        for (int32_t i = 0; i < count; ++i) {
            Vec2i pos{sp.x, sp.y};
            SpawnPlacement::position(
                sp.x, sp.y, i, count, false, radius, turn,
                wrap_add(su.collision_radius, cu.collision_radius),
                sp.side & 1, eng.tile_map_.width * TileMap::CELL_UNITS,
                +pass_fn, &pctx, pos);
            int32_t mx = arena_inset(pos.x, eng.tile_map_.width);
            int32_t my = arena_inset(pos.y, eng.tile_map_.height);
            int16_t cslot = create_character(child_uid, sp.side, mx, my, level, -1, -1, true);
            if (cslot < 0) continue;
            CharacterSlot& child = st->characters[cslot];
            child.cast_id = sp.cast_id;
            // Exact port of CharacterEntity.java:1013-1015 (startDeploying) @ c82e2d0f
            if (su.spawn_character_with_deploy) {
                set_entity_state(cslot, GridEntityState::DEPLOYING);
            }
            if (sp.is_clone) {
                child.is_clone = true;
                if (child.has_hit_points) { child.hp.hit_points = 1; child.hp.maximum = 1; }
            }
            child.start_on_admission = true;
            int32_t cid = holder_add_registered(KIND_CHARACTER, cslot, required_id);
            if (link_chain) {
                // Exact port of CharacterEntity.java:2047-2055 (linkSpawnIntoChain)
                child.chained = true;
                child.chain_prev_id = sp.id;
                child.chain_next_id = sp.chain_next_id;
                if (sp.chain_next_id != INVALID_ENTITY_ID) {
                    int16_t old_next = find_char_slot_live_or_pending(sp.chain_next_id);
                    if (old_next >= 0) st->characters[old_next].chain_prev_id = cid;
                }
                sp.chain_next_id = cid;
            }
            if (sp.action_holder_idx >= 0) {
                st->action_holders[sp.action_holder_idx].child_spawned(st->action_storage, cid);
            }
        }
    }

    void morph_character(int16_t old_slot) noexcept {
        CharacterSlot& old = st->characters[old_slot];
        const UnitRow& ou = eng.tables_->units[static_cast<size_t>(old.unit_id)];
        int32_t morph_uid = ou.spawn_pathfind_morph_unit_id;
        if (morph_uid == INVALID_ROW_INDEX) return;
        int16_t mslot = create_character(morph_uid, old.side, old.x, old.y, PackedLevel::level(old.packed_level), old.lane, -1, false);
        if (mslot < 0) return;
        CharacterSlot& made = st->characters[mslot];
        made.state = GridEntityState::STANDING;
        made.deploy_countdown = 0;
        made.dir_x = old.dir_x;
        made.dir_y = old.dir_y;
        made.cast_id = old.cast_id;
        made.deploy_index = old.deploy_index;
        if (made.has_hit_points && old.has_hit_points && old.hp.maximum > 0) {
            int32_t share = fixed::div(wrap_mul(old.hp.hit_points, 100000), old.hp.maximum);
            int32_t rescaled = fixed::div(wrap_mul(made.hp.maximum, share), 100000);
            made.hp.hit_points = rescaled >= 1 ? rescaled : 1;
            refresh_hit_points(mslot);
        }
        made.pending_damage_amount = wrap_add(made.pending_damage_amount, old.pending_damage_amount);
        made.pending_damage_duration_ms = old.pending_damage_duration_ms;
        old.morphed = true;
        made.start_on_admission = true;
        holder_add_registered(KIND_CHARACTER, mslot);
        set_entity_state(mslot, GridEntityState::DEPLOYING);
    }

    void post_hook_character(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];

        // Bind follow target pointer if any (e.g. hook projectile)
        c.timers.follow_target = move::FollowedObject{};
        Vec2i follow_pos_storage{};
        if (c.follow_target_id != INVALID_ENTITY_ID) {
            int16_t ps = find_proj_slot_live_or_pending(c.follow_target_id);
            if (ps >= 0) {
                follow_pos_storage = Vec2i{st->projectiles[ps].state.x, st->projectiles[ps].state.y};
                c.timers.follow_target = move::FollowedObject{
                    &follow_pos_storage,
                    [](const void* ctx) noexcept -> Vec2i { return *static_cast<const Vec2i*>(ctx); }
                };
            }
        }

        if (c.is_tower) {
            if (u.king && st->has_match) {
                if (events) events->clock(c.side & 1, st->match.timeline.full_bar_ms,
                                          st->match.timeline.next_card_cooldown_ms);
                st->match.king_visit(c.side & 1);
            }
            sync_move_view_dynamic(slot);
            AcceptsSlotCtx qctx{};
            move::StateQueries sq = build_state_queries(slot, qctx);
            AcceptsSlotCtx sctx{this, slot};
            move::StateSetter setter{&sctx, [](void* ctx, move::MoveEntity& /*e*/, int32_t ns) noexcept {
                auto* a = static_cast<AcceptsSlotCtx*>(ctx);
                a->self->pull_from_move(a->slot);
                a->self->set_entity_state(a->slot, ns);
            }};
            move::EntityStateVisit::state_visit(
                ws.move_views[slot], c.timers, nullptr,
                eng.state_visit_configs_[static_cast<size_t>(c.unit_id)],
                move::StateVisitGlobals::standard(), sq, nullptr, setter);
            pull_from_move(slot);
            run_combat_gate(slot, c.is_active(SLOT_TARGETING));
            if (c.holding_fire) {
                c.set_active(SLOT_TARGETING, false);
                c.targeting.targeting_component_active = false;
            }
            return;
        }

        sync_move_view_dynamic(slot);
        AcceptsSlotCtx qctx{};
        move::StateQueries sq = build_state_queries(slot, qctx);
        AcceptsSlotCtx sctx{this, slot};
        move::StateSetter setter{&sctx, [](void* ctx, move::MoveEntity& /*e*/, int32_t ns) noexcept {
            auto* a = static_cast<AcceptsSlotCtx*>(ctx);
            a->self->pull_from_move(a->slot);
            a->self->set_entity_state(a->slot, ns);
        }};
        ws.marker_log.clear();
        move::EntityStateVisit::state_visit(
            ws.move_views[slot], c.timers,
            c.movement_component ? &c.movement : nullptr,
            eng.state_visit_configs_[static_cast<size_t>(c.unit_id)],
            move::StateVisitGlobals::standard(), sq, &ws.marker_log, setter);
        pull_from_move(slot);

        const uint8_t mf = ws.marker_log.flags;
        if (mf & move::MarkerLog::FLAG_REMOVE) death_at_removal(slot);
        if (mf & move::MarkerLog::FLAG_ELIXIR) collect_elixir(slot);
        if (mf & move::MarkerLog::FLAG_MORPH) morph_character(slot);
        if (mf & move::MarkerLog::FLAG_SPAWNER) spawner_visit(slot);
        if (ws.marker_log.last_is_visit_tail) {
            state_tail_gate(slot);
        }
    }

    void pending_pass(int32_t phase) noexcept {
        if (st->action_storage.pending_active == 0) return;
        st->holder.in_pending_pass = true;
        for (int32_t i = 0; i < ws.snapshot_count; ++i) {
            if (ActionHolder* ah = existing_action_holder(ws.snapshot[i])) {
                ah->pending_pass(action_env, phase);
            }
        }
        st->holder.in_pending_pass = false;
    }

    // THE EXACT CLIENT-17 12-STEP TICK LOOP!
    void tick_holder(int32_t tick) {
        st->holder.ticking = true;
        st->holder.pending_passes_done = false;

        // Step 1: Opening cleanup & admission
        holder_cleanup();

        // Step 2: Snapshot live entities (already sorted by ascending id)
        ws.snapshot_count = st->holder.live_count;
        std::memcpy(ws.snapshot, st->holder.live, sizeof(EntityRef) * static_cast<size_t>(ws.snapshot_count));

        // Step 3: Pre-pass (begin_tick, register_candidates, SpatialIndex, DeflectionIndex, FootprintOverlay, TargetLocks)
        pre_pass();

        // Step 4: Pre-hook (recompute_tags, fold_layer, target_queue flush)
        for (int32_t i = 0; i < ws.present_count; ++i) {
            pre_hook_character(ws.present_slots[i]);
        }

        // Step 5: Phase-1 pending actions (POST_TICK_INIT)
        pending_pass(ACTION_PHASE_POST_TICK_INIT);

        // Step 6: Component passes 0, 1, 2, 3 (outer = slot, inner = snapshot)
        for (int32_t i = 0; i < ws.present_count; ++i) {
            int16_t s = ws.present_slots[i];
            if (st->characters[s].is_active(SLOT_TARGETING)) {
                visit_targeting(s);
            }
        }
        for (int32_t i = 0; i < ws.present_count; ++i) {
            int16_t s = ws.present_slots[i];
            if (st->characters[s].movement_component) {
                refresh_movement(s);
                if (st->characters[s].is_active(SLOT_MOVEMENT)) {
                    visit_movement(s);
                }
            }
        }
        for (int32_t i = 0; i < ws.present_count; ++i) {
            int16_t s = ws.present_slots[i];
            if (st->characters[s].has_hit_points && st->characters[s].is_active(SLOT_HIT_POINTS)) {
                visit_hit_points(s);
            }
        }
        for (int32_t i = 0; i < ws.present_count; ++i) {
            int16_t s = ws.present_slots[i];
            if (st->characters[s].is_active(SLOT_BUFFS)) {
                visit_buffs(s);
            }
        }

        // Step 7: Running actions (run_pass)
        st->holder.run_pass_tick = tick;
        for (int32_t i = 0; i < ws.snapshot_count; ++i) {
            if (ActionHolder* ah = existing_action_holder(ws.snapshot[i])) {
                if (ah->running_count) ah->run_pass(action_env, tick);
                else ah->last_tick = tick;
            }
        }

        // Step 8: Phase-2 pending actions (POST_COMPONENT_TICK)
        pending_pass(ACTION_PHASE_POST_COMPONENT_TICK);

        // Step 9: Post-hooks (Character/Tower stateVisit + kingVisit, Projectile flight, AreaEffect postHook)
        for (int32_t i = 0; i < ws.snapshot_count; ++i) {
            const EntityRef& er = ws.snapshot[i];
            if (er.kind == KIND_CHARACTER) {
                post_hook_character(er.slot);
            } else if (er.kind == KIND_PROJECTILE) {
                int32_t def_before = st->projectiles[er.slot].state.deflections;
                ProjectileFlight::fly(st->projectiles[er.slot].state, proj_ops);
                if (eng.cov != nullptr && st->projectiles[er.slot].state.deflections > def_before) {
                    eng.cov->projectile_deflected +=
                        static_cast<uint64_t>(st->projectiles[er.slot].state.deflections - def_before);
                }
            } else if (er.kind == KIND_AREA_EFFECT) {
                AreaEffectOps::post_hook(st->areas[er.slot].state, area_ops);
            }
        }

        // Step 10: Client-17 repeat loop: HitQueue drain + Phase-3 pending actions
        do {
            drain_hit_queue();
            pending_pass(ACTION_PHASE_POST_GAME_OBJECT_TICK);
        } while (st->hit_queue.has_queued_damage_or_healing());

        // Step 11: Post-pass (TargetLocks, CellGrid swap, clear indices)
        st->holder.pending_passes_done = true;
        if (st->locks_created) {
            st->locks.post_pass();
        }
        st->grid.swap();
        ws.spatial_index.clear();
        ws.deflection_index.clear();

        // Step 12: Client-17 (actionCountdownBeforeCleanup = true)
        // First end_of_tick() on live entities, THEN closing cleanup!
        if (st->action_storage.pending_active) {
            for (int32_t i = 0; i < st->holder.live_count; ++i) {
                if (ActionHolder* ah = existing_action_holder(st->holder.live[i])) {
                    ah->end_of_tick(st->action_storage);
                }
            }
        }
        holder_cleanup();
        st->holder.ticking = false;
    }

    // ------------------------------------------------------------------------
    // Ability & Champion Controller Helpers
    // Ported from crforge core/src/main/java/org/crforge/core/battle/unit/{ChampionController,AbilityCommand,CharacterEntity}.java @ c82e2d0f
    // ------------------------------------------------------------------------
    bool champion_slot_follows(const ChampionSlotState& cs, int32_t side, const CharacterSlot& u) const noexcept {
        if (cs.champion_unit_id == INVALID_ROW_INDEX || u.is_tower) return false;
        if (u.side != side || u.deploy_index != cs.deploy_index || u.is_clone) return false;
        const UnitRow& ur = eng.tables_->units[static_cast<size_t>(u.unit_id)];
        const UnitRow& cr = eng.tables_->units[static_cast<size_t>(cs.champion_unit_id)];
        return ur.ability_id != INVALID_ROW_INDEX && ur.ability_id == cr.ability_id;
    }

    bool followed_by_controller(int16_t slot) const noexcept {
        const CharacterSlot& c = st->characters[slot];
        int32_t s = c.side & 1;
        for (int32_t n = 0; n < 2; ++n) {
            if (st->champion_slots[s][n].active && champion_slot_follows(st->champion_slots[s][n], c.side, c)) {
                return true;
            }
        }
        return false;
    }

    void refresh_champion_slot(int32_t side, int32_t idx) noexcept {
        ChampionSlotState& cs = st->champion_slots[side][idx];
        cs.copy_count = 0;
        if (cs.champion_unit_id == INVALID_ROW_INDEX) return;
        for (int32_t i = st->holder.live_count - 1; i >= 0; --i) {
            const EntityRef& er = st->holder.live[i];
            if (er.kind != KIND_CHARACTER) continue;
            if (champion_slot_follows(cs, side, st->characters[er.slot])) {
                if (cs.copy_count < BW_MAX_CHAMPION_COPIES) {
                    cs.copy_ids[cs.copy_count++] = er.id;
                }
            }
        }
    }

    int32_t compute_champion_slot(int32_t side, int32_t idx) noexcept {
        ChampionSlotState& cs = st->champion_slots[side][idx];
        refresh_champion_slot(side, idx);
        if (cs.override_state != 0) {
            cs.state = cs.override_state;
            return cs.state;
        }
        if (cs.champion_unit_id == INVALID_ROW_INDEX) {
            cs.state = champion_button_state::UNKNOWN;
            return cs.state;
        }
        const UnitRow& cr = eng.tables_->units[static_cast<size_t>(cs.champion_unit_id)];
        const AbilityRow& ab = eng.tables_->abilities[static_cast<size_t>(cr.ability_id)];
        bool short_elixir = st->has_match && st->match.sides[side].whole_elixir() < ab.mana_cost;
        bool pending = false, casting = false, disabled = false;
        for (int32_t i = 0; i < cs.copy_count; ++i) {
            int16_t s = find_char_slot_live(cs.copy_ids[i]);
            if (s < 0) continue;
            const CharacterSlot& u = st->characters[s];
            disabled |= ((u.flags & eng.entity_flags_.ability_disabled) != 0);
            pending |= u.timers.ability_ready;
            casting |= (u.timers.ability_warning_countdown > 0 && u.state == GridEntityState::CASTING);
        }
        if (cs.copy_count == 0) cs.state = champion_button_state::ABSENT;
        else if (cs.charges == 0) cs.state = champion_button_state::ALL_CHARGES_CONSUMED;
        else if (pending) cs.state = champion_button_state::PENDING;
        else if (cs.cooldown_ms > 0) cs.state = champion_button_state::ON_COOLDOWN;
        else if (short_elixir) cs.state = champion_button_state::NOT_ENOUGH_ELIXIR;
        else if (casting) cs.state = champion_button_state::CASTING;
        else if (disabled) cs.state = champion_button_state::DISABLED;
        else cs.state = champion_button_state::READY;
        return cs.state;
    }

    void tick_champion_slot(int32_t side, int32_t idx) noexcept {
        ChampionSlotState& cs = st->champion_slots[side][idx];
        compute_champion_slot(side, idx);
        if (cs.cooldown_ms >= 1 && cs.state != champion_button_state::PENDING) {
            bool paused = false;
            for (int32_t i = 0; i < cs.copy_count; ++i) {
                int16_t s = find_char_slot_live(cs.copy_ids[i]);
                if (s >= 0) paused |= ((st->characters[s].flags & eng.entity_flags_.ability_cooldown_paused) != 0);
            }
            if (!paused) {
                cs.cooldown_ms = (cs.cooldown_ms > TICK_MS ? cs.cooldown_ms : TICK_MS) - TICK_MS;
                if (cs.copy_count > 0 && cs.cooldown_ms == 0 && cs.charges != 0) {
                    cs.state = champion_button_state::READY;
                }
            }
        }
        if (cs.trigger_ms >= 1) {
            if (cs.copy_count == 0) {
                if (st->has_match) {
                    st->match.sides[side].add(cs.paid_mana * ELIXIR_SCALE, st->match.max_mana);
                }
                cs.trigger_ms = 0;
            } else {
                bool any_cast = false;
                for (int32_t i = 0; i < cs.copy_count; ++i) {
                    int16_t s = find_char_slot_live(cs.copy_ids[i]);
                    if (s >= 0) {
                        const CharacterSlot& u = st->characters[s];
                        if ((u.flags & eng.entity_flags_.casting_ability) != 0 || u.state == GridEntityState::CASTING) {
                            any_cast = true;
                            break;
                        }
                    }
                }
                if (any_cast) cs.trigger_ms = wrap_sub(cs.trigger_ms, TICK_MS);
            }
        }
        cs.override_state = 0;
    }

    void champion_slot_ability_paid(int32_t side, int32_t idx, int32_t paid_unit_id) noexcept {
        ChampionSlotState& cs = st->champion_slots[side][idx];
        int16_t us = find_char_slot_live(paid_unit_id);
        if (us < 0 || cs.champion_unit_id == INVALID_ROW_INDEX) return;
        CharacterSlot& unit = st->characters[us];
        if (unit.unit_id != cs.champion_unit_id) return;
        compute_champion_slot(side, idx);
        if (cs.copy_count == 0) return;
        int32_t req_ids[BW_MAX_CHAMPION_COPIES];
        int32_t req_n = cs.copy_count;
        std::memcpy(req_ids, cs.copy_ids, sizeof(int32_t) * static_cast<size_t>(req_n));
        for (int32_t i = 0; i < req_n; ++i) {
            int16_t cs_slot = find_char_slot_live(req_ids[i]);
            if (cs_slot >= 0) request_ability(cs_slot);
        }
        const UnitRow& cr = eng.tables_->units[static_cast<size_t>(cs.champion_unit_id)];
        const AbilityRow& ab = eng.tables_->abilities[static_cast<size_t>(cr.ability_id)];
        cs.paid_mana = ab.mana_cost;
        if (ab.refund_until_delivered || ab.refund_until_group_delivered) {
            cs.trigger_ms = 0;
            unit.undelivered_cost = cs.paid_mana;
            unit.undelivered_group_cost = (ab.refund_until_group_delivered != 0);
        } else {
            cs.trigger_ms = ab.refund_window_ms > 0 ? ab.refund_window_ms : ab.trigger_delay_ms;
        }
        cs.cooldown_ms = cs.cooldown_full_ms;
        if (cs.charges > 0) cs.charges--;
    }

    void champion_card_played(int32_t side, int32_t card_id, int32_t deploy_index) noexcept {
        const CardRow& card = eng.tables_->cards[static_cast<size_t>(card_id)];
        int32_t champ_uid = card.champion_unit_id;
        if (champ_uid == INVALID_ROW_INDEX) return;
        // First check if a slot holds a champion in the same family
        const int32_t* fam = eng.tables_->ids_ptr(card.family_champion_unit_ids);
        bool any_holds = false;
        for (int32_t n = 0; n < 2; ++n) {
            if (st->champion_slots[side][n].champion_unit_id == champ_uid) any_holds = true;
        }
        if (!any_holds && card.family_champion_unit_ids.count > 0) {
            for (int32_t n = 0; n < 2; ++n) {
                ChampionSlotState& cs = st->champion_slots[side][n];
                for (int32_t f = 0; f < card.family_champion_unit_ids.count; ++f) {
                    if (cs.champion_unit_id == fam[f]) {
                        assign_champion_slot(side, n, champ_uid);
                        follow_champion_slot(side, n, deploy_index);
                        return;
                    }
                }
            }
        }
        for (int32_t n = 0; n < 2; ++n) {
            ChampionSlotState& cs = st->champion_slots[side][n];
            if (!cs.active) continue;
            if (cs.allow_dynamic_reassignments || cs.champion_unit_id == INVALID_ROW_INDEX) {
                bool other_has = false;
                for (int32_t m = 0; m < 2; ++m) {
                    if (st->champion_slots[side][m].champion_unit_id == champ_uid) other_has = true;
                }
                if (!other_has) {
                    bool take = (cs.champion_unit_id == INVALID_ROW_INDEX)
                        || (st->champion_slots[side][0].deploy_index > cs.deploy_index)
                        || (st->champion_slots[side][1].deploy_index > cs.deploy_index);
                    if (take) {
                        assign_champion_slot(side, n, champ_uid);
                    }
                }
            }
            if (cs.champion_unit_id == champ_uid && deploy_index > cs.deploy_index) {
                follow_champion_slot(side, n, deploy_index);
            }
        }
    }

    void assign_champion_slot(int32_t side, int32_t idx, int32_t champ_uid) noexcept {
        ChampionSlotState& cs = st->champion_slots[side][idx];
        cs.champion_unit_id = champ_uid;
        if (champ_uid != INVALID_ROW_INDEX) {
            const UnitRow& cr = eng.tables_->units[static_cast<size_t>(champ_uid)];
            if (cr.ability_id != INVALID_ROW_INDEX) {
                cs.cooldown_full_ms = eng.tables_->abilities[static_cast<size_t>(cr.ability_id)].cooldown_ms;
            }
        }
        cs.cooldown_ms = 0;
        cs.deploy_index = -1;
        compute_champion_slot(side, idx);
    }

    void follow_champion_slot(int32_t side, int32_t idx, int32_t deploy_index) noexcept {
        ChampionSlotState& cs = st->champion_slots[side][idx];
        cs.deploy_index = deploy_index;
        cs.cooldown_ms = 0;
        const UnitRow& cr = eng.tables_->units[static_cast<size_t>(cs.champion_unit_id)];
        int32_t max_ch = cr.ability_id != INVALID_ROW_INDEX
            ? eng.tables_->abilities[static_cast<size_t>(cr.ability_id)].max_charges : 0;
        cs.charges = max_ch > 0 ? max_ch : -1;
        cs.state = champion_button_state::DEPLOYING;
    }

    bool ability_has_effect(const AbilityRow& ab) const noexcept {
        return ab.buff_id != INVALID_ROW_INDEX
            || ab.area_effect_id != INVALID_ROW_INDEX
            || ab.on_activation_action_id != INVALID_ROW_INDEX
            || ab.switch_lanes != 0
            || ab.activation_spawn_character_unit_id != INVALID_ROW_INDEX;
    }

    bool ability_gate(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (u.ability_id == INVALID_ROW_INDEX || !c.is_active(SLOT_TARGETING)) return false;
        if (c.state >= GridEntityState::DASHING && c.state <= GridEntityState::COMPONENTS_DISABLED) return false;
        if ((c.flags & (eng.entity_flags_.ability_postponed | eng.entity_flags_.ability_disabled)) != 0) return false;
        const AbilityRow& ab = eng.tables_->abilities[static_cast<size_t>(u.ability_id)];
        if (ability_has_effect(ab)) return true;
        bind_targeting_references(slot);
        if (ab.dash_range < 1 || c.targeting.reference == nullptr) return false;
        int32_t sq = fixed::squared_distance(c.x, c.y, c.targeting.reference->x(), c.targeting.reference->y());
        return sq <= wrap_mul(ab.dash_range, ab.dash_range);
    }

    void request_ability(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (u.ability_id == INVALID_ROW_INDEX) return;
        if (ability_gate(slot)) {
            set_entity_state(slot, GridEntityState::CASTING);
            c.pending_flags |= eng.entity_flags_.ability_casted;
            return;
        }
        c.pending_flags |= eng.entity_flags_.ability_cooldown_paused;
        c.timers.ability_ready = true;
    }

    void cast_orient(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (u.ability_id == INVALID_ROW_INDEX) return;
        const AbilityRow& ab = eng.tables_->abilities[static_cast<size_t>(u.ability_id)];
        if (ab.cast_orientation_expr_id == INVALID_ROW_INDEX) return;
        int32_t angle = eval_expr_for_entity(c.id, ab.cast_orientation_expr_id, INVALID_CONTEXT_ID);
        if (angle < 0) return;
        Vec2i facing{fixed::div(fixed::sine1024(wrap_add(angle, 90)), 4), fixed::div(fixed::sine1024(angle), 4)};
        fixed::normalize(facing, FACING_LENGTH);
        c.dir_x = facing.x;
        c.dir_y = facing.y;
        sync_slot_to_views(slot);
    }

    void ability_fired(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (u.ability_id == INVALID_ROW_INDEX) return;
        const AbilityRow& ab = eng.tables_->abilities[static_cast<size_t>(u.ability_id)];
        if (ab.on_activation_action_id != INVALID_ROW_INDEX) {
            if (ActionHolder* ah = get_or_create_action_holder(c.id)) {
                ah->schedule(action_env, ab.on_activation_action_id, ACTION_OWN_DELAY, false, c.id);
            }
        }
        if (ab.buff_id != INVALID_ROW_INDEX) {
            apply_buff(slot, ab.buff_id, ab.buff_time_ms, c.packed_level, c.id, c.side, c.id);
        }
        if (ab.switch_lanes) {
            int32_t x = wrap_sub(st->grid.width * TileMap::CELL_UNITS, c.x);
            int32_t packed = Relocation::relocate(st->grid, x, c.y, -1);
            switch_component(slot, SLOT_MOVEMENT, true);
            c.movement.explicit_x = Relocation::unpack_x(packed);
            c.movement.explicit_y = Relocation::unpack_y(packed);
            set_entity_state(slot, GridEntityState::INGAME_PATHFIND);
        }
        if (ab.activation_spawn_character_unit_id != INVALID_ROW_INDEX) {
            // Exact port of CharacterSpawns.java:1296-1335 (activationSpawn):
            // SpawnPlacement.position(x, y, 0, 1, true, 0, passable) followed by inset.
            const UnitRow& su = eng.tables_->units[static_cast<size_t>(ab.activation_spawn_character_unit_id)];
            const RarityTable& srt = eng.rarity_table(su.rarity_id);
            int32_t lvl = PackedLevel::level(PackedLevel::pack(c.packed_level, srt));
            struct PassCtx { const CellMapView* cmv; int32_t col; } pctx{&eng.cell_map_view_, su.collision_radius};
            auto pass_fn = [](int32_t px, int32_t py, void* p) noexcept -> bool {
                auto* pc = static_cast<PassCtx*>(p);
                return SpawnPassable::passable(*pc->cmv, px, py, pc->col);
            };
            Vec2i at{c.x, c.y};
            SpawnPlacement::position(c.x, c.y, 0, 1, true, 0, 0, SPAWN_NO_REACH, 0, 0, +pass_fn, &pctx, at);
            int16_t cs = create_character(ab.activation_spawn_character_unit_id, c.side,
                                          arena_inset(at.x, eng.tile_map_.width),
                                          arena_inset(at.y, eng.tile_map_.height), lvl, -1, -1, false);
            if (cs >= 0) {
                holder_add(KIND_CHARACTER, cs);
                if (DEATH_SPAWN_IMMUNE_FIRST_TICK) st->characters[cs].timers.spawn_immune = true;
            }
        }
        if (ab.area_effect_id != INVALID_ROW_INDEX) {
            const AreaEffectRow& arow = eng.tables_->area_effects[static_cast<size_t>(ab.area_effect_id)];
            int32_t follow_id = (arow.follows_parent != 0) ? c.id : INVALID_ENTITY_ID;
            // Exact port of BattleWorld.java:2650-2663 (abilityAreaEffect: inset inside arena)
            int32_t ix = arena_inset(c.x, eng.tile_map_.width);
            int32_t iy = arena_inset(c.y, eng.tile_map_.height);
            int16_t as = create_area_effect(ab.area_effect_id, ix, iy, c.side, c.packed_level, c.id, follow_id, c.cast_id);
            if (as >= 0) {
                AreaEffectState& ae = st->areas[as].state;
                if (ab.souls_from_deaths && ab.resurrect_base_count >= 1) {
                    int32_t cnt = std::min(c.souls + ab.resurrect_base_count, ab.spawn_limit);
                    ae.override_lifetime(arow.spawn_interval_ms * (cnt - 1) + arow.spawn_initial_delay_ms);
                    c.souls = 0;
                } else if (!ab.souls_from_deaths && ab.resurrect_charges_expr_id != INVALID_ROW_INDEX) {
                    int32_t ch = eval_expr_for_entity(c.id, ab.resurrect_charges_expr_id, INVALID_CONTEXT_ID);
                    int32_t cnt = std::min(ab.resurrect_base_count + ch, ab.spawn_limit);
                    ae.override_lifetime(arow.spawn_interval_ms * (cnt - 1) + arow.spawn_initial_delay_ms);
                    if (ab.spawn_count_reset_action_id != INVALID_ROW_INDEX) {
                        if (ActionHolder* ah = get_or_create_action_holder(c.id)) {
                            ah->schedule(action_env, ab.spawn_count_reset_action_id, ACTION_OWN_DELAY, false, c.id);
                        }
                    }
                }
            }
        }
        if (ab.ability_state_duration_ms >= 1) {
            set_entity_state(slot, GridEntityState::ABILITY_FOLLOW_UP);
        }
    }

    // ------------------------------------------------------------------------
    // Group Chain Helpers
    // ------------------------------------------------------------------------
    int16_t find_char_slot_any(int32_t id) const noexcept {
        if (id == INVALID_ENTITY_ID) return -1;
        int16_t s = find_char_slot_live_or_pending(id);
        if (s >= 0) return s;
        for (int16_t i = 0; i < BW_MAX_CHARACTERS; ++i) {
            if (st->characters[i].in_use && st->characters[i].id == id) return i;
        }
        return -1;
    }

    int32_t chain_head_id(int16_t slot) const noexcept {
        if (!st->characters[slot].chained) return INVALID_ENTITY_ID;
        int16_t cur = slot;
        while (st->characters[cur].chain_prev_id != INVALID_ENTITY_ID) {
            int16_t prev = find_char_slot_any(st->characters[cur].chain_prev_id);
            if (prev < 0) break;
            cur = prev;
        }
        return st->characters[cur].id;
    }

    void leave_chain(int16_t slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        if (!c.chained && c.chain_prev_id == INVALID_ENTITY_ID && c.chain_next_id == INVALID_ENTITY_ID) return;
        int16_t ps = find_char_slot_any(c.chain_prev_id);
        int16_t ns = find_char_slot_any(c.chain_next_id);
        if (ps >= 0) st->characters[ps].chain_next_id = c.chain_next_id;
        if (ns >= 0) st->characters[ns].chain_prev_id = c.chain_prev_id;
        c.chain_prev_id = INVALID_ENTITY_ID;
        c.chain_next_id = INVALID_ENTITY_ID;
        c.chained = false;
    }

    // ------------------------------------------------------------------------
    // Clone Helpers (CharacterSpawns.java:1662-1722 & CharacterEntity.java:1132-1409)
    // ------------------------------------------------------------------------
    void mark_clone_slot(int16_t slot, int16_t orig_slot) noexcept {
        CharacterSlot& c = st->characters[slot];
        c.is_clone = true;
        if (!c.has_hit_points) return;
        c.hp.hit_points = 1;
        c.hp.maximum = 1;
        if (orig_slot >= 0 && st->characters[orig_slot].has_hit_points
            && st->characters[orig_slot].hp.shield == 0) {
            c.hp.shield = 0;
            c.hp.shield_maximum = c.hp.shield_maximum > 0 ? 1 : 0;
            refresh_hit_points(slot);
            return;
        }
        bool kept = (c.hp.shield != 0);
        c.hp.shield = kept ? 1 : 0;
        c.hp.shield_maximum = kept ? 1 : 0;
        refresh_hit_points(slot);
    }

    void count_deploy_from(int16_t slot, int32_t deploy_cd) noexcept {
        CharacterSlot& c = st->characters[slot];
        if (deploy_cd >= 1 && c.state != GridEntityState::CLONE_SETUP) {
            set_entity_state(slot, GridEntityState::DEPLOYING);
        }
        c.deploy_countdown = deploy_cd;
        sync_slot_to_views(slot);
    }

    void enter_clone_setup(int16_t slot) noexcept {
        set_entity_state(slot, GridEntityState::CLONE_SETUP);
        CharacterSlot& c = st->characters[slot];
        run_combat_gate(slot, c.is_active(SLOT_TARGETING)
            && c.state != GridEntityState::DEPLOYING
            && c.state != GridEntityState::WAITING_TO_DEPLOY);
    }

    void enter_clone_setup_new(int16_t slot, int32_t deploy_cd, bool setup_first) noexcept {
        if (setup_first) {
            set_entity_state(slot, GridEntityState::CLONE_SETUP);
            count_deploy_from(slot, deploy_cd);
        } else {
            count_deploy_from(slot, deploy_cd);
            set_entity_state(slot, GridEntityState::CLONE_SETUP);
        }
        CharacterSlot& c = st->characters[slot];
        run_combat_gate(slot, c.is_active(SLOT_TARGETING)
            && c.state != GridEntityState::DEPLOYING
            && c.state != GridEntityState::WAITING_TO_DEPLOY);
    }

    void start_clone_move(int16_t slot, int32_t from_x, int32_t from_y, int32_t duration_ms) noexcept {
        CharacterSlot& c = st->characters[slot];
        if (ActionHolder* ah = get_or_create_action_holder(c.id)) {
            if (ah->running_count < ActionHolder::MAX_HOLDER_RUNNING) {
                int16_t rs = st->action_storage.alloc_running();
                if (rs >= 0) {
                    ActionInstance inst{};
                    inst.action_id = INVALID_ROW_INDEX;
                    inst.class_type = ACT_CLONE;
                    inst.sub_state = 1;
                    inst.instigator_id = c.id;
                    inst.context_id = INVALID_CONTEXT_ID;
                    inst.payload.duration.counter_us = 0;
                    inst.payload.duration.duration_us = duration_ms;
                    st->action_storage.running[rs] = inst;
                    ah->running_idx[ah->running_count++] = rs;
                }
            }
        }
        if (!c.movement_component || !c.is_active(SLOT_MOVEMENT)) {
            return;
        }
        int32_t direction = (!c.is_clone) ? -1 : 1;
        if ((c.side & 1) == 0) {
            direction = -direction;
        }
        int32_t step = wrap_mul(direction, TileMap::CELL_UNITS);
        int32_t width = st->grid.width;
        int32_t height = st->grid.height;
        move::SpeedGlobals sg = move::SpeedGlobals::standard();
        int32_t max_x = wrap_sub(wrap_mul(width, TileMap::CELL_UNITS), 1);
        int32_t max_y = wrap_sub(wrap_mul(height, TileMap::CELL_UNITS), 1);
        int32_t rx = wrap_add(wrap_mul(sg.clone_distance_x, step), from_x);
        int32_t ry = wrap_add(wrap_mul(sg.clone_distance_y, step), from_y);
        int32_t tx = rx > 0 ? (rx < max_x ? rx : max_x) : 0;
        int32_t ty = ry > 0 ? (ry < max_y ? ry : max_y) : 0;
        c.movement.explicit_x = tx;
        c.movement.explicit_y = ty;
        sync_slot_to_views(slot);
        move::SingleNodeRoute::set(
            c.movement, ws.move_views[slot], eng.movement_configs_[static_cast<size_t>(c.unit_id)],
            tx, ty, 1, width, height);
        pull_from_move(slot);
    }

    int16_t make_clone_slot(int16_t orig_slot, int32_t cause_packed_level, int32_t clone_duration_ms) noexcept {
        // Exact port of CharacterSpawns.java:1662-1722
        const CharacterSlot& orig_snap = st->characters[orig_slot];
        const UnitRow& orig_u = eng.tables_->units[static_cast<size_t>(orig_snap.unit_id)];
        int32_t clone_uid = (orig_u.cloned_version_unit_id != INVALID_ROW_INDEX)
                                ? orig_u.cloned_version_unit_id
                                : orig_snap.unit_id;
        const UnitRow& cu = eng.tables_->units[static_cast<size_t>(clone_uid)];
        int32_t from_x = orig_snap.x;
        int32_t from_y = orig_snap.y;
        int32_t side = orig_snap.side;
        int32_t orig_deploy_cd = orig_snap.deploy_countdown;
        int32_t orig_dir_x = orig_snap.dir_x;
        int32_t orig_dir_y = orig_snap.dir_y;
        int32_t orig_state = orig_snap.state;
        int32_t orig_id = orig_snap.id;
        bool has_riders = (orig_u.spawn_attach != 0);
        int32_t rider_ids_copy[BW_MAX_RIDERS]{};
        int32_t rider_count_copy = orig_snap.rider_count;
        for (int32_t r = 0; r < rider_count_copy; ++r) rider_ids_copy[r] = orig_snap.rider_ids[r];

        const RarityTable& crt = eng.rarity_table(cu.rarity_id);
        int32_t clone_level = PackedLevel::level(PackedLevel::pack(cause_packed_level, crt));
        int16_t cs = create_character(
            clone_uid, side,
            arena_inset(from_x, eng.tile_map_.width),
            arena_inset(from_y, eng.tile_map_.height),
            clone_level, -1, -1, true);
        if (cs < 0) return -1;

        mark_clone_slot(cs, orig_slot);
        enter_clone_setup_new(cs, orig_deploy_cd, has_riders);
        st->characters[cs].dir_x = orig_dir_x;
        st->characters[cs].dir_y = orig_dir_y;
        st->characters[cs].start_on_admission = (cu.on_starting_action_id != INVALID_ROW_INDEX);
        int32_t clone_id = holder_add_registered(KIND_CHARACTER, cs);

        // Copy buffs (BuffComponent.java:558-592)
        CharacterSlot& clone = st->characters[cs];
        const CharacterSlot& orig = st->characters[orig_slot];
        for (int32_t bi = clone.buffs.count - 1; bi >= 0; --bi) {
            remove_buff_at(cs, bi, false);
        }
        for (int32_t bi = 0; bi < orig.buffs.count; ++bi) {
            if (clone.buffs.count >= BW_MAX_BUFFS) break;
            int16_t bslot = st->buff_pool.alloc();
            if (bslot < 0) break;
            st->buff_pool.items[bslot] = orig.buffs.at(st->buff_pool, bi);
            clone.buffs.indices[clone.buffs.count++] = bslot;
        }
        for (int32_t bi = 0; bi < clone.buffs.count; ) {
            const BuffRow& br = eng.tables_->buffs[static_cast<size_t>(clone.buffs.at(st->buff_pool, bi).buff_id)];
            if (br.not_cloned) {
                remove_buff_at(cs, bi, true);
            } else {
                ++bi;
            }
        }
        // Copy running AirToGround actions (CharacterSpawns.java:1700-1704)
        if (orig.action_holder_idx >= 0) {
            const ActionHolder& oah = st->action_holders[orig.action_holder_idx];
            int32_t a2g_ids[ActionHolder::MAX_HOLDER_RUNNING]{};
            int32_t a2g_n = 0;
            for (int32_t ri = 0; ri < oah.running_count; ++ri) {
                const ActionInstance& r = oah.running_at(st->action_storage, ri);
                if (!r.is_finished() && r.class_type == ACT_AIR_TO_GROUND) {
                    a2g_ids[a2g_n++] = r.action_id;
                }
            }
            if (a2g_n > 0) {
                if (ActionHolder* cah = get_or_create_action_holder(clone_id)) {
                    for (int32_t ri = 0; ri < a2g_n; ++ri) {
                        cah->schedule(action_env, a2g_ids[ri], ACTION_OWN_DELAY, false, orig_id);
                    }
                }
            }
        }

        start_clone_move(cs, from_x, from_y, clone_duration_ms);
        if (orig_state != GridEntityState::DASHING && orig_state != GridEntityState::ABILITY_FOLLOW_UP) {
            enter_clone_setup(orig_slot);
            start_clone_move(orig_slot, from_x, from_y, clone_duration_ms);
        }
        if (has_riders) {
            for (int32_t r = 0; r < rider_count_copy; ++r) {
                int16_t rs = find_char_slot_live_or_pending(rider_ids_copy[r]);
                if (rs < 0) continue;
                int32_t rangle = st->characters[rs].attach_angle;
                int16_t rcs = make_clone_slot(rs, cause_packed_level, clone_duration_ms);
                if (rcs >= 0) {
                    CharacterSlot& rclone = st->characters[rcs];
                    rclone.parent_id = clone_id;
                    rclone.attach_angle = rangle;
                    rclone.attached = true;
                    rclone.timers.attached = true;
                    sync_slot_to_views(rcs);
                    if (st->characters[cs].rider_count < BW_MAX_RIDERS) {
                        st->characters[cs].rider_ids[st->characters[cs].rider_count++] = rclone.id;
                    }
                }
            }
        }
        return cs;
    }

    // ------------------------------------------------------------------------
    // Area Effect & Projectile Creation Helpers
    // ------------------------------------------------------------------------
    int16_t create_area_effect(
        int32_t area_row_id, int32_t x, int32_t y, int32_t side, int32_t packed_level,
        int32_t parent_id, int32_t follow_id, int32_t cast_id) noexcept {
        int16_t as = alloc_area_slot();
        if (as < 0) return -1;
        const AreaEffectRow& ar = eng.tables_->area_effects[static_cast<size_t>(area_row_id)];
        int32_t rebased = PackedLevel::pack(packed_level, eng.rarity_table(ar.rarity_id));
        AreaEffectState& ae = st->areas[as].state;
        ae.init(*eng.tables_, area_row_id, side, x, y, rebased, parent_id, follow_id);
        ae.cast_id = cast_id;
        // The visible flash may outlive the area record, e.g. 1 ms Zap.
        // Do not disclose arbitrary internal or placeholder area creation.
        if (events && ar.life_duration_ms <= TICK_MS) {
            const auto name = eng.tables_->str(ar.name);
            if (name == "Zap" || name == "ElectroWizardZap" || name == "ElectroWizardHeroZap" ||
                name == "Zap_EV1" || name == "Zap_EV1_SpawnAOE_medium")
                events->flash(side & 1, area_row_id, x, y);
        }
        holder_add(KIND_AREA_EFFECT, as);
        return as;
    }

    void register_projectile_entity(int16_t pslot, int32_t spawner_proj_id) noexcept {
        ProjectileState& p = st->projectiles[pslot].state;
        holder_add(KIND_PROJECTILE, pslot);
        // Join ProjectileGroup AFTER holder_add assigns p.id (BUG-99)
        if (p.group_pool_idx >= 0 && p.group_pool_idx < BW_MAX_PROJ_GROUPS) {
            st->proj_groups[p.group_pool_idx].join(p.id);
        }
        // Backfill held_projectile_id when hold_projectile_fn ran inside launch() before holder_add assigned p.id
        if (p.owner_id != INVALID_ENTITY_ID) {
            int16_t os = find_char_slot_live_or_pending(p.owner_id);
            if (os >= 0 && st->characters[os].targeting.visit_suspended
                && st->characters[os].held_projectile_id == INVALID_ENTITY_ID) {
                st->characters[os].held_projectile_id = p.id;
            }
        }
        from_callback([&] { ProjectileFlight::registration_pass(p, proj_ops, spawner_proj_id); });
    }

    void drop_projectiles_aimed_at(int32_t unit_id) noexcept {
        // Exact port of BattleWorld.java:2534-2547: holder.entities() is live-only (pending projectiles are NOT dropped!)
        for (int32_t i = 0; i < st->holder.live_count; ++i) {
            if (st->holder.live[i].kind != KIND_PROJECTILE) continue;
            ProjectileState& p = st->projectiles[st->holder.live[i].slot].state;
            if (p.target_id == unit_id) {
                const ProjectileRow& pr = eng.tables_->projectiles[static_cast<size_t>(p.row_index)];
                if (pr.allow_reset_target) {
                    p.drop_target();
                }
            }
        }
    }

    bool get_entity_xy(int32_t id, int32_t& x, int32_t& y) const noexcept {
        if (id != INVALID_ENTITY_ID && id == last_removed_id) {
            x = last_removed_x;
            y = last_removed_y;
            return true;
        }
        EntityRef ref{};
        if (!find_entity_ref_live_or_pending(id, ref)) return false;
        if (ref.kind == KIND_CHARACTER) {
            x = st->characters[ref.slot].x;
            y = st->characters[ref.slot].y;
            return true;
        }
        if (ref.kind == KIND_PROJECTILE) {
            x = st->projectiles[ref.slot].state.x;
            y = st->projectiles[ref.slot].state.y;
            return true;
        }
        if (ref.kind == KIND_AREA_EFFECT) {
            x = st->areas[ref.slot].state.x;
            y = st->areas[ref.slot].state.y;
            return true;
        }
        return false;
    }

    // ------------------------------------------------------------------------
    // FilterSubject & Expression Evaluation (Zero-Allocation)
    // Ported from crforge core/src/main/java/org/crforge/core/battle/unit/{EntityFilterSubject,BattleExpressionEnvironment}.java @ c82e2d0f
    // ------------------------------------------------------------------------
    class CharFilterSubject final : public FilterSubject {
    public:
        CharFilterSubject(const BattleStepContext& ctx, int16_t slot) noexcept : ctx_(ctx), slot_(slot) {}
        int32_t object_type() const override { return CHARACTER; }
        int32_t team() const override {
            int32_t s = ctx_.st->characters[slot_].side;
            return s == SpatialIndex::NEUTRAL_SIDE ? 2 : (s & 1);
        }
        uint64_t tags() const override { return ctx_.st->characters[slot_].flags; }
        bool crown_tower() const override { return ctx_.st->characters[slot_].crown_tower; }
        bool building() const override { return ctx_.st->characters[slot_].building; }
        bool alive() const override { return ctx_.st->characters[slot_].alive; }
        bool hidden() const override { return ctx_.character_hidden(slot_); }
        bool underground() const override { return ctx_.character_underground(slot_); }
        bool summoner() const override {
            return ctx_.eng.tables_->units[static_cast<size_t>(ctx_.st->characters[slot_].unit_id)].king != 0;
        }
        bool flying() const override { return ctx_.st->characters[slot_].air; }
        bool has_hit_points() const override { return ctx_.st->characters[slot_].has_hit_points; }
        bool princess_tower() const override {
            return ctx_.eng.tables_->units[static_cast<size_t>(ctx_.st->characters[slot_].unit_id)].summoner_tower != 0;
        }
        bool is_clone() const override { return ctx_.st->characters[slot_].is_clone; }
        bool attached_child() const override { return ctx_.st->characters[slot_].parent_id != INVALID_ENTITY_ID; }
        std::string_view row_name() const override {
            return ctx_.eng.tables_->str(ctx_.eng.tables_->units[static_cast<size_t>(ctx_.st->characters[slot_].unit_id)].name);
        }
        int32_t row_global_id() const override {
            return ctx_.eng.tables_->units[static_cast<size_t>(ctx_.st->characters[slot_].unit_id)].global_id;
        }
        int32_t state() const override { return ctx_.st->characters[slot_].state; }
        int32_t dash_immune_ms() const override {
            return ctx_.eng.tables_->units[static_cast<size_t>(ctx_.st->characters[slot_].unit_id)].dash_immune_to_damage_time_ms;
        }
        int32_t dash_immunity_left_ms() const override { return ctx_.st->characters[slot_].timers.dash_immunity_remaining_ms; }
        int32_t invisible_counter() const override { return ctx_.buff_invisible_count(ctx_.st->characters[slot_]); }
        bool ignores_pushback() const override {
            const CharacterSlot& c = ctx_.st->characters[slot_];
            return ctx_.eng.tables_->units[static_cast<size_t>(c.unit_id)].ignore_pushback != 0 || ctx_.buff_ignores_pushback(c);
        }
        bool kamikaze() const override {
            return ctx_.eng.tables_->units[static_cast<size_t>(ctx_.st->characters[slot_].unit_id)].kamikaze != 0;
        }
        bool ignores_resurrect() const override {
            return ctx_.eng.tables_->units[static_cast<size_t>(ctx_.st->characters[slot_].unit_id)].ignore_resurrect != 0;
        }
        bool buffed_by(const FilterNameSet& rows, int32_t applier_id) const override {
            const CharacterSlot& c = ctx_.st->characters[slot_];
            for (int32_t i = 0; i < c.buffs.count; ++i) {
                const BuffInstanceState& b = c.buffs.at(ctx_.st->buff_pool, i);
                // BuffInstance.java:359-362: appliedBy(id) checks source OR sourceLauncherId
                if (applier_id != INVALID_ENTITY_ID
                    && b.source_id != applier_id
                    && (b.source_launcher_id == INVALID_ENTITY_ID || b.source_launcher_id != applier_id)) {
                    continue;
                }
                std::string_view bn = ctx_.eng.tables_->str(ctx_.eng.tables_->buffs[static_cast<size_t>(b.buff_id)].name);
                if (rows.contains(bn)) return true;
            }
            return false;
        }
    private:
        const BattleStepContext& ctx_;
        int16_t slot_;
    };

    bool matches_filter_char(int32_t filter_id, int16_t cand_slot, int32_t asker_team, std::string_view asker_row, bool is_self, int32_t asker_id) const noexcept {
        if (filter_id == INVALID_ROW_INDEX || static_cast<size_t>(filter_id) >= eng.compiled_filters_.size()) return true;
        CharFilterSubject subj(*this, cand_slot);
        return eng.compiled_filters_[static_cast<size_t>(filter_id)].matches(subj, asker_team, asker_row, is_self, asker_id);
    }

    class RuntimeExprEnv final : public ExpressionEnvironment {
    public:
        RuntimeExprEnv(BattleStepContext& ctx, int32_t owner_id, int32_t context_id) noexcept
            : ctx_(ctx), owner_id_(owner_id), context_id_(context_id) {}

        std::optional<ExprFunction> resolve(std::string_view /*name*/) const override { return std::nullopt; }

        int32_t call(int32_t id, const int32_t* args, int32_t arg_count) override {
            if (id == EXPR_AS_INT_ID) {
                int32_t key = (arg_count >= 1) ? args[0] : 0;
                // BattleExpressionEnvironment.java:217: AS_INT_NO_DEFAULT = -1
                int32_t def = (arg_count >= 2) ? args[1] : AREA_EXPR_AS_INT_NO_DEFAULT;
                int32_t cid = (context_id_ != INVALID_CONTEXT_ID) ? context_id_ : ctx_.st->active_context_id;
                if (const ActionContext* ac = ctx_.st->context_pool.get(cid)) {
                    int32_t v = 0;
                    if (ac->read(key, v)) return v;
                }
                return def;
            }
            if (id == EXPR_SELF_ID) {
                return owner_id_;
            }
            if (id >= EXPR_TAG_BASE) {
                int32_t tag_idx = id - EXPR_TAG_BASE;
                if (tag_idx < 0 || static_cast<size_t>(tag_idx) >= ctx_.eng.tables_->game_tags.size()) return 0;
                int32_t bit = ctx_.eng.tables_->game_tags[static_cast<size_t>(tag_idx)].row_index;
                TagMask mask = ctx_.action_ops.entity_tags(&ctx_, owner_id_);
                if (bit < 0 || bit >= 128) return 0;
                return (bit < 64 ? ((mask.lo >> bit) & 1ULL) : ((mask.hi >> (bit - 64)) & 1ULL)) ? 1 : 0;
            }
            if (id >= EXPR_VAR_BASE) {
                int32_t var_idx = id - EXPR_VAR_BASE;
                return ctx_.get_entity_variable(owner_id_, var_idx);
            }
            return eval_battle_func(id, args, arg_count);
        }

    private:
        int32_t eval_battle_func(int32_t id, const int32_t* args, int32_t arg_count) noexcept {
            int32_t target_id = (
                (arg_count >= 1 && (id == BF_X || id == BF_Y || id == BF_TEAM_INDEX || id == BF_HP
                || id == BF_MAX_HP || id == BF_IS_DAMAGED || id == BF_IS_CLONE
                || id == BF_IS_DEPLOYING || id == BF_IS_FLYING || id == BF_IS_GROUNDED || id == BF_IS_CHAMPION
                || id == BF_IS_DODGING_DAMAGE || id == BF_IS_CROWN_TOWER || id == BF_CHARACTER_LEVEL
                || id == BF_COLLISION_RADIUS || id == BF_DAMAGE || id == BF_CROWN_TOWER_DAMAGE))
                || (arg_count >= 2 && id == BF_HAS_DATA))
                ? args[0] : owner_id_;
            int16_t cslot = (target_id / IDS_PER_KIND == KIND_CHARACTER)
                ? ctx_.find_char_slot_live_or_pending(target_id) : -1;
            int16_t own_cslot = (owner_id_ / IDS_PER_KIND == KIND_CHARACTER)
                ? ctx_.find_char_slot_live_or_pending(owner_id_) : -1;

            switch (id) {
                case BF_X: {
                    int32_t x = 0, y = 0;
                    ctx_.get_entity_xy(target_id, x, y);
                    return x;
                }
                case BF_Y: {
                    int32_t x = 0, y = 0;
                    ctx_.get_entity_xy(target_id, x, y);
                    return y;
                }
                case BF_TEAM_INDEX: {
                    if (cslot >= 0) return ctx_.st->characters[cslot].side & 1;
                    int16_t as = ctx_.find_area_slot_live_or_pending(target_id);
                    if (as >= 0) return ctx_.st->areas[as].state.side & 1;
                    int16_t ps = ctx_.find_proj_slot_live_or_pending(target_id);
                    if (ps >= 0) return ctx_.st->projectiles[ps].state.side & 1;
                    return 0;
                }
                case BF_HP:
                    return (cslot >= 0 && ctx_.st->characters[cslot].has_hit_points)
                        ? ctx_.st->characters[cslot].hp.hit_points : 0;
                case BF_MAX_HP:
                    return (cslot >= 0 && ctx_.st->characters[cslot].has_hit_points)
                        ? ctx_.st->characters[cslot].hp.maximum : 0;
                case BF_IS_DAMAGED:
                    return (cslot >= 0 && ctx_.st->characters[cslot].has_hit_points
                            && ctx_.st->characters[cslot].hp.hit_points < ctx_.st->characters[cslot].hp.maximum) ? 1 : 0;
                case BF_KING_TOWER_DAMAGED: {
                    int32_t side = (own_cslot >= 0) ? (ctx_.st->characters[own_cslot].side & 1) : 0;
                    int16_t ks = ctx_.st->king_slot[side];
                    if (ks < 0) return 0;
                    const CharacterSlot& k = ctx_.st->characters[ks];
                    return (k.has_hit_points && k.hp.hit_points < k.hp.maximum) ? 1 : 0;
                }
                case BF_COOP_KING_TOWER_DAMAGED:
                    return 0;
                case BF_TOWER_DESTROYED: {
                    int32_t side = (own_cslot >= 0) ? (ctx_.st->characters[own_cslot].side & 1) : 0;
                    int32_t standing = 0;
                    for (int32_t i = 0; i < ctx_.st->holder.live_count; ++i) {
                        const EntityRef& er = ctx_.st->holder.live[i];
                        if (er.kind != KIND_CHARACTER) continue;
                        const CharacterSlot& ch = ctx_.st->characters[er.slot];
                        if (ch.is_tower && (ch.side & 1) == side && ch.alive
                            && ctx_.eng.tables_->units[static_cast<size_t>(ch.unit_id)].summoner_tower) {
                            ++standing;
                        }
                    }
                    return standing < 2 ? 1 : 0;
                }
                case BF_COOP_TOWER_DESTROYED:
                    return 0;
                case BF_IS_NPC_BATTLE:
                case BF_IS_NPC_AVATAR:
                    return 0;
                case BF_RANDOM_CHANCE: {
                    int32_t pct = (arg_count >= 1) ? args[0] : 0;
                    return ctx_.st->rng.next(100) < pct ? 1 : 0;
                }
                case BF_RAND: {
                    int32_t bound = (arg_count >= 1) ? args[0] : 0;
                    return bound > 0 ? ctx_.st->rng.next(bound) : 0;
                }
                case BF_TEAM_Y_DIRECTION: {
                    // Exact BattleExpressionEnvironment.java:323-326: -1 for team 0, 1 for any other
                    int32_t team_arg = (arg_count >= 1) ? args[0] : 0;
                    return team_arg == 0 ? -1 : 1;
                }
                case BF_TIMELINE_INDEX:
                    return ctx_.st->match.timeline.section;
                case BF_TIMELINE_CURRENT_MS:
                    return ctx_.st->match.timeline.time_ms;
                case BF_TIMELINE_TOTAL_MS:
                    return ctx_.st->match.timeline.section_length_ms;
                case BF_IS_MOVING: {
                    if (own_cslot < 0) return 0;
                    const CharacterSlot& c = ctx_.st->characters[own_cslot];
                    if (c.is_tower || !c.movement_component || !c.is_active(SLOT_MOVEMENT)) return 0;
                    MoveQueryCtx q{};
                    ctx_.init_move_query_ctx(own_cslot, q);
                    return mq_speed_budget(&q) > 0 ? 1 : 0;
                }
                case BF_HIT_TIMER:
                    return (own_cslot >= 0) ? ctx_.st->characters[own_cslot].targeting.attack_timer_ms : 0;
                case BF_ATTACK_COUNT: {
                    // Exact port of BattleExpressionEnvironment.java:577-583
                    if (own_cslot < 0) return 0;
                    const CharacterSlot& c = ctx_.st->characters[own_cslot];
                    const int32_t hs = ctx_.eng.tables_->units[static_cast<size_t>(c.unit_id)].hit_speed_ms;
                    return hs < 1 ? 0 : fixed::div(c.targeting.attack_timer_ms, hs);
                }
                case BF_IS_COMBAT_ENABLED:
                    return (own_cslot >= 0 && ctx_.st->characters[own_cslot].is_active(SLOT_TARGETING)) ? 1 : 0;
                case BF_TARGET_IN_RANGE: {
                    // Exact port of BattleExpressionEnvironment.java:355-369
                    if (own_cslot < 0) return 0;
                    CharacterSlot& c = ctx_.st->characters[own_cslot];
                    ctx_.bind_targeting_references(own_cslot);
                    if (!c.targeting.reference || !c.targeting.reference->entity) return 0;
                    const int64_t dx = static_cast<int64_t>(c.targeting.reference->entity->x) - static_cast<int64_t>(c.x);
                    const int64_t dy = static_cast<int64_t>(c.targeting.reference->entity->y) - static_cast<int64_t>(c.y);
                    const int64_t reach = static_cast<int64_t>(c.targeting.reference->entity->collision_radius)
                        + static_cast<int64_t>(arg_count >= 1 ? args[0] : 0)
                        + static_cast<int64_t>(c.collision_radius);
                    return (dx * dx + dy * dy <= reach * reach) ? 1 : 0;
                }
                case BF_TARGET_HP: {
                    if (own_cslot < 0) return 0;
                    int16_t rs = ctx_.find_char_slot_live_or_pending(ctx_.st->characters[own_cslot].reference_id);
                    return (rs >= 0 && ctx_.st->characters[rs].has_hit_points) ? ctx_.st->characters[rs].hp.hit_points : 0;
                }
                case BF_TARGET_MAX_HP: {
                    if (own_cslot < 0) return 0;
                    int16_t rs = ctx_.find_char_slot_live_or_pending(ctx_.st->characters[own_cslot].reference_id);
                    return (rs >= 0 && ctx_.st->characters[rs].has_hit_points) ? ctx_.st->characters[rs].hp.maximum : 0;
                }
                case BF_TARGET_IS_GROUND: {
                    if (own_cslot < 0) return 0;
                    int16_t rs = ctx_.find_char_slot_live_or_pending(ctx_.st->characters[own_cslot].reference_id);
                    return (rs >= 0 && !ctx_.st->characters[rs].air) ? 1 : 0;
                }
                case BF_TARGET_IS_CROWN_TOWER: {
                    if (own_cslot < 0) return 0;
                    int16_t rs = ctx_.find_char_slot_live_or_pending(ctx_.st->characters[own_cslot].reference_id);
                    return (rs >= 0 && ctx_.st->characters[rs].crown_tower) ? 1 : 0;
                }
                case BF_IS_CLONE:
                    return (cslot >= 0 && ctx_.st->characters[cslot].is_clone) ? 1 : 0;
                case BF_IS_DEPLOYING:
                    return (cslot >= 0 && ctx_.st->characters[cslot].state == GridEntityState::DEPLOYING) ? 1 : 0;
                case BF_IS_FLYING:
                    return (cslot >= 0 && ctx_.st->characters[cslot].air) ? 1 : 0;
                case BF_IS_GROUNDED:
                    return (cslot >= 0 && !ctx_.st->characters[cslot].air) ? 1 : 0;
                case BF_IS_ACTIVE_OR_SECONDARY_CHAMPION:
                case BF_IS_CHAMPION:
                    return (cslot >= 0 && !ctx_.st->characters[cslot].is_tower && ctx_.followed_by_controller(cslot)) ? 1 : 0;
                case BF_IS_CROWN_TOWER:
                    return (cslot >= 0 && ctx_.st->characters[cslot].crown_tower) ? 1 : 0;
                case BF_CHARACTER_LEVEL:
                    return (cslot >= 0) ? PackedLevel::level(ctx_.st->characters[cslot].packed_level) : 0;
                case BF_COLLISION_RADIUS:
                    return (cslot >= 0) ? ctx_.st->characters[cslot].collision_radius : 0;
                case BF_GET_RADIUS: {
                    if (cslot < 0) return 0;
                    return ctx_.eng.tables_->units[static_cast<size_t>(ctx_.st->characters[cslot].unit_id)].collision_radius;
                }
                case BF_SHOULD_HIDE: {
                    if (cslot < 0) return 0;
                    const CharacterSlot& c = ctx_.st->characters[cslot];
                    if (c.is_tower) return 0;
                    const UnitRow& u = ctx_.eng.tables_->units[static_cast<size_t>(c.unit_id)];
                    if (!u.hides_when_not_attacking) return 0;
                    return (c.state != GridEntityState::ATTACKING && c.state != GridEntityState::DEPLOYING) ? 1 : 0;
                }
                case BF_IS_KAMIKAZING: {
                    if (cslot < 0 || ctx_.st->characters[cslot].is_tower) return 0;
                    return ctx_.st->characters[cslot].kamikaze_hit_ended ? 1 : 0;
                }
                case BF_ABILITY_CHARGES_LEFT: {
                    // BattleExpressionEnvironment.java:560-570
                    if (cslot < 0 || ctx_.st->characters[cslot].is_tower || ctx_.st->characters[cslot].is_clone) return -1;
                    const CharacterSlot& c = ctx_.st->characters[cslot];
                    const UnitRow& u = ctx_.eng.tables_->units[static_cast<size_t>(c.unit_id)];
                    if (u.ability_id == INVALID_ROW_INDEX) return -1;
                    const AbilityRow& ab = ctx_.eng.tables_->abilities[static_cast<size_t>(u.ability_id)];
                    if (ab.max_charges < 1) return -1;
                    int32_t s = c.side & 1;
                    for (int32_t n = 0; n < 2; ++n) {
                        const ChampionSlotState& cs = ctx_.st->champion_slots[s][n];
                        if (!cs.active || cs.champion_unit_id != c.unit_id) continue;
                        if (cs.deploy_index >= 0 && c.deploy_index != cs.deploy_index) continue;
                        return cs.charges;
                    }
                    return -1;
                }
                case BF_IS_VALID_POSITION: {
                    if (arg_count < 2) return 0;
                    int32_t px = args[0], py = args[1];
                    if ((px | py) < 0 || px >= ctx_.eng.tile_map_.width_units() || py >= ctx_.eng.tile_map_.height_units()) {
                        return 0;
                    }
                    return ctx_.eng.tile_map_.is_water(px / TileMap::CELL_UNITS, py / TileMap::CELL_UNITS) ? 0 : 1;
                }
                case BF_HAS_CROWN_TOWER_IN_RANGE: {
                    if (cslot < 0 || arg_count < 1) return 0;
                    const CharacterSlot& c = ctx_.st->characters[cslot];
                    if (c.side == SpatialIndex::NEUTRAL_SIDE) return 0;
                    int32_t other_side = (c.side & 1) ^ 1;
                    int64_t reach = static_cast<int64_t>(args[0])
                        + ctx_.eng.tables_->units[static_cast<size_t>(c.unit_id)].collision_radius;
                    for (int32_t i = 0; i < ctx_.st->holder.live_count; ++i) {
                        const EntityRef& er = ctx_.st->holder.live[i];
                        if (er.kind != KIND_CHARACTER) continue;
                        const CharacterSlot& tw = ctx_.st->characters[er.slot];
                        if (!tw.crown_tower || (tw.side & 1) != other_side) continue;
                        int64_t dx = static_cast<int64_t>(tw.x) - c.x;
                        int64_t dy = static_cast<int64_t>(tw.y) - c.y;
                        int64_t lim = reach + tw.collision_radius;
                        if (dx * dx + dy * dy <= lim * lim) return 1;
                    }
                    return 0;
                }
                case BF_IS_ENOUGH_TO_KILL_TARGET: {
                    if (cslot < 0 || arg_count < 1) return 0;
                    const CharacterSlot& c = ctx_.st->characters[cslot];
                    if (!c.is_active(SLOT_TARGETING) || c.reference_id == INVALID_ENTITY_ID) return 0;
                    int16_t rs = ctx_.find_char_slot_live(c.reference_id);
                    if (rs < 0) return 0;
                    const CharacterSlot& t = ctx_.st->characters[rs];
                    if (!t.has_hit_points || !t.is_active(SLOT_HIT_POINTS) || t.hp.hit_points <= 0) return 0;
                    if (t.hp.shield >= 1 || (t.flags & (ctx_.eng.entity_flags_.no_damage | ctx_.eng.entity_flags_.unkillable)) != 0) return 0;
                    int32_t mod = ctx_.buff_modify_incoming_damage(t, args[0]);
                    return mod >= t.hp.hit_points ? 1 : 0;
                }
                case BF_DIRECTION_OFFSET_X:
                case BF_DIRECTION_OFFSET_Y: {
                    if (cslot < 0 || arg_count < 1) return 0;
                    const CharacterSlot& c = ctx_.st->characters[cslot];
                    Vec2i facing{c.dir_x, c.dir_y};
                    fixed::normalize(facing, args[0]);
                    return (id == BF_DIRECTION_OFFSET_X) ? facing.x : facing.y;
                }
                case BF_GROUP_COUNT: {
                    if (cslot < 0) return 0;
                    int32_t head = ctx_.chain_head_id(cslot);
                    if (head == INVALID_ENTITY_ID) return 1;
                    int32_t cnt = 0;
                    int32_t cur = head;
                    while (cur != INVALID_ENTITY_ID && cnt < 32) {
                        int16_t cs = ctx_.find_char_slot_live(cur);
                        if (cs < 0) break;
                        ++cnt;
                        cur = ctx_.st->characters[cs].chain_next_id;
                    }
                    return cnt;
                }
                case BF_DAMAGE:
                    return (cslot >= 0) ? ctx_.st->characters[cslot].damage : 0;
                case BF_CROWN_TOWER_DAMAGE: {
                    if (cslot < 0) return 0;
                    const CharacterSlot& c = ctx_.st->characters[cslot];
                    const UnitRow& u = ctx_.eng.tables_->units[static_cast<size_t>(c.unit_id)];
                    return DirectHit::crown_tower_damage(u.crown_tower_damage_percent, c.damage);
                }
                case BF_MAP_WIDTH:      return ctx_.eng.tile_map_.width_units();
                case BF_MAP_HEIGHT:     return ctx_.eng.tile_map_.height_units();
                case BF_MAP_TILE_WIDTH: return ctx_.eng.tile_map_.width / 2;
                case BF_MAP_TILE_HEIGHT:return ctx_.eng.tile_map_.height / 2;
                case BF_IS_DODGING_DAMAGE: {
                    if (cslot < 0) return 0;
                    const CharacterSlot& c = ctx_.st->characters[cslot];
                    const UnitRow& u = ctx_.eng.tables_->units[static_cast<size_t>(c.unit_id)];
                    return ((c.state == GridEntityState::DASHING && u.dash_immune_to_damage_time_ms > 0)
                            || c.timers.dash_immunity_remaining_ms >= 1) ? 1 : 0;
                }
                case BF_GET_SPEED: {
                    if (own_cslot < 0) return 0;
                    const CharacterSlot& c = ctx_.st->characters[own_cslot];
                    return ctx_.eng.tables_->units[static_cast<size_t>(c.unit_id)].speed;
                }
                case BF_HAS_DATA: {
                    if (cslot < 0 || arg_count < 1) return 0;
                    int32_t expected_gid = (arg_count >= 2) ? args[1] : args[0];
                    return ctx_.eng.tables_->units[static_cast<size_t>(ctx_.st->characters[cslot].unit_id)].global_id == expected_gid ? 1 : 0;
                }
                case BF_GET_PING_PONG_PROJECTILE_DISTANCE: {
                    // Exact port of ProjectileBinding.java (BUG-96)
                    if (owner_id_ / IDS_PER_KIND != KIND_PROJECTILE) return 0;
                    int16_t ps = ctx_.find_proj_slot_live_or_pending(owner_id_);
                    return ps >= 0 ? ctx_.st->projectiles[ps].state.pingpong_distance : 0;
                }
                case BF_IS_CONTAINED_BY_CIRCLE: {
                    // Exact port of AreaEffectBinding.java
                    if (arg_count < 3 || owner_id_ / IDS_PER_KIND != KIND_AREA_EFFECT) return 0;
                    int16_t as = ctx_.find_area_slot_live_or_pending(owner_id_);
                    if (as < 0) return 0;
                    const AreaEffectState& area = ctx_.st->areas[as].state;
                    int32_t r = 0;
                    if (area.row_index >= 0 && static_cast<size_t>(area.row_index) < ctx_.eng.tables_->area_effects.size()) {
                        r = area.radius_now(ctx_.eng.tables_->area_effects[static_cast<size_t>(area.row_index)]);
                    }
                    int32_t left = wrap_sub(args[0], r);
                    if (left < 0) return 0;
                    int32_t sq = fixed::guarded_sum_of_squares(
                        wrap_sub(args[1], area.x), wrap_sub(args[2], area.y));
                    return sq <= wrap_mul(left, left) ? 1 : 0;
                }
                default:
                    return 0;
            }
        }

        BattleStepContext& ctx_;
        int32_t owner_id_;
        int32_t context_id_;
    };

    int32_t eval_expr_for_entity(int32_t owner_id, int32_t expr_id, int32_t context_id) noexcept {
        if (expr_id < 0 || static_cast<size_t>(expr_id) >= eng.compiled_expressions_.size()
            || !eng.expr_valid_[static_cast<size_t>(expr_id)]) {
            return 0;
        }
        RuntimeExprEnv env(*this, owner_id, context_id);
        return from_callback([&] { return ExpressionEvaluator::evaluate(eng.compiled_expressions_[static_cast<size_t>(expr_id)], &env); });
    }

    int32_t get_entity_variable(int32_t entity_id, int32_t var_key) const noexcept {
        int32_t def = (var_key >= 0 && static_cast<size_t>(var_key) < eng.variable_start_values_.size())
            ? eng.variable_start_values_[static_cast<size_t>(var_key)] : 0;
        int32_t kind = entity_id / IDS_PER_KIND;
        if (kind == KIND_CHARACTER) {
            int16_t s = find_char_slot_live_or_pending(entity_id);
            return s >= 0 ? st->var_pool.get(st->characters[s].var_pool_idx, var_key, def) : def;
        }
        if (kind == KIND_PROJECTILE) {
            int16_t s = find_proj_slot_live_or_pending(entity_id);
            return s >= 0 ? st->var_pool.get(st->projectiles[s].state.var_pool_idx, var_key, def) : def;
        }
        if (kind == KIND_AREA_EFFECT) {
            int16_t s = find_area_slot_live_or_pending(entity_id);
            return s >= 0 ? st->var_pool.get(st->areas[s].state.var_pool_idx, var_key, def) : def;
        }
        return def;
    }

    void set_entity_variable(int32_t entity_id, int32_t var_key, int32_t value) noexcept {
        int32_t kind = entity_id / IDS_PER_KIND;
        if (kind == KIND_CHARACTER) {
            int16_t s = find_char_slot_live_or_pending(entity_id);
            if (s >= 0) st->var_pool.set(st->characters[s].var_pool_idx, var_key, value);
        } else if (kind == KIND_PROJECTILE) {
            int16_t s = find_proj_slot_live_or_pending(entity_id);
            if (s >= 0) st->var_pool.set(st->projectiles[s].state.var_pool_idx, var_key, value);
        } else if (kind == KIND_AREA_EFFECT) {
            int16_t s = find_area_slot_live_or_pending(entity_id);
            if (s >= 0) st->var_pool.set(st->areas[s].state.var_pool_idx, var_key, value);
        }
    }

    // ------------------------------------------------------------------------
    // Match & Command Execution (Standard1v1Battle.java & Battle.java @ c82e2d0f)
    // ------------------------------------------------------------------------
    void read_towers(MatchTowerState& out) const noexcept {
        out = MatchTowerState{};
        for (int32_t side = 0; side < 2; ++side) {
            int16_t ks = st->king_slot[side];
            if (ks >= 0 && st->characters[ks].in_use) {
                const CharacterSlot& k = st->characters[ks];
                out.king_alive[side] = k.alive;
                out.king_hp[side] = k.has_hit_points ? k.hp.hit_points : 0;
                out.king_pos[side] = Vec2i{k.x, k.y};
            } else {
                out.king_alive[side] = false;
                out.king_hp[side] = 0;
            }
            out.princess_count[side] = 0;
        }
        for (int32_t i = 0; i < st->holder.live_count; ++i) {
            const EntityRef& er = st->holder.live[i];
            if (er.kind != KIND_CHARACTER) continue;
            const CharacterSlot& c = st->characters[er.slot];
            if (!c.is_tower) continue;
            const UnitRow& u = eng.tables_->units[static_cast<size_t>(c.unit_id)];
            if (u.summoner_tower) {
                int32_t s = c.side & 1;
                if (out.princess_count[s] < 2) {
                    out.princess_hp[s][out.princess_count[s]++] = c.has_hit_points ? c.hp.hit_points : 0;
                }
            }
        }
    }

    int32_t collect_mask_entities(MaskEntity* out, int32_t cap) const noexcept {
        int32_t n = 0;
        auto add_ref = [&](const EntityRef& er) noexcept {
            if (er.kind != KIND_CHARACTER || n >= cap) return;
            const CharacterSlot& c = st->characters[er.slot];
            DeployUnitInfo du = make_deploy_unit_info(*eng.tables_, c.unit_id);
            out[n++] = PlacementSearch::mask_entity(du, c.side, c.x, c.y, c.alive);
        };
        for (int32_t i = 0; i < st->holder.live_count; ++i) add_ref(st->holder.live[i]);
        for (int32_t i = 0; i < st->holder.pending_count; ++i) add_ref(st->holder.pending[i]);
        return n;
    }

    void cast_spell_card(
        int32_t card_id, int32_t card_level_field, int32_t side,
        int32_t x, int32_t y, int32_t deploy_index, int32_t cast_id) {
        // Exact port of BattleWorld.java:1954-2002 (cast): areaEffect -> castProjectiles -> onExecuteAction on king
        const CardRow& card = eng.tables_->cards[static_cast<size_t>(card_id)];
        int32_t area_id = INVALID_ENTITY_ID;
        if (card.area_effect_id != INVALID_ROW_INDEX) {
            const AreaEffectRow& ar = eng.tables_->area_effects[static_cast<size_t>(card.area_effect_id)];
            int32_t packed = PackedLevel::from_level(card_level_field + 1, eng.rarity_table(ar.rarity_id));
            int16_t as = create_area_effect(card.area_effect_id, x, y, side, packed, INVALID_ENTITY_ID, INVALID_ENTITY_ID, cast_id);
            if (as >= 0) area_id = st->areas[as].state.id;
        }
        int32_t first_proj_id = INVALID_ENTITY_ID;
        if (card.projectile_id != INVALID_ROW_INDEX) {
            int16_t ks = st->king_slot[side & 1];
            int32_t king_id = ks >= 0 ? st->characters[ks].id : INVALID_ENTITY_ID;
            int32_t kx = ks >= 0 ? st->characters[ks].x : 9000;
            int32_t ky = ks >= 0 ? st->characters[ks].y : (side == 0 ? 3000 : 29000);
            int32_t kr = ks >= 0 ? st->characters[ks].collision_radius : 1200;
            first_proj_id = ProjectileFlight::cast_spell_projectiles(
                proj_ops, card, card_level_field, side, king_id, kx, ky, kr, x, y, deploy_index, cast_id);
        }
        if (card.on_execute_action_id != INVALID_ROW_INDEX) {
            int32_t cause_id = (first_proj_id != INVALID_ENTITY_ID) ? first_proj_id : area_id;
            int16_t ks = st->king_slot[side & 1];
            if (cause_id != INVALID_ENTITY_ID && ks >= 0) {
                if (ActionHolder* kh = get_or_create_action_holder(st->characters[ks].id)) {
                    kh->schedule(action_env, card.on_execute_action_id, ACTION_OWN_DELAY, true, cause_id);
                }
            }
        }
    }

    bool place_card(
        int32_t card_id,
        int32_t level,
        int32_t side,
        int32_t x,
        int32_t y,
        const DeployCard* custom_deploy_card,
        int32_t pay_kind, // 0=none, 1=evo, 2=mirror, 3=variant
        const EvolutionItem* evo_item,
        const MirrorItem* mirror_item,
        const VariantItem* variant_item) {
        const DeployCard& dc = custom_deploy_card ? *custom_deploy_card : eng.deploy_cards_[static_cast<size_t>(card_id)];
        const CardRow& cr = eng.tables_->cards[static_cast<size_t>(card_id)];

        MaskEntity masks[MAX_ENTITIES];
        int32_t mask_n = collect_mask_entities(masks, MAX_ENTITIES);
        CardPlacementResult result = CardPlacement::place(
            eng.cell_map_view_, dc, x, y, side, masks, mask_n,
            SYMMETRICAL_DEPLOY_SNAP, LANE_BASED_DEPLOY_SEQUENCE, LANE_MIRRORED_LIST_CLIENT_17);

        int32_t deploy_index = st->has_match ? st->match.sides[side & 1].deploy_counter : -1;
        int32_t cast_id = st->has_match ? deploy_index : st->next_own_cast_id--;

        if (result.placed()) {
            if (pay_kind == 1 && evo_item) st->match.play(side, *evo_item);
            else if (pay_kind == 2 && mirror_item) st->match.play_mirror(side, *mirror_item);
            else if (pay_kind == 3 && variant_item) st->match.play_variant(side, *variant_item);
            if (eng.cov != nullptr) {
                eng.cov->hit_card_played(card_id);
                if (evo_item != nullptr && evo_item->index >= 0 && evo_item->index < st->match.sides[side & 1].deck_size) {
                    int32_t base_cid = st->match.sides[side & 1].deck[evo_item->index].card_id;
                    if (base_cid != card_id) eng.cov->hit_card_played(base_cid);
                }
                if (mirror_item != nullptr && mirror_item->index >= 0 && mirror_item->index < st->match.sides[side & 1].deck_size) {
                    int32_t base_cid = st->match.sides[side & 1].deck[mirror_item->index].card_id;
                    if (base_cid != card_id) eng.cov->hit_card_played(base_cid);
                }
                if (variant_item != nullptr && variant_item->index >= 0 && variant_item->index < st->match.sides[side & 1].deck_size) {
                    int32_t base_cid = st->match.sides[side & 1].deck[variant_item->index].card_id;
                    if (base_cid != card_id) eng.cov->hit_card_played(base_cid);
                }
                if ((evo_item != nullptr && evo_item->field == EVO_FIELD_EVOLVED)
                    || cr.table_kind == CARD_TABLE_EVOLVED) {
                    ++eng.cov->evo_card_played;
                }
                if ((evo_item != nullptr && evo_item->field == EVO_FIELD_HERO)
                    || cr.table_kind == CARD_TABLE_HERO_FORM) {
                    ++eng.cov->hero_card_played;
                }
                if (!dc.can_deploy_on_enemy_side) {
                    if (((side & 1) == 0 && result.y >= 17000 && result.y <= 21000)
                        || ((side & 1) == 1 && result.y >= 11000 && result.y <= 15000)) {
                        ++eng.cov->pocket_play;
                    }
                }
            }
        } else {
            if (pay_kind == 1 && evo_item) st->match.placement_refused(side, *evo_item);
            return false;
        }

        if (events && pay_kind) {
            // The placed world object is authoritative even for a mirrored
            // variant or a non-evolved repeat of an evolved deployment.
            events->deploy(side & 1, deploy_index, card_id, mirror_item != nullptr, result.x, result.y);
        }
        // Cast spell or troop card's projectile BEFORE units are made
        if (dc.casts()) {
            cast_spell_card(card_id, level - 1, side, result.x, result.y, deploy_index, cast_id);
        }

        int16_t prev_slot = -1;
        for (int32_t i = 0; i < result.unit_count; ++i) {
            const PlacedUnit& pu = result.units[i];
            if (pu.tunnels) {
                int16_t cslot = create_character(pu.unit.unit_id, side, pu.x, pu.y, level, pu.lane, -1, false);
                if (cslot < 0) continue;
                CharacterSlot& ch = st->characters[cslot];
                ch.deploy_index = deploy_index;
                ch.cast_id = cast_id;
                int16_t ks = st->king_slot[side & 1];
                if (ks >= 0) {
                    ch.x = st->characters[ks].x;
                    ch.y = st->characters[ks].y;
                    ch.movement.explicit_x = result.x;
                    ch.movement.explicit_y = result.y;
                    ch.state = GridEntityState::SPAWN_PATHFIND;
                    ch.deploy_countdown = 0;
                    sync_slot_to_views(cslot);
                }
                holder_add_registered(KIND_CHARACTER, cslot);
                start_character(cslot);
                continue;
            }

            bool waits = (pu.start.state == UNIT_START_STATE_WAITING);
            int16_t cslot = create_character(
                pu.unit.unit_id, side, pu.x, pu.y, level, pu.lane, waits ? pu.start.wait_ms : -1, false);
            if (cslot < 0) continue;
            CharacterSlot& ch = st->characters[cslot];
            ch.deploy_index = deploy_index;
            ch.cast_id = cast_id;

            if (!waits) {
                entered_deploying(cslot);
                run_combat_gate(cslot, ch.is_active(SLOT_TARGETING));
            }
            int32_t new_id = holder_add(KIND_CHARACTER, cslot);
            if (dc.group) {
                ch.chained = true;
                ch.chain_prev_id = (prev_slot >= 0) ? st->characters[prev_slot].id : INVALID_ENTITY_ID;
                ch.chain_next_id = INVALID_ENTITY_ID;
                if (prev_slot >= 0) {
                    st->characters[prev_slot].chain_next_id = new_id;
                }
                prev_slot = cslot;
            }
            start_character(cslot);
        }

        // Troop card that also makes an area effect AFTER units
        if (!dc.is_spell() && cr.area_effect_id != INVALID_ROW_INDEX) {
            cast_spell_card(card_id, level - 1, side, result.x, result.y, deploy_index, cast_id);
        }

        // Notify card deploy listeners
        int32_t played_card_id = card_id;
        if (mirror_item) played_card_id = st->match.sides[side & 1].deck[mirror_item->index].card_id;
        else if (variant_item) played_card_id = st->match.sides[side & 1].deck[variant_item->index].card_id;
        else if (evo_item) played_card_id = st->match.sides[side & 1].deck[evo_item->index].card_id;
        int32_t deployed_cost = cr.mana_cost;
        for (int32_t i = 0; i < st->holder.live_count; ++i) {
            const EntityRef& er = st->holder.live[i];
            if (ActionHolder* ah = existing_action_holder(er)) {
                int32_t owner_side = (er.kind == KIND_CHARACTER) ? st->characters[er.slot].side
                                   : (er.kind == KIND_PROJECTILE) ? st->projectiles[er.slot].state.side
                                   : st->areas[er.slot].state.side;
                ah->hear_card_deploy(action_env, owner_side, side, card_id, played_card_id, deployed_cost);
            }
        }

        // Notify champion slots
        if (st->has_match) {
            champion_card_played(side & 1, card_id, deploy_index);
        }
        return true;
    }

    void release_tracked_cmd(int32_t side, int32_t tracked_cmd_id, bool placed, const EvolutionItem& evo = {}) noexcept {
        if (tracked_cmd_id <= 0) return;
        // Ported from crforge PlayerCommands.java:801-822 @ c82e2d0f:
        // Placed plays & all ability commands become RELEASED once run_tick < tick;
        // refused plays keep their promise until expires_tick (60 ticks after given tick).
        PlayerCommandTracker& tr = st->cmd_trackers[side & 1];
        tr.mark_run(tracked_cmd_id, placed, evo);
    }

    void execute_command(QueuedBattleCommand& cmd) {
        cmd.executed = 1;
        MatchTowerState towers{};
        read_towers(towers);
        int32_t side = cmd.side & 1;

        switch (cmd.kind) {
            case BattleCmdKind::PLAY_CARD: {
                if (!st->has_match) {
                    bool ok = place_card(cmd.card_id, cmd.level, side, cmd.x, cmd.y, nullptr, 0, nullptr, nullptr, nullptr);
                    release_tracked_cmd(side, cmd.tracked_cmd_id, ok);
                    return;
                }
                int32_t d_idx = st->match.deck_index(side, cmd.card_id);
                if (d_idx < 0) {
                    release_tracked_cmd(side, cmd.tracked_cmd_id, false);
                    return;
                }
                EvolutionItem item = st->match.item(side, d_idx);
                int32_t code = st->match.gate(side, d_idx, item.cost, st->tick, towers);
                if (code != MATCH_GATE_OK) {
                    st->match.refused(side, item);
                    release_tracked_cmd(side, cmd.tracked_cmd_id, false, item);
                    return;
                }
                int32_t actual_card_id = item.spell.valid ? item.spell.card_id : cmd.card_id;
                bool placed = false;
                if (item.field != 0 && item.spell.valid) {
                    // Exact port of Standard1v1Battle.java:1772-1774: evolved/hero play inherits stagger of base deck card
                    const DeployCard& ev_base = eng.deploy_cards_[static_cast<size_t>(actual_card_id)];
                    const DeployCard& deck_dc = eng.deploy_cards_[static_cast<size_t>(cmd.card_id)];
                    DeployCard cast_dc = ev_base.with_stagger_of(deck_dc);
                    placed = place_card(actual_card_id, cmd.level, side, cmd.x, cmd.y, &cast_dc, 1, &item, nullptr, nullptr);
                } else {
                    placed = place_card(actual_card_id, cmd.level, side, cmd.x, cmd.y, nullptr, 1, &item, nullptr, nullptr);
                }
                release_tracked_cmd(side, cmd.tracked_cmd_id, placed, item);
                break;
            }
            case BattleCmdKind::PLAY_MIRROR: {
                if (!st->has_match) {
                    release_tracked_cmd(side, cmd.tracked_cmd_id, false);
                    return;
                }
                int32_t d_idx = st->match.deck_index(side, cmd.card_id);
                if (d_idx < 0) {
                    release_tracked_cmd(side, cmd.tracked_cmd_id, false);
                    return;
                }
                MirrorItem item = st->match.mirror_item(side, d_idx, cmd.level);
                int32_t code = st->match.gate(side, d_idx, item.cost, st->tick, towers);
                if (code != MATCH_GATE_OK || !item.has_repeats) {
                    st->match.mirror_refused(side, item);
                    release_tracked_cmd(side, cmd.tracked_cmd_id, false);
                    return;
                }
                const DeployCard& rep_base = eng.deploy_cards_[static_cast<size_t>(item.repeats.card_id)];
                const DeployCard& mir_dc = eng.deploy_cards_[static_cast<size_t>(cmd.card_id)];
                DeployCard repeated = rep_base.with_stagger_of(mir_dc);
                bool placed = place_card(item.repeats.card_id, item.level(), side, cmd.x, cmd.y, &repeated, 2, nullptr, &item, nullptr);
                release_tracked_cmd(side, cmd.tracked_cmd_id, placed);
                break;
            }
            case BattleCmdKind::PLAY_VARIANT: {
                if (!st->has_match) {
                    release_tracked_cmd(side, cmd.tracked_cmd_id, false);
                    return;
                }
                int32_t d_idx = st->match.deck_index(side, cmd.card_id);
                if (d_idx < 0) {
                    release_tracked_cmd(side, cmd.tracked_cmd_id, false);
                    return;
                }
                int32_t opt = cmd.variant_option;
                if (opt < 0) opt = st->match.pick_option(side, cmd.card_id, 0);
                VariantItem item = st->match.variant_item(side, d_idx, opt);
                if (!item.valid) {
                    release_tracked_cmd(side, cmd.tracked_cmd_id, false);
                    return;
                }
                int32_t code = st->match.gate(side, d_idx, item.cost, st->tick, towers);
                if (code != MATCH_GATE_OK) {
                    release_tracked_cmd(side, cmd.tracked_cmd_id, false);
                    return;
                }
                // Exact port of Standard1v1Battle.java:1773: variant inherits stagger of base deck card
                const DeployCard& var_base = eng.deploy_cards_[static_cast<size_t>(item.spell_id)];
                const DeployCard& deck_dc = eng.deploy_cards_[static_cast<size_t>(cmd.card_id)];
                DeployCard cast_dc = var_base.with_stagger_of(deck_dc);
                bool placed = place_card(item.spell_id, cmd.level, side, cmd.x, cmd.y, &cast_dc, 3, nullptr, nullptr, &item);
                release_tracked_cmd(side, cmd.tracked_cmd_id, placed);
                break;
            }
            case BattleCmdKind::USE_ABILITY: {
                if (!st->has_match) {
                    release_tracked_cmd(side, cmd.tracked_cmd_id, false);
                    return;
                }
                int16_t ks = st->king_slot[side];
                if (ks < 0 || !st->characters[ks].alive) {
                    release_tracked_cmd(side, cmd.tracked_cmd_id, false);
                    return;
                }
                int16_t us = find_char_slot_live(cmd.object_id);
                if (us < 0 || st->characters[us].is_tower) {
                    release_tracked_cmd(side, cmd.tracked_cmd_id, false);
                    return;
                }
                CharacterSlot& unit = st->characters[us];
                int32_t slot_idx = -1;
                for (int32_t n = 0; n < 2; ++n) {
                    if (st->champion_slots[side][n].active && champion_slot_follows(st->champion_slots[side][n], side, unit)) {
                        slot_idx = n;
                        break;
                    }
                }
                if (slot_idx < 0) {
                    release_tracked_cmd(side, cmd.tracked_cmd_id, false);
                    return;
                }
                const ChampionSlotState& cs = st->champion_slots[side][slot_idx];
                if (cs.cooldown_ms > 0 || cs.charges == 0) {
                    release_tracked_cmd(side, cmd.tracked_cmd_id, false);
                    return;
                }
                const UnitRow& ur = eng.tables_->units[static_cast<size_t>(unit.unit_id)];
                if (ur.ability_id == INVALID_ROW_INDEX) {
                    release_tracked_cmd(side, cmd.tracked_cmd_id, false);
                    return;
                }
                const AbilityRow& ab = eng.tables_->abilities[static_cast<size_t>(ur.ability_id)];
                if (!ab.champion || unit.timers.ability_ready || unit.is_clone) {
                    release_tracked_cmd(side, cmd.tracked_cmd_id, false);
                    return;
                }
                if ((unit.flags & eng.entity_flags_.ability_disabled) != 0) {
                    release_tracked_cmd(side, cmd.tracked_cmd_id, false);
                    return;
                }
                if (st->match.sides[side].whole_elixir() < ab.mana_cost) {
                    release_tracked_cmd(side, cmd.tracked_cmd_id, false);
                    return;
                }
                if (ab.mana_cost >= 1) {
                    st->match.sides[side].spend(ab.mana_cost * ELIXIR_SCALE);
                }
                if (eng.cov != nullptr) {
                    ++eng.cov->hero_or_champion_ability_used;
                }
                if (st->characters[ks].action_holder_idx >= 0) {
                    st->action_holders[st->characters[ks].action_holder_idx].ability_paid(action_env, unit.id);
                }
                release_tracked_cmd(side, cmd.tracked_cmd_id, true);
                break;
            }
            default:
                break;
        }
    }

    void execute_due_commands() {
        bool any_executed = false;
        for (int32_t i = 0; i < st->commands.count; ++i) {
            QueuedBattleCommand& cmd = st->commands.items[i];
            if (!cmd.executed && cmd.run_tick <= st->tick) {
                // A worker may just have stepped another row. A champion
                // command can run combat callbacks *before* holder.pre_pass.
                // Rebuild the referenced views once, without advancing state.
                if (!any_executed) {
                    auto refresh = [&](const EntityRef* refs, int32_t count) {
                        for (int32_t j = 0; j < count; ++j) {
                            if (refs[j].kind == KIND_CHARACTER) sync_slot_to_views(refs[j].slot);
                        }
                    };
                    refresh(st->holder.live, st->holder.live_count);
                    refresh(st->holder.pending, st->holder.pending_count);
                }
                execute_command(cmd);
                any_executed = true;
            }
        }
        if (any_executed) {
            int32_t w = 0;
            for (int32_t i = 0; i < st->commands.count; ++i) {
                if (!st->commands.items[i].executed) {
                    if (w != i) st->commands.items[w] = st->commands.items[i];
                    ++w;
                }
            }
            st->commands.count = w;
        }
    }

    bool run_update(const MatchTowerState* before = nullptr) {
        MatchTowerState towers{};
        if (!before) read_towers(towers);
        MatchUpdateResult ur = st->match.update(st->tick, before ? *before : towers);
        // Apply fallen-king circle kills (side 0 then side 1)
        for (int32_t side = 0; side < 2; ++side) {
            if ((ur.fallen_king_mask & (1u << side)) == 0) continue;
            int16_t ks = st->king_slot[side];
            if (ks < 0) continue;
            int32_t kx = st->characters[ks].x;
            int32_t ky = st->characters[ks].y;
            int32_t rad = ur.circle_radius[side];
            // Snapshot live list
            EntityRef snap[MAX_ENTITIES];
            int32_t sn = st->holder.live_count;
            std::memcpy(snap, st->holder.live, sizeof(EntityRef) * static_cast<size_t>(sn));
            for (int32_t i = 0; i < sn; ++i) {
                if (snap[i].kind != KIND_CHARACTER) continue;
                const CharacterSlot& c = st->characters[snap[i].slot];
                if (c.side == side && c.has_hit_points && c.alive
                    && LadderMatch::circle_inside(c.x, c.y, kx, ky, rad)) {
                    queue_kill(c.id, INVALID_ENTITY_ID, QueuedHitKind::CIRCLE_KILL);
                }
            }
        }
        if (ur.tick_entities) {
            tick_holder(st->tick);
            return true;
        }
        holder_cleanup();
        return false;
    }

    // Tiebreaker clearing (exact LadderMatch::clearField quirk: removing shifts live[] while index advances!)
    void clearing_remove_at(int32_t live_index) noexcept {
        EntityRef gone = st->holder.live[live_index];
        if (gone.kind == KIND_AREA_EFFECT) {
            st->areas[gone.slot].state.end();
        }
        int32_t gx, gy, gz;
        get_gone_xyz(gone, gx, gy, gz);
        for (int32_t j = live_index; j + 1 < st->holder.live_count; ++j) {
            st->holder.live[j] = st->holder.live[j + 1];
        }
        --st->holder.live_count;
        entity_leaving(gone);
        for (int32_t k = 0; k < st->holder.pending_count; ++k) notify_entity_removed_to(st->holder.pending[k], gone, gx, gy, gz);
        for (int32_t k = 0; k < st->holder.live_count; ++k) notify_entity_removed_to(st->holder.live[k], gone, gx, gy, gz);
        if (ActionHolder* ah = existing_action_holder(gone)) ah->released(action_env);
        free_entity_slot(gone);
    }

    int32_t tiebreak_clear_field() noexcept {
        int32_t count = 0;
        int32_t index = 0;
        while (index < st->holder.live_count && st->holder.live[index].id < KIND_AREA_EFFECT * IDS_PER_KIND) {
            ++index;
        }
        for (; index < st->holder.live_count; ++index) {
            EntityRef er = st->holder.live[index];
            if (er.kind == KIND_PROJECTILE || er.kind == KIND_AREA_EFFECT) {
                clearing_remove_at(index);
                ++count;
                continue;
            }
            if (er.kind == KIND_CHARACTER) {
                CharacterSlot& ch = st->characters[er.slot];
                if (ch.is_tower) continue;
                if (!ch.has_hit_points) {
                    clearing_remove_at(index);
                    ++count;
                    continue;
                }
                resume_character(er.slot);
                queue_kill(ch.id, INVALID_ENTITY_ID, QueuedHitKind::CLEARING_KILL);
                ++count;
            }
        }
        return count;
    }

    void tiebreak_drain_towers(int32_t step) noexcept {
        for (int32_t side = 0; side < 2; ++side) {
            for (int32_t i = 0; i < st->holder.live_count; ++i) {
                const EntityRef& er = st->holder.live[i];
                if (er.kind != KIND_CHARACTER) continue;
                const CharacterSlot& c = st->characters[er.slot];
                if (c.is_tower && (c.side & 1) == side && eng.tables_->units[static_cast<size_t>(c.unit_id)].summoner_tower) {
                    queue_drain(er.slot, step);
                }
            }
            if (st->king_slot[side] >= 0) {
                queue_drain(st->king_slot[side], step);
            }
        }
    }

    void record_step_phase_coverage(
        bool was_overtime, bool was_tiebreak, bool was_ended,
        const bool king_inactive_before[2], const MatchTowerState& towers_after) noexcept {
        if (eng.cov == nullptr || !st->has_match) return;
        if (!was_overtime && st->match.timeline.overtime()) {
            ++eng.cov->overtime_entered;
        }
        if (!was_tiebreak && st->match.tiebreak_ms > 0) {
            ++eng.cov->tiebreaker_entered;
        }
        if (!was_ended && st->match.ended && st->match.timeline.overtime() && st->match.tiebreak_ms == 0) {
            ++eng.cov->sudden_death_win;
        }
        for (int32_t side = 0; side < 2; ++side) {
            if (!king_inactive_before[side]) continue;
            int16_t ks = st->king_slot[side];
            if (ks >= 0 && st->characters[ks].in_use && st->characters[ks].alive) {
                bool now_inactive = (st->characters[ks].flags & eng.entity_flags_.inactive) != 0;
                if (!now_inactive && towers_after.princess_count[side] == 2) {
                    ++eng.cov->king_tower_activated_early;
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Top-level Battle::step() (EXACT Battle.java @ c82e2d0f)
    // ------------------------------------------------------------------------
    void run_battle_step() {
        MatchTowerState towers{};
        read_towers(towers);
        if (st->has_match && st->match.is_over(towers)) {
            return;
        }
        const bool track_cov = (eng.cov != nullptr && st->has_match);
        const bool was_overtime = track_cov ? st->match.timeline.overtime() : false;
        const bool was_tiebreak = track_cov ? (st->match.tiebreak_ms > 0) : false;
        const bool was_ended = track_cov ? st->match.ended : false;
        bool king_inactive_before[2] = {false, false};
        if (track_cov) {
            for (int32_t side = 0; side < 2; ++side) {
                int16_t ks = st->king_slot[side];
                if (ks >= 0 && st->characters[ks].in_use && st->characters[ks].alive) {
                    king_inactive_before[side] = (st->characters[ks].flags & eng.entity_flags_.inactive) != 0;
                }
            }
        }
        st->clock_ms = wrap_add(st->clock_ms, TICK_MS);
        if (st->has_match) {
            st->match.before_commands(towers);
            st->match_ended = st->match.ended;

            TiebreakCallbacks tcb{};
            tcb.ctx = this;
            tcb.clear_field = [](void* ctx) noexcept -> int32_t {
                return static_cast<BattleStepContext*>(ctx)->tiebreak_clear_field();
            };
            tcb.run_update = [](void* ctx) -> bool {
                return static_cast<BattleStepContext*>(ctx)->run_update();
            };
            tcb.drain_towers = [](void* ctx, int32_t step) noexcept {
                static_cast<BattleStepContext*>(ctx)->tiebreak_drain_towers(step);
            };
            tcb.holder_cleanup = [](void* ctx) noexcept {
                static_cast<BattleStepContext*>(ctx)->holder_cleanup();
            };
            tcb.read_towers = [](void* ctx, MatchTowerState& out) noexcept {
                static_cast<BattleStepContext*>(ctx)->read_towers(out);
            };
            tcb.step_end_drain_cleanup = [](void* ctx) {
                auto* self = static_cast<BattleStepContext*>(ctx);
                self->drain_hit_queue();
                self->holder_cleanup();
            };
            tcb.run_commands = [](void* ctx) {
                static_cast<BattleStepContext*>(ctx)->execute_due_commands();
            };
            tcb.set_hits_held = [](void* ctx, bool held) noexcept {
                static_cast<BattleStepContext*>(ctx)->st->hits_held = held;
            };

            if (st->match.replaces_step(towers, tcb)) {
                if (track_cov) {
                    read_towers(towers);
                    record_step_phase_coverage(was_overtime, was_tiebreak, was_ended, king_inactive_before, towers);
                }
                st->tick = wrap_add(st->tick, 1);
                return;
            }
        }
        // before_commands only updates match bookkeeping. Commands may change
        // tower state, so reuse the entry readout only on a command-free tick.
        const bool commands = st->commands.count != 0;
        if (commands) execute_due_commands();
        bool ticked = st->has_match ? run_update(commands ? nullptr : &towers) : (tick_holder(st->tick), true);
        if (st->has_match) {
            read_towers(towers);
            st->match.after_tick(ticked, towers);
            st->match_ended = st->match.ended;
            if (track_cov) {
                record_step_phase_coverage(was_overtime, was_tiebreak, was_ended, king_inactive_before, towers);
            }
        }
        st->tick = wrap_add(st->tick, 1);
    }

    // ------------------------------------------------------------------------
    // Host Callback Table Initialization (ActionHostOps, ProjectileHostOps, AreaEffectHostOps, ValidatorQueries)
    // ------------------------------------------------------------------------
    void init_host_tables() noexcept;
};

// ============================================================================
// BattleStepContext::init_host_tables() 鈥?Wire ALL Host Callback Tables Cleanly
// ============================================================================
void BattleStepContext::init_host_tables() noexcept {
    // 1. ValidatorQueries (exact port of BattleValidatorQueries.java @ c82e2d0f)
    val_queries = ValidatorQueries::standard_1v1();
    val_queries.ctx = this;
    val_queries.carries_ignored_buff_fn = nullptr;
    val_queries.pending_damage_accepted_fn = [](void* ctx, const TargetView& target, int32_t amount) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = target.view_slot >= 0 ? target.view_slot : self->find_char_slot_live_or_pending(target.id());
        if (s < 0) return false;
        const CharacterSlot& c = self->st->characters[s];
        if (!c.has_hit_points) return false;
        if (c.hp.shield > 0) return false;
        // Exact port of BattleValidatorQueries.java:71 -> WorldEntity.java:1492-1493: untouchable() == untouchable(true)
        if (self->character_untouchable(s, true)) return false;
        int32_t reduced = self->buff_modify_incoming_damage(c, amount);
        return (reduced > 1 ? reduced : 1) >= c.hp.hit_points;
    };
    val_queries.pending_damage_is_recent_fn = [](void* ctx, const TargetView& target, int32_t duration) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = target.view_slot >= 0 ? target.view_slot : self->find_char_slot_live_or_pending(target.id());
        if (s < 0) return false;
        const CharacterSlot& c = self->st->characters[s];
        if (!c.is_active(SLOT_TARGETING)) return false;
        const UnitRow& u = self->eng.tables_->units[static_cast<size_t>(c.unit_id)];
        int32_t windup = c.targeting.dash_windup_ms;
        return windup > 0 && u.dash_immune_to_damage_time_ms >= 1 && windup <= duration;
    };
    val_queries.attack_sequence_rejects_fn = [](void* ctx, const TargetView& target) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = target.view_slot >= 0 ? target.view_slot : self->find_char_slot_live_or_pending(target.id());
        return s >= 0 && self->character_untouchable(s, true);
    };
    val_queries.unkillable_fn = nullptr;
    val_queries.pending_damage_buff_holds_fn = [](void* ctx, const TargetView& target) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = target.view_slot >= 0 ? target.view_slot : self->find_char_slot_live_or_pending(target.id());
        if (s < 0) return false;
        const CharacterSlot& c = self->st->characters[s];
        for (int32_t i = 0; i < c.buffs.count; ++i) {
            const BuffRow& br = self->eng.tables_->buffs[static_cast<size_t>(c.buffs.at(self->st->buff_pool, i).buff_id)];
            if (br.heal_type_id != INVALID_ROW_INDEX || br.heal_per_second >= 1) return true;
        }
        return false;
    };
    val_queries.committed_damage_fn = [](void* ctx, const TargetView& target, int32_t key) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = target.view_slot >= 0 ? target.view_slot : self->find_char_slot_live_or_pending(target.id());
        if (s < 0) return 0;
        const UnitRow& u = self->eng.tables_->units[static_cast<size_t>(self->st->characters[s].unit_id)];
        const RarityTable& rt = self->eng.rarity_table(u.rarity_id);
        return LevelScaling::hitpoints(
            self->eng.scaling_globals_, u.hitpoints, key, &rt, u.king != 0, u.summoner_tower != 0);
    };

    // 2. SpawnHostCallbacks
    spawn_cb = SpawnHostCallbacks{};
    spawn_cb.ctx = this;
    spawn_cb.building_placement_ex = [](void* ctx, int32_t x, int32_t y, const SpawnObject& owner, const DeployUnitInfo& child) noexcept -> Vec2i {
        // Exact port of CharacterSpawns.java:1486-1564 (buildingPlacement / cellStandable / buildingOver)
        auto* self = static_cast<BattleStepContext*>(ctx);
        const int32_t max_x = self->eng.tile_map_.width * TileMap::CELL_UNITS - 1;
        const int32_t max_y = self->eng.tile_map_.height * TileMap::CELL_UNITS - 1;
        const int32_t clamped_x = std::max(int32_t{0}, std::min(x, max_x));
        const int32_t clamped_y = std::max(int32_t{0}, std::min(y, max_y));
        const int32_t radius = child.collision_radius;
        const int32_t column = clamped_x / TileMap::CELL_UNITS;
        const int32_t start = clamped_y / TileMap::CELL_UNITS;
        auto cell_standable = [&](int32_t col, int32_t row) noexcept -> bool {
            if (col < 0 || row < 0 || col >= self->st->grid.width || row >= self->st->grid.height) {
                return false;
            }
            return CellTests::cell_blocked(
                self->st->grid, col * TileMap::CELL_UNITS, row * TileMap::CELL_UNITS) == 0;
        };
        auto building_over = [&](int32_t px, int32_t py, int32_t rad, int32_t excluded_id) noexcept -> bool {
            for (int32_t i = 0; i < self->st->holder.live_count; ++i) {
                const EntityRef& er = self->st->holder.live[i];
                if (er.kind != KIND_CHARACTER || er.id == excluded_id) continue;
                const CharacterSlot& b = self->st->characters[er.slot];
                if (!b.building) continue;
                const int32_t dx = wrap_sub(px, b.x);
                const int32_t dy = wrap_sub(py, b.y);
                const int32_t squared = wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy));
                const int32_t reach = wrap_add(b.collision_radius, rad);
                const int32_t reach_sq = wrap_mul(reach, reach);
                if (squared != INT32_MAX
                    && static_cast<uint32_t>(squared) < static_cast<uint32_t>(reach_sq)) {
                    return true;
                }
            }
            return false;
        };
        if (!building_over(clamped_x, clamped_y, radius, owner.entity_id) && cell_standable(column, start)) {
            return Vec2i{clamped_x, clamped_y};
        }
        const bool down = (owner.side & 1) == 0;
        const int32_t footprint = (child.tile_size_override > 0)
            ? child.tile_size_override
            : ((child.collision_radius + 499) / 500 + 1);
        constexpr int32_t PLACEMENT_ROWS = 9;
        for (int32_t k = 1; k <= PLACEMENT_ROWS; ++k) {
            const int32_t row = down ? (start - k) : (start + k);
            const int32_t low = row - footprint / 2;
            const int32_t high = row + footprint / 2;
            if (!cell_standable(column, low) || !cell_standable(column, high)) {
                continue;
            }
            const int32_t middle = ((low + high) / 2) * TileMap::CELL_UNITS;
            if (building_over(clamped_x, middle, radius, INVALID_ENTITY_ID)) {
                continue;
            }
            return Vec2i{clamped_x, (low + (down ? -footprint : footprint)) * TileMap::CELL_UNITS};
        }
        return Vec2i{x, y};
    };
    spawn_cb.spawn_characters = [](void* ctx, const SpawnArguments& args, int32_t* out_ids, int32_t max_children) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int32_t uid = args.configuration.unit_id;
        if (uid == INVALID_ROW_INDEX) return 0;
        const UnitRow& cu = self->eng.tables_->units[static_cast<size_t>(uid)];
        const RarityTable& crt = self->eng.rarity_table(cu.rarity_id);
        int32_t src_side = args.has_source ? args.source.side : 0;
        int32_t src_level = args.level == SPAWN_SOURCE_LEVEL
            ? (args.has_source ? args.source.packed_level : 0) : args.level;
        int32_t child_level = PackedLevel::level(PackedLevel::pack(src_level, crt));

        struct PassCtx { const CellMapView* map; int32_t r; };
        PassCtx pctx{&self->eng.cell_map_view_, cu.collision_radius};
        auto pass_fn = [](int32_t px, int32_t py, void* c) noexcept -> bool {
            auto* p = static_cast<PassCtx*>(c);
            return SpawnPassable::passable(*p->map, px, py, p->r);
        };

        // CharacterSpawns.java:1124-1197 @ c82e2d0f
        int16_t src_char_slot = -1;
        if (args.has_source) {
            int16_t ss = self->find_char_slot_live_or_pending(args.source.entity_id);
            if (ss >= 0 && !self->st->characters[ss].is_tower) {
                src_char_slot = ss;
            }
        }
        int32_t turn = 0;
        bool pushback = args.spawn_pushback;
        if (src_char_slot >= 0) {
            const CharacterSlot& sc = self->st->characters[src_char_slot];
            const UnitRow& su = self->eng.tables_->units[static_cast<size_t>(sc.unit_id)];
            if (args.radius != 0 && su.spawn_angle_shift != 0) {
                turn = wrap_add(su.spawn_angle_shift, fixed::angle_of_vector(sc.dir_x, sc.dir_y));
            }
            if (su.death_spawn_pushback != 0) {
                pushback = true;
            }
        }

        int32_t made = 0;
        int32_t count = std::min(args.count, max_children);
        for (int32_t i = 0; i < count; ++i) {
            Vec2i pos{args.x, args.y};
            SpawnPlacement::position(args.x, args.y, i, args.count, args.no_offset, args.radius, turn, SPAWN_NO_REACH, 0, 0, +pass_fn, &pctx, pos);
            if (args.radius != 0 && args.const_priority) {
                int32_t lane = LaneAssignment::lane(self->eng.tile_map_, args.x, args.y, -1, 0);
                pos = SpawnPlacement::mirrored(pos, args.x, args.y, lane, src_side & 1);
            }
            int32_t mx = arena_inset(pos.x, self->eng.tile_map_.width);
            int32_t my = arena_inset(pos.y, self->eng.tile_map_.height);
            int16_t cs = self->create_character(uid, src_side, mx, my, child_level, -1, -1, true);
            if (cs < 0) continue;
            CharacterSlot& ch = self->st->characters[cs];
            if (args.has_source) ch.cast_id = args.source.cast_id;
            if (args.radius != 0 && pushback) {
                // CharacterEntity.flyBackFrom(args.x, args.y) (CharacterEntity.java:969-984)
                constexpr int32_t DEATH_PUSHBACK_STEP = 250;
                int32_t ring_x = ch.x;
                int32_t ring_y = ch.y;
                ch.movement.target_x = ring_x;
                ch.movement.target_y = ring_y;
                ch.x = args.x;
                ch.y = args.y;
                ch.prev_x = args.x;
                ch.prev_y = args.y;
                int64_t dx = static_cast<int64_t>(ring_x) - static_cast<int64_t>(args.x);
                int64_t dy = static_cast<int64_t>(ring_y) - static_cast<int64_t>(args.y);
                int64_t sq = dx * dx + dy * dy;
                int32_t dist = fixed::isqrt64(sq);
                ch.movement.block_countdown = fixed::div(dist, DEATH_PUSHBACK_STEP);
                ch.movement.pushback_budget = DEATH_PUSHBACK_STEP;
            }
            if (args.const_priority) {
                int32_t d = wrap_mul(i, 80);
                ch.squared_distance_reduction = wrap_mul(d, d);
            }
            int32_t dep_ms = args.deploy_time_ms > 0 ? args.deploy_time_ms : cu.deploy_time_ms;
            if (args.use_deploy || (cu.hitpoints == 0 && dep_ms >= 1 && cu.spawn_pathfind_speed == 0)) {
                self->set_entity_state(cs, GridEntityState::DEPLOYING);
            }
            if (args.deploy_time_ms != 0) {
                if (ch.state != GridEntityState::CLONE_SETUP) {
                    self->set_entity_state(cs, GridEntityState::DEPLOYING);
                }
                ch.deploy_countdown = args.deploy_time_ms;
                if (src_char_slot >= 0) {
                    ch.dir_x = self->st->characters[src_char_slot].dir_x;
                    ch.dir_y = self->st->characters[src_char_slot].dir_y;
                } else {
                    ch.dir_x = 0;
                    ch.dir_y = area_y_direction(src_side);
                }
            }
            bool src_is_clone = (src_char_slot >= 0 && self->st->characters[src_char_slot].is_clone);
            if (!src_is_clone && args.has_source) {
                EntityRef sref{};
                if (self->find_entity_ref_live_or_pending(args.source.entity_id, sref)) {
                    if (sref.kind == KIND_AREA_EFFECT) src_is_clone = self->st->areas[sref.slot].state.is_clone;
                    else if (sref.kind == KIND_PROJECTILE) src_is_clone = self->st->projectiles[sref.slot].state.is_clone;
                }
            }
            if (src_is_clone) {
                ch.is_clone = true;
                if (ch.has_hit_points) {
                    ch.hp.hit_points = 1;
                    ch.hp.maximum = 1;
                    if (ch.hp.shield >= 1) ch.hp.shield = 1;
                }
            }
            ch.start_on_admission = true;
            int32_t cid = self->holder_add_registered(KIND_CHARACTER, cs);
            if (args.death_spawn && DEATH_SPAWN_IMMUNE_FIRST_TICK) {
                ch.timers.spawn_immune = true;
            }
            if (args.action_id != INVALID_ROW_INDEX) {
                if (ActionHolder* ah = self->get_or_create_action_holder(cid)) {
                    ah->schedule(self->action_env, args.action_id, ACTION_OWN_DELAY, false, args.has_source ? args.source.entity_id : INVALID_ENTITY_ID);
                }
            }
            out_ids[made++] = cid;
            if (args.has_source) {
                EntityRef sref{};
                if (self->find_entity_ref_live_or_pending(args.source.entity_id, sref)) {
                    if (ActionHolder* sah = self->existing_action_holder(sref)) {
                        sah->child_spawned(self->st->action_storage, cid);
                    }
                }
            }
        }
        return made;
    };
    spawn_cb.link_into_group = [](void* ctx, int32_t source_id, int32_t child_id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ss = self->find_char_slot_live_or_pending(source_id);
        int16_t cs = self->find_char_slot_live_or_pending(child_id);
        if (ss < 0 || cs < 0) return;
        // Append child to tail of source's chain
        int16_t tail = ss;
        for (int32_t g = 0; g < 32; ++g) {
            int32_t nxt = self->st->characters[tail].chain_next_id;
            if (nxt == INVALID_ENTITY_ID) break;
            int16_t ns = self->find_char_slot_live_or_pending(nxt);
            if (ns < 0) break;
            tail = ns;
        }
        self->st->characters[tail].chained = true;
        self->st->characters[tail].chain_next_id = self->st->characters[cs].id;
        self->st->characters[cs].chained = true;
        self->st->characters[cs].chain_prev_id = self->st->characters[tail].id;
        self->st->characters[cs].chain_next_id = INVALID_ENTITY_ID;
    };
    spawn_cb.hand_over_champion = [](void* ctx, int32_t /*source_id*/, int32_t child_id) noexcept {
        // BattleWorld.java:2674-2681 + TowerEntity.java:470-498 (championSpawned)
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t cs_slot = self->find_char_slot_live_or_pending(child_id);
        if (cs_slot < 0) return;
        const CharacterSlot& ch = self->st->characters[cs_slot];
        int32_t side = ch.side & 1;
        int32_t uid = ch.unit_id;
        int32_t idx = ch.deploy_index;
        if (!self->st->champion_slots[side][0].active) return;
        for (int32_t n = 0; n < 2; ++n) {
            ChampionSlotState& s = self->st->champion_slots[side][n];
            if (s.active && s.champion_unit_id == uid) {
                self->follow_champion_slot(side, n, idx);
                return;
            }
        }
        int32_t take = -1;
        ChampionSlotState& first = self->st->champion_slots[side][0];
        ChampionSlotState& second = self->st->champion_slots[side][1];
        if (first.champion_unit_id == INVALID_ROW_INDEX) {
            take = 0;
        } else if (second.active && second.champion_unit_id == INVALID_ROW_INDEX) {
            take = 1;
        } else if (first.allow_dynamic_reassignments && second.active && second.deploy_index > first.deploy_index) {
            take = 0;
        } else if (second.active && second.allow_dynamic_reassignments && first.deploy_index > second.deploy_index) {
            take = 1;
        }
        if (take >= 0) {
            self->assign_champion_slot(side, take, uid);
            self->follow_champion_slot(side, take, idx);
        }
    };
    spawn_cb.spawn_area_effect = [](void* ctx, const SpawnAreaEffectSpec& spec, const SpawnObject& owner, const SpawnObject& source, int32_t /*phase*/) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int32_t x = spec.has_location_xy ? spec.loc_x : owner.x;
        int32_t y = spec.has_location_xy ? spec.loc_y : owner.y;
        x = wrap_add(x, spec.offset_x);
        y = wrap_add(y, wrap_mul(area_y_direction(owner.side), spec.offset_y));
        const AreaEffectRow& ar = self->eng.tables_->area_effects[static_cast<size_t>(spec.area_effect_id)];
        int32_t follow_id = (ar.follows_parent != 0) ? owner.entity_id : INVALID_ENTITY_ID;
        int16_t as = self->create_area_effect(
            spec.area_effect_id, x, y, source.side, source.packed_level, source.entity_id, follow_id, source.cast_id);
        if (as >= 0) {
            EntityRef sref{};
            bool src_clone = false;
            if (self->find_entity_ref_live_or_pending(source.entity_id, sref)) {
                if (sref.kind == KIND_CHARACTER) src_clone = self->st->characters[sref.slot].is_clone;
                else if (sref.kind == KIND_AREA_EFFECT) src_clone = self->st->areas[sref.slot].state.is_clone;
                else if (sref.kind == KIND_PROJECTILE) src_clone = self->st->projectiles[sref.slot].state.is_clone;
            }
            if (src_clone) {
                self->st->areas[as].state.is_clone = true;
            }
            if (spec.on_spawned_action_id != INVALID_ROW_INDEX) {
                if (ActionHolder* ah = self->get_or_create_action_holder(self->st->areas[as].state.id)) {
                    ah->schedule(self->action_env, spec.on_spawned_action_id, ACTION_OWN_DELAY, false, source.entity_id, spec.context_id);
                }
            }
        }
    };
    spawn_cb.spawn_projectile = [](void* ctx, const SpawnProjectileSpec& spec, const SpawnObject& owner, bool has_target_id, int32_t target_id, int32_t /*phase*/) noexcept {
        // Exact port of BattleWorld.java:3059-3079 (actionProjectile)
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ps = self->alloc_projectile_slot();
        if (ps < 0) return;
        ProjectileState& p = self->st->projectiles[ps].state;
        p.init(spec.projectile_id, owner.side);
        int32_t sx = owner.x;
        int32_t sy = owner.y;
        int32_t owner_z = 0;
        if (spec.spawn_class) {
            int16_t os = self->find_char_slot_live_or_pending(owner.entity_id);
            if (os >= 0) owner_z = self->st->characters[os].z_total();
        }
        int32_t sz = wrap_add(spec.start_height, owner_z);
        int32_t hx = spec.has_aim_x ? spec.aim_x : sx;
        int32_t hy = spec.has_aim_y ? spec.aim_y : sy;
        int32_t live_target = INVALID_ENTITY_ID;
        if (has_target_id && target_id != INVALID_ENTITY_ID) {
            int32_t tx = 0;
            int32_t ty = 0;
            if (self->get_entity_xy(target_id, tx, ty)) {
                live_target = target_id;
                if (spec.start_offset != 0) {
                    Vec2i toward{wrap_sub(tx, sx), wrap_sub(ty, sy)};
                    fixed::normalize(toward, spec.start_offset);
                    sx = wrap_add(sx, toward.x);
                    sy = wrap_add(sy, toward.y);
                }
            }
        }
        self->from_callback([&] { ProjectileLauncher::launch_from_action(
            p, owner.entity_id, live_target, sx, sy, sz, hx, hy, self->proj_ops); });
        self->register_projectile_entity(ps, INVALID_ENTITY_ID);
    };

    // 3. ActionHostOps
    action_ops = ActionHostOps{};
    action_ops.ctx = this;
    action_ops.tables = eng.tables_;
    action_ops.context_pool = nullptr;
    action_ops.on_starting = [](void* ctx, int32_t /*owner_id*/, int32_t action_id, int32_t /*phase*/, bool /*queued*/) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        CoverageStats* cov = self->eng.cov;
        if (cov == nullptr) return;
        if (action_id >= 0 && static_cast<size_t>(action_id) < self->eng.tables_->actions.size()) {
            const int32_t ct = self->eng.tables_->actions[static_cast<size_t>(action_id)].class_type;
            cov->hit_action_class(ct);
            if (ct == ACT_CLONE) ++cov->clone_triggered;
            else if (ct == ACT_ARC_PULL_TO_POSITION) ++cov->pull_applied;
            else if (ct == ACT_KNOCKBACK || ct == ACT_DO_PUSHBACK_FROM_INSTIGATOR || ct == ACT_DAMAGING_PUSH_BACK) {
                ++cov->knockback_applied;
            }
        }
    };
    action_ops.on_scheduled_hook = [](void* ctx, int32_t /*owner_id*/, int32_t action_id, int32_t delay) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        CoverageStats* cov = self->eng.cov;
        if (cov == nullptr || delay <= 0) return;
        if (action_id >= 0 && static_cast<size_t>(action_id) < self->eng.tables_->actions.size()) {
            const int32_t ct = self->eng.tables_->actions[static_cast<size_t>(action_id)].class_type;
            if (ct == ACT_GROUP || ct == ACT_SELECT) {
                cov->hit_action_class(ct);
            }
        }
    };

    action_ops.in_pending_pass = [](void* ctx) noexcept -> bool {
        return static_cast<BattleStepContext*>(ctx)->st->holder.in_pending_pass;
    };
    action_ops.battle_tick = [](void* ctx) noexcept -> int32_t {
        return static_cast<BattleStepContext*>(ctx)->st->tick;
    };
    action_ops.arena_tile_width = [](void* ctx) noexcept -> int32_t {
        return static_cast<BattleStepContext*>(ctx)->eng.tile_map_.width;
    };
    action_ops.random_next = [](void* ctx, int32_t range) noexcept -> int32_t {
        return static_cast<BattleStepContext*>(ctx)->st->rng.next(range);
    };
    action_ops.holder_of = [](void* ctx, int32_t entity_id) noexcept -> ActionHolder* {
        return static_cast<BattleStepContext*>(ctx)->get_or_create_action_holder(entity_id);
    };
    action_ops.is_live_object = [](void* ctx, int32_t entity_id) noexcept -> bool {
        EntityRef ref{};
        return static_cast<BattleStepContext*>(ctx)->find_entity_ref_live(entity_id, ref);
    };
    action_ops.is_live_or_queued = [](void* ctx, int32_t entity_id) noexcept -> bool {
        EntityRef ref{};
        return static_cast<BattleStepContext*>(ctx)->find_entity_ref_live_or_pending(entity_id, ref);
    };
    action_ops.eval_expr = [](void* ctx, int32_t owner_id, int32_t expr_id, int32_t context_id) noexcept -> int32_t {
        return static_cast<BattleStepContext*>(ctx)->eval_expr_for_entity(owner_id, expr_id, context_id);
    };
    action_ops.matches_filter = [](void* ctx, int32_t filter_id, int32_t cand_id, int32_t asker_id, bool has_asker) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t cs = self->find_char_slot_live_or_pending(cand_id);
        if (cs < 0) return false;
        int32_t ateam = 0;
        std::string_view arow{};
        if (asker_id != INVALID_ENTITY_ID) {
            int16_t as = self->find_char_slot_live_or_pending(asker_id);
            if (as >= 0) {
                ateam = self->st->characters[as].side == SpatialIndex::NEUTRAL_SIDE ? 2 : (self->st->characters[as].side & 1);
                arow = self->eng.tables_->str(self->eng.tables_->units[static_cast<size_t>(self->st->characters[as].unit_id)].name);
            } else {
                int16_t aes = self->find_area_slot_live_or_pending(asker_id);
                if (aes >= 0) {
                    ateam = self->st->areas[aes].state.side == SpatialIndex::NEUTRAL_SIDE ? 2 : (self->st->areas[aes].state.side & 1);
                    arow = self->eng.tables_->str(self->eng.tables_->area_effects[static_cast<size_t>(self->st->areas[aes].state.row_index)].name);
                } else {
                    int16_t ps = self->find_proj_slot_live_or_pending(asker_id);
                    if (ps >= 0) {
                        ateam = self->st->projectiles[ps].state.side == SpatialIndex::NEUTRAL_SIDE ? 2 : (self->st->projectiles[ps].state.side & 1);
                        arow = self->eng.tables_->str(self->eng.tables_->projectiles[static_cast<size_t>(self->st->projectiles[ps].state.row_index)].name);
                    }
                }
            }
        }
        return self->matches_filter_char(filter_id, cs, ateam, arow, has_asker && cand_id == asker_id, has_asker ? asker_id : INVALID_ENTITY_ID);
    };
    action_ops.entity_x = [](void* ctx, int32_t id) noexcept -> int32_t {
        int32_t x = 0, y = 0;
        static_cast<BattleStepContext*>(ctx)->get_entity_xy(id, x, y);
        return x;
    };
    action_ops.entity_y = [](void* ctx, int32_t id) noexcept -> int32_t {
        int32_t x = 0, y = 0;
        static_cast<BattleStepContext*>(ctx)->get_entity_xy(id, x, y);
        return y;
    };
    action_ops.entity_heading = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? fixed::angle_of_vector(self->st->characters[s].dir_x, self->st->characters[s].dir_y) : 0;
    };
    action_ops.entity_side = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        EntityRef ref{};
        if (!self->find_entity_ref_live_or_pending(id, ref)) return 0;
        if (ref.kind == KIND_CHARACTER) return self->st->characters[ref.slot].side;
        if (ref.kind == KIND_PROJECTILE) return self->st->projectiles[ref.slot].state.side;
        if (ref.kind == KIND_AREA_EFFECT) return self->st->areas[ref.slot].state.side;
        return 0;
    };
    action_ops.entity_team = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int32_t s = self->action_ops.entity_side(ctx, id);
        return s == SpatialIndex::NEUTRAL_SIDE ? 2 : (s & 1);
    };
    action_ops.entity_state = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? self->st->characters[s].state : 0;
    };
    action_ops.entity_alive = [](void* ctx, int32_t id) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? self->st->characters[s].alive : false;
    };
    action_ops.entity_is_character = [](void* ctx, int32_t id) noexcept -> bool {
        return static_cast<BattleStepContext*>(ctx)->find_char_slot_live_or_pending(id) >= 0;
    };
    action_ops.entity_is_area_effect = [](void* ctx, int32_t id) noexcept -> bool {
        return static_cast<BattleStepContext*>(ctx)->find_area_slot_live_or_pending(id) >= 0;
    };
    action_ops.entity_is_king_tower = [](void* ctx, int32_t id) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 && self->eng.tables_->units[static_cast<size_t>(self->st->characters[s].unit_id)].king != 0;
    };
    action_ops.entity_has_movement = [](void* ctx, int32_t id) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 && self->st->characters[s].movement_component;
    };
    action_ops.entity_in_the_air = [](void* ctx, int32_t id) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return false;
        const CharacterSlot& c = self->st->characters[s];
        return c.state == GridEntityState::JUMPING
            || (c.state == GridEntityState::DASHING && self->eng.tables_->units[static_cast<size_t>(c.unit_id)].jump_height >= 1);
    };
    action_ops.entity_layer_ground = [](void* ctx, int32_t id) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 && !self->st->characters[s].air;
    };
    action_ops.entity_targeting_active = [](void* ctx, int32_t id) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 && self->st->characters[s].is_active(SLOT_TARGETING);
    };
    action_ops.entity_unit_global_id = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? self->eng.tables_->units[static_cast<size_t>(self->st->characters[s].unit_id)].global_id : ACTION_NO_UNIT_ROW;
    };
    action_ops.entity_packed_level = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        EntityRef ref{};
        if (!self->find_entity_ref_live_or_pending(id, ref)) return 0;
        if (ref.kind == KIND_CHARACTER) return self->st->characters[ref.slot].packed_level;
        if (ref.kind == KIND_PROJECTILE) return self->st->projectiles[ref.slot].state.packed_level;
        if (ref.kind == KIND_AREA_EFFECT) return self->st->areas[ref.slot].state.packed_level;
        return 0;
    };
    action_ops.entity_tags = [](void* ctx, int32_t id) noexcept -> TagMask {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? TagMask{self->st->characters[s].flags, 0} : TagMask{};
    };
    action_ops.entity_hit_points = [](void* ctx, int32_t id) noexcept -> HitPoints* {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return (s >= 0 && self->st->characters[s].has_hit_points) ? &self->st->characters[s].hp : nullptr;
    };
    action_ops.entity_hit_speed_scale = [](void* ctx, int32_t id, int32_t base_v) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? self->buff_hit_speed(self->st->characters[s], base_v) : base_v;
    };
    action_ops.entity_spawn_rate = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? self->buff_spawn_rate(self->st->characters[s]) : 100;
    };
    action_ops.entity_age_ms = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t as = self->find_area_slot_live_or_pending(id);
        if (as < 0) return 0;
        const AreaEffectState& ae = self->st->areas[as].state;
        return ae.age(self->eng.tables_->area_effects[static_cast<size_t>(ae.row_index)]);
    };
    action_ops.entity_shooter_id = [](void* ctx, int32_t proj_id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ps = self->find_proj_slot_live_or_pending(proj_id);
        return ps >= 0 ? self->st->projectiles[ps].state.owner_id : INVALID_ENTITY_ID;
    };
    action_ops.entity_aoe_parent_id = [](void* ctx, int32_t aoe_id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t as = self->find_area_slot_live_or_pending(aoe_id);
        return as >= 0 ? self->st->areas[as].state.parent_id : INVALID_ENTITY_ID;
    };
    action_ops.entity_attached_children = [](void* ctx, int32_t owner_id, int32_t* out_ids, int32_t max_out) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(owner_id);
        if (s < 0) return 0;
        const CharacterSlot& c = self->st->characters[s];
        int32_t n = 0;
        for (int32_t i = 0; i < c.rider_count && n < max_out; ++i) {
            if (self->find_char_slot_live(c.rider_ids[i]) >= 0) {
                out_ids[n++] = c.rider_ids[i];
            }
        }
        return n;
    };
    action_ops.entity_group_members = [](void* ctx, int32_t owner_id, int32_t* out_ids, int32_t max_out) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(owner_id);
        if (s < 0 || !self->st->characters[s].chained) return -1;
        int32_t head = self->chain_head_id(s);
        int32_t n = 0;
        int32_t cur = head;
        while (cur != INVALID_ENTITY_ID && n < max_out) {
            out_ids[n++] = cur;
            int16_t cs = self->find_char_slot_live_or_pending(cur);
            cur = cs >= 0 ? self->st->characters[cs].chain_next_id : INVALID_ENTITY_ID;
        }
        return n;
    };
    action_ops.card_is_hero_form = [](void* ctx, int32_t card_id) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (card_id < 0 || static_cast<size_t>(card_id) >= self->eng.tables_->cards.size()) return false;
        return self->eng.tables_->cards[static_cast<size_t>(card_id)].form == CARD_FORM_HERO;
    };
    action_ops.get_variable = [](void* ctx, int32_t id, int32_t key) noexcept -> int32_t {
        return static_cast<BattleStepContext*>(ctx)->get_entity_variable(id, key);
    };
    action_ops.set_variable = [](void* ctx, int32_t id, int32_t key, int32_t val) noexcept {
        static_cast<BattleStepContext*>(ctx)->set_entity_variable(id, key, val);
    };
    action_ops.queue_typed_hit = [](void* ctx, int32_t target_id, int32_t source_id, int32_t amount, int32_t dt_id) noexcept {
        static_cast<BattleStepContext*>(ctx)->queue_typed_hit_internal(source_id, target_id, dt_id, amount);
    };
    action_ops.queue_action_damage = [](void* ctx, int32_t target_id, int32_t source_id, int32_t dt_id, int32_t added) noexcept {
        static_cast<BattleStepContext*>(ctx)->queue_action_damage_internal(source_id, target_id, dt_id, added);
    };
    action_ops.queue_heal = [](void* ctx, int32_t target_id, int32_t cause_id, int32_t ht_id, int32_t added) noexcept {
        static_cast<BattleStepContext*>(ctx)->queue_heal_internal(target_id, cause_id, ht_id, added);
    };
    action_ops.kill_by = [](void* ctx, int32_t target_id, int32_t killer_id) noexcept {
        static_cast<BattleStepContext*>(ctx)->queue_kill(target_id, killer_id, QueuedHitKind::KILL);
    };
    action_ops.change_level = [](void* ctx, int32_t entity_id, int32_t new_packed_level) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(entity_id);
        if (s < 0) return;
        CharacterSlot& c = self->st->characters[s];
        const UnitRow& u = self->eng.tables_->units[static_cast<size_t>(c.unit_id)];
        const RarityTable& rt = self->eng.rarity_table(u.rarity_id);
        // Exact port of WorldEntity.java:2555-2601 & CharacterEntity.java:1186-1203 @ c82e2d0f
        const bool shield_held = c.has_hit_points && c.hp.shield_maximum > 0;
        int32_t old_eff = PackedLevel::level(c.packed_level);
        int32_t new_packed = PackedLevel::pack(new_packed_level, rt);
        int32_t new_eff = PackedLevel::level(new_packed);
        int32_t delta = wrap_sub(new_eff, old_eff);
        if (delta == 0) return;
        c.packed_level = new_packed;
        c.damage = unit_damage_at(*self->eng.tables_, self->eng.scaling_globals_, u, c.packed_level);
        if (c.has_hit_points) {
            int32_t old_max = c.hp.maximum;
            int32_t maximum = LevelScaling::hitpoints(
                self->eng.scaling_globals_, u.hitpoints, c.packed_level, &rt, u.king != 0, u.summoner_tower != 0);
            c.hp.maximum = maximum;
            c.hp.set_team_pool(0, maximum);
            c.hp.set_team_pool(1, maximum);
            c.hp.decay_step = HitPoints::calc_decay_step(maximum, u.life_time_ms);
            if (old_max > 0) {
                int32_t share = fixed::div(wrap_mul(c.hp.hit_points, 100000), old_max);
                int32_t rescaled = fixed::div(wrap_mul(maximum, share), 100000);
                int32_t floor_hp = (delta >= 1) ? c.hp.hit_points : 1;
                c.hp.hit_points = rescaled > floor_hp ? rescaled : floor_hp;
            }
            int32_t old_sh_max = c.hp.shield_maximum;
            int32_t new_sh_raw = unit_shield_at(*self->eng.tables_, self->eng.scaling_globals_, u, c.packed_level);
            int32_t sh_max = new_sh_raw > 0 ? new_sh_raw : old_sh_max;
            c.hp.shield_maximum = sh_max;
            if (c.hp.shield >= 1 && old_sh_max >= 1) {
                int32_t sh_share = fixed::div(wrap_mul(c.hp.shield, 100000), old_sh_max);
                int32_t sh_rescaled = fixed::div(wrap_mul(sh_max, sh_share), 100000);
                int32_t floor_sh = (delta >= 1) ? c.hp.shield : 1;
                c.hp.shield = sh_rescaled > floor_sh ? sh_rescaled : floor_sh;
            }
            if (c.is_clone) {
                c.hp.hit_points = c.hp.hit_points > 0 ? 1 : 0;
                c.hp.maximum = c.hp.maximum > 0 ? 1 : 0;
                const int32_t held = shield_held ? 1 : 0;
                c.hp.shield = c.hp.shield > 0 ? (c.hp.shield < held ? c.hp.shield : held) : 0;
                c.hp.shield_maximum = c.hp.shield_maximum > 0 ? (c.hp.shield_maximum < held ? c.hp.shield_maximum : held) : 0;
            }
            self->refresh_hit_points(s);
        }
        self->sync_slot_to_views(s);
    };
    action_ops.change_character_data = [](void* ctx, int32_t entity_id, int32_t new_unit_id, bool reset_target) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(entity_id);
        if (s < 0 || new_unit_id < 0 || static_cast<size_t>(new_unit_id) >= self->eng.tables_->units.size()) return;
        CharacterSlot& c = self->st->characters[s];
        const UnitRow& prev = self->eng.tables_->units[static_cast<size_t>(c.unit_id)];
        const UnitRow& next = self->eng.tables_->units[static_cast<size_t>(new_unit_id)];
        int32_t side = c.side & 1;
        int32_t champ_idx = -1;
        if (!c.is_clone) {
            for (int32_t n = 0; n < 2; ++n) {
                if (self->st->champion_slots[side][n].active
                    && self->champion_slot_follows(self->st->champion_slots[side][n], c.side, c)) {
                    champ_idx = n;
                    break;
                }
            }
        }
        bool targeting_on = c.is_active(SLOT_TARGETING);
        int32_t saved_ref_id = targeting_on ? c.reference_id : INVALID_ENTITY_ID;
        bool becomes_building = (prev.building == 0) && (next.building != 0);
        bool starts_lifetime = (prev.life_time_ms == 0) && (next.life_time_ms > 0);
        bool ends_lifetime = (prev.life_time_ms > 0) && (next.life_time_ms == 0);
        bool builds_movement = !c.movement_component && next.has_movement_component();

        // swapRow (WorldEntity.java:2729-2749)
        c.unit_id = new_unit_id;
        c.damage = unit_damage_at(*self->eng.tables_, self->eng.scaling_globals_, next, c.packed_level);
        if (c.has_hit_points) {
            const RarityTable& rt = self->eng.rarity_table(next.rarity_id);
            int32_t maximum = LevelScaling::hitpoints(
                self->eng.scaling_globals_, next.hitpoints, c.packed_level, &rt, next.king != 0, next.summoner_tower != 0);
            c.hp.maximum = maximum;
            c.hp.set_team_pool(0, maximum);
            c.hp.set_team_pool(1, maximum);
            int32_t new_sh = unit_shield_at(*self->eng.tables_, self->eng.scaling_globals_, next, c.packed_level);
            if (new_sh > 0) c.hp.shield_maximum = new_sh;
        }
        if (ends_lifetime && c.has_hit_points) {
            c.hp.end_decay();
        }
        if (builds_movement) {
            c.movement = move::MovementState::for_side(c.side, c.x, c.y);
            if (next.charge_range != 0) c.movement.charge_progress = 0;
            c.movement_component = true;
            c.movement_active = true;
            c.set_active(SLOT_MOVEMENT, true);
            c.targeting.movement_component_active = true;
        }
        if (starts_lifetime && !becomes_building && c.has_hit_points) {
            c.hp.decay_step = HitPoints::calc_decay_step(c.hp.maximum, next.life_time_ms);
        }
        if (becomes_building) {
            if (c.has_hit_points) {
                c.hp.decay_step = HitPoints::calc_decay_step(c.hp.maximum, next.life_time_ms);
            }
            c.set_active(SLOT_MOVEMENT, false);
            c.targeting.movement_component_active = false;
            c.movement_component = false;
            c.movement_active = false;
            c.building = true;
            c.occludes = true;
        }
        if (targeting_on) {
            c.reference_id = INVALID_ENTITY_ID;
            c.targeting.reference = nullptr;
            c.targeting.kept_by_pending_damage_check = false;
        }
        c.collision_radius = next.collision_radius;
        c.mass = next.mass;
        c.occluder = (next.occluder != 0);
        {
            const bool f_air = (c.flags & self->eng.entity_flags_.force_is_air) != 0;
            const bool f_gnd = (c.flags & self->eng.entity_flags_.force_is_ground) != 0;
            if (f_air && f_gnd) c.air = (c.z_total() > 0);
            else if (f_air || f_gnd) c.air = f_air;
            else c.air = (next.flying_height > 0);
        }
        c.targeting.config = &self->eng.targeting_configs_[static_cast<size_t>(new_unit_id)];
        self->ws.target_views[s].config = c.targeting.config;
        self->sync_slot_to_views(s);
        if (champ_idx >= 0) {
            self->compute_champion_slot(side, champ_idx);
        }
        if (saved_ref_id != INVALID_ENTITY_ID) {
            int16_t rs = self->find_char_slot_live_or_pending(saved_ref_id);
            int32_t kept_id = INVALID_ENTITY_ID;
            if (!reset_target && rs >= 0) {
                self->sync_combat_view_dynamic(s);
                self->bind_targeting_references(s);
                self->setup_selection_chain(s);
                if (self->ws.selection_chains[s].validate(&self->ws.target_views[rs], ReferenceValidator::MODE_RECHECK)) {
                    kept_id = saved_ref_id;
                }
            }
            self->batch_b_ops.set_reference(ctx, entity_id, kept_id, false, false, false, false);
        }
    };
    action_ops.change_projectile_data = [](void* ctx, int32_t entity_id, int32_t new_proj_id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ps = self->find_proj_slot_live_or_pending(entity_id);
        if (ps < 0 || new_proj_id < 0 || static_cast<size_t>(new_proj_id) >= self->eng.tables_->projectiles.size()) return;
        self->st->projectiles[ps].state.row_index = new_proj_id;
    };
    // Exact port of OverrideAbilityButtonState.java:70-88, WorldEntity.java:2375-2377,
    // ProjectileEntity.java:1751-1766, BattleWorld.java:2739-2755, TowerEntity.java:451-459 @ c82e2d0f
    action_ops.override_ability_button = [](void* ctx, int32_t entity_id, int32_t champion_unit_id,
                                            int32_t state, bool reset_charges, bool is_perform) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (!self->st->has_match || champion_unit_id == INVALID_ROW_INDEX) return;
        int32_t side = -1;
        int16_t cs_slot = self->find_char_slot_live_or_pending(entity_id);
        if (cs_slot >= 0) {
            side = self->st->characters[cs_slot].side & 1;
        } else {
            int16_t ps_slot = self->find_proj_slot_live_or_pending(entity_id);
            if (ps_slot >= 0) {
                const ProjectileState& p = self->st->projectiles[ps_slot].state;
                if (is_perform) {
                    if (p.owner_id == INVALID_ENTITY_ID) return;
                    int16_t os = self->find_char_slot_live_or_pending(p.owner_id);
                    if (os < 0) return;
                    side = self->st->characters[os].side & 1;
                } else {
                    side = p.side & 1;
                }
            }
        }
        if (side < 0) return;
        for (int32_t n = 0; n < 2; ++n) {
            ChampionSlotState& slot = self->st->champion_slots[side][n];
            if (slot.active && slot.champion_unit_id == champion_unit_id) {
                if (state != 0) {
                    slot.override_state = state;
                }
                if (reset_charges) {
                    const UnitRow& cu = self->eng.tables_->units[static_cast<size_t>(slot.champion_unit_id)];
                    if (cu.ability_id != INVALID_ROW_INDEX) {
                        slot.charges = self->eng.tables_->abilities[static_cast<size_t>(cu.ability_id)].max_charges;
                    }
                }
                break;
            }
        }
    };
    action_ops.ready_champion_ability = [](void* ctx, int32_t entity_id, bool force_cooldown) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(entity_id);
        if (s < 0) return;
        CharacterSlot& c = self->st->characters[s];
        int32_t side = c.side & 1;
        for (int32_t n = 0; n < 2; ++n) {
            ChampionSlotState& cs = self->st->champion_slots[side][n];
            if (cs.active && self->champion_slot_follows(cs, c.side, c)) {
                if (force_cooldown) {
                    cs.cooldown_ms = cs.cooldown_full_ms;
                } else if (cs.champion_unit_id != INVALID_ROW_INDEX) {
                    const UnitRow& cu = self->eng.tables_->units[static_cast<size_t>(cs.champion_unit_id)];
                    if (cu.ability_id != INVALID_ROW_INDEX) {
                        cs.charges = self->eng.tables_->abilities[static_cast<size_t>(cu.ability_id)].max_charges;
                    }
                }
                break;
            }
        }
    };
    action_ops.set_attack_sequence_index = [](void* ctx, int32_t id, int32_t idx, bool even_if_off) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return;
        CharacterSlot& c = self->st->characters[s];
        if (!even_if_off && !c.is_active(SLOT_TARGETING)) return;
        const UnitRow& u = self->eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (idx >= 0 && idx < u.attack_sequence_order.count) {
            c.targeting.attack_sequence_index = idx;
        }
    };
    action_ops.reset_hit_in_progress = [](void* ctx, int32_t id, bool even_if_off) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return;
        if (!even_if_off && !self->st->characters[s].is_active(SLOT_TARGETING)) return;
        self->st->characters[s].targeting.hit_in_progress = false;
    };
    action_ops.set_instant_hit = [](void* ctx, int32_t id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s >= 0) self->st->characters[s].targeting.instant_hit = true;
    };
    action_ops.reset_path = [](void* ctx, int32_t id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s >= 0) self->reset_route(s);
    };
    action_ops.reset_target = [](void* ctx, int32_t id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return;
        self->st->characters[s].targeting.reference = nullptr;
        self->st->characters[s].targeting.kept_by_pending_damage_check = false;
        self->st->characters[s].reference_id = INVALID_ENTITY_ID;
    };
    action_ops.override_projectile_speed = [](void* ctx, int32_t id, int32_t speed) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ps = self->find_proj_slot_live_or_pending(id);
        if (ps >= 0) self->st->projectiles[ps].state.override_speed(speed);
    };
    action_ops.projectile_deflected = [](void* ctx, int32_t proj_id, int32_t cause_id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ps = self->find_proj_slot_live_or_pending(proj_id);
        if (ps < 0) return;
        int32_t dside = self->action_ops.entity_side(ctx, cause_id);
        self->from_callback([&] { ProjectileEntityOps::projectile_deflected_action(self->st->projectiles[ps].state, self->proj_ops, cause_id, dside); });
    };
    action_ops.ability_delivered = [](void* ctx, int32_t id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return;
        CharacterSlot& c = self->st->characters[s];
        if (self->events) self->events->delivered(c.side & 1, c.id, c.deploy_index);
        c.undelivered_cost = 0;
        c.undelivered_group_cost = false;
        if (c.chained) {
            int32_t cur = self->chain_head_id(s);
            while (cur != INVALID_ENTITY_ID) {
                int16_t ms = self->find_char_slot_live_or_pending(cur);
                if (ms < 0) break;
                if (self->st->characters[ms].undelivered_group_cost) {
                    self->st->characters[ms].undelivered_cost = 0;
                    self->st->characters[ms].undelivered_group_cost = false;
                }
                cur = self->st->characters[ms].chain_next_id;
            }
        }
    };
    action_ops.use_ability = [](void* ctx, int32_t id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s >= 0) self->request_ability(s);
    };
    action_ops.register_champion_slot = [](void* ctx, int32_t king_id, bool allow_dyn, int32_t* out_slot_idx) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ks = self->find_char_slot_live_or_pending(king_id);
        if (ks < 0) return false;
        int32_t side = self->st->characters[ks].side & 1;
        for (int32_t n = 0; n < 2; ++n) {
            if (!self->st->champion_slots[side][n].active) {
                ChampionSlotState& cs = self->st->champion_slots[side][n];
                cs = ChampionSlotState{};
                cs.active = true;
                cs.allow_dynamic_reassignments = allow_dyn;
                cs.slot = n + 1;
                if (out_slot_idx) *out_slot_idx = n;
                return true;
            }
        }
        return false;
    };
    action_ops.tick_champion_slot = [](void* ctx, int32_t king_id, int32_t slot_idx) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ks = self->find_char_slot_live_or_pending(king_id);
        if (ks < 0 || slot_idx < 0 || slot_idx >= 2) return;
        self->tick_champion_slot(self->st->characters[ks].side & 1, slot_idx);
    };
    action_ops.ability_paid_champion_slot = [](void* ctx, int32_t king_id, int32_t slot_idx, int32_t unit_id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ks = self->find_char_slot_live_or_pending(king_id);
        if (ks < 0 || slot_idx < 0 || slot_idx >= 2) return;
        self->champion_slot_ability_paid(self->st->characters[ks].side & 1, slot_idx, unit_id);
    };
    action_ops.put_down_in_air = [](void* ctx, int32_t id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return;
        self->st->characters[s].z = 0;
        self->set_entity_state(s, GridEntityState::STANDING);
        self->reset_route(s);
    };
    action_ops.start_layering = [](void* ctx, int32_t id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s >= 0) self->st->characters[s].layered = true;
    };
    action_ops.raise_watched_tags = [](void* ctx, int32_t id, TagMask tags) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s >= 0) {
            self->st->characters[s].pending_flags |= tags.lo;
            self->ws.combat_views[s].pending_flags |= tags.lo;
            self->ws.grid_views[s].pending_flags |= tags.lo;
            self->ws.move_views[s].pending_flags |= tags.lo;
        }
    };
    action_ops.reset_charge_if_tracking = [](void* ctx, int32_t id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s >= 0 && self->st->characters[s].movement_component) self->reset_charge(s);
    };
    action_ops.stop_pushback = [](void* ctx, int32_t id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s >= 0) self->st->characters[s].movement.stop_pushback();
    };
    action_ops.push_height = [](void* ctx, int32_t id, int32_t height, int32_t floor_h) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return;
        CharacterSlot& c = self->st->characters[s];
        if (c.height_push_count < BW_MAX_HEIGHT_PUSHES) {
            c.height_pushes[c.height_push_count++] = HeightPushEntry{height, floor_h};
        }
    };
    action_ops.push_from_instigator = [](void* ctx, int32_t id, int32_t from_x, int32_t from_y, const PushbackFromInstigatorParams& params) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0 || self->st->characters[s].is_tower || !self->st->characters[s].movement_component) return false;
        self->sync_slot_to_views(s);
        AcceptsSlotCtx pctx{self, s};
        move::PushbackQueries pq = self->make_pushback_queries(pctx);
        int32_t ran = move::PushbackRequest::request(
            self->st->characters[s].movement, self->ws.move_views[s], pq,
            from_x, from_y, params.strength, params.forced, params.attack,
            params.proportional, params.reset_if_stronger, params.invisible);
        self->pull_from_move(s);
        return ran == 1;
    };
    action_ops.clear_avoidance_blend = [](void* ctx, int32_t id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s >= 0) self->st->characters[s].movement.avoidance_blend = 0;
    };
    action_ops.spawn_buff = [](void* ctx, int32_t target_id, int32_t buff_id, int32_t time_ms, int32_t source_id, bool source_as_parent) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ts = self->find_char_slot_live_or_pending(target_id);
        if (ts < 0) return;
        int32_t packed = self->action_ops.entity_packed_level(ctx, source_id);
        int32_t sside = self->action_ops.entity_side(ctx, source_id);
        self->apply_buff(ts, buff_id, time_ms, packed, source_id, sside, source_as_parent ? source_id : INVALID_ENTITY_ID);
    };
    action_ops.may_be_cloned = [](void* ctx, int32_t owner_id, int32_t cause_id) noexcept -> bool {
        // Exact port of CharacterEntity.java:1220-1272
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(owner_id);
        if (s < 0) return false;
        const CharacterSlot& c = self->st->characters[s];
        if (c.is_tower || c.is_clone || c.parent_id != INVALID_ENTITY_ID) return false;
        const UnitRow& u = self->eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (u.ignore_clone != 0) return false;
        if (!c.has_hit_points || !c.hp.alive()) return false;
        if (self->find_area_slot_live_or_pending(cause_id) < 0) return false;
        return true;
    };
    action_ops.make_clone = [](void* ctx, int32_t owner_id, int32_t cause_id, int32_t clone_duration_ms) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(owner_id);
        int16_t as = self->find_area_slot_live_or_pending(cause_id);
        if (s < 0 || as < 0) return;
        int32_t packed = self->st->areas[as].state.packed_level;
        self->make_clone_slot(s, packed, clone_duration_ms);
    };
    action_ops.step_clone_move = [](void* ctx, int32_t owner_id, int32_t& elapsed_ms, int32_t duration_ms, TagMask& inst_tags) noexcept -> bool {
        // Exact port of CharacterEntity.CloneMove.update (CharacterEntity.java:1390-1408)
        auto* self = static_cast<BattleStepContext*>(ctx);
        elapsed_ms = wrap_add(elapsed_ms, TICK_MS);
        if (elapsed_ms < duration_ms) return false;
        int16_t s = self->find_char_slot_live_or_pending(owner_id);
        if (s < 0) return true;
        CharacterSlot& c = self->st->characters[s];
        if (c.deploy_countdown > 0) {
            inst_tags.lo |= self->eng.tables_->entity_flags.no_move.lo;
            inst_tags.hi |= self->eng.tables_->entity_flags.no_move.hi;
            return false;
        }
        if (c.state == GridEntityState::CLONE_SETUP) {
            self->resume_character(s);
        }
        return true;
    };
    action_ops.get_spawn_object = [](void* ctx, int32_t id, SpawnObject& out) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        EntityRef ref{};
        if (!self->find_entity_ref_live_or_pending(id, ref)) {
            // Exact Java retained-object fallback (KnockbackRun.java:233-242 @ c82e2d0f):
            // if the cause died/left before a landing action ran, recover its snapshot.
            const int32_t cnt = self->st->dead_spawn_count;
            for (int32_t k = 1; k <= cnt; ++k) {
                int32_t idx = (self->st->dead_spawn_write_idx - k + BW_MAX_DEAD_SPAWN_OBJECTS) % BW_MAX_DEAD_SPAWN_OBJECTS;
                if (self->st->dead_spawn_objects[idx].entity_id == id) {
                    out = self->st->dead_spawn_objects[idx];
                    return true;
                }
            }
            return false;
        }
        out = SpawnObject{};
        out.entity_id = id;
        out.kind = ref.kind;
        if (ref.kind == KIND_CHARACTER) {
            const CharacterSlot& c = self->st->characters[ref.slot];
            out.x = c.x; out.y = c.y; out.side = c.side; out.is_character = true;
            out.packed_level = c.packed_level; out.cast_id = c.cast_id;
        } else if (ref.kind == KIND_PROJECTILE) {
            const ProjectileState& p = self->st->projectiles[ref.slot].state;
            out.x = p.x; out.y = p.y; out.side = p.side;
            out.packed_level = p.packed_level; out.cast_id = p.cast_id;
        } else if (ref.kind == KIND_AREA_EFFECT) {
            const AreaEffectState& a = self->st->areas[ref.slot].state;
            out.x = a.x; out.y = a.y; out.side = a.side;
            out.packed_level = a.packed_level; out.cast_id = a.cast_id;
        }
        return true;
    };
    action_ops.spawn_host_callbacks = [](void* ctx) noexcept -> SpawnHostCallbacks {
        return static_cast<BattleStepContext*>(ctx)->spawn_cb;
    };
    action_ops.spawn_resetable_aoe = [](void* ctx, int32_t owner_id, int32_t aoe_id, int32_t ox, int32_t oy) noexcept -> int32_t {
        // Exact port of AreaEffectEntity.java:1000-1003 (followOffsetX/Y preserved on following resetable AoE!)
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(owner_id);
        if (s < 0) return INVALID_ENTITY_ID;
        const CharacterSlot& c = self->st->characters[s];
        int16_t as = self->create_area_effect(
            aoe_id, wrap_add(c.x, ox), wrap_add(c.y, wrap_mul(area_y_direction(c.side), oy)),
            c.side, c.packed_level, c.id, c.id, c.cast_id);
        if (as >= 0) {
            self->st->areas[as].state.follow_offset_x = ox;
            self->st->areas[as].state.follow_offset_y = oy;
            return self->st->areas[as].state.id;
        }
        return INVALID_ENTITY_ID;
    };
    action_ops.restart_aoe_life = [](void* ctx, int32_t aoe_id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t as = self->find_area_slot_live_or_pending(aoe_id);
        if (as < 0) return;
        AreaEffectState& ae = self->st->areas[as].state;
        ae.restart_life(self->eng.tables_->area_effects[static_cast<size_t>(ae.row_index)]);
    };
    action_ops.entity_context_hitpoints = [](void* ctx, int32_t entity_id, int32_t level_index, int32_t* out_hp, int32_t* out_shield) noexcept -> bool {
        // Exact port of WorldEntity.java:1587-1615 (contextHitpoints)
        if (level_index < 0) return false;
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(entity_id);
        if (s < 0) {
            for (int16_t i = 0; i < BW_MAX_CHARACTERS; ++i) {
                if (self->st->characters[i].in_use && self->st->characters[i].id == entity_id) {
                    s = i;
                    break;
                }
            }
        }
        if (s < 0) return false;
        const UnitRow& row = self->eng.tables_->units[static_cast<size_t>(self->st->characters[s].unit_id)];
        const RarityTable& rt = self->eng.rarity_table(row.rarity_id);
        int32_t packed = PackedLevel::pack((RarityTable::COMMON.relative_level << 8) | (level_index & 0xff), rt);
        int32_t hp = LevelScaling::hitpoints(
            self->eng.scaling_globals_, row.hitpoints, packed, &rt, row.king != 0, row.summoner_tower != 0);
        int32_t shield = LevelScaling::scale(
            self->eng.scaling_globals_, row.shield_hitpoints, packed, ScalingMode::CARD_HITPOINTS, &rt);
        if (out_hp != nullptr) *out_hp = hp;
        if (out_shield != nullptr) *out_shield = shield;
        return true;
    };
    action_ops.cut_aoe_life = [](void* ctx, int32_t aoe_id, int32_t max_rem) noexcept {
        // Exact port of ResetableAreaEffectRun.java:105-124: live-only + min(keep, before)
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t as = self->find_area_slot_live(aoe_id);
        if (as >= 0) {
            AreaEffectState& ae = self->st->areas[as].state;
            int32_t clamped = max_rem < ae.countdown ? max_rem : ae.countdown;
            ae.cut_life(clamped);
        }
    };
    action_ops.collect_census = [](void* ctx, int32_t asker_id, int32_t filter_id, ActionResolverCandidate* out_buf, int32_t max_out) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int32_t n = 0;
        for (int32_t i = 0; i < self->st->holder.live_count && n < max_out; ++i) {
            const EntityRef& er = self->st->holder.live[i];
            if (er.kind != KIND_CHARACTER) continue;
            if (!self->action_ops.matches_filter(ctx, filter_id, er.id, asker_id, true)) continue;
            const CharacterSlot& c = self->st->characters[er.slot];
            const UnitRow& u = self->eng.tables_->units[static_cast<size_t>(c.unit_id)];
            ActionResolverCandidate rc{};
            rc.entity_id = c.id;
            rc.x = c.x;
            rc.y = c.y;
            rc.current_hp_plus_shield = c.has_hit_points ? wrap_add(c.hp.hit_points, c.hp.shield) : 0;
            rc.max_hp_plus_shield = c.has_hit_points ? wrap_add(c.hp.maximum, c.hp.shield_maximum) : 0;
            rc.unit_global_id = u.global_id;
            rc.row_name_sid = u.name;
            out_buf[n++] = rc;
        }
        return n;
    };
    action_ops.collect_cone = [](void* ctx, int32_t asker_id, int32_t filter_id, const ConeShape& cone, ActionResolverCandidate* out_buf, int32_t max_out) noexcept -> int32_t {
        // Exact port of BattleWorld.java:1608-1633 (resolverConeCandidates)
        auto* self = static_cast<BattleStepContext*>(ctx);
        int32_t ax = 0, ay = 0;
        self->get_entity_xy(asker_id, ax, ay);
        int32_t dir = cone.direction(self->action_ops.entity_heading(ctx, asker_id));
        SpatialResult* res = self->ws.spatial_index.query(SpatialQuery{ax, ay, cone.radius, 0, false, true, 0, -1});
        if (!res) return 0;
        int32_t n = 0;
        for (int32_t i = 0; i < res->count && n < max_out; ++i) {
            const GridEntity* ge = res->items[i];
            int16_t slot = self->find_char_slot_live(ge->id);
            if (slot < 0) continue;
            const CharacterSlot& c = self->st->characters[slot];
            if (!self->action_ops.matches_filter(ctx, filter_id, c.id, asker_id, true)) continue;
            if (!cone.keeps(dir, wrap_sub(c.x, ax), wrap_sub(c.y, ay), c.collision_radius)) continue;
            const UnitRow& u = self->eng.tables_->units[static_cast<size_t>(c.unit_id)];
            ActionResolverCandidate rc{};
            rc.entity_id = c.id;
            rc.x = c.x;
            rc.y = c.y;
            rc.current_hp_plus_shield = c.has_hit_points ? wrap_add(c.hp.hit_points, c.hp.shield) : 0;
            rc.max_hp_plus_shield = c.has_hit_points ? wrap_add(c.hp.maximum, c.hp.shield_maximum) : 0;
            rc.unit_global_id = u.global_id;
            rc.row_name_sid = u.name;
            out_buf[n++] = rc;
        }
        self->ws.spatial_index.release(res);
        return n;
    };
    action_ops.request_target_lock = [](void* ctx, int32_t owner_id, int32_t target_id, int32_t ch, int32_t prio, int32_t timeout_ms) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        self->st->locks_created = true;
        return self->st->locks.request(owner_id, target_id, ch, prio, 0, timeout_ms);
    };
    action_ops.set_troop_destroyed_listening = [](void* ctx, int32_t owner_id, bool listening) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(owner_id);
        if (s >= 0) self->st->characters[s].troop_destroyed_listening = listening;
    };

    // 3B. ActionBatchBHostOps (W2-M9 / W2-M10B full 55-class Batch B wiring)
    batch_b_ops = ActionBatchBHostOps{};
    batch_b_ops.magic = ACTION_BATCH_B_HOST_MAGIC;
    batch_b_ops.struct_size = sizeof(ActionBatchBHostOps);

    // [A] TargetLocks & Spatial Queries
    batch_b_ops.lock_request = [](void* ctx, int32_t owner_id, int32_t target_id, int32_t ch, int32_t prio, int32_t flags, int32_t timeout_ms) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        self->st->locks_created = true;
        return self->st->locks.request(owner_id, target_id, ch, prio, flags, timeout_ms);
    };
    batch_b_ops.lock_claim = [](void* ctx, int32_t owner_id, int32_t target_id, int32_t ch) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        return self->st->locks_created && self->st->locks.claim(owner_id, target_id, ch);
    };
    batch_b_ops.lock_release = [](void* ctx, int32_t owner_id, int32_t target_id, int32_t ch) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (self->st->locks_created) self->st->locks.release(owner_id, target_id, ch);
    };
    batch_b_ops.lock_held_by_other = [](void* ctx, int32_t owner_id, int32_t target_id, int32_t ch) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        return self->st->locks_created && self->st->locks.held_by_other(owner_id, target_id, ch);
    };
    batch_b_ops.query_circle = [](void* ctx, int32_t asker_id, int32_t cx, int32_t cy, int32_t radius, int32_t filter_id, bool centre_only, int32_t* out_ids, int32_t max_out) noexcept -> int32_t {
        // Exact port of BattleWorld.java:1051-1067 (centreQuery) and SpatialIndex.query(building_aware=true)
        auto* self = static_cast<BattleStepContext*>(ctx);
        SpatialResult* res = nullptr;
        if (centre_only) {
            res = self->ws.spatial_index.centre_query(cx, cy, radius, [&](const GridEntity& ge) noexcept -> bool {
                return filter_id == INVALID_ROW_INDEX
                    || self->action_ops.matches_filter(ctx, filter_id, ge.id, asker_id, asker_id != INVALID_ENTITY_ID);
            });
            if (!res) return 0;
            int32_t n = std::min(res->count, max_out);
            for (int32_t i = 0; i < n; ++i) out_ids[i] = res->items[i]->id;
            self->ws.spatial_index.release(res);
            return n;
        }
        res = self->ws.spatial_index.query(SpatialQuery{cx, cy, radius, 0, false, true, 0, -1});
        if (!res) return 0;
        int32_t n = 0;
        for (int32_t i = 0; i < res->count && n < max_out; ++i) {
            int32_t cid = res->items[i]->id;
            if (filter_id == INVALID_ROW_INDEX || self->action_ops.matches_filter(ctx, filter_id, cid, asker_id, asker_id != INVALID_ENTITY_ID)) {
                out_ids[n++] = cid;
            }
        }
        self->ws.spatial_index.release(res);
        return n;
    };
    batch_b_ops.query_box = [](void* ctx, int32_t asker_id, int32_t half_w, int32_t half_h, int32_t min_range, int32_t filter_id, int32_t* out_ids, int32_t max_out) noexcept -> int32_t {
        // Exact port of CharacterEntity.java:4702-4728 (snipeHost().candidates)
        auto* self = static_cast<BattleStepContext*>(ctx);
        int32_t ax = 0, ay = 0;
        if (!self->get_entity_xy(asker_id, ax, ay)) return 0;
        int16_t aslot = self->find_char_slot_live_or_pending(asker_id);
        const int64_t owner_r = aslot >= 0 ? static_cast<int64_t>(self->st->characters[aslot].collision_radius) : 0;
        const int64_t reach = owner_r + static_cast<int64_t>(min_range);
        const int64_t reach_sq = reach * reach;
        SpatialResult res{};
        self->ws.spatial_index.box_query(ax, ay, half_w, half_h, [&](const GridEntity& ge) noexcept -> bool {
            return filter_id == INVALID_ROW_INDEX
                || self->action_ops.matches_filter(ctx, filter_id, ge.id, asker_id, true);
        }, res);
        int64_t dists[MAX_ENTITIES];
        int32_t ids[MAX_ENTITIES];
        int32_t cnt = 0;
        for (int32_t i = 0; i < res.count && cnt < MAX_ENTITIES; ++i) {
            const GridEntity* ge = res.items[i];
            const int64_t dx = static_cast<int64_t>(ge->x) - static_cast<int64_t>(ax);
            const int64_t dy = static_cast<int64_t>(ge->y) - static_cast<int64_t>(ay);
            const int64_t r = static_cast<int64_t>(ge->collision_radius);
            const int64_t sq = dx * dx + dy * dy;
            const int64_t beyond = (sq > r * r) ? (sq - r * r) : 0;
            if (min_range >= 1 && reach_sq > beyond) continue;
            dists[cnt] = sq;
            ids[cnt] = ge->id;
            ++cnt;
        }
        // Stable insertion sort by squared distance (preserving box order on ties)
        for (int32_t i = 1; i < cnt; ++i) {
            const int64_t kd = dists[i];
            const int32_t ki = ids[i];
            int32_t j = i - 1;
            while (j >= 0 && dists[j] > kd) {
                dists[j + 1] = dists[j];
                ids[j + 1] = ids[j];
                --j;
            }
            dists[j + 1] = kd;
            ids[j + 1] = ki;
        }
        const int32_t n = std::min(cnt, max_out);
        for (int32_t i = 0; i < n; ++i) out_ids[i] = ids[i];
        return n;
    };
    batch_b_ops.query_segment = [](void* ctx, int32_t asker_id, int32_t ax, int32_t ay, int32_t bx, int32_t by, int32_t width, int32_t filter_id, int32_t* out_ids, int32_t max_out) noexcept -> int32_t {
        // Exact port of BattleWorld.java segmentQuery: spatial hash bucket scan + SegmentTests::within_segment + filter
        auto* self = static_cast<BattleStepContext*>(ctx);
        SpatialResult* res = self->ws.spatial_index.segment_query(ax, ay, bx, by, width, [&](const GridEntity& ge) noexcept -> bool {
            if (!SegmentTests::within_segment(ge, ax, ay, bx, by, width)) {
                return false;
            }
            return filter_id == INVALID_ROW_INDEX
                || self->action_ops.matches_filter(ctx, filter_id, ge.id, asker_id, asker_id != INVALID_ENTITY_ID);
        });
        if (!res) return 0;
        int32_t n = std::min(res->count, max_out);
        for (int32_t i = 0; i < n; ++i) out_ids[i] = res->items[i]->id;
        self->ws.spatial_index.release(res);
        return n;
    };

    // [B] Extended Entity & World Queries
    batch_b_ops.arena_tile_height = [](void* ctx) noexcept -> int32_t {
        return static_cast<BattleStepContext*>(ctx)->eng.tile_map_.height;
    };
    batch_b_ops.entity_z = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        EntityRef ref{};
        if (!self->find_entity_ref_live_or_pending(id, ref)) return 0;
        if (ref.kind == KIND_CHARACTER) return self->st->characters[ref.slot].z;
        if (ref.kind == KIND_PROJECTILE) return self->st->projectiles[ref.slot].state.z;
        return 0;
    };
    batch_b_ops.entity_height_offset = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? self->st->characters[s].height_offset : 0;
    };
    batch_b_ops.entity_dir_x = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? self->st->characters[s].dir_x : 0;
    };
    batch_b_ops.entity_dir_y = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? self->st->characters[s].dir_y : 0;
    };
    batch_b_ops.entity_radius = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? self->st->characters[s].collision_radius : 0;
    };
    batch_b_ops.entity_unit_id = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? self->st->characters[s].unit_id : INVALID_ROW_INDEX;
    };
    batch_b_ops.entity_rarity_id = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        EntityRef ref{};
        if (!self->find_entity_ref_live_or_pending(id, ref)) return RARITY_COMMON;
        if (ref.kind == KIND_CHARACTER) return self->eng.tables_->units[static_cast<size_t>(self->st->characters[ref.slot].unit_id)].rarity_id;
        if (ref.kind == KIND_PROJECTILE) return self->eng.tables_->projectiles[static_cast<size_t>(self->st->projectiles[ref.slot].state.row_index)].rarity_id;
        if (ref.kind == KIND_AREA_EFFECT) return self->eng.tables_->area_effects[static_cast<size_t>(self->st->areas[ref.slot].state.row_index)].rarity_id;
        return RARITY_COMMON;
    };
    batch_b_ops.entity_row_name_sid = [](void* ctx, int32_t id) noexcept -> StringId {
        auto* self = static_cast<BattleStepContext*>(ctx);
        EntityRef ref{};
        if (!self->find_entity_ref_live_or_pending(id, ref)) return INVALID_STRING_ID;
        if (ref.kind == KIND_CHARACTER) return self->eng.tables_->units[static_cast<size_t>(self->st->characters[ref.slot].unit_id)].name;
        if (ref.kind == KIND_PROJECTILE) return self->eng.tables_->projectiles[static_cast<size_t>(self->st->projectiles[ref.slot].state.row_index)].name;
        if (ref.kind == KIND_AREA_EFFECT) return self->eng.tables_->area_effects[static_cast<size_t>(self->st->areas[ref.slot].state.row_index)].name;
        return INVALID_STRING_ID;
    };
    batch_b_ops.entity_atk_seq_index = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? self->st->characters[s].targeting.attack_sequence_index : 0;
    };
    batch_b_ops.entity_attack_timer_ms = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? self->st->characters[s].targeting.attack_timer_ms : 0;
    };
    batch_b_ops.entity_loaded_ms = [](void* ctx, int32_t id) noexcept -> int32_t {
        // Exact port of CharacterEntity.java:5857-5859 (NetAttackHost.loadedMs)
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return 0;
        const CharacterSlot& c = self->st->characters[s];
        const UnitRow& u = self->eng.tables_->units[static_cast<size_t>(c.unit_id)];
        return wrap_sub(u.load_time_ms, c.targeting.load_timer_ms);
    };
    batch_b_ops.entity_hit_speed_ms = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? self->eng.tables_->units[static_cast<size_t>(self->st->characters[s].unit_id)].hit_speed_ms : 0;
    };
    batch_b_ops.entity_deploy_countdown_ms = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? self->st->characters[s].deploy_countdown : 0;
    };
    batch_b_ops.entity_dash_windup_ms = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? self->st->characters[s].targeting.dash_windup_ms : 0;
    };
    batch_b_ops.entity_pending_damage = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? self->st->characters[s].pending_damage_amount : 0;
    };
    batch_b_ops.entity_const_priority = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? self->st->characters[s].squared_distance_reduction : 0;
    };
    batch_b_ops.entity_reference_id = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? self->st->characters[s].reference_id : INVALID_ENTITY_ID;
    };
    batch_b_ops.entity_parent_id = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        EntityRef ref{};
        if (!self->find_entity_ref_live_or_pending(id, ref)) return INVALID_ENTITY_ID;
        if (ref.kind == KIND_CHARACTER) return self->st->characters[ref.slot].parent_id;
        if (ref.kind == KIND_AREA_EFFECT) return self->st->areas[ref.slot].state.parent_id;
        return INVALID_ENTITY_ID;
    };
    batch_b_ops.entity_creator_id = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        EntityRef ref{};
        if (!self->find_entity_ref_live_or_pending(id, ref)) return INVALID_ENTITY_ID;
        if (ref.kind == KIND_CHARACTER) return self->st->characters[ref.slot].creator_id;
        if (ref.kind == KIND_AREA_EFFECT) return self->st->areas[ref.slot].state.parent_id;
        if (ref.kind == KIND_PROJECTILE) return self->st->projectiles[ref.slot].state.owner_id;
        return INVALID_ENTITY_ID;
    };
    batch_b_ops.entity_follow_id = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        EntityRef ref{};
        if (!self->find_entity_ref_live_or_pending(id, ref)) return INVALID_ENTITY_ID;
        if (ref.kind == KIND_CHARACTER) return self->st->characters[ref.slot].follow_target_id;
        if (ref.kind == KIND_AREA_EFFECT) return self->st->areas[ref.slot].state.follow_id;
        return INVALID_ENTITY_ID;
    };
    batch_b_ops.entity_chain_peer_id = [](void* ctx, int32_t id) noexcept -> int32_t {
        // GoblinsteinRun.java:127-128: resolve followed character's chainHead, or chainNext if head == follow
        auto* self = static_cast<BattleStepContext*>(ctx);
        int32_t cid = id;
        EntityRef ref{};
        if (self->find_entity_ref_live_or_pending(id, ref) && ref.kind == KIND_AREA_EFFECT) {
            cid = self->st->areas[ref.slot].state.follow_id;
        }
        int16_t s = self->find_char_slot_live_or_pending(cid);
        if (s < 0) return INVALID_ENTITY_ID;
        int16_t head_s = s;
        for (int32_t guard = 0; guard < 16; ++guard) {
            int32_t prev = self->st->characters[head_s].chain_prev_id;
            if (prev == INVALID_ENTITY_ID) break;
            int16_t ps = self->find_char_slot_live_or_pending(prev);
            if (ps < 0) break;
            head_s = ps;
        }
        if (head_s == s) return self->st->characters[head_s].chain_next_id;
        return self->st->characters[head_s].id;
    };
    batch_b_ops.entity_flying_height_override = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? self->st->characters[s].flying_height_override : 0;
    };
    batch_b_ops.entity_is_building = [](void* ctx, int32_t id) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 && self->st->characters[s].building;
    };
    batch_b_ops.entity_is_crown_tower = [](void* ctx, int32_t id) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 && self->st->characters[s].crown_tower;
    };
    batch_b_ops.entity_is_projectile = [](void* ctx, int32_t id) noexcept -> bool {
        return static_cast<BattleStepContext*>(ctx)->find_proj_slot_live_or_pending(id) >= 0;
    };
    batch_b_ops.entity_is_clone = [](void* ctx, int32_t id) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 && self->st->characters[s].is_clone;
    };
    batch_b_ops.entity_layer_air = [](void* ctx, int32_t id) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 && self->st->characters[s].air;
    };
    batch_b_ops.entity_layer_hovering = [](void* ctx, int32_t id) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return false;
        const CharacterSlot& c = self->st->characters[s];
        const UnitRow& u = self->eng.tables_->units[static_cast<size_t>(c.unit_id)];
        return u.hovering != 0 && ((c.flags & (self->eng.entity_flags_.force_is_air | self->eng.entity_flags_.force_is_ground)) == 0);
    };
    batch_b_ops.entity_underground = [](void* ctx, int32_t id) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 && self->character_underground(s);
    };
    batch_b_ops.entity_hidden = [](void* ctx, int32_t id) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 && self->character_hidden(s);
    };
    batch_b_ops.entity_invisible = [](void* ctx, int32_t id) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 && self->buff_invisible_count(self->st->characters[s]) > 0;
    };
    batch_b_ops.entity_untouchable = [](void* ctx, int32_t id, bool ignore_hidden) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 && self->character_untouchable(s, ignore_hidden);
    };
    batch_b_ops.entity_movement_on = [](void* ctx, int32_t id) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 && self->st->characters[s].movement_component && self->st->characters[s].is_active(SLOT_MOVEMENT);
    };
    batch_b_ops.entity_mega_minion_movement_allowed = [](void* ctx, int32_t id) noexcept -> bool {
        // Exact port of CharacterEntity.java:5172-5182 (megaMinionReturnHost().movementAllowed())
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return false;
        const CharacterSlot& c = self->st->characters[s];
        return c.movement_component
            && c.is_active(SLOT_MOVEMENT)
            && self->buff_speed(c, 100) > 0
            && (c.flags & (self->eng.entity_flags_.no_move | self->eng.entity_flags_.no_move_allow_attract)) == 0;
    };
    batch_b_ops.entity_reference_locked_by_buff = [](void* ctx, int32_t id) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 && self->st->characters[s].reference_id != INVALID_ENTITY_ID
            && self->buff_target_lock_count(self->st->characters[s]) > 0;
    };
    batch_b_ops.entity_buff_count = [](void* ctx, int32_t id, int32_t buff_id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return 0;
        const CharacterSlot& c = self->st->characters[s];
        int32_t cnt = 0;
        for (int32_t i = 0; i < c.buffs.count; ++i) {
            const BuffInstanceState& b = c.buffs.at(self->st->buff_pool, i);
            if (!b.finished && b.buff_id == buff_id) ++cnt;
        }
        return cnt;
    };
    batch_b_ops.entity_buff_first_remaining_ms = [](void* ctx, int32_t id, int32_t buff_id) noexcept -> int32_t {
        // LumberjackGhostWait.java:93-97: returns -1 (NO_INSTANCE) when absent
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return -1;
        const CharacterSlot& c = self->st->characters[s];
        for (int32_t i = 0; i < c.buffs.count; ++i) {
            const BuffInstanceState& b = c.buffs.at(self->st->buff_pool, i);
            if (!b.finished && b.buff_id == buff_id) {
                return b.remaining_ms;
            }
        }
        return -1;
    };
    batch_b_ops.entity_sight_range = [](void* ctx, int32_t id) noexcept -> int32_t {
        // Exact port of TauntRun.java:361 (SightRange.sightRange(t)) @ c82e2d0f
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return 0;
        self->sync_slot_to_views(s);
        return SightRange::sight_range(self->st->characters[s].targeting);
    };
    batch_b_ops.entity_attack_range = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? self->eng.tables_->units[static_cast<size_t>(self->st->characters[s].unit_id)].range : 0;
    };
    batch_b_ops.entity_min_range = [](void* ctx, int32_t id) noexcept -> int32_t {
        // Exact port of TauntRun.java:375 (AttackRange.minRange(t)) @ c82e2d0f
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return 0;
        self->sync_slot_to_views(s);
        return AttackRange::min_range(self->st->characters[s].targeting);
    };
    batch_b_ops.entity_validates_target = [](void* ctx, int32_t owner_id, int32_t target_id, bool take_mode) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t os = self->find_char_slot_live_or_pending(owner_id);
        int16_t ts = self->find_char_slot_live_or_pending(target_id);
        if (os < 0 || ts < 0) return false;
        self->sync_slot_to_views(os);
        self->sync_slot_to_views(ts);
        self->bind_targeting_references(os);
        return ReferenceValidator::validate(
            self->st->characters[os].targeting, &self->ws.target_views[ts],
            take_mode ? ReferenceValidator::MODE_TAKE : ReferenceValidator::MODE_RECHECK,
            self->val_queries);
    };
    batch_b_ops.entity_shared_validates_target = [](void* ctx, int32_t owner_id, int32_t target_id) noexcept -> bool {
        // Exact port of CharacterEntity.java:4863-4872 (goblinHutLife().valid(id))
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t os = self->find_char_slot_live_or_pending(owner_id);
        int16_t ts = self->find_char_slot_live_or_pending(target_id);
        if (os < 0 || ts < 0) return false;
        self->sync_slot_to_views(os);
        self->sync_slot_to_views(ts);
        self->bind_targeting_references(os);
        const CharacterSlot& o = self->st->characters[os];
        const UnitRow& u = self->eng.tables_->units[static_cast<size_t>(o.unit_id)];
        return ReferenceValidator::shared_validate(
            o.targeting, &self->ws.target_views[ts], false, u.target_only_buildings != 0, false, false, self->val_queries);
    };
    batch_b_ops.entity_in_row_reach = [](void* ctx, int32_t owner_id, int32_t target_id) noexcept -> bool {
        // Exact port of CharacterEntity.java:4772-4775 (inRowReach uses RangeTest::range_test)
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t os = self->find_char_slot_live_or_pending(owner_id);
        int16_t ts = self->find_char_slot_live_or_pending(target_id);
        if (os < 0 || ts < 0) return false;
        self->sync_slot_to_views(os);
        self->sync_slot_to_views(ts);
        const CharacterSlot& o = self->st->characters[os];
        const UnitRow& u = self->eng.tables_->units[static_cast<size_t>(o.unit_id)];
        int32_t reach = wrap_add(u.range, o.collision_radius);
        return RangeTest::range_test(self->ws.target_views[ts], o.x, o.y, reach, 0, false);
    };
    batch_b_ops.entity_reference_in_range = [](void* ctx, int32_t owner_id, int32_t target_id) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t os = self->find_char_slot_live_or_pending(owner_id);
        int16_t ts = self->find_char_slot_live_or_pending(target_id);
        if (os < 0 || ts < 0) return false;
        self->sync_slot_to_views(os);
        self->sync_slot_to_views(ts);
        return RangeTest::reference_in_range(self->st->characters[os].targeting, self->ws.target_views[ts], 0);
    };
    batch_b_ops.entity_ability_cooldown_ms = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return 0;
        const CharacterSlot& c = self->st->characters[s];
        int32_t side = c.side & 1;
        for (int32_t i = 0; i < 2; ++i) {
            if (self->champion_slot_follows(self->st->champion_slots[side][i], side, c)) {
                return self->st->champion_slots[side][i].cooldown_ms;
            }
        }
        return 0;
    };
    batch_b_ops.entity_ability_pending = [](void* ctx, int32_t id) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 && self->st->characters[s].timers.ability_ready;
    };
    batch_b_ops.entity_ability_warning_countdown = [](void* ctx, int32_t id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        return s >= 0 ? self->st->characters[s].timers.ability_warning_countdown : 0;
    };
    batch_b_ops.entity_projectile_deflections = [](void* ctx, int32_t pid) noexcept -> int32_t {
        // Exact port of BarbReRollRun.java:199-202: projectile may already be removed from holder.live during objectLeft
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ps = self->find_proj_slot_live_or_pending(pid);
        if (ps < 0) {
            for (int16_t i = 0; i < BW_MAX_PROJECTILES; ++i) {
                if (self->st->projectiles[i].in_use && self->st->projectiles[i].state.id == pid) {
                    ps = i;
                    break;
                }
            }
        }
        return ps >= 0 ? self->st->projectiles[ps].state.deflections : 0;
    };
    batch_b_ops.entity_projectile_owner_id = [](void* ctx, int32_t pid) noexcept -> int32_t {
        // Exact port of ProjectileEntity.getOwnerId() (kept even after launcher leaves battle!)
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ps = self->find_proj_slot_live_or_pending(pid);
        return ps >= 0 ? self->st->projectiles[ps].state.owner_id_kept : INVALID_ENTITY_ID;
    };
    batch_b_ops.entity_projectile_aim = [](void* ctx, int32_t pid, int32_t* out_x, int32_t* out_y, int32_t* out_z) noexcept -> bool {
        // Exact port of CharacterEntity.java:5779-5787 (homing projectile returns live target view xyz!)
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ps = self->find_proj_slot_live_or_pending(pid);
        if (ps < 0) return false;
        const ProjectileState& p = self->st->projectiles[ps].state;
        const ProjectileRow& pr = self->eng.tables_->projectiles[static_cast<size_t>(p.row_index)];
        if (p.target_id != INVALID_ENTITY_ID && pr.homing) {
            int16_t ts = self->find_char_slot_live_or_pending(p.target_id);
            if (ts >= 0) {
                const CharacterSlot& tc = self->st->characters[ts];
                if (out_x) *out_x = tc.x;
                if (out_y) *out_y = tc.y;
                if (out_z) *out_z = tc.z;
                return true;
            }
        }
        if (out_x) *out_x = p.aim_x;
        if (out_y) *out_y = p.aim_y;
        if (out_z) *out_z = p.aim_z;
        return true;
    };
    batch_b_ops.entity_projectile_start_x = [](void* ctx, int32_t pid) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ps = self->find_proj_slot_live_or_pending(pid);
        return ps >= 0 ? self->st->projectiles[ps].state.start_x : 0;
    };
    batch_b_ops.entity_projectile_start_y = [](void* ctx, int32_t pid) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ps = self->find_proj_slot_live_or_pending(pid);
        return ps >= 0 ? self->st->projectiles[ps].state.start_y : 0;
    };
    batch_b_ops.entity_projectile_pingpong_time_ms = [](void* ctx, int32_t pid) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ps = self->find_proj_slot_live_or_pending(pid);
        return ps >= 0 ? self->st->projectiles[ps].state.pingpong_time_ms : 0;
    };
    batch_b_ops.entity_projectile_row_id = [](void* ctx, int32_t pid) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ps = self->find_proj_slot_live_or_pending(pid);
        return ps >= 0 ? self->st->projectiles[ps].state.row_index : INVALID_ROW_INDEX;
    };
    batch_b_ops.side_princess_towers = [](void* ctx, int32_t side, int32_t* out_ids, int32_t max_out) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int32_t n = 0;
        for (int32_t i = 0; i < self->st->holder.live_count && n < max_out; ++i) {
            if (self->st->holder.live[i].kind != KIND_CHARACTER) continue;
            const CharacterSlot& c = self->st->characters[self->st->holder.live[i].slot];
            if (c.is_tower && (c.side & 1) == (side & 1) && !self->eng.tables_->units[static_cast<size_t>(c.unit_id)].king) {
                out_ids[n++] = c.id;
            }
        }
        return n;
    };
    batch_b_ops.side_king_tower = [](void* ctx, int32_t side) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ks = self->st->king_slot[side & 1];
        return (ks >= 0 && self->st->characters[ks].in_use) ? self->st->characters[ks].id : INVALID_ENTITY_ID;
    };
    batch_b_ops.tower_throw_allowed = [](void* ctx, int32_t tower_id, int32_t wait_after_atk_ms, int32_t delay_thr_ms) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ts = self->find_char_slot_live_or_pending(tower_id);
        if (ts < 0) return false;
        const CharacterSlot& c = self->st->characters[ts];
        // TowerEntity.java:700-713 @ c82e2d0f
        if (!c.is_active(SLOT_TARGETING) || c.state != GridEntityState::ATTACKING) {
            return true;
        }
        const UnitRow& u = self->eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (wrap_sub(u.load_time_ms, c.targeting.load_timer_ms) <= wait_after_atk_ms) {
            return false;
        }
        int32_t hit_speed = u.hit_speed_ms;
        if (hit_speed <= 0) return true;
        int32_t atk_time = c.targeting.attack_timer_ms;
        int32_t rem = wrap_sub(hit_speed, wrap_sub(atk_time, wrap_mul(fixed::div(atk_time, hit_speed), hit_speed)));
        return rem > delay_thr_ms;
    };
    batch_b_ops.next_hit_id = [](void* ctx) noexcept -> int32_t {
        return ++static_cast<BattleStepContext*>(ctx)->st->hit_counter;
    };
    batch_b_ops.tether_scaled_by_followed = [](void* ctx) noexcept -> bool {
        return static_cast<BattleStepContext*>(ctx)->st->client_17;
    };

    // [C] Extended Entity Mutations
    batch_b_ops.set_position = [](void* ctx, int32_t id, int32_t x, int32_t y, int32_t z, bool warp) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        EntityRef ref{};
        if (!self->find_entity_ref_live_or_pending(id, ref)) return;
        if (ref.kind == KIND_CHARACTER) {
            CharacterSlot& c = self->st->characters[ref.slot];
            if (warp) {
                c.prev_x = x; c.prev_y = y; c.prev_z = z;
            }
            c.x = x; c.y = y; c.z = z;
            // Exact port of ArcPullRun.java:197-198 & CharacterEntity.java:6124-6127:
            // moved_since_copy is ONLY updated by MovementComponent::refresh().
            self->sync_slot_to_views(ref.slot);
        } else if (ref.kind == KIND_PROJECTILE) {
            ProjectileState& p = self->st->projectiles[ref.slot].state;
            p.x = x; p.y = y; p.z = z;
        } else if (ref.kind == KIND_AREA_EFFECT) {
            AreaEffectState& a = self->st->areas[ref.slot].state;
            a.x = x; a.y = y;
        }
    };
    batch_b_ops.set_facing = [](void* ctx, int32_t id, int32_t dx, int32_t dy) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return;
        self->st->characters[s].dir_x = dx;
        self->st->characters[s].dir_y = dy;
    };
    batch_b_ops.face_toward = [](void* ctx, int32_t id, int32_t tx, int32_t ty) noexcept {
        // Exact port of CharacterEntity.java:3094-3100 (faceToward): unconditionally writes normalized facing (0,0 if coincident).
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return;
        CharacterSlot& c = self->st->characters[s];
        Vec2i dir{wrap_sub(tx, c.x), wrap_sub(ty, c.y)};
        fixed::normalize(dir, FACING_LENGTH);
        c.dir_x = dir.x;
        c.dir_y = dir.y;
        self->sync_slot_to_views(s);
    };
    batch_b_ops.request_state = [](void* ctx, int32_t id, int32_t state) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s >= 0) self->set_entity_state(s, state);
    };
    batch_b_ops.set_deploy_countdown = [](void* ctx, int32_t id, int32_t ms, bool enter_deploying) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return;
        // CharacterEntity.deployFor(ms) (CharacterEntity.java:1021-1026): set state BEFORE countdown!
        if (enter_deploying && self->st->characters[s].state != GridEntityState::CLONE_SETUP) {
            self->set_entity_state(s, GridEntityState::DEPLOYING);
        }
        self->st->characters[s].deploy_countdown = ms;
        self->sync_slot_to_views(s);
    };
    batch_b_ops.cut_deploy = [](void* ctx, int32_t id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return;
        self->st->characters[s].deploy_countdown = 0;
        if (self->st->characters[s].state == GridEntityState::DEPLOYING) {
            self->set_entity_state(s, GridEntityState::STANDING);
        }
    };
    batch_b_ops.switch_movement = [](void* ctx, int32_t id, bool on) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s >= 0) self->switch_component(s, SLOT_MOVEMENT, on);
    };
    batch_b_ops.set_flying_height_override = [](void* ctx, int32_t id, int32_t height) noexcept {
        // Exact port of WorldEntity.java:1922-1924 (setFlyingHeightOverride): does NOT touch view.air!
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return;
        self->st->characters[s].flying_height_override = height;
    };
    batch_b_ops.set_pending_flags = [](void* ctx, int32_t id, TagMask mask) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s >= 0) {
            self->st->characters[s].pending_flags |= mask.lo;
            self->ws.combat_views[s].pending_flags |= mask.lo;
            self->ws.grid_views[s].pending_flags |= mask.lo;
            self->ws.move_views[s].pending_flags |= mask.lo;
        }
    };
    batch_b_ops.raise_warp_tags = [](void* ctx, int32_t id, TagMask mask) noexcept {
        // Exact port of CharacterEntity.java:5385-5387 (raiseWarpTags): ONLY pendingFlags (takes effect next tick)!
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s >= 0) {
            self->st->characters[s].pending_flags |= mask.lo;
            self->ws.combat_views[s].pending_flags |= mask.lo;
            self->ws.grid_views[s].pending_flags |= mask.lo;
            self->ws.move_views[s].pending_flags |= mask.lo;
        }
    };
    batch_b_ops.start_spawn_immunity = [](void* ctx, int32_t id) noexcept {
        // Exact port of CharacterEntity.java:1032-1035 (startSpawnImmunity)
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s >= 0) {
            self->st->characters[s].timers.spawn_immune = true;
            self->st->characters[s].timers.spawn_immune_elapsed_ms = 0;
        }
    };
    batch_b_ops.set_retarget_cooldown = [](void* ctx, int32_t id, int32_t ms) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s >= 0) self->st->characters[s].targeting.retarget_cooldown_ms = ms;
    };
    batch_b_ops.set_reference = [](void* ctx, int32_t id, int32_t target_id, bool refresh, bool keep_windup, bool skip_recheck, bool drop_raw) noexcept {
        // Exact port of WorldEntity.java:2631-2677 (tauntReference / tauntDrop / warpReference)
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return;
        CharacterSlot& c = self->st->characters[s];
        int16_t ts = self->find_char_slot_live_or_pending(target_id);
        TargetView* tv = (ts >= 0) ? &self->ws.target_views[ts] : nullptr;
        if (drop_raw && tv == nullptr) {
            c.targeting.reference = nullptr;
            c.targeting.kept_by_pending_damage_check = false;
            c.reference_id = INVALID_ENTITY_ID;
            return;
        }
        self->sync_slot_to_views(s);
        if (ts >= 0) self->sync_slot_to_views(ts);
        self->bind_targeting_references(s);
        self->setup_selection_chain(s);
        SelectionQueries sq = self->ws.selection_chains[s].as_selection_queries();
        AcceptsSlotCtx actx{self, s};
        TargetingOutcome outcome{};
        if (!c.is_tower) {
            outcome.route_preparer_ctx = &actx;
            outcome.route_preparer = [](void* p) noexcept {
                auto* a = static_cast<AcceptsSlotCtx*>(p);
                a->self->pull_from_combat(a->slot);
                a->self->prepare_route_for(a->slot);
            };
        }
        ReferenceSetter::set_reference(c.targeting, tv, refresh, keep_windup, skip_recheck, &sq, outcome);
        c.reference_id = c.targeting.reference ? c.targeting.reference->id() : INVALID_ENTITY_ID;
        c.previous_reference_id = c.targeting.previous_reference ? c.targeting.previous_reference->id() : INVALID_ENTITY_ID;
        if (outcome.resume_requested && !c.is_tower) {
            self->resume_character(s);
        }
        if (c.action_holder_idx >= 0) {
            self->st->action_holders[c.action_holder_idx].reference_stored(self->action_env, c.reference_id);
        }
        // Note: ReferenceSetter::set_reference already invokes outcome.route_preparer when needed
        // (WorldEntity.java:2631-2677, AttackChainRun.java:267); do NOT wipe the prepared route here.
        self->sync_slot_to_views(s);
    };
    batch_b_ops.mark_target = [](void* ctx, int32_t id, int32_t target_id, int32_t prio) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return;
        CharacterSlot& c = self->st->characters[s];
        for (int32_t i = 0; i < c.target_queue_count; ++i) {
            if (c.target_queue[i].entity_id == target_id) {
                c.target_queue[i].priority = prio;
                return;
            }
        }
        if (c.target_queue_count < BW_MAX_TARGET_QUEUE) {
            c.target_queue[c.target_queue_count++] = TargetQueueEntry{target_id, prio};
        }
    };
    batch_b_ops.dash_onto = [](void* ctx, int32_t id, int32_t target_id) noexcept {
        // Exact port of CharacterEntity.java:4458-4472 (dashOnto)
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        int16_t ts = self->find_char_slot_live_or_pending(target_id);
        if (s < 0 || ts < 0) return;
        self->switch_component(s, SLOT_MOVEMENT, true);
        self->dash_reset(s);
        CharacterSlot& c = self->st->characters[s];
        self->sync_slot_to_views(s);
        self->sync_slot_to_views(ts);
        self->bind_targeting_references(s);
        self->setup_selection_chain(s);
        SelectionQueries sq = self->ws.selection_chains[s].as_selection_queries();
        ReferenceSetter::set_reference(
            c.targeting, &self->ws.target_views[ts], false, false, false, &sq,
            self->ws.selection_chains[s].outcome);
        self->pull_from_combat(s);
        const CharacterSlot& t = self->st->characters[ts];
        self->start_dash_for(s, t.x, t.y, t.collision_radius);
    };
    batch_b_ops.charge_to = [](void* ctx, int32_t id, int32_t x, int32_t y) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return;
        // CharacterEntity.guardHost().charge(x, y) (CharacterEntity.java:3157-3165): DashStart to (x, y)
        self->start_dash_for(s, x, y, 0);
    };
    batch_b_ops.reset_pending_damage_at_warp = [](void* ctx, int32_t id) noexcept {
        // Exact port of CharacterSpawns.java:994-1012: clear pendingDamageAmount, sync views, drop aimed projectiles
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s >= 0) {
            self->st->characters[s].pending_damage_amount = 0;
            self->ws.grid_views[s].pending_damage_amount = 0;
            self->ws.combat_views[s].pending_damage_amount = 0;
            self->ws.move_views[s].pending_damage_amount = 0;
            self->drop_projectiles_aimed_at(id);
        }
    };
    batch_b_ops.remove_buff_row = [](void* ctx, int32_t id, int32_t buff_id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return;
        CharacterSlot& c = self->st->characters[s];
        for (int32_t i = c.buffs.count - 1; i >= 0; --i) {
            if (c.buffs.at(self->st->buff_pool, i).buff_id == buff_id) {
                self->remove_buff_at(s, i, true);
            }
        }
    };
    batch_b_ops.clear_attack_and_no_pushback = [](void* ctx, int32_t id) noexcept {
        // Exact port of CharacterEntity.java:5152-5153 (counterTargetOf):
        // clears the owner's attack in progress and raises NO_PUSHBACK for one step.
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return;
        CharacterSlot& c = self->st->characters[s];
        c.targeting.clear_attack();
        c.pending_flags |= self->eng.entity_flags_.no_pushback;
        self->sync_slot_to_views(s);
    };
    // Exact port of CharacterEntity.java:2695-2724 (pushedByGuard / pushEntry) @ c82e2d0f
    // forced=true: UppercutRun -> pushEntry(attack=true, subtract=proportional, keepLonger=reset_if_stronger)
    // forced=false: DamagingPushBackRun -> pushedByGuard(attack=false, subtract=proportional, keepLonger=continuous)
    batch_b_ops.push_entry = [](void* ctx, int32_t target_id, int32_t fx, int32_t fy, int32_t strength, bool forced, bool proportional, bool reset_if_stronger, bool continuous) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ts = self->find_char_slot_live_or_pending(target_id);
        if (ts < 0 || self->st->characters[ts].is_tower) return 0;
        CharacterSlot& tc = self->st->characters[ts];
        if (!forced) {
            if (!tc.movement_component || !tc.is_active(SLOT_MOVEMENT) || tc.state == GridEntityState::WAITING_TO_DEPLOY) {
                return -1;
            }
        } else if (!tc.movement_component) {
            return 0;
        }
        const bool keep_longer = forced ? reset_if_stronger : continuous;
        if (tc.movement.pushback_in_flight != 0 && !keep_longer) {
            return 0;
        }
        self->sync_slot_to_views(ts);
        AcceptsSlotCtx pctx{self, ts};
        move::PushbackQueries pq = self->make_pushback_queries(pctx);
        move::PushbackRequest::set(
            tc.movement, self->ws.move_views[ts], pq,
            fx, fy, strength, /*attack=*/forced, /*subtract=*/proportional, keep_longer);
        self->pull_from_move(ts);
        return 1;
    };
    batch_b_ops.release_projectile = [](void* ctx, int32_t pid) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ps = self->find_proj_slot_live_or_pending(pid);
        if (ps >= 0) self->st->projectiles[ps].state.released = true;
    };
    batch_b_ops.end_area_effect = [](void* ctx, int32_t aid, bool zero_countdown_only) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t as = self->find_area_slot_live_or_pending(aid);
        if (as < 0) return;
        self->st->areas[as].state.countdown = zero_countdown_only ? 0 : -1;
    };
    batch_b_ops.turn_over_unit = [](void* ctx, int32_t uid, int32_t new_side) noexcept {
        // Exact port of BarbReRollRun.java:144-152 & WorldEntity.java:702-706 @ c82e2d0f:
        // takes the facing summoner's side/castId, clears deployIndex to NO_PLAY (-1),
        // and re-registers default targets for the new side without dropping targeting.reference or route.
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(uid);
        if (s < 0) return;
        CharacterSlot& c = self->st->characters[s];
        const int16_t ks = self->st->king_slot[new_side & 1];
        if (ks >= 0 && self->st->characters[ks].in_use) {
            c.side = self->st->characters[ks].side;
            c.cast_id = self->st->characters[ks].cast_id;
        } else {
            c.side = new_side;
        }
        c.deploy_index = -1; // BarbReRollRun.NO_PLAY
        self->register_candidates_for_slot(s, true);
        self->sync_slot_to_views(s);
    };
    batch_b_ops.set_charge_percent = [](void* ctx, int32_t id, int32_t percent) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(id);
        if (s < 0) return;
        CharacterSlot& c = self->st->characters[s];
        const UnitRow& u = self->eng.tables_->units[static_cast<size_t>(c.unit_id)];
        int32_t charge_range = self->buff_override_charge_range(c);
        if (charge_range <= 0) charge_range = u.charge_range;
        if (charge_range > 0) {
            c.movement.charge_progress = fixed::div(wrap_mul(charge_range, percent), 100);
        }
    };
    batch_b_ops.activate_evolutions = [](void* ctx, int32_t owner_id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (!self->st->has_match) return;
        int16_t s = self->find_char_slot_live_or_pending(owner_id);
        if (s < 0) return;
        int32_t side = self->st->characters[s].side & 1;
        MatchSide& ms = self->st->match.sides[side];
        for (int32_t i = 0; i < ms.deck_size; ++i) {
            MatchCardRef evo{};
            if ((ms.slot_flags[i] & SLOT_FLAG_EVOLUTION) != 0 && ms.deck[i].find_form(MatchCard::EVO_FORM, evo) && evo.dark_elixir_cost > 0) {
                ms.evolution_counts[i] = evo.dark_elixir_cost;
            }
        }
    };
    batch_b_ops.morph_entity = [](void* ctx, int32_t id, int32_t new_uid) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t old_slot = self->find_char_slot_live_or_pending(id);
        if (old_slot < 0 || new_uid == INVALID_ROW_INDEX) return;
        CharacterSlot& old = self->st->characters[old_slot];
        int16_t mslot = self->create_character(new_uid, old.side, old.x, old.y, PackedLevel::level(old.packed_level), old.lane, -1, false);
        if (mslot < 0) return;
        CharacterSlot& made = self->st->characters[mslot];
        made.state = GridEntityState::STANDING;
        made.deploy_countdown = 0;
        made.dir_x = old.dir_x;
        made.dir_y = old.dir_y;
        made.cast_id = old.cast_id;
        made.deploy_index = old.deploy_index;
        if (made.has_hit_points && old.has_hit_points && old.hp.maximum > 0) {
            int32_t share = fixed::div(wrap_mul(old.hp.hit_points, 100000), old.hp.maximum);
            int32_t rescaled = fixed::div(wrap_mul(made.hp.maximum, share), 100000);
            made.hp.hit_points = rescaled >= 1 ? rescaled : 1;
            self->refresh_hit_points(mslot);
        }
        made.pending_damage_amount = wrap_add(made.pending_damage_amount, old.pending_damage_amount);
        made.pending_damage_duration_ms = old.pending_damage_duration_ms;
        old.morphed = true;
        self->holder_add(KIND_CHARACTER, mslot);
        self->set_entity_state(mslot, GridEntityState::DEPLOYING);
        self->start_character(mslot);
    };

    // [D] Grid, Spawning, Projectiles, Capture & Raw Damage
    batch_b_ops.tile_is_water = [](void* ctx, int32_t col, int32_t row) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (col < 0 || col >= self->st->grid.width || row < 0 || row >= self->st->grid.height) return false;
        return (self->st->grid.tiles(col, row) & TileMap::WATER_BIT) != 0;
    };
    batch_b_ops.tile_is_blocked_only = [](void* ctx, int32_t col, int32_t row) noexcept -> bool {
        // Exact port of CharacterSpawns.java:905 & 1025 (WARP_BLOCKED_CELL == 0x10)
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (col < 0 || col >= self->st->grid.width || row < 0 || row >= self->st->grid.height) return true;
        return self->st->grid.tiles(col, row) == 0x10;
    };
    batch_b_ops.roll_blocked = [](void* ctx, int32_t x, int32_t y) noexcept -> bool {
        // Exact port of BattleWorld.java:3167-3181 (rollBlocked: ROLL_BLOCKING_CELL == 0x10 only, NOT water!)
        auto* self = static_cast<BattleStepContext*>(ctx);
        if ((x | y) < 0 || x >= self->eng.tile_map_.width * TileMap::CELL_UNITS
            || y >= self->eng.tile_map_.height * TileMap::CELL_UNITS) {
            return true;
        }
        int32_t col = fixed::div(x, TileMap::CELL_UNITS) & ~1;
        int32_t row = fixed::div(y, TileMap::CELL_UNITS) & ~1;
        for (int32_t j = 0; j < 2; ++j) {
            for (int32_t i = 0; i < 2; ++i) {
                if (self->st->grid.tiles(col + i, row + j) == 0x10) {
                    return true;
                }
            }
        }
        return false;
    };
    batch_b_ops.roll_deflection_pass = [](void* ctx, int32_t pid) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ps = self->find_proj_slot_live_or_pending(pid);
        if (ps >= 0) {
            int32_t def_before = self->st->projectiles[ps].state.deflections;
            ProjectileDeflection::roll_deflection_pass(self->st->projectiles[ps].state, self->proj_ops);
            if (self->eng.cov != nullptr && self->st->projectiles[ps].state.deflections > def_before) {
                self->eng.cov->projectile_deflected +=
                    static_cast<uint64_t>(self->st->projectiles[ps].state.deflections - def_before);
            }
        }
    };
    batch_b_ops.relocate_off_water = [](void* ctx, int32_t x, int32_t y, int32_t* ox, int32_t* oy) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int32_t packed = Relocation::relocate(self->st->grid, x, y, -1);
        if (ox) *ox = Relocation::unpack_x(packed);
        if (oy) *oy = Relocation::unpack_y(packed);
    };
    batch_b_ops.clamp_arena = [](void* ctx, int32_t x, int32_t y, int32_t* ox, int32_t* oy) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (ox) *ox = arena_inset(x, self->eng.tile_map_.width);
        if (oy) *oy = arena_inset(y, self->eng.tile_map_.height);
    };
    batch_b_ops.create_area_effect = [](void* ctx, int32_t creator_id, int32_t aoe_id, int32_t x, int32_t y, int32_t side, int32_t packed_lvl, int32_t parent_id, int32_t follow_id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int32_t cast_id = SPAWN_UNMODELLED_CAST_ID;
        int16_t cs = self->find_char_slot_live_or_pending(creator_id);
        if (cs >= 0) cast_id = self->st->characters[cs].cast_id;
        int16_t as = self->create_area_effect(aoe_id, x, y, side, packed_lvl, parent_id, follow_id, cast_id);
        return as >= 0 ? self->st->areas[as].state.id : INVALID_ENTITY_ID;
    };
    batch_b_ops.launch_projectile = [](void* ctx, int32_t launcher_id, int32_t proj_id, int32_t target_id, int32_t sx, int32_t sy, int32_t sz, int32_t tx, int32_t ty, int32_t speed_ovr) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ps = self->alloc_projectile_slot();
        if (ps < 0) return INVALID_ENTITY_ID;
        int32_t side = self->action_ops.entity_side(ctx, launcher_id);
        ProjectileState& p = self->st->projectiles[ps].state;
        p.init(proj_id, side);
        if (speed_ovr > 0) p.override_speed(speed_ovr);
        if (speed_ovr == -2) {
            int16_t ls = self->find_char_slot_live_or_pending(launcher_id);
            if (ls >= 0) {
                self->from_callback([&] { ProjectileLauncher::launch_at(
                    p, launcher_id, self->st->characters[ls].unit_id,
                    self->unit_projectile_start_radius(ls), self->unit_projectile_start_z(ls),
                    target_id, self->proj_ops); });
            } else {
                self->from_callback([&] { ProjectileLauncher::launch_from_action(p, launcher_id, target_id, sx, sy, sz, tx, ty, self->proj_ops); });
            }
        } else if (speed_ovr == -3) {
            self->from_callback([&] { ProjectileLauncher::launch_thrown(p, launcher_id, target_id, sx, sy, sz, self->proj_ops); });
        } else {
            self->from_callback([&] { ProjectileLauncher::launch_from_action(p, launcher_id, target_id, sx, sy, sz, tx, ty, self->proj_ops); });
        }
        self->register_projectile_entity(ps, INVALID_ENTITY_ID);
        return p.id;
    };
    batch_b_ops.spawn_character = [](void* ctx, int32_t spawner_id, int32_t uid, int32_t x, int32_t y, int32_t ref_id, int32_t face_x, int32_t face_y, bool use_deploy, bool is_guard) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (uid == INVALID_ROW_INDEX) return INVALID_ENTITY_ID;
        int32_t side = self->action_ops.entity_side(ctx, spawner_id);
        int32_t packed = self->action_ops.entity_packed_level(ctx, spawner_id);
        const UnitRow& cu = self->eng.tables_->units[static_cast<size_t>(uid)];
        const RarityTable& crt = self->eng.rarity_table(cu.rarity_id);
        int32_t lvl = PackedLevel::level(PackedLevel::pack(packed, crt));
        int32_t spawn_x = x;
        int32_t spawn_y = y;
        const bool is_ghost_summon = (!is_guard && spawner_id != INVALID_ENTITY_ID && (spawner_id / IDS_PER_KIND) == KIND_AREA_EFFECT);
        // Exact port of CharacterSpawns.java:1604-1614 (ghostSummon searches passable position for area-effect summon)
        if (is_ghost_summon) {
            struct PassCtx { const CellMapView* cmv; int32_t col; };
            PassCtx pctx{&self->eng.cell_map_view_, cu.collision_radius};
            auto pass_fn = [](int32_t px, int32_t py, void* pctx_raw) noexcept -> bool {
                auto* pc = static_cast<PassCtx*>(pctx_raw);
                return SpawnPassable::passable(*pc->cmv, px, py, pc->col);
            };
            Vec2i at{x, y};
            SpawnPlacement::position(x, y, 0, 1, true, 0, 0, SPAWN_NO_REACH, 0, 0, +pass_fn, &pctx, at);
            spawn_x = at.x;
            spawn_y = at.y;
        }
        int16_t cs = self->create_character(
            uid, side, arena_inset(spawn_x, self->eng.tile_map_.width),
            arena_inset(spawn_y, self->eng.tile_map_.height), lvl, -1, -1, true);
        if (cs < 0) return INVALID_ENTITY_ID;
        CharacterSlot& ch = self->st->characters[cs];
        ch.creator_id = spawner_id;
        int16_t ss = self->find_char_slot_live_or_pending(spawner_id);
        if (ss >= 0) ch.cast_id = self->st->characters[ss].cast_id;
        if (is_guard) {
            // CharacterSpawns.spawnGuard (CharacterSpawns.java:887-900):
            // list guardRun tags (NO_CHECKCOLLISIONS | NO_CHECKAVOIDANCE | NO_BUFFS | NO_SHADOW) BEFORE addRegistered!
            uint64_t gflags = self->eng.tables_->entity_flags.no_check_collisions.lo
                            | self->eng.tables_->entity_flags.no_check_avoidance.lo
                            | self->eng.tables_->entity_flags.no_buffs.lo;
            for (const GameTagRow& gt : self->eng.tables_->game_tags) {
                if (self->eng.tables_->str(gt.name) == "NO_SHADOW") {
                    TagMask m{};
                    m.set(gt.row_index);
                    gflags |= m.lo;
                    break;
                }
            }
            ch.flags |= gflags;
            ch.pending_flags |= gflags;
            int32_t cid = self->holder_add_registered(KIND_CHARACTER, cs);
            Vec2i facing{wrap_sub(face_x, ch.x), wrap_sub(face_y, ch.y)};
            fixed::normalize(facing, FACING_LENGTH);
            ch.dir_x = facing.x;
            ch.dir_y = facing.y;
            self->set_entity_state(cs, GridEntityState::DEPLOYING);
            self->run_combat_gate(cs, ch.is_active(SLOT_TARGETING) && ch.state != GridEntityState::WAITING_TO_DEPLOY);
            return cid;
        }
        if (is_ghost_summon) {
            // Exact port of CharacterSpawns.java:1624-1630 + CharacterEntity.java:5058-5082 (ghostSummon)
            ch.start_on_admission = true;
            self->set_entity_state(cs, GridEntityState::DEPLOYING);
            int32_t cid = self->holder_add(KIND_CHARACTER, cs);
            if (ref_id != INVALID_ENTITY_ID) {
                int16_t rs = self->find_char_slot_live_or_pending(ref_id);
                if (rs >= 0 && self->st->characters[rs].alive && self->st->characters[rs].has_hit_points
                    && self->st->characters[rs].hp.hit_points > 0) {
                    self->sync_slot_to_views(cs);
                    self->sync_slot_to_views(rs);
                    self->bind_targeting_references(cs);
                    self->setup_selection_chain(cs);
                    if (self->ws.selection_chains[cs].validate(&self->ws.target_views[rs], ReferenceValidator::MODE_TAKE)) {
                        SelectionQueries sq = self->ws.selection_chains[cs].as_selection_queries();
                        AcceptsSlotCtx actx{self, cs};
                        TargetingOutcome outcome{};
                        if (!ch.is_tower) {
                            outcome.route_preparer_ctx = &actx;
                            outcome.route_preparer = [](void* p) noexcept {
                                auto* a = static_cast<AcceptsSlotCtx*>(p);
                                a->self->pull_from_combat(a->slot);
                                a->self->prepare_route_for(a->slot);
                            };
                        }
                        ReferenceSetter::set_reference(
                            ch.targeting, &self->ws.target_views[rs], false, false, false, &sq, outcome);
                        ch.reference_id = ch.targeting.reference ? ch.targeting.reference->id() : INVALID_ENTITY_ID;
                        ch.previous_reference_id = ch.targeting.previous_reference ? ch.targeting.previous_reference->id() : INVALID_ENTITY_ID;
                        if (outcome.resume_requested && !ch.is_tower) {
                            self->resume_character(cs);
                        }
                    }
                }
            }
            {
                Vec2i facing{wrap_sub(face_x, ch.x), wrap_sub(face_y, ch.y)};
                if ((facing.x | facing.y) != 0) {
                    fixed::normalize(facing, FACING_LENGTH);
                    ch.dir_x = facing.x;
                    ch.dir_y = facing.y;
                }
            }
            self->run_combat_gate(
                cs,
                ch.is_active(SLOT_TARGETING)
                    && ch.state != GridEntityState::DEPLOYING
                    && ch.state != GridEntityState::WAITING_TO_DEPLOY);
            self->sync_slot_to_views(cs);
            return cid;
        }
        if ((face_x | face_y) != 0) {
            ch.dir_x = face_x;
            ch.dir_y = face_y;
        }
        // Exact port of CharacterSpawns.java:1273 & CharacterEntity.java:1013-1015 @ c82e2d0f
        if (use_deploy && cu.deploy_time_ms >= 1) {
            self->set_entity_state(cs, GridEntityState::DEPLOYING);
        } else if (!use_deploy) {
            ch.state = GridEntityState::STANDING;
            ch.deploy_countdown = 0;
        }
        ch.start_on_admission = true;
        int32_t cid = INVALID_ENTITY_ID;
        if (ref_id != INVALID_ENTITY_ID) {
            cid = self->holder_add_registered(KIND_CHARACTER, cs);
        } else {
            cid = self->holder_add(KIND_CHARACTER, cs);
            ch.timers.spawn_immune = true;
            ch.timers.spawn_immune_elapsed_ms = 0;
        }
        if (ref_id != INVALID_ENTITY_ID) {
            int16_t rs = self->find_char_slot_live_or_pending(ref_id);
            if (rs >= 0) {
                ch.targeting.reference = &self->ws.target_views[rs];
                ch.reference_id = ref_id;
            }
        }
        EntityRef sref{};
        if (self->find_entity_ref_live_or_pending(spawner_id, sref)) {
            if (ActionHolder* sah = self->existing_action_holder(sref)) {
                sah->child_spawned(self->st->action_storage, cid);
            }
        }
        return cid;
    };
    batch_b_ops.mirrored_extra_spell = [](void* ctx, int32_t cause_proj_id, int32_t proj_id) {
        // Exact port of BattleWorld.java:2013-2032 (castMirroredExtraSpell)
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t cps = self->find_proj_slot_live_or_pending(cause_proj_id);
        if (cps < 0 || proj_id == INVALID_ROW_INDEX) return;
        const ProjectileState src_copy = self->st->projectiles[cps].state;
        self->from_callback([&] { ProjectileFlight::cast_mirrored_extra_spell(self->proj_ops, src_copy, proj_id); });
    };
    batch_b_ops.shoot_parallel_projectiles = [](void* ctx, int32_t owner_proj_id, int32_t proj_id, int32_t count, int32_t dist) {
        // BattleWorld.java:2048-2080 + ProjectileEntity.java:533-545 (launchAcross)
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ops_s = self->find_proj_slot_live_or_pending(owner_proj_id);
        if (ops_s < 0 || proj_id == INVALID_ROW_INDEX || count <= 0) return;
        const ProjectileState op = self->st->projectiles[ops_s].state;
        const ProjectileRow& src_row = self->eng.tables_->projectiles[static_cast<size_t>(op.row_index)];
        const ProjectileRow& data = self->eng.tables_->projectiles[static_cast<size_t>(proj_id)];
        int32_t aim_x = op.aim_x;
        int32_t aim_y = op.aim_y;
        if (op.target_id != INVALID_ENTITY_ID && src_row.homing != 0) {
            int16_t ts = self->find_char_slot_live_or_pending(op.target_id);
            if (ts >= 0) {
                aim_x = self->st->characters[ts].x;
                aim_y = self->st->characters[ts].y;
            }
        }
        int32_t dx = wrap_sub(aim_x, op.x);
        int32_t dy = wrap_sub(aim_y, op.y);
        Vec2i travel{dx, dy};
        fixed::normalize(travel, data.projectile_range >= 1 ? data.projectile_range : fixed::guarded_distance(dx, dy));
        int32_t denom = (count > 2 ? count : 2) - 1;
        int32_t spacing = fixed::div(dist, denom);
        int32_t offset = wrap_neg(fixed::div(dist, 2));
        for (int32_t k = 0; k < count; ++k) {
            Vec2i across{wrap_neg(dy), dx};
            fixed::normalize(across, offset);
            int32_t sx = wrap_add(op.x, across.x);
            int32_t sy = wrap_add(op.y, across.y);
            int16_t ps = self->alloc_projectile_slot();
            if (ps < 0) break;
            ProjectileState& np = self->st->projectiles[ps].state;
            np.init(proj_id, op.side);
            self->from_callback([&] { ProjectileEntityOps::launch_across(
                np, self->proj_ops, op, sx, sy, wrap_add(sx, travel.x), wrap_add(sy, travel.y)); });
            self->register_projectile_entity(ps, INVALID_ENTITY_ID);
            offset = wrap_add(offset, spacing);
        }
    };
    batch_b_ops.cannon_bomb_drop = [](void* ctx, int32_t cause_aoe_id, int32_t proj_id, int32_t height) {
        // Exact port of BattleWorld.java:3391-3404 (cannonBomb) & ProjectileEntity.java:611-617 (dropOnto)
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t as = self->find_area_slot_live_or_pending(cause_aoe_id);
        if (as < 0 || proj_id == INVALID_ROW_INDEX) return;
        const AreaEffectState& ae = self->st->areas[as].state;
        const AreaEffectRow& arow = self->eng.tables_->area_effects[static_cast<size_t>(ae.row_index)];
        const int32_t lifetime = ae.lifetime_override >= 0 ? ae.lifetime_override : arow.life_duration_ms;
        const int32_t steps = fixed::div(lifetime, TICK_MS);
        const int32_t speed = (steps == 0) ? 0 : fixed::div(height, steps);
        int16_t ps = self->alloc_projectile_slot();
        if (ps < 0) return;
        ProjectileState& p = self->st->projectiles[ps].state;
        p.init(proj_id, ae.side);
        self->from_callback([&] { ProjectileEntityOps::launch_from_area(p, self->proj_ops, ae, INVALID_ENTITY_ID, ae.x, ae.y, height, ae.x, ae.y); });
        p.area_target_id = ae.id;
        p.speed_override = speed;
        p.cast_id = ae.cast_id;
        self->register_projectile_entity(ps, INVALID_ENTITY_ID);
    };
    batch_b_ops.queue_raw_damage = [](void* ctx, int32_t attacker_id, int32_t target_id, int32_t amount, int32_t dx, int32_t dy, int32_t /*side*/, bool no_counter, bool lift_hidden) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (self->st->hit_queue.hit_count >= BW_MAX_HIT_QUEUE) return;
        QueuedHit& q = self->st->hit_queue.hits[self->st->hit_queue.hit_count++];
        q = QueuedHit{};
        q.kind = QueuedHitKind::DIRECT;
        q.source_id = attacker_id;
        q.cause_id = attacker_id;
        q.target_id = target_id;
        q.amount = amount;
        q.damage_id = ++self->st->hit_counter;
        q.dir_x = dx;
        q.dir_y = dy;
        q.passes_hidden = lift_hidden;
        q.no_counter = no_counter;
    };
    batch_b_ops.listened_damage = [](void* ctx, int32_t attacker_id, int32_t damage, int32_t hit_id, bool crown_tower, int32_t target_id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        EntityRef ref{};
        if (!self->find_entity_ref_live_or_pending(attacker_id, ref)) return damage;
        ActionHolder* ah = self->existing_action_holder(ref);
        if (!ah) return damage;
        return actions_batch_b_listened_damage(*ah, self->action_env, damage, hit_id, crown_tower, target_id);
    };
    batch_b_ops.capture_put_on = [](void* ctx, int32_t /*owner_id*/, int32_t uid, int32_t x, int32_t y, int32_t height_mod, int32_t height_cap) noexcept {
        // Exact port of BattleWorld.java:3334-3349 (capturePutOn)
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(uid);
        if (s < 0) return;
        CharacterSlot& c = self->st->characters[s];
        c.x = x; c.y = y;
        if (c.movement_component && !c.is_tower) {
            if (self->action_ops.entity_in_the_air(ctx, uid)) {
                c.z = 0;
                self->set_entity_state(s, GridEntityState::STANDING);
            }
            self->reset_route(s);
            if (height_mod != 0) {
                // Exact port of BattleWorld.java:3345-3348 (startLayering + pushHeight)
                c.layered = true;
                if (c.height_push_count < BW_MAX_HEIGHT_PUSHES) {
                    c.height_pushes[c.height_push_count++] = HeightPushEntry{height_mod, height_cap};
                }
            }
        }
        // Exact port of BattleWorld.java:3334-3349 & CharacterEntity.java:6124-6127:
        // moved_since_copy is ONLY updated by MovementComponent::refresh().
        self->sync_slot_to_views(s);
    };
    batch_b_ops.capture_dragged = [](void* ctx, int32_t /*owner_id*/, int32_t uid, int32_t nx, int32_t ny, int32_t fx, int32_t fy) noexcept {
        // Exact port of BattleWorld.java:3318-3322 & CharacterEntity.java:3094-3100 (warpTo + faceToward; NO resetRoute, NO moved_since_copy, unconditional facing write).
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(uid);
        if (s < 0) return;
        CharacterSlot& c = self->st->characters[s];
        c.x = nx; c.y = ny;
        Vec2i dir{wrap_sub(fx, nx), wrap_sub(fy, ny)};
        fixed::normalize(dir, FACING_LENGTH);
        c.dir_x = dir.x; c.dir_y = dir.y;
        self->sync_slot_to_views(s);
    };
    batch_b_ops.capture_tagged = [](void* ctx, int32_t uid, bool hold_tags) noexcept {
        // Exact port of BattleWorld.java:3126-3136 & 3288-3294 (captureTagged)
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(uid);
        if (s < 0) return;
        const auto& ef = self->eng.entity_flags_;
        uint64_t bits = ef.no_dash | ef.building_death_spawn_find_location | ef.ability_disabled | ef.captured;
        if (hold_tags) {
            bits |= (ef.no_move | ef.no_summon | ef.no_attack);
        }
        self->st->characters[s].pending_flags |= bits;
        self->sync_slot_to_views(s);
    };
    batch_b_ops.axe_push = [](void* ctx, int32_t /*axe_id*/, int32_t target_id, int32_t fx, int32_t fy, int32_t strength, int32_t /*hit_id*/) noexcept {
        // Exact port of BattleWorld.java:3108-3115 + CharacterEntity.java:2543-2560 (axePush -> pushedFrom)
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ts = self->find_char_slot_live_or_pending(target_id);
        if (ts < 0) return;
        CharacterSlot& tc = self->st->characters[ts];
        if (tc.is_tower || !tc.movement_component || !tc.movement_active) return;
        self->sync_slot_to_views(ts);
        AcceptsSlotCtx pctx{self, ts};
        move::PushbackQueries pq = self->make_pushback_queries(pctx);
        move::PushbackRequest::request(tc.movement, self->ws.move_views[ts], pq, fx, fy, strength, false, false, false, false, false);
        self->pull_from_move(ts);
    };

    action_ops.on_removed = [](void* ctx, int32_t /*owner_id*/, const ActionInstance& removed) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (removed.class_type == ACT_CAPTURE_CHARACTER && removed.sub_state < static_cast<uint8_t>(CapturePool::MAX_SLOTS)) {
            self->st->capture_pool.release(static_cast<int32_t>(removed.sub_state));
        }
    };
    action_ops.batch_b_ctx = &batch_b_ops;
    action_env.host = &action_ops;
    action_env.active_context_id = nullptr;

    // 4. ProjectileHostOps
    batch_b_ops.validate_target_take = [](void* ctx, int32_t owner_id, int32_t candidate_id) noexcept -> bool {
        // Exact port of DashingAttackChainRun.java:129-141 (alive + MODE_TAKE when targeting active)
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t os = self->find_char_slot_live_or_pending(owner_id);
        int16_t ts = self->find_char_slot_live_or_pending(candidate_id);
        if (os < 0 || ts < 0) return false;
        const CharacterSlot& tgt = self->st->characters[ts];
        if (!tgt.alive) return false;
        const CharacterSlot& own = self->st->characters[os];
        if (!own.is_active(SLOT_TARGETING)) return true;
        self->sync_slot_to_views(os);
        self->sync_slot_to_views(ts);
        self->bind_targeting_references(os);
        self->setup_selection_chain(os);
        return self->ws.selection_chains[os].validate(&self->ws.target_views[ts], ReferenceValidator::MODE_TAKE);
    };
    batch_b_ops.list_riders = [](void* ctx, int32_t carrier_id, int32_t* out_ids, int32_t max_out) noexcept -> int32_t {
        // Exact port of CharacterEntity.java:3462-3468 (live riders in ascending id order) @ c82e2d0f
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t cs = self->find_char_slot_live_or_pending(carrier_id);
        if (cs < 0 || max_out <= 0) return 0;
        const CharacterSlot& c = self->st->characters[cs];
        int32_t n = 0;
        for (int32_t i = 0; i < c.rider_count && n < max_out; ++i) {
            int32_t rid = c.rider_ids[i];
            if (self->find_char_slot_live(rid) >= 0) {
                out_ids[n++] = rid;
            }
        }
        return n;
    };
    proj_ops = ProjectileHostOps{};
    proj_ops.ctx = this;
    proj_ops.tables = eng.tables_;
    proj_ops.scaling_globals = eng.scaling_globals_;
    proj_ops.random = nullptr;
    proj_ops.tile_map = &eng.tile_map_;
    proj_ops.cell_grid = nullptr;
    proj_ops.combat_flag_bits = &eng.combat_flags_;
    proj_ops.deflection_index = &ws.deflection_index;
    proj_ops.validator_queries = val_queries;
    proj_ops.client_17 = true;

    proj_ops.get_entity_info_fn = [](void* ctx, int32_t eid, CombatEntityView* out_v, int32_t* out_uid, int32_t* out_plvl, int32_t* out_cid) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(eid);
        if (s < 0) return false;
        self->sync_slot_to_views(s);
        if (out_v) *out_v = self->ws.combat_views[s];
        if (out_uid) *out_uid = self->st->characters[s].unit_id;
        if (out_plvl) *out_plvl = self->st->characters[s].packed_level;
        if (out_cid) *out_cid = self->st->characters[s].cast_id;
        return true;
    };
    proj_ops.get_target_view_fn = [](void* ctx, int32_t eid) noexcept -> TargetView* {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(eid);
        return s >= 0 ? &self->ws.target_views[s] : nullptr;
    };
    proj_ops.get_hit_points_fn = [](void* ctx, int32_t eid) noexcept -> HitPoints* {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(eid);
        return (s >= 0 && self->st->characters[s].has_hit_points) ? &self->st->characters[s].hp : nullptr;
    };
    proj_ops.get_unit_speed_fn = [](void* ctx, int32_t eid) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(eid);
        return s >= 0 ? self->eng.tables_->units[static_cast<size_t>(self->st->characters[s].unit_id)].speed : 0;
    };
    proj_ops.get_rider_parent_fn = [](void* ctx, int32_t eid) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(eid);
        return s >= 0 ? self->st->characters[s].parent_id : INVALID_ENTITY_ID;
    };
    proj_ops.is_passed_by_area_collection_fn = [](void* ctx, int32_t eid) noexcept -> bool {
        // Exact port of WorldEntity.java:1463-1465 (passedByAreaCollection = passedBy(false) || untouchable(true))
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(eid);
        if (s < 0) return true;
        return self->character_hidden(s) || self->character_untouchable(s, true);
    };
    proj_ops.is_untouchable_fn = [](void* ctx, int32_t eid, bool inc_after) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(eid);
        return s >= 0 && self->character_untouchable(s, inc_after);
    };
    proj_ops.is_passed_by_hidden_fn = [](void* ctx, int32_t eid, bool affects_hidden) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(eid);
        return s >= 0 && !affects_hidden && self->character_hidden(s);
    };
    proj_ops.get_projectile_fn = [](void* ctx, int32_t pid) noexcept -> ProjectileState* {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_proj_slot_live_or_pending(pid);
        return s >= 0 ? &self->st->projectiles[s].state : nullptr;
    };
    proj_ops.alloc_projectile_fn = [](void* ctx, int32_t row_idx, int32_t side) noexcept -> ProjectileState* {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->alloc_projectile_slot();
        if (s < 0) return nullptr;
        self->st->projectiles[s].state.init(row_idx, side);
        return &self->st->projectiles[s].state;
    };
    proj_ops.get_group_fn = [](void* ctx, int32_t idx) noexcept -> ProjectileGroupState* {
        auto* self = static_cast<BattleStepContext*>(ctx);
        return (idx >= 0 && idx < BW_MAX_PROJ_GROUPS) ? &self->st->proj_groups[idx] : nullptr;
    };
    proj_ops.alloc_group_fn = [](void* ctx) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        for (int32_t i = 0; i < BW_MAX_PROJ_GROUPS; ++i) {
            if (!self->st->proj_groups[i].active) {
                self->st->proj_groups[i].init();
                return i;
            }
        }
        return -1;
    };
    proj_ops.get_chain_fn = [](void* ctx, int32_t idx) noexcept -> ProjectileChainState* {
        auto* self = static_cast<BattleStepContext*>(ctx);
        return (idx >= 0 && idx < BW_MAX_PROJ_CHAINS) ? &self->st->proj_chains[idx] : nullptr;
    };
    proj_ops.alloc_chain_fn = [](void* ctx, int32_t x, int32_t y, int32_t radius) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        for (int32_t i = 0; i < BW_MAX_PROJ_CHAINS; ++i) {
            if (!self->st->proj_chains[i].active) {
                self->st->proj_chains[i].init(x, y, radius);
                return i;
            }
        }
        return -1;
    };
    proj_ops.get_area_effect_fn = [](void* ctx, int32_t aid) noexcept -> AreaEffectState* {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_area_slot_live_or_pending(aid);
        return s >= 0 ? &self->st->areas[s].state : nullptr;
    };
    proj_ops.next_hit_id_fn = [](void* ctx) noexcept -> int32_t {
        return ++static_cast<BattleStepContext*>(ctx)->st->hit_counter;
    };
    proj_ops.next_projectile_group_id_fn = [](void* ctx) noexcept -> int32_t {
        return ++static_cast<BattleStepContext*>(ctx)->st->projectile_group_counter;
    };
    proj_ops.register_projectile_fn = [](void* ctx, ProjectileState& p, int32_t spawner_proj_id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ps = -1;
        for (int16_t i = 0; i < BW_MAX_PROJECTILES; ++i) {
            if (&self->st->projectiles[i].state == &p) { ps = i; break; }
        }
        if (ps >= 0) self->register_projectile_entity(ps, spawner_proj_id);
    };
    proj_ops.target_routing_in_flight_fn = [](void* ctx, ProjectileState& /*p*/, int32_t target_id) noexcept {
        // Exact port of BattleWorld.java:2495-2514 (targetRoutingInFlight):
        // clear pendingDamageAmount on the routing unit, sync views, and drop all live projectiles aimed at it.
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(target_id);
        if (s < 0) return;
        self->st->characters[s].pending_damage_amount = 0;
        self->ws.grid_views[s].pending_damage_amount = 0;
        self->ws.combat_views[s].pending_damage_amount = 0;
        self->ws.move_views[s].pending_damage_amount = 0;
        self->drop_projectiles_aimed_at(target_id);
    };
    proj_ops.add_pending_damage_fn = [](void* ctx, int32_t target_id, int32_t amount, int32_t dur_ms) noexcept {
        // Exact port of WorldEntity.java:1527-1535 (addPendingDamage)
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(target_id);
        if (s < 0) return;
        CharacterSlot& c = self->st->characters[s];
        c.pending_damage_amount = wrap_add(c.pending_damage_amount, amount);
        if (dur_ms >= 0) {
            int32_t rounded = wrap_mul(fixed::div(wrap_add(dur_ms, 49), 50), 50);
            int32_t mx = c.pending_damage_duration_ms > rounded ? c.pending_damage_duration_ms : rounded;
            c.pending_damage_duration_ms = mx < 1000 ? mx : 1000;
        }
        self->sync_slot_to_views(s);
    };
    proj_ops.hold_projectile_fn = [](void* ctx, int32_t launcher_id, int32_t proj_id, int32_t resume_ms, int32_t* out_step) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(launcher_id);
        if (s < 0) return;
        CharacterSlot& c = self->st->characters[s];
        c.held_projectile_id = proj_id;
        c.targeting.visit_suspended = true;
        c.targeting.resume_delay_ms = resume_ms;
        c.targeting.resume_delay_elapsed_ms = 0;
        if (out_step) *out_step = self->buff_hit_speed(c, TICK_MS);
    };
    proj_ops.pingpong_returned_fn = [](void* ctx, int32_t launcher_id, int32_t proj_id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(launcher_id);
        if (s < 0) return;
        CharacterSlot& c = self->st->characters[s];
        if (!c.is_active(SLOT_TARGETING)) { c.held_projectile_id = proj_id; return; }
        c.held_projectile_id = INVALID_ENTITY_ID;
        c.targeting.visit_suspended = false;
    };
    proj_ops.pingpong_deflected_fn = [](void* ctx, int32_t launcher_id, int32_t /*proj_id*/) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(launcher_id);
        if (s < 0) return;
        self->st->characters[s].held_projectile_id = INVALID_ENTITY_ID;
        self->st->characters[s].targeting.visit_suspended = false;
    };
    proj_ops.schedule_action_on_projectile_fn = [](void* ctx, int32_t proj_id, int32_t action_id, int32_t cause_id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (ActionHolder* ah = self->get_or_create_action_holder(proj_id)) {
            ah->schedule(self->action_env, action_id, ACTION_OWN_DELAY, false, cause_id);
        }
    };
    proj_ops.schedule_action_on_entity_fn = [](void* ctx, int32_t eid, int32_t action_id, int32_t cause_id, int32_t delay_override) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (ActionHolder* ah = self->get_or_create_action_holder(eid)) {
            ah->schedule(self->action_env, action_id, delay_override, false, cause_id);
        }
    };
    proj_ops.action_is_take_damage_fn = [](void* ctx, int32_t aid) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (aid < 0 || static_cast<size_t>(aid) >= self->eng.tables_->actions.size()) return false;
        return self->eng.tables_->actions[static_cast<size_t>(aid)].class_type == ACT_TAKE_DAMAGE;
    };
    proj_ops.listened_damage_fn = [](void* ctx, ProjectileState& p, int32_t damage, int32_t hit_id, bool crown_tower, int32_t target_id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ps = self->find_proj_slot_live_or_pending(p.id);
        if (ps < 0 || self->st->projectiles[ps].action_holder_idx < 0) return damage;
        return actions_batch_b_listened_damage(
            self->st->action_holders[self->st->projectiles[ps].action_holder_idx],
            self->action_env, damage, hit_id, crown_tower, target_id);
    };
    proj_ops.projectile_registered_notify_fn = [](void* ctx, int32_t source_id, bool source_is_proj, int32_t spawned_proj_id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (source_id == INVALID_ENTITY_ID) return;
        ActionHolder* src_ah = nullptr;
        if (source_is_proj) {
            int16_t sps = self->find_proj_slot_live_or_pending(source_id);
            if (sps >= 0 && self->st->projectiles[sps].action_holder_idx >= 0) {
                src_ah = &self->st->action_holders[self->st->projectiles[sps].action_holder_idx];
            }
        } else {
            int16_t scs = self->find_char_slot_live_or_pending(source_id);
            if (scs >= 0 && self->st->characters[scs].action_holder_idx >= 0) {
                src_ah = &self->st->action_holders[self->st->characters[scs].action_holder_idx];
            }
        }
        if (!src_ah) return;
        // Exact port of WorldEntity.java:934-978 & ProjectileEntity.java:1645: include listed runs even if finished
        bool has_gbb = false;
        for (int32_t i = 0; i < src_ah->running_count; ++i) {
            if (src_ah->running_at(self->st->action_storage, i).class_type == ACT_GIANT_BUFFER_BUFF) {
                has_gbb = true;
                break;
            }
        }
        if (!has_gbb) return;
        if (ActionHolder* pah = self->get_or_create_action_holder(spawned_proj_id)) {
            actions_batch_b_projectile_registered(*src_ah, *pah, self->action_env);
        }
    };
    proj_ops.hand_projectile_fn = [](void* ctx, int32_t launcher_id, int32_t proj_row_idx, int32_t target_id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ls = self->find_char_slot_live_or_pending(launcher_id);
        if (ls < 0 || self->st->characters[ls].action_holder_idx < 0) return proj_row_idx;
        return actions_batch_b_blowdart_select_projectile(
            self->st->action_holders[self->st->characters[ls].action_holder_idx],
            self->action_env, proj_row_idx, target_id);
    };
    proj_ops.launcher_picks_projectile_fn = [](void* ctx, int32_t launcher_id) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ls = self->find_char_slot_live_or_pending(launcher_id);
        if (ls < 0 || self->st->characters[ls].action_holder_idx < 0) return false;
        const ActionHolder& ah = self->st->action_holders[self->st->characters[ls].action_holder_idx];
        for (int32_t i = 0; i < ah.running_count; ++i) {
            const ActionInstance& r = ah.running_at(self->st->action_storage, i);
            if (!r.is_finished() && r.class_type == ACT_BLOWDART_GOBLIN_EVO_DART_SELECT) {
                return true;
            }
        }
        return false;
    };
    proj_ops.list_present_targets_fn = [](void* ctx, TargetView** out_buf, int32_t max_out) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int32_t n = std::min(self->ws.present_count, max_out);
        for (int32_t i = 0; i < n; ++i) out_buf[i] = self->ws.present_target_ptrs[i];
        return n;
    };
    proj_ops.list_live_deflectors_fn = [](void* ctx, AreaEffectState** out_buf, int32_t max_out) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int32_t n = 0;
        for (int32_t i = 0; i < self->st->holder.live_count && n < max_out; ++i) {
            if (self->st->holder.live[i].kind != KIND_AREA_EFFECT) continue;
            AreaEffectState& ae = self->st->areas[self->st->holder.live[i].slot].state;
            const AreaEffectRow& ar = self->eng.tables_->area_effects[static_cast<size_t>(ae.row_index)];
            if (ar.deflects_projectiles) out_buf[n++] = &ae;
        }
        return n;
    };
    proj_ops.list_live_crown_towers_fn = [](void* ctx, int32_t* out_ids, int32_t max_out) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int32_t n = 0;
        for (int32_t i = 0; i < self->st->holder.live_count && n < max_out; ++i) {
            if (self->st->holder.live[i].kind != KIND_CHARACTER) continue;
            const CharacterSlot& c = self->st->characters[self->st->holder.live[i].slot];
            if (c.crown_tower) out_ids[n++] = c.id;
        }
        return n;
    };
    proj_ops.spatial_query_body_fn = [](void* ctx, int32_t x, int32_t y, int32_t r, int32_t hh, int32_t* out_ids, int32_t max_out) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        SpatialResult* res = self->ws.spatial_index.query(SpatialQuery{x, y, r, hh, false, true, 0, -1});
        if (!res) return 0;
        int32_t n = std::min(res->count, max_out);
        for (int32_t i = 0; i < n; ++i) out_ids[i] = res->items[i]->id;
        self->ws.spatial_index.release(res);
        return n;
    };
    proj_ops.segment_query_fn = [](void* ctx, int32_t team, int32_t owner_unit_row_index, int32_t x0, int32_t y0, int32_t x1, int32_t y1, int32_t radius, int32_t filter_id, int32_t* out_ids, int32_t max_out) noexcept -> int32_t {
        // Exact port of BattleWorld.java:1807-1828 (segmentQuery for initialCollisionCheck)
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (filter_id == INVALID_ROW_INDEX) return -1;
        std::string_view owner_name{};
        if (owner_unit_row_index >= 0 && static_cast<size_t>(owner_unit_row_index) < self->eng.tables_->units.size()) {
            owner_name = self->eng.tables_->str(self->eng.tables_->units[static_cast<size_t>(owner_unit_row_index)].name);
        }
        SpatialResult* res = self->ws.spatial_index.segment_query(x0, y0, x1, y1, radius, [&](const GridEntity& ge) noexcept -> bool {
            if (!SegmentTests::within_segment(ge, x0, y0, x1, y1, radius)) {
                return false;
            }
            int16_t cs = self->find_char_slot_live_or_pending(ge.id);
            if (cs < 0) return false;
            return self->matches_filter_char(filter_id, cs, team, owner_name, false, INVALID_ENTITY_ID);
        });
        if (!res) return -1;
        int32_t n = std::min(res->count, max_out);
        for (int32_t i = 0; i < n; ++i) out_ids[i] = res->items[i]->id;
        self->ws.spatial_index.release(res);
        return n;
    };
    proj_ops.travelling_hit_fn = [](void* ctx, ProjectileState& p, int32_t target_id, int32_t from_x, int32_t from_y, int32_t hit_id) noexcept -> bool {
        // Exact port of HitQueue.java::travellingHit @ c82e2d0f
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ts = self->find_char_slot_live_or_pending(target_id);
        if (ts < 0) return false;
        const ProjectileRow& pr = self->eng.tables_->projectiles[static_cast<size_t>(p.row_index)];
        const CharacterSlot& tgt = self->st->characters[ts];
        const UnitRow& tu = self->eng.tables_->units[static_cast<size_t>(tgt.unit_id)];
        if (pr.only_enemies && (tgt.side & 1) == (p.side & 1)) return false;
        if (self->st->id_list_pool.contains(p.hit_ids_idx, target_id)) return false;
        ProjectileGroupState* grp = (p.group_pool_idx >= 0) ? &self->st->proj_groups[p.group_pool_idx] : nullptr;
        if (grp != nullptr && grp->dooms(self->st->id_list_pool, target_id)) return false;
        self->sync_slot_to_views(ts);
        if (!tgt.is_tower && move::ContactRule::collides_in_any_state(self->ws.move_views[ts]) == 0) {
            return false;
        }
        if (!tgt.is_tower && tgt.state == GridEntityState::DASHING && tu.dash_immune_to_damage_time_ms > 0) {
            return false;
        }
        bool tunnelling = (tgt.state == GridEntityState::SPAWN_PATHFIND);
        if (self->character_untouchable(ts, true) && !tunnelling) {
            self->st->id_list_pool.add_unique(p.hit_ids_idx, target_id);
            return false;
        }
        if (!pr.aoe_to_air && tgt.air) return false;
        if (!pr.aoe_to_ground && !tgt.air) return false;
        if (!pr.aoe_to_air && tgt.state == GridEntityState::JUMPING) return false;
        if (!pr.aoe_to_air && tgt.state == GridEntityState::DASHING && tu.jump_height >= 1) return false;
        if (!tgt.has_hit_points) return false;

        int32_t dmg = tgt.crown_tower
            ? p.undeflected_tower_damage(*self->eng.tables_, self->eng.scaling_globals_)
            : p.undeflected_damage(*self->eng.tables_, self->eng.scaling_globals_);
        int16_t pslot_hit = self->find_proj_slot_live_or_pending(p.id);
        if (pslot_hit >= 0 && self->st->projectiles[pslot_hit].action_holder_idx >= 0) {
            ActionHolder& pah = self->st->action_holders[self->st->projectiles[pslot_hit].action_holder_idx];
            dmg = actions_batch_b_listened_damage(pah, self->action_env, dmg, hit_id, tgt.crown_tower, target_id);
        }
        bool standing = (tgt.hp.hit_points >= 1);
        self->st->id_list_pool.add_unique(p.hit_ids_idx, target_id);
        if (!tgt.is_tower && tu.spawn_attach) {
            for (int32_t r = 0; r < tgt.rider_count; ++r) {
                self->st->id_list_pool.add_unique(p.hit_ids_idx, tgt.rider_ids[r]);
            }
        }
        // Queue travelling hit for HitQueue drain
        if (self->st->hit_queue.hit_count < BW_MAX_HIT_QUEUE) {
            QueuedHit& h = self->st->hit_queue.hits[self->st->hit_queue.hit_count++];
            h = QueuedHit{};
            h.kind = QueuedHitKind::PROJECTILE_TRAVELLING;
            h.projectile_id = p.id;
            h.target_id = target_id;
            h.amount = dmg;
            h.damage_id = hit_id;
            h.dir_x = wrap_sub(tgt.x, from_x);
            h.dir_y = wrap_sub(tgt.y, from_y);
        }
        if (grp != nullptr && self->st->characters[ts].has_hit_points) {
            // Exact port of HitQueue.java:1179-1208 (queuedKill): separate typed hits do NOT add to queued total!
            int32_t queued = 0;
            for (int32_t qi = self->st->hit_queue.queued_total_start[ts]; qi < self->st->hit_queue.hit_count; ++qi) {
                const QueuedHit& qh = self->st->hit_queue.hits[qi];
                if (qh.target_id != target_id) continue;
                switch (qh.kind) {
                    case QueuedHitKind::PROJECTILE_TRAVELLING:
                    case QueuedHitKind::DIRECT:
                    case QueuedHitKind::AREA_CHAR:
                    case QueuedHitKind::PROJECTILE:
                    case QueuedHitKind::KAMIKAZE_DRAIN:
                    case QueuedHitKind::CAPTURE_HIT:
                        queued = wrap_add(queued, qh.amount);
                        break;
                    case QueuedHitKind::BUFF_OVER_TIME:
                        if (qh.damage_type_id == INVALID_ROW_INDEX) {
                            queued = wrap_add(queued, qh.amount);
                        }
                        break;
                    default:
                        break;
                }
            }
            if (queued >= wrap_add(self->st->characters[ts].hp.hit_points, self->st->characters[ts].hp.shield)) {
                grp->doom(self->st->id_list_pool, target_id);
            }
        }
        if (pr.pushback >= 1 && !tgt.is_tower) {
            self->push_by_travelling_hit(ts, p.x, p.y, pr.pushback, pr.pushback_all != 0);
        }
        if (standing && pr.check_collisions) {
            self->from_callback([&] { ProjectileEntityOps::finish_on_collision(p, self->proj_ops); });
            return true;
        }
        return false;
    };
    proj_ops.deal_projectile_hit_fn = [](void* ctx, ProjectileState& p, int32_t target_id, int32_t dealt, int32_t hit_id, int32_t dx, int32_t dy) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        self->queue_projectile_hit(p.id, target_id, dealt, hit_id, dx, dy);
    };
    proj_ops.deal_projectile_area_damage_fn = [](void* ctx, ProjectileState& p, int32_t target_id, int32_t dealt, int32_t hit_id) noexcept -> DamageResult {
        auto* self = static_cast<BattleStepContext*>(ctx);
        self->queue_projectile_hit(p.id, target_id, dealt, hit_id, 0, 0);
        return DamageResult::nothing();
    };
    proj_ops.queue_deflected_hit_fn = [](void* ctx, ProjectileState& p, int32_t parent_id, int32_t dmg, int32_t hit_id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (self->st->hit_queue.hit_count >= BW_MAX_HIT_QUEUE) return;
        QueuedHit& q = self->st->hit_queue.hits[self->st->hit_queue.hit_count++];
        q = QueuedHit{};
        q.kind = QueuedHitKind::DEFLECTED;
        q.projectile_id = p.id;
        q.target_id = parent_id;
        q.amount = dmg;
        q.damage_id = hit_id;
    };
    proj_ops.push_by_area_fn = [](void* ctx, int32_t target_id, int32_t fx, int32_t fy, int32_t dist) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ts = self->find_char_slot_live_or_pending(target_id);
        return ts >= 0 && self->push_by_area(ts, fx, fy, dist, true);
    };
    proj_ops.apply_buff_fn = [](void* ctx, int32_t target_id, int32_t buff_id, int32_t time_ms, int32_t packed_lvl, int32_t src_id, int32_t src_side, int32_t parent_id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ts = self->find_char_slot_live_or_pending(target_id);
        if (ts >= 0) self->apply_buff(ts, buff_id, time_ms, packed_lvl, src_id, src_side, parent_id);
    };
    proj_ops.impact_spawn_characters_fn = [](void* ctx, ProjectileState& p, int32_t px, int32_t py) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        const ProjectileRow& pr = self->eng.tables_->projectiles[static_cast<size_t>(p.row_index)];
        int32_t uid = (p.deflections >= 1 && pr.deflected_character_spawn_unit_id != INVALID_ROW_INDEX)
            ? pr.deflected_character_spawn_unit_id : pr.spawn_character_unit_id;
        if (uid == INVALID_ROW_INDEX || pr.spawn_character_count <= 0) return;
        const UnitRow& cu = self->eng.tables_->units[static_cast<size_t>(uid)];
        const RarityTable& crt = self->eng.rarity_table(cu.rarity_id);
        int32_t lvl = PackedLevel::level(PackedLevel::pack(p.packed_level, crt));
        int32_t count = pr.spawn_character_count;
        int32_t lane = LaneAssignment::lane(self->eng.tile_map_, px, py, -1, 0);
        for (int32_t i = 0; i < count; ++i) {
            Vec2i off = Formation::offset(
                i, count, count == 1 ? 0 : cu.collision_radius, 0,
                (p.side & 1) == 0 ? 1 : 0, lane, cu.spawn_angle_shift, 0,
                true, LANE_BASED_DEPLOY_SEQUENCE);
            int32_t cx = arena_inset(wrap_add(px, off.x), self->eng.tile_map_.width);
            int32_t cy = arena_inset(wrap_add(py, off.y), self->eng.tile_map_.height);
            int32_t child_lane = LaneAssignment::lane(self->eng.tile_map_, cx, cy, px, 0);
            int16_t cs = self->create_character(uid, p.side, cx, cy, lvl, child_lane, -1, true);
            if (cs < 0) continue;
            CharacterSlot& ch = self->st->characters[cs];
            if (pr.spawn_const_priority) {
                int32_t d = wrap_mul(i, 20);
                ch.squared_distance_reduction = wrap_mul(d, d);
            }
            if (pr.spawn_character_deploy_time_ms >= 1) {
                if (ch.state != GridEntityState::CLONE_SETUP) {
                    self->set_entity_state(cs, GridEntityState::DEPLOYING);
                }
                ch.deploy_countdown = pr.spawn_character_deploy_time_ms;
            }
            if (p.is_clone) {
                ch.is_clone = true;
                if (ch.has_hit_points) {
                    ch.hp.hit_points = 1;
                    ch.hp.maximum = 1;
                }
            }
            ch.deploy_index = p.deploy_index;
            ch.cast_id = p.cast_id;
            ch.start_on_admission = true;
            self->holder_add_registered(KIND_CHARACTER, cs);
            if (wrap_add(ch.z, ch.height_offset) == 0) {
                int32_t packed = Relocation::relocate(self->st->grid, ch.x, ch.y, -1);
                ch.x = Relocation::unpack_x(packed);
                ch.y = Relocation::unpack_y(packed);
                self->sync_slot_to_views(cs);
            }
        }
    };
    proj_ops.impact_spawn_area_effect_fn = [](void* ctx, ProjectileState& p, int32_t px, int32_t py) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        const ProjectileRow& pr = self->eng.tables_->projectiles[static_cast<size_t>(p.row_index)];
        if (pr.spawn_area_effect_id == INVALID_ROW_INDEX) return;
        const AreaEffectRow& ar = self->eng.tables_->area_effects[static_cast<size_t>(pr.spawn_area_effect_id)];
        int32_t ix = arena_inset(px, self->eng.tile_map_.width);
        int32_t iy = arena_inset(py, self->eng.tile_map_.height);
        int32_t follow_id = (ar.follows_target != 0) ? p.target_id : INVALID_ENTITY_ID;
        self->create_area_effect(pr.spawn_area_effect_id, ix, iy, p.side, p.packed_level, INVALID_ENTITY_ID, follow_id, p.cast_id);
    };
    proj_ops.override_projectile_buff_fn = [](void* ctx, int32_t launcher_id) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(launcher_id);
        return s >= 0 ? self->buff_override_projectile(self->st->characters[s]) : INVALID_ROW_INDEX;
    };
    proj_ops.on_projectile_launched_by_unit_fn = [](void* ctx, int32_t launcher_id, int32_t hx, int32_t hy) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(launcher_id);
        if (s >= 0) self->recoil_unit(s, hx, hy);
    };
    // Fisherman hook callbacks (BattleWorld.java:700-848 @ c82e2d0f)
    proj_ops.hook_owner_lost_fn = [](void* ctx, const ProjectileState& p) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (p.owner_id == INVALID_ENTITY_ID) return true;
        int16_t os = self->find_char_slot_live(p.owner_id);
        return os < 0 || !self->st->characters[os].is_active(SLOT_TARGETING);
    };
    proj_ops.hook_target_lost_fn = [](void* ctx, const ProjectileState& p) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (p.target_id == INVALID_ENTITY_ID) return true;
        int16_t ts = self->find_char_slot_live(p.target_id);
        return ts < 0 || !self->st->characters[ts].alive;
    };
    proj_ops.hook_target_held_fn = [](void* ctx, const ProjectileState& p) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (!self->st->locks_created || p.owner_id == INVALID_ENTITY_ID || p.target_id == INVALID_ENTITY_ID) return false;
        return self->st->locks.held_by_other(p.owner_id, p.target_id, 0);
    };
    proj_ops.hook_kept_off_fn = [](void* ctx, const ProjectileState& p) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (p.target_id == INVALID_ENTITY_ID) return false;
        int16_t ts = self->find_char_slot_live_or_pending(p.target_id);
        if (ts < 0 || self->st->characters[ts].is_tower) return false;
        return (self->st->characters[ts].flags & self->eng.entity_flags_.dashing) != 0
            && self->character_untouchable(ts, true);
    };
    proj_ops.hook_ended_fn = [](void* ctx, ProjectileState& p) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (p.owner_id == INVALID_ENTITY_ID) return;
        int16_t os = self->find_char_slot_live_or_pending(p.owner_id);
        if (os >= 0 && !self->st->characters[os].is_tower
            && self->st->characters[os].state == GridEntityState::COMPONENTS_DISABLED) {
            self->resume_character(os);
        }
    };
    proj_ops.hook_let_go_held_target_fn = [](void* ctx, ProjectileState& p) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (p.target_id == INVALID_ENTITY_ID) return;
        int16_t ts = self->find_char_slot_live_or_pending(p.target_id);
        if (ts >= 0 && !self->st->characters[ts].is_tower) {
            self->st->characters[ts].follow_target_id = INVALID_ENTITY_ID;
        }
    };
    proj_ops.hook_request_state_fn = [](void* ctx, ProjectileState& /*p*/, int32_t entity_id, int32_t state) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(entity_id);
        if (s >= 0 && !self->st->characters[s].is_tower) {
            self->set_entity_state(s, state);
        }
    };
    proj_ops.hook_follow_fn = [](void* ctx, int32_t follower_id, int32_t proj_id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(follower_id);
        if (s >= 0 && !self->st->characters[s].is_tower) {
            self->st->characters[s].follow_target_id = proj_id;
        }
    };
    proj_ops.hook_put_down_fn = [](void* ctx, ProjectileState& /*p*/, int32_t target_id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ts = self->find_char_slot_live_or_pending(target_id);
        if (ts < 0) return;
        CharacterSlot& tc = self->st->characters[ts];
        if (tc.is_tower || !tc.movement_component) return;
        const UnitRow& tu = self->eng.tables_->units[static_cast<size_t>(tc.unit_id)];
        bool in_air = (tc.state == GridEntityState::JUMPING)
            || (tc.state == GridEntityState::DASHING && tu.jump_height >= 1);
        if (in_air) {
            tc.z = 0;
            self->set_entity_state(ts, GridEntityState::STANDING);
            self->reset_route(ts);
            self->sync_slot_to_views(ts);
        }
    };
    proj_ops.hook_drag_to_fn = [](void* ctx, int32_t owner_id, int32_t nx, int32_t ny) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t os = self->find_char_slot_live_or_pending(owner_id);
        if (os >= 0) {
            CharacterSlot& oc = self->st->characters[os];
            oc.x = nx;
            oc.y = ny;
            oc.z = 0;
            self->sync_slot_to_views(os);
        }
    };

    // 5. AreaEffectHostOps
    area_ops = AreaEffectHostOps{};
    area_ops.ctx = this;
    area_ops.tables = eng.tables_;
    area_ops.scaling_globals = eng.scaling_globals_;
    area_ops.random = nullptr;
    area_ops.tile_map = &eng.tile_map_;
    area_ops.combat_flag_bits = &eng.combat_flags_;
    area_ops.projectile_ops = &proj_ops;

    area_ops.get_follow_pos_fn = [](void* ctx, int32_t fid, int32_t* ox, int32_t* oy) noexcept -> bool {
        int32_t x = 0, y = 0;
        if (!static_cast<BattleStepContext*>(ctx)->get_entity_xy(fid, x, y)) return false;
        *ox = x; *oy = y;
        return true;
    };
    area_ops.list_present_targets_fn = proj_ops.list_present_targets_fn;
    area_ops.list_live_entities_fn = [](void* ctx, int32_t* out_ids, int32_t max_out) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int32_t n = 0;
        for (int32_t i = 0; i < self->st->holder.live_count && n < max_out; ++i) {
            if (self->st->holder.live[i].kind == KIND_CHARACTER) out_ids[n++] = self->st->holder.live[i].id;
        }
        return n;
    };
    area_ops.shape_query_circle_fn = [](void* ctx, const AreaEffectState& ae, int32_t r, int32_t filter_id, int32_t* out_ids, int32_t max_out) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        SpatialResult* res = self->ws.spatial_index.query(SpatialQuery{ae.x, ae.y, r, 0, false, true, 0, -1});
        if (!res) return 0;
        std::string_view aname = self->eng.tables_->str(self->eng.tables_->area_effects[static_cast<size_t>(ae.row_index)].name);
        int32_t n = 0;
        for (int32_t i = 0; i < res->count && n < max_out; ++i) {
            int16_t s = static_cast<int16_t>(res->items[i] - self->ws.grid_views);
            if (self->matches_filter_char(filter_id, s, ae.side & 1, aname, false, ae.id)) {
                out_ids[n++] = self->st->characters[s].id;
            }
        }
        self->ws.spatial_index.release(res);
        return n;
    };
    area_ops.shape_query_rect_fn = [](void* ctx, const AreaEffectState& ae, int32_t cx, int32_t cy, int32_t hw, int32_t hh, int32_t filter_id, int32_t* out_ids, int32_t max_out) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        SpatialResult res{};
        std::string_view aname = self->eng.tables_->str(self->eng.tables_->area_effects[static_cast<size_t>(ae.row_index)].name);
        self->ws.spatial_index.box_query(cx, cy, hw, hh, [&](const GridEntity& ge) noexcept -> bool {
            int16_t s = static_cast<int16_t>(&ge - self->ws.grid_views);
            return self->matches_filter_char(filter_id, s, ae.side & 1, aname, false, ae.id);
        }, res);
        int32_t n = std::min(res.count, max_out);
        for (int32_t i = 0; i < n; ++i) out_ids[i] = res.items[i]->id;
        return n;
    };
    area_ops.index_query_characters_circle_fn = [](void* ctx, int32_t x, int32_t y, int32_t r, int32_t* out_ids, int32_t max_out) noexcept -> int32_t {
        auto* self = static_cast<BattleStepContext*>(ctx);
        SpatialResult* res = self->ws.spatial_index.query(SpatialQuery{x, y, r, 0, false, false, 0, -1});
        if (!res) return 0;
        int32_t n = std::min(res->count, max_out);
        for (int32_t i = 0; i < n; ++i) out_ids[i] = res->items[i]->id;
        self->ws.spatial_index.release(res);
        return n;
    };
    area_ops.get_target_view_fn = proj_ops.get_target_view_fn;
    area_ops.get_hit_points_fn = proj_ops.get_hit_points_fn;
    area_ops.get_unit_info_fn = [](void* ctx, int32_t eid, int32_t* uid, bool* is_clone, bool* mov_on, bool* air, bool* hover) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(eid);
        if (s < 0) return false;
        const CharacterSlot& c = self->st->characters[s];
        const UnitRow& u = self->eng.tables_->units[static_cast<size_t>(c.unit_id)];
        if (uid) *uid = c.unit_id;
        if (is_clone) *is_clone = c.is_clone;
        if (mov_on) *mov_on = c.movement_component && c.is_active(SLOT_MOVEMENT);
        if (air) *air = c.air;
        if (hover) *hover = (u.hovering != 0) && ((c.flags & (self->eng.entity_flags_.force_is_air | self->eng.entity_flags_.force_is_ground)) == 0);
        return true;
    };
    area_ops.get_movement_state_fn = [](void* ctx, int32_t eid) noexcept -> move::MovementState* {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(eid);
        return (s >= 0 && self->st->characters[s].movement_component) ? &self->st->characters[s].movement : nullptr;
    };
    area_ops.is_hidden_fn = [](void* ctx, int32_t eid) noexcept -> bool {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(eid);
        return s >= 0 && self->character_hidden(s);
    };
    area_ops.is_passed_by_fn = proj_ops.is_passed_by_hidden_fn;
    area_ops.is_untouchable_fn = proj_ops.is_untouchable_fn;
    area_ops.pushed_by_area_filter_fn = [](void* ctx, int32_t eid, int32_t fx, int32_t fy, int32_t pb, bool all, bool rel, bool cont) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(eid);
        if (s < 0 || self->st->characters[s].is_tower || !self->st->characters[s].movement_component || !self->st->characters[s].is_active(SLOT_MOVEMENT)) return;
        self->sync_slot_to_views(s);
        AcceptsSlotCtx pctx{self, s};
        move::PushbackQueries pq = self->make_pushback_queries(pctx);
        move::PushbackRequest::request(self->st->characters[s].movement, self->ws.move_views[s], pq, fx, fy, pb, all, false, rel, cont, false);
        self->pull_from_move(s);
        if (self->eng.cov != nullptr) {
            if (pb < 0) ++self->eng.cov->pull_applied;
            else if (pb > 0) ++self->eng.cov->knockback_applied;
        }
    };
    area_ops.pushed_by_area_damage_fn = proj_ops.push_by_area_fn;
    area_ops.pushed_by_circle_shape_fn = [](void* ctx, int32_t eid, int32_t fx, int32_t fy, int32_t pb) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t s = self->find_char_slot_live_or_pending(eid);
        if (s >= 0) self->push_by_area(s, fx, fy, pb, false);
    };
    area_ops.deal_area_effect_damage_fn = [](void* ctx, AreaEffectState& ae, int32_t target_id, int32_t amount) noexcept -> DamageResult {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ts = self->find_char_slot_live_or_pending(target_id);
        if (ts < 0) return DamageResult::nothing();
        const AreaEffectRow& ar = self->eng.tables_->area_effects[static_cast<size_t>(ae.row_index)];
        return self->deal_immediate_damage(ts, INVALID_ENTITY_ID, ae.id, amount, 0, 0, 0, ar.affects_hidden != 0, false, false);
    };
    area_ops.queue_area_typed_damage_fn = [](void* ctx, AreaEffectState& ae, int32_t target_id, int32_t dt_id) noexcept {
        // Exact port of HitQueue.java:1448-1463 (queueAreaDamage): on Client 17 settle at queue via ACTION_DAMAGE!
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (self->st->hit_queue.hit_count >= BW_MAX_HIT_QUEUE) return;
        if (self->st->settle_typed_damage_at_queue) {
            int16_t ts = self->find_char_slot_live_or_pending(target_id);
            if (ts < 0 || !self->st->characters[ts].has_hit_points) return;
            // Exact port of HitQueue.java:1405-1407 & 1448-1463: gate on acceptsTypedDamage(false) at queue time!
            if (!self->accepts_typed_damage(ts, false)) return;
            int32_t amt = self->settle_action_damage_amount(dt_id, ae.id, ts, 0);
            const CharacterSlot& tgt = self->st->characters[ts];
            QueuedHit& q = self->st->hit_queue.hits[self->st->hit_queue.hit_count++];
            q = QueuedHit{};
            q.kind = QueuedHitKind::ACTION_DAMAGE;
            q.source_id = ae.id;
            q.cause_id = ae.id;
            q.target_id = target_id;
            q.damage_type_id = dt_id;
            q.amount = amt;
            q.dir_x = wrap_sub(tgt.x, ae.x);
            q.dir_y = wrap_sub(tgt.y, ae.y);
            q.passes_hidden = false;
            q.reflected = false;
            return;
        }
        QueuedHit& q = self->st->hit_queue.hits[self->st->hit_queue.hit_count++];
        q = QueuedHit{};
        q.kind = QueuedHitKind::AREA_TYPED;
        q.source_id = ae.id;
        q.cause_id = ae.id;
        q.target_id = target_id;
        q.damage_type_id = dt_id;
    };
    area_ops.queue_circle_shape_typed_hit_fn = [](void* ctx, AreaEffectState& ae, int32_t target_id, int32_t dt_id, int32_t amt) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (self->st->hit_queue.hit_count >= BW_MAX_HIT_QUEUE) return;
        QueuedHit& q = self->st->hit_queue.hits[self->st->hit_queue.hit_count++];
        q = QueuedHit{};
        q.kind = QueuedHitKind::CIRCLE_SHAPE_TYPED;
        q.source_id = ae.id;
        q.cause_id = ae.id;
        q.target_id = target_id;
        q.damage_type_id = dt_id;
        q.amount = amt;
    };
    area_ops.apply_buff_fn = proj_ops.apply_buff_fn;
    area_ops.schedule_action_on_area_fn = [](void* ctx, AreaEffectState& ae, int32_t aid, int32_t cause_id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (ActionHolder* ah = self->get_or_create_action_holder(ae.id)) {
            ah->schedule(self->action_env, aid, ACTION_OWN_DELAY, false, cause_id);
        }
    };
    area_ops.schedule_action_on_entity_fn = [](void* ctx, int32_t eid, int32_t aid, int32_t cause_id) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        if (ActionHolder* ah = self->get_or_create_action_holder(eid)) {
            ah->schedule(self->action_env, aid, ACTION_OWN_DELAY, false, cause_id);
        }
    };
    area_ops.create_chained_area_effect_fn = [](void* ctx, AreaEffectState& parent, int32_t row_id, int32_t x, int32_t y, int32_t side, int32_t lvl) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t as = self->create_area_effect(row_id, x, y, side, lvl, parent.parent_id, INVALID_ENTITY_ID, parent.cast_id);
        if (as >= 0) self->st->areas[as].state.chained = true;
    };
    area_ops.area_spawn_unit_fn = [](void* ctx, AreaEffectState& ae, int32_t angle, int32_t radius) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        const AreaEffectRow& ar = self->eng.tables_->area_effects[static_cast<size_t>(ae.row_index)];
        if (ar.spawn_character_unit_id == INVALID_ROW_INDEX) return;
        const UnitRow& cu = self->eng.tables_->units[static_cast<size_t>(ar.spawn_character_unit_id)];
        int32_t col = cu.collision_radius;
        int32_t dist = ar.spawn_min_radius + self->st->rng.next(radius - col - ar.spawn_min_radius);
        auto try_pt = [&](int32_t ang, int32_t d, int32_t& ox, int32_t& oy) noexcept -> bool {
            int32_t px = wrap_add(ae.x, fixed::div(wrap_mul(fixed::sine1024(ang), d), 1024));
            int32_t py = wrap_add(ae.y, fixed::div(wrap_mul(fixed::sine1024(wrap_add(ang, 90)), d), 1024));
            int32_t packed = Relocation::relocate(self->st->grid, px, py, -1);
            ox = Relocation::unpack_x(packed);
            oy = Relocation::unpack_y(packed);
            if ((CellTests::cell_blocked(self->st->grid, ox, oy) & 1) != 0) return true;
            for (int32_t i = 0; i < self->st->holder.live_count; ++i) {
                if (self->st->holder.live[i].kind != KIND_CHARACTER) continue;
                const CharacterSlot& b = self->st->characters[self->st->holder.live[i].slot];
                if (!b.building) continue;
                int32_t dx = wrap_sub(ox, b.x), dy = wrap_sub(oy, b.y);
                int32_t sq = wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy));
                int32_t reach = wrap_add(b.collision_radius, col);
                if (sq != INT32_MAX_VAL && static_cast<uint32_t>(sq) < static_cast<uint32_t>(wrap_mul(reach, reach))) return true;
            }
            return false;
        };
        int32_t ox = ae.x, oy = ae.y;
        bool blocked = try_pt(angle, dist, ox, oy);
        for (int32_t retry = 0; blocked && retry < 5; ++retry) {
            angle = self->st->rng.next(360);
            dist = self->st->rng.next(radius);
            blocked = try_pt(angle, dist, ox, oy);
        }
        const RarityTable& crt = self->eng.rarity_table(cu.rarity_id);
        int32_t lvl = PackedLevel::level(PackedLevel::pack(ae.packed_level, crt));
        int16_t cs = self->create_character(
            ar.spawn_character_unit_id, ae.side,
            arena_inset(ox, self->eng.tile_map_.width),
            arena_inset(oy, self->eng.tile_map_.height), lvl, -1, -1, true);
        if (cs >= 0) {
            CharacterSlot& ch = self->st->characters[cs];
            if (ar.spawn_time_ms >= 1) {
                if (ch.state != GridEntityState::CLONE_SETUP) {
                    self->set_entity_state(cs, GridEntityState::DEPLOYING);
                }
                ch.deploy_countdown = ar.spawn_time_ms;
            }
            // CharacterSpawns.java:1427-1428: addRegistered BEFORE markClone so registrationVisit runs collision!
            self->holder_add_registered(KIND_CHARACTER, cs);
            if (ar.spawn_clones) {
                ch.is_clone = true;
                if (ch.has_hit_points) {
                    ch.hp.hit_points = 1;
                    ch.hp.maximum = 1;
                }
                self->sync_slot_to_views(cs);
            }
        }
    };
    area_ops.launch_area_projectile_fn = [](void* ctx, AreaEffectState& ae, int32_t proj_row_id, int32_t target_id, int32_t sx, int32_t sy, int32_t sz) noexcept {
        auto* self = static_cast<BattleStepContext*>(ctx);
        int16_t ps = self->alloc_projectile_slot();
        if (ps < 0) return;
        ProjectileState& p = self->st->projectiles[ps].state;
        p.init(proj_row_id, ae.side);
        int32_t hx = sx, hy = sy;
        self->get_entity_xy(target_id, hx, hy);
        self->from_callback([&] { ProjectileEntityOps::launch_from_area(p, self->proj_ops, ae, target_id, sx, sy, sz, hx, hy); });
        self->register_projectile_entity(ps, INVALID_ENTITY_ID);
    };
}

// ============================================================================
// BattleEngine Initialization, Stepping & Snapshot Extraction APIs
// ============================================================================
BattleEngine::BattleEngine(const GameTables& tables)
    : BattleEngine(tables, CompiledBattleTables::build(tables)) {}

BattleEngine::BattleEngine(
    const GameTables& tables,
    std::shared_ptr<const CompiledBattleTables> compiled)
    : tables_(&tables),
      compiled_(std::move(compiled)),
      tile_map_(compiled_->tile_map),
      cell_map_view_(compiled_->cell_map_view),
      entity_flags_(compiled_->entity_flags),
      combat_flags_(compiled_->combat_flags),
      move_flags_(compiled_->move_flags),
      cell_costs_(compiled_->cell_costs),
      move_globals_(compiled_->move_globals),
      scaling_globals_(compiled_->scaling_globals),
      rarity_tables_(compiled_->rarity_tables),
      targeting_configs_(compiled_->targeting_configs),
      movement_configs_(compiled_->movement_configs),
      speed_configs_(compiled_->speed_configs),
      state_visit_configs_(compiled_->state_visit_configs),
      deploy_cards_(compiled_->deploy_cards),
      match_cards_(compiled_->match_cards),
      compiled_filters_(compiled_->compiled_filters),
      compiled_expressions_(compiled_->compiled_expressions),
      expr_valid_(compiled_->expr_valid),
      variable_start_values_(compiled_->variable_start_values),
      champion_ability_action_id_(compiled_->champion_ability_action_id),
      knight_unit_id_(compiled_->knight_unit_id) {
    ws_.spatial_index.init(tile_map_.width, tile_map_.height);
    step_ctx_ = std::make_unique<BattleStepContext>(*this);
}

BattleEngine::~BattleEngine() = default;

BattleStepContext& BattleEngine::bind_ctx(BattleState& state) const noexcept {
    step_ctx_->bind(state);
    return *step_ctx_;
}

int16_t BattleEngine::create_tower(
    BattleState& state, int32_t unit_id, int32_t side,
    int32_t x, int32_t y, int32_t level) const {
    BattleStepContext& ctx = bind_ctx(state);
    int16_t slot = ctx.alloc_character_slot();
    if (slot < 0) return -1;
    CharacterSlot& c = state.characters[slot];
    const UnitRow& u = tables_->units[static_cast<size_t>(unit_id)];
    const RarityTable& rt = rarity_tables_[static_cast<size_t>(u.rarity_id)];

    c.is_tower = true;
    c.crown_tower = true;
    c.building = true;
    c.occludes = true;
    c.occluder = false;
    c.air = false;
    c.movement_component = false;
    c.movement_active = false;
    c.alive = true;
    c.unit_id = unit_id;
    c.side = side;
    c.lane = LaneAssignment::lane(tile_map_, x, y, -1, 0);
    c.x = x;
    c.y = y;
    c.z = 0;
    c.prev_x = x;
    c.prev_y = y;
    c.prev_z = 0;
    c.dir_x = 0;
    c.dir_y = (side == SIDE_BOTTOM) ? FACING_LENGTH : -FACING_LENGTH;
    c.state = GridEntityState::STANDING;
    c.collision_radius = u.collision_radius;
    c.mass = u.mass;
    c.king_candidate = u.king ? 1 : 0;
    c.targetable = 1;

    c.packed_level = u.king ? PackedLevel::king(level, rt) : PackedLevel::from_level(level, rt);
    c.damage = unit_damage_at(*tables_, scaling_globals_, u, c.packed_level);

    int32_t max_hp = LevelScaling::hitpoints(
        scaling_globals_, u.hitpoints, c.packed_level, &rt, u.king != 0, u.summoner_tower != 0);
    c.has_hit_points = (max_hp > 0);
    if (c.has_hit_points) {
        c.hp = HitPoints::create(max_hp);
        int32_t sh = unit_shield_at(*tables_, scaling_globals_, u, c.packed_level);
        c.hp.shield = sh;
        c.hp.shield_maximum = sh;
    }

    c.targeting = TargetingState{};
    c.targeting.alive_check_bypass = true;
    c.targeting.load_timer_ms = u.load_first_hit ? u.load_time_ms : 0;
    c.set_active(SLOT_TARGETING, true);
    if (c.has_hit_points) c.set_active(SLOT_HIT_POINTS, true);
    c.set_active(SLOT_BUFFS, true);

    int32_t tid = ctx.holder_add(KIND_CHARACTER, slot);
    if (u.king) {
        state.king_slot[side & 1] = slot;
    }
    if (u.on_starting_action_id != INVALID_ROW_INDEX) {
        if (ActionHolder* ah = ctx.get_or_create_action_holder(tid)) {
            ah->schedule(ctx.action_env, u.on_starting_action_id, ACTION_OWN_DELAY, false, tid);
        }
    }
    return slot;
}

void BattleEngine::setup_towers(
    BattleState& state,
    int32_t sg_id0, int32_t king_lvl0, int32_t tower_lvl0,
    int32_t sg_id1, int32_t king_lvl1, int32_t tower_lvl1) const {
    const int32_t sg_ids[2] = {sg_id0, sg_id1};
    const int32_t k_lvls[2] = {king_lvl0, king_lvl1};
    const int32_t t_lvls[2] = {tower_lvl0, tower_lvl1};
    const int32_t height_cells = tile_map_.height;

    for (int32_t side = 0; side < 2; ++side) {
        const SpawnGroupRow& sg = tables_->spawn_groups[static_cast<size_t>(sg_ids[side])];
        for (int32_t i = 0; i < sg.objects.count; ++i) {
            const SpawnGroupObject& sgo = tables_->spawn_group_objects[static_cast<size_t>(sg.objects.offset + i)];
            const UnitRow& u = tables_->units[static_cast<size_t>(sgo.unit_id)];
            int32_t x = sgo.x * TileMap::CELL_UNITS;
            int32_t row_cell = (side == 1) ? (height_cells - sgo.y) : sgo.y;
            int32_t y = row_cell * TileMap::CELL_UNITS;
            int32_t lvl = u.king ? k_lvls[side] : t_lvls[side];
            create_tower(state, sgo.unit_id, side, x, y, lvl);
        }
        // Support card SummonerAction (e.g. Royal Chef)
        std::string_view sg_name = tables_->str(sg.name);
        for (const SupportCardRow& sc : tables_->support_cards) {
            if (sc.spawn_group_id == sg_ids[side] && sc.summoner_action_id != INVALID_ROW_INDEX) {
                int16_t ks = state.king_slot[side];
                if (ks >= 0) {
                    BattleStepContext& ctx = bind_ctx(state);
                    if (ActionHolder* ah = ctx.get_or_create_action_holder(state.characters[ks].id)) {
                        ah->schedule(ctx.action_env, sc.summoner_action_id, ACTION_OWN_DELAY, false, state.characters[ks].id);
                    }
                }
                break;
            }
        }
        (void)sg_name;
    }

    // Admit towers immediately so tick-0 live list contains all 6 towers in ascending id order!
    BattleStepContext& ctx = bind_ctx(state);
    ctx.holder_cleanup();
}

void BattleEngine::init_from_scenario_script(BattleState& state, const ScenarioScript& script) const {
    state = BattleState{};
    state.rng = BattleRandom(script.seed);
    state.grid.init(tile_map_);
    state.has_match = true;
    state.client_17 = true;
    state.settle_typed_damage_at_queue = true;

    // Default spawn group: PrincessTower support card (index 0 or "Towers" / "KingPrincessTowers")
    int32_t default_sg = INVALID_ROW_INDEX;
    for (const SupportCardRow& sc : tables_->support_cards) {
        if (tables_->str(sc.name) == "PrincessTower" || tables_->str(sc.name) == "TowerPrincess") {
            default_sg = sc.spawn_group_id;
            break;
        }
    }
    if (default_sg == INVALID_ROW_INDEX) {
        default_sg = tables_->find_spawn_group_by_name("KingPrincessTowers");
    }
    if (default_sg == INVALID_ROW_INDEX && !tables_->support_cards.empty()) {
        default_sg = tables_->support_cards[0].spawn_group_id;
    }

    setup_towers(
        state,
        default_sg, script.blue_king_level, script.blue_princess_level,
        default_sg, script.red_king_level, script.red_princess_level);

    // Build MatchCards for both decks
    MatchCard deck_cards[2][MAX_DECK_SIZE]{};
    int32_t slot_flags[2][MAX_DECK_SIZE]{};
    for (int32_t i = 0; i < PARITY_DECK_SIZE; ++i) {
        int32_t b_cid = tables_->find_card_by_name(script.blue_deck[i]);
        int32_t r_cid = tables_->find_card_by_name(script.red_deck[i]);
        if (b_cid == INVALID_ROW_INDEX || r_cid == INVALID_ROW_INDEX) {
            throw std::invalid_argument("Unknown card in ScenarioScript deck");
        }
        deck_cards[0][i] = match_cards_[static_cast<size_t>(b_cid)];
        deck_cards[1][i] = match_cards_[static_cast<size_t>(r_cid)];
    }

    // Build LadderMatchConfig
    int32_t gm_id = tables_->find_game_mode_by_name("Ladder");
    const GameModeRow& gm = tables_->game_modes[static_cast<size_t>(gm_id)];
    LadderMatchConfig lcfg{};
    lcfg.timeline = build_battle_timeline(*tables_, gm.battle_timeline_id);
    lcfg.max_mana = tables_->global_config.max_mana;
    lcfg.mirror_level_offset = tables_->global_config.mirror_level_offset;
    lcfg.mirror_evo_level_offset = tables_->global_config.mirror_evo_level_offset;
    lcfg.start_cooldown_ticks = gm.battle_start_cooldown_ms / TICK_MS;
    lcfg.end_delay_ms = tables_->global_config.end_screen_delay_ms > 0
        ? tables_->global_config.end_screen_delay_ms : 4000;
    lcfg.arena_length = ARENA_H;

    state.match.init(
        lcfg,
        deck_cards[0], PARITY_DECK_SIZE, slot_flags[0], script.blue_player_word,
        deck_cards[1], PARITY_DECK_SIZE, slot_flags[1], script.red_player_word,
        state.rng);

    // Make champion slots on both kings & run deck pass
    BattleStepContext& ctx = bind_ctx(state);
    for (int32_t side = 0; side < 2; ++side) {
        int16_t ks = state.king_slot[side];
        if (ks >= 0 && champion_ability_action_id_[0] != INVALID_ROW_INDEX) {
            if (ActionHolder* ah = ctx.get_or_create_action_holder(state.characters[ks].id)) {
                for (int32_t n = 0; n < 2; ++n) {
                    ah->start(ctx.action_env, champion_ability_action_id_[0], state.characters[ks].id);
                }
            }
        }
    }

    // Queue all script commands
    for (int32_t i = 0; i < script.command_count; ++i) {
        const ScriptCommand& sc = script.commands[i];
        int32_t cid = tables_->find_card_by_name(sc.card);
        if (cid == INVALID_ROW_INDEX) continue;
        queue_play(state, sc.given_tick, sc.run_tick, sc.side, cid, sc.level, sc.x, sc.y);
    }
}

void BattleEngine::init_from_official_plan(BattleState& state, const OfficialScenarioPlan& plan) const {
    state = BattleState{};
    state.rng = BattleRandom(plan.seed);
    state.grid.init(tile_map_);
    state.has_match = true;
    state.client_17 = true;
    state.settle_typed_damage_at_queue = true;

    // 1. Advance playerDataChoices on rng BEFORE deck shuffle (exact ReplayBattle.build order)
    for (int32_t choices : plan.player_data_choices) {
        if (choices >= 1) {
            (void)state.rng.next(choices);
        }
    }

    // 2. Setup towers from plan.raised_towers
    setup_towers(
        state,
        plan.raised_towers[0].spawn_group_id, plan.raised_towers[0].king_level, plan.raised_towers[0].tower_level,
        plan.raised_towers[1].spawn_group_id, plan.raised_towers[1].king_level, plan.raised_towers[1].tower_level);

    // 3. Init LadderMatch
    MatchCard deck_cards[2][MAX_DECK_SIZE]{};
    int32_t slot_flags[2][MAX_DECK_SIZE]{};
    int32_t deck_sizes[2] = {0, 0};
    for (int32_t side = 0; side < 2; ++side) {
        deck_sizes[side] = static_cast<int32_t>(std::min(plan.decks[side].size(), static_cast<size_t>(MAX_DECK_SIZE)));
        for (int32_t i = 0; i < deck_sizes[side]; ++i) {
            deck_cards[side][i] = match_cards_[static_cast<size_t>(plan.decks[side][static_cast<size_t>(i)].card_id)];
            slot_flags[side][i] = plan.decks[side][static_cast<size_t>(i)].slot_flags;
        }
    }
    LadderMatchConfig lcfg = build_ladder_match_config(*tables_, plan);
    state.match.init(
        lcfg,
        deck_cards[0], deck_sizes[0], slot_flags[0], plan.account_lo[0],
        deck_cards[1], deck_sizes[1], slot_flags[1], plan.account_lo[1],
        state.rng,
        plan.excluded_evolutions[0].empty() ? nullptr : plan.excluded_evolutions[0].data(),
        static_cast<int32_t>(plan.excluded_evolutions[0].size()),
        plan.excluded_evolutions[1].empty() ? nullptr : plan.excluded_evolutions[1].data(),
        static_cast<int32_t>(plan.excluded_evolutions[1].size()));

    // 4. Champion slots + deck pass on both kings
    BattleStepContext& ctx = bind_ctx(state);
    for (int32_t side = 0; side < 2; ++side) {
        int16_t ks = state.king_slot[side];
        if (ks >= 0 && champion_ability_action_id_[0] != INVALID_ROW_INDEX) {
            if (ActionHolder* ah = ctx.get_or_create_action_holder(state.characters[ks].id)) {
                for (int32_t n = 0; n < 2; ++n) {
                    ah->start(ctx.action_env, champion_ability_action_id_[0], state.characters[ks].id);
                }
            }
        }
    }
    for (int32_t side = 0; side < 2; ++side) {
        int32_t found = 0;
        for (int32_t idx = deck_sizes[side] - 1; idx >= 0 && found < 2; --idx) {
            const MatchCard& mc = state.match.sides[side].deck[idx];
            if (mc.mirror || mc.variant.valid) continue;
            bool hero = (slot_flags[side][idx] & SLOT_FLAG_HERO) != 0;
            MatchCardRef ref = mc.form_row(hero ? MatchCard::HERO_FORM : MatchCard::BASIC_FORM);
            int32_t cid = ref.valid ? ref.card_id : mc.card_id;
            int32_t champ_uid = tables_->cards[static_cast<size_t>(cid)].champion_unit_id;
            if (champ_uid != INVALID_ROW_INDEX) {
                ctx.assign_champion_slot(side, found, champ_uid);
                state.champion_slots[side][found].deck_index = idx;
                ++found;
            }
        }
    }

    // 5. Queue all replay commands
    for (const ReplayCommand& cmd : plan.commands) {
        if (cmd.kind == ReplayCommand::Kind::PLAY) {
            if (cmd.is_mirror) {
                queue_mirror(state, cmd.given_tick, cmd.run_tick, cmd.side, cmd.card_id, cmd.level, cmd.x, cmd.y);
            } else if (cmd.is_variant) {
                queue_variant(state, cmd.given_tick, cmd.run_tick, cmd.side, cmd.card_id,
                              cmd.variant_option_index, cmd.level, cmd.x, cmd.y);
            } else {
                queue_play(state, cmd.given_tick, cmd.run_tick, cmd.side, cmd.card_id, cmd.level, cmd.x, cmd.y);
            }
        } else if (cmd.kind == ReplayCommand::Kind::ABILITY) {
            queue_ability(state, cmd.given_tick, cmd.run_tick, cmd.side, cmd.object_id);
        }
    }
}

void BattleEngine::init_standard_1v1(
    BattleState& state,
    int32_t seed,
    int32_t blue_player_word,
    int32_t red_player_word,
    int32_t blue_spawn_group_id,
    int32_t blue_king_level,
    int32_t blue_tower_level,
    int32_t red_spawn_group_id,
    int32_t red_king_level,
    int32_t red_tower_level,
    const int32_t* blue_deck_card_ids,
    const int32_t* blue_slot_flags,
    int32_t blue_deck_size,
    const int32_t* red_deck_card_ids,
    const int32_t* red_slot_flags,
    int32_t red_deck_size) const {
    state = BattleState{};
    state.rng = BattleRandom(seed);
    state.grid.init(tile_map_);
    state.has_match = true;
    state.client_17 = true;
    state.settle_typed_damage_at_queue = true;

    setup_towers(
        state,
        blue_spawn_group_id, blue_king_level, blue_tower_level,
        red_spawn_group_id, red_king_level, red_tower_level);

    MatchCard deck_cards[2][MAX_DECK_SIZE]{};
    int32_t slot_flags[2][MAX_DECK_SIZE]{};
    const int32_t deck_sizes[2] = {
        std::min(blue_deck_size, MAX_DECK_SIZE),
        std::min(red_deck_size, MAX_DECK_SIZE),
    };
    for (int32_t i = 0; i < deck_sizes[0]; ++i) {
        deck_cards[0][i] = match_cards_[static_cast<size_t>(blue_deck_card_ids[i])];
        slot_flags[0][i] = blue_slot_flags ? blue_slot_flags[i] : 0;
    }
    for (int32_t i = 0; i < deck_sizes[1]; ++i) {
        deck_cards[1][i] = match_cards_[static_cast<size_t>(red_deck_card_ids[i])];
        slot_flags[1][i] = red_slot_flags ? red_slot_flags[i] : 0;
    }

    int32_t gm_id = tables_->find_game_mode_by_name("Ladder");
    const GameModeRow& gm = tables_->game_modes[static_cast<size_t>(gm_id)];
    LadderMatchConfig lcfg{};
    lcfg.timeline = build_battle_timeline(*tables_, gm.battle_timeline_id);
    lcfg.max_mana = tables_->global_config.max_mana;
    lcfg.mirror_level_offset = tables_->global_config.mirror_level_offset;
    lcfg.mirror_evo_level_offset = tables_->global_config.mirror_evo_level_offset;
    lcfg.start_cooldown_ticks = gm.battle_start_cooldown_ms / TICK_MS;
    lcfg.end_delay_ms = tables_->global_config.end_screen_delay_ms > 0
        ? tables_->global_config.end_screen_delay_ms : 4000;
    lcfg.arena_length = ARENA_H;

    state.match.init(
        lcfg,
        deck_cards[0], deck_sizes[0], slot_flags[0], blue_player_word,
        deck_cards[1], deck_sizes[1], slot_flags[1], red_player_word,
        state.rng);

    BattleStepContext& ctx = bind_ctx(state);
    for (int32_t side = 0; side < 2; ++side) {
        int16_t ks = state.king_slot[side];
        if (ks >= 0 && champion_ability_action_id_[0] != INVALID_ROW_INDEX) {
            if (ActionHolder* ah = ctx.get_or_create_action_holder(state.characters[ks].id)) {
                for (int32_t n = 0; n < 2; ++n) {
                    ah->start(ctx.action_env, champion_ability_action_id_[0], state.characters[ks].id);
                }
            }
        }
    }
    for (int32_t side = 0; side < 2; ++side) {
        int32_t found = 0;
        for (int32_t idx = deck_sizes[side] - 1; idx >= 0 && found < 2; --idx) {
            const MatchCard& mc = state.match.sides[side].deck[idx];
            if (mc.mirror || mc.variant.valid) continue;
            bool hero = (slot_flags[side][idx] & SLOT_FLAG_HERO) != 0;
            MatchCardRef ref = mc.form_row(hero ? MatchCard::HERO_FORM : MatchCard::BASIC_FORM);
            int32_t cid = ref.valid ? ref.card_id : mc.card_id;
            int32_t champ_uid = tables_->cards[static_cast<size_t>(cid)].champion_unit_id;
            if (champ_uid != INVALID_ROW_INDEX) {
                ctx.assign_champion_slot(side, found, champ_uid);
                state.champion_slots[side][found].deck_index = idx;
                ++found;
            }
        }
    }
}

bool BattleEngine::queue_play(
    BattleState& state, int32_t given_tick, int32_t run_tick,
    int32_t side, int32_t card_id, int32_t level, int32_t x, int32_t y) const noexcept {
    if (state.commands.count >= BW_MAX_COMMANDS) return false;
    QueuedBattleCommand& c = state.commands.items[state.commands.count++];
    c = QueuedBattleCommand{};
    c.kind = BattleCmdKind::PLAY_CARD;
    c.side = static_cast<int8_t>(side);
    c.given_tick = given_tick;
    c.run_tick = run_tick;
    c.card_id = card_id;
    c.level = level;
    c.x = x;
    c.y = y;
    return true;
}

bool BattleEngine::queue_mirror(
    BattleState& state, int32_t given_tick, int32_t run_tick,
    int32_t side, int32_t card_id, int32_t level, int32_t x, int32_t y) const noexcept {
    if (state.commands.count >= BW_MAX_COMMANDS) return false;
    QueuedBattleCommand& c = state.commands.items[state.commands.count++];
    c = QueuedBattleCommand{};
    c.kind = BattleCmdKind::PLAY_MIRROR;
    c.side = static_cast<int8_t>(side);
    c.given_tick = given_tick;
    c.run_tick = run_tick;
    c.card_id = card_id;
    c.level = level;
    c.x = x;
    c.y = y;
    return true;
}

bool BattleEngine::queue_variant(
    BattleState& state, int32_t given_tick, int32_t run_tick,
    int32_t side, int32_t card_id, int32_t option, int32_t level, int32_t x, int32_t y) const noexcept {
    if (state.commands.count >= BW_MAX_COMMANDS) return false;
    QueuedBattleCommand& c = state.commands.items[state.commands.count++];
    c = QueuedBattleCommand{};
    c.kind = BattleCmdKind::PLAY_VARIANT;
    c.side = static_cast<int8_t>(side);
    c.variant_option = static_cast<int8_t>(option);
    c.given_tick = given_tick;
    c.run_tick = run_tick;
    c.card_id = card_id;
    c.level = level;
    c.x = x;
    c.y = y;
    return true;
}

bool BattleEngine::queue_ability(
    BattleState& state, int32_t given_tick, int32_t run_tick,
    int32_t side, int32_t object_id) const noexcept {
    if (state.commands.count >= BW_MAX_COMMANDS) return false;
    QueuedBattleCommand& c = state.commands.items[state.commands.count++];
    c = QueuedBattleCommand{};
    c.kind = BattleCmdKind::USE_ABILITY;
    c.side = static_cast<int8_t>(side);
    c.given_tick = given_tick;
    c.run_tick = run_tick;
    c.object_id = object_id;
    return true;
}

void BattleEngine::read_towers_readonly(const BattleState& state, MatchTowerState& out) const noexcept {
    out = MatchTowerState{};
    for (int32_t side = 0; side < 2; ++side) {
        int16_t ks = state.king_slot[side];
        if (ks >= 0 && state.characters[ks].in_use) {
            const CharacterSlot& k = state.characters[ks];
            out.king_alive[side] = k.alive;
            out.king_hp[side] = k.has_hit_points ? k.hp.hit_points : 0;
            out.king_pos[side] = Vec2i{k.x, k.y};
        } else {
            out.king_alive[side] = false;
            out.king_hp[side] = 0;
        }
        out.princess_count[side] = 0;
    }
    for (int32_t i = 0; i < state.holder.live_count; ++i) {
        const EntityRef& er = state.holder.live[i];
        if (er.kind != KIND_CHARACTER) continue;
        const CharacterSlot& c = state.characters[er.slot];
        if (!c.is_tower) continue;
        const UnitRow& u = tables_->units[static_cast<size_t>(c.unit_id)];
        if (u.summoner_tower) {
            int32_t s = c.side & 1;
            if (out.princess_count[s] < 2) {
                out.princess_hp[s][out.princess_count[s]++] = c.has_hit_points ? c.hp.hit_points : 0;
            }
        }
    }
}

int32_t BattleEngine::collect_mask_entities_readonly(
    const BattleState& state, MaskEntity* out, int32_t cap, int observer) const noexcept {
    int32_t n = 0;
    auto add_ref = [&](const EntityRef& er) noexcept {
        if (er.kind != KIND_CHARACTER || n >= cap) return;
        const CharacterSlot& c = state.characters[er.slot];
        if (observer >= 0 && (c.side & 1) != observer &&
            c.state == GridEntityState::WAITING_TO_DEPLOY) return;
        DeployUnitInfo du = make_deploy_unit_info(*tables_, c.unit_id);
        out[n++] = PlacementSearch::mask_entity(du, c.side, c.x, c.y, c.alive);
    };
    for (int32_t i = 0; i < state.holder.live_count; ++i) add_ref(state.holder.live[i]);
    for (int32_t i = 0; i < state.holder.pending_count; ++i) add_ref(state.holder.pending[i]);
    return n;
}

void BattleEngine::prune_released_commands(BattleState& state, int32_t side) const noexcept {
    PlayerCommandTracker& tr = state.cmd_trackers[side & 1];
    int32_t w = 0;
    for (int32_t i = 0; i < tr.count; ++i) {
        if (tr.standing(tr.commands[i], state.tick) != PromiseStanding::RELEASED) {
            if (w != i) tr.commands[w] = tr.commands[i];
            ++w;
        }
    }
    tr.count = w;
}

int32_t BattleEngine::promised_elixir(const BattleState& state, int32_t side) const noexcept {
    int32_t s = side & 1;
    return state.cmd_trackers[s].promised(s, state.tick);
}

int32_t BattleEngine::free_elixir_units(const BattleState& state, int32_t side) const noexcept {
    int32_t s = side & 1;
    int32_t prom = state.cmd_trackers[s].promised(s, state.tick) * ELIXIR_SCALE;
    int32_t avail = state.match.sides[s].elixir - prom;
    return avail > 0 ? avail : 0;
}

namespace {

// Exact AbilityCommand refusal codes from crforge core/src/main/java/org/crforge/core/battle/unit/AbilityCommand.java:47-78 @ c82e2d0f
inline constexpr int32_t ABILITY_CODE_OK = 0;
inline constexpr int32_t ABILITY_CODE_NOT_CHAMPION = 8;
inline constexpr int32_t ABILITY_CODE_CLONE = 0x0a;
inline constexpr int32_t ABILITY_CODE_KING_GONE = 0x3ec;
inline constexpr int32_t ABILITY_CODE_COOLDOWN = 0x3ed;
inline constexpr int32_t ABILITY_CODE_NO_CHAMPION = 0x3ee;
inline constexpr int32_t ABILITY_CODE_PENDING = 0x3f1;
inline constexpr int32_t ABILITY_CODE_FROZEN = 0x3f3;
inline constexpr int32_t ABILITY_CODE_DISABLED = 0x3f5;
inline constexpr int32_t ABILITY_CODE_NO_CHARGES = 0x3f6;
inline constexpr int32_t ABILITY_CODE_ELIXIR = 0x41a;

inline PlayerRefusal ability_code_to_refusal(int32_t code) noexcept {
    // Ported from crforge PlayerCommands.java:902-916 @ c82e2d0f
    switch (code) {
        case ABILITY_CODE_OK: return PlayerRefusal::NONE;
        case ABILITY_CODE_KING_GONE: return PlayerRefusal::KING_DEAD;
        case ABILITY_CODE_NO_CHAMPION: return PlayerRefusal::NO_CHAMPION;
        case ABILITY_CODE_COOLDOWN: return PlayerRefusal::COOLDOWN;
        case ABILITY_CODE_NO_CHARGES: return PlayerRefusal::NO_CHARGES;
        case ABILITY_CODE_NOT_CHAMPION: return PlayerRefusal::NOT_CHAMPION;
        case ABILITY_CODE_PENDING: return PlayerRefusal::ABILITY_PENDING;
        case ABILITY_CODE_CLONE: return PlayerRefusal::CLONE;
        case ABILITY_CODE_FROZEN: return PlayerRefusal::FROZEN;
        case ABILITY_CODE_DISABLED: return PlayerRefusal::ABILITY_DISABLED;
        case ABILITY_CODE_ELIXIR: return PlayerRefusal::NOT_ENOUGH_ELIXIR;
        default: return PlayerRefusal::NO_CHAMPION;
    }
}

inline bool champion_slot_follows_ro(
    const GameTables& tables,
    const ChampionSlotState& cs,
    int32_t side,
    const CharacterSlot& u) noexcept {
    if (cs.champion_unit_id == INVALID_ROW_INDEX || u.is_tower) return false;
    if (u.side != side || u.deploy_index != cs.deploy_index || u.is_clone) return false;
    const UnitRow& ur = tables.units[static_cast<size_t>(u.unit_id)];
    const UnitRow& cr = tables.units[static_cast<size_t>(cs.champion_unit_id)];
    return ur.ability_id != INVALID_ROW_INDEX && ur.ability_id == cr.ability_id;
}

struct TriedCardDetail {
    PlayerGiving giving{};
    int32_t deck_index = -1;
    PlayerCommandKind kind = PlayerCommandKind::CARD;
    int32_t base_card_id = INVALID_ROW_INDEX;
    int32_t search_card_id = INVALID_ROW_INDEX;
    int32_t option = -1;
};

inline TriedCardDetail try_card_internal(
    const BattleEngine& eng,
    const BattleState& state,
    int32_t side,
    int32_t hand_slot,
    int32_t card_level) noexcept {
    // Faithful port of crforge PlayerCommands.java:651-737 @ c82e2d0f
    TriedCardDetail res{};
    const int32_t s = side & 1;
    const int32_t tick = state.tick;
    const int32_t given_tick = PlayerCommandTracker::stamp(tick);
    const int32_t run_tick = given_tick + state.command_delay_ticks;
    res.giving.given_tick = given_tick;
    res.giving.run_tick = run_tick;

    if (!state.has_match) {
        res.giving.refusal = PlayerRefusal::MATCH_OVER;
        res.giving.code = MATCH_GATE_OVER;
        return res;
    }
    if (hand_slot < 0 || hand_slot >= HAND_SLOTS) {
        res.giving.refusal = PlayerRefusal::NOT_IN_HAND;
        res.giving.code = MATCH_GATE_NOT_IN_HAND;
        return res;
    }
    const MatchSide& ms = state.match.sides[s];
    const int32_t deck_idx = ms.hand.slots[hand_slot];
    if (deck_idx == HAND_EMPTY || deck_idx < 0 || deck_idx >= ms.deck_size) {
        res.giving.refusal = PlayerRefusal::NOT_IN_HAND;
        res.giving.code = MATCH_GATE_NOT_IN_HAND;
        return res;
    }
    const PlayerCommandTracker& tr = state.cmd_trackers[s];
    if (tr.is_pending(s, deck_idx, tick)) {
        res.giving.refusal = PlayerRefusal::CARD_PENDING;
        res.giving.code = PLAYER_CMD_SCREEN_CODE;
        return res;
    }
    MatchTowerState towers{};
    eng.read_towers_readonly(state, towers);
    const int32_t gate = state.match.gate(s, deck_idx, 0, tick, towers);
    if (gate != MATCH_GATE_OK) {
        res.giving.refusal = PlayerCommandTracker::play_refusal(gate);
        res.giving.code = gate;
        return res;
    }

    const MatchCard& card = ms.deck[deck_idx];
    int32_t prom_sure = 0;
    int32_t prom_drop = 0;
    tr.promised_split(s, tick, prom_sure, prom_drop);

    int32_t cost = 0;
    int32_t search_cid = INVALID_ROW_INDEX;
    PlayerCommandKind kind = PlayerCommandKind::CARD;
    int32_t option = -1;

    if (card.mirror) {
        kind = PlayerCommandKind::MIRROR;
        // PlayerCommands.java:745-778 mirrorItem()
        const GivenCommand* src = nullptr;
        PromiseStanding src_standing = PromiseStanding::RELEASED;
        for (int32_t i = 0; i < tr.count; ++i) {
            const GivenCommand& gc = tr.commands[i];
            PromiseStanding st_cur = tr.standing(gc, tick);
            if (gc.side == s && gc.kind != PlayerCommandKind::ABILITY && st_cur != PromiseStanding::RELEASED) {
                src = &gc;
                src_standing = st_cur;
            }
        }
        MirrorItem item{};
        if (src == nullptr) {
            item = state.match.mirror_item(s, deck_idx, card_level);
        } else if (src->kind == PlayerCommandKind::CARD) {
            EvolutionItem repeated = (src_standing == PromiseStanding::WAITING)
                ? state.match.item(s, src->deck_index)
                : src->played_evo;
            item = state.match.mirror_item_of(s, deck_idx, card_level, repeated);
        } else {
            item = state.match.mirror_item(s, deck_idx, card_level);
        }
        cost = item.cost;
        MirrorItem last_item = state.match.mirror_item(s, deck_idx, card_level);
        search_cid = last_item.has_repeats ? last_item.repeats.card_id : INVALID_ROW_INDEX;
    } else if (card.variant.valid) {
        kind = PlayerCommandKind::VARIANT;
        option = state.match.pick_option(s, card.card_id, prom_sure);
        VariantItem item = state.match.variant_item(s, deck_idx, option);
        cost = item.cost;
        search_cid = item.spell_id;
    } else {
        kind = PlayerCommandKind::CARD;
        EvolutionItem item = state.match.item(s, deck_idx);
        cost = item.cost;
        search_cid = (item.field != 0 && item.spell.valid) ? item.spell.card_id : card.card_id;
    }

    res.giving.cost = cost;
    if (!PlayerCommandTracker::covers(ms.whole_elixir(), cost, prom_sure)) {
        res.giving.refusal = PlayerRefusal::NOT_ENOUGH_ELIXIR;
        res.giving.code = MATCH_GATE_NOT_ENOUGH_ELIXIR;
        return res;
    }
    if (search_cid == INVALID_ROW_INDEX) {
        res.giving.refusal = PlayerRefusal::NO_TILE;
        res.giving.code = PLAYER_CMD_SCREEN_CODE;
        return res;
    }

    res.giving.refusal = PlayerRefusal::NONE;
    res.giving.code = 0;
    res.deck_index = deck_idx;
    res.kind = kind;
    res.base_card_id = card.card_id;
    res.search_card_id = search_cid;
    res.option = option;
    return res;
}

} // namespace

PlayerGiving BattleEngine::try_card(
    const BattleState& state,
    int32_t side,
    int32_t hand_slot,
    int32_t card_level,
    int32_t* out_search_card_id) const noexcept {
    TriedCardDetail d = try_card_internal(*this, state, side, hand_slot, card_level);
    if (out_search_card_id != nullptr) {
        *out_search_card_id = d.search_card_id;
    }
    return d.giving;
}

PlayerGiving BattleEngine::submit_tracked_play_world(
    BattleState& state,
    int32_t side,
    int32_t hand_slot,
    int32_t drop_x,
    int32_t drop_y,
    int32_t card_level) const noexcept {
    // Faithful port of crforge PlayerCommands.java:299-352 @ c82e2d0f
    const int32_t s = side & 1;
    const int32_t tick = state.tick;
    const int32_t given_tick = PlayerCommandTracker::stamp(tick);
    const int32_t run_tick = given_tick + state.command_delay_ticks;

    if (state.has_match && PlayerCommandTracker::beyond_own_edge(s, drop_y, state.match.arena_length)) {
        PlayerGiving out{};
        out.refusal = PlayerRefusal::NO_TILE;
        out.code = PLAYER_CMD_SCREEN_CODE;
        out.given_tick = given_tick;
        out.run_tick = run_tick;
        out.cost = 0;
        return out;
    }

    prune_released_commands(state, s);
    TriedCardDetail tried = try_card_internal(*this, state, s, hand_slot, card_level);
    if (!tried.giving.given()) {
        return tried.giving;
    }

    const DeployCard& dc = deploy_cards_[static_cast<size_t>(tried.search_card_id)];
    MaskEntity masks[MAX_ENTITIES];
    const int32_t mask_n = collect_mask_entities_readonly(state, masks, MAX_ENTITIES);
    DeployMaskGrid mgrid = PlacementSearch::mask(cell_map_view_, dc, s, masks, mask_n);
    Vec2i snapped{};
    if (!PlacementSearch::find(cell_map_view_, dc, drop_x, drop_y, s, mgrid, SYMMETRICAL_DEPLOY_SNAP, snapped)) {
        PlayerGiving out = tried.giving;
        out.refusal = PlayerRefusal::NO_TILE;
        out.code = PLAYER_CMD_SCREEN_CODE;
        return out;
    }

    PlayerCommandTracker& tr = state.cmd_trackers[s];
    if (state.commands.count >= BW_MAX_COMMANDS || tr.count >= MAX_COMMANDS_QUEUE) {
        PlayerGiving out = tried.giving;
        out.refusal = PlayerRefusal::CARD_PENDING;
        out.code = PLAYER_CMD_SCREEN_CODE;
        return out;
    }

    const int32_t cmd_id = state.next_tracked_cmd_id++;
    GivenCommand gc{};
    gc.command_id = cmd_id;
    gc.side = s;
    gc.kind = tried.kind;
    gc.deck_index = tried.deck_index;
    gc.run_tick = run_tick;
    gc.expires_tick = tick + PLAYER_CMD_PROMISE_TICKS;
    gc.cost = tried.giving.cost;
    gc.observed_card_row = tried.search_card_id;
    gc.has_run = false;
    gc.placed = false;
    if (!tr.record(gc)) {
        PlayerGiving out = tried.giving;
        out.refusal = PlayerRefusal::CARD_PENDING;
        out.code = PLAYER_CMD_SCREEN_CODE;
        return out;
    }

    QueuedBattleCommand& qc = state.commands.items[state.commands.count++];
    qc = QueuedBattleCommand{};
    if (tried.kind == PlayerCommandKind::MIRROR) {
        qc.kind = BattleCmdKind::PLAY_MIRROR;
    } else if (tried.kind == PlayerCommandKind::VARIANT) {
        qc.kind = BattleCmdKind::PLAY_VARIANT;
        qc.variant_option = static_cast<int8_t>(tried.option);
    } else {
        qc.kind = BattleCmdKind::PLAY_CARD;
    }
    qc.side = static_cast<int8_t>(s);
    qc.given_tick = given_tick;
    qc.run_tick = run_tick;
    qc.card_id = tried.base_card_id;
    qc.level = card_level;
    qc.x = snapped.x;
    qc.y = snapped.y;
    qc.tracked_cmd_id = cmd_id;

    PlayerGiving out = tried.giving;
    out.x = snapped.x;
    out.y = snapped.y;
    return out;
}

PlayerGiving BattleEngine::submit_tracked_play(
    BattleState& state,
    int32_t side,
    int32_t hand_slot,
    int32_t tile_x_self,
    int32_t tile_y_self,
    int32_t card_level) const noexcept {
    const int32_t s = side & 1;
    prune_released_commands(state, s);
    TriedCardDetail tried = try_card_internal(*this, state, s, hand_slot, card_level);
    if (!tried.giving.given()) {
        return tried.giving;
    }

    // Bounds & even-footprint building self-frame -> world-frame decoding
    if (tile_x_self < 0 || tile_x_self >= 18 || tile_y_self < 0 || tile_y_self >= 32) {
        PlayerGiving out = tried.giving;
        out.refusal = PlayerRefusal::NO_TILE;
        out.code = PLAYER_CMD_SCREEN_CODE;
        return out;
    }
    const DeployCard& dc = deploy_cards_[static_cast<size_t>(tried.search_card_id)];
    const bool even_fp = is_even_footprint_building(dc);
    if (even_fp && (tile_x_self <= 0 || tile_y_self <= 0)) {
        PlayerGiving out = tried.giving;
        out.refusal = PlayerRefusal::NO_TILE;
        out.code = PLAYER_CMD_SCREEN_CODE;
        return out;
    }

    int32_t tx_w = 0, ty_w = 0;
    self_tile_to_world_tile(s, tile_x_self, tile_y_self, even_fp, tx_w, ty_w);
    int32_t wx = 0, wy = 0;
    world_tile_to_world_units(tx_w, ty_w, even_fp, wx, wy);

    // Delegate to faithful world-coordinate play path (snapped x/y, promise tracking, queue)
    return submit_tracked_play_world(state, s, hand_slot, wx, wy, card_level);
}

int32_t BattleEngine::champion_unit_id(
    const BattleState& state, int32_t side, int32_t champ_slot) const noexcept {
    // Ported from crforge PlayerCommands.java:509-540 @ c82e2d0f
    const int32_t s = side & 1;
    if (champ_slot < 0 || champ_slot >= 2) return INVALID_ENTITY_ID;
    const ChampionSlotState& cs = state.champion_slots[s][champ_slot];
    if (!cs.active || cs.champion_unit_id == INVALID_ROW_INDEX) return INVALID_ENTITY_ID;
    const UnitRow& cr = tables_->units[static_cast<size_t>(cs.champion_unit_id)];
    if (cr.ability_id == INVALID_ROW_INDEX) return INVALID_ENTITY_ID;
    for (int32_t i = 0; i < state.holder.live_count; ++i) {
        const EntityRef& er = state.holder.live[i];
        if (er.kind != KIND_CHARACTER) continue;
        const CharacterSlot& u = state.characters[er.slot];
        if (champion_slot_follows_ro(*tables_, cs, s, u)) {
            return er.id;
        }
    }
    return INVALID_ENTITY_ID;
}

PlayerGiving BattleEngine::try_ability(
    const BattleState& state, int32_t side, int32_t object_id) const noexcept {
    // Faithful port of crforge PlayerCommands.java:555-589 & AbilityCommand.java:168-221 @ c82e2d0f
    const int32_t s = side & 1;
    const int32_t tick = state.tick;
    const int32_t given_tick = PlayerCommandTracker::stamp(tick);
    const int32_t run_tick = given_tick + state.command_delay_ticks;

    PlayerGiving out{};
    out.given_tick = given_tick;
    out.run_tick = run_tick;

    if (!state.has_match) {
        out.refusal = PlayerRefusal::NO_CHAMPION;
        out.code = ABILITY_CODE_NO_CHAMPION;
        return out;
    }

    int16_t ks = state.king_slot[s];
    bool king_alive = (ks >= 0 && state.characters[ks].in_use && state.characters[ks].alive
                       && (!state.characters[ks].has_hit_points || state.characters[ks].hp.hit_points > 0));

    // Find live CharacterEntity holding object_id (not TowerEntity)
    int16_t unit_slot = -1;
    if (object_id != INVALID_ENTITY_ID) {
        for (int32_t i = 0; i < state.holder.live_count; ++i) {
            const EntityRef& er = state.holder.live[i];
            if (er.id == object_id) {
                if (er.kind == KIND_CHARACTER && !state.characters[er.slot].is_tower) {
                    unit_slot = er.slot;
                }
                break;
            }
        }
    }

    if (unit_slot < 0) {
        int32_t missing = king_alive ? ABILITY_CODE_NO_CHAMPION : ABILITY_CODE_KING_GONE;
        out.refusal = ability_code_to_refusal(missing);
        out.code = missing;
        out.cost = 0;
        return out;
    }

    const CharacterSlot& unit = state.characters[unit_slot];
    const UnitRow& ur = tables_->units[static_cast<size_t>(unit.unit_id)];
    const AbilityRow* ab = (ur.ability_id != INVALID_ROW_INDEX)
        ? &tables_->abilities[static_cast<size_t>(ur.ability_id)]
        : nullptr;
    const int32_t cost = (ab != nullptr) ? ab->mana_cost : 0;
    out.cost = cost;

    // AbilityCommand.gates() in exact order (AbilityCommand.java:177-221)
    int32_t code = ABILITY_CODE_OK;
    if (!king_alive) {
        code = ABILITY_CODE_KING_GONE;
    } else {
        int32_t slot_idx = -1;
        for (int32_t n = 0; n < 2; ++n) {
            if (state.champion_slots[s][n].active
                && champion_slot_follows_ro(*tables_, state.champion_slots[s][n], s, unit)) {
                slot_idx = n;
                break;
            }
        }
        if (slot_idx < 0) {
            code = ABILITY_CODE_NO_CHAMPION;
        } else {
            const ChampionSlotState& cs = state.champion_slots[s][slot_idx];
            int32_t prom_sure = 0;
            int32_t prom_drop = 0;
            state.cmd_trackers[s].promised_split(s, tick, prom_sure, prom_drop);
            if (cs.cooldown_ms > 0) {
                code = ABILITY_CODE_COOLDOWN;
            } else if (cs.charges == 0) {
                code = ABILITY_CODE_NO_CHARGES;
            } else if (ab == nullptr || !ab->champion) {
                code = ABILITY_CODE_NOT_CHAMPION;
            } else if (unit.timers.ability_ready) {
                code = ABILITY_CODE_PENDING;
            } else if (unit.is_clone) {
                code = ABILITY_CODE_CLONE;
            } else if ((unit.flags & entity_flags_.ability_disabled) != 0) {
                code = ABILITY_CODE_DISABLED;
            } else if (!PlayerCommandTracker::covers(state.match.sides[s].whole_elixir(), cost, prom_sure)) {
                code = ABILITY_CODE_ELIXIR;
            }
        }
    }

    out.refusal = ability_code_to_refusal(code);
    out.code = code;
    return out;
}

PlayerGiving BattleEngine::submit_tracked_ability(
    BattleState& state, int32_t side, int32_t object_id) const noexcept {
    // Faithful port of crforge PlayerCommands.java:460-477 @ c82e2d0f
    const int32_t s = side & 1;
    prune_released_commands(state, s);
    PlayerGiving tried = try_ability(state, s, object_id);
    if (!tried.given()) {
        return tried;
    }

    PlayerCommandTracker& tr = state.cmd_trackers[s];
    if (state.commands.count >= BW_MAX_COMMANDS || tr.count >= MAX_COMMANDS_QUEUE) {
        tried.refusal = PlayerRefusal::CARD_PENDING;
        tried.code = PLAYER_CMD_SCREEN_CODE;
        return tried;
    }

    const int32_t cmd_id = state.next_tracked_cmd_id++;
    GivenCommand gc{};
    gc.command_id = cmd_id;
    gc.side = s;
    gc.kind = PlayerCommandKind::ABILITY;
    gc.deck_index = -1;
    gc.run_tick = tried.run_tick;
    gc.expires_tick = state.tick + PLAYER_CMD_PROMISE_TICKS;
    gc.cost = tried.cost;
    for (int i = 0; i < state.holder.live_count; ++i) {
        const auto& ref = state.holder.live[i];
        if (ref.id == object_id && ref.kind == KIND_CHARACTER) {
            const auto& unit = state.characters[ref.slot];
            gc.observed_ability_row = tables_->units[unit.unit_id].ability_id;
            gc.observed_x = unit.x;
            gc.observed_y = unit.y;
            break;
        }
    }
    gc.has_run = false;
    gc.placed = false;
    if (!tr.record(gc)) {
        tried.refusal = PlayerRefusal::CARD_PENDING;
        tried.code = PLAYER_CMD_SCREEN_CODE;
        return tried;
    }

    QueuedBattleCommand& qc = state.commands.items[state.commands.count++];
    qc = QueuedBattleCommand{};
    qc.kind = BattleCmdKind::USE_ABILITY;
    qc.side = static_cast<int8_t>(s);
    qc.given_tick = tried.given_tick;
    qc.run_tick = tried.run_tick;
    qc.object_id = object_id;
    qc.tracked_cmd_id = cmd_id;
    return tried;
}

bool BattleEngine::legal_tile_mask(
    const BattleState& state,
    int32_t side,
    int32_t hand_slot,
    uint8_t* out_mask_576,
    bool self_frame,
    int32_t card_level) const noexcept {
    if (out_mask_576 == nullptr) return false;
    std::memset(out_mask_576, 0, 576);
    if (!state.has_match || hand_slot < 0 || hand_slot >= HAND_SLOTS) return false;
    const int32_t s = side & 1;
    const MatchSide& ms = state.match.sides[s];
    const int32_t deck_idx = ms.hand.slots[hand_slot];
    if (deck_idx == HAND_EMPTY || deck_idx < 0 || deck_idx >= ms.deck_size) return false;

    const MatchCard& card = ms.deck[deck_idx];
    int32_t search_cid = INVALID_ROW_INDEX;
    if (card.mirror) {
        MirrorItem last_item = state.match.mirror_item(s, deck_idx, card_level);
        search_cid = last_item.has_repeats ? last_item.repeats.card_id : INVALID_ROW_INDEX;
    } else if (card.variant.valid) {
        int32_t prom_sure = 0, prom_drop = 0;
        state.cmd_trackers[s].promised_split(s, state.tick, prom_sure, prom_drop);
        int32_t opt = state.match.pick_option(s, card.card_id, prom_sure);
        VariantItem vi = state.match.variant_item(s, deck_idx, opt);
        search_cid = vi.spell_id;
    } else {
        EvolutionItem ei = state.match.item(s, deck_idx);
        search_cid = (ei.field != 0 && ei.spell.valid) ? ei.spell.card_id : card.card_id;
    }
    if (search_cid == INVALID_ROW_INDEX) return false;

    const DeployCard& dc = deploy_cards_[static_cast<size_t>(search_cid)];
    MaskEntity masks[MAX_ENTITIES];
    const int32_t mask_n = collect_mask_entities_readonly(state, masks, MAX_ENTITIES);
    DeployMaskGrid mgrid = PlacementSearch::mask(cell_map_view_, dc, s, masks, mask_n);
    DeployMaskGrid lands = PlacementSearch::landing_tiles(cell_map_view_, dc, mgrid);

    if (!self_frame) {
        for (int32_t i = 0; i < 576; ++i) {
            out_mask_576[i] = lands.open[i] ? 1u : 0u;
        }
        return true;
    }

    const bool even_fp = is_even_footprint_building(dc);
    for (int32_t row_w = 0; row_w < 32; ++row_w) {
        for (int32_t col_w = 0; col_w < 18; ++col_w) {
            if (lands.open[row_w * 18 + col_w] == 0) continue;
            if (even_fp && (col_w <= 0 || row_w <= 0)) continue;
            int32_t tx_s = 0, ty_s = 0;
            world_tile_to_self_tile(s, col_w, row_w, even_fp, tx_s, ty_s);
            if (even_fp && (tx_s <= 0 || ty_s <= 0)) continue;
            if (tx_s >= 0 && tx_s < 18 && ty_s >= 0 && ty_s < 32) {
                out_mask_576[ty_s * 18 + tx_s] = 1u;
            }
        }
    }
    return true;
}

void BattleEngine::step(BattleState& state) {
    BattleStepContext& ctx = bind_ctx(state);
    ctx.checked_step();
}

void BattleEngine::step_observed(BattleState& state, BoardObserver& events) {
    BattleStepContext& ctx = bind_ctx(state);
    struct Reset {
        BoardObserver*& ptr;
        ~Reset() { ptr = nullptr; }
    } reset{ctx.events};
    ctx.events = &events;
    ctx.checked_step();
}

bool BattleEngine::is_over(const BattleState& state) const noexcept {
    if (!state.has_match) return false;
    BattleStepContext& ctx = bind_ctx(const_cast<BattleState&>(state));
    MatchTowerState towers{};
    ctx.read_towers(towers);
    return state.match.is_over(towers);
}

uint64_t BattleEngine::compute_state_hash(const BattleState& state) const noexcept {
    auto mix_u64 = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= (h >> 31);
        return h;
    };
    auto mix_i32 = [&](uint64_t h, int32_t v) noexcept -> uint64_t {
        return mix_u64(h, static_cast<uint64_t>(static_cast<uint32_t>(v)));
    };
    auto hash_str = [](std::string_view s) noexcept -> uint64_t {
        uint64_t sh = 0xcbf29ce484222325ULL;
        for (char ch : s) {
            sh ^= static_cast<uint64_t>(static_cast<uint8_t>(ch));
            sh *= 0x100000001b3ULL;
        }
        return sh;
    };

    uint64_t h = 0xcbf29ce484222325ULL;
    if (state.command_delay_ticks != COMMAND_DELAY_TICKS)
        h = mix_i32(h, state.command_delay_ticks);
    h = mix_i32(h, state.tick);
    h = mix_u64(h, static_cast<uint64_t>(static_cast<uint32_t>(state.rng.state)));

    if (state.has_match) {
        BattleStepContext& ctx = bind_ctx(const_cast<BattleState&>(state));
        MatchTowerState towers{};
        ctx.read_towers(towers);
        h = mix_u64(h, state.match.ended ? 1ULL : 0ULL);
        h = mix_i32(h, state.match.end_timer_ms);
        h = mix_i32(h, state.match.winner);
        h = mix_u64(h, state.match.is_over(towers) ? 1ULL : 0ULL);
        for (int32_t side = 0; side < 2; ++side) {
            const MatchSide& ms = state.match.sides[side];
            h = mix_i32(h, ms.elixir);
            h = mix_i32(h, ms.hand.cooldown_ms);
            for (int32_t s = 0; s < HAND_SLOTS; ++s) {
                h = mix_i32(h, ms.hand.slots[s]);
            }
            h = mix_i32(h, ms.hand.queue_size);
            for (int32_t q = 0; q < ms.hand.queue_size; ++q) {
                h = mix_i32(h, ms.hand.queue[q]);
            }
            // P1-2: Champion ability cooldown / charges / state
            for (int32_t cs_idx = 0; cs_idx < 2; ++cs_idx) {
                const ChampionSlotState& cs = state.champion_slots[side][cs_idx];
                if (cs.active && cs.champion_unit_id != INVALID_ROW_INDEX) {
                    h = mix_u64(h, hash_str(tables_->str(tables_->units[static_cast<size_t>(cs.champion_unit_id)].name)));
                    h = mix_i32(h, cs.cooldown_ms);
                    h = mix_i32(h, cs.charges);
                    h = mix_i32(h, cs.state);
                } else {
                    h = mix_u64(h, 0ULL);
                }
            }
        }
    } else {
        h = mix_u64(h, 0ULL);
        h = mix_i32(h, 0);
        h = mix_i32(h, 0);
        h = mix_u64(h, 0ULL);
    }

    h = mix_i32(h, state.holder.live_count);
    for (int32_t i = 0; i < state.holder.live_count; ++i) {
        const EntityRef& er = state.holder.live[i];
        h = mix_i32(h, er.id);
        h = mix_i32(h, static_cast<int32_t>(er.kind));
        if (er.kind == KIND_CHARACTER) {
            const CharacterSlot& c = state.characters[er.slot];
            h = mix_i32(h, c.side);
            h = mix_u64(h, hash_str(tables_->str(tables_->units[static_cast<size_t>(c.unit_id)].name)));
            h = mix_i32(h, c.x);
            h = mix_i32(h, c.y);
            h = mix_i32(h, c.z_total());
            if (c.has_hit_points) {
                h = mix_i32(h, c.hp.hit_points);
                h = mix_i32(h, c.hp.maximum);
                h = mix_i32(h, c.hp.shield);
            } else {
                h = mix_i32(h, -1);
                h = mix_i32(h, -1);
                h = mix_i32(h, 0);
            }
            h = mix_i32(h, c.state);
            h = mix_i32(h, c.reference_id);
            h = mix_u64(h, c.flags);
            h = mix_i32(h, c.buffs.count);
            for (int32_t bi = 0; bi < c.buffs.count; ++bi) {
                const BuffInstanceState& inst = c.buffs.at(state.buff_pool, bi);
                h = mix_u64(h, hash_str(tables_->str(tables_->buffs[static_cast<size_t>(inst.buff_id)].name)));
                h = mix_i32(h, inst.remaining_ms);
            }
        } else if (er.kind == KIND_PROJECTILE) {
            const ProjectileState& p = state.projectiles[er.slot].state;
            h = mix_i32(h, p.side);
            h = mix_u64(h, hash_str(tables_->str(tables_->projectiles[static_cast<size_t>(p.row_index)].name)));
            h = mix_i32(h, p.x);
            h = mix_i32(h, p.y);
            h = mix_i32(h, p.z);
            h = mix_i32(h, -1);
            h = mix_i32(h, -1);
            h = mix_i32(h, 0);
            h = mix_i32(h, 0);
            h = mix_i32(h, p.target_id);
        } else if (er.kind == KIND_AREA_EFFECT) {
            const AreaEffectState& a = state.areas[er.slot].state;
            h = mix_i32(h, a.side);
            h = mix_u64(h, hash_str(tables_->str(tables_->area_effects[static_cast<size_t>(a.row_index)].name)));
            h = mix_i32(h, a.x);
            h = mix_i32(h, a.y);
            h = mix_i32(h, 0);
            h = mix_i32(h, -1);
            h = mix_i32(h, -1);
            h = mix_i32(h, 0);
            h = mix_i32(h, 0);
            h = mix_i32(h, 0);
        } else {
            h = mix_u64(h, 0xdeadbeefcafebabeULL);
        }
    }
    return h;
}

void BattleEngine::extract_tick_snapshot(const BattleState& state, TickSnapshot& out) const noexcept {
    out = TickSnapshot{};
    out.tick = state.tick;
    out.time_ms = state.clock_ms;
    out.rng = static_cast<uint32_t>(state.rng.state);

    if (state.has_match) {
        BattleStepContext& ctx = bind_ctx(const_cast<BattleState&>(state));
        MatchTowerState towers{};
        ctx.read_towers(towers);
        out.overtime = state.match.timeline.overtime();
        out.ended = state.match.ended;
        out.stopped = state.match.is_over(towers);
        out.winner = state.match.winner;
        out.blue_crowns = state.match.crowns(0, towers);
        out.red_crowns = state.match.crowns(1, towers);
        out.blue_elixir = state.match.sides[0].elixir;
        out.red_elixir = state.match.sides[1].elixir;
        for (int32_t s = 0; s < PARITY_HAND_SIZE; ++s) {
            int32_t bi = state.match.sides[0].hand.slots[s];
            int32_t ri = state.match.sides[1].hand.slots[s];
            if (bi >= 0 && bi < state.match.sides[0].deck_size) {
                std::string_view nm = tables_->str(tables_->cards[static_cast<size_t>(state.match.sides[0].deck[bi].card_id)].name);
                size_t len = std::min(nm.size(), static_cast<size_t>(PARITY_MAX_NAME_LEN - 1));
                std::memcpy(out.blue_hand[s], nm.data(), len);
                out.blue_hand[s][len] = '\0';
            }
            if (ri >= 0 && ri < state.match.sides[1].deck_size) {
                std::string_view nm = tables_->str(tables_->cards[static_cast<size_t>(state.match.sides[1].deck[ri].card_id)].name);
                size_t len = std::min(nm.size(), static_cast<size_t>(PARITY_MAX_NAME_LEN - 1));
                std::memcpy(out.red_hand[s], nm.data(), len);
                out.red_hand[s][len] = '\0';
            }
        }
    }

    out.entity_count = 0;
    for (int32_t i = 0; i < state.holder.live_count && out.entity_count < PARITY_MAX_ENTITIES; ++i) {
        const EntityRef& er = state.holder.live[i];
        EntitySnapshot& es = out.entities[out.entity_count++];
        es = EntitySnapshot{};
        es.id = er.id;
        es.kind = er.kind;
        std::string_view row_nm{};
        if (er.kind == KIND_CHARACTER) {
            const CharacterSlot& c = state.characters[er.slot];
            es.team = (c.side == SpatialIndex::NEUTRAL_SIDE) ? TEAM_NONE : (c.side & 1);
            row_nm = tables_->str(tables_->units[static_cast<size_t>(c.unit_id)].name);
            es.x = c.x;
            es.y = c.y;
            es.z = c.z_total();
            if (c.has_hit_points) {
                es.hp = c.hp.hit_points;
                es.max_hp = c.hp.maximum;
                es.shield = c.hp.shield;
            } else {
                es.hp = -1;
                es.max_hp = -1;
                es.shield = 0;
            }
            es.state = c.state;
            es.target_id = c.reference_id;
        } else if (er.kind == KIND_PROJECTILE) {
            const ProjectileState& p = state.projectiles[er.slot].state;
            es.team = (p.side == SpatialIndex::NEUTRAL_SIDE) ? TEAM_NONE : (p.side & 1);
            row_nm = tables_->str(tables_->projectiles[static_cast<size_t>(p.row_index)].name);
            es.x = p.x;
            es.y = p.y;
            es.z = p.z;
            es.hp = -1;
            es.max_hp = -1;
            es.target_id = p.target_id;
        } else if (er.kind == KIND_AREA_EFFECT) {
            const AreaEffectState& a = state.areas[er.slot].state;
            es.team = (a.side == SpatialIndex::NEUTRAL_SIDE) ? TEAM_NONE : (a.side & 1);
            row_nm = tables_->str(tables_->area_effects[static_cast<size_t>(a.row_index)].name);
            es.x = a.x;
            es.y = a.y;
            es.z = 0;
            es.hp = -1;
            es.max_hp = -1;
        }
        size_t len = std::min(row_nm.size(), static_cast<size_t>(PARITY_MAX_NAME_LEN - 1));
        std::memcpy(es.row_name, row_nm.data(), len);
        es.row_name[len] = '\0';
    }
}

void BattleEngine::extract_official_observation(
    const BattleState& state, SmokeSchema schema, OfficialObservation& out) const {
    out = OfficialObservation{};
    out.schema = schema;
    out.tick = state.tick;
    out.rng = static_cast<uint32_t>(state.rng.state);
    out.avatar_count = 2;
    if (state.has_match) {
        BattleStepContext& ctx = bind_ctx(const_cast<BattleState&>(state));
        MatchTowerState towers{};
        ctx.read_towers(towers);
        out.ended = state.match.ended;
        out.winner = state.match.winner;
        out.end_timer = state.match.end_timer_ms;
        out.stopped = state.match.is_over(towers);
        out.sides.reserve(2);
        for (int32_t side = 0; side < 2; ++side) {
            const MatchSide& ms = state.match.sides[side];
            OfficialSideObservation so{};
            so.side = side;
            so.elixir = ms.elixir;
            so.hand.assign(ms.hand.slots, ms.hand.slots + HAND_SLOTS);
            so.queue.assign(ms.hand.queue, ms.hand.queue + ms.hand.queue_size);
            so.refill_ms = ms.hand.cooldown_ms;
            out.sides.push_back(std::move(so));
        }
    }

    out.entities.reserve(static_cast<size_t>(state.holder.live_count));
    for (int32_t i = 0; i < state.holder.live_count; ++i) {
        const EntityRef& er = state.holder.live[i];
        OfficialEntityObservation oe{};
        oe.id = er.id;
        if (er.kind == KIND_CHARACTER) {
            const CharacterSlot& c = state.characters[er.slot];
            oe.side = c.side;
            oe.x = c.x;
            oe.y = c.y;
            oe.is_character = true;
            oe.row = std::string(tables_->str(tables_->units[static_cast<size_t>(c.unit_id)].name));
            oe.state = c.state;
            oe.has_hitpoints = c.has_hit_points;
            if (c.has_hit_points) {
                oe.hp = c.hp.hit_points;
                oe.max_hp = c.hp.maximum;
                oe.shield = c.hp.shield;
            }
        } else if (er.kind == KIND_PROJECTILE) {
            const ProjectileState& p = state.projectiles[er.slot].state;
            oe.side = p.side;
            oe.x = p.x;
            oe.y = p.y;
            oe.is_character = false;
        } else if (er.kind == KIND_AREA_EFFECT) {
            const AreaEffectState& a = state.areas[er.slot].state;
            oe.side = a.side;
            oe.x = a.x;
            oe.y = a.y;
            oe.is_character = false;
        }
        out.entities.push_back(std::move(oe));
    }
}

} // namespace crsim
