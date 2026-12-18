// Ported from crforge core/src/main/java/org/crforge/core/battle/projectile/{CaptureHost,CaptureRun,ExecutionerRun,ProjectileAmounts,ProjectileBinding,ProjectileChain,ProjectileData,ProjectileEntity,ProjectileFlight,ProjectileGroup,ProjectileLauncher,RollingRun}.java
// and core/src/main/java/org/crforge/core/battle/unit/{AreaDamageType,AreaEffectBinding,AreaEffectData,AreaEffectEntity,ProjectileDeflection,BattleWorld}.java
// @ c82e2d0f (https://github.com/voonhous/crforge)

#include "crsim/projectile_area.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace crsim {

namespace {

inline bool iequals_ascii(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        unsigned char ca = static_cast<unsigned char>(a[i]);
        unsigned char cb = static_cast<unsigned char>(b[i]);
        if (std::tolower(ca) != std::tolower(cb)) return false;
    }
    return true;
}

inline int32_t nearest_offset(int32_t centre, int32_t at, int32_t half) noexcept {
    int32_t hi = wrap_add(at, half);
    int32_t lo = wrap_sub(at, half);
    int32_t nearest = centre < hi ? centre : hi;
    nearest = centre > lo ? nearest : lo;
    return wrap_sub(nearest, centre);
}

template <typename LessFn>
inline void stable_insertion_sort(int32_t* arr, int32_t n, LessFn&& less) noexcept {
    for (int32_t i = 1; i < n; ++i) {
        int32_t key = arr[i];
        int32_t j = i - 1;
        while (j >= 0 && less(key, arr[j])) {
            arr[j + 1] = arr[j];
            --j;
        }
        arr[j + 1] = key;
    }
}

inline int32_t call_next_hit_id(const ProjectileHostOps& ops) noexcept {
    return ops.next_hit_id_fn != nullptr ? ops.next_hit_id_fn(ops.ctx) : 0;
}

inline int32_t call_next_group_id(const ProjectileHostOps& ops) noexcept {
    return ops.next_projectile_group_id_fn != nullptr ? ops.next_projectile_group_id_fn(ops.ctx) : 0;
}

inline TargetView* call_target_view(const ProjectileHostOps& ops, int32_t id) noexcept {
    if (id == INVALID_ENTITY_ID || ops.get_target_view_fn == nullptr) return nullptr;
    return ops.get_target_view_fn(ops.ctx, id);
}

inline HitPoints* call_hit_points(const ProjectileHostOps& ops, int32_t id) noexcept {
    if (id == INVALID_ENTITY_ID || ops.get_hit_points_fn == nullptr) return nullptr;
    return ops.get_hit_points_fn(ops.ctx, id);
}

inline ProjectileGroupState* call_group(const ProjectileHostOps& ops, int32_t pool_idx) noexcept {
    if (pool_idx < 0 || ops.get_group_fn == nullptr) return nullptr;
    return ops.get_group_fn(ops.ctx, pool_idx);
}

inline ProjectileChainState* call_chain(const ProjectileHostOps& ops, int32_t pool_idx) noexcept {
    if (pool_idx < 0 || ops.get_chain_fn == nullptr) return nullptr;
    return ops.get_chain_fn(ops.ctx, pool_idx);
}

inline AreaEffectState* call_area(const ProjectileHostOps& ops, int32_t area_id) noexcept {
    if (area_id == INVALID_ENTITY_ID || ops.get_area_effect_fn == nullptr) return nullptr;
    return ops.get_area_effect_fn(ops.ctx, area_id);
}

inline int32_t call_listened_damage(
    ProjectileState& p, const ProjectileHostOps& ops,
    int32_t dmg, int32_t hit_id, bool crown_tower, int32_t target_id) noexcept {
    if (ops.listened_damage_fn != nullptr) {
        return ops.listened_damage_fn(ops.ctx, p, dmg, hit_id, crown_tower, target_id);
    }
    return dmg;
}

inline int32_t attracted_hook_speed(int32_t target_speed, int32_t step, int32_t floor_val) noexcept {
    int32_t eff = target_speed > floor_val ? target_speed : floor_val;
    return fixed::div(wrap_mul(eff, step), PROJ_PERCENT);
}

} // namespace

// ============================================================================
// Pure Helpers
// ============================================================================

// Ported from ProjectileEntity.java#battleColumns @ c82e2d0f
bool projectile_battle_columns_equal(const ProjectileRow& a, const ProjectileRow& b) noexcept {
    return a.rarity_id == b.rarity_id
        && a.speed == b.speed
        && a.gravity == b.gravity
        && a.homing_time_ms == b.homing_time_ms
        && a.homing_min_distance == b.homing_min_distance
        && a.damage == b.damage
        && a.crown_tower_damage_percent == b.crown_tower_damage_percent
        && a.damage_mode == b.damage_mode
        && a.radius == b.radius
        && a.radius_y == b.radius_y
        && a.projectile_radius == b.projectile_radius
        && a.projectile_radius_y == b.projectile_radius_y
        && a.projectile_range == b.projectile_range
        && a.projectile_start_extra_radius == b.projectile_start_extra_radius
        && a.min_distance == b.min_distance
        && a.pushback == b.pushback
        && a.spawn_character_unit_id == b.spawn_character_unit_id
        && a.spawn_character_count == b.spawn_character_count
        && a.spawn_character_deploy_time_ms == b.spawn_character_deploy_time_ms
        && a.deflected_character_spawn_unit_id == b.deflected_character_spawn_unit_id
        && a.spawn_projectile_id == b.spawn_projectile_id
        && a.spawn_chain == b.spawn_chain
        // on_starting_action_id intentionally excluded (exact crforge rule)
        && a.constant_height == b.constant_height
        && a.target_buff_id == b.target_buff_id
        && a.buff_time_ms == b.buff_time_ms
        && a.buff_time_increase_per_level == b.buff_time_increase_per_level
        && a.maximum_targets == b.maximum_targets
        && a.spawn_count == b.spawn_count
        && a.spawn_radius == b.spawn_radius
        && a.chained_hit_radius == b.chained_hit_radius
        && a.chained_hit_count == b.chained_hit_count
        && a.pingpong_visual_time_ms == b.pingpong_visual_time_ms
        && a.random_delay_ms == b.random_delay_ms
        && a.on_hit_target_action_id == b.on_hit_target_action_id
        && a.on_target_reached_action_id == b.on_target_reached_action_id
        && a.spawn_area_effect_id == b.spawn_area_effect_id
        && a.drag_back_speed == b.drag_back_speed
        && a.drag_self_speed == b.drag_self_speed
        && a.drag_margin == b.drag_margin
        && a.deflect_behaviour == b.deflect_behaviour
        && a.deflect_radius == b.deflect_radius
        && a.action_on_deflector_id == b.action_on_deflector_id
        && a.custom_deflect_action_id == b.custom_deflect_action_id
        && a.initial_collision_check_filter_id == b.initial_collision_check_filter_id
        && a.homing == b.homing
        && a.aoe_to_air == b.aoe_to_air
        && a.aoe_to_ground == b.aoe_to_ground
        && a.only_enemies == b.only_enemies
        && a.check_collisions == b.check_collisions
        && a.consider_z_distance == b.consider_z_distance
        && a.always_apply_pushback == b.always_apply_pushback
        && a.circle_scatter == b.circle_scatter
        && a.line_scatter == b.line_scatter
        && a.spawn_const_priority == b.spawn_const_priority
        && a.pushback_all == b.pushback_all
        && a.chain_is_new_projectile == b.chain_is_new_projectile
        && a.apply_buff_before_damage == b.apply_buff_before_damage
        && a.apply_buff_even_if_immune_to_damage == b.apply_buff_even_if_immune_to_damage
        && a.only_own_troops == b.only_own_troops
        && a.ignore_reflected_attack == b.ignore_reflected_attack
        && a.drag_back_as_attractor == b.drag_back_as_attractor
        && a.allow_reset_target == b.allow_reset_target
        && a.deflect_group == b.deflect_group
        && a.use_custom_movement == b.use_custom_movement
        && a.spawn_axis_y == b.spawn_axis_y;
}

// Ported from BuffComponent.java#damagePerSecond @ c82e2d0f
int32_t buff_damage_per_second(
    const BuffRow& buff, int32_t packed_level, const ScalingGlobals& globals) noexcept {
    const RarityTable& rarity = rarity_table_for_id(buff.rarity_id);
    int32_t value = LevelScaling::scale(
        globals, buff.damage_per_second, packed_level, ScalingMode::CARD_DAMAGE, &rarity);
    int32_t frequency = buff.hit_frequency;
    if (frequency >= 1 && frequency <= 1000) {
        int32_t step = fixed::div(1000, frequency & 0xffff);
        value = wrap_mul(fixed::div(value, step), step);
    }
    return value;
}

// ============================================================================
// ProjectileAmounts
// Ported from ProjectileAmounts.java @ c82e2d0f
// ============================================================================

int32_t ProjectileAmounts::damage(
    const ScalingGlobals& globals,
    const ProjectileRow& row,
    int32_t packed_level,
    const RarityTable* rarity_override) {
    const RarityTable* rarity = rarity_override != nullptr
        ? rarity_override
        : &rarity_table_for_id(row.rarity_id);
    return LevelScaling::scale(
        globals, row.damage, packed_level, scaling_mode_from_table(row.damage_mode), rarity);
}

int32_t ProjectileAmounts::tower_damage(
    const ScalingGlobals& globals,
    const ProjectileRow& row,
    int32_t packed_level,
    const RarityTable* rarity_override) {
    return DirectHit::crown_tower_damage(
        row.crown_tower_damage_percent,
        damage(globals, row, packed_level, rarity_override));
}

// ============================================================================
// ProjectileState Pure Methods
// Ported from ProjectileEntity.java @ c82e2d0f
// ============================================================================

void ProjectileState::aim(
    const ProjectileRow& row, int32_t origin_x, int32_t origin_y, int32_t hx, int32_t hy) noexcept {
    aim_x = hx;
    aim_y = hy;
    if (!row.homing_like() && row.projectile_range < 1) {
        return;
    }
    Vec2i vec{wrap_sub(hx, origin_x), wrap_sub(hy, origin_y)};
    fixed::normalize(vec, row.projectile_range);
    target_id = INVALID_ENTITY_ID;
    aim_x = wrap_add(origin_x, vec.x);
    aim_y = wrap_add(origin_y, vec.y);
}

int32_t ProjectileState::undeflected_damage(
    const GameTables& tables, const ScalingGlobals& globals) const {
    const ProjectileRow& row = tables.projectiles[static_cast<size_t>(row_index)];
    return ProjectileAmounts::damage(globals, row, packed_level);
}

int32_t ProjectileState::undeflected_tower_damage(
    const GameTables& tables, const ScalingGlobals& globals) const {
    const ProjectileRow& row = tables.projectiles[static_cast<size_t>(row_index)];
    return ProjectileAmounts::tower_damage(globals, row, packed_level);
}

int32_t ProjectileState::damage(
    const GameTables& tables, const ScalingGlobals& globals) const {
    int32_t dmg = undeflected_damage(tables, globals);
    if (deflections >= 1) {
        dmg = fixed::div(wrap_mul(tables.global_config.deflected_prj_units_dmg_mul, dmg), PROJ_PERCENT);
    }
    return dmg;
}

int32_t ProjectileState::tower_damage(
    const GameTables& tables, const ScalingGlobals& globals) const {
    const ProjectileRow& row = tables.projectiles[static_cast<size_t>(row_index)];
    int32_t dmg = undeflected_tower_damage(tables, globals);
    if (deflections >= 1) {
        bool spell = (row.deflect_behaviour & PROJ_USE_SPELLS_TOWER_DAMAGE_MUL) != 0;
        int32_t mul = spell
            ? tables.global_config.deflected_spell_towers_dmg_mul
            : tables.global_config.deflected_prj_towers_dmg_mul;
        dmg = fixed::div(wrap_mul(mul, dmg), PROJ_PERCENT);
    }
    return dmg;
}

void ProjectileState::change_projectile_data(const GameTables& tables, int32_t next_row_index) {
    if (next_row_index < 0 || static_cast<size_t>(next_row_index) >= tables.projectiles.size()) {
        throw std::logic_error("invalid projectile row index in change_projectile_data");
    }
    const ProjectileRow& cur = tables.projectiles[static_cast<size_t>(row_index)];
    const ProjectileRow& next = tables.projectiles[static_cast<size_t>(next_row_index)];
    if (!projectile_battle_columns_equal(cur, next)) {
        throw std::logic_error("projectile swap rejected: battle columns differ");
    }
    row_index = next_row_index;
}

void ProjectileState::make_area_owner(
    const CombatEntityFlags* flag_bits,
    CombatEntityView& out_view,
    TargetingState& out_owner) const noexcept {
    out_view = CombatEntityView{};
    out_view.flag_bits = flag_bits;
    out_view.id = id;
    out_view.type = KIND_PROJECTILE;
    out_view.side = side;
    out_view.x = x;
    out_view.y = y;
    out_view.z = z;
    out_owner = TargetingState{};
    out_owner.owner = &out_view;
}

void ProjectileState::entity_removed(
    int32_t removed_id,
    int32_t removed_kind,
    int32_t removed_x,
    int32_t removed_y,
    int32_t removed_z,
    const ProjectileRow& row,
    ProjectileGroupState* group_ptr) noexcept {
    if (removed_id == area_launcher_id) {
        area_launcher_id = INVALID_ENTITY_ID;
    }
    if (removed_id == area_target_id) {
        area_target_id = INVALID_ENTITY_ID;
    }
    if (group_ptr != nullptr && removed_kind == KIND_PROJECTILE) {
        group_ptr->leave(removed_id);
    }
    if (removed_kind != KIND_CHARACTER) {
        return;
    }
    if (target_id == removed_id) {
        if (row.homing != 0) {
            set_aim(removed_x, removed_y, removed_z);
        }
        target_id = INVALID_ENTITY_ID;
    }
    if (homing_target_id == removed_id) {
        forget_homing_target();
    }
    if (root_id == removed_id) {
        root_id = INVALID_ENTITY_ID;
    }
    if (owner_id == removed_id) {
        owner_id = INVALID_ENTITY_ID;
    }
}

// ============================================================================
// AreaEffectState Pure Methods
// Ported from AreaEffectEntity.java @ c82e2d0f
// ============================================================================

void AreaEffectState::init(
    const GameTables& tables,
    int32_t area_row_index,
    int32_t area_side,
    int32_t px,
    int32_t py,
    int32_t level_packed,
    int32_t parent_entity_id,
    int32_t follow_entity_id) noexcept {
    *this = AreaEffectState{};
    kind = KIND_AREA_EFFECT;
    row_index = area_row_index;
    side = area_side;
    x = px;
    y = py;
    packed_level = level_packed;
    parent_id = parent_entity_id;
    follow_id = follow_entity_id;
    cast_id = PROJ_UNMODELLED_CAST_ID;
    lifetime_override = -1;
    if (area_row_index >= 0 && static_cast<size_t>(area_row_index) < tables.area_effects.size()) {
        countdown = tables.area_effects[static_cast<size_t>(area_row_index)].life_duration_ms;
    }
}

void AreaEffectState::make_owner_view(
    const CombatEntityFlags* flag_bits,
    CombatEntityView& out_view,
    TargetingState& out_owner) const noexcept {
    out_view = CombatEntityView{};
    out_view.flag_bits = flag_bits;
    out_view.id = id;
    out_view.type = ReferenceValidator::TYPE_CONTACT;
    out_view.side = side;
    out_view.x = x;
    out_view.y = y;
    out_owner = TargetingState{};
    out_owner.owner = &out_view;
}

void AreaEffectState::entity_removed(int32_t removed_id, const AreaEffectRow& row) noexcept {
    if (parent_id == removed_id) {
        parent_id = INVALID_ENTITY_ID;
        if (row.link_to_instigator_life != 0) {
            end();
        }
    }
    if (follow_id == removed_id) {
        if (row.stay_after_parent_dies == 0) {
            end();
        }
        follow_id = INVALID_ENTITY_ID;
    }
}

// ============================================================================
// Expression Environments
// Ported from ProjectileBinding.java & AreaEffectBinding.java @ c82e2d0f
// ============================================================================

std::optional<ExprFunction> ProjectileExpressionEnv::resolve(std::string_view name) const {
    const BattleFuncEntry* entry = BattleFunctions::by_name(name);
    if (entry != nullptr) {
        if (entry->id == BF_GET_PING_PONG_PROJECTILE_DISTANCE) {
            return ExprFunction{entry->id, entry->min_args, entry->max_args};
        }
        return std::nullopt;
    }
    if (tables_ != nullptr) {
        int32_t var_idx = tables_->find_variable_by_name(name);
        if (var_idx != INVALID_ROW_INDEX) {
            return ExprFunction{PROJ_EXPR_VARIABLE_BASE + var_idx, 0, 0};
        }
    }
    return std::nullopt;
}

int32_t ProjectileExpressionEnv::call(int32_t id, const int32_t* /*args*/, int32_t /*arg_count*/) {
    if (id >= PROJ_EXPR_VARIABLE_BASE) {
        int32_t key = id - PROJ_EXPR_VARIABLE_BASE;
        int32_t def_val = 0;
        if (var_start_fn_ != nullptr) {
            def_val = var_start_fn_(var_ctx_, key);
        } else if (tables_ != nullptr && key >= 0 && static_cast<size_t>(key) < tables_->variables.size()) {
            def_val = tables_->variables[static_cast<size_t>(key)].default_value;
        }
        return (projectile_ != nullptr && var_pool_ != nullptr)
            ? var_pool_->get(projectile_->var_pool_idx, key, def_val) : def_val;
    }
    return projectile_ != nullptr ? projectile_->pingpong_distance : 0;
}

std::optional<ExprFunction> AreaEffectExpressionEnv::resolve(std::string_view name) const {
    if (iequals_ascii(name, "as_int")) {
        return ExprFunction{AREA_EXPR_AS_INT_ID, 1, 2};
    }
    const BattleFuncEntry* entry = BattleFunctions::by_name(name);
    if (entry != nullptr) {
        switch (entry->id) {
            case BF_X:
            case BF_Y:
            case BF_TEAM_INDEX:
            case BF_TEAM_Y_DIRECTION:
            case BF_MAP_WIDTH:
            case BF_RAND:
            case BF_COLLISION_RADIUS:
            case BF_IS_CONTAINED_BY_CIRCLE:
                return ExprFunction{entry->id, entry->min_args, entry->max_args};
            default:
                return std::nullopt;
        }
    }
    if (name == "self") {
        return ExprFunction{AREA_EXPR_SELF_ID, 0, 0};
    }
    if (tables_ != nullptr) {
        int32_t var_idx = tables_->find_variable_by_name(name);
        if (var_idx != INVALID_ROW_INDEX) {
            return ExprFunction{AREA_EXPR_VARIABLE_BASE + var_idx, 0, 0};
        }
    }
    return std::nullopt;
}

std::optional<int32_t> AreaEffectExpressionEnv::constant(std::string_view name) const {
    if (!name.empty() && name[0] == '#') {
        return fnv1a_32(name.substr(1));
    }
    return std::nullopt;
}

int32_t AreaEffectExpressionEnv::call(int32_t id, const int32_t* args, int32_t arg_count) {
    if (area_ == nullptr) return 0;
    if (id == BF_X) return area_->x;
    if (id == BF_Y) return area_->y;
    if (id == BF_TEAM_INDEX) return area_->side & 1;
    if (id == BF_TEAM_Y_DIRECTION) {
        return (arg_count >= 1 && args[0] == 0) ? -1 : 1;
    }
    if (id == BF_MAP_WIDTH) {
        return tile_map_ != nullptr ? wrap_mul(tile_map_->width, TileMap::CELL_UNITS) : ARENA_W;
    }
    if (id == BF_RAND) {
        return (random_ != nullptr && arg_count >= 1) ? random_->next(args[0]) : 0;
    }
    if (id == BF_COLLISION_RADIUS) {
        if (tables_ != nullptr && area_->row_index >= 0 &&
            static_cast<size_t>(area_->row_index) < tables_->area_effects.size()) {
            return area_->radius_now(tables_->area_effects[static_cast<size_t>(area_->row_index)]);
        }
        return 0;
    }
    if (id == BF_IS_CONTAINED_BY_CIRCLE) {
        if (arg_count < 3) return 0;
        int32_t r = 0;
        if (tables_ != nullptr && area_->row_index >= 0 &&
            static_cast<size_t>(area_->row_index) < tables_->area_effects.size()) {
            r = area_->radius_now(tables_->area_effects[static_cast<size_t>(area_->row_index)]);
        }
        int32_t left = wrap_sub(args[0], r);
        if (left < 0) return 0;
        int32_t sq = fixed::guarded_sum_of_squares(
            wrap_sub(args[1], area_->x), wrap_sub(args[2], area_->y));
        return sq <= wrap_mul(left, left) ? 1 : 0;
    }
    if (id == AREA_EXPR_SELF_ID) {
        return area_->id;
    }
    if (id == AREA_EXPR_AS_INT_ID) {
        if (read_context_int_fn_ == nullptr) {
            throw std::logic_error("as_int on area effect with no action context");
        }
        int32_t val = 0;
        if (arg_count >= 1 && read_context_int_fn_(context_ctx_, args[0], &val)) {
            return val;
        }
        return arg_count >= 2 ? args[1] : AREA_EXPR_AS_INT_NO_DEFAULT;
    }
    if (id >= AREA_EXPR_VARIABLE_BASE) {
        int32_t key = id - AREA_EXPR_VARIABLE_BASE;
        int32_t def_val = 0;
        if (var_start_fn_ != nullptr) {
            def_val = var_start_fn_(var_ctx_, key);
        } else if (tables_ != nullptr && key >= 0 && static_cast<size_t>(key) < tables_->variables.size()) {
            def_val = tables_->variables[static_cast<size_t>(key)].default_value;
        }
        return (area_ != nullptr && var_pool_ != nullptr)
            ? var_pool_->get(area_->var_pool_idx, key, def_val) : def_val;
    }
    throw std::logic_error("area effect expression environment does not answer function id");
}

// ============================================================================
// DeflectionIndex
// Ported from ProjectileDeflection.java @ c82e2d0f
// ============================================================================

void DeflectionIndex::index_deflectors(
    const GameTables& tables,
    const AreaEffectState* const* live_areas,
    int32_t live_area_count,
    int32_t spatial_bucket_width,
    int32_t spatial_bucket_height) noexcept {
    count = 0;
    bucket_width = spatial_bucket_width;
    bucket_height = spatial_bucket_height;
    for (int32_t i = 0; i < live_area_count && count < MAX_DEFLECTORS; ++i) {
        const AreaEffectState* ae = live_areas[i];
        if (ae == nullptr || ae->row_index < 0 ||
            static_cast<size_t>(ae->row_index) >= tables.area_effects.size()) {
            continue;
        }
        const AreaEffectRow& row = tables.area_effects[static_cast<size_t>(ae->row_index)];
        if (row.deflects_projectiles == 0) continue;
        int32_t radius = ae->deflect_radius(row);
        if (radius < 1) continue;
        int32_t ax = ae->x;
        int32_t ay = ae->y;
        entries[count++] = IndexedDeflector{
            ae->id,
            wrap_sub(ax, radius) >> SpatialIndex::BUCKET_SHIFT,
            wrap_add(ax, radius) >> SpatialIndex::BUCKET_SHIFT,
            wrap_sub(ay, radius) >> SpatialIndex::BUCKET_SHIFT,
            wrap_add(ay, radius) >> SpatialIndex::BUCKET_SHIFT
        };
    }
}

int32_t DeflectionIndex::listed_deflectors(
    const GameTables& tables,
    AreaEffectState* (*get_area_fn)(void* ctx, int32_t area_id),
    void* ctx,
    int32_t x,
    int32_t y,
    int32_t radius,
    int32_t half_height,
    AreaEffectState** out_buf,
    int32_t max_out) const noexcept {
    if (get_area_fn == nullptr || out_buf == nullptr || max_out <= 0) return 0;
    int32_t x_low  = wrap_sub(x, radius) >> SpatialIndex::BUCKET_SHIFT;
    int32_t x_high = wrap_add(x, radius) >> SpatialIndex::BUCKET_SHIFT;
    int32_t y_low  = wrap_sub(y, radius) >> SpatialIndex::BUCKET_SHIFT;
    int32_t y_high = wrap_add(y, radius) >> SpatialIndex::BUCKET_SHIFT;
    if (x_low > x_high || y_low > y_high) {
        return 0;
    }
    int32_t out_count = 0;
    for (int32_t i = 0; i < count && out_count < max_out; ++i) {
        const IndexedDeflector& idx = entries[i];
        int32_t from_x = std::max(std::max(x_low, idx.x_low), int32_t{0});
        int32_t to_x   = std::min(std::min(x_high, idx.x_high), bucket_width - 1);
        int32_t from_y = std::max(std::max(y_low, idx.y_low), int32_t{0});
        int32_t to_y   = std::min(std::min(y_high, idx.y_high), bucket_height - 1);
        if (from_x > to_x || from_y > to_y) continue;
        AreaEffectState* def = get_area_fn(ctx, idx.area_id);
        if (def == nullptr) continue;
        const AreaEffectRow& row = tables.area_effects[static_cast<size_t>(def->row_index)];
        int32_t ex = def->x;
        int32_t ey = def->y;
        int32_t er = def->deflect_radius(row);
        bool inside = (half_height != 0)
            ? shape_tests::within_box(
                ex, ey, er,
                wrap_sub(x, radius), wrap_sub(y, half_height),
                wrap_mul(2, radius), wrap_mul(2, half_height))
            : shape_tests::within_circle(ex, ey, er, x, y, radius);
        if (inside) {
            out_buf[out_count++] = def;
        }
    }
    return out_count;
}

int32_t DeflectionIndex::listed_deflector_points(
    const GameTables& tables,
    AreaEffectState* (*get_area_fn)(void* ctx, int32_t area_id),
    void* ctx,
    int32_t x,
    int32_t y,
    int32_t radius,
    Vec2i* out_points,
    int32_t max_out) const noexcept {
    if (count == 0 || out_points == nullptr || max_out <= 0) return 0;
    AreaEffectState* found[MAX_DEFLECTORS];
    int32_t n = listed_deflectors(
        tables, get_area_fn, ctx, x, y, radius, 0,
        found, max_out < MAX_DEFLECTORS ? max_out : MAX_DEFLECTORS);
    for (int32_t i = 0; i < n; ++i) {
        out_points[i] = Vec2i{found[i]->x, found[i]->y};
    }
    return n;
}

// ============================================================================
// ProjectileEntityOps
// Ported from ProjectileEntity.java @ c82e2d0f
// ============================================================================

namespace {

inline void refuse_unit_only_row(const ProjectileRow& row, const char* how) {
    if (row.pingpong_visual_time_ms >= 1) {
        throw std::logic_error(std::string("pingpong projectile ") + how + " without a unit, not modelled");
    }
    if (row.random_delay_ms >= 1) {
        throw std::logic_error(std::string("random-delay projectile ") + how + " without a unit, not modelled");
    }
}

inline void schedule_target_reached(ProjectileState& p, const ProjectileHostOps& ops) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    if (row.on_target_reached_action_id == INVALID_ROW_INDEX) return;
    if (ops.schedule_action_on_projectile_fn != nullptr) {
        ops.schedule_action_on_projectile_fn(ops.ctx, p.id, row.on_target_reached_action_id, p.id);
    }
}

inline void release_pending(ProjectileState& p, const ProjectileHostOps& ops) {
    if (p.pending_registered && p.target_id != INVALID_ENTITY_ID) {
        ProjectileEntityOps::hand_back_pending(p, ops);
    }
}

inline void turn_around_internal(
    ProjectileState& p,
    const ProjectileHostOps& ops,
    int32_t deflector_id,
    int32_t source_id,
    int32_t px,
    int32_t py) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    if (row.action_on_deflector_id != INVALID_ROW_INDEX) {
        if (ops.action_is_take_damage_fn != nullptr &&
            !ops.action_is_take_damage_fn(ops.ctx, row.action_on_deflector_id)) {
            throw std::logic_error("action_on_deflector that is not TakeDamage is not modelled");
        }
        if (ops.schedule_action_on_entity_fn != nullptr) {
            ops.schedule_action_on_entity_fn(ops.ctx, deflector_id, row.action_on_deflector_id, p.id, -1);
        }
    }
    if (row.custom_deflect_action_id != INVALID_ROW_INDEX) {
        if (ops.schedule_action_on_projectile_fn != nullptr) {
            ops.schedule_action_on_projectile_fn(ops.ctx, p.id, row.custom_deflect_action_id, deflector_id);
        }
        return;
    }
    if (row.drag_back_speed >= 1) {
        ProjectileEntityOps::finish_over_deflected(p, ops);
        return;
    }
    if (row.pingpong_visual_time_ms >= 1 && p.deflections == 0 && p.owner_id != INVALID_ENTITY_ID) {
        if (ops.pingpong_deflected_fn != nullptr) {
            ops.pingpong_deflected_fn(ops.ctx, p.owner_id, p.id);
        }
    }
    if (row.homing != 0 && p.target_id != INVALID_ENTITY_ID) {
        ProjectileEntityOps::hand_back_pending(p, ops);
    }
    p.target_id = INVALID_ENTITY_ID;
    p.root_id = INVALID_ENTITY_ID;
    ++p.deflections;
    p.pingpong_time_ms = 0;

    CombatEntityView def_view{};
    int32_t def_unit_row = INVALID_ROW_INDEX;
    int32_t def_packed_level = 0;
    int32_t def_cast_id = PROJ_UNMODELLED_CAST_ID;
    if (ops.get_entity_info_fn != nullptr) {
        ops.get_entity_info_fn(ops.ctx, deflector_id, &def_view, &def_unit_row, &def_packed_level, &def_cast_id);
    }
    p.side = def_view.side;
    p.cast_id = def_cast_id;
    ProjectileEntityOps::place(
        p, ops,
        deflector_id, deflector_id, source_id,
        p.packed_level,
        p.x, p.y, p.z,
        px, py,
        def_view.x, def_view.y);
    if (row.random_delay_ms >= 1 && ops.random != nullptr) {
        p.delay_ms = ops.random->next(row.random_delay_ms);
    }
    ProjectileEntityOps::register_pending(p, ops);
}

} // namespace

void ProjectileEntityOps::place(
    ProjectileState& p,
    const ProjectileHostOps& ops,
    int32_t launcher_id,
    int32_t root_owner_id,
    int32_t target_id,
    int32_t launcher_level,
    int32_t sx, int32_t sy, int32_t sz,
    int32_t hx, int32_t hy,
    int32_t origin_x, int32_t origin_y) {
    const GameTables& tables = *ops.tables;
    const ProjectileRow& row = tables.projectiles[static_cast<size_t>(p.row_index)];
    p.packed_level = PackedLevel::pack(launcher_level, rarity_table_for_id(row.rarity_id));
    p.x = sx;
    p.y = sy;
    p.z = sz;
    p.target_id = target_id;
    p.owner_id = launcher_id;
    p.owner_id_kept = launcher_id;
    p.root_id = root_owner_id;
    p.spawn_chain = row.spawn_chain;

    bool aims_from_itself =
        p.deflections >= 1
        && (row.homing_like() || row.projectile_range >= 1)
        && (row.deflect_behaviour & PROJ_INVERT_DIRECTION) == 0
        && row.pingpong_visual_time_ms < 1
        && row.check_collisions == 0;
    if (aims_from_itself) {
        p.aim(row, sx, sy, hx, hy);
    } else if (p.deflections >= 1) {
        p.aim_x = hx;
        p.aim_y = hy;
    } else {
        p.aim(row, origin_x, origin_y, hx, hy);
    }
    p.start_x = p.x;
    p.start_y = p.y;
    p.start_z = p.z;

    if (target_id != INVALID_ENTITY_ID && row.homing_time_ms >= 1) {
        TargetView* tv = call_target_view(ops, target_id);
        if (tv != nullptr && tv->entity != nullptr) {
            int32_t dx = wrap_sub(tv->x(), p.start_x);
            int32_t dy = wrap_sub(tv->y(), p.start_y);
            if (fixed::guarded_distance(dx, dy) > row.homing_min_distance) {
                p.homing_target_id = target_id;
                p.homing_time_ms = row.homing_time_ms;
            }
        }
    }
    if (row.min_distance != 0 && (p.deflections < 1 || aims_from_itself)) {
        Vec2i vec{wrap_sub(p.aim_x, p.start_x), wrap_sub(p.aim_y, p.start_y)};
        if (fixed::guarded_distance(vec.x, vec.y) < row.min_distance) {
            fixed::normalize(vec, row.min_distance);
            p.aim_x = wrap_add(p.start_x, vec.x);
            p.aim_y = wrap_add(p.start_y, vec.y);
        }
    }
    const ProjectileRow* spawned =
        row.spawn_projectile_id != INVALID_ROW_INDEX
            ? &tables.projectiles[static_cast<size_t>(row.spawn_projectile_id)]
            : nullptr;
    if (row.homing_like()) {
        p.aim_z = p.start_z;
    } else if (spawned != nullptr && spawned->homing_like()) {
        p.aim_z = spawned->projectile_radius_y == 0
            ? spawned->projectile_radius
            : std::min(spawned->projectile_radius, spawned->projectile_radius_y);
    } else if ((spawned != nullptr || p.spawned_by_impact) && p.group_id == 0) {
        p.group_id = call_next_group_id(ops);
    }
    if (row.constant_height != 0) {
        p.z = row.constant_height;
        p.start_z = p.z;
        p.aim_z = p.z;
    }
    if (row.chained_hit_radius >= 1) {
        ++p.chained_hits;
        if (p.target_id != INVALID_ENTITY_ID && ops.id_list_pool != nullptr) {
            ops.id_list_pool->add(p.hit_ids_idx, p.target_id);
        }
    }
    TargetView* live_tv = call_target_view(ops, p.target_id);
    bool homing_now = (live_tv != nullptr && live_tv->entity != nullptr && row.homing != 0);
    int32_t dx = wrap_sub(homing_now ? live_tv->x() : p.aim_x, p.x);
    int32_t dy = wrap_sub(homing_now ? live_tv->y() : p.aim_y, p.y);
    p.facing = fixed::guarded_distance(dx, dy) >= 1 ? fixed::angle_of_vector(dx, dy) : 0;
    if (p.homing_time_ms >= 1) {
        p.start_x = origin_x;
        p.start_y = origin_y;
    }
}

void ProjectileEntityOps::launch(
    ProjectileState& p,
    const ProjectileHostOps& ops,
    int32_t launcher_id,
    int32_t target_id,
    int32_t sx, int32_t sy, int32_t sz,
    int32_t hx, int32_t hy) {
    CombatEntityView lview{};
    int32_t lunit = INVALID_ROW_INDEX;
    int32_t llevel = 0;
    int32_t lcast = PROJ_UNMODELLED_CAST_ID;
    if (ops.get_entity_info_fn != nullptr) {
        ops.get_entity_info_fn(ops.ctx, launcher_id, &lview, &lunit, &llevel, &lcast);
    }
    place(p, ops, launcher_id, launcher_id, target_id, llevel, sx, sy, sz, hx, hy, lview.x, lview.y);
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    if (row.random_delay_ms >= 1 && ops.random != nullptr) {
        p.delay_ms = ops.random->next(row.random_delay_ms);
    }
    if (row.pingpong_visual_time_ms >= 1) {
        int32_t step_ms = PROJ_STEP_MS;
        if (ops.hold_projectile_fn != nullptr) {
            ops.hold_projectile_fn(ops.ctx, launcher_id, p.id, row.pingpong_visual_time_ms, &step_ms);
        }
        p.pingpong_step_ms = step_ms;
    } else if (row.drag_back_speed >= 1) {
        if (ops.hold_projectile_fn != nullptr) {
            ops.hold_projectile_fn(ops.ctx, launcher_id, p.id, 0, nullptr);
        }
    }
}

void ProjectileEntityOps::launch_from_unit(
    ProjectileState& p,
    const ProjectileHostOps& ops,
    int32_t unit_id,
    int32_t play,
    int32_t sx, int32_t sy, int32_t sz,
    int32_t hx, int32_t hy) {
    launch(p, ops, unit_id, INVALID_ENTITY_ID, sx, sy, sz, hx, hy);
    p.deploy_index = play;
}

void ProjectileEntityOps::cast(
    ProjectileState& p,
    const ProjectileHostOps& ops,
    int32_t king_id,
    int32_t card_level,
    int32_t sx, int32_t sy, int32_t sz,
    int32_t hx, int32_t hy,
    int32_t delay_ms,
    int32_t play) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    refuse_unit_only_row(row, "cast");
    place(p, ops, king_id, king_id, INVALID_ENTITY_ID, card_level, sx, sy, sz, hx, hy, sx, sy);
    p.delay_ms = delay_ms;
    p.deploy_index = play;
}

void ProjectileEntityOps::cast_mirrored(
    ProjectileState& p,
    const ProjectileHostOps& ops,
    const ProjectileState& source,
    int32_t hx, int32_t hy) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    refuse_unit_only_row(row, "thrown by a mirrored extra spell");
    const int32_t eff_owner = (source.owner_id != INVALID_ENTITY_ID)
        ? source.owner_id
        : ((source.root_id != INVALID_ENTITY_ID) ? source.root_id : source.id);
    place(
        p, ops,
        eff_owner, eff_owner, INVALID_ENTITY_ID,
        source.packed_level,
        source.x, source.y, source.z,
        hx, hy,
        source.x, source.y);
    p.delay_ms = 0;
    p.deploy_index = source.deploy_index;
}

void ProjectileEntityOps::launch_across(
    ProjectileState& p,
    const ProjectileHostOps& ops,
    const ProjectileState& source,
    int32_t sx, int32_t sy,
    int32_t hx, int32_t hy) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    refuse_unit_only_row(row, "shot by a projectile");
    // Exact fallback matching ProjectileEntity.java:535-541 comment ("so the shooter would be its root"):
    // preserves 100% parity whenever source.root_id is set, and never aborts on unmodeled deflected/rootless sources.
    const int32_t eff_root = (source.root_id != INVALID_ENTITY_ID)
        ? source.root_id
        : ((source.owner_id != INVALID_ENTITY_ID) ? source.owner_id : source.id);
    place(
        p, ops,
        INVALID_ENTITY_ID, eff_root, INVALID_ENTITY_ID,
        source.packed_level,
        sx, sy, 0,
        hx, hy,
        source.x, source.y);
    p.delay_ms = 0;
    p.deploy_index = source.deploy_index;
}

void ProjectileEntityOps::launch_from_area(
    ProjectileState& p,
    const ProjectileHostOps& ops,
    const AreaEffectState& area,
    int32_t target_id,
    int32_t sx, int32_t sy, int32_t sz,
    int32_t hx, int32_t hy) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    refuse_unit_only_row(row, "launched by an area effect");
    place(
        p, ops,
        INVALID_ENTITY_ID, INVALID_ENTITY_ID, target_id,
        area.packed_level,
        sx, sy, sz,
        hx, hy,
        area.x, area.y);
    p.area_launcher_id = area.id;
}

void ProjectileEntityOps::launch_at_signal(
    ProjectileState& p,
    const ProjectileHostOps& ops,
    int32_t launcher_id,
    const AreaEffectState& signal,
    int32_t sx, int32_t sy, int32_t sz) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    refuse_unit_only_row(row, "fired at a signal");
    if (row.homing != 0 || row.homing_time_ms >= 1 || row.drag_back_speed >= 1) {
        throw std::logic_error("homing or hooking projectile fired at a signal is not modelled");
    }
    CombatEntityView lview{};
    int32_t lunit = INVALID_ROW_INDEX;
    int32_t llevel = 0;
    int32_t lcast = PROJ_UNMODELLED_CAST_ID;
    if (ops.get_entity_info_fn != nullptr) {
        ops.get_entity_info_fn(ops.ctx, launcher_id, &lview, &lunit, &llevel, &lcast);
    }
    place(
        p, ops,
        launcher_id, launcher_id, INVALID_ENTITY_ID,
        llevel,
        sx, sy, sz,
        signal.x, signal.y,
        lview.x, lview.y);
    p.area_target_id = signal.id;
}

void ProjectileEntityOps::drop_onto(
    ProjectileState& p,
    const ProjectileHostOps& ops,
    const AreaEffectState& area,
    int32_t sz,
    int32_t speed) {
    launch_from_area(p, ops, area, INVALID_ENTITY_ID, area.x, area.y, sz, area.x, area.y);
    p.area_target_id = area.id;
    p.speed_override = speed;
    p.cast_id = area.cast_id;
}

void ProjectileEntityOps::launch_spawned(
    ProjectileState& p,
    const ProjectileHostOps& ops,
    const ProjectileState& parent,
    int32_t hx, int32_t hy) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    const ProjectileRow& parent_row = ops.tables->projectiles[static_cast<size_t>(parent.row_index)];
    refuse_unit_only_row(row, "spawned");
    p.spawned_by_impact = true;
    if (parent_row.chain_is_new_projectile == 0) {
        p.group_id = parent.group_id;
    }
    place(
        p, ops,
        INVALID_ENTITY_ID, parent.root_id, INVALID_ENTITY_ID,
        parent.packed_level,
        parent.x, parent.y, parent.aim_z,
        hx, hy,
        parent.x, parent.y);
    p.spawn_chain = parent.spawn_chain - 1;
    p.deploy_index = parent.deploy_index;
    p.cast_id = parent.cast_id;
}

void ProjectileEntityOps::join_chain(
    ProjectileState& p,
    ProjectileChainState& chain,
    int32_t chain_pool_idx,
    int32_t rx, int32_t ry) noexcept {
    p.chain_pool_idx = chain_pool_idx;
    p.ring_x = rx;
    p.ring_y = ry;
    chain.mark_ring_points();
}

void ProjectileEntityOps::join_group(
    ProjectileState& p,
    ProjectileGroupState& group,
    int32_t group_pool_idx) noexcept {
    p.group_pool_idx = group_pool_idx;
    group.join(p.id);
}

void ProjectileEntityOps::hop(
    ProjectileState& p,
    const ProjectileHostOps& ops,
    int32_t next_target_id) {
    int32_t hx = wrap_sub(wrap_mul(2, p.aim_x), p.start_x);
    int32_t hy = wrap_sub(wrap_mul(2, p.aim_y), p.start_y);
    p.target_id = INVALID_ENTITY_ID;
    bool orphaned = (p.owner_id == INVALID_ENTITY_ID);
    place(p, ops, p.owner_id, p.root_id, next_target_id, p.packed_level, p.x, p.y, p.aim_z, hx, hy, p.x, p.y);
    if (orphaned) {
        p.owner_id_kept = p.id;
    }
    register_pending(p, ops);
    p.released = false;
    p.delay_ms = PROJ_HOP_DELAY_MS;
}

void ProjectileEntityOps::deflect(
    ProjectileState& p,
    const ProjectileHostOps& ops,
    int32_t deflector_id,
    int32_t source_id) {
    TargetView* sv = call_target_view(ops, source_id);
    int32_t px = (sv != nullptr && sv->entity != nullptr) ? sv->x() : 0;
    int32_t py = (sv != nullptr && sv->entity != nullptr) ? sv->y() : 0;
    turn_around_internal(p, ops, deflector_id, source_id, px, py);
}

void ProjectileEntityOps::deflect_at(
    ProjectileState& p,
    const ProjectileHostOps& ops,
    int32_t deflector_id,
    int32_t px, int32_t py) {
    turn_around_internal(p, ops, deflector_id, INVALID_ENTITY_ID, px, py);
}

void ProjectileEntityOps::release(ProjectileState& p, const ProjectileHostOps& ops) {
    p.released = true;
    schedule_target_reached(p, ops);
    release_pending(p, ops);
}

void ProjectileEntityOps::finish_over_deflected(ProjectileState& p, const ProjectileHostOps& ops) {
    release(p, ops);
}

void ProjectileEntityOps::finish_rootless(ProjectileState& p, const ProjectileHostOps& ops) {
    if (p.released) return;
    p.released = true;
    release_pending(p, ops);
}

void ProjectileEntityOps::finish_on_collision(ProjectileState& p, const ProjectileHostOps& ops) {
    p.released = true;
    schedule_target_reached(p, ops);
    release_pending(p, ops);
}

void ProjectileEntityOps::on_registered(ProjectileState& p, const ProjectileHostOps& ops) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    if (row.on_starting_action_id != INVALID_ROW_INDEX && ops.schedule_action_on_projectile_fn != nullptr) {
        ops.schedule_action_on_projectile_fn(ops.ctx, p.id, row.on_starting_action_id, p.id);
    }
    register_pending(p, ops);
}

void ProjectileEntityOps::register_pending(ProjectileState& p, const ProjectileHostOps& ops) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    if (row.homing == 0 || p.target_id == INVALID_ENTITY_ID) return;
    TargetView* tv = call_target_view(ops, p.target_id);
    if (tv == nullptr || tv->entity == nullptr) return;
    int32_t distance = fixed::guarded_distance(wrap_sub(p.x, tv->x()), wrap_sub(p.y, tv->y()));
    int32_t flight_ms = fixed::div_or_zero(wrap_mul(distance, PROJ_STEP_MS), row.speed);
    int32_t amount = tv->crown_tower_target
        ? p.tower_damage(*ops.tables, ops.scaling_globals)
        : p.damage(*ops.tables, ops.scaling_globals);
    if (ops.add_pending_damage_fn != nullptr) {
        ops.add_pending_damage_fn(ops.ctx, p.target_id, amount, flight_ms);
    }
    p.pending_registered = true;
}

void ProjectileEntityOps::hand_back_pending(ProjectileState& p, const ProjectileHostOps& ops) {
    TargetView* tv = call_target_view(ops, p.target_id);
    if (tv != nullptr && ops.add_pending_damage_fn != nullptr) {
        int32_t amount = tv->crown_tower_target
            ? p.tower_damage(*ops.tables, ops.scaling_globals)
            : p.damage(*ops.tables, ops.scaling_globals);
        ops.add_pending_damage_fn(ops.ctx, p.target_id, wrap_neg(amount), -1);
    }
    p.pending_registered = false;
}

int32_t ProjectileEntityOps::registered_pending_amount(
    const ProjectileState& p, const ProjectileHostOps& ops) {
    if (!p.pending_registered || p.target_id == INVALID_ENTITY_ID) return 0;
    TargetView* tv = call_target_view(ops, p.target_id);
    if (tv == nullptr) return 0;
    return tv->crown_tower_target
        ? p.tower_damage(*ops.tables, ops.scaling_globals)
        : p.damage(*ops.tables, ops.scaling_globals);
}

void ProjectileEntityOps::projectile_deflected_action(
    ProjectileState& p,
    const ProjectileHostOps& ops,
    int32_t deflector_id,
    int32_t deflector_side) {
    int32_t before = p.deflections;
    ++p.deflections;
    p.side = deflector_side;
    p.cast_id = PROJ_UNMODELLED_CAST_ID;
    if (ops.on_projectile_self_deflected_fn != nullptr) {
        ops.on_projectile_self_deflected_fn(ops.ctx, p, deflector_id);
    }
    if (before >= ops.tables->global_config.max_deflection_times) {
        release(p, ops);
    }
}

// ============================================================================
// ProjectileFlight
// Ported from ProjectileFlight.java & BattleWorld.java @ c82e2d0f
// ============================================================================

namespace {

inline void snap_to_target(ProjectileState& p, const ProjectileHostOps& ops) noexcept {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    if (row.homing == 0 || p.target_id == INVALID_ENTITY_ID) return;
    TargetView* tv = call_target_view(ops, p.target_id);
    if (tv == nullptr || tv->entity == nullptr) return;
    p.set_aim(tv->x(), tv->y(), tv->z());
}

inline void advance_projectile(
    ProjectileState& p, const ProjectileHostOps& ops, int32_t remaining, int32_t speed) noexcept {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    int32_t nx = wrap_add(fixed::div_or_zero(wrap_mul(wrap_sub(p.aim_x, p.x), speed), remaining), p.x);
    int32_t ny = wrap_add(fixed::div_or_zero(wrap_mul(wrap_sub(p.aim_y, p.y), speed), remaining), p.y);
    if (row.consider_z_distance != 0) {
        int32_t nz = wrap_add(fixed::div_or_zero(wrap_mul(wrap_sub(p.aim_z, p.z), speed), remaining), p.z);
        p.move_to(nx, ny, nz);
        return;
    }
    p.move_to(nx, ny, ProjectileFlight::arc_height(p, ops, nx, ny));
}

inline void sweep_projectile(ProjectileState& p, const ProjectileHostOps& ops) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    int32_t total = row.pingpong_visual_time_ms;
    int32_t before = p.pingpong_time_ms;
    int32_t half = total >> 1;
    int32_t after = wrap_add(before, p.pingpong_step_ms);
    p.pingpong_time_ms = after;
    if (after >= half && before < half) {
        if (ops.id_list_pool != nullptr) {
            ops.id_list_pool->clear_list(p.hit_ids_idx);
        }
        return;
    }
    int32_t ox = p.x;
    int32_t oy = p.y;
    int32_t sine = fixed::sine1024(fixed::div(wrap_mul(after, 180), total));
    int32_t nx = wrap_add(p.start_x, shift_toward_zero_1024(wrap_mul(sine, wrap_sub(p.aim_x, p.start_x))));
    int32_t ny = wrap_add(p.start_y, shift_toward_zero_1024(wrap_mul(sine, wrap_sub(p.aim_y, p.start_y))));
    p.pingpong_distance = fixed::isqrt(
        fixed::guarded_sum_of_squares(wrap_sub(ox, p.start_x), wrap_sub(oy, p.start_y)));
    if (row.homing_like()) {
        ProjectileFlight::cell_pass(p, ops, ox, oy, 0);
    }
    p.move_to(nx, ny, p.z);
}

inline void drag_owner_step(ProjectileState& p, const ProjectileHostOps& ops) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    TargetView* owner_tv = call_target_view(ops, p.owner_id);
    if (owner_tv == nullptr || owner_tv->entity == nullptr) return;
    TargetView* target_tv = call_target_view(ops, p.target_id);
    int32_t ox = owner_tv->x();
    int32_t oy = owner_tv->y();
    int32_t gap = fixed::guarded_distance(wrap_sub(p.x, ox), wrap_sub(p.y, oy));
    int32_t reach = owner_tv->radius();
    if (target_tv != nullptr && target_tv->entity != nullptr) {
        reach = wrap_add(reach, target_tv->radius());
    }
    if (gap <= reach) {
        ProjectileEntityOps::release(p, ops);
        if (ops.hook_request_state_fn != nullptr) {
            ops.hook_request_state_fn(ops.ctx, p, p.owner_id, entity_state::MOVING);
        }
        return;
    }
    int32_t step = row.drag_back_speed;
    if (target_tv != nullptr && row.drag_back_as_attractor != 0) {
        if (target_tv->building()) {
            step = row.drag_self_speed;
        } else {
            int32_t tspeed = ops.get_unit_speed_fn != nullptr
                ? ops.get_unit_speed_fn(ops.ctx, p.target_id) : 0;
            step = attracted_hook_speed(tspeed, step, MIN_HOOK_SPEED_FLOOR);
        }
    }
    int32_t nx = wrap_add(fixed::div_or_zero(wrap_mul(step, wrap_sub(p.x, ox)), gap), ox);
    int32_t ny = wrap_add(fixed::div_or_zero(wrap_mul(step, wrap_sub(p.y, oy)), gap), oy);
    if (ops.hook_drag_to_fn != nullptr) {
        ops.hook_drag_to_fn(ops.ctx, p.owner_id, nx, ny);
    }
}

struct ProjectileAreaImpactCtx {
    ProjectileState* p = nullptr;
    const ProjectileHostOps* ops = nullptr;
};

bool proj_area_untouchable_cb(void* raw_ctx, const TargetView& victim) {
    auto* c = static_cast<ProjectileAreaImpactCtx*>(raw_ctx);
    if (c->ops->is_passed_by_area_collection_fn != nullptr && victim.entity != nullptr) {
        return c->ops->is_passed_by_area_collection_fn(c->ops->ctx, victim.id());
    }
    return false;
}

DamageResult proj_area_damage_cb(void* raw_ctx, TargetView& victim, int32_t dealt, int32_t hit_id) {
    auto* c = static_cast<ProjectileAreaImpactCtx*>(raw_ctx);
    if (c->ops->deal_projectile_area_damage_fn != nullptr && victim.entity != nullptr) {
        return c->ops->deal_projectile_area_damage_fn(c->ops->ctx, *c->p, victim.id(), dealt, hit_id);
    }
    return DamageResult::nothing();
}

bool proj_area_push_cb(void* raw_ctx, TargetView& victim, int32_t from_x, int32_t from_y, int32_t distance) {
    auto* c = static_cast<ProjectileAreaImpactCtx*>(raw_ctx);
    if (c->ops->push_by_area_fn != nullptr && victim.entity != nullptr) {
        return c->ops->push_by_area_fn(c->ops->ctx, victim.id(), from_x, from_y, distance);
    }
    return false;
}

void impact_projectile_internal(ProjectileState& p, const ProjectileHostOps& ops);

void area_impact_internal(
    ProjectileState& p,
    const ProjectileHostOps& ops,
    int32_t px, int32_t py,
    int32_t damage, int32_t tower_damage, int32_t hit_id) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    if (row.homing_like()) {
        if (row.pingpong_visual_time_ms < 1) {
            ProjectileFlight::cell_pass(p, ops, p.aim_x, p.aim_y, 0);
        }
        return;
    }
    if (damage <= 0 && !(row.pushback > 0 && row.always_apply_pushback != 0)) {
        return;
    }
    TargetView* entities[MAX_ENTITIES];
    int32_t entity_count = 0;
    if (ops.list_present_targets_fn != nullptr) {
        entity_count = ops.list_present_targets_fn(ops.ctx, entities, MAX_ENTITIES);
    }
    AreaDamageSpec area{};
    area.x = px;
    area.y = py;
    area.radius = row.radius;
    area.damage = damage;
    area.tower_damage = tower_damage;
    area.hit_id = hit_id;
    area.limit = 0;
    area.own_side = (row.only_enemies == 0);
    area.hits_air = (row.aoe_to_air != 0);
    area.hits_ground = (row.aoe_to_ground != 0);
    area.split = false;
    area.push = row.pushback;
    area.push_x = px;
    area.push_y = py;

    ProjectileChainState* chain = call_chain(ops, p.chain_pool_idx);
    AreaDamageChain shared{};
    AreaDamageChain* shared_ptr = nullptr;
    if (chain != nullptr) {
        if (p.deflections != 0) {
            shared.x = 0;
            shared.y = 0;
            shared.radius = 0;
        } else {
            shared.x = chain->x;
            shared.y = chain->y;
            shared.radius = chain->radius;
        }
        if (ops.id_list_pool != nullptr && chain->hit_ids_idx >= 0) {
            const int32_t cnt = ops.id_list_pool->size(chain->hit_ids_idx);
            const int32_t* arr = ops.id_list_pool->data(chain->hit_ids_idx);
            shared.hit_id_count = cnt;
            for (int32_t i = 0; i < cnt; ++i) {
                shared.hit_ids[i] = arr[i];
            }
        } else {
            shared.hit_id_count = 0;
        }
        shared_ptr = &shared;
    }

    CombatEntityView owner_view{};
    TargetingState owner_state{};
    p.make_area_owner(ops.combat_flag_bits, owner_view, owner_state);

    ProjectileAreaImpactCtx qctx{&p, &ops};
    AreaDamageQueries queries{};
    queries.ctx = &qctx;
    queries.untouchable_fn = &proj_area_untouchable_cb;
    queries.damage_fn = &proj_area_damage_cb;
    queries.push_fn = &proj_area_push_cb;

    AreaDamageOutcome outcome{};
    AreaDamage::damage(
        owner_state,
        entities,
        entity_count,
        area,
        shared_ptr,
        ValidatorQueries::standard_1v1(),
        queries,
        ops.on_projectile_area_damaged_fn != nullptr ? &outcome : nullptr);

    if (chain != nullptr && ops.id_list_pool != nullptr) {
        ops.id_list_pool->clear_list(chain->hit_ids_idx);
        for (int32_t i = 0; i < shared.hit_id_count; ++i) {
            ops.id_list_pool->add(chain->hit_ids_idx, shared.hit_ids[i]);
        }
    }
    if (ops.on_projectile_area_damaged_fn != nullptr) {
        ops.on_projectile_area_damaged_fn(ops.ctx, p, area, outcome);
    }
}

void single_impact_internal(
    ProjectileState& p,
    const ProjectileHostOps& ops,
    const TargetView& target,
    int32_t damage, int32_t tower_damage, int32_t hit_id) {
    if (damage < 1 || !target.hit_points_present) return;
    int32_t dealt = target.crown_tower_target ? tower_damage : damage;
    int32_t dir_x = wrap_sub(p.aim_x, p.start_x);
    int32_t dir_y = wrap_sub(p.aim_y, p.start_y);
    if (ops.deal_projectile_hit_fn != nullptr) {
        ops.deal_projectile_hit_fn(ops.ctx, p, p.target_id, dealt, hit_id, dir_x, dir_y);
    }
}

void impact_projectile_internal(ProjectileState& p, const ProjectileHostOps& ops) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    int32_t hit_id = call_next_hit_id(ops);
    int32_t dmg = call_listened_damage(
        p, ops, p.damage(*ops.tables, ops.scaling_globals), hit_id, false, p.target_id);
    int32_t tdmg = call_listened_damage(
        p, ops, p.tower_damage(*ops.tables, ops.scaling_globals), hit_id, true, p.target_id);

    if (row.radius_y >= 1) {
        if (dmg >= 1 || tdmg >= 1 || row.pushback >= 1 ||
            row.target_buff_id != INVALID_ROW_INDEX || row.spawn_area_effect_id != INVALID_ROW_INDEX) {
            throw std::logic_error("box-area projectile impact with damage/push/buff/aoe is not modelled");
        }
    }

    ProjectileChainState* chain = call_chain(ops, p.chain_pool_idx);
    bool on_ring = (chain != nullptr && chain->ring_points && p.deflections == 0);
    int32_t px = on_ring ? p.ring_x : p.aim_x;
    int32_t py = on_ring ? p.ring_y : p.aim_y;

    if (row.on_hit_target_action_id != INVALID_ROW_INDEX && p.target_id != INVALID_ENTITY_ID) {
        if (ops.schedule_action_on_entity_fn != nullptr) {
            ops.schedule_action_on_entity_fn(ops.ctx, p.target_id, row.on_hit_target_action_id, p.id, -1);
        }
    }

    bool buff_first = (row.apply_buff_before_damage != 0 && row.target_buff_id != INVALID_ROW_INDEX);
    if (row.radius >= 1) {
        if (buff_first) {
            if (chain != nullptr || p.is_grouped()) {
                throw std::logic_error("grouped projectile area buff before damage is not modelled");
            }
            ProjectileFlight::projectile_area_buff(p, ops, px, py);
        }
        area_impact_internal(p, ops, px, py, dmg, tdmg, hit_id);
    } else if (p.target_id != INVALID_ENTITY_ID) {
        TargetView* tv = call_target_view(ops, p.target_id);
        if (tv != nullptr) {
            if (buff_first) {
                ProjectileFlight::projectile_target_buff(p, ops, p.target_id);
            }
            single_impact_internal(p, ops, *tv, dmg, tdmg, hit_id);
        }
    }

    if (row.homing_like()) {
        ProjectileFlight::cell_pass(p, ops, p.x, p.y, 0);
    }
    if (row.spawn_character_count >= 1 && ops.impact_spawn_characters_fn != nullptr) {
        ops.impact_spawn_characters_fn(ops.ctx, p, px, py);
    }
    if (row.spawn_area_effect_id != INVALID_ROW_INDEX && ops.impact_spawn_area_effect_fn != nullptr) {
        ops.impact_spawn_area_effect_fn(ops.ctx, p, px, py);
    }
    if (row.spawn_projectile_id != INVALID_ROW_INDEX && p.spawn_chain >= 1) {
        ProjectileFlight::impact_projectile(p, ops);
    }
    if (row.chained_hit_radius >= 1 && p.chained_hits < row.chained_hit_count) {
        int32_t next_id = ProjectileFlight::chain_target(p, ops);
        if (next_id != INVALID_ENTITY_ID) {
            ProjectileEntityOps::hop(p, ops, next_id);
        }
    }
}

void hook_on_arrival(ProjectileState& p, const ProjectileHostOps& ops) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    TargetView* owner_tv = call_target_view(ops, p.owner_id);
    TargetView* target_tv = call_target_view(ops, p.target_id);
    if (owner_tv == nullptr || target_tv == nullptr) return;
    p.set_aim(owner_tv->x(), owner_tv->y(), p.aim_z);
    p.set_start(p.x, p.y);
    p.move_to(p.x, p.y, 0);
    p.hook();
    if (target_tv->building()) {
        if (ops.hook_request_state_fn != nullptr) {
            ops.hook_request_state_fn(ops.ctx, p, p.owner_id, entity_state::FOLLOWING_REMOVED_BUILDING);
        }
        if (ops.hook_follow_fn != nullptr) {
            ops.hook_follow_fn(ops.ctx, p.owner_id, p.id);
        }
    } else {
        if (ops.hook_put_down_fn != nullptr) {
            ops.hook_put_down_fn(ops.ctx, p, p.target_id);
        }
        if (ops.hook_request_state_fn != nullptr) {
            ops.hook_request_state_fn(ops.ctx, p, p.target_id, entity_state::FOLLOWING_REMOVED);
        }
        if (ops.hook_follow_fn != nullptr) {
            ops.hook_follow_fn(ops.ctx, p.target_id, p.id);
        }
        if (ops.hook_request_state_fn != nullptr) {
            ops.hook_request_state_fn(ops.ctx, p, p.owner_id, entity_state::COMPONENTS_DISABLED);
        }
    }
    Vec2i vec{wrap_sub(p.aim_x, p.start_x), wrap_sub(p.aim_y, p.start_y)};
    int32_t radii = wrap_add(target_tv->radius(), owner_tv->radius());
    int32_t length = fixed::guarded_distance(vec.x, vec.y);
    fixed::normalize(vec, wrap_sub(wrap_sub(length, row.drag_margin), radii));
    p.set_aim(wrap_add(vec.x, p.start_x), wrap_add(vec.y, p.start_y), p.aim_z);
    impact_projectile_internal(p, ops);
}

void arrive_projectile(ProjectileState& p, const ProjectileHostOps& ops, bool hookable) {
    if (ProjectileDeflection::arrival_pass(p, ops)) {
        return;
    }
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    if (row.check_collisions != 0) {
        ProjectileEntityOps::release(p, ops);
        return;
    }
    if (row.homing != 0 && p.target_id != INVALID_ENTITY_ID) {
        ProjectileEntityOps::hand_back_pending(p, ops);
    }
    if (row.drag_back_speed >= 1 && hookable) {
        if (p.hooked || p.target_id == INVALID_ENTITY_ID) {
            ProjectileEntityOps::release(p, ops);
            impact_projectile_internal(p, ops);
        } else {
            hook_on_arrival(p, ops);
        }
        return;
    }
    ProjectileEntityOps::release(p, ops);
    if (p.pingpong_time_ms < 1) {
        p.move_to(p.aim_x, p.aim_y, row.constant_height > 0 ? row.constant_height : 0);
    } else {
        p.move_to(p.start_x, p.start_y, 0);
        if (p.owner_id != INVALID_ENTITY_ID && ops.pingpong_returned_fn != nullptr) {
            ops.pingpong_returned_fn(ops.ctx, p.owner_id, p.id);
        }
    }
    impact_projectile_internal(p, ops);
}

} // namespace

void ProjectileFlight::fly(ProjectileState& p, const ProjectileHostOps& ops) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    if (p.take_first_visit()) {
        if (ops.initial_collision_check_fn != nullptr) {
            ops.initial_collision_check_fn(ops.ctx, p);
        } else {
            initial_collision_check(p, ops);
        }
    }
    if (row.use_custom_movement != 0) {
        return;
    }
    if (p.homing_time_ms >= 1) {
        if (p.homing_target_id == INVALID_ENTITY_ID) {
            p.homing_time_ms = 0;
        } else {
            TargetView* htv = call_target_view(ops, p.homing_target_id);
            if (htv == nullptr || htv->entity == nullptr) {
                p.homing_time_ms = 0;
            } else if (htv->entity->state == entity_state::INGAME_PATHFIND) {
                p.forget_homing_target();
            } else {
                p.aim(row, p.start_x, p.start_y, htv->x(), htv->y());
                p.homing_time_ms = wrap_sub(p.homing_time_ms, PROJ_STEP_MS);
            }
        }
    }
    if (p.delay_ms >= 1) {
        p.step_delay();
        return;
    }
    if (p.target_id != INVALID_ENTITY_ID && row.allow_reset_target != 0) {
        TargetView* tv = call_target_view(ops, p.target_id);
        if (tv != nullptr && tv->entity != nullptr && tv->entity->state == entity_state::INGAME_PATHFIND) {
            if (ops.target_routing_in_flight_fn != nullptr) {
                ops.target_routing_in_flight_fn(ops.ctx, p, p.target_id);
            } else {
                p.drop_target();
            }
        }
    }
    bool drags = (row.drag_back_speed >= 1);
    if (drags) {
        bool owner_lost = ops.hook_owner_lost_fn != nullptr ? ops.hook_owner_lost_fn(ops.ctx, p) : (p.owner_id == INVALID_ENTITY_ID);
        bool target_lost = ops.hook_target_lost_fn != nullptr ? ops.hook_target_lost_fn(ops.ctx, p) : (p.target_id == INVALID_ENTITY_ID);
        if (owner_lost || target_lost) {
            if (ops.hook_ended_fn != nullptr) ops.hook_ended_fn(ops.ctx, p);
            ProjectileEntityOps::release(p, ops);
            return;
        }
    }
    if (!p.hooked) {
        snap_to_target(p, ops);
    }
    int32_t remaining = fixed::guarded_distance(wrap_sub(p.x, p.aim_x), wrap_sub(p.y, p.aim_y));
    if (row.consider_z_distance != 0) {
        remaining = wrap_add(java_abs(wrap_sub(p.aim_z, p.z)), remaining);
    }
    int32_t speed = p.hooked ? row.drag_back_speed : row.speed;
    if (p.speed_override > 0) {
        speed = p.speed_override;
    }
    bool drags_owner = false;
    bool hookable = true;
    if (drags) {
        bool held = ops.hook_target_held_fn != nullptr && ops.hook_target_held_fn(ops.ctx, p);
        if (p.hooked) {
            TargetView* owner_tv = call_target_view(ops, p.owner_id);
            if (owner_tv != nullptr && owner_tv->entity != nullptr &&
                owner_tv->entity->state == entity_state::FOLLOWING_REMOVED_BUILDING) {
                speed = 0;
                drags_owner = true;
            } else {
                if (held) {
                    if (ops.hook_let_go_held_target_fn != nullptr) {
                        ops.hook_let_go_held_target_fn(ops.ctx, p);
                    }
                    ProjectileEntityOps::release(p, ops);
                }
                if (p.target_id != INVALID_ENTITY_ID && row.drag_back_as_attractor != 0) {
                    int32_t tspeed = ops.get_unit_speed_fn != nullptr
                        ? ops.get_unit_speed_fn(ops.ctx, p.target_id) : 0;
                    speed = attracted_hook_speed(tspeed, speed, HOOK_PULL_SPEED_FLOOR);
                }
            }
        }
        bool kept_off = ops.hook_kept_off_fn != nullptr && ops.hook_kept_off_fn(ops.ctx, p);
        hookable = !held && !kept_off;
    }
    if (row.pingpong_visual_time_ms >= 1 && p.deflections == 0) {
        if (p.pingpong_time_ms >= row.pingpong_visual_time_ms) {
            arrive_projectile(p, ops, hookable);
        } else {
            sweep_projectile(p, ops);
        }
        return;
    }
    if (remaining <= speed) {
        arrive_projectile(p, ops, hookable);
    } else if (drags_owner) {
        drag_owner_step(p, ops);
    } else {
        advance_projectile(p, ops, remaining, speed);
        if (row.homing_like()) {
            cell_pass(p, ops, p.x, p.y, 0);
        } else if ((row.deflect_behaviour & PROJ_CHECK_ONLY_TARGET_POSITION) == 0 || p.deflections != 0) {
            ProjectileDeflection::deflect_pass(p, ops, p.x, p.y, p.z);
        }
    }
}

int32_t ProjectileFlight::arc_height(
    const ProjectileState& p,
    const ProjectileHostOps& ops,
    int32_t x, int32_t y) noexcept {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    int32_t ax = p.aim_x;
    int32_t ay = p.aim_y;
    if (p.target_id != INVALID_ENTITY_ID && row.homing != 0) {
        TargetView* tv = call_target_view(ops, p.target_id);
        if (tv != nullptr && tv->entity != nullptr) {
            ax = tv->x();
            ay = tv->y();
        }
    }
    int32_t speed = row.speed > 1 ? row.speed : 1;
    int32_t sx = p.start_x;
    int32_t sy = p.start_y;
    int32_t sz = p.start_z;
    int32_t total = fixed::div_or_zero(fixed::guarded_distance(wrap_sub(ax, sx), wrap_sub(ay, sy)), speed);
    total = total > 1 ? total : 1;
    int32_t t = fixed::div_or_zero(fixed::guarded_distance(wrap_sub(x, sx), wrap_sub(y, sy)), speed);
    int32_t climb = wrap_sub(p.aim_z, sz);
    int32_t gravity_half = fixed::div_or_zero(wrap_mul(row.gravity, -500), 1000);
    int32_t linear = fixed::div_or_zero(wrap_mul(climb, t), total);
    int32_t parabola = wrap_mul(wrap_sub(t, total), t);
    return wrap_add(wrap_add(wrap_mul(parabola, gravity_half), linear), sz);
}

void ProjectileFlight::registration_pass(
    ProjectileState& p,
    const ProjectileHostOps& ops,
    int32_t spawner_proj_id) {
    if (ops.projectile_registered_notify_fn != nullptr) {
        if (spawner_proj_id != INVALID_ENTITY_ID) {
            ops.projectile_registered_notify_fn(ops.ctx, spawner_proj_id, true, p.id);
        } else if (p.owner_id != INVALID_ENTITY_ID) {
            ops.projectile_registered_notify_fn(ops.ctx, p.owner_id, false, p.id);
        }
    }
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    if (row.homing_like() && row.pingpong_visual_time_ms < 1) {
        cell_pass(p, ops, p.x, p.y, row.projectile_start_extra_radius);
    }
}

void ProjectileFlight::cell_pass(
    ProjectileState& p,
    const ProjectileHostOps& ops,
    int32_t x, int32_t y, int32_t extra) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    if (row.projectile_radius < 1) {
        AreaEffectState* defs[MAX_DEFLECTORS];
        int32_t n = ops.list_live_deflectors_fn != nullptr
            ? ops.list_live_deflectors_fn(ops.ctx, defs, MAX_DEFLECTORS) : 0;
        if (n > 0) {
            throw std::logic_error("cell_pass without a body beside a deflecting area effect is not modelled");
        }
        return;
    }
    int32_t radius = wrap_add(row.projectile_radius, extra);
    int32_t half_height = row.projectile_radius_y;
    int32_t found[MAX_ENTITIES];
    int32_t found_count = 0;
    if (ops.spatial_query_body_fn != nullptr) {
        found_count = ops.spatial_query_body_fn(ops.ctx, x, y, radius, half_height, found, MAX_ENTITIES);
    }
    bool deflectable =
        (row.deflect_behaviour & PROJ_NO_DEFLECT) == 0
        && ((row.deflect_behaviour & PROJ_CHECK_ONLY_TARGET_POSITION) == 0 || p.deflections != 0);
    if (deflectable && ops.deflection_index != nullptr) {
        AreaEffectState* listed[MAX_DEFLECTORS];
        int32_t def_count = ops.deflection_index->listed_deflectors(
            *ops.tables, ops.get_area_effect_fn, ops.ctx, x, y, radius, half_height, listed, MAX_DEFLECTORS);
        for (int32_t i = 0; i < def_count; ++i) {
            if (ProjectileDeflection::deflect(*listed[i], p, ops)) {
                return;
            }
        }
    }
    int32_t hit_id = call_next_hit_id(ops);
    if (ops.travelling_hit_fn != nullptr) {
        for (int32_t i = 0; i < found_count; ++i) {
            if (ops.travelling_hit_fn(ops.ctx, p, found[i], x, y, hit_id)) {
                break;
            }
        }
    }
}

void ProjectileFlight::initial_collision_check(ProjectileState& p, const ProjectileHostOps& ops) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    if (row.initial_collision_check_filter_id == INVALID_ROW_INDEX || p.owner_id == INVALID_ENTITY_ID) {
        return;
    }
    if (ops.get_entity_info_fn == nullptr || ops.segment_query_fn == nullptr) return;
    CombatEntityView oview{};
    int32_t ounit = INVALID_ROW_INDEX;
    int32_t olevel = 0;
    int32_t ocast = PROJ_UNMODELLED_CAST_ID;
    if (!ops.get_entity_info_fn(ops.ctx, p.owner_id, &oview, &ounit, &olevel, &ocast)) return;
    if (oview.type != KIND_CHARACTER) return;

    int32_t found[MAX_ENTITIES];
    int32_t count = ops.segment_query_fn(
        ops.ctx, oview.side & 1, ounit, oview.x, oview.y, p.x, p.y, 0,
        row.initial_collision_check_filter_id, found, MAX_ENTITIES);
    if (count < 0) return;
    int32_t hit_id = call_next_hit_id(ops);
    if (ops.travelling_hit_fn != nullptr) {
        for (int32_t i = 0; i < count; ++i) {
            if (ops.travelling_hit_fn(ops.ctx, p, found[i], oview.x, oview.y, hit_id)) {
                break;
            }
        }
    }
}

int32_t ProjectileFlight::chain_target(const ProjectileState& p, const ProjectileHostOps& ops) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    int32_t radius = row.chained_hit_radius;
    int32_t best = INT32_MAX_VAL;
    int32_t chosen = INVALID_ENTITY_ID;

    TargetView* present[MAX_ENTITIES];
    int32_t count = ops.list_present_targets_fn != nullptr
        ? ops.list_present_targets_fn(ops.ctx, present, MAX_ENTITIES) : 0;

    CombatEntityView asker_view{};
    TargetingState asker_owner{};
    p.make_area_owner(ops.combat_flag_bits, asker_view, asker_owner);

    for (int32_t i = 0; i < count; ++i) {
        TargetView* tv = present[i];
        if (tv == nullptr || tv->entity == nullptr) continue;
        const CombatEntityView& ev = *tv->entity;
        if ((ev.side & 1) == (p.side & 1)) continue;
        if ((ev.flags & ev.resolved_flag_bits().untargetable) != 0) continue;
        if (ops.id_list_pool != nullptr && ops.id_list_pool->contains(p.hit_ids_idx, ev.id)) continue;
        if (!tv->hit_points_present) continue;
        if (!tv->accepts_attacker(&asker_view, false)) continue;
        int32_t d = fixed::guarded_distance(wrap_sub(p.x, ev.x), wrap_sub(p.y, ev.y));
        if (d < radius && d < best) {
            best = d;
            chosen = ev.id;
        }
    }
    return chosen;
}

void ProjectileFlight::impact_projectile(const ProjectileState& parent, const ProjectileHostOps& ops) {
    const ProjectileRow& parent_row = ops.tables->projectiles[static_cast<size_t>(parent.row_index)];
    int32_t spawned_row_idx = parent_row.spawn_projectile_id;
    if (spawned_row_idx == INVALID_ROW_INDEX || ops.alloc_projectile_fn == nullptr) return;
    const ProjectileRow& data = ops.tables->projectiles[static_cast<size_t>(spawned_row_idx)];

    int32_t fan = data.spawn_count > 1 ? data.spawn_count : 1;
    int32_t step = -static_cast<int32_t>(static_cast<uint32_t>(fan) >> 1);
    for (int32_t k = 0; k < fan; ++k) {
        Vec2i vec{wrap_sub(parent.aim_x, parent.start_x), wrap_sub(parent.aim_y, parent.start_y)};
        fixed::rotate1024(vec, fixed::div(wrap_mul(data.spawn_radius, step), fan));
        ProjectileState* proj = ops.alloc_projectile_fn(ops.ctx, spawned_row_idx, parent.side);
        if (proj == nullptr) break;
        if (parent_row.spawn_axis_y != 0) {
            int32_t sign = (parent.side & 1) == 0 ? -1 : 1;
            ProjectileEntityOps::launch_spawned(
                *proj, ops, parent,
                parent.aim_x,
                wrap_sub(parent.aim_y, wrap_mul(sign, parent_row.min_distance)));
        } else {
            ProjectileEntityOps::launch_spawned(
                *proj, ops, parent,
                wrap_add(vec.x, parent.aim_x),
                wrap_add(vec.y, parent.aim_y));
        }
        if (ops.register_projectile_fn != nullptr) {
            ops.register_projectile_fn(ops.ctx, *proj, parent.id);
        } else {
            registration_pass(*proj, ops, parent.id);
        }
        ++step;
    }
}

bool ProjectileFlight::projectile_buff_reaches(
    const ProjectileState& p,
    const ProjectileHostOps& ops,
    const TargetView& target) noexcept {
    if (target.entity == nullptr) return false;
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    bool same_team = ((p.side & 1) == 0) == ((target.entity->side & 1) == 0);
    if (!same_team && row.only_own_troops != 0) return false;
    if (same_team && row.only_enemies != 0) return false;
    HitPoints* hp = call_hit_points(ops, target.id());
    if (!HitPoints::is_alive(hp)) return false;
    if (ops.is_untouchable_fn != nullptr && ops.is_untouchable_fn(ops.ctx, target.id(), true)) return false;
    if (ops.is_passed_by_hidden_fn != nullptr && ops.is_passed_by_hidden_fn(ops.ctx, target.id(), false)) return false;
    return target.entity->state != entity_state::WAITING_TO_DEPLOY;
}

void ProjectileFlight::projectile_area_buff(
    ProjectileState& p, const ProjectileHostOps& ops, int32_t x, int32_t y) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    if (row.target_buff_id == INVALID_ROW_INDEX) return;
    const BuffRow& buff = ops.tables->buffs[static_cast<size_t>(row.target_buff_id)];
    int32_t time = projectile_buff_time(row, p.packed_level);

    bool damaging = buff_damage_per_second(buff, 0, ops.scaling_globals) > 0;
    bool tower_taken = false;
    TargetView* present[MAX_ENTITIES];
    int32_t count = ops.list_present_targets_fn != nullptr
        ? ops.list_present_targets_fn(ops.ctx, present, MAX_ENTITIES) : 0;

    int32_t targets[MAX_ENTITIES];
    int32_t target_count = 0;
    for (int32_t i = 0; i < count; ++i) {
        if (target_count >= row.maximum_targets) break;
        TargetView* tv = present[i];
        if (tv == nullptr || tv->entity == nullptr) continue;
        if (!shape_tests::within_circle_shape(*tv->entity, x, y, row.radius) ||
            !projectile_buff_reaches(p, ops, *tv)) {
            continue;
        }
        if (tv->tower_flag()) {
            bool skip = damaging && tower_taken;
            tower_taken |= damaging;
            if (skip) continue;
        }
        if (!projectile_buff_reaches(p, ops, *tv)) continue;
        targets[target_count++] = tv->id();
    }
    if (ops.apply_buff_fn != nullptr) {
        for (int32_t i = 0; i < target_count; ++i) {
            ops.apply_buff_fn(ops.ctx, targets[i], row.target_buff_id, time, p.packed_level, p.id, p.side, INVALID_ENTITY_ID);
        }
    }
}

void ProjectileFlight::projectile_target_buff(
    ProjectileState& p, const ProjectileHostOps& ops, int32_t target_id) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    if (row.target_buff_id == INVALID_ROW_INDEX) return;
    int32_t time = projectile_buff_time(row, p.packed_level);
    bool untouchable = ops.is_untouchable_fn != nullptr && ops.is_untouchable_fn(ops.ctx, target_id, false);
    if (row.apply_buff_even_if_immune_to_damage != 0 || !untouchable) {
        if (ops.apply_buff_fn != nullptr) {
            ops.apply_buff_fn(ops.ctx, target_id, row.target_buff_id, time, p.packed_level, p.id, p.side, INVALID_ENTITY_ID);
        }
    }
}

int32_t ProjectileFlight::cast_spell_projectiles(
    const ProjectileHostOps& ops,
    const CardRow& card,
    int32_t card_level,
    int32_t side,
    int32_t king_id,
    int32_t king_x,
    int32_t king_y,
    int32_t king_collision_radius,
    int32_t x,
    int32_t y,
    int32_t play,
    int32_t cast_id) {
    if (card.projectile_id == INVALID_ROW_INDEX || ops.alloc_projectile_fn == nullptr) {
        return INVALID_ENTITY_ID;
    }
    const GameTables& tables = *ops.tables;
    const ProjectileRow& data = tables.projectiles[static_cast<size_t>(card.projectile_id)];
    int32_t count = card.multiple_projectiles > 1 ? card.multiple_projectiles : 1;
    int32_t waves = card.projectile_waves > 1 ? card.projectile_waves : 1;
    std::string_view card_name = tables.str(card.name);
    bool ring = (card_name == "Arrows");
    if (count > 1 && !ring) {
        throw std::logic_error("spell casting multiple projectiles with random spread is not modelled");
    }
    int32_t radius = card.radius;
    int32_t step_ring = count > 1 ? fixed::div(360, count - 1) : 0;
    int32_t r90 = fixed::div(wrap_mul(radius, 90), 100);
    int32_t r90sq = wrap_mul(r90, r90);
    int32_t height = wrap_mul(3, king_collision_radius);
    int32_t base = 0;
    int32_t first_id = INVALID_ENTITY_ID;
    int32_t map_height_cells = ops.tile_map != nullptr ? ops.tile_map->height : STANDARD_GRID_HEIGHT;

    for (int32_t wave = 0; wave < waves; ++wave) {
        int32_t delay = base;
        int32_t chain_idx = -1;
        ProjectileChainState* chain = nullptr;
        if (ring && ops.alloc_chain_fn != nullptr) {
            chain_idx = ops.alloc_chain_fn(ops.ctx, x, y, radius);
            chain = call_chain(ops, chain_idx);
        }
        for (int32_t i = 0; i < count; ++i) {
            Vec2i vec{0, 0};
            int32_t rx = x;
            int32_t ry = y;
            if (i != 0 && ring) {
                vec = Vec2i{wrap_sub(radius, fixed::div(wrap_mul(data.radius, 60), 100)), 0};
                fixed::rotate1024(vec, wrap_mul(step_ring, i - 1));
                rx = wrap_add(vec.x, x);
                ry = wrap_add(vec.y, y);
            }
            int32_t tx = x;
            int32_t ty = y;
            if (ring) {
                vec = Vec2i{0, fixed::div(wrap_mul(data.radius, 60), 100)};
                int32_t jitter_angle = ops.random != nullptr ? ops.random->next(359) : 0;
                fixed::rotate1024(vec, jitter_angle);
                vec.x = wrap_add(vec.x, wrap_sub(rx, x));
                vec.y = wrap_add(vec.y, wrap_sub(ry, y));
                if (length_squared_guarded(vec.x, vec.y) > r90sq) {
                    fixed::normalize(vec, r90);
                }
                tx = wrap_add(vec.x, x);
                ty = wrap_add(vec.y, y);
            }
            ProjectileState* proj = ops.alloc_projectile_fn(ops.ctx, card.projectile_id, side);
            if (proj == nullptr) break;
            if (card.spell_as_deploy != 0) {
                if (data.spawn_projectile_id == INVALID_ROW_INDEX) {
                    throw std::logic_error("thrown spell without spawn_projectile is not modelled");
                }
                int32_t direction = king_y >= wrap_mul(map_height_cells, 250) ? -1 : 1;
                int32_t rad_or_def = king_collision_radius != 0 ? king_collision_radius : THROWN_DEFAULT_RADIUS;
                ProjectileEntityOps::cast(
                    *proj, ops, king_id, card_level,
                    tx, wrap_sub(ty, wrap_mul(direction, data.min_distance)),
                    wrap_mul(5, rad_or_def),
                    tx, ty, delay, play);
            } else if (card.is_spell == 0) {
                ProjectileEntityOps::cast(
                    *proj, ops, king_id, card_level,
                    tx, wrap_sub(ty, wrap_mul(5, king_collision_radius)),
                    height, tx, ty, delay, play);
            } else {
                ProjectileEntityOps::cast(
                    *proj, ops, king_id, card_level,
                    wrap_add(king_x, vec.x >> 2),
                    wrap_add(vec.y, king_y),
                    height, tx, ty, delay, play);
            }
            proj->cast_id = cast_id;
            if (ops.register_projectile_fn != nullptr) {
                ops.register_projectile_fn(ops.ctx, *proj, INVALID_ENTITY_ID);
            } else {
                registration_pass(*proj, ops, INVALID_ENTITY_ID);
            }
            if (chain != nullptr) {
                ProjectileEntityOps::join_chain(*proj, *chain, chain_idx, rx, ry);
            }
            if (first_id == INVALID_ENTITY_ID) {
                first_id = proj->id;
            }
            delay = wrap_add(delay, card.projectile_interval_ms);
        }
        base = wrap_add(base, card.projectile_wave_interval_ms);
    }
    return first_id;
}

int32_t ProjectileFlight::cast_mirrored_extra_spell(
    const ProjectileHostOps& ops,
    const ProjectileState& source,
    int32_t projectile_row_index) {
    if (ops.alloc_projectile_fn == nullptr) return INVALID_ENTITY_ID;
    const ProjectileRow& src_row = ops.tables->projectiles[static_cast<size_t>(source.row_index)];
    TargetView* stv = call_target_view(ops, source.target_id);
    bool homing = (stv != nullptr && stv->entity != nullptr && src_row.homing != 0);
    int32_t ax = homing ? stv->x() : source.aim_x;
    int32_t ay = homing ? stv->y() : source.aim_y;
    int32_t map_width_units = ops.tile_map != nullptr
        ? wrap_mul(ops.tile_map->width, TileMap::CELL_UNITS) : ARENA_W;

    ProjectileState* proj = ops.alloc_projectile_fn(ops.ctx, projectile_row_index, source.side);
    if (proj == nullptr) return INVALID_ENTITY_ID;
    ProjectileEntityOps::cast_mirrored(*proj, ops, source, wrap_sub(map_width_units, ax), ay);
    if (ops.register_projectile_fn != nullptr) {
        ops.register_projectile_fn(ops.ctx, *proj, INVALID_ENTITY_ID);
    } else {
        registration_pass(*proj, ops, INVALID_ENTITY_ID);
    }
    return proj->id;
}

void ProjectileFlight::shoot_projectiles_across(
    const ProjectileHostOps& ops,
    const ProjectileState& source,
    int32_t projectile_row_index,
    int32_t count,
    int32_t distance) {
    if (ops.alloc_projectile_fn == nullptr) return;
    const ProjectileRow& data = ops.tables->projectiles[static_cast<size_t>(projectile_row_index)];
    const ProjectileRow& src_row = ops.tables->projectiles[static_cast<size_t>(source.row_index)];
    TargetView* stv = call_target_view(ops, source.target_id);
    bool homing = (stv != nullptr && stv->entity != nullptr && src_row.homing != 0);
    int32_t dx = wrap_sub(homing ? stv->x() : source.aim_x, source.x);
    int32_t dy = wrap_sub(homing ? stv->y() : source.aim_y, source.y);
    Vec2i travel{dx, dy};
    fixed::normalize(travel, data.projectile_range >= 1 ? data.projectile_range : fixed::guarded_distance(dx, dy));
    int32_t denom = (count > 2 ? count : 2) - 1;
    int32_t spacing = fixed::div(distance, denom);
    int32_t offset = wrap_neg(fixed::div(distance, 2));
    for (int32_t k = 0; k < count; ++k) {
        Vec2i across{wrap_neg(dy), dx};
        fixed::normalize(across, offset);
        int32_t sx = wrap_add(source.x, across.x);
        int32_t sy = wrap_add(source.y, across.y);
        ProjectileState* proj = ops.alloc_projectile_fn(ops.ctx, projectile_row_index, source.side);
        if (proj == nullptr) break;
        ProjectileEntityOps::launch_across(
            *proj, ops, source, sx, sy, wrap_add(sx, travel.x), wrap_add(sy, travel.y));
        if (ops.register_projectile_fn != nullptr) {
            ops.register_projectile_fn(ops.ctx, *proj, INVALID_ENTITY_ID);
        } else {
            registration_pass(*proj, ops, INVALID_ENTITY_ID);
        }
        offset = wrap_add(offset, spacing);
    }
}

// ============================================================================
// ProjectileLauncher
// Ported from ProjectileLauncher.java @ c82e2d0f
// ============================================================================

namespace {

void launch_one_internal(
    ProjectileState& projectile,
    int32_t launcher_id,
    const UnitRow& unit,
    int32_t start_radius,
    int32_t start_z,
    int32_t target_id,
    int32_t hx, int32_t hy,
    int32_t angle_base,
    const ProjectileHostOps& ops) {
    CombatEntityView lview{};
    int32_t lunit = INVALID_ROW_INDEX;
    int32_t llevel = 0;
    int32_t lcast = PROJ_UNMODELLED_CAST_ID;
    if (ops.get_entity_info_fn != nullptr) {
        ops.get_entity_info_fn(ops.ctx, launcher_id, &lview, &lunit, &llevel, &lcast);
    }
    int32_t ox = lview.x;
    int32_t oy = lview.y;
    int32_t dx = wrap_sub(hx, ox);
    int32_t dy = wrap_sub(hy, oy);
    const ProjectileRow& prow = ops.tables->projectiles[static_cast<size_t>(projectile.row_index)];
    if (unit.multiple_projectiles >= 1 && target_id != INVALID_ENTITY_ID && prow.check_collisions != 0) {
        TargetView* tv = call_target_view(ops, target_id);
        if (tv != nullptr && tv->entity != nullptr) {
            dx = wrap_sub(tv->x(), ox);
            dy = wrap_sub(tv->y(), oy);
        }
    }
    int32_t length = fixed::isqrt(wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy)));
    if (length != 0) {
        dx = fixed::div(wrap_mul(dx, start_radius), length);
        dy = fixed::div(wrap_mul(dy, start_radius), length);
    }
    if (angle_base != 0) {
        int32_t a = angle_base < 0 ? wrap_neg(dy) : dy;
        int32_t b = angle_base >= 0 ? wrap_neg(dx) : dx;
        dx = wrap_add(dx, half_toward_zero(a));
        dy = wrap_add(dy, half_toward_zero(b));
    }
    int32_t y_offset = unit.projectile_y_offset;
    if (lview.side != 0) {
        y_offset = wrap_neg(y_offset);
    }
    int32_t sx = wrap_add(ox, dx);
    int32_t sy = wrap_add(wrap_add(y_offset, dy), oy);
    int32_t sz = wrap_add(wrap_add(start_z, lview.z), lview.height_offset);
    ProjectileEntityOps::launch(projectile, ops, launcher_id, target_id, sx, sy, sz, hx, hy);
}

} // namespace

Vec2i ProjectileLauncher::line_offset(
    const CombatEntityView& launcher_view,
    int32_t launcher_dir_x,
    int32_t launcher_dir_y,
    int32_t launcher_range,
    TargetingState& targeting,
    const CombatEntityView* target_view,
    int32_t degrees) noexcept {
    if (target_view == nullptr) {
        Vec2i ahead{launcher_dir_x, launcher_dir_y};
        fixed::normalize(ahead, launcher_range);
        targeting.last_reference_x = wrap_add(launcher_view.x, ahead.x);
        targeting.last_reference_y = wrap_add(launcher_view.y, ahead.y);
        Vec2i vec{launcher_dir_x, launcher_dir_y};
        fixed::rotate1024(vec, degrees);
        return Vec2i{
            wrap_add(wrap_sub(launcher_view.x, targeting.last_reference_x), vec.x),
            wrap_add(wrap_sub(launcher_view.y, targeting.last_reference_y), vec.y)
        };
    }
    Vec2i vec{wrap_sub(target_view->x, launcher_view.x), wrap_sub(target_view->y, launcher_view.y)};
    fixed::rotate1024(vec, degrees);
    return Vec2i{
        wrap_sub(wrap_add(vec.x, launcher_view.x), target_view->x),
        wrap_sub(wrap_add(vec.y, launcher_view.y), target_view->y)
    };
}

void ProjectileLauncher::launch(
    const LauncherAttackParams& params,
    TargetingState& targeting,
    int32_t target_id,
    const ProjectileHostOps& ops) {
    const GameTables& tables = *ops.tables;
    const UnitRow& unit = tables.units[static_cast<size_t>(params.unit_row_index)];
    int32_t regular_id = (params.special && unit.projectile_special_id != INVALID_ROW_INDEX)
        ? unit.projectile_special_id
        : params.attack_projectile_id;
    int32_t override_id = ops.override_projectile_buff_fn != nullptr
        ? ops.override_projectile_buff_fn(ops.ctx, params.launcher_id) : INVALID_ROW_INDEX;
    if (regular_id == INVALID_ROW_INDEX) {
        if (override_id != INVALID_ROW_INDEX) {
            throw std::logic_error("buff projectile override fired in place of no projectile is not modelled");
        }
        return;
    }
    int32_t first_id = params.custom_first_projectile_id;
    bool picks = ops.launcher_picks_projectile_fn != nullptr &&
                 ops.launcher_picks_projectile_fn(ops.ctx, params.launcher_id);
    if (first_id != INVALID_ROW_INDEX && picks) {
        throw std::logic_error("launcher picks projectile and has custom first projectile, not modelled");
    }
    if (override_id != INVALID_ROW_INDEX &&
        (first_id != INVALID_ROW_INDEX || unit.multiple_projectiles > 1 || picks)) {
        throw std::logic_error("buff projectile override with multiple/custom-first/picked dart is not modelled");
    }
    if (ops.hand_projectile_fn != nullptr) {
        regular_id = ops.hand_projectile_fn(ops.ctx, params.launcher_id, regular_id, target_id);
        if (override_id != INVALID_ROW_INDEX) {
            override_id = ops.hand_projectile_fn(ops.ctx, params.launcher_id, override_id, target_id);
        }
    }

    CombatEntityView lview{};
    int32_t lunit = INVALID_ROW_INDEX;
    int32_t llevel = 0;
    int32_t lcast = PROJ_UNMODELLED_CAST_ID;
    if (ops.get_entity_info_fn != nullptr) {
        ops.get_entity_info_fn(ops.ctx, params.launcher_id, &lview, &lunit, &llevel, &lcast);
    }
    TargetView* target_tv = call_target_view(ops, target_id);
    const CombatEntityView* target_ev = target_tv != nullptr ? target_tv->entity : nullptr;

    int32_t count = unit.multiple_projectiles > 1 ? unit.multiple_projectiles : 1;
    int32_t spread = unit.area_damage_radius;
    int32_t step = fixed::div(360, count);
    int32_t quarter = spread >> 2;
    int32_t angle_base = params.sequence_index == -1 ? 0 : wrap_sub(wrap_mul(params.sequence_index, 90), 45);

    int32_t group_idx = -1;
    ProjectileGroupState* group = nullptr;
    if (unit.group_projectiles != 0 && ops.alloc_group_fn != nullptr) {
        group_idx = ops.alloc_group_fn(ops.ctx);
        group = call_group(ops, group_idx);
    }

    int32_t last_row_id = INVALID_ROW_INDEX;
    for (int32_t k = 0; k < count; ++k) {
        int32_t data_id = override_id != INVALID_ROW_INDEX
            ? override_id
            : (first_id != INVALID_ROW_INDEX && k == 0 ? first_id : regular_id);
        last_row_id = data_id;
        Vec2i offset{0, 0};
        if (k != 0) {
            int32_t draw = ops.random != nullptr ? ops.random->next(wrap_sub(spread, quarter)) : 0;
            offset.x = wrap_add(draw, quarter);
            fixed::rotate1024(offset, wrap_mul(step, k));
            if (first_id != INVALID_ROW_INDEX) {
                const ProjectileRow& first_row = tables.projectiles[static_cast<size_t>(first_id)];
                if (first_row.radius == 0) {
                    if (first_row.circle_scatter != 0) {
                        int32_t rot = ops.random != nullptr ? ops.random->next(step) : 0;
                        fixed::rotate1024(offset, rot);
                    } else if (first_row.line_scatter != 0) {
                        int32_t fan = (k & 1) != 0 ? ((k + 1) >> 1) : -((k + 1) >> 1);
                        int32_t deg = fixed::div(wrap_mul(fan, spread), count);
                        offset = line_offset(
                            lview, params.launcher_dir_x, params.launcher_dir_y,
                            unit.range, targeting, target_ev, deg);
                    }
                }
            }
        }
        if (ops.alloc_projectile_fn == nullptr) break;
        ProjectileState* proj = ops.alloc_projectile_fn(ops.ctx, data_id, lview.side);
        if (proj == nullptr) break;
        int32_t hx = wrap_add(targeting.last_reference_x, offset.x);
        int32_t hy = wrap_add(targeting.last_reference_y, offset.y);
        launch_one_internal(
            *proj, params.launcher_id, unit,
            params.projectile_start_radius, params.projectile_start_z,
            target_id, hx, hy, angle_base, ops);
        proj->cast_id = lcast;
        if (ops.register_projectile_fn != nullptr) {
            // Assign group_pool_idx first; register_projectile_entity joins after holder_add assigns proj->id
            if (group != nullptr) {
                proj->group_pool_idx = group_idx;
            }
            ops.register_projectile_fn(ops.ctx, *proj, INVALID_ENTITY_ID);
        } else {
            if (group != nullptr) {
                ProjectileEntityOps::join_group(*proj, *group, group_idx);
            }
            ProjectileFlight::registration_pass(*proj, ops, INVALID_ENTITY_ID);
        }
        if (ops.on_projectile_launched_by_unit_fn != nullptr) {
            ops.on_projectile_launched_by_unit_fn(ops.ctx, params.launcher_id, hx, hy);
        }
    }
    if (group != nullptr && last_row_id != INVALID_ROW_INDEX &&
        tables.projectiles[static_cast<size_t>(last_row_id)].deflect_group != 0) {
        group->deflect_as_one();
    }
}

void ProjectileLauncher::launch_at(
    ProjectileState& projectile,
    int32_t launcher_id,
    int32_t unit_row_index,
    int32_t start_radius,
    int32_t start_z,
    int32_t friend_id,
    const ProjectileHostOps& ops) {
    const UnitRow& unit = ops.tables->units[static_cast<size_t>(unit_row_index)];
    TargetView* fv = call_target_view(ops, friend_id);
    int32_t fx = (fv != nullptr && fv->entity != nullptr) ? fv->x() : 0;
    int32_t fy = (fv != nullptr && fv->entity != nullptr) ? fv->y() : 0;
    launch_one_internal(projectile, launcher_id, unit, start_radius, start_z, friend_id, fx, fy, 0, ops);
}

void ProjectileLauncher::launch_thrown(
    ProjectileState& projectile,
    int32_t launcher_id,
    int32_t target_id,
    int32_t sx, int32_t sy, int32_t sz,
    const ProjectileHostOps& ops) {
    TargetView* tv = call_target_view(ops, target_id);
    int32_t tx = (tv != nullptr && tv->entity != nullptr) ? tv->x() : 0;
    int32_t ty = (tv != nullptr && tv->entity != nullptr) ? tv->y() : 0;
    ProjectileEntityOps::launch(projectile, ops, launcher_id, target_id, sx, sy, sz, tx, ty);
}

void ProjectileLauncher::launch_on_death(
    ProjectileState& projectile,
    int32_t dying_id,
    int32_t hx, int32_t hy,
    const ProjectileHostOps& ops) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(projectile.row_index)];
    if (row.pingpong_visual_time_ms >= 1 || row.drag_back_speed >= 1) {
        throw std::logic_error("dying unit launching pingpong or hooking projectile is not modelled");
    }
    CombatEntityView dview{};
    int32_t dunit = INVALID_ROW_INDEX;
    int32_t dlevel = 0;
    int32_t dcast = PROJ_UNMODELLED_CAST_ID;
    if (ops.get_entity_info_fn != nullptr) {
        ops.get_entity_info_fn(ops.ctx, dying_id, &dview, &dunit, &dlevel, &dcast);
    }
    ProjectileEntityOps::launch(projectile, ops, dying_id, INVALID_ENTITY_ID, dview.x, dview.y, dview.z, hx, hy);
}

void ProjectileLauncher::launch_from_action(
    ProjectileState& projectile,
    int32_t owner_id,
    int32_t target_id,
    int32_t sx, int32_t sy, int32_t sz,
    int32_t hx, int32_t hy,
    const ProjectileHostOps& ops) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(projectile.row_index)];
    if (row.pingpong_visual_time_ms >= 1 || row.drag_back_speed >= 1) {
        throw std::logic_error("action launching pingpong or hooking projectile is not modelled");
    }
    ProjectileEntityOps::launch(projectile, ops, owner_id, target_id, sx, sy, sz, hx, hy);
}

// ============================================================================
// ProjectileDeflection
// Ported from ProjectileDeflection.java @ c82e2d0f
// ============================================================================

namespace {

void refuse_deflection_if_unmodelled(const ProjectileRow& row, const ProjectileState& p) {
    bool pingpong = row.pingpong_visual_time_ms >= 1;
    bool sl = ProjectileDeflection::spell_like(row);
    bool rolling = ProjectileDeflection::rolling_body(row);
    bool piercing = ProjectileDeflection::piercing_body(row);
    bool hooking = row.drag_back_speed >= 1;
    int32_t behaviour = row.deflect_behaviour & ~PROJ_IGNORE_HEIGHT;
    if ((behaviour != 0 && !sl && !rolling)
        || (row.projectile_radius_y != 0 && !rolling)
        || row.chained_hit_radius >= 1
        || (row.homing_like() && !pingpong && !rolling && row.check_collisions == 0 && !piercing)
        || (row.homing_time_ms >= 1 && !piercing && !hooking)
        || (row.spawn_projectile_id != INVALID_ROW_INDEX && row.spawn_axis_y != 0)
        || (p.chain_pool_idx >= 0 && !sl)) {
        throw std::logic_error("projectile deflection not modelled for this row");
    }
}

enum class TurnKind : uint8_t {
    ROLLING = 0,
    ROOTLESS = 1,
    AT_POINT = 2,
    AT_TARGET = 3
};

void execute_turn_once(
    ProjectileState& member,
    const ProjectileHostOps& ops,
    TurnKind kind,
    int32_t parent_id,
    int32_t back_at_id,
    int32_t pt_x,
    int32_t pt_y) {
    if (member.released) return;
    switch (kind) {
        case TurnKind::ROLLING:
            ProjectileEntityOps::deflect_at(
                member, ops, parent_id,
                wrap_sub(wrap_add(member.x, member.start_x), member.aim_x),
                wrap_sub(wrap_add(member.y, member.start_y), member.aim_y));
            break;
        case TurnKind::ROOTLESS:
        case TurnKind::AT_POINT:
            ProjectileEntityOps::deflect_at(member, ops, parent_id, pt_x, pt_y);
            break;
        case TurnKind::AT_TARGET:
            ProjectileEntityOps::deflect(member, ops, parent_id, back_at_id);
            break;
    }
    if (member.deflections > ops.tables->global_config.max_deflection_times) {
        ProjectileEntityOps::finish_over_deflected(member, ops);
    }
}

} // namespace

bool ProjectileDeflection::touches(
    const AreaEffectState& deflector,
    const AreaEffectRow& deflector_row,
    int32_t x, int32_t y, int32_t z,
    int32_t rx, int32_t ry) noexcept {
    int32_t radius = deflector.deflect_radius(deflector_row);
    if (ry <= 0) {
        int32_t reach = wrap_add(radius, rx);
        int32_t squared = fixed::guarded_sum_of_squares(
            wrap_sub(x, deflector.x),
            wrap_sub(y, deflector.y),
            z);
        return squared < wrap_mul(reach, reach);
    }
    int32_t dx = nearest_offset(deflector.x, x, rx);
    if (dx > radius || dx < wrap_neg(radius)) return false;
    int32_t dy = nearest_offset(deflector.y, y, ry);
    if (dy > radius || dy < wrap_neg(radius)) return false;
    int32_t dz = nearest_offset(0, z, rx);
    if (dz > radius || dz < wrap_neg(radius)) return false;
    int32_t sum = wrap_add(wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy)), wrap_mul(dz, dz));
    return sum < wrap_mul(radius, radius);
}

bool ProjectileDeflection::arrival_pass(ProjectileState& p, const ProjectileHostOps& ops) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    ProjectileChainState* chain = call_chain(ops, p.chain_pool_idx);
    if ((row.deflect_behaviour & PROJ_CHECK_ONLY_TARGET_POSITION) != 0
        && p.deflections == 0
        && chain != nullptr
        && chain->ring_points) {
        return deflect_pass(p, ops, p.ring_x, p.ring_y, p.aim_z);
    }
    return deflect_pass(p, ops, p.aim_x, p.aim_y, p.aim_z);
}

bool ProjectileDeflection::deflect_pass(
    ProjectileState& p,
    const ProjectileHostOps& ops,
    int32_t x, int32_t y, int32_t z) {
    if (ops.list_live_deflectors_fn == nullptr) return false;
    AreaEffectState* deflectors[MAX_DEFLECTORS];
    int32_t count = ops.list_live_deflectors_fn(ops.ctx, deflectors, MAX_DEFLECTORS);
    if (count == 0) return false;

    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    if ((row.deflect_behaviour & PROJ_NO_DEFLECT) != 0) return false;

    int32_t rx = row.deflect_radius >= 1 ? row.deflect_radius : row.projectile_radius;
    int32_t ry = row.deflect_radius >= 1 ? 0 : row.projectile_radius_y;

    ProjectileChainState* gate = nullptr;
    if ((row.deflect_behaviour & PROJ_CHECK_ONLY_TARGET_POSITION) != 0 && p.deflections == 0) {
        gate = call_chain(ops, p.chain_pool_idx);
        if (gate == nullptr || p.is_grouped()) {
            throw std::logic_error("CHECK_ONLY_TARGET_POSITION projectile without chain circle is not modelled");
        }
    }
    int32_t height = (row.deflect_behaviour & PROJ_IGNORE_HEIGHT) != 0 ? 0 : z;

    for (int32_t i = 0; i < count; ++i) {
        AreaEffectState* def = deflectors[i];
        if (def == nullptr || def->countdown < 0) continue;
        const AreaEffectRow& def_row = ops.tables->area_effects[static_cast<size_t>(def->row_index)];
        if (touches(*def, def_row, x, y, height, rx, ry)) {
            if (gate != nullptr &&
                !shape_tests::within_circle(def->x, def->y, def->deflect_radius(def_row),
                                            gate->x, gate->y, gate->radius)) {
                continue;
            }
            if (row.pingpong_visual_time_ms >= 1 && p.deflections == 0 && !p.released &&
                (def->side & 1) != (p.side & 1)) {
                throw std::logic_error("pingpong projectile deflected at its aim on arrival is not modelled");
            }
            if (deflect(*def, p, ops)) {
                return true;
            }
        }
    }
    return false;
}

void ProjectileDeflection::roll_deflection_pass(ProjectileState& p, const ProjectileHostOps& ops) {
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    if (row.custom_deflect_action_id == INVALID_ROW_INDEX && ops.list_live_deflectors_fn != nullptr) {
        AreaEffectState* defs[MAX_DEFLECTORS];
        if (ops.list_live_deflectors_fn(ops.ctx, defs, MAX_DEFLECTORS) > 0) {
            throw std::logic_error("rolling projectile without custom_deflect_action beside deflector is not modelled");
        }
    }
    deflect_pass(p, ops, p.x, p.y, p.z);
}

bool ProjectileDeflection::near_owner(
    const AreaEffectState& deflector,
    const ProjectileState& p,
    const ProjectileHostOps& ops) noexcept {
    if (p.deflections < 1 || p.owner_id == INVALID_ENTITY_ID) return false;
    if (ops.get_entity_info_fn == nullptr) return false;
    CombatEntityView oview{};
    int32_t ounit = INVALID_ROW_INDEX;
    int32_t olevel = 0;
    int32_t ocast = PROJ_UNMODELLED_CAST_ID;
    if (!ops.get_entity_info_fn(ops.ctx, p.owner_id, &oview, &ounit, &olevel, &ocast)) return false;
    if (oview.type != KIND_CHARACTER) return false;
    int32_t least = ops.tables->global_config.double_deflect_spell_min_distance;
    int32_t sq = fixed::guarded_sum_of_squares(
        wrap_sub(oview.x, deflector.x), wrap_sub(oview.y, deflector.y));
    return sq < wrap_mul(least, least);
}

int32_t ProjectileDeflection::nearest_enemy_crown_tower(
    const AreaEffectState& deflector,
    const ProjectileState& p,
    const ProjectileHostOps& ops) noexcept {
    if (ops.list_live_crown_towers_fn == nullptr) return INVALID_ENTITY_ID;
    int32_t towers[16];
    int32_t count = ops.list_live_crown_towers_fn(ops.ctx, towers, 16);

    CombatEntityView p_view{};
    TargetingState p_owner{};
    p.make_area_owner(ops.combat_flag_bits, p_view, p_owner);

    int32_t best = INVALID_ENTITY_ID;
    int32_t best_sq = INT32_MAX_VAL;
    for (int32_t i = 0; i < count; ++i) {
        int32_t tid = towers[i];
        TargetView* tv = call_target_view(ops, tid);
        if (tv == nullptr || tv->entity == nullptr) continue;
        if ((tv->entity->side & 1) == (deflector.side & 1)) continue;
        if (ops.id_list_pool != nullptr && ops.id_list_pool->contains(p.hit_ids_idx, tid)) continue;
        if (!ReferenceValidator::shared_validate(
                p_owner, tv, true, false, false, true, ops.validator_queries)) {
            continue;
        }
        int32_t sq = fixed::guarded_sum_of_squares(
            wrap_sub(deflector.x, tv->x()), wrap_sub(deflector.y, tv->y()));
        if (sq < best_sq) {
            best = tid;
            best_sq = sq;
        }
    }
    return best;
}

bool ProjectileDeflection::deflect(
    AreaEffectState& deflector,
    ProjectileState& p,
    const ProjectileHostOps& ops) {
    if (ops.client_17 && deflector.is_removable()) {
        return false;
    }
    if (p.released || (deflector.side & 1) == (p.side & 1)) {
        return false;
    }
    ProjectileGroupState* group = call_group(ops, p.group_pool_idx);
    bool as_one = (group != nullptr && group->deflects_as_one);
    if (as_one && group->first() != p.id) {
        return false;
    }
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(p.row_index)];
    refuse_deflection_if_unmodelled(row, p);

    bool sl = spell_like(row);
    int32_t source_id = p.root_id;
    AreaEffectState* area_source =
        (source_id == INVALID_ENTITY_ID && sl && p.area_launcher_id != INVALID_ENTITY_ID)
            ? call_area(ops, p.area_launcher_id)
            : nullptr;
    if (area_source != nullptr && p.area_target_id != area_source->id) {
        throw std::logic_error("deflecting projectile launched by area effect it was not dropped onto is not modelled");
    }
    if (sl && (source_id != INVALID_ENTITY_ID || area_source != nullptr) && near_owner(deflector, p, ops)) {
        return false;
    }
    int32_t parent_id = deflector.follow_id;
    TargetView* parent_tv = call_target_view(ops, parent_id);
    if (parent_id == INVALID_ENTITY_ID || parent_tv == nullptr) {
        throw std::logic_error("deflecting area effect without followed entity is not modelled");
    }

    bool rolling = rolling_body(row);
    bool rootless = !rolling && source_id == INVALID_ENTITY_ID && area_source == nullptr;

    bool source_is_king = false;
    if (!rolling && !rootless && !sl && source_id != INVALID_ENTITY_ID && ops.get_entity_info_fn != nullptr) {
        CombatEntityView sview{};
        int32_t sunit = INVALID_ROW_INDEX;
        int32_t slevel = 0;
        int32_t scast = PROJ_UNMODELLED_CAST_ID;
        if (ops.get_entity_info_fn(ops.ctx, source_id, &sview, &sunit, &slevel, &scast) &&
            sunit >= 0 && static_cast<size_t>(sunit) < ops.tables->units.size()) {
            source_is_king = (ops.tables->units[static_cast<size_t>(sunit)].king != 0);
        }
    }
    bool king_search = !rolling && !rootless && !sl && source_is_king && p.target_id == INVALID_ENTITY_ID;

    int32_t tower_id = INVALID_ENTITY_ID;
    if ((sl && !rootless && p.target_id == INVALID_ENTITY_ID && p.area_target_id == INVALID_ENTITY_ID) ||
        king_search) {
        tower_id = nearest_enemy_crown_tower(deflector, p, ops);
    }

    // Parent takes undeflected damage if eligible
    CombatEntityView p_view{};
    TargetingState p_owner{};
    p.make_area_owner(ops.combat_flag_bits, p_view, p_owner);
    HitPoints* parent_hp = call_hit_points(ops, parent_id);
    if (parent_hp != nullptr &&
        !(ops.id_list_pool != nullptr && ops.id_list_pool->contains(p.hit_ids_idx, parent_id)) &&
        ReferenceValidator::shared_validate(
            p_owner, parent_tv, false, false, false, true, ops.validator_queries)) {
        int32_t hit_id = call_next_hit_id(ops);
        int32_t dmg = p.undeflected_damage(*ops.tables, ops.scaling_globals);
        if (p.has_action_holder) {
            dmg = call_listened_damage(p, ops, dmg, hit_id, parent_tv->crown_tower(), parent_id);
        }
        ProjectileChainState* chain = call_chain(ops, p.chain_pool_idx);
        bool listed = (ops.id_list_pool != nullptr) && (
            (group != nullptr && group->dooms(*ops.id_list_pool, parent_id)) ||
            (chain != nullptr && ops.id_list_pool->contains(chain->hit_ids_idx, parent_id)));
        if (!listed && ops.queue_deflected_hit_fn != nullptr) {
            ops.queue_deflected_hit_fn(ops.ctx, p, parent_id, dmg, hit_id);
        }
        if (group != nullptr && ops.id_list_pool != nullptr) {
            group->doom(*ops.id_list_pool, parent_id);
        }
        if (chain != nullptr && ops.id_list_pool != nullptr) {
            ops.id_list_pool->add_unique(chain->hit_ids_idx, parent_id);
        }
    }

    TurnKind turn_kind = TurnKind::AT_POINT;
    int32_t back_at_id = INVALID_ENTITY_ID;
    int32_t pt_x = 0;
    int32_t pt_y = 0;
    int32_t sent_at_id = INVALID_ENTITY_ID;

    if (rolling) {
        turn_kind = TurnKind::ROLLING;
    } else if (rootless) {
        turn_kind = TurnKind::ROOTLESS;
        pt_x = p.start_x;
        pt_y = p.start_y;
    } else if (tower_id != INVALID_ENTITY_ID) {
        turn_kind = TurnKind::AT_POINT;
        TargetView* ttv = call_target_view(ops, tower_id);
        if (ttv != nullptr && ttv->entity != nullptr) {
            pt_x = ttv->x();
            pt_y = ttv->y();
        }
    } else if (source_id == INVALID_ENTITY_ID) {
        turn_kind = TurnKind::AT_POINT;
        pt_x = area_source->x;
        pt_y = area_source->y;
    } else {
        turn_kind = TurnKind::AT_TARGET;
        int32_t rider_parent = ops.get_rider_parent_fn != nullptr
            ? ops.get_rider_parent_fn(ops.ctx, source_id) : INVALID_ENTITY_ID;
        back_at_id = (rider_parent != INVALID_ENTITY_ID) ? rider_parent : source_id;
        sent_at_id = (row.drag_back_speed >= 1) ? INVALID_ENTITY_ID : back_at_id;
    }

    if (as_one && ops.get_projectile_fn != nullptr) {
        int32_t snapshot_ids[MAX_GROUP_MEMBERS];
        int32_t snapshot_count = group->members.count;
        for (int32_t i = 0; i < snapshot_count; ++i) {
            snapshot_ids[i] = group->members.items[i];
        }
        for (int32_t i = 0; i < snapshot_count; ++i) {
            ProjectileState* member = ops.get_projectile_fn(ops.ctx, snapshot_ids[i]);
            if (member != nullptr) {
                execute_turn_once(*member, ops, turn_kind, parent_id, back_at_id, pt_x, pt_y);
            }
        }
    }
    execute_turn_once(p, ops, turn_kind, parent_id, back_at_id, pt_x, pt_y);
    if (rootless) {
        ProjectileEntityOps::finish_rootless(p, ops);
    }
    if (ops.on_projectile_deflected_fn != nullptr) {
        ops.on_projectile_deflected_fn(ops.ctx, deflector, p, parent_id, sent_at_id);
    }
    return true;
}

// ============================================================================
// AreaEffectOps
// Ported from AreaEffectEntity.java & BattleWorld.java @ c82e2d0f
// ============================================================================

namespace {

struct AreaValidatorCtx {
    const AreaEffectState* area = nullptr;
    const AreaEffectRow* row = nullptr;
    const AreaEffectHostOps* ops = nullptr;
};

bool area_non_char_accepts_cb(void* raw_ctx, const TargetView& target) {
    auto* c = static_cast<AreaValidatorCtx*>(raw_ctx);
    return AreaEffectOps::accepts(*c->area, *c->row, target, *c->ops);
}

struct AreaDamageCbCtx {
    AreaEffectState* area = nullptr;
    const AreaEffectRow* row = nullptr;
    const AreaEffectHostOps* ops = nullptr;
};

bool area_dmg_untouchable_cb(void* raw_ctx, const TargetView& victim) {
    auto* c = static_cast<AreaDamageCbCtx*>(raw_ctx);
    if (c->ops->is_passed_by_fn != nullptr && victim.entity != nullptr) {
        return c->ops->is_passed_by_fn(c->ops->ctx, victim.id(), c->row->affects_hidden != 0);
    }
    return false;
}

DamageResult area_dmg_damage_cb(void* raw_ctx, TargetView& victim, int32_t amount, int32_t /*hit_id*/) {
    auto* c = static_cast<AreaDamageCbCtx*>(raw_ctx);
    if (c->ops->deal_area_effect_damage_fn != nullptr && victim.entity != nullptr) {
        return c->ops->deal_area_effect_damage_fn(c->ops->ctx, *c->area, victim.id(), amount);
    }
    return DamageResult::nothing();
}

bool area_dmg_push_cb(void* raw_ctx, TargetView& victim, int32_t from_x, int32_t from_y, int32_t distance) {
    auto* c = static_cast<AreaDamageCbCtx*>(raw_ctx);
    if (c->ops->pushed_by_area_damage_fn != nullptr && victim.entity != nullptr) {
        return c->ops->pushed_by_area_damage_fn(c->ops->ctx, victim.id(), from_x, from_y, distance);
    }
    return false;
}

bool area_buff_reaches_cb(void* raw_ctx, const TargetView& target) {
    auto* c = static_cast<AreaValidatorCtx*>(raw_ctx);
    return AreaEffectOps::buff_reaches(*c->area, *c->row, target, *c->ops);
}

inline int32_t target_size_hp_shield(const AreaEffectHostOps& ops, int32_t entity_id) noexcept {
    if (ops.get_hit_points_fn == nullptr) return 0;
    HitPoints* hp = ops.get_hit_points_fn(ops.ctx, entity_id);
    return hp == nullptr ? 0 : wrap_add(hp->hit_points, hp->shield);
}

void pull_one_unit(
    const AreaEffectHostOps& ops,
    int32_t entity_id,
    int32_t dx, int32_t dy,
    const BuffRow& buff) noexcept {
    if (ops.get_movement_state_fn == nullptr || ops.get_unit_info_fn == nullptr ||
        ops.get_target_view_fn == nullptr) return;
    move::MovementState* mv = ops.get_movement_state_fn(ops.ctx, entity_id);
    TargetView* tv = ops.get_target_view_fn(ops.ctx, entity_id);
    if (mv == nullptr || tv == nullptr || tv->entity == nullptr) return;
    int32_t unit_row_id = INVALID_ROW_INDEX;
    bool is_clone = false;
    bool movement_on = false;
    bool layer_air = false;
    bool layer_hovering = false;
    if (!ops.get_unit_info_fn(ops.ctx, entity_id, &unit_row_id, &is_clone, &movement_on, &layer_air, &layer_hovering)) {
        return;
    }
    if (unit_row_id < 0 || static_cast<size_t>(unit_row_id) >= ops.tables->units.size()) return;
    const UnitRow& urow = ops.tables->units[static_cast<size_t>(unit_row_id)];
    move::BuffPush::push(
        *mv,
        dx, dy,
        buff.attract_percentage,
        buff.lateral_push_percentage,
        buff.push_mass_factor,
        buff.push_speed_factor,
        tv->entity->state,
        urow.speed,
        urow.jump_height,
        tv->entity->side,
        urow.mass,
        layer_air,
        layer_hovering);
}

void launch_area_proj_helper(
    AreaEffectState& area,
    const AreaEffectRow& row,
    const AreaEffectHostOps& ops,
    int32_t target_id,
    int32_t px, int32_t py) {
    if (area.is_clone) {
        throw std::logic_error("cloned area effect launching projectile is not modelled");
    }
    if (ops.launch_area_projectile_fn != nullptr) {
        ops.launch_area_projectile_fn(ops.ctx, area, row.projectile_id, target_id, px, py, row.projectile_start_height);
    } else if (ops.projectile_ops != nullptr && ops.projectile_ops->alloc_projectile_fn != nullptr) {
        ProjectileState* p = ops.projectile_ops->alloc_projectile_fn(ops.projectile_ops->ctx, row.projectile_id, area.side);
        if (p != nullptr) {
            ProjectileEntityOps::launch_from_area(*p, *ops.projectile_ops, area, target_id, px, py, row.projectile_start_height, px, py);
            if (ops.projectile_ops->register_projectile_fn != nullptr) {
                ops.projectile_ops->register_projectile_fn(ops.projectile_ops->ctx, *p, INVALID_ENTITY_ID);
            } else {
                ProjectileFlight::registration_pass(*p, *ops.projectile_ops, INVALID_ENTITY_ID);
            }
        }
    }
}

void area_spawn_step(AreaEffectState& area, const AreaEffectRow& row, const AreaEffectHostOps& ops,
                     int32_t before, int32_t after, int32_t radius) {
    int32_t delay = row.spawn_initial_delay_ms;
    int32_t interval = row.spawn_interval_ms;
    if (interval < 1) return;
    int32_t top = row.spawn_max_count;
    int32_t done = std::max(int32_t{0}, fixed::div(wrap_sub(before, delay), interval));
    int32_t due  = std::max(int32_t{0}, fixed::div(wrap_sub(after, delay), interval));
    if (top > 0) {
        done = std::min(top, done);
        due = std::min(top, due);
    }
    int32_t total = fixed::div(wrap_sub(area.lifetime(row), delay), interval);
    if (top != 0) {
        total = std::min(top, total);
    }
    if (total < 1) return;
    if (total > MAX_SPAWN_ORDER) total = MAX_SPAWN_ORDER;
    if (!area.has_spawn_order) {
        area.has_spawn_order = true;
        area.spawn_order_count = static_cast<int16_t>(total);
        if (ops.spawn_order_pool != nullptr) {
            if (area.spawn_order_idx < 0) {
                area.spawn_order_idx = ops.spawn_order_pool->alloc();
            }
            if (area.spawn_order_idx >= 0) {
                int32_t tmp_order[MAX_SPAWN_ORDER];
                if (ops.random != nullptr) {
                    AreaEffectOps::build_spawn_order(*ops.random, total, tmp_order);
                } else {
                    for (int32_t i = 0; i < total; ++i) tmp_order[i] = i;
                }
                for (int32_t i = 0; i < total; ++i) {
                    ops.spawn_order_pool->orders[area.spawn_order_idx][i] = static_cast<uint8_t>(tmp_order[i]);
                }
            }
        }
    }
    for (int32_t i = 0; i < due - done; ++i) {
        int32_t ord_val = (ops.spawn_order_pool != nullptr && area.spawn_order_idx >= 0)
            ? static_cast<int32_t>(ops.spawn_order_pool->orders[area.spawn_order_idx][done % total])
            : (done % total);
        int32_t angle = fixed::div(wrap_mul(ord_val, 360), total);
        if (ops.area_spawn_unit_fn != nullptr) {
            ops.area_spawn_unit_fn(ops.ctx, area, angle, radius);
        }
    }
}

void area_filter_hits(
    AreaEffectState& area, const AreaEffectRow& row, const AreaEffectHostOps& ops,
    int32_t start, int32_t speed, int32_t radius) {
    if (!AreaEffectState::filter_hit_due(row, start, speed)) return;

    int32_t listed[MAX_ENTITIES];
    int32_t listed_count = 0;
    if (row.shaped != 0 && row.shape_radius >= 1) {
        if (ops.shape_query_circle_fn != nullptr) {
            listed_count = ops.shape_query_circle_fn(ops.ctx, area, row.shape_radius, row.filter_id, listed, MAX_ENTITIES);
        }
    } else if (row.shaped != 0) {
        if (ops.shape_query_rect_fn != nullptr) {
            listed_count = ops.shape_query_rect_fn(
                ops.ctx, area, area.x, area.y,
                fixed::div(row.shape_width, 2), fixed::div(row.shape_height, 2),
                row.filter_id, listed, MAX_ENTITIES);
        }
    } else {
        if (ops.shape_query_circle_fn != nullptr) {
            listed_count = ops.shape_query_circle_fn(ops.ctx, area, radius, row.filter_id, listed, MAX_ENTITIES);
        }
    }

    // Nearest first (stable)
    stable_insertion_sort(listed, listed_count, [&](int32_t a, int32_t b) {
        TargetView* tva = ops.get_target_view_fn != nullptr ? ops.get_target_view_fn(ops.ctx, a) : nullptr;
        TargetView* tvb = ops.get_target_view_fn != nullptr ? ops.get_target_view_fn(ops.ctx, b) : nullptr;
        int32_t da = (tva != nullptr && tva->entity != nullptr)
            ? fixed::squared_distance(area.x, area.y, tva->x(), tva->y()) : INT32_MAX_VAL;
        int32_t db = (tvb != nullptr && tvb->entity != nullptr)
            ? fixed::squared_distance(area.x, area.y, tvb->x(), tvb->y()) : INT32_MAX_VAL;
        return da < db;
    });

    if (row.hit_biggest_targets != 0) {
        stable_insertion_sort(listed, listed_count, [&](int32_t a, int32_t b) {
            HitPoints* hpa = ops.get_hit_points_fn != nullptr ? ops.get_hit_points_fn(ops.ctx, a) : nullptr;
            HitPoints* hpb = ops.get_hit_points_fn != nullptr ? ops.get_hit_points_fn(ops.ctx, b) : nullptr;
            bool null_a = (hpa == nullptr);
            bool null_b = (hpb == nullptr);
            if (null_a != null_b) return !null_a; // non-null comes first
            if (null_a) return false;
            return target_size_hp_shield(ops, a) > target_size_hp_shield(ops, b);
        });
    }

    const BuffRow* buff = row.buff_id != INVALID_ROW_INDEX
        ? &ops.tables->buffs[static_cast<size_t>(row.buff_id)] : nullptr;
    int32_t left = row.maximum_targets > 0 ? row.maximum_targets : listed_count;
    bool first = true;

    for (int32_t i = 0; i < listed_count && left > 0; ++i) {
        int32_t tid = listed[i];
        int32_t urow = INVALID_ROW_INDEX;
        bool is_clone = false;
        bool movement_on = false;
        bool layer_air = false;
        bool layer_hovering = false;
        bool has_unit = ops.get_unit_info_fn != nullptr &&
                        ops.get_unit_info_fn(ops.ctx, tid, &urow, &is_clone, &movement_on, &layer_air, &layer_hovering);
        bool again = false;
        if (row.one_hit_per_target != 0 && ops.id_list_pool != nullptr) {
            if (ops.id_list_pool->contains(area.reached_idx, tid)) {
                if (row.continuous_pushback == 0 || !(has_unit && movement_on)) {
                    continue;
                }
                again = true;
            } else {
                ops.id_list_pool->add(area.reached_idx, tid);
            }
        }
        TargetView* tv = ops.get_target_view_fn != nullptr ? ops.get_target_view_fn(ops.ctx, tid) : nullptr;
        int32_t tx = (tv != nullptr && tv->entity != nullptr) ? tv->x() : area.x;
        int32_t ty = (tv != nullptr && tv->entity != nullptr) ? tv->y() : area.y;
        int32_t dx = wrap_sub(area.x, tx);
        int32_t dy = wrap_sub(area.y, ty);

        if (has_unit && movement_on) {
            if (row.pushback >= 1 && ops.pushed_by_area_filter_fn != nullptr) {
                ops.pushed_by_area_filter_fn(
                    ops.ctx, tid, area.x, area.y,
                    row.pushback, row.pushback_all != 0,
                    row.relative_pushback != 0, row.continuous_pushback != 0);
            }
            if (buff != nullptr && buff->attracts()) {
                pull_one_unit(ops, tid, dx, dy, *buff);
            }
        }
        if (again) continue;

        if (row.typed_damage_id != INVALID_ROW_INDEX && ops.queue_area_typed_damage_fn != nullptr) {
            ops.queue_area_typed_damage_fn(ops.ctx, area, tid, row.typed_damage_id);
        }
        if (row.on_hit_action_id != INVALID_ROW_INDEX && ops.schedule_action_on_entity_fn != nullptr) {
            ops.schedule_action_on_entity_fn(ops.ctx, tid, row.on_hit_action_id, area.id);
        }
        if (buff != nullptr) {
            int32_t time = row.buff_time_ms;
            if (row.cap_buff_time_to_area_effect_time != 0) {
                time = std::min(time, wrap_add(area.countdown, speed));
            }
            if (time >= 1 && ops.apply_buff_fn != nullptr) {
                int32_t parent_ent = buff->controlled_by_parent != 0 ? area.id : INVALID_ENTITY_ID;
                ops.apply_buff_fn(ops.ctx, tid, row.buff_id, time, area.packed_level, area.id, area.side, parent_ent);
            }
        }
        if (row.projectile_id != INVALID_ROW_INDEX && row.target_projectiles != 0) {
            launch_area_proj_helper(area, row, ops, tid, tx, ty);
        }
        if (first && row.on_hit_self_action_id != INVALID_ROW_INDEX && ops.schedule_action_on_area_fn != nullptr) {
            ops.schedule_action_on_area_fn(ops.ctx, area, row.on_hit_self_action_id, tid);
        }
        if (row.expire_on_trigger != 0) {
            area.countdown = -1;
            break;
        }
        --left;
        first = false;
    }

    if (row.projectile_id != INVALID_ROW_INDEX && row.target_projectiles == 0) {
        launch_area_proj_helper(area, row, ops, INVALID_ENTITY_ID, area.x, area.y);
    }
}

void area_shape_hits(
    AreaEffectState& area, const AreaEffectRow& row, const AreaEffectHostOps& ops, int32_t hits) {
    int32_t listed[MAX_ENTITIES];
    int32_t count = ops.shape_query_rect_fn != nullptr
        ? ops.shape_query_rect_fn(
            ops.ctx, area, area.x, area.y,
            fixed::div(row.shape_width, 2), fixed::div(row.shape_height, 2),
            row.filter_id, listed, MAX_ENTITIES)
        : 0;
    if (row.on_hit_action_id == INVALID_ROW_INDEX || ops.schedule_action_on_entity_fn == nullptr) return;
    for (int32_t h = 0; h < hits; ++h) {
        for (int32_t i = 0; i < count; ++i) {
            ops.schedule_action_on_entity_fn(ops.ctx, listed[i], row.on_hit_action_id, area.id);
        }
    }
}

void area_circle_shape_hits(
    AreaEffectState& area, const AreaEffectRow& row, const AreaEffectHostOps& ops,
    int32_t hits, int32_t damage) {
    int32_t listed[MAX_ENTITIES];
    int32_t count = ops.shape_query_circle_fn != nullptr
        ? ops.shape_query_circle_fn(ops.ctx, area, row.shape_radius, row.filter_id, listed, MAX_ENTITIES)
        : 0;
    int32_t tower = DirectHit::crown_tower_damage(row.crown_tower_damage_percent, damage);
    for (int32_t h = 0; h < hits; ++h) {
        for (int32_t i = 0; i < count; ++i) {
            int32_t tid = listed[i];
            if (row.on_hit_action_id != INVALID_ROW_INDEX && ops.schedule_action_on_entity_fn != nullptr) {
                ops.schedule_action_on_entity_fn(ops.ctx, tid, row.on_hit_action_id, area.id);
            }
            if (damage >= 1 && ops.queue_circle_shape_typed_hit_fn != nullptr) {
                TargetView* tv = ops.get_target_view_fn != nullptr ? ops.get_target_view_fn(ops.ctx, tid) : nullptr;
                bool is_ct = (tv != nullptr && tv->crown_tower());
                ops.queue_circle_shape_typed_hit_fn(ops.ctx, area, tid, row.damage_type_id, is_ct ? tower : damage);
            }
            if (row.pushback >= 1 && ops.pushed_by_circle_shape_fn != nullptr) {
                ops.pushed_by_circle_shape_fn(ops.ctx, tid, area.x, area.y, row.pushback);
            }
        }
    }
}

void area_on_hit_actions(
    AreaEffectState& area, const AreaEffectRow& row, const AreaEffectHostOps& ops,
    int32_t radius, int32_t hits) {
    if (ops.index_query_characters_circle_fn == nullptr) return;
    int32_t found[MAX_ENTITIES];
    int32_t count = ops.index_query_characters_circle_fn(ops.ctx, area.x, area.y, radius, found, MAX_ENTITIES);
    for (int32_t h = 0; h < hits; ++h) {
        for (int32_t i = 0; i < count; ++i) {
            int32_t tid = found[i];
            TargetView* tv = ops.get_target_view_fn != nullptr ? ops.get_target_view_fn(ops.ctx, tid) : nullptr;
            if (tv == nullptr || tv->entity == nullptr) continue;
            HitPoints* hp = ops.get_hit_points_fn != nullptr ? ops.get_hit_points_fn(ops.ctx, tid) : nullptr;
            if (!HitPoints::is_alive(hp)) continue;
            if (row.ignore_buildings != 0 && tv->building()) continue;
            if (row.affects_hidden == 0 && ops.is_hidden_fn != nullptr && ops.is_hidden_fn(ops.ctx, tid)) continue;
            bool same_team = (tv->entity->side & 1) == (area.side & 1);
            if (same_team ? (row.only_enemies != 0) : (row.only_own_troops != 0)) continue;
            bool air = tv->air();
            if ((row.hits_air == 0 && air) || (row.hits_ground == 0 && !air)) continue;
            if (ops.is_untouchable_fn != nullptr && ops.is_untouchable_fn(ops.ctx, tid, true)) continue;
            if (row.one_hit_per_target != 0 && ops.id_list_pool != nullptr && ops.id_list_pool->contains(area.reached_idx, tid)) continue;
            if (!AreaEffectOps::on_hit_filter(area, row, *tv, ops)) continue;
            if (ops.schedule_action_on_entity_fn != nullptr) {
                ops.schedule_action_on_entity_fn(ops.ctx, tid, row.on_hit_action_id, area.id);
            }
            if (row.one_hit_per_target != 0 && ops.id_list_pool != nullptr) {
                ops.id_list_pool->add(area.reached_idx, tid);
            }
        }
    }
}

void area_circle_hit_damage(
    AreaEffectState& area, const AreaEffectRow& row, const AreaEffectHostOps& ops,
    int32_t radius, int32_t damage) {
    int32_t tower = DirectHit::crown_tower_damage(row.crown_tower_damage_percent, damage);
    AreaDamageSpec spec{};
    spec.x = area.x;
    spec.y = area.y;
    spec.radius = radius;
    spec.damage = damage;
    spec.tower_damage = tower;
    spec.hit_id = 0;
    spec.limit = row.maximum_targets;
    spec.own_side = (row.only_enemies == 0);
    spec.hits_air = (row.hits_air != 0);
    spec.hits_ground = (row.hits_ground != 0);
    spec.split = (row.shared_damage != 0);
    spec.push = row.pushback;
    spec.push_x = area.x;
    spec.push_y = area.y;

    TargetView* entities[MAX_ENTITIES];
    int32_t count = ops.list_present_targets_fn != nullptr
        ? ops.list_present_targets_fn(ops.ctx, entities, MAX_ENTITIES) : 0;

    CombatEntityView oview{};
    TargetingState owner_state{};
    area.make_owner_view(ops.combat_flag_bits, oview, owner_state);

    AreaValidatorCtx vctx{&area, &row, &ops};
    ValidatorQueries vq = ValidatorQueries::standard_1v1();
    vq.ctx = &vctx;
    vq.non_character_owner_accepts_fn = &area_non_char_accepts_cb;

    AreaDamageCbCtx dctx{&area, &row, &ops};
    AreaDamageQueries dq{};
    dq.ctx = &dctx;
    dq.untouchable_fn = &area_dmg_untouchable_cb;
    dq.damage_fn = &area_dmg_damage_cb;
    dq.push_fn = &area_dmg_push_cb;

    AreaDamageOutcome outcome{};
    AreaDamage::damage(
        owner_state, entities, count, spec, nullptr, vq, dq,
        ops.on_area_effect_damaged_fn != nullptr ? &outcome : nullptr);
    if (ops.on_area_effect_damaged_fn != nullptr) {
        ops.on_area_effect_damaged_fn(ops.ctx, area, spec, outcome);
    }
}

void area_circle_pull(
    AreaEffectState& area, const AreaEffectRow& row, const AreaEffectHostOps& ops,
    int32_t radius, const BuffRow& buff) {
    if (ops.list_live_entities_fn == nullptr || ops.get_target_view_fn == nullptr) return;
    int32_t live[MAX_ENTITIES];
    int32_t count = ops.list_live_entities_fn(ops.ctx, live, MAX_ENTITIES);

    CombatEntityView oview{};
    TargetingState owner_state{};
    area.make_owner_view(ops.combat_flag_bits, oview, owner_state);
    AreaValidatorCtx vctx{&area, &row, &ops};
    ValidatorQueries vq = ValidatorQueries::standard_1v1();
    vq.ctx = &vctx;
    vq.non_character_owner_accepts_fn = &area_non_char_accepts_cb;

    for (int32_t i = 0; i < count; ++i) {
        int32_t eid = live[i];
        TargetView* tv = ops.get_target_view_fn(ops.ctx, eid);
        if (tv == nullptr || tv->entity == nullptr) continue;
        if (!shape_tests::within_circle_shape(*tv->entity, area.x, area.y, radius)) continue;
        if (tv->building()) continue;
        if (!ReferenceValidator::shared_validate(owner_state, tv, false, false, true, false, vq)) continue;
        int32_t urow = INVALID_ROW_INDEX;
        bool is_clone = false, mov_on = false, air = false, hov = false;
        if (ops.get_unit_info_fn == nullptr ||
            !ops.get_unit_info_fn(ops.ctx, eid, &urow, &is_clone, &mov_on, &air, &hov) ||
            !mov_on) {
            continue;
        }
        pull_one_unit(ops, eid, wrap_sub(area.x, tv->x()), wrap_sub(area.y, tv->y()), buff);
    }
}

int32_t area_choose_biggest(
    AreaEffectState& area, const AreaEffectRow& row, const AreaEffectHostOps& ops, int32_t radius) {
    if (ops.list_live_entities_fn == nullptr || ops.get_target_view_fn == nullptr) {
        return INVALID_ENTITY_ID;
    }
    int32_t live[MAX_ENTITIES];
    int32_t count = ops.list_live_entities_fn(ops.ctx, live, MAX_ENTITIES);

    CombatEntityView oview{};
    TargetingState owner_state{};
    area.make_owner_view(ops.combat_flag_bits, oview, owner_state);
    AreaValidatorCtx vctx{&area, &row, &ops};
    ValidatorQueries vq = ValidatorQueries::standard_1v1();
    vq.ctx = &vctx;
    vq.non_character_owner_accepts_fn = &area_non_char_accepts_cb;

    int32_t best_id = INVALID_ENTITY_ID;
    int32_t most = -1;
    for (int32_t i = 0; i < count; ++i) {
        int32_t eid = live[i];
        if (ops.id_list_pool != nullptr && ops.id_list_pool->contains(area.struck_idx, eid)) continue;
        TargetView* tv = ops.get_target_view_fn(ops.ctx, eid);
        if (tv == nullptr || tv->entity == nullptr) continue;
        bool in_circle = shape_tests::within_circle_shape(*tv->entity, area.x, area.y, radius);
        if (!ReferenceValidator::shared_validate(
                owner_state, tv, row.only_own_troops != 0, false, false, true, vq)) {
            continue;
        }
        bool air = tv->air();
        if ((row.hits_air == 0 && air) || (row.hits_ground == 0 && !air) || !in_circle) {
            continue;
        }
        int32_t sz = target_size_hp_shield(ops, eid);
        if (best_id == INVALID_ENTITY_ID || most < sz) {
            best_id = eid;
            most = sz;
        }
    }
    return best_id;
}

bool area_circle_hits(
    AreaEffectState& area, const AreaEffectRow& row, const AreaEffectHostOps& ops,
    int32_t hits, int32_t radius, int32_t damage, int32_t speed, int32_t hit, int32_t bound) {
    if (row.on_hit_action_id != INVALID_ROW_INDEX && hits >= 1) {
        area_on_hit_actions(area, row, ops, radius, hits);
    }
    for (int32_t i = 0; i < hits; ++i) {
        if (damage >= 1) {
            area_circle_hit_damage(area, row, ops, radius, damage);
        }
        if (row.buff_id != INVALID_ROW_INDEX) {
            int32_t time = row.buff_time_ms;
            if (row.cap_buff_time_to_area_effect_time != 0) {
                time = std::min(time, wrap_add(area.countdown, speed));
            }
            const BuffRow& buff = ops.tables->buffs[static_cast<size_t>(row.buff_id)];
            if (buff.attracts()) {
                area_circle_pull(area, row, ops, radius, buff);
            }
            if (time >= 1) {
                AreaValidatorCtx vctx{&area, &row, &ops};
                int32_t targets[MAX_ENTITIES];
                int32_t tcount = AreaEffectOps::collect_buff_targets(
                    ops, area.x, area.y, radius, buff, AREA_EFFECT_BUFF_LIMIT,
                    &area_buff_reaches_cb, &vctx, targets, MAX_ENTITIES);
                if (ops.apply_buff_fn != nullptr) {
                    int32_t parent_ent = buff.controlled_by_parent != 0 ? area.id : INVALID_ENTITY_ID;
                    for (int32_t j = 0; j < tcount; ++j) {
                        ops.apply_buff_fn(ops.ctx, targets[j], row.buff_id, time, area.packed_level, area.id, area.side, parent_ent);
                    }
                }
            }
        }
    }
    if (row.projectile_id == INVALID_ROW_INDEX || hit <= bound) {
        return true;
    }
    int32_t sx = area.x;
    int32_t sy = area.y;
    int32_t target_id = INVALID_ENTITY_ID;
    if (row.hit_biggest_targets != 0) {
        target_id = area_choose_biggest(area, row, ops, radius);
        if (target_id == INVALID_ENTITY_ID) {
            return false;
        }
        if (ops.id_list_pool != nullptr) {
            ops.id_list_pool->add(area.struck_idx, target_id);
        }
        TargetView* tv = ops.get_target_view_fn != nullptr ? ops.get_target_view_fn(ops.ctx, target_id) : nullptr;
        if (tv != nullptr && tv->entity != nullptr) {
            sx = tv->x();
            sy = tv->y();
        }
    }
    launch_area_proj_helper(area, row, ops, target_id, sx, sy);
    return true;
}

} // namespace

void AreaEffectOps::on_registered(AreaEffectState& area, const AreaEffectHostOps& ops) {
    const AreaEffectRow& row = ops.tables->area_effects[static_cast<size_t>(area.row_index)];
    if (row.on_starting_action_id != INVALID_ROW_INDEX && ops.schedule_action_on_area_fn != nullptr) {
        ops.schedule_action_on_area_fn(ops.ctx, area, row.on_starting_action_id, area.id);
    }
}

void AreaEffectOps::post_hook(AreaEffectState& area, const AreaEffectHostOps& ops) {
    const AreaEffectRow& row = ops.tables->area_effects[static_cast<size_t>(area.row_index)];
    if (area.follow_id != INVALID_ENTITY_ID && ops.get_follow_pos_fn != nullptr) {
        int32_t fx = 0, fy = 0;
        if (ops.get_follow_pos_fn(ops.ctx, area.follow_id, &fx, &fy)) {
            area.x = wrap_add(area.follow_offset_x, fx);
            area.y = wrap_add(wrap_mul(area_y_direction(area.side), area.follow_offset_y), fy);
        }
    }
    int32_t life = row.life_duration_ms;
    int32_t start = wrap_sub(life, area.countdown);
    area.countdown = wrap_sub(area.countdown, PROJ_STEP_MS);
    int32_t end = wrap_sub(life, area.countdown);
    int32_t speed = row.hit_speed_ms;
    int32_t hit = 0;
    int32_t bound = 0;
    if (speed >= 1) {
        hit = fixed::div(wrap_add(row.hit_speed_offset_ms, end), speed);
        bound = fixed::div(wrap_add(row.hit_speed_offset_ms, start), speed);
    } else if (speed == 0) {
        hit = 1;
        bound = start > 0 ? 1 : 0;
    }
    int32_t hits = row.filter_hits != 0
        ? (AreaEffectState::filter_hit_due(row, start, speed) ? 1 : 0)
        : wrap_sub(hit, bound);
    int32_t radius = area.radius_now(row);
    int32_t damage = LevelScaling::scale(
        ops.scaling_globals, row.damage, area.packed_level,
        ScalingMode::CARD_DAMAGE, &rarity_table_for_id(row.rarity_id));

    if (row.spawn_character_unit_id != INVALID_ROW_INDEX) {
        area_spawn_step(area, row, ops, start, end, radius);
    }
    if (!area.chained && row.spawn_area_effect_id != INVALID_ROW_INDEX) {
        const AreaEffectRow& chained_row = ops.tables->area_effects[static_cast<size_t>(row.spawn_area_effect_id)];
        if (!area_chains_only_hits(chained_row) && area.is_clone) {
            throw std::logic_error("cloned area effect chaining non-hit-only area effect is not modelled");
        }
        area.chained = true;
        if (ops.create_chained_area_effect_fn != nullptr) {
            ops.create_chained_area_effect_fn(
                ops.ctx, area, row.spawn_area_effect_id, area.x, area.y, area.side, area.packed_level);
        }
    }
    if (row.filter_hits != 0) {
        area_filter_hits(area, row, ops, start, speed, radius);
        if (area.countdown < 0 && row.on_life_time_end_action_id != INVALID_ROW_INDEX &&
            ops.schedule_action_on_area_fn != nullptr) {
            ops.schedule_action_on_area_fn(ops.ctx, area, row.on_life_time_end_action_id, area.id);
        }
        return;
    }
    if (row.shaped != 0 && row.shape_radius >= 1) {
        area_circle_shape_hits(area, row, ops, hits, damage);
    } else if (row.shaped != 0) {
        area_shape_hits(area, row, ops, hits);
    } else if (!area_circle_hits(area, row, ops, hits, radius, damage, speed, hit, bound)) {
        return;
    }
    if (area.countdown < 0 && row.on_life_time_end_action_id != INVALID_ROW_INDEX &&
        ops.schedule_action_on_area_fn != nullptr) {
        ops.schedule_action_on_area_fn(ops.ctx, area, row.on_life_time_end_action_id, area.id);
    }
}

bool AreaEffectOps::accepts(
    const AreaEffectState& /*area*/,
    const AreaEffectRow& row,
    const TargetView& target,
    const AreaEffectHostOps& ops) noexcept {
    if (target.entity == nullptr) return false;
    if (target.building() && row.ignore_buildings != 0) {
        return false;
    }
    if (row.buff_id != INVALID_ROW_INDEX && ops.get_unit_info_fn != nullptr) {
        int32_t urow = INVALID_ROW_INDEX;
        bool is_clone = false, mov = false, air = false, hov = false;
        if (ops.get_unit_info_fn(ops.ctx, target.id(), &urow, &is_clone, &mov, &air, &hov) && is_clone) {
            const BuffRow& brow = ops.tables->buffs[static_cast<size_t>(row.buff_id)];
            if (brow.heal_per_second >= 1) {
                return false;
            }
        }
    }
    if (target.entity->type != ReferenceValidator::TYPE_CHARACTER) {
        return true;
    }
    if (row.hits_air != 0) {
        return row.hits_ground != 0 || target.air();
    }
    return !target.air() && row.hits_ground != 0;
}

bool AreaEffectOps::buff_reaches(
    const AreaEffectState& area,
    const AreaEffectRow& row,
    const TargetView& target,
    const AreaEffectHostOps& ops) noexcept {
    if (target.entity == nullptr) return false;
    bool same_team = ((area.side & 1) == 0) == ((target.entity->side & 1) == 0);
    if (!same_team && row.only_own_troops != 0) return false;
    if (same_team && row.only_enemies != 0) return false;
    HitPoints* hp = ops.get_hit_points_fn != nullptr ? ops.get_hit_points_fn(ops.ctx, target.id()) : nullptr;
    if (!HitPoints::is_alive(hp)) return false;
    if (ops.is_passed_by_fn != nullptr && ops.is_passed_by_fn(ops.ctx, target.id(), row.affects_hidden != 0)) {
        return false;
    }
    if (ops.is_untouchable_fn != nullptr && ops.is_untouchable_fn(ops.ctx, target.id(), true)) {
        return false;
    }
    if (target.entity->state == entity_state::WAITING_TO_DEPLOY) return false;
    if (target.building() && row.ignore_buildings != 0) return false;
    if ((target.entity->flags & target.entity->resolved_flag_bits().untargetable) != 0) return false;
    return accepts(area, row, target, ops);
}

bool AreaEffectOps::on_hit_filter(
    const AreaEffectState& area,
    const AreaEffectRow& row,
    const TargetView& target,
    const AreaEffectHostOps& ops) noexcept {
    if (target.entity == nullptr) return false;
    if (target.building() && row.ignore_buildings != 0) return false;
    uint64_t flags = target.entity->flags;
    CombatEntityFlags bits = target.entity->resolved_flag_bits();
    if ((flags & bits.untargetable) != 0) return false;
    if (row.cloning != 0) {
        // no_clone bit comes from GameTables::entity_flags
        if (ops.tables != nullptr) {
            uint64_t no_clone_lo = ops.tables->entity_flags.no_clone.lo;
            if ((flags & no_clone_lo) != 0) return false;
        }
        int32_t urow = INVALID_ROW_INDEX;
        bool is_clone = false, mov = false, air = false, hov = false;
        if (ops.get_unit_info_fn != nullptr &&
            ops.get_unit_info_fn(ops.ctx, target.id(), &urow, &is_clone, &mov, &air, &hov)) {
            if (is_clone) return false;
            if (urow >= 0 && static_cast<size_t>(urow) < ops.tables->units.size() &&
                ops.tables->units[static_cast<size_t>(urow)].ignore_clone != 0) {
                return false;
            }
        }
        HitPoints* hp = ops.get_hit_points_fn != nullptr ? ops.get_hit_points_fn(ops.ctx, target.id()) : nullptr;
        if (!HitPoints::is_alive(hp)) return false;
    } else {
        if (ops.is_untouchable_fn != nullptr && ops.is_untouchable_fn(ops.ctx, target.id(), true)) {
            return false;
        }
    }
    return accepts(area, row, target, ops);
}

void AreaEffectOps::build_spawn_order(BattleRandom& rng, int32_t total, int32_t* out_order) noexcept {
    for (int32_t i = 0; i < total; ++i) {
        out_order[i] = i;
    }
    int32_t pairs = std::max(wrap_mul(total, 50), int32_t{1});
    for (int32_t p = pairs; p > 0; --p) {
        int32_t i = rng.next(total);
        int32_t j = rng.next(total);
        if (i != j) {
            int32_t tmp = out_order[i];
            out_order[i] = out_order[j];
            out_order[j] = tmp;
        }
    }
}

int32_t AreaEffectOps::collect_buff_targets(
    const AreaEffectHostOps& ops,
    int32_t cx, int32_t cy, int32_t radius,
    const BuffRow& buff,
    int32_t limit,
    bool (*reaches_fn)(void* ctx, const TargetView& target),
    void* reaches_ctx,
    int32_t* out_ids,
    int32_t max_out) noexcept {
    if (ops.list_present_targets_fn == nullptr || out_ids == nullptr || max_out <= 0) return 0;
    bool damaging = buff_damage_per_second(buff, 0, ops.scaling_globals) > 0;
    bool tower_taken = false;
    TargetView* present[MAX_ENTITIES];
    int32_t count = ops.list_present_targets_fn(ops.ctx, present, MAX_ENTITIES);
    int32_t out_count = 0;
    for (int32_t i = 0; i < count; ++i) {
        if (out_count >= limit || out_count >= max_out) break;
        TargetView* tv = present[i];
        if (tv == nullptr || tv->entity == nullptr) continue;
        if (!shape_tests::within_circle_shape(*tv->entity, cx, cy, radius) ||
            !reaches_fn(reaches_ctx, *tv)) {
            continue;
        }
        if (tv->tower_flag()) {
            bool skip = damaging && tower_taken;
            tower_taken |= damaging;
            if (skip) continue;
        }
        if (!reaches_fn(reaches_ctx, *tv)) continue;
        out_ids[out_count++] = tv->id();
    }
    return out_count;
}

// ============================================================================
// ExecutionerRunOps
// Ported from ExecutionerRun.java @ c82e2d0f
// ============================================================================

void ExecutionerRunOps::init(
    ExecutionerRunState& run,
    const ProjectileState& axe,
    const ProjectileRow& axe_row,
    int32_t damage,
    int32_t strong_damage,
    int32_t strong_damage_range,
    int32_t first_strong_hit_pushback,
    int32_t strong_hit_action_id) noexcept {
    run = ExecutionerRunState{};
    run.projectile_id = axe.id;
    run.packed_level = axe.packed_level;
    run.rarity_id = axe_row.rarity_id;
    run.last_hit_id = -1;
    run.damage = damage;
    run.strong_damage = strong_damage;
    run.strong_damage_range = strong_damage_range;
    run.first_strong_hit_pushback = first_strong_hit_pushback;
    run.strong_hit_action_id = strong_hit_action_id;
    run.active = true;
}

int32_t ExecutionerRunOps::edge_distance(
    const ProjectileState& axe, const TargetView& target) noexcept {
    int32_t sq = fixed::guarded_sum_of_squares(
        wrap_sub(target.x(), axe.start_x), wrap_sub(target.y(), axe.start_y));
    return wrap_sub(fixed::isqrt(sq), target.radius());
}

int32_t ExecutionerRunOps::damage(
    ExecutionerRunState& run,
    const ProjectileState& axe,
    const ProjectileHostOps& ops,
    int32_t in_damage,
    int32_t hit_id,
    int32_t target_id) {
    run.last_hit_id = hit_id;
    TargetView* tv = call_target_view(ops, target_id);
    if (tv == nullptr || tv->entity == nullptr) {
        return in_damage;
    }
    int32_t edge = edge_distance(axe, *tv);
    bool strong = edge < run.strong_damage_range;
    return LevelScaling::scale(
        ops.scaling_globals,
        strong ? run.strong_damage : run.damage,
        run.packed_level,
        ScalingMode::CARD_DAMAGE,
        &rarity_table_for_id(run.rarity_id));
}

void ExecutionerRunOps::hit(
    const ExecutionerRunState& run,
    ProjectileState& axe,
    const ProjectileHostOps& ops,
    int32_t hit_id,
    int32_t target_id) {
    if (run.last_hit_id != hit_id || target_id == INVALID_ENTITY_ID) return;
    TargetView* tv = call_target_view(ops, target_id);
    if (tv == nullptr || tv->entity == nullptr) return;
    if (edge_distance(axe, *tv) >= run.strong_damage_range) return;
    if (run.strong_hit_action_id != INVALID_ROW_INDEX && ops.schedule_action_on_entity_fn != nullptr) {
        // delay_override_ms = 0, cause = target itself (exact crforge ExecutionerRun#hit)
        ops.schedule_action_on_entity_fn(ops.ctx, target_id, run.strong_hit_action_id, target_id, 0);
    }
    const ProjectileRow& row = ops.tables->projectiles[static_cast<size_t>(axe.row_index)];
    int32_t half = half_toward_zero(row.pingpong_visual_time_ms);
    if (axe.pingpong_time_ms < half && ops.axe_push_fn != nullptr) {
        ops.axe_push_fn(ops.ctx, axe, target_id, axe.start_x, axe.start_y, run.first_strong_hit_pushback, hit_id);
    }
}

// ============================================================================
// RollingRunOps
// Ported from RollingRun.java & BattleWorld#rollBlocked @ c82e2d0f
// ============================================================================

bool RollingRunOps::roll_blocked(const TileMap& tile_map, int32_t x, int32_t y) noexcept {
    if ((x | y) < 0 || x >= tile_map.width_units() || y >= tile_map.height_units()) {
        return true;
    }
    int32_t col = fixed::div(x, TileMap::CELL_UNITS) & ~1;
    int32_t row = fixed::div(y, TileMap::CELL_UNITS) & ~1;
    for (int32_t j = 0; j < 2; ++j) {
        for (int32_t i = 0; i < 2; ++i) {
            if (tile_map.bits_unchecked(col + i, row + j) == ROLL_BLOCKING_CELL) {
                return true;
            }
        }
    }
    return false;
}

void RollingRunOps::compute_destination(
    RollingRunState& run,
    const ProjectileState& p,
    const TileMap& tile_map,
    int32_t dx, int32_t dy) noexcept {
    int32_t x = p.x;
    int32_t y = p.y;
    int32_t width = tile_map.width;
    int32_t half = half_toward_zero(width);
    int32_t tx = wrap_add(fixed::div(x, TileMap::CELL_UNITS) >= half ? wrap_neg(dx) : dx, x);
    int32_t ty = wrap_add((p.side & 1) != 0 ? wrap_neg(dy) : dy, y);
    Vec2i step{wrap_sub(tx, x), wrap_sub(ty, y)};
    int32_t distance = fixed::normalize(step, ROLL_WALK_BACK);
    run.destination_x = x;
    run.destination_y = y;
    if (distance < 0) return;
    int32_t walked = 0;
    while (true) {
        if (!roll_blocked(tile_map, tx, ty)) {
            run.destination_x = tx;
            run.destination_y = ty;
            return;
        }
        walked = wrap_add(walked, ROLL_WALK_BACK);
        tx = wrap_sub(tx, step.x);
        ty = wrap_sub(ty, step.y);
        if (walked > distance) return;
    }
}

void RollingRunOps::start(
    RollingRunState& run,
    ProjectileState& p,
    const ProjectileHostOps& ops,
    int32_t speed,
    int32_t distance_x,
    int32_t distance_y,
    int32_t radius,
    int32_t target_filter_id,
    int32_t buff_on_hit_id,
    int32_t buff_time_ms) {
    run = RollingRunState{};
    run.projectile_id = p.id;
    run.speed = speed;
    run.distance_x = distance_x;
    run.distance_y = distance_y;
    run.radius = radius;
    run.target_filter_id = target_filter_id;
    run.buff_on_hit_id = buff_on_hit_id;
    run.buff_time_ms = buff_time_ms;
    run.active = true;
    ProjectileDeflection::roll_deflection_pass(p, ops);
    const TileMap& map = ops.tile_map != nullptr ? *ops.tile_map : TileMap::standard_1v1();
    compute_destination(run, p, map, distance_x, distance_y);
}

namespace {
void rolling_hit_pass(RollingRunState& run, ProjectileState& p, const ProjectileHostOps& ops) {
    if (ops.roll_query_fn == nullptr) return;
    int32_t found[MAX_ENTITIES];
    int32_t count = ops.roll_query_fn(ops.ctx, p, run.radius, run.target_filter_id, found, MAX_ENTITIES);
    for (int32_t i = 0; i < count; ++i) {
        int32_t eid = found[i];
        if (run.hit_ids.contains(eid)) continue;
        run.hit_ids.add(eid);
        if (ops.roll_buff_fn != nullptr) {
            ops.roll_buff_fn(ops.ctx, p, eid, run.buff_on_hit_id, run.buff_time_ms);
        } else if (ops.apply_buff_fn != nullptr) {
            ops.apply_buff_fn(ops.ctx, eid, run.buff_on_hit_id, run.buff_time_ms, p.packed_level, p.id, p.side, INVALID_ENTITY_ID);
        }
    }
}
} // namespace

void RollingRunOps::update(
    RollingRunState& run, ProjectileState& p, const ProjectileHostOps& ops) {
    if (!run.active || run.finished) return;
    if (p.deflections > run.seen_deflections) {
        run.seen_deflections = p.deflections;
        const TileMap& map = ops.tile_map != nullptr ? *ops.tile_map : TileMap::standard_1v1();
        compute_destination(
            run, p, map,
            wrap_sub(run.distance_x, run.rolled_x),
            wrap_sub(run.distance_y, run.rolled_y));
    }
    rolling_hit_pass(run, p, ops);
    int32_t x = p.x;
    int32_t y = p.y;
    int32_t dx = wrap_sub(run.destination_x, x);
    int32_t dy = wrap_sub(run.destination_y, y);
    // Exact crforge: plain root of wrapped sum, not guarded
    int32_t sum = wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy));
    int32_t distance = sum < 0 ? 0 : fixed::isqrt(sum);
    if (run.speed < distance) {
        int32_t sx = fixed::div(wrap_mul(run.speed, dx), distance);
        int32_t sy = fixed::div(wrap_mul(run.speed, dy), distance);
        p.move_to(wrap_add(x, sx), wrap_add(y, sy), p.z);
        run.rolled_x = wrap_add(run.rolled_x, sx);
        run.rolled_y = wrap_add(run.rolled_y, sy);
        ProjectileDeflection::roll_deflection_pass(p, ops);
        return;
    }
    p.move_to(run.destination_x, run.destination_y, p.z);
    rolling_hit_pass(run, p, ops);
    ProjectileEntityOps::release(p, ops);
    run.finished = true;
}

// ============================================================================
// CaptureRunOps
// Ported from CaptureRun.java @ c82e2d0f
// ============================================================================

void CaptureRunOps::init(
    CaptureRunState& run,
    int32_t owner_id,
    int32_t owner_kind,
    const CaptureRunColumns& columns) noexcept {
    run = CaptureRunState{};
    run.owner_id = owner_id;
    run.owner_kind = owner_kind;
    run.columns = columns;
    run.active = true;
}

namespace {

int32_t capture_find_nearest(
    const CaptureHostOps& ops, const int32_t* ids, int32_t count, int32_t x, int32_t y) noexcept {
    int32_t best_sq = INT32_MAX_VAL;
    int32_t best_idx = 0;
    for (int32_t i = 0; i < count; ++i) {
        int32_t ux = 0, uy = 0;
        if (ops.get_unit_pos_fn != nullptr) {
            ops.get_unit_pos_fn(ops.ctx, ids[i], &ux, &uy);
        }
        int32_t dx = wrap_sub(x, ux);
        int32_t dy = wrap_sub(y, uy);
        int32_t sq = wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy));
        if (sq < best_sq) {
            best_sq = sq;
            best_idx = i;
        }
    }
    return best_idx;
}

bool capture_contains(const CaptureRunState& run, int32_t id) noexcept {
    for (int32_t i = 0; i < run.captured_count; ++i) {
        if (run.captured[i] == id) return true;
    }
    return false;
}

void capture_add_unit(
    CaptureRunState& run, const CaptureHostOps& ops,
    int32_t unit_id, int32_t cx, int32_t cy) {
    if (run.captured_count >= MAX_CAPTURE_SLOTS) return;
    int32_t ux = 0, uy = 0;
    if (ops.get_unit_pos_fn != nullptr) {
        ops.get_unit_pos_fn(ops.ctx, unit_id, &ux, &uy);
    }
    run.captured[run.captured_count] = unit_id;
    run.times_ms[run.captured_count] = 0;
    ++run.captured_count;
    if (run.lengths_count < MAX_CAPTURE_LENGTHS) {
        run.lengths[run.lengths_count++] = fixed::guarded_distance(wrap_sub(cx, ux), wrap_sub(cy, uy));
    }
    if (!run.first_captured) {
        run.first_captured = true;
        if (run.columns.on_first_capture_action_id != INVALID_ROW_INDEX && ops.schedule_on_owner_fn != nullptr) {
            ops.schedule_on_owner_fn(ops.ctx, run.owner_id, unit_id, run.columns.on_first_capture_action_id);
        }
    }
    if (run.columns.action_on_captured_object_id != INVALID_ROW_INDEX && ops.schedule_on_unit_fn != nullptr) {
        ops.schedule_on_unit_fn(ops.ctx, unit_id, run.owner_id, run.columns.action_on_captured_object_id);
    }
    if (run.columns.buff_during_capture_id != INVALID_ROW_INDEX && ops.buff_fn != nullptr) {
        ops.buff_fn(ops.ctx, run.owner_id, unit_id, run.columns.buff_during_capture_id, CAPTURE_BUFF_MS);
    }
}

bool capture_drag_one(
    CaptureRunState& run, const CaptureHostOps& ops,
    int32_t unit_id, int32_t t, int32_t length) {
    if (ops.capture_tagged_fn != nullptr) {
        ops.capture_tagged_fn(ops.ctx, unit_id, run.columns.buff_during_capture_id == INVALID_ROW_INDEX);
    }
    int32_t ox = 0, oy = 0;
    if (ops.get_owner_pos_fn != nullptr) ops.get_owner_pos_fn(ops.ctx, run.owner_id, &ox, &oy);
    int32_t ux = 0, uy = 0;
    if (ops.get_unit_pos_fn != nullptr) ops.get_unit_pos_fn(ops.ctx, unit_id, &ux, &uy);
    int32_t distance = fixed::guarded_distance(wrap_sub(ox, ux), wrap_sub(oy, uy));
    int32_t paused = wrap_sub(t, run.columns.time_paused_when_grabbing_ms);
    if (paused < 0) {
        if (ops.capture_faced_fn != nullptr) ops.capture_faced_fn(ops.ctx, run.owner_id, unit_id, ox, oy);
        return false;
    }
    int32_t drag_time = run.columns.capture_drag_time_ms;
    if (paused >= drag_time || distance < run.columns.hide_distance) {
        if (ops.has_capture_fn != nullptr) ops.has_capture_fn(ops.ctx, run.owner_id);
        if (ops.capture_put_on_fn != nullptr) {
            ops.capture_put_on_fn(
                ops.ctx, run.owner_id, unit_id, ox, oy,
                run.columns.height_modifier, run.columns.height_modifier_cap);
        }
        if (!run.complete.contains(unit_id)) {
            run.complete.add(unit_id);
            if (run.columns.on_capture_action_id != INVALID_ROW_INDEX && ops.schedule_on_owner_fn != nullptr) {
                ops.schedule_on_owner_fn(ops.ctx, run.owner_id, unit_id, run.columns.on_capture_action_id);
            }
        }
        return true;
    }
    int32_t angle = fixed::div(wrap_mul(fixed::div(wrap_mul(paused, 100000), drag_time), 90), 100000);
    int32_t sine = fixed::sine1024(angle);
    int32_t step = fixed::div(
        fixed::div(wrap_mul(wrap_mul(wrap_sub(length, run.columns.hide_distance), sine), 50), 1048),
        drag_time);
    Vec2i vec{wrap_sub(ox, ux), wrap_sub(oy, uy)};
    fixed::normalize(vec, step);
    if (ops.capture_dragged_fn != nullptr) {
        ops.capture_dragged_fn(
            ops.ctx, run.owner_id, unit_id,
            wrap_add(ux, vec.x), wrap_add(uy, vec.y), ox, oy);
    }
    return false;
}

} // namespace

void CaptureRunOps::update(CaptureRunState& run, const CaptureHostOps& ops) {
    if (!run.active) return;

    // Remove dead/gone captures from last to first (preserving lengths[] quirk!)
    for (int32_t k = run.captured_count - 1; k >= 0; --k) {
        int32_t id = run.captured[k];
        bool alive = ops.listed_and_alive_fn != nullptr && ops.listed_and_alive_fn(ops.ctx, id);
        if (!alive) {
            for (int32_t j = k; j + 1 < run.captured_count; ++j) {
                run.captured[j] = run.captured[j + 1];
                run.times_ms[j] = run.times_ms[j + 1];
            }
            --run.captured_count;
            run.cooldown_ms = run.columns.capture_cooldown_ms;
            run.complete.remove_value(id);
        }
    }

    // Claims
    bool may_claim = ops.claims_fn == nullptr || ops.claims_fn(ops.ctx, run.owner_id);
    if (may_claim && ops.locks != nullptr) {
        int32_t ox = 0, oy = 0;
        if (ops.get_owner_pos_fn != nullptr) ops.get_owner_pos_fn(ops.ctx, run.owner_id, &ox, &oy);
        int32_t cx = wrap_add(ox, run.columns.pull_center_offset_x);
        int32_t cy = wrap_add(oy, run.columns.pull_center_offset_y);
        for (int32_t k = run.claimed.count - 1; k >= 0; --k) {
            int32_t id = run.claimed.items[k];
            if (!ops.locks->claim(run.owner_id, id, CAPTURE_CHANNEL)) continue;
            bool alive = ops.listed_and_alive_fn != nullptr && ops.listed_and_alive_fn(ops.ctx, id);
            bool passes = ops.passes_fn == nullptr || ops.passes_fn(ops.ctx, run.owner_id, id, run.columns.target_filter_id);
            if (alive && passes) {
                capture_add_unit(run, ops, id, cx, cy);
            }
        }
        run.claimed.clear();
        if (run.captured_count < run.columns.number_of_units_to_capture && run.cooldown_ms <= 0 &&
            ops.query_fn != nullptr) {
            int32_t found[MAX_ENTITIES];
            int32_t found_count = ops.query_fn(
                ops.ctx, run.owner_id, run.columns.capture_radius, run.columns.target_filter_id,
                found, MAX_ENTITIES);
            while (found_count > 0 &&
                   run.captured_count + run.claimed.count < run.columns.number_of_units_to_capture) {
                int32_t best_idx = capture_find_nearest(ops, found, found_count, ox, oy);
                int32_t pick = found[best_idx];
                for (int32_t j = best_idx; j + 1 < found_count; ++j) {
                    found[j] = found[j + 1];
                }
                --found_count;
                if (capture_contains(run, pick)) continue;
                int32_t px = 0, py = 0;
                if (ops.get_unit_pos_fn != nullptr) ops.get_unit_pos_fn(ops.ctx, pick, &px, &py);
                int32_t priority = wrap_sub(
                    static_cast<int32_t>(static_cast<uint32_t>(run.columns.capture_priority) << 16),
                    fixed::guarded_distance(wrap_sub(ox, px), wrap_sub(oy, py)));
                ops.locks->request(run.owner_id, pick, CAPTURE_CHANNEL, priority, 0);
                run.claimed.add(pick);
            }
        }
    }

    // Drags
    if (run.captured_count == 0) {
        run.hit_timer_ms = 0;
    } else {
        int32_t timer = run.hit_timer_ms;
        if (timer >= run.columns.hit_frequency_ms) {
            run.hit_timer_ms = 0;
        }
        bool reached = false;
        for (int32_t k = 0; k < run.captured_count; ++k) {
            int32_t uid = run.captured[k];
            int32_t t = run.times_ms[k];
            bool delayed = t >= run.columns.drag_delay_ms;
            int32_t len = k < run.lengths_count ? run.lengths[k] : 0;
            if (delayed &&
                capture_drag_one(run, ops, uid, wrap_sub(t, run.columns.drag_delay_ms), len) &&
                run.columns.hide_action_id != INVALID_ROW_INDEX) {
                bool is_hidden = ops.tagged_hidden_fn != nullptr && ops.tagged_hidden_fn(ops.ctx, uid);
                if (!is_hidden && ops.schedule_on_unit_fn != nullptr) {
                    ops.schedule_on_unit_fn(ops.ctx, uid, run.owner_id, run.columns.hide_action_id);
                }
            }
            run.times_ms[k] = wrap_add(t, PROJ_STEP_MS);
            if (timer >= run.columns.hit_frequency_ms && ops.hit_fn != nullptr) {
                ops.hit_fn(ops.ctx, run.owner_id, uid, run.columns.damage_per_hit);
            }
            reached |= delayed;
        }
        int32_t step = ops.hit_step_fn != nullptr ? ops.hit_step_fn(ops.ctx, run.owner_id, PROJ_STEP_MS) : PROJ_STEP_MS;
        run.hit_timer_ms = reached ? wrap_add(run.hit_timer_ms, step) : 0;
    }

    if (run.cooldown_ms >= 1) {
        run.cooldown_ms = wrap_sub(run.cooldown_ms, PROJ_STEP_MS);
    }
}

} // namespace crsim
