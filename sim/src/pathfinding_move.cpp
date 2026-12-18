// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/{move,state}/* @ c82e2d0f (https://github.com/voonhous/crforge)

#include "crsim/pathfinding_move.hpp"

namespace crsim::move {

namespace {

inline constexpr int32_t s32_shl(int32_t v, int32_t shift) noexcept {
    return static_cast<int32_t>(static_cast<uint32_t>(v) << (static_cast<uint32_t>(shift) & 31u));
}

inline constexpr int32_t clamp_nonneg(int32_t value, int32_t top) noexcept {
    return value > 0 ? std::min(value, top) : 0;
}

inline void add_marker(MarkerLog* log, const char* name) noexcept {
    if (log != nullptr) {
        log->add(name);
    }
}

inline void clear_charge_strike_targeting_present(
    const MovementQueries& queries, MovementChain& chain) noexcept {
    chain.mark("movement_byte");
    if (queries.targeting_present()) {
        queries.set_charge_strike(false);
    }
}

inline void clear_charge_strike_slot_zero(
    const MovementQueries& queries, MovementChain& chain) noexcept {
    chain.mark("movement_byte");
    if (queries.targeting_slot_zero()) {
        queries.set_charge_strike(false);
    }
}

inline bool is_water_node(const GridView& grid, int32_t width, int32_t node) noexcept {
    return (grid.water(fixed::mod(node, width), fixed::div(node, width)) & 1) != 0;
}

inline int32_t clamped_cell(int32_t coordinate, int32_t size) noexcept {
    int32_t cell = static_cast<int32_t>(
        static_cast<uint32_t>(coordinate) / static_cast<uint32_t>(CELL_UNITS));
    cell = std::min(cell, size - 1);
    return coordinate > CELL_UNITS - 1 ? cell : 0;
}

inline void state_set_position(MoveEntity& entity, int32_t x, int32_t y) noexcept {
    if (entity.x == UNSET_POSITION) {
        entity.prev_x = x;
        entity.prev_y = y;
    }
    entity.x = x;
    entity.y = y;
}

inline int32_t hide_step(
    int32_t stored,
    int32_t next,
    int32_t period,
    int32_t hide_time_ms,
    bool building,
    HideEffectLog* effects) noexcept {
    if (building && effects != nullptr) {
        if (stored == 0) {
            effects->add(HideEffect::Hide);
        }
        if (stored == hide_time_ms) {
            effects->add(HideEffect::Appear);
        }
    }
    int32_t quotient = (period == 0) ? 0 : fixed::div(next, period);
    return wrap_sub(next, wrap_mul(quotient, period));
}

inline int32_t hide_going_down(
    int32_t stored,
    int32_t next,
    int32_t period,
    int32_t hide_time_ms,
    bool building,
    HideEffectLog* effects) noexcept {
    if (next < hide_time_ms) {
        return hide_step(stored, next, period, hide_time_ms, building, effects);
    }
    if (stored <= hide_time_ms) {
        return hide_time_ms;
    }
    return hide_step(stored, next, period, hide_time_ms, building, effects);
}

inline bool follow_up_step(
    MoveEntity& entity,
    StateTimers& timers,
    const StateVisitConfig& config,
    const StateSetter& setter) noexcept {
    timers.ability_countdown = wrap_sub(timers.ability_countdown, 1);
    if (timers.ability_countdown > 0) {
        if (config.ability_present) {
            entity.pending_flags |= config.ability_state_flags;
        }
        return true;
    }
    setter.set_state(entity, GridEntityState::STANDING);
    return false;
}

inline void follower_step(
    MovementChain& chain,
    MovementState& component,
    MoveEntity& owner,
    Vec2i waypoint,
    int32_t budget,
    int32_t update_facing,
    int32_t attack_flag) noexcept {
    MovementOutcome outcome =
        chain.displace(waypoint.x, waypoint.y, budget, update_facing, attack_flag);
    owner.x = outcome.x;
    owner.y = outcome.y;
    component.waypoint_reached = outcome.reached;
}

void cross_water_by_jumping(
    MovementState& component,
    const MoveEntity& owner,
    const MovementConfig& config,
    const MovementGlobals& globals,
    const GridView& grid,
    MovementChain& chain) noexcept {
    const MoveRoute& route = component.route;
    int32_t count = route.size();
    if (count < 2) {
        return;
    }
    int32_t width = globals.width;
    if (!is_water_node(grid, width, route.get(count - 1))) {
        return;
    }
    int32_t index = count - 2;
    while (index > 0 && is_water_node(grid, width, route.get(index))) {
        index--;
    }
    if (index == 0 && is_water_node(grid, width, route.get(0))) {
        index = 0;
    }
    int32_t node = route.get(index);
    int32_t target_x = wrap_add(wrap_mul(fixed::mod(node, width), CELL_UNITS), CELL_UNITS / 2);
    int32_t target_y = wrap_add(wrap_mul(fixed::div(node, width), CELL_UNITS), CELL_UNITS / 2);
    chain.mark("set_jump_target");
    SingleNodeRoute::set(component, owner, config, target_x, target_y, 1, grid.width, grid.height);
    component.jump_landing_node = node;
    int32_t squared = fixed::guarded_sum_of_squares(
        wrap_sub(target_x, owner.x), wrap_sub(target_y, owner.y));
    component.jump_total_distance =
        (squared == INT32_MAX_VAL) ? SATURATED_DISTANCE : fixed::isqrt(squared);
    chain.request_state("set_state_jumping", GridEntityState::JUMPING);
}

void jump_visit(
    MovementState& component,
    MoveEntity& owner,
    const MovementConfig& config,
    const MovementGlobals& globals,
    const MovementQueries& queries,
    MovementChain& chain,
    int32_t speed) noexcept {
    if (speed == 0) {
        return;
    }
    int32_t jump_height = config.jump_height;
    Vec2i waypoint{};
    if (globals.jump_aims_at_landing_node) {
        int32_t node = component.jump_landing_node;
        if (node < 0) {
            chain.request_state("set_state_moving", GridEntityState::MOVING);
            return;
        }
        int32_t width = globals.width;
        waypoint = Vec2i{
            wrap_add(wrap_mul(fixed::mod(node, width), CELL_UNITS), CELL_UNITS / 2),
            wrap_add(wrap_mul(fixed::div(node, width), CELL_UNITS), CELL_UNITS / 2)};
    } else {
        waypoint = WaypointSelector::select_waypoint(
            component, owner, config, globals, queries, chain);
    }
    follower_step(chain, component, owner, waypoint, speed, 1, 0);
    int32_t total = component.jump_total_distance;
    if (component.pushback_budget != 0) {
        int32_t squared = fixed::guarded_sum_of_squares(
            wrap_sub(owner.x, waypoint.x), wrap_sub(owner.y, waypoint.y));
        if (squared > wrap_mul(total, total)) {
            total = (squared == INT32_MAX_VAL) ? SATURATED_DISTANCE : fixed::isqrt(squared);
            component.jump_total_distance = total;
        }
    }
    int32_t steps = fixed::div_or_zero(total, speed);
    int32_t distance = fixed::guarded_distance(
        wrap_sub(owner.x, waypoint.x), wrap_sub(owner.y, waypoint.y));
    int32_t done = fixed::div_or_zero(distance, speed);
    int32_t position =
        std::min(wrap_mul(std::min(done, wrap_sub(steps, done)), 2), RouteFollower::JUMP_SAMPLES);
    if (done <= 1) {
        if (globals.jump_aims_at_landing_node) {
            component.route.clear();
            component.route_leads_away = 0;
            component.jump_landing_node = MovementState::NO_LANDING_NODE;
        }
        chain.request_state("set_state_moving", GridEntityState::MOVING);
        return;
    }
    position = std::max(position, 0);
    int32_t height =
        wrap_mul(wrap_sub(position, wrap_mul(position, position) >> 6), jump_height);
    int32_t z = owner.z;
    if (static_cast<uint32_t>(height) < static_cast<uint32_t>(RouteFollower::MIN_ARC_HEIGHT)) {
        return;
    }
    int32_t sample = height >> 4;
    component.add_jump_sample(sample, wrap_add(z, sample));
}

void dash_visit(
    MovementState& component,
    MoveEntity& owner,
    const MovementConfig& config,
    const MovementGlobals& globals,
    const GridView& grid,
    const MovementQueries& queries,
    MovementChain& chain,
    int32_t speed) noexcept {
    if (speed == 0) {
        return;
    }
    chain.mark("reference_available");
    bool has_reference = queries.reference_available() != 0;
    if (speed >= RouteFollower::MIN_SPEED) {
        int32_t substeps = wrap_add(fixed::div_or_zero(speed, RouteFollower::SUBSTEP), 1);
        int32_t denominator = static_cast<uint32_t>(speed) > 1u ? speed : 1;
        int32_t remaining = speed;
        int32_t constant_time = config.dash_constant_time;
        while (true) {
            Vec2i waypoint = WaypointSelector::select_waypoint(
                component, owner, config, globals, queries, chain);
            int32_t next_remaining = wrap_sub(remaining, RouteFollower::SUBSTEP);
            int32_t step_size =
                speed > RouteFollower::SUBSTEP - 1
                    ? std::min(remaining, RouteFollower::SUBSTEP)
                    : remaining;
            chain.mark("facing_gate");
            follower_step(
                chain, component, owner, waypoint, step_size, queries.facing_gate() & 1, 0);
            if (constant_time >= 1) {
                component.waypoint_reached = (component.dash_time_ms < 1) ? 1 : 0;
            }
            int32_t x = owner.x;
            int32_t y = owner.y;
            int32_t z = owner.z_total();
            int32_t distance =
                fixed::guarded_distance(wrap_sub(x, waypoint.x), wrap_sub(y, waypoint.y));
            int32_t guard;
            if (constant_time >= 1) {
                guard = fixed::div_or_zero(component.dash_time_ms, TICK_MS);
                int32_t two_thirds = fixed::div_or_zero(wrap_mul(config.jump_height, 2), 3);
                int32_t peak = config.jump_height;
                int32_t progress = wrap_sub(constant_time, component.dash_time_ms);
                int32_t quarter = fixed::div_or_zero(constant_time, 4);
                int32_t half = fixed::div(constant_time, 2);
                int32_t three_quarters = fixed::div_or_zero(wrap_mul(constant_time, 3), 4);
                if (wrap_sub(progress, quarter) < 0) {
                    z = fixed::div_or_zero(wrap_mul(progress, two_thirds), quarter);
                } else if (wrap_sub(progress, half) < 0) {
                    z = wrap_add(
                        fixed::div_or_zero(
                            wrap_mul(wrap_sub(progress, quarter), wrap_sub(peak, two_thirds)),
                            wrap_sub(half, quarter)),
                        two_thirds);
                } else if (wrap_sub(three_quarters, progress) > 0) {
                    z = wrap_add(
                        fixed::div_or_zero(
                            wrap_mul(wrap_sub(progress, half), wrap_sub(two_thirds, peak)),
                            wrap_sub(three_quarters, half)),
                        peak);
                } else if (progress < constant_time) {
                    z = wrap_add(
                        fixed::div_or_zero(
                            wrap_mul(wrap_sub(three_quarters, progress), two_thirds),
                            wrap_sub(constant_time, three_quarters)),
                        two_thirds);
                } else {
                    z = 0;
                }
            } else {
                guard = fixed::div_or_zero(distance, denominator);
            }
            bool stop = false;
            if (has_reference && component.dash_stops_in_range != 0) {
                chain.mark("targeting_active");
                if (queries.targeting_active()) {
                    chain.mark("targeting_active");
                    chain.mark("reference_in_range");
                    if ((queries.reference_in_range() & 1) != 0) {
                        stop = true;
                    }
                }
            }
            if (!stop && guard < 1) {
                stop = true;
            }
            if (stop) {
                component.route.clear();
                component.route_leads_away = 0;
                chain.dash_landed();
                if (x >= 0 && y >= 0 &&
                    x < wrap_mul(grid.width, CELL_UNITS) &&
                    y < wrap_mul(grid.height, CELL_UNITS) &&
                    (grid.water(fixed::div(x, CELL_UNITS), fixed::div(y, CELL_UNITS)) & 1) != 0) {
                    chain.mark("relocate");
                    int32_t packed = queries.relocate(x, y);
                    x = packed & 0xffff;
                    y = packed >> 16;
                }
                owner.x = x;
                owner.y = y;
                owner.z = 0;
                break;
            }
            owner.x = x;
            owner.y = y;
            owner.z = z;
            remaining = next_remaining;
            substeps--;
            if (substeps == 0) {
                break;
            }
        }
    }
    if (config.dash_constant_time >= 1) {
        component.dash_time_ms = wrap_sub(component.dash_time_ms, TICK_MS);
    }
}

} // namespace

// ============================================================================
// ContactRule
// Ported from org/crforge/core/pathfinding/move/ContactRule.java @ c82e2d0f
// ============================================================================
int32_t ContactRule::collides(const MoveEntity& entity) noexcept {
    constexpr uint32_t STATES_WITHOUT_COLLISION =
        (uint32_t{1} << GridEntityState::DASHING) |
        (uint32_t{1} << GridEntityState::JUMPING) |
        (uint32_t{1} << GridEntityState::FOLLOWING_REMOVED);

    if ((entity.flags & entity.bits().no_check_collisions) != 0 || entity.attached) {
        return 0;
    }
    int32_t state = entity.state;
    if (state <= GridEntityState::FOLLOWING_REMOVED &&
        ((uint32_t{1} << (static_cast<uint32_t>(state) & 31u)) & STATES_WITHOUT_COLLISION) != 0) {
        return 0;
    }
    if (state == GridEntityState::DEPLOYING && entity.is_clone) {
        return 0;
    }
    if (entity.beside_another_building()) {
        return 0;
    }
    return 1;
}

int32_t ContactRule::collides_in_any_state(const MoveEntity& entity) noexcept {
    if ((entity.flags & entity.bits().no_check_collisions) != 0 || entity.attached) {
        return 0;
    }
    return entity.beside_another_building() ? 0 : 1;
}

int32_t ContactRule::avoidable(const MoveEntity& entity) noexcept {
    int32_t state = entity.state;
    if (state == GridEntityState::FOLLOWING_REMOVED ||
        state == GridEntityState::FOLLOWING_REMOVED_BUILDING) {
        return 0;
    }
    if ((entity.flags & entity.bits().no_check_avoidance) != 0) {
        return 0;
    }
    return collides(entity);
}

// ============================================================================
// AlignedStaticCheck
// Ported from org/crforge/core/pathfinding/move/AlignedStaticCheck.java @ c82e2d0f
// ============================================================================
int32_t AlignedStaticCheck::answer(
    const MoveEntity& owner,
    const MoveEntity* const* listed,
    int32_t listed_count,
    const Vec2i* others,
    int32_t others_count) noexcept {
    int32_t owner_height = owner.z_total();
    int32_t matches = 0;
    for (int32_t i = 0; i < listed_count; ++i) {
        const MoveEntity* other = listed[i];
        if (other == nullptr || other == &owner) {
            continue;
        }
        if ((owner_height > 0) == (other->z_total() < 1)) {
            continue;
        }
        if (other->movement_component) {
            continue;
        }
        if (other->x == owner.x || other->y == owner.y) {
            if (matches > 0) {
                return 1;
            }
            matches++;
        }
    }
    if (owner_height > 0) {
        return 0;
    }
    for (int32_t i = 0; i < others_count; ++i) {
        if (others[i].x == owner.x || others[i].y == owner.y) {
            if (matches > 0) {
                return 1;
            }
            matches++;
        }
    }
    return 0;
}

// ============================================================================
// AvoidanceHandler
// Ported from org/crforge/core/pathfinding/move/AvoidanceHandler.java @ c82e2d0f
// ============================================================================
void AvoidanceHandler::avoidance(
    MovementState& component,
    const MoveEntity& owner,
    const MoveEntity* const* others,
    int32_t others_count,
    const MovementQueries& queries,
    MovementChain& chain) noexcept {
    uint64_t flags = owner.flags;
    const EntityFlagBits& bits = owner.bits();
    if ((flags & bits.disable_physical) != 0 || (flags & bits.avoidance_as_obstacle) != 0) {
        return;
    }
    int32_t dir_x = owner.dir_x;
    int32_t dir_y = owner.dir_y;
    if (fixed::guarded_sum_of_squares(dir_x, dir_y) < 0) {
        return;
    }
    int32_t owner_x = owner.x;
    int32_t owner_y = owner.y;
    chain.mark("owner_radius");
    int32_t radius = std::min(owner.collision_radius, QUERY_RADIUS_CLAMP);
    (void)radius;
    chain.mark("owner_mass");
    int32_t owner_mass = owner.mass;
    int32_t owner_height = owner.z_total();
    chain.mark("neighbour_query");

    int32_t last_obstacle_side = 1;
    int32_t obstacles = 0;
    int32_t blockers = 0;
    int32_t blocker_side = 1;
    MoveRoute& route = component.route;

    for (int32_t i = 0; i < others_count; ++i) {
        const MoveEntity* other = others[i];
        if (other == nullptr || other == &owner) {
            continue;
        }
        if ((owner_height > 0) == (other->z_total() < 1)) {
            continue;
        }
        chain.mark("neighbour_contact");
        if ((queries.neighbour_accepts_contact(*other) & 1) == 0) {
            continue;
        }
        if ((other->flags & other->bits().disable_physical) != 0) {
            continue;
        }
        int32_t cross = wrap_add(
            wrap_mul(dir_x, wrap_sub(owner_y, other->y)),
            wrap_mul(dir_y, wrap_sub(other->x, owner_x)));

        bool moving =
            other->movement_active &&
            (other->flags & other->bits().avoidance_as_obstacle) == 0;
        if (moving) {
            int32_t dot = wrap_add(
                wrap_mul(other->dir_x, dir_x),
                wrap_mul(other->dir_y, dir_y));
            chain.mark("neighbour_state_override");
            if ((other->targetable & 1) != 0) {
                int32_t state = other->state;
                if (state == GridEntityState::CLONE_SETUP ||
                    state == GridEntityState::STANDING ||
                    state == GridEntityState::ATTACKING ||
                    state == GridEntityState::CASTING) {
                    dot = 0;
                }
                chain.mark("neighbour_targeting");
                if (queries.neighbour_special_load_pending(*other) != 0) {
                    dot = 0;
                }
            }
            if (component.charge_progress >= MovementState::CHARGE_COMPLETE) {
                chain.mark("neighbour_mass");
                if (owner_mass > other->mass) {
                    continue;
                }
            }
            if (dot > 0) {
                continue;
            }
            blockers++;
            int32_t other_blend = queries.neighbour_avoidance_blend(*other);
            blocker_side =
                other_blend != 0 ? (other_blend > 0 ? 1 : 0) : (cross < 0 ? 1 : 0);
            continue;
        }

        if (route.size() >= 2) {
            int32_t node = route.last();
            int32_t width = queries.grid_width();
            int32_t row = fixed::div(node, width);
            int32_t waypoint_x =
                wrap_add(wrap_mul(wrap_sub(node, wrap_mul(row, width)), CELL_UNITS), CELL_UNITS / 2);
            int32_t waypoint_y = wrap_add(wrap_mul(row, CELL_UNITS), CELL_UNITS / 2);
            int32_t squared = fixed::guarded_sum_of_squares(
                wrap_sub(waypoint_x, other->x), wrap_sub(waypoint_y, other->y));
            chain.mark("neighbour_radius");
            int32_t other_radius = other->collision_radius;
            if (squared < wrap_mul(other_radius, other_radius)) {
                route.pop();
            }
        }
        obstacles++;
        last_obstacle_side = cross < 0 ? 1 : 0;
    }

    int32_t chosen_side = obstacles > 0 ? last_obstacle_side : blocker_side;
    if (obstacles + blockers <= 0) {
        chain.mark("release");
        return;
    }
    int32_t blend = component.avoidance_blend;
    if (blend == 0) {
        component.avoidance_blend = (chosen_side & 1) != 0 ? INITIAL_BLEND : -INITIAL_BLEND;
    } else if (obstacles >= 1) {
        blend = wrap_add(blend, (last_obstacle_side & 1) != 0 ? BLEND_STEP : -BLEND_STEP);
        blend = std::min(blend, INITIAL_BLEND);
        component.avoidance_blend = std::max(blend, -INITIAL_BLEND);
    }
    chain.mark("release");
}

// ============================================================================
// BuffPush
// Ported from org/crforge/core/pathfinding/move/BuffPush.java @ c82e2d0f
// ============================================================================
void BuffPush::push(
    MovementState& component,
    int32_t dx,
    int32_t dy,
    int32_t attract_percentage,
    int32_t lateral_percentage,
    int32_t mass_factor,
    int32_t speed_factor,
    int32_t state,
    int32_t speed,
    int32_t jump_height,
    int32_t side,
    int32_t mass,
    bool air,
    bool hovering) noexcept {
    int32_t length_squared = wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy));
    if (length_squared == 0) {
        dy = (side & 1) == 0 ? -1 : 1;
        length_squared = 1;
    }
    int32_t length = std::max(fixed::isqrt(length_squared), 1);
    if (state == GridEntityState::JUMPING) {
        return;
    }
    if (state == GridEntityState::DASHING && jump_height > 0) {
        return;
    }
    int32_t attract = attract_percentage;
    int32_t lateral = lateral_percentage;
    if (speed_factor >= 1) {
        attract = fixed::div(wrap_mul(wrap_mul(speed_factor, attract_percentage), speed), PERCENT);
        lateral = fixed::div(wrap_mul(wrap_mul(speed_factor, lateral_percentage), speed), PERCENT);
    }
    if (mass_factor >= 1) {
        int32_t weight = std::min(wrap_mul(mass, mass_factor), MASS_SCALE);
        attract = wrap_add(attract, fixed::div(wrap_mul(weight, attract), -MASS_SCALE));
        lateral = wrap_add(lateral, fixed::div(wrap_mul(weight, lateral), -MASS_SCALE));
    }
    int32_t radial = fixed::div(attract, PERCENT);
    int32_t sideways = fixed::div(lateral, PERCENT);
    int32_t push_x = wrap_sub(wrap_mul(radial, dx), wrap_mul(sideways, dy));
    int32_t push_y = wrap_add(wrap_mul(radial, dy), wrap_mul(sideways, dx));
    component.push_x = wrap_add(component.push_x, fixed::div(push_x, length));
    component.push_y = wrap_add(component.push_y, fixed::div(push_y, length));
    component.push_stuck = (air || hovering) ? 0 : 1;
    component.push_unclamped = 1;
    component.push_count = wrap_add(component.push_count, 1);
}

// ============================================================================
// ChargeBookkeeping
// Ported from org/crforge/core/pathfinding/move/ChargeBookkeeping.java @ c82e2d0f
// ============================================================================
void ChargeBookkeeping::post_move(
    MovementState& component,
    MoveEntity& owner,
    const MovementConfig& config,
    const MovementQueries& queries,
    MovementChain& chain,
    int32_t step,
    int32_t attack_flag) noexcept {
    if (step >= 1 && owner.state == GridEntityState::MOVING) {
        if (component.charge_progress > MovementState::CHARGE_COMPLETE - 1) {
            chain.mark("targeting_lookup");
            if (queries.targeting_lookup()) {
                chain.mark("targeting_lookup");
                queries.set_charge_strike(true);
            }
        } else {
            int32_t range = config.charge_range;
            if (range == 0) {
                chain.mark("modifier_component");
                range = queries.has_modifier_component() ? queries.charge_range_from_modifiers() : 0;
            }
            if (range != 0) {
                component.charge_progress = wrap_add(
                    component.charge_progress,
                    fixed::div_or_zero(wrap_mul(std::max(step, 0), CHARGE_SCALE), range));
            } else {
                chain.mark("modifier_component");
                component.charge_progress = MovementState::CHARGE_INACTIVE;
                clear_charge_strike_targeting_present(queries, chain);
            }
            if (component.charge_progress >= MovementState::CHARGE_COMPLETE) {
                chain.start_charging();
            }
        }
    } else if ((attack_flag & 1) != 0 ||
               owner.state == GridEntityState::JUMPING ||
               owner.state == GridEntityState::CLONE_SETUP) {
        // Leave charge untouched.
    } else {
        reset_charge(component, config, queries, chain);
    }
    if (component.charge_progress >= MovementState::CHARGE_COMPLETE) {
        Displacement::mark_charging(owner);
    }
}

void ChargeBookkeeping::reset_charge(
    MovementState& component,
    const MovementConfig& config,
    const MovementQueries& queries,
    MovementChain& chain) noexcept {
    if (config.charge_range != 0) {
        component.charge_progress = 0;
        clear_charge_strike_targeting_present(queries, chain);
        return;
    }
    chain.mark("modifier_component");
    if (queries.has_modifier_component() && queries.charge_range_from_modifiers() != 0) {
        component.charge_progress = 0;
    } else {
        component.charge_progress = MovementState::CHARGE_INACTIVE;
    }
    clear_charge_strike_targeting_present(queries, chain);
}

// ============================================================================
// DashStart
// Ported from org/crforge/core/pathfinding/move/DashStart.java @ c82e2d0f
// ============================================================================
void DashStart::start(
    MoveEntity& owner,
    MovementState* movement,
    const MovementConfig& config,
    int32_t x,
    int32_t y,
    int32_t radius,
    int32_t stops_in_range,
    int32_t width,
    int32_t height,
    const StateSetter& setter) noexcept {
    if ((owner.flags & owner.bits().no_dash) != 0) {
        return;
    }
    if (movement != nullptr) {
        Vec2i back{wrap_sub(owner.x, x), wrap_sub(owner.y, y)};
        int32_t reach = wrap_add(owner.collision_radius, radius);
        if (fixed::guarded_distance(back.x, back.y) > reach) {
            fixed::normalize(back, reach);
        }
        int32_t target_x = clamp_nonneg(wrap_add(back.x, x), wrap_mul(width, CELL_UNITS) - 1);
        int32_t target_y = clamp_nonneg(wrap_add(back.y, y), wrap_mul(height, CELL_UNITS) - 1);
        SingleNodeRoute::set(
            *movement, owner, config, target_x, target_y, stops_in_range & 1, width, height);
    }
    if (owner.x != x && owner.y != y) {
        Vec2i facing{wrap_sub(x, owner.x), wrap_sub(y, owner.y)};
        fixed::normalize(facing, MovementState::DIRECTION_SCALE);
        owner.dir_x = facing.x;
        owner.dir_y = facing.y;
    }
    setter.set_state(owner, GridEntityState::DASHING);
    owner.pending_flags |= owner.bits().dashing;
}

// ============================================================================
// DirectionInitializer
// Ported from org/crforge/core/pathfinding/move/DirectionInitializer.java @ c82e2d0f
// ============================================================================
void DirectionInitializer::direction_init(
    MovementState& component, const MoveEntity& owner, int32_t width) noexcept {
    const MoveRoute& route = component.route;
    if (route.size() < 1) {
        component.route_dir_x = 0;
        component.route_dir_y = 0;
        return;
    }
    int32_t node = route.last();
    int32_t row = fixed::div(node, width);
    int32_t col = wrap_sub(node, wrap_mul(row, width));
    Vec2i vec{
        wrap_sub(wrap_add(wrap_mul(col, CELL_UNITS), CELL_UNITS / 2), owner.x),
        wrap_sub(wrap_add(wrap_mul(row, CELL_UNITS), CELL_UNITS / 2), owner.y)};
    fixed::normalize(vec, MovementState::DIRECTION_SCALE);
    component.route_dir_x = vec.x;
    component.route_dir_y = vec.y;
}

// ============================================================================
// GridMove
// Ported from org/crforge/core/pathfinding/move/GridMove.java @ c82e2d0f
// ============================================================================
namespace {

inline bool tile_blocks(
    const GridView& grid,
    const GridMoveEntity* entity,
    int32_t water_applies,
    int32_t col,
    int32_t row) noexcept {
    if (entity != nullptr &&
        entity->type == GridMoveEntity::CHARACTER_TYPE &&
        entity->state == GridEntityState::SPAWN_PATHFIND) {
        if (entity->water_permission || water_applies == 0) {
            return false;
        }
        return (grid.water(col, row) & 1) != 0;
    }
    return water_applies != 0 && (grid.water(col, row) & 1) != 0;
}

} // namespace

void GridMove::grid_move(
    const GridView& grid,
    Vec2i& position,
    int32_t dx,
    int32_t dy,
    const GridMoveEntity* entity,
    int32_t flag) noexcept {
    int32_t width = grid.width;
    int32_t height = grid.height;
    int32_t x = position.x;
    int32_t y = position.y;
    int32_t cell_x = fixed::div_or_zero(x, CELL_UNITS);
    int32_t cell_y = fixed::div_or_zero(y, CELL_UNITS);
    int32_t offset_x = wrap_sub(x, wrap_mul(cell_x, CELL_UNITS));
    int32_t offset_y = wrap_sub(y, wrap_mul(cell_y, CELL_UNITS));
    position.x = wrap_add(x, dx);
    position.y = wrap_add(y, dy);

    int32_t water_applies = flag & 1;
    if (entity != nullptr &&
        entity->type == GridMoveEntity::CHARACTER_TYPE &&
        (flag & 1) == 0) {
        water_applies = (entity->state == GridEntityState::DEPLOYING) ? (entity->air ? 0 : 1) : 0;
    }

    if (dx > 0 && wrap_add(offset_x, dx) >= CELL_UNITS) {
        int32_t next_x = wrap_add(cell_x, 1);
        if (next_x < 0 || cell_y < 0 || width <= next_x || height <= cell_y ||
            tile_blocks(grid, entity, water_applies, next_x, cell_y)) {
            position.x = wrap_add(wrap_mul(cell_x, CELL_UNITS), CELL_UNITS - 1);
        }
    } else if (dx < 0 && wrap_add(offset_x, dx) < 0) {
        int32_t next_x = wrap_sub(cell_x, 1);
        if (next_x < 0 || cell_y < 0 || width < cell_x || height <= cell_y ||
            tile_blocks(grid, entity, water_applies, next_x, cell_y)) {
            position.x = wrap_mul(cell_x, CELL_UNITS);
        }
    }

    if (dy > 0 && wrap_add(offset_y, dy) >= CELL_UNITS) {
        int32_t next_y = wrap_add(cell_y, 1);
        if (next_y < 0 || cell_x < 0 || width <= cell_x || height <= next_y ||
            tile_blocks(grid, entity, water_applies, cell_x, next_y)) {
            position.y = wrap_add(wrap_mul(cell_y, CELL_UNITS), CELL_UNITS - 1);
        }
    } else if (dy < 0 && wrap_add(offset_y, dy) < 0) {
        int32_t next_y = wrap_sub(cell_y, 1);
        if (next_y < 0 || cell_x < 0 || width <= cell_x || height < cell_y ||
            tile_blocks(grid, entity, water_applies, cell_x, next_y)) {
            position.y = wrap_mul(cell_y, CELL_UNITS);
        }
    }
}

// ============================================================================
// Displacement
// Ported from org/crforge/core/pathfinding/move/Displacement.java @ c82e2d0f
// ============================================================================
int32_t Displacement::displace(
    MovementState& component,
    MoveEntity& owner,
    const GridView& grid,
    const MovementConfig& config,
    const MovementGlobals& globals,
    const MovementQueries& queries,
    MovementChain& chain,
    int32_t target_x,
    int32_t target_y,
    int32_t budget,
    int32_t update_facing,
    int32_t attack_flag) noexcept {
    int32_t start_x = owner.x;
    int32_t start_y = owner.y;
    int32_t delta_x = wrap_sub(target_x, start_x);
    int32_t delta_y = wrap_sub(target_y, start_y);
    int32_t distance = fixed::guarded_distance(delta_x, delta_y);
    int32_t safe_distance = std::max(distance, 1);
    int32_t step = std::min(std::min(budget, safe_distance), MAX_STEP);
    int32_t scaled_x = wrap_mul(fixed::div_or_zero(s32_shl(delta_x, 8), safe_distance), step);
    int32_t scaled_y = wrap_mul(fixed::div_or_zero(s32_shl(delta_y, 8), safe_distance), step);

    chain.mark("modifier_component");
    bool skip_facing = false;
    if (queries.has_modifier_component()) {
        chain.mark("modifier_component");
        skip_facing = (queries.facing_update_suppressed() & 1) != 0;
    }
    if (!skip_facing && component.pushback_in_flight == 0 && (update_facing & 1) != 0) {
        int32_t old_dir_x = owner.dir_x;
        int32_t old_dir_y = owner.dir_y;
        Vec2i facing{delta_x, delta_y};
        if (fixed::normalize(facing, DIRECTION_SCALE) == 0) {
            owner.dir_x = old_dir_x;
            owner.dir_y = old_dir_y;
        } else {
            owner.dir_x = facing.x;
            owner.dir_y = facing.y;
        }
    }

    bool ground_pushed = false;
    if (component.push_count > 0 || component.avoidance_blend >= 1) {
        chain.mark("push_displacement_enabled");
        if ((queries.push_displacement_enabled() & 1) != 0) {
            chain.mark("air");
            if ((queries.air() & 1) == 0) {
                chain.mark("hovering");
                ground_pushed = (queries.hovering() & 1) == 0;
            }
        }
    }

    // Truncating division toward zero (NOT arithmetic shift).
    Vec2i proposal{
        fixed::div_or_zero(scaled_x, DIRECTION_SCALE),
        fixed::div_or_zero(scaled_y, DIRECTION_SCALE)};
    if (component.avoidance_blend != 0) {
        int32_t blend = std::max(std::min(component.avoidance_blend, DIRECTION_SCALE), -DIRECTION_SCALE);
        int32_t forward = wrap_sub(DIRECTION_SCALE, java_abs(blend));
        // Arithmetic right shift >> 8 (floors negative values), exact match to Java.
        component.set_work_vector(
            wrap_add(wrap_mul(forward, proposal.x) >> 8, wrap_mul(blend, proposal.y) >> 8),
            wrap_add(wrap_mul(forward, proposal.y) >> 8, wrap_neg(wrap_mul(proposal.x, blend)) >> 8));
        fixed::normalize(component.work_vector, step);
        proposal = component.work_vector;
    }

    int32_t stuck = 0;
    if (component.push_count >= 1) {
        int32_t count = component.push_count;
        component.set_work_vector(
            fixed::div_or_zero(component.push_x, count),
            fixed::div_or_zero(component.push_y, count));
        if (component.push_unclamped == 0 &&
            fixed::guarded_sum_of_squares(component.work_vector.x, component.work_vector.y) >=
                PUSH_CLAMP_SQUARED) {
            fixed::normalize(component.work_vector, PUSH_CLAMP_LENGTH);
        }
        stuck = component.push_stuck != 0 ? 1 : 0;
        proposal.x = wrap_add(proposal.x, component.work_vector.x);
        proposal.y = wrap_add(proposal.y, component.work_vector.y);
        component.clear_push();
    }

    if (stuck == 0 && ground_pushed) {
        int32_t cell_x = fixed::div_or_zero(start_x, CELL_UNITS);
        int32_t cell_y = fixed::div_or_zero(start_y, CELL_UNITS);
        bool inside = cell_x >= 0 && cell_x < grid.width && cell_y >= 0 && cell_y < grid.height;
        stuck = (inside && (grid.water(cell_x, cell_y) & 1) == 0) ? 0 : 1;
    }
    if (ground_pushed &&
        start_x >= 0 && start_y >= 0 &&
        start_x < wrap_mul(grid.width, CELL_UNITS) &&
        start_y < wrap_mul(grid.height, CELL_UNITS) &&
        (grid.water(fixed::div(start_x, CELL_UNITS), fixed::div(start_y, CELL_UNITS)) & 1) != 0) {
        int32_t middle = wrap_mul(grid.height, CELL_UNITS / 2);
        proposal.y = wrap_add(proposal.y, start_y >= middle ? RIVER_NUDGE : -RIVER_NUDGE);
    }

    Vec2i position{start_x, start_y};
    GridMoveEntity view = queries.entity_view();
    GridMove::grid_move(grid, position, proposal.x, proposal.y, &view, stuck & 1);
    owner.x = position.x;
    owner.y = position.y;

    int32_t remaining_x = wrap_sub(target_x, owner.x);
    int32_t remaining_y = wrap_sub(target_y, owner.y);
    int32_t projection = wrap_add(
        fixed::div_or_zero(wrap_mul(component.route_dir_x, remaining_x), DIRECTION_SCALE),
        fixed::div_or_zero(wrap_mul(component.route_dir_y, remaining_y), DIRECTION_SCALE));
    int32_t threshold = REACHED_THRESHOLD;
    if (globals.spawn_pathfind_reached_radius_from_speed) {
        int32_t state = owner.state;
        if (state == GridEntityState::SPAWN_PATHFIND) {
            threshold = config.spawn_pathfind_speed;
        } else if (state == GridEntityState::INGAME_PATHFIND) {
            threshold = config.ingame_pathfind_speed;
        }
    }
    component.waypoint_reached = (projection <= threshold) ? 1 : 0;

    if (component.charge_progress == MovementState::CHARGE_INACTIVE) {
        return step;
    }
    ChargeBookkeeping::post_move(component, owner, config, queries, chain, step, attack_flag & 1);
    return step;
}

// ============================================================================
// SpeedBudget & MovementGates
// Ported from org/crforge/core/pathfinding/move/{SpeedBudget,MovementGates}.java @ c82e2d0f
// ============================================================================
int32_t SpeedBudget::speed_budget(
    const SpeedInputs& entity,
    const SpeedConfig& config,
    const SpeedGlobals& globals) noexcept {
    const EntityFlagBits& bits = entity.bits();
    if ((entity.flags & (bits.no_move | bits.no_move_allow_attract)) != 0) {
        return 0;
    }
    if (entity.has_targeting_component) {
        if (targeting_active(entity)) {
            return 0;
        }
        if (entity.resume_delay_ms > 0) {
            return 0;
        }
    }
    if (entity.block_countdown_ms > 0) {
        return 0;
    }
    int32_t state = entity.state;
    if (GridEntityState::in_mask(state, GridEntityState::SPEED_ZERO_STATES)) {
        return 0;
    }
    if (state == GridEntityState::DASHING || state == GridEntityState::JUMPING) {
        return config.jump_speed;
    }
    if (state == GridEntityState::SPAWN_PATHFIND) {
        return config.spawn_pathfind_speed;
    }
    if (state == GridEntityState::INGAME_PATHFIND) {
        return config.ingame_pathfind_speed;
    }
    if (state == GridEntityState::CLONE_SETUP) {
        int32_t x = fixed::div_or_zero(
            wrap_mul(globals.clone_distance_x, CLONE_STEP_NUMERATOR), CLONE_STEP_DENOMINATOR);
        int32_t y = fixed::div_or_zero(
            wrap_mul(globals.clone_distance_y, CLONE_STEP_NUMERATOR), CLONE_STEP_DENOMINATOR);
        return std::max(x, y);
    }
    if (entity.has_targeting_component && entity.special_load_pending != 0) {
        return 0;
    }
    int32_t speed = speed_modifier(entity.modifier_percents, entity.modifier_count, config.speed);
    if (!entity.has_movement_component ||
        entity.charge_progress < MovementState::CHARGE_COMPLETE) {
        return speed;
    }
    return fixed::div_or_zero(wrap_mul(config.charge_speed_multiplier, speed), PERCENT);
}

int32_t SpeedBudget::speed_modifier(
    const int32_t* percents, int32_t count, int32_t base) noexcept {
    int32_t boost = PERCENT;
    int32_t slow = 0;
    if (percents != nullptr) {
        for (int32_t i = 0; i < count; ++i) {
            int32_t percent = percents[i];
            if (percent >= 1) {
                boost = std::max(percent, boost);
            } else if (percent < 0) {
                slow = std::max(slow, wrap_neg(percent));
            }
        }
    }
    int32_t remaining = std::max(std::min(wrap_sub(PERCENT, slow), PERCENT), 0);
    return fixed::div_or_zero(
        wrap_mul(fixed::div_or_zero(wrap_mul(boost, base), PERCENT), remaining), PERCENT);
}

int32_t MovementGates::facing_gate(const SpeedInputs& entity) noexcept {
    if (GridEntityState::in_mask(entity.state, GridEntityState::FACING_GATE_MASK)) {
        return 0;
    }
    if (SpeedBudget::targeting_active(entity)) {
        return 0;
    }
    return entity.block_countdown_ms < 1 ? 1 : 0;
}

int32_t MovementGates::avoidance_gate(const SpeedInputs& entity) noexcept {
    if ((entity.flags & entity.bits().no_check_avoidance) != 0) {
        return 0;
    }
    if (GridEntityState::in_mask(entity.state, GridEntityState::AVOIDANCE_GATE_MASK)) {
        return 0;
    }
    if (entity.has_targeting_component) {
        if (entity.special_load_pending != 0) {
            return 0;
        }
        if (SpeedBudget::targeting_active(entity)) {
            return 0;
        }
    }
    return entity.block_countdown_ms < 1 ? 1 : 0;
}

int32_t MovementGates::push_gate(
    const SpeedInputs& entity, const SpeedConfig& config) noexcept {
    if (SpeedBudget::targeting_active(entity)) {
        return 0;
    }
    if ((entity.flags & entity.bits().no_check_collisions) != 0) {
        return 0;
    }
    if (entity.block_countdown_ms > 0) {
        return 0;
    }
    int32_t state = entity.state;
    if (static_cast<uint32_t>(state) <=
        static_cast<uint32_t>(GridEntityState::FOLLOWING_REMOVED_BUILDING)) {
        if (GridEntityState::in_mask(state, GridEntityState::PUSH_GATE_MASK)) {
            return 0;
        }
        if (state == GridEntityState::INGAME_PATHFIND) {
            return config.ingame_pathfind_visible ? 1 : 0;
        }
    }
    return 1;
}

// ============================================================================
// PushbackRequest
// Ported from org/crforge/core/pathfinding/move/PushbackRequest.java @ c82e2d0f
// ============================================================================
int32_t PushbackRequest::request(
    MovementState& m,
    const MoveEntity& owner,
    const PushbackQueries& queries,
    int32_t x,
    int32_t y,
    int32_t distance,
    bool lift_gates,
    bool attack,
    bool subtract,
    bool keep_longer,
    bool even_if_hidden) noexcept {
    if (m.pushback_in_flight != 0 && !keep_longer) {
        return 0;
    }
    if (queries.ignores_pushback() && !lift_gates) {
        return 0;
    }
    if (queries.buff_refuses_pushback() && !lift_gates) {
        return 0;
    }
    if ((owner.flags & owner.bits().no_pushback) != 0 && !lift_gates) {
        return 0;
    }
    if (queries.hidden() && !even_if_hidden) {
        return 0;
    }
    if (owner.state == GridEntityState::FOLLOWING_REMOVED_BUILDING && !lift_gates) {
        return 0;
    }
    set(m, owner, queries, x, y, distance, attack, subtract, keep_longer);
    return 1;
}

void PushbackRequest::set(
    MovementState& m,
    const MoveEntity& owner,
    const PushbackQueries& queries,
    int32_t x,
    int32_t y,
    int32_t distance,
    bool attack,
    bool subtract,
    bool keep_longer) noexcept {
    int32_t dx = wrap_sub(owner.x, x);
    int32_t dy = wrap_sub(owner.y, y);
    int32_t length = fixed::isqrt(wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy)));
    if (length == 0) {
        length = 1;
        dx = (owner.id & 1) != 0 ? -1 : 1;
    }
    int32_t cap = queries.max_pushback_length();
    if (subtract) {
        int32_t left = wrap_sub(distance, length);
        distance = left > 0 ? std::min(left, cap) : 0;
    } else {
        distance = std::min(distance, cap);
    }
    if (m.pushback_in_flight != 0 && keep_longer && distance < m.pushback_budget) {
        return;
    }
    if (queries.dash_windup_ms() > 0) {
        queries.resume_dash_windup();
    }
    m.attack_pushback = attack ? 1 : 0;
    m.target_x = owner.x;
    m.target_y = owner.y;
    if (length >= 1 && distance >= 1) {
        int32_t step = 0;
        int32_t total = 0;
        do {
            step = wrap_add(step, BUDGET_STEP);
            total = wrap_add(total, step);
        } while (total < distance);
        m.pushback_budget = step;
        m.target_x = wrap_add(m.target_x, fixed::div(wrap_mul(distance, dx), length));
        m.target_y = wrap_add(m.target_y, fixed::div(wrap_mul(distance, dy), length));
        m.pushback_in_flight = 1;
    } else {
        m.pushback_in_flight = 0;
        m.attack_pushback = 0;
    }
}

// ============================================================================
// PushPass
// Ported from org/crforge/core/pathfinding/move/PushPass.java @ c82e2d0f
// ============================================================================
void PushPass::push_pass(
    MovementState& component,
    const MoveEntity& owner,
    const MoveEntity* const* others,
    int32_t others_count,
    const MovementQueries& queries,
    MovementChain& chain) noexcept {
    chain.mark("owner_radius");
    int32_t radius = owner.collision_radius;
    if (radius == 0) {
        return;
    }
    chain.mark("owner_collides");
    if ((ContactRule::collides(owner) & 1) == 0) {
        return;
    }
    if ((owner.flags & owner.bits().disable_physical) != 0) {
        return;
    }
    if ((owner.flags & owner.bits().avoidance_as_obstacle) != 0) {
        return;
    }
    int32_t owner_x = owner.x;
    int32_t owner_y = owner.y;
    int32_t owner_height = owner.z_total();
    chain.mark("neighbour_query");
    chain.mark("owner_side");
    int32_t side = owner.side;
    if (others_count <= 0) {
        chain.mark("release");
        return;
    }
    int32_t static_radius_term = std::min(radius, STATIC_RADIUS_CLAMP);
    bool no_enemy_push = (owner.flags & owner.bits().no_pushed_by_enemy) != 0;
    bool no_ally_push = (owner.flags & owner.bits().no_pushed_by_ally) != 0;
    int32_t static_neighbours = 0;

    for (int32_t i = 0; i < others_count; ++i) {
        const MoveEntity* other = others[i];
        if (other == nullptr || other == &owner) {
            continue;
        }
        if ((owner_height > 0) == (other->z_total() < 1)) {
            continue;
        }
        chain.mark("neighbour_collides");
        if ((ContactRule::collides(*other) & 1) == 0) {
            continue;
        }
        if ((other->flags & other->bits().disable_physical) != 0) {
            continue;
        }
        chain.mark("neighbour_alive");
        if (!other->alive) {
            continue;
        }
        chain.mark("neighbour_mass");
        int32_t other_mass = other->mass;
        chain.mark("neighbour_side");
        uint64_t mask;
        if (other->side != side) {
            if (no_enemy_push) {
                continue;
            }
            mask = other->bits().no_pushed_by_enemy;
        } else {
            if (no_ally_push) {
                continue;
            }
            mask = other->bits().no_pushed_by_ally;
        }
        int32_t mass_term = (other->flags & mask) != 0 ? -1 : other_mass;
        bool neighbour_moves = other->movement_component;
        int32_t radius_term = neighbour_moves ? radius : static_radius_term;
        if (!neighbour_moves) {
            static_neighbours++;
        }
        chain.mark("neighbour_radius");
        int32_t other_radius = other->collision_radius;
        int32_t other_x = other->x;
        int32_t other_y = other->y;
        chain.mark("touchdown_mode");
        if ((queries.touchdown_mode_active() & 1) != 0 &&
            !neighbour_moves &&
            queries.touchdown_edge_separate() != 0) {
            int32_t other_cell_x = fixed::div_or_zero(other_x, CELL_UNITS);
            if (other_cell_x == 0) {
                component.push_x = wrap_add(component.push_x, EDGE_SEPARATION);
                component.push_count = wrap_add(component.push_count, 1);
            }
            if (other_cell_x == queries.grid_width() - 1) {
                component.push_x = wrap_sub(component.push_x, EDGE_SEPARATION);
                component.push_count = wrap_add(component.push_count, 1);
            }
        }
        int32_t dx = wrap_sub(owner_x, other_x);
        int32_t dy = wrap_sub(owner_y, other_y);
        int32_t reach = wrap_add(other_radius, radius_term);
        if (java_abs(dx) > reach || java_abs(dy) > reach) {
            continue;
        }
        int32_t squared = wrap_add(wrap_mul(dx, dx), wrap_mul(dy, dy));
        if (squared == 0) {
            chain.mark("owner_side_zero");
            dy = (queries.owner_side_zero() & 1) != 0 ? -1 : 1;
            squared = 1;
        }
        if (squared > wrap_mul(reach, reach)) {
            continue;
        }
        int32_t distance = fixed::isqrt(squared);
        int32_t safe_distance = std::max(distance, 1);
        chain.mark("owner_mass");
        int32_t own_mass = owner.mass;
        int32_t magnitude = std::max(std::min(wrap_sub(reach, distance), MAX_OVERLAP), 0);
        if (mass_term != -1) {
            magnitude = fixed::div_or_zero(wrap_mul(magnitude, mass_term), own_mass);
        }
        magnitude = wrap_add(std::min(magnitude, MAX_OVERLAP - 1), 1);
        component.push_y =
            wrap_add(component.push_y, fixed::div_or_zero(wrap_mul(magnitude, dy), safe_distance));
        component.push_count = wrap_add(component.push_count, 1);
        component.push_x =
            wrap_add(component.push_x, fixed::div_or_zero(wrap_mul(magnitude, dx), safe_distance));
    }

    chain.mark("release");
    if (static_neighbours > 0) {
        chain.mark("aligned_static_check");
        if ((chain.aligned_static_neighbours() & 1) != 0) {
            int32_t px = component.push_x;
            int32_t py = component.push_y;
            if (px != 0 && py != 0) {
                return;
            }
            if (px != 0) {
                component.push_y = px;
            } else {
                component.push_x = py;
            }
        }
    }
}

// ============================================================================
// RouteBeyondReference & RouteRetention
// Ported from org/crforge/core/pathfinding/move/{RouteBeyondReference,RouteRetention}.java @ c82e2d0f
// ============================================================================
int32_t RouteBeyondReference::route_beyond_reference(
    MovementState& component,
    const MoveEntity& owner,
    const ReferencePoint& reference,
    int32_t width) noexcept {
    const MoveRoute& route = component.route;
    if (route.size() < 2) {
        return 0;
    }
    component.set_work_vector(wrap_sub(reference.x, owner.x), wrap_sub(reference.y, owner.y));
    int32_t baseline =
        fixed::guarded_distance(component.work_vector.x, component.work_vector.y);
    // floor(sqrt(d2)) > b iff d2 >= (b+1)^2. The saturated
    // distance is greater than every non-saturated baseline.
    const uint32_t limit = baseline == SATURATED_DISTANCE ? UINT32_MAX :
        std::min<uint32_t>(INT32_MAX, (baseline + 1u) * (baseline + 1u));
    for (int32_t index = route.size() - 1; index >= 0; --index) {
        int32_t node = route.get(index);
        int32_t row = width == 2 * ARENA_TILES_W ? node / (2 * ARENA_TILES_W) : fixed::div_or_zero(node, width);
        int32_t col = wrap_sub(node, wrap_mul(row, width));
        component.set_work_vector(
            wrap_sub(wrap_add(wrap_mul(col, CELL_UNITS), CELL_UNITS / 2), reference.x),
            wrap_sub(wrap_add(wrap_mul(row, CELL_UNITS), CELL_UNITS / 2), reference.y));
        if (static_cast<uint32_t>(fixed::guarded_sum_of_squares(component.work_vector.x, component.work_vector.y)) >= limit) {
            return 1;
        }
    }
    return 0;
}

bool RouteRetention::overlay_change_affects_routes(
    const int16_t* current,
    int32_t current_len,
    const int16_t* previous,
    int32_t previous_len,
    const MoveRoute& old_route,
    const MoveRoute& new_route) noexcept {
    if (old_route.empty() || new_route.empty()) {
        return true;
    }
    if (current == nullptr || previous == nullptr) {
        return false;
    }
    for (int32_t i = 0; i < old_route.size(); ++i) {
        int32_t node = old_route.get(i);
        if (node < 0 || node >= previous_len || node >= current_len) {
            continue;
        }
        if (previous[node] != 0) {
            continue;
        }
        if (current[node] > 0) {
            return true;
        }
    }
    for (int32_t i = 0; i < new_route.size(); ++i) {
        int32_t node = new_route.get(i);
        if (node < 0 || node >= previous_len || node >= current_len) {
            continue;
        }
        if (previous[node] < 1 || current[node] != 0) {
            continue;
        }
        return true;
    }
    return false;
}

// ============================================================================
// RoutePreparation
// Ported from org/crforge/core/pathfinding/move/RoutePreparation.java @ c82e2d0f
// ============================================================================
void RoutePreparation::prepare_route(
    MovementState& component,
    const MoveEntity& owner,
    const GridView& grid,
    const MovementGlobals& globals,
    const ReferencePoint* reference,
    const MovementQueries& queries,
    MovementChain& chain) noexcept {
    int32_t width = grid.width;
    int32_t goal_col;
    int32_t goal_row;
    int32_t explicit_x = component.explicit_x;
    int32_t explicit_y = component.explicit_y;
    if (explicit_x >= 0 && explicit_y >= 0) {
        goal_col = fixed::div(explicit_x, CELL_UNITS);
        goal_row = fixed::div(explicit_y, CELL_UNITS);
    } else if (reference != nullptr) {
        chain.mark("endpoint");
        int32_t radius = queries.attack_range();
        int32_t packed = queries.endpoint(
            fixed::div(reference->x, CELL_UNITS), fixed::div(reference->y, CELL_UNITS), radius);
        if (packed < 0) {
            goal_col = reference->x;
            goal_row = reference->y;
        } else {
            goal_col = packed >> 16;
            goal_row = packed & 0xffff;
        }
    } else {
        chain.mark("game_mode_goal");
        int32_t packed = queries.game_mode_goal();
        if (packed < 0) {
            return;
        }
        goal_col = packed >> 16;
        goal_row = packed & 0xffff;
    }

    bool overlay_changed;
    if (globals.friendly_only_occlusions) {
        chain.mark("owner_side");
        int32_t side = queries.owner_side();
        overlay_changed =
            (static_cast<uint32_t>(side) <= 1u) && (grid.change_flag(side) != 0);
    } else {
        overlay_changed = (grid.change_flag(0) != 0) || (grid.change_flag(1) != 0);
    }
    chain.mark("ground");
    int32_t ground = queries.ground() & 1;

    MoveRoute& route = component.route;
    bool goal_changed = true;
    if (route.size() >= 1) {
        int32_t goal_node = route.get(0);
        if (goal_col == fixed::mod(goal_node, width) &&
            goal_row == fixed::div(goal_node, width)) {
            if (!(overlay_changed && ground != 0)) {
                return;
            }
            goal_changed = false;
        }
    }
    component.route_leads_away = 0;
    if (ground == 0) {
        component.route = MoveRoute::single(wrap_add(wrap_mul(goal_row, width), goal_col));
        chain.direction_init();
        return;
    }

    bool compare = !goal_changed && globals.same_path_epsilon >= 1;
    MoveRoute saved{};
    if (compare) {
        saved = route;
    }
    int32_t start_col = fixed::div(owner.x, CELL_UNITS);
    int32_t start_row = fixed::div(owner.y, CELL_UNITS);
    chain.mark("search");
    MoveRoute found{};
    queries.search(start_col, start_row, goal_col, goal_row, 1, found);
    chain.mark("search_notify");
    chain.mark("search_stats");
    queries.search_counter();

    MoveRoute deduplicated{};
    int32_t previous = -1;
    for (int32_t i = 0; i < found.size(); ++i) {
        int32_t node = found.get(i);
        if (node == previous) {
            continue;
        }
        previous = node;
        deduplicated.add(node);
    }
    component.route = deduplicated;
    if (saved.size() > 0 &&
        !RouteRetention::overlay_change_affects_routes(
            grid.current_overlay, grid.overlay_len,
            grid.previous_overlay, grid.overlay_len,
            saved, deduplicated)) {
        component.route = saved;
    }
    if (reference != nullptr) {
        chain.mark("farther");
        component.route_leads_away = queries.farther() & 1;
    }
    if (component.route.size() >= 1) {
        chain.direction_init();
    }
}

// ============================================================================
// SingleNodeRoute
// Ported from org/crforge/core/pathfinding/move/SingleNodeRoute.java @ c82e2d0f
// ============================================================================
void SingleNodeRoute::set(
    MovementState& component,
    const MoveEntity& owner,
    const MovementConfig& config,
    int32_t x,
    int32_t y,
    int32_t stops_in_range,
    int32_t width,
    int32_t height) noexcept {
    int32_t column = clamped_cell(x, width);
    int32_t row = clamped_cell(y, height);
    component.route = MoveRoute::single(wrap_add(wrap_mul(row, width), column));
    DirectionInitializer::direction_init(component, owner, width);
    component.dash_stops_in_range = (config.jump_height != 0) ? 0 : (stops_in_range & 1);
}

// ============================================================================
// WaypointSelector
// Ported from org/crforge/core/pathfinding/move/WaypointSelector.java @ c82e2d0f
// ============================================================================
Vec2i WaypointSelector::select_waypoint(
    const MovementState& component,
    const MoveEntity& owner,
    const MovementConfig& config,
    const MovementGlobals& globals,
    const MovementQueries& queries,
    MovementChain& chain) noexcept {
    if (config.flying_height > 0 && config.fly_direct_paths) {
        chain.mark("reference_available");
        if (queries.reference_available() != 0) {
            chain.mark("special_waypoint");
            return queries.special_waypoint();
        }
    }
    const MoveRoute& route = component.route;
    if (route.empty()) {
        chain.mark("reference_available");
        if (queries.reference_available() != 0) {
            chain.mark("reference_in_range");
            if ((queries.reference_in_range() & 1) == 0) {
                chain.mark("special_waypoint");
                return queries.special_waypoint();
            }
        }
        return Vec2i{owner.x, owner.y};
    }
    int32_t node = route.last();
    int32_t width = globals.width;
    int32_t row = fixed::div_or_zero(node, width);
    int32_t col = wrap_sub(node, wrap_mul(row, width));
    chain.mark("reference_available");
    int32_t x = wrap_add(wrap_mul(col, CELL_UNITS), CELL_UNITS / 2);
    if (queries.reference_available() == 0 && globals.touchdown_restricted_side_movement) {
        chain.mark("touchdown_mode");
        if ((queries.touchdown_mode_active() & 1) != 0 &&
            owner.state == GridEntityState::MOVING) {
            x = owner.x;
        }
    }
    return Vec2i{x, wrap_add(wrap_mul(row, CELL_UNITS), CELL_UNITS / 2)};
}

// ============================================================================
// RouteFollower
// Ported from org/crforge/core/pathfinding/move/RouteFollower.java @ c82e2d0f
// ============================================================================
void RouteFollower::follow(
    MovementState& component,
    MoveEntity& owner,
    const MovementConfig& config,
    const MovementGlobals& globals,
    const GridView& grid,
    const MovementQueries& queries,
    MovementChain& chain) noexcept {
    uint64_t flags = owner.flags;
    const EntityFlagBits& bits = owner.bits();
    if ((flags & (bits.no_move | bits.no_move_allow_attract)) != 0) {
        if (component.charge_progress != MovementState::CHARGE_INACTIVE) {
            if (config.charge_range == 0) {
                chain.mark("modifier_component");
                if (queries.has_modifier_component() &&
                    queries.charge_range_from_modifiers() != 0) {
                    component.charge_progress = 0;
                } else {
                    component.charge_progress = MovementState::CHARGE_INACTIVE;
                }
            } else {
                component.charge_progress = 0;
            }
            clear_charge_strike_slot_zero(queries, chain);
        }
        component.route.clear();
        component.route_leads_away = 0;
        int32_t state = owner.state;
        if (state == GridEntityState::MOVING ||
            state == GridEntityState::DASHING ||
            state == GridEntityState::JUMPING ||
            state == GridEntityState::ROUTE_FOLLOWING_ALTERNATE) {
            chain.request_state("set_state_standing", GridEntityState::STANDING);
        }
        if ((flags & bits.no_move) != 0) {
            return;
        }
    }

    chain.mark("avoidance_gate");
    if ((queries.avoidance_gate() & 1) != 0) {
        chain.avoidance();
    }
    int32_t blend = component.avoidance_blend;
    component.avoidance_blend =
        blend >= 1
            ? wrap_sub(std::max(blend, BLEND_DECAY), BLEND_DECAY)
            : wrap_add(std::min(blend, -BLEND_DECAY), BLEND_DECAY);
    chain.mark("push_gate");
    if ((queries.push_gate() & 1) != 0) {
        chain.push_pass();
    }
    chain.mark("speed_budget");
    int32_t speed = queries.speed_budget();
    int32_t state = owner.state;

    if (state == GridEntityState::JUMPING) {
        jump_visit(component, owner, config, globals, queries, chain, speed);
        return;
    }
    if (state == GridEntityState::DASHING) {
        dash_visit(component, owner, config, globals, grid, queries, chain, speed);
        return;
    }

    component.move_time_ms_copy = component.move_time_ms;
    if (speed >= 1) {
        chain.mark("modifier_component");
        int32_t increment;
        if (queries.has_modifier_component()) {
            chain.mark("scaled_time_step");
            increment = fixed::div_or_zero(queries.scaled_time_step(), 2);
        } else {
            increment = TICK_MS;
        }
        component.move_time_ms = wrap_add(component.move_time_ms, increment);
        int32_t limit = config.stop_movement_after_ms;
        if (limit >= 1 && component.move_time_ms > limit) {
            int32_t wait = config.wait_ms;
            if (wrap_sub(component.move_time_ms, wrap_add(limit, wait)) < 0) {
                if (component.route.empty()) {
                    tail_displace(component, owner, config, globals, queries, chain, 0);
                    return;
                }
                substep_loop(component, owner, config, globals, grid, queries, chain, 0, 0);
                return;
            }
            component.move_time_ms = wrap_sub(component.move_time_ms, wrap_add(limit, wait));
            component.move_time_ms_copy = component.move_time_ms;
        }
    }
    if (component.route.empty()) {
        tail_displace(component, owner, config, globals, queries, chain, speed);
        return;
    }
    if (speed < MIN_SPEED) {
        return;
    }
    substep_loop(
        component, owner, config, globals, grid, queries, chain,
        speed, fixed::div_or_zero(speed, SUBSTEP));
}

void RouteFollower::tail_displace(
    MovementState& component,
    MoveEntity& owner,
    const MovementConfig& config,
    const MovementGlobals& globals,
    const MovementQueries& queries,
    MovementChain& chain,
    int32_t speed) noexcept {
    Vec2i waypoint = WaypointSelector::select_waypoint(
        component, owner, config, globals, queries, chain);
    component.set_work_vector(waypoint.x, waypoint.y);
    chain.mark("facing_gate");
    follower_step(chain, component, owner, waypoint, speed, queries.facing_gate() & 1, 0);
}

void RouteFollower::substep_loop(
    MovementState& component,
    MoveEntity& owner,
    const MovementConfig& config,
    const MovementGlobals& globals,
    const GridView& grid,
    const MovementQueries& queries,
    MovementChain& chain,
    int32_t speed,
    int32_t substep_limit) noexcept {
    int32_t iteration = 0;
    int32_t remaining = speed;
    while (true) {
        Vec2i waypoint = WaypointSelector::select_waypoint(
            component, owner, config, globals, queries, chain);
        component.set_work_vector(waypoint.x, waypoint.y);
        int32_t next_remaining = wrap_sub(remaining, SUBSTEP);
        int32_t step_size = speed > SUBSTEP - 1 ? std::min(remaining, SUBSTEP) : remaining;
        chain.mark("facing_gate");
        follower_step(chain, component, owner, waypoint, step_size, queries.facing_gate() & 1, 0);
        if (component.waypoint_reached != 0) {
            component.route.pop();
            chain.direction_init();
            if (config.jump_enabled) {
                cross_water_by_jumping(component, owner, config, globals, grid, chain);
            }
        }
        if (iteration < substep_limit && !component.route.empty()) {
            iteration++;
            remaining = next_remaining;
            continue;
        }
        return;
    }
}

// ============================================================================
// MovementVisit
// Ported from org/crforge/core/pathfinding/move/MovementVisit.java @ c82e2d0f
// ============================================================================
void MovementVisit::movement_visit(
    MovementState& component,
    MoveEntity& owner,
    const AttachedParent* parent,
    const MovementConfig& config,
    const MovementConfig* parent_config,
    const MovementQueries& queries,
    bool no_check_collisions,
    MovementChain& chain) noexcept {
    if (parent != nullptr && parent->entity != nullptr && parent_config != nullptr) {
        attached_placement(owner, *parent, config, *parent_config, chain);
        return;
    }
    if (owner.state == GridEntityState::MORPHING) {
        return;
    }
    if (component.block_countdown >= 1) {
        if (component.pushback_budget >= 1) {
            chain.push_pass();
        }
        chain.displace(component.target_x, component.target_y, component.pushback_budget, 0, 0);
        component.block_countdown = wrap_sub(component.block_countdown, 1);
        if (component.block_countdown == 0) {
            component.pushback_budget = 0;
        }
        return;
    }
    if (component.pushback_in_flight != 0) {
        pushback_visit(component, owner, config, queries, no_check_collisions, chain);
        if (chain.globals->reset_charge_during_pushback_when_movement_disabled &&
            component.charge_progress != MovementState::CHARGE_INACTIVE &&
            movement_disabled(owner, queries)) {
            ChargeBookkeeping::reset_charge(component, config, queries, chain);
        }
        return;
    }
    chain.mark("route_query");
    if ((queries.route_request() & 1) != 0) {
        chain.prepare_route();
    }
    chain.follow();
}

bool MovementVisit::movement_disabled(
    const MoveEntity& owner, const MovementQueries& queries) noexcept {
    const EntityFlagBits& bits = owner.bits();
    if ((owner.flags & (bits.no_move | bits.no_move_allow_attract)) != 0) {
        return true;
    }
    int32_t speed = queries.row_speed();
    if (speed < 1 || !queries.has_modifier_component()) {
        return false;
    }
    return queries.speed_through_modifiers(speed) == 0;
}

void MovementVisit::attached_placement(
    MoveEntity& owner,
    const AttachedParent& parent,
    const MovementConfig& config,
    const MovementConfig& parent_config,
    MovementChain& chain) noexcept {
    const MoveEntity& parent_entity = *parent.entity;
    int32_t parent_heading = fixed::angle_of_vector(parent_entity.dir_x, parent_entity.dir_y);
    int32_t share = fixed::div(wrap_mul(parent.share_angle, config.spawn_max_angle), FULL_TURN);
    int32_t base = wrap_add(wrap_add(parent_heading, config.spawn_angle_shift), share);
    int32_t radius = parent_config.spawn_radius;
    int32_t offset_x = fixed::div(wrap_mul(fixed::sine1024(wrap_add(base, 270)), radius), SINE_SCALE);
    int32_t offset_y = fixed::div(wrap_mul(fixed::sine1024(wrap_add(base, 180)), radius), SINE_SCALE);
    set_position(
        owner,
        wrap_add(parent_entity.x, offset_x),
        wrap_add(parent_entity.y, offset_y),
        config.flying_height);
    chain.mark("position_changed");
    if (owner.state != GridEntityState::ATTACKING) {
        owner.dir_x = parent_entity.dir_x;
        owner.dir_y = parent_entity.dir_y;
        return;
    }
    int32_t limit = config.spawn_attach_max_rotation;
    if (limit == 0) {
        return;
    }
    int32_t parent_angle = fixed::angle_of_vector(parent_entity.dir_x, parent_entity.dir_y);
    int32_t owner_angle = fixed::angle_of_vector(owner.dir_x, owner.dir_y);
    int32_t distance = java_abs(wrap_sub(owner_angle, parent_angle));
    int32_t candidate = owner_angle;
    if (java_abs(wrap_sub(wrap_sub(owner_angle, FULL_TURN), parent_angle)) < distance) {
        candidate = wrap_sub(owner_angle, FULL_TURN);
    }
    if (java_abs(wrap_sub(wrap_add(owner_angle, FULL_TURN), parent_angle)) < distance) {
        candidate = wrap_add(owner_angle, FULL_TURN);
    }
    int32_t delta = wrap_sub(candidate, parent_angle);
    int32_t sign = delta >= 1 ? 1 : (delta < 0 ? -1 : 0);
    int32_t rotation = std::min(limit, distance);
    int32_t heading = wrap_add(parent_angle, wrap_mul(sign, rotation));
    owner.dir_x = fixed::div(fixed::sine1024(wrap_add(heading, 90)), 4);
    owner.dir_y = fixed::div(fixed::sine1024(heading), 4);
}

void MovementVisit::pushback_visit(
    MovementState& component,
    MoveEntity& owner,
    const MovementConfig& config,
    const MovementQueries& queries,
    bool no_check_collisions,
    MovementChain& chain) noexcept {
    if (!no_check_collisions && component.pushback_budget >= 1) {
        chain.push_pass();
        chain.mark("cell_test");
        if ((queries.cell_test(owner.x, owner.y) & 1) != 0) {
            chain.mark("air");
            if ((queries.air() & 1) == 0) {
                chain.mark("hovering");
                if ((queries.hovering() & 1) == 0) {
                    chain.mark("relocate");
                    int32_t packed = queries.relocate(owner.x, owner.y);
                    set_position(owner, packed & 0xffff, packed >> 16, owner.z);
                }
            }
        }
    }
    component.pushback_budget = wrap_sub(component.pushback_budget, PUSHBACK_DECAY);
    int32_t budget = component.pushback_budget;
    int32_t was_in_flight = component.pushback_in_flight;
    chain.displace(component.target_x, component.target_y, budget, 1, component.attack_pushback);
    component.pushback_in_flight = budget >= 0 ? 1 : 0;
    if (was_in_flight == 0 || budget >= 0) {
        return;
    }
    if (component.attack_pushback != 0) {
        chain.mark("attack_pushback_end");
        if (config.attack_pushback_end_action != nullptr) {
            chain.mark(config.attack_pushback_end_action);
        }
    }
    if (chain.globals->pushback_end_drops_route) {
        component.route.clear();
        component.route_leads_away = 0;
    }
}

void MovementVisit::set_position(MoveEntity& entity, int32_t x, int32_t y, int32_t z) noexcept {
    if (entity.x == UNSET_POSITION) {
        entity.prev_x = x;
        entity.prev_y = y;
        entity.prev_z = z;
    }
    entity.x = x;
    entity.y = y;
    entity.z = z;
}

// ============================================================================
// MovementChain
// Ported from org/crforge/core/pathfinding/move/MovementChain.java @ c82e2d0f
// ============================================================================
void MovementChain::request_state(const char* name, int32_t state) noexcept {
    mark(name);
    requests.request_state(state);
}

void MovementChain::dash_landed() noexcept {
    mark("on_stop");
    requests.dash_landed();
}

void MovementChain::start_charging() noexcept {
    mark("start_charging");
    requests.charge_completed();
}

void MovementChain::prepare_route() noexcept {
    RoutePreparation::prepare_route(
        *component, *owner, *grid, *globals, reference, queries, *this);
}

void MovementChain::follow() noexcept {
    RouteFollower::follow(*component, *owner, *config, *globals, *grid, queries, *this);
}

void MovementChain::avoidance() noexcept {
    int32_t radius = std::min(owner->collision_radius, AvoidanceHandler::QUERY_RADIUS_CLAMP);
    const MoveEntity* near_buf[MAX_ENTITIES];
    int32_t count = neighbours.near(
        wrap_add(owner->x, owner->dir_x), wrap_add(owner->y, owner->dir_y),
        radius, near_buf, MAX_ENTITIES);
    AvoidanceHandler::avoidance(*component, *owner, near_buf, count, queries, *this);
    neighbours.release();
}

void MovementChain::push_pass() noexcept {
    const MoveEntity* near_buf[MAX_ENTITIES];
    int32_t count = neighbours.near(
        owner->x, owner->y,
        wrap_add(owner->collision_radius, PushPass::QUERY_MARGIN),
        near_buf, MAX_ENTITIES);
    PushPass::push_pass(*component, *owner, near_buf, count, queries, *this);
    neighbours.release();
}

int32_t MovementChain::aligned_static_neighbours() noexcept {
    int32_t x = owner->x;
    int32_t y = owner->y;
    const MoveEntity* near_buf[MAX_ENTITIES];
    int32_t count = neighbours.near(x, y, AlignedStaticCheck::QUERY_RADIUS, near_buf, MAX_ENTITIES);
    Vec2i other_buf[MAX_OTHER_OBJECTS];
    int32_t other_count = neighbours.other_objects_near(
        x, y, AlignedStaticCheck::QUERY_RADIUS, other_buf, MAX_OTHER_OBJECTS);
    int32_t result = AlignedStaticCheck::answer(*owner, near_buf, count, other_buf, other_count);
    neighbours.release();
    return result;
}

MovementOutcome MovementChain::displace(
    int32_t target_x,
    int32_t target_y,
    int32_t budget,
    int32_t update_facing,
    int32_t attack_flag) noexcept {
    Displacement::displace(
        *component, *owner, *grid, *config, *globals, queries, *this,
        target_x, target_y, budget, update_facing, attack_flag);
    return MovementOutcome{owner->x, owner->y, component->waypoint_reached};
}

void MovementChain::direction_init() noexcept {
    DirectionInitializer::direction_init(*component, *owner, grid->width);
    mark("direction_init");
}

// ============================================================================
// HideHandler
// Ported from org/crforge/core/pathfinding/state/HideHandler.java @ c82e2d0f
// ============================================================================
int32_t HideHandler::visit(
    int32_t counter,
    int32_t state,
    int32_t step_ms,
    bool hides_when_not_attacking,
    int32_t hide_time_ms,
    int32_t up_time_ms,
    bool building,
    HideEffectLog* effects) noexcept {
    bool hide =
        hides_when_not_attacking &&
        state != GridEntityState::ATTACKING &&
        state != GridEntityState::DEPLOYING;
    if (step_ms == 0) {
        return counter;
    }
    int32_t start = counter;
    int32_t stored = counter;
    int32_t period = wrap_add(hide_time_ms, up_time_ms);
    int32_t next = wrap_add(start, step_ms);
    if (start < 0 && next >= 0) {
        start = 0;
        next = wrap_add(next, period);
        stored = 0;
    }
    if (next < 0) {
        if (!hide) {
            return next;
        }
        next = wrap_neg(next);
        stored = std::max(wrap_sub(next, step_ms), 0);
        return hide_going_down(stored, next, period, hide_time_ms, building, effects);
    }
    int32_t current = stored;
    bool keeps_on = (start < hide_time_ms && current >= 1) ? hide : true;
    if (!keeps_on) {
        if (building && hide_time_ms < s32_shl(next, 1)) {
            if (effects != nullptr) {
                effects->add(HideEffect::Appear);
            }
        }
        int32_t back = wrap_neg(next);
        current = std::max(wrap_sub(back, step_ms), wrap_neg(hide_time_ms));
        stored = current;
        if (next != 0) {
            return back;
        }
    }
    if (hide) {
        return hide_going_down(stored, next, period, hide_time_ms, building, effects);
    }
    if (current == 0) {
        return 0;
    }
    if (next <= period) {
        return hide_step(stored, next, period, hide_time_ms, building, effects);
    }
    return 0;
}

// ============================================================================
// ResumeHelper
// Ported from org/crforge/core/pathfinding/state/ResumeHelper.java @ c82e2d0f
// ============================================================================
void ResumeHelper::resume(
    MoveEntity& entity,
    const StateVisitConfig& config,
    const StateQueries& queries,
    MarkerLog* chain,
    const StateSetter& setter) noexcept {
    int32_t state = entity.state;
    if (state == GridEntityState::MORPHING ||
        state == GridEntityState::WAITING_TO_DEPLOY ||
        state == GridEntityState::FOLLOWING_REMOVED ||
        state == GridEntityState::FOLLOWING_REMOVED_BUILDING) {
        return;
    }
    if (state == GridEntityState::CASTING) {
        add_marker(chain, "ability_cast_active");
        if (!queries.ability_cast_active) {
            return;
        }
        if (!(config.ability_present && config.ability_holds_state)) {
            return;
        }
    }
    add_marker(chain, "may_hold_route");
    if (queries.may_hold_route) {
        add_marker(chain, "grid_route_flag");
        bool route_flag = queries.grid_route_flag;
        add_marker(chain, "grid_allows_route");
        if (queries.grid_allows_route_for(route_flag)) {
            setter.set_state(entity, GridEntityState::MOVING);
            return;
        }
    }
    add_marker(chain, "has_hit_points");
    if (queries.has_hit_points) {
        setter.set_state(entity, GridEntityState::STANDING);
        return;
    }
    if (config.kamikaze || config.king_tower_middle || config.neutral_object) {
        return;
    }
    add_marker(chain, "remove");
}

// ============================================================================
// EntityStateVisit
// Ported from org/crforge/core/pathfinding/state/EntityStateVisit.java @ c82e2d0f
// ============================================================================
void EntityStateVisit::state_visit(
    MoveEntity& entity,
    StateTimers& timers,
    MovementState* movement,
    const StateVisitConfig& config,
    const StateVisitGlobals& globals,
    const StateQueries& queries,
    MarkerLog* chain,
    const StateSetter& setter) noexcept {
    // 1. A unit that ran out of route while pathfinding has arrived.
    int32_t word = entity.state;
    if (static_cast<int32_t>(static_cast<uint32_t>(entity.state) & ~uint32_t{1}) ==
        GridEntityState::SPAWN_PATHFIND) {
        MovementState* component = entity.movement_active ? movement : nullptr;
        entity.pending_flags |= entity.bits().disable_physical;
        if (component != nullptr &&
            component->route.empty() &&
            (entity.flags & (entity.bits().no_move_allow_attract | entity.bits().no_move)) == 0 &&
            (entity.flags & entity.bits().captured) == 0) {
            word = arrival(entity, *component, config, queries, chain, setter);
        } else {
            word = entity.state;
        }
    }

    // 2. Elapsed time & first-tick spawn immunity.
    if (GridEntityState::in_mask(word, GridEntityState::DELAY_SKIP_MASK)) {
        if (timers.spawn_immune) {
            accumulate(timers, globals);
        }
    } else {
        entity.delay = wrap_add(entity.delay, TICK_MS);
        if (timers.spawn_immune) {
            accumulate(timers, globals);
        }
    }

    // 3. Staggered unit counts down and exits early.
    if (entity.state == GridEntityState::WAITING_TO_DEPLOY) {
        entity.delay = wrap_sub(std::max(entity.delay, TICK_MS), TICK_MS);
        if (entity.delay == 0) {
            setter.set_state(entity, GridEntityState::DEPLOYING);
        }
        return;
    }

    // 4. Landed dash hold.
    if (entity.block_countdown_ms >= 1) {
        entity.block_countdown_ms = wrap_add(entity.block_countdown_ms, TICK_MS);
        if (entity.block_countdown_ms >= config.dash_landing_time_ms) {
            entity.block_countdown_ms = 0;
            add_marker(chain, "dash_landed");
            queries.run_landing_end();
            setter.set_state(entity, GridEntityState::MOVING);
        }
    }

    // 5. Not-attacking section & Kamikaze drain.
    queries.run_not_attacking();
    queries.run_kamikaze_drain();

    // 6. Pending damage duration & removal request.
    entity.pending_damage_duration_ms =
        wrap_sub(std::max(entity.pending_damage_duration_ms, TICK_MS), TICK_MS);
    add_marker(chain, "has_hit_points");
    if (!queries.has_hit_points &&
        !config.king_tower_middle &&
        entity.deploy_countdown == 0 &&
        !config.neutral_object) {
        if (config.kamikaze) {
            add_marker(chain, "remove");
        }
        timers.removal_requested = true;
    }

    // 7. Dash immunity top-up or countdown.
    bool top_up;
    if (queries.protected_from_damage && queries.protection_applies) {
        top_up = true;
    } else if (timers.attached) {
        top_up = true;
    } else if (entity.state == GridEntityState::DASHING &&
               config.dash_immune_to_damage_time_ms > 0) {
        top_up = true;
    } else {
        top_up = timers.stops_at_goal_row;
    }
    if (top_up) {
        timers.dash_immunity_remaining_ms = config.dash_immune_to_damage_time_ms;
    } else {
        timers.dash_immunity_remaining_ms = wrap_sub(timers.dash_immunity_remaining_ms, TICK_MS);
    }

    // 8. Requested ability starts or pauses cooldown.
    if (timers.ability_ready) {
        add_marker(chain, "ability_trigger_ready");
        if (queries.ability_trigger_ready()) {
            timers.ability_ready = false;
            setter.set_state(entity, GridEntityState::CASTING);
        } else {
            entity.pending_flags |= entity.bits().ability_cooldown_paused;
        }
    }

    // 9. Casting and ability follow-up countdowns.
    if (entity.state == GridEntityState::CASTING) {
        entity.pending_flags |= entity.bits().casting_ability;
        add_marker(chain, "ability_cast_active");
        if (queries.ability_cast_active && config.ability_present && config.ability_holds_state) {
            ResumeHelper::resume(entity, config, queries, chain, setter);
        } else {
            queries.run_cast_orientation();
            timers.ability_warning_countdown = wrap_sub(timers.ability_warning_countdown, 1);
            timers.ability_countdown = wrap_sub(timers.ability_countdown, 1);
            if (timers.ability_warning_countdown == 0) {
                add_marker(chain, "ability_warning");
                queries.run_ability_effect();
            }
            if (timers.ability_countdown <= 0 && entity.state == GridEntityState::CASTING) {
                setter.set_state(entity, GridEntityState::STANDING);
            }
        }
    }
    bool holding_follow_up = false;
    if (entity.state == GridEntityState::ABILITY_FOLLOW_UP) {
        holding_follow_up = follow_up_step(entity, timers, config, setter);
        if (holding_follow_up) {
            word = GridEntityState::ABILITY_FOLLOW_UP;
        }
    }

    // 10. Removed-from-play follow states.
    if (!holding_follow_up) {
        if (entity.state == GridEntityState::FOLLOWING_REMOVED_BUILDING &&
            !timers.follow_target.valid()) {
            setter.set_state(entity, GridEntityState::STANDING);
        }
        if (entity.state == GridEntityState::FOLLOWING_REMOVED) {
            if (timers.follow_target.valid()) {
                int32_t copy_x = entity.prev_x;
                int32_t copy_y = entity.prev_y;
                Vec2i pos = timers.follow_target.position();
                state_set_position(entity, pos.x, pos.y);
                if (entity.x != copy_x || entity.y != copy_y) {
                    entity.dir_x = wrap_sub(entity.x, copy_x);
                    entity.dir_y = wrap_sub(entity.y, copy_y);
                }
            } else {
                setter.set_state(entity, GridEntityState::STANDING);
            }
            add_marker(chain, "visit_tail");
            return;
        }
        word = entity.state;
    }

    // 11. Deployment countdown & resume.
    if (word == GridEntityState::CLONE_SETUP || entity.deploy_countdown >= 1) {
        int32_t remaining;
        if (config.deploy_time_affected_by_character_speed) {
            add_marker(chain, "scaled_deploy_step");
            remaining = wrap_sub(entity.deploy_countdown, queries.scaled_deploy_step_ms);
        } else {
            remaining = wrap_sub(entity.deploy_countdown, TICK_MS);
        }
        entity.deploy_countdown = std::max(remaining, 0);
        if (remaining > 0) {
            return;
        }
        if (entity.state == GridEntityState::CLONE_SETUP) {
            return;
        }
        ResumeHelper::resume(entity, config, queries, chain, setter);
        if (config.hide_before_first_hit || config.hides_when_not_attacking) {
            add_marker(chain, "deploy_end_visit");
            queries.run_deploy_end_visit();
        }
    }

    // 12. Stop at goal row.
    if (entity.state == GridEntityState::MOVING && timers.stops_at_goal_row) {
        add_marker(chain, "goal_row");
        if (queries.goal_row == fixed::div_or_zero(entity.y, CELL_UNITS)) {
            setter.set_state(entity, GridEntityState::STANDING);
        }
    }

    add_marker(chain, "elixir");

    if (config.hides_when_not_attacking || config.hide_before_first_hit) {
        add_marker(chain, "hide");
        queries.run_hide();
    }

    add_marker(chain, "spawner");

    // 13. Morph countdown.
    if (entity.state == GridEntityState::MORPHING) {
        timers.morph_countdown_ms = wrap_sub(std::max(timers.morph_countdown_ms, TICK_MS), TICK_MS);
        if (timers.morph_countdown_ms == 0) {
            setter.set_state(entity, GridEntityState::STANDING);
        }
    }
    add_marker(chain, "visit_tail");
}

int32_t EntityStateVisit::arrival(
    MoveEntity& entity,
    MovementState& component,
    const StateVisitConfig& config,
    const StateQueries& queries,
    MarkerLog* chain,
    const StateSetter& setter) noexcept {
    int32_t explicit_x = component.explicit_x;
    int32_t explicit_y = component.explicit_y;
    if (explicit_x >= 0 && explicit_y >= 0) {
        state_set_position(entity, explicit_x, explicit_y);
        entity.z = config.flying_height;
    }
    int32_t state = entity.state;
    if (state == GridEntityState::INGAME_PATHFIND) {
        component.explicit_x = -1;
        component.explicit_y = -1;
        add_marker(chain, "pathfind_arrival");
        if (config.ingame_pathfind_ends_in_deploy) {
            setter.set_state(entity, GridEntityState::DEPLOYING);
            add_marker(chain, "pathfind_arrival_deploy");
        } else {
            setter.set_state(entity, GridEntityState::MOVING);
        }
        if (config.on_ingame_pathfind_stop_action != nullptr) {
            add_marker(chain, config.on_ingame_pathfind_stop_action);
        }
        return entity.state;
    }
    if (state == GridEntityState::SPAWN_PATHFIND) {
        component.explicit_x = -1;
        component.explicit_y = -1;
        if (config.deploy_time_ms != 0) {
            setter.set_state(entity, GridEntityState::DEPLOYING);
            entity.dir_x = 0;
            entity.dir_y = (queries.team == 0) ? 256 : -256;
        } else {
            setter.set_state(entity, GridEntityState::MOVING);
        }
        add_marker(chain, "spawn_arrival");
        if (config.spawn_pathfind_morph) {
            add_marker(chain, "spawn_pathfind_morph");
        }
        return entity.state;
    }
    return state;
}

void EntityStateVisit::accumulate(
    StateTimers& timers, const StateVisitGlobals& globals) noexcept {
    timers.spawn_immune_elapsed_ms = wrap_add(timers.spawn_immune_elapsed_ms, TICK_MS);
    if (timers.spawn_immune_elapsed_ms > globals.attack_finish_time_ms) {
        timers.spawn_immune = false;
    }
}

} // namespace crsim::move
