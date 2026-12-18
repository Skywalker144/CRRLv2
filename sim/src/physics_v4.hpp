// Immutable V4 physics, included after CrSimV2Tables in sim_capi_v2.cpp.
// Indices in Effect are CRTB row numbers. Only the exported arrays use V2 IDs.
#pragma once
#include "physics_v4_hash.hpp"
#include "physics_v4_projection.hpp"
#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>
#include "physics_v4_placement.hpp"

namespace physics_v4 {
using namespace crsim;

struct Effect {
    int card_id = -1, unit_id = -1, proj_id = -1, aoe_id = -1, level = 11;
    int damage = 0, tower = 0, building = 0, radius = 0, speed = 0;
    int deploy_ms = 0, first_ms = 0, period_ms = 0, waves = 1;
    int roll_id = -1, roll_len = 0, roll_hw = 0, roll_speed = 0;
    int deploy_damage = 0, deploy_radius = 0, unit_count = 0;
    int laser_action = -1, pull_percent = 0;
    std::array<int,3> void_damage{}, void_tower{}, void_building{};
    bool air = false, ground = false, top3 = false, summon = false, ally = false, expanding = false;
    int hp = 0, shield = 0, death_damage = 0, death_count = 0;
    double dps = 0;
    int special_range = 0, special_min_range = 0, special_damage = 0;

    void multiply(int n) noexcept {
        damage *= n; tower *= n; building *= n;
    }
    void add(const Effect& other) noexcept {
        damage += other.damage;
        tower += other.tower;
        building += other.building;
        air |= other.air;
        ground |= other.ground;
        top3 |= other.top3;
        summon |= other.summon;
        ally |= other.ally;
        expanding |= other.expanding;
        radius = std::max(radius, other.radius);
        if (other.pull_percent) pull_percent = other.pull_percent;
        if (other.special_damage > 0) {
            special_damage = other.special_damage;
            special_range = other.special_range;
        }
        if (other.laser_action >= 0) {
            laser_action = other.laser_action;
            void_damage = other.void_damage;
            void_tower = other.void_tower;
            void_building = other.void_building;
        }
        if (other.waves > waves || other.laser_action >= 0) {
            waves = other.waves;
            period_ms = other.period_ms;
            first_ms = other.first_ms;
        }
    }
};

struct Tables {
    alignas(64) float stat[2048][64]{};
    alignas(64) float desc[516][24]{};
    Effect info[516]{}, unit[764]{}, proj[384]{}, aoe[299]{};
    int damage_l12[764]{};
    const DeploymentMap* deployment = nullptr;
};

inline float level_ratio(const CrSimV2Tables& ctx, int id, bool high, int level) noexcept {
    if (!ctx.phys || id <= 0 || id >= 190 || level < 1) return 0;
    const int row = ctx.phys->info[id == 124 ? 256 + int(high) : id].card_id;
    if (row < 0) return 0;
    const auto& t = ctx.tables;
    const int rarity = t.cards[row].rarity_id;
    const int offset = t.rarities[rarity].relative_level;
    auto multiplier = [&](int l) { return l <= offset+1 ? 100 : t.rarity_multiplier(rarity, l-offset-2); };
    return float(multiplier(level)) / multiplier(11);
}

namespace detail {
inline float sym(double x) { return float(std::copysign(std::log1p(std::abs(x)) / 10.0, x)); }
inline float norm(int x, int divisor, double upper = 2) {
    return float(std::clamp(double(x)/divisor, 0.0, upper));
}
inline int footprint(const UnitRow& u) noexcept {
    DeployUnitInfo d{};
    d.collision_radius = u.collision_radius;
    d.tile_size_override = u.tile_size_override;
    return PlacementSearch::footprint(d);
}
using Mechanisms = std::bitset<128>;
inline void project(float* row, const Mechanisms& mask) {
    row[47] = norm(int(mask.count()), 10);
    for (int j = 0; j < 16; ++j) {
        double sum = 0;
        for (int i = 0; i < 128; ++i) {
            if (!mask[i]) continue;
            float w;
            std::memcpy(&w, &projection[i][j], sizeof(w));
            sum += w;
        }
        row[48+j] = float(std::tanh(sum));
    }
}

struct Resolver {
    const GameTables& t;
    const CompiledBattleTables& compiled;
    const ScalingGlobals& scaling;
    const int level;
    // This is a recursion stack, not a global visited set. Repeated siblings are distinct waves.
    std::array<uint8_t,4096> active{};
    explicit Resolver(const CrSimV2Tables& ctx, int l)
        : t(ctx.tables), compiled(*ctx.compiled), scaling(compiled.scaling_globals), level(l) {
        if (t.actions.size()+t.area_effects.size()+t.projectiles.size() > active.size())
            throw std::logic_error("CRTB action graph exceeds V4 path stack");
    }
    struct Path {
        uint8_t& bit;
        explicit Path(uint8_t& b) : bit(b) { bit = 1; }
        ~Path() { bit = 0; }
    };

    const RarityTable& rarity(int ri) const { return compiled.rarity_tables.at(ri); }
    int packed(int ri, bool king = false) const {
        return king ? PackedLevel::king(level, rarity(ri)) : PackedLevel::from_level(level, rarity(ri));
    }
    int scale(int value, int ri, ScalingMode mode = ScalingMode::CARD_DAMAGE) const {
        return value > 0 ? LevelScaling::scale(scaling, value, packed(ri), mode, &rarity(ri)) : 0;
    }
    int field(int id, std::string_view key, int fallback = -1) const {
        auto* f = t.find_action_field(id, key);
        return f ? f->val_a : fallback;
    }

    // ActionClass fingerprint follows the ActionRow sub_actions and next_action_id DAG.
    void roots(Mechanisms& m, std::initializer_list<int> seeds) const {
        std::vector<int> todo;
        for (auto i : seeds) if (i >= 0) todo.push_back(i);
        if (todo.empty()) return;
        std::vector<bool> seen(t.actions.size());
        while (!todo.empty()) {
            int i = todo.back();
            todo.pop_back();
            if (i < 0 || seen.at(i)) continue;
            seen[i] = true;
            const auto& a = t.actions[i];
            if (a.class_type > 0 && a.class_type < 128) m.set(a.class_type);
            if (a.next_action_id >= 0) todo.push_back(a.next_action_id);
            for (int j = 0; j < a.sub_actions.count; ++j) todo.push_back(t.ids_ptr(a.sub_actions)[j]);
        }
    }
    Effect typed(int id, int ri, bool buff = false) const {
        Effect e;
        if (id < 0) return e;
        const auto& d = t.damage_types.at(id);
        auto amount = [&](int v) { return (d.enable_level_scaling || buff) ? scale(v, ri) : std::max(0,v); };
        e.damage = amount(d.amount(false));
        e.tower = amount(d.amount(true,true));
        e.building = amount(d.amount(false,true));
        return e;
    }

    Effect buff(int id, int ms) const {
        Effect e;
        if (id < 0) return e;
        const auto& b = t.buffs.at(id);
        if (b.damage_type_id >= 0) {
            e = typed(b.damage_type_id, b.rarity_id, true);
        } else if (b.damage_per_second > 0 || b.crown_tower_damage_per_hit > 0) {
            const int dps = buff_damage_per_second(b, packed(b.rarity_id), scaling);
            e.damage = dps * (b.hit_frequency < 0 ? 1000 : b.hit_frequency) / 1000;
            e.tower = b.crown_tower_damage_per_hit > 0
                ? scale(b.crown_tower_damage_per_hit, b.rarity_id)
                : DirectHit::crown_tower_damage(b.crown_tower_damage_percent, dps)
                  * std::max(0, b.hit_frequency) / 1000;
            e.building = b.building_damage_percent != 0 ? e.damage*b.building_damage_percent/100 : e.damage;
        }
        if (b.no_effect_to_crown_towers) e.tower = 0;
        if (b.ignore_buildings) e.building = e.tower = 0;
        e.period_ms = e.first_ms = std::max(0, b.hit_frequency);
        e.waves = e.period_ms > 0 ? std::max(1, ms/e.period_ms) : 1;
        e.multiply(e.waves);
        e.pull_percent = b.attract_percentage;
        e.ally = b.clone_buff || b.heal_type_id >= 0 || b.heal_per_second > 0
              || b.speed_multiplier > 100 || b.hit_speed_multiplier > 100;
        return e;
    }

    Effect action(int id, int ms, int ri) {
        Effect e;
        if (id < 0 || active.at(id)) return e;
        Path path(active[id]);
        const auto& a = t.actions.at(id);
        if (a.class_type == ACT_LASER_BALL) {
            e.laser_action = id;
            e.period_ms = std::max(1, field(id, "HitFrequency", 1000));
            e.first_ms = field(id, "FirstHitDelay", 0);
            e.waves = std::max(1, (ms-e.first_ms)/e.period_ms);
            e.radius = field(id, "DetectionRadius", 0);
            const int filter = field(id, "HitFilter");
            if (filter >= 0) { e.air = !t.filters.at(filter).filter_flying; e.ground = true; }
            if (const auto* f = t.find_action_field(id,"OnDetectedUnitActionList")) {
                for (int i = 0; i < std::min(3, f->val_b); ++i) {
                    auto wave = action(t.id_pool.at(f->val_a+i), 0, ri);
                    e.void_damage[i] = wave.damage;
                    e.void_tower[i] = wave.tower;
                    e.void_building[i] = wave.building;
                }
                e.damage = e.void_damage[0];
                e.tower = e.void_tower[0];
                e.building = e.void_building[0];
                e.multiply(e.waves);
            }
            return e;
        }
        if (a.class_type == ACT_CLONE) e.ally = true;
        if (a.class_type == ACT_EXECUTIONER_EVO_PROJECTILE) {
            e.damage = e.tower = e.building = scale(field(id,"Damage"), ri);
            e.special_damage = scale(field(id,"StrongDamage"), ri);
            e.special_range = field(id, "StrongDamageRange", 0);
        }
        if (a.class_type == ACT_GOBLIN_DRILL_EVO_RELOCATE)
            e.add(action(field(id,"FirstAppearAction"),0,ri));
        if (const auto* f = t.find_action_field(id, "SpawnData")) {
            switch (f->type) {
                // A world/relative-location spawn creates a separate child with its own
                // coordinates. Its radius and hit filter do not belong to this parent.
                case AFT_AOE_REF:
                    if (a.class_type == ACT_SPAWN) e.add(area(f->val_a));
                    break;
                case AFT_BUFF_REF: e.add(buff(f->val_a, std::max(ms, field(id, "SpawnTime", ms)))); break;
                case AFT_PROJ_REF: e.add(projectile(f->val_a)); break;
                case AFT_UNIT_REF: e.summon = f->val_a >= 0; break;
                default: break;
            }
        }
        if (a.class_type == ACT_RUN_ON_INSTIGATOR)
            e.add(action(field(id, "ActionToExecute"), ms, ri));
        for (int i = 0; i < a.fields.count; ++i) {
            const auto& f = t.action_fields[a.fields.offset+i];
            if (f.type == AFT_DAMAGE_TYPE) e.add(typed(f.val_a, ri));
        }
        for (int i = 0; i < a.sub_actions.count; ++i) {
            const auto child = action(t.ids_ptr(a.sub_actions)[i], ms, ri);
            if (a.class_type == ACT_SELECT && !child.damage && !child.tower && !child.summon) continue;
            e.add(child);
            if (a.class_type == ACT_SELECT) break;
        }
        e.add(action(a.next_action_id, ms, ri));
        return e;
    }

    Effect area(int id) {
        Effect e;
        if (id < 0) return e;
        const auto pos = t.actions.size()+id;
        if (active.at(pos)) return e;
        Path path(active[pos]);
        const auto& a = t.area_effects.at(id);
        e.level = level;
        e.aoe_id = id;
        e.radius = std::max({a.radius, a.max_radius, a.shape_radius});
        e.expanding = a.max_radius > a.radius && a.life_duration_ms > 0;
        e.air = a.hits_air;
        e.ground = a.hits_ground;
        e.top3 = a.hit_biggest_targets;
        e.summon = a.spawn_character_unit_id >= 0;
        e.ally = a.cloning;
        if (a.filter_hits && a.filter_id >= 0) {
            const auto& f = t.filters.at(a.filter_id);
            if (f.match_type_characters || f.match_team_enemy) {
                e.air |= !f.filter_flying;
                e.ground = true;
            }
        }
        e.first_ms = std::max(0,a.hit_speed_offset_ms);
        e.period_ms = std::max(0,a.hit_speed_ms);
        e.damage = e.building = scale(a.damage, a.rarity_id);
        e.tower = DirectHit::crown_tower_damage(a.crown_tower_damage_percent,e.damage);
        const int hits = a.hit_speed_ms > 0 && !a.one_hit_per_target
                       ? std::max(1, a.life_duration_ms/a.hit_speed_ms) : 1;
        if (e.damage) { e.waves = hits; e.multiply(hits); }
        e.add(typed(a.typed_damage_id >= 0 ? a.typed_damage_id : a.damage_type_id, a.rarity_id));
        if (a.projectile_id >= 0) {
            e.proj_id = a.projectile_id;
            e.add(projectile(a.projectile_id));
        }
        if (a.buff_id >= 0) {
            auto b = buff(a.buff_id, a.life_duration_ms > 0 ? a.life_duration_ms : a.buff_time_ms);
            e.add(b);
            if (b.damage && b.first_ms > 0) e.first_ms = b.first_ms;
        }
        e.add(area(a.spawn_area_effect_id));
        e.add(action(a.on_starting_action_id, a.life_duration_ms, a.rarity_id));
        e.add(action(a.on_hit_action_id, a.life_duration_ms, a.rarity_id));
        if (a.hit_biggest_targets) {
            e.first_ms = a.hit_speed_offset_ms;
            e.period_ms = a.hit_speed_ms;
            e.waves = a.hit_speed_ms > 0 ? 1+std::max(0,a.life_duration_ms-e.first_ms)/a.hit_speed_ms : 1;
        }
        if (a.ignore_buildings) e.tower = e.building = 0;
        return e;
    }

    Effect projectile(int id) {
        Effect e;
        if (id < 0) return e;
        const auto pos = t.actions.size()+t.area_effects.size()+id;
        if (active.at(pos)) return e;
        Path path(active[pos]);
        const auto& p = t.projectiles.at(id);
        e.level = level;
        e.proj_id = id;
        e.radius = std::max(p.radius, p.projectile_radius);
        e.speed = p.speed;
        e.air = p.aoe_to_air;
        e.ground = p.aoe_to_ground;
        e.summon = p.spawn_character_unit_id >= 0;
        const int key = packed(p.rarity_id, p.damage_mode == SCALING_KING_DAMAGE);
        e.damage = e.building = ProjectileAmounts::damage(scaling, p, key);
        e.tower = ProjectileAmounts::tower_damage(scaling, p, key);
        if (p.on_starting_action_id >= 0 && !e.damage) {
            auto hook = action(p.on_starting_action_id, 0, p.rarity_id);
            if (hook.special_damage > 0) e.add(hook);
        }
        if (p.spawn_projectile_id >= 0) {
            auto sub = projectile(p.spawn_projectile_id);
            e.add(sub);
        }
        e.add(area(p.spawn_area_effect_id));
        return e;
    }

    void projectile_roots(Mechanisms& m, int pid) const {
        if (pid < 0) return;
        const auto& p = t.projectiles.at(pid);
        roots(m, {p.on_starting_action_id, p.on_hit_target_action_id, p.on_target_reached_action_id,
                  p.action_on_deflector_id, p.custom_deflect_action_id});
    }
    void area_roots(Mechanisms& m, int aid) const {
        if (aid < 0) return;
        const auto& a = t.area_effects.at(aid);
        roots(m, {a.on_starting_action_id,a.on_life_time_end_action_id,a.on_hit_action_id,a.on_hit_self_action_id});
    }
    void unit_roots(Mechanisms& m, const UnitRow& u) const {
        roots(m,{u.on_starting_action_id,u.on_attack_action_id,u.on_attack_self_action_id,
                 u.on_starting_attack_action_id,u.on_start_charging_action_id,u.shield_lost_action_id,
                 u.on_damage_taken_action_id,u.on_hit_target_action_id,u.on_death_action_id,
                 u.on_killed_action_id,u.on_killed_done_action_id,u.on_appear_action_id,u.on_disappear_action_id});
        for (int i = 0; i < u.attack_sequence_entries.count; ++i) {
            const auto& s = t.attack_sequence_entries.at(u.attack_sequence_entries.offset+i);
            roots(m,{s.do_attack_action_id,s.custom_on_attack_action_id,s.additional_on_normal_attack_action_id,
                     s.additional_on_special_attack_action_id});
        }
    }

    Effect death(int uid, std::bitset<764> path = {}) {
        Effect e;
        if (uid < 0 || path.test(uid)) return e;
        path.set(uid);
        const auto& u = t.units.at(uid);
        if (u.death_damage_radius > 0 && u.death_damage > 0) {
            e.damage = e.building = scale(u.death_damage, u.rarity_id);
            e.radius = u.death_damage_radius;
            e.tower = DirectHit::crown_tower_damage(u.crown_tower_damage_percent, e.damage);
            e.air = e.ground = true;
        }
        e.add(area(u.death_area_effect_id));
        e.add(projectile(u.death_spawn_projectile_id));
        e.add(action(u.on_death_action_id, 0, u.rarity_id));
        auto spawn = [&](int child, int count) {
            if (child < 0 || count <= 0) return;
            e.death_count += count;
            // A zero-HP timed object is an explosive payload. Surviving offspring
            // (including forms) have their own conditional attacks/death, not this hit.
            if (t.units.at(child).hitpoints == 0) {
                Effect nested = death(child, path);
                nested.multiply(count);
                e.add(nested);
            }
        };
        spawn(u.death_spawn_character_unit_id, u.death_spawn_count);
        spawn(u.death_spawn_character2_unit_id, u.death_spawn_count2);
        return e;
    }

    // Direct stationary attack, including the sequence entry, shot count and
    // recursive projectile payload. Death, arrival and conditional summons stay separate.
    Effect attack(const UnitRow& u, const AttackSequenceEntryRow* s) {
        Effect shot;
        int pid = s ? s->projectile_id : u.projectile_id;
        if (s && s->do_attack_action_id >= 0) {
            shot = action(s->do_attack_action_id, 0, u.rarity_id);
        } else if (pid >= 0) {
            shot = projectile(pid);
            const int first = s && s->custom_first_projectile_id >= 0
                              ? s->custom_first_projectile_id : u.custom_first_projectile_id;
            shot.multiply(std::max(1, u.multiple_projectiles) - int(first >= 0));
            if (first >= 0) shot.add(projectile(first));
        } else {
            int base = s && s->damage != ATTACK_SEQ_ROW_DAMAGE ? s->damage : u.damage;
            shot.damage = shot.building = LevelScaling::damage(scaling, std::max(0,base),
                packed(u.rarity_id, u.king), &rarity(u.rarity_id), u.king, u.summoner_tower);
            shot.tower = DirectHit::crown_tower_damage(u.crown_tower_damage_percent,shot.damage);
        }
        shot.add(area(u.area_effect_on_hit_id));
        shot.add(action(s && s->custom_on_attack_action_id >= 0
                        ? s->custom_on_attack_action_id : u.on_attack_action_id, 0, u.rarity_id));
        if (s) shot.add(action(s->additional_on_normal_attack_action_id, 0, u.rarity_id));
        return shot;
    }

    Effect unit(int uid) {
        Effect e;
        if (uid < 0) return e;
        const auto& u = t.units.at(uid);
        e.unit_id = uid;
        e.level = level;
        e.deploy_ms = u.deploy_time_ms;
        e.period_ms = u.hit_speed_ms;
        e.special_range = u.special_range;
        e.special_min_range = u.special_min_range;
        e.hp = LevelScaling::hitpoints(scaling, u.hitpoints, packed(u.rarity_id, u.king),
                                      &rarity(u.rarity_id), u.king, u.summoner_tower);
        e.shield = scale(u.shield_hitpoints, u.rarity_id, ScalingMode::CARD_HITPOINTS);
        e.air = u.attacks_air || (u.reflected_attack_radius > 0 && u.reflected_attack_damage > 0);
        e.ground = u.attacks_ground;
        e.radius = u.area_damage_radius;
        e.proj_id = u.projectile_id;
        if (e.proj_id >= 0) {
            const auto& p = t.projectiles.at(e.proj_id);
            e.speed = p.speed;
            e.radius = std::max({e.radius, p.radius, p.projectile_radius});
        }
        const int n = std::max(1, u.attack_sequence_order.count);
        int64_t dmg = 0;
        double ms = 0;
        for (int i = 0; i < n; ++i) {
            const AttackSequenceEntryRow* step = n > 1
                ? &t.attack_sequence_entries.at(u.attack_sequence_entries.offset+t.ints_ptr(u.attack_sequence_order)[i])
                : nullptr;
            const Effect shot = attack(u, step);
            if (!e.damage && shot.damage) {
                e.damage = shot.damage;
                e.tower = shot.tower;
                e.building = shot.building;
            }
            e.air |= shot.air;
            e.ground |= shot.ground;
            e.ally |= shot.ally;
            e.radius = std::max(e.radius, shot.radius);
            if (step && step->projectile_id >= 0) {
                const auto& p = t.projectiles.at(step->projectile_id);
                e.radius = std::max({e.radius, p.radius, p.projectile_radius});
            }
            dmg += shot.damage;
            // Targeting advances by floor(multiplier/2) ms every 50 ms tick.
            const int increment = step ? step->hit_speed_multiplier/2 : 50;
            if (increment > 0 && u.hit_speed_ms > 0)
                ms += 50.0 * ((u.hit_speed_ms+increment-1)/increment);
        }
        if (ms > 0) e.dps = 1000.0*dmg/ms;
        auto end = death(uid);
        e.death_damage = end.damage;
        e.death_count = end.death_count;
        const auto appear = action(u.on_appear_action_id >= 0 ? u.on_appear_action_id
                                                            : u.on_starting_action_id, 0, u.rarity_id);
        if (appear.damage) {
            e.deploy_damage = appear.damage;
            e.deploy_radius = appear.radius;
            e.expanding = appear.expanding;
            const auto* source = t.find_action_field(u.on_appear_action_id >= 0 ? u.on_appear_action_id
                                                     : u.on_starting_action_id, "SpawnData");
            if (source && source->type == AFT_AOE_REF) e.aoe_id = source->val_a;
        }
        // Attached weapon systems may be independent ActionRows with their own filter.
        if (u.on_starting_action_id >= 0 && t.actions.at(u.on_starting_action_id).class_type == ACT_TARGET_INDICATOR_ATTACK) {
            const int p = field(u.on_starting_action_id, "Projectile");
            if (p >= 0) {
                const auto secondary = projectile(p);
                e.air |= secondary.air;
                e.radius = std::max(e.radius, secondary.radius);
            }
        }
        return e;
    }

    void write_unit(float* x, const UnitRow& u, const Effect& e) const {
        x[0] = 1; x[1] = u.building; x[2] = u.air || u.flying_height > 0;
        x[3] = u.king || u.summoner_tower; x[4] = u.champion;
        x[5] = sym(e.hp); x[6] = sym(e.shield); x[7] = sym(e.hp+e.shield);
        x[8] = sym(e.damage); x[9] = sym(e.dps); x[10] = sym(e.tower);
        x[11] = norm(u.hit_speed_ms,5000); x[12] = norm(u.load_time_ms,2000);
        x[13] = norm(u.deploy_time_ms,5000); x[14] = norm(u.speed,150);
        x[15] = norm(u.range,12000); x[16] = norm(u.sight_range,12000);
        x[17] = norm(u.collision_radius,2000); x[18] = norm(u.mass,20,1.5);
        x[19] = norm(footprint(u),4); x[20] = u.building && footprint(u)%2 == 0;
        x[21] = e.ground; x[22] = e.air; x[23] = u.target_only_buildings; x[24] = u.target_only_troops;
        x[25] = e.radius/5000.f; x[26] = e.radius > 0;
        x[27] = u.charge_range > 0; x[28] = u.dash_max_range > 0;
        x[29] = u.jump_enabled || u.jump_height > 0 || u.hovering;
        x[30] = sym(e.death_damage); x[31] = e.death_count/6.f; x[32] = u.spawn_number/6.f;
        x[33] = u.mana_collect_amount/2.f; x[34] = u.mana_on_death_for_opponent/200.f;
        x[35] = u.kamikaze || u.kamikaze_time_ms > 0;
        x[36] = u.hides_when_not_attacking || u.hide_time_ms > 0;
        x[37] = norm(u.attack_push_back,2000); x[38] = u.multiple_targets/5.f;
        x[39] = u.buff_on_damage_id >= 0;
        x[40] = u.area_effect_on_hit_id >= 0 || u.death_area_effect_id >= 0;
        x[41] = u.life_time_ms/60000.f; x[42] = e.speed/1200.f; x[43] = u.ability_id >= 0;
        x[44] = sym(scale(u.damage_special,u.rarity_id)); x[45] = sym(scale(u.dash_damage,u.rarity_id));
        x[46] = norm(u.minimum_range,12000);
        Mechanisms m;
        unit_roots(m,u);
        project(x,m);
    }
    void write_projectile(float* x, int i, const Effect& e) const {
        const auto& p = t.projectiles.at(i);
        x[4] = 1;
        // Raw projectile amount for the entity row, even when the spell gains
        // another payload on contact. A live reflected instance is resolved by pack.
        const int key = packed(p.rarity_id, p.damage_mode == SCALING_KING_DAMAGE);
        x[8] = sym(ProjectileAmounts::damage(scaling,p,key));
        x[10] = sym(ProjectileAmounts::tower_damage(scaling,p,key));
        x[14] = norm(p.speed,1200); x[15] = norm(p.projectile_range,12000);
        x[21] = p.aoe_to_ground; x[22] = p.aoe_to_air;
        x[25] = std::max(p.radius,p.projectile_radius)/5000.f; x[26] = p.radius > 0;
        // SEC20 +76 counts spawned characters. +120 counts child projectiles.
        x[31] = p.spawn_character_count/6.f; x[37] = norm(p.pushback,2000);
        x[38] = p.chained_hit_count/5.f; x[39] = p.target_buff_id >= 0;
        x[40] = p.spawn_area_effect_id >= 0; x[42] = p.homing; x[43] = p.drag_back_speed > 0;
        Mechanisms m;
        projectile_roots(m,e.proj_id);
        project(x,m);
    }
    void write_area(float* x, int i, const Effect& e) const {
        const auto& a = t.area_effects.at(i);
        x[3] = 1; x[8] = sym(e.damage); x[10] = sym(e.tower); x[11] = norm(a.hit_speed_ms,2000);
        x[21] = e.ground; x[22] = e.air; x[25] = std::max(a.radius,a.max_radius)/5000.f;
        x[26] = 1; x[31] = a.spawn_max_count/16.f; x[37] = norm(a.pushback,2000);
        x[39] = a.buff_id >= 0; x[40] = a.deflects_projectiles; x[41] = a.life_duration_ms/15000.f;
        x[42] = a.cloning; x[43] = a.only_own_troops;
        Mechanisms m;
        area_roots(m,i);
        project(x,m);
    }

    void write_ability(float* x, const AbilityRow& ab) const {
        x[0] = ab.mana_cost/10.f; x[28] = 1;
        x[32] = ab.cooldown_ms/25000.f; x[33] = ab.cast_time_ms/3000.f;
        x[34] = ab.ability_state_duration_ms/8000.f; x[35] = ab.dash_range/10000.f;
        x[36] = ab.switch_lanes; x[37] = ab.resurrect_enemies || ab.resurrect_own_troops;
        x[38] = ab.spawn_limit/16.f; x[39] = ab.buff_id >= 0; x[40] = ab.area_effect_id >= 0;
        x[41] = norm(ab.max_charges,4);
        Mechanisms m;
        roots(m,{ab.on_activation_action_id,ab.spawn_count_reset_action_id});
        project(x,m);
    }

    void write_tower(Tables& dst, int slot, int support) const {
        const auto& s = t.support_cards.at(support);
        const auto& g = t.spawn_groups.at(s.spawn_group_id);
        int uid = -1;
        for (int j = 0; j < g.objects.count; ++j) {
            const int id = t.spawn_group_objects.at(g.objects.offset+j).unit_id;
            if (id >= 0 && t.units.at(id).summoner_tower && !t.units.at(id).king) {
                uid = id;
                break;
            }
        }
        if (uid < 0) throw std::logic_error("V4 support spawn group missing tower");
        const auto& u = t.units.at(uid);
        const auto& e = dst.unit[uid];
        auto* x = dst.stat[225+slot];
        x[2] = 1;
        x[5] = sym(e.hp); x[6] = sym(e.damage); x[7] = sym(e.dps);
        x[8] = norm(u.hit_speed_ms,5000); x[9] = norm(u.range,12000);
        x[11] = e.air; x[14] = e.radius > 0; x[17] = e.radius/5000.f;
        x[20] = u.sight_range/12000.f; x[21] = u.collision_radius/2000.f; x[22] = e.speed/1200.f;
        x[31] = slot/3.f;
        std::copy_n(dst.stat[257+uid]+27,14,x+32);
        x[46] = norm(u.minimum_range,12000);
        Mechanisms m;
        roots(m,{s.summoner_action_id});
        unit_roots(m,u);
        projectile_roots(m,u.projectile_id);
        project(x,m);
    }

    void rolling(Effect& e, const ProjectileRow& parent) const {
        e.roll_id = parent.spawn_projectile_id;
        const auto& child = t.projectiles.at(e.roll_id);
        e.roll_len = child.projectile_range;
        e.roll_hw = std::max(child.projectile_radius, child.radius);
        e.roll_speed = child.speed;
        // A zero-range child can start a capture action followed by explicit motion.
        int a = child.on_starting_action_id;
        for (size_t n = 0; a >= 0 && n < t.actions.size(); ++n) {
            const auto& cmd = t.actions.at(a);
            if (cmd.class_type == ACT_ROLLING_PROJECTILE) {
                e.roll_len = std::abs(field(a,"DistanceY",e.roll_len));
                e.roll_hw = field(a,"Radius",e.roll_hw);
                e.roll_speed = field(a,"Speed",e.roll_speed);
                break;
            }
            a = cmd.next_action_id;
        }
    }

    void card(Tables& dst, int tcid, int di, int si, int cost, bool variant, int evo_cycles) {
        const auto& c = t.cards.at(tcid);
        auto& e = dst.info[di];
        const auto& deploy = compiled.deploy_cards.at(tcid);
        const auto* pu = deploy.placement_unit();
        int main = pu ? pu->unit_id : c.unit_id;
        auto deployed = [&](int id) {
            if (id < 0) return -1;
            int next = t.units.at(id).spawn_pathfind_morph_unit_id;
            return next >= 0 && t.units.at(next).building ? next : id;
        };
        main = deployed(main);
        if (main >= 0 && t.units.at(main).hitpoints >= 500000) main = -1;
        const bool bottle = !c.is_spell && c.table_kind == CARD_TABLE_OTHER && c.can_deploy_on_enemy_side
                            && main >= 0 && t.units.at(main).death_area_effect_id >= 0;
        const bool spell = c.is_spell || bottle;
        const int aid = bottle ? t.units.at(main).death_area_effect_id : c.area_effect_id;
        Mechanisms m;
        roots(m,{c.on_execute_action_id});
        int direct = 0;
        bool ability = c.champion_unit_id >= 0 || c.linked_champion_unit_id >= 0;
        if (!spell) {
            // Each listed record is a distinct body, irrespective of position or delay.
            auto add_body = [&](int id, int copies) {
                id = deployed(id);
                if (id < 0 || copies < 1) return;
                const auto& u = t.units.at(id);
                if (u.hitpoints >= 500000) return;
                if (main < 0) main = id;
                const auto b = level == 11 ? dst.unit[id] : unit(id);
                unit_roots(m,u);
                projectile_roots(m,u.projectile_id);
                area_roots(m,u.death_area_effect_id);
                e.unit_count += copies;
                e.hp += b.hp*copies;
                e.shield += b.shield*copies;
                direct += copies * (b.damage > 0 ? b.damage : b.death_damage);
                e.damage += copies*b.damage;
                e.building += copies*b.building;
                e.tower += copies*b.tower;
                e.dps += copies*b.dps;
                e.radius = std::max(e.radius,b.radius);
                e.air |= b.air;
                e.ground |= b.ground;
                e.ally |= b.ally;
                ability |= u.champion || u.ability_id >= 0;
                if (u.spawn_attach) {
                    for (auto attached : {u.spawn_character_unit_id,u.spawn_character2_unit_id,u.spawn_character3_unit_id}) {
                        if (attached < 0) continue;
                        const auto& a = dst.unit[attached];
                        e.air |= a.air;
                        e.ground |= a.ground;
                        unit_roots(m,t.units.at(attached));
                    }
                }
            };
            add_body(c.unit_id, c.primary_count());
            add_body(c.secondary_unit_id, c.secondary_total());
            for (int i = 0; i < c.listed_units.count; ++i)
                add_body(t.card_listed_units.at(c.listed_units.offset+i).unit_id, 1);
        }

        // Resolve the cast separately from ordinary attacks. Spell placement rows
        // are search constraints, never a guaranteed attack by a spawned troop.
        Effect cast;
        if (c.projectile_id >= 0) {
            cast = projectile(c.projectile_id);
            const auto& p = t.projectiles.at(c.projectile_id);
            projectile_roots(m,c.projectile_id);
            if (p.spawn_projectile_id >= 0) {
                projectile_roots(m,p.spawn_projectile_id);
                if (spell) rolling(cast,p);
            }
            if (c.projectile_waves > 0) {
                cast.waves = c.projectile_waves;
                cast.period_ms = c.projectile_wave_interval_ms;
                cast.multiply(cast.waves);
            }
        }
        if (aid >= 0) {
            auto a = area(aid);
            area_roots(m,aid);
            if (c.projectile_id < 0) cast = a;
            else cast.add(a);
        }
        cast.radius = std::max(cast.radius, c.radius);
        if (spell) {
            e = cast;
            e.deploy_ms = bottle ? t.units.at(main).deploy_time_ms : c.summon_deploy_delay_ms;
            e.first_ms += e.deploy_ms;
            direct = e.damage;
            main = -1;
        } else if (main >= 0) {
            const auto& u = t.units.at(main);
            const auto b = level == 11 ? dst.unit[main] : unit(main);
            e.deploy_ms = u.deploy_time_ms;
            e.period_ms = u.hit_speed_ms;
            e.speed = b.speed;
            e.special_range = u.special_range;
            e.special_min_range = u.special_min_range;
            e.deploy_damage = cast.damage + b.deploy_damage;
            e.deploy_radius = std::max(cast.radius, b.deploy_radius);
            e.expanding = b.expanding;
            e.aoe_id = b.aoe_id;
            if (!direct) direct = e.deploy_damage;
        }
        e.card_id = tcid;
        e.unit_id = main;
        e.level = level;
        e.proj_id = c.projectile_id;
        if (aid >= 0) e.aoe_id = aid;
        const UnitRow* u = main < 0 ? nullptr : &t.units.at(main);
        const bool bldg = u && u->building;
        const bool air = u && (u->air || u->flying_height > 0);
        const bool bldg_only = u && u->target_only_buildings;
        auto* d = dst.desc[di];
        if (!c.is_mirror && (spell || u)) {
            d[0] = spell; d[1] = bldg; d[2] = air; d[3] = e.air; d[4] = bldg_only;
            d[5] = (e.deploy_radius > 0 ? e.deploy_radius : e.radius)/1000.f;
            if (spell) {
                d[6] = e.damage/1000.f; d[7] = e.tower/1000.f; d[8] = e.building/1000.f;
                d[9] = e.speed/1000.f;
                d[11] = e.roll_id >= 0; d[12] = e.roll_len/1000.f; d[13] = e.roll_hw/1000.f;
                d[14] = e.top3; d[15] = e.laser_action >= 0;
                // Nominal radial multiplier at unit speed. Per-target motion uses
                // the raw buff, hit clock, movement state, speed and mass.
                d[16] = e.pull_percent/100.f;
                d[18] = e.summon;
            }
            d[10] = (spell ? e.first_ms : e.deploy_ms)/50.f;
            d[17] = e.ally;
            if (u) {
                d[19] = u->range/1000.f;
                d[20] = u->minimum_range/1000.f;
                d[21] = u->sight_range/1000.f;
            }
            d[22] = e.deploy_damage/1000.f;
            d[23] = c.can_deploy_on_enemy_side;
        }

        if (si < 0) return;
        auto* x = dst.stat[si];
        x[0] = cost/10.f;
        x[1] = !spell && !bldg && !c.is_mirror;
        x[2] = bldg; x[3] = spell; x[4] = !spell && is_even_footprint_building(deploy);
        x[5] = sym(e.hp+e.shield); x[6] = sym(direct); x[7] = sym(e.dps);
        if (u) {
            x[8] = norm(u->hit_speed_ms,5000); x[9] = norm(u->range,12000);
            x[10] = norm(u->speed,150); x[20] = norm(u->sight_range,12000);
            x[21] = norm(u->collision_radius,2000);
            std::copy_n(dst.stat[257+main]+27,14,x+32);
            x[46] = norm(u->minimum_range,12000);
        }
        x[11] = e.air; x[12] = bldg_only; x[13] = air;
        const int rad = std::max(e.radius,e.deploy_radius);
        x[14] = rad > 0;
        x[15] = norm(spell ? e.first_ms : e.deploy_ms,5000);
        x[16] = float(std::log1p(double(e.unit_count))/3);
        x[17] = norm(rad,5000); x[18] = sym(spell ? e.tower : 0);
        x[19] = c.can_deploy_on_enemy_side;
        x[22] = norm(c.projectile_id >= 0 ? cast.speed : e.speed,1200);
        x[23] = e.roll_id >= 0;
        x[24] = aid >= 0 && t.area_effects.at(aid).life_duration_ms >= 1000;
        x[25] = c.form == CARD_FORM_EVO; x[26] = c.form == CARD_FORM_HERO;
        x[27] = norm(evo_cycles,2,1.5); x[28] = ability; x[29] = c.is_mirror;
        x[30] = c.is_spell_variant || variant; x[31] = c.rarity_id/5.f;
        project(x,m);
    }
};

inline bool validate(const CrSimV2Tables& ctx, const char* bin_path) {
    const auto& t = ctx.tables;
    if (t.version() != "17.456.261210" || t.units.size() != 764 ||
        t.projectiles.size() != 384 || t.area_effects.size() != 299) return false;
    auto expect = [](std::string_view key) { return std::string_view(wire_schema).substr(
        std::string_view(wire_schema).find(key)+key.size()).data(); };
    std::array<int32_t, 256+35+4> vocab{};
    auto dest = std::copy(ctx.v2_card_to_table_card.begin(), ctx.v2_card_to_table_card.end(), vocab.begin());
    dest = std::copy(ctx.v2_ability_to_table.begin(), ctx.v2_ability_to_table.end(), dest);
    std::copy(ctx.v2_tower_to_support.begin(), ctx.v2_tower_to_support.end(), dest);
    if (!matches_hash(vocab.data(), sizeof(vocab), expect("vocab=")) ||
        !matches_hash(projection, sizeof(projection), expect("projection="))) return false;
    std::ifstream stream(bin_path, std::ios::binary|std::ios::ate);
    if (!stream) return false;
    const auto bytes = stream.tellg();
    if (bytes <= 0) return false;
    std::vector<char> raw(static_cast<size_t>(bytes));
    stream.seekg(0);
    if (!stream.read(raw.data(),bytes)) return false;
    return matches_hash(raw.data(),raw.size(),expect("crtb="));
}
} // namespace detail

// The common L11/L12 cases are table reads. A live support-level increase
// can exceed these levels, in which case run the same integer graph again.
inline int unit_damage(const CrSimV2Tables& ctx, int uid, int level) {
    if (!ctx.phys || uid < 0 || uid >= 764 || level < 1) return 0;
    if (level == 11) return ctx.phys->unit[uid].damage;
    if (level == 12) return ctx.phys->damage_l12[uid];
    return detail::Resolver(ctx, level).unit(uid).damage;
}

inline std::shared_ptr<const Tables> build(const CrSimV2Tables& ctx, const char* bin_path) {
    if (!detail::validate(ctx,bin_path)) return {};
    auto dst = std::make_shared<Tables>();
    dst->deployment = &deployment_map(ctx);
    const auto& t = ctx.tables;
    detail::Resolver base(ctx, 11);
    detail::Resolver next_level(ctx, 12);
    for (int i = 0; i < 764; ++i) {
        dst->unit[i] = base.unit(i);
        dst->damage_l12[i] = next_level.unit(i).damage;
    }
    for (int i = 0; i < 764; ++i) {
        const auto& u = t.units[i];
        // The rider can target independently of a building-only mount. Widen
        // the threat feature, leaving the engine's own targeting filter intact.
        if (u.spawn_attach) {
            for (int id : {u.spawn_character_unit_id,u.spawn_character2_unit_id,u.spawn_character3_unit_id}) {
                if (id < 0) continue;
                dst->unit[i].air |= dst->unit[id].air;
                dst->unit[i].ground |= dst->unit[id].ground;
            }
        }
        base.write_unit(dst->stat[257+i], u, dst->unit[i]);
    }
    for (int i = 0; i < 384; ++i) {
        dst->proj[i] = base.projectile(i);
        base.write_projectile(dst->stat[1021+i],i,dst->proj[i]);
    }
    for (int i = 0; i < 299; ++i) {
        dst->aoe[i] = base.area(i);
        base.write_area(dst->stat[1405+i],i,dst->aoe[i]);
    }
    for (int i = 0; i < 35; ++i)
        base.write_ability(dst->stat[190+i],t.abilities.at(ctx.v2_ability_to_table[i]));
    for (int i = 0; i < 4; ++i)
        base.write_tower(*dst,i,ctx.v2_tower_to_support[i]);
    detail::Resolver mirror(ctx, 11+t.global_config.mirror_level_offset);
    detail::Resolver mirror_evo(ctx, 11+t.global_config.mirror_evo_level_offset);
    auto fill = [&](int tcid, int di, int si, int cost, bool option, int cycles) {
        base.card(*dst,tcid,di,si,cost,option,cycles);
        auto& repeated = t.cards.at(tcid).form == CARD_FORM_EVO ? mirror_evo : mirror;
        repeated.card(*dst,tcid,258+di,-1,cost,option,cycles);
    };
    for (int i = 1; i <= 189; ++i) {
        const int tcid = ctx.v2_card_to_table_card[i];
        const auto& c = t.cards.at(tcid);
        fill(tcid,i,i,c.mana_cost,false,ctx.v2_card_evo_cycles[i]);
    }
    const auto& options = t.cards.at(ctx.v2_card_to_table_card[124]).variant_options;
    if (options.count != 2) throw std::logic_error("V4 requires two variant branches");
    const auto& a = t.variant_options.at(options.offset);
    const auto& b = t.variant_options.at(options.offset+1);
    const auto& low = a.cost < b.cost ? a : b;
    const auto& high = a.cost < b.cost ? b : a;
    fill(low.spell_card_id,256,229,low.cost,true,0);
    fill(high.spell_card_id,257,230,high.cost,true,0);
    return dst;
}
} // namespace physics_v4
