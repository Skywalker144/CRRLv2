// Integer spell tower-damage resolver. Same traversal as schema_v2's CRTB
// resolver. No guesses based on unit attacks (e.g. Goblin Barrel). The model
// receives the isolated-target estimate; dynamic targeting is handled by Ghost.
struct SpellEstimate {
    int damage = 0, radius = 0;
};

struct SpellResolver {
    const GameTables& t;
    int level;
    int seen_areas[32]{}, seen_actions[96]{};
    int na = 0, nx = 0;

    int scale(int raw, int rarity) const noexcept {
        if (raw <= 0) return 0;
        if (rarity < 0 || size_t(rarity) >= t.rarities.size()) return raw;
        int step = t.rarities[rarity].tournament_level_index + level - 11;
        return raw * t.rarity_multiplier(rarity, step - 1) / 100;
    }

    static int crown(int scaled, int pct) noexcept {
        if (pct == 0) return scaled;
        if (pct < 0) return std::max(0, scaled - scaled * (-pct) / 100);
        return scaled * pct / 100;
    }

    int damage_type(int id, int rarity) const noexcept {
        if (id < 0 || size_t(id) >= t.damage_types.size()) return 0;
        const auto& d = t.damage_types[id];
        return d.enable_level_scaling ? scale(d.amount(true), rarity) : std::max(0, d.amount(true));
    }

    int projectile(int id) const noexcept {
        if (id < 0 || size_t(id) >= t.projectiles.size()) return 0;
        const auto& p = t.projectiles[id];
        return crown(scale(p.damage, p.rarity_id), p.crown_tower_damage_percent);
    }

    int buff(int id, int ms) const noexcept {
        if (id < 0 || size_t(id) >= t.buffs.size()) return 0;
        const auto& b = t.buffs[id];
        if (b.no_effect_to_crown_towers) return 0;
        if (b.damage_type_id >= 0) {
            const int hits = b.hit_frequency > 0 ? std::max(1, ms / b.hit_frequency) : 1;
            return hits * damage_type(b.damage_type_id, b.rarity_id);
        }
        return crown(scale(b.damage_per_second, b.rarity_id), b.crown_tower_damage_percent)
            * std::max(1000, ms) / 1000;
    }

    int action(int id, int ms, int rarity, int depth) noexcept {
        if (id < 0 || size_t(id) >= t.actions.size() || depth > 12 || nx >= 96) return 0;
        for (int i = 0; i < nx; ++i) if (seen_actions[i] == id) return 0;
        seen_actions[nx++] = id;
        const auto& a = t.actions[id];
        auto field = [&](const char* name, int fallback) {
            const auto* f = t.find_action_field(id, name);
            return f ? f->val_a : fallback;
        };
        int result = 0;
        if (a.class_type == ACT_LASER_BALL) {
            const auto* f = t.find_action_field(id, "OnDetectedUnitActionList");
            if (!f || f->val_b <= 0 || f->val_a < 0 || size_t(f->val_a) >= t.id_pool.size()) return 0;
            int count = std::max(1, (ms - field("FirstHitDelay", 0)) / std::max(1, field("HitFrequency", 1000)));
            return count * action(t.id_pool[f->val_a], 0, rarity, depth + 1);
        }
        if (a.class_type == ACT_SPAWN) {
            if (const auto* f = t.find_action_field(id, "SpawnData")) {
                if (f->type == AFT_AOE_REF) result += area(f->val_a, depth + 1);
                if (f->type == AFT_BUFF_REF) result += buff(f->val_a, std::max(ms, field("SpawnTime", ms)));
                if (f->type == AFT_PROJ_REF) result += projectile(f->val_a);
            }
        }
        for (int i = 0; i < a.fields.count; ++i) {
            const auto& f = t.action_fields[a.fields.offset + i];
            if (f.type == AFT_DAMAGE_TYPE) result += damage_type(f.val_a, rarity);
        }
        for (int i = 0; i < a.sub_actions.count; ++i) {
            int part = action(t.id_pool[a.sub_actions.offset + i], ms, rarity, depth + 1);
            result += part;
            if (a.class_type == ACT_SELECT && part) break;
        }
        return result + action(a.next_action_id, ms, rarity, depth + 1);
    }

    int area(int id, int depth = 0, int remaining = -1) noexcept {
        if (id < 0 || size_t(id) >= t.area_effects.size() || depth > 12 || na >= 32) return 0;
        for (int i = 0; i < na; ++i) if (seen_areas[i] == id) return 0;
        seen_areas[na++] = id;
        const auto& a = t.area_effects[id];
        const int ms = remaining < 0 ? a.life_duration_ms : remaining;
        const int hits = a.hit_speed_ms > 0 ? std::max(1, ms / a.hit_speed_ms) : 1;
        int result = hits * crown(scale(a.damage, a.rarity_id), a.crown_tower_damage_percent);
        result += damage_type(a.typed_damage_id >= 0 ? a.typed_damage_id : a.damage_type_id, a.rarity_id);
        result += projectile(a.projectile_id);
        result += buff(a.buff_id, ms > 0 ? ms : a.buff_time_ms);
        if (remaining < 0) {
            result += area(a.spawn_area_effect_id, depth + 1);
            result += action(a.on_starting_action_id, ms, a.rarity_id, depth + 1);
            result += action(a.on_hit_action_id, ms, a.rarity_id, depth + 1);
        }
        return result;
    }

    SpellEstimate operator()(const CardRow& card) noexcept {
        SpellEstimate out{};
        int aid = card.area_effect_id;
        if (!card.is_spell) {
            if (card.table_kind != CARD_TABLE_OTHER || !card.can_deploy_on_enemy_side || card.unit_id < 0)
                return out;
            aid = t.units[card.unit_id].death_area_effect_id;
            if (aid < 0) return out;
        }
        out.radius = card.radius;
        if (card.projectile_id >= 0) {
            const auto& p = t.projectiles[card.projectile_id];
            out.damage = projectile(p.damage > 0 ? card.projectile_id : p.spawn_projectile_id)
                * std::max(1, card.projectile_waves);
            out.radius = std::max(out.radius, std::max(p.radius, p.projectile_radius));
        }
        if (aid >= 0) {
            const auto& a = t.area_effects[aid];
            out.damage = std::max(out.damage, area(aid));
            out.radius = std::max(out.radius, std::max(a.radius, a.max_radius));
        }
        return out;
    }
};
