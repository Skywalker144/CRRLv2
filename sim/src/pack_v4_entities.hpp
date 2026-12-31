// Part of pack42::Writer. Selection is over public groups, never a prefix
    // of the engine array. Entity IDs include the kind. Store every member of
    // a retained group for both target resolution and later ghost snapshots.
    struct Group {
        int ref, first, count, priority, side, row;
        int target, minimum, maximum;
        int64_t total_x, total_y, health;
        const SourceV4* src;
        bool mixed;
    };
    struct GroupSet {
        Group groups[MAX_ENTITIES + 6];
        int next[MAX_ENTITIES];
        int order[MAX_ENTITIES + 6];
        unsigned char selected[256]{};
        int slots[256]{};
        int size = 6;

        void register_target(int id, int slot) noexcept {
            uint8_t key = uint8_t(id);
            while (selected[key]) ++key;
            selected[key] = uint8_t(slot+1);
            slots[key] = id;
        }
        int target_plus1(int id) const noexcept {
            for (uint8_t key = uint8_t(id); selected[key]; ++key)
                if (slots[key] == id) return selected[key];
            return 0;
        }
    };

    static int average(int64_t x, int count) noexcept {
        // Integer nearest, ties to even. Works for negative off-board points
        // and commutes with reflection about the integer center line.
        const int64_t a = std::abs(x);
        const int64_t q = a / count;
        const int64_t r2 = 2 * (a % count);
        const int64_t rounded = q + int(r2 > count || (r2 == count && (q & 1)));
        return int(x < 0 ? -rounded : rounded);
    }
    Position center(const Group& g) const noexcept {
        return position(average(g.total_x, g.count), average(g.total_y, g.count));
    }
    struct Motion {
        int x, y, speed;
        bool rolling;
    };
    Motion motion(int slot) const noexcept {
        const auto& ps = st.projectiles[slot];
        const auto& p = ps.state;
        const auto& r = tbl.projectiles[p.row_index];
        Motion m{p.aim_x, p.aim_y, p.speed_override > 0 ? p.speed_override :
                 (p.hooked ? r.drag_back_speed : r.speed), ProjectileDeflection::rolling_body(r)};
        const int holder = ps.action_holder_idx;
        if (holder >= 0 && st.action_holder_used[holder] &&
            rolling_motion_v4(st.action_holders[holder], st.action_storage, tbl, m.x, m.y, m.speed))
            m.rolling = true;
        return m;
    }
    static int remaining(const ProjectileState& p, const ProjectileRow& r, Motion m) noexcept {
        const int delay = (std::max(0, p.delay_ms) + TICK_MS - 1) / TICK_MS;
        if (r.pingpong_visual_time_ms > 0 && !p.deflections) {
            const int ms = std::max(0, r.pingpong_visual_time_ms - p.pingpong_time_ms);
            return delay + 1 + (ms + TICK_MS - 1) / TICK_MS;
        }
        int distance = fixed::guarded_distance(p.x - m.x, p.y - m.y);
        if (r.consider_z_distance) distance += std::abs(p.z - p.aim_z);
        const int speed = m.speed;
        return delay + (speed > 0 ? std::max(1, (distance + speed - 1) / speed) : 1);
    }

    bool same_wave(const Group& g, const Group& candidate) const noexcept {
        if (g.priority != 3 || g.side != candidate.side || g.row != candidate.row ||
            g.minimum / 2 != candidate.minimum / 2) return false;
        const auto& a = st.projectiles[st.holder.live[g.ref].slot].state;
        const auto& b = st.projectiles[st.holder.live[candidate.ref].slot].state;
        // A chain is the simulator's shared hit list (one per Arrows wave).
        // Distinct chains must not merge, even if their impact ETAs coincide.
        if (a.chain_pool_idx >= 0 || b.chain_pool_idx >= 0)
            return a.chain_pool_idx == b.chain_pool_idx &&
                   st.proj_chains[a.chain_pool_idx].active && a.cast_id == b.cast_id;
        if (!g.src || !candidate.src || g.src->deploy != candidate.src->deploy ||
            g.src->wave != candidate.src->wave) return false;
        if (a.group_pool_idx >= 0 || b.group_pool_idx >= 0)
            return a.group_pool_idx == b.group_pool_idx;
        // A unit's deploy index alone does not identify its subsequent shots.
        if (a.deploy_index < 0 || a.deploy_index != b.deploy_index) return false;
        if (a.target_id || b.target_id) return a.target_id == b.target_id;
        return g.src->x == candidate.src->x && g.src->y == candidate.src->y;
    }

    void select(GroupSet& set) {
        const TowerSlots towers(seat.tw);
        for (int i = 0; i < 6; ++i) {
            set.order[i] = i;
            set.groups[i] = {};
        }
        for (int i = 0; i < st.holder.live_count; ++i) {
            const auto& er = st.holder.live[i];
            Group g{};
            g.first = g.ref = i;
            g.count = 1;
            g.src = seat.strict ? nullptr : seat.env.history.find(er.id);
            set.next[i] = -1;
            if (er.kind == KIND_CHARACTER) {
                const auto& c = st.characters[er.slot];
                if (!c.alive || (seat.strict && (c.side & 1) == opp &&
                                 c.state == GridEntityState::WAITING_TO_DEPLOY)) continue;
                const auto& u = tbl.units[c.unit_id];
                g.side = c.side & 1;
                g.total_x = c.x;
                g.total_y = c.y;
                if (!seat.strict) g.target = c.reference_id;
                g.row = c.unit_id;
                g.health = c.has_hit_points ? int64_t(std::max(0, c.hp.hit_points)) + std::max(0, c.hp.shield) : 0;
                if (c.is_tower) {
                    if (!c.has_hit_points || c.hp.hit_points <= 0) continue;
                    for (int world = 0; world < 6; ++world) {
                        if (towers.slot[world] == er.slot)
                            set.groups[world_tower_to_self_idx(self, world)] = g;
                    }
                    continue;
                }
                // Siege buildings outrange the ordinary princess-tower reach.
                g.priority = c.building && u.range > 7500 ? 1 : 2;
                const int side = g.side ^ self;
                hp[side] += int(g.health);
                collectors[side] += u.mana_collect_amount > 0;
                troops[side] += !c.building;
            } else if (er.kind == KIND_AREA_EFFECT) {
                const auto& a = st.areas[er.slot].state;
                if (a.is_removable()) continue;
                g.side = a.side & 1;
                g.total_x = a.x;
                g.total_y = a.y;
                g.row = a.row_index;
                g.priority = 0;
            } else if (er.kind == KIND_PROJECTILE) {
                const auto& p = st.projectiles[er.slot].state;
                if (p.is_removable()) continue;
                g.side = p.side & 1;
                g.total_x = p.x;
                g.total_y = p.y;
                if (!seat.strict) g.target = p.target_id;
                g.row = p.row_index;
                g.priority = 3;
                // Independent visible points. Even the partition into waves
                // would disclose the aim, ETA, target or cast history.
                if (seat.strict) {
                    set.groups[set.size] = g;
                    set.order[set.size] = set.size;
                    ++set.size;
                    continue;
                }
                g.minimum = g.maximum = remaining(p, tbl.projectiles[g.row], motion(er.slot));
                bool merged = false;
                for (int j = 6; j < set.size; ++j) {
                    auto& other = set.groups[j];
                    if (!same_wave(other, g)) continue;
                    set.next[i] = other.first;
                    other.first = i;
                    ++other.count;
                    other.total_x += g.total_x;
                    other.total_y += g.total_y;
                    other.mixed |= other.target != g.target;
                    if (other.target == INVALID_ENTITY_ID) other.target = g.target;
                    const int a = g.src ? g.src->ordinal : g.ref;
                    const int b = other.src ? other.src->ordinal : other.ref;
                    if (g.minimum < other.minimum || (g.minimum == other.minimum && a < b)) {
                        other.ref = i;
                        other.src = g.src;
                    }
                    other.minimum = std::min(other.minimum, g.minimum);
                    other.maximum = std::max(other.maximum, g.maximum);
                    merged = true;
                    break;
                }
                if (merged) continue;
            } else continue;
            set.groups[set.size] = g;
            set.order[set.size] = set.size;
            ++set.size;
        }
        if (seat.strict) {
            // Only visible fields can break ties, including at the 42-row cut.
            // Equal keys and equal tokens are interchangeable. No source,
            // deploy ordinal, entity ID or holder index enters this order.
            auto visible = [&](const Group& g) {
                const auto p = center(g);
                return std::array<int,6>{g.priority, p.y, std::abs(p.x-9000),
                                         g.row, g.side ^ self, p.x};
            };
            std::sort(set.order + 6, set.order + set.size, [&](int a, int b) {
                const auto& x = set.groups[a];
                const auto& y = set.groups[b];
                if (visible(x) != visible(y)) return visible(x) < visible(y);
                return human_features(x, 6) < human_features(y, 6);
            });
            return;
        }
        auto key = [&](int index) {
            const auto& g = set.groups[index];
            const auto p = center(g);
            return std::array<int64_t,9>{g.priority, -g.health, p.y, std::abs(p.x - 9000),
                g.row, g.side ^ self, g.src ? g.src->deploy : -1,
                g.src ? g.src->ordinal : g.ref, g.ref};
        };
        std::sort(set.order + 6, set.order + set.size, [&](int a, int b) { return key(a) < key(b); });
        for (int j = 0; j < set.size; ++j) {
            const auto& g = set.groups[set.order[j]];
            if (!g.count) continue;
            if (j >= 48) {
                const int kind = g.priority == 3 ? 1 : (g.priority == 0 ? 2 : 0);
                overflow[(g.side ^ self) * 3 + kind] += g.count;
                seat.overflow += g.count;
            } else {
                for (int i = g.first; i >= 0; i = set.next[i])
                    set.register_target(st.holder.live[i].id, j);
            }
        }
    }

    void project(const GroupSet& set, const Group& g, Features& f, int slot) noexcept {
        const auto& er = st.holder.live[g.ref];
        const bool unit = er.kind == KIND_CHARACTER;
        if (!ghost) {
            for (int i = 0; i < 2; ++i) {
                const int col = 38 + 5*i;
                w[240+48*i+slot] = w[192+slot];
                if (w[192+slot] == INVALID_XY) continue;
                f[col] = f[1];
                f[col+1] = f[2];
                f[col+2] = f[5];
                f[col+3] = 1;
                f[col+4] = unit ? f[24] : 0.f;
            }
            f[48] = 1;
            f[49] = f[5];
            return;
        }
        const WorldGhostSnapshot* snapshots[] = {&ghost->snap20, &ghost->snap60, &ghost->snap120};
        for (int i = 0; i < 3; ++i) {
            int64_t x = 0, y = 0;
            int n = 0;
            float life = 0, tower = 0;
            for (int k = g.first; k >= 0; k = set.next[k]) {
                const auto* sample = snapshots[i]->find(st.holder.live[k].id, er.kind);
                if (!sample) continue;
                x += sample->x;
                y += sample->y;
                ++n;
                if (unit) {
                    life = sample->hp_frac;
                    tower = sample->targeting_tower;
                }
            }
            Position p = n ? position(average(x,n), average(y,n)) : Position{};
            if (i < 2) {
                const int col = 38+5*i;
                w[240+48*i+slot] = p.word();
                if (!p.ok()) continue;
                p.write(f, col);
                f[col+2] = life;
                f[col+3] = 1;
                f[col+4] = tower;
            } else if (p.ok()) {
                f[48] = 1;
                f[49] = life;
            }
        }
    }

    float meter(const CharacterSlot& c, bool king) const noexcept {
        if (king) return -1.f;
        const int side = c.side & 1;
        const int type = tower_id(side);
        const bool chef = type == 228;
        if (type != 227 && !chef) return -1.f;
        // ChefCooking is owned by the king and the two princess towers
        // contribute to that one public bar. BurstAttack is per tower.
        if (chef && st.king_slot[side] < 0) return -1.f;
        const auto& owner = chef ? st.characters[st.king_slot[side]] : c;
        const int holder = owner.action_holder_idx;
        if (holder < 0 || !st.action_holder_used[holder]) return -1.f;
        const auto& h = st.action_holders[holder];
        return h.owner_entity_id == owner.id ? tower_meter_v4(h, st.action_storage, chef) : -1.f;
    }

    int attack_damage(const CharacterSlot& c, const UnitRow& u) const {
        // Mirror BattleStepContext::unit_attack_damage, including escalating
        // attack sequences. The stored c.damage is the unmodified base.
        const int index = c.targeting.attack_sequence_index;
        if (u.attack_sequence_order.count < 2 || index < 0 ||
            index >= u.attack_sequence_order.count) return c.damage;
        const int k = tbl.ints_ptr(u.attack_sequence_order)[index];
        if (k < 0 || k >= u.attack_sequence_entries.count) return c.damage;
        const auto& row = tbl.attack_sequence_entries[u.attack_sequence_entries.offset+k];
        if (row.damage == ATTACK_SEQ_ROW_DAMAGE) return c.damage;
        const auto& scale = ct.compiled->scaling_globals;
        const auto& rarity = eng.rarity_table(u.rarity_id);
        int damage = LevelScaling::damage(scale, row.damage, c.packed_level, &rarity,
                                          u.king, u.summoner_tower, nullptr, nullptr);
        if (damage <= 0 && row.projectile_id >= 0 && !u.king && !u.summoner_tower)
            damage = std::max(damage, ProjectileAmounts::damage(scale,
                              tbl.projectiles[row.projectile_id], c.packed_level));
        return damage;
    }

    void unit_features(const CharacterSlot& c, Features& f, int slot, bool omitted) const {
        const auto& u = tbl.units[c.unit_id];
        const auto& flags = eng.entity_flags();
        const auto& t = c.targeting;
        const auto& effect = ct.phys->unit[c.unit_id];
        uint8_t status = 0;
        for (int i = 0; i < c.buffs.count; ++i) {
            const auto& b = c.buffs.at(st.buff_pool, i);
            if (!b.finished && b.buff_id >= 0 && size_t(b.buff_id) < ct.buff_status_flags.size())
                status |= ct.buff_status_flags[b.buff_id];
        }
        const bool deploying = c.state == GridEntityState::DEPLOYING ||
                               c.state == GridEntityState::WAITING_TO_DEPLOY || c.deploy_countdown > 0;
        const bool underground = c.state == GridEntityState::SPAWN_PATHFIND ||
            (c.state == GridEntityState::INGAME_PATHFIND && !u.ingame_pathfind_visible);
        const bool hidden = c.state == GridEntityState::WAITING_TO_DEPLOY ||
            (u.hides_when_not_attacking && move::HideHandler::hidden(c.timers.hide_counter_ms, u.hide_time_ms));
        const bool untouchable = c.parent_id != INVALID_ENTITY_ID || (c.flags & flags.untargetable);
        const bool dash = c.timers.dash_immunity_remaining_ms > 0 ||
                          (c.state == GridEntityState::DASHING && u.dash_immune_to_damage_time_ms > 0);
        const int mhp = c.has_hit_points ? std::max(1, c.hp.maximum) : 1;
        const int life = c.has_hit_points ? std::max(0, c.hp.hit_points) : 0;
        const int shield = c.has_hit_points ? std::max(0, c.hp.shield) : 0;
        f[5] = float(life) / mhp;
        f[6] = symlog10(life);
        f[7] = float(shield) / mhp;
        f[8] = symlog10(shield);
        f[9] = 1;
        f[12] = c.is_tower;
        f[13] = c.is_tower || c.building;
        f[14] = c.air;
        f[15] = shield > 0 || (c.flags & flags.has_shield);
        f[16] = deploying;
        f[17] = c.charged || (c.flags & (flags.charging | flags.dashing)) || c.state == GridEntityState::DASHING;
        f[18] = (status & BUFF_STAT_FROZEN) != 0;
        f[19] = (status & BUFF_STAT_SLOWED) != 0;
        f[20] = (status & BUFF_STAT_RAGED) != 0;
        f[21] = (status & BUFF_STAT_STUNNED) != 0;
        f[22] = (status & BUFF_STAT_INVISIBLE) || (c.flags & flags.hidden) ||
                hidden || underground || untouchable || dash;
        f[23] = c.state == GridEntityState::ATTACKING || (c.flags & flags.attacking);
        f[25] = c.alive && !(c.flags & flags.inactive) && (u.king ? st.tick >= 1 : !deploying);
        // The visible deployment ring is represented by f[16] only.
        if (!seat.strict) {
            f[26] = norm(c.deploy_countdown, 5000);
            f[27] = u.hit_speed_ms > 0 ? float(std::max(0, t.attack_timer_ms) % u.hit_speed_ms) / u.hit_speed_ms : 0.f;
        }
        // Live attack_damage also encodes the sequence index.
        int damage = seat.strict ? c.damage : attack_damage(c, u);
        // A projectile or action may own all of the damage (in particular
        // the four tower troops). Resolve that payload at the live level.
        if (damage <= 0 || (u.multiple_projectiles > 1 && u.attack_sequence_order.count < 2)) {
            const int actual_level = u.king ? PackedLevel::steps(c.packed_level) + 1 :
                                              PackedLevel::level(c.packed_level);
            damage = std::max(damage, physics_v4::unit_damage(ct, c.unit_id, actual_level));
        }
        f[29] = symlog10(damage);
        f[30] = norm(u.range, 12000, 2);
        f[31] = norm(u.speed, 150, 2);
        f[32] = norm(effect.radius, 5000, 2);
        f[33] = !c.is_tower && u.life_time_ms > 0 && c.building ? f[5] : 0.f;
        f[34] = c.is_tower || effect.air;
        f[35] = u.target_only_buildings != 0;
        f[59] = u.hovering || u.jump_enabled || u.jump_height > 0;
        if (seat.strict) {
            if (slot < 6) {
                f[57] = tower_id(c.side & 1) / 256.f;
                f[61] = meter(c, slot % 3 == 2); // visible tower bar
            } else {
                f[50] = u.champion != 0;
                f[51] = c.is_clone;
                f[52] = norm(c.z_total(), 5000, 2);
            }
            f[63] = norm(u.collision_radius, 2000, 2);
            return;
        }
        f[60] = u.load_time_ms > 0 ? 1.f - norm(t.load_timer_ms, u.load_time_ms) : 0.f;
        f[63] = norm(c.collision_radius, 2000, 2);
        if (slot < 6) {
            const int world = self_tower_to_world_idx(self, slot);
            const bool king = slot % 3 == 2;
            f[57] = tower_id(c.side & 1) / 256.f;
            if (ghost) {
                f[50] = ghost->tower_dmg_20[world] / 2000.f;
                f[51] = ghost->tower_dmg_60[world] / 2000.f;
                f[52] = ghost->tower_dmg_120[world] / 2000.f;
                if (!king) {
                    const int k = world - world/3;
                    f[53] = eta(ghost->first_hit_tick[world]);
                    f[54] = ghost->inflight_spell_dmg_world[k] / 1000.f;
                    f[55] = ghost->public_flight[k] / 1000.f;
                }
            }
            if (king) f[53] = f[54] = f[55] = -1.f;
            f[61] = meter(c, king);
            f[62] = u.load_time_ms > 0 ? f[60] : 1.f - norm(t.attack_timer_ms, u.hit_speed_ms);
        } else {
            f[50] = u.champion != 0;
            f[51] = c.is_clone;
            f[52] = norm(c.z_total(), 5000, 2);
            f[53] = norm(c.attack_count, 10, 2);
            f[54] = norm(c.mass, 20, 1.5f);
            f[55] = norm(c.buffs.count, 4);
            f[58] = omitted;
            f[61] = norm(t.attack_sequence_index, u.attack_sequence_order.count-1);
            if (u.mana_generate_time_ms > 0 && u.mana_collect_amount > 0)
                f[62] = norm(c.collector_timer_ms, u.mana_generate_time_ms);
            else if (u.spawn_interval_ms > 0 && u.spawn_character_unit_id >= 0)
                f[62] = norm(c.spawn_timer, u.spawn_interval_ms);
            else if (u.special_load_time_ms > 0)
                f[62] = 1.f - norm(t.special_load_timer_ms, u.special_load_time_ms);
            else f[62] = -1.f;
        }
    }

    void projectile_features(const ProjectileState& p, const Group& g,
                             const GroupSet& set, Position pos, bool rolling, Features& f) const {
        const auto& pr = tbl.projectiles[p.row_index];
        f[10] = 1;
        f[25] = 1;
        // One actual hit, never multiplied by the number of arrows sharing
        // this chain. Multiple real impacts are traced by engine hit events.
        f[29] = symlog10(p.damage(tbl, ct.compiled->scaling_globals));
        f[30] = norm(pr.projectile_range, 12000, 2);
        f[31] = norm(pr.speed, 1200, 2);
        f[32] = norm(std::max(pr.radius, pr.projectile_radius), 5000, 2);
        f[34] = pr.aoe_to_air != 0;
        f[52] = norm(p.z, 5000, 2);
        f[58] = norm(g.count, 64);
        f[59] = (int(g.mixed) + int(rolling)) * .5f;
        f[60] = norm(g.minimum, 240, 1.5f);
        f[61] = norm(g.maximum, 240, 1.5f);
        f[62] = norm(p.deflections, 2);
        double radius_sq = 0;
        for (int i = g.first; i >= 0; i = set.next[i]) {
            const auto& member = st.projectiles[st.holder.live[i].slot].state;
            const auto at = position(member.x, member.y);
            const double dx = double(at.x) - pos.x, dy = double(at.y) - pos.y;
            radius_sq = std::max(radius_sq, dx*dx + dy*dy);
        }
        f[63] = norm(float(std::sqrt(radius_sq)), 5000, 2);
    }

    void area_features(const AreaEffectState& a, Features& f) const {
        const auto& ar = tbl.area_effects[a.row_index];
        const auto& effect = ct.phys->aoe[a.row_index];
        f[11] = 1;
        f[25] = 1;
        f[29] = symlog10(effect.damage);
        f[32] = norm(a.radius_now(ar), 5000, 2);
        f[33] = norm(a.countdown, std::max(1, a.lifetime(ar)));
        f[34] = effect.air;
        f[59] = ar.deflects_projectiles != 0;
        f[62] = ar.cloning != 0;
        f[63] = ar.only_own_troops != 0;
        // Count the damaging pulses, not the queries that merely refresh
        // a status. For example, the earthquake refreshes every 100 ms but
        // hits only once per second. Use the same event clock as the oracle.
        const int age = ar.life_duration_ms - a.countdown;
        if (effect.laser_action >= 0 || (ar.buff_id >= 0 && tbl.buffs[ar.buff_id].damage_type_id >= 0)) {
            const auto plan = effects_v4::plan_area(ct, a.row_index, 11, 0);
            if (plan.laser >= 0 || plan.delays_buff) {
                const int dt = plan.laser >= 0 ? std::max(1, plan.period) :
                    std::max(1, effects_v4::ticks(tbl.buffs[plan.buff].hit_frequency));
                const int count = plan.laser >= 0 ? plan.count :
                    std::max(1, effects_v4::ticks(ar.life_duration_ms) / dt);
                const int elapsed = effects_v4::ticks(age);
                const int done = elapsed < plan.first() ? 0 : 1 + (elapsed - plan.first()) / dt;
                if (done < count) {
                    f[58] = norm(count - done, 32);
                    f[60] = norm(plan.first() + done * dt - elapsed, 240, 1.5f);
                }
                return;
            }
        }
        // Same half-open hit intervals as AreaEffectOps::post_hook. A
        // countdown of zero can still dispatch the final filter hit.
        const int period = ar.hit_speed_ms;
        int waves = 0, next = 0;
        for (int k = 0; k <= a.countdown / TICK_MS && waves < 32; ++k) {
            const int start = age + k*TICK_MS;
            const int t = ar.hit_speed_offset_ms + start;
            const int hits = ar.filter_hits ? int(AreaEffectState::filter_hit_due(ar, start, period)) :
                (period > 0 ? (t + TICK_MS)/period - t/period : int(period == 0 && start <= 0));
            if (hits <= 0) continue;
            if (!waves) next = k+1;
            waves += hits;
        }
        f[58] = norm(waves, 32);
        f[60] = norm(next, 240, 1.5f);
    }

    Features human_features(const Group& g, int slot) const {
        const auto& er = st.holder.live[g.ref];
        Features f{};
        f[0] = g.side == self;
        center(g).write(f, 1);
        if (er.kind == KIND_CHARACTER) {
            unit_features(st.characters[er.slot], f, slot, false);
        } else if (er.kind == KIND_PROJECTILE) {
            const auto& p = st.projectiles[er.slot].state;
            const auto& pr = tbl.projectiles[g.row];
            f[10] = f[25] = 1;
            f[29] = symlog10(ProjectileAmounts::damage(ct.compiled->scaling_globals, pr, p.packed_level));
            f[30] = norm(pr.projectile_range, 12000, 2);
            f[31] = norm(pr.speed, 1200, 2);
            f[32] = norm(std::max(pr.radius, pr.projectile_radius), 5000, 2);
            f[34] = pr.aoe_to_air != 0;
            f[52] = norm(p.z, 5000, 2);
        } else {
            const auto& ar = tbl.area_effects[g.row];
            const auto& effect = ct.phys->aoe[g.row];
            f[11] = f[25] = 1;
            f[29] = symlog10(effect.damage);
            f[32] = norm(st.areas[er.slot].state.radius_now(ar), 5000, 2);
            f[34] = effect.air;
            f[59] = ar.deflects_projectiles != 0;
            f[62] = ar.cloning != 0;
            f[63] = ar.only_own_troops != 0;
        }
        return f;
    }

    void entities() {
        GroupSet set;
        select(set);
        for (int slot = 0; slot < std::min(48, set.size); ++slot) {
            const auto& g = set.groups[set.order[slot]];
            if (!g.count) continue;
            const auto& er = st.holder.live[g.ref];
            if (seat.strict) {
                const int offset = er.kind == KIND_CHARACTER ? CRSIM_V2_ENT_UNIT_OFFSET :
                    (er.kind == KIND_PROJECTILE ? CRSIM_V2_ENT_PROJ_OFFSET : CRSIM_V2_ENT_AOE_OFFSET);
                const Position pos = center(g);
                w[192+slot] = pos.word();
                token(40 + slot, offset + g.row + 256, human_features(g, slot), pos.flags());
                // Match only the visible type, side and position on this seat.
                // Never use a spawn time, cast record or engine object ID.
                if (seat.visible_age && slot >= 6) {
                    const auto& hist = seat.env.history.view[self];
                    if (hist.now == st.tick) {
                        const int age = hist.age(offset + g.row, g.side, g.total_x, g.total_y);
                        w[40+slot] |= unsigned(std::clamp(age, 0, 4095)) << 19;
                    }
                }
                continue;
            }
            const int target = g.mixed ? 0 : set.target_plus1(g.target);
            const bool omitted = !g.mixed && g.target != INVALID_ENTITY_ID && !target;
            const auto* tc = g.mixed ? nullptr : character(g.target);
            Position pos = center(g), aim{};
            float vx = 0, vy = 0;
            Features f{};
            f[0] = g.side == self;
            f[24] = tc && tc->is_tower;
            f[28] = g.target != INVALID_ENTITY_ID;
            f[57] = g.src ? g.src->vid / 256.f : 0.f;
            int entity_id;
            if (er.kind == KIND_CHARACTER) {
                const auto& c = st.characters[er.slot];
                entity_id = CRSIM_V2_ENT_UNIT_OFFSET + c.unit_id;
                if (tc) aim = position(tc->x, tc->y);
                if (!c.is_tower) {
                    const auto prev = position(c.prev_x, c.prev_y);
                    vx = clampf((pos.x - prev.x) / 500.f, -2.f, 2.f);
                    vy = clampf((pos.y - prev.y) / 500.f, -2.f, 2.f);
                }
                unit_features(c, f, slot, omitted);
            } else if (er.kind == KIND_PROJECTILE) {
                const auto& p = st.projectiles[er.slot].state;
                entity_id = CRSIM_V2_ENT_PROJ_OFFSET + p.row_index;
                const auto at = position(p.x, p.y);
                const auto movement = motion(er.slot);
                const auto dest = position(movement.x, movement.y);
                const float dx = float(dest.x - at.x), dy = float(dest.y - at.y);
                const float dist = std::hypot(dx, dy);
                if (dist > 0) { vx = dx / dist; vy = dy / dist; }
                if (g.target != INVALID_ENTITY_ID && !g.mixed) aim = dest;
                projectile_features(p, g, set, pos, movement.rolling, f);
            } else {
                const auto& a = st.areas[er.slot].state;
                entity_id = CRSIM_V2_ENT_AOE_OFFSET + a.row_index;
                aim = pos;
                area_features(a, f);
            }
            w[192+slot] = pos.word();
            pos.write(f, 1);
            aim.write(f, 36);
            f[3] = std::hypot(vx, vy);
            f[4] = vy;
            f[56] = pos.ok() ? ((pos.x < 9000) - (pos.x > 9000)) * vx : 0.f;
            project(set, g, f, slot);
            const unsigned bits = pos.flags() | aim.flags(19) |
                (unsigned(vx != 0) << 21) | (unsigned(vx > 0) << 22) |
                (unsigned(omitted) << 23) | (unsigned(target) << 24);
            token(40 + slot, entity_id + 256, f, bits);
        }
    }
