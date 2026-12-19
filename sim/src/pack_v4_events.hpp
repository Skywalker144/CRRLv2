// Part of pack42::Writer. Non-entity spatial tokens share aux(), so an
    // invalid point never leaves behind either a sign bit or a normalized y.
    void abilities() noexcept {
        int sure = 0, drop = 0;
        st.cmd_trackers[self].promised_split(self, st.tick, sure, drop);
        const auto& ms = st.match.sides[self];
        const float free = float(eng.free_elixir_units(st, self)) / ELIXIR_SCALE;
        for (int i = 0; i < 2; ++i) {
            const auto& cs = st.champion_slots[self][i];
            if (!cs.active || cs.champion_unit_id < 0) continue;
            const auto& unit = tbl.units[cs.champion_unit_id];
            const int id = ct.map_ability_row(unit.ability_id);
            if (id <= 0) continue;
            const auto& ab = tbl.abilities[unit.ability_id];
            const int obj = eng.champion_unit_id(st, self, i);
            const auto* c = character(obj);
            int src = 0;
            if (const auto* event = seat.env.history.find(obj)) src = event->vid;
            if (!src && cs.deck_index >= 0 && cs.deck_index < ms.deck_size)
                src = resolve(self, cs.deck_index, sure).id;
            const bool legal = active && obj != INVALID_ENTITY_ID && eng.try_ability(st, self, obj).given();
            w[176] |= unsigned(legal) << (4+i);
            Features f{};
            f[0] = 1;
            f[1] = c != nullptr;
            f[2] = legal;
            f[3] = cs.state == champion_button_state::CASTING ||
                   cs.state == champion_button_state::PENDING ||
                   (c && (c->timers.ability_ready || (c->flags & eng.entity_flags().casting_ability)));
            f[4] = norm(cs.cooldown_ms, cs.cooldown_full_ms);
            f[5] = ab.mana_cost * .1f;
            f[6] = PlayerCommandTracker::covers(ms.whole_elixir(), ab.mana_cost, sure);
            Position pos{};
            if (c) {
                pos = position(c->x, c->y);
                const int mhp = c->has_hit_points ? std::max(1, c->hp.maximum) : 1;
                const int life = c->has_hit_points ? std::max(0, c->hp.hit_points) : 0;
                f[9] = float(life) / mhp;
                f[10] = symlog10(life);
                if (ab.resurrect_enemies || ab.resurrect_own_troops)
                    f[11] = norm(c->souls, 16);
                else
                    f[11] = cs.charges >= 0 ? norm(cs.charges, ab.max_charges) : 1.f;
                f[20] = c->has_hit_points ? float(std::max(0, c->hp.shield)) / mhp : 0.f;
                f[21] = c->reference_id != INVALID_ENTITY_ID;
            }
            if (legal && seat.ability && ghost) {
                CrSimV2AbilityGhostResult r{};
                compute_ability_ghost_core(ct, eng, st, seat.ab_scratch, self, i, ghost->base30, r, true);
                if (r.valid) {
                    f[12] = r.delta_own_hp;
                    f[13] = r.delta_opp_hp;
                    f[14] = r.delta_tower_dmg;
                    f[15] = r.kills_elixir;
                    f[16] = r.hits_count;
                    f[17] = r.net_value;
                    f[18] = 1;
                } else {
                    ghost_fault = true;
                }
            }
            f[19] = norm(cs.cooldown_ms, 25000, 1.5f);
            f[22] = src >= CRSIM_V2_CARD_HERO_OFFSET && src < CRSIM_V2_CARD_ABILITY_OFFSET;
            f[23] = clampf(ab.mana_cost - free, 0.f, 10.f) * .1f;
            f[24] = src / 256.f;
            // Unlimited charge skills have a known state but no numerical
            // fraction. Vanished copies cannot retain an exhaustion bit.
            f[25] = c && (ab.max_charges <= 0 || cs.charges >= 0);
            f[26] = f[25] ? norm(cs.charges, ab.max_charges) : 0.f;
            f[27] = f[25] && ab.max_charges == 1 && cs.charges == 0;
            if (seat.strict) f[4] = f[19] = f[21] = 0;
            aux(9+i, 336+i, id, f, 7, pos);
        }
    }

    int pending(int owner, Features* pg) noexcept {
        const auto& tracker = st.cmd_trackers[owner];
        int count = 0;
        for (int i = 0; i < st.commands.count; ++i) {
            const auto& cmd = st.commands.items[i];
            if (cmd.executed || (cmd.side & 1) != owner) continue;
            const int rank = count++;
            if (rank >= 4) continue;
            const bool ability = cmd.kind == BattleCmdKind::USE_ABILITY;
            const bool mirror = cmd.kind == BattleCmdKind::PLAY_MIRROR;
            const bool variant = cmd.kind == BattleCmdKind::PLAY_VARIANT;
            int id = 0, cost = 0;
            Position pos{};
            if (ability) {
                if (const auto* c = character(cmd.object_id)) {
                    const int row = tbl.units[c->unit_id].ability_id;
                    id = ct.map_ability_row(row);
                    if (id) cost = tbl.abilities[row].mana_cost;
                    pos = position(c->x, c->y);
                }
            } else {
                pos = position(cmd.x, cmd.y);
                id = ct.deployed_card(cmd.card_id);
                cost = ct.v2_card_cost[id];
                if (variant && cmd.card_id >= 0) {
                    const auto& variant_row = eng.match_card(cmd.card_id).variant;
                    if (cmd.variant_option >= 0 && cmd.variant_option < variant_row.option_count)
                        cost = variant_row.options[cmd.variant_option].cost;
                }
            }
            bool tracked = false;
            for (int k = 0; cmd.tracked_cmd_id > 0 && k < tracker.count; ++k) {
                const auto& rec = tracker.commands[k];
                if (rec.command_id != cmd.tracked_cmd_id) continue;
                tracked = true;
                cost = rec.cost;
                if (ability && !id) {
                    id = ct.map_ability_row(rec.observed_ability_row);
                    pos = position(rec.observed_x, rec.observed_y);
                } else if (!ability) {
                    const int vid = ct.deployed_card(rec.observed_card_row);
                    if (vid) id = vid;
                }
                break;
            }
            if (!id) continue;
            const int form = ability ? CRSIM_V2_FORM_HERO :
                             (mirror ? CRSIM_V2_FORM_MIRRORED : ct.v2_card_form[id]);
            Features f{};
            f[0] = 1;
            f[3] = norm(cmd.run_tick - st.tick, 20);
            f[4] = cost * .1f;
            if (!ability) {
                f[5] = ct.phys->stat[id][3];
                f[6] = ct.phys->stat[id][2];
                f[7] = ct.phys->stat[id][1];
            }
            f[8] = mirror;
            f[9] = variant;
            f[10] = ability;
            f[11] = form == CRSIM_V2_FORM_EVO || form == CRSIM_V2_FORM_HERO;
            f[12] = form / 4.f;
            f[13] = rank / 4.f;
            f[14] = tracked;
            if (seat.strict) f[3] = f[13] = f[14] = 0;
            aux((pg ? 96 : 11) + rank, (pg ? 368 : 338) + rank, id, f, 1, pos);
            if (pg && !rank) {
                (*pg)[20] = 1;
                (*pg)[21] = f[4];
                pos.write(*pg, 22);
            }
        }
        return count;
    }

    void opponent_history() noexcept {
        const auto& history = seat.env.history;
        for (int i = 0; i < ledger.opp_cycle_count && i < 8; ++i) {
            const auto& c = ledger.opp_cycle[i];
            if (!c.valid) continue;
            if (c.base_v2_id <= 0 || c.base_v2_id > 124) {
                seat.fault |= 2;
                continue;
            }
            Features f{};
            f[0] = 1;
            f[1] = norm(c.plays_since, 4, 2);
            f[2] = c.plays_since >= 4 + ledger.holes;
            f[3] = norm(st.tick - c.last_tick, 600, 2);
            f[4] = c.cost * .1f;
            f[7] = norm(8 - ledger.opp_cycle_count, 8);
            f[8] = c.seen_evo;
            f[9] = c.seen_evo ? norm(c.public_evo_count, c.public_evo_cycles) : 0.f;
            f[10] = c.seen_evo && c.public_evo_cycles > 0 && c.public_evo_count >= c.public_evo_cycles;
            f[11] = c.seen_hero;
            f[12] = norm(c.times_played, 10, 2);
            f[13] = ct.v2_card_is_champion[c.base_v2_id] != 0;
            f[14] = ct.phys->stat[c.base_v2_id][3];
            f[16] = c.last_form / 4.f;
            if (const auto* sk = history.skill(opp, c.base_v2_id)) {
                f[15] = norm(sk->cooldown_ms, sk->full_ms);
                f[17] = 1;
                f[18] = sk->max_charges > 0 && sk->left == 0;
                f[19] = norm(sk->left, sk->max_charges);
                f[20] = sk->used / 4.f;
            }
            f[21] = ledger.holes / 8.f;
            const auto& xy = history.cycle_xy[opp][c.base_v2_id];
            aux(15+i, 342+i, c.v2_card_id, f, 5, position(xy[0], xy[1]));
        }
        for (int i = 0; i < ledger.opp_recent_count && i < 16; ++i) {
            const auto* ev = ledger.recent_at(i);
            if (!ev || !ev->valid) continue;
            const auto& xy = history.recent_xy[opp][i];
            Position pos = position(xy[0], xy[1]);
            Features f{};
            f[0] = 1;
            f[3] = norm(st.tick - ev->tick, 600, 2);
            f[4] = ev->cost * .1f;
            f[5] = ev->form == CRSIM_V2_FORM_EVO;
            f[6] = ev->form == CRSIM_V2_FORM_HERO || ev->is_ability;
            f[7] = ev->form == CRSIM_V2_FORM_MIRRORED;
            f[8] = ev->form / 4.f;
            f[9] = ev->is_ability;
            f[10] = i / 16.f;
            f[11] = pos.ok();
            aux(24+i, 350+i, ev->v2_card_id, f, 1, pos);
        }
    }
