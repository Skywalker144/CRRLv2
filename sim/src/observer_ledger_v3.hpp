// Internal to sim_capi_v2.cpp. This reconstruction consumes only public board
// transitions and visible units. Never take a MatchSide or command queue here.
// All storage is per row, copied by clone_rows and reset at the episode boundary.
struct PublicLedger : CausalTrackerV2 {
    struct Cast {
        int index = -1, unit = -1, ability = -1, cost = 0;
        int cooldown = 0, window = 0;
        bool on_delivery = false, group = false, active = false;
    };
    Cast casts[MAX_DECK_SIZE]{};
    int holes = 0, draw_ms = 0;
    int cap = 10 * ELIXIR_SCALE;
    int hidden_allowance = 0; // maximum as-yet invisible spends by live casters
    int upper = 0;
    int clipped_with_caster = 0;

    void init(int start, int max_mana) noexcept {
        *this = PublicLedger{};
        cap = max_mana * ELIXIR_SCALE;
        upper = est_opp_elixir_units = start * ELIXIR_SCALE;
    }

    void credit(int amount) noexcept {
        // A delayed cast becoming visible after a full-bar clamp can recover
        // at most the clipped production, never an entire invented payment.
        if (hidden_allowance > 0) {
            clipped_with_caster = std::min(cap, clipped_with_caster +
                std::max(0, est_opp_elixir_units + amount - cap));
        }
        upper = std::min(cap, upper + amount);
        est_opp_elixir_units = std::min(cap, est_opp_elixir_units + amount);
    }

    void debit(int amount) noexcept {
        est_opp_elixir_units = std::max(0, est_opp_elixir_units - amount);
        upper = std::max(0, upper - amount);
    }

    void visit(int full_bar_ms, int cooldown_ms) noexcept {
        draw_ms = std::max(0, draw_ms - TICK_MS);
        if (!draw_ms && holes) {
            --holes;
            draw_ms = cooldown_ms;
        }
        if (full_bar_ms <= 0) return;
        if (opp_production_stop_ms > 0) {
            opp_production_stop_ms = std::max(0, opp_production_stop_ms - TICK_MS);
        } else {
            credit(fixed::div(wrap_mul(cap / ELIXIR_SCALE, 500000), full_bar_ms));
        }
    }

    // A public cast is indexed by deployment and ability, not a duplicated
    // animation per copy. Track delivery, abandonment and chain inheritance.
    void observe(const GameTables& tbl, const EntityRef* live, int n,
                 const CharacterSlot* chars, int side, uint64_t casting_bit, bool settle) noexcept {
        int possible = 0;
        bool present[MAX_DECK_SIZE]{}, casting[MAX_DECK_SIZE]{};
        int groups[BW_MAX_CHARACTERS]{};
        int seen = 0;
        for (int i = 0; i < n; ++i) {
            if (live[i].kind != KIND_CHARACTER) continue;
            const auto& c = chars[live[i].slot];
            if ((c.side & 1) != side || c.is_tower || c.is_clone) continue;
            const int ab = tbl.units[c.unit_id].ability_id;
            if (ab < 0 || !tbl.abilities[ab].champion) continue;
            bool seen_group = false;
            for (int j = 0; j < seen; ++j) seen_group |= groups[j] == c.deploy_index;
            if (!seen_group && seen < BW_MAX_CHARACTERS) {
                groups[seen++] = c.deploy_index;
                // The first visible cast may occur *after* its cost was
                // incurred. Do not infer payment from private ready flags.
                possible += tbl.abilities[ab].mana_cost * ELIXIR_SCALE;
            }
            for (int j = 0; j < MAX_DECK_SIZE; ++j) {
                if (!casts[j].active || casts[j].index != c.deploy_index || casts[j].ability != ab) continue;
                present[j] = true;
                casting[j] |= (c.flags & casting_bit) != 0 || c.state == GridEntityState::CASTING;
            }
        }
        if (!settle) {
            // The animation can be postponed without being observable.
            // Preserve its bound through the trailing entity cleanup: an
            // unseen cancelled cast may only be refunded on the next visit.
            hidden_allowance = std::max(hidden_allowance, std::min(cap, possible));
            return;
        }
        hidden_allowance = std::min(cap, possible);
        if (!possible) clipped_with_caster = 0;
        for (int j = 0; j < MAX_DECK_SIZE; ++j) {
            Cast& a = casts[j];
            if (!a.active) continue;
            if (!present[j]) {
                if (!a.on_delivery && a.window > 0) credit(a.cost);
                a.active = false;
            } else {
                if (casting[j] && !a.on_delivery) a.window -= TICK_MS;
                a.cooldown = std::max(0, a.cooldown - TICK_MS);
            }
        }
    }
};

struct PublicEvents final : BoardObserver {
    const CrSimV2Tables& ct;
    PublicLedger* ledgers;
    int now;
    const EntityHolderState& board;
    const CharacterSlot* units;
    uint64_t cast_bit;

    PublicEvents(const CrSimV2Tables& tables, PublicLedger* l, int tick,
                 const EntityHolderState& h, const CharacterSlot* chars, uint64_t bit)
        : ct(tables), ledgers(l), now(tick + 1), board(h), units(chars), cast_bit(bit) {
        for (int s = 0; s < 2; ++s) {
            auto& t = ledgers[s];
            for (int i = 0; i < t.opp_cycle_count; ++i) {
                auto& cd = t.opp_cycle[i].ability_cd_rem_ms;
                cd = std::max(0, cd - TICK_MS);
            }
        }
    }

    OppRecentEventV2 visible(int s, int id, int form, int fee, int x, int y, bool ability) const noexcept {
        int sx = 0, sy = 0;
        world_units_to_self_units(1 - s, x, y, sx, sy);
        return {id, form, now, fee,
                clampf(float(sx) / ARENA_W, 0, 1), clampf(float(sy) / ARENA_H, 0, 1), ability, true};
    }

    void deploy(int s, int index, int row, bool mirror, int x, int y) noexcept override {
        auto& t = ledgers[1 - s];
        if (index < t.last_opp_deploy_counter) return;
        t.last_opp_deploy_counter = index + 1;
        ++t.holes;
        const auto& card = ct.tables.cards[row];
        int cost = card.mana_cost;
        int stop = card.elixir_production_stop_time_ms;
        int id = ct.deployed_card(row);
        if (id == kMergeMaidenV2Id) {
            const auto opt = ct.tables.cards[ct.v2_card_to_table_card[id]].variant_options;
            for (int i = 0; i < opt.count; ++i) {
                const auto& v = ct.tables.variant_options[opt.offset + i];
                if (v.spell_card_id == row) {
                    cost = v.cost;
                    stop = v.elixir_production_stop_time_ms;
                }
            }
        }
        if (mirror) cost = std::min(t.cap / ELIXIR_SCALE, cost + ct.v2_card_cost[kMirrorV2Id]);
        t.debit(cost * ELIXIR_SCALE);
        if (stop > 0) t.opp_production_stop_ms = stop;
        if (!id) return;
        const int form = mirror ? CRSIM_V2_FORM_MIRRORED : int(ct.v2_card_form[id]);
        const int base = mirror ? kMirrorV2Id : ct.v2_card_to_base[id];
        auto ev = visible(s, id, form, cost, x, y, false);
        t.push_recent(ev);
        OppCycleEntryV2* p = nullptr;
        for (int i = 0; i < t.opp_cycle_count; ++i) {
            auto& c = t.opp_cycle[i];
            ++c.plays_since;
            if (c.base_v2_id == base) p = &c;
        }
        if (!p && t.opp_cycle_count < CRSIM_V2_N_OPP_CYCLE) p = &t.opp_cycle[t.opp_cycle_count++];
        if (!p) return;
        auto& e = *p;
        e.valid = true;
        e.base_v2_id = base;
        e.v2_card_id = id;
        e.last_form = form;
        e.last_tick = now;
        e.plays_since = 0;
        ++e.times_played;
        e.last_x_norm = ev.x_norm;
        e.last_y_norm = ev.y_norm;
        e.cost = cost;
        if (form == CRSIM_V2_FORM_EVO) {
            e.seen_evo = true;
            e.public_evo_cycles = ct.v2_card_evo_cycles[id];
            e.public_evo_count = 0;
        } else if (e.seen_evo) {
            e.public_evo_count = std::min(e.public_evo_cycles, e.public_evo_count + 1);
        }
        e.seen_hero |= form == CRSIM_V2_FORM_HERO;
    }

    void cast(int s, int id, int index, int uid, int x, int y) noexcept override {
        auto& t = ledgers[1 - s];
        const int ab = ct.tables.units[uid].ability_id;
        const auto& a = ct.tables.abilities[ab];
        PublicLedger::Cast* entry = nullptr;
        for (auto& c : t.casts) {
            if (c.active && c.index == index && c.ability == ab) {
                if (c.cooldown > 0 || c.window > 0) return;
                entry = &c;
                break;
            }
            if (!entry && !c.active) entry = &c;
        }
        if (!entry) return;
        const int cost = a.mana_cost * ELIXIR_SCALE;
        const bool delivery = a.refund_until_group_delivered || a.refund_until_delivered;
        const int win = a.refund_window_ms > 0 ? a.refund_window_ms : a.trigger_delay_ms;
        *entry = {index, id, ab, cost, std::max(TICK_MS, a.cooldown_ms),
                  delivery ? 1 : win, delivery, bool(a.refund_until_group_delivered), true};
        t.debit(cost);
        const int recoverable = std::min(cost, t.clipped_with_caster);
        t.upper = std::min(t.cap, t.upper + recoverable);
        t.clipped_with_caster -= recoverable;
        const int vid = ct.map_ability_row(ab);
        if (vid) t.push_recent(visible(s, vid, CRSIM_V2_FORM_HERO, a.mana_cost, x, y, true));
        const int base = ct.v2_card_to_base[ct.table_unit_to_v2_card[uid]];
        for (int i = 0; i < t.opp_cycle_count; ++i) {
            auto& c = t.opp_cycle[i];
            if (c.base_v2_id == base) {
                c.ability_cd_rem_ms = c.ability_cd_full_ms = std::max(1000, a.cooldown_ms);
            }
        }
    }

    void delivered(int s, int id, int index) noexcept override {
        for (auto& c : ledgers[1 - s].casts) {
            if (c.active && c.on_delivery && (c.unit == id || (c.group && c.index == index))) c.window = 0;
        }
    }

    void lost(int s, int id, int index, int heir) noexcept override {
        auto& t = ledgers[1 - s];
        for (auto& c : t.casts) {
            if (!c.active || !c.on_delivery || !c.window || c.unit != id || c.index != index) continue;
            if (c.group && heir != INVALID_ENTITY_ID) c.unit = heir;
            else {
                t.credit(c.cost);
                c.window = 0;
            }
        }
    }

    void clock(int s, int bar_ms, int draw_ms) noexcept override {
        // Controller actions run on the live roster before the king visit.
        // Last-copy removal in the *closing* cleanup has not happened yet.
        ledgers[1 - s].observe(ct.tables, board.live, board.live_count, units, s, cast_bit, true);
        ledgers[1 - s].visit(bar_ms, draw_ms);
    }

    void finish(int s) noexcept {
        ledgers[1 - s].observe(ct.tables, board.live, board.live_count, units, s, cast_bit, false);
    }

    void harvest(int s, int unit_row) noexcept override {
        ledgers[1 - s].credit(ct.tables.units[unit_row].mana_collect_amount * ELIXIR_SCALE);
    }

    void death(int s, int unit_row, bool own) noexcept override {
        const auto& u = ct.tables.units[unit_row];
        ledgers[1 - s].credit(own ? u.mana_on_death * ELIXIR_SCALE : u.mana_on_death_for_opponent * 10);
    }
};
