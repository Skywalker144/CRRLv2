// Part of pack42::Writer. Public per-tower values are kept in physical
    // order until the observer transform, then copied to symmetric channels.
    void global() noexcept {
        const auto& timeline = st.match.timeline;
        const auto& tw = seat.tw;
        const auto& own = st.match.sides[self];
        const auto& deck = self ? seat.env.active_red_deck : seat.env.active_blue_deck;
        Features f{};
        f[0] = norm(timeline.section_left_ms(), 180000);
        f[1] = norm(28000.f / std::max(1000, timeline.full_bar_ms), 3, 1.5f);
        f[2] = timeline.overtime();
        f[3] = st.match.tiebreak_ms > 0;
        f[4] = norm(own.elixir, 10*ELIXIR_SCALE);
        f[5] = norm(w[186], 10*ELIXIR_SCALE);
        f[6] = norm(eng.promised_elixir(st, self), 10);
        const int estimate = ledger.est_opp_elixir_units;
        const int lower = std::max(0, estimate - ledger.hidden_allowance);
        f[7] = norm(lower, 10*ELIXIR_SCALE);
        f[8] = norm(estimate, 10*ELIXIR_SCALE);
        f[9] = norm(ledger.upper, 10*ELIXIR_SCALE);
        f[10] = norm(ledger.upper - lower, 10*ELIXIR_SCALE);
        f[11] = clampf(float(own.elixir - estimate) / (10*ELIXIR_SCALE), -1.f, 1.f);
        f[12] = (self ? tw.r_crowns : tw.b_crowns) / 3.f;
        f[13] = (self ? tw.b_crowns : tw.r_crowns) / 3.f;
        f[14] = self ? tw.r_k_awake : tw.b_k_awake;
        f[15] = self ? tw.b_k_awake : tw.r_k_awake;
        const TowerSlots towers(tw);
        int lowest[2]{};
        for (int i = 0; i < 6; ++i) {
            const int world = self_tower_to_world_idx(self, i);
            const int slot = towers.slot[world];
            if (slot >= 0) {
                const auto& c = st.characters[slot];
                if (c.alive && c.is_tower && c.has_hit_points && c.hp.hit_points > 0) {
                    const int life = c.hp.hit_points;
                    w[179+i] = unsigned(life);
                    int& low = lowest[i/3];
                    if (!low || low > life) low = life;
                    f[16+i] = float(life) / std::max(1, c.hp.maximum);
                    f[22+i] = life / 5000.f;
                }
            }
            if (!ghost) continue;
            f[28+i] = ghost->tower_dmg_20[world] / 2000.f;
            f[34+i] = ghost->tower_dmg_60[world] / 2000.f;
            if (i % 3 != 2) {
                const int k = i - i/3;
                f[46+k] = eta(ghost->first_hit_tick[world]);
                f[50+k] = ghost->inflight_spell_dmg_world[world - world/3] / 1000.f;
            }
        }
        f[40] = lowest[0] && lowest[1] ? clampf((lowest[0] - lowest[1]) / 1000.f, -3.f, 3.f) : 0.f;
        // Match time, not a post-reset step counter. The engine includes
        // opening command lockout in its own (normal + overtime) sections.
        const int clock = timeline.frozen ? timeline.frozen_time_ms : timeline.time_ms;
        f[41] = st.match.tiebreak_ms > 0 ? 0.f : norm(300000 - clock, 300000);
        f[42] = norm(timeline.rate_length_ms - timeline.rate_elapsed_ms, 60000, 2);
        f[43] = ghost ? ghost->flight_king[self] / 1000.f : 0.f;
        f[44] = ghost ? ghost->flight_king[opp] / 1000.f : 0.f;
        f[45] = std::max(0, own.production_stop_ms) / 2000.f;
        f[54] = norm(st.tick, 6000, 1.5f);
        f[55] = deck.is_modern != 0;
        f[56] = seat.env.has_played[self];
        f[57] = ledger.last_opp_deploy_counter > 0 || ledger.opp_recent_count > 0;
        for (int i = 0; i < 2; ++i) {
            f[58+i] = norm(collectors[i], 4);
            f[60+i] = norm(troops[i], 20, 2);
            f[62+i] = norm(hp[i], 10000, 3);
        }
        if (!seat.board) for (int j : {16,19,22,25,28,31,34,37,46,48,50,52})
            if (f[j] > f[j+1]) std::swap(f[j], f[j+1]);
        if (seat.strict) {
            std::fill(f.begin()+7, f.begin()+12, 0.f);
            std::fill(f.begin()+28, f.begin()+41, 0.f);
            std::fill(f.begin()+42, f.begin()+54, 0.f);
            std::fill(f.begin()+56, f.end(), 0.f);
        }
        token(0, 1792, f);
    }

    void deck_meta() noexcept {
        const auto& history = seat.env.history;
        const auto& ms = st.match.sides[self];
        Features f{};
        f[0] = tower_id(self) / 256.f;
        f[1] = tower_id(opp) / 256.f;
        std::array<std::array<int,2>, 8> own{};
        int total = 0;
        for (int i = 0; i < 8; ++i) {
            const int id = ct.map_table_card(ms.deck[i].card_id);
            own[i] = {id, ms.slot_flags[i]};
            total += ct.v2_card_cost[id];
        }
        std::sort(own.begin(), own.end());
        for (int i = 0; i < 8; ++i) {
            f[2+i] = own[i][0] / 256.f;
            f[10+i] = own[i][1] / 2.f;
        }
        f[18] = total / 80.f;
        f[19] = ledger.opp_cycle_count / 8.f;
        for (int i = 0; i < 2; ++i) {
            const int owner = self ^ i;
            f[20+i] = history.plays[owner] / 128.f;
            f[22+i] = history.spent[owner] / 256.f;
            const int k = 179 + 3*i;
            const int lost = history.start_hp[owner] - int(w[k] + w[k+1] + w[k+2]);
            f[24+i] = std::max(0, lost) / 20000.f;
        }
        for (int i = 0; i < 6; ++i) f[26+i] = overflow[i] / 128.f;
        f[32] = w[185] / 8.f;
        f[33] = w[185] > 4;
        f[34] = (seat.drop ? 0 : seat.horizon) / 120.f;
        f[35] = ghost != nullptr;
        f[36] = seat.ability && !seat.drop;
        f[37] = seat.idle / 2.f;
        f[38] = ghost_fault;
        if (seat.strict) std::fill(f.begin()+19, f.end(), 0.f);
        token(23, 1793, f);
    }

    void private_global() noexcept {
        const auto& own = st.match.sides[self];
        const auto& other = st.match.sides[opp];
        Features f{};
        f[0] = norm(other.elixir, 10*ELIXIR_SCALE);
        f[1] = clampf(float(own.elixir - other.elixir) / (10 * ELIXIR_SCALE), -1.f, 1.f);
        f[2] = norm(eng.free_elixir_units(st, opp), 10*ELIXIR_SCALE);
        f[3] = norm(eng.promised_elixir(st, opp), 10);
        f[4] = clampf(float(ledger.est_opp_elixir_units - other.elixir) / (10 * ELIXIR_SCALE), -1.f, 1.f);
        f[5] = norm(other.hand.cooldown_ms, 1000, 2);
        f[6] = clampf(float(own.spent - other.spent) / (100 * ELIXIR_SCALE), -2.f, 2.f);
        f[7] = clampf(float(own.wasted - other.wasted) / (10 * ELIXIR_SCALE), -2.f, 2.f);
        if (ghost && seat.god && seat.god->ran) {
            for (int i = 0; i < 6; ++i) {
                const int world = self_tower_to_world_idx(self, i);
                f[8+i] = (seat.god->tower_dmg_20[world] - ghost->tower_dmg_20[world]) / 2000.f;
                f[14+i] = (seat.god->tower_dmg_60[world] - ghost->tower_dmg_60[world]) / 2000.f;
            }
            for (int j : {8,11,14,17})
                if (f[j] > f[j+1]) std::swap(f[j], f[j+1]);
            f[29] = 1;
        }
        pending(opp, &f);
        f[30] = float(std::min(15, 16 * std::clamp(other.elixir, 0, 100000) / 100000));
        token(100, 1794, f);
    }
