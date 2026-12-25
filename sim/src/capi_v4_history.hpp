// Included by sim_capi_v2.cpp, after the *unchanged* observer_ledger_v3.hpp.
// This observer only sees public board callbacks. Submitted orders stay on
// the owner side of EnvInstanceV2 until a visible deployment or cast occurs.

#include "board_history.hpp"

struct SourceV4 {
    int id = INVALID_ENTITY_ID;
    int vid = 0, side = 0, deploy = -1, ordinal = 0, wave = 0;
    int tick = 0, x = 0, y = 0, cost = 0, count = 0;
};

struct SkillV4 {
    int vid = 0, deploy = -1, left = 0, used = 0;
    int cooldown_ms = 0, full_ms = 0, max_charges = 0;
    int base = 0, row = -1;
    bool present = false;
};

struct HistoryV4 {
    BoardHistory view[2]{};
    int plays[2]{}, spent[2]{}, start_hp[2]{};
    int recent_xy[2][16][2]{}, cycle_xy[2][125][2]{};
    SkillV4 skills[2][MAX_DECK_SIZE]{};

    // Indexed by the public deployment counter. Check the high bits too:
    // a re-used slot must never bind a stale or unknown creator.
    struct Cast {
        int index = -1, vid = 0, tick = 0, x = 0, y = 0, cost = 0, base = 0;
        int member = 0, missiles = 0, per_wave = 1, waves = 1, living = 0;
    } casts[2][256]{};
    SourceV4 sources[MAX_ENTITIES]{};
    uint8_t active[256]{};
    int nlive = 0;

    void reset(const BattleEngine& eng, const BattleState& st) noexcept {
        *this = HistoryV4{};
        TowerReadout tw{};
        read_detailed_towers(eng, st, tw);
        start_hp[0] = int(tw.b_pl_hp + tw.b_pr_hp + tw.b_k_hp);
        start_hp[1] = int(tw.r_pl_hp + tw.r_pr_hp + tw.r_k_hp);
    }

    const SkillV4* skill(int s, int base) const noexcept {
        if (base > 0) for (const auto& sk : skills[s]) {
            if (sk.base == base && sk.vid) return &sk;
        }
        return nullptr;
    }
    const SourceV4* find(int id) const noexcept {
        for (uint8_t i = uint8_t(id); active[i]; ++i) {
            const auto& src = sources[active[i] - 1];
            if (src.id == id) return &src;
        }
        return nullptr;
    }
    void push(int s, int x, int y) noexcept {
        auto& pos = recent_xy[s];
        std::memmove(pos + 1, pos, 15 * sizeof(pos[0]));
        pos[0][0] = x;
        pos[0][1] = y;
    }
    SkillV4* bind_skill(const CrSimV2Tables& ct, int s, int idx, int ab) noexcept {
        if (ab < 0 || idx < 0) return nullptr;
        const auto& d = casts[s][idx & 255];
        if (d.index != idx || !d.base) return nullptr;
        SkillV4* p = nullptr;
        for (auto& sk : skills[s]) {
            if (sk.base == d.base) { p = &sk; break; }
            if (!p && !sk.vid) p = &sk;
        }
        if (!p || p->deploy > idx) return nullptr;
        if (p->deploy == idx && p->row == ab) return p;
        const auto& a = ct.tables.abilities[ab];
        *p = SkillV4{};
        p->base = d.base;
        p->vid = ct.map_ability_row(ab);
        p->row = ab;
        p->deploy = idx;
        p->left = p->max_charges = std::max(0, a.max_charges);
        p->full_ms = std::max(0, a.cooldown_ms);
        return p;
    }

    // Scan after the closing cleanup. Do not derive ownership from a unit
    // type: identical troops can be deployed by several different cards.
    void observe(const CrSimV2Tables& ct, const BattleState& st) noexcept {
        static_assert(BW_MAX_CHARACTERS + BW_MAX_PROJECTILES + BW_MAX_AREAS <= MAX_ENTITIES);
        for (int i = 0; i < 256; ++i) {
            if (!active[i]) continue;
            auto& old = sources[active[i] - 1];
            casts[old.side][old.deploy & 255].living = 0;
            active[i] = 0;
        }
        for (auto& ss : skills) for (auto& sk : ss) sk.present = false;
        nlive = 0;
        for (int i = 0; i < st.holder.live_count; ++i) {
            const auto& er = st.holder.live[i];
            int s, dep, slot;
            if (er.kind == KIND_CHARACTER) {
                const auto& c = st.characters[er.slot];
                if (!c.alive || c.is_tower) continue;
                slot = er.slot;
                s = c.side & 1;
                dep = c.cast_id >= 0 ? c.cast_id : c.deploy_index;
                if (!c.is_clone) {
                    const int ab = ct.tables.units[c.unit_id].ability_id;
                    if (ab >= 0 && ct.tables.abilities[ab].champion) {
                        if (auto* sk = bind_skill(ct, s, c.deploy_index, ab)) sk->present = true;
                    }
                }
            } else if (er.kind == KIND_PROJECTILE) {
                const auto& p = st.projectiles[er.slot].state;
                slot = BW_MAX_CHARACTERS + er.slot;
                s = p.side & 1;
                // A deflected projectile must not inherit an unrelated
                // deployment with the same index from the defending player.
                dep = p.deflections ? -1 : (p.cast_id >= 0 ? p.cast_id : p.deploy_index);
            } else if (er.kind == KIND_AREA_EFFECT) {
                const auto& a = st.areas[er.slot].state;
                slot = BW_MAX_CHARACTERS + BW_MAX_PROJECTILES + er.slot;
                s = a.side & 1;
                dep = a.cast_id;
            } else continue;
            if (dep < 0) continue;
            auto& d = casts[s][dep & 255];
            if (d.index != dep) continue;
            auto& v = sources[slot];
            if (v.id != er.id || v.side != s || v.deploy != dep) {
                v = {er.id, d.vid, s, dep, d.member++, 0, d.tick, d.x, d.y, d.cost, 0};
                if (er.kind == KIND_PROJECTILE)
                    v.wave = std::min(d.waves - 1, d.missiles++ / d.per_wave);
            }
            if (er.kind == KIND_CHARACTER) ++d.living;
            uint8_t k = uint8_t(er.id);
            while (active[k]) ++k;
            active[k] = uint8_t(slot + 1);
            ++nlive;
        }
        for (uint8_t k : active) {
            if (!k) continue;
            auto& src = sources[k - 1];
            src.count = casts[src.side][src.deploy & 255].living;
        }
        for (int s = 0; s < 2; ++s) for (auto& sk : skills[s]) {
            if (!sk.vid || sk.present) continue;
            sk = SkillV4{};
        }
    }
};

// Delegate the V3 ledger callbacks, in order and exactly once, then consume
// only newly visible events for metadata unavailable in the previous ABI.
struct PublicEventsV4 final : BoardObserver {
    PublicEvents v3;
    HistoryV4& history;
    uint64_t pause_bit;
    PublicEventsV4(const CrSimV2Tables& ct, PublicLedger* ledgers, HistoryV4& h,
                   const BattleState& st, const BattleEngine& eng) noexcept
        : v3(ct, ledgers, st.tick, st.holder, st.characters, eng.entity_flags().casting_ability),
          history(h), pause_bit(eng.entity_flags().ability_cooldown_paused) {
        for (auto& v : history.view) v.begin(st.tick + 1);
    }

    void flash(int s, int row, int x, int y) noexcept override {
        for (auto& v : history.view)
            v.trace({CRSIM_V2_ENT_AOE_OFFSET + row, s, x, y, BoardHistory::AREA | BoardHistory::FLASH, v.now});
    }
    void visible_death(const CharacterSlot& c) noexcept override {
        for (auto& v : history.view) {
            BoardHistory::Point p{CRSIM_V2_ENT_UNIT_OFFSET + c.unit_id, c.side & 1, c.x, c.y,
                                  BoardHistory::DEATH | (c.air ? BoardHistory::AIR : 0u), -1};
            const int i = BoardHistory::nearest(v.previous, v.size, p);
            if (i < 0) continue;
            // Mark the previous visible sample, never publish this callback.
            // A same-tick spawn and death near a surviving identical troop
            // must not create a trace. Distant matches are also unsafe.
            auto& seen = v.previous[i];
            const int64_t dx = seen.x - p.x, dy = seen.y - p.y;
            if (dx*dx + dy*dy <= 1000*1000) seen.flags |= BoardHistory::DEATH;
        }
    }

    void deploy(int s, int idx, int row, bool mirror, int x, int y) noexcept override {
        auto& t = v3.ledgers[1 - s];
        const int head = t.opp_recent_head;
        v3.deploy(s, idx, row, mirror, x, y);
        if (idx < 0 || t.opp_recent_head == head) return;
        const auto& card = v3.ct.tables.cards[row];
        const auto& ev = t.opp_recent[head];
        auto& d = history.casts[s][idx & 255];
        d = HistoryV4::Cast{};
        d.index = idx;
        d.vid = ev.v2_card_id;
        d.base = mirror ? kMirrorV2Id : v3.ct.v2_card_to_base[d.vid];
        d.tick = v3.now;
        d.x = x;
        d.y = y;
        d.cost = ev.cost;
        d.per_wave = std::max(1, card.multiple_projectiles);
        d.waves = std::max(1, card.projectile_waves);
        ++history.plays[s];
        history.spent[s] += d.cost;
        history.push(s, x, y);
        if (d.base > 0 && d.base <= 124) {
            history.cycle_xy[s][d.base][0] = x;
            history.cycle_xy[s][d.base][1] = y;
        }
        if (card.champion_unit_id >= 0)
            history.bind_skill(v3.ct, s, idx, v3.ct.tables.units[card.champion_unit_id].ability_id);
    }

    void cast(int s, int id, int idx, int uid, int x, int y) noexcept override {
        const auto& t = v3.ledgers[1 - s];
        const int head = t.opp_recent_head;
        v3.cast(s, id, idx, uid, x, y);
        if (t.opp_recent_head == head) return;
        const int ab = v3.ct.tables.units[uid].ability_id;
        const auto& a = v3.ct.tables.abilities[ab];
        history.push(s, x, y);
        history.spent[s] += a.mana_cost;
        auto* sk = history.bind_skill(v3.ct, s, idx, ab);
        if (!sk) return;
        sk->cooldown_ms = sk->full_ms;
        sk->left = std::max(0, sk->left - 1);
        ++sk->used;
    }

    void delivered(int s, int id, int idx) noexcept override {
        v3.delivered(s, id, idx);
    }
    // A delivery refund is immediate. Other refunds are booked by the
    // king controller at its next visit, not when the caster disappears
    // in closing cleanup. Follow the actual public ledger transitions,
    // including group handoffs, without looking at a private slot or
    // inferring the gross refund from the capped elixir balance.
    unsigned refundable(int s, bool on_delivery) const noexcept {
        static_assert(MAX_DECK_SIZE <= 32);
        unsigned mask = 0;
        const auto& casts = v3.ledgers[1 - s].casts;
        for (int i = 0; i < MAX_DECK_SIZE; ++i) {
            const auto& c = casts[i];
            if (c.active && c.on_delivery == on_delivery && c.window > 0 &&
                v3.ct.map_ability_row(c.ability)) mask |= 1u << i;
        }
        return mask;
    }
    void refunds(int s, unsigned mask, bool on_delivery) noexcept {
        const auto& casts = v3.ledgers[1 - s].casts;
        for (int i = 0; mask; ++i, mask >>= 1) {
            if (!(mask & 1u)) continue;
            const auto& c = casts[i];
            if (on_delivery ? !c.window : !c.active) history.spent[s] -= c.cost / ELIXIR_SCALE;
        }
    }
    void lost(int s, int id, int idx, int heir) noexcept override {
        const unsigned open = refundable(s, true);
        v3.lost(s, id, idx, heir);
        refunds(s, open, true);
    }
    void clock(int s, int bar, int draw) noexcept override {
        const unsigned open = refundable(s, false);
        v3.clock(s, bar, draw);
        refunds(s, open, false);
        for (auto& sk : history.skills[s]) {
            if (!sk.vid || sk.cooldown_ms <= 0) continue;
            bool paused = false;
            for (int i = 0; i < v3.board.live_count; ++i) {
                const auto& er = v3.board.live[i];
                if (er.kind != KIND_CHARACTER) continue;
                const auto& c = v3.units[er.slot];
                if ((c.side & 1) != s || c.deploy_index != sk.deploy || c.is_clone) continue;
                paused |= (c.flags & pause_bit) != 0;
            }
            if (!paused) sk.cooldown_ms = std::max(0, sk.cooldown_ms - TICK_MS);
        }
    }
    void harvest(int s, int uid) noexcept override { v3.harvest(s, uid); }
    void death(int s, int uid, bool own) noexcept override { v3.death(s, uid, own); }
    void finish(const BattleState& st) noexcept {
        v3.finish(1);
        v3.finish(0);
        history.observe(v3.ct, st);
        for (int s = 0; s < 2; ++s) history.view[s].observe(st, s);
    }
};
