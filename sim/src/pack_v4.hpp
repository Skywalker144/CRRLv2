// Schema 4.2. Included by sim_capi_v2.cpp in its private namespace.
// No intermediate obs_v3: clipping, 37-row selection and BF16 conversion
// would all lose information that is required in the V4 wire format.
#pragma once

namespace pack42 {
using Features = std::array<float, 64>;
constexpr uint32_t INVALID_XY = 0xffffffffu;
constexpr unsigned VALID = 1u << 16;
static_assert(ELIXIR_SCALE == 10000 && ARENA_W == 18000 && ARENA_H == 32000);

struct Position {
    int x = 0, y = 0;
    bool present = false;

    bool ok() const noexcept {
        return present && unsigned(x) <= ARENA_W && unsigned(y) <= ARENA_H;
    }
    uint32_t word() const noexcept {
        return ok() ? unsigned(x) | (unsigned(y) << 16) : INVALID_XY;
    }
    uint32_t flags(int shift = 17) const noexcept {
        return ok() ? (1u | (unsigned(x > 9000) << 1)) << shift : 0u;
    }
    void write(Features& f, int col) const noexcept {
        f[col] = ok() ? std::abs(x - 9000) / 9000.f : 0.f;
        f[col+1] = ok() ? y / 32000.f : 0.f;
    }
};

inline float norm(float x, float denom, float hi = 1.f) noexcept {
    return denom > 0.f ? clampf(x / denom, 0.f, hi) : 0.f;
}
inline float eta(int ticks) noexcept {
    return ticks > 0 ? 1.f - norm(ticks, 120) : 0.f;
}

struct Writer {
    SeatV4& seat;
    const CrSimV2Tables& ct;
    const GameTables& tbl;
    BattleEngine& eng;
    const BattleState& st;
    const int self, opp;
    const PublicLedger& ledger;
    const WorldPhysGhostRollout* ghost;
    uint32_t* w;
    const bool active;
    bool ghost_fault;
    int overflow[6]{};
    int collectors[2]{}, troops[2]{}, hp[2]{};

    explicit Writer(SeatV4& v) noexcept :
        seat(v), ct(v.ct), tbl(v.ct.tables), eng(v.eng), st(v.env.state),
        self(v.side), opp(self ^ 1), ledger(v.env.causal[self]),
        ghost(v.horizon > 0 && !v.drop && v.ghost && v.ghost->valid ? v.ghost : nullptr),
        w(v.w), active(st.has_match && !st.match.ended && st.tick >= st.match.start_cooldown_ticks),
        ghost_fault(!v.drop && v.horizon > 0 && !ghost) {}

    Position position(int x, int y) const noexcept {
        if (self) return {ARENA_W - x, ARENA_H - y, true};
        return {x, y, true};
    }
    int tower_id(int side) const noexcept {
        return CRSIM_V2_CARD_TOWER_OFFSET +
               (side ? seat.env.red_tower_troop_idx : seat.env.blue_tower_troop_idx);
    }
    int level(int side) const noexcept {
        return side ? seat.env.red_card_level : seat.env.blue_card_level;
    }
    const CharacterSlot* character(int id) const noexcept {
        if (id == INVALID_ENTITY_ID) return nullptr;
        auto end = st.holder.live + st.holder.live_count;
        auto it = std::lower_bound(st.holder.live, end, id,
            [](const EntityRef& r, int target) { return r.id < target; });
        if (it == end || it->id != id || it->kind != KIND_CHARACTER) return nullptr;
        const auto& c = st.characters[it->slot];
        return c.alive ? &c : nullptr;
    }

    uint32_t half(float value) noexcept {
        if (value == 0) return 0; // canonicalize both signs
        if (!std::isfinite(value)) {
            seat.fault |= 2;
            return 0;
        }
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        const uint32_t b = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
        if ((b & 0x7f80u) == 0x7f80u) {
            seat.fault |= 2;
            return 0;
        }
        return (b & 0x7fffu) ? b : 0;
    }
    void token(int t, int id, const Features& f, unsigned flags = 0) noexcept {
        const bool valid_id = (t == 0 && id == 1792) || (t == 23 && id == 1793) ||
            (t == 100 && id == 1794) ||
            (t >= 40 && t < 88 ? id >= 257 && id <= 1703 : id >= 1 && id <= 224);
        if (!valid_id) {
            seat.fault |= 2;
            return;
        }
        w[t] = unsigned(id) | VALID | flags;
        for (int i = 0; i < 32; ++i) {
            w[384 + 32*t + i] = half(f[2*i]) | (half(f[2*i+1]) << 16);
        }
    }
    void aux(int t, int word, int id, Features& f, int col, Position p) noexcept {
        p.write(f, col);
        w[word] = p.word();
        token(t, id, f, p.flags());
    }

    struct Card {
        int id = 0, base = 0, form = 0, row = INVALID_ROW_INDEX;
        int cost = 0, lvl = 0, count = 0, cycles = 0;
        bool evo = false, ready = false, hero = false, high = false;
        bool mirror() const noexcept { return form == CRSIM_V2_FORM_MIRRORED; }
        bool valid() const noexcept { return row >= 0 && id >= 1 && id < CRSIM_V2_CARD_ABILITY_OFFSET; }
        int descriptor() const noexcept {
            if (!valid()) return 0;
            return (id == kMergeMaidenV2Id ? 256 + int(high) : id) + (mirror() ? 258 : 0);
        }
    };

    Card resolve(int owner, int index, int promised) const noexcept {
        const auto& ms = st.match.sides[owner];
        const auto& mc = ms.deck[index];
        Card r{};
        r.lvl = level(owner);
        r.evo = (ms.slot_flags[index] & SLOT_FLAG_EVOLUTION) != 0;
        r.hero = (ms.slot_flags[index] & SLOT_FLAG_HERO) != 0;
        r.count = ms.evolution_counts[index];
        r.base = ct.map_table_card(mc.card_id);
        const auto item = st.match.item(owner, index);
        MatchCardRef evo{};
        if (r.evo && mc.find_form(MatchCard::EVO_FORM, evo)) {
            r.cycles = std::max(1, evo.dark_elixir_cost);
            r.ready = item.field == EVO_FIELD_EVOLVED;
        }
        if (mc.mirror) {
            const auto mi = st.match.mirror_item(owner, index, r.lvl);
            r.base = r.id = kMirrorV2Id;
            r.form = CRSIM_V2_FORM_MIRRORED;
            if (mi.valid && mi.has_repeats && mi.repeats.valid && mi.repeats.card_id >= 0) {
                r.row = mi.repeats.card_id;
                r.id = ct.deployed_card(r.row);
                r.cost = mi.cost;
                r.lvl = mi.level_field + 1;
                r.high = r.id == kMergeMaidenV2Id && mi.repeats.cost >= 6;
            }
        } else if (mc.variant.valid) {
            const int opt = st.match.pick_option(owner, mc.card_id, promised);
            const auto vi = st.match.variant_item(owner, index, opt);
            r.base = r.id = kMergeMaidenV2Id;
            r.row = vi.valid ? vi.spell_id : mc.card_id;
            r.cost = vi.valid ? vi.cost : mc.cost;
            r.high = vi.valid && vi.cost >= 6;
        } else {
            const bool special = item.field == EVO_FIELD_EVOLVED || item.field == EVO_FIELD_HERO;
            r.row = special && item.spell.valid && item.spell.card_id >= 0 ? item.spell.card_id : mc.card_id;
            r.id = ct.map_table_card(r.row);
            r.cost = item.cost;
            r.form = ct.v2_card_form[r.id];
        }
        return r;
    }

    void cards(int owner) noexcept {
        const auto& ms = st.match.sides[owner];
        const auto& tracker = st.cmd_trackers[owner];
        const bool visible = owner == self;
        int sure = 0, drop = 0;
        tracker.promised_split(owner, st.tick, sure, drop);
        const float free = float(eng.free_elixir_units(st, owner)) / ELIXIR_SCALE;
        for (int i = 0; i < 4; ++i) {
            const int idx = ms.hand.slots[i];
            if (idx < 0 || idx >= ms.deck_size) continue;
            const Card r = resolve(owner, idx, sure);
            int row = INVALID_ROW_INDEX;
            const auto pg = eng.try_card(st, owner, i, level(owner), &row);
            if (row < 0) row = r.row;
            const bool even = r.valid() && row >= 0 && is_even_footprint_building(eng.deploy_card(row));
            const bool any = r.valid() && row >= 0 && eng.deploy_card(row).can_deploy_on_enemy_side;
            int n = 0;
            if (r.valid() && row >= 0) {
                const uint8_t* m = seat.env.mask_cache.get_or_compute(eng, owner, idx, row,
                    seat.topo_hash, seat.masks, seat.mask_n, n);
                n = 0;
                uint32_t bits[18]{};
                for (int t = 0; t < 576; ++t) {
                    if (!m[t] || (even && (t < 18 || t % 18 == 0))) continue;
                    bits[t >> 5] |= 1u << (t & 31);
                    ++n;
                }
                if (visible && active && pg.given() && n)
                    std::memcpy(w + 104 + 18*i, bits, sizeof(bits));
            }
            const bool legal = active && pg.given() && n > 0;
            if (visible) {
                w[176] |= unsigned(legal) << i;
                w[176] |= unsigned(even) << (8+i);
                const bool spell = r.valid() && ct.phys->desc[r.descriptor()][0] > .5f;
                w[176] |= unsigned(spell) << (12+i);
            }
            Features f{};
            f[0] = r.cost * .1f;
            f[1] = r.valid() && PlayerCommandTracker::covers(ms.whole_elixir(), r.cost, sure);
            f[2] = tracker.is_pending(owner, idx, st.tick);
            f[3] = n / 576.f;
            f[4] = clampf(r.cost - free, 0.f, 10.f) * .1f;
            f[5] = even;
            f[6] = any;
            f[7] = 1.f;
            f[8] = r.evo;
            f[9] = r.ready;
            f[10] = norm(r.count, r.cycles);
            f[11] = r.cycles > 0 ? norm(r.cycles - r.count, 2) : 0.f;
            f[12] = r.hero;
            f[13] = r.mirror() && r.valid();
            f[14] = f[13] ? physics_v4::level_ratio(ct, r.id, r.high, r.lvl) : 1.f;
            f[15] = r.id == kMergeMaidenV2Id;
            f[16] = r.high;
            f[17] = f[15] ? clampf((free - 6.f) * .1f, -1.f, 1.f) : 0.f;
            f[18] = ct.v2_card_is_champion[r.id] != 0;
            f[19] = legal;
            f[20] = r.form / 4.f;
            f[21] = r.lvl / 16.f;
            f[22] = r.base / 256.f;
            f[23] = r.valid();
            f[24] = f[13] && ct.v2_card_form[r.id] == CRSIM_V2_FORM_EVO;
            f[25] = f[10];
            token((visible ? 1 : 88) + i, r.id, f);
        }

        struct QueueEntry {
            int id = 0, form = 0;
            Features f{};
        };
        QueueEntry q[4]{};
        for (int i = 0; i < 4 && i < ms.hand.queue_size; ++i) {
            const int idx = ms.hand.queue[i];
            if (idx < 0 || idx >= ms.deck_size) continue;
            const Card r = resolve(owner, idx, sure);
            q[i].id = r.id;
            q[i].form = r.form;
            auto& f = q[i].f;
            if (!visible || i == 0) {
                f[0] = i / 3.f;
                f[2] = i == 0;
                f[3] = i == 0 && !seat.strict ? norm(ms.hand.cooldown_ms, 1000, 2) : 0.f;
            }
            f[1] = r.cost * .1f;
            f[4] = r.valid() && is_even_footprint_building(eng.deploy_card(r.row));
            f[5] = 1.f;
            f[6] = r.evo;
            f[7] = r.ready;
            f[8] = norm(r.count, r.cycles);
            f[9] = r.hero;
            f[10] = ct.v2_card_is_champion[r.id] != 0;
            f[11] = r.valid() && eng.deploy_card(r.row).can_deploy_on_enemy_side;
            f[12] = r.form / 4.f;
            f[13] = r.lvl / 16.f;
            if (seat.board) {
                f[14] = r.base / 256.f;
                f[15] = r.mirror() && r.valid();
            }
        }
        if (visible) {
            std::sort(q + 1, q + 4, [](const QueueEntry& a, const QueueEntry& b) {
                if (!a.id || !b.id) return a.id != 0;
                if (a.id != b.id) return a.id < b.id;
                if (a.form != b.form) return a.form < b.form;
                return a.f < b.f; // includes level and any future retained columns
            });
        }
        for (int i = 0; i < (seat.strict ? 1 : 4); ++i)
            if (q[i].id) token((visible ? 5 : 92) + i, q[i].id, q[i].f);
    }

#include "pack_v4_events.hpp"
#include "pack_v4_entities.hpp"
#include "pack_v4_global.hpp"
#include "pack_board.hpp"

    void write() {
        const auto& time = st.match.timeline;
        cards(self);
        abilities();
        w[177] = unsigned(st.tick);
        w[185] = unsigned(pending(self, nullptr));
        w[186] = unsigned(std::clamp(eng.free_elixir_units(st, self), 0, 10 * ELIXIR_SCALE));
        w[176] |= unsigned(w[186] >= 98000 && !w[185]) << 16;
        w[176] |= unsigned(w[186] >= 75000 && !w[185] && (w[176] & 15u)) << 17;
        w[176] |= unsigned(seat.drop) << 18;
        w[176] |= unsigned(w[186] >= 96500 && (w[176] & 63u)) << 19;
        w[178] = unsigned(time.overtime()) | (unsigned(st.match.tiebreak_ms > 0) << 1)
               | (unsigned(ghost != nullptr) << 2) | (unsigned(seat.ability && !seat.drop) << 3)
               | (unsigned(seat.idle) << 4) | (unsigned(seat.drop ? 0 : seat.horizon) << 8)
               | (unsigned(ghost_fault) << 16);
        if (ghost_fault) seat.fault |= 2;
        if (seat.strict) {
            w[176] &= 0xffffu; // no mana-threshold flags
            w[178] = (w[178] & 3u) | (1u << 20); // native strict selection marker
            std::fill(w + 366, w + 384, 0u);
        } else opponent_history();
        if (seat.visible_age && seat.strict && !seat.board) w[187] = 0x56495301u;
        if (!seat.board) entities();
        global();
        if (seat.board) board_entities();
        deck_meta();
        if (seat.priv) {
            cards(opp);
            private_global();
        }
    }
};
} // namespace pack42

inline void pack_v4(SeatV4& v) {
    pack42::Writer(v).write();
}
