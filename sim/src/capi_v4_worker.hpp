// Private interface to the schema 4.2 writer and oracle. Invoked from the
// same work item as the transition. There is no nested execution pool.
struct SeatV4 {
    const CrSimV2Tables& ct;
    BattleEngine& eng;
    EnvInstanceV2& env;
    BattleState& ab_scratch;
    int side;
    const TowerReadout& tw;
    const MaskEntity* masks;
    int mask_n;
    uint64_t topo_hash;
    const WorldPhysGhostRollout* ghost;
    const GodGhostWorldResult* god;
    bool ability, priv, drop;
    int horizon, idle;
    uint32_t* w;
    uint8_t fault = 0;
    int overflow = 0;
    bool strict = false;
    bool board = false;
    bool visible_age = false;
};

#include "oracle_v4.hpp"
#include "pack_v4.hpp"

struct alignas(64) RowStatsV4 {
    int64_t nz = 0, sat = 0, tiles = 0, cards = 0, overflow = 0, sentinel_word = 0;
    uint8_t fault = 0;
};

constexpr size_t core_v4 = CRSIM_V4_STRIDE_U32;
constexpr size_t dense_v4 = CRSIM_V4_ORACLE_U32_SEAT;
constexpr size_t card_v4 = CRSIM_V4_ORACLE_U32_CARD;
static_assert(dense_v4 == 4 * card_v4 && card_v4 == 4 * CRSIM_V2_N_TILES);

inline size_t row_v4(const CrSimV4Out& out, size_t i, size_t s) noexcept {
    if (!out.layout) return s * out.n_env + i;
    const size_t e = out.n_env / out.n_chip;
    if (out.layout == 2) s ^= out.first_side[i];
    return (2 * (i / e) + s) * e + i % e;
}
inline int first_v4(const CrSimV4Out& out, size_t i) noexcept {
    return out.layout == 2 ? out.first_side[i] : 0;
}
inline bool drop_v4(const CrSimV4Out& out, size_t i, size_t s) noexcept {
    return (out.flags & 16u) && out.first_side[size_t(out.n_env) + 2*i + s];
}
inline void init_v4(uint32_t* w, uint32_t* oracle) noexcept {
    std::fill_n(w, core_v4, 0u);
    std::fill(w + 192, w + 384, UINT32_MAX);
    if (oracle) std::fill_n(oracle, dense_v4, 0u);
}
inline void clear_v4_buffers(const CrSimV4Out& out, size_t i, int s) noexcept {
    const size_t r = row_v4(out, i, s);
    init_v4(out.packed_u32 + r * core_v4, out.oracle_mode ? out.oracle_u32 + r * dense_v4 : nullptr);
}
inline bool eligible_v4(const uint32_t* w, int h) noexcept {
    return (w[1 + h] & (1u << 16)) && (w[176] & (1u << h));
}
inline bool sentinel_legal_v4(const CrSimV4Out& o, const uint32_t* w) noexcept {
    return eligible_v4(w, o.sentinel_card) &&
        ((w[104 + 18 * o.sentinel_card + (o.sentinel_tile >> 5)] >> (o.sentinel_tile & 31)) & 1u);
}

struct BoardV4 {
    TowerReadout tw{};
    MaskEntity masks[MAX_ENTITIES];
    int mask_n;
    uint64_t topo_hash;

    BoardV4(BattleEngine& eng, const BattleState& st) noexcept {
        read_detailed_towers(eng, st, tw);
        mask_n = eng.collect_mask_entities_readonly(st, masks, MAX_ENTITIES);
        topo_hash = compute_deploy_topo_hash(masks, mask_n);
    }
};

// A sentinel is a diagnostic alteration of a single legal effect byte.
// Its post-step legality is preflighted on a cloned row, before dispatch.
inline bool sentinel_preflight_v4(const CrSimV2Tables& ct, WorkerWorkspaceV2& ws,
                                  EnvInstanceV2& trial, const CrSimV4Out& out) {
    alignas(64) uint32_t w[core_v4];
    init_v4(w, nullptr);
    BoardV4 b(*ws.engine, trial.state);
    SeatV4 v{ct, *ws.engine, trial, *ws.ghost_scratch[1], first_v4(out, out.sentinel_env),
             b.tw, b.masks, b.mask_n, b.topo_hash, nullptr, nullptr, false, false, false, 0, 0, w};
    pack_v4(v);
    return !v.fault && sentinel_legal_v4(out, w);
}

inline bool private_pending_v4(const BattleState& st, int side) noexcept {
    if (has_unexecuted_cmd_for_side(st, side)) return true;
    for (const auto& slot : st.champion_slots[side])
        if (slot.active && slot.state == champion_button_state::PENDING) return true;
    return false;
}

inline bool baseline30_v4(BattleEngine& eng, const BattleState& st, int side) {
    for (int k = 0; k < 2; ++k) {
        if (!st.champion_slots[side][k].active) continue;
        const int id = eng.champion_unit_id(st, side, k);
        if (id != INVALID_ENTITY_ID && eng.try_ability(st, side, id).given()) return true;
    }
    return false;
}

inline void write_seat_v4(SeatV4& v, BattleState& scratch, WorldGhostSnapshot* trace,
                          uint32_t* oracle, RowStatsV4& stats, bool collect_stats,
                          const CrSimV4Out* sentinel) {
    const auto& st = v.env.state;
    init_v4(v.w, nullptr);
    WorldPhysGhostRollout roll;
    if (v.horizon && !v.ghost) {
        const bool baseline30 = v.ability && baseline30_v4(v.eng, st, v.side);
        // Use exactly the same root as the shared path even when only the
        // opponent has a pending order or is dropped. This must be local to
        // the observing seat, including in the standalone battle API.
        const bool scrub = !private_pending_v4(st, v.side);
        run_phys_ghost_rollout(v.ct, v.eng, st, scratch, v.tw, v.side, scrub, false,
                               roll, false, v.horizon, v.idle, baseline30, trace);
        if (roll.fault) roll.valid = false;
        v.ghost = &roll;
    }
    if (v.ghost && v.ghost->fault) v.fault |= 2;
    pack_v4(v);
    stats.overflow += v.overflow;
    stats.fault |= v.fault;

    // Invalid cards cannot donate a mask or leak a stale oracle row.
    for (int h = 0; h < 4; ++h) {
        int count = 0;
        for (int k = 0; k < 18; ++k) count += __builtin_popcount(v.w[104 + 18*h + k]);
        const bool legal = (v.w[176] & (1u << h)) != 0;
        if (legal != (count != 0) || (legal && !eligible_v4(v.w, h))) {
            stats.fault |= 4;
            v.w[176] &= ~(1u << h);
            std::fill_n(v.w + 104 + 18*h, 18, 0u);
            continue;
        }
        stats.cards += legal;
        stats.tiles += count;
    }
    if (!oracle) return;
    // The active path below initializes the complete H1 row in oracle_v4.
    if (!(v.w[176] & 15u)) {
        std::fill_n(oracle, dense_v4, 0u);
        return;
    }

    // Reconstruct the very same public root even after a God or ability
    // rollout reused scratch. No fresh engine ticks are executed here.
    sanitize_for_public_ghost(st, v.ab_scratch, v.side, false);
    // The oracle is never allowed to read the privileged slice, even
    // accidentally through a transitive helper.
    alignas(64) uint32_t clean[core_v4];
    const uint32_t* pub = v.w;
    if (v.priv) {
        std::copy_n(v.w, 3200, clean);
        std::fill_n(clean + 88, 16, 0u);
        std::fill_n(clean + 368, 16, UINT32_MAX);
        std::fill_n(clean + 3200, 512, 0u);
        pub = clean;
    }
    try {
        oracle_v4(v.ct, v.eng, v.ab_scratch, scratch, v.ghost && v.ghost->valid ? v.ghost : nullptr,
                  v.side, pub, oracle, v.env.history);
    } catch (...) {
        std::fill_n(oracle, dense_v4, 0u);
        stats.fault |= 4;
        return;
    }
    if (sentinel) {
        if (!sentinel_legal_v4(*sentinel, v.w)) stats.fault |= 4;
        else {
            uint32_t& word = oracle[sentinel->sentinel_card * card_v4 + 4 * sentinel->sentinel_tile];
            word = (word & 0xffffff00u) | uint32_t(sentinel->sentinel_q0);
            stats.sentinel_word = word;
        }
    }
    if (!collect_stats) return;
    for (int h = 0; h < 4; ++h) {
        if (!eligible_v4(v.w, h)) continue;
        const auto* bytes = reinterpret_cast<const unsigned char*>(oracle + h * card_v4);
        int nz = 0, sat = 0;
        for (size_t k = 0; k < card_v4 * sizeof(uint32_t); ++k) {
            nz += bytes[k] != 0;
            sat += bytes[k] == 127 || bytes[k] == 129;
        }
        stats.nz += nz;
        stats.sat += sat;
    }
}

inline void write_row_v4(const CrSimV2Tables& ct, WorkerWorkspaceV2& ws, EnvInstanceV2& env, int i,
                         const CrSimV4Out& out, RowStatsV4& stats, int horizon, int idle,
                         bool ability, bool god, bool enable_shared) {
    auto& eng = *ws.engine;
    const auto& st = env.state;
    const bool priv = (out.flags & 1u) != 0;
    const bool strict = out.flags & CRSIM_V4_STRICT_HUMAN;
    if (strict) horizon = 0;
    BoardV4 board(eng, st);
    bool need_god[2]{};
    GodGhostWorldResult gr{};
    if (priv && god && horizon) {
        for (int s = 0; s < 2; ++s)
            need_god[s] = !drop_v4(out, i, s) && has_unexecuted_cmd_for_side(st, 1 - s);
        if (need_god[0] || need_god[1])
            run_god_ghost_world(eng, st, *ws.ghost_scratch[0], gr, board.tw, horizon);
    }
    // Both active seats have the row horizon. Neither pack_v4 nor the
    // per-seat oracle overwrites the worker's read-only world trace.
    WorldPhysGhostRollout shared;
    const bool reuse = enable_shared && horizon && !drop_v4(out, i, 0) && !drop_v4(out, i, 1)
        && !private_pending_v4(st, 0) && !private_pending_v4(st, 1);
    if (reuse) {
        const bool baseline30 = ability && (baseline30_v4(eng, st, 0) || baseline30_v4(eng, st, 1));
        run_phys_ghost_rollout(ct, eng, st, *ws.ghost_scratch[0], board.tw, 0, true, true,
                               shared, false, horizon, idle, baseline30, ws.trace.get());
        if (shared.fault) shared.valid = false;
    }
    for (int s = 0; s < 2; ++s) {
        const size_t r = row_v4(out, i, s);
        const bool drop = drop_v4(out, i, s);
        const int h = drop ? 0 : horizon;
        const bool inject = out.sentinel_env == i && s == first_v4(out, i);
        if (strict) {
            // WAITING buildings must not change either the mask or hand f[3].
            board.mask_n = eng.collect_mask_entities_readonly(st, board.masks, MAX_ENTITIES, s);
            board.topo_hash = compute_deploy_topo_hash(board.masks, board.mask_n);
        }
        SeatV4 v{ct, eng, env, *ws.ghost_scratch[1], s, board.tw, board.masks, board.mask_n,
                 board.topo_hash, reuse ? &shared : nullptr, need_god[s] ? &gr : nullptr,
                 ability && h != 0, priv, drop, h, idle, out.packed_u32 + r * core_v4};
        v.strict = strict;
        v.board = (out.flags & CRSIM_V4_BOARD) != 0;
        v.visible_age = (out.flags & CRSIM_V4_VISIBLE_AGE) != 0;
        write_seat_v4(v, *ws.ghost_scratch[0], ws.trace.get(),
                      out.oracle_mode ? out.oracle_u32 + r * dense_v4 : nullptr,
                      stats, out.out_stats != nullptr, inject ? &out : nullptr);
    }
    if (out.fault) out.fault[i] |= stats.fault;
}
