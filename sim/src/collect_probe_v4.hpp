// Optional training diagnostics in a separate DSO. No extra main-library exports.
// A capture call reads the quiescent VecEnv; the async task gets only sanitized
// copies plus an independent engine and tables owned by this helper library.
#pragma once

#ifndef CRSIM_PROBE_ENGINE_HASH
#error Build the main library and use build_collect_probe_v4
#endif
#define CRSIM_PROBE_STR0(x) #x
#define CRSIM_PROBE_STR(x) CRSIM_PROBE_STR0(x)

namespace {
struct ProbeRoot {
    BattleState root{};
    HistoryV4 history{};
    int side = 0, hand = 0, candidate = 0, alternative = 0, level = 11;
};

struct ProbeBatch {
    const CrSimV2Tables& tables;
    std::vector<ProbeRoot> roots;
    std::unique_ptr<BattleEngine> eng;
    explicit ProbeBatch(const CrSimV2Tables& tbl)
        : tables(tbl), eng(std::make_unique<BattleEngine>(tbl.tables, tbl.compiled)) {}
};

// Only root identities are scored. A slot reused by a spawn is not its
// predecessor. Report positive HP+shield deltas over the WAIT control by
// class, plus net tower trade and activated kings, as separate measurements.
int remaining(const BattleState& st, int id) {
    for (int i = 0; i < st.holder.live_count; ++i) {
        const auto& er = st.holder.live[i];
        if (er.kind == KIND_CHARACTER && er.id == id) {
            const auto& c = st.characters[er.slot];
            return c.alive && c.has_hit_points ?
                std::max(0, c.hp.hit_points) + std::max(0, c.hp.shield) : 0;
        }
    }
    return 0;
}

void compare(const BattleEngine& eng, const ProbeRoot& src, const BattleState& wait,
             const BattleState& test, int32_t* out) {
    for (int i = 0; i < src.root.holder.live_count; ++i) {
        const auto& er = src.root.holder.live[i];
        if (er.kind != KIND_CHARACTER) continue;
        const auto& c = src.root.characters[er.slot];
        const int delta = remaining(wait, er.id) - remaining(test, er.id);
        const bool own = (c.side & 1) == src.side;
        if (!own) out[c.is_tower ? 1 : c.building ? 2 : 0] += std::max(0, delta);
        if (c.is_tower) out[3] += own ? -delta : delta;
    }
    TowerReadout before{}, after{};
    read_detailed_towers(eng, wait, before);
    read_detailed_towers(eng, test, after);
    out[4] = src.side ? after.r_k_awake - before.r_k_awake : after.b_k_awake - before.b_k_awake;
    out[5] = src.side ? after.b_k_awake - before.b_k_awake : after.r_k_awake - before.r_k_awake;
}

// Each still-identifiable enemy at the public root is one possible target.
// Damage on a post-action summon never acquires a pre-action identity. Compare
// the unquantized forecast to the incremental HP+shield difference vs WAIT.
void score_hits(const ProbeRoot& p, const effects_v4::Trace& trace, int tick,
                const BattleState& wait, const BattleState& test, int32_t* out) {
    for (int i = 0; i < p.root.holder.live_count; ++i) {
        const auto& er = p.root.holder.live[i];
        if (er.kind != KIND_CHARACTER || (p.root.characters[er.slot].side & 1) == p.side)
            continue;
        int forecast = 0;
        for (const auto& h : trace.hits)
            if (h.target == er.id && h.t <= tick) forecast += h.amount;
        const int truth = std::max(0, remaining(wait, er.id) - remaining(test, er.id));
        out[0] += forecast > 0 && truth > 0;
        out[1] += forecast > 0 || truth > 0;
        out[2] += forecast > 0 && truth == 0;
        out[3] += truth;
        out[4] += forecast;
    }
}
} // namespace

extern "C" CRSIM_V2_API const char* collect_probe_main_digest() noexcept {
    return CRSIM_PROBE_STR(CRSIM_PROBE_ENGINE_HASH);
}

extern "C" CRSIM_V2_API void* collect_probe_capture(
        const CrSimV2Tables* helper_tables, const CrSimV2VecEnv* vec,
        const int32_t* requests, int32_t n) noexcept {
    // Called exclusively by the producer between wait_step and step_async.
    // No shared mutex, vector, allocator or pointer from the producer DSO
    // is mutated, released or retained by the helper.
    if (!helper_tables || !vec || !requests || n < 1 || n > 2 * vec->num_envs) return nullptr;
    try {
        auto batch = std::make_unique<ProbeBatch>(*helper_tables);
        batch->roots.resize(n);
        for (int i = 0; i < n; ++i) {
            auto& p = batch->roots[i];
            const int32_t* q = requests + 5 * i;
            if (q[0] < 0 || q[0] >= vec->num_envs || unsigned(q[1]) > 1 ||
                unsigned(q[2]) >= 4 || unsigned(q[3]) >= 576 || unsigned(q[4]) >= 576)
                return nullptr;
            const auto& row = vec->envs[q[0]];
            p.side = q[1];
            p.hand = q[2];
            p.candidate = q[3];
            p.alternative = q[4];
            p.level = p.side ? row.red_card_level : row.blue_card_level;
            p.history = row.history;
            sanitize_for_public_ghost(row.state, p.root, p.side, false);
            // Same detached-view rule as EnvInstanceV2::clone_to. The next
            // BattleStepContext rebuilds these from the persistent IDs.
            for (auto& slot : p.root.characters) {
                auto& targeting = slot.targeting;
                targeting.owner = nullptr;
                targeting.reference = nullptr;
                targeting.previous_reference = nullptr;
                targeting.reference_listener = nullptr;
                targeting.reference_listener_ctx = nullptr;
            }
        }
        return batch.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" CRSIM_V2_API void collect_probe_discard(void* raw) noexcept {
    delete static_cast<ProbeBatch*>(raw);
}

// Consume the snapshot even on error. [status, A*6, B*6, hits60*5, hitsH*5]
extern "C" CRSIM_V2_API int32_t collect_probe_run_trace(
        void* raw, int32_t horizon, int32_t* result, int32_t n,
        const uint32_t* packets, int32_t ghost) noexcept {
    std::unique_ptr<ProbeBatch> batch(static_cast<ProbeBatch*>(raw));
    if (!batch || !result || n < 1 || n != int(batch->roots.size()) ||
        horizon < 120 || horizon > 512 || !packets || ghost < 0 || ghost > 120) return -1;
    try {
        auto wait = std::make_unique<BattleState>();
        auto test = std::make_unique<BattleState>();
        auto& eng = *batch->eng;
        auto baseline60 = std::make_unique<BattleState>();
        auto snapshots = std::make_unique<WorldGhostSnapshot[]>(25);
        for (int i = 0; i < n; ++i) {
            auto& p = batch->roots[i];
            int32_t* out = result + 23 * i;
            std::fill_n(out, 23, int32_t{0});
            const auto* w = packets + size_t(i) * core_v4;
            const int h = (w[176] & (1u << 18)) ? 0 : ghost;
            p.root.clone_active_to(*wait);
            WorldPhysGhostRollout wg{};
            wg.every5 = snapshots.get();
            wg.horizon = h;
            wg.valid = true;
            for (int t = 0; t <= horizon; ++t) {
                if (t && !eng.is_over(*wait) && !wait->match.ended &&
                    !safe_engine_step(eng, *wait, "public_probe_wait")) { out[0] = -1; break; }
                if (t == 60) wait->clone_active_to(*baseline60);
                if (t <= h && t % 5 == 0) {
                    auto& pos = snapshots[t/5];
                    pos.count = 0;
                    std::memset(pos.index, 0, sizeof(pos.index));
                    capture_world_ghost_snapshot(*wait, batch->tables.tables, pos, &eng);
                    if (t == p.root.command_delay_ticks) wg.rng_at_launch = wait->rng.state;
                }
            }
            if (out[0]) continue;
            effects_v4::Frame frame(batch->tables, eng, p.root, h ? &wg : nullptr,
                                    w, p.side, p.history);
            frame.prepare();
            effects_v4::Card card(batch->tables, effects_v4::descriptor(w, p.hand));
            card.counter = frame.counter(card);
            effects_v4::Trace trace;
            effects_v4::evaluate(frame, card, p.candidate, (w[176] & (256u << p.hand)) != 0, &trace);
            for (int j = 0; j < 2; ++j) {
                p.root.clone_active_to(*test);
                const int tile = j ? p.alternative : p.candidate;
                if (!eng.submit_tracked_play(*test, p.side, p.hand, tile % 18,
                                             tile / 18, p.level).given()) {
                    out[0] = -2;
                    break;
                }
                for (int t = 1; t <= horizon; ++t) {
                    if (!eng.is_over(*test) && !test->match.ended &&
                        !safe_engine_step(eng, *test, "public_probe_candidate")) { out[0] = -3; break; }
                    if (!j && t == 60) score_hits(p, trace, 60, *baseline60, *test, out + 13);
                }
                if (out[0]) break;
                if (!j) score_hits(p, trace, horizon, *wait, *test, out + 18);
                compare(eng, p, *wait, *test, out + 1 + 6 * j);
            }
        }
        return 0;
    } catch (...) {
        return -4;
    }
}
