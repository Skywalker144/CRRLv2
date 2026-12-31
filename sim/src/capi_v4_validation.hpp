// V4 is an addition to the V2 ABI. Validate every declared range before
// touching the first input or submitting work, including optional outputs.
namespace {
inline bool standard_ghost_horizon(int h) noexcept {
    return h == 0 || h == 20 || h == 60 || h == 80 || h == 120;
}
static_assert(sizeof(CrSimV4Out) == 176 && alignof(CrSimV4Out) == 8);
static_assert(offsetof(CrSimV4Out, first_side) == 32 && offsetof(CrSimV4Out, packed_u32) == 48 &&
              offsetof(CrSimV4Out, out_chip_counts) == 80 && offsetof(CrSimV4Out, accepted) == 104 &&
              offsetof(CrSimV4Out, fault) == 120 && offsetof(CrSimV4Out, prev_towers_hp) == 136 &&
              offsetof(CrSimV4Out, sentinel_env) == 160 && offsetof(CrSimV4Out, sentinel_q0) == 172);

inline int fail_v4(int code, const char* reason) noexcept {
    set_last_error(reason);
    return code;
}

struct SpansV4 {
    struct Span { uintptr_t start, end; } ranges[56];
    int used = 0;
    template<class T> bool add(const T* ptr, uint64_t count, size_t align = alignof(T)) noexcept {
        if (!ptr) return !count;
        const uintptr_t a = reinterpret_cast<uintptr_t>(ptr);
        if (a % align || count > (UINTPTR_MAX - a) / sizeof(T) || used >= 56) return false;
        const uintptr_t b = a + count * sizeof(T);
        for (int i = 0; i < used; ++i)
            if (a < ranges[i].end && b > ranges[i].start) return false;
        ranges[used++] = {a,b};
        return true;
    }
};

bool level_v4(const CrSimV2DeckSpec& d) noexcept {
    return (d.card_level <= 0 || d.card_level == 11) &&
           (d.king_level <= 0 || d.king_level == 11);
}

int validate_v4(const CrSimV2VecEnv& vec, const CrSimV4Out* ptr, bool step, bool h2_only,
                const CrSimV2StepMetaBuffers* m, const int32_t* bs, const int32_t* bt,
                const int32_t* rs, const int32_t* rt) noexcept {
    if (!ptr) return fail_v4(-1, "missing CrSimV4Out");
    SpansV4 spans;
    if (!spans.add(ptr,1)) return fail_v4(-3, "unaligned CrSimV4Out");
    const auto& o = *ptr;
    const uint64_t n = o.n_env, c = o.n_chip;
    if (o.struct_size != sizeof(CrSimV4Out) || o.schema_major != 4 || o.schema_minor != 2 ||
        n == 0 || n != uint64_t(vec.num_envs) || !c || n % c || o.layout > 2 ||
        (o.flags & ~(19u | CRSIM_V4_STRICT_HUMAN | CRSIM_V4_BOARD | CRSIM_V4_VISIBLE_AGE)) ||
        ((o.flags & CRSIM_V4_VISIBLE_AGE) && (!(o.flags & CRSIM_V4_STRICT_HUMAN) || (o.flags & CRSIM_V4_BOARD))) ||
        ((o.flags & CRSIM_V4_BOARD) && !(o.flags & CRSIM_V4_STRICT_HUMAN)) ||
        ((o.flags & CRSIM_V4_STRICT_HUMAN) && (o.flags & 19u)))
        return fail_v4(-1, "expected schema 4.2, valid N/C/layout and vector flags");
    const uint64_t e = n / c;
    const bool compact = o.oracle_mode == 3;
    // The Oracle trace samples every five ticks. Custom tick horizons belong
    // only to privileged Critic packets. Strict public packets always use H=0.
    if (!standard_ghost_horizon(vec.ghost_horizon) &&
        (o.oracle_mode || !(o.flags & (1u | CRSIM_V4_STRICT_HUMAN))))
        return fail_v4(-1, "custom horizon requires privileged or strict V4 without Oracle");
    if ((o.oracle_mode != 0 && o.oracle_mode != 1 && !compact) ||
        (h2_only && !compact) || (compact && (o.layout != 2 || c != 4)) ||
        bool(o.flags & 2u) != bool(o.oracle_mode) ||
        (o.layout == 2 ? (e % 2 || !o.first_side || o.first_side_count != ((o.flags & 16u) ? 3*n : n))
                       : (o.first_side || o.first_side_count || (o.flags & 16u))))
        return fail_v4(-1, "inconsistent role layout, Drop or oracle mode");
    if (compact && e > uint64_t(INT32_MAX)/8) return fail_v4(-3, "H2 count overflows int32");
    if (!o.packed_u32 || (o.oracle_mode ? !o.oracle_u32 : bool(o.oracle_u32 || o.oracle_words)) ||
        (compact && (!o.out_chip_counts || !o.out_bucket_cap)) ||
        ((o.prev_towers_hp == nullptr) != (o.curr_towers_hp == nullptr)) ||
        (step && (!bs || !bt || !rs || !rt || !o.accepted || !o.fault || (!m && o.sentinel_env < 0))))
        return fail_v4(-1, "missing required buffer or incomplete set of paired outputs");
    if (o.sentinel_env >= 0 && (!o.oracle_mode || o.sentinel_env >= vec.num_envs ||
            unsigned(o.sentinel_card) >= 4 || unsigned(o.sentinel_tile) >= CRSIM_V2_N_TILES ||
            unsigned(o.sentinel_q0) > 127))
        return fail_v4(-1, "invalid diagnostic sentinel");
    // n is bounded by the int32 handle size, so all requirements fit in u64.
    // The caller's capacities are untrusted u64 and are checked before multiplication.
    if (o.packed_words < 2*n*core_v4 || (o.oracle_mode && o.oracle_words < 2*n*dense_v4) ||
        (o.accepted && o.accepted_bytes < 2*n) || (o.fault && o.fault_bytes < n) ||
        (o.prev_towers_hp && o.towers_hp_floats < 6*n) ||
        !spans.add(o.first_side, o.first_side_count) ||
        !spans.add(o.packed_u32, o.packed_words, 64) || !spans.add(o.oracle_u32, o.oracle_words, 64) ||
        !spans.add(o.accepted, o.accepted_bytes) || !spans.add(o.fault, o.fault_bytes) ||
        !spans.add(o.prev_towers_hp, o.towers_hp_floats) || !spans.add(o.curr_towers_hp, o.towers_hp_floats) ||
        (o.out_chip_counts && !spans.add(o.out_chip_counts, c)) ||
        (o.out_bucket_cap && !spans.add(o.out_bucket_cap, 1)) ||
        (o.out_stats && !spans.add(o.out_stats, 8)))
        return fail_v4(-3, "invalid, insufficient, misaligned, overflowing or overlapping output span");
    if (step && (!spans.add(bs,n) || !spans.add(bt,n) || !spans.add(rs,n) || !spans.add(rt,n)))
        return fail_v4(-3, "invalid step action span");
    if (m) {
        if (!spans.add(m, 1)) return fail_v4(-3, "invalid step metadata span");
        if (!m->done || !m->winner || !m->tick || !m->next_tick || !m->prev_towers_hp || !m->curr_towers_hp ||
            !m->prev_crowns || !m->curr_crowns || !m->blue_wasted_elixir || !m->red_wasted_elixir)
            return fail_v4(-1, "incomplete transition metadata");
        auto ok = [&](const auto* p, uint64_t width = 1) { return !p || spans.add(p, width*n); };
        if (!ok(m->done) || !ok(m->winner) || !ok(m->tick) || !ok(m->next_tick) || !ok(m->is_tiebreaker) ||
            !ok(m->prev_towers_hp,6) || !ok(m->curr_towers_hp,6) || !ok(m->prev_crowns,2) || !ok(m->curr_crowns,2) ||
            !ok(m->prev_king_awake,2) || !ok(m->curr_king_awake,2) ||
            !ok(m->prev_king_early_lost,2) || !ok(m->curr_king_early_lost,2) ||
            !ok(m->blue_wasted_elixir) || !ok(m->red_wasted_elixir) ||
            !ok(m->blue_at_elixir_cap) || !ok(m->red_at_elixir_cap) || !ok(m->blue_has_played) ||
            !ok(m->red_has_played) || !ok(m->blue_ability_used) || !ok(m->red_ability_used) ||
            !ok(m->terminal_blue_deck_avg_elixir) || !ok(m->terminal_red_deck_avg_elixir) ||
            !ok(m->terminal_blue_first_move_tick) || !ok(m->terminal_red_first_move_tick) ||
            !ok(m->terminal_blue_full_elixir_frac) || !ok(m->terminal_red_full_elixir_frac) ||
            !ok(m->blue_deck_avg_elixir) || !ok(m->red_deck_avg_elixir) || !ok(m->is_modern_match))
            return fail_v4(-3, "invalid or overlapping metadata fields");
    }
    for (uint64_t i = 0; i < o.first_side_count; ++i)
        if (o.first_side[i] > 1) return fail_v4(-1, "non-binary role or Drop mask");
    if (!vec.tables || !vec.tables->phys) return fail_v4(-4, "V4 tables unavailable");
    const DeckPoolV2* checked_pool = nullptr;
    for (const auto& env : vec.envs) {
        if (!env.state.has_match) return fail_v4(-4, "uninitialized environment");
        if (!level_v4(env.active_blue_deck) || !level_v4(env.active_red_deck))
            return fail_v4(-4, "V4 requires tournament-level decks");
        if (!step) continue;
        if (env.has_override_decks) {
            if (!level_v4(env.override_blue_deck) || !level_v4(env.override_red_deck))
                return fail_v4(-4, "invalid next deck level");
        } else if (env.deck_pool && checked_pool != env.deck_pool.get()) {
            checked_pool = env.deck_pool.get();
            for (const auto& d : *checked_pool)
                if (!level_v4(d)) return fail_v4(-4, "invalid reset pool level");
        }
    }
    return 0;
}

// All workers have completed. Compact in ascending physical-memory order,
// so that dst <= src for every card even when the cross-chip stride shrinks.
// This also preserves the correct logical rank when the chosen bucket is full.
int compact_v4(const CrSimV4Out& out) noexcept {
    const size_t e = out.n_env / 4;
    const size_t full = 8 * e;
    size_t cap = full / 16;
    for (size_t c = 0; c < 4; ++c) {
        int n = 0;
        for (size_t r = c*2*e; r < (c+1)*2*e; ++r)
            n += __builtin_popcount(out.packed_u32[r*core_v4 + 176] & 15u);
        out.out_chip_counts[c] = n;
        while (cap < size_t(n)) cap *= 2;
    }
    *out.out_bucket_cap = int(cap);
    for (size_t c = 0; c < 4; ++c) {
        size_t dst = c*cap;
        for (size_t r = c*2*e; r < (c+1)*2*e; ++r) {
            const auto* w = out.packed_u32 + r*core_v4;
            for (int h = 0; h < 4; ++h) {
                if (!eligible_v4(w,h)) continue;
                const size_t src = 4*r+h;
                if (src != dst)
                    std::memmove(out.oracle_u32 + dst*card_v4, out.oracle_u32 + src*card_v4,
                                 card_v4*sizeof(uint32_t));
                ++dst;
            }
        }
        std::fill(out.oracle_u32 + dst*card_v4, out.oracle_u32 + (c+1)*cap*card_v4, 0u);
    }
    // Only [0,4*cap) is exposed. The remaining scratch is overwritten by
    // the next per-seat producer and must never be transferred.
    return int(cap);
}

int dispatch_v4(CrSimV2VecEnv* vec, const CrSimV4Out* out, bool step, bool h2_only,
                const CrSimV2StepMetaBuffers* meta = nullptr,
                const int32_t* bs = nullptr, const int32_t* bt = nullptr,
                const int32_t* rs = nullptr, const int32_t* rt = nullptr) noexcept {
    clear_last_error();
    if (!vec) return fail_v4(-1,"null vector handle");
    try {
        std::unique_lock<std::mutex> lock(vec->api_mutex, std::try_to_lock);
        if (!lock) return fail_v4(-2, "vector handle busy");
        const int rc = validate_v4(*vec, out, step, h2_only, meta, bs, bt, rs, rt);
        if (rc) return rc;
        using Job = CrSimV2VecEnv::JobKind;
        vec->current_job = step ? Job::STEP_V4 : Job::PACK_V4;
        vec->job_blue_slot = bs;
        vec->job_blue_tile = bt;
        vec->job_red_slot = rs;
        vec->job_red_tile = rt;
        vec->job_blue_obs = vec->job_red_obs = nullptr;
        vec->job_meta = nullptr;
        if (out->sentinel_env >= 0) {
            // The requested card is a property of the successor, including
            // terminal reset. Preview only this row and never commit its RNG.
            const int i = out->sentinel_env;
            auto trial = std::make_unique<EnvInstanceV2>();
            vec->envs[i].clone_to(*trial);
            if (step) vec->step_single_env(vec->workspaces[0], i, trial.get());
            if (!sentinel_preflight_v4(*vec->tables, vec->workspaces[0], *trial, *out))
                return fail_v4(-1,"sentinel does not address a legal successor card and tile");
        }
        vec->job_meta = meta;
        vec->job_v4 = out;
        const int dispatch_rc = vec->dispatch_and_wait();
        vec->job_v4 = nullptr;
        vec->job_meta = nullptr;
        if (dispatch_rc) return dispatch_rc;
        const int cap = out->oracle_mode == 3 ? compact_v4(*out) : 0;
        if (out->out_stats) {
            auto* stats = out->out_stats;
            std::fill_n(stats, 8, int64_t{0});
            stats[5] = cap;
            for (const auto& s : vec->stats_v4) {
                stats[0] += s.nz;
                stats[1] += s.sat;
                stats[2] += s.tiles;
                stats[3] += s.cards;
                stats[4] += s.sentinel_word;
                stats[6] += s.overflow;
            }
        }
        if (!out->fault) for (const auto& s : vec->stats_v4)
            if (s.fault) return fail_v4(-4,"V4 observation fault without a supplied fault buffer");
        return 0;
    } catch (const std::exception& ex) {
        return fail_v4(-4, ex.what());
    } catch (...) {
        return fail_v4(-4, "V4 dispatch failure");
    }
}

int table_v4(const CrSimV2Tables* t, float* dst, uint64_t count, uint8_t* sha, bool desc) noexcept {
    clear_last_error();
    if (!t || !dst || !sha) return fail_v4(-1,"missing table output");
    if (!t->phys) return fail_v4(-4,"V4 requires verified CRTB and vocabulary");
    const auto& p = *t->phys;
    const auto* data = desc ? &p.desc[0][0] : &p.stat[0][0];
    const size_t bytes = desc ? sizeof(p.desc) : sizeof(p.stat);
    SpansV4 spans;
    if (count < bytes/sizeof(float) || !spans.add(dst,count) || !spans.add(sha,32))
        return fail_v4(-3,"invalid table buffer");
    std::memcpy(dst, data, bytes);
    physics_v4::sha256(dst, bytes, sha);
    return 0;
}
} // namespace
