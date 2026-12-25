// Visible observations only. These records follow row cloning and reset, but
// are never used by physics, by masks, or by the privileged value network.
#pragma once

struct BoardHistory {
    enum : unsigned {
        FLASH = 1u << 16, DEATH = 1u << 17, AIR = 1u << 18,
        PROCESS = 1u << 19, AREA = 1u << 20,
    };
    struct Point {
        int type, side, x, y;
        unsigned flags;
        int first;
    };
    struct Trace {
        Point point;
        int finish;
    };

    // Physical coordinates here. Only the packet writer changes point of view.
    Point previous[MAX_ENTITIES]{};
    int size = 0, now = 0;
    Trace traces[140]{};
    int count = 0;
    int overflow = -1;
    bool maps_valid = false;
    uint64_t topology = 0;
    uint32_t maps[54]{};

    void begin(int tick) noexcept {
        now = tick;
        int keep = 0;
        for (int i = 0; i < count; ++i) {
            if (traces[i].finish > tick - 5) traces[keep++] = traces[i];
        }
        count = keep;
    }

    void trace(Point p) noexcept {
        if (count == 140) overflow = now;
        else traces[count++] = {p, now};
    }

    // Match by visual identity and location, never by holder/creator IDs.
    // Ambiguous matches (notably a stack of identical troops) lose their
    // clock. Age validity cannot reveal which member was assigned a new ID.
    static int nearest(const Point* a, int n, const Point& p) noexcept {
        int found = -1;
        int64_t best = INT64_MAX;
        for (int i = 0; i < n; ++i) {
            const auto& q = a[i];
            if (q.type != p.type || q.side != p.side) continue;
            const int64_t x = q.x - p.x, y = q.y - p.y;
            const int64_t d = x*x + y*y;
            if (d < best) { found = i; best = d; }
            else if (d == best) found = -2;
        }
        return found;
    }

    int age(int type, int side, int x, int y) const noexcept {
        const int i = nearest(previous, size, {type, side, x, y, 0, -1});
        if (i < 0 || previous[i].first < 0) return 0;
        return now - previous[i].first + 1;
    }

    void observe(const BattleState& st, int self) noexcept {
        Point current[MAX_ENTITIES];
        int n = 0;
        for (int i = 0; i < st.holder.live_count; ++i) {
            const auto& er = st.holder.live[i];
            if (er.kind == KIND_CHARACTER) {
                const auto& c = st.characters[er.slot];
                if (!c.alive || (c.is_tower && (!c.has_hit_points || c.hp.hit_points <= 0)) ||
                    ((c.side & 1) != self && c.state == GridEntityState::WAITING_TO_DEPLOY)) continue;
                current[n++] = {CRSIM_V2_ENT_UNIT_OFFSET+c.unit_id, c.side&1, c.x, c.y,
                                c.air ? AIR : 0u, now};
            } else if (er.kind == KIND_PROJECTILE) {
                const auto& p = st.projectiles[er.slot].state;
                if (!p.is_removable()) current[n++] = {CRSIM_V2_ENT_PROJ_OFFSET+p.row_index,
                                                       p.side&1, p.x, p.y, PROCESS, now};
            } else if (er.kind == KIND_AREA_EFFECT) {
                const auto& a = st.areas[er.slot].state;
                if (!a.is_removable()) current[n++] = {CRSIM_V2_ENT_AOE_OFFSET+a.row_index,
                                                       a.side&1, a.x, a.y, AREA, now};
            }
        }
        for (int i = 0; i < n; ++i) {
            const int j = nearest(previous, size, current[i]);
            if (j == -1) continue;
            current[i].first = j >= 0 && nearest(current, n, previous[j]) == i ?
                               previous[j].first : -1;
        }
        for (int i = 0; i < size; ++i) {
            const auto& p = previous[i];
            int j = nearest(current, n, p);
            if (j == -2 || (j >= 0 && nearest(previous, size, current[j]) == i)) continue;
            // Only explicit, public death animations are tagged DEATH. All
            // other losses of visual contact are ordinary disappearance.
            if (j >= 0) {
                int balance = 0;
                for (int k = 0; k < size; ++k)
                    balance += previous[k].type == p.type && previous[k].side == p.side;
                for (int k = 0; k < n; ++k)
                    balance -= current[k].type == p.type && current[k].side == p.side;
                if (balance <= 0 || nearest(previous, size, current[j]) == -2) continue;
            }
            // Publish only after a visible point actually disappeared, at
            // the last visible coordinates. No unseen terminal position.
            trace(p);
        }
        size = n;
        std::copy_n(current, n, previous);
    }
};
