// Board v1, inside pack42::Writer, always public. Words 0..1151 retain
// the strict hand, abilities, queued orders, clock and sorted deck list.
// Do not reuse truncated V4 entity rows, target IDs or privileged sources.
    static constexpr int unit_start = 1216, process_start = 2368,
                         area_start = 2848, trace_start = 3008;
    static_assert(unit_start + 96*12 == process_start && process_start + 96*5 == area_start &&
                  area_start + 32*5 == trace_start && trace_start + 140*5 <= CRSIM_V4_STRIDE_U32);
    static_assert(BW_MAX_CHARACTERS <= 96 && BW_MAX_PROJECTILES <= 96 && BW_MAX_AREAS <= 32);
    using UnitWords = std::array<uint32_t, 12>;
    using EffectWords = std::array<uint32_t, 5>;

    Position clipped(int x, int y) const noexcept {
        return position(std::clamp(x, 0, 18000), std::clamp(y, 0, 32000));
    }

    // Reuse the exact placement rules, with the observing player's filtered
    // building list for BOTH deployments. No lookup into the other hand.
    void board_terrain() const {
        const DeployCard* troop = nullptr;
        for (int i = 1; i <= CRSIM_V2_N_BASE_CARDS; ++i) {
            int row = ct.v2_card_to_table_card[i];
            if (row < 0) continue;
            const auto& dc = eng.deploy_card(row);
            if (DeployMaskCacheV2::is_std_ground_troop(dc)) {
                troop = &dc;
                break;
            }
        }
        if (!troop) { seat.fault |= 4; return; }
        auto& cache = seat.env.history.view[self];
        if (!cache.maps_valid || cache.topology != seat.topo_hash) {
            for (int m = cache.maps_valid ? 1 : 0; m < 3; ++m) {
                uint8_t cells[576];
                compute_self_frame_legal_tile_mask(eng, *troop, m == 2 ? opp : self,
                                                   seat.masks, m ? seat.mask_n : 0, cells);
                uint32_t* dest = cache.maps + 18*m;
                std::fill_n(dest, 18, 0u);
                for (int tile = 0; tile < 576; ++tile) {
                    if (cells[m == 2 ? 575-tile : tile]) dest[tile >> 5] |= 1u << (tile & 31);
                }
            }
            cache.maps_valid = true;
            cache.topology = seat.topo_hash;
        }
        std::copy_n(cache.maps, 54, w+1152);
    }

    static bool has_asymmetry(const uint32_t* words, bool even, int& direction) noexcept {
        auto at = [words](int i) { return (words[i >> 5] >> (i & 31)) & 1u; };
        for (int row = 0; row < 576; row += 18) {
            for (int x = int(even); x < 9; ++x) {
                int left = at(row + x), right = at(row + 17 + int(even) - x);
                if (left != right) { direction = left - right; return true; }
            }
        }
        return false;
    }

    // Coordinate and public feature tuples determine the order, including
    // at exact ties. Compare the complete multiset to its left-right image.
    template<class Row>
    static void orient(Row* rows, int n, int& direction) {
        std::sort(rows, rows + n);
        if (direction) return;
        Row reverse[MAX_ENTITIES];
        for (int i = 0; i < n; ++i) {
            reverse[i] = rows[i];
            reverse[i][1] = (rows[i][1] & 0xffff0000u) | (18000u - (rows[i][1] & 0xffffu));
        }
        std::sort(reverse, reverse+n);
        for (int i = 0; i < n; ++i) {
            if (rows[i] == reverse[i]) continue;
            direction = rows[i] < reverse[i] ? 1 : -1;
            return;
        }
    }

    // Resolve a collision only after orientation, in canonical order. In an
    // exactly symmetric view reserve the middle column for midline objects.
    // Offset input uses the real position in word 1, not the assigned site.
    static bool assign_sites(UnitWords* units, int n, int direction) {
        if (direction < 0) {
            for (int i = 0; i < n; ++i)
                units[i][1] = (units[i][1] & 0xffff0000u) | (18000u - (units[i][1] & 0xffffu));
            std::sort(units, units+n);
        }
        bool taken[65*37*2]{};
        for (int i = 0; i < n; ++i) {
            auto& unit = units[i];
            const int x = unit[1] & 65535, y = unit[1] >> 16;
            const int layer = unit[0] >> 16;
            const int c = average(x, 500), r = average(y, 500);
            const bool right = direction == 0 && x > 9000;
            const int canonical = right ? 36-c : c;
            int chosen = -1, best = INT32_MAX;
            for (int d = 0; d <= 64; ++d) {
                for (int dy = -d; dy <= d; ++dy) {
                    if (unsigned(r+dy) >= 65) continue;
                    const int step = std::abs(dy) == d ? 1 : 2*d;
                    for (int dx = -d; dx <= d; dx += step) {
                        int col = canonical + dx;
                        if (unsigned(col) >= 37) continue;
                        if (!direction && (x == 9000 ? col != 18 : col >= 18)) continue;
                        if (right) col = 36-col;
                        const int site = 2*((r+dy)*37+col)+layer;
                        if (taken[site]) continue;
                        const int ddx = col*500 - x, ddy = (r+dy)*500 - y;
                        const int dist = ddx*ddx + ddy*ddy;
                        if (dist < best) { chosen = site; best = dist; }
                    }
                }
                if (chosen >= 0 && best <= (500*d + 250)*(500*d + 250)) break;
            }
            if (chosen < 0) return false;
            taken[chosen] = true;
            if (direction < 0) {
                chosen += 2*(36 - 2*((chosen/2)%37));
                unit[1] = (unit[1] & 0xffff0000u) | (18000-x);
            }
            unit[0] = (unit[0] & 65535u) | (unsigned(chosen) << 16);
        }
        return true;
    }

    UnitWords board_unit(const CharacterSlot& c, int age, int riders, int firing,
                         const CharacterSlot* passenger) const {
        const auto& u = tbl.units[c.unit_id];
        const auto& effect = ct.phys->unit[c.unit_id];
        Features f{};
        unit_features(c, f, 6, false);
        const int hp_max = c.has_hit_points ? c.hp.maximum : 0;
        const int shield = c.has_hit_points ? c.hp.shield : 0;
        std::array<float, 40> cols{
            1.f, 0, 0, float((c.side&1)==self), f[13], f[12], f[51],
            symlog10(hp_max), f[6], f[5], symlog10(shield),
            f[29], norm(u.hit_speed_ms, 5000), f[30], norm(u.minimum_range, 12000), f[32],
            float(effect.ground), f[34], f[35], f[31], f[63], f[52],
            f[16], f[23], f[17], f[18], f[19], f[20], f[21], f[22],
            riders*.25f, firing*.25f, norm(std::max(0, age-1), 600), float(age>0)};
        if (passenger) {
            const auto& rider = tbl.units[passenger->unit_id];
            const auto& stats = ct.phys->unit[passenger->unit_id];
            cols[34] = symlog10(std::max(passenger->damage, stats.damage));
            cols[35] = norm(rider.hit_speed_ms, 5000);
            cols[36] = norm(rider.range, 12000);
            cols[37] = norm(stats.radius, 5000);
            cols[38] = stats.ground;
            cols[39] = stats.air;
        }
        UnitWords result{};
        result[0] = unsigned(CRSIM_V2_ENT_UNIT_OFFSET+c.unit_id) | (unsigned(bool(c.air)) << 16);
        result[1] = clipped(c.x, c.y).word();
        for (int i = 0; i < 40; ++i) {
            const unsigned v = unsigned(std::clamp(cols[i], 0.f, 1.f)*127.f+.5f);
            result[2+i/4] |= v << (8*(i%4));
        }
        return result;
    }

    // Only consider the public shape of the attached rider. A parent ID or
    // deploy index cannot decide which carrier absorbs a record.
    int visual_mount(const CharacterSlot& rider, const CharacterSlot* const* bodies, int n) const {
        if (!rider.attached) return -1;
        int found = -1;
        int64_t best = INT64_MAX;
        for (int i = 0; i < n; ++i) {
            const auto& c = *bodies[i];
            const auto& u = tbl.units[c.unit_id];
            if (!u.spawn_attach || u.spawn_character_unit_id != rider.unit_id ||
                (c.side&1) != (rider.side&1) || c.is_clone != rider.is_clone) continue;
            int64_t dx = rider.x-c.x, dy = rider.y-c.y, d = dx*dx + dy*dy;
            if (d < best) { best = d; found = i; }
            else if (d == best) found = -1;
        }
        return found;
    }

    void board_entities() {
        if (!seat.strict || seat.priv) { seat.fault |= 4; return; }
        const auto& hist = seat.env.history.view[self];
        w[187] = 0x424f4101u;
        board_terrain();
        UnitWords units[96];
        EffectWords motion[96], areas[32], recent[140];
        int nu = 0, nm = 0, na = 0, nt = 0;
        auto effect = [&](EffectWords* rows, int& n, int cap, int kind, int side, int x, int y,
                          int radius, int age, unsigned flags) {
            if (n >= cap) { seat.fault |= 4; ++seat.overflow; return; }
            rows[n++] = {unsigned(kind) | (unsigned(self == side) << 16) | (1u << 17),
                         clipped(x, y).word(), unsigned(std::max(0,radius)), unsigned(age), flags};
        };
        // select() has no prefix limit. The ordinary V4 cutoff is applied
        // later by entities(), which the Board path does not call.
        GroupSet groups;
        select(groups);
        const CharacterSlot* bodies[BW_MAX_CHARACTERS];
        int nb = 0;
        for (int i = 0; i < groups.size; ++i) {
            const auto& g = groups.groups[i];
            if (!g.count) continue;
            const auto& er = st.holder.live[g.ref];
            const int x = int(g.total_x), y = int(g.total_y);
            if (er.kind == KIND_CHARACTER) {
                const auto& c = st.characters[er.slot];
                if (i < 6) w[192+i] = clipped(x,y).word();
                const auto& u = tbl.units[c.unit_id];
                const bool dig = c.state == GridEntityState::SPAWN_PATHFIND ||
                    (c.state == GridEntityState::INGAME_PATHFIND && !u.ingame_pathfind_visible);
                if (dig) {
                    const int kind = CRSIM_V2_ENT_UNIT_OFFSET+c.unit_id;
                    effect(motion, nm, 96, kind, g.side, x, y, 0,
                           hist.age(kind,g.side,x,y), 1u << 17);
                } else bodies[nb++] = &c;
            } else if (er.kind == KIND_PROJECTILE) {
                const int kind = CRSIM_V2_ENT_PROJ_OFFSET + g.row;
                const auto& p = st.projectiles[er.slot].state;
                const auto& row = tbl.projectiles[g.row];
                unsigned flags = unsigned(std::clamp(p.z, 0, 65535)) |
                                 (unsigned(ProjectileDeflection::rolling_body(row)) << 16);
                effect(motion, nm, 96, kind, g.side, x, y, std::max(row.radius, row.projectile_radius),
                       hist.age(kind,g.side,x,y), flags);
            } else {
                const int kind = CRSIM_V2_ENT_AOE_OFFSET + g.row;
                const auto& a = st.areas[er.slot].state;
                effect(areas, na, 32, kind, g.side, x, y, a.radius_now(tbl.area_effects[g.row]),
                       hist.age(kind,g.side,x,y), 0u);
            }
        }
        int riders[BW_MAX_CHARACTERS]{}, firing[BW_MAX_CHARACTERS]{};
        const CharacterSlot* passenger[BW_MAX_CHARACTERS]{};
        bool absorbed[BW_MAX_CHARACTERS]{};
        for (int i = 0; i < nb; ++i) {
            const auto& c = *bodies[i];
            const int host = visual_mount(c, bodies, nb);
            if (host < 0) continue;
            absorbed[i] = true;
            ++riders[host];
            firing[host] += c.state == GridEntityState::ATTACKING || (c.flags & eng.entity_flags().attacking);
            if (!passenger[host] || passenger[host]->damage < c.damage) passenger[host] = &c;
        }
        for (int i = 0; i < nb; ++i) {
            const auto& c = *bodies[i];
            if (absorbed[i]) continue;
            units[nu++] = board_unit(c, hist.age(CRSIM_V2_ENT_UNIT_OFFSET+c.unit_id, c.side&1, c.x, c.y),
                                    riders[i], firing[i], passenger[i]);
        }
        if (hist.overflow >= 0 && hist.overflow > st.tick-5) { seat.fault |= 4; ++seat.overflow; }
        for (int i = 0; i < hist.count; ++i) {
            const auto& e = hist.traces[i];
            const auto& p = e.point;
            int dt = st.tick - e.finish;
            if (dt < 0 || dt >= 5) continue;
            effect(recent, nt, 140, p.type, p.side, p.x, p.y, 0,
                   p.first < 0 ? 0 : e.finish-p.first+1, p.flags | unsigned(dt));
        }
        int direction = 0;
        // A one-HP difference may be lost to the compact grid features.
        for (int k : {179, 182}) {
            if (w[k] == w[k+1]) continue;
            direction = w[k] < w[k+1] ? 1 : -1;
            break;
        }
        for (int k = 336; k < 342 && !direction; ++k) {
            if (w[k] == INVALID_XY) continue;
            int x = w[k] & 65535;
            direction = int(x < 9000) - int(x > 9000);
        }
        orient(units,nu,direction);
        orient(motion,nm,direction);
        orient(areas,na,direction);
        orient(recent,nt,direction);
        for (int m = 0; m < 3 && !direction; ++m) has_asymmetry(w+1152+18*m, false, direction);
        // Order action masks by card identity, never by a hand position.
        for (int id = 1; !direction && id <= 124; ++id) {
            for (int h = 0; h < 4 && !direction; ++h) {
                if (!(w[176] & (1u<<h))) continue;
                float base;
                uint32_t raw = w[384+32*(h+1)+11] << 16;
                std::memcpy(&base,&raw,sizeof(base));
                if (int(base*256) == id) has_asymmetry(w+104+18*h, (w[176]>>(8+h))&1, direction);
            }
        }
        if (!assign_sites(units, nu, direction)) seat.fault |= 4;
        w[188] = uint32_t(direction);
        w[189] = unsigned(nu) | (unsigned(nm)<<16);
        w[190] = unsigned(na) | (unsigned(nt)<<16);
        w[191] = unsigned(seat.overflow);
        std::memcpy(w+unit_start,units,nu*sizeof(UnitWords));
        std::memcpy(w+process_start,motion,nm*sizeof(EffectWords));
        std::memcpy(w+area_start,areas,na*sizeof(EffectWords));
        std::memcpy(w+trace_start,recent,nt*sizeof(EffectWords));
    }
