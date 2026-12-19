// Included by sim_capi_v2.cpp. All input entities are from the *same* public
// perspective. No reads of the opponent's match side, no packed entity limit,
// no calls to step(), and no consumption of the live or WAIT random stream.
#pragma once
namespace effects_v4 {

constexpr int step_ms = PROJ_STEP_MS;
constexpr int ticks(int ms) noexcept { return ms > 0 ? (ms + step_ms - 1) / step_ms : 0; }
inline int dist(int x, int y) noexcept { return fixed::guarded_distance(x, y); }

inline float feature(const uint32_t* w, int token, int col) noexcept {
    uint32_t bits = w[384 + 32*token + col/2] >> ((col%2)*16);
    bits <<= 16;
    float x;
    std::memcpy(&x, &bits, sizeof x);
    return x;
}
inline int descriptor(const uint32_t* w, int h) noexcept {
    const int id = int(w[1+h] & 65535);
    const int payload = id == kMergeMaidenV2Id ? 256 + int(feature(w, 1+h, 16) > .5f) : id;
    return payload + (feature(w, 1+h, 13) > .5f ? 258 : 0);
}

struct Channels {
    float v[16]{};
    void write(uint32_t* dst) const {
#if defined(__AVX2__)
        // Each lane is clamped to [0, 124.8] before rounding. Compare the
        // fraction explicitly: adding 0.5 first can move the float just
        // below a tie across it. Keep the scalar lround rule bit-for-bit.
        auto quantize = [](const float* src) {
            const __m256 x = _mm256_loadu_ps(src);
            const __m256 mag = _mm256_andnot_ps(_mm256_set1_ps(-0.f), x);
            if (_mm256_movemask_ps(_mm256_cmp_ps(mag,
                    _mm256_set1_ps(std::numeric_limits<float>::max()), _CMP_NLE_UQ)))
                throw std::runtime_error("non-finite V4 effect");
            const __m256 z = _mm256_mul_ps(_mm256_set1_ps(32.f),
                _mm256_min_ps(_mm256_max_ps(x, _mm256_setzero_ps()), _mm256_set1_ps(3.9f)));
            const __m256i whole = _mm256_cvttps_epi32(z);
            const __m256 frac = _mm256_sub_ps(z, _mm256_cvtepi32_ps(whole));
            const __m256 up = _mm256_cmp_ps(frac, _mm256_set1_ps(.5f), _CMP_GE_OQ);
            const __m256i q = _mm256_sub_epi32(whole, _mm256_castps_si256(up));
            return _mm_packs_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q,1));
        };
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm_packs_epi16(quantize(v),quantize(v+8)));
#else
        for (int i=0; i<4; ++i) {
            uint32_t word = 0;
            for (int j=0; j<4; ++j) {
                const float x = v[i*4+j];
                if (!std::isfinite(x)) throw std::runtime_error("non-finite V4 effect");
                const int q = std::clamp(int(std::lround(std::clamp(x, 0.f, 3.9f) * 32.f)), -127, 127);
                word |= uint32_t(uint8_t(int8_t(q))) << (8*j);
            }
            dst[i] = word;
        }
#endif
    }
};

// Optional, pre-quantization observer for the C++ differential tests. Not a C ABI.
struct Trace {
    struct Hit { int target, t, amount, hp, shield; bool extrapolated; };
    std::vector<Hit> hits;
    int launch = 0, arrival = 0, first_lock = 0, grounded = 0;
    bool wakes_own = false, wakes_enemy = false;
};

struct Point {
    int x, y, hp, shield;
    bool underground, hidden, untouchable;
};
struct Target {
    const CharacterSlot* c;
    float cost;
    int range, minimum, sight, splash;
    bool own, king, asleep, interruptible;
    int left, right, bottom, top;
    Point p[25]; // t=0..120 at five-tick cadence

    // Every interpolated coordinate is between adjacent live samples. Beyond
    // the last sample the velocity is clamped at 20 ticks, so its endpoint
    // suffices too. Include the entity radius for both round and square shapes.
    void bound_path(int horizon) noexcept {
        left=right=p[0].x;
        top=bottom=p[0].y;
        auto include=[&](const Point& o) {
            left=std::min(left,o.x); right=std::max(right,o.x);
            bottom=std::min(bottom,o.y); top=std::max(top,o.y);
        };
        for (int j=1;j<=horizon/5;++j) if (p[j].hp>0) include(p[j]);
        Point end;
        if (alive(horizon+20,horizon,end)) include(end);
        const int r=c->collision_radius;
        left-=r; right+=r; bottom-=r; top+=r;
    }
    bool may_hit(int x, int y, int radius) const noexcept {
        return x+radius>=left && x-radius<=right && y+radius>=bottom && y-radius<=top;
    }

    bool alive(int tick, int horizon, Point& o) const noexcept {
        const int t = std::min(std::max(0, tick), horizon);
        const int i = t/5, r = t%5;
        const Point& a = p[i];
        if (a.hp <= 0) return false;
        o = a;
        if (r) {
            const Point& b = p[i+1];
            // A disappeared ID cannot contribute a coordinate, even at t+1.
            if (b.hp <= 0) return r < 3;
            if (r >= 3) o = b;
            o.x = a.x + (b.x - a.x)*r/5;
            o.y = a.y + (b.y - a.y)*r/5;
        } else if (tick > horizon && i > 0 && !c->building && p[i-1].hp > 0) {
            // Short extrapolation only, never discard a later wave. Long-lived
            // area effects use the last velocity for at most one second.
            const int dt = std::min(tick-horizon, 20);
            o.x = std::clamp(a.x + (a.x-p[i-1].x)*dt/5, 0, 18000);
            o.y = std::clamp(a.y + (a.y-p[i-1].y)*dt/5, 0, 32000);
        }
        return true;
    }
    CombatEntityView view(const Point& o) const noexcept {
        CombatEntityView e{};
        e.x=o.x; e.y=o.y; e.collision_radius=c->collision_radius; e.side=c->side;
        e.building=c->building; e.crown_tower=c->crown_tower; e.air=c->air;
        return e;
    }
    bool circle(const Point& o, int x, int y, int r) const noexcept {
        return shape_tests::within_circle_shape(view(o), x, y, r);
    }
};

struct Attack {
    int range, minimum, sight;
    bool hit(int x, int y, CombatEntityView e) const noexcept {
        return range > 0 && RangeTest::range_test(TargetView::make(&e,nullptr), x, y, range, minimum, false);
    }
};
inline Attack weapon(const CrSimV2Tables& ct, int unit, const CharacterSlot* c = nullptr) {
    TargetingState t{};
    CombatEntityView owner{};
    t.config = &ct.compiled->targeting_configs[unit];
    t.owner = &owner;
    t.attack_sequence_index = c ? c->targeting.attack_sequence_index : TargetingState::NO_SEQUENCE_STEP;
    t.special_load_pending = c && c->targeting.special_load_pending;
    t.movement_component_active = c && c->is_active(SLOT_MOVEMENT);
    if (c) owner.state = c->state;
    return {AttackRange::attack_range(t), AttackRange::min_range(t),
        SightRange::sight_range(t) + (pathfinding_globals::ADD_CHARACTER_RANGE_TO_RADIUS ? t.config->collision_radius : 0)};
}
inline bool compatible(const UnitRow& u, bool air, bool building) noexcept {
    return (air ? u.attacks_air : u.attacks_ground) && (!u.target_only_buildings || building)
        && (!u.target_only_troops || !building);
}
inline bool sees(const UnitRow& u, int range, int side, int x, int y, int tx, int ty,
                 int radius, bool tower, bool building) noexcept {
    const int reach = range + radius + (tower ? pathfinding_globals::EXTRA_SIGHT_RANGE_TO_CROWN_TOWERS :
        (building ? pathfinding_globals::EXTRA_SIGHT_RANGE_TO_BUILDING : 0));
    if (!u.building && u.sight_clip && (side ? y-ty : ty-y) < -std::max(0, reach-u.sight_clip)) return false;
    if (u.sight_clip_side && std::abs(tx-x) > std::max(0,reach-u.sight_clip_side)) return false;
    return fixed::guarded_sum_of_squares(tx-x, ty-y) <= reach*reach;
}

// Integer damage pipeline. ProjectileAmounts dispatches CARD/KING/TOWER, then
// DirectHit applies the crown percentage; a typed building uses its own raw row.
struct Damage {
    int unit=0, building=0, tower=0;
    int against(const CharacterSlot& c) const noexcept {
        return c.crown_tower ? tower : c.building ? building : unit;
    }
};
inline Damage shot(const CrSimV2Tables& ct, int pid, int level) {
    const auto& p = ct.tables.projectiles[pid];
    ProjectileState proj{};
    proj.row_index = pid;
    proj.packed_level = PackedLevel::from_level(level, ct.compiled->rarity_tables[p.rarity_id]);
    const int d = proj.damage(ct.tables,ct.compiled->scaling_globals);
    return {d,d,proj.tower_damage(ct.tables,ct.compiled->scaling_globals)};
}
inline Damage typed(const CrSimV2Tables& ct, int id, int rarity, int level) {
    if (id < 0) return {};
    const auto& d=ct.tables.damage_types[id];
    const auto& rt=ct.compiled->rarity_tables[rarity];
    const int packed=PackedLevel::from_level(level,rt);
    auto scale=[&](int n) {
        return d.enable_level_scaling ?
            LevelScaling::scale(ct.compiled->scaling_globals,n,packed,ScalingMode::CARD_DAMAGE,&rt) : n;
    };
    return {scale(d.amount(false)), scale(d.amount(false,true)), scale(d.amount(true,true))};
}

inline int field(const GameTables& t, int action, const char* name, int missing=0) {
    if (action<0) return missing;
    auto* f=t.find_action_field(action,name);
    return f ? f->val_a : missing;
}

// Search along an actual action path. Resolve the SpawnData type, not its
// display name. Return the delay along that path in ticks.
struct Link { int id=-1, dt=0; };
inline Link link(const GameTables& t, int action, int type, int depth=0, bool damaging=false) {
    if (action<0 || depth>20) return {};
    const auto& a=t.actions[action];
    const int dt=ticks(a.delay_ms);
    if (type<0 && a.class_type == -type) return {action,dt};
    if (a.class_type==ACT_SPAWN) {
        auto* f=t.find_action_field(action,"SpawnData");
        if (f && f->type==type && f->val_a>=0) {
            bool valid=true;
            if (damaging && type==AFT_BUFF_REF) valid=t.buffs[f->val_a].damage_type_id>=0;
            if (damaging && type==AFT_AOE_REF) {
                const auto& r=t.area_effects[f->val_a];
                valid = r.typed_damage_id>=0 || r.on_hit_action_id>=0 || r.damage>0;
            }
            if (valid) return {f->val_a,dt};
        }
    }
    for (int i=0; i<a.sub_actions.count; ++i) {
        auto child=link(t,t.id_pool[a.sub_actions.offset+i],type,depth+1,damaging);
        if (child.id>=0) {
            child.dt+=dt+(i<a.sub_actions_delay.count ? ticks(t.int_pool[a.sub_actions_delay.offset+i]) : 0);
            return child;
        }
    }
    auto next=link(t,a.next_action_id,type,depth+1,damaging);
    next.dt+=dt;
    return next;
}

struct Area {
    int row=-1, start=0, period=0, pulse=0, repeat=1, radius=0, count=1;
    int filter=-1, buff=-1, laser=-1, duration=0;
    int limits[2]{};
    Damage d[3]{};
    bool top=false, ally=false, pull=false, interrupt=false, ground=false, once=false;
    bool expands=false, delays_buff=false;
    int first() const noexcept { return start+pulse; }
};
inline Area plan_area(const CrSimV2Tables& ct, int id, int level, int offset) {
    const auto& t=ct.tables;
    const auto& r=t.area_effects[id];
    Area a;
    a.row=id; a.start=offset+1+ticks(r.hit_speed_offset_ms);
    a.radius=r.radius; a.filter=r.filter_id;
    a.period=ticks(r.hit_speed_ms);
    a.count=a.period>0 ? 1+std::max(0,ticks(r.life_duration_ms)-ticks(r.hit_speed_offset_ms))/a.period : 1;
    a.expands=r.max_radius>r.radius;
    a.top=r.hit_biggest_targets!=0;
    a.once=r.one_hit_per_target!=0;
    a.ground=link(t,r.on_hit_action_id,-ACT_AIR_TO_GROUND).id>=0;
    a.ally=r.cloning || r.only_own_troops || (r.filter_id>=0 && t.filters[r.filter_id].match_team_own);
    a.laser=link(t,r.on_starting_action_id,-ACT_LASER_BALL).id;
    if (a.laser>=0) {
        const int la=a.laser;
        const auto* maxes=t.find_action_field(la,"MaxUnitPerActionList");
        const auto* list=t.find_action_field(la,"OnDetectedUnitActionList");
        if (!maxes || !list || maxes->val_b<2 || list->val_b!=3)
            throw std::runtime_error("unexpected V4 laser classes");
        for (int i=0;i<2;++i) a.limits[i]=t.int_pool[maxes->val_a+i];
        a.filter=field(t,la,"HitFilter",a.filter);
        a.radius=field(t,la,"DetectionRadius",a.radius);
        a.period=ticks(field(t,la,"HitFrequency"));
        int first=ticks(field(t,la,"FirstHitDelay"));
        a.count=std::max(1,(ticks(r.life_duration_ms)-first)/std::max(1,a.period));
        a.start+=link(t,r.on_starting_action_id,-ACT_LASER_BALL).dt+first;
        for (int i=0; i<3; ++i) {
            const auto& b=t.buffs.at(link(t,t.id_pool[list->val_a+i],AFT_BUFF_REF,0,true).id);
            a.d[i]=typed(ct,b.damage_type_id,b.rarity_id,level);
            a.pulse=ticks(b.hit_frequency);
        }
        return a;
    }
    a.buff=r.buff_id;
    if (a.buff<0) a.buff=link(t,r.on_hit_action_id,AFT_BUFF_REF,0,true).id;
    if (r.projectile_id>=0) {
        const auto& p=t.projectiles[r.projectile_id];
        a.d[0]=shot(ct,r.projectile_id,level);
        a.pulse=std::max(1,(r.projectile_start_height+std::max(1,p.speed)-1)/std::max(1,p.speed));
        a.interrupt=p.target_buff_id>=0 && (ct.buff_status_flags[p.target_buff_id]&BUFF_STAT_STUNNED);
    } else if (r.typed_damage_id>=0) {
        a.d[0]=typed(ct,r.typed_damage_id,r.rarity_id,level);
    }
    if (a.buff>=0) {
        const auto& b=t.buffs[a.buff];
        a.duration=ticks(r.buff_time_ms);
        if (r.buff_id<0) {
            const int act=link(t,r.on_hit_action_id,-ACT_SPAWN).id;
            a.duration=ticks(field(t,act,"SpawnTime"));
        }
        a.pull=b.attracts();
        a.interrupt=(ct.buff_status_flags[a.buff] & (BUFF_STAT_STUNNED|BUFF_STAT_FROZEN))!=0 || a.ground;
        if (b.damage_type_id>=0) {
            a.d[0]=typed(ct,b.damage_type_id,b.rarity_id,level);
            a.pulse=std::max(1,ticks(b.hit_frequency));
            if (b.hit_tick_from_source) a.pulse=std::max(0,a.pulse-1);
            if (a.top) {
                auto l=link(t,r.on_hit_action_id,-ACT_SPAWN);
                a.repeat=std::max(1,ticks(field(t,l.id,"SpawnTime"))/a.pulse);
            } else if (!a.expands) {
                a.delays_buff=true;
            }
        }
    }
    return a;
}

struct Frame;
// Geometry is per public frame and card. Integer offsets and waits use the
// same Formation, InitialDelay and column mask primitives as CardPlacement.
struct UnitPlan {
    enum : unsigned { Building=1, Home=2, Cover=4, Tank=8, Hit=16, Risk=32, Pull=64 };
    struct Contact {
        int x,y;
        uint8_t index,flags;
    };
    struct Member {
        int id, wait, deploy;
        bool ground, listed;
        Attack attack;
        int dx[4], dy[4];  // road ids 0..3, or left/right for listed members
        const int* travel;
        Contact contacts[BW_MAX_CHARACTERS];
        int n;
    };
    struct Limits { int lo, hi; };
    Limits limits[CRSIM_V2_GRID_W];
    bool tunnels=false, formation=false, symmetric=false;
    Member members[MAX_PLACED_UNITS];
    int count=-1;
    void init(const Frame& f,int row);
    static int sample(const Frame& f,const Member& m,int end,Contact* out);
};

struct Card {
    UnitPlan units;
    void prepare_units(const Frame& f) { units.init(f,row); }
    int row, level, pid, child, unit, roll, roll_len, roll_speed, roll_radius;
    int n=0;
    Area areas[4]{};
    Damage impact{};
    bool spell, summon, mirrored_cast, stun, counter=false, admission=false;
    Card(const CrSimV2Tables& ct, int index) {
        const auto& t=ct.tables;
        const auto& info=ct.phys->info[index];
        row=info.card_id; level=info.level; unit=info.unit_id;
        if (row<0 || size_t(row)>=t.cards.size() || level<1) throw std::runtime_error("invalid V4 descriptor");
        const auto& c=t.cards[row];
        spell=ct.phys->desc[index][0]>.5f;
        summon=info.summon;
        mirrored_cast=link(t,c.on_execute_action_id,-ACT_MIRRORED_EXTRA_SPELL).id>=0;
        pid=c.projectile_id;
        child=roll=-1; roll_len=roll_speed=roll_radius=0;
        stun=false;
        if (pid>=0) {
            child=t.projectiles[pid].spawn_projectile_id;
            int hit=child>=0?child:pid;
            const auto& p=t.projectiles[hit];
            impact=shot(ct,hit,level);
            stun=p.target_buff_id>=0 && (ct.buff_status_flags[p.target_buff_id] & BUFF_STAT_STUNNED);
            summon |= p.spawn_character_unit_id>=0;
            if (child>=0) {
                roll=link(t,p.on_starting_action_id,-ACT_ROLLING_PROJECTILE).id;
                roll_len=field(t,roll,"DistanceY",p.projectile_range);
                roll_speed=field(t,roll,"Speed",p.speed);
                roll_radius=field(t,roll,"Radius",p.projectile_radius);
                if (roll>=0) {
                    int bid=field(t,roll,"BuffOnHit",-1);
                    if (bid>=0 && t.buffs[bid].damage_type_id>=0)
                        impact=typed(ct,t.buffs[bid].damage_type_id,t.buffs[bid].rarity_id,level);
                }
            }
        }
        int aid=c.area_effect_id, offset=0;
        if (spell && aid<0 && c.unit_id>=0) {
            const auto& u=t.units[c.unit_id];
            aid=u.death_area_effect_id;
            offset=ticks(u.deploy_time_ms);
        }
        if (!spell && unit>=0 && aid<0 && info.deploy_damage>0) {
            const auto& u=t.units[unit];
            auto launch=link(t,u.on_starting_action_id,AFT_AOE_REF,0,true);
            if (launch.id<0) {
                const int relocate=link(t,u.on_starting_action_id,-ACT_GOBLIN_DRILL_EVO_RELOCATE).id;
                launch=link(t,field(t,relocate,"FirstAppearAction",-1),AFT_AOE_REF,0,true);
            }
            admission=launch.id>=0;
            aid=admission ? launch.id : link(t,u.on_appear_action_id,AFT_AOE_REF,0,true).id;
            // Starting actions run in the entity pass. Their new area is
            // admitted at the end of that tick; post-hook starts next tick.
            if (admission) offset=launch.dt+1;
        }
        if (aid>=0) {
            const auto& ar=t.area_effects[aid];
            areas[n++]=plan_area(ct,aid,level,offset);
            if (ar.spawn_area_effect_id>=0) areas[n++]=plan_area(ct,ar.spawn_area_effect_id,level,offset+1);
            auto extra=link(t,ar.on_starting_action_id,AFT_AOE_REF,0,true);
            if (extra.id>=0) areas[n++]=plan_area(ct,extra.id,level,offset+extra.dt+1);
        }
    }
};

struct Commitment {
    int eta, amount;
};
struct Incoming {
    int x, y, radius, t;
    bool ground, air;
    Damage d;
    int chain=-1;
};

struct Frame {
    const CrSimV2Tables& ct;
    BattleEngine& eng;
    const BattleState& pub;
    const int delay = pub.command_delay_ticks;
    const WorldPhysGhostRollout* ghost;
    const uint32_t* w;
    int side, sign, horizon, count=0, defs=0, threats=0;
    int kx, ky, kr;
    bool sleeping=false;
    int unknown_sources=0;
    Target targets[BW_MAX_CHARACTERS];
    const AreaEffectState* deflectors[MAX_ENTITIES];
    Incoming incoming[MAX_ENTITIES];
    MaskEntity masks[MAX_ENTITIES];
    int nmasks;
    // Consecutive per-target commitments; sorted once, never mutated by a candidate.
    std::vector<Commitment> committed[BW_MAX_CHARACTERS];
    int overlap[BW_MAX_CHARACTERS]{};
    bool has_overlap=false;
    // One pattern per public launch seed. The candidate tile translates
    // this pattern without advancing the engine's or the WAIT branch's RNG.
    struct ArrowOffset { int x, y, dx, lag; };
    mutable int pattern_row=-1;
    mutable std::vector<ArrowOffset> pattern;
    const ArrowOffset* arrow_pattern(const Card& card) const {
        if (pattern_row==card.row) return pattern.data();
        const auto& c=ct.tables.cards[card.row];
        const auto& p=ct.tables.projectiles[card.pid];
        const int count=c.multiple_projectiles, jitter=p.radius*6/10;
        const int limit=c.radius*9/10;
        BattleRandom rng=ghost && horizon>=delay ? BattleRandom(ghost->rng_at_launch) : pub.rng;
        pattern.resize(size_t(count)*c.projectile_waves);
        for (int wave=0; wave<c.projectile_waves; ++wave) {
            for (int j=0;j<count;++j) {
                Vec2i ring{};
                if (j>0) {
                    ring={c.radius-jitter,0};
                    fixed::rotate1024(ring,(360/(count-1))*(j-1));
                }
                Vec2i v{0,jitter};
                fixed::rotate1024(v,rng.next(359));
                v.x+=ring.x; v.y+=ring.y;
                if (fixed::guarded_sum_of_squares(v.x,v.y)>limit*limit)
                    fixed::normalize(v,limit);
                pattern[wave*count+j]={ring.x,ring.y,v.x-(v.x>>2),
                    ticks(wave*c.projectile_wave_interval_ms+j*c.projectile_interval_ms)};
            }
        }
        pattern_row=card.row;
        return pattern.data();
    }
    Frame(const CrSimV2Tables& data, BattleEngine& engine, const BattleState& state,
          const WorldPhysGhostRollout* wait, const uint32_t* words, int s, const HistoryV4& history) :
        ct(data), eng(engine), pub(state), ghost(wait), w(words), side(s), sign(s ? -1 : 1),
        horizon(wait ? wait->horizon : 0), kx(9000), ky(s?29000:3000), kr(1400) {
        nmasks=eng.collect_mask_entities_readonly(pub,masks,MAX_ENTITIES);
        for (int i=0; i<pub.holder.live_count; ++i) {
            const auto& er=pub.holder.live[i];
            if (er.kind==KIND_AREA_EFFECT) {
                const auto& a=pub.areas[er.slot].state;
                if ((a.side&1)!=s && ct.tables.area_effects[a.row_index].deflects_projectiles && a.countdown>=0)
                    deflectors[defs++]=&a;
            }
            if (er.kind!=KIND_CHARACTER) continue;
            const auto& c=pub.characters[er.slot];
            if (!c.alive || !c.has_hit_points || c.hp.hit_points<=0 || c.hp.maximum>=500000) continue;
            auto& target=targets[count++];
            const auto& u=ct.tables.units[c.unit_id];
            target.c=&c; target.own=(c.side&1)==s;
            target.king=c.is_tower && er.slot==pub.king_slot[c.side&1];
            // The live client-17 activation state is a combat flag. The POD
            // member named king_activated is not written by the engine.
            target.asleep=target.king && (state.tick<1 || (c.flags & eng.entity_flags().inactive));
            if (target.own && target.king) {
                kx=c.x; ky=c.y; kr=c.collision_radius; sleeping=target.asleep;
            }
            const auto* src=history.find(c.id);
            if (c.is_tower || c.is_clone) target.cost=0;
            else if (src && src->vid>0 && src->count>0)
                target.cost=float(src->cost)/src->count;
            else {
                target.cost=std::min(1.f,ct.table_unit_elixir_weight[c.unit_id]);
                ++unknown_sources;
            }
            const auto atk=weapon(ct,c.unit_id,&c);
            target.range=atk.range; target.minimum=atk.minimum; target.sight=atk.sight;
            target.splash=std::max(u.area_damage_radius,ct.phys->unit[c.unit_id].radius);
            target.interruptible=c.charged || c.targeting.special_load_pending ||
                (u.charge_range>0 && c.movement.charge_progress>0) ||
                (u.attack_sequence_mode && c.targeting.attack_sequence_index>0);
            const bool under=c.state==GridEntityState::SPAWN_PATHFIND ||
                (c.state==GridEntityState::INGAME_PATHFIND && !u.ingame_pathfind_visible);
            const bool hidden=under || c.state==GridEntityState::WAITING_TO_DEPLOY ||
                (u.hides_when_not_attacking && move::HideHandler::hidden(c.timers.hide_counter_ms,u.hide_time_ms)) ||
                (c.flags & eng.entity_flags().hidden);
            const bool immune=c.parent_id!=INVALID_ENTITY_ID ||
                (c.state==GridEntityState::DASHING && u.dash_immune_to_damage_time_ms>0) ||
                c.timers.dash_immunity_remaining_ms>0;
            target.p[0]={c.x,c.y,c.hp.hit_points,std::max(0,c.hp.shield),under,hidden,immune};
            for (int j=1; j<=horizon/5; ++j) {
                const auto* sm=wait->every5[j].find(c.id,KIND_CHARACTER);
                target.p[j]=sm ? Point{sm->x,sm->y,int(sm->hp_abs)-sm->shield,sm->shield,
                    sm->underground,sm->hidden,sm->untouchable} : Point{};
            }
            target.bound_path(horizon);
        }
    }
    int own_princess(int x, int y) const noexcept {
        int best=32000;
        for (int i=0;i<count;++i) {
            const auto& t=targets[i];
            if (t.own && t.c->is_tower && !t.king) best=std::min(best,dist(t.c->x-x,t.c->y-y));
        }
        return best;
    }
    bool counter(const Card& card) const noexcept {
        if (card.spell || card.unit<0) return false;
        const auto& u=ct.tables.units[card.unit];
        for (int i=15; i<23; ++i) {
            int id=int(w[i]&65535);
            if (!(w[i]&65536) || id<=0 || id>=190 || feature(w,i,2)<.5f) continue;
            const auto& sp=ct.phys->info[id];
            if (ct.phys->desc[id][0]>.5f && (u.air?sp.air:sp.ground) &&
                (u.building?sp.building:sp.damage)>0) return true;
        }
        return false;
    }
    bool reflects(const ProjectileRow& p,int t,int x,int y,int z) const {
        if (!defs || (p.deflect_behaviour & PROJ_NO_DEFLECT)) return false;
        for (int i=0; i<defs; ++i) {
            auto def=*deflectors[i];
            def.countdown-=step_ms*t;
            if (def.countdown<0) continue;
            const auto& row=ct.tables.area_effects[def.row_index];
            if (def.follow_id>=0 || row.follows_parent || row.follows_target) {
                const auto* e=ghost && horizon ? ghost->every5[std::min((t+2)/5,horizon/5)].find(def.id,KIND_AREA_EFFECT) : nullptr;
                if (e) { def.x=e->x; def.y=e->y; }
                else if (horizon>0 && t<=horizon) continue;
            }
            if (ProjectileDeflection::touches(def,row,x,y,(p.deflect_behaviour&PROJ_IGNORE_HEIGHT)?0:z,
                p.deflect_radius>0?p.deflect_radius:p.projectile_radius,
                p.deflect_radius>0?0:p.projectile_radius_y)) return true;
        }
        return false;
    }
    void prepare();
};

inline int UnitPlan::sample(const Frame& f,const Member& m,int end,Contact* out) {
    int n=0;
    const auto& u=f.ct.tables.units[m.id];
    for (int i=0;i<f.count;++i) {
        const auto& tg=f.targets[i]; const auto& c=*tg.c;
        Point o;
        if (!tg.alive(end,f.horizon,o) || o.underground || o.untouchable) continue;
        unsigned flags=c.building ? unsigned(Building) : 0u;
        if (tg.own) {
            if (c.is_tower) {
                flags|=Home;
                if (!tg.asleep && tg.range>0) flags|=Cover;
            } else if (!c.building && !o.hidden) flags|=Tank;
        } else if (!o.hidden) {
            const auto& enemy=f.ct.tables.units[c.unit_id];
            if (m.attack.range>0 && compatible(u,c.air,c.building)) flags|=Hit;
            if (compatible(enemy,u.air,u.building)) {
                if (tg.splash>0 && !tg.asleep && tg.range+tg.splash>0) flags|=Risk;
                if (!c.building && !c.is_tower) {
                    bool locked=false;
                    if (c.reference_id!=INVALID_ENTITY_ID) for (int j=0;j<f.count;++j) {
                        const auto& other=f.targets[j];
                        if (!other.own || other.c->id!=c.reference_id) continue;
                        Point p;
                        const int bound=tg.range+pathfinding_globals::LOGIC_RANGE_EXTENSION_TO_KEEP_TARGET;
                        locked=other.alive(end,f.horizon,p) && !p.hidden && !p.underground &&
                            Attack{bound,tg.minimum,tg.sight}.hit(o.x,o.y,other.view(p));
                        break;
                    }
                    if (!locked) flags|=Pull;
                }
            }
        }
        if (flags) out[n++]={o.x,o.y,uint8_t(i),uint8_t(flags)};
    }
    return n;
}

inline void UnitPlan::init(const Frame& f,int row) {
    const auto& dc=f.eng.deploy_card(row);
    count=0;
    if (!dc.total()) return;
    const auto& first=dc.unit_at(0);
    const auto& map=f.eng.cell_map_view();
    const auto& geometry=*f.ct.phys->deployment;
    const int groups=dc.primary_count()+dc.secondary_total();
    tunnels=first.spawn_pathfind_speed!=0;
    formation=!tunnels && !(dc.total()==1 && dc.primary_count()==1);
    if (formation) {
        const auto* pu=dc.placement_unit();
        symmetric=pu && pu->flying_height<=0 && !pu->building && !pu->spawn_pathfind_speed;
        auto off=dc;
        off.can_place_on_buildings=false;
        off.deploy_start_y=off.deploy_end_y=0;
        const auto mask=PlacementSearch::mask(map,off,f.side,f.masks,f.nmasks);
        for (int col=0;col<CRSIM_V2_GRID_W;++col) {
            int lo,hi;
            if (!CardPlacement::column_interval(mask,col*1000,f.side,map.height,lo,hi)) {
                lo=PLACE_CREATION_INSET; hi=map.height_units()-PLACE_CREATION_INSET;
            }
            limits[col]={lo,hi};
        }
    }
    for (int k=0;k<std::min(dc.total(),MAX_PLACED_UNITS);++k) {
        const auto& member=dc.unit_at(k);
        if (member.unit_id<0) continue;
        const auto& raw=f.ct.tables.units[member.unit_id];
        if (raw.hitpoints>=500000) continue;
        auto& m=members[count++];
        m.id=tunnels && raw.spawn_pathfind_morph_unit_id>=0 ? raw.spawn_pathfind_morph_unit_id : member.unit_id;
        m.deploy=ticks(f.ct.tables.units[m.id].deploy_time_ms);
        m.attack=weapon(f.ct,m.id);
        m.ground=member.flying_height<=0;
        m.listed=k>=groups;
        m.wait=0;
        m.travel=nullptr;
        if (tunnels && member.spawn_pathfind_speed>0) {
            const auto* r=geometry.find(member.spawn_pathfind_speed,raw.hovering || raw.jump_enabled,
                                        is_even_footprint_building(dc));
            if (!r || f.kx!=geometry.origin_x || f.ky!=geometry.origin_y(f.side))
                throw std::logic_error("unsupported V4 underground route");
            m.travel=r->eta[f.side];
        }
        if (formation) {
            const int radius=dc.summon_radius ? dc.summon_radius :
                (first.spawn_radius ? first.spawn_radius : first.collision_radius);
            for (int lane=0;lane<4;++lane) {
                const auto off=k<groups ?
                    Formation::offset(k,dc.count,radius,dc.summon_width,!f.side,lane,first.spawn_angle_shift,
                                      dc.secondary_count,true,true) :
                    CardPlacement::list_offset(dc.listed[k-groups],dc.list_offsets_x_mirrored,f.side,
                                               lane ? map.width_units()/2 : 0,map.width,true);
                m.dx[lane]=off.x; m.dy[lane]=off.y;
            }
            m.wait=ticks(InitialDelay::select(k,dc.count,first.deploy_time_ms,dc.summon_deploy_delay_ms,
                         dc.summon_deploy_delay_second_ms,dc.unit.building,
                         k<groups ? 0 : dc.listed[k-groups].delay_ms).wait_ms);
        }
        m.n=m.travel ? 0 : sample(f,m,f.delay+m.wait+m.deploy,m.contacts);
    }
}

// Sampled effective health is the no-action branch. Subtract earlier candidate
// events once; do not apply an in-flight hit a second time after WAIT observed it.
struct Account {
    int hp_loss, shield_loss, independent;
    bool credited, killed;
};
struct Cast {
    const Frame& f;
    Trace* trace;
    int offset;
    Channels out{};
    Account account[BW_MAX_CHARACTERS];
    int first=0;
    bool commitment=false, deploying=false;
    Frame* ledger=nullptr;
    Cast(const Frame& frame, int lag, Trace* log=nullptr, Frame* record=nullptr) :
        f(frame), trace(log), offset(lag), commitment(record!=nullptr), ledger(record) {
        std::fill_n(account,f.count,Account{});
        if (trace) trace->launch=lag;
    }
    void eta(int t) noexcept {
        if (t>0 && (!first || t<first)) first=t;
    }
    bool current(int i, int t, Point& o) const noexcept {
        const auto& a=account[i];
        if (a.killed || !f.targets[i].alive(t,f.horizon,o)) return false;
        o.shield=std::max(0,o.shield-a.shield_loss);
        o.hp-=a.hp_loss;
        if (!commitment && t>f.horizon && f.overlap[i]) {
            for (const auto& b:f.committed[i]) {
                if (b.eta<=f.horizon) continue;
                if (b.eta>t) break;
                if (o.shield>0) o.shield=std::max(0,o.shield-b.amount);
                else o.hp-=b.amount;
            }
        }
        return o.hp>0;
    }
    void damage(int i, int t, int value, bool interrupt, bool contact=true) {
        auto& a=account[i];
        const auto& tg=f.targets[i]; const auto& c=*tg.c;
        if (tg.own || a.killed) return;
        Point o;
        if (commitment) {
            if (value>0) ledger->committed[i].push_back({t,value});
            return;
        }
        // ch11 is a comparison with the independent candidate. A first blow
        // which breaks a 1 HP shield only contributes that 1 HP to overlap.
        const auto& base=tg.p[0];
        const int ceiling=a.independent<base.shield?base.shield:base.shield+base.hp;
        a.independent=std::min(ceiling,a.independent+value);
        if (!current(i,t,o)) return;
        int effective=0;
        if (value>0) {
            if (o.shield>0) {
                effective=std::min(o.shield,value);
                a.shield_loss+=effective; o.shield-=effective;
            } else {
                effective=std::min(o.hp,value);
                a.hp_loss+=effective; o.hp-=effective;
            }
            if (deploying) out.v[8]+=effective*.001f;
            else out.v[c.is_tower ? 2 : c.building ? 10 : 0]+=effective*(c.is_tower?.002f:.001f);
            if (!deploying && tg.asleep) {
                out.v[3]=1;
                if (trace) trace->wakes_enemy=true;
            }
            if (o.hp<=0) {
                if (!deploying) out.v[1]+=.1f*tg.cost;
                a.killed=true;
            }
            if (trace) trace->hits.push_back({c.id,t,effective,o.hp,o.shield,t>f.horizon});
        }
        if (!deploying && !a.credited && (contact || value>0)) {
            if (c.air) out.v[4]+=.1f*tg.cost;
            out.v[5]+=tg.cost*(interrupt && tg.interruptible?.25f:.1f);
            a.credited=true;
        }
    }
    bool accepts(const Area& plan, const Target& tg, const Point& o) const noexcept {
        const auto& c=*tg.c;
        if (tg.own!=plan.ally || c.parent_id!=INVALID_ENTITY_ID) return false;
        const auto& r=f.ct.tables.area_effects[plan.row];
        if (r.cloning && (c.building || c.is_clone || f.ct.tables.units[c.unit_id].ignore_clone)) return false;
        if (plan.ally && c.is_tower) return false;
        if (plan.filter>=0) {
            const auto& q=f.ct.tables.filters[plan.filter];
            if ((q.filter_hidden && o.hidden) || (q.filter_underground && o.underground) ||
                (q.filter_dash_immune && o.untouchable) || (q.filter_buildings && c.building) ||
                (q.filter_flying && c.air) || (q.filter_towers && c.is_tower) ||
                (q.filter_cloning && c.state==GridEntityState::CLONE_SETUP)) return false;
        } else if (o.untouchable || o.underground || (o.hidden && !r.affects_hidden)) return false;
        return true;
    }
    void tornado(int i, int x, int y, const Point& o, const Area& a) {
        const auto& tg=f.targets[i];
        const auto& c=*tg.c;
        if (c.building || !c.movement_component || o.underground || o.untouchable) return;
        const auto& u=f.ct.tables.units[c.unit_id]; const auto& b=f.ct.tables.buffs[a.buff];
        int px=o.x, py=o.y;
        for (int k=0;k<a.count;++k) {
            move::MovementState mv{};
            move::BuffPush::push(mv,x-px,y-py,b.attract_percentage,b.lateral_push_percentage,
                b.push_mass_factor,b.push_speed_factor,c.state,u.speed,u.jump_height,c.side,u.mass,c.air,u.hovering);
            if (mv.push_x==0 && mv.push_y==0) break;
            const int nx=std::clamp(px+mv.push_x,0,18000), ny=std::clamp(py+mv.push_y,0,32000);
            if (dist(nx-x,ny-y)>=dist(px-x,py-y)) break;
            px=nx;py=ny;
        }
        if (f.sleeping && dist(px-f.kx,py-f.ky)<=3800 && (px!=o.x || py!=o.y)) {
            out.v[6]+=.1f*tg.cost;
            if (trace) trace->wakes_own=true;
        }
        out.v[7]+=.00005f*tg.cost*std::max(0,f.own_princess(px,py)-f.own_princess(o.x,o.y));
    }
    // Re-evaluate the eligible set at each selection tick. After a hit, HP
    // and shield never come from the previous target or the next wave.
    void area(const Area& a,int x,int y,int extra=0) {
        const auto& r=f.ct.tables.area_effects[a.row];
        const int t0=offset+a.start+extra;
        if (a.ally || a.d[0].unit || a.d[0].tower || a.pull || a.ground) eta(t0+a.pulse);
        if (a.delays_buff || a.ally || a.expands) {
            // Buff refreshes retain their counter. A non-source-synchronised
            // buff starts its own timer when the unit enters the area.
            for (int i=0; i<f.count; ++i) {
                const auto& tg=f.targets[i];
                if (tg.own!=a.ally || !tg.may_hit(x,y,a.expands?r.max_radius:a.radius)) continue;
                int next=0, last_apply=-1;
                bool counted=false;
                const int stride=std::max(1,a.period);
                const auto* b=a.buff>=0?&f.ct.tables.buffs[a.buff]:nullptr;
                const int period=b?std::max(1,ticks(b->hit_frequency)):1;
                for (int k=0; k<a.count; ++k) {
                    const int t=t0+k*stride;
                    if (t<=0) continue;
                    Point p;
                    if (!current(i,t,p)) break;
                    int radius=a.radius;
                    if (a.expands) {
                        AreaEffectState wave{};
                        wave.countdown=std::max(0,r.life_duration_ms-(k*stride+1)*step_ms);
                        radius=wave.radius_now(r);
                    }
                    if (accepts(a,tg,p) && tg.circle(p,x,y,radius)) {
                        if (a.ally) {
                            out.v[8]+=.1f*tg.cost;
                            break;
                        }
                        if (a.expands) {
                            damage(i,t+a.pulse,a.d[0].against(*tg.c),a.interrupt);
                            break;
                        }
                        if (!counted && a.pull) tornado(i,x,y,p,a);
                        counted=true;
                        if (!next || t>last_apply+a.duration) {
                            next=b && b->hit_tick_from_source ?
                                t0+((t-t0)/period+1)*period-1 : t+period;
                        }
                        last_apply=t;
                    }
                    if (next>0 && next<=t+stride-1 && next<=last_apply+a.duration &&
                        next<=offset+extra+ticks(r.life_duration_ms)+a.start+period-1) {
                        const int max_hits=std::max(1,ticks(r.life_duration_ms)/period);
                        if (next<=t0+max_hits*period)
                            damage(i,next,a.d[0].against(*tg.c),a.interrupt);
                        next+=period;
                    }
                    if (tg.c->building && !counted && !a.expands) break;
                }
                if (!a.expands && counted && next>0 && next<=last_apply+a.duration &&
                    next<=t0+std::max(1,ticks(r.life_duration_ms)/period)*period)
                    damage(i,next,a.d[0].against(*tg.c),a.interrupt);
            }
            return;
        }
        // Direct damage, top targets and size-dependent laser.
        int ids[BW_MAX_CHARACTERS], candidates[BW_MAX_CHARACTERS], size=0;
        for (int i=0;i<f.count;++i) {
            const auto& tg=f.targets[i];
            if (!tg.own && tg.may_hit(x,y,a.radius)) candidates[size++]=i;
        }
        if (!size) return;
        for (int k=0;k<a.count;++k) {
            const int t=t0+k*a.period;
            if (t<=0) continue;
            int n=0, best=-1, best_distance=0;
            for (int j=0;j<size;++j) {
                const int i=candidates[j];
                const auto& tg=f.targets[i];
                if (a.once && account[i].credited) continue;
                Point p;
                if (!current(i,t,p) || !accepts(a,tg,p) || !tg.circle(p,x,y,a.radius)) continue;
                if (a.top) {
                    const int total=p.hp+p.shield;
                    // The installed top-3 rows use filter_hits. Its two stable
                    // sorts are nearest, then descending HP+shield. Equal keys
                    // preserve live order. The non-filter path uses HP only.
                    const int d=r.filter_hits?fixed::guarded_sum_of_squares(p.x-x,p.y-y):0;
                    if (total>best || (total==best && d<best_distance)) {
                        ids[0]=i; best=total; best_distance=d; n=1;
                    }
                } else ids[n++]=i;
            }
            if (!n) continue;
            const int bucket=a.laser<0?0:n<=a.limits[0]?0:n<=a.limits[1]?1:2;
            for (int j=0; j<n; ++j) {
                const int i=ids[j];
                const auto& c=*f.targets[i].c;
                if (a.ground && c.air && trace) ++trace->grounded;
                for (int wave=1;wave<=a.repeat;++wave)
                    damage(i,t+wave*a.pulse,a.d[bucket].against(c),a.interrupt);
                if (a.once) account[i].credited=true;
            }
        }
    }

    // Same fixed-point per-step movement as ProjectileFlight::fly. A distance
    // quotient or ceil(hypot()/speed) is not the tick when the projectile hits.
    static int flight(int dx, int dy, int speed) noexcept {
        if (speed<=0) return 0;
        dx=std::abs(dx); dy=std::abs(dy);
        // Let D be real distance and d=floor(D). A non-final integer
        // step subtracts floor((dx,dy)*speed/d) componentwise. Its progress
        // is in (speed-2, speed+1) by the triangle inequality. Thus we can
        // certify the exact arrival tick for all but a narrow boundary band;
        // in that band keep the original per-step calculation below.
        const int d=dist(dx,dy);
        if (d<=speed) return 1;
        if (speed>2 && d!=SATURATED_DISTANCE) {
            const int n=(d+speed-1)/speed;
            if (d>=(n-1)*(speed+1) && d<=n*speed-2*(n-1)) return n;
        }
        // Exact memoisation. This also covers both perspectives of the board.
        const uint64_t key=(uint64_t(speed)<<40) | (uint64_t(dx)<<20) | uint64_t(dy);
        static thread_local struct Entry { uint64_t key; int ticks; } cache[4096]{};
        auto& e=cache[(key*0x9e3779b97f4a7c15ULL)>>52];
        if (key==e.key) return e.ticks;
        int dt=1;
        for (;;) {
            const int rem=dist(dx,dy);
            if (rem<=speed) break;
            const int x=dx*speed/rem, y=dy*speed/rem;
            if (!(x|y)) break;
            dx-=x; dy-=y; ++dt;
        }
        e={key,dt};
        return dt;
    }
    bool deflect(const ProjectileRow& p, int lag, int dt, int x, int y, int z, int tx, int ty) {
        if (!f.defs || (p.deflect_behaviour&PROJ_NO_DEFLECT)) return false;
        if (!(p.deflect_behaviour&PROJ_CHECK_ONLY_TARGET_POSITION)) {
            const int d=std::max(1,dist(tx-x,ty-y)/std::max(1,p.speed));
            for (int k=1; k<dt; ++k) {
                int remaining=dist(tx-x,ty-y);
                if (!remaining) break;
                x+=(tx-x)*p.speed/remaining;
                y+=(ty-y)*p.speed/remaining;
                const int h=z-z*k/d-(p.gravity/2)*(k-d)*k;
                if (f.reflects(p,lag+k,x,y,h)) return true;
            }
        }
        return f.reflects(p,lag+dt,tx,ty,0);
    }
    bool blocked(int x,int y) const noexcept {
        if (x<0 || x>=18000 || y<0 || y>=32000) return true;
        const int cx=(x/500)&~1, cy=(y/500)&~1;
        for (int j=0; j<2; ++j) for (int i=0; i<2; ++i)
            if (f.pub.grid.tiles(cx+i,cy+j)==0x10) return true;
        return false;
    }
    void rolling(const Card& card, int x, int y, int at) {
        const auto& p=f.ct.tables.projectiles[card.child];
        const bool custom=card.roll>=0;
        int len=card.roll_len;
        if (custom) while (len>0 && blocked(x,y+f.sign*len)) len-=100;
        const int sp=std::max(1,card.roll_speed), radius=card.roll_radius;
        int end=(len+sp-1)/sp;
        if (f.defs) {
            for (int k=0;k<=end;++k) {
                if (f.reflects(p,at+k,x,y+f.sign*std::min(len,k*sp),0)) {
                    out.v[13]=1; end=k-1; break;
                }
            }
        }
        for (int i=0;i<f.count;++i) {
            const auto& tg=f.targets[i]; const auto& c=*tg.c;
            if (tg.own || (c.air && !p.aoe_to_air)) continue;
            if (x+radius<tg.left || x-radius>tg.right) continue;
            const int h=custom ? radius : p.projectile_radius_y;
            int lo=0, hi=end;
            if (c.building) {
                if (std::abs(x-c.x)>=radius+c.collision_radius) continue;
                const int dy=f.sign*(c.y-y);
                lo=std::max(0,(dy-h-c.collision_radius)/sp);
                hi=std::min(hi,(dy+h+c.collision_radius)/sp+1);
            }
            for (int k=lo;k<=hi;++k) {
                const int cy=y+f.sign*std::min(len,sp*k);
                const int t=at+k+int(custom);
                Point o;
                if (!current(i,t,o)) break;
                if (o.underground || o.hidden || o.untouchable) continue;
                const bool hit=custom ? tg.circle(o,x,cy,radius) :
                    shape_tests::within_box(o.x,o.y,c.collision_radius,x-radius,cy-h,2*radius,2*h);
                if (hit) {
                    damage(i,t+int(custom),card.impact.against(c),custom || card.stun);
                    break;
                }
            }
        }
        if (card.summon && end>=0) spawn(x,y+f.sign*std::min(len,end*sp),2500,at+end);
    }
    // Each arrow has its own flight, ring centre, and impact. A target can
    // only be hit once per wave. Jitter uses a copy of the public launch RNG.
    void arrows(const Card& card, int x, int y) {
        const auto& c=f.ct.tables.cards[card.row];
        const auto& p=f.ct.tables.projectiles[card.pid];
        const int radius=c.radius, count=c.multiple_projectiles;
        struct Arrow { int x,y,t; };
        Arrow arrows[MAX_ENTITIES];
        if (count>MAX_ENTITIES) throw std::runtime_error("V4 projectile wave too wide");
        const auto* pattern=f.arrow_pattern(card);
        int candidates[BW_MAX_CHARACTERS], size=0;
        for (int i=0;i<f.count;++i) {
            const auto& tg=f.targets[i];
            if (tg.own || !tg.may_hit(x,y,radius) ||
                (tg.c->building && !tg.circle(tg.p[0],x,y,radius))) continue;
            candidates[size++]=i;
        }
        int earliest=0;
        for (int wave=0; wave<c.projectile_waves; ++wave) {
            int n=0;
            for (int j=0;j<count;++j) {
                const auto& ring=pattern[wave*count+j];
                const int t=offset+ring.lag+flight(x-f.kx+ring.dx,y-f.ky,p.speed);
                if (f.defs && f.reflects(p,t,x+ring.x,y+ring.y,0)) {
                    out.v[13]=1;
                    continue;
                }
                if (!earliest || earliest>t) earliest=t;
                arrows[n++]={x+ring.x,y+ring.y,t};
            }
            for (int k=0;k<size;++k) {
                const int i=candidates[k];
                const auto& tg=f.targets[i];
                int hit=0;
                for (int j=0;j<n;++j) {
                    const auto& a=arrows[j];
                    if ((hit && hit<=a.t) || !tg.may_hit(a.x,a.y,p.radius)) continue;
                    Point o;
                    if (current(i,a.t,o) && !o.underground && !o.untouchable && !o.hidden &&
                        tg.circle(o,x,y,radius) && tg.circle(o,a.x,a.y,p.radius)) hit=a.t;
                }
                if (hit) damage(i,hit,card.impact.against(*tg.c),false);
            }
        }
        eta(earliest);
    }
    void spawn(int x,int y,int r,int t) {
        bool threat=false;
        for (int i=0;i<f.count;++i) {
            const auto& tg=f.targets[i]; Point o;
            if (tg.own || !tg.c->is_tower || !current(i,t,o)) continue;
            if (tg.circle(o,x,y,std::max(2500,r))) {
                threat=true;
                if (tg.asleep) out.v[3]=1;
            }
        }
        if (threat) out.v[9]+=1;
    }
    void projectile(const Card& card,int x,int y) {
        const auto& c=f.ct.tables.cards[card.row];
        const auto& p=f.ct.tables.projectiles[card.pid];
        if (c.multiple_projectiles>1 && c.projectile_waves) {
            arrows(card,x,y);
            return;
        }
        int sx=f.kx,sy=f.ky,sz=3*f.kr;
        if (c.spell_as_deploy) { sx=x; sy=y-f.sign*p.min_distance; sz=5*f.kr; }
        else if (!c.is_spell) { sx=x; sy=y-5*f.kr; }
        if (p.min_distance>0 && dist(x-sx,y-sy)<p.min_distance) {
            Vec2i v{x-sx,y-sy}; fixed::normalize(v,p.min_distance); x=sx+v.x; y=sy+v.y;
        }
        const int dt=flight(x-sx,y-sy,p.speed), t=offset+dt;
        eta(t);
        if (deflect(p,offset,dt,sx,sy,sz,x,y)) {
            out.v[13]=1;
            return;
        }
        if (card.child>=0) { rolling(card,x,y,t); return; }
        if (card.impact.unit || card.impact.tower) {
            for (int i=0;i<f.count;++i) {
                const auto& tg=f.targets[i]; const auto& u=*tg.c;
                if (tg.own || (u.air ? !p.aoe_to_air : !p.aoe_to_ground) || !tg.may_hit(x,y,p.radius)) continue;
                Point o;
                if (current(i,t,o) && !o.underground && !o.untouchable && !o.hidden && tg.circle(o,x,y,p.radius))
                    damage(i,t,card.impact.against(u),card.stun);
            }
        }
        if (card.summon) {
            spawn(x,y,p.radius,t);
            if (card.mirrored_cast && x!=9000) spawn(18000-x,y,p.radius,t);
        }
    }
    void spell(const Card& card, int x, int y) {
        const auto& c=f.ct.tables.cards[card.row];
        if (card.pid>=0) projectile(card,x,y);
        for (int i=0;i<card.n;++i) area(card.areas[i],x,y);
        if (card.summon && card.pid<0) spawn(x,y,c.radius,first?first:offset);
        out.v[12]=float(first?first:offset)/90.f;
        out.v[14]=float(c.can_deploy_on_enemy_side || f.sign*(y-16000)>0);
        if (f.has_overlap) for (int i=0;i<f.count;++i) {
            out.v[11]+=.001f*std::min(f.overlap[i],account[i].independent);
        }
    }

    // RangeTest::range_test(target, ..., false), with the already computed
    // center distance. Keep the inclusive upper AND lower boundaries.
    static bool reaches(int d2,int radius,int range,int minimum) noexcept {
        const int hi=radius+range, lo=radius+minimum;
        return d2<=hi*hi && (minimum<1 || d2>=lo*lo);
    }
    // The action mask contains landing tiles, not attempted command points.
    // Thus the origin is already snapped and legal. Only members can require
    // clipping. Union each channel by public target, in deployment order.
    void unit(const Card& card,const UnitPlan& plan,int px,int py,bool even) {
        const auto& t=f.ct.tables;
        using P=UnitPlan;
        const int col=px/1000, tile=py/1000*CRSIM_V2_GRID_W+col;
        // PlacementSearch::find applies this final one-unit reflection bias
        // *after* the legal tile test, before selecting the origin lane.
        const int ox=px-int(plan.symmetric && px<9000), oy=py-(plan.symmetric ? f.side : 0);
        const int lane=plan.formation ? f.ct.phys->deployment->lane[oy/500][ox/500] : 0;
        uint8_t seen[BW_MAX_CHARACTERS]{};
        int closest=32000*32000, own=32000*32000, earliest=0;
        deploying=true;
        if (card.pid>=0) projectile(card,px,py);
        for (int i=0;i<card.n;++i)
            if (!card.admission && !card.areas[i].expands) area(card.areas[i],px,py);
        for (int k=0;k<plan.count;++k) {
            const auto& m=plan.members[k];
            const int id=m.id;
            const auto& u=t.units[id];
            int x=px, y=py;
            if (plan.formation) {
                const int idx=m.listed ? int(ox>=9000) : lane;
                x=std::clamp(ox+m.dx[idx],PLACE_CREATION_INSET,18000-PLACE_CREATION_INSET);
                y=oy+m.dy[idx];
                if (m.ground) {
                    const auto& b=plan.limits[col];
                    y=y>b.lo ? std::min(y,b.hi) : b.lo;
                }
                y=std::clamp(y,PLACE_CREATION_INSET,32000-PLACE_CREATION_INSET);
            }
            const int ready=offset+m.wait+(m.travel ? m.travel[tile] : 0);
            const int end=ready+m.deploy;
            if (!earliest || end<earliest) earliest=end;
            const auto a=m.attack;
            for (int i=0;i<card.n;++i) if (card.admission) {
                area(card.areas[i],x,y,ready-offset-int(plan.tunnels));
            } else if (card.areas[i].expands) {
                // A moving target can enter range at any tick. Cull whole
                // tracks first and keep the earliest exact contact.
                int wake=0;
                for (int j=0;j<f.count && wake!=end;++j) {
                    const auto& g=f.targets[j];
                    if (g.own || !compatible(u,g.c->air,g.c->building) ||
                        !g.may_hit(x,y,a.range)) continue;
                    const int last=wake ? wake-1 : std::max(end,f.horizon);
                    for (int at=end;at<=last;++at) {
                        Point o;
                        if (!g.alive(at,f.horizon,o) || o.underground || o.hidden) continue;
                        if (a.hit(x,y,g.view(o))) { wake=at; break; }
                    }
                }
                if (wake) area(card.areas[i],x,y,wake-offset);
            }
            // Tunneling has tile-dependent arrival. For other cards the
            // entire target list and all reference locks were sampled once.
            P::Contact scratch[BW_MAX_CHARACTERS];
            const bool dynamic=m.travel || offset!=f.delay;
            const auto* contacts=dynamic ? scratch : m.contacts;
            const int n=dynamic ? P::sample(f,m,end,scratch) : m.n;
            for (int j=0;j<n;++j) {
                const auto& o=contacts[j];
                const int i=o.index;
                const unsigned flags=o.flags & ~seen[i];
                const int d2=fixed::guarded_sum_of_squares(x-o.x,y-o.y);
                if (flags&P::Building) closest=std::min(closest,d2);
                if (flags&P::Home) own=std::min(own,d2);
                if (flags&(P::Cover|P::Risk)) {
                    const auto& tg=f.targets[i];
                    const bool tower=flags&P::Cover;
                    if (reaches(d2,u.collision_radius,tg.range+(tower?0:tg.splash),tg.minimum)) {
                        seen[i]|=tower ? P::Cover : P::Risk;
                        out.v[tower?3:4]+=.5f;
                    }
                }
                if ((flags&P::Tank) && (x-9000)*(o.x-9000)>0 && f.sign*(o.y-y)>0 &&
                    d2>=1500*1500 && d2<4501*4501) {
                    seen[i]|=P::Tank; out.v[12]+=.25f;
                }
                if (!(flags&(P::Hit|P::Pull))) continue;
                const auto& tg=f.targets[i]; const auto& c=*tg.c;
                if ((flags&P::Hit) && reaches(d2,c.collision_radius,a.range,a.minimum) &&
                    sees(u,a.sight,f.side,x,y,o.x,o.y,c.collision_radius,c.is_tower,c.building)) {
                    seen[i]|=P::Hit;
                    if (c.is_tower) {
                        out.v[6]=1;
                        if (trace && !trace->first_lock) trace->first_lock=end;
                    }
                    out.v[7]+=.1f*tg.cost;
                }
                if (!(flags&P::Pull)) continue;
                const auto& enemy=t.units[c.unit_id];
                if (sees(enemy,tg.sight,c.side,o.x,o.y,x,y,u.collision_radius,false,u.building)) {
                    seen[i]|=P::Pull;
                    out.v[0]+=.2f;
                    out.v[1]+=(enemy.target_only_buildings?.15f:.1f)*tg.cost;
                    if ((x-9000)*(o.x-9000)<-250000 && f.sign*(y-16000)<=0) out.v[2]+=.25f;
                }
            }
            if (!f.threats) continue;
            CombatEntityView candidate{};
            candidate.x=x; candidate.y=y; candidate.collision_radius=u.collision_radius;
            candidate.building=u.building; candidate.air=u.air; candidate.side=f.side;
            uint32_t covered=0;
            int hold_shield=f.ct.phys->unit[id].shield, hold_hp=f.ct.phys->unit[id].hp;
            for (int i=0;i<f.threats;++i) {
                const auto& danger=f.incoming[i];
                if (danger.t<ready || danger.t>end || !(u.air?danger.air:danger.ground)) continue;
                if (danger.chain>=0) {
                    const auto& ring=f.pub.proj_chains[danger.chain];
                    if ((covered & (1u<<danger.chain)) ||
                        !shape_tests::within_circle_shape(candidate,ring.x,ring.y,ring.radius)) continue;
                }
                if (shape_tests::within_circle_shape(candidate,danger.x,danger.y,danger.radius)) {
                    if (danger.chain>=0) covered|=1u<<danger.chain;
                    int& pool=hold_shield>0?hold_shield:hold_hp;
                    const int amount=std::min(pool,u.building?danger.d.building:danger.d.unit);
                    out.v[11]+=.001f*amount;
                    pool-=amount;
                }
            }
        }
        out.v[5]=fixed::isqrt(closest)/32000.f;
        out.v[9]=float(own>=5501*5501);
        out.v[10]=float(f.sign*(py-16000)>0);
        out.v[13]=float(card.counter);
        out.v[14]=float(even);
        if (trace) trace->arrival=earliest;
    }
    Channels run(const Card& card,int x,int y,bool even) {
        if (card.spell) spell(card,x,y);
        else if (card.units.count>=0) unit(card,card.units,x,y,even);
        else {
            // The raw-event test also evaluates single unprepared cards.
            UnitPlan plan;
            plan.init(f,card.row);
            unit(card,plan,x,y,even);
        }
        out.v[15]=1;
        return out;
    }
};

inline void Frame::prepare() {
    // Commands are read only from the sanitized owner queue. The resolved
    // table row was frozen at acceptance, including Mirror and paid variants.
    for (int i=0;i<pub.commands.count;++i) {
        const auto& q=pub.commands.items[i];
        if (q.executed || (q.side&1)!=side || q.kind==BattleCmdKind::USE_ABILITY) continue;
        int row=q.card_id;
        const auto& tr=pub.cmd_trackers[side];
        for (int j=0;j<tr.count;++j)
            if (tr.commands[j].command_id==q.tracked_cmd_id && tr.commands[j].observed_card_row>=0)
                row=tr.commands[j].observed_card_row;
        int id=ct.deployed_card(row);
        if (id<=0 || id>=190 || id==kMirrorV2Id) continue;
        if (id==kMergeMaidenV2Id) id=256+int(ct.tables.cards[row].mana_cost>=6);
        if (q.kind==BattleCmdKind::PLAY_MIRROR) id+=258;
        Card card(ct,id);
        if (!card.spell && card.pid<0 && !card.n) continue;
        Cast cast(*this,std::max(0,q.run_tick-pub.tick),nullptr,this);
        cast.spell(card,q.x,q.y);
    }
    struct Seen { int group, target; };
    std::vector<Seen> counted;
    for (int j=0;j<pub.holder.live_count;++j) {
        const auto& er=pub.holder.live[j];
        if (er.kind==KIND_PROJECTILE) {
            const auto& p=pub.projectiles[er.slot].state;
            if (p.released) continue;
            const auto& row=ct.tables.projectiles[p.row_index];
            const int t=ticks(p.delay_ms)+Cast::flight(p.aim_x-p.x,p.aim_y-p.y,
                p.speed_override>0?p.speed_override:row.speed);
            const int d=p.damage(ct.tables,ct.compiled->scaling_globals);
            const Damage pd{d,d,p.tower_damage(ct.tables,ct.compiled->scaling_globals)};
            if (d<=0) continue;
            const auto* chain=p.chain_pool_idx>=0 ? &pub.proj_chains[p.chain_pool_idx] : nullptr;
            int x=chain && chain->ring_points ? p.ring_x:p.aim_x;
            int y=chain && chain->ring_points ? p.ring_y:p.aim_y;
            if ((p.side&1)!=side) {
                if (row.radius>0) incoming[threats++]={x,y,row.radius,t,bool(row.aoe_to_ground),bool(row.aoe_to_air),pd,p.chain_pool_idx};
                continue;
            }
            for (int i=0;i<count;++i) {
                const auto& tg=targets[i];
                if (tg.own) continue;
                Point pos;
                if (!tg.alive(std::max(0,t-1),horizon,pos) || pos.underground || pos.untouchable) continue;
                if (row.radius>0) {
                    if (!(tg.c->air?row.aoe_to_air:row.aoe_to_ground) || !tg.circle(pos,x,y,row.radius)) continue;
                } else if (p.target_id!=tg.c->id) continue;
                if (chain) {
                    if (!tg.circle(pos,chain->x,chain->y,chain->radius)) continue;
                    if (pub.id_list_pool.contains(chain->hit_ids_idx,tg.c->id)) continue;
                    if (std::any_of(counted.begin(),counted.end(),[&](const Seen& s) {
                            return s.group==p.chain_pool_idx && s.target==tg.c->id; })) continue;
                    counted.push_back({p.chain_pool_idx,tg.c->id});
                }
                committed[i].push_back({t,pd.against(*tg.c)});
            }
        } else if (er.kind==KIND_AREA_EFFECT) {
            const auto& area=pub.areas[er.slot].state;
            if (area.countdown<0) continue;
            const auto& row=ct.tables.area_effects[area.row_index];
            const int age=ticks(area.age(row));
            Area a=plan_area(ct,area.row_index,PackedLevel::level(area.packed_level),0);
            if (a.ally || a.d[0].unit<=0) continue;
            if ((area.side&1)==side) {
                Cast cast(*this,-age,nullptr,this);
                cast.area(a,area.x,area.y);
            } else {
                int t=a.first()-age;
                if (a.period>0 && t<delay) {
                    int interval=a.delays_buff?std::max(1,a.pulse):a.period;
                    t+=((delay-t+interval-1)/interval)*interval;
                }
                if (t>=delay && t<=ticks(area.countdown)+a.pulse)
                    incoming[threats++]={area.x,area.y,a.radius,t,true,
                        a.filter<0 || !ct.tables.filters[a.filter].filter_flying,a.d[0]};
            }
        }
    }
    std::stable_sort(incoming,incoming+threats,[](const Incoming& a,const Incoming& b){return a.t<b.t;});
    for (int i=0;i<count;++i) {
        auto& list=committed[i];
        if (list.empty()) continue;
        std::sort(list.begin(),list.end(),[](const Commitment& a,const Commitment& b){return a.eta<b.eta;});
        int hp=targets[i].p[0].hp, shield=targets[i].p[0].shield;
        for (const auto& e:list) {
            int& pool=shield>0 ? shield:hp;
            int take=std::min(pool,e.amount);
            overlap[i]+=take; pool-=take;
        }
        has_overlap |= overlap[i]>0;
    }
}

inline Channels evaluate(const Frame& f, const Card& card, int tile, bool even, Trace* trace=nullptr) {
    int tx,ty,x,y;
    self_tile_to_world_tile(f.side,tile%18,tile/18,even,tx,ty);
    world_tile_to_world_units(tx,ty,even,x,y);
    Cast cast(f,f.delay,trace);
    return cast.run(card,x,y,even);
}
} // namespace effects_v4

inline void oracle_v4(const CrSimV2Tables& ct, BattleEngine& eng, const BattleState& pub,
                      BattleState& /*scratch*/, const WorldPhysGhostRollout* ghost, int side,
                      const uint32_t* w, uint32_t* dst, const HistoryV4& history) {
    std::fill_n(dst,4*576*4,uint32_t(0));
    if (!(w[176]&15u)) return;
    effects_v4::Frame frame(ct,eng,pub,ghost,w,side,history);
    frame.prepare();
    for (int h=0;h<4;++h) {
        if (!(w[176]&(1u<<h))) continue;
        const int index=effects_v4::descriptor(w,h);
        if (index<=0 || index>=516) throw std::runtime_error("invalid V4 hand index");
        effects_v4::Card card(ct,index);
        card.counter=frame.counter(card);
        if (!card.spell) card.prepare_units(frame);
        const bool even=(w[176]&(256u<<h))!=0;
        for (int k=0;k<18;++k) {
            for (uint32_t mask=w[104+18*h+k];mask;mask&=mask-1) {
                const int tile=32*k+__builtin_ctz(mask);
                auto feature=effects_v4::evaluate(frame,card,tile,even);
                feature.write(dst+(576*h+tile)*4);
            }
        }
    }
}
