// CRRLv2 web extension. Appended to sim_capi_v2.cpp for the web target.
// Separate build of the official ABI. Keep opaque handle access in the same
// translation unit, with its API mutex. Never serialize BattleState directly.
#include <sstream>
#include <iomanip>

namespace {
using namespace crsim;

// Binary policy input, completely separate from the renderer and its history.
int web_strict(const CrSimV2Battle& b, int s, char* dst, int cap, int view) {
    alignas(64) uint32_t words[core_v4];
    if (size_t(cap) < sizeof words) return -3;
    auto& row = b.have_terminal ? *b.terminal : b.row;
    BoardV4 board(*b.engine, row.state);
    const int n = b.engine->collect_mask_entities_readonly(row.state, board.masks, MAX_ENTITIES, s);
    SeatV4 v{*b.tables, *b.engine, row, *b.ghost_scratch[1], s, board.tw, board.masks,
             n, compute_deploy_topo_hash(board.masks,n), nullptr, nullptr, false, false, false, 0, 1, words};
    v.strict = true;
    v.board = view == 3;
    v.visible_age = view == 4;
    RowStatsV4 stats;
    write_seat_v4(v, *b.ghost_scratch[0], b.trace.get(), nullptr, stats, false, nullptr);
    if (stats.fault) return -5;
    std::memcpy(dst, words, sizeof words);
    return int(sizeof words);
}

void web_meta(std::ostream& out, const CrSimV2Tables& ct) {
    const auto& t = ct.tables;
    out << '[';
    for (int id=1; id<=124; ++id) {
        const int row = ct.v2_card_to_table_card[id];
        const auto& card = t.cards.at(row);
        const auto& dc = ct.compiled->deploy_cards.at(row);
        const auto* p = dc.placement_unit();
        int unit = card.unit_id >= 0 ? card.unit_id : card.search_unit_id;
        UnitRow empty{};
        const auto& u = unit >= 0 ? t.units.at(unit) : empty;
        int radius = std::max(card.radius, ct.v2_spell_radius[id]), roll=0;
        if (card.projectile_id>=0) {
            const auto& pr=t.projectiles.at(card.projectile_id);
            if (!radius) radius=pr.radius;
            if (t.str(card.name)=="Log" || t.str(card.name)=="BarbLog") roll=pr.projectile_range;
        }
        if (card.area_effect_id>=0 && !radius) radius=t.area_effects.at(card.area_effect_id).radius;
        if(id>1) out << ',';
        out << '[' << card.mana_cost << ',' << int(ct.v2_card_category[id]) << ','
            << (p && p->building && !dc.spell_as_deploy ? PlacementSearch::footprint(*p) : 1)
            << ',' << u.range << ',' << u.minimum_range << ',' << radius << ',' << roll
            << ',' << u.deploy_time_ms << ',' << u.life_time_ms << ',' << int(dc.can_deploy_on_enemy_side)
            << ',' << int(card.can_place_on_water) << ',' << int(card.can_place_on_buildings)
            << ',' << int(u.flying_height>0) << ',' << std::max(1,card.total_units()) << ']';
    }
    out << ']';
}

void web_board(std::ostream& out, const CrSimV2Battle& battle, int human) {
    const auto& row=battle.have_terminal ? *battle.terminal : battle.row;
    const auto& st=row.state;
    const auto& eng=*battle.engine;
    const auto& t=eng.tables();
    const auto& ef=eng.entity_flags();
    const auto& m=st.match;
    const auto& clock=m.timeline;
    TowerReadout tw;
    read_detailed_towers(eng, st, tw);
    out << '[' << st.tick << ',' << int(m.ended) << ',' << (m.ended ? m.winner : -1)
        << ',' << clock.section_left_ms() << ',' << int(clock.overtime()) << ',' << m.tiebreak_ms
        << ',' << clock.full_bar_ms << ',' << std::max(0,m.start_cooldown_ticks-st.tick)
        << ',' << m.sides[human].elixir << ',' << row.causal[1-human].est_opp_elixir_units
        << ",[" << tw.b_crowns << ',' << tw.r_crowns << "],[";
    bool comma=false;
    for (int i=0;i<st.holder.live_count;i++) {
        const auto& er=st.holder.live[i];
        int k=0,s=0,x=0,y=0,hp=-1,mx=-1,flags=0,target=-1,deploy=0,radius=0,left=0,ax=-1,ay=-1;
        std::string_view name;
        if (er.kind==KIND_CHARACTER) {
            const auto& c=st.characters[er.slot];
            if (!c.alive) continue;
            const auto& u=t.units.at(c.unit_id);
            k=c.is_tower ? 2 : 1;
            s=c.side; x=c.x; y=c.y; name=t.str(u.name);
            if(c.has_hit_points){hp=std::max(0,c.hp.hit_points);mx=c.hp.maximum;}
            if(c.is_tower) name=u.king ? "KingTower" : "PrincessTower";
            if(u.king) flags|=64 | ((s ? tw.r_k_awake : tw.b_k_awake) ? 256 : 0);
            if(c.building) flags|=32;
            if(c.air) flags|=16;
            if(c.charged || (c.flags & (ef.charging|ef.dashing))) flags|=2048;
            if((c.flags & ef.hidden) || c.state==GridEntityState::WAITING_TO_DEPLOY ||
                (u.hides_when_not_attacking && move::HideHandler::hidden(c.timers.hide_counter_ms,u.hide_time_ms))) flags|=2;
            for(int j=0;j<c.buffs.count;j++){
                const auto& buff=c.buffs.at(st.buff_pool,j);
                if(!buff.finished && buff.buff_id>=0 && (battle.tables->buff_status_flags.at(buff.buff_id)&BUFF_STAT_INVISIBLE)) flags|=4;
            }
            target=c.reference_id; deploy=std::max(0,c.deploy_countdown); radius=u.collision_radius;
            if(c.building && mx>0 && u.life_time_ms>0) left=int(int64_t(u.life_time_ms)*hp/mx);
        } else if(er.kind==KIND_PROJECTILE) {
            const auto& p=st.projectiles[er.slot].state;
            const auto& pr=t.projectiles.at(p.row_index);
            k=3;s=p.side;x=p.x;y=p.y;ax=p.aim_x;ay=p.aim_y;target=p.target_id;
            name=t.str(pr.name);radius=std::max(pr.radius,pr.projectile_radius);
        } else if(er.kind==KIND_AREA_EFFECT) {
            const auto& a=st.areas[er.slot].state;
            const auto& ar=t.area_effects.at(a.row_index);
            k=4;s=a.side;x=a.x;y=a.y;radius=a.radius_now(ar);left=a.countdown;name=t.str(ar.name);
        } else continue;
        if(comma) out << ',';
        comma=true;
        out << '[' << er.id << ',' << k << ',' << s << ',' << std::quoted(name)
            << ',' << x << ',' << y << ',' << hp << ',' << mx << ',' << flags << ',' << target
            << ',' << deploy << ',' << radius << ',' << left << ',' << ax << ',' << ay << ']';
    }
    out << "],[";
    comma=false;
    // Only the requesting player's own orders may be exposed before deployment.
    for(int i=0;i<st.commands.count;i++) {
        const auto& q=st.commands.items[i];
        if(q.executed || (q.side&1)!=human || q.card_id<0) continue;
        if(comma) out << ',';
        comma=true;
        out << '[' << battle.tables->deployed_card(q.card_id) << ',' << q.x << ',' << q.y << ','
            << std::max(0,q.run_tick-st.tick) << ']';
    }
    out << "],[";
    comma=false;
    for(int side=0;side<2;side++) for(const auto& c:row.history.casts[side]) {
        if(c.index<0 || !c.vid) continue;
        if(comma) out << ',';
        comma=true;
        out << '[' << c.tick << ',' << side << ',' << c.vid << ',' << c.x << ',' << c.y << ']';
    }
    out << "]]";
}
} // namespace

extern "C" CRSIM_V2_API int crsim_web_snapshot(const CrSimV2Battle* b, int seat, int metadata, char* dst, int cap) {
    if(!b || !dst || cap<=0 || unsigned(seat)>1) return -1;
    try {
        std::lock_guard<std::mutex> guard(b->api_mutex);
        if(!b->has_decks) return -2;
        if(metadata>=2 && metadata<=4) return web_strict(*b,seat,dst,cap,metadata);
        // Only the server's new-game initializer can request the legacy D25
        // contract. No timing change on a live battle or any read operation.
        if(metadata==25) {
            if(b->state.tick || b->have_terminal || b->state.commands.count) return -6;
            b->row.state.command_delay_ticks = 25;
            return 0;
        }
        std::ostringstream os;
        if(metadata) web_meta(os,*b->tables);
        else web_board(os,*b,seat);
        const auto data=os.str();
        if(data.size()>=size_t(cap)) return -3;
        std::memcpy(dst,data.c_str(),data.size()+1);
        return int(data.size());
    } catch(const std::exception& e) {set_last_error(e.what()); return -4;}
}
