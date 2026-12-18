// Immutable geometry for the fingerprinted Standard 1v1 map. No BattleState or
// private information survives in this table. See Card::prepare_units for the
// state-dependent column limits and target samples.
#pragma once
namespace physics_v4 {
using namespace crsim;

struct DeploymentMap {
    static constexpr int width=CRSIM_V2_GRID_W, height=CRSIM_V2_GRID_H;
    static constexpr int tiles=width*height;
    static constexpr int origin_x=9000;
    static constexpr int origin_y(int side) noexcept { return side ? 29000 : 3000; }
    uint8_t lane[2*height][2*width];

    struct Travel {
        int speed;
        bool water, even;
        int eta[2][tiles];
    };
    std::vector<Travel> routes;

    // SPAWN_PATHFIND ignores lane and dynamic overlays (CellCostField::
    // cell_cost). Use the actual A* and the 250-unit integer follower only
    // while building the map, retaining the final substep and reach test.
    static int elapsed(const CellGrid& grid, const CellCosts& costs, RouteSearchBuffers& scratch,
                       int speed, bool water, int kx, int ky, int x, int y) noexcept {
        move::MoveRoute route{};
        GridSearchService::route_into(grid,costs,GridEntityState::SPAWN_PATHFIND,
            0,water,false,kx/500,ky/500,x/500,y/500,1,scratch,
            route.nodes,route.count,move::MAX_ROUTE_NODES);
        int cx=kx,cy=ky,dt=0;
        Vec2i direction{};
        bool changed=true;
        while (!route.empty() && dt<=32000/speed+128) {
            ++dt;
            constexpr int cap=move::RouteFollower::SUBSTEP;
            for (int k=speed;k>=0 && !route.empty();k-=cap) {
                const int node=route.last();
                const int wx=(node%grid.width)*500+250, wy=(node/grid.width)*500+250;
                const int dx=wx-cx,dy=wy-cy,d=std::max(1,fixed::guarded_distance(dx,dy));
                if (changed) { direction={dx,dy}; fixed::normalize(direction,256); changed=false; }
                const int step=std::min({k,cap,d});
                cx+=(dx*256/d)*step/256; cy+=(dy*256/d)*step/256;
                if (direction.x*(wx-cx)/256+direction.y*(wy-cy)/256 <= speed) {
                    route.pop(); changed=true;
                }
            }
        }
        return dt;
    }
    const Travel* find(int speed, bool water, bool even) const noexcept {
        for (const auto& r:routes)
            if (r.speed==speed && r.water==water && r.even==even) return &r;
        return nullptr;
    }
    explicit DeploymentMap(const CrSimV2Tables& ct) {
        const auto& map=ct.compiled->cell_map_view;
        CellGrid grid(ct.compiled->tile_map);
        if (map.width!=2*width || map.height!=2*height)
            throw std::logic_error("unexpected deployment map size");
        for (int y=0;y<map.height;++y) for (int x=0;x<map.width;++x)
            lane[y][x]=uint8_t(deploy_lane_assignment(map,x*500,y*500,-1,0));
        auto scratch=std::make_unique<RouteSearchBuffers>();
        for (int i=1;i<=189;++i) {
            const auto& card=ct.compiled->deploy_cards.at(ct.v2_card_to_table_card[i]);
            if (!card.total() || !card.unit_at(0).spawn_pathfind_speed) continue;
            for (int k=0;k<std::min(card.total(),MAX_PLACED_UNITS);++k) {
                const auto& member=card.unit_at(k);
                const int speed=member.spawn_pathfind_speed;
                if (speed<=0 || member.unit_id<0) continue;
                const auto& u=ct.tables.units.at(member.unit_id);
                const bool water=u.hovering || u.jump_enabled, even=is_even_footprint_building(card);
                if (find(speed,water,even)) continue;
                auto& r=routes.emplace_back();
                r.speed=speed; r.water=water; r.even=even;
                for (int s=0;s<2;++s) for (int i=0;i<tiles;++i) {
                    int x,y;
                    world_tile_to_world_units(i%width,i/width,even,x,y);
                    r.eta[s][i]=elapsed(grid,ct.compiled->cell_costs,*scratch,speed,water,
                                        origin_x,origin_y(s),x,y);
                }
            }
        }
    }
};

// validate() checks the full CRTB, projection and vocabulary digest before
// this is called. Every accepted handle in the process uses the same map.
inline const DeploymentMap& deployment_map(const CrSimV2Tables& ctx) {
    static const DeploymentMap map(ctx);
    return map;
}
} // namespace physics_v4
