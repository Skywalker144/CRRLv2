// Zero-copy V2 C-ABI & Multi-Threaded Batched VecEnv for C++17 CRSim (`libcrsim_v2`).
// Strict flags: -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off
// Pure cross-platform C++17 (no <windows.h>); zero heap allocation in step()/PhysGhost/AbilityGhost.
#define CRSIM_V2_BUILD_DLL 1

#include "crsim/sim_capi_v2.h"
#include "crsim/battle_world.hpp"

#include <algorithm>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

using namespace crsim;

// Thread-local last error buffer
thread_local std::string g_v2_last_error;

void set_last_error(std::string_view msg) noexcept {
    try {
        g_v2_last_error = msg;
    } catch (...) {
    }
}

void clear_last_error() noexcept {
    g_v2_last_error.clear();
}

std::atomic<int32_t> g_v2_step_exc_logged{0};

inline bool safe_engine_step(BattleEngine& eng, BattleState& st, const char* tag,
                             BoardObserver* board = nullptr) noexcept {
    try {
        if (board) eng.step_observed(st, *board);
        else eng.step(st);
        return true;
    } catch (const std::exception& exc) {
        int32_t prev = g_v2_step_exc_logged.fetch_add(1, std::memory_order_relaxed);
        if (prev < 32) {
            std::fprintf(
                stderr,
                "[crsim_v2][WARN] caught %s exception at tick=%d (#%d): %s\n",
                tag,
                st.tick,
                prev + 1,
                exc.what());
            std::fflush(stderr);
        }
        set_last_error(exc.what());
        return false;
    } catch (...) {
        int32_t prev = g_v2_step_exc_logged.fetch_add(1, std::memory_order_relaxed);
        if (prev < 32) {
            std::fprintf(
                stderr,
                "[crsim_v2][WARN] caught unknown %s exception at tick=%d (#%d)\n",
                tag,
                st.tick,
                prev + 1);
            std::fflush(stderr);
        }
        set_last_error("unknown simulator exception");
        return false;
    }
}

inline float clampf(float v, float lo, float hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float symlog10(float v) noexcept {
    if (v <= 0.0f) return 0.0f;
    return std::log1p(v) * 0.1f;
}

inline uint64_t splitmix64_next(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline uint64_t fnv1a_mix_u64(uint64_t h, uint64_t v) noexcept {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h *= 0xbf58476d1ce4e5b9ULL;
    return h ^ (h >> 31);
}

inline void world_units_to_self_units(
    int32_t observer_side, int32_t wx, int32_t wy, int32_t& out_x, int32_t& out_y) noexcept {
    if ((observer_side & 1) == 0) {
        out_x = wx;
        out_y = wy;
    } else {
        out_x = ARENA_W - wx;
        out_y = ARENA_H - wy;
    }
}

inline bool str_contains_icase(std::string_view hay, std::string_view needle) noexcept {
    if (needle.empty() || needle.size() > hay.size()) return false;
    const size_t limit = hay.size() - needle.size() + 1;
    for (size_t i = 0; i < limit; ++i) {
        bool ok = true;
        for (size_t j = 0; j < needle.size(); ++j) {
            unsigned char a = static_cast<unsigned char>(hay[i + j]);
            unsigned char b = static_cast<unsigned char>(needle[j]);
            if (std::tolower(a) != std::tolower(b)) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

// Precomputed buff status bits (read-only after CrSimV2Tables load)
constexpr uint8_t BUFF_STAT_FROZEN    = 1u << 0;
constexpr uint8_t BUFF_STAT_SLOWED    = 1u << 1;
constexpr uint8_t BUFF_STAT_RAGED     = 1u << 2;
constexpr uint8_t BUFF_STAT_STUNNED   = 1u << 3;
constexpr uint8_t BUFF_STAT_INVISIBLE = 1u << 4;

constexpr int32_t kMirrorV2Id      = 123;
constexpr int32_t kMergeMaidenV2Id = 124;

} // namespace

// ============================================================================
// Internal V2 Handle Definitions
// ============================================================================
namespace physics_v4 { struct Tables; }

struct CrSimV2Tables {
    std::shared_ptr<const physics_v4::Tables> phys;
    GameTables tables;
    std::shared_ptr<const CompiledBattleTables> compiled;

    // Exact V2 vocabulary mappings (supplied by train_v2/schema_v2.py)
    std::array<int32_t, CRSIM_V2_V_CARD> v2_card_to_table_card{};
    std::array<int32_t, CRSIM_V2_N_ABILITIES> v2_ability_to_table{};
    std::array<int32_t, CRSIM_V2_N_TOWER_TROOPS> v2_tower_to_support{};
    std::array<int32_t, CRSIM_V2_N_TOWER_TROOPS> tower_spawn_group_id{};

    // Derived per-V2-card metadata
    std::array<uint8_t, CRSIM_V2_V_CARD> v2_card_is_even_fp{};
    std::array<int32_t, CRSIM_V2_V_CARD> v2_card_cost{};
    std::array<uint8_t, CRSIM_V2_V_CARD> v2_card_category{}; // 0=troop, 1=bldg, 2=spell
    std::array<uint8_t, CRSIM_V2_V_CARD> v2_card_deploy_anywhere{};
    std::array<int32_t, CRSIM_V2_V_CARD> v2_card_to_base{};
    std::array<int32_t, CRSIM_V2_V_CARD> v2_card_form{};
    std::array<uint8_t, CRSIM_V2_V_CARD> v2_card_is_champion{};
    std::array<int32_t, CRSIM_V2_V_CARD> v2_card_evo_cycles{};
    std::array<int32_t, CRSIM_V2_N_BASE_CARDS + 1> v2_base_to_evo{};
    std::array<int32_t, CRSIM_V2_N_BASE_CARDS + 1> v2_base_to_hero{};
    std::array<float, CRSIM_V2_V_CARD> v2_spell_ct_dmg_l11{};
    std::array<int32_t, CRSIM_V2_V_CARD> v2_spell_radius{};

    // Reverse lookups from GameTables rows -> V2 vocab
    std::vector<int32_t> table_card_to_v2_card;
    std::vector<int32_t> table_ability_to_v2; // returns [190..224] or 0
    std::vector<int32_t> table_unit_to_v2_card;
    std::vector<int32_t> table_proj_to_v2_card;
    std::vector<int32_t> table_aoe_to_v2_card;
    std::vector<float>   table_unit_elixir_weight;
    std::vector<uint8_t> buff_status_flags;

    int32_t map_table_card(int32_t tcid) const noexcept {
        if (tcid < 0 || static_cast<size_t>(tcid) >= table_card_to_v2_card.size()) return 0;
        return table_card_to_v2_card[static_cast<size_t>(tcid)];
    }

    int32_t deployed_card(int32_t tcid) const noexcept {
        int32_t id = map_table_card(tcid);
        if (id > 0 || tcid < 0) return id;
        // The ground and air rows are options, not independent deck cards.
        const auto parent = v2_card_to_table_card[kMergeMaidenV2Id];
        if (parent >= 0) {
            const auto& options = tables.cards[parent].variant_options;
            for (int i = 0; i < options.count; ++i) {
                if (tables.variant_options[options.offset + i].spell_card_id == tcid) return kMergeMaidenV2Id;
            }
        }
        return 0;
    }

    int32_t map_ability_row(int32_t ab_row) const noexcept {
        if (ab_row < 0 || static_cast<size_t>(ab_row) >= table_ability_to_v2.size()) return 0;
        return table_ability_to_v2[static_cast<size_t>(ab_row)];
    }
};

#include "physics_v4.hpp"

namespace {

// ============================================================================
// Tower Readout & Helpers
// ============================================================================
struct TowerReadout {
    float b_pl_hp = 0.0f, b_pl_max = 3052.0f;
    float b_pr_hp = 0.0f, b_pr_max = 3052.0f;
    float b_k_hp = 0.0f,  b_k_max = 4824.0f;
    float r_pl_hp = 0.0f, r_pl_max = 3052.0f;
    float r_pr_hp = 0.0f, r_pr_max = 3052.0f;
    float r_k_hp = 0.0f,  r_k_max = 4824.0f;
    bool b_pl_alive = false, b_pr_alive = false, b_k_alive = false;
    bool r_pl_alive = false, r_pr_alive = false, r_k_alive = false;
    bool b_k_awake = false, r_k_awake = false;
    int32_t b_crowns = 0, r_crowns = 0;
    int32_t b_pl_x = 3500,  b_pl_y = 6500;
    int32_t b_pr_x = 14500, b_pr_y = 6500;
    int32_t b_k_x = 9000,   b_k_y = 3000;
    int32_t r_pl_x = 3500,  r_pl_y = 25500;
    int32_t r_pr_x = 14500, r_pr_y = 25500;
    int32_t r_k_x = 9000,   r_k_y = 29000;
    int32_t b_pl_slot = -1, b_pr_slot = -1, b_k_slot = -1;
    int32_t r_pl_slot = -1, r_pr_slot = -1, r_k_slot = -1;
    int32_t b_pl_id = INVALID_ENTITY_ID, b_pr_id = INVALID_ENTITY_ID, b_k_id = INVALID_ENTITY_ID;
    int32_t r_pl_id = INVALID_ENTITY_ID, r_pr_id = INVALID_ENTITY_ID, r_k_id = INVALID_ENTITY_ID;
};

void read_detailed_towers(
    const BattleEngine& eng, const BattleState& st, TowerReadout& out) noexcept {
    out = TowerReadout{};
    const GameTables& tbl = eng.tables();
    const uint64_t inactive_bit = eng.entity_flags().inactive;

    for (int32_t side = 0; side < 2; ++side) {
        int16_t ks = st.king_slot[side];
        if (ks >= 0 && st.characters[ks].in_use) {
            const CharacterSlot& k = st.characters[ks];
            float hp = (k.alive && k.has_hit_points) ? static_cast<float>(std::max(0, k.hp.hit_points)) : 0.0f;
            float mhp = k.has_hit_points ? static_cast<float>(std::max(1, k.hp.maximum)) : 4824.0f;
            bool awake = k.alive && (st.tick >= 1) && ((k.flags & inactive_bit) == 0);
            if (side == 0) {
                out.b_k_hp = hp; out.b_k_max = mhp;
                out.b_k_alive = k.alive && hp > 0.0f;
                out.b_k_awake = awake;
                out.b_k_x = k.x; out.b_k_y = k.y;
                out.b_k_slot = ks; out.b_k_id = k.id;
            } else {
                out.r_k_hp = hp; out.r_k_max = mhp;
                out.r_k_alive = k.alive && hp > 0.0f;
                out.r_k_awake = awake;
                out.r_k_x = k.x; out.r_k_y = k.y;
                out.r_k_slot = ks; out.r_k_id = k.id;
            }
        }
    }

    for (int32_t i = 0; i < st.holder.live_count; ++i) {
        const EntityRef& er = st.holder.live[i];
        if (er.kind != KIND_CHARACTER) continue;
        const CharacterSlot& c = st.characters[er.slot];
        if (!c.is_tower || !c.alive) continue;
        const UnitRow& u = tbl.units[static_cast<size_t>(c.unit_id)];
        if (!u.summoner_tower) continue;
        float hp = c.has_hit_points ? static_cast<float>(std::max(0, c.hp.hit_points)) : 0.0f;
        float mhp = c.has_hit_points ? static_cast<float>(std::max(1, c.hp.maximum)) : 3052.0f;
        bool is_world_left = (c.x < (ARENA_W / 2));
        if ((c.side & 1) == 0) {
            if (is_world_left) {
                out.b_pl_hp = hp; out.b_pl_max = mhp; out.b_pl_alive = hp > 0.0f;
                out.b_pl_x = c.x; out.b_pl_y = c.y; out.b_pl_slot = er.slot; out.b_pl_id = c.id;
            } else {
                out.b_pr_hp = hp; out.b_pr_max = mhp; out.b_pr_alive = hp > 0.0f;
                out.b_pr_x = c.x; out.b_pr_y = c.y; out.b_pr_slot = er.slot; out.b_pr_id = c.id;
            }
        } else {
            if (is_world_left) {
                out.r_pl_hp = hp; out.r_pl_max = mhp; out.r_pl_alive = hp > 0.0f;
                out.r_pl_x = c.x; out.r_pl_y = c.y; out.r_pl_slot = er.slot; out.r_pl_id = c.id;
            } else {
                out.r_pr_hp = hp; out.r_pr_max = mhp; out.r_pr_alive = hp > 0.0f;
                out.r_pr_x = c.x; out.r_pr_y = c.y; out.r_pr_slot = er.slot; out.r_pr_id = c.id;
            }
        }
    }

    if (!out.r_k_alive) {
        out.b_crowns = 3;
    } else {
        out.b_crowns = (out.r_pl_alive ? 0 : 1) + (out.r_pr_alive ? 0 : 1);
    }
    if (!out.b_k_alive) {
        out.r_crowns = 3;
    } else {
        out.r_crowns = (out.b_pl_alive ? 0 : 1) + (out.b_pr_alive ? 0 : 1);
    }
}

// Fast world-frame 6-tower HP readout [b_pl, b_pr, b_k, r_pl, r_pr, r_k]
void read_tower_hps_world(const BattleState& st, const GameTables& tbl, float out_hp[6]) noexcept {
    out_hp[0] = out_hp[1] = out_hp[2] = out_hp[3] = out_hp[4] = out_hp[5] = 0.0f;
    for (int32_t side = 0; side < 2; ++side) {
        int16_t ks = st.king_slot[side];
        if (ks >= 0 && st.characters[ks].in_use) {
            const CharacterSlot& k = st.characters[ks];
            if (k.alive && k.has_hit_points) {
                out_hp[side == 0 ? 2 : 5] = static_cast<float>(std::max(0, k.hp.hit_points));
            }
        }
    }
    for (int32_t i = 0; i < st.holder.live_count; ++i) {
        const EntityRef& er = st.holder.live[i];
        if (er.kind != KIND_CHARACTER) continue;
        const CharacterSlot& c = st.characters[er.slot];
        if (!c.is_tower || !c.alive || !c.has_hit_points) continue;
        const UnitRow& u = tbl.units[static_cast<size_t>(c.unit_id)];
        if (!u.summoner_tower) continue;
        int32_t base = ((c.side & 1) == 0) ? 0 : 3;
        int32_t lr = (c.x < (ARENA_W / 2)) ? 0 : 1;
        out_hp[base + lr] = static_cast<float>(std::max(0, c.hp.hit_points));
    }
}

// setup_towers() is the only source of tower slots. No tower is spawned
// during combat. A slot reused by a later unit must not resurrect a tower.
struct TowerSlots {
    int32_t slot[6];
    explicit TowerSlots(const TowerReadout& tw) noexcept
        : slot{tw.b_pl_slot, tw.b_pr_slot, tw.b_k_slot, tw.r_pl_slot, tw.r_pr_slot, tw.r_k_slot} {}

    void read(const BattleState& st, float hp[6]) const noexcept {
        for (int i = 0; i < 6; ++i) {
            const int s = i == 2 ? st.king_slot[0] : (i == 5 ? st.king_slot[1] : slot[i]);
            hp[i] = 0;
            if (s < 0) continue;
            const auto& c = st.characters[s];
            if (c.in_use && (i % 3 == 2 || c.is_tower) && c.alive && c.has_hit_points)
                hp[i] = static_cast<float>(std::max(0, c.hp.hit_points));
        }
    }
};

// Map world tower index [0..5] = [b_pl, b_pr, b_k, r_pl, r_pr, r_k] -> self-frame [own_L, own_R, own_K, opp_L, opp_R, opp_K]
inline constexpr int32_t world_tower_to_self_idx(int32_t observer_side, int32_t world_idx) noexcept {
    if ((observer_side & 1) == 0) return world_idx;
    // Red observer: own_L = r_pr(4), own_R = r_pl(3), own_K = r_k(5), opp_L = b_pr(1), opp_R = b_pl(0), opp_K = b_k(2)
    constexpr int32_t kMap[6] = {4, 3, 5, 1, 0, 2};
    return kMap[world_idx];
}

inline constexpr int32_t self_tower_to_world_idx(int32_t observer_side, int32_t self_idx) noexcept {
    return world_tower_to_self_idx(observer_side, self_idx); // involution!
}

// ============================================================================
// Deploy Mask Topology Hash & Dynamic Search-Card Cache (V2-aware!)
// ============================================================================
uint64_t compute_deploy_topo_hash(const MaskEntity* entities, int32_t count) noexcept {
    uint64_t h = 0xcbf29ce484222325ULL;
    int32_t active = 0;
    for (int32_t i = 0; i < count; ++i) {
        const MaskEntity& e = entities[i];
        if (!DeployMask::reads(e)) continue;
        ++active;
        uint64_t packed =
            (static_cast<uint64_t>(static_cast<uint32_t>(e.x)) << 32)
            | static_cast<uint64_t>(static_cast<uint32_t>(e.y));
        h = fnv1a_mix_u64(h, packed);
        uint64_t meta =
            (static_cast<uint64_t>(e.side & 0xFF) << 40)
            | (static_cast<uint64_t>(e.building ? 1 : 0) << 39)
            | (static_cast<uint64_t>(e.summoner ? 1 : 0) << 38)
            | (static_cast<uint64_t>(e.summoner_tower ? 1 : 0) << 37)
            | (static_cast<uint64_t>(e.footprint & 0xFF) << 24)
            | (static_cast<uint64_t>(e.no_deploy_size_w & 0xFFF) << 12)
            | static_cast<uint64_t>(e.no_deploy_size_h & 0xFFF);
        h = fnv1a_mix_u64(h, meta);
    }
    h = fnv1a_mix_u64(h, static_cast<uint64_t>(active));
    return (h == 0ULL) ? 1ULL : h;
}

void compute_self_frame_legal_tile_mask(
    const BattleEngine& eng,
    const DeployCard& dc,
    int32_t side,
    const MaskEntity* masks,
    int32_t mask_n,
    uint8_t* out_mask_576) noexcept {
    const bool even_fp = is_even_footprint_building(dc);

    if (dc.is_spell()
        && dc.can_deploy_on_enemy_side
        && dc.can_place_on_buildings
        && dc.can_place_on_water
        && !dc.full_lane_deploy
        && !dc.touchdown_limited_deploy
        && dc.deploy_w_tile_margin == 0
        && dc.deploy_start_y == 0
        && dc.deploy_end_y == 0) {
        std::memset(out_mask_576, 1, CRSIM_V2_N_TILES);
        return;
    }

    DeployMaskGrid mgrid = PlacementSearch::mask(eng.cell_map_view(), dc, side, masks, mask_n);
    DeployMaskGrid lands = PlacementSearch::landing_tiles(eng.cell_map_view(), dc, mgrid);

    std::memset(out_mask_576, 0, CRSIM_V2_N_TILES);
    const int32_t s = side & 1;
    for (int32_t row_w = 0; row_w < CRSIM_V2_GRID_H; ++row_w) {
        for (int32_t col_w = 0; col_w < CRSIM_V2_GRID_W; ++col_w) {
            if (lands.open[row_w * CRSIM_V2_GRID_W + col_w] == 0) continue;
            if (even_fp && (col_w <= 0 || row_w <= 0)) continue;
            int32_t tx_s = 0, ty_s = 0;
            world_tile_to_self_tile(s, col_w, row_w, even_fp, tx_s, ty_s);
            if (even_fp && (tx_s <= 0 || ty_s <= 0)) continue;
            if (tx_s >= 0 && tx_s < CRSIM_V2_GRID_W && ty_s >= 0 && ty_s < CRSIM_V2_GRID_H) {
                out_mask_576[ty_s * CRSIM_V2_GRID_W + tx_s] = 1u;
            }
        }
    }
}

struct DeployMaskCacheV2 {
    uint64_t deck_topo_hash[2][MAX_DECK_SIZE] = {};
    int32_t  deck_search_cid[2][MAX_DECK_SIZE] = {};
    uint8_t  deck_mask[2][MAX_DECK_SIZE][CRSIM_V2_N_TILES] = {};
    int32_t  deck_legal_count[2][MAX_DECK_SIZE] = {};

    uint64_t std_ground_topo[2] = {};
    uint8_t  std_ground_mask[2][CRSIM_V2_N_TILES] = {};
    int32_t  std_ground_count[2] = {};

    uint64_t std_air_topo[2] = {};
    uint8_t  std_air_mask[2][CRSIM_V2_N_TILES] = {};
    int32_t  std_air_count[2] = {};

    uint64_t std_own_spell_topo[2] = {};
    uint8_t  std_own_spell_mask[2][CRSIM_V2_N_TILES] = {};
    int32_t  std_own_spell_count[2] = {};

    void clear() noexcept {
        std::memset(deck_topo_hash, 0, sizeof(deck_topo_hash));
        for (int32_t s = 0; s < 2; ++s) {
            for (int32_t k = 0; k < MAX_DECK_SIZE; ++k) {
                deck_search_cid[s][k] = INVALID_ROW_INDEX;
            }
        }
        std::memset(std_ground_topo, 0, sizeof(std_ground_topo));
        std::memset(std_air_topo, 0, sizeof(std_air_topo));
        std::memset(std_own_spell_topo, 0, sizeof(std_own_spell_topo));
    }

    static bool is_std_ground_troop(const DeployCard& dc) noexcept {
        const DeployUnitInfo* pu = dc.placement_unit();
        return !dc.is_spell() && pu != nullptr && !pu->building && pu->flying_height <= 0
            && !dc.can_deploy_on_enemy_side && !dc.can_place_on_buildings && !dc.can_place_on_water
            && !dc.full_lane_deploy && !dc.touchdown_limited_deploy
            && dc.deploy_w_tile_margin == 0 && dc.deploy_start_y == 0 && dc.deploy_end_y == 0;
    }

    static bool is_std_air_troop(const DeployCard& dc) noexcept {
        const DeployUnitInfo* pu = dc.placement_unit();
        return !dc.is_spell() && pu != nullptr && !pu->building && pu->flying_height > 0
            && !dc.can_deploy_on_enemy_side && !dc.can_place_on_buildings
            && !dc.full_lane_deploy && !dc.touchdown_limited_deploy
            && dc.deploy_w_tile_margin == 0 && dc.deploy_start_y == 0 && dc.deploy_end_y == 0;
    }

    static bool is_std_own_spell(const DeployCard& dc) noexcept {
        return dc.is_spell() && !dc.can_deploy_on_enemy_side
            && dc.can_place_on_buildings && dc.can_place_on_water
            && !dc.full_lane_deploy && !dc.touchdown_limited_deploy
            && dc.deploy_w_tile_margin == 0 && dc.deploy_start_y == 0 && dc.deploy_end_y == 0;
    }

    const uint8_t* get_or_compute(
        const BattleEngine& eng,
        int32_t side,
        int32_t deck_idx,
        int32_t search_table_card_id,
        uint64_t topo_hash,
        const MaskEntity* masks,
        int32_t mask_n,
        int32_t& out_legal_count) noexcept {
        const int32_t s = side & 1;
        if (deck_idx >= 0 && deck_idx < MAX_DECK_SIZE
            && deck_topo_hash[s][deck_idx] == topo_hash
            && deck_search_cid[s][deck_idx] == search_table_card_id) {
            out_legal_count = deck_legal_count[s][deck_idx];
            return deck_mask[s][deck_idx];
        }

        const DeployCard& dc = eng.deploy_card(search_table_card_id);
        uint8_t* dst = deck_mask[s][deck_idx];

        if (is_std_ground_troop(dc)) {
            if (std_ground_topo[s] != topo_hash) {
                compute_self_frame_legal_tile_mask(eng, dc, s, masks, mask_n, std_ground_mask[s]);
                int32_t cnt = 0;
                for (int32_t i = 0; i < CRSIM_V2_N_TILES; ++i) cnt += std_ground_mask[s][i];
                std_ground_count[s] = cnt;
                std_ground_topo[s] = topo_hash;
            }
            std::memcpy(dst, std_ground_mask[s], CRSIM_V2_N_TILES);
            deck_legal_count[s][deck_idx] = std_ground_count[s];
            deck_topo_hash[s][deck_idx] = topo_hash;
            deck_search_cid[s][deck_idx] = search_table_card_id;
            out_legal_count = std_ground_count[s];
            return dst;
        }
        if (is_std_air_troop(dc)) {
            if (std_air_topo[s] != topo_hash) {
                compute_self_frame_legal_tile_mask(eng, dc, s, masks, mask_n, std_air_mask[s]);
                int32_t cnt = 0;
                for (int32_t i = 0; i < CRSIM_V2_N_TILES; ++i) cnt += std_air_mask[s][i];
                std_air_count[s] = cnt;
                std_air_topo[s] = topo_hash;
            }
            std::memcpy(dst, std_air_mask[s], CRSIM_V2_N_TILES);
            deck_legal_count[s][deck_idx] = std_air_count[s];
            deck_topo_hash[s][deck_idx] = topo_hash;
            deck_search_cid[s][deck_idx] = search_table_card_id;
            out_legal_count = std_air_count[s];
            return dst;
        }
        if (is_std_own_spell(dc)) {
            if (std_own_spell_topo[s] != topo_hash) {
                compute_self_frame_legal_tile_mask(eng, dc, s, masks, mask_n, std_own_spell_mask[s]);
                int32_t cnt = 0;
                for (int32_t i = 0; i < CRSIM_V2_N_TILES; ++i) cnt += std_own_spell_mask[s][i];
                std_own_spell_count[s] = cnt;
                std_own_spell_topo[s] = topo_hash;
            }
            std::memcpy(dst, std_own_spell_mask[s], CRSIM_V2_N_TILES);
            deck_legal_count[s][deck_idx] = std_own_spell_count[s];
            deck_topo_hash[s][deck_idx] = topo_hash;
            deck_search_cid[s][deck_idx] = search_table_card_id;
            out_legal_count = std_own_spell_count[s];
            return dst;
        }

        compute_self_frame_legal_tile_mask(eng, dc, s, masks, mask_n, dst);
        int32_t cnt = 0;
        for (int32_t i = 0; i < CRSIM_V2_N_TILES; ++i) cnt += dst[i];
        deck_legal_count[s][deck_idx] = cnt;
        deck_topo_hash[s][deck_idx] = topo_hash;
        deck_search_cid[s][deck_idx] = search_table_card_id;
        out_legal_count = cnt;
        return dst;
    }
};

// ============================================================================
// Deterministic Public Opponent Tracker (100% FAIR, ZERO hidden-state reads!)
// ============================================================================
struct TrackedCollectorV2 {
    int32_t entity_id = INVALID_ENTITY_ID;
    int32_t timer_ms = 0;
    int32_t period_ms = 15000;
    int32_t collect_amount = 1;
    int32_t mana_on_death = 1;
    bool seen = false;
};

struct TrackedDeathElixirV2 {
    int32_t entity_id = INVALID_ENTITY_ID;
    int32_t mana_milli = 0;
    bool seen = false;
};

struct TrackedOppAbilityV2 {
    int32_t entity_id = INVALID_ENTITY_ID;
    int32_t card_v2_id = 0;
    int32_t ability_v2_id = 0;
    int32_t mana_cost = 0;
    int32_t cooldown_full_ms = 1000;
    bool was_casting = false;
    bool seen = false;
};

struct OppCycleEntryV2 {
    int32_t v2_card_id = 0;      // resolved V2 card ID (base or evo/hero)
    int32_t base_v2_id = 0;      // canonical base V2 card ID in [1..124]
    int32_t last_form = CRSIM_V2_FORM_BASIC;
    int32_t last_tick = 0;
    int32_t plays_since = 0;
    int32_t times_played = 0;
    int32_t cost = 0;
    float last_x_norm = 0.5f;
    float last_y_norm = 0.5f;
    bool seen_evo = false;
    bool seen_hero = false;
    int32_t public_evo_count = 0;
    int32_t public_evo_cycles = 0;
    int32_t ability_cd_rem_ms = 0;
    int32_t ability_cd_full_ms = 1000;
    bool valid = false;
};

struct OppRecentEventV2 {
    int32_t v2_card_id = 0;
    int32_t form = CRSIM_V2_FORM_BASIC;
    int32_t tick = 0;
    int32_t cost = 0;
    float x_norm = 0.5f;
    float y_norm = 0.5f;
    bool is_ability = false;
    bool valid = false;
};

struct CausalTrackerV2 {
    int32_t est_opp_elixir_units = 5 * ELIXIR_SCALE;
    int32_t opp_production_stop_ms = 0;
    int32_t last_opp_deploy_counter = 0;
    float uncertainty = 0.0f;

    TrackedCollectorV2 opp_collectors[8] = {};
    int32_t opp_collector_count = 0;

    TrackedDeathElixirV2 own_death_mana_units[16] = {};
    int32_t own_death_mana_count = 0;

    TrackedOppAbilityV2 opp_champs[4] = {};
    int32_t opp_champ_count = 0;

    OppCycleEntryV2 opp_cycle[CRSIM_V2_N_OPP_CYCLE] = {};
    int32_t opp_cycle_count = 0;

    // 16-step ring buffer (head = next write slot, count in [0..16])
    OppRecentEventV2 opp_recent[CRSIM_V2_N_OPP_RECENT] = {};
    int32_t opp_recent_head = 0;
    int32_t opp_recent_count = 0;

    void reset(int32_t starting_elixir) noexcept {
        *this = CausalTrackerV2{};
        est_opp_elixir_units = starting_elixir * ELIXIR_SCALE;
    }

    void push_recent(const OppRecentEventV2& ev) noexcept {
        opp_recent[opp_recent_head] = ev;
        opp_recent_head = (opp_recent_head + 1) % CRSIM_V2_N_OPP_RECENT;
        if (opp_recent_count < CRSIM_V2_N_OPP_RECENT) ++opp_recent_count;
    }

    // Retrieve k-th most recent event (k=0 is latest)
    const OppRecentEventV2* recent_at(int32_t k) const noexcept {
        if (k < 0 || k >= opp_recent_count) return nullptr;
        int32_t idx = (opp_recent_head - 1 - k + CRSIM_V2_N_OPP_RECENT * 2) % CRSIM_V2_N_OPP_RECENT;
        return &opp_recent[idx];
    }

    void update_after_tick(
        const CrSimV2Tables& ct,
        const BattleEngine& eng,
        const BattleState& st,
        int32_t observer_side,
        int32_t prev_full_bar_ms,
        bool was_active_regen) noexcept {
        const int32_t obs_s = observer_side & 1;
        const int32_t opp_s = 1 - obs_s;
        const int32_t max_mana = st.match.max_mana;
        const int32_t cap = max_mana * ELIXIR_SCALE;
        const GameTables& tbl = ct.tables;

        // Tick down public opponent ability cooldown estimates
        for (int32_t ci = 0; ci < opp_cycle_count; ++ci) {
            if (opp_cycle[ci].ability_cd_rem_ms > 0) {
                opp_cycle[ci].ability_cd_rem_ms = std::max(0, opp_cycle[ci].ability_cd_rem_ms - TICK_MS);
            }
        }

        // 1. Public timeline regen
        if (was_active_regen && prev_full_bar_ms > 0) {
            if (opp_production_stop_ms >= 1) {
                opp_production_stop_ms = std::max(opp_production_stop_ms, TICK_MS) - TICK_MS;
            } else {
                int32_t step = fixed::div(wrap_mul(max_mana, 500000), prev_full_bar_ms);
                if (step >= 1) {
                    est_opp_elixir_units = std::min(cap, est_opp_elixir_units + step);
                }
            }
        }

        // 2. Public opponent card deployment detection (ONLY after visible deployment!)
        const MatchSide& opp_ms = st.match.sides[opp_s];
        if (opp_ms.deploy_counter > last_opp_deploy_counter) {
            int32_t dep_idx = opp_ms.deploy_counter - 1;
            int32_t card_cost = opp_ms.has_last_played ? opp_ms.last_played.cost : 0;
            int32_t stop_ms = opp_ms.has_last_played ? opp_ms.last_played.elixir_production_stop_time_ms : 0;
            int32_t base_tcid = opp_ms.has_last_played ? opp_ms.last_played.card_id : INVALID_ROW_INDEX;
            int32_t played_field = opp_ms.has_last_played ? opp_ms.last_played_field : EVO_FIELD_NONE;
            int32_t played_opt = opp_ms.has_last_played ? opp_ms.last_played_option : -1;

            int32_t eff_tcid = base_tcid;
            int32_t v2_form = CRSIM_V2_FORM_BASIC;
            if (opp_ms.has_last_played) {
                if (opp_ms.last_played.mirror) {
                    v2_form = CRSIM_V2_FORM_MIRRORED;
                } else if (opp_ms.last_played.variant.valid
                           && played_opt >= 0 && played_opt < opp_ms.last_played.variant.option_count) {
                    card_cost = opp_ms.last_played.variant.options[played_opt].cost;
                    stop_ms = opp_ms.last_played.variant.options[played_opt].elixir_production_stop_time_ms;
                } else if (played_field == EVO_FIELD_EVOLVED) {
                    MatchCardRef ref = opp_ms.last_played.form_row(MatchCard::EVO_FORM);
                    if (ref.valid) {
                        eff_tcid = ref.card_id;
                        card_cost = ref.cost;
                        stop_ms = ref.elixir_production_stop_time_ms;
                    }
                    v2_form = CRSIM_V2_FORM_EVO;
                } else if (played_field == EVO_FIELD_HERO) {
                    MatchCardRef ref = opp_ms.last_played.form_row(MatchCard::HERO_FORM);
                    if (ref.valid) {
                        eff_tcid = ref.card_id;
                        card_cost = ref.cost;
                        stop_ms = ref.elixir_production_stop_time_ms;
                    }
                    v2_form = CRSIM_V2_FORM_HERO;
                }
            }

            int32_t spend_units = card_cost * ELIXIR_SCALE;
            if (est_opp_elixir_units < spend_units) {
                uncertainty += static_cast<float>(spend_units - est_opp_elixir_units) / static_cast<float>(ELIXIR_SCALE);
                est_opp_elixir_units = 0;
            } else {
                est_opp_elixir_units -= spend_units;
            }
            if (stop_ms >= 1) {
                opp_production_stop_ms = stop_ms;
            }

            // Locate visible landing position
            int32_t wx = ARENA_W / 2;
            int32_t wy = (opp_s == 0) ? 8000 : 24000;
            bool found_pos = false;
            for (int32_t i = 0; i < st.holder.live_count && !found_pos; ++i) {
                const EntityRef& er = st.holder.live[i];
                if (er.kind == KIND_CHARACTER) {
                    const CharacterSlot& c = st.characters[er.slot];
                    if ((c.side & 1) == opp_s && c.deploy_index == dep_idx) {
                        wx = c.x; wy = c.y; found_pos = true;
                    }
                } else if (er.kind == KIND_PROJECTILE) {
                    const ProjectileState& p = st.projectiles[er.slot].state;
                    if ((p.side & 1) == opp_s && p.deploy_index == dep_idx) {
                        wx = p.aim_x; wy = p.aim_y; found_pos = true;
                    }
                } else if (er.kind == KIND_AREA_EFFECT) {
                    const AreaEffectState& a = st.areas[er.slot].state;
                    if ((a.side & 1) == opp_s && a.cast_id == dep_idx) {
                        wx = a.x; wy = a.y; found_pos = true;
                    }
                }
            }
            int32_t sx = 0, sy = 0;
            world_units_to_self_units(obs_s, wx, wy, sx, sy);
            float x_norm = clampf(static_cast<float>(sx) / static_cast<float>(ARENA_W), 0.0f, 1.0f);
            float y_norm = clampf(static_cast<float>(sy) / static_cast<float>(ARENA_H), 0.0f, 1.0f);

            int32_t eff_v2 = ct.map_table_card(eff_tcid);
            int32_t base_v2 = ct.map_table_card(base_tcid);
            if (base_v2 <= 0 && eff_v2 > 0 && eff_v2 < CRSIM_V2_V_CARD) {
                base_v2 = ct.v2_card_to_base[static_cast<size_t>(eff_v2)];
            }
            if (eff_v2 <= 0) eff_v2 = base_v2;

            if (base_v2 > 0) {
                OppRecentEventV2 ev{};
                ev.v2_card_id = eff_v2;
                ev.form = v2_form;
                ev.tick = st.tick;
                ev.cost = card_cost;
                ev.x_norm = x_norm;
                ev.y_norm = y_norm;
                ev.is_ability = false;
                ev.valid = true;
                push_recent(ev);

                int32_t existing = -1;
                for (int32_t hi = 0; hi < opp_cycle_count; ++hi) {
                    opp_cycle[hi].plays_since++;
                    if (opp_cycle[hi].base_v2_id == base_v2) existing = hi;
                }
                int32_t slot = existing;
                if (slot < 0 && opp_cycle_count < CRSIM_V2_N_OPP_CYCLE) {
                    slot = opp_cycle_count++;
                    opp_cycle[slot] = OppCycleEntryV2{};
                    opp_cycle[slot].base_v2_id = base_v2;
                    opp_cycle[slot].valid = true;
                }
                if (slot >= 0) {
                    OppCycleEntryV2& e = opp_cycle[slot];
                    e.v2_card_id = eff_v2;
                    e.last_form = v2_form;
                    e.plays_since = 0;
                    e.times_played++;
                    e.last_tick = st.tick;
                    e.cost = card_cost;
                    e.last_x_norm = x_norm;
                    e.last_y_norm = y_norm;
                    if (v2_form == CRSIM_V2_FORM_EVO) {
                        e.seen_evo = true;
                        e.public_evo_cycles = (eff_v2 > 0 && eff_v2 < CRSIM_V2_V_CARD)
                            ? ct.v2_card_evo_cycles[static_cast<size_t>(eff_v2)] : 1;
                        e.public_evo_count = 0; // just consumed evo
                    } else if (e.seen_evo && e.public_evo_cycles > 0) {
                        e.public_evo_count = std::min(e.public_evo_cycles, e.public_evo_count + 1);
                    }
                    if (v2_form == CRSIM_V2_FORM_HERO) {
                        e.seen_hero = true;
                    }
                }
            }
            last_opp_deploy_counter = opp_ms.deploy_counter;
        }

        // 3. Causal tracking of visible opponent ElixirCollectors, own ElixirGolems, and visible enemy champion abilities
        for (int32_t i = 0; i < opp_collector_count; ++i) opp_collectors[i].seen = false;
        for (int32_t i = 0; i < own_death_mana_count; ++i) own_death_mana_units[i].seen = false;
        for (int32_t i = 0; i < opp_champ_count; ++i) opp_champs[i].seen = false;

        const uint64_t casting_ab_bit = eng.entity_flags().casting_ability;

        for (int32_t i = 0; i < st.holder.live_count; ++i) {
            const EntityRef& er = st.holder.live[i];
            if (er.kind != KIND_CHARACTER) continue;
            const CharacterSlot& c = st.characters[er.slot];
            if (c.is_tower || !c.alive) continue;
            const UnitRow& u = tbl.units[static_cast<size_t>(c.unit_id)];

            if ((c.side & 1) == opp_s && u.mana_collect_amount > 0) {
                int32_t idx = -1;
                for (int32_t k = 0; k < opp_collector_count; ++k) {
                    if (opp_collectors[k].entity_id == c.id) { idx = k; break; }
                }
                if (idx < 0 && opp_collector_count < 8) {
                    idx = opp_collector_count++;
                    opp_collectors[idx] = TrackedCollectorV2{
                        c.id, 0, u.mana_generate_time_ms, u.mana_collect_amount, u.mana_on_death, true
                    };
                }
                if (idx >= 0) {
                    TrackedCollectorV2& tc = opp_collectors[idx];
                    tc.seen = true;
                    if (c.state != GridEntityState::DEPLOYING && c.state != UNIT_START_STATE_WAITING) {
                        int32_t rate_pct = 100;
                        for (int32_t bi = 0; bi < c.buffs.count; ++bi) {
                            const BuffInstanceState& bs = c.buffs.at(st.buff_pool, bi);
                            if (bs.finished || bs.buff_id < 0) continue;
                            const BuffRow& br = tbl.buffs[static_cast<size_t>(bs.buff_id)];
                            if (br.spawn_speed_multiplier != 0 && br.spawn_speed_multiplier != 100) {
                                rate_pct = (rate_pct * br.spawn_speed_multiplier) / 100;
                            }
                        }
                        int32_t step_ms = fixed::div(rate_pct, 2);
                        tc.timer_ms += step_ms;
                        if (tc.period_ms > 0 && tc.timer_ms >= tc.period_ms) {
                            if ((est_opp_elixir_units / ELIXIR_SCALE) + tc.collect_amount <= max_mana) {
                                tc.timer_ms -= tc.period_ms;
                                est_opp_elixir_units = std::min(cap, est_opp_elixir_units + tc.collect_amount * ELIXIR_SCALE);
                            } else {
                                tc.timer_ms = tc.period_ms;
                            }
                        }
                    }
                }
            } else if ((c.side & 1) == obs_s && u.mana_on_death_for_opponent > 0) {
                int32_t idx = -1;
                for (int32_t k = 0; k < own_death_mana_count; ++k) {
                    if (own_death_mana_units[k].entity_id == c.id) { idx = k; break; }
                }
                if (idx < 0 && own_death_mana_count < 16) {
                    idx = own_death_mana_count++;
                    own_death_mana_units[idx] = TrackedDeathElixirV2{c.id, u.mana_on_death_for_opponent, true};
                } else if (idx >= 0) {
                    own_death_mana_units[idx].seen = true;
                }
            }

            // Visible opponent champion/hero ability trigger detection (strictly board-visible!)
            if ((c.side & 1) == opp_s && u.ability_id != INVALID_ROW_INDEX && !c.is_clone) {
                const AbilityRow& ab = tbl.abilities[static_cast<size_t>(u.ability_id)];
                if (ab.champion) {
                    bool is_casting = (c.state == GridEntityState::CASTING) || ((c.flags & casting_ab_bit) != 0);
                    int32_t idx = -1;
                    for (int32_t k = 0; k < opp_champ_count; ++k) {
                        if (opp_champs[k].entity_id == c.id) { idx = k; break; }
                    }
                    if (idx < 0 && opp_champ_count < 4) {
                        idx = opp_champ_count++;
                        int32_t cv2 = (c.unit_id >= 0 && static_cast<size_t>(c.unit_id) < ct.table_unit_to_v2_card.size())
                            ? ct.table_unit_to_v2_card[static_cast<size_t>(c.unit_id)] : 0;
                        int32_t abv2 = ct.map_ability_row(u.ability_id);
                        opp_champs[idx] = TrackedOppAbilityV2{
                            c.id, cv2, abv2, ab.mana_cost, std::max(1000, ab.cooldown_ms), false, true
                        };
                    }
                    if (idx >= 0) {
                        TrackedOppAbilityV2& tc = opp_champs[idx];
                        tc.seen = true;
                        if (is_casting && !tc.was_casting) {
                            int32_t spend = tc.mana_cost * ELIXIR_SCALE;
                            if (est_opp_elixir_units < spend) {
                                uncertainty += static_cast<float>(spend - est_opp_elixir_units) / static_cast<float>(ELIXIR_SCALE);
                                est_opp_elixir_units = 0;
                            } else {
                                est_opp_elixir_units -= spend;
                            }
                            int32_t sx = 0, sy = 0;
                            world_units_to_self_units(obs_s, c.x, c.y, sx, sy);
                            OppRecentEventV2 ev{};
                            ev.v2_card_id = tc.ability_v2_id;
                            ev.form = CRSIM_V2_FORM_HERO;
                            ev.tick = st.tick;
                            ev.cost = tc.mana_cost;
                            ev.x_norm = clampf(static_cast<float>(sx) / static_cast<float>(ARENA_W), 0.0f, 1.0f);
                            ev.y_norm = clampf(static_cast<float>(sy) / static_cast<float>(ARENA_H), 0.0f, 1.0f);
                            ev.is_ability = true;
                            ev.valid = (tc.ability_v2_id > 0);
                            if (ev.valid) push_recent(ev);

                            int32_t base_v2 = (tc.card_v2_id > 0 && tc.card_v2_id < CRSIM_V2_V_CARD)
                                ? ct.v2_card_to_base[static_cast<size_t>(tc.card_v2_id)] : 0;
                            for (int32_t ci = 0; ci < opp_cycle_count; ++ci) {
                                if (opp_cycle[ci].base_v2_id == base_v2) {
                                    opp_cycle[ci].ability_cd_rem_ms = tc.cooldown_full_ms;
                                    opp_cycle[ci].ability_cd_full_ms = tc.cooldown_full_ms;
                                    break;
                                }
                            }
                        }
                        tc.was_casting = is_casting;
                    }
                }
            }
        }

        // Prune dead collectors / death-mana units / champions
        {
            int32_t w = 0;
            for (int32_t k = 0; k < opp_collector_count; ++k) {
                if (opp_collectors[k].seen) {
                    if (w != k) opp_collectors[w] = opp_collectors[k];
                    ++w;
                } else if (opp_collectors[k].mana_on_death > 0) {
                    est_opp_elixir_units = std::min(
                        cap, est_opp_elixir_units + opp_collectors[k].mana_on_death * ELIXIR_SCALE);
                }
            }
            opp_collector_count = w;
        }
        {
            int32_t w = 0;
            for (int32_t k = 0; k < own_death_mana_count; ++k) {
                if (own_death_mana_units[k].seen) {
                    if (w != k) own_death_mana_units[w] = own_death_mana_units[k];
                    ++w;
                } else if (own_death_mana_units[k].mana_milli > 0) {
                    est_opp_elixir_units = std::min(
                        cap, est_opp_elixir_units + wrap_mul(own_death_mana_units[k].mana_milli, 10));
                }
            }
            own_death_mana_count = w;
        }
        {
            int32_t w = 0;
            for (int32_t k = 0; k < opp_champ_count; ++k) {
                if (opp_champs[k].seen) {
                    if (w != k) opp_champs[w] = opp_champs[k];
                    ++w;
                }
            }
            opp_champ_count = w;
        }
    }
};

// ============================================================================
// Entity Priority Selection (AreaEffect HIGHEST priority -> NEVER dropped!)
// ============================================================================
struct EntityCandidateV2 {
    int32_t ref_idx = 0;
    int32_t priority_tier = 0; // 4=AreaEffect, 3=Projectile, 2=Building/Champion, 1=High-HP troop, 0=Other
    int32_t max_hp = 0;
    int32_t hp = 0;
    int32_t id = 0;
};

struct SelectedArenaEntities {
    // Index 0..5 = [own_L, own_R, own_K, opp_L, opp_R, opp_K]; 6..36 = priority non-tower entities
    int32_t entity_id[CRSIM_V2_N_ARENA_ENT] = {};
    uint8_t entity_kind[CRSIM_V2_N_ARENA_ENT] = {};
    int32_t live_ref_idx[CRSIM_V2_N_ARENA_ENT] = {}; // index in st.holder.live or -1 for dead/tower
    int32_t char_slot[CRSIM_V2_N_ARENA_ENT] = {};    // character pool slot for towers
    float   x0_norm[CRSIM_V2_N_ARENA_ENT] = {};
    float   y0_norm[CRSIM_V2_N_ARENA_ENT] = {};
    uint8_t valid[CRSIM_V2_N_ARENA_ENT] = {};
    int32_t count_non_tower = 0;
    int32_t total_valid = 0;
};

void select_arena_entities_for_side(
    const BattleState& st,
    const GameTables& tbl,
    const TowerReadout& tw,
    int32_t obs_side,
    SelectedArenaEntities& out) noexcept {
    out = SelectedArenaEntities{};
    const int32_t s = obs_side & 1;

    int32_t tw_slots[6];
    int32_t tw_ids[6];
    bool tw_al[6];
    int32_t tw_wx[6], tw_wy[6];
    if (s == 0) {
        tw_slots[0] = tw.b_pl_slot; tw_slots[1] = tw.b_pr_slot; tw_slots[2] = tw.b_k_slot;
        tw_slots[3] = tw.r_pl_slot; tw_slots[4] = tw.r_pr_slot; tw_slots[5] = tw.r_k_slot;
        tw_ids[0] = tw.b_pl_id; tw_ids[1] = tw.b_pr_id; tw_ids[2] = tw.b_k_id;
        tw_ids[3] = tw.r_pl_id; tw_ids[4] = tw.r_pr_id; tw_ids[5] = tw.r_k_id;
        tw_al[0] = tw.b_pl_alive; tw_al[1] = tw.b_pr_alive; tw_al[2] = tw.b_k_alive;
        tw_al[3] = tw.r_pl_alive; tw_al[4] = tw.r_pr_alive; tw_al[5] = tw.r_k_alive;
        tw_wx[0] = tw.b_pl_x; tw_wy[0] = tw.b_pl_y;
        tw_wx[1] = tw.b_pr_x; tw_wy[1] = tw.b_pr_y;
        tw_wx[2] = tw.b_k_x;  tw_wy[2] = tw.b_k_y;
        tw_wx[3] = tw.r_pl_x; tw_wy[3] = tw.r_pl_y;
        tw_wx[4] = tw.r_pr_x; tw_wy[4] = tw.r_pr_y;
        tw_wx[5] = tw.r_k_x;  tw_wy[5] = tw.r_k_y;
    } else {
        tw_slots[0] = tw.r_pr_slot; tw_slots[1] = tw.r_pl_slot; tw_slots[2] = tw.r_k_slot;
        tw_slots[3] = tw.b_pr_slot; tw_slots[4] = tw.b_pl_slot; tw_slots[5] = tw.b_k_slot;
        tw_ids[0] = tw.r_pr_id; tw_ids[1] = tw.r_pl_id; tw_ids[2] = tw.r_k_id;
        tw_ids[3] = tw.b_pr_id; tw_ids[4] = tw.b_pl_id; tw_ids[5] = tw.b_k_id;
        tw_al[0] = tw.r_pr_alive; tw_al[1] = tw.r_pl_alive; tw_al[2] = tw.r_k_alive;
        tw_al[3] = tw.b_pr_alive; tw_al[4] = tw.b_pl_alive; tw_al[5] = tw.b_k_alive;
        tw_wx[0] = tw.r_pr_x; tw_wy[0] = tw.r_pr_y;
        tw_wx[1] = tw.r_pl_x; tw_wy[1] = tw.r_pl_y;
        tw_wx[2] = tw.r_k_x;  tw_wy[2] = tw.r_k_y;
        tw_wx[3] = tw.b_pr_x; tw_wy[3] = tw.b_pr_y;
        tw_wx[4] = tw.b_pl_x; tw_wy[4] = tw.b_pl_y;
        tw_wx[5] = tw.b_k_x;  tw_wy[5] = tw.b_k_y;
    }

    for (int32_t ti = 0; ti < CRSIM_V2_N_TOWERS; ++ti) {
        out.live_ref_idx[ti] = -1;
        out.char_slot[ti] = tw_slots[ti];
        if (!tw_al[ti]) continue;
        int32_t sx = 0, sy = 0;
        world_units_to_self_units(s, tw_wx[ti], tw_wy[ti], sx, sy);
        out.entity_id[ti] = tw_ids[ti];
        out.entity_kind[ti] = KIND_CHARACTER;
        out.x0_norm[ti] = clampf(static_cast<float>(sx) / static_cast<float>(ARENA_W), 0.0f, 1.0f);
        out.y0_norm[ti] = clampf(static_cast<float>(sy) / static_cast<float>(ARENA_H), 0.0f, 1.0f);
        out.valid[ti] = 1u;
        ++out.total_valid;
    }

    EntityCandidateV2 cands[MAX_ENTITIES];
    int32_t cand_count = 0;
    for (int32_t i = 0; i < st.holder.live_count; ++i) {
        const EntityRef& er = st.holder.live[i];
        if (er.kind == KIND_CHARACTER) {
            const CharacterSlot& c = st.characters[er.slot];
            if (!c.alive || c.is_tower) continue;
            const UnitRow& u = tbl.units[static_cast<size_t>(c.unit_id)];
            int32_t mhp = c.has_hit_points ? c.hp.maximum : 0;
            int32_t chp = c.has_hit_points ? c.hp.hit_points : 0;
            int32_t tier = (c.building || u.champion) ? 2 : (mhp >= 800 ? 1 : 0);
            cands[cand_count++] = EntityCandidateV2{i, tier, mhp, chp, er.id};
        } else if (er.kind == KIND_PROJECTILE) {
            cands[cand_count++] = EntityCandidateV2{i, 3, 100000, 100000, er.id};
        } else if (er.kind == KIND_AREA_EFFECT) {
            // Highest priority tier = 4 so ALL AreaEffects are preserved!
            cands[cand_count++] = EntityCandidateV2{i, 4, 200000, 200000, er.id};
        }
    }

    const int32_t take_n = std::min(cand_count, CRSIM_V2_N_NON_TOWER_ENT);
    auto cmp = [](const EntityCandidateV2& a, const EntityCandidateV2& b) noexcept {
        if (a.priority_tier != b.priority_tier) return a.priority_tier > b.priority_tier;
        if (a.max_hp != b.max_hp) return a.max_hp > b.max_hp;
        if (a.hp != b.hp) return a.hp > b.hp;
        return a.id < b.id;
    };
    if (cand_count > CRSIM_V2_N_NON_TOWER_ENT) {
        std::partial_sort(cands, cands + take_n, cands + cand_count, cmp);
    } else if (cand_count > 1) {
        std::sort(cands, cands + cand_count, cmp);
    }

    out.count_non_tower = take_n;
    for (int32_t ci = 0; ci < take_n; ++ci) {
        const int32_t slot_out = CRSIM_V2_N_TOWERS + ci;
        const EntityRef& er = st.holder.live[cands[ci].ref_idx];
        out.entity_id[slot_out] = er.id;
        out.entity_kind[slot_out] = er.kind;
        out.live_ref_idx[slot_out] = cands[ci].ref_idx;
        out.char_slot[slot_out] = (er.kind == KIND_CHARACTER) ? er.slot : -1;
        out.valid[slot_out] = 1u;
        int32_t wx = 0, wy = 0;
        if (er.kind == KIND_CHARACTER) {
            wx = st.characters[er.slot].x;
            wy = st.characters[er.slot].y;
        } else if (er.kind == KIND_PROJECTILE) {
            wx = st.projectiles[er.slot].state.x;
            wy = st.projectiles[er.slot].state.y;
        } else if (er.kind == KIND_AREA_EFFECT) {
            wx = st.areas[er.slot].state.x;
            wy = st.areas[er.slot].state.y;
        }
        int32_t sx = 0, sy = 0;
        world_units_to_self_units(s, wx, wy, sx, sy);
        out.x0_norm[slot_out] = clampf(static_cast<float>(sx) / static_cast<float>(ARENA_W), 0.0f, 1.0f);
        out.y0_norm[slot_out] = clampf(static_cast<float>(sy) / static_cast<float>(ARENA_H), 0.0f, 1.0f);
        ++out.total_valid;
    }
}

// ============================================================================
// 100% FAIR Zero-Leakage PhysGhost & AbilityGhost Engine (ZERO Heap Alloc!)
// ============================================================================
bool has_unexecuted_cmd_for_side(const BattleState& st, int32_t side) noexcept {
    const int32_t s = side & 1;
    for (int32_t i = 0; i < st.commands.count; ++i) {
        const QueuedBattleCommand& qc = st.commands.items[i];
        if (!qc.executed && (qc.side & 1) == s) return true;
    }
    return false;
}

bool has_any_non_tower_live(const BattleState& st) noexcept {
    for (int32_t i = 0; i < st.holder.live_count; ++i) {
        const EntityRef& er = st.holder.live[i];
        if (er.kind == KIND_PROJECTILE || er.kind == KIND_AREA_EFFECT) return true;
        if (er.kind == KIND_CHARACTER) {
            const CharacterSlot& c = st.characters[er.slot];
            if (c.alive && !c.is_tower) return true;
        }
    }
    return false;
}

// Strictly public board hash: ONLY reads observable board state (+ observer's own pending cmds if !scrub_both)
uint64_t compute_public_board_hash(
    const BattleState& dst, int32_t observer_side, bool scrub_both_sides) noexcept {
    uint64_t h = 0xcbf29ce484222325ULL;
    h = fnv1a_mix_u64(h, static_cast<uint64_t>(static_cast<uint32_t>(dst.tick)));
    h = fnv1a_mix_u64(h, static_cast<uint64_t>(static_cast<uint32_t>(dst.holder.live_count)));

    for (int32_t i = 0; i < dst.holder.live_count; ++i) {
        const EntityRef& er = dst.holder.live[i];
        if (er.kind == KIND_CHARACTER) {
            const CharacterSlot& c = dst.characters[er.slot];
            if (!c.alive) continue;
            uint64_t a = (static_cast<uint64_t>(KIND_CHARACTER) << 56)
                | (static_cast<uint64_t>(c.side & 1) << 48)
                | (static_cast<uint64_t>(static_cast<uint32_t>(c.unit_id)) << 24)
                | static_cast<uint64_t>(static_cast<uint32_t>(c.state) & 0xFFFFFFu);
            uint64_t b = (static_cast<uint64_t>(static_cast<uint32_t>(c.x)) << 32)
                | static_cast<uint64_t>(static_cast<uint32_t>(c.y));
            int32_t hp = c.has_hit_points ? c.hp.hit_points : 0;
            int32_t sh = c.has_hit_points ? c.hp.shield : 0;
            uint64_t d = (static_cast<uint64_t>(static_cast<uint32_t>(hp)) << 32)
                | static_cast<uint64_t>(static_cast<uint32_t>(sh));
            h = fnv1a_mix_u64(h, a);
            h = fnv1a_mix_u64(h, b);
            h = fnv1a_mix_u64(h, d);
        } else if (er.kind == KIND_PROJECTILE) {
            const ProjectileState& p = dst.projectiles[er.slot].state;
            uint64_t a = (static_cast<uint64_t>(KIND_PROJECTILE) << 56)
                | (static_cast<uint64_t>(p.side & 1) << 48)
                | static_cast<uint64_t>(static_cast<uint32_t>(p.row_index));
            uint64_t b = (static_cast<uint64_t>(static_cast<uint32_t>(p.x)) << 32)
                | static_cast<uint64_t>(static_cast<uint32_t>(p.y));
            uint64_t d = (static_cast<uint64_t>(static_cast<uint32_t>(p.aim_x)) << 32)
                | static_cast<uint64_t>(static_cast<uint32_t>(p.aim_y));
            h = fnv1a_mix_u64(h, a);
            h = fnv1a_mix_u64(h, b);
            h = fnv1a_mix_u64(h, d);
        } else if (er.kind == KIND_AREA_EFFECT) {
            const AreaEffectState& aoe = dst.areas[er.slot].state;
            uint64_t a = (static_cast<uint64_t>(KIND_AREA_EFFECT) << 56)
                | (static_cast<uint64_t>(aoe.side & 1) << 48)
                | static_cast<uint64_t>(static_cast<uint32_t>(aoe.row_index));
            uint64_t b = (static_cast<uint64_t>(static_cast<uint32_t>(aoe.x)) << 32)
                | static_cast<uint64_t>(static_cast<uint32_t>(aoe.y));
            h = fnv1a_mix_u64(h, a);
            h = fnv1a_mix_u64(h, b);
            h = fnv1a_mix_u64(h, static_cast<uint64_t>(static_cast<uint32_t>(aoe.countdown)));
        }
    }

    if (!scrub_both_sides) {
        const int32_t obs = observer_side & 1;
        for (int32_t i = 0; i < dst.commands.count; ++i) {
            const QueuedBattleCommand& qc = dst.commands.items[i];
            if (qc.executed || (qc.side & 1) != obs) continue;
            uint64_t a = (static_cast<uint64_t>(qc.kind) << 48)
                | (static_cast<uint64_t>(static_cast<uint32_t>(qc.card_id)) << 24)
                | static_cast<uint64_t>(static_cast<uint32_t>(qc.run_tick) & 0xFFFFFFu);
            uint64_t b = (static_cast<uint64_t>(static_cast<uint32_t>(qc.x)) << 32)
                | static_cast<uint64_t>(static_cast<uint32_t>(qc.y));
            h = fnv1a_mix_u64(h, a);
            h = fnv1a_mix_u64(h, b);
        }
    }
    return (h == 0ULL) ? 0x9e3779b97f4a7c15ULL : h;
}

// 100% FAIR sanitizer: wipes ALL hidden enemy private state and reseeds RNG from public_board_hash!
uint64_t sanitize_for_public_ghost(
    const BattleState& src,
    BattleState& dst,
    int32_t observer_side,
    bool scrub_both_sides) noexcept {
    src.clone_active_to(dst);

    const int32_t obs = observer_side & 1;
    const int32_t opp = 1 - obs;

    // 1. Clear enemy (or both) command trackers & scrub enemy (or all) commands
    dst.cmd_trackers[opp] = PlayerCommandTracker{};
    if (scrub_both_sides) {
        dst.cmd_trackers[obs] = PlayerCommandTracker{};
        dst.commands.count = 0;
        dst.next_tracked_cmd_id = 1;
    } else {
        int32_t w = 0;
        for (int32_t i = 0; i < dst.commands.count; ++i) {
            const QueuedBattleCommand& qc = dst.commands.items[i];
            if (qc.executed || (qc.side & 1) != obs) continue;
            if (w != i) dst.commands.items[w] = qc;
            ++w;
        }
        dst.commands.count = w;

        // Re-number tracked command IDs sequentially starting from 1 so enemy's hidden tracked_cmd_id increments cannot leak!
        int32_t next_id = 1;
        PlayerCommandTracker& tr = dst.cmd_trackers[obs];
        for (int32_t ti = 0; ti < tr.count; ++ti) {
            int32_t old_id = tr.commands[ti].command_id;
            int32_t new_id = next_id++;
            tr.commands[ti].command_id = new_id;
            for (int32_t ci = 0; ci < dst.commands.count; ++ci) {
                if (dst.commands.items[ci].tracked_cmd_id == old_id) {
                    dst.commands.items[ci].tracked_cmd_id = new_id;
                }
            }
        }
        dst.next_tracked_cmd_id = next_id;
    }

    // 2. Scrub private champion_slots[opp] pending/paid_mana/deck_index
    auto scrub_champ_side = [&](int32_t side_idx) noexcept {
        for (int32_t k = 0; k < 2; ++k) {
            ChampionSlotState& cs = dst.champion_slots[side_idx][k];
            cs.paid_mana = 0;
            cs.deck_index = -1;
            if (cs.state == champion_button_state::PENDING) {
                cs.state = champion_button_state::READY;
                cs.trigger_ms = 0;
            }
        }
    };
    scrub_champ_side(opp);
    if (scrub_both_sides) {
        scrub_champ_side(obs);
    }

    // 3. Wipe private MatchSide (deck/hand/queue/elixir/spent/wasted/last_played/slot_flags/evolution_counts) & shuffle_draws
    dst.match.shuffle_draws[0] = 0;
    dst.match.shuffle_draws[1] = 0;
    dst.match.sides[opp] = MatchSide{};
    if (scrub_both_sides) {
        dst.match.sides[obs] = MatchSide{};
    }

    // 4. Reseed RNG purely from public_board_hash!
    uint64_t pub_seed = compute_public_board_hash(dst, obs, scrub_both_sides);
    int32_t rng_seed = static_cast<int32_t>((pub_seed ^ (pub_seed >> 32)) & 0x7FFFFFFFULL);
    if (rng_seed == 0) rng_seed = 1;
    dst.rng = BattleRandom(rng_seed);
    return pub_seed;
}

// Per-entity snapshot recorded at t+20 / t+60 / t+120 in WORLD frame (for shared 1x Ghost)
struct WorldGhostEntitySample {
    int32_t id;
    uint8_t kind, side, targeting_tower, is_tower;
    int32_t x, y;
    float hp_frac, hp_abs;
    int shield;
    bool underground, hidden, untouchable;
};

struct WorldGhostSnapshot {
    // 1-based indices, zero denotes an empty bucket. Full ID and kind checks
    // are required: distinct live entities can have identical low bytes.
    static_assert(MAX_ENTITIES < 256);
    WorldGhostEntitySample items[MAX_ENTITIES];
    uint8_t index[256]{};
    int32_t count = 0;

    void append(int32_t id) noexcept {
        uint8_t b = static_cast<uint8_t>(id);
        while (index[b]) ++b;
        index[b] = static_cast<uint8_t>(++count);
    }
    const WorldGhostEntitySample* find(int32_t id, uint8_t kind) const noexcept {
        uint8_t b = static_cast<uint8_t>(id);
        while (index[b]) {
            const auto& item = items[index[b] - 1];
            if (item.id == id && item.kind == kind) return &item;
            ++b;
        }
        return nullptr;
    }
    void copy_from(const WorldGhostSnapshot& src) noexcept {
        count = src.count;
        std::memcpy(index, src.index, sizeof(index));
        std::memcpy(items, src.items, sizeof(items[0]) * static_cast<size_t>(count));
    }
};

struct GhostAbilityBaseline30 {
    float side_alive_hp[2] = {0.0f, 0.0f};
    float side_tower_hp_sum[2] = {0.0f, 0.0f};
    // Per-entity HP of all non-tower characters at t+30 for kills_elixir & hits_count comparison
    int32_t char_ids[BW_MAX_CHARACTERS] = {};
    float char_hp[BW_MAX_CHARACTERS] = {};
    int32_t char_count = 0;
    uint8_t hp_index[128]{};
};

void capture_world_ghost_snapshot(const BattleState& st, const GameTables& tbl, WorldGhostSnapshot& out,
                                  const BattleEngine* extended = nullptr) noexcept {
    // Each fresh snapshot is populated once.
    for (int32_t i = 0; i < st.holder.live_count && out.count < MAX_ENTITIES; ++i) {
        const EntityRef& er = st.holder.live[i];
        WorldGhostEntitySample& s = out.items[out.count];
        s.id = er.id;
        s.kind = er.kind;
        s.targeting_tower = 0;
        s.is_tower = 0;
        s.shield = 0;
        s.underground = s.hidden = s.untouchable = false;
        if (er.kind == KIND_CHARACTER) {
            const CharacterSlot& c = st.characters[er.slot];
            if (!c.alive) continue;
            s.side = static_cast<uint8_t>(c.side & 1);
            s.is_tower = c.is_tower ? 1u : 0u;
            s.x = c.x;
            s.y = c.y;
            float hp = c.has_hit_points ? static_cast<float>(std::max(0, c.hp.hit_points)) : 0.0f;
            float sh = c.has_hit_points ? static_cast<float>(std::max(0, c.hp.shield)) : 0.0f;
            float mhp = c.has_hit_points ? static_cast<float>(std::max(1, c.hp.maximum)) : 1.0f;
            s.hp_frac = hp / mhp;
            s.hp_abs = hp + sh;
            s.shield = static_cast<int>(sh);
            if (extended && !c.is_tower) {
                const auto& u = tbl.units[c.unit_id];
                const bool tunnelling = c.state == GridEntityState::SPAWN_PATHFIND;
                s.underground = tunnelling ||
                    (c.state == GridEntityState::INGAME_PATHFIND && !u.ingame_pathfind_visible);
                s.hidden = s.underground || c.state == GridEntityState::WAITING_TO_DEPLOY ||
                    (u.hides_when_not_attacking && move::HideHandler::hidden(c.timers.hide_counter_ms, u.hide_time_ms)) ||
                    (c.flags & extended->entity_flags().hidden);
                s.untouchable = tunnelling || c.parent_id != INVALID_ENTITY_ID ||
                    (c.state == GridEntityState::DASHING && u.dash_immune_to_damage_time_ms > 0) ||
                    c.timers.dash_immunity_remaining_ms >= 1;
            }
            // Only the initial tower IDs can ever be towers (see setup_towers).
            if (c.reference_id != INVALID_ENTITY_ID) {
                const int slot = c.reference_id - KIND_CHARACTER * IDS_PER_KIND;
                if (static_cast<unsigned>(slot) < BW_MAX_CHARACTERS) {
                    const auto& target = st.characters[slot];
                    s.targeting_tower = target.in_use && target.is_tower && target.id == c.reference_id;
                }
            }
            out.append(er.id);
        } else if (er.kind == KIND_PROJECTILE) {
            const ProjectileState& p = st.projectiles[er.slot].state;
            s.side = static_cast<uint8_t>(p.side & 1);
            s.x = p.x;
            s.y = p.y;
            s.hp_frac = 1.0f;
            s.hp_abs = 0.0f;
            out.append(er.id);
        } else if (er.kind == KIND_AREA_EFFECT) {
            const AreaEffectState& a = st.areas[er.slot].state;
            const AreaEffectRow& ar = tbl.area_effects[static_cast<size_t>(a.row_index)];
            int32_t life = std::max(1, a.lifetime(ar));
            s.side = static_cast<uint8_t>(a.side & 1);
            s.x = a.x;
            s.y = a.y;
            s.hp_frac = clampf(static_cast<float>(std::max(0, a.countdown)) / static_cast<float>(life), 0.0f, 1.0f);
            s.hp_abs = 0.0f;
            out.append(er.id);
        }
    }
}

void capture_ability_baseline_30(const BattleState& st, const GameTables& tbl, GhostAbilityBaseline30& out) noexcept {
    out.side_alive_hp[0] = 0.0f;
    out.side_alive_hp[1] = 0.0f;
    out.char_count = 0;
    float tw_hp[6];
    read_tower_hps_world(st, tbl, tw_hp);
    out.side_tower_hp_sum[0] = tw_hp[0] + tw_hp[1] + tw_hp[2];
    out.side_tower_hp_sum[1] = tw_hp[3] + tw_hp[4] + tw_hp[5];

    for (int32_t i = 0; i < st.holder.live_count; ++i) {
        const EntityRef& er = st.holder.live[i];
        if (er.kind != KIND_CHARACTER) continue;
        const CharacterSlot& c = st.characters[er.slot];
        if (!c.alive || c.is_tower || !c.has_hit_points) continue;
        float hp_tot = static_cast<float>(std::max(0, c.hp.hit_points + c.hp.shield));
        out.side_alive_hp[c.side & 1] += hp_tot;
        if (out.char_count < BW_MAX_CHARACTERS) {
            out.char_ids[out.char_count] = c.id;
            out.char_hp[out.char_count] = hp_tot;
            uint32_t bucket = static_cast<uint32_t>(c.id) & 127u;
            while (out.hp_index[bucket]) bucket = (bucket + 1) & 127u;
            out.hp_index[bucket] = static_cast<uint8_t>(++out.char_count);
        }
    }
}

#include "observer_damage_v3.hpp"

struct WorldPhysGhostRollout {
    bool valid = false;
    bool shared_optimized = false;
    uint64_t ghost_rng_seed = 0;
    float tower_hp_0[6] = {};
    float tower_dmg_20[6] = {};
    float tower_dmg_60[6] = {};
    float tower_dmg_120[6] = {};
    uint8_t tower_alive_120[6] = {};
    int32_t first_hit_tick[6] = {}; // 0 if untouched, else [1..120]
    float public_flight[4] = {}; // visible projectiles and areas, no orders
    float inflight_spell_dmg_world[4] = {}; // [b_pl, b_pr, r_pl, r_pr]
    WorldGhostSnapshot snap20;
    WorldGhostSnapshot snap60;
    WorldGhostSnapshot snap120;
    GhostAbilityBaseline30 base30{};
    // The dense trace is allocated once per V4 worker, never on V3's stack.
    WorldGhostSnapshot* every5 = nullptr;
    int horizon = 0, rng_at_launch = 0;
    float flight_king[2]{};
    bool fault = false;
};

void compute_inflight_spell_tower_dmg_world(
    const CrSimV2Tables& ct,
    const BattleState& ghost_t0,
    const TowerReadout& tw,
    float out_world4[4], float live_only[4], bool legacy, float* king = nullptr) noexcept {
    // [0]=b_pl, [1]=b_pr, [2]=r_pl, [3]=r_pr
    out_world4[0] = out_world4[1] = out_world4[2] = out_world4[3] = 0.0f;
    const GameTables& tbl = ct.tables;
    const int32_t tx[4] = {tw.b_pl_x, tw.b_pr_x, tw.r_pl_x, tw.r_pr_x};
    const int32_t ty[4] = {tw.b_pl_y, tw.b_pr_y, tw.r_pl_y, tw.r_pr_y};
    const bool tal[4]   = {tw.b_pl_alive, tw.b_pr_alive, tw.r_pl_alive, tw.r_pr_alive};
    const int32_t ts[4] = {0, 0, 1, 1};

    // One hit per chain and target even if several travelling ring members overlap.
    uint8_t seen[BW_MAX_PROJECTILES]{};
    auto hit_towers = [&](int32_t attacker_side, int32_t cx, int32_t cy, int32_t rad,
                          float ct_dmg, int chain = -1) noexcept {
        if (ct_dmg <= 0.0f) return;
        const int64_t eff_r = static_cast<int64_t>(std::max(500, rad) + 1400);
        const int64_t eff_r2 = eff_r * eff_r;
        for (int32_t k = 0; k < 4; ++k) {
            if (!tal[k] || ts[k] == (attacker_side & 1)) continue;
            int64_t dx = static_cast<int64_t>(cx - tx[k]);
            int64_t dy = static_cast<int64_t>(cy - ty[k]);
            if (dx * dx + dy * dy <= eff_r2) {
                if (king && unsigned(chain) < BW_MAX_PROJECTILES) {
                    if (seen[chain] & (1u << k)) continue;
                    seen[chain] |= uint8_t(1u << k);
                }
                out_world4[k] += ct_dmg;
            }
        }
        if (king) {
            const int side = 1 - (attacker_side & 1);
            if (!(side ? tw.r_k_alive : tw.b_k_alive)) return;
            const int64_t dx = int64_t(cx) - (side ? tw.r_k_x : tw.b_k_x);
            const int64_t dy = int64_t(cy) - (side ? tw.r_k_y : tw.b_k_y);
            if (dx * dx + dy * dy > eff_r2) return;
            if (unsigned(chain) < BW_MAX_PROJECTILES) {
                if (seen[chain] & 16u) return;
                seen[chain] |= 16u;
            }
            king[side] += ct_dmg;
        }
    };

    // 1. Live spell/AoE projectiles already in flight
    for (int32_t i = 0; i < ghost_t0.holder.live_count; ++i) {
        const EntityRef& er = ghost_t0.holder.live[i];
        if (er.kind == KIND_PROJECTILE) {
            const ProjectileState& p = ghost_t0.projectiles[er.slot].state;
            const ProjectileRow& pr = tbl.projectiles[static_cast<size_t>(p.row_index)];
            int32_t r = std::max(pr.radius, pr.projectile_radius);
            if (r > 0 && pr.damage > 0) {
                int32_t dmg = p.tower_damage(tbl);
                hit_towers(p.side, p.aim_x, p.aim_y, r, static_cast<float>(std::max(0, dmg)), p.chain_pool_idx);
            }
        } else if (er.kind == KIND_AREA_EFFECT) {
            const AreaEffectState& a = ghost_t0.areas[er.slot].state;
            const AreaEffectRow& ar = tbl.area_effects[static_cast<size_t>(a.row_index)];
            if (!ar.ignore_buildings && a.countdown > 0) {
                int32_t r = a.radius_now(ar);
                int32_t steps = PackedLevel::steps(a.packed_level);
                if (!legacy) {
                    // Only unresolved effects remain. Never replay on-start chains.
                    int level = 11;
                    if (ar.rarity_id >= 0 && size_t(ar.rarity_id) < tbl.rarities.size()) {
                        level += steps - tbl.rarities[ar.rarity_id].tournament_level_index;
                    }
                    int amount = SpellResolver{tbl, level}.area(a.row_index, 0, a.countdown);
                    hit_towers(a.side, a.x, a.y, r, float(amount));
                    continue;
                }
                int32_t mult = (steps > 0) ? tbl.rarity_multiplier(ar.rarity_id, steps - 1) : 100;
                float ct_d_total = 0.0f;
                if (ar.damage > 0) {
                    int32_t hit_ms = (ar.hit_speed_ms > 0) ? ar.hit_speed_ms : std::max(TICK_MS, ar.life_duration_ms);
                    int32_t rem_hits = std::max(1, (a.countdown + hit_ms - 1) / hit_ms);
                    float base_d = static_cast<float>(ar.damage) * (static_cast<float>(mult) * 0.01f);
                    float ctf = (ar.crown_tower_damage_percent == 0) ? 1.0f
                        : ((ar.crown_tower_damage_percent < 0)
                            ? std::max(0.0f, (100.0f + static_cast<float>(ar.crown_tower_damage_percent)) * 0.01f)
                            : static_cast<float>(ar.crown_tower_damage_percent) * 0.01f);
                    ct_d_total = base_d * ctf * static_cast<float>(rem_hits);
                } else {
                    int32_t dt_id = (ar.typed_damage_id >= 0) ? ar.typed_damage_id : ar.damage_type_id;
                    if (dt_id >= 0 && static_cast<size_t>(dt_id) < tbl.damage_types.size()) {
                        const DamageTypeRow& dt = tbl.damage_types[static_cast<size_t>(dt_id)];
                        int32_t raw_tw = dt.amount(true);
                        if (raw_tw > 0) {
                            float sc = dt.enable_level_scaling ? (static_cast<float>(mult) * 0.01f) : 1.0f;
                            ct_d_total = static_cast<float>(raw_tw) * sc;
                        }
                    } else if (ar.buff_id >= 0 && static_cast<size_t>(ar.buff_id) < tbl.buffs.size()) {
                        const BuffRow& bf = tbl.buffs[static_cast<size_t>(ar.buff_id)];
                        if (!bf.no_effect_to_crown_towers && bf.damage_type_id >= 0
                            && static_cast<size_t>(bf.damage_type_id) < tbl.damage_types.size()) {
                            const DamageTypeRow& dt = tbl.damage_types[static_cast<size_t>(bf.damage_type_id)];
                            int32_t raw_tw = dt.amount(true);
                            if (raw_tw > 0) {
                                int32_t hf = (bf.hit_frequency > 0) ? bf.hit_frequency : 1000;
                                int32_t rem_hits = std::max(1, a.countdown / hf);
                                int32_t bmult = (steps > 0) ? tbl.rarity_multiplier(bf.rarity_id, steps - 1) : 100;
                                float sc = dt.enable_level_scaling ? (static_cast<float>(bmult) * 0.01f) : 1.0f;
                                ct_d_total = static_cast<float>(raw_tw) * sc * static_cast<float>(rem_hits);
                            }
                        }
                    }
                }
                if (ct_d_total > 0.0f) {
                    hit_towers(a.side, a.x, a.y, r, ct_d_total);
                }
            }
        }
    }

    std::copy_n(out_world4, 4, live_only);

    // 2. Own pending spell commands still in ghost_t0.commands (enemy cmds were already scrubbed!)
    for (int32_t i = 0; i < ghost_t0.commands.count; ++i) {
        const QueuedBattleCommand& qc = ghost_t0.commands.items[i];
        if (qc.executed) continue;
        if (qc.kind != BattleCmdKind::PLAY_CARD && qc.kind != BattleCmdKind::PLAY_MIRROR) continue;
        if (!legacy) {
            int row = qc.card_id;
            int level = qc.level;
            const int side = qc.side & 1;
            int deck_idx = ghost_t0.match.deck_index(side, row);
            if (deck_idx >= 0) {
                if (qc.kind == BattleCmdKind::PLAY_MIRROR) {
                    const auto item = ghost_t0.match.mirror_item(side, deck_idx, level);
                    if (!item.has_repeats) continue;
                    row = item.repeats.card_id;
                    level = item.level();
                } else {
                    const auto item = ghost_t0.match.item(side, deck_idx);
                    if (item.spell.valid) row = item.spell.card_id;
                }
            }
            if (row >= 0 && size_t(row) < tbl.cards.size()) {
                const auto spell = SpellResolver{tbl, std::clamp(level, 1, 32)}(tbl.cards[row]);
                hit_towers(side, qc.x, qc.y, spell.radius, float(spell.damage));
            }
            continue;
        }
        int32_t v2id = ct.map_table_card(qc.card_id);
        if (v2id > 0 && v2id < CRSIM_V2_V_CARD && ct.v2_card_category[static_cast<size_t>(v2id)] == 2u) {
            hit_towers(qc.side, qc.x, qc.y, ct.v2_spell_radius[static_cast<size_t>(v2id)],
                       ct.v2_spell_ct_dmg_l11[static_cast<size_t>(v2id)]);
        }
    }
}

// A deliberately small invariant set: the original six undamaged stationary
// towers, before any deployment, with no autonomous action or queued effects.
// Only timers, elixir and match bookkeeping can progress. None is sampled
// by the three entity snapshots or the ability HP baseline.
bool certified_idle(const BattleState& st, const GameTables& tbl, int steps) noexcept {
    const auto& m = st.match;
    const auto& t = m.timeline;
    const int window = (steps + 1) * TICK_MS;
    if (!st.has_match || st.match_ended || m.ended || m.end_timer_ms || m.circle_ms ||
        m.tiebreak_ms || m.tiebreak_done || t.overtime() || t.frozen || t.forced_rate_steps ||
        t.section_left_ms() <= window || t.rate_length_ms - t.rate_elapsed_ms <= window ||
        (t.cooldown_length_ms > 0 && t.cooldown_length_ms - t.cooldown_elapsed_ms <= window) ||
        (t.events_passed < t.event_count && t.events[t.events_passed] <= t.time_ms + window) ||
        st.holder.live_count != 6 || st.holder.pending_count || st.holder.ticking ||
        st.holder.next_counter[KIND_CHARACTER] != 6 || st.holder.next_counter[KIND_PROJECTILE] ||
        st.holder.next_counter[KIND_AREA_EFFECT] || st.hit_queue.has_queued_damage_or_healing() ||
        st.buff_pool.active_count || st.action_storage.pending_active ||
        st.hits_held || st.commands.count || st.cmd_trackers[0].count || st.cmd_trackers[1].count)
        return false;
    if (!tbl.battle_compatible("17.456.261210", "68fd183ca597b6745fe238f12111055900b92717"))
        return false;
    for (const auto& side : st.champion_slots) {
        for (const auto& slot : side)
            if (slot.copy_count || slot.trigger_ms || slot.paid_mana) return false;
    }
    int inspected = 0;
    for (int i = 0; i < 6; ++i) {
        const auto& er = st.holder.live[i];
        if (er.kind != KIND_CHARACTER || er.slot != i) return false;
        const auto& c = st.characters[i];
        if (!c.in_use || !c.alive || !c.is_tower || !c.has_hit_points || c.hp.hit_points != c.hp.maximum ||
            c.state != GridEntityState::STANDING || c.buffs.count ||
            c.movement_component || c.reference_id == INVALID_ENTITY_ID || c.target_queue_count ||
            c.spawn_timer || c.spawns_left || c.deploy_countdown || c.king_activation_timer_ms ||
            c.held_projectile_id != INVALID_ENTITY_ID || c.pending_damage_amount || (c.pending_flags & ~c.flags) ||
            c.hit_counter || c.attack_count || c.not_attacking_ms || c.follow_target_id != INVALID_ENTITY_ID)
            return false;
        const auto& u = tbl.units[static_cast<size_t>(c.unit_id)];
        if (u.spawn_character_unit_id != INVALID_ROW_INDEX || u.starting_buff_id != INVALID_ROW_INDEX ||
            u.ability_id != INVALID_ROW_INDEX) return false;
        const unsigned target = static_cast<unsigned>(c.reference_id) - KIND_CHARACTER * IDS_PER_KIND;
        if (target >= 6 || st.characters[target].id != c.reference_id || st.characters[target].side == c.side)
            return false;
        // Only the target-is-tower bit is observable, not the tower ID.
        // Even the nearest opposing tower must be beyond sight and range.
        for (int j = 0; j < 6; ++j) {
            const auto& other = st.characters[j];
            if (other.side == c.side) continue;
            const int reach = std::max(u.range, u.sight_range) + c.collision_radius + other.collision_radius;
            if (java_abs(c.y - other.y) <= reach) return false;
        }
        if (c.action_holder_idx < 0) continue;
        const auto& holder = st.action_holders[c.action_holder_idx];
        if (holder.pending_count || !u.king) return false;
        // A king always has running listeners. Empty champion controllers
        // cannot activate. Only admit a wait with this precise damage-only
        // predicate, false by induction since no source of damage exists.
        for (int j = 0; j < holder.running_count; ++j) {
            const auto& a = holder.running_at(st.action_storage, j);
            const auto& row = tbl.actions[static_cast<size_t>(a.action_id)];
            if (a.is_finished() || row.force_stop_if_expr_id != INVALID_ROW_INDEX ||
                row.next_action_id != INVALID_ROW_INDEX) return false;
            ++inspected;
            if (a.class_type == ACT_CHAMPION_ABILITY_DATA) continue;
            if (a.class_type != ACT_WAIT_TO_ACTIVATE) return false;
            const auto* f = tbl.find_action_field(a.action_id, "Condition");
            if (!f || f->type != AFT_EXPR || static_cast<size_t>(f->val_a) >= tbl.expressions.size() ||
                tbl.str(tbl.expressions[f->val_a].source_text) !=
                    "king_tower_damaged() || coop_king_tower_damaged() || tower_destroyed() || coop_tower_destroyed()")
                return false;
        }
    }
    return inspected == st.action_storage.running_active;
}

void run_phys_ghost_rollout(
    const CrSimV2Tables& ct,
    BattleEngine& eng,
    const BattleState& src,
    BattleState& scratch,
    const TowerReadout& tw,
    int32_t observer_side,
    bool scrub_both_sides,
    bool shared_opt,
    WorldPhysGhostRollout& out, bool legacy = false,
    int horizon = CRSIM_V2_GHOST_T3, int idle_mode = 0, bool ability = true,
    WorldGhostSnapshot* trace = nullptr) noexcept {
    // All callers supply a fresh rollout. Only active samples are written.
    out.valid = true;
    out.shared_optimized = shared_opt;
    out.every5 = trace;
    out.horizon = horizon;
    if (trace) {
        out.ghost_rng_seed = sanitize_for_public_ghost(src, scratch, observer_side, scrub_both_sides);
        out.rng_at_launch = scratch.rng.state;
        for (int k = 0; k <= horizon / 5; ++k) {
            trace[k].count = 0;
            std::memset(trace[k].index, 0, sizeof(trace[k].index));
        }
        capture_world_ghost_snapshot(scratch, ct.tables, trace[0], &eng);
    }
    const GameTables& tbl = ct.tables;

    const TowerSlots towers(tw);
    towers.read(src, out.tower_hp_0);
    const int steps = ability ? std::max(horizon, int(CRSIM_V2_ABILITY_GHOST_T)) : horizon;

    // Mode 0 is the historical obs_v3 definition, including the old frozen
    // empty-board projection. Mode 1 uses a proof, mode 2 is its slow oracle.
    const bool any_cmd = (!scrub_both_sides) && has_unexecuted_cmd_for_side(src, observer_side);
    if (!any_cmd && src.holder.pending_count == 0 && src.match.tiebreak_ms == 0 &&
        (idle_mode == 0 ? !has_any_non_tower_live(src) :
         idle_mode == 1 && certified_idle(trace ? scratch : src, tbl, steps))) {
        out.ghost_rng_seed = compute_public_board_hash(src, observer_side, scrub_both_sides);
        for (int32_t k = 0; k < 6; ++k) {
            out.tower_alive_120[k] = (out.tower_hp_0[k] > 0.0f) ? 1u : 0u;
        }
        capture_world_ghost_snapshot(src, tbl, out.snap20);
        out.snap60.copy_from(out.snap20);
        out.snap120.copy_from(out.snap20);
        capture_ability_baseline_30(src, tbl, out.base30);
        if (trace) for (int k = 1; k <= horizon / 5; ++k) trace[k].copy_from(trace[0]);
        return;
    }

    if (!trace) out.ghost_rng_seed = sanitize_for_public_ghost(src, scratch, observer_side, scrub_both_sides);
    compute_inflight_spell_tower_dmg_world(ct, scratch, tw, out.inflight_spell_dmg_world,
                                          out.public_flight, legacy, trace ? out.flight_king : nullptr);

    float cur_hp[6] = {};
    for (int32_t k = 0; k < 6; ++k) cur_hp[k] = out.tower_hp_0[k];

    bool frozen = false;
    for (int step = 1; step <= steps; ++step) {
        if (!frozen && !scratch.match.ended) {
            const int before = scratch.tick;
            // run_battle_step checks is_over itself before any mutation.
            out.fault = !safe_engine_step(eng, scratch, "phys_ghost");
            frozen = out.fault || scratch.tick == before;
            if (!frozen && step <= horizon) {
                towers.read(scratch, cur_hp);
                for (int k = 0; k < 6; ++k) {
                    if (!out.first_hit_tick[k] && cur_hp[k] < out.tower_hp_0[k])
                        out.first_hit_tick[k] = step;
                }
            }
        }
        if (trace && step <= horizon && step % 5 == 0) {
            capture_world_ghost_snapshot(scratch, tbl, trace[step / 5], &eng);
            if (step == src.command_delay_ticks) out.rng_at_launch = scratch.rng.state;
        }
        // A terminal state is a fixed point. Fill all remaining checkpoints
        // from it without invoking the engine again.
        if (step == std::min(horizon, int(CRSIM_V2_GHOST_T1))) {
            for (int k = 0; k < 6; ++k) out.tower_dmg_20[k] = std::max(0.0f, out.tower_hp_0[k] - cur_hp[k]);
            capture_world_ghost_snapshot(scratch, tbl, out.snap20);
        }
        if (ability && step == CRSIM_V2_ABILITY_GHOST_T)
            capture_ability_baseline_30(scratch, tbl, out.base30);
        if (step == std::min(horizon, int(CRSIM_V2_GHOST_T2))) {
            for (int k = 0; k < 6; ++k) out.tower_dmg_60[k] = std::max(0.0f, out.tower_hp_0[k] - cur_hp[k]);
            if (step == CRSIM_V2_GHOST_T1) out.snap60.copy_from(out.snap20);
            else capture_world_ghost_snapshot(scratch, tbl, out.snap60);
        }
        if (step == horizon) {
            for (int k = 0; k < 6; ++k) {
                out.tower_dmg_120[k] = std::max(0.0f, out.tower_hp_0[k] - cur_hp[k]);
                out.tower_alive_120[k] = (cur_hp[k] > 0.0f) ? 1u : 0u;
            }
            if (step <= CRSIM_V2_GHOST_T2) out.snap120.copy_from(out.snap60);
            else capture_world_ghost_snapshot(scratch, tbl, out.snap120);
        }
    }
}

void project_world_ghost_to_summary(
    const WorldPhysGhostRollout& wg,
    const SelectedArenaEntities& sel,
    int32_t observer_side,
    CrSimV2PhysGhostSummary& out) noexcept {
    out = CrSimV2PhysGhostSummary{};
    const int32_t s = observer_side & 1;
    out.num_entities = sel.total_valid;
    out.shared_optimized = 0; // reserved ABI word, never expose another side's pending status
    out.ghost_rng_seed = wg.ghost_rng_seed;

    for (int32_t si = 0; si < 6; ++si) {
        int32_t wi = self_tower_to_world_idx(s, si);
        out.tower_dmg_20[si] = wg.tower_dmg_20[wi];
        out.tower_dmg_60[si] = wg.tower_dmg_60[wi];
        out.tower_dmg_120[si] = wg.tower_dmg_120[wi];
        out.tower_alive_120[si] = wg.tower_alive_120[wi];
    }

    auto eta_norm = [](int32_t first_t) noexcept -> float {
        if (first_t <= 0) return 0.0f;
        return 1.0f - clampf(static_cast<float>(first_t) / static_cast<float>(CRSIM_V2_GHOST_T3), 0.0f, 1.0f);
    };
    const int32_t w_own_l = self_tower_to_world_idx(s, 0);
    const int32_t w_own_r = self_tower_to_world_idx(s, 1);
    const int32_t w_opp_l = self_tower_to_world_idx(s, 3);
    const int32_t w_opp_r = self_tower_to_world_idx(s, 4);
    out.own_tower_hit_eta[0] = eta_norm(wg.first_hit_tick[w_own_l]);
    out.own_tower_hit_eta[1] = eta_norm(wg.first_hit_tick[w_own_r]);
    out.opp_tower_hit_eta[0] = eta_norm(wg.first_hit_tick[w_opp_l]);
    out.opp_tower_hit_eta[1] = eta_norm(wg.first_hit_tick[w_opp_r]);

    auto map_princess_world4 = [](int32_t wi) noexcept -> int32_t {
        if (wi == 0) return 0;
        if (wi == 1) return 1;
        if (wi == 3) return 2;
        return 3;
    };
    out.inflight_spell_own_dmg[0] = wg.inflight_spell_dmg_world[map_princess_world4(w_own_l)];
    out.inflight_spell_own_dmg[1] = wg.inflight_spell_dmg_world[map_princess_world4(w_own_r)];
    out.inflight_spell_opp_dmg[0] = wg.inflight_spell_dmg_world[map_princess_world4(w_opp_l)];
    out.inflight_spell_opp_dmg[1] = wg.inflight_spell_dmg_world[map_princess_world4(w_opp_r)];

    for (int32_t slot = 0; slot < CRSIM_V2_N_ARENA_ENT; ++slot) {
        if (!sel.valid[slot]) continue;
        float* p20 = out.ent_proj_20 + slot * 5;
        float* p60 = out.ent_proj_60 + slot * 5;
        float* p120 = out.ent_proj_120 + slot * 2;

        if (const WorldGhostEntitySample* sm = wg.snap20.find(sel.entity_id[slot], sel.entity_kind[slot])) {
            int32_t sx = 0, sy = 0;
            world_units_to_self_units(s, sm->x, sm->y, sx, sy);
            p20[0] = clampf(static_cast<float>(sx) / static_cast<float>(ARENA_W), 0.0f, 1.0f);
            p20[1] = clampf(static_cast<float>(sy) / static_cast<float>(ARENA_H), 0.0f, 1.0f);
            p20[2] = sm->hp_frac;
            p20[3] = 1.0f;
            p20[4] = sm->targeting_tower ? 1.0f : 0.0f;
        } else {
            p20[0] = sel.x0_norm[slot];
            p20[1] = sel.y0_norm[slot];
            p20[2] = 0.0f;
            p20[3] = 0.0f;
            p20[4] = 0.0f;
        }

        if (const WorldGhostEntitySample* sm = wg.snap60.find(sel.entity_id[slot], sel.entity_kind[slot])) {
            int32_t sx = 0, sy = 0;
            world_units_to_self_units(s, sm->x, sm->y, sx, sy);
            p60[0] = clampf(static_cast<float>(sx) / static_cast<float>(ARENA_W), 0.0f, 1.0f);
            p60[1] = clampf(static_cast<float>(sy) / static_cast<float>(ARENA_H), 0.0f, 1.0f);
            p60[2] = sm->hp_frac;
            p60[3] = 1.0f;
            p60[4] = sm->targeting_tower ? 1.0f : 0.0f;
        } else {
            p60[0] = sel.x0_norm[slot];
            p60[1] = sel.y0_norm[slot];
            p60[2] = 0.0f;
            p60[3] = 0.0f;
            p60[4] = 0.0f;
        }

        if (const WorldGhostEntitySample* sm = wg.snap120.find(sel.entity_id[slot], sel.entity_kind[slot])) {
            p120[0] = 1.0f;
            p120[1] = sm->hp_frac;
        } else {
            p120[0] = 0.0f;
            p120[1] = 0.0f;
        }
    }
}

// Compute AbilityGhost (+30t) comparing ability activation against baseline `base30` (ZERO heap alloc)
void compute_ability_ghost_core(
    const CrSimV2Tables& ct,
    BattleEngine& eng,
    const BattleState& src,
    BattleState& ab_scratch,
    int32_t observer_side,
    int32_t ability_slot,
    const GhostAbilityBaseline30& base30,
    CrSimV2AbilityGhostResult& out, bool strict = false) noexcept {
    out = CrSimV2AbilityGhostResult{};
    out.ability_slot = ability_slot;
    const int32_t s = observer_side & 1;
    const int32_t opp = 1 - s;
    if (ability_slot < 0 || ability_slot >= CRSIM_V2_N_ABILITY) return;

    int32_t obj_id = eng.champion_unit_id(src, s, ability_slot);
    if (obj_id == INVALID_ENTITY_ID) return;
    PlayerGiving chk = eng.try_ability(src, s, obj_id);
    if (!chk.given()) return;

    const GameTables& tbl = ct.tables;

    // Record t=0 enemy non-tower characters and their elixir weights for kills_elixir / hits_count
    struct OppEntT0 {
        int32_t id;
        float elixir_weight;
    };
    OppEntT0 opp_t0[BW_MAX_CHARACTERS];
    int32_t opp_t0_n = 0;
    for (int32_t i = 0; i < src.holder.live_count; ++i) {
        const EntityRef& er = src.holder.live[i];
        if (er.kind != KIND_CHARACTER) continue;
        const CharacterSlot& c = src.characters[er.slot];
        if (!c.alive || c.is_tower || (c.side & 1) != opp) continue;
        float w = (c.unit_id >= 0 && static_cast<size_t>(c.unit_id) < ct.table_unit_elixir_weight.size())
            ? ct.table_unit_elixir_weight[static_cast<size_t>(c.unit_id)]
            : 1.0f;
        if (opp_t0_n < BW_MAX_CHARACTERS) {
            opp_t0[opp_t0_n++] = OppEntT0{c.id, w};
        }
    }

    // Sanitize src into ab_scratch (keeping own match side intact so ability pays mana)
    sanitize_for_public_ghost(src, ab_scratch, s, /*scrub_both_sides=*/false);
    // Ensure own elixir covers ability cost + promised elixir inside the ghost copy
    int32_t prom_whole = eng.promised_elixir(ab_scratch, s);
    int32_t need_units = (chk.cost + prom_whole) * ELIXIR_SCALE;
    if (ab_scratch.match.sides[s].elixir < need_units) {
        ab_scratch.match.sides[s].elixir = std::min(ab_scratch.match.max_mana * ELIXIR_SCALE, need_units);
    }

    PlayerGiving pg = eng.submit_tracked_ability(ab_scratch, s, obj_id);
    if (!pg.given()) return;

    for (int32_t step = 1; step <= CRSIM_V2_ABILITY_GHOST_T; ++step) {
        if (eng.is_over(ab_scratch) || ab_scratch.match.ended) break;
        if (!safe_engine_step(eng, ab_scratch, "ability_ghost")) {
            if (strict) return;
            break;
        }
    }

    GhostAbilityBaseline30 ab30{};
    capture_ability_baseline_30(ab_scratch, tbl, ab30);

    float tw_hp0[6];
    read_tower_hps_world(src, tbl, tw_hp0);
    float own_tw0 = (s == 0) ? (tw_hp0[0] + tw_hp0[1] + tw_hp0[2]) : (tw_hp0[3] + tw_hp0[4] + tw_hp0[5]);
    float opp_tw0 = (s == 0) ? (tw_hp0[3] + tw_hp0[4] + tw_hp0[5]) : (tw_hp0[0] + tw_hp0[1] + tw_hp0[2]);

    float own_tw_loss_base = std::max(0.0f, own_tw0 - base30.side_tower_hp_sum[s]);
    float opp_tw_loss_base = std::max(0.0f, opp_tw0 - base30.side_tower_hp_sum[opp]);
    float own_tw_loss_ab   = std::max(0.0f, own_tw0 - ab30.side_tower_hp_sum[s]);
    float opp_tw_loss_ab   = std::max(0.0f, opp_tw0 - ab30.side_tower_hp_sum[opp]);

    auto find_char_hp = [](const GhostAbilityBaseline30& b, int32_t id) noexcept -> float {
        for (uint32_t j = static_cast<uint32_t>(id) & 127u; b.hp_index[j]; j = (j + 1) & 127u) {
            const int i = b.hp_index[j] - 1;
            if (b.char_ids[i] == id) return b.char_hp[i];
        }
        return 0.0f;
    };

    float extra_kills_elixir = 0.0f;
    int32_t extra_hits = 0;
    for (int32_t i = 0; i < opp_t0_n; ++i) {
        float h_base = find_char_hp(base30, opp_t0[i].id);
        float h_ab = find_char_hp(ab30, opp_t0[i].id);
        if (h_base > 0.0f && h_ab <= 0.0f) {
            extra_kills_elixir += opp_t0[i].elixir_weight;
            ++extra_hits;
        } else if (h_ab + 0.5f < h_base) {
            ++extra_hits;
        }
    }

    out.valid = 1;
    out.delta_own_hp = (ab30.side_alive_hp[s] - base30.side_alive_hp[s]) / 2000.0f;
    out.delta_opp_hp = (base30.side_alive_hp[opp] - ab30.side_alive_hp[opp]) / 2000.0f;
    out.delta_tower_dmg = ((opp_tw_loss_ab - opp_tw_loss_base) - (own_tw_loss_ab - own_tw_loss_base)) / 1500.0f;
    out.kills_elixir = extra_kills_elixir / 10.0f;
    out.hits_count = static_cast<float>(extra_hits) / 10.0f;
    out.net_value = out.delta_own_hp + out.delta_opp_hp + 1.5f * out.delta_tower_dmg + out.kills_elixir;
}

// GodGhost (+20t / +60t) running unsanitized state when enemy has in-flight commands (privileged Critic ONLY!)
struct GodGhostWorldResult {
    bool ran = false;
    float tower_dmg_20[6] = {};
    float tower_dmg_60[6] = {};
};

void run_god_ghost_world(
    BattleEngine& eng,
    const BattleState& src,
    BattleState& scratch,
    GodGhostWorldResult& out, const TowerReadout& tw, int horizon) noexcept {
    out = GodGhostWorldResult{};
    out.ran = true;
    const TowerSlots towers(tw);
    float hp0[6];
    towers.read(src, hp0);
    src.clone_active_to(scratch);

    float cur_hp[6] = {};
    for (int32_t k = 0; k < 6; ++k) cur_hp[k] = hp0[k];

    bool god_ok = true;
    const int stop = std::min(horizon, int(CRSIM_V2_GHOST_T2));
    for (int32_t step = 1; step <= stop; ++step) {
        if (god_ok && !scratch.match.ended) {
            if (!safe_engine_step(eng, scratch, "god_ghost")) {
                god_ok = false;
            } else {
                towers.read(scratch, cur_hp);
            }
        }
        if (step == CRSIM_V2_GHOST_T1) {
            for (int32_t k = 0; k < 6; ++k) out.tower_dmg_20[k] = std::max(0.0f, hp0[k] - cur_hp[k]);
        }
        if (step == stop) {
            for (int32_t k = 0; k < 6; ++k) out.tower_dmg_60[k] = std::max(0.0f, hp0[k] - cur_hp[k]);
        }
    }
}

// ============================================================================
// Deck Validation & Initialization Helpers
// ============================================================================
bool validate_deck_spec(const CrSimV2Tables& ct, const CrSimV2DeckSpec& d, std::string& err) noexcept {
    if (d.tower_troop_idx < 0 || d.tower_troop_idx >= CRSIM_V2_N_TOWER_TROOPS) {
        err = "deck.tower_troop_idx out of [0..3]";
        return false;
    }
    for (int32_t k = 0; k < MAX_DECK_SIZE; ++k) {
        int32_t cid = d.card_ids[k];
        if (cid < CRSIM_V2_CARD_BASE_OFFSET || cid >= CRSIM_V2_CARD_BASE_OFFSET + CRSIM_V2_N_BASE_CARDS) {
            err = "deck.card_ids element out of [1..124]";
            return false;
        }
        if (ct.v2_card_to_table_card[static_cast<size_t>(cid)] < 0) {
            err = "deck.card_ids element has invalid table mapping";
            return false;
        }
    }
    return true;
}

void prepare_deck_for_engine(
    const CrSimV2Tables& ct,
    const BattleEngine& eng,
    const CrSimV2DeckSpec& spec,
    int32_t out_table_ids[MAX_DECK_SIZE],
    int32_t out_slot_flags[MAX_DECK_SIZE],
    int32_t& out_spawn_group_id,
    int32_t& out_tower_troop_idx,
    int32_t& out_king_lvl,
    int32_t& out_card_lvl,
    float& out_avg_elixir) noexcept {
    const bool modern = (spec.is_modern != 0);
    out_tower_troop_idx = modern ? std::max(0, std::min(CRSIM_V2_N_TOWER_TROOPS - 1, spec.tower_troop_idx)) : 0;
    out_spawn_group_id = ct.tower_spawn_group_id[static_cast<size_t>(out_tower_troop_idx)];
    if (out_spawn_group_id < 0) {
        out_spawn_group_id = eng.default_support_spawn_group_id();
    }
    out_king_lvl = (spec.king_level > 0) ? spec.king_level : 11;
    out_card_lvl = (spec.card_level > 0) ? spec.card_level : 11;

    int32_t sum_cost = 0;
    for (int32_t k = 0; k < MAX_DECK_SIZE; ++k) {
        int32_t v2id = spec.card_ids[k];
        int32_t tcid = ct.v2_card_to_table_card[static_cast<size_t>(v2id)];
        out_table_ids[k] = tcid;
        sum_cost += ct.v2_card_cost[static_cast<size_t>(v2id)];

        int32_t f = 0;
        if (modern) {
            const MatchCard& mc = eng.match_card(tcid);
            int32_t req = spec.slot_flags[k];
            if ((req & CRSIM_V2_SLOT_EVO) != 0 && mc.has_form(MatchCard::EVO_FORM)) {
                f |= SLOT_FLAG_EVOLUTION;
            }
            if ((req & CRSIM_V2_SLOT_HERO) != 0 && mc.has_form(MatchCard::HERO_FORM)) {
                f |= SLOT_FLAG_HERO;
            }
        }
        out_slot_flags[k] = f;
    }
    out_avg_elixir = static_cast<float>(sum_cost) / 8.0f;
}

// ============================================================================
// Per-Env State & Worker Workspace (Zero Heap Alloc in Hot Loop!)
// ============================================================================
#include "observer_ledger_v3.hpp"
#include "capi_v4_history.hpp"

using DeckPoolV2 = std::vector<CrSimV2DeckSpec>;

struct alignas(64) EnvInstanceV2 {
    BattleState state{};
    DeployMaskCacheV2 mask_cache{};
    PublicLedger causal[2]{};
    HistoryV4 history{};
    CausalTrackerV2 legacy[2]{};
    uint8_t accepted[2]{};

    uint64_t rng_state = 1;
    int32_t episode_count = 0;
    int32_t step_count = 0;

    CrSimV2DeckSpec active_blue_deck{};
    CrSimV2DeckSpec active_red_deck{};
    int32_t blue_tower_troop_idx = 0;
    int32_t red_tower_troop_idx = 0;
    int32_t blue_card_level = 11;
    int32_t red_card_level = 11;
    float blue_deck_avg = 3.5f;
    float red_deck_avg = 3.5f;
    bool is_modern_match = false;

    bool has_override_decks = false;
    CrSimV2DeckSpec override_blue_deck{};
    CrSimV2DeckSpec override_red_deck{};
    bool has_override_seed = false;
    uint64_t override_pair_seed = 0ULL;
    bool override_swap_player_words = false;

    bool has_played[2] = {false, false};
    int32_t first_move_tick[2] = {-1, -1};
    int32_t full_elixir_steps[2] = {0, 0};
    float king_early_lost[2] = {0.0f, 0.0f};

    // A fork must keep sampling the same pool across terminal auto-resets.
    // set_deck_pool replaces this immutable snapshot for that VecEnv only.
    std::shared_ptr<const DeckPoolV2> deck_pool;

    void clone_to(EnvInstanceV2& dst) const noexcept {
        // Copy the whole row, including the private battle, pending commands,
        // both causal histories, mask caches and episode/reset bookkeeping.
        dst = *this;
        // Targeting IDs are authoritative. BattleStepContext rebinds temporary
        // views from them on the next tick. Never retain a source worker's
        // mutable views or callback context, even in an inactive slot.
        for (auto& slot : dst.state.characters) {
            auto& t = slot.targeting;
            t.owner = nullptr;
            t.reference = nullptr;
            t.previous_reference = nullptr;
            t.reference_listener = nullptr;
            t.reference_listener_ctx = nullptr;
        }
    }
};
static_assert(std::is_nothrow_copy_assignable_v<EnvInstanceV2>,
              "Row copies must not fail after batch validation");

struct alignas(64) WorkerWorkspaceV2 {
    std::unique_ptr<BattleEngine> engine;
    std::unique_ptr<BattleState> ghost_scratch[2];
    std::unique_ptr<WorldGhostSnapshot[]> trace;
};

// ============================================================================
// Full obs_v3 Writer (100% Aligned with schema_v2.py & sim_capi_v2.h!)
// ============================================================================
void write_side_observation_v2(
    const CrSimV2Tables& ct,
    BattleEngine& eng,
    BattleState& ab_scratch,
    EnvInstanceV2& env,
    int32_t env_idx,
    int32_t obs_side,
    const TowerReadout& tw,
    const MaskEntity* masks,
    int32_t mask_n,
    uint64_t topo_hash,
    const SelectedArenaEntities& sel,
    const WorldPhysGhostRollout* phys_ghost,
    const GodGhostWorldResult* god_ghost,
    bool enable_ability_ghost,
    const CrSimV2SideObsBuffers& buf, bool legacy) noexcept {
    const int32_t s = obs_side & 1;
    const int32_t opp = 1 - s;
    const BattleState& st = env.state;
    const GameTables& tbl = ct.tables;
    const MatchSide& own_ms = st.match.sides[s];
    const MatchSide& opp_ms = st.match.sides[opp];
    const size_t e_idx = static_cast<size_t>(env_idx);
    const int32_t own_card_lvl = (s == 0) ? env.blue_card_level : env.red_card_level;
    const int32_t opp_card_lvl = (s == 0) ? env.red_card_level : env.blue_card_level;

    // Tower troop IDs [225..228]
    const int32_t own_tt_id = CRSIM_V2_CARD_TOWER_OFFSET + ((s == 0) ? env.blue_tower_troop_idx : env.red_tower_troop_idx);
    const int32_t opp_tt_id = CRSIM_V2_CARD_TOWER_OFFSET + ((s == 0) ? env.red_tower_troop_idx : env.blue_tower_troop_idx);
    if (buf.own_tower_troop_id) buf.own_tower_troop_id[e_idx] = own_tt_id;
    if (buf.opp_tower_troop_id) buf.opp_tower_troop_id[e_idx] = opp_tt_id;

    const int32_t prom_whole = eng.promised_elixir(st, s);
    int32_t prom_sure = 0, prom_drop = 0;
    st.cmd_trackers[s].promised_split(s, st.tick, prom_sure, prom_drop);
    const int32_t free_units = eng.free_elixir_units(st, s);
    const float own_elx_f = static_cast<float>(own_ms.elixir) / static_cast<float>(ELIXIR_SCALE);
    const float free_elx_f = static_cast<float>(free_units) / static_cast<float>(ELIXIR_SCALE);
    const int32_t whole_elx = own_ms.whole_elixir();
    const bool match_active = st.has_match && !st.match.ended && (st.tick >= st.match.start_cooldown_ticks);

    // Helper: resolve dynamic slot (Mirror / MergeMaiden / Evo / Hero / Basic)
    struct ResolvedSlot {
        int32_t v2_id = 0;
        int32_t form = CRSIM_V2_FORM_BASIC;
        int32_t search_tcid = INVALID_ROW_INDEX;
        int32_t effective_cost = 0;
        bool is_evo_slot = false;
        bool is_evo_ready = false;
        int32_t evo_count = 0;
        int32_t evo_cycles = 0;
        bool is_hero_slot = false;
        bool is_mirrored = false;
        bool mirror_has_target = false;
        bool is_merge_maiden = false;
        bool merge_maiden_high = false;
    };

    auto resolve_deck_slot = [&](int32_t side_idx, int32_t didx, int32_t card_lvl, int32_t side_prom_sure) noexcept -> ResolvedSlot {
        ResolvedSlot rs{};
        const MatchSide& ms = st.match.sides[side_idx];
        if (didx < 0 || didx >= ms.deck_size) return rs;
        const MatchCard& mc = ms.deck[didx];
        const int32_t sflag = ms.slot_flags[didx];
        rs.is_evo_slot = (sflag & SLOT_FLAG_EVOLUTION) != 0;
        rs.is_hero_slot = (sflag & SLOT_FLAG_HERO) != 0;
        rs.evo_count = ms.evolution_counts[didx];

        if (mc.mirror) {
            rs.is_mirrored = true;
            rs.form = CRSIM_V2_FORM_MIRRORED;
            MirrorItem mi = st.match.mirror_item(side_idx, didx, card_lvl);
            if (mi.has_repeats && mi.repeats.valid && mi.repeats.card_id != INVALID_ROW_INDEX) {
                rs.mirror_has_target = true;
                rs.search_tcid = mi.repeats.card_id;
                rs.effective_cost = mi.cost;
                int32_t rep_v2 = ct.map_table_card(mi.repeats.card_id);
                if (!legacy && ct.deployed_card(mi.repeats.card_id) == kMergeMaidenV2Id) {
                    rep_v2 = kMergeMaidenV2Id;
                    rs.is_merge_maiden = true;
                    rs.merge_maiden_high = mi.repeats.cost >= 6;
                }
                rs.v2_id = (rep_v2 > 0) ? rep_v2 : kMirrorV2Id;
            } else {
                rs.mirror_has_target = false;
                rs.search_tcid = INVALID_ROW_INDEX;
                rs.effective_cost = 0;
                rs.v2_id = kMirrorV2Id;
            }
            return rs;
        }

        if (mc.variant.valid) {
            rs.is_merge_maiden = true;
            int32_t opt = st.match.pick_option(side_idx, mc.card_id, side_prom_sure);
            VariantItem vi = st.match.variant_item(side_idx, didx, opt);
            rs.v2_id = kMergeMaidenV2Id;
            rs.form = CRSIM_V2_FORM_BASIC;
            rs.effective_cost = vi.valid ? vi.cost : mc.cost;
            rs.search_tcid = vi.valid ? vi.spell_id : mc.card_id;
            rs.merge_maiden_high = (rs.effective_cost >= 6);
            return rs;
        }

        EvolutionItem ei = st.match.item(side_idx, didx);
        MatchCardRef evo_ref{};
        if (rs.is_evo_slot && mc.find_form(MatchCard::EVO_FORM, evo_ref)) {
            rs.evo_cycles = std::max(1, evo_ref.dark_elixir_cost);
            rs.is_evo_ready = (ei.field == EVO_FIELD_EVOLVED);
        }

        if (ei.field == EVO_FIELD_EVOLVED && ei.spell.valid && ei.spell.card_id != INVALID_ROW_INDEX) {
            rs.search_tcid = ei.spell.card_id;
            rs.effective_cost = ei.cost;
            rs.form = CRSIM_V2_FORM_EVO;
            int32_t ev2 = ct.map_table_card(ei.spell.card_id);
            rs.v2_id = (ev2 > 0) ? ev2 : ct.map_table_card(mc.card_id);
        } else if (ei.field == EVO_FIELD_HERO && ei.spell.valid && ei.spell.card_id != INVALID_ROW_INDEX) {
            rs.search_tcid = ei.spell.card_id;
            rs.effective_cost = ei.cost;
            rs.form = CRSIM_V2_FORM_HERO;
            int32_t hv2 = ct.map_table_card(ei.spell.card_id);
            rs.v2_id = (hv2 > 0) ? hv2 : ct.map_table_card(mc.card_id);
        } else {
            rs.search_tcid = mc.card_id;
            rs.effective_cost = ei.cost;
            rs.form = CRSIM_V2_FORM_BASIC;
            rs.v2_id = ct.map_table_card(mc.card_id);
        }
        return rs;
    };

    // ------------------------------------------------------------------------
    // 1. Hand tokens (N_HAND = 4, D_HAND = 20) & legal masks
    // ------------------------------------------------------------------------
    int32_t* hand_ids   = buf.hand_ids + e_idx * CRSIM_V2_N_HAND;
    int32_t* hand_forms = buf.hand_forms + e_idx * CRSIM_V2_N_HAND;
    float*   hand_feats = buf.hand_feats + e_idx * CRSIM_V2_N_HAND * CRSIM_V2_D_HAND;
    uint8_t* hand_mask  = buf.hand_mask + e_idx * CRSIM_V2_N_HAND;
    uint8_t* legal_act  = buf.legal_action_mask + e_idx * CRSIM_V2_A_SLOTS;
    uint8_t* legal_tile = buf.legal_tile_mask + e_idx * CRSIM_V2_N_HAND * CRSIM_V2_N_TILES;

    std::memset(hand_ids, 0, sizeof(int32_t) * CRSIM_V2_N_HAND);
    std::memset(hand_forms, 0, sizeof(int32_t) * CRSIM_V2_N_HAND);
    std::memset(hand_feats, 0, sizeof(float) * CRSIM_V2_N_HAND * CRSIM_V2_D_HAND);
    std::memset(hand_mask, 0, CRSIM_V2_N_HAND);
    std::memset(legal_act, 0, CRSIM_V2_A_SLOTS);
    legal_act[0] = 1u; // WAIT always legal

    for (int32_t hi = 0; hi < CRSIM_V2_N_HAND; ++hi) {
        uint8_t* tile_dst = legal_tile + static_cast<size_t>(hi) * CRSIM_V2_N_TILES;
        const int32_t didx = own_ms.hand.slots[hi];
        if (didx < 0 || didx >= own_ms.deck_size) {
            std::memset(tile_dst, 0, CRSIM_V2_N_TILES);
            continue;
        }
        ResolvedSlot rs = resolve_deck_slot(s, didx, own_card_lvl, prom_sure);
        const bool is_pend = st.cmd_trackers[s].is_pending(s, didx, st.tick);

        int32_t try_search_cid = INVALID_ROW_INDEX;
        PlayerGiving pg = eng.try_card(st, s, hi, own_card_lvl, &try_search_cid);
        int32_t mask_cid = (try_search_cid != INVALID_ROW_INDEX) ? try_search_cid : rs.search_tcid;

        int32_t legal_cnt = 0;
        if (mask_cid != INVALID_ROW_INDEX) {
            const uint8_t* cached_m = env.mask_cache.get_or_compute(
                eng, s, didx, mask_cid, topo_hash, masks, mask_n, legal_cnt);
            std::memcpy(tile_dst, cached_m, CRSIM_V2_N_TILES);
        } else {
            std::memset(tile_dst, 0, CRSIM_V2_N_TILES);
        }

        const bool affordable = (!rs.is_mirrored || rs.mirror_has_target)
            && PlayerCommandTracker::covers(whole_elx, rs.effective_cost, prom_sure);
        const bool slot_legal = match_active && pg.given() && (legal_cnt > 0);

        hand_ids[hi] = rs.v2_id;
        hand_forms[hi] = rs.form;
        hand_mask[hi] = 1u;
        legal_act[1 + hi] = slot_legal ? 1u : 0u;

        bool is_even = (mask_cid != INVALID_ROW_INDEX) && is_even_footprint_building(eng.deploy_card(mask_cid));
        bool deploy_any = (mask_cid != INVALID_ROW_INDEX) && eng.deploy_card(mask_cid).can_deploy_on_enemy_side;
        bool is_champ = (rs.v2_id > 0 && rs.v2_id < CRSIM_V2_V_CARD && ct.v2_card_is_champion[static_cast<size_t>(rs.v2_id)] != 0);

        float* hf = hand_feats + static_cast<size_t>(hi) * CRSIM_V2_D_HAND;
        hf[0]  = static_cast<float>(rs.effective_cost) * 0.1f;
        hf[1]  = affordable ? 1.0f : 0.0f;
        hf[2]  = is_pend ? 1.0f : 0.0f;
        hf[3]  = static_cast<float>(legal_cnt) / static_cast<float>(CRSIM_V2_N_TILES);
        hf[4]  = clampf(static_cast<float>(rs.effective_cost) - free_elx_f, 0.0f, 10.0f) * 0.1f;
        hf[5]  = is_even ? 1.0f : 0.0f;
        hf[6]  = deploy_any ? 1.0f : 0.0f;
        hf[7]  = 1.0f;
        hf[8]  = rs.is_evo_slot ? 1.0f : 0.0f;
        hf[9]  = rs.is_evo_ready ? 1.0f : 0.0f;
        hf[10] = (rs.evo_cycles > 0) ? clampf(static_cast<float>(rs.evo_count) / static_cast<float>(rs.evo_cycles), 0.0f, 1.0f) : 0.0f;
        hf[11] = (rs.evo_cycles > 0) ? clampf(static_cast<float>(std::max(0, rs.evo_cycles - rs.evo_count)) * 0.5f, 0.0f, 1.0f) : 0.0f;
        hf[12] = rs.is_hero_slot ? 1.0f : 0.0f;
        hf[13] = (rs.is_mirrored && rs.mirror_has_target) ? 1.0f : 0.0f;
        hf[14] = (rs.is_mirrored && rs.mirror_has_target) ? 1.10f : 1.0f;
        hf[15] = rs.is_merge_maiden ? 1.0f : 0.0f;
        hf[16] = rs.merge_maiden_high ? 1.0f : 0.0f;
        hf[17] = rs.is_merge_maiden ? clampf((free_elx_f - 6.0f) * 0.1f, -1.0f, 1.0f) : 0.0f;
        hf[18] = is_champ ? 1.0f : 0.0f;
        hf[19] = slot_legal ? 1.0f : 0.0f;
    }

    // ------------------------------------------------------------------------
    // 2. Deck queue tokens (N_QUEUE = 4, D_QUEUE = 12)
    // ------------------------------------------------------------------------
    int32_t* q_ids   = buf.queue_ids + e_idx * CRSIM_V2_N_QUEUE;
    int32_t* q_forms = buf.queue_forms + e_idx * CRSIM_V2_N_QUEUE;
    float*   q_feats = buf.queue_feats + e_idx * CRSIM_V2_N_QUEUE * CRSIM_V2_D_QUEUE;
    uint8_t* q_mask  = buf.queue_mask + e_idx * CRSIM_V2_N_QUEUE;
    std::memset(q_ids, 0, sizeof(int32_t) * CRSIM_V2_N_QUEUE);
    std::memset(q_forms, 0, sizeof(int32_t) * CRSIM_V2_N_QUEUE);
    std::memset(q_feats, 0, sizeof(float) * CRSIM_V2_N_QUEUE * CRSIM_V2_D_QUEUE);
    std::memset(q_mask, 0, CRSIM_V2_N_QUEUE);

    for (int32_t qi = 0; qi < CRSIM_V2_N_QUEUE && qi < own_ms.hand.queue_size; ++qi) {
        const int32_t didx = own_ms.hand.queue[qi];
        if (didx < 0 || didx >= own_ms.deck_size) continue;
        ResolvedSlot rs = resolve_deck_slot(s, didx, own_card_lvl, prom_sure);
        q_ids[qi] = rs.v2_id;
        q_forms[qi] = rs.form;
        q_mask[qi] = 1u;
        bool is_even = (rs.search_tcid != INVALID_ROW_INDEX) && is_even_footprint_building(eng.deploy_card(rs.search_tcid));
        bool deploy_any = (rs.search_tcid != INVALID_ROW_INDEX) && eng.deploy_card(rs.search_tcid).can_deploy_on_enemy_side;
        bool is_champ = (rs.v2_id > 0 && rs.v2_id < CRSIM_V2_V_CARD && ct.v2_card_is_champion[static_cast<size_t>(rs.v2_id)] != 0);

        float* qf = q_feats + static_cast<size_t>(qi) * CRSIM_V2_D_QUEUE;
        qf[0]  = static_cast<float>(qi) / 3.0f;
        qf[1]  = static_cast<float>(rs.effective_cost) * 0.1f;
        qf[2]  = (qi == 0) ? 1.0f : 0.0f;
        qf[3]  = (qi == 0) ? clampf(static_cast<float>(own_ms.hand.cooldown_ms) * 0.001f, 0.0f, 2.0f) : 0.0f;
        qf[4]  = is_even ? 1.0f : 0.0f;
        qf[5]  = 1.0f;
        qf[6]  = rs.is_evo_slot ? 1.0f : 0.0f;
        qf[7]  = rs.is_evo_ready ? 1.0f : 0.0f;
        qf[8]  = (rs.evo_cycles > 0) ? clampf(static_cast<float>(rs.evo_count) / static_cast<float>(rs.evo_cycles), 0.0f, 1.0f) : 0.0f;
        qf[9]  = rs.is_hero_slot ? 1.0f : 0.0f;
        qf[10] = is_champ ? 1.0f : 0.0f;
        qf[11] = deploy_any ? 1.0f : 0.0f;
    }

    // ------------------------------------------------------------------------
    // 3. Dual Active Ability Slots (N_ABILITY = 2, D_ABILITY = 24, ABILITY_X_IDX = 7)
    // ------------------------------------------------------------------------
    int32_t* ab_ids     = buf.ability_ids + e_idx * CRSIM_V2_N_ABILITY;
    int32_t* ab_src_ids = buf.ability_source_card_ids + e_idx * CRSIM_V2_N_ABILITY;
    float*   ab_feats   = buf.ability_feats + e_idx * CRSIM_V2_N_ABILITY * CRSIM_V2_D_ABILITY;
    uint8_t* ab_mask    = buf.ability_mask + e_idx * CRSIM_V2_N_ABILITY;
    std::memset(ab_ids, 0, sizeof(int32_t) * CRSIM_V2_N_ABILITY);
    std::memset(ab_src_ids, 0, sizeof(int32_t) * CRSIM_V2_N_ABILITY);
    std::memset(ab_feats, 0, sizeof(float) * CRSIM_V2_N_ABILITY * CRSIM_V2_D_ABILITY);
    std::memset(ab_mask, 0, CRSIM_V2_N_ABILITY);

    const uint64_t casting_bit = eng.entity_flags().casting_ability;
    for (int32_t k = 0; k < CRSIM_V2_N_ABILITY; ++k) {
        const ChampionSlotState& cs = st.champion_slots[s][k];
        if (!cs.active || cs.champion_unit_id == INVALID_ROW_INDEX) continue;
        const UnitRow& cu = tbl.units[static_cast<size_t>(cs.champion_unit_id)];
        if (cu.ability_id == INVALID_ROW_INDEX) continue;
        const int32_t ab_v2 = ct.map_ability_row(cu.ability_id);
        if (ab_v2 <= 0) continue;

        const AbilityRow& ab = tbl.abilities[static_cast<size_t>(cu.ability_id)];
        int32_t src_v2 = 0;
        if (cs.deck_index >= 0 && cs.deck_index < own_ms.deck_size) {
            ResolvedSlot rs = resolve_deck_slot(s, cs.deck_index, own_card_lvl, prom_sure);
            src_v2 = rs.v2_id;
        }
        if (src_v2 <= 0 && cs.champion_unit_id >= 0
            && static_cast<size_t>(cs.champion_unit_id) < ct.table_unit_to_v2_card.size()) {
            src_v2 = ct.table_unit_to_v2_card[static_cast<size_t>(cs.champion_unit_id)];
        }

        int32_t obj_id = eng.champion_unit_id(st, s, k);
        const CharacterSlot* champ_ptr = nullptr;
        if (obj_id != INVALID_ENTITY_ID) {
            for (int32_t i = 0; i < st.holder.live_count; ++i) {
                const EntityRef& er = st.holder.live[i];
                if (er.id == obj_id && er.kind == KIND_CHARACTER) {
                    champ_ptr = &st.characters[er.slot];
                    break;
                }
            }
        }

        PlayerGiving try_ab = (obj_id != INVALID_ENTITY_ID) ? eng.try_ability(st, s, obj_id) : PlayerGiving{};
        const bool ab_ready = match_active && (obj_id != INVALID_ENTITY_ID) && try_ab.given();
        const bool ab_active = (cs.state == champion_button_state::CASTING
                                || cs.state == champion_button_state::PENDING
                                || (champ_ptr != nullptr && (champ_ptr->timers.ability_ready
                                    || (champ_ptr->flags & casting_bit) != 0)));
        const bool affordable = PlayerCommandTracker::covers(whole_elx, ab.mana_cost, prom_sure);

        ab_ids[k] = ab_v2;
        ab_src_ids[k] = src_v2;
        ab_mask[k] = 1u;
        legal_act[5 + k] = ab_ready ? 1u : 0u;

        float* af = ab_feats + static_cast<size_t>(k) * CRSIM_V2_D_ABILITY;
        af[0] = 1.0f;
        af[1] = (champ_ptr != nullptr) ? 1.0f : 0.0f;
        af[2] = ab_ready ? 1.0f : 0.0f;
        af[3] = ab_active ? 1.0f : 0.0f;
        af[4] = clampf(static_cast<float>(cs.cooldown_ms) / static_cast<float>(std::max(1000, cs.cooldown_full_ms)), 0.0f, 1.0f);
        af[5] = static_cast<float>(ab.mana_cost) * 0.1f;
        af[6] = affordable ? 1.0f : 0.0f;

        if (champ_ptr != nullptr) {
            int32_t sx = 0, sy = 0;
            world_units_to_self_units(s, champ_ptr->x, champ_ptr->y, sx, sy);
            float hp = champ_ptr->has_hit_points ? static_cast<float>(std::max(0, champ_ptr->hp.hit_points)) : 0.0f;
            float mhp = champ_ptr->has_hit_points ? static_cast<float>(std::max(1, champ_ptr->hp.maximum)) : 1.0f;
            float sh = champ_ptr->has_hit_points ? static_cast<float>(std::max(0, champ_ptr->hp.shield)) : 0.0f;
            af[7]  = clampf(static_cast<float>(sx) / static_cast<float>(ARENA_W), 0.0f, 1.0f); // ABILITY_X_IDX = 7
            af[8]  = clampf(static_cast<float>(sy) / static_cast<float>(ARENA_H), 0.0f, 1.0f);
            af[9]  = hp / mhp;
            af[10] = symlog10(hp);
            if (ab.resurrect_enemies || ab.resurrect_own_troops) {
                af[11] = clampf(static_cast<float>(champ_ptr->souls) / 16.0f, 0.0f, 1.0f);
            } else if (cs.charges >= 0) {
                af[11] = clampf(static_cast<float>(cs.charges) / static_cast<float>(std::max(1, ab.max_charges)), 0.0f, 1.0f);
            } else {
                af[11] = 1.0f;
            }
            af[20] = sh / mhp;
            af[21] = (champ_ptr->reference_id != INVALID_ENTITY_ID) ? 1.0f : 0.0f;
        } else {
            af[7] = 0.5f; // X-mirror invariant center when off-field
            af[8] = 0.0f;
        }

        // AbilityGhost (+30t) ONLY when ability_ready == 1 && enable_ability_ghost
        if (ab_ready && enable_ability_ghost && phys_ghost != nullptr && phys_ghost->valid) {
            CrSimV2AbilityGhostResult agr{};
            compute_ability_ghost_core(ct, eng, st, ab_scratch, s, k, phys_ghost->base30, agr);
            if (agr.valid) {
                af[12] = agr.delta_own_hp;
                af[13] = agr.delta_opp_hp;
                af[14] = agr.delta_tower_dmg;
                af[15] = agr.kills_elixir;
                af[16] = agr.hits_count;
                af[17] = agr.net_value;
                af[18] = 1.0f;
            }
        }
        af[19] = clampf(static_cast<float>(cs.cooldown_ms) / 25000.0f, 0.0f, 1.5f);
        af[22] = (src_v2 >= CRSIM_V2_CARD_HERO_OFFSET && src_v2 < CRSIM_V2_CARD_ABILITY_OFFSET) ? 1.0f : 0.0f;
        af[23] = clampf(static_cast<float>(ab.mana_cost) - free_elx_f, 0.0f, 10.0f) * 0.1f;
    }

    // ------------------------------------------------------------------------
    // 4. Own pending commands (N_OWN_PENDING = 4, D_PENDING = 12, PENDING_X_IDX = 1)
    // ------------------------------------------------------------------------
    auto fill_pending = [&](
        int32_t cmd_owner_side,
        int32_t* p_ids, int32_t* p_forms, float* p_feats, uint8_t* p_mask) noexcept {
        if (!p_ids || !p_forms || !p_feats || !p_mask) return;
        std::memset(p_ids, 0, sizeof(int32_t) * CRSIM_V2_N_OWN_PENDING);
        std::memset(p_forms, 0, sizeof(int32_t) * CRSIM_V2_N_OWN_PENDING);
        std::memset(p_feats, 0, sizeof(float) * CRSIM_V2_N_OWN_PENDING * CRSIM_V2_D_PENDING);
        std::memset(p_mask, 0, CRSIM_V2_N_OWN_PENDING);
        int32_t cnt = 0;
        for (int32_t ci = 0; ci < st.commands.count && cnt < CRSIM_V2_N_OWN_PENDING; ++ci) {
            const QueuedBattleCommand& qc = st.commands.items[ci];
            if (qc.executed || (qc.side & 1) != cmd_owner_side) continue;
            int32_t v2id = 0;
            int32_t form = CRSIM_V2_FORM_BASIC;
            int32_t cost = 0;
            uint8_t cat = 0;
            int32_t wx = qc.x, wy = qc.y;
            bool is_ab = false;

            if (qc.kind == BattleCmdKind::USE_ABILITY) {
                is_ab = true;
                form = CRSIM_V2_FORM_HERO;
                wx = ARENA_W / 2;
                wy = ARENA_H / 2;
                for (int32_t li = 0; li < st.holder.live_count; ++li) {
                    const EntityRef& er = st.holder.live[li];
                    if (er.id == qc.object_id && er.kind == KIND_CHARACTER) {
                        const CharacterSlot& c = st.characters[er.slot];
                        wx = c.x; wy = c.y;
                        const UnitRow& u = tbl.units[static_cast<size_t>(c.unit_id)];
                        if (u.ability_id != INVALID_ROW_INDEX) {
                            v2id = ct.map_ability_row(u.ability_id);
                            cost = tbl.abilities[static_cast<size_t>(u.ability_id)].mana_cost;
                        }
                        break;
                    }
                }
            } else {
                v2id = ct.map_table_card(qc.card_id);
                if (qc.kind == BattleCmdKind::PLAY_MIRROR) {
                    form = CRSIM_V2_FORM_MIRRORED;
                } else if (v2id > 0 && v2id < CRSIM_V2_V_CARD) {
                    form = ct.v2_card_form[static_cast<size_t>(v2id)];
                }
                if (v2id > 0 && v2id < CRSIM_V2_V_CARD) {
                    cost = ct.v2_card_cost[static_cast<size_t>(v2id)];
                    cat = ct.v2_card_category[static_cast<size_t>(v2id)];
                }
                if (qc.kind == BattleCmdKind::PLAY_VARIANT && qc.card_id >= 0
                    && static_cast<size_t>(qc.card_id) < tbl.cards.size()) {
                    const MatchCard& mc = eng.match_card(qc.card_id);
                    if (qc.variant_option >= 0 && qc.variant_option < mc.variant.option_count) {
                        cost = mc.variant.options[qc.variant_option].cost;
                    }
                }
            }

            if (!legacy) {
                // One owner-only descriptor for hand/ability, mirrored and
                // variant reservations. Never recompute at execution prices.
                const auto& tracker = st.cmd_trackers[cmd_owner_side];
                for (int j = 0; j < tracker.count; ++j) {
                    const auto& rec = tracker.commands[j];
                    if (rec.command_id != qc.tracked_cmd_id) continue;
                    cost = rec.cost;
                    if (is_ab && !v2id) {
                        v2id = ct.map_ability_row(rec.observed_ability_row);
                        wx = rec.observed_x;
                        wy = rec.observed_y;
                    } else if (!is_ab) {
                        const int id = ct.deployed_card(rec.observed_card_row);
                        if (id) v2id = id;
                        cat = ct.v2_card_category[v2id];
                        if (qc.kind != BattleCmdKind::PLAY_MIRROR) form = ct.v2_card_form[v2id];
                    }
                    break;
                }
            }
            int32_t sx = 0, sy = 0;
            world_units_to_self_units(s, wx, wy, sx, sy);
            p_ids[cnt] = v2id;
            p_forms[cnt] = form;
            p_mask[cnt] = 1u;
            float* pf = p_feats + static_cast<size_t>(cnt) * CRSIM_V2_D_PENDING;
            pf[0]  = 1.0f;
            pf[1]  = clampf(static_cast<float>(sx) / static_cast<float>(ARENA_W), 0.0f, 1.0f); // PENDING_X_IDX = 1
            pf[2]  = clampf(static_cast<float>(sy) / static_cast<float>(ARENA_H), 0.0f, 1.0f);
            pf[3]  = clampf(static_cast<float>(std::max(0, qc.run_tick - st.tick)) / 20.0f, 0.0f, 1.0f);
            pf[4]  = static_cast<float>(cost) * 0.1f;
            pf[5]  = (!is_ab && cat == 2u) ? 1.0f : 0.0f;
            pf[6]  = (!is_ab && cat == 1u) ? 1.0f : 0.0f;
            pf[7]  = (!is_ab && cat == 0u) ? 1.0f : 0.0f;
            pf[8]  = (qc.kind == BattleCmdKind::PLAY_MIRROR) ? 1.0f : 0.0f;
            pf[9]  = (qc.kind == BattleCmdKind::PLAY_VARIANT) ? 1.0f : 0.0f;
            pf[10] = is_ab ? 1.0f : 0.0f;
            pf[11] = (form == CRSIM_V2_FORM_EVO || form == CRSIM_V2_FORM_HERO) ? 1.0f : 0.0f;
            ++cnt;
        }
    };
    fill_pending(
        s,
        buf.own_pending_ids + e_idx * CRSIM_V2_N_OWN_PENDING,
        buf.own_pending_forms + e_idx * CRSIM_V2_N_OWN_PENDING,
        buf.own_pending_feats + e_idx * CRSIM_V2_N_OWN_PENDING * CRSIM_V2_D_PENDING,
        buf.own_pending_mask + e_idx * CRSIM_V2_N_OWN_PENDING);

    // ------------------------------------------------------------------------
    // 5. Public Opponent Tracker: 8-card FIFO cycle + 16-step recent ring
    //    (OPP_CYCLE_X_IDX = 5, OPP_RECENT_X_IDX = 1)
    // ------------------------------------------------------------------------
    const CausalTrackerV2& ct_trk = legacy ? env.legacy[s] : static_cast<const CausalTrackerV2&>(env.causal[s]);
    int32_t* oc_ids   = buf.opp_cycle_ids + e_idx * CRSIM_V2_N_OPP_CYCLE;
    int32_t* oc_forms = buf.opp_cycle_forms + e_idx * CRSIM_V2_N_OPP_CYCLE;
    float*   oc_feats = buf.opp_cycle_feats + e_idx * CRSIM_V2_N_OPP_CYCLE * CRSIM_V2_D_OPP_CYCLE;
    uint8_t* oc_mask  = buf.opp_cycle_mask + e_idx * CRSIM_V2_N_OPP_CYCLE;
    std::memset(oc_ids, 0, sizeof(int32_t) * CRSIM_V2_N_OPP_CYCLE);
    std::memset(oc_forms, 0, sizeof(int32_t) * CRSIM_V2_N_OPP_CYCLE);
    std::memset(oc_feats, 0, sizeof(float) * CRSIM_V2_N_OPP_CYCLE * CRSIM_V2_D_OPP_CYCLE);
    std::memset(oc_mask, 0, CRSIM_V2_N_OPP_CYCLE);

    const float unk_frac = static_cast<float>(std::max(0, 8 - ct_trk.opp_cycle_count)) / 8.0f;
    for (int32_t hi = 0; hi < ct_trk.opp_cycle_count && hi < CRSIM_V2_N_OPP_CYCLE; ++hi) {
        const OppCycleEntryV2& ce = ct_trk.opp_cycle[hi];
        if (!ce.valid) continue;
        oc_ids[hi] = ce.v2_card_id;
        oc_forms[hi] = ce.last_form;
        oc_mask[hi] = 1u;
        float* f = oc_feats + static_cast<size_t>(hi) * CRSIM_V2_D_OPP_CYCLE;
        f[0]  = 1.0f;
        f[1]  = clampf(static_cast<float>(ce.plays_since) / 4.0f, 0.0f, 2.0f);
        // A card re-enters only after four *completed draws*. Any
        // outstanding hole increases the public queue length by one.
        f[2]  = (ce.plays_since >= 4 + (legacy ? 0 : env.causal[s].holes)) ? 1.0f : 0.0f;
        f[3]  = clampf(static_cast<float>(std::max(0, st.tick - ce.last_tick)) / 600.0f, 0.0f, 2.0f);
        f[4]  = static_cast<float>(ce.cost) * 0.1f;
        f[5]  = ce.last_x_norm; // OPP_CYCLE_X_IDX = 5
        f[6]  = ce.last_y_norm;
        f[7]  = unk_frac;
        f[8]  = ce.seen_evo ? 1.0f : 0.0f;
        f[9]  = (ce.seen_evo && ce.public_evo_cycles > 0)
            ? clampf(static_cast<float>(ce.public_evo_count) / static_cast<float>(ce.public_evo_cycles), 0.0f, 1.0f) : 0.0f;
        f[10] = (ce.seen_evo && ce.public_evo_cycles > 0 && ce.public_evo_count >= ce.public_evo_cycles) ? 1.0f : 0.0f;
        f[11] = ce.seen_hero ? 1.0f : 0.0f;
        f[12] = clampf(static_cast<float>(ce.times_played) * 0.1f, 0.0f, 2.0f);
        f[13] = (ce.base_v2_id > 0 && ce.base_v2_id < CRSIM_V2_V_CARD && ct.v2_card_is_champion[static_cast<size_t>(ce.base_v2_id)]) ? 1.0f : 0.0f;
        f[14] = (ce.base_v2_id > 0 && ce.base_v2_id < CRSIM_V2_V_CARD && ct.v2_card_category[static_cast<size_t>(ce.base_v2_id)] == 2u) ? 1.0f : 0.0f;
        f[15] = clampf(static_cast<float>(ce.ability_cd_rem_ms) / static_cast<float>(std::max(1000, ce.ability_cd_full_ms)), 0.0f, 1.0f);
    }

    int32_t* or_ids   = buf.opp_recent_ids + e_idx * CRSIM_V2_N_OPP_RECENT;
    int32_t* or_forms = buf.opp_recent_forms + e_idx * CRSIM_V2_N_OPP_RECENT;
    float*   or_feats = buf.opp_recent_feats + e_idx * CRSIM_V2_N_OPP_RECENT * CRSIM_V2_D_OPP_RECENT;
    uint8_t* or_mask  = buf.opp_recent_mask + e_idx * CRSIM_V2_N_OPP_RECENT;
    std::memset(or_ids, 0, sizeof(int32_t) * CRSIM_V2_N_OPP_RECENT);
    std::memset(or_forms, 0, sizeof(int32_t) * CRSIM_V2_N_OPP_RECENT);
    std::memset(or_feats, 0, sizeof(float) * CRSIM_V2_N_OPP_RECENT * CRSIM_V2_D_OPP_RECENT);
    std::memset(or_mask, 0, CRSIM_V2_N_OPP_RECENT);

    for (int32_t rk = 0; rk < ct_trk.opp_recent_count && rk < CRSIM_V2_N_OPP_RECENT; ++rk) {
        const OppRecentEventV2* ev = ct_trk.recent_at(rk);
        if (!ev || !ev->valid) continue;
        or_ids[rk] = ev->v2_card_id;
        or_forms[rk] = ev->form;
        or_mask[rk] = 1u;
        float* rf = or_feats + static_cast<size_t>(rk) * CRSIM_V2_D_OPP_RECENT;
        rf[0] = 1.0f;
        rf[1] = ev->x_norm; // OPP_RECENT_X_IDX = 1
        rf[2] = ev->y_norm;
        rf[3] = clampf(static_cast<float>(std::max(0, st.tick - ev->tick)) / 600.0f, 0.0f, 2.0f);
        rf[4] = static_cast<float>(ev->cost) * 0.1f;
        rf[5] = (ev->form == CRSIM_V2_FORM_EVO) ? 1.0f : 0.0f;
        rf[6] = (ev->form == CRSIM_V2_FORM_HERO || ev->is_ability) ? 1.0f : 0.0f;
        rf[7] = (ev->form == CRSIM_V2_FORM_MIRRORED) ? 1.0f : 0.0f;
    }

    // ------------------------------------------------------------------------
    // 6. Full 12ch base_map (incl. full AreaEffect circle radii ch8/ch9 & t+20 Ghost ch10/ch11)
    // ------------------------------------------------------------------------
    float* bmap = buf.base_map + e_idx * CRSIM_V2_GRID_H * CRSIM_V2_GRID_W * CRSIM_V2_BASE_MAP_CH;
    std::memset(bmap, 0, sizeof(float) * CRSIM_V2_GRID_H * CRSIM_V2_GRID_W * CRSIM_V2_BASE_MAP_CH);

    // Static river cue on ch 7 (100% X-mirror symmetric)
    for (int32_t ty = 15; ty <= 16; ++ty) {
        for (int32_t tx = 0; tx < CRSIM_V2_GRID_W; ++tx) {
            if (tx == 3 || tx == 14) continue;
            bmap[(ty * CRSIM_V2_GRID_W + tx) * CRSIM_V2_BASE_MAP_CH + 7] = 0.5f;
        }
    }

    uint16_t tile_ent_cnt[CRSIM_V2_N_TILES] = {};
    int32_t own_collectors = 0, opp_collectors = 0;
    int32_t own_troop_cnt = 0, opp_troop_cnt = 0;
    float own_total_hp = 0.0f, opp_total_hp = 0.0f;

    for (int32_t i = 0; i < st.holder.live_count; ++i) {
        const EntityRef& er = st.holder.live[i];
        if (er.kind == KIND_CHARACTER) {
            const CharacterSlot& c = st.characters[er.slot];
            if (!c.alive) continue;
            const bool is_mine = ((c.side & 1) == s);
            const float hp = c.has_hit_points ? static_cast<float>(std::max(0, c.hp.hit_points + c.hp.shield)) : 0.0f;
            const UnitRow& u = tbl.units[static_cast<size_t>(c.unit_id)];

            int32_t sx = 0, sy = 0;
            world_units_to_self_units(s, c.x, c.y, sx, sy);
            int32_t tx = std::max(0, std::min(CRSIM_V2_GRID_W - 1, sx / 1000));
            int32_t ty = std::max(0, std::min(CRSIM_V2_GRID_H - 1, sy / 1000));
            int32_t tidx = ty * CRSIM_V2_GRID_W + tx;

            float* cell = bmap + static_cast<size_t>(tidx) * CRSIM_V2_BASE_MAP_CH;
            if (c.is_tower || c.building) cell[is_mine ? 4 : 5] += hp;
            else if (c.air)               cell[is_mine ? 2 : 3] += hp;
            else                          cell[is_mine ? 0 : 1] += hp;
            ++tile_ent_cnt[tidx];

            if (!c.is_tower) {
                if (is_mine) {
                    own_total_hp += hp;
                    if (!c.building) ++own_troop_cnt;
                    if (u.mana_collect_amount > 0) ++own_collectors;
                } else {
                    opp_total_hp += hp;
                    if (!c.building) ++opp_troop_cnt;
                    if (u.mana_collect_amount > 0) ++opp_collectors;
                }
            }
        } else if (er.kind == KIND_PROJECTILE) {
            const ProjectileState& p = st.projectiles[er.slot].state;
            int32_t sx = 0, sy = 0;
            world_units_to_self_units(s, p.x, p.y, sx, sy);
            int32_t tx = std::max(0, std::min(CRSIM_V2_GRID_W - 1, sx / 1000));
            int32_t ty = std::max(0, std::min(CRSIM_V2_GRID_H - 1, sy / 1000));
            int32_t tidx = ty * CRSIM_V2_GRID_W + tx;
            bmap[static_cast<size_t>(tidx) * CRSIM_V2_BASE_MAP_CH + 6] += ((p.side & 1) == s) ? 1.0f : -1.0f;
            ++tile_ent_cnt[tidx];
        } else if (er.kind == KIND_AREA_EFFECT) {
            const AreaEffectState& a = st.areas[er.slot].state;
            const AreaEffectRow& ar = tbl.area_effects[static_cast<size_t>(a.row_index)];
            const bool is_mine = ((a.side & 1) == s);
            int32_t sx = 0, sy = 0;
            world_units_to_self_units(s, a.x, a.y, sx, sy);
            int32_t rad = std::max(0, a.radius_now(ar));
            int32_t ch = is_mine ? 8 : 9;

            if (rad <= 500) {
                int32_t tx = std::max(0, std::min(CRSIM_V2_GRID_W - 1, sx / 1000));
                int32_t ty = std::max(0, std::min(CRSIM_V2_GRID_H - 1, sy / 1000));
                bmap[static_cast<size_t>(ty * CRSIM_V2_GRID_W + tx) * CRSIM_V2_BASE_MAP_CH + ch] += 1.0f;
            } else {
                int32_t min_tx = std::max(0, (sx - rad) / 1000);
                int32_t max_tx = std::min(CRSIM_V2_GRID_W - 1, (sx + rad) / 1000);
                int32_t min_ty = std::max(0, (sy - rad) / 1000);
                int32_t max_ty = std::min(CRSIM_V2_GRID_H - 1, (sy + rad) / 1000);
                int64_t r2 = static_cast<int64_t>(rad) * static_cast<int64_t>(rad);
                for (int32_t ty = min_ty; ty <= max_ty; ++ty) {
                    int64_t dy = static_cast<int64_t>(ty * 1000 + 500 - sy);
                    int64_t dy2 = dy * dy;
                    for (int32_t tx = min_tx; tx <= max_tx; ++tx) {
                        int64_t dx = static_cast<int64_t>(tx * 1000 + 500 - sx);
                        if (dx * dx + dy2 <= r2) {
                            bmap[static_cast<size_t>(ty * CRSIM_V2_GRID_W + tx) * CRSIM_V2_BASE_MAP_CH + ch] += 1.0f;
                        }
                    }
                }
            }
            int32_t ctx_t = std::max(0, std::min(CRSIM_V2_GRID_W - 1, sx / 1000));
            int32_t cty_t = std::max(0, std::min(CRSIM_V2_GRID_H - 1, sy / 1000));
            ++tile_ent_cnt[cty_t * CRSIM_V2_GRID_W + ctx_t];
        }
    }

    // Paint PhysGhost t+20 alive non-tower HP density onto base_map channels 10 (own) / 11 (opp)
    if (phys_ghost != nullptr && phys_ghost->valid) {
        const WorldGhostSnapshot& s20 = phys_ghost->snap20;
        for (int32_t i = 0; i < s20.count; ++i) {
            const WorldGhostEntitySample& sm = s20.items[i];
            if (sm.kind != KIND_CHARACTER || sm.is_tower || sm.hp_abs <= 0.0f) continue;
            int32_t sx = 0, sy = 0;
            world_units_to_self_units(s, sm.x, sm.y, sx, sy);
            int32_t tx = std::max(0, std::min(CRSIM_V2_GRID_W - 1, sx / 1000));
            int32_t ty = std::max(0, std::min(CRSIM_V2_GRID_H - 1, sy / 1000));
            int32_t ch = (static_cast<int32_t>(sm.side) == s) ? 10 : 11;
            bmap[static_cast<size_t>(ty * CRSIM_V2_GRID_W + tx) * CRSIM_V2_BASE_MAP_CH + ch] += sm.hp_abs;
        }
    }

    for (int32_t tidx = 0; tidx < CRSIM_V2_N_TILES; ++tidx) {
        float* cell = bmap + static_cast<size_t>(tidx) * CRSIM_V2_BASE_MAP_CH;
        if (cell[0] != 0.0f) cell[0] = symlog10(cell[0]);
        if (cell[1] != 0.0f) cell[1] = symlog10(cell[1]);
        if (cell[2] != 0.0f) cell[2] = symlog10(cell[2]);
        if (cell[3] != 0.0f) cell[3] = symlog10(cell[3]);
        if (cell[4] != 0.0f) cell[4] = symlog10(cell[4]);
        if (cell[5] != 0.0f) cell[5] = symlog10(cell[5]);
        if (cell[6] != 0.0f) cell[6] = clampf(cell[6], -3.0f, 3.0f);
        if (tile_ent_cnt[tidx] > 0) {
            cell[7] = clampf(cell[7] + std::log1p(static_cast<float>(tile_ent_cnt[tidx])) * 0.333333f, 0.0f, 2.0f);
        }
        if (cell[8] != 0.0f) cell[8] = clampf(cell[8], 0.0f, 3.0f);
        if (cell[9] != 0.0f) cell[9] = clampf(cell[9], 0.0f, 3.0f);
        if (cell[10] != 0.0f) cell[10] = symlog10(cell[10]);
        if (cell[11] != 0.0f) cell[11] = symlog10(cell[11]);
    }

    // ------------------------------------------------------------------------
    // 7. Arena Entities [0..36]: V_ENTITY IDs, status flags [12..25], target_slot, PhysGhost [38..49]
    // ------------------------------------------------------------------------
    int32_t* ent_ids      = buf.entity_ids + e_idx * CRSIM_V2_N_ARENA_ENT;
    int32_t* ent_card_ids = buf.entity_card_ids + e_idx * CRSIM_V2_N_ARENA_ENT;
    int32_t* ent_tgt_slot = buf.entity_target_slot + e_idx * CRSIM_V2_N_ARENA_ENT;
    float*   ent_feats    = buf.entity_feats + e_idx * CRSIM_V2_N_ARENA_ENT * CRSIM_V2_D_ENTITY;
    uint8_t* ent_mask     = buf.entity_mask + e_idx * CRSIM_V2_N_ARENA_ENT;

    std::memset(ent_ids, 0, sizeof(int32_t) * CRSIM_V2_N_ARENA_ENT);
    std::memset(ent_card_ids, 0, sizeof(int32_t) * CRSIM_V2_N_ARENA_ENT);
    for (int32_t k = 0; k < CRSIM_V2_N_ARENA_ENT; ++k) ent_tgt_slot[k] = -1;
    std::memset(ent_feats, 0, sizeof(float) * CRSIM_V2_N_ARENA_ENT * CRSIM_V2_D_ENTITY);
    std::memset(ent_mask, 0, CRSIM_V2_N_ARENA_ENT);

    // Project PhysGhost onto the 37 selected entity slots
    CrSimV2PhysGhostSummary pg_sum{};
    if (phys_ghost != nullptr && phys_ghost->valid) {
        project_world_ghost_to_summary(*phys_ghost, sel, s, pg_sum);
    }

    const EntityFlags& ef_bits = eng.entity_flags();

    // Index selected slots separately from the complete live list. A target
    // beyond the truncation boundary must still retain its aim coordinates.
    uint8_t selected[64]{};
    for (int k = 0; k < CRSIM_V2_N_TOWERS + sel.count_non_tower; ++k) {
        if (!sel.valid[k]) continue;
        unsigned b = static_cast<unsigned>(sel.entity_id[k]) & 63u;
        while (selected[b]) b = (b + 1) & 63u;
        selected[b] = static_cast<uint8_t>(k + 1);
    }
    auto find_slot_by_id = [&](int32_t eid) noexcept -> int32_t {
        if (eid == INVALID_ENTITY_ID) return -1;
        for (unsigned b = static_cast<unsigned>(eid) & 63u; selected[b]; b = (b + 1) & 63u) {
            int k = selected[b] - 1;
            if (sel.entity_id[k] == eid) return k;
        }
        return -1;
    };

    auto lookup_target_info = [&](int32_t tgt_id, int slot, bool& out_is_tower, float& out_tx_norm, float& out_ty_norm) noexcept -> bool {
        if (tgt_id == INVALID_ENTITY_ID) return false;
        int cs = slot >= 0 ? sel.char_slot[slot] : -1;
        if (cs < 0) {
            const auto* end = st.holder.live + st.holder.live_count;
            const auto* it = std::lower_bound(st.holder.live, end, tgt_id,
                [](const EntityRef& r, int id) { return r.id < id; });
            if (it == end || it->id != tgt_id || it->kind != KIND_CHARACTER) return false;
            cs = it->slot;
        }
        const auto& tc = st.characters[cs];
        out_is_tower = tc.is_tower;
        int32_t tsx = 0, tsy = 0;
        world_units_to_self_units(s, tc.x, tc.y, tsx, tsy);
        out_tx_norm = clampf(static_cast<float>(tsx) / static_cast<float>(ARENA_W), 0.0f, 1.0f);
        out_ty_norm = clampf(static_cast<float>(tsy) / static_cast<float>(ARENA_H), 0.0f, 1.0f);
        return true;
    };

    auto scan_buff_status = [&](const CharacterSlot& c) noexcept -> uint8_t {
        uint8_t acc = 0;
        for (int32_t bi = 0; bi < c.buffs.count; ++bi) {
            const BuffInstanceState& bs = c.buffs.at(st.buff_pool, bi);
            if (bs.finished || bs.buff_id < 0
                || static_cast<size_t>(bs.buff_id) >= ct.buff_status_flags.size()) continue;
            acc |= ct.buff_status_flags[static_cast<size_t>(bs.buff_id)];
        }
        return acc;
    };

    for (int32_t slot = 0; slot < CRSIM_V2_N_ARENA_ENT; ++slot) {
        if (!sel.valid[slot]) continue;
        ent_mask[slot] = 1u;
        float* ef = ent_feats + static_cast<size_t>(slot) * CRSIM_V2_D_ENTITY;

        if (sel.entity_kind[slot] == KIND_CHARACTER) {
            const int32_t cs_idx = sel.char_slot[slot];
            if (cs_idx < 0) continue;
            const CharacterSlot& c = st.characters[cs_idx];
            const UnitRow& u = tbl.units[static_cast<size_t>(c.unit_id)];

            ent_ids[slot] = CRSIM_V2_ENT_UNIT_OFFSET + c.unit_id;
            if (c.is_tower) {
                ent_card_ids[slot] = ((c.side & 1) == s) ? own_tt_id : opp_tt_id;
            } else if (c.unit_id >= 0 && static_cast<size_t>(c.unit_id) < ct.table_unit_to_v2_card.size()) {
                ent_card_ids[slot] = ct.table_unit_to_v2_card[static_cast<size_t>(c.unit_id)];
            }

            int32_t sx = 0, sy = 0, psx = 0, psy = 0;
            world_units_to_self_units(s, c.x, c.y, sx, sy);
            world_units_to_self_units(s, c.prev_x, c.prev_y, psx, psy);
            float xn = clampf(static_cast<float>(sx) / static_cast<float>(ARENA_W), 0.0f, 1.0f);
            float yn = clampf(static_cast<float>(sy) / static_cast<float>(ARENA_H), 0.0f, 1.0f);

            float hp  = c.has_hit_points ? static_cast<float>(std::max(0, c.hp.hit_points)) : 0.0f;
            float mhp = c.has_hit_points ? static_cast<float>(std::max(1, c.hp.maximum)) : 1.0f;
            float sh  = c.has_hit_points ? static_cast<float>(std::max(0, c.hp.shield)) : 0.0f;

            uint8_t bstat = scan_buff_status(c);
            bool deploying = (c.state == GridEntityState::DEPLOYING
                              || c.state == GridEntityState::WAITING_TO_DEPLOY
                              || c.deploy_countdown > 0);
            bool charging = (c.charged || (c.flags & ef_bits.charging) != 0
                             || c.state == GridEntityState::DASHING || (c.flags & ef_bits.dashing) != 0);
            bool invisible = ((bstat & BUFF_STAT_INVISIBLE) != 0)
                             || ((c.flags & (ef_bits.hidden | ef_bits.untargetable)) != 0);
            bool attacking = (c.state == GridEntityState::ATTACKING || (c.flags & ef_bits.attacking) != 0);

            int32_t tslot = find_slot_by_id(c.reference_id);
            ent_tgt_slot[slot] = tslot;
            bool tgt_tower = false;
            float aim_x = xn, aim_y = yn;
            lookup_target_info(c.reference_id, tslot, tgt_tower, aim_x, aim_y);

            bool king_awake_or_active = false;
            if (u.king) {
                king_awake_or_active = c.alive && (st.tick >= 1) && ((c.flags & ef_bits.inactive) == 0);
            } else {
                king_awake_or_active = c.alive && ((c.flags & ef_bits.inactive) == 0) && !deploying;
            }

            ef[0]  = ((c.side & 1) == s) ? 1.0f : 0.0f;
            ef[1]  = xn;
            ef[2]  = yn;
            ef[3]  = c.is_tower ? 0.0f : clampf(static_cast<float>(sx - psx) / 500.0f, -2.0f, 2.0f);
            ef[4]  = c.is_tower ? 0.0f : clampf(static_cast<float>(sy - psy) / 500.0f, -2.0f, 2.0f);
            ef[5]  = hp / mhp;
            ef[6]  = symlog10(hp);
            ef[7]  = sh / mhp;
            ef[8]  = symlog10(sh);
            ef[9]  = 1.0f; // is_unit
            ef[10] = 0.0f;
            ef[11] = 0.0f;
            // Status flags [12..25]
            ef[12] = c.is_tower ? 1.0f : 0.0f;
            ef[13] = (c.is_tower || c.building) ? 1.0f : 0.0f;
            ef[14] = c.air ? 1.0f : 0.0f;
            ef[15] = (sh > 0.0f || (c.flags & ef_bits.has_shield) != 0) ? 1.0f : 0.0f;
            ef[16] = deploying ? 1.0f : 0.0f;
            ef[17] = charging ? 1.0f : 0.0f;
            ef[18] = ((bstat & BUFF_STAT_FROZEN) != 0) ? 1.0f : 0.0f;
            ef[19] = ((bstat & BUFF_STAT_SLOWED) != 0) ? 1.0f : 0.0f;
            ef[20] = ((bstat & BUFF_STAT_RAGED) != 0) ? 1.0f : 0.0f;
            ef[21] = ((bstat & BUFF_STAT_STUNNED) != 0) ? 1.0f : 0.0f;
            ef[22] = invisible ? 1.0f : 0.0f;
            ef[23] = attacking ? 1.0f : 0.0f;
            ef[24] = tgt_tower ? 1.0f : 0.0f;
            ef[25] = king_awake_or_active ? 1.0f : 0.0f;
            // Combat & aim [26..37]
            ef[26] = clampf(static_cast<float>(std::max(0, c.deploy_countdown)) / 5000.0f, 0.0f, 1.0f);
            ef[27] = (u.hit_speed_ms > 0)
                ? clampf(static_cast<float>(c.targeting.attack_timer_ms) / static_cast<float>(u.hit_speed_ms), 0.0f, 1.0f)
                : 0.0f;
            ef[28] = (c.reference_id != INVALID_ENTITY_ID) ? 1.0f : 0.0f;
            ef[29] = symlog10(static_cast<float>(std::max(0, c.damage)));
            ef[30] = clampf(static_cast<float>(u.range) / 12000.0f, 0.0f, 2.0f);
            ef[31] = clampf(static_cast<float>(u.speed) / 150.0f, 0.0f, 2.0f);
            ef[32] = clampf(static_cast<float>(u.area_damage_radius) / 5000.0f, 0.0f, 2.0f);
            ef[33] = (u.life_time_ms > 0 && c.building) ? (hp / mhp) : 0.0f;
            if (!legacy && slot < 6 && slot % 3 != 2 && phys_ghost && phys_ghost->valid) {
                const int w = self_tower_to_world_idx(s, slot);
                ef[33] = phys_ghost->public_flight[w < 2 ? w : w - 1] / 1000.0f;
            }
            ef[34] = (c.is_tower || u.attacks_air) ? 1.0f : 0.0f;
            ef[35] = u.target_only_buildings ? 1.0f : 0.0f;
            ef[36] = aim_x; // ENTITY_X_INDICES[1] = 36
            ef[37] = aim_y;
            // Extra V2 signals [50..55]
            ef[50] = u.champion ? 1.0f : 0.0f;
            ef[51] = c.is_clone ? 1.0f : 0.0f;
            ef[52] = clampf(static_cast<float>(c.z_total()) / 5000.0f, 0.0f, 2.0f);
            ef[53] = clampf(static_cast<float>(c.attack_count) * 0.1f, 0.0f, 2.0f);
            ef[54] = clampf(static_cast<float>(c.mass) / 20.0f, 0.0f, 1.5f);
            ef[55] = clampf(static_cast<float>(c.buffs.count) * 0.25f, 0.0f, 1.0f);
        } else if (sel.entity_kind[slot] == KIND_PROJECTILE) {
            const EntityRef& er = st.holder.live[sel.live_ref_idx[slot]];
            const ProjectileState& p = st.projectiles[er.slot].state;
            const ProjectileRow& pr = tbl.projectiles[static_cast<size_t>(p.row_index)];

            ent_ids[slot] = CRSIM_V2_ENT_PROJ_OFFSET + p.row_index;
            if (p.row_index >= 0 && static_cast<size_t>(p.row_index) < ct.table_proj_to_v2_card.size()) {
                ent_card_ids[slot] = ct.table_proj_to_v2_card[static_cast<size_t>(p.row_index)];
            }
            ent_tgt_slot[slot] = find_slot_by_id(p.target_id);

            int32_t sx = 0, sy = 0, ax = 0, ay = 0;
            world_units_to_self_units(s, p.x, p.y, sx, sy);
            world_units_to_self_units(s, p.aim_x, p.aim_y, ax, ay);
            float dx = static_cast<float>(ax - sx);
            float dy = static_cast<float>(ay - sy);
            float dist = std::sqrt(dx * dx + dy * dy);
            float vx = (dist > 1.0f) ? (dx / dist) : 0.0f;
            float vy = (dist > 1.0f) ? (dy / dist) : 0.0f;

            ef[0]  = ((p.side & 1) == s) ? 1.0f : 0.0f;
            ef[1]  = clampf(static_cast<float>(sx) / static_cast<float>(ARENA_W), 0.0f, 1.0f);
            ef[2]  = clampf(static_cast<float>(sy) / static_cast<float>(ARENA_H), 0.0f, 1.0f);
            ef[3]  = vx;
            ef[4]  = vy;
            ef[10] = 1.0f; // is_projectile
            ef[25] = 1.0f;
            ef[28] = (p.target_id != INVALID_ENTITY_ID) ? 1.0f : 0.0f;
            ef[29] = symlog10(static_cast<float>(std::max(0, pr.damage)));
            ef[31] = clampf(static_cast<float>(pr.speed) / 1200.0f, 0.0f, 2.0f);
            ef[32] = clampf(static_cast<float>(std::max(pr.radius, pr.projectile_radius)) / 5000.0f, 0.0f, 2.0f);
            ef[34] = pr.aoe_to_air ? 1.0f : 0.0f;
            ef[36] = clampf(static_cast<float>(ax) / static_cast<float>(ARENA_W), 0.0f, 1.0f); // aim_x_norm
            ef[37] = clampf(static_cast<float>(ay) / static_cast<float>(ARENA_H), 0.0f, 1.0f);
            ef[52] = clampf(static_cast<float>(p.z) / 5000.0f, 0.0f, 2.0f);
        } else if (sel.entity_kind[slot] == KIND_AREA_EFFECT) {
            const EntityRef& er = st.holder.live[sel.live_ref_idx[slot]];
            const AreaEffectState& a = st.areas[er.slot].state;
            const AreaEffectRow& ar = tbl.area_effects[static_cast<size_t>(a.row_index)];

            ent_ids[slot] = CRSIM_V2_ENT_AOE_OFFSET + a.row_index;
            if (a.row_index >= 0 && static_cast<size_t>(a.row_index) < ct.table_aoe_to_v2_card.size()) {
                ent_card_ids[slot] = ct.table_aoe_to_v2_card[static_cast<size_t>(a.row_index)];
            }

            int32_t sx = 0, sy = 0;
            world_units_to_self_units(s, a.x, a.y, sx, sy);
            float xn = clampf(static_cast<float>(sx) / static_cast<float>(ARENA_W), 0.0f, 1.0f);
            float yn = clampf(static_cast<float>(sy) / static_cast<float>(ARENA_H), 0.0f, 1.0f);
            int32_t life = std::max(1, a.lifetime(ar));

            ef[0]  = ((a.side & 1) == s) ? 1.0f : 0.0f;
            ef[1]  = xn;
            ef[2]  = yn;
            ef[11] = 1.0f; // is_area_effect
            ef[25] = 1.0f; // active
            ef[29] = symlog10(static_cast<float>(std::max(0, ar.damage)));
            ef[32] = clampf(static_cast<float>(a.radius_now(ar)) / 5000.0f, 0.0f, 2.0f);
            ef[33] = clampf(static_cast<float>(std::max(0, a.countdown)) / static_cast<float>(life), 0.0f, 1.0f);
            ef[34] = ar.hits_air ? 1.0f : 0.0f;
            ef[36] = xn;
            ef[37] = yn;
        }

        // Write PhysGhost entity projections [38..49]
        if (phys_ghost != nullptr && phys_ghost->valid) {
            const float* p20  = pg_sum.ent_proj_20 + slot * 5;
            const float* p60  = pg_sum.ent_proj_60 + slot * 5;
            const float* p120 = pg_sum.ent_proj_120 + slot * 2;
            ef[38] = p20[0]; ef[39] = p20[1]; ef[40] = p20[2]; ef[41] = p20[3]; ef[42] = p20[4];
            ef[43] = p60[0]; ef[44] = p60[1]; ef[45] = p60[2]; ef[46] = p60[3]; ef[47] = p60[4];
            ef[48] = p120[0]; ef[49] = p120[1];
        } else {
            ef[38] = ef[1]; ef[39] = ef[2]; ef[40] = ef[5]; ef[41] = 1.0f; ef[42] = ef[24];
            ef[43] = ef[1]; ef[44] = ef[2]; ef[45] = ef[5]; ef[46] = 1.0f; ef[47] = ef[24];
            ef[48] = 1.0f;  ef[49] = ef[5];
        }
    }

    // ------------------------------------------------------------------------
    // 8. Global token (D_GLOBAL = 64, GLOBAL_SWAP_PAIRS exact match!)
    // ------------------------------------------------------------------------
    float* gf = buf.global_feats + e_idx * CRSIM_V2_D_GLOBAL;
    std::memset(gf, 0, sizeof(float) * CRSIM_V2_D_GLOBAL);

    const float fbar = static_cast<float>(std::max(1000, st.match.timeline.full_bar_ms));
    const float rate_mult = 28000.0f / fbar;
    const float est_opp_f = static_cast<float>(ct_trk.est_opp_elixir_units) / static_cast<float>(ELIXIR_SCALE);
    const float blind_slack = (st.tick >= st.match.start_cooldown_ticks) ? clampf(0.357f * rate_mult, 0.0f, 1.5f) : 0.0f;
    const float opp_lo_f = legacy
        ? clampf(est_opp_f - ct_trk.uncertainty - blind_slack, 0.0f, static_cast<float>(st.match.max_mana))
        : float(std::max(0, ct_trk.est_opp_elixir_units - env.causal[s].hidden_allowance)) / ELIXIR_SCALE;
    const float opp_hi_f = legacy
        ? clampf(est_opp_f + ct_trk.uncertainty, est_opp_f, static_cast<float>(st.match.max_mana))
        : float(env.causal[s].upper) / ELIXIR_SCALE;

    const int32_t own_crowns = (s == 0) ? tw.b_crowns : tw.r_crowns;
    const int32_t opp_crowns = (s == 0) ? tw.r_crowns : tw.b_crowns;
    const bool own_k_awake = (s == 0) ? tw.b_k_awake : tw.r_k_awake;
    const bool opp_k_awake = (s == 0) ? tw.r_k_awake : tw.b_k_awake;

    float tw_hp_self[6], tw_max_self[6];
    if (s == 0) {
        tw_hp_self[0] = tw.b_pl_hp; tw_hp_self[1] = tw.b_pr_hp; tw_hp_self[2] = tw.b_k_hp;
        tw_hp_self[3] = tw.r_pl_hp; tw_hp_self[4] = tw.r_pr_hp; tw_hp_self[5] = tw.r_k_hp;
        tw_max_self[0] = tw.b_pl_max; tw_max_self[1] = tw.b_pr_max; tw_max_self[2] = tw.b_k_max;
        tw_max_self[3] = tw.r_pl_max; tw_max_self[4] = tw.r_pr_max; tw_max_self[5] = tw.r_k_max;
    } else {
        tw_hp_self[0] = tw.r_pr_hp; tw_hp_self[1] = tw.r_pl_hp; tw_hp_self[2] = tw.r_k_hp;
        tw_hp_self[3] = tw.b_pr_hp; tw_hp_self[4] = tw.b_pl_hp; tw_hp_self[5] = tw.b_k_hp;
        tw_max_self[0] = tw.r_pr_max; tw_max_self[1] = tw.r_pl_max; tw_max_self[2] = tw.r_k_max;
        tw_max_self[3] = tw.b_pr_max; tw_max_self[4] = tw.b_pl_max; tw_max_self[5] = tw.b_k_max;
    }

    gf[0]  = clampf(static_cast<float>(st.match.timeline.section_left_ms()) / 180000.0f, 0.0f, 1.0f);
    gf[1]  = clampf(rate_mult / 3.0f, 0.0f, 1.5f);
    gf[2]  = st.match.timeline.overtime() ? 1.0f : 0.0f;
    gf[3]  = (st.match.tiebreak_ms > 0) ? 1.0f : 0.0f;
    gf[4]  = clampf(own_elx_f * 0.1f, 0.0f, 1.0f);
    gf[5]  = clampf(free_elx_f * 0.1f, 0.0f, 1.0f);
    gf[6]  = clampf(static_cast<float>(prom_whole) * 0.1f, 0.0f, 1.0f);
    gf[7]  = clampf(opp_lo_f * 0.1f, 0.0f, 1.0f);
    gf[8]  = clampf(est_opp_f * 0.1f, 0.0f, 1.0f);
    gf[9]  = clampf(opp_hi_f * 0.1f, 0.0f, 1.0f);
    gf[10] = clampf((opp_hi_f - opp_lo_f) * 0.1f, 0.0f, 1.0f);
    gf[11] = clampf((own_elx_f - est_opp_f) * 0.1f, -1.0f, 1.0f);
    gf[12] = static_cast<float>(own_crowns) / 3.0f;
    gf[13] = static_cast<float>(opp_crowns) / 3.0f;
    gf[14] = own_k_awake ? 1.0f : 0.0f;
    gf[15] = opp_k_awake ? 1.0f : 0.0f;
    // Current tower rel HP [16..21] & abs HP [22..27]
    for (int32_t ti = 0; ti < 6; ++ti) {
        gf[16 + ti] = tw_hp_self[ti] / std::max(1.0f, tw_max_self[ti]);
        gf[22 + ti] = tw_hp_self[ti] / 5000.0f;
    }
    // PhysGhost tower dmg [28..45], hit ETA [46..49], inflight spell dmg [50..53]
    if (phys_ghost != nullptr && phys_ghost->valid) {
        for (int32_t ti = 0; ti < 6; ++ti) {
            gf[28 + ti] = pg_sum.tower_dmg_20[ti] / 2000.0f;
            gf[34 + ti] = pg_sum.tower_dmg_60[ti] / 2000.0f;
            gf[40 + ti] = pg_sum.tower_dmg_120[ti] / 2000.0f;
        }
        gf[46] = pg_sum.own_tower_hit_eta[0];
        gf[47] = pg_sum.own_tower_hit_eta[1];
        gf[48] = pg_sum.opp_tower_hit_eta[0];
        gf[49] = pg_sum.opp_tower_hit_eta[1];
        gf[50] = pg_sum.inflight_spell_own_dmg[0] / 1000.0f;
        gf[51] = pg_sum.inflight_spell_own_dmg[1] / 1000.0f;
        gf[52] = pg_sum.inflight_spell_opp_dmg[0] / 1000.0f;
        gf[53] = pg_sum.inflight_spell_opp_dmg[1] / 1000.0f;
    }
    gf[54] = clampf(static_cast<float>(st.tick) / 6000.0f, 0.0f, 1.5f);
    // R01 zero-leakage: strictly own-seat modern flag (never OR with opponent's private DeckSpec!)
    const CrSimV2DeckSpec& own_active_deck = (s == 0) ? env.active_blue_deck : env.active_red_deck;
    gf[55] = (own_active_deck.is_modern != 0) ? 1.0f : 0.0f;
    gf[56] = env.has_played[s] ? 1.0f : 0.0f;
    // F04 zero-leakage: strictly causal public observation (only after opponent's first play publicly lands/appears)
    gf[57] = (ct_trk.last_opp_deploy_counter > 0 || ct_trk.opp_recent_count > 0) ? 1.0f : 0.0f;
    gf[58] = clampf(static_cast<float>(own_collectors) * 0.25f, 0.0f, 1.0f);
    gf[59] = clampf(static_cast<float>(opp_collectors) * 0.25f, 0.0f, 1.0f);
    gf[60] = clampf(static_cast<float>(own_troop_cnt) / 20.0f, 0.0f, 2.0f);
    gf[61] = clampf(static_cast<float>(opp_troop_cnt) / 20.0f, 0.0f, 2.0f);
    gf[62] = clampf(own_total_hp / 10000.0f, 0.0f, 3.0f);
    gf[63] = clampf(opp_total_hp / 10000.0f, 0.0f, 3.0f);

    // ------------------------------------------------------------------------
    // 9. Privileged God-View Observations (Training Critic & Aux ONLY; safe when NULL!)
    // ------------------------------------------------------------------------
    if (!buf.priv_global && !buf.opp_hand_ids && !buf.opp_queue_ids && !buf.opp_pending_ids
        && !buf.opp_deck_ids && !buf.opp_cycle_in_hand_true) return;
    const float opp_elx_f = static_cast<float>(opp_ms.elixir) / static_cast<float>(ELIXIR_SCALE);
    const int32_t opp_prom = eng.promised_elixir(st, opp);
    int32_t opp_prom_sure = 0, opp_prom_drop = 0;
    st.cmd_trackers[opp].promised_split(opp, st.tick, opp_prom_sure, opp_prom_drop);
    const float opp_free_f = static_cast<float>(eng.free_elixir_units(st, opp)) / static_cast<float>(ELIXIR_SCALE);

    if (buf.priv_global) {
        float* pg = buf.priv_global + e_idx * CRSIM_V2_D_PRIV_GLOBAL;
        std::memset(pg, 0, sizeof(float) * CRSIM_V2_D_PRIV_GLOBAL);
        pg[0] = clampf(opp_elx_f * 0.1f, 0.0f, 1.0f);
        pg[1] = clampf((own_elx_f - opp_elx_f) * 0.1f, -1.0f, 1.0f);
        pg[2] = clampf(opp_free_f * 0.1f, 0.0f, 1.0f);
        pg[3] = clampf(static_cast<float>(opp_prom) * 0.1f, 0.0f, 1.0f);
        pg[4] = clampf((est_opp_f - opp_elx_f) * 0.1f, -1.0f, 1.0f);
        pg[5] = clampf(static_cast<float>(opp_ms.hand.cooldown_ms) * 0.001f, 0.0f, 2.0f);
        pg[6] = clampf(static_cast<float>(own_ms.spent - opp_ms.spent) / static_cast<float>(100 * ELIXIR_SCALE), -2.0f, 2.0f);
        pg[7] = clampf(static_cast<float>(own_ms.wasted - opp_ms.wasted) / static_cast<float>(10 * ELIXIR_SCALE), -2.0f, 2.0f);

        // GodGhost t+20/60 tower dmg delta vs public PhysGhost [8..19]
        if (god_ghost != nullptr && god_ghost->ran && phys_ghost != nullptr && phys_ghost->valid) {
            for (int32_t si = 0; si < 6; ++si) {
                int32_t wi = self_tower_to_world_idx(s, si);
                pg[8 + si]  = (god_ghost->tower_dmg_20[wi] - pg_sum.tower_dmg_20[si]) / 2000.0f;
                pg[14 + si] = (god_ghost->tower_dmg_60[wi] - pg_sum.tower_dmg_60[si]) / 2000.0f;
            }
        }

        // Earliest unexecuted opp in-flight command summary [20..23] (PRIV_GLOBAL_INFLIGHT_X_IDX = 22)
        int32_t ids[4], forms[4];
        float pending[4 * CRSIM_V2_D_PENDING];
        uint8_t present[4];
        fill_pending(opp, ids, forms, pending, present);
        if (present[0]) {
            pg[20] = 1.0f;
            pg[21] = pending[4];
            pg[22] = pending[1];
            pg[23] = pending[2];
        }
    }

    if (buf.opp_hand_ids && buf.opp_hand_forms && buf.opp_hand_feats && buf.opp_hand_mask) {
        int32_t* oph_ids   = buf.opp_hand_ids + e_idx * CRSIM_V2_N_OPP_HAND;
        int32_t* oph_forms = buf.opp_hand_forms + e_idx * CRSIM_V2_N_OPP_HAND;
        float*   oph_feats = buf.opp_hand_feats + e_idx * CRSIM_V2_N_OPP_HAND * CRSIM_V2_D_HAND;
        uint8_t* oph_mask  = buf.opp_hand_mask + e_idx * CRSIM_V2_N_OPP_HAND;
        std::memset(oph_ids, 0, sizeof(int32_t) * CRSIM_V2_N_OPP_HAND);
        std::memset(oph_forms, 0, sizeof(int32_t) * CRSIM_V2_N_OPP_HAND);
        std::memset(oph_feats, 0, sizeof(float) * CRSIM_V2_N_OPP_HAND * CRSIM_V2_D_HAND);
        std::memset(oph_mask, 0, CRSIM_V2_N_OPP_HAND);

        for (int32_t hi = 0; hi < CRSIM_V2_N_OPP_HAND; ++hi) {
            const int32_t didx = opp_ms.hand.slots[hi];
            if (didx < 0 || didx >= opp_ms.deck_size) continue;
            ResolvedSlot rs = resolve_deck_slot(opp, didx, opp_card_lvl, opp_prom_sure);
            const bool is_pend = st.cmd_trackers[opp].is_pending(opp, didx, st.tick);
            const bool aff = (!rs.is_mirrored || rs.mirror_has_target)
                && PlayerCommandTracker::covers(opp_ms.whole_elixir(), rs.effective_cost, opp_prom_sure);
            bool is_even = (rs.search_tcid != INVALID_ROW_INDEX) && is_even_footprint_building(eng.deploy_card(rs.search_tcid));
            bool deploy_any = (rs.search_tcid != INVALID_ROW_INDEX) && eng.deploy_card(rs.search_tcid).can_deploy_on_enemy_side;
            bool is_champ = (rs.v2_id > 0 && rs.v2_id < CRSIM_V2_V_CARD && ct.v2_card_is_champion[static_cast<size_t>(rs.v2_id)] != 0);

            oph_ids[hi] = rs.v2_id;
            oph_forms[hi] = rs.form;
            oph_mask[hi] = 1u;
            float* hf = oph_feats + static_cast<size_t>(hi) * CRSIM_V2_D_HAND;
            hf[0]  = static_cast<float>(rs.effective_cost) * 0.1f;
            hf[1]  = aff ? 1.0f : 0.0f;
            hf[2]  = is_pend ? 1.0f : 0.0f;
            hf[4]  = clampf(static_cast<float>(rs.effective_cost) - opp_free_f, 0.0f, 10.0f) * 0.1f;
            hf[5]  = is_even ? 1.0f : 0.0f;
            hf[6]  = deploy_any ? 1.0f : 0.0f;
            hf[7]  = 1.0f;
            hf[8]  = rs.is_evo_slot ? 1.0f : 0.0f;
            hf[9]  = rs.is_evo_ready ? 1.0f : 0.0f;
            hf[10] = (rs.evo_cycles > 0) ? clampf(static_cast<float>(rs.evo_count) / static_cast<float>(rs.evo_cycles), 0.0f, 1.0f) : 0.0f;
            hf[11] = (rs.evo_cycles > 0) ? clampf(static_cast<float>(std::max(0, rs.evo_cycles - rs.evo_count)) * 0.5f, 0.0f, 1.0f) : 0.0f;
            hf[12] = rs.is_hero_slot ? 1.0f : 0.0f;
            hf[13] = (rs.is_mirrored && rs.mirror_has_target) ? 1.0f : 0.0f;
            hf[14] = (rs.is_mirrored && rs.mirror_has_target) ? 1.10f : 1.0f;
            hf[15] = rs.is_merge_maiden ? 1.0f : 0.0f;
            hf[16] = rs.merge_maiden_high ? 1.0f : 0.0f;
            hf[17] = rs.is_merge_maiden ? clampf((opp_free_f - 6.0f) * 0.1f, -1.0f, 1.0f) : 0.0f;
            hf[18] = is_champ ? 1.0f : 0.0f;
            int32_t mask_cid = INVALID_ROW_INDEX;
            const auto pg = eng.try_card(st, opp, hi, opp_card_lvl, &mask_cid);
            if (mask_cid == INVALID_ROW_INDEX) mask_cid = rs.search_tcid;
            int32_t legal_cnt = 0;
            if (mask_cid != INVALID_ROW_INDEX) {
                env.mask_cache.get_or_compute(eng, opp, didx, mask_cid, topo_hash, masks, mask_n, legal_cnt);
            }
            hf[3] = float(legal_cnt) / CRSIM_V2_N_TILES;
            hf[19] = (match_active && pg.given() && legal_cnt > 0) ? 1.0f : 0.0f;
        }
    }

    if (buf.opp_queue_ids && buf.opp_queue_forms && buf.opp_queue_feats && buf.opp_queue_mask) {
        int32_t* opq_ids   = buf.opp_queue_ids + e_idx * CRSIM_V2_N_OPP_QUEUE;
        int32_t* opq_forms = buf.opp_queue_forms + e_idx * CRSIM_V2_N_OPP_QUEUE;
        float*   opq_feats = buf.opp_queue_feats + e_idx * CRSIM_V2_N_OPP_QUEUE * CRSIM_V2_D_QUEUE;
        uint8_t* opq_mask  = buf.opp_queue_mask + e_idx * CRSIM_V2_N_OPP_QUEUE;
        std::memset(opq_ids, 0, sizeof(int32_t) * CRSIM_V2_N_OPP_QUEUE);
        std::memset(opq_forms, 0, sizeof(int32_t) * CRSIM_V2_N_OPP_QUEUE);
        std::memset(opq_feats, 0, sizeof(float) * CRSIM_V2_N_OPP_QUEUE * CRSIM_V2_D_QUEUE);
        std::memset(opq_mask, 0, CRSIM_V2_N_OPP_QUEUE);

        for (int32_t qi = 0; qi < CRSIM_V2_N_OPP_QUEUE && qi < opp_ms.hand.queue_size; ++qi) {
            const int32_t didx = opp_ms.hand.queue[qi];
            if (didx < 0 || didx >= opp_ms.deck_size) continue;
            ResolvedSlot rs = resolve_deck_slot(opp, didx, opp_card_lvl, opp_prom_sure);
            opq_ids[qi] = rs.v2_id;
            opq_forms[qi] = rs.form;
            opq_mask[qi] = 1u;
            bool is_even = (rs.search_tcid != INVALID_ROW_INDEX) && is_even_footprint_building(eng.deploy_card(rs.search_tcid));
            bool deploy_any = (rs.search_tcid != INVALID_ROW_INDEX) && eng.deploy_card(rs.search_tcid).can_deploy_on_enemy_side;
            bool is_champ = (rs.v2_id > 0 && rs.v2_id < CRSIM_V2_V_CARD && ct.v2_card_is_champion[static_cast<size_t>(rs.v2_id)] != 0);

            float* qf = opq_feats + static_cast<size_t>(qi) * CRSIM_V2_D_QUEUE;
            qf[0]  = static_cast<float>(qi) / 3.0f;
            qf[1]  = static_cast<float>(rs.effective_cost) * 0.1f;
            qf[2]  = (qi == 0) ? 1.0f : 0.0f;
            qf[3]  = (qi == 0) ? clampf(static_cast<float>(opp_ms.hand.cooldown_ms) * 0.001f, 0.0f, 2.0f) : 0.0f;
            qf[4]  = is_even ? 1.0f : 0.0f;
            qf[5]  = 1.0f;
            qf[6]  = rs.is_evo_slot ? 1.0f : 0.0f;
            qf[7]  = rs.is_evo_ready ? 1.0f : 0.0f;
            qf[8]  = (rs.evo_cycles > 0) ? clampf(static_cast<float>(rs.evo_count) / static_cast<float>(rs.evo_cycles), 0.0f, 1.0f) : 0.0f;
            qf[9]  = rs.is_hero_slot ? 1.0f : 0.0f;
            qf[10] = is_champ ? 1.0f : 0.0f;
            qf[11] = deploy_any ? 1.0f : 0.0f;
        }
    }

    if (buf.opp_pending_ids && buf.opp_pending_forms && buf.opp_pending_feats && buf.opp_pending_mask) {
        fill_pending(
            opp,
            buf.opp_pending_ids + e_idx * CRSIM_V2_N_OPP_PENDING,
            buf.opp_pending_forms + e_idx * CRSIM_V2_N_OPP_PENDING,
            buf.opp_pending_feats + e_idx * CRSIM_V2_N_OPP_PENDING * CRSIM_V2_D_PENDING,
            buf.opp_pending_mask + e_idx * CRSIM_V2_N_OPP_PENDING);
    }

    if (buf.opp_deck_ids) {
        int32_t* od = buf.opp_deck_ids + e_idx * MAX_DECK_SIZE;
        const CrSimV2DeckSpec& opp_deck = (opp == 0) ? env.active_blue_deck : env.active_red_deck;
        for (int32_t k = 0; k < MAX_DECK_SIZE; ++k) {
            od[k] = opp_deck.card_ids[k];
        }
    }

    if (buf.opp_cycle_in_hand_true) {
        uint8_t* inh = buf.opp_cycle_in_hand_true + e_idx * CRSIM_V2_N_OPP_CYCLE;
        std::memset(inh, 0, CRSIM_V2_N_OPP_CYCLE);
        int32_t opp_hand_bases[4] = {0, 0, 0, 0};
        for (int32_t hi = 0; hi < CRSIM_V2_N_HAND; ++hi) {
            int32_t didx = opp_ms.hand.slots[hi];
            if (didx >= 0 && didx < opp_ms.deck_size) {
                opp_hand_bases[hi] = ct.map_table_card(opp_ms.deck[didx].card_id);
            }
        }
        for (int32_t k = 0; k < ct_trk.opp_cycle_count && k < CRSIM_V2_N_OPP_CYCLE; ++k) {
            if (!ct_trk.opp_cycle[k].valid) continue;
            int32_t b = ct_trk.opp_cycle[k].base_v2_id;
            for (int32_t hi = 0; hi < CRSIM_V2_N_HAND; ++hi) {
                if (opp_hand_bases[hi] == b && b > 0) {
                    inh[k] = 1u;
                    break;
                }
            }
        }
    }
}

void write_tower_meta_slice_v2(
    const TowerReadout& tw,
    const float king_early_lost[2],
    int32_t env_idx,
    float* hp_buf,
    float* crowns_buf,
    uint8_t* awake_buf,
    float* early_buf) noexcept {
    const size_t e = static_cast<size_t>(env_idx);
    if (hp_buf) {
        float* dst = hp_buf + e * 6;
        dst[0] = tw.b_pl_hp; dst[1] = tw.b_pr_hp; dst[2] = tw.b_k_hp;
        dst[3] = tw.r_pl_hp; dst[4] = tw.r_pr_hp; dst[5] = tw.r_k_hp;
    }
    if (crowns_buf) {
        crowns_buf[e * 2 + 0] = static_cast<float>(tw.b_crowns);
        crowns_buf[e * 2 + 1] = static_cast<float>(tw.r_crowns);
    }
    if (awake_buf) {
        awake_buf[e * 2 + 0] = tw.b_k_awake ? 1u : 0u;
        awake_buf[e * 2 + 1] = tw.r_k_awake ? 1u : 0u;
    }
    if (early_buf) {
        early_buf[e * 2 + 0] = king_early_lost[0];
        early_buf[e * 2 + 1] = king_early_lost[1];
    }
}

#include "capi_v4_worker.hpp"

} // namespace

// ============================================================================
// Multi-Threaded Zero-Copy Batched VecEnv V2 (up to 128 threads)
// ============================================================================
struct CrSimV2Battle {
    const CrSimV2Tables* tables = nullptr;
    std::unique_ptr<BattleEngine> engine;
    std::unique_ptr<BattleState> ghost_scratch[2];
    std::unique_ptr<WorldGhostSnapshot[]> trace;
    mutable std::mutex api_mutex;
    mutable EnvInstanceV2 row{}; // deployment mask cache is mutable on read
    // V2 continues the engine's post-decision exit timer. V4 retains the
    // exact first terminal row, the one VecEnv uses for pre-reset metadata.
    std::unique_ptr<EnvInstanceV2> terminal;
    bool have_terminal = false;
    BattleState& state = row.state;
    CrSimV2DeckSpec& blue_deck = row.active_blue_deck;
    CrSimV2DeckSpec& red_deck = row.active_red_deck;
    bool has_decks = false;
};

// Opt-in private extension of the existing sized creation request. Neither the
// public base nor version 1 changes. Old libraries reject version 2.
struct VecOpeningConfig {
    CrSimV2VecEnvConfigExt ext;
    int32_t opening_ticks;
};

struct CrSimV2VecEnv {
    enum class JobKind : int32_t {
        NONE = 0,
        RESET = 1,
        STEP = 2,
        LEGACY = 3,
        PACK_V4 = 4,
        STEP_V4 = 5,
    };

    const CrSimV2Tables* tables = nullptr;
    CrSimV2VecEnvConfig cfg{};
    int32_t command_delay_ticks = COMMAND_DELAY_TICKS;
    int ghost_horizon = CRSIM_V2_GHOST_T3;
    int idle_mode = 0;
    ~CrSimV2VecEnv() { shutdown(); }
    int32_t num_envs = 0;
    int32_t num_threads = 1;
    int32_t decision_ticks = 5;
    int32_t opening_ticks = 0;
    std::atomic<bool> opening_failed{false};
    uint64_t base_seed = 0;
    bool legacy_teacher = false;

    std::vector<EnvInstanceV2> envs;
    std::vector<uint8_t> clone_seen;
    // Separate from the worker parking mutex: workers need mtx during dispatch.
    mutable std::mutex api_mutex;
    std::vector<WorkerWorkspaceV2> workspaces;
    std::vector<std::thread> workers;

    // Hybrid spin-then-park + atomic dynamic work-stealing thread pool
    std::mutex mtx;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    alignas(64) std::atomic<bool> stop{false};
    alignas(64) std::atomic<uint64_t> job_gen{0};
    alignas(64) std::atomic<int32_t> next_env{0};
    alignas(64) std::atomic<int32_t> workers_remaining{0};
    alignas(64) std::atomic<int32_t> parked_workers{0};
    alignas(64) std::atomic<bool> main_parked{false};

    static inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
        __builtin_ia32_pause();
#endif
    }

    JobKind current_job = JobKind::NONE;
    const uint8_t* job_reset_mask = nullptr;
    bool job_reset_reseed = false;
    const int32_t* job_blue_slot = nullptr;
    const int32_t* job_blue_tile = nullptr;
    const int32_t* job_red_slot = nullptr;
    const int32_t* job_red_tile = nullptr;
    const CrSimV2SideObsBuffers* job_blue_obs = nullptr;
    const CrSimV2SideObsBuffers* job_red_obs = nullptr;
    const CrSimV2StepMetaBuffers* job_meta = nullptr;
    const CrSimV4Out* job_v4 = nullptr;
    std::vector<RowStatsV4> stats_v4;

    void sample_fallback_deck(uint64_t& rng, CrSimV2DeckSpec& out) const noexcept {
        out = CrSimV2DeckSpec{};
        out.card_level = 11;
        out.king_level = 11;
        out.tower_troop_idx = 0;
        out.is_modern = 0;
        uint8_t used[CRSIM_V2_N_BASE_CARDS + 1] = {};
        int32_t k = 0;
        while (k < MAX_DECK_SIZE) {
            // Sample from standard 113 cards [1..113] as safe default
            int32_t cid = 1 + static_cast<int32_t>(splitmix64_next(rng) % 113ULL);
            if (used[cid]) continue;
            used[cid] = 1u;
            out.card_ids[k++] = cid;
        }
    }

    // The forced opening and live steps advance identical physical and causal
    // clocks. No observation, action or decision counter is synthesized on reset.
    bool advance_tick(BattleEngine& eng, EnvInstanceV2& env) {
        BattleState& st = env.state;
        const int32_t prev_fbar = st.match.timeline.full_bar_ms;
        const bool active_regen = !st.match.ended && st.match.tiebreak_ms == 0;
        PublicEventsV4 events(*tables, env.causal, env.history, st, eng);
        if (!safe_engine_step(eng, st, "vecenv_step", &events)) return false;
        events.finish(st);
        if (legacy_teacher) {
            for (int s = 0; s < 2; ++s) {
                env.legacy[s].update_after_tick(*tables, eng, st, s, prev_fbar, active_regen);
            }
        }
        return true;
    }

    void reset_single_env(WorkerWorkspaceV2& ws, int32_t ei, bool reseed, EnvInstanceV2* trial = nullptr) {
        BattleEngine& eng = *ws.engine;
        EnvInstanceV2& env = trial ? *trial : envs[static_cast<size_t>(ei)];
        if (reseed) {
            env.rng_state = base_seed ^ (static_cast<uint64_t>(ei + 1) * 0x9e3779b97f4a7c15ULL);
            env.episode_count = 0;
        }
        ++env.episode_count;
        env.step_count = 0;
        env.has_played[0] = false;
        env.has_played[1] = false;
        env.first_move_tick[0] = -1;
        env.first_move_tick[1] = -1;
        env.full_elixir_steps[0] = 0;
        env.full_elixir_steps[1] = 0;
        env.king_early_lost[0] = 0.0f;
        env.king_early_lost[1] = 0.0f;
        env.mask_cache.clear();

        if (env.has_override_decks) {
            env.active_blue_deck = env.override_blue_deck;
            env.active_red_deck = env.override_red_deck;
        } else if (env.deck_pool) {
            const auto& deck_pool = *env.deck_pool;
            uint64_t r0 = splitmix64_next(env.rng_state);
            uint64_t r1 = splitmix64_next(env.rng_state);
            env.active_blue_deck = deck_pool[static_cast<size_t>(r0 % deck_pool.size())];
            env.active_red_deck  = deck_pool[static_cast<size_t>(r1 % deck_pool.size())];
        } else {
            sample_fallback_deck(env.rng_state, env.active_blue_deck);
            sample_fallback_deck(env.rng_state, env.active_red_deck);
        }

        int32_t b_tids[MAX_DECK_SIZE] = {}, r_tids[MAX_DECK_SIZE] = {};
        int32_t b_flags[MAX_DECK_SIZE] = {}, r_flags[MAX_DECK_SIZE] = {};
        int32_t b_sg = -1, r_sg = -1, b_klvl = 11, r_klvl = 11;

        prepare_deck_for_engine(
            *tables, eng, env.active_blue_deck,
            b_tids, b_flags, b_sg, env.blue_tower_troop_idx, b_klvl, env.blue_card_level, env.blue_deck_avg);
        prepare_deck_for_engine(
            *tables, eng, env.active_red_deck,
            r_tids, r_flags, r_sg, env.red_tower_troop_idx, r_klvl, env.red_card_level, env.red_deck_avg);
        env.is_modern_match = (env.active_blue_deck.is_modern != 0) || (env.active_red_deck.is_modern != 0);

        int32_t match_seed = 0;
        int32_t blue_pw = 0;
        int32_t red_pw = 0;
        if (env.has_override_seed) {
            uint64_t sr = env.override_pair_seed ^ 0xD1B54A32D192ED03ULL;
            match_seed = static_cast<int32_t>(splitmix64_next(sr) & 0x7FFFFFFFULL);
            int32_t pw_a = static_cast<int32_t>(splitmix64_next(sr) & 0x7FFFFFFFULL);
            int32_t pw_b = static_cast<int32_t>(splitmix64_next(sr) & 0x7FFFFFFFULL);
            if (env.override_swap_player_words) {
                // Compensate for sequential side 0/1 shuffle draws so Deck A & Deck B keep bit-exact starting hands!
                BattleRandom probe_rng(match_seed);
                int32_t d0 = probe_rng.next(MATCH_SHUFFLE_BOUND);
                int32_t d1 = probe_rng.next(MATCH_SHUFFLE_BOUND);
                blue_pw = wrap_sub(wrap_add(d1, pw_b), d0);
                red_pw  = wrap_sub(wrap_add(d0, pw_a), d1);
            } else {
                blue_pw = pw_a;
                red_pw = pw_b;
            }
            env.has_override_seed = false;
        } else {
            match_seed = static_cast<int32_t>(splitmix64_next(env.rng_state) & 0x7FFFFFFFULL);
            blue_pw = static_cast<int32_t>(splitmix64_next(env.rng_state) & 0x7FFFFFFFULL);
            red_pw = static_cast<int32_t>(splitmix64_next(env.rng_state) & 0x7FFFFFFFULL);
        }

        eng.init_standard_1v1(
            env.state, match_seed, blue_pw, red_pw,
            b_sg, b_klvl, b_klvl,
            r_sg, r_klvl, r_klvl,
            b_tids, b_flags, MAX_DECK_SIZE,
            r_tids, r_flags, MAX_DECK_SIZE);

        env.state.command_delay_ticks = command_delay_ticks;
        env.history.reset(eng, env.state);
        int32_t start_elx = env.state.match.timeline.row.starting_elixir;
        for (int s = 0; s < 2; ++s) {
            env.causal[s].init(start_elx, env.state.match.max_mana);
            if (legacy_teacher) env.legacy[s].reset(start_elx);
        }
        for (int32_t tick = 0; tick < opening_ticks; ++tick) {
            if (env.state.tick >= env.state.match.start_cooldown_ticks || !advance_tick(eng, env)
                || env.state.tick != tick + 1 || env.state.match.ended) {
                if (trial) throw std::runtime_error("Invalid forced opening");
                opening_failed.store(true, std::memory_order_relaxed);
                return;
            }
        }
    }

    void export_env_obs(WorkerWorkspaceV2& ws, int32_t ei) noexcept {
        BattleEngine& eng = *ws.engine;
        BattleState& scratch0 = *ws.ghost_scratch[0];
        BattleState& scratch1 = *ws.ghost_scratch[1];
        EnvInstanceV2& env = envs[static_cast<size_t>(ei)];
        const BattleState& st = env.state;

        TowerReadout tw{};
        read_detailed_towers(eng, st, tw);
        MaskEntity masks[MAX_ENTITIES];
        const int32_t mask_n = eng.collect_mask_entities_readonly(st, masks, MAX_ENTITIES);
        const uint64_t topo_hash = compute_deploy_topo_hash(masks, mask_n);

        SelectedArenaEntities sel_blue{}, sel_red{};
        if (job_blue_obs) select_arena_entities_for_side(st, tables->tables, tw, 0, sel_blue);
        if (job_red_obs)  select_arena_entities_for_side(st, tables->tables, tw, 1, sel_red);

        const bool blue_has_pend = has_unexecuted_cmd_for_side(st, 0);
        const bool red_has_pend  = has_unexecuted_cmd_for_side(st, 1);

        const bool legacy = current_job == JobKind::LEGACY;
        // No +30 baseline is consulted unless a ready champion is being
        // observed. Especially important at H=20 (avoid ten extra ticks).
        auto needs_ability = [&](int side) {
            if (!cfg.enable_ability_ghost || !cfg.enable_phys_ghost) return false;
            for (int k = 0; k < CRSIM_V2_N_ABILITY; ++k) {
                if (!st.champion_slots[side][k].active) continue;
                const int id = eng.champion_unit_id(st, side, k);
                if (id != INVALID_ENTITY_ID && eng.try_ability(st, side, id).given()) return true;
            }
            return false;
        };
        const bool blue_ability = job_blue_obs && needs_ability(0);
        const bool red_ability = job_red_obs && needs_ability(1);
        WorldPhysGhostRollout wg_blue, wg_red;
        const WorldPhysGhostRollout* pg_blue_ptr = nullptr;
        const WorldPhysGhostRollout* pg_red_ptr  = nullptr;

        if (cfg.enable_phys_ghost != 0 && (job_blue_obs != nullptr || job_red_obs != nullptr)) {
            if (cfg.enable_shared_ghost != 0 && !blue_has_pend && !red_has_pend) {
                run_phys_ghost_rollout(*tables, eng, st, scratch0, tw, 0, /*scrub_both=*/true, /*shared=*/true, wg_blue,
                                       legacy, ghost_horizon, idle_mode, blue_ability || red_ability);
                pg_blue_ptr = &wg_blue;
                pg_red_ptr  = &wg_blue;
            } else {
                if (job_blue_obs) {
                    run_phys_ghost_rollout(*tables, eng, st, scratch0, tw, 0, !blue_has_pend, false, wg_blue,
                                       legacy, ghost_horizon, idle_mode, blue_ability);
                    pg_blue_ptr = &wg_blue;
                }
                if (job_red_obs) {
                    run_phys_ghost_rollout(*tables, eng, st, scratch0, tw, 1, !red_has_pend, false, wg_red,
                                       legacy, ghost_horizon, idle_mode, red_ability);
                    pg_red_ptr = &wg_red;
                }
            }
        }

        // Privileged GodGhost ONLY when enabled AND at least one side requests priv_global AND enemy has pending cmd
        GodGhostWorldResult god_res{};
        const bool need_god = (cfg.enable_god_ghost != 0)
            && ((job_blue_obs != nullptr && job_blue_obs->priv_global != nullptr && red_has_pend)
                || (job_red_obs != nullptr && job_red_obs->priv_global != nullptr && blue_has_pend));
        if (need_god) {
            run_god_ghost_world(eng, st, scratch0, god_res, tw, ghost_horizon);
        }

        const bool en_ab_ghost = (cfg.enable_ability_ghost != 0);
        if (job_blue_obs) {
            write_side_observation_v2(
                *tables, eng, scratch1, env, ei, 0, tw, masks, mask_n, topo_hash,
                sel_blue, pg_blue_ptr, (red_has_pend && god_res.ran) ? &god_res : nullptr,
                en_ab_ghost, *job_blue_obs, current_job == JobKind::LEGACY);
        }
        if (job_red_obs) {
            write_side_observation_v2(
                *tables, eng, scratch1, env, ei, 1, tw, masks, mask_n, topo_hash,
                sel_red, pg_red_ptr, (blue_has_pend && god_res.ran) ? &god_res : nullptr,
                en_ab_ghost, *job_red_obs, current_job == JobKind::LEGACY);
        }
    }

    void step_single_env(WorkerWorkspaceV2& ws, int32_t ei, EnvInstanceV2* trial = nullptr) {
        BattleEngine& eng = *ws.engine;
        EnvInstanceV2& env = trial ? *trial : envs[static_cast<size_t>(ei)];
        BattleState& st = env.state;
        const size_t e = static_cast<size_t>(ei);

        // 1. Pre-step tower snapshot
        TowerReadout prev_tw{};
        read_detailed_towers(eng, st, prev_tw);
        if (job_meta) {
            write_tower_meta_slice_v2(
                prev_tw, env.king_early_lost, ei,
                job_meta->prev_towers_hp, job_meta->prev_crowns,
                job_meta->prev_king_awake, job_meta->prev_king_early_lost);
        }

        // 2. Submit Blue & Red 7-slot actions (0=WAIT, 1..4=HAND[0..3], 5..6=ABILITY[0..1])
        bool ab_used[2] = {false, false};
        env.accepted[0] = env.accepted[1] = 1;
        auto submit_side = [&](int32_t side, int32_t slot_act, int32_t tile_act) {
            env.accepted[side] = slot_act == 0;
            if (current_job == JobKind::STEP_V4 &&
                (slot_act >= 1 && slot_act <= 4 ? unsigned(tile_act) >= CRSIM_V2_N_TILES : tile_act != 0)) {
                env.accepted[side] = 0;
                return;
            }
            if (slot_act <= 0 || slot_act >= CRSIM_V2_A_SLOTS) return;
            if (slot_act <= CRSIM_V2_N_HAND) {
                int32_t hi = slot_act - 1;
                int32_t t = std::max(0, std::min(CRSIM_V2_N_TILES - 1, tile_act));
                int32_t tx_s = t % CRSIM_V2_GRID_W;
                int32_t ty_s = t / CRSIM_V2_GRID_W;
                int32_t lvl = (side == 0) ? env.blue_card_level : env.red_card_level;
                PlayerGiving pg = eng.submit_tracked_play(st, side, hi, tx_s, ty_s, lvl);
                env.accepted[side] = pg.given();
                if (pg.given() && !env.has_played[side]) {
                    env.has_played[side] = true;
                    env.first_move_tick[side] = st.tick;
                }
            } else {
                int32_t ab_slot = slot_act - 5;
                int32_t obj_id = eng.champion_unit_id(st, side, ab_slot);
                if (obj_id != INVALID_ENTITY_ID) {
                    PlayerGiving pg = eng.submit_tracked_ability(st, side, obj_id);
                    env.accepted[side] = pg.given();
                    if (pg.given()) {
                        ab_used[side] = true;
                    }
                }
            }
        };
        if (job_blue_slot && job_blue_tile) submit_side(0, job_blue_slot[e], job_blue_tile[e]);
        if (job_red_slot  && job_red_tile)  submit_side(1, job_red_slot[e],  job_red_tile[e]);

        // 3. Step simulation by decision_ticks (with per-tick causal tracker update)
        const int32_t wasted_before[2] = {st.match.sides[0].wasted, st.match.sides[1].wasted};
        bool battle_done = false;
        bool step_exc = false;
        for (int32_t tk = 0; tk < decision_ticks; ++tk) {
            if (eng.is_over(st) || st.match.ended) {
                battle_done = true;
                break;
            }
            if (!advance_tick(eng, env)) {
                battle_done = true;
                step_exc = true;
                env.accepted[0] = env.accepted[1] = 0;
                break;
            }
            if (eng.is_over(st) || st.match.ended) {
                battle_done = true;
                break;
            }
        }
        ++env.step_count;

        // 4. Post-step readout before auto-reset
        TowerReadout curr_tw{};
        read_detailed_towers(eng, st, curr_tw);
        if (curr_tw.b_pl_alive && curr_tw.b_pr_alive) {
            env.king_early_lost[0] = std::max(0.0f, curr_tw.b_k_max - curr_tw.b_k_hp);
        }
        if (curr_tw.r_pl_alive && curr_tw.r_pr_alive) {
            env.king_early_lost[1] = std::max(0.0f, curr_tw.r_k_max - curr_tw.r_k_hp);
        }

        const int32_t max_elx_units = st.match.max_mana * ELIXIR_SCALE;
        const bool b_cap = (st.match.sides[0].elixir >= max_elx_units - 10);
        const bool r_cap = (st.match.sides[1].elixir >= max_elx_units - 10);
        if (b_cap) ++env.full_elixir_steps[0];
        if (r_cap) ++env.full_elixir_steps[1];

        const float b_wasted = static_cast<float>(std::max(0, st.match.sides[0].wasted - wasted_before[0]))
            / static_cast<float>(ELIXIR_SCALE);
        const float r_wasted = static_cast<float>(std::max(0, st.match.sides[1].wasted - wasted_before[1]))
            / static_cast<float>(ELIXIR_SCALE);

        int32_t winner_rl = 0;
        if (battle_done && !step_exc) {
            if (st.has_match && st.match.ended) {
                if (st.match.winner == 0) winner_rl = 1;
                else if (st.match.winner == 1) winner_rl = -1;
                else winner_rl = 0;
            } else if (curr_tw.b_crowns > curr_tw.r_crowns) {
                winner_rl = 1;
            } else if (curr_tw.r_crowns > curr_tw.b_crowns) {
                winner_rl = -1;
            }
        }

        const int32_t post_tick = st.tick;
        const bool is_tb = (st.match.tiebreak_ms > 0);
        const float term_b_avg = env.blue_deck_avg;
        const float term_r_avg = env.red_deck_avg;
        const int32_t term_b_fm = env.first_move_tick[0];
        const int32_t term_r_fm = env.first_move_tick[1];
        const float denom_s = static_cast<float>(std::max(1, env.step_count));
        const float term_b_full = static_cast<float>(env.full_elixir_steps[0]) / denom_s;
        const float term_r_full = static_cast<float>(env.full_elixir_steps[1]) / denom_s;

        if (job_meta) {
            write_tower_meta_slice_v2(
                curr_tw, env.king_early_lost, ei,
                job_meta->curr_towers_hp, job_meta->curr_crowns,
                job_meta->curr_king_awake, job_meta->curr_king_early_lost);
            if (job_meta->done) job_meta->done[e] = battle_done ? 1u : 0u;
            if (job_meta->winner) job_meta->winner[e] = winner_rl;
            if (job_meta->tick) job_meta->tick[e] = post_tick;
            if (job_meta->is_tiebreaker) job_meta->is_tiebreaker[e] = is_tb ? 1u : 0u;
            if (job_meta->blue_wasted_elixir) job_meta->blue_wasted_elixir[e] = b_wasted;
            if (job_meta->red_wasted_elixir) job_meta->red_wasted_elixir[e] = r_wasted;
            if (job_meta->blue_at_elixir_cap) job_meta->blue_at_elixir_cap[e] = b_cap ? 1u : 0u;
            if (job_meta->red_at_elixir_cap) job_meta->red_at_elixir_cap[e] = r_cap ? 1u : 0u;
            if (job_meta->blue_ability_used) job_meta->blue_ability_used[e] = ab_used[0] ? 1u : 0u;
            if (job_meta->red_ability_used) job_meta->red_ability_used[e] = ab_used[1] ? 1u : 0u;
            if (job_meta->terminal_blue_deck_avg_elixir) job_meta->terminal_blue_deck_avg_elixir[e] = term_b_avg;
            if (job_meta->terminal_red_deck_avg_elixir) job_meta->terminal_red_deck_avg_elixir[e] = term_r_avg;
            if (job_meta->terminal_blue_first_move_tick) job_meta->terminal_blue_first_move_tick[e] = term_b_fm;
            if (job_meta->terminal_red_first_move_tick) job_meta->terminal_red_first_move_tick[e] = term_r_fm;
            if (job_meta->terminal_blue_full_elixir_frac) job_meta->terminal_blue_full_elixir_frac[e] = term_b_full;
            if (job_meta->terminal_red_full_elixir_frac) job_meta->terminal_red_full_elixir_frac[e] = term_r_full;
        }

        if (current_job == JobKind::STEP_V4 && !trial) {
            job_v4->accepted[2*e] = env.accepted[0];
            job_v4->accepted[2*e+1] = env.accepted[1];
            job_v4->fault[e] = step_exc ? 1u : 0u;
            if (job_v4->prev_towers_hp) {
                write_tower_meta_slice_v2(prev_tw, env.king_early_lost, ei, job_v4->prev_towers_hp,
                                          nullptr, nullptr, nullptr);
                write_tower_meta_slice_v2(curr_tw, env.king_early_lost, ei, job_v4->curr_towers_hp,
                                          nullptr, nullptr, nullptr);
            }
        }

        // 5. Auto-reset finished environments
        if (battle_done) {
            reset_single_env(ws, ei, false, trial);
        }

        if (job_meta) {
            if (job_meta->next_tick) job_meta->next_tick[e] = env.state.tick;
            if (job_meta->blue_has_played) job_meta->blue_has_played[e] = env.has_played[0] ? 1u : 0u;
            if (job_meta->red_has_played) job_meta->red_has_played[e] = env.has_played[1] ? 1u : 0u;
            if (job_meta->blue_deck_avg_elixir) job_meta->blue_deck_avg_elixir[e] = env.blue_deck_avg;
            if (job_meta->red_deck_avg_elixir) job_meta->red_deck_avg_elixir[e] = env.red_deck_avg;
            if (job_meta->is_modern_match) job_meta->is_modern_match[e] = env.is_modern_match ? 1u : 0u;
        }

        // 6. Export post-step (or post-reset) obs_v3
        if (current_job != JobKind::STEP_V4) export_env_obs(ws, ei);
    }

    void run_env_item(WorkerWorkspaceV2& ws, int32_t ei) noexcept {
        if (current_job == JobKind::PACK_V4 || current_job == JobKind::STEP_V4) {
            auto& stats = stats_v4[ei];
            stats = RowStatsV4{};
            try {
                if (current_job == JobKind::STEP_V4) step_single_env(ws, ei);
                else if (job_v4->fault) job_v4->fault[ei] = 0;
                write_row_v4(*tables, ws, envs[ei], ei, *job_v4, stats,
                             cfg.enable_phys_ghost ? ghost_horizon : 0, idle_mode,
                             cfg.enable_ability_ghost, cfg.enable_god_ghost, cfg.enable_shared_ghost);
            } catch (...) {
                for (int s = 0; s < 2; ++s) clear_v4_buffers(*job_v4, ei, s);
                const size_t k = size_t(ei) * 2;
                if (current_job == JobKind::STEP_V4) {
                    job_v4->accepted[k] = job_v4->accepted[k+1] = 0;
                    envs[ei].accepted[0] = envs[ei].accepted[1] = 0;
                }
                if (job_v4->fault) job_v4->fault[ei] = 1;
                stats = RowStatsV4{};
                stats.fault = 1;
            }
            return;
        }
        if (current_job == JobKind::RESET) {
            if (job_reset_mask == nullptr || job_reset_mask[ei] != 0) {
                reset_single_env(ws, ei, job_reset_reseed);
                envs[ei].accepted[0] = envs[ei].accepted[1] = 0;
            }
            const EnvInstanceV2& env = envs[static_cast<size_t>(ei)];
            TowerReadout tw{};
            read_detailed_towers(*ws.engine, env.state, tw);
            if (job_meta) {
                const size_t e = static_cast<size_t>(ei);
                if (job_meta->done) job_meta->done[e] = 0u;
                if (job_meta->winner) job_meta->winner[e] = 0;
                if (job_meta->tick) job_meta->tick[e] = env.state.tick;
                // Masked reset returns a fresh snapshot of *all* rows. An
                // unselected row keeps its state, but has no new transition.
                if (job_meta->is_tiebreaker) job_meta->is_tiebreaker[e] = env.state.match.tiebreak_ms > 0;
                if (job_meta->blue_wasted_elixir) job_meta->blue_wasted_elixir[e] = 0.0f;
                if (job_meta->red_wasted_elixir) job_meta->red_wasted_elixir[e] = 0.0f;
                const int cap = env.state.match.max_mana * ELIXIR_SCALE - 10;
                if (job_meta->blue_at_elixir_cap) job_meta->blue_at_elixir_cap[e] = env.state.match.sides[0].elixir >= cap;
                if (job_meta->red_at_elixir_cap) job_meta->red_at_elixir_cap[e] = env.state.match.sides[1].elixir >= cap;
                if (job_meta->terminal_blue_deck_avg_elixir) job_meta->terminal_blue_deck_avg_elixir[e] = 0.0f;
                if (job_meta->terminal_red_deck_avg_elixir) job_meta->terminal_red_deck_avg_elixir[e] = 0.0f;
                if (job_meta->terminal_blue_first_move_tick) job_meta->terminal_blue_first_move_tick[e] = -1;
                if (job_meta->terminal_red_first_move_tick) job_meta->terminal_red_first_move_tick[e] = -1;
                if (job_meta->terminal_blue_full_elixir_frac) job_meta->terminal_blue_full_elixir_frac[e] = 0.0f;
                if (job_meta->terminal_red_full_elixir_frac) job_meta->terminal_red_full_elixir_frac[e] = 0.0f;
                write_tower_meta_slice_v2(
                    tw, env.king_early_lost, ei, job_meta->prev_towers_hp, job_meta->prev_crowns,
                    job_meta->prev_king_awake, job_meta->prev_king_early_lost);
                if (job_meta->next_tick) job_meta->next_tick[e] = env.state.tick;
                if (job_meta->blue_has_played) job_meta->blue_has_played[e] = env.has_played[0] ? 1u : 0u;
                if (job_meta->red_has_played) job_meta->red_has_played[e] = env.has_played[1] ? 1u : 0u;
                if (job_meta->blue_ability_used) job_meta->blue_ability_used[e] = 0u;
                if (job_meta->red_ability_used) job_meta->red_ability_used[e] = 0u;
                if (job_meta->blue_deck_avg_elixir) job_meta->blue_deck_avg_elixir[e] = env.blue_deck_avg;
                if (job_meta->red_deck_avg_elixir) job_meta->red_deck_avg_elixir[e] = env.red_deck_avg;
                if (job_meta->is_modern_match) job_meta->is_modern_match[e] = env.is_modern_match ? 1u : 0u;
                write_tower_meta_slice_v2(
                    tw, env.king_early_lost, ei,
                    job_meta->curr_towers_hp, job_meta->curr_crowns,
                    job_meta->curr_king_awake, job_meta->curr_king_early_lost);
            }
            export_env_obs(ws, ei);
        } else if (current_job == JobKind::STEP) {
            step_single_env(ws, ei);
        } else if (current_job == JobKind::LEGACY) {
            export_env_obs(ws, ei);
        }
    }

    void run_dynamic(int32_t tid) noexcept {
        WorkerWorkspaceV2& ws = workspaces[static_cast<size_t>(tid)];
        // A private first row per worker, then a shared tail. Keep heavy
        // rollouts granular, group cheaper adjacent rows to reduce contention.
        run_env_item(ws, tid);
        if (num_envs == num_threads) return;
        const int32_t chunk = cfg.enable_phys_ghost ? 1 :
            (num_envs >= num_threads * 16 ? 4 : (num_envs >= num_threads * 8 ? 2 : 1));
        for (;;) {
            const int32_t begin = next_env.fetch_add(chunk, std::memory_order_relaxed);
            if (begin >= num_envs) break;
            const int32_t end = (begin + chunk < num_envs) ? (begin + chunk) : num_envs;
            for (int32_t ei = begin; ei < end; ++ei) {
                run_env_item(ws, ei);
            }
        }
    }

    void worker_loop(int32_t tid) {
        uint64_t seen_gen = 0;
        for (;;) {
            uint64_t cur_gen = job_gen.load(std::memory_order_acquire);
            if (cur_gen == seen_gen && !stop.load(std::memory_order_acquire)) {
                for (int32_t sp = 0; sp < 4000; ++sp) {
                    cpu_relax();
                    cur_gen = job_gen.load(std::memory_order_acquire);
                    if (cur_gen != seen_gen || stop.load(std::memory_order_acquire)) break;
                }
            }
            if (cur_gen == seen_gen && !stop.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mtx);
                parked_workers.fetch_add(1, std::memory_order_seq_cst);
                cv_start.wait(lk, [&]() {
                    return stop.load(std::memory_order_seq_cst)
                        || job_gen.load(std::memory_order_seq_cst) != seen_gen;
                });
                parked_workers.fetch_sub(1, std::memory_order_relaxed);
                cur_gen = job_gen.load(std::memory_order_acquire);
            }
            if (stop.load(std::memory_order_acquire)) return;
            seen_gen = cur_gen;

            run_dynamic(tid);

            if (workers_remaining.fetch_sub(1, std::memory_order_seq_cst) == 1) {
                if (main_parked.load(std::memory_order_seq_cst)) {
                    std::lock_guard<std::mutex> lk(mtx);
                    cv_done.notify_one();
                }
            }
        }
    }

    int dispatch_and_wait() {
        opening_failed.store(false, std::memory_order_relaxed);
        dispatch_workers();
        if (opening_failed.load(std::memory_order_relaxed)) {
            set_last_error("Invalid forced opening");
            return -4;
        }
        return 0;
    }

    void dispatch_workers() {
        if (num_threads <= 1) {
            WorkerWorkspaceV2& ws = workspaces[0];
            for (int32_t ei = 0; ei < num_envs; ++ei) {
                run_env_item(ws, ei);
            }
            return;
        }
        next_env.store(num_threads, std::memory_order_relaxed);
        workers_remaining.store(num_threads - 1, std::memory_order_release);
        job_gen.fetch_add(1, std::memory_order_seq_cst);
        if (parked_workers.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mtx);
            cv_start.notify_all();
        }
        run_dynamic(0);

        if (workers_remaining.load(std::memory_order_acquire) > 0) {
            for (int32_t sp = 0; sp < 4000; ++sp) {
                cpu_relax();
                if (workers_remaining.load(std::memory_order_acquire) == 0) return;
            }
            std::unique_lock<std::mutex> lk(mtx);
            main_parked.store(true, std::memory_order_seq_cst);
            cv_done.wait(lk, [&]() { return workers_remaining.load(std::memory_order_seq_cst) == 0; });
            main_parked.store(false, std::memory_order_relaxed);
        }
    }

    void shutdown() noexcept {
        if (workers.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop.store(true, std::memory_order_seq_cst);
            job_gen.fetch_add(1, std::memory_order_seq_cst);
        }
        cv_start.notify_all();
        for (auto& th : workers) {
            if (th.joinable()) th.join();
        }
        workers.clear();
    }
};

// ============================================================================
// C-ABI V2 Exports
// ============================================================================
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
static uint64_t convert_bf16_blocks(const float* src, uint16_t* dst, uint64_t count) noexcept {
    const auto one = _mm256_set1_epi32(1);
    const auto abs_mask = _mm256_set1_epi32(0x7fffffff);
    const auto inf = _mm256_set1_epi32(0x7f800000);
    const auto bias = _mm256_set1_epi32(0x7fff);
    uint64_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const auto x = _mm256_castps_si256(_mm256_loadu_ps(src + i));
        const auto hi = _mm256_srli_epi32(x, 16);
        const auto odd = _mm256_and_si256(hi, one);
        const auto rounded = _mm256_srli_epi32(_mm256_add_epi32(x, _mm256_add_epi32(bias, odd)), 16);
        const auto nan = _mm256_cmpgt_epi32(_mm256_and_si256(x, abs_mask), inf);
        const auto top = _mm256_blendv_epi8(rounded, _mm256_or_si256(hi, _mm256_set1_epi32(64)), nan);
        const auto packed = _mm_packus_epi32(_mm256_castsi256_si128(top), _mm256_extracti128_si256(top, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), packed);
    }
    return i;
}
#endif

#include "capi_v4_validation.hpp"

extern "C" {

CRSIM_V2_API int32_t crsim_v2_f32_to_bf16_rne(const float* src, uint16_t* dst, uint64_t count) {
    if (!count) return 0;
    if (!src || !dst || count > SIZE_MAX / sizeof(float)) return -1;
    uint64_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx2")) i = convert_bf16_blocks(src, dst, count);
#endif
    for (; i < count; ++i) {
        uint32_t x;
        std::memcpy(&x, src + i, sizeof(x));
        const uint32_t hi = x >> 16;
        dst[i] = static_cast<uint16_t>((x & 0x7fffffffu) > 0x7f800000u ?
            (hi | 64u) : ((x + 0x7fffu + (hi & 1u)) >> 16));
    }
    return 0;
}

CRSIM_V2_API int32_t crsim_v2_vecenv_set_ghost_options(
    CrSimV2VecEnv* vec, int32_t horizon, int32_t god, int32_t ability, int32_t idle_mode) {
    if (!vec || horizon < 0 || horizon > CRSIM_V2_GHOST_T3 ||
        (!standard_ghost_horizon(horizon) && (god || (ability && horizon < CRSIM_V2_ABILITY_GHOST_T))) ||
        (god != 0 && god != 1) || (ability != 0 && ability != 1) || idle_mode < 0 || idle_mode > 2) {
        set_last_error("invalid ghost options");
        return -1;
    }
    std::unique_lock<std::mutex> lock(vec->api_mutex, std::try_to_lock);
    if (!lock.owns_lock()) {
        set_last_error("vecenv is busy");
        return -2;
    }
    vec->ghost_horizon = horizon;
    vec->idle_mode = idle_mode;
    vec->cfg.enable_phys_ghost = horizon != 0;
    vec->cfg.enable_god_ghost = horizon != 0 && god;
    vec->cfg.enable_ability_ghost = horizon != 0 && ability;
    return 0;
}

CRSIM_V2_API int32_t crsim_v2_abi_version(void) {
    return CRSIM_V2_ABI_VERSION;
}

CRSIM_V2_API int32_t crsim_v2_observer_abi_version(void) { return 3; }

CRSIM_V2_API int32_t crsim_v2_vecenv_enable_legacy_teacher(CrSimV2VecEnv* vec) {
    if (!vec) return -1;
    std::lock_guard<std::mutex> lock(vec->api_mutex);
    for (const auto& r : vec->envs) if (r.episode_count != 0) return -1;
    vec->legacy_teacher = true;
    return 0;
}

CRSIM_V2_API int32_t crsim_v2_vecenv_legacy_teacher_obs(
        CrSimV2VecEnv* vec, const CrSimV2SideObsBuffers* blue, const CrSimV2SideObsBuffers* red) {
    if (!vec || !blue || !red) return -1;
    std::lock_guard<std::mutex> lock(vec->api_mutex);
    if (!vec->legacy_teacher) return -1;
    for (const auto& r : vec->envs) if (!r.episode_count) return -1;
    vec->current_job = CrSimV2VecEnv::JobKind::LEGACY;
    vec->job_blue_obs = blue;
    vec->job_red_obs = red;
    vec->job_meta = nullptr;
    return vec->dispatch_and_wait();
}

CRSIM_V2_API int32_t crsim_v2_vecenv_last_accepted(CrSimV2VecEnv* vec, uint8_t* both) {
    if (!vec || !both) return -1;
    std::lock_guard<std::mutex> lock(vec->api_mutex);
    for (int i = 0; i < vec->num_envs; ++i) {
        both[2 * i] = vec->envs[i].accepted[0];
        both[2 * i + 1] = vec->envs[i].accepted[1];
    }
    return 0;
}

CRSIM_V2_API const char* crsim_v2_last_error(void) {
    return g_v2_last_error.c_str();
}

CRSIM_V2_API CrSimV2Tables* crsim_v2_tables_load(
    const char* bin_path,
    const int32_t* v2_card_to_table_card_256,
    const int32_t* v2_ability_to_table_35,
    const int32_t* v2_tower_to_support_4) {
    clear_last_error();
    if (!bin_path || bin_path[0] == '\0') {
        set_last_error("crsim_v2_tables_load: bin_path is null or empty");
        return nullptr;
    }
    if (!v2_card_to_table_card_256 || !v2_ability_to_table_35 || !v2_tower_to_support_4) {
        set_last_error("crsim_v2_tables_load: required vocab mapping array is null");
        return nullptr;
    }
    try {
        auto ctx = std::make_unique<CrSimV2Tables>();
        ctx->tables = GameTables::load_binary(bin_path);
        ctx->compiled = CompiledBattleTables::build(ctx->tables);

        const GameTables& tbl = ctx->tables;
        const int32_t n_cards = static_cast<int32_t>(tbl.cards.size());
        const int32_t n_units = static_cast<int32_t>(tbl.units.size());
        const int32_t n_projs = static_cast<int32_t>(tbl.projectiles.size());
        const int32_t n_areas = static_cast<int32_t>(tbl.area_effects.size());
        const int32_t n_abs   = static_cast<int32_t>(tbl.abilities.size());
        const int32_t n_sups  = static_cast<int32_t>(tbl.support_cards.size());

        ctx->v2_card_to_table_card.fill(INVALID_ROW_INDEX);
        ctx->v2_card_is_even_fp.fill(0);
        ctx->v2_card_cost.fill(0);
        ctx->v2_card_category.fill(0);
        ctx->v2_card_deploy_anywhere.fill(0);
        ctx->v2_card_to_base.fill(0);
        ctx->v2_card_form.fill(CRSIM_V2_FORM_BASIC);
        ctx->v2_card_is_champion.fill(0);
        ctx->v2_card_evo_cycles.fill(0);
        ctx->v2_base_to_evo.fill(0);
        ctx->v2_base_to_hero.fill(0);
        ctx->v2_spell_ct_dmg_l11.fill(0.0f);
        ctx->v2_spell_radius.fill(0);

        ctx->table_card_to_v2_card.assign(static_cast<size_t>(n_cards), 0);
        ctx->table_ability_to_v2.assign(static_cast<size_t>(n_abs), 0);
        ctx->table_unit_to_v2_card.assign(static_cast<size_t>(n_units), 0);
        ctx->table_proj_to_v2_card.assign(static_cast<size_t>(n_projs), 0);
        ctx->table_aoe_to_v2_card.assign(static_cast<size_t>(n_areas), 0);
        ctx->table_unit_elixir_weight.assign(static_cast<size_t>(n_units), 1.0f);

        // 1. Validate & copy ability mapping [0..34] -> V2 [190..224]
        for (int32_t i = 0; i < CRSIM_V2_N_ABILITIES; ++i) {
            int32_t arow = v2_ability_to_table_35[i];
            if (arow < 0 || arow >= n_abs) {
                set_last_error("crsim_v2_tables_load: ability row out of range at idx=" + std::to_string(i));
                return nullptr;
            }
            ctx->v2_ability_to_table[static_cast<size_t>(i)] = arow;
            int32_t vid = CRSIM_V2_CARD_ABILITY_OFFSET + i;
            ctx->table_ability_to_v2[static_cast<size_t>(arow)] = vid;
            ctx->v2_card_cost[static_cast<size_t>(vid)] = tbl.abilities[static_cast<size_t>(arow)].mana_cost;
        }

        // 2. Validate & copy support tower troop mapping [0..3] -> V2 [225..228]
        for (int32_t i = 0; i < CRSIM_V2_N_TOWER_TROOPS; ++i) {
            int32_t srow = v2_tower_to_support_4[i];
            if (srow < 0 || srow >= n_sups) {
                set_last_error("crsim_v2_tables_load: support tower row out of range at idx=" + std::to_string(i));
                return nullptr;
            }
            ctx->v2_tower_to_support[static_cast<size_t>(i)] = srow;
            ctx->tower_spawn_group_id[static_cast<size_t>(i)] = tbl.support_cards[static_cast<size_t>(srow)].spawn_group_id;
        }

        auto level11_mult = [&](int32_t rarity_id) noexcept -> float {
            if (rarity_id >= 0 && static_cast<size_t>(rarity_id) < tbl.rarities.size()) {
                const RarityRow& rr = tbl.rarities[static_cast<size_t>(rarity_id)];
                if (rr.tournament_level_index <= 0) return 1.0f;
                int32_t m = tbl.rarity_multiplier(rarity_id, rr.tournament_level_index - 1);
                if (m > 0) return static_cast<float>(m) * 0.01f;
            }
            return 1.0f;
        };

        auto ct_factor = [](int32_t pct) noexcept -> float {
            if (pct == 0) return 1.0f;
            if (pct < 0) return std::max(0.0f, (100.0f + static_cast<float>(pct)) * 0.01f);
            return static_cast<float>(pct) * 0.01f;
        };

        // 3. Validate & copy card mapping [0..255]
        for (int32_t vid = 0; vid < CRSIM_V2_V_CARD; ++vid) {
            int32_t tcid = v2_card_to_table_card_256[vid];
            if (tcid < -1 || tcid >= n_cards) {
                set_last_error("crsim_v2_tables_load: table card row out of range for v2_id=" + std::to_string(vid));
                return nullptr;
            }
            ctx->v2_card_to_table_card[static_cast<size_t>(vid)] = tcid;
            if (tcid < 0) continue;

            const CardRow& cr = tbl.cards[static_cast<size_t>(tcid)];
            const DeployCard& dc = ctx->compiled->deploy_cards[static_cast<size_t>(tcid)];
            const bool even_fp = is_even_footprint_building(dc);

            ctx->table_card_to_v2_card[static_cast<size_t>(tcid)] = vid;
            ctx->v2_card_is_even_fp[static_cast<size_t>(vid)] = even_fp ? 1u : 0u;
            ctx->v2_card_cost[static_cast<size_t>(vid)] = cr.mana_cost;
            ctx->v2_card_deploy_anywhere[static_cast<size_t>(vid)] = dc.can_deploy_on_enemy_side ? 1u : 0u;
            const DeployUnitInfo* pu = dc.placement_unit();
            bool is_bldg = (!cr.is_spell) && ((cr.table_kind == CARD_TABLE_BUILDINGS) || (pu != nullptr && pu->building));
            ctx->v2_card_category[static_cast<size_t>(vid)] = cr.is_spell ? 2u : (is_bldg ? 1u : 0u);
            ctx->v2_card_is_champion[static_cast<size_t>(vid)] =
                ((vid >= 114 && vid <= 122) || cr.champion_unit_id != INVALID_ROW_INDEX) ? 1u : 0u;

            if (vid >= CRSIM_V2_CARD_BASE_OFFSET && vid < CRSIM_V2_CARD_EVO_OFFSET) {
                ctx->v2_card_to_base[static_cast<size_t>(vid)] = vid;
                ctx->v2_card_form[static_cast<size_t>(vid)] = CRSIM_V2_FORM_BASIC;
            } else if (vid >= CRSIM_V2_CARD_EVO_OFFSET && vid < CRSIM_V2_CARD_HERO_OFFSET) {
                ctx->v2_card_form[static_cast<size_t>(vid)] = CRSIM_V2_FORM_EVO;
                ctx->v2_card_evo_cycles[static_cast<size_t>(vid)] = std::max(1, cr.dark_elixir_cost);
            } else if (vid >= CRSIM_V2_CARD_HERO_OFFSET && vid < CRSIM_V2_CARD_ABILITY_OFFSET) {
                ctx->v2_card_form[static_cast<size_t>(vid)] = CRSIM_V2_FORM_HERO;
            }

            // Frozen v2-only approximations, used solely by the read-only legacy observation.
            if (cr.is_spell) {
                float ct_d = 0.0f;
                int32_t rad = cr.radius;
                const float waves = static_cast<float>(std::max(1, cr.projectile_waves));
                if (cr.projectile_id >= 0 && cr.projectile_id < n_projs) {
                    const ProjectileRow& pr = tbl.projectiles[static_cast<size_t>(cr.projectile_id)];
                    float d = static_cast<float>(pr.damage) * level11_mult(pr.rarity_id) * ct_factor(pr.crown_tower_damage_percent) * waves;
                    if (d <= 0.0f && pr.spawn_projectile_id >= 0 && pr.spawn_projectile_id < n_projs) {
                        const ProjectileRow& pr2 = tbl.projectiles[static_cast<size_t>(pr.spawn_projectile_id)];
                        d = static_cast<float>(pr2.damage) * level11_mult(pr2.rarity_id) * ct_factor(pr2.crown_tower_damage_percent) * waves;
                    }
                    ct_d = std::max(ct_d, d);
                    rad = std::max(rad, std::max(pr.radius, pr.projectile_radius));
                }
                if (cr.area_effect_id >= 0 && cr.area_effect_id < n_areas) {
                    const AreaEffectRow& ar = tbl.area_effects[static_cast<size_t>(cr.area_effect_id)];
                    float d = 0.0f;
                    if (ar.damage > 0) {
                        float ticks_hit = (ar.hit_speed_ms > 0)
                            ? std::max(1.0f, static_cast<float>(ar.life_duration_ms) / static_cast<float>(ar.hit_speed_ms))
                            : 1.0f;
                        d = static_cast<float>(ar.damage) * level11_mult(ar.rarity_id)
                            * ct_factor(ar.crown_tower_damage_percent) * ticks_hit;
                    } else {
                        int32_t dt_id = (ar.typed_damage_id >= 0) ? ar.typed_damage_id : ar.damage_type_id;
                        if (dt_id >= 0 && static_cast<size_t>(dt_id) < tbl.damage_types.size()) {
                            const DamageTypeRow& dt = tbl.damage_types[static_cast<size_t>(dt_id)];
                            int32_t raw_tw = dt.amount(true);
                            if (raw_tw > 0) {
                                float sc = dt.enable_level_scaling ? level11_mult(ar.rarity_id) : 1.0f;
                                d = static_cast<float>(raw_tw) * sc;
                            }
                        }
                        if (d <= 0.0f && ar.projectile_id >= 0 && ar.projectile_id < n_projs) {
                            const ProjectileRow& pr = tbl.projectiles[static_cast<size_t>(ar.projectile_id)];
                            d = static_cast<float>(pr.damage) * level11_mult(pr.rarity_id) * ct_factor(pr.crown_tower_damage_percent);
                        }
                        if (d <= 0.0f && ar.buff_id >= 0 && static_cast<size_t>(ar.buff_id) < tbl.buffs.size()) {
                            const BuffRow& bf = tbl.buffs[static_cast<size_t>(ar.buff_id)];
                            if (!bf.no_effect_to_crown_towers && bf.damage_type_id >= 0
                                && static_cast<size_t>(bf.damage_type_id) < tbl.damage_types.size()) {
                                const DamageTypeRow& dt = tbl.damage_types[static_cast<size_t>(bf.damage_type_id)];
                                int32_t raw_tw = dt.amount(true);
                                if (raw_tw > 0) {
                                    int32_t hf = (bf.hit_frequency > 0) ? bf.hit_frequency : 1000;
                                    int32_t n_hits = std::max(1, ar.life_duration_ms / hf);
                                    float sc = dt.enable_level_scaling ? level11_mult(bf.rarity_id) : 1.0f;
                                    d = static_cast<float>(raw_tw) * sc * static_cast<float>(n_hits);
                                }
                            }
                        }
                    }
                    ct_d = std::max(ct_d, d);
                    rad = std::max(rad, std::max(ar.radius, ar.max_radius));
                }
                ctx->v2_spell_ct_dmg_l11[static_cast<size_t>(vid)] = ct_d;
                ctx->v2_spell_radius[static_cast<size_t>(vid)] = rad;
            }
        }

        // Link Evo/Hero cards back to their base V2 card ID
        for (int32_t bvid = CRSIM_V2_CARD_BASE_OFFSET; bvid < CRSIM_V2_CARD_EVO_OFFSET; ++bvid) {
            int32_t tcid = ctx->v2_card_to_table_card[static_cast<size_t>(bvid)];
            if (tcid < 0) continue;
            const CardRow& cr = tbl.cards[static_cast<size_t>(tcid)];
            const int32_t* evos = tbl.ids_ptr(cr.evolved_spell_card_ids);
            for (int32_t k = 0; k < cr.evolved_spell_card_ids.count && evos != nullptr; ++k) {
                int32_t ecid = evos[k];
                int32_t evid = ctx->map_table_card(ecid);
                if (evid >= CRSIM_V2_CARD_EVO_OFFSET && evid < CRSIM_V2_CARD_HERO_OFFSET) {
                    ctx->v2_base_to_evo[static_cast<size_t>(bvid)] = evid;
                    ctx->v2_card_to_base[static_cast<size_t>(evid)] = bvid;
                } else if (evid >= CRSIM_V2_CARD_HERO_OFFSET && evid < CRSIM_V2_CARD_ABILITY_OFFSET) {
                    ctx->v2_base_to_hero[static_cast<size_t>(bvid)] = evid;
                    ctx->v2_card_to_base[static_cast<size_t>(evid)] = bvid;
                }
            }
        }
        // Handle any remaining hero (e.g. GiantBuffer_hero) via CardRow::base_card_id
        for (int32_t vid = CRSIM_V2_CARD_EVO_OFFSET; vid < CRSIM_V2_CARD_ABILITY_OFFSET; ++vid) {
            if (ctx->v2_card_to_base[static_cast<size_t>(vid)] != 0) continue;
            int32_t tcid = ctx->v2_card_to_table_card[static_cast<size_t>(vid)];
            if (tcid >= 0) {
                int32_t b_tcid = tbl.cards[static_cast<size_t>(tcid)].base_card_id;
                int32_t bvid = ctx->map_table_card(b_tcid);
                if (bvid > 0) ctx->v2_card_to_base[static_cast<size_t>(vid)] = bvid;
            }
        }

        // 4. Reverse map Units, Projectiles, AreaEffects -> V2 card ID & unit elixir weight
        auto map_card_entities = [&](int32_t vid, bool overwrite_only_zero) {
            int32_t tcid = ctx->v2_card_to_table_card[static_cast<size_t>(vid)];
            if (tcid < 0) return;
            const CardRow& cr = tbl.cards[static_cast<size_t>(tcid)];
            int32_t total_u = std::max(1, cr.total_units());
            float unit_elx = static_cast<float>(std::max(1, cr.mana_cost)) / static_cast<float>(total_u);

            auto map_u = [&](int32_t uid) {
                if (uid >= 0 && uid < n_units) {
                    if (!overwrite_only_zero || ctx->table_unit_to_v2_card[static_cast<size_t>(uid)] == 0) {
                        ctx->table_unit_to_v2_card[static_cast<size_t>(uid)] = vid;
                        ctx->table_unit_elixir_weight[static_cast<size_t>(uid)] = unit_elx;
                    }
                }
            };
            map_u(cr.unit_id);
            map_u(cr.secondary_unit_id);
            map_u(cr.search_unit_id);
            map_u(cr.champion_unit_id);
            for (int32_t li = 0; li < cr.listed_units.count; ++li) {
                map_u(tbl.card_listed_units[static_cast<size_t>(cr.listed_units.offset + li)].unit_id);
            }
            if (cr.unit_id >= 0 && cr.unit_id < n_units) {
                const UnitRow& ur = tbl.units[static_cast<size_t>(cr.unit_id)];
                map_u(ur.spawn_pathfind_morph_unit_id);
            }
            if (cr.projectile_id >= 0 && cr.projectile_id < n_projs) {
                if (!overwrite_only_zero || ctx->table_proj_to_v2_card[static_cast<size_t>(cr.projectile_id)] == 0) {
                    ctx->table_proj_to_v2_card[static_cast<size_t>(cr.projectile_id)] = vid;
                }
                const ProjectileRow& pr = tbl.projectiles[static_cast<size_t>(cr.projectile_id)];
                if (pr.spawn_projectile_id >= 0 && pr.spawn_projectile_id < n_projs
                    && ctx->table_proj_to_v2_card[static_cast<size_t>(pr.spawn_projectile_id)] == 0) {
                    ctx->table_proj_to_v2_card[static_cast<size_t>(pr.spawn_projectile_id)] = vid;
                }
            }
            if (cr.area_effect_id >= 0 && cr.area_effect_id < n_areas) {
                if (!overwrite_only_zero || ctx->table_aoe_to_v2_card[static_cast<size_t>(cr.area_effect_id)] == 0) {
                    ctx->table_aoe_to_v2_card[static_cast<size_t>(cr.area_effect_id)] = vid;
                }
            }
        };

        // Pass 1: Evo & Hero cards first (their unique units map to Evo/Hero V2 IDs), then base 124
        for (int32_t vid = CRSIM_V2_CARD_EVO_OFFSET; vid < CRSIM_V2_CARD_ABILITY_OFFSET; ++vid) {
            map_card_entities(vid, true);
        }
        for (int32_t vid = CRSIM_V2_CARD_BASE_OFFSET; vid < CRSIM_V2_CARD_EVO_OFFSET; ++vid) {
            map_card_entities(vid, true);
        }
        // Pass 2: variant options (MergeMaiden) & death-spawn/spawner children
        for (int32_t vid = CRSIM_V2_CARD_BASE_OFFSET; vid < CRSIM_V2_CARD_ABILITY_OFFSET; ++vid) {
            int32_t tcid = ctx->v2_card_to_table_card[static_cast<size_t>(vid)];
            if (tcid < 0) continue;
            const CardRow& cr = tbl.cards[static_cast<size_t>(tcid)];
            for (int32_t vi = 0; vi < cr.variant_options.count; ++vi) {
                int32_t ocid = tbl.variant_options[static_cast<size_t>(cr.variant_options.offset + vi)].spell_card_id;
                if (ocid >= 0 && ocid < n_cards) {
                    int32_t ouid = tbl.cards[static_cast<size_t>(ocid)].unit_id;
                    if (ouid >= 0 && ouid < n_units && ctx->table_unit_to_v2_card[static_cast<size_t>(ouid)] == 0) {
                        ctx->table_unit_to_v2_card[static_cast<size_t>(ouid)] = vid;
                    }
                }
            }
            if (cr.unit_id >= 0 && cr.unit_id < n_units) {
                const UnitRow& ur = tbl.units[static_cast<size_t>(cr.unit_id)];
                auto map_child = [&](int32_t uid) {
                    if (uid >= 0 && uid < n_units && ctx->table_unit_to_v2_card[static_cast<size_t>(uid)] == 0) {
                        ctx->table_unit_to_v2_card[static_cast<size_t>(uid)] = vid;
                        ctx->table_unit_elixir_weight[static_cast<size_t>(uid)] = 0.5f;
                    }
                };
                map_child(ur.death_spawn_character_unit_id);
                map_child(ur.death_spawn_character2_unit_id);
                map_child(ur.spawn_character_unit_id);
                if (ur.projectile_id >= 0 && ur.projectile_id < n_projs
                    && ctx->table_proj_to_v2_card[static_cast<size_t>(ur.projectile_id)] == 0) {
                    ctx->table_proj_to_v2_card[static_cast<size_t>(ur.projectile_id)] = vid;
                }
                if (ur.death_area_effect_id >= 0 && ur.death_area_effect_id < n_areas
                    && ctx->table_aoe_to_v2_card[static_cast<size_t>(ur.death_area_effect_id)] == 0) {
                    ctx->table_aoe_to_v2_card[static_cast<size_t>(ur.death_area_effect_id)] = vid;
                }
                if (ur.area_effect_on_hit_id >= 0 && ur.area_effect_on_hit_id < n_areas
                    && ctx->table_aoe_to_v2_card[static_cast<size_t>(ur.area_effect_on_hit_id)] == 0) {
                    ctx->table_aoe_to_v2_card[static_cast<size_t>(ur.area_effect_on_hit_id)] = vid;
                }
            }
        }

        // 5. Precompute buff status flags [frozen, slowed, raged, stunned, invisible]
        ctx->buff_status_flags.assign(tbl.buffs.size(), 0u);
        for (size_t bi = 0; bi < tbl.buffs.size(); ++bi) {
            const BuffRow& br = tbl.buffs[bi];
            std::string_view nm = tbl.str(br.name);
            uint8_t flags = 0u;
            if (br.invisible != 0) flags |= BUFF_STAT_INVISIBLE;
            if (br.speed_multiplier > 100 || br.hit_speed_multiplier > 100) {
                flags |= BUFF_STAT_RAGED;
            }
            bool full_stop = (br.speed_multiplier <= -100) || (br.hit_speed_multiplier <= -100);
            if (full_stop) {
                bool is_stun_name = str_contains_icase(nm, "stun")
                    || str_contains_icase(nm, "zap")
                    || str_contains_icase(nm, "electro")
                    || str_contains_icase(nm, "snare")
                    || str_contains_icase(nm, "slap");
                bool is_freeze_name = str_contains_icase(nm, "freeze") && !str_contains_icase(nm, "zap");
                if (is_freeze_name) {
                    flags |= BUFF_STAT_FROZEN;
                } else if (is_stun_name) {
                    flags |= BUFF_STAT_STUNNED;
                } else {
                    flags |= BUFF_STAT_FROZEN | BUFF_STAT_STUNNED;
                }
            } else if ((br.speed_multiplier < 0 && br.speed_multiplier > -100)
                       || (br.hit_speed_multiplier < 0 && br.hit_speed_multiplier > -100)) {
                flags |= BUFF_STAT_SLOWED;
            }
            ctx->buff_status_flags[bi] = flags;
        }

        ctx->phys = physics_v4::build(*ctx, bin_path);
        return ctx.release();
    } catch (const std::exception& ex) {
        set_last_error(std::string("crsim_v2_tables_load exception: ") + ex.what());
        return nullptr;
    } catch (...) {
        set_last_error("crsim_v2_tables_load unknown exception");
        return nullptr;
    }
}

CRSIM_V2_API int32_t crsim_v2_tables_supports_version(
    const CrSimV2Tables* tables, const char* version, const char* content_sha) {
    return tables && version && content_sha && tables->tables.battle_compatible(version, content_sha);
}

CRSIM_V2_API void crsim_v2_tables_free(CrSimV2Tables* tables) {
    delete tables;
}

CRSIM_V2_API int32_t crsim_v2_tables_num_cards(const CrSimV2Tables* tables) {
    return tables ? static_cast<int32_t>(tables->tables.cards.size()) : 0;
}

CRSIM_V2_API int32_t crsim_v2_tables_num_units(const CrSimV2Tables* tables) {
    return tables ? static_cast<int32_t>(tables->tables.units.size()) : 0;
}

CRSIM_V2_API int32_t crsim_v2_tables_num_projectiles(const CrSimV2Tables* tables) {
    return tables ? static_cast<int32_t>(tables->tables.projectiles.size()) : 0;
}

CRSIM_V2_API int32_t crsim_v2_tables_num_areas(const CrSimV2Tables* tables) {
    return tables ? static_cast<int32_t>(tables->tables.area_effects.size()) : 0;
}

CRSIM_V2_API int32_t crsim_v2_tables_card_is_even_fp(const CrSimV2Tables* tables, int32_t v2_card_id) {
    if (!tables || v2_card_id <= 0 || v2_card_id >= CRSIM_V2_V_CARD) return 0;
    return tables->v2_card_is_even_fp[static_cast<size_t>(v2_card_id)] ? 1 : 0;
}

// ---------------------------------------------------------------------------
// 2. Single-Battle V2 Inspection, Ghost & Zero-Leakage Verification API
// ---------------------------------------------------------------------------
CRSIM_V2_API CrSimV2Battle* crsim_v2_battle_create(const CrSimV2Tables* tables) {
    clear_last_error();
    if (!tables) {
        set_last_error("crsim_v2_battle_create: tables is null");
        return nullptr;
    }
    try {
        auto b = std::make_unique<CrSimV2Battle>();
        b->tables = tables;
        b->engine = std::make_unique<BattleEngine>(tables->tables, tables->compiled);
        b->ghost_scratch[0] = std::make_unique<BattleState>();
        b->ghost_scratch[1] = std::make_unique<BattleState>();
        b->trace = std::make_unique<WorldGhostSnapshot[]>(25);
        b->terminal = std::make_unique<EnvInstanceV2>();
        return b.release();
    } catch (const std::exception& ex) {
        set_last_error(std::string("crsim_v2_battle_create exception: ") + ex.what());
        return nullptr;
    }
}

CRSIM_V2_API void crsim_v2_battle_free(CrSimV2Battle* battle) {
    delete battle;
}

CRSIM_V2_API int32_t crsim_v2_battle_clone_active(const CrSimV2Battle* src, CrSimV2Battle* dst) {
    if (!src || !dst) return -1;
    if (src == dst) return 0;
    std::scoped_lock lock(src->api_mutex, dst->api_mutex);
    src->row.clone_to(dst->row);
    dst->have_terminal = src->have_terminal;
    if (src->have_terminal) src->terminal->clone_to(*dst->terminal);
    dst->has_decks = src->has_decks;
    return 0;
}

CRSIM_V2_API int32_t crsim_v2_battle_init_deck(
    CrSimV2Battle* battle,
    int32_t seed,
    int32_t blue_player_word,
    int32_t red_player_word,
    const CrSimV2DeckSpec* blue_deck,
    const CrSimV2DeckSpec* red_deck) {
    clear_last_error();
    if (!battle || !blue_deck || !red_deck) {
        set_last_error("crsim_v2_battle_init_deck: null argument");
        return -1;
    }
    std::lock_guard<std::mutex> lock(battle->api_mutex);
    std::string err;
    if (!validate_deck_spec(*battle->tables, *blue_deck, err)) {
        set_last_error("crsim_v2_battle_init_deck blue_deck: " + err);
        return -1;
    }
    if (!validate_deck_spec(*battle->tables, *red_deck, err)) {
        set_last_error("crsim_v2_battle_init_deck red_deck: " + err);
        return -1;
    }

    int32_t b_tids[MAX_DECK_SIZE] = {}, r_tids[MAX_DECK_SIZE] = {};
    int32_t b_flags[MAX_DECK_SIZE] = {}, r_flags[MAX_DECK_SIZE] = {};
    int32_t b_sg = -1, r_sg = -1, b_tt = 0, r_tt = 0, b_klvl = 11, r_klvl = 11, b_clvl = 11, r_clvl = 11;
    float b_avg = 0.0f, r_avg = 0.0f;

    prepare_deck_for_engine(*battle->tables, *battle->engine, *blue_deck,
                            b_tids, b_flags, b_sg, b_tt, b_klvl, b_clvl, b_avg);
    prepare_deck_for_engine(*battle->tables, *battle->engine, *red_deck,
                            r_tids, r_flags, r_sg, r_tt, r_klvl, r_clvl, r_avg);

    battle->engine->init_standard_1v1(
        battle->state, seed, blue_player_word, red_player_word,
        b_sg, b_klvl, b_klvl,
        r_sg, r_klvl, r_klvl,
        b_tids, b_flags, MAX_DECK_SIZE,
        r_tids, r_flags, MAX_DECK_SIZE);

    battle->blue_deck = *blue_deck;
    battle->red_deck = *red_deck;
    auto& row = battle->row;
    row.blue_tower_troop_idx = b_tt;
    row.red_tower_troop_idx = r_tt;
    row.blue_card_level = b_clvl;
    row.red_card_level = r_clvl;
    row.blue_deck_avg = b_avg;
    row.red_deck_avg = r_avg;
    row.is_modern_match = blue_deck->is_modern || red_deck->is_modern;
    row.mask_cache.clear();
    row.history.reset(*battle->engine, row.state);
    for (int s = 0; s < 2; ++s) {
        row.causal[s].init(row.state.match.timeline.row.starting_elixir, row.state.match.max_mana);
        row.has_played[s] = false;
        row.first_move_tick[s] = -1;
        row.accepted[s] = 0;
    }
    battle->has_decks = true;
    battle->have_terminal = false;
    return 0;
}

CRSIM_V2_API int32_t crsim_v2_battle_submit_action(
    CrSimV2Battle* battle,
    int32_t side,
    int32_t action_slot,
    int32_t tile_self,
    int32_t* out_refusal) {
    if (!battle || action_slot < 0 || action_slot >= CRSIM_V2_A_SLOTS) return -1;
    std::lock_guard<std::mutex> lock(battle->api_mutex);
    const int32_t s = side & 1;
    battle->row.accepted[s] = action_slot == 0;
    if (action_slot == 0) {
        if (out_refusal) *out_refusal = 0;
        return 0;
    }
    if (action_slot <= CRSIM_V2_N_HAND) {
        int32_t hi = action_slot - 1;
        int32_t t = std::max(0, std::min(CRSIM_V2_N_TILES - 1, tile_self));
        int32_t tx_s = t % CRSIM_V2_GRID_W;
        int32_t ty_s = t / CRSIM_V2_GRID_W;
        int32_t lvl = 11;
        if (battle->has_decks) {
            lvl = (s == 0) ? battle->blue_deck.card_level : battle->red_deck.card_level;
            if (lvl <= 0) lvl = 11;
        }
        PlayerGiving pg = battle->engine->submit_tracked_play(battle->state, s, hi, tx_s, ty_s, lvl);
        battle->row.accepted[s] = pg.given();
        if (pg.given() && !battle->row.has_played[s]) {
            battle->row.first_move_tick[s] = battle->state.tick;
            battle->row.has_played[s] = true;
        }
        if (out_refusal) *out_refusal = static_cast<int32_t>(pg.refusal);
        return pg.given() ? 0 : 1;
    }
    // Ability slots 5..6 -> ability_slot 0..1
    int32_t ab_slot = action_slot - 5;
    int32_t obj_id = battle->engine->champion_unit_id(battle->state, s, ab_slot);
    PlayerGiving pg = battle->engine->submit_tracked_ability(battle->state, s, obj_id);
    battle->row.accepted[s] = pg.given();
    if (out_refusal) *out_refusal = static_cast<int32_t>(pg.refusal);
    return pg.given() ? 0 : 1;
}

CRSIM_V2_API int32_t crsim_v2_battle_step(CrSimV2Battle* battle, int32_t num_ticks) {
    if (!battle || num_ticks < 0) return -1;
    std::lock_guard<std::mutex> lock(battle->api_mutex);
    auto& env = battle->row;
    for (int32_t i = 0; i < num_ticks; ++i) {
        if (battle->engine->is_over(env.state)) break;
        if (battle->have_terminal) {
            if (!safe_engine_step(*battle->engine, env.state, "battle_exit")) return -2;
            continue;
        }
        PublicEventsV4 events(*battle->tables, env.causal, env.history, env.state, *battle->engine);
        if (!safe_engine_step(*battle->engine, env.state, "battle_step", &events)) return -2;
        events.finish(env.state);
        if (env.state.match.ended) {
            env.clone_to(*battle->terminal);
            battle->have_terminal = true;
        }
    }
    return 0;
}

CRSIM_V2_API uint64_t crsim_v2_battle_state_hash(const CrSimV2Battle* battle) {
    if (!battle) return 0ULL;
    std::lock_guard<std::mutex> lock(battle->api_mutex);
    return battle->engine->compute_state_hash(battle->state);
}

CRSIM_V2_API int32_t crsim_v2_battle_is_over(const CrSimV2Battle* battle) {
    if (!battle) return 1;
    std::lock_guard<std::mutex> lock(battle->api_mutex);
    return battle->engine->is_over(battle->state) ? 1 : 0;
}

CRSIM_V2_API int32_t crsim_v2_battle_compute_phys_ghost(
    const CrSimV2Battle* battle,
    int32_t observer_side,
    CrSimV2PhysGhostSummary* out_summary) {
    if (!battle || !out_summary) return -1;
    std::lock_guard<std::mutex> lock(battle->api_mutex);
    const int32_t s = observer_side & 1;
    const BattleState& st = battle->state;
    BattleEngine& eng = *battle->engine;
    BattleState& scratch = *battle->ghost_scratch[0];

    TowerReadout tw{};
    read_detailed_towers(eng, st, tw);
    SelectedArenaEntities sel{};
    select_arena_entities_for_side(st, battle->tables->tables, tw, s, sel);

    const bool obs_has_pend = has_unexecuted_cmd_for_side(st, s);
    const bool opp_has_pend = has_unexecuted_cmd_for_side(st, 1 - s);
    const bool scrub_both = !obs_has_pend;
    const bool shared_opt = (!obs_has_pend && !opp_has_pend);

    WorldPhysGhostRollout wg;
    run_phys_ghost_rollout(*battle->tables, eng, st, scratch, tw, s, scrub_both, shared_opt, wg);
    project_world_ghost_to_summary(wg, sel, s, *out_summary);
    return 0;
}

CRSIM_V2_API int32_t crsim_v2_battle_compute_ability_ghost(
    const CrSimV2Battle* battle,
    int32_t observer_side,
    int32_t ability_slot,
    CrSimV2AbilityGhostResult* out_result) {
    if (!battle || !out_result || ability_slot < 0 || ability_slot >= CRSIM_V2_N_ABILITY) return -1;
    std::lock_guard<std::mutex> lock(battle->api_mutex);
    const int32_t s = observer_side & 1;
    const BattleState& st = battle->state;
    BattleEngine& eng = *battle->engine;
    BattleState& base_scratch = *battle->ghost_scratch[0];
    BattleState& ab_scratch   = *battle->ghost_scratch[1];

    *out_result = CrSimV2AbilityGhostResult{};
    out_result->ability_slot = ability_slot;

    int32_t obj_id = eng.champion_unit_id(st, s, ability_slot);
    if (obj_id == INVALID_ENTITY_ID) return 0;
    PlayerGiving chk = eng.try_ability(st, s, obj_id);
    if (!chk.given()) return 0;

    // Run sanitized baseline +30t
    sanitize_for_public_ghost(st, base_scratch, s, /*scrub_both_sides=*/false);
    for (int32_t step = 1; step <= CRSIM_V2_ABILITY_GHOST_T; ++step) {
        if (eng.is_over(base_scratch) || base_scratch.match.ended) break;
        if (!safe_engine_step(eng, base_scratch, "battle_ability_base")) break;
    }
    GhostAbilityBaseline30 base30{};
    capture_ability_baseline_30(base_scratch, battle->tables->tables, base30);

    compute_ability_ghost_core(*battle->tables, eng, st, ab_scratch, s, ability_slot, base30, *out_result);
    return 0;
}

CRSIM_V2_API int32_t crsim_v2_battle_debug_perturb_private_state(
    CrSimV2Battle* battle,
    int32_t target_side,
    int32_t new_elixir_units,
    int32_t new_rng_state,
    int32_t inject_hidden_play_slot,
    int32_t inject_hidden_tile_self) {
    if (!battle) return -1;
    std::lock_guard<std::mutex> lock(battle->api_mutex);
    BattleState& st = battle->state;
    if (!st.has_match) return -1;
    const int32_t ts = target_side & 1;
    MatchSide& ms = st.match.sides[ts];

    // 1. Permute hidden hand & queue order of target_side
    if (ms.deck_size >= 4) {
        int32_t tmp = ms.hand.slots[0];
        ms.hand.slots[0] = ms.hand.slots[1];
        ms.hand.slots[1] = ms.hand.slots[2];
        ms.hand.slots[2] = ms.hand.slots[3];
        ms.hand.slots[3] = tmp;
    }
    if (ms.hand.queue_size >= 2) {
        std::swap(ms.hand.queue[0], ms.hand.queue[ms.hand.queue_size - 1]);
    }

    // 2. Mutate hidden elixir & RNG state
    const int32_t cap = st.match.max_mana * ELIXIR_SCALE;
    ms.elixir = std::max(0, std::min(cap, new_elixir_units));
    st.rng.state = new_rng_state;

    // 3. Optionally inject a hidden unexecuted command into target_side's command queue
    if (inject_hidden_play_slot >= 0 && inject_hidden_play_slot < HAND_SLOTS) {
        int32_t t = std::max(0, std::min(CRSIM_V2_N_TILES - 1, inject_hidden_tile_self));
        int32_t tx_s = t % CRSIM_V2_GRID_W;
        int32_t ty_s = t / CRSIM_V2_GRID_W;
        int32_t lvl = 11;
        if (battle->has_decks) {
            lvl = (ts == 0) ? battle->blue_deck.card_level : battle->red_deck.card_level;
            if (lvl <= 0) lvl = 11;
        }
        PlayerGiving pg = battle->engine->submit_tracked_play(st, ts, inject_hidden_play_slot, tx_s, ty_s, lvl);
        if (!pg.given()) {
            // Try first legal tile if requested tile was blocked
            uint8_t mask[CRSIM_V2_N_TILES] = {};
            if (battle->engine->legal_tile_mask(st, ts, inject_hidden_play_slot, mask, true, lvl)) {
                for (int32_t k = 0; k < CRSIM_V2_N_TILES; ++k) {
                    if (mask[k]) {
                        pg = battle->engine->submit_tracked_play(st, ts, inject_hidden_play_slot,
                                                                 k % CRSIM_V2_GRID_W, k / CRSIM_V2_GRID_W, lvl);
                        if (pg.given()) break;
                    }
                }
            }
        }
        if (!pg.given()) {
            // Fallback: directly queue an unexecuted hidden PLAY_CARD command so the test always tests scrubbing
            int32_t didx = ms.hand.slots[inject_hidden_play_slot];
            if (didx >= 0 && didx < ms.deck_size) {
                int32_t cid = ms.deck[didx].card_id;
                int32_t wx = 0, wy = 0;
                world_units_to_self_units(ts, tx_s * 1000 + 500, ty_s * 1000 + 500, wx, wy);
                int32_t gtick = std::max(1, st.tick);
                battle->engine->queue_play(st, gtick, gtick + st.command_delay_ticks, ts, cid, lvl, wx, wy);
            }
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 3. Multi-Threaded Zero-Copy Batched VecEnv V2 API (up to 128 threads)
// ---------------------------------------------------------------------------
CRSIM_V2_API CrSimV2VecEnv* crsim_v2_vecenv_create(
    const CrSimV2Tables* tables,
    const CrSimV2VecEnvConfig* cfg) {
    clear_last_error();
    if (!tables || !cfg) {
        set_last_error("crsim_v2_vecenv_create: tables or cfg is null");
        return nullptr;
    }
    int32_t decision = cfg->decision_ticks, delay = COMMAND_DELAY_TICKS, opening = 0;
    if (decision == CRSIM_VEC_CONFIG_EXT_MAGIC) {
        const auto* ext = reinterpret_cast<const CrSimV2VecEnvConfigExt*>(cfg);
        const bool v1 = ext->version == 1 && ext->struct_size == sizeof(*ext);
        const bool v2 = ext->version == 2 && ext->struct_size == sizeof(VecOpeningConfig);
        if ((!v1 && !v2) || (ext->command_delay_ticks != 20 && ext->command_delay_ticks != 25)) {
            set_last_error("crsim_v2_vecenv_create: unsupported extended config");
            return nullptr;
        }
        decision = ext->decision_ticks;
        delay = ext->command_delay_ticks;
        if (v2) {
            opening = reinterpret_cast<const VecOpeningConfig*>(cfg)->opening_ticks;
            if (opening != 80 || decision != 5 || delay != 20) {
                set_last_error("crsim_v2_vecenv_create: unsupported opening");
                return nullptr;
            }
        }
    }
    if (cfg->num_envs <= 0 || decision <= 0) {
        set_last_error("crsim_v2_vecenv_create: num_envs and decision_ticks must be > 0");
        return nullptr;
    }
    if (cfg->num_threads < 1 || cfg->num_threads > CRSIM_MAX_VECENV_THREADS_V2) {
        set_last_error("crsim_v2_vecenv_create: num_threads must be in [1, 128]");
        return nullptr;
    }
    try {
        auto vec = std::make_unique<CrSimV2VecEnv>();
        vec->tables = tables;
        vec->cfg = *cfg;
        vec->num_envs = cfg->num_envs;
        vec->num_threads = std::min(cfg->num_threads, cfg->num_envs);
        vec->decision_ticks = vec->cfg.decision_ticks = decision;
        vec->command_delay_ticks = delay;
        vec->opening_ticks = opening;
        vec->base_seed = cfg->seed;
        vec->envs.resize(static_cast<size_t>(cfg->num_envs));
        vec->clone_seen.resize(vec->envs.size());
        vec->stats_v4.resize(vec->envs.size());

        // Per-worker independent BattleEngine + pre-allocated ghost_scratch[2] (0-alloc in step!)
        vec->workspaces.resize(static_cast<size_t>(vec->num_threads));
        for (int32_t t = 0; t < vec->num_threads; ++t) {
            vec->workspaces[static_cast<size_t>(t)].engine =
                std::make_unique<BattleEngine>(tables->tables, tables->compiled);
            vec->workspaces[static_cast<size_t>(t)].ghost_scratch[0] = std::make_unique<BattleState>();
            vec->workspaces[static_cast<size_t>(t)].ghost_scratch[1] = std::make_unique<BattleState>();
            vec->workspaces[static_cast<size_t>(t)].trace = std::make_unique<WorldGhostSnapshot[]>(25);
        }

        vec->workers.reserve(static_cast<size_t>(std::max(0, vec->num_threads - 1)));
        for (int32_t t = 1; t < vec->num_threads; ++t) {
            vec->workers.emplace_back([v = vec.get(), t]() { v->worker_loop(t); });
        }
        return vec.release();
    } catch (const std::exception& ex) {
        set_last_error(std::string("crsim_v2_vecenv_create exception: ") + ex.what());
        return nullptr;
    }
}

CRSIM_V2_API void crsim_v2_vecenv_free(CrSimV2VecEnv* vec) {
    if (!vec) return;
    delete vec;
}

CRSIM_V2_API int32_t crsim_v2_vecenv_clone_rows(
    const CrSimV2VecEnv* src,
    CrSimV2VecEnv* dst,
    const int32_t* source_indices,
    const int32_t* dest_indices,
    int32_t count) {
    clear_last_error();
    if (!src || !dst || src == dst || count < 0 || count > dst->num_envs ||
        (count > 0 && (!source_indices || !dest_indices))) {
        set_last_error("crsim_v2_vecenv_clone_rows: invalid handles, count or indices");
        return -1;
    }
    // Fail fast on overlapping native calls, including single-threaded steps.
    // The Python caller additionally checks for submitted but unconsumed jobs.
    std::unique_lock<std::mutex> src_lock(src->api_mutex, std::try_to_lock);
    std::unique_lock<std::mutex> dst_lock(dst->api_mutex, std::try_to_lock);
    if (!src_lock || !dst_lock) {
        set_last_error("crsim_v2_vecenv_clone_rows: source or destination is busy");
        return -2;
    }
    if (src->tables != dst->tables || src->decision_ticks != dst->decision_ticks ||
        src->command_delay_ticks != dst->command_delay_ticks || src->opening_ticks != dst->opening_ticks ||
        src->legacy_teacher != dst->legacy_teacher ||
        src->ghost_horizon != dst->ghost_horizon || src->idle_mode != dst->idle_mode ||
        src->cfg.enable_phys_ghost != dst->cfg.enable_phys_ghost ||
        src->cfg.enable_ability_ghost != dst->cfg.enable_ability_ghost ||
        src->cfg.enable_god_ghost != dst->cfg.enable_god_ghost ||
        src->cfg.enable_shared_ghost != dst->cfg.enable_shared_ghost) {
        set_last_error("crsim_v2_vecenv_clone_rows: tables or decision/ghost settings differ");
        return -1;
    }
    std::fill(dst->clone_seen.begin(), dst->clone_seen.end(), uint8_t{0});
    for (int32_t i = 0; i < count; ++i) {
        const int32_t s = source_indices[i], d = dest_indices[i];
        if (s < 0 || s >= src->num_envs || d < 0 || d >= dst->num_envs) {
            set_last_error("crsim_v2_vecenv_clone_rows: row index out of range");
            return -1;
        }
        if (dst->clone_seen[d]) {
            set_last_error("crsim_v2_vecenv_clone_rows: duplicate destination index");
            return -1;
        }
        if (!src->envs[s].state.has_match) {
            set_last_error("crsim_v2_vecenv_clone_rows: source row has not been reset");
            return -3;
        }
        dst->clone_seen[d] = 1;
    }
    for (int32_t i = 0; i < count; ++i) {
        src->envs[source_indices[i]].clone_to(dst->envs[dest_indices[i]]);
    }
    return 0;
}

CRSIM_V2_API int32_t crsim_v2_vecenv_set_deck_pool(
    CrSimV2VecEnv* vec,
    const CrSimV2DeckSpec* decks,
    int32_t num_decks) {
    clear_last_error();
    if (!vec || !decks || num_decks <= 0) {
        set_last_error("crsim_v2_vecenv_set_deck_pool: invalid args");
        return -1;
    }
    std::string err;
    for (int32_t i = 0; i < num_decks; ++i) {
        if (!validate_deck_spec(*vec->tables, decks[i], err)) {
            set_last_error("crsim_v2_vecenv_set_deck_pool deck[" + std::to_string(i) + "]: " + err);
            return -1;
        }
    }
    std::lock_guard<std::mutex> lock(vec->api_mutex);
    auto pool = std::make_shared<const DeckPoolV2>(decks, decks + num_decks);
    for (auto& env : vec->envs) env.deck_pool = pool;
    return 0;
}

CRSIM_V2_API int32_t crsim_v2_vecenv_set_env_decks(
    CrSimV2VecEnv* vec,
    int32_t env_idx,
    const CrSimV2DeckSpec* blue_deck,
    const CrSimV2DeckSpec* red_deck) {
    clear_last_error();
    if (!vec || env_idx < 0 || env_idx >= vec->num_envs || !blue_deck || !red_deck) {
        set_last_error("crsim_v2_vecenv_set_env_decks: invalid args");
        return -1;
    }
    std::string err;
    if (!validate_deck_spec(*vec->tables, *blue_deck, err)) {
        set_last_error("crsim_v2_vecenv_set_env_decks blue: " + err);
        return -1;
    }
    if (!validate_deck_spec(*vec->tables, *red_deck, err)) {
        set_last_error("crsim_v2_vecenv_set_env_decks red: " + err);
        return -1;
    }
    std::lock_guard<std::mutex> lock(vec->api_mutex);
    EnvInstanceV2& env = vec->envs[static_cast<size_t>(env_idx)];
    env.override_blue_deck = *blue_deck;
    env.override_red_deck = *red_deck;
    env.has_override_decks = true;
    return 0;
}

CRSIM_V2_API int32_t crsim_v2_vecenv_set_env_decks_batch(
    CrSimV2VecEnv* vec,
    const uint8_t* env_mask,
    const CrSimV2DeckSpec* blue_decks,
    const CrSimV2DeckSpec* red_decks) {
    clear_last_error();
    if (!vec || !blue_decks || !red_decks) {
        set_last_error("crsim_v2_vecenv_set_env_decks_batch: invalid args");
        return -1;
    }
    std::string err;
    for (int32_t i = 0; i < vec->num_envs; ++i) {
        if (env_mask && env_mask[i] == 0) continue;
        if (!validate_deck_spec(*vec->tables, blue_decks[i], err)) {
            set_last_error("crsim_v2_vecenv_set_env_decks_batch blue[" + std::to_string(i) + "]: " + err);
            return -1;
        }
        if (!validate_deck_spec(*vec->tables, red_decks[i], err)) {
            set_last_error("crsim_v2_vecenv_set_env_decks_batch red[" + std::to_string(i) + "]: " + err);
            return -1;
        }
    }
    std::lock_guard<std::mutex> lock(vec->api_mutex);
    for (int32_t i = 0; i < vec->num_envs; ++i) {
        if (env_mask && env_mask[i] == 0) continue;
        EnvInstanceV2& env = vec->envs[static_cast<size_t>(i)];
        env.override_blue_deck = blue_decks[i];
        env.override_red_deck = red_decks[i];
        env.has_override_decks = true;
    }
    return 0;
}

CRSIM_V2_API int32_t crsim_v2_vecenv_clear_env_deck_overrides(
    CrSimV2VecEnv* vec,
    const uint8_t* env_mask) {
    if (!vec) return -1;
    std::lock_guard<std::mutex> lock(vec->api_mutex);
    for (int32_t i = 0; i < vec->num_envs; ++i) {
        if (env_mask && env_mask[i] == 0) continue;
        vec->envs[static_cast<size_t>(i)].has_override_decks = false;
    }
    return 0;
}

CRSIM_V2_API int32_t crsim_v2_vecenv_set_env_next_seed(
    CrSimV2VecEnv* vec,
    int32_t env_idx,
    uint64_t pair_seed,
    int32_t swap_player_words) {
    if (!vec || env_idx < 0 || env_idx >= vec->num_envs) return -1;
    std::lock_guard<std::mutex> lock(vec->api_mutex);
    EnvInstanceV2& env = vec->envs[static_cast<size_t>(env_idx)];
    env.override_pair_seed = pair_seed;
    env.override_swap_player_words = (swap_player_words != 0);
    env.has_override_seed = true;
    return 0;
}

CRSIM_V2_API int32_t crsim_v2_vecenv_reset_all(
    CrSimV2VecEnv* vec,
    uint64_t seed,
    const CrSimV2SideObsBuffers* blue_obs,
    const CrSimV2SideObsBuffers* red_obs,
    const CrSimV2StepMetaBuffers* meta) {
    if (!vec) return -1;
    std::lock_guard<std::mutex> lock(vec->api_mutex);
    vec->base_seed = seed;
    vec->current_job = CrSimV2VecEnv::JobKind::RESET;
    vec->job_reset_mask = nullptr;
    vec->job_reset_reseed = true;
    vec->job_blue_obs = blue_obs;
    vec->job_red_obs = red_obs;
    vec->job_meta = meta;
    return vec->dispatch_and_wait();
}

CRSIM_V2_API int32_t crsim_v2_vecenv_reset_masked(
    CrSimV2VecEnv* vec,
    const uint8_t* env_mask,
    const CrSimV2SideObsBuffers* blue_obs,
    const CrSimV2SideObsBuffers* red_obs,
    const CrSimV2StepMetaBuffers* meta) {
    if (!vec) return -1;
    std::lock_guard<std::mutex> lock(vec->api_mutex);
    vec->current_job = CrSimV2VecEnv::JobKind::RESET;
    vec->job_reset_mask = env_mask;
    vec->job_reset_reseed = false;
    vec->job_blue_obs = blue_obs;
    vec->job_red_obs = red_obs;
    vec->job_meta = meta;
    return vec->dispatch_and_wait();
}

CRSIM_V2_API int32_t crsim_v2_vecenv_step_batch(
    CrSimV2VecEnv* vec,
    const int32_t* blue_action_slot,
    const int32_t* blue_tile,
    const int32_t* red_action_slot,
    const int32_t* red_tile,
    const CrSimV2SideObsBuffers* blue_obs,
    const CrSimV2SideObsBuffers* red_obs,
    const CrSimV2StepMetaBuffers* meta) {
    if (!vec) return -1;
    std::lock_guard<std::mutex> lock(vec->api_mutex);
    vec->current_job = CrSimV2VecEnv::JobKind::STEP;
    vec->job_blue_slot = blue_action_slot;
    vec->job_blue_tile = blue_tile;
    vec->job_red_slot = red_action_slot;
    vec->job_red_tile = red_tile;
    vec->job_blue_obs = blue_obs;
    vec->job_red_obs = red_obs;
    vec->job_meta = meta;
    return vec->dispatch_and_wait();
}

CRSIM_V2_API uint64_t crsim_v2_vecenv_get_env_state_hash(
    const CrSimV2VecEnv* vec,
    int32_t env_idx) {
    if (!vec || env_idx < 0 || env_idx >= vec->num_envs) return 0ULL;
    std::lock_guard<std::mutex> lock(vec->api_mutex);
    return vec->workspaces[0].engine->compute_state_hash(vec->envs[static_cast<size_t>(env_idx)].state);
}

CRSIM_V2_API int32_t crsim_v2_query_obs_v4(
    uint32_t* major, uint32_t* minor, uint32_t* stride, uint8_t sha[32]) {
    clear_last_error();
    if (!major || !minor || !stride || !sha) return fail_v4(-1, "missing V4 query output");
    SpansV4 spans;
    if (!spans.add(major,1) || !spans.add(minor,1) || !spans.add(stride,1) || !spans.add(sha,32))
        return fail_v4(-3, "invalid V4 query output span");
    *major = CRSIM_V4_SCHEMA_MAJOR;
    *minor = CRSIM_V4_SCHEMA_MINOR;
    *stride = CRSIM_V4_STRIDE_U32;
    physics_v4::schema_sha256(sha);
    return 0;
}

CRSIM_V2_API int32_t crsim_v2_static_tables_v4(
    const CrSimV2Tables* tables, float* dst, uint64_t count, uint8_t sha[32]) {
    return table_v4(tables, dst, count, sha, false);
}

CRSIM_V2_API int32_t crsim_v2_card_desc_v4(
    const CrSimV2Tables* tables, float* dst, uint64_t count, uint8_t sha[32]) {
    return table_v4(tables, dst, count, sha, true);
}

CRSIM_V2_API int32_t crsim_v2_vecenv_pack_v4(CrSimV2VecEnv* vec, const CrSimV4Out* out) {
    return dispatch_v4(vec, out, false, false);
}

CRSIM_V2_API int32_t crsim_v2_vecenv_step_v4(
    CrSimV2VecEnv* vec, const int32_t* bs, const int32_t* bt,
    const int32_t* rs, const int32_t* rt,
    const CrSimV2StepMetaBuffers* meta, const CrSimV4Out* out) {
    return dispatch_v4(vec, out, true, false, meta, bs, bt, rs, rt);
}

CRSIM_V2_API int32_t crsim_v2_vecenv_oracle_h2c(CrSimV2VecEnv* vec, const CrSimV4Out* out) {
    return dispatch_v4(vec, out, false, true);
}

CRSIM_V2_API int32_t crsim_v2_battle_extract_obs_v4_public(
    const CrSimV2Battle* b, int32_t side, int32_t horizon, int32_t idle,
    uint32_t* w, uint32_t* oracle, uint8_t* fault) {
    clear_last_error();
    if (!b || !w || !oracle || !fault || unsigned(side) > 1 || unsigned(idle) > 2 ||
        (horizon != 0 && horizon != 20 && horizon != 60 && horizon != 80 && horizon != 120))
        return fail_v4(-1, "invalid public observation arguments");
    SpansV4 spans;
    if (!spans.add(w,core_v4,64) || !spans.add(oracle,dense_v4,64) || !spans.add(fault,1))
        return fail_v4(-3, "invalid public observation span");
    try {
        std::unique_lock<std::mutex> lock(b->api_mutex, std::try_to_lock);
        if (!lock) return fail_v4(-2,"battle handle busy");
        if (!b->has_decks || !b->state.has_match || !b->tables->phys ||
            !level_v4(b->blue_deck) || !level_v4(b->red_deck))
            return fail_v4(-4,"V4 needs an initialized tournament-level battle");
        auto& row = b->have_terminal ? *b->terminal : b->row;
        BoardV4 board(*b->engine, row.state);
        SeatV4 v{*b->tables, *b->engine, row, *b->ghost_scratch[1], side,
                 board.tw, board.masks, board.mask_n, board.topo_hash, nullptr, nullptr,
                 horizon > 0, false, false, horizon, idle, w};
        RowStatsV4 stats;
        write_seat_v4(v, *b->ghost_scratch[0], b->trace.get(), oracle, stats, false, nullptr);
        *fault = stats.fault;
        return 0;
    } catch (...) {
        init_v4(w, oracle);
        *fault = 2;
        return fail_v4(-4, "public observation failed");
    }
}

} // extern "C"

#ifdef CRSIM_V4_PROBE_HELPER
#include "collect_probe_v4.hpp"
#endif
