// Lightweight POD mechanism & action coverage statistics for differential parity fuzzing.
// Kept outside BattleState (optional pointer on BattleEngine) so BattleState remains
// trivially_copyable and normal stepping incurs zero overhead when cov == nullptr.
#pragma once

#include <cstdint>
#include <cstring>
#include <type_traits>

namespace crsim {

inline constexpr int32_t COV_MAX_ACTION_CLASSES = 128;
inline constexpr int32_t COV_MAX_BUFF_ROWS      = 320;
inline constexpr int32_t COV_MAX_CARDS          = 400;
inline constexpr int32_t COV_MAX_UNITS          = 800;

struct CoverageStats {
    // Per-table / per-class hit counters
    uint64_t action_class_hits[COV_MAX_ACTION_CLASSES] = {};
    uint64_t buff_row_hits[COV_MAX_BUFF_ROWS] = {};
    uint64_t card_played_hits[COV_MAX_CARDS] = {};
    uint64_t unit_spawned_hits[COV_MAX_UNITS] = {};

    // Special phase & mechanic counters (19 tracked mechanics)
    uint64_t evo_card_played = 0;
    uint64_t hero_card_played = 0;
    uint64_t hero_or_champion_ability_used = 0;
    uint64_t overtime_entered = 0;
    uint64_t sudden_death_win = 0;
    uint64_t tiebreaker_entered = 0;
    uint64_t princess_tower_destroyed = 0;
    uint64_t king_tower_activated_early = 0;
    uint64_t king_tower_destroyed = 0;
    uint64_t pocket_play = 0;
    uint64_t clone_triggered = 0;
    uint64_t projectile_deflected = 0;
    uint64_t reflected_damage_hit = 0;
    uint64_t knockback_applied = 0;
    uint64_t pull_applied = 0;
    uint64_t death_spawn_triggered = 0;
    uint64_t shield_absorbed = 0;
    uint64_t building_decay_death = 0;
    uint64_t rider_spawned = 0;

    void reset() noexcept {
        std::memset(this, 0, sizeof(CoverageStats));
    }

    void merge(const CoverageStats& other) noexcept {
        for (int32_t i = 0; i < COV_MAX_ACTION_CLASSES; ++i) action_class_hits[i] += other.action_class_hits[i];
        for (int32_t i = 0; i < COV_MAX_BUFF_ROWS; ++i) buff_row_hits[i] += other.buff_row_hits[i];
        for (int32_t i = 0; i < COV_MAX_CARDS; ++i) card_played_hits[i] += other.card_played_hits[i];
        for (int32_t i = 0; i < COV_MAX_UNITS; ++i) unit_spawned_hits[i] += other.unit_spawned_hits[i];

        evo_card_played += other.evo_card_played;
        hero_card_played += other.hero_card_played;
        hero_or_champion_ability_used += other.hero_or_champion_ability_used;
        overtime_entered += other.overtime_entered;
        sudden_death_win += other.sudden_death_win;
        tiebreaker_entered += other.tiebreaker_entered;
        princess_tower_destroyed += other.princess_tower_destroyed;
        king_tower_activated_early += other.king_tower_activated_early;
        king_tower_destroyed += other.king_tower_destroyed;
        pocket_play += other.pocket_play;
        clone_triggered += other.clone_triggered;
        projectile_deflected += other.projectile_deflected;
        reflected_damage_hit += other.reflected_damage_hit;
        knockback_applied += other.knockback_applied;
        pull_applied += other.pull_applied;
        death_spawn_triggered += other.death_spawn_triggered;
        shield_absorbed += other.shield_absorbed;
        building_decay_death += other.building_decay_death;
        rider_spawned += other.rider_spawned;
    }

    inline void hit_action_class(int32_t class_type) noexcept {
        if (class_type >= 0 && class_type < COV_MAX_ACTION_CLASSES) {
            ++action_class_hits[class_type];
        }
    }
    inline void hit_buff_row(int32_t buff_id) noexcept {
        if (buff_id >= 0 && buff_id < COV_MAX_BUFF_ROWS) {
            ++buff_row_hits[buff_id];
        }
    }
    inline void hit_card_played(int32_t card_id) noexcept {
        if (card_id >= 0 && card_id < COV_MAX_CARDS) {
            ++card_played_hits[card_id];
        }
    }
    inline void hit_unit_spawned(int32_t unit_id) noexcept {
        if (unit_id >= 0 && unit_id < COV_MAX_UNITS) {
            ++unit_spawned_hits[unit_id];
        }
    }
};
static_assert(std::is_trivially_copyable_v<CoverageStats>, "CoverageStats must be trivially copyable POD");

} // namespace crsim
