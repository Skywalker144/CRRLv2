// Shared header for Batch B Action Host Extension Table & Specialty Hooks
// Ported from crforge @ c82e2d0f (https://github.com/voonhous/crforge)
#pragma once

#include "crsim/actions_runtime.hpp"

#include <cstdint>
#include <type_traits>

namespace crsim {

// ============================================================================
// Batch B Host Extension Table (bound via ActionHostOps::batch_b_ctx)
// Zero virtuals, trivially copyable POD C-callback table.
// BattleWorld (or tests) populates this struct and assigns its address to
// ActionHostOps::batch_b_ctx. Any nullptr callback is safely no-op / fallback.
// ============================================================================

inline constexpr uint32_t ACTION_BATCH_B_HOST_MAGIC = 0x43524242u; // "CRBB"

// Zero-alloc POD capture run backing pool (CaptureRun.java:72-76 @ c82e2d0f).
// Replaces the 6-cap/4-claim inline ActionInstance payload cap so Evo Snowball can capture swarms faithfully.
struct CapturePoolSlot {
    static constexpr int32_t MAX_CAP = 32;
    static constexpr int32_t MAX_LEN = 32;
    static constexpr int32_t MAX_CLM = 32;

    int32_t hit_timer_ms = 0;
    int32_t cooldown_ms = 0;
    int32_t cap_count = 0;
    int32_t len_count = 0;
    int32_t claimed_count = 0;
    int32_t complete_count = 0;
    uint8_t in_use = 0;
    uint8_t pad[3] = {};
    int32_t captured[MAX_CAP] = {};
    int32_t times_ms[MAX_CAP] = {};
    int32_t lengths[MAX_LEN] = {};
    int32_t claimed[MAX_CLM] = {};
    int32_t complete_ids[MAX_CAP] = {};
};
static_assert(std::is_trivially_copyable_v<CapturePoolSlot>, "CapturePoolSlot must be POD");

struct CapturePool {
    static constexpr int32_t MAX_SLOTS = 4;
    CapturePoolSlot slots[MAX_SLOTS] = {};

    int32_t alloc() noexcept {
        for (int32_t i = 0; i < MAX_SLOTS; ++i) {
            if (!slots[i].in_use) {
                slots[i] = CapturePoolSlot{};
                slots[i].in_use = 1;
                return i;
            }
        }
        return -1;
    }

    void release(int32_t idx) noexcept {
        if (idx >= 0 && idx < MAX_SLOTS) {
            slots[idx].in_use = 0;
        }
    }
};
static_assert(std::is_trivially_copyable_v<CapturePool>, "CapturePool must be POD");

struct ActionBatchBHostOps {
    uint32_t magic = ACTION_BATCH_B_HOST_MAGIC;
    uint32_t struct_size = sizeof(ActionBatchBHostOps);

    // [A] TargetLocks & Spatial Queries
    bool (*lock_request)(
        void* ctx, int32_t owner_id, int32_t target_id,
        int32_t channel, int32_t priority, int32_t flags, int32_t timeout_ms) = nullptr;
    bool (*lock_claim)(void* ctx, int32_t owner_id, int32_t target_id, int32_t channel) = nullptr;
    void (*lock_release)(void* ctx, int32_t owner_id, int32_t target_id, int32_t channel) = nullptr;
    bool (*lock_held_by_other)(void* ctx, int32_t owner_id, int32_t target_id, int32_t channel) = nullptr;

    int32_t (*query_circle)(
        void* ctx, int32_t asker_id, int32_t cx, int32_t cy, int32_t radius,
        int32_t filter_id, bool centre_only, int32_t* out_ids, int32_t max_out) = nullptr;
    int32_t (*query_box)(
        void* ctx, int32_t asker_id, int32_t half_w, int32_t half_h, int32_t min_range,
        int32_t filter_id, int32_t* out_ids, int32_t max_out) = nullptr;
    int32_t (*query_segment)(
        void* ctx, int32_t asker_id, int32_t ax, int32_t ay, int32_t bx, int32_t by,
        int32_t width, int32_t filter_id, int32_t* out_ids, int32_t max_out) = nullptr;

    // [B] Extended Entity & World Queries
    int32_t (*arena_tile_height)(void* ctx) = nullptr;
    int32_t (*entity_z)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_height_offset)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_dir_x)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_dir_y)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_radius)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_unit_id)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_rarity_id)(void* ctx, int32_t entity_id) = nullptr;
    StringId (*entity_row_name_sid)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_atk_seq_index)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_attack_timer_ms)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_loaded_ms)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_hit_speed_ms)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_deploy_countdown_ms)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_dash_windup_ms)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_pending_damage)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_const_priority)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_reference_id)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_parent_id)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_creator_id)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_follow_id)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_chain_peer_id)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_flying_height_override)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_is_building)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_is_crown_tower)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_is_projectile)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_is_clone)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_layer_air)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_layer_hovering)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_underground)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_hidden)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_invisible)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_untouchable)(void* ctx, int32_t entity_id, bool ignore_hidden) = nullptr;
    bool (*entity_movement_on)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_mega_minion_movement_allowed)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_reference_locked_by_buff)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_buff_count)(void* ctx, int32_t entity_id, int32_t buff_id) = nullptr;
    int32_t (*entity_buff_first_remaining_ms)(void* ctx, int32_t entity_id, int32_t buff_id) = nullptr;
    int32_t (*entity_sight_range)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_attack_range)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_min_range)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_validates_target)(void* ctx, int32_t owner_id, int32_t target_id, bool take_mode) = nullptr;
    bool (*entity_shared_validates_target)(void* ctx, int32_t owner_id, int32_t target_id) = nullptr;
    bool (*entity_in_row_reach)(void* ctx, int32_t owner_id, int32_t target_id) = nullptr;
    bool (*entity_reference_in_range)(void* ctx, int32_t owner_id, int32_t target_id) = nullptr;
    int32_t (*entity_ability_cooldown_ms)(void* ctx, int32_t entity_id) = nullptr;
    bool (*entity_ability_pending)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_ability_warning_countdown)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*entity_projectile_deflections)(void* ctx, int32_t proj_id) = nullptr;
    int32_t (*entity_projectile_owner_id)(void* ctx, int32_t proj_id) = nullptr;
    bool (*entity_projectile_aim)(void* ctx, int32_t proj_id, int32_t* out_x, int32_t* out_y, int32_t* out_z) = nullptr;
    int32_t (*entity_projectile_start_x)(void* ctx, int32_t proj_id) = nullptr;
    int32_t (*entity_projectile_start_y)(void* ctx, int32_t proj_id) = nullptr;
    int32_t (*entity_projectile_pingpong_time_ms)(void* ctx, int32_t proj_id) = nullptr;
    int32_t (*entity_projectile_row_id)(void* ctx, int32_t proj_id) = nullptr;
    int32_t (*side_princess_towers)(void* ctx, int32_t side, int32_t* out_ids, int32_t max_out) = nullptr;
    int32_t (*side_king_tower)(void* ctx, int32_t side) = nullptr;
    bool (*tower_throw_allowed)(
        void* ctx, int32_t tower_id, int32_t wait_after_atk_ms, int32_t delay_threshold_ms) = nullptr;
    int32_t (*next_hit_id)(void* ctx) = nullptr;
    bool (*tether_scaled_by_followed)(void* ctx) = nullptr;

    // [C] Extended Entity Mutations
    void (*set_position)(void* ctx, int32_t entity_id, int32_t x, int32_t y, int32_t z, bool warp) = nullptr;
    void (*set_facing)(void* ctx, int32_t entity_id, int32_t dir_x, int32_t dir_y) = nullptr;
    void (*face_toward)(void* ctx, int32_t entity_id, int32_t tx, int32_t ty) = nullptr;
    void (*request_state)(void* ctx, int32_t entity_id, int32_t state) = nullptr;
    void (*set_deploy_countdown)(void* ctx, int32_t entity_id, int32_t ms, bool enter_deploying) = nullptr;
    void (*cut_deploy)(void* ctx, int32_t entity_id) = nullptr;
    void (*switch_movement)(void* ctx, int32_t entity_id, bool on) = nullptr;
    void (*set_flying_height_override)(void* ctx, int32_t entity_id, int32_t height) = nullptr;
    void (*set_pending_flags)(void* ctx, int32_t entity_id, TagMask mask) = nullptr;
    void (*raise_warp_tags)(void* ctx, int32_t entity_id, TagMask mask) = nullptr;
    void (*start_spawn_immunity)(void* ctx, int32_t entity_id) = nullptr;
    void (*set_retarget_cooldown)(void* ctx, int32_t entity_id, int32_t ms) = nullptr;
    void (*set_reference)(
        void* ctx, int32_t entity_id, int32_t target_id,
        bool refresh, bool keep_windup, bool skip_recheck, bool drop_raw) = nullptr;
    void (*mark_target)(void* ctx, int32_t entity_id, int32_t target_id, int32_t priority) = nullptr;
    void (*dash_onto)(void* ctx, int32_t entity_id, int32_t target_id) = nullptr;
    void (*charge_to)(void* ctx, int32_t entity_id, int32_t x, int32_t y) = nullptr;
    void (*reset_pending_damage_at_warp)(void* ctx, int32_t entity_id) = nullptr;
    void (*remove_buff_row)(void* ctx, int32_t entity_id, int32_t buff_id) = nullptr;
    void (*clear_attack_and_no_pushback)(void* ctx, int32_t entity_id) = nullptr;
    int32_t (*push_entry)(
        void* ctx, int32_t target_id, int32_t from_x, int32_t from_y,
        int32_t strength, bool forced, bool proportional, bool reset_if_stronger, bool continuous) = nullptr;
    void (*release_projectile)(void* ctx, int32_t proj_id) = nullptr;
    void (*end_area_effect)(void* ctx, int32_t aoe_id, bool zero_countdown_only) = nullptr;
    void (*turn_over_unit)(void* ctx, int32_t unit_id, int32_t new_side) = nullptr;
    void (*set_charge_percent)(void* ctx, int32_t entity_id, int32_t percent) = nullptr;
    void (*activate_evolutions)(void* ctx, int32_t owner_id) = nullptr;
    void (*morph_entity)(void* ctx, int32_t entity_id, int32_t unit_id) = nullptr;

    // [D] Grid, Spawning, Projectiles, Capture & Raw Damage
    bool (*tile_is_water)(void* ctx, int32_t col, int32_t row) = nullptr;
    bool (*tile_is_blocked_only)(void* ctx, int32_t col, int32_t row) = nullptr;
    bool (*roll_blocked)(void* ctx, int32_t x, int32_t y) = nullptr;
    void (*roll_deflection_pass)(void* ctx, int32_t proj_id) = nullptr;
    void (*relocate_off_water)(void* ctx, int32_t x, int32_t y, int32_t* out_x, int32_t* out_y) = nullptr;
    void (*clamp_arena)(void* ctx, int32_t x, int32_t y, int32_t* out_x, int32_t* out_y) = nullptr;

    int32_t (*create_area_effect)(
        void* ctx, int32_t creator_id, int32_t aoe_id, int32_t x, int32_t y,
        int32_t side, int32_t packed_level, int32_t parent_id, int32_t follow_target_id) = nullptr;
    int32_t (*launch_projectile)(
        void* ctx, int32_t launcher_id, int32_t proj_id, int32_t target_id,
        int32_t sx, int32_t sy, int32_t sz, int32_t tx, int32_t ty, int32_t speed_override) = nullptr;
    int32_t (*spawn_character)(
        void* ctx, int32_t spawner_id, int32_t unit_id, int32_t x, int32_t y,
        int32_t ref_id, int32_t face_x, int32_t face_y, bool use_deploy, bool is_guard) = nullptr;

    void (*mirrored_extra_spell)(void* ctx, int32_t cause_proj_id, int32_t proj_id) = nullptr;
    void (*shoot_parallel_projectiles)(
        void* ctx, int32_t owner_proj_id, int32_t proj_id, int32_t count, int32_t distance) = nullptr;
    void (*cannon_bomb_drop)(void* ctx, int32_t cause_aoe_id, int32_t proj_id, int32_t height) = nullptr;
    void (*queue_raw_damage)(
        void* ctx, int32_t attacker_id, int32_t target_id, int32_t amount,
        int32_t dir_x, int32_t dir_y, int32_t side, bool no_counter, bool lift_hidden) = nullptr;
    int32_t (*listened_damage)(
        void* ctx, int32_t attacker_id, int32_t damage, int32_t hit_id,
        bool crown_tower, int32_t target_id) = nullptr;
    void (*capture_put_on)(
        void* ctx, int32_t owner_id, int32_t unit_id, int32_t x, int32_t y,
        int32_t height_mod, int32_t height_cap) = nullptr;
    void (*capture_dragged)(
        void* ctx, int32_t owner_id, int32_t unit_id,
        int32_t nx, int32_t ny, int32_t fx, int32_t fy) = nullptr;
    void (*capture_tagged)(void* ctx, int32_t unit_id, bool hold_tags) = nullptr;
    void (*axe_push)(
        void* ctx, int32_t axe_id, int32_t target_id,
        int32_t from_x, int32_t from_y, int32_t strength, int32_t hit_id) = nullptr;
    bool (*validate_target_take)(void* ctx, int32_t owner_id, int32_t candidate_id) = nullptr;
    int32_t (*list_riders)(void* ctx, int32_t carrier_id, int32_t* out_ids, int32_t max_out) = nullptr;
    CapturePool* capture_pool = nullptr;
};
static_assert(std::is_trivially_copyable_v<ActionBatchBHostOps>, "ActionBatchBHostOps must be POD");

// ============================================================================
// Public Batch B Registration & Specialized BattleWorld Hooks
// ============================================================================

const ActionBatchBDispatcher* actions_batch_b_dispatcher() noexcept;
void register_actions_batch_b() noexcept;
bool actions_batch_b_is_handled(int32_t class_type) noexcept;

void actions_batch_b_goblinstein_peer_left(
    ActionHolder& holder, const ActionEnv& env, int32_t left_id) noexcept;

bool actions_batch_b_has_hit_listeners(
    const ActionHolder& holder, const ActionStoragePool& sp, bool is_king) noexcept;

int32_t actions_batch_b_listened_damage(
    ActionHolder& holder, const ActionEnv& env,
    int32_t base_damage, int32_t hit_id, bool crown_tower, int32_t target_id) noexcept;

void actions_batch_b_executioner_hit(
    ActionHolder& proj_holder, const ActionEnv& env,
    int32_t target_id, int32_t hit_id) noexcept;

void actions_batch_b_projectile_registered(
    const ActionHolder& shooter_holder, ActionHolder& proj_holder, const ActionEnv& env) noexcept;

int32_t actions_batch_b_blowdart_select_projectile(
    const ActionHolder& shooter_holder, const ActionEnv& env,
    int32_t default_proj_id, int32_t target_id) noexcept;

void actions_batch_b_launch_flying_warp(
    ActionHolder& holder, const ActionEnv& env, int32_t warp_action_id,
    int32_t target_id, int32_t dest_x, int32_t dest_y, int32_t context_id) noexcept;

// The two public tower meters. Keep the payload types and all targeting state
// private to the dispatcher. Missing/finished instances return -1.
float tower_meter_v4(const ActionHolder& holder, const ActionStoragePool& storage,
                     bool chef) noexcept;
bool rolling_motion_v4(const ActionHolder& holder, const ActionStoragePool& storage,
                       const GameTables& tables, int& x, int& y, int& speed) noexcept;

} // namespace crsim
