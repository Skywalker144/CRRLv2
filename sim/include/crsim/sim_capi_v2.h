// Zero-copy V2 C-ABI for C++17 CRSim (`libcrsim_v2.dll` / `libcrsim_v2.so`).
// Additive extension over `sim_capi.h` — NEVER modifies V1 symbols or ABI.
//
// Single-source contract frozen by Chief Engineering Integrator (Phase 1):
//   - CRSIM_MAX_VECENV_THREADS_V2 = 128 (unlocks v5e-4 112 vCPU; local default <= 12)
//   - obs_v3: full AreaEffect coverage, all unit status flags, king_awake, exact evo_cycles,
//     dual active Champion/Hero abilities (`ability_ready/active/cooldown/cost`)
//   - 100% FAIR zero-leakage PhysGhost (`sanitize_for_public_ghost` via `clone_active_to`,
//     scrubbing enemy cmd_trackers / in-flight commands / private state & reseeding RNG
//     from `public_board_hash`; shared 1x simulation when neither side has pending commands;
//     t+20 / t+60 / t+120 entity projections, unopposed tower dmg & hit ETA)
//   - AbilityGhost (+30t lookahead when ability_ready==1 -> 6-dim exact tactical delta)
//   - Deterministic public opponent tracker (16-step recent history + 8-card FIFO cycle
//     with `plays_since >= 4` guaranteed-in-hand flag + causal enemy elixir interval
//     [lo, est, hi] + public Evo/Ability cooldown tracking)
//   - God-view privileged buffers (training Critic & Aux ONLY; 0 bytes at deployment)
//   - Dynamic per-env deck + Evo/Hero slot flags + Tower Troop + Standard/Modern mode API
#pragma once

#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
  #if defined(CRSIM_V2_BUILD_DLL)
    #define CRSIM_V2_API __declspec(dllexport)
  #else
    #define CRSIM_V2_API __declspec(dllimport)
  #endif
#else
  #define CRSIM_V2_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handles (independent from V1 CrSimTables / CrSimBattle / CrSimVecEnv)
typedef struct CrSimV2Tables CrSimV2Tables;
typedef struct CrSimV2Battle CrSimV2Battle;
typedef struct CrSimV2VecEnv CrSimV2VecEnv;

// ---------------------------------------------------------------------------
// Frozen Single-Source Schema V2 / obs_v3 Dimensions (must match train_v2/schema_v2.py 100%)
// ---------------------------------------------------------------------------
#define CRSIM_V2_ABI_VERSION          20261210

// Hardware thread ceiling (v5e-4 has 112 vCPU; local Windows callers cap <= 12)
#define CRSIM_MAX_VECENV_THREADS_V2   128

// MXU-aligned vocabularies
#define CRSIM_V2_V_CARD               256
#define CRSIM_V2_V_ENTITY             1536
#define CRSIM_V2_N_BASE_CARDS         124
#define CRSIM_V2_N_EVO_CARDS          46
#define CRSIM_V2_N_HERO_SLOTS         19
#define CRSIM_V2_N_ABILITIES          35
#define CRSIM_V2_N_TOWER_TROOPS       4

// Entity ID offsets inside V_ENTITY = 1536 (0 = PAD, exact bijection with GameTables)
#define CRSIM_V2_ENT_UNIT_OFFSET      1      // 1..764     (764 UnitRow)
#define CRSIM_V2_ENT_PROJ_OFFSET      765    // 765..1148  (384 ProjectileRow)
#define CRSIM_V2_ENT_AOE_OFFSET       1149   // 1149..1447 (299 AreaEffectRow)

// Card ID offsets inside V_CARD = 256 (0 = PAD)
#define CRSIM_V2_CARD_BASE_OFFSET     1      // 1..124   (113 std + 9 Champ + Mirror + MergeMaiden)
#define CRSIM_V2_CARD_EVO_OFFSET      125    // 125..170 (46 active Evo)
#define CRSIM_V2_CARD_HERO_OFFSET     171    // 171..189 (18 active Hero + GiantBuffer_hero)
#define CRSIM_V2_CARD_ABILITY_OFFSET  190    // 190..224 (35 active Abilities)
#define CRSIM_V2_CARD_TOWER_OFFSET    225    // 225..228 (4 Support Tower Troops)

// Card form enum
#define CRSIM_V2_FORM_BASIC           0
#define CRSIM_V2_FORM_EVO             1
#define CRSIM_V2_FORM_HERO            2
#define CRSIM_V2_FORM_MIRRORED        3

// Token counts (Actor T_ACTOR = 1 + 4 + 4 + 2 + 4 + 12 + 37 = 64)
#define CRSIM_V2_N_GLOBAL             1
#define CRSIM_V2_N_HAND               4
#define CRSIM_V2_N_QUEUE              4
#define CRSIM_V2_N_ABILITY            2
#define CRSIM_V2_N_OWN_PENDING        4
#define CRSIM_V2_N_OPP_CYCLE          8
#define CRSIM_V2_N_OPP_RECENT         16
#define CRSIM_V2_N_OPP_HIST_TOKENS    12     // 8 unique FIFO cycle + 4 latest chronological events
#define CRSIM_V2_N_TOWERS             6      // [own_L, own_R, own_K, opp_L, opp_R, opp_K]
#define CRSIM_V2_N_NON_TOWER_ENT      31
#define CRSIM_V2_N_ARENA_ENT          37     // 6 towers + 31 non-tower entities (incl. ALL AreaEffects)
#define CRSIM_V2_T_ACTOR              64

// Privileged Critic token counts (T_CRITIC = 64 + 16 = 80)
#define CRSIM_V2_N_OPP_HAND           4
#define CRSIM_V2_N_OPP_QUEUE          4
#define CRSIM_V2_N_OPP_PENDING        4
#define CRSIM_V2_N_PRIV_MACRO         4
#define CRSIM_V2_T_CRITIC             80

// Action space: 7 slots (0=WAIT, 1..4=HAND[0..3], 5..6=ABILITY[0..1]), Tile 32x18=576
#define CRSIM_V2_A_SLOTS              7
#define CRSIM_V2_A_OPTIONS            6      // 0..3=HAND[0..3], 4..5=ABILITY[0..1]
#define CRSIM_V2_GRID_H               32
#define CRSIM_V2_GRID_W               18
#define CRSIM_V2_N_TILES              576
#define CRSIM_V2_BASE_MAP_CH          12

// Feature dimensions per buffer
#define CRSIM_V2_D_GLOBAL             64
#define CRSIM_V2_D_HAND               20
#define CRSIM_V2_D_QUEUE              12
#define CRSIM_V2_D_ABILITY            24
#define CRSIM_V2_D_PENDING            12
#define CRSIM_V2_D_OPP_CYCLE          16
#define CRSIM_V2_D_OPP_RECENT         8
#define CRSIM_V2_D_ENTITY             56
#define CRSIM_V2_D_PRIV_GLOBAL        24

// PhysGhost horizons (ticks at 20 Hz)
#define CRSIM_V2_GHOST_T1             20     // +1.0s exact command landing frame
#define CRSIM_V2_GHOST_T2             60     // +3.0s engagement settlement
#define CRSIM_V2_GHOST_T3             120    // +6.0s push / tower chip settlement
#define CRSIM_V2_ABILITY_GHOST_T      30     // +1.5s active ability delta lookahead

// Deck slot flags (matching crsim::SLOT_FLAG_*)
#define CRSIM_V2_SLOT_BASIC           0
#define CRSIM_V2_SLOT_EVO             1
#define CRSIM_V2_SLOT_HERO            2

// ---------------------------------------------------------------------------
// Dynamic Deck & Mode Specification Struct
// ---------------------------------------------------------------------------
typedef struct CrSimV2DeckSpec {
    int32_t card_ids[8];     // Base V2 card IDs in [1..124]
    int32_t slot_flags[8];   // 0=Basic, 1=Evo, 2=Hero (applied when is_modern != 0)
    int32_t tower_troop_idx; // 0=Princess, 1=Cannon, 2=DaggerDuchess, 3=Chef
    int32_t card_level;      // 11 = tournament standard
    int32_t king_level;      // 11 = tournament standard
    int32_t is_modern;       // 0 = Standard 1v1 (forces slot_flags=0, Princess tower), 1 = Modern Evo+Hero
} CrSimV2DeckSpec;

// ---------------------------------------------------------------------------
// VecEnv Creation Options
// ---------------------------------------------------------------------------
typedef struct CrSimV2VecEnvConfig {
    int32_t num_envs;
    int32_t num_threads;          // [1..CRSIM_MAX_VECENV_THREADS_V2]
    int32_t decision_ticks;       // 5 = 4 Hz (250ms), 10 = 2 Hz (500ms)
    uint64_t seed;
    int32_t enable_phys_ghost;    // 1 = enable FAIR t+20/60/120 PhysGhost (default 1)
    int32_t enable_ability_ghost; // 1 = enable +30t AbilityGhost when ready (default 1)
    int32_t enable_god_ghost;     // 1 = enable privileged GodGhost t+20/60 delta (default 1)
    int32_t enable_shared_ghost;  // 1 = run 1x PhysGhost when neither side has pending cmds (default 1)
} CrSimV2VecEnvConfig;

// Opt in via a reserved negative decision_ticks. Old libraries reject the
// request before creating an environment. Never inspect legacy padding.
#define CRSIM_VEC_CONFIG_EXT_MAGIC (-0x43525632)
typedef struct CrSimV2VecEnvConfigExt {
    CrSimV2VecEnvConfig base;
    uint32_t struct_size;
    uint32_t version;
    int32_t decision_ticks;
    int32_t command_delay_ticks;
} CrSimV2VecEnvConfigExt;

// ---------------------------------------------------------------------------
// Standalone PhysGhost & AbilityGhost Inspection Structs (for Unit Tests & Search)
// ---------------------------------------------------------------------------
typedef struct CrSimV2PhysGhostSummary {
    int32_t num_entities;
    int32_t shared_optimized;        // reserved, always zero since observer ABI 3
    uint64_t ghost_rng_seed;         // public_board_hash seed actually loaded into ghost.rng
    float tower_dmg_20[6];           // [own_L, own_R, own_K, opp_L, opp_R, opp_K] HP lost at t+20
    float tower_dmg_60[6];           // HP lost at t+60
    float tower_dmg_120[6];          // HP lost at t+120
    uint8_t tower_alive_120[6];      // 1 if tower alive at t+120
    float own_tower_hit_eta[2];      // [L, R] normalized 1 - min(eta, 120)/120 (0 if untouched)
    float opp_tower_hit_eta[2];      // [L, R]
    float inflight_spell_own_dmg[2]; // [L, R]
    float inflight_spell_opp_dmg[2]; // [L, R]
    // Per-entity projections aligned to obs_v3 entity slots [0..36]
    float ent_proj_20[CRSIM_V2_N_ARENA_ENT * 5]; // [x20, y20, hp20_frac, alive20, targeting_tower20]
    float ent_proj_60[CRSIM_V2_N_ARENA_ENT * 5]; // [x60, y60, hp60_frac, alive60, targeting_tower60]
    float ent_proj_120[CRSIM_V2_N_ARENA_ENT * 2]; // [alive120, hp120_frac]
} CrSimV2PhysGhostSummary;

typedef struct CrSimV2AbilityGhostResult {
    int32_t valid;           // 1 if ability was ready and simulated
    int32_t ability_slot;    // 0 or 1
    float delta_own_hp;      // / 2000.0 (own alive HP saved vs no-ability PhysGhost)
    float delta_opp_hp;      // / 2000.0 (extra opp HP damage dealt)
    float delta_tower_dmg;   // / 1500.0 (net extra tower damage advantage)
    float kills_elixir;      // / 10.0   (extra opp elixir value killed)
    float hits_count;        // / 10.0   (extra opp units damaged/affected)
    float net_value;         // composite tactical gain
} CrSimV2AbilityGhostResult;

// ---------------------------------------------------------------------------
// Zero-Copy Contiguous Buffer Descriptors for Batched CrSimV2VecEnv (`obs_v3`)
// ---------------------------------------------------------------------------
typedef struct CrSimV2SideObsBuffers {
    // --- Public Actor Observations (100% FAIR, zero hidden-state leakage) ---
    float*   global_feats;            // [N, 64]
    int32_t* own_tower_troop_id;      // [N]     in [225..228]
    int32_t* opp_tower_troop_id;      // [N]     in [225..228]

    int32_t* hand_ids;                // [N, 4]  resolved V_CARD ID in [0..255]
    int32_t* hand_forms;              // [N, 4]  CRSIM_V2_FORM_*
    float*   hand_feats;              // [N, 4, 20]
    uint8_t* hand_mask;               // [N, 4]

    int32_t* queue_ids;               // [N, 4]
    int32_t* queue_forms;             // [N, 4]
    float*   queue_feats;             // [N, 4, 12]
    uint8_t* queue_mask;              // [N, 4]

    int32_t* ability_ids;             // [N, 2]  in [190..224] or 0
    int32_t* ability_source_card_ids; // [N, 2]  in [1..189] or 0
    float*   ability_feats;           // [N, 2, 24] (incl. AbilityGhost [12..17])
    uint8_t* ability_mask;            // [N, 2]

    int32_t* own_pending_ids;         // [N, 4]
    int32_t* own_pending_forms;       // [N, 4]
    float*   own_pending_feats;       // [N, 4, 12]
    uint8_t* own_pending_mask;        // [N, 4]

    // Deterministic public opponent tracker (8-card FIFO cycle + 16-step recent history)
    int32_t* opp_cycle_ids;           // [N, 8]
    int32_t* opp_cycle_forms;         // [N, 8]
    float*   opp_cycle_feats;         // [N, 8, 16]
    uint8_t* opp_cycle_mask;          // [N, 8]

    int32_t* opp_recent_ids;          // [N, 16]
    int32_t* opp_recent_forms;        // [N, 16]
    float*   opp_recent_feats;        // [N, 16, 8]
    uint8_t* opp_recent_mask;         // [N, 16]

    // Arena entities: 6 fixed towers [0..5] + 31 priority non-tower entities [6..36] (incl. ALL AreaEffects)
    int32_t* entity_ids;              // [N, 37] in V_ENTITY [0..1535]
    int32_t* entity_card_ids;         // [N, 37] in V_CARD [0..255]
    int32_t* entity_target_slot;      // [N, 37] in [-1..36]
    float*   entity_feats;            // [N, 37, 56] (incl. status flags + PhysGhost t+20/60/120)
    uint8_t* entity_mask;             // [N, 37]

    // Full non-truncated 12ch spatial summary (incl. full AreaEffect radii & t+20 Ghost density)
    float*   base_map;                // [N, 32, 18, 12]

    // Action legality masks (7 slots: 0=WAIT, 1..4=HAND[0..3], 5..6=ABILITY[0..1])
    uint8_t* legal_action_mask;       // [N, 7]
    uint8_t* legal_tile_mask;         // [N, 4, 576]

    // --- Privileged God-View Observations (Training Critic & Aux ONLY; may be NULL in deployment) ---
    float*   priv_global;             // [N, 24] (exact opp elixir + GodGhost t+20/60 tower dmg delta + inflight)
    int32_t* opp_hand_ids;            // [N, 4]
    int32_t* opp_hand_forms;          // [N, 4]
    float*   opp_hand_feats;          // [N, 4, 20]
    uint8_t* opp_hand_mask;           // [N, 4]
    int32_t* opp_queue_ids;           // [N, 4]
    int32_t* opp_queue_forms;         // [N, 4]
    float*   opp_queue_feats;         // [N, 4, 12]
    uint8_t* opp_queue_mask;          // [N, 4]
    int32_t* opp_pending_ids;         // [N, 4]
    int32_t* opp_pending_forms;       // [N, 4]
    float*   opp_pending_feats;       // [N, 4, 12]
    uint8_t* opp_pending_mask;        // [N, 4]
    int32_t* opp_deck_ids;            // [N, 8]  true enemy 8-card deck base V2 IDs
    uint8_t* opp_cycle_in_hand_true;  // [N, 8]  1 if opp_cycle_ids[k] is actually in enemy's 4-card hand now
} CrSimV2SideObsBuffers;

typedef struct CrSimV2StepMetaBuffers {
    uint8_t* done;                           // [N]
    int32_t* winner;                         // [N] (+1 Blue win, -1 Red win, 0 draw/ongoing)
    int32_t* tick;                           // [N] post-step tick BEFORE auto-reset
    int32_t* next_tick;                      // [N] post auto-reset tick
    uint8_t* is_tiebreaker;                  // [N]

    // Pre-step & post-step (before auto-reset) Blue-perspective tower snapshots
    float*   prev_towers_hp;                 // [N, 6]: [b_pl, b_pr, b_k, r_pl, r_pr, r_k]
    float*   curr_towers_hp;                 // [N, 6]
    float*   prev_crowns;                    // [N, 2]: [b_crowns, r_crowns]
    float*   curr_crowns;                    // [N, 2]
    uint8_t* prev_king_awake;                // [N, 2]: [b_awake, r_awake]
    uint8_t* curr_king_awake;                // [N, 2]
    float*   prev_king_early_lost;           // [N, 2]
    float*   curr_king_early_lost;           // [N, 2]

    // Elixir waste, cap & play diagnostics
    float*   blue_wasted_elixir;             // [N]
    float*   red_wasted_elixir;              // [N]
    uint8_t* blue_at_elixir_cap;             // [N]
    uint8_t* red_at_elixir_cap;              // [N]
    uint8_t* blue_has_played;                // [N]
    uint8_t* red_has_played;                 // [N]
    uint8_t* blue_ability_used;              // [N] 1 if blue successfully triggered an ability this step
    uint8_t* red_ability_used;               // [N] 1 if red successfully triggered an ability this step

    // Terminal episode diagnostics (valid when done[i] == 1)
    float*   terminal_blue_deck_avg_elixir;  // [N]
    float*   terminal_red_deck_avg_elixir;   // [N]
    int32_t* terminal_blue_first_move_tick;  // [N]
    int32_t* terminal_red_first_move_tick;   // [N]
    float*   terminal_blue_full_elixir_frac; // [N]
    float*   terminal_red_full_elixir_frac;  // [N]

    // Current active episode deck info (valid after reset/step)
    float*   blue_deck_avg_elixir;           // [N]
    float*   red_deck_avg_elixir;            // [N]
    uint8_t* is_modern_match;                // [N]
} CrSimV2StepMetaBuffers;

// ---------------------------------------------------------------------------
// 1. Error, ABI Version & V2 Tables Lifecycle API
// ---------------------------------------------------------------------------
CRSIM_V2_API int32_t crsim_v2_abi_version(void);
// Feature semantics version. Struct layouts and the table schema are independent.
CRSIM_V2_API int32_t crsim_v2_observer_abi_version(void);
CRSIM_V2_API int32_t crsim_v2_vecenv_enable_legacy_teacher(CrSimV2VecEnv* vec);
CRSIM_V2_API int32_t crsim_v2_vecenv_legacy_teacher_obs(
    CrSimV2VecEnv* vec, const CrSimV2SideObsBuffers* blue, const CrSimV2SideObsBuffers* red);
CRSIM_V2_API int32_t crsim_v2_vecenv_last_accepted(CrSimV2VecEnv* vec, uint8_t* both);
CRSIM_V2_API const char* crsim_v2_last_error(void);

// Load tables_17.456.261210.bin and bind exact V2 vocab table (supplied by schema_v2.py).
// `v2_card_to_table_card_256`: array[256] mapping V2 card_id -> GameTables card row (-1 for PAD/abilities/towers)
// `v2_ability_to_table_35`:    array[35]  mapping ability offset [0..34] -> GameTables ability row
// `v2_tower_to_support_4`:     array[4]   mapping tower_troop_idx [0..3] -> GameTables support_card row
// All three arrays are required (fail-closed if NULL).
CRSIM_V2_API CrSimV2Tables* crsim_v2_tables_load(
    const char* bin_path,
    const int32_t* v2_card_to_table_card_256,
    const int32_t* v2_ability_to_table_35,
    const int32_t* v2_tower_to_support_4);

// Exact data pair or a pinned battle-equivalent version+SHA. No table mutation.
CRSIM_V2_API int32_t crsim_v2_tables_supports_version(
    const CrSimV2Tables* tables, const char* version, const char* content_sha);

CRSIM_V2_API void crsim_v2_tables_free(CrSimV2Tables* tables);
CRSIM_V2_API int32_t crsim_v2_tables_num_cards(const CrSimV2Tables* tables);
CRSIM_V2_API int32_t crsim_v2_tables_num_units(const CrSimV2Tables* tables);
CRSIM_V2_API int32_t crsim_v2_tables_num_projectiles(const CrSimV2Tables* tables);
CRSIM_V2_API int32_t crsim_v2_tables_num_areas(const CrSimV2Tables* tables);
CRSIM_V2_API int32_t crsim_v2_tables_card_is_even_fp(const CrSimV2Tables* tables, int32_t v2_card_id);

// ---------------------------------------------------------------------------
// 2. Single-Battle V2 Inspection, Ghost & Zero-Leakage Verification API
// ---------------------------------------------------------------------------
CRSIM_V2_API CrSimV2Battle* crsim_v2_battle_create(const CrSimV2Tables* tables);
CRSIM_V2_API void crsim_v2_battle_free(CrSimV2Battle* battle);
CRSIM_V2_API int32_t crsim_v2_battle_clone_active(const CrSimV2Battle* src, CrSimV2Battle* dst);

CRSIM_V2_API int32_t crsim_v2_battle_init_deck(
    CrSimV2Battle* battle,
    int32_t seed,
    int32_t blue_player_word,
    int32_t red_player_word,
    const CrSimV2DeckSpec* blue_deck,
    const CrSimV2DeckSpec* red_deck);

// Submit action in V2 7-slot convention: action_slot 0=WAIT, 1..4=HAND[0..3], 5..6=ABILITY[0..1]
CRSIM_V2_API int32_t crsim_v2_battle_submit_action(
    CrSimV2Battle* battle,
    int32_t side,
    int32_t action_slot,
    int32_t tile_self,
    int32_t* out_refusal);

CRSIM_V2_API int32_t crsim_v2_battle_step(CrSimV2Battle* battle, int32_t num_ticks);
CRSIM_V2_API uint64_t crsim_v2_battle_state_hash(const CrSimV2Battle* battle);
CRSIM_V2_API int32_t crsim_v2_battle_is_over(const CrSimV2Battle* battle);

// Standalone FAIR PhysGhost & AbilityGhost execution on a single battle (zero side-effects on `battle`).
CRSIM_V2_API int32_t crsim_v2_battle_compute_phys_ghost(
    const CrSimV2Battle* battle,
    int32_t observer_side,
    CrSimV2PhysGhostSummary* out_summary);

CRSIM_V2_API int32_t crsim_v2_battle_compute_ability_ghost(
    const CrSimV2Battle* battle,
    int32_t observer_side,
    int32_t ability_slot,
    CrSimV2AbilityGhostResult* out_result);

// Zero-leakage test harness helper: mutates ONLY hidden private state of `target_side`
// (hand permutation, elixir, pending enemy command, RNG state) to prove public PhysGhost
// for `1 - target_side` produces bit-exact 0 diff.
CRSIM_V2_API int32_t crsim_v2_battle_debug_perturb_private_state(
    CrSimV2Battle* battle,
    int32_t target_side,
    int32_t new_elixir_units,
    int32_t new_rng_state,
    int32_t inject_hidden_play_slot,
    int32_t inject_hidden_tile_self);

// ---------------------------------------------------------------------------
// 3. Multi-Threaded Zero-Copy Batched VecEnv V2 API (up to 128 threads)
// ---------------------------------------------------------------------------
CRSIM_V2_API CrSimV2VecEnv* crsim_v2_vecenv_create(
    const CrSimV2Tables* tables,
    const CrSimV2VecEnvConfig* cfg);

// Call on an idle handle. The original create/config layout is unchanged.
// H=0 disables all ghosts. Standard H is 20,60,80,120. Privileged V4 without
// Oracle or GodGhost also accepts 1..120 (disable AbilityGhost below 30).
// Strict V4 always uses H=0. Physical output checkpoints are
// min(20,H), min(60,H), H. Ability stays at +30 if explicitly enabled.
// idle_mode 0 = frozen obs_v3 convention, 1 = certified, 2 = full reference.
CRSIM_V2_API int32_t crsim_v2_vecenv_set_ghost_options(
    CrSimV2VecEnv* vec, int32_t horizon, int32_t god, int32_t ability, int32_t idle_mode);

// Disjoint contiguous FP32 input and BF16 output. Ties to even, quiet NaNs
// retain sign and high payload. No alignment or count multiple required.
CRSIM_V2_API int32_t crsim_v2_f32_to_bf16_rne(
    const float* src, uint16_t* dst, uint64_t count);

CRSIM_V2_API void crsim_v2_vecenv_free(CrSimV2VecEnv* vec);

// Optional V4 training extension. Copy complete initialized rows (including future
// reset RNG, overrides and immutable deck pool) without emitting observations.
// Handles must be distinct, idle, from this library, and share the same tables,
// decision_ticks and ghost settings. Finish any async wait on both handles first.
// The host must also match privileged output mode and serialize handle lifetimes.
// Repeated sources are allowed. Destinations must be unique. Zero rows is a no-op.
// Returns 0 on success or a negative error before changing any destination row.
CRSIM_V2_API int32_t crsim_v2_vecenv_clone_rows(
    const CrSimV2VecEnv* src,
    CrSimV2VecEnv* dst,
    const int32_t* source_indices,
    const int32_t* dest_indices,
    int32_t count);

// Upload a pool of DeckSpecs for automatic random sampling on reset.
CRSIM_V2_API int32_t crsim_v2_vecenv_set_deck_pool(
    CrSimV2VecEnv* vec,
    const CrSimV2DeckSpec* decks,
    int32_t num_decks);

// Override Blue & Red decks for a single env (takes effect on next reset / auto-reset).
CRSIM_V2_API int32_t crsim_v2_vecenv_set_env_decks(
    CrSimV2VecEnv* vec,
    int32_t env_idx,
    const CrSimV2DeckSpec* blue_deck,
    const CrSimV2DeckSpec* red_deck);

// Batch-override decks for envs where `env_mask[i] != 0` (if env_mask == NULL, applies to all N envs).
CRSIM_V2_API int32_t crsim_v2_vecenv_set_env_decks_batch(
    CrSimV2VecEnv* vec,
    const uint8_t* env_mask,
    const CrSimV2DeckSpec* blue_decks,
    const CrSimV2DeckSpec* red_decks);

// Clear per-env deck override for envs where `env_mask[i] != 0` (reverts to deck_pool sampling).
CRSIM_V2_API int32_t crsim_v2_vecenv_clear_env_deck_overrides(
    CrSimV2VecEnv* vec,
    const uint8_t* env_mask);

// Stage a paired match seed for the next reset/auto-reset of `env_idx` (R02 true paired seeding).
// When `swap_player_words != 0`, blue_pw and red_pw are swapped so each deck keeps its exact starting hand shuffle.
CRSIM_V2_API int32_t crsim_v2_vecenv_set_env_next_seed(
    CrSimV2VecEnv* vec,
    int32_t env_idx,
    uint64_t pair_seed,
    int32_t swap_player_words);

CRSIM_V2_API int32_t crsim_v2_vecenv_reset_all(
    CrSimV2VecEnv* vec,
    uint64_t seed,
    const CrSimV2SideObsBuffers* blue_obs,
    const CrSimV2SideObsBuffers* red_obs,
    const CrSimV2StepMetaBuffers* meta);

CRSIM_V2_API int32_t crsim_v2_vecenv_reset_masked(
    CrSimV2VecEnv* vec,
    const uint8_t* env_mask,
    const CrSimV2SideObsBuffers* blue_obs,
    const CrSimV2SideObsBuffers* red_obs,
    const CrSimV2StepMetaBuffers* meta);

// Batched step: action_slot in [0..6] (0=WAIT, 1..4=HAND[0..3], 5..6=ABILITY[0..1]), tile in [0..575]
CRSIM_V2_API int32_t crsim_v2_vecenv_step_batch(
    CrSimV2VecEnv* vec,
    const int32_t* blue_action_slot,
    const int32_t* blue_tile,
    const int32_t* red_action_slot,
    const int32_t* red_tile,
    const CrSimV2SideObsBuffers* blue_obs,
    const CrSimV2SideObsBuffers* red_obs,
    const CrSimV2StepMetaBuffers* meta);

CRSIM_V2_API uint64_t crsim_v2_vecenv_get_env_state_hash(
    const CrSimV2VecEnv* vec,
    int32_t env_idx);

// Schema 4.2. The ABI version of all legacy functions remains unchanged.
// Independent buffers are required; the caller owns fixed-size spans.
// Returns -1 invalid argument, -2 busy, -3 invalid span, -4 invalid state.
#define CRSIM_V4_SCHEMA_MAJOR       4
#define CRSIM_V4_SCHEMA_MINOR       2
#define CRSIM_V4_STRIDE_U32         3712
#define CRSIM_V4_ORACLE_U32_SEAT    9216
#define CRSIM_V4_ORACLE_U32_CARD    2304
#define CRSIM_V4_STATIC_ROWS        2048
#define CRSIM_V4_STATIC_COLS        64
#define CRSIM_V4_CARD_DESC_ROWS     516
#define CRSIM_V4_CARD_DESC_COLS     24

// layout: 0=[2,N] physical, 1=[C,2,E] physical, 2=[C,2,E] ROLE_CHIP logical
// oracle_mode: 0=none, 1=H1 dense [rows,4,576,4] u32, 3=H2-Card [C,cap_cards,576,4] u32
// flags: bit0=include_privileged, bit1=enable_oracle, bit2=single_seat_public, bit3=single_seat_red (bits 2/3 reserved for battle)
//        bit4=per-seat Ghost Drop (layout 2 only), append drop[2*i+s] to first_side[N].
//        bit5=Player View (public, no Oracle, no Drop, forces H0).
#define CRSIM_V4_STRICT_HUMAN (1u << 5)
// bit6 requests Board v1 in the same transport. Only valid with bit5.
#define CRSIM_V4_BOARD (1u << 6)
// Optional strict entity view. Bits 19..30 of non-tower entity headers
// contain consecutive visible ticks (0 = unknown, 1 = first visible tick).
#define CRSIM_V4_VISIBLE_AGE (1u << 7)
typedef struct CrSimV4Out {
    uint32_t struct_size, schema_major, schema_minor, layout;
    uint32_t n_env, n_chip, flags, oracle_mode;
    const uint8_t* first_side;      // layout 2: N or 3*N entries in {0,1}
    uint64_t first_side_count;
    uint32_t* packed_u32;           // aligned 64, >= 2*N*3712 uint32 words
    uint64_t packed_words;
    uint32_t* oracle_u32;           // modes 1/3: aligned 64, >= 2*N*9216 words
    uint64_t oracle_words;
    int32_t* out_chip_counts;       // mode 3: C counts
    int32_t* out_bucket_cap;        // mode 3: one capacity, stride = cap*2304
    int64_t* out_stats;             // [8]: nz, sat, elig_tiles, elig_cards, sentinel_w0, bucket_cap, overflow_ent, reserved
    uint8_t* accepted;              // [N, 2] physical blue/red
    uint64_t accepted_bytes;
    uint8_t* fault;                 // [N] bit0=step_exc, bit1=public_ghost_fault, bit2=oracle_fault
    uint64_t fault_bytes;
    float* prev_towers_hp;          // optional [N,6], same order as StepMeta
    float* curr_towers_hp;          // optional [N,6], before automatic reset
    uint64_t towers_hp_floats;      // >= 6 * N
    int32_t sentinel_env, sentinel_card, sentinel_tile, sentinel_q0; // env<0 disables injection
} CrSimV4Out;

CRSIM_V2_API int32_t crsim_v2_query_obs_v4(
    uint32_t* out_major, uint32_t* out_minor, uint32_t* out_stride_words, uint8_t out_schema_sha256[32]);

CRSIM_V2_API int32_t crsim_v2_static_tables_v4(
    const CrSimV2Tables* tables, float* dst_2048x64, uint64_t count, uint8_t out_static_sha256[32]);

CRSIM_V2_API int32_t crsim_v2_card_desc_v4(
    const CrSimV2Tables* tables, float* dst_516x24, uint64_t count, uint8_t out_desc_sha256[32]);

CRSIM_V2_API int32_t crsim_v2_vecenv_pack_v4(CrSimV2VecEnv* vec, const CrSimV4Out* out);

CRSIM_V2_API int32_t crsim_v2_vecenv_step_v4(
    CrSimV2VecEnv* vec,
    const int32_t* blue_slot, const int32_t* blue_tile,
    const int32_t* red_slot,  const int32_t* red_tile,
    const CrSimV2StepMetaBuffers* meta,
    const CrSimV4Out* out);

CRSIM_V2_API int32_t crsim_v2_vecenv_oracle_h2c(CrSimV2VecEnv* vec, const CrSimV4Out* out);

CRSIM_V2_API int32_t crsim_v2_battle_extract_obs_v4_public(
    const CrSimV2Battle* battle, int32_t observer_side, int32_t ghost_horizon, int32_t ghost_idle_mode,
    uint32_t* out_packed_3712, uint32_t* out_oracle_9216, uint8_t* out_fault);

#ifdef __cplusplus
} // extern "C"
#endif
