// Ported from crforge core/src/main/java/org/crforge/core/battle/{match,deploy,spawn}/* @ c82e2d0f (https://github.com/voonhous/crforge)
// Also cites core/src/main/java/org/crforge/core/battle/unit/PlayerCommands.java and
// core/src/main/java/org/crforge/core/pathfinding/grid/{TileMap,LaneAssignment}.java @ c82e2d0f
#pragma once

#include <crsim/core_types.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace crsim {

// ============================================================================
// Shared Module Constants & Capacities (Zero Heap Allocation POD)
// ============================================================================
inline constexpr int32_t MAX_TIMELINE_SECTIONS = 8;
inline constexpr int32_t MAX_TIMELINE_RATES = 8;
inline constexpr int32_t MAX_TIMELINE_COOLDOWNS = 8;
inline constexpr int32_t MAX_TIMELINE_EVENTS = 16;

inline constexpr int32_t HAND_SLOTS = 4;
inline constexpr int32_t HAND_EMPTY = -1;
inline constexpr int32_t MAX_DECK_SIZE = 8;
inline constexpr int32_t MAX_SHUFFLE_SIZE = 16;

inline constexpr int32_t ELIXIR_SCALE = 10000;
inline constexpr int32_t SLOT_FLAG_EVOLUTION = 1;
inline constexpr int32_t SLOT_FLAG_HERO = 2;

inline constexpr int32_t MATCH_CARD_FORM_BASIC = 0;
inline constexpr int32_t MATCH_CARD_FORM_EVO = 1;
inline constexpr int32_t MATCH_CARD_FORM_HERO = 2;

inline constexpr int32_t EVO_FIELD_NONE = 0;
inline constexpr int32_t EVO_FIELD_EVOLVED = 1;
inline constexpr int32_t EVO_FIELD_HERO = 2;

inline constexpr int32_t MAX_VARIANT_OPTIONS = 4;
inline constexpr int32_t MAX_EVOLVED_FORMS = 4;
inline constexpr int32_t MAX_EXCLUDED_EVOLUTIONS = 32;

inline constexpr int32_t TIMELINE_SECTION_NORMAL = 0;
inline constexpr int32_t TIMELINE_SECTION_OVERTIME = 1;
inline constexpr int32_t TIMELINE_SECTION_BONUS_TIME = 2;

// LadderMatch constants
inline constexpr int32_t MATCH_SHUFFLE_BOUND = 0x0fffffff;
inline constexpr int32_t MATCH_GATE_OK = 0;
inline constexpr int32_t MATCH_GATE_OVER = 4;
inline constexpr int32_t MATCH_GATE_KING_DEAD = 8;
inline constexpr int32_t MATCH_GATE_NOT_IN_HAND = 9;
inline constexpr int32_t MATCH_GATE_START_COOLDOWN = 0x16;
inline constexpr int32_t MATCH_GATE_NOT_ENOUGH_ELIXIR = 0xd;
inline constexpr int32_t MATCH_LEVEL_FIELD_BITS = 7;
inline constexpr int32_t MATCH_NEUTRAL_SIDE = 100;
inline constexpr int32_t MATCH_CLEARING_UNTIL_MS = 1450;
inline constexpr int32_t MATCH_DRAIN_FROM_MS = 3250;

// Cell map / deploy constants (500-unit routing cells, 1000-unit deploy tiles)
inline constexpr int32_t DEPLOY_CELL_UNITS = 500;
inline constexpr uint8_t DEPLOY_ROUTING_BITS_MASK = 0x7fu;
inline constexpr uint8_t DEPLOY_ROAD_ID_MASK = 0x03u;
inline constexpr uint8_t DEPLOY_NOT_PLACEABLE_BIT = 0x10u;
inline constexpr uint8_t DEPLOY_WATER_BIT = 0x20u;
inline constexpr uint8_t DEPLOY_BLOCKED_BIT = 0x40u;
inline constexpr uint8_t DEPLOY_NOT_PLACEABLE_MASK = 0x50u;

inline constexpr int32_t MAP_CHECK_OK = 0;
inline constexpr int32_t MAP_CHECK_LEFT_OF_MAP = 0x0f;
inline constexpr int32_t MAP_CHECK_ABOVE_MAP = 0x10;
inline constexpr int32_t MAP_CHECK_RIGHT_OF_MAP = 0x11;
inline constexpr int32_t MAP_CHECK_BELOW_MAP = 0x12;
inline constexpr int32_t MAP_CHECK_CELL_BLOCKED = 0x13;

inline constexpr int32_t PLACE_NO_POSITION = 0x17;
inline constexpr int32_t PLACE_CREATION_INSET = 250;
inline constexpr int32_t PLACE_RING_LIMIT = 30;

inline constexpr int32_t UNIT_START_STATE_NONE = -1;
inline constexpr int32_t UNIT_START_STATE_DEPLOYING = 4;
inline constexpr int32_t UNIT_START_STATE_WAITING = 11;

inline constexpr int32_t MAX_DEPLOY_MASK_TILES = 1024;
inline constexpr int32_t MAX_DEPLOY_LISTED = 16;
inline constexpr int32_t MAX_PLACED_UNITS = 32;

// Spawn constants
inline constexpr int32_t SPAWN_ENTITY_KIND_AREA_EFFECT = 3;
inline constexpr int32_t SPAWN_ENTITY_KIND_PROJECTILE = 4;
inline constexpr int32_t SPAWN_ENTITY_KIND_CHARACTER = 5;
inline constexpr int32_t SPAWN_SOURCE_LEVEL = -1;
inline constexpr int32_t SPAWN_NO_REACH = -1;
inline constexpr int32_t SPAWN_UNMODELLED_CAST_ID = INT32_MIN_VAL;
inline constexpr int32_t MAX_AFTER_SPAWN_CALLS = 128;

// PlayerCommands constants
inline constexpr int32_t PLAYER_CMD_PLAY_DELAY_TICKS = COMMAND_DELAY_TICKS; // 20
inline constexpr int32_t PLAYER_CMD_PROMISE_TICKS = 60;
inline constexpr int32_t PLAYER_CMD_DROP_WINDOW = 2;
inline constexpr int32_t PLAYER_CMD_SCREEN_CODE = -1;
inline constexpr int32_t PLAYER_CMD_NO_POINT = -1;

// ============================================================================
// PART 1: battle/match/ (11 Java classes)
// ============================================================================

// Ported from BattleTimeline.java @ c82e2d0f
struct BattleTimeline {
    int32_t starting_elixir = 0;

    int32_t section_count = 0;
    int32_t section_lengths[MAX_TIMELINE_SECTIONS] = {};
    int32_t section_types[MAX_TIMELINE_SECTIONS] = {};
    int32_t section_flags[MAX_TIMELINE_SECTIONS] = {};
    int32_t section_flags_count = 0;

    int32_t rate_count = 0;
    int32_t rate_lengths[MAX_TIMELINE_RATES] = {};
    int32_t full_bar_ms[MAX_TIMELINE_RATES] = {};
    int32_t rate_visible[MAX_TIMELINE_RATES] = {};
    uint8_t rate_notify[MAX_TIMELINE_RATES] = {};

    int32_t cooldown_count = 0;
    int32_t cooldown_lengths[MAX_TIMELINE_COOLDOWNS] = {};
    int32_t cooldown_ms[MAX_TIMELINE_COOLDOWNS] = {};

    int32_t event_count = 0;
    int32_t event_times[MAX_TIMELINE_EVENTS] = {};

    constexpr int32_t section_flag(int32_t section) const noexcept {
        return (section >= 0 && section < section_flags_count) ? section_flags[section] : 0;
    }
};

// Ported from Timeline.java @ c82e2d0f
struct Timeline {
    BattleTimeline row = {};

    int32_t events[MAX_TIMELINE_EVENTS] = {};
    int32_t event_count = 0;

    int32_t last_tick = -1;
    int32_t time_ms = 0;
    bool first_advance = false;
    bool frozen = false;
    int32_t frozen_time_ms = 0;
    bool crowns_equal = true;
    int32_t forced_rate_steps = 0;

    int32_t section = 0;
    int32_t section_elapsed_ms = 0;
    int32_t section_length_ms = 0;
    int32_t section_type = TIMELINE_SECTION_NORMAL;

    int32_t rate = 0;
    int32_t rate_elapsed_ms = 0;
    int32_t rate_length_ms = 0;
    int32_t full_bar_ms = 0;

    int32_t cooldown = 0;
    int32_t cooldown_elapsed_ms = 0;
    int32_t cooldown_length_ms = 0;
    int32_t next_card_cooldown_ms = 0;

    int32_t events_passed = 0;

    void init(const BattleTimeline& timeline_row) noexcept;
    void set_crowns_equal(bool equal) noexcept { crowns_equal = equal; }
    void add_forced_rate_steps(int32_t count) noexcept { forced_rate_steps += count; }
    void advance(int32_t tick) noexcept;
    void freeze() noexcept;

    constexpr int32_t section_left_ms() const noexcept {
        int32_t left = section_length_ms - section_elapsed_ms;
        return left > 0 ? left : 0;
    }
    constexpr bool overtime() const noexcept {
        return section_type == TIMELINE_SECTION_OVERTIME;
    }
    bool time_up() const noexcept;

private:
    void load(int32_t s, int32_t r, int32_t c) noexcept;
    void advance_section(int32_t delta) noexcept;
    void advance_rate(int32_t delta) noexcept;
    void advance_cooldown(int32_t delta) noexcept;
};

// Ported from SpellVariant.java @ c82e2d0f
struct SpellVariant {
    struct Option {
        int32_t spell_id = INVALID_ROW_INDEX;
        int32_t trigger = 0;
        int32_t precast_pending_time_ms = 0;
        int32_t cost = 0;
        int32_t elixir_production_stop_time_ms = 0;
    };

    bool valid = false;
    bool use_projected_time_summon = false;
    int32_t option_count = 0;
    Option options[MAX_VARIANT_OPTIONS] = {};

    static constexpr int32_t free_hundredths(int32_t elixir, int32_t max_mana) noexcept {
        if (elixir <= 0) return 0;
        int32_t cap = wrap_mul(max_mana, ELIXIR_SCALE);
        return (elixir < cap ? elixir : cap) / 100;
    }

    int32_t pick(int32_t elixir, int32_t full_bar_ms, int32_t max_mana) const noexcept;
};

// Ported from VariantItem.java @ c82e2d0f
struct VariantItem {
    int32_t index = -1;
    int32_t option = -1;
    int32_t spell_id = INVALID_ROW_INDEX;
    int32_t cost = 0;
    int32_t elixir_production_stop_time_ms = 0;
    bool valid = false;
};

// Ported from MatchCard.java @ c82e2d0f
enum class MatchCardKind : uint8_t {
    TROOP = 0,
    SPELL = 1,
    BUILDING = 2,
    OTHER = 3,
};

struct MatchCardRef {
    int32_t card_id = INVALID_ROW_INDEX;
    int32_t cost = 0;
    int32_t elixir_production_stop_time_ms = 0;
    int32_t dark_elixir_cost = 0;
    int32_t form = MATCH_CARD_FORM_BASIC;
    bool mirror_uses_root_spell = true;
    bool valid = false;
};

struct MatchCard {
    static constexpr int32_t BASIC_FORM = MATCH_CARD_FORM_BASIC;
    static constexpr int32_t EVO_FORM = MATCH_CARD_FORM_EVO;
    static constexpr int32_t HERO_FORM = MATCH_CARD_FORM_HERO;

    int32_t card_id = INVALID_ROW_INDEX;
    int32_t cost = 0;
    bool force_to_starting_hand = false;
    bool omit_from_starting_hand = false;
    int32_t elixir_production_stop_time_ms = 0;
    bool mirror = false;
    bool mirror_uses_root_spell = true;
    int32_t dark_elixir_cost = 0;
    int32_t form = MATCH_CARD_FORM_BASIC;
    MatchCardKind kind = MatchCardKind::TROOP;
    SpellVariant variant = {};
    int32_t evolved_form_count = 0;
    MatchCardRef evolved_forms[MAX_EVOLVED_FORMS] = {};
    bool valid = false;

    constexpr MatchCardRef self_ref() const noexcept {
        return MatchCardRef{
            card_id,
            cost,
            elixir_production_stop_time_ms,
            dark_elixir_cost,
            form,
            mirror_uses_root_spell,
            valid
        };
    }

    bool find_form(int32_t kind_form, MatchCardRef& out) const noexcept;
    MatchCardRef form_row(int32_t kind_form) const noexcept;
    bool has_form(int32_t kind_form) const noexcept;
};

// Ported from EvolutionItem.java @ c82e2d0f
struct EvolutionItem {
    int32_t index = -1;
    int32_t field = EVO_FIELD_NONE;
    MatchCardRef spell = {};
    int32_t cost = 0;
    int32_t count = 0;
};

// Ported from MirrorItem.java @ c82e2d0f
struct MirrorItem {
    int32_t index = -1;
    bool has_repeats = false;
    MatchCardRef repeats = {};
    int32_t mirror_level_field = 0;
    int32_t level_field = 0;
    int32_t cost = 0;
    int32_t field = EVO_FIELD_NONE;
    int32_t count = 0;
    bool valid = true;

    constexpr int32_t level() const noexcept { return level_field + 1; }
};

// Ported from DeckShuffle.java @ c82e2d0f
struct DeckShuffleCard {
    bool present = true;
    bool force_to_starting_hand = false;
    bool omit_from_starting_hand = false;
};

struct DeckShuffle {
    static constexpr int32_t WORDS = 624;
    static constexpr int32_t FIRST_DRAWS = 4;

    int32_t words[WORDS] = {};
    int32_t index = 0;

    void seed(int32_t seed_val) noexcept;
    int32_t next(int32_t bound) noexcept;

    // Computes battle deal order into out_order (returns count written).
    static int32_t order(
        const DeckShuffleCard* cards,
        int32_t card_count,
        int32_t seed_val,
        int32_t* out_order) noexcept;

    static int32_t order(
        const MatchCard* deck,
        int32_t deck_size,
        int32_t seed_val,
        int32_t* out_order) noexcept;
};

// Ported from Hand.java @ c82e2d0f
struct Hand {
    int32_t slots[HAND_SLOTS] = {HAND_EMPTY, HAND_EMPTY, HAND_EMPTY, HAND_EMPTY};
    int32_t queue[MAX_DECK_SIZE] = {};
    int32_t queue_size = 0;
    int32_t cooldown_ms = 0;

    void deal(const int32_t* order, int32_t count) noexcept;
    int32_t slot_of(int32_t deck_index) const noexcept;
    bool rearrange(const int32_t* places, const int32_t* cards, int32_t count) noexcept;
    int32_t remove_from_hand(int32_t slot) noexcept;
    int32_t refill(int32_t next_card_cooldown_ms) noexcept;
};

// Ported from MatchSide.java @ c82e2d0f
struct MatchSide {
    MatchCard deck[MAX_DECK_SIZE] = {};
    int32_t deck_size = 0;
    Hand hand = {};

    int32_t elixir = 0;
    int32_t production_stop_ms = 0;
    int32_t spent = 0;
    int32_t wasted = 0;
    int32_t deploy_counter = 0;

    bool has_last_played = false;
    MatchCard last_played = {};
    int32_t last_played_field = 0;
    int32_t last_played_option = -1;

    bool has_last_played_copy = false;
    MatchCard last_played_copy = {};
    int32_t last_played_copy_field = 0;
    int32_t last_played_copy_option = -1;

    int32_t slot_flags[MAX_DECK_SIZE] = {};
    int32_t evolution_counts[MAX_DECK_SIZE] = {};
    uint8_t counts_unknown[MAX_DECK_SIZE] = {};

    void init(
        const MatchCard* cards,
        int32_t count,
        int32_t starting_elixir,
        const int32_t* flags = nullptr) noexcept;

    bool replace_deck(const MatchCard* cards, int32_t count) noexcept;

    constexpr int32_t whole_elixir() const noexcept { return elixir / ELIXIR_SCALE; }
    constexpr int32_t slot_flag(int32_t index) const noexcept { return slot_flags[index]; }
    constexpr int32_t evolution_count(int32_t index) const noexcept { return evolution_counts[index]; }
    constexpr bool evolution_count_unknown(int32_t index) const noexcept { return counts_unknown[index] != 0; }

    bool is_evolved(int32_t index) const noexcept;
    EvolutionItem item(int32_t index) const noexcept;

    int32_t visit(const Timeline& timeline, int32_t max_mana) noexcept;
    void add(int32_t amount, int32_t max_mana) noexcept;
    void spend(int32_t amount) noexcept;

    void play(int32_t index) noexcept;
    void play(const EvolutionItem& it) noexcept;
    void refused(const EvolutionItem& it) noexcept;
    void placement_refused(const EvolutionItem& it) noexcept;
    void play_variant(const VariantItem& it) noexcept;
    void play_mirror(const MirrorItem& it) noexcept;
    void mirror_refused(const MirrorItem& it) noexcept;

private:
    void regenerate(int32_t full_bar_ms, int32_t max_mana) noexcept;
    void count_evo(int32_t index, int32_t field) noexcept;
    void play_internal(int32_t index, int32_t cost, int32_t production_stop_time_ms) noexcept;
};

// Snapshot of tower liveness and hit points read by LadderMatch
struct MatchTowerState {
    bool king_alive[2] = {true, true};
    int32_t king_hp[2] = {0, 0};
    Vec2i king_pos[2] = {};
    int32_t princess_count[2] = {2, 2};
    int32_t princess_hp[2][2] = {};
};

// Result of LadderMatch::update_step (drives BattleWorld's circle kills and entity tick gate)
struct MatchUpdateResult {
    bool tick_entities = true;
    uint8_t fallen_king_mask = 0; // bit 0 = side 0, bit 1 = side 1
    int32_t circle_radius[2] = {0, 0};
};

// Callbacks for LadderMatch::tiebreak_step (zero heap allocation)
struct TiebreakCallbacks {
    void* ctx = nullptr;
    // Clears field entities once per step; returns number removed/killed.
    int32_t (*clear_field)(void* ctx) = nullptr;
    // Runs one battle update + entity tick; returns whether entities ticked.
    bool (*run_update)(void* ctx) = nullptr;
    // Applies drain damage `step` to every standing tower (side 0 princesses, king 0, side 1 princesses, king 1).
    void (*drain_towers)(void* ctx, int32_t step) = nullptr;
    // Runs holder cleanup immediately after drain when a tower hits 0 or lowest towers tie.
    void (*holder_cleanup)(void* ctx) = nullptr;
    // Refreshes MatchTowerState after drain/cleanup.
    void (*read_towers)(void* ctx, MatchTowerState& out) = nullptr;
    // Runs damage drain + holder cleanup at the end of every tiebreaker step.
    void (*step_end_drain_cleanup)(void* ctx) = nullptr;
    // Runs due battle commands at the tail of every tiebreaker step.
    void (*run_commands)(void* ctx) = nullptr;
    // Marks world.hitsHeld = true.
    void (*set_hits_held)(void* ctx, bool held) = nullptr;
};

struct LadderMatchConfig {
    BattleTimeline timeline = {};
    int32_t max_mana = 10;
    int32_t mirror_level_offset = 1;
    int32_t mirror_evo_level_offset = 1;
    int32_t start_cooldown_ticks = 0;
    int32_t end_delay_ms = 4000;
    int32_t arena_length = ARENA_H; // 32000
};

// Ported from LadderMatch.java @ c82e2d0f
struct LadderMatch {
    Timeline timeline = {};

    int32_t max_mana = 10;
    int32_t mirror_level_offset = 1;
    int32_t mirror_evo_level_offset = 1;
    int32_t start_cooldown_ticks = 0;
    int32_t end_delay_ms = 4000;
    int32_t arena_length = ARENA_H;

    MatchSide sides[2] = {};
    int32_t shuffle_draws[2] = {};

    int32_t excluded_evolution_count[2] = {};
    int32_t excluded_evolutions[2][MAX_EXCLUDED_EVOLUTIONS] = {};

    bool ended = false;
    int32_t end_timer_ms = 0;
    int32_t winner = 0;
    int32_t circle_ms = 0;
    bool last_ticked = false;
    int32_t tiebreak_ms = 0;
    bool tiebreak_done = false;

    static bool check_slots(
        const MatchCard* deck,
        int32_t deck_size,
        const int32_t* flags) noexcept;

    static bool slot_holds(const MatchCard& card, int32_t flags) noexcept;

    bool init(
        const LadderMatchConfig& cfg,
        const MatchCard* deck0,
        int32_t deck0_size,
        const int32_t* flags0,
        int32_t player_word0,
        const MatchCard* deck1,
        int32_t deck1_size,
        const int32_t* flags1,
        int32_t player_word1,
        BattleRandom& rng,
        const int32_t* excl0 = nullptr,
        int32_t excl0_count = 0,
        const int32_t* excl1 = nullptr,
        int32_t excl1_count = 0) noexcept;

    bool is_excluded_evolution(int32_t side, int32_t card_id) const noexcept;

    int32_t crowns(int32_t side, const MatchTowerState& towers) const noexcept;
    bool decided(const MatchTowerState& towers) const noexcept;
    bool is_over(const MatchTowerState& towers) const noexcept;
    bool tiebreaker_armed(const MatchTowerState& towers) const noexcept;

    // Lifecycle hooks matching BattleMode in LadderMatch.java
    void before_commands(const MatchTowerState& towers) noexcept;
    bool replaces_step(const MatchTowerState& towers, const TiebreakCallbacks& cb);
    MatchUpdateResult update(int32_t tick, const MatchTowerState& towers) noexcept;
    void after_tick(bool ticked, const MatchTowerState& towers) noexcept;
    void after_update(bool ticked, const MatchTowerState& towers) noexcept;
    void end(const MatchTowerState& towers) noexcept;

    int32_t king_visit(int32_t side) noexcept;

    static constexpr int32_t drain_step(int32_t lowest) noexcept {
        if (lowest < 21) return 1;
        if (lowest < 200) return 10;
        if (lowest < 500) return 20;
        return lowest < 1000 ? 40 : 50;
    }

    static int32_t lowest_tower(int32_t side, const MatchTowerState& towers) noexcept;
    static int32_t lowest_tower(const MatchTowerState& towers) noexcept;
    static bool lowest_tied(const MatchTowerState& towers) noexcept;

    static bool circle_inside(
        int32_t px, int32_t py, int32_t cx, int32_t cy, int32_t radius) noexcept;

    // Deck, gate, item, and play APIs
    int32_t deck_index(int32_t side, int32_t card_id) const noexcept;
    int32_t gate(
        int32_t side, int32_t index, int32_t tick, const MatchTowerState& towers) const noexcept;
    int32_t gate(
        int32_t side,
        int32_t index,
        int32_t cost,
        int32_t tick,
        const MatchTowerState& towers) const noexcept;

    EvolutionItem item(int32_t side, int32_t index) const noexcept;
    MirrorItem mirror_item(int32_t side, int32_t index, int32_t level) const noexcept;
    MirrorItem mirror_item_of(
        int32_t side, int32_t index, int32_t level, const EvolutionItem& played) const noexcept;
    int32_t pick_option(int32_t side, int32_t card_id, int32_t promised) const noexcept;
    VariantItem variant_item(int32_t side, int32_t index, int32_t option) const noexcept;

    void play(int32_t side, int32_t index) noexcept;
    void play(int32_t side, const EvolutionItem& it) noexcept;
    void refused(int32_t side, const EvolutionItem& it) noexcept;
    void placement_refused(int32_t side, const EvolutionItem& it) noexcept;
    void mirror_refused(int32_t side, const MirrorItem& it) noexcept;
    void play_mirror(int32_t side, const MirrorItem& it) noexcept;
    void play_variant(int32_t side, const VariantItem& it) noexcept;

private:
    MirrorItem build_mirror_item(
        int32_t side,
        int32_t index,
        int32_t level,
        bool has_last,
        const MatchCard& last,
        int32_t field,
        int32_t option) const noexcept;
    static bool repeated_card(
        const MatchCard& last, int32_t field, int32_t played, MatchCardRef& out) noexcept;
};

// ============================================================================
// PART 2: battle/deploy/ (8 Java classes) + CellMapView & LaneAssignment
// ============================================================================

// Read-only POD view of 500-unit routing cell grid (avoids colliding with TileMap in W1-M3)
struct CellMapView {
    int32_t width = 0;
    int32_t height = 0;
    const uint8_t* cells = nullptr;

    constexpr int32_t width_units() const noexcept { return width * DEPLOY_CELL_UNITS; }
    constexpr int32_t height_units() const noexcept { return height * DEPLOY_CELL_UNITS; }
    constexpr bool contains(int32_t col, int32_t row) const noexcept {
        return col >= 0 && row >= 0 && col < width && row < height;
    }
    constexpr uint8_t bits(int32_t col, int32_t row) const noexcept {
        return cells[row * width + col] & DEPLOY_ROUTING_BITS_MASK;
    }
};

// Exact port of LaneAssignment.lane(TileMap, x, y, referenceX, flag) @ c82e2d0f
int32_t deploy_lane_assignment(
    const CellMapView& map, int32_t x, int32_t y, int32_t reference_x, int32_t flag) noexcept;

// Minimal POD subset of UnitData read by deploy/ and spawn/ (avoids colliding with UnitData in W1-M2)
struct DeployUnitInfo {
    int32_t unit_id = INVALID_ROW_INDEX;
    int32_t collision_radius = 0;
    int32_t tile_size_override = 0;
    int32_t spawn_radius = 0;
    int32_t spawn_angle_shift = 0;
    int32_t deploy_time_ms = 0;
    int32_t flying_height = 0;
    int32_t spawn_pathfind_speed = 0;
    int32_t no_deploy_size_w = 0;
    int32_t no_deploy_size_h = 0;
    bool building = false;
    bool summoner_tower = false;
    bool king = false;
    bool champion = false;
};

// Ported from DeployCard.java @ c82e2d0f
struct DeployListed {
    DeployUnitInfo unit = {};
    int32_t offset_x = 0;
    int32_t offset_y = 0;
    int32_t delay_ms = 0;
};

struct DeployCard {
    int32_t card_id = INVALID_ROW_INDEX;
    bool has_unit = false;
    DeployUnitInfo unit = {};
    int32_t count = 1;
    bool has_secondary = false;
    DeployUnitInfo secondary = {};
    int32_t secondary_count = 0;
    int32_t summon_radius = 0;
    int32_t summon_width = 0;
    int32_t summon_deploy_delay_ms = 0;
    int32_t summon_deploy_delay_second_ms = 0;
    bool can_deploy_on_enemy_side = false;
    bool can_place_on_buildings = false;
    bool can_place_on_water = false;
    bool full_lane_deploy = false;
    bool touchdown_limited_deploy = false;
    int32_t deploy_w_tile_margin = 0;
    int32_t deploy_start_y = 0;
    int32_t deploy_end_y = 0;
    int32_t projectile_id = INVALID_ROW_INDEX;
    int32_t area_effect_id = INVALID_ROW_INDEX;
    bool has_search_unit = false;
    DeployUnitInfo search_unit = {};
    bool spell_as_deploy = false;
    int32_t radius = 0;
    int32_t multiple_projectiles = 0;
    int32_t projectile_waves = 0;
    int32_t projectile_wave_interval_ms = 0;
    int32_t projectile_interval_ms = 0;
    int32_t listed_count = 0;
    DeployListed listed[MAX_DEPLOY_LISTED] = {};
    bool list_offsets_x_mirrored = false;
    bool group = false;
    int32_t on_execute_action_id = INVALID_ROW_INDEX;
    bool names_character = true;

    constexpr bool is_spell() const noexcept { return !has_unit; }
    constexpr bool casts() const noexcept {
        return is_spell() || projectile_id != INVALID_ROW_INDEX;
    }
    constexpr int32_t primary_count() const noexcept { return names_character ? count : 0; }
    constexpr int32_t secondary_total() const noexcept {
        return has_secondary ? secondary_count : 0;
    }
    constexpr int32_t total() const noexcept {
        return is_spell() ? 0 : primary_count() + secondary_total() + listed_count;
    }

    const DeployUnitInfo& unit_at(int32_t index) const noexcept;
    const DeployUnitInfo* placement_unit() const noexcept;
    const DeployUnitInfo* champion() const noexcept;
    bool summons_champion() const noexcept { return champion() != nullptr; }

    DeployCard with_staggers(int32_t delay_ms, int32_t delay_second_ms) const noexcept;
    DeployCard with_stagger_of(const DeployCard& deck_card) const noexcept;
};

// Ported from MaskEntity.java @ c82e2d0f
struct MaskEntity {
    bool alive = false;
    int32_t side = 0;
    int32_t x = 0;
    int32_t y = 0;
    bool summoner_tower = false;
    bool summoner = false;
    bool building = false;
    int32_t no_deploy_size_w = 0;
    int32_t no_deploy_size_h = 0;
    int32_t footprint = 0;

    constexpr int32_t team() const noexcept {
        return side == MATCH_NEUTRAL_SIDE ? 2 : (side & 1);
    }
};

// Ported from DeployMask.java @ c82e2d0f
struct DeployMaskGrid {
    int32_t stride = 0;
    int32_t rows = 0;
    uint8_t open[MAX_DEPLOY_MASK_TILES] = {};

    constexpr int32_t size() const noexcept { return stride * rows; }
    constexpr bool at(int32_t col, int32_t row) const noexcept {
        return open[row * stride + col] != 0;
    }
};

struct DeployMask {
    static constexpr bool reads(const MaskEntity& e) noexcept {
        return e.alive && (e.building || e.summoner);
    }

    static DeployMaskGrid build(
        int32_t stride,
        int32_t rows,
        const MaskEntity* entities,
        int32_t entity_count,
        bool own_team0,
        bool enemy_ok,
        bool on_buildings,
        bool touchdown,
        bool full_lane,
        int32_t start_y,
        int32_t end_y) noexcept;
};

// Ported from MapCheck.java @ c82e2d0f
struct MapCheck {
    static int32_t check(
        const CellMapView& map, const DeployCard& card, int32_t x, int32_t y) noexcept;
    static bool cell_ok(
        const CellMapView& map, int32_t col, int32_t row, const DeployCard& card) noexcept;
};

// Ported from PlacementSearch.java @ c82e2d0f
struct PlacementSearch {
    static constexpr int32_t footprint(const DeployUnitInfo& unit) noexcept {
        if (unit.tile_size_override > 0) return unit.tile_size_override;
        return (unit.collision_radius + 499) / 500 + 1;
    }

    static constexpr int32_t snap(const DeployUnitInfo& unit, int32_t v) noexcept {
        int32_t t = (v / 1000) * 1000;
        if (unit.building && (footprint(unit) & 1) == 0) return t;
        return t + 500;
    }

    static constexpr int32_t squared_distance(
        int32_t ax, int32_t ay, int32_t bx, int32_t by) noexcept {
        return fixed::squared_distance(ax, ay, bx, by);
    }

    static MaskEntity mask_entity(
        const DeployUnitInfo& data, int32_t side, int32_t x, int32_t y, bool alive) noexcept;

    static DeployMaskGrid mask(
        const CellMapView& map,
        const DeployCard& card,
        int32_t side,
        const MaskEntity* entities,
        int32_t entity_count) noexcept;

    static bool find(
        const CellMapView& map,
        const DeployCard& card,
        int32_t x,
        int32_t y,
        int32_t side,
        const DeployMaskGrid& mask_grid,
        bool symmetrical_snap,
        Vec2i& out_pos) noexcept;

    static DeployMaskGrid landing_tiles(
        const CellMapView& map,
        const DeployCard& card,
        const DeployMaskGrid& mask_grid) noexcept;
};

// Ported from Formation.java @ c82e2d0f
struct Formation {
    static Vec2i offset(
        int32_t index,
        int32_t primary_count,
        int32_t radius,
        int32_t width,
        int32_t side_flag,
        int32_t lane_selector,
        int32_t angle_shift,
        int32_t secondary_count,
        bool allow_reflection,
        bool lane_sequence) noexcept;
};

// Ported from InitialDelay.java @ c82e2d0f
struct InitialDelay {
    int32_t state = UNIT_START_STATE_NONE;
    int32_t wait_ms = -1;

    static InitialDelay select(
        int32_t index,
        int32_t primary_count,
        int32_t deploy_time_ms,
        int32_t summon_delay_ms,
        int32_t secondary_delay_ms,
        bool first_unit_is_building,
        int32_t list_delay_ms) noexcept;
};

// Ported from CardPlacement.java @ c82e2d0f
struct PlacedUnit {
    int32_t index = 0;
    DeployUnitInfo unit = {};
    int32_t dx = 0;
    int32_t dy = 0;
    int32_t x = 0;
    int32_t y = 0;
    int32_t lane = 0;
    bool tunnels = false;
    InitialDelay start = {};
};

struct CardPlacementResult {
    int32_t code = MAP_CHECK_OK;
    int32_t x = 0;
    int32_t y = 0;
    bool has_interval = false;
    int32_t interval_lo = 0;
    int32_t interval_hi = 0;
    int32_t origin_lane = 0;
    int32_t unit_count = 0;
    PlacedUnit units[MAX_PLACED_UNITS] = {};

    constexpr bool placed() const noexcept { return code == 0; }
};

struct CardPlacement {
    static bool search(
        const CellMapView& map,
        const DeployCard& card,
        int32_t x,
        int32_t y,
        int32_t side,
        const MaskEntity* entities,
        int32_t entity_count,
        bool symmetrical_snap,
        Vec2i& out_pos) noexcept;

    static Vec2i list_offset(
        const DeployListed& listed,
        bool mirrored,
        int32_t side,
        int32_t x,
        int32_t width_cells,
        bool lane_mirrored_list = false) noexcept;

    static bool column_interval(
        const DeployMaskGrid& mask_grid,
        int32_t x,
        int32_t side,
        int32_t height_cells,
        int32_t& out_lo,
        int32_t& out_hi) noexcept;

    static CardPlacementResult place(
        const CellMapView& map,
        const DeployCard& card,
        int32_t x,
        int32_t y,
        int32_t side,
        const MaskEntity* entities,
        int32_t entity_count,
        bool symmetrical_snap,
        bool lane_sequence,
        bool lane_mirrored_list = false) noexcept;
};

// ============================================================================
// PART 3: battle/spawn/ (10 Java classes)
// ============================================================================

// Ported from SpawnObject.java @ c82e2d0f
struct SpawnObject {
    int32_t x = 0;
    int32_t y = 0;
    int32_t side = 0;
    int32_t kind = 0;
    bool is_character = false;
    int32_t prestige = 0;
    int32_t packed_level = 0;
    int32_t entity_id = INVALID_ENTITY_ID;
    int32_t cast_id = SPAWN_UNMODELLED_CAST_ID;
};

// Ported from SpawnRow.java @ c82e2d0f
struct SpawnRow {
    bool to_location = false;
    DeployUnitInfo spawn_data = {};
    bool has_spawn_data_clone = false;
    DeployUnitInfo spawn_data_clone = {};
    int32_t count = 1;
    int32_t spawn_radius = 0;
    int32_t deploy_time_ms = 0;
    int32_t spawn_level_index = SPAWN_SOURCE_LEVEL;
    bool use_deploy = false;
    bool is_enemy = false;
    bool is_death_spawn = true;
    bool is_spawn_const_priority = false;
    bool spawn_pushback = false;
    bool ignore_effects = false;
    bool use_morph = false;
    bool add_to_source_group = false;
    bool spawn_as_clone = false;
    bool inherit_prestige_from_parent = false;
    bool parent_go_as_source = false;
    bool share_context = false;
    bool validate_placement_as_building = false;
    int32_t action_to_run_on_spawned_id = INVALID_ROW_INDEX;
    int32_t absolute_x = 0;
    int32_t absolute_y = 0;
    int32_t relative_x = 0;
    int32_t relative_y = 0;
    int32_t mirrored_x = 0;
    int32_t mirrored_y = 0;
    bool has_x_expr = false;
    int32_t x_expr_value = 0;
    bool has_y_expr = false;
    int32_t y_expr_value = 0;
};

// Ported from SpawnArguments.java @ c82e2d0f
struct SpawnArguments {
    DeployUnitInfo configuration = {};
    int32_t x = 0;
    int32_t y = 0;
    int32_t count = 0;
    bool has_source = false;
    SpawnObject source = {};
    bool no_offset = false;
    int32_t radius = 0;
    int32_t deploy_time_ms = 0;
    bool morph = false;
    bool const_priority = false;
    bool death_spawn = false;
    bool ignore_effects = false;
    bool enemy = false;
    int32_t level = SPAWN_SOURCE_LEVEL;
    bool use_deploy = false;
    int32_t action_id = INVALID_ROW_INDEX;
    bool spawn_pushback = false;
    int32_t prestige = 0;
};

// Ported from SpawnPerform.java @ c82e2d0f
enum class AfterSpawnKind : uint8_t {
    SCHEDULE = 0,
    GROUP_LINK = 1,
    CHAMPION = 2,
    CLONE = 3,
};

struct AfterSpawnCall {
    AfterSpawnKind kind = AfterSpawnKind::SCHEDULE;
    int32_t child = 0;
};

struct AfterSpawnList {
    int32_t count = 0;
    AfterSpawnCall calls[MAX_AFTER_SPAWN_CALLS] = {};
};

using BuildingPlacementFn = Vec2i (*)(int32_t x, int32_t y, void* ctx);

struct SpawnPerform {
    static SpawnArguments arguments(
        const SpawnRow& row,
        const SpawnObject& owner,
        const SpawnObject* instigator,
        bool has_target,
        bool two_versus_two,
        BuildingPlacementFn placement_fn = nullptr,
        void* placement_ctx = nullptr) noexcept;

    static AfterSpawnList after_spawn(
        const SpawnRow& row,
        const SpawnObject* source,
        bool has_target,
        bool champion,
        int32_t children) noexcept;

    static int32_t location_x(
        const SpawnRow& row, const SpawnObject& source, bool two_versus_two) noexcept;
    static int32_t location_y(
        const SpawnRow& row, const SpawnObject& source, bool two_versus_two) noexcept;
};

// Ported from SpawnPassable.java @ c82e2d0f
using CellFlagsFn = int32_t (*)(int32_t col, int32_t row, void* ctx);

struct SpawnPassable {
    static bool passable(
        const CellMapView& map, int32_t x, int32_t y, int32_t collision_radius) noexcept;

    static bool passable(
        int32_t width,
        int32_t height,
        CellFlagsFn cell_fn,
        void* ctx,
        int32_t x,
        int32_t y,
        int32_t collision_radius) noexcept;
};

// Ported from SpawnPlacement.java @ c82e2d0f
using SpawnPassableFn = bool (*)(int32_t x, int32_t y, void* ctx);

struct SpawnPlacement {
    static Vec2i ring(
        int32_t x,
        int32_t y,
        int32_t index,
        int32_t count,
        int32_t total,
        int32_t turn,
        int32_t radius) noexcept;

    static Vec2i mirrored(
        Vec2i at, int32_t x, int32_t y, int32_t lane, int32_t team) noexcept;

    static bool position(
        int32_t x,
        int32_t y,
        int32_t index,
        int32_t count,
        bool no_offset,
        int32_t radius,
        int32_t turn,
        int32_t reach,
        int32_t team,
        int32_t arena_width,
        SpawnPassableFn passable_fn,
        void* passable_ctx,
        Vec2i& out_pos) noexcept;

    static bool position(
        int32_t x,
        int32_t y,
        int32_t index,
        int32_t count,
        bool no_offset,
        int32_t radius,
        SpawnPassableFn passable_fn,
        void* passable_ctx,
        Vec2i& out_pos) noexcept;
};

// Ported from SpawnHost.java, SpawnCharacters.java, SpawnAreaEffect.java, SpawnProjectile.java @ c82e2d0f
struct SpawnAreaEffectSpec {
    int32_t area_effect_id = INVALID_ROW_INDEX;
    bool parent_go_as_source = false;
    int32_t offset_x = 0;
    int32_t offset_y = 0;
    bool has_location_xy = false;
    int32_t loc_x = 0;
    int32_t loc_y = 0;
    int32_t on_spawned_action_id = INVALID_ROW_INDEX;
    bool share_context = false;
    int32_t context_id = -1;

    bool resolve_source(
        const SpawnObject& owner,
        const SpawnObject* instigator,
        SpawnObject& out_source) const noexcept;
};

struct SpawnProjectileSpec {
    int32_t projectile_id = INVALID_ROW_INDEX;
    int32_t start_height = 0;
    bool has_aim_x = false;
    int32_t aim_x = 0;
    bool has_aim_y = false;
    int32_t aim_y = 0;
    bool spawn_class = false;
    bool parent_go_as_source = false;
    bool has_context_target_key = false;
    int32_t context_target_key = 0;
    bool use_scratch = false;
    int32_t start_offset = 0;

    constexpr bool reads_cause() const noexcept { return !parent_go_as_source; }
    constexpr bool valid_source(int32_t owner_id, int32_t instigator_id) const noexcept {
        return parent_go_as_source || (instigator_id != INVALID_ENTITY_ID && instigator_id == owner_id);
    }
};

struct SpawnHostCallbacks {
    void* ctx = nullptr;
    BuildingPlacementFn building_placement = nullptr;
    Vec2i (*building_placement_ex)(
        void* ctx,
        int32_t x,
        int32_t y,
        const SpawnObject& owner,
        const DeployUnitInfo& child) = nullptr;
    // Spawns characters and writes child entity IDs into out_child_ids (up to max_children), returns count.
    int32_t (*spawn_characters)(
        void* ctx,
        const SpawnArguments& args,
        int32_t* out_child_ids,
        int32_t max_children) = nullptr;
    void (*link_into_group)(void* ctx, int32_t source_id, int32_t child_id) = nullptr;
    void (*hand_over_champion)(void* ctx, int32_t source_id, int32_t child_id) = nullptr;
    void (*spawn_area_effect)(
        void* ctx,
        const SpawnAreaEffectSpec& spec,
        const SpawnObject& owner,
        const SpawnObject& source,
        int32_t pass_phase) = nullptr;
    void (*spawn_projectile)(
        void* ctx,
        const SpawnProjectileSpec& spec,
        const SpawnObject& owner,
        bool has_target_id,
        int32_t target_id,
        int32_t pass_phase) = nullptr;
};

struct SpawnCharactersSpec {
    SpawnRow spawn = {};

    constexpr bool reads_cause() const noexcept { return !spawn.parent_go_as_source; }

    // Executes SpawnCharacters.start() via zero-alloc SpawnHostCallbacks.
    // Returns true on success, false if source missing or unmodelled after-spawn call present.
    bool execute(
        const SpawnObject& owner,
        const SpawnObject* instigator,
        const SpawnHostCallbacks& host) const noexcept;
};

// ============================================================================
// PART 4: PlayerCommands POD Promise / Pending Command Tracker
// Ported from battle/unit/PlayerCommands.java @ c82e2d0f
// ============================================================================
enum class PlayerRefusal : uint8_t {
    NONE = 0,
    MATCH_OVER,
    KING_DEAD,
    NOT_IN_HAND,
    START_COOLDOWN,
    CARD_PENDING,
    NOT_ENOUGH_ELIXIR,
    NO_TILE,
    NO_CHAMPION,
    COOLDOWN,
    NO_CHARGES,
    NOT_CHAMPION,
    ABILITY_PENDING,
    CLONE,
    FROZEN,
    ABILITY_DISABLED,
};

enum class PlayerCommandKind : uint8_t {
    CARD = 0,
    MIRROR = 1,
    VARIANT = 2,
    ABILITY = 3,
};

enum class PromiseStanding : uint8_t {
    WAITING = 0,
    KEPT = 1,
    DROPPING = 2,
    RELEASED = 3,
};

struct PlayerGiving {
    PlayerRefusal refusal = PlayerRefusal::NONE;
    int32_t code = 0;
    int32_t given_tick = 0;
    int32_t run_tick = 0;
    int32_t cost = 0;
    int32_t x = PLAYER_CMD_NO_POINT;
    int32_t y = PLAYER_CMD_NO_POINT;

    constexpr bool given() const noexcept { return refusal == PlayerRefusal::NONE; }
};

struct GivenCommand {
    int32_t command_id = 0;
    int32_t side = 0;
    PlayerCommandKind kind = PlayerCommandKind::CARD;
    int32_t deck_index = -1;
    int32_t run_tick = 0;
    int32_t expires_tick = 0;
    int32_t cost = 0;
    bool has_run = false;
    bool placed = false;
    EvolutionItem played_evo = {};
    // Submission-time owner-visible description, surviving caster removal.
    // Never used to resolve the actual play or compute the simulation hash.
    int32_t observed_card_row = INVALID_ROW_INDEX;
    int32_t observed_ability_row = INVALID_ROW_INDEX;
    int32_t observed_x = 0, observed_y = 0;
};

struct PlayerCommandTracker {
    int32_t count = 0;
    GivenCommand commands[MAX_COMMANDS_QUEUE] = {};

    static constexpr int32_t stamp(int32_t tick) noexcept { return tick > 1 ? tick : 1; }

    static constexpr bool beyond_own_edge(
        int32_t side, int32_t y, int32_t arena_height_units) noexcept {
        return side == 0 ? (y < 0) : (y >= arena_height_units);
    }

    static PlayerRefusal play_refusal(int32_t gate_code) noexcept;

    PromiseStanding standing(const GivenCommand& cmd, int32_t current_tick) const noexcept;
    void promised_split(
        int32_t side, int32_t current_tick, int32_t& out_sure, int32_t& out_dropping) const noexcept;
    int32_t promised(int32_t side, int32_t current_tick) const noexcept;
    bool is_pending(int32_t side, int32_t deck_index, int32_t current_tick) const noexcept;

    static constexpr bool covers(int32_t whole_elixir, int32_t cost, int32_t set_aside) noexcept {
        int32_t free_elixir = whole_elixir - set_aside;
        if (free_elixir < 0) free_elixir = 0;
        return free_elixir >= cost;
    }

    bool record(const GivenCommand& cmd) noexcept;
    bool mark_run(int32_t command_id, bool was_placed, const EvolutionItem& evo = {}) noexcept;
    bool withdraw(int32_t command_id) noexcept;
};

// ============================================================================
// POD / Zero-Allocation Compile-Time Guarantees
// ============================================================================
static_assert(std::is_trivially_copyable_v<BattleTimeline>, "BattleTimeline must be POD");
static_assert(std::is_trivially_copyable_v<Timeline>, "Timeline must be POD");
static_assert(std::is_trivially_copyable_v<SpellVariant>, "SpellVariant must be POD");
static_assert(std::is_trivially_copyable_v<VariantItem>, "VariantItem must be POD");
static_assert(std::is_trivially_copyable_v<MatchCard>, "MatchCard must be POD");
static_assert(std::is_trivially_copyable_v<EvolutionItem>, "EvolutionItem must be POD");
static_assert(std::is_trivially_copyable_v<MirrorItem>, "MirrorItem must be POD");
static_assert(std::is_trivially_copyable_v<DeckShuffle>, "DeckShuffle must be POD");
static_assert(std::is_trivially_copyable_v<Hand>, "Hand must be POD");
static_assert(std::is_trivially_copyable_v<MatchSide>, "MatchSide must be POD");
static_assert(std::is_trivially_copyable_v<LadderMatch>, "LadderMatch must be POD");
static_assert(std::is_trivially_copyable_v<DeployCard>, "DeployCard must be POD");
static_assert(std::is_trivially_copyable_v<MaskEntity>, "MaskEntity must be POD");
static_assert(std::is_trivially_copyable_v<DeployMaskGrid>, "DeployMaskGrid must be POD");
static_assert(std::is_trivially_copyable_v<InitialDelay>, "InitialDelay must be POD");
static_assert(std::is_trivially_copyable_v<CardPlacementResult>, "CardPlacementResult must be POD");
static_assert(std::is_trivially_copyable_v<SpawnObject>, "SpawnObject must be POD");
static_assert(std::is_trivially_copyable_v<SpawnRow>, "SpawnRow must be POD");
static_assert(std::is_trivially_copyable_v<SpawnArguments>, "SpawnArguments must be POD");
static_assert(std::is_trivially_copyable_v<AfterSpawnList>, "AfterSpawnList must be POD");
static_assert(std::is_trivially_copyable_v<PlayerCommandTracker>, "PlayerCommandTracker must be POD");

} // namespace crsim
