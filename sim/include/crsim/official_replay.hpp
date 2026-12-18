// Ported from crforge core/src/main/java/org/crforge/core/battle/replay/{CommandTypes,ContentFields,ReplayBattle,ReplayCapture,ReplayDataIds,ReplayFormat,ReplayScenario,ScenarioPlan,ScenarioShape,UnsupportedScenarioException}.java
// and conformance/src/main/java/org/crforge/conformance/{SmokeObserver,SmokeSchema,ReferenceComparison,ReplaySmokeRun}.java
// @ c82e2d0f (https://github.com/voonhous/crforge)
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "crsim/combat_target.hpp"
#include "crsim/core_types.hpp"
#include "crsim/data_tables.hpp"
#include "crsim/match_deploy.hpp"

namespace crsim {

// ============================================================================
// Constants (exact crforge replay & smoke schema constants)
// ============================================================================
inline constexpr int32_t REPLAY_SUPPORT_CARD_TABLE_ID = 159;
inline constexpr int32_t REPLAY_GAME_MODE_TABLE_ID = 72;
inline constexpr int32_t REPLAY_ARENA_TABLE_ID = 54;
inline constexpr int32_t REPLAY_LOCATION_TABLE_ID = 15;
inline constexpr int32_t REPLAY_CARD_TABLE_CHARACTERS_ID = 26;
inline constexpr int32_t REPLAY_CARD_TABLE_BUILDINGS_ID = 27;
inline constexpr int32_t REPLAY_CARD_TABLE_OTHER_ID = 28;
inline constexpr int32_t REPLAY_CARD_TABLE_EVOLVED_ID = 13;
inline constexpr int32_t REPLAY_CARD_TABLE_HERO_ID = 203;

inline constexpr int32_t REPLAY_ENTITY_KIND_AREA_EFFECT = 3;
inline constexpr int32_t REPLAY_ENTITY_KIND_PROJECTILE = 4;
inline constexpr int32_t REPLAY_ENTITY_KIND_CHARACTER = 5;
inline constexpr int32_t REPLAY_ENTITY_IDS_PER_KIND = 1000000;

inline constexpr int32_t REPLAY_GENERATED_KING_LEVEL = 0;
inline constexpr int32_t REPLAY_V14_KING_LEVEL = 1;
inline constexpr int32_t REPLAY_NO_EMOTES_CHOICES = 1;

// Packed play item (`sel.pd`) bitfield layout (ReplayScenario.java)
inline constexpr uint32_t ITEM_FIELD_MASK = 0xFu;
inline constexpr uint32_t ITEM_OPTION_SHIFT = 4u;
inline constexpr uint32_t ITEM_OPTION_MASK = 0x7u;
inline constexpr uint32_t ITEM_COUNT_SHIFT = 7u;
inline constexpr uint32_t ITEM_COUNT_MASK = 0x7u;
inline constexpr uint32_t ITEM_LEVEL_SHIFT = 10u;
inline constexpr uint32_t ITEM_LEVEL_MASK = 0x7Fu;
inline constexpr uint32_t ITEM_COSMETIC_SHIFT = 17u;
inline constexpr uint32_t ITEM_COSMETIC_MASK = 0x3u;
inline constexpr uint32_t ITEM_FLAGS_SHIFT = 19u;
inline constexpr uint32_t ITEM_FLAGS_MASK = 0x7u;
inline constexpr uint32_t ITEM_INDEX_SHIFT = 22u;
inline constexpr uint32_t ITEM_INDEX_MASK = 0x3Fu;
inline constexpr uint32_t ITEM_COST_SHIFT = 28u;

inline constexpr int32_t MODELLED_SLOT_FLAGS = SLOT_FLAG_EVOLUTION | SLOT_FLAG_HERO;

// ============================================================================
// UnsupportedScenarioError (ports UnsupportedScenarioException.java)
// ============================================================================
class UnsupportedScenarioError : public std::runtime_error {
public:
    UnsupportedScenarioError(std::string feature, std::string input)
        : std::runtime_error(feature + ": " + input),
          feature_(std::move(feature)),
          input_(std::move(input)) {}

    const std::string& feature() const noexcept { return feature_; }
    const std::string& input() const noexcept { return input_; }

private:
    std::string feature_;
    std::string input_;
};

// ============================================================================
// SHA-256 Utilities (pure C++17, zero external dependencies)
// ============================================================================
std::string sha256_hex(const uint8_t* data, size_t len);
std::string sha256_hex(std::string_view text);
std::string sha256_file_hex(const std::string& path, bool normalize_crlf_to_lf = false);
bool verify_file_sha256(
    const std::string& path,
    std::string_view expected_hex,
    bool allow_crlf_fallback = false,
    bool* out_used_crlf_fallback = nullptr,
    std::string* out_actual_hex = nullptr);

// ============================================================================
// SmokeSchema & Official Reference Manifest (`reference.json`)
// ============================================================================
enum class SmokeSchema : uint8_t {
    V1 = 1, // "crforge.native-battle-smoke.v1"
    V2 = 2, // "crforge.native-battle-smoke.v2"
};

inline constexpr std::string_view smoke_schema_id(SmokeSchema s) noexcept {
    return s == SmokeSchema::V2 ? "crforge.native-battle-smoke.v2"
                                : "crforge.native-battle-smoke.v1";
}

inline constexpr std::string_view smoke_schema_scope(SmokeSchema s) noexcept {
    return s == SmokeSchema::V2
        ? "tick/rng/live-entity-position/character-hp-state/hand-elixir/stopped"
        : "tick/rng/live-entity-position/character-hp-state/hand-elixir";
}

inline constexpr bool smoke_schema_terminal(SmokeSchema s) noexcept {
    return s == SmokeSchema::V2;
}

SmokeSchema parse_smoke_schema_id(std::string_view schema_id);

struct OfficialReferenceManifest {
    SmokeSchema schema = SmokeSchema::V1;
    std::string schema_id;
    int32_t ticks = 0;
    int32_t executed_ticks = 0;
    int32_t observations = 0;
    std::string trace_sha256;
    std::string scenario_sha256;
    bool has_termination = false;
    std::string termination_reason;
    int32_t termination_tick = 0;
};

OfficialReferenceManifest parse_reference_manifest(std::string_view json_text);
OfficialReferenceManifest load_reference_manifest(const std::string& path);

// ============================================================================
// Official Native Observation (`crforge.native-battle-smoke.v1/v2`)
// ============================================================================
struct OfficialEntityObservation {
    int32_t id = 0;
    int32_t side = 0;
    int32_t x = 0;
    int32_t y = 0;
    bool is_character = false; // true iff character/building/tower ("row" present)
    std::string row;
    int32_t state = 0;
    bool has_hitpoints = false; // false iff hp/max_hp/shield are JSON null
    int32_t hp = 0;
    int32_t max_hp = 0;
    int32_t shield = 0;
};

struct OfficialSideObservation {
    int32_t side = 0;
    int32_t elixir = 0;
    std::vector<int32_t> hand;
    std::vector<int32_t> queue;
    int32_t refill_ms = 0;
};

struct OfficialObservation {
    SmokeSchema schema = SmokeSchema::V1;
    int32_t tick = 0;
    uint32_t rng = 0; // unsigned 32-bit, Integer.toUnsignedLong(rng.getState())
    int32_t avatar_count = 2;
    bool ended = false;
    int32_t winner = 0;
    int32_t end_timer = 0;
    bool stopped = false; // present iff schema == SmokeSchema::V2
    std::vector<OfficialEntityObservation> entities;
    std::vector<OfficialSideObservation> sides;
};

// Parse one JSONL observation line; validates exact schema fields (v1 vs v2).
OfficialObservation parse_official_observation(std::string_view json_line, SmokeSchema expected_schema);
OfficialObservation parse_official_observation(std::string_view json_line);

// Serialize to canonical key-sorted, no-space JSON matching SmokeObserver + OBSERVATION_WRITER.
std::string format_official_observation(const OfficialObservation& obs);

// Load an entire unpacked observations.jsonl trace and optionally compute its exact SHA-256.
std::vector<OfficialObservation> load_official_trace(
    const std::string& path,
    SmokeSchema expected_schema,
    std::string* out_sha256 = nullptr);

// Serialize a full trace to canonical JSONL bytes (LF line endings) for SHA-256 verification.
std::string serialize_official_trace(const std::vector<OfficialObservation>& trace);

// ============================================================================
// Zero-Tolerance Observation & Trace Comparator (ports ReferenceComparison.java)
// ============================================================================
struct OfficialDiffReport {
    bool match = true;
    int32_t first_tick = -1;
    int32_t equal_prefix_steps = -1;
    int32_t compared_steps = 0;
    std::string json_path;
    std::string expected_value;
    std::string actual_value;
    std::string summary;
};

// Compares two observations field by field in exact sorted key order with zero tolerance.
// Returns true iff 100% identical; on mismatch populates out_report with the first differing path.
bool diff_official_observation(
    const OfficialObservation& expected,
    const OfficialObservation& actual,
    OfficialDiffReport& out_report);

// Compares two full observation traces tick by tick with zero tolerance.
bool diff_official_trace(
    const std::vector<OfficialObservation>& expected,
    const std::vector<OfficialObservation>& actual,
    OfficialDiffReport& out_report);

// ============================================================================
// Official Replay Scenario Loader (ports battle/replay/*)
// ============================================================================
enum class ScenarioShape : uint8_t {
    REPLAY = 0,
    GENERATED = 1,
};

struct CommandTypes {
    std::string data_version;
    int32_t play = 0;
    int32_t ability = 0;
    bool valid = false;

    static CommandTypes for_version(std::string_view data_version);
};

struct ReplayCapture {
    bool present = false;
    std::string client_version;
    std::string content_version;
    std::string content_sha;
    std::string captured_at;
};

struct TowerSetup {
    std::string support_card_name;
    int32_t support_card_id = INVALID_ROW_INDEX;
    std::string spawn_group_name;
    int32_t spawn_group_id = INVALID_ROW_INDEX;
    int32_t raw_level_index = 0;
    int32_t king_level = 1;
    int32_t tower_level = 1;
};

struct DeckCardEntry {
    int32_t replay_data_id = 0;
    int32_t card_id = INVALID_ROW_INDEX;
    std::string card_name;
    int32_t raw_level_index = 0;
    int32_t level = 1;
    int32_t raised_level = 1;
    int32_t slot_flags = 0;
};

struct PackedPlayItem {
    int32_t raw = 0;
    int32_t evo_field = 0;
    int32_t option = 0;
    int32_t count = 0;
    int32_t level_field = 0;
    int32_t cosmetic = 0;
    int32_t slot_flags = 0;
    int32_t deck_index_plus_one = 0;
    int32_t cost = 0;

    static constexpr PackedPlayItem unpack(int32_t packed) noexcept {
        uint32_t u = static_cast<uint32_t>(packed);
        return PackedPlayItem{
            packed,
            static_cast<int32_t>(u & ITEM_FIELD_MASK),
            static_cast<int32_t>((u >> ITEM_OPTION_SHIFT) & ITEM_OPTION_MASK),
            static_cast<int32_t>((u >> ITEM_COUNT_SHIFT) & ITEM_COUNT_MASK),
            static_cast<int32_t>((u >> ITEM_LEVEL_SHIFT) & ITEM_LEVEL_MASK),
            static_cast<int32_t>((u >> ITEM_COSMETIC_SHIFT) & ITEM_COSMETIC_MASK),
            static_cast<int32_t>((u >> ITEM_FLAGS_SHIFT) & ITEM_FLAGS_MASK),
            static_cast<int32_t>((u >> ITEM_INDEX_SHIFT) & ITEM_INDEX_MASK),
            static_cast<int32_t>(u >> ITEM_COST_SHIFT),
        };
    }
};

struct ReplayCommand {
    enum class Kind : uint8_t {
        PLAY = 0,
        ABILITY = 1,
    };

    int32_t index = 0;
    Kind kind = Kind::PLAY;
    int32_t command_type = 0;
    int32_t given_tick = 0;
    int32_t run_tick = 0;
    int32_t side = 0;

    // Play command fields
    int32_t card_replay_id = 0;
    int32_t card_id = INVALID_ROW_INDEX;
    std::string card_name;
    int32_t deck_index = -1;
    int32_t level = 1;
    int32_t x = 0;
    int32_t y = 0;
    PackedPlayItem item{};
    bool has_drag = false;
    bool drag = false;

    // Mirror repeat fields (if is_mirror)
    bool is_mirror = false;
    int32_t repeats_replay_id = 0;
    int32_t repeats_card_id = INVALID_ROW_INDEX;
    std::string repeats_card_name;

    // Variant option fields (if is_variant)
    bool is_variant = false;
    int32_t variant_option_index = -1;
    int32_t variant_spell_card_id = INVALID_ROW_INDEX;
    std::string variant_spell_name;
    int32_t variant_cost = 0;

    // Ability command fields (if kind == ABILITY)
    int32_t object_id = 0;
};

struct OfficialScenarioPlan {
    ScenarioShape shape = ScenarioShape::REPLAY;
    ReplayCapture capture{};
    int32_t seed = 0;
    int32_t time = 0;
    int32_t end_tick = -1;

    int32_t game_mode_replay_id = 0;
    int32_t game_mode_id = INVALID_ROW_INDEX;
    std::string game_mode_name;

    int32_t location_replay_id = 0;
    int32_t location_id = INVALID_ROW_INDEX;
    std::string location_name;

    int32_t battle_arena_replay_id = 0;
    int32_t level_cap = 0;
    int32_t card_level_minimum = 0;
    int32_t friendly_level = 0;
    bool has_event = false;
    int32_t event_id = -1;

    TowerSetup towers[2];
    TowerSetup raised_towers[2];
    std::vector<DeckCardEntry> decks[2];

    int32_t account_hi[2] = {0, 0};
    int32_t account_lo[2] = {0, 0};
    int32_t exp_level[2] = {1, 1};
    int32_t arena_id[2] = {INVALID_ROW_INDEX, INVALID_ROW_INDEX};
    std::string arena_name[2];

    std::vector<int32_t> player_data_choices;
    std::vector<int32_t> excluded_evolutions[2];
    std::vector<std::string> excluded_evolution_names[2];

    std::vector<ReplayCommand> commands;
    std::vector<int32_t> play_indices;
    std::vector<int32_t> ability_indices;

    constexpr int32_t raise_level(int32_t level) const noexcept {
        return card_level_minimum >= 1 ? (level > card_level_minimum ? level : card_level_minimum)
                                       : level;
    }
};

// Replay data ID resolution helpers against GameTables
int32_t resolve_location_by_replay_id(const GameTables& tables, int32_t replay_id) noexcept;
int32_t resolve_game_mode_by_replay_id(const GameTables& tables, int32_t replay_id) noexcept;
int32_t resolve_arena_by_replay_id(const GameTables& tables, int32_t replay_id) noexcept;
int32_t resolve_support_card_by_replay_id(const GameTables& tables, int32_t replay_id) noexcept;
int32_t resolve_card_by_replay_id(const GameTables& tables, int32_t replay_id) noexcept;

// Explicit convenience helper to detect GENERATED vs REPLAY shape from scenario JSON.
ScenarioShape detect_scenario_shape(std::string_view json_text);

// Strict port of ReplayScenario.translate()
OfficialScenarioPlan parse_official_scenario(
    std::string_view json_text,
    const GameTables& tables,
    ScenarioShape shape = ScenarioShape::REPLAY);

OfficialScenarioPlan load_official_scenario(
    const std::string& path,
    const GameTables& tables,
    ScenarioShape shape = ScenarioShape::REPLAY);

// Play item verification helpers (ports ReplayScenario.checkItem / checkMirrorItem / checkVariantItem)
void check_play_item(const ReplayCommand& cmd, int32_t slot_flags, const EvolutionItem& built);
void check_mirror_item(
    const ReplayCommand& cmd, const MirrorItem& built, const GameTables& tables);
void check_variant_item(const ReplayCommand& cmd, const VariantItem& built);
bool play_depends_on_battle(const ReplayCommand& cmd, int32_t slot_flags) noexcept;

// ============================================================================
// Wave-1 Simulator Bridge & Tick-0 Official Parity Builder
// ============================================================================
RarityTable build_rarity_table(const GameTables& tables, int32_t rarity_id);
MatchCard build_match_card(const GameTables& tables, int32_t card_id);
BattleTimeline build_battle_timeline(const GameTables& tables, int32_t timeline_id);
LadderMatchConfig build_ladder_match_config(const GameTables& tables, const OfficialScenarioPlan& plan);

// Builds the exact tick-0 OfficialObservation using Wave-1 BattleRandom + LadderMatch +
// DeckShuffle + LevelScaling + GameTables, for direct zero-tolerance verification against
// official Supercell 17.456.261210 client tick-0 observations!
OfficialObservation build_tick0_official_observation(
    const GameTables& tables,
    const OfficialScenarioPlan& plan,
    SmokeSchema schema,
    LadderMatch* out_match = nullptr,
    BattleRandom* out_rng = nullptr);

} // namespace crsim
