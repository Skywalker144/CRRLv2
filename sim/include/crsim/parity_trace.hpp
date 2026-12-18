// Differential parity trace schema & 0-tolerance comparator between Java crforge
// (17.456.261210 oracle) and C++17 crsim.
#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <type_traits>
#include <vector>

#include "crsim/core_types.hpp"

namespace crsim {

inline constexpr int32_t PARITY_MAX_NAME_LEN = 48;
inline constexpr int32_t PARITY_MAX_ENTITIES = MAX_ENTITIES;  // 256
inline constexpr int32_t PARITY_DECK_SIZE = 8;
inline constexpr int32_t PARITY_HAND_SIZE = 4;
inline constexpr int32_t PARITY_MAX_COMMANDS = 128;

// Exact crforge BattleEntity kind band constants (matches BattleEntity.java @ c82e2d0f)
inline constexpr int32_t PARITY_KIND_AREA_EFFECT = 3;
inline constexpr int32_t PARITY_KIND_PROJECTILE  = 4;
inline constexpr int32_t PARITY_KIND_CHARACTER   = 5;

struct EntitySnapshot {
    int32_t id = 0;
    int32_t kind = 0;
    int32_t team = TEAM_NONE;
    char row_name[PARITY_MAX_NAME_LEN]{};
    int32_t x = 0;
    int32_t y = 0;
    int32_t z = 0;
    int32_t hp = -1;
    int32_t max_hp = -1;
    int32_t shield = 0;
    int32_t state = 0;
    int32_t target_id = 0;
};

struct TickSnapshot {
    int32_t tick = 0;
    int32_t time_ms = 0;
    uint32_t rng = 0;
    bool overtime = false;
    bool ended = false;
    bool stopped = false;
    int32_t winner = 0;
    int32_t blue_crowns = 0;
    int32_t red_crowns = 0;
    int32_t blue_elixir = 0;  // internal ten-thousandths (10000 == 1.0 elixir)
    int32_t red_elixir = 0;   // internal ten-thousandths (10000 == 1.0 elixir)
    char blue_hand[PARITY_HAND_SIZE][PARITY_MAX_NAME_LEN]{};
    char red_hand[PARITY_HAND_SIZE][PARITY_MAX_NAME_LEN]{};
    int32_t entity_count = 0;
    EntitySnapshot entities[PARITY_MAX_ENTITIES]{};
};

struct ScriptCommand {
    int32_t given_tick = 0;
    int32_t run_tick = 0;
    int32_t side = 0;
    char card[PARITY_MAX_NAME_LEN]{};
    int32_t level = 0;
    int32_t tile_x = 0;
    int32_t tile_y = 0;
    int32_t x = 0;
    int32_t y = 0;
};

struct ScenarioScript {
    char schema[PARITY_MAX_NAME_LEN]{};
    char tables_version[PARITY_MAX_NAME_LEN]{};
    char name[PARITY_MAX_NAME_LEN]{};
    int32_t seed = 0;
    int32_t blue_player_word = 0;
    int32_t red_player_word = 0;
    int32_t blue_king_level = 11;
    int32_t blue_princess_level = 11;
    int32_t red_king_level = 11;
    int32_t red_princess_level = 11;
    int32_t max_ticks = 0;
    char blue_deck[PARITY_DECK_SIZE][PARITY_MAX_NAME_LEN]{};
    int32_t blue_levels[PARITY_DECK_SIZE]{};
    char red_deck[PARITY_DECK_SIZE][PARITY_MAX_NAME_LEN]{};
    int32_t red_levels[PARITY_DECK_SIZE]{};
    int32_t command_count = 0;
    ScriptCommand commands[PARITY_MAX_COMMANDS]{};
};

enum class DiffField : int32_t {
    NONE = 0,
    TICK,
    TIME_MS,
    RNG,
    OVERTIME,
    ENDED,
    STOPPED,
    WINNER,
    BLUE_CROWNS,
    RED_CROWNS,
    BLUE_ELIXIR,
    RED_ELIXIR,
    BLUE_HAND,
    RED_HAND,
    ENTITY_COUNT,
    ENTITY_MISSING,
    ENTITY_EXTRA,
    ENTITY_KIND,
    ENTITY_TEAM,
    ENTITY_ROW_NAME,
    ENTITY_X,
    ENTITY_Y,
    ENTITY_Z,
    ENTITY_HP,
    ENTITY_MAX_HP,
    ENTITY_SHIELD,
    ENTITY_STATE,
    ENTITY_TARGET_ID,
};

struct ParityDiffReport {
    bool matched = true;
    int32_t first_tick = -1;
    int32_t entity_id = 0;   // 0 for tick-level field; diverging entity ID for entity-level diff
    int32_t slot_index = -1; // hand slot index (0..3) or entity array index
    DiffField field = DiffField::NONE;
    int64_t expected_int = 0;
    int64_t actual_int = 0;
    char expected_str[PARITY_MAX_NAME_LEN]{};
    char actual_str[PARITY_MAX_NAME_LEN]{};
    char detail[256]{};
};

static_assert(std::is_trivially_copyable_v<EntitySnapshot>, "EntitySnapshot must be POD");
static_assert(std::is_trivially_copyable_v<TickSnapshot>, "TickSnapshot must be POD");
static_assert(std::is_trivially_copyable_v<ScriptCommand>, "ScriptCommand must be POD");
static_assert(std::is_trivially_copyable_v<ScenarioScript>, "ScenarioScript must be POD");
static_assert(std::is_trivially_copyable_v<ParityDiffReport>, "ParityDiffReport must be POD");

const char* diff_field_name(DiffField field) noexcept;

// Exact 0-tolerance comparison of two tick snapshots.
// Returns true iff every tick-level field, hand slot, and entity field matches identically.
// On mismatch, populates `report` with exact tick, entity_id, field, expected/actual values, and detail.
bool compare_tick(
    const TickSnapshot& expected,
    const TickSnapshot& actual,
    ParityDiffReport& report) noexcept;

// Zero-dependency JSONL parsers for crsim_parity_v1 traces.
bool parse_header_line(
    const char* line,
    size_t len,
    ScenarioScript& out,
    std::string* err = nullptr);

bool parse_tick_line(
    const char* line,
    size_t len,
    TickSnapshot& out,
    std::string* err = nullptr);

// Streaming JSONL trace reader (constant memory per battle).
class TraceReader {
public:
    TraceReader() = default;
    bool open(const std::string& path, ScenarioScript& out_script, std::string* err = nullptr);
    // Reads next tick snapshot. Returns true if a tick was read, false on clean EOF or parse error.
    // Check `has_error()` after false return to distinguish EOF from malformed JSONL.
    bool next_tick(TickSnapshot& out_tick, std::string* err = nullptr);
    bool has_error() const noexcept { return error_flag_; }
    int32_t line_number() const noexcept { return line_no_; }
    void close();

private:
    std::ifstream ifs_;
    std::string buf_;
    int32_t line_no_ = 0;
    bool error_flag_ = false;
};

// Convenience loader for full in-memory trace access.
bool load_trace_file(
    const std::string& path,
    ScenarioScript& out_script,
    std::vector<TickSnapshot>& out_ticks,
    std::string* err = nullptr);

// Streaming comparison of two trace files, stopping at the exact first diverging tick/entity/field.
bool compare_trace_files(
    const std::string& expected_path,
    const std::string& actual_path,
    ParityDiffReport& report,
    int32_t* ticks_compared = nullptr,
    std::string* err = nullptr);

std::string format_diff_report(const ParityDiffReport& report);

} // namespace crsim
