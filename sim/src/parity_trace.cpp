#include "crsim/parity_trace.hpp"

#include <cstdio>
#include <cstring>

namespace crsim {

namespace {

inline void copy_cstr(char* dst, size_t dst_cap, const char* src, size_t src_len) noexcept {
    if (dst_cap == 0) return;
    size_t n = src_len < (dst_cap - 1) ? src_len : (dst_cap - 1);
    if (n > 0) {
        std::memcpy(dst, src, n);
    }
    dst[n] = '\0';
}

inline void copy_cstr(char* dst, size_t dst_cap, const char* src) noexcept {
    copy_cstr(dst, dst_cap, src, std::strlen(src));
}

// ============================================================================
// Minimal Zero-Dependency Strict JSON Cursor (for crsim_parity_v1 JSONL lines)
// ============================================================================
class JsonCursor {
public:
    JsonCursor(const char* data, size_t len) noexcept
        : data_(data), len_(len), pos_(0) {}

    void skip_ws() noexcept {
        while (pos_ < len_) {
            char c = data_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool eof() noexcept {
        skip_ws();
        return pos_ >= len_;
    }

    char peek() noexcept {
        skip_ws();
        return pos_ < len_ ? data_[pos_] : '\0';
    }

    bool expect(char ch, std::string* err) {
        skip_ws();
        if (pos_ >= len_ || data_[pos_] != ch) {
            set_err(err, std::string("expected '") + ch + "'");
            return false;
        }
        ++pos_;
        return true;
    }

    bool parse_string(char* dst, size_t dst_cap, std::string* err) {
        skip_ws();
        if (pos_ >= len_ || data_[pos_] != '"') {
            set_err(err, "expected '\"' for string");
            return false;
        }
        ++pos_;
        size_t out_len = 0;
        while (pos_ < len_) {
            char c = data_[pos_++];
            if (c == '"') {
                if (dst && dst_cap > 0) {
                    dst[out_len] = '\0';
                }
                return true;
            }
            if (c == '\\') {
                if (pos_ >= len_) {
                    set_err(err, "unterminated escape in string");
                    return false;
                }
                char esc = data_[pos_++];
                switch (esc) {
                    case '"':  c = '"'; break;
                    case '\\': c = '\\'; break;
                    case '/':  c = '/'; break;
                    case 'b':  c = '\b'; break;
                    case 'f':  c = '\f'; break;
                    case 'n':  c = '\n'; break;
                    case 'r':  c = '\r'; break;
                    case 't':  c = '\t'; break;
                    case 'u': {
                        if (pos_ + 4 > len_) {
                            set_err(err, "truncated \\u escape");
                            return false;
                        }
                        uint32_t code = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = data_[pos_++];
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= static_cast<uint32_t>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') code |= static_cast<uint32_t>(h - 'A' + 10);
                            else {
                                set_err(err, "invalid hex digit in \\u escape");
                                return false;
                            }
                        }
                        c = (code < 128) ? static_cast<char>(code) : '?';
                        break;
                    }
                    default:
                        set_err(err, "unknown escape sequence");
                        return false;
                }
            }
            if (dst && dst_cap > 0 && out_len + 1 < dst_cap) {
                dst[out_len++] = c;
            }
        }
        set_err(err, "unterminated string literal");
        return false;
    }

    bool parse_int64(int64_t& out, std::string* err) {
        skip_ws();
        if (pos_ >= len_) {
            set_err(err, "unexpected EOF while parsing integer");
            return false;
        }
        bool neg = false;
        if (data_[pos_] == '-') {
            neg = true;
            ++pos_;
        }
        if (pos_ >= len_ || data_[pos_] < '0' || data_[pos_] > '9') {
            set_err(err, "expected digit in integer");
            return false;
        }
        uint64_t acc = 0;
        while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9') {
            acc = acc * 10u + static_cast<uint64_t>(data_[pos_] - '0');
            ++pos_;
        }
        out = neg ? -static_cast<int64_t>(acc) : static_cast<int64_t>(acc);
        return true;
    }

    bool parse_int32(int32_t& out, std::string* err) {
        int64_t v = 0;
        if (!parse_int64(v, err)) return false;
        out = static_cast<int32_t>(v);
        return true;
    }

    bool parse_uint32(uint32_t& out, std::string* err) {
        int64_t v = 0;
        if (!parse_int64(v, err)) return false;
        out = static_cast<uint32_t>(v);
        return true;
    }

    bool parse_bool(bool& out, std::string* err) {
        skip_ws();
        if (pos_ + 4 <= len_ && std::memcmp(data_ + pos_, "true", 4) == 0) {
            pos_ += 4;
            out = true;
            return true;
        }
        if (pos_ + 5 <= len_ && std::memcmp(data_ + pos_, "false", 5) == 0) {
            pos_ += 5;
            out = false;
            return true;
        }
        set_err(err, "expected boolean true/false");
        return false;
    }

    bool skip_value(std::string* err) {
        skip_ws();
        if (pos_ >= len_) {
            set_err(err, "unexpected EOF while skipping JSON value");
            return false;
        }
        char c = data_[pos_];
        if (c == '"') {
            return parse_string(nullptr, 0, err);
        }
        if (c == '{') {
            ++pos_;
            if (peek() == '}') {
                ++pos_;
                return true;
            }
            while (true) {
                if (!parse_string(nullptr, 0, err)) return false;
                if (!expect(':', err)) return false;
                if (!skip_value(err)) return false;
                char sep = peek();
                if (sep == ',') {
                    ++pos_;
                } else if (sep == '}') {
                    ++pos_;
                    return true;
                } else {
                    set_err(err, "expected ',' or '}' while skipping object");
                    return false;
                }
            }
        }
        if (c == '[') {
            ++pos_;
            if (peek() == ']') {
                ++pos_;
                return true;
            }
            while (true) {
                if (!skip_value(err)) return false;
                char sep = peek();
                if (sep == ',') {
                    ++pos_;
                } else if (sep == ']') {
                    ++pos_;
                    return true;
                } else {
                    set_err(err, "expected ',' or ']' while skipping array");
                    return false;
                }
            }
        }
        if (c == 't' && pos_ + 4 <= len_ && std::memcmp(data_ + pos_, "true", 4) == 0) {
            pos_ += 4;
            return true;
        }
        if (c == 'f' && pos_ + 5 <= len_ && std::memcmp(data_ + pos_, "false", 5) == 0) {
            pos_ += 5;
            return true;
        }
        if (c == 'n' && pos_ + 4 <= len_ && std::memcmp(data_ + pos_, "null", 4) == 0) {
            pos_ += 4;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            if (c == '-') ++pos_;
            while (pos_ < len_) {
                char d = data_[pos_];
                if ((d >= '0' && d <= '9') || d == '.' || d == 'e' || d == 'E' || d == '+' || d == '-') {
                    ++pos_;
                } else {
                    break;
                }
            }
            return true;
        }
        set_err(err, "unexpected token while skipping JSON value");
        return false;
    }

private:
    void set_err(std::string* err, const std::string& msg) const {
        if (err) {
            *err = msg + " at offset " + std::to_string(pos_);
        }
    }

    const char* data_;
    size_t len_;
    size_t pos_;
};

bool parse_string_array(
    JsonCursor& cur,
    char (*out)[PARITY_MAX_NAME_LEN],
    int32_t expected_count,
    std::string* err) {
    if (!cur.expect('[', err)) return false;
    int32_t idx = 0;
    if (cur.peek() == ']') {
        cur.expect(']', err);
        return idx == expected_count;
    }
    while (true) {
        if (idx >= expected_count) {
            if (err) *err = "string array exceeded expected length";
            return false;
        }
        if (!cur.parse_string(out[idx], PARITY_MAX_NAME_LEN, err)) return false;
        ++idx;
        char sep = cur.peek();
        if (sep == ',') {
            cur.expect(',', err);
        } else if (sep == ']') {
            cur.expect(']', err);
            break;
        } else {
            if (err) *err = "expected ',' or ']' in string array";
            return false;
        }
    }
    if (idx != expected_count) {
        if (err) *err = "string array had fewer elements than expected";
        return false;
    }
    return true;
}

bool parse_int32_array(
    JsonCursor& cur,
    int32_t* out,
    int32_t expected_count,
    std::string* err) {
    if (!cur.expect('[', err)) return false;
    int32_t idx = 0;
    if (cur.peek() == ']') {
        cur.expect(']', err);
        return idx == expected_count;
    }
    while (true) {
        if (idx >= expected_count) {
            if (err) *err = "int array exceeded expected length";
            return false;
        }
        if (!cur.parse_int32(out[idx], err)) return false;
        ++idx;
        char sep = cur.peek();
        if (sep == ',') {
            cur.expect(',', err);
        } else if (sep == ']') {
            cur.expect(']', err);
            break;
        } else {
            if (err) *err = "expected ',' or ']' in int array";
            return false;
        }
    }
    if (idx != expected_count) {
        if (err) *err = "int array had fewer elements than expected";
        return false;
    }
    return true;
}

bool parse_command_obj(JsonCursor& cur, ScriptCommand& cmd, std::string* err) {
    cmd = ScriptCommand{};
    if (!cur.expect('{', err)) return false;
    if (cur.peek() == '}') {
        return cur.expect('}', err);
    }
    char key[64]{};
    while (true) {
        if (!cur.parse_string(key, sizeof(key), err)) return false;
        if (!cur.expect(':', err)) return false;
        if (std::strcmp(key, "given_tick") == 0) {
            if (!cur.parse_int32(cmd.given_tick, err)) return false;
        } else if (std::strcmp(key, "run_tick") == 0) {
            if (!cur.parse_int32(cmd.run_tick, err)) return false;
        } else if (std::strcmp(key, "side") == 0) {
            if (!cur.parse_int32(cmd.side, err)) return false;
        } else if (std::strcmp(key, "card") == 0) {
            if (!cur.parse_string(cmd.card, PARITY_MAX_NAME_LEN, err)) return false;
        } else if (std::strcmp(key, "level") == 0) {
            if (!cur.parse_int32(cmd.level, err)) return false;
        } else if (std::strcmp(key, "tile_x") == 0) {
            if (!cur.parse_int32(cmd.tile_x, err)) return false;
        } else if (std::strcmp(key, "tile_y") == 0) {
            if (!cur.parse_int32(cmd.tile_y, err)) return false;
        } else if (std::strcmp(key, "x") == 0) {
            if (!cur.parse_int32(cmd.x, err)) return false;
        } else if (std::strcmp(key, "y") == 0) {
            if (!cur.parse_int32(cmd.y, err)) return false;
        } else {
            if (!cur.skip_value(err)) return false;
        }
        char sep = cur.peek();
        if (sep == ',') {
            cur.expect(',', err);
        } else if (sep == '}') {
            cur.expect('}', err);
            break;
        } else {
            if (err) *err = "expected ',' or '}' in command object";
            return false;
        }
    }
    return true;
}

bool parse_entity_array(JsonCursor& cur, EntitySnapshot& e, std::string* err) {
    // [id, kind, team, row_name, x, y, z, hp, max_hp, shield, state, target_id]
    e = EntitySnapshot{};
    if (!cur.expect('[', err)) return false;
    if (!cur.parse_int32(e.id, err)) return false;
    if (!cur.expect(',', err)) return false;
    if (!cur.parse_int32(e.kind, err)) return false;
    if (!cur.expect(',', err)) return false;
    if (!cur.parse_int32(e.team, err)) return false;
    if (!cur.expect(',', err)) return false;
    if (!cur.parse_string(e.row_name, PARITY_MAX_NAME_LEN, err)) return false;
    if (!cur.expect(',', err)) return false;
    if (!cur.parse_int32(e.x, err)) return false;
    if (!cur.expect(',', err)) return false;
    if (!cur.parse_int32(e.y, err)) return false;
    if (!cur.expect(',', err)) return false;
    if (!cur.parse_int32(e.z, err)) return false;
    if (!cur.expect(',', err)) return false;
    if (!cur.parse_int32(e.hp, err)) return false;
    if (!cur.expect(',', err)) return false;
    if (!cur.parse_int32(e.max_hp, err)) return false;
    if (!cur.expect(',', err)) return false;
    if (!cur.parse_int32(e.shield, err)) return false;
    if (!cur.expect(',', err)) return false;
    if (!cur.parse_int32(e.state, err)) return false;
    if (!cur.expect(',', err)) return false;
    if (!cur.parse_int32(e.target_id, err)) return false;
    if (!cur.expect(']', err)) return false;
    return true;
}

bool fail_int(
    ParityDiffReport& report,
    int32_t tick,
    int32_t entity_id,
    int32_t slot_index,
    DiffField field,
    int64_t expected_val,
    int64_t actual_val,
    const char* row_name = "") noexcept {
    report = ParityDiffReport{};
    report.matched = false;
    report.first_tick = tick;
    report.entity_id = entity_id;
    report.slot_index = slot_index;
    report.field = field;
    report.expected_int = expected_val;
    report.actual_int = actual_val;
    if (row_name && row_name[0] != '\0') {
        copy_cstr(report.expected_str, sizeof(report.expected_str), row_name);
        copy_cstr(report.actual_str, sizeof(report.actual_str), row_name);
    }
    if (entity_id != 0) {
        std::snprintf(
            report.detail, sizeof(report.detail),
            "tick=%d entity_id=%d (%s) field=%s expected=%lld actual=%lld",
            tick, entity_id, row_name ? row_name : "", diff_field_name(field),
            static_cast<long long>(expected_val), static_cast<long long>(actual_val));
    } else {
        std::snprintf(
            report.detail, sizeof(report.detail),
            "tick=%d field=%s expected=%lld actual=%lld",
            tick, diff_field_name(field),
            static_cast<long long>(expected_val), static_cast<long long>(actual_val));
    }
    return false;
}

bool fail_str(
    ParityDiffReport& report,
    int32_t tick,
    int32_t entity_id,
    int32_t slot_index,
    DiffField field,
    const char* expected_val,
    const char* actual_val) noexcept {
    report = ParityDiffReport{};
    report.matched = false;
    report.first_tick = tick;
    report.entity_id = entity_id;
    report.slot_index = slot_index;
    report.field = field;
    copy_cstr(report.expected_str, sizeof(report.expected_str), expected_val ? expected_val : "");
    copy_cstr(report.actual_str, sizeof(report.actual_str), actual_val ? actual_val : "");
    if (entity_id != 0) {
        std::snprintf(
            report.detail, sizeof(report.detail),
            "tick=%d entity_id=%d field=%s expected=\"%s\" actual=\"%s\"",
            tick, entity_id, diff_field_name(field), report.expected_str, report.actual_str);
    } else {
        std::snprintf(
            report.detail, sizeof(report.detail),
            "tick=%d slot=%d field=%s expected=\"%s\" actual=\"%s\"",
            tick, slot_index, diff_field_name(field), report.expected_str, report.actual_str);
    }
    return false;
}

} // namespace

const char* diff_field_name(DiffField field) noexcept {
    switch (field) {
        case DiffField::NONE:            return "none";
        case DiffField::TICK:            return "tick";
        case DiffField::TIME_MS:         return "time_ms";
        case DiffField::RNG:             return "rng";
        case DiffField::OVERTIME:        return "overtime";
        case DiffField::ENDED:           return "ended";
        case DiffField::STOPPED:         return "stopped";
        case DiffField::WINNER:          return "winner";
        case DiffField::BLUE_CROWNS:     return "blue_crowns";
        case DiffField::RED_CROWNS:      return "red_crowns";
        case DiffField::BLUE_ELIXIR:     return "blue_elixir";
        case DiffField::RED_ELIXIR:      return "red_elixir";
        case DiffField::BLUE_HAND:       return "blue_hand";
        case DiffField::RED_HAND:        return "red_hand";
        case DiffField::ENTITY_COUNT:    return "entity_count";
        case DiffField::ENTITY_MISSING:  return "entity_missing";
        case DiffField::ENTITY_EXTRA:    return "entity_extra";
        case DiffField::ENTITY_KIND:     return "entity.kind";
        case DiffField::ENTITY_TEAM:     return "entity.team";
        case DiffField::ENTITY_ROW_NAME: return "entity.row_name";
        case DiffField::ENTITY_X:        return "entity.x";
        case DiffField::ENTITY_Y:        return "entity.y";
        case DiffField::ENTITY_Z:        return "entity.z";
        case DiffField::ENTITY_HP:       return "entity.hp";
        case DiffField::ENTITY_MAX_HP:   return "entity.max_hp";
        case DiffField::ENTITY_SHIELD:   return "entity.shield";
        case DiffField::ENTITY_STATE:    return "entity.state";
        case DiffField::ENTITY_TARGET_ID:return "entity.target_id";
    }
    return "unknown";
}

bool compare_tick(
    const TickSnapshot& expected,
    const TickSnapshot& actual,
    ParityDiffReport& report) noexcept {
    const int32_t t = expected.tick;

    if (expected.tick != actual.tick)
        return fail_int(report, t, 0, -1, DiffField::TICK, expected.tick, actual.tick);
    if (expected.time_ms != actual.time_ms)
        return fail_int(report, t, 0, -1, DiffField::TIME_MS, expected.time_ms, actual.time_ms);
    if (expected.rng != actual.rng)
        return fail_int(report, t, 0, -1, DiffField::RNG,
                        static_cast<int64_t>(expected.rng), static_cast<int64_t>(actual.rng));
    if (expected.overtime != actual.overtime)
        return fail_int(report, t, 0, -1, DiffField::OVERTIME, expected.overtime ? 1 : 0, actual.overtime ? 1 : 0);
    if (expected.ended != actual.ended)
        return fail_int(report, t, 0, -1, DiffField::ENDED, expected.ended ? 1 : 0, actual.ended ? 1 : 0);
    if (expected.stopped != actual.stopped)
        return fail_int(report, t, 0, -1, DiffField::STOPPED, expected.stopped ? 1 : 0, actual.stopped ? 1 : 0);
    if (expected.winner != actual.winner)
        return fail_int(report, t, 0, -1, DiffField::WINNER, expected.winner, actual.winner);
    if (expected.blue_crowns != actual.blue_crowns)
        return fail_int(report, t, 0, -1, DiffField::BLUE_CROWNS, expected.blue_crowns, actual.blue_crowns);
    if (expected.red_crowns != actual.red_crowns)
        return fail_int(report, t, 0, -1, DiffField::RED_CROWNS, expected.red_crowns, actual.red_crowns);
    if (expected.blue_elixir != actual.blue_elixir)
        return fail_int(report, t, 0, -1, DiffField::BLUE_ELIXIR, expected.blue_elixir, actual.blue_elixir);
    if (expected.red_elixir != actual.red_elixir)
        return fail_int(report, t, 0, -1, DiffField::RED_ELIXIR, expected.red_elixir, actual.red_elixir);

    for (int32_t s = 0; s < PARITY_HAND_SIZE; ++s) {
        if (std::strcmp(expected.blue_hand[s], actual.blue_hand[s]) != 0) {
            return fail_str(report, t, 0, s, DiffField::BLUE_HAND, expected.blue_hand[s], actual.blue_hand[s]);
        }
    }
    for (int32_t s = 0; s < PARITY_HAND_SIZE; ++s) {
        if (std::strcmp(expected.red_hand[s], actual.red_hand[s]) != 0) {
            return fail_str(report, t, 0, s, DiffField::RED_HAND, expected.red_hand[s], actual.red_hand[s]);
        }
    }

    // Two-pointer ascending-ID merge scan catches exact missing/extra entity IDs as well as field diffs.
    int32_t i = 0;
    int32_t j = 0;
    while (i < expected.entity_count && j < actual.entity_count) {
        const EntitySnapshot& ee = expected.entities[i];
        const EntitySnapshot& ae = actual.entities[j];
        if (ee.id < ae.id) {
            return fail_str(report, t, ee.id, i, DiffField::ENTITY_MISSING, ee.row_name, "");
        }
        if (ae.id < ee.id) {
            return fail_str(report, t, ae.id, j, DiffField::ENTITY_EXTRA, "", ae.row_name);
        }
        // Same entity ID: exact 0-tolerance field-by-field comparison
        if (ee.kind != ae.kind)
            return fail_int(report, t, ee.id, i, DiffField::ENTITY_KIND, ee.kind, ae.kind, ee.row_name);
        if (ee.team != ae.team)
            return fail_int(report, t, ee.id, i, DiffField::ENTITY_TEAM, ee.team, ae.team, ee.row_name);
        if (std::strcmp(ee.row_name, ae.row_name) != 0)
            return fail_str(report, t, ee.id, i, DiffField::ENTITY_ROW_NAME, ee.row_name, ae.row_name);
        if (ee.x != ae.x)
            return fail_int(report, t, ee.id, i, DiffField::ENTITY_X, ee.x, ae.x, ee.row_name);
        if (ee.y != ae.y)
            return fail_int(report, t, ee.id, i, DiffField::ENTITY_Y, ee.y, ae.y, ee.row_name);
        if (ee.z != ae.z)
            return fail_int(report, t, ee.id, i, DiffField::ENTITY_Z, ee.z, ae.z, ee.row_name);
        if (ee.hp != ae.hp)
            return fail_int(report, t, ee.id, i, DiffField::ENTITY_HP, ee.hp, ae.hp, ee.row_name);
        if (ee.max_hp != ae.max_hp)
            return fail_int(report, t, ee.id, i, DiffField::ENTITY_MAX_HP, ee.max_hp, ae.max_hp, ee.row_name);
        if (ee.shield != ae.shield)
            return fail_int(report, t, ee.id, i, DiffField::ENTITY_SHIELD, ee.shield, ae.shield, ee.row_name);
        if (ee.state != ae.state)
            return fail_int(report, t, ee.id, i, DiffField::ENTITY_STATE, ee.state, ae.state, ee.row_name);
        if (ee.target_id != ae.target_id)
            return fail_int(report, t, ee.id, i, DiffField::ENTITY_TARGET_ID, ee.target_id, ae.target_id, ee.row_name);
        ++i;
        ++j;
    }

    if (i < expected.entity_count) {
        const EntitySnapshot& ee = expected.entities[i];
        return fail_str(report, t, ee.id, i, DiffField::ENTITY_MISSING, ee.row_name, "");
    }
    if (j < actual.entity_count) {
        const EntitySnapshot& ae = actual.entities[j];
        return fail_str(report, t, ae.id, j, DiffField::ENTITY_EXTRA, "", ae.row_name);
    }

    report = ParityDiffReport{};
    report.matched = true;
    return true;
}

bool parse_header_line(
    const char* line,
    size_t len,
    ScenarioScript& out,
    std::string* err) {
    out = ScenarioScript{};
    JsonCursor cur(line, len);
    if (!cur.expect('{', err)) return false;

    bool saw_header_type = false;
    char key[64]{};
    char type_val[32]{};
    if (cur.peek() == '}') {
        if (err) *err = "empty header object";
        return false;
    }

    while (true) {
        if (!cur.parse_string(key, sizeof(key), err)) return false;
        if (!cur.expect(':', err)) return false;

        if (std::strcmp(key, "type") == 0) {
            if (!cur.parse_string(type_val, sizeof(type_val), err)) return false;
            saw_header_type = (std::strcmp(type_val, "header") == 0);
        } else if (std::strcmp(key, "schema") == 0) {
            if (!cur.parse_string(out.schema, PARITY_MAX_NAME_LEN, err)) return false;
        } else if (std::strcmp(key, "tables_version") == 0) {
            if (!cur.parse_string(out.tables_version, PARITY_MAX_NAME_LEN, err)) return false;
        } else if (std::strcmp(key, "name") == 0) {
            if (!cur.parse_string(out.name, PARITY_MAX_NAME_LEN, err)) return false;
        } else if (std::strcmp(key, "seed") == 0) {
            if (!cur.parse_int32(out.seed, err)) return false;
        } else if (std::strcmp(key, "blue_player_word") == 0) {
            if (!cur.parse_int32(out.blue_player_word, err)) return false;
        } else if (std::strcmp(key, "red_player_word") == 0) {
            if (!cur.parse_int32(out.red_player_word, err)) return false;
        } else if (std::strcmp(key, "blue_king_level") == 0) {
            if (!cur.parse_int32(out.blue_king_level, err)) return false;
        } else if (std::strcmp(key, "blue_princess_level") == 0) {
            if (!cur.parse_int32(out.blue_princess_level, err)) return false;
        } else if (std::strcmp(key, "red_king_level") == 0) {
            if (!cur.parse_int32(out.red_king_level, err)) return false;
        } else if (std::strcmp(key, "red_princess_level") == 0) {
            if (!cur.parse_int32(out.red_princess_level, err)) return false;
        } else if (std::strcmp(key, "max_ticks") == 0) {
            if (!cur.parse_int32(out.max_ticks, err)) return false;
        } else if (std::strcmp(key, "blue_deck") == 0) {
            if (!parse_string_array(cur, out.blue_deck, PARITY_DECK_SIZE, err)) return false;
        } else if (std::strcmp(key, "blue_levels") == 0) {
            if (!parse_int32_array(cur, out.blue_levels, PARITY_DECK_SIZE, err)) return false;
        } else if (std::strcmp(key, "red_deck") == 0) {
            if (!parse_string_array(cur, out.red_deck, PARITY_DECK_SIZE, err)) return false;
        } else if (std::strcmp(key, "red_levels") == 0) {
            if (!parse_int32_array(cur, out.red_levels, PARITY_DECK_SIZE, err)) return false;
        } else if (std::strcmp(key, "commands") == 0) {
            if (!cur.expect('[', err)) return false;
            out.command_count = 0;
            if (cur.peek() == ']') {
                cur.expect(']', err);
            } else {
                while (true) {
                    if (out.command_count >= PARITY_MAX_COMMANDS) {
                        if (err) *err = "commands array exceeds PARITY_MAX_COMMANDS";
                        return false;
                    }
                    if (!parse_command_obj(cur, out.commands[out.command_count], err)) return false;
                    ++out.command_count;
                    char sep = cur.peek();
                    if (sep == ',') {
                        cur.expect(',', err);
                    } else if (sep == ']') {
                        cur.expect(']', err);
                        break;
                    } else {
                        if (err) *err = "expected ',' or ']' in commands array";
                        return false;
                    }
                }
            }
        } else {
            if (!cur.skip_value(err)) return false;
        }

        char sep = cur.peek();
        if (sep == ',') {
            cur.expect(',', err);
        } else if (sep == '}') {
            cur.expect('}', err);
            break;
        } else {
            if (err) *err = "expected ',' or '}' in header object";
            return false;
        }
    }

    if (!saw_header_type) {
        if (err) *err = "line is not a parity header (missing \"type\":\"header\")";
        return false;
    }
    if (!cur.eof()) {
        if (err) *err = "trailing characters after header object";
        return false;
    }
    return true;
}

bool parse_tick_line(
    const char* line,
    size_t len,
    TickSnapshot& out,
    std::string* err) {
    out = TickSnapshot{};
    JsonCursor cur(line, len);
    if (!cur.expect('{', err)) return false;
    if (cur.peek() == '}') {
        if (err) *err = "empty tick object";
        return false;
    }

    bool saw_tick = false;
    char key[64]{};
    while (true) {
        if (!cur.parse_string(key, sizeof(key), err)) return false;
        if (!cur.expect(':', err)) return false;

        if (std::strcmp(key, "tick") == 0) {
            if (!cur.parse_int32(out.tick, err)) return false;
            saw_tick = true;
        } else if (std::strcmp(key, "time_ms") == 0) {
            if (!cur.parse_int32(out.time_ms, err)) return false;
        } else if (std::strcmp(key, "rng") == 0) {
            if (!cur.parse_uint32(out.rng, err)) return false;
        } else if (std::strcmp(key, "overtime") == 0) {
            if (!cur.parse_bool(out.overtime, err)) return false;
        } else if (std::strcmp(key, "ended") == 0) {
            if (!cur.parse_bool(out.ended, err)) return false;
        } else if (std::strcmp(key, "stopped") == 0) {
            if (!cur.parse_bool(out.stopped, err)) return false;
        } else if (std::strcmp(key, "winner") == 0) {
            if (!cur.parse_int32(out.winner, err)) return false;
        } else if (std::strcmp(key, "blue_crowns") == 0) {
            if (!cur.parse_int32(out.blue_crowns, err)) return false;
        } else if (std::strcmp(key, "red_crowns") == 0) {
            if (!cur.parse_int32(out.red_crowns, err)) return false;
        } else if (std::strcmp(key, "blue_elixir") == 0) {
            if (!cur.parse_int32(out.blue_elixir, err)) return false;
        } else if (std::strcmp(key, "red_elixir") == 0) {
            if (!cur.parse_int32(out.red_elixir, err)) return false;
        } else if (std::strcmp(key, "blue_hand") == 0) {
            if (!parse_string_array(cur, out.blue_hand, PARITY_HAND_SIZE, err)) return false;
        } else if (std::strcmp(key, "red_hand") == 0) {
            if (!parse_string_array(cur, out.red_hand, PARITY_HAND_SIZE, err)) return false;
        } else if (std::strcmp(key, "entities") == 0) {
            if (!cur.expect('[', err)) return false;
            out.entity_count = 0;
            if (cur.peek() == ']') {
                cur.expect(']', err);
            } else {
                int32_t prev_id = INT32_MIN_VAL;
                while (true) {
                    if (out.entity_count >= PARITY_MAX_ENTITIES) {
                        if (err) *err = "entities array exceeds PARITY_MAX_ENTITIES";
                        return false;
                    }
                    EntitySnapshot& e = out.entities[out.entity_count];
                    if (!parse_entity_array(cur, e, err)) return false;
                    if (out.entity_count > 0 && e.id <= prev_id) {
                        if (err) *err = "entities array is not strictly sorted by ascending id";
                        return false;
                    }
                    prev_id = e.id;
                    ++out.entity_count;
                    char sep = cur.peek();
                    if (sep == ',') {
                        cur.expect(',', err);
                    } else if (sep == ']') {
                        cur.expect(']', err);
                        break;
                    } else {
                        if (err) *err = "expected ',' or ']' in entities array";
                        return false;
                    }
                }
            }
        } else {
            if (!cur.skip_value(err)) return false;
        }

        char sep = cur.peek();
        if (sep == ',') {
            cur.expect(',', err);
        } else if (sep == '}') {
            cur.expect('}', err);
            break;
        } else {
            if (err) *err = "expected ',' or '}' in tick object";
            return false;
        }
    }

    if (!saw_tick) {
        if (err) *err = "tick line missing \"tick\" field";
        return false;
    }
    if (!cur.eof()) {
        if (err) *err = "trailing characters after tick object";
        return false;
    }
    return true;
}

bool TraceReader::open(const std::string& path, ScenarioScript& out_script, std::string* err) {
    close();
    ifs_.open(path, std::ios::in | std::ios::binary);
    if (!ifs_.is_open()) {
        error_flag_ = true;
        if (err) *err = "failed to open trace file: " + path;
        return false;
    }
    if (!std::getline(ifs_, buf_)) {
        error_flag_ = true;
        if (err) *err = "empty trace file: " + path;
        return false;
    }
    line_no_ = 1;
    if (!buf_.empty() && buf_.back() == '\r') buf_.pop_back();
    if (!parse_header_line(buf_.data(), buf_.size(), out_script, err)) {
        error_flag_ = true;
        return false;
    }
    return true;
}

bool TraceReader::next_tick(TickSnapshot& out_tick, std::string* err) {
    while (std::getline(ifs_, buf_)) {
        ++line_no_;
        if (!buf_.empty() && buf_.back() == '\r') buf_.pop_back();
        if (buf_.empty()) continue;
        if (!parse_tick_line(buf_.data(), buf_.size(), out_tick, err)) {
            error_flag_ = true;
            return false;
        }
        return true;
    }
    return false;
}

void TraceReader::close() {
    if (ifs_.is_open()) ifs_.close();
    buf_.clear();
    line_no_ = 0;
    error_flag_ = false;
}

bool load_trace_file(
    const std::string& path,
    ScenarioScript& out_script,
    std::vector<TickSnapshot>& out_ticks,
    std::string* err) {
    out_ticks.clear();
    TraceReader reader;
    if (!reader.open(path, out_script, err)) return false;
    TickSnapshot snap{};
    while (reader.next_tick(snap, err)) {
        out_ticks.push_back(snap);
    }
    return !reader.has_error();
}

bool compare_trace_files(
    const std::string& expected_path,
    const std::string& actual_path,
    ParityDiffReport& report,
    int32_t* ticks_compared,
    std::string* err) {
    report = ParityDiffReport{};
    if (ticks_compared) *ticks_compared = 0;

    ScenarioScript exp_script{};
    ScenarioScript act_script{};
    TraceReader exp_reader;
    TraceReader act_reader;

    if (!exp_reader.open(expected_path, exp_script, err)) return false;
    if (!act_reader.open(actual_path, act_script, err)) return false;

    TickSnapshot exp_tick{};
    TickSnapshot act_tick{};
    int32_t count = 0;
    while (true) {
        bool has_exp = exp_reader.next_tick(exp_tick, err);
        if (exp_reader.has_error()) return false;
        bool has_act = act_reader.next_tick(act_tick, err);
        if (act_reader.has_error()) return false;

        if (!has_exp && !has_act) {
            if (ticks_compared) *ticks_compared = count;
            report.matched = true;
            return true;
        }
        if (has_exp != has_act) {
            report.matched = false;
            report.first_tick = has_exp ? exp_tick.tick : act_tick.tick;
            report.field = DiffField::TICK;
            report.expected_int = has_exp ? exp_tick.tick : -1;
            report.actual_int = has_act ? act_tick.tick : -1;
            std::snprintf(
                report.detail, sizeof(report.detail),
                "trace length mismatch at tick=%d (expected_eof=%d actual_eof=%d)",
                report.first_tick, has_exp ? 0 : 1, has_act ? 0 : 1);
            if (ticks_compared) *ticks_compared = count;
            return false;
        }
        if (!compare_tick(exp_tick, act_tick, report)) {
            if (ticks_compared) *ticks_compared = count;
            return false;
        }
        ++count;
    }
}

std::string format_diff_report(const ParityDiffReport& report) {
    if (report.matched) {
        return "PARITY OK (0 diffs)";
    }
    return std::string("PARITY MISMATCH: ") + report.detail;
}

} // namespace crsim
