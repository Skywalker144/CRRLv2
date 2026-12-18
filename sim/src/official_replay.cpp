// Ported from crforge core/src/main/java/org/crforge/core/battle/replay/{CommandTypes,ContentFields,ReplayBattle,ReplayCapture,ReplayDataIds,ReplayFormat,ReplayScenario,ScenarioPlan,ScenarioShape,UnsupportedScenarioException}.java
// and conformance/src/main/java/org/crforge/conformance/{SmokeObserver,SmokeSchema,ReferenceComparison,ReplaySmokeRun}.java
// @ c82e2d0f (https://github.com/voonhous/crforge)

#include "crsim/official_replay.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <unordered_set>

namespace crsim {

namespace {

// ============================================================================
// Pure C++17 SHA-256 (FIPS 180-4)
// ============================================================================
struct Sha256 {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t bit_count = 0;
    uint8_t buffer[64] = {};
    size_t buffer_len = 0;

    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    static inline constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24)
                 | (static_cast<uint32_t>(block[i * 4 + 1]) << 16)
                 | (static_cast<uint32_t>(block[i * 4 + 2]) << 8)
                 |  static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        bit_count += static_cast<uint64_t>(len) * 8ull;
        size_t offset = 0;
        if (buffer_len > 0) {
            size_t take = std::min(len, size_t{64} - buffer_len);
            std::memcpy(buffer + buffer_len, data, take);
            buffer_len += take;
            offset += take;
            if (buffer_len == 64) {
                transform(buffer);
                buffer_len = 0;
            }
        }
        while (offset + 64 <= len) {
            transform(data + offset);
            offset += 64;
        }
        if (offset < len) {
            buffer_len = len - offset;
            std::memcpy(buffer, data + offset, buffer_len);
        }
    }

    std::string finish_hex() noexcept {
        uint8_t pad[64] = {};
        pad[0] = 0x80u;
        size_t pad_len = (buffer_len < 56) ? (56 - buffer_len) : (120 - buffer_len);
        uint64_t total_bits = bit_count;
        update(pad, pad_len);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((total_bits >> (56 - i * 8)) & 0xFFu);
        }
        update(len_be, 8);

        static constexpr char HEX[] = "0123456789abcdef";
        std::string out;
        out.resize(64);
        for (int i = 0; i < 8; ++i) {
            uint32_t v = state[i];
            for (int j = 0; j < 8; ++j) {
                out[static_cast<size_t>(i * 8 + j)] = HEX[(v >> (28 - j * 4)) & 0xFu];
            }
        }
        return out;
    }
};

std::string read_file_bytes(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open file: " + path);
    }
    std::streamsize sz = ifs.tellg();
    if (sz < 0) {
        throw std::runtime_error("Failed to determine file size: " + path);
    }
    std::string data(static_cast<size_t>(sz), '\0');
    ifs.seekg(0, std::ios::beg);
    if (sz > 0 && !ifs.read(data.data(), sz)) {
        throw std::runtime_error("Failed to read file: " + path);
    }
    return data;
}

std::string normalize_crlf(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        if (input[i] == '\r' && i + 1 < input.size() && input[i + 1] == '\n') {
            continue;
        }
        out.push_back(input[i]);
    }
    return out;
}

// ============================================================================
// Minimal Strict RFC-8259 JSON DOM & Parser (for scenario / manifest / generic)
// ============================================================================
struct JsonValue {
    enum class Type : uint8_t {
        Null,
        Bool,
        Int,
        Double,
        String,
        Array,
        Object
    };

    Type type = Type::Null;
    bool bool_val = false;
    int64_t int_val = 0;
    double double_val = 0.0;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::map<std::string, JsonValue> obj_val;

    bool is_null() const noexcept { return type == Type::Null; }
    bool is_bool() const noexcept { return type == Type::Bool; }
    bool is_int() const noexcept { return type == Type::Int; }
    bool is_string() const noexcept { return type == Type::String; }
    bool is_array() const noexcept { return type == Type::Array; }
    bool is_object() const noexcept { return type == Type::Object; }

    bool has(const std::string& key) const noexcept {
        return is_object() && obj_val.find(key) != obj_val.end();
    }

    const JsonValue* get(const std::string& key) const noexcept {
        if (!is_object()) return nullptr;
        auto it = obj_val.find(key);
        return it == obj_val.end() ? nullptr : &it->second;
    }

    const JsonValue& req(const std::string& key) const {
        const JsonValue* v = get(key);
        if (!v) {
            throw std::invalid_argument("the scenario has no " + key);
        }
        return *v;
    }

    int32_t as_i32() const {
        if (type != Type::Int) {
            throw std::invalid_argument("expected integer JSON value");
        }
        return static_cast<int32_t>(int_val);
    }

    uint32_t as_u32() const {
        if (type != Type::Int || int_val < 0 || int_val > 0xFFFFFFFFll) {
            throw std::invalid_argument("expected unsigned 32-bit integer JSON value");
        }
        return static_cast<uint32_t>(int_val);
    }

    bool as_bool() const {
        if (type != Type::Bool) {
            throw std::invalid_argument("expected boolean JSON value");
        }
        return bool_val;
    }

    const std::string& as_str() const {
        if (type != Type::String) {
            throw std::invalid_argument("expected string JSON value");
        }
        return str_val;
    }

    std::string to_compact_json() const {
        std::string out;
        append_compact(out);
        return out;
    }

    static void append_escaped_string(std::string& out, std::string_view s) {
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"':  out.append("\\\""); break;
                case '\\': out.append("\\\\"); break;
                case '\b': out.append("\\b"); break;
                case '\f': out.append("\\f"); break;
                case '\n': out.append("\\n"); break;
                case '\r': out.append("\\r"); break;
                case '\t': out.append("\\t"); break;
                default:
                    if (c < 0x20u) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                        out.append(buf);
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
                    break;
            }
        }
        out.push_back('"');
    }

    void append_compact(std::string& out) const {
        switch (type) {
            case Type::Null:
                out.append("null");
                break;
            case Type::Bool:
                out.append(bool_val ? "true" : "false");
                break;
            case Type::Int:
                out.append(std::to_string(int_val));
                break;
            case Type::Double: {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.17g", double_val);
                out.append(buf);
                break;
            }
            case Type::String:
                append_escaped_string(out, str_val);
                break;
            case Type::Array:
                out.push_back('[');
                for (size_t i = 0; i < arr_val.size(); ++i) {
                    if (i > 0) out.push_back(',');
                    arr_val[i].append_compact(out);
                }
                out.push_back(']');
                break;
            case Type::Object: {
                out.push_back('{');
                bool first = true;
                for (const auto& kv : obj_val) {
                    if (!first) out.push_back(',');
                    first = false;
                    append_escaped_string(out, kv.first);
                    out.push_back(':');
                    kv.second.append_compact(out);
                }
                out.push_back('}');
                break;
            }
        }
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view input) noexcept : s_(input), pos_(0) {}

    JsonValue parse_root() {
        skip_ws();
        JsonValue val = parse_value();
        skip_ws();
        if (pos_ != s_.size()) {
            throw std::invalid_argument("trailing tokens after JSON value");
        }
        return val;
    }

    void skip_ws() noexcept {
        while (pos_ < s_.size()) {
            char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool eof() const noexcept { return pos_ >= s_.size(); }
    char peek() const {
        if (pos_ >= s_.size()) throw std::invalid_argument("unexpected end of JSON");
        return s_[pos_];
    }
    char next_char() {
        char c = peek();
        ++pos_;
        return c;
    }
    void expect(char expected) {
        skip_ws();
        char c = next_char();
        if (c != expected) {
            throw std::invalid_argument(
                std::string("JSON expected '") + expected + "' got '" + c + "'");
        }
    }

    std::string parse_string() {
        skip_ws();
        if (next_char() != '"') {
            throw std::invalid_argument("JSON expected '\"'");
        }
        std::string out;
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') {
                return out;
            }
            if (static_cast<unsigned char>(c) < 0x20u) {
                throw std::invalid_argument("unescaped control character in JSON string");
            }
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            char esc = next_char();
            switch (esc) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = parse_hex4();
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (pos_ + 2 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t low = parse_hex4();
                            if (low < 0xDC00u || low > 0xDFFFu) {
                                throw std::invalid_argument("invalid UTF-16 surrogate pair");
                            }
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                        }
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    throw std::invalid_argument("invalid JSON escape sequence");
            }
        }
        throw std::invalid_argument("unterminated JSON string");
    }

    int64_t parse_int64() {
        skip_ws();
        size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            throw std::invalid_argument("JSON expected integer");
        }
        if (s_[pos_] == '0') {
            ++pos_;
        } else {
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                ++pos_;
            }
        }
        if (pos_ < s_.size() && (s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E')) {
            throw std::invalid_argument("JSON expected integer, got decimal");
        }
        int64_t val = 0;
        auto res = std::from_chars(s_.data() + start, s_.data() + pos_, val);
        if (res.ec != std::errc{} || res.ptr != s_.data() + pos_) {
            throw std::invalid_argument("JSON integer out of int64 range");
        }
        return val;
    }

    bool parse_bool() {
        skip_ws();
        if (s_.substr(pos_, 4) == "true") {
            pos_ += 4;
            return true;
        }
        if (s_.substr(pos_, 5) == "false") {
            pos_ += 5;
            return false;
        }
        throw std::invalid_argument("JSON expected boolean");
    }

    bool try_parse_null() {
        skip_ws();
        if (s_.substr(pos_, 4) == "null") {
            pos_ += 4;
            return true;
        }
        return false;
    }

    JsonValue parse_value() {
        skip_ws();
        char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') {
            JsonValue v;
            v.type = JsonValue::Type::String;
            v.str_val = parse_string();
            return v;
        }
        if (c == 't' || c == 'f') {
            JsonValue v;
            v.type = JsonValue::Type::Bool;
            v.bool_val = parse_bool();
            return v;
        }
        if (c == 'n') {
            if (!try_parse_null()) throw std::invalid_argument("JSON invalid literal");
            return JsonValue{};
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number();
        }
        throw std::invalid_argument("JSON unexpected token");
    }

private:
    uint32_t parse_hex4() {
        if (pos_ + 4 > s_.size()) throw std::invalid_argument("truncated \\uXXXX escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else throw std::invalid_argument("invalid hex digit in \\uXXXX");
        }
        return v;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    JsonValue parse_number() {
        size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            throw std::invalid_argument("invalid JSON number");
        }
        if (s_[pos_] == '0') {
            ++pos_;
        } else {
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                ++pos_;
            }
        }
        bool is_float = false;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                throw std::invalid_argument("invalid JSON fraction");
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                ++pos_;
            }
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                throw std::invalid_argument("invalid JSON exponent");
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                ++pos_;
            }
        }
        JsonValue v;
        if (!is_float) {
            int64_t iv = 0;
            auto res = std::from_chars(s_.data() + start, s_.data() + pos_, iv);
            if (res.ec == std::errc{} && res.ptr == s_.data() + pos_) {
                v.type = JsonValue::Type::Int;
                v.int_val = iv;
                return v;
            }
        }
        std::string tmp(s_.substr(start, pos_ - start));
        v.type = JsonValue::Type::Double;
        v.double_val = std::stod(tmp);
        return v;
    }

    JsonValue parse_array() {
        expect('[');
        JsonValue v;
        v.type = JsonValue::Type::Array;
        skip_ws();
        if (peek() == ']') {
            ++pos_;
            return v;
        }
        while (true) {
            v.arr_val.push_back(parse_value());
            skip_ws();
            char c = next_char();
            if (c == ']') break;
            if (c != ',') throw std::invalid_argument("JSON array expected ',' or ']'");
        }
        return v;
    }

    JsonValue parse_object() {
        expect('{');
        JsonValue v;
        v.type = JsonValue::Type::Object;
        skip_ws();
        if (peek() == '}') {
            ++pos_;
            return v;
        }
        while (true) {
            std::string key = parse_string();
            expect(':');
            JsonValue val = parse_value();
            v.obj_val[std::move(key)] = std::move(val);
            skip_ws();
            char c = next_char();
            if (c == '}') break;
            if (c != ',') throw std::invalid_argument("JSON object expected ',' or '}'");
        }
        return v;
    }

    std::string_view s_;
    size_t pos_ = 0;
};

// ============================================================================
// Fast Direct Parser for OfficialObservation (zero-DOM overhead per line)
// ============================================================================
OfficialEntityObservation parse_entity_direct(JsonParser& p) {
    p.expect('{');
    OfficialEntityObservation ent{};
    bool seen_id = false, seen_side = false, seen_x = false, seen_y = false;
    bool seen_row = false, seen_state = false, seen_hp = false, seen_max_hp = false, seen_shield = false;
    bool hp_null = false, max_hp_null = false, shield_null = false;

    p.skip_ws();
    if (p.peek() == '}') {
        p.next_char();
        throw std::invalid_argument("empty entity observation object");
    }
    while (true) {
        std::string key = p.parse_string();
        p.expect(':');
        if (key == "id") {
            ent.id = static_cast<int32_t>(p.parse_int64());
            seen_id = true;
        } else if (key == "side") {
            ent.side = static_cast<int32_t>(p.parse_int64());
            seen_side = true;
        } else if (key == "x") {
            ent.x = static_cast<int32_t>(p.parse_int64());
            seen_x = true;
        } else if (key == "y") {
            ent.y = static_cast<int32_t>(p.parse_int64());
            seen_y = true;
        } else if (key == "row") {
            ent.row = p.parse_string();
            seen_row = true;
        } else if (key == "state") {
            ent.state = static_cast<int32_t>(p.parse_int64());
            seen_state = true;
        } else if (key == "hp") {
            if (p.try_parse_null()) {
                hp_null = true;
            } else {
                ent.hp = static_cast<int32_t>(p.parse_int64());
            }
            seen_hp = true;
        } else if (key == "max_hp") {
            if (p.try_parse_null()) {
                max_hp_null = true;
            } else {
                ent.max_hp = static_cast<int32_t>(p.parse_int64());
            }
            seen_max_hp = true;
        } else if (key == "shield") {
            if (p.try_parse_null()) {
                shield_null = true;
            } else {
                ent.shield = static_cast<int32_t>(p.parse_int64());
            }
            seen_shield = true;
        } else {
            throw std::invalid_argument("unknown entity observation field: " + key);
        }
        p.skip_ws();
        char c = p.next_char();
        if (c == '}') break;
        if (c != ',') throw std::invalid_argument("entity observation expected ',' or '}'");
    }

    if (!seen_id || !seen_side || !seen_x || !seen_y) {
        throw std::invalid_argument("entity observation missing core fields (id/side/x/y)");
    }
    if (seen_row) {
        if (!seen_state || !seen_hp || !seen_max_hp || !seen_shield) {
            throw std::invalid_argument("character entity observation missing hp/max_hp/shield/state");
        }
        if (hp_null != max_hp_null || hp_null != shield_null) {
            throw std::invalid_argument("inconsistent nullability of hp/max_hp/shield");
        }
        ent.is_character = true;
        ent.has_hitpoints = !hp_null;
    } else if (seen_state || seen_hp || seen_max_hp || seen_shield) {
        throw std::invalid_argument("non-character entity observation unexpectedly has character fields");
    }
    return ent;
}

std::vector<int32_t> parse_i32_array_direct(JsonParser& p) {
    p.expect('[');
    std::vector<int32_t> out;
    p.skip_ws();
    if (p.peek() == ']') {
        p.next_char();
        return out;
    }
    while (true) {
        out.push_back(static_cast<int32_t>(p.parse_int64()));
        p.skip_ws();
        char c = p.next_char();
        if (c == ']') break;
        if (c != ',') throw std::invalid_argument("int array expected ',' or ']'");
    }
    return out;
}

OfficialSideObservation parse_side_direct(JsonParser& p) {
    p.expect('{');
    OfficialSideObservation side{};
    bool seen_side = false, seen_elixir = false, seen_hand = false, seen_queue = false, seen_refill = false;

    p.skip_ws();
    if (p.peek() == '}') {
        p.next_char();
        throw std::invalid_argument("empty side observation object");
    }
    while (true) {
        std::string key = p.parse_string();
        p.expect(':');
        if (key == "side") {
            side.side = static_cast<int32_t>(p.parse_int64());
            seen_side = true;
        } else if (key == "elixir") {
            side.elixir = static_cast<int32_t>(p.parse_int64());
            seen_elixir = true;
        } else if (key == "hand") {
            side.hand = parse_i32_array_direct(p);
            seen_hand = true;
        } else if (key == "queue") {
            side.queue = parse_i32_array_direct(p);
            seen_queue = true;
        } else if (key == "refill_ms") {
            side.refill_ms = static_cast<int32_t>(p.parse_int64());
            seen_refill = true;
        } else {
            throw std::invalid_argument("unknown side observation field: " + key);
        }
        p.skip_ws();
        char c = p.next_char();
        if (c == '}') break;
        if (c != ',') throw std::invalid_argument("side observation expected ',' or '}'");
    }

    if (!seen_side || !seen_elixir || !seen_hand || !seen_queue || !seen_refill) {
        throw std::invalid_argument("side observation missing required fields");
    }
    return side;
}

OfficialObservation parse_observation_impl(
    std::string_view json_line,
    bool enforce_schema,
    SmokeSchema expected_schema) {
    JsonParser p(json_line);
    p.expect('{');

    OfficialObservation obs{};
    bool seen_tick = false, seen_rng = false, seen_avatar_count = false;
    bool seen_ended = false, seen_winner = false, seen_end_timer = false;
    bool seen_entities = false, seen_sides = false, seen_stopped = false;

    p.skip_ws();
    if (p.peek() == '}') {
        p.next_char();
        throw std::invalid_argument("empty observation object");
    }
    while (true) {
        std::string key = p.parse_string();
        p.expect(':');
        if (key == "tick") {
            obs.tick = static_cast<int32_t>(p.parse_int64());
            seen_tick = true;
        } else if (key == "rng") {
            int64_t r = p.parse_int64();
            if (r < 0 || r > 0xFFFFFFFFll) {
                throw std::invalid_argument("observation rng out of uint32 range");
            }
            obs.rng = static_cast<uint32_t>(r);
            seen_rng = true;
        } else if (key == "avatar_count") {
            obs.avatar_count = static_cast<int32_t>(p.parse_int64());
            seen_avatar_count = true;
        } else if (key == "ended") {
            obs.ended = p.parse_bool();
            seen_ended = true;
        } else if (key == "winner") {
            obs.winner = static_cast<int32_t>(p.parse_int64());
            seen_winner = true;
        } else if (key == "end_timer") {
            obs.end_timer = static_cast<int32_t>(p.parse_int64());
            seen_end_timer = true;
        } else if (key == "stopped") {
            obs.stopped = p.parse_bool();
            seen_stopped = true;
        } else if (key == "entities") {
            p.expect('[');
            p.skip_ws();
            if (p.peek() == ']') {
                p.next_char();
            } else {
                while (true) {
                    obs.entities.push_back(parse_entity_direct(p));
                    p.skip_ws();
                    char c = p.next_char();
                    if (c == ']') break;
                    if (c != ',') throw std::invalid_argument("entities array expected ',' or ']'");
                }
            }
            seen_entities = true;
        } else if (key == "sides") {
            p.expect('[');
            p.skip_ws();
            if (p.peek() == ']') {
                p.next_char();
            } else {
                while (true) {
                    obs.sides.push_back(parse_side_direct(p));
                    p.skip_ws();
                    char c = p.next_char();
                    if (c == ']') break;
                    if (c != ',') throw std::invalid_argument("sides array expected ',' or ']'");
                }
            }
            seen_sides = true;
        } else {
            throw std::invalid_argument("unknown observation field: " + key);
        }
        p.skip_ws();
        char c = p.next_char();
        if (c == '}') break;
        if (c != ',') throw std::invalid_argument("observation object expected ',' or '}'");
    }
    p.skip_ws();
    if (!p.eof()) {
        throw std::invalid_argument("trailing tokens on observation line");
    }
    if (!seen_tick || !seen_rng || !seen_avatar_count || !seen_ended ||
        !seen_winner || !seen_end_timer || !seen_entities || !seen_sides) {
        throw std::invalid_argument("observation line missing required fields");
    }
    if (enforce_schema) {
        if (expected_schema == SmokeSchema::V2 && !seen_stopped) {
            throw std::invalid_argument("v2 observation missing 'stopped' field");
        }
        if (expected_schema == SmokeSchema::V1 && seen_stopped) {
            throw std::invalid_argument("v1 observation unexpectedly has 'stopped' field");
        }
        obs.schema = expected_schema;
    } else {
        obs.schema = seen_stopped ? SmokeSchema::V2 : SmokeSchema::V1;
    }
    return obs;
}

// ============================================================================
// Replay Format & Game Version Rules (ports GameVersions.java & ReplayFormat.java)
// ============================================================================
bool is_client_16_402_17_data(std::string_view v) noexcept {
    return v == "16.402.18" || v == "16.402.19" || v == "16.402.21" || v == "16.402.22";
}

bool is_client_17_456_data(std::string_view v) noexcept {
    return v == "17.456.261206" || v == "17.456.261209" || v == "17.456.261210";
}

bool is_battle_data(std::string_view v) noexcept {
    return v == "16.635.8" || is_client_17_456_data(v);
}

struct ReplayFormatSpec {
    std::string data_version;
    std::map<std::string, std::string> root_pins;
    bool events = false;
    std::map<std::string, std::string> battle_pins;
    std::unordered_set<std::string> battle_carried;
    std::map<std::string, std::string> avatar_pins;
    std::unordered_set<std::string> avatar_carried;
    bool account_high_optional = false;
    std::unordered_set<std::string> deck_carried;
    std::unordered_set<std::string> card_carried;
    std::map<std::string, std::string> selection_pins;
    std::unordered_set<std::string> selection_carried;
    bool king_level_from_player_data = false;
    std::unordered_set<std::string> player_data_fields;
    bool cosmetic_carried = false;
    bool excluded_evolutions = false;
    bool ladder_events = false;
    bool input_summary = false;
    std::map<std::string, std::string> optional_player_pins;
};

ReplayFormatSpec make_v14_format(std::string_view version) {
    ReplayFormatSpec f{};
    f.data_version = std::string(version);
    f.avatar_pins = {{"expLevel", "1"}, {"npc", "false"}};
    f.selection_pins = {{"t", "0"}, {"c", "1"}};
    f.input_summary = is_client_17_456_data(version);
    if (f.input_summary) {
        f.optional_player_pins = {{"rgptwhl", "-1"}, {"rgptwhr", "-1"}};
    }
    return f;
}

ReplayFormatSpec make_v16_402_18_format(std::string_view version) {
    ReplayFormatSpec f{};
    f.data_version = std::string(version);
    f.root_pins = {{"srq", "[]"}, {"srs", "[]"}};
    f.events = true;
    f.battle_pins = {{"cardlvlmin", "0"}, {"rrb", "false"}, {"seb", "false"}};
    f.battle_carried = {"rkd"};
    f.avatar_pins = {{"npc", "false"}};
    f.avatar_carried = {
        "expLevel", "expPoints", "totalExpPoints", "clan_name", "clan_id_hi", "clan_id_lo",
        "badge", "welo", "scr", "spi", "spt", "lti", "birth_date", "rnk_sc"
    };
    f.account_high_optional = true;
    f.deck_carried = {"hdr"};
    f.card_carried = {"pr", "sc", "hsc"};
    f.selection_pins = {{"t", "0"}};
    f.selection_carried = {"c", "newu", "newf"};
    f.king_level_from_player_data = true;
    f.player_data_fields = {
        "kt", "em", "sk", "bn", "br", "brp", "egr", "npc", "hcl", "dts", "dbi",
        "ptix", "rrsmr", "ts", "sa"
    };
    f.cosmetic_carried = true;
    f.input_summary = is_client_17_456_data(version);
    if (f.input_summary) {
        f.optional_player_pins = {{"rgptwhl", "-1"}, {"rgptwhr", "-1"}};
    }
    return f;
}

ReplayFormatSpec make_v16_635_1_format(std::string_view version) {
    ReplayFormatSpec f = make_v16_402_18_format(version);
    f.excluded_evolutions = true;
    f.ladder_events = true;
    f.battle_pins.erase("cardlvlmin");
    f.battle_pins.erase("seb");
    f.battle_carried.insert("seb");
    f.player_data_fields.insert("trl");
    f.player_data_fields.insert("cpl");
    return f;
}

bool get_format_for(std::string_view version, ScenarioShape shape, ReplayFormatSpec& out) {
    if (shape == ScenarioShape::GENERATED) {
        if (version == "14.593.1" || is_client_16_402_17_data(version) || is_battle_data(version)) {
            out = make_v14_format(version);
            return true;
        }
        return false;
    }
    if (is_battle_data(version) || version == "16.635.3") {
        out = make_v16_635_1_format(version);
        return true;
    }
    if (is_client_16_402_17_data(version)) {
        out = make_v16_402_18_format(version);
        return true;
    }
    out = make_v14_format(version);
    return true;
}

void check_only_fields(
    const JsonValue& node,
    const std::string& where,
    const std::unordered_set<std::string>& allowed) {
    if (!node.is_object()) {
        throw std::invalid_argument(where + " must be a JSON object");
    }
    for (const auto& kv : node.obj_val) {
        if (allowed.find(kv.first) == allowed.end()) {
            throw UnsupportedScenarioError(
                "the field " + kv.first + ", which has no mapping",
                where + "." + kv.first);
        }
    }
}

void check_pin(
    const JsonValue& node,
    const std::string& field,
    const std::string& expected,
    const std::string& where) {
    const JsonValue& val = node.req(field);
    std::string actual = val.to_compact_json();
    if (actual != expected) {
        throw UnsupportedScenarioError(
            "a value of " + where + " other than " + expected + ", which has no production input",
            where + "=" + actual);
    }
}

std::string describe_packed_item(int32_t packed) {
    PackedPlayItem pi = PackedPlayItem::unpack(packed);
    std::ostringstream oss;
    oss << "evolution field " << pi.evo_field
        << ", option field " << pi.option
        << ", count field " << pi.count
        << ", level field " << pi.level_field
        << ", cosmetic field " << pi.cosmetic
        << ", slot flags field " << pi.slot_flags
        << ", deck index field " << pi.deck_index_plus_one
        << ", cost " << pi.cost;
    return oss.str();
}

int32_t find_side_for_account(
    const JsonValue& body,
    const std::string& field,
    const int32_t account_hi[2],
    const int32_t account_lo[2]) {
    int32_t hi = body.req("idHi").as_i32();
    int32_t lo = body.req("idLo").as_i32();
    int32_t matched = -1;
    for (int32_t s = 0; s < 2; ++s) {
        if (account_hi[s] == hi && account_lo[s] == lo) {
            matched = s;
        }
    }
    if (matched < 0) {
        throw std::invalid_argument(
            field + " names unknown account " + std::to_string(hi) + "/" + std::to_string(lo));
    }
    return matched;
}

bool set_diff_failure(
    OfficialDiffReport& report,
    int32_t tick,
    std::string path,
    std::string expected_val,
    std::string actual_val) {
    report.match = false;
    report.first_tick = tick;
    report.json_path = std::move(path);
    report.expected_value = std::move(expected_val);
    report.actual_value = std::move(actual_val);
    report.summary = "tick " + std::to_string(tick) + " mismatch at " + report.json_path
        + ": expected=" + report.expected_value + " actual=" + report.actual_value;
    return false;
}

std::string json_quote(std::string_view s) {
    std::string out;
    JsonValue::append_escaped_string(out, s);
    return out;
}

} // namespace

// ============================================================================
// SHA-256 Public API
// ============================================================================
std::string sha256_hex(const uint8_t* data, size_t len) {
    Sha256 ctx;
    if (len > 0 && data != nullptr) {
        ctx.update(data, len);
    }
    return ctx.finish_hex();
}

std::string sha256_hex(std::string_view text) {
    return sha256_hex(reinterpret_cast<const uint8_t*>(text.data()), text.size());
}

std::string sha256_file_hex(const std::string& path, bool normalize_crlf_to_lf) {
    std::string raw = read_file_bytes(path);
    if (normalize_crlf_to_lf) {
        std::string lf = normalize_crlf(raw);
        return sha256_hex(lf);
    }
    return sha256_hex(raw);
}

bool verify_file_sha256(
    const std::string& path,
    std::string_view expected_hex,
    bool allow_crlf_fallback,
    bool* out_used_crlf_fallback,
    std::string* out_actual_hex) {
    if (out_used_crlf_fallback != nullptr) *out_used_crlf_fallback = false;
    std::string raw = read_file_bytes(path);
    std::string digest = sha256_hex(raw);
    if (digest == expected_hex) {
        if (out_actual_hex != nullptr) *out_actual_hex = digest;
        return true;
    }
    if (allow_crlf_fallback && raw.find("\r\n") != std::string::npos) {
        std::string lf = normalize_crlf(raw);
        std::string lf_digest = sha256_hex(lf);
        if (lf_digest == expected_hex) {
            if (out_used_crlf_fallback != nullptr) *out_used_crlf_fallback = true;
            if (out_actual_hex != nullptr) *out_actual_hex = lf_digest;
            return true;
        }
    }
    if (out_actual_hex != nullptr) *out_actual_hex = digest;
    return false;
}

// ============================================================================
// SmokeSchema & Reference Manifest
// ============================================================================
SmokeSchema parse_smoke_schema_id(std::string_view schema_id) {
    if (schema_id == "crforge.native-battle-smoke.v1") return SmokeSchema::V1;
    if (schema_id == "crforge.native-battle-smoke.v2") return SmokeSchema::V2;
    throw std::invalid_argument("Unsupported smoke schema id: " + std::string(schema_id));
}

OfficialReferenceManifest parse_reference_manifest(std::string_view json_text) {
    JsonParser parser(json_text);
    JsonValue root = parser.parse_root();
    if (!root.is_object()) {
        throw std::invalid_argument("reference.json root must be an object");
    }
    OfficialReferenceManifest m{};
    m.schema_id = root.req("schema").as_str();
    m.schema = parse_smoke_schema_id(m.schema_id);
    m.ticks = root.req("ticks").as_i32();
    m.executed_ticks = root.has("executed_ticks") ? root.req("executed_ticks").as_i32() : m.ticks;
    m.observations = root.req("observations").as_i32();
    m.trace_sha256 = root.req("trace_sha256").as_str();
    m.scenario_sha256 = root.req("scenario_sha256").as_str();
    if (const JsonValue* term = root.get("termination")) {
        m.has_termination = true;
        m.termination_reason = term->req("reason").as_str();
        m.termination_tick = term->req("tick").as_i32();
    }
    return m;
}

OfficialReferenceManifest load_reference_manifest(const std::string& path) {
    return parse_reference_manifest(read_file_bytes(path));
}

// ============================================================================
// OfficialObservation Parse / Format / Load / Serialize
// ============================================================================
OfficialObservation parse_official_observation(
    std::string_view json_line, SmokeSchema expected_schema) {
    return parse_observation_impl(json_line, true, expected_schema);
}

OfficialObservation parse_official_observation(std::string_view json_line) {
    return parse_observation_impl(json_line, false, SmokeSchema::V1);
}

std::string format_official_observation(const OfficialObservation& obs) {
    // Exact alphabetical key order matching SmokeObserver + ReplaySmokeRun.OBSERVATION_WRITER:
    // Top-level: avatar_count, end_timer, ended, entities, rng, sides, [stopped], tick, winner
    std::string out;
    out.reserve(256 + obs.entities.size() * 96 + obs.sides.size() * 80);

    out.append("{\"avatar_count\":");
    out.append(std::to_string(obs.avatar_count));
    out.append(",\"end_timer\":");
    out.append(std::to_string(obs.end_timer));
    out.append(",\"ended\":");
    out.append(obs.ended ? "true" : "false");
    out.append(",\"entities\":[");
    for (size_t i = 0; i < obs.entities.size(); ++i) {
        if (i > 0) out.push_back(',');
        const OfficialEntityObservation& e = obs.entities[i];
        if (e.is_character) {
            // Character sorted keys: hp, id, max_hp, row, shield, side, state, x, y
            out.append("{\"hp\":");
            if (e.has_hitpoints) out.append(std::to_string(e.hp));
            else out.append("null");
            out.append(",\"id\":");
            out.append(std::to_string(e.id));
            out.append(",\"max_hp\":");
            if (e.has_hitpoints) out.append(std::to_string(e.max_hp));
            else out.append("null");
            out.append(",\"row\":");
            JsonValue::append_escaped_string(out, e.row);
            out.append(",\"shield\":");
            if (e.has_hitpoints) out.append(std::to_string(e.shield));
            else out.append("null");
            out.append(",\"side\":");
            out.append(std::to_string(e.side));
            out.append(",\"state\":");
            out.append(std::to_string(e.state));
            out.append(",\"x\":");
            out.append(std::to_string(e.x));
            out.append(",\"y\":");
            out.append(std::to_string(e.y));
            out.push_back('}');
        } else {
            // Non-character sorted keys: id, side, x, y
            out.append("{\"id\":");
            out.append(std::to_string(e.id));
            out.append(",\"side\":");
            out.append(std::to_string(e.side));
            out.append(",\"x\":");
            out.append(std::to_string(e.x));
            out.append(",\"y\":");
            out.append(std::to_string(e.y));
            out.push_back('}');
        }
    }
    out.append("],\"rng\":");
    out.append(std::to_string(obs.rng));
    out.append(",\"sides\":[");
    for (size_t i = 0; i < obs.sides.size(); ++i) {
        if (i > 0) out.push_back(',');
        const OfficialSideObservation& s = obs.sides[i];
        // Side sorted keys: elixir, hand, queue, refill_ms, side
        out.append("{\"elixir\":");
        out.append(std::to_string(s.elixir));
        out.append(",\"hand\":[");
        for (size_t j = 0; j < s.hand.size(); ++j) {
            if (j > 0) out.push_back(',');
            out.append(std::to_string(s.hand[j]));
        }
        out.append("],\"queue\":[");
        for (size_t j = 0; j < s.queue.size(); ++j) {
            if (j > 0) out.push_back(',');
            out.append(std::to_string(s.queue[j]));
        }
        out.append("],\"refill_ms\":");
        out.append(std::to_string(s.refill_ms));
        out.append(",\"side\":");
        out.append(std::to_string(s.side));
        out.push_back('}');
    }
    out.push_back(']');
    if (obs.schema == SmokeSchema::V2) {
        out.append(",\"stopped\":");
        out.append(obs.stopped ? "true" : "false");
    }
    out.append(",\"tick\":");
    out.append(std::to_string(obs.tick));
    out.append(",\"winner\":");
    out.append(std::to_string(obs.winner));
    out.push_back('}');
    return out;
}

std::vector<OfficialObservation> load_official_trace(
    const std::string& path,
    SmokeSchema expected_schema,
    std::string* out_sha256) {
    std::string bytes = read_file_bytes(path);
    if (out_sha256 != nullptr) {
        *out_sha256 = sha256_hex(bytes);
    }
    std::vector<OfficialObservation> out;
    size_t start = 0;
    size_t n = bytes.size();
    while (start < n) {
        size_t end = start;
        while (end < n && bytes[end] != '\n' && bytes[end] != '\r') {
            ++end;
        }
        std::string_view line(bytes.data() + start, end - start);
        out.push_back(parse_official_observation(line, expected_schema));
        if (end < n && bytes[end] == '\r' && end + 1 < n && bytes[end + 1] == '\n') {
            start = end + 2;
        } else if (end < n) {
            start = end + 1;
        } else {
            start = n;
        }
    }
    return out;
}

std::string serialize_official_trace(const std::vector<OfficialObservation>& trace) {
    std::string out;
    out.reserve(trace.size() * 1024);
    for (const OfficialObservation& obs : trace) {
        out.append(format_official_observation(obs));
        out.push_back('\n');
    }
    return out;
}

// ============================================================================
// Zero-Tolerance Comparator (exact sorted key order of ReferenceComparison.java)
// ============================================================================
bool diff_official_observation(
    const OfficialObservation& expected,
    const OfficialObservation& actual,
    OfficialDiffReport& out_report) {
    out_report = OfficialDiffReport{};
    out_report.compared_steps = 1;
    int32_t tick = expected.tick;

    // 0. Object key set check first (matches ReferenceComparison.firstDifference: missing/extra fields)
    if (expected.schema != actual.schema) {
        if (expected.schema == SmokeSchema::V2) {
            return set_diff_failure(out_report, tick, "$", "missing_fields:[\"stopped\"]", "extra_fields:[]");
        }
        return set_diff_failure(out_report, tick, "$", "missing_fields:[]", "extra_fields:[\"stopped\"]");
    }

    // 1. avatar_count
    if (expected.avatar_count != actual.avatar_count) {
        return set_diff_failure(
            out_report, tick, "$.avatar_count",
            std::to_string(expected.avatar_count), std::to_string(actual.avatar_count));
    }
    // 2. end_timer
    if (expected.end_timer != actual.end_timer) {
        return set_diff_failure(
            out_report, tick, "$.end_timer",
            std::to_string(expected.end_timer), std::to_string(actual.end_timer));
    }
    // 3. ended
    if (expected.ended != actual.ended) {
        return set_diff_failure(
            out_report, tick, "$.ended",
            expected.ended ? "true" : "false", actual.ended ? "true" : "false");
    }
    // 4. entities
    if (expected.entities.size() != actual.entities.size()) {
        return set_diff_failure(
            out_report, tick, "$.entities.length",
            std::to_string(expected.entities.size()), std::to_string(actual.entities.size()));
    }
    for (size_t i = 0; i < expected.entities.size(); ++i) {
        const OfficialEntityObservation& e = expected.entities[i];
        const OfficialEntityObservation& a = actual.entities[i];
        std::string base = "$.entities[" + std::to_string(i) + "]";
        if (e.is_character != a.is_character) {
            if (e.is_character) {
                return set_diff_failure(
                    out_report, tick, base,
                    "missing_fields:[\"hp\",\"max_hp\",\"row\",\"shield\",\"state\"]",
                    "extra_fields:[]");
            }
            return set_diff_failure(
                out_report, tick, base,
                "missing_fields:[]",
                "extra_fields:[\"hp\",\"max_hp\",\"row\",\"shield\",\"state\"]");
        }
        if (e.is_character) {
            // Sorted keys: hp, id, max_hp, row, shield, side, state, x, y
            if (e.has_hitpoints != a.has_hitpoints || (e.has_hitpoints && e.hp != a.hp)) {
                return set_diff_failure(
                    out_report, tick, base + ".hp",
                    e.has_hitpoints ? std::to_string(e.hp) : "null",
                    a.has_hitpoints ? std::to_string(a.hp) : "null");
            }
            if (e.id != a.id) {
                return set_diff_failure(
                    out_report, tick, base + ".id",
                    std::to_string(e.id), std::to_string(a.id));
            }
            if (e.has_hitpoints != a.has_hitpoints || (e.has_hitpoints && e.max_hp != a.max_hp)) {
                return set_diff_failure(
                    out_report, tick, base + ".max_hp",
                    e.has_hitpoints ? std::to_string(e.max_hp) : "null",
                    a.has_hitpoints ? std::to_string(a.max_hp) : "null");
            }
            if (e.row != a.row) {
                return set_diff_failure(
                    out_report, tick, base + ".row",
                    json_quote(e.row), json_quote(a.row));
            }
            if (e.has_hitpoints != a.has_hitpoints || (e.has_hitpoints && e.shield != a.shield)) {
                return set_diff_failure(
                    out_report, tick, base + ".shield",
                    e.has_hitpoints ? std::to_string(e.shield) : "null",
                    a.has_hitpoints ? std::to_string(a.shield) : "null");
            }
            if (e.side != a.side) {
                return set_diff_failure(
                    out_report, tick, base + ".side",
                    std::to_string(e.side), std::to_string(a.side));
            }
            if (e.state != a.state) {
                return set_diff_failure(
                    out_report, tick, base + ".state",
                    std::to_string(e.state), std::to_string(a.state));
            }
            if (e.x != a.x) {
                return set_diff_failure(
                    out_report, tick, base + ".x",
                    std::to_string(e.x), std::to_string(a.x));
            }
            if (e.y != a.y) {
                return set_diff_failure(
                    out_report, tick, base + ".y",
                    std::to_string(e.y), std::to_string(a.y));
            }
        } else {
            // Sorted keys: id, side, x, y
            if (e.id != a.id) {
                return set_diff_failure(
                    out_report, tick, base + ".id",
                    std::to_string(e.id), std::to_string(a.id));
            }
            if (e.side != a.side) {
                return set_diff_failure(
                    out_report, tick, base + ".side",
                    std::to_string(e.side), std::to_string(a.side));
            }
            if (e.x != a.x) {
                return set_diff_failure(
                    out_report, tick, base + ".x",
                    std::to_string(e.x), std::to_string(a.x));
            }
            if (e.y != a.y) {
                return set_diff_failure(
                    out_report, tick, base + ".y",
                    std::to_string(e.y), std::to_string(a.y));
            }
        }
    }
    // 5. rng
    if (expected.rng != actual.rng) {
        return set_diff_failure(
            out_report, tick, "$.rng",
            std::to_string(expected.rng), std::to_string(actual.rng));
    }
    // 6. sides
    if (expected.sides.size() != actual.sides.size()) {
        return set_diff_failure(
            out_report, tick, "$.sides.length",
            std::to_string(expected.sides.size()), std::to_string(actual.sides.size()));
    }
    for (size_t i = 0; i < expected.sides.size(); ++i) {
        const OfficialSideObservation& es = expected.sides[i];
        const OfficialSideObservation& as = actual.sides[i];
        std::string base = "$.sides[" + std::to_string(i) + "]";
        // Sorted keys: elixir, hand, queue, refill_ms, side
        if (es.elixir != as.elixir) {
            return set_diff_failure(
                out_report, tick, base + ".elixir",
                std::to_string(es.elixir), std::to_string(as.elixir));
        }
        if (es.hand.size() != as.hand.size()) {
            return set_diff_failure(
                out_report, tick, base + ".hand.length",
                std::to_string(es.hand.size()), std::to_string(as.hand.size()));
        }
        for (size_t j = 0; j < es.hand.size(); ++j) {
            if (es.hand[j] != as.hand[j]) {
                return set_diff_failure(
                    out_report, tick, base + ".hand[" + std::to_string(j) + "]",
                    std::to_string(es.hand[j]), std::to_string(as.hand[j]));
            }
        }
        if (es.queue.size() != as.queue.size()) {
            return set_diff_failure(
                out_report, tick, base + ".queue.length",
                std::to_string(es.queue.size()), std::to_string(as.queue.size()));
        }
        for (size_t j = 0; j < es.queue.size(); ++j) {
            if (es.queue[j] != as.queue[j]) {
                return set_diff_failure(
                    out_report, tick, base + ".queue[" + std::to_string(j) + "]",
                    std::to_string(es.queue[j]), std::to_string(as.queue[j]));
            }
        }
        if (es.refill_ms != as.refill_ms) {
            return set_diff_failure(
                out_report, tick, base + ".refill_ms",
                std::to_string(es.refill_ms), std::to_string(as.refill_ms));
        }
        if (es.side != as.side) {
            return set_diff_failure(
                out_report, tick, base + ".side",
                std::to_string(es.side), std::to_string(as.side));
        }
    }
    // 7. stopped (V2 only)
    if (expected.schema == SmokeSchema::V2 && expected.stopped != actual.stopped) {
        return set_diff_failure(
            out_report, tick, "$.stopped",
            expected.stopped ? "true" : "false", actual.stopped ? "true" : "false");
    }
    // 8. tick
    if (expected.tick != actual.tick) {
        return set_diff_failure(
            out_report, tick, "$.tick",
            std::to_string(expected.tick), std::to_string(actual.tick));
    }
    // 9. winner
    if (expected.winner != actual.winner) {
        return set_diff_failure(
            out_report, tick, "$.winner",
            std::to_string(expected.winner), std::to_string(actual.winner));
    }

    out_report.match = true;
    out_report.summary = "diagnostic_match";
    return true;
}

bool diff_official_trace(
    const std::vector<OfficialObservation>& expected,
    const std::vector<OfficialObservation>& actual,
    OfficialDiffReport& out_report) {
    out_report = OfficialDiffReport{};
    size_t common = std::min(expected.size(), actual.size());
    for (size_t i = 0; i < common; ++i) {
        if (!diff_official_observation(expected[i], actual[i], out_report)) {
            out_report.first_tick = static_cast<int32_t>(i);
            out_report.equal_prefix_steps = i > 0 ? static_cast<int32_t>(i - 1) : 0;
            out_report.compared_steps = -1;
            return false;
        }
    }
    if (expected.size() != actual.size()) {
        set_diff_failure(
            out_report,
            static_cast<int32_t>(common),
            "$.observations.length",
            std::to_string(expected.size()),
            std::to_string(actual.size()));
        out_report.equal_prefix_steps = common > 0 ? static_cast<int32_t>(common - 1) : 0;
        out_report.compared_steps = -1;
        return false;
    }
    out_report.match = true;
    out_report.first_tick = -1;
    out_report.equal_prefix_steps = -1;
    out_report.compared_steps = expected.empty() ? 0 : static_cast<int32_t>(expected.size() - 1);
    out_report.summary = "diagnostic_match (" + std::to_string(out_report.compared_steps) + " steps)";
    return true;
}

// ============================================================================
// CommandTypes & ReplayDataIds Resolution
// ============================================================================
CommandTypes CommandTypes::for_version(std::string_view data_version) {
    CommandTypes ct{};
    ct.data_version = std::string(data_version);
    if (data_version == "14.593.1") {
        ct.play = 124;
        ct.ability = 178;
        ct.valid = true;
    } else if (is_client_16_402_17_data(data_version)
            || is_battle_data(data_version)
            || data_version == "16.635.3") {
        ct.play = 153;
        ct.ability = 189;
        ct.valid = true;
    }
    return ct;
}

int32_t resolve_location_by_replay_id(const GameTables& tables, int32_t replay_id) noexcept {
    bool c17 = tables.is_client_17();
    for (size_t i = 0; i < tables.locations.size(); ++i) {
        const LocationRow& loc = tables.locations[i];
        int32_t loc_id = 0;
        if (c17) {
            if (loc.has_legacy_global_id != 0 && loc.legacy_global_id != 0) {
                loc_id = loc.legacy_global_id;
            } else {
                std::string key = "LogicLocationData";
                key.append(tables.str(loc.name));
                loc_id = fnv1a_32(key);
            }
        } else {
            loc_id = REPLAY_LOCATION_TABLE_ID * REPLAY_IDS_PER_TABLE + loc.row_index;
        }
        if (loc_id == replay_id) {
            return static_cast<int32_t>(i);
        }
    }
    return INVALID_ROW_INDEX;
}

int32_t resolve_game_mode_by_replay_id(const GameTables& tables, int32_t replay_id) noexcept {
    if (replay_id / REPLAY_IDS_PER_TABLE != REPLAY_GAME_MODE_TABLE_ID) {
        return INVALID_ROW_INDEX;
    }
    int32_t target_idx = replay_id % REPLAY_IDS_PER_TABLE;
    for (size_t i = 0; i < tables.game_modes.size(); ++i) {
        if (tables.game_modes[i].row_index == target_idx) {
            return static_cast<int32_t>(i);
        }
    }
    return INVALID_ROW_INDEX;
}

int32_t resolve_arena_by_replay_id(const GameTables& tables, int32_t replay_id) noexcept {
    if (replay_id / REPLAY_IDS_PER_TABLE != REPLAY_ARENA_TABLE_ID) {
        return INVALID_ROW_INDEX;
    }
    int32_t target_idx = replay_id % REPLAY_IDS_PER_TABLE;
    for (size_t i = 0; i < tables.arenas.size(); ++i) {
        if (tables.arenas[i].row_index == target_idx) {
            return static_cast<int32_t>(i);
        }
    }
    return INVALID_ROW_INDEX;
}

int32_t resolve_support_card_by_replay_id(const GameTables& tables, int32_t replay_id) noexcept {
    if (replay_id / REPLAY_IDS_PER_TABLE != REPLAY_SUPPORT_CARD_TABLE_ID) {
        return INVALID_ROW_INDEX;
    }
    int32_t target_idx = replay_id % REPLAY_IDS_PER_TABLE;
    for (size_t i = 0; i < tables.support_cards.size(); ++i) {
        if (tables.support_cards[i].row_index == target_idx) {
            return static_cast<int32_t>(i);
        }
    }
    return INVALID_ROW_INDEX;
}

int32_t resolve_card_by_replay_id(const GameTables& tables, int32_t replay_id) noexcept {
    return tables.find_card_by_replay_id(replay_id);
}

ScenarioShape detect_scenario_shape(std::string_view json_text) {
    JsonParser parser(json_text);
    JsonValue root = parser.parse_root();
    if (root.has("srq") || root.has("srs")) {
        return ScenarioShape::REPLAY;
    }
    if (const JsonValue* battle = root.get("battle")) {
        if (battle->has("cardlvlmin") || battle->has("rrb") || battle->has("seb")) {
            return ScenarioShape::REPLAY;
        }
        if (const JsonValue* hbd = battle->get("hbd")) {
            if (hbd->is_array() && !hbd->arr_val.empty() && hbd->arr_val[0].has("kt")) {
                return ScenarioShape::REPLAY;
            }
        }
    }
    return ScenarioShape::GENERATED;
}

// ============================================================================
// ReplayScenario.translate() Full C++17 Port
// ============================================================================
OfficialScenarioPlan parse_official_scenario(
    std::string_view json_text,
    const GameTables& tables,
    ScenarioShape shape) {
    JsonParser parser(json_text);
    JsonValue scenario = parser.parse_root();
    if (!scenario.is_object()) {
        throw std::invalid_argument("scenario root must be a JSON object");
    }

    ReplayFormatSpec format{};
    if (!get_format_for(tables.version(), shape, format)) {
        throw UnsupportedScenarioError(
            "a generated case of data version " + std::string(tables.version())
                + ", whose generated cases' fields no recorded battle has established",
            shape == ScenarioShape::GENERATED ? "the scenario shape generated" : "the scenario shape replay");
    }
    CommandTypes cmd_types = CommandTypes::for_version(tables.version());

    OfficialScenarioPlan plan{};
    plan.shape = shape;

    // 1. Optional capture block validation
    if (const JsonValue* cap = scenario.get("capture")) {
        if (!cap->is_object()) {
            throw UnsupportedScenarioError("a capture block that is not an object", "capture");
        }
        check_only_fields(*cap, "capture", {"client_version", "content_version", "content_sha", "captured_at"});
        for (const char* k : {"client_version", "content_version", "content_sha", "captured_at"}) {
            if (const JsonValue* v = cap->get(k)) {
                if (!v->is_string()) {
                    throw UnsupportedScenarioError(
                        "a capture block field that is not a string", std::string("capture.") + k);
                }
            }
        }
        if (!cap->has("client_version")) {
            throw UnsupportedScenarioError("a capture block that names no client_version", "capture.client_version");
        }
        if (!cap->has("content_sha")) {
            throw UnsupportedScenarioError("a capture block that names no content_sha", "capture.content_sha");
        }
        plan.capture.present = true;
        plan.capture.client_version = cap->req("client_version").as_str();
        plan.capture.content_sha = cap->req("content_sha").as_str();
        if (const JsonValue* cv = cap->get("content_version")) {
            plan.capture.content_version = cv->as_str();
        }
        if (const JsonValue* ca = cap->get("captured_at")) {
            plan.capture.captured_at = ca->as_str();
        }
        if (plan.capture.content_sha != tables.content_sha()) {
            throw UnsupportedScenarioError(
                "replay content_sha does not match tables",
                "capture.content_sha=" + plan.capture.content_sha);
        }
        if (!plan.capture.content_version.empty() && plan.capture.content_version != tables.version()) {
            throw UnsupportedScenarioError(
                "replay content_version does not match tables",
                "capture.content_version=" + plan.capture.content_version);
        }
    }

    // 2. Root fields
    plan.seed = scenario.req("rndSeed").as_i32();
    if (const JsonValue* tv = scenario.get("time")) {
        plan.time = tv->as_i32();
    }
    if (const JsonValue* et = scenario.get("endTick")) {
        plan.end_tick = et->as_i32();
    }

    if (format.events) {
        const JsonValue& evts = scenario.req("evt");
        if (!evts.is_array()) {
            throw std::invalid_argument("evt must be a JSON array");
        }
        static const std::unordered_set<std::string> kEventFields = {
            "type", "id_hi", "id_lo", "ticks", "params", "coords"
        };
        for (size_t i = 0; i < evts.arr_val.size(); ++i) {
            const JsonValue& ev = evts.arr_val[i];
            std::string where = "evt[" + std::to_string(i) + "]";
            check_only_fields(ev, where, kEventFields);
            int32_t etype = ev.req("type").as_i32();
            if (etype != 1 && etype != 3 && etype != 5 && etype != 10) {
                throw UnsupportedScenarioError(
                    "unsupported replay event type", where + ".type=" + std::to_string(etype));
            }
        }
    } else {
        check_pin(scenario, "evt", "[]", "evt");
    }

    for (const auto& kv : format.root_pins) {
        check_pin(scenario, kv.first, kv.second, kv.first);
    }

    std::unordered_set<std::string> root_allowed = {
        "rndSeed", "time", "endTick", "battle", "cmd", "evt", "capture"
    };
    for (const auto& kv : format.root_pins) root_allowed.insert(kv.first);
    if (format.input_summary) root_allowed.insert("input_summary");
    check_only_fields(scenario, "$", root_allowed);

    // 3. Battle header
    const JsonValue& battle = scenario.req("battle");
    std::unordered_set<std::string> battle_allowed = {
        "gmt", "plt", "t1s", "t2s", "gamemode", "hm", "lvlcap", "stp",
        "trail", "te", "tps", "arena", "deck0", "avatar0", "deck1", "avatar1",
        "location", "hbd"
    };
    for (const auto& kv : format.battle_pins) battle_allowed.insert(kv.first);
    for (const auto& k : format.battle_carried) battle_allowed.insert(k);
    if (format.ladder_events) {
        battle_allowed.insert("event");
        battle_allowed.insert("cardlvlmin");
    }
    check_only_fields(battle, "battle", battle_allowed);

    // 4. Game mode resolution
    plan.game_mode_replay_id = battle.req("gamemode").as_i32();
    plan.game_mode_id = resolve_game_mode_by_replay_id(tables, plan.game_mode_replay_id);
    if (plan.game_mode_id == INVALID_ROW_INDEX) {
        throw std::invalid_argument(
            "battle.gamemode=" + std::to_string(plan.game_mode_replay_id) + " names no game_modes row");
    }
    const GameModeRow& gm = tables.game_modes[static_cast<size_t>(plan.game_mode_id)];
    plan.game_mode_name = std::string(tables.str(gm.name));

    std::map<std::string, std::string> mode_header = {
        {"gmt", "1"}, {"lvlcap", "0"}, {"trail", "170000000"}
    };
    bool is_event_mode = false;
    std::string event_mode_tps;

    if (plan.game_mode_name == "Ladder") {
        // Default Ladder header
    } else if (plan.game_mode_name == "Ranked1v1_NewArena"
            || plan.game_mode_name == "Ranked1v1_NewArena2") {
        mode_header = {{"gmt", "13"}, {"lvlcap", "16"}, {"trail", "-1"}};
    } else if (plan.game_mode_name == "Challenge_AllCards_EventDeck_NoSet") {
        is_event_mode = true;
        event_mode_tps = "2";
    } else if (plan.game_mode_name == "Showdown_Friendly") {
        is_event_mode = true;
        event_mode_tps = "0";
    } else {
        throw UnsupportedScenarioError(
            "the game mode " + plan.game_mode_name,
            "battle.gamemode=" + std::to_string(plan.game_mode_replay_id));
    }

    if (is_event_mode) {
        if (!format.ladder_events || !battle.has("event")) {
            throw UnsupportedScenarioError(
                "the game mode " + plan.game_mode_name + " without an event",
                "battle.gamemode=" + std::to_string(plan.game_mode_replay_id));
        }
        std::string_view adj = tables.str(gm.card_level_adjustment);
        if (adj != "Friendly") {
            throw UnsupportedScenarioError(
                "unsupported card level adjustment under event: " + std::string(adj),
                "battle.gamemode=" + std::to_string(plan.game_mode_replay_id));
        }
        int32_t tourney_exp = tables.global_config.tournament_max_exp_level;
        bool found_exp = false;
        for (const ExpLevelRow& er : tables.exp_levels) {
            if (er.row_index == tourney_exp - 1) {
                plan.friendly_level = er.summoner_level;
                found_exp = true;
                break;
            }
        }
        if (!found_exp) {
            throw UnsupportedScenarioError(
                "missing TOURNAMENT_MAX_EXP_LEVEL row", "tables.exp_levels");
        }
    }

    // 5. Location resolution (must be tilemaps/tilemap.csv)
    plan.location_replay_id = battle.req("location").as_i32();
    plan.location_id = resolve_location_by_replay_id(tables, plan.location_replay_id);
    if (plan.location_id == INVALID_ROW_INDEX) {
        throw std::invalid_argument(
            "battle.location=" + std::to_string(plan.location_replay_id) + " names no locations row");
    }
    const LocationRow& loc = tables.locations[static_cast<size_t>(plan.location_id)];
    plan.location_name = std::string(tables.str(loc.name));
    std::string_view tile_map = tables.str(loc.tile_data_file_name);
    if (tile_map != "tilemaps/tilemap.csv") {
        throw UnsupportedScenarioError(
            "the map " + std::string(tile_map) + " of location " + plan.location_name,
            "battle.location=" + std::to_string(plan.location_replay_id));
    }

    // 6. Optional event block
    const JsonValue* event_node = format.ladder_events ? battle.get("event") : nullptr;
    if (event_node != nullptr) {
        if (plan.game_mode_name != "Ladder" && !is_event_mode) {
            throw UnsupportedScenarioError(
                "the game mode " + plan.game_mode_name + " under an event",
                "battle.gamemode=" + std::to_string(plan.game_mode_replay_id));
        }
        std::string_view deck_sel = tables.str(gm.deck_selection);
        if (deck_sel != "Collection" && deck_sel != "EventDeck") {
            throw UnsupportedScenarioError(
                "an event on a game mode whose deck selection is " + std::string(deck_sel),
                "battle.gamemode=" + std::to_string(plan.game_mode_replay_id));
        }
        if (!event_node->is_object() || !event_node->has("id") || !event_node->req("id").is_int()) {
            throw UnsupportedScenarioError("an event with no id", "battle.event");
        }
        plan.has_event = true;
        plan.event_id = event_node->req("id").as_i32();
        mode_header["gmt"] = "16";
        mode_header["te"] = std::to_string(plan.event_id);
        if (is_event_mode) {
            mode_header["tps"] = event_mode_tps;
        }
    }

    for (const char* field : {"gmt", "plt", "tps"}) {
        auto it = mode_header.find(field);
        check_pin(battle, field, it != mode_header.end() ? it->second : "1", field);
    }
    for (const char* field : {"t1s", "t2s", "lvlcap", "stp"}) {
        auto it = mode_header.find(field);
        check_pin(battle, field, it != mode_header.end() ? it->second : "0", field);
    }
    plan.level_cap = battle.req("lvlcap").as_i32();
    check_pin(battle, "hm", "false", "hm");
    if (event_node == nullptr) {
        check_pin(battle, "trail", mode_header["trail"], "trail");
        check_pin(battle, "te", "-1", "te");
    } else {
        (void)battle.req("trail");
        check_pin(battle, "te", mode_header["te"], "te");
    }
    plan.battle_arena_replay_id = battle.req("arena").as_i32();
    for (const auto& kv : format.battle_pins) {
        check_pin(battle, kv.first, kv.second, kv.first);
    }

    // 7. Player data (`hbd`)
    int32_t king_levels[2] = {0, 0};
    bool has_king_levels = false;
    const JsonValue& hbd = battle.req("hbd");
    if (!hbd.is_array()) {
        throw std::invalid_argument("battle.hbd must be a JSON array");
    }
    if (!format.king_level_from_player_data) {
        for (size_t i = 0; i < hbd.arr_val.size(); ++i) {
            std::string compact = hbd.arr_val[i].to_compact_json();
            // Canonical JSON for {"em":{"de":[],"oe":[]}} (keys sorted by std::map)
            if (compact != "{\"em\":{\"de\":[],\"oe\":[]}}") {
                throw UnsupportedScenarioError(
                    "a player's data other than one with no emotes listed",
                    "battle.hbd=" + compact);
            }
            plan.player_data_choices.push_back(REPLAY_NO_EMOTES_CHOICES);
        }
    } else {
        if (hbd.arr_val.size() != 2) {
            throw UnsupportedScenarioError(
                "players' data must have 2 entries", "battle.hbd");
        }
        has_king_levels = true;
        int32_t common_id = tables.find_rarity_by_name("Common");
        if (common_id == INVALID_ROW_INDEX) {
            throw std::runtime_error("tables missing Common rarity");
        }
        int32_t level_count = tables.rarities[static_cast<size_t>(common_id)].level_count;
        std::unordered_set<std::string> pd_allowed = format.player_data_fields;
        if (format.excluded_evolutions) pd_allowed.insert("es");
        for (const auto& kv : format.optional_player_pins) pd_allowed.insert(kv.first);

        for (int32_t side = 0; side < 2; ++side) {
            const JsonValue& entry = hbd.arr_val[static_cast<size_t>(side)];
            std::string where = "battle.hbd[" + std::to_string(side) + "]";
            check_only_fields(entry, where, pd_allowed);
            for (const auto& kv : format.optional_player_pins) {
                if (entry.has(kv.first)) {
                    check_pin(entry, kv.first, kv.second, where + "." + kv.first);
                }
            }
            if (format.excluded_evolutions) {
                if (const JsonValue* es = entry.get("es")) {
                    if (!es->is_array()) {
                        throw UnsupportedScenarioError(
                            "excluded evolutions not an array", where + ".es");
                    }
                    for (const JsonValue& id_node : es->arr_val) {
                        if (!id_node.is_int()) {
                            throw UnsupportedScenarioError(
                                "excluded evolution not an integer data id", where + ".es");
                        }
                        int32_t cid = resolve_card_by_replay_id(tables, id_node.as_i32());
                        if (cid == INVALID_ROW_INDEX) {
                            throw UnsupportedScenarioError(
                                "an excluded evolution of no row the tables hold",
                                where + ".es=" + std::to_string(id_node.as_i32()));
                        }
                        plan.excluded_evolutions[side].push_back(cid);
                        plan.excluded_evolution_names[side].push_back(
                            std::string(tables.str(tables.cards[static_cast<size_t>(cid)].name)));
                    }
                }
            }
            if (const JsonValue* cpl = entry.get("cpl")) {
                if (!cpl->is_int()) {
                    throw UnsupportedScenarioError(
                        "a competitive league reference that is not a signed data id",
                        where + ".cpl");
                }
            }
            const JsonValue& kt = entry.req("kt");
            if (!kt.is_int() || kt.as_i32() < 1 || kt.as_i32() > level_count) {
                throw UnsupportedScenarioError(
                    "king level outside Common rarity LevelCount",
                    where + ".kt=" + kt.to_compact_json());
            }
            king_levels[side] = kt.as_i32();
            plan.player_data_choices.push_back(REPLAY_NO_EMOTES_CHOICES);
        }
    }

    // 8. Decks, Towers, and Avatars (side 0 then side 1)
    static const std::unordered_set<std::string> kBuiltTowerSelections = {
        "King_PrincessTowers", "King_CannonTowers", "King_KnifeTowers", "King_ChefTowers"
    };

    for (int32_t side = 0; side < 2; ++side) {
        std::string deck_key = "deck" + std::to_string(side);
        std::string deck_where = "battle." + deck_key;
        const JsonValue& deck = battle.req(deck_key);

        std::unordered_set<std::string> deck_allowed = format.deck_carried;
        deck_allowed.insert("sp");
        deck_allowed.insert("sc");
        check_only_fields(deck, deck_where, deck_allowed);

        std::unordered_set<std::string> card_allowed = format.card_carried;
        card_allowed.insert("d");
        card_allowed.insert("l");
        card_allowed.insert("el");

        const JsonValue& sp = deck.req("sp");
        if (!sp.is_array()) {
            throw std::invalid_argument(deck_where + ".sp must be an array");
        }
        for (size_t i = 0; i < sp.arr_val.size(); ++i) {
            const JsonValue& ce = sp.arr_val[i];
            std::string ce_where = deck_where + ".sp[" + std::to_string(i) + "]";
            check_only_fields(ce, ce_where, card_allowed);

            int32_t replay_id = ce.req("d").as_i32();
            int32_t table_id = replay_id / REPLAY_IDS_PER_TABLE;
            if (table_id != REPLAY_CARD_TABLE_CHARACTERS_ID
             && table_id != REPLAY_CARD_TABLE_BUILDINGS_ID
             && table_id != REPLAY_CARD_TABLE_OTHER_ID) {
                throw UnsupportedScenarioError(
                    "a deck card of table " + std::to_string(table_id),
                    ce_where + ".d=" + std::to_string(replay_id));
            }
            int32_t card_id = resolve_card_by_replay_id(tables, replay_id);
            if (card_id == INVALID_ROW_INDEX) {
                throw std::invalid_argument(
                    ce_where + ".d=" + std::to_string(replay_id) + " names no card row");
            }
            const CardRow& card = tables.cards[static_cast<size_t>(card_id)];
            const RarityRow& rarity = tables.rarities[static_cast<size_t>(card.rarity_id)];

            int32_t raw_l = ce.has("l") ? ce.req("l").as_i32() : 0;
            int32_t effective_idx = plan.friendly_level > 0 ? rarity.tournament_level_index : raw_l;
            int32_t level = effective_idx + rarity.relative_level + 1;

            int32_t slot_flags = 0;
            if (const JsonValue* el = ce.get("el")) {
                if (!el->is_int() || (el->as_i32() & ~MODELLED_SLOT_FLAGS) != 0) {
                    throw UnsupportedScenarioError(
                        "unsupported slot flags in el", ce_where + ".el=" + el->to_compact_json());
                }
                slot_flags = el->as_i32();
            }

            DeckCardEntry entry{};
            entry.replay_data_id = replay_id;
            entry.card_id = card_id;
            entry.card_name = std::string(tables.str(card.name));
            entry.raw_level_index = raw_l;
            entry.level = level;
            entry.raised_level = level;
            entry.slot_flags = slot_flags;
            plan.decks[side].push_back(std::move(entry));
        }

        // Tower selection (`sc`)
        const JsonValue& sc = deck.req("sc");
        std::string sc_where = deck_where + ".sc";
        if (!sc.is_array() || sc.arr_val.size() != 1) {
            throw UnsupportedScenarioError("a deck without exactly 1 tower selection", sc_where);
        }
        const JsonValue& sel = sc.arr_val[0];
        int32_t sc_id = sel.req("d").as_i32();
        if (sc_id / REPLAY_IDS_PER_TABLE != REPLAY_SUPPORT_CARD_TABLE_ID) {
            throw UnsupportedScenarioError(
                "a tower selection of table " + std::to_string(sc_id / REPLAY_IDS_PER_TABLE),
                sc_where + "[0].d=" + std::to_string(sc_id));
        }
        int32_t sup_idx = resolve_support_card_by_replay_id(tables, sc_id);
        if (sup_idx == INVALID_ROW_INDEX) {
            throw std::invalid_argument(
                sc_where + "[0].d=" + std::to_string(sc_id) + " names no support card");
        }
        const SupportCardRow& sup = tables.support_cards[static_cast<size_t>(sup_idx)];
        std::string sup_name(tables.str(sup.name));
        if (kBuiltTowerSelections.find(sup_name) == kBuiltTowerSelections.end()) {
            throw UnsupportedScenarioError(
                "the tower selection " + sup_name, sc_where + "[0].d=" + std::to_string(sc_id));
        }
        for (const auto& kv : format.selection_pins) {
            check_pin(sel, kv.first, kv.second, sc_where + "[0]." + kv.first);
        }
        std::unordered_set<std::string> sel_allowed = format.selection_carried;
        for (const auto& kv : format.selection_pins) sel_allowed.insert(kv.first);
        sel_allowed.insert("d");
        sel_allowed.insert("l");
        check_only_fields(sel, sc_where + "[0]", sel_allowed);

        if (sup.support_rarity_id < 0
         || static_cast<size_t>(sup.support_rarity_id) >= tables.support_rarities.size()) {
            throw std::runtime_error("support card missing support_rarity");
        }
        const RarityRow& sup_rarity =
            tables.support_rarities[static_cast<size_t>(sup.support_rarity_id)];
        int32_t sc_l = sel.req("l").as_i32();
        if (sc_l < -sup_rarity.relative_level || sc_l >= sup_rarity.level_count) {
            throw UnsupportedScenarioError(
                "a tower level index outside rarity range",
                sc_where + "[0].l=" + std::to_string(sc_l));
        }

        int32_t king_lvl = has_king_levels
            ? king_levels[side]
            : (shape == ScenarioShape::GENERATED ? REPLAY_GENERATED_KING_LEVEL : REPLAY_V14_KING_LEVEL);
        int32_t tower_lvl = sc_l + sup_rarity.relative_level + 1;
        if (plan.friendly_level > 0) {
            king_lvl = plan.friendly_level;
            tower_lvl = plan.friendly_level;
        }

        TowerSetup ts{};
        ts.support_card_name = sup_name;
        ts.support_card_id = sup_idx;
        ts.spawn_group_id = sup.spawn_group_id;
        if (sup.spawn_group_id >= 0
         && static_cast<size_t>(sup.spawn_group_id) < tables.spawn_groups.size()) {
            ts.spawn_group_name =
                std::string(tables.str(tables.spawn_groups[static_cast<size_t>(sup.spawn_group_id)].name));
        }
        ts.raw_level_index = sc_l;
        ts.king_level = king_lvl;
        ts.tower_level = tower_lvl;
        plan.towers[side] = ts;

        // Avatar
        std::string av_key = "avatar" + std::to_string(side);
        std::string av_where = "battle." + av_key;
        const JsonValue& av = battle.req(av_key);
        for (const auto& kv : format.avatar_pins) {
            check_pin(av, kv.first, kv.second, av_where + "." + kv.first);
        }
        int32_t av_arena_rid = av.req("arena").as_i32();
        int32_t av_arena_idx = resolve_arena_by_replay_id(tables, av_arena_rid);
        if (av_arena_idx == INVALID_ROW_INDEX) {
            throw UnsupportedScenarioError(
                "a player's arena that is no row of the arenas table",
                av_where + ".arena=" + std::to_string(av_arena_rid));
        }
        plan.arena_id[side] = av_arena_idx;
        plan.arena_name[side] =
            std::string(tables.str(tables.arenas[static_cast<size_t>(av_arena_idx)].name));

        std::unordered_set<std::string> av_allowed = format.avatar_carried;
        for (const char* k : {"accountID.hi", "accountID.lo", "expLevel", "name", "arena", "npc"}) {
            av_allowed.insert(k);
        }
        check_only_fields(av, av_where, av_allowed);

        plan.account_hi[side] = (format.account_high_optional && !av.has("accountID.hi"))
            ? 0
            : av.req("accountID.hi").as_i32();
        plan.account_lo[side] = av.req("accountID.lo").as_i32();
        plan.exp_level[side] = av.has("expLevel") ? av.req("expLevel").as_i32() : 1;
    }

    // 9. Card level minimum
    if (plan.friendly_level > 0) {
        check_pin(battle, "cardlvlmin", "0", "cardlvlmin");
        plan.card_level_minimum = 0;
    } else if (format.ladder_events) {
        const JsonValue& clm = battle.req("cardlvlmin");
        if (!clm.is_int() || clm.as_i32() < 0) {
            throw UnsupportedScenarioError(
                "a card level minimum that is not a level", "cardlvlmin=" + clm.to_compact_json());
        }
        int32_t min_val = clm.as_i32();
        for (const RarityRow& r : tables.rarities) {
            int32_t top = r.level_count + r.relative_level;
            if (min_val > top) {
                throw UnsupportedScenarioError(
                    "cardlvlmin above rarity top level", "cardlvlmin=" + std::to_string(min_val));
            }
        }
        for (const RarityRow& r : tables.support_rarities) {
            int32_t top = r.level_count + r.relative_level;
            if (min_val > top) {
                throw UnsupportedScenarioError(
                    "cardlvlmin above support rarity top level", "cardlvlmin=" + std::to_string(min_val));
            }
        }
        plan.card_level_minimum = min_val;
    }
    if (plan.card_level_minimum >= 1) {
        for (int32_t side = 0; side < 2; ++side) {
            if (plan.towers[side].raw_level_index < 0) {
                throw UnsupportedScenarioError(
                    "a negative tower level index under a card level minimum",
                    "battle.deck" + std::to_string(side) + ".sc[0].l="
                        + std::to_string(plan.towers[side].raw_level_index));
            }
        }
    }

    // Apply card level minimum to raised levels & raised towers
    for (int32_t side = 0; side < 2; ++side) {
        for (DeckCardEntry& de : plan.decks[side]) {
            de.raised_level = plan.raise_level(de.level);
        }
        plan.raised_towers[side] = plan.towers[side];
        plan.raised_towers[side].tower_level = plan.raise_level(plan.towers[side].tower_level);
    }

    if (plan.account_hi[0] == plan.account_hi[1] && plan.account_lo[0] == plan.account_lo[1]) {
        throw UnsupportedScenarioError(
            "two sides of one account, whose commands name no side", "battle.avatarN.accountID");
    }

    // 10. Optional Client 17 input_summary validation
    if (format.input_summary) {
        if (const JsonValue* isum = scenario.get("input_summary")) {
            if (!isum->is_array()) {
                throw UnsupportedScenarioError("input_summary is not an array", "input_summary");
            }
            bool named[2] = {false, false};
            for (size_t i = 0; i < isum->arr_val.size(); ++i) {
                const JsonValue& e = isum->arr_val[i];
                std::string where = "input_summary[" + std::to_string(i) + "]";
                if (!e.is_object() || !e.has("idHi") || !e.has("idLo")) {
                    throw UnsupportedScenarioError("input_summary entry missing account", where);
                }
                check_only_fields(e, where, {"idHi", "idLo", "had_any_drags"});
                if (const JsonValue* hd = e.get("had_any_drags")) {
                    if (!hd->is_bool()) {
                        throw UnsupportedScenarioError(
                            "input_summary had_any_drags is not boolean", where + ".had_any_drags");
                    }
                }
                int32_t side = find_side_for_account(e, where, plan.account_hi, plan.account_lo);
                if (named[side]) {
                    throw UnsupportedScenarioError("two input_summary entries for one side", where);
                }
                named[side] = true;
            }
        }
    }

    // 11. Commands (`cmd`)
    const JsonValue& cmds = scenario.req("cmd");
    if (!cmds.is_array()) {
        throw std::invalid_argument("cmd must be a JSON array");
    }
    bool is_c17_data = is_client_17_456_data(tables.version());
    for (size_t i = 0; i < cmds.arr_val.size(); ++i) {
        const JsonValue& cnode = cmds.arr_val[i];
        std::string field = "cmd[" + std::to_string(i) + "]";
        int32_t ct = cnode.req("ct").as_i32();
        if (!cmd_types.valid) {
            throw UnsupportedScenarioError(
                "command types not established for data version " + std::string(tables.version()),
                field + ".ct");
        }
        const JsonValue& body = cnode.req("c");
        check_only_fields(cnode, field, {"ct", "c"});

        int32_t given = body.req("t").as_i32();
        int32_t run = body.req("t2").as_i32();
        if (given < 1) {
            throw UnsupportedScenarioError(
                "a command given before tick 1", field + ".c.t=" + std::to_string(given));
        }
        if (run - given != COMMAND_DELAY_TICKS) {
            throw UnsupportedScenarioError(
                "a command run with non-standard delay",
                field + ".c.t=" + std::to_string(given) + ", t2=" + std::to_string(run));
        }
        int32_t side = find_side_for_account(body, field, plan.account_hi, plan.account_lo);

        ReplayCommand cmd{};
        cmd.index = static_cast<int32_t>(i);
        cmd.command_type = ct;
        cmd.given_tick = given;
        cmd.run_tick = run;
        cmd.side = side;

        if (ct == cmd_types.play) {
            cmd.kind = ReplayCommand::Kind::PLAY;
            if (is_c17_data) {
                check_only_fields(
                    body, field + ".c", {"t", "t2", "idHi", "idLo", "px", "py", "sid", "sel", "drag"});
                if (const JsonValue* dr = body.get("drag")) {
                    if (!dr->is_bool()) {
                        throw std::invalid_argument(field + ".c.drag must be a boolean");
                    }
                    cmd.has_drag = true;
                    cmd.drag = dr->as_bool();
                }
            } else {
                check_only_fields(
                    body, field + ".c", {"t", "t2", "idHi", "idLo", "px", "py", "sid", "sel"});
            }
            check_pin(body, "sid", "-1", field + ".c.sid");
            const JsonValue& sel = body.req("sel");
            check_only_fields(sel, field + ".c.sel", {"os", "fs", "pd"});

            int32_t os_rid = sel.req("os").as_i32();
            int32_t os_table = os_rid / REPLAY_IDS_PER_TABLE;
            if (os_table != REPLAY_CARD_TABLE_CHARACTERS_ID
             && os_table != REPLAY_CARD_TABLE_BUILDINGS_ID
             && os_table != REPLAY_CARD_TABLE_OTHER_ID) {
                throw UnsupportedScenarioError(
                    "a played card of non-card table " + std::to_string(os_table),
                    field + ".c.sel.os=" + std::to_string(os_rid));
            }
            int32_t card_id = resolve_card_by_replay_id(tables, os_rid);
            if (card_id == INVALID_ROW_INDEX) {
                throw std::invalid_argument(
                    field + ".c.sel.os=" + std::to_string(os_rid) + " names no card");
            }
            const CardRow& card = tables.cards[static_cast<size_t>(card_id)];
            std::string card_name(tables.str(card.name));

            int32_t deck_index = -1;
            for (size_t di = 0; di < plan.decks[side].size(); ++di) {
                if (plan.decks[side][di].card_id == card_id) {
                    deck_index = static_cast<int32_t>(di);
                    break;
                }
            }
            if (deck_index < 0) {
                throw std::invalid_argument(
                    field + " plays " + card_name + ", which is not in side " + std::to_string(side) + "'s deck");
            }

            const DeckCardEntry& de = plan.decks[side][static_cast<size_t>(deck_index)];
            int32_t packed = sel.req("pd").as_i32();
            PackedPlayItem pi = PackedPlayItem::unpack(packed);

            cmd.card_replay_id = os_rid;
            cmd.card_id = card_id;
            cmd.card_name = card_name;
            cmd.deck_index = deck_index;
            cmd.x = body.req("px").as_i32();
            cmd.y = body.req("py").as_i32();
            cmd.item = pi;

            bool is_mirror = (card.is_mirror != 0);
            bool is_variant = (card.is_spell_variant != 0);
            if (de.raised_level != de.level && (is_mirror || is_variant)) {
                throw UnsupportedScenarioError(
                    "a Mirror or variant card raised by cardlvlmin",
                    field + ".c.sel.pd=" + std::to_string(packed));
            }

            if (is_mirror) {
                if (de.slot_flags == MODELLED_SLOT_FLAGS) {
                    throw UnsupportedScenarioError(
                        "a Mirror in both evolution and hero slot",
                        "battle.deck" + std::to_string(side) + ".sp[" + std::to_string(deck_index) + "].el");
                }
                const JsonValue* fs = sel.get("fs");
                if (!fs) {
                    throw UnsupportedScenarioError(
                        "a Mirror play whose item names no repeated card", field + ".c.sel");
                }
                int32_t rep_rid = fs->as_i32();
                int32_t rep_cid = resolve_card_by_replay_id(tables, rep_rid);
                if (rep_cid == INVALID_ROW_INDEX) {
                    throw std::invalid_argument(
                        field + ".c.sel.fs=" + std::to_string(rep_rid) + " names no card");
                }
                bool evo_slot = (de.slot_flags & SLOT_FLAG_EVOLUTION) != 0;
                int32_t hero_field = (de.slot_flags & SLOT_FLAG_HERO) != 0 ? EVO_FIELD_HERO : 0;
                bool field_ok = evo_slot
                    ? ((pi.evo_field == 0 || pi.evo_field == EVO_FIELD_EVOLVED) && pi.count >= 1)
                    : (pi.evo_field == hero_field && pi.count == 0);
                if (!field_ok || pi.option != 0 || (pi.cosmetic != 0 && !format.cosmetic_carried)
                 || pi.slot_flags != de.slot_flags || pi.deck_index_plus_one != deck_index + 1) {
                    throw UnsupportedScenarioError(
                        "a Mirror play whose packed item is invalid",
                        field + ".c.sel.pd=" + std::to_string(packed) + " (" + describe_packed_item(packed) + ")");
                }
                cmd.level = de.level;
                cmd.is_mirror = true;
                cmd.repeats_replay_id = rep_rid;
                cmd.repeats_card_id = rep_cid;
                cmd.repeats_card_name = std::string(tables.str(tables.cards[static_cast<size_t>(rep_cid)].name));
            } else {
                if (sel.has("fs")) {
                    throw UnsupportedScenarioError(
                        "a repeated card on a non-Mirror play", field + ".c.sel.fs");
                }
                if (is_variant) {
                    if (de.slot_flags != 0) {
                        throw UnsupportedScenarioError(
                            "a variant card in an evolution or hero slot",
                            "battle.deck" + std::to_string(side) + ".sp[" + std::to_string(deck_index) + "].el");
                    }
                    int32_t opt_count = card.variant_options.count;
                    if (pi.option < 1 || pi.option > opt_count) {
                        throw UnsupportedScenarioError(
                            "a variant play whose option field names none of its options",
                            field + ".c.sel.pd=" + std::to_string(packed));
                    }
                    const SpellVariantOption& opt = tables.variant_options[
                        static_cast<size_t>(card.variant_options.offset + pi.option - 1)];
                    if (pi.evo_field != 0 || pi.count != 0 || pi.level_field != de.level - 1
                     || (pi.cosmetic != 0 && !format.cosmetic_carried)
                     || pi.slot_flags != 0 || pi.deck_index_plus_one != deck_index + 1
                     || pi.cost != opt.cost) {
                        throw UnsupportedScenarioError(
                            "a variant play whose packed item is invalid",
                            field + ".c.sel.pd=" + std::to_string(packed) + " (" + describe_packed_item(packed) + ")");
                    }
                    cmd.level = de.level;
                    cmd.is_variant = true;
                    cmd.variant_option_index = pi.option - 1;
                    cmd.variant_spell_card_id = opt.spell_card_id;
                    if (opt.spell_card_id >= 0
                     && static_cast<size_t>(opt.spell_card_id) < tables.cards.size()) {
                        cmd.variant_spell_name =
                            std::string(tables.str(tables.cards[static_cast<size_t>(opt.spell_card_id)].name));
                    }
                    cmd.variant_cost = opt.cost;
                } else {
                    int32_t form_field = (de.slot_flags & SLOT_FLAG_HERO) != 0 ? EVO_FIELD_HERO : 0;
                    bool evo_slot = (de.slot_flags & SLOT_FLAG_EVOLUTION) != 0;
                    bool field_ok = evo_slot
                        ? ((pi.evo_field == form_field || pi.evo_field == EVO_FIELD_EVOLVED) && pi.count >= 1)
                        : (pi.evo_field == form_field && pi.count == 0);
                    int32_t play_level = pi.level_field + 1;
                    if ((play_level != de.level && play_level != de.raised_level)
                     || pi.deck_index_plus_one != deck_index + 1
                     || pi.slot_flags != de.slot_flags
                     || pi.option != 0
                     || (pi.cosmetic != 0 && !format.cosmetic_carried)
                     || !field_ok
                     || (pi.evo_field == 0 && pi.cost != card.mana_cost)) {
                        throw UnsupportedScenarioError(
                            "a play whose packed item is not one its deck card can carry",
                            field + ".c.sel.pd=" + std::to_string(packed) + " (" + describe_packed_item(packed)
                                + ") for " + card_name);
                    }
                    cmd.level = play_level;
                }
            }
            plan.play_indices.push_back(static_cast<int32_t>(plan.commands.size()));
            plan.commands.push_back(std::move(cmd));
        } else if (ct == cmd_types.ability) {
            cmd.kind = ReplayCommand::Kind::ABILITY;
            check_only_fields(body, field + ".c", {"t", "t2", "idHi", "idLo", "cgid"});
            cmd.object_id = body.req("cgid").as_i32();
            plan.ability_indices.push_back(static_cast<int32_t>(plan.commands.size()));
            plan.commands.push_back(std::move(cmd));
        } else {
            throw UnsupportedScenarioError(
                "the command type " + std::to_string(ct), field + ".ct");
        }
    }

    return plan;
}

OfficialScenarioPlan load_official_scenario(
    const std::string& path,
    const GameTables& tables,
    ScenarioShape shape) {
    return parse_official_scenario(read_file_bytes(path), tables, shape);
}

// ============================================================================
// Play Item Verification (ports ReplayScenario.checkItem / checkMirrorItem / checkVariantItem)
// ============================================================================
void check_play_item(const ReplayCommand& cmd, int32_t slot_flags, const EvolutionItem& built) {
    int32_t count = (slot_flags & SLOT_FLAG_EVOLUTION) != 0 ? (built.count + 1) : 0;
    uint32_t raw_u = static_cast<uint32_t>(cmd.item.raw);
    uint32_t mask = ITEM_FIELD_MASK | (ITEM_COUNT_MASK << ITEM_COUNT_SHIFT) | (0xFFFFFFFFu << ITEM_COST_SHIFT);
    uint32_t from_deck = raw_u & ~mask;
    uint32_t expected_u = from_deck
        | (static_cast<uint32_t>(built.field) & ITEM_FIELD_MASK)
        | ((static_cast<uint32_t>(count) & ITEM_COUNT_MASK) << ITEM_COUNT_SHIFT)
        | (static_cast<uint32_t>(built.cost) << ITEM_COST_SHIFT);
    int32_t expected = static_cast<int32_t>(expected_u);
    if (expected != cmd.item.raw) {
        throw UnsupportedScenarioError(
            "a play whose packed item is not the item the simulator builds as it runs",
            "cmd[" + std::to_string(cmd.index) + "].c.sel.pd=" + std::to_string(cmd.item.raw)
                + " (" + describe_packed_item(cmd.item.raw) + ") vs expected "
                + std::to_string(expected) + " (" + describe_packed_item(expected) + ")");
    }
}

void check_mirror_item(
    const ReplayCommand& cmd, const MirrorItem& built, const GameTables& tables) {
    if (!built.has_repeats || built.repeats.card_id < 0
     || static_cast<size_t>(built.repeats.card_id) >= tables.cards.size()) {
        throw UnsupportedScenarioError(
            "a Mirror play whose simulator has nothing to repeat",
            "cmd[" + std::to_string(cmd.index) + "].c.sel.fs=" + std::to_string(cmd.repeats_replay_id));
    }
    std::string_view rep_name = tables.str(tables.cards[static_cast<size_t>(built.repeats.card_id)].name);
    if (cmd.repeats_card_name != rep_name) {
        throw UnsupportedScenarioError(
            "a Mirror play whose repeated card differs from simulator's",
            "cmd[" + std::to_string(cmd.index) + "].c.sel.fs=" + cmd.repeats_card_name
                + " vs " + std::string(rep_name));
    }
    int32_t slot_flags = cmd.item.slot_flags;
    int32_t count = (slot_flags & SLOT_FLAG_EVOLUTION) != 0 ? (built.count + 1) : 0;
    uint32_t raw_u = static_cast<uint32_t>(cmd.item.raw);
    uint32_t mask = ITEM_FIELD_MASK
        | (ITEM_COUNT_MASK << ITEM_COUNT_SHIFT)
        | (ITEM_LEVEL_MASK << ITEM_LEVEL_SHIFT)
        | (ITEM_INDEX_MASK << ITEM_INDEX_SHIFT)
        | (0xFFFFFFFFu << ITEM_COST_SHIFT);
    uint32_t expected_u = (raw_u & ~mask)
        | (static_cast<uint32_t>(built.field) & ITEM_FIELD_MASK)
        | ((static_cast<uint32_t>(count) & ITEM_COUNT_MASK) << ITEM_COUNT_SHIFT)
        | ((static_cast<uint32_t>(built.level_field) & ITEM_LEVEL_MASK) << ITEM_LEVEL_SHIFT)
        | ((static_cast<uint32_t>(built.index + 1) & ITEM_INDEX_MASK) << ITEM_INDEX_SHIFT)
        | (static_cast<uint32_t>(built.cost) << ITEM_COST_SHIFT);
    int32_t expected = static_cast<int32_t>(expected_u);
    if (expected != cmd.item.raw) {
        throw UnsupportedScenarioError(
            "a Mirror play whose packed item differs from simulator's",
            "cmd[" + std::to_string(cmd.index) + "].c.sel.pd=" + std::to_string(cmd.item.raw));
    }
}

void check_variant_item(const ReplayCommand& cmd, const VariantItem& built) {
    if (!built.valid) {
        throw UnsupportedScenarioError(
            "a variant play the simulator ran without building its item",
            "cmd[" + std::to_string(cmd.index) + "].c.sel.pd=" + std::to_string(cmd.item.raw));
    }
    uint32_t raw_u = static_cast<uint32_t>(cmd.item.raw);
    uint32_t mask = (ITEM_OPTION_MASK << ITEM_OPTION_SHIFT)
        | (ITEM_INDEX_MASK << ITEM_INDEX_SHIFT)
        | (0xFFFFFFFFu << ITEM_COST_SHIFT);
    uint32_t expected_u = (raw_u & ~mask)
        | ((static_cast<uint32_t>(built.option + 1) & ITEM_OPTION_MASK) << ITEM_OPTION_SHIFT)
        | ((static_cast<uint32_t>(built.index + 1) & ITEM_INDEX_MASK) << ITEM_INDEX_SHIFT)
        | (static_cast<uint32_t>(built.cost) << ITEM_COST_SHIFT);
    int32_t expected = static_cast<int32_t>(expected_u);
    if (expected != cmd.item.raw) {
        throw UnsupportedScenarioError(
            "a variant play whose packed item differs from simulator's",
            "cmd[" + std::to_string(cmd.index) + "].c.sel.pd=" + std::to_string(cmd.item.raw));
    }
}

bool play_depends_on_battle(const ReplayCommand& cmd, int32_t slot_flags) noexcept {
    return cmd.is_mirror
        || cmd.is_variant
        || (slot_flags & SLOT_FLAG_EVOLUTION) != 0
        || cmd.item.evo_field != 0;
}

// ============================================================================
// Wave-1 Simulator Bridge & Tick-0 Official Parity Builder
// ============================================================================
RarityTable build_rarity_table(const GameTables& tables, int32_t rarity_id) {
    if (rarity_id < 0 || static_cast<size_t>(rarity_id) >= tables.rarities.size()) {
        throw std::out_of_range("invalid rarity_id: " + std::to_string(rarity_id));
    }
    const RarityRow& row = tables.rarities[static_cast<size_t>(rarity_id)];
    RarityTable rt{};
    rt.name = tables.str(row.name).data();
    rt.relative_level = row.relative_level;
    rt.level_count = row.level_count;
    int32_t n = std::min(row.power_level_multiplier.count, RarityTable::MAX_MULTIPLIERS);
    rt.multiplier_count = n;
    const int32_t* ptr = tables.ints_ptr(row.power_level_multiplier);
    for (int32_t i = 0; i < n; ++i) {
        rt.power_level_multiplier[i] = ptr[i];
    }
    return rt;
}

MatchCard build_match_card(const GameTables& tables, int32_t card_id) {
    if (card_id < 0 || static_cast<size_t>(card_id) >= tables.cards.size()) {
        throw std::out_of_range("invalid card_id: " + std::to_string(card_id));
    }
    const CardRow& row = tables.cards[static_cast<size_t>(card_id)];
    MatchCard mc{};
    mc.card_id = card_id;
    mc.cost = row.mana_cost;
    mc.force_to_starting_hand = (row.force_to_starting_hand != 0);
    mc.omit_from_starting_hand = (row.omit_from_starting_hand != 0);
    mc.elixir_production_stop_time_ms = row.elixir_production_stop_time_ms;
    mc.mirror = (row.is_mirror != 0);
    mc.mirror_uses_root_spell = (row.mirror_uses_root_spell != 0);
    mc.dark_elixir_cost = row.dark_elixir_cost;
    mc.form = row.form;
    switch (row.table_kind) {
        case CARD_TABLE_CHARACTERS: mc.kind = MatchCardKind::TROOP; break;
        case CARD_TABLE_BUILDINGS:  mc.kind = MatchCardKind::BUILDING; break;
        case CARD_TABLE_OTHER:      mc.kind = MatchCardKind::SPELL; break;
        default:                    mc.kind = MatchCardKind::OTHER; break;
    }
    if (row.is_spell_variant != 0 && row.variant_options.count > 0) {
        mc.variant.valid = true;
        mc.variant.use_projected_time_summon = (row.use_projected_time_summon != 0);
        int32_t oc = std::min(row.variant_options.count, MAX_VARIANT_OPTIONS);
        mc.variant.option_count = oc;
        for (int32_t i = 0; i < oc; ++i) {
            const SpellVariantOption& src =
                tables.variant_options[static_cast<size_t>(row.variant_options.offset + i)];
            mc.variant.options[i] = SpellVariant::Option{
                src.spell_card_id,
                src.trigger,
                src.precast_pending_time_ms,
                src.cost,
                src.elixir_production_stop_time_ms,
            };
        }
    }
    const int32_t* evo_ids = tables.ids_ptr(row.evolved_spell_card_ids);
    int32_t ec = std::min(row.evolved_spell_card_ids.count, MAX_EVOLVED_FORMS);
    mc.evolved_form_count = 0;
    for (int32_t i = 0; i < ec; ++i) {
        int32_t eid = evo_ids[i];
        if (eid < 0 || static_cast<size_t>(eid) >= tables.cards.size()) continue;
        const CardRow& er = tables.cards[static_cast<size_t>(eid)];
        mc.evolved_forms[mc.evolved_form_count++] = MatchCardRef{
            eid,
            er.mana_cost,
            er.elixir_production_stop_time_ms,
            er.dark_elixir_cost,
            er.form,
            er.mirror_uses_root_spell != 0,
            true,
        };
    }
    mc.valid = true;
    return mc;
}

BattleTimeline build_battle_timeline(const GameTables& tables, int32_t timeline_id) {
    if (timeline_id < 0 || static_cast<size_t>(timeline_id) >= tables.timelines.size()) {
        throw std::out_of_range("invalid timeline_id: " + std::to_string(timeline_id));
    }
    const BattleTimelineRow& row = tables.timelines[static_cast<size_t>(timeline_id)];
    BattleTimeline bt{};
    bt.starting_elixir = row.starting_elixir;

    bt.section_count = std::min(row.section_lengths.count, MAX_TIMELINE_SECTIONS);
    const int32_t* s_len = tables.ints_ptr(row.section_lengths);
    const int32_t* s_typ = tables.ints_ptr(row.section_types);
    for (int32_t i = 0; i < bt.section_count; ++i) {
        bt.section_lengths[i] = s_len[i];
        bt.section_types[i] = i < row.section_types.count ? s_typ[i] : TIMELINE_SECTION_NORMAL;
    }
    bt.section_flags_count = std::min(row.section_flags.count, MAX_TIMELINE_SECTIONS);
    const int32_t* s_flg = tables.ints_ptr(row.section_flags);
    for (int32_t i = 0; i < bt.section_flags_count; ++i) {
        bt.section_flags[i] = s_flg[i];
    }

    bt.rate_count = std::min(row.rate_lengths.count, MAX_TIMELINE_RATES);
    const int32_t* r_len = tables.ints_ptr(row.rate_lengths);
    const int32_t* r_bar = tables.ints_ptr(row.full_bar_ms);
    const int32_t* r_vis = tables.ints_ptr(row.rate_visible);
    const int32_t* r_not = tables.ints_ptr(row.rate_notify);
    for (int32_t i = 0; i < bt.rate_count; ++i) {
        bt.rate_lengths[i] = r_len[i];
        bt.full_bar_ms[i] = i < row.full_bar_ms.count ? r_bar[i] : 0;
        bt.rate_visible[i] = i < row.rate_visible.count ? r_vis[i] : 0;
        bt.rate_notify[i] = (i < row.rate_notify.count && r_not[i] != 0) ? 1 : 0;
    }

    bt.cooldown_count = std::min(row.cooldown_lengths.count, MAX_TIMELINE_COOLDOWNS);
    const int32_t* c_len = tables.ints_ptr(row.cooldown_lengths);
    const int32_t* c_ms = tables.ints_ptr(row.cooldown_ms);
    for (int32_t i = 0; i < bt.cooldown_count; ++i) {
        bt.cooldown_lengths[i] = c_len[i];
        bt.cooldown_ms[i] = i < row.cooldown_ms.count ? c_ms[i] : 0;
    }

    bt.event_count = std::min(row.event_times.count, MAX_TIMELINE_EVENTS);
    const int32_t* ev_t = tables.ints_ptr(row.event_times);
    for (int32_t i = 0; i < bt.event_count; ++i) {
        bt.event_times[i] = ev_t[i];
    }
    return bt;
}

LadderMatchConfig build_ladder_match_config(
    const GameTables& tables, const OfficialScenarioPlan& plan) {
    int32_t gm_id = tables.find_game_mode_by_name("Ladder");
    if (gm_id == INVALID_ROW_INDEX) {
        gm_id = plan.game_mode_id;
    }
    const GameModeRow& gm = tables.game_modes[static_cast<size_t>(gm_id)];

    LadderMatchConfig cfg{};
    cfg.timeline = build_battle_timeline(tables, gm.battle_timeline_id);
    cfg.max_mana = tables.global_config.max_mana;
    cfg.mirror_level_offset = tables.global_config.mirror_level_offset;
    cfg.mirror_evo_level_offset = tables.global_config.mirror_evo_level_offset;
    cfg.start_cooldown_ticks = gm.battle_start_cooldown_ms / TICK_MS;
    cfg.end_delay_ms = tables.global_config.end_screen_delay_ms > 0
        ? tables.global_config.end_screen_delay_ms
        : 4000;
    cfg.arena_length = ARENA_H;
    return cfg;
}

OfficialObservation build_tick0_official_observation(
    const GameTables& tables,
    const OfficialScenarioPlan& plan,
    SmokeSchema schema,
    LadderMatch* out_match,
    BattleRandom* out_rng) {
    // 1. Seed BattleRandom and advance player data draws (exact ReplayBattle.build order)
    BattleRandom rng(plan.seed);
    for (int32_t choices : plan.player_data_choices) {
        if (choices >= 1) {
            (void)rng.next(choices);
        }
    }

    // 2. Build MatchCards and init LadderMatch (runs DeckShuffle + Hand.deal)
    MatchCard deck_cards[2][MAX_DECK_SIZE] = {};
    int32_t slot_flags[2][MAX_DECK_SIZE] = {};
    int32_t deck_sizes[2] = {0, 0};
    for (int32_t side = 0; side < 2; ++side) {
        deck_sizes[side] = static_cast<int32_t>(
            std::min(plan.decks[side].size(), static_cast<size_t>(MAX_DECK_SIZE)));
        for (int32_t i = 0; i < deck_sizes[side]; ++i) {
            deck_cards[side][i] = build_match_card(tables, plan.decks[side][static_cast<size_t>(i)].card_id);
            slot_flags[side][i] = plan.decks[side][static_cast<size_t>(i)].slot_flags;
        }
    }

    LadderMatchConfig cfg = build_ladder_match_config(tables, plan);
    LadderMatch match{};
    bool ok = match.init(
        cfg,
        deck_cards[0], deck_sizes[0], slot_flags[0], plan.account_lo[0],
        deck_cards[1], deck_sizes[1], slot_flags[1], plan.account_lo[1],
        rng,
        plan.excluded_evolutions[0].empty() ? nullptr : plan.excluded_evolutions[0].data(),
        static_cast<int32_t>(plan.excluded_evolutions[0].size()),
        plan.excluded_evolutions[1].empty() ? nullptr : plan.excluded_evolutions[1].data(),
        static_cast<int32_t>(plan.excluded_evolutions[1].size()));
    if (!ok) {
        throw std::runtime_error("LadderMatch::init rejected deck/slot configuration");
    }

    if (out_match != nullptr) *out_match = match;
    if (out_rng != nullptr) *out_rng = rng;

    // 3. Build tick-0 OfficialObservation (exact SmokeObserver.observe + Standard1v1Battle tower setup)
    OfficialObservation obs{};
    obs.schema = schema;
    obs.tick = 0;
    obs.rng = static_cast<uint32_t>(rng.state);
    obs.avatar_count = 2;
    obs.ended = match.ended;
    obs.winner = match.winner;
    obs.end_timer = match.end_timer_ms;
    obs.stopped = false;

    // Towers placed side 0 then side 1 from raised_towers[side].spawn_group_id
    constexpr int32_t TILE_MAP_CELL_UNITS = 500;
    constexpr int32_t TILE_MAP_HEIGHT_CELLS = ARENA_H / TILE_MAP_CELL_UNITS; // 64
    ScalingGlobals scaling_globals = ScalingGlobals::standard();
    int32_t next_char_id = REPLAY_ENTITY_KIND_CHARACTER * REPLAY_ENTITY_IDS_PER_KIND; // 5000000

    for (int32_t side = 0; side < 2; ++side) {
        const TowerSetup& ts = plan.raised_towers[side];
        if (ts.spawn_group_id < 0
         || static_cast<size_t>(ts.spawn_group_id) >= tables.spawn_groups.size()) {
            throw std::runtime_error("invalid tower spawn_group_id for side " + std::to_string(side));
        }
        const SpawnGroupRow& sg = tables.spawn_groups[static_cast<size_t>(ts.spawn_group_id)];
        for (int32_t i = 0; i < sg.objects.count; ++i) {
            const SpawnGroupObject& sgo =
                tables.spawn_group_objects[static_cast<size_t>(sg.objects.offset + i)];
            const UnitRow& unit = tables.units[static_cast<size_t>(sgo.unit_id)];
            int32_t x = sgo.x * TILE_MAP_CELL_UNITS;
            int32_t row_cell = (side == 1) ? (TILE_MAP_HEIGHT_CELLS - sgo.y) : sgo.y;
            int32_t y = row_cell * TILE_MAP_CELL_UNITS;
            int32_t level = unit.king ? ts.king_level : ts.tower_level;

            RarityTable rt = build_rarity_table(tables, unit.rarity_id);
            int32_t packed = unit.king
                ? PackedLevel::king(level, rt)
                : PackedLevel::from_level(level, rt);
            int32_t max_hp = LevelScaling::hitpoints(
                scaling_globals,
                unit.hitpoints,
                packed,
                &rt,
                unit.king != 0,
                unit.summoner_tower != 0);
            int32_t shield = 0;
            if (max_hp > 0 && unit.shield_hitpoints > 0) {
                shield = LevelScaling::scale(
                    scaling_globals,
                    unit.shield_hitpoints,
                    packed,
                    ScalingMode::CARD_HITPOINTS,
                    &rt);
            }

            OfficialEntityObservation ent{};
            ent.id = next_char_id++;
            ent.side = side;
            ent.x = x;
            ent.y = y;
            ent.is_character = true;
            ent.row = std::string(tables.str(unit.name));
            ent.state = entity_state::STANDING;
            ent.has_hitpoints = (max_hp > 0);
            ent.hp = max_hp;
            ent.max_hp = max_hp;
            ent.shield = shield;
            obs.entities.push_back(std::move(ent));
        }
    }

    // Sides 0 and 1
    for (int32_t side = 0; side < 2; ++side) {
        const MatchSide& ms = match.sides[side];
        OfficialSideObservation so{};
        so.side = side;
        so.elixir = ms.elixir;
        so.hand.assign(ms.hand.slots, ms.hand.slots + HAND_SLOTS);
        so.queue.assign(ms.hand.queue, ms.hand.queue + ms.hand.queue_size);
        so.refill_ms = ms.hand.cooldown_ms;
        obs.sides.push_back(std::move(so));
    }

    return obs;
}

} // namespace crsim
