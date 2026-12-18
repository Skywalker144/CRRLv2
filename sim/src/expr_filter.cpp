// Ported from crforge core/src/main/java/org/crforge/core/battle/expression/{BattleFunctions,Builtins,Expression,ExpressionCompiler,ExpressionEnvironment,ExpressionEvaluator,ExpressionException}.java
// and core/src/main/java/org/crforge/core/battle/filter/{FilterSubject,GameObjectFilter,ObjectCensus}.java
// @ c82e2d0f (https://github.com/voonhous/crforge)

#include "crsim/expr_filter.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace crsim {

namespace {

inline char ascii_lower(char c) noexcept {
    if (c >= 'A' && c <= 'Z') {
        return static_cast<char>(c - 'A' + 'a');
    }
    return c;
}

inline bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (ascii_lower(a[i]) != ascii_lower(b[i])) {
            return false;
        }
    }
    return true;
}

// Pure-integer natural logarithm in Q56 fixed-point for 1 <= x <= INT32_MAX.
// Uses exact binary exponent extraction + range reduction to [0.75, 1.5) + atanh series.
__extension__ using i128 = __int128;

constexpr int64_t ONE_Q56        = int64_t{1} << 56;
constexpr int64_t HALF_THREE_Q56 = int64_t{3} << 55;
// round(ln(2) * 2^56)
constexpr int64_t LN2_Q56        = 49946518145322874LL;
// round((1 / ln(10)) * 2^60)
constexpr int64_t INV_LN10_Q60   = 500707447518348173LL;

i128 int_ln_q56(int32_t x) noexcept {
    // Caller guarantees x >= 1
    const uint32_t ux = static_cast<uint32_t>(x);
    int32_t k = 31 - __builtin_clz(ux);
    int64_t m = static_cast<int64_t>(ux) << (56 - k);
    if (m >= HALF_THREE_Q56) {
        m >>= 1;
        ++k;
    }
    // z = (m - 2^56) / (m + 2^56) in Q56, |z| <= 1/5
    const i128 num = static_cast<i128>(m - ONE_Q56) << 56;
    const i128 den = static_cast<i128>(m + ONE_Q56);
    const int64_t z = static_cast<int64_t>(num / den);
    const int64_t z2 = static_cast<int64_t>((static_cast<i128>(z) * static_cast<i128>(z)) >> 56);

    int64_t sum = 0;
    int64_t term = z;
    for (int32_t d = 1; d <= 27; d += 2) {
        sum += term / d;
        const i128 prod = static_cast<i128>(term) * static_cast<i128>(z2);
        // Truncating division by 2^56 to stay symmetric around zero
        term = static_cast<int64_t>(prod / static_cast<i128>(ONE_Q56));
    }

    return static_cast<i128>(k) * static_cast<i128>(LN2_Q56) + (static_cast<i128>(sum) << 1);
}

// ============================================================================
// Recursive-descent expression compiler (internal helper)
// ============================================================================
class CompilerImpl {
public:
    CompilerImpl(std::string_view text, const ExpressionEnvironment* env, bool fold)
        : text_(text), env_(env), fold_(fold) {}

    Expression compile(bool allow_empty) {
        advance();
        if (kind_ == Kind::END) {
            if (!allow_empty) {
                throw ExpressionException("Empty expression");
            }
            return build({OP_PUSH, 0});
        }
        Node node = parse_or();
        if (kind_ != Kind::END) {
            throw ExpressionException("Unexpected '" + std::string(token_) + "' after the expression");
        }
        return build(node.code);
    }

private:
    enum class Kind {
        END,
        NUMBER,
        SYMBOL,
        PUNCTUATION,
    };

    struct Node {
        std::vector<int32_t> code;
        std::optional<int32_t> constant;

        static Node of(int32_t value) {
            return Node{{OP_PUSH, value}, value};
        }
    };

    static Expression build(const std::vector<int32_t>& words) {
        if (words.size() > static_cast<size_t>(MAX_EXPR_WORDS)) {
            throw ExpressionException("Compiled expression exceeds MAX_EXPR_WORDS");
        }
        Expression expr{};
        expr.length = static_cast<int32_t>(words.size());
        for (int32_t i = 0; i < expr.length; ++i) {
            expr.code[i] = words[static_cast<size_t>(i)];
        }
        expr.max_depth = ExpressionCompiler::compute_max_depth(expr.code, expr.length);
        if (expr.max_depth > MAX_EXPR_STACK) {
            throw ExpressionException("Compiled expression exceeds MAX_EXPR_STACK");
        }
        return expr;
    }

    static bool is_digit(char c) noexcept {
        return c >= '0' && c <= '9';
    }

    static bool is_identifier_start(char c) noexcept {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '#' || c == '$';
    }

    static bool is_identifier_part(char c) noexcept {
        return is_identifier_start(c) || is_digit(c);
    }

    void advance() {
        while (cursor_ < text_.size() && static_cast<unsigned char>(text_[cursor_]) < 0x21u) {
            ++cursor_;
        }
        if (cursor_ >= text_.size()) {
            kind_ = Kind::END;
            token_ = {};
            return;
        }
        const char c = text_[cursor_];
        const size_t start = cursor_;
        if (is_digit(c)) {
            while (cursor_ < text_.size() && is_digit(text_[cursor_])) {
                ++cursor_;
            }
            if (cursor_ < text_.size() && is_identifier_part(text_[cursor_])) {
                throw ExpressionException("Invalid number (extra characters after number)");
            }
            kind_ = Kind::NUMBER;
        } else if (is_identifier_start(c)) {
            while (cursor_ < text_.size() && is_identifier_part(text_[cursor_])) {
                ++cursor_;
            }
            kind_ = Kind::SYMBOL;
        } else {
            ++cursor_;
            if (cursor_ < text_.size()) {
                const std::string_view pair = text_.substr(start, 2);
                if (pair == "||" || pair == "&&" || pair == "==" || pair == "!=" || pair == "<="
                    || pair == ">=") {
                    ++cursor_;
                }
            }
            kind_ = Kind::PUNCTUATION;
        }
        token_ = text_.substr(start, cursor_ - start);
    }

    bool at(std::string_view punctuation) const noexcept {
        return kind_ == Kind::PUNCTUATION && token_ == punctuation;
    }

    void expect(std::string_view punctuation) {
        if (!at(punctuation)) {
            throw ExpressionException("Expected '" + std::string(punctuation) + "' but found '"
                                      + std::string(token_) + "'");
        }
        advance();
    }

    Node parse_or() {
        Node left = parse_and();
        while (at("||")) {
            advance();
            left = make_binary(std::move(left), parse_and(), OP_OR);
        }
        return left;
    }

    Node parse_and() {
        Node left = parse_equality();
        while (at("&&")) {
            advance();
            left = make_binary(std::move(left), parse_equality(), OP_AND);
        }
        return left;
    }

    Node parse_equality() {
        Node left = parse_relational();
        while (at("==") || at("!=")) {
            const int32_t op = at("==") ? OP_EQUAL : OP_NOT_EQUAL;
            advance();
            left = make_binary(std::move(left), parse_relational(), op);
        }
        return left;
    }

    Node parse_relational() {
        Node left = parse_additive();
        while (at("<") || at("<=") || at(">") || at(">=")) {
            int32_t op = OP_GREATER_OR_EQUAL;
            if (token_ == "<") {
                op = OP_LESS;
            } else if (token_ == "<=") {
                op = OP_LESS_OR_EQUAL;
            } else if (token_ == ">") {
                op = OP_GREATER;
            }
            advance();
            left = make_binary(std::move(left), parse_additive(), op);
        }
        return left;
    }

    Node parse_additive() {
        Node left = parse_multiply();
        while (at("+") || at("-")) {
            const int32_t op = at("+") ? OP_ADD : OP_SUBTRACT;
            advance();
            left = make_binary(std::move(left), parse_multiply(), op);
        }
        return left;
    }

    Node parse_multiply() {
        Node left = parse_unary();
        while (at("*") || at("/") || at("%")) {
            int32_t op = OP_MODULO;
            if (token_ == "*") {
                op = OP_MULTIPLY;
            } else if (token_ == "/") {
                op = OP_DIVIDE;
            }
            advance();
            left = make_binary(std::move(left), parse_unary(), op);
        }
        return left;
    }

    Node parse_unary() {
        if (at("-") || at("!")) {
            const int32_t op = at("-") ? OP_NEGATE : OP_NOT;
            advance();
            Node operand = parse_unary();
            if (fold_ && operand.constant.has_value()) {
                const int32_t v = *operand.constant;
                return Node::of(op == OP_NEGATE ? wrap_neg(v) : (v == 0 ? 1 : 0));
            }
            operand.code.push_back(op);
            operand.constant.reset();
            return operand;
        }
        return parse_primary();
    }

    Node parse_primary() {
        if (at("(")) {
            advance();
            Node inner = parse_or();
            expect(")");
            return inner;
        }
        if (kind_ == Kind::NUMBER) {
            const int32_t value = parse_atoi(token_);
            advance();
            return Node::of(value);
        }
        if (kind_ == Kind::SYMBOL) {
            const std::string_view name = token_;
            advance();
            if (name == "true") {
                return Node::of(1);
            }
            if (name == "false") {
                return Node::of(0);
            }
            return parse_symbol(name);
        }
        throw ExpressionException(kind_ == Kind::END
                                      ? "Unexpected end of expression"
                                      : "Unexpected '" + std::string(token_) + "'");
    }

    Node parse_symbol(std::string_view name) {
        const bool parenthesised = at("(");
        std::vector<Node> args = parenthesised ? parse_arguments() : std::vector<Node>{};

        if (env_ != nullptr) {
            const std::optional<ExprFunction> fn = env_->resolve(name);
            if (fn.has_value()) {
                const int32_t argc = static_cast<int32_t>(args.size());
                if (argc < fn->min_args || argc > fn->max_args) {
                    throw ExpressionException("Wrong number of arguments for " + std::string(name));
                }
                return make_call(args, OP_CALL, fn->id);
            }

            // A symbol fixed at compile time (e.g. context key #name): never folded.
            const std::optional<int32_t> fixed_val = env_->constant(name);
            if (fixed_val.has_value()) {
                if (!args.empty()) {
                    throw ExpressionException("Wrong number of arguments for " + std::string(name));
                }
                return Node{{OP_PUSH, *fixed_val}, std::nullopt};
            }
        }

        const std::optional<BuiltinEntry> builtin = Builtins::resolve(name);
        if (builtin.has_value()) {
            const int32_t argc = static_cast<int32_t>(args.size());
            if (!parenthesised || argc != builtin->arguments) {
                throw ExpressionException("Wrong number of arguments for " + std::string(name));
            }
            Node node = make_call(args, OP_BUILTIN, builtin->id);
            if (fold_) {
                bool all_const = true;
                int32_t vals[8] = {};
                for (int32_t i = 0; i < argc; ++i) {
                    if (!args[static_cast<size_t>(i)].constant.has_value()) {
                        all_const = false;
                        break;
                    }
                    vals[i] = *args[static_cast<size_t>(i)].constant;
                }
                if (all_const) {
                    return Node::of(Builtins::call(builtin->id, vals, argc));
                }
            }
            return node;
        }

        throw ExpressionException("Unknown symbol " + std::string(name));
    }

    std::vector<Node> parse_arguments() {
        expect("(");
        std::vector<Node> args;
        if (at(")")) {
            advance();
            return args;
        }
        args.push_back(parse_or());
        while (at(",")) {
            advance();
            args.push_back(parse_or());
        }
        expect(")");
        return args;
    }

    static Node make_call(const std::vector<Node>& args, int32_t op, int32_t id) {
        std::vector<int32_t> code;
        for (const Node& arg : args) {
            code.insert(code.end(), arg.code.begin(), arg.code.end());
        }
        code.push_back(op);
        code.push_back(id);
        code.push_back(static_cast<int32_t>(args.size()));
        return Node{std::move(code), std::nullopt};
    }

    Node make_binary(Node left, Node right, int32_t op) const {
        const bool by_zero =
            (op == OP_DIVIDE || op == OP_MODULO) && right.constant.has_value() && *right.constant == 0;
        if (fold_ && left.constant.has_value() && right.constant.has_value() && !by_zero) {
            return Node::of(ExpressionEvaluator::apply(op, *left.constant, *right.constant));
        }
        left.code.insert(left.code.end(), right.code.begin(), right.code.end());
        left.code.push_back(op);
        left.constant.reset();
        return left;
    }

    // Decimal literal read into signed 64-bit saturating at INT64_MAX, then truncated to int32_t.
    static int32_t parse_atoi(std::string_view digits) noexcept {
        constexpr uint64_t MAX_I64 = 9223372036854775807ULL;
        uint64_t val = 0;
        bool saturated = false;
        for (char ch : digits) {
            const uint64_t d = static_cast<uint64_t>(ch - '0');
            if (val > (MAX_I64 - d) / 10ULL) {
                saturated = true;
                break;
            }
            val = val * 10ULL + d;
        }
        const uint64_t clamped = saturated ? MAX_I64 : val;
        return static_cast<int32_t>(static_cast<uint32_t>(clamped));
    }

    std::string_view text_;
    const ExpressionEnvironment* env_;
    bool fold_;
    size_t cursor_ = 0;
    Kind kind_ = Kind::END;
    std::string_view token_{};
};

} // namespace

// ============================================================================
// BattleFunctions
// ============================================================================
const std::array<BattleFuncEntry, BattleFunctions::COUNT>& BattleFunctions::all() noexcept {
    static constexpr std::array<BattleFuncEntry, COUNT> kAll = {{
        {"x", 0, 0, 0},
        {"y", 1, 0, 0},
        {"team_index", 2, 0, 0},
        {"hp", 3, 0, 0},
        {"max_hp", 4, 0, 1},
        {"target_in_range", 5, 1, 1},
        {"target_hp", 6, 0, 0},
        {"target_max_hp", 7, 0, 1},
        {"target_is_ground", 8, 0, 0},
        {"is_moving", 9, 0, 0},
        {"hit_timer", 10, 0, 0},
        {"attack_count", 11, 0, 0},
        {"is_combat_enabled", 12, 0, 0},
        {"should_hide", 13, 0, 0},
        {"timeline_index", 14, 0, 0},
        {"timeline_current_ms", 15, 0, 0},
        {"timeline_total_ms", 16, 0, 0},
        {"is_damaged", 17, 0, 0},
        {"king_tower_damaged", 18, 0, 0},
        {"coop_king_tower_damaged", 19, 0, 0},
        {"tower_destroyed", 20, 0, 0},
        {"coop_tower_destroyed", 21, 0, 0},
        {"is_npc_battle", 22, 0, 0},
        {"is_npc_avatar", 23, 0, 0},
        {"random_chance", 24, 1, 1},
        {"rand", 25, 1, 1},
        {"set_context_to_aoe_follow_object", 26, 0, 0},
        {"timer", 27, 1, 1},
        {"team_y_direction", 28, 1, 1},
        {"has_data", 29, 1, 1},
        {"get_radius", 30, 0, 0},
        {"get_ping_pong_projectile_distance", 31, 0, 0},
        {"is_kamikazing", 32, 0, 0},
        {"is_clone", 33, 0, 0},
        {"get_speed", 34, 0, 0},
        {"is_active_or_secondary_champion", 35, 0, 0},
        {"map_width", 36, 0, 0},
        {"map_height", 37, 0, 0},
        {"map_tile_width", 38, 0, 0},
        {"map_tile_height", 39, 0, 0},
        {"is_deploying", 40, 0, 0},
        {"is_flying", 41, 0, 0},
        {"is_grounded", 42, 0, 0},
        {"is_champion", 43, 0, 0},
        {"has_crown_tower_in_range", 44, 1, 1},
        {"group_count", 45, 0, 0},
        {"target_is_crown_tower", 46, 0, 0},
        {"ability_charges_left", 47, 0, 0},
        {"is_valid_position", 48, 2, 2},
        {"is_dodging_damage", 49, 0, 0},
        {"is_crown_tower", 50, 0, 0},
        {"character_level", 51, 0, 0},
        {"is_enough_to_kill_target", 52, 1, 1},
        {"is_contained_by_circle", 53, 3, 3},
        {"collision_radius", 54, 0, 0},
        {"direction_offset_x", 55, 1, 1},
        {"direction_offset_y", 56, 1, 1},
        {"damage", 57, 0, 0},
        {"crown_tower_damage", 58, 0, 0},
    }};
    return kAll;
}

const BattleFuncEntry* BattleFunctions::by_name(std::string_view name) noexcept {
    const auto& entries = all();
    for (const auto& entry : entries) {
        if (ascii_iequals(name, entry.name)) {
            return &entry;
        }
    }
    return nullptr;
}

const BattleFuncEntry* BattleFunctions::by_id(int32_t id) noexcept {
    if (id < 0 || id >= COUNT) {
        return nullptr;
    }
    return &all()[static_cast<size_t>(id)];
}

int32_t BattleFunctions::id(std::string_view name) {
    const BattleFuncEntry* entry = by_name(name);
    if (entry == nullptr) {
        throw std::invalid_argument("no battle function " + std::string(name));
    }
    return entry->id;
}

// ============================================================================
// Builtins
// ============================================================================
std::optional<BuiltinEntry> Builtins::resolve(std::string_view name) noexcept {
    if (ascii_iequals(name, "min"))         return BuiltinEntry{BUILTIN_MIN, 2};
    if (ascii_iequals(name, "max"))         return BuiltinEntry{BUILTIN_MAX, 2};
    if (ascii_iequals(name, "abs"))         return BuiltinEntry{BUILTIN_ABS, 1};
    if (ascii_iequals(name, "clamp"))       return BuiltinEntry{BUILTIN_CLAMP, 3};
    if (ascii_iequals(name, "select"))      return BuiltinEntry{BUILTIN_SELECT, 3};
    if (ascii_iequals(name, "logx10000"))   return BuiltinEntry{BUILTIN_LOGX10000, 1};
    if (ascii_iequals(name, "log10x10000")) return BuiltinEntry{BUILTIN_LOG10X10000, 1};
    return std::nullopt;
}

int32_t Builtins::log_x10000(int32_t x) noexcept {
    if (x <= 0) {
        return 0;
    }
    const i128 ln_x = int_ln_q56(x);
    return static_cast<int32_t>((ln_x * static_cast<i128>(10000) + (static_cast<i128>(1) << 55)) >> 56);
}

int32_t Builtins::log10_x10000(int32_t x) noexcept {
    if (x <= 0) {
        return 0;
    }
    const i128 ln_x = int_ln_q56(x);
    const i128 log10_x = (ln_x * static_cast<i128>(INV_LN10_Q60)) >> 60;
    return static_cast<int32_t>(
        (log10_x * static_cast<i128>(10000) + (static_cast<i128>(1) << 55)) >> 56);
}

int32_t Builtins::call(int32_t id, const int32_t* args, int32_t arg_count) {
    switch (id) {
        case BUILTIN_MIN:
            if (arg_count != 2 || args == nullptr) {
                throw std::invalid_argument("min requires 2 arguments");
            }
            return args[0] < args[1] ? args[0] : args[1];
        case BUILTIN_MAX:
            if (arg_count != 2 || args == nullptr) {
                throw std::invalid_argument("max requires 2 arguments");
            }
            return args[0] > args[1] ? args[0] : args[1];
        case BUILTIN_ABS:
            if (arg_count != 1 || args == nullptr) {
                throw std::invalid_argument("abs requires 1 argument");
            }
            // Matches Java: a[0] < 0 ? -a[0] : a[0] (INT32_MIN wraps to INT32_MIN)
            return java_abs(args[0]);
        case BUILTIN_CLAMP: {
            if (arg_count != 3 || args == nullptr) {
                throw std::invalid_argument("clamp requires 3 arguments");
            }
            // Matches Java: Math.min(Math.max(a[0], a[1]), a[2])
            const int32_t lo_clamped = args[0] > args[1] ? args[0] : args[1];
            return lo_clamped < args[2] ? lo_clamped : args[2];
        }
        case BUILTIN_SELECT:
            if (arg_count != 3 || args == nullptr) {
                throw std::invalid_argument("select requires 3 arguments");
            }
            return args[0] != 0 ? args[1] : args[2];
        case BUILTIN_LOGX10000:
            if (arg_count != 1 || args == nullptr) {
                throw std::invalid_argument("logx10000 requires 1 argument");
            }
            return log_x10000(args[0]);
        case BUILTIN_LOG10X10000:
            if (arg_count != 1 || args == nullptr) {
                throw std::invalid_argument("log10x10000 requires 1 argument");
            }
            return log10_x10000(args[0]);
        default:
            throw std::invalid_argument("no builtin " + std::to_string(id));
    }
}

// ============================================================================
// ExpressionCompiler
// ============================================================================
Expression ExpressionCompiler::compile(std::string_view text, const ExpressionEnvironment* env) {
    return compile(text, env, false, true);
}

Expression ExpressionCompiler::compile(std::string_view text,
                                       const ExpressionEnvironment* env,
                                       bool allow_empty,
                                       bool fold) {
    CompilerImpl compiler(text, env, fold);
    return compiler.compile(allow_empty);
}

int32_t ExpressionCompiler::compute_max_depth(const int32_t* code, int32_t length) noexcept {
    int32_t depth = 0;
    int32_t max_d = 0;
    int32_t i = 0;
    while (i < length) {
        const int32_t op = code[i];
        if (op == OP_PUSH) {
            ++depth;
            i += 2;
        } else if (op == OP_BUILTIN || op == OP_CALL) {
            depth += 1 - code[i + 2];
            i += 3;
        } else if (op == OP_NEGATE || op == OP_NOT) {
            ++i;
        } else {
            --depth;
            ++i;
        }
        if (depth > max_d) {
            max_d = depth;
        }
    }
    return max_d;
}

// ============================================================================
// ExpressionEvaluator (zero heap allocation hot path)
// ============================================================================
int32_t ExpressionEvaluator::evaluate(const Expression& expression, ExpressionEnvironment* env) {
    const int32_t* code = expression.code;
    const int32_t len = expression.length;
    if (len < 1) {
        return 0;
    }
    if (len == 2 && code[0] == OP_PUSH) {
        return code[1];
    }
    int32_t stack[MAX_EXPR_STACK];
    int32_t top = 0;
    int32_t i = 0;
    while (i < len) {
        const int32_t op = code[i];
        switch (op) {
            case OP_PUSH:
                stack[top++] = code[i + 1];
                i += 2;
                break;
            case OP_BUILTIN: {
                const int32_t id = code[i + 1];
                const int32_t count = code[i + 2];
                const int32_t* args = count > 0 ? &stack[top - count] : nullptr;
                const int32_t res = Builtins::call(id, args, count);
                top -= count;
                stack[top++] = res;
                i += 3;
                break;
            }
            case OP_CALL: {
                const int32_t id = code[i + 1];
                const int32_t count = code[i + 2];
                if (env == nullptr) {
                    throw std::invalid_argument("ExpressionEnvironment is null during OP_CALL");
                }
                const int32_t* args = count > 0 ? &stack[top - count] : nullptr;
                const int32_t res = env->call(id, args, count);
                top -= count;
                stack[top++] = res;
                i += 3;
                break;
            }
            case OP_NEGATE:
                stack[top - 1] = wrap_neg(stack[top - 1]);
                ++i;
                break;
            case OP_NOT:
                stack[top - 1] = stack[top - 1] == 0 ? 1 : 0;
                ++i;
                break;
            default: {
                const int32_t right = stack[--top];
                stack[top - 1] = apply(op, stack[top - 1], right);
                ++i;
                break;
            }
        }
    }
    return stack[0];
}

int32_t ExpressionEvaluator::apply(int32_t op, int32_t a, int32_t b) {
    switch (op) {
        case OP_ADD:              return wrap_add(a, b);
        case OP_SUBTRACT:         return wrap_sub(a, b);
        case OP_MULTIPLY:         return wrap_mul(a, b);
        case OP_DIVIDE:           return b == 0 ? 0 : fixed::div(a, b);
        case OP_MODULO:           return b == 0 ? 0 : fixed::mod(a, b);
        case OP_LESS:             return a < b ? 1 : 0;
        case OP_LESS_OR_EQUAL:    return a <= b ? 1 : 0;
        case OP_GREATER:          return a > b ? 1 : 0;
        case OP_GREATER_OR_EQUAL: return a >= b ? 1 : 0;
        case OP_EQUAL:            return a == b ? 1 : 0;
        case OP_NOT_EQUAL:        return a != b ? 1 : 0;
        case OP_AND:              return (a != 0 && b != 0) ? 1 : 0;
        case OP_OR:               return (a != 0 || b != 0) ? 1 : 0;
        default:
            throw std::invalid_argument("not a binary opcode: " + std::to_string(op));
    }
}

// ============================================================================
// FilterNameSet
// ============================================================================
bool FilterNameSet::add(std::string_view name) noexcept {
    if (contains(name)) {
        return true;
    }
    if (count >= MAX_FILTER_NAMES || name.size() >= static_cast<size_t>(MAX_FILTER_NAME_LEN)) {
        return false;
    }
    std::memcpy(entries[count], name.data(), name.size());
    entries[count][name.size()] = '\0';
    lengths[count] = static_cast<uint8_t>(name.size());
    ++count;
    return true;
}

bool FilterNameSet::contains(std::string_view name) const noexcept {
    for (int32_t i = 0; i < count; ++i) {
        if (static_cast<size_t>(lengths[i]) == name.size()
            && std::memcmp(entries[i], name.data(), name.size()) == 0) {
            return true;
        }
    }
    return false;
}

std::string_view FilterNameSet::at(int32_t index) const noexcept {
    if (index < 0 || index >= count) {
        return {};
    }
    return std::string_view(entries[index], lengths[index]);
}

// ============================================================================
// GameObjectFilter
// ============================================================================
void GameObjectFilter::refuse_checkers_without_asker() const {
    if (!require_buffs_from_asker.empty() || !refuse_buffs_from_asker.empty()) {
        throw std::logic_error(
            "a game object filter with a buff checker is asked without its asker, which is not"
            " modelled");
    }
}

bool GameObjectFilter::matches(const FilterSubject& object,
                               int32_t team,
                               std::string_view name) const {
    if (match_self) {
        throw std::logic_error(
            "a game object filter that sets MatchSelf is asked without its asker, which is not"
            " modelled");
    }
    if (filter_self) {
        throw std::logic_error(
            "a game object filter that lists the kind Self is asked without its asker, which is not"
            " modelled");
    }
    refuse_checkers_without_asker();
    return passes(object, team, name);
}

bool GameObjectFilter::matches(const FilterSubject& object,
                               int32_t team,
                               std::string_view name,
                               bool asker) const {
    if ((match_self && !asker) || (filter_self && asker)) {
        return false;
    }
    refuse_checkers_without_asker();
    return passes(object, team, name);
}

bool GameObjectFilter::matches(const FilterSubject& object,
                               int32_t team,
                               std::string_view name,
                               bool asker,
                               int32_t asker_id) const {
    if ((match_self && !asker) || (filter_self && asker)) {
        return false;
    }
    if (!passes(object, team, name)) {
        return false;
    }
    if (!require_buffs_from_asker.empty()
        && !object.buffed_by(require_buffs_from_asker, asker_id)) {
        return false;
    }
    return refuse_buffs_from_asker.empty()
           || !object.buffed_by(refuse_buffs_from_asker, asker_id);
}

bool GameObjectFilter::dodging_damage(const FilterSubject& object, int32_t state) const {
    return (state == FilterSubject::STATE_DASHING && object.dash_immune_ms() > 0)
           || (respect_dodging_damage_cooldown && object.dash_immunity_left_ms() > 0);
}

bool GameObjectFilter::passes(const FilterSubject& object,
                              int32_t team,
                              std::string_view name) const {
    if (object.team() == team ? !match_team_own : !match_team_enemy) {
        return false;
    }

    const int32_t type = object.object_type();
    if (type == FilterSubject::AREA_EFFECT) {
        if (!match_type_aoe) {
            return false;
        }
    } else if (type == FilterSubject::PROJECTILE) {
        if (!match_type_projectiles) {
            return false;
        }
    } else if (type == FilterSubject::GOBLIN_REF) {
        if (!match_type_goblin_ref) {
            return false;
        }
    } else if (type == FilterSubject::CHARACTER) {
        if (!((match_towers && object.crown_tower())
              || (match_type_buildings && object.building())
              || match_type_characters)) {
            return false;
        }
    } else {
        return false;
    }

    if ((object.tags() & filter_tags) != 0) {
        return false;
    }

    if ((filter_dead && !object.alive())
        || (filter_buildings && object.building())
        || (filter_hidden && object.hidden())
        || (filter_underground && object.underground())
        || (filter_towers && object.crown_tower())
        || (filter_summoner && object.summoner())
        || (filter_flying && object.flying())
        || (filter_if_no_hitpoint_component && !object.has_hit_points())
        || (filter_princess_towers && object.princess_tower())
        || (filter_same_objects && object.row_name() == name)
        || (filter_clones && object.is_clone())) {
        return false;
    }

    if (type != FilterSubject::CHARACTER) {
        return true;
    }

    const int32_t state = object.state();
    if ((!match_attached_children && object.attached_child())
        || (filter_jumping && state == FilterSubject::STATE_JUMPING)
        || (filter_dash_immune && dodging_damage(object, state))
        || (filter_dragging
            && (state == FilterSubject::STATE_FOLLOWING_REMOVED
                || state == FilterSubject::STATE_FOLLOWING_REMOVED_BUILDING))
        || (filter_invisible && object.invisible_counter() > 0)
        || (filter_cloning && state == FilterSubject::STATE_CLONE_SETUP)
        || (filter_pushback_ignore && object.ignores_pushback())
        || (filter_kamikaze && object.kamikaze())
        || (filter_ignore_resurrect && object.ignores_resurrect())) {
        return false;
    }

    if (!include_characters_with_data.empty()
        && !include_characters_with_data.contains(object.row_name())) {
        return false;
    }

    return !exclude_characters_with_data.contains(object.row_name());
}

// ============================================================================
// ObjectCensus
// ============================================================================
int32_t ObjectCensus::collect_matching(const GameObjectFilter& filter,
                                       const FilterSubject** out_buf,
                                       int32_t max_out) const {
    if (objects == nullptr || count <= 0 || out_buf == nullptr || max_out <= 0) {
        return 0;
    }
    int32_t written = 0;
    for (int32_t i = 0; i < count; ++i) {
        const FilterSubject* obj = objects[i];
        if (obj != nullptr && filter.matches(*obj, team, row_name)) {
            if (written < max_out) {
                out_buf[written] = obj;
            }
            ++written;
        }
    }
    return written < max_out ? written : max_out;
}

} // namespace crsim
