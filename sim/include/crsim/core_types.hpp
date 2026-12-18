// Ported from crforge core/src/main/java/org/crforge/core/pathfinding/math/{FixedMath,TrigTables}.java,
// battle/BattleRandom.java, util/GameUnits.java @ c82e2d0f (https://github.com/voonhous/crforge)
#pragma once

#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <array>
#include <stdexcept>

namespace crsim {

// ============================================================================
// Core Simulation Constants (crforge client 17.456.261206 / data 17.456.261210)
// ============================================================================
static_assert((-1 >> 1) == -1, "Arithmetic right shift required for bit-exact Java port");

inline constexpr int32_t TICK_MS = 50;
inline constexpr int32_t UNITS_PER_TILE = 1000;
inline constexpr int32_t HALF_TILE = UNITS_PER_TILE / 2;
inline constexpr int32_t ARENA_TILES_W = 18;
inline constexpr int32_t ARENA_TILES_H = 32;
inline constexpr int32_t ARENA_W = ARENA_TILES_W * UNITS_PER_TILE;
inline constexpr int32_t ARENA_H = ARENA_TILES_H * UNITS_PER_TILE;
inline constexpr int32_t COMMAND_DELAY_TICKS = 20;

inline constexpr int32_t INT32_MAX_VAL = 2147483647;
inline constexpr int32_t INT32_MIN_VAL = -2147483647 - 1;
inline constexpr int32_t GUARD_LIMIT = 46340;
inline constexpr int32_t SATURATED_DISTANCE = 65535;

inline constexpr int32_t TEAM_NONE = -1;
inline constexpr int32_t TEAM_BLUE = 0;  // bottom
inline constexpr int32_t TEAM_RED  = 1;  // top

inline constexpr int32_t INVALID_ENTITY_ID = 0;
inline constexpr int32_t INVALID_ROW_INDEX = -1;

// POD Pool Capacities (zero heap allocation inside Battle::step)
inline constexpr int32_t MAX_ENTITIES = 192;
inline constexpr int32_t MAX_BUFFS_PER_ENTITY = 16;
inline constexpr int32_t MAX_PENDING_ACTIONS = 128;
inline constexpr int32_t MAX_RUNNING_ACTIONS = 96;
inline constexpr int32_t MAX_HIT_QUEUE = 256;
inline constexpr int32_t MAX_COMMANDS_QUEUE = 16;

struct Vec2i {
    int32_t x = 0;
    int32_t y = 0;
    constexpr bool operator==(const Vec2i& o) const noexcept { return x == o.x && y == o.y; }
    constexpr bool operator!=(const Vec2i& o) const noexcept { return !(*this == o); }
};

// Bitmask for game tags (supports up to 128 tags via two uint64_t words)
struct TagMask {
    uint64_t lo = 0;
    uint64_t hi = 0;

    constexpr bool test(int32_t bit) const noexcept {
        if (bit < 0 || bit >= 128) return false;
        return bit < 64 ? ((lo & (uint64_t{1} << bit)) != 0)
                        : ((hi & (uint64_t{1} << (bit - 64))) != 0);
    }
    constexpr void set(int32_t bit) noexcept {
        if (bit < 0 || bit >= 128) return;
        if (bit < 64) lo |= (uint64_t{1} << bit);
        else          hi |= (uint64_t{1} << (bit - 64));
    }
    constexpr void clear(int32_t bit) noexcept {
        if (bit < 0 || bit >= 128) return;
        if (bit < 64) lo &= ~(uint64_t{1} << bit);
        else          hi &= ~(uint64_t{1} << (bit - 64));
    }
    constexpr bool any(const TagMask& o) const noexcept {
        return ((lo & o.lo) | (hi & o.hi)) != 0;
    }
    constexpr bool contains_all(const TagMask& o) const noexcept {
        return ((lo & o.lo) == o.lo) && ((hi & o.hi) == o.hi);
    }
    constexpr TagMask operator|(const TagMask& o) const noexcept { return {lo | o.lo, hi | o.hi}; }
    constexpr TagMask operator&(const TagMask& o) const noexcept { return {lo & o.lo, hi & o.hi}; }
    constexpr bool empty() const noexcept { return (lo | hi) == 0; }
    constexpr bool operator==(const TagMask& o) const noexcept { return lo == o.lo && hi == o.hi; }
    constexpr bool operator!=(const TagMask& o) const noexcept { return !(*this == o); }
};

inline constexpr int32_t tile_center(int32_t tile_index) noexcept {
    return tile_index * UNITS_PER_TILE + HALF_TILE;
}

// ============================================================================
// Java-Exact Wrapping 32-bit Helpers (UB-free)
// ============================================================================
inline constexpr int32_t s32(int64_t v) noexcept {
    return static_cast<int32_t>(static_cast<uint32_t>(v));
}
inline constexpr int32_t wrap_add(int32_t a, int32_t b) noexcept {
    return static_cast<int32_t>(static_cast<uint32_t>(a) + static_cast<uint32_t>(b));
}
inline constexpr int32_t wrap_sub(int32_t a, int32_t b) noexcept {
    return static_cast<int32_t>(static_cast<uint32_t>(a) - static_cast<uint32_t>(b));
}
inline constexpr int32_t wrap_mul(int32_t a, int32_t b) noexcept {
    return static_cast<int32_t>(static_cast<uint32_t>(a) * static_cast<uint32_t>(b));
}
inline constexpr int32_t wrap_neg(int32_t a) noexcept {
    return static_cast<int32_t>(0u - static_cast<uint32_t>(a));
}
inline constexpr int32_t java_abs(int32_t a) noexcept {
    return a < 0 ? wrap_neg(a) : a;
}
inline constexpr int32_t floor_mod(int32_t a, int32_t b) noexcept {
    int32_t r = a % b;
    if ((r ^ b) < 0 && r != 0) r += b;
    return r;
}

// ============================================================================
// TrigTables (exact crforge literals)
// ============================================================================
namespace trig {

inline constexpr int32_t SINE_ENTRIES = 91;
inline constexpr int32_t ATAN_ENTRIES = 129;
inline constexpr int32_t SINE_SCALE = 1024;
inline constexpr int32_t ATAN_RATIO_SCALE = 128;

inline constexpr int32_t SINE[SINE_ENTRIES] = {
    0, 18, 36, 54, 71, 89, 107, 125, 143, 160, 178, 195, 213, 230, 248, 265, 282, 299, 316, 333,
    350, 367, 384, 400, 416, 433, 449, 465, 481, 496, 512, 527, 543, 558, 573, 587, 602, 616, 630,
    644, 658, 672, 685, 698, 711, 724, 737, 749, 761, 773, 784, 796, 807, 818, 828, 839, 849, 859,
    868, 878, 887, 896, 904, 912, 920, 928, 935, 943, 949, 956, 962, 968, 974, 979, 984, 989, 994,
    998, 1002, 1005, 1008, 1011, 1014, 1016, 1018, 1020, 1022, 1023, 1023, 1024, 1024
};

inline constexpr int32_t ATAN[ATAN_ENTRIES] = {
    0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 8, 9, 9, 10, 10, 11, 11, 11, 12, 12,
    13, 13, 14, 14, 14, 15, 15, 16, 16, 17, 17, 17, 18, 18, 19, 19, 19, 20, 20, 21, 21, 21, 22, 22,
    22, 23, 23, 24, 24, 24, 25, 25, 25, 26, 26, 27, 27, 27, 28, 28, 28, 29, 29, 29, 30, 30, 30, 31,
    31, 31, 32, 32, 32, 33, 33, 33, 34, 34, 34, 35, 35, 35, 35, 36, 36, 36, 37, 37, 37, 37, 38, 38,
    38, 39, 39, 39, 39, 40, 40, 40, 40, 41, 41, 41, 41, 42, 42, 42, 42, 43, 43, 43, 43, 44, 44, 44,
    44, 45, 45, 45
};

inline constexpr int32_t sine(int32_t degrees) noexcept { return SINE[degrees]; }
inline constexpr int32_t atan(int32_t ratio) noexcept { return ATAN[ratio]; }

} // namespace trig

// ============================================================================
// FixedMath (exact crforge integer arithmetic)
// ============================================================================
namespace fixed {

inline constexpr int32_t div(int32_t a, int32_t b) noexcept {
    // Java int / int: INT_MIN / -1 wraps to INT_MIN
    if (a == INT32_MIN_VAL && b == -1) return INT32_MIN_VAL;
    return a / b;
}

inline constexpr int32_t div_or_zero(int32_t a, int32_t b) noexcept {
    if (b == 0) return 0;
    return div(a, b);
}

inline constexpr int32_t mod(int32_t a, int32_t b) noexcept {
    if (a == INT32_MIN_VAL && b == -1) return 0;
    return a % b;
}

inline int64_t isqrt64(int64_t n) noexcept {
    if (n <= 0) return 0;
    if (n < 2) return n;
    int32_t lz = __builtin_clzll(static_cast<uint64_t>(n - 1));
    int32_t shift = (64 - lz + 1) / 2;
    int64_t root = int64_t{1} << shift;
    int64_t next = (root + n / root) >> 1;
    while (next < root) {
        root = next;
        next = (root + n / root) >> 1;
    }
    return root;
}

// Normalize by an even shift, then take one integer Newton step. For bin i
// the real root is in [sqrt(i),sqrt(i+1)) * 2^(11-shift/2). Taking the
// upper edge rounded down gives -1 < x-r <= r/512 (i >= 256). Thus
// (x-r)^2/(2*x) < 1 for 1 <= r <= 46341. One correction suffices.
// Table construction is constexpr; no libm, FP instructions or startup cost.
inline constexpr auto sqrt_seed = [] {
    std::array<uint32_t, 1024> table{};
    for (uint32_t i = 256; i < 1024; ++i) {
        uint32_t x = 0;
        for (uint32_t bit = 65536; bit; bit >>= 1) {
            uint64_t y = x | bit;
            if (y * y <= (uint64_t{i + 1} << 22)) x |= bit;
        }
        table[i] = x;
    }
    return table;
}();

inline int32_t isqrt(int32_t n) noexcept {
    if (n <= 0) return 0;
    const uint32_t u = static_cast<uint32_t>(n);
    const unsigned shift = __builtin_clz(u) & ~1u;
    const uint32_t x = sqrt_seed[(u << shift) >> 22] >> (shift >> 1);
    const uint32_t y = (x + u / x) >> 1;
    return static_cast<int32_t>(y - (y * y > u));
}

inline constexpr int32_t guarded_sum_of_squares(int32_t dx, int32_t dy) noexcept {
    if (dx < -GUARD_LIMIT || dx > GUARD_LIMIT || dy < -GUARD_LIMIT || dy > GUARD_LIMIT) {
        return INT32_MAX_VAL;
    }
    int32_t a = dx * dx;
    int32_t b = dy * dy;
    return b < INT32_MAX_VAL - a ? a + b : INT32_MAX_VAL;
}

inline constexpr int32_t guarded_sum_of_squares(int32_t dx, int32_t dy, int32_t dz) noexcept {
    if (dz < -GUARD_LIMIT || dz > GUARD_LIMIT) return INT32_MAX_VAL;
    int32_t planar = guarded_sum_of_squares(dx, dy);
    if (planar == INT32_MAX_VAL) return INT32_MAX_VAL;
    int32_t c = dz * dz;
    return c < INT32_MAX_VAL - planar ? planar + c : INT32_MAX_VAL;
}

inline constexpr int32_t squared_distance(int32_t px, int32_t py, int32_t x, int32_t y) noexcept {
    return guarded_sum_of_squares(wrap_sub(x, px), wrap_sub(y, py));
}

inline int32_t guarded_distance(int32_t dx, int32_t dy) noexcept {
    int32_t sum = guarded_sum_of_squares(dx, dy);
    return sum == INT32_MAX_VAL ? SATURATED_DISTANCE : isqrt(sum);
}

inline int32_t normalize(Vec2i& v, int32_t scale) noexcept {
    int32_t length = guarded_distance(v.x, v.y);
    if (length != 0) {
        v.x = div(wrap_mul(v.x, scale), length);
        v.y = div(wrap_mul(v.y, scale), length);
    }
    return length;
}

inline constexpr int32_t approx_distance(int32_t dx, int32_t dy) noexcept {
    int32_t a = java_abs(dx);
    int32_t b = java_abs(dy);
    int32_t low = a < b ? a : b;
    int32_t high = a < b ? b : a;
    return wrap_add(high, wrap_mul(low, 53) >> 7);
}

inline constexpr int32_t sine1024(int32_t degrees) noexcept {
    int32_t angle = floor_mod(degrees, 360);
    int32_t half_turn = angle >= 180 ? angle - 180 : angle;
    int32_t lookup = half_turn < (180 - half_turn) ? half_turn : (180 - half_turn);
    int32_t val = trig::sine(lookup);
    return angle >= 180 ? -val : val;
}

inline constexpr void rotate1024(Vec2i& v, int32_t degrees) noexcept {
    int32_t c = sine1024(wrap_add(degrees, 90));
    int32_t s = sine1024(degrees);
    int32_t nx = wrap_sub(wrap_mul(c, v.x), wrap_mul(s, v.y));
    int32_t ny = wrap_add(wrap_mul(s, v.x), wrap_mul(c, v.y));
    v.x = wrap_add(nx, nx < 0 ? 1023 : 0) >> 10;
    v.y = wrap_add(ny, ny < 0 ? 1023 : 0) >> 10;
}

inline constexpr int32_t atan_ratio(int32_t numerator, int32_t denominator) noexcept {
    int32_t shifted = static_cast<int32_t>(static_cast<uint32_t>(numerator) << 7);
    return trig::atan(div(shifted, denominator));
}

inline constexpr int32_t angle_of_vector(int32_t x, int32_t y) noexcept {
    if ((x | y) == 0) return 0;
    if (x >= 1 && y >= 0) {
        return y < x ? atan_ratio(y, x) : 90 - atan_ratio(x, y);
    }
    int32_t ax = java_abs(x);
    if (x <= 0 && y >= 1) {
        return ax < y ? atan_ratio(ax, y) + 90 : 180 - atan_ratio(y, ax);
    }
    int32_t ay = java_abs(y);
    if (x < 0 && y <= 0) {
        if (ay < ax) return atan_ratio(ay, ax) + 180;
        return y == 0 ? 0 : 270 - atan_ratio(ax, ay);
    }
    if (ax < ay) return atan_ratio(ax, ay) + 270;
    if (x == 0) return 0;
    int32_t deg = atan_ratio(ay, ax);
    int32_t wrapped = 360 - deg;
    if (wrapped == 360) return 0;
    return wrapped < 0 ? wrapped + 360 : wrapped;
}

} // namespace fixed

// ============================================================================
// BattleRandom (exact 32-bit xorshift: shifts 13, 17(arith), 5)
// ============================================================================
struct BattleRandom {
    int32_t state = 0;

    constexpr explicit BattleRandom(int32_t seed = 0) noexcept : state(seed) {}

    constexpr int32_t next(int32_t range) noexcept {
        if (range < 1) return 0;
        uint32_t u = (state == 0) ? 0xFFFFFFFFu : static_cast<uint32_t>(state);
        u ^= (u << 13);
        int32_t s = static_cast<int32_t>(u);
        s ^= (s >> 17);  // arithmetic shift right
        u = static_cast<uint32_t>(s);
        u ^= (u << 5);
        s = static_cast<int32_t>(u);
        state = s;
        uint32_t mag = (s < 0) ? (0u - static_cast<uint32_t>(s)) : static_cast<uint32_t>(s);
        return static_cast<int32_t>(mag % static_cast<uint32_t>(range));
    }
};

} // namespace crsim
