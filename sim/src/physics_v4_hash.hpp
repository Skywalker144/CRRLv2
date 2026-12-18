// SHA-256 of the native little-endian wire arrays. Used during table load/export only.
// The compression loop uses unsigned arithmetic as specified by FIPS 180-4, section 6.2.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace physics_v4 {
inline void sha256(const void* data, size_t size, uint8_t out[32]) noexcept {
    constexpr uint32_t k[] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t state[] = {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
                        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
    auto rotate = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    auto compress = [&](const uint8_t* block) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            const auto* p = block + 4*i;
            w[i] = (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t x = w[i-15], y = w[i-2];
            w[i] = w[i-16] + (rotate(x,7) ^ rotate(x,18) ^ (x >> 3))
                 + w[i-7] + (rotate(y,17) ^ rotate(y,19) ^ (y >> 10));
        }
        uint32_t a=state[0], b=state[1], c=state[2], d=state[3],
                 e=state[4], f=state[5], g=state[6], h=state[7];
        for (int i = 0; i < 64; ++i) {
            const auto u = h + (rotate(e,6) ^ rotate(e,11) ^ rotate(e,25))
                         + ((e & f) ^ (~e & g)) + k[i] + w[i];
            const auto v = (rotate(a,2) ^ rotate(a,13) ^ rotate(a,22)) + ((a & b) ^ (a & c) ^ (b & c));
            h=g; g=f; f=e; e=d+u; d=c; c=b; b=a; a=u+v;
        }
        state[0]+=a; state[1]+=b; state[2]+=c; state[3]+=d;
        state[4]+=e; state[5]+=f; state[6]+=g; state[7]+=h;
    };
    const auto bits = uint64_t(size) * 8;
    const auto* p = static_cast<const uint8_t*>(data);
    while (size >= 64) { compress(p); p += 64; size -= 64; }
    uint8_t last[128]{};
    if (size) std::memcpy(last, p, size);
    last[size] = 0x80;
    const int n = size < 56 ? 64 : 128;
    for (int i = 0; i < 8; ++i) last[n-1-i] = uint8_t(bits >> (8*i));
    compress(last);
    if (n == 128) compress(last+64);
    for (int i = 0; i < 32; ++i) out[i] = uint8_t(state[i/4] >> (24 - 8*(i%4)));
}

// Hash the frozen column specifications and overrides, independent of the build path.
// Range digests are UTF-8 with LF and a trailing LF. Vocabulary = three <i4 arrays
// in card, ability, support order. Tensors themselves have independent content hashes.
inline constexpr char wire_schema[] =
    "cr_kata_v2_actor_v42|4.2|LE|3712u32|104x64bf16|2048x64f32|516x24f32|L11|"
    "V4_INTERFACE_CONTRACT_V41.md:42-460=b5ff4f4464865a18d1a19541f1ee35d911a67a7bd42d443f4d0be40c3de8ff30|"
    "PREBUILD_FINAL_REVIEW_GPT63.md:87-197=06e53cab39de2a10a005ab513335fa31207517974872d8a944fccf9ecf2b5383|"
    "crtb=9bfbf96d4932b721360edccfac6dbaeeb1ab6c1c31c12595a81c977bb491608d|"
    "vocab=ffc590b5f9a3e7788b7702a1db6c87757c61fe48ca4414ada83a469beb557468|"
    "projection=8d96851992114f23b88dbbbe76bc25063e4ea1a349521d0c0f3a29ff8a7e6e47";

inline void schema_sha256(uint8_t out[32]) noexcept {
    sha256(wire_schema, sizeof(wire_schema) - 1, out);
}

inline bool matches_hash(const void* data, size_t n, const char* hex) noexcept {
    constexpr char alphabet[] = "0123456789abcdef";
    uint8_t got[32];
    sha256(data, n, got);
    for (int i = 0; i < 32; ++i)
        if (hex[2*i] != alphabet[got[i] >> 4] || hex[2*i+1] != alphabet[got[i] & 15]) return false;
    return true;
}
} // namespace physics_v4
