#pragma once
#include "kernels/common/expert_types.h"
#include <bit>
#include <vector>

namespace sm75_fixture {
using F = seppia::kernels::ExpertFormat;
inline uint16_t bf(float f) {
    const auto u = std::bit_cast<uint32_t>(f);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float fp(uint16_t b) { return std::bit_cast<float>(uint32_t(b) << 16); }
inline float round_b(float x) { return fp(bf(x)); }

// Derive the reference from the GGUF bytes, independently of device unpacking.
// d = 2^-14, dmin = 2^-10. Vary every packed field, including high bits.
struct Matrix {
    std::vector<uint8_t> bytes;
    std::vector<float> decoded;
    Matrix(F fmt, int rows, int cols) {
        const int stride = fmt == F::q5_k ? 176 : fmt == F::q6_k ? 210 : 8 * 34;
        const int blocks = rows * cols / 256;
        bytes.resize(blocks * stride);
        decoded.resize(rows * cols);
        uint32_t rng = 12345;
        for (auto& b : bytes) {
            rng = 1664525u * rng + 1013904223u;
            b = static_cast<uint8_t>(rng >> 24);
        }
        for (int i = 0; i < blocks; ++i) {
            auto* p = bytes.data() + i * stride;
            auto* y = decoded.data() + i * 256;
            if (fmt == F::q8_0) {
                // Eight packed 34-byte blocks. Alternate signs and scales across
                // aligned and 2-byte-offset blocks, including negative codes.
                for (int b = 0; b < 8; ++b) {
                    auto* block = p + 34*b;
                    block[0] = 0;
                    block[1] = static_cast<uint8_t>(0x10 + 4*(b % 3) + (b % 2)*128);
                    const float d = (b % 2 ? -1.f : 1.f) * (1 << (b % 3)) / 2048.f;
                    for (int j = 0; j < 32; ++j)
                        y[32*b + j] = d * std::bit_cast<int8_t>(block[2 + j]);
                }
            } else if (fmt == F::q5_k) {
                p[0] = p[2] = 0;
                p[1] = 4;
                p[3] = 20;
                const auto* s = p + 4;
                for (int j = 0; j < 256; ++j) {
                    const int g = j / 32;
                    const int sc = g < 4 ? s[g] & 63 : (s[g+4] & 15) + 16 * (s[g-4] >> 6);
                    const int mn = g < 4 ? s[g+4] & 63 : (s[g+4] >> 4) + 16 * (s[g] >> 6);
                    const int lo = (p[48 + (g/2)*32 + j%32] >> (4*(g%2))) & 15;
                    const int hi = (p[16 + j%32] >> g) & 1;
                    y[j] = static_cast<float>(sc * (lo + 16*hi) - 16*mn) / 16384;
                }
            } else {
                p[208] = 0;
                p[209] = 4;
                for (int j = 0; j < 256; ++j) {
                    const int half = j / 128, g = (j / 32) % 4;
                    const int lo = (p[half*64 + j%64] >> (4*(g/2))) & 15;
                    const int hi = (p[128 + half*32 + j%32] >> (2*g)) & 3;
                    const int sc = std::bit_cast<int8_t>(p[192 + j/16]);
                    y[j] = static_cast<float>(sc * (lo + 16*hi - 32)) / 16384;
                }
            }
        }
    }
};

}  // namespace sm75_fixture
