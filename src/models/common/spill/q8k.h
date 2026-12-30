#pragma once

#include <immintrin.h>
#include <algorithm>
#include <cfloat>
#include <cstddef>
#include <cstdint>

namespace seppia::models::detail::q8k {
namespace {

inline float packed_half(const uint8_t* p) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(p[0] | (p[1] << 8))));
}

struct BlockQ8_K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};
static_assert(sizeof(BlockQ8_K) == 292);

inline void decode_k4_scale_min(int j, const uint8_t* scales, uint8_t& sc, uint8_t& m) noexcept {
    if (j < 4) {
        sc = static_cast<uint8_t>(scales[j] & 63u);
        m = static_cast<uint8_t>(scales[j + 4] & 63u);
    } else {
        sc = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

inline int32_t hsum_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

inline int32_t hsum_epi32_128(__m128i s) noexcept {
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

inline __m256i dpbusd(__m256i acc, __m256i u, __m256i x) noexcept {
    const __m256i pairs = _mm256_maddubs_epi16(u, x);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
}

inline int32_t dp32_u8_s8(__m256i u, __m256i x) noexcept {
    return hsum_epi32(dpbusd(_mm256_setzero_si256(), u, x));
}

inline float dot_q5_k(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const float d = packed_half(blk);
    const float dmin = packed_half(blk + 2);
    const uint8_t* scales = blk + 4;
    const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16));
    const uint8_t* qs = blk + 48;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m10 = _mm256_set1_epi8(0x10);
    int32_t sum_d = 0;
    int32_t sum_m = 0;
    for (int p = 0; p < 4; ++p) {
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + p * 32));
        const int sub0 = 2 * p;
        const int sub1 = sub0 + 1;
        const __m256i b0 = _mm256_set1_epi8(static_cast<char>(1u << sub0));
        const __m256i b1 = _mm256_set1_epi8(static_cast<char>(1u << sub1));
        const __m256i h0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, b0), b0), m10);
        const __m256i h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, b1), b1), m10);
        const __m256i u0 = _mm256_or_si256(_mm256_and_si256(q, m0f), h0);
        const __m256i u1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), m0f), h1);
        uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
        decode_k4_scale_min(sub0, scales, sc0, mn0);
        decode_k4_scale_min(sub1, scales, sc1, mn1);
        const __m256i x0 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + sub0 * 32));
        const __m256i x1 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + sub1 * 32));
        sum_d += static_cast<int32_t>(sc0) * dp32_u8_s8(u0, x0) +
                 static_cast<int32_t>(sc1) * dp32_u8_s8(u1, x1);
        sum_m += static_cast<int32_t>(mn0) *
                     (static_cast<int32_t>(xb.bsums[2 * sub0]) +
                      static_cast<int32_t>(xb.bsums[2 * sub0 + 1])) +
                 static_cast<int32_t>(mn1) *
                     (static_cast<int32_t>(xb.bsums[2 * sub1]) +
                      static_cast<int32_t>(xb.bsums[2 * sub1 + 1]));
    }
    return xb.d * (d * static_cast<float>(sum_d) - dmin * static_cast<float>(sum_m));
}

inline float dot_q6_k(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const uint8_t* ql_base = blk;
    const uint8_t* qh_base = blk + 128;
    const auto* scales = reinterpret_cast<const int8_t*>(blk + 192);
    const float d = packed_half(blk + 208);
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    int32_t sumi = 0;
    for (int half = 0; half < 2; ++half) {
        const __m256i ql0 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql_base + half * 64));
        const __m256i ql1 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql_base + half * 64 + 32));
        const __m256i qh =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh_base + half * 32));
        const __m256i u[4] = {
            _mm256_or_si256(_mm256_and_si256(ql0, m0f),
                            _mm256_and_si256(_mm256_slli_epi16(qh, 4), m30)),
            _mm256_or_si256(_mm256_and_si256(ql1, m0f),
                            _mm256_and_si256(_mm256_slli_epi16(qh, 2), m30)),
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f),
                            _mm256_and_si256(qh, m30)),
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f),
                            _mm256_and_si256(_mm256_srli_epi16(qh, 2), m30)),
        };
        for (int q_idx = 0; q_idx < 4; ++q_idx) {
            const int sub = 4 * half + q_idx;
            const int is = 2 * sub;
            const __m256i x =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + sub * 32));
            const __m256i dp = dpbusd(_mm256_setzero_si256(), u[q_idx], x);
            const int32_t dp0 = hsum_epi32_128(_mm256_castsi256_si128(dp)) -
                                32 * static_cast<int32_t>(xb.bsums[is]);
            const int32_t dp1 = hsum_epi32_128(_mm256_extracti128_si256(dp, 1)) -
                                32 * static_cast<int32_t>(xb.bsums[is + 1]);
            sumi += static_cast<int32_t>(scales[is]) * dp0 +
                    static_cast<int32_t>(scales[is + 1]) * dp1;
        }
    }
    return d * xb.d * static_cast<float>(sumi);
}

inline void quantize(const float* x, BlockQ8_K& out) noexcept {
    __m256 peak = _mm256_setzero_ps();
    for (int i = 0; i < 256; i += 8) {
        const auto v = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), _mm256_loadu_ps(x + i));
        if (_mm256_movemask_ps(_mm256_cmp_ps(v, _mm256_set1_ps(FLT_MAX), _CMP_NLE_UQ))) {
            out = {};
            return;
        }
        peak = _mm256_max_ps(peak, v);
    }
    auto m = _mm_max_ps(_mm256_castps256_ps128(peak), _mm256_extractf128_ps(peak, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    const float a = _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55)));
    if (a < 1e-30f) {
        out = {};
        return;
    }
    out.d = a / 127.0f;
    const auto scale = _mm256_set1_ps(127.0f / a);
    for (int i = 0; i < 256; i += 16) {
        const auto lo = _mm256_cvtps_epi32(_mm256_mul_ps(scale, _mm256_loadu_ps(x + i)));
        const auto hi = _mm256_cvtps_epi32(_mm256_mul_ps(scale, _mm256_loadu_ps(x + i + 8)));
        const auto q = _mm256_permute4x64_epi64(_mm256_packs_epi32(lo, hi), 0xd8);
        const auto bytes = _mm_packs_epi16(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out.qs + i), bytes);
        out.bsums[i / 16] = static_cast<int16_t>(hsum_epi32(_mm256_madd_epi16(q, _mm256_set1_epi16(1))));
    }
}

template<bool Q5>
void rows(const uint8_t* base, int begin, int end, int cols, const float* x,
          int nt, float* y, int stride) noexcept {
    constexpr int bytes = Q5 ? 176 : 210;
    constexpr int tile = 8;
    const int blocks = cols / 256;
    BlockQ8_K xb[tile];
    for (int t = 0; t < nt; ++t) {
        for (int k = 0; k < blocks; k += tile) {
            const int n = std::min(tile, blocks - k);
            for (int b = 0; b < n; ++b) quantize(x + t * cols + (k + b) * 256, xb[b]);
            for (int r = begin; r < end; r += 4) {
                const int nr = std::min(4, end - r);
                float sum[4]{};
                for (int b = 0; b < n; ++b) {
                    for (int j = 0; j < nr; ++j) {
                        const auto* w = base + (static_cast<std::size_t>(r + j) * blocks + k + b) * bytes;
                        sum[j] += Q5 ? dot_q5_k(w, xb[b]) : dot_q6_k(w, xb[b]);
                    }
                }
                for (int j = 0; j < nr; ++j) {
                    float& dst = y[t * stride + r - begin + j];
                    dst = k ? dst + sum[j] : sum[j];
                }
            }
        }
    }
}

}  // namespace
}  // namespace seppia::models::detail::q8k
