#include "kernels/attn/gqa_qsa.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace seppia::kernels::attn::detail {

void launch_gqa_prefill_sparse(const GqaPrefill&, bool, int, int, int, int, int, float, cudaStream_t) {
    std::fputs("Unexpected sparse attention dispatch\n", stderr);
    std::abort();
}

bool try_gqa_prefill_seal_unpack(const GqaPrefill&, int, int, int, float, cudaStream_t) {
    std::fputs("Unexpected sealed attention dispatch\n", stderr);
    std::abort();
}

}  // namespace seppia::kernels::attn::detail

namespace {

constexpr int heads = 16;
constexpr int groups = 2;
constexpr int width = 256;
using Data = std::vector<uint16_t>;

void check(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error on line %d: %s\n", line, cudaGetErrorString(status));
        std::exit(1);
    }
}

#define GQA_CHECK(call) check((call), __LINE__)

struct Device {
    uint16_t* p = nullptr;
    explicit Device(const Data& x) {
        GQA_CHECK(cudaMalloc(&p, x.size() * sizeof(uint16_t)));
        GQA_CHECK(cudaMemcpy(p, x.data(), x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { GQA_CHECK(cudaFree(p)); }
};

float read_bf(uint16_t x) {
    return std::bit_cast<float>(uint32_t(x) << 16);
}

Data inputs(int count, uint32_t seed) {
    Data x(count);
    for (auto& b : x) {
        seed = seed * 1664525u + 1013904223u;
        const float value = (int(seed >> 27) - 16) / 16.0f;
        b = static_cast<uint16_t>(std::bit_cast<uint32_t>(value) >> 16);
    }
    return x;
}

Data reference(const Data& q, const Data& k, const Data& v, int tokens, int pos) {
    Data expected(q.size());
    std::vector<double> scores(tokens + pos);
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < heads; ++h) {
            const int row = (t * heads + h) * width;
            const int group = h / (heads / groups);
            const int count = pos + t + 1;
            for (int j = 0; j < count; ++j) {
                double dot = 0;
                for (int d = 0; d < width; ++d) {
                    dot += read_bf(q[row + d]) * read_bf(k[(j * groups + group) * width + d]);
                }
                scores[j] = dot / std::sqrt(double(width));
            }
            const double peak = *std::max_element(scores.begin(), scores.begin() + count);
            double sum = 0;
            for (int j = 0; j < count; ++j) {
                scores[j] = std::exp(scores[j] - peak);
                sum += scores[j];
            }
            for (int d = 0; d < width; ++d) {
                double value = 0;
                for (int j = 0; j < count; ++j) {
                    value += scores[j] * read_bf(v[(j * groups + group) * width + d]);
                }
                const auto bits = std::bit_cast<uint32_t>(float(value / sum));
                expected[row + d] = uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
            }
        }
    }
    return expected;
}

bool run(int tokens, int pos) {
    const auto q = inputs(tokens * heads * width, 17);
    const auto k = inputs((tokens + pos) * groups * width, 23);
    const auto v = inputs((tokens + pos) * groups * width, 43);
    const auto expected = reference(q, k, v, tokens, pos);
    Data out(q.size(), 0x7fc0u);
    Device dq(q), dk(k), dv(v), result(out);
    seppia::kernels::attn::GqaPrefill args{};
    args.q = dq.p;
    args.k_cache = dk.p;
    args.v_cache = dv.p;
    args.tokens = tokens;
    args.pos0 = pos;
    args.out = result.p;
    args.shape = {heads, groups, width};
    args.cc = 75;
    seppia::kernels::attn::gqa_prefill(args, nullptr);
    GQA_CHECK(cudaGetLastError());
    GQA_CHECK(cudaMemcpy(out.data(), result.p, out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    float worst = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        const float delta = std::abs(read_bf(out[i]) - read_bf(expected[i]));
        if (!std::isfinite(delta) || delta > 0.008f) {
            std::fprintf(stderr, "tokens=%d pos=%d index=%zu expected=%g actual=%g\n",
                         tokens, pos, i, read_bf(expected[i]), read_bf(out[i]));
            return false;
        }
        worst = std::max(worst, delta);
    }
    std::printf("PASS BF16 prefill tokens=%d pos=%d outputs=%zu max_abs=%g\n",
                tokens, pos, out.size(), worst);
    return true;
}

}  // namespace

int main() {
    return run(1, 0) && run(33, 0) && run(9, 61) ? 0 : 2;
}
