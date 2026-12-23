#include "sm75_matrix.h"
// Exercise production quantization, routed gate/up and scattered down on SM75.
#include "kernels/moe/moe.h"
#include "core/cuda_check.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
namespace k = seppia::kernels;
namespace m = k::moe;
using F = k::ExpertFormat;
using G = k::GateUpLayout;
constexpr int H = 2048, I = 512;

template<class T> struct Buffer {
    T* p = nullptr;
    Buffer(size_t n, std::nullptr_t) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)));
    }
    explicit Buffer(size_t n) : Buffer(n, nullptr) {
        CUDA_CHECK(cudaMemset(p, 0xff, n * sizeof(T)));
    }
    explicit Buffer(const std::vector<T>& v) : Buffer(v.size(), nullptr) {
        CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
};

using namespace sm75_fixture;

void check(m::LaunchPolicy policy, F fmt, bool up, G layout, int tr, bool soft) {
    const int rows = tr == 32 ? 32 : 52;
    const int cut = tr == 32 ? 1 : 35;
    const int cols = up ? H : I, width = up ? I : H;
    const int ne = up ? 2 * I : H;
    m::Shape shape{H, I, 2, 1, soft};
    if (!m::wgemm_q8_supported(fmt, layout, up, policy, shape))
        throw std::runtime_error("SM75 K-quant dispatch unavailable. Check SEPPIA_SM75_MOE_BF16.");
    Matrix matrix(fmt, 2 * ne, cols);
    std::vector<uint16_t> x(rows * cols);
    std::vector<int32_t> token(rows), dst(rows);
    for (int r = 0; r < rows; ++r) {
        token[r] = (r * 7 + 3) % rows;
        dst[r] = rows - r - 1;
        for (int j = 0; j < cols; ++j) {
            // Amax 127 * scale makes quantize_q8 exact. Include an all-zero row.
            const int v = j % 32 == 0 ? 127 : (j * 71 + r * 43 + j/32) % 255 - 127;
            const float scale = (j/32 + r) % 2 ? 1.f/128 : 1.f/256;
            x[r * cols + j] = bf(r == 0 ? 0.f : v * scale);
        }
    }
    Buffer<uint8_t> weights(matrix.bytes);
    Buffer<uint16_t> input(x), output(rows * width);
    Buffer<int8_t> codes(x.size());
    Buffer<float> scales(x.size() / 16);
    Buffer<int32_t> tokens(token), dest(dst), nt(std::vector<int32_t>{2});
    Buffer<m::TileDesc> tiles(std::vector<m::TileDesc>{{1, 0, cut, 0}, {0, cut, rows-cut, 0}});
    m::RouteWork work{};
    work.tiles_n = nt.p;
    work.tiles = tiles.p;
    work.pair_token = tokens.p;
    work.pair_dst = dest.p;
    work.tile_rows = tr;
    work.max_tiles = 2;
    work.shape = shape;
    k::Expert ex{};
    ex.gate_up = layout;
    ex.w13_format = ex.w2_format = fmt;
    ex.w13 = ex.w2 = weights.p;
    m::quantize_q8(input.p, rows, cols, codes.p, scales.p, nullptr);
    const auto fn = up ? m::wgemm_gate_up_q8 : m::wgemm_down_q8;
    fn(ex, codes.p, scales.p, rows, work, output.p, policy, nullptr);
    std::vector<uint16_t> out(rows * width);
    CUDA_CHECK(cudaMemcpy(out.data(), output.p, out.size()*sizeof(uint16_t), cudaMemcpyDeviceToHost));
    double error = 0, norm = 0;
    for (int r = 0; r < rows; ++r) {
        auto dot = [&](int n) {
            const auto* w = matrix.decoded.data() + ((r < cut ? ne : 0) + n) * cols;
            const auto* a = x.data() + (up ? token[r] : r) * cols;
            double sum = 0;
            for (int j = 0; j < cols; ++j) sum += static_cast<double>(fp(a[j])) * w[j];
            return round_b(static_cast<float>(sum));
        };
        for (int n = 0; n < width; ++n) {
            float ref;
            if (up) {
                const float g = dot(layout == G::split ? n : 2*n);
                const float u = dot(layout == G::split ? n+I : 2*n+1);
                const float sig = 1.f / (1.f + std::exp(-g));
                ref = round_b(soft ? (4.f * std::tanh(g*.25f) * sig) * (25.f * std::tanh(u*.04f))
                                   : g * sig * u);
            } else {
                ref = dot(n);
            }
            const float got = fp(out[(up ? r : dst[r]) * width + n]);
            const double diff = got - ref;
            if (!std::isfinite(got) || std::abs(diff) > 0.002 + 0.02 * std::abs(ref)) {
                std::fprintf(stderr, "Mismatch row=%d col=%d got=%g ref=%g\n", r, n, got, ref);
                throw std::runtime_error("SM75 K-quant result mismatch");
            }
            error += diff * diff;
            norm += static_cast<double>(ref) * ref;
        }
    }
    const double rel = std::sqrt(error / norm);
    if (!(rel < .004)) throw std::runtime_error("SM75 K-quant relative L2 error");
    std::printf("PASS %s %s tile=%d rows=%d relative L2=%g\n",
                fmt == F::q5_k ? "Q5_K" : fmt == F::q6_k ? "Q6_K" : "Q8_0",
                up ? (layout == G::split ? "split" : "interleaved") : "down", tr, rows, rel);
}

}  // namespace

int main() try {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    m::LaunchPolicy p{};
    p.cc = prop.major * 10 + prop.minor;
    p.sms = prop.multiProcessorCount;
    p.smem_block_optin_bytes = static_cast<int>(prop.sharedMemPerBlockOptin);
    if (p.cc != 75) throw std::runtime_error("Select an SM75 device");
    const m::Shape qwen{H, I, 256, 8, false};
    auto limited = p;
    limited.smem_block_optin_bytes = 24576;  // Does not cover the tile header.
    auto small_q8 = p;
    small_q8.smem_block_optin_bytes = 28672;
    auto older = p;
    older.cc = 70;
    auto ampere = p;
    ampere.cc = 80;
    if (m::wgemm_q8_supported(F::q4_k, G::split, true, p, qwen) ||
        m::wgemm_q8_supported(F::q6_k, G::nongated, true, p, qwen) ||
        m::wgemm_q8_supported(F::q5_k, G::split, true, limited, qwen) ||
        m::wgemm_q8_supported(F::q8_0, G::split, true, small_q8, qwen) ||
        m::wgemm_q8_supported(F::q6_k, G::split, true, older, qwen) ||
        !m::wgemm_q8_supported(F::q5_k, G::split, true, ampere, qwen))
        throw std::runtime_error("Unexpected K-quant dispatch boundary");
    for (F fmt : {F::q5_k, F::q6_k, F::q8_0}) {
        check(p, fmt, true, G::split, 32, false);
        check(p, fmt, true, G::interleaved, 128, true);
        check(p, fmt, false, G::interleaved, 32, false);
        check(p, fmt, false, G::interleaved, 128, false);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Error: %s\n", e.what());
    return 1;
}
