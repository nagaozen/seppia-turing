#ifdef SEPPIA_PROBE_DISPATCH
#include "kernels/dense/dense.h"
#include <cuda_runtime.h>
#else
#include "kernels/dense/q8_tc_device.cuh"
#endif

#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

void check(cudaError_t e, int line) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at line %d: %s\n", line, cudaGetErrorString(e));
        std::exit(1);
    }
}

#define Q8_CHECK(expr) check((expr), __LINE__)

template <class T>
struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { Q8_CHECK(cudaMalloc(&p, n * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { Q8_CHECK(cudaFree(p)); }
    void upload(const std::vector<T>& v) {
        Q8_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
};

uint16_t bf(float x) {
    const auto u = std::bit_cast<uint32_t>(x);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

int activation(int r, int i) {
    if ((r + i / 32) % 11 == 0) return 0;
    if (i % 32 == 0) return r % 2 ? -127 : 127;
    return ((r + 13) * (i + 7) + i * i) % 43 - 21;
}

int weight(int c, int i) {
    return ((c + 5) * (i + 3) + 7 * i * i) % 79 - 39;
}

template <bool split>
bool run(int m, int n, int k, int ld) {
    using namespace seppia::kernels::dense;
    const int blocks = k / 32;
    std::vector<uint16_t> x(m * k), scales(n * blocks), out(m * ld, 0xdead);
    std::vector<uint8_t> w(n * blocks * (split ? 32 : 34));
    for (int r = 0; r < m; ++r) {
        for (int i = 0; i < k; ++i) x[r * k + i] = bf(static_cast<float>(activation(r, i)));
    }
    for (int c = 0; c < n; ++c) {
        for (int b = 0; b < blocks; ++b) {
            const int index = c * blocks + b;
            scales[index] = (c + b) % 2 ? 0x3800 : 0x3c00;
            auto* dst = w.data() + index * (split ? 32 : 34);
            if (!split) {
                std::memcpy(dst, &scales[index], 2);
                dst += 2;
            }
            for (int j = 0; j < 32; ++j) dst[j] = static_cast<uint8_t>(weight(c, 32 * b + j));
        }
    }

    Buffer<uint16_t> input(x.size()), scale(scales.size()), y(out.size());
    Buffer<int8_t> quant(x.size());
    Buffer<float> dx(m * blocks);
    Buffer<uint8_t> data(w.size());
    input.upload(x);
    scale.upload(scales);
    data.upload(w);
    y.upload(out);
#ifdef SEPPIA_PROBE_DISPATCH
    cudaDeviceProp prop{};
    Q8_CHECK(cudaGetDeviceProperties(&prop, 0));
    seppia::gpu::Facts facts{};
    facts.cc_major = prop.major;
    facts.cc_minor = prop.minor;
    seppia::weights::Dense wdesc{};
    wdesc.data = data.p;
    wdesc.scales = split ? scale.p : nullptr;
    wdesc.format = seppia::weights::DenseFormat::q8_0;
    wdesc.rows = n;
    wdesc.cols = k;
    auto older = facts;
    older.cc_major = 7;
    older.cc_minor = 0;
    auto invalid = wdesc;
    invalid.cols -= 1;
    if (!supports_q8_tc_gemm_shape(wdesc, facts) ||
        supports_q8_tc_gemm_shape(wdesc, older) || supports_q8_tc_gemm_shape(invalid, facts) ||
        supports_q8_tc_gemm(wdesc, m, facts) != (m > k_small_gemm_max_m)) {
        std::fprintf(stderr, "Unexpected Q8 eligibility for m=%d n=%d k=%d\n", m, n, k);
        return false;
    }
    quantize_act_q8_tc(input.p, m, k, quant.p, dx.p, nullptr);
    q8_tc_gemm(Q8TcGemm{quant.p, dx.p, &wdesc, y.p, ld, m}, facts, nullptr);
#else
    quantize_act_q8_tc_kernel<<<(m * blocks + 63) / 64, 256>>>(input.p, m * blocks, quant.p, dx.p);
    Q8_CHECK(cudaGetLastError());
    const int grid = ((m + 127) / 128) * ((n + 63) / 64);
    q8_tc_gemm_bf16_kernel<split><<<grid, 256, 41472>>>(
        reinterpret_cast<const uint8_t*>(quant.p), dx.p, data.p, split ? scale.p : nullptr,
        y.p, ld, m, n, k);
    Q8_CHECK(cudaGetLastError());
#endif
    Q8_CHECK(cudaMemcpy(out.data(), y.p, out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < ld; ++c) {
            float sum = 0;
            if (c < n) {
                for (int i = 0; i < k; ++i) {
                    sum += activation(r, i) * weight(c, i) * ((c + i / 32) % 2 ? 0.5f : 1.f);
                }
            }
            const unsigned expected = c < n ? bf(sum) : 0xdeadu;
            const unsigned actual = out[r * ld + c];
            if (expected != actual) {
                std::fprintf(stderr, "split=%d m=%d n=%d k=%d [%d,%d] expected %04x got %04x\n",
                             int(split), m, n, k, r, c, expected, actual);
                return false;
            }
        }
    }
    std::printf("PASS %s m=%d n=%d k=%d ld=%d\n", split ? "split" : "packed", m, n, k, ld);
    return true;
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    Q8_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("%s sm_%d%d\n", prop.name, prop.major, prop.minor);
    for (const auto& shape : {std::array<int, 4>{128, 64, 256, 64},
                              std::array<int, 4>{129, 67, 320, 73},
                              std::array<int, 4>{17, 128, 2048, 128}}) {
        const auto [m, n, k, ld] = shape;
        if (!run<true>(m, n, k, ld) || !run<false>(m, n, k, ld)) return 2;
    }
#ifdef SEPPIA_PROBE_DISPATCH
    std::puts("PASS: 6 Q8 wrapper cases and eligibility checks");
#else
    std::puts("PASS: 6 Q8 GEMM cases");
#endif
}
