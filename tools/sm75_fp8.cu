#include "kernels/common/fp8x.cuh"

#include <bit>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

__global__ void convert_pairs(uint32_t* out) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = seppia::kernels::fp8x::e4m3x2_to_bf16x2(i | 0xa55a0000u);
}

uint32_t reference(unsigned x) {
    const unsigned exponent = (x >> 3) & 15u;
    const unsigned fraction = x & 7u;
    const unsigned sign = (x & 128u) << 8;
    if (exponent == 15 && fraction == 7) return sign | 0x7fc0u;
    const float f = exponent == 0 ? std::ldexp(float(fraction), -9)
                                  : std::ldexp(float(8 + fraction), int(exponent) - 10);
    return sign | (std::bit_cast<uint32_t>(f) >> 16);
}

}  // namespace

#define FP8_CHECK(call) do { const auto err = (call); if (err != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(err)); return 1; } } while (0)

int main() {
    cudaDeviceProp prop{};
    FP8_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 7 || prop.minor != 5) {
        std::fprintf(stderr, "Expected SM75, got sm_%d%d\n", prop.major, prop.minor);
        return 1;
    }
    std::vector<uint32_t> host(65536);
    uint32_t* device = nullptr;
    const auto bytes = host.size() * sizeof(uint32_t);
    FP8_CHECK(cudaMalloc(&device, bytes));
    convert_pairs<<<256, 256>>>(device);
    FP8_CHECK(cudaGetLastError());
    FP8_CHECK(cudaMemcpy(host.data(), device, bytes, cudaMemcpyDeviceToHost));
    FP8_CHECK(cudaFree(device));
    for (unsigned i = 0; i < 65536; ++i) {
        const uint32_t expected = reference(i & 255u) | (reference(i >> 8) << 16);
        if (host[i] != expected) {
            std::fprintf(stderr, "pair=%04x expected=%08x actual=%08x\n", i, expected, host[i]);
            return 2;
        }
    }
    std::puts("PASS: 65536 E4M3 pairs converted to BF16");
}
