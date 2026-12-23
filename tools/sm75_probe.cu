#include "kernels/common/mma.cuh"

#include <cuda_fp16.h>
#include <cstdio>

using namespace seppia::kernels;

__host__ __device__ int value(int row, int k, int salt) {
    return ((row + 3) * (k + salt) + k * k + salt) % 17 - 8;
}

__device__ uint32_t pack(int row, int k, int salt, int mode) {
    uint32_t bits = 0;
    const int count = mode == 0 ? 4 : 2;
    for (int i = 0; i < count; ++i) {
        const int v = value(row, k + i, salt);
        uint32_t x = static_cast<uint8_t>(v);
        if (mode == 1) x = __half_as_ushort(__float2half_rn(static_cast<float>(v)));
        if (mode == 2) x = __float_as_uint(static_cast<float>(v)) >> 16;
        bits |= x << (i * (32 / count));
    }
    return bits;
}

__global__ void probe(int* result, const uint8_t* src) {
    const int lane = threadIdx.x;
    const int row = lane / 4;
    const int pair = lane % 4;
    for (int mode = 0; mode < 3; ++mode) {
        const int stride = mode == 0 ? 4 : 2;
        uint32_t a[4], b[2];
        for (int i = 0; i < 4; ++i) {
            a[i] = pack(row + 8 * (i % 2), (pair + 4 * (i / 2)) * stride, 3, mode);
        }
        for (int i = 0; i < 2; ++i) b[i] = pack(row, (pair + 4 * i) * stride, 7, mode);
        int32_t d[4] = {11, -2, 5, 9};
        float f[4] = {11, -2, 5, 9};
        if (mode == 0) mma_m16n8k32_s8(d, a, b);
        if (mode == 1) mma_m16n8k16_f16(f, a, b);
        if (mode == 2) mma_m16n8k16_bf16(f, a, b);
        for (int i = 0; i < 4; ++i) {
            const int index = (row + 8 * (i / 2)) * 8 + pair * 2 + i % 2;
            result[128 * mode + index] = mode == 0 ? d[i] :
                (f[i] == static_cast<float>(static_cast<int>(f[i])) ? static_cast<int>(f[i]) : -99999);
        }
    }
    __shared__ uint4 tile[32];
    auto* dst = reinterpret_cast<uint8_t*>(&tile[lane]);
    cp_async16(dst, src, lane % 17);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
    const auto* peer = reinterpret_cast<const uint8_t*>(&tile[31 - lane]);
    for (int i = 0; i < 16; ++i) result[384 + (31 - lane) * 16 + i] = peer[i];
}

#define CHECK(call) do { const auto e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); return 1; } } while (0)

int main() {
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("%s sm_%d%d\n", prop.name, prop.major, prop.minor);
    int out[896]{};
    uint8_t input[16]{};
    for (int i = 0; i < 16; ++i) input[i] = static_cast<uint8_t>(i + 1);
    int* device = nullptr;
    uint8_t* src = nullptr;
    CHECK(cudaMalloc(&device, sizeof(out)));
    CHECK(cudaMalloc(&src, sizeof(input)));
    CHECK(cudaMemcpy(src, input, sizeof(input), cudaMemcpyHostToDevice));
    probe<<<1, 32>>>(device, src);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(out, device, sizeof(out), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(src));
    CHECK(cudaFree(device));
    const int bias[4] = {11, -2, 5, 9};
    for (int i = 0; i < 896; ++i) {
        const int row = (i % 128) / 8;
        const int col = i % 8;
        int expected = bias[(row / 8) * 2 + col % 2];
        if (i < 384) {
            for (int k = 0; k < (i < 128 ? 32 : 16); ++k) {
                expected += value(row, k, 3) * value(col, k, 7);
            }
        } else {
            expected = i % 16 < ((i - 384) / 16) % 17 ? input[i % 16] : 0;
        }
        if (out[i] != expected) {
            std::fprintf(stderr, "Mismatch at %d: %d vs %d\n", i, out[i], expected);
            return 2;
        }
    }
    std::puts("PASS: 384 MMA outputs and 512 shared bytes");
}
