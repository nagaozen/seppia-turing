#include "kernels/moe/kquant_down_codec.cuh"

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace seppia::kernels::moe::detail {

void launch_quantize_q8_mma_u4(const uint16_t*, int, int, uint32_t*, float2*, bool, cudaStream_t) {
    std::fputs("Unexpected multi-token MMA dispatch\n", stderr);
    std::abort();
}

}  // namespace seppia::kernels::moe::detail

namespace {

constexpr int h = 2048;
constexpr int mid = 512;
constexpr int n = 8;
constexpr int32_t order[n] = {7, 1, 5, 2, 0, 6, 3, 4};
constexpr float mix[n] = {1, 2, 3, 4, 5, 6, 7, 4};
constexpr int lut[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};

struct Block {
    uint16_t d = 0x0400;
    uint16_t hi = 0;
    uint8_t lo[4]{};
    uint8_t q[128]{};
};
static_assert(sizeof(Block) == 136);

uint16_t bf(float f) {
    const auto u = std::bit_cast<uint32_t>(f);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float read_bf(uint16_t u) { return std::bit_cast<float>(uint32_t(u) << 16); }
float rounded(float f) { return read_bf(bf(f)); }

std::vector<Block> make_weights(int rows, int cols) {
    std::vector<Block> result(n * rows * (cols / 256));
    uint32_t state = rows;
    for (auto& b : result) {
        for (int j = 0; j < 8; ++j) {
            state = state * 1664525u + 1013904223u;
            const unsigned scale = 29 + (state >> 29);
            b.hi |= uint16_t((scale >> 4) << (2 * j));
            b.lo[j / 2] |= uint8_t((scale & 15) << (4 * (j % 2)));
        }
        for (auto& q : b.q) {
            state = state * 1664525u + 1013904223u;
            q = uint8_t(state >> 24);
        }
    }
    return result;
}

std::vector<uint16_t> inputs(int count) {
    std::vector<uint16_t> x(count);
    for (int i = 0; i < count; ++i) {
        const int value = i % 32 == 0 ? ((i & 32) ? -127 : 127) : ((i * 17 + 3) % 41 - 20);
        x[i] = bf(float(value) / 16.f);
    }
    return x;
}

float dot(const Block* row, const uint16_t* x, int cols) {
    int total = 0;
    for (int i = 0; i < cols; ++i) {
        const Block& b = row[i / 256];
        const int j = (i / 32) % 8;
        const int scale = ((b.lo[j / 2] >> (4 * (j % 2))) & 15) +
                          16 * ((b.hi >> (2 * j)) & 3) - 32;
        const int code = (b.q[j * 16 + i % 16] >> (4 * ((i / 16) % 2))) & 15;
        total += int(read_bf(x[i]) * 16.f) * scale * lut[code];
    }
    return rounded(float(total) / 262144.f);
}

float up_ref(const Block* w, const uint16_t* x, int slot, int col) {
    const auto* gate = w + (order[slot] * 2 * mid + 2 * col) * (h / 256);
    const float g = dot(gate, x, h);
    const float u = dot(gate + h / 256, x, h);
    return rounded((g / (1.f + std::exp(-g))) * u);
}

float down_ref(const Block* w, const uint16_t* x, int col) {
    float acc = 0;
    for (int i = 0; i < n; ++i) {
        const auto* row = w + (order[i] * h + col) * (mid / 256);
        acc += dot(row, x + i * mid, mid) * (mix[i] / 32.f);
    }
    return rounded(acc);
}

void check(cudaError_t e, int line) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA line %d: %s\n", line, cudaGetErrorString(e));
        std::exit(1);
    }
}
#define IQ_CHECK(call) check((call), __LINE__)

template <class T>
struct Device {
    T* p = nullptr;
    explicit Device(const std::vector<T>& v) {
        IQ_CHECK(cudaMalloc(&p, v.size() * sizeof(T)));
        IQ_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    void read(std::vector<T>& v) {
        IQ_CHECK(cudaMemcpy(v.data(), p, v.size() * sizeof(T), cudaMemcpyDeviceToHost));
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { IQ_CHECK(cudaFree(p)); }
};

__global__ void probe_fma(float2* out) {
    const int i = static_cast<int>(threadIdx.x) - 128;
    const auto a = __floats2bfloat162_rn(float(i), float(1 - i));
    const auto b = __floats2bfloat162_rn(1.0078125f, -0.99609375f);
    const auto c = __floats2bfloat162_rn(-0.5f, 0.125f);
    out[threadIdx.x] = __bfloat1622float2(
        seppia::kernels::moe::detail::kquant_bf16_fma2(a, b, c));
}

bool check_fma() {
    std::vector<float2> results(256);
    Device<float2> out(results);
    probe_fma<<<1, 256>>>(out.p);
    IQ_CHECK(cudaGetLastError());
    out.read(results);
    for (int i = -128; i < 128; ++i) {
        const float2 got = results[i + 128];
        const float x = rounded(std::fma(float(i), 1.0078125f, -0.5f));
        const float y = rounded(std::fma(float(1 - i), -0.99609375f, 0.125f));
        if (got.x != x || got.y != y) {
            std::fprintf(stderr, "BF16 pair %d expected (%g,%g) got (%g,%g)\n",
                         i + 128, x, y, got.x, got.y);
            return false;
        }
    }
    std::puts("PASS: 512 BF16 multiply-add outputs");
    return true;
}

}  // namespace

int main() {
    namespace k = seppia::kernels;
    cudaDeviceProp prop{};
    IQ_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (!check_fma()) return 4;
    k::moe::LaunchPolicy policy{};
    policy.cc = prop.major * 10 + prop.minor;
    policy.sms = prop.multiProcessorCount;
    const auto up = make_weights(2 * mid, h);
    const auto down = make_weights(h, mid);
    const auto x = inputs(h);
    const auto act = inputs(n * mid);
    std::vector<float> weights(mix, mix + n);
    for (float& w : weights) w /= 32.f;
    std::vector<uint16_t> y(n * mid, 0x7fc0u);
    std::vector<float> z(h, read_bf(0x7fc0u));
    Device<Block> gu(up), dw(down);
    Device<int32_t> ids(std::vector<int32_t>(order, order + n));
    Device<float> wt(weights), dz(z);
    Device<uint16_t> dx(x), da(act), dy(y);
    k::Expert expert{};
    expert.w13 = gu.p;
    expert.w2 = dw.p;
    expert.w13_format = expert.w2_format = k::ExpertFormat::iq4_xs;
    k::moe::detail::up_kquant(dx.p, 1, ids.p, expert, dy.p, policy, false, false, false, false, nullptr);
    dy.read(y);
    for (int i = 0; i < n * mid; ++i) {
        const float ref = up_ref(up.data(), x.data(), i / mid, i % mid);
        const float got = read_bf(y[i]);
        if (!std::isfinite(got) || std::abs(got - ref) > 0.008f * std::abs(ref) + 1e-7f) {
            std::fprintf(stderr, "IQ4_XS up[%d] expected %g got %g\n", i, ref, got);
            return 2;
        }
    }
    std::puts("PASS: IQ4_XS gate/up and SwiGLU, 4096 outputs");
    k::moe::detail::down_kquant(da.p, 1, ids.p, wt.p, expert, nullptr, nullptr, dz.p,
                                nullptr, nullptr, {}, policy, false, false, false, nullptr);
    dz.read(z);
    for (int i = 0; i < h; ++i) {
        const float ref = down_ref(down.data(), act.data(), i);
        if (z[i] != ref) {
            std::fprintf(stderr, "IQ4_XS down[%d] expected %g got %g\n", i, ref, z[i]);
            return 3;
        }
    }
    std::puts("PASS: IQ4_XS weighted down, 2048 outputs");
}
