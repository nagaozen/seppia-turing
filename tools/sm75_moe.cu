#include "kernels/moe/cache.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace moe = seppia::kernels::moe;
namespace cache = seppia::kernels::moe::cache;

namespace {

constexpr int experts = 256;
constexpr int slots = 8;
constexpr int stride = 4096 + 48;
using Selection = std::array<int32_t, slots>;

void check(cudaError_t e, int line) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error on line %d: %s\n", line, cudaGetErrorString(e));
        std::exit(1);
    }
}

#define MOE_CHECK(call) check((call), __LINE__)

template <class T>
struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { MOE_CHECK(cudaMalloc(&p, n * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { MOE_CHECK(cudaFree(p)); }
    void read(T* dst, size_t n) const {
        MOE_CHECK(cudaMemcpy(dst, p, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
};

struct Source {
    std::byte* host = nullptr;
    std::byte* mapped = nullptr;
    Source() {
        MOE_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&host), experts * stride, cudaHostAllocMapped));
        MOE_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped), host, 0));
        for (int e = 0; e < experts; ++e) {
            for (int j = 0; j < stride; ++j) {
                host[e * stride + j] = std::byte((e * 37 + j % 251) & 255);
            }
        }
    }
    Source(const Source&) = delete;
    Source& operator=(const Source&) = delete;
    ~Source() { MOE_CHECK(cudaFreeHost(host)); }
};

bool validate(const Selection& want, const Selection& ids, const float* weights,
              const Selection& locations, const std::byte* pool, const std::byte* source) {
    double denom = 0;
    for (int i = 0; i < slots; ++i) denom += std::exp(-0.25 * i);
    bool seen[slots]{};
    for (int i = 0; i < slots; ++i) {
        int rank = 0;
        while (rank < slots && want[rank] != ids[i]) ++rank;
        if (rank == slots || seen[rank]) return false;
        seen[rank] = true;
        const double ref = std::exp(-0.25 * rank) / denom;
        if (!std::isfinite(weights[i]) || std::abs(weights[i] - ref) > 1e-5) return false;
        if (locations[i] < 0 || locations[i] >= slots) return false;
        if (std::memcmp(pool + locations[i] * stride, source + ids[i] * stride, stride)) return false;
    }
    return true;
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    MOE_CHECK(cudaGetDeviceProperties(&prop, 0));
    Source source;
    Buffer<std::byte> pool(slots * stride), metadata(cache::bytes(experts, slots));
    Buffer<float> logits(experts), weights(slots);
    Buffer<int32_t> ids(slots), locations(slots);
    auto table = cache::bind(metadata.p, experts, slots);
    table.planes[0] = cache::Plane{source.mapped, pool.p, stride};
    table.plane_count = 1;
    cache::seed(table, nullptr);
    moe::Shape shape{};
    shape.hidden = 2048;
    shape.inter = 512;
    shape.experts = experts;
    shape.top_k = slots;
    const Selection steps[] = {
        {7, 2, 6, 0, 1, 5, 3, 4},
        {255, 17, 31, 63, 127, 128, 191, 224},
        {224, 191, 128, 127, 63, 31, 17, 255},
        {255, 17, 31, 63, 0, 1, 2, 3},
        {7, 6, 5, 4, 3, 2, 1, 0}
    };
    std::vector<std::byte> data(slots * stride);
    unsigned long long hits = 0, misses = 0;
    Selection previous{0, 1, 2, 3, 4, 5, 6, 7};
    int step = 0;
    for (const auto& want : steps) {
        std::array<float, experts> scores{};
        scores.fill(-32.0f);
        for (int i = 0; i < slots; ++i) {
            scores[want[i]] = -0.25f * i;
            bool hit = false;
            for (int id : previous) hit |= want[i] == id;
            if (hit) ++hits;
            else ++misses;
        }
        previous = want;
        MOE_CHECK(cudaMemcpy(logits.p, scores.data(), sizeof(scores), cudaMemcpyHostToDevice));
        moe::topk(logits.p, nullptr, 1, ids.p, weights.p, nullptr, nullptr, shape,
                  seppia::RouterScore::softmax);
        cache::remap(table, ids.p, slots, locations.p, nullptr);
        cache::fill(table, prop.multiProcessorCount, nullptr);
        Selection chosen{}, mapped{};
        float w[slots]{};
        cache::Stats stats{};
        ids.read(chosen.data(), slots);
        locations.read(mapped.data(), slots);
        weights.read(w, slots);
        pool.read(data.data(), data.size());
        MOE_CHECK(cudaMemcpy(&stats, table.stats, sizeof(stats), cudaMemcpyDeviceToHost));
        ++step;
        if (stats.hits != hits || stats.misses != misses ||
            !validate(want, chosen, w, mapped, data.data(), source.host)) {
            std::fprintf(stderr, "Step %d hits=%llu/%llu misses=%llu/%llu\n",
                         step, stats.hits, hits, stats.misses, misses);
            for (int i = 0; i < slots; ++i) {
                std::fprintf(stderr, "expert=%d weight=%g slot=%d\n", chosen[i], w[i], mapped[i]);
            }
            return 2;
        }
    }
    std::printf("PASS: MoE top-8 routing and mapped cache, %llu hits, %llu misses\n", hits, misses);
}
