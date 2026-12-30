#include "models/common/spill/host.h"
#include "models/common/spill/packed.h"
#include "sm75_matrix.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {
using namespace seppia;
using namespace sm75_fixture;
using G = kernels::GateUpLayout;
constexpr int H = 2048, I = 512;
float dot(const float* w, const float* x, int n) {
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += double(w[i]) * x[i];
    return static_cast<float>(sum);
}

bool integer_mode() {
    return env::flag("SEPPIA_SM75_Q8_K").value_or(false);
}

void round_input(float* x, int n, F format) {
    if (!integer_mode() || format == F::q8_0) return;
    for (int b = 0; b < n; b += 256) {
        float peak = 0;
        for (int i = 0; i < 256; ++i) peak = std::max(peak, std::abs(x[b+i]));
        if (peak == 0) continue;
        for (int i = 0; i < 256; ++i)
            x[b+i] = std::nearbyint(x[b+i] * (127.f / peak)) * (peak / 127.f);
    }
}

#if defined(__x86_64__) || defined(_M_X64)
void check_tail(F f) {
    constexpr int cols = 9 * 256;
    Matrix a(f, 8, cols);
    std::vector<float> x(2 * cols), y(16, -777);
    for (int j = 256; j < cols; ++j) x[j] = ((j * 73) % 317 - 158) / 256.f;
    models::detail::packed_matvec_avx2(f, a.bytes.data(), 2, 7, cols, x.data(), 2, y.data(), 8);
    round_input(x.data(), cols, f);
    for (int i = 0; i < 16; ++i) {
        const float ref = i % 8 >= 5 ? -777.f :
            dot(a.decoded.data() + (2 + i % 8) * cols, x.data() + i / 8 * cols, cols);
        if (!(std::abs(y[i] - ref) <= 1e-5f * (1 + std::abs(ref))))
            throw std::runtime_error("Packed matvec tail or stride mismatch");
    }
}
#endif

void check(models::ExpertPool& pool, F gu, F dn, G layout, int rows) {
    Matrix a(gu, 4 * I, H), b(dn, 2 * H, I);
    kernels::MoeShape shape{H, I, 2, 2, false};
    kernels::Expert ex{};
    ex.w13 = a.bytes.data();
    ex.w2 = b.bytes.data();
    ex.w13_format = gu;
    ex.w2_format = dn;
    ex.gate_up = layout;
    std::vector<int32_t> ids(rows * 2, -1);
    std::vector<float> x(rows * H), out(rows * 2 * H, -777), act(I);
    for (int i = 0; i < rows * H; ++i) x[i] = ((i * 17) % 127 - 63) / 256.f;
    for (int r = 0; r < rows; ++r) ids[r * 2 + r % 2] = 1;
    ids[0] = 0;
    ids[1] = 1;
    auto run = [&] {
        pool.run_layer(ex, shape, a.bytes.size()/2, b.bytes.size()/2, rows, ids, x, out);
    };
    if (models::packed_spill::valid(ex, shape, a.bytes.size()/2 - 1, b.bytes.size()/2))
        throw std::runtime_error("Malformed stride accepted");
    for (bool bad_down : {false, true}) {
        try {
            pool.run_layer(ex, shape, a.bytes.size()/2 - !bad_down, b.bytes.size()/2 - bad_down,
                           rows, ids, x, out);
        } catch (const std::runtime_error& e) {
            if (std::string(e.what()).find("invalid expert format") == std::string::npos) throw;
            continue;
        }
        throw std::runtime_error("Malformed stride accepted by worker pool");
    }
    const std::vector<int32_t> hits(ids.size(), -1);
    pool.run_layer(ex, shape, a.bytes.size()/2, b.bytes.size()/2, rows, hits, x, out);
    for (float v : out) if (v != -777) throw std::runtime_error("All-hit output modified");
    run();
    double err = 0, norm = 0;
    for (int p = 0; p < rows * 2; ++p) {
        if (ids[p] < 0) {
            for (int j = 0; j < H; ++j)
                if (out[p*H+j] != -777) throw std::runtime_error("GPU hit overwritten");
            continue;
        }
        std::vector<float> row(x.begin() + (p/2)*H, x.begin() + (p/2+1)*H);
        round_input(row.data(), H, gu);
        const auto* input = row.data();
        const auto* w = a.decoded.data() + ids[p]*2*I*H;
        for (int j = 0; j < I; ++j) {
            const float g = dot(w + (layout == G::split ? j : 2*j)*H, input, H);
            const float u = dot(w + (layout == G::split ? I+j : 2*j+1)*H, input, H);
            act[j] = round_b(models::eval_up_act_host(kernels::resolve_up_act_mode(layout, shape),
                                                       g, u, 0, 0));
        }
        round_input(act.data(), I, dn);
        for (int j = 0; j < H; ++j) {
            const float ref = dot(b.decoded.data() + (ids[p]*H+j)*I, act.data(), I);
            const double delta = out[p*H+j] - ref;
            err += delta * delta;
            norm += double(ref) * ref;
        }
    }
    const double rel = std::sqrt(err/norm);
    if (!(rel < 0.005)) throw std::runtime_error("CPU expert mismatch, relative L2 " + std::to_string(rel));
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) run();
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count()/20;
    std::printf("PASS %s/%s rows=%d relL2=%.7g %.3f ms/layer (hot)\n",
                gu == F::q5_k ? "Q5_K" : gu == F::q6_k ? "Q6_K" : "Q8_0",
                dn == F::q5_k ? "Q5_K" : dn == F::q6_k ? "Q6_K" : "Q8_0", rows, rel, ms);
}
}

int main() try {
    if (!models::packed_spill::available()) return 77;
    std::printf("K-quant CPU activations %s\n", integer_mode() ? "Q8_K" : "FP32");
#if defined(__x86_64__) || defined(_M_X64)
    for (auto f : {F::q5_k, F::q6_k, F::q8_0}) check_tail(f);
#endif
    models::ExpertPoolPlan plan;
    for (int workers : {5, 8}) {
        plan.worker_count = workers;
        models::ExpertPool pool(plan, H, I, 16, 2);
        for (int n : {1, 9}) {
            check(pool, F::q5_k, F::q6_k, G::split, n);
            check(pool, F::q6_k, F::q5_k, G::interleaved, n);
            check(pool, F::q8_0, F::q5_k, G::split, n);
            check(pool, F::q5_k, F::q8_0, G::interleaved, n);
        }
    }
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
