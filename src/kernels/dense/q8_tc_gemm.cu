#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/format_predicates.h"
#include "kernels/dense/dense.h"
#include "kernels/dense/q8_tc_device.cuh"

namespace seppia::kernels::dense {

bool supports_q8_tc_gemm_shape(const weights::Dense& w, const gpu::Facts& facts) noexcept {
    return kernels::supports_q8_tc_gemm_shape(w, facts);
}

bool supports_q8_tc_gemm(const weights::Dense& w, int m, const gpu::Facts& facts) noexcept {
    return m > k_small_gemm_max_m && supports_q8_tc_gemm_shape(w, facts);
}

void quantize_act_q8_tc(const void* x_bf16, int m, int k, int8_t* out_i8, float* out_d,
                        Stream stream) {
    SEPPIA_CHECK(m >= 0 && k > 0 && (k % 32) == 0, "dense::quantize_act_q8_tc: invalid shape");
    if (m == 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && out_i8 != nullptr && out_d != nullptr,
                 "dense::quantize_act_q8_tc: null pointer");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(x_bf16) & 15u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(out_i8) & 7u) == 0u,
                 "dense::quantize_act_q8_tc: misaligned activation pointers");
    const int64_t total_blocks = static_cast<int64_t>(m) * (k / 32);
    const unsigned grid = static_cast<unsigned>((total_blocks + 63) / 64);
    quantize_act_q8_tc_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(x_bf16), total_blocks, out_i8, out_d);
    CUDA_CHECK(cudaGetLastError());
}

void q8_tc_gemm(const Q8TcGemm& args, const gpu::Facts& facts, Stream stream) {
    SEPPIA_CHECK(args.w != nullptr && args.m >= 0, "dense::q8_tc_gemm: invalid arguments");
    if (args.m == 0) return;
    SEPPIA_CHECK(args.m >= 1 && supports_q8_tc_gemm_shape(*args.w, facts),
                 "dense::q8_tc_gemm: unsupported weight or device");
    SEPPIA_CHECK(args.x_i8 != nullptr && args.x_d != nullptr && args.y_bf16 != nullptr &&
                     args.ldy >= args.w->rows,
                 "dense::q8_tc_gemm: null pointer or invalid ldy");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(args.x_i8) & 15u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(args.x_d) & 7u) == 0u,
                 "dense::q8_tc_gemm: misaligned activation pointers");

    const int m = args.m;
    const int n = args.w->rows;
    const int k = args.w->cols;
    const int grid_m = (m + 127) / 128;
    const int grid_n = (n + 63) / 64;
    const unsigned grid = static_cast<unsigned>(grid_m * grid_n);
    constexpr std::size_t k_smem_bytes = 41472u;
    const bool split_w = (args.w->scales != nullptr);
    const auto* x_i8 = static_cast<const uint8_t*>(args.x_i8);
    const auto* w_data = static_cast<const uint8_t*>(args.w->data);
    const auto* w_scales = static_cast<const uint16_t*>(args.w->scales);
    auto* y_bf16 = static_cast<uint16_t*>(args.y_bf16);

    dispatch_bool(split_w, [&](auto split_c) {
        constexpr bool k_sp = std::decay_t<decltype(split_c)>::value;
        q8_tc_gemm_bf16_kernel<k_sp><<<grid, 256, k_smem_bytes, stream>>>(
            x_i8, args.x_d, w_data, w_scales, y_bf16, args.ldy, m, n, k);
    });
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::dense
