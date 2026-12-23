#pragma once

#include "core/os.h"
#include "kernels/common/expert_types.h"

namespace seppia::models::packed_spill {
using kernels::ExpertFormat;

constexpr bool supported(ExpertFormat f) noexcept {
    return f == ExpertFormat::q5_k || f == ExpertFormat::q6_k || f == ExpertFormat::q8_0;
}

inline bool available() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    const auto cpu = os::probe_cpu_features();
    return cpu.has_avx2 && cpu.has_fma && cpu.has_f16c;
#else
    return false;
#endif
}

constexpr std::size_t row_bytes(ExpertFormat f, int cols) noexcept {
    if (cols <= 0 || cols % 32) return 0;
    const auto blocks = static_cast<std::size_t>(cols / 32);
    if (f == ExpertFormat::mxfp4) return blocks * 17;
    if (f == ExpertFormat::q8_0) return blocks * 34;
    if (cols % 256) return 0;
    if (f == ExpertFormat::q5_k) return blocks / 8 * 176;
    if (f == ExpertFormat::q6_k) return blocks / 8 * 210;
    return 0;
}

constexpr bool valid(const kernels::Expert& ex, const kernels::MoeShape& s,
                     std::size_t gu, std::size_t down) noexcept {
    if (ex.w13_layout != kernels::ExpertLayout::row_major ||
        ex.w2_layout != kernels::ExpertLayout::row_major) return false;
    if (ex.w13_format == ExpertFormat::mxfp4 && ex.w2_format == ExpertFormat::mxfp4) return true;
    return supported(ex.w13_format) && supported(ex.w2_format) && gu && down &&
           gu == row_bytes(ex.w13_format, s.hidden) * kernels::w13_rows(ex.gate_up, s.inter) &&
           down == row_bytes(ex.w2_format, s.inter) * s.hidden;
}
}  // namespace seppia::models::packed_spill

namespace seppia::models::detail {
void packed_matvec_avx2(kernels::ExpertFormat fmt, const uint8_t* base, int begin, int end,
                        int cols, const float* x, int nt, float* y, int stride) noexcept;
}
