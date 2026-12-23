#pragma once

#include "core/cuda_check.h"
#include "core/os.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <locale>
#include <cstring>
#include <vector>

namespace seppia::models::qwen4 {

inline void trace_sm75_rows(const void* src, int rows, int cols, int start, int layer,
                            const char* stage, cudaStream_t stream) {
    static const auto path = env::str("SEPPIA_SM75_TRACE");
    if (path.empty() || rows <= 0 || cols <= 0) return;
    cudaStreamCaptureStatus capture{};
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) return;
    std::vector<uint16_t> bits(static_cast<std::size_t>(rows) * cols);
    CUDA_CHECK(cudaMemcpyAsync(bits.data(), src, bits.size() * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);
    std::ofstream file(os::path_from_utf8(path), std::ios::app);
    file.imbue(std::locale::classic());
    file << std::setprecision(9);
    if (!file) return;
    for (int r = 0; r < rows; ++r) {
        double sum = 0;
        float peak = 0;
        int bad = 0;
        for (int j = 0; j < cols; ++j) {
            uint32_t u = static_cast<uint32_t>(bits[static_cast<std::size_t>(r) * cols + j]) << 16;
            if ((u & 0x7f800000u) == 0x7f800000u) {
                ++bad;
                continue;
            }
            float x;
            std::memcpy(&x, &u, sizeof(x));
            sum += static_cast<double>(x) * x;
            if (std::abs(x) > peak) peak = std::abs(x);
        }
        file << start + r << ',' << layer << ',' << stage << ',' << std::sqrt(sum / cols)
             << ',' << peak << ',' << bad << '\n';
    }
}

}  // namespace seppia::models::qwen4
