#include "models/qwen4_exp/dflash_vocab.h"

#include "core/device.h"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::models::qwen4_exp {
namespace {

__global__ void mask_rows_kernel(float* logits, const std::int32_t* valid, std::int32_t rows,
                                 std::int32_t columns) {
    const std::int64_t total = std::int64_t(rows) * columns;
    for (std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        const std::int32_t row = static_cast<std::int32_t>(i / columns);
        if (valid[row] == 0) { logits[i] = -CUDART_INF_F; }
    }
}

__global__ void gather_rows_kernel(uint4* dst, const uint4* src,
                                   const std::int32_t* row_ids, std::int32_t count,
                                   std::size_t words) {
    const std::size_t total = std::size_t(count) * words;
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += std::size_t(gridDim.x) * blockDim.x) {
        const std::size_t row = i / words;
        const std::size_t word = i % words;
        dst[i] = src[std::size_t(row_ids[row]) * words + word];
    }
}

} // namespace

void dflash_vocab_mask_rows(float* logits, const std::int32_t* valid, std::int32_t rows,
                            std::int32_t columns, cudaStream_t stream) {
    if (rows <= 0 || columns <= 0 || logits == nullptr || valid == nullptr) {
        throw std::invalid_argument("dflash_vocab_mask_rows: invalid geometry");
    }
    const std::int64_t total = std::int64_t(rows) * columns;
    const std::int32_t blocks = static_cast<std::int32_t>(
        std::min<std::int64_t>((total + 255) / 256, 65535));
    mask_rows_kernel<<<blocks, 256, 0, stream>>>(logits, valid, rows, columns);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_vocab_gather_rows(void* dst, const void* src, const std::int32_t* row_ids,
                              std::int32_t count, std::size_t row_bytes, cudaStream_t stream) {
    if (count <= 0 || row_bytes == 0 || row_bytes % 16 != 0 || dst == nullptr || src == nullptr ||
        row_ids == nullptr) {
        throw std::invalid_argument("dflash_vocab_gather_rows: invalid geometry");
    }
    const std::size_t words = row_bytes / 16;
    const std::size_t total = std::size_t(count) * words;
    const std::int32_t blocks = static_cast<std::int32_t>(
        std::min<std::size_t>((total + 255) / 256, 65535));
    gather_rows_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<uint4*>(dst), static_cast<const uint4*>(src), row_ids, count, words);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::qwen4_exp
