#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace ninfer::models::qwen4_exp {

// Masks reserved rows of an FP32 logits plane [rows, columns] to -inf: row r stays when
// valid[r] != 0. Used by the DFlash2 draft-vocabulary shortlist so candidate_topk never selects
// an unused context-row slot.
void dflash_vocab_mask_rows(float* logits, const std::int32_t* valid, std::int32_t rows,
                            std::int32_t columns, cudaStream_t stream);

// Copies `count` stored rows of `src` (each `row_bytes`, a multiple of 16) selected by the device
// I32 ids `row_ids` into `dst` consecutively, on `stream`.
void dflash_vocab_gather_rows(void* dst, const void* src, const std::int32_t* row_ids,
                              std::int32_t count, std::size_t row_bytes, cudaStream_t stream);

} // namespace ninfer::models::qwen4_exp
