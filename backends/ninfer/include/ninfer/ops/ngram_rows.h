#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstdint>

namespace ninfer::ops {

// Stored row encodings of the Qwen3.8-Flash-Next n-gram table (one row is one hash head's slice of
// the embedding; the slice is 160 wide for Flash-Next and 128 wide for Qwen4-35B-A3B).
enum class NgramRowFormat : std::uint8_t {
    // `row_width` BF16 values, `row_width * 2` bytes: the checkpoint's own encoding (reference and
    // oracle).
    Bf16,
    // `row_width` FP8 E4M3 codes followed by one FP16 scale, `row_width + 2` bytes: value =
    // e4m3(code) * scale.
    Fp8E4M3RowScale,
    // ggml IQ4_NL blocks of 32 values, 18 bytes each (an FP16 scale d and 16 bytes of nibbles):
    // value i = d * kvalues_iq4nl[nibble i] with the low nibbles of the 16 bytes for values 0..15
    // and their high nibbles for 16..31 (a GGUF `per_layer_token_embd` row, byte for byte).
    Iq4Nl,
    // ggml Q8_0 blocks of 32 values, 34 bytes each (an FP16 scale d and 32 signed codes q): value
    // i = d * q_i, exact in FP32 (a GGUF `per_layer_token_embd` row, byte for byte).
    Q8_0,
};

// Bytes of one stored row of `format`, `row_width` values wide. IQ4_NL and Q8_0 need a multiple
// of 32.
[[nodiscard]] std::uint32_t ngram_row_bytes(NgramRowFormat format, std::int32_t row_width);

/**
 * Decodes staged n-gram rows into the PLE embedding. `rows` is U8 [row_bytes, heads * tokens],
 * the rows of token t in head order at columns t * heads .. t * heads + heads - 1, as the hash
 * addressed them; `embedding` is BF16 [heads * row_width, tokens], head h of token t at
 * [h * row_width, h * row_width + row_width). The oracle decodes each stored row exactly (an FP8
 * code times its FP16 scale in FP64, a Q8_0 code times its FP16 scale in FP32) and the output is
 * compared after its BF16 store: BF16 rows are copied bit-exactly, FP8, IQ4_NL and Q8_0 rows round
 * once to nearest even. No workspace or state.
 */
void ngram_embed_rows(const Tensor& rows, NgramRowFormat format, std::int32_t row_width,
                      std::int32_t heads, Tensor& embedding, cudaStream_t stream);

} // namespace ninfer::ops
