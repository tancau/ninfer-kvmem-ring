// ninfer::ops - Qwen3.8-Flash-Next MoE experts over GGUF block banks (contract in
// include/ninfer/ops/moe_experts.h). The router's pairs are grouped by expert on the device; the
// gate/up products then run once per active expert over all of its tokens, the down products
// accumulate weighted into a fixed-point plane, and the shared expert takes the same path as a
// one-expert bank that every token selects. Up to sixteen tokens run the vector kernel's MoE
// form (ops/linear/gguf); wider calls over device-resident banks run all three projections through
// the integer tensor-core matrix kernel over the routed pairs, where the block type has one.
#include "ninfer/ops/moe_experts.h"

#include "core/device.h"
#include "core/layout.h"
#include "ops/common/fixed_point.cuh"
#include "ops/common/silu.h"
#include "ops/linear/gguf/gguf_linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

// The text geometry of the call: Qwen3.8-Flash-Next is 2560/640/top-10 and Qwen4-35B-A3B is
// 2048/512/top-8. The expert count stays a separate runtime bound (up to 512).
struct Geometry {
    std::int32_t hidden;
    std::int32_t width;
    std::int32_t top_k;
};
constexpr int kMaxExperts = 512;
// Wider calls over device-resident banks take the matrix kernel.
constexpr int kVectorTokens = 16;

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("moe_experts_gguf: ") + message); }
}

bool shaped(const Tensor& tensor, DType dtype, std::int32_t n0, std::int32_t n1) {
    return tensor.dtype == dtype && tensor.is_contiguous() && tensor.data != nullptr &&
           tensor.ne[0] == n0 && tensor.ne[1] == n1 && tensor.ne[2] == 1 && tensor.ne[3] == 1;
}

// How many of one expert's columns share a pass over its rows, from the average it gets.
int chunk_for(std::int64_t pairs, std::int64_t experts) {
    const std::int64_t average = (pairs + experts - 1) / experts;
    return average >= 6 ? 8 : average >= 3 ? 4 : average >= 2 ? 2 : 1;
}

gguf::MoeTable table(const GgufExpertTable& bank, int rows, int k) {
    require(bank.experts != nullptr && bank.row_bytes > 0, "an expert table is empty");
    return gguf::MoeTable{bank.experts, bank.row_bytes, rows, k};
}

bool fusable(const GgufExpertTable& gate, const GgufExpertTable& up) {
    return gate.format == up.format && gate.row_bytes == up.row_bytes;
}

// out = silu(gate) * up, rounded to BF16, over [pairs][rows] planes: the vector kernels' SiLU
// (ops/common/silu.h), so every path computes the same middle.
__global__ void swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                              __nv_bfloat16* __restrict__ out, std::int64_t count) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    out[i] = __float2bfloat16(portable_silu(gate[i]) * up[i]);
}

// fixed[t][r] += each of token t's pairs' contribution weights[p] * down[p][r] in 2^-32 fixed
// point, rounded per pair as the vector products round it. One thread per (token, row).
__global__ void accumulate_fixed_kernel(const float* __restrict__ down,
                                        const float* __restrict__ weights,
                                        const std::int32_t* __restrict__ ids, int per_token,
                                        int rows, std::int64_t count,
                                        unsigned long long* __restrict__ fixed) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    const std::int64_t t = i / rows, r = i % rows;
    long long sum = 0;
    for (int j = 0; j < per_token; ++j) {
        const std::int64_t p = t * per_token + j;
        if (ids[p] < 0) { continue; } // a pair another stage adds
        sum += fixed_product(down[p * rows + r], weights[p]);
    }
    fixed[i] += static_cast<unsigned long long>(sum);
}

// y[t][r] = the 2^-32 fixed-point sum plus the external products of token t's pairs (each rounded
// per pair as the kernels round theirs). One thread per (token, row).
__global__ void decode_store_kernel(const unsigned long long* __restrict__ fixed,
                                    const float* __restrict__ products,
                                    const std::int32_t* __restrict__ pairs,
                                    const std::int32_t* __restrict__ count,
                                    const float* __restrict__ weights, int hidden,
                                    int per_token, int tokens, float* __restrict__ y) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::int64_t(tokens) * hidden) { return; }
    unsigned long long sum = fixed[i];
    if (products != nullptr) {
        const int t = int(i / hidden), r = int(i % hidden);
        const int n = *count;
        for (int j = 0; j < n; ++j) {
            const int pair = pairs[j];
            if (pair / per_token != t) { continue; }
            sum += static_cast<unsigned long long>(
                fixed_product(products[std::int64_t(j) * hidden + r], weights[pair]));
        }
    }
    y[i] = static_cast<float>(static_cast<double>(static_cast<long long>(sum)) *
                              (1.0 / 4294967296.0));
}

__global__ void store_fixed_kernel(const unsigned long long* __restrict__ fixed,
                                   float* __restrict__ y, std::int64_t count) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    y[i] = static_cast<float>(static_cast<double>(static_cast<long long>(fixed[i])) *
                              (1.0 / 4294967296.0));
}

// fixed[pair's token][r] += weights[pair] * values[i][r] for the listed pairs, rounded per pair
// as the vector products round theirs. One block row per listed pair.
__global__ void add_products_kernel(const float* __restrict__ values,
                                    const std::int32_t* __restrict__ pairs,
                                    const std::int32_t* __restrict__ count, int per_token,
                                    int hidden, const float* __restrict__ weights,
                                    unsigned long long* __restrict__ fixed) {
    const int i = blockIdx.y;
    if (i >= *count) { return; }
    const int pair = pairs[i];
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < hidden; r += gridDim.x * blockDim.x) {
        atomicAdd(fixed + std::int64_t(pair / per_token) * hidden + r,
                  static_cast<unsigned long long>(
                      fixed_product(values[std::int64_t(i) * hidden + r], weights[pair])));
    }
}

struct Plan {
    std::int32_t tokens = 0;
    std::int32_t pairs  = 0;
};

bool matrix_path(std::int32_t tokens, bool device_resident, const GgufExpertTable& table, int rows,
                 int k) {
    return tokens > kVectorTokens && device_resident &&
           gguf::moe_matrix_supported(detail::gguf_type(table.format), rows, k, true);
}

// One bank's pass: the middle of every pair, then its weighted down product into `fixed`.
void run_bank(const Tensor& routing_ids, std::int32_t pairs, std::int32_t experts, int per_token,
              const Geometry& g, const float* pair_weights, const __nv_bfloat16* m,
              const void* activation, std::int32_t tokens, const GgufExpertTable& gate,
              const GgufExpertTable& up, const GgufExpertTable& down, bool device_resident,
              WorkspaceArena& workspace, unsigned long long* fixed, cudaStream_t stream) {
    auto scope           = workspace.scope();
    Tensor routing_bytes = workspace.alloc(
        DType::U8, {static_cast<std::int32_t>(gguf::moe_routing_bytes(experts, pairs))});
    const gguf::MoeRouting routing =
        gguf::moe_sort_routes(static_cast<const std::int32_t*>(routing_ids.data), pairs, experts,
                              routing_bytes.data, stream);
    const int active                = std::min(pairs, experts);
    const int chunk                 = chunk_for(pairs, active);
    Tensor middle                   = workspace.alloc(DType::BF16, {g.width, pairs});
    auto* middle_p                  = static_cast<__nv_bfloat16*>(middle.data);
    const gguf::MoeTable gate_table = table(gate, g.width, g.hidden);
    const gguf::MoeTable up_table   = table(up, g.width, g.hidden);
    if (matrix_path(tokens, device_resident, gate, g.width, g.hidden) &&
        matrix_path(tokens, device_resident, up, g.width, g.hidden)) {
        // Each projection's pairs gathered in routing order and quantized for its schedule; an
        // expert receives at most one pair per token.
        auto planes          = workspace.scope();
        const auto gate_type = detail::gguf_type(gate.format),
                   up_type   = detail::gguf_type(up.format);
        const auto activation_bytes =
            static_cast<std::int32_t>(gguf::moe_matrix_activation_bytes(g.hidden, pairs));
        Tensor gate_x = workspace.alloc(DType::U8, {activation_bytes});
        gguf::quantize_moe_matrix_activation(gate_type, m, g.hidden, routing, pairs, per_token,
                                             gate_x.data, stream);
        Tensor up_x = gate_x;
        if (gguf::matrix_activation_layout(up_type) != gguf::matrix_activation_layout(gate_type)) {
            up_x = workspace.alloc(DType::U8, {activation_bytes});
            gguf::quantize_moe_matrix_activation(up_type, m, g.hidden, routing, pairs, per_token,
                                                 up_x.data, stream);
        }
        Tensor gate_plane = workspace.alloc(DType::FP32, {g.width, pairs});
        Tensor up_plane   = workspace.alloc(DType::FP32, {g.width, pairs});
        gguf::moe_matrix_product(gate_type, gate_table, routing, active, pairs, true, gate_x.data,
                                 static_cast<float*>(gate_plane.data), stream);
        gguf::moe_matrix_product(up_type, up_table, routing, active, pairs, true, up_x.data,
                                 static_cast<float*>(up_plane.data), stream);
        const std::int64_t count = std::int64_t(g.width) * pairs;
        swiglu_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
            static_cast<const float*>(gate_plane.data), static_cast<const float*>(up_plane.data),
            middle_p, count);
        CUDA_CHECK(cudaGetLastError());
    } else if (fusable(gate, up)) {
        gguf::moe_vector_swiglu(detail::gguf_type(gate.format), gate_table, up_table, routing,
                                active, per_token, activation, tokens, middle_p, chunk, stream);
    } else {
        Tensor gate_plane = workspace.alloc(DType::FP32, {g.width, pairs});
        auto* gate_p      = static_cast<float*>(gate_plane.data);
        gguf::moe_vector_product(detail::gguf_type(gate.format), gate_table, routing, active,
                                 per_token, per_token, activation, tokens,
                                 gguf::MoeOutput{.f32 = gate_p}, chunk, stream);
        gguf::moe_vector_product(detail::gguf_type(up.format), up_table, routing, active, per_token,
                                 per_token, activation, tokens,
                                 gguf::MoeOutput{.bf16 = middle_p, .gate = gate_p}, chunk, stream);
    }
    const auto down_type = detail::gguf_type(down.format);
    if (matrix_path(tokens, device_resident, down, g.hidden, g.width)) {
        // The middle in routing order, its width padded to 256-value steps.
        Tensor middle_x = workspace.alloc(
            DType::U8,
            {static_cast<std::int32_t>(gguf::moe_matrix_activation_bytes(g.width, pairs))});
        gguf::quantize_moe_matrix_activation(down_type, middle_p, g.width, routing, pairs, 1,
                                             middle_x.data, stream);
        Tensor down_plane = workspace.alloc(DType::FP32, {g.hidden, pairs});
        auto* down_p      = static_cast<float*>(down_plane.data);
        gguf::moe_matrix_product(down_type, table(down, g.hidden, g.width), routing, active, pairs,
                                 true, middle_x.data, down_p, stream);
        const std::int64_t count = std::int64_t(g.hidden) * tokens;
        accumulate_fixed_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
            down_p, pair_weights, static_cast<const std::int32_t*>(routing_ids.data), per_token,
            g.hidden, count, fixed);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    Tensor middle_q = workspace.alloc(
        DType::U8, {static_cast<std::int32_t>(gguf::vector_activation_bytes(g.width, pairs))});
    gguf::quantize_vector_activation(middle_p, g.width, pairs, nullptr, middle_q.data, stream);
    gguf::moe_vector_product(
        down_type, table(down, g.hidden, g.width), routing, active, 1, per_token, middle_q.data,
        pairs, gguf::MoeOutput{.weighted = fixed, .weights = pair_weights}, chunk, stream);
}

// The routing of a one-expert bank every token selects, laid out as moe_sort_routes lays it out
// (bounds [2], sorted [tokens], active [1], active count): no sort needed.
__global__ void shared_routing_kernel(std::int32_t* __restrict__ base, int tokens) {
    std::int32_t* bounds = base;
    std::int32_t* sorted = bounds + 2;
    std::int32_t* active = sorted + tokens;
    if (threadIdx.x == 0) {
        bounds[0] = 0;
        bounds[1] = tokens;
        active[0] = 0;
        active[1] = 1;
    }
    if (int(threadIdx.x) < tokens) { sorted[threadIdx.x] = int(threadIdx.x); }
}

// run_bank's vector path for the shared expert of up to sixteen tokens, weighted into `fixed`.
// Its allocations stay in the caller's scope: the work may still run on a side stream after the
// call returns.
void run_shared_vector(const float* shared_weights, const void* activation, std::int32_t tokens,
                       const Geometry& g, const GgufMoeWeights& banks, WorkspaceArena& workspace,
                       unsigned long long* fixed, cudaStream_t stream) {
    Tensor routing_bytes = workspace.alloc(
        DType::U8, {static_cast<std::int32_t>(gguf::moe_routing_bytes(1, tokens))});
    auto* base = static_cast<std::int32_t*>(routing_bytes.data);
    shared_routing_kernel<<<1, 32, 0, stream>>>(base, tokens);
    CUDA_CHECK(cudaGetLastError());
    const gguf::MoeRouting routing{base, base + 2, base + 2 + tokens, base + 3 + tokens};
    const int chunk                 = chunk_for(tokens, 1);
    Tensor middle                   = workspace.alloc(DType::BF16, {g.width, tokens});
    auto* middle_p                  = static_cast<__nv_bfloat16*>(middle.data);
    const gguf::MoeTable gate_table = table(banks.shared_gate, g.width, g.hidden);
    const gguf::MoeTable up_table   = table(banks.shared_up, g.width, g.hidden);
    if (fusable(banks.shared_gate, banks.shared_up)) {
        gguf::moe_vector_swiglu(detail::gguf_type(banks.shared_gate.format), gate_table, up_table,
                                routing, 1, 1, activation, tokens, middle_p, chunk, stream);
    } else {
        Tensor gate_plane = workspace.alloc(DType::FP32, {g.width, tokens});
        auto* gate_p      = static_cast<float*>(gate_plane.data);
        gguf::moe_vector_product(detail::gguf_type(banks.shared_gate.format), gate_table, routing,
                                 1, 1, 1, activation, tokens, gguf::MoeOutput{.f32 = gate_p}, chunk,
                                 stream);
        gguf::moe_vector_product(detail::gguf_type(banks.shared_up.format), up_table, routing, 1, 1,
                                 1, activation, tokens,
                                 gguf::MoeOutput{.bf16 = middle_p, .gate = gate_p}, chunk, stream);
    }
    Tensor middle_q = workspace.alloc(
        DType::U8, {static_cast<std::int32_t>(gguf::vector_activation_bytes(g.width, tokens))});
    gguf::quantize_vector_activation(middle_p, g.width, tokens, nullptr, middle_q.data, stream);
    gguf::moe_vector_product(detail::gguf_type(banks.shared_down.format),
                             table(banks.shared_down, g.hidden, g.width), routing, 1, 1, 1,
                             middle_q.data, tokens,
                             gguf::MoeOutput{.weighted = fixed, .weights = shared_weights}, chunk,
                             stream);
}

} // namespace

std::size_t moe_experts_gguf_workspace_bytes(std::int32_t tokens) {
    return moe_experts_gguf_workspace_bytes(tokens, 2560, 640, 10);
}

std::size_t moe_experts_gguf_workspace_bytes(std::int32_t tokens, std::int32_t hidden,
                                             std::int32_t width, std::int32_t top_k) {
    require(tokens > 0 && hidden > 0 && width > 0 && top_k > 0,
            "tokens and geometry must be positive");
    const Geometry g{hidden, width, top_k};
    const std::int32_t pairs = tokens * g.top_k;
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::U8,
                       {static_cast<std::int32_t>(gguf::vector_activation_bytes(g.hidden, tokens))});
    (void)layout.alloc(DType::I64, {g.hidden, tokens});
    (void)layout.alloc(DType::I32, {tokens});
    // The larger of the two banks' passes, which run one after the other in the same scope: the
    // routing and the middle, then gate and up (the vector path's gate plane, or the matrix path's
    // activations and planes, released before the down product), then the down product's input
    // (and the matrix path's output plane).
    (void)layout.alloc(DType::U8,
                       {static_cast<std::int32_t>(gguf::moe_routing_bytes(kMaxExperts, pairs))});
    (void)layout.alloc(DType::BF16, {g.width, pairs});
    {
        auto planes = layout.scope();
        if (tokens > kVectorTokens) {
            const auto activation_bytes =
                static_cast<std::int32_t>(gguf::moe_matrix_activation_bytes(g.hidden, pairs));
            (void)layout.alloc(DType::U8, {activation_bytes});
            (void)layout.alloc(DType::U8, {activation_bytes});
            (void)layout.alloc(DType::FP32, {g.width, pairs});
        }
        (void)layout.alloc(DType::FP32, {g.width, pairs});
    }
    (void)layout.alloc(DType::U8,
                       {static_cast<std::int32_t>(gguf::vector_activation_bytes(g.width, pairs))});
    if (tokens > kVectorTokens) {
        (void)layout.alloc(DType::U8, {static_cast<std::int32_t>(
                                          gguf::moe_matrix_activation_bytes(g.width, pairs))});
        (void)layout.alloc(DType::FP32, {g.hidden, pairs});
    }
    return std::max(layout.peak_bytes(1),
                    moe_experts_gguf_decode_workspace_bytes(tokens, hidden, width, top_k));
}

namespace {
void check_stage_inputs(const Tensor& m, const Tensor& ids, const Tensor& weights,
                        const Geometry& g) {
    const std::int32_t tokens = m.ne[1];
    require(tokens > 0 && shaped(m, DType::BF16, g.hidden, tokens),
            "m must be BF16 [hidden, tokens]");
    require(tokens * g.top_k <= 65535, "too many token/expert pairs per call");
    require(shaped(ids, DType::I32, g.top_k, tokens), "ids must be I32 [top-k, tokens]");
    require(shaped(weights, DType::FP32, g.top_k, tokens),
            "weights must be FP32 [top-k, tokens]");
}
} // namespace

GgufMoeStage moe_experts_gguf_begin(const Tensor& m, WorkspaceArena& workspace,
                                    cudaStream_t stream) {
    const std::int32_t tokens = m.ne[1];
    const std::int32_t hidden = m.ne[0];
    require(tokens > 0 && shaped(m, DType::BF16, hidden, tokens),
            "m must be BF16 [hidden, tokens]");
    GgufMoeStage stage;
    stage.tokens      = tokens;
    stage.hidden      = hidden;
    Tensor activation = workspace.alloc(
        DType::U8, {static_cast<std::int32_t>(gguf::vector_activation_bytes(hidden, tokens))});
    gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(m.data), hidden, tokens,
                                     nullptr, activation.data, stream);
    Tensor fixed = workspace.alloc(DType::I64, {hidden, tokens});
    CUDA_CHECK(cudaMemsetAsync(fixed.data, 0, fixed.bytes(), stream));
    stage.activation = activation.data;
    stage.fixed      = static_cast<unsigned long long*>(fixed.data);
    return stage;
}

void moe_experts_gguf_add(const GgufMoeStage& stage, const Tensor& m, const Tensor& ids,
                          const Tensor& weights, const Tensor* shared,
                          const GgufMoeWeights& banks, WorkspaceArena& workspace,
                          cudaStream_t stream) {
    const Geometry g{banks.hidden, banks.width, ids.ne[0]};
    check_stage_inputs(m, ids, weights, g);
    require(m.ne[1] == stage.tokens && m.ne[0] == stage.hidden && stage.fixed != nullptr,
            "the stage began with other tokens");
    require(banks.experts >= g.top_k && banks.experts <= kMaxExperts,
            "experts must be at least top-k and at most 512");
    const std::int32_t tokens = stage.tokens;
    const auto* m_p           = static_cast<const __nv_bfloat16*>(m.data);
    run_bank(ids, tokens * g.top_k, banks.experts, g.top_k, g,
             static_cast<const float*>(weights.data), m_p, stage.activation, tokens, banks.gate,
             banks.up, banks.down, banks.device_resident, workspace, stage.fixed, stream);
    if (shared != nullptr) {
        require(shared->dtype == DType::FP32 && shared->is_contiguous() &&
                    shared->numel() == tokens,
                "shared must be FP32 [tokens]");
        auto scope        = workspace.scope();
        Tensor shared_ids = workspace.alloc(DType::I32, {tokens});
        CUDA_CHECK(cudaMemsetAsync(shared_ids.data, 0, shared_ids.bytes(), stream));
        run_bank(shared_ids, tokens, 1, 1, g, static_cast<const float*>(shared->data), m_p,
                 stage.activation, tokens, banks.shared_gate, banks.shared_up, banks.shared_down,
                 banks.device_resident, workspace, stage.fixed, stream);
    }
}

void moe_experts_gguf_add_products(const GgufMoeStage& stage, const float* values,
                                   const std::int32_t* pairs, const std::int32_t* count,
                                   std::int32_t max_count, const Tensor& weights,
                                   cudaStream_t stream) {
    const std::int32_t per_token = weights.ne[0];
    require(stage.fixed != nullptr && stage.hidden > 0 && per_token > 0 &&
                max_count >= 0 && max_count <= stage.tokens * per_token,
            "invalid product count");
    if (max_count == 0) { return; }
    add_products_kernel<<<dim3(5, static_cast<unsigned>(max_count)), 512, 0, stream>>>(
        values, pairs, count, per_token, stage.hidden, static_cast<const float*>(weights.data),
        stage.fixed);
    CUDA_CHECK(cudaGetLastError());
}

void moe_experts_gguf_finish(const GgufMoeStage& stage, Tensor& y, cudaStream_t stream) {
    require(stage.fixed != nullptr && shaped(y, DType::FP32, stage.hidden, stage.tokens),
            "y must be FP32 [hidden, tokens]");
    const std::int64_t count = std::int64_t(stage.hidden) * stage.tokens;
    store_fixed_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
        stage.fixed, static_cast<float*>(y.data), count);
    CUDA_CHECK(cudaGetLastError());
}

namespace {
int decode_chunk(std::int32_t tokens) { return tokens <= 1 ? 1 : tokens <= 2 ? 2 : tokens <= 4 ? 4 : 8; }

const std::uint8_t* const* table_of(const GgufExpertTable& table) {
    return reinterpret_cast<const std::uint8_t* const*>(table.experts);
}
} // namespace

namespace {
Geometry geometry_of(const GgufMoeWeights& banks) {
    return Geometry{banks.hidden, banks.width, banks.top_k};
}

bool down_fits(const GgufExpertTable& table, const Geometry& g) {
    return g.width % gguf_block_shape(table.format).elements == 0;
}

// The shared expert takes the fused decode kernels too when its gate and up share a block type
// and its down rows split into whole blocks; otherwise the generic vector path.
bool shared_decodes(const GgufMoeWeights& banks, const Geometry& g) {
    return fusable(banks.shared_gate, banks.shared_up) && down_fits(banks.shared_down, g);
}

// The prepared inputs of a decode call: q8_1 values, (d, sum) and integer sums per 32 values.
std::int32_t prepared_bytes(std::int32_t k, std::int32_t columns) {
    return columns * (k + (k / 32) * std::int32_t(sizeof(half2) + sizeof(int)));
}

struct Prepared {
    std::int8_t* qs;
    half2* ds;
    int* qsum;
};

Prepared prepared_at(void* base, std::int32_t k, std::int32_t columns) {
    auto* qs  = static_cast<std::int8_t*>(base);
    auto* ds  = reinterpret_cast<half2*>(qs + std::size_t(columns) * k);
    auto* sum = reinterpret_cast<int*>(ds + std::size_t(columns) * (k / 32));
    return {qs, ds, sum};
}
} // namespace

bool moe_experts_gguf_decode_supported(const GgufMoeWeights& banks, std::int32_t tokens) {
    return tokens > 0 && tokens <= kVectorTokens && fusable(banks.gate, banks.up) &&
           down_fits(banks.down, geometry_of(banks));
}

std::size_t moe_experts_gguf_decode_workspace_bytes(std::int32_t tokens) {
    return moe_experts_gguf_decode_workspace_bytes(tokens, 2560, 640, 10);
}

std::size_t moe_experts_gguf_decode_workspace_bytes(std::int32_t tokens, std::int32_t hidden,
                                                    std::int32_t width, std::int32_t top_k) {
    const Geometry g{hidden, width, top_k};
    require(tokens > 0 && hidden > 0 && width > 0 && top_k > 0,
            "tokens and geometry must be positive");
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {g.width, tokens * g.top_k});
    (void)layout.alloc(DType::BF16, {g.width, tokens});
    (void)layout.alloc(DType::I64, {g.hidden * tokens + 1});
    (void)layout.alloc(DType::U8, {static_cast<std::int32_t>(sizeof(gguf::MoeDecodeRecord)) *
                                   tokens * g.top_k});
    (void)layout.alloc(DType::U8, {prepared_bytes(g.hidden, tokens)});
    (void)layout.alloc(DType::U8, {prepared_bytes(g.width, tokens * g.top_k)});
    (void)layout.alloc(DType::U8, {prepared_bytes(g.width, tokens)});
    // A shared expert on the generic path: its activation, ids and the bank pass's workspace.
    (void)layout.alloc(DType::U8,
                       {static_cast<std::int32_t>(gguf::vector_activation_bytes(g.hidden, tokens))});
    (void)layout.alloc(DType::I32, {tokens});
    (void)layout.alloc(DType::U8, {static_cast<std::int32_t>(gguf::moe_routing_bytes(1, tokens))});
    (void)layout.alloc(DType::BF16, {g.width, tokens});
    (void)layout.alloc(DType::FP32, {g.width, tokens});
    (void)layout.alloc(DType::U8,
                       {static_cast<std::int32_t>(gguf::vector_activation_bytes(g.width, tokens))});
    return layout.peak_bytes(1);
}

namespace {
// The shared expert of a decode call, weighted into its fixed-point sum: the fused decode kernels
// when its banks allow them, else the generic vector path.
void run_shared(const Tensor& m, const Tensor& shared, const GgufMoeWeights& banks,
                WorkspaceArena& workspace, const GgufMoeDecode& out, int chunk,
                cudaStream_t stream) {
    const std::int32_t tokens = out.tokens;
    const Geometry g{out.hidden, out.width, out.top_k};
    if (!shared_decodes(banks, g)) {
        Tensor activation = workspace.alloc(
            DType::U8, {static_cast<std::int32_t>(gguf::vector_activation_bytes(g.hidden, tokens))});
        gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(m.data), g.hidden,
                                         tokens, nullptr, activation.data, stream);
        run_shared_vector(static_cast<const float*>(shared.data), activation.data, tokens, g,
                          banks, workspace, out.fixed, stream);
        return;
    }
    // The shared expert's up kernel quantizes its middle once per block row into the prepared
    // planes its down kernel reads; the down kernel no longer quantizes the whole middle in every
    // one of its blocks.
    gguf::MoeDecodeUpArgs shared_up;
    shared_up.m         = static_cast<const __nv_bfloat16*>(m.data);
    shared_up.k         = g.hidden;
    shared_up.rows      = g.width;
    shared_up.slots     = tokens;
    shared_up.per_token = 1;
    shared_up.gate      = table_of(banks.shared_gate);
    shared_up.up        = table_of(banks.shared_up);
    shared_up.row_bytes = banks.shared_gate.row_bytes;
    shared_up.middle    = static_cast<__nv_bfloat16*>(out.shared_middle);
    const Prepared shared_middles = prepared_at(out.shared_middles, g.width, tokens);
    shared_up.middle_qs   = shared_middles.qs;
    shared_up.middle_ds   = shared_middles.ds;
    shared_up.middle_qsum = shared_middles.qsum;
    shared_up.middle_transposed =
        gguf::moe_decode_transposed(detail::gguf_type(banks.shared_down.format));
    gguf::moe_decode_up(detail::gguf_type(banks.shared_gate.format), shared_up, chunk, stream);
    gguf::MoeDecodeDownArgs down;
    down.k         = g.width;
    down.rows      = g.hidden;
    down.ids_a     = nullptr;
    down.slots     = tokens;
    down.per_token = 1;
    down.table_a   = table_of(banks.shared_down);
    down.row_bytes = banks.shared_down.row_bytes;
    down.middle    = static_cast<const __nv_bfloat16*>(out.shared_middle);
    down.qs        = shared_middles.qs;
    down.ds        = shared_middles.ds;
    down.qsum      = shared_middles.qsum;
    down.weights   = static_cast<const float*>(shared.data);
    down.fixed     = out.fixed;
    down.tokens    = tokens;
    gguf::moe_decode_down(detail::gguf_type(banks.shared_down.format), down, chunk, stream);
}
} // namespace

GgufMoeDecode moe_experts_gguf_decode_begin(const Tensor& m, const Tensor& ids,
                                            const Tensor& shared, const GgufMoeWeights& banks,
                                            WorkspaceArena& workspace, cudaStream_t stream,
                                            const GgufMoeSide* side) {
    const std::int32_t tokens = m.ne[1];
    const Geometry g{banks.hidden, banks.width, ids.ne[0]};
    if (!(shaped(m, DType::BF16, g.hidden, tokens) && g.top_k == banks.top_k &&
          moe_experts_gguf_decode_supported(banks, tokens))) {
        throw std::invalid_argument(
            "decode form: m " + std::to_string(m.ne[0]) + "x" + std::to_string(tokens) +
            ", hidden " + std::to_string(g.hidden) + ", top_k " + std::to_string(g.top_k) + "/" +
            std::to_string(banks.top_k) + ", width " + std::to_string(g.width) + ", fusable " +
            std::to_string(fusable(banks.gate, banks.up)) + ", down_fits " +
            std::to_string(down_fits(banks.down, g)));
    }
    require(shaped(ids, DType::I32, g.top_k, tokens), "ids must be I32 [top-k, tokens]");
    require(shared.dtype == DType::FP32 && shared.numel() == tokens, "shared must be FP32 [tokens]");
    GgufMoeDecode out;
    out.tokens = tokens;
    out.hidden = g.hidden;
    out.width  = g.width;
    out.top_k  = g.top_k;
    out.middle        = workspace.alloc(DType::BF16, {g.width, tokens * g.top_k}).data;
    out.shared_middle = workspace.alloc(DType::BF16, {g.width, tokens}).data;
    out.fixed = static_cast<unsigned long long*>(workspace.alloc(DType::I64, {g.hidden * tokens + 1}).data);
    out.records = workspace.alloc(DType::U8, {static_cast<std::int32_t>(sizeof(gguf::MoeDecodeRecord)) *
                                              tokens * g.top_k}).data;
    out.inputs  = workspace.alloc(DType::U8, {prepared_bytes(g.hidden, tokens)}).data;
    out.middles = workspace.alloc(DType::U8, {prepared_bytes(g.width, tokens * g.top_k)}).data;
    out.shared_middles = workspace.alloc(DType::U8, {prepared_bytes(g.width, tokens)}).data;
    const int chunk = decode_chunk(tokens);
    // Once for every block: the slots' pairs, the inputs quantized, the sum zeroed.
    const Prepared inputs = prepared_at(out.inputs, g.hidden, tokens);
    gguf::MoeDecodePrepArgs prep;
    prep.m          = static_cast<const __nv_bfloat16*>(m.data);
    prep.k          = g.hidden;
    prep.tokens     = tokens;
    prep.ids        = static_cast<const std::int32_t*>(ids.data);
    prep.slots      = tokens * g.top_k;
    prep.per_token  = g.top_k;
    prep.records    = static_cast<gguf::MoeDecodeRecord*>(out.records);
    prep.qs         = inputs.qs;
    prep.ds         = inputs.ds;
    prep.qsum       = inputs.qsum;
    prep.zero       = out.fixed;
    prep.zero_count = g.hidden * tokens + 1;
    gguf::moe_decode_prep(detail::gguf_type(banks.gate.format), prep, stream);
    const Prepared middles = prepared_at(out.middles, g.width, tokens * g.top_k);
    gguf::MoeDecodeUpArgs up;
    up.m          = static_cast<const __nv_bfloat16*>(m.data);
    up.k          = g.hidden;
    up.rows       = g.width;
    up.ids        = static_cast<const std::int32_t*>(ids.data);
    up.slots      = tokens * g.top_k;
    up.per_token  = g.top_k;
    up.gate       = table_of(banks.gate);
    up.up         = table_of(banks.up);
    up.row_bytes  = banks.gate.row_bytes;
    up.middle     = static_cast<__nv_bfloat16*>(out.middle);
    up.records    = prep.records;
    up.qs         = inputs.qs;
    up.ds         = inputs.ds;
    up.qsum       = inputs.qsum;
    up.middle_qs         = middles.qs;
    up.middle_ds         = middles.ds;
    up.middle_qsum       = middles.qsum;
    up.middle_transposed = gguf::moe_decode_transposed(detail::gguf_type(banks.down.format));
    // The shared expert after the preparation has zeroed the sum, on the side stream when given:
    // it reads only the inputs and adds into the sum, whose integer additions commute.
    cudaStream_t shared_stream = stream;
    if (side != nullptr) {
        CUDA_CHECK(cudaEventRecord(side->fork, stream));
        CUDA_CHECK(cudaStreamWaitEvent(side->stream, side->fork, 0));
        shared_stream = side->stream;
        out.join      = side->join;
    }
    run_shared(m, shared, banks, workspace, out, chunk, shared_stream);
    if (side != nullptr) { CUDA_CHECK(cudaEventRecord(side->join, side->stream)); }
    gguf::moe_decode_up(detail::gguf_type(banks.gate.format), up, chunk, stream);
    return out;
}


void moe_experts_gguf_decode_missing(const GgufMoeDecode& state, const Tensor& m,
                                     const Tensor& ids, const GgufMoeWeights& banks,
                                     cudaStream_t stream) {
    const Geometry g{state.hidden, state.width, state.top_k};
    require(state.fixed != nullptr && shaped(ids, DType::I32, g.top_k, state.tokens),
            "decode form: missing ids must be I32 [top-k, tokens]");
    const Prepared inputs = prepared_at(state.inputs, g.hidden, state.tokens);
    gguf::MoeDecodeUpArgs up;
    up.m         = static_cast<const __nv_bfloat16*>(m.data);
    up.k         = g.hidden;
    up.rows      = g.width;
    up.ids       = static_cast<const std::int32_t*>(ids.data);
    up.slots     = state.tokens * g.top_k;
    up.per_token = g.top_k;
    up.gate      = table_of(banks.gate);
    up.up        = table_of(banks.up);
    up.row_bytes = banks.gate.row_bytes;
    up.middle    = static_cast<__nv_bfloat16*>(state.middle);
    up.qs        = inputs.qs;
    up.ds        = inputs.ds;
    up.qsum      = inputs.qsum;
    // The second stage lists its slots and quantizes their middles.
    const Prepared middles = prepared_at(state.middles, g.width, state.tokens * g.top_k);
    up.middle_qs         = middles.qs;
    up.middle_ds         = middles.ds;
    up.middle_qsum       = middles.qsum;
    up.middle_transposed = gguf::moe_decode_transposed(detail::gguf_type(banks.down.format));
    up.write_records     = static_cast<gguf::MoeDecodeRecord*>(state.records);
    gguf::moe_decode_up(detail::gguf_type(banks.gate.format), up, decode_chunk(state.tokens), stream);
}

void moe_experts_gguf_decode_finish(const GgufMoeDecode& state, const Tensor& ids,
                                    const Tensor* missing_ids, const Tensor& weights,
                                    const GgufMoeWeights& banks, const GgufMoeWeights* missing_banks,
                                    const float* products, const std::int32_t* product_pairs,
                                    const std::int32_t* product_count, Tensor& y,
                                    cudaStream_t stream) {
    const Geometry g{state.hidden, state.width, state.top_k};
    require(state.fixed != nullptr && shaped(y, DType::FP32, g.hidden, state.tokens),
            "y must be FP32 [hidden, tokens]");
    require(shaped(weights, DType::FP32, g.top_k, state.tokens),
            "weights must be FP32 [top-k, tokens]");
    require((missing_ids == nullptr) == (missing_banks == nullptr), "missing ids need their banks");
    // The up launches listed every slot and quantized its pairs' middles.
    const Prepared middles = prepared_at(state.middles, g.width, state.tokens * g.top_k);
    gguf::MoeDecodeDownArgs down;
    down.k         = g.width;
    down.rows      = g.hidden;
    down.ids_a     = static_cast<const std::int32_t*>(ids.data);
    down.ids_b     = missing_ids ? static_cast<const std::int32_t*>(missing_ids->data) : nullptr;
    down.records   = static_cast<const gguf::MoeDecodeRecord*>(state.records);
    down.qs        = middles.qs;
    down.ds        = middles.ds;
    down.qsum      = middles.qsum;
    down.slots     = state.tokens * g.top_k;
    down.per_token = g.top_k;
    down.table_a   = table_of(banks.down);
    down.table_b   = missing_banks ? table_of(missing_banks->down) : nullptr;
    down.row_bytes = banks.down.row_bytes;
    down.middle    = static_cast<const __nv_bfloat16*>(state.middle);
    down.weights   = static_cast<const float*>(weights.data);
    down.fixed     = state.fixed;
    down.tokens    = state.tokens;
    // The store runs as its own launch: one block finishing it serially was the call's tail.
    down.y         = nullptr;
    gguf::moe_decode_down(detail::gguf_type(banks.down.format), down, decode_chunk(state.tokens),
                          stream);
    if (state.join != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, state.join, 0)); }
    const std::int64_t count = std::int64_t(g.hidden) * state.tokens;
    decode_store_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
        state.fixed, products, product_pairs, product_count, static_cast<const float*>(weights.data),
        g.hidden, g.top_k, state.tokens, static_cast<float*>(y.data));
    CUDA_CHECK(cudaGetLastError());
}

void moe_experts_gguf(const Tensor& m, const Tensor& ids, const Tensor& weights,
                      const Tensor& shared, const GgufMoeWeights& banks, WorkspaceArena& workspace,
                      Tensor& y, cudaStream_t stream) {
    const Geometry g{banks.hidden, banks.width, ids.ne[0]};
    check_stage_inputs(m, ids, weights, g);
    require(shaped(y, DType::FP32, g.hidden, m.ne[1]), "y must be FP32 [hidden, tokens]");
    auto scope = workspace.scope();
    if (moe_experts_gguf_decode_supported(banks, m.ne[1])) {
        const auto state = moe_experts_gguf_decode_begin(m, ids, shared, banks, workspace, stream);
        moe_experts_gguf_decode_finish(state, ids, nullptr, weights, banks, nullptr, nullptr,
                                       nullptr, nullptr, y, stream);
        return;
    }
    const auto stage  = moe_experts_gguf_begin(m, workspace, stream);
    moe_experts_gguf_add(stage, m, ids, weights, &shared, banks, workspace, stream);
    moe_experts_gguf_finish(stage, y, stream);
}

} // namespace ninfer::ops
