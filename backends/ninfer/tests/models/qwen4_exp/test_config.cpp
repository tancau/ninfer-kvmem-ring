// parse_text_config on the text config the converter writes for the Qwen3.8-Flash-Next
// checkpoint (tests/fixtures/qwen4_exp/text_config.json, which tests/convert/test_qwen4_exp.py
// holds to tools/convert/qwen4_exp.py), parse_mtp_config on the MTP block's, and their refusals.
#include "models/qwen4_exp/config.h"

#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace ninfer::models::qwen4_exp;
using ninfer::artifact::Json;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

Json fixture() {
    std::ifstream file(std::string(NINFER_SOURCE_DIR) + "/tests/fixtures/qwen4_exp/text_config.json");
    require(file.good(), "fixture missing");
    return Json::parse(file);
}

void expect_refusal(const std::function<void(Json&)>& edit, const std::string& label) {
    Json config = fixture();
    edit(config);
    bool refused = false;
    try {
        (void)parse_text_config(config);
    } catch (const ninfer::artifact::ArtifactError&) { refused = true; }
    require(refused, "not refused: " + label);
}

int run() {
    const TextConfig config = parse_text_config(fixture());
    require(config.num_hidden_layers == 48 && config.layer_types.size() == 48, "48 blocks");
    std::size_t attention = 0;
    for (std::size_t i = 0; i < config.layer_types.size(); ++i) {
        const bool qsa = config.layer_types[i] == MixerKind::SparseAttention;
        require(qsa == (i % 4 == 3), "QSA every fourth block");
        attention += qsa;
    }
    require(attention == 12, "12 QSA blocks");
    require(config.ple_layers == std::vector<std::uint32_t>{1}, "PLE before block 1");
    require(config.eos_token_id == 248044 && !config.tie_word_embeddings, "EOS, untied head");
    require(config.indexer_block_budget() == 512, "512 selected blocks");
    require(config.ngram_heads() == 16, "16 n-gram heads");
    const NgramHashConstants constants = derive_ngram_hash_constants(config.ngram);
    require(constants.rows == 320001536ULL, "n-gram table rows");

    // A 3..5 source slice starts at a QSA block and contains no PLE. Local layer numbers
    // describe this stack; they do not imply the full checkpoint's every-fourth phase.
    Json slice = fixture();
    slice["num_hidden_layers"] = 2;
    slice["layer_types"] = Json::array({"full_attention", "linear_attention"});
    slice["ple_layers"] = Json::array();
    const auto sliced = parse_text_config(slice);
    require(sliced.num_hidden_layers == 2 && sliced.ple_layers.empty() &&
                sliced.layer_types.front() == MixerKind::SparseAttention,
            "non-prefix layer slice without PLE");
    slice["layer_types"] = Json::array({"linear_attention", "linear_attention"});
    slice["ple_layers"] = Json::array({0});
    require(parse_text_config(slice).ple_layers == std::vector<std::uint32_t>{0},
            "slice retains PLE at local block zero");

    expect_refusal([](Json& c) { c["hidden_size"] = 2048; }, "another hidden width");
    // An expert-pruned release keeps 256 of the 512 experts; fewer than the ten a token selects,
    // or more than 512, are refused.
    Json pruned           = fixture();
    pruned["num_experts"] = 256;
    require(parse_text_config(pruned).num_experts == 256, "an expert-pruned release parses");
    expect_refusal([](Json& c) { c["num_experts"] = 9; }, "fewer experts than a token selects");
    expect_refusal([](Json& c) { c["num_experts"] = 1024; }, "more experts than implemented");
    expect_refusal([](Json& c) { c["ple_layers"] = Json::array({3}); }, "PLE on a QSA block");
    expect_refusal([](Json& c) { c.erase("hc_lowrank"); }, "a missing field");
    expect_refusal([](Json& c) { c["architectures"] = Json::array({"Qwen3_5ForCausalLM"}); },
                   "another architecture");
    expect_refusal([](Json& c) { c["eos_token_id"] = 248320; }, "EOS past the vocabulary");
    expect_refusal([](Json& c) { c["rope_parameters"]["mrope_section"] = Json::array({11, 11, 11}); },
                   "MRoPE sections past the rotary width");

    // The Qwen4-35B-A3B geometry: the converter normalizes its component config to the same
    // Qwen4Exp architecture strings, so the numbers alone select the profile.
    Json moe                              = fixture();
    moe["hidden_size"]                     = 2048;
    moe["num_attention_heads"]              = 16;
    moe["linear_num_value_heads"]           = 32;
    moe["num_experts"]                     = 256;
    moe["num_experts_per_tok"]              = 8;
    moe["moe_intermediate_size"]            = 512;
    moe["shared_expert_intermediate_size"]  = 512;
    moe["hc_lowrank"]                      = 256;
    moe["ple_embed_dim"]                   = 2048;
    const TextConfig qwen4moe              = parse_text_config(moe);
    require(qwen4moe.geometry == Geometry::Qwen4Moe35b, "Qwen4 MoE profile");
    require(qwen4moe.ngram_heads() == 16, "16 n-gram heads");
    require(qwen4moe.indexer_block_budget() == 512, "512 selected blocks");
    // A half-switched config matches neither profile.
    expect_refusal([](Json& c) { c["hidden_size"] = 2048; }, "hidden 2048 with top-10");

    // The MTP block: the full model's 512 experts beside an expert-pruned text model, the text
    // model's theta, and nothing else.
    const Json mtp         = {{"architectures", Json::array({"Qwen4ExpMTP"})},
                              {"rope_theta", 10000000.0},
                              {"num_experts", 512}};
    const TextConfig coder = parse_text_config(pruned);
    require(parse_mtp_config(mtp, coder).num_experts == 512, "the MTP block keeps its experts");
    const auto refuses_mtp = [&](const std::function<void(Json&)>& edit, const std::string& label) {
        Json c = mtp;
        edit(c);
        bool refused = false;
        try {
            (void)parse_mtp_config(c, config);
        } catch (const ninfer::artifact::ArtifactError&) { refused = true; }
        require(refused, "not refused: " + label);
    };
    refuses_mtp([](Json& c) { c["rope_theta"] = 1000000.0; }, "another MTP theta");
    refuses_mtp([](Json& c) { c["num_experts"] = 9; }, "an MTP block with too few experts");
    refuses_mtp([](Json& c) { c["architectures"] = Json::array({"Qwen3_5MTP"}); },
                "another MTP architecture");
    refuses_mtp([](Json& c) { c["hidden"] = 1; }, "an unknown MTP field");

    // Qwen4-35B-A3B's MTP block selects 8 of 256 experts.
    Json mtp8 = mtp;
    mtp8["num_experts"] = 8;
    require(parse_mtp_config(mtp8, qwen4moe).num_experts == 8, "top-8 MTP block");
    Json mtp256 = mtp;
    mtp256["num_experts"] = 256;
    require(parse_mtp_config(mtp256, qwen4moe).num_experts == 256, "Qwen4 MoE MTP block");
    bool mtp_refused = false;
    try {
        Json too_few = mtp;
        too_few["num_experts"] = 7;
        (void)parse_mtp_config(too_few, qwen4moe);
    } catch (const ninfer::artifact::ArtifactError&) { mtp_refused = true; }
    require(mtp_refused, "MTP block below the top-8 selection");
    return 0;
}

} // namespace

int main() {
    try {
        const int result = run();
        std::cout << "PASS qwen4_exp config\n";
        return result;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
