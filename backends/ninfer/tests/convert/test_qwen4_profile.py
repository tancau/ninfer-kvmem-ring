from tools.convert import qwen4_exp_gguf


def test_qwen4_moe_profile_geometry():
    try:
        qwen4_exp_gguf.apply_profile(qwen4_exp_gguf.QWEN4_MOE)
        header = qwen4_exp_gguf.expected_header()
        assert header["qwen4exp.embedding_length"] == 2048
        assert header["qwen4exp.block_count"] == 40
        assert header["qwen4exp.attention.head_count"] == 16
        assert header["qwen4exp.expert_used_count"] == 8
        assert header["qwen4exp.expert_feed_forward_length"] == 512
        assert header["qwen4exp.ssm.inner_size"] == 4096
        assert header["qwen4exp.ssm.time_step_rank"] == 32
        assert header["qwen4exp.hyper_connection.low_rank"] == 256
        assert header["qwen4exp.embedding_length_per_layer_input"] == 128
        mtp = qwen4_exp_gguf.mtp_header()
        assert mtp["qwen4exp.block_count"] == 41
        assert mtp["qwen4exp.nextn_predict_layers"] == 1
        assert mtp["qwen4exp.expert_used_count"] == 8
        permutation = qwen4_exp_gguf.tiled_to_grouped_permutation(32)
        assert sorted(permutation.tolist()) == list(range(32))
    finally:
        qwen4_exp_gguf.apply_profile(qwen4_exp_gguf.FLASH_NEXT)


def test_flash_next_profile_defaults():
    header = qwen4_exp_gguf.expected_header()
    assert header["qwen4exp.embedding_length"] == 2560
    assert header["qwen4exp.expert_used_count"] == 10
    assert header["qwen4exp.block_count"] == 48
