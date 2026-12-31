# Qwen4-35B-A3B 移植计划

- **日期**：2026-12-09
- **分支**：`qwen4-moe-tier0`（工作树 `I:\Bonsai-Project\infer-qwen4-moe`）
- **基线**：`prod/dspine-20261129`（`4f9ee38c`）
- **原则**：生产工作树 `I:\Bonsai-Project\ninfer-dspine-kvmem` 不改动；每步先离线验证，再上 GPU。

## 目标

让本地 NInfer 引擎在 RTX 3060 12 GB 上运行 Qwen4-35B-A3B
（`Qwen4MoeForConditionalGeneration` / `qwen4_moe_text`），并逐步接回
KVMem 与 DSpine。

## 当前状态

| 项 | 状态 | 证据 |
|---|---|---|
| 架构/配置解析 | 完成 | `6e91ec5b`；Python 14 passed；C++ config test PASS |
| PLE 几何 2560/2048 | 完成 | GPU `PASS ple_inject`（两套几何） |
| Hyper-connection 几何 | BF16 完成 | GPU 全 BF16 用例通过（两套几何） |
| HC Q8_0 inject/write | 完成 | 改用精确 FP32 inject 内核后，GPU 全用例通过 |
| MoE 路由 | 完成 | hidden 2048/2560、top-k 8/10；GPU `PASS moe_route` |
| MoE 专家（BF16 oracle 路径） | 完成 | hidden 2048/2560、top-k 8/10、width 512/640；GPU `PASS moe_experts_bf16` |
| MoE 专家（GGUF 生产路径） | 完成 | hidden 2048/2560、top-k 8/10、width 512/640；GPU `moe_experts_gguf_test` PASS |
| MoE 专家（native 生产路径） | 暂缓 | 现有内核固定 top-10 / hidden 2560 / width 640；首个 12 GB 里程碑用 GGUF 专家，不依赖 native |
| PLE n-gram 元数据 | 无需改动 | checkpoint 的 `layer_multipliers[3]`、`ngram_heads_offsets[16]`、`ngram_heads_vocab_sizes[16]` 与本地推导逐值一致（可加可选校验） |
| Vision | 未验证 | 真实视觉塔 hidden 1152、27 层、输出 2048 |
| KVMem | 阻塞 | `engine.cpp` 明确拒绝 `qwen4_exp` |
| DSpine | 阻塞 | `qwen4_exp` 只允许 `--spec mtp` |
| 端到端权重 | 未下载 | 只有公开 index；权重需另行决定 |

## 关键事实

- 真实 config：40 层（3×GDN + 1×QSA ×10），256 专家，每 token 8 个，
  hidden 2048，KV heads 2，head_dim 256，indexer budget 2048 / ratio 4，
  hc_count 4 / hc_lowrank 256，PLE 2048，MTP 1 层，1M 原生上下文。
- 张量名与现有转换器基本一致（text / MTP / MoE 堆叠专家 / PLE 投影 / Vision bias）。
- PLE n-gram：`shard_0.weight = [1250028, 128]`，128 个 shard 合计
  **160,003,584 行**，与本地推导的总行数一致；每头宽度 128。
- Qwen3.5 MoE 的 `sparse_moe` 路径已经是 hidden 2048 / 256 experts / top-8 /
  intermediate 512，与 Qwen4-35B-A3B 的专家几何一致。
- GDN 内核按 heads 通用校验；q/k 16、value 32 合法。

## 目标 GGUF（GSQ-RCO IQ3_XXS，2026-12-09 头部核对）

- 仓库：`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`
- 选择：文本 IQ3_XXS 15.54 GB（3.25 bpw，任务均值 100.2% of base）
  + ngram Q8_0 21.76 GB（mmap）
  + mmproj BF16 0.90 GB
- 下载目录：`I:\Bonsai-Project\qwen4-models`
- GGUF 头部：`general.architecture = qwen4exp`，911 张量，41 个 block
- 元数据：hidden 2048、head_count 16、kv heads 2、key/value 256、
  expert_count 256、expert_used_count 8、ffn 512、shared 512、
  ssm inner 4096、time_step_rank 32、group_count 16、
  hc count 4 / low_rank 256、indexer 4/128/2048、
  `ple.layers=[1]`、ngram 3/8、head width 128；
  GGUF 还直接携带 `ple.layer_multipliers`、`head_offsets`、`head_vocab_sizes`
- 与本地转换器的具体差异：
  - `hc_attn_down_inject.weight` `[8192, 260]`：down 256 行 + inject 4 行融合
    （llama.cpp `qwen4exp.cpp`：`n_lo = ne[1] - hc`，down 在前、inject 在后）
  - `attn_q.weight` `[2048, 8192]`：query 与 gate **按 head 交错**
    （每个 head 先 256 行 query，再 256 行 gate；不是简单的前后半）
  - `attn_qkv_gate.weight` `[2048, 12288]`：GDN 的 qkv 8192 在前、z 4096 在后
  - `ssm_beta_alpha.weight` `[2048, 64]`：beta 32 行在前、alpha 32 行在后
  - `ffn_{gate,up,down}_exps.weight` 是 `[..., 256]` 的三维堆叠专家
  - ngram 表在 split 的第 2 个文件，主文件不含它
  - MTP 张量为 `blk.N.nextn.*`；最终 mixer 为 `output_hc_*`
  - **模块级常量必须改为从 GGUF 元数据读取**：`HIDDEN`、`LAYERS`、`LOWRANK`、
    `EXPERTS`、`WIDTH`、`SHARED_WIDTH`、`GDN_VALUE_HEADS`、`INDEXER_*` 等目前是
    Flash-Next 的值，`configure()` 的 `_FIXED` 会拒绝 35B 文件。
  - 好消息：`attention_rows()` 已实现 `attn_q` 的 head 交错拆分，
    `untiled_rows(base)` 支持偏移，融合张量的拆分机制已具备。
  - 但 `ternary.py` 的 `tiled_to_grouped_permutation()` / `untiled_rows()` /
    `untiled_heads()` 读的是 ternary 模块自己的 `GDN_VALUE_HEADS = 48`，
    只在 `qwen4_exp_gguf.py` 里覆盖同名变量不会生效；几何必须下推到这些 helper。
  - 因此转换器适配是一次跨 `qwen4_exp_gguf.py`、`ternary.py` 及其测试的
    几何贯穿式重构，而不是单文件小改。

## 决策

1. **MoE**：优先复用 Qwen3.5 `sparse_experts` 路径，而不是把
   `qwen4_exp` 的 top-10 内核逐个改成 top-8；后者改动面更大且无现成测试。
   证据：`include/ninfer/ops/sparse_moe.h` 明确写明该 Op 就是为
   “exact future 35B-A3B geometry” 实现：BF16 x `[2048,T]`、256 个路由专家、
   top-8、一个常开 shared expert，权重形状为 router/shared gate `[257,2048]`、
   routed gate/up `[256*1024,2048]`、routed down `[256*2048,512]`、
   shared gate/up `[1024,2048]`、shared down `[2048,512]`。
   待解决：`sparse_moe` 只有 `AddResidual` epilogue，而 Qwen4 的 MoE 输出经
   hyper-connection 写回；接入时需要处理残差语义和 BF16/FP32 类型。
2. **KVMem**：先不使用。Qwen4 自带 QSA 稀疏选择，先以流式 KV 跑通；
   KVMem 与 QSA 的整合单独立项。
3. **DSpine**：先只做 MTP 草稿；DFlash drafter 需要单独研究。
4. **量化**：先用 BF16 权重验证正确性，再评估 IQ4/其他量化。

## 取舍

- 首个 12 GB 里程碑只使用 **GGUF 专家**：它们已支持 host/disk 驻留，且 2048/top-8/512
  已在 GPU 上通过完整测试。`moe_experts_native` 的几何耦合更深
  （`packed_four<K>`、K/N 模板、pair 打包、workspace 同时依赖 hidden/width/top），
  等 GGUF 端到端跑通后再做。
- 因此下一步不再是内核，而是：模型权重 + Qwen4Moe 转换 + Engine 端到端。

## 执行顺序

1. 修通用路径的 Q8 inject（FP32 精确解码），HC 两套几何全绿。
2. MoE：把 Qwen4 的专家运算接到 `sparse_moe`，先 BF16、device 专家。
3. MoE：host/disk 专家驻留与 expert cache。
   - **GGUF decode bridge 参数化清单**（2048 实测报非法访问，已定位）：
     - `src/ops/linear/gguf/ggml_bridge_vec.cuh`
       - `kDecodeK = 2560` → 模板 `Hidden`（up / prep）
       - `moe_decode_down_kernel` 与 `moe_decode_down_rows_kernel` 内的
         `kWidth = 640` → 模板 `Width`
         - `moe_decode_up_kernel` 的 `kMiddle = 640` 同步
       - `kDownSlots = kDecodeTokens * 10` 可保持 80（top-k ≤ 10 的上限，top-8 兼容）
       - `moe_decode_up_chunk` / `moe_decode_down_chunk` / `moe_decode_prep_kernel`
         及其 launch 函数需要按几何分派
     - `src/ops/linear/gguf/ggml_bridge.h`
       - `MoeDecodeDownArgs` 与 `MoeDecodePrepArgs` 需要新增 `k`（默认 640 / 2560），
         否则 launch 无法知道几何
     - `src/ops/moe_experts/moe_experts_gguf.cu`
       - 重新应用运行时 `Geometry`（hidden/width/top-k），并填充上述字段
   - 上层 `moe_experts_gguf.cu` 的 `Geometry` 改造已尝试并编译通过，但因下层 bridge
     仍是 2560/640，2048 测试失败，已撤回。
4. PLE n-gram 三个元数据张量的语义与接入。
5. 端到端文本 + MTP（流式 KV），再跑质量/长上下文。
6. Vision。
7. KVMem 决策与整合。
8. DSpine drafter。

## 验收标准

- 每一步：离线编译通过；有 GPU 时空闲时跑对应单元/真机测试；
  失败标签必须带几何/配置信息。
- MoE 阶段：同一 prompt、同一 seed，Qwen4 输出与参考实现逐 token 对齐
  （或给出明确的数值差异报告）。
- 端到端：BFCL/长上下文/Vision/显存四项至少各有一份实测记录。

## 开发计划（2026-12-10 起）

### 阶段 A：转换器几何贯穿

- [x] A1 helper 几何参数化：`ternary.tiled_to_grouped_permutation` / `untile` /
      `untiled_rows`、`qwen4_exp_gguf.untiled_heads` 接受 value-head 计数
      （默认 48，Flash-Next 行为不变）
- [x] A2 `qwen4_exp_gguf` 增加 Profile：从 GGUF 元数据选择 Flash-Next 或 Qwen4Moe
- [x] A3 模块常量由 Profile 驱动（`HIDDEN`、`LAYERS`、`LOWRANK`、`EXPERTS`、
      `EXPERT_WIDTH`、`SHARED_WIDTH`、`QUERY_ROWS`、`INDEXER_*`、`NGRAM_*`、
      `GDN_VALUE_HEADS`）
- [x] A4 `EXPECTED_HEADER` / `MTP_HEADER` 改为 Profile 的函数
- [x] A5 转换器测试同时覆盖两套几何（21 passed）

### 阶段 B：融合张量与组件

- [ ] B1 `hc_*_down_inject` 拆分（down 前 256 行，inject 后 4 行）
- [ ] B2 `attn_qkv_gate` 拆分（qkv 前 8192 行，z 后 4096 行）
- [ ] B3 `ssm_beta_alpha` 拆分（beta 前 32 行，alpha 后 32 行）
- [ ] B4 `attn_q` head 交错拆分（`attention_rows` 已具备）
- [x] B5 独立 ngram 表导入：转换器接受 `gguf_q8_0` 表并以 descriptor 的
      `row_width` 读取；运行时 `ngram_rows` 行宽参数化（160/128）并新增 Q8_0 解码
      （GPU 测试 `ninfer_ngram_rows_test` PASS，含 128 宽用例）

### 阶段 C：真实转换

- [x] C1 IQ3_XXS 文本 artifact（15.01GB，825 objects，871.5s）
- [x] C2 ngram Q8_0 artifact（21.76GB，1 object，238.3s）
- [x] C3 mmproj Vision artifact（并入 `full.ninfer`，BF16 塔 0.83GB）

### 阶段 D：引擎端到端

- [x] D1 加载与首 token
  - [x] QSA 稀疏注意力支持 16 头（GPU 测试含 16 头 BF16/INT8 用例）
  - [x] ngram 行宽 128 + Q8_0 解码（GPU 测试）
  - [x] tokenizer 支持 `ignore_merges` 与 special think 标记
  - [x] GDN gating / ExpertMisses / MoE 几何参数化（32 头、2048/512/top-8）
  - [x] 真实 artifact 加载并生成 16 token（RTX 3060 12GB，host 专家 + 6.7GB 缓存，
        prefill 93.9 tok/s，decode 36.8 tok/s；`--no-ngram-table`）
  - [x] 带 ngram 表 artifact 的推理（输出连贯；prefill 18.3 tok/s，decode 12.0 tok/s，
        表按行从磁盘读取 1264 行，35 次停顿约 3s）
- [x] D2 MTP 草稿
  - [x] 合并 shard 的 `blk.40` MTP 块转换进 `full.ninfer`
  - [x] MTP 解码可用：无 ngram 表时 3 轮 3 接受（100%）；带表 + `--no-cuda-graph`
        时 66.7% 接受率、2.33 tok/round
  - [x] CUDA Graph + MTP + ngram 表组合会死锁（GPU 100% 自旋）——已修复：带表时
        验证/草稿图自动禁用，解码图保留
- [x] D3 长上下文 / 流式 KV
  - [x] 16,049 token needle 测试：完整召回 `BLUE-FALCON-7391`
  - [x] prefill 1.23k tok/s，decode 12.6 tok/s（带表、无图）
  - [x] 32K 容量 bf16 KV 640MB；1M 上下文约 10.2GB（10 层 QSA）
- [x] D4 Vision
  - [x] mmproj 转换与 Vision 塔加载（103 prompt token，prefill 196.8 tok/s）
  - [x] 红圆测试图正确识别（带 ngram 表/PLE；`--no-cuda-graph`）
  - [x] CUDA Graph + Vision 组合会死锁——已修复：启用 Vision 时引擎自动禁用图
- [x] D5 KVMem 整合决策
  - 决策：Qwen4 暂不接 KVMem。自身 QSA（top-2048 blocks）+ 分页/流式 KV 已可用；
    1M bf16 KV 约 10.2GB，12GB 卡需要时再评估 KVMem 压缩/换出。
- [x] D6 DSpine drafter
  - 决策：Qwen4 用自带 MTP 草稿（已验证 66.7% 接受率），DSpine 需要匹配的草稿模型，
    暂不接入。

## 证据记录

| 日期 | 命令 | 结果 |
|---|---|---|
| 2026-12-09 | `pytest tests/convert/test_qwen4_exp.py` | 14 passed |
| 2026-12-09 | `ninfer_qwen4_exp_config_test` | PASS |
| 2026-12-09 | GPU `ple_inject_test`（2560/2048） | PASS |
| 2026-12-09 | GPU `hyper_connection_test`（2560/2048） | PASS（含 Q8_0） |
| 2026-12-09 | GPU `moe_route_test`（2560/top10、2048/top8） | PASS |
| 2026-12-09 | checkpoint PLE 元数据 vs 本地推导 | multipliers / vocab sizes / offsets 全部一致 |
| 2026-12-09 | GPU `moe_experts_bf16_test`（2560/top10、2048/top8） | PASS |
| 2026-12-09 | GPU `moe_experts_gguf_test`（2560/top10、2048/top8） | PASS |
| 2026-12-09 | GPU `ple_inject` / `hyper_connection` / `moe_route` 全量构建回归 | PASS |

## 已知问题（2026-12-10）

- 已修复：带 ngram 表时验证/草稿图已可安全启用（66.2 自然 / 81.6 计数）；Vision 启用时引擎自动禁用图。
- `--expert-cache-mib auto` 在 12GB 卡上会吃到只剩 ~200MB；MTP/Vision 建议显式 3072–4096。

## 性能调优（2026-12-10，RTX 3060 12GB）

| 配置 | decode | 专家命中 |
|---|---|---|
| IQ3_XXS，ngram 表在 I:（HDD/RAID） | 12.0 tok/s | 43% |
| ngram 表移到 C:（NVMe） | 42.5 tok/s | 33% |
| + 6.6GB 专家缓存 + int8 KV | 45.5 tok/s | 41% |
| + `--expert-profile` 预填 | 59.3 tok/s | 90.4% |
| + `--expert-misses mapped` | **61.4 tok/s** | 90.4% |
| + 验证/草稿图启用 + MTP profile | 66.2 tok/s | 90.9% |
| 计数文本 512 token（MTP 98.5%） | **81.6 tok/s** | 93.2% |
| 计数专用 profile（MTP 98.5%） | **90.7 tok/s** | 99.1% |
| 15K 上下文计数（专用 profile） | 77.5 tok/s | 99.1% |
| 15K + `--kv-resident 512`（KV 流式池） | **81.6 tok/s** | 99.2% |

对比 `wiseaser/qwen4-35b-on-8gb-vram-80toks`（8GB，Strata 0.1.74，UD-IQ4_XS）：
自然文本 68.9–72.9 tok/s，最佳 87.1（MTP 99% 接受的重复文本），日常约 70。
验证/草稿图启用后，自然文本 66.2 接近其 68.9；512 token 计数 81.6 超过其 80.5；
计数专用 profile 下 90.7 tok/s（命中 99.1%）超过其 87.1 峰值。profile 与负载匹配是峰值关键。
15K 上下文 + 专用 profile：77.5 tok/s（命中 99.1%）；`--kv-resident 512` 让选中 block
经 4-token 流式池读取后升到 81.6，仍低于其 15K fill 87.1（约 6%）。indexer 基准
（capacity 8192、1 token）仅 51µs，差距在分页 KV 的散读/流式拷贝，不在选择。

## IQ4_XS 对比（2026-12-10）

Unsloth UD-IQ4_XS 转换与校验通过（19.1GiB），但 host 专家需要 pin 17.17GB，
12GB WDDM 下 `cudaMallocHost` OOM；IQ4 需 disk 驻留 + SSD，磁盘读会抵消内核收益，
12GB 卡继续用 IQ3_XXS + host 专家。

## 32K 长上下文（2026-12-11）

32,049 token 大海捞针：正确召回 `BLUE-FALCON-7391`。
- `--kv-resident 32768`（全驻留）：decode 28.8 tok/s，prefill 983 tok/s；
- `--kv-resident 512`（流式池）：decode 12.3 tok/s（主机拷贝成为瓶颈）；
- MTP 接受率 83.3%（32K），专家命中 98.6%。

15K 全驻留仍有 77.5，32K 掉到 28.8：选中 block 的页在 8,000 个 block 中散开，
分页 KV 的散读随上下文线性恶化。生产 Bonsai 60K decode 53.9，长上下文仍由生产胜出。
下一步需要 resident KV gather：主 KV 留显存，把选中 block 用 VRAM→VRAM 内核聚到连续池，
attention 顺序读池；这是新算子，工作量大于配置调优。

## 64K（2026-12-11）

64,049 token needle 正确召回；decode 47.4 tok/s（gather），prefill 1.01k tok/s，
MTP 82.1%，专家命中 95.7%。生产 Bonsai 60K 为 53.9 tok/s，Qwen4 64K 约低 12%，已可用。

## 256K（2026-12-11）

256,049 token needle 正确召回；decode 33.5 tok/s（gather），prefill 832 tok/s，
MTP 83.3%，专家命中 75.2%（1.7GB KV/indexer 挤压缓存）。
生产 KVMem 256K：decode 19.2、prefill 198；Qwen4 256K 的 decode 高约 74%，prefill 高约 4 倍。

## HTTP 服务（2026-12-11）

`ninfer-serve` 起 Qwen4（`qwen4-35b-a3b`，32768 上下文，gather 自动，MTP window 2）：
- 短计数请求：decode 84.4 tok/s，MTP 91.1% 接受；
- 16K needle 请求：prompt 16,049，prefill 1323 tok/s（12.1s），decode 66.0 tok/s（85.7% 接受），
  `BLUE-FALCON-7391` 正确。
服务日志与启动参数：`C:\Users\Administrator\AppData\Local\Temp\opencode\qwen4-link\serve-qwen4.log`。

## WebUI/keepalive 链路（2026-12-11）

Qwen4 实例在 8082，keepalive 代理在 8081，WebUI shim 在 8080（`tools/webui-qwen4.py` 副本：
--model qwen4-35b-a3b，--chat-template 指向 Qwen4 模板，且总是改写请求的 model 字段；
默认 max_tokens 从 32768 降到 2048，避免大输出请求 OOM 导致引擎崩溃。
链路复活：8080 -> 8081 -> 8082，/props 显示 n_ctx=32768，max_tokens=2048；
通过 8080 的 /v1/chat/completions 请求正常返回。

## 切换生产前完整测试（2026-12-11）

在独立链路 8090（WebUI shim）-> 8091（keepalive）-> 8092（Qwen4 引擎）跑了 11 项预生产测试，11/11 通过：
默认聊天 content 干净、显式 effort 仍可开思考、SSE 流式、并发 2 路、16K/32K needle（正确召回，
prefill 820-880 tok/s）、vision 红圈识别、404/400 错误处理、shim /tools 数组与 /props。

### 发现并修复
1. artifact tokenizer 把 think 标记（248068/248069）记成空串，模型输出/编码都看不到 `</think`。
   修复：tokenizer 加载后运行时补回真实字节（不重建 16GB artifact）。
2. 该模型开思考时从不输出 think 关闭（答案写在思考块内），UI 显示 Reasoning Cancelled。
   生产默认改为 `--no-thinking`（content 干净）；客户端显式指定 reasoning_effort 仍开启思考。
3. `reasoning_effort:"none"` 让 Qwen4 模板抛异常（模板只认 xhigh/high/low/off）。
   修复：effort=none 时模板上下文删除 reasoning_effort，仅留 enable_thinking=false。
   `--default-reasoning-effort none` 由此也可用。
4. WebUI shim `/tools` 返回对象导致 UI 控制台报错，改为返回空数组。
5. shim 默认 max_tokens 32768 会触发大输出请求 OOM（曾打挂 8082），降为 2048。

### 已知代价
- `--vision` 使权重 2.72->3.55 GiB，专家缓存 5399->3655 MiB，needle decode 约 -20%（57->47 tok/s）。
  生产可按需选 vision 开（UI 图片）或关（更快）；两套启动脚本均已就绪。
- 长上下文（64K+）服务化需要 `--kv-resident 512` 与更大 `--max-context`，切换时再定。
- 测试期间生产守护脚本仍会自动抢占 8082；Qwen4 测试/生产启动请先停守护或换端口。

## 同机 A/B 对比（2026-12-11，串行单引擎）

生产参数各自独占 GPU 顺序跑：Bonsai 2.5 27B（8082 生产命令行）vs Qwen4 35B-A3B
（8092，vision + `--no-thinking` + MTP）。同批 prompt，HTTP 直连。

### 速度
| 测试 | Bonsai | Qwen4 |
|---|---|---|
| 短对话 wall / TTFT | 6.5s / 2.4s（54 tok，46 思考） | **0.9s / 0.5s**（7 tok，0 思考） |
| 16K needle wall | 20.3s（TTFT 19.5s，prefill 823，decode 78.1） | **11.9s**（TTFT 11.7s，prefill **1371**，decode 54.5） |
| 32K needle wall | 43.5s（TTFT 41.6s，prefill 771，decode 52.8） | **25.9s**（TTFT 25.7s，prefill **1245**，decode 57.9） |
| 并发 2 路 | 1.8s | **0.7s** |
needle 两边都正确召回 `BLUE-FALCON-7391`。Qwen4 总延迟低约 40%（prefill 快 50-70%，
Bonsai 的 decode 虽高但混着思考 token，总 wall 反而慢）。

### 质量（难度题组，自动判分，max_tokens 512）
GSM8K 应用题、连环折扣、数列推理、鸽笼抽袜、骰子概率、strawberry 数 r、9.11 vs 9.9、
MMLU 式两题、可执行验证的斐波那契代码、vision 红圈。
- Bonsai（默认开思考，预算 8192）：**11/11**；
- Qwen4（`--no-thinking` 服务默认）：**10/11**，唯一失分是 GSM8K 多步算术（答 34，正确 46）；
  用 `reasoning_effort=low` 复测它能把 46 算对（推理里 3*12=36-8=28+18=46），
  但该模型开思考时答案永远留在思考块、content 为空（见上文雷霆思考问题），
  所以服务默认只能关思考 —— 这是 Qwen4 当前的能力/形式权衡，不是移植缺陷。
- 判卷脚本经验：max_tokens 太小会把思考型模型的答案切在思考里（Bonsai 曾因此假性失败），
  质量题统一 512 后公平。

## 生产默认：开思考（2026-12-11 定稿）

用户选择 Qwen4 生产默认开思考（模板默认 effort=high），接受“答案在 `reasoning_content`、
`content` 为空”的模型行为，换取难度题组 11/11（含 GSM8K 多步算术）。
启动脚本 `serve-qwen4.bat`（8082）/`serve-qwen4-vision.bat`（8092）已去掉 `--no-thinking`，
保留 MTP。客户端需读取 `reasoning_content`；WebUI 的 Reasoning 折叠块会显示推理与答案。

### 最终配置质量复测（2026-12-11）

Qwen4 按最终生产配置（开思考、vision、MTP）单独跑同一套难度题组，按 reasoning 尾部判分：
**11/11**（GSM8K 46、折扣 54、数列 42、鸽笼 4、骰子 5/36、strawberry 3、9.9、MMLU B/A、
vision 红圈 2.5s）。所有回答 content 为空、答案在 `reasoning_content` 末尾——与“默认开思考”的
决定一致。对照：Qwen4 关思考时 10/11（GSM8K 34）；Bonsai 开思考 11/11。

## 稳定性修复：host cache 上限（2026-12-11）

压测发现：不限制 hybrid prefix cache 的 pinned host 内存时，引擎在约第 43 个**不同 prompt**
的请求上 `cudaMallocHost` 失败（每次 pin 72 MiB；崩溃日志显示 GPU 仍有 1.3-3.0 GiB 空闲，
所以不是显存问题，而是 WDDM 下 pinned host 映射累积到上限），随后引擎停止服务（exit 2）。

修复：生产与测试启动统一加 `--host-cache-mib 512`（有界缓存，超出即淘汰）。
60 个连续不同 prompt 压测 60/60 通过（此前第 43 个必崩）。
该参数已写入 `serve-qwen4.bat`（8082）和 `serve-qwen4-vision.bat`（8092）。

## 标准基准对比（2026-12-11，同机串行单引擎）

数据集：GSM8K test 随机 200 题（0-shot，末行 `#### 数字` 判分）、MMLU test 200 题
（16 学科，0-shot，字母判分）、HumanEval 30 题（0-shot，执行官方单元测试 pass@1）。
两边同一批题、同 prompt、temperature 0、presence/frequency penalty 显式置 0（覆盖 Bonsai
生产默认的 0.8/0.2）。Qwen4 开思考；答案在 reasoning 尾部判分；Bonsai content 判分。

| 基准 | Bonsai 2.5 27B | Qwen4 35B-A3B |
|---|---|---|
| GSM8K-200 | 91.5% (183) | **97.0%** (194) |
| MMLU-200 | 65.5% (131) | **86.5%** (173) |
| HumanEval-30 | 73.3% (22) | **100.0%** (30) |
| GSM8K 平均耗时 | 3.9s/题，339 tok | **3.7s/题，228 tok** |
| MMLU 平均耗时 | 6.4s/题 | **3.8s/题** |
| HumanEval 平均耗时 | 7.7s/题 | **5.8s/题** |

Qwen4 三项全面领先，且每题更省 token。注：HumanEval 30 题为小样本；MMLU 0-shot 的
判分从 reasoning 尾部取最后字母，属于偏宽松口径，但两边同规则。
基准期间发现并修复 host cache 上限问题（见上一节）。

## 生产切换与发布包（2026-12-11 定稿）

**Qwen4 已切换为生产**：
- 8082 引擎：full.ninfer，host 专家 + expert-cache 7168/`--host-cache-mib 512`、
  int8 KV、vision、MTP 2 drafts、**max-context 131072 + `--kv-resident 512` + `--vision-max-merged 4096`**；开思考（模板默认）。
  32K 上下文在 DSH 24 轮 agent 请求中 prompt 14.6K + 输出 18.2K 即撞满被截断（context capacity），
  故生产改为 256K streaming KV（CLI 实测 256K 33.5 tok/s，32K 起自动 gather）。
- 8081 keepalive proxy → 8082；8080 Qwen4 WebUI shim（vision=true，max_tokens 2048）。
- 生产守护脚本已停止（按用户要求改为手动启动）；Bonsai 不再占用 8082。
- 已验证：8080 端到端聊天正常、/props n_ctx=32768、/v1/models 报 vision=true。

**发布包**：`D:\Users\Documents\Default Project\qwen4-production\`
- `qwen4-production.mp4`（1920x1080/30fps/约 45s，PIL+ffmpeg 本地渲染，无音轨）
- `cover.png`（标准基准页封面）
- `BILIBILI.md`（标题/简介/标签/发布提示）

**发布包更新（2026-12-11）**：视频升级为完整历程版（2 分 51 秒、10 章节、云希配音、
逐句字幕），新增 16:10 封面 `cover.png` 与 B 站标准尺寸 `cover_1146x717.png`。

**一键部署包（2026-12-11）**：`docs/release/qwen4-production/qwen4-oneclick-deploy.zip`（18 KB，
不含模型）。内含 `start-qwen4.bat/.ps1`、`stop-qwen4.bat/.ps1`、`config.ps1`、`webui-qwen4.py`、
`keepalive_proxy.py`、`chat_template.jinja`、`README.md`。一键启动 8082 引擎 + 8081 keepalive
+ 8080 WebUI，默认开思考/vision/MTP 与 `--host-cache-mib 512`。下载链接已写入视频结尾与简介。

**一键包升级为自动安装（2026-12-11）**：新增 `auto-setup.ps1/.bat`：检测工具链（缺 CMake/Ninja 时
自动使用 VS 内置）→ 克隆仓库 → 无依赖时引导 vcpkg 安装 ffmpeg/curl/zlib 并编译 → 从 HuggingFace
下载模型（`-ModelRepo`，或 `-ModelDir` 本地）→ 建转换 venv（CPU torch + gguf）→ 转换 full/ngram →
生成 config 并启动。支持 `-DryRun` 与分阶段跳过。已在本机 -DryRun 验证全部阶段可正确跳过/执行。
模型 GGUF 未携带公开 HF 仓库地址，自动下载需使用者提供 `-ModelRepo` 或先 `huggingface-cli login`。

## 生产修复：DSH 截断与 reasoning 回填（2026-12-11 晚）

DSH 在 24 轮 agent 请求中 prompt 14,616 + 输出 18,153 = 32,769，撞上 32K 上下文被
`context capacity` 截断。生产改为 **262144 上下文 + `--kv-resident 512`**；
验证 64K needle：prompt 64,049 + 输出 39，finish=stop，正确召回，53.5s。

同时新增 **`--reasoning-content-fallback`**：turn 结束时 content 为空且 reasoning 非空，
把 reasoning 作为 content 发布（非流式直接回填；流式在结束时补一个完整 content delta；
带 tool_calls 的 turn 不处理）。生产已启用，实测：
- 默认开思考：content == reasoning（62 字符，含答案）；
- 流式：content 累计 62 字符；
- `enable_thinking=false`：content 正常、reasoning 为空，不受影响。

WebUI shim 默认输出从 2048 提到 8192；部署包增加 `ReasoningFallback` 开关（默认开）。

## 生产启动策略：仅手动（2026-12-11）

已禁用两个开机触发（BootTrigger）的生产任务：
- `FazhihuiChatService`：原来开机运行 `start_chat_services.ps1 -Watch`，会自动拉起 8082；
- `BonsaiDSpineProd`：原来开机运行 DSpine production_supervisor；
- `FazhihuiModelService` 原本已禁用。

当前 Qwen4 生产由 `serve-qwen4-prod.bat` 手动启动（8082 引擎 + 8081 keepalive + 8080 WebUI）。
仍保留的自动任务是每日 23:59 的构建/质量任务（BonsaiBuildKeep、BonsaiQualityBaseline、
BonsaiQualityKeep），它们不是开机触发；若也会抢卡可一并禁用。

**Bonsai-App 手动启停（2026-12-11）**：新增
`I:\Bonsai-Project\Bonsai-App\Start-Qwen4-Prod.bat` 与 `Stop-Qwen4-Prod.bat`
（调用同名 ps1）。启动：端口检查只认 127.0.0.1/0.0.0.0/::（忽略 LAN 上 192.168.2.184:8081
的系统服务）→ 引擎（256K + kv-resident + vision + fallback）→ 8081 keepalive → 8080 WebUI →
打开浏览器；日志与 pids 在 `Bonsai-App\logs\qwen4\`。停止按 pids + 命令行匹配，不碰 Bonsai。
已做 Stop→Start 完整闭环验证（8080/8081/8082 均 200）。部署包同步为 v5。

**最终口径（2026-12-12）**：生产保持**开思考**。
- WebUI（8080 shim）发送 `reasoning_content_fallback=false`：只显示一份 reasoning；
  若模型输出 `</think>`，切分规则会把答案放到 content，否则答案留在 reasoning。
- DSH/8081 保持服务端回填：content = reasoning，只读 content 的客户端也能拿到答案。
- 该权重有时完全不输出 `</think>`，无法自动把答案从思考文本里分离；这是权重行为，
  要纯答案只能 `enable_thinking=false`。
部署包更新为 v6（同步 shim 的请求级开关）。

## P0 显存再平衡实测（2026-12-12）

代码核查发现：`--expert-cache-mib 7168` 实际只分到 239 MiB。原因是 `allocate_cache()`
最后执行，按“当时空闲 − 1536 MiB”截断；256K gather 把约 3 GiB 设备 KV 先占掉。
另：`--kv-resident 512` 在 gather 模式下不起作用（max_context>8192 自动 gather）。

改动：`--max-context 262144 → 131072`、`--vision-max-merged 4096`（原默认 16384）。
实测启动日志：state 3389→1760 MiB，workspace 2063→1263 MiB，**expert cache 239→3003 MiB**，
free 1.15 GiB。功能验证：计数 decode 73.1 tok/s（MTP 99.0%）；16K needle prefill
1305 tok/s、正确召回。生产已按此配置运行（Start-Qwen4-Prod.ps1）。
进一步可选：64K 上下文（缓存更大，但 >64K 会话截断）；并发 2（需先降上下文）；
CUDA Graph 按请求启用（代码改动，文本请求走图、媒体请求 eager）。

## 后续优化：自适应 MTP 与 CUDA Graph（2026-12-12）

- **MTP 自适应**：`--draft-tokens 4 --adaptive-mtp`（控制器按草稿存活选步宽 1..4）。
  实测（8092，128K/vision 配置）：计数 73.1→83.9 tok/s（97.6%），散文 45.0 tok/s（57.9%）。
- **CUDA Graph 按请求启用**：`qwen4_exp_core` 不再因 vision 全局禁用图；executor 本就对
  带媒体的序列跳过图（pass() media_sequence 判断）。实测再提升：计数 88.3、散文 47.8 tok/s，
  vision 红圈仍正确。生产复测（经 8081）：计数 84.5、散文 45.8、16K prefill 1240 且召回正确。
- 并发保持 1（用户决定）。部署包同步为 v8（DraftTokens=4/AdaptiveMtp）。

## 生产专家画像（2026-12-12）

给生产启动脚本加 `--expert-profile-out`（每请求完成时落盘，见 finish() 的 save_expert_profile），
用 21 个混合请求（计数/散文/代码/算术/GSM8K×10/MMLU×5/16K needle）录制
`expert-profile-prod.bin`（38 KB），重启改用它播种。复测：计数 87.5、散文 48.2 tok/s，
16K prefill 1298 且召回正确（此前计数画像为 84.5/45.8）。生产脚本在 prod 画像存在时优先用它。
后续真实流量会继续更新该文件（每次启动仍保留 count15k 回退）。

## 剩余优化筛查（2026-12-12，未改动生产）

线上日志确认：缓存的 device profile 因 route catalog 哈希不匹配
（ac2d7b3e311831b0 vs 8837c19c5374f4ab）被忽略，当前用的是 built-in 78 条路由；
`--device-profile calibrate` 会在启动时一次性重校准，并可写入 `--device-profile-path`
指定的独立文件，无质量代价。

基线 A/B（8092，与生产同参数）实测：计数 86.2 tok/s（MTP 97.8%）、散文 48.6 tok/s、
16K prefill 1.30k tok/s，与生产复测的 87.5/48.2/1298 一致，说明测法可信。

候选与代价（源码及官方实验文档）：

- `--ngram-residency ram`：**不可行**，ngram 表 20.27 GiB，机器空闲内存仅 11.4 GiB。
  替代：`--ngram-residency ram-hot --ngram-ram-mib 4096`（热行常驻）或 `--ngram-io mmap`。
- `--fast-prefill-kernel`：int8 KV 的 FP16 PV 快速 prefill 核，小 perplexity 代价；
  built-in profile 的 `attn_prompt_fast` 在 32K/131K 可能已开启，需 A/B 才知道是否重复。
- `--prefill-cublas`：官方 +0.156% perplexity，prefill 快 43–83%；workspace 随 chunk
  增大明显（chunk 4096 时 155.6 → 661.2 MiB），当前只剩约 1.1 GiB 余量。
- `--gdn-state-fp16`：官方 perplexity 无变化、约 +2% decode、host state 减半，最安全。
- `--mlp-a8-decode`：官方 +1.3%（8 并发口径），单并发收益未知。

结论：仍有可测项，但都属于小收益或带质量/资源代价。继续 A/B 必须停生产（单卡不能共存），
本轮未改动生产配置；后续 A/B 需用户确认停机后再跑。

## 深度审计纠正与剩余项（2026-12-12，只读核查，未改生产）

上一节的候选清单有误，必须纠正：`--fast-prefill-kernel`、`--prefill-cublas`、
`--gdn-state-fp16`、`--mlp-a8-decode`、`--embedding-q4/q6`、`--lm-head-q4/q6`、
`--mtp-experts-q4` 在 Qwen4Exp 路径上没有消费点。证据：Qwen4 专用
`LoadOptions` 只有 artifact/ranks/stage_layers/experts/vision/mtp
（models/qwen4_exp/model.h:96-110），core 只设置这几项
（runtime/engine/qwen4_exp_core.cpp:213-219）；`ExecutorOptions` 无这些字段
（models/qwen4_exp/executor.h:42-83）；GDN recurrent 池默认 FP32 且调用处
显式 FP32（executor.cpp:2398）；cuBLAS/fast-prefill 只在 qwen3_5 的
execution/parameters.cpp 与 program 路径消费。误开这些旗只改日志，不加速；
要生效得先改 Qwen4 核。`--mlp-a8-decode` 同理：Qwen4 专家 A8 由 artifact
policy 决定（executor.cpp:335），不是这个旗。

### P0 可靠性（先于性能）
- 生产进程仍在 OpenCode Job 内（Start-Qwen4-Prod.ps1:61-63 普通
  Start-Process）；今天 OpenCode 重启已实际杀掉生产。应改手动触发的
  计划任务/服务启动（仍不恢复开机自启）。
- pids.json 记的是 wrapper PID，不是引擎 PID（实测 14488 vs 11132）；
  Stop 脚本盲信 PID 且按 `full.ninfer` 宽泛回退，会误杀 8092 A/B
  （Start-Qwen4-Prod.ps1:102-106、Stop-Qwen4-Prod.ps1:6-17）。
- 启动非事务：失败不回滚、proxy 无 readiness、WebUI /health 恒 ok
  （tools/webui-qwen4.py:217-218）、失败仍打印 ready
  （Start-Qwen4-Prod.ps1:65-110）。
- 生产专家画像仍逐请求原地 trunc 写且抛异常可中断完成路径
  （expert_profile.cpp:58-64、qwen4_exp_core.cpp:1707-1710）；应停用
  steady-state `--expert-profile-out` 或改临时文件原子替换 + 备份。

### 性能候选（按预期收益，均需停机 A/B）
1. `--expert-cache-mib auto` 取代显式的 7168：显式值只按“free−1536MiB”
   截断（executor.cpp:1654-1666），auto 还会在 warmup 后按
   `640MiB+snapshots` 余量二次增长（qwen4_exp_core.cpp:61,288-294），
   且自动开 prefill 双缓冲（product/hybrid_expert_options.h:35-38）。
   先看启动日志 expert cache 是否 >2955MiB，再测三项基线。
2. `--lookup-ngram 8`：Qwen4 核支持（qwen4_exp_core.cpp:136-137,2374-2396），
   精确验证、错误只损吞吐；上游实测约 +3%（runtime/contract/lookup_draft.h:23-46）。
   对本机工具/代码重复流量值得测，散文预计无收益。
3. `--draft-min-p 0.5`：仅在引擎自动选 MTP 时默认开启
   （runtime/engine/engine.cpp:71-76、engine_options.h:77-78），生产显式
   `--spec mtp` 时为 0。开启后每步同步读置信度（executor.cpp:3943-3953），
   省拒绝草稿与同步成本对冲，必须 A/B 散文。
4. `--device-profile calibrate` 写独立 `--device-profile-path` A/B：
   当前文件画像因 route catalog 不匹配被忽略、用 built-in 78 条
   （engine.log 11:45 警告）；校准约 35–75s（docs/device-profiles.md:39-43）。
5. `--prefill-chunk 512`（单独，不带 cuBLAS）：当前 256 时 span 专家组
   已达 2048 tokens（executor.cpp:729-732,3022-3025）；加大 chunk 主要
   影响未缓存 prefill，workspace 与 free 余量代价需同测。
6. 工具流量长思考：日志多次 `tool calls recovered from unclosed thinking`，
   可 A/B `--default-thinking-budget`（无/1024/2048/4096）与
   `--reasoning-loop conclude`（serve_options.cpp:488-498），指标同时看
   总时长与工具调用合法性；这会改变输出风格，需用户同意质量取舍。
7. 低优先：ngram `ram-hot 4096`/`mmap`（基线 16K prefill 的 stall 仅约
   0.13%，主要是 p99 尾巴）；`--host-cache-mib auto`/加大（当前单会话命中
   中位 99.1%，只对分叉/多会话有意义）；artifact 从 I: RAID 迁到本地
   NVMe/SSD 只改善重启（weights 阶段 host 读取占大头，CUDA graphs 仅约 2s）。

### 已优化或已排除
- 并发 1（用户决定）；CUDA Graph 已开（媒体序列 eager，文本走图）；
  上下文缓存中位命中 99.1%、TTFT 中位约 1.2s；专家画像已切换生产流量；
  HAGS 已开、GPU 无温控/功耗限频。
- 流式 KV（主机池）已实测 decode 12.3 tok/s，不可取，必须保留 gather
  （本文件 32K 一节）；全量 ngram RAM 不可行（表 20.27GiB vs 空闲 11.4GiB）；
  Vision overlay 被 Qwen4 核拒绝（qwen4_exp_core.cpp:109-112）；
  ngram copy drafts 对该模型不可用（同文件:127-130）；
  IQ4_XS + disk 专家此前已判定不划算（本文件 IQ4_XS 一节）。

### 服务链路
- keepalive 在上游响应头到达前先发 SSE 注释（ProgramData
  keepalive_proxy.py:165-172 对比 :305-306），是潜在帧错误；应禁止
  header 前注入，并补 fake-upstream 延迟响应头测试。
- WebUI 流式 `upstream.read(1024)`（tools/webui-qwen4.py:180-186）可试
  `read1(1024)` 降小帧延迟，需测试确认。

## 维护窗口 A/B 结果（2026-12-13，已采用三项）

同一二进制、8092、128K/vision 配置，基线与各变体各测计数/散文/16K needle/复制编辑：

| 变体 | 专家缓存 | 计数 | 散文 | 16K prefill | 复制编辑 |
|---|---|---|---|---|---|
| 基线（7168） | 2955 MiB | 85.7 | 49.6 | 1334 | 83.9 |
| `--expert-cache-mib auto` | **3793 MiB** | 88.2 | 52.2 | 1302 | 89.6 |
| `--lookup-ngram 8` | 2955 MiB | 87.0 | 48.6 | 1229 | **97.6** |
| `--draft-min-p 0.5` | 2955 MiB | 88.1 | 51.8 | 1328 | 84.5 |
| `--device-profile calibrate` | 2895 MiB | 88.4 | 49.4 | 1249 | 84.3 |
| 组合（生产 8081，两轮） | 3793 MiB | 83.4 / **93.5** | 52.6 / **56.7** | 1355 / 1354 | **104.1** |

结论：auto 缓存 +838 MiB 且三项 decode 全升；lookup 对复制/编辑类负载 +16%
且其余中性（精确验证，零质量风险）；draft-min-p 散文草稿量 −11%、约 +4%；
calibrate 与基线在噪声范围内且启动慢约 150s，**不采用**。
三项组合已写入生产脚本并经 8081 复测（vision 红圈冒烟正常，16K needle
正确）。部署包同步为 v10（ExpertCacheMiB="auto"、新增 LookupNgram/DraftMinP）。

## P0 可靠性修复（2026-12-13，已上线验证）

- 画像原子写：`write_expert_profile` 改为写同目录 `.tmp` 后 rename 安装，
  中断不再截断唯一生产画像；`Executor::save_expert_profile` 改为 best-effort，
  写失败不再中断请求完成路径。验证：重编译后生产重启正常，请求后画像
  JSON 完好、无 .tmp 残留。
- 启动脚本（Bonsai-App）：记录真实引擎 PID（wrapper 的子进程）与各进程
  创建时间，逐个启动即落盘；先验 chat 模板与 WebUI 资源；proxy 增加就绪
  检查；WebUI 就绪改为整链检查（8080→8081→8082 的 /v1/models），失败
  回滚已启动进程且不报 ready、不开浏览器。
- 停止脚本：只杀经身份校验（镜像名+命令行+创建时间）的记录进程；
  兜底按端口监听者校验，A/B 实例（8092）不再被误杀。完整停→启闭环
  验证通过：四个进程按真实 PID 干净停止，重启整链 200。
- 尚未做：进程脱离 OpenCode Job（OpenCode 重启仍会杀生产）、keepalive
  header 前注入帧错误、部署包缺 UI 资源；列为下一项。

## 第二批维护窗口 A/B（2026-12-13，均不采用）

底座为当前生产配置（auto 缓存/lookup 8/draft-min-p 0.5）。基线：
计数 90.0、散文 51.5、16K prefill 1294、复制编辑 104.1 tok/s，
专家缓存 3840 MiB、workspace 939 MiB。

- `--default-thinking-budget 1024/2048`：**否决**。工具任务思考量仅
  67–87 tokens，预算无收益；而 1024 在长思考（1564 tokens）触发引擎级
  致命错误 `canonical thinking control did not close the reasoning
  channel`，引擎停服（exit 2）。思考预算在该模型上不可用。
- `--prefill-chunk 512`：workspace 939→1499 MiB，专家缓存
  3840→3233 MiB；计数 89.3、散文 52.7、prefill 1256、复制 100.9，
  无净收益。**否决**。
- `--draft-tokens 6`（自适应）：计数 96.3（+7%），但散文 50.1、
  复制编辑 90.7（基线 104.1，−13%），与本机工具流量不合。**否决**。

生产脚本同时开启 `--request-log-jsonl`（64 MiB 轮转×4），后续优化以
逐请求记录（thinking tokens、专家命中、ngram）为准。

## 进程脱离 OpenCode Job（2026-12-13，已上线验证）

- 实测当前 shell 的 Job 不允许 breakaway（CreateProcess 返回访问拒绝，
  已回退并警告），改走计划任务。
- 新增手动任务 `Qwen4Prod`（`tools/install-prod-task.ps1` 生成，XML 无
  触发器、InteractiveToken、HighestAvailable）：Start bat 改为先确保任务
  存在，再 `schtasks /Run`，最后轮询整链就绪。任务进程由调度服务树
  创建，不在调用方 Job 内，OpenCode 重启不再连坐生产。
- 验证：一次性测试任务的子进程在动作退出后仍存活；正式停→启闭环后
  整链 200，任务 triggers=0、next_run 为空（无开机/定时自启）。
- 停止脚本不变（按 PID 身份校验，与 Job 无关）。

## cuBLAS 接入可行性核查（2026-12-13：不接）

- w4 cuBLAS 路由只支持 Q4/Q5 G64 row-split 权重，且融合算子的形状门写死
  27B：linear_add 要 n=5120（Q5 还要 k=17408/6144），linear_swiglu 要
  gate_up n=34816，attn/gdn input proj 要 rows=7168、k=5120。
- 普通 `ops::linear` 没有 cuBLAS 分支；Qwen4Exp 的稠密投影走的正是它。
- 本模型 hidden=2048，稠密投影形状全部未注册；且产物里 GDN/attention
  投影只有约三成是 Q4/Q5（其余 IQ/BF16/Q8），chunk=256 也低于宽度门。
- 接入需新注册整套形状路由、workspace 与校准 bands，预期端到端只有
  prefill 个位数收益。结论：不接；除非请求日志显示未缓存 prefill 占比
  显著上升再重估。

## keepalive 帧错误 + WebUI read1（2026-12-13，已上线）

- 三份 keepalive 副本（ProgramData 生产件、仓库 production/、部署包）
  同步修复：上游响应头到达前不再注入 SSE 注释（会破坏 HTTP 帧），
  心跳从响应头之后开始。假上游延迟 5s、keepalive=2s 测试：首字节为
  HTTP 状态行。
- WebUI shim 流式转发由 `read(1024)` 改为 `read1(1024)`；假 SSE 上游
  测试首帧转发 0.01s。生产已重启加载，整链验证通过。
- 部署包同步为 v11。

## 思考预算停服修复与上线（2026-12-13）

症状：DSH 提示达到输出 token 上限、回答截断。生产请求日志（53 请求）
思考分布：p50=230、p90=2621、>4096 仅 2 条、max=17136，极端长思考会把
客户端输出预算吃光。

根因：上一批的 `--default-thinking-budget 1024` 在 8092 复现引擎级停服
（`canonical thinking control did not close the reasoning channel`，
exit 2）。机理：注入的 canonical close span 里 `</think>` 解码字节为空
（该产物 tokenizer 把该标记记为空片），语义状态永远关不上，preview 抛
logic_error 而非请求级结束。

修复：`output_session.cpp` 的 `preview_control` 在 span 喂完时强制关闭
semantic/presentation 两侧的 reasoning 状态并清 pending（与预算边界处
已有的手动关闭先例一致）。复测：1024 档下复制编辑思考精确截断在 1024、
回答完整、引擎存活，后续工具请求正常。

上线：生产加 `--default-thinking-budget 8192 --reasoning-loop conclude`
（按分布只约束极端尾部；loop conclude 复用同一 control span）。
部署包同步 v12。

## KV 格式 A/B：切到 rk8v4（2026-12-15，已上线）

背景：真实请求文本 decode 中位 59.6 tok/s（p90 68.9），同卡 Strata 日常
63–71；视频里的 195 是短上下文代码峰值（DFlash2+Swift 衍生权重），
不可比。我们 128K int8 KV 固定占 3.0 GiB，专家缓存 3.65–3.70 GiB。

A/B（8092，当前生产配置，各两轮）：
- int8：KV 2.68 GiB runtime，专家缓存 3653–3700 MiB；计数 88.3–88.9，
  散文 54.1–54.4，16K decode 45.2–45.3，复制编辑 101.2–101.3。
- rk8v4：KV 2.30 GiB，专家缓存 4080 MiB；计数 88.6–89.5，散文
  55.3–55.6，16K decode 48.9，复制编辑 103.2–103.3。
- rk4v4：KV 1.90 GiB，专家缓存 4439–4532 MiB；计数 89.9–91.0，
  散文 55.3–56.5，16K decode 56.5–56.9，但复制编辑两轮均 76 tok/s
  （可复现的负载退化），不采用。

质量（同题、temperature 0）：
- 40+40 子集：int8 GSM8K 39/40、MMLU 37/40；rk8v4 37/40、36/40；
  rk4v4 39/40、37/40。
- 扩大到 100 题 GSM8K：int8 96/100，rk8v4 94/100；共同错 3 题
  （第 35/58/79），rk8v4 多错 2 题，小样本内属噪声级；官方 rk8v4
  困惑度代价 +0.08%（27B 实测）、且解码曲线更平。
结论：采用 rk8v4；rk4v4 因复制负载退化不采用。
生产已切 `--kv-dtype rk8v4` 并重启验证：KV 2.30 GiB、专家缓存
4080 MiB、free 740.8 MiB（VRAM headroom 告警消失），8082/8081/8080
全 200，真实请求通过。部署包同步 v13（KvDtype 可配，默认 rk8v4）。

## 一键包 v14 自动模型下载（2026-12-16）

在 v14 基础上把模型获取也收进一键流程（权重不塞进 zip，因 full.ninfer
16.4GB + ngram.ninfer 21.8GB 约 38GB，GitHub 放不下）：
- 双击 auto-setup.bat 无参数且无 artifact/模型目录时，交互提示直接回车即
  自动下载官方源：基础配置/分词器来自 `Qwen/Qwen4-35B-A3B`，权重来自
  `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`（IQ3_XXS 第一分片 15.5GB、
  ngram Q8_0 21.8GB、mmproj BF16 0.9GB），随后走现有转换（约 80GB 磁盘）。
  也可 `auto-setup.bat -DownloadDefault` 非交互触发。
- 转换阶段递归查找 GGUF（ngram 在子目录也能找到）；若无 `chat_template.jinja`
  则从包根复制；-DryRun 会跳过下载后的转换校验。
- 仍支持预转换 artifact（-ModelFile/-NgramFile 或放 artifacts 目录）和
  -ModelRepo 自定义仓库；UI 资源打入包内，README 同步说明。

## 第二轮优化：chunk128 / rk4v4 / 磁盘水合（2026-12-16~17）

### 阶段 1：_--prefill-chunk 128_--（否决，保留 256）
同窗口各两轮，rk8v4 底座：
- base chunk256：workspace 909 MiB，专家缓存 4173–4220 MiB；计数
  87.6–88.0、散文 56.8–56.8、16K decode 49.5–49.6、16K prefill
  1327–1332、复制编辑 105.0–105.7。
- chunk128：workspace **629 MiB**，专家缓存 **4498 MiB**；计数
  88.4–90.6、散文 58.3–59.5、16K decode 50.9–51.5、复制
  107.3–108.0，但 16K prefill **1068–1093 tok/s（−18.7%）**。
prefill 回退超过 3% 验收线，工具短请求 TTFT 敏感，否决。

### 阶段 2：rk4v4 多负载复测（通过，生产切换）
同窗口配对（chunk256），各 1 次完整套件 + 质量：
- rk8v4：workspace 909 / 专家缓存 4173 MiB；计数 90.5、散文 56.8、
  16K decode 49.9（prefill 1299）、复制编辑 105.7 / 111.0 / 109.5
  （中位 109.5）；GSM8K **94/100**、MMLU 89/100；工具调用合法。
- rk4v4：state 1070 / workspace 877 / 专家缓存 **4673 MiB**（+500），
  KV runtime 1.90 GiB；计数 **91.7**、散文 **57.4**、16K decode
  **58.0**（prefill 1289）、复制编辑 77.3（首次冷调用）/ **119.8 /
  119.9**（中位 119.8）；GSM8K **98/100**、MMLU 89/100；工具合法、
  needle 正确。
之前两次“复制编辑 76”证实是首次调用冷启动效应，非稳态回归。
决策：采用 rk4v4；16K needle 正确、Vision 红圈正常；生产已重启，
KV 131072 rk4v4、state 1070、workspace 877、专家缓存 4439 MiB
（桌面占用波动）、free 676–775 MiB。部署包默认 KvDtype=rk4v4。

### 阶段 3：磁盘会话水合（通过，生产开启）
在 8092 用 rk4v4 + `--disk-kv-path I:\Bonsai-Project\qwen4-disk-kv
--disk-kv-gib 16 --disk-kv-restore` 测 16K needle（长提示后发一条
短请求触发 retire 落盘）：
- 冷启动：TTFT **12.25s**（prefill 12.24s，computed_prefill 16049，
  hit 0，路径 root），盘上镜像 177.7 MiB。
- 杀进程重启后同一提示：TTFT **2.29s**（prefill 0.32s，
  computed_prefill 6，prefix hit **16043/16049**，路径
  shared_stable_prefix），总耗时 13.0→3.2s，答案一致。
生产脚本已开启 `--disk-kv-path I:\Bonsai-Project\qwen4-disk-kv
--disk-kv-gib 16 --disk-kv-restore`；部署包 v15 增加 DiskKvPath /
DiskKvGiB（默认安装目录 disk-kv，16 GiB）并说明磁盘上含对话上下文。

## 第三轮阶段 1：rk2v4-e8 测试（2026-12-22，否决）

按 Seppia seal2 思路测试 NInfer 已有的 `rk2v4-e8`（E8 root 2-bit K + 4-bit V）：
- 显存：KV runtime 1.90→1.70 GiB，state 1070→880 MiB，workspace 877→861 MiB，
  专家缓存 4439→4661–4754 MiB（+220~315 MiB）。
- 速度（两轮基线/候选）：计数 88.2–88.6→84.9–86.4（−3%~−6%，后续同窗
  质量轮 90.1→84.9，−5.8%）；散文 55.2–55.6→60.0–60.9（+7~9%）；
  16K needle decode 47.0→48.1，prefill 1113→1099；复制编辑 105–117→106–117
  持平；工具调用合法但输出形态有变化。
- 质量（同题 100+100）：GSM8K 96/100→95/100，MMLU 85/100→84/100，
  16K needle 均正确。
- 结论：质量代价很小但 KV 只省 0.2 GiB，计数回退超过 2% 验收线，
  混合收益不达采用标准；**否决，生产保留 rk4v4**。
- 下一步：阶段 2 偷 Seppia `src/kernels/moe/cache.cu` 的图内 per-expert
  LRU remap + miss 直入 slot（对比现有 ExpertTier 每 4 pass 轮次 swap）。

## 第三轮阶段 2：图内 GPU LRU 专家缓存原型（2026-12-22，否决）

按 Seppia `src/kernels/moe/cache.cu` 思路，在 NInfer 的 `ExpertCache` 上做了
`--expert-cache-lru` 原型（默认关闭，未合并）：
- 每层一个 remap kernel：路由后统计本层 miss，命中槽更新 LRU 时间戳并 pin 住，
  在未路由槽里按最久未用选 victim，直接改写 layer 的三张 device 指针表
  （新专家指到 slot、被逐专家指回 host bytes、超出槽数的 miss 保持 host mapped），
  同一 stream 上的 fill kernel 再把 pin 住的 host 专家字节拷进 slot；全程可在
  CUDA Graph 内 replay。
- 宽 prefill 前后在 `place_pools(true)` / `reclaim` / `give_back` 同步 GPU 槽位
  分配到场记（CPU 轮次策略停用），保留现有 `mapped` 回退。
- 试验过程中一次增删结构体后的部分重编造成 ABI 不一致，首次 A/B 的 base 异常
  （copyedit 输出 2048 截断 / Base hits 异常）已丢弃；以下全部是全量干净重编后的
  有效对照。

干净重编 A/B（同一窗口、8092、rk4v4，base 02:16 / lru 03:19）：
- 槽数：base 4439 MiB / 3896 slots；lru 4579 MiB / 4019 slots（free VRAM 波动，
  LRU 反而略多槽，非容量劣势）。
- 速度：计数 88.0→**92.7**（+5.3%）；散文 54.0→52.7（−2.4%）；
  16K needle decode 48.2→47.2（−2.1%，prefill 1100→1136 +3.3%）；needle 命中。
  复制编辑：106.2→78.8（首次冷调用 −25.8%）/ 113.7→100.7（−11.4%）/
  114.0→120.8（+6.0%）；三次均 out=1526、rename/lines 正确。
  工具：find-cache wall 3.0→5.3s（TTFT 约 1.2→3.8s，宽 prefill 切换时 GPU→host
  同步与槽位迁移落在关键路径），rename 1.7→1.7s，compute-sum 1.5→1.6s；
  调用均合法。
- 命中率：test_mtp 路由 pair 命中 56.6%→58.6%（+2pp），拷贝量 8.98→9.01 GB
  基本持平（clean base 的 CPU 轮次换入也走 side stream，实际已被隐藏）；LRU 把
  miss 拷贝放进 compute stream 关键路径后换来的命中收益不足以抵消冷启动与切换成本。
- 另测已有 `--expert-misses staged --expert-dma-share 1`（即时 admit 路线）：
  首个请求即卡在 decode-ready 1、无输出/无完成（服务线程+图等待死锁），不再
  采用该路径。

结论：**否决图内 GPU LRU 原型**，代码不合并，生产保持 `--expert-misses mapped`
+ 现有 ExpertTier 轮次/自动缓存。原因是本机 12GB 下缓存槽只覆盖约 31% 专家，
  在本栈 MTP 验证（一次 pass 多 token、多专家）下 LRU 只多 2pp 命中，却引入每层
  同步 fill 与请求切换同步开销；Seppia 在 3090 上的 83–91% 命中依赖其更高槽位
  覆盖/工作负载结构，不能直接迁移到本机生产流量。
下一步：阶段 3 思考答案预留（`--thinking-answer-reserve` 等价物）。

## 第三轮阶段 3：思考答案预留 `--thinking-answer-reserve`（2026-12-22，已上线）

新增 `--thinking-answer-reserve N`（默认 0 保持旧行为；生产开启 512）：
- 仅当请求未显式设置 `thinking_budget` 时生效，按 Seppia 公式预留答案：
  `A = min(N, max(min(64, max_tokens/2), max_tokens/3))`。
- `apply_effective_thinking_budget` 在原有容量规则之上，当 `C > R + A` 时把有效思考
  预算截到 `min(原有效预算, C - R - A)`（C 剩余输出容量、R 关闭控制 token 数、A 答案
  预留）；显式 budget 请求不变，短/正常请求不受影响。
- 8092 对照（同参数 default-thinking-budget 8192 / reasoning-loop conclude）：
  - 行程题要求最终只输出 `ANSWER: HH:MM`，`max_tokens=512`：
    base `finish=length out=512 think=512`，无 ANSWER（思考吃光预算截断）；
    reserve `finish=stop out=351 think=341 content="ANSWER: 14:29"`。
  - 同题 `max_tokens=384`：base length 384/think384 无答案；reserve stop 265/think255
    `content="ANSWER: 12:57"`（答案完整；预算过小导致算错，说明小预算仍需合理）。
  - copyedit `max_tokens=1024`：base length 1024/think1024 截断在 `result_40`；
    reserve think682、总输出1024，留出约 341 tokens 给答案区（仍 length，因为完整
    60 行代码超出 1024 总预算，但不再全部耗在思考里）。
  - 短请求（sign_768）base/reserve 输出一致（finish=stop out=33）。
- 生产 `Start-Qwen4-Prod.ps1` 加 `--thinking-answer-reserve 512`；重启后
  8082/8081/8080 全 200，`/v1/models` args 确认含该参数。
- 部署包升级 v16：`config.ps1` 增 `ThinkingAnswerReserve = 512`，`start-qwen4.ps1`
  传递，`auto-setup.ps1` 生成默认值，`README.md` 说明。

## 第三轮阶段 4：弹性 KV VMM / L2 host / DFlash2 调研（2026-12-22）

### 弹性 KV VMM 与 KV 借给专家缓存（最值得做的后续工程）
- 现状：Qwen4 `allocate_attention_state` 按 `max_context=131072` 一次性 `DeviceBuffer`
  分配每层 paged KV 平面（rk4v4 runtime **1.90 GiB**，state 1070 MiB 还包含按
  `max_context/indexer_compress_ratio` 预分配的 indexer pooled keys 等），与当前上下文
  实际占用无关。NInfer 已有成熟 VMM 积木：`GrowableRegion`（固定 VA、按 granule
  映射/解除映射）、`EvictableKVPool`、`KvExpertLoan`（把空闲 KV 页借给弹性专家缓存，
  KV 需要时召回）、`ExpertDeliveryOptions::elastic`，但只在 Qwen3.5/3.6 program
  （`qwen3_5/program/program_impl.cpp`）、Flint、Gemma4 executor 中使用；Qwen4 完全
  没有接 `KvExpertLoan` / elastic cache，专家缓存仍是普通 `DeviceBuffer` 槽 + `ExpertCache`。
- 收益估算：rk4v4 131K KV 1.90 GiB ≈ 15.2 KiB/token。4K 上下文仅用约 60 MiB
  （可释放 ~1.84 GiB）、16K ~250 MiB（~1.65 GiB）、32K ~500 MiB（~1.40 GiB）、
  64K ~1.0 GiB（~0.9 GiB）。当前专家缓存 4.44 GiB / 3896 slots，若典型 16–32K 会话
  把空闲 KV 借给专家缓存可多 ~0.9–1.4 GiB 槽位（+20–30%），直接抬专家命中，且是
  Seppia 在 12–16 GiB 卡上做到 280–470 tok/s 的关键结构之一。
- 改造点与风险：1) Qwen4 的 KV 平面与 indexer pooled keys 改为固定 VA 的
  `GrowableRegion`/`EvictableKVPool`，按写入位置按 granule 映射（CUDA Graph 捕获的
  指针/block table 地址保持稳定）；2) Qwen4 专家缓存改成可收缩的弹性格：槽落在
  growable region，KV 需要 granule 时先逐出/搬回 host tables 再解除映射；需要把
  `KvExpertLoan` 的 `grow/shrink` 回调接到 `ExpertCache`（并复刻 reclaim/give_back
  的宽 prefill 槽池交互）；3) 131K 满上下文时 KV 最终要占满 1.9 GiB，专家槽必须
  能无损让出，不能 OOM；4) Windows WDDM 下 VMM 粒度/预留与 `cudaMemGetInfo` 的
  现有 auto 缓存预算（`kMargin=1536 MiB`）需重新校准。属于多日工程，不建议直接改
  生产，建议先做独立 8092 原型 + 16K/32K/128K needle 与复制编辑/计数 A/B。

### L2 pinned host KV / 会话停车
- Qwen4 已有 `--disk-kv-path 16G --disk-kv-restore` 磁盘会话水合（16K 重启 TTFT
  12.25s→2.29s），上下文缓存日志仍显示 `host 0 states, 0 B KV`（生产 `--host-cache-mib
  512` 主要被其他缓存路径占用，Qwen4 会话快照实际走磁盘）。可做的是把结果快照按
  Seppia 的 L2 pinned host slab 停放，省一次 NVMe 读；但 Windows WDDM 对 pinned host
  内存上限更严（Seppia README 建议 32GB+ Linux / 48–64GB Windows，且专家权重已 pin
  约 16 GiB），本机 12GB 场景收益仅冷重启几秒级，优先级低于弹性 KV；先不改。

### DFlash2
- NInfer 已有 DFlash2 权重加载/执行（`qwen3_5/load/dflash2.cpp`、`SpeculativeBackend::
  DFlash2`、KVMem 也支持单卡 DFlash2），但 Qwen4 核在 `qwen4_exp_core.cpp` 明确只允许
  `--spec mtp`（“drafts with its MTP block only”），没有 Qwen4-exp 目标模型适配器和
  本机 DFlash2 drafter 权重；Qwen4 的 hyper-connection/多流栈 + MTP 图捕获也需重做。
  DFlash2 权重会进一步挤占 12GB 下的专家缓存，且当前 MTP（4 draft + adaptive +
  ngram lookup）短文本已 ~60–70 tok/s，先作为远期选项，不启动移植。

### 结论
- 阶段 4 不直接改生产；首选后续预研排序：1) 弹性 KV VMM + `KvExpertLoan` 借槽给
  Qwen4 专家缓存；2) L2 host KV 停车（低优先级）；3) DFlash2（远期/需外部权重）。

## 第三轮阶段 4 原型：弹性 KV VMM + 弹性专家槽（2026-12-22，原型可用但暂不采用）

按阶段 4 调研落地了 `--elastic-kv` 原型（默认关闭，未合并）：
- Qwen4 稀疏注意力层的 dense-device KV 平面改为固定 VA 的 `GrowableRegion`，在 pass /
  MTP catch-up / draft / image load 前按已到达位置按需 map 并清零新 granule；MTP 层同步处理。
- `ExpertCache` 每层槽改为 growable region（固定 VA），`grow` 按需映射新槽；新增
  `shrink_elastic(bytes)` 在 KV 需要内存（free < need + 256 MiB 预留）时从槽尾解除映射
  释放 physical granule，槽中专家回退 host table；保留原有 slot pool 借贷/回收流程。
- 修正阶段 4 调研的估算：生产日志“KV runtime 1.90 GiB”其实是 state 1070 MiB +
  workspace 877 MiB；真正可释放的 dense KV payload 是日志里的 **830 MiB**（state 1070 内），
  所以理论上限是 +~700 slots（+16–18%），不是 +20–30%。

原型实测（8092，同配方 base vs `--elastic-kv`）：
- 启动：slots **3978→4611（+633，+15.9%）**，expert cache 4532→5252 MiB，
  workspace 877 MiB 不变（pool 借贷保留），free ~747 MiB。
- 命中：test_mtp 路由 pair 命中 60.6%→65.4%（+4.8pp），拷贝量 8.07→7.38 GB；
  copyedit 稳态 95.8%→97.0–97.1%；工具 62.8%→69.8%。
- 速度：计数 92.0→92.3（+0.3%）；散文 65.3→60.9（−6.7%，MTP 接受率轨迹也不同
  54.4%→49.2%，输出轨迹有差异）；16K needle decode 52.4→46.2（−11.8%，仅 26 个
  输出 token；prefill 1124→1177 +4.7%，命中不变）；copyedit 113.0→115.6 /
  118.2→116.2 / 118.1→116.3（基本持平）；工具 find-cache wall 2.3→4.2s
  （TTFT 1.1→3.0s，单次异常待复现），rename/compute-sum 持平。
- 长上下文正确性：16K/64K/100K needle 均命中；64K base decode 43.6/prefill 1159
  vs elastic 42.4/1158（几乎持平，64K 命中率两边相同 904k/2697k）；100K 触发 shrink
  （slots 4611→4471），needle 命中、请求后短请求正常。
- 结论：机制跑通（按需 KV、可回落专家缓存、100K 不 OOM），但 +16% 槽位没有转化为
  端到端 decode 收益（现有 ExpertTier side-stream 交换把 miss 成本隐藏了，当前负载
  不在专家缓存瓶颈上），且 VMM/shrink 带来复杂度和未解释的单次工具 TTFT 异常；
  **暂不采用，不合并**。原型 patch 保存在临时目录
  `qwen4-link/elastic-kv-prototype.patch`。若未来重启此方向，应先找 miss-bound 负载
  （媒体 t=1 解码、低匹配 profile/新领域）并补 reset 后 KV trim/缓存 regrow 与
  disk-kv 水合回归。

## 第三轮阶段 5：媒体请求预填 span + 解码 CUDA Graph（2026-12-22，已上线）

问题定位（生产 requests.jsonl 34 条媒体请求）：
- 所有媒体请求 `hit_med=0`、MTP 全程关闭（`set_media` 置 `mtp_follows=false`，MTP block
  只处理文本 cell）；3-4K 图片 prompt 预填 ~7.5-8.8s（约 500 tok/s），而文本 span 预填
  ~1.1-1.4k tok/s；>100K 媒体请求 TTFT 中位 **265.3s**（prefill 264.2s），decode 中位
  29.7 tok/s，3-4K 媒体 decode 中位 42 tok/s。
- 根因一：`prompt_step_tokens` 对 `r.media` 强制每次只处理 256-token chunk，媒体 prompt
  被拒绝进入 `forward_span`（layer-major 跨 chunk 复用专家 pool 拷贝），每个 chunk 都重复
  逐层拷贝未缓存专家到 slot pool。
- 根因二：`media_columns` 在 prompt 完成后不清除，`media_sequence` 永久为真，整个解码
  阶段无法捕获/复用 CUDA Graph（`--spec mtp` 仍不可用）。

改动：
- `forward_span` 支持媒体 prompt：按 chunk stage 时用 vision embeddings scatter 替换媒体
  token 嵌入；把每 chunk 的 3-axis RoPE 位置存入 `span_mrope`；attention 相按 chunk 恢复
  `mrope` 与三轴位置；每层专家阶段继续跨 chunk 分组复用 slot pool。
- 媒体 prompt 结束后在 `forward`/`forward_span` 清除 `media_columns`/`media_rope`（保留
  `rope_delta`），解码阶段恢复 CUDA Graph 捕获；MTP 仍按设计关闭（不触碰 `mtp_follows`）。
- `qwen4_exp_core.cpp` 的 `prompt_step_tokens` 不再对媒体强制 chunk，使用 prompt span 步长。

8092 A/B（同一构建/参数，base vs 改动后，输出内容与 reasoning 哈希完全一致）：
- 大图 920 prompt / max_tokens 128（颜色一问）：prefill **2126→883ms**（432.6→1042
  tok/s，**2.41×**），TTFT 2.3→1.0s，wall 3.44→2.01s，decode 57.6→66.0（+14.6%）。
- 长文本+图 2901 prompt：prefill **5958→2083ms**（487→1393 tok/s，**2.86×**），
  TTFT 6.0→2.1s，wall 6.33→2.37s；输出 'Red' 哈希一致。
- describe 915 prompt / max_tokens 256（输出 224 tok）：prefill **2068→814ms**（2.54×），
  decode 41.0→47.4（+15.6%），wall 7.63→5.51s；1141 字符全文哈希一致。
- 另一个 920 prompt：prefill 2111→825ms，decode 40.3→46.5（+15.4%）。
- 小图 104 prompt：prefill 605→548ms；decode 36.5→41.6（输出短波动）。
- 100K 长媒体（102,769 prompt：98K 文本 + 920-token 图）：prefill **83.2s**（1.24k
  tok/s）vs 生产 >100K 媒体基线中位 **264.2s**（约 **3.2×** 加速）；答案含
  `BLUE-FALCON-7391` 与 `Red`；随后再发 920 prompt 媒体请求 wall 1.87s、prefill 829ms、
  decode 62.5，引擎正常；未 OOM。
- 文本路径语义不变（媒体 scatter 循环为空、mrope 仍 false、`retire_media` 对无媒体
  prompt 无操作）；候选二进制 smoke：计数/16K needle 命中/复制编辑成功/工具调用合法。
- 代价：媒体序列解码会捕获 CUDA Graph，启动后首次捕获增加约 60-70 MiB 显存占用，
  free 仍保持约 600-700 MiB。

上线：源码已合入并重编 `ninfer-serve.exe`；无需新增启动参数（部署包 v16 脚本兼容），
生产重启后 8082/8081/8080 全 200。媒体请求仍不启用 prefix context cache（
`reusable = identity.reusable && !media`）与 MTP；这两项留作后续可选工作。

## 第三轮质量门：生产配置（rk4v4 + reserve 512）GSM8K/MMLU（2026-12-22，通过）

在 8092 用生产同配置（rk4v4、`--default-thinking-budget 8192`、
`--thinking-answer-reserve 512`、`--reasoning-loop conclude`、MTP + ngram lookup 等；
测试服务不挂磁盘 KV）复测：
- GSM8K 100（0-shot，末行 `#### 数字` 判分，max_tokens 1024）：**96/100 = 96.0%**，
  错题 12/16/62/85；与阶段 1 基线（rk4v4 base 96/100）一致。
- MMLU 100（0-shot，字母判分，max_tokens 768）：**85/100 = 85.0%**，错题
  7/10/11/24/27/34/40/47/51/62/63/80/81/92/99；与历史基线 85/100 一致。
- 结论：`--thinking-answer-reserve 512` 及此前 rk4v4/思考循环/媒体 span 等改动在
  该质量门上无回退。HumanEval 夹具当前不在 temp 目录，未跑。

## 第三轮阶段 6：媒体序列 MTP 解锁（2026-12-22，已上线）

问题：阶段 5 后媒体 prompt 预填 span/解码图已启用，但 `set_media` 仍把
`mtp_follows` 置 false，MTP block 只处理文本 cell；媒体 decode 47-66 tok/s，
低于文本 60-70 tok/s。根因是 MTP catch-up 只支持 1-D 文本 RoPE 与文本 token
embedding，未覆盖媒体 prompt 的三轴 mRoPE 以及 shift 一位后的 Vision embedding。

改动（`backends/ninfer/src/models/qwen4_exp/executor.cpp`）：
- `set_media` 不再关闭单卡 `mtp_follows`（`stop_drafting`/`--spec` 显式停止草稿时保持
  false；多卡仍关闭，Vision embeddings 在 rank 0）。媒体 prompt 预填时 MTP catch-up 跟随。
- MTP cell q 配对 stack[q] 与 token[q+1]：prompt 内 q 的 RoPE 用 `media_rope` 三轴
  （axis-major `[3,count]`，上传到新 `mtp_axes`）；prompt 后用 `position + rope_delta`；
  `draft` 步骤同样加 `rope_delta`。`mtp_pending` 保存 prompt 末尾 stack 的三轴 RoPE，
  供 draft step0 与首个 decode catch-up 使用。
- shifted vision embedding：若 cell 配对的 token[q+1] 是媒体 token，`mtp_pass` 在
  `embed_cells` 后用 `ops::scatter` 把 vision merged embedding 覆盖到该 cell 列（与主仓
  qwen3_5 `MtpAlignmentWindow::shifted_visual_overlap` 对齐）。
- `mtp_pass` 按 part 选择三轴/1-D RoPE（`AttentionInputs::axes`），新增
  `mtp_rope/mtp_axes/mtp_scatter` 缓冲与扩展 host staging。文本路径在 `media_rope` 为空时
  rope==positions、axes 为空、vision_runs 为空，语义与数值不变。
- 无需新增启动参数，部署包脚本兼容。

验证（8092，候选二进制）：
- 非 speculative（`--spec none`，去掉 expert-profile 夹具启动）与生产基线（`9a22d1d1`）
  的 6 个媒体 prompt 输出 content/reasoning 哈希**逐字一致**：small 104
  `f2b913415676`、large 920 `ba19e9c3d5f4/8eaa33a5fd30`、longtext 2901
  `ba19e9c3d5f4/06573d8f602e`、describe 915 `a6ffc61eb2a2`、describe_long 919
  `619ffea5ade0`、multi 986 `df58439cc283`。证明改动不改变 target/非 spec 路径。
- 注意：开启 MTP 后 greedy 输出与非 spec 不保证逐字相同：候选文本 3 个长 prompt
  （essay/story/math）spec vs nospec 的 content/reasoning 哈希也全部不同，这是引擎
  speculative 验证按 batch 宽度计算的既有数值特性；因此媒体 MTP 的验收用“非 spec 哈希
  不变 + 媒体 QA 正确率”，而非 spec-on 哈希相同。
- 媒体 QA（6 个合成图，spec-on）：red_circle / blue_circle / green_square /
  yellow_triangle / two_red / mixed_square 的颜色、形状、数量答案 **6/6** 正确，全部
  finish=stop，decode 57.8-80.5 tok/s，MTP accepted 55.9%-86.7%。
- 8092 A/B（同一候选构建，warm 后；base=阶段 5 生产 `9a22d1d1`，cand=媒体 MTP）：
  | 请求 | prompt | base prefill / decode | cand prefill / decode | wall base→cand |
  |---|---:|---|---|---|
  | small 104 | 104 | 792ms / 44.3 | 643ms / 68.8 | 1.92→1.26s |
  | large 920 | 920 | 818ms / 66.6 | 904ms / 80.6（+21.0%） | 1.93→1.84s |
  | longtext 2901 | 2901 | 2022ms / 129.6 | 2300ms / 123.3 | 2.29→2.56s |
  | describe 915 | 915 | 788ms / 49.1 | 872ms / 59.9（+22.0%） | 5.34→4.23s |
  | describe_long 919 | 919 | 811ms / 52.3 | 901ms / 70.4（+34.6%） | 9.49→5.67s |
  | multi 986 | 986 | 861ms / 45.7 | 973ms / 58.0（+26.9%） | 1.65→1.67s |
  - 预填代价：MTP catch-up 按 chunk 运行，媒体 prompt 预填慢约 **6%-11%**（920 图片
    +89~105ms，2901 图片 +278ms）；短输出（longtext 33 tok）wall 因预填代价变慢约
    0.27s，中长输出（describe/describe_long）decode 收益明显超过预填代价。
  - 冷启动首次媒体请求（新进程第一个请求）有一次约 2s 的额外初始化（warm 后 small
    TTFT 740ms）；后续请求正常。
  - >100K 媒体（102,769 prompt，max_tokens 256，spec-on）实测：无阈值时 prefill
    **94.5s**（vs 阶段 5 同题 83.2s，**+13.6%**），decode 41.6 tok/s（阶段 5 同题
    40.2，仅 +3.5%；长上下文 attention 让 4 步 draft + verify 变贵），MTP accepted
    44/54 (81.5%)。因此 MTP 对 >100K 媒体不划算（短输出还要多等 ~10s TTFT）。
    加入阈值：**prompt >65536 token 的媒体序列保持 mtp_follows=false**（单卡 ≤64K 才跟随）。
- 阈值生效复测（同 102,769 prompt，max_tokens 256）：prefill **82.1s**（阶段 5 同题
  83.2s，无回退）、TTFT 82.3s、decode 40.9 tok/s，日志无 mtp accepted（MTP 关闭），
  输出完整含 `BLUE-FALCON-7391` 与 `Red`；随后 920 prompt 媒体请求 MTP 恢复
  （accepted 27/43、decode 57.8、输出 Red），无 OOM。
- 按生产历史 36 条媒体请求估算（≤64K 媒体 prefill +8%、decode /1.30，>64K 无 MTP 变化）：
  ≤64K 的 29 条中 **27 条** wall 净变快（全部中位 +1.07s，正收益中位 **+2.53s**）；
  >500 输出 token 的 16 条中位省 **4.24s**；7 条 >100K 维持阶段 5 路径不变。生产媒体
  分布 <8K n=23、8-32K n=4、>100K n=7，收益集中在占多数的中短上下文。
- 文本路径回归：候选二进制 3 个文本 prompt（essay/story/math，max_tokens 384-512）
  MTP accepted 56.4%-88.3%，decode 59.1/60.1/79.2 tok/s，输出正常。

上线：源码合入并重编 `ninfer-serve.exe`；生产以新二进制重启并验证
8082/8081/8080 全 200。无需新增参数；部署包 v16 脚本兼容。媒体请求仍不启用
prefix context cache（`reusable = identity.reusable && !media`），留待后续。

## 第三轮阶段 7：媒体感知前缀缓存（2026-12-22，已上线）

问题：所有媒体请求 `request->reusable = identity.reusable && !media`，命中恒为 0；生产历史
12-18 01:47-01:58 有 26 条 msg=2..15、prompt 3.2K-10.6K、media=1 的多轮请求，每轮都从零
重算完整 prefix（单轮 TTFT 8-20s）；而 context cache 只按 token ids 做 key，媒体占位 token
相同但图片不同时不能安全复用。

实现（`qwen4_exp_core.cpp` + `executor.h/.cpp`）：
- `prefix_media_key(prompt, L)`：对每个 `content_digest`（媒体原始字节 SHA-256）+ modality +
  grid + patch_count + timestamps + token_spans，按 token 起点排序累积 mix64（与主仓
  `block_keys.cpp` 的 Vision key 同构）；无媒体前缀返回 0。`media_prefix_complete(prompt, L)`
  要求所有媒体 span 都在前缀内（后缀必须纯文本；本轮不支持后缀再含新媒体的复用）。
- `Stored` 增加 `media_key`；`stored_index/store_image/restore_stored/find_stored` 同时校验
  token 前缀、media_key 和 media_prefix_complete；媒体请求结束在 `finish()` 里先以
  `slot.anchor`/`slot.fed` 的 media_key 把 turn-closure 与 endpoint 镜像写入缓存，再清空
  实时 slot；`request->reusable = identity.reusable`。恢复媒体前缀后调用新增的
  `Executor::set_rope_delta(s, prompt.rope_delta)`，后缀纯文本 token 以 `position +
  rope_delta` 走文本 1-D RoPE 与 MTP catch-up；>64K 媒体仍按阶段 6 关闭 MTP。
- 磁盘 tier：媒体镜像用 `MediaFileHeader`（magic `NFNXIMG2`，多 8 字节 media_key，文件名
  混入 media_key）；文本镜像保持旧 `FileHeader`（magic `NFNXIMG1`），因此已有 62 个、
  7.75 GiB 磁盘缓存文件继续可扫描/读取；`restore_stored` 按 media_key 选择头部长度。
- 无新增启动参数；上下文缓存默认开启（生产 `--disk-kv-path/--disk-kv-restore` 下跨重启生效）。

验证（8092，候选二进制，同参数；请求日志 result 字段）：
- 同图多轮（红圈大图）：
  - turn1：prompt 920，hit 0，computed 920，TTFT 1.38s（prefill 0.82s + vision 0.33s），
    wall 2.29s，内容 Red。
  - turn2（同图+助手回复+文本追问）：prompt 983，**hit 916 / 93.2%**，computed 67，
    path `private_turn_closure`，TTFT **0.44s**（prefill 0.43s，vision 0），wall **0.78s**，
    内容 Yes。
  - turn3：prompt 1008，**hit 979 / 97.1%**，computed 29，TTFT **0.24s**，wall **0.51s**，
    内容 No。
- 同 token 异图防误命中（蓝圈同尺寸图，prompt token 数相同）：blue_turn1 hit **0**，
  path root，内容 **Blue**（未串用红圈状态）；blue_turn2 命中 blue 自己的状态 hit 916，
  computed 31，TTFT 0.23s，wall 0.49s，内容 Yes。
- 文本缓存回归：text_turn2 prompt 112，hit 23，computed 89，path `private_turn_closure`。
- 同二进制 `--no-prefix-reuse` 基线（去掉 `--host-cache-mib`）：7 个请求的 content 与缓存版
  完全一致；red_turn2 wall **1.30→0.78s**、TTFT **0.95→0.44s**（prefill 0.77→0.43s，
  vision 0.17→0）；red_turn3 wall **1.20→0.51s**、TTFT **0.93→0.24s**；blue_turn1 仍
  hit 0 / Blue；blue_turn2 wall **1.15→0.49s**、TTFT **0.91→0.23s**；text_turn2 hit 23
  （wall 2.06→2.16s，decode 主导）。
- 磁盘 tier：新目录下 6 个不同媒体前缀生成 11 个 `NFNXIMG2` 镜像（791 MiB）；重启进程后
  同图 turn2 仍命中 **911/938** token（computed 27，path `private_turn_closure`，TTFT
  0.88s、prefill 0.22s、wall 1.21s，内容 Yes），证明媒体镜像可跨重启恢复。
- 覆盖范围与限制：适用于同图片/多图历史 + 纯文本追问；每轮附带新图片（新媒体在后缀）本轮
  保持 miss（`media_prefix_complete` 拒绝，安全优先）；>64K 媒体镜像超过 host 预算或按
  阶段 6 关闭 MTP，不改变现有行为。

上线：源码合入并重编 `ninfer-serve.exe`；生产重启后验证 8082/8081/8080 全 200
（含旧磁盘缓存扫描兼容）。无需新增参数。

## 第三轮阶段 8：MTP block 纳入 slot pool（2026-12-22，否决）

思路：MTP catch-up 的宽调用（t=256）此前被 `index < layers.size()` 排除在 slot pool
之外，只在 host banks 上做 wide 调用；尝试把 MTP 层纳入 slot pool 分配/预取/双缓冲，
并在 `forward_span` 的 MTP catch-up 循环用 `span_hold` 跨 chunk 复用其 pool 缓存。

同窗口 8092 配对（base=阶段 7 `15b6abf4` 干净构建，cand=slot pool 原型；输出 content/
reasoning 哈希 6/6 完全一致）：
- 启动：workspace 877→**894 MiB**（pool 宽度含 MTP 层），expert cache 4532→4422 MiB
  （候选早运行约 2 分钟，桌面占用差异混入），free 718→651 MiB。
- 媒体 prompt 预填（prompt_ms）：small 104 547→663ms（该尺寸未走 pool，窗口噪声），
  large 920 943→934ms（+0.9%），longtext 2901 2318→2260ms（+2.6%），describe 915
  894→892ms（+0.2%），describe_long 919 934→929ms（+0.6%），multi 986 1020→980ms
  （+4.0%）。
- 结论：收益仅 0-4% 处于噪声级，低于采用标准；额外复杂度、+17 MiB workspace，且
  可能挤压 expert cache。**否决，已回退**；原型 patch 存 temp
  `qwen4-link/mtp-slot-pool-rejected.patch`。

## 第三轮阶段 9：媒体前缀缓存扩展——后缀含新媒体/共享文本前缀（2026-12-22，已上线）

问题：阶段 7 要求缓存前缀已包含全部媒体 span（`media_prefix_complete`），所以每轮附带
新图片的对话、以及“长系统提示文本前缀已缓存 + 新图片请求”仍全部 miss；`set_media`
也要求 sequence.position==0。

改动：
- `Executor::set_media`（`executor.cpp/.h`）允许在恢复前缀的位置 L>0 调用（仅要求
  L <= prompt token 数）；Vision tower 编码 prompt 的全部媒体项，建立全 prompt 的
  `media_columns`/`media_rope`；后缀预填按绝对位置取 Vision embedding 与三轴 mRoPE，
  MTP catch-up 用同一全 prompt media_rope 与 shift 后 vision_runs。
- `qwen4_exp_core.cpp`：`find_stored` 不再要求前缀含全部媒体，只校验 token 前缀和
  `prefix_media_key(prompt, L)`（前缀所含媒体的内容摘要/布局一致）；`Request::media_staged`
  控制首步：恢复前缀且所有媒体 span 都在前缀内→跳过 `set_media`（阶段 7 路径）；恢复
  纯文本前缀或含旧图前缀而后缀带新图→在 L 处调用 `set_media`。`media_key` 仍拒绝
  同 token 异图的状态复用。
- 无需新增启动参数。

验证（8092 候选二进制，request log 字段）：
- 阶段 7 回归：同图 turn1 prompt 920 hit0 → 文本追问 turn2 prompt 983 hit **916** /
  computed 67，path `private_turn_closure`，vision 0，TTFT 0.33s、wall 0.66s，答 Yes。
- 旧图+新图后缀：red turn1 → turn2 同对话追加蓝圈图问题（prompt 1866）：hit **916**，
  computed 950，path `private_turn_closure`，vision 0.33s（编码新旧两图），prefill
  1.18s，wall 2.02s，MTP accepted 29/37，decode 95.5 tok/s，答案 **Blue** 正确。
- 共享系统文本前缀+新图：先文本请求（长 system+短 user，prompt 522）hit0；再发同
  system+蓝圈图媒体请求（prompt 1413）：hit **506**，computed 907，path
  **`shared_stable_prefix`**，vision 0.17s（只编码新图），prefill 0.96s，答案 Blue 正确。
- 安全：fresh blue-only prompt 920（同 token 异图）hit 0，答 Blue，无串图。
- 同二进制 `--no-prefix-reuse` 对照：6 个请求的 content 全部一致；文本追问 turn2
  prompt_ms 962→328ms、TTFT 0.96→0.33s、wall 1.40→0.66s；旧图+新图 red_then_blue
  prompt_ms 1639→1182ms、TTFT 1.77→1.32s、wall 2.44→2.02s；共享系统前缀+新图
  sys_media_blue prompt_ms 1464→958ms、TTFT 1.46→0.96s、wall 1.78→1.27s；
  blue_only 与 sys_text 均 hit 0、时延一致。

上线：源码合入并重编 `ninfer-serve.exe`；生产以新二进制重启并验证
8082/8081/8080 全 200。无需新增参数；阶段 7 的媒体 key、磁盘 tier 与旧缓存兼容不变。

## 第三轮质量门补充：HumanEval-30（2026-12-22，通过）

- 夹具重建：从官方 `openai/human-eval` 的 `data/HumanEval.jsonl.gz` 下载 164 题，按
  `random.Random(42).sample(164, 30)` 排序生成 temp `bench_humaneval30.json`：
  HumanEval/1,6,7,8,22,23,26,28,35,40,50,55,56,57,59,62,70,71,87,107,108,114,129,139,
  143,151,152,155,161,163。
- 8092 用生产同配置（rk4v4 + reserve 512 + MTP/ngram 等，不挂磁盘 KV）：0-shot，
  prompt 要求仅输出单个 ```python 代码块，max_tokens 1024，temperature 0，
  presence/frequency 0；提取最后一个代码块 + 官方 `test` 追加 `check(entry_point)` 在独立
  子进程执行（15s 超时）。
- 结果：**HumanEval 30/30 = 100.0%**，总耗时 156s（平均 5.2s/题），out 81-1024 tokens
  （HumanEval/129 输出到 1024 上限但代码块完整并通过单测）。
- 与历史 30 题随机子集 30/30 口径一致；补齐后生产配置三项质量门为 GSM8K 96/100、
  MMLU 85/100、HumanEval-30 30/30。

## 第三轮阶段 10：后缀新媒体只编码新增图片（2026-12-22，已上线）

问题：阶段 9 在恢复前缀、后缀带新图片时，`set_media` 仍会编码 prompt 中的全部媒体项
（历史旧图也重新过 Vision tower），vision 时间随历史图片数线性增长。

改动（`qwen4_exp_core.cpp` 的 `prefill_step`）：
- 构造 `MediaItem` 时检查 `data.vision_items[i].token_spans`：若某媒体项的全部 span
  都结束于 `r.prefilled`（恢复前缀位置 L）以内，说明其媒体 KV/embedding 已在缓存状态中，
  跳过编码；只把含后缀 token 的媒体项（新图或跨前缀图像）传给 `Executor::set_media`。
- `set_media` 仍按传入的 items 子集从 vision column 0 编号并写入全 prompt 长度的
  `media_columns`（绝对 token 位置）；因此 `stage_inputs` scatter 的 source 列与 MTP
  catch-up 的 `vision_runs` 无需改动，也不会访问未编码旧图的列。
- 过滤后无媒体项时只置 `media_staged=true`，不调用 Vision tower。

验证（8092 同二进制配对 A/B，base=`f54741c5` 保存的 `ninfer-base-phase9.exe`）：
- 旧图+新图 `red_then_blue`（prompt 1866，hit 916，computed 950）：vision **0.34→0.17s**
  （-50%，编码媒体数 2→1），总 prompt_ms **1193→1006ms**（-15.7%，prefill 0.85→0.84
  不变），TTFT **1.32→1.14s**，wall **2.01→1.82s**；输出均 `Blue`。
- 不受影响路径：red_turn2_text hit916 vis 0；fresh blue_only hit0 vis 0.16/0.17；
  sys_text vis0；sys_media_blue hit506 vis 0.16——候选与阶段 9 基线一致（fresh
  red_turn1 的 vision 0.35/0.52 属桌面 GPU 窗口波动，路径未变）。

上线：源码合入并重编 `ninfer-serve.exe`；生产以新二进制重启并验证
8082/8081/8080 全 200。无需新增参数。

## 第三轮阶段 11：>100K 媒体前缀缓存（2026-12-22，上线）

问题：生产历史 7 条 >100K 媒体请求（115-124K token，消息数 102-116 递增）此前无法命中
前缀缓存：阶段 7/9/10 的媒体镜像在 102,769 prompt 时约 **843 MB**（920 token 时约
72 MB，线性约 7.7 KiB/token + ~65 MB 固定），超过 `--host-cache-mib 512` 的上限，
`store_image` 直接放弃。

排查（8092，`--host-cache-mib 1536`，阶段 7 代码但尚未做 anchor-only）：
- 102,769-token 媒体首轮：prefill 82.3s；一次请求竟产生 6 张 ~843 MB 镜像
  （`shared_at` 周边多个媒体边界 + anchor + endpoint，d2h 累计 5.06 GB，5 个写到磁盘）。
- 次轮命中 102765/102802 token，但匹配的 anchor 已被挤到磁盘；磁盘恢复 843 MB 使
  TTFT **10.97s**、wall 14.24s（仍比无缓存 82.86s/83.7s 快，但可更好）。

改动：
- `qwen4_exp_core.cpp`：媒体请求只保留 turn-closure anchor 镜像
  （`retire(..., anchor_only=r.media)`，不再存 endpoint）；`prefill_step` 的 shared_at
  存储跳过含媒体的前缀（`prefix_media_key != 0`），仅保留纯文本共享前缀（key=0）。
  这样每个媒体请求只写 1 张镜像，活跃会话的 anchor 留在 host、旧会话镜像溢出到磁盘。
- 生产配置 `--host-cache-mib 512 → 1536`（`Start-Qwen4-Prod.ps1` 与部署包默认同步）：
  1536 MiB 有界 pinned host 预算能放下一张最大上下文媒体镜像（131K 约 1.08 GiB），
  不再需要 1 GB+ 多份），避免 WDDM 无界 pinned OOM 的同时让活跃 >100K 媒体状态驻留 host。
- 无需新启动旗标；媒体 key/磁盘 `NFNXIMG2` 格式与旧缓存扫描兼容不变。

验证（8092，102,769-token 媒体 prompt，`long-messages-98k` + 红圈大图）：
- 首轮：prefill **81.75s**，TTFT 82.86s，wall 83.7s，out 43，内容含 `BLUE-FALCON-7391`/`Red`；
  仅存 1 张 anchor（843 MB），host 驻留（d2h 2 次来自首轮+次轮各自 anchor）。
- 次轮同图文本追问（prompt 102,802）：**hit 102,765 / 99.96%**，computed 37，
  path `private_turn_closure`，TTFT **0.33s**（prefill 0.28s，vision 0，843 MB h2d
  恢复约 0.05s），wall **0.85s**，内容 `Yes.` 正确。
- 对比：同配置未做 anchor-only 时 TTFT 10.97s / wall 14.24s；无缓存基线 TTFT 82.86s /
  wall 83.7s。即 >100K 媒体次轮 TTFT 约 **250×**、wall 约 **98×**。
- 风险与边界：host cache 1536 MiB 为有界预算（不同于旧版无界 3 GB+ pinned OOM）；
  单会话活跃 anchor 驻留 host，多会话切换时旧镜像走磁盘（恢复约 10s 级，仍远快于
  80s 级 prefill）。>64K 媒体 MTP 仍按阶段 6 关闭。

看板修复（用户反馈数据滞后）：
- 根因：看板 HTML 仍写死阶段 1 的 rk2v4-e8 A/B、v15、旧质量数字；`status()` 仍用
  `abkv2q-*.log` 判断测试状态；`parse_engine_log` 每次读完整日志；`/api/status` 无
  `Cache-Control`；且本阶段/质量门测试期间生产按流程暂停，看板正确显示“生产未运行”
  但用户看到的是旧内容。
- 修复 `dashboard_server.py`：更新质量卡（GSM8K-100 96%、MMLU-100 85%、HumanEval-30
  30/30、媒体 QA 6/6）、阶段 3/5/6/7/9/10/11 成果与历程、配置快照（reserve 512、
  host-cache-mib 1536、v16）；去掉旧 A/B 卡片与 ab 接口；`status()` 用 4 路并发健康检查
  并 8092 实时识别测试；引擎日志只读首 256 KB（cache/capacity/status）与尾 256 KB
  （tail）；请求缓存键改为 `(mtime_ns, size)`；响应加 `no-store`；前端 3 秒刷新；
  生产恢复后实时显示 8080/8081/8082 全绿。

上线：源码合入并重编 `ninfer-serve.exe`；生产配置 1536 与部署包同步；生产重启后验证
8082/8081/8080 全 200 与看板 8099 实时刷新。

## 第三轮阶段 12：KV cache 切换 NVFP4（2026-12-22，已上线）

背景：用户决定只把 KV cache 做 NVFP4 量化，权重保持 IQ3_XXS。Qwen4-exp 的通用 KV 路径
已支持 `KvCacheStorage::Nvfp4Group16`（head_dim 256），无需改代码，直接 `--kv-dtype nvfp4`。

显存/布局（8092 启动日志）：
- NVFP4 每 token 每头：K/V 各 `128 B codes + 16 B E4M3 G16 scales` = 288 B/head；
  rk4v4 为 K 136 B + V 144 B = 280 B/head，因此 NVFP4 略大。
- state 1070→1094 MiB，workspace 877→879 MiB，KV runtime 1.90→1.93 GiB，
  expert cache 4626→4600 MiB（free 窗口 705 vs 754 MiB，自动缓存随窗口波动）。
- `--host-cache-mib 1536` 仍能容纳单张最大上下文媒体镜像（约 1.1 GiB）。

同窗口配对 A/B（8092 同二进制 `38a1494e`，rk4v4 vs nvfp4）：
- 计数：92.0→92.4（+0.4%），MTP 97.7%→98.6%。
- 散文：65.3→59.7（−8.6%，MTP 接受率 54.4%→50.1%；另一轮 63.6→61.5，−3.3%），
  短样本/量化后草稿接受率轨迹有差异。
- 16K needle：decode 52.8→55.3（+4.7%），prefill 1147 持平，needle 判定均正确。
- copyedit：113.3/118.7→112.9/118.1（约 −0.4%，持平）。
- 工具调用：三题均合法（find-cache/rename/compute-sum）。
- 质量门（生产配置 8092，nvfp4 KV）：
  - GSM8K 100：**98/100 = 98.0%**（rk4v4 基线 96/100；misses 12/87）。
  - MMLU 100：**89/100 = 89.0%**（rk4v4 基线 85/100；misses 7/10/24/27/34/40/47/62/63/89/92）。
  - HumanEval-30（seed 42 子集）：**30/30 = 100.0%**（162s，全部通过）。
- 结论：按用户决定采用 NVFP4 KV。质量门优于 rk4v4（+2/+4），计数/复制编辑/needle
  持平或略升；代价是 KV runtime +30 MiB、prose MTP 接受率略低；模型权重未改动。

变更：
- 生产脚本 `Start-Qwen4-Prod.ps1`：`--kv-dtype rk4v4 → nvfp4`。
- 部署包 config.ps1/auto-setup.ps1/README.md 的 `KvDtype` 默认改 `nvfp4`，生成
  `qwen4-oneclick-deploy-v18.zip`，BILIBILI 链接更新到 v18。
- 看板配置快照/质量卡/时间线更新为 nvfp4 与 98/89，部署包版本 v18。
- 磁盘上下文缓存按 kv dtype 分 profile 目录：旧 rk4v4 缓存（7.75 GiB）保留但不再命中，
  新 nvfp4 profile 目录首次启动为空，后续按需生成。

上线：生产重启后验证 8082/8081/8080 全 200，日志 capacity 为 nvfp4 / runtime 1.93 GiB；
媒体缓存实测：首次红圈大图 prompt 920 hit0（content 含 `Red`）；同对话追加蓝圈新图
prompt 1862，hit **916** / computed 946，path `private_turn_closure`，vis 0.17s，
TTFT 1.19s，MTP accepted 30/32；fresh 蓝圈请求 content 含 `Blue` 正确。磁盘缓存按
kv dtype 分 profile，新 nvfp4 目录首次为空、按需生成；旧 rk4v4 缓存保留但不命中。

## 第三轮阶段 13：NVFP4 下 MTP 投机参数与 MTP 层独立 KV 精度（2026-12-23，否决）

背景：阶段 12 切 NVFP4 KV 后散文 decode 有退化迹象（65.3→59.7 tok/s，接受率
54.4%→50.1%）。按建议依次尝试：① NVFP4 下重调 MTP 投机参数；② MTP 层 KV 独立精度
（目标层保持 NVFP4，MTP 层用 rk4v4/int8）。两项目标都是恢复散文吞吐，不改目标层精度。

① MTP 投机参数扫描（8092，`ab_mtp_sweep.py`）：
- 发现这轮脚本直接复用了 `smoke_media_opt.BASE`，其中仍是 `--kv-dtype rk4v4`，
  因此只测到 rk4v4 基线上的 `--draft-min-p 0.5/0.3/0.7` 差异，不能作为 NVFP4 结论。
- rk4v4 上 base/0.3/0.7 散文 61.5–65.6 / 59.3–62.7 / 60.4–? tok/s，接受率波动
  49–66%，差异在单请求噪声内；NVFP4 下的受控参数扫描未再做（动因见下）。

② `--mtp-kv-dtype` 原型（已实现并编译，最终回退）：
- 改动：`serve_options`/`engine_options`/executor 选项加入 `mtp_kv_cache`；
  `LayerState` 记录各自 KV storage/layout；`allocate_attention_state`、`kv_view`、
  staging 按层 layout 分配；profile 名加入 `mtpkv` 避免与旧镜像混用。
- 8092 同二进制配对 A/B（目标层 nvfp4，`test_mtp.py`，每变体 2–4 轮）：
  - 基线 nvfp4（4 轮）：count 92.0/89.8/91.6/91.4；prose 53.5/59.3/57.2/57.4
    （接受率 49.5/60.2/51.1/51.1%）；needle decode 41.1/41.8/50.2/50.3。
  - MTP 层 rk4v4：state 1092 vs 1094 MiB，KV runtime 1.92 vs 1.93 GiB；
    count 91.9/91.6/92.4/70.4；prose 57.9/58.5/52.6/61.1（接受率
    51.2/51.7/46.7/62.3%）；needle decode 45.3/45.6/39.3/39.6。
  - MTP 层 int8：state 1158 MiB（+64）、workspace 943（+64）、KV runtime 2.05 GiB
    （+0.12）；prose 52.2/57.9、needle 39.8/40.6，内存更大且无收益。
- 结论：基线自身 run-to-run 波动（prose 53.5–59.3、needle 41–50、接受率 49–60%）
  已覆盖 rk4v4 MTP 层的均值差（prose 均值 57.5 vs 56.9），int8 明确更差；无法验证
  “MTP 层 KV rk4v4 恢复散文退化”。**否决并回退**，不进入生产配置；原型 patch 保留在
  临时目录 `mtp-kv-dtype-rejected.patch`（未提交）。

后续若再查 NVFP4 散文波动：应先用更长样本（≥3 轮×固定 prompt/seed）降低单请求
方差，再谈 MTP 参数或 MTP 层精度；当前不把噪声级差异合入。

## 第三轮阶段 14：>100K 媒体磁盘镜像恢复加速（2026-12-23）

问题：阶段 11 后，活跃会话的 >100K 媒体 anchor 驻留 pinned host，命中恢复约 0.3s；但
host 预算（1536 MiB）只能放一张约 0.85 GiB 的最大镜像，多会话切换或重启后从磁盘 tier
恢复旧 anchor 需要读 803.5 MiB（rk4v4 实测镜像大小）。旧实现 `restore_stored()` 用
`std::ifstream` 同步逐页 8 MiB 读取，段耗时定位（8092，Q4_CACHE_TRACE，C: NVMe 冷缓存）：
`room=0.000s pin=0.052s read=4.547s h2d=0.129s total=4.729s`——**read 占 96%**。

根因（同机微基准 `io_bench.cpp`，803.5 MiB 冷文件，另建 NO_BUFFERING 冷副本）：
- `std::ifstream` 冷读：C: NVMe 5.0s（170 MB/s），I: RAID 10.9s（74 MB/s）；
- 缓冲 `ReadFile` 8 MiB 顺序：C: 0.52s（1.55 GB/s），I: 1.09s（735 MB/s）；
- 缓冲 overlapped `ReadFile` depth=8（IOCP/重叠）：C: 0.325s（2.47 GB/s），
  I: 0.614s（1.31 GB/s）；
- 说明瓶颈是 `ifstream` 读路径而非磁盘本身（I: RAID 物理 NO_BUFFERING 为 471 MB/s）。

改动（`qwen4_exp_core.cpp`，仅磁盘 tier 恢复路径，不改模型/KV/缓存格式）：
- `restore_stored()` 用现成的 `FileReadQueue`（Windows IOCP overlapped 定位读，
  depth=8）把镜像数据段按 `kHostPageBytes` 直接读入 pinned pages；失败时与旧路径一样
  归还 pages 并返回 false。
- 保留 `Q4_CACHE_TRACE` 环境变量开启的 `[cache]` 分段计时日志（默认关闭，不影响生产
  日志）；不改 `--disk-kv-path`/`--disk-kv-restore` 语义，不改磁盘镜像格式与 profile。

验证（8092，rk4v4 既有 803.5 MiB 镜像，I: 生产同款磁盘路径，冷缓存）：
- 旧 `ifstream` 基线（8092，C: NVMe 冷缓存，803.5 MiB 镜像）：
  `room=0.000s pin=0.052s read=4.547s h2d=0.129s total=4.729s`，TTFT 5.35s；
  微基准冷读 C: 4.713s / I: RAID 10.869s（74 MB/s）。
- 新 `FileReadQueue` 读取（8092，I: 生产同款 RAID 路径，用 `mkCold` NO_BUFFERING
  生成冷副本并让引擎启动读盘清掉缓存）：
  - depth=8：`read=2.362s h2d=0.040s total=2.455s`，TTFT 3.34s。
  - depth=覆盖整张镜像页数（101，消除每 8 页的批次屏障）：
    `room=0.000s pin=0.053s read=1.871s h2d=0.127s total=2.051s`，TTFT **2.77s**，
    wall 3.20s，answer `Yes.`，hit **102765/102802**，path `private_turn_closure`。
  - 同进程随后同请求：`restore host 804.0 MiB read=0.000s h2d=0.032s total=0.032s`，
    TTFT 81ms，answer `Yes.`（host 命中路径未回退）。
- 对照旧实现 I: 冷读（阶段 11 实测磁盘恢复 TTFT 10.97s / wall 14.24s；微基准
  `ifstream` I: 10.87s）：本次冷恢复 read 1.871s ≈ 430 MB/s，已接近该 RAID
  NO_BUFFERING 顺序读物理上限（471 MB/s），软件读路径不再是主瓶颈。
- 结论：>100K 媒体旧 anchor 的冷磁盘恢复总耗时 4.7–10.9s → **2.05s**（I: 端到端
  TTFT 约 2.8s），host 热命中保持 0.032s；不改镜像格式/缓存语义/模型质量。

生产恢复与对应关系：生产 nvfp4 profile 的镜像尺寸与 rk4v4 略有差异（约 +3%），但读取
路径相同；host 命中路径未变（0.032s h2d）；媒体缓存/质量门不受影响。

## 第三轮阶段 15：>100K 媒体预填 profiling 与候选优化（2026-12-23，候选否决）

背景：阶段 11 的 >100K 媒体 prompt 首轮预填约 81–82s（~1.25k tok/s），是单请求最长
延迟；阶段 12 切 NVFP4 KV 后首轮仍需约 81s。本轮先在 8092 做分段 profiling，再测候选。

profiling（`Q4_PREFILL_PROFILE=1`，CUDA events 每 span 计 attention/GDN、MoE、其他）：
- 8092 nvfp4、`--prefill-chunk 256`、102,769-token 媒体 prompt（long-messages-98k + 红圈大图）：
  prefill **80.3–81.3s**（1255–1274 tok/s），51 个 span（50×2048 + 363）。
- 分项（80.3s 口径）：**GDN 26.1s（32.5%）**、**QSA 32.5s（40.5%）**、**MoE+专家拷贝
  21.5s（26.8%）**、其他 0.2s；attention/GDN 合计 73.0%。
- 随上下文变化：每 span GDN ~500ms 基本恒定；QSA 从 span0 311ms（≤512 blocks 走快路径）
  升到 span49 **810ms**（indexer select 的 4 遍直方图/压缩随 blocks 线性增长）；
  MoE ~425ms/span 恒定（专家池拷贝与计算已被双缓冲/热缓存大部分掩盖）。

候选 1：`--prefill-chunk 512`（span 4096，专家拷贝次数减半）：
- prefill 77.32s vs 81.87s（**−4.5s / −5.6%**），TTFT 77.55 vs 82.11s；
- 代价：workspace 879→1439 MiB（+560），KV runtime 1.93→2.47 GiB，expert cache
  4553→3946 MiB（−607），free 750→762；收益仅 5% 且长期 decode 缓存缩水。
- **否决**：显存代价过大，且阶段 2 文本 A/B 已验证无净收益。

候选 2：QSA indexer select 压缩阶段加速（`qsa_indexer.cu`）：
- 把每 512 blocks 两次 `cub::BlockScan` 的有序压缩改为 warp 连续分段 + ballot/popc +
  16 个 warp 计数扫描；保持输出升序与并列取低 block 的精确语义。
- 正确性：`qsa_indexer` 单元测试（FP64 oracle、ties、147500 capacity、CUDA Graph 重放）
  **PASS**。
- 性能（8092 同配置 profile）：QSA 32.2s vs 32.5s，总 prefill 80.0s vs 80.3s，差异
  在单次噪声内；说明 select 主导部分是 4 遍直方图与 scoring，不是压缩扫描。
- **否决并回退**（patch 存临时目录 `qsa-select-compaction-rejected.patch`，未提交）。

结论：当前 >100K 预填瓶颈是 73% 的 attention/GDN/QSA 计算与 27% MoE（主要是计算，
不是专家拷贝）；低风险的 span/chunk 参数和 select 压缩无实质收益。进一步提速需要重构
QSA indexer 评分/选择或 GDN/MoE 内核，属于高风险大工程，暂不投入。保留默认关闭的
`Q4_PREFILL_PROFILE` 分段 profiling 以便后续复测。

## 第三轮阶段 16：Qwen4 权重 NVFP4 可行性 spike（2026-12-23，只读调研，不启动实现）

1. 官方 checkpoint：`nvidia/Qwen4-35B-A3B-NVFP4` 为 W4A4 routed experts + FP8 ngram +
   BF16 其余（46.88GB，Blackwell/vLLM 官方口径，48GB+ 显存目标）。
2. 量化位宽：当前生产 IQ3_XXS 为 `gguf_iq3_xxs` block 256 / 98B = **3.0625 bpw**；
   NVFP4 为 4 bit + E4M3 group-16 scale（0.5 bit）= **4.5 bpw**，权重体积/主机内存/
   H2D 拷贝量约 **+47%**。本机 32GB RAM + 12GB GPU 走 host-resident 专家，权重更大
   直接恶化内存余量与 PCIe 拷贝（预填 MoE 已占 27%）。
3. 硬件：NInfer 的 NVFP4 A4 内核要求 sm_100a/sm_120a（运行时错误
   `NVFP4 A4 execution requires an sm_120a GPU`）；RTX 3060 为 sm86，无原生 FP4
   tensor core。A16 权重路径在 sm86 只有软件 codec 回退（逐元素 dequant），无法获得
   FP4 算力收益。
4. 运行时缺口：Qwen4-exp 的 `ExpertTable` 只接受 GGUF block banks（`make_table` 检查
   `is_gguf`），`bind_moe` 对 host 专家选择 Pinned GGUF 或 native 格式；`src/ops` 下
   没有 Qwen4 MoE NVFP4 grouped-GEMM 内核（dense projection 有 NVFP4 A16/A4 路径，
   MoE 专家路径没有）。
5. 转换器缺口：`official_recipes.py` 有 `qwen3_6_35b_a3b_nvfp4` 先例（routed + shared
   专家用 `import_encoded` 从 ModelOpt checkpoint 导入 NVFP4，`sources/compressed_tensors.py`
   处理 ModelOpt scale/divisor），但没有 Qwen4 NVFP4 recipe；`qwen4_exp.py` /
   `qwen4_exp_gguf.py` 适配器也不读取 ModelOpt NVFP4 源布局。
6. 结论：在 RTX 3060（sm86）+ 12GB VRAM + host-expert 架构下，权重 NVFP4 既没有硬件
   FP4 算力，又比 IQ3_XXS 更大、更占主机内存和 PCIe 带宽，投入（新 NVFP4 MoE 内核 +
   ModelOpt recipe）收益为负；**不启动实现**。仅在换原生 FP4 GPU 或精度驱动且用户
   明确接受更大足迹时再评估。

## 第三轮阶段 17：>100K 媒体预填——hyper-connection 批量化（2026-12-23，已上线）

细分 profiling（`Q4_PREFILL_PROFILE=1` 增加 run_gdn/run_qsa 内部 CUDA events；8092 nvfp4、
chunk256、102,769-token 媒体 prompt，基线 81.31s）：
- attention/GDN 59.57s（73.3%）、MoE 21.53s（26.5%）、其他 0.20s。
- 内部细分：GDN=26.79s（proj 5.65 / conv 0.77 / dnet 1.59 / out 2.47），
  QSA=32.78s（proj 1.91 / indexer 7.78 / **sparse attention 19.47** / out 0.76）；
  **hyper-connection + PLE 等未细分项 19.17s（23.6%）**，是单项最大开销之一。
- 原因：`forward_span` 对每个 256-token chunk 的每层各调用一次 `hyper_connection_read` 与
  `hyper_connection_write_read`，每个 span 40 层 × 8 chunk × 2 = 640 次通用 2048/256
  hyper 调用；每次通用路径都会重新解量化 Q8 down/up（约 8MB BF16 写回）并启动多组小
  GEMM/kernel。

改动（`executor.cpp`，仅 `forward_span` 的预填调用方式，不改算子数学/权重/格式）：
- 每个 span 仍按层处理：先对 PLE 层的 chunk 依次 `run_ple`（把 PLE 注入 stack），
  然后把 attention 阶段的各层按 **1024-token hyper tile**（4 个 chunk）批量执行：
  1) 对整 tile 的连续 stack [hidden,4,tile] 调用一次 `hyper_connection_read` 生成
     attention 的 mixed/inject；
  2) 各 chunk 的 GDN/QSA 结果写入 `span_attn_y`（新增 BF16 tile buffer，1024 tokens，
     约 4 MiB）对应切片；
  3) 对整 tile 调用一次 `hyper_connection_write_read` 写回 stack 并生成 MoE 的
     mixed/inject（inject 原地复用，generic 路径按流序安全）。
- MoE 分组与 `hyper_connection_write` 保持原逻辑；`workspace_bytes` 为 hyper tile
  1024 tokens 预留 workspace（现有峰值已覆盖，实际只多 4 MiB `span_attn_y`）。
- 保留细分的 `Q4_PREFILL_PROFILE` 事件（默认关闭）。

A/B（8092，nvfp4/chunk256，102,769-token 媒体 prompt，同构建口径）：
- 基线 prefill 81.8s（prompt_ms 81868.7 / 81791.3ms；TTFT 82.1s）→ 批量化后
  **prompt_ms 78992.5ms（prefill 78.65s，TTFT 79.19s，wall 79.46s）**，约 **−2.9s / −3.5%**；
  分段：att 59.57→56.90s（hyper+PLE 19.17→16.94s），GDN 26.79→25.00s，QSA 32.78→31.90s，
  MoE 21.53→21.38s。
- 显存：state 1094 MiB、workspace **879→883 MiB**（+4，仅 span_attn_y），capacity
  runtime 1.93 GiB、free 约 764–790 MiB；expert cache auto 在 4506–4549 MiB 波动。
- 输出：content 尾部与基线一致（`The user asks two questions: 1`）；媒体 smoke 5 项：
  small/large/longtext 均答 `Red`，describe 内容连贯一致，large2 命中 916 tokens（TTFT 48.8ms）；
  large 920-token fresh prefill 869ms（1058 tok/s），longtext 2901-token 2213ms（1310 tok/s）。
- 质量门（8092 nvfp4 生产同配）：GSM8K-100 **98/100**（misses 与阶段 12 完全相同：
  12/87）、MMLU-100 **89/100**（misses 与阶段 12 完全相同）、HumanEval-30 **30/30**
  （176s）；数值结果与阶段 12 nvfp4 基线逐题一致，质量不降。

上线：提交并在干净重编后恢复生产，验证 8082/8081/8080 全 200、capacity nvfp4 /
runtime 1.93 GiB、媒体缓存后缀命中 916 与看板实时刷新。

后续可做（未实施）：QSA sparse attention 预填内核（19.5s，NVFP4 KV 每 query 重复解量化）
与 hyper generic 的小 token（decode/verify）专用 Q8 GEMV 路径（避免每步解量化 8MB 权重）。

## 第三轮阶段 18：decode/verify hyper-connection 窄 token Q8 直读路径（2026-12-23，否决）

动机：阶段 17 后继续 profiling 发现 decode/verify（tokens≤8）的通用 2048/256 hyper 路径每次
调用都把 Q8 down/up 解量化成 BF16（每读约 8MB 写回 + 2 个 cuBLAS GEMM + 多个小 kernel），
每层 2 次/每轮 40 层。已有 2560/320 窄 token 路径直接读 Q8；把该思路模板化到 2048/256。

原型与微基准（`hyper_connection.cu`，已回退，patch 存临时目录
`hyper-narrow-q8-rejected.patch`）：
- 将 `hc_down_narrow_q8_kernel` / `hc_up_mix_q8_kernel` 模板化为 Hidden/Lowrank；为
  2048/256 增加 tokens≤8 的 Q8 直读路径（`narrow_q8_products`），保留 2560/320 原行为。
- `hyper_connection` 单元测试 PASS（2048/256 Q8、graph、fused write-read、BF16 round 变体）。
- 微基准（Q8 2048/256）：T=1 read 0.1048→0.0293ms、write_read 0.1307→0.0366ms
  （约 3.6×）；T=5 read 0.1381→0.0443ms、write_read 0.1174→0.0429ms。

引擎 A/B（8092 nvfp4、host-cache1536，base=7211da58 与新路径可执行文件同窗口）：
- 计数 decode 96.5/96.4 → **107.4/107.3 tok/s（+11.3%）**
- 散文 60.8/60.7 → **77.8/77.8 tok/s（+28.0%）**，MTP 接受 51.1%→59.9%
- 16K needle decode 52.3/53.9 → **59.2/63.6 tok/s**，needle 命中 True
- copyedit 111.8 → **130.0 tok/s（+16.3%）**，rename/lines 校验通过
- workspace 883 MiB、KV runtime 1.93 GiB 不变。

质量门（8092 nvfp4 生产同配，单引擎同启）：
- 第一版 FP32 精确 Q8：GSM8K **99/100**，MMLU **86/100**（基线 89），
  HumanEval **28/30**（基线 30/30，失败 129/163）——**未过质量门**。
- 第二版复现宽路径的 BF16 中间舍入（Q8 权重/归一化激活/low/up 输出四舍五入到 BF16）：
  单元测试 PASS；对拍窄路径 vs 宽路径 T=5：inject **逐位相等**，mixed **7/10240 个 BF16
  元素差 1 ulp**（FP32 累加顺序差异）；靶向回归 HumanEval 129/163 恢复 PASS，但 MMLU
  5/11/53 仍 MISS（基线这三题正确）。未再跑完整门（靶向已确认不回基线）。

否决原因：宽路径的 BF16 cuBLAS 张量核累加顺序无法用标量 GEMV 逐位复现，哪怕 0.07% 的
1-ulp mixed 差异也会在多 token 生成中改变少数 MMLU/HumanEval 决策；“不降质量”要求不能
接受。**回退，不合入**。另测 QSA sparse attention 最大 shared carveout：qsa_attn
19.22→19.01s（约 −1%，噪声级），同样未保留。
如未来重启此方向：保持 cuBLAS 精确数学、把反量化后的 BF16 权重缓存到持久显存（80 个
hyper bank 约 640 MiB，估计 decode +5–7%，但会压缩专家缓存），或复刻 cuBLAS MMA 累加
顺序；两者成本/收益需再权衡。

## 第三轮阶段 19：decode/prefill 微调与 NVFP4 稀疏注意力 16 维反量化（2026-12-23）

1. `--lookup-ngram` 12/16 对照 8（8092 nvfp4，`test_mtp`+`test_lookup`）：
   - lookup 12：copyedit decode 113.2 tok/s / wall 23.0s；lookup 16：113.5 / 23.8s；
     基线 8：111.8 / 19.6s；count/prose/needle16k 均在噪声内（count 95.8–96.7 vs 96.4，
     prose 59.4–61.3 vs 60.7，needle 50.1–55.3 vs 52.3–53.9）。
   - 无收益，保持 `--lookup-ngram 8`。

2. NVFP4 sparse attention 的 16 维一次反量化（`sparse_attention.cu`，已合入）：
   - sparse attention staging 把 K/V 每个 16 维块原为两次 `kv_cache_nvfp4_dequant_f16x8`
     （两次 scale 表查找/FP32→half2、两次 4 字节 code 加载）；改为
     `nvfp4_dequant_f16x16`：一次 8 字节 `uint2` 加载 + 一次 scale 转换，再做相同的 8 次
     E2M1→FP16 half2 乘；sm100+ 与 sm86 两条实现路径都保持与原逐值运算一致。
   - 位精确验证：`test_sparse_attention` 单元测试 **PASS**；固定 384-token 生成请求在
     base/cand 的 content+reasoning SHA-256 完全相同（`7fbed3e1...`），`test_mtp`/copyedit
     的 count/prose/needle/MTP 计数逐项一致（decode 差异在 0.3 tok/s 内）。
   - 102K 媒体 prompt 配对 profile（8092 nvfp4/chunk256）：
     `qsa_attn` **19.10→18.68s（−0.42s / −2.2%）**；spans 总时长 78.08→77.78s（−0.30s，
     余量在其他分项噪声内）；prompt_ms 78,512→78,364ms；workspace 883 MiB、
     KV runtime 1.93 GiB 不变。
   - 保留：代码量小、数学逐值不变、零质量风险，直接减少 NVFP4 稀疏注意力解码指令。

上线：提交并在干净重编后恢复生产，验证 8082/8081/8080 全 200、capacity nvfp4 /
runtime 1.93 GiB、媒体缓存后缀 hit 916 与看板实时刷新。

## 第三轮阶段 20：持久缓存 BF16 hyper 权重（2026-12-23，已上线）

动机：阶段 18 的窄 Q8 直算 decode 提速 +11–28% 但改变舍入/累加顺序导致质量门未过；
本阶段改为保持宽路径的精确 cuBLAS BF16 数学，只消除每次 decode/verify 调用的
Q8→BF16 反量化（每层 2 次调用 ×40 层，每次解量化约 8 MiB 写回 + 2 个 kernel）。

改动：
- `HyperConnectionMatrix` 增加可选 `cached_bf16`；`hyper_connection_read/read_generic`
  的 down/up operand 若存在缓存直接使用，否则仍走原解量化；inject 保持 Q8 路径不动。
- 新增 `hyper_connection_cache_bf16(matrix, values, destination, stream)`，复用
  `hc_dequantize_q8_kernel`（与每次调用相同的舍入）。
- `HcPlan` 持久持有 `down_bf16`/`up_bf16`（84 个 bank：40 层 ×2 + final_mixer +
  MTP 层 ×2 + MTP final_mixer），在 `allocate_ranks()` 后一次性反量化并同步。
- 显存代价：每 bank 8 MiB，共约 **672 MiB**；auto expert cache 4596→**3924 MiB**
  （−672），free 745→742 MiB，state 1094 / workspace 883 / KV runtime 1.93 GiB 不变。

A/B（8092 nvfp4/host1536，base=70f89423 vs cand，同窗口）：
- 固定 384-token 生成 content+reasoning SHA-256：两边均为 `7fbed3e1…`，**逐位相同**。
- 计数 decode 93.9 → **99.4 tok/s（+5.9%）**
- 固定 prompt decode 59.88 → **63.49 tok/s（+6.0%）**
- prose 56.0 → **64.2 tok/s**（该轮 base 偏低；MTP 接受 46.6%→50.0%）
- 16K needle decode 48.4 → **53.0 tok/s**（needle 命中）
- copyedit 111.8 → **119.4 tok/s（+6.8%）**，rename/lines 校验通过
- 结论：反量化缓存稳定带来约 **+6% decode**，由精确数学保证输出不变。

质量门（8092 nvfp4 生产同配，单引擎）：GSM8K **98/100**（misses 12/87，与基线相同）、
MMLU **89/100**（misses 与基线完全相同）、HumanEval-30 **30/30**（154s），质量不降。

上线：提交并干净重编后恢复生产，验证 8082/8081/8080 全 200、capacity nvfp4 / runtime
1.93 GiB、媒体缓存后缀命中 916 与看板实时刷新。

## 第三轮阶段 21：预填 span 4096 / 专家组保持 2048（2026-12-23，已上线）

动机：阶段 20 后 102K 媒体预填 profile 仍为 78.0s（51 spans × 2048 tokens）。阶段 15 已证明
`--prefill-chunk 512` 换 4096 专家组会多占 560 MiB workspace；本阶段只把 `kSpanChunks` 8→16
（span 2048→4096），同时用 `kMaxGroupChunks=8` 把专家组固定回 2048 tokens，避免宽 MoE 的
workspace 膨胀。

改动（`executor.cpp`，仅调度粒度）：
- `kSpanChunks = 16`，`kMaxGroupChunks = 8`；`planned_group_chunks()` 取
  `min(kSpanChunks, kMaxGroupChunks)`。每层 attention 阶段覆盖 4096 tokens，下一层专家的预取
  有约两倍时间完全隐藏在 GPU 计算后，同时专家组分片仍为 2048 tokens。
- 显存代价：span_stack/span_mixed/span_inject/span_rows 加倍，workspace **883→960 MiB**
  （+77 MiB），KV runtime 1.93→**2.01 GiB**，auto expert cache 约 −77 MiB；state 1094 MiB、
  free ~760 MiB 不变。

102K 媒体 prompt profile（8092 同配 nvfp4/host1536，基线=阶段 20）：
- `prompt_ms` 78,494→**77,300ms（−1.5%）**，prefill pps 1309→**1330 tok/s**；
  TTFT 78.90→**77.63s**，wall 80.47→**77.88s**。
- spans 51→26，总 span 时长 78.03→**76.84s**（att 56.29→55.37，moe 21.54→21.31，
  gdn 24.82→24.08，qsa 31.47→31.29；属预取隐藏与调度开销的合并改善）。
- 6,639-token 长文本 A/B：输出 SHA-256 两边完全相同（`b651404a…`），首轮 prompt_ms
  4914→4848ms（−1.3%），二次请求前缀命中 6635 tokens、输出一致。
- decode A/B（`test_mtp`+`test_lookup`）：计数 104.3→104.0、散文 63.3→62.8、needle 52.2→52.0、
  copyedit 116.7→116.2 tok/s（均 <0.5%，MTP 计数逐项相同），4K 以下固定 384-token 输出
  SHA-256 一致。

质量门（8092 nvfp4 生产同配，单引擎）：GSM8K **98/100**（misses 12/87，与基线逐题相同）、
MMLU **89/100**（11 道错题与基线逐题相同）、HumanEval-30 **30/30**，质量不降。

上线：提交并干净重编后恢复生产，验证 8082/8081/8080 全 200、capacity nvfp4 / runtime
2.01 GiB、媒体缓存后缀命中 916 与看板实时刷新。

## 第三轮阶段 22：n-gram 行读取批内去重与整 span 预取（2026-12-23，已上线）

动机：阶段 21 后 102K 媒体预填约 77s。请求日志的 n-gram 统计显示，一次 102,769-token
prompt 读取 **1,644,416 行**，读取耗时 **7.55s**，其中 PLE 层等待了 **5.86s**（26 个 span
各暴露一次）；PLE 等待已成为预填中最大的单项停顿。

根因（`ngram_table.cpp`）：
1. 同一批次的 row id 未去重。3-gram 行只由当前 token 及前两个 token 决定，重复文本（如
   长文档/重复段落）会反复读取同一行。
2. Windows buffered 路径的 `Lookahead` 只保留 `options_.depth`（默认 64）行；而核心的
   `hint_next` 传入的是下一整个 prompt span（4096 tokens × 16 heads = 65,536 行），
   因此每 span 只有 64/65,536 行被提前读取，其余全部在 PLE 处暴露等待。

改动：
- `NgramTableReader::submit` 在 Disk 且无 row cache 的路径上对批内重复 row id 去重：按
  `(row_id, index)` 排序，只读取每行第一次出现的位置，`wait()` 完成后把该行复制到其余
  重复位置；Ram/RamHot/RowCache 路径保持原有行为与统计。字节完全相同，不改变任何数值。
- `Lookahead` 的预取批不再截断到 `io_depth` 行，而是最多容纳 16 MiB 唯一行（本模型约
  12 万行，覆盖 4096×16=65,536 行）；读队列并发深度仍为 `--ngram-io-depth`。
- 额外测试 `--ngram-io-depth 256`：与整 span 预取组合后 70.81s vs 71.21s（差 0.4s，
  接近噪声），不改为生产默认，保持 64。

A/B（8092，nvfp4/chunk256/host1536，102,769-token 媒体 prompt，同构建口径）：

| 版本 | prompt_ms | prefill pps | TTFT | ngram read_seconds | PLE stall_seconds |
|---|---:|---:|---:|---:|---:|
| 基线阶段 21 `3c4ef608` | 76,901 | 1336.4 | 77.12s | 7.546 | 5.863 |
| + 批内去重 | 75,374 | 1363.5 | 75.61s | 4.941 | 3.352 |
| + 整 span 预取（阶段 22） | **71,209** | **1443.2** | **71.44s** | **0.844** | **0.0** |

- 相对基线：prompt_ms **−5.69s（−7.4%）**，prefill TPS **+8.0%**，TTFT **−5.68s**；
  PLE 等待完全隐藏（整 span 预取后需求批次全部由 lookahead 命中，读取仅贡献 host 复制）。
- 输出与 decode 校验（base=阶段 21 vs cand）：固定 1,524-token prompt 输出 SHA-256 完全相同
  （`077fe0b9…`）；102K 媒体输出尾部一致（`The user asks two questions: 1`）；`test_mtp`
  计数 104.0→104.0、散文 62.9→63.0、16K needle 52.0→52.0（命中）、copyedit 116.4→116.3
  tok/s，MTP 接受计数逐项相同；VRAM/workspace/expert cache 不变（workspace 960 MiB、
  runtime 2.01 GiB）。

质量门（8092 nvfp4 生产同配，单引擎）：GSM8K **98/100**、MMLU **89/100**、HumanEval-30
**30/30**，错题与阶段 21 逐题相同，质量不降。

上线：提交并干净重编后恢复生产，验证 8082/8081/8080 全 200、capacity nvfp4 / runtime
2.01 GiB、媒体缓存后缀命中 916 与看板实时刷新。

## 第三轮阶段 23：模型 artifact 迁到本地 NVMe（2026-12-23，已上线配置）

问题：冷启动约 86–100s，日志显示 `loading weights 3.55 GiB` 只用 42 MiB/s（I: RAID
路径），是生产重启/维护窗口的主要耗时。

改动（生产配置，不改代码）：
- 将 `full.ninfer`（15.27 GiB）原样复制到 `C:\qwen4-artifacts\full.ninfer`（本地 NVMe，
  与 ngram table 同盘；校验大小/时间戳一致）。
- `Start-Qwen4-Prod.ps1` 的 `$Model` 优先用 C: 副本，文件缺失时回退 `$Root\qwen4-artifacts\
  full.ninfer`；WebUI 的 `--model-path` 同步使用该路径。

验证（8092 与生产同配）：
- 启动到 `/health` 200：**19.2s**（C:）vs 原约 90–100s（I:）；`weights ready` 11.8s /
  308 MiB/s（生产启动 10.6s / 342 MiB/s），全链 Start-Qwen4-Prod.bat 到三端口就绪
  **22.3s**。
- 102K 媒体预填 C: 模型 vs I: 模型：`prompt_ms` 71,211ms vs 71,209ms，prefill
  1443.2 tok/s，ngram stall 0.0s、read_seconds 0.828s，输出尾部一致；同盘 ngram 预取与
  专家读取未造成回归。
- 生产恢复后 8082/8081/8080 全 200、capacity nvfp4 / runtime 2.01 GiB / workspace
  960 MiB / expert cache 3801 MiB、媒体后缀命中 916 且 fresh 蓝圈答 `Blue`，看板实时刷新。

## 第三轮阶段 24：generic hyper-connection 融合投影写回与归一化（2026-12-23，已上线）

动机：阶段 22 后 102K 预填 71.2s，剩余分段 profiler 显示 hyper-connection 占 **9.5s**
（`hread` 4.47s + `hwrite` 5.02s，`Q4_PREFILL_PROFILE` 新增 `parts[ple/hread/hwrite]`）。
generic 2048/256 路径的 `read_generic` 在 `y != nullptr` 时先跑 `write_stack_generic`
（读+写 33.5 MiB FP32 stack）再跑 `normalize_generic`（再次读 33.5 MiB stack），与 2560
路径已有的 `hc_norm_kernel<..., Write=true>` 融合形式不一致。

改动（`hyper_connection.cu`）：
- `normalize_generic` 接受可选 `y` / `previous_inject`，直接调用
  `hc_norm_kernel<Hidden, true, Output>`：在同一寄存器值上完成 `fmaf(y, inject, stack)`
  写回并计算归一化，再写 `normalized`/`normalized_bf16`；与 2560 路径语义一致，算术
  逐位不变（写回表达式与舍入相同，归一化读取同一批寄存器值）。
- `read_generic` 移除独立的 `write_stack_generic` 调用，只保留输入形状校验。
- 曾尝试把 4 个 stream 的 Q8 inject GEMV 合并为一个 kernel（2 tokens/CTA 复用归一化
  输入），profile 显示 `hread` 4.47→4.58s（L2 已缓存跨 stream 输入，合并只增加寄存器
  压力/串行依赖），无收益已回退，只保留本融合改动。
- `executor.cpp` 的 `Q4_PREFILL_PROFILE` 新增每 span `parts[ple/hread/hwrite]` CUDA
  event 统计（默认关闭，无生产开销），用于后续定位。

A/B（8092/C: 模型，nvfp4/chunk256/host1536）：
- 102K 媒体预填 `prompt_ms` 71,209→**70,889ms**（−0.32s / −0.45%，prefill 1443→**1450
  tok/s**）；profile 配对 `hwrite` 5.02→**4.62s**（含 inject 试验；单独 norm 融合约
  −0.5s），`hread` 保持 4.47s，workspace 960 MiB / runtime 2.01 GiB / expert cache 3801
  MiB 不变。
- 固定 1,524-token prompt 输出 SHA-256 两边完全相同（`077fe0b9…`）；`test_mtp` 计数
  103.9→104.4、散文 62.7→63.0、16K needle 51.9→52.1（命中）、copyedit 116.2→116.3
  tok/s，MTP 接受计数逐项相同。

质量门（8092 nvfp4 生产同配，单引擎）：GSM8K **98/100**、MMLU **89/100**、HumanEval-30
**30/30**，错题与阶段 22 逐题相同，质量不降。

上线：提交并干净重编后恢复生产，验证 8082/8081/8080 全 200、capacity nvfp4 / runtime
2.01 GiB、媒体缓存后缀命中 916 与看板实时刷新。

## 第三轮阶段 25：`--device-profile calibrate` 复测（2026-12-23，否决）

背景：生产启动日志显示 `C:\Users\Administrator\AppData\Local\ninfer\device-profiles.json`
里的旧校准条目因 route catalog 变化被忽略，实际使用内置 78 routed keys（RTX 3060，2026-10-16）。
本阶段在 8092 用独立 `--device-profile-path` 文件做一次当前 build 的校准并跑相同
`test_mtp.py` + `test_lookup.py`（C: 模型、nvfp4、host1536）。

结果：
- 校准本身耗时约 **148s**（`calibrating routes` 13:35:09→13:37:37），得到 104 routed keys
  叠加在内置档案上，启动总耗时 165.8s。
- decode 明显回退：count 104→**102.7** tok/s、prose 63→**57.2**（MTP 接受 413/809→428/865）、
  16K needle 52→**42.9**（MTP 15/15→14/15）、copyedit 116→**108.2**（MTP 34/45→26/30）；
  prefill 未从校准获益，且校准额外耗时 2.5 分钟。
- 结论：当前负载下内置路由档案优于重校准结果，且校准多耗 2.5 分钟启动；**保持内置档案，
  不更新生产 device-profiles.json**，不修改生产参数。生产已恢复（8082/8081/8080 全 200）。

## 第三轮阶段 26：QSA 稀疏注意力共享 tile 与 indexer 16-query 评分批（2026-12-23，已上线）

阶段 24 后 102K 预填约 70.9s，其中 QSA sparse attention 18.85s、QSA indexer 7.65s。
本阶段做两项逐查询算术不变的优化：

1. `sparse_attention.cu`：`sparse_attention_kernel` 原先把 K 与 V 分别放在两个共享内存
   tile（32×258×2B ×2 ≈33 KiB + query 8 KiB = 41 KiB），限制 SM 驻留 CTA 数。改为共用
   一个 tile：先加载/解码 K、评分并完成 online softmax 更新，再把 V 加载/解码到同一
   tile，最后累加 V；每线程的 score dot、max/sum 更新、值累加顺序完全不变。静态共享内存
   **41,216→24,704 B**（寄存器 53–56，4 CTA/SM 可驻留）。单独 profile：`qsa_attn`
   18.85→18.45s（−2.1%）；合并后 profile 18.06s（含运行波动）。
2. `qsa_indexer.cu`：`qsa_mma_score_kernel` 每个 CTA 共享 64 个 pooled-key block 的 tile，
   原来只服务 4 个 query（16 行 = 4 query × 4 heads，正好一个 16×16 WMMA tile）。
   改为 `kMmaQueries=16`（4 个 16-row tile 共用同一 key tile），pooled key 全局读减少
   **4 倍**，网格 y 相应缩小 4 倍；每个 query 的三项 TF32 MMA 顺序、key tile 与输出
   完全相同，`keys_workspace` 逐位不变。profile：`qsa_idx` 7.65→**6.17s（−19.3%）**。
   曾测试 select kernel 的 warp 聚合 histogram（`__match_any_sync`），`qsa_idx`
   6.17→6.51s 无收益，已回退。

A/B（8092/C: 模型，nvfp4/chunk256/host1536，102,769-token 媒体 prompt）：
- 基线阶段 24：`prompt_ms` 70,889ms，prefill 1450 tok/s，TTFT 71.13s；
  阶段 26：`prompt_ms` **68,208ms**（**−2.68s / −3.8%**），prefill **1507 tok/s（+3.9%）**，
  TTFT **68.48s**；workspace 960 MiB、runtime 2.01 GiB 不变。
- 固定 1,524-token prompt 输出 SHA-256 两边完全相同（`077fe0b9…`）；102K 媒体输出尾部一致；
  `test_mtp` 计数 104.2→105.4、散文 63.6→63.2、16K needle 52.6→52.6（命中）、copyedit
  118.1→117.7 tok/s，MTP 接受计数逐项相同（562/570、413/809、15/15、34/45）。

质量门（8092 nvfp4 生产同配，单引擎）：GSM8K **98/100**（misses 12/87）、MMLU **89/100**
（11 道错题与基线逐题相同）、HumanEval-30 **30/30**，质量不降。

上线：提交并干净重编后恢复生产，验证 8082/8081/8080 全 200、capacity nvfp4 / runtime
2.01 GiB、媒体缓存后缀命中 916 与看板实时刷新。

## 第三轮阶段 27：QSA indexer 评分 CTA 32-query 复测（2026-12-23，否决）

在阶段 26 的 16-query MMA 评分基础上继续把 `kMmaQueries` 16→32（共享内存由 ~24→44 KiB，
寄存器 `sum[8]` 片段翻倍）：
- 102K 媒体 profile：`qsa_idx` **6.17→9.24s**（+50%），总 span 68.31→71.38s，
  `prompt_ms` 约 69.1→71.8s。
- 原因：共享内存/寄存器使驻留 CTA 减半，key 读取再减半的收益远小于 occupancy 损失。
- 结论：回退保持 `kMmaQueries=16`；生产已恢复（8092 无占用、8082/8081/8080 全 200）。

## 第三轮阶段 28：稀疏注意力/indexer 微架构候选复测（2026-12-23，全部否决）

在阶段 26 基础上继续攻 QSA 热点，逐项以 102K 媒体 profile / 非 profile A/B 验证：

1. `sparse_attention_kernel` 每 warp 处理 2 个 query head（共享 K/V 加载与 FP16→FP32
   转换）：profile 中 `qsa_attn` 18.05→15.44s，但非 profile `prompt_ms`
   68,208 vs 68,329/68,512ms（无端到端收益），寄存器 54→76；回退。
2. NVFP4 tile 改为 FP32 共享存储（每 CTA 一次 FP16→FP32，避免每 warp 重复转换）：
   共享 24.7→41.1 KiB、带宽翻倍，`qsa_attn` 18.05→**37.12s**，总 span
   68.31→87.32s；确认稀疏注意力同时受共享内存带宽限制；回退。
3. NVFP4 E2M1x2 解码用 256 项全局 LUT（`__ldg`）代替位运算：
   `qsa_attn` 约 19.2s，`prompt_ms` 68,208→70,379ms；L1 随机查表不如寄存器位运算；回退。
4. `qsa_select_kernel` 线程数 512→256（BlockScan 256）：`qsa_idx` 6.17→6.28s，
   总 span 68.31→69.38s；无收益；回退。

结论：阶段 26 的 16-query indexer 批与共享单 tile 仍是当前最优；进一步大幅降低
`qsa_attn` 需在保持质量的前提下改写为张量核/多 token 复用内核，现有标量实现已接近共享
带宽/指令组合极限。生产恢复为阶段 26 构建 `106-g050b1f95`，三端口全 200。

## 第三轮阶段 29：稀疏注意力 QK 分数张量核化（2026-12-23，质量门否决）

动机：阶段 26 后 `qsa_attn` 仍约 18s，是 102K 预填最大单一内核。NVFP4 K 已以 FP16 存于
共享 tile（FP16→FP32 精确），把 FP32 query 拆成两个 FP16 分量，用 FP16 WMMA + FP32 累加
在张量核上算 QK^T（累计 22–33 bit query 精度），V 归约保持原标量 FP32 顺序/输出映射。

候选与结果（8092/C: 模型，nvfp4/host1536）：
1. `m16n16k16` 两个 N tile（每 CTA 2 warp 做 16 query padded 行 ×32 keys），Q hi/lo 两项：
   `qsa_attn` 18.06→17.13s，非 profile `prompt_ms` 68,208→67,664ms（−0.8%）；固定
   1,524-token 输出 SHA-256 相同。质量门：GSM **99/100**、MMLU **85/100（基线89）**、
   HumanEval **28/30（基线30）**——未过。
2. `m8n32k16` 单 warp 覆盖 8 heads×32 keys（共享降至 25.6 KiB、3 CTA/SM），Q hi/lo 两项：
   `qsa_attn` 18.06→**14.01s**，总 span 68.31→64.49s，非 profile `prompt_ms`
   68,208→**65,006ms（−4.7%）**、prefill 1507→**1581 tok/s**；固定 1,524-token 输出
   SHA-256 仍相同，但 MTP 接受轨迹变化（needle 16/19 vs15/15、copyedit 36/40 vs33/44）。
   质量门：GSM **99/100**、MMLU **85/100**、HumanEval **28/30**——未过。
3. `m8n32k16` 三阶 Q hi/mid/lo 拆分（约33 bit，超过 FP32 精度）：MMLU 仍 **85/100**，
   证明主因是张量核 FP16 MMA 的累加顺序与标量 FP32 序列 FMA 不同（与阶段18相同的质量
   敏感性），而非 Q 拆分精度不足。

结论：违反“不降质量”红线，**整体回退**，不保留任何张量核分数改动。这也说明若要让
Qwen4 稀疏注意力上张量核，必须同时复刻或证明累加顺序足以通过完整质量门，工程风险很高。
生产恢复阶段 26 构建 `107-gb1e00f87`，三端口全 200。

## 第三轮阶段 30：预填调度/微调候选复测（2026-12-23，全部否决）

阶段 29 张量核路线因质量门否决后，继续测试不改变算子内循环的调度/内存级候选：

1. `kHyperTileTokens` 1024→2048（hyper 调用数减半，workspace +4 MiB，仅 span_attn_y 翻倍）：
   profile `hread` 4.45→4.23s、`hwrite` 4.54→4.24s，但非 profile `prompt_ms` 约 68.2s
   无净收益，且 102K 生成尾部由 `The user asks two questions: 1` 变为
   `The user asks two questions: the marker`（cuBLAS GEMM n=2048 与 n=1024 的数值/累加差异
   改变生成轨迹）；回退。
2. `kSpanChunks` 16→32（span 4096→8192，workspace 960→1112 MiB、expert cache 3801→3649）：
   `prompt_ms` 68,880ms（vs 68,208），无收益；回退。
3. 预填 chunk 循环的 positions/rope/mrope 每次 layer×chunk `cudaMemcpyAsync` 改为直接指向
   span plane 切片（消除约 3.7 万次 1–3 KiB D2D 拷贝）：`prompt_ms` 69,044ms 无可见收益
   （拷贝成本已被 GPU 执行隐藏）；回退保持代码简洁。
4. `run_group` 将 8 次 256-token `moe_route` 合并为一次 2048-token 调用（共享/补齐 workspace
   到 `moe_route_workspace_bytes(2048)`）：MoE 21.14→20.98s（−0.16s），总 span
   68.31→68.41s（噪声），收益可忽略；回退，避免 router cuBLAS n 变化带来的潜在路由差异。

结论：阶段 26 构建仍是质量门通过的最优版本（102K 预填 68.2s / 1507 tok/s，启动 22s）；
进一步显著收益需要复刻累加语义的张量核重写或 MoE/GDN 内核级重构，当前纯调度层已无明显空间。
生产恢复阶段 26 构建 `108-gf7d841f4`，三端口全 200。

## 第三轮阶段 31：长上下文（>64K）关闭 MTP 草稿 + 长上下文完整答案验证（2026-12-23，已上线）

背景：用户询问长上下文是否测试。此前 >100K 媒体只验证了首轮预填时序/前缀复用，并
未在最新构建上验证最终答案；且生产只对媒体 prompt >64K 关闭 MTP（阶段 6 阈值），文本
prompt >64K 仍开启 MTP。

实测（8092，C: 模型、nvfp4、host1536、chunk256，`long-messages-98k` 归档 marker 位于
第 183k 字符处，全文约 101–103K tokens）：

- **TEXT 101,870 tokens（修复前，MTP 开启）**：marker 答对 `BLUE-FALCON-7391`；
  prefill **80.32s / 1268 tok/s**，decode **8.3 tok/s**（8 轮 MTP 仅接受18/23 draft，
  每轮长上下文 draft+verify 太贵），总 83.52s。
- **TEXT 101,870 tokens（修复后，MTP 关闭）**：marker 答对；prefill **67.33s / 1513 tok/s**
  （−12.99s / −16.2%），decode **36.8 tok/s（4.4×）**，总 68.47s。
- **MEDIA 102,775 tokens（归档 marker + 红圈图片）**：答案
  `BLUE-FALCON-7391; red`（marker 与颜色均正确）；prefill **68.40s / 1491 tok/s**，
  decode 46.3 tok/s（媒体 >64K 自阶段 6 已关闭 MTP，保持不变）。
- 16K needle decode：`test_mtp.py` 每轮均 `needle hit: True`（保留 MTP 区间）。

改动：`qwen4_exp_core.cpp` 将 `kMediaDraftMaxPrompt`（65536）扩展为所有 prompt 的
`kDraftMaxPrompt`：`prompt_n > 65536` 时在 `begin()`/前缀水合后调用
`executor->stop_drafting(slot)`，并把前缀复用路径的 `drafting` 判定统一为
`drafts_for(r) && prompt_n <= kDraftMaxPrompt`。≤64K 文本/媒体（包括 MTP 接受率高的
16K needle、媒体 QA）仍使用 MTP；>64K 走非投机解码。与媒体阈值语义一致，无新参数。

质量门（8092 nvfp4 生产同配，单引擎；质量集均 <64K，MTP 行为不变）：GSM8K **98/100**
（misses 12/87）、MMLU **89/100**（同 11 道错题）、HumanEval-30 **30/30**，质量不降。

上线：提交并干净重编后恢复生产，验证 8082/8081/8080 全 200、capacity nvfp4 / runtime
2.01 GiB、媒体缓存后缀命中 916 与看板实时刷新。

## 第四轮阶段 32：Qwen4-35B-A3B DFlash2 核查、转换与原型评估（2026-12-23，opt-in 保留）

背景：确认 HuggingFace 已有 Qwen4-35B-A3B DFlash2 草稿头后，推进 NInfer 实际接入评估。
公开资产：`RadixArk/Qwen4-35B-A3B-Dflash2`（Apache-2.0，BF16 safetensors 790,326,352 B，
81 tensors，5 层 causal sliding-2048 GQA 16q/2kv/head_dim128，target taps 19/23/27/31/35，
mask 248077，block 8，selector rank256/top16，conv kernel2/group16）；`dymoo/...` 另有
`hc_mean`/`attn_mix` 变体；`mxxm-t/...-GGUF` 单文件 431,124,544 B（linears Q8_0），但其
selector codebooks 同为 Q8_0，现有 selector op 不支持，故采用官方 safetensors 路线。

转换：将 `attach_dflash2.py` 从 424152b5 升级为 3255f5b7 版本（支持 `--safetensors`、
`--matrix-format q8_0`、`--target-feature attention_read`，并在 `qwen3_5.draft_config`
允许 causal/target_feature 与 SGLang 配置校验）：
`full.ninfer` + RadixArk `model.safetensors` → `full-dflash2.ninfer`
（16,935,833,856 B，artifact id `523d378a02084e3d900811aa76cc72bb`，base 与 81 个
dflash2 对象校验通过）；dflash2 组件使用 Q8_0 投影 + BF16 norms/codebooks/conv bases，
并在 C: 生成 `expert-profile-dflash2.bin`（旧 profile 按 artifact_id 校验，必须重生成）。
生产 C: 原 `full.ninfer` 保持不变。

实现（全部在 `infer-qwen4-moe/backends/ninfer`）：
- Qwen4Exp 接入 `dflash2`：`config` 支持 16q/2kv 几何与 `causal`/`target_feature`；
  `model` 绑定 81 个对象与 `dflash2/final_hidden` head use；`executor` 采集第
  19/23/27/31/35 层 HC stack 的下一层 attention read（`attention_read`，cast BF16），
  维护 5 层×2048 环（每序列 40 MiB）、proposal/context CUDA Graph、verify/commit/ring
  snapshot 与 restore；`qwen4_exp_core` 允许 `--spec dflash2 --draft-tokens 1..7`、
  `--draft-min-p`、`--lookup-ngram`，统计 backend 正确标为 `dflash2`。
- Ops：Qwen4Exp `DFlash2Drafter`（masked block、dynamic grouped conv、BF16/Q4 selector
  codebook 与 confidence、candidate_topk）；`sliding_window_attention` 新增
  `SlidingWindowMask::Causal` 与 16q/2kv 注册（保留本 fork 的 `min_positions`、量化环
  shadow 路径）；`kv_cache_append_prefix` 支持 2/4/8 KV heads；`hyper_connection_stream_mean`
  泛化到 2048/2560；`candidate_selector_path` BF16 Tensor 重载支持 `confidence`。
- 长上下文沿用阶段 31 的 `kDraftMaxPrompt=65536` 对 MTP/DFlash2 一律关闭草稿。
  首次用 26-token 短回答测试时，临时放开 >64K 草稿得到 decode 27.9 tok/s，看似大幅下降；
  复测发现该样本只有 10 个投机轮、每轮约 89.7ms（含 DFlash2 CUDA Graph 惰性捕获/首轮开销），
  且基线也只有 25 个 decode step，不能代表稳态。
- 长上下文稳态复测（101,906-token prompt，要求约 350 词解释，`max_tokens=512`；
  同一 `full-dflash2.ninfer` + `expert-profile-dflash2.bin`，只在临时二进制放开 >64K 草稿）：
  - 基线（草稿关闭，clean 5101bb10f，两次）：decode **51.18 / 48.59 tok/s**，
    prefill 67.75 / 69.36s。
  - DFlash2 4 drafts / floor0.7 / lookup8：decode **58.25 tok/s**（+13.8% 对首次基线，
    +19.9% 对第二次基线），198 rounds，accepted 286/792（36.1%），accepted_per_position
    `[144,75,43,24]`，ngram 16/24，output 512；prefill **74.13s**。
  - DFlash2 2 drafts / floor0.7 / lookup8：decode **56.74 tok/s**，261/446，223 rounds；
    prefill 70.99s。
  - DFlash2 1 draft：decode **57.54 tok/s**，211/273，273 rounds；prefill 74.97s。
  - 结论：长上下文稳态 decode **没有下降，反而提升约 14%–20%**；此前短回答“下降”是
    小样本 + 惰性图捕获/首轮开销造成的假象。
  - 仍存在的代价：>64K 开启 DFlash2 时 forward_span 每个 4096-token span 都重复采集
    5 tap × 最后 2048 列的 attention_read，prefill 实测增加约 **3–6s**（且与热/噪声叠加）；
    该采集在最终 span 之外会被后续 span 覆盖，可改为从下一层已有 attn_hc read 复用/只保留
    最终窗口。另 greedy 轨迹会因 verify 宽度不同而偏离纯单步 decode，若将来正式启用
    >64K DFlash2 需先优化采集并重跑质量门/长上下文答案验证。
  - 因此当前提交仍保留 >64K 关闭草稿（生产默认 MTP 不变）；以上长上下文提升数据只作为
    后续可选优化依据，尚未改变生产参数。

A/B（8092，nvfp4、host1536、chunk256、并发 1；C: `full-dflash2.ninfer` + 对应 profile）：
- 4 drafts + `--draft-min-p 0.7` + `--lookup-ngram 8`：count 稳态 **109.5 tok/s**
  （MTP 基线 102.7，**+6.7%**），prose 稳态 **74.5 tok/s**（基线 70.0，**+6.5%**），
  greedy 输出 SHA-256 与 MTP 相同（count/prose 均一致）。
- 参数扫描：7 drafts + floor 0：count 109.4、prose 稳态 **49.0**（验证宽度大、接受率低），
  否决；4 drafts + floor 0：prose **63.4**；floor 0.5：prose **71.8**；floor 0.7 最优。
- 启动/内存：启动约 19.7s；state 1010 MiB、workspace 1023 MiB、expert cache 3400 MiB
  （MTP 基线 state 1094 / workspace 960 / cache 3848 MiB），runtime 约 1.99 GiB。
- 102K 长上下文（草稿关闭）：TEXT 101,870 预填 **67.51s / 1509 tok/s**、decode
  **37.5 tok/s**、marker `BLUE-FALCON-7391` 正确；MEDIA 102,775 预填 **68.69s / 1496 tok/s**、
  decode **45.7 tok/s**、marker+红圈答案正确（阶段31：67.33s/1513、36.8；68.40s/1491、46.3），
  与 MTP 基线持平（噪声内）。

质量门（8092 DFlash2 4 drafts/floor0.7/lookup8，nvfp4 生产同配，单引擎）：GSM8K
**98/100**（misses 12/87）、MMLU **89/100**（同 11 道错题）、HumanEval-30 **30/30**，
与阶段 31 逐题一致，质量不降。媒体短图 DFlash2 输出 `Red` 正常。

结论：DFlash2 改动保留为 opt-in 能力（`--spec dflash2` + `full-dflash2.ninfer` +
`expert-profile-dflash2.bin`）；生产默认仍使用阶段 31 的 `--spec mtp` 与原名 `full.ninfer`
（长上下文/TTFT/缓存兼容优先），未切换生产启动参数。提交并干净重编后恢复生产，验证
8082/8081/8080 全 200、capacity nvfp4 / runtime 2.01 GiB、看板与媒体后缀链路正常。

## 第四轮阶段 33：长上下文 DFlash2 去重复特征采集 + 图预热 + 长上下文 decode（2026-12-23，opt-in 启用）

阶段 32 的长上下文 DFlash2 复测发现两个可修复问题：
1. `forward_span` 每个 4096-token span 都通过 `capture_tap` 重新做 5 个 tap 的
   `hyper_connection_read`，但 ring 最终只需要最后窗口，且每层 `attn_hc` read 已经算出
   下一层视角的 `attention_read` 特征。改为在 `forward_span` 的第 i 层 hyper tile 中，
   把第 i-1 层 tap 对应的列直接从 `mixed_tile` 2D-DMA 到 `features`（仅
   `!tap_reads` 或最后层 tap 保留原重算路径）；prefill 特征扫描开销从 +3–6s 降到噪声内。
2. DFlash2 的 proposal/verify/context CUDA Graph 首次请求才惰性捕获，导致 26-token 短
   回答测出 27.9 tok/s。`warm_up` 对 DFlash2 跑两轮 draft/verify/commit，并在第二轮后对
   `count=1..verify_width` 的 context call 各跑两遍，预捕获 proposal、verify、各 run 长度
   context 图；短回答 overhead 消失。

同时把 `draft_cutoff` 改为仅对 MTP 在 `>65536` 时关闭草稿：显式 `--spec dflash2` 在
长上下文（含媒体长 prompt）继续草稿；`set_media` 对 DFlash2 不再按 64K 关闭
`drafter_follows`；MTP 行为与阶段 31 完全一致。生产默认仍是 MTP + 原 `full.ninfer`。

实测（8092，C:`full-dflash2.ninfer` + `expert-profile-dflash2.bin`，nvfp4/host1536/chunk256）：
- TEXT 101,906-token prompt，512-token 生成：
  - 无草稿基线（clean 5101bb10f，两次）：decode **51.18 / 48.59 tok/s**，prefill
    67.75 / 69.36s。
  - DFlash2 4 drafts/floor0.7/lookup8：decode **60.55 tok/s**（+18.3% / +24.6%），
    prefill **67.48s**（基线内），199 rounds，accepted 285/796（36.1%），ngram 16/24。
  - 证明阶段 32 的“长上下文 decode 下降”是小样本假象；稳态 decode 为明显加速。
- TEXT 101,870-token 短回答 26 tokens：prefill **67.36s / 1512 tok/s**，decode
  **41.6 tok/s**（优化前 27.9），marker `BLUE-FALCON-7391` 正确。
- MEDIA 102,775-token 归档 + 红圈：答案 `BLUE-FALCON-7391, red.` 正确，decode 50.1 tok/s，
  prefill 70.25s，DFlash2 在媒体长上下文正常出草稿（accepted 31/56）。
- 最终质量门（与阶段 32 同配置）：GSM8K **98/100**（misses 12/87）、MMLU **89/100**
  （同 11 道错题）、HumanEval-30 **30/30**，质量门逐题不降。

结论：DFlash2 仍为 opt-in（`--spec dflash2` + `full-dflash2.ninfer` +
`expert-profile-dflash2.bin`），现已支持 >64K 文本/媒体长上下文并取得约 +18%~25% 的
稳态长上下文 decode 提升；生产默认继续 MTP。提交并干净重编后恢复生产，验证
8082/8081/8080 全 200、capacity nvfp4 / runtime 2.01 GiB。

## 第四轮阶段 34：生产切换到 DFlash2（2026-12-24，已上线）

将 `I:\Bonsai-Project\Bonsai-App\Start-Qwen4-Prod.ps1` 从 MTP 切换为 DFlash2：
- 模型：`C:\qwen4-artifacts\full-dflash2.ninfer`（I: 回退路径
  `I:\Bonsai-Project\qwen4-artifacts\dflash2-qwen4\full-dflash2.ninfer`）
- profile：`C:\qwen4-artifacts\expert-profile-dflash2.bin`（同时作为 seed 与
  `--expert-profile-out`）
- 参数：`--spec dflash2 --draft-tokens 4 --draft-min-p 0.7 --lookup-ngram 8`，
  移除 `--adaptive-mtp`；其余生产参数不变（nvfp4、kv-resident 512、prefill-chunk 256、
  host cache 1536、expert-misses mapped、vision、disk-kv restore）。
- 原 MTP 启动脚本备份在
  `C:\Users\Administrator\AppData\Local\Temp\opencode\qwen4-link\Start-Qwen4-Prod.ps1.mtp-bak`，
  可一键回退。

上线验证（版本 `0.12.0-rtx3090+ssd-fork-20261130-113-g7ad7183c1`）：
- 8082/8081/8080 全部 HTTP **200**；8082 `/health` 与 8081 `/health` 版本一致。
- 启动日志：`DFlash2 speculative decoding, 4 drafts a round`；engine ready 19.3s；
  state 1010 MiB、workspace 1023 MiB、expert cache 3400 MiB；capacity KV 131,072 tokens、
  nvfp4、runtime 1.99 GiB、free 753.4 MiB。
- 实测请求（8082 chat）：`kvmem.speculative.backend = "dflash2"`，accepted 11/16（68.8%），
  decode 49.7 tok/s（短 16-token 输出）。
- 生产媒体后缀检查：首轮红圈回答 `Red`；第二轮蓝圈 `prompt_n=914, cache_n=916`
  (`private_turn_closure` 后缀命中)，`predicted_per_second=75.4 tok/s`，媒体缓存与
  WebUI 链路正常。

结论：生产现运行 DFlash2（4 drafts / floor0.7 / lookup8 / expert-profile-dflash2），
保留 MTP 方案作为回退；工作树干净，计划文档与提交 `7ad7183c1` 同步。

## 第四轮阶段 35：DFlash2 权重压缩、参数细扫与逐轮 profiling（2026-12-24）

1. 权重压缩（`attach_dflash2.py` 新增 `--matrix-format q4_0`、`--codebook-format q4_0`，
   ggml blocks 存放，selector 直接读取 Q4_0 codebook；单元测试 15 passed）：
   - `q8c4`（Q8_0 投影 + Q4_0 codebook）：101,906-token 长上下文 decode **60.79 tok/s**
     （原 Q8_0/BF16 基线 58.79，+3.4%），accepted 286/792 与原版 285/796 基本一致；
     证明 codebook Q4_0 不损接受率。
   - `q4c4`（Q4_0 投影 + Q4_0 codebook）：`C:\qwen4-artifacts\full-dflash2-q4c4.ninfer`
     （16,619,114,752 B，artifact id `a9cd1dd9139e406297ee3008465d8555`）；DFlash2 对象
     从 **514.17 MiB 降到 212.13 MiB**（gguf_q4_0 49 对象 211.92 MiB + bf16 32 对象
     0.21 MiB，省 **302.04 MiB**）。auto expert cache 约 +200 MiB（3522–3567 vs
     3355–3400 MiB，随桌面 GPU 占用波动），prefill 持平；短上下文与原版相同/略快，
     count/prose/code 输出 SHA 与旧配置一致。
2. 参数细扫（q4c4，8092，nvfp4/host1536/chunk256，单引擎）：
   - floor 0.6–0.95：prose 随 floor 升高而提升，0.9 附近最优；lookup 4/12 对比 8 无收益；
     drafts 5/6 把 count 提升到 113–122 tok/s，但 prose/long 有取舍。
   - 候选汇总（4d/floor0.7 为旧生产基线；count 为稳态，prose 为 prose2）：
     | 配置 | count | prose2 | code | needle10k | zh-prose | math | 101K decode |
     |---|---:|---:|---:|---:|---:|---:|---:|
     | 旧生产 Q8/BF16 4d/f0.7 | 103.2–106.9 | 71.4–73.4 | 69.8–70.7 | 44.3 | - | - | 58.8–58.95 |
     | q4c4 4d/f0.7 | 105.3 | 72.4–73.2 | 70.3 | - | 72.15 | 82.10 | 61.45 |
     | **q4c4 6d/f0.9（采用）** | **117.8–119.2** | **75.3–76.4** | **72.5** | 48.9 | 73.00 | **84.98** | **65.1** |
     | q4c4 4d/f0.9 | 106.9 | 75.1–75.7 | 71.6 | 49.0 | 73.91 | 82.88 | **66.62** |
     | q4c4 3d/f0.8 | 106.5 | 76.0 | **74.5** | **50.6** | 72.91 | 81.82 | **67.62** |
     | q4c4 6d/f0.8 | 118.8 | 73.3–73.9 | 70.5 | 47.4 | - | - | - |
   - 选择 **6 drafts / floor 0.9 / lookup 8**：chat/math/code/count 整体更快，长上下文
     仍比旧生产高约 10%；d4/f0.9 与 d3/f0.8 保留为长上下文优先备选。
   - 长上下文验证（q4c4 6d/f0.9）：TEXT 101,870 短回答 52.4 tok/s、prefill 67.06s、
     marker `BLUE-FALCON-7391` 正确；MEDIA 102,775 69.3 tok/s、prefill 68.16s、
     marker+红圈答案 `BLUE-FALCON-7391, red.` 正确。
3. 完整质量门（q4c4 6d/f0.9）：GSM8K **98/100**（misses 12/87）、MMLU **89/100**
   （同 11 道错题）、HumanEval-30 **30/30**，与旧配置逐题一致。
4. 逐轮 profiling（临时 `Q4_DFLASH_PROFILE` 插桩，仅用于测量，未合入）：
   - 短上下文 count+prose（855 轮）：mean **33.52 ms/round**；target verify
     **28.67 ms（85.5%）**、DFlash2 propose 3.42 ms（10.2%）、context materialize
     0.55 ms（1.6%）、sample/accept 0.12 ms，commit 其余约 0.7 ms；w 分布
     `{2:402,3:217,4:78,5:30,6:10,7:118}`。
   - 101K 长上下文（211 轮）：mean **37.52 ms/round**；target verify **32.85 ms（87.5%）**、
     propose 3.51 ms（9.4%）、context 0.55 ms（1.5%）、commit 1.02 ms、sample 0.15 ms；
     w 分布 `{2:123,3:43,4:20,5:11,6:5,7:9}`。
   - 结论：每轮主成本是 target verify（QSA 稀疏注意力 + MoE），DFlash2 propose 仅约 10%、
     context 约 1.5%；继续优化应优先 target verify/expert cache/稀疏注意力或自适应草稿宽度，
     单独压 drafter 内核收益上限约 2–3%。
5. 生产切换：`Start-Qwen4-Prod.ps1` 模型改为
   `C:\qwen4-artifacts\full-dflash2-q4c4.ninfer`，profile 改为
   `C:\qwen4-artifacts\expert-profile-dflash2-q4c4.bin`，参数改为
   `--spec dflash2 --draft-tokens 6 --draft-min-p 0.9 --lookup-ngram 8`；旧
   `full-dflash2.ninfer`/`expert-profile-dflash2.bin` 与旧启动脚本备份保留，可回退。

上线验证（版本 `0.12.0-rtx3090+ssd-fork-20261130-115-g0b074591f`，提交 `0b074591f`）：
- 干净重编（删除 build id stamp）；8082/8081/8080 全部 HTTP **200**，8082 与 8081
  `/health` 版本一致；8092 无占用。
- 启动日志：`DFlash2 speculative decoding, 6 drafts a round`；engine ready 23.5s；
  weights **3.72 GiB**（旧 4.02 GiB）、state 1033 MiB、workspace 1025 MiB、
  expert cache **3698 MiB**；capacity KV 131,072 tokens、nvfp4、runtime 2.01 GiB、
  free 747.6 MiB。
- 实测 8082 chat：`backend = "dflash2"`，accepted 12/18（66.7%），
  accepted_per_position `[3,3,2,2,1,1]`。
- 生产媒体后缀检查：首轮红圈回答 `Red`；第二轮蓝圈 `cache_n=916`
  (`private_turn_closure`)，`predicted_per_second=76.2 tok/s`，WebUI/keepalive 正常。
- 旧 `full-dflash2.ninfer`、`expert-profile-dflash2.bin` 与
  `Start-Qwen4-Prod.ps1.dflash2-q8.bak`、`Start-Qwen4-Prod.ps1.mtp-bak` 保留；新版
  artifact 同时备份在 I: 的 `dflash2-qwen4/` 目录，工作树干净。

## 第四轮阶段 36：引擎侧后续候选复测（自适应宽度/显存余量/profile/预热/稀疏注意力，全部否决）

在阶段 35 基础上按“先试低风险引擎候选”的顺序做了 6 组真实 A/B（8092，q4c4，
d6/f0.9/l8，nvfp4/host1536/chunk256，单引擎；全部为临时改动，未合入）：

1. DFlash2 自适应宽度（临时允许 `--adaptive-mtp` 与 `--spec dflash2` 共用现有
   `MtpAdaptiveBatchController`，观察窗口/成本模型）：
   - count 120.54 vs 静态 122.65 tok/s（−1.7%）、prose2 77.80 vs 78.57（−1.0%）、
     code 75.42 vs 75.73（−0.4%）、16K needle decode 46.31 vs 51.57（−10.2%），
     输出 SHA 相同；否决并回退。原因：DFlash2 proposal 宽度固定为 verify_width，
     floor 0.9 已按 selector 置信度逐轮截断，附加窗口上限只减少可接受草稿。
2. 降低 `kGrowthMargin`（640 MiB）换取更大 auto expert cache：
   - 384 MiB：expert cache 3698→3969 MiB，free 761→487 MiB；短上下文两轮
     count **126.49/126.48** vs 基线 123.28/122.84（+2.9%）、prose2 80.18/80.10 vs
     78.71/78.54（+1.9%）、code 77.73/77.75 vs 75.95/75.80（+2.5%）；但 101K decode
     多轮仅 49.1–61.2 tok/s vs 基线 64.5–64.8（长上下文显存余量不足，出现回退）。
   - 512 MiB：cache 3833 MiB，短上下文 +1.2%，101K decode 63.87/62.02 vs
     64.65/64.55（−1%～−4%）。否决，保留 640 MiB 余量（生产 free ~750 MiB）。
3. grow 后用 routing profile 重新 seed 新增槽（`cache_profile` 持久化并在
   `grow_expert_cache` 调 `seed`）：count 122.8 vs 123.0、prose2 78.7 vs 78.7、
   code 75.9 vs 75.9 tok/s，无收益；否决。
4. profile 来源对照（recorded vs builtin vs 全零 uniform）：稳态 count 122.6/122.4、
   prose2 78.8/78.8、code 75.8/75.7，无收益；保持 recorded profile（生产
   `--expert-profile-out` 继续更新）。
5. DFlash2 warm-up 预捕获全部 verification 宽度 2..7 的图：
   - 启动 ready 21.3–22.1s vs 18.0–18.8s（CUDA graphs ready 2.2–2.3s vs 1.1–1.2s），
     但 fresh server 首个 prose 请求 decode 10.30/10.26s vs 10.28/10.26s，无收益；
     否决并回退（避免 +3.5s 启动）。
6. `sparse_attention_kernel` value 累加循环 `#pragma unroll 4`（算术顺序不变）：
   16K needle prefill 11.89/11.91s vs 基线 11.93/11.98s，decode 在噪声内；无收益，回退。

结论：这 6 项均无净收益或不满足不回归红线，全部不纳入生产；当前最优配置仍是阶段 35
的 q4c4 + 6 drafts / floor0.9 / lookup8 + 640 MiB 余量。进一步引擎收益需要
target verify 的 MoE/稀疏注意力内核级重构（须保持累加语义过质量门），或更大显存结构
改造，不再做参数/余量微调。

恢复：干净重编版本 `0.12.0-rtx3090+ssd-fork-20261130-116-gaf660b9e3`，生产
8082/8081/8080 全 200；启动 DFlash2 6 drafts、state 1033 MiB、workspace 1025 MiB、
expert cache 3653 MiB、capacity nvfp4 / runtime 2.01 GiB / free 768.7 MiB；媒体
后缀检查首轮 `Red`、第二轮 `cache_n=916` / 76.2 tok/s；工作树干净，8092 无占用。

## 第四轮阶段 37：专家缓存自适应策略按上下文长度分层（2026-12-24，已合入）

背景：阶段 35 逐轮 profiling 显示 target verify 占 decode 每轮 85%–88%，专家缓存命中率
（decode 区间约 83%–90%）仍有优化空间。检查 `ExpertTier` 发现默认每 4 个 decode pass
才触发一轮最多 96 次 swap，短上下文专家画像漂移时换入偏慢；但单纯全局加密 swap
在第 36 轮已观察到会拖慢长上下文（更长 verify 轮次里 mapped host 读取与 side-stream
swap 拷贝争抢 PCIe）。因此让缓存换入节奏随上下文长度分层：
- 短上下文（`position < 16384`）：`ExpertTierOptions{2, 96, 0.7F, 1.5F, 2.0F}`
  （每 2 个 decode pass 触发一轮 swap）。
- 长上下文（`position >= 16384`）：保持原有 `{4, 96, 0.7F, 1.5F, 2.0F}`。
- 实现：`ExpertTier::set_options`（core/expert_tier.h）、`ExpertCache::set_tier_options`
  （expert_cache.h/.cpp）；`Executor::Impl::settle_routes` 在每次 decode 的 `adapt()` 前按
  当前 sequence position 选择档位。只改专家权重驻留槽位选择，所有数学/累加/输出不变。

A/B（8092，q4c4，6 drafts/floor0.9/lookup8，nvfp4/host1536/chunk256）：
- 短上下文两轮交替（base 116-gaf660b9e3 vs dyn）：
  - count 124.12/124.20 vs **123.98/124.01** tok/s（噪声内）；prose2 79.12/79.12 vs
    **79.25/79.20**（噪声内）；code 76.40/76.36 vs **80.63/80.51**（**+5.5%**）。
  - 缓存命中率 83.12%/83.29% → **85.21%/85.21%**（+2.0pp）；输出 SHA 全部一致。
- 中文 prose：72.82 → **74.94 tok/s（+2.9%）**；数学推理：84.97 → **87.21（+2.6%）**，
  accepted 计数相同。
- 10.9K 中长 prompt + 256-token 生成：decode 63.49 → **68.49 tok/s（+7.9%）**，
  prefill 7.12 → 7.06s。
- 18.7K 中长 prompt（已切长档）：60.71 vs 61.20 tok/s（−0.8%，噪声内），
  prefill 11.91 vs 12.50s。
- 101K 文本 prompt + 512-token 生成：dynamic **63.15 tok/s** vs base 64.38（差异在
  波动内），prefill 68.34 vs 72.10s；长上下文文本短回答 51.3 tok/s、marker 正确；
  102K 媒体 68.2 tok/s、marker + red 正确。
- 完整质量门（dyn）：GSM8K **98/100**（misses 12/87）、MMLU **89/100**（同 11 道错题）、
  HumanEval-30 **30/30**，与基线逐题一致；无输出数值改动。

上线验证（版本 `0.12.0-rtx3090+ssd-fork-20261130-118-gc290a1329`，提交 `c290a1329`）：
- 干净重编；8082/8081/8080 全部 HTTP **200**，8082/8081 `/health` 版本一致；8092 无占用。
- 启动：DFlash2 speculative decoding, 6 drafts a round；engine ready 18.5s；weights 3.72 GiB、
  state 1033 MiB、workspace 1025 MiB、expert cache 3698 MiB；capacity KV 131,072 tokens、
  nvfp4、runtime 2.01 GiB、free 765.1 MiB。
- 8082 chat：`backend=dflash2`，accepted 12/18；媒体后缀检查首轮 `Red`、第二轮
  `cache_n=916` / **77.1 tok/s**；WebUI/keepalive 正常，工作树干净。

## 第四轮阶段 38：专家缓存短上下文加速档细扫与阈值收紧（2026-12-24，已上线）

在阶段 37 的动态档位（<16K 每 2 pass 一轮，≥16K 原 4 pass 一轮）基础上细扫：

1. 短上下文档位扫描（8092，q4c4，d6/f0.9/l8，count/prose/code）：
   - 当前生产 2-pass/96：code 79.39、命中率 85.16%。
   - `every=1, swaps=96, decay=0.7, min_gain=1.5, min_count=2`：code **80.94**、
     命中 85.81%；`every=2, swaps=192`：code 80.46、命中 86.01%；`swaps=128`：
     code 80.43；加速 decay 0.6 / 放慢 0.8 / 降低 gain+min_count 均无更好结果。
   - 两轮交替复核 e1-96 vs 当前生产：code **80.96/81.05** vs 79.68/79.47
     （**+1.8%**），count 122.32/122.26 vs 122.54/122.25（噪声内），prose2
     78.16/78.12 vs 78.44/78.36（约 −0.3%），命中率 **85.8%** vs 85.1%。
     e2-192 code 80.58/80.57（+1.3%）、命中 86.0%、count −0.4%。
   - 10.9K prompt：e1 68.03 vs 生产 68.08 tok/s（持平）；中文 prose 73.49 vs 74.09、
     数学 86.56 vs 86.03（单次噪声内，accepted 计数相同）。
2. 阈值扫描（短档 e1 对生产长档）：
   - 18.7K prompt：**63.22 vs 60.54（+4.4%）**；
   - 24.5K：**63.78 vs 60.66（+5.1%）**（阈值 27648 最终版 63.83 vs 60.59，+5.3%）；
   - 27.6K：**63.57 vs 60.12（+5.7%）**（最终版输出中途跨阈值仍 62.72 vs 60.25，+4.1%）；
   - 30.7K：短档衰减/交换过于频繁出现陡降 **42.1 tok/s** vs 生产 60.5（两次复现），
     最终阈值下走长档 59.63 vs 60.46（噪声内）。
   - 结论：阈值设为 **`kExpertTierLongContext = 27648`（27×1024）**，短档
     `{1, 96, 0.7F, 1.5F, 2.0F}`，长档保持 `{4, 96, 0.7F, 1.5F, 2.0F}`；30K+ 与 101K
     继续长档，避免 PCIe swap/miss 争抢。
3. 完整质量门（最终配置）：GSM8K **98/100**（misses 12/87）、MMLU **89/100**（同 11 道
   错题）、HumanEval-30 **30/30**，与基线逐题一致；仅改变专家权重驻留槽位选择，
   不改变任何数学/累加/输出。
4. 长上下文正确性（最终构建）：101,870-token 文本回答 marker 正确；102,775-token
   媒体回答 `BLUE-FALCON-7391, red.`（marker + 红圈）正确。

上线验证（版本 `0.12.0-rtx3090+ssd-fork-20261130-120-gdd6c333ee`，提交 `dd6c333ee`）：
- 干净重编；8082/8081/8080 全部 HTTP **200**，8082/8081 `/health` 版本一致；8092 无占用。
- 启动：DFlash2 6 drafts；engine ready 18.6s；weights 3.72 GiB、state 1033 MiB、
  workspace 1025 MiB、expert cache 3653 MiB；capacity KV 131,072 tokens、nvfp4、
  runtime 2.01 GiB、free 782.8 MiB。
- 生产媒体后缀检查：首轮 `Red`、第二轮 `cache_n=916` / 74.6 tok/s；chat 正常；
  工作树干净。

## 第四轮阶段 39：长档位、短档位与 DFlash2 propose 融合复测（2026-12-24，全部否决）

按阶段 38 后建议继续做的三项低风险引擎候选，全部真实 A/B 后否决：

1. 长上下文档位扫描（≥27.6K，30K/64K/101K）：
   - 30.7K 初筛：生产 57.79、`e3-96` 60.89、`e4-128` 60.26、`e6-96` 55.71、
     `e4-64` 38.25、`e1-96` 46.77 tok/s；但复测 30K/64K 时 `e3-96` 与生产持平
     （59.34 vs 59.52；60.55 vs 60.46）。
   - 101K 文本 512-token：生产 62.00 / 62.03 / 65.04（多次）；`e3-96` 62.67 后复测
     掉到 **49.73**，`e4-128` **47.94**。说明长上下文提高 swap 频率会触发 PCIe
     swap/miss 争抢陡降，不能稳定获益。
   - 结论：长档保持 `{4, 96, 0.7, 1.5, 2}`，不调整；短档阈值 27648 不变。
2. 短档进一步扫描（`every=1` 基础上改 swaps/decay/gain）：
   - `{1,96,0.7,1.2,1.0}`（更低 min_gain/min_count）在短上下文略有提升：
     两轮交替 count 124.45/124.45 vs 123.95/123.72、prose2 79.31/79.19 vs
     79.04/78.90、code 82.87/82.48 vs 82.22/81.98，命中率 86.84% vs 86.04%；
     10.9K 68.67→71.75（+4.5%）、24.5K 64.32→67.44（+4.9%）。
   - 但 27.6K 掉到 **51.37 vs 63.46 tok/s（−19%）**；会与阈值边界形成陡降。
     否决，保持阶段 38 的 `{1,96,0.7,1.5,2}`。`decay=0.8` 仅 +0.3%–0.4%，不采用。
3. DFlash2 propose 的 gate/up 融合为 `ops::linear_swiglu`（GGUF two-parent 形式）：
   - 同步按 `linear_swiglu_pair_workspace_capacity_bytes` 计算 workspace。
   - 短上下文：count 121.25 vs 123.38（−1.7%，accepted 376/534 vs 378/522），
     prose2 78.84 vs 79.22（−0.5%），code 82.09 vs 82.25（−0.2%）；无收益且接受率
     变化，回退。
4. 另核查 DFlash2 workspace 组成：比 MTP 多约 65 MiB 中约 40 MiB 是 5 taps × 2048
   列窗口 BF16 特征缓冲，约 25 MiB 是 context 物化的 linear workspace；分块物化上限
   仅约 25 MiB 显存（<0.3% 收益）且改预填路径，暂不做。

恢复：回退全部实验代码并干净重编，版本
`0.12.0-rtx3090+ssd-fork-20261130-121-g3b22ace40`；生产 8082/8081/8080 全 **200**，
DFlash2 6 drafts、state 1033 MiB、workspace 1025 MiB、expert cache 3698 MiB、
capacity nvfp4 / runtime 2.01 GiB / free 746.1 MiB；媒体后缀首轮 `Red`、第二轮
`cache_n=916` / 74.4 tok/s；工作树干净、8092 无占用。

## 第四轮阶段 40：MoE verify down 行核路径扩展与 DFlash2 floor 细扫（2026-12-24，全部否决）

1. `moe_decode_down_rows_kernel` 从 `T=1` 扩展到 verify 宽度 `T=2/4/8`：
   - 动机：`moe_decode_down_kernel` 对每个 slot 块用 `atomicAdd` 写 fixed sum，而 rows
     核按行在寄存器累加、每个 token 行只 atomicAdd 一次；两者整数 fixed 求和等价。
   - 实测（q4c4 短上下文）输出 SHA 完全一致，但 decode：count 87.94 vs 122.49、
     prose2 69.02 vs 78.12、code 57.54 vs 79.61 tok/s（约 −25%～−28%）；
     原因是 rows 核只按行分组（128 blocks）串行扫描全部 16–64 slots，verify 并行度大跌。
   - 回退；保留 `T>1` 的原 slot 并行 down 核。
2. `--draft-min-p` 细扫（d6/lookup8，q4c4，count/prose/code）：
   - floor 0.82: count 125.41、prose2 77.17、code 80.81
   - 0.85: 124.39 / 77.50 / 80.59；0.88: 123.67 / 77.76 / 81.10；
     0.90: **122.38 / 78.11 / 81.20**；0.92: 122.00 / 77.20 / 80.82；
     0.95: 121.80 / 76.56 / 80.56。
   - 0.90 保持 prose/code 最优且 count 平衡，不调整。

恢复：干净重编版本 `0.12.0-rtx3090+ssd-fork-20261130-122-g6bb1582bc`；生产
8082/8081/8080 全 **200**；DFlash2 6 drafts、state 1033 MiB、workspace 1025 MiB、
expert cache 3653 MiB、capacity nvfp4 / runtime 2.01 GiB / free 763.3 MiB；媒体后缀
首轮 `Red`、第二轮 `cache_n=916` / 74.3 tok/s；工作树干净，8092 无占用。

## 第四轮阶段 41：三级专家缓存档位（2026-12-24，已上线）

阶段 39 发现更低晋升门槛 `{1, 96, 0.7, 1.2, 1.0}` 在短/中上下文明显更快，但在
27.6K prompt 会陡降（51.4 vs 63.5 tok/s）；而常规短档在 26–27.6K 安全。因此把档位
细分为三级（仅 `ExpertCache::set_tier_options` 选择，所有数学/输出不变）：
- `position < 26000`：快速档 `{1, 96, 0.7F, 1.2F, 1.0F}`
- `26000 <= position < 27648`：中间档 `{1, 96, 0.7F, 1.5F, 2.0F}`（阶段 38 短档）
- `position >= 27648`：长档 `{4, 96, 0.7F, 1.5F, 2.0F}`（不变）
`Executor::Impl::settle_routes` 取活动序列最大 position 选择档位。

A/B（8092，q4c4，d6/f0.9/l8，nvfp4/host1536/chunk256）：
- 短上下文两轮稳定：count **123.28/123.25** vs 122.41/122.44（+0.7%）、prose2
  **78.23/78.31** vs 77.93/77.96（+0.4%）、code **81.87/81.81** vs 81.09/81.15（+0.9%）。
- 10.9K prompt：**70.90 vs 65.69（+7.9%）**；
- 18.7K prompt：**60.44 vs 58.52（+3.3%）**；
- 25.5K prompt：**67.04 vs 60.49（+10.8%）**；
- 26.5K 起走中间档（与基线同档），样本在 60–65 tok/s 波动内；27.6K 中间档沿用阶段 38
  验证（+4.1%），30K/101K 长档不受影响。
- 完整质量门：GSM8K **98/100**（misses 12/87）、MMLU **89/100**（同 11 道错题）、
  HumanEval-30 **30/30**，与基线逐题一致。
- 长上下文最终构建：101,870-token 文本 marker 正确；102,775-token 媒体
  `BLUE-FALCON-7391, red.` 正确，媒体 decode 70.8 tok/s。

上线验证（版本 `0.12.0-rtx3090+ssd-fork-20261130-124-g3b9ac537d`，提交 `3b9ac537d`）：
- 干净重编；8082/8081/8080 全部 HTTP **200**，8082/8081 `/health` 版本一致；8092 无占用。
- 启动：DFlash2 6 drafts；engine ready 18.9s；weights 3.72 GiB、state 1033 MiB、
  workspace 1025 MiB、expert cache 3698 MiB；capacity KV 131,072 tokens、nvfp4、
  runtime 2.01 GiB、free 746.1 MiB。
- 生产媒体后缀检查：首轮 `Red`、第二轮 `cache_n=916` / 77.5 tok/s；工作树干净。

## 第四轮阶段 42：MoE verify 下行核半 warp 打包、padding 列跳过与 T=1 验证分派（2026-12-24，已上线）

DFlash2 每轮 verify 7 个 token（chunk=8），MoE decode 的 down 核此前对 chunk 8 用 T=8 模板
（190 寄存器，2 blocks/SM），且 Width=512 时每行只有 16 个 slice，32 线程的 warp 只用了
前 16 个 lane 计算一行、后 16 个 lane 重复读最后一个 slice 并在归约时加 0。做了三处
保持逐位相同的改法（`ggml_bridge_vec.cuh`）：
1. up/down 核内 `j >= m_cols` 时提前 break，跳过 padding 重复列的激活加载、点积与归约。
2. `moe_decode_down_dispatch` 的 chunk 8（token 5–8）改用 T=1 模板按 pair 循环；rows 核
   只在 `args.tokens == 1` 时启用。寄存器 190 -> 92（2 -> 5 blocks/SM）。
3. Width=512（slices==16）down 核按 half-warp 打包两行：lane 0–15 处理第 1 行、lane 16–31
   处理第 2 行，各行在自己的 16 lane 内做 xor 8/4/2/1 归约（与原 32-lane 树加 0 的次序
   完全一致），lane 0/16 各自 atomicAdd。寄存器 92 -> 62（5 -> 8 blocks/SM）。

A/B（8092，q4c4，d6/f0.9/l8，count/prose/code，输出 SHA 全部一致）：
- 仅跳过 padding 列：code +4.0%、prose2 +0.7%、count 持平。
- padding + T=2 + half-warp（同轮 2 cycle）：count **143.86 vs 120.66**、prose2
  **78.60 vs 77.17**、code **89.69 vs 80.35**（约 +19% / +2% / +12%）；与无 half-warp 的
  T=1 版本（134.15 / 77.81 / 85.67）相比仍 +7.2% / +1.0% / +4.7%。
- T=1 vs T=2（half-warp，3 cycle）：count **147.06 vs 143.73**、prose2 **81.44 vs 81.05**、
  code 92.17 vs 92.18，选 T=1。
- 中长 prompt（prod vs 最终版，2 cycle）：10.9K **70.62 vs 65.02（+8.6%）**、18.7K
  **60.62 vs 58.18（+4.2%）**、25.5K **66.61 vs 60.46（+10.2%）**。
- 101K：文本 marker 正确（56.0 tok/s）；102.8K 媒体 `BLUE-FALCON-7391, red.` 正确，
  候选 decode 0.72s/62.5 tok/s vs prod 1.78s/25.3 tok/s（该路径计时波动大，无回退）。
- 完整质量门：GSM8K **98/100**（misses 12/87）、MMLU **89/100**（同 11 道错题）、
  HumanEval-30 **30/30**，与基线逐题一致。

上线验证（版本 `0.12.0-rtx3090+ssd-fork-20261130-126-gf6fcc1535`，提交 `f6fcc1535`）：
- 干净重编；8082/8081/8080 全部 HTTP **200**，8082/8081 `/health` 版本一致；8092 无占用。
- 启动：DFlash2 6 drafts；engine ready 18.9s；weights 3.72 GiB、state 1033 MiB、
  workspace 1025 MiB、expert cache 3653 MiB；capacity KV 131,072 tokens、nvfp4、
  runtime 2.01 GiB、free 753.1 MiB。
- 生产媒体后缀检查：首轮 `Red`（73.5 tok/s）、第二轮 `cache_n=916` / 84.1 tok/s；工作树干净。

## 第四轮阶段 43：MoE 通用分支 shared expert 并发/宽 down、sparse attention 空闲 split 跳过（2026-12-25，已上线）

decode 分阶段探针（临时环境变量 `Q4_DECODE_PROFILE`，已移除）显示 eager verify 每轮约
42ms，其中 MoE 25.7ms（61%）、mixer(GDN/QSA) 8.0ms、hyper 6.1ms、head 1.9ms、tap 0.4ms；
同时发现 `--expert-misses mapped` 走通用 `moe_experts_gguf` 分支，shared expert 未使用
side stream（串行在主 stream 上），且阶段 42 的 T=1 verify down 让 shared down（n=7 列）
重复解码权重 7 次。改动：
1. `run_moe` 通用分支在支持 decode 时显式调用 `moe_experts_gguf_decode_begin(..., &rank.side)`
   与 finish：shared expert 在 side stream 上与主 up 并发，finish 在 store 前 join。
2. down 分派 chunk 8 且 `records == nullptr`（shared expert）走 T=8 模板，一次覆盖全部列；
   路由 verify（records != nullptr）保持 T=1。
3. sparse attention split 核：越界的空闲 split 直接写 partial sum=0 后返回，跳过 query 加载、
   Hadamard 旋转和 256-float partial 写入；merge 核按 first/counts 计算 active splits 只遍历
   有效 split。

A/B（8092，q4c4，d6/f0.9/l8，输出 SHA 全部一致）：
- 短上下文 3 轮：count **145.25 vs 143.81**（+1.0%）、prose2 **81.59 vs 80.17**（+1.8%）、
  code **92.36 vs 90.63**（+1.9%）。
- 25.5K prompt 4 轮：median **68.91 vs 68.22**、mean 68.64 vs 67.04（无回退）。
- 101K：文本 marker 正确 55.0 tok/s；102.8K 媒体 `BLUE-FALCON-7391, red.` 正确、80.3 tok/s。
- `--expert-misses staged` vs mapped：staged 明显更慢（136.6/72.2/83.6 vs 145.4/81.6/91.7），
  保持 mapped。
- 完整质量门：GSM8K **98/100**（misses 12/87）、MMLU **89/100**（同 11 道错题）、
  HumanEval-30 **30/30**，与基线逐题一致。

上线验证（版本 `0.12.0-rtx3090+ssd-fork-20261130-128-g70d11b4ad`，提交 `70d11b4ad`）：
- 干净重编；8082/8081/8080 全部 HTTP **200**，8082/8081 `/health` 版本一致；8092 无占用。
- 启动：DFlash2 6 drafts；engine ready 19.2s；weights 3.72 GiB、state 1033 MiB、
  workspace 1025 MiB、expert cache 3608 MiB；capacity KV 131,072 tokens、nvfp4、
  runtime 2.01 GiB、free 756.4 MiB。
- 生产媒体后缀检查：首轮 `Red`（77.3 tok/s）、第二轮 `cache_n=916` / 85.5 tok/s；工作树干净。

## 第四轮阶段 44：MoE up 核行级共享内存协作加载（2026-12-25，已上线）

阶段 42/43 后 MoE 仍约占 verify 每轮六成。up 核在 IQ3_XXS、Hidden 2048 下每行 784B
（49 个 16 字节向量）；原路径每个 warp 用大量 2B/4B 零散加载读取 gate/up 行 slice。
改动（`ggml_bridge_vec.cuh` 的 `moe_decode_up_kernel`，仅 `type==IQ3_XXS && Hidden==2048`）：
- 每个 pass 一个 warp 把自己负责的 gate/up 两行用合并 `uint4` 加载写入共享内存
  （每块 25,088B，总共享内存 27,216B，仍 1 block/SM）；
- 各 lane 从共享内存解码自己的 slice；累加顺序保持（每个 acc 元素仍先 slice l 后 l+32），
  输出与 SHA 完全一致。
- 同时试过 16×256 预符号网格表（预计算 `negate_bytes`）无额外收益，已回退。

A/B（8092，q4c4，d6/f0.9/l8，prod=`128-g70d11b4ad`，输出 SHA 全部一致）：
- 短上下文 2 轮：count **153.09 vs 152.75**（+0.2%）、prose2 **85.81 vs 85.71**（+0.1%）、
  code **97.21 vs 96.56**（+0.7%）。
- 25.5K prompt 2 轮：**74.35 vs 74.16**（+0.3%）。
- 101K：文本 marker 正确 53.6 tok/s；102.8K 媒体 `BLUE-FALCON-7391, red.` 正确、78.9 tok/s。
- 完整质量门：GSM8K **98/100**（misses 12/87）、MMLU **89/100**（同 11 道错题）、
  HumanEval-30 **30/30**，与基线逐题一致。

上线验证（版本 `0.12.0-rtx3090+ssd-fork-20261130-130-g0afd1a17e`，提交 `0afd1a17e`）：
- 干净重编；8082/8081/8080 全部 HTTP **200**，8082/8081 `/health` 版本一致；8092 无占用。
- 启动：DFlash2 6 drafts；engine ready 19.9s；weights 3.72 GiB、state 1033 MiB、
  workspace 1025 MiB、expert cache 3698 MiB；capacity KV 131,072 tokens、nvfp4、
  runtime 2.01 GiB、free 751.3 MiB。
- 生产媒体后缀检查：首轮 `Red`（cache_n=916，62.4 tok/s）、第二轮 `cache_n=1826` / 88.4 tok/s；
  工作树干净。

## 第四轮阶段 45：prompt span 缓冲借给 expert cache（2026-12-25，已上线）

动机：实测 decode 对 expert cache 容量高度敏感（auto 3653–3698 MiB 压到 3000 MiB 约 −8%、
2000 MiB 约 −18%），而 prompt span 专用缓冲（span_stack、span_mixed、span_attn_y、span_y
等约 172 MiB）只在 wide/prefill span 使用，decode/verify 期间空闲。沿用现有 slot_pools 的
lend/reclaim/give_back 机制：
- `ExpertCache` 支持每 rank 最多 6 个 lent buffer（原 2 个），`Layer::lent` 扩为 6 槽、
  `Ranges` 扩为 8 段，slot_base/lent_end 改为通用循环；ExpertMisses 的 ranges 自动跟随。
- `grow_expert_cache` 在 pool buffer 之后把 span_stack/span_mixed/span_attn_y/span_y 作为
  额外 loan 交给 cache：decode/verify 时这些内存作为专家槽位（expert cache 3653→3788 MiB，
  workspace 1025→935 MiB）；wide pass 的 `place_pools(true)` 先 reclaim 它们再写 span。
- 输出 SHA 全部一致；完整质量门逐题一致。

A/B（8092，q4c4，d6/f0.9/l8，prod=`130-g0afd1a17e`）：
- 短上下文 2 轮：count **154.50 vs 153.00**（+1.0%）、prose2 **86.57 vs 86.04**（+0.6%）、
  code **98.60 vs 97.82**（+0.8%）。
- 101K：文本 marker 正确 58.8 tok/s；102.8K 媒体 `BLUE-FALCON-7391, red.` 正确、87.6 tok/s；
  prefill 未见回退（TEXT prompt_ms 68.16s，MEDIA 67.49s）。
- 完整质量门：GSM8K **98/100**（misses 12/87）、MMLU **89/100**（同 11 道错题）、
  HumanEval-30 **30/30**，与基线逐题一致。

上线验证（版本 `0.12.0-rtx3090+ssd-fork-20261130-132-g82d3ba958`，提交 `82d3ba958`）：
- 干净重编；8082/8081/8080 全部 HTTP **200**，8082/8081 `/health` 版本一致；8092 无占用。
- 启动：DFlash2 6 drafts；engine ready 19.8s；weights 3.72 GiB、state 1033 MiB、
  workspace **935 MiB**、expert cache **3743 MiB**；capacity KV 131,072 tokens、nvfp4、
  runtime **1.92 GiB**、free 769.1 MiB（lend 的 span 缓冲在 decode 期间计入专家缓存）。
- 生产媒体后缀检查：首轮 `Red`（cache_n=916，74.7 tok/s）、第二轮 `cache_n=1826` / 90.1 tok/s；
  工作树干净。

## 第四轮阶段 46：logits 宽平面尾部借给 expert cache（2026-12-25，已上线）

继续沿用阶段 45 的 loan 机制：head rank 的 logits 平面按 max_logit_rows=256 分配
（248320×256×2 ≈ 121 MiB），但 decode/verify 等窄 pass（tokens ≤ 8）最多只写前 8 列
logits（约 3.8 MiB）。因此：
- `ExpertCache::kMaxLoans` 6→7（`Ranges` 8→9 段、`Layer::lent` 7 槽），允许第 7 个 loan。
- `grow_expert_cache` 把 logits 前 8 行之后的尾部（256 对齐、约 121 MiB）作为 loan 交给
  cache：expert cache 3743→3879 MiB、workspace 935→845 MiB；wide pass（t>8）的
  `place_pools(true)` 在写 logits 前 reclaim，decode/verify 时作为专家槽位。
- 输出 SHA 全部一致；完整质量门逐题一致。

A/B（8092，q4c4，d6/f0.9/l8，prod=`132-g82d3ba958`）：
- 短上下文 2 轮：count **155.46 vs 154.16**（+0.8%）、prose2 **87.06 vs 86.59**（+0.5%）、
  code **99.21 vs 98.40**（+0.8%）。
- 101K：文本 marker 正确 60.5 tok/s；102.8K 媒体 `BLUE-FALCON-7391, red.` 正确、87.8 tok/s；
  prefill 未见回退（TEXT prompt_ms 65.84s，MEDIA 67.06s）。
- 完整质量门：GSM8K **98/100**（misses 12/87）、MMLU **89/100**（同 11 道错题）、
  HumanEval-30 **30/30**，与基线逐题一致。

上线验证（版本 `0.12.0-rtx3090+ssd-fork-20261130-134-g653c20cb1`，提交 `653c20cb1`）：
- 干净重编；8082/8081/8080 全部 HTTP **200**，8082/8081 `/health` 版本一致；8092 无占用。
- 启动：DFlash2 6 drafts；engine ready 19.5s；weights 3.72 GiB、state 1033 MiB、
  workspace **845 MiB**、expert cache **3833 MiB**；capacity KV 131,072 tokens、nvfp4、
  runtime **1.83 GiB**、free 768.8 MiB。
- 生产媒体后缀检查：首轮 `Red`（cache_n=916，75.8 tok/s）、第二轮 `cache_n=1826` / 89.8 tok/s；
  工作树干净。

## 第四轮阶段 47：workspace arena 尾部借给 expert cache（2026-12-25，已上线）

阶段 45/46 借出 span 缓冲与 logits 尾部后，继续处理 workspace：原 arena 317.7 MiB 中
prefill MoE group 占 302 MiB，而窄 pass（decode/verify/draft/materialize）实测峰值仅
≤3.6 MiB（draft 2.9、context 2.6、verify 3.6）。因此：
- `ExpertCache::kMaxLoans` 7→8（Ranges 9→10 段、lent 8 槽）。
- `grow_expert_cache` 将 workspace arena 64 MiB 之后的尾部作为第 8 个 loan 交给缓存：
  wide pass 的 `place_pools(true)` 先 reclaim，窄 pass give_back；前 64 MiB 保留安全余量。
- `Q4_WS_PEAK` 临时探针已移除；输出 SHA 全部一致，完整质量门逐题一致。

A/B（8092，q4c4，d6/f0.9/l8，prod=`134-g653c20cb1`）：
- 短上下文 2 轮：count **158.38 vs 155.75**（+1.7%）、prose2 **87.96 vs 87.21**（+0.9%）、
  code **100.67 vs 99.33**（+1.3%）；expert cache 3879→4104 MiB、workspace 845→619 MiB。
- 101K：文本 marker 正确 58.5 tok/s；102.8K 媒体 `BLUE-FALCON-7391, red.` 正确；prefill 无回退。
- 完整质量门：GSM8K **98/100**（misses 12/87）、MMLU **89/100**（同 11 道错题）、
  HumanEval-30 **30/30**，与基线逐题一致。

上线验证（版本 `0.12.0-rtx3090+ssd-fork-20261130-136-g18416e5d1`，提交 `18416e5d1`）：
- 干净重编；8082/8081/8080 全部 HTTP **200**，8082/8081 `/health` 版本一致；8092 无占用。
- 启动：DFlash2 6 drafts；engine ready 20.1s；weights 3.72 GiB、state 1033 MiB、
  workspace **619 MiB**、expert cache **4059 MiB**；capacity KV 131,072 tokens、nvfp4、
  runtime **1.61 GiB**、free 770.0 MiB。
- 生产媒体后缀检查：首轮 `Red`（cache_n=916，83.5 tok/s）、第二轮 `cache_n=1826` / 88.5 tok/s；
  工作树干净。

## 第四轮阶段 48：vision 缓冲借给 expert cache（2026-12-25，已上线）

显存拆账显示 `vision_backing` 206.6 MiB + `vision_embeddings` 16.0 MiB 只在媒体请求
`set_media` 编码与媒体 prompt 预填期间使用；文本/媒体请求的 decode 都不需要。因此：
- `ExpertCache::kMaxLoans` 8→10（Ranges 10→12 段、lent 10 槽）。
- `grow_expert_cache` 把 `vision_backing`/`vision_embeddings` 作为第 9/10 个 loan；
  `set_media` 开始先 `settle_routes()/forget_prefetches()/place_pools(true)` 把 loan
  reclaim 回来再编码；`pass` 的 wide 判定增加“仍有 media_columns 的序列”（保证短媒体
  prompt 也不提前 give_back）；prompt 完成 `retire_media` 清空后，decode pass give_back，
  vision 显存作为专家槽位。
- 输出 SHA 一致；短媒体两轮 Red/Blue 正确；101K 文本/媒体 marker 正确；质量门逐题一致。

A/B（8092，q4c4，d6/f0.9/l8，prod=`136-g18416e5d1`）：
- 短上下文 2 轮：count **155.33 vs 153.16**（+1.4%）、prose2 **85.33 vs 85.04**（+0.3%）、
  code **98.51 vs 97.36**（+1.2%）；expert cache 4059→4240 MiB、workspace 619→438 MiB。
- 101K：文本 marker 正确 60.5 tok/s；102.8K 媒体 `BLUE-FALCON-7391, red.` 正确、82.6 tok/s；
  短媒体两轮 `Red`/`Blue` 正确。
- 完整质量门：GSM8K **98/100**（misses 12/87）、MMLU **89/100**（同 11 道错题）、
  HumanEval-30 **30/30**，与基线逐题一致。

上线验证（版本 `0.12.0-rtx3090+ssd-fork-20261130-138-g5db04461e`，提交 `5db04461e`）：
- 干净重编；8082/8081/8080 全部 HTTP **200**，8082/8081 `/health` 版本一致；8092 无占用。
- 启动：DFlash2 6 drafts；engine ready 20.1s；weights 3.72 GiB、state 1033 MiB、
  workspace **438 MiB**、expert cache **4240 MiB**；capacity KV 131,072 tokens、nvfp4、
  runtime **1.44 GiB**、free 775.3 MiB。
- 生产媒体后缀检查：首轮 `Red`（cache_n=916，73.1 tok/s）、第二轮 `cache_n=1826` / 89.0 tok/s；
  工作树干净。

## 第四轮阶段 49：`ninfer-actkv-2.0` 自动 prefill chunk 评估（2026-12-27，否决，不合入）

背景：用户同意有选择移植 `melis2023/ninfer-kvmem-actkv` tag `ninfer-actkv-2.0`
（快照提交 `fe78b78`），优先评估自动 prefill chunk。对方实现：
- 默认 `--prefill-chunk 0` 取 1024；显存紧时 `fit_prefill_chunk` 由 executor 收窄到
  256（单序列）/128（多序列），依赖我们分支没有的 `kv_resident_when_short` 池规划；
- 单序列且 `ExpertResidency::Device` 时才尝试 `kWidePrefillChunks{4096,2048}`
  （`chunk_growth_bytes + snapshot + kWideChunkMargin(384 MiB)`）；本机生产是
  `--expert-residency host` + `--expert-cache-mib auto`，宽档分支不会触发。

在现有 `138-g5db04461e` 上用 8092 实测（q4c4、d6/f0.9/l8，生产同参数）：
- 101K 未缓存文本预填（`long_context_dflash2.py`，LOGMODE=text）：
  - `256`：68.18s / **1494.1 tok/s**（profile 轮 1447.3）；
  - `512`：64.16s / **1587.7 tok/s**（+6.3%；profile 轮 1533.6，+6.0%）；
  - `1024`：64.32s / **1583.9 tok/s**（与 512 持平，未再提速）。
  - 显存：workspace 438→488→565 MiB（runtime 1.44→1.48→1.56 GiB）；
    短 bench 同条件 expert cache 4149→4100 MiB（512）；长测试 1024 时
    expert cache 4022 MiB、free 743.6 MiB。
  - 长文本 26-token decode（样本小）：49.5 / 46.4 / 42.1 tok/s。
- 短上下文 7 组交替 A/B（前 3 组 `bench-abc-*` + 追加 4 组 `bench-ab2-*`，
  count/prose2/code）：
  - 中位数：count 154.37→153.67（−0.45%）、prose2 84.35→83.94（−0.49%）、
    code **95.84→93.70（−2.23%）**；
  - 均值：count 154.07→153.49（−0.37%）、prose2 84.36→83.90（−0.54%）、
    code 94.43→93.59（−0.89%，含 c256 一次 86.02 异常）；
  - 前 3 组输出 SHA 逐场景一致；`512` 的 code 解码回退在 7 轮中持续存在。

结论：**不合入自动 chunk 移植，也不改生产 `--prefill-chunk 256`**。对方自动逻辑在本机
host-expert 12GB 配置下只会落回默认 1024（无宽档），而 1024 预填不比 512 快、workspace
多 127 MiB 且 decode 更慢；512 虽有长预填 +6%，但 workspace +50 MiB、短上下文 decode
（尤其 code −2.2%）回退，不满足“decode/显存不回退”门槛。完整移植
`fit_prefill_chunk`/`chunk_growth_bytes` 需引入上游 `kv_resident_when_short` 池规划等
大段结构改动，对本机无收益，故不做。未跑完整质量门（实验在 A/B 阶段否决）。

本阶段无代码改动，工作树保持干净。收口验证（2026-12-27 00:07）：
- 生产恢复：8082/8081/8080 全部 HTTP **200**，8082/8081 `/health` 版本一致
  `0.12.0-rtx3090+ssd-fork-20261130-138-g5db04461e`；8092 无占用。
- 启动：DFlash2 6 drafts；engine ready 19.8s；weights 3.72 GiB、state 1033 MiB、
  workspace 438 MiB、expert cache 4104 MiB；capacity KV 131,072 tokens、nvfp4、
  runtime 1.44 GiB、free 703.5 MiB；context cache 1 active + 1 cached device states。
- 生产媒体后缀检查：首轮 `Red`、第二轮答案含 `Blue` 且 `cache_n=1826`、86.1 tok/s；
  工作树干净。

## 第四轮阶段 50：`--gdn-state-fp16` 接入 Qwen4Exp 评估（2026-12-27，质量门否决并回退）

动机：阶段 49 对照 `ninfer-actkv-2.0` 时发现，`--gdn-state-fp16` 已在我们分支解析且
Qwen3.5 路径消费，但 Qwen4Exp 路径完全忽略。上游 2.0 在 Qwen4Exp 中已支持该选项，且
LinearAttentionStatePool/算子层已有 FP16 recurrent state 支持（含 replay/fold）。因此做
最小接线：
- `ExecutorOptions` 增加 `gdn_state_fp16`，core 从 `EngineOptions` 传入；
- `allocate_gdn_pools` 按选项设 `recurrent_dtype = FP16`（默认仍 FP32）；
- `run_gdn` 的 `ssm` 视图改用 `state.ssm.dtype` 而非硬编码 `DType::FP32`；
- 磁盘缓存 `profile_name` 在开启时追加 `-gdn16`，避免与既有 FP32 StateImage 混淆。

A/B（同一新二进制，4 组交替，8092，q4c4，d6/f0.9/l8）：
- 显存：state **1033→1003 MiB**、runtime **1.44→1.41 GiB**、expert cache
  **4149→4224 MiB**（+75 MiB；live state 减 30 MiB + snapshot 预留减半）。
- 输出变化：count/prose2/code 的 content SHA 全部改变；count 输出长度 466→436；
  prose2 因草稿接受率变化轮数 340→347。
- 解码 TPS（受输出变化影响）：count 153.34→158.31（+3.2%）、code 96.98→99.39
  （+2.5%）、prose2 84.91→83.45（−1.7%）；按轮延迟看 count 34.86→34.35 ms
  （−1.5%）、prose 28.38→27.85 ms（−1.9%）、code 39.03→37.53 ms（−3.8%），
  即算子/显存有真实小收益，但贪心输出发生漂移。

完整质量门（`quality_dflash2_gdn16.py`，同基线配置）**三项全部失败**：
- GSM8K **97/100**（基线 98/100）：除基线 misses #12/#87 外，新增 #16（230→170）；
- MMLU **85/100**（基线 89/100）：基线 11 道错题仍在，另新增 #11/#51/#55/#69；
- HumanEval **29/30**（基线 30/30）：HumanEval/129 FAIL（out=1024、tail 截断，
  SyntaxError: unterminated triple-quoted string literal）。

结论：**否决，不合入并回退**。上游文档的“27B 无 perplexity 变化”不能外推到本机
Qwen4-35B-A3B IQ3_XXS + nvfp4 KV + DFlash2 的贪心路径；FP16 state 舍入会跨层/跨轮漂移
并翻转约 4% MMLU 正确题与 HumanEval 长代码输出，超出可接受质量代价。已恢复三个源文件，
删除 build id 缓存并基于 HEAD `9e4a70cd4` 干净重编（源码与阶段 48 的 `5db04461e` 相同，
版本变为 `0.12.0-rtx3090+ssd-fork-20261130-140-g9e4a70cd4`）。

收口验证（2026-12-27 00:31）：
- 8082/8081/8080 全部 HTTP **200**，8082/8081 `/health` 版本一致
  `0.12.0-rtx3090+ssd-fork-20261130-140-g9e4a70cd4`；8092 无占用。
- 启动：DFlash2 6 drafts；engine ready 20.4s；state 1033 MiB、workspace 438 MiB、
  expert cache 4149 MiB；capacity KV 131,072 tokens、nvfp4、runtime 1.44 GiB、
  free 777.8 MiB。
- 生产媒体后缀检查：首轮 `Red`、第二轮答案含 `Blue`（`cache_n=916`），媒体路径正常；
  工作树干净。

## 生产模型切换：Qwen4-35B-A3B Heretic-v3 去限制版（2026-12-29，已上线）

按用户要求把生产模型换成去限制版本。选型对比后采用 OS-Software 的 Heretic-v3
GSQ-RCO IQ3_XXS（只改 44 个投影张量，0/40 路由专家改动，MTP/vision/ngram 表保持上游），
原因是同架构、同 GSQ-RCO 量化、同 15.54GB 档位，可直接复用现有 NInfer/DFlash2/Vision 链路。

来源与校验（`OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF`，
revision `a31d2884817f3a887bf3df014d9ac4106a287b18`，Apache-2.0）：
- 模型分片 `Qwen4-35B-A3B-Uncensored-Heretic-v3-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
  15,537,914,144 B，SHA256 `f2fdd94c127873cd47c515b8b8308128ded47bd54f48775e4516400815996891`
  （`I:\Bonsai-Project\qwen4-models\heretic-v3\`）；
- `mmproj-Qwen4-35B-A3B-BF16.gguf` 902,822,144 B，SHA256
  `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e`；
- 复用既有 `I:\Bonsai-Project\qwen4-models\Qwen4-35B-A3B-ngram-Q8_0.gguf`（Q8_0）与
  `C:\qwen4-artifacts\ngram.ninfer`，artifact 的 ngram 表摘要
  `3d2a20b504be4f7fe9369e7b22da6a1634496acac504553609aeea327a0d9fa7` 与原生产完全一致；
- 复用既有 RadixArk `Qwen4-35B-A3B-Dflash2`（`model.safetensors`/`config.json`），
  以 `attach_dflash2.py --matrix-format q4_0 --codebook-format q4_0
  --target-feature attention_read` 附加 81 个对象（222,431,744 B）。

转换产物：
- 基础 `.ninfer`：`I:\Bonsai-Project\qwen4-artifacts\heretic-v3\heretic-v3.ninfer`
  （artifact `8a42385c128f4ba3b417830499229d27`，16,396,650,240 B，1188 objects，
  recipe `qwen3_8_flash_next_gguf`，components text/ngram(descriptor)/vision/mtp，
  MTP 取自分片内嵌 `blk.40`，转换耗时 441.4s；`--rows-per-chunk 65536`）；
- 生产 artifact：`C:\qwen4-artifacts\heretic-v3-dflash2-q4c4.ninfer`
  （artifact `75275e8a16f24b50a9dad8bfb6aea534`，16,619,114,752 B，SHA256
  `a5f5cb6aef7b8ae7bc7541cb8d3d582914c2a8d9435f874e14d23715fad0faa0`，base 1188 +
  dflash2 81 objects 校验通过）；
- 新 profile：`C:\qwen4-artifacts\expert-profile-heretic-v3-dflash2-q4c4.bin`
  （由质量门 230 个请求生成，45,489 B，生产启动时继续 `--expert-profile-out` 更新）；
- 旧 artifact/profile 保留为回退；磁盘 KV 因 artifact id 变化自动使用新目录，旧目录保留。

验收：
- 冒烟（8092）：engine ready；state 1033 MiB、workspace 438 MiB、expert cache 4194 MiB、
  runtime 1.44 GiB（与旧版同档）；DFlash2 接受率 count 89.2%、prose 19.9%、code 42.6%；
  短媒体两轮 `Red`/`Blue` 正确。
- 新权重质量基线（旧版权重为 GSM8K 98/100、MMLU 89/100、HumanEval 30/30）：
  - GSM8K **98/100**，misses 变为 #12/#16（旧 #12/#87）；
  - MMLU **86/100**，保留旧 11 道错题并新增 #37/#51/#69（共 14 错）；
  - HumanEval **29/30**，HumanEval/129 在 1024 token 尾截断失败（旧版 30/30）。
  去限制权重存在约 3pt MMLU 与 1 题 HumanEval 的代价，但满足去限制目标且未出现崩溃/乱码。
- 旧/新 A/B（4 组交替，同二进制/同参数/各自 profile；输出内容不同所以同时记录轮延迟）：
  - 显存完全一致：state 1033 MiB、workspace 438 MiB、expert cache 4149 MiB；
  - count：新 175.22 vs 旧 148.64 tok/s（+17.9%；新输出 395 token vs 旧 466 token，
    每轮 36.3 vs 36.0 ms 持平）；
  - prose2：新 82.23 vs 旧 81.92（+0.4%；每轮 27.6 vs 27.5 ms）；
  - code：新 86.21 vs 旧 93.57（−7.9%；每轮 43.7 vs 40.5 ms；接受 348/816 vs 350/810，
    差异来自消融后路由/输出路径，后续可继续用 profile 优化）。
- 长上下文（新模型 + 新 profile）：TEXT 101,870 token，marker 正确，prefill
  **72.48s / 1405.5 tok/s**，decode 52.2 tok/s（旧基线约 68s / 1494 tok/s，同量级）；
  MEDIA 102,775 token，`BLUE-FALCON-7391, red` 正确，prefill **71.58s / 1435.7 tok/s**，
  decode 58.0 tok/s。文本/媒体长上下文功能与缓存链路正常。

上线验证（2026-12-29 01:34）：
- 已更新 `I:\Bonsai-Project\Bonsai-App\Start-Qwen4-Prod.ps1` 的 `$Model`/`$Profile`/
  `$ProfileProd` 指向新 artifact/profile；旧脚本备份在临时目录
  `Start-Qwen4-Prod.ps1.bak-heretic-v3-20261229`。
- 8082/8081/8080 全部 HTTP **200**，8082/8081 `/health` 版本一致
  `0.12.0-rtx3090+ssd-fork-20261130-140-g9e4a70cd4`；8092 无占用。
- 启动：artifact 名称 `Qwen4-35B-A3B-Heretic-v3 IQ3_XXS`；DFlash2 6 drafts；
  engine ready 11.9s；weights 3.72 GiB、state 1033 MiB、workspace 438 MiB、
  expert cache 4149 MiB；capacity KV 131,072 tokens、nvfp4、runtime 1.44 GiB、
  free 787.1 MiB。
- 生产媒体后缀检查：首轮 `Red`（`cache_n=0`），第二轮答案含 `Blue`
  （`cache_n=916`，private_turn_closure），8080/8081/8082 链路正常；工作树干净。

## 阶段 51A：DFlash2 短草稿词表（2026-12-30，已合入并上线）

按 `QWEN4-BASALT-BORROW-PLAN.md` 阶段 51A 借鉴 Basalt-Ampere 的 DFlash2 draft-vocabulary
思路，实现 opt-in `--draft-vocab PATH`：提案头只读取并计算列出的 token 行 + 1,024 行上下文环，
而不是完整 248,320 词表；目标模型 verify 路径不变。代码提交 `fffa19d9d`
（`perf(qwen4): add DFlash2 draft-vocabulary shortlist`），干净重编版本
`0.12.0-rtx3090+ssd-fork-20261130-144-gfffa19d9d`。

实现：
- 新增 `backends/ninfer/src/models/qwen4_exp/dflash_vocab.{h,cu}`：
  `dflash_vocab_gather_rows` 从完整 Q6_K 输出头按 id gather 紧凑行；
  `dflash_vocab_mask_rows` 把未启用的保留/上下文行 logits 置 `-inf`。
- `executor.cpp` 新增短表构建（`build_dflash_shortlist`）：读入严格升序、唯一的 token id
  列表，校验 `id < vocab`、单 piece GGUF-blocks 头、行字节 16B 对齐；复制 listed 行 +
  1,024 行环（按 128 行对齐）到紧凑 Q6_K 头，保留完整头用于上下文行拷贝，并把紧凑头与
  id/valid map 计入 workspace（`memory.ranks[head].workspace_bytes`）。
- 上下文行：1,024 槽环形缓冲；`note_dflash_prompt` 采用 Basalt 语义取 prompt 末尾最多 768 个
  未列出的 token，decode / commit / proposal 的 anchor 也记入环；每次 proposal 前
  `sync_dflash_shortlist` 只把变化的行从完整头拷入紧凑头并同步 id/valid map。
- `dflash2.{h,cpp}`：`DFlash2Operands` 增加 `head_ids` / `head_valid`；短表分支用 FP32 logits
  `[head_rows, masks]`，`candidate_topk` 在短表行上选 16 候选，再经
  `ops::proposal_remap_token_ids` 映射回全局 token id；selector 仍用完整 Q4_0 codebook（设备常驻
  71.6 MiB）与原有验证路径。
- CLI/选项：`--draft-vocab PATH`（`serve_options.cpp`、`engine_options.h`、
  `qwen4_exp_core.cpp`、`executor.h`），必须配合 `--spec dflash2` 且 `--max-concurrency 1`；
  默认关闭保持全词表路径。
- 词表文件：
  - `backends/ninfer/tools/draft-vocab/qwen4-mtp.txt`：Basalt-Ampere
    `data/draft-vocab/qwen4-mtp.txt` 原样 24,000 ids，SHA256
    `9a9b3b442b5019a22b8bc00c94fe7b77752af9fc5ec8917a5ddd7aa7a438033c`
    （0..248076，严格升序；头注释说明仅由英文请求 + 编码代理会话频率选出，24,000 个 id 中
    仅 3 个含汉字）。
  - `backends/ninfer/tools/draft-vocab/qwen4-mtp-bilingual.txt`：为中文生产流量增补的
    38,386 ids，SHA256 `1e547296bd1ce31713ae00316890e142b2985aca3dfb6134b75033b81f658221`：
    24,000 英文/代理基础表 + 436 个中文标点/符号 id（CJK 标点、全角、中文引号/破折号/省略号，
    去除与基础表重复）+ 13,950 个含汉字且 `id < 110000` 的常用汉字/词（去除重复）。
    紧凑 head 为 39,424 行（38,386 + 1,024 环，向上取整到 128）Q6_K，约 63.2 MiB。

验证（8092，生产同参 d6/floor0.9/lookup8 + 对应词表，RTX 3060 12GB；
统一 4 组交替短上下文 / 2 轮中文交替 / 完整质量门 / 长上下文）：
- 先验证 Basalt 原始 24K 英文表（4 组交替）：count 175.82→184.01（+4.7%）、prose2
  82.84→90.12（+8.8%）、code 92.35→92.29（-0.1%）；但中文 3 题显示明显回退：纯 DFlash2
  77.9→68.4 tok/s（接受率 22.5%→17.0%）、第二题 81.6→74.8（24.6%→18.3%），原因即 24K 表
  几乎不含中文 token（中文内容 token listed 覆盖仅 42.5%）。因此保留上游原表不改，新增
  双语表用于生产。
- 最终双语表（干净构建源，4 组交替 base→voc）：
  - count：179.34→**189.53 tok/s（+5.7%）**，content SHA 一致（`82e6d06d`），中位 179.99→189.37；
  - prose2：84.90→**92.76 tok/s（+9.3%）**；base 输出 768 `output_limit`（SHA `28418ed5`），
    短表输出 758 `stop_token`（`871227a5`）——floor 0.9 下验证宽度变化导致提前 10 token EOS；
    同配置 `--draft-min-p 0` 对照时 prose SHA 与 base 完全一致（`28418ed5`）；
  - code：94.83→**95.54 tok/s（+0.7%）**，SHA 一致（`2c39ad8b`）；
  - 显存：state 1033 MiB 不变，workspace 438→**502 MiB（+64）**，runtime 1.44→**1.50 GiB**，
    expert cache auto 约 4176–4221 MiB（baseline 4240–4285）。
- 中文 3 题（2 轮交替，最终双语表）：第一题纯 DFlash2 77.2→**80.3 tok/s（+4.0%）**，
  接受率 22.5%→22.9%；第二题 mixed wall 3.64/3.63→3.47/3.46s（decode 77.3→81.7）；
  第三题一轮 82.05→82.6、另一轮受瞬时 GPU 抖动为 67.4（accepted 与输出均完全相同）；
  三题 content/reasoning SHA 全部与 base 一致。
- 完整质量门（最终双语表，`quality_heretic_dv.py`，230 请求）与 Heretic-v3 基线**逐题一致**：
  - GSM8K **98/100**，misses 仍为 #12/#16；
  - MMLU **86/100**，仍为同样的 14 道错题（#7/#10/#24/#27/#34/#37/#40/#47/#51/#62/#63/#69/#89/#92）；
  - HumanEval **29/30**，仍仅 HumanEval/129 在 1024 token 截断失败。
- 长上下文（最终双语表）：
  - TEXT 101,870 token：marker 正确，prefill **68.30s / 1491.4 tok/s**（基线 72.48s / 1405.5），
    decode 51.9（基线 52.2），DFlash2 accepted 17/48（35.4%）；
  - MEDIA 102,775 token：marker 正确 + `Red` 正确，prefill **69.90s / 1470.2 tok/s**
    （基线 71.58s / 1435.7），decode **60.8**（基线 58.0），accepted 24/96（25.0%）；
  - TOOL 109,977 token（25 个工具 schema + 长 archive，max_tokens 512）：正确返回
    `tool_calls` 1 个 `lookup_entry({"entry_number":2450})`；短表 prefill 74.90s/1468.3 tok/s、
    decode **47.0 tok/s**（baseline 同请求 75.01s/1466.1、45.5 tok/s，均为 24 轮 accepted 30/144，
    53 output tokens），首轮短表曾测得 24.4 tok/s 的瞬态低值，复跑即恢复 47.0。
- 结论：**通过并合入**。相对严格“输出 SHA 不变”门，count/code 与中文三题 SHA 全一致，
  质量门 230 题逐题一致；仅 prose2 长文本在 floor 0.9 下因验证宽度变化提前 stop（10 token），
  已记录该数值行为，`min-p 0` 对照可完全复现基线 SHA。

上线（2026-12-30 01:06，干净重编后）：
- 已更新 `I:\Bonsai-Project\Bonsai-App\Start-Qwen4-Prod.ps1`：新增 `$DraftVocab`、存在性检查与
  `--draft-vocab $DraftVocab` 参数；备份在
  `C:\Users\Administrator\AppData\Local\Temp\opencode\qwen4-link\Start-Qwen4-Prod.ps1.bak-51a-20261230`。
- 8082/8081/8080 全部 HTTP **200**；8082/8081 `/health` 版本一致
  `0.12.0-rtx3090+ssd-fork-20261130-144-gfffa19d9d`；8080 `/` 与 `/v1/models` 200；8092 空闲。
- 启动日志：`Qwen4 DFlash2 draft vocabulary: 38386 listed tokens + 1024 context rows; head reads
  39424 of 248320 rows (63.2 MiB compact GGUF head)`；DFlash2 6 drafts；state 1033 MiB、
  workspace 502 MiB、expert cache 4176 MiB、runtime 1.50 GiB、free 735.5 MiB；KV 131,072 tokens nvfp4。
- 生产媒体后缀验证：首轮响应以 `Red` 结尾（`...The color is red.Red`），第二轮以 `Blue` 结尾
  （`...The answer should be one word: Blue.Blue`）；第二轮 `cache_n=916/1850`
  （private_turn_closure），媒体链路正常。工作树干净。

## 阶段 51B：DFlash2 加宽否决 + 数字行序列草稿 `--draft-series`（2026-12-30，已上线）

### 51B-1：DFlash2 窗口加宽复测（否决，保持 6 drafts）
在 `qwen4_exp_core` 暂放宽 `draft_tokens<=15` 后，用 8092、双语短表、floor 0.9/lookup 8
做 6/7/8/9 drafts 两组交替筛选：
- d6：count 188.77、prose2 92.58、code 95.85 tok/s；
- d7：count 186.70（−1.1%）、prose2 91.29（−1.4%）、code 94.02（−1.9%），state
  1033→1044 MiB；虽 count 轮数 62→58、每轮接受 336/406，但验证宽度从 7 增至 8 列后
  每轮耗时上升约 9%，净回退；
- d8/d9：启动失败 `sliding_window_attention workspace: invalid envelope or token interval`
  （现有验证/滑动窗口 workspace 只覆盖到 8 列）。已恢复原 `draft_tokens<=7` 限制，生产保持
  DFlash2 6 drafts / floor 0.9 / lookup-ngram 8。

### 51B-2：数字行算术序列草稿（opt-in `--draft-series`，通过）
按 Basalt 的 series drafter 思路，新增 opt-in `--draft-series`：
- `SpeculativeOptions::draft_series`（`engine_options.h`）、`--draft-series` 解析/帮助
  （`serve_options.cpp`）、`qwen4_exp_core.cpp` 实现；
- 启动时用 `Frontend::tokenize_text/token_bytes` 校验并缓存 Qwen4 的单数字 token（0..9）与
  换行 token；运行时不依赖硬编码 id；
- 每轮提案前扫描 `slot.fed` 尾部数字/换行（最多 128 token、最近 4 个换行），要求最后至少
  3 个完整整数行构成等差数列（任意步长，含 0/负步长），然后按数值生成后续数字+换行 token
  直到 `--draft-tokens` 上限；支持当前行只生成了一半数字（前缀校验）以及位数进位/宽度变化
  （9→10、99→100 等）；
- series 提案优先于 `--lookup-ngram` 与 DFlash2（该轮跳过 DFlash2 propose），未命中数字行时
  自动回退调用链；目标模型 verify 逐 token 验证，错误提案只浪费草稿、不改变输出；统计暂计入
  request log 的 `ngram_*` 提案字段（含 series）。
- 编译与验证（8092，生产同参 d6/f0.9/l8 + 双语短表，4 组交替 base → `--draft-series`）：
  - count：**193.19 → 208.97 tok/s（+8.2%）**，四轮 209.03/208.73/208.98/209.16 全部
    稳定过 200；轮数 62→59，series 命中 53 轮、接受 313/318（98.4%）；content SHA 与基线
    完全一致（`82e6d06d`）；
  - prose2：94.24 → 94.26 tok/s（SHA `871227a5` 一致）；code：97.38 → 97.38
    （SHA `2c39ad8b` 一致）；显存不变（state 1033 MiB、workspace 502 MiB、expert cache
    4266 MiB、runtime 1.50 GiB）；
  - 完整质量门（`quality_heretic_dv.py` + `DRAFT_VOCAB` + `SERIES=1`）：GSM8K **98/100**
    （misses #12/#16）、MMLU **86/100**（同样 14 错）、HumanEval **29/30**（仅 HE/129
    截断），与基线逐题一致；
  - 长上下文：TEXT 101,870 marker 正确，prefill **66.93s / 1522.1 tok/s**、decode 50.5；
    MEDIA 102,775 marker+`Red` 正确，prefill **67.87s / 1503.8 tok/s**、decode **64.6**；
    TOOL 109,977 请求正确返回 `tool_calls` 1 个 `lookup_entry({"entry_number":2450})`，
    prefill 73.94s/1487.5 tok/s、decode 45.3；
  - 结论：通过并上线。

提交 `d04814e80`（`perf(qwen4): add numeric-line series drafting for Qwen4`），干净重编版本
`0.12.0-rtx3090+ssd-fork-20261130-147-gd04814e80`。

上线（2026-12-30 14:43）：
- `Start-Qwen4-Prod.ps1` 新增 `'--draft-series'`；备份
  `Start-Qwen4-Prod.ps1.bak-series-20261230`；
- 8082/8081/8080 全 HTTP **200**，8082/8081 `/health` 版本一致
  `0.12.0-rtx3090+ssd-fork-20261130-147-gd04814e80`；进程命令行含 `--draft-series`；
- 启动日志：draft vocabulary 38386 listed + 1024 context rows（63.2 MiB）；DFlash2 6 drafts；
  state 1033 MiB、workspace 502 MiB、expert cache 4221 MiB、runtime 1.50 GiB、free 767.9 MiB；
- 生产媒体后缀：首轮 `Red`（`The color is red.Red`），第二轮 `Blue`（`...one word: Blue.Blue`），
  第二轮 `cache_n=1850`；8092 空闲，工作树干净。

## 阶段 51C：series 专属 7 drafts（验证宽 8）实验，否决（2026-12-30，未合入）

假设：DFlash2 保持 6 drafts，只让 `--draft-series` 命中数字行时提出 7 drafts、用 8 列验证，
count 可再提升而 prose2/code 不变。

实现（临时，未提交，已回退）：
- `ExecutorOptions::draft_extra_tokens`（executor.h），`verify_width = draft_tokens + 1 + extra`；
  DFlash2 proposal 宽度固定回 `draft_tokens + 1`；NgramDraftPrefetch steps 随额外列扩展；
- `qwen4_exp_core.cpp` 增加 `round_drafts = min(drafts + 1, 7)`，按 7 drafts / 8 列重排
  `all_drafts`、`spec_drafts`、token mask / logprob / accept workspace、host staging 与
  `accepted_per_position`，并限制尾部上下文 room；series 命中时 cap=7，lookup 仍为 6。

4 组交替 A/B（8092，生产同参 d6/f0.9/l8 + 双语短表，series6 → series7）：
- count：**206.13 → 211.81 tok/s（+2.8%）**，四轮 series7 为 211.61/211.89/212.10/211.66，
  series6 为 204.65/206.87/206.76/206.25；输出 SHA 仍为 `82e6d06d`；
- prose2：93.75 → 93.58（−0.18%，四轮全部略降）；code：97.07 → 96.66（−0.42%，四轮
  全部略降）；SHA 均不变（`871227a5` / `2c39ad8b`）；
- 内存：state 1033→1044 MiB、workspace 502→503 MiB（宽度 8 的 KV stream pool 等）、
  expert cache 4221→4177 MiB；runtime 1.50→1.51 GiB。

原因：7 drafts 把每轮平均输出从约 6.7 提到 7.45 token（+11%），但 8 列验证每轮成本也约
+10%（更多列路由到更多专家、KV pool/记录布局变宽），几乎抵消；相对 6-draft series 只剩
+2.8% count，且导致 prose2/code 轻微回退、显存余量下降。

决策：不符合“prose2/code 不回退”合入门槛，**否决并回退**三个源文件；保留 51B 的 6-draft
`--draft-series` 生产配置。干净重编 HEAD `f4766b2ad` 版本
`0.12.0-rtx3090+ssd-fork-20261130-148-gf4766b2ad`，生产 8080/8081/8082 已恢复 HTTP 200、
媒体 Red/Blue 正常（`cache_n=916`）、8092 空闲，工作树干净。

## 阶段 52：MoE verify 上行核行级共享内存加载扩展到全部主流 IQ2/IQ3 专家量化（2026-12-30，已上线）

动机（nsys 全量 kernel 统计，8092 生产同参，5 个短请求 27.9s GPU 时间）：
MoE up 26.9% + down 26.7% = 53.6%，是当前最大热点；dense vec 18.3%、cuBLAS hyper GEMM 11.2%。
up 核里最大单个 kernel 是 `moe_decode_up_kernel<IQ3_S(21), T=4, 2048>` 2.62s（9.4%），
其次 IQ2_S/IQ2_XXS/IQ2_XS/IQ1_M/IQ1_S 等；阶段 44 的行级共享内存 staging 此前只对
IQ3_XXS 生效（Heretic-v3 GSQ-RCO 混合量化中只占 up 的约 6%）。

改动（`backends/ninfer/src/ops/linear/gguf/ggml_bridge_vec.cuh`）：
- `moe_decode_up_kernel` 的 `kStageUp` 从 `type==IQ3_XXS && Hidden==2048` 扩展为
  Hidden==2048 且 type 属于 IQ3_XXS / IQ3_S / IQ2_S / IQ2_XXS / IQ2_XS / IQ1_M / IQ1_S；
  这些类型的 2048 宽行字节数都是 16 的整数倍（最大 IQ3_S 880B，16 warps × gate/up
  两行 staging ≤ 28.2KB，连同 table/group 仍放得进 48KB 共享内存）；
- 同一 warp 用合并 `uint4` 加载 gate/up 两行到共享内存，再按原 slice 顺序 decode/dot；
  每列累加顺序不变，输出逐位一致；
- 清理/否决的试验（均未保留）：routed verify `T=1`/`T=2` 分派（code 回退 0.9%/4.2%）、
  shared Q8_0 up `T=8`（三项均略慢）、down 核行 staging（count/prose/code 回退约 10%，
  共享内存/同步开销超过收益，已回退）。

4 组交替 A/B（8092，生产同参 d6/f0.9/l8 + 双语短表 + `--draft-series`，
prev=`148-gf4766b2ad` → staged=`150-g4149147e2`）：
- count：205.52 → **215.68 tok/s（+4.9%）**，prev 205.82/205.43/205.41/205.40，
  staged 216.53/215.65/215.02/215.53，SHA `82e6d06d` 一致；
- prose2：93.63 → **96.07 tok/s（+2.6%）**，prev 93.84/93.58/93.58/93.53，
  staged 96.04/96.07/96.10/96.06，SHA `871227a5` 一致；
- code：96.88 → **104.35 tok/s（+7.7%）**，prev 97.02/96.82/96.78/96.89，
  staged 104.21/104.42/104.37/104.39，SHA `2c39ad8b` 一致；
- 显存不变：state 1033 MiB、workspace 502 MiB、expert cache 4221 MiB、runtime 1.50 GiB。

完整质量门（`quality_heretic_dv.py` + 双语短表 + `SERIES=1`）与基线逐题一致：
- GSM8K **98/100**（misses #12/#16）；
- MMLU **86/100**（同样 14 错：#7/#10/#24/#27/#34/#37/#40/#47/#51/#62/#63/#69/#89/#92）；
- HumanEval **29/30**（仅 HE/129 截断失败）。

长上下文（新构建）：
- TEXT 101,870：marker 正确，prefill **67.39s / 1511.7 tok/s**，decode **61.9**（51B 基线约 50.5）；
- MEDIA 102,775：marker + `Red` 正确，prefill **68.80s / 1493.9 tok/s**，decode **72.7**
  （51B 基线约 64.6）；
- TOOL 109,977：正确返回 `tool_calls` 1 个 `lookup_entry({"entry_number":2450})`，
  prefill 74.44s / 1477.4 tok/s，decode **52.1**（51B 基线约 45.3）。

提交 `4149147e2`（`perf(qwen4): stage IQ2/IQ3 MoE up rows in shared memory`），
干净重编版本 `0.12.0-rtx3090+ssd-fork-20261130-150-g4149147e2`。

上线验证（2026-12-30 18:31）：
- 8082/8081/8080 全部 HTTP **200**，8082/8081 `/health` 版本一致
  `0.12.0-rtx3090+ssd-fork-20261130-150-g4149147e2`；8092 无占用；
- 启动日志：draft vocabulary 38386 listed + 1024 context rows；DFlash2 6 drafts；state 1033 MiB、
  workspace 502 MiB、expert cache 4221 MiB、runtime 1.50 GiB、free 784.6 MiB；
- 生产媒体后缀：首轮 `Red`（`...The color is red.Red`），第二轮 `Blue`
  （`...one word: Blue.Blue`），第二轮 `cache_n=916`；工作树干净。

## 阶段 53：prepared MoE down 共享内存裁剪 + Q6_K 对齐字加载（2026-12-30，已上线）

背景：阶段 52 后 nsys 统计中 MoE down 仍约占 26.7%（其中 IQ3_S 路由 down T=1 5.9%、
T=4 5.3%、T=2 3.6%，Q8_0 shared down 7.3%），dense vec 18.3%（其中 Q6_K 约 1.86s/6.7%）。
两项保持逐位一致的改动：

1. `moe_decode_down_kernel` 增加编译期 `Prepared` 模板参数（`ggml_bridge_vec.cuh`）；
   路由专家 decode 由 `decode_finish` 预先量化 middle（`p.qs != nullptr`），此前内核仍为
   未准备路径静态分配 `qs/ds/qsum`（`kDecodeTokens*kWidth` 等约 5 KiB 共享内存），挤占
   占用率（IQ3_S 6736→约 1616 B，7→8 blocks/SM；IQ2_S 13.3→8.2 KiB，3→5 blocks/SM）。
   `Prepared=true` 特化不再分配这些共享数组；shared expert（Q8_0，`p.qs == nullptr`）仍走
   `Prepared=false` 的共享量化路径；`moe_decode_down_chunk` 按 `args.qs` 分派。
2. Q6_K 解码器改用对齐 32 位字加载 + `__funnelshift_r` 重组 4 字节（块 210 B 仅 2 字节对齐，
   原先每 slice 用 32 次 16 位加载读 `ql/qh`）；数学与每个字的值逐位一致。
   同时试过 Q8_0 解码器同样改法，count 持平（+0.02%）但 prose2/code 略降
   （−0.09%/−0.29%），已回退不合入。

4 组交替 A/B（8092，生产同参 d6/f0.9/l8 + 双语短表 + `--draft-series`，
p52=`150-g4149147e2` → p53=`153-g9abece827`）：
- count：215.80 → **223.28 tok/s（+3.5%）**，p52 215.43/216.01/215.75/216.03，
  p53 223.00/223.27/223.74/223.12，SHA `82e6d06d` 一致；
- prose2：96.03 → **96.75 tok/s（+0.7%）**，p52 96.13/95.98/96.03/95.99，
  p53 96.85/96.65/96.75/96.75，SHA `871227a5` 一致；
- code：104.31 → **106.36 tok/s（+2.0%）**，p52 104.50/104.23/104.31/104.21，
  p53 106.52/106.28/106.31/106.35，SHA `2c39ad8b` 一致；
- 显存不变：state 1033 MiB、workspace 502 MiB、expert cache 4221 MiB、runtime 1.50 GiB。

完整质量门（`quality_heretic_dv.py` + 双语短表 + `SERIES=1`）与基线逐题一致：
- GSM8K **98/100**（misses #12/#16）；
- MMLU **86/100**（同样 14 错：#7/#10/#24/#27/#34/#37/#40/#47/#51/#62/#63/#69/#89/#92）；
- HumanEval **29/30**（仅 HE/129 截断失败）。

长上下文（新构建）：
- TEXT 101,870：marker 正确，prefill **67.40s / 1511.3 tok/s**，decode 57.1（26-token
  短样本，与 61.9 为同一档波动）；
- MEDIA 102,775：marker + `Red` 正确，prefill **68.87s / 1475.5 tok/s**，decode **73.6**；
- TOOL 109,977：正确返回 `lookup_entry({"entry_number":2450})`，prefill 74.43s / 1477.6 tok/s，
  decode **52.3**；prefill 与阶段 52 持平。

提交 `9abece827`（`perf(qwen4): trim prepared MoE down shared memory and vectorize Q6_K decode`），
干净重编版本 `0.12.0-rtx3090+ssd-fork-20261130-153-g9abece827`。

上线验证（2026-12-30 19:53）：
- 8082/8081/8080 全部 HTTP **200**，8082/8081 `/health` 版本一致
  `0.12.0-rtx3090+ssd-fork-20261130-153-g9abece827`；8092 无占用；
- 启动：draft vocabulary 38386 listed + 1024 context rows；DFlash2 6 drafts；state 1033 MiB、
  workspace 502 MiB、expert cache 4221 MiB、runtime 1.50 GiB、free 784.4 MiB；
- 生产媒体后缀：首轮 `Red`（`...The color is red.Red`），第二轮 `Blue`
  （`...one word: Blue.Blue`），第二轮 `cache_n=916`；工作树干净。

## 阶段 54：shared expert middle 在 up 核内一次量化（2026-12-30，已上线）

背景：nsys 统计中 shared expert（40 层，Q8_0）down 核约 2.04s（7.3%），其 `run_shared`
未设置 `down.qs`，每个 down 块（每层 64 个 row-group 块）都在共享内存里重复量化整段
middle（tokens×512 值），64 倍冗余。

改动（`moe_experts_gguf.cu`、`moe_experts.h`）：
- `GgufMoeDecode` 增加 `shared_middles` workspace（`prepared_bytes(width, tokens)`，约 7 KiB），
  decode workspace 预算同步计入；
- `run_shared` 复用 `moe_decode_up_kernel` 已有的 middle 量化路径：给 shared up 传入
  `middle_qs/middle_ds/middle_qsum`（指向 `shared_middles`）及按 shared_down 量化类型设置的
  `middle_transposed`，由 up 的 16 个 row-group 块各自量化自己的 32 行组一次；
- shared down 设置 `down.qs/ds/qsum`，走阶段 53 的 `Prepared=true` down 核，不再在每块内
  量化 middle。数学与原路径逐位一致，输出 SHA 不变。
- 试过让 shared up 改读 prepared inputs（避免输入重复量化）：只改中段（不预输入）时
  count/prose2/code 全部不降；预输入版本 count 略低（+0.0~1% prose2 但 count 回退），不加。
  另试过单独 launch 量化内核：每轮多 40 次 launch，count 回退约 1%，弃用。

4 组交替 A/B（8092，生产同参 d6/f0.9/l8 + 双语短表 + `--draft-series`，
p53=`153-g9abece827` → p54=`155-gf79c8545b`）：
- count：222.76 → **223.03 tok/s（+0.1%）**，p53 222.68/223.17/223.08/222.11，
  p54 223.14/224.17/222.03/222.78，SHA `82e6d06d` 一致；
- prose2：96.73 → **97.59 tok/s（+0.9%）**，p53 96.93/96.76/96.69/96.56，
  p54 97.62/97.69/97.45/97.59，SHA `871227a5` 一致；
- code：106.23 → **106.62 tok/s（+0.4%）**，p53 106.47/106.38/105.89/106.17，
  p54 106.71/106.79/106.19/106.80，SHA `2c39ad8b` 一致；
- 显存不变：state 1033 MiB、workspace 502 MiB、expert cache 随空闲内存 auto 在
  4130–4266 MiB 间波动、runtime 1.50 GiB。

完整质量门（`quality_heretic_dv.py` + 双语短表 + `SERIES=1`）与基线逐题一致：
- GSM8K **98/100**（misses #12/#16）；
- MMLU **86/100**（同样 14 错：#7/#10/#24/#27/#34/#37/#40/#47/#51/#62/#63/#69/#89/#92）；
- HumanEval **29/30**（仅 HE/129 截断失败）。

长上下文（新构建）：
- TEXT 101,870：marker 正确，prefill **67.78s / 1503.0 tok/s**，decode **64.0**；
- MEDIA 102,775：marker + `Red` 正确，prefill **69.16s / 1474.6 tok/s**，decode **73.5**；
- TOOL 109,977：正确返回 `lookup_entry({"entry_number":2450})`，prefill 76.31s / 1441.2 tok/s，
  decode **49.7**（首跑 15.8 为瞬态低值，复跑恢复 49.7）；无回退。

提交 `f79c8545b`（`perf(qwen4): quantize shared expert middle once in the up kernel`），
干净重编版本 `0.12.0-rtx3090+ssd-fork-20261130-155-gf79c8545b`。

上线验证（2026-12-30 21:07）：
- 8082/8081/8080 全部 HTTP **200**，8082/8081 `/health` 版本一致
  `0.12.0-rtx3090+ssd-fork-20261130-155-gf79c8545b`；8092 无占用；
- 启动：draft vocabulary 38386 listed + 1024 context rows；DFlash2 6 drafts；state 1033 MiB、
  workspace 502 MiB、expert cache 4130 MiB、runtime 1.50 GiB、free 736.0 MiB；
- 生产媒体后缀：首轮 `Red`（`...The color is red.Red`），第二轮 `Blue`
  （`...one word: Blue.Blue`），第二轮 `cache_n=916`；工作树干净。

## 阶段 55：Basalt 风格固定宽度十进制字段 layout series 草稿（2026-12-30，已上线）

背景：按“从其他引擎借鉴”的清单先落地 Basalt `suffix_drafter.cpp` 的 series 思路扩展。
现有 `propose_series` 只识别“整行纯数字 + 换行”的数列（1..120 等）；Basalt 的 layout
detector 能找到任意重复 token 布局中的固定宽度十进制字段（行内计数器、零填充编号、
时间戳/表格字段等），并在保持 greedy 输出不变的前提下加速结构化输出。

改动（`backends/ninfer/src/runtime/engine/qwen4_exp_core.cpp`）：
- 新增 `propose_layout_series`：先保留原 `propose_series`（整行数字数列，支持进位/宽度变化），
  未命中时扫描 `slot.fed` 尾部最多 1024 token：
  - 尝试 stride 2..min(n/3,256)，要求尾块最近三个周期大致一致（不一致位置 ≤ stride/2）
    且最后两个 token 至少一个重复（O(1) 预筛）；
  - 常量/周期列（cycle 1..4）直接复制历史 token；连续数字列（1..9 位，支持零填充）
    解析三行数值，步长非零且相等时按固定宽度生成下一字段（支持 9→10 等进位但保持宽度）；
  - 至少有一个推进的数字字段才返回（避免纯周期文本误触发）；
  - 前置 O(1) 门槛：尾部 128 token 内必须出现相邻数字 token 对，否则跳过 stride 扫描，
    保证 prose/code 无数字布局时几乎零开销；
  - 最多产出现在 `--draft-tokens`（6）个草稿，仍由目标模型逐 token 精确验证。
- 其他引擎调研（未改代码）：Basalt Qwen4 `--spec 32` 宽验证需要目标 verify 宽度 16/32；
  当前 DFlash2 的 sliding_window_attention 对 16×2 heads 最多 8 token
  (`sliding_window_attention_max_tokens=8`)，且 MoE decode 的 `kVectorTokens=8`、dense
  vec `columns 1..8`、executor replay/KV stream width 都需要重做；12GB host expert
  cache 下宽验证还会让每层独热专家数从约 50 增到 160+，暂不贸然改大内核；已记录为
  后续独立阶段候选。

验证（8092，生产同参 d6/f0.9/l8 + 双语短表 + `--draft-series`，`p54`=`155-gf79c8545b`
→ `p55`=`157-g144ab2c96`）：
- 固定宽度 CSV 夹具（600 token，`item_0001 value=1001 status=ok` 递增，4 位零填充）：
  p54 decode **128.61 / 133.85 tok/s**，新版 **157.46 / 166.43 / 160.89 / 172.06 tok/s
  （约 +21–25%）**；内容 SHA `c7a933d5979097a5` 一致；新版 layout 草稿 408 proposed /
  389 accepted（95.4%），p54 同夹具 lookup 210/42；
- 标准 4 组交替 A/B（count/prose2/code）：count 213.52→**213.80 tok/s（+0.13%）**，
  prose2 94.75→94.74（−0.01%），code 102.39→**102.62（+0.22%）**，SHA 全部一致
  （`82e6d06d` / `871227a5` / `2c39ad8b`）；标准输出不触发 layout，仅保留微小预筛开销；
- 完整质量门与基线逐题一致：GSM8K **98/100**（misses #12/#16）、MMLU **86/100**
  （同样 14 错）、HumanEval **29/30**（仅 HE/129 截断失败）。

提交 `144ab2c96`（`perf(qwen4): add fixed-width layout series drafting fallback`），
干净重编版本 `0.12.0-rtx3090+ssd-fork-20261130-157-g144ab2c96`。

长上下文：
- TEXT 101,870：marker 正确，prefill 68.76s / 1481.5 tok/s，decode 56.0；
- MEDIA 102,775：marker + `Red` 正确，prefill 69.10s / 1487.3 tok/s，decode 64.7；
- TOOL 109,977：正确返回 `lookup_entry({"entry_number":2450})`，prefill 74.83s / 1469.6 tok/s，
  decode 48.7。

上线验证（2026-12-30 21:57）：
- 8082/8081/8080 全部 HTTP **200**，8082/8081 `/health` 版本一致
  `0.12.0-rtx3090+ssd-fork-20261130-157-g144ab2c96`；8092 无占用；
- 启动：draft vocabulary 38386 listed + 1024 context rows；DFlash2 6 drafts；state 1033 MiB、
  workspace 502 MiB、expert cache 4176 MiB、runtime 1.50 GiB、free 768.0 MiB；
- 生产媒体后缀：首轮 `Red`（`...The color is red.Red`），第二轮 `Blue`
  （`...one word: Blue.Blue`），第二轮 `cache_n=916`；工作树干净。

## 阶段 56：Basalt SuffixDrafter 与 CPU/GPU 专家拆分复测（2026-12-30，全部否决）

按 55 的借鉴清单继续做了两组真实 A/B，均未保留代码：

### 56-1：Basalt SuffixDrafter（增量后缀索引，opt-in `--suffix-draft N`）
按 `basalt-ref/src/spec/suffix_drafter.cpp` 移植简化版：双哈希表（末 3 token 与末 8 token，
各 4 路最近位置）、按前缀增量 sync、最长后缀匹配、无全账本线性扫描；每槽懒分配、目标验证
保持输出不变。4 个变体各 1 轮（8092，生产同参 + 双语短表 + series）：
- base(p55)：count 222.31 / prose2 97.09 / code 105.91 tok/s；
- suffix min-match 8：222.18 / 97.00 / 106.21（SHA 全一致，基本持平）；
- suffix min-match 6：222.10 / 97.12 / 104.59（code −1.2%）；
- suffix min-match 4：221.35 / 95.89 / 102.80（prose2/code 明显回退）。
原因：Qwen4 的 `lookup-ngram 8` 在 prose/code 上命中后接受率已高（prose 39/48、code 44/72），
低于 8 token 的后缀会产出较多错误草稿并抢占 DFlash2 的提案轮；8 token 的哈希索引只把线性
扫描变快，命中和提案与 lookup 基本一致，标准短上下文无可测收益（长上下文 CPU 扫描开销本身
占比 <0.1%）。结论：**否决并回退**，保留 `--lookup-ngram 8`。

### 56-2：CPU/GPU 拆分缺失专家（`--expert-misses staged --expert-dma-share`）
动机：llama.cpp MoE cache/KTransformers 用 CPU pool 计算部分 miss；本机 Ryzen 5 5600
6 核 12 线程 AVX2。用 p55 二进制在生产同参下测：
- base（mapped）：count 210.21 / prose2 91.72 / code 100.41 tok/s；
- staged dma-share 1：207.12 / 87.52 / 97.49（−1.5/−4.6/−2.9%）；
- staged dma-share auto：198.93 / 80.96 / 86.88（−5.4/−11.7/−13.5%）；
- staged dma-share 0.5：201.87 / 83.13 / 91.84（−4.0/−9.4/−8.5%）。
所有变体输出 SHA 一致；CPU 计算/PCIe staged 带宽不足以抵消与 cached GPU 专家的同步和抢占。
结论：**否决**，保持 `--expert-misses mapped`。

### 后续候选（未实施）
- 宽验证 16/32 列需要 T=16/32 MoE decode 模板、executor replay/KV stream 宽度扩容及
  DFlash2 commit 分段（sliding-window attention 上限 8 token），且 12GB host expert cache
  下每层独热专家数会从约 50 涨到 110–160，属于独立大阶段；
- dense/head int8 + hyper FP8、QSA/prompt 融合、DFlash2 batch 等需要改 converter/内核并过
  质量门，留待后续。

收口：源码恢复到阶段 55 HEAD `348794dc0`，干净重编版本
`0.12.0-rtx3090+ssd-fork-20261130-158-g348794dc0`；未改生产参数；工作树干净。

收口验证（2026-12-30 22:26）：
- 8082/8081/8080 全部 HTTP **200**，8082/8081 `/health` 版本一致
  `0.12.0-rtx3090+ssd-fork-20261130-158-g348794dc0`；8092 无占用；
- 启动：DFlash2 6 drafts；state 1033 MiB、workspace 502 MiB、expert cache 4221 MiB、
  runtime 1.50 GiB、free 791.2 MiB；
- 生产媒体后缀：首轮 `Red`，第二轮 `Blue`（`cache_n=916`）；工作树干净。


## 阶段 57：series 宽验证 16 列（2026-12-30，合入）

按 56 的候选清单实现单序列 series 宽验证，生产参数不变，greedy 输出 SHA 与质量门保持：

改动：
- `executor.h` / `executor.cpp`：新增 `ExecutorOptions::draft_extra_tokens`；
  `verify_width = draft_tokens + 1 + draft_extra_tokens`（上限 16）；DFlash2 proposer 保持
  自身 6-draft 块（width 7），仅目标验证按实际提案宽度展开；`prefill_chunk` 下限按
  `verify_width` 计算；DFlash2 context commit 超过 8 token 时分段 ≤8（16×2 heads 的
  sliding-window attention 上限 8）。
- `qwen4_exp_core.cpp`：`--draft-series` 且并发 1 时设置
  `draft_extra_tokens = 15 - draft_tokens`，`round_drafts=15`；数字/固定布局 series 提案
  上限从 drafter 宽度提高到 `min(round_drafts, room)`，lookup 仍按 drafter 宽度提案；
  acceptance/sampling/mask/stats 缓冲按 `round_drafts` 扩容。
- `ggml_bridge.h`、`ggml_bridge_vec.cuh`、`moe_experts_gguf.cu`：MoE 向量 decode 从 8 扩到
  16 token（`kVectorTokens=16`、`kDecodeTokens=16`、`MoeDecodeRecord` pairs/columns[16]）；
  单 token down rows 核的记录共享内存固定为 `kDownRowsSlots=16`（≤top-k），避免共享内存
  膨胀；dense vec 1..8 列分派不变。
- KV stream pool 宽度固定为 drafter 验证宽度（`verify_width - draft_extra_tokens` = 7）：
  宽 series 轮读 staging 且保持 eager，不扩大 pool/state、不挤占 expert cache；验证 Graph
  仅对 `t<=8` 且 `t<=stream_width`（或未使用 stream）捕获。曾尝试捕获 16 列验证 Graph，
  夹具输出 SHA 不一致（Graph 固化了按捕获位置计算的 staging memcpy 尺寸），已撤回并加
  条件保护。

验证（8092，生产同参 d6/f0.9/l8 + 双语短表 + `--draft-series`；base=`158-g348794dc0`）：
- 4 组交替 A/B（count / prose2 / code）：
  - count 212.83 → **224.80 tok/s（+5.6%）**，4 轮均胜（+5.5/+4.8/+7.1/+4.0%）；
  - prose2 94.30 → **94.49（+0.2%）**；
  - code 102.21 → 101.48（−0.7%，4 轮方向混合，噪声范围内）；
  - 输出 SHA 全部一致（`82e6d06d` / `871227a5` / `2c39ad8b`）。
- 固定宽度 CSV 夹具（600 token）：base 159.52 / 165.06 → 新版 **165.17 / 172.39 tok/s
  （+3.5% / +4.4%）**；SHA `c7a933d5979097a5` 一致；layout/lookup 草稿 486 提/456 接
  （base 408/389），15 列/轮。
- 完整质量门逐题与基线一致：GSM8K **98/100**（misses #12/#16）、MMLU **86/100**
  （同样 14 错）、HumanEval **29/30**（仅 HE/129 截断失败）。

长上下文（生产同参）：
- TEXT 101,870：marker 正确，prefill 69.70s / 1461.6 tok/s，decode 49.7；
- MEDIA 102,775：marker + `Red` 正确，prefill 70.45s / 1449.1 tok/s，decode 71.2；
- TOOL 109,977：正确返回 `lookup_entry({"entry_number":2450})`，prefill 76.34s /
  1440.7 tok/s（总 77.86s），decode 36.7。

内存/启动：state 1033 MiB 不变，workspace 510 MiB（base 502，+8 MiB，来自 GDN/indexer/PLE
宽记录布局），expert cache 仅随工作区减少同量；stream pool 宽度保持 7，不再出现 102 MiB
state 膨胀。

提交 `ed7375de3`（`perf(qwen4): verify series drafts up to 16 columns`）。


干净重编版本 `0.12.0-rtx3090+ssd-fork-20261130-161-g3931783f8`（提交 `3931783f8`）。

上线验证（2026-12-30 23:59）：
- 8082/8081/8080 全部 HTTP **200**，8082/8081 `/health` 版本一致
  `0.12.0-rtx3090+ssd-fork-20261130-161-g3931783f8`；8092 无占用；
- 启动：DFlash2 6 drafts；state 1033 MiB、workspace 510 MiB、expert cache 4077 MiB、
  runtime 1.51 GiB、free 788.0 MiB；
- 生产媒体后缀：首轮 `Red`，第二轮 `Blue`（`cache_n=916`）；工作树干净。


## 阶段 58：Qwen4 hyper-connection 窄 token 精确自定义内核（2026-12-31，已上线）

背景：阶段 52 的 nsys 统计（5 个短请求 27.9s GPU 时间）中 hyper 相关路径约占 13%：
cuBLAS `ampere_s16816gemm_bf16_64x64_ldg8_stages_64x5_tn` 6.2% +
`cublasLt::splitKreduce` 0.5% + `cutlass_80_wmma_tensorop_s161616gemm_bf16_32x32_64x1` 4.9% +
`hc_mix` 0.7% + `hc_norm` 0.6% + `hc_low` 0.3%；阶段 52–57 优化 MoE 后其占比更高。

改动（`backends/ninfer/src/ops/hyper_connection/hyper_connection.cu`，仅
Hidden=2048 / Lowrank=256 / Streams=4 且 tokens 2..16）：
- 离线对拍确定 cuBLAS 12.4.5 在 RTX3060（sm86 / 28 SM）的具体算法：down
  (m=256,k=8192) 采用 26 路连续 split-K（每片 5 个 64-K block，末片 3 个），片内
  m16n8k16 顺序 K 累加，`splitKreduce` 按 slice 0..25 线性求和；up (m=8192,k=256)
  采用 WMMA m16n16k16 顺序 K 累加。
- 新增 `hc_down_partial_mma`（手动 mma.m16n8k16，16 行/warp × 26 片）写 partial；
  `hc_down_reduce_low` 按 0..25 顺序求和并融合 `hc_low` 的 `/4` 与 SiLU→BF16，写入
  16 列 padded low 缓冲（尾部清零）；`hc_up_mix_wmma` 每 block 4 warp 对应 4 stream，
  WMMA m16n16k16 顺序 K，共享 4 KiB 累加 tile 后直接融合 `hc_mix`（同一 `sigmoid_f`、
  FP32 求和顺序与 BF16 RN）写 mixed。
- 快速路径仅在设备为 sm86 / 28 SM 且 `cublasGetVersion == 120405`（当前生产加载的
  cublas64_12.dll）启用；其他设备、tokens=1（cuBLAS 会选另一内核）或 tokens>16
  （prefill）回退原 cuBLAS 路径，延迟舍入与数学逐位不变。
- `workspace_generic` 为 2..16 token 路径计入 partial（26×256×tokens FP32）与
  padded16 low；prefill tokens>16 的 workspace 不变，启动内存 state 1033 MiB、
  workspace 510 MiB 不增。

离线对拍（随机 BF16，独立等价程序）：up WMMA vs cuBLAS 在 n=2..16 全部 0 diff；
down 自定义 26×5-block 切片 vs cuBLAS 在 n=2..16 全部 0 diff（n=1 保留 fallback）。
微基准 n=7：cublas up+mix 25.3→fused 19.2us（−24%）；cublas down+low 约 33–35→
custom 约 27–30us。

4 组交替 A/B（干净 GPU，8092 生产同参 d6/f0.9/l8 + 双语短表 + `--draft-series`，
prev=阶段 57 源码构建）：
- count 228.21 → 228.04 tok/s（−0.07%；prev 227.38/228.38/228.16/228.93，
  hyper 226.00/227.58/229.76/228.81）；
- prose2 96.17 → **98.06 tok/s（+1.97%）**，4 轮全部提升
  （95.94/96.24/96.30/96.20 → 98.05/98.25/97.63/98.30）；
- code 102.92 → **103.48 tok/s（+0.54%）**，中位 102.85→104.71（+1.81%）
  （一轮 99.70 为异常低点）；
- 输出 SHA 全部一致（`82e6d06d` / `871227a5` / `2c39ad8b`）。

完整质量门逐题与基线一致：GSM8K **98/100**（misses #12/#16）、MMLU **86/100**
（同样 14 错）、HumanEval **29/30**（仅 HE/129 截断失败）。

长上下文（生产同参）：
- TEXT 101,870：marker 正确，prefill 66.04s / 1542.5 tok/s，decode 65.8；
- MEDIA 102,775：marker + `Red` 正确，prefill 66.62s / 1532.8 tok/s，decode 76.4；
- TOOL 109,977：正确返回 `lookup_entry({"entry_number":2450})`，prefill 72.99s /
  1506.7 tok/s（总 74.03s），decode 53.0。

提交 `9d6f15402`（`perf(qwen4): replace narrow hyper GEMMs with exact custom kernels`）。


干净重编版本 `0.12.0-rtx3090+ssd-fork-20261130-164-g02e9668af`（提交 `02e9668af`）。

上线验证（2026-12-31 12:15）：
- 8082/8081/8080 全部 HTTP **200**，8082/8081 `/health` 版本一致
  `0.12.0-rtx3090+ssd-fork-20261130-164-g02e9668af`；8092 无占用；
- 启动：DFlash2 6 drafts；state 1033 MiB、workspace 510 MiB、expert cache 4032 MiB、
  runtime 1.51 GiB、free 739.1 MiB；
- 生产媒体后缀：首轮 `Red`，第二轮 `Blue`（`cache_n=916`）；工作树干净。


## 阶段 59：dense 向量核行级 shared staging（2026-12-31，否决并回退）

动机：阶段 52 的 profile 中 `gguf::detail::vec::kernel`（dense 投影向量核）占 18.3%（5.1s）。
仿照阶段 52 有效的 MoE up staging，给 `vec::kernel` 增加 per-warp 行级 `uint4` 协作加载：
当 `row_bytes % 16 == 0`、weight 16B 对齐且静态表 + 每 block 4 warp × 2 行 staging ≤ 40 KiB 时，
warp 先把两行权重从 global 合并加载到动态 shared（再 `__syncwarp`），decode 改读 shared；
其余回退原直读路径。

2 轮交替 A/B（干净 GPU，8092 生产同参，prev=阶段 58 源码构建，SHA 三项全部一致）：
- count 236.25 → 234.92 tok/s（−0.56%，prev 236.35/236.15，dense 234.62/235.22）；
- prose2 101.00 → 97.56 tok/s（−3.4%，prev 101.02/100.97，dense 97.53/97.60）；
- code 104.94 → 104.78 tok/s（−0.15%，prev 107.62/102.27，dense 104.57/104.99）。

原因：dense 权重驻留设备显存，Q4_0/Q4_K/Q5_K/Q6_K 的 decoder 已经使用对齐 32 位字或
`uint4` 加载，global 访存已基本合并；per-row staging 只是把同一行多搬一遍 shared 并占用
动态 shared（每 block 最多 13.4 KiB），降低占用/增加指令，收益为负。阶段 52 的 staging
收益来自 MoE/专家 IQ 类型的 host-mapped 读取需要合并加载。结论：**否决并回退**
（`git checkout -- backends/ninfer/src/ops/linear/gguf/ggml_bridge_vec.cuh`）。
