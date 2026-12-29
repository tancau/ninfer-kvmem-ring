# Qwen4 NInfer 从 Basalt / Basalt-Ampere 借鉴开发计划

日期：2026-12-29
工作树：`I:\Bonsai-Project\infer-qwen4-moe`（分支 `qwen4-moe-tier0`，当前 HEAD `0e2a1106f`）
实验机：RTX 3060 12GB（sm_86）、32GB RAM、Windows；生产端口 8082/8081/8080，A/B 端口 8092。
参考实现：`jesdga95/basalt`（Blackwell 官方）与 `dunkman/Basalt-Ampere`（sm_86 社区分支）。
视频 `BV1tfUQzeEin` 只是第三方启动器宣传，不借鉴其打包/网关包装层，只借鉴引擎内技术。

## 0. 当前基线（2026-12-29，Heretic-v3 已上线）

- 生产 artifact：`C:\qwen4-artifacts\heretic-v3-dflash2-q4c4.ninfer`
  （artifact `75275e8a16f24b50a9dad8bfb6aea534`，DFlash2 q4c4 + Heretic-v3 GSQ-RCO IQ3_XXS）。
- 生产 profile：`C:\qwen4-artifacts\expert-profile-heretic-v3-dflash2-q4c4.bin`。
- 引擎二进制：`I:\Bonsai-Project\infer-qwen4-moe\backends\ninfer\build-qwen4\apps\ninfer-serve.exe`
  （`0.12.0-rtx3090+ssd-fork-20261130-140-g9e4a70cd4`）。
- 生产参数不变：DFlash2 6 drafts / floor 0.9 / lookup-ngram 8、`--kv-dtype nvfp4`、
  `--prefill-chunk 256`、`--expert-residency host`、`--expert-cache-mib auto`、
  `--expert-misses mapped`、vision max merged 4096、并发 1。
- 质量门新基线（Heretic-v3，旧版权重基线为 98/89/30）：
  - GSM8K **98/100**，misses #12/#16（旧 #12/#87）；
  - MMLU **86/100**，misses #7/#10/#24/#27/#34/#37/#40/#47/#51/#62/#63/#69/#89/#92；
  - HumanEval **29/30**，HumanEval/129 在 1024 token 处截断失败。
- 短上下文 A/B 基线（新模型 + 新 profile，4 组交替均值）：
  count **175.22**、prose2 **82.23**、code **86.21** tok/s；
  state 1033 MiB、workspace 438 MiB、expert cache 4149 MiB、runtime 1.44 GiB。
- 长上下文基线：TEXT 101,870 token prefill 72.48s / 1405.5 tok/s、decode 52.2 tok/s；
  MEDIA 102,775 token prefill 71.58s / 1435.7 tok/s、decode 58.0 tok/s。
- 近期真实生产流量（19:56 日志，108K 上下文、59–61 条消息、25 tools）：
  decode 52–77 tok/s，DFlash2 mixed 接受率仅 24%–39%，`tool calls recovered from unclosed thinking`
  多次出现。这是下面优先级排序的直接依据。

> 注意：生产 8082 引擎在 20:22 日志显示已停止（8080/8081 仍在）。每轮实验开始前确认
> 生产状态；实验结束必须恢复生产并验证 8082/8081/8080 全 200、媒体后缀 `Red`/`Blue`、8092 空闲。

## 1. 借鉴项总览

| 优先级 | 借鉴项 | Basalt 来源 | 预期收益 | 风险/工作量 | 结论门 |
|---|---|---|---|---|---|
| P0 | DFlash2/MTP 短草稿词表（24K ids + context rows） | `data/draft-vocab/qwen4-mtp.txt`、Basalt drafting 文档 | 草稿 head 从 248,320 词表缩到 24K+上下文行，降 proposal 开销；贪心输出不变 | 中；可按 melis 2.0 `muse_glimmer/draft_vocab.cpp` 移植 | A/B 解码提升且输出 SHA/质量门不回退 |
| P0 | DMTP + 更宽 DFlash2 spec 窗口（6→8/10） | Basalt `--drafter dmtp`、`--spec 8`；3060 社区 spec=10 最优 | 提高每轮接受长度/减少轮数，目标 +5%–8% | 中高；我们当前上限 7 drafts/单 8 位置块 | 实测 A/B、长上下文、质量门；不过则只保留 DMTP 或否决 |
| P1 | IQ4_NL ngram 表 + RAM/行缓存 | Basalt Qwen4 `--ple-io ram/direct`、`--ple-row-cache`、IQ4_NL 10.7GiB 表 | 表 20.3GiB→10.7GiB，可试整表/热行驻留，减少 PLE 读盘 | 低中；我们阶段22 已做 span 预取，收益需实测 | 101K 文本/媒体 prefill 或短解码提升；质量门通过 |
| P1 | 卡片专用 expert profile + 会话内自适应换入 | Basalt `qwen4exp-40x256.prof`、`adapt-swaps` | 用真实 108K 工具流量重建 profile，改善低接受/长上下文速度 | 低；参数/已有 `--expert-cache-adaptive` 可先扫 | A/B 提升且不改质量；否则保持参数 |
| P2 | int8 dense / int8 output head 精度配方 | Basalt Qwen4 `dense_i8`、`head_i8`、Q8_0 prompt 路径 | 输出头/稠密 prefill 可能更快，省权重带宽 | 高；需改 converter + kernel + 质量门 | 先 profile 确认占比，收益不明确则不做 |
| P2 | Qwen4 原生 encoder/tool parser | Basalt `encoding_qwen4.py`、控制 token 解析 | 减少工具调用/思考闭合错误（不是速度） | 中；改前端行为，需独立验证 | 单独特性开关；质量门与工具调用回归 |

## 2. 阶段 51A：DFlash2 短草稿词表（P0，先做）

### 目标
DFlash2 proposal 不再对完整 248,320 词表投影/取 selector 行，而只对 Basalt 的 24,000
token 基础表 + 当前对话上下文 token 行（上限 1024）评分；目标模型 verify 路径完全不变，
贪心答案逐 token 一致。

### 参考与实现
- 借鉴 Basalt-Ampere `data/draft-vocab/qwen4-mtp.txt`（24,000 ids，格式为文本 id 列表，转换时
  校验为严格升序、无重复；记录来源与 sha256）。
- 参考 melis 2.0 的 `models/muse_glimmer/draft_vocab.cpp` + `models/dflash2/drafter.h` 实现：
  短表 head 行、selector predecessor/successor codebook 行子集、token→短表行映射、
  上下文行环（Basalt 说 block drafter 用 1,024 个 context rows）。
- 本分支改动点：
  - `src/models/qwen4_exp/executor.cpp`：`dflash2_head`（当前 `project(dflash2_head, hidden, logits)`
    是完整 Q6_K `248320×2048` 输出头）、`DFlash2Drafter` 构造/workspace/proposal；
  - `src/ops/candidate_selector/bf16/*`：selector codebook 短表行读取；
  - `src/runtime/engine/qwen4_exp_core.cpp` / `serve_options`：新增 opt-in `--draft-vocab PATH`
    （默认关，便于回退；支持 `none` 关闭）；
  - 不改变默认全词表路径，先保证可 A/B 回退。

### 实验与验收
1. 先 profile 当前 DFlash2 proposal 的耗时/占比（临时 `Q4_DFLASH_PROFILE` 或已有日志口径），
   确认收益空间。
2. 单测：短表映射、上下文行 miss 时从 1024 环回退、selector 行索引、CUDA graph 捕获。
3. 8092 A/B（同二进制带/不带 `--draft-vocab`，4 组交替，count/prose2/code）：
   - 输出 SHA 必须与基线相同（贪心不变）；
   - 目标 decode 提升 ≥5%；显存增量 ≤120 MiB（尽量从原头/workspace 借出）。
4. 101K 文本/媒体 + 108K 工具/长码风格请求：marker/答案正确，decode 不回退。
5. 完整质量门：新基线 GSM8K 98/100、MMLU 86/100、HumanEval 29/30 逐题不回退。
6. 通过后提交代码 + 文档、干净重编（删 build id stamp）、恢复生产验证、推送 `origin/qwen4-moe-tier0`。

### 否决条件
输出 SHA 改变或质量门掉分、proposal 降幅 <2%、显存超预算、CUDA graph/长上下文不稳定。

## 3. 阶段 51B：DMTP 与更宽 DFlash2 spec（P0/P1）

### 调研（先读 Basalt-Ampere 源码，不先改代码）
- 查清 `--drafter dmtp`（MTP 首 token + DFlash2 后续块）与 `--spec` 8/10/12 在 Basalt 中
  如何越过 RadixArk DFlash2 单块 8 位置限制（多块链式提案还是更宽 verify？）。
- 对照我们 `qwen4_exp_core.cpp:189-199` 的 DFlash2 `draft_tokens<=7` 限制、`DFlash2Drafter::workspace_bytes`、
  verify宽度/`max_logit_rows`/CUDA graph 数、`speculative_round` 约束。

### 分步
1. **51B-1**：若只需放开/扩展 verify 宽度，先做单块更宽/多块 DFlash2，opt-in 参数，扫
   spec 6/8/9/10/12（3060 社区参考：6/8/9/10/12 = 121.3/125.6/127.0/131.0/127.9 tok/s）。
2. **51B-2**：若更宽不可行，评估 DMTP（先 MTP 首 token 再 DFlash2 块）收益与改造量；
   需要同时加载 MTP 块与 DFlash2 的状态/权重内存预算。
3. A/B：短上下文 4 组交替 + 101K 长上下文 + 108K 工具请求；记录每轮接受 token 数、
   ms/round、峰值显存/workspace；质量门逐题不回退；输出若因 verify 数值宽度变化需
   单独记录并确认质量门。
4. 预期目标：综合 decode +5%–8%；若换来的显存挤占导致 expert cache 明显下降或长上下文
   回退则否决/仅留短上下文档位不启用。

## 4. 阶段 51C：ngram 表 IQ4_NL + RAM/行缓存（P1）

### 步骤
1. 先做零成本测试：在当前 Q8_0 `ngram.ninfer` 上试 `--ngram-residency ram-hot --ngram-ram-mib 2048/4096`
   与 `--ngram-io buffered/direct/mmap`，对比 101K 文本/媒体 prefill、短上下文解码和 PLE 读写耗时。
2. 若 Q8_0 路径有潜力，下载/校验上游 `Qwen4-35B-A3B-ngram-IQ4_NL.gguf`（11.52GB）并转成
   `ngram-iq4nl.ninfer`；用 `qwen3_8_flash_next_gguf` 重转 Heretic-v3 基础 artifact
   （`--source ngram=IQ4_NL`，text/vision/mtp），保留 Q8_0 旧 artifact；再附加 DFlash2 q4c4
   得到测试 artifact（新 artifact id，新 profile）。
3. 测试 `--ngram-residency ram`（需验证 32GB 内存：引擎 host 专家约 12.5GiB 常驻，整表 10.7GiB
   可能偏紧，必须实测 RSS/无 OOM）与 `ram-hot` 2–4GiB、row-cache；对比阶段22 的 span 预取。
4. A/B 口径：短上下文 4 组 + 101K 文本/媒体 + 质量门（IQ4_NL 表质量略低，记录 PPL 级差异；
   若新基线掉分则只保留 Q8_0，或记录为用户可接受取舍）。

## 5. 阶段 51D：真实流量 expert profile / 自适应缓存（P1，低工程量）

1. 用 Heretic-v3 的真实生产日志（108K 工具调用等）与短上下文/质量集重建 expert profile：
   停生产后用 8092 生产同参 + `--expert-profile-out` 跑流量级混合 prompt，避免只用质量门 prompt
   生成 profile；对比旧 `expert-profile-heretic-v3-dflash2-q4c4.bin`。
2. 扫 `--expert-cache-adaptive`（若当前 Qwen4 分支已实现）与 Basalt `adapt-swaps` 等价阈值；
   若缺少会话内热点换入机制，评估是否值得移植（记录 float 路由计数/换出策略）。
3. A/B：短上下文 count/prose2/code + 108K 工具/长文；**不改变质量**（权重/输出不变），
   只接受 decode ≥+2% 且无长上下文回退；参数改动写进生产启动脚本，代码改动需提交+质量门。

## 6. 阶段 51E：int8 dense / int8 output head（P2，先量化再决定）

1. Profile 分解当前 decode/prefill 中输出头（Q6_K 248320×2048）与稠密投影的耗时；若输出头
   占比 <5%，不投入。
2. 若值得：对照 Basalt `head_i8`（每行 FP32 scale 的 int8）与 `dense_i8`，在 converter 中增加
   int8 行格式，在 NInfer Qwen4 核中复用现有 int8/Q8 tensor-core 路径（sm_86 支持 int8 MMA）。
3. 质量门（量化漂移）+ A/B + 显存；不达标或收益 <2% 否决。
4. NVFP4 专家重打包（Basalt 34.4GB pack）因 32GB RAM 与转换工程量暂不列入本计划。

## 7. 阶段 51F：Qwen4 原生 encoder / tool parser（P2，稳定性）

1. 对照 Basalt `encoding_qwen4.py` / `serve/models/qwen4_encoding.py`：按 Qwen4 原生格式渲染
   工具 schema、tool role、`reasoning_effort`（high/low/off）；回复按控制 token id 解析
   `</think>`、`<tool_call>`、`</tool_call>`，而不是纯文本 fallback。
2. 目标：修复生产日志里的 `tool calls recovered from unclosed thinking`，保持/提升
   HumanEval、GSM8K、MMLU 不回退；作为独立 opt-in 开关，先跑工具调用回归 + 质量门。

## 8. 明确不偷 / 已否决

- 视频里的第三方启动器、百度网盘整合包、局域网网关/远程遥控 UI：纯包装，不引入。
- gdn-state-fp16（阶段50 质量门 97/85/29 否决）、自动 prefill chunk（阶段49 否决）、
  chunk 512（decode 回退否决）。
- `--relaxed-drafting` 等改变输出的捷径：必须保持贪心/SHA/质量门，不采用。
- KV 格式（已 nvfp4 + kv-resident）、vision buffer lending（阶段48 已有等价）、
  `--route-tail-skip`（已有 `--expert-tail-skip`，改输出风险高）、多卡 peer/split（单卡）。
- 通用 kernel 级重写、整模型 NVFP4 重打包：收益/风险不匹配本机 12GB + 32GB 条件。

## 9. 每阶段固定工作流

1. 在 `I:\Bonsai-Project\infer-qwen4-moe` 开发，**不碰** `I:\Bonsai-Project\infer-dspine-kvmem`。
2. 8092 做 A/B；生产只在阶段收口时手动启停，结束必须恢复生产（8082/8081/8080 全 200、
   8082/8081 `/health` 版本一致、媒体后缀 `Red`/`Blue`、8092 空闲）。
3. 每个候选先 profile 再改代码；A/B 用交替轮次（至少 4 组短上下文）+ 101K 文本/媒体 +
   真实 108K 工具流量；同时记录 state/workspace/expert cache/runtime/free。
4. 任何合入改动必须通过完整质量门（新基线逐题不回退）或给出明确用户接受的取舍；
   通过后提交代码、干净重编（删 `generated/ninfer_build_id.h` 与 build id stamp）、恢复生产、
   文档追加 `QWEN4-MOE-PORT-PLAN.md`，提交并推送 `origin/qwen4-moe-tier0`；工作树保持干净。
5. 每个阶段若 A/B 不达标即记录否决并回退，不留下脏工作树。

## 10. 建议执行顺序

1. **51A DFlash2 24K draft vocabulary**（最大收益、最贴合真实流量低接受率/完整 head 开销）
2. **51B DMTP / 宽 spec 调研与移植**
3. **51C ngram ram-hot 零成本测试 → IQ4_NL 表**
4. **51D 真实流量 profile / 自适应缓存**
5. **51E int8 输出头（仅 profile 证明值得）**
6. **51F 原生 encoder/tool parser（稳定性）**
