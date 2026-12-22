# Qwen4-35B-A3B 生产部署 · B站发布包

## 标题（选一个）

1. 12GB 显卡跑 35B MoE：Qwen4-35B-A3B 从移植到生产，全程实录
2. 我把 35B 大模型塞进 12GB 显存：完整升级历程 + 与生产 Bonsai 全面对比
3. 单卡 3060 部署 Qwen4-35B-A3B：GSM8K 97%、能看图、比原生产快 40%

## 视频信息

- 文件：`qwen4-production.mp4`（1920×1080，30fps，H.264 + AAC，约 2 分 51 秒）
- 配音：Edge-TTS 中文云希（zh-CN-YunxiNeural，rate +8%）
- 字幕：已逐句烧录
- 封面：`cover.png`（1920×1200，16:10）与 `cover_1146x717.png`（B站标准尺寸）

## 下载

- 一键部署包（自动拉源码、编译、下载模型、转换、启动）：
  `https://raw.githubusercontent.com/tancau/ninfer-kvmem-ring/qwen4-moe-tier0/docs/release/qwen4-production/qwen4-oneclick-deploy-v17.zip`
- 完整代码：
  `https://github.com/tancau/ninfer-kvmem-ring/tree/qwen4-moe-tier0`
- 本视频与封面：
  `https://github.com/tancau/ninfer-kvmem-ring/tree/qwen4-moe-tier0/docs/release/qwen4-production`

## 一键部署包用法

**全自动**：解压后双击 `auto-setup.bat`。首次会自动：
1. 检测 Git / CMake / Ninja / VS Build Tools / CUDA / Python；
2. 克隆 NInfer 源码（分支 qwen4-moe-tier0）；
3. 没有依赖时用 vcpkg 安装 ffmpeg/curl/zlib 并编译 `ninfer-serve`；
4. 从 HuggingFace 下载模型（`-ModelRepo`），或使用 `-ModelDir` 本地目录；
5. 转换出 `full.ninfer` / `ngram.ninfer`，生成配置并启动。

约 40GB 下载、80GB 磁盘；`-DryRun` 只检测不执行，`-SkipBuild/-SkipModel/-SkipConvert/-SkipStart` 可分阶段跳过。

**已有模型和引擎**：编辑 `config.ps1` 后双击 `start-qwen4.bat`；`stop-qwen4.bat` 停止。
包内已内置有界 `--host-cache-mib 1536`（>100K 媒体前缀缓存约 0.8–1.1 GiB/镜像；无界则约 43 个不同 prompt 后 pinned OOM），默认开思考、vision、MTP。

## 章节（可贴到 B 站简介）

00:00 开场
00:17 第一阶段：模型转换与三份 artifact
00:34 第二阶段：首 token、MTP、Vision
00:55 第三阶段：性能调优 12 → 87 tok/s
01:12 长上下文：resident KV gather
01:30 标准基准：GSM8K / MMLU / HumanEval
01:48 延迟对比：16K / 32K / Vision
02:07 稳定性：host cache 崩溃与修复
02:21 生产链路与配置
02:38 结尾

## 简介

在 RTX 3060 12GB + 32GB 内存上，用 NInfer 引擎本地部署 Qwen4-35B-A3B（GSQ-RCO IQ3_XXS 3.25bpw），
并把它切换为生产服务。视频完整讲了这次升级的四个阶段和所有实测数据。

方案要点：
- host 专家驻留 + GPU 热缓存（6.6GB）+ 工作负载 profile
- int8 KV + resident KV gather（长上下文顺序聚块）
- MTP 2 drafts（97%+ 接受率）
- Vision（mmproj BF16）
- 服务链：WebUI 8080 → keepalive 8081 → 引擎 8082

标准基准（同机、同题、零样本、temperature 0）：
- GSM8K-200：Bonsai 91.5% → Qwen4 97.0%
- MMLU-200（16 学科）：65.5% → 86.5%
- HumanEval-30（官方单测 pass@1）：73.3% → 100%

延迟与吞吐：
- 16K needle：20.3s → 11.9s
- 32K needle：43.5s → 25.9s
- prefill：823 → 1371 tok/s（16K）、771 → 1245 tok/s（32K）
- 短对话：6.5s → 0.9s；Vision：8.8s → 1.7s

长上下文（Qwen4 单引擎）：2K 90.7、15K 87.3、32K 60.8、64K 47.4、256K 33.5 tok/s。

稳定性：pinned host 的 hybrid prefix cache 无上限，约 43 个不同 prompt 后引擎退出；
加有界 `--host-cache-mib`（原 512）后 60/60 连续压测通过；阶段 11 调至 1536 以缓存
>100K 媒体镜像，仍为有界预算。

说明：对比对象为本机原生产 Bonsai 2.5 27B（PQ2 三值）；所有数据为同机实测。
该权重开思考时答案在 reasoning_content、content 为空，客户端需读取 reasoning 字段。

## 标签

Qwen4, 大模型, 本地部署, 推理优化, NInfer, RTX3060, MoE, 量化, AI, 开源模型

## 发布提示

- 封面用 `cover.png`；标题建议带“12GB / 35B / 单卡”等关键词；
- 视频自带配音与字幕，无需再配；
- 如需背景音乐，建议音量压到 -25 dB 以下，避免盖过解说。













