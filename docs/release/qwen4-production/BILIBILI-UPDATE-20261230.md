# B站文案：Qwen4 生产更新实录（第三期）

## 标题（选一即可）

1. 从 93 到 189 tok/s！Qwen4 35B 在 RTX 3060 上又进化了 | 生产更新实录
2. 半个月从 93 到 189 tok/s：Qwen4 单卡 12GB 更新实录
3. DFlash2、显存借用、去限制模型：Qwen4 生产更新全记录

推荐第 1 个：数字反差明显，也能承接上一期的 93.5 tok/s。

## 基本信息

- 文件：`qwen4-update-20261230.mp4`（1920×1080，30fps，H.264 + AAC，约 5 分 27 秒）
- 配音：Edge-TTS 中文云希（zh-CN-YunxiNeural，rate +8%）
- 字幕：已逐句烧录
- 封面：`cover-update-20261230.png`（1920×1080）与 `cover-update-20261230-1146x717.png`
- 生成脚本：`render_video4.py` / `voiceover4.py`（保留在 `qwen4-link` 临时目录）

## 章节

00:00 开场：从上一期的 93.5 出发
00:26 可靠性：思考预算、KV 路线、磁盘水合
01:04 长上下文预填：81 秒 → 68 秒
01:47 第四轮：生产切到 DFlash2
02:21 显存与内核：专家缓存借显存、MoE verify
03:05 质量优先：被否决的三类实验
03:33 模型切换：Heretic-v3 去限制版
04:06 向 Basalt 借技术：DFlash2 短草稿词表
04:46 成绩单：189.5 tok/s 与当前生产

## 简介

接上一期（BV1PGyTzWEk5），继续记录 RTX 3060 12GB 上 Qwen4-35B-A3B NInfer 引擎的半个月更新。
所有数字都是同机实测；每个合入项都过交替 A/B、长上下文和完整质量门，不过就回退。

- 稳定与缓存
  - 思考预算修复停服，生产 8192 + reasoning-loop conclude；
  - KV 路线 int8 → rk8v4 → rk4v4 → NVFP4（旧版权重质量门 98 / 89 / 30）；
  - 磁盘会话水合：重启后 16K 长提示首 token 12.25s → 2.29s；
  - prefill chunk 128 因 16K 预填充 −18.7% 被否决，保留 256。
- 长上下文预填（102,769-token 媒体 prompt）
  - >100K 媒体前缀缓存改为只保留 anchor 镜像：次轮首 token 82.9s → 0.33s；
  - n-gram 批内去重 + 整 span 预取：PLE 等待 5.86s → 0；一次请求镜像 6 张 → 1 张；
  - hyper-connection 批量化、持久缓存 BF16 权重、4096 span、QSA 共享 tile / 16-query indexer；
  - 102K 媒体预填充从 81.8s 压到 68.2s（1491 tok/s 级别）。
- DFlash2
  - 生产从 MTP 切到 DFlash2：5 层 q4c4 草稿头，6 drafts / floor 0.9 / lookup-ngram 8；
  - 101K 文本稳态 decode +18~25%（48.6–51.2 → 60.6 tok/s），>64K 仍可出草稿；
  - 短上下文对比 MTP：count +6.7%、prose +6.5%；质量门逐题一致。
- 显存与 MoE 内核
  - 三级专家缓存档位：10.9K +7.9%，25.5K +10.8%；
  - MoE verify：跳过 padding 列、下行核半 warp 打包、T=1 分派、shared expert side stream、up 核共享内存加载；
  - 把 decode 期间闲置的 span 缓冲、logits 尾部、workspace 尾部、vision 缓冲借给专家缓存：
    workspace 1025 → 438 MiB，expert cache 3698 → 4240 MiB；短上下文 count 123 → 155+。
- 被否决的实验（质量优先）
  - 自动 prefill chunk：101K +6%，但短上下文 code −2.2%，不合入；
  - gdn-state-fp16：有小收益但质量门 97 / 85 / 29 全失败，回退；
  - MTP 层独立 KV 精度、更多参数/内核扫参：噪声或负收益，停在实验分支。
- Heretic-v3 去限制模型
  - 只改 44 个投影张量，0/40 路由专家改动，复用 DFlash2 / Vision / ngram / profile；
  - 质量门 98 / 89 / 30 → 98 / 86 / 29（MMLU −3，HumanEval −1），如实记录；
  - 新权重短上下文计数约 175 tok/s。
- 阶段 51A：DFlash2 短草稿词表
  - 248,320 行完整词表 → 38,386 listed + 1,024 上下文环 = 39,424 行，紧凑头 63.2 MiB；
  - Basalt 原版 24K 只按英文/编码流量筛选，中文 −8~9%；保留原表并增补中文标点/常用汉字词后中文回到基线以上；
  - count 179.3 → 189.5（+5.7%）、prose2 84.9 → 92.8（+9.3%）、code 94.8 → 95.5（+0.7%），质量门 98 / 86 / 29 逐题一致。
- 当前成绩单
  - 短上下文：count 189.5 / prose2 92.8 / code 95.5 tok/s；
  - 101K 文本 prefill 1491 tok/s、decode 51.9；102K 媒体 prefill 1470 tok/s、decode 60.8；
  - 109K 工具请求：正确调用 1 个 `lookup_entry(2450)`；
  - 质量门：GSM8K 98/100、MMLU 86/100、HumanEval 29/30；
  - 8082 / 8081 / 8080 三端口全 200，媒体后缀 Red/Blue 两轮验证通过，工作树干净。

上一期：https://www.bilibili.com/video/BV1PGyTzWEk5/

## 链接

- 代码：https://github.com/tancau/ninfer-kvmem-ring/tree/qwen4-moe-tier0
- 文档 / 发布包：https://github.com/tancau/ninfer-kvmem-ring/tree/qwen4-moe-tier0/docs/release/qwen4-production
- 本视频源文件：https://raw.githubusercontent.com/tancau/ninfer-kvmem-ring/qwen4-moe-tier0/docs/release/qwen4-production/qwen4-update-20261230.mp4
- 封面：https://raw.githubusercontent.com/tancau/ninfer-kvmem-ring/qwen4-moe-tier0/docs/release/qwen4-production/cover-update-20261230.png

## 标签

人工智能, 大模型, 推理加速, MoE, 本地部署, RTX 3060, Qwen, 开源, NInfer, 量化

## 说明

- 全部数字为单机 RTX 3060 12GB 同机实测；prose / 部分 decode 单轮波动约 3–8%，以交替 A/B 的趋势为准。
- 上一期生产计数最高 93.5 tok/s，当前 189.5 tok/s。
- 上一期权重质量基线为 GSM8K 98 / MMLU 89 / HumanEval 30；Heretic-v3 新权重基线为 98 / 86 / 29。
