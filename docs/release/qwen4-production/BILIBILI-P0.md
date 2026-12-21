# B站文案：Qwen4 生产深挖（第二期）

## 标题（备选，选一即可）

1. 纠正！我上一轮的优化清单里全是空开关 | Qwen4 生产深挖
2. RTX 3060 跑 35B：自动缓存让专家缓存涨了 28%
3. 复制编辑负载快了 24%：lookup-ngram 实测

推荐第 1 个：有冲突感，也诚实。

## 简介

上一期把 Qwen4-35B-A3B 在 RTX 3060 12GB 上跑成了生产。这一期回头深挖：

- 纠正：上一轮推荐的 fast-prefill、prefill-cublas、gdn-state-fp16 等开关，
  在 Qwen4 专用执行路径上根本没有生效点（LoadOptions 只有 8 个字段）。
  先找到代码里的消费点，再谈优化——这是这期最重要的一条教训。
- 可靠性 P0：专家画像改为原子写；启动脚本记录真实 PID、整链就绪才报成功、
  失败自动回滚；停机脚本只杀经身份校验的进程。
- 实测三项（维护窗口 A/B，单卡停机测）：
  - expert-cache 改 auto：2955 → 3793 MiB（+28%），三项 decode 全升；
  - lookup-ngram 8：复制编辑类负载 83.9 → 97.6 tok/s（精确验证，零质量风险）；
  - draft-min-p 0.5：散文无效草稿 −11%。
  - device-profile 校准在噪声范围内，不采用。
- 组合上线复测（生产链路）：计数最高 93.5、散文 56.7 tok/s，
  16K prefill 1355 tok/s，复制编辑 104.1 tok/s；Vision 与 16K needle 正常。

下一期：prefill chunk、思考预算、进程脱离 OpenCode 的 Job。

## 链接

- 代码：https://github.com/tancau/ninfer-kvmem-ring/tree/qwen4-moe-tier0
- 一键部署包 v16：https://raw.githubusercontent.com/tancau/ninfer-kvmem-ring/qwen4-moe-tier0/docs/release/qwen4-production/qwen4-oneclick-deploy-v16.zip
- 本视频源文件：https://raw.githubusercontent.com/tancau/ninfer-kvmem-ring/qwen4-moe-tier0/docs/release/qwen4-production/qwen4-p0-optimization.mp4

## 标签

人工智能，大模型，推理加速，MoE，本地部署，RTX 3060，开源，Qwen

## 说明

全部数字为单机 RTX 3060 12GB 同机实测；计数单轮波动约 83–94 tok/s，
文中取两轮复测的趋势与最高值。





