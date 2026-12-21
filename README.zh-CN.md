[English](README.md) · **简体中文**

<a id="agent-deploy"></a>

**交给 Agent 部署** · 把下面这段发给能在主节点（Rank 0）执行命令、能通过 SSH 连接其余三台机器的 Agent。

```bash
# 请执行下面的命令，按返回的指南在四台机器上部署 sparking v0.2.1，验证 API 并报告访问入口，不要输出密钥。
curl -fsSL --retry 3 https://raw.githubusercontent.com/tu95/sparking/c353d5f112c0f9343c445007932a35f9a8cb15ab/DEPLOY_AGENT.md
```

<img src="assets/zh/banner.png" alt="sparking · 四台 DGX Spark 运行 DeepSeek V4.1 Flash" width="100%">

# sparking · 四台 DGX Spark，无需交换机

用 200G 环网直连四台机器，运行 **DeepSeek V4.1 Flash 1214**。

- **ConnectX-7 Hairpin** 让网卡直接转发跨两跳的数据，省去 CPU 中转。
- **DSpark 投机解码** 一次起草多个 token，主模型一轮并行验证。
- **混合调度** 把短输入并入解码批次，减少多轮对话停顿。

保留原生 FP8、MXFP4 和 BF16 权重，不额外量化或裁剪专家。

[部署步骤](DEPLOY_AGENT.md) · [使用指南](docs/GUIDE.md) · [下载 v0.2.1](https://github.com/tu95/sparking/releases/tag/v0.2.1) · [测速数据](assets/benchmarks.json)

## 与 DeepSeek 官方 API 的准确率对比

2026 年 12 月 21 日，sparking v0.2.1 高速版（开启 CED、宽批解码和 DSpark）与 [DeepSeek 官方 API](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)（`deepseek-flash`）使用相同的 694 道题，每题各答一次。双方温度均为 0，关闭思考模式。

| 测试 | sparking v0.2.1 高速版 | DeepSeek 官方 API |
| :--- | ---: | ---: |
| HumanEval | 157/164 (95.73%) | 156/164 (95.12%) |
| MATH-500 | 476/500 (95.20%) | 478/500 (95.60%) |
| 32K 和 128K 长文找句 | 30/30 | 30/30 |

数学题按同一规则复核等价答案，双方各加 3 题。长文找句的 30 条输出逐字一致，这项测试未覆盖跨段推理。

## 1. 并发解码

<img src="assets/zh/chart-decode-scaling.png" alt="代码、JSON、结构化输出和散文在 1、2、4、8、16 路并发下的总吞吐量" width="100%">

### 面板设置

- 在「API & 密钥」选择普通满速模式。进入「解码并发测速」，起始上下文选「空」，取消「测前清前缀缓存」。
- 每路生成 256 个 token，温度设为 0。
- 逐档测试，取首个全部完成且面板未标记外部流量的结果。解码速度扣除每路首个 token。

### 单路平均速度（tok/s）

| 场景 | 1 路 | 2 路 | 4 路 | 8 路 | 16 路 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 代码 | 200.6 | 123.4 | 85.6 | 58.0 | 32.5 |
| JSON | 167.2 | 111.8 | 99.0 | 75.9 | 58.3 |
| 结构化输出 | 206.2 | 160.5 | 134.4 | 111.3 | 80.6 |
| 散文 | 103.4 | 75.5 | 59.7 | 40.1 | 31.2 |

### 平均首字耗时（毫秒）

| 场景 | 1 路 | 2 路 | 4 路 | 8 路 | 16 路 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 代码 | 139.6 | 201.8 | 428.4 | 584.6 | 782.7 |
| JSON | 151.7 | 224.3 | 424.1 | 507.8 | 655.6 |
| 结构化输出 | 125.7 | 174.5 | 280.1 | 346.9 | 444.8 |
| 散文 | 140.2 | 205.3 | 320.9 | 400.8 | 519.3 |

### 平均活跃路数

| 场景 | 1 路 | 2 路 | 4 路 | 8 路 | 16 路 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 代码 | 1.0 | 1.9 | 3.8 | 7.5 | 14.2 |
| JSON | 1.0 | 1.9 | 3.9 | 7.7 | 15.5 |
| 结构化输出 | 1.0 | 1.9 | 4.0 | 7.9 | 15.7 |
| 散文 | 1.0 | 1.9 | 3.9 | 7.7 | 15.1 |

各路开始和结束的时间不同，平均活跃路数可能低于设定并发数。查看[实测数据](assets/benchmarks.json)和[历史峰值](CHANGES.md)。

## 2. 冷预填充

v0.2.1 存档实测中，面板 960K 档实际输入 **983,059 个 token**，首字耗时 **60.70 秒**。

<img src="assets/zh/chart-prefill-1m.png" alt="九档输入长度的预填充速度和首字耗时" width="100%">

| 面板档位 | 输入 token 数 | 首字耗时（秒） | tok/s |
| :--- | ---: | ---: | ---: |
| 4K | 4,108 | 0.321 | 12,796.5 |
| 8K | 8,204 | 0.530 | 15,484.4 |
| 16K | 16,396 | 1.012 | 16,194.9 |
| 32K | 32,780 | 1.938 | 16,914.2 |
| 64K | 65,548 | 3.811 | 17,198.5 |
| 128K | 131,083 | 7.603 | 17,241.7 |
| 256K | 262,162 | 15.35 | 17,078.9 |
| 512K | 524,304 | 31.52 | 16,634.0 |
| 960K | 983,059 | 60.70 | 16,195.4 |

每档从空缓存开始，吞吐量按未取整的首字耗时计算。测试会清除共享缓存，请在集群空闲时运行。

## 3. 多轮智能体

v0.2.1 四轮模拟测试中，16 路 `/v1/messages` 合计生成 **261.8 tok/s**，后续首字耗时中位数为 **675 毫秒**。

<img src="assets/zh/chart-claude-pd.png" alt="首轮与后续轮次首字耗时、生成吞吐量" width="100%">

Messages 调用 `/v1/messages`，Chat 调用 `/v1/chat/completions`。生成速度按四轮总输出量除以总耗时计算，包含模拟等待工具的时间。后续轮次指第 2 至 4 轮。

| 接口 | 策略 | 路数 | 总耗时（秒） | 生成 tok/s | 后续首字 P50 / P95（毫秒） |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Messages | auto | 1 | 6.126 | 117.4 | 210.1 / 307.1 |
| Messages | auto | 8 | 22.814 | 207.4 | 578.1 / 1,089.3 |
| Messages | auto | 16 | 38.939 | 261.8 | 675.0 / 1,584.0 |
| Chat | decode | 1 | 6.127 | 117.3 | 212.6 / 308.5 |
| Chat | decode | 8 | 23.352 | 201.3 | 583.9 / 1,323.4 |
| Chat | decode | 16 | 40.035 | 254.6 | 2,542.3 / 5,124.7 |
| Chat | prefill | 16 | 39.189 | 239.5 | 695.5 / 2,107.3 |

两次 16 路 Chat 分别生成了 10,192 和 9,387 个 token。比较调度策略时，要分开看延迟和生成速度。

## 4. 快速开始

1. 按[部署步骤](DEPLOY_AGENT.md)配置 16 路、每路 1M token。每台预留 128 GiB，四机共 512 GiB KV 缓存。
2. 打开 `http://<rank0-ip>:8000/`，查看监控或测速。右上角可切换语言。
3. 从 `/v1/models` 获取模型名，按[接入指南](docs/GUIDE.md#4-coding-agent--sdk-integration-guide)配置客户端。

Claude Code 使用 `/v1/messages`，Codex CLI 使用 `/v1/responses`，聊天客户端使用 `/v1/chat/completions`。

[复制 Agent 部署命令](#agent-deploy) · [完整部署指南](DEPLOY_AGENT.md)

## 5. 硬件与验证

200G 环网实测 **196.0 Gb/s**。单机内存带宽为 **255–270 GB/s**，相当于 271.5 GB/s 参考值的 93.9%–99.4%。

[复测步骤](docs/GUIDE.md#benchmark-records) · [图表数据](assets/numbers.json) · [版本记录](CHANGES.md)

| 项目 | 结果 |
| :--- | ---: |
| 目标模型 | OEA = 0 · RELAX = 0 |
| 四卡校验 | 11,304 次比对，0 次不一致 |
| qeval | 71/75 · 0 项通过状态变化 |
| 16 条不同输入，每路上限 512 token | 429.3 tok/s（3 次平均） |
| HumanEval (v0.2.0) | 156/164 · 95.12% · 230.1 tok/s |
| MATH-500 L5 (v0.2.0) | 112/134 · 83.58% · 318.9 tok/s |
| 单机 NVMe 读 / 写 | 14.84 / 13.08 GB/s |

以上为存档结果。面板可测吞吐量与延迟，准确率需要单独判题。

## 6. 许可与致谢

[MIT 许可](LICENSE) · [第三方声明](NOTICE) · 感谢以下项目与作者。

- **引擎** · [dsgx10 (Andy Shu)](https://github.com/blaesus/dsgx10) · [pico-dgx-ds4 (Patrick Moorhead)](https://github.com/Picom-code/pico-dgx-ds4)
- **通信与校验** · [Bonelli Systems](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark) · christopherowen/ring4
- **算子与缓存** · [manateelazycat](https://github.com/manateelazycat/DeepSeek-V4.1-Flash-1214-Thor-TP4) · [sudoingX](https://github.com/sudoingX/dgx-spark-deepseek-v41) · [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)
- **模型** · [deepseek-ai](https://github.com/deepseek-ai) · [Blackfrost Research](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8)
- **控制台** · [Basalt (Jesús Gulfo)](https://github.com/jesdga95/basalt) · [Geist](https://github.com/vercel/geist-font)
- **服务端** · [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) · [nlohmann/json](https://github.com/nlohmann/json) · Tokio · Axum · Serde
- **测试负载** · [MiaAI-Lab / sparkDash](https://github.com/MiaAI-Lab) · [badlogic/pi-mono](https://github.com/badlogic/pi-mono)
- **研究** · DFlash · DSpark · DDTree · Sarathi-Serve (Agrawal et al., OSDI 2024)
