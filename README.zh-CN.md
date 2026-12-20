[English](README.md) · **简体中文**

<img src="assets/zh/banner.png" alt="sparking · 四台 DGX Spark 运行 DeepSeek V4.1 Flash" width="100%">

# sparking

四台 DGX Spark 通过 200G 环网直连，无需交换机，即可运行 **DeepSeek V4.1 Flash 1214**。

- 保留原生 FP8、MXFP4 和 BF16 权重，不额外量化或裁剪专家。
- 支持 16 路并发，每路最长 1M token，四机共用 512 GiB NVMe 缓存。
- 一个端口接入 Claude Code、Codex CLI、OpenAI 客户端和测速面板。

[部署步骤](DEPLOY_AGENT.md) · [使用指南](docs/GUIDE.md) · [下载 v0.2.1](https://github.com/tu95/sparking/releases/tag/v0.2.1) · [测速数据](assets/benchmarks.json)

## 1. 并发解码

**2026 年 12 月 20 日**，v0.2.1 面板实测 16 路 Python 代码生成合计 **461.5 tok/s**。连续计数的输出高度重复，单独列出。

<img src="assets/zh/chart-decode-peak.png" alt="五种负载的总吞吐量和平均活跃路数" width="100%">

<img src="assets/zh/chart-decode-scaling.png" alt="1 至 16 路解码速度变化" width="100%">

<details>
<summary>展开 25 组实测数据与面板设置</summary>

在「API & 密钥」确认普通满速模式。进入「解码并发测速」，起始上下文选「空」，取消「测前清前缀缓存」。每次只测一个并发档位。

- 代码、结构化输出（连续计数）、JSON、散文均设为 256 token，温度 0，关闭思考。
- 思考模式选择散文（哈希表讲解），设为 400 token，温度 1，思考强度选高。

每档取首个全部完成且面板未标记外部流量的结果。解码速度扣除每路首个 token，TTFT 为各路平均首字耗时。

**Python 代码**

| 并发 | 总计 tok/s | 单路 tok/s | 平均活跃 | 首字 (ms) |
| :--- | ---: | ---: | ---: | ---: |
| 1 | 200.6 | 200.6 | 1.0 | 139.6 |
| 2 | 229.2 | 123.4 | 1.9 | 201.8 |
| 4 | 324.9 | 85.6 | 3.8 | 428.4 |
| 8 | 437.2 | 58.0 | 7.5 | 584.6 |
| 16 | 461.5 | 32.5 | 14.2 | 782.7 |

**连续计数**

| 并发 | 总计 tok/s | 单路 tok/s | 平均活跃 | 首字 (ms) |
| :--- | ---: | ---: | ---: | ---: |
| 1 | 206.2 | 206.2 | 1.0 | 125.7 |
| 2 | 307.7 | 160.5 | 1.9 | 174.5 |
| 4 | 532.8 | 134.4 | 4.0 | 280.1 |
| 8 | 882.6 | 111.3 | 7.9 | 346.9 |
| 16 | 1,263.8 | 80.6 | 15.7 | 444.8 |

**JSON 生成**

| 并发 | 总计 tok/s | 单路 tok/s | 平均活跃 | 首字 (ms) |
| :--- | ---: | ---: | ---: | ---: |
| 1 | 167.2 | 167.2 | 1.0 | 151.7 |
| 2 | 212.9 | 111.8 | 1.9 | 224.3 |
| 4 | 384.5 | 99.0 | 3.9 | 424.1 |
| 8 | 583.9 | 75.9 | 7.7 | 507.8 |
| 16 | 901.6 | 58.3 | 15.5 | 655.6 |

**散文**

| 并发 | 总计 tok/s | 单路 tok/s | 平均活跃 | 首字 (ms) |
| :--- | ---: | ---: | ---: | ---: |
| 1 | 103.4 | 103.4 | 1.0 | 140.2 |
| 2 | 146.4 | 75.5 | 1.9 | 205.3 |
| 4 | 231.6 | 59.7 | 3.9 | 320.9 |
| 8 | 309.5 | 40.1 | 7.7 | 400.8 |
| 16 | 472.6 | 31.2 | 15.1 | 519.3 |

**思考模式**

| 并发 | 总计 tok/s | 单路 tok/s | 平均活跃 | 首字 (ms) |
| :--- | ---: | ---: | ---: | ---: |
| 1 | 90.4 | 90.4 | 1.0 | 121.9 |
| 2 | 121.1 | 62.6 | 1.9 | 179.1 |
| 4 | 166.9 | 42.9 | 3.9 | 286.6 |
| 8 | 226.9 | 30.4 | 7.5 | 515.9 |
| 16 | 255.5 | 17.6 | 14.6 | 950.5 |

旧版 v0.2.0 的 16 路代码峰值为 597.0 tok/s，连续计数峰值为 1,304.2 tok/s，详见[历史记录](CHANGES.md)。

</details>

## 2. 冷预填充

v0.2.1 存档实测中，面板 960K 档实际输入 **983,059 个 token**，首字耗时 **60.70 秒**。

<img src="assets/zh/chart-prefill-1m.png" alt="九档输入长度的预填充速度和首字耗时" width="100%">

<details>
<summary>展开输入量、首字耗时和吞吐量</summary>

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

</details>

## 3. 多轮智能体

v0.2.1 归档测试模拟每个智能体连续对话四轮。16 路 `/v1/messages` 合计生成 **261.8 tok/s**，后续轮次首字耗时中位数为 **675 毫秒**。

<img src="assets/zh/chart-claude-pd.png" alt="首轮与后续轮次首字耗时、生成吞吐量" width="100%">

<details>
<summary>展开两种 API 与调度策略的实测结果</summary>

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

</details>

## 4. 快速开始

1. 按[部署步骤](DEPLOY_AGENT.md)配置四台主机，每台为 KV 缓存预留 128 GiB。
2. 打开 `http://<rank0-ip>:8000/`，右上角切换中文，查看监控或测速。
3. 从 `/v1/models` 获取模型名，按[接入指南](docs/GUIDE.md#4-coding-agent--sdk-integration-guide)配置客户端。

Claude Code 使用 `/v1/messages`，Codex CLI 使用 `/v1/responses`，聊天客户端使用 `/v1/chat/completions`。

<details>
<summary>复制给智能体的部署指令</summary>

```text
请按 https://raw.githubusercontent.com/tu95/sparking/main/DEPLOY_AGENT.md
在四台 DGX Spark 上部署 sparking v0.2.1。
先核对发行包校验值和 200G 环网。
配置 16 × 1M 槽位，每台预留 128 GiB NVMe 缓存。
测试 API 并报告健康状态和访问入口，不要输出密钥。
```

</details>

## 5. 硬件与验证

200G 环网实测 **196.0 Gb/s**。单机内存带宽为 **255–270 GB/s**，相当于 271.5 GB/s 参考值的 93.9%–99.4%。

[复测步骤](docs/GUIDE.md#benchmark-records) · [图表数据](assets/numbers.json) · [版本记录](CHANGES.md)

<details>
<summary>展开质量验证和专项测试</summary>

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

</details>

## 6. 许可与致谢

[MIT 许可](LICENSE) · [第三方声明](NOTICE) · 感谢以下项目与作者。

<details>
<summary>项目、作者与研究工作</summary>

- **引擎** · [dsgx10 (Andy Shu)](https://github.com/blaesus/dsgx10) · [pico-dgx-ds4 (Patrick Moorhead)](https://github.com/Picom-code/pico-dgx-ds4)
- **通信与校验** · [Bonelli Systems](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark) · christopherowen/ring4
- **算子与缓存** · [manateelazycat](https://github.com/manateelazycat/DeepSeek-V4.1-Flash-1214-Thor-TP4) · [sudoingX](https://github.com/sudoingX/dgx-spark-deepseek-v41) · [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)
- **模型** · [deepseek-ai](https://github.com/deepseek-ai) · [Blackfrost Research](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8)
- **控制台** · [Basalt (Jesús Gulfo)](https://github.com/jesdga95/basalt) · [Geist](https://github.com/vercel/geist-font)
- **服务端** · [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) · [nlohmann/json](https://github.com/nlohmann/json) · Tokio · Axum · Serde
- **测试负载** · [MiaAI-Lab / sparkDash](https://github.com/MiaAI-Lab) · [badlogic/pi-mono](https://github.com/badlogic/pi-mono)
- **研究** · DFlash · DSpark · DDTree · Sarathi-Serve (Agrawal et al., OSDI 2024)

</details>
