[English](README.md) · **简体中文**

<a id="agent-deploy"></a>

**交给 Agent 部署** · 把下面这段发给能在主节点（Rank 0）执行命令、能通过 SSH 连接其余三台机器的 Agent。

```bash
# 请执行下面的命令，按返回的指南在四台机器上部署 sparking v0.2.1，验证 API 并报告访问入口，不要输出密钥。
curl -fsSL --retry 3 https://raw.githubusercontent.com/tu95/sparking/c353d5f112c0f9343c445007932a35f9a8cb15ab/DEPLOY_AGENT.md
```

[![四台 DGX Spark 直连实机与 v0.2.1 实测数据，含不同并发数的解码吞吐量和长文首字延迟](assets/zh/sparking-v0.2.1.jpg)](assets/zh/sparking-v0.2.1.jpg)

# sparking · 四台 DGX Spark，无需交换机

四台机器通过 200G 环网直连，运行 **DeepSeek V4.1 Flash 1214**。保留原生 FP8、MXFP4 和 BF16 权重，不额外量化权重或裁剪专家。ConnectX-7 网卡负责跨节点转发，200G 环网实测达到 **196.0 Gb/s**。

[下载 v0.2.1](https://github.com/tu95/sparking/releases/tag/v0.2.1) · [部署步骤](DEPLOY_AGENT.md) · [使用指南](docs/GUIDE.md) · [版本记录](CHANGES.md)

## 四机实测

**代码生成** · Python 单路为 **200.6 tok/s**，16 路合计 **461.5 tok/s**。图中 **1,263.8 tok/s** 是 16 路同时执行计数任务的总吞吐量。

**长文首字延迟** · 从空缓存开始，128K 输入等待 **7.60 秒**，960K 输入（983,059 个 token）等待 **60.70 秒**。

**多轮对话** · 16 路并发调用 `/v1/messages`，四轮模拟合计 **261.8 tok/s**，含工具等待时间。第 2 至 4 轮的首字延迟中位数为 **675 毫秒**。

[复测方法](docs/GUIDE.md#benchmark-records) · [并发与多轮数据](assets/benchmarks.json) · [预填充数据](assets/numbers.json)

## 与 DeepSeek 官方 API 的准确率对比

2026 年 12 月 21 日，sparking v0.2.1 高速版（开启 CED、宽批解码和 DSpark）与 [DeepSeek 官方 API](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)（`deepseek-flash`）使用相同的 694 道题，每题各答一次。双方温度均为 0，关闭思考模式。

| 测试 | sparking v0.2.1 高速版 | DeepSeek 官方 API |
| :--- | ---: | ---: |
| HumanEval | 157/164 (95.73%) | 156/164 (95.12%) |
| MATH-500 | 476/500 (95.20%) | 478/500 (95.60%) |
| 32K 和 128K 长文找句 | 30/30 | 30/30 |

数学题按同一规则复核等价答案，双方各加 3 题。长文找句的 30 条输出逐字一致，这项测试未覆盖跨段推理。

## 快速开始

默认支持 16 路并发，每路上下文上限为 1M token。每台机器为 KV 缓存预留 128 GiB NVMe 空间，四台合计 512 GiB。

按[顶部命令](#agent-deploy)部署后，打开 `http://<rank0-ip>:8000/` 查看监控和测速。从 `/v1/models` 获取模型名，再按[接入指南](docs/GUIDE.md#4-coding-agent--sdk-integration-guide)配置客户端。

Claude Code 使用 `/v1/messages`，Codex CLI 使用 `/v1/responses`，聊天客户端使用 `/v1/chat/completions`。

## 许可与致谢

[MIT 许可](LICENSE) · [第三方声明](NOTICE) · 感谢以下项目与作者。

<details>
<summary>查看项目与贡献者</summary>

- **引擎** · [dsgx10 (Andy Shu)](https://github.com/blaesus/dsgx10) · [pico-dgx-ds4 (Patrick Moorhead)](https://github.com/Picom-code/pico-dgx-ds4)
- **通信与校验** · [Bonelli Systems](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark) · christopherowen/ring4
- **算子与缓存** · [manateelazycat](https://github.com/manateelazycat/DeepSeek-V4.1-Flash-1214-Thor-TP4) · [sudoingX](https://github.com/sudoingX/dgx-spark-deepseek-v41) · [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)
- **模型** · [deepseek-ai](https://github.com/deepseek-ai) · [Blackfrost Research](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8)
- **控制台** · [Basalt (Jesús Gulfo)](https://github.com/jesdga95/basalt) · [Geist](https://github.com/vercel/geist-font)
- **服务端** · [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) · [nlohmann/json](https://github.com/nlohmann/json) · Tokio · Axum · Serde
- **测试负载** · [MiaAI-Lab / sparkDash](https://github.com/MiaAI-Lab) · [badlogic/pi-mono](https://github.com/badlogic/pi-mono)
- **研究** · DFlash · DSpark · DDTree · Sarathi-Serve (Agrawal et al., OSDI 2024)

</details>
