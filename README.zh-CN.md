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

[性能压榨率](#hardware-efficiency) · [Agent 实测](#agent-runs) · [GLP 源码与使用](#glp40)

## 四机实测

**代码生成** · Python 单路为 **200.6 tok/s**，16 路合计 **461.5 tok/s**。图中 **1,263.8 tok/s** 是 16 路同时执行计数任务的总吞吐量。

**长文首字延迟** · 从空缓存开始，128K 输入等待 **7.60 秒**，960K 输入（983,059 个 token）等待 **60.70 秒**。

**多轮对话** · 16 路并发调用 `/v1/messages`，四轮模拟合计 **261.8 tok/s**，含工具等待时间。第 2 至 4 轮的首字延迟中位数为 **675 毫秒**。

[复测方法](docs/GUIDE.md#benchmark-records) · [并发与多轮数据](assets/benchmarks.json) · [预填充数据](assets/numbers.json)

<a id="hardware-efficiency"></a>

### 硬件性能压榨率

以下数据来自 [v0.2.0 单项测试](CHANGES.md)和[分档测试记录](https://github.com/tu95/sparking/blob/edcb9f9f9abed18141515e5d8a95896d32138529/README.md)。各项使用不同的参考值，不能合并成整机利用率。

1. **冷预填充 · 95.0%–98.3%**。缓存命中为零时，按输入长度分别对照四颗 GB10 的 Tensor Core 估算吞吐上限。4K 输入达到 18,453.8 tok/s（98.3%），1M 输入达到 16,203.5 tok/s（96.4%）。
2. **单步解码 · 96.3%**。关闭推测解码后，四机每步耗时 16.05 ms（62.3 tok/s）。按访存和通信估算，每步最少需要 15.45 ms，压榨率为 15.45 ÷ 16.05。
3. **单机内存带宽 · 93.9%–99.4%**。流式内核实测 255–270 GB/s，参考带宽为 271.5 GB/s。
4. **环网传输 · 98.0%**。ConnectX-7 的 RDMA 实测带宽为 196.0 Gb/s，链路线速为 200 Gb/s。
5. **单盘 NVMe 顺序读写 · 读 102.3%，写 100.6%**。实测读取 14.84 GB/s、写入 13.08 GB/s，分别对照硬盘标称的 14.5 和 13.0 GB/s。超过 100% 表示超过标称值。

## 与 DeepSeek 官方 API 的准确率对比

2026 年 12 月 21 日，sparking v0.2.1 高速版（开启 CED、宽批解码和 DSpark）与 [DeepSeek 官方 API](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)（`deepseek-flash`）使用相同的 694 道题，每题各答一次。双方温度均为 0，关闭思考模式。

| 测试 | sparking v0.2.1 高速版 | DeepSeek 官方 API |
| :--- | ---: | ---: |
| HumanEval | 157/164 (95.73%) | 156/164 (95.12%) |
| MATH-500 | 476/500 (95.20%) | 478/500 (95.60%) |
| 32K 和 128K 长文找句 | 30/30 | 30/30 |

数学题按同一规则复核等价答案，双方各加 3 题。长文找句的 30 条输出逐字一致，这项测试未覆盖跨段推理。

<a id="1-decode-throughput"></a>

## 1. 并发解码

<img src="assets/zh/chart-decode-scaling.png" alt="代码、JSON、结构化输出和散文在 1、2、4、8、16 路并发下的总吞吐量" width="100%">

### 面板设置

- 在「API & 密钥」选择普通满速模式。进入「解码并发测速」，起始上下文选「空」，取消「测前清前缀缓存」。
- 每路生成 256 个 token，温度设为 0。
- 逐档测试，取首个全部完成且面板未标记外部流量的结果。解码速度扣除每路首个 token。

### 总解码吞吐量（tok/s）

| 场景 | 1 路 | 2 路 | 4 路 | 8 路 | 16 路 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Python 函数 | 200.6 | 229.2 | 324.9 | 437.2 | 461.5 |
| JSON | 167.2 | 212.9 | 384.5 | 583.9 | 901.6 |
| 从 1 数到 200 | 206.2 | 307.7 | 532.8 | 882.6 | 1,263.8 |
| 散文 | 103.4 | 146.4 | 231.6 | 309.5 | 472.6 |

另用 **16 条不同提示词**复测，每路最多生成 512 个 token，总用时包含首字等待。三次分别为 433.8、426.8、427.2 tok/s，平均 **429.3 tok/s**。

### 单路平均速度（tok/s）

| 场景 | 1 路 | 2 路 | 4 路 | 8 路 | 16 路 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 代码 | 200.6 | 123.4 | 85.6 | 58.0 | 32.5 |
| JSON | 167.2 | 111.8 | 99.0 | 75.9 | 58.3 |
| 计数 | 206.2 | 160.5 | 134.4 | 111.3 | 80.6 |
| 散文 | 103.4 | 75.5 | 59.7 | 40.1 | 31.2 |

### 平均首字耗时（毫秒）

| 场景 | 1 路 | 2 路 | 4 路 | 8 路 | 16 路 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 代码 | 139.6 | 201.8 | 428.4 | 584.6 | 782.7 |
| JSON | 151.7 | 224.3 | 424.1 | 507.8 | 655.6 |
| 计数 | 125.7 | 174.5 | 280.1 | 346.9 | 444.8 |
| 散文 | 140.2 | 205.3 | 320.9 | 400.8 | 519.3 |

### 平均活跃路数

| 场景 | 1 路 | 2 路 | 4 路 | 8 路 | 16 路 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 代码 | 1.0 | 1.9 | 3.8 | 7.5 | 14.2 |
| JSON | 1.0 | 1.9 | 3.9 | 7.7 | 15.5 |
| 计数 | 1.0 | 1.9 | 4.0 | 7.9 | 15.7 |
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

<a id="agent-runs"></a>

## 3. 编程 Agent 四轮实测

**16 路 Messages 并发在 38.939 秒内完成 64 次请求，生成 10,194 个 token，合计 261.8 tok/s。** 首轮首字延迟中位数为 2.45 秒，第 2 至 4 轮降到 675 毫秒。

[测试脚本](tools/bench_pi_agent.py)通过 HTTP 向四机服务发送真实请求，模拟本地工具返回和等待。每个 Agent 以约 2,400 个 token 的编程上下文开始，关闭思考模式。后续轮次加入编辑结果、编译诊断或测试反馈，每次等待 60–350 毫秒。总吞吐按输出 token 数除以整轮耗时计算，包含工具等待。这里衡量的是交互速度，未评估真实仓库的修复成功率。

<img src="assets/zh/chart-claude-pd.png" alt="编程 Agent 的首轮和后续首字延迟及输出吞吐量" width="100%">

Messages 调用 `/v1/messages`，Chat 调用 `/v1/chat/completions`。首轮和后续各列均为首字延迟，单位为毫秒。

| 接口 | 策略 | 并发 | 耗时（秒） | 输出 tok/s | 首轮 P50 | 后续 P50 / P95 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Messages | auto | 1 | 6.126 | 117.37 | 396.7 | 210.1 / 307.1 |
| Messages | auto | 8 | 22.814 | 207.41 | 1,464.5 | 578.1 / 1,089.3 |
| Messages | auto | 16 | 38.939 | 261.79 | 2,451.5 | 675.0 / 1,584.0 |
| Chat | decode | 1 | 6.127 | 117.35 | 400.3 | 212.6 / 308.5 |
| Chat | decode | 8 | 23.352 | 201.27 | 1,475.6 | 583.9 / 1,323.4 |
| Chat | decode | 16 | 40.035 | 254.58 | 2,459.9 | 2,542.3 / 5,124.7 |
| Chat | prefill | 16 | 39.189 | 239.53 | 3,324.9 | 695.5 / 2,107.3 |

16 路 Chat 下，优先预填充把后续首字 P95 从 **5.12 秒降至 2.11 秒**，总吞吐从 254.58 降到 239.53 tok/s。两轮输出量不同（10,192 和 9,387 个 token），选择策略时应同时看等待时间和吞吐。

<details>
<summary>复测 1、8、16 路 Messages</summary>

先在面板选择 Auto 策略。在主节点仓库根目录执行，按实际绑定地址修改 URL。命令会产生真实推理流量。

```bash
python3 tools/bench_pi_agent.py --url http://127.0.0.1:8000 --key-file "$HOME/dsgb10/api-key" \
  --protocol anthropic --concurrency 1,8,16 --turns 4 --ctx-tokens 2400 \
  --thinking off --out-json messages-auto.json
```

[全部复测命令](docs/GUIDE.md#agent-simulation-and-distinct-prompts) · [七组原始记录](assets/benchmarks.json)

</details>

<a id="glp40"></a>

## 使用 GLP-40 双模型

[GLP 源码分支](https://github.com/tu95/sparking/tree/glp40) · [GGUF 读取器](https://github.com/tu95/sparking/blob/glp40/engine/model/glp.h) · [CUDA 投影核](https://github.com/tu95/sparking/blob/glp40/engine/model/glp.cu) · [启动脚本](https://github.com/tu95/sparking/blob/glp40/scripts/serve-glp40.sh)

请自行向[模型发布方](https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40)申请访问权限。获批后下载 `glp.dsv41-flash-1214-GLP-40-L1-30.gguf`，按授权范围放在四台机器相同的绝对路径下。默认目录为 `$HOME/dsgb10/glp/`，可通过 `GLP_FILE` 指定完整路径。仓库不分发权重。

此功能需要包含 GLP 的前端和引擎。顶部的 v0.2.1 部署命令只安装原版。

已经按[构建指南](https://github.com/tu95/sparking/blob/glp40/GLP-local.md)编译好 GLP 版并完成四机基础配置后，进入主节点的 `glp40` 分支根目录执行。下方 `start` 适用于已停机的集群。若原版正在运行，请在维护窗口改用 `restart`。

```bash
./scripts/serve-glp40.sh check
./scripts/serve-glp40.sh start
```

1. **确认服务已加载**。沿用原有 API 地址和密钥，查询 `GET /v1/models`，确认下面两个模型名都在列表中。
2. **选择模型**。请求中的 `model` 填 `deepseek-v4.1-flash` 使用原版，填 `deepseek-v4.1-flash-weightless` 启用 GLP。省略时默认使用原版。
3. **切换请求**。`/v1/chat/completions`、`/v1/completions`、`/v1/responses` 和 `/v1/messages` 均支持按请求切换，无需重启。两种模式分别管理会话，首次切换时可能需要重新预填充。

上述压榨率和准确率均来自原版。GLP 版尚无同条件性能或准确率数据。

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
