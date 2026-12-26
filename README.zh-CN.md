[English](README.md) · **简体中文**

<a id="agent-deploy"></a>

**交给 Agent 部署** · 把下面这段发给能在主节点（Rank 0）执行命令、能通过 SSH 连接其余三台机器的 Agent。

```bash
# 请执行下面的命令，按返回的指南在四台机器上部署 sparking v0.4.0，验证 API 并报告访问入口，不要输出密钥。
curl -fsSL --retry 3 https://raw.githubusercontent.com/tu95/sparking/v0.4.0/DEPLOY_AGENT.md
```

[![四台 DGX Spark 直连实机与 v0.4.0 实测数据，含不同并发数的解码吞吐量和长文首字延迟](assets/zh/sparking-v0.4.0.jpg)](assets/zh/sparking-v0.4.0.jpg)

# sparking · 四台 DGX Spark，无需交换机

四台机器通过 200G ConnectX-7 环网直连，运行 **DeepSeek V4.1 Flash 1214**。完整保留原生 FP8、MXFP4 和 BF16 权重，不做额外权重量化、不裁剪专家，默认严格零损执行（`CED_MIN_SKIP=0`、`ENABLE_OEA=0`）。ConnectX-7 网卡负责跨节点无交换机转发，200G 环网实测达到 **196.0 Gb/s**。

[下载 v0.4.0](https://github.com/tu95/sparking/releases/tag/v0.4.0) · [部署步骤](DEPLOY_AGENT.md) · [使用指南](docs/GUIDE.md) · [版本记录](CHANGES.md)

[v0.4.0 新特性](#whats-new) · [并发解码](#1-decode-throughput) · [冷预填充](#2-cold-prefill) · [Agent 实测](#agent-runs) · [P/D 共存保留率](#pd-retention) · [硬件效率](#hardware-efficiency)

<a id="whats-new"></a>

## 四机实测（`v0.4.0`）

**解码峰值** · 16 路并发连续计数（1–200）总吞吐达到 **1,441.7 tok/s**（较 v0.2.1 提升 **+14.1%**）。Python 代码生成单路 **184.4 tok/s**，16 路合计 **527.6 tok/s**（提升 **+14.3%**，平均首字耗时下降 55% 至 354 ms）。JSON 16 路达到 **922.1 tok/s**。

**百万级冷预填充** · 从空缓存开始（`cached=0`，严格零损预填充），128K 档达到峰值 **19,546.0 tok/s**（首字延迟 **6.706 秒**，较 v0.2.1 提升 **+13.4%**）；960K 档（983,051 个 token）仅需 **55.10 秒**（**17,842.3 tok/s**，比 v0.2.1 快 5.6 秒）。

**v0.4.0 核心升级**：
- **零损手写 `sm_121a` PTX 算子**：原生 W73 原地 `16U4_ALIGN16B` MoE（零额外显存）、流水线 W73 解码核、无分支 PTX `FP8H-P2144` 分面熵编码（0 比特误差，90 个权重矩阵与 `cert.h8` 省带宽 14.8%–15.7%）、无损 `BF16X` 路由门控（省 22.7%，0 误差）、`WS128` TMA 预填充、`1214` 置信度 MLP、动态 RoCEv2 GID 探测与 PCIe Relaxed-Ordering RDMA MR。
- **最高安全等级 C++20 编译与链接硬化**：全套严格告警 `-Werror` 零告警清零、GCC `-fanalyzer` 零缺陷、PIE、Full RELRO、不可执行栈（NX）、Stack Canary、Stack Clash、`_FORTIFY_SOURCE=3`、`_GLIBCXX_ASSERTIONS`、自动变量清零与 ARM64 硬件 PAC+BTI；macOS 与 Linux ARM64 均通过 `480/480` ASan + UBSan + LSan（零泄漏）测试，Rust `dsfront`（`57/57`）与 Python 视觉侧车同步加固。
- **后端累计 Token 持久化与新版 `:8000` 控制台**：新增 `0600` 权限原子落盘（`telemetry-totals.json`，带日志 inode/offset 防重记），重启面板、重启引擎或升级前端均不丢失累计统计；全面修复手机端滚动与响应式布局；在锁定桌面 `1440×860` 一屏布局的前提下升级四台机器可视化卡片（R0–R3 分色边条与徽标、温控色温标与底部显存进度条）。

[复测方法](docs/GUIDE.md#benchmark-records) · [完整实测数据](assets/benchmarks.json) · [图表数据](assets/numbers.json)

<a id="1-decode-throughput"></a>

## 1. 并发解码

<img src="assets/zh/chart-decode-scaling.png" alt="代码、JSON、结构化输出和散文在 1、2、4、8、16 路并发下的总吞吐量" width="100%">

### 面板设置

- 在「API & 密钥」选择**解码优先**（`mode=decode`）。进入「解码并发测速」，起始上下文选「空」，取消「测前清前缀缓存」。
- 每路生成 256 个 token，温度设为 0（严格零损执行，`ENABLE_OEA=0`、`CED_MIN_SKIP=0`）。
- 逐档测试，取首个全部完成且面板未标记外部流量的结果。解码速度扣除每路首个 token。

### 总解码吞吐量（tok/s）

| 场景 | 1 路 | 2 路 | 4 路 | 8 路 | 16 路 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Python 函数 | 184.4 | 216.8 | 227.0 | 382.5 | 527.6 |
| JSON | 174.2 | 210.4 | 275.1 | 578.3 | 922.1 |
| 从 1 数到 200 | 199.4 | 317.4 | 340.3 | 897.6 | 1,441.7 |
| 散文 | 99.0 | 142.5 | 184.4 | 271.6 | 384.1 |

### 单路平均速度（tok/s）

| 场景 | 1 路 | 2 路 | 4 路 | 8 路 | 16 路 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 代码 | 184.4 | 111.6 | 63.3 | 50.2 | 35.9 |
| JSON | 174.2 | 108.0 | 70.7 | 76.2 | 59.7 |
| 计数 | 199.4 | 158.7 | 86.0 | 112.2 | 90.1 |
| 散文 | 99.0 | 74.2 | 47.2 | 36.2 | 25.5 |

### 平均首字耗时（毫秒）

| 场景 | 1 路 | 2 路 | 4 路 | 8 路 | 16 路 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 代码 | 161.2 | 182.2 | 231.8 | 281.2 | 354.0 |
| JSON | 177.8 | 185.1 | 208.4 | 246.4 | 308.4 |
| 计数 | 153.5 | 344.4 | 171.2 | 194.5 | 246.1 |
| 散文 | 160.4 | 172.2 | 187.0 | 213.1 | 275.5 |

### 平均活跃路数

| 场景 | 1 路 | 2 路 | 4 路 | 8 路 | 16 路 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 代码 | 1.0 | 1.9 | 3.6 | 7.6 | 14.7 |
| JSON | 1.0 | 1.9 | 3.9 | 7.6 | 15.4 |
| 计数 | 1.0 | 2.0 | 4.0 | 8.0 | 16.0 |
| 散文 | 1.0 | 1.9 | 3.9 | 7.5 | 15.1 |

各路开始和结束的时间不同，平均活跃路数可能低于设定并发数。完整逐轮记录见 [assets/benchmarks.json](assets/benchmarks.json)，历史版本记录见 [CHANGES.md](CHANGES.md)。

<a id="2-cold-prefill"></a>

## 2. 冷预填充

v0.4.0 实测在 128K 档达到峰值 **19,546.0 tok/s**（首字耗时 **6.706 秒**），960K 档实际输入 **983,051 个 token** 仅需 **55.10 秒**（**17,842.3 tok/s**），全程空缓存零命中且关闭任何有损跳过（`CED_MIN_SKIP=0`）。

<img src="assets/zh/chart-prefill-1m.png" alt="九档输入长度的预填充速度和首字耗时" width="100%">

| 面板档位 | 输入 token 数 | 首字耗时（秒） | tok/s |
| :--- | ---: | ---: | ---: |
| 4K | 4,108 | 0.320 | 12,846.7 |
| 8K | 8,204 | 0.514 | 15,952.3 |
| 16K | 16,396 | 0.922 | 17,779.8 |
| 32K | 32,780 | 1.721 | 19,043.6 |
| 64K | 65,548 | 3.358 | 19,522.5 |
| 128K | 131,083 | 6.706 | 19,546.0 |
| 256K | 262,155 | 13.61 | 19,259.4 |
| 512K | 524,299 | 28.00 | 18,724.9 |
| 960K | 983,051 | 55.10 | 17,842.3 |

每档从空缓存开始（`cached=0`），吞吐量按未取整的首字耗时计算。测试会清除共享缓存，请在集群空闲时运行。

<a id="agent-runs"></a>

## 3. 编程 Agent 四轮实测

**16 路 `/v1/messages` 并发（自动调度 `auto`）在 48.706 秒内完成 64 次请求，工具等待 100% 重叠隐藏，综合预填充+生成吞吐 6,233.5 tok/s，第 2 至 4 轮首字延迟中位数 761.5 毫秒**（1 路 178.1 毫秒，8 路 535.5 毫秒）。

[测试脚本](tools/bench_pi_agent.py)通过 HTTP 向 `:8000` 发送真实请求并模拟本地工具调用（60–350 ms 等待），每个 Agent 以约 2,400 token 的编程上下文启动并关闭思考模式。总输出吞吐按生成 token 数除以整轮总耗时（含工具等待）计算。下方测试在主节点全开 16×1M 静态槽且常驻视觉侧车（冷会话换出至 NVMe）的条件下测得；留足 `>= 4 GiB` RAM 热会话缓存时多轮前缀复用更高。

<img src="assets/zh/chart-claude-pd.png" alt="编程 Agent 的首轮和后续首字延迟及输出吞吐量" width="100%">

Messages 调用 `/v1/messages`，Chat 调用 `/v1/chat/completions`。首轮和后续各列均为首字延迟，单位为毫秒。

| 接口 | 策略 | 并发 | 耗时（秒） | 输出 tok/s | 综合 P+D tok/s | 首轮 P50 | 后续 P50 / P95 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Messages | auto | 1 | 8.908 | 95.86 | 2,327.1 | 419.9 | 178.1 / 262.7 |
| Messages | auto | 8 | 29.415 | 148.22 | 4,880.8 | 2,009.7 | 535.5 / 1,445.0 |
| Messages | auto | 16 | 48.706 | 156.82 | 6,233.5 | 4,473.4 | 761.5 / 2,527.6 |
| Chat | decode | 1 | 9.120 | 93.64 | 1,065.6 | 415.8 | 180.7 / 437.0 |
| Chat | decode | 8 | 34.073 | 126.02 | 3,057.2 | 2,007.2 | 1,157.6 / 1,865.3 |
| Chat | decode | 16 | 59.468 | 127.68 | 3,758.3 | 4,463.0 | 4,805.7 / 7,207.8 |
| Chat | prefill | 16 | 57.955 | 134.02 | 4,517.2 | 4,466.7 | 1,727.2 / 2,925.1 |

复测 1、8、16 路 Messages（先在面板选择 **Auto** 策略）：

```bash
python3 tools/bench_pi_agent.py --url http://127.0.0.1:8000 --key-file "$HOME/dsgb10/api-key" \
  --protocol anthropic --concurrency 1,8,16 --turns 4 --ctx-tokens 2400 \
  --thinking off --out-json messages-auto.json
```

<a id="pd-retention"></a>

## 4. P/D 共存保留率实测

在混合调度（`mode=auto`、`pf_yield_chunk=8192`、`pf_yield_steps=1`）下量化冷 Prefill 冲击对稳态并发 Decode 的互相干扰：所有背景 Decode 流全程在途、冲击提示词严格 `cached=0`（零缓存复用）。`D 保留率` 与 `P 保留率` 分别除以孤立纯跑基线（`4 路: 170.1 tok/s`、`8 路: 224.7 tok/s`；纯冷 Prefill `5.3K: 11,805`、`21.7K: 17,191`、`87.5K: 18,432 tok/s`），`D + P 总效率` 反映重叠期间整机有效算力利用率（100% 为零切换损耗理论上限）：

| 背景 Decode | 冷 Prefill 冲击（`cached=0`） | D 保留率 | P 保留率 | `D + P` 总效率 | 冲击首字 TTFT (ms) | ITL P95 / Max Stall (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 4 路（纯跑 `170.1`） | 5.3K × 3（`5,297` tok） | 15.4% (`26.2`) | 78.5% (`9,264`) | **93.9%** | 571.8 | 551.6 / 551.8 |
| 4 路（纯跑 `170.1`） | 21.7K × 2（`21,682` tok） | 16.6% (`28.2`) | 72.6% (`12,483`) | **89.2%** | 1,735.9 | 574.9 / 576.9 |
| 4 路（纯跑 `170.1`） | 87.5K × 1（`87,501` tok） | 12.5% (`21.3`) | 74.7% (`13,774`) | **87.2%** | 6,353.7 | 531.1 / 575.9 |
| 8 路（纯跑 `224.7`） | 5.3K × 3（`5,297` tok） | 22.4% (`50.3`) | 74.4% (`8,786`) | **96.8%** | 603.5 | 598.8 / 599.6 |
| 8 路（纯跑 `224.7`） | 21.7K × 2（`21,682` tok） | 21.2% (`47.6`) | 69.1% (`11,872`) | **90.3%** | 1,826.2 | 615.6 / 616.3 |
| 8 路（纯跑 `224.7`） | 87.5K × 1（`87,501` tok） | 17.6% (`39.6`) | 71.0% (`13,092`) | **88.7%** | 6,660.3 | 540.0 / 605.8 |

复测命令（脚本见 [`tools/bench_pd_retention.py`](tools/bench_pd_retention.py)）：

```bash
python3 tools/bench_pd_retention.py --tag sparking --url http://127.0.0.1:8000 \
  --key-file "$HOME/dsgb10/api-key" --out pd-retention.json
```

<a id="hardware-efficiency"></a>

## 5. 硬件效率与准确率参考

各项硬件指标对照各自物理上限：

1. **冷预填充 · 最高 19,546.0 tok/s**（128K 冷启动；960K 达 17,842.3 tok/s），全程零有损跳过（`CED_MIN_SKIP=0`）。
2. **单机有效内存带宽 · 最高 314 GB/s**：无分支 PTX `FP8H-P2144` GEMV 实测 `wqb+ix 314 / cert.h8 307 / wob 289 / gate BF16X 280.5 eff GB/s`，开机校验 0 比特误差。
3. **200G ConnectX-7 无交换机环网 · 98.0% 线速**：实测带宽 `196.0 Gb/s`（200 Gb/s 链路），硬件 ASIC Hairpin 转发延迟 `2.30 µs`，四机 16 端口压测零丢包零误码零 CNP。
4. **单盘 NVMe KV 缓存池 · 读 14.84 GB/s，写 13.08 GB/s**：PCIe 5.0 ×4 NVMe `io_uring` 零拷贝直写，四机共 `512 GiB` 持久 KV 缓存池。

### 与 DeepSeek 官方 API 的准确率对比

2026 年 12 月 21 日，sparking（全精度目标执行、温度 0、关闭思考模式）与 [DeepSeek 官方 API](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)（`deepseek-flash`）使用相同的 694 道题，每题各答一次：

| 测试 | sparking | DeepSeek 官方 API |
| :--- | ---: | ---: |
| HumanEval | 157/164 (95.73%) | 156/164 (95.12%) |
| MATH-500 | 476/500 (95.20%) | 478/500 (95.60%) |
| 32K 和 128K 长文找句 | 30/30 | 30/30 |

v0.4.0 中所有熵编码权重（`FP8H` 与 `BF16X`）开机校验均为 0 比特误差，`DSGB10_CERT_CHECK=1` 校验 `0/1,790` 行差异，`976K`（近 1M）大海捞针逐字命中。

## 快速开始

默认启动即静态预留 **16 × 1M** 满额上下文槽位（每机 `14.00 GiB`，集群总活跃上限 `1,678 万` token），并为 KV 缓存预留每机 **128 GiB** 本地 NVMe 空间（四机共 `512 GiB`）。引擎同样内置大小槽混合池（`--big-slots B --slots N`，最高 `224` 路 / `256` 单元），可在更低内存占用下获得更高并发。

按[顶部命令](#agent-deploy)部署后，打开 `http://<rank0-ip>:8000/` 即可使用四机实时监控、热更新密钥与 P/D 调度、请求抓包与一键并发测速，累计 Token 统计默认持久化至 `telemetry-totals.json`。从 `/v1/models` 获取模型名并参考[接入指南](docs/GUIDE.md#4-coding-agent--sdk-integration-guide)配置客户端：

- **Claude Code**：`/v1/messages`
- **Codex CLI**：`/v1/responses`
- **OpenAI Chat / Completions 客户端**：`/v1/chat/completions`、`/v1/completions`

## 许可与致谢

[MIT 许可](LICENSE) · [第三方声明](NOTICE) · 感谢以下项目与作者：

- **引擎** · [dsgx10 (Andy Shu)](https://github.com/blaesus/dsgx10) · [pico-dgx-ds4 (Patrick Moorhead)](https://github.com/Picom-code/pico-dgx-ds4)
- **通信与校验** · [Bonelli Systems](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark) · christopherowen/ring4
- **算子与缓存** · [manateelazycat](https://github.com/manateelazycat/DeepSeek-V4.1-Flash-1214-Thor-TP4) · [sudoingX](https://github.com/sudoingX/dgx-spark-deepseek-v41) · [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)
- **模型** · [deepseek-ai](https://github.com/deepseek-ai) · [Blackfrost Research](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8)
- **控制台** · [Basalt (Jesús Gulfo)](https://github.com/jesdga95/basalt) · [Geist](https://github.com/vercel/geist-font)
- **服务端** · [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) · [nlohmann/json](https://github.com/nlohmann/json) · Tokio · Axum · Serde
- **测试负载** · [MiaAI-Lab / sparkDash](https://github.com/MiaAI-Lab) · [badlogic/pi-mono](https://github.com/badlogic/pi-mono)
- **研究** · DFlash · DSpark · DDTree · Sarathi-Serve (Agrawal et al., OSDI 2024)
