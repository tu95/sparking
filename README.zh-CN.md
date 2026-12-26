[English](README.md) · **简体中文**

<a id="agent-deploy"></a>

```bash
# 按返回的指南在四台 DGX Spark 上部署 sparking v0.4.1，验证 API 并报告入口，不要输出密钥：
curl -fsSL --retry 3 https://raw.githubusercontent.com/tu95/sparking/v0.4.1/DEPLOY_AGENT.md
```

[![四台 DGX Spark 直连实机运行 sparking](assets/zh/sparking-v0.4.0.jpg)](assets/zh/sparking-v0.4.0.jpg)

# sparking

面向 **4× NVIDIA DGX Spark（`GB10`，`sm_121a`）** 200G ConnectX-7 无交换机直连环网的 **DeepSeek-V4.1-Flash-1214** 零损推理引擎。

[下载 v0.4.1](https://github.com/tu95/sparking/releases/tag/v0.4.1) · [部署指南](DEPLOY_AGENT.md) · [使用文档](docs/GUIDE.md) · [版本记录](CHANGES.md)

## 核心技术与坚持

- **严格零损红线**：完整保留原生 `MXFP4` 路由专家、`MXFP8` 稠密权重/激活、`BF16/FP32` 核心层与原生 `FP8/FP4` KV Cache——不做任何额外有损量化、不裁剪专家、不跳过层计算（`ENABLE_OEA=0`、`CED_MIN_SKIP=0`，`8/8 T=0 BIT-EXACT`）。
- **手写 `sm_121a` PTX 算子（CUDA 13.5 `FULL-LTO`）**：W73 原地 `16U4_ALIGN16B` MoE（`M >= 2048` 启用 `16 MiB` 硬件常驻 L2 `PersistFast`）、无分支 PTX `FP8H-P2144` 无损分面熵编码（0 比特误差，最高 `314 eff GB/s`）、无损 `BF16X` 路由门控（`280.5 eff GB/s`）、`WS128` TMA 预填充、`short_router 16×16` 与 `pre2` 双权重寄存器预取。
- **投机解码与混合 P/D 调度**：DSpark 3 层 MTP + `1214` 置信度 MLP + 宽步认证头 + 并发隔离 `CopySam`；200G ConnectX-7 硬件 ASIC Hairpin 环网（`196.0 Gb/s`、`2.30 µs`）；PCIe 5.0 `io_uring` 零拷贝 NVMe KV 池（四机 `512 GiB`）；OpenSSF 最高级安全硬化 C++20 `:8000` 控制台与多协议网关（`481/481` ASan/UBSan）。

---

<a id="1-decode-throughput"></a>

## 1. 并发解码实测（`16×1M`，`256 tok`，`T=0`）

<img src="assets/zh/chart-decode-scaling.png" alt="代码、JSON、计数和散文在 1、2、4、8、16 路并发下的总吞吐量" width="100%">

| 场景 | 1 路 | 2 路 | 4 路 | 8 路 | 16 路 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Python 函数** *(总吞吐 / 单路)* | 184.4 / 184.4 | 216.8 / 111.6 | 227.0 / 63.3 | 382.5 / 50.2 | **527.6** / 35.9 |
| **JSON** *(总吞吐 / 单路)* | 174.2 / 174.2 | 210.4 / 108.0 | 275.1 / 70.7 | 578.3 / 76.2 | **922.1** / 59.7 |
| **从 1 数到 200** *(总吞吐 / 单路)* | 199.4 / 199.4 | 317.4 / 158.7 | 340.3 / 86.0 | 897.6 / 112.2 | **1,441.7** / 90.1 |
| **散文** *(总吞吐 / 单路)* | 99.0 / 99.0 | 142.5 / 74.2 | 184.4 / 47.2 | 271.6 / 36.2 | **384.1** / 25.5 |

*异构混合提示词（`T=0`、`mode=auto`、`v0.4.1`）：`1 路` `140.7 tok/s`（首字 `146.6 ms`）· `4 路` `168.6 tok/s`（首字 `215.9 ms`）· `8 路` **`235.7 tok/s`**（首字 `237 ms`）。完整逐轮数据见 [assets/benchmarks.json](assets/benchmarks.json)。*

<a id="2-cold-prefill"></a>

## 2. 冷预填充实测（`cached=0`，`CED_MIN_SKIP=0`）

<img src="assets/zh/chart-prefill-1m.png" alt="4K 到 960K 冷预填充吞吐量与首字延迟" width="100%">

| 档位 | 输入 token 数 | 首字耗时（秒） | 吞吐量（tok/s） |
| :--- | ---: | ---: | ---: |
| 4K | 4,108 | 0.320 | 12,846.7 |
| 8K | 8,204 | 0.514 | 15,952.3 |
| 16K | 16,396 | 0.922 | 17,779.8 |
| 32K | 32,780 | 1.721 | 19,043.6 |
| 64K | 65,548 | 3.358 | 19,522.5 |
| **128K** | 131,083 | **6.706** | **19,546.0** |
| 256K | 262,155 | 13.61 | 19,259.4 |
| 512K | 524,299 | 28.00 | 18,724.9 |
| **960K** | **983,051** | **55.10** | **17,842.3** |

<a id="agent-runs"></a>

## 3. 编程 Agent 四轮实测（`/v1/messages`，`mode=auto`）

真实 HTTP 多轮编程 Agent 会话，含模拟本地工具调用等待（`60–350 ms`，约 `2,400` token 起始上下文，关闭思考，脚本 [`tools/bench_pi_agent.py`](tools/bench_pi_agent.py)）：

| 并发 Agent | 总耗时（秒） | 输出 tok/s *(稳态)* | 综合 P+D tok/s | 首轮 TTFT P95 (ms) | 后续 TTFT P50 / P95 (ms) | ITL P95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | 8.97 | 95.2 *(95.2)* | 2,311.1 | 406.8 | 169.5 / 265.5 | 37.2 |
| **4** | 16.73 | **152.8** *(161.1)* | 4,373.2 | **908.8** | **387.2 / 488.2** | **110.5** |
| **8** | **23.45** | **171.3** *(182.3)* | **6,095.0** | **1,594.2** | **494.5 / 956.6** | **410.5** |
| **16** | 48.71 | **156.8** | **6,233.5** | 4,473.4 *(P50)* | 761.5 / 2,527.6 | — |

<a id="pd-retention"></a>

## 4. P/D 共存保留率实测（`mode=auto`，`cached=0`）

量化混合调度下冷 Prefill 冲击对稳态并发 Decode 的互相干扰：背景 Decode 流全程在途，冲击请求严格零缓存命中（`cached=0`），`D + P = 100%` 为零切换损耗理论上限（脚本 [`tools/bench_pd_retention.py`](tools/bench_pd_retention.py)）：

| 背景 Decode | 冷 Prefill 冲击（`cached=0`） | D 保留率 | P 保留率 | `D + P` 总效率 | 冲击首字 TTFT (ms) | ITL P95 / Max Stall (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 4 路（纯跑 `170.1`） | 5.3K × 3（`5,297` tok） | 15.4% (`26.2`) | 78.5% (`9,264`) | **93.9%** | 571.8 | 551.6 / 551.8 |
| 4 路（纯跑 `170.1`） | 21.7K × 2（`21,682` tok） | 16.6% (`28.2`) | 72.6% (`12,483`) | **89.2%** | 1,735.9 | 574.9 / 576.9 |
| 4 路（纯跑 `170.1`） | 87.5K × 1（`87,501` tok） | 12.5% (`21.3`) | 74.7% (`13,774`) | **87.2%** | 6,353.7 | 531.1 / 575.9 |
| 8 路（纯跑 `224.7`） | 5.3K × 3（`5,297` tok） | 22.4% (`50.3`) | 74.4% (`8,786`) | **96.8%** | 603.5 | 598.8 / 599.6 |
| 8 路（纯跑 `224.7`） | 21.7K × 2（`21,682` tok） | 21.2% (`47.6`) | 69.1% (`11,872`) | **90.3%** | 1,826.2 | 615.6 / 616.3 |
| 8 路（纯跑 `224.7`） | 87.5K × 1（`87,501` tok） | 17.6% (`39.6`) | 71.0% (`13,092`) | **88.7%** | 6,660.3 | 540.0 / 605.8 |

<a id="hardware-efficiency"></a>

## 5. 硬件效率与准确率参考

| 指标 | 实测结果 |
| :--- | :--- |
| 单机有效内存带宽（`FP8H-P2144` / `BF16X`） | **314 GB/s**（`wqb+ix 314`、`cert.h8 307`、`wob 289`、`gate 280.5`，0 比特误差） |
| 200G ConnectX-7 无交换机环网 | **196.0 Gb/s**（`98.0%` 线速，`2.30 µs` ASIC Hairpin，零丢包零 CNP） |
| 单盘 PCIe 5.0 ×4 NVMe KV 缓存池（`io_uring`） | 读 **14.84 GB/s**、写 **13.08 GB/s**（四机共 `512 GiB`） |
| 对照 [DeepSeek 官方 API](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/) 准确率（`T=0`） | HumanEval **157/164 (95.73%)** vs 156/164 · MATH-500 **476/500 (95.20%)** vs 478/500 · 32K/128K 找句 **30/30** · 976K 大海捞针命中 · `8/8 T=0 BIT-EXACT` |

<a id="how-to-use"></a>

## 快速开始与复测

默认静态预留 **`16 × 1M`** 满额上下文槽位（每机 `14.00 GiB`）与每机 **`128 GiB`** 本地 NVMe KV 缓存（四机 `512 GiB`）。按 [DEPLOY_AGENT.md](DEPLOY_AGENT.md) 部署后打开 `http://<rank0-ip>:8000/`（支持 `/v1/messages`、`/v1/responses`、`/v1/chat/completions`、`/v1/completions`）。

```bash
# 四轮编程 Agent 基准测试
python3 tools/bench_pi_agent.py --url http://127.0.0.1:8000 --key-file "$HOME/dsgb10/api-key" \
  --protocol anthropic --concurrency 1,4,8,16 --turns 4 --ctx-tokens 2400 --thinking off --out-json agent.json

# P/D 共存保留率基准测试
python3 tools/bench_pd_retention.py --tag sparking --url http://127.0.0.1:8000 \
  --key-file "$HOME/dsgb10/api-key" --out pd-retention.json
```

<a id="6-license--acknowledgements"></a>

## 许可与致谢

[MIT 许可](LICENSE) · [第三方声明](NOTICE) · 致谢项目完整地址：

- **引擎**：[dsgx10 (Andy Shu)](https://github.com/blaesus/dsgx10)（`https://github.com/blaesus/dsgx10`）· [pico-dgx-ds4 (Patrick Moorhead)](https://github.com/Picom-code/pico-dgx-ds4)（`https://github.com/Picom-code/pico-dgx-ds4`）
- **通信与校验**：[Bonelli Systems](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark)（`https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark`）· [christopherowen/ring4](https://github.com/christopherowen/ring4)（`https://github.com/christopherowen/ring4`）
- **算子与缓存**：[manateelazycat](https://github.com/manateelazycat/DeepSeek-V4.1-Flash-1214-Thor-TP4)（`https://github.com/manateelazycat/DeepSeek-V4.1-Flash-1214-Thor-TP4`）· [sudoingX](https://github.com/sudoingX/dgx-spark-deepseek-v41)（`https://github.com/sudoingX/dgx-spark-deepseek-v41`）· [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)（`https://github.com/MiniMax-AI/MFlashKV`）
- **模型**：[deepseek-ai](https://github.com/deepseek-ai)（`https://github.com/deepseek-ai`）· [Blackfrost Research](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8)（`https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`）
- **控制台与字体**：[Basalt (Jesús Gulfo)](https://github.com/jesdga95/basalt)（`https://github.com/jesdga95/basalt`）· [Geist](https://github.com/vercel/geist-font)（`https://github.com/vercel/geist-font`）
- **服务端与基础库**：[yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib)（`https://github.com/yhirose/cpp-httplib`）· [nlohmann/json](https://github.com/nlohmann/json)（`https://github.com/nlohmann/json`）· [Tokio](https://github.com/tokio-rs/tokio)（`https://github.com/tokio-rs/tokio`）· [Axum](https://github.com/tokio-rs/axum)（`https://github.com/tokio-rs/axum`）· [Serde](https://github.com/serde-rs/serde)（`https://github.com/serde-rs/serde`）
- **测试负载与研究**：[MiaAI-Lab](https://github.com/MiaAI-Lab)（`https://github.com/MiaAI-Lab`）· [badlogic/pi-mono](https://github.com/badlogic/pi-mono)（`https://github.com/badlogic/pi-mono`）· [Sarathi-Serve](https://github.com/microsoft/sarathi-serve)（`https://github.com/microsoft/sarathi-serve`）
