<p align="center">
  <img src="assets/banner.png?v=7" alt="SparKing: 专注最快的无交换机方案的 DGX Spark 推理引擎" width="100%">
</p>

<p align="center">
  <img src="assets/icon.svg" alt="SparKing Lightning Icon" width="38" height="38" valign="middle">&nbsp;&nbsp;
  <img src="https://img.shields.io/badge/engine-SparKing%20v0.1.0-f59e0b?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/model-DeepSeek%20V4.1%20Flash%201214%20(100%25%20满血原模)-ffffff?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/precision-0%20量化%20%C2%B7%200%20剪枝%20%C2%B7%20OEA%3D0%20%C2%B7%20RELAX%3D0-00c853?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/1x%20%2F%208x%20%2F%2016x%20Code-210.8%20%2F%20425.1%20%2F%20499.7%20tok%2Fs-00c853?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/cold%20prefill-17.5k--18.1k%20tok%2Fs%20(1M%3A%2016.2k%20%2F%2060.7s)-00c853?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/roofline-93%25--98%25%20硬件极限达标-f59e0b?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/console%20%26%20gateway-Pure%20C%2B%2B20%20Single%20Port%20%3A8000-2962ff?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/license-MIT-bbbbbb?style=flat-square&labelColor=09090b">
</p>

<p align="center">
  <a href="DEPLOY_AGENT.md"><b>Agent 自动部署文档 (DEPLOY_AGENT.md)</b></a> ·
  <a href="CHANGES.md">更新日志 (CHANGES.md)</a> ·
  <a href="https://github.com/tu95/sparking/releases">Releases (v0.1.0)</a>
</p>

# ⚡ SparKing — 专注最快的无交换机方案的 DGX Spark 推理引擎

> **专注最快的无交换机方案的 DGX Spark 推理引擎**。
>
> **100% 满血原模，绝不妥协精度**：基于官方 `DeepSeek-V4.1-Flash-1214` 原生满血权重（4 卡合计 `289.5 GiB` 原生 FP8/MXFP4/BF16 权重 + `202.8 GiB` Engram），全程 **0 新增目标量化、0 专家剪枝、0 有损专家重路由（默认 `ENABLE_OEA=0`）、0 放宽接受（`RELAX=0`）**。通过 ConnectX-7 硬件 ASIC Hairpin 非对称无交换机环网、Blackwell `sm_121a` CUDA 13.5.1 `FULL-LTO` 贴顶屋脊线算子、宽步 2D 认证头（`WIDE_CERT=1`，四卡 `11,304` 次逐行精确比对 `0 mismatches`）、20K 双窗口 Agentic PLD v13、紧凑自适应 DDTree 投机校验，以及 **单端口 `:8000` 纯 C++20 一体化监控/压测/密钥热更面板与全协议 Agent 网关**（原生直连 Claude Code / Codex CLI / Cursor / OpenClaw），在 **4× NVIDIA DGX Spark 无交换机 200G 直连环网**上全面反超有交换机方案。

---

## ✧ 一句话交给 Coding Agent 自动部署

> **默认满血生产配置**：开箱直接拉满 **`16 路 × 1M` 全大上下文槽位**（`--max-ctx 1048576 --slots 16 --big-slots 16`），默认每台 DGX Spark 本地划出 **`128 GiB` NVMe 硬盘作为 `io_uring` KV Cache 磁盘池**（`--disk-gib 128`，四节点合计 `512 GiB`），自动识别四机 `cx7-hairpin.service` 硬件 ASIC 环网加速（未安装时无缝回退至 16 切片直通环网），默认启用 `--encoding 1214` 防控制符注入，并通过 **统一单端口 `:8000`** 同时承载纯 C++20 单页实时控制台（四机 GPU 温度/功耗/槽位、在线压测、API 密钥在线查看/修改/一键轮换、实时请求抓包）与 OpenAI / Anthropic / Responses / SGLang 全协议接口。

在 Rank 0 主节点直接复制发给 **Claude Code / Codex / OpenClaw / Cursor**：

```text
请阅读并严格按照 https://raw.githubusercontent.com/tu95/sparking/main/DEPLOY_AGENT.md 的步骤，在这套 4× NVIDIA DGX Spark（200G ConnectX-7 无交换机环形直连）集群上自动部署并验收 SparKing v0.1.0（专注最快的无交换机方案的 DGX Spark 推理引擎，100% 满血 DeepSeek，0 新增量化、0 剪枝、ENABLE_OEA=0、RELAX=0）：拉取预编译 CUDA 13.5 Full-LTO 离线运行包并校验 SHA-256（580 驱动自动配 user-space cuda-compat-13-5，免升级系统驱动与免编译），按本机网络环境自动配置 fleet.conf、200G 环网验收与可选 cx7-hairpin.service 硬件 Hairpin 加速，拉取/复用 DeepSeek-V4.1-Flash-1214 原生满血权重（国内优先走魔搭社区 ModelScope 免代理直连；如需补丁叠层可用内置 dsw_patch 1 秒无损合入），四节点清页缓存后默认直接开满 16 路 × 1M 全大上下文槽位，并默认每节点划出 128 GiB 本地 NVMe 硬盘作为 io_uring KV Cache 磁盘池（四节点合计 512 GiB，部署时明确告知我本地硬盘占用），以 100% 满血零降级默认参数（ENABLE_OEA=0）和 --encoding 1214 启动推理引擎、:18950 视觉侧车与统一单端口 :8000 纯 C++20 控制台及全协议 Agent 网关，最后跑通 test_sparking_api.py 全套 OpenAI / Anthropic / Responses / SGLang 协议与四机 GPU 温度验收并汇报完整访问地址、API 密钥与实测状态。
```

### Shell 一键拉取校验并启动（已配置 `fleet.conf` 与 `.dsw` 权重）

```bash
mkdir -p ~/sparking-release && cd ~/sparking-release && \
curl -fL --retry 3 -O https://github.com/tu95/sparking/releases/download/v0.1.0/sparking-v0.1.0-aarch64-sm121a-cu135.tar.gz && \
curl -fL --retry 3 -O https://github.com/tu95/sparking/releases/download/v0.1.0/SHA256SUMS.txt && \
sha256sum -c SHA256SUMS.txt && tar -xzf sparking-v0.1.0-aarch64-sm121a-cu135.tar.gz && \
./sparking-v0.1.0/scripts/serve-tp4-ring-cu135.sh restart
```

---

## ✧ 4× DGX Spark 硬件物理极限达标率（Roofline Efficiency）

测试硬件：4× NVIDIA DGX Spark（Blackwell GB10 `sm_121a`，128 GB LPDDR5X-8533 256-bit 统一内存/台），**0 台交换机** 200G ConnectX-7 环形直连（双 PCIe Gen5×4 域 + `cx7-hairpin.service` ASIC 硬件转发），4× Samsung PM9E1（`MZALC4T0HBL1`）4TB **PCIe 5.0 ×4（`32.0 GT/s × 4`）** NVMe SSD。

| 硬件子系统 / 物理瓶颈维度 | 4× GB10 硬件物理极限（标称 / 微基准实测上限） | **`SparKing v0.1.0` 100% 满血实测** | **硬件物理极限达标率 / 等效突破** |
|---|---|---|---|
| **Prefill Tensor Core 算力（短–中长文 `4K–128K`）**<br>CED 20 层 `8B` 激活参数，100% 原生 FP8/MXFP4 | 4× GB10 满血算力屋脊线 **`~18.5k – 19.2k tok/s`**<br>（稠密 FP8 实测持续 `~214 TFLOPS/台`） | `4K` **`18,103 tok/s`** · `32K` **`17,814 tok/s`**<br>`64K` **`17,609 tok/s`** · `128K` **`17,525 tok/s`** | **`92.8% – 96.3%`**<br>（核心算子 `attn_p64` / `woa_multi` **`92%–98%`**，`0` 寄存器溢出） |
| **Prefill Tensor Core 算力（`1M` 超长上下文）**<br>含 `983K` DeepSelect 32 头稀疏索引扫描 | 4× GB10 `1M` 满血物理屋脊线 **`~16.8k – 17.5k tok/s`** | `983,059 tok` 冷启动 **`16,204 tok/s`（`60.70 s`）** | **`93.5% – 96.4%`** |
| **Decode 无草稿单步显存带宽（`k=1` 物理带宽墙）**<br>每步必读 `~13.15 GB` 满血激活权重（`3.29 GB/卡`） | 标称 `273.1 GB/s/台`（4 台 `1,092.4 GB/s`）<br>`micro/bw.cu` 流式实测极限 **`236.8 GB/s/台`（`947.2 GB/s`）** | 纯权重核 **`13.85 ms/step`**（`237 GB/s/卡`）<br>含 4 机 80 次环网通信端到端 **`59.1 tok/s`**（`777 GB/s`） | **算子级 `96.0% – 99.5%`**<br>**端到端系统级 `82.1%`**（达标称带宽 `71.1%`） |
| **Decode 100% 数学无损投机等效带宽突破**<br>`WIDE_CERT=1` + `PLD v13` + `DDTree` 精确树校验 | 单步物理显存带宽墙上限 `947.2 GB/s`（`~72 tok/s` 绝对天花板） | 单流 `Code` **`210.8 tok/s`**（等效 **`2,772 GB/s`**）<br>16 并发 `Structured` **`898.0 tok/s`**（等效 **`11,809 GB/s`**） | 单流 **突破物理带宽极限 `292.7%`（`2.93×`）**<br>16 并发 **突破物理带宽墙 `1,246.7%`（`12.47×`）** |
| **200G ConnectX-7 无交换机环网 RDMA**<br>双 PCIe Gen5×4 域并发 + 硬件 ASIC Hairpin | `200 GbE` 物理线速 `25.0 GB/s`<br>（RoCEv2 帧净荷极限 `24.5 GB/s` / `196.0 Gb/s`） | 双域 RDMA Write **`196.0 Gb/s`（`24.5 GB/s`）**<br>对角节点 2 跳 ASIC Hairpin 直达 **`2.30 µs`** | **物理线速达标率 `98.0%`**（RoCEv2 净荷 **`~99.5%`**）<br>**`0` CPU 转发包**（逼近光速/ASIC 物理底噪 `93%+`） |
| **4× PCIe 5.0 ×4 NVMe `io_uring` KV 磁盘池**<br>Samsung PM9E1（`32.0 GT/s × 4`），异步 `QD=32` | 单盘标称读 `14.5 GB/s` / 写 `13.0 GB/s`<br>4 盘并行上限 **读 `58.0 GB/s` / 写 `52.0 GB/s`** | 单盘实测读 **`12.37 GB/s`**（`224 MiB` `19.0 ms`）/ 写 **`10.08 GB/s`**<br>四机并行聚合 **读 `~49.5 GB/s` / 写 `~40.3 GB/s`** | **单盘/集群读带宽达标率 `85.3%`**<br>**单盘/集群写带宽达标率 `77.5%`** |
| **4× 128 GB LPDDR5X 统一内存有效驻留率**<br>开满 `16 路 × 1M` 全大上下文槽位 | 4 机总计 `512 GiB`（扣除内核页表可用 **`~478 GiB`**） | 权重 `289.5G` + 会话 KV `37G` + 常驻 Engram `16G` + 环网/CUDA 工作区 `~104G`（共 **`~447 GiB`**） | **可用统一内存压榨率 `~93.5%`**<br>（全程 **`0 MiB` Swap** + 外挂 `512 GiB` NVMe KV 池） |

---

## ✧ `SparKing v0.1.0` 100% 满血无损实测全表（同口径复测对标 MiaAI-Lab `1214 v1.6` & `sparkDash`）

> 以下全部数据均在 **无交换机直连**、默认满血生产配置（`16×1M` 槽位 + `512 GiB` NVMe KV 池 + **`ENABLE_OEA=0` + `RELAX=0` + 0 新增目标量化**）下采用 MiaAI-Lab `1214 v1.6` / `sparkDash` 同款评测脚本与题库实测复核。

### 1. 16 并发质量与吞吐三件套（`bench.py distinct 16` · `HumanEval` · `MATH-500 Level 5`）

| 评测基准（16 路并发，`T=0`） | **`SparKing v0.1.0`（无交换机 · 100% 满血）** | MiaAI-Lab `1214 v1.6`（有交换机 RoCE 公布值） | 无交换机反超幅度 |
|---|---|---|---|
| **`bench.py distinct 16`**（16 流独立代码，`512 tok`，3 轮中位数） | **`391.6 tok/s`**（三轮：`394.9 / 391.6 / 384.6`） | `321.5 tok/s` | **`+21.8%` 更快** |
| **`HumanEval`**（164 题全集，`c=16, thinking=off, 512 tok`） | **`95.73% (157/164)`** · **`219.9 tok/s`**（总耗时 `65.6 s`） | `95.7% (157/164)` · `198.1 tok/s`（`73 s`） | **准确率持平 · 速度 `+11.0%`** |
| **`MATH-500 Level 5`**（134 题最难集，`c=16, thinking=on, 8192 tok`） | **`83.58% (112/134)`** · **`318.9 tok/s`**（总耗时 `499.8 s`） | `81.3% (109/134)` · `261.2 tok/s`（`638 s`） | **准确率 `+2.3%` · 速度 `+22.1%`（省 `138 s`）** |

### 2. MiaAI-Lab `sparkDash` & `1214 v1.6` 多并发 Decode 全矩阵（`×1 / ×2 / ×4 / ×8 / ×16`）

> 单元格格式：**`聚合吞吐 tok/s`**（单流均值 `tok/s` · 平均首字 `TTFT`），下方括号为 MiaAI-Lab `1214 v1.6` 同项公布基线。

| 场景（严格对齐 MiaAI-Lab `sparkDash` 口径） | **`×1`（单流）** | **`×2`（2 并发）** | **`×4`（4 并发）** | **`×8`（8 并发）** | **`×16`（16 并发）** |
|---|---:|---:|---:|---:|---:|
| **Code 代码生成**<br>`T=0, thinking=off, 256 tok` | **`210.8 tok/s`**<br>`210.8/s` · `114.9 ms`<br>*(Mia: `155.1` · **+35.9%**)* | **`260.3 tok/s`**<br>`134.8/s` · `259.3 ms`<br>*(Mia: `252.6` · **+3.0%**)* | **`314.8 tok/s`**<br>`85.4/s` · `384.4 ms`<br>*(Mia: `313.5` · **+0.4%**)* | **`425.1 tok/s`** *(峰值 `430.9`)*<br>`57.5/s` · `503.5 ms`<br>*(Mia: `350.0` · **+21.5%**)* | **`499.7 tok/s`**<br>`34.1/s` · `669.6 ms`<br>*(Mia: `356.7` · **+40.1%**)* |
| **Structured 结构化输出**<br>`T=0, thinking=off, 256 tok` | **`201.2 tok/s`**<br>`201.2/s` · `23.2 ms`<br>*(Mia: `177.2` · **+13.5%**)* | **`305.3 tok/s`**<br>`156.1/s` · `124.2 ms`<br>*(Mia: `335.8`)* | **`530.0 tok/s`**<br>`133.6/s` · `152.1 ms`<br>*(Mia: `557.8`)* | **`827.9 tok/s`**<br>`105.4/s` · `194.9 ms`<br>*(Mia: `688.8` · **+20.2%**)* | **`898.0 tok/s`**<br>`57.7/s` · `253.9 ms`<br>*(Mia: `765.8` · **+17.3%**)* |
| **JSON 生成**<br>`T=0, thinking=off, 256 tok` | **`168.7 tok/s`**<br>`168.7/s` · `26.6 ms`<br>*(Mia: `150.3` · **+12.2%**)* | **`283.1 tok/s`**<br>`141.6/s` · `251.2 ms`<br>*(Mia: `281.4` · **+0.6%**)* | **`365.8 tok/s`**<br>`95.3/s` · `291.8 ms`<br>*(Mia: `379.0`)* | **`582.3 tok/s`**<br>`76.7/s` · `353.6 ms`<br>*(Mia: `469.5` · **+24.0%**)* | **`718.9 tok/s`**<br>`46.6/s` · `466.2 ms`<br>*(Mia: `516.3` · **+39.2%**)* |
| **Prose 散文创作**<br>`T=0, thinking=off, 256 tok` | **`118.8 tok/s`**<br>`118.8/s` · `25.6 ms`<br>*(Mia: `91.3` · **+30.1%**)* | **`144.6 tok/s`**<br>`73.5/s` · `171.1 ms`<br>*(Mia: `155.9`)* | **`220.8 tok/s`**<br>`58.1/s` · `198.7 ms`<br>*(Mia: `241.3`)* | **`332.4 tok/s`**<br>`43.0/s` · `243.4 ms`<br>*(Mia: `339.9`)* | **`473.3 tok/s`**<br>`30.7/s` · `310.9 ms`<br>*(Mia: `390.6` · **+21.2%**)* |
| **Prose 深度思考（`1214 v1.6`）**<br>`T=1.0, thinking=on, 400 tok` | **`90.2 tok/s`**<br>`90.2/s` · `27.7 ms`<br>*(Mia: `76.6` · **+17.8%**)* | **`123.3 tok/s`**<br>`63.2/s` · `142.0 ms`<br>*(Mia: `120.7` · **+2.2%**)* | **`165.9 tok/s`**<br>`43.5/s` · `351.4 ms`<br>*(Mia: `172.0`)* | **`241.9 tok/s`**<br>`31.8/s` · `424.4 ms`<br>*(Mia: `226.3` · **+6.9%**)* | **`314.4 tok/s`**<br>`20.5/s` · `577.9 ms`<br>*(Mia: `276.9` · **+13.5%**)* |

### 3. 全长冷 Prefill 全档位实测（`4K – 1M`，全程 `cached_tokens = 0` 冷启动）

| 档位 | Prompt Tokens | 冷启动 TTFT | **`SparKing v0.1.0` 冷 Prefill 吞吐** | 对比 MiaAI-Lab `1214 v1.6` / `v0.0.1` 基线 |
|---|---:|---:|---:|---|
| **4K** | `4,116` | `0.33 s` | **`18,102.8 tok/s`** | 对比 MiaAI-Lab `4K`（`~9.8k–10.5k`）**`+72%–85%`** |
| **8K** | `8,211` | `0.57 s` | **`17,605.2 tok/s`** | 对比 MiaAI-Lab `8K`（`10,717 tok/s`）**`+64.3%`** |
| **16K** | `16,403` | `1.10 s` | **`16,344.9 tok/s`** | 对比 `v0.0.1` `24K`（`13,717 tok/s`）**`+19.2%`** |
| **32K** | `32,788` | `1.94 s` | **`17,814.4 tok/s`** | 对比 MiaAI-Lab `32K`（`~12.1k`）**`+47.2%`** · 对比 `v0.0.1` **`+25.0%`** |
| **64K** | `65,558` | `3.82 s` | **`17,608.9 tok/s`** | 对比 MiaAI-Lab `64K`（`~12.4k`）**`+42.0%`** · 对比 `v0.0.1` **`+20.9%`** |
| **128K** | `131,092` | `7.58 s` | **`17,525.3 tok/s`** | 对比 MiaAI-Lab `128K`（`~12.3k`）**`+42.5%`** · 对比 `v0.0.1` **`+18.2%`** |
| **256K** | `262,162` | `15.37 s` | **`17,174.6 tok/s`** | 对比 `v0.0.1` `271K`（`14,743 tok/s`）**`+16.5%`** |
| **512K** | `524,307` | `31.52 s` | **`16,686.9 tok/s`** | 对比 `v0.0.1` `455K`（`14,529 tok/s`）**`+14.9%`** |
| **1M（983K）** | `983,059` | **`60.70 s`** | **`16,203.5 tok/s`** | 较 `v0.0.1`（`68.46 s`）缩短 **7.8 秒（`+16.1%`）** |

### 4. Agent 工具调用、多轮会话、SSD KV 与全精度零损/安全门禁

| 验收项 | **`SparKing v0.1.0` 实测结果** | 无损/安全校验 |
|---|---|---|
| **单路 Agent Tool Call JSON** | **`335.1 tok/s`**（`8.70 tok/step`，较 `v0.0.1` `+11.1%`） | **SHA-256 100% 逐字一致** |
| **11K–13K 多轮 Agent 热 KV 续写** | 热续轮 TTFT **`104.9–107.9 ms`**，峰值轮 **`190.0 tok/s`** | 跨轮状态融合快照 `0-bit` 无损 |
| **文件改写 Copy Drafts（`1K` / `8K`）** | `1K` **`487.5 tok/s`**（`+10.3%`），`8K` **`543.5+ tok/s`** | **100% 逐字精确校验** |
| **本地 PCIe 5.0 ×4 NVMe KV 池（`io_uring`）** | 单盘读 **`12.37 GB/s`** / 写 **`10.08 GB/s`**（四机聚合 **`~49.5 / 40.3 GB/s`**） | 默认 `128 GiB/卡`（共 `512 GiB`） |
| **四卡认证头全量比对 `DSGB10_CERT_CHECK=1`** | 窄步 `R=1..16` + 宽步 `R=17..64` 四卡 **`11,304` 次比对 `0 mismatches`** | 最大误差比 `0.0867`（>11× 安全裕度） |
| **质量门禁 `qeval /75`（`c=1, T=0`）** | **`71 / 75`**（中位 `113.9 tok/s`） | **较 `v0.0.1` 75 题 `0` 翻转（`flips=0`）** |
| **CUDA 13.5.1 `FULL-LTO` 寄存器审计** | 全二进制 **0 个 `LOCAL>0` 溢出核**（`attn_p64` `126 reg`，`woa_multi` `98 reg`） | 单元测试 1,535 万次断言 `0 failed` |
| **统一 `:8000` 网关与安全基线回归** | `dswebui_test` **`414 / 414`** · `dsfront` **`53 / 53`** · 14 项端到端协议全绿 | 定长常量时间鉴权 + DNS 绑定防 SSRF + CSRF 校验 |

---

## ✧ 统一单端口 `:8000` 纯 C++20 控制台 & 全协议 Agent 网关

`SparKing v0.1.0` 将 **纯 C++20 单页实时控制台** 与 **多协议 Agent 推理网关** 深度统一在 **单一 `:8000` 端口**（无任何 Python / Node.js 运行时依赖，内存占用 `~14 MiB`，与 [`tu95/pico-thor-qwen4`](https://github.com/tu95/pico-thor-qwen4) 保持 1:1 协议同步）：

- **单页全能控制台（`http://<rank0-ip>:8000/`）**：
  - **四机实时硬件遥测**：实时轮询 4 台 DGX Spark 的 GPU 温度（修复 GB10 `0°C` 显示问题）、功耗、SM 频率、负载曲线、128 GB 统一内存与 `16×1M` 槽位热力图；
  - **API 地址与密钥热管理**：首页一眼可见 API Base URL 与当前鉴权密钥，支持 **显示/隐藏、一键复制、自定义修改、一键随机轮换**，通过原子 `0600` 落盘与 `mtime` 热重载在 **`<250 ms` 内零重启全网生效**，并自动生成带真实地址的 **Claude Code / Codex CLI / Cursor / curl** 一键接入配置；
  - **内置多并发压测台（`/api/bench`）与实时请求监控（Request Inspector）**：同页直接发起 `×1..×16` 多并发 Decode / 冷 Prefill 压测，并实时拆解每一笔 OpenAI / Anthropic / Responses 请求的思维链（`<think>`）、正文、工具调用与 TTFT/TPS 耗时。
- **开箱直连全部主流 Coding Agent（无需任何第三方协议转换代理）**：
  - **Claude Code 原生直连（Anthropic Messages API）**：`POST /v1/messages`、`POST /v1/messages/count_tokens`、`HEAD|GET /api/hello`、`POST /api/event_logging/batch`（完整支持 `x-api-key`、`thinking` 流式块、`tool_use`/`tool_result`、`output_config.effort` 与 `format` JSON Schema、`stop_sequences` 及 `safeguards` beta 自动协商回退）；
  - **OpenAI Codex CLI 原生直连（Responses API）**：`POST /v1/responses`、`POST /v1/responses/input_tokens`（严格单调递增 `sequence_number` SSE 事件流、指令系统提示、推理摘要与函数工具调用）；
  - **Cursor / Cline / OpenClaw / 标准 OpenAI SDK**：`POST /v1/chat/completions`、`POST /v1/completions`、`GET /v1/models`、`GET /v1/models/{id}`（支持流式 `reasoning_content`、`stream_options.include_usage`、多模态图像/视频输入与预测输出 `prediction`）；
  - **SGLang 运维探针与 Prometheus 指标**：`/health`、`/health_generate`、`/get_model_info`、`/get_server_info`、`/tokenize`、`/detokenize`、`/flush_cache`、`/metrics`。

```bash
# Claude Code 一键直连 SparKing (:8000)
export ANTHROPIC_BASE_URL="http://<rank0-ip>:8000"
export ANTHROPIC_API_KEY="<你的 SparKing API 密钥>"
claude --model deepseek-v4.1-flash-uncensored

# Codex CLI / OpenAI SDK 一键直连 SparKing (:8000)
export OPENAI_BASE_URL="http://<rank0-ip>:8000/v1"
export OPENAI_API_KEY="<你的 SparKing API 密钥>"
```

---

## ✧ 核心无损黑科技与安全加固（`v0.1.0`）

1. **ConnectX-7 硬件 ASIC Hairpin 非对称无交换机环网（`cx7-hairpin.service`）**：
   - 利用 ConnectX-7 `MLX5DV_FLOW_TABLE_TYPE_RDMA_TX` 硬件流表打标（`0x88b5`）+ 对端网卡 `tc flower skip_sw` ASIC 8192 深队列硬件转发，在 **0 台交换机**的 4× DGX Spark 环网上打通对角节点 1 跳直达 RDMA（`2.30 µs` 延迟，`0` CPU 转发包），`AllReduce 10KB` 延迟降低 **22.3%**，`ReduceScatter` 带宽提升 **16.8%**。
2. **Blackwell `sm_121a` 贴顶硬件屋脊线 Prefill 算子（达 GB10 物理屋脊线 93%–98%）**：
   - 64 头编码器注意力 `attn_p64_kernel` 双块 `mma2_f16` 融合（Q SMEM 读取减半、消除 16 周期 HMMA RAW 停顿、32-bit 无冲突 `pv_block64` 流水）；
   - 四分段融合 `run_toa_wqb` + 单次启动 `grid.z=4` 双 CTA/SM 驻留 `k_gemm_woa_fp8_pq_multi`（单 1M 请求削减 **7,200 次** CUDA 核启动与 75% `qq_loc` 显存重读）；
   - DeepSelect `V2=3` 几何波稀疏索引 + `PF_DOWN_V2=4` L2 原子 FP32 累加 MoE Down + BF16 ReduceScatter。
3. **单流 `211 tok/s` & 多流宽步 `898 tok/s` 100% 满血投机解码体系**：
   - **宽步 2D 认证头 `WIDE_CERT=1`（`R=17..128`）**：在 `R=1..16` 认证头基础上扩展至全并发宽步，裁剪 **97.6%–99.85%** 词表 Tile，数学上 100% 保证与全词表 BF16 GEMM 输出一致；
   - **20K 双窗口 Agentic PLD v13 + 批量并发 `PLD_BATCH=1` + 共享无损 `COPY_SHARED=64`**：GPU 端常驻首段 Prompt Schema 窗口 + 16K 滑动历史窗口，并打通 64/128 行 Tensor-Core `accept_batch` 与多会话宽步并发验证；
   - **紧凑双分支自适应 DDTree（`DDTREE=3`）+ `DEC_ATTN_V2` / `DEC_CSA2` + 单核状态快照 `FUSED_SNAP=1`**：对高不确定度步骤自动展开 2 分支微树并经满血目标模型精确树验证，全程 **0 目标精度损失**。
4. **全栈纵深安全加固（Full-Stack Defensive Hardening）**：
   - `--encoding 1214` 默认开启（拒绝 `<｜...｜>` 特殊控制符注入）、SHA-256 定长掩码常量时间 API Key 校验（防长度与时序侧信道）、管理接口 `Origin` / `Sec-Fetch-Site` / `X-SparKing-Admin` CSRF 防护、`httplib` 请求头/行长防 DoS 上限、视觉侧车 DNS 绑定直连防 DNS-Rebinding SSRF、SSH 私有 `0700` 控制套接字与无 `eval`/`source` 严格正则配置解析。

---

## ✧ 开源协议与致谢（MIT）

本项目采用 **MIT 协议**开源，向以下开源项目及作者致谢：
- 基于 [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) / [`blaesus/dsgx10`](https://github.com/blaesus/dsgx10)（MIT）深度演进；
- 单端口纯 C++20 控制台架构与多协议 Agent 网关同源对齐 [`tu95/pico-thor-qwen4`](https://github.com/tu95/pico-thor-qwen4)；
- ConnectX-7 硬件 Hairpin 无交换机直通环网、宽步 2D 认证头与若干无损解码/通信优化参考并演进自 [`bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark`](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark)（MIT），在 `SparKing` 中严格剔除一切运行期目标模型量化与有损重路由开关，确保全链路 100% 满血无损；
- 草稿机量化、融合通信与早期 Consensus PLD 思路启发自 [`manateelazycat/DeepSeek-V4.1-Flash-1214-Thor-TP4`](https://github.com/manateelazycat/DeepSeek-V4.1-Flash-1214-Thor-TP4)（MIT）；
- `io_uring` 高队列深度 SSD KV Cache 与按需范围恢复思路启发自 [`MiniMax-AI/MFlashKV`](https://github.com/MiniMax-AI/MFlashKV)（MIT）。
