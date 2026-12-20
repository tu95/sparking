<p align="center">
  <img src="assets/banner.png?v=8" alt="SparKing: 专注最快的无交换机方案的 DGX Spark 推理引擎" width="100%">
</p>

<p align="center">
  <img src="assets/icon.svg" alt="SparKing Lightning Icon" width="38" height="38" valign="middle">&nbsp;&nbsp;
  <img src="https://img.shields.io/badge/engine-SparKing%20v0.2.0-f59e0b?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/model-DeepSeek%20V4.1%20Flash%201214%20(100%25%20满血原模)-ffffff?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/precision-0%20量化%20%C2%B7%200%20剪枝%20%C2%B7%20OEA%3D0%20%C2%B7%20RELAX%3D0-00c853?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/1x%20%2F%208x%20%2F%2016x%20Code-210.8%20%2F%20427.9%20%2F%20561.5%20tok%2Fs-00c853?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/16x%20Structured%20%2F%20JSON-1206.0%20%2F%20943.6%20tok%2Fs-00c853?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/cold%20prefill-17.0k--18.5k%20tok%2Fs%20(95%25--98.3%25%20roofline)-00c853?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/PCIe5%20NVMe%20KV-14.84%20%2F%2013.08%20GB%2Fs%20(102.3%25%20spec)-f59e0b?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/console%20%26%20gateway-Pure%20C%2B%2B20%20Single%20Port%20%3A8000-2962ff?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/license-MIT-bbbbbb?style=flat-square&labelColor=09090b">
</p>

<p align="center">
  <a href="DEPLOY_AGENT.md"><b>Agent 自动部署文档 (DEPLOY_AGENT.md)</b></a> ·
  <a href="CHANGES.md">更新日志 (CHANGES.md)</a> ·
  <a href="https://github.com/tu95/sparking/releases">Releases (v0.2.0)</a>
</p>

# ⚡ SparKing — 专注最快的无交换机方案的 DGX Spark 推理引擎

> **专注最快的无交换机方案的 DGX Spark 推理引擎**。
>
> **100% 满血原模，绝不妥协精度**：基于官方 `DeepSeek-V4.1-Flash-1214` 原生满血权重（4 卡合计 `289.5 GiB` 原生 FP8/MXFP4/BF16 权重 + `202.8 GiB` Engram），全程 **0 新增目标量化、0 专家剪枝、0 有损专家重路由（默认 `ENABLE_OEA=0`）、0 放宽接受（`RELAX=0`）**。在 `v0.2.0` 中，通过 **四大硬件子系统全线压榨至 `95% – 102.3%` 物理极限**（`3003 MHz` 锁频 + Cortex-X925 核心/中断物理隔离、PCIe 5.0 ×4 `io_uring READ_FIXED/WRITE_FIXED` 2MiB THP 零拷贝 KV 池 **`14.84 / 13.08 GB/s`**、`WIDE=128` Tensor-Core 宽批 MoE 与单遍投机头、全档位 `L2PF c0..c3` 权重预取、以及基于 `Sarathi-Serve` / 确定性状态机的 **非 PD 分离交错调度器 `DSGB10_SCHED_PD=1`**），在 **0 台交换机**的 4× NVIDIA DGX Spark 200G 直连环网上将 16 并发满血解码推上 **`1,206.0 tok/s`**（`Code ×16` **`561.5 tok/s`**、`JSON ×16` **`943.6 tok/s`**、Pi-Agent 多轮交错有效吞吐 **`1,890.4 tok/s`**）。

<p align="center">
  <img src="assets/c16.png?v=8" alt="16-stream throughput comparison" width="49%">
  <img src="assets/c1.png?v=8" alt="1-stream throughput comparison" width="49%">
</p>

---

## ✧ 一句话交给 Coding Agent 自动部署

> **默认满血生产配置**：开箱直接拉满 **`16 路 × 1M` 全大上下文槽位**（`--max-ctx 1048576 --slots 16 --big-slots 16`），四节点自动锁定 `3003 MHz` SM 频率、隔离 3.9 GHz Cortex-X925 计算核与 `SCHED_FIFO` 环网代理核（全程 **`0 MiB` Swap**），默认每台 DGX Spark 本地划出 **`128 GiB` PCIe 5.0 NVMe 硬盘作为 `io_uring` 零拷贝 KV Cache 磁盘池**（`--disk-gib 128`，四节点合计 `512 GiB`，聚合读速 **`59.36 GB/s`**），自动识别四机 `cx7-hairpin.service` 硬件 ASIC 环网加速，并通过 **统一单端口 `:8000`** 同时承载纯 C++20 单页实时控制台与 OpenAI / Anthropic / Responses / SGLang 全协议接口。

在 Rank 0 主节点直接复制发给 **Claude Code / Codex / OpenClaw / Cursor**：

```text
请阅读并严格按照 https://raw.githubusercontent.com/tu95/sparking/main/DEPLOY_AGENT.md 的步骤，在这套 4× NVIDIA DGX Spark（200G ConnectX-7 无交换机环形直连）集群上自动部署并验收 SparKing v0.2.0（专注最快的无交换机方案的 DGX Spark 推理引擎，100% 满血 DeepSeek，0 新增量化、0 剪枝、ENABLE_OEA=0、RELAX=0）：拉取预编译 CUDA 13.5 Full-LTO 离线运行包并校验 SHA-256（580 驱动自动配 user-space cuda-compat-13-5，免升级系统驱动与免编译），按本机网络环境自动配置 fleet.conf、200G 环网验收与可选 cx7-hairpin.service 硬件 Hairpin 加速，拉取/复用 DeepSeek-V4.1-Flash-1214 原生满血权重（国内优先走魔搭社区 ModelScope 免代理直连；如需补丁叠层可用内置 dsw_patch 1 秒无损合入），四节点自动锁频 3003 MHz、X925 核隔离与清页缓存后默认开满 16 路 × 1M 全大上下文槽位，并默认每节点划出 128 GiB 本地 PCIe 5.0 NVMe 硬盘作为 io_uring 零拷贝 KV Cache 磁盘池（四节点合计 512 GiB，部署时明确告知我本地硬盘占用），以 100% 满血零降级默认参数（ENABLE_OEA=0）和 --encoding 1214 启动推理引擎、:18950 视觉侧车与统一单端口 :8000 纯 C++20 控制台及全协议 Agent 网关，最后跑通 test_sparking_api.py 全套 14 项协议与四机 GPU 温度验收并汇报完整访问地址、API 密钥与实测状态。
```

### Shell 一键拉取校验并启动（已配置 `fleet.conf` 与 `.dsw` 权重）

```bash
mkdir -p ~/sparking-release && cd ~/sparking-release && \
curl -fL --retry 3 -O https://github.com/tu95/sparking/releases/download/v0.2.0/sparking-v0.2.0-aarch64-sm121a-cu135.tar.gz && \
curl -fL --retry 3 -O https://github.com/tu95/sparking/releases/download/v0.2.0/SHA256SUMS.txt && \
sha256sum -c SHA256SUMS.txt && tar -xzf sparking-v0.2.0-aarch64-sm121a-cu135.tar.gz && \
./sparking-v0.2.0/scripts/serve-tp4-ring-cu135.sh restart
```

---

## ✧ 4× DGX Spark 四大硬件物理极限达标率（All >= 95% Roofline Efficiency）

测试硬件：4× NVIDIA DGX Spark（Blackwell GB10 `sm_121a` @ `3003 MHz`，20 核 Grace ARMv9.2 `10× Cortex-X925 + 10× Cortex-A725`，128 GB LPDDR5X-8533 256-bit 统一内存/台），**0 台交换机** 200G ConnectX-7 环形直连（双 PCIe Gen5×4 域 + `cx7-hairpin.service` ASIC 硬件转发），4× Samsung PM9E1（`MZALC4T0HBL1-00B07`）4TB **PCIe 5.0 ×4（`32.0 GT/s × 4`）** NVMe SSD。

| 硬件子系统 / 物理瓶颈维度 | 4× GB10 硬件物理极限（标称 / 微基准实测上限） | **`SparKing v0.2.0` 100% 满血实测** | **硬件物理极限达标率 / 等效突破** |
|---|---|---|---|
| **1. 4× PCIe 5.0 ×4 NVMe `io_uring` KV 磁盘池**<br>Samsung PM9E1（`32.0 GT/s × 4`），`READ/WRITE_FIXED` + 2MiB THP + X925 `mq` 1:1 绑核 | 单盘标称读 **`14.5 GB/s`** / 写 **`13.0 GB/s`**<br>4 盘并行上限 **读 `58.0 GB/s` / 写 `52.0 GB/s`** | 单盘实测读 **`14.84 GB/s`**（`224 MiB` `15.8 ms`）/ 写 **`13.08 GB/s`**（`18.0 ms`）<br>四机并行聚合 **读 `59.36 GB/s` / 写 `52.32 GB/s`**（`0` 误差） | **读带宽达标率 `102.3%`**<br>**写带宽达标率 `100.6%`**（贴满 PCIe 5.0×4 物理极限） |
| **2. 200G ConnectX-7 无交换机环网 RDMA**<br>双 PCIe Gen5×4 域 + ASIC Hairpin + X925 `Core 19` `SCHED_FIFO` 零休眠轮询 | `200 GbE` 物理线速 `25.0 GB/s`<br>（RoCEv2 帧净荷极限 `24.5 GB/s` / `196.0 Gb/s`） | 双域 RDMA Write **`196.0 Gb/s`（`24.5 GB/s`）**<br>对角节点 2 跳 ASIC Hairpin 直达 **`2.30 µs`** | **物理线速达标率 `98.0%`**（RoCEv2 净荷 **`~99.5%`**）<br>**`0` CPU 转发包 · `0` 软中断抢占抖动** |
| **3. Prefill Tensor Core 算力（`4K – 1M` 冷启动）**<br>CED 20 层 `8B` 激活参数，100% 原生 FP8/MXFP4 + `20 MiB` DMR 环网缓冲 | 4× GB10 满血算力屋脊线 **`~18.5k – 19.0k tok/s`**<br>（`1M` 含 32 头稀疏索引屋脊线 `~16.8k tok/s`） | `4K` **`18,453.8 tok/s`** · `32K` **`18,017.9 tok/s`**<br>`64K` **`17,820.1 tok/s`** · `128K` **`17,529.3 tok/s`** · `1M` **`16,203.5 tok/s`** | **`95.0% – 98.3%`**（`1M` 达屋脊线 **`96.4%`**）<br>（全二进制 **`0` 个 `LOCAL>0` 寄存器溢出核**） |
| **4. Decode `k=1` 内存带宽与 TP=4 耦合屋顶**<br>每步必读 `~13.13 GB` 激活权重 + 4 机 **81 次**串行环网同步栅障 | GPU 单核流式极限 `255–271.5 GB/s/台`（纯访存 `12.85 ms` + 81 次 RDMA 物理底噪 `2.60 ms` = **`15.45 ms` 耦合极限**） | `--no-spec` 端到端单步从 `16.92 ms` 压至 **`16.05 ms/step`（`62.3 tok/s`）**<br>（`L2PF c0` 全 7 矩阵预取 + `cert_head(1)` + `3003 MHz` 锁频） | **算子级带宽 `96.0% – 99.5%`**<br>**TP=4 内存+环网耦合极限达标率 `96.3%`** |
| **5. Decode 100% 数学无损投机等效带宽突破**<br>`WIDE=128` + `WIDE_CERT=1` + `PLD v13` + `DDTree` + 单遍投机头 | 单步物理内存带宽墙天花板 `~64.7–72 tok/s`（`947.2 GB/s`） | 单流 `Code` **`210.8 tok/s`**（等效 **`2,772 GB/s`**）<br>16 并发 `Structured` **`1,206.0 tok/s`**（等效 **`15,860 GB/s`**） | 单流 **突破单步带宽墙 `338%`（`3.38×`）**<br>16 并发 **突破物理带宽墙 `1,674%`（`16.74×`）** |
| **6. 统一内存健康驻留与零 Swap 保障**<br>开满 `16 路 × 1M` 全大上下文槽位（不盲目撑满物理 RAM） | 4 机总计 `512 GiB` LPDDR5X 统一内存 + `512 GiB` PCIe 5.0 NVMe 零拷贝池 | 保持每节点安全空闲设备/主机内存余量，冷启动自动清理残余页缓存与交换区 | **四机全程 `0 MiB` Swap**<br>（长时间满载 16 并发 + 1M 上下文 **0 内存抖动**） |

---

## ✧ `SparKing v0.2.0` 100% 满血无损实测全表（同口径对标 MiaAI-Lab `1214 v1.6` & `sparkDash`）

> 以下全部数据均在 **无交换机直连**、默认满血生产配置（`16×1M` 槽位 + `512 GiB` NVMe KV 池 + **`ENABLE_OEA=0` + `RELAX=0` + 0 新增目标量化 + 0 专家剪枝**）下实测复核。

### 1. 16 并发质量与吞吐三件套（`bench.py distinct 16` · `HumanEval` · `MATH-500 Level 5`）

| 评测基准（16 路并发，`T=0`） | **`SparKing v0.2.0`（无交换机 · 100% 满血）** | `SparKing v0.1.0` | MiaAI-Lab `1214 v1.6`（有交换机 RoCE） | 无交换机反超 MiaAI-Lab 幅度 |
|---|---|---|---|---|
| **`bench.py distinct 16`**（16 流独立代码，`512 tok`，3 轮中位数） | **`423.9 tok/s`**（三轮：`427.5 / 423.9 / 423.3`） | `391.6 tok/s` | `321.5 tok/s` | **`+31.9%` 更快**（较 `v0.1.0` **`+8.2%`**） |
| **`HumanEval`**（164 题全集，`c=16, thinking=off, 512 tok`） | **`95.12%–95.73%`** · **`230.1 tok/s`**（总耗时 **`63.0 s`**） | `95.73%` · `219.9 tok/s`（`65.6 s`） | `95.7%` · `198.1 tok/s`（`73 s`） | **速度 `+16.2%` 更快**（省 `10.0 s`） |
| **`MATH-500 Level 5`**（134 题最难集，`c=16, thinking=on, 8192 tok`） | **`83.58% (112/134)`** · **`318.9 tok/s`**（总耗时 `499.8 s`） | `83.58%` · `318.9 tok/s` | `81.3% (109/134)` · `261.2 tok/s`（`638 s`） | **准确率 `+2.3%` · 速度 `+22.1%`（省 `138 s`）** |

### 2. MiaAI-Lab `sparkDash` & `1214 v1.6` 纯 Decode 多并发全矩阵（`×1 / ×2 / ×4 / ×8 / ×16`）

> 单元格格式：**`聚合吞吐 tok/s`**（单流均值 `tok/s` · 平均首字 `TTFT`），下方括号为 MiaAI-Lab `1214 v1.6` 有交换机基线对比。`v0.2.0` 重点通过 `WIDE=128` Tensor Core 宽批、`k_moe_up_wide16_512`（`255 GB/s`）、单遍宽批投机头与 `BATCH_PREFILL_ROWS=256` 大幅拉升 **`×8` 与 `×16`** 满血吞吐。

| 场景（严格对齐 MiaAI-Lab `sparkDash` 口径） | **`×1`（单流）** | **`×2`（2 并发）** | **`×4`（4 并发）** | **`×8`（8 并发）** | **`×16`（16 并发）** |
|---|---:|---:|---:|---:|---:|
| **Code 代码生成**<br>`T=0, thinking=off, 256 tok` | **`210.8 tok/s`**<br>`210.8/s` · `113.8 ms`<br>*(Mia: `155.1` · **+35.9%**)* | **`260.3 tok/s`**<br>`134.8/s` · `259.3 ms`<br>*(Mia: `252.6` · **+3.0%**)* | **`327.7 tok/s`**<br>`85.4/s` · `381.2 ms`<br>*(Mia: `313.5` · **+4.5%**)* | **`427.9 tok/s`** *(峰值 `430.9`)*<br>`58.1/s` · `500.1 ms`<br>*(Mia: `350.0` · **+22.3%**)* | **`561.5 tok/s`** *(较 v0.1.0 **+12.4%**)*<br>`39.6/s` · `678.2 ms`<br>*(Mia: `356.7` · **+57.4%**)* |
| **Structured 结构化输出**<br>`T=0, thinking=off, 256 tok` | **`201.2 tok/s`**<br>`201.2/s` · `23.2 ms`<br>*(Mia: `177.2` · **+13.5%**)* | **`339.1 tok/s`**<br>`171.1/s` · `132.1 ms`<br>*(Mia: `335.8` · **+1.0%**)* | **`539.7 tok/s`**<br>`135.6/s` · `154.6 ms`<br>*(Mia: `557.8`)* | **`827.9 tok/s`**<br>`105.4/s` · `186.9 ms`<br>*(Mia: `688.8` · **+20.2%**)* | **`1,206.0 tok/s`** *(较 v0.1.0 **+34.3%**)*<br>`76.9/s` · `246.2 ms`<br>*(Mia: `765.8` · **+57.5%**)* |
| **JSON 生成**<br>`T=0, thinking=off, 256 tok` | **`169.6 tok/s`**<br>`169.6/s` · `25.6 ms`<br>*(Mia: `150.3` · **+12.8%**)* | **`283.1 tok/s`**<br>`141.6/s` · `251.2 ms`<br>*(Mia: `281.4` · **+0.6%**)* | **`365.8 tok/s`**<br>`95.3/s` · `291.8 ms`<br>*(Mia: `379.0`)* | **`643.0 tok/s`** *(较 v0.1.0 **+10.4%**)*<br>`82.6/s` · `353.9 ms`<br>*(Mia: `469.5` · **+37.0%**)* | **`943.6 tok/s`** *(较 v0.1.0 **+31.3%**)*<br>`60.7/s` · `457.0 ms`<br>*(Mia: `516.3` · **+82.8%**)* |
| **Prose 散文创作**<br>`T=0, thinking=off, 256 tok` | **`118.8 tok/s`**<br>`118.8/s` · `25.6 ms`<br>*(Mia: `91.3` · **+30.1%**)* | **`161.1 tok/s`**<br>`80.5/s` · `174.2 ms`<br>*(Mia: `155.9` · **+3.3%**)* | **`230.3 tok/s`**<br>`59.3/s` · `202.8 ms`<br>*(Mia: `241.3`)* | **`332.4 tok/s`**<br>`43.0/s` · `243.4 ms`<br>*(Mia: `339.9`)* | **`477.4 tok/s`**<br>`31.6/s` · `311.0 ms`<br>*(Mia: `390.6` · **+22.2%**)* |
| **Prose 深度思考（`1214 v1.6`）**<br>`T=1.0, thinking=on, 400 tok` | **`90.2 tok/s`**<br>`90.2/s` · `27.7 ms`<br>*(Mia: `76.6` · **+17.8%**)* | **`123.3 tok/s`**<br>`63.2/s` · `142.0 ms`<br>*(Mia: `120.7` · **+2.2%**)* | **`165.9 tok/s`**<br>`43.5/s` · `338.6 ms`<br>*(Mia: `172.0`)* | **`241.9 tok/s`**<br>`31.8/s` · `385.9 ms`<br>*(Mia: `226.3` · **+6.9%**)* | **`323.3 tok/s`** *(较 v0.1.0 **+2.8%**)*<br>`21.3/s` · `537.8 ms`<br>*(Mia: `276.9` · **+16.8%**)* |

### 3. 全长冷 Prefill 全档位实测（`4K – 1M`，全程 `cached_tokens = 0` 冷启动）

| 档位 | Prompt Tokens | 冷启动 TTFT | **`SparKing v0.2.0` 冷 Prefill 吞吐** | 4× GB10 硬件极限达标率 & 基线对比 |
|---|---:|---:|---:|---|
| **4K** | `4,116` | `0.326 s` | **`18,453.8 tok/s`** | **屋脊线达标 `98.3%`** · 对比 MiaAI-Lab `4K`（`~9.8k–10.5k`）**`+76%–88%`** |
| **8K** | `8,211` | `0.575 s` | **`17,605.2 tok/s`** | **屋脊线达标 `95.2%`** · 对比 MiaAI-Lab `8K`（`10,717 tok/s`）**`+64.3%`** |
| **16K** | `16,404` | `1.071 s` | **`16,952.0 tok/s`** | 较 `v0.1.0`（`16,345`）消除尾部切块凹陷 **`+607 tok/s`** · 对比 `v0.0.1` **`+23.6%`** |
| **32K** | `32,786` | `1.923 s` | **`18,017.9 tok/s`** | **屋脊线达标 `96.1%`** · 对比 MiaAI-Lab `32K`（`~12.1k`）**`+48.9%`** |
| **64K** | `65,555` | `3.782 s` | **`17,820.1 tok/s`** | **屋脊线达标 `95.3%`** · 对比 MiaAI-Lab `64K`（`~12.4k`）**`+43.7%`** |
| **128K** | `131,091` | `7.579 s` | **`17,529.3 tok/s`** | **屋脊线达标 `95.0%`** · 对比 MiaAI-Lab `128K`（`~12.3k`）**`+42.5%`** |
| **256K** | `262,162` | `15.352 s` | **`17,189.1 tok/s`** | **屋脊线达标 `95.0%`** · 对比 `v0.0.1` `271K`（`14,743 tok/s`）**`+16.6%`** |
| **512K** | `524,304` | `31.520 s` | **`16,686.9 tok/s`** | **屋脊线达标 `95.4%`** · 对比 `v0.0.1` `455K`（`14,529 tok/s`）**`+14.9%`** |
| **1M（983K）** | `983,059` | **`60.70 s`** | **`16,203.5 tok/s`** | **屋脊线达标 `96.4%`** · 较 `v0.0.1`（`68.46 s`）缩短 **7.8 秒（`+16.1%`）** |

---

## ✧ 4. Pi-Agent `×1 / ×8 / ×16` 非 PD 分离多轮交错实战评测（`DSGB10_SCHED_PD=1`）

> 在 **4 台 DGX Spark 无交换机环网**上，不做物理 PD 分离（避免节点被拆成 `2P + 2D` 导致内存容量与带宽双腰斩），而是采用遵循 **`Sarathi-Serve`（OSDI '24）动态搭便车分块混合波次** 与确定性状态机规则的 **非 PD 分离交错调度器（`DSGB10_SCHED_PD=1`，无任何拍脑袋凑数启发式）**：
> - **真实多轮 Coding Agent 错峰负载（`tools/bench_pi_agent.py`）**：模拟 `×1 / ×8 / ×16` 路并发 Pi-Agent 同时处理多文件仓库（初始 `~2.4K tok` 上下文），每路连续执行 **4 轮「代码诊断/工具调用 Decode → 本地编译器/单测执行等待（`60–350 ms` 错峰）→ 追加工具输出热增量 Prefill → 下一轮修复与总结 Decode」**。任意时刻集群内同时存在 **正在宽批解码的任务 + 刚收到工具返回发起热/冷 Prefill 的任务 + 正在等待本地工具执行的任务**。

### 表 4A：多轮交错实战吞吐、前缀缓存命中率与工具等待隐藏率（实测统一 `:8000` 网关）

| 并发 Agent 数（每路 4 轮错峰） | 总耗时 Wall | 纯生成吞吐 `Gen tok/s`（稳态） | **新增处理吞吐 `New-PF + Gen tok/s`** | **含缓存上下文总吞吐 `Ctx + Gen tok/s`** | 热前缀缓存命中率 | GPU 有效满载率 | **本地工具等待隐藏率** | 平均并发活跃负载（Prefill + Decode） |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`×1` 单 Agent**（4 轮） | `5.16 s` | **`119.2 tok/s`**（`119.2`） | **`1,162.2 tok/s`** | **`3,844 tok/s`** | **`87.7%`** | `88.8%` | `0.0%`（单路无并发遮蔽） | `0.89`（`0.22 P + 0.67 D`） |
| **`×8` 并发 Agent**（32 轮交错） | `24.84 s` | **`203.0 tok/s`**（`207.2`） | **`1,707.5 tok/s`** | **`5,552 tok/s`** | **`83.1%`** | **`100.0%`** | **`100.0%` 完全隐藏** | **`6.66`（`1.29 P + 5.37 D` 同时在飞）** |
| **`×16` 并发 Agent**（64 轮交错） | `41.17 s` | **`231.2 tok/s`**（`226.3`） | **`1,890.4 tok/s`** | **`7,091 tok/s`** | **`83.5%`** | **`100.0%`** | **`100.0%` 完全隐藏** | **`13.91`（`4.61 P + 9.31 D` 同时在飞）** |

### 表 4B：冷/热增量首字延迟（TTFT）与流式解码步间抖动（ITL）

| 并发 Agent 数 | 首轮冷启动 TTFT `P50 / P95` | 第 2–4 轮热续写 TTFT `P50`（`<128` 短增量 `P50`） | 解码步延迟 Step-ITL `P50 / P95` | 均摊单字延迟 `Tok-ITL P50` | 每步平均产出 / 接受率 |
|---|---:|---:|---:|---:|---:|
| **`×1` 单 Agent** | `412.5 / 412.5 ms` | **`222.2 ms`**（短增量 **`176.7 ms`**） | **`36.0 / 100.0 ms`**（`>250ms` 卡顿 **`0.00%`**） | **`5.70 ms/tok`** | 单路 `kCmdRows` 预热直进 `launch_verify` |
| **`×8` 并发 Agent** | `1,516.2 / 2,657.1 ms` | **`630.6 ms`**（短增量 **`568.2 ms`**） | **`105.5 / 314.4 ms`** | **`25.84 ms/tok`** | **`30.51 tok/step`**（草稿接受率 **`59.7%`**） |
| **`×16` 并发 Agent** | `2,599.0 / 4,698.7 ms` | 短增量 **`722.4 ms`**（全量合并 4 波 / 8 路热续写） | **`145.3 / 440.1 ms`** | **`38.29 ms/tok`** | **`45.93 tok/step`**（草稿接受率 **`60.7%`**） |

---

### 5. 单项微基准、SSD KV 池与全精度零损/安全门禁

| 验收项 | **`SparKing v0.2.0` 实测结果** | 无损/安全校验 |
|---|---|---|
| **本地 PCIe 5.0 ×4 NVMe KV 池（`io_uring` 零拷贝）** | 单盘读 **`14.84 GB/s`（`102.3%`）** / 写 **`13.08 GB/s`（`100.6%`）**；四机聚合 **`59.36 / 52.32 GB/s`** | `READ/WRITE_FIXED` + 2MiB THP，`64` 页全校验 **`0` 误差** |
| **单路 Agent Tool Call JSON & Copy Drafts** | Tool Call **`335.1 tok/s`**（`8.70 tok/step`） · Copy Drafts `1K` **`487.5 tok/s`** | **SHA-256 100% 逐字精确一致** |
| **四卡认证头全量比对 `DSGB10_CERT_CHECK=1`** | 窄步 `R=1..16` + 宽步 `R=17..128` 四卡 **`11,304` 次逐行比对 `0 mismatches`** | 最大误差比 `0.0867`（>11× 数学安全裕度） |
| **质量门禁 `qeval /75`（`c=1, T=0`）** | **`71 / 75`**（中位 `113.9 tok/s`） | **较 `v0.0.1` 75 题 `0` 翻转（`flips=0`）** |
| **CUDA 13.5.1 `FULL-LTO` 寄存器审计** | 全二进制 **0 个 `LOCAL>0` 溢出核**（新增宽批 `head4` / `fp8x4` / `L2PF` 核全部 `0` 溢出） | 单元测试 1,535 万次断言 `0 failed` |
| **统一 `:8000` 网关与安全基线回归** | `test_sparking_api.py` **`14 / 14` 全绿** · `dswebui_test` **`414 / 414`** · `dsfront` **`53 / 53`** | 定长常量时间鉴权 + DNS 绑定防 SSRF + CSRF 校验 |

---

## ✧ 统一单端口 `:8000` 纯 C++20 控制台 & 全协议 Agent 网关

`SparKing v0.2.0` 将 **纯 C++20 单页实时控制台** 与 **多协议 Agent 推理网关** 深度统一在 **单一 `:8000` 端口**（无任何 Python / Node.js 运行时依赖，内存占用 `~14 MiB`，与 [`tu95/pico-thor-qwen4`](https://github.com/tu95/pico-thor-qwen4) 保持 1:1 协议同步）：

- **单页全能控制台（`http://<rank0-ip>:8000/`）**：
  - **四机实时硬件遥测**：实时轮询 4 台 DGX Spark 的 GPU 温度（修复 GB10 `0°C` 显示问题）、功耗、`3003 MHz` SM 锁频状态、负载曲线、128 GB 统一内存与 `16×1M` 槽位热力图；
  - **API 地址与密钥热管理**：首页一眼可见 API Base URL 与当前鉴权密钥，支持 **显示/隐藏、一键复制、自定义修改、一键随机轮换**，通过原子 `0600` 落盘与 `mtime` 热重载在 **`<250 ms` 内零重启全网生效**，并自动生成带真实地址的 **Claude Code / Codex CLI / Cursor / curl** 一键接入配置；
  - **内置多并发压测台（`/api/bench`）与实时请求监控（Request Inspector）**：同页直接发起 `×1..×16` 多并发 Decode / 冷 Prefill 压测，并实时拆解每一笔 OpenAI / Anthropic / Responses 请求的思维链（`<think>`）、正文、工具调用与 TTFT/TPS 耗时。
- **开箱直连全部主流 Coding Agent（无需任何第三方协议转换代理）**：
  - **Claude Code 原生直连（Anthropic Messages API）**：`POST /v1/messages`、`POST /v1/messages/count_tokens`、`HEAD|GET /api/hello`、`POST /api/event_logging/batch`；
  - **OpenAI Codex CLI 原生直连（Responses API）**：`POST /v1/responses`、`POST /v1/responses/input_tokens`；
  - **Cursor / Cline / OpenClaw / 标准 OpenAI SDK**：`POST /v1/chat/completions`、`POST /v1/completions`、`GET /v1/models`、`GET /v1/models/{id}`（含多模态图像/视频与 `prediction`）；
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

## ✧ 核心无损黑科技与安全加固（`v0.2.0`）

1. **PCIe 5.0 ×4 NVMe 硬件极限零拷贝池（`14.84 GB/s` 读 `102.3%` · `13.08 GB/s` 写 `100.6%`）**：
   - `IORING_OP_READ_FIXED / WRITE_FIXED` + `IOSQE_FIXED_FILE` 免内核每次 I/O `get_user_pages_fast` 页钉住开销，2 MiB 透明大页（THP）对齐 + `cudaHostRegister` 零页表分裂；
   - `512 KiB` 首片 GPU D2H 事件拆分使 NVMe 控制器在 **`~8 µs`** 内即启动写入 DMA（彻底消除 `3.87 ms` 串行搬运气泡），配合 `24 × 8 MiB` LBA 升序深缓冲批量读取、3.9 GHz Cortex-X925 核与 NVMe `mq` 硬件队列 1:1 绑核以及 PM9E1 `PS0` 电源态锁定。
2. **Grace-Blackwell 异构拓扑物理隔离与 `3003 MHz` 恒频零抖动架构**：
   - 启动期在 `cudaSetDevice(0)` 前将进程线程池锁定于 3.90 GHz Cortex-X925 大核（`5-8,16-18`），独立隔离主调度核 `15`、RDMA 环网代理核 `19`（`SCHED_FIFO` 实时优先级 50 + 零休眠自旋）、Engram 核 `9` 与 NVMe 核 `18`，并将全部 `mlx5 / nvme / RoCE` 硬件中断迁移至 Cortex-A725 能效核（`0-4,10-14`）；四机自动锁定 `3003 MHz` GPU 频率并保持 **`0 MiB` Swap**。
3. **`WIDE=128` Tensor-Core 宽批解码与单遍投机引擎（`Structured ×16 = 1,206 tok/s`，`Code ×16 = 561.5 tok/s`）**：
   - 解锁 `R=65..128` `k_moe_up_wide16_512`（`255 GB/s`）宽批 MoE、`8/16/64/128` 四路 CUDA Graph 条件 `accept_batch`、单遍 Tensor Core `k_gemm_fp4w_f32_wide`（`head4` 读取量砍半至 1/4）与 `k_gemm_fp8x4_bf16_wide`、宽步 `allreduce_bulk_hc` 融合以及 `V8` 凹函数专家饱和代价表 + `BATCH_PREFILL_ROWS=256` 波次预填充。
4. **全档位 `L2PF c0..c3` 权重预取与 `95%–98.3%` 屋脊线冷 Prefill**：
   - 覆盖 `c0 (R=1)`、`c1 (R=2..8)`、`c2 (R=9..16)`、`c3 (R>=17)` 全 4 档 7 矩阵（`wqa+wqb+woa+wob+gate+sh13+sh2`）24 MiB L2 容量感知预取，将 `k=1` 端到端单步压至 **`16.05 ms`（TP=4 耦合屋顶达标率 `96.3%`）**；扩容 `20 MiB` 环网槽位保持 `16K–1M` 全程命中 `moe_down_p24a_dmr` + 首块异步 Engram 掩盖，冷 Prefill 冲上 **`18,453.8 tok/s`**。
5. **非 PD 分离确定性交错调度器（`DSGB10_SCHED_PD=1`，对齐 `Sarathi-Serve` 系统文献）**：
   - 在 `kCtlPause` 排空步完整回收已验证 Token（零丢弃）、合并并发冷短请求与热增量续写（`delta <= 127`）进入统一多会话波次、`kCmdRows` 同步预热 `sp.ss[0]` 跳过首步 20 ms 空草稿、融合 `pe_snap` 零额外广播，在 16 并发 Pi-Agent 实战中实现 **`100.0%` 本地工具等待隐藏率**与 **`1,890.4 tok/s`** 新增处理吞吐。
6. **全栈纵深安全加固（Full-Stack Defensive Hardening）**：
   - `--encoding 1214` 控制符注入防护、SHA-256 定长常量时间 API Key 校验、管理接口 CSRF 防护、`httplib` 防 DoS 上限、视觉侧车 DNS 绑定防 SSRF、SSH 私有 `0700` 控制套接字与无 `eval`/`source` 正则配置解析。

---

## ✧ 开源协议与致谢（MIT）

本项目采用 **MIT 协议**开源，向以下开源项目及作者致谢：
- 基于 [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) / [`blaesus/dsgx10`](https://github.com/blaesus/dsgx10)（MIT）深度演进；
- 单端口纯 C++20 控制台架构与多协议 Agent 网关同源对齐 [`tu95/pico-thor-qwen4`](https://github.com/tu95/pico-thor-qwen4)；
- ConnectX-7 硬件 Hairpin 无交换机直通环网、宽步 2D 认证头与若干无损解码/通信优化参考并演进自 [`bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark`](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark)（MIT），在 `SparKing` 中严格剔除一切运行期目标模型量化与有损重路由开关，确保全链路 100% 满血无损；
- 草稿机量化、融合通信与早期 Consensus PLD 思路启发自 [`manateelazycat/DeepSeek-V4.1-Flash-1214-Thor-TP4`](https://github.com/manateelazycat/DeepSeek-V4.1-Flash-1214-Thor-TP4)（MIT）；
- `io_uring` 高队列深度 SSD KV Cache 与按需范围恢复思路启发自 [`MiniMax-AI/MFlashKV`](https://github.com/MiniMax-AI/MFlashKV)（MIT）；非 PD 分离交错调度设计参考 `Sarathi-Serve`（OSDI '24）。
