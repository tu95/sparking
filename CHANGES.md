# Changelog — `SparKing` (`tu95/sparking`)

> **SparKing — 专注最快的无交换机方案的 DGX Spark 推理引擎**

Fork of [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) (upstream [`blaesus/dsgx10`](https://github.com/blaesus/dsgx10), MIT), with unified single-port `:8000` pure C++20 console & multi-protocol Agent gateway synchronized 1:1 with [`tu95/pico-thor-qwen4`](https://github.com/tu95/pico-thor-qwen4), plus lossless switchless RDMA and decode/drafter innovations adapted and verified from [`bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark`](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark) (MIT), [`manateelazycat/DeepSeek-V4.1-Flash-1214-Thor-TP4`](https://github.com/manateelazycat/DeepSeek-V4.1-Flash-1214-Thor-TP4) (MIT), and [`MiniMax-AI/MFlashKV`](https://github.com/MiniMax-AI/MFlashKV) (MIT). All engine, frontend, and Web UI sources live under `ds41f-4xgx10-switchless/`.

---

## v0.1.0 (2026-12-19) — Project Renamed to `SparKing` · Unified `:8000` Pure C++20 Console & Agent Gateway · Hardware Hairpin Switchless Ring · Roofline Lossless Prefill & Wide Speculative Decode

Official rename from `tu95-dgx-ds4.1` to **`SparKing`** (**专注最快的无交换机方案的 DGX Spark 推理引擎**). Consolidates unified single-port (`:8000`) pure C++20 single-page console & multi-protocol Agent gateway, full-stack security hardening, ConnectX-7 hardware ASIC hairpin RDMA, rewritten Blackwell `sm_121a` encoder attention & multi-rank `wo_a` GEMMs, 64/128-row Tensor-Core batch DSpark acceptance, Wide 2D Certified LM Head (`R=17..128`), 20K Dual-Window Agentic PLD v13 (`PLD_BATCH=1`), and compact adaptive 2-branch DDTree (`DDTREE=3`) — while preserving **100% full-precision target execution (`ENABLE_OEA=0`, `RELAX=0`, `DEC_FP4=0`, `PF_DENSE_FP4=0`, `PF_MOE_FP4=0`, `WIDE_WOA_FP8=0`)**.

### Verified 100% Full-Precision Benchmarks (4× DGX Spark Switchless 200G Ring, `ENABLE_OEA=0`, `RELAX=0`, CUDA 13.5.1 `FULL-LTO`)
- **Hardware Physical Roofline Attainment**:
  - Cold Prefill (`4K–128K` `17,525–18,103 tok/s`; `1M` `16,204 tok/s` in `60.70 s`): **`92.8% – 96.4%`** of 4× GB10 full-precision Tensor Core roofline (`0` spill kernels).
  - Decode `k=1` Memory Bandwidth: **`96.0% – 99.5%`** kernel streaming ceiling (`236.8 GB/s/node`), **`82.1%`** end-to-end system bandwidth (`59.1 tok/s`); 100% lossless speculation achieves **`2.93×`** (`c=1 Code 210.8 tok/s`, `2,772 GB/s` effective) to **`12.47×`** (`c=16 Structured 898.0 tok/s`, `11,809 GB/s` effective) over the single-step physical DRAM bandwidth wall.
  - 200G ConnectX-7 Switchless Ring: **`98.0%`** physical line rate (`196.0 Gb/s` / `24.5 GB/s`, `~99.5%` RoCEv2 payload ceiling) + **`2.30 µs`** 2-hop ASIC Hairpin (`0` CPU packets); PCIe 5.0 ×4 (`32.0 GT/s × 4`, Samsung PM9E1) `io_uring QD=32` NVMe KV pool: **`85.3%`** read (`12.37 GB/s/disk`, **`~49.5 GB/s`** 4-node aggregate) & **`77.5%`** write (`10.08 GB/s/disk`, **`~40.3 GB/s`** 4-node aggregate).
- **16-Concurrency Quality & Throughput Suite (vs MiaAI-Lab `1214 v1.6` Switched Baseline)**:
  - `bench.py distinct 16` (`512 tok, T=0`, 3-run median): **`391.6 tok/s`** (`394.9 / 391.6 / 384.6`, **`+21.8%`** vs MiaAI-Lab `321.5 tok/s`).
  - `16c HumanEval` (`164 tasks, thinking=off, 512 tok, T=0`): **`95.73% (157/164)` @ `219.9 tok/s` (`65.6 s`)** (**`+11.0%`** faster than MiaAI-Lab `95.7% @ 198.1 tok/s / 73 s`).
  - `16c MATH-500 Level 5` (`134 tasks, thinking=on, 8192 tok, T=0`): **`83.58% (112/134)` @ `318.9 tok/s` (`499.8 s`)** (**`+2.3%`** accuracy & **`+22.1%`** faster than MiaAI-Lab `81.3% @ 261.2 tok/s / 638 s`).
- **MiaAI-Lab `sparkDash` Decode Matrix (`T=0, thinking=off, 256 tok`, `c=1 / c=2 / c=4 / c=8 / c=16`)**:
  - **Code**: **`210.8 / 260.3 / 314.8 / 425.1` (peak `430.9`) `/ 499.7 tok/s`** (`c1` TTFT `114.9 ms`).
  - **Structured**: **`201.2 / 305.3 / 530.0 / 827.9 / 898.0 tok/s`** (`c1` TTFT `23.2 ms`).
  - **JSON**: **`168.7 / 283.1 / 365.8 / 582.3 / 718.9 tok/s`** (`c1` TTFT `26.6 ms`).
  - **Prose**: **`118.8 / 144.6 / 220.8 / 332.4 / 473.3 tok/s`** (`c1` TTFT `25.6 ms`).
- **MiaAI-Lab `1214 v1.6` Decode (`Prose, T=1.0, thinking=on, 400 tok`, `c=1 / 2 / 4 / 8 / 16`)**:
  - **`90.2 / 123.3 / 165.9 / 241.9 / 314.4 tok/s`**.
- **MiaAI-Lab `sparkDash` Cold Prefill Suite (`cached_tokens = 0`, `4K .. 1M`)**:
  - `4K`: **`18,102.8 tok/s`** (`0.33 s`), `8K`: **`17,605.2 tok/s`** (`0.57 s`, `+64.3%` vs MiaAI-Lab `10,717`), `16K`: **`16,344.9 tok/s`** (`1.10 s`), `32K`: **`17,814.4 tok/s`** (`1.94 s`), `64K`: **`17,608.9 tok/s`** (`3.82 s`), `128K`: **`17,525.3 tok/s`** (`7.58 s`), `256K`: **`17,174.6 tok/s`** (`15.37 s`), `512K`: **`16,686.9 tok/s`** (`31.52 s`), `983K (~1M)`: **`16,203.5 tok/s`** (`60.70 s`, `-7.8 s` faster than `v0.0.1`).
- **Agent Tool Call, Multi-Turn & Copy Drafts (`ab_suite_iso`)**:
  - Agent Tool Call JSON: **`335.1 tok/s`** (`8.70 tok/step`, `+11.1%` vs `v0.0.1`, 100% SHA-256 exact).
  - 4-Turn Multi-Turn Agent (`11.3K–12.6K` warm KV): warm TTFT **`104.9–107.9 ms`**, Turn 2 **`190.0 tok/s`**.
  - File Rewrite Copy Drafts (`1K`): **`487.5 tok/s`** (`+10.3%` vs `v0.0.1`).
- **Zero-Loss & Invariant Verification Gates**:
  - `DSGB10_CERT_CHECK=1` across all 4 ranks (solo greedy, solo `T=0.7 p=0.95`, solo thinking, `16u` greedy `16/16`, `16u` sampled `16/16`): **`2,826 rows × 4 ranks = 11,304 checks, 0 mismatches`** (max `|coarse - exact| / bound = 0.0867`).
  - `qeval /75` (`c=1, T=0`): **`71 / 75`** (`med 113.9 tok/s`, **`0` pass↔fail flips** vs `v0.0.1`).
  - `cuobjdump --dump-resource-usage` on `FULL-LTO` `dsgb10_rank`: **`0` kernels with `LOCAL>0`** across the entire binary (`attn_p64_kernel` `126 regs`, `k_gemm_woa_fp8_pq_multi` `98 regs`).
  - Unit & E2E suites: `spec_batch_test` `15,358,040/0`, `phase3b_decode_test` `768/0`, `phase4a_agent_pld_test` `59/59`, `phase4b_ddtree_test` `0 errors`, `dswebui_test` `414/414`, `dsfront` `53/53`, `test_sparking_api.py` `14/14`.

### Key Engineering Additions in `v0.1.0`
1. **Unified Single-Port (`:8000`) Pure C++20 Single-Page Console & Multi-Protocol Agent Gateway (`engine/webui/*`, `web/*`, `frontend/src/agents.rs`, 1:1 synchronized with `tu95/pico-thor-qwen4`)**:
   - Single page (`http://<ip>:8000/`) combining 4-node GPU telemetry, `16×1M` slot heatmap, built-in SSE benchmark runner, live Request Inspector, and zero-restart API Key viewing/editing/1-click rotation (`<250 ms` `mtime` hot-reload).
   - Native zero-proxy support for **Claude Code** (`/v1/messages`, `/v1/messages/count_tokens`, `/api/hello`, `/api/event_logging/batch`), **OpenAI Codex CLI** (`/v1/responses`, `/v1/responses/input_tokens`), **Cursor / OpenClaw** (`/v1/chat/completions`, `/v1/completions`, `/v1/models`), and **SGLang Ops** (`/health_generate`, `/get_model_info`, `/get_server_info`, `/tokenize`, `/detokenize`, `/flush_cache`).
2. **Full-Stack Security Hardening**:
   - Default `--encoding 1214` delimiter injection defense, SHA-256 constant-time length-hiding `ct_eq` API key verification (`Authorization: Bearer` + `x-api-key`), CSRF guards on admin routes, `httplib` header/line DoS caps, DNS-pinned SSRF-hardened `vision_encoder.py`, private `0700` SSH `ControlPath` with `StrictHostKeyChecking=yes`, and regex-parsed `hairpin.conf` / `fleet.conf` (zero shell `source` / `eval`).
3. **Per-Op Asymmetric Hybrid Switchless Ring (`cx7-hairpin.service` + `cx7_tx_tag` + `setup-nic-hairpin.sh`)**:
   - ConnectX-7 `MLX5DV_FLOW_TABLE_TYPE_RDMA_TX` EtherType `0x88b5` tagging + transit ASIC `tc flower skip_sw` 8192-deep hairpin forwarding (`0` software packets); auto-detected by `serve-tp4-ring-cu135.sh` (`ENABLE_HAIRPIN=auto`) with seamless fallback to 16-slice cut-through ring.
4. **Roofline Blackwell `sm_121a` Prefill Kernels (`prefill_attn.cu`, `prefill.cu`, `model/prefill.cu`, `prefill_index.cu`)**:
   - Paired `mma2_f16` `qk_block64` (-50% `qhi` SMEM loads, zero back-to-back HMMA stalls) + 32-bit conflict-free pipelined `pv_block64` inside 64-head `attn_p64_kernel`;
   - Fused 4-segment `run_toa_wqb` + single-launch 4-rank `k_gemm_woa_fp8_pq_multi<64, 128, 32, 32, 4, 2>` (`2 CTAs/SM`, removing 7,200 launches per 1M prefill);
   - DeepSelect `PF_IDX_V2=3` (`eval_row_v3` ping-pong OMMA) + `PF_DOWN_V2=4` + `PF_UP_V2=3` + `PF_ATTN_V32=5` + 16 MiB ring buffer (`--ring-cap 16777216`).
5. **Wide Batch Speculative Decode, Wide 2D Certified Head & Agentic PLD v13 (`spec.cu`, `dspark.cu`, `prep.cu`, `cmd.cpp`, `serve.cpp`)**:
   - Extended `kv_write_sets` (`<=256` rows), Tensor-Core `Draft::accept_batch` (`64`/`128` rows), CUDA Graph `Switch` (`8/16/64`), `BATCH_ACC=1` + `PLD_BATCH=1` + lossless `COPY_SHARED=64`, `WIDE_CERT=1`, `DEC_ATTN_V2=1`, `DEC_CSA2=1`, `FUSED_SNAP=1`, `BATCH_PREFILL_MAX=768`, and `DDTREE=3`.

---

## v0.0.1 (2026-12-17) — Initial Unified Full-Precision Release (formerly `tu95-dgx-ds4.1`)

First unified release consolidating 100% target-lossless Blackwell `sm_121a` Prefill (`13,957–14,828 tok/s`) & Decode (`distinct 8: 294.4 tok/s`, `distinct 16: 363.9 tok/s`, `tool_call: 301.7 tok/s`), `io_uring` NVMe KV Cache (`12.37 GB/s` read / `10.08 GB/s` write), native `1214` support, and multi-node 4-Spark Web UI (`:8000`).
