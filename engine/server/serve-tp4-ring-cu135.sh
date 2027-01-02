#!/usr/bin/env bash
set -euo pipefail

# Production launcher for sparking v0.4.1 on 4x DGX Spark (switchless 200G ConnectX-7 TP=4 ring)
# sparking: Fastest Switchless 4x NVIDIA DGX Spark Inference Engine
# 100% full-precision target model (zero extra weight quantization, zero lossy routing/pruning, ENABLE_OEA=0 by default).
# Built with CUDA 13.5.1 + FULL LTO + Native W73 16U4_ALIGN16B MoE + Branchless PTX FP8H-P2144 & Lossless BF16X Gate +
# WS128 TMA Prefill + Per-Op Asymmetric Hybrid Switchless Ring (CX-7 Hairpin + Dynamic RoCE GID + PCIe RO MR) +
# Wide Certified Head (R=1..16) + 1214 Confidence MLP + S3-FIFO Engram + High-QD io_uring SSD KV Pool.
# Works seamlessly from either a git checkout (engine/server/) or an extracted release tarball (scripts/).
# Usage:
#   ./serve-tp4-ring-cu135.sh start|stop|restart|status
# Optional env overrides:
#   CKPT=/path/to/DeepSeek-V4.1-Flash-1214   MODEL_NAME=deepseek-v4.1-flash-1214
#   DSGB10_ENCODING=1214 (1214|1017|v4.1)    MAX_TOKENS=262144
#   DSGB10_CUDA_LIB=/path/to/cuda135/compat:/path/to/cuda135/lib64
#   ENGRAM_PREFAULT=1 (commit 4 GiB Engram cache at start)
#   ENABLE_OEA=0 (default 0: 100% strictly lossless at all concurrencies; set 1 only to opt into batch MoE re-routing)   ENABLE_VISION=1
#   ENABLE_HAIRPIN=auto (auto|1|0: auto-enables Per-Op Asymmetric Hybrid Ring when cx7_tx_tag is active)   STRICT_BF16_WOA=0 (set 1 for BF16 prefill wo_a)
#   DSGB10_LOCK_CLOCKS=1  DSGB10_GPU_CLOCK=3003  DSGB10_TUNE_IRQS=1  DSGB10_IRQ_CPUS=0-4,10-14
#   DSGB10_PROXY_SPIN=1   DSGB10_PROXY_BACKOFF_MS=0   DSGB10_NO_AFFINITY=0

ACTION="${1:-status}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -f "$SCRIPT_DIR/service.sh" ] && [ -d "$SCRIPT_DIR/../bin" ]; then
  # Extracted prebuilt release bundle layout: <bundle>/scripts/serve-tp4-ring-cu135.sh
  BUNDLE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
  WORK_DIR="${WORK_DIR:-$BUNDLE_DIR}"
  SERVICE_SH="$SCRIPT_DIR/service.sh"
  DEFAULT_BIN="$BUNDLE_DIR/bin/dsgb10_rank"
  DEFAULT_FRONT_BIN="$BUNDLE_DIR/bin/dsfront"
  DEFAULT_CF_MLP="$BUNDLE_DIR/tools/stack4/cfmlp_1214_w58_b15.bin"
  [ -f "$DEFAULT_CF_MLP" ] || DEFAULT_CF_MLP="$BUNDLE_DIR/tools/stack4/cfmlp_cml.bin"
else
  # Git checkout layout: <repo>/engine/server/serve-tp4-ring-cu135.sh
  WORK_DIR="${WORK_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
  SERVICE_SH="$WORK_DIR/engine/server/service.sh"
  DEFAULT_BIN="$WORK_DIR/engine/build/server/dsgb10_rank"
  DEFAULT_FRONT_BIN="$WORK_DIR/frontend/target/release/dsfront"
  DEFAULT_CF_MLP="$WORK_DIR/tools/stack4/cfmlp_1214_w58_b15.bin"
  [ -f "$DEFAULT_CF_MLP" ] || DEFAULT_CF_MLP="$WORK_DIR/tools/stack4/cfmlp_cml.bin"
fi

if [ -z "${CKPT:-}" ] && [ "$ACTION" != "tune" ]; then
  for cand in \
    "$HOME/dsgb10/weights" \
    "$HOME/models/DeepSeek-V4.1-Flash-1214-FP8" \
    "$HOME/models/DeepSeek-V4.1-Flash-1214" \
    "$HOME"/models/DeepSeek-V4.1-Flash* \
    /srv/models/DeepSeek-V4.1-Flash-1214 \
    /srv/models/DeepSeek-V4.1-Flash* \
    "$HOME/dsv41-model"; do
    if [ -f "$cand/tokenizer.json" ]; then
      CKPT="$cand"
      break
    fi
  done
fi

if [ "$ACTION" != "tune" ] && { [ -z "${CKPT:-}" ] || [ ! -f "$CKPT/tokenizer.json" ]; }; then
  echo "Error: set CKPT=/path/to/checkpoint (containing tokenizer.json)" >&2
  exit 2
fi

export DSGB10_LOCK_CLOCKS="${DSGB10_LOCK_CLOCKS:-1}"
export DSGB10_GPU_CLOCK="${DSGB10_GPU_CLOCK:-3003}"
export DSGB10_TUNE_IRQS="${DSGB10_TUNE_IRQS:-1}"
export DSGB10_IRQ_CPUS="${DSGB10_IRQ_CPUS:-0-4,10-14}"
export DSGB10_FSTRIM="${DSGB10_FSTRIM:-1}"
export DSGB10_SPILL_CPUS="${DSGB10_SPILL_CPUS:-18}"
export DSGB10_PROXY_SPIN="${DSGB10_PROXY_SPIN:-1}"
if [ "$DSGB10_PROXY_SPIN" = "0" ]; then
  export DSGB10_PROXY_BACKOFF_MS="${DSGB10_PROXY_BACKOFF_MS:-1000}"
else
  export DSGB10_PROXY_BACKOFF_MS="${DSGB10_PROXY_BACKOFF_MS:-0}"
fi

# Idempotent GB10 node tuning (executed locally here on start|restart|tune, and across all 4 ranks in
# service.sh start_engine() via fleet.conf's FLEET_WORKERS before launching dsgb10_rank).
tune_gb10_node() {
  if [ "${DSGB10_LOCK_CLOCKS:-1}" = "1" ]; then
    sudo -n nvidia-smi -pm 1 >/dev/null 2>&1 || true
    sudo -n nvidia-smi -lgc "${DSGB10_GPU_CLOCK:-3003},${DSGB10_GPU_CLOCK:-3003}" >/dev/null 2>&1 || true
    sudo -n sh -c 'for f in /sys/class/nvme/nvme*/power/pm_qos_latency_tolerance_us; do [ -f "$f" ] && printf "0\n" > "$f" 2>/dev/null || true; done' >/dev/null 2>&1 || true
  fi
  if [ "${DSGB10_TUNE_IRQS:-1}" = "1" ] && [ "$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 0)" -ge 20 ]; then
    sudo -n sysctl -qw kernel.sched_rt_runtime_us=-1 >/dev/null 2>&1 || true
    sudo -n sh -s -- "${DSGB10_IRQ_CPUS:-0-4,10-14}" >/dev/null 2>&1 <<'IRQEOF' || true
cpus=$1
for irq in $(awk '/(mlx5|nvme|eth[0-9]|en[Pp0-9o]|roce)/ { sub(/:/, "", $1); if ($1 ~ /^[0-9]+$/) print $1 }' /proc/interrupts); do
  [ -f "/proc/irq/$irq/smp_affinity_list" ] && printf '%s\n' "$cpus" > "/proc/irq/$irq/smp_affinity_list" 2>/dev/null || true
done
IRQEOF
  fi
}

if [ "$ACTION" = "tune" ]; then
  tune_gb10_node
  if [ "${DSGB10_FSTRIM:-1}" = "1" ]; then
    sudo -n fstrim -a >/dev/null 2>&1 || sudo -n fstrim / >/dev/null 2>&1 || true
  fi
  exit 0
fi
if [ "${DSGB10_MOCK:-0}" != "1" ] && { [ "$ACTION" = "start" ] || [ "$ACTION" = "restart" ]; }; then
  tune_gb10_node
fi

MODEL_NAME="${MODEL_NAME:-deepseek-v4.1-flash}"
DSGB10_ENCODING="${DSGB10_ENCODING:-1214}"
MAX_TOKENS="${MAX_TOKENS:-262144}"
DISK_GIB="${DISK_GIB:-128}"
export FLEET="${FLEET:-$HOME/dsgb10/fleet.conf}"
export DSGB10_HOME="${DSGB10_HOME:-$HOME/dsgb10/service}"
export DSGB10_KEY_FILE="${DSGB10_KEY_FILE:-$HOME/dsgb10/api-key}"
export DSGB10_PD_POLICY_FILE="${DSGB10_PD_POLICY_FILE:-$HOME/dsgb10/pd-policy.conf}"
export DSGB10_CANCEL_KEEP_MIN_TOK="${DSGB10_CANCEL_KEEP_MIN_TOK:-16384}"
export DSGB10_SSE_DATA_KEEPALIVE_S="${DSGB10_SSE_DATA_KEEPALIVE_S:-15}"
export DSGB10_ADDR="${DSGB10_ADDR:-127.0.0.1}"
export KEEP_GIB="${KEEP_GIB:-12}"
export DSGB10_KEEP_GIB="${DSGB10_KEEP_GIB:-$KEEP_GIB}"
export DSGB10_PORT="${DSGB10_PORT:-8888}"
export DSGB10_PROD=1
export DSGB10_BIN="${DSGB10_BIN:-$DEFAULT_BIN}"
export DSGB10_FRONT_BIN="${DSGB10_FRONT_BIN:-$DEFAULT_FRONT_BIN}"

CF_MLP_PATH="${DSGB10_CF_MLP:-}"
if [ -z "$CF_MLP_PATH" ]; then
  if [ -f "$HOME/dsgb10/cfmlp_1214_w58_b15.bin" ]; then
    CF_MLP_PATH="$HOME/dsgb10/cfmlp_1214_w58_b15.bin"
  elif [ -f "$DEFAULT_CF_MLP" ]; then
    CF_MLP_PATH="$DEFAULT_CF_MLP"
  else
    CF_MLP_PATH="$HOME/dsgb10/cfmlp_cml.bin"
  fi
fi

CUDA_LIB_ARGS=""
if [ -n "${DSGB10_CUDA_LIB:-}" ]; then
  export LD_LIBRARY_PATH="${DSGB10_CUDA_LIB}:${LD_LIBRARY_PATH:-}"
  CUDA_LIB_ARGS="--setenv LD_LIBRARY_PATH=${DSGB10_CUDA_LIB}"
elif [ -d "$HOME/cuda135/compat" ]; then
  export LD_LIBRARY_PATH="$HOME/cuda135/compat:$HOME/cuda135/lib64:${LD_LIBRARY_PATH:-}"
  CUDA_LIB_ARGS="--setenv LD_LIBRARY_PATH=$HOME/cuda135/compat:$HOME/cuda135/lib64"
fi

OEA_ARGS=""
if [ "${ENABLE_OEA:-0}" = "1" ]; then
  OEA_ARGS="--setenv DSGB10_OEA=4,16,9"
fi

# Per-Op Asymmetric Hybrid Switchless Ring (auto-enabled when ConnectX-7 hardware hairpin daemon is active;
# falls back cleanly to 16-slice cut-through ring when hairpin is not installed).
HAIRPIN_MODE="${ENABLE_HAIRPIN:-auto}"
HAIRPIN_ON=0
if [ "$HAIRPIN_MODE" = "1" ]; then
  HAIRPIN_ON=1
elif [ "$HAIRPIN_MODE" = "auto" ]; then
  cx7_pid="$(cat /run/cx7_tx_tag.pid 2>/dev/null || true)"
  if { [ -n "$cx7_pid" ] && [ -d "/proc/$cx7_pid" ]; } || pgrep -x cx7_tx_tag >/dev/null 2>&1; then
    HAIRPIN_ON=1
  fi
fi
if [ "$HAIRPIN_ON" = "1" ]; then
  RING_HYBRID_ARGS="--setenv DSGB10_RING_DIRECT=3 --setenv DSGB10_RING_RSBAL=1 --setenv DSGB10_RING_DIRECT_MAX=1048576 --setenv DSGB10_RING_RO=2"
else
  RING_HYBRID_ARGS="--setenv DSGB10_RING_DIRECT=0 --setenv DSGB10_RING_RO=0"
fi

# Prefill wo_a activation format: 0 = MXFP8 (same as wq_a/wq_b/wo_b; 0 flips on qeval /75, 16K cold prefill);
# set STRICT_BF16_WOA=1 to force BF16 activations on Prefill wo_a too.
if [ "${STRICT_BF16_WOA:-0}" = "1" ]; then
  PF_WOA_ARGS="--setenv DSGB10_PF_WOA_FP8=0"
else
  PF_WOA_ARGS="--setenv DSGB10_PF_WOA_FP8=1"
fi

PREFAULT_ARGS=""
if [ "${ENGRAM_PREFAULT:-0}" = "1" ]; then
  PREFAULT_ARGS="--engram-prefault"
fi

VISION_ARGS=""
if [ "${ENABLE_VISION:-1}" = "1" ]; then
  VISION_ARGS="--vision-addr 127.0.0.1:18950 --max-image-rows-in-flight 40000"
fi

MEM_ARGS="--store-min-avail-gib ${DSGB10_STORE_MIN_AVAIL_GIB:-1.5}"
[ -n "${DSGB10_SESSION_GIB:-}" ] && MEM_ARGS="${MEM_ARGS} --session-gib ${DSGB10_SESSION_GIB}"
[ -n "${DSGB10_SESSION_MARGIN_GIB:-}" ] && MEM_ARGS="${MEM_ARGS} --session-margin-gib ${DSGB10_SESSION_MARGIN_GIB}"
[ -n "${DSGB10_ENGRAM_CACHE_MIB:-}" ] && MEM_ARGS="${MEM_ARGS} --engram-cache-mib ${DSGB10_ENGRAM_CACHE_MIB}"

TOPO_ARGS="--setenv DSGB10_PROXY_SPIN=${DSGB10_PROXY_SPIN} --setenv DSGB10_PROXY_BACKOFF_MS=${DSGB10_PROXY_BACKOFF_MS} --setenv DSGB10_SPILL_CPUS=${DSGB10_SPILL_CPUS}"
[ -n "${DSGB10_NO_AFFINITY:-}" ] && TOPO_ARGS="${TOPO_ARGS} --setenv DSGB10_NO_AFFINITY=${DSGB10_NO_AFFINITY}"
[ -n "${DSGB10_PROXY_CPU:-}" ] && TOPO_ARGS="${TOPO_ARGS} --setenv DSGB10_PROXY_CPU=${DSGB10_PROXY_CPU}"
[ -n "${DSGB10_MAIN_CPU:-}" ] && TOPO_ARGS="${TOPO_ARGS} --setenv DSGB10_MAIN_CPU=${DSGB10_MAIN_CPU}"
[ -n "${DSGB10_ENGRAM_CPU:-}" ] && TOPO_ARGS="${TOPO_ARGS} --setenv DSGB10_ENGRAM_CPU=${DSGB10_ENGRAM_CPU}"
[ -n "${DSGB10_ENGRAM_KEEPALIVE_MS:-}" ] && TOPO_ARGS="${TOPO_ARGS} --setenv DSGB10_ENGRAM_KEEPALIVE_MS=${DSGB10_ENGRAM_KEEPALIVE_MS}"

L2PF_ARGS=""
[ -n "${DSGB10_L2PF:-}" ] && L2PF_ARGS="--setenv DSGB10_L2PF=${DSGB10_L2PF}"

export DSGB10_ENGINE_ARGS="--max-ctx 1048576 --slots ${DSGB10_SLOTS:-16} --big-slots ${DSGB10_BIG_SLOTS:-16} --disk-gib ${DISK_GIB} --keep-days 14 \
  --prefill-rows ${DSGB10_PREFILL_ROWS:-32768} --snap-every 1024 --ring-cap ${DSGB10_RING_CAP:-33554432} ${PREFAULT_ARGS} ${MEM_ARGS} \
  ${CUDA_LIB_ARGS} ${TOPO_ARGS} ${L2PF_ARGS} \
  --setenv DSGB10_UCLAMP_MIN=1024 \
  --setenv DSGB10_BUDGET=1 --setenv DSGB10_END_EARLY=1 ${OEA_ARGS} \
  --setenv DSGB10_MOE_W73=1 --setenv DSGB10_W73_W2_TMP_BF16=0 --setenv DSGB10_W73_W2_COLD_W=1 --setenv DSGB10_W73_FUSE_HC_POST=0 \
  --setenv DSGB10_PF_FP8_WS128=1 --setenv DSGB10_PF_FP8_AG_OVERLAP=2 \
  --setenv DSGB10_PF_KV_AG_FP8=1 --setenv DSGB10_PF_IDX_PREP_OV=1 --setenv DSGB10_PF_ENG_AG_OV=1 --setenv DSGB10_PF_ENG_GEMM_OV=0 \
  --setenv DSGB10_PF_TUNE=hc,small,down --setenv DSGB10_PF_DP=1 --setenv DSGB10_PF_SH=1 \
  --setenv DSGB10_PF_TMA=-1 --setenv DSGB10_PF_MOE_TMA=-1 \
  --setenv DSGB10_PF_ATTN32=1 --setenv DSGB10_PF_ATTN_HAD=0 ${PF_WOA_ARGS} \
  --setenv DSGB10_PF_MHC_PARTS=1 --setenv DSGB10_PF_MHC_R=16 \
  --setenv DSGB10_PF_MOE_AT=20 --setenv DSGB10_PF_MOE_DET=1 --setenv DSGB10_PF_RSB=16,8,8 \
  --setenv DSGB10_PF_AG_SPLIT=1 --setenv DSGB10_PF_AG_CHUNK=8388608 --setenv DSGB10_PF_AG_SLICES=4 --setenv DSGB10_PF_ZERO_ON_CONSUME=0 \
  --setenv DSGB10_PF_IDX_PRUNE=1 --setenv DSGB10_PF_IDX_NTHRESH=131072 --setenv DSGB10_PF_IDX_MODE=2 \
  --setenv DSGB10_CED_MIN_SKIP=0 --setenv DSGB10_CED_PYRAMID=0 \
  ${RING_HYBRID_ARGS} \
  --setenv DSGB10_ENGRAM_PREFETCH=1 --setenv DSGB10_ENGRAM_S3FIFO=1 --setenv DSGB10_ENGRAM_HOT_MIB=1536 --setenv DSGB10_ENGRAM_QD=512 --setenv DSGB10_ENGRAM_STREAM_SCAN=1 \
  --setenv DSGB10_SPILL_PEER_RAM=1 --setenv DSGB10_SPILL_PEER_MIB=512 \
  --setenv DSGB10_FUSED_AR_MHC=1 --setenv DSGB10_FUSED_AR_MHC_WIDE=0 --setenv DSGB10_KV_L2_PREFETCH=1 \
  --setenv DSGB10_PD_POLICY_FILE=${DSGB10_PD_POLICY_FILE} --setenv DSGB10_PF_YIELD_CHUNK=${DSGB10_PF_YIELD_CHUNK:-16384} --setenv DSGB10_PF_YIELD_STEPS=${DSGB10_PF_YIELD_STEPS:-2} --setenv DSGB10_PF_YIELD_ADMIT_MAX_TOK=${DSGB10_PF_YIELD_ADMIT_MAX_TOK:-4096} --setenv DSGB10_CANCEL_KEEP_MIN_TOK=${DSGB10_CANCEL_KEEP_MIN_TOK} \
  --setenv DSGB10_BATCH_PREFILL=4096,2 --setenv DSGB10_BATCH_PREFILL_MAXLEN=4096 --setenv DSGB10_BATCH_PREFILL_WAIT_MS=6,4,20 --setenv DSGB10_BATCH_PREFILL_MINTOK=128 \
  --setenv DSGB10_DRAFT1=4 --setenv DSGB10_WIDE=${DSGB10_WIDE:-896} --setenv DSGB10_WIDE_S=6 --setenv DSGB10_WIDE_THRESH=0.10 \
  --setenv DSGB10_WIDE_ROWS_MAXR=64 --setenv DSGB10_WIDE_ROWS_BITS=79 --setenv DSGB10_PF_FP8_BM32_MAXM=64 \
  --setenv DSGB10_WIDE_MOE_BM=auto --setenv DSGB10_WIDE_SH=1 --setenv DSGB10_WIDE_AR=2 --setenv DSGB10_WIDE_PINGPONG=0 \
  --setenv DSGB10_WIDE_PIPE=4 --setenv DSGB10_WIDE_ATTN_PIPE=2 --setenv DSGB10_WIDE_PIPE_BLOCKS=12 --setenv DSGB10_WIDE_PIPE_MIN=64 --setenv DSGB10_WIDE_ATTN_PIPE_MIN=64 \
  --setenv DSGB10_DRAFT_FP4=127 --draft-head4 --draft-markov8 --setenv DSGB10_HEAD4_C1=1 --setenv DSGB10_DRAFT_HEAD4_K128=1 --setenv DSGB10_DRAFT_ASYNC_MH=1 \
  --setenv DSGB10_CF_MLP=${CF_MLP_PATH} --setenv DSGB10_CF_ALPHA=1.0 --setenv DSGB10_CF_MLP_BATCH=1 \
  --setenv DSGB10_GCOUPLE_CF=0.835,-0.044 --setenv DSGB10_GCOUPLE_CFB=1.0,0.0 --setenv DSGB10_CF_TAIL=0.355,0.473 \
  --setenv DSGB10_CERT=2 --setenv DSGB10_WIDE_CERT=1 --setenv DSGB10_HEADG=2 --setenv DSGB10_HEAD_GEMM=1 \
  --setenv DSGB10_GSAMPLE=1 --setenv DSGB10_GCOUPLE=0.8 --setenv DSGB10_GATE_SEP=1 \
  --setenv DSGB10_DRAFT_MAX=7 --setenv DSGB10_DRAFT_MAXB=7 --setenv DSGB10_DRAFT_WIDE_ND=8:5,176:4,224:3 --setenv DSGB10_DRAFT_DYN=2 \
  --spec-gate ratio --spec-row-ms 17.50,20.30,23.20,25.90,28.40,30.80,33.20,36.20 \
  --setenv DSGB10_WIDE_COST=19.0,2.53,68.4,0.483,320,0.205,0.030 \
  --setenv DSGB10_THINK_EXACT=7 --setenv DSGB10_DSML_EXACT=1 --setenv DSGB10_THINK_EXACT_WIDE_MAXR=0 --setenv DSGB10_REUSE_EXACT=1 \
  --setenv DSGB10_EXACT_SOLO=136 --setenv DSGB10_NORM_EXACT=1 --setenv DSGB10_WIDE_EXACT=95 --setenv DSGB10_WIDE_EXACT_MT=2 \
  --setenv DSGB10_COPY=1 --setenv DSGB10_COPY_SELF=1 --setenv DSGB10_COPY_SAM=1 --setenv DSGB10_COPY_ROWS=64 --setenv DSGB10_COPY_SHARED=160 --setenv DSGB10_COPY_N0=31 --setenv DSGB10_COPY_RESET=1 --setenv DSGB10_COPY_MODE=1 --setenv DSGB10_COPY_MATCH=6 --setenv DSGB10_COPY_ENTER=10 --setenv DSGB10_COPY_SW=1 --setenv DSGB10_COPY_DELTA=1 --setenv DSGB10_COPY_SHARED_MATCH=5 --setenv DSGB10_COPY_SHARED_MODE=0 --setenv DSGB10_COPY_SHARED_N0=16 \
  --setenv DSGB10_DEC_FP4=0 --setenv DSGB10_DEC_FP4_SKIP=0 --setenv DSGB10_DEC_GATE=0 --setenv DSGB10_WIDE_FP4=0 \
  --setenv DSGB10_FP4_MSE=0 --setenv DSGB10_DEC_HADAMARD=0 --setenv DSGB10_FP8X=1 --setenv DSGB10_GATE_BF16X=1 --setenv DSGB10_L2_PIN=0 \
  --setenv DSGB10_PF_DENSE_FP4=0 --setenv DSGB10_PF_MOE_FP4=0 --setenv DSGB10_PF_DOWN_REG_FP8=0 \
  --setenv DSGB10_PF_MOE_AT_BF16=0 --setenv DSGB10_PF_MOE_BF16RS=0 --setenv DSGB10_WIDE_BF16RS=0 --setenv DSGB10_WIDE_WOA_FP8=0 \
  --setenv DSGB10_ECOSPEC=0 --setenv DSGB10_OEA_CONF_EXACT=0 --setenv DSGB10_STRUCT_EXACT=0 \
  ${EXTRA_ENGINE_ARGS:-}"

export DSGB10_FRONT_ARGS="--tokenizer ${CKPT}/tokenizer.json \
  --encoding ${DSGB10_ENCODING} \
  --max-tokens ${MAX_TOKENS} \
  --model-name ${MODEL_NAME} \
  --max-body-mb 128 --prediction ${VISION_ARGS}"

cd "$WORK_DIR"
exec "$SERVICE_SH" "$ACTION"
