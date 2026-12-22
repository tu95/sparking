#!/usr/bin/env bash
set -euo pipefail

# SparKing v0.3.0 | Four GB10 nodes | DeepSeek V4.1 Flash 1214 + pinned LoRA.
# Use check before start or restart. The adapter path must be identical on all ranks.
ACTION="${1:-status}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -f "$SCRIPT_DIR/service.sh" ] && [ -d "$SCRIPT_DIR/../bin" ]; then
  # Extracted prebuilt release bundle layout: <bundle>/scripts/serve-tp4-ring-cu135.sh
  BUNDLE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
  WORK_DIR="${WORK_DIR:-$BUNDLE_DIR}"
  SERVICE_SH="$SCRIPT_DIR/service.sh"
  DEFAULT_BIN="$BUNDLE_DIR/bin/dsgb10_rank"
  DEFAULT_FRONT_BIN="$BUNDLE_DIR/bin/dsfront"
  DEFAULT_CF_MLP="$BUNDLE_DIR/tools/stack4/cfmlp_cml.bin"
else
  # Git checkout layout: <repo>/engine/server/serve-tp4-ring-cu135.sh
  WORK_DIR="${WORK_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
  SERVICE_SH="$WORK_DIR/engine/server/service.sh"
  DEFAULT_BIN="$WORK_DIR/engine/build/server/dsgb10_rank"
  DEFAULT_FRONT_BIN="$WORK_DIR/frontend/target/release/dsfront"
  DEFAULT_CF_MLP="$WORK_DIR/tools/stack4/cfmlp_cml.bin"
fi

export FLEET=${FLEET:-$HOME/dsgb10/fleet.conf}
LORA_FILE=${LORA_FILE:-$HOME/dsgb10/abliteration-lora.gguf}
MODEL_NAME=${MODEL_NAME:-deepseek-v4.1-flash-uncensored}
DSGB10_ENCODING=${DSGB10_ENCODING:-1214}
case "$ACTION" in
  check|start|restart)
    [[ "$MODEL_NAME" == deepseek-v4.1-flash-uncensored && "$DSGB10_ENCODING" == 1214 ]] ||
      { echo 'Select deepseek-v4.1-flash-uncensored with encoding 1214.' >&2; exit 2; }
    [[ "$LORA_FILE" =~ ^/[A-Za-z0-9_./-]+$ && -z "${GLP_FILE:-}" ]] ||
      { echo 'Set an absolute LORA_FILE path without spaces and unset GLP_FILE.' >&2; exit 2; }
    source "$SCRIPT_DIR/fleet.sh"
    fleet_load "$FLEET"
    digest=88c27fb384bacc4040f795d7bcff7c72003203004922e30eaf883951db879b33
    printf '%s  %s\n' "$digest" "$LORA_FILE" | sha256sum --check --status ||
      { echo "Rank 0: missing or incorrect adapter at $LORA_FILE" >&2; exit 1; }
    for worker in "${FLEET_WORKERS[@]}"; do
      [[ $worker != -* ]] || exit 2
      ssh -n -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 "$worker" \
        "printf '%s  %s\\n' '$digest' '$LORA_FILE' | sha256sum --check --status" ||
        { echo "Adapter check failed on $worker. Check SSH, path and SHA-256." >&2; exit 1; }
    done
    rank=${DSGB10_BIN:-$DEFAULT_BIN}
    front=${DSGB10_FRONT_BIN:-$DEFAULT_FRONT_BIN}
    [[ -x "$rank" ]] && grep -aqF -- '--lora-file' "$rank" || { echo 'Missing v0.3.0 engine.' >&2; exit 1; }
    [[ -x "$front" ]] && grep -aqF -- 'deepseek-v4.1-flash-uncensored' "$front" || { echo 'Missing v0.3.0 frontend.' >&2; exit 1; }
    echo "LoRA 1214: four pinned adapters and local engine/frontend verified."
    [[ "$ACTION" != check ]] || exit 0
    ;;
esac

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

MAX_TOKENS="${MAX_TOKENS:-262144}"
DISK_GIB="${DISK_GIB:-128}"
export FLEET="${FLEET:-$HOME/dsgb10/fleet.conf}"
export DSGB10_HOME="${DSGB10_HOME:-$HOME/dsgb10/service}"
export DSGB10_KEY_FILE="${DSGB10_KEY_FILE:-$HOME/dsgb10/api-key}"
export DSGB10_PD_POLICY_FILE="${DSGB10_PD_POLICY_FILE:-$HOME/dsgb10/pd-policy.conf}"
export DSGB10_ADDR="${DSGB10_ADDR:-127.0.0.1}"
export KEEP_GIB="${KEEP_GIB:-12}"
export DSGB10_KEEP_GIB="${DSGB10_KEEP_GIB:-$KEEP_GIB}"
export DSGB10_PORT="${DSGB10_PORT:-8888}"
export DSGB10_PROD=1
export DSGB10_BIN="${DSGB10_BIN:-$DEFAULT_BIN}"
export DSGB10_FRONT_BIN="${DSGB10_FRONT_BIN:-$DEFAULT_FRONT_BIN}"

CF_MLP_PATH="${DSGB10_CF_MLP:-~/dsgb10/cfmlp_cml.bin}"
if [ "$CF_MLP_PATH" = "~/dsgb10/cfmlp_cml.bin" ] && [ ! -f "$HOME/dsgb10/cfmlp_cml.bin" ] && [ -f "$DEFAULT_CF_MLP" ]; then
  CF_MLP_PATH="$DEFAULT_CF_MLP"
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
  RING_HYBRID_ARGS="--setenv DSGB10_RING_DIRECT=3 --setenv DSGB10_RING_RSBAL=1 --setenv DSGB10_RING_DIRECT_MAX=786432 --setenv DSGB10_RING_DIRECT_RS_MAX=0 --setenv DSGB10_RING_RO=2"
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

MEM_ARGS=""
[ -n "${DSGB10_SESSION_GIB:-}" ] && MEM_ARGS="${MEM_ARGS} --session-gib ${DSGB10_SESSION_GIB}"
[ -n "${DSGB10_SESSION_MARGIN_GIB:-}" ] && MEM_ARGS="${MEM_ARGS} --session-margin-gib ${DSGB10_SESSION_MARGIN_GIB}"
[ -n "${DSGB10_ENGRAM_CACHE_MIB:-}" ] && MEM_ARGS="${MEM_ARGS} --engram-cache-mib ${DSGB10_ENGRAM_CACHE_MIB}"

TOPO_ARGS="--setenv DSGB10_PROXY_SPIN=${DSGB10_PROXY_SPIN} --setenv DSGB10_PROXY_BACKOFF_MS=${DSGB10_PROXY_BACKOFF_MS} --setenv DSGB10_SPILL_CPUS=${DSGB10_SPILL_CPUS}"
[ -n "${DSGB10_NO_AFFINITY:-}" ] && TOPO_ARGS="${TOPO_ARGS} --setenv DSGB10_NO_AFFINITY=${DSGB10_NO_AFFINITY}"
[ -n "${DSGB10_PROXY_CPU:-}" ] && TOPO_ARGS="${TOPO_ARGS} --setenv DSGB10_PROXY_CPU=${DSGB10_PROXY_CPU}"
[ -n "${DSGB10_MAIN_CPU:-}" ] && TOPO_ARGS="${TOPO_ARGS} --setenv DSGB10_MAIN_CPU=${DSGB10_MAIN_CPU}"
[ -n "${DSGB10_ENGRAM_CPU:-}" ] && TOPO_ARGS="${TOPO_ARGS} --setenv DSGB10_ENGRAM_CPU=${DSGB10_ENGRAM_CPU}"
[ -n "${DSGB10_ENGRAM_KEEPALIVE_MS:-}" ] && TOPO_ARGS="${TOPO_ARGS} --setenv DSGB10_ENGRAM_KEEPALIVE_MS=${DSGB10_ENGRAM_KEEPALIVE_MS}"

L2PF_DEFAULT="pace=225/d:d0=50,da=40,db=60,dh=35/c0:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wqb,u2=woa,u3=wob,u4=sh2,w1=55,w2=45,w3=16,w3i=36,w4=45,p1=5,q1=wqb,p2=8,q2=wqb,p4=7,q4=sh13/c1:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wqb,u2=woa,u3=wob,u4=sh2,rcap=8,w1=55+4.0,w2=45+1.5,w3=16+1.2,w3i=38,w4=45+1.5,pr=4,p1=4,q1=wqb,p4=6,q4=sh13/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wqb,u2=woa,u3=wob,u4=sh2,w1=95,w2=50,w3=20,w3i=40,w4=60/c3:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wqb,u2=woa,u3=wob,u4=sh2,rcap=64,w1=45+0.9,w2=20+0.4,w3=30,w3i=55,w4=35+0.75"

export DSGB10_ENGINE_ARGS="--lora-file ${LORA_FILE} --max-ctx 1048576 --slots 16 --big-slots 16 --disk-gib ${DISK_GIB} --keep-days 14 \
  --prefill-rows ${DSGB10_PREFILL_ROWS:-16384} --ring-cap ${DSGB10_RING_CAP:-20971520} ${PREFAULT_ARGS} ${MEM_ARGS} \
  ${CUDA_LIB_ARGS} ${TOPO_ARGS} \
  --setenv DSGB10_BUDGET=1 --setenv DSGB10_END_EARLY=1 ${OEA_ARGS} \
  --setenv DSGB10_BATCH_PREFILL=${DSGB10_BATCH_PREFILL:-1} --setenv DSGB10_BATCH_PREFILL_MAX=${DSGB10_BATCH_PREFILL_MAX:-768} --setenv DSGB10_BATCH_PREFILL_WAIT_MS=${DSGB10_BATCH_PREFILL_WAIT_MS:-6} \
  --setenv DSGB10_BATCH_PREFILL_WARM_MAX=${DSGB10_BATCH_PREFILL_WARM_MAX:-0} --setenv DSGB10_BATCH_PREFILL_ROWS=${DSGB10_BATCH_PREFILL_ROWS:-256} \
  --setenv DSGB10_SCHED_PD=${DSGB10_SCHED_PD:-1} --setenv DSGB10_PD_POLICY=${DSGB10_PD_POLICY:-auto} --setenv DSGB10_PD_POLICY_FILE=${DSGB10_PD_POLICY_FILE} \
  ${DSGB10_PD_PIGGY_MAX:+--setenv DSGB10_PD_PIGGY_MAX=${DSGB10_PD_PIGGY_MAX}} ${DSGB10_PD_MAX_PAUSE_MS:+--setenv DSGB10_PD_MAX_PAUSE_MS=${DSGB10_PD_MAX_PAUSE_MS}} \
  ${DSGB10_PD_MIN_STEPS:+--setenv DSGB10_PD_MIN_STEPS=${DSGB10_PD_MIN_STEPS}} ${DSGB10_PD_BURST_STEPS:+--setenv DSGB10_PD_BURST_STEPS=${DSGB10_PD_BURST_STEPS}} \
  --setenv DSGB10_DRAFT1=4 --setenv DSGB10_DRAFT1_RG=0 --setenv DSGB10_DRAFT1_GEMM=1 --setenv DSGB10_WIDE=${DSGB10_WIDE:-128} --setenv DSGB10_WIDE_S=2 \
  --setenv DSGB10_WIDE_COST=${DSGB10_WIDE_COST:-18,1.35,44,0.52} --setenv DSGB10_BATCH_ALLOC=${DSGB10_BATCH_ALLOC:-7} --setenv DSGB10_BATCH_COST_VER=${DSGB10_BATCH_COST_VER:-8} \
  --setenv DSGB10_BATCH_COST_SCALE=${DSGB10_BATCH_COST_SCALE:-1.0} --setenv DSGB10_BATCH_WIDE_SCALE=${DSGB10_BATCH_WIDE_SCALE:-1.0} \
  --setenv DSGB10_BATCH_CAP_US=${DSGB10_BATCH_CAP_US:-145000,165000,185000} \
  --setenv DSGB10_BATCH_THRESH=0.12 --setenv DSGB10_BATCH_THRESH_CAP=0.15 \
  --setenv DSGB10_WIDE_HEAD_DENSE64=1 --setenv DSGB10_WIDE_DOWN_RANGE=${DSGB10_WIDE_DOWN_RANGE:-22,30} --setenv DSGB10_WIDE_WOA_FP8=${DSGB10_WIDE_WOA_FP8:-0} \
  --setenv DSGB10_WIDE_DENSE_RG=${DSGB10_WIDE_DENSE_RG:-0} --setenv DSGB10_WIDE_DENSE_RG_HI=${DSGB10_WIDE_DENSE_RG_HI:-0} \
  --setenv DSGB10_WIDE_UP_MAX=${DSGB10_WIDE_UP_MAX:-128} --setenv DSGB10_AR_FUSE_RS=${DSGB10_AR_FUSE_RS:-0} \
  --setenv DSGB10_HEAD4_WIDE_GEMM=${DSGB10_HEAD4_WIDE_GEMM:-1} --setenv DSGB10_WIDE_DRAFT_FP4=${DSGB10_WIDE_DRAFT_FP4:-1} \
  --setenv DSGB10_WIDE_DRAFT_PREP=${DSGB10_WIDE_DRAFT_PREP:-1} --setenv DSGB10_SPEC_WIDE_BULK_HC=${DSGB10_SPEC_WIDE_BULK_HC:-1} \
  --draft-head4 --draft-markov8 --setenv DSGB10_HEAD4_C1=1 \
  --setenv DSGB10_CF_MLP=${CF_MLP_PATH} --setenv DSGB10_CF_ALPHA=0.82 \
  --setenv DSGB10_CERT=2 --setenv DSGB10_WIDE_CERT=1 --setenv DSGB10_CERT_DELTA=8.5 --setenv DSGB10_CERT_REUSE_HFIN=1 \
  --setenv DSGB10_SPEC_FUSE_AG=1 --setenv DSGB10_SPEC_FUSE_HC=1 \
  --setenv DSGB10_DRAFT_FP4=${DSGB10_DRAFT_FP4:-3} --setenv DSGB10_PLD=13 --setenv DSGB10_PLD_SAMP=1 --setenv DSGB10_PLD_THRESH=0.14 --setenv DSGB10_PLD_RATIO=0 --setenv DSGB10_PLD_BATCH=1 --setenv DSGB10_RELAX_THRESH=0.10 \
  --setenv DSGB10_WIDE_SH=1 --setenv DSGB10_WIDE_AR=3 --setenv DSGB10_AR_BULK=6,12 --setenv DSGB10_FUSED_MOE=9 --setenv DSGB10_RING_CUT=8192 \
  --setenv DSGB10_L2PF=${DSGB10_L2PF:-$L2PF_DEFAULT} \
  --setenv DSGB10_PF_TUNE=hc,small,down \
  --setenv DSGB10_PF_OPT=1 --setenv DSGB10_PF_SH_FUSE=0 --setenv DSGB10_PF_BF16_OPT=0 --setenv DSGB10_PF_DOWN_V2=4 --setenv DSGB10_PF_DOWN_PERSIST=0 --setenv DSGB10_PF_PACK_V2=7 --setenv DSGB10_PF_L2_DIRECT_RS=3 \
  --setenv DSGB10_PF_L2SYNC=${DSGB10_PF_L2SYNC:-1} --setenv DSGB10_PF_DEEPSELECT=${DSGB10_PF_DEEPSELECT:-1} --setenv DSGB10_PF_L39_M1=1 --setenv DSGB10_PF_MHC_DISCARD=1 \
  --setenv DSGB10_PF_TOA=1 --setenv DSGB10_PF_WQB_OV=1 ${PF_WOA_ARGS} \
  --setenv DSGB10_PF_ATTN_V3=2 --setenv DSGB10_PF_ATTN_V32=5 \
  --setenv DSGB10_PF_HC_V2=6 --setenv DSGB10_PF_MISC_V2=1 \
  --setenv DSGB10_PF_FP8_SWZ=1 --setenv DSGB10_PF_FP8_TILE=9 \
  --setenv DSGB10_PF_WOA_VAR=11 --setenv DSGB10_PF_SUM4_TILE=2 --setenv DSGB10_PF_SUM4_SWZ=0 \
  --setenv DSGB10_PF_WOSPLIT_N=3 --setenv DSGB10_PF_A2AB=16 \
  --setenv DSGB10_PF_UP_V2=3 --setenv DSGB10_PF_OVL_AGY=0 --setenv DSGB10_PF_IDX_V2=3 --setenv DSGB10_PF_IDX_PRUNE=0 \
  ${RING_HYBRID_ARGS} \
  --setenv DSGB10_RING_RQP=2 --setenv DSGB10_RING_NSLICE_AX=16 --setenv DSGB10_RING_NSLICE_RS=4 --setenv DSGB10_RING_RSLACK=2 \
  --setenv DSGB10_PF_AG_QQ=1 --setenv DSGB10_PF_AG_KVQ=1 --setenv DSGB10_PF_AG_COMP=1 \
  --setenv DSGB10_PF_GATE_EARLY=1 --setenv DSGB10_PF_LEAN_MEM=1 \
  --setenv DSGB10_FUSE_MIX_AR=1 --setenv DSGB10_ATTN_SPLITS_AUTO=1 --setenv DSGB10_WIDE_ATTN_SPLITS=1 \
  --setenv DSGB10_WQA_NORM_P=1 --setenv DSGB10_DEC_ATTN_V2=1 --setenv DSGB10_DEC_CSA2=1 --setenv DSGB10_ATTN_ELIDE=127 \
  --setenv DSGB10_HC_RES_EARLY=1 --setenv DSGB10_AR_BULK_DISCARD=1 --setenv DSGB10_TARGET_MT2=225 \
  --setenv DSGB10_HEAD4_MAX_R=256 --setenv DSGB10_TOP2=1 --setenv DSGB10_MARKOV_FIXED=1 --setenv DSGB10_MARKOV_WIDE=1 \
  --setenv DSGB10_SOLO_NET=1 --setenv DSGB10_DSPARK_SKIP_ZERO=1 --setenv DSGB10_BATCH_ACC=1 --setenv DSGB10_ENGRAM_PREFETCH=1 \
  --setenv DSGB10_FUSED_SNAP=1 --setenv DSGB10_REUSE_ROWS=${DSGB10_REUSE_ROWS:-24} --setenv DSGB10_VERIFIED_PUBLISH=2 --setenv DSGB10_VERIFIED_PUBLISH_MIN=1 --setenv DSGB10_VERIFIED_PUBLISH_T_MS=${DSGB10_VERIFIED_PUBLISH_T_MS:-0} \
  --setenv DSGB10_DDTREE=3 --setenv DSGB10_DDTREE_THRESH=0.55 --setenv DSGB10_DDTREE_MARGIN=1.08 --setenv DSGB10_DDTREE_D2CHILD=0 \
  --setenv DSGB10_DRAFT_MAX=7 --setenv DSGB10_DRAFT_DYN=4 --setenv DSGB10_DRAFT_MAXB=7 \
  --setenv DSGB10_REUSE_EXACT=1 \
  --setenv DSGB10_HEADG=2 \
  --setenv DSGB10_GSAMPLE=1 --setenv DSGB10_GCOUPLE=0.8 \
  --setenv DSGB10_GATE_SEP=1 \
  --setenv DSGB10_COPY=1 --setenv DSGB10_COPY_LOG=0 --setenv DSGB10_COPY_ENTER=32 \
  --setenv DSGB10_COPY_SAM=1 --setenv DSGB10_COPY_SELF=1 --setenv DSGB10_COPY_TAILFILL=1 \
  --setenv DSGB10_COPY_SHARED=${DSGB10_COPY_SHARED:-128} --setenv DSGB10_COPY_ROWS=${DSGB10_COPY_ROWS:-128} \
  --setenv DSGB10_NORM_EXACT=1 --setenv DSGB10_WIDE_EXACT=95 --setenv DSGB10_WIDE_EXACT_MT=2 \
  --setenv DSGB10_EXACT_SOLO=136 --setenv DSGB10_COPY_SW=1 --setenv DSGB10_COPY_DELTA=1 ${EXTRA_ENGINE_ARGS:-}"

export DSGB10_FRONT_ARGS="--tokenizer ${CKPT}/tokenizer.json \
  --encoding ${DSGB10_ENCODING} \
  --max-tokens ${MAX_TOKENS} \
  --model-name ${MODEL_NAME} \
  --max-body-mb 128 --prediction ${VISION_ARGS}"

cd "$WORK_DIR"
exec "$SERVICE_SH" "$ACTION"
