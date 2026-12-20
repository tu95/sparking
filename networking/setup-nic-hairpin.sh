#!/bin/bash
# Configure or teardown ConnectX-7 hardware NIC hairpin forwarding on a 4x DGX Spark ring
# to enable direct 1-hop opposite-rank RoCE v2 RDMA (DSGB10_RING_DIRECT=3 + DSGB10_RING_RSBAL=1)
# at ~2.3 us 2-hop latency, 13.0 GB/s per domain, and 0% CPU relay overhead.
#
# Architecture:
#   1. Sender NIC RDMA-TX steering (cx7_tx_tag, MLX5DV_FLOW_TABLE_TYPE_RDMA_TX) tags outgoing
#      opposite-rank RoCE v2 packets (UDP/4791 -> opposite rank IP) with EtherType 0x88b5.
#   2. Transit NIC bypasses RDMA RX steering (non-0x0800), matches `tc flower skip_sw protocol 0x88b5`,
#      restores EtherType 0x0800 + rewrites L2 MACs in ASIC hardware, and redirects via the
#      8192-deep ConnectX-7 hardware hairpin queue out the sibling port (0 software packets).
#   3. Receiver NIC gets standard 0x0800 RoCE v2 packets directly into its opposite-rank QP.
#
# Prerequisites:
#   - Generate hairpin.conf via: bash networking/generate-hairpin-conf.sh ./fleet.conf
#   - Compile cx7_tx_tag via:    gcc -O2 -Wall cx7_tx_tag.c -o cx7_tx_tag -libverbs -lmlx5
#
# Usage (WITH sudo on EACH of the 4 Sparks):
#   sudo bash setup-nic-hairpin.sh up
#   sudo bash setup-nic-hairpin.sh status
#   sudo bash setup-nic-hairpin.sh down

set -euo pipefail

ACTION="${1:-}"
HOST="$(hostname -s)"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -f "/etc/cx7-hairpin/hairpin.conf" ] && [ -z "${HAIRPIN_CONF:-}" ]; then
  CONF_FILE="/etc/cx7-hairpin/hairpin.conf"
else
  CONF_FILE="${HAIRPIN_CONF:-$SCRIPT_DIR/hairpin.conf}"
fi
if [ -x "/usr/local/sbin/cx7_tx_tag" ] && [ -z "${TX_TAG_BIN:-}" ]; then
  TX_TAG_BIN="/usr/local/sbin/cx7_tx_tag"
else
  TX_TAG_BIN="${TX_TAG_BIN:-$SCRIPT_DIR/cx7_tx_tag}"
fi
PID_FILE="/run/cx7_tx_tag.pid"
LOG_FILE="/run/cx7_tx_tag.log"

check_safe_file() {
  local p="$1"
  if [[ ! -f "$p" || -L "$p" ]]; then
    echo "[$HOST] ERROR: $p missing or is a symlink." >&2
    exit 1
  fi
  local st uid mode
  st="$(stat -c '%u %a' "$p")"
  uid="${st%% *}"
  mode="${st##* }"
  if (( (8#$mode & 8#022) != 0 )); then
    echo "[$HOST] ERROR: $p is group/world-writable (mode $mode); run chmod go-w '$p'" >&2
    exit 1
  fi
  if [[ "$(id -u)" -eq 0 && "$uid" != "0" && "$uid" != "${SUDO_UID:-}" && "${HAIRPIN_ALLOW_USER_OWNER:-0}" != "1" ]]; then
    local dir_uid
    dir_uid="$(stat -c '%u' "$(dirname "$p")")"
    if [[ "$uid" != "$dir_uid" ]]; then
      echo "[$HOST] ERROR: $p owner mismatch (uid=$uid vs dir=$dir_uid)" >&2
      exit 1
    fi
  fi
}

load_hairpin_conf() {
  if [[ ! -f "$CONF_FILE" ]]; then
    echo "[$HOST] ERROR: $CONF_FILE not found." >&2
    echo "Run: bash networking/generate-hairpin-conf.sh ./fleet.conf" >&2
    exit 1
  fi
  check_safe_file "$CONF_FILE"
  while IFS= read -r raw || [[ -n "$raw" ]]; do
    local line="${raw%%#*}"
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line%"${line##*[![:space:]]}"}"
    [[ -z "$line" ]] && continue
    if [[ ! "$line" =~ ^([A-Z0-9_]+)=\"?([A-Za-z0-9._:/-]+)\"?$ ]]; then
      echo "[$HOST] ERROR: invalid config line in $CONF_FILE: $raw" >&2
      exit 1
    fi
    local k="${BASH_REMATCH[1]}" v="${BASH_REMATCH[2]}"
    case "$k" in
      D[01]_F[01]|IB_D[01]_F[01]|R[0-3]_HOST)
        [[ "$v" =~ ^[A-Za-z0-9._-]{1,64}$ ]] || { echo "[$HOST] ERROR: bad identifier $k=$v" >&2; exit 1; } ;;
      R[0-3]_D[01]_F[01]_MAC)
        [[ "$v" =~ ^([0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}$ ]] || { echo "[$HOST] ERROR: bad MAC $k=$v" >&2; exit 1; } ;;
      R[0-3]_D[01]_F[01]_IP)
        [[ "$v" =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]] || { echo "[$HOST] ERROR: bad IPv4 $k=$v" >&2; exit 1; } ;;
      *)
        echo "[$HOST] ERROR: unknown key $k in $CONF_FILE" >&2
        exit 1 ;;
    esac
    printf -v "$k" '%s' "$v"
  done < "$CONF_FILE"
}

load_hairpin_conf

add_hairpin_pair() {
  local in_dev="$1" out_dev="$2" new_smac="$3" new_dmac="$4"
  tc qdisc replace dev "$in_dev" ingress 2>/dev/null || true
  tc qdisc replace dev "$out_dev" ingress 2>/dev/null || true
  ethtool -K "$in_dev" hw-tc-offload on >/dev/null
  ethtool -K "$out_dev" hw-tc-offload on >/dev/null
  # Match TX-tagged 0x88b5 packets, restore IPv4 EtherType 0x0800 + rewrite L2 MACs, hairpin in ASIC
  tc filter add dev "$in_dev" ingress protocol 0x88b5 pref 100 flower skip_sw \
    action pedit ex munge eth type set 0x0800 munge eth dst set "$new_dmac" munge eth src set "$new_smac" pipe \
    action mirred egress redirect dev "$out_dev"
}

bump_hairpin_queues() {
  local reloaded=0
  for pci in pci/0000:01:00.0 pci/0000:01:00.1 pci/0002:01:00.0 pci/0002:01:00.1; do
    cur=$(devlink dev param show "$pci" name hairpin_queue_size 2>/dev/null \
      | awk '/value/{for(i=1;i<=NF;i++) if($i=="value"){print $(i+1); exit}}' || echo "")
    if [ -n "$cur" ] && [ "$cur" -lt 8192 ] 2>/dev/null; then
      echo "[$HOST] Setting $pci hairpin_queue_size=8192 (was $cur) and reiniting driver..."
      devlink dev param set "$pci" name hairpin_queue_size value 8192 cmode driverinit
      devlink dev reload "$pci" action driver_reinit
      reloaded=1
    fi
  done
  if [ "$reloaded" -eq 1 ]; then
    echo "[$HOST] Waiting for all 4 ring interfaces to regain carrier + IPv4..."
    for _ in $(seq 1 20); do
      ok=1
      for dev in "$D0_F0" "$D0_F1" "$D1_F0" "$D1_F1"; do
        ip -4 addr show dev "$dev" | grep -q "inet " || ok=0
      done
      [ "$ok" -eq 1 ] && break
      sleep 0.5
    done
  fi
}

stop_tx_tag() {
  if [[ -f "$PID_FILE" && ! -L "$PID_FILE" ]]; then
    local pid
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ "$pid" =~ ^[0-9]+$ ]] && (( pid > 1 )) && [[ "$(cat "/proc/$pid/comm" 2>/dev/null || true)" == "cx7_tx_tag" ]]; then
      kill "$pid" 2>/dev/null || true
    fi
    rm -f "$PID_FILE"
  fi
  pkill -x cx7_tx_tag 2>/dev/null || true
}

start_tx_tag() {
  stop_tx_tag
  if [ ! -x "$TX_TAG_BIN" ]; then
    echo "[$HOST] ERROR: $TX_TAG_BIN missing; compile cx7_tx_tag.c first"
    exit 1
  fi
  check_safe_file "$TX_TAG_BIN"
  rm -f "$LOG_FILE"
  install -m 0600 /dev/null "$LOG_FILE"
  nohup "$TX_TAG_BIN" "$@" >"$LOG_FILE" 2>&1 </dev/null &
  echo $! > "$PID_FILE"
  sleep 0.3
  if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "[$HOST] ERROR: cx7_tx_tag failed to start:"
    cat "$LOG_FILE"
    exit 1
  fi
  cat "$LOG_FILE"
}

clear_tc() {
  for dev in "$D0_F0" "$D0_F1" "$D1_F0" "$D1_F1"; do
    tc filter del dev "$dev" ingress pref 100 2>/dev/null || true
  done
}

case "$ACTION" in
  up)
    if [ "$(id -u)" -ne 0 ]; then echo "Run with sudo"; exit 1; fi
    sysctl -qw net.ipv4.ip_forward=1
    sysctl -qw net.ipv4.conf.all.rp_filter=0
    sysctl -qw net.ipv4.conf.default.rp_filter=0
    for dev in "$D0_F0" "$D0_F1" "$D1_F0" "$D1_F1"; do
      sysctl -qw "net.ipv4.conf.${dev}.rp_filter=0"
    done
    bump_hairpin_queues
    clear_tc
    if [ "$HOST" = "$R0_HOST" ]; then
      # Rank 0 <-> Rank 2 (D0 via R1, D1 via R3); Rank 0 hairpins R1 <-> R3 on D1
      ip route replace "${R2_D0_F1_IP}/32" via "$R1_D0_F1_IP" dev "$D0_F0" src "$R0_D0_F0_IP"
      ip route replace "${R2_D1_F0_IP}/32" via "$R3_D1_F0_IP" dev "$D1_F1" src "$R0_D1_F1_IP"
      add_hairpin_pair "$D1_F0" "$D1_F1" "$R0_D1_F1_MAC" "$R3_D1_F0_MAC"
      add_hairpin_pair "$D1_F1" "$D1_F0" "$R0_D1_F0_MAC" "$R1_D1_F1_MAC"
      start_tx_tag "${IB_D0_F0}:${R2_D0_F1_IP}" "${IB_D1_F1}:${R2_D1_F0_IP}"
    elif [ "$HOST" = "$R1_HOST" ]; then
      # Rank 1 <-> Rank 3 (D0 via R2, D1 via R0); Rank 1 hairpins R0 <-> R2 on D0
      ip route replace "${R3_D0_F1_IP}/32" via "$R2_D0_F1_IP" dev "$D0_F0" src "$R1_D0_F0_IP"
      ip route replace "${R3_D1_F0_IP}/32" via "$R0_D1_F0_IP" dev "$D1_F1" src "$R1_D1_F1_IP"
      add_hairpin_pair "$D0_F1" "$D0_F0" "$R1_D0_F0_MAC" "$R2_D0_F1_MAC"
      add_hairpin_pair "$D0_F0" "$D0_F1" "$R1_D0_F1_MAC" "$R0_D0_F0_MAC"
      start_tx_tag "${IB_D0_F0}:${R3_D0_F1_IP}" "${IB_D1_F1}:${R3_D1_F0_IP}"
    elif [ "$HOST" = "$R2_HOST" ]; then
      # Rank 2 <-> Rank 0 (D0 via R1, D1 via R3); Rank 2 hairpins R1 <-> R3 on D0
      ip route replace "${R0_D0_F0_IP}/32" via "$R1_D0_F0_IP" dev "$D0_F1" src "$R2_D0_F1_IP"
      ip route replace "${R0_D1_F1_IP}/32" via "$R3_D1_F1_IP" dev "$D1_F0" src "$R2_D1_F0_IP"
      add_hairpin_pair "$D0_F1" "$D0_F0" "$R2_D0_F0_MAC" "$R3_D0_F1_MAC"
      add_hairpin_pair "$D0_F0" "$D0_F1" "$R2_D0_F1_MAC" "$R1_D0_F0_MAC"
      start_tx_tag "${IB_D0_F1}:${R0_D0_F0_IP}" "${IB_D1_F0}:${R0_D1_F1_IP}"
    elif [ "$HOST" = "$R3_HOST" ]; then
      # Rank 3 <-> Rank 1 (D0 via R2, D1 via R0); Rank 3 hairpins R0 <-> R2 on D1
      ip route replace "${R1_D0_F0_IP}/32" via "$R2_D0_F0_IP" dev "$D0_F1" src "$R3_D0_F1_IP"
      ip route replace "${R1_D1_F1_IP}/32" via "$R0_D1_F1_IP" dev "$D1_F0" src "$R3_D1_F0_IP"
      add_hairpin_pair "$D1_F0" "$D1_F1" "$R3_D1_F1_MAC" "$R2_D1_F0_MAC"
      add_hairpin_pair "$D1_F1" "$D1_F0" "$R3_D1_F0_MAC" "$R0_D1_F1_MAC"
      start_tx_tag "${IB_D0_F1}:${R1_D0_F0_IP}" "${IB_D1_F0}:${R1_D1_F1_IP}"
    else
      echo "Unknown host: $HOST (expected one of: $R0_HOST $R1_HOST $R2_HOST $R3_HOST)"
      exit 2
    fi
    echo "[$HOST] Hardware ConnectX-7 hairpin UP"
    ;;
  down)
    if [ "$(id -u)" -ne 0 ]; then echo "Run with sudo"; exit 1; fi
    stop_tx_tag
    clear_tc
    for ip in \
      "$R0_D0_F0_IP" "$R0_D1_F1_IP" "$R1_D0_F0_IP" "$R1_D1_F1_IP" \
      "$R2_D0_F1_IP" "$R2_D1_F0_IP" "$R3_D0_F1_IP" "$R3_D1_F0_IP"; do
      ip route del "${ip}/32" 2>/dev/null || true
    done
    echo "[$HOST] Hardware ConnectX-7 hairpin rules, TX tagger, and host routes removed"
    ;;
  status)
    echo "=== [$HOST] cx7_tx_tag daemon ==="
    if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "running (pid $(cat "$PID_FILE"))"
      cat "$LOG_FILE" 2>/dev/null || true
    else
      echo "NOT running"
    fi
    echo "=== [$HOST] Hardware tc flower hairpin filters ==="
    for dev in "$D0_F0" "$D0_F1" "$D1_F0" "$D1_F1"; do
      out=$(tc -s filter show dev "$dev" ingress 2>/dev/null || true)
      if [ -n "$out" ]; then
        echo "--- $dev ---"
        echo "$out" | grep -E "eth_type|in_hw|pedit|mirred|Sent "
      fi
    done
    echo "=== [$HOST] opposite-rank routes ==="
    ip -4 route show | grep " via " || true
    echo "=== [$HOST] hairpin_queue_size ==="
    for pci in pci/0000:01:00.0 pci/0000:01:00.1 pci/0002:01:00.0 pci/0002:01:00.1; do
      echo -n "$pci: "
      devlink dev param show "$pci" name hairpin_queue_size 2>/dev/null \
        | awk '/value/{for(i=1;i<=NF;i++) if($i=="value"){print $(i+1); exit}}'
    done
    ;;
  *)
    echo "Usage: sudo bash $0 {up|down|status}"
    exit 2
    ;;
esac
