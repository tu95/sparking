#!/usr/bin/env bash
# Rank 0 only. No downloads or transfers. Run checks before any service restart.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
action=${1:-check}
case "$action" in
  check|start|restart) ;;
  *) echo 'usage: scripts/serve-glp40.sh [check|start|restart]' >&2; exit 2 ;;
esac
export FLEET=${FLEET:-$HOME/dsgb10/fleet.conf}
export GLP_FILE=${GLP_FILE:-$HOME/dsgb10/glp/glp.dsv41-flash-1214-GLP-40-L1-30.gguf}
[[ $GLP_FILE =~ ^/[A-Za-z0-9_./-]+$ ]] || { echo 'GLP_FILE requires an absolute path without spaces' >&2; exit 2; }
source "$root/engine/server/fleet.sh"
fleet_load "$FLEET"
digest=8361f1d18f88040a51b604b7c756559f3c4aae9b8f68faabad5f44bd17a6b633
printf '%s  %s\n' "$digest" "$GLP_FILE" | sha256sum --check --status || { echo "Rank 0: missing or incorrect GLP file at $GLP_FILE" >&2; exit 1; }
for worker in "${FLEET_WORKERS[@]}"; do
  [[ $worker != -* ]] || exit 2
  ssh -n -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 "$worker" \
    "printf '%s  %s\\n' '$digest' '$GLP_FILE' | sha256sum --check --status" ||
    { echo "GLP check failed on $worker. Check SSH access, file path and SHA-256." >&2; exit 1; }
done
echo "GLP-40: all four files match the pinned SHA-256."
export DSGB10_BIN=${DSGB10_BIN:-$root/engine/build/server/dsgb10_rank}
export DSGB10_FRONT_BIN=${DSGB10_FRONT_BIN:-$root/frontend/target/release/dsfront}
[[ -x $DSGB10_BIN ]] && grep -aq -- '--glp-file' "$DSGB10_BIN" || { echo 'Build the glp40 engine first.' >&2; exit 1; }
[[ -x $DSGB10_FRONT_BIN ]] && grep -aqF -- 'deepseek-v4.1-flash-weightless' "$DSGB10_FRONT_BIN" || { echo 'Build the glp40 frontend first.' >&2; exit 1; }
echo 'GLP-40: engine and frontend present.'
[[ $action == check ]] && exit 0
export WORK_DIR=$root
exec "$root/engine/server/serve-tp4-ring-cu135.sh" "$action"
