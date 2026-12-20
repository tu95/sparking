#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec "$ROOT/engine/server/serve-tp4-ring-cu135.sh" "$@"
