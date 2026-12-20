#!/usr/bin/env bash
set -euo pipefail

# Complete unit, security, statistical honesty, and optional live E2E test runner for sparking.
# Usage:
#   ./scripts/run_tests.sh [http://127.0.0.1:8000]

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LIVE_URL="${1:-${SPARKING_URL:-}}"
BUILD_WEBUI="${BUILD_WEBUI:-$ROOT/build-webui-test}"

echo "=== [1/4] Checking JavaScript syntax across web/*.js ==="
if command -v node >/dev/null 2>&1; then
  for f in "$ROOT"/web/*.js; do
    node --check "$f"
  done
  echo "  [PASS] All web/*.js files passed node --check"
else
  echo "  [SKIP] node not installed"
fi

echo "=== [2/4] Building & running C++20 Web Console / Gateway unit & security suite (dswebui_test) ==="
cmake -S "$ROOT/engine/webui" -B "$BUILD_WEBUI" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$BUILD_WEBUI" --target dswebui_test -j8 >/dev/null
"$BUILD_WEBUI/dswebui_test"

echo "=== [3/4] Running Rust frontend unit, 1214 encoding, StreamParser & Agent protocol tests ==="
if command -v cargo >/dev/null 2>&1; then
  (cd "$ROOT/frontend" && cargo test --release)
elif [ -x "$HOME/.cargo/bin/cargo" ]; then
  (cd "$ROOT/frontend" && "$HOME/.cargo/bin/cargo" test --release)
else
  echo "  [SKIP] cargo not installed on this host"
fi

if [ -n "$LIVE_URL" ]; then
  echo "=== [4/4] Running 18-suite live E2E, statistical honesty & security gate against $LIVE_URL ==="
  python3 "$ROOT/tools/test_sparking_api.py" "$LIVE_URL" "$ROOT/assets/banner.png"
else
  echo "=== [4/4] Live E2E skipped (pass http://127.0.0.1:8000 or set SPARKING_URL to run 18-suite live gate) ==="
fi

echo "=== ALL REQUESTED SPARKING TEST SUITES PASSED ==="
