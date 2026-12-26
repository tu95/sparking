#!/usr/bin/env bash
# Enable sparking's fail-closed Git pre-commit & pre-push Review Gate hooks.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
chmod +x "$ROOT/.githooks/pre-commit" "$ROOT/.githooks/pre-push" "$ROOT/tools/review_gate.py" "$ROOT/tools/sync_ui_contract.py" "$ROOT/tools/embed_web_assets.py"
git -C "$ROOT" config core.hooksPath .githooks
echo "Installed sparking review hooks (core.hooksPath = .githooks)"
echo "  pre-commit -> python3 tools/review_gate.py --staged"
echo "  pre-push   -> python3 tools/review_gate.py --all"
