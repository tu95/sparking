# sparking Engineering & Review Gate Rules

Every human and AI contributor MUST enable the repository Git hooks once per clone:

```bash
bash scripts/install-hooks.sh
```

Never bypass hooks (`--no-verify` is prohibited).

## Gate 1 — Frontend / Backend Single Source of Truth

1. Shared labels, token-size formatting thresholds (`1048576 -> 1M`, `983040 -> 960K`), presets, protocol enums, and brand/storage keys live in **`shared/ui_contract.json`**.
2. After editing `shared/ui_contract.json` or any file in `web/`, regenerate both sides before committing:
   ```bash
   python3 tools/sync_ui_contract.py && python3 tools/embed_web_assets.py
   ```
3. `web/i18n-en.js` and `web/i18n-zh.js` must maintain 100% key and `{placeholder}` parity, and every `t("...")` / `data-i18n*` reference must exist in both locales.

## Gate 2 — Mandatory Code Review (Security / Overflow / Logic / Deadlock)

Before any commit (`pre-commit`) or push (`pre-push`), `tools/review_gate.py` enforces:
- **Buffer overflow & memory safety**: bans `gets`/`strcpy`/`strcat`/`sprintf`/`vsprintf`/unbounded `%s` `scanf`, checks `CopyWin::mode` bounds, compiles & executes `dswebui_test` under `-Werror -Wall -Wextra -Wconversion -Warray-bounds=2 -Wstringop-overflow=4` + **ASan + UBSan** (and GCC `-fanalyzer` in CI).
- **Multi-rank SPMD & concurrency deadlocks**: blocks multi-rank collectives (`pipe_wob_fp8` / `comm::*`) gated on rank-local `n`, verifies `CopySam` active-session guards, blocks nested dual mutex locks without `std::scoped_lock`, blocking sleep/GPU-sync under lock, and detached `[&]`/`[this]` threads.
- **Web / Script security & hygiene**: blocks unescaped `.innerHTML` XSS, unsafe JS/Python sinks (`eval`, `exec`, `shell=True`, `pickle.load`, unsafe `yaml.load`, unvalidated `urlopen`), and private LAN/key/path leaks.
