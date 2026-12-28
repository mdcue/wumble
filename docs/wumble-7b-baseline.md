# Wumble-7B Baseline & Validation Log (2026-12-28)

## Hardware & Serving Profile
- GPU: NVIDIA GeForce RTX 2060 (6 GB VRAM)
- Ollama flags: `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`
- Effective context: `num_ctx=4096` (observed `16%/84% CPU/GPU` split on 7B)
- Models tagged: `wumble-7b-base` (from `qwen2.5-coder:7b`), keeping `wumble-4k:v2` as fast fallback

## Baseline & Validation Summary
- `qwen2.5-coder:7b` (3 seeds, `harness/eval_tasks`, `task_01_plan` skipped): `pass_rate=1.00`, ~24.1–25.6 tok/s.
- `wumble-7b-base` (`val_7b`, 4 tasks, 3 seeds): `mean=0.667` (`rates=[0.75, 0.5, 0.75]`), `invalid_tool_rate=0.00`, ~25.4–25.7 tok/s.

## Observed Failure Modes
1. Inline `assert` statements and comments injected into source modules (`aggregator.py`, `headers.py`).
2. Repeated `edit_file` no-ops and audit-budget churn on multi-turn runs.
3. Window-length handling on `sliding_max` when `k > len(nums)` (clamping/returning `[max(nums)]` instead of `[]`).

## Leak-Proof Boundaries
- Untracked locally: `train_local/`, `eval_local/`, `.jsonl` logs, and `7b_splits/` (`val_7b`, `test_7b_locked`).

## v2 Prompt Ablation & 4k Comparison (2026-12-28)
- `wumble-7b-base` (v2 stricter prompt, 3 seeds): `mean=0.583` (`rates=[0.5, 0.5, 0.75]`), `invalid_tool_rate=0.00`, ~24.6–25.4 tok/s.
  - Prompt-only rules did not eliminate inline `assert` injection or `sliding_max` clamping (`k > len(nums)`).
  - Introduced unrequested helper functions (`clamp`, `normalize_header_non_mutate`) on `task_val_03_header_norm` (seed 1).
- `wumble-4k:v2` (`val_7b`, 1 seed): `pass_rate=0.50`, `invalid_tool_rate=0.00`, `108.0 tok/s` (~4.3x faster, no inline `assert`s).
  - Failed `task_val_03_header_norm` (returned `None` instead of `""`) and `task_val_04_window_max` (returned `nums` instead of `[]`).

## Takeaway
System-prompt-only guardrails are insufficient for `wumble-7b-base` on agentic hygiene. Next leverage points are harness-level enforcement (diff/assert rejection, auto-stop on no-op repeat) and/or SFT/DPO on clean, verified trajectories.

## Guarded Harness Run (2026-12-28, commit 7985fa6)
- Added AST-based `_source_pollution_error` to `harness/run_offline_eval.py` (rejects new `assert`s and unrequested top-level functions in non-test `.py` edits).
- `wumble-7b-base` (`val_7b`, 3 seeds): `mean=0.750`, `std=0.000`, `rates=[0.75, 0.75, 0.75]`, `invalid_tool_rate=0.00`.
- Remaining failure: `task_val_04_window_max` (`k > len(nums)` clamping/returning `[max(nums)]`).

## Decision & Next Gate (2026-12-28)
- Deferred 7B fine-tuning/SFT; prioritized deterministic harness guards and unit tests first.
- Hardened `_source_pollution_error` path/test-file detection (handles nested paths, `*_test.py`, and `tests/` directories) and expanded regression tests.
- `test_7b_locked` remains untouched until a candidate model or harness change is ready for final gating.

## Audit Stop-Reason Refinement (2026-12-28)
- Updated `harness/run_offline_eval.py` so `audit_budget_exhausted` resolves to `audit_budget_exhausted_passed` or `audit_budget_exhausted_failed` after final verification instead of collapsing passing runs into a generic failure-looking label.

## Contract Note (2026-12-28)
- Kept `stop_reason == "audit_budget_exhausted"` intact to preserve `test_agent_v2_audit_budget_stop_reason_not_mislabeled_as_finish`; use `passed` alongside `stop_reason` to distinguish passing vs. failing audit-exhausted runs.

## Diagnostic Note: task_val_04_window_max (2026-12-28)
- Root cause: `wumble-7b-base` clamps `k = len(nums)` when `k > len(nums)` (failing `sliding_max([5], 3) == []` in `test_window.py`) and loops on `out = ...` edits instead of removing the clamp.
- Decision: No harness workaround or `test_7b_locked` changes; `0.750` remains the recorded `val_7b` baseline.

## Progress Review & Updated Plan (2026-12-28)
- Rating: 8.5/10 — strong leak hygiene, 57/57 tests, and empirical root-cause isolation on `task_val_04_window_max`; docked for `audit_budget_exhausted` contract churn and PowerShell paste friction.
- Updated plan: (1) keep `audit_budget_exhausted` enum intact and add telemetry separately if needed; (2) use LF-safe UTF-8 script writes to avoid indentation/CRLF churn; (3) keep `0.750` `val_7b` baseline and feed `k > len(nums)` / no-op loops into local `train_local/` data only; (4) run `test_7b_locked` once on a clean `main` commit when freezing a candidate.
