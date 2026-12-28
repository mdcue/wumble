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
