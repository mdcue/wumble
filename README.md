# wumble

Qwen2.5-Coder-3B fine-tuned coding-agent models served locally via Ollama, with a
matched offline evaluation harness (`agent-v2` + JSON-schema tool calls, 4k context).

## TL;DR

`wumble-4k:latest` points to **`wumble-4k:v2`** (image ID `ced80d01c641`).

A second fine-tuning round (`v3-sft`) made tool-call protocol much cleaner and scored
higher on the DEV32 dev suite (82/96 vs ~75/96), but **regressed on a fresh private
32-task holdout (59/96 vs v2's 66/96)**. A DPO pass on top of SFT also scored below SFT
on DEV32 (80/96). Neither was promoted; `latest` stays on v2.

## Quickstart

```bash
ollama run wumble-4k:latest
```

Default generation/eval settings used across this project:

| Setting | Value |
|---|---|
| Context (`num_ctx`) | 4096 |
| Max output (`num_predict`) | 512 |
| Temperature | 0.2 |
| Tool calling | `--agent-v2 --json-schema` |
| Seeds | 1, 2, 3 |
| Keep alive | 10m |

## Model tags

| Tag | Ollama ID | DEV32 (32 tasks x 3 seeds) | Private32 (fresh, 3 seeds) | Status |
|---|---|---|---|---|
| `wumble-4k:latest` | `ced80d01c641` | same as v2 | same as v2 | Points to v2 |
| `wumble-4k:v2` | `ced80d01c641` | ~75/96 (78.1%) | **66/96 (68.8%)** | **Release default** |
| `wumble-4k:v3-sft` | `55b88e8f3590` | **82/96 (85.4%)** | 59/96 (61.5%) | Rejected by final gate |
| `wumble-4k:v3-sft-e1` | `7cd75a09528b` | 79/96 | Not run | Epoch-1 SFT checkpoint |
| `wumble-4k:v3-sft-dpo` | `8a548b0d7df3` | 80/96 | Not run | Rejected (below SFT on DEV32) |

Reference baselines (DEV32):

- `qwen2.5-coder:7b`: 89/96 (92.7%), avg turns 5.09, avg wall 16.41s, 19.9 tok/s.
- `qwen2.5-coder:3b` fine-tuned (`v2`): ~75/96 (78.1%), avg turns 4.6, avg wall 4.81s, 104.9 tok/s.

## Final evaluation: fresh Private32 gate

Protocol was identical for both arms (`--agent-v2 --json-schema --num-ctx 4096`,
`--num-predict 512 --temperature 0.2`, seeds 1-2-3, timeout 180s, no repeat penalty,
no trace JSONL output), clean git worktree, paired by `(task, seed)`.

| Metric | `wumble-4k:v2` | `wumble-4k:v3-sft` |
|---|---|---|
| Pass count | **66/96 (68.75%)** | **59/96 (61.46%)** |
| Clean-protocol passes | 66 (100% of passes) | 59 (100% of passes) |
| Invalid tool call rate | 3.27% | **0.0%** |
| Noop (repeat) turns | 36 | **2** |
| Length-truncated turns | 14 | **0** |
| Avg turns / episode | 4.78 | 5.31 |
| Avg / median wall (s) | 5.41 / 3.98 | 5.70 / 5.06 |
| Avg tok/s | 108.6 | 97.6 |

Paired episode outcome (v2 -> v3-sft): **11 wins, 18 losses, net -7 episodes**.
Promotion gate required **>= +3 net passes** with non-regressing protocol -> **gate FAILED**.

## What the results mean

1. **SFT improved protocol, not out-of-distribution task accuracy.**
   Invalid tool calls fell to zero and repeat loops nearly disappeared, but
   generalization to new bugfix archetypes did not improve.
2. **DEV32 selection bias showed up as a 14-pass swing.**
   v3-sft went from +7 passes over v2 on DEV32 (which had been used to compare and pick
   candidates) to -7 passes on the fresh suite.
3. **Visible-test overfitting in SFT.**
   Of v3-sft's 37 failed episodes, 15 passed visible tests but failed hidden edge cases,
   and 15 applied zero edits (83 rejected edits across 96 episodes).
4. **DPO overcorrected.**
   It fixed `snake_to_camel` but regressed `second_index_of`, `last_non_none`, and
   `count_by_parity`, dropping DEV32 from 82 to 80.

`wumble-4k:v3-sft` is kept as a local tag because its near-zero invalid-call and noop
behavior is useful for format-constrained pipelines, just not as the default coder.

## Repo layout & data hygiene

- `harness/` - offline evaluation runner (`run_offline_eval.py`) and agent loop.
- `benchmarks/holdout/` - committed summary logs and report JSONs (pass counts, timings,
  stop reasons, task IDs only). Includes the `PRIV_EVAL_DO_NOT_TRAIN_*` gate report.
- `eval_local/` - **gitignored on purpose.** Holds DEV32 and the private 32-task gate
  suites plus hidden tests and reference solutions. Never committed to GitHub.
- `train_local/` - **gitignored on purpose.** Local SFT/DPO toolkit, datasets, merged
  exports, and llama.cpp tools.
- `backups/` - large `.gguf`/archive backups ignored; small `*.Modelfile` recipes tracked.

Neither DEV32 nor the private gate suite was ever written to training traces, used to
build SFT/DPO data, or tracked by git. Both suites are now considered spent for model
promotion decisions; a future v4 gate requires a fresh private holdout.
