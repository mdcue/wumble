# wumble-3b Local QLoRA Training Log

**Date:** 2026-12-29  
**Hardware:** NVIDIA GeForce RTX 2060 (6 GiB VRAM, Windows WDDM ~728 MiB resident) / WSL2 Linux  
**Stack:** PyTorch 2.6.0+cu124, `transformers` 5.27.1, `peft` 0.22.0, `bitsandbytes` 4-bit NF4 double-quant, fp16 compute, `expandable_segments:True`  
**Base Model:** `Qwen/Qwen2.5-Coder-3B-Instruct` (snapshot `488639f1ff808d1d3d0ba301aef8c11461451ec5`)

## Why 3B Instead of 7B
`Qwen/Qwen2.5-Coder-7B-Instruct` (14.1 GB) hit `CUDA out of memory` during both `prepare_model_for_kbit_training` and a bare 4-bit `from_pretrained` VRAM probe (failed at 327/339 tensors on 6 GiB VRAM). The 7B cache and obsolete helper scripts were removed from `D:` to reclaim ~13 GB (`254G -> 241G` used).

## Training Runs

| Stage | Dataset | Kept / Dropped | Max Seq Len | LR | Grad Accum | LoRA (r / alpha) | Peak VRAM | Avg Loss | Wall Time | Output |
|---|---|---|---|---|---|---|---|---|---|---|
| **SFT** | `sft_curated_messages_sys.json` | 98 / 0 | 1536 | 1.5e-4 | 8 | 16 / 32 | 3.07 GiB | 0.53551 | 1.6m | `train_local/runs/wumble_3b_sft/checkpoint-epoch-1` |
| **DPO** | `dpo_train_plus_curated_norm_v3.json` | 566 pairs / 0 | 1536 | 5e-5 | 8 | 16 / 32 | 3.09 GiB | 0.24337 | 30.6m | `train_local/runs/wumble_3b_dpo/checkpoint-epoch-1` |

* **SFT loss curve:** `step 1: 0.8741` -> `step 5: 0.2314` -> `step 10: 0.0390` (98/98 label-mask checks passed).
* **DPO loss curve:** `step 1: 0.7840` -> `step 25: 0.1867` -> `step 55: 0.0720` -> `step 70: 0.0778` (1132/1132 label-mask checks passed).