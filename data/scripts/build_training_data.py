"""Build deduplicated SFT traces and context-matched DPO pairs from rich harness traces.

Input JSONL must be produced by harness/run_offline_eval.py --trace-jsonl or by
generate_curated_traces.py. Summary-only eval_runs.jsonl files lack messages and
are intentionally rejected with a clear error.
"""
import argparse
import json
from pathlib import Path

try:
    from .validate_traces import validate_record
except ImportError:
    from validate_traces import validate_record

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_trace_records(paths: list[Path]) -> list[dict]:
    records = []
    for path in paths:
        with path.open("r", encoding="utf-8-sig") as f:
            for lineno, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                item = json.loads(line)
                if "turn_details" not in item or "messages" not in item:
                    raise ValueError(
                        f"{path}:{lineno} is not a rich trace record. "
                        "Re-run eval with --trace-jsonl (eval_runs.jsonl only has summaries)."
                    )
                records.append(item)
    return records


def build_sft_record(trace: dict) -> tuple[dict | None, str]:
    # Never train on model outputs that were not verified by a passing pytest run.
    if not (trace.get("passed") and trace.get("pytest_verified") and trace.get("stop_reason") == "pytest_passed"):
        return None, "not_pytest_verified"
    messages = [dict(m) for m in trace["messages"]]
    if not messages or messages[-1].get("role") != "assistant":
        messages.append({"role": "assistant", "content": "Verified with pytest; task complete."})
    candidate = {
        "messages": messages,
        "metadata": {"task_id": trace["task"], "verified": True},
    }
    ok, reason = validate_record(candidate, strict_verified=True)
    return (candidate if ok else None), ("ok" if ok else reason)


def build_dpo_pairs(traces: list[dict], max_pairs_per_context: int = 4) -> list[dict]:
    # Group by the exact conversation context preceding an assistant response.
    contexts: dict[tuple[str, str], dict] = {}
    for trace_idx, trace in enumerate(traces):
        for turn in trace["turn_details"]:
            if not isinstance(turn.get("response"), str) or not turn["response"].strip():
                continue
            context = turn["context"]
            key = (trace["task"], json.dumps(context, sort_keys=True, ensure_ascii=False))
            bucket = contexts.setdefault(key, {"context": context, "chosen": [], "rejected": []})
            entry = {
                "trace_idx": trace_idx,
                "response": turn["response"],
                "model": trace.get("model", "unknown"),
                "turn": turn["turn"],
            }
            if turn.get("rejected"):
                bucket["rejected"].append(entry)
            elif trace.get("passed") and trace.get("pytest_verified") and turn.get("call"):
                bucket["chosen"].append(entry)

    pairs = []
    seen_pairs = set()
    for (task, context_key), bucket in contexts.items():
        count = 0
        for chosen in bucket["chosen"]:
            for rejected in bucket["rejected"]:
                if chosen["trace_idx"] == rejected["trace_idx"] or chosen["response"] == rejected["response"]:
                    continue
                dedupe_key = (context_key, chosen["response"], rejected["response"])
                if dedupe_key in seen_pairs:
                    continue
                seen_pairs.add(dedupe_key)
                pairs.append({
                    "prompt": bucket["context"],
                    "chosen": [{"role": "assistant", "content": chosen["response"]}],
                    "rejected": [{"role": "assistant", "content": rejected["response"]}],
                    "metadata": {
                        "task_id": task,
                        "chosen_model": chosen["model"],
                        "rejected_model": rejected["model"],
                        "chosen_turn": chosen["turn"],
                        "rejected_turn": rejected["turn"],
                    },
                })
                count += 1
                if count >= max_pairs_per_context:
                    break
            if count >= max_pairs_per_context:
                break
    return pairs


def build_datasets(
    inputs: list[Path],
    sft_output: Path,
    dpo_output: Path,
    stats_output: Path,
) -> dict:
    traces = load_trace_records(inputs)
    sft_records = []
    sft_drop_reasons: dict[str, int] = {}
    seen_sft = set()
    for trace in traces:
        record, reason = build_sft_record(trace)
        if record is None:
            sft_drop_reasons[reason] = sft_drop_reasons.get(reason, 0) + 1
            continue
        key = json.dumps(record["messages"], sort_keys=True, ensure_ascii=False)
        if key in seen_sft:
            sft_drop_reasons["duplicate_sft"] = sft_drop_reasons.get("duplicate_sft", 0) + 1
            continue
        seen_sft.add(key)
        sft_records.append(record)

    dpo_pairs = build_dpo_pairs(traces)
    sft_chars = sum(len(json.dumps(r["messages"], ensure_ascii=False)) for r in sft_records)
    stats = {
        "input_trace_rows": len(traces),
        "sft_kept_rows": len(sft_records),
        "sft_dropped_rows": len(traces) - len(sft_records),
        "sft_drop_reasons": sft_drop_reasons,
        "dpo_pair_rows": len(dpo_pairs),
        "sft_approx_tokens": round(sft_chars / 4),
    }
    for path in (sft_output, dpo_output, stats_output):
        path.parent.mkdir(parents=True, exist_ok=True)
    with sft_output.open("w", encoding="utf-8", newline="\n") as f:
        for record in sft_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    with dpo_output.open("w", encoding="utf-8", newline="\n") as f:
        for pair in dpo_pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
    stats_output.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", default=[REPO_ROOT / "data" / "curated_eval_traces.jsonl"])
    parser.add_argument("--sft-output", type=Path, default=REPO_ROOT / "data" / "trajectories.jsonl")
    parser.add_argument("--dpo-output", type=Path, default=REPO_ROOT / "data" / "dpo_pairs.jsonl")
    parser.add_argument("--stats", type=Path, default=REPO_ROOT / "benchmarks" / "training_dataset_stats.json")
    args = parser.parse_args()
    stats = build_datasets(args.input, args.sft_output, args.dpo_output, args.stats)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
