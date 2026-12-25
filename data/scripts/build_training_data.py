"""Build clean SFT traces and exact-context turn-level DPO pairs from rich traces.

Quality rules:
- Clean SFT only includes hidden/pytest-verified rollouts that the MODEL itself
  verified via a non-rejected pytest tool call (never harness-only final_verify_passed).
- SFT assistant targets are canonical compact JSON re-serialized from parsed tool
  calls (no markdown fences, no multi-call tails, no fabricated assistant suffix).
- SFT ends on the final real assistant tool call; trailing tool feedback is omitted.
- DPO pairs share an IDENTICAL context prefix and contrast a single canonical clean
  assistant call (chosen) against the raw bad assistant response (rejected).
- Raw trace rows are content-deduplicated so repeated input files never overweight data.
"""
import argparse
import hashlib
import json
from pathlib import Path

try:
    from .validate_traces import validate_record
except ImportError:
    from validate_traces import validate_record

REPO_ROOT = Path(__file__).resolve().parents[2]


def _has_bad_turns(trace: dict) -> bool:
    return any(
        turn.get("rejected") or turn.get("parse_note", "ok") not in ("", "ok")
        for turn in trace.get("turn_details", [])
    )


def _model_ran_passing_pytest(trace: dict) -> bool:
    """True only when a non-rejected model pytest call passed (excludes auto/final verify)."""
    if trace.get("self_pytest_verified") is True:
        return True
    if trace.get("stop_reason") != "pytest_passed":
        return False
    for turn in trace.get("turn_details", []):
        call = turn.get("call")
        if (
            not turn.get("rejected")
            and isinstance(call, dict)
            and call.get("name") == "run_command"
            and str((call.get("arguments") or {}).get("command", "")).strip().startswith("pytest")
        ):
            return True
    return False


def _is_clean_verified(trace: dict, require_hidden_verified: bool = False) -> bool:
    if require_hidden_verified and trace.get("hidden_verified") is not True:
        return False
    return (
        bool(trace.get("passed"))
        and trace.get("stop_reason") == "pytest_passed"
        and _model_ran_passing_pytest(trace)
        and not _has_bad_turns(trace)
    )


def _trace_fingerprint(trace: dict) -> str:
    payload = {
        "task": trace.get("task"),
        "messages": trace.get("messages"),
        "passed": trace.get("passed"),
        "hidden_verified": trace.get("hidden_verified"),
        "stop_reason": trace.get("stop_reason"),
        "responses": [t.get("response") for t in trace.get("turn_details", [])],
        "turns": [t.get("turn") for t in trace.get("turn_details", [])],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def load_trace_records(paths: list[Path]) -> tuple[list[dict], int]:
    """Return unique trace records plus raw row count, with deterministic file order."""
    records: list[dict] = []
    seen_hashes: set[str] = set()
    raw_count = 0
    for path in sorted(paths, key=lambda p: str(p)):
        with path.open("r", encoding="utf-8-sig") as f:
            for lineno, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                raw_count += 1
                item = json.loads(line)
                if "turn_details" not in item or "messages" not in item:
                    raise ValueError(
                        f"{path}:{lineno} is not a rich trace record. "
                        "Re-run eval with --trace-jsonl (eval_runs.jsonl only has summaries)."
                    )
                fp = _trace_fingerprint(item)
                if fp not in seen_hashes:
                    seen_hashes.add(fp)
                    records.append(item)
    return records, raw_count


def _collapse_user_messages(messages: list[dict]) -> list[dict]:
    """Merge consecutive user feedback messages for strict chat-role alternation."""
    collapsed: list[dict] = []
    for msg in messages:
        item = dict(msg)
        if item.get("role") == "user" and collapsed and collapsed[-1].get("role") == "user":
            collapsed[-1] = {
                "role": "user",
                "content": str(collapsed[-1].get("content", "")) + "\n\n" + str(item.get("content", "")),
            }
        else:
            collapsed.append(item)
    return collapsed


def _canonical_call_json(call: dict) -> str | None:
    if not isinstance(call, dict) or not isinstance(call.get("name"), str):
        return None
    args = call.get("arguments")
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return None
    return json.dumps({"name": call["name"], "arguments": args}, ensure_ascii=False, separators=(",", ":"))


def _canonical_sft_messages(trace: dict) -> tuple[list[dict] | None, str]:
    """Rebuild messages from exact per-turn contexts + canonical assistant JSON calls.

    Ends on the final assistant tool call (never appends a fabricated assistant reply).
    Reconstructing from turn_details[i].context guarantees tool feedback matches what
    the model actually saw even when the raw response had markdown fences.
    """
    turns = trace.get("turn_details", [])
    if not turns:
        return None, "missing_turn_details"
    first_ctx = turns[0].get("context")
    if not isinstance(first_ctx, list) or not first_ctx:
        return None, "missing_turn_context"

    out = _collapse_user_messages(first_ctx)
    for i, turn in enumerate(turns):
        canonical = _canonical_call_json(turn.get("call"))
        if canonical is None:
            return None, "unparseable_assistant_turn"
        out.append({"role": "assistant", "content": canonical})
        if i + 1 < len(turns):
            ctx_len = len(turn.get("context") or [])
            next_raw = turns[i + 1].get("context") or []
            # Raw next context = prior context + this assistant message + user feedback messages.
            feedback_msgs = next_raw[ctx_len + 1:] if len(next_raw) > ctx_len else []
            if not feedback_msgs:
                return None, "missing_tool_feedback_in_trace"
            out = _collapse_user_messages(out + [dict(m) for m in feedback_msgs])

    if not out or out[-1].get("role") != "assistant":
        return None, "sft_did_not_end_in_assistant"
    return out, "ok"


def build_sft_record(
    trace: dict,
    clean_only: bool = True,
    require_hidden_verified: bool = False,
) -> tuple[dict | None, str]:
    if require_hidden_verified and trace.get("hidden_verified") is not True:
        return None, "hidden_tests_not_verified"
    if not trace.get("passed"):
        return None, "not_pytest_verified"
    if clean_only and _has_bad_turns(trace):
        return None, "contains_rejected_or_protocol_deviations"
    stop_reason = trace.get("stop_reason")
    is_finish_verified = (
        stop_reason == "finish_passed"
        and trace.get("self_pytest_verified") is True
        and bool(trace.get("turn_details"))
        and (trace["turn_details"][-1].get("call") or {}).get("name") == "finish"
    )
    is_pytest_terminal = stop_reason == "pytest_passed" and _model_ran_passing_pytest(trace)
    if not (is_finish_verified or is_pytest_terminal):
        return None, "not_model_pytest_verified"
    messages, reason = _canonical_sft_messages(trace)
    if messages is None:
        return None, reason
    candidate = {
        "messages": messages,
        "metadata": {"task_id": trace["task"], "verified": True},
    }
    ok, reason = validate_record(candidate, strict_verified=True)
    return (candidate if ok else None), ("ok" if ok else reason)


def _sequence_key(messages: list[dict]) -> str:
    return json.dumps(messages, sort_keys=True, ensure_ascii=False)


def build_dpo_pairs(
    traces: list[dict],
    max_pairs_per_context: int = 32,
    require_hidden_verified: bool = False,
) -> list[dict]:
    """Exact-context turn-level DPO pairs (single assistant tool call per side).

    chosen is canonical JSON from a clean verified rollout at this exact context.
    rejected is the raw bad assistant output at the exact same context, so DPO
    directly penalizes fences, invalid JSON, blind edits, and other rejected calls.
    """
    buckets: dict[tuple[str, str], dict] = {}
    for trace in traces:
        clean = _is_clean_verified(trace, require_hidden_verified=require_hidden_verified)
        task = trace.get("task", "unknown")
        for turn in trace.get("turn_details", []):
            ctx = turn.get("context")
            if not isinstance(ctx, list) or not ctx:
                continue
            prompt_msgs = _collapse_user_messages(ctx)
            if prompt_msgs[-1].get("role") != "user":
                continue
            ctx_key = json.dumps(prompt_msgs, sort_keys=True, ensure_ascii=False)
            bucket = buckets.setdefault((task, ctx_key), {
                "prompt": prompt_msgs, "chosen": {}, "rejected": {},
            })

            parse_note = turn.get("parse_note", "ok")
            canonical = _canonical_call_json(turn.get("call"))
            is_clean_turn = (
                not turn.get("rejected")
                and parse_note in ("", "ok")
                and canonical is not None
            )
            if clean and is_clean_turn:
                bucket["chosen"].setdefault(canonical, trace.get("model", "unknown"))

            bad_turn = bool(turn.get("rejected")) or parse_note not in ("", "ok")
            raw_resp = str(turn.get("response") or "").strip()
            if bad_turn and raw_resp:
                bucket["rejected"].setdefault(raw_resp, trace.get("model", "unknown"))

    pairs = []
    for (task, _), bucket in sorted(buckets.items(), key=lambda kv: kv[0][1]):
        count = 0
        for chosen_key in sorted(bucket["chosen"]):
            for rejected_key in sorted(bucket["rejected"]):
                if chosen_key == rejected_key:
                    continue
                pairs.append({
                    "prompt": bucket["prompt"],
                    "chosen": [{"role": "assistant", "content": chosen_key}],
                    "rejected": [{"role": "assistant", "content": rejected_key}],
                    "metadata": {
                        "task_id": task,
                        "pair_level": "turn",
                        "chosen_model": bucket["chosen"][chosen_key],
                        "rejected_model": bucket["rejected"][rejected_key],
                    },
                })
                count += 1
                if count >= max_pairs_per_context:
                    break
            if count >= max_pairs_per_context:
                break
    return pairs

def load_manifest_task_ids(path: Path) -> set[str]:
    items = json.loads(path.read_text(encoding="utf-8-sig"))
    return {item["id"] for item in items if isinstance(item, dict) and "id" in item}


def build_datasets(
    inputs: list[Path],
    sft_output: Path,
    dpo_output: Path,
    stats_output: Path,
    clean_only_sft: bool = True,
    max_dpo_per_context: int = 8,
    allowed_task_ids: set[str] | None = None,
    forbidden_task_ids: set[str] | None = None,
    require_hidden_verified: bool = False,
) -> dict:
    traces, raw_input_rows = load_trace_records(inputs)

    forbidden_hits = sorted({
        t["task"] for t in traces if forbidden_task_ids and t["task"] in forbidden_task_ids
    })
    if forbidden_hits:
        raise ValueError(
            "Refusing to build training data because holdout task traces were found: "
            + ", ".join(forbidden_hits[:10])
        )

    filtered_non_train_rows = 0
    if allowed_task_ids is not None:
        before = len(traces)
        traces = [t for t in traces if t["task"] in allowed_task_ids]
        filtered_non_train_rows = before - len(traces)

    sft_records = []
    sft_drop_reasons: dict[str, int] = {}
    seen_sft = set()
    for trace in traces:
        record, reason = build_sft_record(
            trace, clean_only=clean_only_sft,
            require_hidden_verified=require_hidden_verified,
        )
        if record is None:
            sft_drop_reasons[reason] = sft_drop_reasons.get(reason, 0) + 1
            continue
        key = _sequence_key(record["messages"])
        if key in seen_sft:
            sft_drop_reasons["duplicate_sft"] = sft_drop_reasons.get("duplicate_sft", 0) + 1
            continue
        seen_sft.add(key)
        sft_records.append(record)

    dpo_pairs = build_dpo_pairs(
        traces, max_pairs_per_context=max_dpo_per_context,
        require_hidden_verified=require_hidden_verified,
    )
    sft_chars = sum(len(json.dumps(r["messages"], ensure_ascii=False)) for r in sft_records)
    stats = {
        "input_files": [str(p) for p in sorted(inputs, key=lambda p: str(p))],
        "raw_input_rows": raw_input_rows,
        "filtered_non_train_rows": filtered_non_train_rows,
        "input_trace_rows": len(traces),
        "clean_only_sft": clean_only_sft,
        "require_hidden_verified": require_hidden_verified,
        "train_manifest_filter_applied": allowed_task_ids is not None,
        "holdout_manifest_guard_applied": forbidden_task_ids is not None,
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
    with stats_output.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(stats, indent=2) + "\n")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", default=[REPO_ROOT / "data" / "curated_eval_traces.jsonl"])
    parser.add_argument("--sft-output", type=Path, default=REPO_ROOT / "data" / "trajectories.jsonl")
    parser.add_argument("--dpo-output", type=Path, default=REPO_ROOT / "data" / "dpo_pairs.jsonl")
    parser.add_argument("--stats", type=Path, default=REPO_ROOT / "benchmarks" / "training_dataset_stats.json")
    parser.add_argument("--allow-dirty-sft", action="store_true")
    parser.add_argument("--max-dpo-per-context", type=int, default=8)
    parser.add_argument("--train-tasks-manifest", type=Path, help="Only allow trace task IDs listed in this tasks.json")
    parser.add_argument("--holdout-tasks-manifest", type=Path, help="Hard-fail if any trace has a task ID in this holdout tasks.json")
    parser.add_argument("--require-hidden-verified", action="store_true", help="Require hidden_verified=True for SFT and DPO chosen")
    args = parser.parse_args()

    allowed = load_manifest_task_ids(args.train_tasks_manifest) if args.train_tasks_manifest else None
    forbidden = load_manifest_task_ids(args.holdout_tasks_manifest) if args.holdout_tasks_manifest else None
    try:
        stats = build_datasets(
            args.input, args.sft_output, args.dpo_output, args.stats,
            clean_only_sft=not args.allow_dirty_sft,
            max_dpo_per_context=args.max_dpo_per_context,
            allowed_task_ids=allowed,
            forbidden_task_ids=forbidden,
            require_hidden_verified=args.require_hidden_verified,
        )
    except ValueError as exc:
        raise SystemExit(str(exc))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
