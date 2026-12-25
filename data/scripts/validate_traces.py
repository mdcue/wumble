import argparse
import json
import logging
from collections import Counter
from pathlib import Path

logger = logging.getLogger("wumble-validator")
REPO_ROOT = Path(__file__).resolve().parents[2]
VALID_ROLES = {"system", "user", "assistant", "tool"}


def validate_record(record: dict, strict_verified: bool = False) -> tuple[bool, str]:
    if not isinstance(record, dict):
        return False, "record_not_dict"
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return False, "missing_or_short_messages"
    roles = []
    for msg in messages:
        if not isinstance(msg, dict):
            return False, "message_not_dict"
        role = msg.get("role")
        if role not in VALID_ROLES:
            return False, f"invalid_role:{role}"
        content = msg.get("content")
        tool_calls = msg.get("tool_calls")
        if (not isinstance(content, str) or not content.strip()) and not tool_calls:
            return False, "empty_message"
        roles.append(role)
    if roles[0] not in {"system", "user"}:
        return False, "bad_start_role"
    if roles[-1] != "assistant":
        return False, "bad_end_role"
    if "assistant" not in roles:
        return False, "no_assistant_turn"
    meta = record.get("metadata", {})
    if strict_verified:
        if not isinstance(meta, dict) or meta.get("verified") is not True:
            return False, "unverified_trace"
    elif isinstance(meta, dict) and meta.get("verified") is False:
        return False, "unverified_trace"
    return True, "ok"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Validate and filter Wumble chat traces.")
    parser.add_argument("--input", type=Path, default=REPO_ROOT / "data" / "raw_trajectories.jsonl")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data" / "trajectories.jsonl")
    parser.add_argument("--stats", type=Path, default=REPO_ROOT / "benchmarks" / "dataset_stats.json")
    parser.add_argument("--strict-verified", action="store_true")
    args = parser.parse_args()

    kept = dropped = total_chars = 0
    reasons: Counter[str] = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open("r", encoding="utf-8-sig") as fin, args.output.open("w", encoding="utf-8", newline="\n") as fout:
        for line_num, raw_line in enumerate(fin, start=1):
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError:
                dropped += 1
                reasons["invalid_json"] += 1
                logger.warning("Line %d dropped: invalid JSON", line_num)
                continue
            ok, reason = validate_record(record, strict_verified=args.strict_verified)
            if not ok:
                dropped += 1
                reasons[reason] += 1
                continue
            serialized = json.dumps({"messages": record["messages"]}, ensure_ascii=False)
            fout.write(serialized + "\n")
            kept += 1
            total_chars += len(serialized)
    stats = {
        "kept_rows": kept,
        "dropped_rows": dropped,
        "approx_total_tokens": round(total_chars / 4),
        "drop_reasons": dict(reasons),
    }
    with args.stats.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(stats, indent=2) + "\n")
    logger.info("Kept: %d | Dropped: %d", kept, dropped)


if __name__ == "__main__":
    main()
