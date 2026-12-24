import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

SEED_RECORD = {
    "messages": [
        {"role": "system", "content": "Always read a file before editing. Form a brief <plan>, apply minimal edits, and run pytest."},
        {"role": "user", "content": "Fix the off-by-one bug in calc.py so pytest passes."},
        {"role": "assistant", "content": "Read calc.py first.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "calc.py"})}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "def clamp(val, lo, hi):\n    if val < lo:\n        return lo\n    if val > hi:\n        return hi - 1\n    return val\n"},
        {"role": "assistant", "content": "Patch return hi - 1 to return hi.", "tool_calls": [{"id": "call_2", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "calc.py", "old": "return hi - 1", "new": "return hi"})}}]},
        {"role": "tool", "tool_call_id": "call_2", "content": "Updated calc.py (1 replacement)."},
        {"role": "assistant", "content": "Run pytest.", "tool_calls": [{"id": "call_3", "type": "function", "function": {"name": "run_command", "arguments": json.dumps({"command": "pytest"})}}]},
        {"role": "tool", "tool_call_id": "call_3", "content": "1 passed in 0.12s"},
        {"role": "assistant", "content": "Fixed clamp() and verified pytest passes."},
    ],
    "metadata": {"task_id": "task_02_bugfix", "verified": True},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Write one schema-valid seed trace.")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data" / "raw_trajectories.jsonl")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(SEED_RECORD, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
