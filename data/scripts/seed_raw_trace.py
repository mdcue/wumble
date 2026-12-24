import json
from pathlib import Path

rec = {
    "messages": [
        {"role": "system", "content": "Always read a file before editing. Form a brief <plan>, apply minimal edits, and run pytest."},
        {"role": "user", "content": "Fix the off-by-one bug in calc.py so pytest passes."},
        {"role": "assistant", "content": "<plan>Read calc.py, fix return hi - 1, run pytest.</plan>", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "calc.py"})}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "def clamp(val, lo, hi):\n    if val < lo:\n        return lo\n    if val > hi:\n        return hi - 1\n    return val\n"},
        {"role": "assistant", "content": "Patching return hi - 1 to return hi.", "tool_calls": [{"id": "call_2", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "calc.py", "old": "return hi - 1", "new": "return hi"})}}]},
        {"role": "tool", "tool_call_id": "call_2", "content": "Updated calc.py (1 line changed)."},
        {"role": "assistant", "content": "Running pytest.", "tool_calls": [{"id": "call_3", "type": "function", "function": {"name": "run_command", "arguments": json.dumps({"command": "pytest"})}}]},
        {"role": "tool", "tool_call_id": "call_3", "content": "1 passed in 0.12s"},
        {"role": "assistant", "content": "Fixed clamp() and verified pytest passes."}
    ],
    "metadata": {"task_id": "task_02_bugfix", "verified": True}
}
out = Path(r"D:\wumble\data\raw_trajectories.jsonl")
out.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
