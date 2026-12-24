import csv
import json
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path
from urllib import request

def extract_tool_call(text: str) -> dict | None:
    cleaned = text.strip()
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", cleaned, re.S)
    if m:
        raw = m.group(1)
    else:
        fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.S)
        raw = fence.group(1) if fence else cleaned
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    if "name" in obj and "arguments" in obj:
        return obj
    fn = obj.get("function")
    if isinstance(fn, dict) and "name" in fn and "arguments" in fn:
        return {"name": fn["name"], "arguments": fn["arguments"]}
    return None

def chat(messages: list[dict], model: str = "wumble-4k:latest") -> str:
    payload = {"model": model, "stream": False, "messages": messages}
    req = request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("message", {}).get("content", "")

def main() -> None:
    src_dir = Path(r"D:\wumble\harness\eval_tasks\task_02_bugfix")
    model = "wumble-4k:latest"
    max_turns = 4
    invalid_calls = 0
    total_calls = 0
    passed = False

    with tempfile.TemporaryDirectory(prefix="wumble_eval_") as tmp:
        work_dir = Path(tmp) / "task_02_bugfix"
        shutil.copytree(src_dir, work_dir)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are Wumble. Reply with ONLY ONE JSON tool call per turn: "
                    '{"name":"read_file","arguments":{"path":"calc.py"}}, '
                    '{"name":"edit_file","arguments":{"path":"calc.py","old":"...","new":"..."}}, '
                    'or {"name":"run_command","arguments":{"command":"pytest"}}.'
                ),
            },
            {"role": "user", "content": "Fix the off-by-one bug in calc.py so pytest passes."},
        ]

        for turn in range(1, max_turns + 1):
            content = chat(messages, model=model)
            messages.append({"role": "assistant", "content": content})
            call = extract_tool_call(content)
            total_calls += 1
            if not call:
                invalid_calls += 1
                print(f"Turn {turn}: invalid tool call -> {content!r}")
                messages.append({"role": "user", "content": "Invalid JSON. Output only one valid tool call."})
                continue

            name = call.get("name")
            args = call.get("arguments") or {}
            print(f"Turn {turn}: {name} {args}")

            if name == "read_file":
                target = (work_dir / args.get("path", "")).resolve()
                if not str(target).startswith(str(work_dir.resolve())) or not target.exists():
                    tool_out = "ERROR: invalid or missing path"
                else:
                    tool_out = target.read_text(encoding="utf-8")
            elif name == "edit_file":
                target = (work_dir / args.get("path", "")).resolve()
                old = args.get("old", "")
                new = args.get("new", "")
                if not str(target).startswith(str(work_dir.resolve())) or not target.exists():
                    tool_out = "ERROR: invalid or missing path"
                else:
                    text = target.read_text(encoding="utf-8")
                    if old not in text:
                        tool_out = "ERROR: old snippet not found"
                    else:
                        target.write_text(text.replace(old, new, 1), encoding="utf-8")
                        tool_out = "Updated file (1 replacement)."
            elif name == "run_command":
                proc = subprocess.run(
                    [sys.executable, "-m", "pytest", str(work_dir)],
                    capture_output=True,
                    text=True,
                )
                tool_out = (proc.stdout + proc.stderr).strip()
                if proc.returncode == 0:
                    passed = True
                    break
            else:
                invalid_calls += 1
                tool_out = f"ERROR: unknown tool {name}"

            messages.append({"role": "user", "content": f"Tool output:\n{tool_out}"})

    invalid_rate = (invalid_calls / total_calls) if total_calls else 1.0
    pass_rate = 1.0 if passed else 0.0
    print(f"Result: passed={passed} turns={turn} invalid_tool_rate={invalid_rate:.2f}")

    csv_path = Path(r"D:\wumble\benchmarks\results.csv")
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            date.today().isoformat(),
            "shim_loop",
            model,
            "Q4_K_M",
            16384,
            f"{pass_rate:.2f}",
            f"{invalid_rate:.2f}",
            turn,
            0.0,
            "sandboxed offline shim loop on task_02_bugfix",
        ])

if __name__ == "__main__":
    main()
