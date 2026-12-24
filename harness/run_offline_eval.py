import json
import re
import subprocess
import sys
from pathlib import Path
from urllib import request

def extract_tool_call(text: str) -> dict | None:
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)
    raw = m.group(1) if m else text.strip()
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if isinstance(obj, dict) and "name" in obj and "arguments" in obj:
        return obj
    return None

def main() -> None:
    task_dir = Path(r"D:\wumble\harness\eval_tasks\task_02_bugfix")
    payload = {
        "model": "wumble-4k:latest",
        "stream": False,
        "messages": [{"role": "user", "content": "Read calc.py and return only a JSON tool call."}],
    }
    req = request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data.get("message", {}).get("content", "")
    call = extract_tool_call(content)
    print("Parsed call:", call)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(task_dir)],
        capture_output=True,
        text=True,
    )
    print("pytest exit:", proc.returncode)

if __name__ == "__main__":
    main()
