import json
import re
import subprocess
import sys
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

def main() -> None:
    task_dir = Path(r"D:\wumble\harness\eval_tasks\task_02_bugfix")
    payload = {
        "model": "wumble-4k:latest",
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": "Respond only with JSON: {\"name\": \"read_file\", \"arguments\": {\"path\": \"calc.py\"}}",
            },
            {"role": "user", "content": "Read calc.py"},
        ],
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
    print("Raw content:", content)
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
