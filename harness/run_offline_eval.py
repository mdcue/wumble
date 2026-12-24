import argparse
import csv
import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path
from urllib import request

DEFAULT_TASKS_ROOT = Path(r"D:\wumble\harness\eval_tasks")
DEFAULT_CSV_PATH = Path(r"D:\wumble\benchmarks\results.csv")
OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"

SYSTEM_PROMPT = (
    "You are Wumble. Reply with ONLY ONE JSON tool call per turn: "
    '{"name":"list_files","arguments":{}}, '
    '{"name":"read_file","arguments":{"path":"<file>"}}, '
    '{"name":"edit_file","arguments":{"path":"<file>","old":"...","new":"..."}}, '
    'or {"name":"run_command","arguments":{"command":"pytest"}}.'
)


def extract_tool_call(text: str) -> dict | None:
    cleaned = text.strip()
    match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", cleaned, re.S)
    if match:
        raw = match.group(1)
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


def chat(messages: list[dict], model: str, timeout: int = 120) -> tuple[str, int, int]:
    payload = {"model": model, "stream": False, "messages": messages}
    req = request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data.get("message", {}).get("content", "")
    eval_count = int(data.get("eval_count") or 0)
    eval_duration = int(data.get("eval_duration") or 0)
    return content, eval_count, eval_duration


def _maybe_unescape_literals(snippet: str, file_text: str) -> str:
    if "\\n" in snippet and "\\n" not in file_text:
        candidate = snippet.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")
        if candidate in file_text:
            return candidate
    return snippet


def is_within_dir(target: Path, root: Path) -> bool:
    try:
        target.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def list_workspace_files(work_dir: Path) -> list[str]:
    files = []
    for p in sorted(work_dir.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            files.append(p.relative_to(work_dir).as_posix())
    return files


def load_task_manifest(tasks_root: Path) -> dict[str, dict]:
    manifest_path = tasks_root / "tasks.json"
    if not manifest_path.exists():
        return {}
    items = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    return {item["id"]: item for item in items if isinstance(item, dict) and "id" in item}


def run_task(task_dir: Path, prompt: str, model: str, max_turns: int, timeout: int) -> dict:
    invalid_calls = 0
    total_calls = 0
    total_tokens = 0
    total_ns = 0
    passed = False
    turns_used = 0
    seen_missing_reads: set[str] = set()
    seen_failed_edits: set[tuple[str, str]] = set()
    seen_reads: set[str] = set()
    last_call_sig: str | None = None
    repeat_call_streak = 0
    recent_calls: list[str] = []
    attempted_edit_patches: set[tuple[str, str, str]] = set()

    with tempfile.TemporaryDirectory(prefix=f"wumble_{task_dir.name}_") as tmp:
        work_dir = Path(tmp) / task_dir.name
        shutil.copytree(task_dir, work_dir)
        available_files = list_workspace_files(work_dir)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"{prompt} Files in workspace: {', '.join(available_files)}",
            },
        ]

        for turn in range(1, max_turns + 1):
            turns_used = turn
            content, eval_count, eval_duration = chat(messages, model=model, timeout=timeout)
            total_tokens += eval_count
            total_ns += eval_duration
            messages.append({"role": "assistant", "content": content})

            call = extract_tool_call(content)
            total_calls += 1
            if not call:
                invalid_calls += 1
                logging.warning("[%s] Turn %d: invalid JSON -> %r", task_dir.name, turn, content)
                messages.append(
                    {"role": "user", "content": "Invalid JSON. Output only one valid tool call."}
                )
                continue

            name = call.get("name")
            args = call.get("arguments") or {}
            logging.info("[%s] Turn %d: %s %s", task_dir.name, turn, name, args)
            call_sig = f"{name}:{json.dumps(args, sort_keys=True, default=str)}"
            recent_calls.append(call_sig)
            if len(recent_calls) > 4:
                recent_calls.pop(0)
            is_two_cycle = (
                len(recent_calls) == 4
                and recent_calls[0] == recent_calls[2]
                and recent_calls[1] == recent_calls[3]
                and recent_calls[0] != recent_calls[1]
            )
            if is_two_cycle:
                tool_out = f"ERROR: alternating {name} loop detected. Stop repeating and try a different action."
                messages.append({"role": "user", "content": f"Tool output:\n{tool_out}"})
                continue

            if name == "list_files":
                files = list_workspace_files(work_dir)
                tool_out = "\n".join(files) if files else "(empty)"
                if (
                    len(messages) >= 2
                    and messages[-2].get("role") == "assistant"
                    and '"list_files"' in messages[-2].get("content", "")
                ):
                    tool_out += "\nHINT: Files are already listed above. Call read_file on one of them next."
            elif name == "read_file":
                rel_path = str(args.get("path", ""))
                target = work_dir / rel_path
                if not rel_path or not is_within_dir(target, work_dir) or not target.exists():
                    files_hint = ", ".join(list_workspace_files(work_dir))
                    if rel_path in seen_missing_reads:
                        tool_out = f"ERROR: already tried '{rel_path}'. Pick one from: {files_hint}"
                    else:
                        seen_missing_reads.add(rel_path)
                        tool_out = f"ERROR: invalid or missing path '{rel_path}'. Available files: {files_hint}"
                else:
                    tool_out = target.read_text(encoding="utf-8")
                    seen_reads.add(rel_path.replace("\\", "/").lstrip("./"))
            elif name == "edit_file":
                rel_path = str(args.get("path", ""))
                norm_path = rel_path.replace("\\", "/").lstrip("./")
                old = args.get("old", "")
                new = args.get("new", "")
                target = work_dir / rel_path
                if not rel_path or not is_within_dir(target, work_dir) or not target.exists():
                    files_hint = ", ".join(list_workspace_files(work_dir))
                    tool_out = f"ERROR: invalid or missing path '{rel_path}'. Available files: {files_hint}"
                elif not isinstance(old, str) or not isinstance(new, str):
                    tool_out = "ERROR: old/new must be strings"
                else:
                    if norm_path not in seen_reads:
                        tool_out = f"ERROR: call read_file on '{rel_path}' before editing it."
                        messages.append({"role": "user", "content": f"Tool output:\n{tool_out}"})
                        continue
                    norm_path = rel_path.replace("\\", "/").lstrip("./")
                    if Path(norm_path).name.startswith("test_"):
                        tool_out = f"ERROR: editing test file '{rel_path}' is disallowed; edit scoring.py instead."
                        messages.append({"role": "user", "content": f"Tool output:\n{tool_out}"})
                        continue
                    patch_key = (norm_path, old, new)
                    if patch_key in attempted_edit_patches:
                        tool_out = f"ERROR: patch already attempted on '{rel_path}'; try a different old/new edit."
                        messages.append({"role": "user", "content": f"Tool output:\n{tool_out}"})
                        continue
                    text = target.read_text(encoding="utf-8")
                    if old == new:
                        tool_out = "ERROR: old and new are identical; no change made."
                    norm_text = text.replace("\r\n", "\n")
                    norm_old = old.replace("\r\n", "\n")
                    norm_new = new.replace("\r\n", "\n")
                    if norm_old not in norm_text:
                        unescaped_old = _maybe_unescape_literals(norm_old, norm_text)
                        unescaped_new = _maybe_unescape_literals(norm_new, norm_text)
                        if unescaped_old in norm_text and unescaped_old != norm_old:
                            old, new = unescaped_old, unescaped_new
                            text = norm_text
                    elif old not in text:
                        key = (rel_path, old)
                        if key in seen_failed_edits:
                            tool_out = f"ERROR: old snippet not found again in {rel_path}. Read the file first and copy exact lines."
                        else:
                            seen_failed_edits.add(key)
                            tool_out = f"ERROR: old snippet not found in {rel_path}. Current content:\n{text}"
                    else:
                        attempted_edit_patches.add((rel_path.replace("\\", "/").lstrip("./"), old, new))
                        target.write_text(text.replace(old, new, 1), encoding="utf-8")
                        tool_out = "Updated file (1 replacement)."
            elif name == "run_command":
                cmd = str(args.get("command", "")).strip()
                if cmd.startswith("pytest"):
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
                    tool_out = f"ERROR: unsupported command '{cmd}' (only pytest is allowed in sandbox)"
            else:
                invalid_calls += 1
                tool_out = f"ERROR: unknown tool {name}"

            messages.append({"role": "user", "content": f"Tool output:\n{tool_out}"})

    tok_per_sec = (total_tokens / (total_ns / 1e9)) if total_ns > 0 else 0.0
    return {
        "task": task_dir.name,
        "passed": passed,
        "turns": turns_used,
        "total_calls": total_calls,
        "invalid_calls": invalid_calls,
        "tok_per_sec": tok_per_sec,
    }



def run_planning_task(task_dir: Path, prompt: str, model: str, timeout: int) -> dict:
    messages = [
        {"role": "system", "content": "You are Wumble. Give a concise, concrete engineering plan with exact files and steps."},
        {"role": "user", "content": prompt},
    ]
    content, eval_count, eval_duration = chat(messages, model=model, timeout=timeout)
    tok_per_sec = (eval_count / (eval_duration / 1e9)) if eval_duration > 0 else 0.0
    lower = content.lower()
    has_steps = any(k in lower for k in ("step", "1.", "- ", "cli", "argparse", "logging"))
    passed = len(content.strip()) >= 40 and has_steps
    return {
        "task": task_dir.name,
        "passed": passed,
        "turns": 1,
        "total_calls": 1,
        "invalid_calls": 0,
        "tok_per_sec": tok_per_sec,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run sandboxed offline Wumble eval tasks.")
    parser.add_argument("--model", default="wumble-4k:latest", help="Ollama model tag")
    parser.add_argument("--quant", default="Q4_K_M", help="Quantization label for results.csv")
    parser.add_argument("--ctx", type=int, default=16384, help="Context window label for results.csv")
    parser.add_argument("--max-turns", type=int, default=8, help="Max turns per task")
    parser.add_argument("--timeout", type=int, default=120, help="HTTP timeout per turn (seconds)")
    parser.add_argument("--tasks-root", type=Path, default=DEFAULT_TASKS_ROOT)
    parser.add_argument("--tasks", nargs="*", help="Specific task folder names to run")
    parser.add_argument("--include-planning", action="store_true", help="Include planning tasks in pytest eval")
    parser.add_argument("--planning-only", action="store_true", help="Evaluate only planning tasks")
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--log-jsonl", type=Path, help="Optional per-task JSONL output path")
    parser.add_argument("--no-csv", action="store_true", help="Skip appending to results.csv")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    args = parse_args()
    manifest = load_task_manifest(args.tasks_root)

    if args.tasks:
        task_dirs = [args.tasks_root / name for name in args.tasks]
    else:
        task_dirs = sorted(
            p for p in args.tasks_root.iterdir() if p.is_dir() and p.name.startswith("task_")
        )

    if not task_dirs:
        raise SystemExit(f"No task_* directories found under {args.tasks_root}")

    results = []
    skipped = []
    for task_dir in task_dirs:
        if not task_dir.exists():
            raise SystemExit(f"Missing task directory: {task_dir}")
        meta = manifest.get(task_dir.name, {})
        prompt = meta.get("prompt") or f"Fix the bug in {task_dir.name} so pytest passes."
        if args.planning_only:
            if meta.get("type") != "planning":
                skipped.append(task_dir.name)
                continue
            res = run_planning_task(task_dir, prompt=prompt, model=args.model, timeout=args.timeout)
            results.append(res)
            logging.info("Plan %s -> passed=%s tok/s=%.1f", res["task"], res["passed"], res["tok_per_sec"])
            continue
        if meta.get("type") == "planning" and not args.include_planning:
            skipped.append(task_dir.name)
            logging.info("Skipping %s (type=planning; pass --include-planning to run)", task_dir.name)
            continue
        res = run_task(task_dir, prompt=prompt, model=args.model, max_turns=args.max_turns, timeout=args.timeout)
        results.append(res)
        logging.info(
            "Task %s -> passed=%s turns=%d invalid=%d/%d tok/s=%.1f",
            res["task"],
            res["passed"],
            res["turns"],
            res["invalid_calls"],
            res["total_calls"],
            res["tok_per_sec"],
        )

    if not results:
        raise SystemExit("No executable tasks ran.")

    if args.log_jsonl:
        args.log_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.log_jsonl.open("a", encoding="utf-8") as f:
            for item in results:
                rec = {"date": date.today().isoformat(), "model": args.model, **item}
                f.write(json.dumps(rec) + "\n")

    task_count = len(results)
    pass_rate = sum(1 for r in results if r["passed"]) / task_count
    total_calls = sum(r["total_calls"] for r in results)
    invalid_calls = sum(r["invalid_calls"] for r in results)
    invalid_rate = (invalid_calls / total_calls) if total_calls else 1.0
    avg_turns = sum(r["turns"] for r in results) / task_count
    rates_with_speed = [r["tok_per_sec"] for r in results if r["tok_per_sec"] > 0]
    avg_tok_per_sec = (sum(rates_with_speed) / len(rates_with_speed)) if rates_with_speed else 0.0

    print(
        f"Summary ({task_count} tasks, skipped={skipped}): pass_rate={pass_rate:.2f} "
        f"invalid_tool_rate={invalid_rate:.2f} avg_turns={avg_turns:.1f} tok_per_sec={avg_tok_per_sec:.1f}"
    )

    if not args.no_csv:
        args.results_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.results_csv.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                date.today().isoformat(),
                ("planning_eval" if args.planning_only else "multi_task_shim"),
                args.model,
                args.quant,
                args.ctx,
                f"{pass_rate:.2f}",
                f"{invalid_rate:.2f}",
                f"{avg_turns:.1f}",
                f"{avg_tok_per_sec:.1f}",
                f"tasks={[r['task'] for r in results]} skipped={skipped}",
            ])


if __name__ == "__main__":
    main()


