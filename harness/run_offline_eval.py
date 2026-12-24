import argparse
import csv
import fnmatch
import hashlib
import json
import logging
import os
import posixpath
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib import request

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TASKS_ROOT = REPO_ROOT / "harness" / "eval_tasks"
DEFAULT_CSV_PATH = REPO_ROOT / "benchmarks" / "results.csv"
OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"

# search_text and write_file are supported if called, but kept out of the default
# prompt so baseline action-space comparisons do not change simultaneously.
SYSTEM_PROMPT = (
    "You are Wumble. Reply with ONLY ONE JSON tool call per turn: "
    '{"name":"list_files","arguments":{}}, '
    '{"name":"read_file","arguments":{"path":"<file>"}}, '
    '{"name":"edit_file","arguments":{"path":"<file>","old":"...","new":"..."}}, '
    'or {"name":"run_command","arguments":{"command":"pytest"}}. '
    "Keep existing function signatures unchanged; run pytest after editing."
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


def chat(
    messages: list[dict],
    model: str,
    timeout: int = 120,
    seed: int | None = None,
    temperature: float | None = None,
) -> tuple[str, int, int]:
    payload: dict = {"model": model, "stream": False, "messages": messages}
    options: dict = {}
    if seed is not None:
        options["seed"] = seed
    if temperature is not None:
        options["temperature"] = temperature
    if options:
        payload["options"] = options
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


def _unescape_literals(snippet: str) -> str:
    return snippet.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")


def _maybe_unescape_literals(snippet: str, file_text: str) -> str:
    if ("\\n" in snippet or "\\t" in snippet) and "\\n" not in file_text:
        candidate = _unescape_literals(snippet)
        if candidate in file_text:
            return candidate
    return snippet


def is_within_dir(target: Path, root: Path) -> bool:
    try:
        target.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _normalize_rel_path(raw_path: object) -> str | None:
    """Canonical workspace-relative POSIX path, or None for absolute/parent-escape paths."""
    raw = str(raw_path or "").strip()
    if not raw or "\x00" in raw or raw.startswith(("/", "\\")):
        return None
    win_path = PureWindowsPath(raw)
    if win_path.drive or win_path.root:
        return None
    norm = posixpath.normpath(raw.replace("\\", "/"))
    if norm in ("", ".") or norm == ".." or norm.startswith("../"):
        return None
    return PurePosixPath(norm).as_posix()


def _resolve_workspace_path(work_dir: Path, raw_path: object, allow_root: bool = False) -> tuple[Path, str] | None:
    raw = str(raw_path or "").strip()
    if allow_root and raw in ("", "."):
        root = work_dir.resolve()
        return root, "."
    norm_path = _normalize_rel_path(raw)
    if norm_path is None:
        return None
    target = (work_dir / norm_path).resolve()
    if not is_within_dir(target, work_dir):
        return None
    # Canonicalize through the resolved path so ./, ../ inside root, and \ aliases agree.
    canonical = target.relative_to(work_dir.resolve()).as_posix()
    return target, canonical


def _is_test_file(norm_path: str) -> bool:
    return fnmatch.fnmatch(PurePosixPath(norm_path).name.lower(), "test_*.py")


def _editable_source_files(work_dir: Path) -> list[str]:
    return [f for f in list_workspace_files(work_dir) if f.endswith(".py") and not _is_test_file(f)]


def list_workspace_files(work_dir: Path) -> list[str]:
    files = []
    for p in sorted(work_dir.rglob("*")):
        if p.is_file() and not any(part in ("__pycache__", ".pytest_cache", ".git") for part in p.parts):
            files.append(p.relative_to(work_dir).as_posix())
    return files


def load_task_manifest(tasks_root: Path) -> dict[str, dict]:
    manifest_path = tasks_root / "tasks.json"
    if not manifest_path.exists():
        return {}
    items = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    return {item["id"]: item for item in items if isinstance(item, dict) and "id" in item}


def _protected_test_hashes(work_dir: Path) -> dict[str, str]:
    hashes = {}
    for p in work_dir.rglob("*"):
        if p.is_file() and _is_test_file(p.relative_to(work_dir).as_posix()):
            hashes[p.relative_to(work_dir).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def _protected_tests_intact(work_dir: Path, expected: dict[str, str]) -> bool:
    return _protected_test_hashes(work_dir) == expected


def _run_pytest(
    work_dir: Path,
    protected_hashes: dict[str, str],
    pytest_timeout: int = 30,
) -> tuple[str, bool]:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=work_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=pytest_timeout,
        )
    except subprocess.TimeoutExpired:
        return f"ERROR: pytest timed out after {pytest_timeout}s (possible infinite loop).", False
    output = ((proc.stdout or "") + (proc.stderr or "")).strip()
    if not _protected_tests_intact(work_dir, protected_hashes):
        return "ERROR: protected test files were modified; pytest result rejected.", False
    return output, proc.returncode == 0


def _search_text(work_dir: Path, args: dict, max_results: int = 60) -> tuple[str, bool]:
    query = args.get("query")
    if not isinstance(query, str) or not query:
        return "ERROR: search_text requires a non-empty string 'query'.", False
    try:
        limit = min(max(int(args.get("max_results", max_results)), 1), 200)
    except (TypeError, ValueError):
        limit = max_results
    resolved = _resolve_workspace_path(work_dir, args.get("path", "."), allow_root=True)
    if resolved is None or not resolved[0].exists():
        return f"ERROR: invalid search path '{args.get('path', '')}'.", False
    root = resolved[0]
    candidates = [root] if root.is_file() else sorted(root.rglob("*"))
    matches: list[str] = []
    for path in candidates:
        if not path.is_file() or not is_within_dir(path, work_dir):
            continue
        if any(part in ("__pycache__", ".pytest_cache", ".git") for part in path.parts):
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="strict").splitlines()
        except (UnicodeDecodeError, OSError):
            continue
        rel = path.relative_to(work_dir.resolve()).as_posix()
        for lineno, line in enumerate(lines, start=1):
            if query in line:
                matches.append(f"{rel}:{lineno}:{line}")
                if len(matches) >= limit:
                    return "\n".join(matches) + f"\n(truncated at {limit} matches)", True
    return ("\n".join(matches) if matches else f"No matches for {query!r}."), True


def run_task(
    task_dir: Path,
    prompt: str,
    model: str,
    max_turns: int,
    timeout: int,
    seed: int | None = None,
    temperature: float | None = None,
    max_stalls: int = 2,
    max_auto_tests: int = 3,
    pytest_timeout: int = 30,
    include_trace: bool = False,
) -> dict:
    invalid_calls = 0
    total_calls = 0
    total_tokens = 0
    total_ns = 0
    passed = False
    turns_used = 0
    stop_reason = "max_turns"
    edits_applied = 0
    rejected_edits = 0
    edits_since_test = 0
    auto_pytest_runs = 0
    non_progress = 0
    seen_missing_reads: set[str] = set()
    seen_reads: set[str] = set()
    recent_calls: list[str] = []
    attempted_edit_patches: set[tuple[str, str, str]] = set()
    turn_details: list[dict] = []

    with tempfile.TemporaryDirectory(prefix=f"wumble_{task_dir.name}_") as tmp:
        work_dir = Path(tmp) / task_dir.name
        shutil.copytree(task_dir, work_dir)
        protected_hashes = _protected_test_hashes(work_dir)
        available_files = list_workspace_files(work_dir)
        files_hint = ", ".join(available_files)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{prompt} Files in workspace: {files_hint}"},
        ]

        for turn in range(1, max_turns + 1):
            turns_used = turn
            content, eval_count, eval_duration = chat(
                messages,
                model=model,
                timeout=timeout,
                seed=seed,
                temperature=temperature,
            )
            total_tokens += eval_count
            total_ns += eval_duration
            context_before = [dict(m) for m in messages]
            messages.append({"role": "assistant", "content": content})

            call = extract_tool_call(content)
            total_calls += 1
            extra_feedback: str | None = None
            tool_out = ""

            if not call:
                invalid_calls += 1
                non_progress += 1
                tool_out = "Invalid JSON. Output only one valid tool call."
                logging.warning("[%s] Turn %d: invalid JSON -> %r", task_dir.name, turn, content)
                messages.append({"role": "user", "content": tool_out})
            else:
                name = call.get("name")
                args = call.get("arguments")
                logging.info("[%s] Turn %d: %s %s", task_dir.name, turn, name, args)
                if not isinstance(args, dict):
                    invalid_calls += 1
                    non_progress += 1
                    tool_out = "ERROR: arguments must be a JSON object"
                else:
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
                        non_progress += 1
                        rejected_edits += int(name in ("edit_file", "write_file"))
                        tool_out = f"ERROR: alternating {name} loop detected. Stop repeating and try a different action."
                    elif name == "list_files":
                        files = list_workspace_files(work_dir)
                        tool_out = "\n".join(files) if files else "(empty)"
                        if len(messages) >= 4 and messages[-4].get("role") == "assistant" and '"list_files"' in messages[-4].get("content", ""):
                            tool_out += "\nHINT: Files are already listed above. Call read_file on one of them next."
                    elif name == "search_text":
                        tool_out, search_ok = _search_text(work_dir, args)
                        if not search_ok:
                            non_progress += 1
                    elif name == "read_file":
                        rel_path = str(args.get("path", ""))
                        resolved = _resolve_workspace_path(work_dir, rel_path)
                        if resolved is None or not resolved[0].is_file():
                            if rel_path in seen_missing_reads:
                                tool_out = f"ERROR: already tried '{rel_path}'. Pick one from: {files_hint}"
                            else:
                                seen_missing_reads.add(rel_path)
                                tool_out = f"ERROR: invalid or missing path '{rel_path}'. Available files: {files_hint}"
                            non_progress += 1
                        else:
                            target, norm_path = resolved
                            tool_out = target.read_text(encoding="utf-8").replace("\r\n", "\n")
                            seen_reads.add(norm_path)
                    elif name in ("edit_file", "write_file"):
                        rel_path = str(args.get("path", ""))
                        resolved = _resolve_workspace_path(work_dir, rel_path)
                        tool_out = ""
                        if resolved is None or not resolved[0].is_file():
                            tool_out = f"ERROR: invalid or missing path '{rel_path}'. Available files: {files_hint}"
                        else:
                            target, norm_path = resolved
                            text = target.read_text(encoding="utf-8").replace("\r\n", "\n")
                            if _is_test_file(norm_path):
                                tool_out = f"ERROR: editing test file '{rel_path}' is disallowed. Edit a source file instead: {', '.join(_editable_source_files(work_dir))}"
                            elif norm_path not in seen_reads:
                                tool_out = f"ERROR: call read_file on '{norm_path}' before editing it."
                            elif name == "write_file":
                                content_arg = args.get("content")
                                if not isinstance(content_arg, str) or not content_arg.strip():
                                    tool_out = "ERROR: write_file requires non-empty string 'content'."
                                elif len(content_arg) > 200_000:
                                    tool_out = "ERROR: write_file content exceeds 200000 character limit."
                                else:
                                    new_text = content_arg.replace("\r\n", "\n")
                                    patch_key = (norm_path, text, new_text)
                                    if new_text == text:
                                        tool_out = "ERROR: content is identical to the current file; no change made."
                                    elif patch_key in attempted_edit_patches:
                                        tool_out = f"ERROR: write already attempted on '{norm_path}'; run pytest or read the file again."
                                    else:
                                        attempted_edit_patches.add(patch_key)
                                        target.write_text(new_text, encoding="utf-8")
                                        tool_out = f"Wrote file '{norm_path}' (full replacement). Next, run pytest via run_command."
                            else:
                                old = args.get("old", "")
                                new = args.get("new", "")
                                if not isinstance(old, str) or not isinstance(new, str):
                                    tool_out = "ERROR: old/new must be strings"
                                else:
                                    norm_old = old.replace("\r\n", "\n")
                                    norm_new = new.replace("\r\n", "\n")
                                    if norm_old not in text:
                                        unescaped_old = _maybe_unescape_literals(norm_old, text)
                                        if unescaped_old != norm_old:
                                            norm_old = unescaped_old
                                            norm_new = _unescape_literals(norm_new)
                                    patch_key = (norm_path, norm_old, norm_new)
                                    if norm_old == norm_new:
                                        tool_out = "ERROR: old and new are identical; no change made."
                                    elif patch_key in attempted_edit_patches:
                                        tool_out = f"ERROR: patch already attempted on '{norm_path}'; try a different old/new edit or run pytest."
                                    else:
                                        # Record before matching/writing so failed patches are deduped too.
                                        attempted_edit_patches.add(patch_key)
                                        if norm_old not in text:
                                            tool_out = f"ERROR: old snippet not found in {norm_path}. Current content:\n{text}"
                                        else:
                                            target.write_text(text.replace(norm_old, norm_new, 1), encoding="utf-8")
                                            tool_out = f"Updated file '{norm_path}' (1 replacement). Next, run pytest via run_command."

                        if tool_out.startswith("ERROR:"):
                            rejected_edits += 1
                            non_progress += 1
                        else:
                            edits_applied += 1
                            edits_since_test += 1
                            non_progress = 0
                            if edits_since_test >= 3:
                                pytest_out, pytest_ok = _run_pytest(work_dir, protected_hashes, pytest_timeout)
                                edits_since_test = 0
                                non_progress = 0
                                extra_feedback = f"Automatic verification after 3 unverified edits:\n{pytest_out}"
                                if pytest_ok:
                                    passed = True
                    elif name == "run_command":
                        cmd = str(args.get("command", "")).strip()
                        if cmd == "pytest" or cmd.startswith("pytest "):
                            tool_out, pytest_ok = _run_pytest(work_dir, protected_hashes, pytest_timeout)
                            edits_since_test = 0
                            non_progress = 0
                            if pytest_ok:
                                passed = True
                        else:
                            non_progress += 1
                            tool_out = f"ERROR: unsupported command '{cmd}' (only pytest is allowed in sandbox)"
                    else:
                        invalid_calls += 1
                        non_progress += 1
                        tool_out = f"ERROR: unknown tool {name}"

                messages.append({"role": "user", "content": f"Tool output:\n{tool_out}"})

            if include_trace:
                turn_details.append({
                    "turn": turn,
                    "context": context_before,
                    "response": content,
                    "call": call,
                    "tool_out": tool_out,
                    "rejected": bool(not call or tool_out.startswith("ERROR:")),
                })

            if passed:
                stop_reason = "pytest_passed"
                break
            if extra_feedback:
                messages.append({"role": "user", "content": extra_feedback})

            if non_progress >= max(1, max_stalls):
                if auto_pytest_runs >= max(0, max_auto_tests):
                    stop_reason = "stall_cap"
                    messages.append({"role": "user", "content": "STALL LIMIT REACHED: repeated rejected or non-progress actions after automatic pytest feedback."})
                    break
                pytest_out, pytest_ok = _run_pytest(work_dir, protected_hashes, pytest_timeout)
                auto_pytest_runs += 1
                edits_since_test = 0
                non_progress = 0
                messages.append({
                    "role": "user",
                    "content": (
                        "Tool output (automatic pytest because the last edits did not advance):\n"
                        f"{pytest_out}\n"
                        "Do NOT repeat rejected patches. Read the target source file, make a minimal edit that fixes the failing assertion, then call run_command pytest."
                    ),
                })
                if pytest_ok:
                    passed = True
                    stop_reason = "pytest_passed"
                    break

    tok_per_sec = (total_tokens / (total_ns / 1e9)) if total_ns > 0 else 0.0
    result = {
        "task": task_dir.name,
        "passed": passed,
        "turns": turns_used,
        "total_calls": total_calls,
        "invalid_calls": invalid_calls,
        "tok_per_sec": tok_per_sec,
        "stop_reason": stop_reason,
        "edits_applied": edits_applied,
        "rejected_edits": rejected_edits,
        "auto_pytest_runs": auto_pytest_runs,
    }
    if include_trace:
        result["trace"] = {
            "pytest_verified": bool(passed and stop_reason == "pytest_passed"),
            "messages": messages,
            "turn_details": turn_details,
        }
    return result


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
        "task": task_dir.name, "passed": passed, "turns": 1, "total_calls": 1,
        "invalid_calls": 0, "tok_per_sec": tok_per_sec, "stop_reason": "planning_complete",
        "edits_applied": 0, "rejected_edits": 0, "auto_pytest_runs": 0,
    }


def _summarize(results: list[dict]) -> dict:
    task_count = len(results)
    pass_rate = sum(1 for r in results if r["passed"]) / task_count
    total_calls = sum(r["total_calls"] for r in results)
    invalid_calls = sum(r["invalid_calls"] for r in results)
    invalid_rate = (invalid_calls / total_calls) if total_calls else 1.0
    avg_turns = sum(r["turns"] for r in results) / task_count
    speeds = [r["tok_per_sec"] for r in results if r["tok_per_sec"] > 0]
    avg_speed = (sum(speeds) / len(speeds)) if speeds else 0.0
    return {"pass_rate": pass_rate, "invalid_rate": invalid_rate, "avg_turns": avg_turns, "tok_per_sec": avg_speed}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run sandboxed offline Wumble eval tasks.")
    parser.add_argument("--model", default="wumble-4k:latest", help="Ollama model tag")
    parser.add_argument("--quant", default="Q4_K_M", help="Quantization label for results.csv")
    parser.add_argument("--ctx", type=int, default=16384, help="Context window label for results.csv")
    parser.add_argument("--max-turns", type=int, default=8, help="Max turns per task")
    parser.add_argument("--timeout", type=int, default=120, help="HTTP timeout per turn (seconds)")
    parser.add_argument("--pytest-timeout", type=int, default=30, help="Timeout per pytest run (seconds)")
    parser.add_argument("--max-stalls", type=int, default=2, help="Non-progress turns before automatic pytest")
    parser.add_argument("--max-auto-tests", type=int, default=3, help="Auto-pytest budget before stall_cap stop")
    parser.add_argument("--seeds", nargs="+", type=int, help="Ollama seeds to run for multi-seed variance")
    parser.add_argument("--temperature", type=float, help="Override model temperature (omit to inherit Modelfile)")
    parser.add_argument("--tasks-root", type=Path, default=DEFAULT_TASKS_ROOT)
    parser.add_argument("--tasks", nargs="*", help="Specific task folder names to run")
    parser.add_argument("--include-planning", action="store_true", help="Include planning tasks in pytest eval")
    parser.add_argument("--planning-only", action="store_true", help="Evaluate only planning tasks")
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--log-jsonl", type=Path, help="Optional per-task summary JSONL output path")
    parser.add_argument("--trace-jsonl", type=Path, help="Optional rich conversation/turn trace JSONL for SFT/DPO")
    parser.add_argument("--no-csv", action="store_true", help="Skip appending to results.csv")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    args = parse_args()
    manifest = load_task_manifest(args.tasks_root)
    if args.tasks:
        task_dirs = [args.tasks_root / name for name in args.tasks]
    else:
        task_dirs = sorted(p for p in args.tasks_root.iterdir() if p.is_dir() and p.name.startswith("task_"))
    if not task_dirs:
        raise SystemExit(f"No task_* directories found under {args.tasks_root}")
    for task_dir in task_dirs:
        if not task_dir.exists():
            raise SystemExit(f"Missing task directory: {task_dir}")

    plan = []
    skipped = []
    for task_dir in task_dirs:
        meta = manifest.get(task_dir.name, {})
        prompt = meta.get("prompt") or f"Fix the bug in {task_dir.name} so pytest passes."
        if args.planning_only and meta.get("type") != "planning":
            skipped.append(task_dir.name)
            continue
        if meta.get("type") == "planning" and not args.planning_only and not args.include_planning:
            skipped.append(task_dir.name)
            continue
        plan.append((task_dir, prompt, meta.get("type") == "planning"))
    if not plan:
        raise SystemExit("No executable tasks ran.")

    seeds = args.seeds if args.seeds else [None]
    summaries = []
    all_records = []
    trace_records = []
    for seed in seeds:
        results = []
        for task_dir, prompt, is_planning in plan:
            if is_planning:
                res = run_planning_task(task_dir, prompt=prompt, model=args.model, timeout=args.timeout)
            else:
                res = run_task(
                    task_dir, prompt=prompt, model=args.model, max_turns=args.max_turns,
                    timeout=args.timeout, seed=seed, temperature=args.temperature,
                    max_stalls=args.max_stalls, max_auto_tests=args.max_auto_tests,
                    pytest_timeout=args.pytest_timeout,
                    include_trace=bool(args.trace_jsonl),
                )
            if args.trace_jsonl and not is_planning:
                trace = res.pop("trace")
                trace_records.append({
                    "date": date.today().isoformat(),
                    "model": args.model,
                    "seed": seed,
                    "temperature": args.temperature,
                    "task": task_dir.name,
                    "prompt": prompt,
                    "passed": res["passed"],
                    "pytest_verified": trace["pytest_verified"],
                    "stop_reason": res["stop_reason"],
                    "turns": res["turns"],
                    "messages": trace["messages"],
                    "turn_details": trace["turn_details"],
                })
            res.pop("trace", None)
            res["seed"] = seed
            results.append(res)
            logging.info(
                "seed=%s task=%s passed=%s turns=%d stop=%s tok/s=%.1f",
                seed, res["task"], res["passed"], res["turns"], res["stop_reason"], res["tok_per_sec"],
            )

        summary = _summarize(results)
        summaries.append(summary["pass_rate"])
        all_records.extend({"date": date.today().isoformat(), "model": args.model, **r} for r in results)
        print(
            f"Summary (seed={seed}, {len(results)} tasks, skipped={skipped}): "
            f"pass_rate={summary['pass_rate']:.2f} invalid_tool_rate={summary['invalid_rate']:.2f} "
            f"avg_turns={summary['avg_turns']:.1f} tok_per_sec={summary['tok_per_sec']:.1f}"
        )
        if not args.no_csv:
            args.results_csv.parent.mkdir(parents=True, exist_ok=True)
            notes = f"seed={seed} tasks={[r['task'] for r in results]} skipped={skipped}"
            with args.results_csv.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    date.today().isoformat(), "planning_eval" if args.planning_only else "multi_task_shim",
                    args.model, args.quant, args.ctx, f"{summary['pass_rate']:.2f}",
                    f"{summary['invalid_rate']:.2f}", f"{summary['avg_turns']:.1f}",
                    f"{summary['tok_per_sec']:.1f}", notes,
                ])

    if args.log_jsonl:
        args.log_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.log_jsonl.open("a", encoding="utf-8", newline="\n") as f:
            for rec in all_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if args.trace_jsonl and trace_records:
        args.trace_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.trace_jsonl.open("a", encoding="utf-8", newline="\n") as f:
            for rec in trace_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if len(seeds) > 1:
        mean_rate = statistics.fmean(summaries)
        std_rate = statistics.pstdev(summaries)
        print(
            f"Multi-seed pass rate ({len(seeds)} seeds): mean={mean_rate:.3f} "
            f"std={std_rate:.3f} min={min(summaries):.3f} max={max(summaries):.3f} rates={summaries}"
        )


if __name__ == "__main__":
    main()
