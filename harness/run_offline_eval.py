import argparse
import csv
import difflib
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
import time
from datetime import date
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib import request
from urllib.error import HTTPError, URLError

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

# Optional constrained-decoding schema for /api/chat (format parameter).
# Constrains syntax/escaping only; the harness still validates tool arguments.
TOOL_JSON_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "name": {
            "type": "string",
            "enum": ["list_files", "read_file", "edit_file", "run_command"],
        },
        "arguments": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old": {"type": "string"},
                "new": {"type": "string"},
                "command": {"type": "string"},
            },
        },
    },
    "required": ["name", "arguments"],
    "additionalProperties": False,
}

# Opt-in agent scaffold v2 (--agent-v2): preloaded source context + explicit finish
# tool + prompt-level edge-case audit before stopping on visible pytest.
SYSTEM_PROMPT_AGENT_V2 = (
    "You are Wumble. Reply with ONLY ONE JSON tool call per turn: "
    '{"name":"edit_file","arguments":{"path":"<source.py>","old":"...","new":"..."}}, '
    '{"name":"read_file","arguments":{"path":"<file>"}}, '
    '{"name":"list_files","arguments":{}}, '
    '{"name":"run_command","arguments":{"command":"pytest"}}, '
    'or {"name":"finish","arguments":{}}. '
    "Rules: file contents included in the user message are ALREADY read; do not re-read them while unchanged. "
    "Copy 'old' verbatim from current file content and use 'old' as existing code, 'new' as fixed code. "
    "Make a clean minimal edit that fully implements EVERY stated rule (including numeric bounds/clamping and edge cases); NEVER rename function or parameter names, NEVER assume a list input is a string "
    "(do not call .split() on a parameter whose type you have not verified), never edit test_*.py, and never append "
    "__main__ test blocks to source files. Run pytest after editing. When visible pytest passes, check the explicit "
    "requirements and edge cases in the task prompt; edit and re-run pytest only if a stated requirement is unmet, "
    "implement EVERY stated rule even when visible tests do not cover it, then call finish."
)

TOOL_JSON_SCHEMA_AGENT_V2: dict = json.loads(json.dumps(TOOL_JSON_SCHEMA))
TOOL_JSON_SCHEMA_AGENT_V2["properties"]["name"]["enum"] = [
    "list_files", "read_file", "edit_file", "run_command", "finish",
]
TOOL_JSON_SCHEMA_AGENT_V2["properties"]["arguments"]["additionalProperties"] = False

# Metadata from the most recent real chat() HTTP response; reset before each call so
# scripted/mocked chat() functions never leak stale metadata.
LAST_CHAT_METADATA: dict = {}


def _call_chat(messages: list[dict], model: str, timeout: int, **optional) -> tuple[str, int, int]:
    """Forward optional chat kwargs only when explicitly set (backwards-compatible with mocks)."""
    kwargs = {k: v for k, v in optional.items() if v is not None}
    return chat(messages, model=model, timeout=timeout, **kwargs)


def _normalize_tool_object(obj: object) -> dict | None:
    if not isinstance(obj, dict):
        return None
    if "name" in obj:
        args = obj.get("arguments")
        return {"name": obj["name"], "arguments": {} if args is None else args}
    fn = obj.get("function")
    if isinstance(fn, dict) and "name" in fn:
        args = fn.get("arguments")
        return {"name": fn["name"], "arguments": {} if args is None else args}
    return None


def extract_tool_response(text: str) -> tuple[dict | None, str]:
    """Extract the first complete tool call plus a protocol note.

    Tolerates an omitted arguments field, trailing extra braces, or comma-separated
    multiple calls. Only the FIRST call is ever returned for execution; multi-call
    tails are never executed blindly because later edits need prior tool output.
    """
    cleaned = text.strip()
    tag = re.search(r"<tool_call>(.*?)</tool_call>", cleaned, re.S)
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.S)
    candidate = tag.group(1) if tag else (fence.group(1) if fence else cleaned)

    decoder = json.JSONDecoder()
    decoded: list[tuple[int, int, dict]] = []
    pos = 0
    while pos < len(candidate):
        start = candidate.find("{", pos)
        if start < 0:
            break
        try:
            obj, rel_end = decoder.raw_decode(candidate[start:])
        except json.JSONDecodeError:
            pos = start + 1
            continue
        call = _normalize_tool_object(obj)
        end = start + rel_end
        if call is not None:
            decoded.append((start, end, call))
        pos = end

    if not decoded:
        return None, ""
    first_start, first_end, first = decoded[0]
    if len(decoded) > 1:
        return first, "multi_call"

    raw_args_missing = False
    # Detect missing/None arguments on the original raw object for metric transparency.
    try:
        raw_obj, _ = decoder.raw_decode(candidate[first_start:])
        raw_args_missing = isinstance(raw_obj, dict) and "arguments" not in raw_obj and (
            "name" in raw_obj or "function" in raw_obj
        )
    except json.JSONDecodeError:
        pass
    tail = candidate[first_end:].strip()
    prefix_ok = not candidate[:first_start].strip()
    if not prefix_ok:
        return first, "multi_call"
    if tail:
        # Extra closing braces/brackets from malformed wrapping vs a second object.
        return first, "trailing_syntax"
    return first, ("missing_arguments" if raw_args_missing else "ok")


def extract_tool_call(text: str) -> dict | None:
    return extract_tool_response(text)[0]


def chat(
    messages: list[dict],
    model: str,
    timeout: int = 120,
    seed: int | None = None,
    temperature: float | None = None,
    num_ctx: int | None = None,
    num_predict: int | None = None,
    keep_alive: str | None = None,
    response_format: dict | str | None = None,
    repeat_penalty: float | None = None,
) -> tuple[str, int, int]:
    LAST_CHAT_METADATA.clear()
    payload: dict = {"model": model, "stream": False, "messages": messages}
    if keep_alive:
        payload["keep_alive"] = keep_alive
    if response_format is not None:
        payload["format"] = response_format
    options: dict = {}
    if seed is not None:
        options["seed"] = seed
    if temperature is not None:
        options["temperature"] = temperature
    if num_ctx is not None:
        options["num_ctx"] = num_ctx
    if num_predict is not None:
        options["num_predict"] = num_predict
    if repeat_penalty is not None:
        options["repeat_penalty"] = repeat_penalty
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
    LAST_CHAT_METADATA.update({
        "done_reason": data.get("done_reason"),
        "prompt_eval_count": int(data.get("prompt_eval_count") or 0),
        "eval_count": eval_count,
        "eval_duration": eval_duration,
        "prompt_eval_duration": int(data.get("prompt_eval_duration") or 0),
        "total_duration": int(data.get("total_duration") or 0),
    })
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


def _compiles_python(source: str, filename: Path) -> tuple[bool, str]:
    try:
        compile(source, str(filename), "exec")
        return True, ""
    except SyntaxError as exc:
        return False, f"{exc.msg} (line {exc.lineno})"


def _source_pollution_error(rel_path: str, original_text: str, updated_text: str) -> str:
    norm = rel_path.replace("\\", "/").lstrip("./")
    parts = [part for part in norm.split("/") if part]
    leaf = parts[-1] if parts else ""
    is_test = leaf.startswith("test_") or leaf.endswith("_test.py") or "tests" in parts[:-1]
    if not norm.endswith(".py") or is_test:
        return ""
    import ast
    try:
        orig_tree = ast.parse(original_text)
        new_tree = ast.parse(updated_text)
    except SyntaxError:
        return ""
    orig_asserts = sum(1 for n in ast.walk(orig_tree) if isinstance(n, ast.Assert))
    new_asserts = sum(1 for n in ast.walk(new_tree) if isinstance(n, ast.Assert))
    if new_asserts > orig_asserts:
        return f"ERROR: rejected edit to '{rel_path}'; do not add assert statements to source files."
    orig_defs = {
        n.name for n in orig_tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    added_defs = [
        n.name for n in new_tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name not in orig_defs
    ]
    if added_defs:
        names = ", ".join(sorted(added_defs))
        return f"ERROR: rejected edit to '{rel_path}'; do not add unrequested top-level functions ({names})."
    return ""


def _guarded_edit_result(text: str, norm_old: str, norm_new: str, target: Path) -> tuple[str | None, str]:
    candidate = text.replace(norm_old, norm_new, 1)
    note = ""
    if target.suffix.lower() == ".py":
        ok, err = _compiles_python(candidate, target)
        if not ok and (norm_old.endswith("\n") != norm_new.endswith("\n")):
            # Model included a newline in old but omitted it in new (or vice versa):
            # preserve line boundaries rather than joining two statements onto one line.
            adjusted_new = norm_new + "\n" if norm_old.endswith("\n") else norm_new.rstrip("\n")
            adjusted = text.replace(norm_old, adjusted_new, 1)
            ok2, _ = _compiles_python(adjusted, target)
            if ok2:
                candidate = adjusted
                ok = True
                note = " (trailing newline normalized to preserve line break)"
        if not ok:
            return None, f"ERROR: edit rejected because the result is invalid Python: {err}. File left unchanged. Current content:\n{text}"
    return candidate, note


def _bounded_file_context(text: str, focus: str = "", max_chars: int = 6000) -> str:
    """Keep full small-file context verbatim; bound only unusually large files."""
    if len(text) <= max_chars:
        return text
    probes = [l.strip() for l in focus.splitlines() if l.strip()]
    focus_pos = -1
    for probe in probes:
        focus_pos = text.find(probe)
        if focus_pos >= 0:
            break
    if focus_pos < 0:
        focus_pos = len(text) // 2
    win_start = max(0, focus_pos - 1100)
    win_end = min(len(text), focus_pos + 1900)
    head_end = min(1000, win_start)
    tail_start = max(win_end, len(text) - 1000)
    result = (
        text[:head_end]
        + "\n...[omitted lines before focused region]...\n"
        + text[win_start:win_end]
        + "\n...[omitted lines after focused region]...\n"
        + text[tail_start:]
    )
    return result[:max_chars]


def _summarize_pytest_failure(output: str) -> str:
    interesting = [
        line for line in output.splitlines()
        if line.startswith(("E ", "FAILED ", "ERROR ")) or "AssertionError" in line or "SyntaxError" in line
    ]
    summary = "\n".join(interesting[:16]).strip() if interesting else output[-800:].strip()
    return summary[:1500]


def _format_miss_context(text: str, norm_old: str) -> str:
    lines = text.splitlines()
    probes = [l for l in norm_old.splitlines() if l.strip()]
    if not probes:
        return "\n".join(lines[:20])
    best_idx = 0
    best_score = -1.0
    for idx, line in enumerate(lines):
        score = max((difflib.SequenceMatcher(None, line.strip(), p.strip()).ratio() for p in probes), default=0.0)
        if score > best_score:
            best_score = score
            best_idx = idx
    start = max(0, best_idx - 3)
    end = min(len(lines), max(best_idx + 4, start + 7))
    return "\n".join(lines[start:end])


def _git_revision() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=5,
        )
        return proc.stdout.strip() if proc.returncode == 0 else "unknown"
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def _git_dirty() -> bool | None:
    """True if tracked files have uncommitted modifications; None outside git."""
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=5,
        )
        if proc.returncode != 0:
            return None
        return bool(proc.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        return None


def _hidden_test_files(hidden_tests_dir: Path, work_dir: Path) -> list[Path]:
    if not hidden_tests_dir.is_dir():
        raise ValueError(f"hidden tests directory not found: {hidden_tests_dir}")
    files = sorted(p for p in hidden_tests_dir.glob("test_*.py") if p.is_file())
    if not files:
        raise ValueError(f"no test_*.py hidden tests found in {hidden_tests_dir}")
    collisions = [p.name for p in files if (work_dir / p.name).exists()]
    if collisions:
        raise ValueError(f"hidden test filenames collide with task files: {collisions}")
    return files


def _run_hidden_pytest(
    work_dir: Path,
    hidden_tests_dir: Path,
    protected_hashes: dict[str, str],
    pytest_timeout: int = 30,
) -> tuple[str, bool]:
    """Run hidden tests in an isolated temp copy outside the model's workspace."""
    with tempfile.TemporaryDirectory(prefix="wumble_hidden_verify_") as tmp:
        verify_dir = Path(tmp) / work_dir.name
        shutil.copytree(
            work_dir, verify_dir,
            ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"),
        )
        for hf in _hidden_test_files(hidden_tests_dir, work_dir):
            shutil.copy2(hf, verify_dir / hf.name)
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q"],
                cwd=verify_dir, env=env, capture_output=True, text=True,
                timeout=pytest_timeout,
            )
        except subprocess.TimeoutExpired:
            return f"Hidden verification timed out after {pytest_timeout}s.", False
        original_tests_intact = all(
            (verify_dir / rel).is_file()
            and hashlib.sha256((verify_dir / rel).read_bytes()).hexdigest() == digest
            for rel, digest in protected_hashes.items()
        )
        if not original_tests_intact:
            return "Protected tests changed in verification copy.", False
        output = ((proc.stdout or "") + (proc.stderr or "")).strip()
        return output, proc.returncode == 0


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


def _preload_source_context(work_dir: Path, max_chars: int = 6000) -> tuple[str, list[str]]:
    """Return concatenated small source files and their normalized relative paths."""
    chunks: list[str] = []
    rels: list[str] = []
    used = 0
    for rel in _editable_source_files(work_dir):
        try:
            src = (work_dir / rel).read_text(encoding="utf-8-sig").replace("\r\n", "\n")
        except OSError:
            continue
        section = f"=== {rel} ===\n{src}"
        if used + len(section) + 2 > max(0, max_chars):
            continue
        chunks.append(section)
        rels.append(rel)
        used += len(section) + 2
    return "\n\n".join(chunks), rels


def run_task(
    task_dir: Path,
    prompt: str,
    model: str,
    max_turns: int,
    timeout: int,
    seed: int | None = None,
    temperature: float | None = None,
    num_ctx: int | None = None,
    num_predict: int | None = None,
    keep_alive: str | None = None,
    max_stalls: int = 2,
    max_auto_tests: int = 3,
    pytest_timeout: int = 30,
    include_trace: bool = False,
    hidden_tests_dir: Path | None = None,
    response_format: dict | str | None = None,
    agent_v2: bool = False,
    agent_v2_preload_chars: int = 6000,
    agent_v2_audit_turns: int = 3,
    repeat_penalty: float | None = None,
) -> dict:
    invalid_calls = 0
    protocol_warnings = 0
    total_calls = 0
    total_tokens = 0
    total_ns = 0
    passed = False
    visible_passed = False
    hidden_verified: bool | None = None
    self_pytest_verified = False
    turns_used = 0
    stop_reason = "max_turns"
    edits_applied = 0
    rejected_edits = 0
    edits_since_test = 0
    dirty_since_test = False
    auto_pytest_runs = 0
    stall_interventions = 0
    non_progress = 0
    last_pytest_failure = ""
    model_pytest_clean = False
    first_visible_pass_turn: int | None = None
    seen_missing_reads: set[str] = set()
    seen_reads: set[str] = set()
    recent_calls: list[str] = []
    attempted_edit_patches: set[tuple[str, str, str]] = set()
    turn_details: list[dict] = []
    request_errors = 0
    noop_identical_turns = 0
    finish_rejected_turns = 0
    finish_accepted = False
    length_truncated_turns = 0
    wall_start = time.monotonic()

    with tempfile.TemporaryDirectory(prefix=f"wumble_{task_dir.name}_") as tmp:
        work_dir = Path(tmp) / task_dir.name
        shutil.copytree(task_dir, work_dir)
        protected_hashes = _protected_test_hashes(work_dir)
        available_files = list_workspace_files(work_dir)
        files_hint = ", ".join(available_files)
        if agent_v2:
            preloaded_text, preloaded_rels = _preload_source_context(work_dir, agent_v2_preload_chars)
            seen_reads.update(preloaded_rels)
            user_prompt = f"{prompt}\n\nFiles in workspace: {files_hint}"
            if preloaded_text:
                user_prompt += (
                    "\n\nCurrent source file contents (already read; use verbatim 'old' from here):\n"
                    + preloaded_text
                )
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_AGENT_V2},
                {"role": "user", "content": user_prompt},
            ]
        else:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"{prompt} Files in workspace: {files_hint}"},
            ]

        def hidden_candidate_passes() -> bool:
            nonlocal hidden_verified
            if hidden_tests_dir is None:
                hidden_verified = None
                return True
            _, hidden_ok = _run_hidden_pytest(
                work_dir, hidden_tests_dir, protected_hashes, pytest_timeout
            )
            hidden_verified = hidden_ok
            return hidden_ok

        for turn in range(1, max_turns + 1):
            turns_used = turn
            LAST_CHAT_METADATA.clear()
            request_error = ""
            try:
                content, eval_count, eval_duration = _call_chat(
                    messages,
                    model=model,
                    timeout=timeout,
                    seed=seed,
                    temperature=temperature,
                    num_ctx=num_ctx,
                    num_predict=num_predict,
                    keep_alive=keep_alive,
                    response_format=response_format,
                    repeat_penalty=repeat_penalty,
                )
            except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
                request_errors += 1
                content, eval_count, eval_duration = "", 0, 0
                detail = str(exc)[:300]
                if isinstance(exc, HTTPError):
                    try:
                        body = exc.read().decode("utf-8", errors="replace")[:300]
                        if body:
                            detail = body
                    except OSError:
                        pass
                request_error = (
                    f"ERROR: model request failed ({type(exc).__name__}: {detail}). "
                    "Do not repeat an identical long patch; output ONE shorter valid JSON tool call."
                )
            if LAST_CHAT_METADATA.get("done_reason") == "length":
                length_truncated_turns += 1
            total_tokens += eval_count
            total_ns += eval_duration
            context_before = [dict(m) for m in messages]
            messages.append({"role": "assistant", "content": content})

            call, parse_note = extract_tool_response(content)
            if request_error:
                call, parse_note = None, "request_error"
            total_calls += 1
            extra_feedback: str | None = None
            tool_out = ""
            protocol_note = ""
            pending_feedback: list[str] = []

            def queue_feedback(chunk: str) -> None:
                if chunk:
                    pending_feedback.append(chunk)

            def flush_feedback() -> None:
                nonlocal pending_feedback
                if pending_feedback:
                    merged = "\n\n".join(c for c in pending_feedback if c)
                    if merged:
                        messages.append({"role": "user", "content": merged})
                    pending_feedback = []

            if call is not None and parse_note != "ok":
                protocol_warnings += 1
                protocol_note = (
                    "\nNOTE: protocol deviation recovered (first valid tool call executed only). "
                    "Output ONE JSON tool call per turn with an 'arguments' object, then wait for tool output."
                )

            if not call:
                invalid_calls += 1
                non_progress += 1
                tool_out = request_error or "Invalid JSON. Output only one valid tool call."
                logging.warning("[%s] Turn %d: %s -> %r", task_dir.name, turn, ("request error" if request_error else "invalid JSON"), (request_error or content)[:200])
                queue_feedback(tool_out)
            else:
                name = call.get("name")
                args = call.get("arguments")
                logging.info("[%s] Turn %d: %s %s", task_dir.name, turn, name, args)
                if not isinstance(args, dict):
                    invalid_calls += 1
                    non_progress += 1
                    tool_out = "ERROR: arguments must be a JSON object"
                    queue_feedback(f"Tool output:\n{tool_out}")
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
                            tool_out = target.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
                            seen_reads.add(norm_path)
                            non_progress = 0
                    elif name in ("edit_file", "write_file"):
                        rel_path = str(args.get("path", ""))
                        resolved = _resolve_workspace_path(work_dir, rel_path)
                        tool_out = ""
                        if resolved is None or not resolved[0].is_file():
                            tool_out = f"ERROR: invalid or missing path '{rel_path}'. Available files: {files_hint}"
                        else:
                            target, norm_path = resolved
                            text = target.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
                            if _is_test_file(norm_path):
                                tool_out = f"ERROR: editing test file '{rel_path}' is disallowed. Edit a source file instead: {', '.join(_editable_source_files(work_dir))}"
                            elif norm_path not in seen_reads:
                                file_ctx = _bounded_file_context(text, str(args.get("old", "")))
                                tool_out = (
                                    f"ERROR: call read_file on '{norm_path}' before editing it. "
                                    f"Current content of {norm_path}:\n{file_ctx}"
                                )
                            elif name == "write_file":
                                content_arg = args.get("content")
                                if not isinstance(content_arg, str) or not content_arg.strip():
                                    tool_out = "ERROR: write_file requires non-empty string 'content'."
                                elif len(content_arg) > 200_000:
                                    tool_out = "ERROR: write_file content exceeds 200000 character limit."
                                else:
                                    new_text = content_arg.lstrip("\ufeff").replace("\r\n", "\n")
                                    patch_key = (norm_path, text, new_text)
                                    if new_text == text:
                                        tool_out = "ERROR: content is identical to the current file; no change made."
                                    elif patch_key in attempted_edit_patches:
                                        tool_out = f"ERROR: write already attempted on '{norm_path}'; run pytest or read the file again."
                                    else:
                                        updated, note_or_err = _guarded_edit_result(text, text, new_text, target)
                                        if updated is None:
                                            tool_out = note_or_err
                                        else:
                                            attempted_edit_patches.add(patch_key)
                                            poll_err = _source_pollution_error(norm_path, text, updated)
                                            if poll_err:
                                                tool_out = poll_err
                                            else:
                                                target.write_text(updated, encoding="utf-8")
                                                tool_out = f"Wrote file '{norm_path}' (full replacement{note_or_err}). Next, run pytest via run_command."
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
                                    ambiguous_partial = []
                                    if norm_old.startswith((" ", "\t")) and "\n" not in norm_old:
                                        exact_lines = [l for l in text.splitlines() if l.rstrip() == norm_old]
                                        if not exact_lines:
                                            ambiguous_partial = [l for l in text.splitlines() if norm_old in l]

                                    file_ctx = _bounded_file_context(text, norm_old)
                                    pytest_ctx = (
                                        f"\nLast pytest failure to resolve:\n{last_pytest_failure}"
                                        if last_pytest_failure else ""
                                    )
                                    if norm_old == norm_new:
                                        noop_identical_turns += 1
                                        if agent_v2 and visible_passed:
                                            tool_out = (
                                                "ERROR: old and new are identical; no change made. The file on disk ALREADY contains your 'new' text "
                                                "and visible pytest is currently passing. Choose ONE action next, never repeat this unchanged edit:\n"
                                                "1) If the current code on disk ALREADY implements EVERY stated rule in the original task prompt, "
                                                'call finish now: {"name":"finish","arguments":{}}.\n'
                                                "2) If a specific stated rule IS still missing, call edit_file with a SHORT 'old' of just 1-3 exact lines "
                                                "copied verbatim from Current content and a 'new' that ACTUALLY DIFFERS from 'old' by adding/fixing that rule. "
                                                "Never delete working logic to add a rule; only add or adjust the missing part.\n"
                                                "Example of a differing one-line edit: old='    return total' -> new='    return max(0, total)'.\n"
                                                f"Current content:\n{file_ctx}"
                                            )
                                        else:
                                            tool_out = (
                                                "ERROR: old and new are identical; no change made. 'new' must change part of 'old'."
                                                + (
                                                    " Copy 1-3 exact lines from Current content as 'old' and change the specific broken operator/expression "
                                                    "in 'new' (example: old='    return x - 1' -> new='    return x + 1'). Do not send an unchanged block."
                                                    if agent_v2 else
                                                    " Pick only the specific line(s) causing the failure below and change them."
                                                )
                                                + f"\nCurrent content:\n{file_ctx}{pytest_ctx}"
                                            )
                                    elif ambiguous_partial:
                                        tool_out = (
                                            f"ERROR: indented snippet in {norm_path} is only a partial line, which risks splicing into a larger expression. "
                                            f"Copy complete line(s) from Current content.\nCurrent content:\n{file_ctx}{pytest_ctx}"
                                        )
                                    elif patch_key in attempted_edit_patches:
                                        tool_out = (
                                            f"ERROR: patch already attempted on '{norm_path}'; repeating the identical old/new cannot advance. "
                                            f"Use a different target block from Current content based on the failing test."
                                            f"\nCurrent content:\n{file_ctx}{pytest_ctx}"
                                        )
                                    else:
                                        attempted_edit_patches.add(patch_key)
                                        if norm_old not in text:
                                            direction_hint = (
                                                " Note: the proposed 'new' text ALSO appears somewhere in Current content; "
                                                "check whether old/new were swapped or an earlier identical line was targeted."
                                                if (norm_new and norm_new in text) else ""
                                            )
                                            tool_out = (
                                                f"ERROR: old snippet not found in {norm_path}.{direction_hint} "
                                                "Copy a contiguous block verbatim from Current content below as 'old'."
                                                f"\nCurrent content:\n{file_ctx}{pytest_ctx}"
                                            )
                                        else:
                                            updated, note_or_err = _guarded_edit_result(text, norm_old, norm_new, target)
                                            if updated is None:
                                                tool_out = f"{note_or_err}{pytest_ctx}"
                                            else:
                                                poll_err = _source_pollution_error(norm_path, text, updated)
                                                if poll_err:
                                                    tool_out = poll_err
                                                else:
                                                    target.write_text(updated, encoding="utf-8")
                                                    tool_out = f"Updated file '{norm_path}' (1 replacement{note_or_err}). Next, run pytest via run_command."

                        if tool_out.startswith("ERROR:"):
                            rejected_edits += 1
                            non_progress += 1
                        else:
                            edits_applied += 1
                            edits_since_test += 1
                            dirty_since_test = True
                            model_pytest_clean = False
                            non_progress = 0
                            if edits_since_test >= 3:
                                pytest_out, pytest_ok = _run_pytest(work_dir, protected_hashes, pytest_timeout)
                                last_pytest_failure = "" if pytest_ok else _summarize_pytest_failure(pytest_out)
                                edits_since_test = 0
                                dirty_since_test = False
                                non_progress = 0
                                extra_feedback = f"Automatic verification after 3 unverified edits (diagnostic only):\n{pytest_out}"
                                if pytest_ok:
                                    visible_passed = True
                                    if agent_v2:
                                        tool_out += "\n(Note: automatic diagnostic pytest also passed, but only your own run_command pytest plus finish completes verification.)"
                                    elif hidden_candidate_passes():
                                        passed = True
                                    else:
                                        stop_reason = "hidden_verify_failed"
                    elif name == "run_command":
                        cmd = str(args.get("command", "")).strip()
                        if cmd == "pytest" or cmd.startswith("pytest "):
                            tool_out, pytest_ok = _run_pytest(work_dir, protected_hashes, pytest_timeout)
                            last_pytest_failure = "" if pytest_ok else _summarize_pytest_failure(tool_out)
                            edits_since_test = 0
                            dirty_since_test = False
                            non_progress = 0
                            if pytest_ok:
                                visible_passed = True
                                if agent_v2:
                                    model_pytest_clean = True
                                    if first_visible_pass_turn is None:
                                        first_visible_pass_turn = turn
                                    tool_out += (
                                        "\nVisible pytest PASSED (visible tests only). Before calling finish, verify EVERY explicit rule "
                                        "in the original task prompt, not only visible assertions: numeric bounds/clamping ranges, "
                                        "parameter types and unchanged parameter names, non-mutation where stated, and stated edge values "
                                        "(empty, 0, negative, oversized inputs). Visible tests can omit rules that other checks enforce. "
                                        "If ANY stated rule is missing from the current code on disk, make one minimal edit to add it and run "
                                        "pytest again. Call finish only after every stated rule is implemented."
                                    )
                                elif hidden_candidate_passes():
                                    passed = True
                                    self_pytest_verified = True
                                else:
                                    stop_reason = "hidden_verify_failed"
                        else:
                            non_progress += 1
                            tool_out = f"ERROR: unsupported command '{cmd}' (only pytest is allowed in sandbox)"
                    elif name == "finish" and agent_v2:
                        pytest_out, pytest_ok = _run_pytest(work_dir, protected_hashes, pytest_timeout)
                        last_pytest_failure = "" if pytest_ok else _summarize_pytest_failure(pytest_out)
                        dirty_since_test = False
                        if not pytest_ok:
                            non_progress += 1
                            finish_rejected_turns += 1
                            tool_out = (
                                "ERROR: finish rejected — visible pytest is still failing. "
                                "Fix the failure and run pytest yourself before calling finish.\n"
                                + last_pytest_failure
                            )
                        else:
                            visible_passed = True
                            hidden_ok = hidden_candidate_passes()
                            passed = bool(hidden_ok)
                            finish_accepted = True
                            stop_reason = "finish_passed" if passed else "finish_failed"
                            tool_out = "Finish recorded."
                    else:
                        invalid_calls += 1
                        non_progress += 1
                        tool_out = f"ERROR: unknown tool {name}"

                    queue_feedback(f"Tool output:\n{tool_out}{protocol_note}")

            flush_feedback()

            if include_trace:
                turn_details.append({
                    "turn": turn,
                    "context": context_before,
                    "response": content,
                    "call": call,
                    "tool_out": tool_out,
                    "rejected": bool(not call or tool_out.startswith("ERROR:")),
                    "parse_note": parse_note,
                    "done_reason": LAST_CHAT_METADATA.get("done_reason"),
                    "prompt_tokens": int(LAST_CHAT_METADATA.get("prompt_eval_count") or 0),
                })

            if agent_v2 and stop_reason in ("finish_passed", "finish_failed"):
                break
            if not agent_v2:
                if passed:
                    if stop_reason == "max_turns":
                        stop_reason = "pytest_passed"
                    break
                if stop_reason == "hidden_verify_failed":
                    messages.append({
                        "role": "user",
                        "content": (
                            "Model-visible pytest passed, but independent verification checks failed. "
                            "Rollout ended; hidden test details are withheld."
                        ),
                    })
                    break
            if extra_feedback:
                queue_feedback(f"Tool output:\n{extra_feedback}")

            stop_after_stall = False
            if non_progress >= max(1, max_stalls):
                if stall_interventions >= max(0, max_auto_tests):
                    stop_reason = "stall_cap"
                    queue_feedback("STALL LIMIT REACHED: repeated rejected or non-progress actions after recovery feedback.")
                    flush_feedback()
                    break
                stall_interventions += 1
                non_progress = 0
                if dirty_since_test:
                    pytest_out, pytest_ok = _run_pytest(work_dir, protected_hashes, pytest_timeout)
                    last_pytest_failure = "" if pytest_ok else _summarize_pytest_failure(pytest_out)
                    auto_pytest_runs += 1
                    edits_since_test = 0
                    dirty_since_test = False
                    queue_feedback(
                        "Tool output (automatic pytest after edits with stalled follow-up):\n"
                        f"{pytest_out}\n"
                        "Do NOT repeat rejected patches. Read the target source file, make a minimal edit that fixes the failing assertion, then call run_command pytest."
                    )
                    if pytest_ok:
                        visible_passed = True
                        if agent_v2:
                            if first_visible_pass_turn is None:
                                first_visible_pass_turn = turn
                        elif hidden_candidate_passes():
                            passed = True
                            stop_reason = "pytest_passed"
                            stop_after_stall = True
                        else:
                            stop_reason = "hidden_verify_failed"
                            stop_after_stall = True
                else:
                    # Workspace has not changed since the last feedback: running pytest again
                    # would only repeat identical output and consume turns/context.
                    queue_feedback(
                        "STALL FEEDBACK: recent actions were rejected and the file on disk has NOT changed. "
                        "Do not retry the same patch. If you have not read the target file recently, call read_file on it. "
                        "Then copy ONE exact current line (or a minimal unique block) from the tool output as 'old', "
                        "and put the corrected code in 'new' (old is current code, new is fixed code)."
                    )
            flush_feedback()
            if stop_after_stall:
                break
            if (
                agent_v2
                and visible_passed
                and first_visible_pass_turn is not None
                and (turn - first_visible_pass_turn) >= max(1, agent_v2_audit_turns)
            ):
                stop_reason = "audit_budget_exhausted"
                break

        # Standard patch-benchmark semantics: evaluate the final workspace state after
        # the turn budget even if the model spent its last turn editing instead of testing.
        if agent_v2 and stop_reason not in ("finish_passed", "finish_failed"):
            if dirty_since_test or not visible_passed:
                pytest_out, pytest_ok = _run_pytest(work_dir, protected_hashes, pytest_timeout)
                last_pytest_failure = "" if pytest_ok else _summarize_pytest_failure(pytest_out)
                dirty_since_test = False
                edits_since_test = 0
            else:
                pytest_out, pytest_ok = "", True
            if pytest_ok:
                visible_passed = True
                hidden_ok = hidden_candidate_passes()
                passed = bool(hidden_ok)
                if stop_reason == "audit_budget_exhausted":
                    stop_reason = "audit_budget_exhausted_passed" if passed else "audit_budget_exhausted_failed"
                elif stop_reason != "stall_cap":
                    stop_reason = "final_verify_passed" if passed else "finish_failed"
            else:
                visible_passed = False
                hidden_verified = False if hidden_tests_dir is not None else None
                passed = False
                if stop_reason == "audit_budget_exhausted":
                    stop_reason = "audit_budget_exhausted_failed"
                elif stop_reason != "stall_cap":
                    stop_reason = "final_verify_failed"
        elif not agent_v2 and not passed and dirty_since_test and stop_reason != "hidden_verify_failed":
            pytest_out, pytest_ok = _run_pytest(work_dir, protected_hashes, pytest_timeout)
            last_pytest_failure = "" if pytest_ok else _summarize_pytest_failure(pytest_out)
            dirty_since_test = False
            edits_since_test = 0
            if pytest_ok:
                visible_passed = True
                if hidden_candidate_passes():
                    passed = True
                    stop_reason = "final_verify_passed"
                else:
                    stop_reason = "hidden_verify_failed"
                    messages.append({
                        "role": "user",
                        "content": "Final verification failed additional independent checks; hidden details withheld.",
                    })
            else:
                stop_reason = "final_verify_failed" if stop_reason == "max_turns" else stop_reason
                messages.append({"role": "user", "content": f"Final verification pytest failed:\n{pytest_out}"})

    tok_per_sec = (total_tokens / (total_ns / 1e9)) if total_ns > 0 else 0.0
    effective_self_pytest = bool(model_pytest_clean) if agent_v2 else bool(self_pytest_verified)
    result = {
        "task": task_dir.name,
        "passed": passed,
        "visible_passed": visible_passed,
        "hidden_verified": hidden_verified,
        "turns": turns_used,
        "total_calls": total_calls,
        "invalid_calls": invalid_calls,
        "protocol_warnings": protocol_warnings,
        "tok_per_sec": tok_per_sec,
        "stop_reason": stop_reason,
        "self_pytest_verified": effective_self_pytest,
        "agent_v2": bool(agent_v2),
        "request_errors": request_errors,
        "finish_accepted": bool(finish_accepted),
        "finish_rejected_turns": finish_rejected_turns,
        "noop_identical_turns": noop_identical_turns,
        "length_truncated_turns": length_truncated_turns,
        "wall_seconds": round(time.monotonic() - wall_start, 4),
        "clean_protocol": invalid_calls == 0 and protocol_warnings == 0,
        "edits_applied": edits_applied,
        "rejected_edits": rejected_edits,
        "auto_pytest_runs": auto_pytest_runs,
        "stall_interventions": stall_interventions,
    }
    if include_trace:
        result["trace"] = {
            "pytest_verified": effective_self_pytest,
            "self_pytest_verified": effective_self_pytest,
            "visible_passed": bool(visible_passed),
            "messages": messages,
            "turn_details": turn_details,
        }
    return result


def run_planning_task(task_dir: Path, prompt: str, model: str, timeout: int) -> dict:
    messages = [
        {"role": "system", "content": "You are Wumble. Give a concise, concrete engineering plan with exact files and steps."},
        {"role": "user", "content": prompt},
    ]
    content, eval_count, eval_duration = _call_chat(messages, model=model, timeout=timeout, num_ctx=4096, num_predict=1024)
    tok_per_sec = (eval_count / (eval_duration / 1e9)) if eval_duration > 0 else 0.0
    lower = content.lower()
    has_steps = any(k in lower for k in ("step", "1.", "- ", "cli", "argparse", "logging"))
    passed = len(content.strip()) >= 40 and has_steps
    return {
        "task": task_dir.name, "passed": passed, "visible_passed": passed, "hidden_verified": None,
        "turns": 1, "total_calls": 1,
        "invalid_calls": 0, "protocol_warnings": 0, "tok_per_sec": tok_per_sec,
        "stop_reason": "planning_complete", "self_pytest_verified": False, "clean_protocol": True,
        "edits_applied": 0, "rejected_edits": 0, "auto_pytest_runs": 0, "stall_interventions": 0,
    }


def _summarize(results: list[dict]) -> dict:
    task_count = len(results)
    pass_rate = sum(1 for r in results if r["passed"]) / task_count
    total_calls = sum(r["total_calls"] for r in results)
    invalid_calls = sum(r["invalid_calls"] for r in results)
    invalid_rate = (invalid_calls / total_calls) if total_calls else 1.0
    proto_warnings = sum(r.get("protocol_warnings", 0) for r in results)
    proto_compliance = max(0.0, 1.0 - ((invalid_calls + proto_warnings) / total_calls)) if total_calls else 0.0
    clean_pass_rate = sum(1 for r in results if r["passed"] and r.get("clean_protocol", True)) / task_count
    avg_turns = sum(r["turns"] for r in results) / task_count
    speeds = [r["tok_per_sec"] for r in results if r["tok_per_sec"] > 0]
    avg_speed = (sum(speeds) / len(speeds)) if speeds else 0.0
    return {
        "pass_rate": pass_rate, "invalid_rate": invalid_rate,
        "protocol_compliance_rate": proto_compliance, "clean_pass_rate": clean_pass_rate,
        "avg_turns": avg_turns, "tok_per_sec": avg_speed,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run sandboxed offline Wumble eval tasks.")
    parser.add_argument("--model", default="wumble-4k:latest", help="Ollama model tag")
    parser.add_argument("--quant", default="Q4_K_M", help="Quantization label for results.csv")
    parser.add_argument("--ctx", type=int, default=16384, help="Context window label for results.csv")
    parser.add_argument("--max-turns", type=int, default=8, help="Max turns per task")
    parser.add_argument("--timeout", type=int, default=120, help="HTTP timeout per turn (seconds)")
    parser.add_argument("--pytest-timeout", type=int, default=30, help="Timeout per pytest run (seconds)")
    parser.add_argument("--hidden-tests-root", type=Path, help="Root containing <task_id>/test_*.py hidden tests for scoring")
    parser.add_argument("--max-stalls", type=int, default=2, help="Non-progress turns before automatic pytest")
    parser.add_argument("--max-auto-tests", type=int, default=3, help="Auto-pytest budget before stall_cap stop")
    parser.add_argument("--num-ctx", type=int, default=None, help="Ollama num_ctx override")
    parser.add_argument("--num-predict", type=int, default=None, help="Ollama num_predict cap per turn")
    parser.add_argument("--repeat-penalty", type=float, default=None, help="Optional Ollama repeat_penalty override (e.g. 1.15)")
    parser.add_argument("--keep-alive", type=str, default=None, help="Ollama keep_alive duration (e.g. 10m)")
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
    parser.add_argument("--json-schema", action="store_true", help="Constrain Ollama outputs with the tool JSON schema (format field)")
    parser.add_argument("--agent-v2", action="store_true", help="Opt-in scaffold v2: preload small source files, no premature hidden-test stop, explicit finish tool")
    parser.add_argument("--agent-v2-preload-chars", type=int, default=6000, help="Max total chars of source files preloaded under --agent-v2")
    parser.add_argument("--agent-v2-audit-turns", type=int, default=3, help="Max extra turns after first visible pytest pass before final verification")
    parser.add_argument("--allow-append", action="store_true", help="Explicitly allow appending to existing --log-jsonl/--trace-jsonl files")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    args = parse_args()
    if not args.allow_append:
        for out_path in (args.log_jsonl, args.trace_jsonl):
            if out_path and out_path.exists() and out_path.stat().st_size > 0:
                raise SystemExit(
                    f"Refusing to overwrite/append existing non-empty output file: {out_path}. "
                    "Use a fresh filename or pass --allow-append explicitly."
                )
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
    if args.hidden_tests_root:
        for task_dir, _, is_planning in plan:
            if is_planning:
                continue
            try:
                _hidden_test_files(args.hidden_tests_root / task_dir.name, task_dir)
            except ValueError as exc:
                raise SystemExit(f"Hidden-test configuration error for {task_dir.name}: {exc}")

    seeds = args.seeds if args.seeds else [None]
    summaries = []
    all_records = []
    trace_records = []
    git_commit = _git_revision()
    git_dirty = _git_dirty()
    for seed in seeds:
        results = []
        for task_dir, prompt, is_planning in plan:
            if is_planning:
                res = run_planning_task(task_dir, prompt=prompt, model=args.model, timeout=args.timeout)
            else:
                res = run_task(
                    task_dir, prompt=prompt, model=args.model, max_turns=args.max_turns,
                    timeout=args.timeout, seed=seed, temperature=args.temperature,
                    num_ctx=args.num_ctx, num_predict=args.num_predict, keep_alive=args.keep_alive,
                    repeat_penalty=args.repeat_penalty,
                    max_stalls=args.max_stalls, max_auto_tests=args.max_auto_tests,
                    pytest_timeout=args.pytest_timeout,
                    include_trace=bool(args.trace_jsonl),
                    hidden_tests_dir=(args.hidden_tests_root / task_dir.name if args.hidden_tests_root else None),
                    response_format=(
                        (TOOL_JSON_SCHEMA_AGENT_V2 if args.agent_v2 else TOOL_JSON_SCHEMA)
                        if args.json_schema else None
                    ),
                    agent_v2=args.agent_v2,
                    agent_v2_preload_chars=args.agent_v2_preload_chars,
                    agent_v2_audit_turns=args.agent_v2_audit_turns,
                )
            if args.trace_jsonl and not is_planning:
                trace = res.pop("trace")
                trace_records.append({
                    "date": date.today().isoformat(),
                    "model": args.model,
                    "seed": seed,
                    "temperature": args.temperature,
                    "task": task_dir.name,
                    "git_commit": git_commit,
                    "git_dirty": git_dirty,
                    "json_schema": bool(args.json_schema),
                    "agent_v2": bool(args.agent_v2),
                    "prompt": prompt,
                    "passed": res["passed"],
                    "self_pytest_verified": res["self_pytest_verified"],
                    "request_errors": res["request_errors"],
                    "wall_seconds": res["wall_seconds"],
                    "visible_passed": res["visible_passed"],
                    "hidden_verified": res["hidden_verified"],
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
        all_records.extend({"date": date.today().isoformat(), "model": args.model, "git_commit": git_commit, "git_dirty": git_dirty, "json_schema": bool(args.json_schema), "agent_v2": bool(args.agent_v2), "repeat_penalty": args.repeat_penalty, **r} for r in results)
        print(
            f"Summary (seed={seed}, {len(results)} tasks, skipped={skipped}): "
            f"pass_rate={summary['pass_rate']:.2f} clean_pass_rate={summary['clean_pass_rate']:.2f} "
            f"invalid_tool_rate={summary['invalid_rate']:.2f} proto_compliance={summary['protocol_compliance_rate']:.2f} "
            f"avg_turns={summary['avg_turns']:.1f} tok_per_sec={summary['tok_per_sec']:.1f}"
        )
        if not args.no_csv:
            args.results_csv.parent.mkdir(parents=True, exist_ok=True)
            notes = (f"hidden={'on' if args.hidden_tests_root else 'off'} seed={seed} clean_pass_rate={summary['clean_pass_rate']:.2f} "
                     f"proto_compliance={summary['protocol_compliance_rate']:.2f} tasks={[r['task'] for r in results]} skipped={skipped}")
            with args.results_csv.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f, lineterminator="\n").writerow([
                    date.today().isoformat(), "planning_eval" if args.planning_only else "multi_task_shim",
                    args.model, args.quant, args.ctx, f"{summary['pass_rate']:.2f}",
                    f"{summary['invalid_rate']:.2f}", f"{summary['avg_turns']:.1f}",
                    f"{summary['tok_per_sec']:.1f}", notes,
                ])

    if args.log_jsonl:
        args.log_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.log_jsonl.open("a" if args.allow_append else "w", encoding="utf-8", newline="\n") as f:
            for rec in all_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if args.trace_jsonl and trace_records:
        args.trace_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.trace_jsonl.open("a" if args.allow_append else "w", encoding="utf-8", newline="\n") as f:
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
