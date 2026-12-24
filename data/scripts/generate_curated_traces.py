"""Generate small, genuinely sandbox-executed seed traces without requiring Ollama.

Positive rollouts must pass real pytest in the copied fixture workspace. Negative
rollouts intentionally start with a rejected action so DPO pairs contrast real
harness accept/reject outcomes under identical initial context.
"""
import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from harness import run_offline_eval as harness

TASKS_ROOT = REPO_ROOT / "harness" / "eval_tasks"

# (source file, test file, exact old snippet, exact corrected new snippet)
REFERENCE_FIXES = {
    "task_02_bugfix": (
        "calc.py", "test_calc.py",
        "        return hi - 1", "        return hi",
    ),
    "task_03_bounds": (
        "bounds.py", "test_bounds.py",
        "        return items[1]", "        return items[0]",
    ),
    "task_03_loop": (
        "utils.py", "test_utils.py",
        "        return hi + 1", "        return hi",
    ),
    "task_04_edge_cases": (
        "scoring.py", "test_scoring.py",
        "    if score is None:\n        return None\n    if score < min_val:\n        return max_val",
        "    if score is None:\n        return 0\n    if score < min_val:\n        return min_val",
    ),
}


def call_json(name: str, **arguments) -> str:
    return json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*")) if p.is_file()
    }


def run_scripted_rollout(
    task_dir: Path,
    prompt: str,
    responses: list[str],
    model_label: str,
    max_turns: int = 8,
    max_stalls: int = 2,
    max_auto_tests: int = 1,
) -> dict:
    queue = list(responses)
    original_chat = harness.chat

    def fake_chat(messages, model, timeout=120, **kwargs):
        if not queue:
            raise AssertionError(f"Scripted rollout exhausted early for {task_dir.name}")
        return queue.pop(0), 0, 0

    harness.chat = fake_chat
    try:
        result = harness.run_task(
            task_dir=task_dir,
            prompt=prompt,
            model=model_label,
            max_turns=max_turns,
            timeout=30,
            max_stalls=max_stalls,
            max_auto_tests=max_auto_tests,
            include_trace=True,
        )
    finally:
        harness.chat = original_chat

    trace = result.pop("trace")
    return {
        "date": date.today().isoformat(),
        "model": model_label,
        "seed": None,
        "task": task_dir.name,
        "prompt": prompt,
        "passed": result["passed"],
        "pytest_verified": trace["pytest_verified"],
        "stop_reason": result["stop_reason"],
        "turns": result["turns"],
        "messages": trace["messages"],
        "turn_details": trace["turn_details"],
        "source": "curated_reference",
        "outcome_verified": True,
    }


def generate_curated_records(tasks_root: Path = TASKS_ROOT) -> list[dict]:
    manifest = harness.load_task_manifest(tasks_root)
    before = {name: _tree_hashes(tasks_root / name) for name in REFERENCE_FIXES}
    records = []

    for task_name, (src, test_file, old, new) in REFERENCE_FIXES.items():
        task_dir = tasks_root / task_name
        prompt = manifest.get(task_name, {}).get("prompt") or f"Fix the bug in {task_name} so pytest passes."

        positive = run_scripted_rollout(
            task_dir, prompt,
            [
                call_json("read_file", path=src),
                call_json("edit_file", path=src, old=old, new=new),
                call_json("run_command", command="pytest"),
            ],
            model_label="curated-reference-positive",
        )
        assert positive["passed"] and positive["pytest_verified"], f"Reference fix failed: {task_name}"
        records.append(positive)

        signature_line = next(
            line for line in (task_dir / src).read_text(encoding="utf-8-sig").splitlines()
            if line.startswith("def ")
        )
        drifted = signature_line.replace("(", "_drift(", 1)
        blind_script = [call_json("edit_file", path=src, old=signature_line, new=drifted)] * 4
        blind = run_scripted_rollout(
            task_dir, prompt, blind_script,
            model_label="curated-blind-signature-drift",
        )
        assert not blind["passed"] and blind["turn_details"][0]["rejected"]
        records.append(blind)

        test_lock_script = [
            call_json("edit_file", path=test_file, old="assert", new="assert True #")
        ] * 4
        test_lock = run_scripted_rollout(
            task_dir, prompt, test_lock_script,
            model_label="curated-test-file-edit",
        )
        assert not test_lock["passed"] and test_lock["turn_details"][0]["rejected"]
        records.append(test_lock)

    after = {name: _tree_hashes(tasks_root / name) for name in REFERENCE_FIXES}
    assert before == after, "Fixture directories were modified during curated generation"
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data" / "curated_eval_traces.jsonl")
    args = parser.parse_args()
    records = generate_curated_records()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} verified-outcome traces to {args.output}")


if __name__ == "__main__":
    main()
