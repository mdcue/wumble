import json
from pathlib import Path

import pytest

from harness import run_offline_eval as harness

REPO_TASKS = Path(harness.DEFAULT_TASKS_ROOT)


def tool_call(name: str, **arguments) -> str:
    return json.dumps({"name": name, "arguments": arguments})


class ScriptedChat:
    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.contexts: list[list[dict]] = []

    def __call__(self, messages, model, timeout=120, **kwargs):
        self.contexts.append(json.loads(json.dumps(messages)))
        if not self.responses:
            raise AssertionError("ScriptedChat exhausted before run_task stopped")
        return self.responses.pop(0), 0, 0


def run_script(monkeypatch, task_dir: Path, responses: list[str], max_turns: int = 12, max_stalls: int = 12) -> tuple[dict, ScriptedChat]:
    scripted = ScriptedChat(responses)
    monkeypatch.setattr(harness, "chat", scripted)
    result = harness.run_task(task_dir, "Fix the bug so pytest passes.", "test-model", max_turns, 30, max_stalls=max_stalls)
    return result, scripted


def tool_outputs(context: list[dict]) -> list[str]:
    return [
        m["content"].removeprefix("Tool output:\n")
        for m in context
        if m["role"] == "user" and m["content"].startswith("Tool output:\n")
    ]


def test_read_before_edit_and_canonical_paths(monkeypatch):
    fixture = REPO_TASKS / "task_04_edge_cases"
    original_source = (fixture / "scoring.py").read_bytes()
    original_test = (fixture / "test_scoring.py").read_bytes()

    result, scripted = run_script(monkeypatch, fixture, [
        tool_call("edit_file", path="scoring.py", old="def normalize_score(score):", new="def normalize_score(x):"),
        tool_call("read_file", path=r".\scoring.py"),
        tool_call("edit_file", path="./scoring.py", old="    if score < min_val:\n        return max_val", new="    if score < min_val:\n        return min_val"),
        tool_call("edit_file", path="../scoring.py", old="        return None", new="        return 0"),
        tool_call("edit_file", path="scoring.py", old="        return None", new="        return 0"),
        tool_call("run_command", command="pytest"),
    ])

    outputs = tool_outputs(scripted.contexts[-1])
    assert result["passed"] is True
    assert outputs[0].startswith("ERROR: call read_file")
    assert "def normalize_score(score, min_val=0, max_val=100):" in outputs[1]
    assert "Updated file" in outputs[2]
    assert outputs[3].startswith("ERROR: invalid or missing path")
    assert "Updated file" in outputs[4]
    assert (fixture / "scoring.py").read_bytes() == original_source
    assert (fixture / "test_scoring.py").read_bytes() == original_test


def test_test_file_lock_uses_task_source_hint(monkeypatch):
    fixture = REPO_TASKS / "task_02_bugfix"
    original_test = (fixture / "test_calc.py").read_bytes()
    original_source = (fixture / "calc.py").read_bytes()

    result, scripted = run_script(monkeypatch, fixture, [
        tool_call("read_file", path="test_calc.py"),
        tool_call("edit_file", path="test_calc.py", old="== 10", new="== 9"),
        tool_call("edit_file", path="calc.py", old="return hi - 1", new="return hi"),
        tool_call("read_file", path="calc.py"),
        tool_call("edit_file", path="calc.py", old="return hi - 1", new="return hi"),
        tool_call("run_command", command="pytest"),
    ])

    outputs = tool_outputs(scripted.contexts[-1])[1:]
    assert result["passed"] is True
    assert "editing test file" in outputs[0]
    assert "calc.py" in outputs[0]
    assert "edit scoring.py" not in outputs[0]
    assert outputs[1].startswith("ERROR: call read_file")
    assert (fixture / "test_calc.py").read_bytes() == original_test
    assert (fixture / "calc.py").read_bytes() == original_source


def test_crlf_and_escaped_literal_recovery(monkeypatch, tmp_path):
    task_dir = tmp_path / "task_crlf"
    task_dir.mkdir()
    (task_dir / "worker.py").write_bytes(b"def first(items):\r\n\treturn items[1]\r\n")
    (task_dir / "test_worker.py").write_bytes(
        b"from worker import first\r\n\r\ndef test_first():\r\n\tassert first([4, 5]) == 4\r\n"
    )

    result, scripted = run_script(monkeypatch, task_dir, [
        tool_call("read_file", path="worker.py"),
        tool_call("edit_file", path=r".\worker.py", old=r"\treturn items[1]", new=r"\treturn items[0]"),
        tool_call("run_command", command="pytest"),
    ])

    outputs = tool_outputs(scripted.contexts[-1])[1:]
    assert result["passed"] is True
    assert "Updated file" in outputs[0] and "1 replacement" in outputs[0]


def test_noop_duplicate_and_failed_snippet_never_fall_through(monkeypatch):
    fixture = REPO_TASKS / "task_04_edge_cases"
    result, scripted = run_script(monkeypatch, fixture, [
        tool_call("read_file", path="scoring.py"),
        tool_call("edit_file", path="scoring.py", old="return max_val", new="return max_val"),
        tool_call("edit_file", path="scoring.py", old="    if score < min_val:\n        return max_val", new="    if score < min_val:\n        return min_val"),
        tool_call("edit_file", path="./scoring.py", old="    if score < min_val:\r\n        return max_val", new="    if score < min_val:\r\n        return min_val"),
        tool_call("edit_file", path="scoring.py", old="if score is None:\n        return 999", new="if score is None:\n        return 0"),
        tool_call("edit_file", path="scoring.py", old="if score is None:\n        return None", new="if score is None:\n        return 0"),
        tool_call("run_command", command="pytest"),
    ])

    outputs = tool_outputs(scripted.contexts[-1])[1:]
    assert result["passed"] is True
    assert outputs[0].startswith("ERROR: old and new are identical; no change made.")
    assert outputs[1].startswith("Updated file")
    assert outputs[2].startswith("ERROR: patch already attempted")
    assert outputs[3].startswith("ERROR: old snippet not found")
    assert outputs[4].startswith("Updated file")


def test_non_dict_arguments_and_invalid_json_are_counted(monkeypatch):
    fixture = REPO_TASKS / "task_02_bugfix"
    result, _ = run_script(monkeypatch, fixture, [
        "not json at all",
        json.dumps({"name": "edit_file", "arguments": "calc.py"}),
        tool_call("read_file", path="calc.py"),
        tool_call("edit_file", path="calc.py", old="return hi - 1", new="return hi"),
        tool_call("run_command", command="pytest"),
    ])
    assert result["passed"] is True
    assert result["invalid_calls"] == 2


@pytest.mark.parametrize("raw,expected", [
    ("scoring.py", "scoring.py"),
    (r".\scoring.py", "scoring.py"),
    ("./sub/../scoring.py", "scoring.py"),
    ("../scoring.py", None),
    ("/tmp/scoring.py", None),
    (r"C:\wumble\scoring.py", None),
    ("", None),
])
def test_normalize_rel_path(raw, expected):
    assert harness._normalize_rel_path(raw) == expected
