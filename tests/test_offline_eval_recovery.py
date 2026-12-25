import json
import sys
from pathlib import Path

from harness import run_offline_eval as harness

REPO_TASKS = Path(harness.DEFAULT_TASKS_ROOT)


def tc(name: str, **arguments) -> str:
    return json.dumps({"name": name, "arguments": arguments})


class ScriptedChat:
    def __init__(self, responses):
        self.responses = list(responses)
        self.contexts = []
        self.seeds = []

    def __call__(self, messages, model, timeout=120, seed=None, temperature=None, **kwargs):
        self.contexts.append(json.loads(json.dumps(messages)))
        self.seeds.append(seed)
        if not self.responses:
            raise AssertionError("ScriptedChat exhausted unexpectedly")
        return self.responses.pop(0), 10, 10_000_000


def test_partial_edit_repeat_loop_recovers_from_real_pytest_feedback(monkeypatch):
    fixture = REPO_TASKS / "task_04_edge_cases"
    scripted = ScriptedChat([
        tc("edit_file", path="scoring.py", old="def normalize_score(score):", new="def normalize_score(x):"),
        tc("read_file", path="scoring.py"),
        tc("edit_file", path="scoring.py", old="    if score < min_val:\n        return max_val", new="    if score < min_val:\n        return min_val"),
        tc("edit_file", path="scoring.py", old="    if score < min_val:\n        return max_val", new="    if score < min_val:\n        return min_val"),
        tc("edit_file", path="./scoring.py", old="    if score < min_val:\r\n        return max_val", new="    if score < min_val:\r\n        return min_val"),
        tc("edit_file", path="scoring.py", old="        return None", new="        return 0"),
        tc("run_command", command="pytest"),
    ])
    monkeypatch.setattr(harness, "chat", scripted)

    result = harness.run_task(fixture, "Fix normalize_score()", "fake", 8, 30, seed=42)

    assert result["passed"] is True
    assert result["turns"] == 7
    assert result["stop_reason"] == "pytest_passed"
    assert result["edits_applied"] == 2
    assert result["rejected_edits"] == 3
    assert result["auto_pytest_runs"] == 1
    auto_feedback = "\n".join(m["content"] for m in scripted.contexts[5] if m["role"] == "user")[-2000:]
    assert "automatic pytest" in auto_feedback
    assert "normalize_score(None)" in auto_feedback


def test_stall_cap_stops_early_when_loop_survives_auto_pytest(monkeypatch):
    fixture = REPO_TASKS / "task_02_bugfix"
    scripted = ScriptedChat([
        tc("edit_file", path="calc.py", old=f"missing_{i}", new="x")
        for i in range(4)
    ])
    monkeypatch.setattr(harness, "chat", scripted)

    result = harness.run_task(
        fixture, "Fix calc.py", "fake", max_turns=12, timeout=30,
        max_stalls=2, max_auto_tests=1,
    )
    assert result["passed"] is False
    assert result["stop_reason"] == "stall_cap"
    assert result["turns"] == 4
    # Blind edits never changed the workspace, so redundant pytest runs are skipped.
    assert result["auto_pytest_runs"] == 0
    assert result["stall_interventions"] == 1


def test_search_text_and_guarded_write_file(monkeypatch):
    fixture = REPO_TASKS / "task_04_edge_cases"
    good_source = (
        "def normalize_score(score, min_val=0, max_val=100):\n"
        "    if score is None:\n"
        "        return 0\n"
        "    if score < min_val:\n"
        "        return min_val\n"
        "    if score > max_val:\n"
        "        return max_val\n"
        "    return score\n"
    )
    scripted = ScriptedChat([
        tc("search_text", query="def normalize_score"),
        tc("write_file", path="scoring.py", content=good_source),
        tc("read_file", path="scoring.py"),
        tc("write_file", path="test_scoring.py", content="def test_x(): assert True\n"),
        tc("write_file", path="scoring.py", content=good_source),
        tc("run_command", command="pytest"),
    ])
    monkeypatch.setattr(harness, "chat", scripted)

    result = harness.run_task(fixture, "Fix normalize_score()", "fake", 8, 30)
    context = scripted.contexts[-1]
    feedback = [m["content"] for m in context if m["role"] == "user"]

    assert result["passed"] is True
    assert any("scoring.py:1:" in text for text in feedback)
    assert any("before editing" in text for text in feedback)
    assert any("editing test file" in text for text in feedback)
    assert any("Wrote file 'scoring.py'" in text for text in feedback)


def test_chat_sends_seed_and_temperature_options(monkeypatch):
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"message":{"content":"{}"},"eval_count":3,"eval_duration":1000000000}'

    def fake_urlopen(req, timeout):
        captured.update(json.loads(req.data.decode("utf-8")))
        return FakeResponse()

    monkeypatch.setattr(harness.request, "urlopen", fake_urlopen)
    harness.chat([{"role": "user", "content": "hi"}], "m", seed=123, temperature=0.2)
    assert captured["options"] == {"seed": 123, "temperature": 0.2}


def test_cli_multi_seed_writes_separate_records_and_summary(monkeypatch, tmp_path, capsys):
    out = tmp_path / "runs.jsonl"
    calls: dict[int, int] = {}
    body_old = "    if score is None:\n        return None\n    if score < min_val:\n        return max_val"
    body_new = "    if score is None:\n        return 0\n    if score < min_val:\n        return min_val"

    def fake_chat(messages, model, timeout=120, seed=None, temperature=None, **kwargs):
        n = calls.get(seed, 0)
        calls[seed] = n + 1
        responses = [
            tc("read_file", path="scoring.py"),
            tc("edit_file", path="scoring.py", old=body_old, new=body_new),
            tc("run_command", command="pytest"),
        ]
        return responses[n], 10, 10_000_000

    monkeypatch.setattr(harness, "chat", fake_chat)
    monkeypatch.setattr(sys, "argv", [
        "run_offline_eval.py", "--tasks", "task_04_edge_cases",
        "--seeds", "7", "8", "--no-csv", "--log-jsonl", str(out),
    ])
    harness.main()

    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["seed"] for r in records] == [7, 8]
    assert all(r["passed"] for r in records)
    stdout = capsys.readouterr().out
    assert "Multi-seed pass rate (2 seeds): mean=1.000 std=0.000 min=1.000 max=1.000" in stdout
