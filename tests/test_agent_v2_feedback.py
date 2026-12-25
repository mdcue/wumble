import json
from pathlib import Path

from harness import run_offline_eval as harness

REPO_TASKS = Path(harness.DEFAULT_TASKS_ROOT)


def tc(name: str, **arguments) -> str:
    return json.dumps({"name": name, "arguments": arguments}, separators=(",", ":"))


class ScriptedChat:
    def __init__(self, responses, done_reason="stop"):
        self.responses = list(responses)
        self.done_reason = done_reason
        self.contexts = []

    def __call__(self, messages, model, timeout=120, seed=None, temperature=None, **kwargs):
        self.contexts.append(json.loads(json.dumps(messages)))
        harness.LAST_CHAT_METADATA["done_reason"] = self.done_reason
        return self.responses.pop(0), 10, 10_000_000


def _make_guard_task(tmp_path, hidden_body):
    task_dir = tmp_path / "task_guard"
    task_dir.mkdir()
    (task_dir / "guard.py").write_text(
        "def in_range(x):\n    return x >= -1\n", encoding="utf-8"
    )
    (task_dir / "test_guard.py").write_text(
        "from guard import in_range\n\n"
        "def test_visible():\n"
        "    assert in_range(5) is True\n",
        encoding="utf-8",
    )
    hidden_dir = tmp_path / "hidden"
    hidden_dir.mkdir()
    (hidden_dir / "test_hidden_checks.py").write_text(
        "from guard import in_range\n\n" + hidden_body + "\n",
        encoding="utf-8",
    )
    prompt = "Fix in_range(x) in guard.py to return True for x >= 0 and False otherwise."
    return task_dir, hidden_dir, prompt


def test_agent_v2_noop_after_visible_pass_offers_finish_or_real_delta(monkeypatch, tmp_path):
    task_dir, hidden_dir, prompt = _make_guard_task(
        tmp_path, "def test_neg():\n    assert in_range(-1) is False"
    )
    scripted = ScriptedChat([
        tc("edit_file", path="guard.py", old="    return x >= -1", new="    return (x >= -1)"),
        tc("run_command", command="pytest"),
        tc("edit_file", path="guard.py", old="    return (x >= -1)", new="    return (x >= -1)"),
        tc("run_command", command="pytest"),
        tc("finish"),
    ])
    monkeypatch.setattr(harness, "chat", scripted)

    result = harness.run_task(
        task_dir, prompt, "fake", 8, 30,
        hidden_tests_dir=hidden_dir, agent_v2=True, include_trace=True,
    )
    assert result["noop_identical_turns"] == 1
    assert result["finish_accepted"] is True
    user_msgs = [m["content"] for m in scripted.contexts[3] if m["role"] == "user"]
    noop_feedback = user_msgs[-1]
    assert "old and new are identical" in noop_feedback
    assert "ALREADY contains" in noop_feedback
    assert "finish" in noop_feedback


def test_agent_v2_audit_budget_stop_reason_not_mislabeled_as_finish(monkeypatch, tmp_path):
    task_dir, hidden_dir, prompt = _make_guard_task(
        tmp_path, "def test_neg():\n    assert in_range(-1) is False"
    )
    scripted = ScriptedChat([
        tc("edit_file", path="guard.py", old="    return x >= -1", new="    return (x >= -1)"),
        tc("run_command", command="pytest"),
        tc("edit_file", path="guard.py", old="    return (x >= -1)", new="    return (x >= -1)"),
        tc("edit_file", path="guard.py", old="    return (x >= -1)", new="    return (x >= -1)"),
        tc("read_file", path="guard.py"),
    ])
    monkeypatch.setattr(harness, "chat", scripted)
    result = harness.run_task(
        task_dir, prompt, "fake", 8, 30,
        hidden_tests_dir=hidden_dir, agent_v2=True, include_trace=True,
    )
    assert result["stop_reason"] == "audit_budget_exhausted"
    assert result["finish_accepted"] is False
    assert result["finish_rejected_turns"] == 0
    assert result["passed"] is False


def test_agent_v2_finish_rejected_counter_and_length_counter(monkeypatch):
    fixture = REPO_TASKS / "task_02_bugfix"
    scripted = ScriptedChat([
        tc("finish"),
        tc("edit_file", path="calc.py", old="        return hi - 1", new="        return hi"),
        tc("run_command", command="pytest"),
        tc("finish"),
    ], done_reason="length")
    monkeypatch.setattr(harness, "chat", scripted)
    result = harness.run_task(fixture, "Fix clamp()", "fake", 8, 30, agent_v2=True)
    assert result["passed"] is True
    assert result["finish_rejected_turns"] == 1
    assert result["finish_accepted"] is True
    assert result["length_truncated_turns"] == 4


def test_repeat_penalty_forwarded_to_ollama_options_and_mocks(monkeypatch):
    payloads = []

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({
                "message": {"content": "{}"},
                "eval_count": 2,
                "eval_duration": 1000000,
                "done_reason": "stop",
            }).encode("utf-8")

    def fake_urlopen(req, timeout=None):
        payloads.append(json.loads(req.data.decode("utf-8")))
        return FakeResp()

    monkeypatch.setattr(harness.request, "urlopen", fake_urlopen)
    harness.chat([], "fake-model", repeat_penalty=1.15)
    harness.chat([], "fake-model")
    assert payloads[0]["options"]["repeat_penalty"] == 1.15
    assert "repeat_penalty" not in payloads[1].get("options", {})

    fixture = REPO_TASKS / "task_02_bugfix"
    seen_kwargs = []

    def capture_chat(messages, model, timeout=120, **kwargs):
        seen_kwargs.append(kwargs)
        return tc("edit_file", path="calc.py", old="        return hi - 1", new="        return hi"), 5, 5_000_000

    monkeypatch.setattr(harness, "chat", capture_chat)
    harness.run_task(fixture, "Fix clamp()", "fake", 4, 30, repeat_penalty=1.2)
    harness.run_task(fixture, "Fix clamp()", "fake", 4, 30)
    assert seen_kwargs[0].get("repeat_penalty") == 1.2
    assert "repeat_penalty" not in seen_kwargs[-1]
