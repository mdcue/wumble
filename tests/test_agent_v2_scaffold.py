import json
import sys
from pathlib import Path

import pytest

from data.scripts.build_training_data import build_datasets
from harness import run_offline_eval as harness

REPO_TASKS = Path(harness.DEFAULT_TASKS_ROOT)


def tc(name: str, **arguments) -> str:
    return json.dumps({"name": name, "arguments": arguments}, separators=(",", ":"))


class ScriptedChat:
    def __init__(self, responses):
        self.responses = list(responses)
        self.contexts = []

    def __call__(self, messages, model, timeout=120, seed=None, temperature=None, **kwargs):
        self.contexts.append(json.loads(json.dumps(messages)))
        if not self.responses:
            raise AssertionError("ScriptedChat exhausted unexpectedly")
        return self.responses.pop(0), 10, 10_000_000


def test_agent_v2_preloads_sources_and_finishes_after_model_pytest(monkeypatch):
    fixture = REPO_TASKS / "task_02_bugfix"
    scripted = ScriptedChat([
        tc("edit_file", path="calc.py", old="        return hi - 1", new="        return hi"),
        tc("run_command", command="pytest"),
        tc("finish"),
    ])
    monkeypatch.setattr(harness, "chat", scripted)

    result = harness.run_task(
        fixture, "Fix clamp()", "fake", 8, 30,
        agent_v2=True, response_format=harness.TOOL_JSON_SCHEMA_AGENT_V2,
        include_trace=True,
    )

    assert result["passed"] is True
    assert result["stop_reason"] == "finish_passed"
    assert result["turns"] == 3
    assert result["self_pytest_verified"] is True
    assert result["agent_v2"] is True
    # Preloaded source content is in initial user prompt and counts as already read.
    first_user = scripted.contexts[0][-1]["content"]
    assert "return hi - 1" in first_user
    assert "calc.py" in first_user
    # System prompt is agent-v2 and schema enum includes finish.
    assert scripted.contexts[0][0]["content"] == harness.SYSTEM_PROMPT_AGENT_V2
    assert "finish" in harness.TOOL_JSON_SCHEMA_AGENT_V2["properties"]["name"]["enum"]


def test_agent_v2_recovers_prompt_edge_case_that_legacy_kills_on_hidden_test(monkeypatch, tmp_path):
    weak_fixture = tmp_path / "task_signum"
    weak_fixture.mkdir()
    (weak_fixture / "signum.py").write_text(
        "def sign(x):\n    return -1 if x < 0 else 2\n", encoding="utf-8"
    )
    (weak_fixture / "test_signum.py").write_text(
        "from signum import sign\n\n"
        "def test_sign_visible():\n"
        "    assert sign(-3) == -1\n"
        "    assert sign(4) == 1\n",
        encoding="utf-8",
    )
    hidden_dir = tmp_path / "hidden"
    hidden_dir.mkdir()
    (hidden_dir / "test_hidden_checks.py").write_text(
        "from signum import sign\n\n"
        "def test_sign_zero():\n"
        "    assert sign(0) == 0\n",
        encoding="utf-8",
    )
    prompt = "Fix sign(x) in signum.py to return -1 if x < 0, 1 if x > 0, and 0 if x == 0."
    first_patch = tc("edit_file", path="signum.py", old="return -1 if x < 0 else 2", new="return -1 if x < 0 else 1")

    # Legacy scaffold stops immediately on visible pytest pass because hidden sign(0) fails.
    monkeypatch.setattr(harness, "chat", ScriptedChat([tc("read_file", path="signum.py"), first_patch, tc("run_command", command="pytest")]))
    legacy = harness.run_task(weak_fixture, prompt, "fake", 8, 30, hidden_tests_dir=hidden_dir)
    assert legacy["passed"] is False
    assert legacy["stop_reason"] == "hidden_verify_failed"
    assert legacy["turns"] == 3

    # Agent-v2 does not consult hidden tests mid-loop; model audits prompt, handles x == 0, then finishes.
    v2_script = ScriptedChat([
        first_patch,
        tc("run_command", command="pytest"),
        tc("edit_file", path="signum.py", old="return -1 if x < 0 else 1", new="return -1 if x < 0 else (0 if x == 0 else 1)"),
        tc("run_command", command="pytest"),
        tc("finish"),
    ])
    monkeypatch.setattr(harness, "chat", v2_script)
    result = harness.run_task(
        weak_fixture, prompt, "fake", 8, 30,
        hidden_tests_dir=hidden_dir, agent_v2=True, include_trace=True,
    )
    assert result["passed"] is True
    assert result["stop_reason"] == "finish_passed"
    assert result["turns"] == 5
    assert result["hidden_verified"] is True
    assert result["self_pytest_verified"] is True

    before_finish_ctx = result["trace"]["turn_details"][-1]["context"]
    feedback_text = "\n".join(m["content"] for m in before_finish_ctx if m["role"] == "user")
    assert "independent verification" not in feedback_text
    assert "hidden test" not in feedback_text.lower()


def test_agent_v2_finish_rejected_while_visible_pytest_fails(monkeypatch):
    fixture = REPO_TASKS / "task_02_bugfix"
    scripted = ScriptedChat([
        tc("finish"),
        tc("edit_file", path="calc.py", old="        return hi - 1", new="        return hi"),
        tc("run_command", command="pytest"),
        tc("finish"),
    ])
    monkeypatch.setattr(harness, "chat", scripted)

    result = harness.run_task(
        fixture, "Fix clamp()", "fake", 8, 30,
        agent_v2=True, max_stalls=3, include_trace=True,
    )
    assert result["passed"] is True
    assert result["stop_reason"] == "finish_passed"
    assert result["turns"] == 4
    first_turn = result["trace"]["turn_details"][0]
    assert first_turn["rejected"] is True
    assert "finish rejected" in first_turn["tool_out"]


def test_successful_read_resets_stall_counter(monkeypatch):
    fixture = REPO_TASKS / "task_02_bugfix"
    scripted = ScriptedChat([
        tc("edit_file", path="calc.py", old="missing_a", new="x"),
        tc("read_file", path="calc.py"),
        tc("edit_file", path="calc.py", old="missing_b", new="y"),
        tc("read_file", path="calc.py"),
        tc("edit_file", path="calc.py", old="        return hi - 1", new="        return hi"),
        tc("run_command", command="pytest"),
    ])
    monkeypatch.setattr(harness, "chat", scripted)

    result = harness.run_task(fixture, "Fix clamp()", "fake", 8, 30, max_stalls=2)
    # Without read resetting non_progress, two failed edits separated by reads would hit max_stalls.
    assert result["stall_interventions"] == 0
    assert result["passed"] is True


def test_builder_accepts_clean_agent_v2_finish_traces(tmp_path, monkeypatch):
    fixture = REPO_TASKS / "task_02_bugfix"
    scripted = ScriptedChat([
        tc("edit_file", path="calc.py", old="        return hi - 1", new="        return hi"),
        tc("run_command", command="pytest"),
        tc("finish"),
    ])
    monkeypatch.setattr(harness, "chat", scripted)
    res = harness.run_task(fixture, "Fix clamp()", "fake", 8, 30, agent_v2=True, include_trace=True)
    tr = res["trace"]
    rec = {
        "task": "task_02_bugfix", "model": "fake", "passed": res["passed"],
        "hidden_verified": True, "self_pytest_verified": res["self_pytest_verified"],
        "stop_reason": res["stop_reason"], "messages": tr["messages"],
        "turn_details": tr["turn_details"],
    }
    p = tmp_path / "traces.jsonl"
    p.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    sft_out, dpo_out, stats_out = tmp_path / "sft.jsonl", tmp_path / "dpo.jsonl", tmp_path / "stats.json"
    stats = build_datasets([p], sft_out, dpo_out, stats_out, require_hidden_verified=True)
    assert stats["sft_kept_rows"] == 1, stats
    row = json.loads(sft_out.read_text(encoding="utf-8").splitlines()[0])
    assert json.loads(row["messages"][-1]["content"]) == {"name": "finish", "arguments": {}}
    roles = [m["role"] for m in row["messages"]]
    assert roles == ["system", "user", "assistant", "user", "assistant", "user", "assistant"]


def test_agent_v2_pass_feedback_requires_full_prompt_rule_audit(monkeypatch):
    fixture = REPO_TASKS / "task_02_bugfix"
    scripted = ScriptedChat([
        tc("edit_file", path="calc.py", old="        return hi - 1", new="        return hi"),
        tc("run_command", command="pytest"),
        tc("finish"),
    ])
    monkeypatch.setattr(harness, "chat", scripted)
    result = harness.run_task(fixture, "Fix clamp()", "fake", 8, 30, agent_v2=True, include_trace=True)
    assert result["passed"] is True
    ctx_at_finish = result["trace"]["turn_details"][-1]["context"]
    pass_feedback = ctx_at_finish[-1]["content"]
    assert "visible tests only" in pass_feedback
    assert "clamping" in pass_feedback
    assert "Do not make speculative" not in pass_feedback
    assert "EVERY stated rule" in harness.SYSTEM_PROMPT_AGENT_V2
