import json
from pathlib import Path

import pytest

from data.scripts.build_training_data import build_datasets
from harness import run_offline_eval as harness
from scripts.create_eval_suites import SPECS, verify_and_write_suite

REPO_TASKS = Path(harness.DEFAULT_TASKS_ROOT)


def tc(name: str, **arguments) -> str:
    return json.dumps({"name": name, "arguments": arguments})


def test_chat_sends_format_and_populates_metadata(monkeypatch):
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({
                "message": {"content": "{}"},
                "eval_count": 4,
                "eval_duration": 2_000_000_000,
                "done_reason": "stop",
                "prompt_eval_count": 77,
            }).encode("utf-8")

    def fake_urlopen(req, timeout):
        captured.update(json.loads(req.data.decode("utf-8")))
        return FakeResponse()

    monkeypatch.setattr(harness.request, "urlopen", fake_urlopen)
    harness.chat(
        [{"role": "user", "content": "hi"}], "m",
        num_ctx=4096, response_format=harness.TOOL_JSON_SCHEMA,
    )
    assert captured["format"]["type"] == "object"
    assert captured["options"]["num_ctx"] == 4096
    assert harness.LAST_CHAT_METADATA["done_reason"] == "stop"
    assert harness.LAST_CHAT_METADATA["prompt_eval_count"] == 77


def test_run_task_forwards_optional_kwargs_and_survives_http_errors(monkeypatch):
    from urllib.error import HTTPError
    import io

    seen_kwargs = []
    calls = {"n": 0}

    def flaky_chat(messages, model, timeout=120, **kwargs):
        calls["n"] += 1
        seen_kwargs.append(kwargs)
        if calls["n"] == 1:
            raise HTTPError(
                "http://127.0.0.1:11434/api/chat", 500, "Internal Server Error", {},
                io.BytesIO(b'{"error":"prediction aborted, token repeat limit reached"}'),
            )
        return (
            tc("read_file", path="calc.py") if calls["n"] == 2 else (
                tc("edit_file", path="calc.py", old="return hi - 1", new="return hi") if calls["n"] == 3
                else tc("run_command", command="pytest")
            )
        ), 10, 1_000_000_000

    monkeypatch.setattr(harness, "chat", flaky_chat)
    result = harness.run_task(
        REPO_TASKS / "task_02_bugfix", "Fix calc.py", "fake", 8, 30,
        num_ctx=4096, num_predict=512, keep_alive="10m",
        response_format=harness.TOOL_JSON_SCHEMA, include_trace=True,
    )
    assert result["passed"] is True
    assert result["request_errors"] == 1
    assert result["self_pytest_verified"] is True
    assert seen_kwargs[0]["response_format"] == harness.TOOL_JSON_SCHEMA
    assert seen_kwargs[0]["num_ctx"] == 4096
    assert result["trace"]["turn_details"][0]["parse_note"] == "request_error"
    assert result["trace"]["turn_details"][0]["rejected"] is True


def test_cli_refuses_existing_log_jsonl_without_allow_append(monkeypatch, tmp_path):
    out = tmp_path / "existing.jsonl"
    out.write_text('{"old": true}\n', encoding="utf-8")
    called = {"n": 0}

    def fake_chat(*args, **kwargs):
        called["n"] += 1
        raise AssertionError("chat must not be called when output path already exists")

    monkeypatch.setattr(harness, "chat", fake_chat)
    import sys
    monkeypatch.setattr(sys, "argv", [
        "run_offline_eval.py", "--tasks", "task_02_bugfix", "--no-csv", "--log-jsonl", str(out),
    ])
    with pytest.raises(SystemExit, match="Refusing to overwrite/append"):
        harness.main()
    assert called["n"] == 0
    assert out.read_text(encoding="utf-8") == '{"old": true}\n'


def test_edit_before_read_error_includes_current_content(monkeypatch):
    responses = iter([
        tc("edit_file", path="calc.py", old="return hi - 1", new="return hi"),
        tc("read_file", path="calc.py"),
    ])
    def scripted(messages, model, timeout=120, **kwargs):
        try:
            return next(responses), 5, 1_000_000_000
        except StopIteration:
            return tc("list_files"), 5, 1_000_000_000

    monkeypatch.setattr(harness, "chat", scripted)
    result = harness.run_task(REPO_TASKS / "task_02_bugfix", "Fix", "fake", 4, 30, include_trace=True)
    ctx_after_first = result["trace"]["turn_details"][1]["context"]
    first_error = [m["content"] for m in ctx_after_first if m["role"] == "user"][-1]
    assert "before editing" in first_error
    assert "Current content of calc.py:" in first_error
    assert "return hi - 1" in first_error


def test_sft_has_no_fake_suffix_no_fences_and_excludes_final_verify_pass(tmp_path):
    # 1) Clean trace whose raw responses are fenced -> canonical JSON targets, no fake suffix.
    fenced = lambda s: f"```json\n{s}\n```"
    raw_turns = [
        {"turn": 1, "context": [{"role": "system", "content": "S"}, {"role": "user", "content": "Fix"}],
         "response": fenced(tc("read_file", path="calc.py")), "call": {"name": "read_file", "arguments": {"path": "calc.py"}},
         "rejected": False, "parse_note": "ok"},
        {"turn": 2, "context": [{"role": "system", "content": "S"}, {"role": "user", "content": "Fix"},
                                {"role": "assistant", "content": "raw"}, {"role": "user", "content": "Tool output:\ncode"}],
         "response": fenced(tc("edit_file", path="calc.py", old="return hi - 1", new="return hi")),
         "call": {"name": "edit_file", "arguments": {"path": "calc.py", "old": "return hi - 1", "new": "return hi"}},
         "rejected": False, "parse_note": "ok"},
        {"turn": 3, "context": [{"role": "system", "content": "S"}, {"role": "user", "content": "Fix"},
                                {"role": "assistant", "content": "raw1"}, {"role": "user", "content": "Tool output:\ncode"},
                                {"role": "assistant", "content": "raw2"}, {"role": "user", "content": "Tool output:\nUpdated"}],
         "response": fenced(tc("run_command", command="pytest")),
         "call": {"name": "run_command", "arguments": {"command": "pytest"}},
         "rejected": False, "parse_note": "ok"},
    ]
    trace = {
        "task": "task_02_bugfix", "model": "fake", "passed": True, "hidden_verified": True,
        "pytest_verified": True, "self_pytest_verified": True, "stop_reason": "pytest_passed",
        "messages": [], "turn_details": raw_turns,
    }
    bad_turn = {
        "turn": 1, "context": trace["turn_details"][0]["context"],
        "response": tc("edit_file", path="calc.py", old="x", new="y"),
        "call": {"name": "edit_file", "arguments": {"path": "calc.py", "old": "x", "new": "y"}},
        "tool_out": "ERROR: call read_file first", "rejected": True, "parse_note": "ok",
    }
    dirty = dict(trace, passed=False, hidden_verified=False, pytest_verified=False, self_pytest_verified=False,
                 stop_reason="stall_cap", turn_details=[bad_turn])
    final_verify = dict(trace, stop_reason="final_verify_passed", self_pytest_verified=False, pytest_verified=False)

    p = tmp_path / "traces.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in (trace, dirty, final_verify)), encoding="utf-8")
    sft_out, dpo_out, stats_out = tmp_path / "sft.jsonl", tmp_path / "dpo.jsonl", tmp_path / "st.json"
    stats = build_datasets([p], sft_out, dpo_out, stats_out, require_hidden_verified=True)

    assert stats["sft_kept_rows"] == 1
    assert stats["sft_drop_reasons"].get("not_model_pytest_verified") == 1
    sft = [json.loads(l) for l in sft_out.read_text(encoding="utf-8").splitlines()]
    assert len(sft) == 1
    msgs = sft[0]["messages"]
    assert msgs[-1]["role"] == "assistant"
    assert all("Verified with pytest" not in m["content"] for m in msgs)
    for m in msgs:
        if m["role"] == "assistant":
            obj = json.loads(m["content"])
            assert m["content"] == json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    roles = [m["role"] for m in msgs[1:]]
    assert roles == ["user", "assistant", "user", "assistant", "user", "assistant"]

    # Turn-level DPO: exact shared initial context C0 between clean read_file and rejected edit_file.
    dpo = [json.loads(l) for l in dpo_out.read_text(encoding="utf-8").splitlines()]
    assert len(dpo) == 1
    pair = dpo[0]
    assert pair["metadata"]["pair_level"] == "turn"
    assert pair["prompt"][-1]["role"] == "user"
    assert len(pair["chosen"]) == 1 and len(pair["rejected"]) == 1
    assert json.loads(pair["chosen"][0]["content"])["name"] == "read_file"
    assert pair["rejected"][0]["content"] == bad_turn["response"]


def test_verify_and_write_suite_keeps_references_out_of_task_roots(tmp_path):
    tasks_root = tmp_path / "eval_tasks_custom"
    hidden_root = tmp_path / "eval_hidden"
    verify_and_write_suite(SPECS[:1], "custom_suite", tasks_root, hidden_root)
    assert not (tasks_root / "references.json").exists()
    refs_file = tmp_path / "eval_references" / "custom_suite.json"
    assert refs_file.is_file()
    data = json.loads(refs_file.read_text(encoding="utf-8"))
    assert SPECS[0]["id"] in data
