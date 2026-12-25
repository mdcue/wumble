import json
from pathlib import Path

from harness import run_offline_eval as harness

REPO_TASKS = Path(harness.DEFAULT_TASKS_ROOT)


def tc(name: str, **arguments) -> str:
    return json.dumps({"name": name, "arguments": arguments})


class Scripted:
    def __init__(self, items):
        self.items = list(items)
        self.contexts = []

    def __call__(self, messages, model, timeout=120, **kwargs):
        self.contexts.append(json.loads(json.dumps(messages)))
        assert self.items, "Scripted responses exhausted unexpectedly"
        return self.items.pop(0), 0, 0


def test_multi_call_executes_first_read_only_and_never_tail_edit(monkeypatch):
    fixture = REPO_TASKS / "task_02_bugfix"
    original = (fixture / "calc.py").read_bytes()
    # Exact model failure mode from logs: read + edit emitted as comma-separated JSON objects.
    multi = (
        '{"name":"read_file","arguments":{"path":"calc.py"}}, '
        '{"name":"edit_file","arguments":{"path":"calc.py","old":"def add","new":"BAD"}}'
    )
    scripted = Scripted([
        multi,
        tc("edit_file", path="calc.py", old="return hi - 1", new="return hi"),
        tc("run_command", command="pytest"),
    ])
    monkeypatch.setattr(harness, "chat", scripted)

    result = harness.run_task(fixture, "Fix calc.py", "fake", 5, 30)
    second_turn_feedback = "\n".join(
        m["content"] for m in scripted.contexts[1] if m["role"] == "user"
    )
    assert result["passed"] is True
    assert result["invalid_calls"] == 0
    assert result["protocol_warnings"] == 1
    assert "def clamp(val, lo, hi):" in second_turn_feedback  # read actually executed
    assert "protocol deviation recovered" in second_turn_feedback
    assert (fixture / "calc.py").read_bytes() == original


def test_missing_arguments_list_files_and_extra_brace_recovery():
    call, note = harness.extract_tool_response('{"name":"list_files"}')
    assert call == {"name": "list_files", "arguments": {}}
    assert note == "missing_arguments"

    qwen_raw = (
        '```json\n{"name":"edit_file","arguments":{"path":"scoring.py","old":"a","new":"b"}}}\n```'
    )
    call2, note2 = harness.extract_tool_response(qwen_raw)
    assert call2["name"] == "edit_file" and call2["arguments"]["old"] == "a"
    assert note2 == "trailing_syntax"


def test_trailing_newline_mismatch_cannot_corrupt_python_syntax(monkeypatch):
    # Exact trace failure reproduced from real logs: old ends with \n, new does not.
    fixture = REPO_TASKS / "task_02_bugfix"
    scripted = Scripted([
        tc("read_file", path="calc.py"),
        tc("edit_file", path="calc.py", old="    if val > hi:\n        return hi - 1\n", new="    if val > hi:\n        return hi"),
        tc("run_command", command="pytest"),
    ])
    monkeypatch.setattr(harness, "chat", scripted)
    result = harness.run_task(fixture, "Fix calc.py", "fake", 5, 30)
    assert result["passed"] is True
    assert result["stop_reason"] == "pytest_passed"


def test_invalid_syntax_edit_is_rejected_and_file_left_unchanged(monkeypatch):
    fixture = REPO_TASKS / "task_02_bugfix"
    scripted = Scripted([
        tc("read_file", path="calc.py"),
        tc("edit_file", path="calc.py", old="return hi - 1", new="return ("),
        tc("edit_file", path="calc.py", old="return hi - 1", new="return hi"),
        tc("run_command", command="pytest"),
    ])
    monkeypatch.setattr(harness, "chat", scripted)
    result = harness.run_task(fixture, "Fix calc.py", "fake", 6, 30)
    outputs = [
        m["content"] for m in scripted.contexts[-1]
        if m["role"] == "user" and m["content"].startswith("Tool output:\n")
    ]
    assert result["passed"] is True
    assert result["edits_applied"] == 1  # broken edit did NOT write
    assert any("invalid Python" in o and "File left unchanged" in o for o in outputs)


def test_reversed_old_new_gets_direction_feedback(monkeypatch):
    fixture = REPO_TASKS / "task_02_bugfix"
    scripted = Scripted([
        tc("read_file", path="calc.py"),
        # Full block reversed: old (fixed block) is absent, new (buggy block) already exists.
        tc("edit_file", path="calc.py",
           old="    if val > hi:\n        return hi\n    return val",
           new="    if val > hi:\n        return hi - 1\n    return val"),
        tc("edit_file", path="calc.py", old="        return hi - 1", new="        return hi"),
        tc("run_command", command="pytest"),
    ])
    monkeypatch.setattr(harness, "chat", scripted)
    result = harness.run_task(fixture, "Fix calc.py", "fake", 6, 30, max_stalls=10)
    assert result["passed"] is True
    feedback = "\n".join(m["content"] for m in scripted.contexts[-1] if m["role"] == "user")
    assert "proposed 'new' text ALSO appears" in feedback


def test_final_edit_on_turn_budget_is_verified_on_disk(monkeypatch):
    fixture = REPO_TASKS / "task_04_edge_cases"
    scripted = Scripted([
        tc("read_file", path="scoring.py"),
        tc("edit_file", path="scoring.py",
           old="    if score is None:\n        return None\n    if score < min_val:\n        return max_val",
           new="    if score is None:\n        return 0\n    if score < min_val:\n        return min_val"),
    ])
    monkeypatch.setattr(harness, "chat", scripted)
    result = harness.run_task(fixture, "Fix normalize_score", "fake", 2, 30)
    assert result["passed"] is True
    assert result["turns"] == 2
    assert result["stop_reason"] == "final_verify_passed"
    assert result["self_pytest_verified"] is False


def test_dirty_passing_rollout_excluded_from_clean_sft_and_input_deduped(tmp_path):
    from data.scripts.build_training_data import build_datasets

    fixture = REPO_TASKS / "task_02_bugfix"
    scripted = Scripted([
        tc("edit_file", path="calc.py", old="x", new="y"),  # rejected blind edit first
        tc("read_file", path="calc.py"),
        tc("edit_file", path="calc.py", old="return hi - 1", new="return hi"),
        tc("run_command", command="pytest"),
    ])
    # Avoid auto-pytest injection so script runs cleanly through all 4 turns.
    orig_chat = harness.chat
    harness.chat = scripted
    try:
        dirty = harness.run_task(fixture, "Fix", "fake", 8, 30, max_stalls=10, include_trace=True)
    finally:
        harness.chat = orig_chat
    assert dirty["passed"] and dirty["rejected_edits"] == 1
    trace = dirty.pop("trace")
    rec = {
        "task": "task_02_bugfix", "model": "fake", "prompt": "Fix",
        "passed": True, "pytest_verified": True, "stop_reason": dirty["stop_reason"],
        "messages": trace["messages"], "turn_details": trace["turn_details"],
    }
    # Write the same trace twice to prove content deduplication at load time.
    p = tmp_path / "in.jsonl"
    p.write_text(json.dumps(rec) + "\n" + json.dumps(rec) + "\n", encoding="utf-8")
    stats = build_datasets([p, p], tmp_path / "sft.jsonl", tmp_path / "dpo.jsonl", tmp_path / "stats.json")
    assert stats["raw_input_rows"] == 4
    assert stats["input_trace_rows"] == 1
    assert stats["sft_kept_rows"] == 0
    assert stats["sft_drop_reasons"] == {"contains_rejected_or_protocol_deviations": 1}


def test_partial_indented_line_cannot_splice_into_larger_expression(monkeypatch):
    fixture = REPO_TASKS / "task_02_bugfix"
    scripted = Scripted([
        tc("read_file", path="calc.py"),
        tc("edit_file", path="calc.py", old="        return hi", new="        return hi - 1"),
        tc("edit_file", path="calc.py", old="        return hi - 1", new="        return hi"),
        tc("run_command", command="pytest"),
    ])
    monkeypatch.setattr(harness, "chat", scripted)
    result = harness.run_task(fixture, "Fix calc.py", "fake", 6, 30, max_stalls=10)
    assert result["passed"] is True
    assert result["edits_applied"] == 1  # partial splice rejected, exact full line succeeded
    feedback = "\n".join(m["content"] for m in scripted.contexts[-1] if m["role"] == "user")
    assert "partial line" in feedback


def test_protocol_deviation_also_excluded_from_sft_even_if_read_executed(tmp_path):
    from data.scripts.build_training_data import build_datasets
    fixture = REPO_TASKS / "task_02_bugfix"
    scripted = Scripted([
        '{"name":"read_file","arguments":{"path":"calc.py"}}, {"name":"edit_file","arguments":{"path":"calc.py","old":"x","new":"y"}}',
        tc("edit_file", path="calc.py", old="return hi - 1", new="return hi"),
        tc("run_command", command="pytest"),
    ])
    orig = harness.chat
    harness.chat = scripted
    try:
        res = harness.run_task(fixture, "Fix", "fake", 5, 30, include_trace=True)
    finally:
        harness.chat = orig
    assert res["passed"] and res["protocol_warnings"] == 1
    trace = res.pop("trace")
    rec = {"task": "task_02_bugfix", "passed": True, "pytest_verified": True,
           "stop_reason": res["stop_reason"], "messages": trace["messages"],
           "turn_details": trace["turn_details"]}
    p = tmp_path / "p.jsonl"
    p.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    stats = build_datasets([p], tmp_path / "s.jsonl", tmp_path / "d.jsonl", tmp_path / "st.json")
    assert stats["sft_kept_rows"] == 0
    assert stats["sft_drop_reasons"] == {"contains_rejected_or_protocol_deviations": 1}


def test_exported_sft_and_dpo_strictly_alternate_roles(tmp_path):
    from data.scripts.build_training_data import build_datasets
    fixture = REPO_TASKS / "task_02_bugfix"
    scripted = Scripted([
        tc("edit_file", path="calc.py", old="bad1", new="x"),  # rejected
        tc("edit_file", path="calc.py", old="bad2", new="x"),  # rejected -> auto/stall user msg follows
        tc("read_file", path="calc.py"),
        tc("edit_file", path="calc.py", old="return hi - 1", new="return hi"),
        tc("run_command", command="pytest"),
    ])
    orig = harness.chat
    harness.chat = scripted
    try:
        dirty = harness.run_task(fixture, "Fix", "fake", 8, 30, include_trace=True)
    finally:
        harness.chat = orig
    clean_script = Scripted([
        tc("read_file", path="calc.py"),
        tc("edit_file", path="calc.py", old="return hi - 1", new="return hi"),
        tc("run_command", command="pytest"),
    ])
    harness.chat = clean_script
    try:
        clean = harness.run_task(fixture, "Fix", "fake", 8, 30, include_trace=True)
    finally:
        harness.chat = orig

    rows = []
    for r in (clean, dirty):
        tr = r.pop("trace")
        rows.append({"task": "task_02_bugfix", "passed": r["passed"], "pytest_verified": tr["pytest_verified"],
                     "stop_reason": r["stop_reason"], "messages": tr["messages"], "turn_details": tr["turn_details"]})
    p = tmp_path / "mix.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    build_datasets([p], tmp_path / "sft.jsonl", tmp_path / "dpo.jsonl", tmp_path / "st.json")
    for line in (tmp_path / "sft.jsonl").read_text(encoding="utf-8").splitlines():
        msgs = json.loads(line)["messages"]
        assert msgs[0]["role"] == "system"
        rest = [m["role"] for m in msgs[1:]]
        assert all(role == ("user" if i % 2 == 0 else "assistant") for i, role in enumerate(rest))
    for line in (tmp_path / "dpo.jsonl").read_text(encoding="utf-8").splitlines():
        pair = json.loads(line)
        rest = [m["role"] for m in (pair["prompt"] + pair["chosen"])[1:]]
        assert all(role == ("user" if i % 2 == 0 else "assistant") for i, role in enumerate(rest))
        rest_r = [m["role"] for m in (pair["prompt"] + pair["rejected"])[1:]]
        assert all(role == ("user" if i % 2 == 0 else "assistant") for i, role in enumerate(rest_r))


def test_summary_distinguishes_recovered_pass_from_clean_protocol_pass():
    results = [
        {"passed": True, "total_calls": 4, "invalid_calls": 0, "protocol_warnings": 1,
         "clean_protocol": False, "turns": 4, "tok_per_sec": 100.0},
        {"passed": True, "total_calls": 3, "invalid_calls": 0, "protocol_warnings": 0,
         "clean_protocol": True, "turns": 3, "tok_per_sec": 100.0},
    ]
    s = harness._summarize(results)
    assert s["pass_rate"] == 1.0
    assert s["clean_pass_rate"] == 0.5
    assert s["protocol_compliance_rate"] == 1 - (1 / 7)
