import json
import sys
from pathlib import Path

import pytest

from data.scripts.build_training_data import build_datasets, load_trace_records
from data.scripts.generate_curated_traces import generate_curated_records
from data.scripts.validate_traces import validate_record
from harness import run_offline_eval as harness


def test_curated_rollouts_and_sft_dpo_build(tmp_path):
    records = generate_curated_records()
    assert len(records) == 12  # 4 tasks * (1 passing + 2 rejected)
    positives = [r for r in records if r["passed"]]
    assert len(positives) == 4
    assert all(r["pytest_verified"] and r["stop_reason"] == "pytest_passed" for r in positives)

    raw_path = tmp_path / "curated.jsonl"
    raw_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    sft_path, dpo_path, stats_path = tmp_path / "sft.jsonl", tmp_path / "dpo.jsonl", tmp_path / "stats.json"
    stats = build_datasets([raw_path], sft_path, dpo_path, stats_path)

    assert stats["sft_kept_rows"] == 4
    assert stats["sft_dropped_rows"] == 8
    sft = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines()]
    for row in sft:
        ok, reason = validate_record(row, strict_verified=True)
        assert ok, reason
        assert row["messages"][-1]["role"] == "assistant"

    task04_sft = next(r for r in sft if r["metadata"]["task_id"] == "task_04_edge_cases")
    serialized = json.dumps(task04_sft["messages"])
    assert "def normalize_score(score, min_val=0, max_val=100):" in serialized
    assert "return 0" in serialized and "return min_val" in serialized

    dpo = [json.loads(line) for line in dpo_path.read_text(encoding="utf-8").splitlines()]
    assert stats["dpo_pair_rows"] == len(dpo) >= 8
    for pair in dpo:
        assert pair["prompt"][0]["role"] == "system"
        assert pair["chosen"][0]["role"] == "assistant"
        assert pair["rejected"][0]["role"] == "assistant"
        assert pair["chosen"][-1]["role"] == "assistant"
        assert pair["rejected"][-1]["role"] == "assistant"
        assert pair["metadata"]["pair_level"] == "sequence"
    task04_pairs = [p for p in dpo if p["metadata"]["task_id"] == "task_04_edge_cases"]
    assert len(task04_pairs) == 2  # 2 unique rejected sequences vs 1 clean chosen sequence


def test_builder_rejects_summary_only_jsonl(tmp_path):
    summary = tmp_path / "eval_runs.jsonl"
    summary.write_text('{"model":"x","task":"task_02_bugfix","passed":true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="--trace-jsonl"):
        load_trace_records([summary])


def test_cli_trace_jsonl_captures_immutable_turn_contexts(monkeypatch, tmp_path):
    out = tmp_path / "traces.jsonl"
    responses = [
        json.dumps({"name": "read_file", "arguments": {"path": "calc.py"}}),
        json.dumps({"name": "edit_file", "arguments": {"path": "calc.py", "old": "return hi - 1", "new": "return hi"}}),
        json.dumps({"name": "run_command", "arguments": {"command": "pytest"}}),
    ]
    queue = list(responses)

    def fake_chat(messages, model, timeout=120, **kwargs):
        return queue.pop(0), 10, 10_000_000

    monkeypatch.setattr(harness, "chat", fake_chat)
    monkeypatch.setattr(sys, "argv", [
        "run_offline_eval.py", "--tasks", "task_02_bugfix", "--no-csv", "--trace-jsonl", str(out),
    ])
    harness.main()

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    trace = rows[0]
    assert trace["passed"] and trace["pytest_verified"]
    assert [len(t["context"]) for t in trace["turn_details"]] == [2, 4, 6]
    assert trace["messages"][-1]["role"] == "user"
    assert "1 passed" in trace["messages"][-1]["content"]

    sft_out, dpo_out, stats_out = tmp_path / "sft.jsonl", tmp_path / "dpo.jsonl", tmp_path / "stats.json"
    stats = build_datasets([out], sft_out, dpo_out, stats_out)
    assert stats["sft_kept_rows"] == 1
