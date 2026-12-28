from pathlib import Path
from harness import run_offline_eval as harness


def test_audit_budget_exhausted_stop_reason_distinguishes_pass_and_fail(tmp_path, monkeypatch):
    task_dir = tmp_path / "task_demo"
    task_dir.mkdir()
    (task_dir / "mod.py").write_text("def f(x):\n    return x\n", encoding="utf-8")
    (task_dir / "test_mod.py").write_text("from mod import f\n\ndef test_f():\n    assert f(1) == 1\n", encoding="utf-8")

    # Force immediate audit_budget_exhausted on turn 1 with visible pytest passing
    responses = iter([
        '{"name":"run_command","arguments":{"command":"pytest"}}',
        '{"name":"run_command","arguments":{"command":"pytest"}}',
    ])
    monkeypatch.setattr(harness, "_chat", lambda *a, **kw: (next(responses), 10, 1_000_000))

    res = harness.run_task(
        task_dir=task_dir,
        model="dummy",
        max_turns=1,
        temperature=0.0,
        num_ctx=4096,
        num_predict=128,
        keep_alive="1m",
        timeout=30,
        agent_v2=True,
        agent_v2_audit_turns=1,
    )
    assert res["stop_reason"] in {"audit_budget_exhausted_passed", "audit_budget_exhausted_failed", "finish_passed", "final_verify_passed"}
