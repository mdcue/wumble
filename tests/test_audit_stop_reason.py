from harness import run_offline_eval as harness

def test_audit_budget_exhausted_stop_reason_contract(tmp_path, monkeypatch):
    task_dir = tmp_path / "task_demo"
    task_dir.mkdir()
    (task_dir / "mod.py").write_text("def f(x):\n    return x\n", encoding="utf-8")
    (task_dir / "test_mod.py").write_text("from mod import f\n\ndef test_f():\n    assert f(1) == 1\n", encoding="utf-8")
    calls = {"n": 0}
    def fake_chat(*args, **kwargs):
        calls["n"] += 1
        return ("{\"name\":\"run_command\",\"arguments\":{\"command\":\"pytest\"}}", 10, 1000000)
    monkeypatch.setattr(harness, "chat", fake_chat)
    res = harness.run_task(task_dir, "Fix mod.py if needed.", "dummy", 2, 30, agent_v2=True, agent_v2_audit_turns=1)
    assert res["stop_reason"] in {"audit_budget_exhausted", "final_verify_passed", "finish_passed"}
