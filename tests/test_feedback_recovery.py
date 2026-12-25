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
        assert self.items, "Script exhausted unexpectedly"
        return self.items.pop(0), 0, 0


def test_qwen_wrong_formula_noop_loop_recovers_with_full_feedback(monkeypatch):
    fixture = REPO_TASKS / "task_04_edge_cases"
    body_old = (
        "    if score is None:\n        return None\n"
        "    if score < min_val:\n        return max_val\n"
        "    if score > max_val:\n        return max_val\n    return score"
    )
    wrong_formula_body = (
        "    if score is None:\n        return 0\n"
        "    if score < min_val:\n        return min_val\n"
        "    if score > max_val:\n        return max_val\n"
        "    return (score - min_val) / (max_val - min_val)"
    )
    scripted = Scripted([
        tc("read_file", path="scoring.py"),
        # Partial/wrong normalization formula on last line.
        tc("edit_file", path="scoring.py", old=body_old, new=wrong_formula_body),
        tc("run_command", command="pytest"),  # fails on default in-range score
        # Model repeats exact block (no-op); enriched feedback supplies file + failing assertion.
        tc("edit_file", path="scoring.py", old=wrong_formula_body, new=wrong_formula_body),
        tc("read_file", path="scoring.py"),
        # Minimal single-line correction now that formula failure and content are visible.
        tc("edit_file", path="scoring.py",
           old="    return (score - min_val) / (max_val - min_val)",
           new="    return score"),
        tc("run_command", command="pytest"),
    ])
    monkeypatch.setattr(harness, "chat", scripted)

    result = harness.run_task(fixture, "Fix normalize_score()", "fake", 8, 30)

    assert result["passed"] is True
    assert result["turns"] == 7
    # Context before turn 5 contains the no-op error from turn 4.
    before_turn5 = "\n".join(m["content"] for m in scripted.contexts[4] if m["role"] == "user")[-6000:]
    assert "old and new are identical" in before_turn5
    assert "Last pytest failure to resolve:" in before_turn5
    assert "def normalize_score(score, min_val=0, max_val=100):" in before_turn5
    assert "return (score - min_val) / (max_val - min_val)" in before_turn5
    assert "normalize_score(50)" in before_turn5


def test_miss_and_duplicate_feedback_include_verbatim_current_content(monkeypatch):
    fixture = REPO_TASKS / "task_04_edge_cases"
    good_block = (
        "    if score is None:\n        return 0\n"
        "    if score < min_val:\n        return min_val\n"
        "    if score > max_val:\n        return max_val\n    return score"
    )
    old_block = (
        "    if score is None:\n        return None\n"
        "    if score < min_val:\n        return max_val\n"
        "    if score > max_val:\n        return max_val\n    return score"
    )
    hallucinated_old = "def normalize_score(score):\n    return score / max_val"
    scripted = Scripted([
        tc("read_file", path="scoring.py"),
        tc("edit_file", path="scoring.py", old=hallucinated_old, new=good_block),  # miss
        tc("edit_file", path="scoring.py", old=old_block, new=good_block),  # succeeds
        tc("edit_file", path="scoring.py", old=old_block, new=good_block),  # duplicate
        tc("run_command", command="pytest"),
    ])
    monkeypatch.setattr(harness, "chat", scripted)
    result = harness.run_task(fixture, "Fix normalize_score()", "fake", 8, 30, max_stalls=10)

    assert result["passed"] is True
    # Context before turn 3 holds turn 2's miss feedback.
    ctx3 = "\n".join(m["content"] for m in scripted.contexts[2] if m["role"] == "user")
    assert "Copy a contiguous block verbatim from Current content" in ctx3
    for line in old_block.splitlines():
        assert line in ctx3
    assert "def normalize_score(score, min_val=0, max_val=100):" in ctx3


def test_bounded_file_context_keeps_small_files_verbatim():
    small = "def f(x):\n    return x\n"
    assert harness._bounded_file_context(small) == small
    big = "\n".join(f"    value_{i} = {i}" for i in range(1000))
    bounded = harness._bounded_file_context(big, focus="value_500")
    assert len(bounded) < 6200
    assert "value_500" in bounded
