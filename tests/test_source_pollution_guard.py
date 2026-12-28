from harness import run_offline_eval as harness


def test_rejects_added_assert_in_source():
    orig = "def add(a, b):\n    return a + b\n"
    updated = "def add(a, b):\n    return a + b\n\nassert add(1, 2) == 3\n"
    err = harness._source_pollution_error("calc.py", orig, updated)
    assert err.startswith("ERROR:")
    assert "assert" in err


def test_rejects_unrequested_top_level_def():
    orig = "def norm(s):\n    return s.strip()\n"
    updated = "def norm(s):\n    return s.strip()\n\ndef helper(x):\n    return x\n"
    err = harness._source_pollution_error("headers.py", orig, updated)
    assert err.startswith("ERROR:")
    assert "helper" in err


def test_allows_assert_in_test_file():
    orig = "def test_x():\n    pass\n"
    updated = "def test_x():\n    assert True\n"
    assert harness._source_pollution_error("test_calc.py", orig, updated) == ""


def test_allows_nested_test_dir_assert():
    orig = "def test_x():\n    pass\n"
    updated = "def test_x():\n    assert True\n"
    assert harness._source_pollution_error("tests/sub/test_calc.py", orig, updated) == ""


def test_ignores_syntax_error_for_compile_guard():
    orig = "def f(x):\n    return x\n"
    updated = "def f(x:\n    return x\n"
    assert harness._source_pollution_error("f.py", orig, updated) == ""


def test_preserves_existing_assertions_if_unchanged():
    orig = "def check(x):\n    assert x > 0\n    return x\n"
    updated = "def check(x):\n    assert x > 0\n    return x + 1\n"
    assert harness._source_pollution_error("guard.py", orig, updated) == ""
