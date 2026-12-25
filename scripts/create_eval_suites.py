"""Create verified train/holdout suites with out-of-workspace hidden tests.

Layout created (all outside individual task workspaces except source/test files;
references live in harness/eval_references/<suite>.json, never in task roots):
  harness/eval_tasks_train/<task_id>/{source.py,test_source.py}
  harness/eval_tasks_train/tasks.json
  harness/eval_tasks_holdout/<task_id>/{source.py,test_source.py}
  harness/eval_tasks_holdout/tasks.json
  harness/eval_hidden/train/<task_id>/test_hidden_checks.py
  harness/eval_hidden/holdout/<task_id>/test_hidden_checks.py

Every task is verified in temporary copies:
  1. Baseline visible pytest must FAIL.
  2. Reference edits + visible pytest must PASS.
  3. Reference edits + visible + hidden pytest must PASS.
Only TRAIN reference rollouts are exported to data/curated_train_suite_traces.jsonl.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from harness import run_offline_eval as harness


def make_spec(tid, type_, prompt, sources, tests, hidden, edits):
    return {
        "id": tid, "type": type_, "prompt": prompt,
        "sources": sources, "tests": tests, "hidden": hidden, "edits": edits,
    }


SPECS = [
    make_spec(
        "task_train_01_parse_int_list", "bugfix",
        "Fix parse_int_list() in parser.py so it splits on commas, strips whitespace, and ignores items empty after stripping.",
        {"parser.py": "def parse_int_list(text):\n    return [int(part) for part in text.split(\",\") if part != \"\"]\n"},
        {"test_parser.py": (
            "from parser import parse_int_list\n\ndef test_parse():\n"
            "    assert parse_int_list('1, 2, 3') == [1, 2, 3]\n"
            "    assert parse_int_list(' 10, -2 , 0 ') == [10, -2, 0]\n"
            "    assert parse_int_list('') == []\n"
            "    assert parse_int_list(' , 5 ,  ') == [5]\n"
        )},
        "from parser import parse_int_list\n\ndef test_hidden():\n    assert parse_int_list(' -10 ,\\t 0 ,  42 ') == [-10, 0, 42]\n    assert parse_int_list('  ,  ') == []\n    assert parse_int_list('7') == [7]\n",
        [("parser.py", 'return [int(part) for part in text.split(",") if part != ""]',
          'return [int(part.strip()) for part in text.split(",") if part.strip()]')],
    ),
    make_spec(
        "task_train_02_running_total", "bugfix",
        "Fix running_total() in totals.py to return cumulative sums in input order.",
        {"totals.py": "def running_total(values):\n    total = 0\n    out = []\n    for v in values:\n        out.append(total)\n        total += v\n    return out\n"},
        {"test_totals.py": (
            "from totals import running_total\n\ndef test_total():\n"
            "    assert running_total([1, 2, 3]) == [1, 3, 6]\n"
            "    assert running_total([]) == []\n"
            "    assert running_total([5]) == [5]\n"
        )},
        "from totals import running_total\n\ndef test_hidden():\n    assert running_total([-2, 2, -5, 10]) == [-2, 0, -5, 5]\n    assert running_total([1, 1, 1, 1]) == [1, 2, 3, 4]\n",
        [("totals.py", "    for v in values:\n        out.append(total)\n        total += v",
          "    for v in values:\n        total += v\n        out.append(total)")],
    ),
    make_spec(
        "task_train_03_unique_order", "bugfix",
        "Fix unique_in_order() in dedupe.py to remove duplicates while keeping first-seen order (items are hashable).",
        {"dedupe.py": "def unique_in_order(items):\n    return list(set(items))\n"},
        {"test_dedupe.py": (
            "from dedupe import unique_in_order\n\ndef test_unique():\n"
            "    assert unique_in_order(['b', 'a', 'b', 'c', 'a']) == ['b', 'a', 'c']\n"
            "    assert unique_in_order([]) == []\n"
            "    assert unique_in_order([3, 1, 3, 2]) == [3, 1, 2]\n"
        )},
        "from dedupe import unique_in_order\n\ndef test_hidden():\n    assert unique_in_order(['x', 'X', 'x']) == ['x', 'X']\n    assert unique_in_order([-1, -2, -1, -3, -2]) == [-1, -2, -3]\n    assert unique_in_order(['z', 'z', 'z']) == ['z']\n",
        [("dedupe.py", "    return list(set(items))",
          "    seen = set()\n    result = []\n    for item in items:\n        if item not in seen:\n            seen.add(item)\n            result.append(item)\n    return result")],
    ),
    make_spec(
        "task_train_04_count_vowels", "bugfix",
        "Fix count_vowels() in text_stats.py to count English vowels a, e, i, o, u case-insensitively (other characters do not count).",
        {"text_stats.py": "def count_vowels(text):\n    return sum(1 for ch in text if ch in 'aeiou')\n"},
        {"test_text_stats.py": (
            "from text_stats import count_vowels\n\ndef test_vowels():\n"
            "    assert count_vowels('AeIoU') == 5\n"
            "    assert count_vowels('sky!') == 0\n"
            "    assert count_vowels('') == 0\n"
            "    assert count_vowels('Education') == 5\n"
        )},
        "from text_stats import count_vowels\n\ndef test_hidden():\n    assert count_vowels('Rhythm') == 0\n    assert count_vowels('MIXED vowels 123!') == 4\n    assert count_vowels('éàü') == 0\n",
        [("text_stats.py", "if ch in 'aeiou'", "if ch.lower() in 'aeiou'")],
    ),
    make_spec(
        "task_train_05_first_word", "bugfix",
        "Fix first_word_upper() in format_words.py to return the first whitespace-separated word uppercased, or '' if there are no words.",
        {"format_words.py": "def first_word_upper(text):\n    return text.split(' ')[0].upper()\n"},
        {"test_format_words.py": (
            "from format_words import first_word_upper\n\ndef test_first():\n"
            "    assert first_word_upper('hello world') == 'HELLO'\n"
            "    assert first_word_upper('  hello   world') == 'HELLO'\n"
            "    assert first_word_upper('') == ''\n"
        )},
        "from format_words import first_word_upper\n\ndef test_hidden():\n    assert first_word_upper('   \\n\\t  ') == ''\n    assert first_word_upper('\\tHello\\nthere') == 'HELLO'\n    assert first_word_upper('one-word') == 'ONE-WORD'\n",
        [("format_words.py", "    return text.split(' ')[0].upper()",
          "    words = text.split()\n    return words[0].upper() if words else ''")],
    ),
    make_spec(
        "task_train_06_safe_divide", "bugfix",
        "Fix safe_divide() in math_ops.py to return default only when b == 0, otherwise return a / b.",
        {"math_ops.py": "def safe_divide(a, b, default=None):\n    if b < 1:\n        return default\n    return a / b\n"},
        {"test_math_ops.py": (
            "from math_ops import safe_divide\n\ndef test_div():\n"
            "    assert safe_divide(10, 2) == 5\n"
            "    assert safe_divide(5, 0, default=-1) == -1\n"
            "    assert safe_divide(5, 0) is None\n"
            "    assert safe_divide(-8, 2) == -4\n"
            "    assert safe_divide(10, -2) == -5\n"
        )},
        "from math_ops import safe_divide\n\ndef test_hidden():\n    assert safe_divide(10, -2) == -5\n    assert safe_divide(1, 0.5) == 2\n    assert safe_divide(0, 3) == 0\n",
        [("math_ops.py", "if b < 1:", "if b == 0:")],
    ),
    make_spec(
        "task_train_07_middle_item", "bugfix",
        "Fix middle_item() in sequences.py to return None for empty input, otherwise items[len(items)//2] (upper-middle for even lengths).",
        {"sequences.py": "def middle_item(items):\n    if not items:\n        return None\n    return items[len(items)//2 - 1]\n"},
        {"test_sequences.py": (
            "from sequences import middle_item\n\ndef test_mid():\n"
            "    assert middle_item([10]) == 10\n"
            "    assert middle_item([1, 2, 3]) == 2\n"
            "    assert middle_item([1, 2, 3, 4]) == 3\n"
        )},
        "from sequences import middle_item\n\ndef test_hidden():\n    assert middle_item([]) is None\n    assert middle_item([7, 8]) == 8\n    assert middle_item([-9, -4, 0, 3, 8]) == 0\n",
        [("sequences.py", "return items[len(items)//2 - 1]", "return items[len(items)//2]")],
    ),
    make_spec(
        "task_train_08_shipping_two_files", "multi_step",
        "Read pricing.py and shipping.py. Fix base_cost() to be 5.0 + 2.0 * weight and shipping_fee() to be base_cost(weight) + 1.5, then run pytest.",
        {
            "pricing.py": "def base_cost(weight):\n    return 5.0 - 2.0 * weight\n",
            "shipping.py": "from pricing import base_cost\n\ndef shipping_fee(weight):\n    return base_cost(weight)\n",
        },
        {"test_shipping.py": (
            "from pricing import base_cost\nfrom shipping import shipping_fee\n\ndef test_costs():\n"
            "    assert base_cost(10) == 25.0\n"
            "    assert shipping_fee(10) == 26.5\n"
            "    assert base_cost(0) == 5.0\n"
        )},
        "from pricing import base_cost\nfrom shipping import shipping_fee\n\ndef test_hidden():\n    assert shipping_fee(0) == 6.5\n    assert base_cost(2.5) == 10.0\n    assert shipping_fee(20) == 46.5\n",
        [
            ("pricing.py", "return 5.0 - 2.0 * weight", "return 5.0 + 2.0 * weight"),
            ("shipping.py", "return base_cost(weight)", "return base_cost(weight) + 1.5"),
        ],
    ),
    make_spec(
        "task_train_09_parse_pairs", "bugfix",
        "Fix parse_pairs() in kv.py to parse semicolon-separated key=value segments into a dict: strip keys and values, ignore blank segments, split on only the first '=', later duplicate keys win.",
        {"kv.py": (
            "def parse_pairs(text):\n    out = {}\n    for seg in text.split(';'):\n"
            "        if seg:\n            k, v = seg.split('=')\n            out[k] = v\n    return out\n"
        )},
        {"test_kv.py": (
            "from kv import parse_pairs\n\ndef test_pairs():\n"
            "    assert parse_pairs('a=1; b=2') == {'a': '1', 'b': '2'}\n"
            "    assert parse_pairs(' url = a=b ; ; x = 2 ') == {'url': 'a=b', 'x': '2'}\n"
            "    assert parse_pairs('') == {}\n"
        )},
        "from kv import parse_pairs\n\ndef test_hidden():\n    assert parse_pairs('k=1; k=2; ; z = a=b=c') == {'k': '2', 'z': 'a=b=c'}\n    assert parse_pairs(' ;  ; ') == {}\n",
        [("kv.py",
          "    for seg in text.split(';'):\n        if seg:\n            k, v = seg.split('=')\n            out[k] = v",
          "    for seg in text.split(';'):\n        if seg.strip():\n            k, sep, val = seg.partition('=')\n            if not sep:\n                continue\n            out[k.strip()] = val.strip()")],
    ),
    make_spec(
        "task_train_10_normalize_tags", "bugfix",
        "Fix normalize_tags() in tags.py to strip whitespace, drop empty tags, lowercase, and deduplicate while preserving first-seen order.",
        {"tags.py": "def normalize_tags(tags):\n    return sorted(set(t.lower() for t in tags if t))\n"},
        {"test_tags.py": (
            "from tags import normalize_tags\n\ndef test_tags():\n"
            "    assert normalize_tags([' Python ', 'python', 'AI', '']) == ['python', 'ai']\n"
            "    assert normalize_tags([]) == []\n"
            "    assert normalize_tags(['B', 'a']) == ['b', 'a']\n"
        )},
        "from tags import normalize_tags\n\ndef test_hidden():\n    assert normalize_tags(['  ', 'Go', ' go', 'GO ', 'Rust']) == ['go', 'rust']\n    assert normalize_tags(['X', 'Y', 'X']) == ['x', 'y']\n",
        [("tags.py", "    return sorted(set(t.lower() for t in tags if t))",
          "    seen = set()\n    result = []\n    for tag in tags:\n        cleaned = tag.strip().lower()\n        if cleaned and cleaned not in seen:\n            seen.add(cleaned)\n            result.append(cleaned)\n    return result")],
    ),
    make_spec(
        "task_train_11_balanced_parens", "bugfix",
        "Fix has_balanced_parens() in brackets.py to check round parentheses '(' and ')' are balanced and never go negative (ignore other characters).",
        {"brackets.py": "def has_balanced_parens(text):\n    return text.count('(') == text.count(')')\n"},
        {"test_brackets.py": (
            "from brackets import has_balanced_parens\n\ndef test_paren():\n"
            "    assert has_balanced_parens('(a(b)c)') is True\n"
            "    assert has_balanced_parens(')(') is False\n"
            "    assert has_balanced_parens('(()') is False\n"
        )},
        "from brackets import has_balanced_parens\n\ndef test_hidden():\n    assert has_balanced_parens('') is True\n    assert has_balanced_parens('())') is False\n    assert has_balanced_parens('(()())(x)') is True\n",
        [("brackets.py", "    return text.count('(') == text.count(')')",
          "    balance = 0\n    for ch in text:\n        if ch == '(':\n            balance += 1\n        elif ch == ')':\n            balance -= 1\n            if balance < 0:\n                return False\n    return balance == 0")],
    ),
    make_spec(
        "task_train_12_page_slice", "bugfix",
        "Fix page_slice() in pages.py: page is 1-based, slice [(page-1)*per_page : ...], and return [] when page < 1 or per_page <= 0.",
        {"pages.py": "def page_slice(items, page, per_page):\n    start = page * per_page\n    return items[start:start + per_page]\n"},
        {"test_pages.py": (
            "from pages import page_slice\n\ndef test_pages():\n"
            "    data = [0, 1, 2, 3, 4, 5, 6]\n"
            "    assert page_slice(data, 1, 3) == [0, 1, 2]\n"
            "    assert page_slice(data, 2, 3) == [3, 4, 5]\n"
            "    assert page_slice(data, 3, 3) == [6]\n"
        )},
        "from pages import page_slice\n\ndef test_hidden():\n    assert page_slice([1, 2], 0, 2) == []\n    assert page_slice([1, 2], 2, 0) == []\n    assert page_slice([1, 2], -1, 2) == []\n    assert page_slice([1, 2], 5, 2) == []\n",
        [("pages.py", "    start = page * per_page",
          "    if page < 1 or per_page <= 0:\n        return []\n    start = (page - 1) * per_page")],
    ),
    make_spec(
        "task_train_13_nonspace_count", "bugfix",
        "Fix nonspace_count() in hist.py to count characters for which ch.isspace() is False.",
        {"hist.py": "def nonspace_count(text):\n    return len(text)\n"},
        {"test_hist.py": (
            "from hist import nonspace_count\n\ndef test_count():\n"
            "    assert nonspace_count('a b c') == 3\n"
            "    assert nonspace_count(' \\n\\t') == 0\n"
            "    assert nonspace_count('') == 0\n"
        )},
        "from hist import nonspace_count\n\ndef test_hidden():\n    assert nonspace_count('A,1!\\tB\\n') == 5\n    assert nonspace_count('   x   ') == 1\n",
        [("hist.py", "return len(text)", "return sum(1 for ch in text if not ch.isspace())")],
    ),
    make_spec(
        "task_train_14_merge_config", "bugfix",
        "Fix merge_config() in config.py to return a new merged dict (overrides win) without mutating defaults or overrides.",
        {"config.py": "def merge_config(defaults, overrides):\n    defaults.update(overrides)\n    return defaults\n"},
        {"test_config.py": (
            "from config import merge_config\n\ndef test_merge():\n"
            "    defaults = {'a': 1, 'b': 2}\n"
            "    out = merge_config(defaults, {'b': 3, 'c': 4})\n"
            "    assert out == {'a': 1, 'b': 3, 'c': 4}\n"
            "    assert defaults == {'a': 1, 'b': 2}\n"
        )},
        "from config import merge_config\n\ndef test_hidden():\n    d = {'x': 1}\n    o = {'x': None}\n    out = merge_config(d, o)\n    assert out == {'x': None} and d == {'x': 1} and o == {'x': None}\n    assert merge_config({}, {}) == {}\n",
        [("config.py", "    defaults.update(overrides)\n    return defaults",
          "    result = dict(defaults)\n    result.update(overrides)\n    return result")],
    ),
    make_spec(
        "task_train_15_second_largest", "bugfix",
        "Fix second_largest() in num_order.py to return the second-largest distinct number, or None if fewer than 2 distinct values exist.",
        {"num_order.py": "def second_largest(values):\n    return sorted(values)[-2]\n"},
        {"test_num_order.py": (
            "from num_order import second_largest\n\ndef test_second():\n"
            "    assert second_largest([5, 1, 9, 9]) == 5\n"
            "    assert second_largest([2]) is None\n"
            "    assert second_largest([]) is None\n"
        )},
        "from num_order import second_largest\n\ndef test_hidden():\n    assert second_largest([-5, -2, -5]) == -5\n    assert second_largest([4, 4, 4]) is None\n    assert second_largest([1.5, 2.5]) == 1.5\n",
        [("num_order.py", "    return sorted(values)[-2]",
          "    unique = sorted(set(values))\n    return unique[-2] if len(unique) >= 2 else None")],
    ),
    make_spec(
        "task_train_16_tail_slice", "bugfix",
        "Fix tail_slice() in tails.py to return the last n items, returning [] whenever n <= 0.",
        {"tails.py": "def tail_slice(items, n):\n    return items[-n:]\n"},
        {"test_tails.py": (
            "from tails import tail_slice\n\ndef test_tail():\n"
            "    assert tail_slice([1, 2, 3], 2) == [2, 3]\n"
            "    assert tail_slice([1, 2], 5) == [1, 2]\n"
            "    assert tail_slice([1, 2], 0) == []\n"
        )},
        "from tails import tail_slice\n\ndef test_hidden():\n    assert tail_slice([1, 2], 0) == []\n    assert tail_slice([1, 2], -3) == []\n    assert tail_slice([], 3) == []\n    assert tail_slice([9], 1) == [9]\n",
        [("tails.py", "    return items[-n:]", "    if n <= 0:\n        return []\n    return items[-n:]")],
    ),
    # Holdout suite
    make_spec(
        "task_holdout_01_collapse_spaces", "bugfix",
        "Fix collapse_spaces() in space_clean.py to collapse runs of any whitespace into one space and strip leading/trailing whitespace.",
        {"space_clean.py": "def collapse_spaces(text):\n    return text.replace('  ', ' ')\n"},
        {"test_space_clean.py": (
            "from space_clean import collapse_spaces\n\ndef test_spaces():\n"
            "    assert collapse_spaces('  a   b  ') == 'a b'\n"
            "    assert collapse_spaces('a\\t\\n b') == 'a b'\n"
            "    assert collapse_spaces('   ') == ''\n"
        )},
        "from space_clean import collapse_spaces\n\ndef test_hidden():\n    assert collapse_spaces('\\n\\tx\\r\\ny\\t') == 'x y'\n    assert collapse_spaces('single') == 'single'\n    assert collapse_spaces('') == ''\n",
        [("space_clean.py", "return text.replace('  ', ' ')", "return ' '.join(text.split())")],
    ),
    make_spec(
        "task_holdout_02_even_squares", "bugfix",
        "Fix even_squares() in even_math.py to return the squares of even integers (including 0 and negative even integers) in original order.",
        {"even_math.py": "def even_squares(nums):\n    return [x * x for x in nums if x % 2 == 1]\n"},
        {"test_even_math.py": (
            "from even_math import even_squares\n\ndef test_even():\n"
            "    assert even_squares([1, 2, 3, 4]) == [4, 16]\n"
            "    assert even_squares([0, -2, 5]) == [0, 4]\n"
            "    assert even_squares([]) == []\n"
        )},
        "from even_math import even_squares\n\ndef test_hidden():\n    assert even_squares([-6, -1, 2, 7, 8]) == [36, 4, 64]\n    assert even_squares([1, 3, 5]) == []\n",
        [("even_math.py", "if x % 2 == 1", "if x % 2 == 0")],
    ),
    make_spec(
        "task_holdout_03_count_word", "bugfix",
        "Fix count_word() in word_count.py to count exact whole words matching target case-insensitively (substrings do not count).",
        {"word_count.py": "def count_word(words, target):\n    return sum(1 for w in words if w == target)\n"},
        {"test_word_count.py": (
            "from word_count import count_word\n\ndef test_count():\n"
            "    assert count_word(['Cat', 'cat', 'category'], 'cat') == 2\n"
            "    assert count_word(['dog'], 'cat') == 0\n"
        )},
        "from word_count import count_word\n\ndef test_hidden():\n    assert count_word(['A', 'a', 'AA'], '') == 0\n    assert count_word([], 'x') == 0\n    assert count_word(['Bird', 'bird', 'BIRDIE'], 'BIRD') == 2\n",
        [("word_count.py", "w == target", "w.lower() == target.lower()")],
    ),
    make_spec(
        "task_holdout_04_chunking", "bugfix",
        "Fix chunks() in chunking.py to split items into consecutive slices of length size (last chunk may be shorter), returning [] when size <= 0.",
        {"chunking.py": "def chunks(items, size):\n    return [items[i:i + size] for i in range(0, len(items), size + 1)]\n"},
        {"test_chunking.py": (
            "from chunking import chunks\n\ndef test_chunks():\n"
            "    assert chunks([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]\n"
            "    assert chunks([1, 2, 3, 4], 2) == [[1, 2], [3, 4]]\n"
        )},
        "from chunking import chunks\n\ndef test_hidden():\n    assert chunks([1, 2], 0) == []\n    assert chunks([1, 2], -1) == []\n    assert chunks([], 3) == []\n    assert chunks([5], 1) == [[5]]\n",
        [("chunking.py", "return [items[i:i + size] for i in range(0, len(items), size + 1)]",
          "if size <= 0:\n        return []\n    return [items[i:i + size] for i in range(0, len(items), size)]")],
    ),
    make_spec(
        "task_holdout_05_discount_price", "bugfix",
        "Fix final_price() in discount.py to treat percent_off as a percentage clamped to [0, 100] and return price * (100 - pct) / 100.",
        {"discount.py": "def final_price(price, percent_off):\n    return price - percent_off\n"},
        {"test_discount.py": (
            "from discount import final_price\n\ndef test_discount():\n"
            "    assert final_price(80, 25) == 60\n"
            "    assert final_price(80, 50) == 40\n"
            "    assert final_price(80, 0) == 80\n"
        )},
        "from discount import final_price\n\ndef test_hidden():\n    assert final_price(80, 100) == 0\n    assert final_price(80, 150) == 0\n    assert final_price(80, -10) == 80\n    assert final_price(0, 25) == 0\n",
        [("discount.py", "    return price - percent_off",
          "    pct = max(0, min(100, percent_off))\n    return price * (100 - pct) / 100")],
    ),
    make_spec(
        "task_holdout_06_pair_indices", "bugfix",
        "Fix find_pair_indices() in pairs.py to return the first pair (i, j) with i < j and numbers[i] + numbers[j] == target (smallest i, then smallest j), or None.",
        {"pairs.py": (
            "def find_pair_indices(numbers, target):\n"
            "    for i in range(len(numbers)):\n"
            "        for j in range(len(numbers)):\n"
            "            if numbers[i] + numbers[j] == target:\n"
            "                return (i, j)\n    return None\n"
        )},
        {"test_pairs.py": (
            "from pairs import find_pair_indices\n\ndef test_pairs():\n"
            "    assert find_pair_indices([1, 4, 3, 2], 5) == (0, 1)\n"
            "    assert find_pair_indices([3, 1, 4], 6) is None\n"
            "    assert find_pair_indices([2, 7, 11], 4) is None\n"
            "    assert find_pair_indices([], 1) is None\n"
        )},
        "from pairs import find_pair_indices\n\ndef test_hidden():\n    assert find_pair_indices([2, 2, 2], 4) == (0, 1)\n    assert find_pair_indices([-3, 1, 5], 2) == (0, 2)\n    assert find_pair_indices([1, 2], 10) is None\n",
        [("pairs.py", "        for j in range(len(numbers)):", "        for j in range(i + 1, len(numbers)):")],
    ),
    make_spec(
        "task_holdout_07_headers_two_files", "multi_step",
        "Read header.py and rows.py. Make clean_header(name) return name.strip().lower().replace(' ', '_') and normalize_rows(headers, rows) return a list of dicts mapping cleaned headers to each row's values using zip.",
        {
            "header.py": "def clean_header(name):\n    return name.strip().upper()\n",
            "rows.py": (
                "from header import clean_header\n\ndef normalize_rows(headers, rows):\n"
                "    return [dict(zip(headers, r)) for r in rows]\n"
            ),
        },
        {"test_rows.py": (
            "from header import clean_header\nfrom rows import normalize_rows\n\ndef test_rows():\n"
            "    assert clean_header(' Full Name ') == 'full_name'\n"
            "    assert normalize_rows(['Age', 'Full Name'], [[30, 'Leo']]) == [{'age': 30, 'full_name': 'Leo'}]\n"
        )},
        "from header import clean_header\nfrom rows import normalize_rows\n\ndef test_hidden():\n    assert clean_header('  My  Col ') == 'my__col'\n    assert normalize_rows([' A ', 'B'], [[1, 2], [3, 4]]) == [{'a': 1, 'b': 2}, {'a': 3, 'b': 4}]\n    assert normalize_rows(['a'], []) == []\n",
        [
            ("header.py", "return name.strip().upper()", "return name.strip().lower().replace(' ', '_')"),
            ("rows.py", "return [dict(zip(headers, r)) for r in rows]",
             "cleaned = [clean_header(h) for h in headers]\n    return [dict(zip(cleaned, r)) for r in rows]"),
        ],
    ),
    make_spec(
        "task_holdout_08_moving_average", "bugfix",
        "Fix moving_average() in windows.py to return averages of each consecutive window of size window (floats), returning [] if window <= 0 or window > len(values).",
        {"windows.py": (
            "def moving_average(values, window):\n"
            "    return [sum(values[i:i + window]) / window for i in range(len(values) - window)]\n"
        )},
        {"test_windows.py": (
            "from windows import moving_average\n\ndef test_windows():\n"
            "    assert moving_average([2, 4, 6], 2) == [3.0, 5.0]\n"
            "    assert moving_average([2, 4, 6], 1) == [2.0, 4.0, 6.0]\n"
        )},
        "from windows import moving_average\n\ndef test_hidden():\n    assert moving_average([1, 2, 3], 3) == [2.0]\n    assert moving_average([1, 2], 5) == []\n    assert moving_average([1, 2], 0) == []\n    assert moving_average([-2, 2], -1) == []\n",
        [("windows.py", "    return [sum(values[i:i + window]) / window for i in range(len(values) - window)]",
          "    if window <= 0 or window > len(values):\n        return []\n    return [sum(values[i:i + window]) / window for i in range(len(values) - window + 1)]")],
    ),
]


def _pytest_env():
    return {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}


def _run_pytest(work_dir: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=work_dir, env=_pytest_env(), capture_output=True, text=True, timeout=30,
    )


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(content.rstrip("\n") + "\n")


def _apply_reference(work_dir: Path, edits: list) -> None:
    for rel, old, new in edits:
        p = work_dir / rel
        text = p.read_text(encoding="utf-8")
        if old not in text:
            raise RuntimeError(f"Reference old snippet not found in {p}: {old!r}")
        p.write_text(text.replace(old, new, 1), encoding="utf-8", newline="\n")


def verify_and_write_suite(specs: list, suite_name: str, tasks_root: Path, hidden_root: Path) -> list[dict]:
    manifest = []
    references = {}
    for spec in specs:
        task_dir = tasks_root / spec["id"]
        if task_dir.exists():
            shutil.rmtree(task_dir)
        task_dir.mkdir(parents=True)
        for rel, content in {**spec["sources"], **spec["tests"]}.items():
            _write_text(task_dir / rel, content)
        hidden_dir = hidden_root / suite_name / spec["id"]
        _write_text(hidden_dir / "test_hidden_checks.py", spec["hidden"])
        manifest.append({"id": spec["id"], "type": spec["type"], "prompt": spec["prompt"]})
        references[spec["id"]] = spec["edits"]

        with tempfile.TemporaryDirectory(prefix="suite_verify_") as tmp:
            # 1. Untouched baseline must fail visible pytest.
            base = Path(tmp) / "baseline"
            shutil.copytree(task_dir, base)
            base_proc = _run_pytest(base)
            if base_proc.returncode == 0:
                raise RuntimeError(f"{spec['id']}: baseline unexpectedly passed visible pytest")

            # 2. Reference edit passes visible pytest.
            fixed_vis = Path(tmp) / "fixed_visible"
            shutil.copytree(task_dir, fixed_vis)
            _apply_reference(fixed_vis, spec["edits"])
            vis_proc = _run_pytest(fixed_vis)
            if vis_proc.returncode != 0:
                raise RuntimeError(f"{spec['id']} reference failed visible pytest:\n{vis_proc.stdout}\n{vis_proc.stderr}")

            # 3. Reference edit passes visible + hidden pytest together.
            shutil.copy2(hidden_dir / "test_hidden_checks.py", fixed_vis / "test_hidden_checks.py")
            both_proc = _run_pytest(fixed_vis)
            if both_proc.returncode != 0:
                raise RuntimeError(f"{spec['id']} reference failed hidden pytest:\n{both_proc.stdout}\n{both_proc.stderr}")

        print(f"VERIFIED {spec['id']}: baseline fails; reference passes visible+hidden")

    _write_text(tasks_root / "tasks.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    refs_dir = tasks_root.parent / "eval_references"
    _write_text(refs_dir / f"{suite_name}.json", json.dumps(references, indent=2, ensure_ascii=False) + "\n")
    return manifest


def generate_train_reference_traces(manifest: list[dict], tasks_root: Path, hidden_root: Path, references: dict) -> list[dict]:
    records = []
    before_hashes = {
        p: hashlib.sha256(p.read_bytes()).hexdigest()
        for spec_dir in tasks_root.iterdir() if spec_dir.is_dir() for p in spec_dir.rglob("*.py")
    }

    for item in manifest:
        tid = item["id"]
        task_dir = tasks_root / tid
        hidden_dir = hidden_root / "train" / tid
        edits = references[tid]
        read_paths = list(dict.fromkeys(path for path, _, _ in edits))
        responses = (
            [json.dumps({"name": "read_file", "arguments": {"path": p}}) for p in read_paths]
            + [json.dumps({"name": "edit_file", "arguments": {"path": p, "old": old, "new": new}}) for p, old, new in edits]
            + [json.dumps({"name": "run_command", "arguments": {"command": "pytest"}})]
        )
        queue = list(responses)
        orig_chat = harness.chat

        def fake_chat(messages, model, timeout=120, **kwargs):
            if not queue:
                raise AssertionError(f"Reference script exhausted for {tid}")
            return queue.pop(0), 0, 0

        harness.chat = fake_chat
        try:
            result = harness.run_task(
                task_dir, item["prompt"], "curated-suite-reference", 10, 30,
                include_trace=True, hidden_tests_dir=hidden_dir,
            )
        finally:
            harness.chat = orig_chat

        trace = result.pop("trace")
        assert result["passed"] and result["hidden_verified"] is True, f"{tid} did not pass hidden verification in harness"
        assert not any(t["rejected"] for t in trace["turn_details"]), f"{tid} reference trace had rejected turns"
        records.append({
            "task": tid, "model": "curated-suite-reference", "seed": None,
            "prompt": item["prompt"], "passed": result["passed"],
            "visible_passed": result["visible_passed"], "hidden_verified": True,
            "pytest_verified": trace["pytest_verified"], "stop_reason": result["stop_reason"],
            "messages": trace["messages"], "turn_details": trace["turn_details"],
            "source": "curated_suite_reference",
        })

    after_hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in before_hashes}
    assert before_hashes == after_hashes, "Task fixture files changed during reference rollouts"
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-reference-traces", action="store_true")
    args = parser.parse_args()

    train_specs = [s for s in SPECS if s["id"].startswith("task_train_")]
    hold_specs = [s for s in SPECS if s["id"].startswith("task_holdout_")]
    assert len(train_specs) == 16 and len(hold_specs) == 8
    ids = [s["id"] for s in SPECS]
    assert len(ids) == len(set(ids)), "Duplicate task IDs"
    import sys as _sys
    collisions = sorted({Path(name).stem for s in SPECS for name in s["sources"] if Path(name).stem in _sys.stdlib_module_names})
    assert not collisions, f"Task source names shadow Python stdlib modules: {collisions}"

    train_root = REPO_ROOT / "harness" / "eval_tasks_train"
    hold_root = REPO_ROOT / "harness" / "eval_tasks_holdout"
    hidden_root = REPO_ROOT / "harness" / "eval_hidden"

    train_manifest = verify_and_write_suite(train_specs, "train", train_root, hidden_root)
    verify_and_write_suite(hold_specs, "holdout", hold_root, hidden_root)

    if not args.skip_reference_traces:
        train_refs = {s["id"]: s["edits"] for s in train_specs}
        records = generate_train_reference_traces(train_manifest, train_root, hidden_root, train_refs)
        out = REPO_ROOT / "data" / "curated_train_suite_traces.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="\n") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Wrote {len(records)} hidden-verified clean TRAIN reference traces to {out}")
    print("Suite generation and verification complete. Holdout task traces were NOT added to training data.")


if __name__ == "__main__":
    main()
