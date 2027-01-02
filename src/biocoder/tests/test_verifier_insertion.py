"""Regression tests for generic Python context insertion, without dataset execution."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch


RUNNER_PATH = (
    Path(__file__).resolve().parents[1]
    / "src/biocoder/task-template/tests/test_runner.py"
)
PLACEHOLDER = "<<insert solution here>>"


def load_runner():
    spec = importlib.util.spec_from_file_location("synthetic_biocoder_runner", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestVerifierInsertion(unittest.TestCase):
    def setUp(self):
        self.runner = load_runner()

    def test_top_level_insertion_unchanged(self):
        context = "prefix = 1\n" + PLACEHOLDER + "\n"
        code = "def add(x):\n    return x + prefix"
        assembled = self.runner.insert_solution(context, PLACEHOLDER, code)
        self.assertEqual(assembled, "prefix = 1\n" + code + "\n")
        compile(assembled, "<synthetic>", "exec")

    def test_top_level_marker_at_start(self):
        code = "def add(x):\n    return x + 1"
        assembled = self.runner.insert_solution(PLACEHOLDER, PLACEHOLDER, code)
        self.assertEqual(assembled, code)
        compile(assembled, "<synthetic>", "exec")

    def test_class_multiline_follows_upstream(self):
        context = "class Example:\n    " + PLACEHOLDER + "\n    marker = 1\n"
        code = "def add(self, x):\n    if x:\n        return x + 1\n    return 0"
        expected = (
            "class Example:\n"
            "    def add(self, x):\n"
            "        if x:\n"
            "            return x + 1\n"
            "        return 0\n\n"
            "    marker = 1\n"
        )
        assembled = self.runner.insert_solution(context, PLACEHOLDER, code)
        self.assertEqual(assembled, expected)
        compile(assembled, "<synthetic>", "exec")

    def test_class_single_line_unchanged(self):
        context = "class Example:\n    " + PLACEHOLDER + "\n"
        assembled = self.runner.insert_solution(context, PLACEHOLDER, "value = 3")
        self.assertEqual(assembled, "class Example:\n    value = 3\n")
        compile(assembled, "<synthetic>", "exec")

    def test_class_blank_and_trailing_lines_follow_upstream(self):
        context = "class Example:\n    " + PLACEHOLDER + "\n"
        code = "def add(self, x):\n\n    return x + 1\n"
        assembled = self.runner.insert_solution(context, PLACEHOLDER, code)
        self.assertEqual(
            assembled,
            "class Example:\n    def add(self, x):\n    \n"
            "        return x + 1\n    \n\n",
        )
        compile(assembled, "<synthetic>", "exec")

    def test_class_decorated_method_and_following_member(self):
        context = "class Example:\n    " + PLACEHOLDER + "\n    marker = 1\n"
        code = "@staticmethod\ndef add(x):\n    return x + 1"
        expected = (
            "class Example:\n"
            "    @staticmethod\n"
            "    def add(x):\n"
            "        return x + 1\n\n"
            "    marker = 1\n"
        )
        assembled = self.runner.insert_solution(context, PLACEHOLDER, code)
        self.assertEqual(assembled, expected)
        compile(assembled, "<synthetic>", "exec")

    def test_only_first_placeholder_is_replaced_like_upstream(self):
        context = PLACEHOLDER + "\n# " + PLACEHOLDER + "\n"
        assembled = self.runner.insert_solution(context, PLACEHOLDER, "value = 3")
        self.assertEqual(assembled, "value = 3\n# " + PLACEHOLDER + "\n")
        compile(assembled, "<synthetic>", "exec")

    def test_missing_placeholder_is_reported(self):
        with self.assertRaises(ValueError):
            self.runner.insert_solution("value = 1\n", PLACEHOLDER, "value = 3")

    def test_insertion_composes_with_actual_instrumenter(self):
        context = (
            "from __future__ import annotations\n"
            "class Example:\n    " + PLACEHOLDER + "\n"
            "result = Example().add(<|int;range=1,9|>)\n"
        )
        candidate = "def add(self, x):\n    return x + 1"
        reference = "def add(self, x):\n    return 1 + x"

        instrumented = []
        for code in (candidate, reference):
            assembled = self.runner.insert_solution(context, PLACEHOLDER, code)
            source, cases = self.runner.parse_and_instrument(
                assembled, num_tests=5
            )
            compile(source, "<synthetic-instrumented>", "exec")
            self.assertTrue(
                source.startswith("from __future__ import annotations\n")
            )
            self.assertEqual(len(cases), 5)
            self.assertTrue(
                all(1 <= int(case["FUZZ_VAR_0"]) <= 9 for case in cases)
            )
            instrumented.append(cases)
        self.assertEqual(instrumented[0], instrumented[1])

    def test_both_runner_inputs_pass_through_same_insertion(self):
        """Stop the actual entry point at the second instrumenter call."""
        runner = self.runner
        context = "class Example:\n    " + PLACEHOLDER + "\n"
        candidate = "def add(self, x):\n    return x + 1"
        reference = "def add(self, x):\n    y = x + 1\n    return y"
        sources = {
            "/app/solution.py": candidate,
            "/tests/golden.py": reference,
            "/tests/context.py": context,
        }

        class FakePath:
            def __init__(self, path):
                self.path = path

            def exists(self):
                return self.path in sources

            def read_text(self, encoding="utf-8"):
                return sources[self.path]

        class StopBeforeExecution(Exception):
            pass

        seen = []

        def fake_instrument(source, *, num_tests):
            compile(source, "<synthetic>", "exec")
            seen.append((source, num_tests))
            if len(seen) == 2:
                raise StopBeforeExecution
            return "", []

        with (
            patch.object(runner, "Path", FakePath),
            patch.object(runner, "parse_and_instrument", fake_instrument),
            patch.object(
                runner.subprocess,
                "run",
                side_effect=AssertionError("subprocess must not run"),
            ),
            self.assertRaises(StopBeforeExecution),
        ):
            runner.run_evaluation()

        self.assertEqual(
            seen,
            [
                ("class Example:\n    def add(self, x):\n        return x + 1\n\n", 5),
                (
                    "class Example:\n    def add(self, x):\n"
                    "        y = x + 1\n        return y\n\n",
                    5,
                ),
            ],
        )
