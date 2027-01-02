"""Compile-only differential regression for the pinned generic insertion paths.

The baseline is a separate sparse checkout of the exact reviewed runner.
The upstream oracle is restricted to the first-marker splice and continuation
indentation contract (gersteinlab/BioCoder b073718, fuzzer_tester.py 783–833).
No task data, generated code execution, or evaluator subprocess is used.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import unittest
from pathlib import Path
from unittest.mock import patch


PLACEHOLDER = "<<insert solution here>>"
CANDIDATE_PATH = (
    Path(__file__).resolve().parents[1]
    / "src/biocoder/task-template/tests/test_runner.py"
)
BASELINE_ENV = "BIOCODER_BASELINE_RUNNER"


def load_runner(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def upstream_format(context, code):
    """Independent expression of the pinned upstream first-marker contract."""
    before, marker, after = context.partition(PLACEHOLDER)
    assert marker == PLACEHOLDER
    first, separator, remainder = code.partition("\n")
    if before and not before.endswith("\n") and separator:
        code = first + "\n"
        for continuation in remainder.split("\n"):
            code += "    " + continuation + "\n"
    return before + code + after


class StopBeforeExecution(Exception):
    pass


def capture_runner_inputs(runner, context, candidate, reference):
    sources = {
        "/app/solution.py": candidate,
        "/tests/golden.py": reference,
        "/tests/context.py": context,
    }
    seen = []
    writes = {}

    class FakePath:
        def __init__(self, path):
            self.path = path

        def exists(self):
            return self.path in sources

        def read_text(self, encoding="utf-8"):
            return sources[self.path]

        def write_text(self, text, encoding="utf-8"):
            writes[self.path] = text

        @property
        def parent(self):
            return self

        def mkdir(self, **kwargs):
            pass

    def capture(source, *, num_tests):
        seen.append((source, num_tests))
        if len(seen) == 2:
            raise StopBeforeExecution
        return "", []

    with (
        patch.object(runner, "Path", FakePath),
        patch.object(runner, "parse_and_instrument", capture),
        patch.object(
            runner.subprocess,
            "run",
            side_effect=AssertionError("subprocess must not run"),
        ),
    ):
        try:
            runner.run_evaluation()
        except StopBeforeExecution:
            assert not writes
            assert len(seen) == 2
        except SystemExit as exc:
            return seen, writes, exc.code
        else:
            raise AssertionError("runner did not stop before execution")
    return seen, writes, None


class TestInsertionDifferential(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        baseline_path = Path(os.environ[BASELINE_ENV])
        assert baseline_path.resolve() != CANDIDATE_PATH.resolve()
        cls.old = load_runner(baseline_path, "baseline_runner")
        cls.new = load_runner(CANDIDATE_PATH, "candidate_runner")

    def assertSourcePair(self, context, candidate, reference):
        expected = [
            (upstream_format(context, candidate.strip()), 5),
            (upstream_format(context, reference), 5),
        ]
        old, old_writes, old_status = capture_runner_inputs(
            self.old, context, candidate, reference
        )
        new, new_writes, new_status = capture_runner_inputs(
            self.new, context, candidate, reference
        )
        self.assertEqual((old_writes, old_status), ({}, None))
        self.assertEqual((new_writes, new_status), ({}, None))
        self.assertEqual(new, expected)
        for source, _ in new:
            compile(source, "<synthetic-new>", "exec")
        return old, new

    def assertCompatible(self, context, candidate, reference):
        old, new = self.assertSourcePair(context, candidate, reference)
        self.assertEqual(old, new)
        for source, _ in old:
            compile(source, "<synthetic-old-compatible>", "exec")

    def assertBroken(self, context, candidate, reference, expected_reason):
        old, new = self.assertSourcePair(context, candidate, reference)
        for (old_source, _), (new_source, _) in zip(old, new, strict=True):
            self.assertNotEqual(old_source, new_source)
            with self.assertRaisesRegex(IndentationError, expected_reason):
                compile(old_source, "<synthetic-old-negative-control>", "exec")

    def test_compatible_top_level_at_start(self):
        self.assertCompatible(
            PLACEHOLDER + "\n",
            "def add(x):\n    return x + 1",
            "def add(x):\n    return 1 + x",
        )

    def test_compatible_top_level_after_existing_line(self):
        self.assertCompatible(
            "offset = 1\n" + PLACEHOLDER + "\n",
            "def add(x):\n    return x + offset",
            "def add(x):\n    return offset + x",
        )

    def test_compatible_top_level_blank_and_trailing_lines(self):
        self.assertCompatible(
            "offset = 1\n" + PLACEHOLDER + "\n",
            "\n\ndef add(x):\n\n    return x + offset\n",
            "def add(x):\n\n    return offset + x\n\n",
        )

    def test_compatible_class_single_line(self):
        self.assertCompatible(
            "class Example:\n    " + PLACEHOLDER + "\n",
            "value = 3",
            "value = 1 + 2",
        )

    def test_regression_class_multiline(self):
        self.assertBroken(
            "class Example:\n    " + PLACEHOLDER + "\n",
            "def add(self, x):\n    return x + 1",
            "def add(self, x):\n    return 1 + x",
            "expected an indented block after function definition",
        )

    def test_regression_class_nested_body(self):
        self.assertBroken(
            "class Example:\n    " + PLACEHOLDER + "\n    marker = 1\n",
            "def add(self, x):\n    if x:\n        return x + 1\n    return 0",
            "def add(self, x):\n    if x:\n        return 1 + x\n    return 0",
            "expected an indented block after function definition",
        )

    def test_regression_class_decorated_method(self):
        self.assertBroken(
            "class Example:\n    " + PLACEHOLDER + "\n    marker = 1\n",
            "@staticmethod\ndef add(x):\n    return x + 1",
            "@staticmethod\ndef add(x):\n    return 1 + x",
            "unexpected unindent",
        )

    def test_regression_class_blank_and_trailing_lines(self):
        self.assertBroken(
            "class Example:\n    " + PLACEHOLDER + "\n",
            "def add(self, x):\n\n    return x + 1\n",
            "def add(self, x):\n\n    return 1 + x\n\n",
            "expected an indented block after function definition",
        )

    def test_regression_duplicate_marker_in_comment(self):
        context = PLACEHOLDER + "\n# " + PLACEHOLDER + "\n"
        old, new = self.assertSourcePair(context, "value = 3", "value = 1 + 2")
        for (old_source, _), (new_source, _) in zip(old, new, strict=True):
            compile(old_source, "<synthetic-old-marker>", "exec")
            self.assertNotEqual(old_source, new_source)
            self.assertNotIn(PLACEHOLDER, old_source)
            self.assertTrue(new_source.endswith("# " + PLACEHOLDER + "\n"))

    def test_compatible_missing_marker_guard(self):
        expected = (
            [],
            {
                "/app/reward.txt": "0.0\n",
                "/logs/verifier/reward.txt": "0.0\n",
            },
            1,
        )
        for runner in (self.old, self.new):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(
                    capture_runner_inputs(runner, "value = 1\n", "value = 3", "value = 3"),
                    expected,
                )
            self.assertIn("Context does not contain", output.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
