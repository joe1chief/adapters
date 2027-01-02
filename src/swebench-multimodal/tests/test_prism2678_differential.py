"""Differential packaging invariants with inert synthetic fixtures only."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import os
import stat
import tempfile
import unittest
from pathlib import Path

import yaml

from swebench_multimodal import adapter as candidate
from test_prism2678_packaging_preview import MANIFEST


PINNED_ADAPTER_BLOB = "ebec62888fe9bdac97d1515d3414f37efbb52d7a"
PINNED_CLI_BLOB = "96e2d249f53df18b97070a6c0360594a8cf17ffa"


def load_baseline(name, path, expected_blob):
    raw = path.read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if blob != expected_blob:
        raise AssertionError("Differential baseline is not the pinned Git blob")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise AssertionError("Cannot load pinned baseline")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inventory(path):
    """Compare actual bytes and permission modes, not timestamps or inode IDs."""
    return {
        p.relative_to(path).as_posix(): (stat.S_IMODE(p.stat().st_mode), p.read_bytes())
        for p in path.rglob("*")
        if p.is_file()
    }


class DifferentialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.environ.get("MM19_DIFFERENTIAL_BASELINE"):
            raise unittest.SkipTest("Set MM19_DIFFERENTIAL_BASELINE to the pinned source snapshot")
        baseline_dir = Path(os.environ["MM19_DIFFERENTIAL_BASELINE"])
        cls.baseline = load_baseline(
            "pinned_mm19_adapter", baseline_dir / "adapter.py", PINNED_ADAPTER_BLOB
        )
        cls.baseline_cli = load_baseline(
            "pinned_mm19_cli", baseline_dir / "main.py", PINNED_CLI_BLOB
        )
        # The CI workflow first checks the task-template tree is byte-identical
        # at the baseline and candidate commits. Both modules use that template.
        cls.baseline.TEMPLATE_DIR = candidate.TEMPLATE_DIR

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def fixture(self, root, iid, raw_manifest, with_asset=False):
        source = root / iid
        source.mkdir(parents=True)
        (source / "task.yaml").write_text(raw_manifest, encoding="utf-8")
        (source / "problem_statement.md").write_text("Inert display fixture.\n")
        (source / "gold.patch").write_bytes(b"synthetic reference bytes\n")
        (source / "test.patch").write_bytes(b"synthetic assertion bytes\n")
        (source / "eval.sh").write_bytes(b"#!/bin/sh\nexit 17\n")
        (source / "tests.json").write_bytes(
            b'{"FAIL_TO_PASS":["fixture.js"],"PASS_TO_PASS":["stable.js"]}\n'
        )
        if with_asset:
            (source / "problem_assets").mkdir()
            # A synthetic image fixture, never copied into the missing-asset preview.
            (source / "problem_assets" / "0-fixture.png").write_bytes(b"fixture bytes")
        return root

    def make(self, implementation, source, output_name, iid, **kwargs):
        return implementation.SWEBenchMultimodalAdapter(
            source_dir=source,
            output_dir=self.root / output_name,
            task_ids=[iid],
            **kwargs,
        )

    def assert_inventory_bytes_and_modes_equal(self, left, right):
        self.assertEqual(set(left), set(right))
        for path in left:
            self.assertTrue(left[path] == right[path], f"File bytes/mode differ: {path}")

    def test_normal_assets_and_no_assets_are_unchanged(self):
        for with_asset in (True, False):
            with self.subTest(with_asset=with_asset):
                iid = "ordinary-image" if with_asset else "ordinary-no-image"
                meta = yaml.safe_load(MANIFEST)
                meta["instance_id"] = iid
                meta["image_assets"]["problem_statement"] = (
                    ["https://example.test/ordinary.png"] if with_asset else []
                )
                source = self.fixture(
                    self.root / iid, iid, yaml.safe_dump(meta), with_asset
                )
                before = self.make(self.baseline, source, iid + "-old", iid).generate()[0]
                after = self.make(candidate, source, iid + "-new", iid).generate()[0]
                self.assert_inventory_bytes_and_modes_equal(
                    inventory(before), inventory(after)
                )
                self.assertFalse((after / "prompt_asset_status.json").exists())

    def test_old_and_default_candidate_fail_the_same_missing_asset_case(self):
        iid = candidate.PRISM_2678_ID
        source = self.fixture(self.root / "missing", iid, MANIFEST)
        errors = []
        for implementation, output_name in (
            (self.baseline, "old"), (candidate, "new")
        ):
            with self.assertRaises(FileNotFoundError) as failure:
                self.make(implementation, source, output_name, iid).generate()
            errors.append(str(failure.exception))
            self.assertFalse((self.root / output_name / "prismjs-prism-2678").exists())
        self.assertEqual(errors[0], errors[1])
        self.assertIn("Missing problem assets", errors[0])

    def test_baseline_has_no_preview_flag(self):
        iid = candidate.PRISM_2678_ID
        source = self.fixture(self.root / "missing", iid, MANIFEST)
        with self.assertRaises(TypeError):
            self.make(
                self.baseline, source, "old", iid,
                preview_prism2678_missing_emoji=True,
            )
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as failure:
            self.baseline_cli.parse_args(
                ["--output-dir", str(self.root / "old"),
                 "--task-ids", iid, "--preview-prism2678-missing-emoji"]
            )
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("unrecognized arguments: --preview-prism2678-missing-emoji", stderr.getvalue())

    def test_opt_in_preserves_grading_and_has_only_explicit_asset_difference(self):
        iid = candidate.PRISM_2678_ID
        complete_fixture = self.fixture(
            self.root / "complete", iid, MANIFEST, with_asset=True
        )
        baseline_output = self.make(
            self.baseline, complete_fixture, "old", iid
        ).generate()[0]
        missing_fixture = self.fixture(self.root / "missing", iid, MANIFEST)
        preview = self.make(
            candidate, missing_fixture, "new", iid,
            preview_prism2678_missing_emoji=True,
        )
        after = preview.generate()[0]
        old_files, new_files = inventory(baseline_output), inventory(after)
        expected_missing = {
            "problem_assets/0-fixture.png",
            "environment/problem_assets/0-fixture.png",
        }
        expected_new = {"prompt_asset_status.json"}
        self.assertEqual(set(old_files) - set(new_files), expected_missing)
        self.assertEqual(set(new_files) - set(old_files), expected_new)
        self.assert_inventory_bytes_and_modes_equal(
            {p: v for p, v in old_files.items() if p not in expected_missing},
            {p: v for p, v in new_files.items() if p not in expected_new},
        )
        self.assertFalse(list(after.rglob("*.png")))
        self.assertEqual(len([p for p in preview.output_dir.iterdir() if p.is_dir()]), 1)
        with self.assertRaises(FileExistsError):
            preview.generate()
        self.assert_inventory_bytes_and_modes_equal(new_files, inventory(after))
        self.assertEqual(len([p for p in preview.output_dir.iterdir() if p.is_dir()]), 1)


if __name__ == "__main__":
    unittest.main()
