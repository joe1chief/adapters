"""Offline packaging-only tests; no original task contents or execution."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from swebench_multimodal.adapter import (
    PRISM_2678_ID,
    PRISM_2678_EMOJI_URL,
    PRISM_2678_MANIFEST_SHA256,
    SWEBenchMultimodalAdapter,
)
from swebench_multimodal.main import main


# Public pinned metadata only; the actual task problem, tests and patch are
# deliberately replaced with harmless synthetic packaging fixtures below.
MANIFEST = """base_commit: df0738e94ed55612dde4f475a58e87ec4713ee73
created_at: '2020-12-22T19:10:26Z'
datasets:
- SWE-bench/SWE-bench_Multimodal
eval_type: pass_and_fail
image: swebench/sweb.eval.x86_64.prismjs_1776_prism-2678:latest
image_assets:
  patch: []
  problem_statement:
  - https://content.markdowner.net/emoji/g/64/1f44d.png
  - https://content.markdowner.net/emoji/g/64/1f44d.png
  test_patch: []
instance_id: PrismJS__prism-2678
log_parser: parse_log_prismjs
repo: PrismJS/prism
split: test
version: '1.22'
"""


class PrismPreviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.src = self.root / "sources"
        self.src.mkdir()
        self.out = self.root / "tasks"
        self.folder = self.make_task(PRISM_2678_ID, MANIFEST)

    def make_task(self, iid, manifest):
        folder = self.src / iid
        folder.mkdir()
        (folder / "task.yaml").write_text(manifest, encoding="utf-8")
        (folder / "problem_statement.md").write_text("Synthetic issue.\n")
        (folder / "gold.patch").write_text("synthetic reference bytes\n")
        (folder / "test.patch").write_text("synthetic tests bytes\n")
        (folder / "eval.sh").write_text("#!/bin/sh\nexit 17\n")
        (folder / "tests.json").write_text(
            '{"FAIL_TO_PASS":["synthetic.js"],"PASS_TO_PASS":["unchanged.js"]}\n'
        )
        return folder

    def adapter(self, **kwargs):
        return SWEBenchMultimodalAdapter(
            output_dir=self.out, source_dir=self.src, **kwargs
        )

    def test_manifest_matches_pinned_digest(self):
        self.assertEqual(
            hashlib.sha256(MANIFEST.encode()).hexdigest(), PRISM_2678_MANIFEST_SHA256
        )

    def test_default_fails_closed(self):
        with self.assertRaises(FileNotFoundError):
            self.adapter(task_ids=[PRISM_2678_ID]).generate()
        self.assertFalse((self.out / "prismjs-prism-2678").exists())

    def test_preview_requires_single_explicit_id(self):
        with self.assertRaises(ValueError):
            self.adapter(preview_prism2678_missing_emoji=True)
        with self.assertRaises(ValueError):
            self.adapter(
                preview_prism2678_missing_emoji=True, task_ids=[PRISM_2678_ID, "other"]
            )
        with self.assertRaises(ValueError):
            self.adapter(
                preview_prism2678_missing_emoji=True, task_ids=["other"]
            )

    def test_preview_refuses_overwrite_and_other_direct_id(self):
        with self.assertRaises(ValueError):
            self.adapter(
                preview_prism2678_missing_emoji=True,
                task_ids=[PRISM_2678_ID],
                overwrite=True,
            )
        other = "other"
        self.make_task(other, MANIFEST.replace(PRISM_2678_ID, other))
        adapter = self.adapter(
            preview_prism2678_missing_emoji=True, task_ids=[PRISM_2678_ID]
        )
        with self.assertRaises(ValueError):
            adapter.generate_task(PRISM_2678_ID, overwrite=True)
        with self.assertRaises(ValueError):
            adapter.generate_task(other)

    def test_changed_manifest_rejected(self):
        (self.folder / "task.yaml").write_text(MANIFEST + "# altered\n")
        with self.assertRaises(ValueError):
            self.adapter(
                preview_prism2678_missing_emoji=True, task_ids=[PRISM_2678_ID]
            ).generate()
        self.assertFalse((self.out / "prismjs-prism-2678").exists())

    def test_other_task_default_still_fails(self):
        self.make_task("other", MANIFEST.replace(PRISM_2678_ID, "other"))
        with self.assertRaises(FileNotFoundError):
            self.adapter(task_ids=["other"]).generate()

    def test_preview_rejects_present_directory(self):
        (self.folder / "problem_assets").mkdir()
        with self.assertRaises(ValueError):
            self.adapter(
                preview_prism2678_missing_emoji=True, task_ids=[PRISM_2678_ID]
            ).generate()
        normal = self.adapter(task_ids=[PRISM_2678_ID]).generate()[0]
        self.assertFalse((normal / "prompt_asset_status.json").exists())

    def test_preview_cli_receipt_and_verbatim_copy(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                main(
                    [
                        "--source-dir", str(self.src),
                        "--output-dir", str(self.out),
                        "--task-ids", PRISM_2678_ID,
                        "--preview-prism2678-missing-emoji",
                    ]
                ),
                0,
            )
        task = self.out / "prismjs-prism-2678"
        receipt = json.loads((task / "prompt_asset_status.json").read_text())
        self.assertFalse(receipt["prompt_assets_complete"])
        self.assertTrue(receipt["packaging_preview_only"])
        self.assertFalse(receipt["eligible_for_strict_acceptance"])
        self.assertEqual(receipt["review_approval"], "pending")
        self.assertEqual(receipt["missing_declared_urls"], [PRISM_2678_EMOJI_URL] * 2)
        self.assertEqual(receipt["source_manifest_sha256"], PRISM_2678_MANIFEST_SHA256)
        self.assertFalse(list(task.rglob("*.png")))
        for name, target in {
            "gold.patch": "solution/gold.patch",
            "test.patch": "tests/test.patch",
            "tests.json": "tests/tests.json",
            "eval.sh": "tests/eval.sh",
        }.items():
            self.assertEqual(
                (self.folder / name).read_bytes(), (task / target).read_bytes()
            )
        self.assertIn("Synthetic issue.", (task / "instruction.md").read_text())
        md = json.loads((task / "tests/task_metadata.json").read_text())
        self.assertEqual(md["image_assets"]["problem_statement"], [PRISM_2678_EMOJI_URL] * 2)
        self.assertEqual(md["eval_type"], "pass_and_fail")
        self.assertFalse((task / "logs").exists())
        with self.assertRaises(FileExistsError):
            self.adapter(
                preview_prism2678_missing_emoji=True, task_ids=[PRISM_2678_ID]
            ).generate()


if __name__ == "__main__":
    unittest.main()
