"""Published legacy pins stay fixed; explicit new builds still verify source identity."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "idea_source_package", ROOT / "idea-mapped-daily/build/package_source.py"
)
PACKAGE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PACKAGE)


class WorkerManifestTests(unittest.TestCase):
    def test_published_manifest_keeps_immutable_artifact_and_original_worker(self):
        manifest = json.loads(
            (ROOT / "idea-mapped-daily/deploy/prod/task-definition.yml").read_text()
        )
        container = manifest["containerDefinitions"][0]
        values = {item["name"]: item["value"] for item in container["environment"]}
        digest = values["ARTIFACT_SHA"]
        self.assertRegex(digest, r"^[a-f0-9]{64}$")
        self.assertTrue(values["ARTIFACT_KEY"].endswith("/" + digest + "/worker.tar.gz"))
        self.assertEqual(manifest["family"], "doku-prod-idea-mapped-daily")
        self.assertEqual(manifest["taskRoleArn"], "doku-prod-idea-mapped-daily-worker")
        self.assertFalse((ROOT / "idea-mapped-daily/deploy/prod/task-target.yml").exists())
        self.assertIn("worker artifact digest differs", container["command"][0])

    def test_runtime_changes_affect_archive_but_tests_do_not(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "recommend_tf/platforms/sagemaker/idea_publication.py"
            source.parent.mkdir(parents=True)
            source.write_text("value = 1\n")
            before, _ = PACKAGE.source_archive(root)
            self.assertEqual(before, PACKAGE.source_archive(root)[0])
            tests = root / "recommend_tf/train/tests/test_example.py"
            tests.parent.mkdir(parents=True)
            tests.write_text("test = True\n")
            self.assertEqual(before, PACKAGE.source_archive(root)[0])
            dependency = root / "recommend_tf/.venv/lib/python3.10/site-packages/example.py"
            dependency.parent.mkdir(parents=True)
            dependency.write_text("third_party = True\n")
            self.assertEqual(before, PACKAGE.source_archive(root)[0])
            source.write_text("value = 2\n")
            self.assertNotEqual(before, PACKAGE.source_archive(root)[0])

    def test_stale_source_cannot_build_or_repin_legacy_manifest_implicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "recommend_tf/platforms/sagemaker/idea_publication.py"
            source.parent.mkdir(parents=True)
            source.write_text("value = 1\n")
            service = root / "idea-mapped-daily"
            manifest = service / "deploy/prod/task-definition.yml"
            manifest.parent.mkdir(parents=True)
            manifest.write_text(
                json.dumps(
                    {
                        "containerDefinitions": [
                            {
                                "environment": [
                                    {"name": "ARTIFACT_SHA", "value": "0" * 64},
                                    {
                                        "name": "ARTIFACT_KEY",
                                        "value": "workers/" + "0" * 64 + "/worker.tar.gz",
                                    },
                                ]
                            }
                        ]
                    }
                )
            )
            previous = manifest.read_bytes()
            with (
                patch.object(PACKAGE, "__file__", str(service / "build/package_source.py")),
                patch("sys.argv", ["package_source.py"]),
            ):
                with self.assertRaisesRegex(ValueError, "runtime changed"):
                    PACKAGE.main()
            self.assertEqual(manifest.read_bytes(), previous)
            self.assertFalse((service / "build/output").exists())
