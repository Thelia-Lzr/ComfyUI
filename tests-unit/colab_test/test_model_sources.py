import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[2] / "custom_nodes/comfyui_colab/sources.py"
SPEC = importlib.util.spec_from_file_location("colab_model_sources", MODULE)
sources = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sources)


class ModelSourceTest(unittest.TestCase):
    def test_hugging_face_page_pins_the_revision_and_uses_lfs_checksum(self):
        revision = "a" * 40
        digest = "b" * 64
        with patch.object(sources, "fetch_json", return_value={
            "sha": revision,
            "siblings": [
                {"rfilename": "README.md"},
                {"rfilename": "weights/model v1.safetensors", "lfs": {"sha256": digest}},
            ],
        }) as fetch:
            result = sources.lookup_source("https://huggingface.co/org/model")

        fetch.assert_called_once_with("https://huggingface.co/api/models/org/model?blobs=true")
        self.assertEqual(result["files"], [{
            "file": "weights/model v1.safetensors",
            "url": f"https://huggingface.co/org/model/resolve/{revision}/weights/model%20v1.safetensors",
            "sha256": digest,
        }])

    def test_saving_existing_model_requires_matching_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sources.json"
            model = Path(directory) / "local.safetensors"
            contents = b"model contents"
            model.write_bytes(contents)
            digest = hashlib.sha256(contents).hexdigest()
            source = "https://huggingface.co/org/model"
            fetch_result = {"source": source, "files": [
                {"file": "matching.safetensors", "url": source + "/matching", "sha256": digest},
                {"file": "different.safetensors", "url": source + "/different", "sha256": "0" * 64},
            ]}
            with patch.object(sources, "lookup_source", return_value=fetch_result):
                saved = sources.save_source(path, "checkpoints", model.name, source, "matching.safetensors", model)
                self.assertTrue(saved["verified"])
                self.assertEqual(saved["sha256"], digest)
                with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                    sources.save_source(path, "checkpoints", model.name, source, "different.safetensors", model)
            self.assertEqual(sources.read_registry(path), {"checkpoints/local.safetensors": saved})

    def test_git_blob_checksum_can_verify_a_small_model_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.yaml"
            path.write_bytes(b"model: y")
            git_blob = hashlib.sha1(b"blob 8\0model: y", usedforsecurity=False).hexdigest()
            self.assertTrue(sources.verify_local(path, {"gitBlob": git_blob})["verified"])
