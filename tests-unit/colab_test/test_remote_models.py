import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

RUNNER = Path(__file__).resolve().parents[2] / "custom_nodes/comfyui_colab/remote.py"
SPEC = importlib.util.spec_from_file_location("colab_remote_runner", RUNNER)
remote = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(remote)


class RemoteModelsTest(unittest.TestCase):
    def test_inventory_deduplicates_and_ignores_partial_and_empty_files(self):
        with tempfile.TemporaryDirectory() as directory:
            managed = Path(directory) / "managed"
            shared = Path(directory) / "shared"
            (managed / "nested").mkdir(parents=True)
            (shared / "nested").mkdir(parents=True)
            for root in (managed, shared):
                (root / "nested/encoder.safetensors").write_bytes(b"model")
            (managed / "partial.safetensors.part").write_bytes(b"incomplete")
            (managed / "empty.safetensors").touch()
            self.assertEqual(
                remote.list_models({"text_encoders": [str(managed), str(shared)]}),
                [{"directory": "text_encoders", "name": "nested/encoder.safetensors"}],
            )

    def test_an_available_model_can_run_without_a_download_url(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "encoder.safetensors"
            model.write_bytes(b"model")
            paths = {"text_encoders": [directory]}
            manifest = [{"directory": "text_encoders", "name": model.name}]
            with patch.object(remote.urllib.request, "urlopen") as download:
                remote.fetch_models(manifest, paths)
            download.assert_not_called()
            model.unlink()
            with self.assertRaisesRegex(RuntimeError, "missing on Colab"):
                remote.fetch_models(manifest, paths)
