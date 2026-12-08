import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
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


    def test_model_transfer_reports_downloaded_bytes(self):
        class Response(io.BytesIO):
            headers = {"Content-Length": "8"}

        output = io.StringIO()
        target = io.BytesIO()
        with redirect_stdout(output):
            remote.copy_model(Response(b"download"), target, "model.safetensors")

        events = [json.loads(line.partition(": ")[2]) for line in output.getvalue().splitlines()]
        self.assertEqual(target.getvalue(), b"download")
        self.assertEqual(events[0]["completed"], 0)
        self.assertEqual(events[-1], {
            "kind": "model", "name": "model.safetensors", "completed": 8, "total": 8,
        })
