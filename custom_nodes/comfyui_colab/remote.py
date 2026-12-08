import hashlib
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import venv
import zipfile
from pathlib import Path


MODEL_EXTENSIONS = {
    ".safetensors", ".ckpt", ".gguf", ".pt", ".pt2", ".pth", ".bin", ".onnx", ".sft",
    ".pkl", ".yaml", ".yml", ".ggml",
}
FOLDER_ALIASES = {
    "text_encoders": ("clip",),
    "diffusion_models": ("unet",),
    "controlnet": ("t2i_adapter",),
}


def model_paths(home, version, directories):
    roots = (home / version / "models", Path("/content/models"), Path("/content/ComfyUI/models"))
    return {
        category: [
            str(root / folder) for root in roots
            for folder in (category, *FOLDER_ALIASES.get(category, ()))
        ]
        for category in directories
    }


def list_models(paths):
    entries = set()
    for directory, folders in paths.items():
        for folder in map(Path, folders):
            if not folder.is_dir():
                continue
            for file in folder.rglob("*"):
                if file.suffix.lower() in MODEL_EXTENSIONS and file.is_file() and file.stat().st_size:
                    entries.add((directory, file.relative_to(folder).as_posix()))
    return [{"directory": directory, "name": name} for directory, name in sorted(entries)]


def report_models(version, directories):
    paths = model_paths(Path("/content/comfyui-remote"), version, directories)
    for model in list_models(paths):
        print("COMFY_COLAB_MODEL: " + json.dumps(model), flush=True)
    print("COMFY_COLAB_MODELS_END", flush=True)


def copy_model(source, dest, name):
    length = source.headers.get("Content-Length", "")
    total = int(length) if length.isdecimal() and int(length) > 0 else None
    completed = 0
    last_update = 0.0

    def report():
        print("COMFY_COLAB_PROGRESS: " + json.dumps({
            "kind": "model", "name": name, "completed": completed, "total": total,
        }), flush=True)

    report()
    while chunk := source.read(4 * 1024**2):
        dest.write(chunk)
        completed += len(chunk)
        now = time.monotonic()
        if now - last_update >= 0.5:
            report()
            last_update = now
    report()


def fetch_models(models, paths):
    for model in models:
        name = model["name"]
        targets = [Path(folder) / name for folder in paths[model["directory"]]]
        target = targets[0]
        installed = next((file for file in targets if file.is_file() and file.stat().st_size), None)
        if "url" not in model:
            if installed:
                continue
            raise RuntimeError(f"Model {name} is missing on Colab. Add its source in the Model Library.")
        expected_hash = model.get("sha256")
        fingerprint = hashlib.sha256(
            (model["url"] + "\n" + (expected_hash or "")).encode()
        ).hexdigest()
        stamp = target.with_name(target.name + ".comfy-colab-source")
        if installed == target and stamp.is_file() and stamp.read_text() == fingerprint:
            continue
        if installed and expected_hash:
            with installed.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == expected_hash:
                    if installed == target:
                        stamp.write_text(fingerprint)
                    continue

        print("Downloading model:", name, flush=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        try:
            request = urllib.request.Request(model["url"], headers={"User-Agent": "ComfyUI-Colab"})
            with urllib.request.urlopen(request, timeout=60) as source, partial.open("wb") as dest:
                if source.headers.get_content_type() in {"text/html", "application/json"}:
                    raise ValueError("the URL returned a page instead of a model")
                copy_model(source, dest, name)
            if expected_hash:
                with partial.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
                        raise ValueError("SHA-256 mismatch")
            partial.replace(target)
            stamp.write_text(fingerprint)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"Model {name}: HTTP {error.code}. Check access and the direct download link.") from None
        except (OSError, ValueError) as error:
            raise RuntimeError(f"Model {name}: {type(error).__name__}. Check the link, file hash and runtime storage.") from None
        finally:
            partial.unlink(missing_ok=True)


def prepare_dependencies(home, version):
    repo = home / version
    python = repo / ".venv" / "bin" / "python"
    ready = repo / ".comfy-colab-executor-ready"
    if ready.is_file() and python.is_file():
        return repo, python

    print("Preparing workflow dependencies", version, flush=True)
    if not (repo / ".git").is_dir():
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", version,
             "https://github.com/Comfy-Org/ComfyUI.git", str(repo)],
            check=True,
        )
    if not python.is_file():
        venv.EnvBuilder(with_pip=True, system_site_packages=True).create(repo / ".venv")
    requirements = [
        line for line in (repo / "requirements.txt").read_text().splitlines()
        if not line.startswith(("comfyui-frontend-package", "comfyui-workflow-templates", "comfyui-embedded-docs"))
    ]
    requirements_file = repo / ".colab-requirements.txt"
    requirements_file.write_text("\n".join(requirements) + "\n")
    subprocess.run(
        [str(python), "-m", "pip", "install", "-r", str(requirements_file)],
        check=True,
    )
    ready.touch()
    return repo, python


def run_prompt(repo, python, work, paths, job, executor_source):
    script = work / "execute.py"
    script.write_text(executor_source)
    config = work / "job.json"
    config.write_text(json.dumps({
        "repo": str(repo), "work": str(work), "modelPaths": paths, "job": job,
    }))
    command = [str(python), "-u", str(script), str(config)]
    with subprocess.Popen(
        command, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    ) as worker:
        for line in worker.stdout:
            print(line, end="", flush=True)
        if code := worker.wait():
            raise subprocess.CalledProcessError(code, command)
    return json.loads((work / "outputs.json").read_text())


def collect_previews(history, temp, outputs):
    temp = temp.resolve()
    for node in history.values():
        for items in node.values():
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict) or item.get("type") != "temp":
                    continue
                filename = item.get("filename")
                if not isinstance(filename, str):
                    continue
                source = (temp / item.get("subfolder", "") / filename).resolve()
                if source.is_relative_to(temp) and source.is_file():
                    dest = outputs / "previews" / source.relative_to(temp)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, dest)


def run_job(job, executor_source):
    archive_name = job["id"] + "-input.zip"
    inbox = next(
        (root / archive_name for root in (Path("/content"), Path("/"), Path.home())
         if (root / archive_name).is_file()),
        None,
    )
    if inbox is None:
        raise RuntimeError("Could not find the uploaded input archive on the Colab runtime.")

    home = Path("/content/comfyui-remote")
    home.mkdir(exist_ok=True)
    work = home / job["id"]
    work.mkdir()
    inputs, outputs, temp = (work / name for name in ("input", "output", "temp"))
    for directory in (inputs, outputs, temp):
        directory.mkdir()
    try:
        with zipfile.ZipFile(inbox) as archive:
            archive.extractall(inputs)
        repo, python = prepare_dependencies(home, job["version"])
        paths = model_paths(home, job["version"], job["directories"])
        fetch_models(job["models"], paths)
        print("Loading workflow nodes", flush=True)
        history = run_prompt(repo, python, work, paths, job, executor_source)
        collect_previews(history, temp, outputs)
        with zipfile.ZipFile(inbox.with_name(job["id"] + "-output.zip"), "w") as archive:
            for output in sorted(outputs.rglob("*")):
                if output.is_file() and output.resolve().is_relative_to(outputs):
                    archive.write(output, output.relative_to(outputs))
            archive.writestr("workflow.json", json.dumps(job["workflow"], ensure_ascii=False))
            archive.writestr("outputs.json", json.dumps(history, ensure_ascii=False))
    except subprocess.CalledProcessError:
        raise
    except Exception as error:
        print("COMFY_COLAB_ERROR: " + str(error).replace("\n", " ")[:1500], flush=True)
        raise
    finally:
        inbox.unlink(missing_ok=True)
        shutil.rmtree(work, ignore_errors=True)
