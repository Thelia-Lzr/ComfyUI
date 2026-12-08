import hashlib
import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import venv
import zipfile
from pathlib import Path


def fetch_models(models, directory):
    for model in models:
        name = model["name"]
        target = directory / model["directory"] / name
        expected_hash = model.get("sha256")
        fingerprint = hashlib.sha256(
            (model["url"] + "\n" + (expected_hash or "")).encode()
        ).hexdigest()
        stamp = target.with_name(target.name + ".comfy-colab-source")
        if target.is_file() and stamp.is_file() and stamp.read_text() == fingerprint:
            continue

        print("Downloading model:", name, flush=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        try:
            request = urllib.request.Request(model["url"], headers={"User-Agent": "ComfyUI-Colab"})
            with urllib.request.urlopen(request, timeout=60) as source, partial.open("wb") as dest:
                if source.headers.get_content_type() in {"text/html", "application/json"}:
                    raise ValueError("the URL returned a page instead of a model")
                shutil.copyfileobj(source, dest)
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


def prepare_comfy(home, version):
    repo = home / version
    python = repo / ".venv" / "bin" / "python"
    ready = repo / ".comfy-colab-ready"
    if ready.is_file() and python.is_file():
        return repo, python

    print("Preparing ComfyUI", version, flush=True)
    if not (repo / ".git").is_dir():
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", version,
             "https://github.com/Comfy-Org/ComfyUI.git", str(repo)],
            check=True,
        )
    if not python.is_file():
        venv.EnvBuilder(with_pip=True, system_site_packages=True).create(repo / ".venv")
    subprocess.run(
        [str(python), "-m", "pip", "install", "-r", str(repo / "requirements.txt")],
        check=True,
    )
    ready.touch()
    return repo, python


def run_prompt(repo, python, inputs, outputs, temp, workflow, prompt, log):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"

    def api(path, data=None):
        body = json.dumps(data).encode() if data is not None else None
        request = urllib.request.Request(url + path, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=20) as reply:
            return json.load(reply)

    user = temp.parent / "user"
    user.mkdir()
    with log.open("w") as stream, subprocess.Popen(
        [str(python), "main.py", "--listen", "127.0.0.1", "--port", str(port),
         "--disable-all-custom-nodes", "--offline", "--disable-assets", "--disable-auto-launch",
         "--input-directory", str(inputs), "--output-directory", str(outputs),
         "--temp-directory", str(temp), "--user-directory", str(user),
         "--database-url", "sqlite:///" + str(user / "comfyui.db")],
        cwd=repo, stdout=stream, stderr=subprocess.STDOUT,
    ) as server:
        try:
            for _ in range(240):
                if server.poll() is not None:
                    raise RuntimeError("Remote ComfyUI exited during startup.")
                try:
                    api("/system_stats")
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError("Timed out starting remote ComfyUI.")

            try:
                response = api("/prompt", {
                    "prompt": prompt, "extra_data": {"extra_pnginfo": {"workflow": workflow}},
                })
                if response.get("node_errors"):
                    raise RuntimeError(f"ComfyUI could not validate every output: {response['node_errors']}")
                job_id = response["prompt_id"]
            except urllib.error.HTTPError as error:
                detail = json.load(error)
                raise RuntimeError(f"ComfyUI rejected the workflow: {detail}") from None

            print("Running workflow", flush=True)
            while server.poll() is None:
                history = api(f"/history/{job_id}").get(job_id)
                if history:
                    status = history.get("status", {})
                    if status.get("status_str") != "success":
                        errors = [
                            f"{detail.get('node_type')}: {detail.get('exception_message')}"
                            for action, detail in status.get("messages", [])
                            if action == "execution_error"
                        ]
                        raise RuntimeError("Workflow failed. " + " ".join(errors))
                    collect_previews(history["outputs"], temp / "temp", outputs)
                    return history["outputs"]
                time.sleep(2)
            raise RuntimeError("Remote ComfyUI exited while running the workflow.")
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()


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


def run_job(job):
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
    log = work / "comfyui.log"
    try:
        with zipfile.ZipFile(inbox) as archive:
            archive.extractall(inputs)
        repo, python = prepare_comfy(home, job["version"])
        fetch_models(job["models"], repo / "models")
        print("Starting remote ComfyUI", flush=True)
        history = run_prompt(
            repo, python, inputs, outputs, temp, job["workflow"], job["prompt"], log,
        )
        with zipfile.ZipFile(inbox.with_name(job["id"] + "-output.zip"), "w") as archive:
            for output in sorted(outputs.rglob("*")):
                if output.is_file() and output.resolve().is_relative_to(outputs):
                    archive.write(output, output.relative_to(outputs))
            archive.writestr("workflow.json", json.dumps(job["workflow"], ensure_ascii=False))
            archive.writestr("outputs.json", json.dumps(history, ensure_ascii=False))
    except Exception as error:
        if log.exists():
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 5000))
                print(stream.read().decode(errors="replace"), flush=True)
        print("COMFY_COLAB_ERROR: " + str(error).replace("\n", " ")[:1500], flush=True)
        raise
    finally:
        inbox.unlink(missing_ok=True)
        shutil.rmtree(work, ignore_errors=True)
