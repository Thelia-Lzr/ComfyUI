import asyncio
import contextlib
import ipaddress
import json
import os
import re
import shutil
import sys
import tempfile
import uuid
import zipfile
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit

from aiohttp import web

import folder_paths
import nodes
from server import PromptServer

from .sources import SHA256, lookup_source, read_registry, relative_path, save_source

NODE_CLASS_MAPPINGS = {}

CLI_PACKAGE = "google-colab-cli==0.8.1"
COMFY_VERSION = "v0.47.4"
SUPPORTED = sys.platform in {"darwin", "linux"}
GPUS = {"T4", "L4", "G4", "A100", "H100"}
SESSION = "comfyui"
TOOL_PATH = os.pathsep.join([
    os.environ.get("PATH", ""), str(Path.home() / ".local/bin"),
    "/opt/homebrew/bin", "/usr/local/bin",
])
SOURCE_LOCK = asyncio.Lock()


def root():
    return Path(folder_paths.get_user_directory()) / "__colab"


def session_gpu():
    try:
        session = json.loads((root() / "sessions.json").read_text()).get(SESSION, {})
    except (OSError, ValueError):
        return None
    gpu = session.get("accelerator")
    return gpu if gpu in GPUS else None


def executable():
    for path in (root() / "bin/colab", root() / "cli/bin/colab"):
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return shutil.which("colab", path=TOOL_PATH)


def trusted(request):
    try:
        host = urlsplit("//" + request.host).hostname
        if host != "localhost" and not ipaddress.ip_address(host).is_loopback:
            return False
        if not ipaddress.ip_address(request.remote).is_loopback:
            return False
        origin = request.headers.get("Origin")
        if origin and urlsplit(origin).netloc != request.host:
            return False
        if request.headers.get("Sec-Fetch-Site") not in {None, "same-origin", "none"}:
            return False
        return request.method == "GET" or request.headers.get("X-Comfy-Colab") == "1"
    except (ValueError, TypeError):
        return False


class ColabError(RuntimeError):
    def __init__(self, message, hints=()):
        super().__init__(message)
        self.hints = hints


class Colab:
    def __init__(self):
        self.task = None
        self.phase = "idle"
        self.error = None
        self.auth_url = None
        self.auth_pipe = None
        self.remote_models = None
        self.progress = None

    def state(self):
        gpu = session_gpu()
        return {
            "supported": SUPPORTED, "installed": bool(executable()),
            "gpu": gpu, "phase": self.phase,
            "busy": bool(self.task and not self.task.done()),
            "error": self.error, "authUrl": self.auth_url,
            "hasResult": (root() / "result.zip").is_file(),
            "remoteModels": self.remote_models if gpu else None,
            "progress": self.progress,
        }

    def start(self, operation, *args):
        self.error = self.progress = None
        self.task = asyncio.create_task(self.perform(operation, *args))

    async def perform(self, operation, *args):
        try:
            await operation(*args)
        except ColabError as error:
            self.error = str(error)
        except (OSError, TimeoutError, ValueError):
            self.error = f"Could not complete the Colab operation ({self.phase})."
        finally:
            self.phase = "idle"
            self.progress = None

    async def command(self, program, *args, timeout=900, extra_env=None, allow_auth=False):
        env = {**os.environ, "PATH": TOOL_PATH, "PYTHONUNBUFFERED": "1", "NO_COLOR": "1", **(extra_env or {})}
        process = await asyncio.create_subprocess_exec(
            program, *map(str, args), env=env,
            stdin=asyncio.subprocess.PIPE if allow_auth else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
        remote_error = None
        hints = []
        remote_models = []
        inventory_finished = False
        auth_prefix = False
        previous_phase = self.phase
        try:
            async with asyncio.timeout(timeout):
                async for raw in process.stdout:
                    line = raw.decode(errors="replace").strip()
                    if line == "To authorize colab-cli, visit this URL in any browser:":
                        auth_prefix = True
                    elif allow_auth and auth_prefix and line.startswith("https://accounts.google.com/"):
                        self.auth_url, self.auth_pipe = line, process.stdin
                        auth_prefix = False
                    elif line.startswith("COMFY_COLAB_ERROR: "):
                        remote_error = re.sub(r"https?://\S+", "[URL]", line.partition(": ")[2])
                    elif line.startswith("Downloading model:"):
                        self.phase = "models"
                    elif line.startswith("Running workflow"):
                        self.phase = "running"
                    elif line == "Loading workflow nodes":
                        self.phase = "starting"
                        self.progress = None
                    elif line.startswith("COMFY_COLAB_PROGRESS: "):
                        self.progress = json.loads(line.partition(": ")[2])
                    elif line.startswith("COMFY_COLAB_MODEL: "):
                        entry = json.loads(line.partition(": ")[2])
                        remote_models.append({
                            "directory": model_directory(entry["directory"]),
                            "name": relative_path(entry["name"]),
                        })
                    elif line == "COMFY_COLAB_MODELS_END":
                        inventory_finished = True
                    elif "not found." in line and f"Session '{SESSION}'" in line:
                        hints.append("missing_session")
                    elif any(word in line.lower() for word in ("quota", "resource_exhausted", "compute units", "tier")):
                        hints.append("quota")
                if await process.wait():
                    suffix = " Check your Colab GPU availability and compute units." if "quota" in hints else ""
                    raise ColabError(remote_error or f"Colab could not finish {previous_phase}.{suffix}", hints)
                return remote_models if inventory_finished else None
        finally:
            self.auth_url = self.auth_pipe = None
            if process.returncode is None:
                process.kill()
                await process.wait()

    async def cli(self, *args, timeout=900):
        path = executable()
        if not path:
            raise ColabError("Install the Colab CLI first.")
        return await self.command(path, "--config", root() / "sessions.json", *args, timeout=timeout, allow_auth=True)

    async def install(self):
        self.phase = "installing"
        uv = shutil.which("uv", path=TOOL_PATH)
        if uv:
            env = {"UV_TOOL_DIR": str(root() / "tools"), "UV_TOOL_BIN_DIR": str(root() / "bin")}
            await self.command(uv, "tool", "install", "--python", ">=3.12", CLI_PACKAGE, extra_env=env)
        elif sys.version_info >= (3, 12):
            environment = root() / "cli"
            await self.command(sys.executable, "-m", "venv", environment)
            try:
                await self.command(environment / "bin/python", "-m", "pip", "install", CLI_PACKAGE)
            except ColabError:
                await asyncio.to_thread(shutil.rmtree, environment, True)
                raise
        else:
            raise ColabError("Install uv or use Python 3.12 or newer to install Colab CLI.")
        if not executable():
            raise ColabError("Colab CLI installed but its executable was not found.")

    async def ensure_connection(self, gpu):
        self.phase = "connecting"
        if session_gpu():
            try:
                await self.cli("status", "-s", SESSION)
                return
            except ColabError as error:
                if "missing_session" not in error.hints:
                    raise
        self.remote_models = None
        await self.cli("new", "-s", SESSION, "--gpu", gpu)

    async def connect(self, gpu):
        await self.ensure_connection(gpu)
        await self.refresh_models()

    async def refresh_models(self):
        if not session_gpu():
            self.remote_models = None
            raise ColabError("Connect to Colab before reading its model library.")
        self.phase = "inventory"
        self.remote_models = None
        self.progress = None
        runner = Path(__file__).with_name("remote.py").read_text()
        with tempfile.TemporaryDirectory(dir=root()) as directory:
            script = Path(directory) / "list_models.py"
            script.write_text(f"{runner}\nreport_models({COMFY_VERSION!r}, {model_directories()!r})\n")
            inventory = await self.cli("exec", "-s", SESSION, "-f", script, timeout=150)
        if inventory is None:
            raise ColabError("Colab did not return its model library.")
        self.remote_models = inventory

    async def stop(self):
        self.phase = "stopping"
        await self.cli("stop", "-s", SESSION)
        self.remote_models = None

    async def run(self, gpu, job, media):
        await self.ensure_connection(gpu)
        self.phase = "uploading"
        work = root() / job["id"]
        work.mkdir(mode=0o700)
        upload = work / (job["id"] + "-input.zip")
        result_name = job["id"] + "-output.zip"
        result = work / result_name
        script = work / "workflow.py"
        try:
            await asyncio.to_thread(write_archive, upload, media)
            payload = json.dumps(job, ensure_ascii=True)
            runner = Path(__file__).with_name("remote.py").read_text()
            executor = Path(__file__).with_name("executor.py").read_text()
            script.write_text(f"{runner}\nrun_job(json.loads({payload!r}), {executor!r})\n")
            await self.cli("upload", "-s", SESSION, upload, upload.name)
            self.phase = "preparing"
            await self.cli("exec", "-s", SESSION, "--timeout", "0", "-f", script, timeout=8 * 3600)
            self.phase = "downloading"
            self.progress = None
            await self.cli("download", "-s", SESSION, result_name, result)
            if not zipfile.is_zipfile(result):
                raise ColabError("Colab returned an invalid result archive.")
            result.replace(root() / "result.zip")
            with contextlib.suppress(ColabError, TimeoutError, OSError):
                await self.cli("rm", "-s", SESSION, result_name, timeout=30)
        finally:
            await asyncio.to_thread(shutil.rmtree, work, True)
            with contextlib.suppress(ColabError, TimeoutError, OSError, ValueError):
                await self.refresh_models()


def write_archive(path, media):
    with zipfile.ZipFile(path, "w") as archive:
        for filename, source in media.items():
            archive.write(source, filename)


def model_directory(directory):
    if not isinstance(directory, str):
        raise ValueError("Select a model folder.")
    directory = folder_paths.map_legacy(directory)
    if directory not in model_directories():
        raise ValueError(f"Unsupported model folder: {directory}")
    return directory


def model_directories():
    return sorted(name for name in folder_paths.folder_names_and_paths if name not in {"custom_nodes", "datasets"})


def prepare_job(data, remote_models):
    prompt, workflow = data.get("prompt"), data.get("workflow")
    if not isinstance(prompt, dict) or not prompt or not isinstance(workflow, dict):
        raise ValueError("An executable workflow is required.")
    for node in prompt.values():
        name = node.get("class_type") if isinstance(node, dict) else None
        cls = nodes.NODE_CLASS_MAPPINGS.get(name) if isinstance(name, str) else None
        module = getattr(cls, "RELATIVE_PYTHON_MODULE", "nodes").split(".")[0]
        if cls is None or module not in {"nodes", "comfy_extras"} or getattr(cls, "API_NODE", False):
            raise ValueError(f"Node {name!r} is unavailable on the Colab runtime.")

    registry = read_registry(root() / "sources.json")
    available = {
        (item["directory"], item["name"]) for item in (remote_models or [])
    }
    models, unresolved = [], []
    for item in data.get("models", []):
        name = relative_path(item.get("name"))
        directory = item.get("directory")
        if not directory:
            matches = [record for record in registry.values() if record["name"] == name]
            if len(matches) == 1:
                models.append(matches[0])
                continue
            remote = [folder for folder, file in available if file == name]
            if len(remote) != 1:
                unresolved.append(name)
                continue
            directory = remote[0]
        directory = model_directory(directory)
        record = registry.get(f"{directory}/{name}")
        if record:
            models.append(record)
            continue
        url = item.get("url")
        parsed = urlsplit(url) if isinstance(url, str) else None
        if not parsed or parsed.scheme != "https" or not parsed.hostname or parsed.username is not None:
            if (directory, name) in available or (remote_models is None and session_gpu()):
                models.append({"name": name, "directory": directory})
            else:
                unresolved.append(f"{directory}/{name}")
            continue
        model = {"name": name, "directory": directory, "url": url}
        digest = item.get("sha256")
        if isinstance(digest, str) and SHA256.fullmatch(digest):
            model["sha256"] = digest.lower()
        models.append(model)

    if unresolved:
        raise ValueError("Add a source in Model Library: " + ", ".join(dict.fromkeys(unresolved)))

    media = {}
    for reference in data.get("media", []):
        name, base = folder_paths.annotated_filepath(reference)
        if base and Path(base).resolve() != Path(folder_paths.get_input_directory()).resolve():
            raise ValueError(f"Move {reference!r} into the input folder before running on Colab.")
        name = relative_path(name)
        source = Path(folder_paths.get_annotated_filepath(name))
        if not source.is_file():
            raise ValueError(f"Input file not found: {name}")
        media[name] = source

    job = {
        "id": uuid.uuid4().hex, "version": COMFY_VERSION, "prompt": prompt,
        "workflow": workflow, "directories": model_directories(), "models": list({
            (model["directory"], model["name"]): model for model in models
        }.values()),
    }
    return job, media


colab = Colab()
routes = PromptServer.instance.routes


@routes.get("/colab/status")
async def status(request):
    return web.json_response(colab.state()) if trusted(request) else web.Response(status=403)


@routes.get("/colab/result")
async def result(request):
    if not trusted(request):
        return web.Response(status=403)
    return web.FileResponse(root() / "result.zip", headers={
        "Content-Disposition": 'attachment; filename="comfyui-colab.zip"',
        "X-Content-Type-Options": "nosniff",
    })


@routes.get("/colab/models")
async def list_models(request):
    if not trusted(request):
        return web.Response(status=403)
    return web.json_response({
        "sources": list(read_registry(root() / "sources.json").values()),
        "directories": model_directories(),
    })


@routes.post("/colab/{action:install|connect|stop|run|authorize|lookup-model|save-model|refresh-models}")
async def dispatch(request):
    if not trusted(request):
        return web.Response(status=403)
    action = request.match_info["action"]
    try:
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("Invalid request.")
        root().mkdir(mode=0o700, parents=True, exist_ok=True)

        if action == "lookup-model":
            return web.json_response(await asyncio.to_thread(lookup_source, data.get("url")))
        if action == "save-model":
            directory = model_directory(data.get("directory"))
            name = relative_path(data.get("name"))
            local = folder_paths.get_full_path(directory, name)
            if data.get("existing") and not local:
                raise ValueError("The local model file is missing.")
            async with SOURCE_LOCK:
                entry = await asyncio.to_thread(
                    save_source, root() / "sources.json", directory, name, data.get("source"), data.get("file"), local,
                )
            return web.json_response(entry)
        if action == "authorize":
            code = data.get("code")
            if not colab.auth_pipe or not isinstance(code, str) or not re.fullmatch(r"[A-Za-z0-9_./-]{8,512}", code):
                raise ValueError("Paste the authorization code provided by Google.")
            pipe = colab.auth_pipe
            colab.auth_pipe = colab.auth_url = None
            pipe.write((code + "\n").encode())
            await pipe.drain()
            return web.json_response(colab.state())
        if not SUPPORTED:
            raise ValueError("The Google Colab CLI is available on macOS and Linux.")
        if colab.task and not colab.task.done():
            return web.json_response({"error": "A Colab operation is already in progress."}, status=409)
        if action == "install" and not executable():
            colab.start(colab.install)
        elif action != "install":
            if not executable():
                raise ValueError("Install the Colab CLI first.")
            gpu = data.get("gpu", "T4")
            if not isinstance(gpu, str) or gpu not in GPUS:
                raise ValueError("Select a supported Colab GPU.")
            if action == "connect":
                colab.start(colab.connect, gpu)
            elif action == "stop":
                colab.start(colab.stop)
            elif action == "refresh-models":
                colab.start(colab.refresh_models)
            elif action == "run":
                job, media = prepare_job(data, colab.remote_models)
                colab.start(colab.run, gpu, job, media)
        return web.json_response(colab.state(), status=202)
    except ValueError as error:
        return web.json_response({"error": str(error)}, status=400)
    except (URLError, TimeoutError):
        return web.json_response({"error": "Could not read the model page. Check access and try again."}, status=502)
    except (OSError, KeyError, TypeError, AttributeError):
        return web.json_response({"error": "Could not process the Colab request."}, status=400)
