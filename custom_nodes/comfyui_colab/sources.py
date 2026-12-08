import hashlib
import json
import os
import re
import urllib.request
from pathlib import PurePosixPath
from urllib.parse import parse_qs, quote, unquote, urlsplit

MODEL_EXTENSIONS = {".safetensors", ".ckpt", ".gguf", ".pt", ".pth", ".bin", ".onnx", ".sft", ".pkl", ".yaml", ".yml"}
REPO_NAME = r"[A-Za-z0-9_][A-Za-z0-9_.-]*"
SHA256 = re.compile(r"[0-9a-fA-F]{64}")


def relative_path(value):
    if not isinstance(value, str):
        raise ValueError("A relative filename is required.")
    name = value.replace("\\", "/")
    if any(part in ("", ".", "..") for part in name.split("/")) or ":" in name or any(ord(c) < 32 for c in name):
        raise ValueError("Invalid relative filename.")
    return name


def fetch_json(url):
    request = urllib.request.Request(url, headers={"User-Agent": "ComfyUI-Colab", "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.load(response)


def lookup_source(url):
    if not isinstance(url, str):
        raise ValueError("Enter a Hugging Face repository or Civitai model page URL.")
    parsed = urlsplit(url.strip())
    if parsed.scheme != "https":
        raise ValueError("Use an HTTPS model page URL.")

    hf_repo = re.fullmatch(fr"/({REPO_NAME}/{REPO_NAME})(?:/tree/([^/]+))?/?", parsed.path)
    if parsed.netloc == "huggingface.co" and hf_repo:
        repo, revision = hf_repo.groups()
        api = f"https://huggingface.co/api/models/{repo}"
        if revision:
            api += "/revision/" + quote(unquote(revision), safe="")
        data = fetch_json(api + "?blobs=true")
        commit = data["sha"]
        if not re.fullmatch(r"[a-f0-9]{40}", commit):
            raise ValueError("Could not resolve the Hugging Face revision.")
        source = f"https://huggingface.co/{repo}" + (("/tree/" + quote(revision, safe="%")) if revision else "")
        files = []
        for item in data.get("siblings", []):
            name = item["rfilename"]
            if PurePosixPath(name).suffix.lower() not in MODEL_EXTENSIONS:
                continue
            entry = {"file": name, "url": f"https://huggingface.co/{repo}/resolve/{commit}/" + quote(name)}
            digest = (item.get("lfs") or {}).get("sha256", "")
            if SHA256.fullmatch(digest):
                entry["sha256"] = digest.lower()
            elif not item.get("lfs") and re.fullmatch(r"[a-f0-9]{40}", item.get("blobId", "")):
                entry["gitBlob"] = item["blobId"]
            files.append(entry)
        return {"source": source, "files": files}

    civitai_model = re.fullmatch(r"/models/(\d+)(?:/[^/]+)?/?", parsed.path)
    if parsed.netloc in {"civitai.com", "www.civitai.com", "civitai.red"} and civitai_model:
        model_id = civitai_model[1]
        data = fetch_json(f"https://civitai.com/api/v1/models/{model_id}")
        version_id = parse_qs(parsed.query).get("modelVersionId", [None])[0]
        versions = data.get("modelVersions", [])
        version = next((v for v in versions if version_id in (None, str(v["id"]))), None)
        if version is None:
            raise ValueError("The Civitai model version was not found.")
        files = []
        for item in version.get("files", []):
            name = item["name"]
            if PurePosixPath(name).suffix.lower() not in MODEL_EXTENSIONS:
                continue
            download = urlsplit(item["downloadUrl"])
            if download.netloc != "civitai.com" or download.scheme != "https":
                continue
            entry = {"file": name, "url": item["downloadUrl"]}
            digest = item.get("hashes", {}).get("SHA256", "")
            if SHA256.fullmatch(digest):
                entry["sha256"] = digest.lower()
            files.append(entry)
        return {
            "source": f"https://civitai.com/models/{model_id}?modelVersionId={version['id']}",
            "files": files,
        }

    raise ValueError("Enter a Hugging Face repository or Civitai model page URL.")


def read_registry(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def verify_local(path, artifact):
    expected_sha = artifact.get("sha256")
    expected_git = artifact.get("gitBlob")
    if not (expected_sha or expected_git):
        raise ValueError("The model source does not publish a checksum for this file.")
    sha = hashlib.sha256()
    git = hashlib.sha1(usedforsecurity=False) if expected_git else None
    with open(path, "rb") as stream:
        before = os.fstat(stream.fileno())
        if git:
            git.update(f"blob {before.st_size}\0".encode())
        while chunk := stream.read(4 * 1024**2):
            sha.update(chunk)
            if git:
                git.update(chunk)
        after = os.stat(path)
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError("The local model changed during verification. Try again.")
    digest = sha.hexdigest()
    if (expected_sha and digest != expected_sha) or (git and git.hexdigest() != expected_git):
        raise ValueError("Checksum mismatch. This source file does not match the local model.")
    return {"sha256": digest, "verified": True}


def save_source(path, directory, name, source, file, local):
    result = lookup_source(source)
    match = next((entry for entry in result["files"] if entry["file"] == file), None)
    if match is None:
        raise ValueError("The selected file no longer appears at this model source.")
    verification = verify_local(local, match) if local else {}
    entry = {**match, **verification, "source": result["source"], "directory": directory, "name": name}
    registry = read_registry(path)
    registry[f"{directory}/{name}"] = entry
    temporary = path.with_suffix(".tmp")
    with open(temporary, "w", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        json.dump(registry, stream, ensure_ascii=False, indent=2)
    temporary.replace(path)
    return entry
