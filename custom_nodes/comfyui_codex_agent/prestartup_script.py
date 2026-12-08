from pathlib import Path

from comfy.cli_args import DEFAULT_VERSION_STRING, args
import folder_paths


frontend = Path(folder_paths.__file__).resolve().parents[1] / "ComfyUI_frontend" / "dist"
if not args.front_end_root and args.front_end_version == DEFAULT_VERSION_STRING and (frontend / "index.html").is_file():
    args.front_end_root = str(frontend)
