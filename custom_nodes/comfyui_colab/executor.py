import asyncio
import json
import math
import sys
import time
from pathlib import Path


class ExecutionEvents:
    client_id = None
    last_node_id = None
    sockets_metadata = {}

    def __init__(self, asset_manager, node_replace_manager):
        self.asset_manager = asset_manager
        self.node_replace_manager = node_replace_manager
        self.prompt = {}
        self.last_progress = 0.0

    def send_sync(self, event, data, sid=None):
        if event == "executing" and data.get("node") is not None:
            self.progress(data["node"])

    def progress(self, node_id, completed=None, total=None):
        completed = completed if completed is not None and math.isfinite(completed) and completed >= 0 else None
        total = total if total is not None and math.isfinite(total) and total > 0 else None
        now = time.monotonic()
        if completed is not None and completed != total and now - self.last_progress < 0.25:
            return
        self.last_progress = now
        node = self.prompt.get(str(node_id), {})
        label = node.get("_meta", {}).get("title") or node.get("class_type") or str(node_id)
        print("COMFY_COLAB_PROGRESS: " + json.dumps({
            "kind": "node", "name": label, "nodeId": str(node_id),
            "completed": completed, "total": total,
        }), flush=True)

    def send_progress_text(self, text, node_id):
        print(text, flush=True)


async def execute_graph(config):
    sys.path.insert(0, config["repo"])
    from comfy.options import enable_args_parsing

    work = Path(config["work"])
    sys.argv = [
        sys.argv[0], "--disable-assets", "--disable-all-custom-nodes",
        "--disable-partner-nodes",
    ]
    enable_args_parsing()

    import execution
    import folder_paths
    import nodes
    from app.assets.manager import NoAssets
    from app.node_replace_manager import NodeReplaceManager
    from comfy.cli_args import args
    from comfy.utils import set_progress_bar_global_hook
    from comfy_execution.utils import get_executing_context
    from server import PromptServer

    folder_paths.set_input_directory(str(work / "input"))
    folder_paths.set_output_directory(str(work / "output"))
    folder_paths.set_temp_directory(str(work / "temp"))
    user = work / "user"
    user.mkdir()
    folder_paths.set_user_directory(str(user))

    for directory, paths in config["modelPaths"].items():
        if directory in folder_paths.folder_names_and_paths:
            original, extensions = folder_paths.folder_names_and_paths[directory]
            folder_paths.folder_names_and_paths[directory] = (list(dict.fromkeys(paths + original)), extensions)

    events = ExecutionEvents(NoAssets(args), NodeReplaceManager())
    PromptServer.instance = events
    await nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False)

    job = config["job"]
    prompt = job["prompt"]
    events.node_replace_manager.apply_replacements(prompt)
    events.prompt = prompt

    def on_step(value, total, preview_image, prompt_id=None, node_id=None):
        context = get_executing_context()
        active_node = node_id or (context.node_id if context else events.last_node_id)
        if active_node is not None:
            events.progress(active_node, value, total)

    set_progress_bar_global_hook(on_step)
    valid, error, outputs, node_errors = await execution.validate_prompt(job["id"], prompt, None)
    if not valid or node_errors:
        raise RuntimeError(f"Workflow validation failed: {node_errors or error}")

    executor = execution.PromptExecutor(
        events, cache_type=execution.CacheType.CLASSIC,
        cache_args={"ram": 0, "ram_inactive": 0}, asset_manager=events.asset_manager,
    )
    print("Running workflow", flush=True)
    await executor.execute_async(
        prompt, job["id"], {"client_id": "colab", "extra_pnginfo": {"workflow": job["workflow"]}}, outputs,
    )
    if not executor.success:
        errors = [
            f"{detail.get('node_type')}: {detail.get('exception_message')}"
            for action, detail in executor.status_messages if action == "execution_error"
        ]
        raise RuntimeError("Workflow failed. " + " ".join(errors))
    return executor.history_result["outputs"]


if __name__ == "__main__":
    config = json.loads(Path(sys.argv[1]).read_text())
    try:
        results = asyncio.run(execute_graph(config))
        (Path(config["work"]) / "outputs.json").write_text(json.dumps(results, ensure_ascii=False))
    except Exception as error:
        print("COMFY_COLAB_ERROR: " + str(error).replace("\n", " ")[:1500], flush=True)
        raise
