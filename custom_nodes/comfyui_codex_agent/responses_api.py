"""User-configured Responses API backends for the Agent extension."""

import ipaddress
import json
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.parse import urlsplit
from uuid import uuid4

import aiohttp
from yarl import URL

import folder_paths


PROFILE_ID = re.compile(r"[a-f0-9]{32}")
MODEL_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,127}")
EFFORT = re.compile(r"[a-z][a-z0-9_-]{0,31}")


class ResponsesError(Exception):
    pass


def profile_path():
    return Path(folder_paths.get_system_user_directory("responses_agent")) / "profiles.json"


def load_profiles():
    try:
        return json.loads(profile_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def write_profiles(profiles):
    path = profile_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(profiles, file, ensure_ascii=False)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def public_profiles(profiles):
    return [
        {**{key: value for key, value in profile.items() if key != "apiKey"}, "hasKey": bool(profile["apiKey"])}
        for profile in profiles.values()
    ]


def normalize_base_url(value):
    if not isinstance(value, str) or len(value) > 2048 or any(char.isspace() for char in value.strip()):
        raise ResponsesError("请输入有效的 Responses API 基础地址。")
    value = value.strip().rstrip("/")
    try:
        url = urlsplit(value)
        host = url.hostname
        port = url.port
    except ValueError:
        raise ResponsesError("请输入有效的 Responses API 基础地址。") from None
    if not host or url.username is not None or url.password is not None or url.query or url.fragment or port == 0 or "\\" in value:
        raise ResponsesError("基础地址不能包含凭据、查询参数或片段。")
    loopback = host == "localhost"
    try:
        loopback = loopback or ipaddress.ip_address(host).is_loopback
    except ValueError:
        pass
    if url.scheme != "https" and not (url.scheme == "http" and loopback):
        raise ResponsesError("请使用 HTTPS，或使用本机回环地址的 HTTP 服务。")
    return str(URL(value.removesuffix("/responses")))


def endpoint_credentials(data, saved):
    base_url = normalize_base_url(data.get("baseURL"))
    if saved.get("apiKey") and "apiKey" not in data:
        if URL(saved["baseURL"]).origin() != URL(base_url).origin():
            raise ResponsesError("更换服务域名或端口时，请重新输入密钥或移除已保存的密钥。")
    key = data.get("apiKey", saved.get("apiKey", ""))
    if not isinstance(key, str) or len(key) > 4096 or any(not 32 <= ord(char) <= 126 for char in key):
        raise ResponsesError("API 密钥的格式无效。")
    return base_url, key.strip()


async def list_models(data):
    profile_id = data.get("id")
    saved = {}
    if profile_id is not None:
        if not isinstance(profile_id, str) or not PROFILE_ID.fullmatch(profile_id):
            raise ResponsesError("无效的 Responses API 来源。")
        saved = load_profiles().get(profile_id)
        if saved is None:
            raise ResponsesError("这个 Responses API 来源已不存在。")
    base_url, key = endpoint_credentials(data, saved)
    headers = {"Accept": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20)) as session:
            async with session.get(base_url + "/models", headers=headers, allow_redirects=False) as response:
                if response.status != 200:
                    raise ResponsesError(f"模型列表接口返回 HTTP {response.status}。请检查地址、密钥或手动添加模型。")
                body = bytearray()
                async for chunk in response.content.iter_chunked(64 * 1024):
                    body.extend(chunk)
                    if len(body) > 4 * 1024 * 1024:
                        raise ResponsesError("模型列表过大，请手动添加模型。")
                payload = json.loads(body)
    except (TimeoutError, aiohttp.ClientError, ValueError, RecursionError):
        raise ResponsesError("无法读取模型列表。请检查地址或手动添加模型。") from None
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ResponsesError("模型列表格式无效。请手动添加模型。")
    return sorted({
        model["id"] for model in payload["data"]
        if isinstance(model, dict)
        and isinstance(model.get("id"), str)
        and MODEL_ID.fullmatch(model["id"])
    }, key=lambda model: (model.casefold(), model))


def save_profile(profiles, data):
    profile_id = data.get("id")
    if profile_id is None:
        profile_id = uuid4().hex
    elif not isinstance(profile_id, str) or not PROFILE_ID.fullmatch(profile_id) or profile_id not in profiles:
        raise ResponsesError("这个 Responses API 来源已不存在。")
    name = data.get("name")
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 80:
        raise ResponsesError("请输入 1 到 80 个字符的来源名称。")
    models = data.get("models")
    if not isinstance(models, list) or not 1 <= len(models) <= 30:
        raise ResponsesError("每个来源需要配置 1 到 30 个模型。")
    validated = {}
    for model in models:
        if not isinstance(model, dict):
            raise ResponsesError("模型配置无效。")
        model_id = model.get("id")
        if not isinstance(model_id, str) or not MODEL_ID.fullmatch(model_id) or model_id in validated:
            raise ResponsesError("请输入有效且不重复的模型 ID。")
        efforts = model.get("efforts", [])
        if not isinstance(efforts, list) or len(efforts) > 12 or any(
            not isinstance(effort, str) or not EFFORT.fullmatch(effort) for effort in efforts
        ) or len(set(efforts)) != len(efforts):
            raise ResponsesError("请输入有效且不重复的思考档位。")
        default = model.get("defaultEffort")
        if default is not None and default not in efforts:
            raise ResponsesError("默认思考档位必须出现在该模型的档位列表中。")
        validated[model_id] = {"id": model_id, "label": model_id, "efforts": efforts, "defaultEffort": default}
    base_url, key = endpoint_credentials(data, profiles.get(profile_id, {}))
    profiles[profile_id] = {
        "id": profile_id, "name": name.strip(), "baseURL": base_url,
        "apiKey": key, "models": list(validated.values()),
    }
    write_profiles(profiles)


def request_profile(source, model_id, effort):
    profile = load_profiles().get(source)
    if profile is None:
        raise ResponsesError("这个 Responses API 来源已不存在。")
    model = next((model for model in profile["models"] if model["id"] == model_id), None)
    if model is None:
        raise ResponsesError("该模型未在这个 Responses API 来源中配置。")
    if effort is not None and effort not in model["efforts"]:
        raise ResponsesError("该模型未配置此思考档位。")
    return profile


async def response_events(response):
    lines = []
    async for raw in response.content:
        line = raw.rstrip(b"\r\n")
        if line.startswith(b"data:"):
            lines.append(line[5:].lstrip(b" "))
        elif not line and lines:
            payload = b"\n".join(lines)
            lines.clear()
            if payload != b"[DONE]":
                yield json.loads(payload)


async def stream_response(session, url, headers, payload, emit, text_ids):
    async with session.post(url, headers=headers, json=payload, allow_redirects=False) as response:
        if response.status != 200:
            raise ResponsesError(f"Responses API 返回 HTTP {response.status}。请检查地址、密钥和模型。")
        if response.content_type != "text/event-stream":
            raise ResponsesError("该地址未返回 Responses API 事件流。")
        async for event in response_events(response):
            kind = event.get("type", "")
            if kind in ("response.output_text.delta", "response.output_text.done", "response.refusal.delta", "response.refusal.done"):
                key = (event["item_id"], event.get("content_index", 0), kind.startswith("response.refusal"))
                if key not in text_ids:
                    text_ids[key] = f"responses-text-{len(text_ids)}"
                completed = kind.endswith(".done")
                value = event.get("delta") if not completed else event.get("text", event.get("refusal"))
                if isinstance(value, str):
                    await emit({"type": "text_done" if completed else "text_delta", "id": text_ids[key], "text": value})
            elif kind == "response.completed":
                return event["response"].get("output", [])
            elif kind in ("error", "response.failed", "response.incomplete"):
                raise ResponsesError("Responses API 未完成回复。请检查模型、配额或思考档位。")
    raise ResponsesError("Responses API 回复意外中断。")


async def run_responses(profile, context, instructions, tools, execute_tool, emit):
    conversation = {"messages": context["messages"], "current_workflow": context["workflow"]}
    inputs = [{"role": "user", "content": json.dumps(conversation, ensure_ascii=False)}]
    payload = {
        "model": context["model"],
        "instructions": instructions,
        "input": inputs,
        "stream": True,
        "store": False,
        "include": ["reasoning.encrypted_content"],
        "tools": [
            {"type": "function", "name": tool["name"], "description": tool["description"],
             "parameters": tool["inputSchema"], "strict": True}
            for tool in tools
        ],
    }
    if context["reasoning_effort"]:
        payload["reasoning"] = {"effort": context["reasoning_effort"]}
    headers = {"Accept": "text/event-stream"}
    if profile["apiKey"]:
        headers["Authorization"] = f"Bearer {profile['apiKey']}"
    url = profile["baseURL"] + "/responses"
    draft = None
    text_ids = {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=160)) as session:
        for _ in range(8):
            output = await stream_response(session, url, headers, payload, emit, text_ids)
            calls = [item for item in output if item.get("type") == "function_call"]
            if not calls:
                await emit({"type": "done", "workflow": draft})
                return
            inputs.extend(output)
            for call in calls:
                name, call_id = call["name"], call["call_id"]
                try:
                    arguments = json.loads(call["arguments"])
                except (ValueError, RecursionError):
                    arguments = None
                event = {"type": "tool", "id": f"responses-tool-{call_id}", "name": name}
                if name == "inspect_comfy_node" and isinstance(arguments, dict) and isinstance(arguments.get("node"), str):
                    event["detail"] = arguments["node"][:128]
                await emit({**event, "state": "running"})
                started = time.monotonic()
                ok, result, workflow = await execute_tool(name, arguments)
                if workflow is not None:
                    draft = workflow
                inputs.append({"type": "function_call_output", "call_id": call_id, "output": result})
                await emit({**event, "state": "completed" if ok else "failed",
                            "durationMs": round((time.monotonic() - started) * 1000)})
    raise ResponsesError("本次回复超过了工具调用轮数限制。")
