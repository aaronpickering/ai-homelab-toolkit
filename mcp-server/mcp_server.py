import os
import json
import requests
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

load_dotenv()

MCP_SERVER_NAME = os.getenv("MCP_SERVER_NAME", "AI-Control-Plane")
MCP_SERVER_PORT = int(os.getenv("MCP_SERVER_PORT", "9200"))

mcp = FastMCP(MCP_SERVER_NAME, host="0.0.0.0", port=MCP_SERVER_PORT)

LLAMACTL_BASE_URL = os.getenv("LLAMACTL_BASE_URL", "http://localhost:8081")
LLAMACTL_MGMT_KEY = os.getenv("LLAMACTL_MGMT_KEY")

OPENWEBUI_BASE_URL = os.getenv("OPENWEBUI_BASE_URL", "http://localhost:8080")
OPENWEBUI_API_KEY = os.getenv("OPENWEBUI_API_KEY")


def llamactl_headers():
    return {"Authorization": f"Bearer {LLAMACTL_MGMT_KEY}", "Content-Type": "application/json"}


def openwebui_headers():
    return {"Authorization": f"Bearer {OPENWEBUI_API_KEY}", "Content-Type": "application/json"}


@mcp.tool()
async def llamactl_list_instances() -> str:
    """List all Llamactl-managed llama.cpp instances, their status, model path, port, and context size."""
    r = requests.get(f"{LLAMACTL_BASE_URL}/api/v1/instances", headers=llamactl_headers(), timeout=15)
    if r.status_code != 200:
        return f"Error {r.status_code}: {r.text}"
    instances = r.json()
    lines = []
    for inst in instances:
        opts = inst.get("options", {}).get("backend_options", {})
        lines.append(
            f"{inst['name']} [{inst['status']}] - model: {opts.get('model', '?')}, "
            f"port: {opts.get('port', '?')}, ctx: {opts.get('ctx_size', '?')}"
        )
    return "\n".join(lines) or "No instances found."


@mcp.tool()
async def llamactl_get_instance(name: str) -> str:
    """
    Get the full config and status of a specific Llamactl instance.
    name: instance name (e.g. 'qwen3-14b', 'Deepseek', 'Coding', 'Vision', 'qwen3.6')
    """
    r = requests.get(f"{LLAMACTL_BASE_URL}/api/v1/instances/{name}", headers=llamactl_headers(), timeout=15)
    if r.status_code != 200:
        return f"Error {r.status_code}: {r.text}"
    return json.dumps(r.json(), indent=2)


@mcp.tool()
async def llamactl_start_instance(name: str) -> str:
    """
    Start a Llamactl-managed llama.cpp instance (loads the model onto GPU).
    name: instance name
    """
    r = requests.post(f"{LLAMACTL_BASE_URL}/api/v1/instances/{name}/start", headers=llamactl_headers(), timeout=60)
    if r.status_code not in (200, 201, 204):
        return f"Error {r.status_code}: {r.text}"
    return f"Instance '{name}' start requested."


@mcp.tool()
async def llamactl_stop_instance(name: str) -> str:
    """
    Stop a running Llamactl-managed llama.cpp instance (unloads the model, frees VRAM).
    name: instance name
    """
    r = requests.post(f"{LLAMACTL_BASE_URL}/api/v1/instances/{name}/stop", headers=llamactl_headers(), timeout=30)
    if r.status_code not in (200, 201, 204):
        return f"Error {r.status_code}: {r.text}"
    return f"Instance '{name}' stop requested."


@mcp.tool()
async def llamactl_restart_instance(name: str) -> str:
    """
    Restart a Llamactl-managed llama.cpp instance.
    name: instance name
    """
    r = requests.post(f"{LLAMACTL_BASE_URL}/api/v1/instances/{name}/restart", headers=llamactl_headers(), timeout=60)
    if r.status_code not in (200, 201, 204):
        return f"Error {r.status_code}: {r.text}"
    return f"Instance '{name}' restart requested."


@mcp.tool()
async def llamactl_get_logs(name: str, lines: int = 100) -> str:
    """
    Get recent log output from a Llamactl instance.
    name: instance name
    lines: number of lines to return (default 100)
    """
    r = requests.get(
        f"{LLAMACTL_BASE_URL}/api/v1/instances/{name}/logs",
        headers=llamactl_headers(),
        params={"lines": lines},
        timeout=15,
    )
    if r.status_code != 200:
        return f"Error {r.status_code}: {r.text}"
    return r.text


@mcp.tool()
async def llamactl_update_instance(name: str, backend_options_json: str) -> str:
    """
    Update a Llamactl instance's backend options (e.g. ctx_size, temperature, system_prompt).
    This merges into the existing backend_options - only include the keys you want to change.
    name: instance name
    backend_options_json: JSON string of the backend_options fields to update,
        e.g. '{"temperature": 0.2, "system_prompt": "Say you are unsure rather than guessing."}'
    """
    try:
        new_opts = json.loads(backend_options_json)
    except json.JSONDecodeError as e:
        return f"Invalid JSON: {e}"

    get_r = requests.get(f"{LLAMACTL_BASE_URL}/api/v1/instances/{name}", headers=llamactl_headers(), timeout=15)
    if get_r.status_code != 200:
        return f"Error fetching current config {get_r.status_code}: {get_r.text}"
    current = get_r.json()
    current_opts = current.get("options", {})
    current_backend_opts = current_opts.get("backend_options", {})
    current_backend_opts.update(new_opts)
    current_opts["backend_options"] = current_backend_opts

    r = requests.put(
        f"{LLAMACTL_BASE_URL}/api/v1/instances/{name}",
        headers=llamactl_headers(),
        json=current_opts,
        timeout=30,
    )
    if r.status_code not in (200, 201, 204):
        return f"Error {r.status_code}: {r.text}"
    return f"Instance '{name}' updated. New backend_options: {json.dumps(current_backend_opts)}"


@mcp.tool()
async def llama_chat(instance: str, prompt: str, system_prompt: str = None,
                      temperature: float = None, max_tokens: int = 512) -> str:
    """
    Send a prompt directly to a specific llama.cpp instance and get a completion.
    Starts the instance first if it isn't already running (on-demand instances
    take a few seconds to load the model onto GPU).
    instance: instance name (e.g. 'Deepseek', 'Coding', 'qwen3-14b')
    prompt: the user prompt to send
    system_prompt: optional system message to prepend
    temperature: optional sampling temperature override for this request
    max_tokens: max tokens to generate (default 512)
    """
    get_r = requests.get(f"{LLAMACTL_BASE_URL}/api/v1/instances/{instance}", headers=llamactl_headers(), timeout=15)
    if get_r.status_code != 200:
        return f"Error fetching instance {get_r.status_code}: {get_r.text}"
    inst = get_r.json()
    opts = inst.get("options", {}).get("backend_options", {})
    port = opts.get("port")
    api_key = opts.get("api_key")
    if not port:
        return f"Instance '{instance}' has no port configured."

    if inst.get("status") != "running":
        start_r = requests.post(f"{LLAMACTL_BASE_URL}/api/v1/instances/{instance}/start",
                                 headers=llamactl_headers(), timeout=60)
        if start_r.status_code not in (200, 201, 204):
            return f"Error starting instance {start_r.status_code}: {start_r.text}"

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {"messages": messages, "max_tokens": max_tokens}
    if temperature is not None:
        payload["temperature"] = temperature

    try:
        r = requests.post(
            f"http://localhost:{port}/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=120,
        )
    except requests.exceptions.RequestException as e:
        return f"Request failed (instance may still be loading - try again in a few seconds): {e}"

    if r.status_code != 200:
        return f"Error {r.status_code}: {r.text}"
    data = r.json()
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        return json.dumps(data, indent=2)


@mcp.tool()
async def openwebui_list_models() -> str:
    """List all models available in Open WebUI."""
    if not OPENWEBUI_API_KEY:
        return "OPENWEBUI_API_KEY not configured. Generate one in Open WebUI: Settings > Account > API Keys."
    r = requests.get(f"{OPENWEBUI_BASE_URL}/api/models", headers=openwebui_headers(), timeout=15)
    if r.status_code != 200:
        return f"Error {r.status_code}: {r.text}"
    data = r.json().get("data", [])
    return "\n".join(m.get("id", "?") for m in data) or "No models found."


@mcp.tool()
async def openwebui_chat(model: str, prompt: str, system_prompt: str = None) -> str:
    """
    Send a prompt to Open WebUI's OpenAI-compatible chat completions endpoint.
    model: model id as listed by openwebui_list_models
    prompt: the user prompt to send
    system_prompt: optional system message to prepend
    """
    if not OPENWEBUI_API_KEY:
        return "OPENWEBUI_API_KEY not configured. Generate one in Open WebUI: Settings > Account > API Keys."
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    r = requests.post(
        f"{OPENWEBUI_BASE_URL}/api/chat/completions",
        headers=openwebui_headers(),
        json={"model": model, "messages": messages},
        timeout=120,
    )
    if r.status_code != 200:
        return f"Error {r.status_code}: {r.text}"
    data = r.json()
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        return json.dumps(data, indent=2)


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
