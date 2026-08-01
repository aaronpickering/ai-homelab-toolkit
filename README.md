# AI Homelab Toolkit

Two small, independent tools for a local LLM homelab running
[Llamactl](https://github.com/lordmathis/llamactl) and
[Open WebUI](https://github.com/open-webui/open-webui):

1. **`mcp-server/`** — a standalone MCP (Model Context Protocol) server
   giving an LLM client (e.g. Claude) direct tool access to manage
   Llamactl instances, run inference directly against any managed
   llama.cpp model, and query Open WebUI.
2. **`openwebui-pipe/`** — an Open WebUI "Pipe" function that routes
   requests between multiple local models by keyword (vision / reasoning
   / general), hardened against a specific failure mode: small local
   models confidently fabricating plausible-sounding but false facts
   (API endpoints, product names, schema details) instead of admitting
   uncertainty.

## mcp-server

Exposes 9 tools over MCP: list/start/stop/restart/get-config/get-logs for
Llamactl instances, direct chat completion against any instance, and
listing models / chatting via Open WebUI.

### Setup

```bash
cd mcp-server
cp .env.example .env
# edit .env with your real Llamactl management key and Open WebUI API key
docker build -t your-mcp-server .
docker run -d --name your-mcp-server --network host --restart unless-stopped \
  --env-file .env your-mcp-server
```

Point your MCP client at `http://<host>:9200/mcp` (streamable-http
transport). If exposing this publicly, put it behind your own
authentication (e.g. a Cloudflare Tunnel + Access policy) — this server
has no built-in auth of its own.

## openwebui-pipe

A single Python file you paste into Open WebUI's Admin Panel -> Functions
-> Create Function (type: Pipe). After installing, set your real
`LLAMACTL_API_KEY` and `TAVILY_API_KEY` via the pipe's own Valves
configuration in the UI — do not hardcode them into the file.

### What it actually solves

Small local models will confidently invent specific-sounding facts
(a plausible but entirely fake API endpoint, for example) rather than
saying "I don't know." This pipe addresses that two ways:

- A system prompt explicitly instructing the model to admit uncertainty
  rather than guess, injected automatically if the caller hasn't already
  supplied a system message.
- Automatic web search grounding (via [Tavily](https://tavily.com)) for
  any question that looks like it needs a specific, verifiable fact
  (contains words like api/endpoint/docs/schema/spec), so the model has
  real search results to work from instead of just its training data.

Routing itself is simple keyword matching across three categories
(coding/reasoning-and-verification/general) — swap `VISION_MODEL`,
`REASONING_MODEL`, and `GENERAL_MODEL` in the Valves for whatever your
own Llamactl instance names are.

## License

MIT — see `LICENSE`.
