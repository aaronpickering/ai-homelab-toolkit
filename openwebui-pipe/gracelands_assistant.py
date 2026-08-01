"""
title: Gracelands Assistant
author: Aaron Pickering
description: Orchestrator that routes to Vision, Reasoning/Coding, or General models, each pinned to its own GPU
version: 2.1.0
"""

from pydantic import BaseModel
from typing import Optional, Generator, Iterator
import requests
import json


SYSTEM_PROMPT = (
    "If you are not certain of a specific fact - an exact API endpoint, product name, "
    "version number, schema, or similar detail you cannot verify - say so explicitly "
    "rather than producing a plausible-sounding guess. It is always better to say you "
    "are unsure or to suggest checking the real documentation than to state a fabricated "
    "detail as if it were fact. If web search results are provided below, use them as "
    "your primary source and cite them; do not contradict them with a guess."
)

CODING_KEYWORDS = [
    "code", "script", "function", "python", "bash", "program",
    "debug", "error", "class", "import", "def ", "algorithm",
    "write me a", "implement", "syntax",
]

REASONING_KEYWORDS = [
    "why", "explain", "reason", "analyse", "analyze", "compare",
    "should i", "what would happen", "pros and cons", "think through",
    "step by step", "logical", "complex", "difficult", "solve",
]

VERIFY_KEYWORDS = [
    "api", "endpoint", "documentation", "docs", "schema", "sdk",
    "specification", "spec", "integration", "search", "find",
    "look up", "look this up",
]


class Pipe:
    class Valves(BaseModel):
        # All values below are placeholders. Set your real values via the
        # Valves UI in Open WebUI's Admin Panel -> Functions -> (this pipe)
        # -> Configure. Do not hardcode real keys into this file.
        LLAMACTL_BASE_URL: str = "http://localhost:8081/v1"
        LLAMACTL_API_KEY: str = "REPLACE_WITH_YOUR_LLAMACTL_API_KEY"
        VISION_MODEL: str = "Vision"
        REASONING_MODEL: str = "Deepseek"
        GENERAL_MODEL: str = "General"
        TAVILY_API_KEY: str = "REPLACE_WITH_YOUR_TAVILY_API_KEY"
        TAVILY_MAX_RESULTS: int = 5

    def __init__(self):
        self.valves = self.Valves()

    def _web_search(self, query: str) -> str:
        try:
            r = requests.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": self.valves.TAVILY_API_KEY,
                    "query": query,
                    "max_results": self.valves.TAVILY_MAX_RESULTS,
                    "include_answer": False,
                },
                timeout=20,
            )
            r.raise_for_status()
            data = r.json()
            results = data.get("results", [])
            if not results:
                return ""
            parts = []
            for i, res in enumerate(results, start=1):
                title = res.get("title", "")
                url = res.get("url", "")
                content = (res.get("content", "") or "")[:1000]
                parts.append(f"[{i}] {title}\nURL: {url}\n{content}")
            return "\n\n".join(parts)
        except Exception as e:
            return f"(web search failed: {e})"

    def pipe(self, body: dict) -> Iterator[str]:
        messages = body.get("messages", [])

        has_image = False
        last_message = messages[-1] if messages else {}
        if isinstance(last_message.get("content"), list):
            for part in last_message["content"]:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    has_image = True
                    break

        user_text = ""
        if isinstance(last_message.get("content"), str):
            user_text = last_message["content"].lower()
        elif isinstance(last_message.get("content"), list):
            for part in last_message["content"]:
                if isinstance(part, dict) and part.get("type") == "text":
                    user_text = part.get("text", "").lower()
                    break

        is_coding = any(kw in user_text for kw in CODING_KEYWORDS)
        is_reasoning = any(kw in user_text for kw in REASONING_KEYWORDS)
        is_verify = any(kw in user_text for kw in VERIFY_KEYWORDS)

        if has_image:
            model = self.valves.VISION_MODEL
            routing_note = "\U0001f50d *Routing to Vision model*\n\n"
        elif is_coding or is_reasoning or is_verify:
            model = self.valves.REASONING_MODEL
            routing_note = "\U0001f9e0 *Routing to Reasoning model*\n\n"
        else:
            model = self.valves.GENERAL_MODEL
            routing_note = "\U0001f4ac *Routing to General model*\n\n"

        yield routing_note

        # Only search when the question needs an external, verifiable fact
        # (api/docs/schema/endpoint-style, or an explicit search phrase) - not
        # for plain coding/algorithm questions or general reasoning, which don't
        # benefit from it and would just burn Tavily quota for no gain.
        phrase_trigger = any(
            kw in user_text
            for kw in ["search the internet", "search the web", "look this up", "google this"]
        )
        web_search_requested = (is_verify or phrase_trigger) and not has_image

        if web_search_requested and user_text:
            yield "\U0001f310 *Searching the web...*\n\n"
            query = last_message.get("content") if isinstance(last_message.get("content"), str) else user_text
            search_results = self._web_search(query)
            if search_results and not search_results.startswith("(web search failed"):
                messages = messages + [
                    {
                        "role": "system",
                        "content": f"Web search results for the user's query:\n\n{search_results}\n\nUse these results as your primary source. Cite them by number like [1] where relevant.",
                    }
                ]
            elif search_results:
                yield f"_{search_results}_\n\n"

        has_system_message = any(m.get("role") == "system" for m in messages)
        if not has_system_message:
            messages = [{"role": "system", "content": SYSTEM_PROMPT}] + messages

        headers = {
            "Authorization": f"Bearer {self.valves.LLAMACTL_API_KEY}",
            "Content-Type": "application/json",
        }

        payload = {**body, "messages": messages, "model": model, "stream": True}

        response = requests.post(
            f"{self.valves.LLAMACTL_BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
            stream=True,
        )

        for line in response.iter_lines():
            if line:
                line = line.decode("utf-8")
                if line.startswith("data: "):
                    line = line[6:]
                if line == "[DONE]":
                    break
                try:
                    chunk = json.loads(line)
                    delta = chunk["choices"][0]["delta"]
                    if "content" in delta and delta["content"]:
                        yield delta["content"]
                except Exception:
                    continue
