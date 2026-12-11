"""Multi-provider LLM client using Python standard library HTTP."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any

from omniai.config import Config


class ProviderError(RuntimeError):
    """Raised when an LLM provider returns an HTTP or payload error."""


@dataclass
class ToolCall:
    """Normalized tool invocation emitted by an LLM provider."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}


@dataclass
class LLMResponse:
    """Normalized response from any configured LLM provider."""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    provider: str = ""
    model: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: int = 90,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    request = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            raw_text = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw_text) if raw_text else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise ProviderError(f"HTTP {exc.code} from {url}: {detail[:600]}") from exc
    except urllib.error.URLError as exc:
        raise ProviderError(f"Network error contacting {url}: {exc.reason}") from exc
    except json.JSONDecodeError as exc:
        raise ProviderError(f"Invalid JSON returned from {url}: {exc}") from exc


def _safe_json_loads(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {"raw": str(raw)}


class LLMRouter:
    """Routes chat + tool-calling requests to Gemini, OpenAI, Anthropic, Ollama, or Demo."""

    def __init__(self, config: Config) -> None:
        self.config = config

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        system_prompt: str = "",
        provider_override: str | None = None,
        model_override: str | None = None,
    ) -> LLMResponse:
        provider = (provider_override or self.config.resolve_provider()).lower()
        model = model_override or self.config.resolve_model(provider)
        tool_schemas = tools or []

        dispatch = {
            "gemini": self._call_gemini,
            "openai": self._call_openai,
            "anthropic": self._call_anthropic,
            "ollama": self._call_ollama,
            "demo": self._call_demo,
        }
        handler = dispatch.get(provider)
        if handler is None:
            raise ProviderError(f"Unsupported provider: {provider}")
        return handler(messages=messages, tools=tool_schemas, system_prompt=system_prompt, model=model)

    # ── Google Gemini ────────────────────────────────────────────────────

    def _call_gemini(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str,
        model: str,
    ) -> LLMResponse:
        if not self.config.gemini_api_key:
            raise ProviderError("GEMINI_API_KEY is not configured. Add it in Settings or .env.")

        contents: list[dict[str, Any]] = []
        pending_tool_parts: list[dict[str, Any]] = []

        def flush_tool_parts() -> None:
            nonlocal pending_tool_parts
            if pending_tool_parts:
                contents.append({"role": "user", "parts": pending_tool_parts})
                pending_tool_parts = []

        for msg in messages:
            role = msg.get("role", "user")
            if role == "tool":
                pending_tool_parts.append(
                    {
                        "functionResponse": {
                            "name": msg.get("tool_name") or msg.get("name") or "tool",
                            "response": {"result": msg.get("content", "")},
                        }
                    }
                )
                continue

            flush_tool_parts()
            parts: list[dict[str, Any]] = []
            text = msg.get("content") or ""
            if text:
                parts.append({"text": text})
            for call in msg.get("tool_calls") or []:
                parts.append(
                    {
                        "functionCall": {
                            "name": call["name"],
                            "args": call.get("arguments") or {},
                        }
                    }
                )
            if not parts:
                parts.append({"text": ""})
            gemini_role = "model" if role == "assistant" else "user"
            contents.append({"role": gemini_role, "parts": parts})

        flush_tool_parts()

        payload: dict[str, Any] = {"contents": contents}
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t["name"],
                            "description": t["description"],
                            "parameters": _sanitize_gemini_schema(t["parameters"]),
                        }
                        for t in tools
                    ]
                }
            ]

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            f"?key={self.config.gemini_api_key}"
        )
        data = _http_post_json(url, payload)
        candidates = data.get("candidates") or []
        if not candidates:
            raise ProviderError(f"Gemini returned no candidates: {json.dumps(data)[:400]}")

        parts = candidates[0].get("content", {}).get("parts", [])
        text_chunks: list[str] = []
        calls: list[ToolCall] = []
        for part in parts:
            if "text" in part:
                text_chunks.append(part["text"])
            elif "functionCall" in part:
                fc = part["functionCall"]
                calls.append(
                    ToolCall(
                        id=f"call_{uuid.uuid4().hex[:10]}",
                        name=fc.get("name", ""),
                        arguments=_safe_json_loads(fc.get("args")),
                    )
                )

        return LLMResponse(
            content="\n".join(text_chunks).strip(),
            tool_calls=calls,
            provider="gemini",
            model=model,
            raw=data,
        )

    # ── OpenAI & OpenAI-Compatible ───────────────────────────────────────

    def _call_openai(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str,
        model: str,
    ) -> LLMResponse:
        if not self.config.openai_api_key:
            raise ProviderError("OPENAI_API_KEY is not configured. Add it in Settings or .env.")

        oai_messages: list[dict[str, Any]] = []
        if system_prompt:
            oai_messages.append({"role": "system", "content": system_prompt})

        for msg in messages:
            role = msg.get("role", "user")
            if role == "tool":
                oai_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.get("tool_call_id") or "call_0",
                        "content": str(msg.get("content", "")),
                    }
                )
            elif role == "assistant":
                entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.get("content") or "",
                }
                if msg.get("tool_calls"):
                    entry["tool_calls"] = [
                        {
                            "id": c["id"],
                            "type": "function",
                            "function": {
                                "name": c["name"],
                                "arguments": json.dumps(c.get("arguments") or {}),
                            },
                        }
                        for c in msg["tool_calls"]
                    ]
                oai_messages.append(entry)
            else:
                oai_messages.append({"role": role, "content": str(msg.get("content", ""))})

        payload: dict[str, Any] = {"model": model, "messages": oai_messages}
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["parameters"],
                    },
                }
                for t in tools
            ]

        base = self.config.openai_base_url.rstrip("/")
        data = _http_post_json(
            f"{base}/chat/completions",
            payload,
            headers={"Authorization": f"Bearer {self.config.openai_api_key}"},
        )
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(f"OpenAI returned no choices: {json.dumps(data)[:400]}")

        message = choices[0].get("message") or {}
        calls: list[ToolCall] = []
        for raw_call in message.get("tool_calls") or []:
            fn = raw_call.get("function") or {}
            calls.append(
                ToolCall(
                    id=raw_call.get("id") or f"call_{uuid.uuid4().hex[:10]}",
                    name=fn.get("name", ""),
                    arguments=_safe_json_loads(fn.get("arguments")),
                )
            )

        return LLMResponse(
            content=(message.get("content") or "").strip(),
            tool_calls=calls,
            provider="openai",
            model=model,
            raw=data,
        )

    # ── Anthropic Claude ─────────────────────────────────────────────────

    def _call_anthropic(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str,
        model: str,
    ) -> LLMResponse:
        if not self.config.anthropic_api_key:
            raise ProviderError("ANTHROPIC_API_KEY is not configured. Add it in Settings or .env.")

        ant_messages: list[dict[str, Any]] = []
        pending_tool_results: list[dict[str, Any]] = []

        def flush_results() -> None:
            nonlocal pending_tool_results
            if pending_tool_results:
                ant_messages.append({"role": "user", "content": pending_tool_results})
                pending_tool_results = []

        for msg in messages:
            role = msg.get("role", "user")
            if role == "tool":
                pending_tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": msg.get("tool_call_id") or "call_0",
                        "content": str(msg.get("content", "")),
                    }
                )
                continue

            flush_results()
            if role == "assistant":
                blocks: list[dict[str, Any]] = []
                if msg.get("content"):
                    blocks.append({"type": "text", "text": msg["content"]})
                for call in msg.get("tool_calls") or []:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": call["id"],
                            "name": call["name"],
                            "input": call.get("arguments") or {},
                        }
                    )
                ant_messages.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
            else:
                ant_messages.append({"role": "user", "content": str(msg.get("content", ""))})

        flush_results()

        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": 4096,
            "messages": ant_messages,
        }
        if system_prompt:
            payload["system"] = system_prompt
        if tools:
            payload["tools"] = [
                {
                    "name": t["name"],
                    "description": t["description"],
                    "input_schema": t["parameters"],
                }
                for t in tools
            ]

        data = _http_post_json(
            "https://api.anthropic.com/v1/messages",
            payload,
            headers={
                "x-api-key": self.config.anthropic_api_key,
                "anthropic-version": "2023-06-01",
            },
        )
        text_chunks: list[str] = []
        calls: list[ToolCall] = []
        for block in data.get("content") or []:
            btype = block.get("type")
            if btype == "text":
                text_chunks.append(block.get("text", ""))
            elif btype == "tool_use":
                calls.append(
                    ToolCall(
                        id=block.get("id") or f"call_{uuid.uuid4().hex[:10]}",
                        name=block.get("name", ""),
                        arguments=_safe_json_loads(block.get("input")),
                    )
                )

        return LLMResponse(
            content="\n".join(text_chunks).strip(),
            tool_calls=calls,
            provider="anthropic",
            model=model,
            raw=data,
        )

    # ── Local Ollama ─────────────────────────────────────────────────────

    def _call_ollama(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str,
        model: str,
    ) -> LLMResponse:
        ol_messages: list[dict[str, Any]] = []
        if system_prompt:
            ol_messages.append({"role": "system", "content": system_prompt})

        for msg in messages:
            role = msg.get("role", "user")
            if role == "tool":
                ol_messages.append({"role": "tool", "content": str(msg.get("content", ""))})
            elif role == "assistant":
                entry: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
                if msg.get("tool_calls"):
                    entry["tool_calls"] = [
                        {
                            "function": {
                                "name": c["name"],
                                "arguments": c.get("arguments") or {},
                            }
                        }
                        for c in msg["tool_calls"]
                    ]
                ol_messages.append(entry)
            else:
                ol_messages.append({"role": role, "content": str(msg.get("content", ""))})

        payload: dict[str, Any] = {"model": model, "messages": ol_messages, "stream": False}
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["parameters"],
                    },
                }
                for t in tools
            ]

        base = self.config.ollama_base_url.rstrip("/")
        data = _http_post_json(f"{base}/api/chat", payload, timeout=180)
        message = data.get("message") or {}
        calls: list[ToolCall] = []
        for raw_call in message.get("tool_calls") or []:
            fn = raw_call.get("function") or {}
            calls.append(
                ToolCall(
                    id=f"call_{uuid.uuid4().hex[:10]}",
                    name=fn.get("name", ""),
                    arguments=_safe_json_loads(fn.get("arguments")),
                )
            )

        return LLMResponse(
            content=(message.get("content") or "").strip(),
            tool_calls=calls,
            provider="ollama",
            model=model,
            raw=data,
        )

    # ── Built-in Demo Mode (works with zero API keys) ────────────────────

    def _call_demo(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str,
        model: str,
    ) -> LLMResponse:
        del system_prompt
        last = messages[-1] if messages else {}
        if last.get("role") == "tool":
            tool_name = last.get("tool_name") or "tool"
            result_text = str(last.get("content", ""))
            return LLMResponse(
                content=(
                    f"**[Demo Mode]** Executed `{tool_name}` and got:\n\n"
                    f"```\n{result_text[:2500]}\n```\n\n"
                    "To unlock full reasoning across all tools, add a **Gemini**, **OpenAI**, "
                    "**Anthropic** API key, or switch to local **Ollama** in **Settings** (top-right) or `.env`."
                ),
                provider="demo",
                model=model,
            )

        prompt = str(last.get("content", "")).strip()
        lower = prompt.lower()
        tool_names = {t["name"] for t in tools}

        if any(k in lower for k in ("list files", "show files", "workspace", "directory")) and "list_directory" in tool_names:
            return LLMResponse(
                tool_calls=[ToolCall(id="demo_1", name="list_directory", arguments={"path": "."})],
                provider="demo",
                model=model,
            )
        if any(k in lower for k in ("system info", "os info", "pc info", "my system")) and "get_system_info" in tool_names:
            return LLMResponse(
                tool_calls=[ToolCall(id="demo_2", name="get_system_info", arguments={})],
                provider="demo",
                model=model,
            )
        if any(k in lower for k in ("list tasks", "my tasks", "todo")) and "manage_tasks" in tool_names:
            return LLMResponse(
                tool_calls=[ToolCall(id="demo_3", name="manage_tasks", arguments={"action": "list"})],
                provider="demo",
                model=model,
            )
        if any(k in lower for k in ("memories", "what do you remember")) and "list_memories" in tool_names:
            return LLMResponse(
                tool_calls=[ToolCall(id="demo_4", name="list_memories", arguments={})],
                provider="demo",
                model=model,
            )
        math_match = re.search(r"(?:calc(?:ulate)?|eval(?:uate)?)\s+([0-9+\-*/().\s]+)", lower)
        if math_match and "calculate" in tool_names:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="demo_5",
                        name="calculate",
                        arguments={"expression": math_match.group(1).strip()},
                    )
                ],
                provider="demo",
                model=model,
            )

        return LLMResponse(
            content=(
                "Hello! I'm **OmniAI**, running right now in **Demo Mode** (no API key configured yet).\n\n"
                "### Quick Ways to Activate Full Intelligence\n"
                "1. **Google Gemini** (free tier available): click **Settings** -> paste `GEMINI_API_KEY`\n"
                "2. **OpenAI / OpenRouter / Groq**: paste `OPENAI_API_KEY` (and optional `OPENAI_BASE_URL`)\n"
                "3. **Anthropic Claude**: paste `ANTHROPIC_API_KEY`\n"
                "4. **Local Ollama** (100% free & offline): select **ollama** in Settings\n\n"
                "Even in Demo Mode, try asking me:\n"
                "- `list files in workspace`\n"
                "- `show system info`\n"
                "- `list my tasks`\n"
                "- `calculate (25 * 4) + 18`"
            ),
            provider="demo",
            model=model,
        )


def _sanitize_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Ensure schema uses Gemini-compatible JSON Schema subset."""
    cleaned: dict[str, Any] = {}
    for key, val in schema.items():
        if key == "additionalProperties":
            continue
        if isinstance(val, dict):
            cleaned[key] = _sanitize_gemini_schema(val)
        elif isinstance(val, list):
            cleaned[key] = [_sanitize_gemini_schema(v) if isinstance(v, dict) else v for v in val]
        else:
            cleaned[key] = val
    return cleaned
