"""Autonomous multi-step tool-calling agent for OmniAI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable

from omniai.config import Config
from omniai.memory import MemoryStore
from omniai.providers import LLMRouter, ProviderError
from omniai.tools import ToolRegistry, build_default_registry

EventCallback = Callable[[dict[str, Any]], None]
ConfirmCallback = Callable[[str, dict[str, Any]], bool]


@dataclass
class AgentResult:
    """Final outcome of a single user turn."""

    session_id: str
    response: str
    provider: str
    model: str
    steps_taken: int
    tool_events: list[dict[str, Any]] = field(default_factory=list)


class OmniAgent:
    """Autonomous agent combining LLM reasoning, tools, memory, and persistence."""

    def __init__(
        self,
        config: Config | None = None,
        memory: MemoryStore | None = None,
        registry: ToolRegistry | None = None,
        router: LLMRouter | None = None,
    ) -> None:
        self.config = config or Config.load()
        self.memory = memory or MemoryStore(self.config.db_path)
        self.registry = registry or build_default_registry(self.config, self.memory)
        self.router = router or LLMRouter(self.config)

    def build_system_prompt(self) -> str:
        memories = self.memory.list_memories(limit=12)
        tasks = [t for t in self.memory.list_tasks(limit=15) if t["status"] != "done"]

        sections = [
            "You are OmniAI, a capable, honest, autonomous AI assistant.",
            f"Workspace directory: {self.config.workspace_dir}",
            f"OS: {os.name} | Safe Mode: {'ON' if self.config.safe_mode else 'OFF'}",
            (
                "Guidelines:\n"
                "- Use tools whenever inspecting files, running code/commands, searching the web, "
                "or managing tasks and memories.\n"
                "- Never fabricate file contents, command outputs, or URLs; report what you actually observed.\n"
                "- Keep final answers clear, structured, and concise."
            ),
        ]
        if memories:
            mem_lines = [f"- {m['key']}: {m['content']}" for m in memories]
            sections.append("Stored Long-Term Memories:\n" + "\n".join(mem_lines))
        if tasks:
            task_lines = [f"- #{t['id']} [{t['status']}|{t['priority']}] {t['title']}" for t in tasks]
            sections.append("Open Tasks:\n" + "\n".join(task_lines))
        return "\n\n".join(sections)

    def run(
        self,
        session_id: str,
        user_message: str,
        event_callback: EventCallback | None = None,
        confirm_callback: ConfirmCallback | None = None,
        provider_override: str | None = None,
        model_override: str | None = None,
    ) -> AgentResult:
        text = user_message.strip()
        if not text:
            raise ValueError("User message cannot be empty.")

        session = self.memory.ensure_session(session_id, title=_derive_title(text))
        existing_messages = self.memory.get_messages(session_id, limit=1)
        if not existing_messages and session["title"] == "New Chat":
            self.memory.rename_session(session_id, _derive_title(text))

        self.memory.add_message(session_id=session_id, role="user", content=text)

        def emit(event: dict[str, Any]) -> None:
            if event_callback is not None:
                event_callback(event)

        provider = (provider_override or self.config.resolve_provider()).lower()
        model = model_override or self.config.resolve_model(provider)
        emit({"type": "status", "message": f"Thinking with {provider}/{model}..."})

        tool_events: list[dict[str, Any]] = []
        steps_taken = 0
        final_text = ""

        for step in range(1, self.config.max_steps + 1):
            steps_taken = step
            history = self.memory.get_messages(session_id, limit=120)
            try:
                llm_resp = self.router.complete(
                    messages=history,
                    tools=self.registry.schemas(),
                    system_prompt=self.build_system_prompt(),
                    provider_override=provider,
                    model_override=model,
                )
            except ProviderError as exc:
                err_msg = f"Provider error ({provider}): {exc}"
                emit({"type": "error", "message": err_msg})
                self.memory.add_message(session_id=session_id, role="assistant", content=err_msg)
                return AgentResult(
                    session_id=session_id,
                    response=err_msg,
                    provider=provider,
                    model=model,
                    steps_taken=steps_taken,
                    tool_events=tool_events,
                )

            provider = llm_resp.provider or provider
            model = llm_resp.model or model

            if llm_resp.tool_calls:
                serialized_calls = [c.to_dict() for c in llm_resp.tool_calls]
                self.memory.add_message(
                    session_id=session_id,
                    role="assistant",
                    content=llm_resp.content,
                    tool_calls=serialized_calls,
                )
                for call in llm_resp.tool_calls:
                    emit(
                        {
                            "type": "tool_call",
                            "step": step,
                            "id": call.id,
                            "name": call.name,
                            "arguments": call.arguments,
                        }
                    )
                    spec = self.registry.get(call.name)
                    if (
                        confirm_callback is not None
                        and spec is not None
                        and spec.dangerous
                        and self.config.safe_mode
                        and not confirm_callback(call.name, call.arguments)
                    ):
                        result_str = "Tool execution declined by user."
                    else:
                        result_str = self.registry.execute(call.name, call.arguments)

                    self.memory.add_message(
                        session_id=session_id,
                        role="tool",
                        content=result_str,
                        tool_call_id=call.id,
                        tool_name=call.name,
                    )
                    event = {
                        "type": "tool_result",
                        "step": step,
                        "id": call.id,
                        "name": call.name,
                        "result": result_str,
                    }
                    tool_events.append(event)
                    emit(event)
                continue

            final_text = llm_resp.content or "(No response generated.)"
            self.memory.add_message(session_id=session_id, role="assistant", content=final_text)
            emit(
                {
                    "type": "assistant_message",
                    "content": final_text,
                    "provider": provider,
                    "model": model,
                    "steps": steps_taken,
                }
            )
            return AgentResult(
                session_id=session_id,
                response=final_text,
                provider=provider,
                model=model,
                steps_taken=steps_taken,
                tool_events=tool_events,
            )

        fallback = (
            f"Reached maximum step limit ({self.config.max_steps}) while running tools. "
            "Increase OMNIAI_MAX_STEPS or continue the conversation to proceed."
        )
        self.memory.add_message(session_id=session_id, role="assistant", content=fallback)
        emit(
            {
                "type": "assistant_message",
                "content": fallback,
                "provider": provider,
                "model": model,
                "steps": steps_taken,
            }
        )
        return AgentResult(
            session_id=session_id,
            response=fallback,
            provider=provider,
            model=model,
            steps_taken=steps_taken,
            tool_events=tool_events,
        )


def _derive_title(text: str) -> str:
    clean = " ".join(text.split())
    if len(clean) <= 48:
        return clean or "New Chat"
    return clean[:45].rstrip() + "..."
