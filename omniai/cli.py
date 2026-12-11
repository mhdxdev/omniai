"""Interactive CLI and Web UI launcher for OmniAI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from omniai import __version__
from omniai.agent import OmniAgent
from omniai.config import Config


def _print_event(event: dict[str, Any]) -> None:
    etype = event.get("type")
    if etype == "tool_call":
        args_preview = json.dumps(event.get("arguments") or {}, ensure_ascii=False)
        print(f"  [tool -> {event['name']}] {args_preview}")
    elif etype == "tool_result":
        preview = str(event.get("result", "")).splitlines()
        snippet = preview[0][:140] if preview else ""
        print(f"  [result <- {event['name']}] {snippet}")
    elif etype == "error":
        print(f"\n[error] {event.get('message')}", file=sys.stderr)


def _cli_confirm(tool_name: str, arguments: dict[str, Any]) -> bool:
    print(f"\n[Safe Mode] Allow '{tool_name}' with {json.dumps(arguments, ensure_ascii=False)}? [y/N]: ", end="")
    try:
        answer = input().strip().lower()
    except EOFError:
        return False
    return answer in {"y", "yes"}


def _handle_slash_command(
    raw: str,
    agent: OmniAgent,
    session_id: str,
) -> tuple[bool, str]:
    parts = raw.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in {"/exit", "/quit"}:
        return False, session_id
    if cmd == "/help":
        print(
            "Commands:\n"
            "  /new              Start a fresh chat session\n"
            "  /sessions         List saved chat sessions\n"
            "  /tools            List loaded built-in and plugin tools\n"
            "  /memory           List saved long-term memories\n"
            "  /tasks            List tasks\n"
            "  /provider <name>  Switch provider (gemini|openai|anthropic|ollama|demo)\n"
            "  /model <name>     Switch active model\n"
            "  /safe <on|off>    Toggle Safe Mode confirmations\n"
            "  /exit             Quit OmniAI"
        )
    elif cmd == "/new":
        session = agent.memory.create_session("New Chat")
        session_id = session["id"]
        print(f"Started new session: {session_id}")
    elif cmd == "/sessions":
        for s in agent.memory.list_sessions(limit=15):
            print(f"  {s['id']}  {s['title']}  ({s['updated_at'][:19]})")
    elif cmd == "/tools":
        for t in agent.registry.list_tools():
            print(f"  {t['name']:22s} [{t['category']}] {t['description']}")
    elif cmd == "/memory":
        mems = agent.memory.list_memories()
        if not mems:
            print("  (No memories stored yet.)")
        for m in mems:
            print(f"  {m['key']}: {m['content']}")
    elif cmd == "/tasks":
        tasks = agent.memory.list_tasks()
        if not tasks:
            print("  (No tasks yet.)")
        for t in tasks:
            print(f"  #{t['id']} [{t['status']}|{t['priority']}] {t['title']}")
    elif cmd == "/provider" and arg:
        agent.config.save_runtime_settings({"provider": arg.lower()})
        print(f"Active provider: {agent.config.resolve_provider()} ({agent.config.resolve_model()})")
    elif cmd == "/model" and arg:
        agent.config.save_runtime_settings({"model": arg})
        print(f"Active model: {agent.config.resolve_model()}")
    elif cmd == "/safe" and arg in {"on", "off"}:
        agent.config.save_runtime_settings({"safe_mode": arg == "on"})
        print(f"Safe Mode: {'ON' if agent.config.safe_mode else 'OFF'}")
    else:
        print(f"Unknown or incomplete command '{raw}'. Type /help for options.")
    return True, session_id


def run_repl(agent: OmniAgent) -> int:
    session = agent.memory.create_session("CLI Chat")
    session_id = session["id"]
    print(
        f"OmniAI v{__version__} | Provider: {agent.config.resolve_provider()} "
        f"({agent.config.resolve_model()}) | Workspace: {agent.config.workspace_dir}"
    )
    print("Type a message, or /help for commands.\n")

    while True:
        try:
            prompt = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return 0
        if not prompt:
            continue
        if prompt.startswith("/"):
            keep_going, session_id = _handle_slash_command(prompt, agent, session_id)
            if not keep_going:
                return 0
            continue

        result = agent.run(
            session_id=session_id,
            user_message=prompt,
            event_callback=_print_event,
            confirm_callback=_cli_confirm,
        )
        print(f"\nomniai> {result.response}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OmniAI - Multi-provider autonomous AI agent")
    parser.add_argument("prompt", nargs="*", help="Optional one-shot prompt to execute")
    parser.add_argument("--web", action="store_true", help="Launch the OmniAI Web UI server")
    parser.add_argument("--host", default=None, help="Web UI bind host (default from config)")
    parser.add_argument("--port", type=int, default=None, help="Web UI port (default from config)")
    parser.add_argument("--workspace", default=None, help="Workspace directory for file/shell tools")
    parser.add_argument("--provider", default=None, help="Override active LLM provider")
    parser.add_argument("--model", default=None, help="Override active LLM model")
    parser.add_argument("--yes", action="store_true", help="Auto-confirm dangerous tools in CLI mode")
    args = parser.parse_args(argv)

    base_dir = Path(args.workspace).resolve() if args.workspace else Path.cwd()
    config = Config.load(base_dir=base_dir)
    if args.workspace:
        config.workspace_dir = base_dir
    if args.host:
        config.host = args.host
    if args.port:
        config.port = args.port

    agent = OmniAgent(config=config)

    if args.web:
        from omniai.web.server import serve_web_ui

        serve_web_ui(agent=agent, host=config.host, port=config.port)
        return 0

    if args.prompt:
        session = agent.memory.create_session("One-shot")
        result = agent.run(
            session_id=session["id"],
            user_message=" ".join(args.prompt),
            event_callback=_print_event,
            confirm_callback=None if args.yes else _cli_confirm,
            provider_override=args.provider,
            model_override=args.model,
        )
        print(result.response)
        return 0

    return run_repl(agent)


if __name__ == "__main__":
    raise SystemExit(main())
