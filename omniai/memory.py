"""SQLite-backed persistence for sessions, messages, memories, and tasks."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class MemoryStore:
    """Thread-safe SQLite store for OmniAI conversations, memories, and tasks."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA foreign_keys=ON;

                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL DEFAULT '',
                    tool_calls TEXT,
                    tool_call_id TEXT,
                    tool_name TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT UNIQUE NOT NULL,
                    content TEXT NOT NULL,
                    tags TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    priority TEXT NOT NULL DEFAULT 'medium',
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ── Sessions & Messages ──────────────────────────────────────────────

    def create_session(self, title: str = "New Chat", session_id: str | None = None) -> dict[str, Any]:
        sid = session_id or uuid.uuid4().hex[:12]
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                "INSERT INTO sessions (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (sid, title.strip() or "New Chat", now, now),
            )
            self._conn.commit()
        return {"id": sid, "title": title.strip() or "New Chat", "created_at": now, "updated_at": now}

    def ensure_session(self, session_id: str, title: str = "New Chat") -> dict[str, Any]:
        existing = self.get_session(session_id)
        if existing is not None:
            return existing
        return self.create_session(title=title, session_id=session_id)

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return dict(row) if row else None

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def rename_session(self, session_id: str, title: str) -> None:
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                (title.strip() or "New Chat", now, session_id),
            )
            self._conn.commit()

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str = "",
        tool_calls: list[dict[str, Any]] | None = None,
        tool_call_id: str | None = None,
        tool_name: str | None = None,
    ) -> dict[str, Any]:
        self.ensure_session(session_id)
        now = _utc_now()
        serialized_calls = json.dumps(tool_calls) if tool_calls else None
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO messages (session_id, role, content, tool_calls, tool_call_id, tool_name, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, role, content, serialized_calls, tool_call_id, tool_name, now),
            )
            self._conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
            self._conn.commit()
            msg_id = cur.lastrowid
        return {
            "id": msg_id,
            "session_id": session_id,
            "role": role,
            "content": content,
            "tool_calls": tool_calls or [],
            "tool_call_id": tool_call_id,
            "tool_name": tool_name,
            "created_at": now,
        }

    def get_messages(self, session_id: str, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY id ASC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            raw_calls = item.get("tool_calls")
            item["tool_calls"] = json.loads(raw_calls) if raw_calls else []
            result.append(item)
        return result

    # ── Long-Term Memories ───────────────────────────────────────────────

    def save_memory(self, key: str, content: str, tags: str = "") -> dict[str, Any]:
        clean_key = key.strip()
        if not clean_key:
            raise ValueError("Memory key cannot be empty.")
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO memories (key, content, tags, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    content = excluded.content,
                    tags = excluded.tags,
                    updated_at = excluded.updated_at
                """,
                (clean_key, content.strip(), tags.strip(), now),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM memories WHERE key = ?", (clean_key,)).fetchone()
        return dict(row)

    def search_memories(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        pattern = f"%{query.strip()}%"
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM memories
                WHERE key LIKE ? OR content LIKE ? OR tags LIKE ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (pattern, pattern, pattern, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_memories(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM memories ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_memory(self, key: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM memories WHERE key = ?", (key.strip(),))
            self._conn.commit()
            return cur.rowcount > 0

    # ── Persistent Tasks ─────────────────────────────────────────────────

    def add_task(self, title: str, priority: str = "medium", notes: str = "") -> dict[str, Any]:
        clean_title = title.strip()
        if not clean_title:
            raise ValueError("Task title cannot be empty.")
        prio = priority.lower().strip()
        if prio not in {"low", "medium", "high"}:
            prio = "medium"
        now = _utc_now()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO tasks (title, status, priority, notes, created_at, updated_at)
                VALUES (?, 'pending', ?, ?, ?, ?)
                """,
                (clean_title, prio, notes.strip(), now, now),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (cur.lastrowid,)).fetchone()
        return dict(row)

    def update_task(
        self,
        task_id: int,
        status: str | None = None,
        title: str | None = None,
        priority: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any] | None:
        updates: list[str] = []
        params: list[Any] = []
        if status is not None:
            st = status.lower().strip()
            if st not in {"pending", "in_progress", "done"}:
                raise ValueError(f"Invalid task status: {status}")
            updates.append("status = ?")
            params.append(st)
        if title is not None:
            updates.append("title = ?")
            params.append(title.strip())
        if priority is not None:
            pr = priority.lower().strip()
            if pr not in {"low", "medium", "high"}:
                raise ValueError(f"Invalid priority: {priority}")
            updates.append("priority = ?")
            params.append(pr)
        if notes is not None:
            updates.append("notes = ?")
            params.append(notes.strip())
        if not updates:
            return self.get_task(task_id)

        updates.append("updated_at = ?")
        params.append(_utc_now())
        params.append(task_id)
        with self._lock:
            self._conn.execute(f"UPDATE tasks SET {', '.join(updates)} WHERE id = ?", params)
            self._conn.commit()
        return self.get_task(task_id)

    def get_task(self, task_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return dict(row) if row else None

    def list_tasks(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM tasks WHERE status = ? ORDER BY id DESC LIMIT ?",
                    (status.lower().strip(), limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM tasks ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
        return [dict(r) for r in rows]

    def delete_task(self, task_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
            self._conn.commit()
            return cur.rowcount > 0
