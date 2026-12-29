from __future__ import annotations

import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

load_dotenv(ROOT_DIR / "Radha_bot" / ".env")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from Radha_bot.agent import root_agent

APP_NAME = "Radha_bot"
USER_ID = "local_user"
OLLAMA_API_BASE = os.environ.get("OLLAMA_API_BASE", "http://localhost:11434").rstrip("/")
MODEL_NAME = getattr(root_agent.model, "model", str(root_agent.model))

DATA_DIR = Path(__file__).resolve().parent
STATIC_DIR = DATA_DIR / "static"
HISTORY_FILE = DATA_DIR / "chat_history.json"

app = FastAPI(title="Radha_bot Chat UI")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

session_service = InMemorySessionService()
runner = Runner(
    agent=root_agent,
    app_name=APP_NAME,
    session_service=session_service,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_history() -> dict[str, dict[str, Any]]:
    if not HISTORY_FILE.exists():
        return {}
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _save_history(data: dict[str, dict[str, Any]]) -> None:
    HISTORY_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


history_store: dict[str, dict[str, Any]] = _load_history()


async def _ensure_adk_session(session_id: str) -> None:
    existing = await session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session_id,
    )
    if existing is None:
        await session_service.create_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            session_id=session_id,
        )


class CreateSessionResponse(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[dict[str, Any]]


class ChatRequest(BaseModel):
    session_id: str
    message: str


class RenameSessionRequest(BaseModel):
    title: str


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    ollama_online = False
    models: list[str] = []
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{OLLAMA_API_BASE}/api/tags")
            if resp.status_code == 200:
                ollama_online = True
                payload = resp.json()
                models = [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
    except Exception:
        ollama_online = False

    return {
        "status": "ok",
        "agent": root_agent.name,
        "model": MODEL_NAME,
        "ollama_online": ollama_online,
        "ollama_models": models,
    }


@app.get("/api/sessions")
async def list_sessions() -> dict[str, Any]:
    sessions = sorted(
        history_store.values(),
        key=lambda item: item.get("updated_at", ""),
        reverse=True,
    )
    return {
        "sessions": [
            {
                "id": s["id"],
                "title": s.get("title", "New Chat"),
                "created_at": s.get("created_at", ""),
                "updated_at": s.get("updated_at", ""),
                "message_count": len(s.get("messages", [])),
            }
            for s in sessions
        ]
    }


@app.post("/api/sessions", response_model=CreateSessionResponse)
async def create_session() -> dict[str, Any]:
    session_id = str(uuid.uuid4())
    now = _now_iso()
    record = {
        "id": session_id,
        "title": "New Chat",
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }
    history_store[session_id] = record
    _save_history(history_store)
    await _ensure_adk_session(session_id)
    return record


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str) -> dict[str, Any]:
    record = history_store.get(session_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return record


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str) -> dict[str, Any]:
    if session_id not in history_store:
        raise HTTPException(status_code=404, detail="Session not found")
    del history_store[session_id]
    _save_history(history_store)
    return {"deleted": session_id}


@app.patch("/api/sessions/{session_id}")
async def rename_session(session_id: str, req: RenameSessionRequest) -> dict[str, Any]:
    record = history_store.get(session_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Session not found")
    title = req.title.strip()[:80]
    if not title:
        raise HTTPException(status_code=400, detail="Title cannot be empty")
    record["title"] = title
    record["updated_at"] = _now_iso()
    _save_history(history_store)
    return {"id": session_id, "title": title}


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    prompt = req.message.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    if req.session_id not in history_store:
        now = _now_iso()
        history_store[req.session_id] = {
            "id": req.session_id,
            "title": "New Chat",
            "created_at": now,
            "updated_at": now,
            "messages": [],
        }

    record = history_store[req.session_id]
    if not record["messages"]:
        record["title"] = prompt[:48] + ("..." if len(prompt) > 48 else "")

    record["messages"].append(
        {
            "role": "user",
            "text": prompt,
            "timestamp": _now_iso(),
        }
    )
    record["updated_at"] = _now_iso()
    _save_history(history_store)

    await _ensure_adk_session(req.session_id)

    async def event_stream():
        accumulated = ""
        try:
            user_message = types.Content(
                role="user",
                parts=[types.Part(text=prompt)],
            )
            async for event in runner.run_async(
                user_id=USER_ID,
                session_id=req.session_id,
                new_message=user_message,
            ):
                if event.content and event.content.parts:
                    for part in event.content.parts:
                        if part.text:
                            accumulated += part.text
                            yield _sse_event("chunk", {"text": part.text})

            final_text = accumulated.strip() or "(No response received from model.)"
            record["messages"].append(
                {
                    "role": "assistant",
                    "text": final_text,
                    "timestamp": _now_iso(),
                }
            )
            record["updated_at"] = _now_iso()
            _save_history(history_store)

            yield _sse_event(
                "done",
                {
                    "text": final_text,
                    "title": record["title"],
                    "session_id": req.session_id,
                },
            )
        except Exception as exc:
            yield _sse_event("error", {"message": str(exc)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8001)

