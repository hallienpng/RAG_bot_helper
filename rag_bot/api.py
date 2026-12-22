"""Локальный API для Open WebUI и самостоятельных клиентов."""

import json
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAIError
from pydantic import BaseModel, Field, StringConstraints
from typing import Annotated

from rag_bot.generator import GENERATION_FAILED, GENERATION_TRUNCATED, INSUFFICIENT_CONTEXT, public_answer
from rag_bot.pipeline import RAGPipeline

app = FastAPI(title="Финансовый помощник")
DB = Path("data/chat.sqlite3")
MODEL = "finance-rag"
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
QUERIES_SCHEMA = """CREATE TABLE IF NOT EXISTS queries (
    id TEXT PRIMARY KEY, created INTEGER, question TEXT, answer TEXT,
    sources TEXT, elapsed_ms INTEGER, status TEXT, rating INTEGER
)"""


WEB = Path(__file__).with_name("web")
app.mount("/mint", StaticFiles(directory=WEB), name="mint")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})


@lru_cache(maxsize=1)
def pipeline():
    return RAGPipeline()


@contextmanager
def database():
    url = os.getenv("DATABASE_URL")
    if url:
        import psycopg

        prepare_postgres(url)
        with psycopg.connect(url, connect_timeout=10) as conn:
            yield conn
        return
    if os.getenv("VERCEL") == "1":
        raise RuntimeError("На Vercel требуется DATABASE_URL.")
    DB.parent.mkdir(exist_ok=True, parents=True)
    conn = sqlite3.connect(DB)
    try:
        with conn:
            conn.execute(QUERIES_SCHEMA)
            yield conn
    finally:
        conn.close()


@lru_cache(maxsize=1)
def prepare_postgres(url: str) -> None:
    import psycopg

    with psycopg.connect(url, connect_timeout=10) as conn:
        # Несколько экземпляров функции могут одновременно создавать таблицу.
        conn.execute("SELECT pg_advisory_xact_lock(44020601)")
        conn.execute(QUERIES_SCHEMA)


def execute_query(conn, query: str, values: tuple):
    if not isinstance(conn, sqlite3.Connection):
        query = query.replace("?", "%s")
    return conn.execute(query, values)


class Message(BaseModel):
    role: Literal["user", "assistant", "system", "developer"]
    content: str


class Ask(BaseModel):
    question: Question
    tag: str | None = Field(default=None, max_length=100)
    history: list[Message] = Field(default_factory=list, max_length=100)


class Chat(BaseModel):
    messages: list[Message] = Field(min_length=1)
    model: str = MODEL
    stream: bool = False


class Feedback(BaseModel):
    id: str
    rating: Literal[-1, 1]


@app.get("/tags")
def tags():
    return getattr(pipeline().retriever, "tags", [])


@app.post("/ask")
def ask(payload: Ask):
    started = time.monotonic()
    history = [m for m in payload.history if m.role in {"user", "assistant"}][-4:]
    try:
        rag = pipeline()
        if payload.tag and payload.tag not in getattr(rag.retriever, "tags", []):
            raise HTTPException(422, "Неизвестный тег")
        answer, hits = rag.respond(payload.question, [(m.role, m.content[:500]) for m in history],
                                   **({"tag": payload.tag} if payload.tag else {}))
    except (RuntimeError, OpenAIError) as error:
        raise HTTPException(503, "Модель недоступна. Проверьте конфигурацию и лимиты.") from error
    status = {INSUFFICIENT_CONTEXT: "unanswered", GENERATION_FAILED: "invalid_citations",
              GENERATION_TRUNCATED: "truncated"}.get(answer, "answered")
    if answer.startswith("Найденные фрагменты базы знаний:"):
        status = "extracts"
    sources = [{"source": h.chunk.source, "section": h.chunk.title, "score": h.score,
                "text": h.chunk.text} for h in hits]
    key = uuid.uuid4().hex
    elapsed = round((time.monotonic() - started) * 1000)
    with database() as conn:
        execute_query(conn, "INSERT INTO queries VALUES (?,?,?,?,?,?,?,NULL)",
                      (key, int(time.time()), payload.question, answer,
                       json.dumps(sources, ensure_ascii=False), elapsed, status))
    return dict(id=key, answer=public_answer(answer), elapsed_ms=elapsed, status=status)


@app.post("/feedback")
def feedback(payload: Feedback):
    with database() as conn:
        if not execute_query(conn, "UPDATE queries SET rating=? WHERE id=?",
                             (payload.rating, payload.id)).rowcount:
            raise HTTPException(404, "Запрос не найден")
    return {"ok": True}


@app.get("/unanswered")
def unanswered():
    with database() as conn:
        order = "rowid DESC" if isinstance(conn, sqlite3.Connection) else "created DESC, id DESC"
        rows = conn.execute("SELECT id,question,status FROM queries "
                            "WHERE status IN ('unanswered','invalid_citations','truncated') "
                            f"ORDER BY {order} LIMIT 100")
        return [dict(id=key, question=question, status=status) for key, question, status in rows]


@app.post("/reload")
def reload_index():
    return {"chunks": pipeline().reload()}


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": MODEL, "object": "model", "created": 0, "owned_by": "local"}]}


@app.post("/v1/chat/completions")
def chat(payload: Chat):
    last = payload.messages[-1]
    if last.role != "user" or not 1 <= len(last.content.strip()) <= 4000:
        raise HTTPException(422, "Ожидается вопрос до 4000 символов")
    reply = ask(Ask(question=last.content, history=payload.messages[-5:-1]))
    meta = {"id": "chatcmpl-" + reply["id"], "created": int(time.time()), "model": MODEL}
    message = {"role": "assistant", "content": reply["answer"]}
    if not payload.stream:
        return {**meta, "object": "chat.completion",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}

    # Отдаём ответ только после проверки номеров источников.
    def events():
        for delta, reason in [(message, None), ({}, "stop")]:
            event = {**meta, "object": "chat.completion.chunk",
                     "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
            yield "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
