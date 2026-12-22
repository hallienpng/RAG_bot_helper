"""Точка входа на Vercel для веб-чата и Telegram webhook."""

import base64
import os
from hmac import compare_digest

from aiogram import Bot
from aiogram.types import Update
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from bot import RAGAPIError, dp
from rag_bot.api import Ask, app as rag_app, ask

WEBHOOK_PATH = "/telegram/webhook"
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def check_web_access(request: Request, call_next):
    if request.url.path == WEBHOOK_PATH:
        return await call_next(request)
    password = os.getenv("FINGUIDE_WEB_PASSWORD")
    if not password:
        return Response("FINGUIDE_WEB_PASSWORD is required.", status_code=503)
    kind, _, credentials = request.headers.get("Authorization", "").partition(" ")
    expected = base64.b64encode(f"finguide:{password}".encode())
    if kind.lower() != "basic" or not compare_digest(credentials.encode(), expected):
        return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="FinGuide"'})
    return await call_next(request)


async def answer_telegram(question: str) -> str:
    try:
        payload = Ask(question=question)
        result = await run_in_threadpool(ask, payload)
    except ValidationError:
        raise RAGAPIError("Введи вопрос длиной до 4000 символов.") from None
    except HTTPException as error:
        raise RAGAPIError(str(error.detail)) from None
    return result["answer"]


@app.post(WEBHOOK_PATH, status_code=204, include_in_schema=False)
async def telegram_webhook(request: Request):
    secret = os.getenv("TELEGRAM_WEBHOOK_SECRET")
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not secret or not token:
        raise HTTPException(503, "Telegram webhook не настроен.")
    provided = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
    if not compare_digest(provided.encode(), secret.encode()):
        raise HTTPException(403, "Недействительный секрет webhook.")
    async with Bot(token=token) as bot:
        try:
            update = Update.model_validate(await request.json(), context={"bot": bot})
        except ValueError:
            raise HTTPException(400, "Некорректное обновление Telegram.") from None
        await dp.feed_update(bot, update, answer_question=answer_telegram)
    return Response(status_code=204)


app.mount("/", rag_app)
