"""Модуль 4b. Telegram-бот на aiogram 3.

Запуск: python bot.py (нужен TELEGRAM_BOT_TOKEN в .env, токен выдаёт @BotFather)
Вопросы отправляются в локальный API по адресу из RAG_API_URL
(по умолчанию http://127.0.0.1:8000), ответ берётся из поля answer.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable

import httpx
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.types import Message

from rag_bot.config import settings

TELEGRAM_MESSAGE_LIMIT = 4096
RAG_API_TIMEOUT = 60.0


class RAGAPIError(Exception):
    """Ошибка запроса к серверу ответов с сообщением для пользователя."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.user_message = message


async def fetch_answer(question: str) -> str:
    url = f"{settings.rag_api_url.rstrip('/')}/ask"
    try:
        async with httpx.AsyncClient(timeout=RAG_API_TIMEOUT) as client:
            response = await client.post(url, json={"question": question})
        response.raise_for_status()
        answer = response.json()["answer"]
    except httpx.TimeoutException:
        logging.error("Сервер ответов не ответил за %.0f с", RAG_API_TIMEOUT)
        raise RAGAPIError("Сервер ответов не успел ответить вовремя. Попробуйте ещё раз позже.") from None
    except httpx.RequestError:
        logging.exception("Не удалось подключиться к серверу ответов")
        raise RAGAPIError(
            "Не удалось подключиться к серверу ответов. Запустите API и проверьте RAG_API_URL. "
            "Попробуйте ещё раз позже."
        ) from None
    except httpx.HTTPStatusError as error:
        logging.error("Сервер ответов вернул HTTP %s", error.response.status_code)
        raise RAGAPIError(
            f"Сервер ответов вернул ошибку (HTTP {error.response.status_code}). "
            "Попробуйте ещё раз позже."
        ) from None
    except httpx.HTTPError:
        logging.exception("Сервер ответов вернул некорректный ответ")
        raise RAGAPIError("Сервер ответов ответил некорректно. Попробуйте ещё раз позже.") from None
    except (KeyError, TypeError, ValueError):
        logging.exception("Сервер ответов вернул некорректный ответ")
        raise RAGAPIError("Сервер ответов вернул неожиданный ответ. Попробуйте ещё раз позже.") from None

    if not isinstance(answer, str) or not answer.strip():
        logging.error("Сервер ответов вернул пустой или нестроковый answer")
        raise RAGAPIError("Сервер ответов вернул пустой ответ. Попробуйте ещё раз позже.")

    return answer


dp = Dispatcher()


@dp.message(CommandStart())
async def start(message: Message) -> None:
    await message.answer(
        "Привет! Я отвечаю на вопросы по базе знаний.\n"
        "Просто напишите вопрос. Команды: /help."
    )


@dp.message(Command("help"))
async def help_command(message: Message) -> None:
    await message.answer(
        "Задайте вопрос о финансах, например «Что такое счёт эскроу?».\n"
        "Я поищу ответ в базе знаний."
    )


@dp.message(F.text)
async def handle_question(
    message: Message, answer_question: Callable[[str], Awaitable[str]] = fetch_answer
) -> None:
    question = message.text or ""
    if not question.strip():
        return
    if question.startswith("/"):
        await message.answer("Команда не поддерживается. Доступные команды: /start, /help.")
        return
    await message.bot.send_chat_action(message.chat.id, "typing")
    try:
        answer = await answer_question(question)
    except RAGAPIError as error:
        await message.answer(error.user_message)
        return
    for start in range(0, len(answer), TELEGRAM_MESSAGE_LIMIT):
        await message.answer(answer[start : start + TELEGRAM_MESSAGE_LIMIT])


async def main() -> None:
    if not settings.telegram_token:
        raise SystemExit("Не задан TELEGRAM_BOT_TOKEN. Скопируйте .env.example в .env и заполните его.")
    logging.basicConfig(level=logging.INFO)
    logging.info("Сервер ответов: %s", settings.rag_api_url)
    await dp.start_polling(Bot(token=settings.telegram_token))


if __name__ == "__main__":
    asyncio.run(main())
