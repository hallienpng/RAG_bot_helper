"""Генерация ответа по найденным фрагментам с указанием источников."""

import re
from dataclasses import replace
from pathlib import Path

from openai import OpenAI

from rag_bot.ollama import request
from rag_bot.retriever import SearchResult

INSUFFICIENT_CONTEXT = "В базе знаний недостаточно данных для ответа на этот вопрос."
GENERATION_FAILED = "Не удалось подтвердить ответ. Попробуйте уточнить вопрос."
PROMPT_FILE = Path(__file__).with_name("prompts") / "system.md"
CITATION = re.compile(r"\[(\d{1,4})\]")


def public_answer(answer: str) -> str:
    """Скрывает служебную разметку, сохраняя исходный ответ для оценки."""
    text = answer.partition("\n\nИсточники\n")[0]
    if text.startswith("Найденные фрагменты базы знаний:"):
        return re.sub(r"(?m)^• \[[^\n]+?\]\n", "• ", text)
    text = re.split(r"(?im)^\s*[*# ]*источники?\s*[:*]", text, maxsplit=1)[0]
    return re.sub(r"[ \t]+([.,!?])", r"\1", re.sub(r"[ \t]*\[\d{1,4}\]", "", text)).strip()


def focus_definition(question: str, hits: list[SearchResult]) -> list[SearchResult]:
    """Для вопроса об одном термине оставляем его прямое определение и пояснение."""
    def normalize(text):
        return " ".join(text.lower().replace("ё", "е").split())

    match = re.fullmatch(r"что такое ([\w -]+)[?!.]*", normalize(question))
    if not match:
        return hits
    term = match[1].strip()
    if not term or len(term.split()) > 6:
        return hits
    pattern = re.compile(re.escape(term) + r"\s+[—–-]\s+это\s")
    for hit in hits:
        paragraphs = hit.chunk.text.split("\n\n")
        for i, paragraph in enumerate(paragraphs):
            if not pattern.match(normalize(paragraph)):
                continue
            text = paragraph
            if i + 1 < len(paragraphs):
                following = paragraphs[i + 1]
                if len(text) + len(following) < 650 and not normalize(following).startswith(("например", "пример")):
                    text += "\n\n" + following
            return [replace(hit, chunk=replace(hit.chunk, text=text))]
    return hits


def build_context(results: list[SearchResult]) -> str:
    return "\n\n---\n\n".join(f"[{number}]\n{result.chunk.content}" for number, result in enumerate(results, 1))


class Generator:
    def __init__(
        self, api_key: str, base_url: str | None, model: str, temperature: float,
        backend: str = "openai", ollama_url: str = "http://127.0.0.1:11434",
    ):
        if backend not in {"openai", "ollama", "none"}:
            raise ValueError("LLM_BACKEND должен быть openai, ollama или none.")
        self.model = model
        self.temperature = temperature
        self.backend = backend
        self.ollama_url = ollama_url
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=20, max_retries=0) if backend == "openai" and api_key else None

    def answer(self, question: str, results: list[SearchResult]) -> str:
        return self.with_history(question, results, [])

    def with_history(self, question: str, results: list[SearchResult], history: list[tuple[str, str]]) -> str:
        if not results:
            return INSUFFICIENT_CONTEXT
        if self.backend != "ollama" and self.client is None:
            return self._fallback_answer(results)

        messages = [
            {"role": "system", "content": PROMPT_FILE.read_text(encoding="utf-8").strip()},
            *[{"role": role, "content": text} for role, text in history[-4:]],
            {"role": "user", "content": f"Фрагменты базы:\n{build_context(results)}\n\nВопрос: {question}"},
        ]
        if self.backend == "ollama":
            response = request(self.ollama_url, "chat", {
                "model": self.model, "messages": messages, "stream": False, "think": False,
                "options": {"temperature": self.temperature, "num_ctx": 6144, "num_predict": 640, "seed": 42},
            })
            if response.get("done_reason") == "length":
                return GENERATION_FAILED
            text = response["message"].get("content", "")
        else:
            completion = self.client.chat.completions.create(
                model=self.model, temperature=self.temperature, messages=messages,
            )
            text = completion.choices[0].message.content or ""

        text = text.strip()
        if re.fullmatch(r"НЕТ[.!]?", text.strip("* "), re.I) or INSUFFICIENT_CONTEXT in text:
            return INSUFFICIENT_CONTEXT
        numbers = list(dict.fromkeys(int(match) for match in CITATION.findall(text)))
        if not numbers or any(number < 1 or number > len(results) for number in numbers):
            return GENERATION_FAILED
        references = []
        for number in numbers:
            chunk = results[number - 1].chunk
            title = f" — {chunk.title}" if chunk.title else ""
            references.append(f"[{number}] {chunk.source}{title}")
        return f"{text}\n\nИсточники\n" + "\n".join(references)

    @staticmethod
    def _fallback_answer(results: list[SearchResult]) -> str:
        parts = ["Найденные фрагменты базы знаний:"]
        for result in results:
            parts.append(f"• [{result.chunk.source}]\n{result.chunk.content}")
        return "\n\n".join(parts)
