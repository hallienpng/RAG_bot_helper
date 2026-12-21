"""Генерация ответа по найденным фрагментам с проверкой ссылок на источники."""

import re
from dataclasses import dataclass, replace
from pathlib import Path

from openai import OpenAI

from rag_bot.ollama import request
from rag_bot.retriever import SearchResult

INSUFFICIENT_CONTEXT = "В базе знаний недостаточно данных для ответа на этот вопрос."
GENERATION_FAILED = "Не удалось подтвердить ответ. Попробуйте уточнить вопрос."
GENERATION_TRUNCATED = "Ответ получился слишком длинным и был прерван. Попробуйте задать вопрос короче или по частям."
EXTRACTS_HEADER = "Найденные фрагменты базы знаний:"
PROMPTS_DIR = Path(__file__).with_name("prompts")
PROMPT_FILE = PROMPTS_DIR / "system.md"

# Служебный ответ модели при отказе. «НЕТ» оставлен для промпта v1: только заглавными
# и отдельным словом, чтобы обычный ответ «Нет, достаточно…» не считался отказом.
REFUSAL_TOKEN = "NO_ANSWER"
LEGACY_REFUSAL = re.compile(r"НЕТ(?![А-Яа-яЁё])")
# Абзац, которым модель отмечает часть вопроса без данных. Ссылка в нём не нужна.
NO_DATA_PREFIX = "В базе знаний нет данных"

# Номера фрагментов: [1], [1, 2], [1-3]. Не больше двух цифр, поэтому [2023] не ссылка.
CITATION = re.compile(r"\[(\d{1,2}(?:\s*[,\-–]\s*\d{1,2})*)\]")
SOURCES_SECTION = "\n\nИсточники\n"
MODEL_SOURCES = re.compile(r"(?im)^\s*[*# ]*источники?\s*[:*]")

STATUS_ANSWERED = "answered"
STATUS_UNANSWERED = "unanswered"
STATUS_INVALID = "invalid_citations"
STATUS_TRUNCATED = "truncated"
STATUS_EXTRACTS = "extracts"


class ProviderError(RuntimeError):
    """Провайдер вернул ответ без текста. API превращает это в 503."""


@dataclass(frozen=True)
class Generation:
    text: str
    status: str
    model: str | None = None
    finish_reason: str | None = None
    raw: str | None = None  # исходный текст модели для разбора ошибок


def _citation_numbers(text: str) -> list[int]:
    """Номера из одиночных, перечисленных и диапазонных ссылок. Неверный диапазон даёт 0."""
    numbers = []
    for match in CITATION.finditer(text):
        for part in match[1].split(","):
            bounds = [int(value) for value in re.split(r"\s*[\-–]\s*", part.strip())]
            if len(bounds) == 1:
                numbers.append(bounds[0])
            elif bounds[0] <= bounds[1]:
                numbers.extend(range(bounds[0], bounds[1] + 1))
            else:
                numbers.append(0)
    return list(dict.fromkeys(numbers))


def _strip_model_sources(text: str) -> str:
    """Убирает список источников, если модель всё же его написала."""
    return MODEL_SOURCES.split(text, maxsplit=1)[0].strip()


def _paragraphs(text: str) -> list[str]:
    """Абзацы ответа. Строка только со ссылками присоединяется к предыдущему абзацу."""
    result = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if result and not CITATION.sub("", paragraph).strip(" .,;"):
            result[-1] += " " + paragraph
        else:
            result.append(paragraph)
    return result


def is_refusal(text: str) -> bool:
    text = text.strip().strip("*_ ").strip()
    return (text.startswith(REFUSAL_TOKEN) or text.startswith(INSUFFICIENT_CONTEXT)
            or LEGACY_REFUSAL.match(text) is not None)


def check_answer(text: str, results_count: int) -> tuple[str, list[int]]:
    """Возвращает статус и номера ссылок. Каждый содержательный абзац должен ссылаться на фрагмент."""
    text = _strip_model_sources(text)
    if is_refusal(text):
        return STATUS_UNANSWERED, []
    paragraphs = _paragraphs(text)
    claims = [p for p in paragraphs if not p.startswith(NO_DATA_PREFIX)]
    if not claims:
        return STATUS_UNANSWERED, []
    numbers = _citation_numbers(text)
    if not numbers or any(not 1 <= number <= results_count for number in numbers):
        return STATUS_INVALID, numbers
    if any(not CITATION.search(paragraph) for paragraph in claims):
        return STATUS_INVALID, numbers
    return STATUS_ANSWERED, numbers


def public_answer(answer: str) -> str:
    """Скрывает служебные ссылки и список источников, сохраняя абзацы."""
    text = answer.partition(SOURCES_SECTION)[0]
    if text.startswith(EXTRACTS_HEADER):
        return re.sub(r"(?m)^• \[[^\n]+?\]\n", "• ", text)
    text = _strip_model_sources(text)
    # [^\S\n] — любой пробел, кроме перевода строки, включая неразрывные (модели ставят U+202F перед ссылкой).
    text = re.sub(r"[^\S\n]*" + CITATION.pattern, "", text)
    text = re.sub(r"[^\S\n]+([.,!?;:])", r"\1", text)
    text = re.sub(r"[^\S\n]{2,}", " ", text)
    text = re.sub(r"(?m)[^\S\n]+$", "", text)
    # Ссылка могла стоять вместо финальной точки: «…платежей [1]».
    text = re.sub(r"(?m)([\w»)])$", r"\1.", text)
    return text.strip()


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


# gpt-oss иногда ставит ссылки в «толстых» скобках: 【1】 или 【1†L3-L5】.
WIDE_CITATION = re.compile(r"【\s*(\d{1,2}(?:\s*[,\-–]\s*\d{1,2})*)\s*(?:†[^】]*)?】")


def _normalize_citations(text: str) -> str:
    return WIDE_CITATION.sub(r"[\1]", text)


class Generator:
    def __init__(
        self, api_key: str, base_url: str | None, model: str, temperature: float,
        backend: str = "openai", ollama_url: str = "http://127.0.0.1:11434",
        timeout: float = 60, max_retries: int = 1, prompt_file: Path | None = None,
    ):
        if backend not in {"openai", "ollama", "none"}:
            raise ValueError("LLM_BACKEND должен быть openai, ollama или none.")
        self.model = model
        self.temperature = temperature
        self.backend = backend
        self.ollama_url = ollama_url
        self.prompt_file = prompt_file
        self.client = (OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=max_retries)
                       if backend == "openai" and api_key else None)

    def system_prompt(self) -> str:
        # Модульный PROMPT_FILE читается при каждом вызове, чтобы правка промпта не требовала перезапуска.
        return (self.prompt_file or PROMPT_FILE).read_text(encoding="utf-8").strip()

    def answer(self, question: str, results: list[SearchResult]) -> str:
        return self.with_history(question, results, [])

    def with_history(self, question: str, results: list[SearchResult], history: list[tuple[str, str]]) -> str:
        return self.generate(question, results, history).text

    def generate(self, question: str, results: list[SearchResult],
                 history: list[tuple[str, str]] = ()) -> Generation:
        if not results:
            return Generation(INSUFFICIENT_CONTEXT, STATUS_UNANSWERED)
        if self.backend != "ollama" and self.client is None:
            return Generation(self._fallback_answer(results), STATUS_EXTRACTS)

        messages = [
            {"role": "system", "content": self.system_prompt()},
            *[{"role": role, "content": text} for role, text in list(history)[-4:]],
            {"role": "user", "content": f"Фрагменты базы:\n{build_context(results)}\n\nВопрос: {question}"},
        ]
        text, model, finish_reason = self._complete(messages)
        if finish_reason == "length":
            return Generation(GENERATION_TRUNCATED, STATUS_TRUNCATED, model, finish_reason, text)

        raw = text
        text = _strip_model_sources(_normalize_citations(text))
        status, numbers = check_answer(text, len(results))
        if status == STATUS_UNANSWERED:
            return Generation(INSUFFICIENT_CONTEXT, status, model, finish_reason, raw)
        if status == STATUS_INVALID:
            return Generation(GENERATION_FAILED, status, model, finish_reason, raw)
        references = []
        for number in numbers:
            chunk = results[number - 1].chunk
            title = f" — {chunk.title}" if chunk.title else ""
            references.append(f"[{number}] {chunk.source}{title}")
        return Generation(f"{text}{SOURCES_SECTION}" + "\n".join(references), status, model, finish_reason, raw)

    def _complete(self, messages: list[dict]) -> tuple[str, str | None, str | None]:
        """Возвращает текст, фактическую модель и причину остановки."""
        if self.backend == "ollama":
            response = request(self.ollama_url, "chat", {
                "model": self.model, "messages": messages, "stream": False, "think": False,
                "options": {"temperature": self.temperature, "num_ctx": 6144, "num_predict": 640, "seed": 42},
            })
            text = (response.get("message") or {}).get("content") or ""
            reason = response.get("done_reason")
            if not text.strip() and reason != "length":
                raise ProviderError("Ollama вернула пустой ответ.")
            return text, response.get("model", self.model), reason

        completion = self.client.chat.completions.create(
            model=self.model, temperature=self.temperature, messages=messages,
        )
        choices = getattr(completion, "choices", None)
        choice = choices[0] if choices else None
        message = getattr(choice, "message", None)
        text = getattr(message, "content", None)
        reason = getattr(choice, "finish_reason", None)
        model = getattr(completion, "model", None) or self.model
        if reason == "length":
            return text or "", model, reason
        if not isinstance(text, str) or not text.strip():
            # OpenRouter иногда отвечает 200 с ошибкой внутри и без choices.
            raise ProviderError("Провайдер LLM вернул ответ без текста.")
        return text, model, reason

    @staticmethod
    def _fallback_answer(results: list[SearchResult]) -> str:
        parts = [EXTRACTS_HEADER]
        for result in results:
            parts.append(f"• [{result.chunk.source}]\n{result.chunk.content}")
        return "\n\n".join(parts)
