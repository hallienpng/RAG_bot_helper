from types import SimpleNamespace

import pytest

from rag_bot.generator import (
    GENERATION_FAILED,
    GENERATION_TRUNCATED,
    INSUFFICIENT_CONTEXT,
    Generator,
    ProviderError,
    _citation_numbers,
    check_answer,
    public_answer,
)
from rag_bot.loader import Chunk
from rag_bot.pipeline import is_followup, prompt_path
from rag_bot.retriever import SearchResult

HITS = [SearchResult(Chunk("Текст фрагмента", "doc_1"), 1), SearchResult(Chunk("Второй", "doc_2", "Раздел"), 1)]


def model_returning(content=None, finish_reason="stop", completion=None, model_name="vendor/model"):
    def create(**kwargs):
        if completion is not None:
            return completion
        return SimpleNamespace(model=model_name, choices=[
            SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)])

    model = Generator("", None, "test", 0)
    model.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return model


# D5: пустой ответ провайдера — ошибка модели (503 в API), а не «не удалось подтвердить».
@pytest.mark.parametrize("completion", [
    SimpleNamespace(choices=None),
    SimpleNamespace(choices=[]),
    SimpleNamespace(choices=[None]),
    SimpleNamespace(choices=[SimpleNamespace(message=None, finish_reason="stop")]),
    SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="  "), finish_reason="stop")]),
])
def test_empty_provider_response_is_provider_error(completion):
    with pytest.raises(ProviderError):
        model_returning(completion=completion).answer("Вопрос", HITS)


# D1: обрыв по лимиту длины — отдельный результат, даже если ссылка уже есть.
def test_truncated_answer_is_not_accepted():
    result = model_returning("Начало ответа [1]. Продолж", finish_reason="length").generate("Вопрос", HITS)
    assert result.text == GENERATION_TRUNCATED and result.status == "truncated"


def test_actual_model_is_recorded():
    result = model_returning("Ответ [1].").generate("Вопрос", HITS)
    assert result.status == "answered" and result.model == "vendor/model"
    assert result.text.endswith("Источники\n[1] doc_1")


# D3: отказ и ответ «нет» различаются.
@pytest.mark.parametrize("text", [
    "NO_ANSWER", "NO_ANSWER.", "**NO_ANSWER**",
    "НЕТ", "НЕТ.", "НЕТ [1]", "НЕТ. В предоставленных фрагментах нет ответа.",
    INSUFFICIENT_CONTEXT,
    "В базе знаний нет данных о сроках.",
])
def test_refusals(text):
    assert model_returning(text).answer("Вопрос", HITS) == INSUFFICIENT_CONTEXT


@pytest.mark.parametrize("text", [
    "Нет, достаточно личного счёта [1].",
    "Нет. Старый договор нужно расторгнуть и оформить новый [1].",
    "Нельзя, нужно оформить новый полис [1].",
])
def test_answer_no_is_a_normal_answer(text):
    answer = model_returning(text).answer("Можно ли?", HITS)
    assert answer.startswith(text.split(" [")[0]) and "Источники" in answer


# D2: форматы ссылок и годы.
@pytest.mark.parametrize("text,numbers", [
    ("[1]", [1]), ("[1, 2]", [1, 2]), ("[1-2]", [1, 2]), ("[2, 1]", [2, 1]), ("[1] [2]", [1, 2]),
    ("[2023]", []), ("В 2023 году", []), ("[2-1]", [0]),
])
def test_citation_numbers(text, numbers):
    assert _citation_numbers(text) == numbers


def test_list_citation_is_accepted_and_year_is_not_a_citation():
    answer = model_returning("Закон принят в [2023] году [1, 2].").answer("Вопрос", HITS)
    assert "[1] doc_1\n[2] doc_2 — Раздел" in answer
    assert public_answer(answer) == "Закон принят в [2023] году."


def test_out_of_range_citation_fails():
    assert model_returning("Ответ [3].").answer("Вопрос", HITS) == GENERATION_FAILED


# D4: каждый абзац с утверждением подтверждён ссылкой.
def test_paragraph_without_citation_fails():
    text = "Первый абзац [1].\n\nВторой абзац с выдуманной суммой 30 млн рублей."
    assert model_returning(text).answer("Вопрос", HITS) == GENERATION_FAILED


def test_citation_on_separate_line_belongs_to_paragraph():
    assert check_answer("Ответ без ссылки внутри.\n\n[1]", 2)[0] == "answered"


def test_partial_answer_keeps_no_data_paragraph_without_citation():
    text = "Счёт открывает банк [1].\n\nВ базе знаний нет данных о стоимости обслуживания."
    answer = model_returning(text).answer("Кто открывает счёт и сколько он стоит?", HITS)
    assert public_answer(answer) == "Счёт открывает банк.\n\nВ базе знаний нет данных о стоимости обслуживания."


def test_model_written_sources_are_removed_before_check():
    text = "Ответ [1].\n\nИсточники: doc_1, статья про вклады"
    assert public_answer(model_returning(text).answer("Вопрос", HITS)) == "Ответ."


@pytest.mark.parametrize("answer,expected", [
    ("Ответ [1].", "Ответ."), ("Ответ [1, 2].", "Ответ."), ("Ответ [1-2].", "Ответ."),
    ("В 2023 году [1].", "В 2023 году."), ("Первый [1].\n\nВторой [2] [1].", "Первый.\n\nВторой."),
])
def test_public_answer_removes_citations(answer, expected):
    assert public_answer(answer) == expected


def test_ollama_truncation_and_metadata(monkeypatch):
    from rag_bot import generator
    model = Generator("", None, "qwen3:4b-instruct", 0, backend="ollama")
    monkeypatch.setattr(generator, "request", lambda *a: {
        "message": {"content": "Длинный ответ [1]"}, "done_reason": "length", "model": "qwen3:4b-instruct"})
    assert model.generate("Вопрос", HITS).status == "truncated"


# D6: уточнения.
@pytest.mark.parametrize("question", [
    "А какие у неё риски?", "Какие у неё риски?", "Сколько это стоит?", "Ну а если досрочно?",
    "И что тогда?", "Тогда как быть?",
])
def test_followups_are_detected(question):
    assert is_followup(question)


@pytest.mark.parametrize("question", [
    "Что такое ипотека?", "Как работает кешбэк по кредитной карте?",
    "Чем ДСАГО отличается от ОСАГО и когда оно помогает в случае серьёзной аварии на дороге?",
])
def test_standalone_questions_are_not_followups(question):
    assert not is_followup(question)


def test_followup_query_includes_previous_question():
    from rag_bot.pipeline import RAGPipeline
    seen = []
    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.settings = SimpleNamespace(top_k=4, min_score=0)
    pipeline.retriever = SimpleNamespace(search=lambda query, *args, **kwargs: seen.append(query) or [])
    history = [("user", "Что такое ипотека?"), ("assistant", "Ответ")]
    pipeline.retrieve("Какие у неё риски?", history)
    pipeline.retrieve("Что такое вклад?", history)
    assert seen == ["Что такое ипотека? Какие у неё риски?", "Что такое вклад?"]


def test_prompt_versions_exist_and_paths_are_restricted():
    assert prompt_path("system.md").name == "system.md"
    v1 = prompt_path("system_v1.md").read_text(encoding="utf-8")
    v2 = prompt_path("system.md").read_text(encoding="utf-8")
    assert "НЕТ" in v1 and "NO_ANSWER" in v2 and "В базе знаний нет данных" in v2
    for bad in ["../config.py", "missing.md", "/etc/passwd"]:
        with pytest.raises(ValueError):
            prompt_path(bad)


def test_raw_model_text_is_kept_for_rejected_answer():
    result = model_returning("Ответ [1].\n\nАбзац без ссылки.").generate("Вопрос", HITS)
    assert result.text == GENERATION_FAILED and result.raw == "Ответ [1].\n\nАбзац без ссылки."


@pytest.mark.parametrize("answer,expected", [
    ("Ущерб пострадавшим\u202f[1]. Дополняет\u202f[1].", "Ущерб пострадавшим. Дополняет."),
    ("Заблокировать карту.\u202f[1] Сообщить в банк.\u202f[1]", "Заблокировать карту. Сообщить в банк."),
    ("Рекомендуется предупредить банк [1]", "Рекомендуется предупредить банк."),
    ("Первый [1]\n\nВторой (БКИ) [1]", "Первый.\n\nВторой (БКИ)."),
    ("Вопрос решён?", "Вопрос решён?"),
])
def test_public_answer_cleans_spaces_and_final_period(answer, expected):
    assert public_answer(answer) == expected


# gpt-oss иногда ставит ссылки в скобках 【n】: такой ответ не должен скрываться.
@pytest.mark.parametrize("text", ["Ответ 【1】.", "Ответ【1†L3-L5】."])
def test_wide_brackets_are_citations(text):
    result = model_returning(text).generate("Вопрос", HITS)
    assert result.status == "answered"
    assert result.text.endswith("Источники\n[1] doc_1")
    assert result.raw == text
