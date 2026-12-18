import csv
import json
from types import SimpleNamespace

import pytest

from rag_bot.config import Settings
from rag_bot.evaluate_generation import run_experiment, summarize, write_review, comparison_table
from rag_bot.generator import Generator


@pytest.fixture
def corpus(tmp_path):
    dataset = tmp_path / "train_data.csv"
    with dataset.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "text"])
        writer.writeheader()
        writer.writerows([
            {"id": "doc_1", "text": "## Условия\nНужное подтверждение для первого вопроса."},
            {"id": "doc_2", "text": "## Порядок\nНужное подтверждение для второго вопроса."},
        ])
    gold = tmp_path / "gold.csv"
    with gold.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "source", "question", "answer", "evidence"])
        writer.writeheader()
        writer.writerows([
            {"id": "q1", "source": "doc_1", "question": "Первый вопрос?",
             "answer": "СЕКРЕТНЫЙ ЭТАЛОН 1", "evidence": "Нужное подтверждение для первого вопроса."},
            {"id": "q2", "source": "doc_2", "question": "Второй вопрос?",
             "answer": "СЕКРЕТНЫЙ ЭТАЛОН 2", "evidence": "Нужное подтверждение для второго вопроса."},
        ])
    prompt = tmp_path / "system.md"
    prompt.write_text("Отвечай по фрагментам.", encoding="utf-8")
    return dataset, gold, prompt


SETTINGS = Settings(llm_api_key="test-key", llm_backend="openai", llm_model="openrouter/free",
                    chunk_size=200, chunk_overlap=20)


def test_oracle_run_records_status_model_and_hides_reference(tmp_path, corpus):
    dataset, gold, prompt = corpus
    seen = []

    def create(**kwargs):
        seen.append(kwargs["messages"])
        if len(seen) == 2:
            raise TimeoutError("timeout")
        return SimpleNamespace(model="vendor/real-model", choices=[
            SimpleNamespace(message=SimpleNamespace(content="Подтверждённый ответ [1]."), finish_reason="stop")])

    model = Generator("test-key", None, "openrouter/free", 0, prompt_file=prompt)
    model.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    output = tmp_path / "run.jsonl"
    records = run_experiment(SETTINGS, model, dataset_path=dataset, gold_path=gold,
                             output_path=output, prompt_path=prompt)

    assert [r["status"] for r in records] == ["answered", "error"]  # сбой не прерывает прогон
    assert records[0]["actual_model"] == "vendor/real-model" and records[0]["source_cited"]
    assert records[0]["answer"] == "Подтверждённый ответ." and records[0]["prompt"] == "system.md"
    assert "TimeoutError" in records[1]["error"]
    assert len(output.read_text(encoding="utf-8").splitlines()) == 2
    for messages in seen:
        model_input = "\n".join(message["content"] for message in messages)
        assert "СЕКРЕТНЫЙ ЭТАЛОН" not in model_input and "Нужное подтверждение" in model_input


def test_pipeline_mode_reports_whether_evidence_was_retrieved(tmp_path, corpus):
    from rag_bot.loader import Chunk
    from rag_bot.retriever import SearchResult
    dataset, gold, prompt = corpus
    pipeline = SimpleNamespace(retrieve=lambda q: [SearchResult(Chunk("Чужой текст", "doc_9"), .5)])
    model = SimpleNamespace(generate=lambda q, hits: SimpleNamespace(
        status="unanswered", model=None, finish_reason=None, text="В базе знаний недостаточно данных."))
    records = run_experiment(SETTINGS, model, mode="pipeline", pipeline=pipeline, dataset_path=dataset,
                             gold_path=gold, output_path=tmp_path / "p.jsonl", prompt_path=prompt)
    assert records[0]["retrieved_sources"] == ["doc_9"] and records[0]["evidence_retrieved"] is False


def test_missing_evidence_stops_before_requests(tmp_path, corpus):
    dataset, gold, prompt = corpus
    dataset.write_text("id,text\ndoc_1,Other text\ndoc_2,Other\n", encoding="utf-8")
    output = tmp_path / "run.jsonl"
    with pytest.raises(ValueError, match="q1"):
        run_experiment(SETTINGS, object(), dataset_path=dataset, gold_path=gold,
                       output_path=output, prompt_path=prompt)
    assert not output.exists()


def test_disabled_generation_is_rejected(tmp_path, corpus):
    dataset, gold, prompt = corpus
    with pytest.raises(ValueError, match="LLM_BACKEND"):
        run_experiment(Settings(llm_backend="none"), object(), dataset_path=dataset, gold_path=gold,
                       output_path=tmp_path / "x.jsonl", prompt_path=prompt)


def test_review_is_not_overwritten_and_summary_counts(tmp_path):
    records = [
        {"id": "01", "question": "q", "reference_answer": "r", "answer": "a", "status": "answered", "seconds": 2},
        {"id": "02", "question": "q", "reference_answer": "r", "answer": "", "status": "error", "seconds": 20},
    ]
    review = tmp_path / "review_v1.csv"
    assert write_review(records, review) and not write_review(records, review)
    rows = list(csv.DictReader(review.open(encoding="utf-8-sig")))
    rows[0].update(verdict="частично", missing="нет условия")
    with review.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(review)
    assert summary["частично"] == 1 and summary["connection_errors"] == 1
    assert summary["with_missing_parts"] == 1 and summary["median_seconds"] == 2.0
    assert not summary["goal_9_of_12"]
    assert "| 01 | частично |" in comparison_table([review])


def test_unknown_verdict_is_rejected(tmp_path):
    review = tmp_path / "r.csv"
    write_review([{"id": "1", "status": "answered", "seconds": 1}], review)
    text = review.read_text(encoding="utf-8-sig").replace("answered,1,", "answered,1,правильно")
    review.write_text(text, encoding="utf-8-sig")
    with pytest.raises(ValueError, match="правильно"):
        summarize(review)


def test_rate_limit_is_retried_and_pause_is_applied(tmp_path, corpus):
    dataset, gold, prompt = corpus
    calls, waits = [], []

    def generate(question, hits):
        calls.append(question)
        if len(calls) == 1:
            raise RuntimeError("Error code: 429 - rate_limit_exceeded")
        return SimpleNamespace(status="answered", model="m", finish_reason="stop", text="Ответ [1].")

    records = run_experiment(SETTINGS, SimpleNamespace(generate=generate), dataset_path=dataset, gold_path=gold,
                             output_path=tmp_path / "r.jsonl", prompt_path=prompt, pause=5,
                             rate_limit_wait=30, wait=waits.append)
    assert [r["status"] for r in records] == ["answered", "answered"]
    assert records[0]["attempts"] == 2 and waits == [30, 5]


def test_rate_limit_gives_up_after_retries(tmp_path, corpus):
    dataset, gold, prompt = corpus

    def generate(question, hits):
        raise RuntimeError("Error code: 429")

    records = run_experiment(SETTINGS, SimpleNamespace(generate=generate), dataset_path=dataset, gold_path=gold,
                             output_path=tmp_path / "r.jsonl", prompt_path=prompt, rate_limit_retries=2,
                             wait=lambda s: None)
    assert records[0]["status"] == "error" and records[0]["attempts"] == 3


def test_only_reruns_selected_questions_and_keeps_others(tmp_path, corpus):
    from rag_bot.evaluate_generation import update_review
    dataset, gold, prompt = corpus
    output, review = tmp_path / "run.jsonl", tmp_path / "review.csv"
    answers = iter([RuntimeError("Error code: 403 - Access denied"), "Первый [1].", "Второй исправлен [1]."])

    def generate(question, hits):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(status="answered", model="m", finish_reason="stop", text=answer)

    model = SimpleNamespace(generate=generate)
    kwargs = dict(dataset_path=dataset, gold_path=gold, output_path=output, prompt_path=prompt, wait=lambda s: None)
    first = run_experiment(SETTINGS, model, **kwargs)
    assert [r["status"] for r in first] == ["error", "answered"]
    write_review(first, review)
    rows = list(csv.DictReader(review.open(encoding="utf-8-sig")))
    rows[1]["verdict"] = "верно"
    with review.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    merged = run_experiment(SETTINGS, model, only={"q1"}, **kwargs)
    update_review([r for r in merged if r["id"] == "q1"], review)
    assert [(r["id"], r["status"], r["answer"]) for r in merged] == [
        ("q1", "answered", "Второй исправлен."), ("q2", "answered", "Первый.")]
    assert len(output.read_text(encoding="utf-8").splitlines()) == 2
    assert not output.with_suffix(".part.jsonl").exists()
    rows = list(csv.DictReader(review.open(encoding="utf-8-sig")))
    assert rows[0]["status"] == "answered" and rows[1]["verdict"] == "верно"
    with pytest.raises(ValueError, match="q9"):
        run_experiment(SETTINGS, model, only={"q9"}, **kwargs)
