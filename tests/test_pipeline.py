import csv
from pathlib import Path

from rag_bot.config import Settings
from rag_bot.loader import load_chunks, split_text
from rag_bot.pipeline import RAGPipeline


def test_split_text_respects_chunk_size():
    text = "\n\n".join(["абзац " * 20] * 10 + ["x" * 2000])
    chunks = split_text(text, chunk_size=300, overlap=50)
    assert chunks
    assert all(len(c) <= 300 for c in chunks)


def test_load_chunks_reads_supported_files(tmp_path: Path):
    (tmp_path / "a.md").write_text("Первый документ.", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Второй документ.", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    chunks = load_chunks(tmp_path, chunk_size=500, overlap=50)
    assert sorted(c.source for c in chunks) == ["a.md", "b.txt"]


def test_pipeline_finds_relevant_fragment_without_llm(tmp_path: Path):
    (tmp_path / "cats.md").write_text("Кошки любят спать на подоконнике и ловить мышей.", encoding="utf-8")
    (tmp_path / "python.md").write_text("Python — язык программирования с динамической типизацией.", encoding="utf-8")
    pipeline = RAGPipeline(Settings(
        knowledge_dir=tmp_path, finance_dataset=None, retrieval_mode="tfidf", llm_backend="none",
        top_k=1, min_score=0.05,
    ))

    answer = pipeline.ask("Где спят кошки?")

    assert "cats.md" in answer
    assert "python.md" not in answer


def test_pipeline_finds_cleaned_finance_csv_section(tmp_path: Path):
    dataset = tmp_path / "train_data.csv"
    with dataset.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows([
            ["id", "annotation", "tags", "text"],
            ["doc_001", "", "[]", "## Страхование\n### Франшиза\n\n**Франшиза** — это часть убытка."],
            ["doc_002", "", "[]", "## Документы\nДля перевода потребуется паспорт."],
        ])
    pipeline = RAGPipeline(Settings(
        finance_dataset=dataset, retrieval_mode="tfidf", llm_backend="none", top_k=1, min_score=0.05,
    ))

    answer = pipeline.ask("Что такое франшиза в страховании?")

    assert "[doc_001]" in answer
    assert "Страхование / Франшиза" in answer
    assert "Франшиза — это часть убытка." in answer
