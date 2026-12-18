import os
from types import SimpleNamespace

import pytest
from docx import Document
from fastapi.testclient import TestClient

from rag_bot import api
from rag_bot.config import Settings
from rag_bot.evaluate import Example, metrics
from rag_bot.generator import GENERATION_FAILED, INSUFFICIENT_CONTEXT, Generator
from rag_bot.loader import Chunk, load_chunks
from rag_bot.pipeline import RAGPipeline
from rag_bot.retriever import ArticleRetriever, FaissRetriever, SearchResult


def test_file_formats(tmp_path):
    doc = Document()
    doc.add_heading("Условия", 1)
    doc.add_paragraph("Ставка")
    doc.add_table(rows=1, cols=1).cell(0, 0).text = "Таблица"
    doc.save(tmp_path / "a.docx")
    (tmp_path / "b.html").write_text("<script>bad</script><h2>Платёж</h2><p>Банк</p>", encoding="utf-8")
    a, b = load_chunks(tmp_path, 200, 20)
    assert a.title == "Условия" and "Таблица" in a.text
    assert b.title == "Платёж" and b.text == "Банк"


def test_annotation_promotes_body_and_cache(tmp_path):
    class Embeddings:
        def model_digest(self):
            return "test"

        def embed(self, texts):
            return [[0, 1] if text == "второй" else [1, 0] for text in texts]

        def embed_query(self, query):
            return [1, 0]

    embed = Embeddings()
    chunks = [Chunk("первый", "a"), Chunk("второй", "b")]
    body = FaissRetriever(chunks, embed, tmp_path, 1)
    summaries = FaissRetriever([Chunk("описание", "b")], embed, tmp_path, 1)
    embed.embed = lambda _: pytest.fail("Повторное вычисление вместо кеша")
    cached = FaissRetriever(chunks, embed, tmp_path, 2)
    assert body.index.ntotal == cached.index.ntotal == 2
    results = ArticleRetriever(cached, summaries, 0.54).search("вопрос", 2, 0.6)
    assert [r.chunk.text for r in results] == ["первый", "второй"]


@pytest.mark.parametrize("text,expected", [("Нет ссылки", GENERATION_FAILED),
    ("Ответ [2]", GENERATION_FAILED), ("НЕТ", INSUFFICIENT_CONTEXT), ("Ответ [1]", "[1] doc_1")])
def test_openrouter_contract_and_history(text, expected):
    def create(**kwargs):
        assert kwargs["messages"][1]["content"] == "Что такое вклад?"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])
    model = Generator("", None, "test", 0)
    model.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    hits = [SearchResult(Chunk("вклад", "doc_1"), 1)]
    assert expected in model.with_history("А ставка?", hits, [("user", "Что такое вклад?")])


def test_api_and_reload(tmp_path, monkeypatch):
    (tmp_path / "first.md").write_text("кредит", encoding="utf-8")
    pipeline = RAGPipeline(Settings(knowledge_dir=tmp_path, finance_dataset=None,
        retrieval_mode="tfidf", llm_backend="none", min_score=0.9))
    monkeypatch.setattr(api, "pipeline", lambda: pipeline)
    monkeypatch.setattr(api, "DB", tmp_path / "log.db")
    client = TestClient(api.app)
    assert client.post("/ask", json={"question": " "}).status_code == 422
    result = client.post("/ask", json={"question": "пчёлы"}).json()
    assert result["status"] == "unanswered"
    assert client.get("/unanswered").json()[0]["id"] == result["id"]
    assert client.post("/feedback", json={"id": result["id"], "rating": -1}).is_success
    assert client.post("/feedback", json={"id": "bad", "rating": 1}).status_code == 404
    (tmp_path / "second.md").write_text("вклад", encoding="utf-8")
    assert client.post("/reload").json()["chunks"] == 2
    assert client.get("/v1/models").json()["data"][0]["id"] == "finance-rag"
    payload = {"messages": [{"role": "user", "content": "вклад"}]}
    reply = client.post("/v1/chat/completions", json=payload).json()["choices"][0]["message"]["content"]
    assert "вклад" in reply and "second.md" not in reply
    payload["stream"] = True
    assert "data: [DONE]" in client.post("/v1/chat/completions", json=payload).text


def test_metric_denominators():
    cases = [Example("1", "test", "q", frozenset({"a"})), Example("2", "test", "x", frozenset())]
    scores = metrics(cases, [["b", "a"], []], 4)
    assert scores["hit@4"] == 1 and scores["mrr@4"] == 0.5
    assert scores["out_of_domain_accept_rate"] == 0


def test_key_stays_out_of_settings_repr_and_template(monkeypatch):
    from pathlib import Path

    monkeypatch.setenv("LLM_API_KEY", "dummy-secret-for-test")
    config = Settings()
    assert config.llm_api_key == "dummy-secret-for-test"
    assert config.llm_api_key not in repr(config)
    template = (Path(__file__).parents[1] / ".env.example").read_text(encoding="utf-8")
    assert [line for line in template.splitlines() if line.startswith("LLM_API_KEY=")] == ["LLM_API_KEY="]


def test_local_configuration(tmp_path):
    from setup_openrouter import configure

    env = tmp_path / ".env"
    env.write_text("TOP_K=4\nLLM_API_KEY=old\nLLM_BACKEND=ollama\n")
    with pytest.raises(ValueError):
        configure(tmp_path, "")
    assert "LLM_API_KEY=old" in env.read_text()
    configure(tmp_path, "sk-or-test-only")
    text = env.read_text()
    assert "TOP_K=4" in text and "LLM_BACKEND=openai" in text
    assert "LLM_MODEL=openrouter/free" in text
    assert "old" not in text and text.count("LLM_API_KEY=") == 1
    if os.name != "nt":
        assert env.stat().st_mode & 0o077 == 0


def test_mint_chat_assets():
    client = TestClient(api.app)
    home = client.get("/")
    assert home.is_success and "ФинГид" in home.text
    for asset in ("chat.js", "mint.css", "coins.svg"):
        assert client.get("/mint/" + asset).is_success
    assert client.get("/mint/.env").status_code == 404


def test_public_answer_keeps_paragraphs_and_hides_citations():
    from rag_bot.generator import public_answer
    answer = "Первый абзац [1].\n\nВторой [2] [1].\n\nИсточники\n[1] doc_010"
    assert public_answer(answer) == "Первый абзац.\n\nВторой."
    assert public_answer(INSUFFICIENT_CONTEXT) == INSUFFICIENT_CONTEXT


def test_private_sources_and_neutral_home(tmp_path, monkeypatch):
    hits = [SearchResult(Chunk("внутренний текст", "doc_010"), 1)]
    stub = SimpleNamespace(respond=lambda *_: ("Ответ [1].\n\nИсточники\n[1] doc_010", hits))
    monkeypatch.setattr(api, "pipeline", lambda: stub)
    monkeypatch.setattr(api, "DB", tmp_path / "log.db")
    client = TestClient(api.app)
    response = client.post("/ask", json={"question": "вопрос"}).json()
    assert response["answer"] == "Ответ." and "sources" not in response
    with api.database() as db:
        assert "doc_010" in db.execute("SELECT sources FROM queries").fetchone()[0]
    page = client.get("/").text
    assert "Здравствуйте!" in page and 'class="person"' not in page


def test_prompt_reloads_without_restart(tmp_path, monkeypatch):
    from rag_bot import generator
    prompt = tmp_path / "system.md"
    monkeypatch.setattr(generator, "PROMPT_FILE", prompt)
    seen = []

    def create(**kwargs):
        seen.append(kwargs["messages"][0]["content"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="НЕТ"))])

    model = Generator("", None, "test", 0)
    model.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    for instruction in ["Коротко", "Подробно"]:
        prompt.write_text(instruction, encoding="utf-8")
        assert model.answer("Что такое вальс?", [SearchResult(Chunk("Банк", "a"), 1)]) == INSUFFICIENT_CONTEXT
    assert seen == ["Коротко", "Подробно"]
