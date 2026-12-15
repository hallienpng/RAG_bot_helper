from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from rag_bot import api
from rag_bot.advanced import AdvancedRetriever, expand
from rag_bot.eval_passages import evidence_rank
from rag_bot.finance_data import load_finance_chunks
from rag_bot.loader import Chunk
from rag_bot.retriever import SearchResult


def test_parent_includes_child_and_never_leaks_next_section(tmp_path):
    path = tmp_path / "source.csv"
    path.write_text('id,tags,text\na,"[\'Банки\']","## Раздел\n' + "один два три " * 90
                    + '\n## Другой\nлишний текст"\n', encoding="utf-8")
    chunks = load_finance_chunks(path, 120, 25)
    for c in chunks[:-1]:
        assert c.tags == ("Банки",)
        assert c.parent[c.offset:c.offset+len(c.text)] == c.text
        parent = expand(c, 270)
        assert c.text in parent.text and len(parent.text) <= 270
        assert "лишний" not in parent.text
    assert len(expand(chunks[3], 270).text) > 120


class ReverseOrder:
    def scores(self, query, texts):
        return list(range(len(texts)))


def model(**kwargs):
    chunks = [Chunk(str(i), str(i), "Заголовок", ("Вклады",) if i == 0 else ("Банки",))
              for i in range(5)]
    return AdvancedRetriever(SimpleNamespace(chunks=chunks), None, .54, **kwargs)


def test_tag_filter_covers_annotation_and_does_not_fall_back():
    m = model()
    assert m.match_tags("Как открыть вклад?") == ["Вклады"]
    assert m.match_tags("банковские услуги") == []
    hits = m.select("q", [(1, .9), (0, .7)], [("1", .9)], 4, .6, {"0"})
    assert [h.chunk.source for h in hits] == ["0"]
    assert not m.select("q", [(1, .9)], [("1", .9)], 4, .6, set())


@pytest.mark.parametrize("keep,order", [(True, ["4", "3", "2", "0"]), (False, ["4", "3", "2", "1"])])
def test_rerank_and_protect_first_dense(keep, order):
    m = model(reranker=ReverseOrder(), keep_best=keep)
    hits = m.select("q", [(i, .95-i*.05) for i in range(5)], [], 4, .6, None)
    assert [h.chunk.source for h in hits] == order
    assert not m.select("q", [(1, .1)], [], 4, .6, None)


def test_article_without_evidence_is_a_miss():
    hits = [SearchResult(Chunk("другой раздел", "A"), .9), SearchResult(Chunk("цитата", "B"), .8)]
    case = dict(source="A", evidence="цитата")
    assert evidence_rank(hits, case) == 0
    hits.append(SearchResult(Chunk("важная цитата", "A"), .7))
    assert evidence_rank(hits, case) == 3


def test_tag_contract(tmp_path, monkeypatch):
    def respond(q, history, *, tag):
        assert tag == "Банки"
        return "Ответ", []
    stub = SimpleNamespace(retriever=model(), respond=respond)
    monkeypatch.setattr(api, "DB", tmp_path/"db")
    monkeypatch.setattr(api, "pipeline", lambda: stub)
    client = TestClient(api.app)
    assert client.get("/tags").json() == ["Банки", "Вклады"]
    assert client.post("/ask", json={"question": "вопрос", "tag": "Банки"}).is_success
    assert client.post("/ask", json={"question": "вопрос", "tag": "нет"}).status_code == 422


def test_preserve_annotation_and_dense_when_both_would_be_lost():
    m = model(reranker=ReverseOrder(), keep_best=True, keep_annotation=True)
    hits = m.select("q", [(i, .95-i*.05) for i in range(5)], [("1", .8)], 2, .6, None)
    assert {h.chunk.source for h in hits} == {"0", "1"}


def test_skip_duplicate_parents():
    m = model(parent_size=20)
    m.chunks[0] = Chunk("один", "a", "тема", parent="один два")
    m.chunks[1] = Chunk("два", "a", "тема", parent="один два", offset=5)
    hits = m.select("q", [(0, .9), (1, .8), (2, .7)], [], 3, .6, None)
    assert [h.chunk.text for h in hits] == ["один два", "2"]


def test_context_budget_counts_labels_and_separators():
    from rag_bot.eval_passages import limited_hit
    from rag_bot.generator import build_context
    hits = [SearchResult(Chunk("один", "A"), .9), SearchResult(Chunk("два", "B", "тема"), .8)]
    case = dict(source="B", evidence="два")
    chars = len(build_context(hits))
    assert limited_hit(hits, case, chars)
    assert not limited_hit(hits, case, chars-1)


def test_definition_focus_uses_exact_term_and_keeps_multi_part_questions():
    from rag_bot.generator import focus_definition
    definition = "Счет эскроу — это условный счет.\n\nДеньги получит продавец."
    hits = [SearchResult(Chunk("Порядок открытия", "a"), .8),
            SearchResult(Chunk(definition + "\n\nПример с покупателем.", "b"), .7)]
    selected = focus_definition("Что такое счёт эскроу?", hits)
    assert len(selected) == 1 and selected[0].chunk.text == definition
    assert focus_definition("Что такое счёт эскроу и сколько он стоит?", hits) == hits
    assert focus_definition("Что такое счёт?", hits) == hits
    assert "Пример" in hits[1].chunk.text
