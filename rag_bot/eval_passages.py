"""Сравнение фрагментов, реально переданных генератору, без вызова LLM."""

import csv
import json
from functools import lru_cache
from pathlib import Path
from statistics import mean

from rag_bot.advanced import AdvancedRetriever
from rag_bot.config import settings
from rag_bot.finance_data import load_annotations, load_finance_chunks
from rag_bot.generator import build_context
from rag_bot.ollama import OllamaEmbedder
from rag_bot.reranker import CrossEncoder
from rag_bot.retriever import ArticleRetriever, FaissRetriever


def evidence_rank(hits, case):
    return next((rank for rank, h in enumerate(hits, 1)
                 if h.chunk.source == case["source"] and case["evidence"] in h.chunk.text), 0)


def limited_hit(hits, case, budget=3200):
    """Проверяем попадание в первые budget символов в порядке фактического промпта."""
    for rank, hit in enumerate(hits, 1):
        if hit.chunk.source != case["source"]:
            continue
        position = hit.chunk.text.find(case["evidence"])
        if position < 0:
            continue
        start = len(build_context(hits[:rank])) - len(hit.chunk.text)
        if start + position + len(case["evidence"]) <= budget:
            return True
    return False


def main():
    dataset = settings.finance_dataset
    chunks = load_finance_chunks(dataset, 800, 100)
    embed = OllamaEmbedder(settings.ollama_url, settings.embed_model)
    embed.embed_query = lru_cache(None)(embed.embed_query)
    dense = FaissRetriever(chunks, embed, settings.index_dir, 32)
    annotations = FaissRetriever(load_annotations(dataset), embed, settings.index_dir, 32)
    encoder = CrossEncoder()
    predict = encoder.scores
    cached = lru_cache(None)(predict)
    encoder.scores = lambda q, texts: cached(q, tuple(texts))
    base = (dense, annotations, .54)
    models = {"article": ArticleRetriever(*base)}
    for name, rerank, parent, tags in [
            ("tags", False, False, True), ("parent", False, True, False),
            ("rerank", True, False, False), ("rerank_parent", True, True, False),
            ("all", True, True, True), ("guarded", True, True, False),
            ("advanced", True, True, False)]:
        models[name] = AdvancedRetriever(*base, reranker=encoder if rerank else None,
                                         parent_size=1450 if parent else 0, auto_tags=tags, keep_best=name in {"guarded", "advanced"},
                                         keep_annotation=name == "advanced")
    cases = []
    for path in ["gold", "passages", "holdout"]:
        with Path(f"evaluation/{path}.csv").open(encoding="utf-8") as f:
            cases.extend(csv.DictReader(f))
    with Path("evaluation/questions.csv").open(encoding="utf-8") as f:
        negatives = [r for r in csv.DictReader(f) if not r["relevant_sources"]]
    report = {}
    for name, model in models.items():
        rows = []
        for case in cases:
            if not any(c.source == case["source"] and case["evidence"] in c.text for c in chunks):
                raise ValueError(case["id"])
            hits = model.search(case["question"], 4, .60)
            rows.append(dict(id=case["id"], rank=evidence_rank(hits, case),
                             chars=sum(len(h.chunk.content) for h in hits),
                             hit3200=limited_hit(hits, case),
                             tags=model.match_tags(case["question"]) if getattr(model,"auto_tags",False) else [],
                             documents=[h.chunk.source for h in hits]))
        ranks = [r["rank"] for r in rows]
        metrics = dict(hit1=ranks.count(1), hit4=sum(bool(r) for r in ranks),
                       mrr4=round(mean(1/r if r else 0 for r in ranks), 4),
                       chars=round(mean(r["chars"] for r in rows)),
                       hit3200=sum(r["hit3200"] for r in rows),
                       false_accepts=sum(bool(model.search(c["question"], 4, .60)) for c in negatives))
        for key, group in [("initial", ranks[:24]), ("additional", ranks[24:])]:
            metrics[key] = dict(n=len(group), hit1=group.count(1), hit4=sum(bool(r) for r in group),
                                mrr4=round(mean(1/r if r else 0 for r in group), 4))
        print(name, metrics, ranks, flush=True)
        report[name] = dict(metrics=metrics, queries=rows)
    Path("results").mkdir(exist_ok=True)
    Path("results/passages.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
