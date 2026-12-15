"""Подбор параметров retrieval на dev и однократная оценка выбранных настроек на test."""

import argparse
import csv
import hashlib
import itertools
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

from rag_bot.config import PROJECT_ROOT, settings
from rag_bot.finance_data import load_finance_chunks
from rag_bot.loader import Chunk
from rag_bot.ollama import OllamaEmbedder
from rag_bot.retriever import CandidateLists, FaissRetriever, TfidfRetriever, fuse


@dataclass(frozen=True)
class Example:
    id: str
    split: str
    question: str
    relevant: frozenset[str]


@dataclass(frozen=True)
class Parameters:
    mode: str
    chunk_size: int
    top_k: int
    min_score: float
    lexical_min_score: float | None = None


def load_examples(path: Path) -> list[Example]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [
            Example(row["id"], row["split"], row["question"], frozenset(row["relevant_sources"].split()))
            for row in csv.DictReader(stream)
        ]


def metrics(examples: list[Example], predictions: list[list[str]], top_k: int) -> dict:
    ranks = []
    false_accepts = []
    for example, sources in zip(examples, predictions, strict=True):
        if example.relevant:
            ranks.append(next((i for i, source in enumerate(sources, 1) if source in example.relevant), 0))
        else:
            false_accepts.append(bool(sources))

    if not ranks or not false_accepts:
        raise ValueError("В каждом сплите нужны размеченные вопросы и вопросы вне темы.")
    hits = {f"hit@{k}": sum(0 < rank <= k for rank in ranks) / len(ranks) for k in sorted({1, 3, top_k})}
    reciprocal = {
        f"mrr@{k}": sum(1 / rank for rank in ranks if 0 < rank <= k) / len(ranks)
        for k in sorted({3, top_k})
    }
    return {
        "positive": len(ranks),
        "out_of_domain": len(false_accepts),
        **hits,
        **reciprocal,
        "out_of_domain_accept_rate": sum(false_accepts) / len(false_accepts),
    }


def predict(
    config: Parameters, chunks: list[Chunk], candidates: list[CandidateLists], candidate_k: int,
) -> list[list[str]]:
    predictions = []
    limit = max(candidate_k, config.top_k)
    for lists in candidates:
        if config.mode == "hybrid":
            ranking = fuse(
                CandidateLists(lists.lexical[:limit], lists.dense[:limit]),
                config.min_score,
                config.lexical_min_score,
            )
        else:
            ranking = lists.lexical if config.mode == "tfidf" else lists.dense
        predictions.append([
            chunks[index].source for index, score in ranking[:config.top_k]
            if config.mode == "hybrid" or score >= config.min_score
        ])
    return predictions


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=settings.finance_dataset or PROJECT_ROOT / "data/train_data.csv")
    parser.add_argument("--questions", type=Path, default=PROJECT_ROOT / "evaluation/questions.csv")
    parser.add_argument("--modes", nargs="+", choices=("tfidf", "dense", "hybrid"), default=["tfidf", "dense", "hybrid"])
    parser.add_argument("--sizes", nargs="+", type=int, default=[800, 1100])
    parser.add_argument("--overlap", type=int, default=100)
    parser.add_argument("--top-k", nargs="+", type=int, default=[3, 4, 5])
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = get_args()
    if min(args.top_k) < 3 or settings.candidate_k < 1:
        raise ValueError("Для отчёта Hit@3 нужны TOP_K >= 3 и положительное CANDIDATE_K.")
    examples = load_examples(args.questions)
    if {example.split for example in examples} != {"dev", "test"}:
        raise ValueError("В разметке должны быть сплиты dev и test.")
    dev = [example for example in examples if example.split == "dev"]
    test = [example for example in examples if example.split == "test"]
    needs_dense = any(mode != "tfidf" for mode in args.modes)
    needs_lexical = any(mode != "dense" for mode in args.modes)
    embedder = OllamaEmbedder(settings.ollama_url, settings.embed_model) if needs_dense else None
    limit = max(settings.candidate_k, *args.top_k)
    thresholds = {"tfidf": [.05, .12, .18, .24, .30], "dense": [.36, .42, .48, .54, .60, .66]}
    thresholds["hybrid"] = thresholds["dense"]

    corpora = {}
    grid = []
    previous_dense = None
    for size in args.sizes:
        chunks = load_finance_chunks(args.dataset, size, args.overlap)
        unknown = set().union(*(example.relevant for example in examples)) - {chunk.source for chunk in chunks}
        if unknown:
            raise ValueError(f"В разметке указаны отсутствующие источники: {sorted(unknown)}")
        logging.info("CHUNK_SIZE=%d: %d чанков", size, len(chunks))
        lexical = TfidfRetriever(chunks) if needs_lexical else None
        dense = None
        if embedder is not None:
            dense = FaissRetriever(chunks, embedder, settings.index_dir, settings.embed_batch_size, reuse=previous_dense)
            previous_dense = dense
        dev_candidates = [
            CandidateLists(
                lexical.candidates(example.question, limit) if lexical else [],
                dense.candidates(example.question, limit) if dense else [],
            )
            for example in dev
        ]
        corpora[size] = (chunks, lexical, dense)
        for mode in args.modes:
            lexical_thresholds = [.12, .18, .24, .30, .36] if mode == "hybrid" else [None]
            for k, threshold, lexical_threshold in itertools.product(args.top_k, thresholds[mode], lexical_thresholds):
                config = Parameters(mode, size, k, threshold, lexical_threshold)
                predictions = predict(config, chunks, dev_candidates, settings.candidate_k)
                scores = metrics(dev, predictions, k)
                utility = scores[f"hit@{k}"] - 0.5 * scores["out_of_domain_accept_rate"]
                grid.append((config, scores, utility))

    report = {
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "questions_sha256": hashlib.sha256(args.questions.read_bytes()).hexdigest(),
        "embedding_model": settings.embed_model if needs_dense else None,
        "embedding_digest": embedder.model_digest() if embedder else None,
        "chunk_overlap": args.overlap,
        "candidate_k": settings.candidate_k,
        "selection": "max(dev Hit@k - 0.5 * dev OOD accept), then MRR@k, then lower k and fewer chunks",
        "dev_grid": [
            {"parameters": asdict(config), "dev": scores, "dev_utility": utility}
            for config, scores, utility in grid
        ],
        "runs": [],
    }
    test_candidates = {}
    for mode in args.modes:
        config, dev_metrics, utility = max(
            (entry for entry in grid if entry[0].mode == mode),
            key=lambda entry: (entry[2], entry[1][f"mrr@{entry[0].top_k}"], -entry[0].top_k,
                               -len(corpora[entry[0].chunk_size][0])),
        )
        chunks, lexical, dense = corpora[config.chunk_size]
        if config.chunk_size not in test_candidates:
            test_candidates[config.chunk_size] = [
                CandidateLists(
                    lexical.candidates(example.question, limit) if lexical else [],
                    dense.candidates(example.question, limit) if dense else [],
                )
                for example in test
            ]
        predictions = predict(config, chunks, test_candidates[config.chunk_size], settings.candidate_k)
        report["runs"].append({
            "parameters": asdict(config), "chunks": len(chunks), "dev_utility": utility,
            "dev": dev_metrics, "test": metrics(test, predictions, config.top_k),
            "test_predictions": [
                {"id": example.id, "relevant": sorted(example.relevant), "retrieved": sources}
                for example, sources in zip(test, predictions, strict=True)
            ],
        })
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
