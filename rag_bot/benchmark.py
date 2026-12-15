"""Проверка фактической конфигурации, включая режим article."""

import json
from pathlib import Path

from rag_bot.config import settings
from rag_bot.evaluate import load_examples, metrics
from rag_bot.pipeline import RAGPipeline


def main():
    pipeline = RAGPipeline()
    examples = load_examples(Path("evaluation/questions.csv"))
    report = {"mode": settings.retrieval_mode, "size": settings.chunk_size,
              "min_score": settings.min_score, "annotation_min_score": settings.annotation_min_score}
    for split in ("dev", "test"):
        subset = [e for e in examples if e.split == split]
        predictions = [[r.chunk.source for r in pipeline.retriever.search(
            e.question, settings.top_k, settings.min_score)] for e in subset]
        report[split] = metrics(subset, predictions, settings.top_k)
        report[split + "_predictions"] = dict(zip([e.id for e in subset], predictions))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
