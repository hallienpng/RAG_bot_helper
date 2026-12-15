"""Прогон для ручной проверки. Эталоны и подсказки в модель не отправляются."""

import csv
import json
from pathlib import Path
from time import perf_counter

from rag_bot.pipeline import RAGPipeline


def main():
    pipeline = RAGPipeline()
    with Path("evaluation/gold.csv").open(encoding="utf-8") as file:
        for case in csv.DictReader(file):
            evidence = [c for c in pipeline.retriever.chunks
                        if c.source == case["source"] and case["evidence"] in c.text]
            if not evidence:
                raise ValueError(f"В корпусе нет подтверждения для {case['id']}")
            start = perf_counter()
            answer = pipeline.ask(case["question"])
            print(json.dumps({"id": case["id"], "response": answer,
                              "seconds": round(perf_counter() - start, 2),
                              "source_in_answer": case["source"] in answer}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
