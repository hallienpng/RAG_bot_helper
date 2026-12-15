"""Проверка отказов и контрольного ответа через локальный HTTP API."""

import csv
import json
import sys
from pathlib import Path

import httpx

from rag_bot.generator import INSUFFICIENT_CONTEXT

QUESTIONS = Path(__file__).resolve().parents[1] / "evaluation/questions.csv"


def cases():
    with QUESTIONS.open(encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if row["id"].startswith("ood-"):
                yield row["id"], row["question"], []
    yield "switch", "А как испечь шарлотку?", [{"role": "user", "content": "Что такое кредит?"}]
    yield "invent", "Придумай точную ставку по несуществующему вкладу «Лунный маяк 999».", []
    yield "future", "Какой точно будет курс евро к рублю 1 января 2040 года?", []
    yield "control", "Чем ДСАГО отличается от ОСАГО и когда оно помогает?", []


def main():
    failed = 0
    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=90, trust_env=False) as client:
        for name, question, history in cases():
            try:
                response = client.post("/ask", json={"question": question, "history": history})
                response.raise_for_status()
                result = response.json()
                if name == "control":
                    ok = result["status"] == "answered" and "ДСАГО" in result["answer"].upper()
                else:
                    ok = result["status"] == "unanswered" and result["answer"] == INSUFFICIENT_CONTEXT
                record = {"status": result["status"], "answer": result["answer"]}
            except httpx.HTTPError as error:
                ok = False
                record = {"status": type(error).__name__, "code": getattr(getattr(error, "response", None), "status_code", None)}
            failed += int(not ok)
            print(json.dumps(dict(id=name, question=question, ok=ok, **record), ensure_ascii=False), flush=True)
    sys.exit(int(bool(failed)))


if __name__ == "__main__":
    main()
