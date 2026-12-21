"""Hit@k и MRR по сохранённому прогону pipeline: модель и поиск заново не запускаются."""

import json
import sys
from pathlib import Path

from rag_bot.evaluate import Example, metrics


def main() -> None:
    rows = [json.loads(line) for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if line.strip()]
    examples = [Example(r["id"], "test", r["question"],
                        frozenset(s.strip() for s in r["source"].split(";") if s.strip())) for r in rows]
    result = metrics(examples, [r["retrieved_sources"] for r in rows], 4)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
