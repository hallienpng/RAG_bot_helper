"""Оценка генерации на 12 эталонных вопросах (evaluation/gold.csv).

Режимы:
  oracle   — модель получает только фрагменты с подтверждающей цитатой. Проверяет генерацию отдельно от поиска.
  pipeline — полный путь: поиск, focus_definition, генерация. Так отвечает бот.

Эталонные ответы в модель не передаются. Ошибка на одном вопросе записывается и не прерывает прогон.

Примеры:
  python -m rag_bot.evaluate_generation run --mode oracle --prompt system_v1.md --label v1
  python -m rag_bot.evaluate_generation run --mode oracle --prompt system.md --label v2
  python -m rag_bot.evaluate_generation summary evaluation/review_v1.csv evaluation/review_v2.csv
"""

import argparse
import csv
import hashlib
import json
import statistics
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter, sleep

from openai import RateLimitError

from rag_bot.config import PROJECT_ROOT, Settings
from rag_bot.finance_data import load_finance_chunks
from rag_bot.generator import SOURCES_SECTION, Generator, public_answer
from rag_bot.retriever import SearchResult

EVALUATION_DIR = PROJECT_ROOT / "evaluation"
GOLD_PATH = EVALUATION_DIR / "gold.csv"
DATASET_PATH = PROJECT_ROOT / "data" / "train_data.csv"
VERDICTS = ("верно", "частично", "неверно")
REVIEW_FIELDS = ["id", "question", "reference_answer", "answer", "status", "seconds",
                 "verdict", "missing", "unsupported", "extra", "comment"]


def read_cases(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"id", "source", "question", "answer", "evidence"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path}: нужны столбцы {', '.join(sorted(required))}")
    return rows


def oracle_hits(chunks, case: dict) -> list[SearchResult]:
    hits = [SearchResult(chunk, 1.0) for chunk in chunks
            if chunk.source == case["source"] and case["evidence"] in chunk.text]
    if not hits:
        raise ValueError(f"В корпусе нет подтверждающей цитаты для вопроса {case['id']}")
    return hits


def case_sources(case: dict) -> list[str]:
    """ID статей из эталона: несколько пишутся через «;», пусто — ответа в базе нет."""
    return [item.strip() for item in case["source"].split(";") if item.strip()]


def cited_sources(answer: str) -> list[str]:
    """ID статей из служебного списка источников внутреннего ответа."""
    section = answer.partition(SOURCES_SECTION)[2]
    return [line.split()[1] for line in section.splitlines() if line.startswith("[") and len(line.split()) > 1]


def prompt_fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def validate(settings: Settings) -> None:
    if settings.llm_backend == "none":
        raise ValueError("Для оценки генерации нужен LLM_BACKEND=openai или ollama.")
    if settings.llm_backend == "openai" and not settings.llm_api_key:
        raise ValueError("LLM_API_KEY не задан в .env.")


def is_rate_limit(error: Exception) -> bool:
    return isinstance(error, RateLimitError) or "429" in str(error)


def run_experiment(settings: Settings, generator: Generator, *, mode: str = "oracle",
                   pipeline=None, dataset_path: Path = DATASET_PATH, gold_path: Path = GOLD_PATH,
                   output_path: Path, prompt_path: Path, pause: float = 0, rate_limit_retries: int = 3,
                   rate_limit_wait: float = 30, wait=sleep, only: set[str] | None = None) -> list[dict]:
    """Прогоняет эталонные вопросы и пишет по строке JSONL на вопрос сразу после ответа.

    pause — секунды между вопросами, чтобы не упираться в поминутный лимит провайдера.
    При ошибке 429 вопрос повторяется до rate_limit_retries раз после ожидания rate_limit_wait секунд.
    only — ID вопросов для повторного прогона. Их ответы заменяют прежние в output_path, остальные сохраняются.
    """
    validate(settings)
    if mode not in {"oracle", "pipeline"}:
        raise ValueError("mode должен быть oracle или pipeline")
    cases = read_cases(gold_path)
    order = [case["id"] for case in cases]
    if only:
        unknown = sorted(set(only) - set(order))
        if unknown:
            raise ValueError(f"В {gold_path.name} нет вопросов {unknown}")
        cases = [case for case in cases if case["id"] in only]
    chunks = load_finance_chunks(dataset_path, settings.chunk_size, settings.chunk_overlap)
    # Цитаты нужны только режиму oracle и проверяются до запросов к API.
    prepared = [(case, oracle_hits(chunks, case) if mode == "oracle" else []) for case in cases]

    config = {
        "mode": mode, "backend": settings.llm_backend, "requested_model": settings.llm_model,
        "temperature": settings.llm_temperature, "prompt": prompt_path.name,
        "prompt_sha256": prompt_fingerprint(prompt_path),
        "retrieval_mode": settings.retrieval_mode if mode == "pipeline" else None,
        "top_k": settings.top_k if mode == "pipeline" else None,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    target = output_path.with_suffix(".part.jsonl") if only else output_path
    with target.open("w", encoding="utf-8", newline="\n") as output:
        for case, evidence_hits in prepared:
            record = {"id": case["id"], "question": case["question"], "reference_answer": case["answer"],
                      "source": case["source"], **config}
            if records and pause:
                wait(pause)
            attempts = 0
            started = perf_counter()
            try:
                if mode == "oracle":
                    hits = evidence_hits
                else:
                    hits = pipeline.retrieve(case["question"])
                    record["retrieved_sources"] = [hit.chunk.source for hit in hits]
                    sources = case_sources(case)
                    record["source_retrieved"] = any(
                        hit.chunk.source in sources for hit in hits) if sources else None
                    record["evidence_retrieved"] = any(
                        hit.chunk.source in sources and case["evidence"] in hit.chunk.text
                        for hit in hits) if case["evidence"] else None
                while True:
                    attempts += 1
                    started = perf_counter()  # время ответа без ожидания лимита
                    try:
                        result = generator.generate(case["question"], hits)
                        break
                    except Exception as error:
                        if attempts > rate_limit_retries or not is_rate_limit(error):
                            raise
                        print(f"{case['id']}: лимит провайдера, жду {rate_limit_wait:g} с", file=sys.stderr, flush=True)
                        wait(rate_limit_wait)
                record.update(status=result.status, actual_model=result.model,
                              finish_reason=result.finish_reason, response=result.text,
                              raw_response=getattr(result, "raw", None),
                              answer=public_answer(result.text),
                              source_cited=any(item in cited_sources(result.text) for item in case_sources(case))
                              if case_sources(case) else None, error=None)
            except Exception as error:  # сбой провайдера учитывается отдельно от содержательных ошибок
                record.update(status="error", actual_model=None, finish_reason=None, response="", raw_response=None,
                              answer="", source_cited=False, error=f"{type(error).__name__}: {error}"[:300])
            record["seconds"] = round(perf_counter() - started, 2)
            record["attempts"] = attempts
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            records.append(record)
            print(f"{record['id']}: {record['status']} ({record['seconds']} с)", file=sys.stderr, flush=True)
    if not only:
        return records
    previous = {}
    if output_path.exists():
        with output_path.open(encoding="utf-8") as stream:
            previous = {row["id"]: row for row in map(json.loads, filter(str.strip, stream))}
    previous.update({record["id"]: record for record in records})
    merged = [previous[case_id] for case_id in order if case_id in previous]
    with output_path.open("w", encoding="utf-8", newline="\n") as output:
        output.writelines(json.dumps(record, ensure_ascii=False) + "\n" for record in merged)
    target.unlink()
    return merged


def write_review(records: list[dict], path: Path) -> bool:
    """Таблица для ручной разметки. Существующую разметку не перезаписывает."""
    if path.exists():
        return False
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        for record in records:
            writer.writerow({field: record.get(field, "") for field in REVIEW_FIELDS})
    return True


def update_review(records: list[dict], path: Path) -> None:
    """Заменяет в таблице разметки строки перезапущенных вопросов, остальная разметка сохраняется."""
    if not path.exists():
        write_review(records, path)
        return
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    fresh = {record["id"]: {field: record.get(field, "") for field in REVIEW_FIELDS} for record in records}
    rows = [fresh.pop(row["id"], row) for row in rows] + list(fresh.values())
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def summarize(path: Path) -> dict:
    """Сводка по размеченной таблице."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    unknown = sorted({row["verdict"] for row in rows} - set(VERDICTS) - {""})
    if unknown:
        raise ValueError(f"{path}: неизвестные оценки {unknown}. Допустимо: {', '.join(VERDICTS)}")
    errors = [row for row in rows if row["status"] == "error"]
    seconds = [float(row["seconds"]) for row in rows if row["seconds"] and row["status"] != "error"]
    statuses = {}
    for row in rows:
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
    return {
        "file": path.name, "questions": len(rows),
        **{verdict: sum(row["verdict"] == verdict for row in rows) for verdict in VERDICTS},
        "not_marked": sum(not row["verdict"] for row in rows if row["status"] != "error"),
        "with_unsupported_claims": sum(bool(row["unsupported"].strip()) for row in rows),
        "with_missing_parts": sum(bool(row["missing"].strip()) for row in rows),
        "connection_errors": len(errors),
        "statuses": statuses,
        "median_seconds": round(statistics.median(seconds), 2) if seconds else None,
        "max_seconds": max(seconds) if seconds else None,
        "goal_9_of_12": sum(row["verdict"] == "верно" for row in rows) >= 9,
    }


def comparison_table(paths: list[Path]) -> str:
    tables = []
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            tables.append({row["id"]: row for row in csv.DictReader(stream)})
    header = "| id | " + " | ".join(path.stem for path in paths) + " |"
    lines = [header, "|" + "---|" * (len(paths) + 1)]
    for case_id in tables[0]:
        cells = []
        for table in tables:
            row = table.get(case_id, {})
            cells.append(row.get("verdict") or row.get("status", "—"))
        lines.append(f"| {case_id} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_generator(settings: Settings, prompt_path: Path) -> Generator:
    return Generator(api_key=settings.llm_api_key, base_url=settings.llm_base_url, model=settings.llm_model,
                     temperature=settings.llm_temperature, backend=settings.llm_backend,
                     ollama_url=settings.ollama_url, timeout=settings.llm_timeout,
                     max_retries=settings.llm_max_retries, prompt_file=prompt_path)


def main(argv: list[str] | None = None) -> int:
    from rag_bot.pipeline import RAGPipeline, prompt_path as resolve_prompt

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="прогнать 12 эталонных вопросов")
    run.add_argument("--mode", choices=("oracle", "pipeline"), default="oracle")
    run.add_argument("--prompt", default=None, help="файл из rag_bot/prompts, по умолчанию LLM_PROMPT")
    run.add_argument("--label", required=True, help="метка прогона, например v1 или v2")
    run.add_argument("--gold", type=Path, default=GOLD_PATH)
    run.add_argument("--pause", type=float, default=0,
                     help="секунды между вопросами; для бесплатного Groq подойдёт 20")
    run.add_argument("--only", help="перезапустить только эти вопросы, через запятую: --only 07,11")
    summary = commands.add_parser("summary", help="сводка по размеченным таблицам")
    summary.add_argument("reviews", type=Path, nargs="+")
    args = parser.parse_args(argv)

    if args.command == "summary":
        try:
            for path in args.reviews:
                print(json.dumps(summarize(path), ensure_ascii=False, indent=2))
            if len(args.reviews) > 1:
                print(comparison_table(args.reviews))
        except (OSError, ValueError, KeyError) as error:
            print(f"Ошибка: {error}", file=sys.stderr)
            return 1
        return 0

    settings = Settings()
    try:
        prompt = resolve_prompt(args.prompt or settings.llm_prompt)
        settings = replace(settings, llm_prompt=prompt.name)
        validate(settings)
        dataset = settings.finance_dataset or DATASET_PATH
        pipeline = None
        if args.mode == "pipeline":
            pipeline = RAGPipeline(settings)
            generator = pipeline.generator
        else:
            generator = build_generator(settings, prompt)
        output = EVALUATION_DIR / f"generation_{args.label}_{args.mode}.jsonl"
        only = {item.strip() for item in args.only.split(",") if item.strip()} if args.only else None
        if only and not output.exists():
            raise ValueError(f"Для --only нужен прежний прогон {output.name}")
        records = run_experiment(settings, generator, mode=args.mode, pipeline=pipeline, dataset_path=dataset,
                                 gold_path=args.gold, output_path=output, prompt_path=prompt,
                                 pause=args.pause, only=only)
    except (OSError, ValueError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    review = EVALUATION_DIR / f"review_{args.label}_{args.mode}.csv"
    if only:
        update_review([record for record in records if record["id"] in only], review)
        created = True
    else:
        created = write_review(records, review)
    errors = sum(record["status"] == "error" for record in records)
    print(f"Ответы: {output}")
    print(f"Разметка: {review}" + ("" if created else " (уже существует, не перезаписана)"))
    if errors:
        print(f"Ошибок подключения: {errors}. Их можно перезапустить позже, содержательно они не оцениваются.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
