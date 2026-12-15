"""Импорт корпуса AI for Finance Hack с разбивкой по разделам."""

import ast
import csv
import html
import re
from collections.abc import Iterator
from pathlib import Path

from rag_bot.loader import Chunk

HEADING = re.compile(r"^[ \t]{0,3}(#{1,6})[ \t]+(.+?)\s*#*\s*$")
SENTENCE_END = re.compile(r"[.!?;](?=\s)")


def clean_markdown_text(text: str) -> str:
    text = html.unescape(text).replace("\u200b", "").replace("\u00a0", " ").replace("\r\n", "\n")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"!\[[^\]\n]*\]\([^\n)]*\)", "", text)
    text = re.sub(r"\[([^\]\n]+)\]\([^\n)]*\)", r"\1", text)
    text = re.sub(r"(\*{1,2}|_{1,2}|\x60{1,3})([^\n]+?)\1", r"\2", text)
    text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def parse_sections(text: str) -> Iterator[tuple[str, str]]:
    """Сохраняет цепочку заголовков для каждого подраздела."""
    headings: list[tuple[int, str]] = []
    body: list[str] = []
    for line in text.splitlines():
        match = HEADING.match(line)
        if match is None:
            body.append(line)
            continue
        if any(line.strip() for line in body):
            yield " / ".join(title for _, title in headings), "\n".join(body)
        body = []
        level = len(match[1])
        while headings and headings[-1][0] >= level:
            headings.pop()
        headings.append((level, clean_markdown_text(match[2])))
    if any(line.strip() for line in body):
        yield " / ".join(title for _, title in headings), "\n".join(body)


def chunk_section(text: str, chunk_size: int, overlap: int) -> Iterator[str]:
    for _, piece in _pieces(text, chunk_size, overlap):
        yield piece


def _pieces(text: str, chunk_size: int, overlap: int):
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            lower = start + max(overlap + 1, chunk_size // 2)
            paragraph_end = text.rfind("\n\n", lower, end)
            sentence_end = max((match.end() for match in SENTENCE_END.finditer(text, lower, end)), default=-1)
            word_end = max(text.rfind(" ", lower, end), text.rfind("\n", lower, end))
            end = next((boundary for boundary in (paragraph_end, sentence_end, word_end) if boundary >= lower), end)
        piece = text[start:end].strip()
        if piece:
            yield start + len(text[start:end]) - len(text[start:end].lstrip()), piece
        if end == len(text):
            break
        start = end - overlap
        if start > 0 and not text[start - 1].isspace() and not text[start].isspace():
            space = re.search(r"\s", text[start:end])
            if space:
                start += space.end()


def load_finance_chunks(path: Path, chunk_size: int, overlap: int) -> list[Chunk]:
    """Читает исходный CSV и сохраняет идентификатор каждой статьи."""
    if not 0 <= overlap < chunk_size:
        raise ValueError("Требуется 0 <= CHUNK_OVERLAP < CHUNK_SIZE.")
    chunks = []
    seen_sources = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"id", "text"}.issubset(rows.fieldnames or ()):
            raise ValueError(f"{path}: в корпусе нужны столбцы id и text.")
        for row in rows:
            source = (row["id"] or "").strip()
            body = (row["text"] or "").strip()
            if not source or not body or source in seen_sources:
                raise ValueError(f"{path}, строка {rows.line_num}: пустой текст, пустой или повторный id.")
            seen_sources.add(source)
            tags = ast.literal_eval(row.get("tags") or "[]")
            if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
                raise ValueError(f"Некорректные теги у {source}")
            for section_id, (title, section) in enumerate(parse_sections(body)):
                parent = clean_markdown_text(section)
                for offset, piece in _pieces(parent, chunk_size, overlap):
                    chunks.append(Chunk(piece, source, title, tuple(tags), parent, offset, section_id))
    return chunks


def load_annotations(path: Path) -> list[Chunk]:
    """Короткие описания статей для дополнительного поиска по ситуации пользователя."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [
            Chunk(clean_markdown_text(row["annotation"]), row["id"].strip(), "Аннотация")
            for row in csv.DictReader(stream) if (row.get("annotation") or "").strip()
        ]
