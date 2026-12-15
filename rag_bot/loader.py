"""Модуль 1. Загрузка документов базы знаний и разбиение их на фрагменты (чанки)."""

from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup
from docx import Document
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx", ".html", ".htm"}


@dataclass
class Chunk:
    text: str
    source: str  # имя файла или id статьи из корпуса
    title: str = ""
    tags: tuple[str, ...] = ()
    parent: str = ""
    offset: int = 0
    section_id: int = 0

    @property
    def content(self) -> str:
        return f"{self.title}\n{self.text}" if self.title else self.text


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(path)
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    if path.suffix.lower() == ".docx":
        document = Document(path)
        blocks = []
        for block in document.iter_inner_content():
            if hasattr(block, "rows"):
                blocks.extend(" / ".join(c.text for c in row.cells) for row in block.rows)
            else:
                style = block.style.name
                prefix = "#" * int(style[-1]) + " " if style.startswith("Heading ") and style[-1].isdigit() else ""
                blocks.append(prefix + block.text)
        return "\n\n".join(blocks)
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() in {".htm", ".html"}:
        soup = BeautifulSoup(text, "html.parser")
        for tag in soup.select("script,style,nav,footer,head"):
            tag.decompose()
        for heading in soup.select("h1,h2,h3,h4,h5,h6"):
            heading.replace_with("#" * int(heading.name[1]) + " " + heading.get_text(" ", strip=True))
        return soup.get_text("\n", strip=True)
    return text


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    from rag_bot.finance_data import chunk_section

    if not 0 <= overlap < chunk_size:
        raise ValueError("Требуется 0 <= overlap < chunk_size")
    return list(chunk_section(text, chunk_size, overlap))


def load_chunks(knowledge_dir: Path, chunk_size: int, overlap: int) -> list[Chunk]:
    from rag_bot.finance_data import clean_markdown_text, parse_sections

    if not knowledge_dir.exists():
        raise FileNotFoundError(f"Папка с базой знаний не найдена: {knowledge_dir}")
    if not knowledge_dir.is_dir():
        raise NotADirectoryError(knowledge_dir)
    chunks = []
    for path in sorted(knowledge_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        source = path.relative_to(knowledge_dir).as_posix()
        for title, body in parse_sections(read_file(path)):
            if path.suffix.lower() == ".md":
                body = clean_markdown_text(body)
            for piece in split_text(body, chunk_size, overlap):
                chunks.append(Chunk(piece, source, title))
    return chunks
