"""Поиск по чанкам с TF-IDF, FAISS и объединением рангов."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from rag_bot.loader import Chunk
from rag_bot.ollama import OllamaEmbedder


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


@dataclass
class CandidateLists:
    lexical: list[tuple[int, float]]
    dense: list[tuple[int, float]]


class TfidfRetriever:
    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("База знаний пуста. Проверьте каталог документов или исходный CSV.")
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True)
        self.matrix = self.vectorizer.fit_transform(c.content for c in chunks)

    def candidates(self, query: str, limit: int) -> list[tuple[int, float]]:
        query_vec = self.vectorizer.transform([query])
        # TfidfVectorizer нормализует строки по L2. Скалярное произведение равно косинусу.
        scores = (self.matrix @ query_vec.T).tocoo()
        return sorted(zip(scores.row.tolist(), scores.data.tolist()), key=lambda pair: (-pair[1], pair[0]))[:limit]

    def search(self, query: str, top_k: int, min_score: float = 0.0) -> list[SearchResult]:
        if top_k <= 0 or not query.strip():
            return []
        return [
            SearchResult(self.chunks[i], score)
            for i, score in self.candidates(query, top_k)
            if score >= min_score
        ]


def _normalized_vectors(values: list[list[float]]) -> np.ndarray:
    vectors = np.ascontiguousarray(values, dtype="float32")
    if vectors.ndim != 2 or not vectors.shape[1] or not np.isfinite(vectors).all():
        raise RuntimeError("Некорректная матрица эмбеддингов.")
    if (np.linalg.norm(vectors, axis=1) == 0).any():
        raise RuntimeError("Модель вернула нулевой эмбеддинг.")
    faiss.normalize_L2(vectors)
    return vectors


class FaissRetriever:
    def __init__(
        self, chunks: list[Chunk], embedder: OllamaEmbedder, cache_dir: Path, batch_size: int,
        reuse: FaissRetriever | None = None,
    ):
        if not chunks or batch_size < 1:
            raise ValueError("Для индекса FAISS нужны непустая база и EMBED_BATCH_SIZE > 0.")
        self.chunks = chunks
        self.embedder = embedder
        self.model_digest = embedder.model_digest()
        digest = hashlib.sha256(f"flat-ip-v1\\0{self.model_digest}".encode())
        for chunk in chunks:
            content = chunk.content.encode()
            digest.update(len(content).to_bytes(8, "big"))
            digest.update(content)
        if reuse is not None and reuse.model_digest != self.model_digest:
            reuse = None
        self.index = self._load_or_build(cache_dir / f"{digest.hexdigest()}.faiss", batch_size, reuse)

    def _load_or_build(self, path: Path, batch_size: int, reuse: FaissRetriever | None):
        if path.is_file():
            try:
                index = faiss.read_index(str(path))
                if isinstance(index, faiss.IndexFlatIP) and index.ntotal == len(self.chunks):
                    return index
            except RuntimeError:
                logging.warning("Не удалось прочитать кеш FAISS %s. Пересобираем индекс.", path)

        # При подборе размера чанка неизменившиеся фрагменты уже есть в первом индексе.
        cached_rows = {chunk.content: i for i, chunk in enumerate(reuse.chunks)} if reuse else {}
        index = None
        for start in range(0, len(self.chunks), batch_size):
            texts = [chunk.content for chunk in self.chunks[start : start + batch_size]]
            if reuse is None:
                vectors = _normalized_vectors(self.embedder.embed(texts))
            else:
                missing = list(dict.fromkeys(text for text in texts if text not in cached_rows))
                fresh = _normalized_vectors(self.embedder.embed(missing)) if missing else []
                new_vectors = dict(zip(missing, fresh, strict=True))
                vectors = np.stack([
                    reuse.index.reconstruct(cached_rows[text]) if text in cached_rows else new_vectors[text]
                    for text in texts
                ])
            if index is None:
                index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            if start == 0 or start // batch_size % 10 == 0 or index.ntotal == len(self.chunks):
                logging.info("FAISS: проиндексировано %d/%d чанков", index.ntotal, len(self.chunks))

        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            faiss.write_index(index, str(temporary))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return index

    def candidates(self, query: str, limit: int) -> list[tuple[int, float]]:
        vector = _normalized_vectors([self.embedder.embed_query(query)])
        if vector.shape[1] != self.index.d:
            raise RuntimeError("Размер эмбеддинга запроса не совпадает с индексом FAISS.")
        scores, indices = self.index.search(vector, min(limit, len(self.chunks)))
        return [(int(i), float(score)) for i, score in zip(indices[0], scores[0]) if i >= 0]

    def search(self, query: str, top_k: int, min_score: float = 0.0) -> list[SearchResult]:
        if top_k <= 0 or not query.strip():
            return []
        return [
            SearchResult(self.chunks[i], score)
            for i, score in self.candidates(query, top_k)
            if score >= min_score
        ]


def fuse(candidates: CandidateLists, min_score: float, lexical_min_score: float) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion по прошедшим порог кандидатам каждого канала."""
    combined: dict[int, float] = {}
    for channel, threshold in ((candidates.dense, min_score), (candidates.lexical, lexical_min_score)):
        for rank, (i, score) in enumerate(channel, start=1):
            if score < threshold:
                break
            combined[i] = combined.get(i, 0.0) + 1.0 / (60 + rank)
    return sorted(combined.items(), key=lambda pair: -pair[1])


class HybridRetriever:
    def __init__(self, lexical: TfidfRetriever, dense: FaissRetriever, candidate_k: int, lexical_min_score: float):
        self.chunks = dense.chunks
        self.lexical = lexical
        self.dense = dense
        self.candidate_k = candidate_k
        self.lexical_min_score = lexical_min_score

    def search(self, query: str, top_k: int, min_score: float = 0.0) -> list[SearchResult]:
        if top_k <= 0 or not query.strip():
            return []
        limit = max(self.candidate_k, top_k)
        candidates = CandidateLists(self.lexical.candidates(query, limit), self.dense.candidates(query, limit))
        ranking = fuse(candidates, min_score, self.lexical_min_score)
        return [SearchResult(self.chunks[i], score) for i, score in ranking[:top_k]]


class ArticleRetriever:
    """Резервирует место для лучшего раздела статьи, найденной по её аннотации."""

    def __init__(self, dense: FaissRetriever, annotations: FaissRetriever, threshold: float):
        self.chunks = dense.chunks
        self.dense = dense
        self.annotations = annotations
        self.threshold = threshold
        self.intros = {}
        for chunk in self.chunks:
            if not chunk.title:
                self.intros.setdefault(chunk.source, chunk.text.split("\n\n")[0])

    def search(self, query: str, top_k: int, min_score: float = 0.0) -> list[SearchResult]:
        if top_k <= 0 or not query.strip():
            return []
        vector = _normalized_vectors([self.dense.embedder.embed_query(query)])
        # Один запрос к эмбеддеру для обоих индексов. Полный поиск подходит для небольшого корпуса.
        scores, indices = self.dense.index.search(vector, len(self.chunks))
        found = [SearchResult(self.chunks[i], float(score))
                 for i, score in zip(indices[0, :top_k], scores[0, :top_k]) if score >= min_score]
        similarities, ids = self.annotations.index.search(vector, 1)
        if similarities[0, 0] < self.threshold:
            return found
        source = self.annotations.chunks[ids[0, 0]].source
        if not any(result.chunk.source == source for result in found):
            for i, score in zip(indices[0], scores[0]):
                if self.chunks[i].source == source:
                    found.insert(1, SearchResult(self.chunks[i], float(score)))
                    break
        # Вступление часто содержит краткий ответ, а раздел — только детали.
        # Добавляем его один раз, сохраняя исходные позиции статей в выдаче.
        selected = found[:top_k]
        intro = self.intros.get(source, "")
        if intro and not any(r.chunk.source == source and intro in r.chunk.text for r in selected):
            for i, result in enumerate(selected):
                if result.chunk.source == source:
                    section = result.chunk
                    body = f"{intro}\n\n{section.content}"
                    selected[i] = SearchResult(Chunk(body, source, "Вступление и раздел" if section.title
                                                     else "Вступление"), result.score)
                    break
        return selected
