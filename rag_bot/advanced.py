"""Два уровня поиска по статьям. Все преобразования выполняются после поиска FAISS."""

import re
from dataclasses import replace
from functools import lru_cache

import snowballstemmer

from rag_bot.retriever import ArticleRetriever, SearchResult, _normalized_vectors


@lru_cache(maxsize=1024)
def terms(text):
    words = re.findall(r"[а-яa-z0-9]+", text.lower().replace("ё", "е"))
    return frozenset(snowballstemmer.stemmer("russian").stemWords(words))


def expand(chunk, limit):
    """Родитель — раздел статьи. В длинном разделе окно содержит исходный чанк целиком."""
    text = chunk.parent
    if not text or len(chunk.text) >= limit:
        return chunk
    start = max(0, min(chunk.offset - (limit-len(chunk.text))//2, len(text)-limit))
    end = min(start+limit, len(text))
    if start and not text[start-1].isspace():
        space = text.find(" ", start, chunk.offset)
        start = space + 1 if space >= 0 else chunk.offset
    if end < len(text) and not text[end].isspace():
        space = text.rfind(" ", chunk.offset+len(chunk.text), end)
        end = space if space >= 0 else chunk.offset+len(chunk.text)
    return replace(chunk, text=text[start:end].strip(), offset=start)


class AdvancedRetriever(ArticleRetriever):
    def __init__(self, dense, annotations, threshold, *, reranker=None, pool=16,
                 parent_size=0, auto_tags=False, keep_best=False, keep_annotation=False):
        super().__init__(dense, annotations, threshold)
        self.reranker = reranker
        self.pool = pool
        self.keep_best = keep_best
        self.keep_annotation = keep_annotation
        self.parent_size = parent_size
        self.auto_tags = auto_tags
        self.by_tag = {}
        for c in self.chunks:
            for tag in c.tags:
                self.by_tag.setdefault(tag, set()).add(c.source)
        self.tags = sorted(self.by_tag)

    def match_tags(self, query):
        tokens = terms(query)
        return [tag for tag in self.tags if terms(tag) and terms(tag) <= tokens]

    def search(self, query, top_k, min_score=0.0, *, tag=None):
        if not query.strip() or top_k <= 0:
            return []
        vector = _normalized_vectors([self.dense.embedder.embed_query(query)])
        scores, indices = self.dense.index.search(vector, len(self.chunks))
        ranking = [(int(i), float(s)) for i, s in zip(indices[0], scores[0])]
        scores, indices = self.annotations.index.search(vector, len(self.annotations.chunks))
        summaries = [(self.annotations.chunks[i].source, float(s)) for i, s in zip(indices[0], scores[0])]
        tags = [tag] if tag else (self.match_tags(query) if self.auto_tags else [])
        allowed = set().union(*(self.by_tag.get(t, set()) for t in tags)) if tags else None
        found = self.select(query, ranking, summaries, top_k, min_score, allowed)
        if not found and tags and not tag:
            return self.select(query, ranking, summaries, top_k, min_score, None)
        return found

    def select(self, query, ranking, summaries, top_k, min_score, allowed):
        if allowed is not None:
            ranking = [(i, s) for i, s in ranking if self.chunks[i].source in allowed]
        source = next((doc for doc, score in summaries if score >= self.threshold
                       and (allowed is None or doc in allowed)), None)
        limit = max(self.pool, top_k) if self.reranker else top_k
        candidates = [(i, s) for i, s in ranking[:limit] if s >= min_score]
        if source and not any(self.chunks[i].source == source for i, _ in candidates[:top_k]):
            best = next((pair for pair in ranking if self.chunks[pair[0]].source == source), None)
            if best:
                if best in candidates:
                    candidates.remove(best)
                candidates.insert(1, best)
        if not candidates:
            return []
        if self.reranker:
            best_dense = candidates[0]
            logits = self.reranker.scores(query, [self.chunks[i].content for i, _ in candidates])
            candidates = [pair for _, pair in sorted(zip(logits, candidates, strict=True),
                                                       key=lambda x: -x[0])]
            if self.keep_best and top_k > 1 and best_dense not in candidates[:top_k]:
                candidates.remove(best_dense)
                candidates.insert(top_k-1, best_dense)
            # Не теряем статью, которую подсказало описание жизненной ситуации.
            if self.keep_annotation and source and top_k > 1:
                if not any(self.chunks[i].source == source for i, _ in candidates[:top_k]):
                    extra = next(pair for pair in candidates if self.chunks[pair[0]].source == source)
                    candidates.remove(extra)
                    slot = top_k - 1
                    if self.keep_best and candidates[slot] == best_dense:
                        slot -= 1
                    displaced = candidates.pop(slot)
                    candidates.insert(slot, extra)
                    candidates.insert(top_k, displaced)
        selected, seen = [], set()
        for i, score in candidates:
            child = self.chunks[i]
            chunk = expand(child, self.parent_size)
            key = (chunk.source, chunk.section_id, chunk.text)
            if self.parent_size and key in seen:
                continue
            seen.add(key)
            selected.append(SearchResult(chunk, score))
            if len(selected) == top_k:
                break
        intro = self.intros.get(source, "")
        if intro and not any(h.chunk.source == source and intro in h.chunk.text for h in selected):
            for hit in selected:
                if hit.chunk.source == source:
                    c = hit.chunk
                    hit.chunk = replace(c, text=intro + "\n\n" + c.content,
                                        title="Вступление и раздел" if c.title else "Вступление")
                    break
        return selected
