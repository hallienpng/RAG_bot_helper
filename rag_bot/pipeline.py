"""Связка модулей: загрузка → поиск → генерация. Этим классом пользуются все интерфейсы."""

from threading import Lock

from rag_bot.advanced import AdvancedRetriever
from rag_bot.reranker import CrossEncoder
from rag_bot.config import Settings, settings as default_settings
from rag_bot.finance_data import load_annotations, load_finance_chunks
from rag_bot.generator import Generator, focus_definition
from rag_bot.loader import Chunk, load_chunks
from rag_bot.ollama import OllamaEmbedder
from rag_bot.retriever import ArticleRetriever, FaissRetriever, HybridRetriever, TfidfRetriever


class RAGPipeline:
    def __init__(self, settings: Settings = default_settings):
        self.settings = settings
        self._reload_lock = Lock()
        self.generator = Generator(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            backend=settings.llm_backend,
            ollama_url=settings.ollama_url,
        )
        self.reload()

    def reload(self) -> int:
        """Перечитывает базу знаний и возвращает число чанков."""
        with self._reload_lock:
            config = self.settings
            if config.finance_dataset is not None:
                chunks = load_finance_chunks(config.finance_dataset, config.chunk_size, config.chunk_overlap)
            else:
                chunks = load_chunks(config.knowledge_dir, config.chunk_size, config.chunk_overlap)
            self.retriever = build_retriever(chunks, config)
            return len(chunks)

    def ask(self, question: str) -> str:
        return self.respond(question, [])[0]

    def respond(self, question: str, history: list[tuple[str, str]], *, tag: str | None = None):
        previous = next((text for role, text in reversed(history) if role == "user"), "")
        followup = question.lower().startswith(("а ", "и ", "тогда ", "при этом ", "а если "))
        query = f"{previous} {question}" if previous and followup else question
        retriever = self.retriever
        if tag and tag not in getattr(retriever, "tags", []):
            raise ValueError("Тег отсутствует в текущем индексе")
        results = retriever.search(query, self.settings.top_k, self.settings.min_score,
                                   **({"tag": tag} if tag else {}))
        results = focus_definition(question, results)
        return self.generator.with_history(question, results, history), results


def build_retriever(chunks: list[Chunk], config: Settings) -> ArticleRetriever | TfidfRetriever | FaissRetriever | HybridRetriever:
    if config.retrieval_mode == "tfidf":
        return TfidfRetriever(chunks)
    if config.retrieval_mode not in {"dense", "hybrid", "article", "advanced"}:
        raise ValueError("RETRIEVAL_MODE должен быть tfidf, dense, article, advanced или hybrid.")
    if config.retrieval_mode == "hybrid" and config.candidate_k < 1:
        raise ValueError("CANDIDATE_K должен быть положительным.")
    embedder = OllamaEmbedder(config.ollama_url, config.embed_model)
    dense = FaissRetriever(chunks, embedder, config.index_dir, config.embed_batch_size)
    if config.retrieval_mode in {"article", "advanced"}:
        if not config.finance_dataset:
            raise ValueError("Для article и advanced нужен FINANCE_DATASET с аннотациями.")
        summaries = FaissRetriever(load_annotations(config.finance_dataset), embedder,
                                   config.index_dir, config.embed_batch_size)
        if config.retrieval_mode == "advanced":
            return AdvancedRetriever(dense, summaries, config.annotation_min_score,
                                     reranker=CrossEncoder() if config.rerank_pool else None,
                                     pool=config.rerank_pool, parent_size=config.parent_size,
                                     auto_tags=config.auto_tags, keep_best=config.keep_best,
                                     keep_annotation=config.keep_best)
        return ArticleRetriever(dense, summaries, config.annotation_min_score)
    if config.retrieval_mode == "dense":
        return dense
    return HybridRetriever(TfidfRetriever(chunks), dense, config.candidate_k, config.lexical_min_score)
