"""Настройки проекта. Значения берутся из переменных окружения / файла .env."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    # База знаний
    knowledge_dir: Path = PROJECT_ROOT / os.getenv("KNOWLEDGE_DIR", "knowledge_base")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    min_score: float = float(os.getenv("MIN_SCORE", "0.05"))
    finance_dataset: Path | None = PROJECT_ROOT / os.environ["FINANCE_DATASET"] if os.getenv("FINANCE_DATASET") else None
    retrieval_mode: str = os.getenv("RETRIEVAL_MODE", "tfidf")
    rerank_pool: int = int(os.getenv("RERANK_POOL", "16"))
    parent_size: int = int(os.getenv("PARENT_SIZE", "1450"))
    auto_tags: bool = os.getenv("AUTO_TAGS", "0") == "1"
    keep_best: bool = os.getenv("KEEP_BEST", "1") == "1"
    lexical_min_score: float = float(os.getenv("LEXICAL_MIN_SCORE", "0.15"))
    annotation_min_score: float = float(os.getenv("ANNOTATION_MIN_SCORE", "0.54"))
    candidate_k: int = int(os.getenv("CANDIDATE_K", "30"))
    index_dir: Path = PROJECT_ROOT / os.getenv("INDEX_DIR", "data/index")
    ollama_url: str = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
    embed_model: str = os.getenv("EMBED_MODEL", "qwen3-embedding:0.6b")
    embed_batch_size: int = int(os.getenv("EMBED_BATCH_SIZE", "32"))

    # LLM (любой OpenAI-совместимый API: OpenAI, Ollama, OpenRouter, ...)
    # Ключ OpenRouter задаётся в корневом .env, строка LLM_API_KEY= (см. .env.example).
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", ""), repr=False)
    llm_base_url: str | None = os.getenv("LLM_BASE_URL") or "https://openrouter.ai/api/v1"
    llm_backend: str = os.getenv("LLM_BACKEND", "openai")
    llm_model: str = os.getenv("LLM_MODEL", "qwen3:4b-instruct" if llm_backend == "ollama" else "openrouter/free")
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0"))
    # Секунды ожидания ответа и число повторов при сетевой ошибке (OpenAI-совместимый API).
    llm_timeout: float = float(os.getenv("LLM_TIMEOUT", "60"))
    llm_max_retries: int = int(os.getenv("LLM_MAX_RETRIES", "1"))
    # Файл системного промпта из rag_bot/prompts. system.md — рабочая версия, system_v1.md — прежняя.
    llm_prompt: str = os.getenv("LLM_PROMPT", "system.md")

    # Telegram
    telegram_token: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
    rag_api_url: str = os.getenv("RAG_API_URL", "http://127.0.0.1:8000")


settings = Settings()
