"""Клиент локального API Ollama для поиска и генерации."""

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def request(base_url: str, path: str, payload: dict | None = None, timeout: int = 120) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    http_request = Request(
        f"{base_url.rstrip('/')}/api/{path}", data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(http_request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"Ollama /api/{path}: HTTP {error.code}, {detail}") from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError(f"Ollama недоступна на {base_url}. Проверьте запуск ollama serve и наличие модели.") from error


class OllamaEmbedder:
    def __init__(self, base_url: str, model: str):
        self.base_url = base_url
        self.model = model

    def model_digest(self) -> str:
        name = self.model if ":" in self.model.split("/")[-1] else f"{self.model}:latest"
        for model in request(self.base_url, "tags").get("models", []):
            if model["name"] == name:
                return model["digest"]
        raise RuntimeError(f"Модель {self.model} не найдена. Выполните ollama pull {self.model}.")

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = request(self.base_url, "embed", {
            "model": self.model, "input": texts, "truncate": False,
        }, timeout=300)
        embeddings = response.get("embeddings", [])
        if len(embeddings) != len(texts):
            raise RuntimeError("Ollama вернула неверное количество эмбеддингов.")
        return embeddings

    def embed_query(self, query: str) -> list[float]:
        if "qwen3-embedding" in self.model.lower():
            query = (
                "Instruct: Given a financial question in Russian, retrieve passages that answer it.\n"
                f"Query: {query}"
            )
        return self.embed([query])[0]
