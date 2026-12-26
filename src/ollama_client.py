from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class Reply:
    text: str
    prompt_tokens: int | None
    done_reason: str | None = None


class OllamaError(RuntimeError):
    pass


@dataclass(frozen=True)
class Ollama:
    url: str
    chat_model: str
    embedding_model: str
    timeout: float | None = None
    generation_options: dict[str, object] = field(default_factory=dict)

    def _request(self, path: str, payload: dict[str, object]) -> dict[str, object]:
        request = Request(
            self.url.rstrip("/") + path,
            data=json.dumps(payload, ensure_ascii=False).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                data: object = json.load(response)
        except HTTPError as error:
            raise OllamaError(f"Ollama {path} returned HTTP {error.code}") from error
        except (URLError, TimeoutError) as error:
            raise OllamaError(f"Ollama {path} at {self.url}: {error}") from error
        except (ValueError, OSError) as error:
            raise OllamaError(f"Could not read Ollama {path}: {error}") from error
        if not isinstance(data, dict) or "error" in data:
            raise OllamaError(f"Unexpected Ollama response from {path}")
        return data

    def embed_many(self, texts: list[str]) -> list[tuple[float, ...]]:
        if not texts:
            return []
        data = self._request(
            "/api/embed",
            {
                "model": self.embedding_model,
                "input": texts[0] if len(texts) == 1 else texts,
                "truncate": False,
            },
        )
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise OllamaError("Ollama returned the wrong number of embeddings")
        return [self._normalize_embedding(values) for values in embeddings]

    @staticmethod
    def _normalize_embedding(values: object) -> tuple[float, ...]:
        if not isinstance(values, list) or not values:
            raise OllamaError("Ollama returned an empty embedding")
        if any(
            type(value) not in (float, int) or not math.isfinite(value)
            for value in values
        ):
            raise OllamaError("Ollama returned a non-finite or non-numeric embedding")
        norm = math.hypot(*values)
        if not math.isfinite(norm) or norm == 0:
            raise OllamaError("Ollama returned an invalid embedding norm")
        return tuple(value / norm for value in values)

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        response_format: dict[str, object],
        think: bool,
        generation_options: dict[str, object],
    ) -> Reply:
        data = self._request(
            "/api/chat",
            {
                "model": self.chat_model,
                "messages": messages,
                "stream": False,
                "think": think,
                "format": response_format,
                "options": {"seed": 0, **self.generation_options, **generation_options},
            },
        )
        message = data.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise OllamaError("Ollama did not return an assistant message")
        tokens = data.get("prompt_eval_count")
        done_reason = data.get("done_reason")
        return Reply(
            message["content"],
            tokens if isinstance(tokens, int) else None,
            done_reason if isinstance(done_reason, str) else None,
        )
