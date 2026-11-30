from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import TypedDict
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class Message(TypedDict):
    role: str
    content: str


@dataclass(frozen=True)
class Reply:
    text: str
    prompt_tokens: int | None


class OllamaError(RuntimeError):
    pass


@dataclass(frozen=True)
class Ollama:
    url: str
    chat_model: str
    embedding_model: str
    timeout: float

    def _post(self, path: str, payload: dict[str, object]) -> dict[str, object]:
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

    def embed(self, text: str) -> tuple[float, ...]:
        data = self._post(
            "/api/embed",
            {"model": self.embedding_model, "input": text, "truncate": False},
        )
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != 1:
            raise OllamaError("Ollama did not return one embedding")
        values = embeddings[0]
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
        messages: list[Message],
        *,
        temperature: float,
        seed: int = 0,
        response_format: dict[str, object] | None = None,
    ) -> Reply:
        data = self._post(
            "/api/chat",
            {
                "model": self.chat_model,
                "messages": messages,
                "stream": False,
                "think": False,
                **({"format": response_format} if response_format else {}),
                "options": {
                    "num_ctx": 4096,
                    "num_predict": 256,
                    "temperature": temperature,
                    "seed": seed,
                },
            },
        )
        message = data.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise OllamaError("Ollama did not return an assistant message")
        tokens = data.get("prompt_eval_count")
        return Reply(message["content"], tokens if isinstance(tokens, int) else None)
