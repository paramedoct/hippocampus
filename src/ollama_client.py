from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import TypedDict
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from events import Trace


def duration_ms(value: object) -> float | None:
    return round(value / 1_000_000, 1) if isinstance(value, (int, float)) else None


class Message(TypedDict):
    role: str
    content: str


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, object]


@dataclass(frozen=True)
class Reply:
    text: str
    prompt_tokens: int | None
    tool_call: ToolCall | None = None
    done_reason: str | None = None
    additional_tool_calls: tuple[ToolCall, ...] = ()
    used_memory: bool = False
    recalled_ids: tuple[int, ...] = ()


class OllamaError(RuntimeError):
    pass


@dataclass(frozen=True)
class Ollama:
    url: str
    chat_model: str
    embedding_model: str
    timeout: float | None = None
    trace: Trace | None = None
    trace_scope: str = "chat"
    trace_turn: int | None = None
    on_chat_chunk: Callable[[str | None], None] | None = None
    think: bool = False
    generation_options: dict[str, object] = field(default_factory=dict)

    def debug(
        self, event: str, *, detail: dict[str, object] | None = None, **fields: object
    ) -> None:
        if self.trace is not None:
            self.trace.emit(
                event,
                scope=self.trace_scope,
                turn=self.trace_turn,
                detail=detail,
                **fields,
            )

    def _post(self, path: str, payload: dict[str, object]) -> dict[str, object]:
        request = self._request
        if payload.get("stream") is True:
            request = self._request_stream
        if self.trace is None:
            return request(path, payload)
        messages = payload.get("messages")
        self.debug(
            "ollama.request",
            endpoint=path,
            model=payload.get("model"),
            message_count=len(messages) if isinstance(messages, list) else None,
            tools_enabled=bool(payload.get("tools")),
            detail={"request": payload},
        )
        started = perf_counter()
        try:
            data = request(path, payload)
        except OllamaError:
            self.debug(
                "ollama.error",
                endpoint=path,
                elapsed_ms=round((perf_counter() - started) * 1000, 1),
            )
            raise
        response_message = data.get("message")
        tool_calls = (
            response_message.get("tool_calls")
            if isinstance(response_message, dict)
            else None
        )
        self.debug(
            "ollama.response",
            endpoint=path,
            elapsed_ms=round((perf_counter() - started) * 1000, 1),
            prompt_tokens=data.get("prompt_eval_count"),
            cached_tokens=data.get("prompt_eval_cached_count"),
            output_tokens=data.get("eval_count"),
            stop_reason=data.get("done_reason"),
            tool_call_count=len(tool_calls) if isinstance(tool_calls, list) else 0,
            load_ms=duration_ms(data.get("load_duration")),
            prefill_ms=duration_ms(data.get("prompt_eval_duration")),
            decode_ms=duration_ms(data.get("eval_duration")),
            detail={
                "message": {
                    key: value
                    for key, value in response_message.items()
                    if key != "thinking"
                }
                if isinstance(response_message, dict)
                else response_message,
            }
            if path == "/api/chat"
            else None,
        )
        return data

    def _build_request(self, path: str, payload: dict[str, object]) -> Request:
        return Request(
            self.url.rstrip("/") + path,
            data=json.dumps(payload, ensure_ascii=False).encode(),
            headers={"Content-Type": "application/json"},
        )

    def _request(self, path: str, payload: dict[str, object]) -> dict[str, object]:
        request = self._build_request(path, payload)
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

    def _request_stream(
        self, path: str, payload: dict[str, object]
    ) -> dict[str, object]:
        parts: list[str] = []
        calls: list[object] = []
        thinking: list[str] = []
        last_update = perf_counter()
        on_chunk = self.on_chat_chunk
        if on_chunk is not None:
            on_chunk(None)
        request = self._build_request(path, payload)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                for line in response:
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if not isinstance(data, dict) or "error" in data:
                        raise OllamaError(f"Unexpected Ollama response from {path}")
                    message = data.get("message")
                    if isinstance(message, dict):
                        thought = message.get("thinking")
                        if self.trace_scope == "background" and isinstance(
                            thought, str
                        ):
                            thinking.append(thought)
                            now = perf_counter()
                            if now - last_update >= 1:
                                self.debug(
                                    "ollama.thinking",
                                    detail={"text": "".join(thinking)},
                                )
                                thinking.clear()
                                last_update = now
                        new_calls = message.get("tool_calls")
                        if isinstance(new_calls, list) and new_calls:
                            if not calls and on_chunk is not None:
                                on_chunk(None)
                            calls.extend(new_calls)
                        content = message.get("content")
                        if isinstance(content, str) and content:
                            parts.append(content)
                            if not calls and on_chunk is not None:
                                on_chunk(content)
                    if data.get("done") is True:
                        data["message"] = {
                            "role": "assistant",
                            "content": "".join(parts),
                        }
                        if calls:
                            data["message"]["tool_calls"] = calls
                        return data
        except HTTPError as error:
            raise OllamaError(f"Ollama {path} returned HTTP {error.code}") from error
        except (URLError, TimeoutError) as error:
            raise OllamaError(f"Ollama {path} at {self.url}: {error}") from error
        except (ValueError, OSError) as error:
            raise OllamaError(f"Could not read Ollama {path}: {error}") from error
        finally:
            if thinking:
                self.debug("ollama.thinking", detail={"text": "".join(thinking)})
        raise OllamaError(f"Ollama stream ended before completion: {path}")

    def embed(self, text: str, *, truncate: bool = False) -> tuple[float, ...]:
        data = self._post(
            "/api/embed",
            {"model": self.embedding_model, "input": text, "truncate": truncate},
        )
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != 1:
            raise OllamaError("Ollama did not return one embedding")
        return self._normalize_embedding(embeddings[0])

    def embed_many(self, texts: list[str]) -> list[tuple[float, ...]]:
        if not texts:
            return []
        if len(texts) == 1:
            return [self.embed(texts[0])]
        data = self._post(
            "/api/embed",
            {"model": self.embedding_model, "input": texts, "truncate": False},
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
        messages: list[Message],
        *,
        temperature: float,
        seed: int = 0,
        max_tokens: int = -1,
        context_tokens: int = 4096,
        response_format: dict[str, object] | None = None,
        tools: list[dict[str, object]] | None = None,
        tool_result: tuple[ToolCall, str] | None = None,
        think: bool | None = None,
        generation_options: dict[str, object] | None = None,
    ) -> Reply:
        if think is None:
            think = self.think
        request_messages: list[object] = list(messages)
        if tool_result is not None:
            call, result = tool_result
            request_messages.extend(
                [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "index": 0,
                                    "name": call.name,
                                    "arguments": call.arguments,
                                }
                            }
                        ],
                    },
                    {"role": "tool", "tool_name": call.name, "content": result},
                ]
            )
        options: dict[str, object] = {
            "num_ctx": context_tokens,
            "num_predict": -1 if think else max_tokens,
            "temperature": temperature,
            "seed": seed,
            **self.generation_options,
            **(generation_options or {}),
        }
        data = self._post(
            "/api/chat",
            {
                "model": self.chat_model,
                "messages": request_messages,
                "stream": (self.on_chat_chunk is not None and response_format is None)
                or (
                    think
                    and self.trace_scope == "background"
                    and self.trace is not None
                    and self.trace.context
                ),
                "think": think,
                **({"format": response_format} if response_format else {}),
                **({"tools": tools} if tools else {}),
                "options": options,
            },
        )
        message = data.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise OllamaError("Ollama did not return an assistant message")
        tokens = data.get("prompt_eval_count")
        calls = message.get("tool_calls")
        requested_calls = []
        if tools and isinstance(calls, list):
            for call in calls:
                function = call.get("function") if isinstance(call, dict) else None
                if isinstance(function, dict):
                    name, arguments = function.get("name"), function.get("arguments")
                    if isinstance(name, str) and isinstance(arguments, dict):
                        requested_calls.append(ToolCall(name, arguments))
            if len(requested_calls) != len(calls):
                raise OllamaError("Malformed tool call")
        done_reason = data.get("done_reason")
        if think and response_format is not None and done_reason == "length":
            return replace(self, think=False).chat(
                messages,
                temperature=temperature,
                seed=seed,
                max_tokens=max_tokens,
                response_format=response_format,
                tools=tools,
                tool_result=tool_result,
                context_tokens=context_tokens,
                generation_options=generation_options,
            )
        return Reply(
            message["content"],
            tokens if isinstance(tokens, int) else None,
            requested_calls[0] if requested_calls else None,
            done_reason if isinstance(done_reason, str) else None,
            tuple(requested_calls[1:]),
        )
