"""Language-model backends.

The production backend talks to ``llama-server`` (part of llama.cpp) over its
OpenAI-compatible HTTP API on localhost. Running the model in its own process
means: the model loads once at boot and stays warm, a crash in inference can't
take down the phone loop, and swapping models is a config change.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Protocol

import httpx

Message = dict[str, str]


class LLM(Protocol):
    def stream(self, messages: list[Message], max_tokens: int | None = None) -> Iterator[str]: ...
    def complete(self, messages: list[Message], max_tokens: int | None = None) -> str: ...
    def healthy(self) -> bool: ...
    def prewarm(self, messages: list[Message]) -> None: ...


# Some models emit <think>...</think> blocks. Never speak them.
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


class LlamaServerLLM:
    def __init__(self, url: str, temperature: float = 0.7, top_p: float = 0.9,
                 max_tokens: int = 220, timeout_s: float = 90.0, model: str = "cellmate",
                 *, enable_thinking: bool | None = None):
        self.url = url.rstrip("/")
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.model = model
        self.enable_thinking = enable_thinking
        self.last_timings: dict = {}  # llama-server's numbers for the last streamed reply
        self.last_finish_reason: str | None = None  # "stop", "length", ... for the last streamed reply
        self._client = httpx.Client(timeout=httpx.Timeout(timeout_s, connect=5.0))

    def _chat_input(self, messages: list[Message]) -> dict:
        body = {"messages": messages}
        if self.enable_thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}
        return body

    def _body(self, messages: list[Message], max_tokens: int | None, stream: bool) -> dict:
        return {
            "model": self.model,
            **self._chat_input(messages),
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": max_tokens or self.max_tokens,
            "stream": stream,
            "cache_prompt": True,
        }

    def stream(self, messages: list[Message], max_tokens: int | None = None) -> Iterator[str]:
        in_think = False
        self.last_timings = {}
        self.last_finish_reason = None
        with self._client.stream("POST", f"{self.url}/v1/chat/completions",
                                 json=self._body(messages, max_tokens, True)) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                    if isinstance(chunk.get("timings"), dict):
                        self.last_timings = chunk["timings"]
                    choice = chunk["choices"][0]
                    if choice.get("finish_reason"):
                        self.last_finish_reason = choice["finish_reason"]
                    delta = choice.get("delta", {})
                except (ValueError, KeyError, IndexError, AttributeError):
                    continue
                piece = delta.get("content") or ""
                # Drop reasoning tokens however the server labels them.
                if "<think>" in piece:
                    in_think = True
                if in_think:
                    if "</think>" in piece:
                        in_think = False
                        piece = piece.split("</think>", 1)[1]
                    else:
                        continue
                if piece:
                    yield piece

    def complete(self, messages: list[Message], max_tokens: int | None = None) -> str:
        resp = self._client.post(f"{self.url}/v1/chat/completions", json=self._body(messages, max_tokens, False))
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"].get("content") or ""
        return _THINK.sub("", text).strip()

    def healthy(self) -> bool:
        try:
            return self._client.get(f"{self.url}/health", timeout=3.0).status_code == 200
        except httpx.HTTPError:
            return False

    _NEXT_USER = "\x00cellmate-next-user\x00"

    def prewarm(self, messages: list[Message]) -> None:
        """Fill the server's prompt cache with ``messages`` (one token generated, then discarded).

        If ``messages`` ends with an assistant reply, the prompt is rendered exactly as the next
        turn will render it: chat templates treat a trailing assistant message as a reply to
        continue (Qwen3 adds an empty <think> block and leaves it unclosed), which would not match
        the next request. So the template is applied with a placeholder user message after the
        reply, cut just before the placeholder, and sent as a raw completion.
        """
        try:
            if messages and messages[-1]["role"] == "assistant":
                rendered = self._client.post(
                    f"{self.url}/apply-template",
                    json=self._chat_input([*messages, {"role": "user", "content": self._NEXT_USER}]),
                )
                rendered.raise_for_status()
                prompt = rendered.json()["prompt"]
                cut = prompt.find(self._NEXT_USER)
                if cut <= 0:
                    return
                self._client.post(f"{self.url}/completion",
                                  json={"prompt": prompt[:cut], "n_predict": 1, "cache_prompt": True}
                                  ).raise_for_status()
            else:
                self._client.post(f"{self.url}/v1/chat/completions",
                                  json=self._body(messages, 1, False)).raise_for_status()
        except (httpx.HTTPError, KeyError, ValueError):
            pass  # only an optimisation


class EchoLLM:
    """Deterministic stand-in for tests and for exercising the pipeline with no model."""

    def __init__(self, reply: str | None = None):
        self.reply = reply
        self.calls: list[list[Message]] = []
        self.prewarms: list[list[Message]] = []

    def _text(self, messages: list[Message]) -> str:
        if self.reply is not None:
            return self.reply
        last = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        if "summar" in messages[0]["content"].lower() and len(messages) == 2:
            return "They called to talk. (echo summary)"
        return f"I hear you saying: {last}. What feels most important about that right now?"

    def stream(self, messages: list[Message], max_tokens: int | None = None) -> Iterator[str]:
        self.calls.append(messages)
        for word in self._text(messages).split(" "):
            yield word + " "

    def complete(self, messages: list[Message], max_tokens: int | None = None) -> str:
        self.calls.append(messages)
        return self._text(messages)

    def healthy(self) -> bool:
        return True

    def prewarm(self, messages: list[Message]) -> None:
        self.prewarms.append(messages)


def make_llm(cfg) -> LLM:
    if cfg.llm.backend == "echo":
        return EchoLLM()
    if cfg.llm.backend == "llama-server":
        c = cfg.llm
        return LlamaServerLLM(c.url, c.temperature, c.top_p, c.max_tokens, c.timeout_s, c.model,
                              enable_thinking=c.enable_thinking)
    raise ValueError(f"Unknown llm.backend '{cfg.llm.backend}'")
