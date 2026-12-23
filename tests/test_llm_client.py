"""LlamaServerLLM against a fake llama-server speaking the OpenAI SSE protocol."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest

from cellmate.llm import LlamaServerLLM

PIECES = ["<think>", "user seems sad", "</think>", "That ", "sounds ", "hard. ", "I'm here."]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.last_body = body
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for p in PIECES:
                chunk = {"choices": [{"delta": {"content": p}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            out = {"choices": [{"message": {"content": "<think>hmm</think>SUMMARY: ok"}}]}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)


@pytest.fixture
def server():
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()


def test_stream_strips_reasoning(server):
    llm = LlamaServerLLM(f"http://127.0.0.1:{server.server_port}", max_tokens=99)
    out = "".join(llm.stream([{"role": "user", "content": "hi"}]))
    assert out == "That sounds hard. I'm here."
    assert server.last_body["max_tokens"] == 99 and server.last_body["stream"] is True


def test_complete_and_health(server):
    llm = LlamaServerLLM(f"http://127.0.0.1:{server.server_port}")
    assert llm.healthy()
    assert llm.complete([{"role": "user", "content": "x"}]) == "SUMMARY: ok"


def test_unhealthy_when_down():
    assert not LlamaServerLLM("http://127.0.0.1:9", timeout_s=1).healthy()


# ---- pre-read / prewarm requests -----------------------------------------


def _client_with(handler, **kwargs):
    llm = LlamaServerLLM("http://fake", **kwargs)
    llm._client = httpx.Client(transport=httpx.MockTransport(handler))
    return llm


def test_prewarm_of_a_finished_reply_sends_the_next_turns_exact_prefix():
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append((req.url.path, body))
        if req.url.path == "/apply-template":
            assert body["messages"][-1]["role"] == "user"  # placeholder after the reply
            marker = body["messages"][-1]["content"]
            return httpx.Response(200, json={"prompt": f"<s>S</s><u>U</u><a>A</a><u>{marker}</u><a>"})
        return httpx.Response(200, json={"content": ""})

    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
            {"role": "assistant", "content": "A"}]
    _client_with(handler, enable_thinking=False).prewarm(msgs)
    assert [p for p, _ in seen] == ["/apply-template", "/completion"]
    assert seen[0][1]["chat_template_kwargs"] == {"enable_thinking": False}
    sent = seen[1][1]
    assert sent["prompt"] == "<s>S</s><u>U</u><a>A</a><u>"
    assert sent["n_predict"] == 1 and sent["cache_prompt"] is True


def test_prewarm_of_a_system_prompt_uses_chat_completions():
    seen = []

    def handler(req):
        seen.append((req.url.path, json.loads(req.content)))
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]})

    _client_with(handler, enable_thinking=False).prewarm([{"role": "system", "content": "S"}])
    assert seen[0][0] == "/v1/chat/completions" and seen[0][1]["max_tokens"] == 1
    assert seen[0][1]["chat_template_kwargs"] == {"enable_thinking": False}


def test_prewarm_never_raises():
    def handler(req):
        return httpx.Response(404, json={"error": "no such endpoint"})

    llm = _client_with(handler)
    llm.prewarm([{"role": "user", "content": "U"}, {"role": "assistant", "content": "A"}])
    llm.prewarm([{"role": "system", "content": "S"}])
