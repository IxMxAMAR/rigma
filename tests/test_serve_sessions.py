import asyncio
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest
from fastapi.testclient import TestClient

from rigma import serve, sessions
from rigma.serve import build_app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    return TestClient(build_app(upstream_port=1, default_prompt="DEFAULT"))


def test_session_crud_cycle(client):
    s = client.post("/api/sessions", json={"title": "t"}).json()
    assert s["title"] == "t" and s["messages"] == []
    assert client.get("/api/sessions").json()[0]["id"] == s["id"]
    got = client.get(f"/api/sessions/{s['id']}").json()
    # D3a: the GET body carries the read-only `streaming` flag alongside the
    # stored row, so the exact-equality check names it rather than pretending the
    # payload is unchanged.
    assert {k: v for k, v in got.items() if k != "streaming"} == s
    assert got["streaming"] is False
    upd = client.post(f"/api/sessions/{s['id']}",
                      json={"system_prompt": "be brief", "use_rag": True,
                            "id": "EVIL"}).json()
    assert upd["system_prompt"] == "be brief" and upd["use_rag"] is True
    assert upd["id"] == s["id"]  # immutable fields ignored
    noop = client.post(f"/api/sessions/{s['id']}")
    assert noop.status_code == 200 and noop.json()["title"] == "t"
    assert client.delete(f"/api/sessions/{s['id']}").status_code == 200
    assert client.get(f"/api/sessions/{s['id']}").status_code == 404


def test_update_truncates_messages(client):
    s = client.post("/api/sessions", json={}).json()
    sess = sessions.load(s["id"])
    sess["messages"] = [{"role": "user", "content": "a"},
                        {"role": "assistant", "content": "b"}]
    sessions.save(sess)
    upd = client.post(f"/api/sessions/{s['id']}",
                      json={"messages": [{"role": "user", "content": "a"}]}).json()
    assert len(upd["messages"]) == 1


def test_missing_session_is_404(client):
    assert client.get("/api/sessions/nope").status_code == 404
    assert client.post("/api/sessions/nope", json={}).status_code == 404
    assert client.post("/api/sessions/nope").status_code == 404
    assert client.delete("/api/sessions/nope").status_code == 404


def test_chat_turn_injects_prompt_streams_and_persists(tmp_path, monkeypatch,
                                                       oai_upstream):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    c = TestClient(build_app(upstream_port=oai_upstream.port,
                             default_prompt="DEFAULT"))
    s = c.post("/api/sessions", json={}).json()
    r = c.post(f"/api/sessions/{s['id']}/chat", json={"message": "hi"})
    assert r.status_code == 200
    assert '"delta": "Hel"' in r.text and "[DONE]" in r.text
    sent = oai_upstream.last()["messages"]
    assert sent[0]["role"] == "system"
    assert sent[0]["content"].startswith("DEFAULT")
    assert "TOOL RULES" in sent[0]["content"]
    assert sent[1] == {"role": "user", "content": "hi"}
    got = c.get(f"/api/sessions/{s['id']}").json()
    assert got["title"] == "hi"
    assert got["messages"] == [{"role": "user", "content": "hi"},
                               {"role": "assistant", "content": "Hello"}]


def test_chat_turn_null_message_regenerates(tmp_path, monkeypatch, oai_upstream):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    c = TestClient(build_app(upstream_port=oai_upstream.port, default_prompt=""))
    s = c.post("/api/sessions", json={}).json()
    c.post(f"/api/sessions/{s['id']}",
           json={"messages": [{"role": "user", "content": "again"}]})
    c.post(f"/api/sessions/{s['id']}/chat", json={"message": None})
    got = c.get(f"/api/sessions/{s['id']}").json()
    assert [m["role"] for m in got["messages"]] == ["user", "assistant"]


def test_chat_turn_upstream_down_yields_error_event(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    c = TestClient(build_app(upstream_port=1, default_prompt=""))  # nothing listens
    s = c.post("/api/sessions", json={}).json()
    r = c.post(f"/api/sessions/{s['id']}/chat", json={"message": "hi"})
    assert r.status_code == 200  # errors travel inside the stream
    assert "event: error" in r.text and "[DONE]" in r.text
    got = c.get(f"/api/sessions/{s['id']}").json()
    assert [m["role"] for m in got["messages"]] == ["user"]  # no assistant saved


def test_chat_turn_empty_session_400(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    c = TestClient(build_app(upstream_port=1, default_prompt=""))
    s = c.post("/api/sessions", json={}).json()
    assert c.post(f"/api/sessions/{s['id']}/chat",
                  json={"message": None}).status_code == 400


def test_concurrent_chat_second_request_is_queued(tmp_path, monkeypatch):
    """01-2: the guard and the claim must be atomic on the event loop.

    Starlette runs a StreamingResponse's body iterator in a SEPARATE task when
    the ASGI spec_version is below 2.4 (uvicorn advertises 2.3), so the old
    `_streaming.add` inside `_drain` let a second POST pass the
    `sid in _streaming` test before the first turn had even started. Hold the
    first turn's pre-drain save open, then send the second request: it must see
    the claim and be queued, never run a turn of its own.
    """
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    app = build_app(upstream_port=1, default_prompt="")
    sid = sessions.create("race")["id"]

    entered, release = threading.Event(), threading.Event()
    real_save = sessions.save

    def blocking_save(session, **kw):
        if not entered.is_set() and any(
                m.get("content") == "first"
                for m in session.get("messages", [])):
            entered.set()
            release.wait(10)          # worker thread: the loop stays free
        return real_save(session, **kw)

    monkeypatch.setattr(sessions, "save", blocking_save)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
                transport=transport,
                base_url="http://127.0.0.1:11500") as c:
            async def one(tag):
                r = await c.post(f"/api/sessions/{sid}/chat",
                                 json={"message": tag})
                return r.text

            first = asyncio.ensure_future(one("first"))
            for _ in range(500):      # first has passed the guard, is saving
                if entered.is_set():
                    break
                await asyncio.sleep(0.01)
            assert entered.is_set(), "first turn never reached its save"
            second = await asyncio.wait_for(one("second"), timeout=5)
            release.set()
            await asyncio.wait_for(first, timeout=10)
            return second

    try:
        second = asyncio.run(scenario())
    finally:
        release.set()
    assert "queued behind the running reply" in second, second


class _MidStreamCrash(BaseHTTPRequestHandler):
    """Streams one valid delta chunk, then aborts without finishing."""
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        self.rfile.read(int(self.headers.get("content-length", 0)))
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("transfer-encoding", "chunked")
        self.end_headers()
        payload = b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
        self.wfile.write(hex(len(payload))[2:].encode() + b"\r\n"
                         + payload + b"\r\n")
        self.wfile.flush()
        self.connection.shutdown(socket.SHUT_RDWR)
        self.connection.close()  # abort: RST/EOF now, not at read-timeout

    def log_message(self, *a):
        pass


def test_chat_turn_midstream_failure_discards_partial(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    srv = HTTPServer(("127.0.0.1", 0), _MidStreamCrash)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        c = TestClient(build_app(upstream_port=srv.server_address[1],
                                 default_prompt=""))
        s = c.post("/api/sessions", json={}).json()
        r = c.post(f"/api/sessions/{s['id']}/chat", json={"message": "hi"})
        assert '"delta": "Hel"' in r.text          # partial delta was relayed
        assert "event: error" in r.text and "[DONE]" in r.text
        got = c.get(f"/api/sessions/{s['id']}").json()
        assert [m["role"] for m in got["messages"]] == ["user"]  # nothing saved
    finally:
        srv.shutdown()


class _RejectingUpstream(BaseHTTPRequestHandler):
    """Rejects every request the way llama-server rejects an over-ctx prompt."""

    def do_POST(self):
        self.rfile.read(int(self.headers.get("content-length", 0)))
        body = json.dumps({"error": {
            "code": 400, "type": "exceed_context_size_error",
            "message": "request (4992 tokens) exceeds the available context "
                       "size (4096 tokens), try increasing it"}}).encode()
        self.send_response(400)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


class _MidStreamErrorObject(BaseHTTPRequestHandler):
    """200 stream whose first data line is an error object, not a delta."""

    def do_POST(self):
        self.rfile.read(int(self.headers.get("content-length", 0)))
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        err = {"error": {"message": "slot unavailable"}}
        self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *a):
        pass


def _turn_against(handler_cls, tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    srv = HTTPServer(("127.0.0.1", 0), handler_cls)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        c = TestClient(build_app(upstream_port=srv.server_address[1],
                                 default_prompt=""))
        s = c.post("/api/sessions", json={}).json()
        r = c.post(f"/api/sessions/{s['id']}/chat", json={"message": "hi"})
        saved = c.get(f"/api/sessions/{s['id']}").json()
        return r, saved
    finally:
        srv.shutdown()


def test_chat_turn_upstream_http_error_surfaces_message(tmp_path, monkeypatch):
    r, saved = _turn_against(_RejectingUpstream, tmp_path, monkeypatch)
    assert "event: error" in r.text and "[DONE]" in r.text
    assert "exceeds the available context size" in r.text
    assert [m["role"] for m in saved["messages"]] == ["user"]  # nothing saved


def test_chat_turn_instream_error_object_surfaces(tmp_path, monkeypatch):
    r, saved = _turn_against(_MidStreamErrorObject, tmp_path, monkeypatch)
    assert "event: error" in r.text and "slot unavailable" in r.text
    assert [m["role"] for m in saved["messages"]] == ["user"]


class _UsageUpstream(BaseHTTPRequestHandler):
    """Streams one delta, then a final usage/timings chunk, then [DONE]."""
    last_body = None

    def do_POST(self):
        n = int(self.headers.get("content-length", 0))
        _UsageUpstream.last_body = json.loads(self.rfile.read(n))
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        chunk = {"choices": [{"delta": {"content": "Hi"}}]}
        self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        tail = {"choices": [], "usage": {"prompt_tokens": 2244},
                "timings": {"predicted_per_second": 15.5}}
        self.wfile.write(b"data: " + json.dumps(tail).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *a):
        pass


def test_chat_turn_sends_params_and_emits_meta(tmp_path, monkeypatch):
    import os as _os
    from rigma import presets, state
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    state.write_state("m", "q", 11500, engine_pid=_os.getpid(),
                      ui_pid=_os.getpid(), ctx=4096)
    srv = HTTPServer(("127.0.0.1", 0), _UsageUpstream)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        c = TestClient(build_app(upstream_port=srv.server_address[1],
                                 default_prompt=""))
        p = presets.create("hot", "PROMPT", params={"top_p": 0.8})
        s = c.post("/api/sessions", json={}).json()
        c.post(f"/api/sessions/{s['id']}",
               json={"preset_id": p["id"], "params": {"temperature": 0.4}})
        r = c.post(f"/api/sessions/{s['id']}/chat", json={"message": "go"})
        sent = _UsageUpstream.last_body
        assert sent["temperature"] == 0.4 and sent["top_p"] == 0.8
        assert sent["stream_options"] == {"include_usage": True}
        sys0 = sent["messages"][0]
        assert sys0["role"] == "system"
        # tools default ON: doctrine rides beneath the preset prompt
        assert sys0["content"].startswith("PROMPT")
        assert "TOOL RULES" in sys0["content"]
        assert "event: meta" in r.text
        assert '"prompt_tokens": 2244' in r.text and '"ctx": 4096' in r.text
        assert "15.5" in r.text and "[DONE]" in r.text
    finally:
        srv.shutdown()


def test_chat_turn_no_meta_on_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    c = TestClient(build_app(upstream_port=1, default_prompt=""))
    s = c.post("/api/sessions", json={}).json()
    r = c.post(f"/api/sessions/{s['id']}/chat", json={"message": "hi"})
    assert "event: error" in r.text and "event: meta" not in r.text


def test_update_rejects_bad_params(client):
    s = client.post("/api/sessions", json={}).json()
    r = client.post(f"/api/sessions/{s['id']}",
                    json={"params": {"temperature": 9.0}})
    assert r.status_code == 400 and "temperature" in r.json()["error"]
    ok = client.post(f"/api/sessions/{s['id']}",
                     json={"params": {"temperature": 0.7},
                           "preset_id": "usecase:general", "notes": "N"})
    assert ok.json()["params"] == {"temperature": 0.7}
    assert ok.json()["preset_id"] == "usecase:general"
    assert ok.json()["notes"] == "N"


@pytest.mark.parametrize("field,bad", [
    ("title", 5),
    ("system_prompt", 5),
    ("notes", 5),
    ("digest", 5),
    ("messages", {"role": "user"}),
    ("params", [1, 2]),
    ("archive", "not-a-list"),
    ("pending_nudges", "not-a-list"),
    ("trigger_state", "not-a-dict"),
])
def test_update_rejects_mistyped_fields(client, field, bad):
    """01-3: a mistyped field used to be stored and the reader 500ed later —
    export_markdown joined a null into a str-only list, build_messages joined a
    numeric system_prompt into the system block, and validate_params called
    `.items()` on a list."""
    s = client.post("/api/sessions", json={}).json()
    r = client.post(f"/api/sessions/{s['id']}", json={field: bad})
    assert r.status_code == 400, (field, r.status_code, r.text)
    assert field in r.json()["error"]


def test_create_session_rejects_mistyped_fields(client):
    r = client.post("/api/sessions", json={"title": 5})
    assert r.status_code == 400 and "title" in r.json()["error"]
    r = client.post("/api/sessions", json={"system_prompt": {"x": 1}})
    assert r.status_code == 400 and "system_prompt" in r.json()["error"]
    # nothing was created behind the refusal
    assert client.get("/api/sessions").json() == []


def test_update_accepts_well_typed_values(client):
    s = client.post("/api/sessions", json={"title": "ok"}).json()
    body = {"title": "renamed", "system_prompt": "be brief", "notes": "N",
            "digest": "D", "messages": [{"role": "user", "content": "hi"}],
            "params": {"temperature": 0.5}}
    r = client.post(f"/api/sessions/{s['id']}", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    for k, v in body.items():
        assert out[k] == v, k


def test_update_coerces_null_to_empty(client):
    """A null box is the same as an omitted one, not a 400 and not a stored
    null that every reader then trips over."""
    s = client.post("/api/sessions", json={}).json()
    r = client.post(f"/api/sessions/{s['id']}",
                    json={"system_prompt": None, "messages": None,
                          "params": None, "title": None})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["system_prompt"] == "" and out["messages"] == []
    assert out["params"] == {} and out["title"] == ""


def test_export_survives_null_and_nonstring_message_content(client):
    s = client.post("/api/sessions", json={}).json()
    r = client.post(f"/api/sessions/{s['id']}", json={"messages": [
        {"role": "user", "content": None},
        {"role": "assistant", "content": {"weird": 1}},
        {"role": "user", "content": 5}]})
    assert r.status_code == 200, r.text
    md = client.get(f"/api/sessions/{s['id']}/export?fmt=md")
    assert md.status_code == 200, md.text


def test_export_survives_values_the_write_guard_now_refuses(client):
    """Sessions written before the guard existed are still on disk; the export
    reader must coerce rather than raise on them."""
    s = client.post("/api/sessions", json={}).json()
    sess = sessions.load(s["id"])
    sess["title"] = 5
    sess["system_prompt"] = 7
    sess["notes"] = {"x": 1}
    sessions.save(sess)
    r = client.get(f"/api/sessions/{s['id']}/export?fmt=md")
    assert r.status_code == 200, r.text


def test_chat_turn_continue_extends_trailing_assistant(tmp_path, monkeypatch,
                                                       oai_upstream):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    c = TestClient(build_app(upstream_port=oai_upstream.port, default_prompt=""))
    s = c.post("/api/sessions", json={}).json()
    c.post(f"/api/sessions/{s['id']}",
           json={"messages": [{"role": "user", "content": "story"},
                              {"role": "assistant", "content": "Once upon",
                               "variants": ["draft"]}]})
    r = c.post(f"/api/sessions/{s['id']}/chat",
               json={"message": None, "continue": True})
    assert "[DONE]" in r.text
    got = c.get(f"/api/sessions/{s['id']}").json()
    msgs = got["messages"]
    assert len(msgs) == 2  # extended, not appended
    assert msgs[1]["content"] == "Once uponHello"  # upstream streams "Hel"+"lo"
    assert msgs[1]["variants"] == ["draft"]  # metadata preserved
    sent = oai_upstream.last()["messages"]
    assert sent[-1] == {"role": "assistant", "content": "Once upon"}


def test_chat_turn_continue_without_trailing_assistant_appends(tmp_path,
                                                               monkeypatch,
                                                               oai_upstream):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    c = TestClient(build_app(upstream_port=oai_upstream.port, default_prompt=""))
    s = c.post("/api/sessions", json={}).json()
    r = c.post(f"/api/sessions/{s['id']}/chat",
               json={"message": "hi", "continue": True})
    assert "[DONE]" in r.text
    got = c.get(f"/api/sessions/{s['id']}").json()
    assert [m["role"] for m in got["messages"]] == ["user", "assistant"]


def test_search_export_duplicate_routes(client):
    s = client.post("/api/sessions", json={"title": "dragon tale"}).json()
    client.post(f"/api/sessions/{s['id']}",
                json={"messages": [{"role": "user", "content": "fire"},
                                   {"role": "assistant", "content": "smoke"}]})
    hits = client.get("/api/sessions/search?q=dragon").json()
    assert len(hits) == 1 and hits[0]["id"] == s["id"] and hits[0]["snippet"]
    assert client.get("/api/sessions/search?q=").json() == []

    md = client.get(f"/api/sessions/{s['id']}/export?fmt=md")
    assert md.status_code == 200 and md.text.startswith("# dragon tale")
    assert "attachment" in md.headers["content-disposition"]
    js = client.get(f"/api/sessions/{s['id']}/export?fmt=json")
    assert js.json()["id"] == s["id"]
    assert client.get(f"/api/sessions/{s['id']}/export?fmt=evil").status_code == 400
    assert client.get("/api/sessions/nope/export?fmt=md").status_code == 404

    d = client.post(f"/api/sessions/{s['id']}/duplicate").json()
    assert d["title"] == "dragon tale (copy)" and len(d["messages"]) == 2
    assert client.post("/api/sessions/nope/duplicate").status_code == 404


def test_export_nonascii_title(client):
    s = client.post("/api/sessions", json={"title": "攻略チャット🐉"}).json()
    r = client.get(f"/api/sessions/{s['id']}/export?fmt=md")
    assert r.status_code == 200
    cd = r.headers["content-disposition"]
    assert 'filename="chat.md"' in cd and "filename*=UTF-8''" in cd


class _SummarizerUpstream(BaseHTTPRequestHandler):
    """Non-streaming completion that returns a fixed summary."""
    last_body = None

    def do_POST(self):
        n = int(self.headers.get("content-length", 0))
        _SummarizerUpstream.last_body = json.loads(self.rfile.read(n))
        body = json.dumps({"choices": [{"message": {
            "role": "assistant", "content": "SUMMARY-OF-OLD-TURNS"}}]}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def test_compact_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    srv = HTTPServer(("127.0.0.1", 0), _SummarizerUpstream)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        c = TestClient(build_app(upstream_port=srv.server_address[1],
                                 default_prompt=""))
        s = c.post("/api/sessions", json={}).json()
        msgs = [{"role": "user", "content": f"m{i}"} if i % 2 == 0 else
                {"role": "assistant", "content": f"r{i}"} for i in range(10)]
        c.post(f"/api/sessions/{s['id']}", json={"messages": msgs})
        r = c.post(f"/api/sessions/{s['id']}/compact", json={"keep": 4})
        assert r.status_code == 200
        out = r.json()
        assert out["archived"] == 6
        sess = out["session"]
        assert len(sess["messages"]) == 4
        assert sess["messages"][0]["content"] == "m6"
        assert sess["digest"] == "SUMMARY-OF-OLD-TURNS"
        assert len(sess["archive"]) == 6
        sent = _SummarizerUpstream.last_body
        assert sent["stream"] is False
        assert any("m0" in str(m) for m in sent["messages"])  # old turns included

        # repeat compact merges: old digest is part of the input
        c.post(f"/api/sessions/{s['id']}",
               json={"messages": sess["messages"] + [
                   {"role": "user", "content": "new1"},
                   {"role": "assistant", "content": "new2"}]})
        r2 = c.post(f"/api/sessions/{s['id']}/compact", json={"keep": 2})
        assert r2.status_code == 200
        sent2 = _SummarizerUpstream.last_body
        assert any("SUMMARY-OF-OLD-TURNS" in str(m) for m in sent2["messages"])
        assert len(r2.json()["session"]["archive"]) == 10  # 6 + 4 more
    finally:
        srv.shutdown()


def test_compact_nothing_to_do_400(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    c = TestClient(build_app(upstream_port=1, default_prompt=""))
    s = c.post("/api/sessions", json={}).json()
    c.post(f"/api/sessions/{s['id']}",
           json={"messages": [{"role": "user", "content": "a"}]})
    assert c.post(f"/api/sessions/{s['id']}/compact",
                  json={"keep": 6}).status_code == 400


def test_compact_upstream_failure_leaves_session_untouched(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    c = TestClient(build_app(upstream_port=1, default_prompt=""))  # nothing there
    s = c.post("/api/sessions", json={}).json()
    msgs = [{"role": "user", "content": f"m{i}"} for i in range(8)]
    c.post(f"/api/sessions/{s['id']}", json={"messages": msgs})
    r = c.post(f"/api/sessions/{s['id']}/compact", json={"keep": 2})
    assert r.status_code == 502
    got = c.get(f"/api/sessions/{s['id']}").json()
    assert len(got["messages"]) == 8 and not got.get("digest")


class _ThinkingUpstream(BaseHTTPRequestHandler):
    """Streams reasoning_content deltas before content deltas (deepseek fmt)."""
    last_body = None

    def do_POST(self):
        n = int(self.headers.get("content-length", 0))
        _ThinkingUpstream.last_body = json.loads(self.rfile.read(n))
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for chunk in ({"choices": [{"delta": {"reasoning_content": "hmm "}}]},
                      {"choices": [{"delta": {"reasoning_content": "ok"}}]},
                      {"choices": [{"delta": {"content": "Answer."}}]}):
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *a):
        pass


def test_chat_turn_streams_think_events_and_persists_thinking(tmp_path,
                                                              monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    srv = HTTPServer(("127.0.0.1", 0), _ThinkingUpstream)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        c = TestClient(build_app(upstream_port=srv.server_address[1],
                                 default_prompt=""))
        s = c.post("/api/sessions", json={}).json()
        r = c.post(f"/api/sessions/{s['id']}/chat", json={"message": "q"})
        assert "event: think" in r.text and '"delta": "hmm "' in r.text
        assert '"delta": "Answer."' in r.text and "[DONE]" in r.text
        got = c.get(f"/api/sessions/{s['id']}").json()
        last = got["messages"][-1]
        assert last["content"] == "Answer." and last["thinking"] == "hmm ok"
        # Thinking is persisted for the UI but does NOT reach the model on
        # later turns — carrying it rewrote the prompt every turn and this
        # model cannot KV-shift, so every turn reprefilled (2026-08-28).
        # Opt in per chat with carry_reasoning.
        from rigma import sessions as sess_mod
        out = sess_mod.build_messages(got)
        assert all(set(m) == {"role", "content"} for m in out)
        got["carry_reasoning"] = True
        assert any(m.get("reasoning_content") == "hmm ok"
                   for m in sess_mod.build_messages(got))
    finally:
        srv.shutdown()


def test_effort_field_and_request_layer(tmp_path, monkeypatch, oai_upstream):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    c = TestClient(build_app(upstream_port=oai_upstream.port, default_prompt=""))
    s = c.post("/api/sessions", json={}).json()
    # a user-set title keeps the auto-titler quiet, so oai_upstream.last()
    # is the chat turn itself, not a follow-up title request
    c.post(f"/api/sessions/{s['id']}", json={"title": "effort test"})
    r = c.post(f"/api/sessions/{s['id']}", json={"effort": "off"})
    assert r.json()["effort"] == "off"
    assert c.post(f"/api/sessions/{s['id']}",
                  json={"effort": "extreme"}).status_code == 400
    c.post(f"/api/sessions/{s['id']}/chat", json={"message": "hi"})
    sent = oai_upstream.last()
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in sent
    c.post(f"/api/sessions/{s['id']}", json={"effort": "on"})
    c.post(f"/api/sessions/{s['id']}/chat", json={"message": "hi2"})
    sent = oai_upstream.last()
    # b9867 has no reasoning_effort parser - enable_thinking is the real lever
    assert sent["chat_template_kwargs"] == {"enable_thinking": True}
    assert "reasoning_effort" not in sent


def test_vision_message_rejected_without_vision_capability(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    c = _text_only_registry_client(tmp_path, 1)
    s = c.post("/api/sessions", json={}).json()
    parts = [{"type": "text", "text": "see"},
             {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]
    r = c.post(f"/api/sessions/{s['id']}/chat", json={"message": parts})
    assert r.status_code == 400
    assert "can't see images" in r.json()["error"]
    got = c.get(f"/api/sessions/{s['id']}").json()
    assert got["messages"] == []  # nothing persisted


def test_vision_message_accepted_with_capability(tmp_path, monkeypatch,
                                                 oai_upstream):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    import os as _os
    from rigma import state
    from rigma.models import CachePolicy, GgufFile, ModelSpec, UseCase  # noqa: F401
    from rigma.registry import Registry
    state.write_state("viz", "q", 11500, engine_pid=_os.getpid(),
                      ui_pid=_os.getpid())
    spec = ModelSpec(slug="viz", family="f", kind="dense", n_layers=2,
                     full_attn_layers=2, kv_heads=2, head_dim=64,
                     native_ctx=8192, capabilities=["vision"],
                     ggufs=[GgufFile(repo="r", file="v.gguf", bytes=1,
                                     quant="Q4")],
                     cache_type_policy=CachePolicy())
    reg = Registry([], {"viz": spec}, {})
    c = TestClient(build_app(upstream_port=oai_upstream.port,
                             default_prompt="", registry=reg))
    s = c.post("/api/sessions", json={}).json()
    parts = [{"type": "text", "text": "what is this diagram"},
             {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]
    r = c.post(f"/api/sessions/{s['id']}/chat", json={"message": parts})
    assert r.status_code == 200 and "[DONE]" in r.text
    sent = oai_upstream.last()["messages"]
    assert sent[-1]["content"] == parts
    got = c.get(f"/api/sessions/{s['id']}").json()
    assert got["title"] == "what is this diagram"
    assert got["messages"][0]["content"] == parts


def test_vision_unknown_capabilities_passes_through(tmp_path, monkeypatch,
                                                    oai_upstream):
    """Stale registry cache must NOT block a possibly-vision model."""
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    import os as _os
    from rigma import state
    state.write_state("mystery-model", "q", 11500, engine_pid=_os.getpid(),
                      ui_pid=_os.getpid())
    c = TestClient(build_app(upstream_port=oai_upstream.port, default_prompt=""))
    s = c.post("/api/sessions", json={}).json()
    parts = [{"type": "text", "text": "see"},
             {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]
    r = c.post(f"/api/sessions/{s['id']}/chat", json={"message": parts})
    assert r.status_code == 200 and "[DONE]" in r.text


def _text_only_registry_client(tmp_path, upstream_port):
    import os as _os
    from rigma import state
    from rigma.models import CachePolicy, GgufFile, ModelSpec
    from rigma.registry import Registry
    state.write_state("txt", "q", 11500, engine_pid=_os.getpid(),
                      ui_pid=_os.getpid())
    spec = ModelSpec(slug="txt", family="f", kind="dense", n_layers=2,
                     full_attn_layers=2, kv_heads=2, head_dim=64,
                     native_ctx=8192, capabilities=[],
                     ggufs=[GgufFile(repo="r", file="t.gguf", bytes=1,
                                     quant="Q4")],
                     cache_type_policy=CachePolicy())
    reg = Registry([], {"txt": spec}, {})
    return TestClient(build_app(upstream_port=upstream_port,
                                default_prompt="", registry=reg))


def test_vision_historical_images_blocked_on_text_model(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    c = _text_only_registry_client(tmp_path, 1)
    s = c.post("/api/sessions", json={}).json()
    c.post(f"/api/sessions/{s['id']}", json={"messages": [
        {"role": "user", "content": [
            {"type": "text", "text": "old"},
            {"type": "image_url", "image_url": {"url": "data:x"}}]},
        {"role": "assistant", "content": "saw it"}]})
    r = c.post(f"/api/sessions/{s['id']}/chat", json={"message": "and now?"})
    assert r.status_code == 400 and "delete the image" in r.json()["error"]


def test_workspace_listing(tmp_path, monkeypatch):
    # the sidebar workspace browser: names and sizes only, never contents
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    from fastapi.testclient import TestClient

    from rigma.serve import build_app
    c = TestClient(build_app(upstream_port=1))
    s = c.post("/api/sessions", json={}).json()
    assert c.get(f"/api/sessions/{s['id']}/workspace").json()["entries"] == []
    ws = tmp_path / "ws"
    (ws / "sub").mkdir(parents=True)
    (ws / "story.md").write_text("hello", encoding="utf-8")
    (ws / ".hidden").write_text("x", encoding="utf-8")
    c.post(f"/api/sessions/{s['id']}", json={"workspace": str(ws)})
    d = c.get(f"/api/sessions/{s['id']}/workspace").json()
    names = [e["name"] for e in d["entries"]]
    assert names == ["sub", "story.md"]          # dirs first, dotfiles hidden
    assert d["entries"][1]["size"] == 5


def test_workspace_listing_is_bounded_before_the_sort(tmp_path, monkeypatch):
    """14-1: a huge workspace folder must not be stat-ed and sorted in full to
    show 200 names — the scan itself is capped."""
    import rigma.serve as srv
    monkeypatch.setattr(srv, "_WORKSPACE_SCAN_MAX", 50)
    ws = tmp_path / "ws"
    ws.mkdir()
    for i in range(200):
        (ws / f"f{i:03d}.txt").write_text("x", encoding="utf-8")
    entries = srv._workspace_entries(ws)
    assert len(entries) == 50
    assert all(e["dir"] is False for e in entries)


def test_workspace_open_is_scoped_to_the_session(tmp_path, monkeypatch):
    # opens ONLY the session's recorded workspace — no path from the request
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    import rigma.serve as srv
    from fastapi.testclient import TestClient
    opened = []
    monkeypatch.setattr(srv.os, "startfile", lambda p: opened.append(p),
                        raising=False)
    monkeypatch.setattr(srv.platform, "system", lambda: "Windows")
    c = TestClient(srv.build_app(upstream_port=1))
    s = c.post("/api/sessions", json={}).json()
    assert c.post(f"/api/sessions/{s['id']}/workspace/open").status_code == 404
    ws = tmp_path / "ws"
    ws.mkdir()
    c.post(f"/api/sessions/{s['id']}", json={"workspace": str(ws)})
    r = c.post(f"/api/sessions/{s['id']}/workspace/open")
    assert r.status_code == 200 and opened == [str(ws)]


def test_qwen_thinking_levels_reach_the_template(tmp_path, monkeypatch,
                                                 oai_upstream):
    """Qwen3.8's template reads `reasoning_effort` out of chat_template_kwargs
    — verified against the owner's live engine 2026-08-19: a plain turn renders
    a 79-char prompt, reasoning_effort=xhigh renders 316. Rigma only ever sent a
    binary enable_thinking, so the levels were unreachable from the UI.

    b9867 still has no reasoning_effort PARSER of its own; what consumes this is
    the chat template. Sending it is harmless to templates that ignore it."""
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    c = TestClient(build_app(upstream_port=oai_upstream.port, default_prompt=""))
    s = c.post("/api/sessions", json={}).json()
    c.post(f"/api/sessions/{s['id']}", json={"title": "levels"})

    for level in ("low", "medium", "xhigh"):
        assert c.post(f"/api/sessions/{s['id']}",
                      json={"effort": level}).status_code == 200, level
        c.post(f"/api/sessions/{s['id']}/chat", json={"message": "hi"})
        sent = oai_upstream.last()
        ctk = sent["chat_template_kwargs"]
        assert ctk["reasoning_effort"] == level
        assert ctk["enable_thinking"] is True, "a level implies thinking is on"

    # nonsense is still refused
    assert c.post(f"/api/sessions/{s['id']}",
                  json={"effort": "ludicrous"}).status_code == 400


def _effort_sent(c, sid, oai_upstream, level):
    assert c.post(f"/api/sessions/{sid}",
                  json={"effort": level}).status_code == 200, level
    c.post(f"/api/sessions/{sid}/chat", json={"message": "hi"})
    return oai_upstream.last().get("chat_template_kwargs", {}).get(
        "reasoning_effort")


# `/props` `chat_template_caps` as b13037 publishes them (measured 2026-12-07).
QWEN4_CAPS = {"supports_reasoning_effort": True,
              "reasoning_effort_levels": ["low", "high", "xhigh"],
              "reasoning_effort_rejected": ["minimal", "medium", "max"]}
NO_EFFORT_CAPS = {"supports_reasoning_effort": False,
                  "reasoning_effort_levels": [], "reasoning_effort_rejected": []}


def test_each_level_is_sent_as_the_nearest_one_the_template_takes(
        tmp_path, monkeypatch, oai_upstream):
    """Qwen4's template takes low/high/xhigh and raises on medium; Qwen3.8's
    takes low/medium/xhigh and raises on high. Either raise is a 500 for the
    whole turn, so the level sent comes from the engine's own list."""
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    monkeypatch.setattr(serve, "_TEMPLATE_EFFORTS", {})
    oai_upstream.set_props({"chat_template_caps": QWEN4_CAPS})
    c = TestClient(build_app(upstream_port=oai_upstream.port, default_prompt=""))
    sid = c.post("/api/sessions", json={}).json()["id"]
    c.post(f"/api/sessions/{sid}", json={"title": "qwen4"})

    assert _effort_sent(c, sid, oai_upstream, "high") == "high"
    assert _effort_sent(c, sid, oai_upstream, "medium") == "high"
    assert _effort_sent(c, sid, oai_upstream, "low") == "low"


def test_an_engine_that_does_not_publish_levels_gets_the_qwen38_set(
        tmp_path, monkeypatch, oai_upstream):
    """Both Qwen3.8 templates the owner has installed (RVN, Ternary-Bonsai)
    raise on "high" (500 three times in the 2026-11-17 log). An engine with no
    `chat_template_caps` is answered with the set they accept."""
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    monkeypatch.setattr(serve, "_TEMPLATE_EFFORTS", {})
    c = TestClient(build_app(upstream_port=oai_upstream.port, default_prompt=""))
    sid = c.post("/api/sessions", json={}).json()["id"]
    c.post(f"/api/sessions/{sid}", json={"title": "old engine"})

    assert _effort_sent(c, sid, oai_upstream, "high") == "xhigh"
    assert _effort_sent(c, sid, oai_upstream, "medium") == "medium"


def test_a_malformed_level_list_is_read_as_unpublished(
        tmp_path, monkeypatch, oai_upstream):
    """A string was split into letters and an int raised, so the turn lost its
    level or failed; neither is a list of levels."""
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    monkeypatch.setattr(serve, "_TEMPLATE_EFFORTS", {})
    oai_upstream.set_props({"chat_template_caps": {
        "supports_reasoning_effort": True, "reasoning_effort_levels": "high"}})
    c = TestClient(build_app(upstream_port=oai_upstream.port, default_prompt=""))
    sid = c.post("/api/sessions", json={}).json()["id"]
    c.post(f"/api/sessions/{sid}", json={"title": "odd engine"})

    assert _effort_sent(c, sid, oai_upstream, "medium") == "medium"


def test_a_template_without_effort_gets_thinking_but_no_level(
        tmp_path, monkeypatch, oai_upstream):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    monkeypatch.setattr(serve, "_TEMPLATE_EFFORTS", {})
    oai_upstream.set_props({"chat_template_caps": NO_EFFORT_CAPS})
    c = TestClient(build_app(upstream_port=oai_upstream.port, default_prompt=""))
    sid = c.post("/api/sessions", json={}).json()["id"]
    c.post(f"/api/sessions/{sid}", json={"title": "plain"})

    assert _effort_sent(c, sid, oai_upstream, "xhigh") is None
    assert oai_upstream.last()["chat_template_kwargs"]["enable_thinking"] is True


def test_off_and_on_still_send_no_reasoning_effort(tmp_path, monkeypatch,
                                                   oai_upstream):
    """The existing binary behaviour must not change: a template that has never
    heard of reasoning_effort should not start receiving one."""
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    c = TestClient(build_app(upstream_port=oai_upstream.port, default_prompt=""))
    s = c.post("/api/sessions", json={}).json()
    c.post(f"/api/sessions/{s['id']}", json={"title": "binary"})
    for eff, want in (("off", False), ("on", True)):
        c.post(f"/api/sessions/{s['id']}", json={"effort": eff})
        c.post(f"/api/sessions/{s['id']}/chat", json={"message": "hi"})
        sent = oai_upstream.last()
        assert sent["chat_template_kwargs"]["enable_thinking"] is want
        assert "reasoning_effort" not in sent["chat_template_kwargs"]
