"""Deleting a chat erases everything Rigma kept about it (owner request
2026-11-02, permanent delete). Synthetic chats in a temporary RIGMA_HOME only;
the engine is a fake /slots endpoint, never a real llama-server."""
import json

from rigma import db, sessions

TOKEN = "zq7xw-lighthouse-9931"
OTHER = "kv4pm-harbour-2207"


def _raw_store_bytes(home) -> bytes:
    out = b""
    for name in ("rigma.db", "rigma.db-wal", "rigma.db-shm"):
        p = home / name
        if p.is_file():
            out += p.read_bytes()
    return out


def _chat_with(token: str, saves: int = 4) -> dict:
    """A chat saved the way the app saves one: once per turn, so earlier
    versions of the row were freed by later upserts before the delete."""
    s = sessions.create(title=f"notes on {token}")
    for i in range(saves):
        s["messages"].append({"role": "user",
                              "content": f"turn {i}: remember {token} " * 40})
        s["messages"].append({"role": "assistant", "content": f"ok {i}"})
        sessions.save(s)
    return s


def test_deleted_chat_is_absent_from_the_raw_database_files(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    gone = _chat_with(TOKEN)
    kept = _chat_with(OTHER)
    # the token is searchable before, so the FTS shadow tables hold it too
    assert [h["id"] for h in sessions.search(TOKEN)] == [gone["id"]]
    assert TOKEN.encode() in _raw_store_bytes(tmp_path)

    assert sessions.delete(gone["id"]) is True

    raw = _raw_store_bytes(tmp_path)
    assert TOKEN.encode() not in raw
    # read the right files: the surviving chat is still there, and still found
    assert OTHER.encode() in raw
    assert [h["id"] for h in sessions.search(OTHER)] == [kept["id"]]
    assert sessions.search(TOKEN) == []
    assert sessions.load(kept["id"])["messages"][0]["content"].startswith("turn 0")


def test_delete_of_unknown_id_is_still_false(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    assert sessions.delete("abcdef123456") is False
    assert sessions.purge("abcdef123456") is None


def test_purge_receipt_counts_the_row(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    s = _chat_with(TOKEN, saves=1)
    got = sessions.purge(s["id"])
    assert got["ok"] is True
    assert got["removed"]["chat"] == 1
    assert isinstance(got["left"], list)
    assert db.get_session_row(s["id"]) is None


def test_compaction_archive_file_is_removed(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    s = _chat_with(TOKEN, saves=1)
    arch = sessions.archive_path(s["id"])
    arch.parent.mkdir(parents=True, exist_ok=True)
    arch.write_text(json.dumps({"role": "user", "content": TOKEN}) + "\n",
                    encoding="utf-8")
    got = sessions.purge(s["id"])
    assert not arch.exists()
    assert got["removed"]["files"] >= 1


def test_route_returns_the_receipt_and_404s_an_unknown_id(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from rigma.serve import build_app
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    s = _chat_with(TOKEN, saves=1)
    # no state.json: no engine is running, and none is contacted
    c = TestClient(build_app(upstream_port=9), base_url="http://127.0.0.1:11500")
    r = c.delete(f"/api/sessions/{s['id']}")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True and body["removed"]["chat"] == 1
    assert isinstance(body["left"], list)
    assert c.delete(f"/api/sessions/{s['id']}").status_code == 404


# --- item 3: prefix KV snapshots ---------------------------------------------

def _engine_state(home, port=40001, fp="fpaaaa0000000000"):
    """A state.json describing a live engine whose slot API is on `port`."""
    import os

    from rigma import state
    # a pid that names no process: nothing in a test may point at a real one
    state.write_state("m", "q", public_port=port + 1, engine_pid=4_000_000,
                      ui_pid=os.getpid(), kv_fp=fp)
    return fp


def _long_messages(token: str, n: int = 3) -> list:
    return [{"role": "user", "content": f"{token} " * 3000} for _ in range(n)]


def test_snapshot_and_warm_record_the_chats_that_use_a_prefix(tmp_path, monkeypatch):
    from rigma import kvcache, prefixcache, serve
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    fp = _engine_state(tmp_path)
    monkeypatch.setattr(kvcache, "slot_action", lambda *a, **k: None)
    monkeypatch.setattr(serve, "_PREFIX_STATE",
                        {"warm_key": "", "last_points": {}})
    save_dir = tmp_path / "sessions"      # the engine's --slot-save-path
    save_dir.mkdir()
    one, two = sessions.create()["id"], sessions.create()["id"]
    msgs = _long_messages(TOKEN)
    serve._prefix_snapshot(msgs, one)
    tip = prefixcache.prefix_keys(msgs, fp)[-1]
    (save_dir / prefixcache.snapshot_name(tip.key)).write_bytes(b"slot")
    meta = json.loads((save_dir / f"pfx-{tip.key}.json").read_text("utf-8"))
    assert meta["chats"] == [one] and meta["fp"] == fp
    # a second chat that warms from the same prefix (a duplicate, reopened
    # after the slot moved on) is an owner too
    serve._PREFIX_STATE["warm_key"] = ""
    serve._prefix_warm(msgs, two)
    meta = json.loads((save_dir / f"pfx-{tip.key}.json").read_text("utf-8"))
    assert meta["chats"] == [one, two]


def _snap(save_dir, key, meta=None):
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / f"pfx-{key}.bin").write_bytes(b"x" * 64)
    if meta is not None:
        (save_dir / f"pfx-{key}.json").write_text(json.dumps(meta), "utf-8")


def test_purge_deletes_the_chats_prefix_snapshots_and_keeps_others(tmp_path, monkeypatch):
    from rigma import kvcache, prefixcache
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    monkeypatch.setattr(kvcache, "slot_action", lambda *a, **k: None)
    fp = _engine_state(tmp_path)
    s = _chat_with(TOKEN, saves=1)
    save_dir = tmp_path / "sessions"
    _snap(save_dir, "0000000000000001", {"chats": [s["id"]], "fp": fp})
    _snap(save_dir, "0000000000000002", {"chats": [s["id"], "otherchat001"]})
    _snap(save_dir, "0000000000000003", {"chats": ["otherchat001"], "fp": fp})
    # an old snapshot with no owner recorded, found by its content key
    built = sessions.build_messages(s, sessions.default_prompt())
    legacy = prefixcache.prefix_keys(built, fp)[-1].key
    _snap(save_dir, legacy, {"n_messages": 2})
    _snap(save_dir, "0000000000000004", {"n_messages": 9})     # someone else's
    sessions.purge(s["id"])
    left = {p.name for p in save_dir.glob("pfx-*")}
    assert left == {"pfx-0000000000000003.bin", "pfx-0000000000000003.json",
                    "pfx-0000000000000004.bin", "pfx-0000000000000004.json"}


def test_purge_finds_legacy_snapshots_under_an_fp_only_a_meta_recorded(tmp_path, monkeypatch):
    """The engine is unloaded now (no kv_fp to read), but a newer snapshot's
    meta names the fingerprint the old ones were taken under."""
    from rigma import prefixcache
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    s = _chat_with(TOKEN, saves=1)
    save_dir = tmp_path / "sessions"
    old_fp = "fpbbbb1111111111"
    _snap(save_dir, "00000000000000aa", {"chats": ["otherchat001"], "fp": old_fp})
    built = sessions.build_messages(s, sessions.default_prompt())
    legacy = prefixcache.prefix_keys(built, old_fp)[-1].key
    _snap(save_dir, legacy, {})
    got = sessions.purge(s["id"])
    assert not (save_dir / f"pfx-{legacy}.bin").exists()
    assert (save_dir / "pfx-00000000000000aa.bin").exists()
    assert got["removed"]["engine_cache"] >= 1


# --- items 4 and 5: the unload-time slot dump and the running engine ---------

class _Slots:
    """A fake llama-server /slots endpoint that records every action."""

    def __init__(self, status=200):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        seen = self.seen = []
        code = status

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("content-length", 0))
                self.rfile.read(n)
                seen.append(self.path)
                self.send_response(code)
                self.send_header("content-type", "application/json")
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *a):
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def erased(self):
        return sorted(int(p.split("/slots/")[1].split("?")[0])
                      for p in self.seen if "action=erase" in p)

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()     # really down: refuse, do not hang


def _gen():
    from rigma import kvcache, state
    return kvcache.generation(state.read_state())


def test_a_native_turn_records_its_chat_as_resident_in_slot0(tmp_path, monkeypatch):
    from rigma import kvcache, serve
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    _engine_state(tmp_path)
    monkeypatch.setattr(kvcache, "slot_action", lambda *a, **k: None)
    serve._prefix_warm(_long_messages(TOKEN, 1), "chataaaa0001")
    assert kvcache.resident(tmp_path / "sessions", _gen()) == "chataaaa0001"
    # a different engine process says nothing about what this one holds
    assert kvcache.resident(tmp_path / "sessions", "1:2.0") is None


def test_a_proxied_request_makes_slot0_unknown(tmp_path, monkeypatch, oai_upstream):
    from fastapi.testclient import TestClient

    from rigma import kvcache
    from rigma.serve import build_app
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    _engine_state(tmp_path, port=oai_upstream.port)
    kvcache.note_resident(tmp_path / "sessions", _gen(), "chataaaa0001")
    c = TestClient(build_app(upstream_port=oai_upstream.port),
                   base_url="http://127.0.0.1:11500")
    # the CLI chat, a harness turn and any external agent all arrive here, and
    # llama-server picks the slot: whatever was resident may not be any more
    c.post("/v1/chat/completions",
           json={"messages": [{"role": "user", "content": "hi"}]})
    assert kvcache.resident(tmp_path / "sessions", _gen()) is None


def test_unload_dump_names_the_chat_resident_in_slot0(tmp_path, monkeypatch):
    from rigma import kvcache, server_ops, state
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    fp = _engine_state(tmp_path)
    (tmp_path / "sessions").mkdir()
    chat = sessions.create()["id"]
    kvcache.note_resident(tmp_path / "sessions", _gen(), chat)
    monkeypatch.setattr(kvcache, "slot_action", lambda *a, **k: None)
    monkeypatch.setattr(state, "kill_recorded", lambda *a, **k: True)
    server_ops.perform_unload()
    meta = json.loads((tmp_path / "sessions" / f"kv-{fp}.json").read_text("utf-8"))
    assert meta["chat"] == chat


def _dump(save_dir, fp, meta):
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / f"kv-{fp}.bin").write_bytes(b"k" * 32)
    if meta is not None:
        (save_dir / f"kv-{fp}.json").write_text(json.dumps(meta), "utf-8")


def test_purge_deletes_slot_dumps_that_are_the_chats_or_unattributed(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    s = _chat_with(TOKEN, saves=1)
    d = tmp_path / "sessions"
    _dump(d, "1111111111111111", {"chat": s["id"]})
    _dump(d, "2222222222222222", {"chat": "otherchat001"})
    _dump(d, "3333333333333333", {"model": "m"})     # written before owners
    _dump(d, "4444444444444444", None)               # meta lost
    got = sessions.purge(s["id"])
    assert sorted(p.name for p in d.glob("kv-*")) == [
        "kv-2222222222222222.bin", "kv-2222222222222222.json"]
    assert got["removed"]["engine_cache"] == 3


def test_purge_erases_slot0_when_the_chat_is_resident_and_always_slot1(tmp_path, monkeypatch):
    from rigma import kvcache
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    eng = _Slots()
    try:
        _engine_state(tmp_path, port=eng.port)
        s = _chat_with(TOKEN, saves=1)
        kvcache.note_resident(tmp_path / "sessions", _gen(), s["id"])
        got = sessions.purge(s["id"])
        assert eng.erased() == [0, 1]
        assert got["left"] == []
        # slot 0 is known empty now, so deleting another chat leaves it be
        other = _chat_with(OTHER, saves=1)
        eng.seen.clear()
        sessions.purge(other["id"])
        assert eng.erased() == [1]
    finally:
        eng.close()


def test_purge_erases_slot0_when_what_it_holds_is_unknown(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    eng = _Slots()
    try:
        _engine_state(tmp_path, port=eng.port)
        s = _chat_with(TOKEN, saves=1)
        sessions.purge(s["id"])        # nothing recorded since this engine started
        assert eng.erased() == [0, 1]
    finally:
        eng.close()


def test_purge_leaves_slot0_alone_when_another_chat_is_resident(tmp_path, monkeypatch):
    from rigma import kvcache
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    eng = _Slots()
    try:
        _engine_state(tmp_path, port=eng.port)
        s = _chat_with(TOKEN, saves=1)
        kvcache.note_resident(tmp_path / "sessions", _gen(), "otherchat001")
        sessions.purge(s["id"])
        assert eng.erased() == [1]
    finally:
        eng.close()


def test_an_engine_that_refuses_or_is_down_never_fails_the_delete(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    eng = _Slots(status=501)
    try:
        _engine_state(tmp_path, port=eng.port)
        s = _chat_with(TOKEN, saves=1)
        got = sessions.purge(s["id"])
    finally:
        eng.close()
    assert got["ok"] is True and sessions.load(s["id"]) is None
    assert any("slot 0" in n for n in got["left"])
    s2 = _chat_with(OTHER, saves=1)
    got = sessions.purge(s2["id"])          # nothing listening now
    assert got["ok"] is True and any("slot" in n for n in got["left"])


def test_an_unloaded_engine_is_not_contacted(tmp_path, monkeypatch):
    from rigma import kvcache, state
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    _engine_state(tmp_path)
    state.update_state(unloaded=True)
    calls = []
    monkeypatch.setattr(kvcache, "slot_action", lambda *a, **k: calls.append(a))
    s = _chat_with(TOKEN, saves=1)
    got = sessions.purge(s["id"])
    assert calls == [] and got["left"] == []


# --- item 6: undo snapshots ----------------------------------------------------

class _Model:
    """A fake engine for one chat turn: a scripted tool call (or none), then a
    reply. Non-streamed (aux) requests get a short title. `delay` is slept
    before each streamed chunk; `streamed` counts the streamed requests."""

    def __init__(self, tool=None, args=None, delay=0.0):
        import threading
        import time
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        turns = [[{"choices": [{"delta": {"content": "done"}}]},
                  {"choices": [{"delta": {}}]}]]
        if tool:
            turns.insert(0, [{"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "c1", "type": "function",
                 "function": {"name": tool,
                              "arguments": json.dumps(args or {})}}]}}]},
                {"choices": [{"delta": {}}]}])
        streamed = self.streamed = []

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("content-length", 0))
                body = json.loads(self.rfile.read(n))
                self.send_response(200)
                if not body.get("stream"):
                    self.send_header("content-type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"choices": [
                        {"message": {"content": "title"}}]}).encode())
                    return
                streamed.append(1)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                for chunk in (turns.pop(0) if len(turns) > 1 else turns[0]):
                    time.sleep(delay)
                    self.wfile.write(b"data: " + json.dumps(chunk).encode()
                                     + b"\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")

            def log_message(self, *a):
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


def _turn_with_tool(tmp_path, monkeypatch, tool, args,
                    seed=None) -> tuple[dict, object]:
    """Run one real chat turn whose model calls `tool`; (session, workspace).
    `seed` is {name: text} written into the workspace first."""
    import os

    from fastapi.testclient import TestClient

    from rigma import state
    from rigma.serve import build_app
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    ws.mkdir()
    for name, text in (seed or {}).items():
        (ws / name).write_text(text, encoding="utf-8")
    model = _Model(tool, args)
    try:
        state.write_state("m", "q", public_port=model.port + 1,
                          engine_pid=4_000_000, ui_pid=os.getpid(), ctx=32768)
        s = sessions.create()
        s["workspace"] = str(ws)
        sessions.save(s)
        c = TestClient(build_app(upstream_port=model.port),
                       base_url="http://127.0.0.1:11500")
        r = c.post(f"/api/sessions/{s['id']}/chat", json={"message": "go"})
        assert r.status_code == 200
    finally:
        model.close()
    return s, ws


def test_a_tool_write_records_the_chat_on_its_undo_entry(tmp_path, monkeypatch):
    from rigma import tools
    s, ws = _turn_with_tool(tmp_path, monkeypatch, "write_file",
                            {"path": "draft.txt", "content": "after"},
                            seed={"draft.txt": "before"})
    assert (ws / "draft.txt").read_text(encoding="utf-8") == "after"
    idx = tools._undo_index(tools._undo_dir())
    entry = idx[str((ws / "draft.txt").resolve())]
    assert entry["chat"] == s["id"]


def _undo_entry(d, key, snap, chat=None):
    (d / snap).write_bytes(b"old bytes of " + key.encode())
    e = {"snap": snap, "ts": 1.0, "size": 13 + len(key)}
    if chat is not None:
        e["chat"] = chat
    return e


def test_purge_removes_the_chats_undo_entries_and_blobs(tmp_path, monkeypatch):
    from rigma import tools
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    s = _chat_with(TOKEN, saves=1)
    d = tools._undo_dir()
    idx = {"C:/w/a.txt": _undo_entry(d, "C:/w/a.txt", "aaa-a.txt", s["id"]),
           "C:/w/b.txt": _undo_entry(d, "C:/w/b.txt", "bbb-b.txt", "otherchat001"),
           "C:/w/c.txt": _undo_entry(d, "C:/w/c.txt", "ccc-c.txt")}
    tools._write_undo_index(d, idx)
    got = sessions.purge(s["id"])
    after = tools._undo_index(d)
    assert sorted(after) == ["C:/w/b.txt", "C:/w/c.txt"]
    assert not (d / "aaa-a.txt").exists()
    assert (d / "bbb-b.txt").exists() and (d / "ccc-c.txt").exists()
    assert got["removed"]["undo"] == 1
    assert any("undo" in n and "1" in n for n in got["unattributed"])
    assert not any("undo" in n for n in got["left"])


# --- item 7: spilled tool results and MCP artifacts ---------------------------

def test_a_spilled_result_is_named_for_its_chat_and_purged_wherever_it_went(tmp_path, monkeypatch):
    from rigma import serve
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path / "home"))
    s = _chat_with(TOKEN, saves=1)
    big = (TOKEN + " ") * (serve.SPILL_CHARS // 10)
    ws1, ws2 = tmp_path / "ws1", tmp_path / "ws2"
    ws1.mkdir()
    ws2.mkdir()
    serve._spill_big_result("grep", big, {"workspace": str(ws1),
                                          "session_id": s["id"]})
    # the chat's workspace changed between turns: the spill folder did too
    serve._spill_big_result("grep", big, {"workspace": str(ws2),
                                          "session_id": s["id"]})
    other = sessions.create()["id"]
    serve._spill_big_result("grep", big, {"workspace": str(ws1),
                                          "session_id": other})
    mine = sorted((ws1 / ".rigma-results").glob(f"{s['id']}.*")) + \
        sorted((ws2 / ".rigma-results").glob(f"{s['id']}.*"))
    assert len(mine) == 2
    (ws1 / ".rigma-results" / "grep-0badc0de.txt").write_text(big, "utf-8")
    got = sessions.purge(s["id"])
    assert not any(p.exists() for p in mine)
    assert sorted(p.name.split(".")[0] for p in
                  (ws1 / ".rigma-results").iterdir()) == sorted(
                      ["grep-0badc0de", other])
    assert got["removed"]["tool_output"] == 2
    assert any("spilled" in n for n in got["unattributed"])


def test_an_mcp_artifact_is_saved_under_its_chat_and_purged(tmp_path, monkeypatch):
    import base64

    from rigma import mcp_client, tools
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    s = _chat_with(TOKEN, saves=1)
    seen = {}

    class _Mgr:
        def call(self, namespaced, args, chat=""):
            seen["chat"] = chat
            return mcp_client._render_content(
                {"type": "audio", "mimeType": "audio/wav",
                 "data": base64.b64encode(TOKEN.encode()).decode()}, chat=chat)
    monkeypatch.setattr(mcp_client, "manager", lambda: _Mgr())
    out = tools.run_tool("mcp__fake__speak", {},
                         {"allow_code": True, "confirm_exec": True,
                          "session_id": s["id"]})
    assert seen["chat"] == s["id"]
    mine = mcp_client.artifact_dir(s["id"])
    assert str(mine) in out and len(list(mine.iterdir())) == 1
    # an artifact from before artifacts were filed by chat
    (mcp_client.artifact_dir() / "legacy.wav").write_bytes(b"RIFF")
    got = sessions.purge(s["id"])
    assert not mine.exists()
    assert (mcp_client.artifact_dir() / "legacy.wav").exists()
    assert got["removed"]["tool_output"] == 1
    assert any("MCP" in n for n in got["unattributed"])
    assert got["left"] == []


# --- item 8: Rigma's harness state for the chat -------------------------------

def test_purge_drops_the_dsh_runner_that_holds_the_chat(tmp_path, monkeypatch):
    """DSH's conversation lives in its pooled runner process, keyed by chat:
    deleting the chat must not leave the agent holding it in memory."""
    from rigma import harness_dsh
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    s = _chat_with(TOKEN, saves=1)
    killed = []
    monkeypatch.setattr(harness_dsh, "_kill", lambda live: killed.append(live))
    mine, theirs = object(), object()
    monkeypatch.setattr(harness_dsh, "_pool",
                        {s["id"]: mine, "otherchat001": theirs})
    monkeypatch.setattr(harness_dsh, "_spoke", {s["id"], "otherchat001"})
    sessions.purge(s["id"])
    assert killed == [mine]
    assert list(harness_dsh._pool) == ["otherchat001"]
    assert harness_dsh._spoke == {"otherchat001"}


def test_purge_says_where_mcode_keeps_its_own_copy(tmp_path, monkeypatch):
    from rigma import harness_mcode
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    s = _chat_with(TOKEN, saves=1)
    s["harness"] = "mcode"
    s["harness_sessions"] = {"mcode": "sess-7f3a"}
    sessions.save(s)
    got = sessions.purge(s["id"])
    note = [n for n in got["left"] if "mcode" in n]
    assert note and "sess-7f3a" in note[0]
    assert str(harness_mcode.data_home()) in note[0]


def test_a_chat_that_used_dsh_is_told_dsh_keeps_its_own_logs(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    s = _chat_with(TOKEN, saves=1)
    s["harness"] = "dsh"
    sessions.save(s)
    got = sessions.purge(s["id"])
    assert any("DSH" in n for n in got["left"])


def test_a_native_chat_reports_no_harness_copies(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    s = _chat_with(TOKEN, saves=1)
    got = sessions.purge(s["id"])
    assert not any("mcode" in n or "DSH" in n for n in got["left"])


def test_a_chat_that_drove_a_run_is_told_where_the_run_is_kept(tmp_path, monkeypatch):
    """Runs are their own records (Runs page) and are not deleted with the
    chat, but they hold the chat's mission and progress, so the receipt says
    so rather than letting the owner believe everything went."""
    from rigma import runs
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    s = _chat_with(TOKEN, saves=1)
    s["run_id"] = "r20261102a"
    sessions.save(s)
    got = sessions.purge(s["id"])
    assert any(str(runs.run_dir("r20261102a")) in n for n in got["left"])


def test_the_route_forgets_what_serve_believed_about_slot0(tmp_path, monkeypatch):
    """`warm_key` asserts what slot 0 holds; after the purge erased it, a stale
    assertion would skip the next restore. The growth bookkeeping for the
    deleted chat goes too."""
    from fastapi.testclient import TestClient

    from rigma import kvcache, serve
    from rigma.serve import build_app
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    eng = _Slots()
    try:
        fp = _engine_state(tmp_path, port=eng.port)
        s = _chat_with(TOKEN, saves=1)
        kvcache.note_resident(tmp_path / "sessions", _gen(), s["id"])
        monkeypatch.setattr(serve, "_PREFIX_STATE", {
            "warm_key": f"{_gen()}:abc",
            "last_points": {(fp, s["id"]): 1, (fp, "otherchat001"): 2}})
        c = TestClient(build_app(upstream_port=eng.port),
                       base_url="http://127.0.0.1:11500")
        assert c.delete(f"/api/sessions/{s['id']}").json()["removed"][
            "engine_slots"] == [0, 1]
    finally:
        eng.close()
    assert serve._PREFIX_STATE["warm_key"] == ""
    assert serve._PREFIX_STATE["last_points"] == {(fp, "otherchat001"): 2}


def test_a_chat_that_never_said_anything_leaves_the_engine_alone(tmp_path, monkeypatch):
    """`rigma chat` then exit, or a "New chat" deleted unused: the engine never
    saw it, so erasing slot 0 (unknown occupant) would cost the owner a
    re-prefill of whatever IS there for nothing."""
    from rigma import kvcache
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    _engine_state(tmp_path)
    calls = []
    monkeypatch.setattr(kvcache, "slot_action", lambda *a, **k: calls.append(a))
    s = sessions.create()
    assert sessions.purge(s["id"])["ok"] is True
    assert calls == []


# --- review 2026-11: the delete under load, in flight, and after -------------

def _raw(home) -> bytes:
    from rigma import db
    db.checkpoint()              # what is in the WAL is in the files too
    return _raw_store_bytes(home)


def test_every_save_zeroes_the_version_it_replaces(tmp_path, monkeypatch):
    """With secure_delete on every connection, a save that replaces text
    leaves no copy of the old body in free pages — no delete, no VACUUM. (Story
    notes: in the stored body, not in the search index, which keeps an edited
    row's old terms until a delete merges it.)"""
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    s = sessions.create(title="draft")
    s["notes"] = f"remember {TOKEN} " * 200
    sessions.save(s)
    for i in range(3):
        s["notes"] = f"reworded {i} " * 200
        sessions.save(s)
    assert TOKEN.encode() not in _raw(tmp_path)


def test_a_delete_runs_no_vacuum(tmp_path, monkeypatch):
    from rigma import db
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    s = _chat_with(TOKEN)
    seen = []
    real = db.connect

    def _traced():
        c = real()
        c.set_trace_callback(seen.append)
        return c
    monkeypatch.setattr(db, "connect", _traced)
    sessions.purge(s["id"])
    assert seen and not any("VACUUM" in q.upper() for q in seen)
    monkeypatch.setattr(db, "connect", real)
    assert TOKEN.encode() not in _raw(tmp_path)


def test_a_reader_on_the_wal_neither_stalls_the_delete_nor_fails_a_save(tmp_path, monkeypatch):
    import sqlite3
    import time

    from rigma import db
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    gone = _chat_with(TOKEN)
    kept = _chat_with(OTHER, saves=1)
    reader = sqlite3.connect(db.db_path())
    reader.execute("BEGIN")
    reader.execute("SELECT count(*) FROM sessions").fetchall()
    try:
        t0 = time.monotonic()
        got = sessions.purge(gone["id"])
        assert time.monotonic() - t0 < 3
        assert any("write-ahead log" in n for n in got["left"])
        kept["messages"].append({"role": "user", "content": "still saving"})
        sessions.save(kept)                  # not "database is locked"
    finally:
        reader.rollback()
        reader.close()
    assert sessions.load(kept["id"])["messages"][-1]["content"] == "still saving"


def test_the_one_time_migration_scrubs_what_an_older_build_freed(tmp_path, monkeypatch):
    import sqlite3

    from rigma import db
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    s = _chat_with(TOKEN, saves=1)
    # rewrite it the way a build without secure_delete did: the old body and
    # the old index segments are freed, not zeroed
    raw = sqlite3.connect(db.db_path())
    raw.execute("PRAGMA secure_delete=OFF")
    clean = json.dumps({**s, "title": "t", "messages": [
        {"role": "user", "content": "nothing here " * 400}]})
    raw.execute("UPDATE sessions SET title='t', body=? WHERE id=?", (clean, s["id"]))
    raw.execute("DELETE FROM session_fts WHERE id=?", (s["id"],))
    raw.execute("INSERT INTO session_fts(id, title, text) VALUES(?,?,?)",
                (s["id"], "t", "nothing here"))
    raw.execute("PRAGMA user_version=0")
    raw.commit()
    raw.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    raw.close()
    assert TOKEN.encode() in _raw_store_bytes(tmp_path)    # the old build's leak
    monkeypatch.setattr(db, "_initialised", set())          # a fresh process
    db.connect().close()
    assert TOKEN.encode() not in _raw(tmp_path)


def test_a_locked_database_does_not_lose_a_turns_reply(tmp_path, monkeypatch):
    import os
    import sqlite3

    from fastapi.testclient import TestClient

    from rigma import state
    from rigma.serve import build_app
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    real, hits = sessions.save, []

    def _locked_once(sess, *, base_rev=None):
        if base_rev is not None and not hits:
            hits.append(1)
            raise sqlite3.OperationalError("database is locked")
        return real(sess, base_rev=base_rev)
    monkeypatch.setattr(sessions, "save", _locked_once)
    model = _Model()
    try:
        state.write_state("m", "q", public_port=model.port + 1,
                          engine_pid=4_000_000, ui_pid=os.getpid(), ctx=32768)
        s = sessions.create()
        c = TestClient(build_app(upstream_port=model.port),
                       base_url="http://127.0.0.1:11500")
        c.post(f"/api/sessions/{s['id']}/chat", json={"message": "go"})
    finally:
        model.close()
    assert hits
    last = sessions.load(s["id"])["messages"][-1]
    assert last["role"] == "assistant" and last["content"] == "done"
    assert not last.get("partial")


def test_delete_stops_the_running_turn_and_waits_for_it(tmp_path, monkeypatch):
    """The turn is cancelled before its next round and finishes BEFORE the
    purge runs, so nothing it writes afterwards survives the delete."""
    import os
    import threading
    import time

    from fastapi.testclient import TestClient

    from rigma import serve, state
    from rigma.serve import build_app
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    ws.mkdir()
    model = _Model("write_file", {"path": "n.txt", "content": TOKEN}, delay=0.3)
    try:
        state.write_state("m", "q", public_port=model.port + 1,
                          engine_pid=4_000_000, ui_pid=os.getpid(), ctx=32768)
        s = sessions.create()
        s["workspace"] = str(ws)
        sessions.save(s)
        app = build_app(upstream_port=model.port)
        turn = threading.Thread(target=lambda: TestClient(
            app, base_url="http://127.0.0.1:11500").post(
            f"/api/sessions/{s['id']}/chat", json={"message": "go"}))
        turn.start()
        # The first round must be in flight: a delete that lands before it is
        # requested stops the turn with no round at all (seen on a slow runner).
        for _ in range(250):
            if s["id"] in serve.STREAMING and model.streamed:
                break
            time.sleep(0.02)
        assert s["id"] in serve.STREAMING and model.streamed
        r = TestClient(app, base_url="http://127.0.0.1:11500").delete(
            f"/api/sessions/{s['id']}")
        assert s["id"] not in serve.STREAMING     # it waited for the turn
        turn.join(10)
    finally:
        model.close()
    assert r.status_code == 200
    assert len(model.streamed) == 1               # no round after the stop
    assert sessions.load(s["id"]) is None
    assert sessions.list_sessions() == []


def test_a_prefix_snapshot_landing_after_the_delete_is_dropped(tmp_path, monkeypatch):
    from rigma import kvcache, prefixcache, serve
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    fp = _engine_state(tmp_path)
    save_dir = tmp_path / "sessions"
    save_dir.mkdir()

    def _engine_writes(port, slot, action, filename, timeout=120.0):
        if action == "save":
            (save_dir / filename).write_bytes(b"slot")
        return None
    monkeypatch.setattr(kvcache, "slot_action", _engine_writes)
    monkeypatch.setattr(serve, "_PREFIX_STATE", {"warm_key": "", "last_points": {}})
    s = _chat_with(TOKEN, saves=1)
    sessions.purge(s["id"])
    msgs = _long_messages(TOKEN)
    serve._prefix_snapshot(msgs, s["id"])       # a turn that was already past its check
    assert list(save_dir.glob("pfx-*")) == []
    assert prefixcache.prefix_keys(msgs, fp)


def test_tool_output_for_a_deleted_chat_is_not_kept(tmp_path, monkeypatch):
    import base64

    from rigma import mcp_client, serve, tools
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("before", encoding="utf-8")
    s = _chat_with(TOKEN, saves=1)
    sessions.purge(s["id"])
    ctx = {"workspace": str(ws), "allow_code": True, "session_id": s["id"]}
    tools.run_tool("write_file", {"path": "a.txt", "content": "after"}, ctx)
    assert tools._undo_index(tools._undo_dir()) == {}
    out = serve._spill_big_result("grep", "x" * (serve.SPILL_CHARS + 5), ctx)
    assert not (ws / ".rigma-results").exists() or \
        list((ws / ".rigma-results").iterdir()) == []
    assert "x" in out
    mcp_client._render_content({"type": "audio", "mimeType": "audio/wav",
                                "data": base64.b64encode(b"RIFF").decode()},
                               chat=s["id"])
    assert not mcp_client.artifact_dir(s["id"]).exists()


def test_unload_does_not_dump_a_deleted_chat(tmp_path, monkeypatch):
    from rigma import kvcache, server_ops, state
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    fp = _engine_state(tmp_path)
    s = _chat_with(TOKEN, saves=1)
    monkeypatch.setattr(kvcache, "slot_action", lambda *a, **k: "engine refused")
    sessions.purge(s["id"])                      # slot 0 erase failed
    kvcache.note_resident(tmp_path / "sessions", _gen(), s["id"])
    saved = []
    monkeypatch.setattr(kvcache, "save", lambda *a, **k: saved.append(a) or (fp, None))
    monkeypatch.setattr(state, "kill_recorded", lambda *a, **k: True)
    server_ops.perform_unload()
    assert saved == []


def test_a_failing_store_is_reported_and_retried_by_a_second_delete(tmp_path, monkeypatch):
    from rigma import tools
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    s = _chat_with(TOKEN, saves=1)
    d = tools._undo_dir()
    tools._write_undo_index(d, {"C:/w/a.txt": _undo_entry(d, "C:/w/a.txt",
                                                          "aaa-a.txt", s["id"])})
    real = tools.purge_undo

    def _boom(chat):
        raise PermissionError(5, "Access is denied")
    monkeypatch.setattr(tools, "purge_undo", _boom)
    got = sessions.purge(s["id"])
    assert got["ok"] is True and any("undo" in n for n in got["left"])
    assert sessions.load(s["id"]) is None
    assert TOKEN.encode() not in _raw(tmp_path)        # the row went regardless
    monkeypatch.setattr(tools, "purge_undo", real)
    again = sessions.purge(s["id"])                     # not a 404: unfinished
    assert again is not None and again["removed"]["undo"] == 1
    assert sessions.purge(s["id"]) is None              # now it is finished


def test_deleting_an_empty_chat_keeps_the_owners_restore_dump(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    d = tmp_path / "sessions"
    _dump(d, "5555555555555555", {"model": "m"})        # no owner recorded
    s = sessions.create()
    sessions.purge(s["id"])
    assert (d / "kv-5555555555555555.bin").exists()


def test_kept_legacy_snapshots_and_failed_unlinks_are_reported(tmp_path, monkeypatch):
    from pathlib import Path

    from rigma import kvcache
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    monkeypatch.setattr(kvcache, "slot_action", lambda *a, **k: None)
    s = _chat_with(TOKEN, saves=1)
    d = tmp_path / "sessions"
    _snap(d, "00000000000000cc", {"n_messages": 3})       # unowned, no key match
    _snap(d, "00000000000000dd", {"chats": [s["id"]]})    # this chat's, locked
    real = Path.unlink

    def _locked(self, *a, **k):
        if self.name == "pfx-00000000000000dd.bin":
            raise PermissionError(32, "in use")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "unlink", _locked)
    got = sessions.purge(s["id"])
    assert any("could not be deleted" in n and "pfx-00000000000000dd.bin" in n
               for n in got["left"])
    assert any("prefix snapshot" in n for n in got["unattributed"])


def test_a_save_cannot_resurrect_a_deleted_chat(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    s = _chat_with(TOKEN, saves=1)
    stale = sessions.load(s["id"])
    sessions.purge(s["id"])
    import pytest
    with pytest.raises(sessions.StaleWriteError):
        sessions.save(stale)                     # unconditional, no base_rev
    assert sessions.load(s["id"]) is None
    assert sessions.list_sessions() == []
    assert TOKEN.encode() not in _raw(tmp_path)


def test_watcher_and_old_artifacts_do_not_make_the_ui_speak(tmp_path, monkeypatch):
    from rigma import mcp_client, tools
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    s = _chat_with(TOKEN, saves=1)
    d = tools._undo_dir()
    tools._write_undo_index(d, {"C:/w/x.txt": _undo_entry(d, "C:/w/x.txt", "x-x.txt")})
    mcp_client.artifact_dir().mkdir(parents=True, exist_ok=True)
    (mcp_client.artifact_dir() / "old.png").write_bytes(b"\x89PNG")
    got = sessions.purge(s["id"])
    assert got["left"] == []
    assert len(got["unattributed"]) == 2


def test_a_restored_dump_names_its_chat_as_resident(tmp_path, monkeypatch):
    from rigma import kvcache, state
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    fp = _engine_state(tmp_path)
    d = tmp_path / "sessions"
    _dump(d, fp, {"chat": "chataaaa0001"})
    kvcache.note_restored(d, fp, state.read_state())
    assert kvcache.resident(d, _gen()) == "chataaaa0001"
    _dump(d, fp, {"model": "m"})                  # owner unknown: say so
    kvcache.note_restored(d, fp, state.read_state())
    assert kvcache.resident(d, _gen()) is None


def test_a_rename_racing_the_delete_answers_no_such_session(tmp_path, monkeypatch):
    """`_patch_session` falls back to an unconditional save after five
    collisions; when the chat was deleted meanwhile, that is a 404, not a crash
    — and never a resurrection."""
    from rigma import serve
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    s = _chat_with(TOKEN, saves=1)
    real, tries = sessions.save, []

    def _collide(sess, *, base_rev=None):
        if base_rev is not None:
            tries.append(1)
            if len(tries) == 5:
                sessions.purge(s["id"])
            raise sessions.StaleWriteError("a turn wrote first")
        return real(sess, base_rev=base_rev)
    monkeypatch.setattr(sessions, "save", _collide)
    assert serve._patch_session(s["id"], {"title": "renamed"}) is None
    assert sessions.load(s["id"]) is None
