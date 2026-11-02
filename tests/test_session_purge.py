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
    state.write_state("m", "q", public_port=port + 1, engine_pid=os.getpid(),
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
    msgs = _long_messages(TOKEN)
    serve._prefix_snapshot(msgs, "chataaaa0001")
    tip = prefixcache.prefix_keys(msgs, fp)[-1]
    (save_dir / prefixcache.snapshot_name(tip.key)).write_bytes(b"slot")
    meta = json.loads((save_dir / f"pfx-{tip.key}.json").read_text("utf-8"))
    assert meta["chats"] == ["chataaaa0001"] and meta["fp"] == fp
    # a second chat that warms from the same prefix (a duplicate, reopened
    # after the slot moved on) is an owner too
    serve._PREFIX_STATE["warm_key"] = ""
    serve._prefix_warm(msgs, "chatbbbb0002")
    meta = json.loads((save_dir / f"pfx-{tip.key}.json").read_text("utf-8"))
    assert meta["chats"] == ["chataaaa0001", "chatbbbb0002"]


def _snap(save_dir, key, meta=None):
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / f"pfx-{key}.bin").write_bytes(b"x" * 64)
    if meta is not None:
        (save_dir / f"pfx-{key}.json").write_text(json.dumps(meta), "utf-8")


def test_purge_deletes_the_chats_prefix_snapshots_and_keeps_others(tmp_path, monkeypatch):
    from rigma import prefixcache
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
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
