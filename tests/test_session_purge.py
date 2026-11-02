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
