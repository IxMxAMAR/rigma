"""SQLite backing store for chat sessions (~/.rigma/rigma.db, WAL mode).

Why: sessions were one JSON file per chat — fine as storage, but everything
that reads ACROSS chats re-parsed the entire corpus per call: the sidebar
re-loaded every file on every render, and search was a full linear scan per
keystroke. A heavy user (long fiction sessions, images as base64 parts) hits
multi-second sidebar loads within months. One indexed table + an FTS5 index
turns both into single queries.

Scope deliberately narrow (audit 2026-07-21): sessions ONLY. state.json,
calibration.json and run artifacts stay files — cross-process visibility and
hand-debuggability are features there, and none has a cross-entity read
pattern. Memory stays JSONL: it's small, append-only, and defensively coded.

Legacy chat files are imported once per database and LEFT IN PLACE as a
backup; they are never written again.

stdlib sqlite3, zero new dependencies. Every call opens its own connection —
serve.py touches sessions from worker threads, and per-call connections with
WAL are the boring, correct answer.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

from .runtime import rigma_home

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(
  id TEXT PRIMARY KEY,
  title TEXT NOT NULL DEFAULT '',
  updated_at REAL NOT NULL DEFAULT 0,
  use_rag INTEGER NOT NULL DEFAULT 0,
  message_count INTEGER NOT NULL DEFAULT 0,
  body TEXT NOT NULL,
  rev INTEGER NOT NULL DEFAULT 0,
  fts_hash TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS sessions_updated ON sessions(updated_at DESC);
CREATE TABLE IF NOT EXISTS purged(
  id TEXT PRIMARY KEY,
  done INTEGER NOT NULL DEFAULT 0
);
"""
# `purged` is the permanent delete's tombstone (owner request 2026-11-02). It
# holds ids only — no title, no text — and exists for three reasons: a chat is
# gone the moment its purge STARTS (every read below skips a tombstoned id),
# no save can ever write that id again (the resurrection a stale snapshot's
# unconditional save used to cause), and `done` = 0 marks a purge that hit an
# error part way, so a second delete retries it instead of answering 404 while
# leftovers sit on disk.

# The one-time scrub below is recorded in the database's own user_version, so
# it runs once per database file however many processes open it.
_SCRUBBED = 1
# AUDIT F1: docs/audit-2026-09-04-full.md
# Columns added after the table shipped. ALTER TABLE ... ADD COLUMN is the
# entire migration: SQLite records it in the schema without rewriting the
# table, existing rows read back with the DEFAULT (rev 0, no index hash), and
# a database written by any earlier build keeps every row it had.
_MIGRATIONS = (
    ("rev", "ALTER TABLE sessions ADD COLUMN rev INTEGER NOT NULL DEFAULT 0"),
    ("fts_hash",
     "ALTER TABLE sessions ADD COLUMN fts_hash TEXT NOT NULL DEFAULT ''"),
)

# The revision a session was loaded at travels on the session dict under this
# key. Leading underscore, and no member of sessions._SESSION_DEFAULTS, so it
# cannot collide with a session field; upsert_session strips it, so it never
# reaches the stored body.
REV_KEY = "_rev"
_FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS session_fts
USING fts5(id UNINDEXED, title, text);
"""

# init tracked per db path, NOT a module global: tests point RIGMA_HOME at a
# fresh tmp dir per test and a global flag would skip their schema creation
_initialised: set[str] = set()
_fts_available: dict[str, bool] = {}


def db_path() -> Path:
    return rigma_home() / "rigma.db"


def connect() -> sqlite3.Connection:
    p = db_path()
    # RIGMA_HOME may point at a directory nothing has created yet — the old
    # file store's chats_dir() used to mkdir it as a side effect
    p.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(p, timeout=10)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA synchronous=NORMAL")
    # Owner request 2026-11-02, permanent delete. Every save is a whole-row
    # upsert, so each one frees the previous copy of the chat's body; without
    # this the freed copies stayed readable in the file until something reused
    # the pages, and a deleted chat could be read back out of its own earlier
    # saves. ON on EVERY connection means each write zeroes what it frees, so a
    # delete never needs to rebuild the file.
    c.execute("PRAGMA secure_delete=ON")
    key = str(p)
    if key not in _initialised:
        c.executescript(_SCHEMA)
        have = {r[1] for r in c.execute("PRAGMA table_info(sessions)")}
        for col, ddl in _MIGRATIONS:
            if col not in have:
                # AUDIT 10-4: `have` is read once, outside any transaction, so
                # two connections opened at the same moment (the server opens
                # one per worker thread) can both decide a column is missing and
                # one gets "duplicate column name". That error IS the condition
                # this check tests, so swallow exactly it — a genuine SQL error
                # in a migration must still surface.
                try:
                    c.execute(ddl)
                except sqlite3.OperationalError as e:
                    if "duplicate column name" not in str(e).lower():
                        raise
        try:
            c.executescript(_FTS_SCHEMA)
            _fts_available[key] = True
        except sqlite3.OperationalError:
            # an sqlite built without FTS5: search degrades to LIKE, nothing
            # else changes
            _fts_available[key] = False
        c.commit()
        _scrub_once(c, key)
        _initialised.add(key)
    return c


def _scrub_once(c: sqlite3.Connection, key: str) -> None:
    """Make an existing database what `secure_delete` would have kept it, once.

    Owner request 2026-11-02, permanent delete. A database written before
    `secure_delete` was on carries every chat's earlier saves in its free pages,
    and its FTS5 index keeps deleted terms in old segments. So, once per file:
    merge the index to drop what earlier deletes left, and VACUUM to rebuild
    the file from live rows. This is the only VACUUM: after it, the
    per-connection pragma keeps the file clean and a delete stays cheap.

    Not FTS5's own 'secure-delete' option, which would make the per-delete
    merge unnecessary: on SQLite 3.49.1 it corrupts the index under exactly
    this table's write pattern — a row deleted and re-inserted under the same
    rowid in one transaction, which is every save — and the next search fails
    with "missing row from content table" (measured 2026-11-02).

    It must never fail a connection: a database another process is writing
    simply does not get scrubbed this time, and the next process tries again.
    """
    try:
        if c.execute("PRAGMA user_version").fetchone()[0] >= _SCRUBBED:
            return
        # never wait on a writer for a once-only chore; the next process retries
        c.execute("PRAGMA busy_timeout=0")
        if _fts_available.get(key):
            c.execute("INSERT INTO session_fts(session_fts) VALUES('optimize')")
            c.commit()
        c.execute("VACUUM")
        c.execute(f"PRAGMA user_version={_SCRUBBED}")
        c.commit()
    except sqlite3.OperationalError:
        pass
    finally:
        c.execute("PRAGMA busy_timeout=10000")


def has_fts() -> bool:
    return _fts_available.get(str(db_path()), True)


def _fts_write(c: sqlite3.Connection, sid: str, title: str | None = None,
               text: str = "") -> None:
    """Replace (title given) or drop the FTS row for `sid`, degrading to "no
    FTS" if the table is not there.

    AUDIT R3-10-14: `has_fts()` defaults to True for a path this process has
    not decided about, and only `connect()` ever decides — once per process.
    So a database whose `session_fts` table is absent (a build without FTS5
    created it and left the file without the table; a restart, or another
    interpreter, then sees the same file) reads as FTS-available, and
    `upsert_session`'s DELETE/INSERT raised OperationalError straight out of
    every save. The chat was never stored. `search_sessions` already treated a
    missing table as "search degrades to LIKE"; this makes the write side agree
    with it, and remembers the verdict so the failure is not rediscovered on
    every write.
    """
    try:
        c.execute("DELETE FROM session_fts WHERE id=?", (sid,))
        if title is not None:
            c.execute("INSERT INTO session_fts(id, title, text) VALUES(?,?,?)",
                      (sid, title, text))
    except sqlite3.OperationalError as e:
        if "no such table" not in str(e).lower():
            raise
        _fts_available[str(db_path())] = False


def _fts_text(session: dict, cap: int = 1_000_000) -> str:
    """The searchable text of a session: title + message bodies (vision parts
    contribute their text only).

    AUDIT F16: docs/audit-2026-09-04-full.md — `total` replaces a
    `sum(len(x) for x in parts)` re-walked once per message. That rescan is
    O(n^2) in the message count and measured 206 ms on a ~4000-message
    session, on the same event loop that carries the token stream. The
    accumulator is the number the sum produced, so the text is unchanged.
    """
    parts = [str(session.get("title") or "")]
    total = len(parts[0])
    for m in session.get("messages", []):
        content = m.get("content", "")
        if isinstance(content, list):
            content = " ".join(p.get("text", "") for p in content
                               if isinstance(p, dict))
        text = str(content or "")
        parts.append(text)
        total += len(text)
        if total > cap:
            break
    return "\n".join(parts)[:cap]


def _fts_digest(text: str) -> str:
    """Fingerprint of the text an FTS row was built from. Hashing 1 MB costs
    ~1 ms against the ~105 ms the FTS5 rewrite costs, so it is worth paying to
    answer "did anything searchable actually change?" — a params, notes or
    preset save touches no indexed byte, and a mid-session message edit still
    changes the digest and gets reindexed."""
    return hashlib.blake2b(text.encode("utf-8", "surrogatepass"),
                           digest_size=16).hexdigest()


def upsert_session(session: dict, base_rev: int | None = None) -> int | None:
    """Write the session; return its new revision, or None if `base_rev` lost.

    AUDIT F1: docs/audit-2026-09-04-full.md — `base_rev` is the lost-update
    guard. Given one, the row is written ONLY while its stored rev is still
    exactly that value, and the test lives in the WHERE of the single UPDATE
    that does the write: a SELECT to check followed by a separate UPDATE is
    the same race in a smaller window. None (every caller written before the
    guard existed) keeps the unconditional whole-row upsert this store has
    always done. A missing row counts as lost as well — the delete is itself
    a write that moved the session past `base_rev`, and re-inserting would
    resurrect a chat the user removed.
    """
    sid = session["id"]
    # the revision is bookkeeping ON the row; the stored document stays byte
    # for byte what it was before the column existed
    body = json.dumps({k: v for k, v in session.items() if k != REV_KEY},
                      indent=2)
    title = str(session.get("title") or "")
    row = (title, float(session.get("updated_at") or 0),
           1 if session.get("use_rag") else 0,
           len(session.get("messages", [])), body)
    text = _fts_text(session) if has_fts() else ""
    digest = _fts_digest(text) if has_fts() else ""
    with connect() as c:
        # IMMEDIATE: the rev test, the row write and the index write are one
        # write transaction, so nothing can land between them
        c.execute("BEGIN IMMEDIATE")
        if c.execute("SELECT 1 FROM purged WHERE id=?", (sid,)).fetchone():
            # a deleted chat stays deleted: no write, from any caller, with or
            # without a base revision, may bring its id back
            c.execute("ROLLBACK")
            return None
        prev = c.execute("SELECT rev, fts_hash FROM sessions WHERE id=?",
                         (sid,)).fetchone()
        if base_rev is None:
            c.execute(
                "INSERT INTO sessions(id, title, updated_at, use_rag, "
                "message_count, body, rev, fts_hash) "
                "VALUES(?,?,?,?,?,?,0,?) "
                "ON CONFLICT(id) DO UPDATE SET title=excluded.title, "
                "updated_at=excluded.updated_at, use_rag=excluded.use_rag, "
                "message_count=excluded.message_count, body=excluded.body, "
                "fts_hash=excluded.fts_hash, rev=sessions.rev+1",
                (sid, *row, digest))
            new_rev = 0 if prev is None else int(prev[0]) + 1
        else:
            cur = c.execute(
                "UPDATE sessions SET title=?, updated_at=?, use_rag=?, "
                "message_count=?, body=?, fts_hash=?, rev=rev+1 "
                "WHERE id=? AND rev=?",
                (*row, digest, sid, int(base_rev)))
            if cur.rowcount != 1:
                c.execute("ROLLBACK")
                return None
            new_rev = int(base_rev) + 1
        if has_fts() and (prev is None or prev[1] != digest):
            _fts_write(c, sid, title, text)
    return new_rev


# the reads below skip a chat whose purge has started (see `purged`)
_LIVE = "id NOT IN (SELECT id FROM purged)"


def get_session_row(session_id: str, *,
                    purging: bool = False) -> tuple[str, int] | None:
    """(body, rev) for a session, or None. The rev is what a later
    `upsert_session(..., base_rev=rev)` tests against. `purging` is the purge's
    own read of a row it has already tombstoned."""
    live = "" if purging else f" AND {_LIVE}"
    with connect() as c:
        row = c.execute(f"SELECT body, rev FROM sessions WHERE id=?{live}",
                        (session_id,)).fetchone()
    return (row[0], int(row[1])) if row else None


def is_live(session_id: str) -> bool:
    """The chat exists and no purge of it has started. What a writer that runs
    after a turn checks before keeping anything it wrote for that chat."""
    with connect() as c:
        return c.execute(f"SELECT 1 FROM sessions WHERE id=? AND {_LIVE}",
                         (session_id,)).fetchone() is not None


def tombstone(session_id: str) -> None:
    with connect() as c:
        c.execute("INSERT INTO purged(id, done) VALUES(?, 0) "
                  "ON CONFLICT(id) DO UPDATE SET done=0", (session_id,))


def finish_tombstone(session_id: str) -> None:
    with connect() as c:
        c.execute("UPDATE purged SET done=1 WHERE id=?", (session_id,))


def tombstoned(session_id: str) -> bool | None:
    """None: never purged. False: a purge started and did not finish. True:
    purged completely."""
    with connect() as c:
        row = c.execute("SELECT done FROM purged WHERE id=?",
                        (session_id,)).fetchone()
    return None if row is None else bool(row[0])


def unfinished_tombstones(limit: int) -> list[str]:
    with connect() as c:
        return [r[0] for r in c.execute(
            "SELECT id FROM purged WHERE done=0 LIMIT ?", (int(limit),))]


def get_session_body(session_id: str) -> str | None:
    row = get_session_row(session_id)
    return row[0] if row else None


def delete_session(session_id: str) -> bool:
    """Delete the row and its search entry so the bytes are gone, not just
    unlinked from the b-tree (owner request 2026-11-02, permanent delete).

    A plain DELETE only marks the cells free: the chat's text stays readable in
    the page until something happens to overwrite it, and the FTS5 index keeps
    every term of it in its old segments until a merge — a deleted chat was
    still findable with a hex editor, and partly with `strings`. Now the
    connection's `secure_delete` zeroes the cells this delete frees (the FTS5
    shadow tables included), and the 'optimize' merge rewrites the index
    without the deleted row, freeing — and so zeroing — the segments that held
    its terms. No VACUUM: earlier saves already
    zeroed what they freed, and a rebuild per delete held the write lock long
    enough to fail another chat's save. `checkpoint` then empties the WAL.
    """
    with connect() as c:
        cur = c.execute("DELETE FROM sessions WHERE id=?", (session_id,))
        if has_fts():
            # same missing-table degradation as upsert_session (AUDIT R3-10-14):
            # a failed index delete must not stop the row delete
            _fts_write(c, session_id)
            if has_fts():
                # FTS5 keeps a deleted row's terms in old segments until a
                # merge; this one rewrites only the text index, not the file
                c.execute(
                    "INSERT INTO session_fts(session_fts) VALUES('optimize')")
    return cur.rowcount > 0


def checkpoint() -> bool:
    """Copy the WAL into the database and cut it to zero bytes; True when done
    (owner request 2026-11-02, permanent delete).

    The WAL keeps whole page images of recent writes — a deleted chat's
    included — until a checkpoint truncates it. Waiting is never worth it here:
    with no busy wait, a reader holding the WAL makes this answer False at once
    instead of stalling the delete and every writer queued behind it, and the
    next checkpoint (SQLite runs one every ~1000 pages) catches up.
    """
    c = connect()
    try:
        c.execute("PRAGMA busy_timeout=0")
        for _ in range(3):
            try:
                busy = c.execute(
                    "PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
            except sqlite3.OperationalError:
                busy = 1
            if busy == 0:
                return True
            time.sleep(0.05)
        return False
    finally:
        c.close()


def list_summaries() -> list[dict]:
    with connect() as c:
        rows = c.execute(
            "SELECT id, title, updated_at, use_rag, message_count "
            f"FROM sessions WHERE {_LIVE} ORDER BY updated_at DESC").fetchall()
    return [{"id": r[0], "title": r[1], "updated_at": r[2],
             "use_rag": bool(r[3]), "message_count": r[4]} for r in rows]


def known_ids() -> set[str]:
    with connect() as c:
        return {r[0] for r in c.execute("SELECT id FROM sessions")}


def search_sessions(query: str) -> list[tuple[str, str]]:
    """(session_id, snippet) hits, newest first. FTS5 prefix match when
    available; substring LIKE over the stored body as the fallback (also used
    when FTS finds nothing — FTS can't match inside a word, and the old
    file-scan search could)."""
    q = query.strip()
    if not q:
        return []
    hits: list[tuple[str, str]] = []
    if has_fts():
        # quoted prefix query: user text is a literal, never FTS syntax
        fts_q = '"' + q.replace('"', '""') + '"*'
        try:
            with connect() as c:
                rows = c.execute(
                    "SELECT f.id, snippet(session_fts, 2, '', '', '…', 12) "
                    "FROM session_fts f JOIN sessions s ON s.id = f.id "
                    f"WHERE session_fts MATCH ? AND s.{_LIVE} "
                    "ORDER BY s.updated_at DESC LIMIT 50",
                    (fts_q,)).fetchall()
            hits = [(r[0], r[1]) for r in rows]
        except sqlite3.OperationalError:
            hits = []
    if not hits:
        like = f"%{q}%"
        with connect() as c:
            rows = c.execute(
                "SELECT id, body FROM sessions "
                f"WHERE (body LIKE ? OR title LIKE ?) AND {_LIVE} "
                "ORDER BY updated_at DESC LIMIT 50",
                (like, like)).fetchall()
        ql = q.lower()
        for sid, body in rows:
            pos = body.lower().find(ql)
            snippet = body[max(0, pos - 40):pos + len(q) + 60].strip() \
                if pos != -1 else q
            hits.append((sid, snippet))
    return hits
